#!/usr/bin/env python3
"""journal.py — AutoKernel's append-only, sharded, fsync-per-event primary record.

WHY THIS MODULE EXISTS
----------------------
`autokernel-research-loop.md` §5.5 makes one file the primary record of the whole
loop: an append-only `events.jsonl`, fsync-per-event, sharded with rotation only
past all cursors, from which every derived view (Pareto, frontier, champion,
failed-mechanism, do-not-repeat, readiness) is rebuilt. Invariants 7 and 8 say
the same thing from two directions: all outcomes are durable, and derived views
may rewind while evidence does not disappear. This module is the piece that has
to actually be true for either sentence to mean anything.

Four specific, previously-paid-for failures shape it:

  * **A restart came up with an empty frontier and nothing objected** — 232
    AutoPilot trials and roughly 16 days of compute, lost (§2.5 row 9). The
    architecture was right; there was no cardinality check. `rebuild_views()` is
    therefore paired with `assert_views_consistent()`, which BOOTSTRAP (§8.2 step
    10) calls before it proceeds. A journal holding candidates whose rebuilt view
    is empty RAISES. A deliberate rebase passes `deliberate_rebase=True` with a
    reason, so an intentional wipe is distinguishable from the failure rather
    than looking identical to it.

  * **Three separate shard-reading bugs cost this project real data.** A
    base-only read silently analysed frozen pre-rotation state for five days
    (`feedback_autopilot_journal_rotation_read_all_shards`: base frozen at trial
    999 while the live run wrote 1073 into `_1`). A lexicographic sort orders
    `_10` before `_2`. A `while os.path.exists(...)` discovery stops at the first
    missing index and silently drops everything after the hole. `shards()`
    answers all three structurally: it ENUMERATES both the live and archive
    directories (never probes an index sequence), orders by INTEGER index (never
    by name), and REFUSES a hole instead of stopping at it — a missing middle
    shard is data loss, and the only safe response to data loss is to say so.

  * **The planner re-consumed its own prose as fact** (§5.5 item 6, invariant
    20). AutoPilot's worst contamination lived in planner free text inside the
    primary journal; one instance ran 81 further trials on the same false story
    *after* the code fix landed. Prose stays in the record — invariant 7 — but
    `retrieve()` strips every `narrative` field recursively and admits one back
    only when the caller names its event id explicitly.

  * **An immutable log has no way to stop believing something.** §5.5 item 7 adds
    `RETRIEVAL_SUPERSEDED`: a belief leaves RETRIEVAL while staying in the
    RECORD. `retrieve()` honours it; `read_all()` does not, and must not — that
    asymmetry is the entire point, so the two APIs are named and tested apart.

DESIGN NOTES THAT ARE NOT OBVIOUS
---------------------------------
* **Acknowledged means fsynced.** `append()` returns only after `os.fsync()` on
  the shard fd (and on the containing directory when the shard is new). A crash
  can therefore leave a torn TRAILING line, which by definition was never
  acknowledged. `read_all()` drops it — and the next `append()` truncates it and
  writes a `TORN_APPEND_DISCARDED` event carrying the discarded bytes' length and
  hash, so the loss is itself durable rather than silent. Without that repair the
  next event would be concatenated onto the partial line and BOTH would be lost.

* **Lines are split on b"\\n" over BYTES, never `str.splitlines()`.** Canonical
  JSON is written with `ensure_ascii=False`, so a payload may legitimately
  contain U+2028/U+2029 — which `str.splitlines()` treats as line breaks and
  `b"\\n".split` does not. One record would otherwise read back as two.

* **The journal owns envelope identity.** `event_id` is assigned here and is
  unique by construction (it embeds the write-lock-serialised `seq`). Callers do
  not supply it, because a caller-supplied id would need a full-journal scan to
  prove unique and a duplicated event id silently corrupts every supersession
  reference that points at it.

* **Cursors record `last_seq`, not byte offsets.** A byte offset is a second
  source of truth about position that can disagree with the file; `seq` is
  carried in the record itself. Archiving is refused outright when no reader is
  registered — "no cursors" is not "all cursors have passed".

* **Reads do not re-validate payloads by default.** The WRITER is the schema
  gate: `append()` refuses an invalid record. Re-validating at read time would
  make a whole journal unreadable the day a schema gains a field, so payload
  validation is an explicit, separately-callable audit (`scan(validate_payloads=
  True)`) rather than an ambient precondition for reading history.

This module performs NO process management, runs NO inference, and runs NO
benchmark. It writes only inside the journal root it is given.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import math
import os
import re
import secrets
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

# Both import shapes are supported explicitly rather than through a
# `try: from . import schemas / except ImportError: import schemas` fallback:
# that idiom swallows a genuinely missing dependency and reports it as a flat
# layout. Here a missing `schemas` module raises ImportError either way.
if __package__:
    from . import schemas
else:  # imported flat, e.g. after sys.path.insert(<this dir>)
    import schemas


# =============================================================================
# Errors — every one of these is a refusal to proceed, never a degraded mode
# =============================================================================

class JournalError(Exception):
    """Base class for every refusal this module makes."""


class JournalCorruption(JournalError):
    """The on-disk journal cannot be read as the record it claims to be."""


class ShardGapError(JournalCorruption):
    """A shard index is missing from the middle of the sequence.

    Raised rather than treated as the end of the journal. The historical bug was
    a `while os.path.exists(f"..._{n}.jsonl")` loop that stopped at the first
    absent index and silently dropped every later shard; stopping quietly is the
    behaviour that loses data, so a hole is a hard error.
    """


class ViewConsistencyError(JournalError):
    """A rebuilt view disagrees with the events it was supposedly built from."""


class SupersessionError(JournalError):
    """A supersession does not resolve to a real event, or is self-referential."""


class RetrievalCitationError(JournalError):
    """A retrieval citation names an event that may not be retrieved."""


class CursorError(JournalError):
    """A cursor operation would rewind, forge, or invent a reader."""


class CursorProofPending(CursorError):
    """A bounded cursor proof made progress but needs another owner call."""


# =============================================================================
# Layout and vocabulary
# =============================================================================

JOURNAL_ENTRY_SCHEMA = "epyc.autokernel.journal_entry.v1"

BASE_SHARD_NAME = "events.jsonl"
ARCHIVE_DIRNAME = "archive"
CURSOR_DIRNAME = "cursors"
LOCK_NAME = ".write.lock"
FEED_PUBLICATION_NAME = ".feed-publication.json"
FEED_PUBLICATION_SCHEMA = "epyc.autokernel.feed_publication.v2"
FEED_CURSOR_SCHEMA = "epyc.autokernel.feed_cursor.v2"
FEED_SHARD_DIRNAME = ".feed-shards"
FEED_SHARD_SEAL_SCHEMA = "epyc.autokernel.feed_shard_seal.v1"

# Canonical shard names only: `events.jsonl` is index 0, `events_<n>.jsonl` for
# n >= 1 with NO leading zeros. `events_007.jsonl` is deliberately unmatched —
# it would parse to the same integer index as `events_7.jsonl`, and two files
# claiming one position in the order is exactly the ambiguity that makes a
# journal unorderable.
_SHARD_RE = re.compile(r"^events(?:_([1-9][0-9]*))?\.jsonl$")
# Anything that looks like a shard but is not canonically named must be reported,
# not ignored: a shard we cannot place in the order is worse than no shard.
_SHARD_LOOKALIKE_RE = re.compile(r"^events.*\.jsonl$")

_READER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

DEFAULT_MAX_SHARD_BYTES = 64 * 1024 * 1024
MAX_FEED_METADATA_BYTES = 64 * 1024


def _read_feed_metadata(path: str, label: str) -> bytes:
    """Read one small regular metadata object through one stable descriptor."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
        try:
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or before.st_size > MAX_FEED_METADATA_BYTES):
                raise ValueError(f"{label} is not bounded regular metadata")
            raw = os.read(fd, MAX_FEED_METADATA_BYTES + 1)
            after = os.fstat(fd)
            if (len(raw) > MAX_FEED_METADATA_BYTES or len(raw) != before.st_size
                    or (before.st_dev, before.st_ino, before.st_size,
                        before.st_ctime_ns, before.st_mode, before.st_nlink)
                    != (after.st_dev, after.st_ino, after.st_size,
                        after.st_ctime_ns, after.st_mode, after.st_nlink)):
                raise ValueError(f"{label} changed during bounded read")
            path_stat = os.stat(path, follow_symlinks=False)
            if (path_stat.st_dev, path_stat.st_ino) != (after.st_dev, after.st_ino):
                raise ValueError(f"{label} path changed during bounded read")
            return raw
        finally:
            os.close(fd)
    except (OSError, ValueError) as exc:
        raise CursorError(f"{label} is unavailable: {exc}") from exc

# Kinds whose payload IS one of the §7 records. `append()` validates these with
# schemas.py, so an invalid record cannot enter the primary journal at all.
KIND_CAMPAIGN_OPENED = "CAMPAIGN_OPENED"
KIND_PROPOSAL_RECORDED = "PROPOSAL_RECORDED"
KIND_CANDIDATE_RECORDED = "CANDIDATE_RECORDED"
KIND_EVALUATION_EVENT = "EVALUATION_EVENT"
KIND_CHAMPION_UPDATED = "CHAMPION_UPDATED"
KIND_RELEASE_PACKAGE_PREPARED = "RELEASE_PACKAGE_PREPARED"
KIND_OPERATOR_WAIVER_RECORDED = "OPERATOR_WAIVER_RECORDED"

#: The CURRENT schema string each schema-bound kind emits.
SCHEMA_BOUND_KINDS = {
    KIND_CAMPAIGN_OPENED: schemas.SCHEMA_CAMPAIGN,
    KIND_PROPOSAL_RECORDED: schemas.SCHEMA_PROPOSAL,
    KIND_CANDIDATE_RECORDED: schemas.SCHEMA_CANDIDATE,
    KIND_EVALUATION_EVENT: schemas.SCHEMA_EVALUATION_EVENT,
    KIND_CHAMPION_UPDATED: schemas.SCHEMA_CHAMPION,
    KIND_RELEASE_PACKAGE_PREPARED: schemas.SCHEMA_RELEASE_PACKAGE,
    KIND_OPERATOR_WAIVER_RECORDED: schemas.SCHEMA_OPERATOR_WAIVER,
}

# Every schema version a kind ADMITS. A kind pinned to exactly one string could
# not accept a record written before its contract was versioned, so a schema
# revision would have made the previous generation of records unappendable —
# including on a replay or an import of an existing shard. The set is closed and
# explicit: `schemas.SCHEMA_REGISTRY` decides validity, this decides whether the
# payload belongs under this kind at all.
ACCEPTED_SCHEMAS_BY_KIND = {
    **{kind: frozenset({schema}) for kind, schema in SCHEMA_BOUND_KINDS.items()},
    KIND_EVALUATION_EVENT: frozenset({
        schemas.SCHEMA_EVALUATION_EVENT_V2,
        schemas.SCHEMA_EVALUATION_EVENT_V3,
        schemas.SCHEMA_EVALUATION_EVENT_V4,
        schemas.SCHEMA_EVALUATION_EVENT_V5,
    }),
    KIND_PROPOSAL_RECORDED: frozenset({
        schemas.SCHEMA_PROPOSAL_V2,
        schemas.SCHEMA_PROPOSAL_V3,
        schemas.SCHEMA_PROPOSAL_V4,
    }),
}

# Journal-native kinds: the record shape belongs to the journal itself, so it is
# validated here.
KIND_SUPERSEDED = "SUPERSEDED"
KIND_RETRIEVAL_SUPERSEDED = "RETRIEVAL_SUPERSEDED"
KIND_TOMBSTONE = "TOMBSTONE"
KIND_TORN_APPEND_DISCARDED = "TORN_APPEND_DISCARDED"
KIND_OPERATOR_CONTROL_ACK = "OPERATOR_CONTROL_ACK"
KIND_VIEW_REBASED = "VIEW_REBASED"
KIND_PROPOSAL_SKIPPED = "PROPOSAL_SKIPPED"
KIND_STOP_STATE = "STOP_STATE"
KIND_MICROBENCH_RUN_COMPLETED = "MICROBENCH_RUN_COMPLETED"
KIND_T0_REFUSAL = "T0_REFUSAL"
KIND_POST_T0_QUIET_BOUNDARY = "POST_T0_READY_BOUNDARY"
KIND_COMPOSITION_REQUESTED = "COMPOSITION_REQUESTED"
KIND_COMPOSITION_FAILED = "COMPOSITION_FAILED"
KIND_COMPOSITION_REJECTED = "COMPOSITION_REJECTED"
KIND_OPERATOR_RELEASE_DRY_RUN_REQUESTED = "OPERATOR_RELEASE_DRY_RUN_REQUESTED"
KIND_OPERATOR_RELEASE_DRY_RUN_TERMINATED = "OPERATOR_RELEASE_DRY_RUN_TERMINATED"
# §3.5 preflight attestation. `resource/preflight.py` builds the verdict and its
# own docstring instructs the caller to journal `exc.result.to_dict()` verbatim
# on FAIL and COULD_NOT_CHECK — "a precondition that was checked but not recorded
# is indistinguishable from one that was skipped" — but the kind vocabulary here
# is CLOSED, so until this entry existed that instruction could not be followed:
# `append("PREFLIGHT_ATTESTATION", ...)` raised, and the only two outcomes
# invariant 7 exists for had nowhere durable to go. Two modules wrote two halves
# of one contract and neither half was wrong on its own.
KIND_PREFLIGHT_ATTESTATION = "PREFLIGHT_ATTESTATION"
# Operational accumulator state, not a §7 evidence record.  Persisting or
# importing this snapshot grants no measurement or claim eligibility.
KIND_LOOP_BUNDLE_SAVED = "LOOP_BUNDLE_SAVED"
KIND_LOOP_PHASE = "LOOP_PHASE"
KIND_CAMPAIGN_SUPERVISOR_EVENT = "CAMPAIGN_SUPERVISOR_EVENT"
CAMPAIGN_SUPERVISOR_EVENT_SCHEMA = "epyc.autokernel.campaign_supervisor_event.v1"
CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V2 = "epyc.autokernel.campaign_supervisor_event.v2"
CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V3 = "epyc.autokernel.campaign_supervisor_event.v3"
CAMPAIGN_SUPERVISOR_EVENTS = frozenset({
    "START", "CONTROL_ACCEPTED",
})
KIND_CANDIDATE_TRANSACTION = "CANDIDATE_TRANSACTION"
CANDIDATE_TRANSACTION_SCHEMA = "epyc.autokernel.candidate_transaction_event.v1"
CANDIDATE_TRANSACTION_PHASES = frozenset({"INTENT", "PREPARED", "COMMITTED"})
CANDIDATE_TRANSACTION_OPERATIONS = frozenset({
    "init", "integrate", "start_batch", "record_row", "complete_batch",
    "advance_validated",
})
KIND_PLANNED_SERVING_ARM_CAPTURED = "PLANNED_SERVING_ARM_CAPTURED"
PLANNED_SERVING_ARM_CAPTURE_SCHEMA = "epyc.autokernel.unified_arm_capture.v1"
PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V2 = "epyc.autokernel.unified_arm_capture.v2"
PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V3 = "epyc.autokernel.unified_arm_capture.v3"
KIND_ENROLLMENT = "ENROLLMENT"
KIND_WORKER_LIFECYCLE = "WORKER_LIFECYCLE"
WORKER_LIFECYCLE_SCHEMA = "epyc.autokernel.worker_lifecycle_event.v1"
KIND_WORKER_ACQUISITION = "WORKER_ACQUISITION"
KIND_ACTOR_PREPARATION = "ACTOR_PREPARATION"
WORKER_ACQUISITION_SCHEMA = "epyc.autokernel.worker_acquisition_transition.v1"
KIND_CAMPAIGN_COMMAND_V2 = "CAMPAIGN_COMMAND_V2"
CAMPAIGN_COMMAND_V2_SCHEMA = "epyc.autokernel.campaign_command_transition.v2"
KIND_CAMPAIGN_COMMAND_V3 = "CAMPAIGN_COMMAND_V3"
CAMPAIGN_COMMAND_V3_SCHEMA = "epyc.autokernel.campaign_command_transition.v3"
KIND_MAINTENANCE_EXECUTION = "MAINTENANCE_EXECUTION"
KIND_RETENTION_CATALOG_INSTALLED = "RETENTION_CATALOG_INSTALLED"
KIND_RETENTION_OWNER_RECORDED = "RETENTION_OWNER_RECORDED"  # AKU-10f3, additive
KIND_UNIFIED_DRIVER_ISSUED = "UNIFIED_DRIVER_ISSUED"
UNIFIED_DRIVER_ISSUED_SCHEMA = "epyc.autokernel.unified_driver_issued.v1"
KIND_UNIFIED_DRIVER_SETTLED = "UNIFIED_DRIVER_SETTLED"
UNIFIED_DRIVER_SETTLED_SCHEMA = "epyc.autokernel.unified_driver_settled.v1"
# AKU-06l additive records: old readers refuse the new kind and the v2 schema.
UNIFIED_DRIVER_SETTLED_SCHEMA_V2 = "epyc.autokernel.unified_driver_settled.v2"
KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED = "UNIFIED_DRIVER_CHILD_ACCOUNTED"
UNIFIED_DRIVER_CHILD_ACCOUNTED_SCHEMA = "epyc.autokernel.unified_driver_child_accounted.v1"
KIND_UNIFIED_DRIVER_CHILD_INTENT = "UNIFIED_DRIVER_CHILD_INTENT"  # build intent before launch
UNIFIED_DRIVER_CHILD_INTENT_SCHEMA = "epyc.autokernel.unified_driver_child_intent.v1"
KIND_UNIFIED_DRIVER_CHILD_INTENT_RESOLVED = "UNIFIED_DRIVER_CHILD_INTENT_RESOLVED"
UNIFIED_DRIVER_CHILD_INTENT_RESOLVED_SCHEMA = (
    "epyc.autokernel.unified_driver_child_intent_resolved.v1")
KIND_A2_RUNTIME_EXECUTION = "A2_RUNTIME_EXECUTION"
A2_RUNTIME_EXECUTION_SCHEMA = "epyc.autokernel.a2_runtime_execution_transition.v1"
A2_UNIT_RECORD_SCHEMA = "epyc.autokernel.a2_unit_record.v2"  # AKU-04f additive; same kind
LOOP_BUNDLE_SAVED_SCHEMA = "epyc.autokernel.loop_bundle_saved.v1"
LOOP_BUNDLE_SNAPSHOT_SCHEMA_V1 = "epyc.autokernel.accumulator_bundle.v1"
LOOP_BUNDLE_SNAPSHOT_SCHEMA_V2 = "epyc.autokernel.accumulator_bundle.v2"
LOOP_BUNDLE_SNAPSHOT_SCHEMA_V3 = "epyc.autokernel.accumulator_bundle.v3"
LOOP_BUNDLE_PROVENANCES = frozenset({
    "current_snapshot", "imported_legacy_state",
})
LOOP_BUNDLE_MEASUREMENT_VALIDITIES = frozenset({
    "current_snapshot", "unknown_legacy", "stale_external_tip_advance",
    "stale_runtime_recipe_epoch", "stale_deferred_accumulate_bench",
    "stale_restored_regression",
})

# §19.4 bootstrap-knowledge event types. Their payloads are campaign-specific
# structures owned by the bootstrap corpus task, so they are checked only for
# being non-empty mappings; naming them keeps the kind vocabulary CLOSED, which
# is what stops a typo'd kind from entering the record as a new category.
BOOTSTRAP_KNOWLEDGE_KINDS = frozenset({
    "LEGACY_SOURCE_DISCOVERED", "LEGACY_EVIDENCE_IMPORTED", "PRIOR_ATOMIZED",
    "PRIOR_SOURCE_VERIFIED", "PRIOR_SUPERSEDED", "PRIOR_CONTRADICTION_LINKED",
    "CONSTRAINT_COMPILED", "SEED_COMPILED", "SEED_BLOCKED", "SEED_REOPENED",
})

KIND_LESSON_ADMISSION_EVALUATED = "LESSON_ADMISSION_EVALUATED"

NATIVE_KINDS = frozenset({
    KIND_LESSON_ADMISSION_EVALUATED,
    KIND_SUPERSEDED, KIND_RETRIEVAL_SUPERSEDED, KIND_TOMBSTONE,
    KIND_TORN_APPEND_DISCARDED, KIND_OPERATOR_CONTROL_ACK, KIND_VIEW_REBASED,
    KIND_PROPOSAL_SKIPPED, KIND_STOP_STATE, KIND_PREFLIGHT_ATTESTATION,
    KIND_LOOP_BUNDLE_SAVED,
    KIND_LOOP_PHASE,
    KIND_CAMPAIGN_SUPERVISOR_EVENT,
    KIND_CANDIDATE_TRANSACTION,
    KIND_PLANNED_SERVING_ARM_CAPTURED,
    KIND_ENROLLMENT,
    KIND_WORKER_LIFECYCLE,
    KIND_WORKER_ACQUISITION,
    KIND_ACTOR_PREPARATION,
    KIND_CAMPAIGN_COMMAND_V2,
    KIND_CAMPAIGN_COMMAND_V3,
    KIND_MAINTENANCE_EXECUTION,
    KIND_RETENTION_CATALOG_INSTALLED, KIND_RETENTION_OWNER_RECORDED,
    KIND_UNIFIED_DRIVER_ISSUED,
    KIND_UNIFIED_DRIVER_SETTLED,
    KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED,
    KIND_UNIFIED_DRIVER_CHILD_INTENT,
    KIND_UNIFIED_DRIVER_CHILD_INTENT_RESOLVED,
    KIND_A2_RUNTIME_EXECUTION,
    KIND_MICROBENCH_RUN_COMPLETED,
    KIND_T0_REFUSAL,
    KIND_POST_T0_QUIET_BOUNDARY,
    KIND_COMPOSITION_REQUESTED,
    KIND_COMPOSITION_FAILED, KIND_COMPOSITION_REJECTED,
    KIND_OPERATOR_RELEASE_DRY_RUN_REQUESTED,
    KIND_OPERATOR_RELEASE_DRY_RUN_TERMINATED,
}) | BOOTSTRAP_KNOWLEDGE_KINDS

KINDS = frozenset(SCHEMA_BOUND_KINDS) | NATIVE_KINDS

# Which payload key carries the record's own identity, per kind. Explicit rather
# than "first id-ish key found": a guessed identity key silently merges two
# different records into one view slot.
RECORD_ID_KEY_BY_KIND = {
    KIND_CAMPAIGN_OPENED: "campaign_id",
    KIND_PROPOSAL_RECORDED: "proposal_id",
    KIND_CANDIDATE_RECORDED: "candidate_id",
    KIND_EVALUATION_EVENT: "event_id",
    KIND_CHAMPION_UPDATED: "branch",
    KIND_RELEASE_PACKAGE_PREPARED: "package_id",
    KIND_OPERATOR_WAIVER_RECORDED: "waiver_id",
    KIND_COMPOSITION_REQUESTED: "request_sha256",
    KIND_COMPOSITION_FAILED: "request_sha256",
    KIND_COMPOSITION_REJECTED: "attempt_sha256",
    KIND_OPERATOR_RELEASE_DRY_RUN_REQUESTED: "request_id",
    KIND_OPERATOR_RELEASE_DRY_RUN_TERMINATED: "terminal_sha256",
    KIND_POST_T0_QUIET_BOUNDARY: "receipt_id",
    KIND_PLANNED_SERVING_ARM_CAPTURED: "measurement_id",
}

# §5.8 storage classes. Only the expirable class may ever be tombstoned:
# invariant 7 says evidence is not evicted, so a tombstone naming a permanent
# class is a policy violation caught at write time, not a storage detail.
STORAGE_CLASSES = frozenset({
    "permanent_in_repo", "permanent_large", "expirable", "never_stored",
})
TOMBSTONABLE_STORAGE_CLASSES = frozenset({"expirable"})


def tombstone_view_key(payload: Mapping[str, Any]) -> str:
    """The identity of one reclamation: content hash AND the path it sat at.

    The hash alone was the key, and it is not an identity. `storage.py` derives
    its own `tombstone_id` from (campaign, path, sha256, kind, rule), so two
    reclamations of BYTE-IDENTICAL trees at two different paths are two records
    there and were ONE slot here — measured: two `expire_artifact` calls, two
    distinct `tombstone_id`s, four TOMBSTONE events, and a `tombstones` view
    holding a single entry that reported only the second path, with
    `check_view_consistency` returning PASS because it recounted by the same
    key it was checking. A receipt view that silently drops a reclamation is
    the §5.8/invariant-8 loss the view exists to make impossible.

    `path` is therefore REQUIRED by `_validate_native_payload`, which is what
    makes this key total.
    """
    return f"{payload.get('artifact_sha256')}@{payload.get('path')}"

# Prose keys stripped from every retrieval result, at every depth (§5.5 item 6).
NARRATIVE_KEYS = frozenset({"narrative"})

#: Bound, not re-compiled. The digest SHAPE has one owner (`schemas`), because a
#: local `re.compile(r"^[0-9a-f]{64}$")` is the first line every re-derived digest
#: validator in this package started with, and two of those forgot to also refuse
#: a placeholder. See the `require` header in `schemas.py`.
_SHA256_RE = schemas.SHA256_RE


def loop_bundle_snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    """Content-address one Bundle snapshot with the journal's canonical JSON."""
    return schemas.content_hash(snapshot)


def validate_loop_bundle_saved_payload(payload: Mapping[str, Any]) -> list:
    """Validate operational Bundle state without granting evidence authority."""
    out: list[str] = []
    allowed_payload = {"schema", "snapshot", "snapshot_sha256", "provenance"}
    extra_payload = sorted(set(payload) - allowed_payload)
    if extra_payload:
        out.append(f"payload: unknown field(s) {extra_payload}")
    if payload.get("schema") != LOOP_BUNDLE_SAVED_SCHEMA:
        out.append(f"schema: must be {LOOP_BUNDLE_SAVED_SCHEMA!r}")
    provenance = payload.get("provenance")
    if provenance not in LOOP_BUNDLE_PROVENANCES:
        out.append(
            f"provenance: required, one of {sorted(LOOP_BUNDLE_PROVENANCES)}"
        )
    snapshot = payload.get("snapshot")
    if not isinstance(snapshot, Mapping):
        out.append("snapshot: required Bundle mapping")
        return out

    schema = snapshot.get("schema")
    common = {"schema", "champion_of_record", "tip", "keeps",
              "compounded_bench_pct"}
    if schema == LOOP_BUNDLE_SNAPSHOT_SCHEMA_V1:
        allowed_snapshot = common | {"keeps_since_serving_gate"}
        required_snapshot = common
        if provenance != "imported_legacy_state":
            out.append("snapshot.schema: v1 is admitted only as imported legacy state")
    elif schema == LOOP_BUNDLE_SNAPSHOT_SCHEMA_V2:
        allowed_snapshot = common | {
            "keeps_since_serving_gate", "measurement_validity",
            "comparison_evidence",
        }
        # comparison_evidence was added after v2 had already been published.  It
        # is optional on recovery, but every new keep writes it.
        required_snapshot = allowed_snapshot - {"comparison_evidence"}
        if provenance != "current_snapshot":
            out.append("snapshot.schema: v2 must use current_snapshot provenance")
    elif schema == LOOP_BUNDLE_SNAPSHOT_SCHEMA_V3:
        allowed_snapshot = common | {
            "keeps_since_serving_gate", "measurement_validity",
            "comparison_evidence", "surface",
        }
        required_snapshot = allowed_snapshot - {"comparison_evidence"}
        if provenance != "current_snapshot":
            out.append("snapshot.schema: v3 must use current_snapshot provenance")
    else:
        allowed_snapshot = set(snapshot)
        required_snapshot = set()
        out.append(
            "snapshot.schema: unsupported; expected legacy v1 or current v2/v3"
        )
    extra_snapshot = sorted(set(snapshot) - allowed_snapshot)
    missing_snapshot = sorted(required_snapshot - set(snapshot))
    if extra_snapshot:
        out.append(f"snapshot: unknown field(s) {extra_snapshot}")
    if missing_snapshot:
        out.append(f"snapshot: missing required field(s) {missing_snapshot}")
    for key in ("champion_of_record", "tip"):
        value = snapshot.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"snapshot.{key}: required and non-empty")
    keeps = snapshot.get("keeps")
    if (not isinstance(keeps, list)
            or any(not isinstance(value, str) or not value.strip()
                   for value in keeps)):
        out.append("snapshot.keeps: required list of non-empty strings")
    gain = snapshot.get("compounded_bench_pct")
    if (not isinstance(gain, (int, float)) or isinstance(gain, bool)
            or not math.isfinite(float(gain))):
        out.append("snapshot.compounded_bench_pct: required finite number")
    cadence = snapshot.get("keeps_since_serving_gate")
    if schema in (LOOP_BUNDLE_SNAPSHOT_SCHEMA_V2,
                  LOOP_BUNDLE_SNAPSHOT_SCHEMA_V3) and cadence is None:
        out.append(
            "snapshot.keeps_since_serving_gate: required non-negative integer in v2"
        )
    elif cadence is not None and (
            not isinstance(cadence, int) or isinstance(cadence, bool)
            or cadence < 0):
        out.append(
            "snapshot.keeps_since_serving_gate: must be a non-negative integer"
        )
    validity = snapshot.get("measurement_validity")
    if schema in (LOOP_BUNDLE_SNAPSHOT_SCHEMA_V2,
                  LOOP_BUNDLE_SNAPSHOT_SCHEMA_V3):
        if validity not in LOOP_BUNDLE_MEASUREMENT_VALIDITIES:
            out.append(
                "snapshot.measurement_validity: required, one of "
                f"{sorted(LOOP_BUNDLE_MEASUREMENT_VALIDITIES)}"
            )
    elif validity is not None:
        out.append("snapshot.measurement_validity: not defined by legacy v1")
    if schema == LOOP_BUNDLE_SNAPSHOT_SCHEMA_V3 \
            and snapshot.get("surface") not in {"cpu", "gpu"}:
        out.append("snapshot.surface: required CPU or GPU surface")
    evidence = snapshot.get("comparison_evidence")
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            out.append("snapshot.comparison_evidence: must be a mapping")
        else:
            allowed_evidence = {"path", "sha256"}
            if set(evidence) != allowed_evidence:
                out.append("snapshot.comparison_evidence: requires exactly path and sha256")
            for key in allowed_evidence:
                value = evidence.get(key)
                if not isinstance(value, str) or not value.strip():
                    out.append(f"snapshot.comparison_evidence.{key}: required non-empty string")
    try:
        expected_digest = loop_bundle_snapshot_digest(snapshot)
    except (TypeError, ValueError) as exc:
        out.append(f"snapshot: cannot be content-hashed: {exc}")
    else:
        digest = payload.get("snapshot_sha256")
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            out.append("snapshot_sha256: required lowercase hex sha256")
        elif digest != expected_digest:
            out.append("snapshot_sha256: must be the content hash of snapshot")
    return out


def _iso_now() -> str:
    """Timezone-aware UTC timestamp; schemas.py rejects naive ones on purpose."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


# =============================================================================
# Entries, defects, shards, cursors
# =============================================================================

@dataclass(frozen=True)
class JournalEntry:
    """One append-only line. `seq` is assigned under the write lock and is the
    journal's ordering truth; `written_at` is diagnostic and never sorted on."""

    event_id: str
    seq: int
    kind: str
    campaign_id: Optional[str]
    record_id: Optional[str]
    written_at: str
    payload: Mapping[str, Any]
    shard_index: int = -1        # where it was read from; -1 when not from disk
    line_number: int = -1

    def envelope(self) -> dict:
        """The exact dict that is serialised to the shard line."""
        return {
            "journal_schema": JOURNAL_ENTRY_SCHEMA,
            "event_id": self.event_id,
            "seq": self.seq,
            "kind": self.kind,
            "campaign_id": self.campaign_id,
            "record_id": self.record_id,
            "written_at": self.written_at,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class JournalDefect:
    """A line that could not be read as a record. Never silently skipped: the
    reader collects these and `read_all()` refuses to return a partial history
    as if it were the whole one."""

    shard_index: int
    line_number: int
    reason: str
    detail: str = ""

    def __str__(self) -> str:  # pragma: no cover - formatting only
        where = f"shard {self.shard_index} line {self.line_number}"
        return f"{where}: {self.reason}{(' — ' + self.detail) if self.detail else ''}"


@dataclass(frozen=True)
class ShardRef:
    index: int
    path: str
    archived: bool


@dataclass(frozen=True)
class TornTail:
    """Bytes at the end of the last shard with no terminating newline — an
    append that was never acknowledged, i.e. a crash mid-write."""

    shard_index: int
    byte_count: int
    sha256: str
    prefix_hex: str


@dataclass(frozen=True)
class ReadReport:
    entries: tuple
    defects: tuple
    torn_tail: Optional[TornTail]


@dataclass(frozen=True)
class Cursor:
    reader_id: str
    last_seq: int
    updated_at: str


@dataclass(frozen=True)
class DurablePublication:
    era: str
    durable_frontier: int
    root_device: int
    root_inode: int
    shard_index: int
    shard_device: int
    shard_inode: int
    shard_size: int
    shard_ctime_ns: int
    shard_mode: int
    shard_nlink: int
    seal_count: int
    seal_head: str


@dataclass(frozen=True)
class DurableFeedBatch:
    entries: tuple[JournalEntry, ...]
    positions: tuple[tuple[int, int, int], ...]
    bytes_read: int
    cursor_frontier: int
    publication: DurablePublication
    proof_pending: bool = False


# =============================================================================
# Derived views (§5.5 item 4) — a pure function of the event list
# =============================================================================

@dataclass(frozen=True)
class Views:
    """Record-level derived state.

    `source_digest` binds the view to the exact event list it was folded from.
    That binding is what lets `check_view_consistency()` return COULD_NOT_CHECK
    instead of a confident PASS when a caller rebuilds from one read (say, a
    base-only one) and asserts against another.

    SUPERSEDED entries are excluded from the fold — the record itself says it was
    replaced. RETRIEVAL_SUPERSEDED entries are NOT excluded: they remain part of
    the record and only the retrieval layer withholds them (§5.5 item 7). The two
    sets are exposed separately so no consumer has to guess which is which.

    THESE VIEWS ARE RECORD-SCOPE, NOT RETRIEVAL-SCOPE. Slot payloads are the raw
    payloads, so they still carry every `narrative` field, including the
    narrative of a belief that has been RETRIEVAL_SUPERSEDED — which is exactly
    the prose invariant 20 exists to keep out of a planning context. Nothing
    here enforces that boundary; `Journal.retrieve()` does. A consumer that
    renders these views into a planner brief must apply
    `strip_narrative()` and `retrieval_superseded_event_ids` itself, or it
    rebuilds the contamination §5.5 item 6 was written against.
    """

    source_digest: str
    entry_count: int
    campaigns: Mapping[str, Mapping[str, Any]]
    proposals: Mapping[str, Mapping[str, Any]]
    candidates: Mapping[str, Mapping[str, Any]]
    evaluations: Mapping[str, Mapping[str, Any]]
    champions: Mapping[str, Mapping[str, Any]]
    release_packages: Mapping[str, Mapping[str, Any]]
    waivers: Mapping[str, Mapping[str, Any]]
    tombstones: Mapping[str, Mapping[str, Any]]
    frontier: tuple
    superseded_event_ids: frozenset
    retrieval_superseded_event_ids: frozenset
    stop_states: tuple

    def cardinalities(self) -> dict:
        return {
            "entries": self.entry_count,
            "campaigns": len(self.campaigns),
            "proposals": len(self.proposals),
            "candidates": len(self.candidates),
            "evaluations": len(self.evaluations),
            "champions": len(self.champions),
            "release_packages": len(self.release_packages),
            "waivers": len(self.waivers),
            "tombstones": len(self.tombstones),
            "frontier": len(self.frontier),
            "stop_states": len(self.stop_states),
        }


def events_digest(events: Sequence[JournalEntry]) -> str:
    """Content hash of the ordered (seq, event_id) spine of an event list."""
    spine = [[int(e.seq), str(e.event_id)] for e in events]
    return schemas.content_hash(spine)


def rebuild_views(events: Sequence[JournalEntry]) -> Views:
    """Fold events into derived views. Pure: no I/O, no clock, no globals.

    Two passes on purpose. Supersession events may arrive AFTER the record they
    supersede, so the superseded set has to be complete before the fold decides
    what to keep; a single streaming pass would leave a superseded record in the
    view whenever the SUPERSEDED event happened to come later, which is always.
    """
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise TypeError(f"events must be a sequence, got {type(events).__name__}")
    for i, entry in enumerate(events):
        if not isinstance(entry, JournalEntry):
            raise TypeError(
                f"events[{i}]: expected JournalEntry, got {type(entry).__name__}"
            )
        if not isinstance(entry.payload, Mapping):
            raise TypeError(
                f"events[{i}].payload: expected a mapping, got "
                f"{type(entry.payload).__name__}"
            )

    ordered = sorted(events, key=lambda e: e.seq)

    superseded: set = set()
    retrieval_superseded: set = set()
    for entry in ordered:
        if entry.kind == KIND_SUPERSEDED:
            target = entry.payload.get("target_event_id")
            if isinstance(target, str):
                superseded.add(target)
        elif entry.kind == KIND_RETRIEVAL_SUPERSEDED:
            target = entry.payload.get("target_event_id")
            if isinstance(target, str):
                retrieval_superseded.add(target)

    campaigns: dict = {}
    proposals: dict = {}
    candidates: dict = {}
    evaluations: dict = {}
    champions: dict = {}
    release_packages: dict = {}
    waivers: dict = {}
    tombstones: dict = {}
    stop_states: list = []

    slot_by_kind = {
        KIND_CAMPAIGN_OPENED: campaigns,
        KIND_PROPOSAL_RECORDED: proposals,
        KIND_CANDIDATE_RECORDED: candidates,
        KIND_EVALUATION_EVENT: evaluations,
        KIND_RELEASE_PACKAGE_PREPARED: release_packages,
        # Waivers are a §7 record with a declared identity key in
        # RECORD_ID_KEY_BY_KIND and a write-time validator, and they were still
        # folded into nothing: an OPERATOR_WAIVER_RECORDED event landed in the
        # journal, got a record_id, and then appeared in no view — while
        # check_view_consistency reported PASS, because it only inspected the
        # five families that HAD slots. §5.6 makes waivers a first-class T3
        # input; a release view that cannot see the active waivers is the wrong
        # view.
        KIND_OPERATOR_WAIVER_RECORDED: waivers,
    }

    for entry in ordered:
        if entry.event_id in superseded:
            continue
        slot = slot_by_kind.get(entry.kind)
        if slot is not None:
            if entry.record_id is None:
                # An identity-less record cannot be folded into a keyed view; it
                # stays in the record and is reported by the consistency check.
                continue
            slot[entry.record_id] = entry.payload
        elif entry.kind == KIND_CHAMPION_UPDATED:
            source_tree = entry.payload.get("source_tree")
            if isinstance(source_tree, str):
                champions[source_tree] = entry.payload
        elif entry.kind == KIND_TOMBSTONE:
            # Keyed by (artifact_sha256, path), not by the hash alone — see
            # `tombstone_view_key`. The write-time validator makes both fields
            # present, so an entry reaching here always has a total key.
            tombstones[tombstone_view_key(entry.payload)] = entry.payload
        elif entry.kind == KIND_STOP_STATE:
            stop_states.append(entry.payload)

    frontier = tuple(sorted(
        candidate_id for candidate_id, record in candidates.items()
        if record.get("status") == "banked"
    ))

    return Views(
        source_digest=events_digest(events),
        entry_count=len(events),
        campaigns=campaigns,
        proposals=proposals,
        candidates=candidates,
        evaluations=evaluations,
        champions=champions,
        release_packages=release_packages,
        waivers=waivers,
        tombstones=tombstones,
        frontier=frontier,
        superseded_event_ids=frozenset(superseded),
        retrieval_superseded_event_ids=frozenset(retrieval_superseded),
        stop_states=tuple(stop_states),
    )


def check_view_consistency(
    events: Sequence[JournalEntry], views: Views
) -> schemas.Check:
    """PASS / FAIL / COULD_NOT_CHECK on "do these views describe these events?".

    The recount here is deliberately written a SECOND time — as set comprehensions
    over the raw events rather than by calling `rebuild_views` again — so the
    check has a chance of disagreeing with the fold. A check that reuses the code
    it is checking can only ever confirm it.

    COULD_NOT_CHECK is a real outcome, not a soft pass: if the views were not
    built from these events (digest mismatch), we have not learned that they are
    consistent, and we have not learned that they are not.
    """
    if not isinstance(views, Views):
        return schemas.Check(
            schemas.COULD_NOT_CHECK,
            (f"views is {type(views).__name__}, not a Views built by rebuild_views()",),
        )
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return schemas.Check(
            schemas.COULD_NOT_CHECK,
            (f"events is {type(events).__name__}, not a sequence of JournalEntry",),
        )
    if any(not isinstance(e, JournalEntry) for e in events):
        return schemas.Check(
            schemas.COULD_NOT_CHECK, ("events contains a non-JournalEntry item",)
        )
    if any(not isinstance(e.payload, Mapping) for e in events):
        return schemas.Check(
            schemas.COULD_NOT_CHECK, ("events contains an entry with a non-mapping "
                                      "payload",)
        )
    if views.source_digest != events_digest(events):
        return schemas.Check(
            schemas.COULD_NOT_CHECK,
            ("views were rebuilt from a different event list than the one being "
             "asserted against (source_digest mismatch) — a base-only read "
             "checked against an all-shard read looks exactly like this",),
        )

    reasons: list = []

    seqs = [e.seq for e in events]
    if sorted(seqs) != seqs:
        reasons.append("events are not in ascending seq order")
    if len(set(seqs)) != len(seqs):
        reasons.append("duplicate seq numbers in the event list")
    ids = [e.event_id for e in events]
    if len(set(ids)) != len(ids):
        reasons.append("duplicate event_id in the event list")

    superseded = {
        e.payload.get("target_event_id") for e in events
        if e.kind == KIND_SUPERSEDED
    }
    superseded.discard(None)
    retrieval_superseded = {
        e.payload.get("target_event_id") for e in events
        if e.kind == KIND_RETRIEVAL_SUPERSEDED
    }
    retrieval_superseded.discard(None)

    known_ids = set(ids)
    dangling = sorted((superseded | retrieval_superseded) - known_ids)
    if dangling:
        reasons.append(
            f"supersession targets that resolve to no event: {dangling}"
        )
    if superseded != set(views.superseded_event_ids):
        reasons.append("superseded_event_ids disagrees with a recount from events")
    if retrieval_superseded != set(views.retrieval_superseded_event_ids):
        reasons.append(
            "retrieval_superseded_event_ids disagrees with a recount from events"
        )

    if views.entry_count != len(events):
        reasons.append(
            f"views.entry_count={views.entry_count} but {len(events)} events were "
            "supplied"
        )

    families = (
        ("campaigns", KIND_CAMPAIGN_OPENED, views.campaigns),
        ("proposals", KIND_PROPOSAL_RECORDED, views.proposals),
        ("candidates", KIND_CANDIDATE_RECORDED, views.candidates),
        ("evaluations", KIND_EVALUATION_EVENT, views.evaluations),
        ("release_packages", KIND_RELEASE_PACKAGE_PREPARED, views.release_packages),
        ("waivers", KIND_OPERATOR_WAIVER_RECORDED, views.waivers),
    )
    for name, kind, view in families:
        expected = {
            e.record_id for e in events
            if e.kind == kind and e.record_id is not None
            and e.event_id not in superseded
        }
        identity_less = [
            e.event_id for e in events if e.kind == kind and e.record_id is None
        ]
        if identity_less:
            reasons.append(
                f"{name}: {len(identity_less)} record(s) carry no record_id and "
                f"cannot be folded into a view: {sorted(identity_less)}"
            )
        # The AutoPilot loss, stated exactly: the journal holds records of this
        # family and the rebuilt view came up empty.
        if expected and not view:
            reasons.append(
                f"{name}: the journal holds {len(expected)} record(s) but the "
                "rebuilt view is EMPTY (§2.5 row 9 — a restart that came up with "
                "an empty frontier lost 232 trials)"
            )
        elif set(view) != expected:
            reasons.append(
                f"{name}: view holds {len(view)} distinct id(s), events name "
                f"{len(expected)}; missing={sorted(expected - set(view))}, "
                f"unexpected={sorted(set(view) - expected)}"
            )

    banked = {
        e.record_id for e in events
        if e.kind == KIND_CANDIDATE_RECORDED and e.record_id is not None
        and e.event_id not in superseded
        and isinstance(e.payload, Mapping) and e.payload.get("status") == "banked"
    }
    # Recomputed against the view's own latest-record-wins semantics: a candidate
    # banked and then re-recorded as rejected is legitimately off the frontier.
    still_banked = {
        candidate_id for candidate_id in banked
        if views.candidates.get(candidate_id, {}).get("status") == "banked"
    }
    if still_banked and not views.frontier:
        reasons.append(
            f"frontier is EMPTY while {len(still_banked)} candidate(s) are banked "
            "in the journal"
        )
    elif set(views.frontier) != still_banked:
        reasons.append(
            f"frontier {sorted(views.frontier)} disagrees with the banked "
            f"candidates {sorted(still_banked)}"
        )

    # Tombstones and stop states were folded by rebuild_views() and inspected by
    # nothing: deleting either fold outright left this checker returning PASS.
    # Tombstones are the §5.8 receipts for every deleted expirable artifact —
    # the one view whose disappearance means evidence went missing unrecorded —
    # so a view that silently drops them is the failure invariants 7 and 8 are
    # written against.
    live_tombstones = [
        e for e in events
        if e.kind == KIND_TOMBSTONE and e.event_id not in superseded
        and isinstance(e.payload, Mapping)
        and isinstance(e.payload.get("artifact_sha256"), str)
    ]
    expected_tombstones = {tombstone_view_key(e.payload) for e in live_tombstones}
    if expected_tombstones and not views.tombstones:
        reasons.append(
            f"tombstones view is EMPTY while the journal holds "
            f"{len(expected_tombstones)} tombstone(s)"
        )
    elif set(views.tombstones) != expected_tombstones:
        reasons.append(
            f"tombstones view covers {len(views.tombstones)} reclamation(s), events "
            f"name {len(expected_tombstones)}; "
            f"missing={sorted(expected_tombstones - set(views.tombstones))}, "
            f"unexpected={sorted(set(views.tombstones) - expected_tombstones)}"
        )
    # A SECOND, independently keyed recount of the same fold. `storage.py` gives
    # every tombstone it writes a content-addressed `tombstone_id` over
    # (campaign, path, sha256, kind, rule) — a strictly finer identity than this
    # module's — and the `intent`/`reclaimed`/`failed` records of ONE reclamation
    # deliberately share it. So when every live tombstone carries one, the count
    # of distinct ids is the count of distinct reclamations, and it must equal
    # the number of view slots. This is the check that catches a key formula
    # which is itself too coarse, rather than confirming it.
    declared_ids = [
        e.payload.get("tombstone_id") for e in live_tombstones
    ]
    if declared_ids and all(isinstance(i, str) and i for i in declared_ids):
        distinct_ids = set(declared_ids)
        if len(distinct_ids) != len(views.tombstones):
            reasons.append(
                f"tombstones view holds {len(views.tombstones)} slot(s) but the "
                f"journal records {len(distinct_ids)} distinct reclamation id(s) "
                f"{sorted(distinct_ids)}: two reclamations collapsed into one "
                "receipt, so one deleted artifact has no visible tombstone"
            )

    expected_stop_states = sum(
        1 for e in events
        if e.kind == KIND_STOP_STATE and e.event_id not in superseded
    )
    if len(views.stop_states) != expected_stop_states:
        reasons.append(
            f"stop_states view holds {len(views.stop_states)} entr(ies) but events "
            f"name {expected_stop_states}"
        )

    champion_trees = {
        e.payload.get("source_tree") for e in events
        if e.kind == KIND_CHAMPION_UPDATED and e.event_id not in superseded
        and isinstance(e.payload, Mapping)
    }
    champion_trees.discard(None)
    if champion_trees and not views.champions:
        reasons.append(
            f"champions view is EMPTY while the journal holds champion records "
            f"for {sorted(champion_trees)}"
        )
    elif set(views.champions) != champion_trees:
        reasons.append(
            f"champions view covers {sorted(views.champions)}, events name "
            f"{sorted(champion_trees)}"
        )

    if reasons:
        return schemas.Check(schemas.FAIL, tuple(reasons))
    return schemas.Check(schemas.PASS)


def assert_views_consistent(
    events: Sequence[JournalEntry],
    views: Views,
    *,
    deliberate_rebase: bool = False,
    rebase_reason: Optional[str] = None,
) -> schemas.Check:
    """BOOTSTRAP §8.2 step 10. Raises unless the views describe the events.

    `deliberate_rebase=True` is the explicit escape for an intentional wipe, and
    it demands a non-empty `rebase_reason` so the intent lands in the record
    rather than in someone's memory of why the frontier was empty that morning.
    It downgrades FAIL to a returned report — it does NOT cover COULD_NOT_CHECK,
    because "I meant to empty the views" is not an answer to "I cannot tell
    whether these views belong to these events".
    """
    check = check_view_consistency(events, views)
    if check.outcome == schemas.PASS:
        return check
    if check.outcome == schemas.COULD_NOT_CHECK:
        raise ViewConsistencyError(
            "view consistency COULD NOT BE CHECKED, which is not permission to "
            "proceed: " + "; ".join(check.reasons)
        )
    if not deliberate_rebase:
        raise ViewConsistencyError(
            "rebuilt views disagree with the journal: " + "; ".join(check.reasons)
        )
    if not isinstance(rebase_reason, str) or not rebase_reason.strip():
        raise ValueError(
            "deliberate_rebase=True requires a non-empty rebase_reason; an "
            "unexplained rebase is indistinguishable from the failure it "
            "suppresses"
        )
    return check


# =============================================================================
# Retrieval (§5.5 items 6 and 7, invariant 20)
# =============================================================================

def strip_narrative(value: Any) -> Any:
    """Recursively drop every `narrative` key.

    Recursive on purpose. `schemas.retrievable_view()` strips the top level,
    which is right for a record whose shape it knows; a journal payload can nest
    prose one level down inside a mechanism or critic block, and a top-level-only
    strip would pass it straight through to the planner.
    """
    if isinstance(value, Mapping):
        return {
            k: strip_narrative(v) for k, v in value.items()
            if k not in NARRATIVE_KEYS
        }
    if isinstance(value, list):
        return [strip_narrative(v) for v in value]
    return value


def retrieval_filter(
    entries: Sequence[JournalEntry],
    *,
    supersession_basis: Sequence[JournalEntry],
    cite_event_ids: Iterable[str] = (),
) -> list:
    """The RETRIEVAL view of a record list: superseded beliefs out, prose out.

    Two withholdings, both from §5.5:
      * an event targeted by SUPERSEDED or RETRIEVAL_SUPERSEDED is withheld — the
        loop has stopped believing it, even though the record keeps it forever;
      * every `narrative` field is stripped, at every depth.

    `cite_event_ids` is the ONLY way prose comes back, and it admits prose for
    exactly the cited events. Citing an event that was retrieval-superseded
    RAISES: that path is precisely how a withdrawn belief would walk back into a
    planning context, and letting it through quietly would rebuild the
    contamination this API exists to prevent.

    `supersession_basis` is REQUIRED, and it is required because the earlier
    signature made this function silently untrue for the most natural way to
    call it. Withholding was derived from `entries` itself, so a caller who
    narrowed the list first — `retrieval_filter([e for e in read_all() if
    e.kind == CANDIDATE_RECORDED])`, an obvious thing to write — dropped the
    RETRIEVAL_SUPERSEDED events out of the very list the withholding was
    computed from, and every withdrawn belief came straight back with the same
    confident shape as a live one. Pass the COMPLETE journal here (normally
    `Journal.read_all()`); `entries` may then be any subset.
    """
    if not isinstance(supersession_basis, Sequence) or isinstance(
        supersession_basis, (str, bytes)
    ):
        raise TypeError(
            "supersession_basis must be the complete journal (a sequence of "
            f"JournalEntry), got {type(supersession_basis).__name__}"
        )
    cited = list(cite_event_ids)
    for event_id in cited:
        if not isinstance(event_id, str):
            raise TypeError(
                f"cite_event_ids must contain strings, got {type(event_id).__name__}"
            )
    cited_set = set(cited)

    withheld: set = set()
    by_id: dict = {}
    for entry in supersession_basis:
        by_id[entry.event_id] = entry
        if entry.kind in (KIND_SUPERSEDED, KIND_RETRIEVAL_SUPERSEDED):
            target = entry.payload.get("target_event_id")
            if isinstance(target, str):
                withheld.add(target)

    unknown = sorted(cited_set - set(by_id))
    if unknown:
        raise RetrievalCitationError(
            f"cited event id(s) do not exist in this journal: {unknown}"
        )
    admission_citations = sorted(eid for eid in cited_set if by_id[eid].kind == KIND_LESSON_ADMISSION_EVALUATED)
    if admission_citations:
        raise RetrievalCitationError("lesson admission is write-only pending AK-PM-11")
    withdrawn = sorted(cited_set & withheld)
    if withdrawn:
        raise RetrievalCitationError(
            f"cited event id(s) were superseded out of retrieval and may not be "
            f"cited back in: {withdrawn}"
        )

    out: list = []
    for entry in entries:
        if entry.event_id in withheld or entry.kind == KIND_LESSON_ADMISSION_EVALUATED:
            continue
        payload = dict(entry.payload)
        if entry.event_id not in cited_set:
            payload = strip_narrative(payload)
        out.append({
            "event_id": entry.event_id,
            "seq": entry.seq,
            "kind": entry.kind,
            "campaign_id": entry.campaign_id,
            "record_id": entry.record_id,
            "written_at": entry.written_at,
            "payload": payload,
        })
    return out


# =============================================================================
# Native payload validators
# =============================================================================

# One handler per KIND (or per group of kinds sharing a validator). Each takes
# (kind, payload) with `payload` already known to be a Mapping and returns the
# list of violation strings. `_NATIVE_VALIDATORS` is the registry; adding a new
# event kind means adding a handler and one registry entry.


def _validate_lesson_admission_evaluated(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .lesson_admission import violations
    else:
        from autokernel.lesson_admission import violations
    out.extend(violations(payload))
    return out


def _validate_enrollment(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop import enrollment_journal
    else:
        from autokernel.loop import enrollment_journal
    try:
        enrollment_journal.validate_event(payload)
    except enrollment_journal.EnrollmentRefused as exc:
        out.append(f"enrollment event: {exc}")
    return out


def _validate_loop_phase(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop import phase_journal
    else:
        from autokernel.loop import phase_journal
    try:
        phase_journal.validate(payload)
    except phase_journal.PhaseJournalError as exc:
        out.append(f"phase event: {exc}")
    return out


def _validate_a2_runtime_execution_unit_record(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    # AKU-04f additive versioned branch: per-unit intent/permit records (v2). Digest and
    # field validation here; chain/permit validation happens in replay (project_unit).
    if __package__:
        from .loop.a2_unit_permit import A2UnitRefused, validate_record
    else:
        from autokernel.loop.a2_unit_permit import A2UnitRefused, validate_record
    try:
        validate_record(payload)
    except A2UnitRefused as exc:
        out.append(f"A2 unit record: {exc}")
    return out


def _validate_a2_runtime_execution_transition(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.a2_execution_state import A2ExecutionStateRefused, validate_transition
    else:
        from autokernel.loop.a2_execution_state import A2ExecutionStateRefused, validate_transition
    try:
        validate_transition(payload)
    except A2ExecutionStateRefused as exc:
        out.append(f"A2 runtime execution transition: {exc}")
    return out


def _validate_unified_driver_child_accounted_group(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop import operation_accounting as oa
    else:
        from autokernel.loop import operation_accounting as oa
    try:
        {KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED: oa.validate_child_record,
         KIND_UNIFIED_DRIVER_CHILD_INTENT: oa.validate_child_intent,
         KIND_UNIFIED_DRIVER_CHILD_INTENT_RESOLVED: oa.validate_intent_resolution,
         }[kind](payload)
    except oa.OperationAccountingRefused as exc:
        out.append(f"unified driver child accounting: {exc}")
    return out


def _validate_unified_driver_settled_settled_v2(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.operation_accounting import validate_settled_v2
    else:
        from autokernel.loop.operation_accounting import validate_settled_v2
    out.extend(validate_settled_v2(payload))
    return out


def _validate_unified_driver_transition(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    expected = {"schema", "catalog_id", "campaign_id", "config_generation",
                "config_digest", "supervisor_incarnation", "catalog", "selection",
                "prior_projection_digest", "after_projection_digest", "transition_id"}
    if kind == KIND_UNIFIED_DRIVER_SETTLED:
        expected = (expected - {"catalog"}) | {"receipt", "outcome", "terminal_refs"}
    if set(payload) != expected:
        out.append("payload: unified driver transition has missing/unknown fields")
    wanted_schema = (UNIFIED_DRIVER_ISSUED_SCHEMA if kind == KIND_UNIFIED_DRIVER_ISSUED
                     else UNIFIED_DRIVER_SETTLED_SCHEMA)
    if payload.get("schema") != wanted_schema:
        out.append(f"schema: must be {wanted_schema!r}")
    for name in ("catalog_id", "config_digest", "prior_projection_digest",
                 "after_projection_digest", "transition_id"):
        if not isinstance(payload.get(name), str) or not _SHA256_RE.fullmatch(payload[name]):
            out.append(f"{name}: required lowercase SHA-256")
    if not isinstance(payload.get("campaign_id"), str) or not payload.get("campaign_id"):
        out.append("campaign_id: required non-empty text")
    for name in ("config_generation", "supervisor_incarnation"):
        if (not isinstance(payload.get(name), int) or isinstance(payload.get(name), bool)
                or payload[name] < 1):
            out.append(f"{name}: required positive integer")
    if kind == KIND_UNIFIED_DRIVER_ISSUED and not isinstance(payload.get("catalog"), Mapping):
        out.append("catalog: required mapping")
    if not isinstance(payload.get("selection"), Mapping):
        out.append("selection: required mapping")
    if kind == KIND_UNIFIED_DRIVER_SETTLED:
        if not isinstance(payload.get("receipt"), Mapping):
            out.append("receipt: required mapping")
        if payload.get("outcome") not in {"valid_comparison", "invalid", "failed",
                                           "prerequisite", "calibration", "validation",
                                           "reject_audit", "maintenance"}:
            out.append("outcome: unsupported")
        refs = payload.get("terminal_refs")
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(item, str) or not item for item in refs)
                or len(refs) != len(set(refs))):
            out.append("terminal_refs: required unique nonempty strings")
    try:
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        out.append(f"payload: non-canonical JSON value: {exc}")
    return out


def _validate_actor_preparation(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.actor_preparation_state import ActorStateRefused, validate_event
    else:
        from autokernel.loop.actor_preparation_state import ActorStateRefused, validate_event
    try:
        validate_event(payload)
    except ActorStateRefused as exc:
        out.append(f"payload: invalid actor preparation event: {exc}")
    return out


def _validate_worker_lifecycle_group(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.worker_lifecycle import (
            LifecycleRefused, validate_acquisition_transition, validate_command_transition_v2,
            validate_event,
        )
    else:
        from autokernel.loop.worker_lifecycle import (
            LifecycleRefused, validate_acquisition_transition, validate_command_transition_v2,
            validate_event,
        )
    refusal = LifecycleRefused
    if kind == KIND_CAMPAIGN_COMMAND_V3:
        if __package__:
            from .loop.campaign_command_v2 import CommandV2Refused, validate_transition
        else:
            from autokernel.loop.campaign_command_v2 import CommandV2Refused, validate_transition
        refusal = CommandV2Refused
    try:
        if kind == KIND_WORKER_LIFECYCLE:
            validate_event(payload)
        elif kind == KIND_WORKER_ACQUISITION:
            validate_acquisition_transition(payload)
        elif kind == KIND_CAMPAIGN_COMMAND_V2:
            validate_command_transition_v2(payload)
        else:
            validate_transition(payload)
    except refusal as exc:
        out.append(f"lifecycle/control event: {exc}")
    return out


def _validate_maintenance_execution(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.maintenance_execution import MaintenanceExecutionRefused, validate_event
    else:
        from autokernel.loop.maintenance_execution import MaintenanceExecutionRefused, validate_event
    try:
        validate_event(payload)
    except MaintenanceExecutionRefused as exc:
        out.append(f"maintenance execution event: {exc}")
    return out


def _validate_retention_catalog_installed(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if __package__:
        from .loop.native_retention_catalog import NativeRetentionCatalogRefused, validate_install_event
    else:
        from autokernel.loop.native_retention_catalog import NativeRetentionCatalogRefused, validate_install_event
    try:
        validate_install_event(payload)
    except NativeRetentionCatalogRefused as exc:
        out.append(f"retention catalog event: {exc}")
    return out


def _validate_retention_owner_recorded(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    mod = importlib.import_module((__package__ or "autokernel") + ".loop.retention_owner_journal")
    try:
        mod.validate(payload)
    except ValueError as exc:
        out.append(f"retention owner journal event: {exc}")
    return out


def _validate_planned_serving_arm_captured(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    capture_schema = payload.get("schema")
    is_v2 = capture_schema == PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V2
    is_v3 = capture_schema == PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V3
    expected = {"schema", "measurement_id", "carrier", "artifact"}
    if set(payload) != expected:
        out.append("payload: native capture has missing/unknown fields")
    if capture_schema not in {
            PLANNED_SERVING_ARM_CAPTURE_SCHEMA,
            PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V2,
            PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V3}:
        out.append(
            "schema: must be a supported planned-serving capture schema")
    measurement_id = payload.get("measurement_id")
    if not isinstance(measurement_id, str) or not _SHA256_RE.fullmatch(measurement_id):
        out.append("measurement_id: required lowercase SHA-256")
    artifact = payload.get("artifact")
    if (not isinstance(artifact, Mapping)
            or set(artifact) != {"locator", "sha256", "verified"}
            or not isinstance(artifact.get("locator"), str)
            or not artifact.get("locator")
            or not isinstance(artifact.get("sha256"), str)
            or not _SHA256_RE.fullmatch(artifact.get("sha256", ""))
            or artifact.get("verified") is not True):
        out.append("artifact: requires exact locator/sha256/verified receipt")
    carrier = payload.get("carrier")
    carrier_fields = {
        "schema", "producer", "measurement_id", "arm", "arm_locator", "plan",
        "prompt_manifest", "prompt_manifest_digest", "lineage_id",
        "comparison_identities", "source_identity", "capture_context",
        "admissible_view", "raw_artifacts", "environment_verdicts", "status",
        "diagnostic_reason", "measurement", "claim", "category", "phase",
        "record_class", "intended_use", "protocol_id", "protocol_status",
        "instrument_id", "interval", "carrier_digest",
    }
    if is_v2 or is_v3:
        carrier_fields |= {"loaded_instrument", "lifecycle_observations"}
    if is_v3:
        carrier_fields |= {"original_arm_capture", "parent_final_trial"}
    if not isinstance(carrier, Mapping) or set(carrier) != carrier_fields:
        out.append("carrier: native carrier has missing/unknown fields")
    else:
        if (carrier.get("schema") != capture_schema
                or carrier.get("measurement_id") != measurement_id):
            out.append("carrier: schema/measurement_id binding mismatch")
        producer = ("epyc.autokernel.measurement_capture/v3" if is_v3 else
                    "epyc.autokernel.measurement_capture/v2" if is_v2 else
                    "epyc.autokernel.measurement_capture/v1")
        if carrier.get("producer") != producer:
            out.append("carrier.producer: unsupported producer")
        final_digest = None
        original = carrier.get("original_arm_capture")
        if is_v3:
            final = carrier.get("parent_final_trial")
            if (not isinstance(final, Mapping)
                    or set(final) != {"schema", "artifact", "digest"}
                    or final.get("schema") != "epyc.autokernel.parent_final_trial_reference.v1"
                    or not isinstance(final.get("digest"), str)
                    or not _SHA256_RE.fullmatch(final.get("digest", ""))):
                out.append("carrier.parent_final_trial: invalid closed reference")
            else:
                final_digest = final["digest"]
            if (not isinstance(original, Mapping)
                    or set(original) != {"measurement_id", "carrier_digest", "artifact"}
                    or any(not isinstance(original.get(field), str)
                           or not _SHA256_RE.fullmatch(original.get(field, ""))
                           for field in ("measurement_id", "carrier_digest"))):
                out.append("carrier.original_arm_capture: invalid closed reference")
            # Shape checks only: the native final owner separately reopens
            # original issuance/artifact bytes before any new append.
            for name, reference in (("parent_final_trial", final),
                                    ("original_arm_capture", original)):
                receipt = reference.get("artifact") if isinstance(reference, Mapping) else None
                if (not isinstance(receipt, Mapping)
                        or set(receipt) != {"locator", "sha256", "verified"}
                        or not isinstance(receipt.get("locator"), str)
                        or not receipt.get("locator")
                        or not isinstance(receipt.get("sha256"), str)
                        or not _SHA256_RE.fullmatch(receipt.get("sha256", ""))
                        or receipt.get("verified") is not True):
                    out.append(f"carrier.{name}.artifact: invalid closed receipt")
        if (not isinstance(carrier.get("arm"), str)
                or carrier.get("arm") not in {"anchor", "candidate"}):
            out.append("carrier.arm: must be anchor or candidate")
        context = carrier.get("capture_context")
        plan = carrier.get("plan")
        if not isinstance(context, Mapping) or not isinstance(plan, Mapping):
            out.append("carrier: plan and capture_context must be objects")
        else:
            context_fields = {
                "campaign_id", "config_digest", "supervisor_id",
                "supervisor_incarnation", "config_generation", "worker_id",
                "worker_incarnation", "grant_id", "container_id", "lineage_id",
                "instrument_id", "protocol_id", "protocol_status",
                "source_identities",
            }
            if set(context) != context_fields:
                out.append("carrier.capture_context: missing/unknown fields")
            campaign_id = context.get("campaign_id")
            generation = context.get("config_generation")
            incarnation = context.get("supervisor_incarnation")
            if (not isinstance(campaign_id, str) or not campaign_id
                    or plan.get("campaign_id") != campaign_id):
                out.append("carrier: plan/capture campaign binding is invalid")
            if (not isinstance(generation, int) or isinstance(generation, bool)
                    or generation < 1 or not isinstance(incarnation, int)
                    or isinstance(incarnation, bool) or incarnation < 1):
                out.append("carrier: config/supervisor generation is invalid")
            arm = carrier.get("arm")
            lineage = carrier.get("lineage_id")
            try:
                plan_digest = schemas.content_hash(dict(plan))
                identity = {"producer": producer,
                            "plan_digest": plan_digest, "lineage_id": lineage,
                            "arm": arm}
                if is_v2 or is_v3:
                    loaded = carrier.get("loaded_instrument")
                    identity |= {"capture_schema": capture_schema,
                                 "instrument_identity_sha256": (
                                     loaded.get("identity_sha256")
                                     if isinstance(loaded, Mapping) else None)}
                if is_v3:
                    original_identity = identity | {
                        "producer": "epyc.autokernel.measurement_capture/v2",
                        "capture_schema": PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V2}
                    if (not isinstance(original, Mapping)
                            or original.get("measurement_id") != schemas.content_hash(original_identity)):
                        out.append("carrier.original_arm_capture: original identity binding is invalid")
                    identity["parent_final_trial_digest"] = final_digest
                expected_measurement_id = schemas.content_hash(identity)
            except Exception:
                expected_measurement_id = None
                plan_digest = None
            expected_locator = (f"parent-final-serving:{plan_digest}:{lineage}:{arm}:{final_digest}"
                                if is_v3 else f"planned-serving:{plan_digest}:{lineage}:{arm}")
            if (not isinstance(lineage, str) or not lineage
                    or context.get("lineage_id") != lineage
                    or expected_measurement_id != measurement_id
                    or carrier.get("arm_locator") != expected_locator):
                out.append("carrier: measurement/arm locator binding is invalid")
            manifest = carrier.get("prompt_manifest")
            manifest_digest = carrier.get("prompt_manifest_digest")
            if isinstance(manifest, Mapping):
                manifest_body = dict(manifest)
                declared = manifest_body.pop("digest", None)
                try:
                    actual_manifest_digest = schemas.content_hash(manifest_body)
                except Exception:
                    actual_manifest_digest = None
            else:
                declared = actual_manifest_digest = None
            if (not isinstance(manifest_digest, str)
                    or manifest_digest != declared
                    or manifest_digest != actual_manifest_digest):
                out.append("carrier: prompt manifest digest is invalid")
        if (not isinstance(carrier.get("comparison_identities"), Mapping)
                or set(carrier["comparison_identities"]) != {"anchor", "candidate"}
                or not isinstance(carrier.get("plan"), Mapping)
                or not isinstance(carrier.get("raw_artifacts"), list)
                or not carrier["raw_artifacts"]
                or not isinstance(carrier.get("admissible_view"), Mapping)
                or not isinstance(carrier.get("environment_verdicts"), list)):
            out.append("carrier: identity/view/raw/environment structure is invalid")
        elif (carrier["comparison_identities"].get("anchor") !=
              carrier["plan"].get("anchor_identity")
              or carrier["comparison_identities"].get("candidate") !=
              carrier["plan"].get("candidate_identity")):
            out.append("carrier: comparison identities differ from frozen plan")
        digest = carrier.get("carrier_digest")
        body = dict(carrier)
        body.pop("carrier_digest", None)
        try:
            expected_digest = schemas.content_hash(body)
        except Exception:
            expected_digest = None
        if (not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest)
                or digest != expected_digest):
            out.append("carrier_digest: does not bind canonical carrier")
    return out


def _validate_superseded_group(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    target = payload.get("target_event_id")
    if not isinstance(target, str) or not target:
        out.append("target_event_id: required, must be a non-empty event id")
    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        out.append(
            "reason: required and non-empty — supersession without a stated "
            "reason is indistinguishable from a deletion (invariant 8)"
        )
    if kind == KIND_SUPERSEDED:
        replacement = payload.get("superseded_by")
        if replacement is not None and not isinstance(replacement, str):
            out.append("superseded_by: must be null or an event id")
    else:
        receipt = payload.get("receipt")
        if not isinstance(receipt, str) or not receipt.strip():
            out.append(
                "receipt: required and non-empty — §19.3 requires a receipt "
                "on every suppressing entry, not a confident sentence"
            )
    return out


def _validate_tombstone(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    artifact = payload.get("artifact_sha256")
    if not isinstance(artifact, str) or not _SHA256_RE.match(artifact):
        out.append("artifact_sha256: required, lowercase hex sha256")
    storage_class = payload.get("storage_class")
    if storage_class not in STORAGE_CLASSES:
        out.append(
            f"storage_class: required, one of {sorted(STORAGE_CLASSES)}"
        )
    elif storage_class not in TOMBSTONABLE_STORAGE_CLASSES:
        out.append(
            f"storage_class: {storage_class!r} may not be tombstoned; only "
            f"{sorted(TOMBSTONABLE_STORAGE_CLASSES)} expires (invariant 7 — "
            "evidence is never evicted)"
        )
    size = payload.get("size_bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        out.append("size_bytes: required, a non-negative integer")
    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        out.append("reason: required and non-empty")
    # REQUIRED, and it was optional. The receipt view is keyed by
    # (artifact_sha256, path) because the hash alone merges two reclamations
    # of byte-identical trees into one slot; a tombstone that cannot say
    # WHICH path was removed cannot be told apart from another one, which is
    # the same "records that something was removed but not WHAT" failure
    # `storage.plan_expiry` already refuses. `storage` always supplies it.
    path = payload.get("path")
    if not isinstance(path, str) or not path.strip():
        out.append(
            "path: required and non-empty — a tombstone that does not name "
            "the path it reclaimed is indistinguishable from another "
            "reclamation of byte-identical bytes (see tombstone_view_key)"
        )
    elif not path.startswith("/"):
        out.append(f"path: {path!r} must be absolute")
    return out


def _validate_preflight_attestation(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    # Mirrors `preflight.PreflightResult.__post_init__` deliberately: the
    # durable record must not be able to say less than the in-memory object
    # it came from. A FAIL that cannot name what and whose is unactionable,
    # and a COULD_NOT_CHECK that cannot say why is a soft pass in disguise.
    verdict = payload.get("verdict")
    if verdict not in (schemas.PASS, schemas.FAIL, schemas.COULD_NOT_CHECK):
        out.append(
            f"verdict: required, one of "
            f"{sorted((schemas.PASS, schemas.FAIL, schemas.COULD_NOT_CHECK))}"
        )
    for key in ("basis", "observed_at"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    scope = payload.get("scope")
    if not isinstance(scope, Mapping):
        out.append("scope: required, the mapping the preflight attested over")
    elif not isinstance(scope.get("label"), str) or not scope["label"].strip():
        out.append("scope.label: required and non-empty")
    findings = payload.get("findings")
    reasons = payload.get("reasons")
    if findings is not None and not isinstance(findings, list):
        out.append("findings: must be a list when present")
    if reasons is not None and not isinstance(reasons, list):
        out.append("reasons: must be a list when present")
    if verdict == schemas.FAIL and not findings:
        out.append(
            "findings: a FAIL attestation must name at least one finding "
            "(what is running, and whose)"
        )
    if verdict == schemas.COULD_NOT_CHECK and not reasons:
        out.append(
            "reasons: a COULD_NOT_CHECK attestation must say why it could "
            "not check — inability to evaluate is a third outcome, not a pass"
        )
    return out


def _validate_campaign_supervisor_event(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    required = {"schema", "event", "campaign_id", "config_generation",
                "config_digest", "supervisor_incarnation", "stream_epoch",
                "control_revision", "data"}
    missing = sorted(required - set(payload))
    extra = sorted(set(payload) - required)
    if missing:
        out.append(f"missing required field(s) {missing}")
    if extra:
        out.append(f"unknown field(s) {extra}")
    event = payload.get("event")
    if not isinstance(event, str) or event not in CAMPAIGN_SUPERVISOR_EVENTS:
        out.append(f"event: must be one of {sorted(CAMPAIGN_SUPERVISOR_EVENTS)}")
    schema = payload.get("schema")
    if schema in {CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V2,
                  CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V3}:
        if event != "START":
            out.append("schema: versioned supervisor schema is restricted to START")
    elif schema != CAMPAIGN_SUPERVISOR_EVENT_SCHEMA:
        out.append(
            "schema: must be the v1 supervisor schema or a versioned START schema")
    for key in ("campaign_id", "config_digest"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    digest_value = payload.get("config_digest")
    if isinstance(digest_value, str) and not _SHA256_RE.match(digest_value):
        out.append("config_digest: required lowercase hex sha256")
    for key in ("config_generation", "supervisor_incarnation", "stream_epoch"):
        value = payload.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            out.append(f"{key}: required positive integer")
    revision = payload.get("control_revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        out.append("control_revision: required non-negative integer")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        out.append("data: required mapping")
    elif payload.get("event") == "START":
        expected = {"desired_state", "observed_state", "prerequisite_reason",
                    "lock_identity"}
        if set(data) != expected:
            out.append("data: START requires exactly desired_state, observed_state, "
                       "prerequisite_reason, lock_identity")
        desired_state = data.get("desired_state")
        if not isinstance(desired_state, str) or desired_state not in {
                "paused", "running", "drained"}:
            out.append("data.desired_state: invalid")
        observed_state = data.get("observed_state")
        allowed_observed = {
            "paused", "running", "drained", "waiting_prerequisite"}
        if schema == CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V2:
            allowed_observed |= {"pausing", "draining", "ownership_unresolved"}
        if not isinstance(observed_state, str) \
                or observed_state not in allowed_observed:
            out.append("data.observed_state: invalid")
        reason = data.get("prerequisite_reason")
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            out.append("data.prerequisite_reason: must be null or non-empty string")
        identity = data.get("lock_identity")
        identity_fields = {"dev", "ino", "uid", "nlink", "mode", "size"}
        if not isinstance(identity, Mapping) or set(identity) != identity_fields:
            out.append("data.lock_identity: malformed object identity")
        elif any(not isinstance(identity.get(key), int)
                 or isinstance(identity.get(key), bool) or identity[key] < 0
                 for key in identity_fields):
            out.append("data.lock_identity: fields must be non-negative integers")
    elif payload.get("event") == "CONTROL_ACCEPTED":
        expected = {"request_id", "command", "desired_state", "observed_state",
                    "prerequisite_reason", "result"}
        if set(data) != expected:
            out.append(f"data: CONTROL_ACCEPTED fields differ from {sorted(expected)}")
        command = data.get("command")
        command_fields = {"schema", "campaign_id", "config_generation", "request_id",
                          "operation", "payload", "payload_digest",
                          "expected_control_revision"}
        if not isinstance(command, Mapping) or set(command) != command_fields:
            out.append("data.command: malformed strict command object")
        else:
            if command.get("schema") != "epyc.autokernel.campaign_command.v1":
                out.append("data.command.schema: unsupported")
            operation = command.get("operation")
            valid_operation = (isinstance(operation, str)
                               and operation in {"pause", "resume", "drain"})
            if not valid_operation:
                out.append("data.command.operation: invalid")
            if not isinstance(command.get("payload"), Mapping) or command.get("payload"):
                out.append("data.command.payload: must be empty mapping")
            for key in ("campaign_id", "request_id", "payload_digest"):
                value = command.get(key)
                if not isinstance(value, str) or not value.strip():
                    out.append(f"data.command.{key}: required non-empty string")
            command_digest = command.get("payload_digest")
            if isinstance(command_digest, str) and not _SHA256_RE.match(command_digest):
                out.append("data.command.payload_digest: required lowercase hex sha256")
            for key, minimum in (("config_generation", 1),
                                 ("expected_control_revision", 0)):
                value = command.get(key)
                if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                    out.append(f"data.command.{key}: invalid integer")
            if valid_operation \
                    and isinstance(command.get("payload"), Mapping) \
                    and not command.get("payload") \
                    and isinstance(command.get("campaign_id"), str) \
                    and isinstance(command.get("config_generation"), int) \
                    and not isinstance(command.get("config_generation"), bool):
                digest = schemas.content_hash({
                    "operation": operation, "payload": dict(command.get("payload", {})),
                    "campaign_id": command["campaign_id"],
                    "config_generation": command["config_generation"],
                })
                if command.get("payload_digest") != digest:
                    out.append("data.command.payload_digest: semantic digest mismatch")
            if command.get("campaign_id") != payload.get("campaign_id"):
                out.append("data.command.campaign_id: does not match event")
            if command.get("config_generation") != payload.get("config_generation"):
                out.append("data.command.config_generation: does not match event")
        result = data.get("result")
        result_fields = {"request_id", "operation", "payload_digest", "accepted",
                         "completed", "control_revision", "desired_state",
                         "observed_state", "prerequisite_reason"}
        if not isinstance(result, Mapping) or set(result) != result_fields:
            out.append("data.result: malformed strict result object")
        else:
            for key in ("accepted", "completed"):
                if not isinstance(result.get(key), bool):
                    out.append(f"data.result.{key}: required boolean")
            if result.get("accepted") is not True:
                out.append("data.result.accepted: CONTROL_ACCEPTED must be true")
            revision = result.get("control_revision")
            if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
                out.append("data.result.control_revision: invalid")
            for key in ("request_id", "operation", "payload_digest", "desired_state",
                        "observed_state"):
                if result.get(key) != data.get(key) and key in data:
                    out.append(f"data.result.{key}: does not match transition")
            if isinstance(command, Mapping):
                for key in ("request_id", "operation", "payload_digest"):
                    if result.get(key) != command.get(key):
                        out.append(f"data.result.{key}: does not match command")
                operation = command.get("operation")
                expected_desired = ({"pause": "paused", "resume": "running",
                                     "drain": "drained"}.get(operation)
                                    if isinstance(operation, str) else None)
                if data.get("desired_state") != expected_desired:
                    out.append("data.desired_state: does not match operation")
                observed = data.get("observed_state")
                valid_observed = (
                    isinstance(observed, str)
                    and ((operation == "pause" and observed == "paused")
                         or (operation == "drain" and observed == "drained")
                         or (operation == "resume"
                             and observed in {"running", "waiting_prerequisite"}))
                )
                if not valid_observed:
                    out.append("data.observed_state: does not match operation")
                expected_completed = (isinstance(operation, str)
                                      and (operation in {"pause", "drain"}
                                           or (operation == "resume"
                                               and data.get("observed_state") == "running")))
                if result.get("completed") is not expected_completed:
                    out.append("data.result.completed: inconsistent with transition")
                reason = data.get("prerequisite_reason")
                expects_reason = (operation == "resume"
                                  and observed == "waiting_prerequisite")
                if ((expects_reason and
                     (not isinstance(reason, str) or not reason.strip()))
                        or (not expects_reason and reason is not None)):
                    out.append(
                        "data.prerequisite_reason: inconsistent with transition")
            if result.get("prerequisite_reason") != data.get("prerequisite_reason"):
                out.append("data.result.prerequisite_reason: does not match transition")
        if data.get("request_id") != (command.get("request_id")
                                       if isinstance(command, Mapping) else None):
            out.append("data.request_id: does not match command")
        for key in ("desired_state", "observed_state"):
            state = data.get(key)
            allowed = ({"paused", "running", "drained"}
                       if key == "desired_state" else
                       {"paused", "running", "drained", "waiting_prerequisite"})
            if not isinstance(state, str) or state not in allowed:
                out.append(f"data.{key}: invalid")
        reason = data.get("prerequisite_reason")
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            out.append("data.prerequisite_reason: must be null or non-empty string")
    return out


def _validate_candidate_transaction(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    required = {"schema", "phase", "campaign_id", "config_generation",
                "config_digest", "supervisor_incarnation", "transaction_id",
                "operation", "payload_digest", "data"}
    missing = sorted(required - set(payload))
    extra = sorted(set(payload) - required)
    if missing:
        out.append(f"missing required field(s) {missing}")
    if extra:
        out.append(f"unknown field(s) {extra}")
    if payload.get("schema") != CANDIDATE_TRANSACTION_SCHEMA:
        out.append(f"schema: must be {CANDIDATE_TRANSACTION_SCHEMA!r}")
    phase = payload.get("phase")
    if not isinstance(phase, str) or phase not in CANDIDATE_TRANSACTION_PHASES:
        out.append(f"phase: must be one of {sorted(CANDIDATE_TRANSACTION_PHASES)}")
    operation = payload.get("operation")
    if (not isinstance(operation, str)
            or operation not in CANDIDATE_TRANSACTION_OPERATIONS):
        out.append(
            f"operation: must be one of {sorted(CANDIDATE_TRANSACTION_OPERATIONS)}")
    for key in ("campaign_id", "transaction_id"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required non-empty string")
    for key in ("config_digest", "payload_digest"):
        value = payload.get(key)
        if not isinstance(value, str) or not _SHA256_RE.match(value):
            out.append(f"{key}: required lowercase hex sha256")
    for key in ("config_generation", "supervisor_incarnation"):
        value = payload.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            out.append(f"{key}: required positive integer")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        out.append("data: required mapping")
    elif phase == "INTENT":
        expected = {"expected_state_digest", "operation_payload",
                    "prepared_objects", "prepared_refs"}
        if set(data) != expected:
            out.append(f"data: INTENT fields differ from {sorted(expected)}")
        expected_state = data.get("expected_state_digest")
        if (expected_state is not None and
                (not isinstance(expected_state, str)
                 or not _SHA256_RE.match(expected_state))):
            out.append("data.expected_state_digest: must be null or sha256")
        operation_payload = data.get("operation_payload")
        if not isinstance(operation_payload, Mapping):
            out.append("data.operation_payload: required mapping")
        elif isinstance(operation, str) \
                and operation in CANDIDATE_TRANSACTION_OPERATIONS:
            operation_fields = {
                "init": {"state", "manifest"},
                "integrate": {"previous", "candidate", "threshold_signal",
                              "integration_request_id"},
                "start_batch": {"batch", "row_set", "candidate", "comparator"},
                "record_row": {"batch_id", "row_set", "row_state"},
                "complete_batch": {"batch"},
                "advance_validated": {"verifier_id", "batch", "row_set",
                                      "candidate", "comparator", "loo_plans",
                                      "loo_results"},
            }[operation]
            if operation == "integrate" and "enrollment" in operation_payload:
                # AKU-10i: opt-in versioned enrollment INTENT; legacy shape unchanged.
                operation_fields = operation_fields | {"enrollment"}
                if __package__:
                    from .loop import build_enrollment as _enroll
                else:
                    from autokernel.loop import build_enrollment as _enroll
                try:
                    if _enroll.validate_record(
                            operation_payload["enrollment"])["event"] != "INTENT":
                        out.append("data.operation_payload.enrollment: must be INTENT")
                except _enroll.EnrollmentRefused as exc:
                    out.append(f"data.operation_payload.enrollment: {exc}")
            if operation in {"start_batch", "advance_validated"} \
                    and "composed" in operation_payload:
                # AKX-P3a: opt-in composed census evidence; legacy shape unchanged.
                operation_fields = operation_fields | {"composed"}
            if operation == "complete_batch" and "composed" in operation_payload:
                operation_fields = operation_fields | {"composed", "row_set", "candidate"}
            if set(operation_payload) != operation_fields:
                out.append(
                    f"data.operation_payload: {operation} fields differ from "
                    f"{sorted(operation_fields)}")
            mapping_fields = operation_fields - {
                "threshold_signal", "integration_request_id", "batch_id",
                "verifier_id",
            }
            for key in mapping_fields:
                if not isinstance(operation_payload.get(key), Mapping):
                    out.append(f"data.operation_payload.{key}: required mapping")
            for key in operation_fields & {
                    "integration_request_id", "batch_id", "verifier_id"}:
                value = operation_payload.get(key)
                if not isinstance(value, str) or not value.strip():
                    out.append(f"data.operation_payload.{key}: invalid")
            if operation == "integrate" \
                    and not isinstance(operation_payload.get("threshold_signal"), bool):
                out.append(
                    "data.operation_payload.threshold_signal: required boolean")
        objects = data.get("prepared_objects")
        if not isinstance(objects, list):
            out.append("data.prepared_objects: required list")
        else:
            allowed_object_kinds = {
                "manifest", "row-set", "batch", "row-state", "loo-plan",
                "loo-result", "state", "enrollment",
            }
            for index, item in enumerate(objects):
                if (not isinstance(item, Mapping)
                        or set(item) != {"kind", "digest"}
                        or not isinstance(item.get("kind"), str)
                        or item["kind"] not in allowed_object_kinds
                        or not isinstance(item.get("digest"), str)
                        or not _SHA256_RE.match(item["digest"])):
                    out.append(f"data.prepared_objects[{index}]: malformed")
        refs = data.get("prepared_refs")
        if not isinstance(refs, list):
            out.append("data.prepared_refs: required list")
        else:
            ref_fields = {"repo_id", "ref", "commit", "tree", "object_format"}
            for index, ref in enumerate(refs):
                if not isinstance(ref, Mapping) or set(ref) != ref_fields:
                    out.append(f"data.prepared_refs[{index}]: malformed")
                    continue
                for key in ref_fields:
                    if not isinstance(ref.get(key), str) or not ref[key]:
                        out.append(f"data.prepared_refs[{index}].{key}: invalid")
                ref_name = ref.get("ref")
                if isinstance(ref_name, str) \
                        and not ref_name.startswith("refs/autokernel/candidates/"):
                    out.append(
                        f"data.prepared_refs[{index}].ref: outside owned namespace")
                object_format = ref.get("object_format")
                if object_format not in {"sha1", "sha256"}:
                    out.append(
                        f"data.prepared_refs[{index}].object_format: invalid")
                elif all(isinstance(ref.get(key), str)
                         for key in ("commit", "tree")):
                    oid_length = 40 if object_format == "sha1" else 64
                    for key in ("commit", "tree"):
                        oid = ref[key]
                        if len(oid) != oid_length or any(
                                char not in "0123456789abcdef" for char in oid):
                            out.append(
                                f"data.prepared_refs[{index}].{key}: invalid object id")
            repo_ids = [ref.get("repo_id") for ref in refs
                        if isinstance(ref, Mapping)
                        and isinstance(ref.get("repo_id"), str)]
            if len(repo_ids) != len(set(repo_ids)):
                out.append("data.prepared_refs: duplicate repo_id")
        if (isinstance(operation, str)
                and isinstance(operation_payload, Mapping)
                and isinstance(refs, list)):
            try:
                expected_digest = schemas.content_hash({
                    "operation": operation,
                    "expected_state_digest": expected_state,
                    "operation_payload": dict(operation_payload),
                    "prepared_objects": objects,
                    "prepared_refs": refs,
                })
            except (TypeError, ValueError):
                out.append("data: intent is not canonical finite JSON")
            else:
                if payload.get("payload_digest") != expected_digest:
                    out.append("payload_digest: does not match intent semantics")
    elif phase == "PREPARED":
        expected = {"prepared_objects", "prepared_refs"}
        if set(data) != expected:
            out.append(f"data: PREPARED fields differ from {sorted(expected)}")
        objects = data.get("prepared_objects")
        refs = data.get("prepared_refs")
        if not isinstance(objects, list):
            out.append("data.prepared_objects: required list")
        else:
            allowed_object_kinds = {
                "manifest", "row-set", "batch", "row-state", "loo-plan",
                "loo-result", "state", "enrollment",
            }
            for index, item in enumerate(objects):
                if (not isinstance(item, Mapping)
                        or set(item) != {"kind", "digest"}
                        or item.get("kind") not in allowed_object_kinds
                        or not isinstance(item.get("digest"), str)
                        or not _SHA256_RE.match(item["digest"])):
                    out.append(f"data.prepared_objects[{index}]: malformed")
        if not isinstance(refs, list):
            out.append("data.prepared_refs: required list")
        else:
            ref_fields = {"repo_id", "ref", "commit", "tree", "object_format"}
            for index, ref in enumerate(refs):
                if not isinstance(ref, Mapping) or set(ref) != ref_fields:
                    out.append(f"data.prepared_refs[{index}]: malformed")
                    continue
                object_format = ref.get("object_format")
                if (any(not isinstance(ref.get(key), str) or not ref[key]
                        for key in ref_fields)
                        or not ref["ref"].startswith(
                            "refs/autokernel/candidates/")
                        or object_format not in {"sha1", "sha256"}):
                    out.append(f"data.prepared_refs[{index}]: invalid")
                    continue
                oid_length = 40 if object_format == "sha1" else 64
                if any(len(ref[key]) != oid_length or any(
                        char not in "0123456789abcdef" for char in ref[key])
                       for key in ("commit", "tree")):
                    out.append(
                        f"data.prepared_refs[{index}]: invalid object id")
            repo_ids = [ref.get("repo_id") for ref in refs
                        if isinstance(ref, Mapping)
                        and isinstance(ref.get("repo_id"), str)]
            if len(repo_ids) != len(set(repo_ids)):
                out.append("data.prepared_refs: duplicate repo_id")
        try:
            schemas.content_hash(dict(data))
        except (TypeError, ValueError):
            out.append("data: preparation is not canonical finite JSON")
    elif phase == "COMMITTED":
        expected = {"state", "state_digest", "result", "transition_receipt"}
        if set(data) != expected:
            out.append(f"data: COMMITTED fields differ from {sorted(expected)}")
        state_value = data.get("state")
        if not isinstance(state_value, Mapping):
            out.append("data.state: required mapping")
        state_digest = data.get("state_digest")
        if not isinstance(state_digest, str) or not _SHA256_RE.match(state_digest):
            out.append("data.state_digest: required lowercase hex sha256")
        elif isinstance(state_value, Mapping):
            try:
                actual = schemas.content_hash(dict(state_value))
            except (TypeError, ValueError):
                out.append("data.state: must be canonical finite JSON")
            else:
                if actual != state_digest:
                    out.append("data.state_digest: does not match state")
        result = data.get("result")
        result_fields = {"state_digest", "integration_tip", "validated_candidate",
                         "gate_due", "validation_debt"}
        if (operation == "integrate" and isinstance(result, Mapping)
                and "enrollment" in result):
            # AKU-10i: opt-in enrollment pointer; legacy result shape unchanged.
            result_fields = result_fields | {"enrollment"}
            pointer = result["enrollment"]
            if (not isinstance(pointer, Mapping)
                    or set(pointer) != {"enrollment_id", "intent_digest"}
                    or not isinstance(pointer.get("enrollment_id"), str)
                    or not pointer["enrollment_id"]
                    or not isinstance(pointer.get("intent_digest"), str)
                    or not _SHA256_RE.match(pointer["intent_digest"])):
                out.append("data.result.enrollment: invalid pointer")
        if not isinstance(result, Mapping) or set(result) != result_fields:
            out.append("data.result: required mapping")
        else:
            for key in ("state_digest", "integration_tip"):
                value = result.get(key)
                if not isinstance(value, str) or not _SHA256_RE.match(value):
                    out.append(f"data.result.{key}: required sha256")
            if result.get("state_digest") != state_digest:
                out.append("data.result.state_digest: does not match committed state")
            validated = result.get("validated_candidate")
            if validated is not None and (
                    not isinstance(validated, str) or not _SHA256_RE.match(validated)):
                out.append("data.result.validated_candidate: must be null or sha256")
            if not isinstance(result.get("gate_due"), bool):
                out.append("data.result.gate_due: required boolean")
            debt = result.get("validation_debt")
            if (not isinstance(debt, list)
                    or any(not isinstance(item, str) or not item for item in debt)
                    or len(debt) != len(set(debt))):
                out.append("data.result.validation_debt: invalid string list")
        receipt = data.get("transition_receipt")
        receipt_fields = {
            "schema", "operation", "payload_digest", "expected_state_digest",
            "resulting_state_digest", "decision", "verifier_id",
        }
        if not isinstance(receipt, Mapping) or set(receipt) != receipt_fields:
            out.append("data.transition_receipt: required exact mapping")
        else:
            if receipt.get("schema") != \
                    "epyc.autokernel.candidate_transition_receipt.v1":
                out.append("data.transition_receipt.schema: invalid")
            if receipt.get("operation") != operation:
                out.append("data.transition_receipt.operation: does not match")
            if receipt.get("payload_digest") != payload.get("payload_digest"):
                out.append("data.transition_receipt.payload_digest: does not match")
            prior = receipt.get("expected_state_digest")
            if prior is not None and (
                    not isinstance(prior, str) or not _SHA256_RE.match(prior)):
                out.append("data.transition_receipt.expected_state_digest: invalid")
            if receipt.get("resulting_state_digest") != state_digest:
                out.append("data.transition_receipt.resulting_state_digest: does not match")
            decision = receipt.get("decision")
            verifier_id = receipt.get("verifier_id")
            if operation == "advance_validated":
                if decision != "trusted_verifiers_accepted":
                    out.append("data.transition_receipt.decision: invalid trusted decision")
                if not isinstance(verifier_id, str) or not verifier_id.strip():
                    out.append("data.transition_receipt.verifier_id: required")
            elif decision != "pure_transition" or verifier_id is not None:
                out.append("data.transition_receipt: invalid pure transition receipt")
    return out


def _validate_torn_append_discarded(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("discarded_byte_count", "shard_index"):
        value = payload.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            out.append(f"{key}: required, a non-negative integer")
    if not isinstance(payload.get("discarded_sha256"), str):
        out.append("discarded_sha256: required")
    return out


def _validate_operator_control_ack(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    # Invariant 19: an unacked control is a hard failure, so the ack has to
    # name the control it acknowledges and when it was received.
    for key in ("control", "control_id", "received_at", "disposition"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    return out


def _validate_view_rebased(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    reason = payload.get("rebase_reason")
    if not isinstance(reason, str) or not reason.strip():
        out.append("rebase_reason: required and non-empty")
    if not isinstance(payload.get("suppressed_reasons"), list):
        out.append("suppressed_reasons: required, a list of the checks waived")
    return out


def _validate_stop_state(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    state = payload.get("state")
    if not isinstance(state, str) or not state.strip():
        out.append("state: required and non-empty")
    return out


def _validate_loop_bundle_saved(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    out.extend(validate_loop_bundle_saved_payload(payload))
    return out


def _validate_microbench_run_completed(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("campaign_id", "candidate_id", "run_id", "completed_at"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    run_id = payload.get("run_id")
    if isinstance(run_id, str) and not _SHA256_RE.match(run_id):
        out.append("run_id: must be a lowercase hex sha256")
    attempt = payload.get("attempt")
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
        out.append("attempt: required, a non-negative integer")
    segment = payload.get("segment")
    if segment not in ("base", "extension"):
        out.append("segment: required, one of ['base', 'extension']")
    extension_round = payload.get("extension_round")
    if segment == "base" and extension_round is not None:
        out.append("extension_round: must be null on a base run")
    if segment == "extension" and (
            not isinstance(extension_round, int)
            or isinstance(extension_round, bool)
            or extension_round < 1):
        out.append("extension_round: must be a positive integer on an extension run")
    if not isinstance(payload.get("complete"), bool):
        out.append("complete: required, a boolean")
    raw_vector = payload.get("raw_vector")
    if not isinstance(raw_vector, Mapping):
        out.append("raw_vector: required, the completed MicrobenchRun record")
    else:
        for key in ("candidate_id", "attempt", "segment", "extension_round",
                    "complete"):
            if raw_vector.get(key) != payload.get(key):
                out.append(f"raw_vector.{key}: must equal the ledger envelope")
        if raw_vector.get("ended_at") != payload.get("completed_at"):
            out.append("raw_vector.ended_at: must equal completed_at")
        try:
            raw_id = schemas.content_hash(raw_vector)
        except (TypeError, ValueError) as exc:
            out.append(f"raw_vector: cannot be content-hashed: {exc}")
        else:
            if run_id != raw_id:
                out.append("run_id: must be the content hash of raw_vector")
    return out


def _validate_t0_refusal(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key, prefix in (("campaign_id", "ak-"), ("candidate_id", "akc-")):
        value = payload.get(key)
        if not isinstance(value, str) or not value.startswith(prefix):
            out.append(f"{key}: required and must start with {prefix!r}")
    for key in ("stage", "error"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    if payload.get("rate_measured") is not False:
        out.append("rate_measured: must be false on a pre-event T0 refusal")
    return out


def _validate_post_t0_quiet_boundary(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("campaign_id", "receipt_id", "completed_at"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    if payload.get("ordinary_load_policy") != "recorded_not_blocking":
        out.append("ordinary_load_policy: must record non-blocking load policy")
    if payload.get("required_samples") != 1:
        out.append("required_samples: must be one immediate ready-boundary sample")
    teardowns = payload.get("t0_sandbox_teardowns")
    if not isinstance(teardowns, list) or not teardowns:
        out.append("t0_sandbox_teardowns: required, non-empty list")
    else:
        for index, row in enumerate(teardowns):
            if not isinstance(row, Mapping):
                out.append(f"t0_sandbox_teardowns[{index}]: must be a mapping")
                continue
            ref = row.get("capture_ref")
            teardown = row.get("teardown")
            if not isinstance(ref, str) or not ref.startswith("akcap:"):
                out.append(f"t0_sandbox_teardowns[{index}].capture_ref: required akcap reference")
            if (not isinstance(teardown, Mapping)
                    or teardown.get("verified_empty") is not True
                    or teardown.get("removed") is not True):
                out.append(f"t0_sandbox_teardowns[{index}].teardown: must prove verified_empty and removed")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 1:
        out.append("samples: required list of one immediate ready observation")
    elif all(isinstance(row, Mapping) for row in samples):
        for index, row in enumerate(samples, start=1):
            if row.get("index") != index:
                out.append(f"samples[{index - 1}].index: must be {index}")
            if not isinstance(row.get("host_state"), Mapping):
                out.append(f"samples[{index - 1}].host_state: required mapping")
            attestation = row.get("claim_attestation")
            if (not isinstance(attestation, Mapping)
                    or attestation.get("outcome") != schemas.PASS):
                out.append(f"samples[{index - 1}].claim_attestation: must be a PASS mapping")
            if not isinstance(row.get("load"), Mapping):
                out.append(f"samples[{index - 1}].load: required mapping")
            witness = row.get("inference_witness")
            if not isinstance(witness, Mapping) or witness.get("competing") is not False:
                out.append(f"samples[{index - 1}].inference_witness: must prove no competing inference")
    return out


def _validate_proposal_skipped(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("proposal_ref", "reason"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    return out


def _validate_composition_requested(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("request_sha256", "combined_candidate_id", "source_tree",
                "mode"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    if not isinstance(payload.get("member_candidates"), list) \
            or not payload.get("member_candidates"):
        out.append("member_candidates: required non-empty list")
    if not isinstance(payload.get("anchor"), Mapping):
        out.append("anchor: required mapping")
    if not isinstance(payload.get("evaluator"), Mapping):
        out.append("evaluator: required mapping")
    if not isinstance(payload.get("required_t2_cells"), list) \
            or not payload.get("required_t2_cells"):
        out.append("required_t2_cells: required non-empty list")
    return out


def _validate_composition_failed(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("request_sha256", "request_event_id", "source_tree",
                "failure_class", "failure_detail"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    return out


def _validate_composition_rejected(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("attempt_sha256", "source_tree", "anchor_sha256",
                "compatibility_sha256"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    candidates = payload.get("candidate_ids")
    conflicts = payload.get("conflicts")
    if not isinstance(candidates, list) or not candidates:
        out.append("candidate_ids: required non-empty list")
    if not isinstance(conflicts, list) or not conflicts:
        out.append("conflicts: required non-empty list")
    return out


def _validate_operator_release_dry_run_requested(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("request_id", "request_sha256", "source_tree", "requested_by",
                "requested_at", "champion_event_id", "combined_candidate_id",
                "evidence_class"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    request_id = payload.get("request_id")
    if isinstance(request_id, str) and not request_id.startswith("akfr-"):
        out.append("request_id: must start with 'akfr-'")
    request_sha = payload.get("request_sha256")
    if isinstance(request_sha, str) and not _SHA256_RE.match(request_sha):
        out.append("request_sha256: must be a lowercase hex sha256")
    source_tree = payload.get("source_tree")
    if isinstance(source_tree, str) and source_tree not in schemas.SOURCE_TREES:
        out.append(f"source_tree: {source_tree!r} is not a known source tree")
    candidate_id = payload.get("combined_candidate_id")
    if isinstance(candidate_id, str) and not candidate_id.startswith("akc-"):
        out.append("combined_candidate_id: must start with 'akc-'")
    freeze_request = payload.get("freeze_request")
    if not isinstance(freeze_request, Mapping):
        out.append("freeze_request: required mapping")
    elif freeze_request.get("request_id") != request_id:
        out.append("freeze_request.request_id: must equal request_id")
    return out


def _validate_operator_release_dry_run_terminated(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    for key in ("terminal_sha256", "request_sha256", "request_event_id",
                "source_tree", "state", "failure_class", "failure_detail"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{key}: required and non-empty")
    for key in ("terminal_sha256", "request_sha256"):
        value = payload.get(key)
        if isinstance(value, str) and not _SHA256_RE.match(value):
            out.append(f"{key}: must be a lowercase hex sha256")
    if payload.get("state") not in {
            "RESOURCE_PREEMPTED", "TAMPER_REFUSED", "FAILED"}:
        out.append(
            "state: must be one of ['FAILED', 'RESOURCE_PREEMPTED', "
            "'TAMPER_REFUSED']")
    source_tree = payload.get("source_tree")
    if isinstance(source_tree, str) and source_tree not in schemas.SOURCE_TREES:
        out.append(f"source_tree: {source_tree!r} is not a known source tree")
    return out


def _validate_bootstrap_knowledge(kind: str, payload: Mapping[str, Any]) -> list:
    out: list = []
    if not payload:
        out.append("payload: must not be empty for a bootstrap-knowledge event")
    return out


def _validate_a2_runtime_execution(kind: str, payload: Mapping[str, Any]) -> list:
    # AKU-04f additive versioned branch: unit records are checked first.
    if payload.get('schema') == A2_UNIT_RECORD_SCHEMA:
        return _validate_a2_runtime_execution_unit_record(kind, payload)
    return _validate_a2_runtime_execution_transition(kind, payload)


def _validate_unified_driver_settled(kind: str, payload: Mapping[str, Any]) -> list:
    if payload.get('schema') == UNIFIED_DRIVER_SETTLED_SCHEMA_V2:
        return _validate_unified_driver_settled_settled_v2(kind, payload)
    return _validate_unified_driver_transition(kind, payload)


_NATIVE_VALIDATORS: dict = {
    **dict.fromkeys(BOOTSTRAP_KNOWLEDGE_KINDS, _validate_bootstrap_knowledge),
    KIND_LESSON_ADMISSION_EVALUATED: _validate_lesson_admission_evaluated,
    KIND_ENROLLMENT: _validate_enrollment,
    KIND_LOOP_PHASE: _validate_loop_phase,
    KIND_A2_RUNTIME_EXECUTION: _validate_a2_runtime_execution,
    KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED: _validate_unified_driver_child_accounted_group,
    KIND_UNIFIED_DRIVER_CHILD_INTENT: _validate_unified_driver_child_accounted_group,
    KIND_UNIFIED_DRIVER_CHILD_INTENT_RESOLVED: _validate_unified_driver_child_accounted_group,
    KIND_UNIFIED_DRIVER_ISSUED: _validate_unified_driver_transition,
    KIND_UNIFIED_DRIVER_SETTLED: _validate_unified_driver_settled,
    KIND_ACTOR_PREPARATION: _validate_actor_preparation,
    KIND_WORKER_LIFECYCLE: _validate_worker_lifecycle_group,
    KIND_WORKER_ACQUISITION: _validate_worker_lifecycle_group,
    KIND_CAMPAIGN_COMMAND_V2: _validate_worker_lifecycle_group,
    KIND_CAMPAIGN_COMMAND_V3: _validate_worker_lifecycle_group,
    KIND_MAINTENANCE_EXECUTION: _validate_maintenance_execution,
    KIND_RETENTION_CATALOG_INSTALLED: _validate_retention_catalog_installed,
    KIND_RETENTION_OWNER_RECORDED: _validate_retention_owner_recorded,
    KIND_PLANNED_SERVING_ARM_CAPTURED: _validate_planned_serving_arm_captured,
    KIND_SUPERSEDED: _validate_superseded_group,
    KIND_RETRIEVAL_SUPERSEDED: _validate_superseded_group,
    KIND_TOMBSTONE: _validate_tombstone,
    KIND_PREFLIGHT_ATTESTATION: _validate_preflight_attestation,
    KIND_CAMPAIGN_SUPERVISOR_EVENT: _validate_campaign_supervisor_event,
    KIND_CANDIDATE_TRANSACTION: _validate_candidate_transaction,
    KIND_TORN_APPEND_DISCARDED: _validate_torn_append_discarded,
    KIND_OPERATOR_CONTROL_ACK: _validate_operator_control_ack,
    KIND_VIEW_REBASED: _validate_view_rebased,
    KIND_STOP_STATE: _validate_stop_state,
    KIND_LOOP_BUNDLE_SAVED: _validate_loop_bundle_saved,
    KIND_MICROBENCH_RUN_COMPLETED: _validate_microbench_run_completed,
    KIND_T0_REFUSAL: _validate_t0_refusal,
    KIND_POST_T0_QUIET_BOUNDARY: _validate_post_t0_quiet_boundary,
    KIND_PROPOSAL_SKIPPED: _validate_proposal_skipped,
    KIND_COMPOSITION_REQUESTED: _validate_composition_requested,
    KIND_COMPOSITION_FAILED: _validate_composition_failed,
    KIND_COMPOSITION_REJECTED: _validate_composition_rejected,
    KIND_OPERATOR_RELEASE_DRY_RUN_REQUESTED: _validate_operator_release_dry_run_requested,
    KIND_OPERATOR_RELEASE_DRY_RUN_TERMINATED: _validate_operator_release_dry_run_terminated,
}


def _validate_native_payload(kind: str, payload: Mapping[str, Any]) -> list:
    if not isinstance(payload, Mapping):
        return ["payload: required mapping"]
    handler = _NATIVE_VALIDATORS.get(kind)
    if handler is None:  # pragma: no cover - guarded by the KINDS membership test in append()
        return [f"kind: {kind!r} has no payload validator"]
    return handler(kind, payload)


# =============================================================================
# The journal
# =============================================================================

class Journal:
    """The append-only sharded event journal rooted at `root`.

    Every mutating operation runs under one exclusive `flock`, which is also the
    lock invariant 19 wants the control latch re-read under — `write_lock()`
    exposes it for that purpose without this module owning the latch itself.
    """

    def __init__(
        self,
        root: str,
        *,
        campaign_id: Optional[str] = None,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    ) -> None:
        if not isinstance(root, str) or not root:
            raise ValueError("root must be a non-empty path")
        if not isinstance(max_shard_bytes, int) or isinstance(max_shard_bytes, bool):
            raise TypeError("max_shard_bytes must be an int")
        if max_shard_bytes <= 0:
            raise ValueError("max_shard_bytes must be positive")
        self.root = os.path.abspath(root)
        self.campaign_id = campaign_id
        self.max_shard_bytes = max_shard_bytes
        self._archive_dir = os.path.join(self.root, ARCHIVE_DIRNAME)
        self._cursor_dir = os.path.join(self.root, CURSOR_DIRNAME)
        self._lock_path = os.path.join(self.root, LOCK_NAME)
        self._feed_publication_path = os.path.join(
            self.root, FEED_PUBLICATION_NAME)
        self._feed_shard_dir = os.path.join(self.root, FEED_SHARD_DIRNAME)
        # flock is per open-file-description, so a second flock from this same
        # process on a NEW fd would block forever. Re-entrancy is therefore
        # tracked explicitly instead of being an accident waiting for the first
        # nested call.
        self._lock_fd: Optional[int] = None
        self._lock_depth = 0
        self._lock_owner: Optional[int] = None
        self._thread_lock = threading.RLock()

    # ---- layout -----------------------------------------------------------

    def _any_shard_exists(self) -> bool:
        """True when the journal already has a shard, live OR archived.

        Deliberately a raw filename scan rather than `shards()`: this is asked
        BEFORE the journal is known to be well formed, and `shards()` refuses a
        malformed one. The question here is only "has this journal ever been
        written?", and a shard sitting in `archive/` answers yes.
        """
        for directory in (self.root, self._archive_dir):
            if not os.path.isdir(directory):
                continue
            for name in os.listdir(directory):
                if _SHARD_RE.match(name):
                    return True
        return False

    def initialize(self) -> None:
        """Create the journal root, base shard, and cursor directory.

        Idempotent. Directory entries are fsynced, because a shard whose
        existence is not durable is a shard the next boot does not read.

        The base shard is created only when the journal holds NO shard anywhere.
        Testing `os.path.exists(events.jsonl)` instead — which is what this did
        — is wrong in two directions, and both were reproduced:

          * once `archive_retired_shards()` has retired index 0 into `archive/`,
            re-creating a live `events.jsonl` puts index 0 in two places, and
            `shards()` then refuses the journal FOREVER — every read and every
            append raises. `initialize()` is the routine every process runs at
            startup, so the second process to start bricks the record;
          * if the base shard is LOST, fabricating an empty replacement converts
            the `ShardGapError` that exists precisely to report that loss into a
            journal that reads clean and silently returns only the post-hole
            shards. Deleting the thing the check inspects must not pass the
            check.
        """
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(self._cursor_dir, exist_ok=True)
        os.makedirs(self._archive_dir, exist_ok=True)
        base = os.path.join(self.root, BASE_SHARD_NAME)
        created = not self._any_shard_exists()
        if created:
            fd = os.open(base, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        _fsync_dir(self.root)
        if created and not os.path.exists(self._feed_publication_path):
            with self.write_lock():
                self._write_publication_locked(0, 0, base)

    def _shard_name(self, index: int) -> str:
        return BASE_SHARD_NAME if index == 0 else f"events_{index}.jsonl"

    def _shard_path(self, index: int, *, archived: bool = False) -> str:
        directory = self._archive_dir if archived else self.root
        return os.path.join(directory, self._shard_name(index))

    def shards(self) -> list:
        """Every shard, live and archived, in INTEGER index order.

        This one method is where the three historical shard bugs die:

          * it enumerates directories instead of reading only the base file, so a
            rotated journal cannot present its frozen pre-rotation prefix as the
            whole history;
          * it sorts by `int(index)`, so `_10` follows `_9` instead of preceding
            `_2` as it does lexicographically;
          * it never probes `_1, _2, _3 …` until one is missing, and a hole in the
            enumerated sequence raises `ShardGapError` instead of being taken for
            the end of the journal.
        """
        found: dict = {}
        for archived, directory in ((False, self.root), (True, self._archive_dir)):
            if not os.path.isdir(directory):
                continue
            for name in os.listdir(directory):
                match = _SHARD_RE.match(name)
                if match is None:
                    if _SHARD_LOOKALIKE_RE.match(name):
                        raise JournalCorruption(
                            f"{os.path.join(directory, name)}: shard-like file with a "
                            "non-canonical name cannot be placed in the shard order "
                            "(expected 'events.jsonl' or 'events_<n>.jsonl', n>=1, "
                            "no leading zeros)"
                        )
                    continue
                index = 0 if match.group(1) is None else int(match.group(1))
                if index in found:
                    raise JournalCorruption(
                        f"shard index {index} exists both live and archived "
                        f"({found[index].path} and {os.path.join(directory, name)}); "
                        "one position in the order cannot hold two files"
                    )
                found[index] = ShardRef(
                    index=index,
                    path=os.path.join(directory, name),
                    archived=archived,
                )
        if not found:
            raise JournalCorruption(
                f"{self.root}: no shards found; call initialize() first"
            )
        indices = sorted(found)
        if indices[0] != 0:
            raise ShardGapError(
                f"{self.root}: base shard (index 0) is missing; the journal starts "
                f"at index {indices[0]}"
            )
        missing = [i for i in range(indices[0], indices[-1] + 1) if i not in found]
        if missing:
            raise ShardGapError(
                f"{self.root}: shard index/indices {missing} missing between 0 and "
                f"{indices[-1]}; a hole is data loss, not the end of the journal"
            )
        return [found[i] for i in indices]

    def active_shard_index(self) -> int:
        """Highest LIVE shard index — the one appends land in."""
        live = [s.index for s in self.shards() if not s.archived]
        if not live:
            raise JournalCorruption(
                f"{self.root}: every shard is archived; there is nowhere to append"
            )
        return max(live)

    # ---- locking ----------------------------------------------------------

    @contextmanager
    def write_lock(self, *, blocking: bool = True):
        """Exclusive journal lock.

        Public because invariant 19 requires the operator-control latch to be
        re-read from disk at the top of each iteration UNDER the write lock. The
        latch itself belongs to the control plane; the lock belongs here.
        """
        if not isinstance(blocking, bool):
            raise TypeError("blocking must be boolean")
        if not self._thread_lock.acquire(blocking=blocking):
            raise BlockingIOError("Journal instance is owned by another thread")
        ident = threading.get_ident()
        try:
            if self._lock_depth == 0:
                os.makedirs(self.root, exist_ok=True)
                fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                    fcntl.flock(fd, operation)
                except BaseException:
                    os.close(fd)
                    raise
                self._lock_fd = fd
                self._lock_owner = ident
            elif self._lock_owner != ident:  # pragma: no cover - RLock guarantees this
                raise JournalError("Journal lock reentrancy crossed thread ownership")
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0:
                    fd, self._lock_fd = self._lock_fd, None
                    self._lock_owner = None
                    if fd is not None:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        finally:
                            os.close(fd)
        finally:
            self._thread_lock.release()

    def _write_publication_locked(
        self, frontier: int, shard_index: int, shard_path: str, *, era: str | None = None,
        seal_count: int = 0, seal_head: str = "0" * 64
    ) -> DurablePublication:
        root_stat = os.stat(self.root, follow_symlinks=False)
        shard_stat = os.stat(shard_path, follow_symlinks=False)
        body = {
            "schema": FEED_PUBLICATION_SCHEMA,
            "era": era or secrets.token_hex(16),
            "durable_frontier": frontier,
            "root_device": root_stat.st_dev,
            "root_inode": root_stat.st_ino,
            "shard_index": shard_index,
            "shard_device": shard_stat.st_dev,
            "shard_inode": shard_stat.st_ino,
            "shard_size": shard_stat.st_size,
            "shard_ctime_ns": shard_stat.st_ctime_ns,
            "shard_mode": shard_stat.st_mode,
            "shard_nlink": shard_stat.st_nlink,
            "seal_count": seal_count,
            "seal_head": seal_head,
        }
        body["checksum"] = schemas.content_hash(body)
        _atomic_write_json(self._feed_publication_path, body)
        return DurablePublication(**{key: body[key] for key in (
            "era", "durable_frontier", "root_device", "root_inode", "shard_index",
            "shard_device", "shard_inode", "shard_size", "shard_ctime_ns",
            "shard_mode", "shard_nlink", "seal_count", "seal_head")})

    def _seal_feed_shard_locked(
        self, shard_index: int, shard_path: str, era: str, seal_count: int,
        seal_head: str
    ) -> tuple[int, str]:
        stat_result = os.stat(shard_path, follow_symlinks=False)
        body = {"schema": FEED_SHARD_SEAL_SCHEMA, "era": era,
                "ordinal": seal_count, "prior_head": seal_head,
                "shard_index": shard_index, "device": stat_result.st_dev,
                "inode": stat_result.st_ino, "size": stat_result.st_size,
                "ctime_ns": stat_result.st_ctime_ns, "mode": stat_result.st_mode,
                "nlink": stat_result.st_nlink}
        body["checksum"] = schemas.content_hash(body)
        _atomic_write_json(
            os.path.join(self._feed_shard_dir, f"shard_{shard_index}.json"), body)
        return seal_count + 1, body["checksum"]

    def _publication_locked(self, *, required: bool = True,
                            allow_torn: bool = False) -> DurablePublication | None:
        if not os.path.exists(self._feed_publication_path):
            if required:
                raise CursorError(
                    "Journal has no proved durable feed frontier; explicit recovery required")
            return None
        try:
            data = json.loads(_read_feed_metadata(
                self._feed_publication_path, "durable feed publication").decode("utf-8"))
            expected = {
                "schema", "era", "durable_frontier", "root_device", "root_inode",
                "shard_index", "shard_device", "shard_inode", "shard_size",
                "shard_ctime_ns", "shard_mode", "shard_nlink", "seal_count",
                "seal_head", "checksum",
            }
            if not isinstance(data, dict) or set(data) != expected:
                raise ValueError("closed publication fields disagree")
            checksum = data.pop("checksum")
            if data["schema"] != FEED_PUBLICATION_SCHEMA:
                raise ValueError("publication schema is unsupported")
            if (checksum != schemas.content_hash(data)
                    or not isinstance(data["era"], str) or not data["era"]):
                raise ValueError("publication identity/checksum disagrees")
            numeric = tuple(data[key] for key in (
                "durable_frontier", "root_device", "root_inode", "shard_index",
                "shard_device", "shard_inode", "shard_size", "shard_ctime_ns",
                "shard_mode", "shard_nlink", "seal_count"))
            if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                   for value in numeric):
                raise ValueError("publication numeric fields are malformed")
            if (not isinstance(data["seal_head"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", data["seal_head"])):
                raise ValueError("publication seal head is malformed")
            root_stat = os.stat(self.root, follow_symlinks=False)
            if (root_stat.st_dev, root_stat.st_ino) != (
                    data["root_device"], data["root_inode"]):
                raise ValueError("source incarnation changed")
            live = self._shard_path(data["shard_index"])
            archived = self._shard_path(data["shard_index"], archived=True)
            paths = [path for path in (live, archived) if os.path.exists(path)]
            if len(paths) != 1:
                raise ValueError("publication shard disappeared")
            shard_path = paths[0]
            shard_stat = os.stat(shard_path, follow_symlinks=False)
            exact_shard = (shard_stat.st_dev, shard_stat.st_ino, shard_stat.st_size,
                    shard_stat.st_ctime_ns, shard_stat.st_mode, shard_stat.st_nlink) != (
                    data["shard_device"], data["shard_inode"], data["shard_size"],
                    data["shard_ctime_ns"], data["shard_mode"], data["shard_nlink"])
            torn = _trailing_fragment(shard_path) if allow_torn else b""
            permitted_torn = (allow_torn and bool(torn)
                              and shard_stat.st_dev == data["shard_device"]
                              and shard_stat.st_ino == data["shard_inode"]
                              and shard_stat.st_mode == data["shard_mode"]
                              and shard_stat.st_nlink == data["shard_nlink"]
                              and shard_stat.st_size == data["shard_size"] + len(torn))
            if exact_shard and not permitted_torn:
                raise ValueError("publication shard moved or changed outside the owner")
            next_paths = (self._shard_path(data["shard_index"] + 1),
                          self._shard_path(data["shard_index"] + 1, archived=True))
            if any(os.path.exists(path) and os.path.getsize(path) for path in next_paths):
                raise ValueError("unowned bytes exist after the publication shard")
            return DurablePublication(**{key: data[key] for key in (
                "era", "durable_frontier", "root_device", "root_inode", "shard_index",
                "shard_device", "shard_inode", "shard_size", "shard_ctime_ns",
                "shard_mode", "shard_nlink", "seal_count", "seal_head")})
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise CursorError(f"durable feed publication is unavailable: {exc}") from exc

    def durable_publication(self) -> DurablePublication:
        """Return the append-success frontier, refusing visible unowned bytes."""
        with self.write_lock(blocking=False):
            publication = self._publication_locked()
            assert publication is not None
            return publication

    def _feed_shard_ref(self, index: int) -> ShardRef:
        live = self._shard_path(index)
        archived = self._shard_path(index, archived=True)
        found = [(path, is_archived) for path, is_archived in (
            (live, False), (archived, True)) if os.path.exists(path)]
        if len(found) != 1:
            raise CursorError(f"durable shard {index} is missing or duplicated")
        return ShardRef(index, found[0][0], found[0][1])

    def durable_shard_identity(self, index: int) -> tuple[int, int, int, int, int, int]:
        """Return the exact descriptor identity for one owned shard."""
        shard = self._feed_shard_ref(index)
        stat_result = os.stat(shard.path, follow_symlinks=False)
        return (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
                stat_result.st_ctime_ns, stat_result.st_mode, stat_result.st_nlink)

    def _retired_feed_shard_identity(
        self, publication: DurablePublication, index: int
    ) -> tuple[int, int, int, int, int, int]:
        if index < 0 or index >= publication.shard_index:
            raise CursorError("retired shard is outside the captured publication")
        sidecar = os.path.join(self._feed_shard_dir, f"shard_{index}.json")
        try:
            seal = json.loads(_read_feed_metadata(
                sidecar, f"durable shard seal {index}").decode("utf-8"))
            expected = {"schema", "era", "ordinal", "prior_head", "shard_index",
                        "device", "inode", "size", "ctime_ns", "mode", "nlink",
                        "checksum"}
            if not isinstance(seal, dict) or set(seal) != expected:
                raise ValueError("closed seal fields disagree")
            checksum = seal.pop("checksum")
            if (checksum != schemas.content_hash(seal)
                    or seal["schema"] != FEED_SHARD_SEAL_SCHEMA
                    or seal["era"] != publication.era
                    or seal["ordinal"] != index or seal["shard_index"] != index):
                raise ValueError("seal identity/checksum disagrees")
            identity = tuple(seal[name] for name in (
                "device", "inode", "size", "ctime_ns", "mode", "nlink"))
            if any(not isinstance(item, int) or isinstance(item, bool) or item < 0
                   for item in identity):
                raise ValueError("sealed descriptor identity is malformed")
            return identity  # type: ignore[return-value]
        except (OSError, ValueError, KeyError, TypeError,
                json.JSONDecodeError) as exc:
            raise CursorError(f"durable shard seal {index} is invalid: {exc}") from exc

    def validate_durable_history(self) -> DurablePublication:
        """Stream all immutable shard seals once, outside the Journal lock."""
        with self.write_lock(blocking=False):
            publication = self._publication_locked()
            assert publication is not None
            shards = self.shards()
        prior_head = "0" * 64
        count = 0
        for shard in shards:
            if shard.index >= publication.shard_index:
                continue
            sidecar = os.path.join(self._feed_shard_dir, f"shard_{shard.index}.json")
            try:
                seal = json.loads(_read_feed_metadata(
                    sidecar, f"durable shard seal {shard.index}").decode("utf-8"))
                expected = {"schema", "era", "ordinal", "prior_head", "shard_index",
                            "device", "inode", "size", "ctime_ns", "mode", "nlink",
                            "checksum"}
                if not isinstance(seal, dict) or set(seal) != expected:
                    raise ValueError("closed seal fields disagree")
                checksum = seal.pop("checksum")
                stat_result = os.stat(shard.path, follow_symlinks=False)
                if (checksum != schemas.content_hash(seal)
                        or seal["schema"] != FEED_SHARD_SEAL_SCHEMA
                        or seal["era"] != publication.era
                        or seal["ordinal"] != count or seal["prior_head"] != prior_head
                        or seal["shard_index"] != shard.index
                        or (seal["device"], seal["inode"], seal["size"], seal["ctime_ns"],
                            seal["mode"], seal["nlink"])
                        != (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
                            stat_result.st_ctime_ns, stat_result.st_mode,
                            stat_result.st_nlink)):
                    raise ValueError("seal content or shard identity disagrees")
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise CursorError(f"durable shard seal {shard.index} is invalid: {exc}") from exc
            prior_head = checksum
            count += 1
        if (count != publication.seal_count or prior_head != publication.seal_head):
            raise CursorError("durable shard seal chain disagrees with publication head")
        with self.write_lock(blocking=False):
            if self._publication_locked() != publication:
                raise CursorError("durable publication changed during seal validation")
        return publication

    def _rebuild_feed_seals_locked(
        self, publication: DurablePublication
    ) -> DurablePublication:
        """Refresh the seal chain after an intentional archive rename."""
        seal_count = 0
        seal_head = "0" * 64
        for shard in self.shards():
            if shard.index >= publication.shard_index:
                continue
            seal_count, seal_head = self._seal_feed_shard_locked(
                shard.index, shard.path, publication.era, seal_count, seal_head)
        current = self._feed_shard_ref(publication.shard_index)
        return self._write_publication_locked(
            publication.durable_frontier, publication.shard_index, current.path,
            era=publication.era, seal_count=seal_count, seal_head=seal_head)

    def _reanchor_feed_cursors_locked(self, publication: DurablePublication) -> None:
        """Move v2 proof heads across an owner-performed archive reseal."""
        for name in sorted(os.listdir(self._cursor_dir)):
            if not name.endswith(".json"):
                continue
            reader_id = name[:-5]
            _, raw = self._feed_cursor(reader_id)
            if raw.get("schema") != FEED_CURSOR_SCHEMA:
                continue
            next_shard = raw["feed_proof_next"]
            if next_shard == 0:
                head = "0" * 64
            else:
                sidecar = os.path.join(
                    self._feed_shard_dir, f"shard_{next_shard - 1}.json")
                seal = json.loads(_read_feed_metadata(
                    sidecar, f"durable shard seal {next_shard - 1}").decode("utf-8"))
                head = seal.get("checksum")
                if not isinstance(head, str) or not _SHA256_RE.fullmatch(head):
                    raise CursorError("archive reseal produced an invalid cursor anchor")
            updated = dict(raw)
            updated["feed_proof_head"] = head
            updated["feed_era"] = publication.era
            updated["feed_source"] = [publication.root_device, publication.root_inode]
            _atomic_write_json(self._cursor_path(reader_id), updated)

    # ---- append -----------------------------------------------------------

    def append(
        self,
        kind: str,
        payload: Mapping[str, Any],
        *,
        campaign_id: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> JournalEntry:
        """Append one event, fsync it, and return the entry that was written.

        Returning means FSYNCED. Everything below the return is refused rather
        than coerced: an unknown kind, a payload that fails its schema, a
        campaign id that contradicts the payload's own. There is no
        "best-effort" append, because a best-effort primary record is not a
        record.
        """
        if kind not in KINDS:
            raise ValueError(
                f"unknown event kind {kind!r}; the vocabulary is closed: "
                f"{sorted(KINDS)}"
            )
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"payload must be a mapping, got {type(payload).__name__}"
            )
        payload = dict(payload)

        schema_name = SCHEMA_BOUND_KINDS.get(kind)
        if schema_name is not None:
            accepted = ACCEPTED_SCHEMAS_BY_KIND[kind]
            if payload.get("schema") not in accepted:
                raise ValueError(
                    f"{kind} payload declares schema {payload.get('schema')!r}; "
                    f"expected one of {sorted(accepted)}"
                )
            violations = schemas.validate_record(payload)
            if violations:
                raise ValueError(
                    f"{kind} payload is not a valid {schema_name}: "
                    + "; ".join(violations)
                )
        else:
            violations = _validate_native_payload(kind, payload)
            if violations:
                raise ValueError(
                    f"{kind} payload is invalid: " + "; ".join(violations)
                )

        if kind == KIND_LESSON_ADMISSION_EVALUATED and payload.get("verification") is not None:
            if __package__:
                from .lesson_native import verify_artifacts
            else:
                from autokernel.lesson_native import verify_artifacts
            try:
                verify_artifacts(payload)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError("lesson native artifact verification failed") from exc

        effective_campaign = campaign_id if campaign_id is not None else self.campaign_id
        payload_campaign = payload.get("campaign_id")
        if isinstance(payload_campaign, str):
            if effective_campaign is None:
                effective_campaign = payload_campaign
            elif effective_campaign != payload_campaign:
                raise ValueError(
                    f"envelope campaign_id {effective_campaign!r} contradicts the "
                    f"payload's own {payload_campaign!r}"
                )

        if record_id is None:
            key = RECORD_ID_KEY_BY_KIND.get(kind)
            if key is not None:
                value = payload.get(key)
                if isinstance(value, str) and value:
                    record_id = value
        if record_id is not None and not isinstance(record_id, str):
            raise TypeError("record_id must be a string or None")

        if "narrative" in payload and schema_name is None:
            # Journal-native payloads carry structured facts. Prose belongs in a
            # §7 record's own marked `narrative` field, where schemas.py forces
            # `narrative_retrievable: false`; smuggling it into a native payload
            # would bypass that marking entirely.
            raise ValueError(
                f"{kind} payload carries a 'narrative' field; planner prose "
                "belongs in a schema-bound record that marks it non-retrievable "
                "(§5.5 item 6)"
            )
        # Supersession is the one append that pays for a full read: a dangling
        # target is a permanent, unfixable dangling reference in an append-only
        # log, and these events are rare enough that O(n) is the right price.

        with self.write_lock():
            if kind in (KIND_SUPERSEDED, KIND_RETRIEVAL_SUPERSEDED):
                self._assert_supersession_target_exists(payload["target_event_id"])
            return self._append_locked(kind, payload, effective_campaign, record_id)

    def _assert_supersession_target_exists(self, target_event_id: str) -> None:
        existing = {e.event_id for e in self.read_all()}
        if target_event_id not in existing:
            raise SupersessionError(
                f"supersession target {target_event_id!r} does not exist in this "
                "journal; an append-only log cannot repair a dangling reference"
            )

    def _append_locked(
        self,
        kind: str,
        payload: Mapping[str, Any],
        campaign_id: Optional[str],
        record_id: Optional[str],
    ) -> JournalEntry:
        self._repair_torn_tail_locked()
        return self._write_entry_locked(kind, payload, campaign_id, record_id)

    def _write_entry_locked(
        self,
        kind: str,
        payload: Mapping[str, Any],
        campaign_id: Optional[str],
        record_id: Optional[str],
    ) -> JournalEntry:
        try:
            publication = self._publication_locked(required=False)
        except CursorError:
            # Ordinary Journal writers retain their historical behavior, but
            # cannot silently restore a feed capability invalidated by an
            # unaware/out-of-band mutation. Only explicit recovery can do that.
            publication = None
        seq = self._next_seq_locked()
        written_at = _iso_now()
        # The id embeds the write-lock-serialised seq, so uniqueness is a
        # property of the lock rather than of a scan that could race.
        digest = schemas.content_hash(payload)[:12]
        event_id = f"akj-{seq:012d}-{digest}"
        entry = JournalEntry(
            event_id=event_id,
            seq=seq,
            kind=kind,
            campaign_id=campaign_id,
            record_id=record_id,
            written_at=written_at,
            payload=payload,
        )
        line = schemas.canonical_bytes(entry.envelope()) + b"\n"
        if b"\n" in line[:-1]:  # pragma: no cover - json escapes control chars
            raise JournalCorruption(
                "serialised entry contains an embedded newline; it would read "
                "back as two records"
            )

        index = self.active_shard_index()
        path = self._shard_path(index)
        size = os.path.getsize(path)
        seal_count = publication.seal_count if publication is not None else 0
        seal_head = publication.seal_head if publication is not None else "0" * 64
        if size and size + len(line) > self.max_shard_bytes:
            if publication is not None:
                seal_count, seal_head = self._seal_feed_shard_locked(
                    index, path, publication.era, seal_count, seal_head)
            index = self._rotate_locked(index)
            path = self._shard_path(index)

        is_new = not os.path.exists(path)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            written = os.write(fd, line)
            if written != len(line):  # pragma: no cover - short append on O_APPEND
                raise JournalCorruption(
                    f"short append: wrote {written} of {len(line)} bytes"
                )
            os.fsync(fd)
        finally:
            os.close(fd)
        if is_new:
            _fsync_dir(self.root)
        if publication is not None:
            self._write_publication_locked(
                seq, index, path, era=publication.era,
                seal_count=seal_count, seal_head=seal_head)
        return JournalEntry(
            event_id=entry.event_id,
            seq=entry.seq,
            kind=entry.kind,
            campaign_id=entry.campaign_id,
            record_id=entry.record_id,
            written_at=entry.written_at,
            payload=entry.payload,
            shard_index=index,
            line_number=-1,
        )

    def _rotate_locked(self, current_index: int) -> int:
        """Start a new shard. Always safe — appending to a fresh file loses
        nothing. RETIRING a shard is the operation gated on cursors; see
        `archive_retired_shards()`."""
        new_index = current_index + 1
        path = self._shard_path(new_index)
        if os.path.exists(path):
            raise JournalCorruption(
                f"{path}: rotation target already exists"
            )
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_dir(self.root)
        return new_index

    def rotate(self) -> int:
        """Force a shard rollover; returns the new active index.

        Repairs an unacknowledged torn tail FIRST, in the same order
        `_append_locked()` uses. Skipping that step is not a missing nicety, it
        is fatal: rolling over on top of a torn tail leaves the fragment in a
        shard that is no longer final, and `torn_tail()` then — correctly —
        calls that corruption. Every subsequent `torn_tail()`, `scan()`,
        `read_all()` and `append()` raises, with no recovery path. A crash
        followed by one `rotate()` would otherwise destroy the whole journal.
        """
        with self.write_lock():
            try:
                publication = self._publication_locked(required=False)
            except CursorError:
                publication = None
            self._repair_torn_tail_locked()
            if publication is not None:
                publication = self._publication_locked()
                assert publication is not None
                current = self.active_shard_index()
                seal_count, seal_head = self._seal_feed_shard_locked(
                    current, self._shard_path(current), publication.era,
                    publication.seal_count, publication.seal_head)
            index = self._rotate_locked(self.active_shard_index())
            if publication is not None:
                # Torn-tail repair may itself advance the frontier, so reload
                # after repair rather than publishing the stale pre-repair one.
                publication = self._publication_locked()
                assert publication is not None
                self._write_publication_locked(
                    publication.durable_frontier, index, self._shard_path(index),
                    era=publication.era, seal_count=seal_count, seal_head=seal_head)
            return index

    def _next_seq_locked(self) -> int:
        """Next sequence number, read from the journal itself.

        Derived from the last complete line of the highest non-empty shard rather
        than from a counter file: a counter is a second source of truth that can
        disagree with the record, and the record is the thing that survives.
        """
        for shard in reversed(self.shards()):
            last = _last_complete_line(shard.path)
            if last is None:
                continue
            try:
                envelope = json.loads(last.decode("utf-8"))
                seq = envelope["seq"]
            except Exception as exc:
                raise JournalCorruption(
                    f"{shard.path}: last complete line is unreadable, so the next "
                    f"sequence number cannot be derived: {exc}"
                ) from exc
            if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
                raise JournalCorruption(
                    f"{shard.path}: last entry carries a non-sequence seq {seq!r}"
                )
            return seq + 1
        return 1

    def _repair_torn_tail_locked(self) -> Optional[JournalEntry]:
        """Truncate an unacknowledged partial line and record that it happened.

        A crash between `os.write` and its completion leaves bytes with no
        terminating newline. Appending on top of them would concatenate the next
        event onto the fragment and destroy BOTH. The fragment was never
        acknowledged, so removing it loses nothing — but it is removed loudly: a
        `TORN_APPEND_DISCARDED` event carries the byte count, the fragment's
        sha256, and a bounded hex prefix, which keeps invariant 7 honest.
        """
        torn = self.torn_tail()
        if torn is None:
            return None
        try:
            publication = self._publication_locked(required=False, allow_torn=True)
        except CursorError:
            publication = None
        path = self._shard_path(torn.shard_index)
        size = os.path.getsize(path)
        fd = os.open(path, os.O_WRONLY)
        try:
            os.ftruncate(fd, size - torn.byte_count)
            os.fsync(fd)
        finally:
            os.close(fd)
        if publication is not None:
            self._write_publication_locked(
                publication.durable_frontier, torn.shard_index, path,
                era=publication.era, seal_count=publication.seal_count,
                seal_head=publication.seal_head)
        return self._write_entry_locked(
            KIND_TORN_APPEND_DISCARDED,
            {
                "shard_index": torn.shard_index,
                "discarded_byte_count": torn.byte_count,
                "discarded_sha256": torn.sha256,
                "discarded_prefix_hex": torn.prefix_hex,
                "detail": "unacknowledged partial append discarded before writing "
                          "the next event",
            },
            self.campaign_id,
            None,
        )

    def torn_tail(self) -> Optional[TornTail]:
        """The unacknowledged trailing fragment, if a crash left one."""
        shards = self.shards()
        last = shards[-1]
        if last.archived:
            # An archived shard must be complete; a torn tail there is corruption
            # of the record, not an in-flight append.
            fragment = _trailing_fragment(last.path)
            if fragment:
                raise JournalCorruption(
                    f"{last.path}: archived shard ends with an incomplete line"
                )
            return None
        for shard in shards[:-1]:
            fragment = _trailing_fragment(shard.path)
            if fragment:
                raise JournalCorruption(
                    f"{shard.path}: a non-final shard ends with an incomplete line; "
                    "only the last shard can hold an unacknowledged append"
                )
        fragment = _trailing_fragment(last.path)
        if not fragment:
            return None
        return TornTail(
            shard_index=last.index,
            byte_count=len(fragment),
            sha256=hashlib.sha256(fragment).hexdigest(),
            prefix_hex=fragment[:256].hex(),
        )

    # ---- convenience appends ---------------------------------------------

    def append_superseded(
        self, target_event_id: str, reason: str, *, superseded_by: Optional[str] = None
    ) -> JournalEntry:
        """Withdraw a record: it was REPLACED. Removed from derived views and
        from retrieval; never removed from the record (invariant 8)."""
        return self.append(KIND_SUPERSEDED, {
            "target_event_id": target_event_id,
            "reason": reason,
            "superseded_by": superseded_by,
        })

    def append_retrieval_superseded(
        self, target_event_id: str, reason: str, receipt: str
    ) -> JournalEntry:
        """Stop BELIEVING a record without replacing it (§5.5 item 7).

        The difference from `append_superseded` is the whole point of the event:
        the record stays in every derived view and in `read_all()`, and only
        `retrieve()` withholds it. That is how an append-only log gains the
        ability to stop believing something without gaining the ability to
        forget it.
        """
        return self.append(KIND_RETRIEVAL_SUPERSEDED, {
            "target_event_id": target_event_id,
            "reason": reason,
            "receipt": receipt,
        })

    def append_tombstone(
        self,
        *,
        artifact_sha256: str,
        storage_class: str,
        size_bytes: int,
        reason: str,
        path: str,
        tombstone_id: Optional[str] = None,
    ) -> JournalEntry:
        """Record a storage expiry (§5.8). The storage plane deletes the bytes;
        this event is the receipt, and only the `expirable` class may have one.

        `path` is REQUIRED (it was optional): the receipt view is keyed by
        (hash, path), so a tombstone without a path merges with any other
        reclamation of byte-identical bytes. `tombstone_id` is optional here and
        always supplied by `storage.expire_artifact`; when present it gives the
        consistency checker a second, finer identity to recount against.
        """
        payload = {
            "artifact_sha256": artifact_sha256,
            "storage_class": storage_class,
            "size_bytes": size_bytes,
            "reason": reason,
            "path": path,
        }
        if tombstone_id is not None:
            payload["tombstone_id"] = tombstone_id
        return self.append(KIND_TOMBSTONE, payload)

    def append_preflight_attestation(
        self, result: Any, *, campaign_id: Optional[str] = None
    ) -> JournalEntry:
        """Journal a §3.5 preflight verdict — PASS, FAIL, or COULD_NOT_CHECK.

        Accepts a `resource.preflight.PreflightResult` (anything exposing
        `to_dict()`) or the mapping it produces. Duck-typed on purpose: the
        journal must not import the resource plane for one attribute read, and
        the resource plane must not import the journal to be recordable.

        This exists because `require_no_concurrent_inference`'s contract could
        not be honoured without it — it hands the attestation back on the
        exception "so the caller can journal it", and the closed kind vocabulary
        had no kind to journal it AS. A precondition that was checked but not
        recorded is indistinguishable from one that was skipped, and FAIL /
        COULD_NOT_CHECK are exactly the outcomes invariant 7 is about.
        """
        to_dict = getattr(result, "to_dict", None)
        if callable(to_dict):
            payload = to_dict()
        elif isinstance(result, Mapping):
            payload = dict(result)
        else:
            raise TypeError(
                "result must be a PreflightResult (or anything with to_dict()) "
                f"or a mapping, got {type(result).__name__}"
            )
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"result.to_dict() returned {type(payload).__name__}, not a mapping"
            )
        return self.append(KIND_PREFLIGHT_ATTESTATION, payload,
                           campaign_id=campaign_id)

    def append_control_ack(
        self, *, control: str, control_id: str, received_at: str, disposition: str
    ) -> JournalEntry:
        """Acknowledge an operator control in the journal (invariant 19).

        The disk latch and the drain are the control plane's job; this records
        that the command was SEEN, which is what makes an ignored control a hard
        failure instead of a silent one.
        """
        return self.append(KIND_OPERATOR_CONTROL_ACK, {
            "control": control,
            "control_id": control_id,
            "received_at": received_at,
            "disposition": disposition,
        })

    # ---- read -------------------------------------------------------------

    def scan(self, *, validate_payloads: bool = False) -> ReadReport:
        """Read every shard and report entries, defects, and any torn tail.

        Never skips a bad line quietly: a line that will not parse becomes a
        `JournalDefect` the caller can see. `read_all()` turns any defect into an
        exception; `scan()` exists so a repair tool can look at the damage.
        """
        entries: list = []
        defects: list = []
        shards = self.shards()
        torn = self.torn_tail()
        for shard in shards:
            with open(shard.path, "rb") as fh:
                data = fh.read()
            if torn is not None and shard.index == torn.shard_index and torn.byte_count:
                # Trim to the last newline in the bytes ACTUALLY READ, not by the
                # byte count `torn_tail()` measured in an earlier stat pass.
                # Reads are lock-free, so a writer can repair that fragment and
                # append a real event between the two passes; subtracting the
                # stale count then chops the tail off an acknowledged, fsynced
                # record — and when the count happens to equal a whole line, it
                # drops that event with no defect and no exception, which is a
                # silent loss dressed as a successful read.
                cut = data.rfind(b"\n")
                data = data[: cut + 1] if cut != -1 else b""
            if not data:
                continue
            # Split on bytes. `str.splitlines()` also breaks on U+2028/U+2029,
            # which canonical JSON (ensure_ascii=False) may legitimately contain
            # inside a string value — one record would read back as two.
            raw_lines = data.split(b"\n")
            if raw_lines and raw_lines[-1] == b"":
                raw_lines.pop()
            for line_number, raw in enumerate(raw_lines, start=1):
                if not raw.strip():
                    defects.append(JournalDefect(
                        shard.index, line_number, "blank line inside the journal"
                    ))
                    continue
                entry, defect = _parse_line(raw, shard.index, line_number)
                if defect is not None:
                    defects.append(defect)
                    continue
                if validate_payloads:
                    schema_name = SCHEMA_BOUND_KINDS.get(entry.kind)
                    if schema_name is not None:
                        violations = schemas.validate_record(entry.payload)
                    else:
                        violations = _validate_native_payload(entry.kind, entry.payload)
                    if violations:
                        defects.append(JournalDefect(
                            shard.index, line_number, "payload fails validation",
                            "; ".join(violations),
                        ))
                        continue
                entries.append(entry)

        seen: dict = {}
        for entry in entries:
            if entry.event_id in seen:
                defects.append(JournalDefect(
                    entry.shard_index, entry.line_number, "duplicate event_id",
                    f"{entry.event_id} also at shard {seen[entry.event_id][0]} line "
                    f"{seen[entry.event_id][1]}",
                ))
            else:
                seen[entry.event_id] = (entry.shard_index, entry.line_number)

        entries.sort(key=lambda e: e.seq)
        return ReadReport(tuple(entries), tuple(defects), torn)

    def read_all(self) -> list:
        """The RECORD API: every event from every shard, in seq order.

        Includes retrieval-superseded events and every `narrative` field — that
        is what makes it the record. Raises on any defect rather than returning a
        partial history that would look exactly like a complete one.
        """
        report = self.scan()
        if report.defects:
            raise JournalCorruption(
                f"{self.root}: {len(report.defects)} unreadable line(s): "
                + "; ".join(str(d) for d in report.defects[:10])
            )
        return list(report.entries)

    def recover_durable_publication(self) -> DurablePublication:
        """Explicitly fsync and adopt verified history into a fresh ownership era.

        This is intentionally not called by ``initialize`` or a feed reader: an
        old/unaware writer and an append whose fsync raised are unknown until an
        explicit recovery operation chooses to verify and publish them.
        """
        with self.write_lock(blocking=False):
            before = []
            for shard in self.shards():
                stat_result = os.stat(shard.path, follow_symlinks=False)
                before.append((shard.index, shard.path, stat_result.st_dev,
                               stat_result.st_ino, stat_result.st_size,
                               stat_result.st_ctime_ns, stat_result.st_mode,
                               stat_result.st_nlink))
        report = self.scan()
        if report.defects or report.torn_tail is not None:
            raise JournalCorruption("durable publication recovery requires clean history")
        with self.write_lock(blocking=False):
            after = []
            for shard in self.shards():
                stat_result = os.stat(shard.path, follow_symlinks=False)
                after.append((shard.index, shard.path, stat_result.st_dev,
                              stat_result.st_ino, stat_result.st_size,
                              stat_result.st_ctime_ns, stat_result.st_mode,
                              stat_result.st_nlink))
            if after != before:
                raise CursorError("Journal changed during durable publication recovery")
            for _, path, *_ in after:
                descriptor = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            _fsync_dir(self.root)
            frontier = report.entries[-1].seq if report.entries else 0
            index, path, *_ = after[-1]
            era = secrets.token_hex(16)
            seal_count = 0
            seal_head = "0" * 64
            for prior_index, prior_path, *_ in after[:-1]:
                seal_count, seal_head = self._seal_feed_shard_locked(
                    prior_index, prior_path, era, seal_count, seal_head)
            return self._write_publication_locked(
                frontier, index, path, era=era,
                seal_count=seal_count, seal_head=seal_head)

    def retrieve(
        self,
        *,
        kinds: Optional[Iterable[str]] = None,
        cite_event_ids: Iterable[str] = (),
    ) -> list:
        """The RETRIEVAL API: what the planner is allowed to read back.

        Differs from `read_all()` in exactly two ways, both required by §5.5:
        superseded and retrieval-superseded events are withheld, and `narrative`
        is stripped at every depth unless the caller cites the event id.
        """
        entries = self.read_all()
        rows = retrieval_filter(
            entries, supersession_basis=entries, cite_event_ids=cite_event_ids
        )
        if kinds is not None:
            wanted = set(kinds)
            unknown = sorted(wanted - KINDS)
            if unknown:
                raise ValueError(f"unknown kind(s) in filter: {unknown}")
            rows = [r for r in rows if r["kind"] in wanted]
        return rows

    # ---- cursors and archiving -------------------------------------------

    def _cursor_path(self, reader_id: str) -> str:
        if not isinstance(reader_id, str) or not _READER_ID_RE.match(reader_id):
            raise CursorError(
                f"invalid reader id {reader_id!r}; must match {_READER_ID_RE.pattern} "
                "(no path separators — a cursor never addresses a file outside the "
                "cursor directory)"
            )
        return os.path.join(self._cursor_dir, f"{reader_id}.json")

    def register_reader(self, reader_id: str) -> Cursor:
        """Register a reader so archiving can be gated on its progress.

        Registration is mandatory rather than implicit: an unregistered reader is
        invisible to `archive_retired_shards()`, and "invisible" is precisely the
        reader whose shard would be retired out from under it.
        """
        path = self._cursor_path(reader_id)
        with self.write_lock():
            existing = self.cursor(reader_id)
            if existing is not None:
                return existing
            cursor = Cursor(reader_id=reader_id, last_seq=0, updated_at=_iso_now())
            _atomic_write_json(path, {
                "reader_id": cursor.reader_id,
                "last_seq": cursor.last_seq,
                "updated_at": cursor.updated_at,
            })
        return cursor

    def cursor(self, reader_id: str) -> Optional[Cursor]:
        path = self._cursor_path(reader_id)
        if not os.path.exists(path):
            return None
        try:
            data = json.loads(_read_feed_metadata(
                path, f"cursor {reader_id!r}").decode("utf-8"))
            return Cursor(
                reader_id=data["reader_id"],
                last_seq=int(data["last_seq"]),
                updated_at=str(data["updated_at"]),
            )
        except Exception as exc:
            # An unreadable cursor must not read as "at position 0" and must not
            # read as "fully caught up": either default silently corrupts the
            # archive decision.
            raise CursorError(f"{path}: cursor is unreadable: {exc}") from exc

    def _feed_cursor(self, reader_id: str) -> tuple[Cursor, dict[str, Any]]:
        path = self._cursor_path(reader_id)
        if not os.path.exists(path):
            raise CursorError(
                f"reader {reader_id!r} is not registered; call register_reader() first")
        try:
            data = json.loads(_read_feed_metadata(
                path, f"cursor {reader_id!r}").decode("utf-8"))
            if data.get("schema") == FEED_CURSOR_SCHEMA:
                expected = {"schema", "reader_id", "last_seq", "updated_at",
                            "feed_era", "feed_source", "feed_position",
                            "feed_shard_identity", "feed_position_sealed_identity",
                            "feed_proof_next", "feed_proof_head"}
                if set(data) != expected:
                    raise ValueError("durable cursor v2 fields are open or incomplete")
            elif "schema" in data:
                raise ValueError("durable cursor schema is unsupported")
            cursor = Cursor(str(data["reader_id"]), int(data["last_seq"]),
                            str(data["updated_at"]))
        except Exception as exc:
            raise CursorError(f"{path}: cursor is unreadable: {exc}") from exc
        if cursor.reader_id != reader_id:
            raise CursorError("cursor reader identity disagrees with its path")
        return cursor, data

    def durable_cursor_position(self, reader_id: str) -> tuple[Cursor, dict[str, Any]]:
        """Return the public owned cursor/checkpoint fields without interpretation."""
        cursor, data = self._feed_cursor(reader_id)
        return cursor, {key: data.get(key) for key in (
            "feed_era", "feed_source", "feed_position", "feed_shard_identity")}

    def _advance_durable_proof(
        self, reader_id: str, publication: DurablePublication, raw_cursor: Mapping[str, Any],
        *, max_shards: int
    ) -> tuple[bool, int, dict[int, tuple[int, int, int, int, int, int]]]:
        """Validate and durably checkpoint at most ``max_shards`` seal links."""
        if raw_cursor.get("schema") == FEED_CURSOR_SCHEMA:
            next_shard = raw_cursor.get("feed_proof_next")
            head = raw_cursor.get("feed_proof_head")
            position = raw_cursor.get("feed_position")
            identity = raw_cursor.get("feed_shard_identity")
            sealed_identity = raw_cursor.get("feed_position_sealed_identity")
            if (raw_cursor.get("feed_era") != publication.era
                    or raw_cursor.get("feed_source") != [
                        publication.root_device, publication.root_inode]):
                raise CursorError("cursor durable proof ownership/source changed")
        else:
            next_shard, head = 0, "0" * 64
            position = raw_cursor.get("feed_position", [0, 0, 0])
            identity = raw_cursor.get("feed_shard_identity")
            sealed_identity = None
        if (not isinstance(next_shard, int) or isinstance(next_shard, bool)
                or next_shard < 0 or next_shard > publication.shard_index
                or not isinstance(head, str) or not _SHA256_RE.fullmatch(head)
                or not isinstance(position, (list, tuple)) or len(position) != 3
                or any(not isinstance(item, int) or isinstance(item, bool) or item < 0
                       for item in position)):
            raise CursorError("cursor durable seal proof is malformed")
        if identity is None:
            start_ref = self._feed_shard_ref(position[0])
            stat_result = os.stat(start_ref.path, follow_symlinks=False)
            identity = [stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
                        stat_result.st_ctime_ns, stat_result.st_mode,
                        stat_result.st_nlink]
        if (not isinstance(identity, (list, tuple)) or len(identity) != 6
                or any(not isinstance(item, int) or isinstance(item, bool) or item < 0
                       for item in identity)):
            raise CursorError("cursor durable shard identity is malformed")
        if (sealed_identity is not None
                and (not isinstance(sealed_identity, (list, tuple))
                     or len(sealed_identity) != 6
                     or any(not isinstance(item, int) or isinstance(item, bool)
                            or item < 0 for item in sealed_identity))):
            raise CursorError("cursor durable sealed identity is malformed")
        used = 0
        proved_identities: dict[int, tuple[int, int, int, int, int, int]] = {}
        while next_shard < publication.shard_index and used < max_shards:
            shard = self._feed_shard_ref(next_shard)
            sidecar = os.path.join(
                self._feed_shard_dir, f"shard_{next_shard}.json")
            try:
                seal = json.loads(_read_feed_metadata(
                    sidecar, f"durable shard seal {next_shard}").decode("utf-8"))
                expected = {"schema", "era", "ordinal", "prior_head", "shard_index",
                            "device", "inode", "size", "ctime_ns", "mode", "nlink",
                            "checksum"}
                if not isinstance(seal, dict) or set(seal) != expected:
                    raise ValueError("closed seal fields disagree")
                checksum = seal.pop("checksum")
                stat_result = os.stat(shard.path, follow_symlinks=False)
                actual = (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
                          stat_result.st_ctime_ns, stat_result.st_mode,
                          stat_result.st_nlink)
                sealed = tuple(seal[name] for name in (
                    "device", "inode", "size", "ctime_ns", "mode", "nlink"))
                if (checksum != schemas.content_hash(seal)
                        or seal["schema"] != FEED_SHARD_SEAL_SCHEMA
                        or seal["era"] != publication.era
                        or seal["ordinal"] != next_shard
                        or seal["shard_index"] != next_shard
                        or seal["prior_head"] != head or actual != sealed):
                    raise ValueError("seal content, chain, or shard identity disagrees")
            except (OSError, ValueError, KeyError, TypeError,
                    json.JSONDecodeError) as exc:
                raise CursorError(
                    f"durable shard seal {next_shard} is invalid: {exc}") from exc
            if next_shard == position[0]:
                sealed_identity = list(actual)
            proved_identities[next_shard] = actual
            head = checksum
            next_shard += 1
            used += 1
        if next_shard == publication.shard_index and head != publication.seal_head:
            raise CursorError("durable seal proof disagrees with publication head")
        with self.write_lock(blocking=False):
            current = self._publication_locked()
            assert current is not None
            if (current.era != publication.era
                    or (current.root_device, current.root_inode)
                    != (publication.root_device, publication.root_inode)
                    or current.seal_count < next_shard):
                raise CursorError("durable publication changed during seal proof")
            cursor, latest = self._feed_cursor(reader_id)
            if (cursor.last_seq != int(raw_cursor["last_seq"])
                    or (raw_cursor.get("schema") == FEED_CURSOR_SCHEMA
                        and (latest.get("feed_proof_next"),
                             latest.get("feed_proof_head"))
                        != (raw_cursor.get("feed_proof_next"),
                            raw_cursor.get("feed_proof_head")))
                    or (current.seal_count == next_shard
                        and current.seal_head != head)):
                raise CursorError("durable cursor changed during seal proof")
            _atomic_write_json(self._cursor_path(reader_id), {
                "schema": FEED_CURSOR_SCHEMA,
                "reader_id": reader_id,
                "last_seq": cursor.last_seq,
                "updated_at": _iso_now(),
                "feed_era": current.era,
                "feed_source": [current.root_device, current.root_inode],
                "feed_position": list(position),
                "feed_shard_identity": list(identity),
                "feed_position_sealed_identity": sealed_identity,
                "feed_proof_next": next_shard,
                "feed_proof_head": head,
            })
        return next_shard >= publication.shard_index, used, proved_identities

    def advance_durable_proof(self, reader_id: str, *, max_shards: int) -> bool:
        if (not isinstance(max_shards, int) or isinstance(max_shards, bool)
                or max_shards < 1):
            raise ValueError("durable proof bound must be a positive integer")
        with self.write_lock(blocking=False):
            publication = self._publication_locked()
            assert publication is not None
            _, raw_cursor = self._feed_cursor(reader_id)
        complete, _, _ = self._advance_durable_proof(
            reader_id, publication, raw_cursor, max_shards=max_shards)
        return complete

    def read_durable_batch(
        self, reader_id: str, *, max_events: int, max_bytes: int,
        max_shards: int = 64
    ) -> DurableFeedBatch:
        """Read a bounded append-success-owned tail without prefix replay."""
        if (not isinstance(max_events, int) or isinstance(max_events, bool)
                or max_events < 1 or not isinstance(max_bytes, int)
                or isinstance(max_bytes, bool) or max_bytes < 1
                or not isinstance(max_shards, int) or isinstance(max_shards, bool)
                or max_shards < 1):
            raise ValueError("durable read bounds must be positive integers")
        with self.write_lock(blocking=False):
            publication = self._publication_locked()
            assert publication is not None
            cursor, raw_cursor = self._feed_cursor(reader_id)
            if cursor.last_seq == 0 and "feed_position" not in raw_cursor:
                start = (0, 0, 0)
                position_identity = None
            else:
                required = {"feed_era", "feed_source", "feed_position",
                            "feed_shard_identity"}
                if not required.issubset(raw_cursor):
                    raise CursorError(
                        "cursor lacks a durable position; explicit reader recovery required")
                if (raw_cursor["feed_era"] != publication.era
                        or raw_cursor["feed_source"] != [publication.root_device,
                                                         publication.root_inode]):
                    raise CursorError("cursor durable ownership era/source changed")
                start = tuple(raw_cursor["feed_position"])
                position_identity = tuple(raw_cursor["feed_shard_identity"])
                if (len(start) != 3 or len(position_identity) != 6
                        or any(not isinstance(value, int) or isinstance(value, bool)
                               or value < 0 for value in (*start, *position_identity))):
                    raise CursorError("cursor durable position is malformed")
        proof_complete, proof_used, proved_identities = self._advance_durable_proof(
            reader_id, publication, raw_cursor, max_shards=max_shards)
        if not proof_complete or proof_used >= max_shards:
            return DurableFeedBatch((), (), 0, cursor.last_seq, publication, True)
        _, proved_cursor = self._feed_cursor(reader_id)
        sealed_position_identity = proved_cursor.get("feed_position_sealed_identity")
        start_ref = self._feed_shard_ref(start[0])
        start_stat = os.stat(start_ref.path, follow_symlinks=False)
        if position_identity is not None:
            basic = (start_stat.st_dev, start_stat.st_ino,
                     start_stat.st_mode, start_stat.st_nlink)
            captured_basic = (position_identity[0], position_identity[1],
                              position_identity[4], position_identity[5])
            authorized_growth = (
                start_stat.st_size > position_identity[2]
                and ((publication.shard_index == start[0]
                      and (publication.shard_device, publication.shard_inode,
                           publication.shard_size, publication.shard_ctime_ns,
                           publication.shard_mode, publication.shard_nlink)
                      == (start_stat.st_dev, start_stat.st_ino, start_stat.st_size,
                          start_stat.st_ctime_ns, start_stat.st_mode,
                          start_stat.st_nlink))
                     or (publication.shard_index > start[0]
                         and tuple(sealed_position_identity or ())
                         == (start_stat.st_dev, start_stat.st_ino,
                             start_stat.st_size, start_stat.st_ctime_ns,
                             start_stat.st_mode, start_stat.st_nlink))))
            unchanged = (start_stat.st_size == position_identity[2]
                         and start_stat.st_ctime_ns == position_identity[3])
            if basic != captured_basic or not (unchanged or authorized_growth):
                raise CursorError("cursor durable shard identity changed")
        entries: list[JournalEntry] = []
        positions: list[tuple[int, int, int]] = []
        used = 0
        expected = cursor.last_seq + 1
        shard_budget = max_shards - proof_used
        empty_scan_position: tuple[int, int, int] | None = None
        for shard_index in range(start[0], publication.shard_index + 1):
            if shard_budget <= 0:
                break
            shard_budget -= 1
            shard = self._feed_shard_ref(shard_index)
            offset = start[1] if shard.index == start[0] else 0
            line_number = start[2] if shard.index == start[0] else 0
            expected_identity = (
                proved_identities.get(shard.index)
                or self._retired_feed_shard_identity(publication, shard.index)
                if shard.index < publication.shard_index else
                (publication.shard_device, publication.shard_inode,
                 publication.shard_size, publication.shard_ctime_ns,
                 publication.shard_mode, publication.shard_nlink))
            descriptor = os.open(
                shard.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0))
            with os.fdopen(descriptor, "rb") as handle:
                opened = os.fstat(handle.fileno())
                opened_identity = (opened.st_dev, opened.st_ino, opened.st_size,
                                   opened.st_ctime_ns, opened.st_mode, opened.st_nlink)
                active_extension = (
                    shard.index == publication.shard_index
                    and (opened.st_dev, opened.st_ino, opened.st_mode,
                         opened.st_nlink)
                    == (publication.shard_device, publication.shard_inode,
                        publication.shard_mode, publication.shard_nlink)
                    and opened.st_size >= publication.shard_size)
                if ((opened_identity != expected_identity and not active_extension)
                        or not stat.S_ISREG(opened.st_mode)):
                    raise CursorError("durable shard differs from its proved identity")
                handle.seek(offset)
                while len(entries) < max_events and expected <= publication.durable_frontier:
                    remaining = max_bytes - used
                    if remaining <= 0:
                        break
                    raw = handle.readline(remaining + 1)
                    if len(raw) > remaining:
                        if not entries:
                            raise CursorError("next durable record exceeds max_bytes")
                        break
                    if not raw:
                        if not entries and shard.index < publication.shard_index:
                            empty_scan_position = (shard.index + 1, 0, 0)
                        break
                    if not raw.endswith(b"\n"):
                        raise JournalCorruption("durable frontier contains an incomplete record")
                    line_number += 1
                    entry, defect = _parse_line(raw[:-1], shard.index, line_number)
                    if defect is not None or entry is None or entry.seq != expected:
                        raise JournalCorruption(
                            f"durable tail sequence {expected} is missing or malformed")
                    entries.append(entry)
                    positions.append((shard.index, handle.tell(), line_number))
                    used += len(raw)
                    expected += 1
                after_read = os.fstat(handle.fileno())
                named = os.stat(shard.path, follow_symlinks=False)
                stable_or_active_growth = (
                    (after_read.st_dev, after_read.st_ino, after_read.st_size,
                     after_read.st_ctime_ns, after_read.st_mode, after_read.st_nlink)
                    == opened_identity
                    or (shard.index == publication.shard_index
                        and (after_read.st_dev, after_read.st_ino,
                             after_read.st_mode, after_read.st_nlink)
                        == (opened.st_dev, opened.st_ino,
                            opened.st_mode, opened.st_nlink)
                        and after_read.st_size >= opened.st_size))
                if (not stable_or_active_growth or (named.st_dev, named.st_ino) != (
                        after_read.st_dev, after_read.st_ino)):
                    raise CursorError("durable shard changed during bounded read")
            if len(entries) >= max_events or used >= max_bytes:
                break
        if not entries and empty_scan_position is not None:
            next_ref = self._feed_shard_ref(empty_scan_position[0])
            next_stat = os.stat(next_ref.path, follow_symlinks=False)
            next_identity = (next_stat.st_dev, next_stat.st_ino, next_stat.st_size,
                             next_stat.st_ctime_ns, next_stat.st_mode,
                             next_stat.st_nlink)
            with self.write_lock(blocking=False):
                current = self._publication_locked()
                assert current is not None
                latest_cursor, latest = self._feed_cursor(reader_id)
                if (current.era != publication.era
                        or (current.root_device, current.root_inode)
                        != (publication.root_device, publication.root_inode)
                        or latest_cursor.last_seq != cursor.last_seq
                        or tuple(latest.get("feed_position", ())) != start):
                    raise CursorError("durable source changed during empty-shard progress")
                _atomic_write_json(self._cursor_path(reader_id), {
                    "schema": FEED_CURSOR_SCHEMA,
                    "reader_id": reader_id,
                    "last_seq": cursor.last_seq,
                    "updated_at": _iso_now(),
                    "feed_era": current.era,
                    "feed_source": [current.root_device, current.root_inode],
                    "feed_position": list(empty_scan_position),
                    "feed_shard_identity": list(next_identity),
                    "feed_position_sealed_identity": (
                        list(next_identity)
                        if empty_scan_position[0] < publication.shard_index else None),
                    "feed_proof_next": proved_cursor["feed_proof_next"],
                    "feed_proof_head": proved_cursor["feed_proof_head"],
                })
        with self.write_lock(blocking=False):
            after = self._publication_locked()
            same_active_extension = (
                after is not None
                and after.era == publication.era
                and (after.root_device, after.root_inode)
                == (publication.root_device, publication.root_inode)
                and after.shard_index == publication.shard_index
                and after.durable_frontier >= publication.durable_frontier
                and after.seal_count == publication.seal_count
                and after.seal_head == publication.seal_head
                and (after.shard_device, after.shard_inode,
                     after.shard_mode, after.shard_nlink)
                == (publication.shard_device, publication.shard_inode,
                    publication.shard_mode, publication.shard_nlink)
                and after.shard_size >= publication.shard_size)
            if after != publication and not same_active_extension:
                raise CursorError("durable publication changed during unlocked bounded read")
        return DurableFeedBatch(tuple(entries), tuple(positions), used,
                                cursor.last_seq, publication,
                                not entries and expected <= publication.durable_frontier)

    def ack_durable_cursor(
        self, reader_id: str, seq: int, position: tuple[int, int, int], *,
        era: str, source_identity: tuple[int, int],
        shard_identity: tuple[int, int, int, int, int, int], max_shards: int = 64
    ) -> Cursor:
        """Commit an exact owned position under nonblocking native exclusion."""
        if not self.advance_durable_proof(reader_id, max_shards=max_shards):
            raise CursorProofPending("durable ACK seal proof is pending")
        with self.write_lock(blocking=False):
            publication = self._publication_locked()
            assert publication is not None
            if (era != publication.era
                    or source_identity != (publication.root_device, publication.root_inode)
                    or seq > publication.durable_frontier):
                raise CursorError("durable ACK ownership/source/frontier changed")
            cursor, raw_cursor = self._feed_cursor(reader_id)
            if seq < cursor.last_seq:
                raise CursorError("durable ACK would rewind")
            shard = self._feed_shard_ref(position[0])
            stat_result = os.stat(shard.path, follow_symlinks=False)
            basic = (stat_result.st_dev, stat_result.st_ino,
                     stat_result.st_mode, stat_result.st_nlink)
            captured_basic = (shard_identity[0], shard_identity[1],
                              shard_identity[4], shard_identity[5])
            authorized_growth = (
                stat_result.st_size > shard_identity[2]
                and ((publication.shard_index == position[0]
                      and (publication.shard_device, publication.shard_inode,
                           publication.shard_size, publication.shard_ctime_ns,
                           publication.shard_mode, publication.shard_nlink)
                      == (stat_result.st_dev, stat_result.st_ino,
                          stat_result.st_size, stat_result.st_ctime_ns,
                          stat_result.st_mode, stat_result.st_nlink))
                     or (publication.shard_index > position[0]
                         and tuple(raw_cursor.get(
                             "feed_position_sealed_identity") or ())
                         == (stat_result.st_dev, stat_result.st_ino,
                             stat_result.st_size, stat_result.st_ctime_ns,
                             stat_result.st_mode, stat_result.st_nlink))))
            unchanged = (stat_result.st_size == shard_identity[2]
                         and stat_result.st_ctime_ns == shard_identity[3])
            if (basic != captured_basic or stat_result.st_size < position[1]
                    or not (unchanged or authorized_growth)):
                raise CursorError("durable ACK position/source identity changed")
            result = Cursor(reader_id, seq, _iso_now())
            _atomic_write_json(self._cursor_path(reader_id), {
                "schema": FEED_CURSOR_SCHEMA,
                "reader_id": reader_id, "last_seq": seq,
                "updated_at": result.updated_at, "feed_era": era,
                "feed_source": list(source_identity),
                "feed_position": list(position),
                "feed_shard_identity": list(shard_identity),
                "feed_position_sealed_identity": (
                    list((stat_result.st_dev, stat_result.st_ino,
                          stat_result.st_size, stat_result.st_ctime_ns,
                          stat_result.st_mode, stat_result.st_nlink))
                    if publication.shard_index > position[0] else None),
                "feed_proof_next": raw_cursor["feed_proof_next"],
                "feed_proof_head": raw_cursor["feed_proof_head"],
            })
            return result

    def cursors(self) -> dict:
        if not os.path.isdir(self._cursor_dir):
            return {}
        out: dict = {}
        for name in sorted(os.listdir(self._cursor_dir)):
            if not name.endswith(".json"):
                continue
            reader_id = name[: -len(".json")]
            cursor = self.cursor(reader_id)
            if cursor is not None:
                out[reader_id] = cursor
        return out

    def commit_cursor(
        self, reader_id: str, last_seq: int, *, allow_rewind: bool = False
    ) -> Cursor:
        """Advance a registered reader's cursor. Refuses to move backwards.

        A rewound cursor re-opens shards that were legitimately archivable and
        makes "past all cursors" a moving target, so a rewind is an explicit,
        named act (`allow_rewind=True`) rather than whatever the caller last
        computed.
        """
        if not isinstance(last_seq, int) or isinstance(last_seq, bool) or last_seq < 0:
            raise ValueError("last_seq must be a non-negative integer")
        path = self._cursor_path(reader_id)
        with self.write_lock():
            existing, raw_cursor = self._feed_cursor(reader_id)
            if existing is None:
                raise CursorError(
                    f"reader {reader_id!r} is not registered; call "
                    "register_reader() first"
                )
            if last_seq < existing.last_seq and not allow_rewind:
                raise CursorError(
                    f"reader {reader_id!r} cursor would rewind from "
                    f"{existing.last_seq} to {last_seq}; pass allow_rewind=True to "
                    "mean it"
                )
            if raw_cursor.get("schema") == FEED_CURSOR_SCHEMA:
                raise CursorError(
                    "durable cursor v2 must advance through its owned ACK API")
            cursor = Cursor(reader_id, last_seq, _iso_now())
            _atomic_write_json(path, {
                "reader_id": cursor.reader_id,
                "last_seq": cursor.last_seq,
                "updated_at": cursor.updated_at,
            })
        return cursor

    def read_since(self, reader_id: str) -> list:
        """Events a reader has not consumed, from ALL shards.

        Deliberately not "resume from the cursor's shard": the cursor stores a
        seq, the reader re-enumerates every shard, and the filter is on seq. That
        is why a rotation between two calls cannot hide anything — there is no
        position on disk for the reader to be stuck at.
        """
        cursor = self.cursor(reader_id)
        if cursor is None:
            raise CursorError(
                f"reader {reader_id!r} is not registered; call register_reader() "
                "first"
            )
        return [e for e in self.read_all() if e.seq > cursor.last_seq]

    def archive_retired_shards(self) -> list:
        """Move fully-consumed shards into `archive/`. Only past ALL cursors.

        `BUS_PROTOCOL.md` rule 4 and §5.5 item 1: rotation happens only past all
        cursors. With no registered reader there is no evidence that anyone has
        passed anything, so this refuses — "no cursors" is not "all cursors have
        passed", and treating it as such is how a reader loses its unread tail.

        Archived shards remain part of the record: `shards()` enumerates the
        archive directory too, so `read_all()` still returns their events.
        """
        with self.write_lock():
            try:
                publication = self._publication_locked(required=False)
            except CursorError:
                publication = None
            cursors = self.cursors()
            if not cursors:
                raise CursorError(
                    f"{self.root}: no readers are registered, so no shard can be "
                    "shown to be past all cursors; refusing to archive"
                )
            watermark = min(c.last_seq for c in cursors.values())
            active = self.active_shard_index()
            report = self.scan()
            if report.defects:
                raise JournalCorruption(
                    "refusing to archive a journal with unreadable lines: "
                    + "; ".join(str(d) for d in report.defects[:10])
                )
            max_seq_by_shard: dict = {}
            for entry in report.entries:
                prior = max_seq_by_shard.get(entry.shard_index, 0)
                if entry.seq > prior:
                    max_seq_by_shard[entry.shard_index] = entry.seq

            archived: list = []
            for shard in self.shards():
                if shard.archived or shard.index == active:
                    continue
                shard_max = max_seq_by_shard.get(shard.index)
                if shard_max is None:
                    # An empty non-active shard holds nothing to lose.
                    pass
                elif shard_max > watermark:
                    continue
                target = self._shard_path(shard.index, archived=True)
                os.makedirs(self._archive_dir, exist_ok=True)
                os.replace(shard.path, target)
                archived.append(shard.index)
            if archived:
                _fsync_dir(self.root)
                _fsync_dir(self._archive_dir)
                if publication is not None:
                    rebuilt = self._rebuild_feed_seals_locked(publication)
                    self._reanchor_feed_cursors_locked(rebuilt)
            return archived

    # ---- bootstrap --------------------------------------------------------

    def bootstrap_views(
        self, *, deliberate_rebase: bool = False, rebase_reason: Optional[str] = None
    ) -> Views:
        """BOOTSTRAP §8.2 step 10: rebuild the views and assert against them.

        Raises unless the views describe the journal. With `deliberate_rebase`
        the disagreement is journaled as a `VIEW_REBASED` event and then allowed,
        so the record shows an operator meant it — which is exactly what was
        missing when a restart came up with an empty frontier and nothing
        objected.
        """
        events = self.read_all()
        views = rebuild_views(events)
        check = assert_views_consistent(
            events, views,
            deliberate_rebase=deliberate_rebase, rebase_reason=rebase_reason,
        )
        if check.outcome != schemas.PASS:
            self.append(KIND_VIEW_REBASED, {
                "rebase_reason": rebase_reason,
                "suppressed_reasons": list(check.reasons),
                "entry_count": len(events),
            })
        return views


# =============================================================================
# Byte-level helpers
# =============================================================================

def _parse_line(raw: bytes, shard_index: int, line_number: int):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, JournalDefect(shard_index, line_number, "not valid UTF-8", str(exc))
    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, JournalDefect(shard_index, line_number, "not valid JSON", str(exc))
    if not isinstance(envelope, dict):
        return None, JournalDefect(
            shard_index, line_number, "line is not a JSON object",
            type(envelope).__name__,
        )
    if envelope.get("journal_schema") != JOURNAL_ENTRY_SCHEMA:
        return None, JournalDefect(
            shard_index, line_number, "unknown journal_schema",
            repr(envelope.get("journal_schema")),
        )
    event_id = envelope.get("event_id")
    seq = envelope.get("seq")
    kind = envelope.get("kind")
    payload = envelope.get("payload")
    written_at = envelope.get("written_at")
    problems = []
    if not isinstance(event_id, str) or not event_id:
        problems.append("event_id")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        problems.append("seq")
    if kind not in KINDS:
        problems.append("kind")
    if not isinstance(payload, dict):
        problems.append("payload")
    if not isinstance(written_at, str) or not written_at:
        problems.append("written_at")
    campaign_id = envelope.get("campaign_id")
    if campaign_id is not None and not isinstance(campaign_id, str):
        problems.append("campaign_id")
    record_id = envelope.get("record_id")
    if record_id is not None and not isinstance(record_id, str):
        problems.append("record_id")
    if problems:
        return None, JournalDefect(
            shard_index, line_number, "malformed envelope field(s)",
            ",".join(problems),
        )
    return JournalEntry(
        event_id=event_id,
        seq=seq,
        kind=kind,
        campaign_id=campaign_id,
        record_id=record_id,
        written_at=written_at,
        payload=payload,
        shard_index=shard_index,
        line_number=line_number,
    ), None


def _trailing_fragment(path: str) -> bytes:
    """Bytes after the last newline — an append that never completed.

    Widens its read window rather than giving up, for the same reason
    `_last_complete_line()` does. The earlier version read one 1 MiB window and
    raised "the file is not line-delimited JSON" when it found no newline in it,
    which is the wrong diagnosis for the case that actually produces it: a crash
    partway through a single event larger than 1 MiB. There is no payload size
    cap, so that event is legal — and raising there made `torn_tail()`,
    `read_all()` and `append()` all raise permanently, bricking the journal at
    exactly the moment the torn-tail repair exists to rescue it.
    """
    size = os.path.getsize(path)
    if size == 0:
        return b""
    window = 1 << 20
    while True:
        window = min(window, size)
        with open(path, "rb") as fh:
            fh.seek(size - window)
            tail = fh.read(window)
        index = tail.rfind(b"\n")
        if index != -1:
            return tail[index + 1:]
        if window == size:
            # No newline anywhere: the whole file is one unterminated fragment.
            return tail
        window *= 4


def _last_complete_line(path: str) -> Optional[bytes]:
    """The last newline-terminated line of a shard, or None if it has none.

    Reads a growing tail window rather than the whole file: this runs on every
    append, and slurping a 64 MiB shard per event would make fsync-per-event look
    cheap by comparison.
    """
    size = os.path.getsize(path)
    if size == 0:
        return None
    window = 1 << 16
    while True:
        window = min(window, size)
        with open(path, "rb") as fh:
            fh.seek(size - window)
            tail = fh.read(window)
        end = tail.rfind(b"\n")
        if end == -1:
            if window == size:
                return None
            window *= 4
            continue
        start = tail.rfind(b"\n", 0, end)
        if start == -1 and window < size:
            # The line may extend before the window; widen rather than return a
            # truncated line whose `seq` would then be unparseable.
            window *= 4
            continue
        line = tail[start + 1: end]
        if not line.strip():
            # A blank last line would make this function report "no entries in
            # this shard", and the next append would then REUSE a sequence
            # number — a duplicate seq silently reorders the whole journal.
            raise JournalCorruption(
                f"{path}: the last complete line is blank; the next sequence "
                "number cannot be derived from it"
            )
        return line


def _fsync_dir(path: str) -> None:
    """Make a directory entry durable — a shard whose name is not on disk after
    a crash is a shard the next boot silently does not read."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: str, obj: Mapping[str, Any]) -> None:
    """Write-temp + fsync + rename. A half-written cursor would otherwise read
    as an unparseable file and stop every archive decision."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    data = schemas.canonical_bytes(obj) + b"\n"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_dir(directory)


__all__ = [
    "JOURNAL_ENTRY_SCHEMA", "BASE_SHARD_NAME", "ARCHIVE_DIRNAME", "CURSOR_DIRNAME",
    "FEED_PUBLICATION_NAME", "FEED_PUBLICATION_SCHEMA", "FEED_SHARD_SEAL_SCHEMA",
    "DEFAULT_MAX_SHARD_BYTES", "KINDS", "NATIVE_KINDS", "SCHEMA_BOUND_KINDS",
    "ACCEPTED_SCHEMAS_BY_KIND",
    "BOOTSTRAP_KNOWLEDGE_KINDS", "RECORD_ID_KEY_BY_KIND", "STORAGE_CLASSES",
    "TOMBSTONABLE_STORAGE_CLASSES", "NARRATIVE_KEYS",
    "KIND_CAMPAIGN_OPENED", "KIND_PROPOSAL_RECORDED", "KIND_CANDIDATE_RECORDED",
    "KIND_EVALUATION_EVENT", "KIND_CHAMPION_UPDATED",
    "KIND_RELEASE_PACKAGE_PREPARED", "KIND_OPERATOR_WAIVER_RECORDED",
    "KIND_SUPERSEDED", "KIND_RETRIEVAL_SUPERSEDED", "KIND_TOMBSTONE",
    "KIND_TORN_APPEND_DISCARDED", "KIND_OPERATOR_CONTROL_ACK", "KIND_VIEW_REBASED",
    "KIND_PROPOSAL_SKIPPED", "KIND_STOP_STATE", "KIND_PREFLIGHT_ATTESTATION",
    "KIND_MICROBENCH_RUN_COMPLETED", "KIND_T0_REFUSAL",
    "KIND_COMPOSITION_REQUESTED",
    "KIND_COMPOSITION_FAILED", "KIND_COMPOSITION_REJECTED",
    "KIND_OPERATOR_RELEASE_DRY_RUN_REQUESTED",
    "KIND_OPERATOR_RELEASE_DRY_RUN_TERMINATED",
    "KIND_ENROLLMENT", "KIND_LOOP_PHASE", "KIND_CAMPAIGN_SUPERVISOR_EVENT", "CAMPAIGN_SUPERVISOR_EVENT_SCHEMA",
    "CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V2",
    "CAMPAIGN_SUPERVISOR_EVENT_SCHEMA_V3",
    "CAMPAIGN_SUPERVISOR_EVENTS", "KIND_CANDIDATE_TRANSACTION",
    "KIND_WORKER_LIFECYCLE", "WORKER_LIFECYCLE_SCHEMA",
    "KIND_WORKER_ACQUISITION", "WORKER_ACQUISITION_SCHEMA",
    "KIND_ACTOR_PREPARATION",
    "KIND_CAMPAIGN_COMMAND_V2", "CAMPAIGN_COMMAND_V2_SCHEMA",
    "KIND_CAMPAIGN_COMMAND_V3", "CAMPAIGN_COMMAND_V3_SCHEMA",
    "KIND_MAINTENANCE_EXECUTION",
    "KIND_RETENTION_CATALOG_INSTALLED", "KIND_RETENTION_OWNER_RECORDED",
    "KIND_UNIFIED_DRIVER_ISSUED", "UNIFIED_DRIVER_ISSUED_SCHEMA",
    "KIND_UNIFIED_DRIVER_SETTLED", "UNIFIED_DRIVER_SETTLED_SCHEMA",
    "UNIFIED_DRIVER_SETTLED_SCHEMA_V2", "KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED",
    "UNIFIED_DRIVER_CHILD_ACCOUNTED_SCHEMA", "KIND_UNIFIED_DRIVER_CHILD_INTENT",
    "UNIFIED_DRIVER_CHILD_INTENT_SCHEMA", "KIND_UNIFIED_DRIVER_CHILD_INTENT_RESOLVED",
    "UNIFIED_DRIVER_CHILD_INTENT_RESOLVED_SCHEMA",
    "KIND_A2_RUNTIME_EXECUTION", "A2_RUNTIME_EXECUTION_SCHEMA", "A2_UNIT_RECORD_SCHEMA",
    "CANDIDATE_TRANSACTION_SCHEMA", "CANDIDATE_TRANSACTION_PHASES",
    "CANDIDATE_TRANSACTION_OPERATIONS",
    "KIND_PLANNED_SERVING_ARM_CAPTURED", "PLANNED_SERVING_ARM_CAPTURE_SCHEMA",
    "PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V2",
    "PLANNED_SERVING_ARM_CAPTURE_SCHEMA_V3",
    "tombstone_view_key",
    "Journal", "JournalEntry", "JournalDefect", "ShardRef", "TornTail",
    "ReadReport", "Cursor", "DurablePublication", "DurableFeedBatch", "Views",
    "JournalError", "JournalCorruption", "ShardGapError", "ViewConsistencyError",
    "SupersessionError", "RetrievalCitationError", "CursorError",
    "CursorProofPending",
    "rebuild_views", "check_view_consistency", "assert_views_consistent",
    "events_digest", "retrieval_filter", "strip_narrative",
]
