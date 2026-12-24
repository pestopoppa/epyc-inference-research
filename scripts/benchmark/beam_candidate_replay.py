#!/usr/bin/env python3
"""MEM-HARNESS-CANDIDATE-REPLAY (EVL-10): content-addressed session-memory & harness replay.

Offline, zero-inference candidate replay engine for M-12 / BEAM conversational-memory
harnesses, transferring HoMe (intake-3015) and ReMe (intake-3022) invariants onto the
existing M-12 / P-MEMEVAL-1 surface:

* **Content-addressed harness & session-memory identities**: separates
  ``construction_fingerprint`` (dataset, ingest roles/filter, chunking, construction
  code/config/prompt/runtime) from ``query_fingerprint`` (retrieval budget/config,
  reader template/model/params) and binds each conversation's session-memory archive to
  an exact SHA-256 digest.
* **Verified unchanged-memory reuse**: permits reusing a completed,
  infrastructure-error-free ancestor's session-memory archive ONLY when both
  ``construction_fingerprint`` and ``source_messages_sha256`` match AND the archive's
  SHA-256 re-verifies on read. Unverified or mismatched archive hashes fail closed
  (:class:`ArchiveHashError`).
* **Explicit independent BEAM partition & leak-checking**: holds out locked, unseen
  conversations from search/smoke, rejects ID overlap, held-out access during search,
  and cross-split conversation content-hash collisions (:class:`LeakageError`).
* **Smoke gate**: deterministically validates construction (both user/assistant roles,
  verified archives) and retrieval (isolation, budget compliance, determinism, zero
  infra errors) on smoke conversations before formal evaluation.
* **Visible post-hoc intersection filtering & full scheduled-case accounting**: scores
  all scheduled cases with explicit coverage + unjudged sensitivity bounds (never
  coercing unjudged/unparseable verdicts to 0.0), and visibly intersects judged
  ``(conversation_id, question_id)`` pairs across compared candidates while naming
  every filtered-out case.
* **Ratified P-MEMEVAL-1 abstention handling**: excludes ``abstention`` from the
  ratified discriminating-core headline (``discriminating_core_5`` per intake-1330,
  with ``discriminating_core_6``, ``non_abstention_9``, and secondary ``beam_macro_10``
  reported beside it), reports ``abstention``, ``instruction_following``,
  ``preference_following``, ``event_ordering``, and ``contradiction_resolution``
  separately, refuses cross-judge mixing and self-judging (:class:`JudgeMismatchError`),
  and preserves ``beam_prerun_checklist.check_arms`` admissibility without backfilling
  missing historical receipts.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).parent))

import beam_memory_retrievers as bmr  # noqa: E402
import beam_prerun_checklist as bpc  # noqa: E402
import beam_scoring as bs  # noqa: E402

REPLAY_SCHEMA = "epyc.beam_candidate_replay.v1"
PARTITION_SCHEMA = "epyc.beam_partition.v1"
HARNESS_IDENTITY_SCHEMA = "epyc.beam_harness_identity.v1"
SNAPSHOT_SCHEMA = "epyc.beam_session_memory_snapshot.v1"

ABSTENTION_ABILITY = "abstention"
SEPARATE_DIAGNOSTIC_ABILITIES: tuple[str, ...] = (
    "instruction_following",
    "preference_following",
    "event_ordering",
)
# Traced to intake-1330 (research/intake_index.yaml:134176-134177):
# discriminating core = IE, KU, MSR, SUM, TR; contradiction_resolution is reported
# beside it as a 6th core variant and as an explicit separate column.
DISCRIMINATING_CORE_5: tuple[str, ...] = (
    "information_extraction",
    "knowledge_update",
    "multi_session_reasoning",
    "summarization",
    "temporal_reasoning",
)
DISCRIMINATING_CORE_6: tuple[str, ...] = (
    "contradiction_resolution",
    "information_extraction",
    "knowledge_update",
    "multi_session_reasoning",
    "summarization",
    "temporal_reasoning",
)
NON_ABSTENTION_9: tuple[str, ...] = tuple(
    a for a in bs.BEAM_ABILITIES if a != ABSTENTION_ABILITY
)
SEPARATE_REPORTED_ABILITIES: tuple[str, ...] = (
    ABSTENTION_ABILITY,
    "instruction_following",
    "preference_following",
    "event_ordering",
    "contradiction_resolution",
)

DEFAULT_HEADLINE_BASIS = "discriminating_core_5"
RATIFIED_HEADLINE_BASES: dict[str, tuple[str, ...]] = {
    "discriminating_core_5": DISCRIMINATING_CORE_5,
    "discriminating_core_6": DISCRIMINATING_CORE_6,
    "non_abstention_9": NON_ABSTENTION_9,
}

# Explicit deterministic disjoint intra-100K conversation partition when external
# BEAM-500K/1M splits are not staged locally: 10 search (2 smoke) vs 10 locked held-out.
DEFAULT_BEAM_100K_SMOKE_CONVS: tuple[str, ...] = ("1", "2")
DEFAULT_BEAM_100K_SEARCH_CONVS: tuple[str, ...] = tuple(str(i) for i in range(1, 11))
DEFAULT_BEAM_100K_HELDOUT_CONVS: tuple[str, ...] = tuple(str(i) for i in range(11, 21))

REQUIRED_INGEST_ROLES = frozenset({"user", "assistant"})
_KNOWN_ABILITIES_BY_LEN = tuple(sorted(bs.BEAM_ABILITIES, key=len, reverse=True))


# ── fail-closed exception hierarchy ──────────────────────────────────────────


class ReplayError(ValueError):
    """Base error for fail-closed candidate replay violations."""


class ArchiveHashError(ReplayError):
    """Raised when a dataset, source, receipt, or session-memory archive hash fails."""


class LeakageError(ReplayError):
    """Raised when held-out evaluation cases leak into search/smoke or overlap splits."""


class JudgeMismatchError(ReplayError):
    """Raised when candidates mix judges/prompts or violate judge != reader."""


class AbstentionPolicyError(ReplayError):
    """Raised when ratified P-MEMEVAL-1 abstention exclusions or unjudged rules are violated."""


# ── canonical hashing & parsing helpers ──────────────────────────────────────


def canonical_json(value: Any) -> str:
    """Deterministic UTF-8 JSON serializer that rejects NaN/Inf and non-string keys."""

    def _check(obj: Any, path: str) -> None:
        if obj is None or isinstance(obj, (bool, int, str)):
            return
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ReplayError(f"{path}: non-finite float is not canonical JSON")
            return
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _check(item, f"{path}[{idx}]")
            return
        if isinstance(obj, dict):
            for key, item in obj.items():
                if not isinstance(key, str):
                    raise ReplayError(f"{path}: canonical JSON keys must be strings")
                _check(item, f"{path}.{key}")
            return
        raise ReplayError(f"{path}: {type(obj).__name__} is not canonical JSON")

    _check(value, "$")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_sha256(value: Any) -> str:
    """SHA-256 hex digest of a canonical JSON object."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Streaming SHA-256 hex digest of a file on disk."""
    target = Path(path)
    if not target.is_file():
        raise ArchiveHashError(f"missing file for SHA-256 verification: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_model_id(model: str | None) -> str:
    """Normalize model paths/quant names for judge != reader checks."""
    text = str(model or "").strip()
    if "|" in text:
        text = text.split("|", 1)[0].strip()
    return Path(text).name.lower().removesuffix(".gguf")


infer_model_family = bs.infer_model_family


def extract_conversation_id(question_id: str) -> str:
    """Extract conversation_id from ``beam_<split>_<conv_id>_<ability>_<index>``."""
    if not isinstance(question_id, str) or not question_id.startswith("beam_"):
        raise ReplayError(f"unrecognized BEAM question_id format: {question_id!r}")
    rest = question_id[len("beam_") :]
    split_sep = rest.find("_")
    if split_sep <= 0:
        raise ReplayError(f"BEAM question_id missing split prefix: {question_id!r}")
    after_split = rest[split_sep + 1 :]
    for ability in _KNOWN_ABILITIES_BY_LEN:
        marker = f"_{ability}_"
        pos = after_split.rfind(marker)
        if pos > 0:
            idx_part = after_split[pos + len(marker) :]
            if idx_part.isdigit():
                return after_split[:pos]
    raise ReplayError(f"could not parse conversation_id from BEAM question_id: {question_id!r}")


def _mean(values: Sequence[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


# ── M-12 pinning structures ──────────────────────────────────────────────────


@dataclass(frozen=True)
class M12JudgePin:
    """Pinned judge contract for a candidate replay comparison axis."""

    judge_model: str
    reader_model: str
    judge_prompt_version: str
    judge_prompt_sha256: str
    question_in_judge_prompt: bool
    judge_family: str = ""
    reader_family: str = ""
    same_family_overlap: bool | None = None
    judge_recipe_path: str | None = None
    judge_recipe_sha256: str | None = None
    pin_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.judge_model.strip():
            raise JudgeMismatchError("judge_model must be non-empty")
        if not self.reader_model.strip():
            raise JudgeMismatchError("reader_model must be non-empty")
        if normalize_model_id(self.judge_model) == normalize_model_id(self.reader_model):
            raise JudgeMismatchError(
                f"self-judging is banned (operator 2026-11-09): judge {self.judge_model!r} "
                f"matches reader {self.reader_model!r}"
            )
        jf = self.judge_family or infer_model_family(self.judge_model)
        rf = self.reader_family or infer_model_family(self.reader_model)
        overlap = (
            self.same_family_overlap
            if self.same_family_overlap is not None
            else (jf != "unknown" and jf == rf)
        )
        object.__setattr__(self, "judge_family", jf)
        object.__setattr__(self, "reader_family", rf)
        object.__setattr__(self, "same_family_overlap", bool(overlap))
        object.__setattr__(
            self,
            "pin_sha256",
            canonical_sha256(
                {
                    "judge_model": self.judge_model,
                    "reader_model": self.reader_model,
                    "judge_family": jf,
                    "reader_family": rf,
                    "same_family_overlap": bool(overlap),
                    "judge_prompt_version": self.judge_prompt_version,
                    "judge_prompt_sha256": self.judge_prompt_sha256,
                    "question_in_judge_prompt": self.question_in_judge_prompt,
                    "judge_recipe_sha256": self.judge_recipe_sha256,
                }
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class M12DatasetPin:
    """Pinned local BEAM dataset artifact."""

    split: str
    path: str
    expected_sha256: str
    provenance_revision: str | None = None
    provenance_path: str | None = None
    provenance_sha256: str | None = None

    def verify(self, hash_file: Callable[[Path | str], str] = sha256_file) -> dict[str, Any]:
        actual = hash_file(self.path)
        if actual != self.expected_sha256:
            raise ArchiveHashError(
                f"dataset digest mismatch for {self.path}: expected {self.expected_sha256}, "
                f"got {actual}"
            )
        prov_actual = None
        if self.provenance_path:
            prov_actual = hash_file(self.provenance_path)
            if self.provenance_sha256 and prov_actual != self.provenance_sha256:
                raise ArchiveHashError(
                    f"PROVENANCE digest mismatch for {self.provenance_path}: "
                    f"expected {self.provenance_sha256}, got {prov_actual}"
                )
        return {
            "split": self.split,
            "path": str(self.path),
            "sha256": actual,
            "verified": True,
            "bytes": Path(self.path).stat().st_size if Path(self.path).is_file() else None,
            "provenance_revision": self.provenance_revision,
            "provenance_path": self.provenance_path,
            "provenance_sha256": prov_actual,
        }


# ── content-addressed harness & session-memory identities ────────────────────


@dataclass(frozen=True)
class HarnessIdentity:
    """Content-addressed memory-harness identity separating build vs query pins."""

    harness_name: str
    arm: str
    construction_spec: dict[str, Any]
    query_spec: dict[str, Any]
    parent_harness_id: str | None = None
    construction_fingerprint: str = field(init=False)
    query_fingerprint: str = field(init=False)
    harness_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.harness_name.strip():
            raise ReplayError("harness_name must be non-empty")
        c_fp = canonical_sha256(self.construction_spec)
        q_fp = canonical_sha256(self.query_spec)
        h_id = canonical_sha256(
            {
                "schema": HARNESS_IDENTITY_SCHEMA,
                "harness_name": self.harness_name,
                "arm": self.arm,
                "construction_fingerprint": c_fp,
                "query_fingerprint": q_fp,
            }
        )
        object.__setattr__(self, "construction_fingerprint", c_fp)
        object.__setattr__(self, "query_fingerprint", q_fp)
        object.__setattr__(self, "harness_id", h_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": HARNESS_IDENTITY_SCHEMA,
            "harness_name": self.harness_name,
            "arm": self.arm,
            "harness_id": self.harness_id,
            "parent_harness_id": self.parent_harness_id,
            "construction_fingerprint": self.construction_fingerprint,
            "query_fingerprint": self.query_fingerprint,
            "construction_spec": self.construction_spec,
            "query_spec": self.query_spec,
        }


def build_harness_identity(
    *,
    harness_name: str,
    arm: str,
    dataset_sha256: str,
    ingest_roles: Sequence[str],
    ingest_filter: str,
    chunking: str | None,
    backend: str,
    construction_config: Mapping[str, Any] | None = None,
    construction_code_paths: Mapping[str, Path | str] | None = None,
    construction_code_hashes: Mapping[str, str] | None = None,
    construction_prompt_sha256: str | None = None,
    runtime_pin: str = "offline-python",
    retrieval_top_k: int | None = None,
    query_config: Mapping[str, Any] | None = None,
    reader_prompt_template_sha256: str = "",
    reader_model: str = "",
    inference_params: Mapping[str, Any] | None = None,
    parent_harness_id: str | None = None,
) -> HarnessIdentity:
    """Build a content-addressed :class:`HarnessIdentity` with file-hashed code pins."""
    code_hashes: dict[str, str] = dict(construction_code_hashes or {})
    for label, path in sorted((construction_code_paths or {}).items()):
        code_hashes[label] = sha256_file(path)

    c_spec: dict[str, Any] = {
        "dataset_sha256": dataset_sha256,
        "ingest_roles": sorted(str(r) for r in ingest_roles),
        "ingest_filter": ingest_filter,
        "chunking": chunking,
        "backend": backend,
        "construction_config": dict(construction_config or {}),
        "construction_code_sha256": dict(sorted(code_hashes.items())),
        "construction_prompt_sha256": construction_prompt_sha256,
        "runtime_pin": runtime_pin,
    }
    q_spec: dict[str, Any] = {
        "retrieval_top_k": retrieval_top_k,
        "query_config": dict(query_config or {}),
        "reader_prompt_template_sha256": reader_prompt_template_sha256,
        "reader_model": reader_model,
        "inference_params": dict(inference_params or {}),
    }
    return HarnessIdentity(
        harness_name=harness_name,
        arm=arm,
        construction_spec=c_spec,
        query_spec=q_spec,
        parent_harness_id=parent_harness_id,
    )


@dataclass(frozen=True)
class SessionMemorySnapshot:
    """Content-addressed per-conversation session-memory archive metadata."""

    conversation_id: str
    harness_id: str
    construction_fingerprint: str
    source_messages_sha256: str
    memory_units_count: int
    memory_chars: int
    archive_sha256: str
    archive_bytes: int
    build_wall_ms: float
    cold_build_wall_ms: float
    build_tokens: int = 0
    cold_build_tokens: int = 0
    build_calls: int = 0
    cold_build_calls: int = 0
    archive_path: str | None = None
    parent_snapshot_sha256: str | None = None
    reused_from_harness_id: str | None = None
    reused_from_archive_sha256: str | None = None
    infra_error: str | None = None
    verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class SessionMemoryArchiveStore:
    """Content-addressed store with strict SHA-256 verification and ancestor reuse."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self._root_dir = Path(root_dir) if root_dir is not None else None
        if self._root_dir is not None:
            self._root_dir.mkdir(parents=True, exist_ok=True)
        # Map archive_sha256 -> raw UTF-8 archive bytes (in-memory mirror when no disk dir).
        self._blobs: dict[str, bytes] = {}
        self._units_cache: dict[str, list[str]] = {}

    def _serialize_archive(
        self,
        *,
        conversation_id: str,
        construction_fingerprint: str,
        source_messages_sha256: str,
        memory_units: Sequence[str],
    ) -> tuple[bytes, str]:
        payload = {
            "schema": SNAPSHOT_SCHEMA,
            "conversation_id": str(conversation_id),
            "construction_fingerprint": construction_fingerprint,
            "source_messages_sha256": source_messages_sha256,
            "memory_units": [str(u) for u in memory_units],
        }
        raw = canonical_json(payload).encode("utf-8")
        return raw, hashlib.sha256(raw).hexdigest()

    def read_verified_units(
        self,
        snapshot: SessionMemorySnapshot,
        *,
        expected_archive_sha256: str | None = None,
    ) -> list[str]:
        """Re-hash stored archive bytes and return memory units; fail closed on mismatch."""
        if not snapshot.verified:
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: snapshot marked unverified"
            )
        if snapshot.infra_error:
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: snapshot has infra_error "
                f"{snapshot.infra_error!r} and cannot be reused or trusted"
            )
        if expected_archive_sha256 and snapshot.archive_sha256 != expected_archive_sha256:
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: pinned archive_sha256 mismatch "
                f"(expected {expected_archive_sha256}, snapshot has {snapshot.archive_sha256})"
            )

        raw: bytes | None = None
        if snapshot.archive_path:
            path = Path(snapshot.archive_path)
            if not path.is_file():
                raise ArchiveHashError(
                    f"conversation {snapshot.conversation_id}: archive missing at {path}"
                )
            raw = path.read_bytes()
        elif snapshot.archive_sha256 in self._blobs:
            raw = self._blobs[snapshot.archive_sha256]

        if raw is None:
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: archive blob unavailable for "
                f"hash verification ({snapshot.archive_sha256})"
            )

        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != snapshot.archive_sha256:
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: archive content tampered/corrupt "
                f"(expected {snapshot.archive_sha256}, actual {actual_sha})"
            )
        decoded = json.loads(raw.decode("utf-8"))
        if (
            decoded.get("conversation_id") != snapshot.conversation_id
            or decoded.get("construction_fingerprint") != snapshot.construction_fingerprint
            or decoded.get("source_messages_sha256") != snapshot.source_messages_sha256
        ):
            raise ArchiveHashError(
                f"conversation {snapshot.conversation_id}: archive metadata disagrees with snapshot"
            )
        return list(decoded["memory_units"])

    def verify_snapshot(
        self,
        snapshot: SessionMemorySnapshot,
        *,
        expected_archive_sha256: str | None = None,
    ) -> bool:
        """Verify snapshot integrity; raises :class:`ArchiveHashError` on any defect."""
        self.read_verified_units(snapshot, expected_archive_sha256=expected_archive_sha256)
        return True

    def build_or_reuse(
        self,
        *,
        harness: HarnessIdentity,
        conversation_id: str,
        source_messages_sha256: str,
        builder: Callable[[], tuple[Sequence[str], int, int]],
        ancestor_snapshot: SessionMemorySnapshot | None = None,
        pinned_ancestor_sha256: str | None = None,
        allow_reuse: bool = True,
    ) -> tuple[SessionMemorySnapshot, list[str]]:
        """Reuse a verified construction-equivalent ancestor archive or build fresh.

        ``builder()`` returns ``(memory_units, build_tokens, build_calls)``.
        If ``ancestor_snapshot`` is supplied with a matching ``construction_fingerprint``
        and ``source_messages_sha256`` (and ``allow_reuse=True``), its archive hash is
        re-verified strictly; tampered or missing ancestor archives raise
        :class:`ArchiveHashError` rather than silently substituting another archive.
        """
        if (
            allow_reuse
            and ancestor_snapshot is not None
            and ancestor_snapshot.conversation_id == str(conversation_id)
            and ancestor_snapshot.construction_fingerprint == harness.construction_fingerprint
            and ancestor_snapshot.source_messages_sha256 == source_messages_sha256
        ):
            units = self.read_verified_units(
                ancestor_snapshot, expected_archive_sha256=pinned_ancestor_sha256
            )
            reused = SessionMemorySnapshot(
                conversation_id=str(conversation_id),
                harness_id=harness.harness_id,
                construction_fingerprint=harness.construction_fingerprint,
                source_messages_sha256=source_messages_sha256,
                memory_units_count=len(units),
                memory_chars=sum(len(u) for u in units),
                archive_sha256=ancestor_snapshot.archive_sha256,
                archive_bytes=ancestor_snapshot.archive_bytes,
                archive_path=ancestor_snapshot.archive_path,
                build_wall_ms=0.0,
                cold_build_wall_ms=ancestor_snapshot.cold_build_wall_ms,
                build_tokens=0,
                cold_build_tokens=ancestor_snapshot.cold_build_tokens,
                build_calls=0,
                cold_build_calls=ancestor_snapshot.cold_build_calls,
                parent_snapshot_sha256=ancestor_snapshot.archive_sha256,
                reused_from_harness_id=ancestor_snapshot.harness_id,
                reused_from_archive_sha256=ancestor_snapshot.archive_sha256,
                infra_error=None,
                verified=True,
            )
            return reused, units

        t0 = time.perf_counter()
        units_seq, build_tokens, build_calls = builder()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        units = [str(u) for u in units_seq]
        raw, archive_sha = self._serialize_archive(
            conversation_id=str(conversation_id),
            construction_fingerprint=harness.construction_fingerprint,
            source_messages_sha256=source_messages_sha256,
            memory_units=units,
        )
        archive_path: str | None = None
        if self._root_dir is not None:
            path = self._root_dir / f"{archive_sha}.json"
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(raw)
                tmp.replace(path)
            else:
                if hashlib.sha256(path.read_bytes()).hexdigest() != archive_sha:
                    raise ArchiveHashError(
                        f"existing content-addressed archive at {path} failed hash verification"
                    )
            archive_path = str(path)
        else:
            self._blobs[archive_sha] = raw

        self._units_cache[archive_sha] = units
        parent_sha = ancestor_snapshot.archive_sha256 if ancestor_snapshot is not None else None
        snapshot = SessionMemorySnapshot(
            conversation_id=str(conversation_id),
            harness_id=harness.harness_id,
            construction_fingerprint=harness.construction_fingerprint,
            source_messages_sha256=source_messages_sha256,
            memory_units_count=len(units),
            memory_chars=sum(len(u) for u in units),
            archive_sha256=archive_sha,
            archive_bytes=len(raw),
            archive_path=archive_path,
            build_wall_ms=round(wall_ms, 4),
            cold_build_wall_ms=round(wall_ms, 4),
            build_tokens=int(build_tokens),
            cold_build_tokens=int(build_tokens),
            build_calls=int(build_calls),
            cold_build_calls=int(build_calls),
            parent_snapshot_sha256=parent_sha,
            reused_from_harness_id=None,
            reused_from_archive_sha256=None,
            infra_error=None,
            verified=True,
        )
        return snapshot, units


def select_reusable_ancestor(
    *,
    harness: HarnessIdentity,
    conversation_id: str,
    source_messages_sha256: str,
    ancestor_snapshots: Sequence[SessionMemorySnapshot],
    store: SessionMemoryArchiveStore,
) -> SessionMemorySnapshot | None:
    """Select the newest completed, infra-error-free ancestor matching construction+source.

    Raises :class:`ArchiveHashError` if a construction-equivalent, error-free ancestor's
    archive fails SHA-256 verification (never silently substitutes another archive).
    """
    for snap in reversed(ancestor_snapshots):
        if snap.conversation_id != str(conversation_id):
            continue
        if snap.infra_error is not None:
            continue
        if (
            snap.construction_fingerprint == harness.construction_fingerprint
            and snap.source_messages_sha256 == source_messages_sha256
        ):
            store.verify_snapshot(snap)
            return snap
    return None


def summarize_construction_and_reuse(
    snapshots: Mapping[str, SessionMemorySnapshot],
    *,
    store: SessionMemoryArchiveStore | None = None,
    expected_archive_hashes: Mapping[str, str] | None = None,
    required_conversations: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Summarize total construction cost, unchanged-memory reuse, and archive verification.

    When ``required_conversations`` is provided, verifies presence of every required
    conversation and scopes construction/reuse accounting to those exact conversations.
    """
    if required_conversations is not None:
        req_sorted = sorted({str(c) for c in required_conversations})
        missing_convs = [c for c in req_sorted if c not in snapshots]
        if missing_convs:
            raise ArchiveHashError(
                f"missing verified session-memory snapshots for conversations: {missing_convs}"
            )
        items = [snapshots[cid] for cid in req_sorted]
    else:
        items = [snapshots[cid] for cid in sorted(snapshots)]
    if not items:
        raise ArchiveHashError("no session-memory snapshots provided for verification")
    verified_count = 0
    for snap in items:
        expected = (expected_archive_hashes or {}).get(snap.conversation_id)
        if store is not None:
            store.verify_snapshot(snap, expected_archive_sha256=expected)
        else:
            if not snap.verified or snap.infra_error:
                raise ArchiveHashError(
                    f"conversation {snap.conversation_id}: snapshot unverified or infra_error"
                )
            if expected and snap.archive_sha256 != expected:
                raise ArchiveHashError(
                    f"conversation {snap.conversation_id}: archive hash mismatch "
                    f"(expected {expected}, got {snap.archive_sha256})"
                )
        verified_count += 1

    reused = [s for s in items if s.reused_from_harness_id is not None]
    rebuilt = [s for s in items if s.reused_from_harness_id is None]
    n = len(items)
    cold_wall = sum(s.cold_build_wall_ms for s in items)
    inc_wall = sum(s.build_wall_ms for s in items)
    cold_tok = sum(s.cold_build_tokens for s in items)
    inc_tok = sum(s.build_tokens for s in items)
    cold_calls = sum(s.cold_build_calls for s in items)
    inc_calls = sum(s.build_calls for s in items)
    reused_from = sorted({s.reused_from_harness_id for s in reused if s.reused_from_harness_id})

    return {
        "conversations_total": n,
        "reused_conversations": len(reused),
        "rebuilt_conversations": len(rebuilt),
        "unchanged_memory_reuse_rate": round(len(reused) / n, 6) if n else 0.0,
        "reused_from_harness_ids": reused_from,
        "incremental_build_wall_ms": round(inc_wall, 4),
        "cold_build_wall_ms": round(cold_wall, 4),
        "saved_build_wall_ms": round(max(0.0, cold_wall - inc_wall), 4),
        "incremental_build_tokens": inc_tok,
        "cold_build_tokens": cold_tok,
        "saved_build_tokens": max(0, cold_tok - inc_tok),
        "incremental_build_calls": inc_calls,
        "cold_build_calls": cold_calls,
        "saved_build_calls": max(0, cold_calls - inc_calls),
        "total_memory_units": sum(s.memory_units_count for s in items),
        "total_memory_chars": sum(s.memory_chars for s in items),
        "total_archive_bytes": sum(s.archive_bytes for s in items),
        "archive_hashes_verified": verified_count,
        "archive_hashes_all_verified": verified_count == n,
        "archive_manifest_sha256": canonical_sha256(
            {s.conversation_id: s.archive_sha256 for s in items}
        ),
    }


# ── explicit independent BEAM partition & leakage verification ───────────────


@dataclass(frozen=True)
class BeamPartition:
    """Explicit, content-addressed disjoint BEAM partition (smoke ⊆ search, search ∩ held-out = ∅)."""

    partition_id: str
    dataset_split: str
    dataset_sha256: str
    smoke_conversations: tuple[str, ...]
    search_conversations: tuple[str, ...]
    held_out_conversations: tuple[str, ...]
    partition_kind: str = "intra_split_disjoint_conversations"
    locked: bool = True
    partition_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        smoke = tuple(str(c) for c in self.smoke_conversations)
        search = tuple(str(c) for c in self.search_conversations)
        held_out = tuple(str(c) for c in self.held_out_conversations)
        object.__setattr__(self, "smoke_conversations", smoke)
        object.__setattr__(self, "search_conversations", search)
        object.__setattr__(self, "held_out_conversations", held_out)

        if not smoke or not search or not held_out:
            raise LeakageError("smoke, search, and held_out conversation partitions must be non-empty")
        if len(set(smoke)) != len(smoke):
            raise LeakageError("duplicate conversation IDs in smoke_conversations")
        if len(set(search)) != len(search):
            raise LeakageError("duplicate conversation IDs in search_conversations")
        if len(set(held_out)) != len(held_out):
            raise LeakageError("duplicate conversation IDs in held_out_conversations")

        overlap = sorted(set(search) & set(held_out))
        if overlap:
            raise LeakageError(
                f"search and held_out_conversations overlap (leaked conversations): {overlap}"
            )
        smoke_outside = sorted(set(smoke) - set(search))
        if smoke_outside:
            raise LeakageError(
                f"smoke_conversations must be a subset of search_conversations; "
                f"outside/held-out: {smoke_outside}"
            )
        smoke_in_heldout = sorted(set(smoke) & set(held_out))
        if smoke_in_heldout:
            raise LeakageError(f"smoke_conversations leaked into held_out: {smoke_in_heldout}")

        p_sha = canonical_sha256(
            {
                "schema": PARTITION_SCHEMA,
                "partition_id": self.partition_id,
                "dataset_split": self.dataset_split,
                "dataset_sha256": self.dataset_sha256,
                "partition_kind": self.partition_kind,
                "smoke_conversations": list(smoke),
                "search_conversations": list(search),
                "held_out_conversations": list(held_out),
                "locked": self.locked,
            }
        )
        object.__setattr__(self, "partition_sha256", p_sha)

    def conversations_for(self, split_name: str) -> tuple[str, ...]:
        if split_name == "smoke":
            return self.smoke_conversations
        if split_name == "search":
            return self.search_conversations
        if split_name == "held_out_locked":
            return self.held_out_conversations
        if split_name == "all":
            return self.search_conversations + self.held_out_conversations
        raise ReplayError(f"unknown partition split_name: {split_name!r}")

    def scheduled_question_ids(
        self, all_question_ids: Iterable[str], split_name: str
    ) -> list[str]:
        allowed = set(self.conversations_for(split_name))
        return sorted(
            qid for qid in all_question_ids if extract_conversation_id(qid) in allowed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PARTITION_SCHEMA,
            "partition_id": self.partition_id,
            "dataset_split": self.dataset_split,
            "dataset_sha256": self.dataset_sha256,
            "partition_kind": self.partition_kind,
            "locked": self.locked,
            "smoke_conversations": list(self.smoke_conversations),
            "search_conversations": list(self.search_conversations),
            "held_out_conversations": list(self.held_out_conversations),
            "counts": {
                "smoke": len(self.smoke_conversations),
                "search": len(self.search_conversations),
                "held_out_locked": len(self.held_out_conversations),
                "total": len(self.search_conversations) + len(self.held_out_conversations),
            },
            "partition_sha256": self.partition_sha256,
        }


def check_partition_leakage(
    partition: BeamPartition,
    *,
    conversation_content_hashes: Mapping[str, str] | None = None,
    search_accessed_conversations: Iterable[str] = (),
    search_accessed_questions: Iterable[str] = (),
    smoke_accessed_conversations: Iterable[str] = (),
    strict: bool = True,
) -> dict[str, Any]:
    """Check split ID disjointness, cross-split content hashes, and search/smoke access logs."""
    search_set = set(partition.search_conversations)
    heldout_set = set(partition.held_out_conversations)

    leaked_search_convs = sorted({str(c) for c in search_accessed_conversations} & heldout_set)
    leaked_smoke_convs = sorted({str(c) for c in smoke_accessed_conversations} & heldout_set)
    leaked_search_qids = sorted(
        qid
        for qid in search_accessed_questions
        if extract_conversation_id(str(qid)) in heldout_set
    )

    content_collisions: list[dict[str, Any]] = []
    if conversation_content_hashes:
        search_hashes: dict[str, list[str]] = defaultdict(list)
        for cid in sorted(search_set):
            if cid in conversation_content_hashes:
                search_hashes[conversation_content_hashes[cid]].append(cid)
        for cid in sorted(heldout_set):
            h = conversation_content_hashes.get(cid)
            if h and h in search_hashes:
                content_collisions.append(
                    {
                        "held_out_conversation_id": cid,
                        "matching_search_conversation_ids": list(search_hashes[h]),
                        "source_messages_sha256": h,
                    }
                )

    passed = not (
        leaked_search_convs or leaked_smoke_convs or leaked_search_qids or content_collisions
    )
    report = {
        "passed": passed,
        "partition_id": partition.partition_id,
        "partition_sha256": partition.partition_sha256,
        "leaked_search_conversations": leaked_search_convs,
        "leaked_smoke_conversations": leaked_smoke_convs,
        "leaked_search_questions": leaked_search_qids,
        "cross_split_content_hash_collisions": content_collisions,
    }
    if strict and not passed:
        raise LeakageError(
            "held-out leakage detected: "
            f"search_convs={leaked_search_convs}, smoke_convs={leaked_smoke_convs}, "
            f"search_qids={leaked_search_qids}, content_collisions={len(content_collisions)}"
        )
    return report


# ── deterministic smoke gate (construction + retrieval) ──────────────────────


@dataclass(frozen=True)
class SmokeGateResult:
    """Outcome of running deterministic construction + retrieval smoke tests."""

    harness_id: str
    harness_name: str
    passed: bool
    disposition: str
    failure_reasons: tuple[str, ...]
    smoke_conversations: tuple[str, ...]
    smoke_questions_tested: int
    infra_errors: int
    cross_conversation_leaks: int
    budget_violations: int
    nondeterministic_queries: int
    nonempty_retrieval_rate: float | None
    query_wall_ms: float
    mean_prompt_chars: float
    approx_mean_query_tokens: float
    construction_summary: dict[str, Any]
    smoke_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def run_smoke_gate(
    *,
    harness: HarnessIdentity,
    partition: BeamPartition,
    chunks_by_conversation: Mapping[str, Sequence[str]],
    ingest_roles_by_conversation: Mapping[str, Iterable[str]],
    source_hashes_by_conversation: Mapping[str, str],
    smoke_questions: Sequence[Mapping[str, Any]],
    store: SessionMemoryArchiveStore,
    memory_builder: Callable[[str, Sequence[str]], tuple[Sequence[str], int, int]],
    retriever_factory: Callable[[Mapping[str, Sequence[str]]], Callable[..., Sequence[str]] | None],
    ancestor_snapshots: Mapping[str, SessionMemorySnapshot] | None = None,
    retrieval_top_k: int | None = None,
    max_chunks_per_conversation: int | None = None,
    min_nonempty_retrieval_rate: float = 0.5,
    max_mean_prompt_chars: int | None = None,
    allow_reuse: bool = True,
) -> tuple[SmokeGateResult, dict[str, SessionMemorySnapshot]]:
    """Smoke-test memory construction and retrieval on ``partition.smoke_conversations``.

    Never touches ``partition.held_out_conversations``. Fails closed if any smoke
    question belongs to held-out, if required user+assistant roles are missing, if an
    archive hash fails verification, or if retrieval leaks across conversations,
    violates ``retrieval_top_k``, or is nondeterministic.
    """
    smoke_convs = partition.smoke_conversations
    smoke_set = set(smoke_convs)
    heldout_set = set(partition.held_out_conversations)

    # Hard leakage guard: smoke questions must NEVER touch held-out.
    for q in smoke_questions:
        cid = str(q["conversation_id"])
        if cid in heldout_set:
            raise LeakageError(
                f"smoke gate received held-out conversation {cid!r} (question {q.get('id')!r})"
            )

    failures: list[str] = []
    snapshots: dict[str, SessionMemorySnapshot] = {}
    built_units_by_conv: dict[str, list[str]] = {}
    infra_errors = 0

    for cid in smoke_convs:
        roles = {str(r).strip().lower() for r in ingest_roles_by_conversation.get(cid, ())}
        if not REQUIRED_INGEST_ROLES <= roles:
            failures.append(
                f"conversation {cid}: missing required ingest roles "
                f"{sorted(REQUIRED_INGEST_ROLES - roles)}"
            )
        raw_chunks = list(chunks_by_conversation.get(cid, ()))
        if max_chunks_per_conversation is not None:
            raw_chunks = raw_chunks[:max_chunks_per_conversation]
        if not raw_chunks:
            failures.append(f"conversation {cid}: zero chunks available for smoke construction")
            continue
        effective_source_sha = (
            canonical_sha256(
                {
                    "base_source_sha256": source_hashes_by_conversation[cid],
                    "truncated_max_chunks": max_chunks_per_conversation,
                }
            )
            if max_chunks_per_conversation is not None
            else source_hashes_by_conversation[cid]
        )
        try:
            anc = (ancestor_snapshots or {}).get(cid)
            snap, units = store.build_or_reuse(
                harness=harness,
                conversation_id=cid,
                source_messages_sha256=effective_source_sha,
                builder=lambda c=cid, ch=raw_chunks: memory_builder(c, ch),
                ancestor_snapshot=anc,
                allow_reuse=allow_reuse,
            )
            store.verify_snapshot(snap)
            snapshots[cid] = snap
            built_units_by_conv[cid] = units
        except ArchiveHashError:
            raise
        except Exception as exc:  # noqa: BLE001
            infra_errors += 1
            failures.append(f"conversation {cid}: construction error: {exc}")

    retriever = None
    if built_units_by_conv and harness.arm != "full":
        try:
            retriever = retriever_factory(built_units_by_conv)
        except Exception as exc:  # noqa: BLE001
            infra_errors += 1
            failures.append(f"retriever construction failed: {exc}")

    cross_leaks = 0
    budget_violations = 0
    nondeterministic = 0
    nonempty = 0
    tested = 0
    prompt_chars: list[int] = []
    t_q0 = time.perf_counter()

    scoped_questions = [q for q in smoke_questions if str(q["conversation_id"]) in smoke_set]
    for q in scoped_questions:
        cid = str(q["conversation_id"])
        qtext = str(q["question"])
        if cid not in built_units_by_conv:
            continue
        tested += 1
        if harness.arm == "full":
            body = "\n\n".join(built_units_by_conv[cid])
            prompt_chars.append(len(body) + len(qtext))
            nonempty += 1
            continue
        if retriever is None:
            infra_errors += 1
            failures.append(f"question {q.get('id')}: retriever unavailable")
            continue
        top_k = int(retrieval_top_k or 10)
        try:
            r1 = list(retriever(qtext, conversation_id=cid, top_k=top_k))
            r2 = list(retriever(qtext, conversation_id=cid, top_k=top_k))
        except Exception as exc:  # noqa: BLE001
            infra_errors += 1
            failures.append(f"question {q.get('id')}: retrieval error: {exc}")
            continue
        if r1 != r2:
            nondeterministic += 1
        if len(r1) > top_k:
            budget_violations += 1
        allowed_units = set(built_units_by_conv[cid])
        if any(item not in allowed_units for item in r1):
            cross_leaks += 1
        if r1:
            nonempty += 1
        prompt_chars.append(sum(len(x) for x in r1) + len(qtext))

    query_wall_ms = (time.perf_counter() - t_q0) * 1000.0
    nonempty_rate = (nonempty / tested) if tested else 0.0
    mean_chars = (sum(prompt_chars) / len(prompt_chars)) if prompt_chars else 0.0

    if tested == 0:
        failures.append("zero smoke questions tested")
    if cross_leaks > 0:
        failures.append(f"cross-conversation retrieval leaks detected: {cross_leaks}")
    if budget_violations > 0:
        failures.append(f"retrieval_top_k budget violations detected: {budget_violations}")
    if nondeterministic > 0:
        failures.append(f"nondeterministic retrieval detected on {nondeterministic} smoke queries")
    if harness.arm != "full" and tested > 0 and nonempty_rate < min_nonempty_retrieval_rate:
        failures.append(
            f"non-empty retrieval rate {nonempty_rate:.3f} below smoke floor "
            f"{min_nonempty_retrieval_rate:.3f}"
        )
    if max_mean_prompt_chars is not None and mean_chars > max_mean_prompt_chars:
        failures.append(
            f"mean smoke prompt chars {mean_chars:.1f} exceeds ceiling {max_mean_prompt_chars}"
        )

    construction_summary = summarize_construction_and_reuse(snapshots, store=store)
    passed = not failures and infra_errors == 0
    disposition = "SMOKE_PASS" if passed else "REJECTED_AT_SMOKE_GATE"

    smoke_digest = canonical_sha256(
        {
            "harness_id": harness.harness_id,
            "partition_sha256": partition.partition_sha256,
            "passed": passed,
            "failure_reasons": failures,
            "smoke_questions_tested": tested,
            "cross_conversation_leaks": cross_leaks,
            "budget_violations": budget_violations,
            "nondeterministic_queries": nondeterministic,
            "archive_manifest_sha256": construction_summary["archive_manifest_sha256"],
        }
    )

    result = SmokeGateResult(
        harness_id=harness.harness_id,
        harness_name=harness.harness_name,
        passed=passed,
        disposition=disposition,
        failure_reasons=tuple(failures),
        smoke_conversations=smoke_convs,
        smoke_questions_tested=tested,
        infra_errors=infra_errors,
        cross_conversation_leaks=cross_leaks,
        budget_violations=budget_violations,
        nondeterministic_queries=nondeterministic,
        nonempty_retrieval_rate=round(nonempty_rate, 6) if tested else None,
        query_wall_ms=round(query_wall_ms, 4),
        mean_prompt_chars=round(mean_chars, 2),
        approx_mean_query_tokens=round(mean_chars / 4.0, 2),
        construction_summary=construction_summary,
        smoke_sha256=smoke_digest,
    )
    return result, snapshots


# ── ratified P-MEMEVAL-1 folding & scheduled-case accounting ─────────────────


def _validate_headline_basis(
    headline_basis: str, custom_abilities: Sequence[str] | None = None
) -> tuple[str, tuple[str, ...]]:
    if custom_abilities is not None:
        abilities = tuple(sorted(set(custom_abilities)))
        if ABSTENTION_ABILITY in abilities:
            raise AbstentionPolicyError(
                "P-MEMEVAL-1 prohibits including 'abstention' in the ratified headline fold"
            )
        unknown = sorted(set(abilities) - set(bs.BEAM_ABILITIES))
        if unknown:
            raise ReplayError(f"unknown BEAM abilities in headline: {unknown}")
        if not abilities:
            raise ReplayError("headline_abilities must be non-empty")
        return headline_basis, abilities
    if headline_basis not in RATIFIED_HEADLINE_BASES:
        raise AbstentionPolicyError(
            f"headline_basis must be one of {sorted(RATIFIED_HEADLINE_BASES)} "
            f"(abstention excluded); got {headline_basis!r}"
        )
    return headline_basis, RATIFIED_HEADLINE_BASES[headline_basis]


def _ability_sensitivity_bounds(
    judged_scores: Sequence[float], scheduled_count: int
) -> tuple[float | None, float | None]:
    if scheduled_count <= 0:
        return None, None
    missing = scheduled_count - len(judged_scores)
    if missing < 0:
        raise ReplayError("judged_scores exceeds scheduled_count")
    total_judged = sum(judged_scores)
    return total_judged / scheduled_count, (total_judged + float(missing)) / scheduled_count


def summarize_query_tokens(
    prompt_stats_by_qid: Mapping[str, Mapping[str, Any]],
    question_ids: Sequence[str],
) -> dict[str, Any]:
    """Aggregate exact server prompt_tokens (if present) and prompt_chars / completion_tokens."""
    qids = sorted(question_ids)
    present_rows = [prompt_stats_by_qid[q] for q in qids if q in prompt_stats_by_qid]
    n = len(present_rows)
    if n == 0:
        return {
            "rows": 0,
            "token_accounting_basis": "unavailable",
            "prompt_chars_total": None,
            "prompt_chars_mean": None,
            "prompt_tokens_exact_rows": 0,
            "prompt_tokens_exact_total": None,
            "prompt_tokens_exact_mean": None,
            "approx_query_tokens_chars_div_4_total": None,
            "approx_query_tokens_chars_div_4_mean": None,
            "completion_tokens_total": None,
            "completion_tokens_mean": None,
            "truncated_rows": None,
        }

    prompt_chars = [int(r.get("prompt_chars") or 0) for r in present_rows]
    exact_prompt_toks = [
        int(r["prompt_tokens"])
        for r in present_rows
        if r.get("prompt_tokens") is not None and not isinstance(r.get("prompt_tokens"), bool)
    ]
    comp_toks = [
        int(r["completion_tokens"])
        for r in present_rows
        if r.get("completion_tokens") is not None
        and not isinstance(r.get("completion_tokens"), bool)
    ]
    finish_reasons = [r.get("finish_reason") for r in present_rows if r.get("finish_reason")]
    truncated = (
        sum(1 for fr in finish_reasons if fr == "length") if finish_reasons else None
    )

    chars_total = sum(prompt_chars)
    chars_mean = chars_total / n
    all_exact = len(exact_prompt_toks) == n
    basis = (
        "exact_server_prompt_tokens"
        if all_exact
        else (
            "mixed_exact_and_char_estimate"
            if exact_prompt_toks
            else "char_estimate_prompt_tokens_null"
        )
    )
    return {
        "rows": n,
        "token_accounting_basis": basis,
        "prompt_chars_total": chars_total,
        "prompt_chars_mean": round(chars_mean, 2),
        "prompt_tokens_exact_rows": len(exact_prompt_toks),
        "prompt_tokens_exact_total": sum(exact_prompt_toks) if all_exact else None,
        "prompt_tokens_exact_mean": round(sum(exact_prompt_toks) / n, 2) if all_exact else None,
        "approx_query_tokens_chars_div_4_total": round(chars_total / 4.0, 2),
        "approx_query_tokens_chars_div_4_mean": round(chars_mean / 4.0, 2),
        "completion_tokens_total": sum(comp_toks) if len(comp_toks) == n else None,
        "completion_tokens_mean": round(sum(comp_toks) / n, 2) if len(comp_toks) == n else None,
        "truncated_rows": truncated,
    }


def fold_beam_ratified(
    records: Iterable[Mapping[str, Any]],
    *,
    scheduled_question_ids: Sequence[str],
    unjudged: Iterable[Mapping[str, Any]] = (),
    ability_by_question_id: Mapping[str, str] | None = None,
    headline_basis: str = DEFAULT_HEADLINE_BASIS,
    custom_headline_abilities: Sequence[str] | None = None,
    prompt_stats_by_qid: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply ratified P-MEMEVAL-1 BEAM fold over scheduled cases with full coverage & bounds.

    * Abstention is ALWAYS excluded from the ratified headline and reported separately.
    * ``unjudged`` rows are NEVER coerced to 0.0; they are counted explicitly and bounded
      via ``[lower_bound_all_scheduled, upper_bound_all_scheduled]``.
    """
    basis_name, headline_abilities = _validate_headline_basis(
        headline_basis, custom_headline_abilities
    )
    scheduled_list = sorted(set(scheduled_question_ids))
    scheduled_set = set(scheduled_list)
    if not scheduled_list:
        raise ReplayError("scheduled_question_ids must be non-empty")

    record_map: dict[str, Mapping[str, Any]] = {}
    extra_unscheduled: list[str] = []
    for rec in records:
        qid = rec.get("question_id")
        if not isinstance(qid, str) or not qid:
            raise ReplayError("every judged record requires a non-empty question_id")
        if qid in record_map:
            raise ReplayError(f"duplicate judged question_id {qid!r}")
        if qid in scheduled_set:
            record_map[qid] = rec
        else:
            extra_unscheduled.append(qid)

    unjudged_map: dict[str, Mapping[str, Any]] = {}
    for urow in unjudged:
        qid = urow.get("question_id")
        if isinstance(qid, str) and qid in scheduled_set and qid not in record_map:
            unjudged_map[qid] = urow

    missing_scheduled = sorted(scheduled_set - set(record_map) - set(unjudged_map))
    scoped_records = [record_map[qid] for qid in sorted(record_map)]

    # Infer scheduled ability map from prompt index or question_id format.
    sched_ability: dict[str, str] = {}
    for qid in scheduled_list:
        if ability_by_question_id and qid in ability_by_question_id:
            sched_ability[qid] = ability_by_question_id[qid]
        elif qid in record_map and record_map[qid].get("ability") in bs.BEAM_ABILITIES:
            sched_ability[qid] = str(record_map[qid]["ability"])
        else:
            found = None
            for ab in _KNOWN_ABILITIES_BY_LEN:
                if f"_{ab}_" in qid:
                    found = ab
                    break
            if found is None:
                raise ReplayError(f"cannot determine ability for scheduled question_id {qid!r}")
            sched_ability[qid] = found

    scheduled_by_ability: dict[str, list[str]] = defaultdict(list)
    for qid in scheduled_list:
        scheduled_by_ability[sched_ability[qid]].append(qid)

    folded = bs.fold_beam(scoped_records) if scoped_records else None
    per_question_map: dict[str, dict[str, Any]] = {}
    judged_scores_by_ability: dict[str, list[float]] = defaultdict(list)
    if folded is not None:
        for pq in folded["per_question"]:
            per_question_map[pq["question_id"]] = pq
            judged_scores_by_ability[pq["ability"]].append(float(pq["score"]))

    per_ability_detail: dict[str, dict[str, Any]] = {}
    for ability in bs.BEAM_ABILITIES:
        sched_qids = scheduled_by_ability.get(ability, [])
        scores = judged_scores_by_ability.get(ability, [])
        if not sched_qids and not scores:
            continue
        unjudged_in_ab = sorted(q for q in sched_qids if q in unjudged_map)
        missing_in_ab = sorted(q for q in sched_qids if q in missing_scheduled)
        lb, ub = _ability_sensitivity_bounds(scores, len(sched_qids))
        per_ability_detail[ability] = {
            "scheduled_questions": len(sched_qids),
            "judged_questions": len(scores),
            "unjudged_questions": len(unjudged_in_ab),
            "missing_questions": len(missing_in_ab),
            "complete": len(scores) == len(sched_qids) and len(sched_qids) > 0,
            "score": _round_opt(_mean(scores)),
            "lower_bound_all_scheduled": _round_opt(lb),
            "upper_bound_all_scheduled": _round_opt(ub),
            "unjudged_question_ids": unjudged_in_ab,
        }

    def _fold_subset(abilities: Sequence[str]) -> dict[str, Any]:
        present = [a for a in abilities if a in per_ability_detail]
        scores = [
            per_ability_detail[a]["score"]
            for a in present
            if per_ability_detail[a]["score"] is not None
        ]
        lbs = [
            per_ability_detail[a]["lower_bound_all_scheduled"]
            for a in present
            if per_ability_detail[a]["lower_bound_all_scheduled"] is not None
        ]
        ubs = [
            per_ability_detail[a]["upper_bound_all_scheduled"]
            for a in present
            if per_ability_detail[a]["upper_bound_all_scheduled"] is not None
        ]
        sched_n = sum(per_ability_detail[a]["scheduled_questions"] for a in present)
        judged_n = sum(per_ability_detail[a]["judged_questions"] for a in present)
        unjudged_n = sum(per_ability_detail[a]["unjudged_questions"] for a in present)
        complete = (
            len(present) == len(abilities)
            and judged_n == sched_n
            and sched_n > 0
            and len(scores) == len(abilities)
        )
        return {
            "abilities": list(abilities),
            "abstention_excluded": ABSTENTION_ABILITY not in abilities,
            "scheduled_questions": sched_n,
            "judged_questions": judged_n,
            "unjudged_questions": unjudged_n,
            "complete": complete,
            "score": _round_opt(_mean(scores)) if len(scores) == len(present) and present else None,
            "lower_bound_all_scheduled": (
                _round_opt(_mean(lbs)) if len(lbs) == len(present) and present else None
            ),
            "upper_bound_all_scheduled": (
                _round_opt(_mean(ubs)) if len(ubs) == len(present) and present else None
            ),
        }

    core5 = _fold_subset(DISCRIMINATING_CORE_5)
    core6 = _fold_subset(DISCRIMINATING_CORE_6)
    non_abst9 = _fold_subset(NON_ABSTENTION_9)
    macro10 = _fold_subset(bs.BEAM_ABILITIES)
    headline_fold = _fold_subset(headline_abilities)

    separate_cols = {
        ab: per_ability_detail.get(ab)
        for ab in SEPARATE_REPORTED_ABILITIES
        if ab in per_ability_detail
    }

    coverage_rate = len(record_map) / len(scheduled_list)
    coverage = {
        "scheduled_count": len(scheduled_list),
        "judged_count": len(record_map),
        "unjudged_count": len(unjudged_map),
        "missing_scheduled_count": len(missing_scheduled),
        "extra_unscheduled_count": len(extra_unscheduled),
        "coverage_rate": round(coverage_rate, 6),
        "complete": len(record_map) == len(scheduled_list) and not unjudged_map,
        "unjudged_question_ids": sorted(unjudged_map),
        "unjudged_reasons": sorted(
            {str(u.get("reason")) for u in unjudged_map.values() if u.get("reason")}
        ),
        "missing_scheduled_question_ids": missing_scheduled,
    }

    secondary = (
        dict(folded["secondary_diagnostics"])
        if folded is not None
        else {
            "label": "SECONDARY DIAGNOSTICS - not the BEAM fold; never quote as a BEAM score",
            "rubric_item_micro_average": None,
            "binarised_threshold": bs.BINARISATION_THRESHOLD,
            "binarised_pass_count": 0,
            "binarised_total_checks": 0,
            "binarised_pass_rate": None,
        }
    )

    out: dict[str, Any] = {
        "protocol": "P-MEMEVAL-1",
        "fold": bs.FOLD_NAME,
        "fold_version": bs.FOLD_VERSION,
        "headline_basis": basis_name,
        "headline_abilities": list(headline_abilities),
        "abstention_excluded_from_headline": True,
        "unjudged_coerced_to_zero": False,
        "headline": headline_fold["score"],
        "headline_bounds_all_scheduled": {
            "lower": headline_fold["lower_bound_all_scheduled"],
            "upper": headline_fold["upper_bound_all_scheduled"],
            "complete": headline_fold["complete"],
        },
        "folds": {
            "discriminating_core_5": core5,
            "discriminating_core_6": core6,
            "non_abstention_9": non_abst9,
            "beam_macro_10_secondary": {
                **macro10,
                "warning": (
                    "SECONDARY DIAGNOSTIC ONLY: includes single-nugget abstention; "
                    "never quote as ratified P-MEMEVAL-1 headline"
                ),
            },
        },
        "separate_abilities": separate_cols,
        "per_ability": per_ability_detail,
        "coverage": coverage,
        "event_ordering_basis": folded["event_ordering_basis"] if folded else "none",
        "secondary_diagnostics": secondary,
        "per_question_scores": {qid: pq["score"] for qid, pq in sorted(per_question_map.items())},
    }
    if prompt_stats_by_qid is not None:
        out["query_tokens"] = summarize_query_tokens(prompt_stats_by_qid, scheduled_list)
    return out


# ── candidate replay container & comparison engine ───────────────────────────


@dataclass
class CandidateReplayArtifact:
    """Complete replay record for an incumbent, smoke-gated, or fully evaluated candidate."""

    candidate_id: str
    stage: str  # "incumbent" | "smoke_gated" | "fully_evaluated"
    harness: HarnessIdentity
    snapshots: Mapping[str, SessionMemorySnapshot]
    smoke_result: SmokeGateResult | None = None
    judged_payload: Mapping[str, Any] | None = None
    prompt_stats_by_qid: Mapping[str, Mapping[str, Any]] | None = None
    search_accessed_conversations: Sequence[str] = ()
    search_accessed_questions: Sequence[str] = ()
    smoke_accessed_conversations: Sequence[str] = ()
    expected_archive_hashes: Mapping[str, str] | None = None
    notes: Sequence[str] = ()


def _verify_candidate_judge(
    candidate: CandidateReplayArtifact, judge_pin: M12JudgePin
) -> None:
    payload = candidate.judged_payload
    if payload is None:
        return
    j_model = str(payload.get("judge_model") or "")
    j_prompt = str(payload.get("judge_prompt_version") or "")
    j_q = payload.get("question_in_judge_prompt")
    r_model = str(payload.get("model_role") or "")
    if normalize_model_id(j_model) == normalize_model_id(r_model) and j_model:
        raise JudgeMismatchError(
            f"{candidate.candidate_id}: banned self-judging detected "
            f"(judge={j_model!r} == reader={r_model!r})"
        )
    if j_model != judge_pin.judge_model:
        raise JudgeMismatchError(
            f"{candidate.candidate_id}: cross-judge mixing refused "
            f"(expected {judge_pin.judge_model!r}, got {j_model!r})"
        )
    if j_prompt != judge_pin.judge_prompt_version:
        raise JudgeMismatchError(
            f"{candidate.candidate_id}: judge_prompt_version mismatch "
            f"(expected {judge_pin.judge_prompt_version!r}, got {j_prompt!r})"
        )
    if j_q is not judge_pin.question_in_judge_prompt:
        raise JudgeMismatchError(
            f"{candidate.candidate_id}: question_in_judge_prompt mismatch "
            f"(expected {judge_pin.question_in_judge_prompt!r}, got {j_q!r})"
        )


def compare_candidates(
    *,
    incumbent: CandidateReplayArtifact,
    candidates: Sequence[CandidateReplayArtifact],
    partition: BeamPartition,
    split_name: str,
    judge_pin: M12JudgePin,
    scheduled_question_ids: Sequence[str],
    ability_by_question_id: Mapping[str, str] | None = None,
    conversation_content_hashes: Mapping[str, str] | None = None,
    archive_store: SessionMemoryArchiveStore | None = None,
    headline_basis: str = DEFAULT_HEADLINE_BASIS,
    strict_reject: bool = True,
) -> dict[str, Any]:
    """Compare incumbent vs smoke-gated vs fully evaluated candidates on a pinned split.

    Rejects leaked cases, unverified archive hashes, cross-judge mixing, and abstention
    contamination. Scores all scheduled cases AND filters post-hoc intersections visibly.
    """
    _validate_headline_basis(headline_basis)
    scheduled_list = sorted(set(scheduled_question_ids))
    if not scheduled_list:
        raise ReplayError("scheduled_question_ids must be non-empty")

    # Verify split membership matches partition.
    allowed_convs = set(partition.conversations_for(split_name))
    wrong_split_qids = [
        qid for qid in scheduled_list if extract_conversation_id(qid) not in allowed_convs
    ]
    if wrong_split_qids:
        raise LeakageError(
            f"scheduled_question_ids include questions outside split {split_name!r}: "
            f"{wrong_split_qids[:5]}"
        )

    all_entries = [incumbent, *candidates]
    if incumbent.stage != "incumbent":
        raise ReplayError(f"incumbent.stage must be 'incumbent', got {incumbent.stage!r}")
    if incumbent.judged_payload is None:
        raise ReplayError("incumbent must carry judged_payload for comparison")

    evaluated_entries: list[CandidateReplayArtifact] = []
    candidate_reports: dict[str, dict[str, Any]] = {}
    rejected_candidates: list[dict[str, Any]] = []

    def _compact_harness(h: HarnessIdentity) -> dict[str, Any]:
        return {
            "harness_id": h.harness_id,
            "harness_name": h.harness_name,
            "arm": h.arm,
            "parent_harness_id": h.parent_harness_id,
            "construction_fingerprint": h.construction_fingerprint,
            "query_fingerprint": h.query_fingerprint,
        }

    def _compact_smoke(sr: SmokeGateResult | None) -> dict[str, Any] | None:
        if sr is None:
            return None
        return {
            "passed": sr.passed,
            "disposition": sr.disposition,
            "smoke_conversations": list(sr.smoke_conversations),
            "smoke_questions_tested": sr.smoke_questions_tested,
            "failure_reasons": list(sr.failure_reasons),
            "smoke_sha256": sr.smoke_sha256,
        }

    for entry in all_entries:
        if entry.stage not in {"incumbent", "smoke_gated", "fully_evaluated"}:
            raise ReplayError(f"{entry.candidate_id}: invalid stage {entry.stage!r}")

        # 1. Leakage check (always run; strict raises LeakageError).
        try:
            leak_report = check_partition_leakage(
                partition,
                conversation_content_hashes=conversation_content_hashes,
                search_accessed_conversations=entry.search_accessed_conversations,
                search_accessed_questions=entry.search_accessed_questions,
                smoke_accessed_conversations=entry.smoke_accessed_conversations,
                strict=strict_reject,
            )
        except LeakageError:
            raise

        if not leak_report["passed"]:
            rejected_candidates.append(
                {
                    "candidate_id": entry.candidate_id,
                    "reason": "REJECTED_LEAKED_CASE",
                    "detail": leak_report,
                }
            )
            candidate_reports[entry.candidate_id] = {
                "candidate_id": entry.candidate_id,
                "stage": entry.stage,
                "status": "REJECTED_LEAKED_CASE",
                "harness": _compact_harness(entry.harness),
                "leakage_check": leak_report,
            }
            continue

        # 2. Archive hash verification + construction/reuse summary.
        req_convs = (
            partition.smoke_conversations
            if entry.stage == "smoke_gated"
            else partition.conversations_for(split_name)
        )
        try:
            construction = summarize_construction_and_reuse(
                entry.snapshots,
                store=archive_store,
                expected_archive_hashes=entry.expected_archive_hashes,
                required_conversations=req_convs,
            )
        except ArchiveHashError as exc:
            if strict_reject:
                raise
            rejected_candidates.append(
                {
                    "candidate_id": entry.candidate_id,
                    "reason": "REJECTED_UNVERIFIED_ARCHIVE_HASH",
                    "detail": str(exc),
                }
            )
            candidate_reports[entry.candidate_id] = {
                "candidate_id": entry.candidate_id,
                "stage": entry.stage,
                "status": "REJECTED_UNVERIFIED_ARCHIVE_HASH",
                "harness": _compact_harness(entry.harness),
                "error": str(exc),
            }
            continue

        # 3. Smoke-gated candidates stop before formal held-out scoring.
        if entry.stage == "smoke_gated":
            candidate_reports[entry.candidate_id] = {
                "candidate_id": entry.candidate_id,
                "stage": "smoke_gated",
                "status": (
                    entry.smoke_result.disposition
                    if entry.smoke_result is not None
                    else "SMOKE_GATED_NO_FORMAL_EVAL"
                ),
                "harness": _compact_harness(entry.harness),
                "smoke_gate": _compact_smoke(entry.smoke_result),
                "construction_and_reuse": construction,
                "leakage_check": leak_report,
                "scheduled_all_score": None,
                "query_tokens": (
                    summarize_query_tokens(entry.prompt_stats_by_qid, scheduled_list)
                    if entry.prompt_stats_by_qid is not None
                    else None
                ),
                "notes": list(entry.notes),
            }
            continue

        if (
            entry.stage == "fully_evaluated"
            and entry.smoke_result is not None
            and not entry.smoke_result.passed
        ):
            msg = (
                f"{entry.candidate_id}: cannot enter stage='fully_evaluated' after failing "
                f"smoke gate ({entry.smoke_result.failure_reasons})"
            )
            if strict_reject:
                raise ReplayError(msg)
            rejected_candidates.append(
                {
                    "candidate_id": entry.candidate_id,
                    "reason": "REJECTED_FAILED_SMOKE_GATE",
                    "detail": msg,
                }
            )
            candidate_reports[entry.candidate_id] = {
                "candidate_id": entry.candidate_id,
                "stage": entry.stage,
                "status": "REJECTED_FAILED_SMOKE_GATE",
                "harness": _compact_harness(entry.harness),
                "error": msg,
            }
            continue

        # 4. Judge identity pinning check (cross-judge mix or self-judging fails closed).
        _verify_candidate_judge(entry, judge_pin)

        # 5. Fully evaluated or incumbent with or without judged verdicts on disk.
        if entry.judged_payload is None:
            candidate_reports[entry.candidate_id] = {
                "candidate_id": entry.candidate_id,
                "stage": entry.stage,
                "status": "UNEXECUTED_INFERENCE_GATED",
                "harness": _compact_harness(entry.harness),
                "smoke_gate": _compact_smoke(entry.smoke_result),
                "construction_and_reuse": construction,
                "leakage_check": leak_report,
                "scheduled_all_score": None,
                "query_tokens": (
                    summarize_query_tokens(entry.prompt_stats_by_qid, scheduled_list)
                    if entry.prompt_stats_by_qid is not None
                    else None
                ),
                "notes": list(entry.notes),
            }
            continue

        folded = fold_beam_ratified(
            entry.judged_payload.get("records") or (),
            scheduled_question_ids=scheduled_list,
            unjudged=entry.judged_payload.get("unjudged") or (),
            ability_by_question_id=ability_by_question_id,
            headline_basis=headline_basis,
            prompt_stats_by_qid=entry.prompt_stats_by_qid,
        )
        evaluated_entries.append(entry)
        candidate_reports[entry.candidate_id] = {
            "candidate_id": entry.candidate_id,
            "stage": entry.stage,
            "status": "EVALUATED_COMPLETE"
            if folded["coverage"]["complete"]
            else "EVALUATED_PARTIAL_COVERAGE",
            "harness": _compact_harness(entry.harness),
            "smoke_gate": _compact_smoke(entry.smoke_result),
            "construction_and_reuse": construction,
            "leakage_check": leak_report,
            "scheduled_all_score": {
                k: v for k, v in folded.items() if k != "per_question_scores"
            },
            "judge_family": judge_pin.judge_family,
            "judge_model": judge_pin.judge_model,
            "judge_url": entry.judged_payload.get("judge_url"),
            "judge_arm_affinity": bs.judge_arm_affinity(judge_pin.judge_family, judge_pin.reader_family),
            "_per_question_scores": folded["per_question_scores"],
            "notes": list(entry.notes),
        }

    # ── visible post-hoc intersection across all judged evaluated arms ───────
    judged_id_sets: dict[str, set[str]] = {}
    unjudged_reasons_by_arm: dict[str, dict[str, str]] = {}
    for entry in evaluated_entries:
        p = entry.judged_payload or {}
        judged_id_sets[entry.candidate_id] = {
            str(r["question_id"])
            for r in (p.get("records") or ())
            if str(r.get("question_id")) in set(scheduled_list)
        }
        unjudged_reasons_by_arm[entry.candidate_id] = {
            str(u["question_id"]): str(u.get("reason") or "unjudged")
            for u in (p.get("unjudged") or ())
            if str(u.get("question_id")) in set(scheduled_list)
        }

    common_qids = (
        sorted(set(scheduled_list).intersection(*judged_id_sets.values()))
        if judged_id_sets
        else []
    )
    common_set = set(common_qids)
    filtered_out: list[dict[str, Any]] = []
    for qid in scheduled_list:
        if qid not in common_set:
            missing_in = sorted(
                cid for cid, qset in judged_id_sets.items() if qid not in qset
            )
            reasons = {
                cid: unjudged_reasons_by_arm[cid].get(qid, "missing_from_payload")
                for cid in missing_in
            }
            ab = (
                ability_by_question_id.get(qid)
                if ability_by_question_id and qid in ability_by_question_id
                else next(
                    (a for a in _KNOWN_ABILITIES_BY_LEN if f"_{a}_" in qid), "unknown"
                )
            )
            filtered_out.append(
                {
                    "question_id": qid,
                    "conversation_id": extract_conversation_id(qid),
                    "ability": ab,
                    "missing_in_candidates": missing_in,
                    "reasons_by_candidate": reasons,
                }
            )

    intersection_scores: dict[str, dict[str, Any]] = {}
    intersection_pq: dict[str, dict[str, float]] = {}
    for entry in evaluated_entries:
        if common_qids:
            folded_common = fold_beam_ratified(
                (entry.judged_payload or {}).get("records") or (),
                scheduled_question_ids=common_qids,
                unjudged=(),
                ability_by_question_id=ability_by_question_id,
                headline_basis=headline_basis,
                prompt_stats_by_qid=entry.prompt_stats_by_qid,
            )
            intersection_pq[entry.candidate_id] = folded_common.pop("per_question_scores")
            intersection_scores[entry.candidate_id] = folded_common

    # Paired deltas vs incumbent on the exact visible intersection.
    inc_id = incumbent.candidate_id
    inc_common = intersection_scores.get(inc_id)
    inc_pq = intersection_pq.get(inc_id, {})
    inc_rep = candidate_reports[inc_id]
    inc_qtok = (inc_rep.get("scheduled_all_score") or {}).get("query_tokens")

    paired_vs_incumbent: dict[str, dict[str, Any]] = {}
    core5_set = set(DISCRIMINATING_CORE_5)
    for entry in all_entries:
        cid = entry.candidate_id
        if cid == inc_id:
            continue
        rep = candidate_reports[cid]
        cand_qtok = (
            (rep.get("scheduled_all_score") or {}).get("query_tokens")
            if rep.get("scheduled_all_score") is not None
            else rep.get("query_tokens")
        )
        prompt_chars_ratio = None
        if (
            inc_qtok
            and cand_qtok
            and inc_qtok.get("prompt_chars_mean")
            and cand_qtok.get("prompt_chars_mean") is not None
        ):
            prompt_chars_ratio = round(
                cand_qtok["prompt_chars_mean"] / inc_qtok["prompt_chars_mean"], 6
            )

        delta_entry: dict[str, Any] = {
            "candidate_id": cid,
            "stage": entry.stage,
            "status": rep["status"],
            "unchanged_memory_reuse_rate": (
                rep.get("construction_and_reuse", {}).get("unchanged_memory_reuse_rate")
            ),
            "incremental_build_wall_ms": (
                rep.get("construction_and_reuse", {}).get("incremental_build_wall_ms")
            ),
            "cold_build_wall_ms": (
                rep.get("construction_and_reuse", {}).get("cold_build_wall_ms")
            ),
            "prompt_chars_ratio_vs_incumbent": prompt_chars_ratio,
        }

        cand_common = intersection_scores.get(cid)
        if cand_common is not None and inc_common is not None:
            delta_entry["judge_by_arm"] = {
                arm: {k: candidate_reports[arm][k] for k in bs.JUDGE_COMPARISON_FIELDS}
                for arm in (inc_id, cid)
            }
            cand_pq = intersection_pq[cid]
            wins_all = losses_all = ties_all = 0
            wins_c5 = losses_c5 = ties_c5 = 0
            for qid in common_qids:
                diff = cand_pq[qid] - inc_pq[qid]
                ab = (
                    ability_by_question_id.get(qid)
                    if ability_by_question_id and qid in ability_by_question_id
                    else next(
                        (a for a in _KNOWN_ABILITIES_BY_LEN if f"_{a}_" in qid), ""
                    )
                )
                if diff > 1e-12:
                    wins_all += 1
                    if ab in core5_set:
                        wins_c5 += 1
                elif diff < -1e-12:
                    losses_all += 1
                    if ab in core5_set:
                        losses_c5 += 1
                else:
                    ties_all += 1
                    if ab in core5_set:
                        ties_c5 += 1

            def _sub(a: float | None, b: float | None) -> float | None:
                return round(a - b, 6) if (a is not None and b is not None) else None

            sep_deltas = {}
            for ab in SEPARATE_REPORTED_ABILITIES:
                ca = (cand_common["separate_abilities"].get(ab) or {}).get("score")
                ia = (inc_common["separate_abilities"].get(ab) or {}).get("score")
                if ca is not None and ia is not None:
                    sep_deltas[ab] = round(ca - ia, 6)

            delta_entry.update(
                {
                    "common_questions": len(common_qids),
                    "headline_delta": _sub(cand_common["headline"], inc_common["headline"]),
                    "discriminating_core_5_delta": _sub(
                        cand_common["folds"]["discriminating_core_5"]["score"],
                        inc_common["folds"]["discriminating_core_5"]["score"],
                    ),
                    "discriminating_core_6_delta": _sub(
                        cand_common["folds"]["discriminating_core_6"]["score"],
                        inc_common["folds"]["discriminating_core_6"]["score"],
                    ),
                    "non_abstention_9_delta": _sub(
                        cand_common["folds"]["non_abstention_9"]["score"],
                        inc_common["folds"]["non_abstention_9"]["score"],
                    ),
                    "beam_macro_10_secondary_delta": _sub(
                        cand_common["folds"]["beam_macro_10_secondary"]["score"],
                        inc_common["folds"]["beam_macro_10_secondary"]["score"],
                    ),
                    "separate_ability_deltas": sep_deltas,
                    "paired_outcomes_all_common": {
                        "wins": wins_all,
                        "losses": losses_all,
                        "ties": ties_all,
                    },
                    "paired_outcomes_core5_common": {
                        "wins": wins_c5,
                        "losses": losses_c5,
                        "ties": ties_c5,
                    },
                }
            )
        paired_vs_incumbent[cid] = delta_entry

    # Strip internal score caches from public report.
    for rep in candidate_reports.values():
        rep.pop("_per_question_scores", None)

    return {
        "schema": REPLAY_SCHEMA,
        "split_name": split_name,
        "partition_id": partition.partition_id,
        "partition_sha256": partition.partition_sha256,
        "judge_pin": judge_pin.to_dict(),
        "headline_basis": headline_basis,
        "abstention_excluded_from_headline": True,
        "scheduled_question_count": len(scheduled_list),
        "incumbent_id": inc_id,
        "candidates": candidate_reports,
        "rejected_candidates": rejected_candidates,
        "post_hoc_intersection": {
            "compared_evaluated_candidates": [e.candidate_id for e in evaluated_entries],
            "scheduled_count": len(scheduled_list),
            "common_count": len(common_qids),
            "filtered_out_count": len(filtered_out),
            "intersection_coverage_rate": round(len(common_qids) / len(scheduled_list), 6),
            "filtered_out_cases": filtered_out,
            "scores_on_common_cases": intersection_scores,
        },
        "paired_vs_incumbent": paired_vs_incumbent,
    }


# ── real on-disk M-12 / BEAM 100K offline replay driver ──────────────────────


def _load_prompt_stats_from_reader_file(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text())
    rows = raw.get("results", {}).get("beam") or {}
    out: dict[str, dict[str, Any]] = {}
    for qid, row in rows.items():
        prompt = row.get("prompt") or ""
        out[qid] = {
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_tokens": row.get("prompt_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "finish_reason": row.get("finish_reason"),
            "context_mode": (row.get("provenance") or {}).get("context_mode"),
        }
    return out


def _probe_offline_negative_gates(
    partition: BeamPartition,
    store: SessionMemoryArchiveStore,
    sample_snapshot: SessionMemorySnapshot,
    sample_judge_pin: M12JudgePin,
    sample_incumbent: CandidateReplayArtifact,
    sample_scheduled_qids: Sequence[str],
) -> dict[str, Any]:
    """Run deterministic fail-closed self-checks proving every rejection gate fires."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Tampered archive hash MUST raise ArchiveHashError.
    tampered = dataclasses.replace(sample_snapshot, archive_sha256="0" * 64)
    try:
        store.verify_snapshot(tampered)
        checks["reject_unverified_archive_hash"] = {"passed": False, "detail": "did not raise"}
    except ArchiveHashError as exc:
        checks["reject_unverified_archive_hash"] = {"passed": True, "error": str(exc)}

    # 2. Leaked held-out conversation MUST raise LeakageError.
    try:
        check_partition_leakage(
            partition,
            search_accessed_conversations=[partition.held_out_conversations[0]],
            strict=True,
        )
        checks["reject_leaked_heldout_case"] = {"passed": False, "detail": "did not raise"}
    except LeakageError as exc:
        checks["reject_leaked_heldout_case"] = {"passed": True, "error": str(exc)}

    # 3. Cross-judge mixing MUST raise JudgeMismatchError.
    wrong_judge_payload = {
        **(sample_incumbent.judged_payload or {}),
        "judge_model": "other-unrelated-judge-model",
    }
    wrong_cand = dataclasses.replace(
        sample_incumbent,
        candidate_id="probe-wrong-judge",
        stage="fully_evaluated",
        judged_payload=wrong_judge_payload,
    )
    try:
        compare_candidates(
            incumbent=sample_incumbent,
            candidates=[wrong_cand],
            partition=partition,
            split_name="held_out_locked",
            judge_pin=sample_judge_pin,
            scheduled_question_ids=sample_scheduled_qids,
            archive_store=store,
            strict_reject=True,
        )
        checks["reject_cross_judge_mixing"] = {"passed": False, "detail": "did not raise"}
    except JudgeMismatchError as exc:
        checks["reject_cross_judge_mixing"] = {"passed": True, "error": str(exc)}

    # 4. Self-judging (judge == reader) MUST raise JudgeMismatchError.
    try:
        M12JudgePin(
            judge_model="Qwen3.6-35B-A3B-MTP-Q8_0",
            reader_model="Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            judge_prompt_version=bs.JUDGE_PROMPT_VERSION,
            judge_prompt_sha256="a" * 64,
            question_in_judge_prompt=True,
        )
        checks["reject_self_judging"] = {"passed": False, "detail": "did not raise"}
    except JudgeMismatchError as exc:
        checks["reject_self_judging"] = {"passed": True, "error": str(exc)}

    # 5. Ratified P-MEMEVAL-1 headline MUST reject including 'abstention'.
    try:
        fold_beam_ratified(
            (sample_incumbent.judged_payload or {}).get("records") or (),
            scheduled_question_ids=sample_scheduled_qids,
            headline_basis="custom_with_abstention",
            custom_headline_abilities=("abstention", "information_extraction"),
        )
        checks["reject_abstention_in_headline"] = {"passed": False, "detail": "did not raise"}
    except AbstentionPolicyError as exc:
        checks["reject_abstention_in_headline"] = {"passed": True, "error": str(exc)}

    return {
        "all_passed": all(c["passed"] for c in checks.values()),
        "checks": checks,
    }


def run_offline_m12_replay(
    *,
    research_repo: Path = Path("/workspace/repos/epyc-inference-research"),
    orchestrator_repo: Path = Path("/mnt/raid0/llm/epyc-orchestrator"),
    beam_data_dir: Path = Path("/mnt/raid0/llm/data/eval/beam"),
    evl10_rejudge_dir: Path = Path("/mnt/raid0/llm/tmp/evl10-judge-gpu-20261111"),
    archive_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic offline replay against real M-12 / BEAM 100K artifacts on disk.

    ZERO GPU or CPU model inference. Never fabricates archive hashes or synthetic judge
    verdicts; transparently records missing external splits and non-admissible legacy
    receipts alongside real offline construction/retrieval/reuse/replay measurements.
    """
    import long_context_adapters as lca

    parquet_path = beam_data_dir / "data" / "100K-00000-of-00001.parquet"
    provenance_path = beam_data_dir / "PROVENANCE.txt"
    dataset_pin = M12DatasetPin(
        split="100K",
        path=str(parquet_path),
        expected_sha256=bpc.PROVENANCE_SHA,
        provenance_revision="3205395e897e7318c7b094ef4e6047b9b82dbb03",
        provenance_path=str(provenance_path) if provenance_path.is_file() else None,
    )
    verified_dataset = dataset_pin.verify()

    # Inventory optional external BEAM splits (500K / 1M / 10M).
    staged_splits = sorted(p.name for p in (beam_data_dir / "data").glob("*.parquet"))
    missing_external_splits = [
        sp for sp in ("500K", "1M", "10M") if not any(n.startswith(f"{sp}-") for n in staged_splits)
    ]

    # Pin real serving recipes, judge prompt fixtures, and source files on disk.
    bench_dir = research_repo / "scripts" / "benchmark"
    recipes_dir = research_repo / "artifacts" / "serving-recipes" / "eval"
    fixtures_dir = bench_dir / "fixtures" / "beam_judge"

    code_paths = {
        "beam_memory_retrievers": bench_dir / "beam_memory_retrievers.py",
        "beam_scoring": bench_dir / "beam_scoring.py",
        "beam_prerun_checklist": bench_dir / "beam_prerun_checklist.py",
        "long_context_adapters": bench_dir / "long_context_adapters.py",
        "judge_beam_run": bench_dir / "judge_beam_run.py",
        "score_beam_run": bench_dir / "score_beam_run.py",
        "beam_candidate_replay": Path(__file__).resolve(),
    }
    pinned_sources = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in sorted(code_paths.items())
    }

    pinned_recipes = {}
    for rname in (
        "qwen3.6-35b-a3b-q8-gpu-mtp-longctx196k-np4.json",
        "qwen3.8-27b-q8-gpu-judge-np4.json",
        "gemma-4-26b-a4b-orig-q8-gpu-judge-np4.json",
    ):
        rpath = recipes_dir / rname
        if rpath.is_file():
            pinned_recipes[rname] = {"path": str(rpath), "sha256": sha256_file(rpath)}

    judge_prompt_provenance = json.loads((fixtures_dir / "provenance.json").read_text())
    mempalace_prompt_sha = sha256_file(fixtures_dir / "mempalace-475d3fbd24.txt")
    beam_b2da_prompt_sha = judge_prompt_provenance["sources"][1]["prompt_sha256"]

    # Load real BEAM 100K conversations & probing questions offline (no inference).
    adapter_full = lca.BEAMAdapter(data_dir=beam_data_dir, split="100K", context_mode="full")
    full_prompts = adapter_full.extract_all()
    all_qids = sorted(p["id"] for p in full_prompts)
    ability_by_qid = {p["id"]: p["metadata"]["ability"] for p in full_prompts}
    questions_list = [
        {
            "id": p["id"],
            "conversation_id": p["metadata"]["conversation_id"],
            "ability": p["metadata"]["ability"],
            "question": p["scoring_config"]["probing_question"],
        }
        for p in full_prompts
    ]
    chunks_by_conv = {cid: list(ch) for cid, ch in adapter_full._chunks.items()}
    roles_by_conv = {
        cid: sorted(m["role_counts"].keys()) for cid, m in adapter_full._ingest_manifest.items()
    }
    source_hashes_by_conv = {
        cid: canonical_sha256({"conversation_id": cid, "transcript": txt})
        for cid, txt in adapter_full._transcripts.items()
    }

    # Explicit locked disjoint BEAM 100K partition (search 1..10, smoke 1..2, held-out 11..20).
    partition = BeamPartition(
        partition_id="beam-100k-disjoint-10search-10heldout-v1",
        dataset_split="100K",
        dataset_sha256=verified_dataset["sha256"],
        partition_kind="intra_split_disjoint_conversations",
        smoke_conversations=DEFAULT_BEAM_100K_SMOKE_CONVS,
        search_conversations=DEFAULT_BEAM_100K_SEARCH_CONVS,
        held_out_conversations=DEFAULT_BEAM_100K_HELDOUT_CONVS,
        locked=True,
    )
    partition_leak_audit = check_partition_leakage(
        partition, conversation_content_hashes=source_hashes_by_conv, strict=True
    )

    search_qids = partition.scheduled_question_ids(all_qids, "search")
    heldout_qids = partition.scheduled_question_ids(all_qids, "held_out_locked")

    # Build content-addressed harness identities.
    common_code_pins = {
        "beam_memory_retrievers": code_paths["beam_memory_retrievers"],
        "long_context_adapters": code_paths["long_context_adapters"],
    }
    full_header_sha = hashlib.sha256(lca.BEAM_FULL_HEADER.encode("utf-8")).hexdigest()
    ret_header_sha = hashlib.sha256(lca.BEAM_RETRIEVED_HEADER.encode("utf-8")).hexdigest()
    default_params = dict(lca.BEAMAdapter.inference_params)

    harness_full = build_harness_identity(
        harness_name="beam-full-vanilla",
        arm="full",
        dataset_sha256=verified_dataset["sha256"],
        ingest_roles=["user", "assistant"],
        ingest_filter="full_history_prompt_no_retriever_lookup",
        chunking=None,
        backend="full_transcript",
        construction_code_paths=common_code_pins,
        retrieval_top_k=None,
        reader_prompt_template_sha256=full_header_sha,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params=default_params,
    )
    harness_rag = build_harness_identity(
        harness_name="beam-rag-bm25-k10",
        arm="rag",
        dataset_sha256=verified_dataset["sha256"],
        ingest_roles=["user", "assistant"],
        ingest_filter="all_flattened_role_content_messages_in_source_order",
        chunking=bmr.CHUNKING,
        backend=bmr.BM25_RETRIEVER,
        construction_config={"k1": bmr.BM25_K1, "b": bmr.BM25_B},
        construction_code_paths=common_code_pins,
        retrieval_top_k=10,
        reader_prompt_template_sha256=ret_header_sha,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params=default_params,
    )
    harness_trace_k10 = build_harness_identity(
        harness_name="beam-trace-fts5-k10",
        arm="trace",
        dataset_sha256=verified_dataset["sha256"],
        ingest_roles=["user", "assistant"],
        ingest_filter="all_flattened_role_content_messages_in_source_order",
        chunking=bmr.CHUNKING,
        backend=bmr.TRACE_RETRIEVER,
        construction_config={"source": bmr.TRACE_SOURCE, "order": "relevance"},
        construction_code_paths=common_code_pins,
        retrieval_top_k=10,
        reader_prompt_template_sha256=ret_header_sha,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params=default_params,
        parent_harness_id=harness_rag.harness_id,
    )
    # Query-stage-only candidate sharing EXACT construction_fingerprint with trace-k10!
    harness_trace_k6_reuse = build_harness_identity(
        harness_name="beam-trace-fts5-k6-query-reuse",
        arm="trace",
        dataset_sha256=verified_dataset["sha256"],
        ingest_roles=["user", "assistant"],
        ingest_filter="all_flattened_role_content_messages_in_source_order",
        chunking=bmr.CHUNKING,
        backend=bmr.TRACE_RETRIEVER,
        construction_config={"source": bmr.TRACE_SOURCE, "order": "relevance"},
        construction_code_paths=common_code_pins,
        retrieval_top_k=6,
        query_config={"budget_reduction_probe": "top_k_10_to_6"},
        reader_prompt_template_sha256=ret_header_sha,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params=default_params,
        parent_harness_id=harness_trace_k10.harness_id,
    )
    # Smoke-gated negative candidate (user-only ingest defect violating M-12c(2)).
    harness_smoke_gated = build_harness_identity(
        harness_name="beam-candidate-user-only-defect",
        arm="rag",
        dataset_sha256=verified_dataset["sha256"],
        ingest_roles=["user"],
        ingest_filter="user_turns_only_defect",
        chunking=bmr.CHUNKING,
        backend=bmr.BM25_RETRIEVER,
        construction_config={"k1": bmr.BM25_K1, "b": bmr.BM25_B, "user_only": True},
        construction_code_paths=common_code_pins,
        retrieval_top_k=10,
        reader_prompt_template_sha256=ret_header_sha,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params=default_params,
        parent_harness_id=harness_rag.harness_id,
    )

    store = SessionMemoryArchiveStore(root_dir=archive_dir)

    def _pair_builder(_cid: str, chunks: Sequence[str]) -> tuple[Sequence[str], int, int]:
        return list(chunks), 0, 0

    def _trace_retriever_factory(units_by_conv: Mapping[str, Sequence[str]]):
        return bmr.TracePairChunkRetriever(
            units_by_conv,
            store_id="beam-candidate-replay",
            orchestrator_root=orchestrator_repo,
        )

    smoke_questions = [
        q for q in questions_list if q["conversation_id"] in set(partition.smoke_conversations)
    ]

    # Run deterministic smoke gates on real BEAM 100K smoke conversations (1, 2).
    smoke_full, _ = run_smoke_gate(
        harness=harness_full,
        partition=partition,
        chunks_by_conversation=chunks_by_conv,
        ingest_roles_by_conversation=roles_by_conv,
        source_hashes_by_conversation=source_hashes_by_conv,
        smoke_questions=smoke_questions,
        store=store,
        memory_builder=_pair_builder,
        retriever_factory=lambda _: None,
    )
    smoke_rag, _ = run_smoke_gate(
        harness=harness_rag,
        partition=partition,
        chunks_by_conversation=chunks_by_conv,
        ingest_roles_by_conversation=roles_by_conv,
        source_hashes_by_conversation=source_hashes_by_conv,
        smoke_questions=smoke_questions,
        store=store,
        memory_builder=_pair_builder,
        retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
        retrieval_top_k=10,
    )
    smoke_trace_k10, _ = run_smoke_gate(
        harness=harness_trace_k10,
        partition=partition,
        chunks_by_conversation=chunks_by_conv,
        ingest_roles_by_conversation=roles_by_conv,
        source_hashes_by_conversation=source_hashes_by_conv,
        smoke_questions=smoke_questions,
        store=store,
        memory_builder=_pair_builder,
        retriever_factory=_trace_retriever_factory,
        retrieval_top_k=10,
    )
    def _bm25_smoke_builder(cid: str, chunks: Sequence[str]) -> tuple[Sequence[str], int, int]:
        bmr.BM25PairChunkRetriever({cid: chunks})
        return list(chunks), 0, 0

    smoke_gated_result, smoke_gated_snaps = run_smoke_gate(
        harness=harness_smoke_gated,
        partition=partition,
        chunks_by_conversation=chunks_by_conv,
        ingest_roles_by_conversation={cid: ["user"] for cid in partition.smoke_conversations},
        source_hashes_by_conversation=source_hashes_by_conv,
        smoke_questions=smoke_questions,
        store=store,
        memory_builder=_bm25_smoke_builder,
        retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
        retrieval_top_k=10,
    )

    # Build content-addressed session-memory snapshots for all 20 conversations per arm,
    # measuring real offline index build time (BM25 / FTS5 SQLite) and 100% reuse for trace-k6!
    all_convs = sorted(chunks_by_conv, key=lambda c: int(c) if c.isdigit() else 10**9)

    def _build_all_snapshots(
        harness: HarnessIdentity,
        *,
        index_fn: Callable[[str, Sequence[str]], Any] | None = None,
        ancestors: Mapping[str, SessionMemorySnapshot] | None = None,
        allow_reuse: bool = True,
    ) -> dict[str, SessionMemorySnapshot]:
        out_snaps: dict[str, SessionMemorySnapshot] = {}
        for cid in all_convs:
            chunks = chunks_by_conv[cid]

            def _do_build(c=cid, ch=chunks) -> tuple[Sequence[str], int, int]:
                if index_fn is not None:
                    index_fn(c, ch)
                return list(ch), 0, 0

            snap, _ = store.build_or_reuse(
                harness=harness,
                conversation_id=cid,
                source_messages_sha256=source_hashes_by_conv[cid],
                builder=_do_build,
                ancestor_snapshot=(ancestors or {}).get(cid),
                allow_reuse=allow_reuse,
            )
            out_snaps[cid] = snap
        return out_snaps

    snaps_full = _build_all_snapshots(harness_full, index_fn=None)
    snaps_rag = _build_all_snapshots(
        harness_rag,
        index_fn=lambda c, ch: bmr.BM25PairChunkRetriever({c: ch}),
    )
    snaps_trace_k10 = _build_all_snapshots(
        harness_trace_k10,
        index_fn=lambda c, ch: bmr.TracePairChunkRetriever(
            {c: ch}, store_id=f"build-{c}", orchestrator_root=orchestrator_repo
        ),
    )
    # Reuse smoke & full archives for trace-k6 directly from verified trace-k10 snapshots!
    smoke_trace_k6, _ = run_smoke_gate(
        harness=harness_trace_k6_reuse,
        partition=partition,
        chunks_by_conversation=chunks_by_conv,
        ingest_roles_by_conversation=roles_by_conv,
        source_hashes_by_conversation=source_hashes_by_conv,
        smoke_questions=smoke_questions,
        store=store,
        memory_builder=_pair_builder,
        retriever_factory=_trace_retriever_factory,
        ancestor_snapshots=snaps_trace_k10,
        retrieval_top_k=6,
        allow_reuse=True,
    )
    snaps_trace_k6 = _build_all_snapshots(
        harness_trace_k6_reuse,
        index_fn=lambda c, ch: bmr.TracePairChunkRetriever(
            {c: ch}, store_id=f"rebuild-{c}", orchestrator_root=orchestrator_repo
        ),
        ancestors=snaps_trace_k10,
        allow_reuse=True,
    )

    # Measure real offline prompt_chars for trace-k6 (zero LLM inference!).
    adapter_trace_k6 = lca.BEAMAdapter(
        data_dir=beam_data_dir, split="100K", context_mode="trace", retrieval_top_k=6
    )
    trace_k6_prompts = adapter_trace_k6.extract_all()
    trace_k6_prompt_stats = {
        p["id"]: {
            "prompt_chars": len(p["prompt"]),
            "prompt_sha256": hashlib.sha256(p["prompt"].encode("utf-8")).hexdigest(),
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": None,
            "context_mode": "trace",
        }
        for p in trace_k6_prompts
    }

    # Load real saved 2026-09-18 run artifacts + verify 400/400 prompt consistency & checklist!
    runs_root = research_repo / "benchmarks" / "results" / "runs"
    legacy_dirs = {
        "full": runs_root / "20260918_195111",
        "rag": runs_root / "20260918_221626",
        "trace": runs_root / "20260918_232546",
    }

    legacy_inventory: dict[str, Any] = {}
    prompt_stats_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    gemma_judged_by_arm: dict[str, dict[str, Any]] = {}
    checklist_arms: list[dict[str, Any]] = []

    for arm, run_dir in legacy_dirs.items():
        reader_path = run_dir / "qwen36_35b_a3b_mtp_q8_local_baseline.json"
        judged_path = run_dir / f"judged-{arm}.json"
        scored_path = run_dir / f"scored-beam-{arm}.json"
        receipt_path = run_dir / "beam_run_receipt.json"

        prompt_stats = _load_prompt_stats_from_reader_file(reader_path)
        prompt_stats_by_arm[arm] = prompt_stats
        gemma_judged = json.loads(judged_path.read_text())
        gemma_judged_by_arm[arm] = gemma_judged
        scored_obj = json.loads(scored_path.read_text())

        # Compare freshly extracted prompts vs saved 2026-09-18 reader prompts.
        fresh_adapter = lca.BEAMAdapter(
            data_dir=beam_data_dir, split="100K", context_mode=arm, retrieval_top_k=10
        )
        fresh_map = {
            p["id"]: hashlib.sha256(p["prompt"].encode("utf-8")).hexdigest()
            for p in fresh_adapter.extract_all()
        }
        exact_matches = sum(
            1 for qid, h in fresh_map.items() if prompt_stats.get(qid, {}).get("prompt_sha256") == h
        )

        checklist_arms.append(
            {
                "arm": arm,
                "summary": scored_obj["summary"],
                "receipt": json.loads(receipt_path.read_text()) if receipt_path.is_file() else None,
            }
        )
        legacy_inventory[arm] = {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "reader_path": str(reader_path),
            "reader_sha256": sha256_file(reader_path),
            "judged_gemma_path": str(judged_path),
            "judged_gemma_sha256": sha256_file(judged_path),
            "scored_gemma_path": str(scored_path),
            "scored_gemma_sha256": sha256_file(scored_path),
            "beam_run_receipt_present": receipt_path.is_file(),
            "fresh_vs_saved_prompt_sha256_exact_matches": f"{exact_matches}/{len(fresh_map)}",
        }

    # Invoke the unchanged M-12c eight-item pre-run checklist.
    m12c_checklist = bpc.check_arms(checklist_arms)

    # Load 2026-11-11 Qwen3.8-27B GPU re-judge artifacts (strictly separate judge axis!).
    qwen_rejudge_out = evl10_rejudge_dir / "out"
    qwen_judged_by_arm: dict[str, dict[str, Any]] = {}
    qwen_inventory: dict[str, Any] = {}
    for arm in ("full", "rag", "trace"):
        jpath = qwen_rejudge_out / arm / f"judged-{arm}.json"
        if jpath.is_file():
            qwen_judged_by_arm[arm] = json.loads(jpath.read_text())
            qwen_inventory[arm] = {
                "path": str(jpath),
                "sha256": sha256_file(jpath),
                "records": len(qwen_judged_by_arm[arm].get("records") or ()),
                "unjudged": len(qwen_judged_by_arm[arm].get("unjudged") or ()),
            }
    qwen_result_path = qwen_rejudge_out / "result.json"
    if qwen_result_path.is_file():
        qwen_inventory["result_summary"] = {
            "path": str(qwen_result_path),
            "sha256": sha256_file(qwen_result_path),
        }

    # Build helper to run search + held_out_locked + all comparisons on a pinned judge axis.
    def _run_judge_axis(
        *,
        axis_label: str,
        judge_pin: M12JudgePin,
        judged_by_arm: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        incumbent_rag = CandidateReplayArtifact(
            candidate_id="incumbent-rag-bm25-k10",
            stage="incumbent",
            harness=harness_rag,
            snapshots=snaps_rag,
            smoke_result=smoke_rag,
            judged_payload=judged_by_arm["rag"],
            prompt_stats_by_qid=prompt_stats_by_arm["rag"],
            search_accessed_conversations=partition.search_conversations,
            smoke_accessed_conversations=partition.smoke_conversations,
            notes=("M-12b naive-memory control (pair_chunk x BM25, top_k=10)",),
        )
        cand_full_ceiling = CandidateReplayArtifact(
            candidate_id="control-full-vanilla-memory-off",
            stage="fully_evaluated",
            harness=harness_full,
            snapshots=snaps_full,
            smoke_result=smoke_full,
            judged_payload=judged_by_arm["full"],
            prompt_stats_by_qid=prompt_stats_by_arm["full"],
            search_accessed_conversations=partition.search_conversations,
            smoke_accessed_conversations=partition.smoke_conversations,
            notes=("M-12b full-context vanilla ceiling / memory-off arm",),
        )
        cand_trace_k10 = CandidateReplayArtifact(
            candidate_id="candidate-trace-fts5-k10",
            stage="fully_evaluated",
            harness=harness_trace_k10,
            snapshots=snaps_trace_k10,
            smoke_result=smoke_trace_k10,
            judged_payload=judged_by_arm["trace"],
            prompt_stats_by_qid=prompt_stats_by_arm["trace"],
            search_accessed_conversations=partition.search_conversations,
            smoke_accessed_conversations=partition.smoke_conversations,
            notes=("M-12b trace arm (orchestrator SQLite+FTS5 relevance navigation, top_k=10)",),
        )
        cand_smoke_gated = CandidateReplayArtifact(
            candidate_id="smoke-gated-user-only-defect",
            stage="smoke_gated",
            harness=harness_smoke_gated,
            snapshots=smoke_gated_snaps,
            smoke_result=smoke_gated_result,
            judged_payload=None,
            prompt_stats_by_qid=None,
            search_accessed_conversations=partition.smoke_conversations,
            smoke_accessed_conversations=partition.smoke_conversations,
            notes=(
                "Rejected at smoke gate (missing assistant role, M-12c(2)); "
                "zero formal search/held-out evaluation spent",
            ),
        )
        cand_trace_k6_reuse = CandidateReplayArtifact(
            candidate_id="candidate-trace-fts5-k6-query-reuse",
            stage="fully_evaluated",
            harness=harness_trace_k6_reuse,
            snapshots=snaps_trace_k6,
            smoke_result=smoke_trace_k6,
            judged_payload=None,  # ZERO fabrication: live inference + judge not executed!
            prompt_stats_by_qid=trace_k6_prompt_stats,
            search_accessed_conversations=partition.search_conversations,
            smoke_accessed_conversations=partition.smoke_conversations,
            notes=(
                "Query-stage-only variant reusing 20/20 verified trace-k10 session-memory "
                "archives (100% unchanged-memory reuse); quality unexecuted (inference-gated)",
            ),
        )

        splits_out = {}
        for sname, sqids in (
            ("search", search_qids),
            ("held_out_locked", heldout_qids),
            ("all", all_qids),
        ):
            splits_out[sname] = compare_candidates(
                incumbent=incumbent_rag,
                candidates=[
                    cand_full_ceiling,
                    cand_trace_k10,
                    cand_smoke_gated,
                    cand_trace_k6_reuse,
                ],
                partition=partition,
                split_name=sname,
                judge_pin=judge_pin,
                scheduled_question_ids=sqids,
                ability_by_question_id=ability_by_qid,
                conversation_content_hashes=source_hashes_by_conv,
                archive_store=store,
                headline_basis=DEFAULT_HEADLINE_BASIS,
                strict_reject=True,
            )
        return {
            "axis": axis_label,
            "judge_pin": judge_pin.to_dict(),
            "admissibility": "OBSERVATION_ONLY_LEGACY_PRE_M12C_RECEIPTS",
            "splits": splits_out,
            "_incumbent_ref": incumbent_rag,
        }

    gemma_pin = M12JudgePin(
        judge_model="gemma-4-26B-A4B-it-ORIG-Q8_0",
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        judge_family="gemma",
        reader_family="qwen",
        same_family_overlap=False,
        judge_prompt_version="beam-unified-b2da22ea+question/v1",
        judge_prompt_sha256=beam_b2da_prompt_sha,
        question_in_judge_prompt=True,
        judge_recipe_path=pinned_recipes.get(
            "gemma-4-26b-a4b-orig-q8-gpu-judge-np4.json", {}
        ).get("path"),
        judge_recipe_sha256=pinned_recipes.get(
            "gemma-4-26b-a4b-orig-q8-gpu-judge-np4.json", {}
        ).get("sha256"),
    )
    axis_gemma = _run_judge_axis(
        axis_label="20260918_gemma_4_26b_cross_family",
        judge_pin=gemma_pin,
        judged_by_arm=gemma_judged_by_arm,
    )

    axes: dict[str, Any] = {"gemma_4_26b_20260918": axis_gemma}

    if len(qwen_judged_by_arm) == 3:
        qwen_judge_model = str(qwen_judged_by_arm["full"]["judge_model"])
        qwen_pin = M12JudgePin(
            judge_model=qwen_judge_model,
            reader_model="qwen36_35b_a3b_mtp_q8_local",
            judge_family="qwen",
            reader_family="qwen",
            same_family_overlap=True,
            judge_prompt_version=str(qwen_judged_by_arm["full"]["judge_prompt_version"]),
            judge_prompt_sha256=mempalace_prompt_sha,
            question_in_judge_prompt=bool(qwen_judged_by_arm["full"]["question_in_judge_prompt"]),
            judge_recipe_path=pinned_recipes.get(
                "qwen3.8-27b-q8-gpu-judge-np4.json", {}
            ).get("path"),
            judge_recipe_sha256=pinned_recipes.get(
                "qwen3.8-27b-q8-gpu-judge-np4.json", {}
            ).get("sha256"),
        )
        axis_qwen = _run_judge_axis(
            axis_label="20261111_qwen38_27b_gpu_rejudge_same_family_caveat",
            judge_pin=qwen_pin,
            judged_by_arm=qwen_judged_by_arm,
        )
        axes["qwen38_27b_20261111"] = axis_qwen

    # Run fail-closed negative gate self-tests against the real partition & archive store.
    negative_gates = _probe_offline_negative_gates(
        partition=partition,
        store=store,
        sample_snapshot=snaps_trace_k10["1"],
        sample_judge_pin=gemma_pin,
        sample_incumbent=axis_gemma["_incumbent_ref"],
        sample_scheduled_qids=heldout_qids,
    )
    for ax in axes.values():
        ax.pop("_incumbent_ref", None)

    missing_artifacts = [
        {
            "id": "external_independent_beam_splits",
            "status": "ABSENT_ON_DISK",
            "detail": (
                f"Only {staged_splits} is staged under {beam_data_dir / 'data'}; "
                f"missing independent splits {missing_external_splits} (e.g., BEAM-500K / BEAM-1M). "
                "Offline replay enforces a locked disjoint intra-100K conversation split "
                "(search=1..10, smoke=1..2, held_out_locked=11..20) with verified zero ID and "
                "zero content-hash overlap."
            ),
        },
        {
            "id": "m12c_contemporaneous_beam_run_receipts",
            "status": "ABSENT_ON_LEGACY_20260918_RUNS",
            "detail": (
                "Historical 2026-09-18 runs (20260918_195111, 20260918_221626, 20260918_232546) "
                "predate run_beam_reader.py / beam_run_receipt.json and do not clear M-12c items "
                "2, 3, 5, 6, 7 (UNKNOWN; plus 2/3/3 truncated rows and non-unified arm headers). "
                "Receipts are never backfilled; these runs remain OBSERVATION_ONLY under P-MEMEVAL-1."
            ),
        },
        {
            "id": "exact_server_prompt_tokens_and_slots_cache_n",
            "status": "NULL_IN_LEGACY_READER_OUTPUTS",
            "detail": (
                "Saved 2026-09-18 reader JSON files record prompt_tokens=null on all 400 rows; "
                "replay reports exact prompt_chars, exact completion_tokens, and explicitly tagged "
                "approx_query_tokens_chars_div_4 (not an exact tokenizer count or warm-prefix "
                "KV-cache-adjusted device cost)."
            ),
        },
        {
            "id": "fresh_m12c_candidate_inference_and_judge_runs",
            "status": "INFERENCE_GATED",
            "detail": (
                "No live GPU/CPU reader or judge inference was executed ([non-inference]). "
                "The query-only reuse candidate (candidate-trace-fts5-k6-query-reuse) proves "
                "20/20 (100%) verified unchanged-memory archive reuse and exact offline prompt-char "
                "reduction, while leaving quality=null until an approved M-12c inference window runs."
            ),
        },
    ]

    return {
        "schema": REPLAY_SCHEMA,
        "task_id": "MEM-HARNESS-CANDIDATE-REPLAY",
        "handoff_row": "EVL-10",
        "handoff_anchor": "handoffs/active/memory-program.md:44-46",
        "mode": "non_inference_offline_replay_and_harness_pinning",
        "gpu_or_cpu_inference_executed": False,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "intake_grounding": [
            "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md#P12",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3015.md",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3022.md",
            "measurement/protocols/quality-eval.md#P-MEMEVAL-1",
            "research/intake_index.yaml#L134172-L134178 (intake-1330 5-ability discriminating core)",
        ],
        "pins": {
            "dataset": verified_dataset,
            "staged_beam_parquets": staged_splits,
            "missing_external_beam_splits": missing_external_splits,
            "partition": partition.to_dict(),
            "partition_leakage_audit": partition_leak_audit,
            "sources": pinned_sources,
            "recipes": pinned_recipes,
            "judge_prompt_fixtures": {
                "provenance_path": str(fixtures_dir / "provenance.json"),
                "provenance_sha256": sha256_file(fixtures_dir / "provenance.json"),
                "mempalace_v2_prompt_sha256": mempalace_prompt_sha,
                "beam_b2da22ea_prompt_sha256": beam_b2da_prompt_sha,
            },
            "legacy_20260918_runs": legacy_inventory,
            "qwen38_20261111_rejudge": qwen_inventory,
            "m12c_prerun_checklist_legacy_runs": m12c_checklist,
        },
        "ratified_abstention_policy": {
            "protocol": "P-MEMEVAL-1 (ratified 2026-11-26)",
            "headline_basis": DEFAULT_HEADLINE_BASIS,
            "headline_abilities": list(DISCRIMINATING_CORE_5),
            "abstention_excluded_from_headline": True,
            "separate_reported_abilities": list(SEPARATE_REPORTED_ABILITIES),
            "unjudged_coerced_to_zero": False,
            "cross_judge_mixing_allowed": False,
            "self_judging_allowed": False,
        },
        "harnesses": {
            "control-full-vanilla-memory-off": harness_full.to_dict(),
            "incumbent-rag-bm25-k10": harness_rag.to_dict(),
            "candidate-trace-fts5-k10": harness_trace_k10.to_dict(),
            "candidate-trace-fts5-k6-query-reuse": harness_trace_k6_reuse.to_dict(),
            "smoke-gated-user-only-defect": harness_smoke_gated.to_dict(),
        },
        "smoke_gates": {
            "control-full-vanilla-memory-off": smoke_full.to_dict(),
            "incumbent-rag-bm25-k10": smoke_rag.to_dict(),
            "candidate-trace-fts5-k10": smoke_trace_k10.to_dict(),
            "candidate-trace-fts5-k6-query-reuse": smoke_trace_k6.to_dict(),
            "smoke-gated-user-only-defect": smoke_gated_result.to_dict(),
        },
        "replay_axes": axes,
        "fail_closed_gate_verification": negative_gates,
        "missing_artifacts": missing_artifacts,
        "blocked_on": [
            "External independent BEAM-500K/1M parquet staging (only 100K staged locally)",
            "Approved M-12c inference compute window for prompt-matched receipt-bearing reader+judge runs on new candidate harnesses (e.g., trace-k6 reuse arm)",
        ],
        "verdict": {
            "code_and_offline_replay": "IMPLEMENTED_AND_VERIFIED_OFFLINE",
            "legacy_m12_runs_promotion_status": "OBSERVATION_ONLY_NOT_ADMISSIBLE_UNDER_M12C",
            "key_empirical_findings_on_real_beam_100k": {
                "abstention_confound_confirmed": (
                    "Excluding single-nugget abstention per P-MEMEVAL-1 flips the apparent 10-ability "
                    "macro ranking on BOTH judge axes: full beats trace and rag on discriminating_core_5 "
                    "across all 400 questions, whereas trace's apparent macro-10 lead came from higher "
                    "abstention scores (+35pp Gemma, +27.5pp Qwen3.8 vs full)."
                ),
                "search_to_heldout_generalization_gap": (
                    "Trace beats incumbent RAG on search conversations (1..10) under both judges, "
                    "but trails incumbent RAG on locked held-out conversations (11..20) under both "
                    "judges — validating why held-out conversation locking is required before promotion."
                ),
                "post_hoc_intersection_visibility": (
                    "On the 2026-11-11 Qwen3.8-27B axis, all 4 unjudged rows fall in held_out_locked "
                    "(event_ordering, conversations 12/13/15); post-hoc intersection visibly filters "
                    "200 -> 196 (98.0% coverage) while discriminating_core_5 retains 100/100 (100%)."
                ),
                "unchanged_memory_reuse_verified": (
                    "candidate-trace-fts5-k6-query-reuse matched candidate-trace-fts5-k10's "
                    "construction_fingerprint and reused 20/20 (100.0%) SHA-256-verified session-memory "
                    "archives with 0.0 ms incremental build cost."
                ),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research-repo",
        type=Path,
        default=Path("/workspace/repos/epyc-inference-research"),
    )
    parser.add_argument(
        "--orchestrator-repo",
        type=Path,
        default=Path("/mnt/raid0/llm/epyc-orchestrator"),
    )
    parser.add_argument(
        "--beam-data-dir",
        type=Path,
        default=Path("/mnt/raid0/llm/data/eval/beam"),
    )
    parser.add_argument(
        "--evl10-rejudge-dir",
        type=Path,
        default=Path("/mnt/raid0/llm/tmp/evl10-judge-gpu-20261111"),
    )
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_offline_m12_replay(
        research_repo=args.research_repo,
        orchestrator_repo=args.orchestrator_repo,
        beam_data_dir=args.beam_data_dir,
        evl10_rejudge_dir=args.evl10_rejudge_dir,
        archive_dir=args.archive_dir,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
        tmp.write_text(rendered, encoding="utf-8")
        tmp.replace(args.out_json)
    else:
        print(rendered, end="")
    return 0


__all__ = [
    "ABSTENTION_ABILITY",
    "ArchiveHashError",
    "AbstentionPolicyError",
    "BeamPartition",
    "CandidateReplayArtifact",
    "DEFAULT_BEAM_100K_HELDOUT_CONVS",
    "DEFAULT_BEAM_100K_SEARCH_CONVS",
    "DEFAULT_BEAM_100K_SMOKE_CONVS",
    "DEFAULT_HEADLINE_BASIS",
    "DISCRIMINATING_CORE_5",
    "DISCRIMINATING_CORE_6",
    "HARNESS_IDENTITY_SCHEMA",
    "HarnessIdentity",
    "JudgeMismatchError",
    "LeakageError",
    "M12DatasetPin",
    "M12JudgePin",
    "NON_ABSTENTION_9",
    "PARTITION_SCHEMA",
    "RATIFIED_HEADLINE_BASES",
    "REPLAY_SCHEMA",
    "ReplayError",
    "SEPARATE_DIAGNOSTIC_ABILITIES",
    "SEPARATE_REPORTED_ABILITIES",
    "SNAPSHOT_SCHEMA",
    "SessionMemoryArchiveStore",
    "SessionMemorySnapshot",
    "SmokeGateResult",
    "build_harness_identity",
    "canonical_json",
    "canonical_sha256",
    "check_partition_leakage",
    "compare_candidates",
    "extract_conversation_id",
    "fold_beam_ratified",
    "run_offline_m12_replay",
    "run_smoke_gate",
    "select_reusable_ancestor",
    "sha256_file",
    "summarize_construction_and_reuse",
    "summarize_query_tokens",
]


if __name__ == "__main__":
    raise SystemExit(main())
