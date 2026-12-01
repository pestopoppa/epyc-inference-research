"""Serial finite batches of the existing loop, not another measurement owner."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import belief_context, campaign_cli, champion, legacy_targets, provider_breaker, status, worker_lifecycle
# re-exported: moved verbatim to serial_run_resume_option.py
from .serial_run_resume_option import (  # noqa: F401
    FLOOR_REGISTRY_SWITCHES, SerialRefused, _BOOLEAN_FLAGS, _without, with_resume,
)

CONTINUATION_SCHEMA = "epyc.autokernel.loop_continuation.v1"
CONTINUATION_SCHEMA_V2 = "epyc.autokernel.loop_continuation.v2"
HELD_REFERENCE_SCHEMA = "epyc.autokernel.direct_held_reference.v1"
CPU_PROFILE_REFERENCE_SCHEMA = "epyc.autokernel.loop_cpu_profile_reference.v1"
SERIAL_SCHEMA = "epyc.autokernel.serial_run.v1"
CURRENT_SERIAL_RUN_SCHEMA = "epyc.autokernel.current_serial_run.v1"
CURRENT_SERIAL_RUN_POINTER = Path("/mnt/raid0/llm/autokernel/loop-memory/current-serial-run.json")
CURRENT_SERIAL_RUN_TRUSTED_ROOT = Path("/mnt/raid0/llm/tmp")
FULL_RESULT_RECOVERY_LIMIT = 512 * 1024 * 1024
SERIAL_CHILD_LOG_SCHEMA = "epyc.autokernel.serial_child_output.v1"
MAX_SERIAL_CHILD_LOG_BYTES_PER_STREAM = 1024 * 1024
_DOCUMENT_FLAGS = ("--resolved-campaign", "--cpu-serving-launch", "--gpu-serving-launch",
                   "--frozen-prompts", "--heldout-frozen-prompts", "--serving-recipe", "--runtime-recipe-reference",
                   "--runtime-recovery-reference")
#: AKX-AUTO-6 (operator 2026-10-21, f8): a champion-advance re-anchor. `--new-anchor-epoch COMMIT`
#: is bound to ONE anchor commit and is meaningful only for the FIRST child of a lineage (it archives
#: the old bundle and starts the new epoch); `_batch_argv` therefore drops it from every continuation
#: child, whose anchor has legitimately moved on. The floor-registry flags (run.py `--floor-registry`)
#: select WHERE a floor may be reused from, never an identity. Neither belongs in the input binding:
#: adding or removing them must carry the lineage, exactly like the other opt-in policy flags. All
#: absent by default => every binding and every child argv is byte-identical to before.
ANCHOR_EPOCH_FLAGS = frozenset({"--new-anchor-epoch"})
FLOOR_REGISTRY_FLAGS = frozenset({"--floor-registry", "--floor-registry-role", "--floor-numerics-epoch",
                                  "--floor-require-grade", "--floor-co-tenancy"})
_CHANGING_FLAGS = frozenset({*ANCHOR_EPOCH_FLAGS, *FLOOR_REGISTRY_FLAGS, *FLOOR_REGISTRY_SWITCHES, "--out", "--iterations", "--resume-run", "--anchor-build",
                            "--cor-build", "--cpu-calibrate-serving", "--gpu-calibrate-serving",
                            "--scheduler-selection", "--dry-run", "--cpu-screen-scope",
                            "--cpu-confirm-from", "--source-anchor-continuation",
                            "--source-anchor-sha256", "--runtime-recipe-reference",
                            "--runtime-recovery-reference", "--validate-source-continuation",
                            "--validate-source-loo", "--exact-lane-config"})
_CONTINUATION_FIELDS = {"schema", "terminal", "input_argv", "input_argv_sha256", "binding",
                        "worktree", "branch", "model", "selected_target", "current_anchor", "cor_anchor",
                        "iterations_requested", "iterations_completed", "outcome_counts", "result_file"}
_CONTINUATION_FIELDS_V2 = _CONTINUATION_FIELDS | {"held_claim_evidence"}


class _BoundedChildOutput:
    """Continuously drain both child pipes while retaining only their exact tails."""

    def __init__(self, process: subprocess.Popen, directory: Path, *,
                 maximum: int = MAX_SERIAL_CHILD_LOG_BYTES_PER_STREAM):
        if maximum < 1 or process.stdout is None or process.stderr is None:
            raise SerialRefused("serial child output capture is malformed")
        self.process = process
        self.directory = directory
        self.maximum = maximum
        self._stop = threading.Event()
        self._errors: list[BaseException] = []
        self._streams = {
            "stdout": {"stream": process.stdout, "tail": bytearray(), "bytes": 0,
                       "digest": hashlib.sha256()},
            "stderr": {"stream": process.stderr, "tail": bytearray(), "bytes": 0,
                       "digest": hashlib.sha256()},
        }
        self._finished = False
        self._thread = threading.Thread(
            target=self._drain, name=f"serial-child-output-{process.pid}", daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        selector = selectors.DefaultSelector()
        try:
            for name, row in self._streams.items():
                stream = row["stream"]
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, name)
            while selector.get_map():
                events = selector.select(timeout=0.1)
                if self._stop.is_set() and not events:
                    break
                for key, _mask in events:
                    stream, name = key.fileobj, key.data
                    try:
                        chunk = os.read(stream.fileno(), 64 * 1024)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(stream)
                        stream.close()
                        continue
                    row = self._streams[name]
                    row["bytes"] += len(chunk)
                    row["digest"].update(chunk)
                    tail = row["tail"]
                    tail.extend(chunk)
                    if len(tail) > self.maximum:
                        del tail[:-self.maximum]
        except BaseException as exc:
            self._errors.append(exc)
        finally:
            for key in list(selector.get_map().values()):
                try:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                except OSError:
                    pass
            selector.close()

    @property
    def finished(self) -> bool:
        return self._finished

    def finish(self) -> dict:
        if self._finished:
            raise SerialRefused("serial child output was finalized twice")
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise SerialRefused("serial child output drain did not terminate")
        if self._errors:
            raise SerialRefused(
                f"serial child output drain failed: {type(self._errors[0]).__name__}: "
                f"{self._errors[0]}")
        streams = {}
        for name, row in self._streams.items():
            retained = bytes(row["tail"])
            with (self.directory / f"{name}.log").open("xb") as handle:
                handle.write(retained)
            streams[name] = {
                "bytes": row["bytes"], "sha256": row["digest"].hexdigest(),
                "retained_bytes": len(retained),
                "truncated": row["bytes"] > len(retained),
            }
        receipt = {"schema": SERIAL_CHILD_LOG_SCHEMA,
                   "maximum_retained_bytes_per_stream": self.maximum,
                   "streams": streams}
        status.write_json(self.directory, "child-output.json", receipt,
                          prefix=".child-output-")
        self._finished = True
        return receipt


def _source_loo_result(value, *, target=None, source_commit=None):
    if not isinstance(value, dict) or not {"loo", "rebaseline"} <= set(value) \
            or not set(value) <= {"loo", "rebaseline", "loo_scope"} \
            or not isinstance(value["loo"], list):
        raise SerialRefused("source LOO result is malformed")
    scope = value.get("loo_scope")
    if scope is not None and (
            not isinstance(scope, dict)
            or set(scope) != {"surface_id", "skipped_inert"}
            or not isinstance(scope["surface_id"], str) or not scope["surface_id"]
            or not isinstance(scope["skipped_inert"], list)
            or any(not isinstance(item, str) or not item for item in scope["skipped_inert"])):
        raise SerialRefused("source LOO scope is malformed")
    if not value["loo"] and (scope is None or not scope["skipped_inert"]):
        raise SerialRefused("source LOO result is malformed")
    references = [*value["loo"], value["rebaseline"]]
    if references[-1] is None:
        raise SerialRefused("source LOO result lacks the required rebaseline")
    for index, reference in enumerate(references):
        if (not isinstance(reference, dict)
                or set(reference) != {"path", "sha256", "disposition"}
                or not isinstance(reference["path"], str)
                or not Path(reference["path"]).is_absolute()
                or not isinstance(reference["sha256"], str)
                or len(reference["sha256"]) != 64
                or any(char not in "0123456789abcdef"
                       for char in reference["sha256"])
                or reference["disposition"] not in {
                    "supports_keep", "supports_removal", "neutral", "inconclusive",
                    "passed", "failed", "pending"}):
            raise SerialRefused("source LOO reference is malformed")
        body, sha = _json(Path(reference["path"]), limit=16 * 1024 * 1024)
        expected_operation = "rebaseline" if index == len(references) - 1 else "loo"
        if (not isinstance(body, dict) or sha != reference["sha256"]
                or body.get("operation") != expected_operation
                or body.get("disposition") != reference["disposition"]
                or body.get("deletion_authorized") is not False
                or (target is not None and body.get("target") != target)
                or (source_commit is not None
                    and body.get("assembled_commit") != source_commit)):
            raise SerialRefused("source LOO retained row changed")
    return json.loads(json.dumps(value))


def _source_loo_disposition(value):
    checked = _source_loo_result(value)
    dispositions = [reference["disposition"] for reference in checked["loo"]]
    dispositions.append(checked["rebaseline"]["disposition"])
    return ("pending" if any(item in {"inconclusive", "pending"}
                             for item in dispositions) else
            "failed" if "failed" in dispositions else "passed")


def _source_loo_entry(value):
    if (not isinstance(value, dict)
            or set(value) != {"result", "disposition", "attempts",
                              "retry_after_search_count"}
            or type(value["attempts"]) is not int or value["attempts"] < 1
            or type(value["retry_after_search_count"]) is not int
            or value["retry_after_search_count"] < 0):
        raise SerialRefused("source LOO attempt state is malformed")
    result = _source_loo_result(value["result"])
    if value["disposition"] != _source_loo_disposition(result):
        raise SerialRefused("source LOO attempt disposition changed")
    return value


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _read(path: Path, *, limit: int = 2 * 1024 * 1024) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
            raise SerialRefused(f"not a bounded regular file: {path}")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > limit or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise SerialRefused(f"file changed while read: {path}")
    return raw


def _json(path: Path, *, limit: int = 2 * 1024 * 1024):
    raw = _read(path, limit=limit)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def option(argv, name, default=None):
    values = []
    for index, arg in enumerate(argv):
        if arg == name:
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                raise SerialRefused(f"{name} has no value")
            values.append(argv[index + 1])
        elif arg.startswith(name + "="):
            values.append(arg[len(name) + 1:])
    # Match the existing argparse last-value behavior, including old launchers
    # which append a finite iteration override to common arguments.
    return values[-1] if values else default


def input_binding(argv) -> dict:
    """Original argument/workload bytes; never hash a model or derive a grant."""
    documents = {}
    for flag in _DOCUMENT_FLAGS:
        value = option(argv, flag)
        if value is not None:
            documents[flag] = hashlib.sha256(_read(Path(value))).hexdigest()
    return {"argv": _without(argv, _CHANGING_FLAGS), "documents": documents}


#: Options of the prospective RUNTIME protocol only. Enabling or re-declaring it does
#: not change a source/anchor continuation's stable inputs, and the runtime owner
#: binds its own frame: the statistics digest keys the runtime epoch and scope,
#: `declare_statistics` refuses a changed declaration for one frame, and a declared
#: arm is settled per runtime surface from the owner's own attempt records. The
#: execution documents (launch, requests, campaign) remain bound.
RUNTIME_PROTOCOL_FLAGS = frozenset({"--runtime-statistics", "--runtime-calibration-max-launches",
                                    "--runtime-arms", "--runtime-arm-evidence",
                                    "--runtime-control-escalation",
                                    "--runtime-nominal-khz"})
RUNTIME_PROTOCOL_SWITCHES = frozenset({"--calibrate-runtime"})


#: Pool width and per-lane actor models (operator 2026-09-29, "2nd lane on external
#: model"): how many concurrent lanes author candidates and which model a lane's
#: planner/author calls. Neither is an identity of what a continuation carries -- its
#: source/anchor lineage, COR, runtime recipe and floor are measured on the same
#: serialized tail whatever the lane count, and actor config is provenance, never the
#: measurement epoch (OP-60). Binding them orphaned the whole source lineage whenever
#: the pool changed: DS41 run 10h (`--workers 1`, 2026-09-26) had to relaunch unseeded.
#: The planner context arms (2026-09-29: fit a planner session under a ~90k context cap
#: so two 27B lanes share the pool) change the same kind of thing -- the actor seat's
#: opencode context cap, the planner's reasoning history, where the context bundle lives
#: and how many authors race -- and are excluded for the same reason: an arm switch at a
#: batch boundary must carry the source lineage, not orphan it.
#: DS41-C80 (operator 2026-09-30, planner -> gpt-6.1-sol, critic -> claude-opus-5-5): the
#: run-wide planner/critic models and efforts are the same kind of actor provenance --
#: `--lane-actor-models` already let lane 1's model change at a boundary while lane 0's
#: stayed bound, and a lineup change refused resume with "different stable resume inputs".
POOL_ACTOR_FLAGS = frozenset({"--workers", "--lane-actor-models",
                              "--actor-context-limit", "--actor-planner-reasoning-history",
                              "--actor-context-mode", "--actor-authors", "--actor-author-sandbox",
                              "--planner-model", "--planner-effort",
                              "--critic-model", "--critic-effort"})


#: Post-keep measurement scheduling (2026-10-03, DS41 duty cycle): how often the
#: accumulator re-measures champion-of-record vs tip, and how long an identical-digest
#: anchor guard may skip its A/A health sample. They schedule measurements of the same
#: lineage on the same tail; they change neither the source/anchor lineage, the COR,
#: the runtime recipe nor the floor, so changing them at a batch boundary must carry
#: the lineage rather than orphan it.
MEASUREMENT_SCHEDULE_FLAGS = frozenset({"--accumulate-bench-every-keeps",
                                        "--anchor-guard-aa-window-s"})


#: Lane -> target binding (lane_targets.py, operator 2026-10-03: one lane explores DS41,
#: the other Q38FN, on one champion lineage). It binds which instance runs which target
#: and adds a cross-target non-regression veto to keeps; it changes neither a target's
#: launch, requests, campaign, source/anchor lineage, COR nor floor, so turning it on at
#: a batch boundary (the DS41 instance going from two lanes to one) must carry the
#: lineage rather than orphan it.
LANE_BINDING_FLAGS = frozenset({"--lane-targets", "--lane"})


#: The opt-in long-context surface (longctx.py, audit C1/C4, operator 2026-10-04): a keep
#: gate, an attention-route metric and planner inputs at depth, on its own floor and slot
#: cache under `<store>/longctx`. Like the lane binding it is keep POLICY, so turning it
#: on at a batch boundary carries the lineage rather than orphaning it.
LONGCTX_SURFACE_FLAGS = frozenset({"--longctx-surface"})


#: The all-dimension keep gate (G5, `surface_validation.keep_dimensions`) and the GPU
#: window's claim posture (27B GPU slot 6b, 2026-10-04): keep POLICY and host hygiene,
#: never a target/workload identity, so like the long-context surface they are shared
#: argv that a batch boundary may turn on without orphaning the lineage.
#: CPU capture v2 additionally requires a new compatible parent/worker epoch;
#: allowlisting it does not make activation safe in an already imported v1 parent.
KEEP_POLICY_FLAGS = frozenset({"--keep-dimensions", "--keep-capacity-limit-gib",
                               "--gpu-cpu-region-claim", "--cpu-held-intervals-v2"})


#: The belief section's ranking boost (owned-targets `focus_symbols`, belief redesign §7.5):
#: it reorders what the planner reads, never what is measured, so adding or changing it at a
#: batch boundary carries the lineage.
BELIEF_RANKING_FLAGS = frozenset({"--belief-focus-symbol"})


def resume_binding(argv) -> dict:
    """Prior-child binding before adding a newly selected runtime recipe.

    The runtime protocol's own options are excluded too, so a continuation can turn
    the strict runtime path on (or re-declare its arms) at a batch boundary without
    orphaning the source/anchor lineage it continues; so are the pool width and the
    per-lane actor models (`POOL_ACTOR_FLAGS`), the post-keep measurement schedule
    (`MEASUREMENT_SCHEDULE_FLAGS`), the lane -> target binding (`LANE_BINDING_FLAGS`) and
    the long-context surface (`LONGCTX_SURFACE_FLAGS`), the keep-dimension / GPU
    claim policy (`KEEP_POLICY_FLAGS`) and the belief ranking boost
    (`BELIEF_RANKING_FLAGS`)."""
    stripped = _without(argv, {"--runtime-recipe-reference", "--runtime-recovery-reference",
                               *RUNTIME_PROTOCOL_FLAGS, *POOL_ACTOR_FLAGS,
                               *MEASUREMENT_SCHEDULE_FLAGS, *LANE_BINDING_FLAGS,
                               *LONGCTX_SURFACE_FLAGS, *KEEP_POLICY_FLAGS,
                               *BELIEF_RANKING_FLAGS})
    stripped = [item for item in stripped if item not in RUNTIME_PROTOCOL_SWITCHES]
    return input_binding(stripped)


def load_resume(path: Path, current_argv):
    """Reopen a self-bound prior, then compare only stable target inputs."""
    row, sha = load_completed(path)
    if resume_binding(row["input_argv"]) != resume_binding(current_argv):
        raise SerialRefused("result is for different stable resume inputs")
    return row, sha


def _initial_continuation(path: Path, targets):
    """Validate one old completed child as input to a distinct serial epoch.

    This carries source/anchor context forward, never the old scheduler's
    unsettled selection or an inferred held-claim receipt.
    """
    if not path.is_absolute():
        raise SerialRefused("initial continuation path must be absolute")
    path = path.resolve(strict=True)
    prior, _sha = load_completed(path)
    if prior["terminal"] != "complete":
        raise SerialRefused("initial continuation must be complete, not stopped")
    matches = [(index, target) for index, target in enumerate(targets)
               if _selected_identity(target) == prior["selected_target"]]
    if len(matches) != 1:
        raise SerialRefused("initial continuation must identify exactly one enrolled target")
    index, target = matches[0]
    prior, sha = load_resume(path, target)
    return {"target_index": index, "path": str(path), "sha256": sha}


def _held_reference(value):
    if not isinstance(value, dict) or set(value) != {"schema", "selection_digest", "evidence"} \
            or value.get("schema") != HELD_REFERENCE_SCHEMA:
        raise SerialRefused("held-claim reference shape is invalid")
    selection = value["selection_digest"]
    evidence = value["evidence"]
    if not isinstance(selection, str) or len(selection) != 64 \
            or any(char not in "0123456789abcdef" for char in selection):
        raise SerialRefused("held-claim selection digest is invalid")
    if not isinstance(evidence, dict) or set(evidence) != {"locator", "sha256", "verified"} \
            or not isinstance(evidence["locator"], str) or not evidence["locator"] \
            or not isinstance(evidence["sha256"], str) or len(evidence["sha256"]) != 64 \
            or any(char not in "0123456789abcdef" for char in evidence["sha256"]) \
            or evidence["verified"] is not True:
        raise SerialRefused("held-claim evidence locator is invalid")
    return {"schema": HELD_REFERENCE_SCHEMA, "selection_digest": selection,
            "evidence": dict(evidence)}


def _runtime_recipe_reference(value):
    if not isinstance(value, dict) or set(value) != {"locator", "sha256", "verified"} \
            or not isinstance(value["locator"], str) or not value["locator"] \
            or not isinstance(value["sha256"], str) or len(value["sha256"]) != 64 \
            or any(char not in "0123456789abcdef" for char in value["sha256"]) \
            or value["verified"] is not True:
        raise SerialRefused("runtime recipe reference is malformed")
    return {"locator": value["locator"], "sha256": value["sha256"], "verified": True}


def cpu_profile_reference(observation, *, store, anchor_commit, scope):
    """Bind an observed profile to its original source/launch for the next batch."""
    if not isinstance(observation, dict) or observation.get("status") != "observed":
        return None
    # A keep may advance the anchor after this profile was collected. Never
    # misattribute the old binary's observation to the newly kept commit.
    if observation.get("anchor_commit") != anchor_commit:
        return None
    # Synthetic callers may supply a planning-only observation without an original
    # artifact. It remains visible to that batch, but cannot be reused as evidence.
    if not all(observation.get(key) for key in ("record", "record_sha256",
            "execution_digest", "prompt_manifest_digest")):
        return None
    path = Path(observation["record"])
    expected = (Path(store) / "cpu-profiles").resolve()
    if not path.is_absolute() or path.parent.resolve() != expected:
        raise SerialRefused("CPU profile record is outside its original store")
    value = {"schema": CPU_PROFILE_REFERENCE_SCHEMA,
        "record": {"locator": path.name, "sha256": observation["record_sha256"],
                   "verified": True},
        "anchor_commit": anchor_commit,
        "execution_digest": observation["execution_digest"],
        "prompt_manifest_digest": observation["prompt_manifest_digest"],
        "scope": scope}
    return _cpu_profile_reference(value, store=store, anchor_commit=anchor_commit,
                                  scope=scope)


def _cpu_profile_reference(value, *, store, anchor_commit, scope):
    """Check a bounded original record, without turning it into a performance claim."""
    if not isinstance(value, dict) or set(value) != {"schema", "record", "anchor_commit",
            "execution_digest", "prompt_manifest_digest", "scope"} \
            or value["schema"] != CPU_PROFILE_REFERENCE_SCHEMA \
            or value["anchor_commit"] != anchor_commit \
            or value["scope"] != scope or scope not in {"full", "half", "quarter",
                                                   "full_confirmation"}:
        raise SerialRefused("CPU profile continuation identity differs")
    for key in ("anchor_commit", "execution_digest", "prompt_manifest_digest"):
        digest = value[key]
        expected_length = 40 if key == "anchor_commit" else 64
        if not isinstance(digest, str) or len(digest) != expected_length \
                or any(char not in "0123456789abcdef" for char in digest):
            raise SerialRefused("CPU profile continuation digest is malformed")
    record = value["record"]
    if not isinstance(record, dict) or set(record) != {"locator", "sha256", "verified"} \
            or record["verified"] is not True \
            or not isinstance(record["locator"], str) \
            or Path(record["locator"]).name != record["locator"] \
            or not record["locator"].endswith(".json") \
            or not isinstance(record["sha256"], str) or len(record["sha256"]) != 64 \
            or any(char not in "0123456789abcdef" for char in record["sha256"]):
        raise SerialRefused("CPU profile record reference is malformed")
    path = Path(store) / "cpu-profiles" / record["locator"]
    body, sha = _json(path, limit=2 * 1024 * 1024)
    if sha != record["sha256"] or not isinstance(body, dict) \
            or body.get("schema") != "epyc.autokernel.loop_cpu_profile.v1" \
            or not isinstance(body.get("capture"), dict):
        raise SerialRefused("CPU profile original record changed")
    return {**value, "record": dict(record)}


def last_outcome_reference(outcomes, *, store):
    """Point to the last completed outcome's EXISTING artifacts, not the batch."""
    if not outcomes or outcomes[-1].comparison is None:
        return None
    outcome = outcomes[-1]
    comparison = outcome.comparison.to_dict()
    native = comparison.get("belief_capture")
    path = comparison.get("belief_export_receipt")
    if path is None and isinstance(native, dict):
        path = Path(store) / "serving-beliefs" / f"{native['capture_id']}.json"
    receipt = None
    if path is not None:
        try:
            path = Path(path).absolute()
            if path.parent.resolve() != (Path(store) / "serving-beliefs").resolve():
                raise SerialRefused("last outcome receipt is outside its original store")
            receipt = {"path": str(path), "sha256": hashlib.sha256(_read(path, limit=16384)).hexdigest()}
        except (OSError, ValueError) as exc:
            print(f"warning: last outcome serving reference unavailable: {exc}", file=sys.stderr)
    runtime = comparison.get("runtime_admission")
    try:
        runtime = None if runtime is None else _runtime_recipe_reference(runtime)
    except (TypeError, ValueError) as exc:
        print(f"warning: last outcome runtime reference unavailable: {exc}", file=sys.stderr)
        runtime = None
    if receipt is None and runtime is None:
        return None
    return {"iteration_index": len(outcomes) - 1, "status": outcome.status,
            "mechanism_id": (None if outcome.hypothesis is None else outcome.hypothesis.mechanism_id),
            "serving_receipt": receipt,
            "runtime_result": runtime}


def read_last_outcome_reference(row):
    """Original-reader diagnostic. Never admits work, regrades, or needs a claim.

    A missing/corrupt optional source does not invalidate the owning continuation.
    Runtime verification below is stored-byte/namespace identity, not re-admission.
    """
    result = {"status": "absent", "serving": None, "runtime": None, "errors": [],
              "scope": "last completed outcome only; not full batch evidence",
              "scientific_eligibility": False}
    value = row.get("last_outcome_reference")
    if value is None:
        return result
    result["status"] = "unavailable"
    try:
        if (not isinstance(value, dict) or set(value) != {"iteration_index", "status", "mechanism_id",
                "serving_receipt", "runtime_result"}
                or len(json.dumps(value).encode()) > 12 * 1024
                or type(value["iteration_index"]) is not int
                or value["iteration_index"] != row["iterations_completed"] - 1
                or value["iteration_index"] < 0
                or not isinstance(value["status"], str) or len(value["status"]) > 512
                or row["outcome_counts"].get(value["status"], 0) < 1
                or (value["mechanism_id"] is not None and (
                    not isinstance(value["mechanism_id"], str) or len(value["mechanism_id"]) > 512))
                or value["serving_receipt"] is None and value["runtime_result"] is None):
            raise SerialRefused("last outcome reference shape or completed index differs")
        argv = row["input_argv"]
        store = Path(option(argv, "--store")).resolve()
        prompts = None
        if option(argv, "--frozen-prompts") is not None:
            from .planned_serving import FrozenPromptManifest
            prompts = FrozenPromptManifest.from_dict(_json(Path(option(argv, "--frozen-prompts")))[0])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result["errors"].append(str(exc)[:512])
        return result
    if value["serving_receipt"] is not None:
        try:
            import importlib
            reference = value["serving_receipt"]
            if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
                    or not isinstance(reference["path"], str) or len(reference["path"]) > 4096):
                raise SerialRefused("last outcome serving reference shape differs")
            path = Path(reference["path"])
            if (not path.is_absolute() or path.parent.resolve() != store / "serving-beliefs"
                    or path.suffix != ".json" or len(path.stem) != 64
                    or any(char not in "0123456789abcdef" for char in path.stem)):
                raise SerialRefused("last outcome serving reference is not its original local capture")
            raw = _read(path, limit=16384)
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise SerialRefused("last outcome serving receipt bytes differ")
            root = belief_context.resolve_root_repo(option(argv, "--belief-root-repo"))
            expected = (root / "scripts/vidya/adapters/autokernel_legacy_serving.py").resolve()
            python_path = str(root / "scripts/vidya")
            if python_path not in sys.path:
                sys.path.insert(0, python_path)
            reader = importlib.import_module("adapters.autokernel_legacy_serving")
            if Path(reader.__file__).resolve() != expected:
                raise SerialRefused("last outcome reader differs from the selected ROOT")
            receipt = json.loads(raw)
            if receipt.get("capture_id") != path.stem:
                raise SerialRefused("last outcome serving path/capture ID differs")
            source = reader._source(receipt, f"autokernel:{path}")
            reader._rows(source, receipt)  # Original capture/reducer, no new parser or grade.
            if source.get("mechanism_id") != value["mechanism_id"]:
                raise SerialRefused("last outcome serving mechanism differs")
            comparison = source["comparison"]
            inputs = comparison["belief_capture"]["inputs"]
            if Path(inputs["recipe"]["model"]).resolve() != Path(row["model"]).resolve():
                raise SerialRefused("last outcome serving model differs")
            if prompts is not None:
                from . import serving
                template = serving.Recipe.from_dict(inputs["recipe"])
                requests = prompts.requests(tuple(prompt.prompt_id for prompt in prompts.prompts), template)
                if serving.request_digest(template, requests) != comparison.get("request_digest"):
                    raise SerialRefused("last outcome serving original requests differ")
            result["serving"] = {"capture_id": receipt["capture_id"],
                "source_sha256": receipt["native_reference"]["sha256"],
                "epoch": source["epoch"], "recipe_hash": comparison["recipe_hash"],
                "request_digest": comparison.get("request_digest"),
                "verification": "original_observation_capture; not scientific qualification"}
        except Exception as exc:
            result["errors"].append(f"serving: {type(exc).__name__}: {exc}"[:512])
    if value["runtime_result"] is not None:
        try:
            from . import runtime_admission
            from .measurement_capture import ArtifactStore
            reference = _runtime_recipe_reference(value["runtime_result"])
            root = store / "runtime-preparation"
            if not root.is_dir():
                raise SerialRefused("original runtime artifact store is missing")
            artifacts = ArtifactStore(root)
            try:
                native = runtime_admission._read(artifacts, "direct-runtime-admission", reference)
            finally:
                artifacts.close()
            if (native["schema"] != runtime_admission.SCHEMA
                    or native["pair"]["dimension"]["dimension_id"] != value["mechanism_id"]
                    or any(Path(arm["model"]["path"]).resolve() != Path(row["model"]).resolve()
                           for arm in (native["pair"]["anchor"], native["pair"]["candidate"]))):
                raise SerialRefused("last outcome original runtime subject differs")
            if (prompts is not None and native["prompt_manifest_digest"] != prompts.digest
                    or native["source_commit"] != row["current_anchor"]["commit"]):
                raise SerialRefused("last outcome runtime original requests/source differ")
            result["runtime"] = {"reference": reference, "source_commit": native["source_commit"],
                "prompt_manifest_digest": native["prompt_manifest_digest"],
                "recorded_admitted": native["admitted"],
                "verification": "original artifact bytes/namespace only; not scientific re-admission"}
        except Exception as exc:
            result["errors"].append(f"runtime: {type(exc).__name__}: {exc}"[:512])
    result["status"] = ("partial" if result["errors"] else "available") if (
        result["serving"] is not None or result["runtime"] is not None) else "unavailable"
    return result


def _source_lineage_matches(row, receipts, validation_body=None):
    exact_local = (receipts and
        receipts[-1].kept_commit == row["current_anchor"]["commit"] and
        all(receipt.branch == row["branch"]
            and Path(receipt.repo).resolve() == Path(row["worktree"]).resolve()
            for receipt in receipts))
    exact_validated_foreign = False
    if receipts and validation_body is not None:
        latest = receipts[-1]
        try:
            from . import surface_validation as validation
            validation.shared_git_commit(
                Path(row["worktree"]), Path(latest.repo), latest.kept_commit)
        except validation.SurfaceValidationRefused:
            pass
        else:
            exact_validated_foreign = (
                (validation_body["source_commit"] == latest.kept_commit
                 or (validation_body["source_commit"] in {
                         receipts[0].parent_commit, receipts[0].kept_commit}
                     and latest.kept_commit == row["current_anchor"]["commit"]))
                and all(receipt.branch == latest.branch
                        and Path(receipt.repo).resolve() == Path(latest.repo).resolve()
                        for receipt in receipts))
    return exact_local or exact_validated_foreign


def continuation(*, argv, binding, terminal, worktree, branch, model, selected_target,
                 anchor_build, anchor_commit, iterations_requested, outcomes,
                 cor_build=None, cor_commit=None, held_claim_evidence=None, cpu_screen=None,
                 cpu_profile_reference=None,
                 runtime_recipe_reference=None, experimental_source_keeps=None,
                 source_validation=None, source_lineage_keeps=None,
                 last_outcome_reference=None, source_loo=None) -> dict:
    counts = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    row = {"schema": CONTINUATION_SCHEMA, "terminal": terminal,
            "input_argv": list(argv), "input_argv_sha256": _digest(list(argv)), "binding": binding,
            "worktree": str(Path(worktree).resolve()), "branch": branch,
            "model": str(Path(model).resolve()), "selected_target": selected_target,
            "iterations_requested": iterations_requested, "iterations_completed": len(outcomes),
            "outcome_counts": counts, "result_file": "loop-run.json",
            "current_anchor": {"path": str(Path(anchor_build).resolve()), "commit": anchor_commit},
            "cor_anchor": ({"path": str(Path(cor_build).resolve()), "commit": cor_commit}
                           if cor_build is not None else None)}
    if held_claim_evidence is not None:
        row["schema"] = CONTINUATION_SCHEMA_V2
        row["held_claim_evidence"] = _held_reference(held_claim_evidence)
    if cpu_screen is not None:
        from .cpu_screen import routing
        row["cpu_screen"] = routing(cpu_screen, argv)
    if cpu_profile_reference is not None:
        if option(argv, "--cpu-serving-launch") is None:
            raise SerialRefused("CPU profile continuation requires a CPU serving target")
        row["cpu_profile_reference"] = _cpu_profile_reference(cpu_profile_reference,
            store=option(argv, "--store"), anchor_commit=anchor_commit,
            scope=(row.get("cpu_screen") or {}).get("scope", "full"))
    if runtime_recipe_reference is not None:
        row["runtime_recipe_reference"] = _runtime_recipe_reference(
            runtime_recipe_reference)
    if last_outcome_reference is not None:
        encoded = json.dumps(last_outcome_reference)
        if len(encoded.encode()) <= 12 * 1024:
            row["last_outcome_reference"] = json.loads(encoded)
        else:
            print("warning: last outcome reference exceeds its 12KiB transport bound", file=sys.stderr)
    if experimental_source_keeps:
        refs = list(experimental_source_keeps)
        if len(refs) > iterations_requested:
            raise SerialRefused("source keep references exceed completed iteration budget")
        from . import surface_fold
        for reference in refs:
            surface_fold.reopen_reference(reference)
        row["experimental_source_keeps"] = refs
    validation_body = None
    if source_validation is not None:
        from . import surface_validation as validation
        validation_body = validation.reopen_reference(source_validation)
        if validation_body["target"] != selected_target:
            raise SerialRefused("whole-source validation differs from continuation")
        row["source_validation"] = dict(source_validation)
    if source_loo is not None:
        if source_validation is None:
            raise SerialRefused("source LOO lacks its original target validation")
        row["source_loo"] = _source_loo_result(
            source_loo, target=selected_target,
            source_commit=validation_body["source_commit"])
    if source_lineage_keeps:
        from . import surface_fold
        refs = list(source_lineage_keeps)
        if len(refs) > 64:
            raise SerialRefused("source lineage keep membership exceeds its bound")
        receipts = [surface_fold.reopen_reference(reference) for reference in refs]
        if not _source_lineage_matches(row, receipts, validation_body):
            raise SerialRefused("source lineage differs from continuation source")
        if (source_validation is not None
                and validation_body["candidate_anchor"]["commit"]
                not in {receipt.kept_commit for receipt in receipts}):
            raise SerialRefused("validation candidate is outside retained source lineage")
        row["source_lineage_keeps"] = refs
    return row


def load_completed(path: Path, *, expected_argv=None, expected_binding=None):
    # The full result can legitimately contain hundreds of MiB of original
    # lifecycle observations. This original-owner routing receipt does not parse
    # or grade them, and never pretends that its file stat is a content hash.
    row, sha = _json(path)
    expected_fields = (_CONTINUATION_FIELDS_V2 if isinstance(row, dict)
                       and row.get("schema") == CONTINUATION_SCHEMA_V2
                       else _CONTINUATION_FIELDS)
    if isinstance(row, dict) and "cpu_screen" in row:
        expected_fields = expected_fields | {"cpu_screen"}
    if isinstance(row, dict) and "cpu_profile_reference" in row:
        expected_fields = expected_fields | {"cpu_profile_reference"}
    if isinstance(row, dict) and "runtime_recipe_reference" in row:
        expected_fields = expected_fields | {"runtime_recipe_reference"}
    if isinstance(row, dict) and "experimental_source_keeps" in row:
        expected_fields = expected_fields | {"experimental_source_keeps"}
    if isinstance(row, dict) and "source_validation" in row:
        expected_fields = expected_fields | {"source_validation"}
    if isinstance(row, dict) and "source_lineage_keeps" in row:
        expected_fields = expected_fields | {"source_lineage_keeps"}
    if isinstance(row, dict) and "last_outcome_reference" in row:
        expected_fields = expected_fields | {"last_outcome_reference"}
    if isinstance(row, dict) and "source_loo" in row:
        expected_fields = expected_fields | {"source_loo"}
    if isinstance(row, dict) and "recovered_result_sha256" in row:
        expected_fields = expected_fields | {"recovered_result_sha256"}
    if not isinstance(row, dict) or set(row) != expected_fields \
            or row["schema"] not in {CONTINUATION_SCHEMA, CONTINUATION_SCHEMA_V2} \
            or row["terminal"] not in provider_breaker.TERMINALS:
        raise SerialRefused("missing or malformed terminal continuation")
    if row["schema"] == CONTINUATION_SCHEMA_V2:
        row["held_claim_evidence"] = _held_reference(row["held_claim_evidence"])
    argv = row["input_argv"]
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv) \
            or row["input_argv_sha256"] != _digest(argv):
        raise SerialRefused("continuation input arguments differ")
    if expected_argv is not None and argv != list(expected_argv):
        raise SerialRefused("result is for different actual child arguments")
    if "cpu_screen" in row:
        from .cpu_screen import routing
        row["cpu_screen"] = routing(row["cpu_screen"], argv)
        if row["cpu_screen"]["candidate"] is not None and (
                row["outcome_counts"] != {"keep_candidate": 1}):
            raise SerialRefused("pending screen candidate lacks its original completed provisional outcome")
    elif option(argv, "--cpu-screen-scope") or option(argv, "--cpu-confirm-from"):
        raise SerialRefused("CPU screen result omitted its original scope")
    if "cpu_profile_reference" in row:
        if option(argv, "--cpu-serving-launch") is None:
            raise SerialRefused("CPU profile continuation is not a CPU serving result")
        row["cpu_profile_reference"] = _cpu_profile_reference(row["cpu_profile_reference"],
            store=option(argv, "--store"), anchor_commit=row["current_anchor"]["commit"],
            scope=(row.get("cpu_screen") or {}).get("scope", "full"))
    if "runtime_recipe_reference" in row:
        row["runtime_recipe_reference"] = _runtime_recipe_reference(
            row["runtime_recipe_reference"])
    if "experimental_source_keeps" in row:
        from . import surface_fold
        refs = row["experimental_source_keeps"]
        if not isinstance(refs, list) or len(refs) > row["iterations_completed"]:
            raise SerialRefused("source keep reference count differs from completed iterations")
        for reference in refs:
            receipt = surface_fold.reopen_reference(reference)
            if (receipt.selected_target != row["selected_target"]
                    or ("source_validation" not in row
                        and (receipt.branch != row["branch"]
                             or Path(receipt.repo).resolve()
                             != Path(row["worktree"]).resolve()))):
                raise SerialRefused("source keep reference differs from original child identity")
    checked = None
    if "source_validation" in row:
        from . import surface_validation as validation
        checked = validation.reopen_reference(row["source_validation"])
        if checked["target"] != row["selected_target"]:
            raise SerialRefused("whole-source validation differs from original child identity")
    if "source_loo" in row:
        row["source_loo"] = _source_loo_result(
            row["source_loo"], target=row["selected_target"],
            source_commit=checked["source_commit"])
    if "source_lineage_keeps" in row:
        from . import surface_fold
        refs = row["source_lineage_keeps"]
        if not isinstance(refs, list) or not refs or len(refs) > 64:
            raise SerialRefused("source lineage keep membership is malformed")
        receipts = [surface_fold.reopen_reference(reference) for reference in refs]
        if not _source_lineage_matches(row, receipts, checked):
            raise SerialRefused("source lineage keep membership differs")
        if ("source_validation" in row
                and checked["candidate_anchor"]["commit"]
                not in {receipt.kept_commit for receipt in receipts}):
            raise SerialRefused("validation candidate is outside source lineage")
    if not isinstance(row["binding"], dict) or set(row["binding"]) != {"argv", "documents"}:
        raise SerialRefused("invalid original input binding")
    if row["binding"] != input_binding(argv):
        raise SerialRefused("continuation binding does not match its own original arguments")
    if expected_binding is not None and row["binding"] != expected_binding:
        raise SerialRefused("result workload/input binding differs")
    for key in ("worktree", "model"):
        if not isinstance(row[key], str) or not Path(row[key]).is_absolute():
            raise SerialRefused(f"invalid continuation {key}")
    if not isinstance(row["branch"], str) or not row["branch"]:
        raise SerialRefused("invalid continuation branch")
    if Path(row["worktree"]).resolve() != Path(option(argv, "--worktree", "")).resolve():
        raise SerialRefused("recorded worktree differs from actual input arguments")
    cpu = option(argv, "--cpu-serving-launch") is not None
    gpu = option(argv, "--gpu-serving-launch") is not None
    experimental = cpu or (gpu and option(argv, "--experimental-branch") is not None)
    branch = option(argv, "--experimental-branch") if experimental else option(
        argv, "--champion-branch", champion.CANONICAL_BRANCH)
    # A canonical continuation always carries its champion of record. An experimental
    # one carries it too since 2026-09-26 (DS41 run 10i: an experimental accumulator
    # keep advanced the anchor, the COR was recorded nowhere, and the next batch was
    # refused); older experimental rows recorded null and stay loadable.
    if (cpu and gpu) or branch != row["branch"] or (not experimental and row["cor_anchor"] is None):
        raise SerialRefused("recorded branch/backend differs from actual input arguments")
    if option(argv, "--resolved-campaign") is not None:
        resolved = campaign_cli.load_previous(Path(option(argv, "--resolved-campaign")))
        selected = legacy_targets.select_target(resolved, option(argv, "--target-id"), cpu_serving=cpu)
        expected_target = {"campaign_id": resolved.campaign_id, "request_id": resolved.request_id,
                           "manifest_digest": resolved.manifest_digest,
                           "selected_id": option(argv, "--target-id"),
                           "scope": ("cpu_serving_selected_workload" if cpu else
                                     "gpu_serving_selected_workload" if gpu else "legacy_gpu_screen"),
                           "original_target": selected.to_dict()}
        if row["selected_target"] != expected_target \
                or Path(row["model"]).resolve() != Path(selected.execution.model.path).resolve():
            raise SerialRefused("recorded selected target/model differs from original inputs")
    elif row["selected_target"] is not None \
            or Path(row["model"]).resolve() != Path(option(argv, "--model", "")).resolve():
        raise SerialRefused("recorded model differs from actual input arguments")
    for key in ("current_anchor", "cor_anchor"):
        anchor = row[key]
        if key == "cor_anchor" and anchor is None:
            continue
        if not isinstance(anchor, dict) or set(anchor) != {"path", "commit"} \
                or not isinstance(anchor["path"], str) or not Path(anchor["path"]).is_absolute() \
                or not isinstance(anchor["commit"], str) or len(anchor["commit"]) != 40 \
                or any(c not in "0123456789abcdef" for c in anchor["commit"]):
            raise SerialRefused(f"invalid {key}")
    if row["result_file"] != "loop-run.json" or Path(option(argv, "--out", "")).resolve() != path.parent.resolve():
        raise SerialRefused("continuation is not at its original output path")
    result = path.parent / row["result_file"]
    info = result.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise SerialRefused("original full result is missing or not a regular nonempty file")
    recovered_sha = row.get("recovered_result_sha256")
    if recovered_sha is not None:
        if (not isinstance(recovered_sha, str) or len(recovered_sha) != 64
                or any(char not in "0123456789abcdef" for char in recovered_sha)
                or _json(result, limit=FULL_RESULT_RECOVERY_LIMIT)[1] != recovered_sha):
            raise SerialRefused("recovered continuation full-result digest differs")
    requested, count = row["iterations_requested"], row["iterations_completed"]
    if type(requested) is not int or type(count) is not int or count < 0 \
            or requested != int(option(argv, "--iterations", "10")):
        raise SerialRefused("invalid original iteration counts")
    counts = row["outcome_counts"]
    if not isinstance(counts, dict) or any(not isinstance(k, str) or type(v) is not int or v < 1
                                           for k, v in counts.items()) or sum(counts.values()) != count:
        raise SerialRefused("outcome counts differ from completed iterations")
    if requested <= 0 or count > requested or (row["terminal"] == "complete" and count != requested):
        raise SerialRefused("result does not cover its finite batch")
    return row, sha


def _load_completed_or_recover(path: Path, *, expected_argv=None,
                               expected_binding=None):
    """Recover a missing routing receipt only from its stable native full result.

    The loop publishes ``loop-run.json`` first and embeds the exact continuation
    it intends to publish next. A process failure in that narrow interval must
    not discard the completed observation or invent a successful outcome. This
    exceptional reader validates the full result's iteration statuses against
    the embedded receipt before atomically restoring the tiny routing file.
    Oversized or malformed full results remain visible and fail closed.
    """
    path = Path(path)
    if path.exists():
        return (*load_completed(path, expected_argv=expected_argv,
                                expected_binding=expected_binding), False)
    result_path = path.parent / "loop-run.json"
    try:
        result, _result_sha = _json(
            result_path, limit=FULL_RESULT_RECOVERY_LIMIT)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SerialRefused(
            f"missing continuation; durable full result could not be validated: {exc}") from exc
    required = {"schema", "epoch", "anchor_commit", "surface", "pairs",
                "noise_floor_pct", "elapsed_s", "workers", "iterations",
                "phase_seconds", "phase_seconds_are_lane_seconds", "pool",
                "continuation"}
    optional = {"runtime_preparation", "runtime_recipe_reference",
                "held_claim_evidence", "held_claim_error", "target", "cpu_screen",
                "baseline_scope", "experimental_branch", "launch_snapshot",
                "floor_request_digest", "measurement_epoch", "actor_config",
                # run.py writes these too; before OP-60 the recovery path refused
                # every loop-run.json carrying them as "malformed".
                "width_depth_trajectory", "scratch", "comparability"}
    if (not isinstance(result, dict) or not required.issubset(result)
            or not set(result).issubset(required | optional)
            or result.get("schema") != "epyc.autokernel.loop_run.v1"
            or not isinstance(result.get("iterations"), list)
            or not isinstance(result.get("continuation"), dict)):
        raise SerialRefused("missing continuation; durable full result is malformed")
    pool_row = result["pool"]
    if (not isinstance(result["epoch"], str) or len(result["epoch"]) != 64
            or not isinstance(result["anchor_commit"], str)
            or len(result["anchor_commit"]) != 40
            or not isinstance(result["surface"], str) or not result["surface"]
            or type(result["pairs"]) is not int or result["pairs"] < 1
            or (result["noise_floor_pct"] is not None
                and type(result["noise_floor_pct"]) not in (int, float))
            or type(result["elapsed_s"]) not in (int, float) or result["elapsed_s"] < 0
            or type(result["workers"]) is not int or result["workers"] < 1
            or not isinstance(result["phase_seconds"], dict)
            or result["phase_seconds_are_lane_seconds"] is not True
            or not isinstance(pool_row, dict)
            or set(pool_row) != {"workers", "wall_seconds", "tail_seconds",
                                 "tail_fraction", "superseded"}
            or pool_row["workers"] != result["workers"]):
        raise SerialRefused("missing continuation; full result envelope is malformed")
    counts = {}
    attempt_fields = {"status", "turn_recorded_at", "mechanism_id", "statement",
                      "falsifier", "target_surface", "target_symbol", "runtime_pair",
                      "reason", "effect_fraction", "comparison", "gates",
                      "champion_head", "invalid_measurement", "instrument_failure"}
    for attempt in result["iterations"]:
        status_name = attempt.get("status") if isinstance(attempt, dict) else None
        if (not isinstance(status_name, str) or not status_name
                or "turn_recorded_at" not in attempt
                or not isinstance(attempt["turn_recorded_at"], str)
                or not attempt["turn_recorded_at"]
                or not set(attempt).issubset(attempt_fields)):
            raise SerialRefused(
                "missing continuation; full result has a malformed iteration")
        counts[status_name] = counts.get(status_name, 0) + 1
    embedded = result["continuation"]
    expected_argv = list(expected_argv) if expected_argv is not None else None
    enrolled = expected_argv is not None and option(expected_argv, "--resolved-campaign") is not None
    scheduled = expected_argv is not None and option(expected_argv, "--scheduler-selection") is not None
    direct = expected_argv is not None and (option(expected_argv, "--cpu-serving-launch") is not None
                                            or option(expected_argv, "--gpu-serving-launch") is not None)
    if (embedded.get("iterations_completed") != len(result["iterations"])
            or embedded.get("outcome_counts") != counts
            or (enrolled and result.get("target") != embedded.get("selected_target"))
            or (not enrolled and "target" in result)
            or (scheduled and ("held_claim_evidence" not in result
                or result["held_claim_evidence"] != embedded.get("held_claim_evidence")))
            or (not scheduled and "held_claim_evidence" in result)
            or (direct and not {"runtime_preparation", "launch_snapshot",
                                "floor_request_digest"}.issubset(result))
            or ("runtime_recipe_reference" in result
                and result["runtime_recipe_reference"]
                != embedded.get("runtime_recipe_reference"))
            or ("cpu_screen" in result
                and result["cpu_screen"] != embedded.get("cpu_screen"))):
        raise SerialRefused(
            "missing continuation; embedded routing receipt differs from the full result")
    last_reference = embedded.get("last_outcome_reference")
    if last_reference is not None and (
            not result["iterations"]
            or not isinstance(last_reference, dict)
            or last_reference.get("status") != result["iterations"][-1]["status"]):
        raise SerialRefused(
            "missing continuation; last outcome reference differs from the full result")
    recovered = dict(embedded)
    recovered["recovered_result_sha256"] = _result_sha
    descriptor, candidate_name = tempfile.mkstemp(
        dir=path.parent, prefix=".loop-continuation-recovery-validation-")
    candidate_path = Path(candidate_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(recovered, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        # Run the complete existing validator before publishing a canonical
        # receipt. A forged embedded argv/reference must not leave a durable
        # continuation that wedges every later retry.
        load_completed(candidate_path, expected_argv=expected_argv,
                       expected_binding=expected_binding)
    finally:
        candidate_path.unlink(missing_ok=True)
    if _json(result_path, limit=FULL_RESULT_RECOVERY_LIMIT)[1] != _result_sha:
        raise SerialRefused("durable full result changed before continuation recovery")
    from . import archive
    raw = (json.dumps(recovered, sort_keys=True, indent=2) + "\n").encode()
    try:
        archive._retain_bytes(path, raw)
    except (OSError, RuntimeError) as exc:
        raise SerialRefused(f"continuation recovery publication refused: {exc}") from exc
    loaded = load_completed(path, expected_argv=expected_argv,
                            expected_binding=expected_binding)
    if _json(result_path, limit=FULL_RESULT_RECOVERY_LIMIT)[1] != _result_sha:
        raise SerialRefused("durable full result changed during continuation recovery")
    return (*loaded, True)


def full_commit(worktree: Path, commit: str) -> str:
    done = champion._git(worktree, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if done.returncode != 0:
        raise SerialRefused("original commit cannot be resolved unambiguously")
    return done.stdout.strip()


MAX_COR_CHAIN_HOPS = 1024


def continuation_cor_candidates(path: Path) -> list[Path]:
    """Build dirs a continuation chain names, newest first: HINTS, never a COR.

    Experimental continuations written before 2026-09-26 recorded ``cor_anchor:
    null`` although experimental serving has had a durable accumulator with a
    champion of record since 522ccbbf. After an accumulator keep the next batch
    resumed at the kept anchor-gen with no way to name the COR's build, and was
    refused (DS41 run 10i batch-000002). The COR's build is still named by the
    chain: an earlier batch's ``current_anchor`` or the chain root's original
    ``--anchor-build``. This walks ``--resume-run`` links back (bounded) and stops
    at the first continuation that did record a ``cor_anchor``.

    The caller must PROVE one candidate is the exact champion-of-record arm
    (``verify_exact_anchor``) and must never adopt one by position; an unreadable
    link ends the walk rather than failing it, because a missing hint only leaves
    the existing refusal in place.
    """
    candidates: list[Path] = []
    seen: set[str] = set()

    def add(value) -> None:
        if isinstance(value, str) and value and Path(value).is_absolute():
            key = str(Path(value).resolve())
            if key not in seen:
                seen.add(key)
                candidates.append(Path(key))

    current = Path(path)
    for _hop in range(MAX_COR_CHAIN_HOPS):
        try:
            body, _sha = _json(current, limit=2 * 1024 * 1024)
            if not isinstance(body, dict):
                break
            cor = body.get("cor_anchor")
            if isinstance(cor, dict):
                add(cor.get("path"))
                break
            anchor = body.get("current_anchor")
            if isinstance(anchor, dict):
                add(anchor.get("path"))
            argv = body.get("input_argv")
            if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
                break
            previous = option(argv, "--resume-run")
            if previous is None:
                add(option(argv, "--anchor-build"))
                break
            current = Path(previous)
        except (OSError, ValueError, TypeError):
            break
    return candidates


def verify_exact_anchor(path: Path, worktree: Path, commit: str, *, experimental=False,
                        allow_unverified=False):
    """Reuse the original verifier, then require the named exact arm, not an ancestor."""
    commit = full_commit(worktree, commit)
    champion.verify_anchor(path, worktree, commit,
                           experimental_identity=experimental,
                           allow_unverified=allow_unverified)
    prov = path / "provenance.json"
    if prov.exists():
        body, _sha = _json(prov)
        named = body.get("champion_commit") if isinstance(body, dict) else None
        if not isinstance(named, str) or not named:
            raise SerialRefused("anchor provenance has no original commit")
        if full_commit(worktree, named) != commit:
            raise SerialRefused("anchor provenance is not the exact recorded arm")
    # Without provenance the existing experimental-identity verifier already
    # required exact head/source and original binary inventory; no new receipt.


def _target_args(path: Path) -> list[str]:
    argv, _sha = _json(path, limit=64 * 1024)
    return _validate_target_args(argv)


def _validate_target_args(argv, *, owner_anchor_waiver=False) -> list[str]:
    if not isinstance(argv, list) or not argv or len(argv) > 512 \
            or not all(isinstance(item, str) and "\0" not in item for item in argv):
        raise SerialRefused("target args must be a bounded JSON string array")
    reserved = {"--out", "--iterations", "--resume-run", "--scheduler-selection", "--dry-run",
                "--calibrate-surface",
                "--source-anchor-continuation", "--source-anchor-sha256",
                "--runtime-recipe-reference", "--runtime-recovery-reference",
                "--validate-source-continuation",
                "--allow-unverified-anchor", "--help", "-h"}
    if owner_anchor_waiver:
        reserved.remove("--allow-unverified-anchor")
    if any(item.partition("=")[0] in reserved for item in argv):
        raise SerialRefused("target args contain a serial-owned or non-execution option")
    for flag in ("--worktree", "--anchor-build", "--store", "--worker-root", "--worker-build-root",
                 "--resolved-campaign", "--target-id"):
        value = option(argv, flag)
        if not value or (flag != "--target-id" and not Path(value).is_absolute()):
            raise SerialRefused(f"serial target requires explicit absolute {flag}" if flag != "--target-id"
                                else "serial target requires --target-id")
    resolved = campaign_cli.load_previous(Path(option(argv, "--resolved-campaign")))
    legacy_targets.select_target(resolved, option(argv, "--target-id"),
                                 cpu_serving=option(argv, "--cpu-serving-launch") is not None,
                                 model=Path(option(argv, "--model")) if option(argv, "--model") else None)
    return argv


def _scheduler_bindings(targets):
    from . import unified_planner
    bindings = {}
    for argv in targets:
        resolved = campaign_cli.load_previous(Path(option(argv, "--resolved-campaign")))
        selected_id = option(argv, "--target-id")
        selected = legacy_targets.select_target(
            resolved, selected_id,
            cpu_serving=option(argv, "--cpu-serving-launch") is not None,
            model=Path(option(argv, "--model")) if option(argv, "--model") else None)
        if selected_id in bindings:
            raise SerialRefused("serial roster repeats a scheduled target ID")
        bindings[selected_id] = {
            "target_revision": unified_planner._target_digest(selected),
            "alias_identity": selected.workload_signature,
            "backend": selected.execution.backend,
            "eligibility_ref": f"resolved-campaign:{resolved.manifest_digest}:ready",
        }
    return bindings


def _derived_scheduler_manifest(targets, resolved_path, rounds, batch_iterations=1):
    """Derive ordinary roster scheduling from its enrolled resource declaration.

    `batch_iterations` > 1 (one child covers several pooled iterations; admitted only
    by `_scheduled_batch_refusal`) scales the declared per-stage bound by that count:
    each iteration may run its own keep lifecycle inside the same held invocation.
    The default 1 derives the historical manifest byte-for-byte."""
    # This pure mirror is structurally tested against the installed provider and
    # avoids importing the orchestrator's mutable package graph during routing.
    from ..execution.cpu_region_claim import ATOMIC_REGIONS, cpu_list_to_regions
    from . import claim, scheduling, serial_scheduling, unified_planner
    from .resolved_recipe import CanonicalResolvedRecipe
    resolved = campaign_cli.load_previous(Path(resolved_path))
    # A retained keep stays inside the same held invocation: candidate build/A-B,
    # promoted-anchor build, independent verification build/A-B, re-profile,
    # compounded tip-vs-COR A-B, and (on cadence) the serving gate.  The derived
    # scheduler must bound that existing lifecycle, not only an ordinary null.
    # This is a declared scheduling bound, not a duration observation; a genuine
    # overrun remains charged and successor-fenced.
    max_stage = (3 * resolved.resources.build_timeout_s
                 + 8 * resolved.resources.stage_timeout_s)
    if batch_iterations != 1:
        max_stage *= batch_iterations
    attempt_cap = rounds * len(targets) if rounds else 1000
    proposals = {}
    has_gpu = False
    for argv in targets:
        selected_id = option(argv, "--target-id")
        cpu = option(argv, "--cpu-serving-launch") is not None
        selected = legacy_targets.select_target(resolved, selected_id, cpu_serving=cpu)
        launch_path = option(argv, "--cpu-serving-launch") or option(argv, "--gpu-serving-launch")
        launch_body, _sha = _json(Path(launch_path))
        launch = CanonicalResolvedRecipe.from_dict(launch_body)
        owned = legacy_targets.validate_resources(
            resolved.resources, launch, backend=selected.execution.backend,
            environment=os.environ)
        fraction = len(cpu_list_to_regions(owned)) / len(ATOMIC_REGIONS)
        gpu_devices = () if cpu else (claim.DEVICE_ID,)
        has_gpu = has_gpu or bool(gpu_devices)
        proposals[selected_id] = scheduling.StageProposal(
            proposal_id=f"template:{selected_id}", submitted_at=0.0,
            backend=selected.execution.backend,
            target_revision=unified_planner._target_digest(selected),
            alias_identity=selected.workload_signature,
            frontier_id=(unified_planner._target_digest(selected)
                         if "production" in selected.enrolled_as else None),
            production_frontier="production" in selected.enrolled_as,
            seed_id=(unified_planner._target_digest(selected)
                     if selected.seed_boost_units else None),
            stage_class="search", estimated_duration_seconds=max_stage,
            estimated_claims=scheduling.ResourceVector(fraction, gpu_devices, 0),
            eligible=True,
            eligibility_ref=f"resolved-campaign:{resolved.manifest_digest}:ready",
            reservation_kind=None, full_region=fraction == 1.0,
            compatibility_authority_refs=(), safe_chunking_declared=False)
    config = scheduling.SchedulerConfig(
        config_id=f"serial-derived:{resolved.manifest_digest}",
        max_stage_seconds=max_stage, noncoverage_slots=max(1, len(targets)),
        reservation_slots={}, reservation_shares={},
        campaign_attempt_cap=attempt_cap,
        campaign_charged_seconds_cap=max_stage * attempt_cap,
        seed_attempt_cap=attempt_cap, seed_charged_seconds_cap=max_stage * attempt_cap,
        capacity=scheduling.ResourceVector(1.0, (claim.DEVICE_ID,) if has_gpu else (), 0),
        weights_source="resolved-campaign seed provenance; fixed normal=1 seed=2",
        apportionment_rule="backend deficit over exact enrolled ready targets",
        adaptive_rule_id=None)
    return serial_scheduling.SerialSchedulerManifest.from_dict({
        "schema": serial_scheduling.MANIFEST_SCHEMA,
        "scheduler_id": f"serial:{resolved.manifest_digest}",
        "config": config.to_dict(),
        "targets": {key: value.to_dict() for key, value in proposals.items()}})


def _scheduled_batch_refusal(*, batch_iterations, explicit_manifest, targets):
    """Why a scheduled child may NOT cover `batch_iterations` iterations, or None.

    History (c63e579f, 2026-09-10): the scheduler accounts ONE stage per child from its
    held-claim receipts and classifies it by `one_iteration_outcome`, so scheduled mode
    was pinned to one iteration per child. A pooled DS41 lane pair needs one child to
    draw one iteration per lane. It is admitted only where the scheduler's own inputs
    stay exact:

    * the roster has exactly ONE target, so every child is the same selection (no
      apportionment across targets is distorted by a longer stage);
    * the manifest is DERIVED (`--resolved-campaign`), whose per-stage bound is scaled
      by the batch (`_derived_scheduler_manifest`); an explicit `--scheduler-manifest`
      declares a one-iteration bound this owner cannot re-derive.

    The child's outcome folds by `serial_scheduling.stage_outcome` (worst iteration
    class; fail closed). Validation stages still run one iteration (`_batch_argv`)."""
    if batch_iterations == 1:
        return None
    if explicit_manifest:
        return ("scheduled serial mode requires one iteration per child with an explicit "
                "--scheduler-manifest (its declared stage bound covers one iteration)")
    if len(targets) != 1:
        return ("scheduled serial mode requires one iteration per child unless the derived "
                f"roster has exactly one target (it has {len(targets)})")
    return None


def _child_command(argv):
    # INF06-EXACT-LANE: CPU campaigns run with the exact-lane judge (in-repo C13 config
    # unless the argv names one); a GPU campaign naming one is refused. Added to the CHILD
    # command only, so input bindings / continuation lineage are unchanged.
    from . import exact_lane
    return [sys.executable, "-m", "scripts.kernel_rnd.autokernel.loop.run",
            *exact_lane.with_exact_lane(argv)]


def _current_run_pointer(root: Path) -> Path | None:
    """Do not let fixtures or unrelated state roots repoint the live dashboard."""
    trusted = Path(os.environ.get("AUTOKERNEL_CURRENT_SERIAL_RUN_TRUSTED_ROOT",
                                  str(CURRENT_SERIAL_RUN_TRUSTED_ROOT))).resolve()
    if root != trusted and trusted not in root.parents:
        return None
    return Path(os.environ.get("AUTOKERNEL_CURRENT_SERIAL_RUN_POINTER",
                               str(CURRENT_SERIAL_RUN_POINTER))).resolve()


def _publish_current_run(pointer: Path, root: Path, run_id: str, phase: str) -> bool:
    """Atomically select this run; an older run cannot overwrite a newer selection."""
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with pointer.with_name(pointer.name + ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if phase != "starting":
            if not pointer.exists():
                return False
            current, _sha = _json(pointer, limit=4096)
            if current.get("run_id") != run_id:
                return False
        status.write_json(pointer.parent, pointer.name, {
            "schema": CURRENT_SERIAL_RUN_SCHEMA,
            "state_dir": str(root),
            "generated_at": status._now(),
            "run_id": run_id,
            "phase": phase,
        }, prefix=".current-serial-run-")
        return True


def gpu_batch_window_refusal(path: Path | None = None) -> str | None:
    """None while the executor-owned MI210 window grants AutoKernel the device, else the
    refusal reason (G1). Read-only: AutoKernel never writes the window file."""
    from . import gpu_window
    try:
        gpu_window.assert_window_active(gpu_window.WINDOW_FILE if path is None else path)
    except gpu_window.GpuWindowPreempted as exc:
        return str(exc)
    return None


def _gpu_window_target_refusal(gpu_window, targets) -> str | None:
    """Under --gpu-window required every GPU target re-checks the window itself
    (`--gpu-window required` in its argv) and keeps the gpu-quiet lock (round-2 item 1
    residual: `--cpu-measurement-gpu-quiet off` is refused under a window)."""
    if gpu_window != "required":
        return None
    for row in targets:
        if option(row, "--cpu-serving-launch") is not None:
            continue
        name = option(row, "--target-id", "<gpu target>")
        if option(row, "--gpu-window", "off") != "required":
            return (f"{name}: --gpu-window required needs the same flag in every GPU "
                    "target argv, so each GPU measurement re-checks the window")
        if option(row, "--cpu-measurement-gpu-quiet") == "off":
            return (f"{name}: --cpu-measurement-gpu-quiet off is refused under "
                    "--gpu-window required")
    return None


class _GpuWindowSession:
    """G1 F4/F5 at the serial_run (parent) level: one window, many GPU batches.

    `ensure()` at a GPU batch boundary: on first use, optionally request the window
    (compute-request -> verified grant, `gpu_window.BusStackOwnerWindow`), then take
    the device flock ONCE (`claim.WindowDeviceHold`: atomic LOCK_EX|LOCK_NB, window
    confirmed only after the lock is held). Later boundaries only re-check that the SAME
    window still grants it. GPU children re-enter the hold through `popen_kwargs`, so
    the flock never drops between batches. `close()` drops the flock (the executor's
    release signal) and appends the courtesy release note when a request was sent."""

    #: After the window's hard end, a child still alive this long is SIGKILLed (its own
    #: watcher already stopped its measurement launches at expected_end).
    EXPIRY_KILL_AFTER_S = 120.0

    def __init__(self, window_path=None, request=None, *, hold=None, handshake=None):
        from . import claim
        self.hold = hold or claim.WindowDeviceHold(window_path=window_path)
        self.request = request
        self.handshake = handshake
        self.bus_grant = None

    def ensure(self) -> str | None:
        """None when this batch may start under the hold, else the refusal reason."""
        from . import claim, gpu_window
        if self.hold.held:
            refusal = self.hold.refusal()
            if refusal is not None:
                self.close()
            return refusal
        try:
            if self.request is not None and self.bus_grant is None:
                if self.handshake is None:
                    kwargs = {}
                    if self.request.get("bus_root") is not None:
                        kwargs["bus_root"] = self.request["bus_root"]
                    if self.hold.window_path is not None:
                        kwargs["window_path"] = self.hold.window_path
                    self.handshake = gpu_window.BusStackOwnerWindow(**kwargs)
                corr_id = self.handshake.request(self.request["request"])
                self.bus_grant = self.handshake.wait_grant(corr_id, self.request["timeout_s"])
            grant = self.hold.acquire()
            if self.bus_grant is not None and grant.window_id != self.bus_grant.window_id:
                self.hold.release()
                return (f"window {grant.window_id!r} is not the granted window "
                        f"{self.bus_grant.window_id!r}")
        except (claim.ClaimRefused, gpu_window.GpuWindowPreempted, gpu_window.WindowDenied,
                gpu_window.WindowGrantTimeout, gpu_window.GrantUnverified,
                gpu_window.ScheduleInvalid) as exc:
            return f"{type(exc).__name__}: {exc}"
        return None

    def popen_kwargs(self) -> dict:
        return self.hold.popen_kwargs() if self.hold.held else {}

    def popen_kwargs_for(self, env) -> dict:
        """`popen_kwargs` layered over `env` (None = os.environ)."""
        return self.hold.popen_kwargs(env) if self.hold.held else {}

    def close(self) -> None:
        released = self.hold.release()
        if released and self.handshake is not None and self.bus_grant is not None:
            try:
                self.handshake.release(self.bus_grant,
                                       campaign_id=self.request["request"].campaign_id)
            except Exception as exc:  # noqa: BLE001 -- the flock release already happened
                print(f"gpu window release note not sent: {exc}", file=sys.stderr)


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--target-args", type=Path, action="append")
    source.add_argument("--resolved-campaign", type=Path,
                        help="derive the roster from ready enrolled production/candidate targets")
    parser.add_argument("--owned-targets", type=Path,
                        help="target alias → original owned source/anchor/branch/request paths")
    parser.add_argument("--target-root", type=Path,
                        help="derived per-target store/lane roots (default: state-dir/targets)")
    parser.add_argument("--common-args", type=Path, help="optional shared actor/measurement argv JSON")
    parser.add_argument("--initial-continuation", type=Path,
                        help="completed child continuation to seed a new serial state; "
                             "repeat unchanged on restart")
    parser.add_argument("--scheduler-manifest", type=Path,
                        help="closed resource-time budget and exact target proposals")
    parser.add_argument("--source-validation-priority-dir", type=Path,
                        help="per-source-commit AKX validation priority receipts")
    parser.add_argument("--dry-run", action="store_true",
                        help="print inputs and run each existing owner dry-run; no execution or writes")
    parser.add_argument("--batch-iterations", type=int)
    parser.add_argument("--rounds", type=int, default=1,
                        help="0 schedules until its configured budget or STOP")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--retention-trigger-free-gb", type=float, default=250.0,
                        help="reclaim retired serial build caches below this free-space "
                             "watermark; a FIXED policy value, never current-free-minus-margin")
    parser.add_argument("--retention-target-free-gb", type=float, default=320.0,
                        help="best-effort cleanup target; missing it warns and continues "
                             "(receipts and source trees are never removed)")
    parser.add_argument("--retention-hard-floor-free-gb", type=float, default=100.0,
                        help="the ONLY free-space level that refuses a launch")
    parser.add_argument("--retention-recent-state-caches", type=int, default=1,
                        help="newest inactive serial-state build caches to preserve")
    parser.add_argument("--retention-max-build-dirs", type=int, default=8,
                        help="maximum retired build roots reclaimed at one startup")
    parser.add_argument("--retention-dry-run", action="store_true",
                        help="publish the exact cleanup plan without deleting build output")
    parser.add_argument("--retention-plan-only", action="store_true",
                        help="print the exact retention plan and exit without cleanup or a run")
    parser.add_argument("--resume", choices=("on", "off"),
                        help="pass-through to every child run.py (checkpointed-work resume; "
                             "the child default is on). Omitted, children use their own "
                             "argv/default; repeat unchanged on restart")
    parser.add_argument("--control-listen", help="optional authenticated IPv4 loopback HOST:PORT")
    parser.add_argument("--control-origin", default=os.environ.get("AUTOKERNEL_TRUSTED_HUB_ORIGIN"),
                        help="exact trusted hub origin; token comes from AUTOKERNEL_CONTROL_TOKEN")
    parser.add_argument("--gpu-window", choices=("off", "required"), default="off",
                        help="G1 MI210 window: required = a GPU batch starts only while the "
                             "stack-owned executor's window file grants AutoKernel the device "
                             "(gpu_window.py); pass the same flag in the GPU target argv so "
                             "every GPU measurement re-checks it (default: %(default)s)")
    parser.add_argument("--gpu-window-path", type=Path, default=None,
                        help="the executor-owned MI210 window file, read-only "
                             "(default: gpu_window.WINDOW_FILE)")
    parser.add_argument("--gpu-window-request-schedule-ref",
                        help="G1 (b): before the first GPU batch, send a compute-request for "
                             "this shared-schedule entry to the coordinator-daemon and wait "
                             "for a verified grant + executor window (needs --gpu-window "
                             "required, --gpu-window-request-campaign and -duration-s)")
    parser.add_argument("--gpu-window-request-campaign",
                        help="campaign id the schedule entry is booked for")
    parser.add_argument("--gpu-window-request-purpose", default="autokernel GPU batches",
                        help="purpose named in the compute-request")
    parser.add_argument("--gpu-window-request-duration-s", type=int,
                        help="requested window length, (0, 3600] s")
    parser.add_argument("--gpu-window-grant-timeout-s", type=float, default=900.0,
                        help="how long to wait for the verified grant before refusing "
                             "(default: %(default)s)")
    parser.add_argument("--gpu-window-bus-root", type=Path, default=None,
                        help="session-bus root (default: the live bus; tests only)")
    from . import stage_footprint
    stage_footprint.add_max_active_targets(parser)
    args = parser.parse_args(argv)
    stage_footprint.check_max_active_targets(parser, args)
    request_flags = (args.gpu_window_request_schedule_ref, args.gpu_window_request_campaign,
                     args.gpu_window_request_duration_s)
    if any(value is not None for value in request_flags):
        if args.gpu_window != "required":
            parser.error("a GPU window request needs --gpu-window required")
        if any(value is None for value in request_flags):
            parser.error("--gpu-window-request-schedule-ref, -campaign and -duration-s "
                         "are required together")
        if not 0 < args.gpu_window_request_duration_s <= 3600:
            parser.error("--gpu-window-request-duration-s must be in (0, 3600]; longer "
                         "needs the operator")
        if args.gpu_window_grant_timeout_s <= 0:
            parser.error("--gpu-window-grant-timeout-s must be > 0")
    if ((not args.retention_plan_only
         and (args.batch_iterations is None or args.batch_iterations <= 0
              or not (args.target_args or args.resolved_campaign)))
            or args.rounds < 0
            or not (0 <= args.retention_hard_floor_free_gb <= args.retention_trigger_free_gb
                    <= args.retention_target_free_gb)
            or args.retention_recent_state_caches < 0
            or args.retention_max_build_dirs < 1
            or (args.retention_plan_only and (args.retention_dry_run
                                              or args.initial_continuation is not None))):
        parser.error("batch/round or build-retention policy is invalid")
    try:
        if args.control_listen:
            from . import campaign_service
            try:
                campaign_service.parse_listen(args.control_listen)
                campaign_service.validate_origin(args.control_origin)
            except campaign_service.ControlRefused as exc:
                raise SerialRefused(str(exc)) from exc
            if not os.environ.get("AUTOKERNEL_CONTROL_TOKEN"):
                raise SerialRefused("AUTOKERNEL_CONTROL_TOKEN is required with --control-listen")
        skipped = []
        child_prefix = ()
        if args.resolved_campaign:
            if args.owned_targets is None:
                raise SerialRefused("--resolved-campaign requires --owned-targets")
            from .serial_roster import build_targets
            targets, skipped, cpus = build_targets(args.resolved_campaign, args.owned_targets,
                target_root=args.target_root or args.state_dir / "targets", common_path=args.common_args,
                state_root=args.state_dir)
            targets = [_validate_target_args(row, owner_anchor_waiver=True) for row in targets]
            taskset = shutil.which("taskset")
            if taskset is None:
                raise SerialRefused("taskset is required to confine generated owned children")
            child_prefix = (taskset, "-c", ",".join(map(str, cpus)))
        else:
            if args.owned_targets or args.target_root or args.common_args:
                raise SerialRefused("roster options require --resolved-campaign")
            targets = [_target_args(path) for path in (args.target_args or [])]
        if args.resume is not None:
            # Bound into each target's ORIGINAL argv once, so every batch, dry-run
            # and recovery re-derivation of a child argv carries the same value.
            targets = [with_resume(row, args.resume) for row in targets]
        # No two configured targets may overwrite an active target's source,
        # build lanes or history. The owner never creates/repoints those roots.
        for flag in ("--worktree", "--store", "--worker-root", "--worker-build-root"):
            paths = [Path(option(row, flag)).resolve() for row in targets]
            overlaps = [(i, j, a, b) for i, a in enumerate(paths)
                        for j, b in enumerate(paths[i + 1:], start=i + 1)
                        if a == b or a in b.parents or b in a.parents]
            if flag == "--worktree":
                overlaps = [(i, j, a, b) for i, j, a, b in overlaps
                            if not (a == b and option(targets[i], "--experimental-branch",
                                                     champion.CANONICAL_BRANCH) ==
                                    option(targets[j], "--experimental-branch",
                                           champion.CANONICAL_BRANCH))]
            if overlaps:
                raise SerialRefused(f"target {flag} roots overlap")
        scheduler_manifest = None
        if args.source_validation_priority_dir is not None and args.scheduler_manifest is None \
                and args.resolved_campaign is None:
            raise SerialRefused("source validation priorities require scheduled serial mode")
        if args.scheduler_manifest is not None:
            from . import serial_scheduling
            manifest_body, _manifest_sha = _json(args.scheduler_manifest, limit=256 * 1024)
            scheduler_manifest = serial_scheduling.SerialSchedulerManifest.from_dict(manifest_body)
            serial_scheduling.validate_target_bindings(
                scheduler_manifest, _scheduler_bindings(targets))
        elif args.resolved_campaign is not None:
            from . import serial_scheduling
            refusal = _scheduled_batch_refusal(
                batch_iterations=args.batch_iterations, explicit_manifest=False,
                targets=targets)
            if refusal is not None:
                raise SerialRefused(refusal)
            scheduler_manifest = _derived_scheduler_manifest(
                targets, args.resolved_campaign, args.rounds,
                batch_iterations=args.batch_iterations)
            serial_scheduling.validate_target_bindings(
                scheduler_manifest, _scheduler_bindings(targets))
        if scheduler_manifest is not None:
            refusal = _scheduled_batch_refusal(
                batch_iterations=args.batch_iterations,
                explicit_manifest=args.scheduler_manifest is not None, targets=targets)
            if refusal is not None:
                raise SerialRefused(refusal)
        initial_continuation = (_initial_continuation(args.initial_continuation, targets)
                                if args.initial_continuation is not None else None)
        if (initial_continuation is not None and scheduler_manifest is not None
                and args.batch_iterations != 1):
            seeded, _seed_sha = load_completed(Path(initial_continuation["path"]))
            if (seeded.get("cpu_screen") or {}).get("candidate") is not None:
                # `cpu_screen.preview_batch` would refuse it mid-run: a reduced-screen
                # candidate owes its original single-candidate full confirmation.
                raise SerialRefused(
                    "initial continuation carries a pending CPU-screen candidate; its full "
                    "confirmation requires --batch-iterations 1")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    window_refusal = _gpu_window_target_refusal(args.gpu_window, targets)
    if window_refusal is not None:
        parser.error(window_refusal)
    window_request = None
    if args.gpu_window_request_schedule_ref is not None:
        from . import gpu_window
        window_request = {
            "request": gpu_window.WindowRequest(
                args.gpu_window_request_campaign, args.gpu_window_request_purpose,
                args.gpu_window_request_duration_s,
                schedule_ref=args.gpu_window_request_schedule_ref),
            "timeout_s": args.gpu_window_grant_timeout_s,
            "bus_root": args.gpu_window_bus_root}
    if args.retention_plan_only:
        root = args.state_dir.resolve()
        retention_plan = _retention_plan(args, root, targets)
        print(json.dumps(retention_plan, indent=2))
        return 0
    if args.dry_run:
        print(json.dumps({"targets": targets, "skipped": skipped, "child_prefix": child_prefix,
                          "initial_continuation": initial_continuation,
                          "scheduler": (scheduler_manifest.to_dict()
                                        if scheduler_manifest is not None else None)}, indent=2))
        from . import run
        if scheduler_manifest is not None:
            from . import scheduling, serial_scheduling
            serial_scheduling.select_target(
                scheduler_manifest,
                scheduling.initial_state(scheduler_manifest.config,
                                         scheduler_manifest.scheduler_id),
                tuple(option(target, "--target-id") for target in targets), now=time.time(),
                stage_number=0)
        for index, target in enumerate(targets):
            # The first child of a seeded epoch resumes the initial continuation, so
            # its dry run must too: the original target argv alone names the chain's
            # ROOT anchor, which no longer matches a source head a keep advanced.
            seeded = (["--resume-run", initial_continuation["path"]]
                      if initial_continuation is not None
                      and initial_continuation["target_index"] == index else [])
            result = run.main([*target, *seeded, "--dry-run"])
            if result:
                return result
        return 0
    for row in skipped:
        print(f"roster    {','.join(row['target_ids'])}: {row['reason']}", file=sys.stderr)
    root = args.state_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "serial.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SerialRefused("serial session already has an owner") from exc
        pointer = _current_run_pointer(root)
        run_id = uuid.uuid4().hex
        if pointer is not None:
            _publish_current_run(pointer, root, run_id, "starting")
        terminal_phase = "failed"
        try:
            # Retired serial states are independent cache owners. Reclaim only
            # generated build roots, after proving each sibling lock is free.
            from . import serial_build_retention
            retention_plan = _retention_plan(args, root, targets)
            status.write_json(root, "build-retention-plan.json", retention_plan,
                              prefix=".build-retention-plan-")
            retention_result = serial_build_retention.execute(
                retention_plan, dry_run=args.retention_dry_run)
            status.write_json(root, "build-retention-result.json", retention_result,
                              prefix=".build-retention-result-")
            decision = serial_build_retention.decide(retention_plan, retention_result)
            serial_build_retention.append_decision(
                root, retention_plan, retention_result, decision)
            if decision["refuse"]:
                raise SerialRefused(decision["message"])
            if decision["verdict"] != "noop_above_trigger":
                print(f"retention {decision['message']}", file=sys.stderr, flush=True)
            result = _drive(root, targets, args.batch_iterations, args.rounds, child_prefix=child_prefix,
                            stage_server=stage_footprint.parent_server(args),
                            scheduler_manifest=scheduler_manifest,
                            source_validation_priority_dir=args.source_validation_priority_dir,
                            control_listen=args.control_listen, control_origin=args.control_origin,
                            initial_continuation=initial_continuation,
                            gpu_window=args.gpu_window, gpu_window_path=args.gpu_window_path,
                            gpu_window_request=window_request)
            terminal_phase = "complete" if result == 0 else "failed"
            return result
        finally:
            if pointer is not None:
                _publish_current_run(pointer, root, run_id, terminal_phase)


def _retention_plan(args, root, targets):
    """Plan retention for ``root``, protecting every root the launch still uses."""
    from . import serial_build_retention
    protected = [Path(value) for row in targets
                 for flag in ("--worker-build-root", "--worker-root")
                 if (value := option(row, flag))]
    if args.target_root is not None:
        protected.append(args.target_root)
    return serial_build_retention.plan(
        root.parent, root,
        trigger_free_bytes=int(args.retention_trigger_free_gb * 1024 ** 3),
        target_free_bytes=int(args.retention_target_free_gb * 1024 ** 3),
        hard_floor_free_bytes=int(args.retention_hard_floor_free_gb * 1024 ** 3),
        recent_state_caches=args.retention_recent_state_caches,
        max_build_dirs=args.retention_max_build_dirs,
        protected_paths=protected)


def _source_owner_key(argv):
    identity = _selected_identity(argv)
    worktree = Path(option(argv, "--worktree")).resolve()
    done = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "--path-format=absolute",
         "--git-common-dir"], capture_output=True, text=True, timeout=60)
    if done.returncode == 0:
        try:
            common = Path(done.stdout.strip()).resolve(strict=True)
            stat = common.stat()
            source_owner = {"common_git": str(common), "device": stat.st_dev,
                            "inode": stat.st_ino}
        except OSError:
            source_owner = {"unavailable_worktree": str(worktree)}
    else:
        source_owner = {"unavailable_worktree": str(worktree)}
    return _digest({"campaign_id": identity["campaign_id"],
                    "manifest_digest": identity["manifest_digest"],
                    "source_owner": source_owner})


def _source_result(state, target):
    """Recover old-key pointers and choose only a proven forward shared lineage."""
    key = _source_owner_key(target)
    direct = state["source_results"].get(key)
    if direct is not None:
        if not isinstance(direct, dict) or set(direct) != {"path", "sha256"}:
            raise SerialRefused("retained shared-source pointer is malformed")
        _body, sha = load_completed(Path(direct["path"]))
        if sha != direct["sha256"]:
            raise SerialRefused("retained shared-source result changed")
        return direct
    candidates = []
    identity = _selected_identity(target)
    for reference in state["source_results"].values():
        if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
            raise SerialRefused("retained shared-source pointer is malformed")
        body, sha = load_completed(Path(reference["path"]))
        if sha != reference["sha256"]:
            raise SerialRefused("retained shared-source result changed")
        selected = body.get("selected_target")
        lineage = body.get("source_lineage_keeps") or body.get("experimental_source_keeps")
        if (not isinstance(selected, dict) or not lineage
                or selected.get("campaign_id") != identity["campaign_id"]
                or selected.get("manifest_digest") != identity["manifest_digest"]):
            continue
        from . import surface_fold, surface_validation
        receipt = surface_fold.reopen_reference(lineage[-1])
        if body["current_anchor"]["commit"] != receipt.kept_commit:
            continue
        try:
            surface_validation.shared_git_commit(
                Path(option(target, "--worktree")), Path(receipt.repo), receipt.kept_commit)
        except surface_validation.SurfaceValidationRefused:
            continue
        candidates.append((dict(reference), body))
    if not candidates:
        return None
    chosen = next(((reference, body) for reference, body in candidates
                   if direct == reference), candidates[0])
    for candidate in candidates:
        if candidate[0] == chosen[0]:
            continue
        old = chosen[1]["current_anchor"]["commit"]
        new = candidate[1]["current_anchor"]["commit"]
        repo = option(target, "--worktree")
        if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", old, new],
                          capture_output=True, timeout=60).returncode == 0:
            chosen = candidate
        elif subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", new, old],
                            capture_output=True, timeout=60).returncode != 0 and direct is None:
            return None
    state["source_results"][key] = chosen[0]
    return chosen[0]


def _remember_source_result(state, body, target, reference):
    if not body.get("experimental_source_keeps"):
        return
    key = _source_owner_key(target)
    existing = _source_result(state, target)
    if existing is not None:
        prior, prior_sha = load_completed(Path(existing["path"]))
        if prior_sha != existing["sha256"]:
            raise SerialRefused("retained shared-source result changed")
        done = subprocess.run(
            ["git", "-C", option(target, "--worktree"), "merge-base", "--is-ancestor",
             prior["current_anchor"]["commit"], body["current_anchor"]["commit"]],
            capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            return
    state["source_results"][key] = dict(reference)


def _validation_subject(state, target, index, source_commit):
    prior_reference = state["last_results"].get(str(index))
    runtime_recipe = None
    if prior_reference is not None:
        prior, sha = load_completed(Path(prior_reference["path"]))
        if sha != prior_reference["sha256"]:
            raise SerialRefused("retained target continuation changed")
        runtime_recipe = prior.get("runtime_recipe_reference")
    return _digest({"source_commit": source_commit,
                    "target": _selected_identity(target),
                    "original_binding": input_binding(target),
                    "runtime_recipe_reference": runtime_recipe})


def _remember_source_validation(state, body, target, index, target_count):
    reference = body.get("source_validation")
    if reference is None:
        return
    from . import surface_validation
    row = surface_validation.reopen_reference(reference)
    if row["target"] != _selected_identity(target):
        raise SerialRefused("source validation target differs from original enrollment")
    key = _validation_subject(state, target, index, row["source_commit"])
    entry = state["source_validations"].setdefault(
        key, {"latest_reference": None, "disposition": None,
              "retry_after_search_count": 0,
              "attempts": 0, "history_digest": _digest([])})
    if (not isinstance(entry, dict)
            or set(entry) != {"latest_reference", "disposition",
                              "retry_after_search_count",
                              "attempts", "history_digest"}
            or type(entry["attempts"]) is not int or entry["attempts"] < 0):
        raise SerialRefused("source validation attempt history is malformed")
    if entry["latest_reference"] == reference:
        return
    entry["attempts"] += 1
    entry["history_digest"] = _digest({"prior": entry["history_digest"],
        "attempt": entry["attempts"], "reference": reference,
        "disposition": row["disposition"]})
    entry["latest_reference"] = dict(reference)
    entry["disposition"] = row["disposition"]
    search_count = state["source_search_counts"].get(str(index), 0)
    entry["retry_after_search_count"] = (
        search_count + 1 if row["disposition"] == "pending" else 0)


def _record_completed_stage(state, body, target, index, target_count):
    if body.get("source_validation") is not None:
        _remember_source_validation(state, body, target, index, target_count)
        if body.get("source_loo") is not None:
            from . import surface_validation
            validation = surface_validation.reopen_reference(body["source_validation"])
            subject = _validation_subject(state, target, index, validation["source_commit"])
            result = _source_loo_result(body["source_loo"])
            prior = state["source_loo"].get(subject)
            attempts = (_source_loo_entry(prior)["attempts"] if prior is not None else 0) + 1
            disposition = _source_loo_disposition(result)
            state["source_loo"][subject] = {
                "result": result, "disposition": disposition, "attempts": attempts,
                "retry_after_search_count": (
                    state["source_search_counts"].get(str(index), 0) + 1
                    if disposition == "pending" else 0)}
    else:
        key = str(index)
        state["source_search_counts"][key] = state["source_search_counts"].get(key, 0) + 1


def _validation_retry_due(entry, search_count):
    return (entry is None or
            (entry.get("disposition") == "pending"
             and search_count >= entry.get("retry_after_search_count", 0)))


def _validation_priority(state, directory, commit, required_ids):
    """Reopen one immutable, producer-authored AKX priority receipt."""
    from . import serial_scheduling
    path = Path(directory).resolve() / f"{commit}.json"
    try:
        body, sha = _json(path, limit=256 * 1024)
    except FileNotFoundError:
        state["source_validation_priority_pending"] = {
            "source_commit": commit, "path": str(path),
            "reason": "explicit cost/failure priority receipt is absent"}
        return None
    fields = {"schema", "source_commit", "rows"}
    if (not isinstance(body, dict) or set(body) != fields
            or body.get("schema") != "epyc.autokernel.source_validation_priority.v1"
            or body.get("source_commit") != commit or not isinstance(body.get("rows"), list)):
        raise SerialRefused("source validation priority receipt is malformed")
    order = serial_scheduling.order_source_validations(body["rows"])
    if not set(required_ids) <= set(order):
        raise SerialRefused("source validation priority rows omit required targets")
    reference = {"path": str(path), "sha256": sha}
    prior = state.setdefault("source_validation_priority_refs", {}).get(commit)
    if prior is not None and prior != reference:
        raise SerialRefused("source validation priority receipt changed")
    state["source_validation_priority_refs"][commit] = reference
    state.pop("source_validation_priority_pending", None)
    return order


def _pending_source_validations(state, targets, *, priority_dir=None):
    """Return exact target indexes due for an initial or bounded retry verdict."""
    pending = {}
    commit = None
    for index, target in enumerate(targets):
        reference = _source_result(state, target)
        if reference is None:
            continue
        body, sha = load_completed(Path(reference["path"]))
        if sha != reference["sha256"]:
            raise SerialRefused("retained shared-source continuation changed")
        lineage = body.get("source_lineage_keeps") or body.get("experimental_source_keeps")
        if not lineage:
            continue
        from . import surface_fold
        intended = surface_fold.reopen_reference(lineage[-1]).selected_target["selected_id"]
        identity = _selected_identity(target)
        enrolled = identity["original_target"].get("enrolled_as", ())
        # The authoring target already measured this source keep. Re-running the
        # same target as a promotion-grade validation would reject intentional
        # sub-noise accumulation and requires an anchor the keep lifecycle has
        # correctly pruned. Production targets still owe their separate verdict.
        if identity["selected_id"] == intended and "production" not in enrolled:
            continue
        commit = body["current_anchor"]["commit"]
        subject = _validation_subject(state, target, index, commit)
        entry = state["source_validations"].get(subject)
        if _validation_retry_due(
                entry, state["source_search_counts"].get(str(index), 0)):
            pending[index] = subject
    aggregate = state.get("required_source_validation")
    if isinstance(aggregate, dict) and aggregate.get("disposition") == "failed":
        return {}
    if pending and priority_dir is not None:
        required_ids = [option(targets[index], "--target-id") for index in pending]
        order = _validation_priority(state, priority_dir, commit, required_ids)
        if order is None:
            return {}
        by_id = {option(targets[index], "--target-id"): (index, subject)
                 for index, subject in pending.items()}
        first = next(selected_id for selected_id in order if selected_id in by_id)
        index, subject = by_id[first]
        return {index: subject}
    return pending


def _required_source_validation(state, targets):
    """Fold exact current-tip rows for production and retained keep authors."""
    if not targets:
        return None
    source_reference = None
    for target in targets:
        source_reference = _source_result(state, target)
        if source_reference is not None:
            break
    if source_reference is None:
        return None
    source, sha = load_completed(Path(source_reference["path"]))
    if sha != source_reference["sha256"]:
        raise SerialRefused("retained shared-source continuation changed")
    references = (source.get("source_lineage_keeps")
                  or source.get("experimental_source_keeps") or ())
    if not references:
        return None
    from . import surface_fold, surface_validation
    receipts = [surface_fold.reopen_reference(reference) for reference in references]
    commit = source["current_anchor"]["commit"]
    if receipts[-1].kept_commit != commit:
        raise SerialRefused("required validation lineage is not the current source tip")
    do_not_fold_screens = [surface_fold.screen_do_not_fold(
        Path(receipt.repo), receipt.parent_commit, receipt.kept_commit) for receipt in receipts]
    screened_keeps = list(zip(receipts, do_not_fold_screens, strict=True))
    refused_screens = [(receipt, screen) for receipt, screen in screened_keeps
                       if screen["disposition"] == "failed"]
    unknown_screens = [screen for _, screen in screened_keeps
                       if screen["disposition"] == "pending"]
    if refused_screens:
        refused_rows = [{
            "selected_id": receipt.selected_target["selected_id"],
            "subject": f"do_not_fold:{receipt.keep_id}:{screen['protected_commit']}",
            "reference": None, "disposition": "failed",
            "intended_target": receipt is receipts[-1], "keep_id": receipt.keep_id,
            "reason": screen["reason"]}
            for receipt, screen in refused_screens]
        body = {"schema": "epyc.autokernel.required_source_validation.v1",
                "source_reference": dict(source_reference), "source_commit": commit,
                "required_target_ids": [row["selected_id"] for row in refused_rows],
                "intended_target_id": receipts[-1].selected_target["selected_id"],
                "rows": refused_rows,
                "missing_target_ids": [], "disposition": "failed",
                "loo_rows": [], "loo_disposition": "pending",
                "do_not_fold_screens": do_not_fold_screens}
        body["aggregate_digest"] = _digest(body)
        return body
    authored = {receipt.selected_target["selected_id"] for receipt in receipts}
    intended = receipts[-1].selected_target["selected_id"]
    required = []
    for index, target in enumerate(targets):
        identity = _selected_identity(target)
        enrolled = identity["original_target"].get("enrolled_as", ())
        if ("production" in enrolled
                or (identity["selected_id"] in authored
                    and identity["selected_id"] != intended)):
            required.append((index, target, identity))
    missing_authors = (authored - {intended}
                       - {identity["selected_id"] for _, _, identity in required})
    if missing_authors:
        raise SerialRefused("retained keep author is absent from the owned target roster")
    priority_reference = state.get("source_validation_priority_refs", {}).get(commit)
    if priority_reference is not None:
        priority, priority_sha = _json(Path(priority_reference["path"]), limit=256 * 1024)
        if priority_sha != priority_reference["sha256"]:
            raise SerialRefused("source validation priority receipt changed")
        from . import serial_scheduling
        ordered_ids = serial_scheduling.order_source_validations(priority["rows"])
        by_id = {identity["selected_id"]: row for row in required
                 for identity in (row[2],)}
        if set(ordered_ids) != set(by_id):
            raise SerialRefused("source validation priority rows differ from required targets")
        required = [by_id[selected_id] for selected_id in ordered_ids]
    rows, missing = [], []
    refused_after = None
    for index, target, identity in required:
        subject = _validation_subject(state, target, index, commit)
        entry = state["source_validations"].get(subject)
        reference = entry.get("latest_reference") if isinstance(entry, dict) else None
        if refused_after is not None and reference is None:
            rows.append({"selected_id": identity["selected_id"], "subject": subject,
                         "reference": None, "disposition": "not_run_after_refusal",
                         "intended_target": identity["selected_id"] == intended,
                         "refused_after_target_id": refused_after})
            continue
        if reference is None:
            missing.append(identity["selected_id"])
            continue
        row = surface_validation.reopen_reference(reference)
        expected_intended = identity["selected_id"] == intended
        if (row["source_commit"] != commit or row["target"] != identity
                or row.get("intended_target") is not expected_intended
                or row["disposition"] != entry.get("disposition")):
            raise SerialRefused("required source validation identity changed")
        rows.append({"selected_id": identity["selected_id"], "subject": subject,
                     "reference": dict(reference), "disposition": row["disposition"],
                     "intended_target": expected_intended})
        if row["disposition"] == "failed":
            refused_after = identity["selected_id"]
    dispositions = {row["disposition"] for row in rows}
    disposition = ("failed" if "failed" in dispositions else
                   "pending" if missing or "pending" in dispositions or unknown_screens else "passed")
    loo_rows = []
    for row in rows:
        entry = state.get("source_loo", {}).get(row["subject"])
        if entry is not None:
            entry = _source_loo_entry(entry)
            checked = _source_loo_result(entry["result"])
            outcomes = [reference["disposition"] for reference in checked["loo"]]
            outcomes.append(checked["rebaseline"]["disposition"])
            loo_rows.append({"selected_id": row["selected_id"],
                             "subject": row["subject"], "result": checked,
                             "dispositions": outcomes})
    loo_dispositions = [item for row in loo_rows for item in row["dispositions"]]
    loo_disposition = ("pending" if disposition != "passed"
                       or len(loo_rows) != len(rows)
                       or any(item in {"inconclusive", "pending"}
                              for item in loo_dispositions) else
                       "failed" if "failed" in loo_dispositions else "passed")
    body = {"schema": "epyc.autokernel.required_source_validation.v1",
            "source_reference": dict(source_reference), "source_commit": commit,
            "required_target_ids": [identity["selected_id"]
                                    for _, _, identity in required],
            "intended_target_id": intended, "rows": rows,
            "missing_target_ids": missing, "disposition": disposition,
            "loo_rows": loo_rows, "loo_disposition": loo_disposition,
            "do_not_fold_screens": do_not_fold_screens}
    if priority_reference is not None:
        body["priority_reference"] = dict(priority_reference)
    body["aggregate_digest"] = _digest(body)
    return body


def _refresh_required_source_validation(state, targets):
    aggregate = _required_source_validation(state, targets)
    state["required_source_validation"] = aggregate
    if isinstance(aggregate, dict) and aggregate.get("disposition") == "failed":
        failed = [
            f"{row.get('selected_id', 'unknown')} ({row['subject']})"
            if isinstance(row, dict) and row.get("subject") else
            str(row.get("selected_id", "unknown"))
            for row in aggregate.get("rows", ()) if row.get("disposition") == "failed"]
        detail = ", ".join(failed) if failed else "unknown target"
        raise SerialRefused(
            f"required source validation failed for current source tip: {detail}")


def _pending_source_loo(state, targets):
    aggregate = state.get("required_source_validation")
    if not isinstance(aggregate, dict) or aggregate.get("disposition") != "passed":
        return {}
    by_id = {option(target, "--target-id"): index for index, target in enumerate(targets)}
    pending = {}
    for row in aggregate["rows"]:
        subject = row["subject"]
        index = by_id[row["selected_id"]]
        entry = state["source_loo"].get(subject)
        if entry is not None:
            entry = _source_loo_entry(entry)
        search_count = state["source_search_counts"].get(str(index), 0)
        if (entry is None or (entry.get("disposition") == "pending"
                              and search_count >= entry.get(
                                  "retry_after_search_count", 0))):
            pending[index] = subject
    return pending


def _batch_argv(original, prior, batch_iterations, directory, *, scheduler_selection=None,
                scope_preview=None, source_prior=None, recovery_reference=None,
                validate_source=False, validate_loo=False):
    child_argv = list(original)
    prior_body = None
    if prior is not None:
        prior_body, sha = load_resume(Path(prior["path"]), original)
        if sha != prior["sha256"]:
            raise SerialRefused("retained child result changed")
        child_argv = _without(child_argv, {"--cpu-calibrate-serving", "--gpu-calibrate-serving",
                                           *ANCHOR_EPOCH_FLAGS})
        child_argv += ["--resume-run", prior["path"]]
        runtime_reference = prior_body.get("runtime_recipe_reference")
        if runtime_reference is not None:
            reference_path = Path(directory) / "runtime-recipe-reference.json"
            raw = json.dumps(runtime_reference, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            if reference_path.exists():
                if _read(reference_path, limit=4096) != raw:
                    raise SerialRefused("retained runtime recipe routing reference changed")
            else:
                from . import archive
                archive._retain_bytes(reference_path, raw)
            child_argv += ["--runtime-recipe-reference", str(reference_path.resolve())]
    same_prior_cross_checkout = False
    if source_prior is not None and source_prior == prior and prior_body is not None:
        lineage = (prior_body.get("source_lineage_keeps")
                   or prior_body.get("experimental_source_keeps") or ())
        if lineage:
            from . import surface_fold
            tip = surface_fold.reopen_reference(lineage[-1])
            same_prior_cross_checkout = (Path(tip.repo).resolve()
                                         != Path(prior_body["worktree"]).resolve())
    if source_prior is not None and (prior is None or source_prior != prior
                                     or same_prior_cross_checkout or validate_source
                                     or validate_loo):
        _source_body, source_sha = load_completed(Path(source_prior["path"]))
        if source_sha != source_prior["sha256"]:
            raise SerialRefused("retained shared-source continuation changed")
        source_target = _source_body.get("selected_target")
        owns_source = (isinstance(source_target, dict)
                       and source_target.get("selected_id") == option(original, "--target-id"))
        authoring_ready = (prior_body is not None
                           and prior_body.get("source_validation") is not None)
        # The original owner resumes directly. Another target receives the pointer
        # only for validation or after its exact passed validation has bound a build
        # of this tip; source ownership then transfers without resetting either branch.
        if owns_source or validate_source or authoring_ready:
            child_argv += ["--source-anchor-continuation", source_prior["path"],
                           "--source-anchor-sha256", source_sha]
        if validate_source:
            child_argv.append("--validate-source-continuation")
        if validate_loo:
            child_argv.append("--validate-source-loo")
    # A whole-source validation (or LOO) stage is ONE scheduled stage (run.py refuses
    # it with --iterations != 1) whatever the ordinary batch size; at batch size 1 this
    # is the historical value.
    stage_iterations = 1 if (validate_source or validate_loo) else batch_iterations
    # Prospective common-scope selection remains inside these original child
    # arguments. Scheduler selection/claims must agree before this child launches.
    from . import cpu_screen
    child_argv, _screen_selection = cpu_screen.prepare_batch(
        child_argv, prior, directory, batch_iterations=stage_iterations, previewed=scope_preview)
    if recovery_reference is not None and _screen_selection["scope"] == "full":
        reference_path = Path(directory) / "runtime-recovery-reference.json"
        raw = json.dumps(recovery_reference, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        from . import archive
        archive._retain_bytes(reference_path, raw)
        child_argv += ["--runtime-recovery-reference", str(reference_path.resolve())]
    child_argv += ["--iterations", str(stage_iterations), "--out", str(directory)]
    if scheduler_selection is not None:
        child_argv += ["--scheduler-selection", str(Path(scheduler_selection).resolve())]
    return child_argv


def _original_child_terminal(active):
    """Read kernel identity only; never adopt, signal or grant from stale status."""
    pid = active.get("pid")
    if type(pid) is not int or pid < 1:
        raise SerialRefused("previous child PID was not captured; terminal ownership unresolved")
    original = active.get("process_identity")
    if original is not None and (
            not isinstance(original, dict) or set(original) != {"pid", "start_ticks", "boot_id"}
            or original["pid"] != pid or type(original["start_ticks"]) is not int
            or original["start_ticks"] < 0 or not isinstance(original["boot_id"], str)
            or not original["boot_id"]):
        raise SerialRefused("original child process identity is malformed")
    try:
        current = worker_lifecycle.process_identity(pid).to_dict()
    except worker_lifecycle.LifecycleRefused as exc:
        try:
            os.stat(f"/proc/{pid}")
        except FileNotFoundError:
            # Prove procfs is readable: an absent/unmounted /proc is not a dead PID.
            worker_lifecycle.process_identity(os.getpid())
            return "original_pid_absent; exit_status_unavailable"
        raise SerialRefused("previous child state unreadable; no relaunch") from exc
    if original is None:
        raise SerialRefused("legacy child PID still present without original start identity; no relaunch")
    if current != original:
        return "original_process_identity_no_longer_present; exit_status_unavailable"
    # A zombie is an exited original child, even if its reaper has not collected it.
    fd = os.open(f"/proc/{pid}/stat", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        raw = os.read(fd, 4097)
    finally:
        os.close(fd)
    tail = raw[raw.rfind(b")") + 1:].split()
    if len(raw) <= 4096 and tail and tail[0] in {b"Z", b"X"} \
            and worker_lifecycle.process_identity(pid).to_dict() == original:
        return "original_child_kernel_terminal; exit_status_unavailable"
    raise SerialRefused("previous original child is still live; no relaunch")


def _reconcile_completed(root, state, targets, batch_iterations):
    active = state["active"]
    if not isinstance(active, dict):
        raise SerialRefused("previous active batch is malformed")
    index, number = active.get("target_index"), state.get("next_batch")
    if type(index) is not int or not 0 <= index < len(targets) \
            or type(number) is not int or number < 0:
        raise SerialRefused("previous active batch index is malformed")
    directory = root / "batches" / f"batch-{number:06d}"
    original = targets[index]
    scheduled = active.get("scheduler_selection")
    scheduled_sha = active.get("scheduler_selection_sha256")
    if (scheduled is None) != (scheduled_sha is None):
        raise SerialRefused("previous active scheduler selection is incomplete")
    selection_path = directory / "scheduler-selection.json" if scheduled is not None else None
    if scheduled is not None:
        if not isinstance(scheduled, dict) or _digest(scheduled) != scheduled_sha:
            raise SerialRefused("previous active scheduler selection digest differs")
        selection_body, _selection_file_sha = _json(selection_path, limit=256 * 1024)
        if selection_body != scheduled:
            raise SerialRefused("previous scheduler selection file changed")
    argv = _batch_argv(
        original, state["last_results"].get(str(index)), batch_iterations,
        directory, scheduler_selection=selection_path,
        recovery_reference=state.get("runtime_recovery", {}).get(str(index)),
        source_prior=_source_result(state, original))
    expected = {"target_index": index, "selected_id": option(original, "--target-id"),
                "store": option(original, "--store"), "batch_dir": str(directory),
                "input_argv_sha256": _digest(argv)}
    if set(active) - {*expected, "pid", "process_identity", "scheduler_selection",
                      "scheduler_selection_sha256"} or any(
            active.get(key) != value for key, value in expected.items()):
        raise SerialRefused("previous active batch differs from original target/arguments")
    path = directory / "loop-continuation.json"
    terminal_basis = _original_child_terminal(active) if not path.exists() else None
    try:
        body, sha, _recovered = _load_completed_or_recover(
            path, expected_argv=argv, expected_binding=input_binding(argv))
    except (OSError, ValueError):
        if scheduled is None or not option(original, "--cpu-serving-launch"):
            raise
        from . import runtime_recovery
        recovery = runtime_recovery.retain(directory, active, argv)
        if runtime_recovery.pending(recovery) is None:
            raise SerialRefused("failed child has no original recoverable runtime attempt")
        return {"target_index": index, "batch_number": number, "terminal": "failed",
            "result": None, "runtime_recovery": recovery,
            "process_terminal_basis": terminal_basis}
    identity = body["selected_target"]
    if not isinstance(identity, dict) or identity.get("selected_id") != active["selected_id"]:
        raise SerialRefused("previous terminal result belongs to another selected target")
    terminal_basis = terminal_basis or _original_child_terminal(active)
    return {"target_index": index, "batch_number": number, "terminal": body["terminal"],
            "result": {"path": str(path), "sha256": sha}, "process_terminal_basis": terminal_basis}


def _selected_identity(argv):
    resolved = campaign_cli.load_previous(Path(option(argv, "--resolved-campaign")))
    selected_id = option(argv, "--target-id")
    cpu = option(argv, "--cpu-serving-launch") is not None
    gpu = option(argv, "--gpu-serving-launch") is not None
    selected = legacy_targets.select_target(
        resolved, selected_id, cpu_serving=cpu,
        model=Path(option(argv, "--model")) if option(argv, "--model") else None)
    return {"campaign_id": resolved.campaign_id, "request_id": resolved.request_id,
            "manifest_digest": resolved.manifest_digest, "selected_id": selected_id,
            "scope": ("cpu_serving_selected_workload" if cpu else
                      "gpu_serving_selected_workload" if gpu else "legacy_gpu_screen"),
            "original_target": selected.to_dict()}


def _cost_body_scope(body, proposal, scheduler_state, *, preview=None, source_body=None,
                     cpu_capture_mode=None):
    from . import serial_scheduling
    prospective = preview is not None
    geometry = (preview["scope"] if prospective else
                (body.get("cpu_screen") or {}).get("scope", "full"))
    if geometry == "full_confirmation":
        return None  # One retained candidate, not another ordinary search batch.
    argv = body["input_argv"]
    preparation = {
        "cpu_calibration": None if prospective else option(argv, "--cpu-calibrate-serving"),
        "gpu_calibration": None if prospective else option(argv, "--gpu-calibrate-serving"),
        "runtime_calibration": "--calibrate-runtime" in argv}
    capture_mode = cpu_capture_mode or option(argv, "--cpu-held-intervals-v2") or "off"
    if proposal.backend == "cpu" and capture_mode == "on":
        preparation["cpu_duration_capture"] = "original_native_generations.v2"
    return serial_scheduling.cost_scope(
        binding=resume_binding(argv),
        anchor=(source_body or body)["current_anchor"], cor_anchor=body["cor_anchor"],
        runtime_recipe=body.get("runtime_recipe_reference"), geometry=geometry,
        preparation=preparation,
        proposal=proposal, state=scheduler_state)


def _cost_forecasts(state, manifest, scheduler_state, available, previews):
    """Read only original small continuations; absent/incompatible history keeps D."""
    from . import cpu_screen, serial_scheduling
    forecasts = {}
    if not state.get("cost_forecast"):
        return forecasts
    for index, original in available:
        selected_id = option(original, "--target-id")
        prior = state["last_results"].get(str(index))
        if prior is None or state["runtime_recovery"].get(str(index)) is not None:
            continue  # No guessed initial build identity or interrupted-stage forecast.
        try:
            body, sha = load_resume(Path(prior["path"]), original)
            if sha != prior["sha256"]:
                raise SerialRefused("cost forecast original continuation changed")
            source_body = None
            source = _source_result(state, original)
            if source is not None and source != prior:
                source_body, sha = load_completed(Path(source["path"]))
                if sha != source["sha256"]:
                    raise SerialRefused("cost forecast original source continuation changed")
            proposal = cpu_screen.scoped_proposal(manifest.proposals[selected_id], previews[selected_id])
            scope = _cost_body_scope(body, proposal, scheduler_state,
                                     preview=previews[selected_id], source_body=source_body,
                                     cpu_capture_mode=option(original, "--cpu-held-intervals-v2") or "off")
            forecast = (serial_scheduling.duration_forecast(
                state["cost_forecast"], selected_id, scope, proposal=proposal,
                max_stage_seconds=manifest.config.max_stage_seconds) if scope is not None else None)
            if forecast is not None:
                forecasts[selected_id] = forecast
            state.get("cost_forecast_errors", {}).pop(selected_id, None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            state.setdefault("cost_forecast_errors", {})[selected_id] = str(exc)[:400]
    return forecasts


def _refuse_cpu_segment_capture(batch_dir, selection, target):
    path = batch_dir / "loop-held-claims-refused.json"
    if not path.exists():
        return
    marker, _sha = _json(path, limit=64 * 1024)
    if (not isinstance(marker, dict)
            or set(marker) != {"schema", "selection_digest", "target", "error"}
            or marker["schema"] != "epyc.autokernel.cpu_segment_refusal.v1"
            or marker["selection_digest"] != selection.digest or marker["target"] != target
            or not isinstance(marker["error"], str) or not marker["error"]):
        raise SerialRefused("CPU segment refusal differs from original selection")
    raise SerialRefused("original CPU segment capture refused: " + marker["error"][:400])


def _original_cpu_stage_elapsed(batch_dir, reference, selection, target, receipts):
    from . import scheduling, serial_scheduling
    if all(row.schema == scheduling.RECEIPT_SCHEMA_V2 and row.backend == "cpu"
           and not row.gpu_device_ids for row in receipts):
        return serial_scheduling.reopen_cpu_stage_elapsed(
            batch_dir, reference, selection=selection, target=target)
    return None


def _scheduled_account(state, manifest, active, body, batch_dir):
    from . import scheduling, serial_scheduling
    selection = scheduling.Selection.from_dict(active["scheduler_selection"])
    if active["scheduler_selection_sha256"] != selection.digest:
        raise SerialRefused("active selection digest differs from original selection")
    if body.get("schema") != CONTINUATION_SCHEMA_V2:
        raise SerialRefused("scheduled child lacks original held-resource evidence")
    _refuse_cpu_segment_capture(batch_dir, selection, body["selected_target"])
    receipts = serial_scheduling.reopen_held_receipts(
        batch_dir, body["held_claim_evidence"], selection=selection,
        target=body["selected_target"])
    scheduler_state = scheduling.SchedulerState.from_dict(state["scheduler_state"])
    # One iteration per child: exactly `one_iteration_outcome`. A multi-iteration
    # child (single-target derived schedule) folds to its worst iteration class.
    outcome = serial_scheduling.stage_outcome(
        body["terminal"], body["outcome_counts"], body.get("iterations_requested", 1))
    settled = scheduling.account_stage_components(
        manifest.config, scheduler_state, selection, receipts, outcome=outcome,
        cpu_stage_elapsed=_original_cpu_stage_elapsed(batch_dir, body["held_claim_evidence"],
            selection, body["selected_target"], receipts))
    # Only a NEW, completed measured search with unchanged source/runtime anchor
    # trains the forecast (a multi-iteration child never matches the exact
    # one-iteration counts below, so it charges but never trains). A keep changes future setup; failures/invalids remain
    # charged above but cannot train successful duration from a truncated prefix.
    if (settled.campaign_attempts > scheduler_state.campaign_attempts
            and body["terminal"] == "complete"
            and body["outcome_counts"] in ({"measured_null": 1}, {"regression": 1},
                                           {"keep_candidate": 1})
            and selection.proposal.stage_class == "search"
            and settled.successor_fences == scheduler_state.successor_fences):
        selected_id = active["selected_id"]
        try:
            scope = _cost_body_scope(body, selection.proposal, scheduler_state)
            if scope is not None:
                state["cost_forecast"] = serial_scheduling.retain_cost_sample(
                    state.get("cost_forecast"), selected_id, scope, selection, receipts)
            state.get("cost_forecast_errors", {}).pop(selected_id, None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Optional scheduling feedback never undoes original held settlement.
            state.setdefault("cost_forecast_errors", {})[selected_id] = str(exc)[:400]
    return settled


def _scheduled_failure_account(state, manifest, active, batch_dir, original):
    from . import scheduling, serial_scheduling
    selection = scheduling.Selection.from_dict(active["scheduler_selection"])
    if active["scheduler_selection_sha256"] != selection.digest:
        raise SerialRefused("active selection digest differs from original selection")
    if (batch_dir / "loop-held-claims-refused.json").exists():
        _refuse_cpu_segment_capture(batch_dir, selection, _selected_identity(original))
    try:
        reference, _sha = _json(batch_dir / "loop-held-claims.json", limit=64 * 1024)
    except FileNotFoundError:
        acquired_path = batch_dir / "loop-claim-acquired.json"
        if acquired_path.exists():
            acquired, _sha = _json(acquired_path, limit=64 * 1024)
            if (not isinstance(acquired, dict)
                    or acquired.get("schema") != "epyc.autokernel.claim_acquired.v1"
                    or acquired.get("selection_digest") != selection.digest
                    or acquired.get("target") != _selected_identity(original)):
                raise SerialRefused("claim-acquired marker differs from issued selection")
            raise SerialRefused(
                "failed post-claim child lacks released held-resource evidence")
        try:
            marker, _sha = _json(batch_dir / "loop-preclaim-failure.json", limit=64 * 1024)
        except FileNotFoundError as exc:
            raise SerialRefused(
                "failed child published neither held-resource evidence nor a pre-claim "
                "failure marker") from exc
        if (not isinstance(marker, dict)
                or set(marker) != {"schema", "selection_digest", "target", "error_type"}
                or marker["schema"] != "epyc.autokernel.preclaim_failure.v1"
                or marker["selection_digest"] != selection.digest
                or marker["target"] != _selected_identity(original)
                or not isinstance(marker["error_type"], str) or not marker["error_type"]):
            raise SerialRefused("pre-claim failure marker differs from issued selection")
        return scheduling.fail_stage_before_claim(
            manifest.config, scheduling.SchedulerState.from_dict(state["scheduler_state"]),
            selection)
    receipts = serial_scheduling.reopen_held_receipts(
        batch_dir, reference, selection=selection, target=_selected_identity(original))
    return scheduling.account_stage_components(
        manifest.config, scheduling.SchedulerState.from_dict(state["scheduler_state"]),
        selection, receipts, outcome="failed",
        cpu_stage_elapsed=_original_cpu_stage_elapsed(
            batch_dir, reference, selection, _selected_identity(original), receipts))


def _drive(root, targets, batch_iterations, rounds, *, child_prefix=(),
           scheduler_manifest=None, source_validation_priority_dir=None,
           control_listen=None, control_origin=None, initial_continuation=None,
           gpu_window="off", gpu_window_path=None, gpu_window_request=None,
           gpu_window_session=None, stage_server=None):
    # Preserve the existing scheduler contract unless the operator/campaign
    # explicitly enrolls the AKX priority producer.  Making an absent optional
    # producer a new default launch dependency would stop every existing
    # campaign at its first source-validation boundary.
    effective_priority_dir = (Path(source_validation_priority_dir).resolve()
                              if source_validation_priority_dir is not None else None)
    config = _digest({"targets": targets, "batch_iterations": batch_iterations, "rounds": rounds,
                      **({"child_prefix": list(child_prefix)} if child_prefix else {}),
                      **({"initial_continuation": initial_continuation}
                         if initial_continuation is not None else {}),
                      **({"scheduler_manifest": scheduler_manifest.digest}
                         if scheduler_manifest is not None else {}),
                      **({"source_validation_priority_dir":
                          str(Path(source_validation_priority_dir).resolve())}
                         if source_validation_priority_dir is not None else {})})
    state_path = root / "serial-state.json"
    if state_path.exists():
        state, _sha = _json(state_path)
        if state.get("schema") != SERIAL_SCHEMA or state.get("config_digest") != config:
            raise SerialRefused("serial state belongs to different inputs")
    else:
        state = {"schema": SERIAL_SCHEMA, "config_digest": config, "next_batch": 0,
                 "active": None, "last_results": {}, "source_results": {},
                 "source_validations": {},
                 "required_source_validation": None,
                 "source_loo": {},
                 "source_search_counts": {},
                 "failed_targets": {}}
        if scheduler_manifest is not None:
            from . import scheduling
            state["scheduler_state"] = scheduling.initial_state(
                scheduler_manifest.config, scheduler_manifest.scheduler_id).to_dict()
        if initial_continuation is not None:
            index = initial_continuation["target_index"]
            reference = {key: initial_continuation[key] for key in ("path", "sha256")}
            body, sha = load_resume(Path(reference["path"]), targets[index])
            if sha != reference["sha256"] or body["terminal"] != "complete":
                raise SerialRefused("initial continuation changed before serial state creation")
            state["last_results"][str(index)] = reference
            _remember_source_result(state, body, targets[index], reference)
    state.setdefault("source_results", {})
    state.setdefault("runtime_recovery", {})
    state.setdefault("source_validations", {})
    state.setdefault("required_source_validation", None)
    state.setdefault("source_loo", {})
    state.setdefault("source_search_counts", {})
    instruments = {option(row, "--target-id"): option(row, "--serving-instrument", "legacy_v1")
                   for row in targets}
    if state.get("serving_instruments", instruments) != instruments:
        raise SerialRefused("serial serving instrument selection differs from original target arguments")
    state["serving_instruments"] = instruments
    if scheduler_manifest is not None:
        from . import scheduling
        state["scheduler_state"] = scheduling.recover_abstained_overrun_fence(
            scheduler_manifest.config,
            scheduling.SchedulerState.from_dict(state.get("scheduler_state"))).to_dict()
    elif "scheduler_state" in state:
        raise SerialRefused("unscheduled session contains scheduler state")
    # Diagnostic configuration only. The original digest above still controls
    # restart; old state files acquire these values from that same checked input.
    state.update(target_count=len(targets), rounds=rounds, batch_iterations=batch_iterations)
    stop = threading.Event()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def request_stop(_sig, _frame):
        stop.set()
        (root / "STOP").touch(exist_ok=True)

    def stopped():
        return stop.is_set() or (root / "STOP").exists()

    def save():
        status.write_json(root, state_path.name, state)

    control = service = None

    def publish(phase, active=None, reason=None):
        if isinstance(active, dict):
            active = {key: value for key, value in active.items()
                      if key not in {"scheduler_selection", "scheduler_selection_sha256"}}
        status.write(root, state=phase, epoch=config, campaign_id="legacy-serial",
                     anchor_commit="", surface="serial_targets", pairs=0, noise_floor_pct=None,
                     target=active, step=reason or "serial routing only; detailed original status stays in target store",
                     routing={"target_count": len(targets), "rounds": rounds,
                              "batch_iterations": batch_iterations, "next_batch": state["next_batch"],
                              "stop_requested": stopped(),
                              "failed_targets": {key: value[:240]
                                                 for key, value in state["failed_targets"].items()}},
                     serial_control=(control.pump(
                         state.get("active"), terminal=phase in {"complete", "failed"},
                         stopped=stopped(), failed=phase == "failed" or bool(state["failed_targets"]))
                         if control is not None else None),
                     stale_after_s=180)

    def retain_recovery(active, argv, directory):
        # Optional for ordinary source work. Failure remains a visible diagnostic,
        # not a new launch prerequisite or a fabricated success/held interval.
        if scheduler_manifest is None or option(argv, "--cpu-serving-launch") is None:
            return
        from . import runtime_recovery
        key = str(active["target_index"])
        try:
            reference = runtime_recovery.retain(directory, active, argv)
            interrupted = runtime_recovery.pending(reference)
            previous_pending = (runtime_recovery.pending(state["runtime_recovery"][key])
                                if key in state["runtime_recovery"] else None)
        except (OSError, ValueError) as exc:
            state.setdefault("runtime_recovery_errors", {})[key] = str(exc)[:400]
        else:
            if interrupted is not None:
                state["runtime_recovery"][key] = reference
                state.get("runtime_recovery_errors", {}).pop(key, None)
                # Reeligibility requires original pending runtime work, not merely
                # a closed CPU claim after an unrelated deterministic failure.
                state["failed_targets"].pop(key, None)
            elif key in state["runtime_recovery"] and previous_pending is None:
                state["runtime_recovery"].pop(key)

    window_session = None
    if gpu_window == "required":
        window_session = gpu_window_session or _GpuWindowSession(gpu_window_path,
                                                                 gpu_window_request)
    for sig in handlers:
        signal.signal(sig, request_stop)
    try:
        if control_listen or "control" in state:
            from .serial_control import SerialControl, SerialHTTPService
            control = SerialControl(state, save, request_stop, config_digest=config)
            if (state["control"]["desired_state"] == "paused"
                    and not control_listen and not stopped()):
                raise SerialRefused("retained serial pause requires --control-listen and token to resume; "
                                    "or use the original STOP file to drain without resuming")
            if control_listen:
                service = SerialHTTPService(control, control_listen,
                    os.environ.get("AUTOKERNEL_CONTROL_TOKEN"), allowed_origin=control_origin)
            control.pump(state.get("active"), stopped=stopped())
            if service is not None:
                service.start()
        if state.get("active") is not None:
            recovered_active = dict(state["active"])
            recovered = _reconcile_completed(root, state, targets, batch_iterations)
            recovered_dir = root / "batches" / f"batch-{recovered['batch_number']:06d}"
            recovered_validations = (_pending_source_validations(
                                     state, targets,
                                     priority_dir=effective_priority_dir)
                                     if scheduler_manifest is not None else {})
            recovered_loo = (_pending_source_loo(state, targets)
                             if scheduler_manifest is not None else {})
            expected_recovered_argv = _batch_argv(
                targets[recovered["target_index"]],
                state["last_results"].get(str(recovered["target_index"])),
                batch_iterations, recovered_dir,
                recovery_reference=state["runtime_recovery"].get(str(recovered["target_index"])),
                source_prior=_source_result(
                    state, targets[recovered["target_index"]]),
                validate_source=(recovered["target_index"] in recovered_validations
                                 or recovered["target_index"] in recovered_loo),
                validate_loo=recovered["target_index"] in recovered_loo,
                scheduler_selection=(recovered_dir / "scheduler-selection.json"
                                     if scheduler_manifest is not None else None))
            if recovered["result"] is None:
                state["scheduler_state"] = _scheduled_failure_account(
                    state, scheduler_manifest, recovered_active, recovered_dir,
                    targets[recovered["target_index"]]).to_dict()
                state["runtime_recovery"][str(recovered["target_index"])] = recovered["runtime_recovery"]
            else:
                body, _sha = load_completed(
                    Path(recovered["result"]["path"]),
                    expected_binding=input_binding(expected_recovered_argv))
                if scheduler_manifest is not None:
                    state["scheduler_state"] = _scheduled_account(
                        state, scheduler_manifest, recovered_active, body,
                        recovered_dir).to_dict()
                _record_completed_stage(state, body,
                    targets[recovered["target_index"]], recovered["target_index"], len(targets))
                state["last_results"][str(recovered["target_index"])] = recovered["result"]
                _remember_source_result(state, body,
                    targets[recovered["target_index"]], recovered["result"])
                _refresh_required_source_validation(state, targets)
                retain_recovery(recovered_active, expected_recovered_argv, recovered_dir)
            state["last_reconciliation"] = recovered
            state["active"] = None
            state["next_batch"] += 1
            if recovered["terminal"] in provider_breaker.STOP_TERMINALS:
                request_stop(None, None)
            save()  # original result and progress committed before selecting another batch
        while not stopped() and (rounds == 0 or state["next_batch"] < rounds * len(targets)):
            if control is not None:
                control.pump(stopped=stopped())
                paused_heartbeat = 0.0
                while state["control"]["desired_state"] == "paused" and not stopped():
                    if time.monotonic() >= paused_heartbeat:
                        publish("running", reason="paused between batches; no child or claims held")
                        paused_heartbeat = time.monotonic() + 30
                    time.sleep(.5)
                    previous = control.publish_snapshot()
                    control.pump(stopped=stopped())
                    if control.publish_snapshot() != previous:
                        paused_heartbeat = 0.0
                if stopped():
                    break
            aggregate = state.get("required_source_validation")
            if isinstance(aggregate, dict) and aggregate.get("disposition") == "failed":
                save()
                publish("failed", reason="required source validation refused current source tip")
                return 1
            if len(state["failed_targets"]) == len(targets):
                publish("failed")
                return 1  # Continuous mode must not spin over a failed roster.
            number = state["next_batch"]
            selection = None
            previews = None
            validation_targets = (_pending_source_validations(
                                  state, targets,
                                  priority_dir=effective_priority_dir)
                                  if scheduler_manifest is not None else {})
            if state.get("source_validation_priority_pending") is not None:
                save()
                publish("complete", reason=state["source_validation_priority_pending"]["reason"])
                return 0
            loo_targets = (_pending_source_loo(state, targets)
                           if scheduler_manifest is not None else {})
            if scheduler_manifest is not None:
                from . import cpu_screen, scheduling, serial_scheduling
                available = tuple((i, target) for i, target in enumerate(targets)
                                  if str(i) not in state["failed_targets"])
                source_state = scheduling.SchedulerState.from_dict(state["scheduler_state"])
                previews, scope_debt, ready = {}, {}, []
                collisions = cpu_screen.pending_collisions(targets, state["last_results"])
                for i, target in available:
                    selected_id = option(target, "--target-id")
                    if i in collisions:
                        scope_debt[selected_id] = collisions[i]
                        continue
                    preview = ({"scope": "full", "candidate": None,
                                "reason": "whole-source validation uses the full enrolled target"}
                               if i in validation_targets or i in loo_targets
                               else cpu_screen.preview_batch(
                                   target, state["last_results"].get(str(i)),
                                   batch_iterations=batch_iterations))
                    recovery_ref = state["runtime_recovery"].get(str(i))
                    if recovery_ref is not None:
                        from . import runtime_recovery
                        try:
                            interrupted = runtime_recovery.pending(recovery_ref)
                        except (OSError, ValueError) as exc:
                            state.setdefault("runtime_recovery_errors", {})[str(i)] = str(exc)[:400]
                            interrupted = None
                        if interrupted is not None and preview["scope"] != "full_confirmation":
                            preview = {"scope": "full", "candidate": None,
                                       "reason": "original pending full-target runtime pair"}
                    proposal = cpu_screen.scoped_proposal(scheduler_manifest.proposals[selected_id], preview)
                    debt = cpu_screen.confirmation_debt(
                        scheduler_manifest.config, source_state, proposal, preview)
                    if debt:
                        scope_debt[selected_id] = debt
                    else:
                        ready.append((i, target))
                        previews[selected_id] = preview
                state["scope_debt"] = scope_debt
                available = tuple(ready)
                if not available and scope_debt:
                    save()
                    publish("failed", reason="; ".join(f"{key}: {value}" for key, value in scope_debt.items()))
                    return 1  # Retain pending refs; no busy spin or new same-target search.
                scheduler_state, selection, available_index = serial_scheduling.select_target(
                    scheduler_manifest,
                    source_state,
                    tuple(option(target, "--target-id") for _i, target in available),
                    now=time.time(), stage_number=number, scope_previews=previews,
                    validation_ids=frozenset(option(target, "--target-id")
                        for i, target in available
                        if i in validation_targets or i in loo_targets),
                    duration_forecasts=_cost_forecasts(
                        state, scheduler_manifest, source_state, available, previews))
                if available_index < 0:
                    state["scheduler_state"] = scheduler_state.to_dict()
                    save()
                    publish("complete")
                    return 0
                index = available[available_index][0]
                state["scheduler_state"] = scheduler_state.to_dict()
            else:
                index = number % len(targets)
            key = str(index)
            if key in state["failed_targets"]:
                state["next_batch"] += 1
                save()
                continue
            original = targets[index]
            gpu_batch = (gpu_window == "required"
                         and option(original, "--cpu-serving-launch") is None)
            if gpu_batch:
                # G1 GPU batch boundary: never start a GPU batch outside an executor-
                # granted window. Nothing is consumed: this selection is NOT saved, so
                # the batch stays pending for the next invocation.
                window_refusal = gpu_batch_window_refusal(gpu_window_path)
                if window_refusal is None:
                    # F4: the parent holds the device flock across every GPU batch of
                    # the window (taken once, atomically; re-checked here each batch).
                    window_refusal = window_session.ensure()
                if window_refusal is not None:
                    publish("failed", reason=window_refusal)
                    return 1
            directory = root / "batches" / f"batch-{number:06d}"
            directory.mkdir(parents=True, exist_ok=False)
            prior = state["last_results"].get(key)
            selection_path = None
            if selection is not None:
                selection_path = directory / "scheduler-selection.json"
                status.write_json(directory, selection_path.name, selection.to_dict(),
                                  prefix=".scheduler-selection-")
            child_argv = _batch_argv(original, prior, batch_iterations, directory,
                                     recovery_reference=state["runtime_recovery"].get(key),
                                     scheduler_selection=selection_path,
                                     scope_preview=(previews[option(original, "--target-id")]
                                                    if previews is not None else None),
                                     source_prior=_source_result(state, original),
                                     validate_source=(scheduler_manifest is not None
                                                      and (index in validation_targets
                                                           or index in loo_targets)),
                                     validate_loo=(scheduler_manifest is not None
                                                   and index in loo_targets))
            expected_binding = input_binding(child_argv)
            active = {"target_index": index, "selected_id": option(original, "--target-id"),
                      "store": option(original, "--store"), "batch_dir": str(directory),
                      "input_argv_sha256": _digest(child_argv), "pid": None}
            if selection is not None:
                active.update(scheduler_selection=selection.to_dict(),
                              scheduler_selection_sha256=selection.digest)
            state["active"] = active
            save()
            publish("starting", active)
            process = None
            output_capture = None
            try:
                from . import lane_watchdog
                child_env = None
                capability_fds = ()
                if lane_watchdog._SUPERVISED:
                    capability_env, capability_fds = lane_watchdog.serial_child_capability(
                        option(child_argv, "--store"))
                    child_env = dict(os.environ, **capability_env)
                if gpu_batch:
                    # G1 F4: hand the window-scoped device flock to this GPU child.
                    window_kwargs = window_session.popen_kwargs_for(child_env)
                    if window_kwargs:
                        child_env = window_kwargs["env"]
                        capability_fds = (*capability_fds, *window_kwargs["pass_fds"])
                from . import stage_coordination as coord
                child_env, capability_fds, stage_parent, stage_child = coord.popen_kwargs(
                    stage_server, child_env, capability_fds)
                process = subprocess.Popen(
                    [*child_prefix, *_child_command(child_argv)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    cwd=Path(__file__).resolve().parents[4], env=child_env,
                    pass_fds=capability_fds)
                coord.attach_child(stage_server, stage_parent, stage_child, process,
                                   coord.target_of_argv(child_argv) if stage_server else "")
                output_capture = _BoundedChildOutput(process, directory)
                active["pid"] = process.pid
                try:
                    active["process_identity"] = worker_lifecycle.process_identity(process.pid).to_dict()
                except worker_lifecycle.LifecycleRefused:
                    # The original Popen still owns cleanup. Missing identity
                    # cannot permit later adoption/signaling of a reused PID.
                    pass
                save()
                publish("running", active)
                sent = False
                window_end_at = None
                heartbeat_at = time.monotonic() + 30
                while process.poll() is None:
                    if control is not None:
                        previous = control.publish_snapshot()
                        if control.pump(active, stopped=stopped()) != previous:
                            publish("running", active)
                    if gpu_batch and window_end_at is None:
                        # F6: the window's hard end (or the executor taking the device
                        # back) mid-batch. The child's own watcher stops its measurement
                        # launches; here the captured child is told to wind down and,
                        # if it outlives the grace, killed (own PID only) so the device
                        # flock cannot outlive the window.
                        window_abort = window_session.hold.expired_or_revoked()
                        if window_abort is not None:
                            window_end_at = time.monotonic()
                            active["gpu_window_abort"] = window_abort
                            stop.set()  # in-memory only: no STOP file outlives the window
                    if (window_end_at is not None and process.poll() is None
                            and time.monotonic() - window_end_at
                            >= window_session.EXPIRY_KILL_AFTER_S):
                        process.kill()  # This captured child only.
                        process.wait()
                        break
                    if stopped() and not sent:
                        process.send_signal(signal.SIGTERM)  # This captured child only; it drains its tail.
                        sent = True
                    try:
                        process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                    if time.monotonic() >= heartbeat_at:
                        publish("running", active)
                        heartbeat_at = time.monotonic() + 30
                output_capture.finish()
                result_path = directory / "loop-continuation.json"
                recovery_error = None
                try:
                    body, sha, recovered_from_full = _load_completed_or_recover(
                        result_path, expected_argv=child_argv,
                        expected_binding=expected_binding)
                except (OSError, ValueError) as exc:
                    recovery_error = exc
                    recovered_from_full = False
                if (process.returncode != 0 and not recovered_from_full) \
                        or recovery_error is not None:
                    if scheduler_manifest is not None:
                        state["scheduler_state"] = _scheduled_failure_account(
                            state, scheduler_manifest, active, directory, original).to_dict()
                if process.returncode != 0 and not recovered_from_full:
                    detail = (f"; full-result recovery refused: {recovery_error}"
                              if recovery_error is not None else "")
                    raise SerialRefused(
                        f"child exited {process.returncode}; see retained logs{detail}")
                if recovery_error is not None:
                    raise recovery_error
                identity = body["selected_target"]
                if not isinstance(identity, dict) or identity.get("selected_id") != active["selected_id"]:
                    raise SerialRefused("child terminal belongs to another selected target")
                _record_completed_stage(state, body, original, index, len(targets))
                state["last_results"][key] = {"path": str(result_path), "sha256": sha}
                _remember_source_result(state, body, original,
                    {"path": str(result_path), "sha256": sha})
                _refresh_required_source_validation(state, targets)
                if scheduler_manifest is not None:
                    state["scheduler_state"] = _scheduled_account(
                        state, scheduler_manifest, active, body, directory).to_dict()
                if body["terminal"] in provider_breaker.STOP_TERMINALS:
                    request_stop(None, None)
            except (OSError, ValueError) as exc:
                state["failed_targets"][key] = f"{type(exc).__name__}: {exc}"
            finally:
                # Enrolled immediately after Popen: even publication/reader failure
                # cannot abandon a child still holding the legacy loop's claims.
                if process is not None and process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    process.wait()  # The existing owner drains; never kill by name/group.
                if output_capture is not None and not output_capture.finished:
                    try:
                        output_capture.finish()
                    except (OSError, ValueError) as exc:
                        state["failed_targets"][key] = f"{type(exc).__name__}: {exc}"
            if process is not None:
                retain_recovery(active, child_argv, directory)
            state["active"] = None
            state["next_batch"] += 1
            save()
        publish("complete", {"stop_requested": stopped(), "failed_targets": state["failed_targets"]})
        return 1 if state["failed_targets"] else 0
    except Exception as exc:
        # A scheduler refusal can escape between batches, outside the child
        # failure handler. Publish the terminal truth before the owner exits;
        # retaining the exception preserves its traceback and restart state.
        try:
            publish("failed", reason=f"{type(exc).__name__}: {exc}"[:400])
        except (OSError, ValueError):
            pass  # A broken status writer must not hide the original failure.
        raise
    finally:
        try:
            if service is not None:
                service.close()
        finally:
            try:
                if window_session is not None:
                    window_session.close()  # every child is reaped by now
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)


def main(argv=None) -> int:
    from . import lane_watchdog
    actual = list(sys.argv[1:] if argv is None else argv)
    states = lane_watchdog._option(actual, "--state-dir")
    if (not states or lane_watchdog._SUPERVISED or any(flag in actual for flag in
            ("--dry-run", "--retention-plan-only"))):
        return _main(actual)
    if option(actual, "--resolved-campaign"):
        from .serial_roster import build_targets
        targets, _, _ = build_targets(
            option(actual, "--resolved-campaign"), option(actual, "--owned-targets"),
            target_root=option(actual, "--target-root") or Path(states[-1]) / "targets",
            common_path=option(actual, "--common-args"), state_root=states[-1])
    else:
        targets = [_target_args(Path(p)) for p in lane_watchdog._option(actual, "--target-args")]
    if not targets:
        return _main(actual)
    stores = [option(row, "--store") for row in targets]
    if any(not value for value in stores):
        raise SerialRefused("every supervised target requires its canonical store")
    documents = [option(row, flag) for row in targets for flag in _DOCUMENT_FLAGS
                 if option(row, flag) is not None]
    return lane_watchdog.supervise(
        "scripts.kernel_rnd.autokernel.loop.serial_run", actual, keys=stores, extra_files=documents,
        recovery_checkpoint=Path(states[-1]) / "serial-state.json",
        file_options=("--target-args", "--resolved-campaign", "--owned-targets",
        "--common-args", "--initial-continuation", "--scheduler-manifest"))


if __name__ == "__main__":
    raise SystemExit(main())
