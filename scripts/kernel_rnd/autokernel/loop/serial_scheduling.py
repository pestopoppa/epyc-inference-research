"""Closed scheduling inputs for the existing serial loop owner."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from . import provider_breaker, scheduling

MANIFEST_SCHEMA = "epyc.autokernel.serial_scheduler_manifest.v1"
VALID_COMPARISONS = frozenset({"kept", "keep_candidate", "measured_null", "regression",
                               "source_validation_passed"})
INVALID_OUTCOMES = frozenset({
    "measurement_invalid", "runtime_observed", "runtime_refused", "refused_at_formation",
    "integrity_refused", "patch_rounds_exhausted", "scope_blocked", "hypothesis_retired",
    "authoring_failed",
    "stopped_before_reschedule", "stopped_mid_formation", "superseded",
    # AKPL-P3: formed and handed to the row chain; no in-process measurement.
    "handed_off",
    "source_validation_failed", "source_validation_pending",
    # A refusal before measurement: the exact-attempt identity, and (DS41-C97) a runtime
    # treatment already measured in the same frame under another mechanism id.
    "refused_duplicate",
    # AKX-ALL-29.3: gfx90a kernel bodies byte-identical to the incumbent's; not timed.
    "no_op_build",
})
FAILED_OUTCOMES = frozenset({"bench_failed", "lane_error", "planner_transient",
                             "authoring_harness_failure",
                             # Belief context refused and nothing admissible to run
                             # (`loop.BELIEF_REFUSED`): no science turn, fence stays armed.
                             "belief_refused",
                             # Stale inbox ceiling cited on repeated abstention (DS41-W-23):
                             # requires re-measurement before continuing.
                             "remeasure_stale_ceiling"})
INTERVAL_SCHEMA = "epyc.autokernel.direct_held_intervals.v1"
INTERVAL_SCHEMA_V2 = "epyc.autokernel.direct_held_intervals.v2"
REFERENCE_SCHEMA = "epyc.autokernel.direct_held_reference.v1"
COST_FORECAST_POLICY = "original-held-stage-p75-last8.v1"
COST_SAMPLE_LIMIT = 8


class SerialSchedulingRefused(ValueError):
    pass


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SerialSchedulerManifest:
    scheduler_id: str
    config: scheduling.SchedulerConfig
    proposals: Mapping[str, scheduling.StageProposal]
    schema: str = MANIFEST_SCHEMA

    @classmethod
    def from_dict(cls, value: Any) -> "SerialSchedulerManifest":
        if not isinstance(value, Mapping) or set(value) != {
                "schema", "scheduler_id", "config", "targets"}:
            raise SerialSchedulingRefused("serial scheduler manifest shape is invalid")
        if value["schema"] != MANIFEST_SCHEMA:
            raise SerialSchedulingRefused("serial scheduler manifest schema is unsupported")
        scheduler_id = value["scheduler_id"]
        targets = value["targets"]
        if not isinstance(scheduler_id, str) or not scheduler_id or "\0" in scheduler_id:
            raise SerialSchedulingRefused("serial scheduler_id must be nonempty text")
        if not isinstance(targets, Mapping) or not 0 < len(targets) <= 64:
            raise SerialSchedulingRefused("serial scheduler targets must contain 1-64 entries")
        proposals: dict[str, scheduling.StageProposal] = {}
        proposal_ids: set[str] = set()
        for selected_id, proposal in targets.items():
            if not isinstance(selected_id, str) or not selected_id or "\0" in selected_id:
                raise SerialSchedulingRefused("scheduled selected_id must be nonempty text")
            parsed = scheduling.StageProposal.from_dict(proposal)
            if parsed.proposal_id in proposal_ids:
                raise SerialSchedulingRefused("serial scheduler proposal IDs must be unique")
            proposal_ids.add(parsed.proposal_id)
            proposals[selected_id] = parsed
        return cls(scheduler_id=scheduler_id,
                   config=scheduling.SchedulerConfig.from_dict(value["config"]),
                   proposals=MappingProxyType(proposals))

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "scheduler_id": self.scheduler_id,
                "config": self.config.to_dict(),
                "targets": {key: value.to_dict() for key, value in self.proposals.items()}}

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


def validate_target_bindings(manifest: SerialSchedulerManifest,
                             bindings: Mapping[str, Mapping[str, str]]) -> None:
    """Bind policy proposals to target facts rederived by the serial owner."""
    if set(bindings) != set(manifest.proposals):
        raise SerialSchedulingRefused("scheduled targets differ from executable target roster")
    for selected_id, expected in bindings.items():
        if not isinstance(expected, Mapping) or set(expected) != {
                "target_revision", "alias_identity", "backend", "eligibility_ref"}:
            raise SerialSchedulingRefused("serial target binding shape is invalid")
        proposal = manifest.proposals[selected_id]
        if (proposal.target_revision != expected["target_revision"]
                or proposal.alias_identity != expected["alias_identity"]
                or proposal.backend != expected["backend"]
                or proposal.eligibility_ref != expected["eligibility_ref"]
                or not proposal.eligible or proposal.stage_class != "search"):
            raise SerialSchedulingRefused(
                f"scheduled proposal differs from enrolled target {selected_id}")


def select_target(manifest: SerialSchedulerManifest, state: scheduling.SchedulerState,
                  selected_ids: Sequence[str], *, now: float, stage_number: int,
                  scope_previews: Mapping[str, dict] | None = None,
                  validation_ids: frozenset[str] = frozenset(),
                  duration_forecasts: Mapping[str, dict] | None = None
                  ) -> tuple[scheduling.SchedulerState, scheduling.Selection, int]:
    if type(stage_number) is not int or stage_number < 0:
        raise SerialSchedulingRefused("serial stage number must be nonnegative")
    if scope_previews is not None and set(scope_previews) != set(selected_ids):
        raise SerialSchedulingRefused("CPU scope previews differ from available selected targets")
    if not validation_ids <= set(selected_ids):
        raise SerialSchedulingRefused("validation targets differ from available selected targets")
    indexed = []
    for index, selected_id in enumerate(selected_ids):
        proposal = manifest.proposals[selected_id]
        identity = {"manifest": manifest.digest, "selected_id": selected_id,
                    "stage_number": stage_number}
        if scope_previews is not None:
            from .cpu_screen import scoped_proposal
            preview = scope_previews[selected_id]
            proposal = scoped_proposal(proposal, preview)
            identity["cpu_scope"] = _digest(preview)
        if selected_id in validation_ids:
            proposal = replace(proposal, stage_class="validation",
                               reservation_kind="validation")
            identity["source_validation"] = True
        forecast = (duration_forecasts or {}).get(selected_id)
        if forecast is not None:
            # A serial-owner estimate, never a new bound, grant, weight or grade.
            # Another stage (e.g. source validation) must retain its own estimate.
            if forecast["stage_class"] == proposal.stage_class:
                duration = _number(forecast["estimated_duration_seconds"], "duration forecast")
                if not 0 < duration <= manifest.config.max_stage_seconds:
                    raise SerialSchedulingRefused("duration forecast is outside the original stage bound")
                proposal = replace(proposal, estimated_duration_seconds=duration)
                identity["duration_forecast"] = _digest(forecast)
        indexed.append((index, replace(proposal, proposal_id=_digest(identity), submitted_at=now)))
    proposals = tuple(proposal for _index, proposal in indexed)
    next_state, selection = scheduling.select_stage(
        manifest.config, state, proposals, now=now)
    if selection.status == "complete":
        return next_state, selection, -1
    if selection.status != "selected" or selection.proposal is None:
        raise SerialSchedulingRefused(
            f"scheduler did not select executable work: {selection.status}: "
            f"{'; '.join(selection.reasons)}")
    by_proposal = {proposal.proposal_id: index for index, proposal in indexed}
    return next_state, selection, by_proposal[selection.proposal.proposal_id]


def order_source_validations(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Order TOUCHED workload rows by the AKX cost/failure heuristic.

    ``p_fail`` is evidence supplied by the blast-radius producer. Shared
    machinery is deliberately assigned probability one. This helper does not
    invent a prior when that producer has not supplied one.
    """
    ranked: list[tuple[float, str]] = []
    seen: set[str] = set()
    for row in rows:
        _closed(row, {"selected_id", "cost_seconds", "p_fail",
                      "shared_machinery"}, "source validation priority")
        selected_id = row["selected_id"]
        if (not isinstance(selected_id, str) or not selected_id or "\0" in selected_id
                or selected_id in seen or type(row["shared_machinery"]) is not bool):
            raise SerialSchedulingRefused("source validation priority identity is invalid")
        cost = _number(row["cost_seconds"], "source validation cost")
        if cost <= 0:
            raise SerialSchedulingRefused("source validation cost must be positive")
        supplied = _number(row["p_fail"], "source validation failure prior")
        if not 0 < supplied <= 1:
            raise SerialSchedulingRefused("source validation failure prior must be in (0, 1]")
        probability = 1.0 if row["shared_machinery"] else supplied
        ranked.append((cost / probability, selected_id))
        seen.add(selected_id)
    ranked.sort(key=lambda item: (item[0], item[1]))
    return tuple(selected_id for _score, selected_id in ranked)


def cost_scope(*, binding, anchor, cor_anchor, runtime_recipe, geometry,
               preparation, proposal, state):
    """Compatibility for an operational whole-stage forecast, not scientific reuse.

    The caller supplies original continuation/input facts. No model reads, guessed
    initial source identity, cross-recipe statistics, or cross-scope gain ranking.
    """
    return _digest({"binding": binding, "anchor": anchor, "cor_anchor": cor_anchor,
        "runtime_recipe": runtime_recipe, "geometry": geometry, "preparation": preparation,
        "target_revision": proposal.target_revision, "alias_identity": proposal.alias_identity,
        "backend": proposal.backend, "stage_class": proposal.stage_class,
        "reservation_kind": proposal.reservation_kind, "claims": proposal.estimated_claims.to_dict(),
        "accounting_epoch": state.accounting_epoch, "capacity_digest": state.capacity_digest})


def _cost_samples(history, selected_id, scope_digest):
    if history is None:
        return []
    _closed(history, {"policy", "targets"}, "serial cost history")
    if history["policy"] != COST_FORECAST_POLICY or not isinstance(history["targets"], dict) \
            or len(history["targets"]) > 64:
        raise SerialSchedulingRefused("serial cost history policy/size differs")
    row = history["targets"].get(selected_id)
    if row is None:
        return []
    _closed(row, {"scope_digest", "samples"}, "serial cost target")
    if row["scope_digest"] != scope_digest:
        return []
    samples = row["samples"]
    if not isinstance(samples, list) or not 0 < len(samples) <= COST_SAMPLE_LIMIT:
        raise SerialSchedulingRefused("serial cost samples exceed their bounded window")
    ids = set()
    for sample in samples:
        _closed(sample, {"selection_digest", "held_seconds"}, "serial cost sample")
        digest = sample["selection_digest"]
        if not isinstance(digest, str) or len(digest) != 64 \
                or any(char not in "0123456789abcdef" for char in digest) or digest in ids \
                or _number(sample["held_seconds"], "original held duration") <= 0:
            raise SerialSchedulingRefused("serial cost sample identity/duration differs")
        ids.add(digest)
    return [dict(sample) for sample in samples]


def retain_cost_sample(history, selected_id, scope_digest, selection, receipts):
    """After NEW owning settlement only; keep at most eight samples/current target scope."""
    samples = _cost_samples(history, selected_id, scope_digest)
    cpu_segments = (receipts and all(item.schema == scheduling.RECEIPT_SCHEMA_V2
        and item.backend == "cpu" and not item.gpu_device_ids for item in receipts))
    # CPU v2 captures only actual native generations. The v1 envelope and GPU
    # device-held stage forecast retain their historical wall-span semantics.
    duration = (sum(item.ended_at - item.started_at for item in receipts) if cpu_segments
                else receipts[-1].ended_at - receipts[0].started_at)
    sample = {"selection_digest": selection.digest, "held_seconds": duration}
    if sample["held_seconds"] <= 0:
        raise SerialSchedulingRefused("original held duration must be positive")
    prior = next((row for row in samples if row["selection_digest"] == selection.digest), None)
    if prior is not None and prior != sample:
        raise SerialSchedulingRefused("original settled cost changed")
    if prior is None:
        samples.append(sample)
    targets = json.loads(json.dumps(history["targets"], allow_nan=False)) if history is not None else {}
    targets[selected_id] = {"scope_digest": scope_digest, "samples": samples[-COST_SAMPLE_LIMIT:]}
    return {"policy": COST_FORECAST_POLICY, "targets": targets}


def duration_forecast(history, selected_id, scope_digest, *, proposal, max_stage_seconds):
    samples = _cost_samples(history, selected_id, scope_digest)
    if not samples:
        return None
    durations = sorted(row["held_seconds"] for row in samples)
    # Nearest-rank empirical p75. This is a versioned scheduling heuristic, NOT a
    # confidence limit, future service guarantee, or measurement precision claim.
    duration = min(max_stage_seconds, durations[math.ceil(.75 * len(durations)) - 1])
    return {"policy": COST_FORECAST_POLICY, "scope_digest": scope_digest,
            "stage_class": proposal.stage_class, "estimated_duration_seconds": duration,
            "samples": samples}


def one_iteration_outcome(terminal: str, outcome_counts: Mapping[str, int]) -> str:
    if terminal in provider_breaker.STOP_TERMINALS:
        return "failed"
    if terminal != "complete" or not isinstance(outcome_counts, Mapping) \
            or len(outcome_counts) != 1:
        raise SerialSchedulingRefused("scheduled child lacks one exact terminal outcome")
    ((status, count),) = outcome_counts.items()
    if count != 1:
        raise SerialSchedulingRefused("scheduled child must cover exactly one research iteration")
    return _iteration_class(status)


def _iteration_class(status: str) -> str:
    if status in VALID_COMPARISONS:
        return "valid_comparison"
    if status == "abstained":
        # A planner/author feasibility abstention is a completed science turn,
        # but it supplies no measurement and is neither invalid nor a failure.
        return "abstained"
    if status in INVALID_OUTCOMES:
        return "invalid"
    if status in FAILED_OUTCOMES:
        return "failed"
    raise SerialSchedulingRefused(f"scheduled child outcome is unsupported: {status}")


#: Most severe first. A multi-iteration stage settles as its WORST iteration class, so
#: a failed or invalid iteration keeps the scheduler's duration-overrun fence armed
#: (fail closed); only when every iteration is a valid comparison or an abstention is
#: the stage exempt, and one valid comparison outranks abstentions (the seed ledger
#: counts a stage that measured something).
_STAGE_SEVERITY = ("failed", "invalid", "valid_comparison", "abstained")


def stage_outcome(terminal: str, outcome_counts: Mapping[str, int], iterations: int) -> str:
    """The scheduler outcome of ONE child that covered `iterations` research iterations.

    `iterations == 1` is exactly `one_iteration_outcome` (the historical contract,
    unchanged). A multi-iteration child (a pooled `--batch-iterations N` stage; see
    `serial_run._scheduled_batch_refusal`) must be a complete child whose counts cover
    exactly its finite batch; a stopped child is `failed`, as for one iteration."""
    if type(iterations) is not int or iterations < 1:
        raise SerialSchedulingRefused("scheduled child iteration count is invalid")
    if iterations == 1:
        return one_iteration_outcome(terminal, outcome_counts)
    if terminal in provider_breaker.STOP_TERMINALS:
        return "failed"
    if (terminal != "complete" or not isinstance(outcome_counts, Mapping) or not outcome_counts
            or any(not isinstance(key, str) or type(value) is not int or value < 1
                   for key, value in outcome_counts.items())
            or sum(outcome_counts.values()) != iterations):
        raise SerialSchedulingRefused(
            "scheduled child outcome counts do not cover its finite batch")
    classes = {_iteration_class(status) for status in outcome_counts}
    return next(item for item in _STAGE_SEVERITY if item in classes)


def _closed(value: Any, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise SerialSchedulingRefused(f"{label} shape is invalid")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise SerialSchedulingRefused(f"{label} must be a finite number")
    return float(value)


_COMPONENT_FIELDS = frozenset({"context_id", "domain", "ownership_generation",
    "allocation_generation", "started_at", "ended_at", "device_id",
    "physical_claim_ids", "physical_region_fraction", "gpu_device_ids",
    "memory_reservation_bytes", "affinity_cores", "open", "close", "released"})


def _gpu_quiet_claim(value: Any, domain: Mapping[str, Any]) -> str:
    """The physical claim ID of a launcher-held gpu-quiet EXCLUSIVE hold spanning a
    GPU-only device interval (`claim.observe_gpu_quiet` at device open and close).

    Same lock file, same single owner (pid and start ticks), exclusive, and this
    process or its ancestor at both ends; otherwise the interval has no host receipt.
    """
    quiet = _closed(value, {"open", "close"}, "held gpu-quiet")
    rows = []
    for name in ("open", "close"):
        row = _closed(quiet[name], {"path", "device", "inode", "path_unchanged", "owners",
                                    "error"}, f"held gpu-quiet {name}")
        owners = row["owners"]
        owner = (_closed(owners[0], {"pid", "start_ticks", "mode", "relation", "kernel_row"},
                         f"held gpu-quiet {name} owner")
                 if isinstance(owners, list) and len(owners) == 1 else None)
        if row["error"] is not None or row["path_unchanged"] is not True or owner is None \
                or owner["mode"] != "exclusive" or owner["relation"] not in {"self", "ancestor"} \
                or type(owner["pid"]) is not int or type(owner["start_ticks"]) is not int \
                or type(row["device"]) is not int or type(row["inode"]) is not int \
                or not isinstance(row["path"], str) or not row["path"]:
            raise SerialSchedulingRefused(
                "GPU-only held interval lacks a continuous gpu-quiet EXCLUSIVE hold")
        rows.append((row["path"], row["device"], row["inode"], owner["pid"],
                     owner["start_ticks"]))
    if rows[0] != rows[1]:
        raise SerialSchedulingRefused("held gpu-quiet owner or lock identity changed")
    return f"{domain['boot_id']}:flock:{rows[0][1]}:{rows[0][2]}"


def _component(value: Any, *, cpu_generations=False) -> dict[str, Any]:
    fields = set(_COMPONENT_FIELDS) | ({"gpu_quiet"} if isinstance(value, Mapping)
                                       and "gpu_quiet" in value else set())
    row = _closed(value, fields, "held component")
    domain = _closed(row["domain"], {"kind", "clock", "pid", "boot_id",
        "process_start_ticks", "error"}, "held component domain")
    if domain["kind"] != "direct_loop" or domain["clock"] != "monotonic" \
            or domain["error"] is not None or type(domain["pid"]) is not int \
            or type(domain["process_start_ticks"]) is not int \
            or not isinstance(domain["boot_id"], str) or not domain["boot_id"]:
        raise SerialSchedulingRefused("held component domain is unavailable")
    observations = []
    for observation_name in ("open", "close"):
        observation = _closed(row[observation_name], {"observed_at", "started_monotonic_s",
            "ended_monotonic_s", "owner_pid", "locks", "error", "status"},
            f"held component {observation_name}")
        if observation["status"] != "held" or observation["error"] is not None \
                or observation["owner_pid"] != domain["pid"] \
                or not isinstance(observation["locks"], list) or not observation["locks"]:
            raise SerialSchedulingRefused("held component lacks exact same-owner observations")
        for lock in observation["locks"]:
            lock = _closed(lock, {"path", "device", "inode", "path_unchanged", "owners",
                                  "same_holder"}, "held component lock")
            owner = (_closed(lock["owners"][0], {"pid", "kernel_row"},
                             "held component lock owner")
                     if isinstance(lock["owners"], list) and len(lock["owners"]) == 1
                     else {})
            if lock["path_unchanged"] is not True or lock["same_holder"] is not True \
                    or not isinstance(lock["owners"], list) or len(lock["owners"]) != 1 \
                    or owner.get("pid") != domain["pid"]:
                raise SerialSchedulingRefused("held component lock was not continuously owned")
        observations.append(observation)
    start = _number(row["started_at"], "held component start")
    end = _number(row["ended_at"], "held component end")
    generation = row["ownership_generation"]
    original_generation = (type(generation) is int and generation >= 1
                           if cpu_generations and row["device_id"] == "cpu" else generation == 1)
    if end <= start or row["released"] is not True \
            or not original_generation or row["allocation_generation"] != 1:
        raise SerialSchedulingRefused("held component interval/release is invalid")
    for name in ("physical_claim_ids", "gpu_device_ids", "affinity_cores"):
        if not isinstance(row[name], list) or not all(
                isinstance(item, str) and item for item in row[name]):
            raise SerialSchedulingRefused(f"held component {name} is invalid")
    opened = [(item["path"], item["device"], item["inode"])
              for item in observations[0]["locks"]]
    closed = [(item["path"], item["device"], item["inode"])
              for item in observations[1]["locks"]]
    expected_claims = [f"{domain['boot_id']}:flock:{item[1]}:{item[2]}" for item in opened]
    expected_context = _digest({"domain": dict(domain), "started_at": start,
                                "locks": observations[0]["locks"]})
    if opened != closed or row["physical_claim_ids"] != expected_claims \
            or row["context_id"] != expected_context:
        raise SerialSchedulingRefused("held component original lock identity differs")
    fraction = _number(row["physical_region_fraction"], "held physical fraction")
    if not 0 <= fraction <= 1 or type(row["memory_reservation_bytes"]) is not int \
            or row["memory_reservation_bytes"] < 0:
        raise SerialSchedulingRefused("held component resource vector is invalid")
    if "gpu_quiet" in row:
        if row["device_id"] == "cpu":
            raise SerialSchedulingRefused("a CPU held component carries no gpu-quiet receipt")
        row = dict(row, gpu_quiet_claim_id=_gpu_quiet_claim(row["gpu_quiet"], domain))
    return dict(row, started_at=start, ended_at=end, physical_region_fraction=fraction)


def _held_bundle(batch_dir: Path, reference: Mapping[str, Any], *,
                 selection: scheduling.Selection, target: Mapping[str, Any]):
    """Reopen the exact sealed original bundle and validate its identity."""
    reference = _closed(reference, {"schema", "selection_digest", "evidence"},
                        "held reference")
    if reference["schema"] != REFERENCE_SCHEMA \
            or reference["selection_digest"] != selection.digest:
        raise SerialSchedulingRefused("held reference belongs to another selection")
    artifact = _closed(reference["evidence"], {"locator", "sha256", "verified"},
                       "held artifact reference")
    if artifact["verified"] is not True:
        raise SerialSchedulingRefused("held artifact reference is not verified")
    from .measurement_capture import ArtifactStore, _plain
    store = ArtifactStore(Path(batch_dir).resolve() / "held-claim-artifacts")
    try:
        body = _plain(store.read(artifact["locator"], artifact["sha256"]))
    finally:
        store.close()
    phase_mode = body.get("schema") == INTERVAL_SCHEMA_V2
    body = _closed(body, {"schema", "selection", "selection_digest", "target", "components"}
                   | ({"phases"} if phase_mode else set())
                   | ({"stage_elapsed"} if phase_mode and "stage_elapsed" in body else set()),
                   "held interval bundle")
    if body["schema"] not in {INTERVAL_SCHEMA, INTERVAL_SCHEMA_V2} or body["selection_digest"] != selection.digest \
            or body["selection"] != selection.to_dict() or body["target"] != dict(target):
        raise SerialSchedulingRefused("held interval bundle identity differs")
    if not isinstance(body["components"], list) \
            or not 1 <= len(body["components"]) <= (4096 if phase_mode else 2):
        raise SerialSchedulingRefused("held interval bundle component count is invalid")
    components = tuple(_component(item, cpu_generations=phase_mode) for item in body["components"])
    proposal = selection.proposal
    if proposal is None:
        raise SerialSchedulingRefused("held interval selection has no proposal")
    return body, components, proposal, phase_mode


def _cpu_stage_elapsed(body, components):
    if "stage_elapsed" not in body:
        raise SerialSchedulingRefused("CPU v2 lacks original completed stage wall boundary")
    try:
        elapsed = scheduling.validate_cpu_stage_elapsed(body["stage_elapsed"])
    except scheduling.SchedulingRefused as exc:
        raise SerialSchedulingRefused(str(exc)) from exc
    if elapsed["domain"] != components[0]["domain"] or any(
            not elapsed["started_at"] <= row["started_at"] < row["ended_at"] <= elapsed["ended_at"]
            for row in components):
        raise SerialSchedulingRefused("CPU original stage domain or bounds differ")
    return elapsed


def reopen_cpu_stage_elapsed(batch_dir, reference, *, selection, target):
    """Read the SAME sealed original bundle; this scope warrants elapsed time only."""
    body, components, proposal, phase_mode = _held_bundle(
        batch_dir, reference, selection=selection, target=target)
    if not phase_mode or not all(row["device_id"] == "cpu" for row in components):
        raise SerialSchedulingRefused("CPU stage elapsed boundary requires CPU v2 components")
    if body["phases"] != []:
        raise SerialSchedulingRefused("CPU native generations carry no GPU local phases")
    elapsed = _cpu_stage_elapsed(body, components)
    _cpu_segment_receipts(components, proposal, selection, elapsed)
    return elapsed


def reopen_held_receipts(batch_dir: Path, reference: Mapping[str, Any], *,
                         selection: scheduling.Selection, target: Mapping[str, Any]
                         ) -> tuple[scheduling.HeldClaimReceipt, ...]:
    """Reopen original direct-owner intervals and partition one selected stage."""
    body, components, proposal, phase_mode = _held_bundle(
        batch_dir, reference, selection=selection, target=target)
    cpu = [item for item in components if item["device_id"] == "cpu"]
    gpu = [item for item in components if item["device_id"] != "cpu"]
    if phase_mode:
        if cpu and not gpu:
            if body["phases"] != []:
                raise SerialSchedulingRefused("CPU native generations carry no GPU local phases")
            return _cpu_segment_receipts(cpu, proposal, selection, _cpu_stage_elapsed(body, cpu))
        if "stage_elapsed" in body or cpu or len(gpu) != 1 or "gpu_quiet_claim_id" in gpu[0]:
            raise SerialSchedulingRefused("phase intervals need one original device-only owner")
        return _gpu_phase_receipts(gpu[0], body["phases"], proposal, selection)
    if not cpu and len(gpu) == 1:
        return _gpu_only_receipts(gpu[0], proposal, selection)
    if len(cpu) != 1 or len(gpu) > 1:
        raise SerialSchedulingRefused("held intervals lack one original CPU context")
    if any("gpu_quiet_claim_id" in item for item in components):
        raise SerialSchedulingRefused(
            "a gpu-quiet receipt belongs only to a GPU-only held interval")
    host = cpu[0]
    segments: list[tuple[float, float, tuple[str, ...], tuple[str, ...], float,
                        tuple[str, ...], int]] = []
    if gpu:
        device = gpu[0]
        if proposal.backend != "gpu" or tuple(device["gpu_device_ids"]) \
                != proposal.estimated_claims.gpu_devices:
            raise SerialSchedulingRefused("held GPU identity differs from selected resources")
        if not (host["started_at"] <= device["started_at"] < device["ended_at"]
                <= host["ended_at"]):
            raise SerialSchedulingRefused("GPU interval is outside its original host claim")
        if host["started_at"] < device["started_at"]:
            segments.append((host["started_at"], device["started_at"],
                tuple(host["physical_claim_ids"]), (), host["physical_region_fraction"],
                tuple(host["affinity_cores"]), host["memory_reservation_bytes"]))
        segments.append((device["started_at"], device["ended_at"],
            tuple(host["physical_claim_ids"] + device["physical_claim_ids"]),
            tuple(device["gpu_device_ids"]), host["physical_region_fraction"],
            tuple(host["affinity_cores"]),
            max(host["memory_reservation_bytes"], device["memory_reservation_bytes"])))
        if device["ended_at"] < host["ended_at"]:
            segments.append((device["ended_at"], host["ended_at"],
                tuple(host["physical_claim_ids"]), (), host["physical_region_fraction"],
                tuple(host["affinity_cores"]), host["memory_reservation_bytes"]))
    else:
        if proposal.backend != "cpu" or proposal.estimated_claims.gpu_devices:
            raise SerialSchedulingRefused("held CPU identity differs from selected resources")
        segments.append((host["started_at"], host["ended_at"],
            tuple(host["physical_claim_ids"]), (), host["physical_region_fraction"],
            tuple(host["affinity_cores"]), host["memory_reservation_bytes"]))
    if host["physical_region_fraction"] != proposal.estimated_claims.physical_region_fraction \
            or any(item["memory_reservation_bytes"]
                   != proposal.estimated_claims.memory_reservation_bytes for item in components):
        raise SerialSchedulingRefused("held resources differ from selected resource vector")
    context_ids = [item["context_id"] for item in components]
    return tuple(scheduling.HeldClaimReceipt(
        receipt_id=_digest({"selection_digest": selection.digest,
                            "context_ids": context_ids, "segment": index}),
        proposal_id=proposal.proposal_id, backend=proposal.backend,
        stage_class=proposal.stage_class, started_at=start, ended_at=end,
        ownership_generation=1, allocation_generation=1,
        physical_claim_ids=physical, physical_region_fraction=fraction,
        gpu_device_ids=devices, memory_reservation_bytes=memory,
        affinity_cores=affinity, beneficiary_shares={proposal.proposal_id: 1.0})
        for index, (start, end, physical, devices, fraction, affinity, memory)
        in enumerate(segments))


def _cpu_segment_receipts(components, proposal, selection, stage_elapsed):
    """Settle only completed original native CPU generations; yielded gaps own nothing."""
    if proposal.backend != "cpu" or proposal.estimated_claims.gpu_devices:
        raise SerialSchedulingRefused("CPU native segments require a CPU selection")
    first = components[0]
    previous_end = None
    context_ids = set()
    receipts = []
    for generation, component in enumerate(components, 1):
        if component["ownership_generation"] != generation \
                or type(component["ownership_generation"]) is not int \
                or type(component["allocation_generation"]) is not int \
                or component["allocation_generation"] != 1:
            raise SerialSchedulingRefused("CPU original native generations are not sequential")
        if component["gpu_device_ids"] or component["physical_region_fraction"] <= 0 \
                or component["physical_region_fraction"] != proposal.estimated_claims.physical_region_fraction \
                or component["memory_reservation_bytes"] != proposal.estimated_claims.memory_reservation_bytes:
            raise SerialSchedulingRefused("CPU native generation resource ownership differs")
        if component["domain"] != first["domain"] \
                or component["physical_claim_ids"] != first["physical_claim_ids"] \
                or component["affinity_cores"] != first["affinity_cores"]:
            raise SerialSchedulingRefused("CPU native generation original owner/allocation differs")
        if component["context_id"] in context_ids \
                or (previous_end is not None and component["started_at"] < previous_end):
            raise SerialSchedulingRefused("CPU native generations repeat or overlap")
        context_ids.add(component["context_id"])
        previous_end = component["ended_at"]
        receipts.append(scheduling.HeldClaimReceipt(
            schema=scheduling.RECEIPT_SCHEMA_V2,
            receipt_id="direct-cpu-generation:" + scheduling.digest(stage_elapsed) + ":"
                + _digest({"selection": selection.digest,
                "generation": generation, "context": component["context_id"]}),
            proposal_id=proposal.proposal_id,
            backend="cpu", stage_class=proposal.stage_class,
            ownership_generation=generation, allocation_generation=1,
            physical_claim_ids=tuple(component["physical_claim_ids"]),
            physical_region_fraction=component["physical_region_fraction"], gpu_device_ids=(),
            memory_reservation_bytes=component["memory_reservation_bytes"],
            started_at=component["started_at"], ended_at=component["ended_at"],
            affinity_cores=tuple(component["affinity_cores"]),
            beneficiary_shares={proposal.proposal_id: 1.0}))
    return tuple(receipts)


def _gpu_phase_receipts(device, phases, proposal, selection):
    """Partition real device ownership at local owner boundaries; charge no gaps
    as CPU or quiet ownership. Predictions are not actual held fractions."""
    if proposal.backend != "gpu" or tuple(device["gpu_device_ids"]) \
            != proposal.estimated_claims.gpu_devices or device["physical_region_fraction"] != 0.:
        raise SerialSchedulingRefused("phase device differs from selected GPU resources")
    if device["memory_reservation_bytes"] != proposal.estimated_claims.memory_reservation_bytes:
        raise SerialSchedulingRefused("phase device memory differs from selected resources")
    if not isinstance(phases, list) or len(phases) > 4096:
        raise SerialSchedulingRefused("local phase count is invalid")
    local = []
    for item in phases:
        item = _closed(item, {"kind", "component"}, "local phase")
        component = _component(item["component"])
        if item["kind"] not in {"build", "gpu_compute"}:
            raise SerialSchedulingRefused("local phase kind is unsupported")
        cpu = item["kind"] == "build"
        if component["device_id"] != ("cpu" if cpu else "gpu_quiet") \
                or component["gpu_device_ids"] or "gpu_quiet_claim_id" in component \
                or (component["physical_region_fraction"] <= 0 if cpu
                    else component["physical_region_fraction"] != 0) \
                or component["memory_reservation_bytes"] != 0 \
                or component["domain"]["boot_id"] != device["domain"]["boot_id"] \
                or not (device["started_at"] <= component["started_at"]
                        < component["ended_at"] <= device["ended_at"]):
            raise SerialSchedulingRefused("local phase resources or bounds differ")
        local.append(component)
    local.sort(key=lambda row: row["started_at"])
    if len({row["context_id"] for row in local}) != len(local) \
            or any(b["started_at"] < a["ended_at"] for a, b in zip(local, local[1:])):
        raise SerialSchedulingRefused("duplicate or overlapping local phase owners")
    cuts = sorted({device["started_at"], device["ended_at"],
                   *(t for row in local for t in (row["started_at"], row["ended_at"]))})
    result = []
    for start, end in zip(cuts, cuts[1:]):
        phase = next((row for row in local if row["started_at"] <= start
                      and end <= row["ended_at"]), None)
        contexts = [device["context_id"]] + ([phase["context_id"]] if phase else [])
        result.append(scheduling.HeldClaimReceipt(
            schema=scheduling.RECEIPT_SCHEMA_V2,
            receipt_id=_digest({"selection_digest": selection.digest,
                               "context_ids": contexts, "start": start, "end": end}),
            proposal_id=proposal.proposal_id, backend=proposal.backend,
            stage_class=proposal.stage_class, started_at=start, ended_at=end,
            ownership_generation=1, allocation_generation=1,
            physical_claim_ids=tuple(device["physical_claim_ids"]
                                     + (phase["physical_claim_ids"] if phase else [])),
            physical_region_fraction=phase["physical_region_fraction"] if phase else 0.,
            gpu_device_ids=tuple(device["gpu_device_ids"]),
            memory_reservation_bytes=device["memory_reservation_bytes"],
            affinity_cores=tuple(phase["affinity_cores"] if phase else []),
            beneficiary_shares={proposal.proposal_id: 1.}))
    return tuple(result)


def _gpu_only_receipts(device: Mapping[str, Any], proposal: Any,
                       selection: scheduling.Selection
                       ) -> tuple[scheduling.HeldClaimReceipt, ...]:
    """One receipt for a GPU run that held NO CPU region (`--gpu-cpu-region-claim off`).

    Its resources are the mi210_0 device flock plus the launcher's gpu-quiet EXCLUSIVE
    hold across the whole device interval. Every CPU-lane measurement takes gpu-quiet
    SHARED with its regions, so that hold excludes all CPU measurement host-wide; the
    host share is therefore the selected proposal's own estimate, never a smaller
    invented fraction. Without the gpu-quiet evidence the interval is refused.
    """
    if proposal.backend != "gpu" or tuple(device["gpu_device_ids"]) \
            != proposal.estimated_claims.gpu_devices:
        raise SerialSchedulingRefused("held GPU identity differs from selected resources")
    if "gpu_quiet_claim_id" not in device:
        raise SerialSchedulingRefused(
            "GPU-only held interval lacks a continuous gpu-quiet EXCLUSIVE hold")
    if device["physical_region_fraction"] != 0.0:
        raise SerialSchedulingRefused("GPU-only held interval claims a CPU region it never held")
    if device["memory_reservation_bytes"] != proposal.estimated_claims.memory_reservation_bytes:
        raise SerialSchedulingRefused("held resources differ from selected resource vector")
    fraction = proposal.estimated_claims.physical_region_fraction
    if fraction <= 0:
        raise SerialSchedulingRefused("selected GPU proposal carries no host share")
    return (scheduling.HeldClaimReceipt(
        receipt_id=_digest({"selection_digest": selection.digest,
                            "context_ids": [device["context_id"]], "segment": 0}),
        proposal_id=proposal.proposal_id, backend=proposal.backend,
        stage_class=proposal.stage_class, started_at=device["started_at"],
        ended_at=device["ended_at"], ownership_generation=1, allocation_generation=1,
        physical_claim_ids=tuple(device["physical_claim_ids"]
                                 + [device["gpu_quiet_claim_id"]]),
        physical_region_fraction=fraction, gpu_device_ids=tuple(device["gpu_device_ids"]),
        memory_reservation_bytes=device["memory_reservation_bytes"],
        affinity_cores=tuple(device["affinity_cores"]),
        beneficiary_shares={proposal.proposal_id: 1.0}),)


__all__ = [
    "MANIFEST_SCHEMA", "SerialSchedulerManifest", "SerialSchedulingRefused",
    "one_iteration_outcome", "reopen_held_receipts", "select_target",
    "stage_outcome", "validate_target_bindings",
]
