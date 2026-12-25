"""Shared unified worker test fixtures."""
from __future__ import annotations

import hashlib
import json
import os

from .. import schemas
from ..loop import experiment_plan as ep
from ..loop import planned_serving as ps
from ..loop import scheduling
from ..loop import unified_planner as up
from ..loop import unified_worker as uw
from ..loop import worker_lifecycle as wl
from . import experiment_plan_fixtures as _experiment_plan
from . import unified_planner_fixtures as fixtures


def _measure(template, build_dir, port, **kwargs):
    prompt_id, body = kwargs["frozen_requests"][0]
    kwargs["observation"].append({
        "schema": "epyc.autokernel.serving_observation.v1", "process_pid": os.getpid(),
        "requests": [{"phase": "measurement", "slot_index": 0,
            "prompt_id": prompt_id, "request_sha256": hashlib.sha256(body).hexdigest(),
            "predicted_n": template.n_predict, "predicted_per_second": 10.0,
            "terminal": True, "error": None}],
        "residency": {"status": "mocked"}, "teardown": "terminated", "failure": None})
    return 10.0


def _prompt(template):
    body = {"prompt": "one frozen prompt", "n_predict": template.n_predict,
            "temperature": template.temperature, "top_p": template.top_p,
            "top_k": template.top_k, "cache_prompt": False}
    request = {"prompt_id": "p1", **body,
               "request_digest": hashlib.sha256(json.dumps(
                   body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    manifest = {"schema": ps.PROMPT_SCHEMA, "version": "worker-test-v1",
                "prompts": [request]}
    return ps.FrozenPromptManifest.from_dict(
        {**manifest, "digest": schemas.content_hash(manifest)})


def _prepared(tmp_path, *, backend="cpu", continuation_allowed=False):
    anchor = fixtures.canonical_recipe(backend=backend)
    campaign = fixtures.campaign_for_recipe(anchor, campaign_id="camp-1")
    target = campaign.targets[0]
    target_digest = up._target_digest(target)
    anchors = fixtures.prepared(
        campaign, {target_digest: fixtures.runtime_anchor(target, anchor, tmp_path)})
    pair = up.enumerate_runtime_dimensions(
        anchors.recipes[target_digest], [fixtures.dimension()])[0]
    raw = _experiment_plan.plan_dict(n=1, instrument="serving", unit="process")
    raw.update(campaign_id="camp-1", target_revision=target_digest,
               metric="aggregate_tok_s", changed_factors=["threads"],
               required_witnesses=["native-capture-v1"],
               continuation_allowed=continuation_allowed)
    for unit in raw["expected_units"]:
        unit["expected_prompt_ids"] = ["p1"]
    raw["anchor_identity"] = ps.arm_identity(pair.anchor.template, pair.anchor)
    raw["candidate_identity"] = ps.arm_identity(pair.candidate.template, pair.candidate)
    plan = ep.ExperimentPlan.from_dict(raw)

    # Construct one already-selected advisory dispatch without invoking mutable planner state.
    claim = fixtures.claim(backend, pair=pair, target=target)
    claim_row = claim.to_dict()
    claim_row["control_identity"] = uw._plain(up.serving_arm_identity(pair.anchor))
    claim_row["intervention_identity"] = uw._plain(
        up.serving_arm_identity(pair.candidate))
    claim = fixtures.evidence.ClaimKey.from_dict(claim_row)
    proposal = up.UnifiedProposal.from_dict({
        "schema": up.PROPOSAL_SCHEMA, "proposal_id": "worker-runtime",
        "target_revision_digest": target_digest, "backend": backend,
        "parent_identity": {"target_ids": list(target.target_ids)},
        "control_identity": uw._plain(up.serving_arm_identity(pair.anchor)),
        "intervention_identity": uw._plain(up.serving_arm_identity(pair.candidate)),
        "kind": "runtime_recipe", "mechanism_id": "threads", "estimand": "level",
        "metric": "aggregate_tok_s", "metric_direction": "higher",
        "effect_question": uw._plain(claim.effect_question), "changed_factors": ["threads"],
        "instrument": "serving", "unit": "process",
        "required_witnesses": ["native-capture-v1"], "stage_class": "search",
        "estimated_duration_seconds": 10.0, "experiment_plan_digest": plan.digest,
        "native_artifact_sink_ref": "native:capture", "runtime_pair": pair.to_dict(),
        "claim_key": claim.to_dict(), "evidence_snapshot": {"epoch": "worker-test"}})
    vector = scheduling.ResourceVector(
        1.0, ("ROCm0",) if backend == "gpu" else (), 0)
    stage = scheduling.StageProposal(
        proposal.proposal_id, 1.0, backend, target_digest, "worker-alias", None, False,
        None, "search", 10.0, vector, True, "worker-test", None, True, (), False)
    selection = scheduling.Selection(
        "selected", (), stage, "coverage", 0, 1, "worker-scheduler", "1" * 64,
        1, vector.digest, stage.digest, 0.0, 0.0)
    intent = {"schema": up.INTENT_SCHEMA, "status": "ready_comparison",
        "proposal_digest": proposal.digest, "stage_proposal_digest": stage.digest,
        "experiment_plan_digest": plan.digest, "claim_key": claim.to_dict(),
        "effect_question": uw._plain(claim.effect_question),
        "arm_scalars_are_gain_evidence": False}
    dispatch = up.DispatchRequest(
        selection.to_dict(), proposal.to_dict(), intent).to_dict()

    base = {"campaign_id": "camp-1", "config_digest": "c" * 64,
        "supervisor_id": "supervisor-1", "supervisor_incarnation": 2,
        "config_generation": 3, "instrument_id": "planned-serving/v1",
        "protocol_id": plan.protocol_ref, "protocol_status": plan.protocol_status,
        "source_identities": {
            "anchor": {"source_revision": "a" * 40,
                       "model_sha256": pair.anchor.model.sha256,
                       "build_sha256": pair.anchor.executable.sha256,
                       "recipe_hash": pair.anchor.template.recipe_hash},
            "candidate": {"source_revision": "b" * 40,
                          "model_sha256": pair.candidate.model.sha256,
                          "build_sha256": pair.candidate.executable.sha256,
                          "recipe_hash": pair.candidate.template.recipe_hash}}}
    body = {"schema": uw.PREPARED_SCHEMA, "dispatch": dispatch,
            "plan": plan.to_dict(), "prompt_manifest": _prompt(pair.anchor.template).to_dict(),
            "runtime_pair": proposal.to_dict()["runtime_pair"], "capture_context_base": base,
            "artifact_root": str(tmp_path / "artifacts"), "previous": None,
            "max_stage_seconds": 30.0, "teardown_seconds": 2.0}
    return uw.PreparedPlannedServingStage.from_dict(
        {**body, "prepared_digest": uw._digest(body)})


def _start(prepared, *, lineage="lineage-1"):
    process = wl.process_identity(os.getpid())
    body = {"schema": uw.START_SCHEMA, "nonce": "nonce-0123456789abcdef",
        "request_id": "request-1",
        "prepared_digest": prepared.prepared_digest, "plan_digest": prepared.plan.digest,
        "lineage_id": lineage, "stage_id": "stage-1",
        "campaign_id": "camp-1", "config_digest": "c" * 64,
        "config_generation": 3, "supervisor_id": "supervisor-1",
        "supervisor_incarnation": 2, "worker_id": "worker-1", "worker_generation": 7,
        "grant_id": "grant-1", "grant_generation": 4,
        "container_id": "epyc-autokernel-test", "child_process": process.to_dict(),
        "cgroup_identity": {"path": "/mock/cgroup", "dev": 1, "ino": 2,
                            "uid": os.getuid(), "nlink": 1, "mode": 0o40700},
        "clock_domain": "test-monotonic", "provider_deadline": 20.0, "sequence": 0}
    return uw.WorkerStart.from_dict({**body, "start_digest": uw._digest(body)})


class Authority:
    def __init__(self, *, stop_at=None):
        self.stop_at = stop_at
        self.units = []

    def admit(self, *, sequence, plan_digest, unit, prior_completion_digest):
        self.units.append((sequence, unit.unit_id, prior_completion_digest))
        allowed = sequence != self.stop_at
        return uw.UnitPermit(sequence, unit.unit_id, unit.process_id,
            f"fence-{sequence}", 10.0, "grant-1", 4,
            "epyc-autokernel-test", allowed, "paused by parent" if not allowed else "held")

    def complete(self, *, sequence, fence, observation, native_observation=None):
        if native_observation is not None:
            assert set(native_observation) == {"locator", "sha256", "verified"}
        return ps.StageCompletion(fence.fence_id, True, {
            name: ep.Witness("pass", f"{name}:{sequence}") for name in
            ("native-capture-v1", "identity", "teardown", "contention", "placement",
             "residency")}, "clean", None)

    def verify_continuation(self, raw, plan, prompts, previous_lineage_id):
        return True
