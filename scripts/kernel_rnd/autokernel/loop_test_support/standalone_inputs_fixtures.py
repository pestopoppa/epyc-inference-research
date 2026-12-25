"""Standalone startup documents and provider bindings."""

from __future__ import annotations

import copy
import json

from ..loop import scheduling, scoped_evidence, unified_driver, worker_lifecycle
from ..loop import standalone_inputs as inputs
from . import driver_execution_fixtures as _driver_execution
from . import unified_driver_fixtures as _unified_driver
from . import unified_planner_fixtures as _unified_planner

from dataclasses import replace
from pathlib import Path
from ..loop import experiment_plan, lifecycle_observation as lo
from ..loop import native_model_preparation as nmp
from ..loop import native_scientific_witness as nsw
from ..loop import planned_serving
from ..loop import unified_planner
from ..loop import worker_lifecycle as wl
from . import feed_runtime_fixtures as _feed_runtime


def _verifier(rule="fixture-rule"):
    return inputs.EvidenceVerifierBinding(
        scope_verifier=lambda *_args: True,
        use_verifier=lambda *_args: True,
        result_verifier=lambda *_args: True,
        support_rule_identity=rule,
    )


class FullHeldProvider(_driver_execution.HeldProvider):
    def inspect(self, grant, container_id, deadline):
        del grant, container_id, deadline
        return worker_lifecycle.RecoveryInspection(
            "absent_released", None, "fixture proves absence")

    def describe_active_observation_claim(self, **_request):
        return {"fixture": "not exercised by the v1 prepared-stage path"}


def _document(tmp_path):
    seed, engine, resolved, target, target_digest = _unified_driver.runtime_driver(git_source=True)
    resolved_path = tmp_path / "resolved.json"
    resolved_path.write_text(json.dumps(resolved.to_dict()))
    config = {
        "schema": unified_driver.CONFIG_SCHEMA,
        "resolved_campaign_path": str(resolved_path.resolve()),
        "store_path": str((tmp_path / "store").resolve()),
        "scheduler_config": None,
        "scheduler_state": None,
        "runtime_anchors": {
            target_digest: _unified_planner.runtime_anchor(target, _unified_planner.canonical_recipe(), tmp_path)},
        "runtime_dimensions": {
            key: [item.to_dict() for item in value]
            for key, value in seed.runtime_dimensions.items()},
        "profiles": {key: value.to_dict() for key, value in seed.profiles.items()},
        "experiment_plans": {
            key: value.to_dict() for key, value in seed.experiment_plans.items()},
        "profile_requests": {
            key: value.to_dict() for key, value in seed.profile_requests.items()},
        "execution_inputs": {
            key: value.to_dict() for key, value in seed.execution_inputs.items()},
        "native_artifact_sink_ref": seed.sink_ref,
        "config_generation": 1,
    }
    body = {
        "schema": inputs.MANIFEST_SCHEMA,
        "driver_config": config,
        "evidence_index": seed.evidence.to_dict(),
        "actor_identities": {"source": {"build": "1" * 64}},
        "lifecycle_provider_id": "fixture-lifecycle",
        "readiness_provider_id": "fixture-readiness",
        "evidence_verifier_id": "fixture-evidence",
    }
    scheduler_config = scheduling.SchedulerConfig.from_dict(
        engine.config.to_dict() | {"config_id": resolved.campaign_id})
    body["driver_config"]["scheduler_config"] = scheduler_config.to_dict()
    body["driver_config"]["scheduler_state"] = scheduling.initial_state(
        scheduler_config, resolved.campaign_id).to_dict()
    body["evidence_index"] = scoped_evidence.EvidenceIndex(
        (), current_epoch="fixture", support_rule_identity="fixture-rule").to_dict()
    return body | {"manifest_digest": inputs._digest(body)}


def _management_document(tmp_path):
    document = copy.deepcopy(_document(tmp_path))
    for profile in document["driver_config"]["profiles"].values():
        profile["opportunities"] = []
    document["driver_config"]["runtime_dimensions"] = {}
    document["driver_config"]["experiment_plans"] = {}
    document["driver_config"]["execution_inputs"] = {}
    document["manifest_digest"] = inputs._digest({
        key: value for key, value in document.items() if key != "manifest_digest"})
    return document


def _budgets():
    return {"max_samples": 64, "max_pending_markers": 64, "max_processes": 8,
            "max_read_bytes": 1 << 20, "max_proc_entries": 128,
            "max_retained_bytes": 1 << 20, "max_map_entries": 128,
            "max_fd_entries": 128, "max_cpu_ids": 256, "max_numa_rows": 128,
            "max_dso_entries": 32, "phase_ack_timeout_s": 0.5,
            "join_timeout_s": 0.5, "max_probe_duration_s": 0.5}


def native_document(tmp_path: Path, *, window=None, selection=None):
    old = _document(tmp_path)
    cfg = replace(_feed_runtime.config(tmp_path),
                  source_root=old["driver_config"]["store_path"] + "/journal")
    old.pop("evidence_index")
    old.pop("evidence_verifier_id")
    old.update(schema=inputs.FEED_MANIFEST_SCHEMA, evidence_feed=cfg.to_dict())
    old["manifest_digest"] = inputs._digest({
        key: value for key, value in old.items() if key != "manifest_digest"})
    parsed = inputs.materialize(inputs.StartupManifest.from_dict(old))
    root = Path(old["driver_config"]["store_path"]) / "unified-native-artifacts"
    selection = selection or {"schema": inputs.SCIENTIFIC_SELECTION_SCHEMA,
                 "correctness": {"adapter_id": nsw.ADAPTER_ID, "max_units": 8},
                 "purpose": None, "contention": None, "residency": None}
    states, dsos, preparations = {}, {}, {}
    for target, anchor in parsed.inputs.runtime_anchors.recipes.items():
        recipes = [anchor]
        recipes.extend(arm for pair in unified_planner.enumerate_runtime_dimensions(
            anchor, parsed.inputs.runtime_dimensions.get(target, ()))
                       for arm in (pair.anchor, pair.candidate))
        target_rows = {}
        for recipe in recipes:
            states[recipe.execution_digest] = {
                "logical_cpus": sorted(lo.parse_cpu_list(recipe.template.cpu_list)),
                "numa_nodes": [0], "thp_mode": "madvise"}
            dsos[recipe.execution_digest] = ([] if recipe.backend == "cpu" else
                                             [item.to_dict() for item in recipe.dsos])
            identity = {"model_id": str(tmp_path / "model-inventory"),
                        "model_manifest": str(tmp_path / "model-manifest.json"),
                        "model_manifest_sha256": "8" * 64, "model_sha256": "9" * 64}
            body = {"schema": nmp.SPEC_SCHEMA, "target_revision_digest": target,
                    "recipe_execution_digest": recipe.execution_digest,
                    "entry_path": recipe.model.path, "entry_sha256": recipe.model.sha256,
                    "inventory_identity": identity}
            target_rows[recipe.execution_digest] = {
                **body, "preparation_digest": wl._digest(body)}
        preparations[target] = target_rows
    observation = {"requested_effective_states": states, "required_gpu_dsos": dsos,
                   "cadence_s": 0.01, "gap_limit_s": 0.05, "budgets": _budgets()}
    native = inputs.native_evidence_document(
        scientific_adapters=selection, model_preparations=preparations,
        artifact_root=str(root), observation_configuration=observation,
        search_window_configuration=window)
    _, _, reference, _, _ = inputs._native_evidence(native)
    document = copy.deepcopy(old)
    document["schema"] = inputs.NATIVE_MANIFEST_SCHEMA
    document["native_evidence"] = native
    document["driver_config"]["native_artifact_sink_ref"] = str(root)
    for key, raw in document["driver_config"]["experiment_plans"].items():
        plan = experiment_plan.ExperimentPlan.from_dict(raw)
        row = plan.to_dict() | {"schema": experiment_plan.PLAN_SCHEMA_V2,
                                "loaded_instrument": reference.to_dict()}
        pair = parsed.inputs.runtime_anchors.recipes[plan.target_revision]
        dimensions = parsed.inputs.runtime_dimensions[plan.target_revision]
        arms = unified_planner.enumerate_runtime_dimensions(pair, dimensions)[0]
        row["anchor_identity"] = planned_serving.arm_identity(
            arms.anchor.template, arms.anchor, loaded_instrument=reference.to_dict())
        row["candidate_identity"] = planned_serving.arm_identity(
            arms.candidate.template, arms.candidate, loaded_instrument=reference.to_dict())
        document["driver_config"]["experiment_plans"][key] = \
            experiment_plan.ExperimentPlan.from_dict(row).to_dict()
    for raw in document["driver_config"]["execution_inputs"].values():
        raw["instrument_id"] = reference.identity_sha256
    document["manifest_digest"] = inputs._digest({
        key: value for key, value in document.items() if key != "manifest_digest"})
    # The native sink is part of the resolved runtime snapshot. Rebuild this
    # synthetic profile's claim arms from that final configured snapshot.
    final = inputs.materialize(inputs.StartupManifest.from_dict(document))
    for target_digest, raw_profile in document["driver_config"]["profiles"].items():
        pairs = unified_planner.enumerate_runtime_dimensions(
            final.inputs.runtime_anchors.recipes[target_digest],
            final.inputs.runtime_dimensions[target_digest])
        by_id = {pair.dimension.dimension_id: pair for pair in pairs}
        for opportunity in raw_profile["opportunities"]:
            pair = by_id[opportunity["runtime_dimension_ids"][0]]
            opportunity["claim_key"]["control_identity"] = \
                unified_planner._thaw(unified_planner.serving_arm_identity(pair.anchor))
            opportunity["claim_key"]["intervention_identity"] = \
                unified_planner._thaw(unified_planner.serving_arm_identity(pair.candidate))
    document["manifest_digest"] = inputs._digest({
        key: value for key, value in document.items() if key != "manifest_digest"})
    return document
