"""Standalone startup documents and provider bindings."""

from __future__ import annotations

import copy
import json

from ..loop import scheduling, scoped_evidence, unified_driver, worker_lifecycle
from ..loop import standalone_inputs as inputs
from . import driver_execution_fixtures as _driver_execution
from . import unified_driver_fixtures as _unified_driver
from . import unified_planner_fixtures as _unified_planner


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
