"""Public scheduler-to-materialization contracts for native plan versions.

V2 cases require the separately owned native-observation packet. No selected
proposal, Prepared record, or controller issuance state is rewritten by these tests.
"""

import pytest

from . import experiment_plan as ep
from . import unified_driver as driver, unified_planner as planner, unified_worker as worker
from ..loop_test_support.unified_driver_fixtures import _stack


V2 = pytest.mark.skipif(
    not hasattr(ep, "PLAN_SCHEMA_V2"),
    reason="requires the separately reviewed native-observation v2 dependency",
)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("version", [1, pytest.param(2, marks=V2)])
def test_public_scheduler_materializes_the_original_plan_version(tmp_path, backend, version):
    with _stack(tmp_path, version=version, backend=backend) as (instance, engine, plan,
                                                              pair, loaded):
        outcome = instance.tick(now=1.0)
        assert outcome.status == "intent_recorded"
        assert engine.operational_projection().body["issued_selection_digests"]
        prepared = instance.materialize_runtime(outcome)
        expected_schema = worker.PREPARED_SCHEMA if version == 1 else worker.PREPARED_SCHEMA_V2
        assert prepared.to_dict()["schema"] == expected_schema
        assert prepared.dispatch["selection"] == outcome.selection
        assert prepared.dispatch["proposal"]["experiment_plan_digest"] == plan.digest
        assert prepared.dispatch["experiment_intent"]["experiment_plan_digest"] == plan.digest
        assert prepared.plan.to_dict() == plan.to_dict()
        assert prepared.capture_context_base["instrument_id"] == (
            "planned-serving/v1" if loaded is None else loaded["identity_sha256"])
        for arm, recipe in (("anchor", pair.anchor), ("candidate", pair.candidate)):
            assert dict(prepared.capture_context_base["source_identities"][arm]) == {
                "source_revision": "a" * 40, "model_sha256": recipe.model.sha256,
                "build_sha256": recipe.executable.sha256,
                "recipe_hash": recipe.template.recipe_hash,
            }
        proposal = prepared.dispatch["proposal"]
        assert dict(proposal["control_identity"]) == dict(planner.serving_arm_identity(pair.anchor))
        assert dict(proposal["intervention_identity"]) == dict(
            planner.serving_arm_identity(pair.candidate))
        assert instance.materialize_runtime(outcome).to_dict() == prepared.to_dict()


@V2
def test_v2_materialization_refuses_conflicting_startup_instrument_pin(tmp_path):
    with _stack(tmp_path, version=2, instrument_id_override="planned-serving/v1") as stack:
        instance = stack[0]
        outcome = instance.tick(now=1.0)
        assert outcome.status == "intent_recorded"
        with pytest.raises(driver.DriverRefused, match="v2 loaded instrument pin"):
            instance.materialize_runtime(outcome)


@V2
def test_v2_plan_still_checks_exact_recipe_identity_before_scheduler_issue(tmp_path):
    with _stack(tmp_path, version=2, wrong_model=True) as stack:
        instance, engine = stack[:2]
        with pytest.raises(planner.PlanningRefused, match="proposal/arm identities"):
            instance.tick(now=1.0)
        assert engine.operational_projection().body["issued_selection_digests"] == ()
