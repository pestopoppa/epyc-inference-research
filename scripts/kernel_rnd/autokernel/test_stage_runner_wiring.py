"""AK-RSM-1: deterministic same-graph restart, stop-latch, fenced-intent, and
carry-forward tests covering the REAL routed live executors and their native
recovery authorities (zero GPU or CPU inference; subprocess/device boundaries
hermetically mocked/stubbed).
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import agentv_forum_lineage as agentv
from . import kda_isolated_judge as kda
from . import stage_runner_wiring as wiring
from .execution import worktree
from .loop import (
    driver_execution,
    source_build_execution,
    source_build_preparation,
    stage_receipts as sr,
    standalone_dispatch,
    standalone_inputs,
    standalone_runtime,
    unified_driver,
)
from .loop.test_operation_settlement_v2 import (
    _close as _close_build_box,
    _execute as _execute_build_box,
    _fixture as _build_box_fixture,
    _reopen as _reopen_build_box,
)
from .loop.test_profile_preparation_runtime import (
    _fixture as _profile_fixture,
    _start as _start_profile_runtime,
    _unresolved_settlement as _fail_profile_settlement,
)
from .loop_test_support.serving_preparation_execution_fixtures import (
    _observation_configuration as _cal_obs_config,
    install_observation_fixture as _install_cal_obs,
    make_requests as _make_cal_requests,
)
from .loop.test_standalone_runtime import (
    _crash_at,
    _no_reacquire,
    _reopen_runtime,
    _runtime,
)


def _assert_all_receipts_content_addressed(store: sr.ReceiptStore) -> list[tuple[str, dict]]:
    entries = store.all()
    assert entries, "expected persisted content-addressed stage receipts"
    for name, body in entries:
        assert sr.digest(body) == name
        assert body["schema"] == sr.RECEIPT_SCHEMA
        assert body["output_digest"] == sr.digest(body["output"])
        assert (store.receipts / f"{name}.json").is_file()
    return entries


def _intent_files(store: sr.ReceiptStore) -> list[Path]:
    if not store.intents.is_dir():
        return []
    return sorted(store.intents.glob("*.json"))


# ===========================================================================
# 1. StandaloneRuntime + UnifiedDriverExecution (runtime_comparison)
# ===========================================================================


def test_standalone_runtime_comparison_persists_receipts_and_replays_zero_calls(
    tmp_path, monkeypatch
):
    runtime, controller, _lifecycle, engine = _runtime(tmp_path, monkeypatch)
    assert runtime.recover().status == "recovered"
    settled = runtime.tick()
    assert settled.status == "settled", settled.reason
    transition_id = settled.driver_outcome["transition_id"]
    original_receipt = wiring._plain(settled.execution_receipt)

    store = runtime.stage_receipt_store
    entries = _assert_all_receipts_content_addressed(store)
    assert {body["stage"] for _, body in entries} == {"assignment", "runner"}
    assert all(body["iteration"] == transition_id for _, body in entries)
    assert all(
        body["deployment_identity"] == runtime.stage_deployment_identity
        for _, body in entries
    )
    assert _intent_files(store) == []

    reopened_runtime, reopened, new_lifecycle, _replay_engine = _reopen_runtime(
        runtime, controller, engine, monkeypatch
    )
    try:
        assert reopened_runtime.recover().status == "recovered"
        assert reopened_runtime.stage_deployment_identity == runtime.stage_deployment_identity

        calls = {"execute": 0, "recover_issued": 0, "run_stage": 0}
        monkeypatch.setattr(
            reopened_runtime.executor,
            "execute",
            lambda *_a, **_k: calls.__setitem__("execute", calls["execute"] + 1)
            or pytest.fail("completed runtime_comparison stage must never re-execute"),
        )
        monkeypatch.setattr(
            reopened_runtime.executor,
            "recover_issued",
            lambda *_a, **_k: calls.__setitem__(
                "recover_issued", calls["recover_issued"] + 1
            )
            or pytest.fail("completed runtime_comparison stage must never re-recover"),
        )
        monkeypatch.setattr(
            new_lifecycle,
            "run_stage",
            lambda *_a, **_k: calls.__setitem__("run_stage", calls["run_stage"] + 1)
            or pytest.fail("completed stage must never spawn a worker"),
        )

        replay_outcome = unified_driver.DriverOutcome(
            "intent_recorded",
            ("restored",),
            transition_id,
            wiring._plain(settled.driver_outcome["selection"]),
        )
        for recover_flag in (False, True):
            replayed = standalone_dispatch.dispatch(
                reopened_runtime,
                "runtime_comparison",
                replay_outcome,
                recover=recover_flag,
            )
            assert isinstance(replayed, wiring.ReplayedStageReceipt)
            assert replayed.to_dict() == original_receipt
            assert reopened_runtime._last_stage_outcome.replayed == ("assignment", "runner")
            assert reopened_runtime._last_stage_outcome.executed == ()
        assert calls == {"execute": 0, "recover_issued": 0, "run_stage": 0}
    finally:
        reopened_runtime.close()
        reopened.close()


def test_standalone_runtime_stop_latch_boundary_and_same_graph_resume(
    tmp_path, monkeypatch
):
    runtime, controller, _lifecycle, engine = _runtime(tmp_path, monkeypatch)
    assert runtime.recover().status == "recovered"
    latch = runtime.driver.stop_latch
    assert latch.path == controller.store / "stage-stop.json"

    # (a) Latch checked inside UnifiedCampaignDriver.tick before admission.
    latch.request("operator pre-tick graceful stop")
    pre_stopped = runtime.tick()
    assert pre_stopped.status == "stopped"
    assert not engine.export_state().issued_selection_digests
    latch.clear()

    # (b) Latch set AFTER driver.tick() issues transition, BEFORE runner starts.
    real_tick = runtime.driver.tick

    def tick_then_latch(*args, **kwargs):
        out = real_tick(*args, **kwargs)
        if out.status == "intent_recorded":
            latch.request("operator stop before runner stage")
        return out

    exec_calls = {"execute": 0}
    real_execute = runtime.executor.execute
    monkeypatch.setattr(runtime.driver, "tick", tick_then_latch)
    monkeypatch.setattr(
        runtime.executor,
        "execute",
        lambda o: exec_calls.__setitem__("execute", exec_calls["execute"] + 1)
        or real_execute(o),
    )

    stopped = runtime.tick()
    assert stopped.status == "stopped"
    assert "stop latched before" in stopped.reason
    assert exec_calls["execute"] == 0
    transition_id = stopped.driver_outcome["transition_id"]
    assert controller.unified_driver_pending_intent()["transition_id"] == transition_id
    # Notice: latch stopped before assignment claimed; zero worker side effects.
    assert _intent_files(runtime.stage_receipt_store) == []

    # (c) Reopen runtime with persistent latch STILL set: recover respects latch.
    children = {"count": 0}
    reopened_runtime, reopened, _new_lifecycle, replay_engine = _reopen_runtime(
        runtime, controller, engine, monkeypatch, child_counter=children
    )
    try:
        assert reopened_runtime.driver.stop_latch.is_set()
        still_stopped = reopened_runtime.recover()
        assert still_stopped.status == "stopped"
        assert children["count"] == 0
        assert not replay_engine.export_state().receipts

        # (d) Clear latch -> same-graph resume executes runner ONCE via recover_issued.
        reopened_runtime.driver.stop_latch.clear()
        resumed = reopened_runtime.recover()
        assert resumed.status == "settled", resumed.reason
        assert resumed.driver_outcome["transition_id"] == transition_id
        assert children["count"] == 1
        assert len(replay_engine.export_state().receipts) == 1
        entries = _assert_all_receipts_content_addressed(
            reopened_runtime.stage_receipt_store
        )
        assert {body["stage"] for _, body in entries} == {"assignment", "runner"}

        # (e) Replay again -> zero calls on both stages.
        replay_outcome = unified_driver.DriverOutcome(
            "intent_recorded",
            ("restored",),
            transition_id,
            wiring._plain(resumed.driver_outcome["selection"]),
        )
        replayed = standalone_dispatch.dispatch(
            reopened_runtime, "runtime_comparison", replay_outcome
        )
        assert replayed.to_dict() == wiring._plain(resumed.execution_receipt)
        assert reopened_runtime._last_stage_outcome.replayed == ("assignment", "runner")
        assert reopened_runtime._last_stage_outcome.executed == ()
        assert children["count"] == 1
    finally:
        reopened_runtime.close()
        reopened.close()


def test_standalone_runtime_interrupted_intent_fenced_until_native_recovery(
    tmp_path, monkeypatch
):
    children = {"count": 0}
    runtime, controller, lifecycle, engine = _runtime(tmp_path, monkeypatch)
    assert runtime.recover().status == "recovered"
    real_run = lifecycle.run_stage
    monkeypatch.setattr(
        lifecycle,
        "run_stage",
        lambda *a, **k: children.__setitem__("count", children["count"] + 1)
        or real_run(*a, **k),
    )

    # Crash mid-stage at WORKER_RESULT_ACCEPTED after claim_intent and before receipt.
    _crash_at(runtime, lifecycle, "WORKER_RESULT_ACCEPTED")
    transition_id = controller.unified_driver_pending_intent()["transition_id"]
    store = runtime.stage_receipt_store
    assert {body["stage"] for _, body in store.all()} == {"assignment"}
    assert len(_intent_files(store)) == 1
    assert children["count"] == 1

    reopened_runtime, reopened, _new_lifecycle, replay_engine = _reopen_runtime(
        runtime, controller, engine, monkeypatch, child_counter=children, crashed=True
    )
    try:
        auth_calls = _no_reacquire(reopened)
        pending_record = reopened.unified_driver_pending_intent()
        restored = reopened_runtime.driver.restore_issued_intent(pending_record)
        exec_calls = {"execute": 0}
        monkeypatch.setattr(
            reopened_runtime.executor,
            "execute",
            lambda *_a, **_k: exec_calls.__setitem__("execute", exec_calls["execute"] + 1)
            or pytest.fail("fenced interrupted intent must never call execute"),
        )

        # Naive non-recovery dispatch MUST stay fenced!
        with pytest.raises(sr.ReceiptRefused, match="reconcile its owner"):
            standalone_dispatch.dispatch(
                reopened_runtime, "runtime_comparison", restored, recover=False
            )
        assert exec_calls["execute"] == 0
        assert auth_calls["authorize"] == 0
        assert children["count"] == 1

        # Re-open fresh restore state and reconcile via real native recovery authority!
        reopened_runtime.driver._issued_transition_id = None
        reopened_runtime.driver._issued_catalog = None
        recovered = reopened_runtime.recover()
        assert recovered.status == "settled", recovered.reason
        assert recovered.driver_outcome["transition_id"] == transition_id
        assert reopened_runtime._last_stage_outcome.replayed == ("assignment",)
        assert reopened_runtime._last_stage_outcome.executed == ("runner",)
        assert auth_calls["authorize"] == 0
        assert children["count"] == 1
        assert len(replay_engine.export_state().receipts) == 1
        assert {body["stage"] for _, body in store.all()} == {"assignment", "runner"}
        assert _intent_files(store) == []

        # Subsequent replay on same graph skips BOTH stages with 0 calls.
        monkeypatch.setattr(
            reopened_runtime.executor,
            "recover_issued",
            lambda *_a, **_k: pytest.fail("reconciled stage must replay without recover_issued"),
        )
        replayed = standalone_dispatch.dispatch(
            reopened_runtime, "runtime_comparison", restored, recover=True
        )
        assert isinstance(replayed, wiring.ReplayedStageReceipt)
        assert replayed.to_dict() == wiring._plain(recovered.execution_receipt)
        assert reopened_runtime._last_stage_outcome.replayed == ("assignment", "runner")
        assert reopened_runtime._last_stage_outcome.executed == ()
    finally:
        reopened_runtime.close()
        reopened.close()


def test_standalone_runtime_ambiguous_crash_keeps_intent_fenced_through_recovery(
    tmp_path, monkeypatch
):
    runtime, controller, lifecycle, engine = _runtime(tmp_path, monkeypatch)
    assert runtime.recover().status == "recovered"
    _crash_at(runtime, lifecycle, "OWNED_LAUNCH_INTENT")
    store = runtime.stage_receipt_store
    assert len(_intent_files(store)) == 1
    assert {body["stage"] for _, body in store.all()} == {"assignment"}

    children = {"count": 0}
    reopened_runtime, reopened, _new_lifecycle, replay_engine = _reopen_runtime(
        runtime, controller, engine, monkeypatch, child_counter=children, crashed=True
    )
    try:
        recovered = reopened_runtime.recover()
        assert recovered.status == "recovery_required"
        assert "trusted held receipt" in recovered.reason
        # Fenced intent remains on disk and no runner receipt is written.
        assert len(_intent_files(store)) == 1
        assert {body["stage"] for _, body in store.all()} == {"assignment"}
        assert children["count"] == 0
        assert not replay_engine.export_state().receipts
    finally:
        reopened_runtime.close()
        reopened.close()


def test_standalone_runtime_graph_upgrade_carry_forward_preserves_deployment(
    tmp_path, monkeypatch
):
    runtime, controller, _lifecycle, engine = _runtime(tmp_path, monkeypatch)
    assert runtime.recover().status == "recovered"
    latch = runtime.driver.stop_latch

    # Complete assignment on v1, stop before runner by latching inside assignment hook.
    issued = runtime.driver.tick(now=1.0)
    transition_id = issued.transition_id
    runner_v1 = runtime.stage_runner_for("runtime_comparison")
    seed = {
        "transition_id": transition_id,
        "work_kind": "runtime_comparison",
        "selection": wiring._plain(issued.selection),
    }

    def assign_then_stop(_inputs):
        latch.request("upgrade graph before runner")
        return {
            "schema": wiring.ASSIGNMENT_SCHEMA,
            "transition_id": transition_id,
            "work_kind": "runtime_comparison",
            "selection": wiring._plain(issued.selection),
        }

    out_v1 = runner_v1.run(
        transition_id,
        {
            "assignment": assign_then_stop,
            "runner": lambda _i: pytest.fail("runner must not run when latched"),
        },
        seed=seed,
    )
    assert out_v1.status == "stopped"
    assert out_v1.executed == ("assignment",)

    old_graph = runner_v1.graph
    new_graph = sr.StageGraph(
        version=2,
        deployment_identity=old_graph.deployment_identity,
        stages=old_graph.stages,
    )
    # Refuse foreign deployment identity and non-upgrading versions.
    with pytest.raises(sr.ReceiptRefused, match="deployment identity"):
        sr.carry_forward(
            runtime.stage_receipt_store,
            old=old_graph,
            new=sr.StageGraph(2, "foreign-deployment", stages=old_graph.stages),
            iteration=transition_id,
            stages=("assignment",),
            reason="invalid cross-deployment carry",
        )
    with pytest.raises(sr.ReceiptRefused, match="strictly newer"):
        sr.carry_forward(
            runtime.stage_receipt_store,
            old=old_graph,
            new=sr.StageGraph(1, old_graph.deployment_identity, stages=old_graph.stages),
            iteration=transition_id,
            stages=("assignment",),
            reason="invalid same-version carry",
        )

    carry_name = sr.carry_forward(
        runtime.stage_receipt_store,
        old=old_graph,
        new=new_graph,
        iteration=transition_id,
        stages=("assignment",),
        reason="upgrade runtime graph v1 -> v2",
    )
    assert (runtime.stage_receipt_store.carries / f"{carry_name}.json").is_file()

    children = {"count": 0}
    reopened_runtime, reopened, _new_lifecycle, replay_engine = _reopen_runtime(
        runtime, controller, engine, monkeypatch, child_counter=children
    )
    try:
        reopened_runtime.driver.stop_latch.clear()
        reopened_runtime.stage_graph_version = 2
        resumed = reopened_runtime.recover()
        assert resumed.status == "settled", resumed.reason
        assert reopened_runtime._last_stage_outcome.replayed == ("assignment",)
        assert reopened_runtime._last_stage_outcome.executed == ("runner",)
        assert children["count"] == 1
        assert len(replay_engine.export_state().receipts) == 1
    finally:
        reopened_runtime.close()
        reopened.close()


# ===========================================================================
# 2. InstalledProfilePreparationOwner (profile_preparation) via StageRunner
# ===========================================================================


def test_live_profile_preparation_receipts_and_zero_call_restart_replay(
    tmp_path, monkeypatch
):
    materialized, registry, target, _binding, counter, _profile = _profile_fixture(
        tmp_path, selected_provider=True
    )
    controller, runtime = _start_profile_runtime(materialized, registry)
    try:
        result = runtime.tick()
        assert result.status == "settled", result.reason
        assert counter.read_text() == "x"
        transition_id = result.driver_outcome["transition_id"]
        original_receipt = wiring._plain(result.execution_receipt)
        entries = _assert_all_receipts_content_addressed(runtime.stage_receipt_store)
        assert {body["stage"] for _, body in entries} == {"assignment", "attribution"}
        assert _intent_files(runtime.stage_receipt_store) == []
    finally:
        runtime.close()
        controller.close()

    reopened_controller, reopened_runtime = _start_profile_runtime(materialized, registry)
    try:
        monkeypatch.setattr(
            reopened_runtime.profile_executor,
            "execute",
            lambda *_a, **_k: pytest.fail("completed profile stage must never re-execute"),
        )
        monkeypatch.setattr(
            reopened_runtime.profile_executor,
            "recover_issued",
            lambda *_a, **_k: pytest.fail("completed profile stage must never re-recover"),
        )
        replay_outcome = unified_driver.DriverOutcome(
            "intent_recorded",
            ("restored",),
            transition_id,
            wiring._plain(result.driver_outcome["selection"]),
        )
        replayed = standalone_dispatch.dispatch(
            reopened_runtime, "profile_preparation", replay_outcome
        )
        assert isinstance(replayed, wiring.ReplayedStageReceipt)
        assert replayed.to_dict() == original_receipt
        assert reopened_runtime._last_stage_outcome.replayed == (
            "assignment",
            "attribution",
        )
        assert reopened_runtime._last_stage_outcome.executed == ()
        assert counter.read_text() == "x"
        assert reopened_controller.current_verified_profile_result(target) is not None
    finally:
        reopened_runtime.close()
        reopened_controller.close()


def test_live_profile_preparation_interrupted_intent_fenced_then_reconciled(
    tmp_path, monkeypatch
):
    materialized, registry, target, _binding, counter, _profile = _profile_fixture(
        tmp_path, selected_provider=True
    )
    controller, runtime = _start_profile_runtime(materialized, registry)
    _fail_profile_settlement(controller, monkeypatch)
    try:
        with pytest.raises(
            standalone_runtime.StandaloneRuntimeUncertain,
            match="profile settlement unresolved",
        ):
            runtime.tick()
        assert counter.read_text() == "x"
        transition_id = controller.unified_driver_pending_intent()["transition_id"]
        store = runtime.stage_receipt_store
        assert {body["stage"] for _, body in store.all()} == {"assignment"}
        assert len(_intent_files(store)) == 1
    finally:
        runtime.close()
        controller.close()

    # Reopen cleanly with working settlement verifier.
    config = materialized.manifest.driver_config
    factory = standalone_inputs.runtime_factory(materialized, registry)
    reopened_controller, reopened_runtime = factory(
        materialized.resolved,
        SimpleNamespace(
            store=config.store_path,
            config_generation=config.config_generation,
            snapshot_version=3,
        ),
    )
    try:
        pending_record = reopened_controller.unified_driver_pending_intent()
        assert pending_record["transition_id"] == transition_id
        restored = reopened_runtime.driver.restore_issued_intent(pending_record)

        # Naive execute dispatch stays fenced until native recovery reconciles!
        with pytest.raises(sr.ReceiptRefused, match="reconcile its owner"):
            standalone_dispatch.dispatch(
                reopened_runtime, "profile_preparation", restored, recover=False
            )
        assert counter.read_text() == "x"

        # Reset driver restore marker so runtime.recover() performs real recovery.
        reopened_runtime.driver._issued_transition_id = None
        reopened_runtime.driver._issued_catalog = None
        recovered = reopened_runtime.recover()
        assert recovered.status == "settled", recovered.reason
        assert recovered.driver_outcome["transition_id"] == transition_id
        assert counter.read_text() == "x"  # profiler NEVER relaunched!
        assert reopened_runtime._last_stage_outcome.replayed == ("assignment",)
        assert reopened_runtime._last_stage_outcome.executed == ("attribution",)
        assert {body["stage"] for _, body in store.all()} == {
            "assignment",
            "attribution",
        }
        assert _intent_files(store) == []
        snapshot = reopened_controller.current_verified_profile_result(target)
        assert snapshot["settlement"]["outcome"] == "prerequisite"
    finally:
        reopened_runtime.close()
        reopened_controller.close()


# ===========================================================================
# 3. calibration_preparation (UnifiedDriverExecution + InstalledServingPreparationOwner)
# ===========================================================================


def test_live_calibration_preparation_stage_receipts_and_zero_call_replay(
    tmp_path, monkeypatch
):
    from .loop.test_driver_execution import _owned_stack

    original, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    monkeypatch.undo()
    provider = controller._lifecycle_provider
    original_close = provider.close_held_receipt

    def close_calibration(**kwargs):
        trusted = original_close(**kwargs)
        return replace(
            trusted,
            receipt=replace(
                trusted.receipt, stage_class="calibration", memory_reservation_bytes=0
            ),
        )

    monkeypatch.setattr(provider, "close_held_receipt", close_calibration)
    runtime = None
    try:
        measurement, _pid_log = _install_cal_obs(tmp_path, monkeypatch)
        requests = _make_cal_requests(tmp_path, original, engine, measurement)
        exec_inputs = {
            item.declaration.target_revision: unified_driver.ExecutionInput(
                item.declaration.target_revision,
                item.prompts,
                item.declaration.max_stage_seconds,
                item.declaration.teardown_seconds,
                item.plan.loaded_instrument["identity_sha256"],
            )
            for item in requests
        }
        # Build a real StandaloneRuntime configured for calibration_preparation.
        probe_driver = unified_driver.UnifiedCampaignDriver(
            resolved_campaign=original.resolved,
            controller=controller,
            scheduler_engine=engine,
            profiles=original.profiles,
            evidence_index=original.evidence,
            runtime_anchors=original.runtime_anchors,
            runtime_dimensions={},
            experiment_plans={},
            profile_requests={},
            actor_identities={},
            native_artifact_sink_ref=original.sink_ref,
            calibration_requests=requests,
            execution_inputs=exec_inputs,
            executable_work_kinds={unified_driver.CALIBRATION_WORK_KIND},
        )
        probe_driver.preparation_owner.close()
        inputs = standalone_runtime.StandaloneRuntimeInputs(
            resolved_campaign=original.resolved,
            scheduler_engine=engine,
            profiles=original.profiles,
            evidence_index=original.evidence,
            runtime_anchors=original.runtime_anchors,
            runtime_dimensions={},
            experiment_plans={},
            profile_requests={},
            actor_identities={},
            execution_inputs=exec_inputs,
            native_artifact_sink_ref=original.sink_ref,
            calibration_requests=requests,
        )
        runtime = standalone_runtime.StandaloneRuntime.compose(
            controller=controller,
            inputs=inputs,
            config=standalone_runtime.StandaloneRuntimeConfig(
                0.001, 0.002, 0.004, 0.05, operation_settlement=True
            ),
        )
        assert runtime.recover().status == "recovered"
        # Supply observation configuration bound to the calibration prepared stage.
        first_outcome = runtime.driver.tick(now=1.0)
        prepared = runtime.driver.materialize_calibration(first_outcome)
        runtime.executor._observation_configuration = _cal_obs_config(prepared)
        receipt = standalone_dispatch.dispatch(
            runtime, unified_driver.CALIBRATION_WORK_KIND, first_outcome
        )
        assert receipt.schema == driver_execution.EXECUTION_RECEIPT_SCHEMA_V2
        original_dict = receipt.to_dict()
        entries = _assert_all_receipts_content_addressed(runtime.stage_receipt_store)
        assert {body["stage"] for _, body in entries} == {"assignment", "runner"}
        assert _intent_files(runtime.stage_receipt_store) == []

        # Same-graph replay executes zero calls on UnifiedDriverExecution!
        monkeypatch.setattr(
            runtime.executor,
            "execute",
            lambda *_a, **_k: pytest.fail("calibration runner must not re-execute"),
        )
        monkeypatch.setattr(
            runtime.executor,
            "recover_issued",
            lambda *_a, **_k: pytest.fail("calibration runner must not re-recover"),
        )
        replayed = standalone_dispatch.dispatch(
            runtime, unified_driver.CALIBRATION_WORK_KIND, first_outcome
        )
        assert isinstance(replayed, wiring.ReplayedStageReceipt)
        assert replayed.to_dict() == original_dict
        assert runtime._last_stage_outcome.replayed == ("assignment", "runner")
        assert runtime._last_stage_outcome.executed == ()
    finally:
        if runtime is not None:
            runtime.close()
        controller.close()


# ===========================================================================
# 4. SourceBuildExecutionOwner (assignment -> planner -> critic -> authorization -> build)
#    and InstalledActorDispatch via StandaloneRuntime
# ===========================================================================


def test_live_source_build_owner_five_stage_receipts_and_zero_call_replay(
    tmp_path, monkeypatch
):
    box = _build_box_fixture(tmp_path)
    try:
        enrollment = _execute_build_box(box)
        assert enrollment["candidate_id"] == "akc-v2-fixture"
        store = wiring.runtime_stage_store(box.controller)
        entries = _assert_all_receipts_content_addressed(store)
        build_entries = [
            (n, b) for n, b in entries if b["iteration"] == box.selected.transition_id
        ]
        assert {body["stage"] for _, body in build_entries} == set(
            wiring.SOURCE_BUILD_STAGES
        )
        assert _intent_files(store) == []

        # Replay on same graph with zero calls to planner, critic, bind, build, or settle.
        monkeypatch.setattr(
            box.owner.actor_consumer,
            "_invoke",
            lambda *_a, **_k: pytest.fail("planner/critic must not re-invoke on replay"),
        )
        monkeypatch.setattr(
            source_build_preparation,
            "bind_build_preparation",
            lambda *_a, **_k: pytest.fail("authorization must not re-bind on replay"),
        )
        monkeypatch.setattr(
            box.owner.build_executor,
            "execute",
            lambda *_a, **_k: pytest.fail("build must not re-execute on replay"),
        )
        monkeypatch.setattr(
            box.owner,
            "settle_selected",
            lambda *_a, **_k: pytest.fail("settlement must not re-run on replay"),
        )
        replayed = _execute_build_box(box)
        assert wiring._plain(replayed) == wiring._plain(enrollment)
        assert box.owner._last_stage_outcome.replayed == wiring.SOURCE_BUILD_STAGES
        assert box.owner._last_stage_outcome.executed == ()
    finally:
        _close_build_box(box)


def test_live_source_build_stop_latch_after_critic_resumes_without_repeating_actors(
    tmp_path, monkeypatch
):
    box = _build_box_fixture(tmp_path)
    try:
        latch = wiring.runtime_stop_latch(box.controller, box.owner.driver)
        invoked_roles: list[str] = []
        real_invoke = box.owner.actor_consumer._invoke

        def spy_invoke(row, profile, prompt, stage_plan_digest, now):
            invoked_roles.append(profile.role)
            result = real_invoke(row, profile, prompt, stage_plan_digest, now)
            if profile.role == "critic":
                latch.request("operator graceful stop after critic")
            return result

        build_calls = {"count": 0}
        real_build = box.owner.build_executor.execute

        def spy_build(*args, **kwargs):
            build_calls["count"] += 1
            return real_build(*args, **kwargs)

        monkeypatch.setattr(box.owner.actor_consumer, "_invoke", spy_invoke)
        monkeypatch.setattr(box.owner.build_executor, "execute", spy_build)

        with pytest.raises(wiring.StageStopLatched) as stopped:
            _execute_build_box(box)
        assert stopped.value.outcome.status == "stopped"
        assert stopped.value.outcome.executed == ("assignment", "planner", "critic")
        assert stopped.value.outcome.stop_reason == "stop latched before authorization"
        assert invoked_roles == ["planner", "critic"]
        assert build_calls["count"] == 0

        # Clear latch and resume on same graph: planner & critic MUST have 0 calls!
        latch.clear()
        invoked_roles.clear()
        enrollment = _execute_build_box(box)
        assert enrollment["candidate_id"] == "akc-v2-fixture"
        assert invoked_roles == []  # ZERO planner/critic re-calls!
        assert build_calls["count"] == 1
        assert box.owner._last_stage_outcome.replayed == (
            "assignment",
            "planner",
            "critic",
        )
        assert box.owner._last_stage_outcome.executed == ("authorization", "build")
        children = box.controller.unified_driver_children(box.selected.transition_id)
        assert [c["role"] for c in children] == ["planner", "critic", "build"]
    finally:
        _close_build_box(box)


def test_live_source_build_interrupted_build_fenced_and_reconciled_without_relaunch(
    tmp_path, monkeypatch
):
    box = _build_box_fixture(tmp_path)
    try:
        build_runs = {"count": 0}
        real_build = box.owner.build_executor.execute
        real_settle = box.owner.settle_selected
        crashed_once = {"flag": True}

        def counted_build(*args, **kwargs):
            build_runs["count"] += 1
            return real_build(*args, **kwargs)

        def crash_on_settle(*args, **kwargs):
            if crashed_once.pop("flag", False):
                raise RuntimeError("simulated crash after build child completed, before receipt")
            return real_settle(*args, **kwargs)

        monkeypatch.setattr(box.owner.build_executor, "execute", counted_build)
        monkeypatch.setattr(box.owner, "settle_selected", crash_on_settle)

        with pytest.raises(RuntimeError, match="before receipt"):
            _execute_build_box(box)
        assert build_runs["count"] == 1
        store = wiring.runtime_stage_store(box.controller)
        assert {
            body["stage"]
            for _, body in store.all()
            if body["iteration"] == box.selected.transition_id
        } == {
            "assignment",
            "planner",
            "critic",
            "authorization",
        }
        assert len(_intent_files(store)) == 1

        # Naive non-recovery execute MUST stay fenced with 0 actor/build calls!
        monkeypatch.setattr(
            box.owner.actor_consumer,
            "_invoke",
            lambda *_a, **_k: pytest.fail("planner/critic must replay, never re-invoke"),
        )
        with pytest.raises(sr.ReceiptRefused, match="reconcile its owner"):
            _execute_build_box(box)
        assert build_runs["count"] == 1

        # Native recovery authority reconciles durable build child WITHOUT relaunching!
        enrollment = box.owner.execute_selected(
            box.selected,
            source_worktree=box.snapshot,
            source_commit=box.head,
            materialized_source=None,
            build_plan=box.plan,
            candidate_id="akc-v2-fixture",
            output_binary=Path(box.plan.build_dir.path) / "fixture",
            toolchain="cmake fixture",
            libraries={},
            linkage_sha256="c" * 64,
            log_path=box.stage.log_path_for(box.plan),
            configure_timeout_s=30,
            build_timeout_s=30,
            env={"PATH": os.environ["PATH"], "LANG": "C"},
            sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
            settle=True,
            recover=True,
        )
        assert enrollment["candidate_id"] == "akc-v2-fixture"
        assert build_runs["count"] == 1  # NO second build child launched!
        assert box.owner._last_stage_outcome.replayed == (
            "assignment",
            "planner",
            "critic",
            "authorization",
        )
        assert box.owner._last_stage_outcome.executed == ("build",)
        assert _intent_files(store) == []
        assert (
            box.controller._driver_settled[box.selected.transition_id]["outcome"]
            == "prerequisite"
        )
    finally:
        _close_build_box(box)


def test_live_source_build_uncertain_build_intent_stays_fenced_after_restart(
    tmp_path, monkeypatch
):
    box = _build_box_fixture(tmp_path)
    try:
        controller = box.controller
        run_stage = controller.run_worker_stage

        class _BuildCrash(BaseException):
            pass

        def crash_build(request):
            if request.stage != "build":
                return run_stage(request)
            raise _BuildCrash("crash after durable build child intent, no terminal")

        monkeypatch.setattr(controller, "run_worker_stage", crash_build)
        with pytest.raises(_BuildCrash):
            _execute_build_box(box, settle=False)

        store = wiring.runtime_stage_store(controller)
        assert {
            body["stage"]
            for _, body in store.all()
            if body["iteration"] == box.selected.transition_id
        } == {
            "assignment",
            "planner",
            "critic",
            "authorization",
        }
        assert len(_intent_files(store)) == 1

        # Reopen controller in new supervisor incarnation.
        box.runtime.close()
        controller.close()
        box.controller, box.runtime = _reopen_build_box(box.materialized, box.registry)
        box.owner.driver.controller = box.controller
        box.owner.build_executor.controller = box.controller

        # Both naive retry and recovery stay fenced on uncertain build intent!
        with pytest.raises(sr.ReceiptRefused, match="reconcile its owner"):
            _execute_build_box(box, settle=False)
        with pytest.raises(
            source_build_execution.SourceBuildExecutionUncertain,
            match="cost is uncertain",
        ):
            box.owner.execute_selected(
                box.selected,
                source_worktree=box.snapshot,
                source_commit=box.head,
                materialized_source=None,
                build_plan=box.plan,
                candidate_id="akc-v2-fixture",
                output_binary=Path(box.plan.build_dir.path) / "fixture",
                toolchain="cmake fixture",
                libraries={},
                linkage_sha256="c" * 64,
                log_path=box.stage.log_path_for(box.plan),
                configure_timeout_s=30,
                build_timeout_s=30,
                env={"PATH": os.environ["PATH"], "LANG": "C"},
                sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
                settle=False,
                recover=True,
            )
        assert len(_intent_files(store)) == 1
        assert {
            body["stage"]
            for _, body in store.all()
            if body["iteration"] == box.selected.transition_id
        } == {
            "assignment",
            "planner",
            "critic",
            "authorization",
        }
    finally:
        _close_build_box(box)


def test_installed_actor_dispatch_wraps_real_source_build_owner_and_replays_zero_calls(
    tmp_path, monkeypatch
):
    box = _build_box_fixture(tmp_path)
    try:
        dispatch_calls = {"run": 0, "recover": 0}

        class _EnrollmentReceipt:
            def __init__(self, payload):
                self._payload = payload

            def to_dict(self):
                return wiring._plain(self._payload)

        def run_actor(selected):
            dispatch_calls["run"] += 1
            return _EnrollmentReceipt(
                box.owner.execute_selected(
                    selected,
                    source_worktree=box.snapshot,
                    source_commit=box.head,
                    materialized_source=None,
                    build_plan=box.plan,
                    candidate_id="akc-actor-dispatch",
                    output_binary=Path(box.plan.build_dir.path) / "fixture",
                    toolchain="cmake fixture",
                    libraries={},
                    linkage_sha256="c" * 64,
                    log_path=box.stage.log_path_for(box.plan),
                    configure_timeout_s=30,
                    build_timeout_s=30,
                    env={"PATH": os.environ["PATH"], "LANG": "C"},
                    sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
                )
            )

        def recover_actor(selected):
            dispatch_calls["recover"] += 1
            return _EnrollmentReceipt(
                box.owner.execute_selected(
                    selected,
                    source_worktree=box.snapshot,
                    source_commit=box.head,
                    materialized_source=None,
                    build_plan=box.plan,
                    candidate_id="akc-actor-dispatch",
                    output_binary=Path(box.plan.build_dir.path) / "fixture",
                    toolchain="cmake fixture",
                    libraries={},
                    linkage_sha256="c" * 64,
                    log_path=box.stage.log_path_for(box.plan),
                    configure_timeout_s=30,
                    build_timeout_s=30,
                    env={"PATH": os.environ["PATH"], "LANG": "C"},
                    sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
                    recover=True,
                )
            )

        box.runtime.actor_executor = standalone_dispatch.InstalledActorDispatch(
            run=run_actor, recover=recover_actor
        )
        # Wire build_driver as runtime.driver for the already-issued actor transition.
        box.runtime.driver = box.owner.driver
        outcome = unified_driver.DriverOutcome(
            "intent_recorded",
            ("selected",),
            box.selected.transition_id,
            box.selected.selection.to_dict(),
        )
        first = standalone_dispatch.dispatch(
            box.runtime, standalone_dispatch.ACTOR_KIND, outcome
        )
        assert first.to_dict()["candidate_id"] == "akc-actor-dispatch"
        assert dispatch_calls == {"run": 1, "recover": 0}

        # Same-graph replay through standalone_dispatch executes 0 actor/build calls!
        replayed = standalone_dispatch.dispatch(
            box.runtime, standalone_dispatch.ACTOR_KIND, outcome
        )
        assert isinstance(replayed, wiring.ReplayedStageReceipt)
        assert replayed.to_dict() == first.to_dict()
        assert dispatch_calls == {"run": 1, "recover": 0}
        assert box.runtime._last_stage_outcome.replayed == ("assignment", "build")
        assert box.runtime._last_stage_outcome.executed == ()
    finally:
        _close_build_box(box)


# ===========================================================================
# 5. Full 9-stage LiveCampaignStageController (assignment -> ... -> classification)
#    same-graph restart, stop-latch, fenced recovery, and carry-forward upgrade
# ===========================================================================


def _nine_stage_executors(
    *,
    build_box,
    runtime_bundle,
    calls: dict[str, int],
    stop_after: str | None = None,
    latch: sr.StopLatch | None = None,
    fault_stage: str | None = None,
):
    """Compose ALL 9 canonical stages over REAL live executors and recovery authorities."""
    rt_runtime, rt_controller, _rt_lifecycle, _rt_engine = runtime_bundle

    def _bump(stage: str) -> None:
        calls[stage] = calls.get(stage, 0) + 1
        if fault_stage == stage:
            raise RuntimeError(f"simulated crash during {stage}")

    def _maybe_latch(stage: str) -> None:
        if stop_after == stage and latch is not None:
            latch.request(f"graceful stop after {stage}")

    def stage_assignment(_inputs):
        _bump("assignment")
        current = build_box.owner.driver.materialize_actor(
            unified_driver.DriverOutcome(
                "intent_recorded",
                ("nine-stage assignment",),
                build_box.selected.transition_id,
                build_box.selected.selection.to_dict(),
            )
        )
        _maybe_latch("assignment")
        return wiring._plain(current.to_dict())

    def stage_planner(inputs):
        _bump("planner")
        cur = unified_driver.SelectedActorWork.from_dict(inputs["assignment"])
        planned = wiring.run_actor_planner_stage(
            build_box.owner.actor_consumer,
            cur.actor_request,
            stage_plan_digest=cur.stage_plan_digest,
        )
        assert planned["status"] == "proposed"
        _maybe_latch("planner")
        return planned

    def stage_critic(inputs):
        _bump("critic")
        cur = unified_driver.SelectedActorWork.from_dict(inputs["assignment"])
        reviewed = wiring.run_actor_critic_stage(
            build_box.owner.actor_consumer,
            cur.actor_request,
            stage_plan_digest=cur.stage_plan_digest,
            planner_stage=inputs["planner"],
        )
        assert reviewed["status"] == "proposed"
        _maybe_latch("critic")
        return reviewed

    def stage_authorization(inputs):
        _bump("authorization")
        cur = unified_driver.SelectedActorWork.from_dict(inputs["assignment"])
        prep = wiring.preparation_result_from_dict(inputs["critic"])
        bound = source_build_preparation.bind_build_preparation(
            selected_actor_work=cur,
            preparation_result=prep,
            resolved_campaign=build_box.owner.driver.resolved,
            source_commit=build_box.head,
            build_plan=build_box.plan,
            source_worktree=build_box.snapshot,
            materialized_source=None,
        )
        _maybe_latch("authorization")
        return {"bound_digest": bound.digest, "bound": wiring._plain(bound.to_dict())}

    def stage_build(inputs):
        _bump("build")
        cur = unified_driver.SelectedActorWork.from_dict(inputs["assignment"])
        bound = source_build_preparation.BoundBuildPreparation(
            source_build_preparation._bytes(inputs["authorization"]["bound"]),
            build_box.plan,
            None,
        )
        enrollment = build_box.owner.build_executor.execute(
            bound,
            source_worktree=build_box.snapshot,
            candidate_id="akc-nine-stage",
            output_binary=Path(build_box.plan.build_dir.path) / "fixture",
            toolchain="cmake fixture",
            libraries={},
            linkage_sha256="c" * 64,
            log_path=build_box.stage.log_path_for(build_box.plan),
            configure_timeout_s=30,
            build_timeout_s=30,
            env={"PATH": os.environ["PATH"], "LANG": "C"},
            sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
        )
        build_box.owner.settle_selected(
            cur, outcome="prerequisite", enrollment=enrollment
        )
        _maybe_latch("build")
        return wiring._plain(enrollment)

    def stage_correctness(inputs):
        _bump("correctness")
        enrollment = inputs["build"]
        binary_sha = enrollment["build_identity"]["output_binary_sha256"]
        assert len(binary_sha) == 64
        _maybe_latch("correctness")
        return {
            "schema": "epyc.autokernel.stage_correctness_witness.v1",
            "build_identity_digest": enrollment["build_identity_digest"],
            "output_binary_sha256": binary_sha,
            "witness_status": "pass",
        }

    def stage_attribution(inputs):
        _bump("attribution")
        target = build_box.selected.actor_request.proposal.target_revision_digest
        snapshot = build_box.controller.current_verified_profile_result(target)
        assert snapshot is not None
        _maybe_latch("attribution")
        return {
            "schema": "epyc.autokernel.stage_attribution.v1",
            "target_revision_digest": target,
            "verifier_ref": snapshot["profile_event"]["verifier_ref"],
            "target_profile_digest": snapshot["profile_event"]["target_profile_digest"],
            "correctness_digest": sr.digest(inputs["correctness"]),
        }

    def stage_runner(inputs):
        _bump("runner")
        assert inputs["attribution"]["verifier_ref"]
        tick_result = rt_runtime.tick()
        assert tick_result.status == "settled", tick_result.reason
        _maybe_latch("runner")
        return {
            "transition_id": tick_result.driver_outcome["transition_id"],
            "execution_receipt": wiring._plain(tick_result.execution_receipt),
        }

    def stage_classification(inputs):
        _bump("classification")
        runner_out = inputs["runner"]
        receipt_dict = runner_out["execution_receipt"]
        reconstructed = driver_execution.DriverExecutionReceipt(
            receipt_dict["catalog_id"],
            receipt_dict["transition_id"],
            receipt_dict["prepared_digest"],
            receipt_dict["request_id"],
            receipt_dict["lineage_id"],
            receipt_dict["stage_id"],
            receipt_dict["terminal"],
            receipt_dict["result_reference"],
            tuple(receipt_dict["native_measurement_ids"]),
            receipt_dict["settlement_request"],
            receipt_dict["settlement_receipt"],
            schema=receipt_dict["schema"],
        )
        dup = driver_execution.UnifiedDriverExecution.retry_durable(
            rt_controller, reconstructed
        )
        assert dup["status"] == "duplicate"
        _maybe_latch("classification")
        return {
            "schema": wiring.CLASSIFICATION_SCHEMA,
            "transition_id": runner_out["transition_id"],
            "settlement_outcome": receipt_dict["settlement_request"]["outcome"],
            "durable_replay_status": dup["status"],
        }

    recovery = {
        "correctness": lambda inputs, _intent: {
            "schema": "epyc.autokernel.stage_correctness_witness.v1",
            "build_identity_digest": inputs["build"]["build_identity_digest"],
            "output_binary_sha256": inputs["build"]["build_identity"][
                "output_binary_sha256"
            ],
            "witness_status": "reconciled_pass",
        },
        "classification": lambda inputs, _intent: stage_classification(inputs),
    }

    return wiring.LiveStageExecutors(
        assignment=stage_assignment,
        planner=stage_planner,
        critic=stage_critic,
        authorization=stage_authorization,
        build=stage_build,
        correctness=stage_correctness,
        attribution=stage_attribution,
        runner=stage_runner,
        classification=stage_classification,
        recovery=recovery,
    )


def test_full_nine_stage_live_controller_restarts_at_multiple_boundaries_zero_replay_calls(
    tmp_path, monkeypatch
):
    build_root = tmp_path / "build_side"
    rt_root = tmp_path / "runner_side"
    build_root.mkdir()
    rt_root.mkdir()
    box = _build_box_fixture(build_root)
    rt_bundle = _runtime(rt_root, monkeypatch)
    assert rt_bundle[0].recover().status == "recovered"
    try:
        iteration = box.selected.transition_id
        seed = {"campaign_iteration": iteration, "mode": "nine_stage_live"}

        # Leg 1: execute assignment -> planner -> critic, then latch stop!
        ctrl_1 = wiring.LiveCampaignStageController(
            controller=box.controller, driver=box.owner.driver, graph_version=1
        )
        calls_1: dict[str, int] = {}
        out_1 = ctrl_1.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_1,
                stop_after="critic",
                latch=ctrl_1.latch,
            ),
            seed=seed,
        )
        assert out_1.status == "stopped"
        assert out_1.executed == ("assignment", "planner", "critic")
        assert out_1.replayed == ()
        assert out_1.stop_reason == "stop latched before authorization"
        assert set(calls_1) == {"assignment", "planner", "critic"}

        # Leg 2 (same-graph restart #1): clear latch, run authorization -> attribution, latch stop!
        ctrl_2 = wiring.LiveCampaignStageController(
            controller=box.controller, driver=box.owner.driver, graph_version=1
        )
        assert ctrl_2.latch.is_set()
        ctrl_2.latch.clear()
        calls_2: dict[str, int] = {}
        out_2 = ctrl_2.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_2,
                stop_after="attribution",
                latch=ctrl_2.latch,
            ),
            seed=seed,
        )
        assert out_2.status == "stopped"
        assert out_2.replayed == ("assignment", "planner", "critic")
        assert out_2.executed == ("authorization", "build", "correctness", "attribution")
        assert out_2.stop_reason == "stop latched before runner"
        # Completed stages 1..3 NEVER executed on restart!
        assert calls_2.get("assignment", 0) == 0
        assert calls_2.get("planner", 0) == 0
        assert calls_2.get("critic", 0) == 0
        assert set(calls_2) == {"authorization", "build", "correctness", "attribution"}

        # Leg 3 (same-graph restart #2): clear latch, complete runner -> classification!
        ctrl_3 = wiring.LiveCampaignStageController(
            controller=box.controller, driver=box.owner.driver, graph_version=1
        )
        ctrl_3.latch.clear()
        calls_3: dict[str, int] = {}
        out_3 = ctrl_3.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_3,
            ),
            seed=seed,
        )
        assert out_3.status == "complete"
        assert out_3.replayed == sr.STAGES[:7]
        assert out_3.executed == ("runner", "classification")
        assert all(calls_3.get(s, 0) == 0 for s in sr.STAGES[:7])
        assert calls_3 == {"runner": 1, "classification": 1}
        assert out_3.outputs["classification"]["durable_replay_status"] == "duplicate"

        # Leg 4 (same-graph restart #3): EVERY stage replays with calls == 0!
        ctrl_4 = wiring.LiveCampaignStageController(
            controller=box.controller, driver=box.owner.driver, graph_version=1
        )
        calls_4: dict[str, int] = {}
        out_4 = ctrl_4.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_4,
            ),
            seed=seed,
        )
        assert out_4.status == "complete"
        assert out_4.replayed == sr.STAGES
        assert out_4.executed == ()
        assert calls_4 == {}
        assert out_4.outputs == out_3.outputs

        entries = _assert_all_receipts_content_addressed(ctrl_4.store)
        nine_stage_entries = [
            (n, b) for n, b in entries if b["graph"] == ctrl_4.graph.digest
        ]
        assert len(nine_stage_entries) == 9
        assert {b["stage"] for _, b in nine_stage_entries} == set(sr.STAGES)
        assert _intent_files(ctrl_4.store) == []
    finally:
        rt_bundle[0].close()
        rt_bundle[1].close()
        _close_build_box(box)


def test_full_nine_stage_graph_upgrade_carry_forward_and_deployment_fence(
    tmp_path, monkeypatch
):
    build_root = tmp_path / "build_side"
    rt_root = tmp_path / "runner_side"
    build_root.mkdir()
    rt_root.mkdir()
    box = _build_box_fixture(build_root)
    rt_bundle = _runtime(rt_root, monkeypatch)
    assert rt_bundle[0].recover().status == "recovered"
    try:
        iteration = box.selected.transition_id
        seed = {"campaign_iteration": iteration, "mode": "upgrade_test"}

        # Run stages 1..5 on graph v1, then stop-latch before correctness.
        ctrl_v1 = wiring.LiveCampaignStageController(
            controller=box.controller, driver=box.owner.driver, graph_version=1
        )
        calls_v1: dict[str, int] = {}
        out_v1 = ctrl_v1.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_v1,
                stop_after="build",
                latch=ctrl_v1.latch,
            ),
            seed=seed,
        )
        assert out_v1.status == "stopped"
        assert out_v1.executed == sr.STAGES[:5]

        # Upgrade refuses cross-deployment carry, downgrade, and unreceipted stages.
        with pytest.raises(sr.ReceiptRefused, match="deployment identity"):
            ctrl_v1.upgrade_graph(
                new_version=2,
                iteration=iteration,
                carry_stages=sr.STAGES[:5],
                reason="forged deployment",
                deployment_identity="dep-FORGED",
            )
        with pytest.raises(sr.ReceiptRefused, match="strictly newer"):
            ctrl_v1.upgrade_graph(
                new_version=1,
                iteration=iteration,
                carry_stages=sr.STAGES[:5],
                reason="no-op version",
            )
        with pytest.raises(sr.ReceiptRefused, match="no 'correctness' receipt"):
            ctrl_v1.upgrade_graph(
                new_version=2,
                iteration=iteration,
                carry_stages=sr.STAGES[:6],
                reason="cannot carry uncompleted stage",
            )

        # Valid versioned carry-forward v1 -> v2 preserving exact deployment identity.
        ctrl_v2, carry_name = ctrl_v1.upgrade_graph(
            new_version=2,
            iteration=iteration,
            carry_stages=sr.STAGES[:5],
            reason="graph v2 adds hardened correctness+attribution contract",
        )
        carry_path = ctrl_v1.store.carries / f"{carry_name}.json"
        carry_body = json.loads(carry_path.read_text())
        assert carry_body["schema"] == sr.CARRY_SCHEMA
        assert carry_body["from_version"] == 1
        assert carry_body["to_version"] == 2
        assert carry_body["deployment_identity"] == ctrl_v1.deployment_identity
        assert set(carry_body["carried"]) == set(sr.STAGES[:5])

        # Resume on graph v2: stages 1..5 replay with 0 calls; stages 6..9 execute ONCE!
        ctrl_v2.latch.clear()
        calls_v2: dict[str, int] = {}
        out_v2 = ctrl_v2.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_v2,
            ),
            seed=seed,
        )
        assert out_v2.status == "complete"
        assert out_v2.replayed == sr.STAGES[:5]
        assert out_v2.executed == sr.STAGES[5:]
        assert all(calls_v2.get(s, 0) == 0 for s in sr.STAGES[:5])
        assert calls_v2 == {
            "correctness": 1,
            "attribution": 1,
            "runner": 1,
            "classification": 1,
        }

        # Re-run on graph v2: ALL 9 stages replay with calls == 0!
        calls_v2_replay: dict[str, int] = {}
        out_v2_again = ctrl_v2.run_iteration(
            iteration,
            _nine_stage_executors(
                build_box=box,
                runtime_bundle=rt_bundle,
                calls=calls_v2_replay,
            ),
            seed=seed,
        )
        assert out_v2_again.status == "complete"
        assert out_v2_again.replayed == sr.STAGES
        assert out_v2_again.executed == ()
        assert calls_v2_replay == {}
    finally:
        rt_bundle[0].close()
        rt_bundle[1].close()
        _close_build_box(box)


def test_interrupted_intent_tampering_stop_latch_reconcile_and_foreign_deployment(
    tmp_path,
):
    store = sr.ReceiptStore(tmp_path / "state")
    latch = sr.StopLatch(tmp_path / "state" / "stage-stop.json")
    graph = sr.StageGraph(1, "dep-A", stages=("assignment", "planner", "critic"))
    calls: list[str] = []

    def fail_planner(_inputs):
        calls.append("planner")
        raise RuntimeError("crash in planner")

    with pytest.raises(RuntimeError, match="crash in planner"):
        sr.StageRunner(store, graph, latch).run(
            "it-fence",
            {
                "assignment": lambda _i: calls.append("assignment") or {"ok": 1},
                "planner": fail_planner,
                "critic": lambda _i: calls.append("critic") or {"ok": 3},
            },
        )
    assert calls == ["assignment", "planner"]

    # Tampering the intent file fails closed even when recovery_fns is supplied!
    intent_path = store.intent_path(graph=graph, iteration="it-fence", stage="planner")
    original_bytes = intent_path.read_bytes()
    forged = json.loads(original_bytes)
    forged["input_digest"] = "0" * 64
    intent_path.write_text(json.dumps(forged))
    with pytest.raises(sr.ReceiptRefused, match="interrupted intent input"):
        sr.StageRunner(store, graph, latch).run(
            "it-fence",
            {s: (lambda _i: {"s": s}) for s in graph.stages},
            recovery_fns={"planner": lambda _i, _intent: {"reconciled": True}},
        )

    # Restore valid intent, set stop latch: native recovery reconciles in-flight planner,
    # receipts it, and then stops cleanly BEFORE unstarted critic!
    intent_path.write_bytes(original_bytes)
    latch.request("graceful stop during recovery")
    rec_calls: list[str] = []
    out = sr.StageRunner(store, graph, latch).run(
        "it-fence",
        {
            "assignment": lambda _i: pytest.fail("assignment must replay"),
            "planner": lambda _i: pytest.fail("planner must use recovery_fn"),
            "critic": lambda _i: pytest.fail("critic must stop on latch"),
        },
        recovery_fns={
            "planner": lambda _i, intent: rec_calls.append(intent["stage"])
            or {"reconciled": True}
        },
    )
    assert out.status == "stopped"
    assert out.replayed == ("assignment",)
    assert out.executed == ("planner",)
    assert out.stop_reason == "stop latched before critic"
    assert rec_calls == ["planner"]
    assert not intent_path.exists()

    # Foreign deployment identity refuses replaying those receipts.
    foreign = sr.StageGraph(1, "dep-FOREIGN", stages=graph.stages)
    with pytest.raises(sr.ReceiptRefused, match="foreign deployment"):
        sr.StageRunner(store, foreign, latch).run(
            "it-fence", {s: (lambda _i: {}) for s in foreign.stages}
        )


def test_live_source_build_accounted_planner_without_receipt_stays_fenced_never_relaunches(
    tmp_path, monkeypatch
):
    """If planner child is durably accounted in controller but crashed before stage
    receipt publish, native recovery refuses relaunching planner."""
    box = _build_box_fixture(tmp_path)
    try:
        invoke_calls = {"count": 0}
        real_invoke = box.owner.actor_consumer._invoke
        real_finish = box.owner.actor_consumer._finish

        def spy_invoke(*args, **kwargs):
            invoke_calls["count"] += 1
            return real_invoke(*args, **kwargs)

        def crash_after_planner_finish(reservation, outcome, disposition):
            real_finish(reservation, outcome, disposition)
            if disposition == "proposal_ready":
                raise RuntimeError("simulated crash after planner finish, before receipt")

        monkeypatch.setattr(box.owner.actor_consumer, "_invoke", spy_invoke)
        monkeypatch.setattr(box.owner.actor_consumer, "_finish", crash_after_planner_finish)

        with pytest.raises(RuntimeError, match="before receipt"):
            _execute_build_box(box)
        assert invoke_calls["count"] == 1
        assert [
            c["role"] for c in box.controller.unified_driver_children(box.selected.transition_id)
        ] == ["planner"]

        # Restore normal finish; neither naive retry nor recovery may relaunch planner!
        monkeypatch.setattr(box.owner.actor_consumer, "_finish", real_finish)
        with pytest.raises(sr.ReceiptRefused, match="reconcile its owner"):
            _execute_build_box(box)
        with pytest.raises(
            source_build_execution.SourceBuildExecutionUncertain,
            match="planner child is already durably accounted",
        ):
            box.owner.execute_selected(
                box.selected,
                source_worktree=box.snapshot,
                source_commit=box.head,
                materialized_source=None,
                build_plan=box.plan,
                candidate_id="akc-v2-fixture",
                output_binary=Path(box.plan.build_dir.path) / "fixture",
                toolchain="cmake fixture",
                libraries={},
                linkage_sha256="c" * 64,
                log_path=box.stage.log_path_for(box.plan),
                configure_timeout_s=30,
                build_timeout_s=30,
                env={"PATH": os.environ["PATH"], "LANG": "C"},
                sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(),
                settle=True,
                recover=True,
            )
        assert invoke_calls["count"] == 1  # planner NEVER relaunched!
    finally:
        _close_build_box(box)



def _verification_campaign(tmp_path):
    controller = SimpleNamespace(
        store=tmp_path,
        resolved=SimpleNamespace(campaign_id="campaign"),
        config_digest="config",
        config_generation=1,
    )
    return wiring.LiveCampaignStageController(controller=controller)


def _verification_turn(tmp_path, judge):
    return wiring.CampaignVerificationTurn(
        judge=judge,
        forum=agentv.RunScopedForum(tmp_path / "forum.jsonl", "campaign", "child"),
        ledger=agentv.GpuCreditLedger(20, 5),
        worker_id="verifier",
        hypothesis_key="reverse",
        parents={"root": None, "child": "root"},
        verified_speedups={"root": "1.25"},
        speedup_ratio=1.5,
        verification_cost=2,
        queue_depth=2,
    )


@pytest.mark.parametrize("cached", [True, False])
def test_campaign_isolated_judge_gates_candidate(tmp_path, cached):
    candidate = tmp_path / "candidate.py"
    source = "def kernel(shape, values, dtype):\n    return values[::-1]\n"
    if cached:
        source = (
            "cached = None\n"
            "def kernel(shape, values, dtype):\n"
            "    global cached\n"
            "    if cached is None:\n"
            "        cached = values[::-1]\n"
            "    return cached\n"
        )
    candidate.write_text(source, encoding="utf-8")
    visited = []

    def reference(shape, values, dtype):
        visited.append(shape)
        return values[::-1]

    judge = wiring.KdaVerification.isolated(
        "reverse-v1", candidate, reference, [(2,)], [(3,)], "fp32",
    )
    turn = _verification_turn(tmp_path, judge)
    campaign = _verification_campaign(tmp_path)
    stages = {stage: lambda _: {"status": "executed"} for stage in campaign.graph.stages}
    result = campaign.run_iteration("turn", stages, verification_turn=turn)

    assert visited == ([(2,), (2,)] if cached else [(2,), (2,), (3,), (3,)])
    verification = result.outputs["correctness"]["campaign_verification"]
    assert verification["passed"] is (not cached)
    assert result.outputs["classification"]["status"] == ("skipped" if cached else "executed")
    assert turn.forum.list_posts()[0]["status"] == ("failed" if cached else "passed")
    if cached:
        assert verification["lineage_rewards"] == {}


def test_campaign_graph_verification_accounts_once_on_receipt_replay(tmp_path, monkeypatch):
    events = []

    class Graph:
        def overwrite_input(self, values):
            self.values = values

        def replay(self):
            events.append("launch")
            return self.values

    def settle(seconds):
        events.append("settle")
        return seconds

    monkeypatch.setattr(kda, "thermal_settle", settle)
    judge = wiring.KdaVerification.graph_replay(
        "graph-v1", Graph(), (1,), (2,), tuple, "int8", settle_seconds=6,
    )
    turn = _verification_turn(tmp_path, judge)
    stages = {stage: lambda _: {} for stage in wiring.FULL_CAMPAIGN_STAGES}
    outcome = _verification_campaign(tmp_path).run_iteration(
        "turn", stages, verification_turn=turn,
    )
    verification = outcome.outputs["correctness"]["campaign_verification"]
    assert verification["thermal_settle_s"] == 6
    assert (verification["rtol"], verification["atol"]) == kda.DTYPE_TOLERANCES["int8"]
    assert verification["verification_debit"] == "3.00"
    assert turn.ledger.verification_spent == 3
    assert turn.ledger.remaining == 17
    assert verification["lineage_rewards"] == {"root": "0.25", "child": "0.25"}
    assert turn.forum.best_verified_post() == verification["forum_post"]
    assert verification["forum_post"]["parent_sha"] == "root"

    replay = _verification_campaign(tmp_path).run_iteration(
        "turn", stages, verification_turn=turn,
    )
    assert replay.replayed == wiring.FULL_CAMPAIGN_STAGES
    assert replay.outputs == outcome.outputs
    assert turn.ledger.verification_spent == 3
    assert turn.forum.list_posts() == [verification["forum_post"]]
    assert events == ["settle", "launch", "launch"]
