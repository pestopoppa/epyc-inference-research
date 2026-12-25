"""Hermetic connector tests; fake provider facts are not live containment proof."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import pytest

from . import campaign_control
from . import driver_execution as de
from . import experiment_plan
from . import lifecycle_observation as lo
from .. import journal as journal_module
from . import planned_serving
from . import observation_binding as ob
from . import scheduling
from . import unified_driver
from . import unified_worker
from . import worker_lifecycle as wl
from ..loop_test_support.unified_driver_fixtures import runtime_driver
from ..loop_test_support.unified_planner_fixtures import scheduler
from ..loop_test_support.driver_execution_fixtures import (
    _as_observed_v2,
    _command,
    _observation_configuration,
    _owned_stack,
    _resume,
    _run_real_controller_child_v2_capture_and_restart,
)




class FixtureScoredParentEvidenceProducer(de.UnknownParentEvidenceProducer):
    """Fixture-only scorer deriving passes from captured parent-owned facts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixture_placement = {}

    def _record_target(self, binding_key, binding, target):
        super()._record_target(binding_key, binding, target)
        actual = sorted(os.sched_getaffinity(target["pid"]))
        if (actual != list(binding.held_claim["logical_cpus"])
                or actual != list(binding.requested_effective_state["logical_cpus"])):
            raise de.DriverExecutionRefused(
                "fixture target affinity differs from parent claim/request")
        self._fixture_placement[binding_key] = unified_worker._digest({
            "pid": target["pid"], "start_ticks": target["start_ticks"],
            "logical_cpus": actual, "binding_ref": target["binding_ref"]})

    def _reopen_fixture_observation(self, binding):
        matches = []
        for path in sorted(Path(self.prepared.artifact_root).glob("*.json"))[:128]:
            if path.stat().st_size > 4 * 1024 * 1024:
                continue
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if (row.get("schema") == lo.OBSERVATION_SCHEMA
                    and row.get("observation_id") == binding.observation_id):
                matches.append(lo.validate_observation(row))
        if len(matches) != 1:
            raise de.DriverExecutionRefused(
                "fixture parent cannot reopen one exact lifecycle observation")
        return matches[0]

    def _completion_for(self, fence, observation):
        matches = [(key, binding) for key, binding in self._bindings.items()
                   if key[2:] == (fence.unit_id, fence.process_generation_id,
                                  fence.fence_id)]
        if len(matches) != 1:
            raise de.DriverExecutionRefused(
                "fixture scoring lacks one exact parent observation binding")
        key, binding = matches[0]
        target = self._targets.get(key)
        placement_ref = self._fixture_placement.get(key)
        requests = observation.get("requests")
        unit = next(item for item in self.plan.expected_units
                    if item.unit_id == fence.unit_id)
        prompts = {item["prompt_id"]: item
                   for item in self.prepared.prompts.to_dict()["prompts"]}
        exact_requests = isinstance(requests, (list, tuple)) \
            and tuple(row.get("prompt_id") for row in requests) == unit.expected_prompt_ids \
            and all(row.get("request_sha256") == prompts[row["prompt_id"]]["request_digest"]
                    and row.get("predicted_n") == prompts[row["prompt_id"]]["n_predict"]
                    and row.get("terminal") is True and row.get("error") is None
                    for row in requests if hasattr(row, "get"))
        lifecycle_record = self._reopen_fixture_observation(binding)
        clean_overlap = all(
            not interval["potential_foreign_overlap"]
            for interval in lifecycle_record["intervals"]
            if interval["phase"] in {"load", "placement", "warmup",
                                     "measurement", "teardown"})
        if (target is None or placement_ref is None
                or target["worker_binding"] != binding.worker_binding
                or target["binding_ref"] == ""
                or observation.get("process_pid") != target["pid"]
                or not exact_requests or not clean_overlap):
            raise de.DriverExecutionRefused(
                "fixture scoring parent facts do not bind a completed target")
        response_ref = "fixture-only-parent-evidence:" + unified_worker._digest({
            "fence_id": fence.fence_id, "binding": binding.to_dict(),
            "target": unified_worker._plain(target),
            "observation": unified_worker._plain(observation)})
        contention_ref = "fixture-only-parent-evidence:" + lifecycle_record["content_sha256"]
        witnesses = {
            "native-capture-v1": experiment_plan.Witness("pass", response_ref),
            "contention": experiment_plan.Witness("pass", contention_ref),
            "placement": experiment_plan.Witness(
                "pass", "fixture-only-parent-evidence:" + placement_ref)}
        witnesses["residency"] = experiment_plan.Witness("unknown", None)
        return planned_serving.StageCompletion(
            fence.fence_id, True, witnesses, "clean", None)








def _open_fds():
    result = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            result[int(name)] = os.readlink(f"/proc/self/fd/{name}")
        except FileNotFoundError:
            pass
    return result


def test_driver_requires_concrete_parent_observation_verifiers(tmp_path, monkeypatch):
    driver, controller, _lifecycle, _engine = _owned_stack(tmp_path, monkeypatch)
    try:
        with pytest.raises(de.DriverExecutionRefused, match="concrete parent"):
            de.UnifiedDriverExecution(
                driver=driver, controller=controller, observation_verifiers=object())
        connector = de.UnifiedDriverExecution(
            driver=driver, controller=controller,
            observation_verifiers=ob.ParentObservationVerifiers())
        connector.close()
    finally:
        controller.close()








def test_native_sample_admission_precedes_thread_provider_and_child(tmp_path, monkeypatch):
    from dataclasses import replace
    from . import serving
    driver, controller, lifecycle, _ = _owned_stack(tmp_path, monkeypatch)
    try:
        outcome = driver.tick(now=1.0)
        prepared, _ = _as_observed_v2(driver.materialize_runtime(outcome), serving._measure_once)
        configuration = _observation_configuration(prepared)
        required = ob.validate_planned_sample_capacity(configuration,
            max_stage_seconds=prepared.max_stage_seconds,
            teardown_seconds=prepared.teardown_seconds)
        insufficient = replace(configuration, budgets={**configuration.budgets, "max_samples": required - 1})
        authority = unified_worker.ParentUnitEvidenceAuthority(max_records=32)
        def forbidden(*_args, **_kwargs):
            pytest.fail("undersized observation reached thread, provider or launch")
        with monkeypatch.context() as patch:
            patch.setattr(threading, "Thread", forbidden)
            patch.setattr(lifecycle.provider, "authorize", forbidden)
            patch.setattr(wl.subprocess, "Popen", forbidden)
            with pytest.raises(ob.ObservationBindingError, match="sample capacity insufficient"):
                de.UnknownParentEvidenceProducer(authority, prepared, lifecycle, insufficient)
        producer = de.UnknownParentEvidenceProducer(authority, prepared, lifecycle, configuration)
        assert producer._thread.ident is None
        assert producer.prepared == prepared
        assert insufficient.budgets["max_samples"] == required - 1
    finally:
        controller.close()




def test_real_controller_child_v2_capture_and_restart(tmp_path, monkeypatch):
    """Fixture-scored path retained for the actual registered ROOT projector probe."""
    _run_real_controller_child_v2_capture_and_restart(
        tmp_path, monkeypatch, producer_type=FixtureScoredParentEvidenceProducer)
    rows = journal_module.Journal(str(tmp_path / "controller" / "journal")).read_all()
    native = [row.payload["carrier"] for row in rows
              if row.kind == journal_module.KIND_PLANNED_SERVING_ARM_CAPTURED]
    assert len(native) == 2 and all(row["status"] == "measurement" for row in native)
    for carrier in native:
        assert carrier["admissible_view"]["complete"] is True
        for selected in carrier["admissible_view"]["selected_rows"]:
            assert all(witness["status"] == "pass" and witness["ref"].startswith(
                "fixture-only-parent-evidence:")
                for name, witness in selected["witnesses"].items()
                if name in {"native-capture-v1", "contention", "placement"})


def test_real_controller_child_v2_diagnostic_retention(tmp_path, monkeypatch):
    """Unknown parent evidence remains diagnostic and is never silently upgraded."""
    _run_real_controller_child_v2_capture_and_restart(
        tmp_path, monkeypatch, producer_type=de.UnknownParentEvidenceProducer)
    rows = journal_module.Journal(str(tmp_path / "controller" / "journal")).read_all()
    native = [row.payload["carrier"] for row in rows
              if row.kind == journal_module.KIND_PLANNED_SERVING_ARM_CAPTURED]
    assert len(native) == 2
    assert all(row["status"] == "diagnostic"
               and row["diagnostic_reason"] == "zero scored independent launches"
               for row in native)
    for carrier in native:
        reasons = carrier["admissible_view"]["rejection_reasons"]
        assert reasons and all(any(
            "required witness native-capture-v1 is not passed with a ref" in reason
            for reason in unit_reasons) for unit_reasons in reasons.values())


def test_nonzero_owned_terminal_is_charged_once_without_native_acceptance(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, engine = _owned_stack(
        tmp_path, monkeypatch, return_code=7)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    calls = {"lifecycle": 0}
    real_run = lifecycle.run_stage

    def count_run(*args, **kwargs):
        calls["lifecycle"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(lifecycle, "run_stage", count_run)
    real_stop = de.UnknownParentEvidenceProducer.stop_and_join

    def stop_then_report(*args, **kwargs):
        real_stop(*args, **kwargs)
        raise RuntimeError("injected producer shutdown report")

    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "stop_and_join", stop_then_report)
    try:
        issued = driver.tick(now=1.0)
        receipt = connector.execute(issued)
        assert receipt.settlement_request["outcome"] == "failed"
        assert receipt.native_measurement_ids == ()
        assert receipt.result_reference is None
        assert receipt.terminal["return_code"] == 7
        assert engine.accounting_view().receipt_count == 1
        assert connector.execute(issued).to_dict() == receipt.to_dict()
        assert calls == {"lifecycle": 1}
        assert engine.accounting_view().receipt_count == 1
    finally:
        connector.close()
        controller.close()


def test_accepted_terminal_with_stopped_producer_error_is_coherent_failed_receipt(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    original = de.UnknownParentEvidenceProducer.stop_and_join

    def stop_then_report(producer, *args, **kwargs):
        original(producer, *args, **kwargs)
        raise RuntimeError("producer reported after stopping")

    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "stop_and_join", stop_then_report)
    try:
        issued = driver.tick(now=1.0)
        receipt = connector.execute(issued)
        assert receipt.terminal["accepted"] is True
        assert receipt.result_reference is not None
        assert receipt.native_measurement_ids == ()
        assert receipt.settlement_request["outcome"] == "failed"
        assert de.DriverExecutionReceipt.from_dict(receipt.to_dict()) == receipt
        assert connector.execute(issued).to_dict() == receipt.to_dict()
        assert engine.accounting_view().receipt_count == 1
    finally:
        connector.close()
        controller.close()


def test_unresolved_producer_thread_fences_successor_after_charging_attempt(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    original_run = de.UnknownParentEvidenceProducer._run
    original_stop = de.UnknownParentEvidenceProducer.stop_and_join
    release = threading.Event()
    calls = {"stop": 0}

    def blocked_after_work(producer):
        original_run(producer)
        release.wait(2)

    def bounded_stop(producer, *_args, **_kwargs):
        calls["stop"] += 1
        return original_stop(producer, timeout=0.02)

    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "_run", blocked_after_work)
    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "stop_and_join", bounded_stop)
    try:
        first = driver.tick(now=1.0)
        receipt = connector.execute(first)
        assert receipt.terminal["accepted"] is True
        assert receipt.settlement_request["outcome"] == "failed"
        assert engine.accounting_view().receipt_count == 1
        assert connector.execute(first).to_dict() == receipt.to_dict()
        successor = unified_driver.DriverOutcome(
            first.status, first.reasons, "f" * 64,
            unified_driver._thaw(first.selection))
        with pytest.raises(de.DriverExecutionUncertain, match="remains alive"):
            connector.execute(successor)
        assert engine.accounting_view().receipt_count == 1
        with pytest.raises(de.DriverExecutionUncertain, match="teardown remains unresolved"):
            connector.close()
        assert connector.execute(first).to_dict() == receipt.to_dict()
        release.set()
        connector.close()
        with pytest.raises(de.DriverExecutionRefused, match="closed"):
            connector.execute(first)
    finally:
        release.set()
        if not connector._closed:
            connector.close()
        controller.close()
    assert calls["stop"] >= 2


def test_partially_started_live_producer_is_retained_until_close_retry(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, _engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    original_run = de.UnknownParentEvidenceProducer._run
    original_start = de.UnknownParentEvidenceProducer.start
    original_stop = de.UnknownParentEvidenceProducer.stop_and_join
    release = threading.Event()

    def blocked_after_work(producer):
        original_run(producer)
        release.wait(2)

    def start_then_fail(producer):
        original_start(producer)
        raise RuntimeError("producer failed after thread start")

    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "_run", blocked_after_work)
    monkeypatch.setattr(de.UnknownParentEvidenceProducer, "start", start_then_fail)
    monkeypatch.setattr(
        de.UnknownParentEvidenceProducer, "stop_and_join",
        lambda producer, *_args, **_kwargs: original_stop(producer, timeout=0.02))
    try:
        with pytest.raises(RuntimeError, match="after thread start"):
            connector.execute(issued)
        assert connector._successor_fence is not None
        assert len(connector._unresolved_producers) == 1
        with pytest.raises(de.DriverExecutionUncertain, match="teardown remains unresolved"):
            connector.close()
        release.set()
        connector.close()
    finally:
        release.set()
        if not connector._closed:
            connector.close()
        controller.close()


def test_pause_refusal_has_no_acquisition_and_same_issue_can_resume(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    try:
        issued = driver.tick(now=1.0)
        assert _command(controller, "pause", "pause-before-worker")["completed"]
        assert controller.worker_attempt_status(
            request_id="unseen-request", plan_digest="1" * 64,
            lineage_id="unseen-lineage", stage_id="unseen-stage") == "unknown"
        with pytest.raises(campaign_control.ControlRefused, match="admission is closed"):
            connector.execute(issued)
        assert connector._launched == set()
        assert controller._acquisition_projection.pending is None
        assert controller._worker_projection.active == {}
        assert _command(controller, "resume", "resume-before-worker")["completed"]
        receipt = connector.execute(issued)
        assert receipt.settlement_request["outcome"] == "invalid"
        assert engine.accounting_view().receipt_count == 1
    finally:
        connector.close()
        controller.close()


def test_invocation_fds_close_when_stage_request_or_producer_start_fails(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, _engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    # Materialization pins the controller-owned artifact root once; this descriptor
    # is intentionally lifetime-scoped and is not an invocation channel.
    driver.materialize_runtime(issued)
    baseline = _open_fds()
    original_request = unified_worker.PlannedWorkerInvocation.stage_request
    original_start = de.UnknownParentEvidenceProducer.start
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(
                unified_worker.PlannedWorkerInvocation, "stage_request",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    ValueError("injected request failure")))
            with pytest.raises(ValueError, match="request failure"):
                connector.execute(issued)
        assert _open_fds() == baseline

        with monkeypatch.context() as scoped:
            def start_then_fail(producer):
                original_start(producer)
                raise RuntimeError("injected producer failure")

            scoped.setattr(
                de.UnknownParentEvidenceProducer, "start",
                start_then_fail)
            with pytest.raises(RuntimeError, match="producer failure"):
                connector.execute(issued)
        assert _open_fds() == baseline
        assert connector._launched == set()
        assert original_request is unified_worker.PlannedWorkerInvocation.stage_request
        assert original_start is de.UnknownParentEvidenceProducer.start
        assert connector.execute(issued).settlement_request["outcome"] == "invalid"
    finally:
        connector.close()
        controller.close()


def test_concurrent_duplicate_submission_runs_one_controller_owned_worker(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    entered, release = threading.Event(), threading.Event()
    calls = []
    original = lifecycle._wait_outcome

    def blocking_wait(*args, **kwargs):
        calls.append("worker")
        entered.set()
        assert release.wait(2)
        return original(*args, **kwargs)

    monkeypatch.setattr(lifecycle, "_wait_outcome", blocking_wait)
    results, errors = [], []

    def execute():
        try:
            results.append(connector.execute(issued))
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=execute)
    second = threading.Thread(target=execute)
    try:
        first.start()
        assert entered.wait(2)
        assert controller._worker_run_active is True
        assert controller.publish_snapshot()["active_worker"] is not None
        second.start()
        time.sleep(0.02)
        assert second.is_alive()
        release.set()
        first.join(3)
        second.join(3)
        assert not errors and len(results) == 2
        assert results[0].to_dict() == results[1].to_dict()
        assert calls == ["worker"]
        assert engine.accounting_view().receipt_count == 1
        assert controller._worker_run_active is False
    finally:
        release.set()
        first.join(3)
        second.join(3)
        connector.close()
        controller.close()


def test_close_waits_for_active_execute_and_then_fences_new_submission(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, _engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    original = lifecycle._wait_outcome

    def blocking_wait(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(*args, **kwargs)

    monkeypatch.setattr(lifecycle, "_wait_outcome", blocking_wait)
    results, errors = [], []

    def execute():
        try:
            results.append(connector.execute(issued))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=execute)
    closer = threading.Thread(target=lambda: (connector.close(), closed.set()))
    try:
        worker.start()
        assert entered.wait(2)
        closer.start()
        time.sleep(0.02)
        assert not closed.is_set()
        release.set()
        worker.join(3)
        closer.join(3)
        assert not errors and len(results) == 1 and closed.is_set()
        with pytest.raises(de.DriverExecutionRefused, match="closed"):
            connector.execute(issued)
    finally:
        release.set()
        worker.join(3)
        closer.join(3)
        connector.close()
        controller.close()


def test_selected_runtime_reaches_native_journal_invalid_accounting_and_replay(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    try:
        issued = driver.tick(now=1.0)
        receipt = connector.execute(issued)
        assert receipt.settlement_request["outcome"] == "invalid"
        assert len(receipt.native_measurement_ids) == 2
        assert all(controller.native_capture(item) is not None
                   for item in receipt.native_measurement_ids)
        assert engine.accounting_view().receipt_count == 1
        entries = controller._journal.read_all()
        assert any(item.kind == journal_module.KIND_WORKER_ACQUISITION for item in entries)
        assert any(item.kind == journal_module.KIND_WORKER_LIFECYCLE for item in entries)
        assert controller.publish_snapshot()["active_worker"] is None
        assert controller._worker_run_active is False
        assert controller.worker_attempt_status(
            request_id=receipt.request_id, plan_digest=receipt.terminal["plan_digest"],
            lineage_id=receipt.lineage_id, stage_id=receipt.stage_id) == "terminal"
        assert connector.execute(issued).to_dict() == receipt.to_dict()
        assert engine.accounting_view().receipt_count == 1
    finally:
        connector.close()
        controller.close()

    replay_engine = scheduling.SchedulerEngine(
        engine.config, scheduling.initial_state(engine.config, driver.resolved.campaign_id))
    with campaign_control.CampaignController(
            driver.resolved, tmp_path / "controller", snapshot_version=3,
            scheduler_engine=replay_engine) as replayed:
        assert replay_engine.accounting_view().receipt_count == 1
        assert replayed.worker_attempt_status(
            request_id=receipt.request_id, plan_digest=receipt.terminal["plan_digest"],
            lineage_id=receipt.lineage_id, stage_id=receipt.stage_id) == "unknown"
        duplicate = de.UnifiedDriverExecution.retry_durable(replayed, receipt)
        assert duplicate["status"] == "duplicate"
        assert replay_engine.accounting_view().receipt_count == 1


def test_default_missing_provider_is_safe_to_retry_without_acquisition(
        tmp_path, monkeypatch):
    driver, _old, enrolled, _target, _digest = runtime_driver(git_source=True)
    base, _ = scheduler()
    config = scheduling.SchedulerConfig.from_dict(
        base.to_dict() | {"config_id": enrolled.campaign_id})
    engine = scheduling.SchedulerEngine(
        config, scheduling.initial_state(config, enrolled.campaign_id))
    with campaign_control.CampaignController(
            enrolled, tmp_path / "controller", snapshot_version=3,
            scheduler_engine=engine, readiness_check=lambda: (True, None)) as controller:
        _resume(controller, enrolled.campaign_id)
        driver.controller, driver.scheduler = controller, engine
        connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
        issued = driver.tick(now=1.0)
        real_stop = de.UnknownParentEvidenceProducer.stop_and_join

        def noisy_stop(*args, **kwargs):
            real_stop(*args, **kwargs)
            raise RuntimeError("secondary producer stop failure")

        monkeypatch.setattr(de.UnknownParentEvidenceProducer, "stop_and_join", noisy_stop)
        for _ in range(2):
            with pytest.raises(wl.WaitingAuthority, match="provider is unavailable"):
                connector.execute(issued)
        assert engine.accounting_view().receipt_count == 0
        assert controller._native_records == {}
        assert connector._launched == set()
        assert controller._acquisition_projection.pending is None
        assert controller._worker_projection.active == {}
        connector.close()


def test_ambiguous_authorization_never_relaunches_without_reconciliation(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    provider = controller._lifecycle_provider
    original_authorize = provider.authorize
    provider.authorize = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        TimeoutError("test authorization reply lost"))
    try:
        with pytest.raises(de.DriverExecutionUncertain, match="exact terminal recovery"):
            connector.execute(issued)
        with pytest.raises(de.DriverExecutionUncertain, match="not rerun"):
            connector.execute(issued)
        assert controller._acquisition_projection.pending is not None
        assert engine.accounting_view().receipt_count == 0
        provider.authorize = original_authorize
        assert controller.reconcile_workers() is None
        assert controller._acquisition_projection.pending is None
        with pytest.raises(de.DriverExecutionUncertain, match="not rerun"):
            connector.execute(issued)
    finally:
        provider.authorize = original_authorize
        connector.close()
        controller.close()


def test_exact_provider_denial_is_durable_and_safe_to_retry(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    provider = controller._lifecycle_provider
    original_authorize = provider.authorize
    calls = {"authorize": 0}

    def deny_once(request, container_id, deadline):
        calls["authorize"] += 1
        if calls["authorize"] == 1:
            return wl.AuthorizationDenied(
                request.request_id, container_id, "test capacity unavailable")
        return original_authorize(request, container_id, deadline)

    provider.authorize = deny_once
    try:
        with pytest.raises(wl.WaitingAuthority, match="capacity unavailable"):
            connector.execute(issued)
        assert connector._launched == set()
        assert controller._acquisition_projection.pending is None
        selection = scheduling.Selection.from_dict(issued.selection)
        assert controller.worker_attempt_status(
            request_id=selection.proposal.proposal_id,
            plan_digest=driver.materialize_runtime(issued).plan.digest,
            lineage_id=f"driver:{issued.transition_id}",
            stage_id=f"runtime:{issued.transition_id}") == "not_acquired"
        receipt = connector.execute(issued)
        assert receipt.terminal["worker_generation"] == 2
        assert engine.accounting_view().receipt_count == 1
        acquisition_rows = [
            item.payload for item in controller._journal.read_all()
            if item.kind == journal_module.KIND_WORKER_ACQUISITION]
        assert [row["phase"] for row in acquisition_rows[:2]] == ["INTENT", "RESOLVED"]
        assert acquisition_rows[1]["data"]["outcome"] == "denied"
        assert lifecycle._worker_generation == 2
    finally:
        provider.authorize = original_authorize
        connector.close()
        controller.close()


def test_denial_proof_does_not_cross_controller_incarnation_or_iterate_history(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    prepared = driver.materialize_runtime(issued)
    selection = scheduling.Selection.from_dict(issued.selection)
    provider = controller._lifecycle_provider
    provider.authorize = lambda request, container_id, _deadline: wl.AuthorizationDenied(
        request.request_id, container_id, "test denied")
    with pytest.raises(wl.WaitingAuthority, match="test denied"):
        connector.execute(issued)
    assert controller.worker_attempt_status(
        request_id=selection.proposal.proposal_id, plan_digest=prepared.plan.digest,
        lineage_id=f"driver:{issued.transition_id}",
        stage_id=f"runtime:{issued.transition_id}") == "not_acquired"
    connector.close()
    controller.close()

    replay_engine = scheduling.SchedulerEngine(
        engine.config, scheduling.initial_state(engine.config, driver.resolved.campaign_id))
    with campaign_control.CampaignController(
            driver.resolved, tmp_path / "controller", snapshot_version=3,
            scheduler_engine=replay_engine) as replayed:
        class NonIterableAttemptIndex(set):
            def __iter__(self):
                raise AssertionError("logical-attempt lookup must not iterate history")

        replayed._worker_historical_logical_attempts = NonIterableAttemptIndex(
            replayed._worker_historical_logical_attempts)
        assert replayed.worker_attempt_status(
            request_id=selection.proposal.proposal_id, plan_digest=prepared.plan.digest,
            lineage_id=f"driver:{issued.transition_id}",
            stage_id=f"runtime:{issued.transition_id}") == "unknown"


def test_lost_settlement_reply_retries_native_and_accounting_without_execution(
        tmp_path, monkeypatch):
    driver, controller, lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    issued = driver.tick(now=1.0)
    original = controller.unified_driver_settle
    calls = {"settle": 0, "lifecycle": 0}
    real_run = lifecycle.run_stage

    def count_run(*args, **kwargs):
        calls["lifecycle"] += 1
        return real_run(*args, **kwargs)

    def lose_reply(value):
        result = original(value)
        calls["settle"] += 1
        if calls["settle"] == 1:
            raise OSError("reply lost after durable settlement")
        return result

    monkeypatch.setattr(lifecycle, "run_stage", count_run)
    monkeypatch.setattr(controller, "unified_driver_settle", lose_reply)
    try:
        with pytest.raises(de.DriverExecutionUncertain, match="settlement"):
            connector.execute(issued)
        assert engine.accounting_view().receipt_count == 1
        receipt = connector.execute(issued)
        assert receipt.settlement_receipt["status"] == "duplicate"
        assert calls == {"settle": 2, "lifecycle": 1}
        assert engine.accounting_view().receipt_count == 1
    finally:
        connector.close()
        controller.close()


def test_settlement_verifier_refuses_caller_mutation_and_receipt_is_detached(
        tmp_path, monkeypatch):
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    try:
        receipt = connector.execute(driver.tick(now=1.0))
        restored = de.DriverExecutionReceipt.from_dict(receipt.to_dict())
        assert restored.to_dict() == receipt.to_dict()
        malformed = receipt.to_dict()
        malformed["settlement_request"]["outcome"] = "valid_comparison"
        malformed["receipt_digest"] = unified_driver._digest({
            key: value for key, value in malformed.items() if key != "receipt_digest"})
        with pytest.raises(de.DriverExecutionRefused, match="settlement request differs"):
            de.DriverExecutionReceipt.from_dict(malformed)
        changed = receipt.to_dict()["settlement_request"]
        changed["outcome"] = "valid_comparison"
        with pytest.raises(de.DriverExecutionRefused, match="differs from the owned"):
            connector._verify_settlement(changed)
        with pytest.raises(campaign_control.ControlRefused, match="conflicts"):
            controller.unified_driver_settle(changed)
        assert receipt.settlement_request["outcome"] == "invalid"
        assert engine.accounting_view().receipt_count == 1
        assert not any(thread.name == "autokernel-parent-evidence" and thread.is_alive()
                       for thread in __import__("threading").enumerate())
    finally:
        connector.close()
        controller.close()
