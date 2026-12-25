"""Standalone runtime and restart fixtures."""

from __future__ import annotations

import fcntl
import hashlib
import os

import pytest

from ..loop import (
    campaign_control,
    scheduling,
    unified_driver,
    unified_worker,
    worker_lifecycle,
)
from ..loop import standalone_runtime as sr
from . import driver_execution_fixtures as _driver_execution
from . import unified_worker_fixtures as _unified_worker


def _runtime(tmp_path, monkeypatch, *, return_code=0, config=None):
    seed, controller, lifecycle, engine = _driver_execution._owned_stack(
        tmp_path, monkeypatch, return_code=return_code
    )
    inputs = sr.StandaloneRuntimeInputs(
        seed.resolved,
        engine,
        seed.profiles,
        seed.evidence,
        seed.runtime_anchors,
        seed.runtime_dimensions,
        seed.experiment_plans,
        seed.profile_requests,
        seed.actor_identities,
        seed.execution_inputs,
        seed.sink_ref,
    )
    runtime = sr.StandaloneRuntime.compose(
        controller=controller,
        inputs=inputs,
        config=config
        or sr.StandaloneRuntimeConfig(
            idle_interval_seconds=0.001,
            unavailable_backoff_seconds=0.002,
            max_backoff_seconds=0.004,
            shutdown_timeout_seconds=0.05,
        ),
    )
    return runtime, controller, lifecycle, engine


def _crash_release(controller):
    """Fixture-only process-death lock release; retained owners remain journaled."""
    artifact, controller._driver_artifact_store = controller._driver_artifact_store, None
    fd, controller._lease_fd = controller._lease_fd, None
    root, controller._runtime_root = controller._runtime_root, None
    controller._entered = False
    controller._journal = None
    if artifact is not None:
        artifact.close()
    assert fd is not None and root is not None
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    root.close()


def _reopen_runtime(runtime, controller, engine, monkeypatch, *, child_counter=None,
                    crashed=False):
    old_driver = runtime.driver
    store = controller.store
    provider = controller._lifecycle_provider
    if crashed:
        provider.inspect = lambda grant, container_id, deadline: (
            worker_lifecycle.RecoveryInspection(
                "exact", provider.authorization,
                "fixture returns the exact retained authorization")
            if provider.authorization.container.path.exists()
            else worker_lifecycle.RecoveryInspection(
                "absent_released", None, "fixture proves absent and released"))
    if crashed:
        _crash_release(controller)
    else:
        runtime.close()
        controller.close()
    replay_engine = scheduling.SchedulerEngine(
        engine.config, scheduling.initial_state(engine.config, old_driver.resolved.campaign_id))
    reopened = campaign_control.CampaignController(
        old_driver.resolved, store, snapshot_version=3, scheduler_engine=replay_engine,
        readiness_check=lambda: (True, None), lifecycle_provider=provider)
    reopened.__enter__()
    inputs = sr.StandaloneRuntimeInputs(
        old_driver.resolved, replay_engine, old_driver.profiles, old_driver.evidence,
        old_driver.runtime_anchors, old_driver.runtime_dimensions,
        old_driver.experiment_plans, old_driver.profile_requests,
        old_driver.actor_identities, old_driver.execution_inputs, old_driver.sink_ref)
    result = sr.StandaloneRuntime.compose(
        controller=reopened, inputs=inputs,
        config=sr.StandaloneRuntimeConfig(0.001, 0.002, 0.004, 0.05))
    lifecycle = reopened._worker_lifecycle
    assert lifecycle is not None

    def fake_wait(process, fd, nonce, contract_digest, request, authorization, held_grant,
                  deadline, *, planned_invocation, container_identity, worker_id,
                  worker_generation, container_id):
        del fd, authorization
        if child_counter is not None:
            child_counter["count"] += 1
        start = unified_worker.WorkerStart(
            nonce, request.request_id, planned_invocation.prepared.prepared_digest,
            request.plan_digest, request.lineage_id, request.stage_id,
            lifecycle.binding.campaign_id, lifecycle.binding.config_digest,
            lifecycle.binding.config_generation, lifecycle.binding.supervisor_id,
            lifecycle.binding.supervisor_incarnation, worker_id, worker_generation,
            held_grant.grant_id, held_grant.generation, container_id,
            worker_lifecycle.process_identity(os.getpid()), container_identity,
            held_grant.clock_domain, deadline)
        planned_invocation.start = start
        authority = _driver_execution.DirectUnitAuthority(planned_invocation.parent_authority, start)
        times = iter(f"2026-09-09T00:01:{index:02d}Z" for index in range(20))
        reference = unified_worker.run_prepared_stage(
            planned_invocation.prepared, start, _test_authority=authority,
            _test_membership_probe=lambda _: None, _test_measure=_unified_worker._measure,
            clock=lambda: 1.0, wall_clock=times.__next__)
        planned_invocation._reference = reference
        planned_invocation._reference_digest = unified_driver._digest(reference.to_dict())
        return {"schema": worker_lifecycle.OUTCOME_SCHEMA, "nonce": nonce,
                "contract_digest": contract_digest, "child_pid": process.pid,
                "return_code": 0, "forwarded_signal": None, "stdout_bytes": 0,
                "stderr_bytes": 0, "stdout_sha256": hashlib.sha256(b"").hexdigest(),
                "stderr_sha256": hashlib.sha256(b"").hexdigest(),
                "stdout_truncated": False, "stderr_truncated": False}

    monkeypatch.setattr(lifecycle, "_wait_outcome", fake_wait)
    return result, reopened, lifecycle, replay_engine


def _crash_at(runtime, lifecycle, phase):
    fired = {"value": False}

    def crash(current):
        if current == phase and not fired["value"]:
            fired["value"] = True
            raise worker_lifecycle.SimulatedCrash(current)

    lifecycle.fault_hook = crash
    with pytest.raises(sr.StandaloneRuntimeUncertain):
        runtime.tick()


def _payloads(controller, kind):
    return [entry.payload for entry in controller._journal.read_all() if entry.kind == kind]


def _no_reacquire(controller):
    calls = {"authorize": 0}
    provider = controller._lifecycle_provider
    real = provider.authorize

    def counted(*args, **kwargs):
        calls["authorize"] += 1
        return real(*args, **kwargs)

    provider.authorize = counted
    return calls


def _issued_restart(tmp_path, monkeypatch, *, config=None, children=None):
    runtime, controller, _lifecycle, engine = _runtime(tmp_path, monkeypatch)
    runtime.recover()
    transition_id = runtime.driver.tick(now=1.0).transition_id
    reopened = _reopen_runtime(runtime, controller, engine, monkeypatch, child_counter=children)
    if config is not None:
        reopened[0].config = config
    return transition_id, reopened


def _flaky_recover_issued(runtime, monkeypatch, failures, error=None):
    real = runtime.executor.recover_issued
    seen = []

    def flaky(outcome):
        seen.append(outcome.transition_id)
        if len(seen) <= failures:
            raise error or worker_lifecycle.WaitingAuthority("fixture provider not ready")
        return real(outcome)

    monkeypatch.setattr(runtime.executor, "recover_issued", flaky)
    return seen
