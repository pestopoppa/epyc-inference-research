"""Shared native parent integration fixtures."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from ..loop import native_parent_receipt_replay as replay
from ..loop import observation_binding as ob
from ..loop import unified_worker as uw
from ..loop import worker_lifecycle as wl
from . import native_parent_evidence_fixtures as _native_parent_evidence
from . import unified_worker_fixtures as _unified_worker


@pytest.fixture
def issued(tmp_path):
    case = _native_parent_evidence._case(tmp_path)
    result, _receipt = _native_parent_evidence._result(case)
    registry = replay.IssuedNativeEvidenceRegistry(
        artifact_root=case["store"].root, max_units=1)
    registry.record(producer=case["producer"], request=case["request"], result=result)
    context = case["context"]
    attempt = {"kind": "completed_attempt", "unit_id": context.unit_id,
        "stage_witnesses": {name: item.to_dict() for name, item
                            in result.completion.stage_witnesses.items()},
        "terminal": result.completion.terminal,
        "provider_recorded_screen": result.completion.recorded_screen,
        "recorded_screen": result.completion.recorded_screen}
    carrier = {"plan": context.plan.to_dict(), "capture_context": {
        "worker_id": context.fence.worker_id, "worker_incarnation": context.fence.worker_incarnation},
        "raw_artifacts": [{"document": ob._plain(case["native"])}, {"document": attempt}]}
    try:
        yield case, registry, carrier, result
    finally:
        case["store"].close()


@pytest.fixture
def phase_invocation(tmp_path, issued):
    case, _registry, _carrier, _result_value = issued
    context = case["context"]
    prepared = _unified_worker._prepared(tmp_path)
    authority = uw.ParentUnitEvidenceAuthority(max_records=len(uw.OBSERVATION_WINDOW_MARKERS))
    invocation = uw.PlannedWorkerInvocation(prepared, authority)
    invocation.prepared = SimpleNamespace(
        schema=uw.PREPARED_SCHEMA_V2, native_observed=True, plan=context.plan)
    invocation.start = _unified_worker._start(prepared)
    invocation._next = context.unit.order_index
    invocation._active = (context.unit.order_index + 1, context.fence)
    invocation._active_observation_binding = context.binding
    invocation._active_observation_target = {"binding_ref": wl._digest(ob._plain(context.descendant_event))}
    body = {"schema": uw.OBSERVATION_PHASE_REQUEST_SCHEMA, "nonce": invocation.start.nonce,
        "sequence": context.unit.order_index + 1, "unit_id": context.unit_id,
        "process_generation_id": context.unit.process_id, "fence_id": context.fence.fence_id,
        "binding_digest": context.binding.to_dict()["binding_digest"],
        "descendant_binding_ref": invocation._active_observation_target["binding_ref"],
        "phase": "health", "boundary_monotonic_s": time.monotonic()}
    try:
        yield invocation, authority, body | {"request_digest": uw._digest(body)}, case
    finally:
        invocation.close()
