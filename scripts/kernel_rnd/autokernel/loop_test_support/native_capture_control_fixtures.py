"""Shared fixtures for native capture control tests."""

from __future__ import annotations

from contextlib import contextmanager

from ..loop import experiment_plan as ep
from ..loop import measurement_capture as mc
from ..loop import native_capture_control as native
from ..loop import planned_serving as ps

import json
from . import measurement_capture_fixtures as _measurement_capture
from . import planned_serving_fixtures as _planned_serving


class _Provider:
    def __init__(self, context: mc.CaptureContext):
        self.context = context

    def admit(self, plan_digest, unit, stages):
        del plan_digest, stages
        return ps.StageFence(
            f"f-{unit.unit_id}", unit.unit_id, unit.process_id,
            self.context.lineage_id, self.context.grant_id,
            self.context.container_id, "monotonic", 100.0,
            self.context.supervisor_id, self.context.supervisor_incarnation,
            self.context.config_generation, self.context.worker_id,
            self.context.worker_incarnation)

    @contextmanager
    def guard(self, fence):
        yield ps.ExecutionGuard(fence.fence_id, fence.unit_id,
                                fence.process_generation_id, fence.lineage_id,
                                fence.grant_id, fence.container_id, True, True)

    def complete(self, fence, observation, *, native_observation=None):
        if native_observation is not None:
            assert set(native_observation) == {"locator", "sha256", "verified"}
        del observation
        return ps.StageCompletion(
            fence.fence_id, True,
            {name: ep.Witness("pass", f"{name}:{fence.unit_id}")
             for name in ("identity", "teardown", "contention", "placement")},
            "clean", None)


def _binding(context: mc.CaptureContext) -> native.NativeCaptureBinding:
    return native.NativeCaptureBinding.from_dict({
        "campaign_id": context.campaign_id,
        "config_digest": context.config_digest,
        "config_generation": context.config_generation,
        "supervisor_id": context.supervisor_id,
        "supervisor_incarnation": context.supervisor_incarnation,
    })


def _fence(context: mc.CaptureContext, **changes) -> native.TrustedWorkerResultFence:
    row = {
        "campaign_id": context.campaign_id,
        "config_digest": context.config_digest,
        "config_generation": context.config_generation,
        "supervisor_id": context.supervisor_id,
        "supervisor_incarnation": context.supervisor_incarnation,
        "worker_id": context.worker_id,
        "worker_incarnation": context.worker_incarnation,
        "grant_id": context.grant_id,
        "container_id": context.container_id,
        "lineage_id": context.lineage_id,
        "current": True,
        "result_accepted": True,
    }
    row.update(changes)
    return native.TrustedWorkerResultFence.from_dict(row)


def _validator(context, store, provider=True):
    callback = (lambda measurement_id, actual: _fence(actual)) if provider else None
    return native.NativeCaptureValidator(
        binding=_binding(context), store=store, fence_provider=callback)


def _produce(controller, tmp_path, transaction=None, *, partial=False,
             unit="process"):
    at, ct, anchor, candidate = _planned_serving._recipes()
    plan_row = _planned_serving._plan(at, ct, anchor, candidate).to_dict()
    plan_row["campaign_id"] = controller.resolved.campaign_id
    plan_row["unit"] = unit
    plan = ep.ExperimentPlan.from_dict(plan_row)
    prompts = _planned_serving._prompts(at)
    base = _measurement_capture._context(at, ct, anchor, candidate).to_dict()
    base.update({
        "campaign_id": controller.resolved.campaign_id,
        "config_digest": controller.config_digest,
        "config_generation": controller.config_generation,
        "supervisor_incarnation": controller.supervisor_incarnation,
    })
    context = mc.CaptureContext.from_dict(base)
    store = mc.ArtifactStore(tmp_path / "artifacts")
    captured = {}
    callback_scope = None
    if transaction is None:
        controller.register_native_capture(_validator(context, store))
        callback_scope = controller.native_capture_callback()
        transaction = callback_scope.__enter__()

    def recording(measurement_id, payload):
        captured[measurement_id] = json.loads(json.dumps(payload))
        return transaction(measurement_id, payload)

    sink = mc.NativeMeasurementSink(
        context=context, store=store, capture_transaction=recording)
    ticks = iter(("2026-09-09T00:00:00Z", "2026-09-09T00:00:01Z",
                  "2026-09-09T00:00:02Z", "2026-09-09T00:00:03Z"))
    try:
        result = ps.run_planned_comparison(
            plan, anchor_template=at, candidate_template=ct, anchor_recipe=anchor,
            candidate_recipe=candidate, prompts=prompts,
            stage_provider=_Provider(context), artifact_sink=sink,
            lineage_id=context.lineage_id, clock=lambda: 1.0,
            wall_clock=lambda: next(ticks),
            measure=_planned_serving._measure([], partial=partial))
    finally:
        if callback_scope is not None:
            callback_scope.__exit__(None, None, None)
    return result, captured, context, store
