"""Shared fixtures for native capture control tests."""

from __future__ import annotations

from contextlib import contextmanager

from ..loop import experiment_plan as ep
from ..loop import measurement_capture as mc
from ..loop import native_capture_control as native
from ..loop import planned_serving as ps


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
