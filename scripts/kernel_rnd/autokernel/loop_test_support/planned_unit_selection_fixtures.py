"""Shared planned unit selection fixtures."""

from __future__ import annotations

from ..loop import discovery_screen as discovery
from ..loop import experiment_plan as ep
from ..loop import planned_unit_selection as selected
from ..loop import unified_worker as worker


def _six_unit_transport(prepared, order=3, attempt_id="fixture-attempt-0"):
    """Predeclare six fixture units before execution; only observation is synthetic."""
    row = prepared.plan.to_dict()
    row.update(phase="discovery", record_class="discovery_screen", intended_use="nominate",
               protocol_ref=discovery.A2_PROTOCOL, protocol_status="ratified",
               stopping={"kind": "fixed_n", "n_per_arm": 3, "paired": False},
               required_witnesses=sorted(discovery.MANDATORY_WITNESSES))
    units = []
    for arm in ("anchor", "candidate"):
        original = next(unit.to_dict() for unit in prepared.plan.expected_units if unit.arm == arm)
        for index in range(3):
            unit = original | {"unit_id": f"selected-{arm}-{index}",
                "process_id": f"selected-process-{len(units)}", "order_index": len(units),
                "pair_id": None}
            units.append(unit)
    row["expected_units"] = units
    plan = ep.ExperimentPlan.from_dict(row)
    scope = selected.SelectedPlanUnitRange.from_plan(plan, order, order + 1)
    dispatch = selected.SelectedUnitDispatch(plan.digest, plan.target_revision, scope, attempt_id)
    body = prepared.body() | {"schema": worker.PREPARED_SCHEMA_V4,
        "plan": plan.to_dict(), "dispatch": dispatch.to_dict(),
        "capture_context_base": worker._plain(prepared.capture_context_base) | {
            "protocol_id": plan.protocol_ref, "protocol_status": plan.protocol_status}}
    return worker.PreparedPlannedServingStage.from_dict(
        body | {"prepared_digest": worker._digest(body)})
