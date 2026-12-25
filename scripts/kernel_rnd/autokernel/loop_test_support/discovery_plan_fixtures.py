"""Shared discovery plan fixtures."""

from __future__ import annotations

from ..loop import discovery_screen
from ..loop import discovery_screen as D
from ..loop import experiment_plan as E
from ..loop import experiment_plan as ep
from ..loop import unified_planner as U
from . import experiment_plan_fixtures as _experiment_plan
from . import unified_planner_fixtures as _unified_planner


def _pair(*, kind="threads", anchor=4, candidate=8, backend="cpu"):
    recipe = _unified_planner.canonical_recipe(backend=backend,
                              threads=anchor if isinstance(anchor, int) else 4,
                              policy_keys=("OMP_NUM_THREADS",))
    return U.enumerate_runtime_dimensions(
        recipe, [_unified_planner.dimension(kind=kind, anchor=anchor, candidate=candidate)])[0]


def _plan(pair, *, epoch="e" * 64):
    raw = _experiment_plan.plan_dict(phase="discovery", record_class="discovery_screen",
                    intended_use="nominate", n=3, paired=False, unit="process",
                    instrument="serving", category="CANDIDATE", epoch=epoch)
    raw.update(protocol_ref=D.A2_PROTOCOL, protocol_status="ratified",
               metric="aggregate_tok_s", metric_direction="higher",
               changed_factors=[pair.dimension.kind],
               required_witnesses=sorted(D.MANDATORY_WITNESSES),
               anchor_identity=dict(U.serving_arm_identity(pair.anchor)),
               candidate_identity=dict(U.serving_arm_identity(pair.candidate)))
    units = [item for arm in ("anchor", "candidate")
             for item in raw["expected_units"] if item["arm"] == arm]
    for index, unit in enumerate(units):
        unit["order_index"] = index
        unit["process_id"] = f"process-{index}"
    raw["expected_units"] = units
    return E.ExperimentPlan.from_dict(raw)


def _context(plan=None):
    if plan is None:
        plan = _plan(_pair())
    return D.RuntimeFrameContext.from_dict({
        "schema": D.CONTEXT_SCHEMA,
        "evaluator_identity": {"id": "planned-serving", "digest": "1" * 64},
        "runtime_source_identity": {"revision": "a" * 40, "digest": "2" * 64},
        "linkage_identity": {"receipt": "linkage:1", "dso_set": "4" * 64},
        "frequency_power_envelope": {"policy": "fixed", "receipt": "power:1"},
        "resource_claim": {"claim_id": "claim-1", "region": "cpu-quarter"},
        "policy_digest": D._digest(dict(plan.policy_snapshot)),
        "host_epoch": plan.epoch,
    })


class Invoker:
    def __init__(self, plan, *, overlap=False, values=None):
        self.plan = plan
        self.overlap = overlap
        self.values = iter(values or (10, 11, 12, 13, 14, 15))
        self.calls = []
        self.frame_digest = None

    def invoke(self, unit, recipe):
        self.calls.append((unit.arm, unit.unit_id, recipe.execution_digest))
        witnesses = {name: {"status": "pass", "ref": f"trusted:{name}:{unit.unit_id}"}
                     for name in D.MANDATORY_WITNESSES}
        value = next(self.values)
        raw = E.RawUnit.from_dict(_experiment_plan.raw_dict(
            self.plan, unit.unit_id, value=value, witnesses=witnesses))
        observations = ({"metric": self.plan.metric, "value": value,
                         "unit_id": unit.unit_id},)
        proof = D.InvocationProof.from_dict({
            "schema": D.PROOF_SCHEMA,
            "producer_identity": {
                "frame_digest": self.frame_digest,
                "recipe_snapshot_digest": recipe.snapshot_digest,
                "recipe_execution_digest": recipe.execution_digest},
            "started_at": float(len(self.calls)), "ended_at": float(len(self.calls)) + .5,
            "witness_refs": {name: f"trusted:{name}:{unit.unit_id}"
                             for name in D.MANDATORY_WITNESSES},
            "overlapping_competing_inference": self.overlap,
            "ordinary_load": {"builds": 7, "load": 99.0},
            "invocation_identity": {"unit_id": unit.unit_id,
                                    "process_id": unit.process_id,
                                    "launch_id": f"launch:{unit.process_id}"},
            "observations_digest": D._digest(list(observations)),
        })
        return D.InvocationResult(raw, proof, observations)


def _discovery(plan, marker="all"):
    row = plan.to_dict()
    if marker != "protocol_only":
        declared = _experiment_plan.plan_dict(phase="discovery", record_class="discovery_screen",
                             intended_use="nominate", n=3, paired=False)
        row.update({key: declared[key] for key in (
            "phase", "record_class", "intended_use", "stopping", "expected_units")})
        units = [unit for arm in ("anchor", "candidate")
                 for unit in row["expected_units"] if unit["arm"] == arm]
        for index, unit in enumerate(units):
            unit["order_index"] = index
        row["expected_units"] = units
    row["protocol_ref"] = ("fixture-other-discovery" if marker == "phase_only"
                           else discovery_screen.A2_PROTOCOL)
    return ep.ExperimentPlan.from_dict(row)


def _reason(plan):
    return f"target:{plan.target_revision}:discovery_unit:executor_unavailable"
