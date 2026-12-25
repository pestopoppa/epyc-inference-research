"""Shared a2 state fixtures."""

from __future__ import annotations

from ..loop import a2_execution_state as S
from ..loop import a2_unit_permit as P
from ..loop import discovery_screen as D
from . import discovery_plan_fixtures as _discovery_plan

PAIR = _discovery_plan._pair()


PLAN = _discovery_plan._plan(PAIR)


FRAME = "2" * 64


def _event(phase="anchor_bank", state="INTENT", index=0):
    offset = 0 if phase == "anchor_bank" else 3
    unit = sorted(PLAN.expected_units, key=lambda item: item.order_index)[offset + index]
    recipe = PAIR.anchor if phase == "anchor_bank" else PAIR.candidate
    producer = {"frame_digest": FRAME,
                "recipe_snapshot_digest": recipe.snapshot_digest,
                "recipe_execution_digest": recipe.execution_digest}
    if state == "INTENT":
        payload = {"unit": unit.to_dict(), "producer_identity": producer}
    elif state == "TERMINAL":
        invoker = _discovery_plan.Invoker(PLAN)
        invoker.frame_digest = FRAME
        result = invoker.invoke(unit, recipe)
        payload = {"status": "valid", "reason": None, "result": result.to_dict()}
    else:
        raise AssertionError("seal fixtures are not needed here")
    return D._event(phase, state, index, PLAN.digest, FRAME, payload)


def _transition(event=None, *, supervisor=1, logical_id="execution-1"):
    return S.make_transition(
        campaign_id="campaign-1", config_generation=1, config_digest="3" * 64,
        supervisor_incarnation=supervisor, logical_id=logical_id,
        event=event or _event())


EXEC = "5" * 64


PRODUCER = {"frame_digest": FRAME, "recipe_snapshot_digest": "6" * 64,
            "recipe_execution_digest": "7" * 64}


RESULT = "8" * 64


def _intent(owner=1, attempt=1, index=1, rng=(1, 1), prev=None):
    r = P.select_unit_range(PLAN, *rng)
    return P.make_intent(plan=PLAN, unit_range=r, unit_index=index, execution_id=EXEC,
                         frame_digest=FRAME, producer_identity=PRODUCER,
                         owner_incarnation=owner, attempt=attempt, prev_digest=prev)


def _chain(owner=1, upto="LAUNCHED"):
    intent = _intent(owner)
    rows = [intent]
    for kind in ("PERMIT_ISSUED", "LAUNCHED"):
        rows.append(P.make_follow(kind, intent, owner_incarnation=owner,
                                  prev_digest=rows[-1]["record_digest"]))
        if kind == upto:
            break
    return intent, rows
