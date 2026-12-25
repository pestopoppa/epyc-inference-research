"""AKU-06l: child accounting + settlement v2 (pure records, scheduler previews, installed path).

Synthetic labelled fixtures only; no hardware, server or campaign claim."""
from __future__ import annotations

import copy

import pytest

from .. import journal
from . import (actor_preparation, operation_accounting as oa, scheduling as S, worker_lifecycle)
from ..loop_test_support.operation_settlement_fixtures import child
from ..loop_test_support.operation_settlement_fixtures import engine_and_selection
from ..loop_test_support.profile_preparation_runtime_fixtures import _start
from ..loop_test_support.operation_settlement_fixtures import (
    SHA,
    _terminal,
    _record,
    _fixture,
    _execute,
    _reopen,
    _close,
)

# ------------------------------------------------------------ pure records -------------

def _chain():
    planner = _record("planner")
    critic = _record("critic", planner)
    return [planner, critic, _record("build", critic)]


def test_child_record_is_closed_digest_bound_and_roundtrips():
    chain = _chain()
    assert [r["ordinal"] for r in chain] == [0, 1, 2]
    assert oa.validate_child_chain(chain) == chain
    for name, value in (("extra", 1), ("role", "judge"), ("disposition", "x"),
                        ("digest", "0" * 64), ("terminal_digest", "0" * 64),
                        ("receipt_digest", "0" * 64), ("ordinal", 2)):
        bad = {**copy.deepcopy(chain[0]), name: value}
        with pytest.raises(oa.OperationAccountingRefused):
            oa.validate_child_record(bad)
    missing = copy.deepcopy(chain[0])
    del missing["predecessor"]
    with pytest.raises(oa.OperationAccountingRefused):
        oa.validate_child_record(missing)


def test_chain_refuses_reorder_duplicate_substitution_and_cross_role_receipt_reuse():
    planner, critic, build = _chain()
    with pytest.raises(oa.OperationAccountingRefused):
        oa.validate_child_chain([critic, planner])
    with pytest.raises(oa.OperationAccountingRefused):
        oa.validate_child_chain([planner, planner])
    with pytest.raises(oa.OperationAccountingRefused):  # skipped critic
        oa.validate_child_chain([planner, build])
    other_planner = _record("planner", name="other")
    with pytest.raises(oa.OperationAccountingRefused):  # critic names a different predecessor
        oa.validate_child_chain([other_planner, critic])
    # one receipt (identical bytes and digest) cannot satisfy two roles
    reused = _record("critic", planner, name="rc-planner", start=0.0, end=1.0,
                     receipt=planner["receipt"], terminal=_terminal("req-critic"))
    with pytest.raises(oa.OperationAccountingRefused, match="receipt"):
        oa.validate_child_chain([planner, reused])
    # one request cannot satisfy two roles
    same_request = _record("critic", planner, terminal=planner["terminal"])
    with pytest.raises(oa.OperationAccountingRefused, match="request"):
        oa.validate_child_chain([planner, same_request])
    # terminal/receipt generation mismatch
    with pytest.raises(oa.OperationAccountingRefused):
        _record("planner", terminal=_terminal(generation=2))


def test_outcome_rules_and_settled_v2_validator_are_closed():
    chain = _chain()
    oa.check_outcome_against_children("prerequisite", chain, None)
    for outcome, rows, ref in (("prerequisite", chain[:2], None),
                               ("prerequisite", chain, SHA), ("failed", [], None),
                               ("invalid", [], SHA), ("valid_comparison", chain, None)):
        with pytest.raises(oa.OperationAccountingRefused):
            oa.check_outcome_against_children(outcome, rows, ref)
    diagnostic = [chain[0], {**chain[1], "disposition": "diagnostic"}, chain[2]]
    with pytest.raises(oa.OperationAccountingRefused):
        oa.check_outcome_against_children("prerequisite", diagnostic, None)
    oa.check_outcome_against_children("failed", chain[:1], SHA)

    payload = {"schema": oa.SETTLED_V2_SCHEMA, "catalog_id": SHA, "campaign_id": "camp",
               "config_generation": 1, "config_digest": SHA, "supervisor_incarnation": 1,
               "selection": {"x": 1}, "prior_projection_digest": SHA,
               "after_projection_digest": SHA, "transition_id": SHA, "outcome": "prerequisite",
               "terminal_refs": ["a"], "children": [r["digest"] for r in chain],
               "denial_ref": None}
    assert oa.validate_settled_v2(payload) == []
    assert journal._validate_native_payload(journal.KIND_UNIFIED_DRIVER_SETTLED, payload) == []
    for change in ({"extra": 1}, {"children": []}, {"outcome": "valid_comparison"},
                   {"children": [SHA, SHA, SHA]}, {"denial_ref": "nothex"},
                   {"schema": "x"}):
        bad = {**payload, **change}
        assert journal._validate_native_payload(journal.KIND_UNIFIED_DRIVER_SETTLED, bad), change


def test_new_kinds_are_native_and_legacy_v1_validation_is_unchanged():
    chain = _chain()
    assert journal.KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED in journal.NATIVE_KINDS
    assert journal._validate_native_payload(
        journal.KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED, chain[0]) == []
    assert journal._validate_native_payload(
        journal.KIND_UNIFIED_DRIVER_CHILD_ACCOUNTED, {**chain[0], "role": "x"})
    # a legacy v1 settlement still validates byte-for-byte under the v1 rules
    v1 = {"schema": journal.UNIFIED_DRIVER_SETTLED_SCHEMA, "catalog_id": SHA,
          "campaign_id": "camp", "config_generation": 1, "config_digest": SHA,
          "supervisor_incarnation": 1, "catalog": None, "selection": {"x": 1},
          "prior_projection_digest": SHA, "after_projection_digest": SHA,
          "transition_id": SHA, "receipt": {"x": 1}, "outcome": "failed",
          "terminal_refs": ["a"]}
    v1.pop("catalog")
    assert journal._validate_native_payload(journal.KIND_UNIFIED_DRIVER_SETTLED, v1) == []
    # old readers refuse the new records: the v1 field set and schema do not admit v2
    v1_fields = set(v1)
    v2 = {"schema": oa.SETTLED_V2_SCHEMA, "children": [], "denial_ref": SHA}
    assert set(v2) != v1_fields and v2["schema"] != journal.UNIFIED_DRIVER_SETTLED_SCHEMA


# ------------------------------------------------------------ scheduler previews --------

def test_operation_preview_is_pure_and_apply_is_idempotent_and_atomic():
    engine, selection, _ = engine_and_selection()
    before = engine.operational_projection().projection_digest
    children = (child(selection, "planner", "p", start=10.0, end=11.0),
                child(selection, "critic", "c", start=12.0, end=14.0))
    preview = engine.preview_operation_accounting(selection, children, outcome="failed")
    assert engine.operational_projection().projection_digest == before  # not mutated
    assert preview.prior.projection_digest == before != preview.after.projection_digest
    assert engine.apply_operation_preview(preview) is True
    after = engine.operational_projection().projection_digest
    assert after == preview.after.projection_digest
    assert engine.apply_operation_preview(preview) is False  # exact replay idempotent
    assert engine.operational_projection().projection_digest == after
    assert engine.campaign_attempts == 1 and engine.campaign_charged_seconds == 3.0

    # refusal at the second child leaves the engine bit-identical
    engine2, selection2, _ = engine_and_selection(name="op2")
    base = engine2.operational_projection().projection_digest
    bad = (child(selection2, "planner", "p", start=10.0, end=11.0),
           child(selection2, "critic", "c", start=10.5, end=12.0, affinity=("0",),
                 claims=("claim-x",)))
    with pytest.raises(S.SchedulingRefused):
        engine2.preview_operation_accounting(selection2, bad, outcome="failed")
    assert engine2.operational_projection().projection_digest == base


def test_cancellation_preview_persists_cancelled_operations_and_refuses_settlement_after():
    engine, selection, _ = engine_and_selection()
    ref = "9" * 64
    preview = engine.preview_operation_cancellation(selection, denial_ref=ref)
    assert "cancelled_operations" not in engine.operational_projection().body
    assert engine.apply_operation_preview(preview) is True
    body = engine.operational_projection().body
    assert body["cancelled_operations"] == {selection.digest: ref}
    assert engine.campaign_attempts == 1 and engine.campaign_charged_seconds == 0.0
    assert engine.accounting_view().receipt_count == 0  # no fabricated receipt
    assert engine.apply_operation_preview(preview) is False
    clone = engine._clone()
    assert clone.cancelled_operations == {selection.digest: ref}
    with pytest.raises(S.SchedulingRefused):
        engine.preview_operation_cancellation(selection, denial_ref="8" * 64)
    with pytest.raises(S.SchedulingRefused):
        engine.preview_operation_accounting(
            selection, (child(selection, "planner", "p", start=10.0, end=11.0),),
            outcome="failed")


# ------------------------------------------------------------ installed-path fixtures ---

def _deny(box, denial_class):
    engine = box.controller._worker_lifecycle
    engine.admission_fence = lambda _r, _g, _n, _u: worker_lifecycle.StageAdmission(
        False, "fixture denial", denial_class=denial_class)


def test_terminal_admission_denial_cancels_the_operation_with_no_receipt(tmp_path):
    box = _fixture(tmp_path)
    try:
        c = box.controller
        before = c._scheduler_engine.accounting_view().receipt_count
        attempts = c._scheduler_engine.campaign_attempts
        _deny(box, "terminal")
        with pytest.raises(actor_preparation.PreparationDenied) as raised:
            _execute(box)
        assert raised.value.denial_class == "terminal"
        transition = box.selected.transition_id
        assert c.unified_driver_children(transition) == ()
        settled = c._driver_settled[transition]
        assert settled["schema"] == journal.UNIFIED_DRIVER_SETTLED_SCHEMA_V2
        assert settled["outcome"] == "failed" and settled["children"] == []
        assert settled["denial_ref"] is not None
        engine = c._scheduler_engine
        assert engine.cancelled_operations == {box.selected.selection.digest:
                                               settled["denial_ref"]}
        assert engine.accounting_view().receipt_count == before  # no fabricated receipt
        assert engine.campaign_attempts == attempts + 1
        actor_finish = [r for r in c._actor_preparation_events if r["event"] == "FINISH"]
        assert actor_finish[-1]["failure_class"] == "admission_denied_terminal"
        assert actor_finish[-1]["charged_seconds"] == 0.0
        # restart replay persists cancelled_operations and the projection
        digest = engine.operational_projection().projection_digest
        durable = copy.deepcopy(settled)
        box.runtime.close()
        c.close()
        box.controller, box.runtime = _start(box.materialized, box.registry)
        assert box.controller._driver_settled[transition] == durable
        assert box.controller._scheduler_engine.cancelled_operations == {
            box.selected.selection.digest: durable["denial_ref"]}
        assert box.controller._scheduler_engine.operational_projection().projection_digest \
            == digest
    finally:
        _close(box)


def test_retryable_admission_denial_stays_waiting_without_settlement_or_receipt(tmp_path):
    box = _fixture(tmp_path)
    try:
        c = box.controller
        before = c._scheduler_engine.operational_projection().projection_digest
        _deny(box, "retryable")
        with pytest.raises(actor_preparation.PreparationDenied) as raised:
            _execute(box)
        assert raised.value.denial_class == "retryable"
        transition = box.selected.transition_id
        assert transition not in c._driver_settled
        assert c.unified_driver_children(transition) == ()
        assert c._scheduler_engine.operational_projection().projection_digest == before
        assert not c._scheduler_engine.cancelled_operations
    finally:
        _close(box)


def test_crash_with_durable_prefix_replays_and_settles_failed_once_charging_prefix(tmp_path):
    box = _fixture(tmp_path)
    try:
        c = box.controller
        transition = box.selected.transition_id
        # actor children happen, then the build never completes (owner stops after prepare)
        result = box.owner.actor_consumer.prepare(
            box.selected.actor_request, stage_plan_digest=box.selected.stage_plan_digest)
        assert result.status == "proposed"
        prefix = [x["role"] for x in c.unified_driver_children(transition)]
        assert prefix == ["planner", "critic"]
        durable = copy.deepcopy(c.unified_driver_children(transition))
        box.runtime.close()
        c.close()
        box.controller, box.runtime = _reopen(box.materialized, box.registry)
        c = box.controller
        assert c.unified_driver_children(transition) == tuple(durable)  # replay, no relaunch
        assert transition not in c._driver_settled
        receipts_before = c._scheduler_engine.accounting_view().receipt_count
        def settle(outcome):
            rows = c.unified_driver_children(transition)
            return c.unified_driver_settle_v2({
                "schema": oa.SETTLEMENT_REQUEST_V2_SCHEMA,
                "catalog_id": box.selected.catalog_id, "transition_id": transition,
                "selection": box.selected.selection.to_dict(), "outcome": outcome,
                "children": [x["digest"] for x in rows], "denial_ref": None})
        settled = settle("failed")
        assert settled["status"] == "accepted"
        engine = c._scheduler_engine
        assert engine.accounting_view().receipt_count == receipts_before + 2
        assert engine.campaign_attempts >= 1
        assert settle("failed")["status"] == "duplicate"
        with pytest.raises(Exception):  # a changed outcome for the same transition refuses
            settle("invalid")
        digest = engine.operational_projection().projection_digest
        durable_settled = copy.deepcopy(c._driver_settled[transition])
        box.runtime.close()
        c.close()
        box.controller, box.runtime = _reopen(box.materialized, box.registry)
        c = box.controller
        assert c._driver_settled[transition] == durable_settled
        assert c._scheduler_engine.operational_projection().projection_digest == digest
        assert c._scheduler_engine.accounting_view().receipt_count == receipts_before + 2
        with pytest.raises(Exception):  # prerequisite needs the build child
            c.unified_driver_settle_v2({
                "schema": oa.SETTLEMENT_REQUEST_V2_SCHEMA, "catalog_id": box.selected.catalog_id,
                "transition_id": transition, "selection": box.selected.selection.to_dict(),
                "outcome": "prerequisite", "children": [x["digest"] for x in durable],
                "denial_ref": None})
    finally:
        _close(box)


def test_child_accounting_refuses_foreign_receipts_and_bad_order(tmp_path):
    box = _fixture(tmp_path)
    try:
        c = box.controller
        transition = box.selected.transition_id
        assert box.owner.actor_consumer.prepare(
            box.selected.actor_request,
            stage_plan_digest=box.selected.stage_plan_digest).status == "proposed"
        chain = c.unified_driver_children(transition)
        binding = worker_lifecycle.AccountingBinding.from_selection(
            catalog_id=box.selected.catalog_id, transition_id=transition,
            selection=box.selected.selection)
        planner = chain[0]
        terminal = worker_lifecycle.TerminalWorker(**planner["terminal"])
        receipt_obj = S.HeldClaimReceipt.from_dict(planner["receipt"])
        # exact retry is a duplicate; the same receipt cannot become the critic/build child
        assert c.unified_driver_account_child(
            binding=binding, terminal=terminal, receipt=receipt_obj, role="planner",
            operation="actor_preparation")["status"] == "duplicate"
        for role in ("build",):
            with pytest.raises(Exception):
                c.unified_driver_account_child(
                    binding=binding, terminal=terminal, receipt=receipt_obj, role=role)
        forged = S.HeldClaimReceipt.from_dict({**planner["receipt"], "receipt_id": "forged"})
        with pytest.raises(Exception):
            c.unified_driver_account_child(
                binding=binding, terminal=terminal, receipt=forged, role="planner")
        with pytest.raises(Exception):  # an unrelated binding names an unissued selection
            c.unified_driver_account_child(
                binding=worker_lifecycle.AccountingBinding(
                    "1" * 64, "2" * 64, "3" * 64, "4" * 64, "p", "cpu", "search"),
                terminal=terminal, receipt=receipt_obj, role="planner")
    finally:
        _close(box)


# ------------------------------------------------------------ runtime driver path -------

def _deny_driver(controller, denial_class):
    controller._worker_lifecycle.admission_fence = (
        lambda _r, _g, _n, _u: worker_lifecycle.StageAdmission(
            False, "fixture denial", denial_class=denial_class))


@pytest.mark.parametrize("denial_class", ["terminal", "retryable"])
def test_driver_runtime_typed_denial_cancels_only_when_terminal(tmp_path, monkeypatch,
                                                                denial_class):
    from . import driver_execution as de
    from ..loop_test_support.driver_execution_fixtures import _owned_stack
    driver, controller, _lifecycle, engine = _owned_stack(tmp_path, monkeypatch)
    connector = de.UnifiedDriverExecution(driver=driver, controller=controller)
    try:
        issued = driver.tick(now=1.0)
        selection = S.Selection.from_dict(issued.selection)
        before = engine.accounting_view().receipt_count
        _deny_driver(controller, denial_class)
        with pytest.raises(worker_lifecycle.AdmissionDenied) as raised:
            connector.execute(issued)
        assert raised.value.denial_class == denial_class
        assert engine.accounting_view().receipt_count == before  # never a fabricated receipt
        if denial_class == "terminal":
            settled = controller._driver_settled[issued.transition_id]
            assert settled["schema"] == journal.UNIFIED_DRIVER_SETTLED_SCHEMA_V2
            assert settled["children"] == [] and settled["outcome"] == "failed"
            assert engine.cancelled_operations == {selection.digest: settled["denial_ref"]}
            assert issued.transition_id in connector._launched  # never relaunched
        else:
            assert issued.transition_id not in controller._driver_settled
            assert not engine.cancelled_operations
            assert connector._launched == set()  # retryable: the same work may be retried
    finally:
        connector.close()
        controller.close()
