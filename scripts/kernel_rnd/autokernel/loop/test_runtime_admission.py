"""Connected direct keeper with explicit synthetic hardware/calibration providers.

Actual tiny HTTP transport/reopen is covered by test_runtime_calibration. These
tests supply calibration/window/historical fixtures, then exercise original raw
capture, correctness, ControlHarness, sequential reducer and retained selection.
They are not qualified hardware measurements.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import pytest

from ..evaluator import controls
from ..evaluator._controls_fixtures import _available
from . import runtime_admission as admission, runtime_calibration as rc
from . import runtime_window as rw
from . import measurement_capture as mc
from ..loop_test_support.runtime_calibration_fixtures import original_claim
from ..loop_test_support import runtime_admission_fixtures as admission_fixtures
from ..loop_test_support.runtime_admission_fixtures import (
    exercise_measured_negative_panel,
    installed_fixture,
)

def test_connected_measured_panel_keep_and_reopen_no_relaunch(tmp_path, monkeypatch):
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            assert owner.selected() == pair.anchor
            row = owner.compare(pair)
            assert not row["evaluation"]["event_violations"]
            assert row["evaluation"]["event_emitted"], row["evaluation"]["event_blocked_reason"]
            assert row["decisive"] is True, row["evaluation"]
            assert row["control_panel"]["may_rank"] is True
            assert "belief_capture_error" not in row, row.get("belief_capture_error")
            assert Path(row["belief_export_receipt"]).is_file()
            assert owner.retain(row, pair.anchor) == pair.candidate
            continuation = owner.selection_reference(pair.candidate,
                current_source_commit=owner.source_commit)
            assert owner.retained_build(continuation) == Path(pair.anchor.build_dir)
            count = len(counter)
        with original_claim(tmp_path / "private.lock") as holder:
            reopened = make_owner(holder)
            assert reopened.selected() == pair.candidate
            assert len(counter) == count
            # Exact operational continuation survives a new process owner.
            assert admission.restore_selection(store=store, held_claim=holder,
                reference=continuation, worktree=owner.worktree, source_commit=owner.source_commit,
                build=pair.anchor.build_dir, prompts=owner.prompts) == pair.candidate
            assert len(counter) == count
            # Another target's verified source keep changes only the operational
            # build. The original admitted treatment and measurement stay intact.
            from .run import _cpu_arm
            next_build = tmp_path / "shared-source-keep"
            shutil.copytree(pair.candidate.build_dir, next_build)
            next_commit = "b" * 40  # Synthetic source verifier input, not a hardware claim.
            with pytest.raises(rc.RuntimeCalibrationRefused, match="source/request"):
                admission.restore_selection(store=store, held_claim=holder,
                    reference=continuation, worktree=owner.worktree, source_commit=next_commit,
                    build=next_build, prompts=owner.prompts)
            operational = admission.restore_selection(store=store, held_claim=holder,
                reference=continuation, worktree=owner.worktree, source_commit=next_commit,
                build=next_build, prompts=owner.prompts,
                source_anchor={"path": str(next_build), "commit": next_commit})
            assert operational == _cpu_arm(pair.candidate, next_build)
            moved_reference = owner.selection_reference(operational,
                current_source_commit=next_commit)
            moved = admission._read(store, "direct-runtime-selection", moved_reference)
            assert owner.retained_build(moved_reference) == Path(pair.anchor.build_dir)
            assert moved["admission"] == row["runtime_admission"]
            assert moved["owner"]["source_commit"] == owner.source_commit
            assert admission.restore_selection(store=store, held_claim=holder,
                reference=moved_reference, worktree=owner.worktree, source_commit=next_commit,
                build=next_build, prompts=owner.prompts) == operational
            assert len(counter) == count
        body = admission._read(store, "direct-runtime-admission", row["runtime_admission"])
        assert "provisional" not in json.dumps(body)
        assert body["confirmation"] is not None
        with monkeypatch.context() as changed:
            changed.setattr(admission, "_outputs", lambda *args: {})
            with pytest.raises(rc.RuntimeCalibrationRefused, match="source/original frame"):
                reopened.selected()
    finally:
        store.close()


def test_nonprefix_campaign_uses_original_owned_runtime_frame(tmp_path, monkeypatch):
    pair, store, _counter, make_owner = installed_fixture(
        tmp_path, monkeypatch, campaign_id="glm-5.3-flash-runtime")
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            assert owner.campaign_id == "glm-5.3-flash-runtime"
            assert owner.selected() == pair.anchor
            row = owner.compare(pair)
            assert row["decisive"] is True
            assert row["control_panel"]["may_rank"] is True
            assert owner.statistical.commitment.campaign_id == owner.campaign_id
            state = json.loads((store.root / owner.state_name).read_text())
            assert state["scope"] == owner.scope == rc._digest({
                "campaign": owner.campaign_id, "epoch": owner.epoch,
                "recipe": pair.anchor.to_dict(), "prompts": owner.prompts.to_dict(),
                "statistics": owner.statistical.to_dict()})
            assert row["evaluation"]["campaign_id"].startswith("ak-runtime-")
            namespace = hashlib.sha256(b"direct-runtime-evaluation").hexdigest()
            events = [json.loads(path.read_text()) for path in
                      store.root.glob(f"{namespace}-*.json")]
            assert events
            for event in events:
                join = event["campaign_join"]
                assert join["parent_campaign_id"] == "glm-5.3-flash-runtime"
                assert join["evaluator_campaign_id"] == row["evaluation"]["campaign_id"]
                if event["evaluation"].get("control_bootstrap"):
                    assert event["event"] is None  # AKU-07x: bootstrap is never published.
                    continue
                assert event["event"]["campaign_id"] == join["evaluator_campaign_id"]
                original = admission._read(store, "direct-runtime-window-result",
                                           event["original_window"])
                declared = admission._read(store, "direct-pair-window", original["window"])
                frame = declared["frame"]
                assert frame["campaign_id"] == owner.campaign_id
                assert join["original_window_frame_sha256"] == rc._digest(frame)
            with pytest.raises(rc.RuntimeCalibrationRefused, match="subcampaign differs"):
                admission._evaluation_campaign_join("foreign-campaign", "fixture",
                    {"campaign_id": owner.campaign_id, "epoch": owner.epoch})
    finally:
        store.close()


def test_admission_uses_installed_historical_original_tiers_and_reopens(tmp_path, monkeypatch):
    from . import direct_historical_control as historical
    from ..loop_test_support.direct_historical_control_fixtures import synthetic_execution
    from ..loop_test_support.direct_historical_control_fixtures import held as historical_held
    original_boundary, original_run = rw.boundary, admission.subprocess.run
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch,
        campaign_id="ak-test-historical-original")
    monkeypatch.setitem(sys.modules, "autokernel.loop.direct_historical_control", historical)
    monkeypatch.setattr(sys.modules["autokernel.loop"], "direct_historical_control", historical)
    calls = synthetic_execution(tmp_path, monkeypatch)
    instrument_run = historical.subprocess.run
    def source_run(argv, **kwargs):
        if argv[:3] == ["git", "-C", str(historical.lc.INSTRUMENT_ROOT)]:
            return instrument_run(argv, **kwargs)
        return original_run(argv, **kwargs)
    monkeypatch.setattr(historical.subprocess, "run", source_run)
    monkeypatch.setattr(rw, "boundary", original_boundary)
    try:
        with historical_held(tmp_path) as holder:
            owner = make_owner(holder)
            row = owner.compare(pair)
            assert row["decisive"] is True, row["control_panel"]
            refs = owner.state["attempts"][0]["controls"]
            reference = refs[controls.CONTROL_HISTORICAL_WIN_REPLAY]
            body = historical._read(store, historical.NAMESPACE, reference)
            assert [item["tier"] for item in body["tier_evaluations"]] == ["T0", "T1", "T2"]
            assert calls == ["aa_calibration", "neutral_calibration", "historical_win_replay"]
            count = len(counter)
            assert owner.retain(row, pair.anchor) == pair.candidate
            assert owner.reopen_admission(row["runtime_admission"])[1]
            assert len(counter) == count and len(calls) == 3
    finally:
        store.close()


def test_measured_negative_panel_blocks_retention_despite_internal_bootstrap(tmp_path, monkeypatch):
    exercise_measured_negative_panel(tmp_path, monkeypatch)


def test_direct_claim_adapter_reads_actual_lock_and_does_not_restore(tmp_path):
    store = mc.ArtifactStore(tmp_path / "captures")
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            adapter = rw.DirectHeldClaimAdapter(holder, cpu_list="0", store=store)
            assert adapter.attest().check.outcome == "PASS"
            with pytest.raises(ValueError, match="outside"):
                rw.DirectHeldClaimAdapter(holder, cpu_list="1", store=store)
        assert adapter.attest().check.outcome == "COULD_NOT_CHECK"
        assert len(adapter.observations) == 2
        assert adapter.claim_id == "direct-loop:" + holder._context_id
    finally:
        store.close()


def test_terminal_invalid_arm_reschedules_original_intent_without_relaunching_valid_arms(tmp_path, monkeypatch):
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(admission_fixtures, "_FAIL_ONCE", [True])
    from .loop import MeasurementInvalid
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            with pytest.raises(MeasurementInvalid) as invalid:
                owner.compare(pair)
            assert invalid.value.reschedule is not None
            windows = [window for window, _ops, _src in owner._windows.values() if window.failures]
            assert len(windows) == 1
            window = windows[0]
            assert window.pending is None and len(window.failures) == 1
            prefix = list(window.launches)
            failed = window.failures[0]
            assert failed["terminal_invalid"] is True
            assert not any(row["membership"] == failed["membership"] for row in prefix)
            row = invalid.value.reschedule()
            assert row["decisive"] is True
            assert window.launches[:len(prefix)] == prefix
            assert len([entry for entry in window.launches
                        if entry["membership"] == failed["membership"]]) == 1
            assert len(owner.state["attempts"]) == 1
            assert owner.retain(row, pair.anchor) == pair.candidate
    finally:
        store.close()


def test_preparation_budget_reuses_original_intent_and_spends_no_candidate_slot(tmp_path, monkeypatch):
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            owner.deadline_monotonic_s = time.monotonic() - 1
            for _ in range(3):
                with pytest.raises(rc.RuntimeLaunchBudgetExhausted, match="deadline reached"):
                    owner.compare(pair)
            assert len(owner.state["attempts"]) == 1
            assert owner.state["attempts"][0]["result"] is None
            assert "confirmation" not in owner.state["attempts"][0]
            assert counter == []
    finally:
        store.close()


def test_missing_during_work_host_facts_invalidates_at_first_completed_launch(tmp_path, monkeypatch):
    owning_health = rw.launch_health
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(rw, "launch_health", owning_health)
    from .loop import MeasurementInvalid
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            frame, _ref = owner.calibration(pair.anchor)
            context = {"campaign_id": owner.campaign_id, "epoch": owner.epoch,
                       "comparison_id": frame.identity + ":aa", "arm": "anchor", "launch_index": 0}
            with pytest.raises(MeasurementInvalid, match="COULD_NOT_CHECK"):
                frame._launch(("aa", 0, "anchor"), pair.anchor, context)
            assert len(counter) == 1 and not frame.launches and frame.pending is None
            assert len(frame.failures) == 1 and frame.failures[0]["terminal_invalid"]
            retained = admission._read(store, "direct-calibration-launch", frame.failures[0]["artifact"])
            assert "COULD_NOT_CHECK" in retained["failure"]
            assert retained["during_work"]["samples"] == []
    finally:
        store.close()


_BOOTSTRAP_MARKER = "internal control-evaluation bootstrap only"


def test_aku07x_bootstrap_computes_outcomes_only_admission_reads_measured_panel(tmp_path, monkeypatch):
    """(a) bootstrap outcomes are real but its panel is never published/admits nothing;
    (b) candidate windows consume only the measured ControlPanelResult; reopen joins
    every original control result and never launches a missing one."""
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    seen, evaluate = [], admission.RuntimeAdmission._evaluate_pair
    def spy(self, pair, candidate_id, *, panel, **kwargs):
        seen.append((candidate_id.startswith("akc-control-"), type(panel)))
        return evaluate(self, pair, candidate_id, panel=panel, **kwargs)
    monkeypatch.setattr(admission.RuntimeAdmission, "_evaluate_pair", spy)
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            row = owner.compare(pair)
            assert row["decisive"] is True and row["control_panel"]["may_rank"] is True
            assert {kind for control, kind in seen if control} == {admission._ControlBootstrap}
            assert {kind for control, kind in seen if not control} == {controls.ControlPanelResult}
            observed = {o["control_id"]: o for o in row["control_panel"]["observations"]}
            for control_id in controls.MANDATORY_CONTROL_IDS:
                assert observed[control_id]["ran"] is True and observed[control_id]["evidence_ref"]
                assert observed[control_id]["verdict_status"] is not None
            for path in store.root.rglob("*"):
                if path.is_file():
                    assert _BOOTSTRAP_MARKER not in path.read_text(errors="ignore"), path
            count = len(counter)
            carrier = admission._ControlBootstrap({"controls": None})
            for candidate_id, panel in (("akc-runtime-forged", carrier), ("akc-runtime-forged", dict(carrier)),
                                        ("akc-runtime-forged", None), ("akc-control-forged", dict(carrier))):
                with pytest.raises(admission.ControlPanelRefused, match="measured ControlHarness panel"):
                    owner._evaluate_pair(pair, candidate_id, panel=panel)
            refs = owner.state["attempts"][0]["controls"]
            for missing in (controls.CONTROL_NEUTRAL, controls.CONTROL_HISTORICAL_WIN_REPLAY):
                with pytest.raises(admission.ControlPanelRefused, match="not joined"):
                    owner._controls(pair.anchor, 0, reopening={k: v for k, v in refs.items() if k != missing})
            assert len(counter) == count  # refusals launched nothing
    finally:
        store.close()


def _historical_only(monkeypatch, resolution, observation):
    def historical(**kwargs):
        ref = kwargs["store"].write("fixture-historical", {"fixture": "historical control result",
            "campaign": kwargs["campaign_id"], "index": kwargs["window_index"]})
        return resolution, observation, ref
    fixture = SimpleNamespace(run_or_reopen=historical)
    monkeypatch.setitem(sys.modules, "autokernel.loop.direct_historical_control", fixture)
    monkeypatch.setattr(sys.modules["autokernel.loop"], "direct_historical_control", fixture, raising=False)


@pytest.mark.parametrize("kind", ["could_not_run", "unavailable"])
def test_aku07x_failed_or_missing_control_cannot_bank_runtime_recipe(tmp_path, monkeypatch, kind):
    """(c) a failed/missing measured control leaves the original recipe; typed refusal."""
    from ..evaluator._controls_fixtures import _unavailable
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    not_run = controls.ControlObservation(controls.CONTROL_HISTORICAL_WIN_REPLAY, False,
        could_not_run_reason="fixture: historical replay did not run", evidence_ref="fixture")
    _historical_only(monkeypatch, _available() if kind == "could_not_run" else _unavailable(), not_run)
    try:
        with original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            if kind == "unavailable":
                with pytest.raises(admission.ControlPanelRefused):
                    owner.compare(pair)
                attempt = owner.state["attempts"][0]
                assert attempt["result"] is None and attempt.get("selection") is None
            else:
                row = owner.compare(pair)
                assert row["decisive"] is None and row["qualified"] is False
                assert row["control_panel"]["may_rank"] is False
                assert admission._read(store, "direct-runtime-admission", row["runtime_admission"])["admitted"] is False
                with pytest.raises(admission.ControlPanelRefused, match="recipe not banked"):
                    owner.retain(row, pair.anchor)
            assert owner.state["selected"] is None
            assert owner.selected() == pair.anchor
    finally:
        store.close()
