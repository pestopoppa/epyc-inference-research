"""Serial unit tests for scripts/analysis/tf_early_end_census.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import tf_early_end_census as census  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_is_early_end_unit_distinguishes_mid_task_stop_from_cap_timeout_and_claimed_done() -> None:
    # Genuine mid-task stop: worker started, steps < 30, not timed out, not claimed_done
    assert census.is_early_end_unit({
        "verdict": "rejected",
        "reason": "no-change",
        "timed_out": False,
        "steps": 7,
        "step_finish_events": 7,
        "claimed": None,
    }) is True

    # Timed out -> timeout, not early-end
    assert census.is_early_end_unit({
        "verdict": "rejected",
        "reason": "no-change",
        "timed_out": True,
        "steps": 7,
        "step_finish_events": 7,
        "claimed": None,
    }) is False

    # Hit 30-step cap -> budget exhaustion, not voluntary early-end
    assert census.is_early_end_unit({
        "verdict": "rejected",
        "reason": "outside-pathspec",
        "timed_out": False,
        "steps": 30,
        "step_finish_events": 30,
        "claimed": None,
    }) is False

    # Claimed done and rejected by reviewer/pathspec -> finished deliverable, not early-end
    assert census.is_early_end_unit({
        "verdict": "rejected",
        "reason": "reviewer-not_done",
        "timed_out": False,
        "steps": 15,
        "step_finish_events": 15,
        "claimed": {"claimed_done": True},
    }) is False

    # Pre-worker lane refusal (steps is None) -> harness refusal, not early-end
    assert census.is_early_end_unit({
        "verdict": "error",
        "reason": "lane",
        "timed_out": False,
        "steps": None,
        "step_finish_events": 0,
        "claimed": None,
    }) is False


def test_evaluate_build_or_decline_rule_thresholds() -> None:
    # 0/50 -> DECLINE
    res_decline = census.evaluate_build_or_decline_rule(
        present_rounds=7,
        expected_rounds=7,
        total_units=75,
        failures=50,
        early_ends=0,
        recoverable_candidates=0,
    )
    assert res_decline["verdict"] == "DECLINE"
    assert res_decline["share_condition_met"] is False
    assert res_decline["candidate_condition_met"] is False

    # >= 25% share but only 1 candidate -> DECLINE
    res_one_cand = census.evaluate_build_or_decline_rule(
        present_rounds=1,
        expected_rounds=1,
        total_units=4,
        failures=4,
        early_ends=1,
        recoverable_candidates=1,
    )
    assert res_one_cand["verdict"] == "DECLINE"
    assert res_one_cand["share_condition_met"] is True
    assert res_one_cand["candidate_condition_met"] is False

    # >= 25% share AND >= 2 recoverable candidates -> BUILD
    res_build = census.evaluate_build_or_decline_rule(
        present_rounds=1,
        expected_rounds=1,
        total_units=10,
        failures=8,
        early_ends=2,
        recoverable_candidates=2,
    )
    assert res_build["verdict"] == "BUILD"
    assert res_build["share_condition_met"] is True
    assert res_build["candidate_condition_met"] is True

    # Missing all data -> DATA_INSUFFICIENT
    res_missing = census.evaluate_build_or_decline_rule(
        present_rounds=0,
        expected_rounds=7,
        total_units=0,
        failures=0,
        early_ends=0,
        recoverable_candidates=0,
    )
    assert res_missing["verdict"] == "DATA_INSUFFICIENT"


def test_synthetic_canary_scan_and_receipt_hygiene(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    rdir = scratch / "taskflow-stage1-cpu-r8a-easy-20261122"
    _write_jsonl(
        rdir / "out" / "results.jsonl",
        [
            {
                "arm": "canary-nothink",
                "key": "T1",
                "verdict": "verified",
                "reason": "reviewer-done",
                "failure_class": None,
                "timed_out": False,
                "steps": 5,
                "wall_s": 50.0,
                "wall_budget_s": 600,
                "rc": 0,
                "claimed": {"claimed_done": True},
            },
            {
                "arm": "canary-nothink",
                "key": "T2",
                "verdict": "rejected",
                "reason": "no-change",
                "failure_class": "model-limitation",
                "timed_out": False,
                "steps": 4,
                "wall_s": 40.0,
                "wall_budget_s": 600,
                "rc": 0,
                "claimed": None,
            },
            {
                "arm": "canary-nothink",
                "key": "T3",
                "verdict": "rejected",
                "reason": "tests-fail",
                "failure_class": "model-limitation",
                "timed_out": False,
                "steps": 8,
                "wall_s": 80.0,
                "wall_budget_s": 600,
                "rc": 0,
                "claimed": None,
            },
        ],
    )
    for idx, key in enumerate(("T1", "T2", "T3")):
        unit_dir = rdir / "out" / "canary-nothink" / f"t0{idx}"
        _write_jsonl(unit_dir / "ledger.jsonl", [{"key": key, "verdict": "verified" if idx == 0 else "rejected"}])
        if idx == 2:
            (unit_dir / "t00").mkdir(parents=True, exist_ok=True)
            (unit_dir / "t00" / "diff.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    fake_root = tmp_path / "epyc-root"
    (fake_root / "scripts" / "coordination" / "taskflow" / "harness").mkdir(parents=True)
    (fake_root / "scripts" / "coordination" / "taskflow" / "dispatch.py").write_text("# stub\n", encoding="utf-8")
    (fake_root / "scripts" / "coordination" / "taskflow" / "select.py").write_text("# stub\n", encoding="utf-8")
    (fake_root / "scripts" / "coordination" / "taskflow" / "harness" / "local_llm.py").write_text(
        'if ev["usage"]["steps"] <= 2:\n    pass\n', encoding="utf-8"
    )

    payload = census.run_census(
        scratch,
        epyc_root=fake_root,
        research_root=tmp_path / "research",
        round_dirs={"r8a": "taskflow-stage1-cpu-r8a-easy-20261122", "r8b": "missing-r8b"},
    )
    assert payload["scan_scope"]["present_rounds"] == ["r8a"]
    assert payload["scan_scope"]["missing_rounds"] == ["r8b"]
    assert payload["census_totals"]["total_units"] == 3
    assert payload["census_totals"]["audited"]["completed"] == 1
    assert payload["census_totals"]["audited"]["early_end"] == 2
    assert payload["census_totals"]["audited"]["failures"] == 2
    assert payload["decision_rule"]["final_verdict"] == "BUILD"
    census.assert_receipt_hygiene(payload)


def test_receipt_hygiene_rejects_tmp_and_long_digits() -> None:
    with pytest.raises(ValueError, match="/tmp/"):
        census.assert_receipt_hygiene({"path": "/mnt/raid0/llm/tmp/foo"})
    with pytest.raises(ValueError, match="12-19 digit"):
        census.assert_receipt_hygiene({"ts": "1795355698322"})


def test_live_canary_census_matches_r8a_r8g_retained_artifacts() -> None:
    if not (census.DEFAULT_SCRATCH_BASE / census.CANARY_ROUND_DIRS["r8a"]).is_dir():
        pytest.skip("retained scratch canary dirs unavailable")
    payload = census.run_census()
    assert payload["scan_scope"]["missing_rounds"] == []
    assert payload["census_totals"]["total_units"] == 75
    assert payload["census_totals"]["raw"]["completed"] == 27
    assert payload["census_totals"]["raw"]["failures"] == 48
    assert payload["census_totals"]["raw"]["early_end"] == 0
    assert payload["census_totals"]["audited"] == {
        "completed": 25,
        "early_end": 0,
        "timeout": 14,
        "harness_refusal": 27,
        "model_error": 9,
        "failures": 50,
    }
    assert payload["census_totals"]["early_ended_units_rerun_by_hand"] == 0
    assert payload["decision_rule"]["final_verdict"] == "DECLINE"
    census.assert_receipt_hygiene(payload)
