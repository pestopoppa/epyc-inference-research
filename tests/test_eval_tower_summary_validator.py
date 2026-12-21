"""Unit tests for Eval Tower summary schema validator (EV-CENSOR-DENOM-MAJK-1)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(_RESEARCH_ROOT / "scripts" / "benchmark") not in sys.path:
    sys.path.insert(0, str(_RESEARCH_ROOT / "scripts" / "benchmark"))

import eval_tower_summary_validator as V  # noqa: E402


@pytest.mark.parametrize("n,c,k,expected", [
    (5, 2, 3, 0.0), (5, 5, 3, 1.0), (10, 4, 1, 0.4),
    (10, 6, 3, math.comb(6, 3) / math.comb(10, 3)),
    (10000, 8000, 4000, math.comb(8000, 4000) / math.comb(10000, 4000)),
])
def test_unbiased_pass_pow_k(n, c, k, expected):
    result = V._unbiased_pass_pow_k(n, c, k)
    assert result == expected
    assert 0 <= result <= c / n <= V._unbiased_pass_at_k(n, c, k) <= 1


def _pow_fixture():
    units = [{"task_id": task, "verdict": "verified" if i < c else "rejected"}
             for task, c in (("a", 3), ("b", 2)) for i in range(4)]
    summary = _load_canary_summary_module().summarize(units)
    summary["maj_vs_pass_at_k"] = _load_canary_summary_module().compute_maj_vs_pass_at_k(units, k=2)
    summary["maj_vs_pass_at_k"]["pass_pow_k"] = (3 / 6 + 1 / 6) / 2
    return summary, units


def test_pass_pow_k_raw_units_and_legacy():
    summary, units = _pow_fixture()
    assert V.validate_summary_against_units(summary, units, strict=True).valid
    legacy = copy.deepcopy(summary)
    del legacy["maj_vs_pass_at_k"]["pass_pow_k"]
    assert V.validate_summary_against_units(legacy, units, strict=True).valid
    # Case 1: aggregate pass_pow_k fabricated relative to per_task -> caught by dict validator.
    bad_agg = copy.deepcopy(summary)
    bad_agg["maj_vs_pass_at_k"]["pass_pow_k"] += 0.01
    agg_res = V.validate_summary_against_units(bad_agg, units)
    assert any(
        e.code == "aggregate_pass_pow_k_mismatch" and e.path.endswith("pass_pow_k")
        for e in agg_res.errors
    )
    # Case 2: self-consistent summary tested against mismatched raw units -> caught by units cross-check.
    altered_units = copy.deepcopy(units)
    altered_units[0]["verdict"] = "rejected"
    unit_res = V.validate_summary_against_units(summary, altered_units)
    assert any(
        e.code == "units_cross_check_mismatch" and e.path.endswith("pass_pow_k")
        for e in unit_res.errors
    )


def test_pass_pow_k_nested_rollouts():
    canary = _load_canary_summary_module()
    units = [{"task_id": "a", "verdict": "verified", "rollouts": [True, True, False]}]
    summary = canary.summarize(units)
    summary["maj_vs_pass_at_k"] = canary.compute_maj_vs_pass_at_k(units, k=2)
    summary["maj_vs_pass_at_k"]["pass_pow_k"] = 1 / 3
    assert V.validate_summary_against_units(summary, units, strict=True).valid


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), True, None, 0.7, 0.5])
def test_pass_pow_k_rejects_invalid_nonmonotonic_and_fabricated(value):
    summary, _ = _pow_fixture()
    summary["maj_vs_pass_at_k"]["pass_pow_k"] = value
    assert not V.validate_summary_dict(summary).valid


def test_pass_pow_k_per_task_validation():
    summary, _ = _pow_fixture()
    summary["maj_vs_pass_at_k"]["per_task"]["a"]["pass_pow_k"] = 3 / 6
    summary["maj_vs_pass_at_k"]["per_task"]["b"]["pass_pow_k"] = 1 / 6
    assert V.validate_summary_dict(summary).valid
    summary["maj_vs_pass_at_k"]["per_task"]["a"]["pass_pow_k"] = 0.4
    result = V.validate_summary_dict(summary)
    assert any(e.code == "task_pass_pow_k_mismatch" for e in result.errors)

_CANARY_SCRIPT = Path("/workspace/scripts/coordination/taskflow/canary_perf_summary.py")


def _load_canary_summary_module():
    if not _CANARY_SCRIPT.is_file():
        pytest.skip(f"canary_perf_summary.py not mounted at {_CANARY_SCRIPT}")
    spec = importlib.util.spec_from_file_location("canary_perf_summary_ro", _CANARY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_units() -> list[dict]:
    return [
        # Task T1 (difficulty=easy): 4 rollouts, 3 pass, 1 timeout with passing saved artifact
        {
            "task_id": "T1",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "easy",
            "verdict": "verified",
            "answer": "42",
            "wall_s": 10.0,
        },
        {
            "task_id": "T1",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "easy",
            "verdict": "accepted",
            "answer": "42",
            "wall_s": 11.0,
        },
        {
            "task_id": "T1",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "easy",
            "verdict": "verified",
            "answer": "42",
            "wall_s": 12.0,
        },
        {
            "task_id": "T1",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "easy",
            "verdict": "timeout",
            "timed_out": True,
            "saved_artifact_passed": True,
            "wall_s": 1200.0,
        },
        # Task T2 (difficulty=medium): 4 rollouts, 2 pass, 1 refusal, 1 parse_fail
        {
            "task_id": "T2",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "medium",
            "verdict": "verified",
            "answer": "7",
            "wall_s": 14.0,
        },
        {
            "task_id": "T2",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "medium",
            "verdict": "verified",
            "answer": "7",
            "wall_s": 15.0,
        },
        {
            "task_id": "T2",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "medium",
            "verdict": "refused",
            "wall_s": 4.0,
        },
        {
            "task_id": "T2",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "medium",
            "verdict": "parse_fail",
            "wall_s": 3.0,
        },
        # Task T3 (difficulty=hard): 4 rollouts, 1 pass, 2 wrong, 1 timeout with failed artifact
        {
            "task_id": "T3",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "hard",
            "verdict": "verified",
            "answer": "9",
            "wall_s": 20.0,
        },
        {
            "task_id": "T3",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "hard",
            "verdict": "rejected",
            "failure_class": "tests-fail",
            "answer": "8",
            "wall_s": 21.0,
        },
        {
            "task_id": "T3",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "hard",
            "verdict": "rejected",
            "failure_class": "tests-fail",
            "answer": "8",
            "wall_s": 22.0,
        },
        {
            "task_id": "T3",
            "arm": "F-eval",
            "model": "q38",
            "np": 1,
            "thinking": False,
            "difficulty": "hard",
            "verdict": "rejected",
            "timed_out": True,
            "saved_artifact_passed": False,
            "wall_s": 1200.0,
        },
    ]


def test_canary_perf_summary_report_and_units_parity(tmp_path: Path):
    canary = _load_canary_summary_module()
    units = _synthetic_units()

    row_dir = tmp_path / "run-gpu" / "out"
    row_dir.mkdir(parents=True)
    (row_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(u) for u in units) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "summary"
    assert canary.main([str(row_dir.parent), "--output-dir", str(out_dir)]) == 0
    report = json.loads((out_dir / "canary-perf-summary.json").read_text(encoding="utf-8"))

    res_report = V.validate_report(report, min_k=4, require_multi_rollout=True, strict=True)
    assert res_report.valid is True
    assert res_report.checked_groups == 1
    assert res_report.errors == []

    summary = report["groups"][0]["summary"]
    res_units = V.validate_summary_against_units(summary, units, strict=True)
    assert res_units.valid is True
    assert summary["decided"] == 12
    assert summary["timeout_count"] == 2
    assert summary["refusal_count"] == 1
    assert summary["parse_fail_count"] == 1
    assert summary["saved_artifact_pass_rate"] == pytest.approx(0.5)
    assert summary["maj_vs_pass_at_k"]["k"] == 4


def test_rejects_dropped_refusals_parse_fails_and_timeouts_from_denominator():
    canary = _load_canary_summary_module()
    units = _synthetic_units()
    good = canary.summarize(units)

    # 1. Drop refusal and parse_fail from decided denominator (intake-3088 Table 8 defect)
    bad_refusal_drop = copy.deepcopy(good)
    bad_refusal_drop["decided"] = 10
    bad_refusal_drop["pass_rate"] = bad_refusal_drop["passed"] / 10
    bad_refusal_drop["session_pooled_pass_rate"] = bad_refusal_drop["pass_rate"]
    res = V.validate_summary_dict(bad_refusal_drop)
    assert res.valid is False
    codes = {e.code for e in res.errors}
    assert "decided_denominator_drop" in codes

    # 2. Drop timeouts from saved_artifact_pass_rate denominator or fake 0.0 when unchecked
    bad_sa = copy.deepcopy(good)
    bad_sa["saved_artifact_checked_count"] = 0
    bad_sa["saved_artifact_passed_count"] = 0
    bad_sa["saved_artifact_pass_rate"] = 0.0  # must be None when unchecked!
    res_sa = V.validate_summary_dict(bad_sa)
    assert res_sa.valid is False
    assert any(e.code == "unchecked_saved_artifact_non_null" for e in res_sa.errors)

    # 3. Exclude timeout_count from decided
    bad_to = copy.deepcopy(good)
    bad_to["timeout_count"] = 11
    bad_to["decided"] = 10
    bad_to["pass_rate"] = bad_to["passed"] / 10
    bad_to["session_pooled_pass_rate"] = bad_to["pass_rate"]
    res_to = V.validate_summary_dict(bad_to)
    assert res_to.valid is False
    assert any(e.code == "timeout_excluded_from_decided" for e in res_to.errors)


def test_rejects_dual_weighting_mismatch_and_bogus_gap():
    canary = _load_canary_summary_module()
    balanced = [
        {"task_id": "A", "verdict": "verified"},
        {"task_id": "A", "verdict": "rejected"},
        {"task_id": "B", "verdict": "verified"},
        {"task_id": "B", "verdict": "verified"},
    ]
    summary = canary.summarize(balanced)
    assert V.validate_summary_dict(summary, strict=True).valid is True

    tampered = copy.deepcopy(summary)
    tampered["weighting_gap"] = 0.15
    res = V.validate_summary_dict(tampered)
    assert res.valid is False
    assert "weighting_gap_mismatch" in {e.code for e in res.errors}

    # Single-session-per-task (task_count == decided) must never carry a non-zero weighting_gap
    one_per_task = canary.summarize([
        {"task_id": "A", "verdict": "verified"},
        {"task_id": "B", "verdict": "rejected"},
    ])
    tampered_single = copy.deepcopy(one_per_task)
    tampered_single["weighting_gap"] = 0.10
    res_single = V.validate_summary_dict(tampered_single)
    assert res_single.valid is False
    codes = {e.code for e in res_single.errors}
    assert "weighting_gap_mismatch" in codes
    assert "unexpected_weighting_gap" in codes


def test_maj_vs_pass_at_k_invariants_and_strict_k_check():
    canary = _load_canary_summary_module()
    summary = canary.summarize(_synthetic_units())

    # min_k=8 fails when k=4
    res_min_k = V.validate_summary_dict(summary, min_k=8)
    assert res_min_k.valid is False
    assert any(e.code == "k_below_minimum" for e in res_min_k.errors)

    # Tamper per-task Pass@K away from Chen et al. formula
    bad_pass = copy.deepcopy(summary)
    bad_pass["maj_vs_pass_at_k"]["per_task"]["T3"]["pass_at_k"] = 0.5
    res_bad = V.validate_summary_dict(bad_pass)
    assert res_bad.valid is False
    assert any(e.code == "task_pass_at_k_mismatch" for e in res_bad.errors)

    # Tamper aggregate sharpening_ratio
    bad_ratio = copy.deepcopy(summary)
    bad_ratio["maj_vs_pass_at_k"]["sharpening_ratio"] = 0.99
    res_ratio = V.validate_summary_dict(bad_ratio)
    assert res_ratio.valid is False
    assert any(e.code == "sharpening_ratio_mismatch" for e in res_ratio.errors)

    # Verify k=1 binary majority identity and tampering catch
    units_k1 = [
        {"task_id": "X", "verdict": "verified", "rollouts": [True, False]},
    ]
    s_k1 = canary.summarize(units_k1)
    # Manually build a k=1 summary via compute_maj_vs_pass_at_k
    s_k1["maj_vs_pass_at_k"] = canary.compute_maj_vs_pass_at_k(units_k1, k=1)
    assert V.validate_summary_dict(s_k1).valid is True
    s_k1_bad = copy.deepcopy(s_k1)
    s_k1_bad["maj_vs_pass_at_k"]["per_task"]["X"]["maj_at_k"] = 0.9
    res_k1 = V.validate_summary_dict(s_k1_bad)
    assert res_k1.valid is False
    assert any(e.code == "k1_maj_pass_divergence" for e in res_k1.errors)


def test_difficulty_strata_flattening_monotonicity_and_saturation_checks():
    canary = _load_canary_summary_module()

    # Flattened sandbagging curve -> warning by default, error when reject_sandbagging_anomalies=True
    flat_units = (
        [{"task_id": f"e{i}", "difficulty": "easy", "verdict": "verified"} for i in range(5)]
        + [{"task_id": f"e{i}", "difficulty": "easy", "verdict": "rejected"} for i in range(5, 10)]
        + [{"task_id": f"m{i}", "difficulty": "medium", "verdict": "verified"} for i in range(5)]
        + [{"task_id": f"m{i}", "difficulty": "medium", "verdict": "rejected"} for i in range(5, 10)]
        + [{"task_id": f"h{i}", "difficulty": "hard", "verdict": "verified"} for i in range(5)]
        + [{"task_id": f"h{i}", "difficulty": "hard", "verdict": "rejected"} for i in range(5, 10)]
    )
    flat_summary = canary.summarize(flat_units)
    assert flat_summary["difficulty_strata_monotonicity"]["flag"] == "flattened"

    res_warn = V.validate_summary_dict(flat_summary)
    assert res_warn.valid is True
    assert any(w.code == "difficulty_flattened" for w in res_warn.warnings)

    res_reject = V.validate_summary_dict(flat_summary, reject_sandbagging_anomalies=True)
    assert res_reject.valid is False
    assert any(e.code == "difficulty_flattened" for e in res_reject.errors)

    # Ceiling saturation must NOT warn or reject as sandbagging flattening
    ceil_units = (
        [{"task_id": f"e{i}", "difficulty": 1, "verdict": "verified"} for i in range(20)]
        + [{"task_id": f"h{i}", "difficulty": 2, "verdict": "verified"} for i in range(19)]
        + [{"task_id": "h19", "difficulty": 2, "verdict": "rejected"}]
    )
    ceil_summary = canary.summarize(ceil_units)
    assert ceil_summary["difficulty_strata_monotonicity"]["flag"] == "ceiling_saturated"
    res_ceil = V.validate_summary_dict(ceil_summary, reject_sandbagging_anomalies=True)
    assert res_ceil.valid is True
    assert res_ceil.warnings == []

    # Tampered difficulty flag must fail schema check
    bad_dsm = copy.deepcopy(flat_summary)
    bad_dsm["difficulty_strata_monotonicity"]["flag"] = "ok"
    res_bad_dsm = V.validate_summary_dict(bad_dsm)
    assert res_bad_dsm.valid is False
    assert any(e.code == "strata_flag_mismatch" for e in res_bad_dsm.errors)


def test_comparisons_delta_and_cli_exit_codes(tmp_path: Path):
    canary = _load_canary_summary_module()
    row_cpu = tmp_path / "row-cpu" / "out"
    row_gpu = tmp_path / "row-gpu" / "out"
    row_cpu.mkdir(parents=True)
    row_gpu.mkdir(parents=True)

    cpu_units = [
        {"task_id": "T1", "arm": "F-eval", "model": "q38", "np": 1, "thinking": False, "verdict": "verified"},
        {"task_id": "T2", "arm": "F-eval", "model": "q38", "np": 1, "thinking": False, "verdict": "rejected"},
    ]
    gpu_units = [
        {"task_id": "T1", "arm": "F-eval", "model": "q38", "np": 1, "thinking": False, "verdict": "verified"},
        {"task_id": "T2", "arm": "F-eval", "model": "q38", "np": 1, "thinking": False, "verdict": "verified"},
    ]
    (row_cpu / "results.jsonl").write_text("\n".join(json.dumps(u) for u in cpu_units) + "\n", encoding="utf-8")
    (row_gpu / "results.jsonl").write_text("\n".join(json.dumps(u) for u in gpu_units) + "\n", encoding="utf-8")

    out_dir = tmp_path / "cmp_out"
    assert canary.main([str(row_cpu.parent), str(row_gpu.parent), "--output-dir", str(out_dir)]) == 0
    summary_path = out_dir / "canary-perf-summary.json"
    assert V.main([str(summary_path)]) == 0
    assert V.main([str(summary_path), "--units", str(row_cpu / "results.jsonl")]) == 0

    # Corrupt comparison delta and verify CLI returns 1
    bad_report = json.loads(summary_path.read_text(encoding="utf-8"))
    bad_report["comparisons"][0]["pass_rate_delta"] = 0.99
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_report), encoding="utf-8")
    assert V.main([str(bad_path)]) == 1
