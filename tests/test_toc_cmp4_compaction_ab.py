"""Unit tests for TOC-CMP-4 pre-registered compaction A/B evaluator & power verifier."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.eval import toc_cmp4_compaction_ab as cmp4


def _make_baseline_rows(n_points: int = 30, repeats: int = 8, seed: int = 101) -> list[dict]:
    return cmp4.generate_synthetic_ab_dataset(
        model_id="qwen3.6-35b-a3b-q8_0",
        n_points=n_points,
        repeats=repeats,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 1. Fail-Closed Design Validation
# ---------------------------------------------------------------------------


def test_validation_point_count_boundary_29_fails_30_passes():
    rows_29 = _make_baseline_rows(n_points=29, repeats=8)
    with pytest.raises(cmp4.CompactionABValidationError, match=">= 30"):
        cmp4.validate_experiment_design(rows_29)

    rows_30 = _make_baseline_rows(n_points=30, repeats=8)
    validated = cmp4.validate_experiment_design(rows_30)
    assert validated["qwen3.6-35b-a3b-q8_0"].strata_counts == {
        "early": 10,
        "middle": 10,
        "late": 10,
    }


def test_validation_repeat_bounds_7_and_13_fail_8_and_12_pass():
    for bad_repeats in (7, 13):
        rows_bad = _make_baseline_rows(n_points=30, repeats=bad_repeats)
        with pytest.raises(cmp4.CompactionABValidationError, match="outside \\[8, 12\\]"):
            cmp4.validate_experiment_design(rows_bad)

    for good_repeats in (8, 12):
        rows_good = _make_baseline_rows(n_points=30, repeats=good_repeats)
        validated = cmp4.validate_experiment_design(rows_good)
        pts = validated["qwen3.6-35b-a3b-q8_0"].points
        assert len(pts) == 30
        assert pts[0].arms["raw_tail"].repeats == good_repeats


@pytest.mark.parametrize("dropped_arm", ["raw_tail", "summary", "fifo"])
def test_validation_missing_arm_fails(dropped_arm: str):
    rows = _make_baseline_rows(n_points=30, repeats=8)
    filtered = [
        r for r in rows if not (r["point_id"] == "pt_005" and r["arm"] == dropped_arm)
    ]
    with pytest.raises(cmp4.CompactionABValidationError, match="missing required arm"):
        cmp4.validate_experiment_design(filtered)


def test_validation_unpaired_boundary_and_mismatched_repeats_or_seeds_fail():
    # Unpaired stratum within a point
    rows_bad_stratum = _make_baseline_rows(n_points=30, repeats=8)
    for row in rows_bad_stratum:
        if row["point_id"] == "pt_000" and row["arm"] == "fifo":
            row["stratum"] = "late"
            break
    with pytest.raises(cmp4.CompactionABValidationError, match="inconsistent boundary stratum"):
        cmp4.validate_experiment_design(rows_bad_stratum)

    # Unpaired boundary_turn within a point
    rows_bad_turn = _make_baseline_rows(n_points=30, repeats=8)
    for row in rows_bad_turn:
        if row["point_id"] == "pt_001" and row["arm"] == "summary":
            row["boundary_turn"] = 999
            break
    with pytest.raises(cmp4.CompactionABValidationError, match="inconsistent boundary_turn"):
        cmp4.validate_experiment_design(rows_bad_turn)

    # Mismatched repeat IDs across arms
    rows_bad_rep = _make_baseline_rows(n_points=30, repeats=8)
    for row in rows_bad_rep:
        if row["point_id"] == "pt_002" and row["arm"] == "fifo" and row["repeat"] == 7:
            row["repeat"] = 99
            break
    with pytest.raises(cmp4.CompactionABValidationError, match="unpaired repeat IDs"):
        cmp4.validate_experiment_design(rows_bad_rep)

    # Mismatched shared seed across arms at same repeat
    rows_bad_seed = _make_baseline_rows(n_points=30, repeats=8)
    for row in rows_bad_seed:
        if row["point_id"] == "pt_003" and row["arm"] == "raw_tail" and row["repeat"] == 0:
            row["seed"] += 1
            break
    with pytest.raises(cmp4.CompactionABValidationError, match="mismatched repeat seeds"):
        cmp4.validate_experiment_design(rows_bad_seed)


def test_validation_malformed_fields_and_void_point_accounting():
    # Out-of-range / NaN baps rejected
    rows_nan = _make_baseline_rows(n_points=30, repeats=8)
    rows_nan[0]["baps"] = float("nan")
    with pytest.raises(cmp4.CompactionABValidationError, match="finite number"):
        cmp4.validate_experiment_design(rows_nan)

    # non_terminal=True with correct=True rejected
    rows_nt = _make_baseline_rows(n_points=30, repeats=8)
    rows_nt[0]["non_terminal"] = True
    rows_nt[0]["correct"] = True
    with pytest.raises(cmp4.CompactionABValidationError, match="non_terminal=True"):
        cmp4.validate_experiment_design(rows_nt)

    # Voiding 1 point out of 30 leaves 29 -> must fail
    rows_30_void = _make_baseline_rows(n_points=30, repeats=8)
    rows_30_void.append(
        {
            "model_id": "qwen3.6-35b-a3b-q8_0",
            "point_id": "pt_000",
            "stratum": "early",
            "boundary_turn": 6,
            "valid": False,
            "void_point": True,
        }
    )
    with pytest.raises(cmp4.CompactionABValidationError, match="only 29 valid paired"):
        cmp4.validate_experiment_design(rows_30_void)

    # Voiding 1 point out of 31 leaves 30 -> passes and records void count
    rows_31_void = _make_baseline_rows(n_points=31, repeats=8)
    rows_31_void.append(
        {
            "model_id": "qwen3.6-35b-a3b-q8_0",
            "point_id": "pt_000",
            "stratum": "early",
            "boundary_turn": 6,
            "valid": False,
            "void_point": True,
        }
    )
    validated = cmp4.validate_experiment_design(rows_31_void)
    ds = validated["qwen3.6-35b-a3b-q8_0"]
    assert len(ds.points) == 30
    assert ds.voided_points_by_stratum["early"] == 1


def test_compute_baps_excludes_deliberate_rereads_and_rejects_empty():
    assert cmp4.compute_baps([]) is None
    actions = [
        {"blocked": True, "error": False, "deliberate_reread": True},
        {"blocked": True, "error": False, "deliberate_reread": False},
        {"blocked": False, "error": True, "deliberate_reread": False},
        {"blocked": False, "error": False, "deliberate_reread": False},
        {"blocked": False, "error": False, "deliberate_reread": False},
        {"blocked": True, "error": True, "deliberate_reread": False},  # 6th ignored
    ]
    # 2 blocked/error (indices 1 and 2) out of first 5 actions (reread at 0 excluded from numerator)
    assert cmp4.compute_baps(actions) == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# 2. Exact Pass^3 Combinatoric Math & Calibration
# ---------------------------------------------------------------------------


def test_pass_k_exact_combinatorics_and_unbiasedness():
    assert cmp4.compute_pass_k(3, 8, k=3) == pytest.approx(1.0 / 56.0, abs=1e-15)
    assert cmp4.compute_pass_k(8, 8, k=3) == pytest.approx(1.0, abs=1e-15)
    assert cmp4.compute_pass_k(2, 8, k=3) == pytest.approx(0.0, abs=1e-15)
    assert cmp4.compute_pass_k(0, 8, k=3) == pytest.approx(0.0, abs=1e-15)
    assert cmp4.compute_pass_k(5, 10, k=3) == pytest.approx(
        math.comb(5, 3) / math.comb(10, 3), abs=1e-15
    )

    with pytest.raises(ValueError):
        cmp4.compute_pass_k(2, 2, k=3)
    with pytest.raises(ValueError):
        cmp4.compute_pass_k(9, 8, k=3)

    cal = cmp4.compute_pass_k_calibration(3, 8, k=3)
    assert cal["unbiased_pass_pow_k"] == pytest.approx(1.0 / 56.0)
    assert cal["biased_p_hat_pow_k"] == pytest.approx((3.0 / 8.0) ** 3)
    assert cal["bias_difference"] > 0.03  # (3/8)^3 = 0.05273 vs 1/56 = 0.01786

    # Monte-Carlo unbiasedness sanity check: E[C(S, 3) / C(R, 3)] == p^3
    rng = np.random.default_rng(2026)
    p_true = 0.45
    repeats = 8
    draws = rng.binomial(n=repeats, p=p_true, size=50_000)
    unbiased_vals = np.array([cmp4.compute_pass_k(int(s), repeats, k=3) for s in draws])
    biased_vals = (draws / repeats) ** 3
    assert float(np.mean(unbiased_vals)) == pytest.approx(p_true**3, abs=0.003)
    assert float(np.mean(biased_vals)) > (p_true**3) + 0.025


# ---------------------------------------------------------------------------
# 3. Reproducible Boundary-Stratified Bootstrap & MDE Power Verification
# ---------------------------------------------------------------------------


def test_bootstrap_bitwise_reproducibility_and_joint_coherence():
    rows = _make_baseline_rows(n_points=30, repeats=8, seed=77)
    rep1 = cmp4.evaluate_compaction_ab(rows, n_boot=2000, seed=42)
    rep2 = cmp4.evaluate_compaction_ab(rows, n_boot=2000, seed=42)
    assert json.dumps(rep1, sort_keys=True) == json.dumps(rep2, sort_keys=True)

    boot_direct = cmp4.boundary_stratified_bootstrap(
        rows, arm_a="raw_tail", arm_b="summary", n_boot=2000, seed=42
    )
    boot_from_eval = rep1["models"]["qwen3.6-35b-a3b-q8_0"]["contrasts"]["raw_tail - summary"]
    for key in (
        "delta",
        "ci_95_bca",
        "ci_95_percentile",
        "ci_bonferroni_familywise",
        "p_value_two_sided",
        "holm_adjusted_p",
        "mde_cleared",
        "verdict",
    ):
        assert boot_direct[key] == boot_from_eval[key]

    # Reversed contrast sign flips cleanly
    boot_rev = cmp4.boundary_stratified_bootstrap(
        rows, arm_a="summary", arm_b="raw_tail", n_boot=2000, seed=42
    )
    assert boot_rev["delta"] == pytest.approx(-boot_direct["delta"], abs=1e-15)
    assert boot_rev["holm_adjusted_p"] == boot_direct["holm_adjusted_p"]


def test_null_data_ci_covers_zero_and_planted_mde_detected():
    # Null data: equal arm BAPS means -> 95% CI covers 0, MDE not cleared
    null_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="m_null",
        n_points=30,
        repeats=8,
        seed=17,
        arm_baps_means={"raw_tail": 0.25, "summary": 0.25, "fifo": 0.25},
        arm_success_probs={"raw_tail": 0.70, "summary": 0.70, "fifo": 0.70},
        between_sd=0.08,
        within_sd=0.14,
    )
    null_report = cmp4.evaluate_compaction_ab(null_rows, n_boot=3000, seed=42)
    m_null = null_report["models"]["m_null"]
    assert m_null["overall_verdict"] == "no_effect_established"
    for contrast in m_null["contrasts"].values():
        assert contrast["ci_95_percentile"][0] <= 0.0 <= contrast["ci_95_percentile"][1]
        assert contrast["mde_cleared"] is False

    # Planted >= 0.10 MDE effect: summary reduces BAPS by 0.13 vs raw_tail and 0.12 vs fifo
    planted_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="m_effect",
        n_points=30,
        repeats=10,
        seed=23,
        arm_baps_means={"raw_tail": 0.34, "summary": 0.19, "fifo": 0.33},
        arm_success_probs={"raw_tail": 0.60, "summary": 0.80, "fifo": 0.58},
        between_sd=0.06,
        within_sd=0.12,
        non_terminal_prob=0.05,
    )
    eff_report = cmp4.evaluate_compaction_ab(planted_rows, n_boot=4000, seed=42)
    m_eff = eff_report["models"]["m_effect"]
    assert m_eff["overall_verdict"] == "effect_detected"

    c_rs = m_eff["contrasts"]["raw_tail - summary"]
    assert c_rs["delta"] >= 0.10
    assert c_rs["ci_95_bca"][0] > 0.0
    assert c_rs["holm_adjusted_p"] < 0.05
    assert c_rs["mde_cleared"] is True
    assert c_rs["verdict"] == "effect_detected"

    # Co-primary Pass^3 and Pass^1 reported alongside BAPS
    assert (
        m_eff["arms"]["summary"]["pass_pow_3"]["mean"]
        > m_eff["arms"]["raw_tail"]["pass_pow_3"]["mean"]
    )
    assert (
        m_eff["arms"]["summary"]["pass_at_1_accuracy"]["mean"]
        > m_eff["arms"]["raw_tail"]["pass_at_1_accuracy"]["mean"]
    )
    assert m_eff["arms"]["summary"]["non_termination_rate"]["mean"] >= 0.0


def test_floor_effect_and_sub_mde_significance_and_multi_model_separation():
    # Floor effect: all BAPS == 0.0
    floor_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="m_floor",
        n_points=30,
        repeats=8,
        seed=5,
        arm_baps_means={"raw_tail": 0.0, "summary": 0.0, "fifo": 0.0},
        between_sd=0.0,
        within_sd=0.0,
    )
    # Multi-model check: append a second distinct model with real effect
    other_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="m_other",
        n_points=30,
        repeats=8,
        seed=9,
        arm_baps_means={"raw_tail": 0.32, "summary": 0.18, "fifo": 0.31},
        between_sd=0.05,
        within_sd=0.10,
    )
    combined = cmp4.evaluate_compaction_ab(floor_rows + other_rows, n_boot=1000, seed=42)
    assert set(combined["models"].keys()) == {"m_floor", "m_other"}
    assert combined["models"]["m_floor"]["floor_effect"] is True
    assert combined["models"]["m_floor"]["overall_verdict"] == "floor_effect"
    assert combined["models"]["m_other"]["overall_verdict"] == "effect_detected"

    # Sub-MDE significant effect: delta ~ 0.04 < 0.10 with very low noise
    sub_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="m_sub",
        n_points=30,
        repeats=10,
        seed=11,
        arm_baps_means={"raw_tail": 0.24, "summary": 0.20, "fifo": 0.24},
        between_sd=0.01,
        within_sd=0.02,
    )
    sub_rep = cmp4.evaluate_compaction_ab(sub_rows, n_boot=2000, seed=42)
    assert sub_rep["models"]["m_sub"]["overall_verdict"] == "statistically_significant_below_mde"
    assert sub_rep["models"]["m_sub"]["contrasts"]["raw_tail - summary"]["mde_cleared"] is False


def test_verify_mde_power_30x8_and_30x12_meet_80pct_target():
    pw_8 = cmp4.verify_mde_power(
        n_points=30, repeats=8, mde=0.10, within_sd=0.25, between_sd=0.12, n_sim=1000, seed=42
    )
    assert pw_8["design_compliant"] is True
    assert pw_8["power_meets_target"] is True
    assert pw_8["analytic_power_alpha_05"] >= 0.80
    assert pw_8["analytic_power_holm_step1"] >= 0.80
    assert pw_8["mc_power_alpha_05"] >= 0.80
    assert pw_8["mc_power_holm_step1"] >= 0.80
    assert 0.02 <= pw_8["mc_null_type1_error_alpha_05"] <= 0.08

    pw_12 = cmp4.verify_mde_power(
        n_points=30, repeats=12, mde=0.10, within_sd=0.25, between_sd=0.12, n_sim=1000, seed=42
    )
    assert pw_12["design_compliant"] is True
    assert pw_12["power_meets_target"] is True
    assert pw_12["analytic_power_alpha_05"] > pw_8["analytic_power_alpha_05"]


# ---------------------------------------------------------------------------
# 4. CLI End-to-End JSON Report Generation
# ---------------------------------------------------------------------------


def test_cli_evaluate_and_power_end_to_end(tmp_path: Path):
    fixture_rows = cmp4.generate_synthetic_ab_dataset(
        model_id="qwen3.6-35b-a3b-q8_0",
        n_points=30,
        repeats=8,
        seed=42,
        arm_baps_means={"raw_tail": 0.35, "summary": 0.20, "fifo": 0.33},
        arm_success_probs={"raw_tail": 0.62, "summary": 0.80, "fifo": 0.60},
        between_sd=0.06,
        within_sd=0.12,
    )
    input_path = tmp_path / "fixture.json"
    output_path = tmp_path / "report.json"
    power_path = tmp_path / "power.json"
    input_path.write_text(json.dumps({"runs": fixture_rows}), encoding="utf-8")

    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "eval"
        / "toc_cmp4_compaction_ab.py"
    )

    proc_eval = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "evaluate",
            str(input_path),
            "--n-boot",
            "1000",
            "--seed",
            "42",
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_eval.returncode == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["schema"] == "toc_cmp4.ab_report.v1"
    assert report["protocol_id"] == "TOC-CMP-4"
    model_rep = report["models"]["qwen3.6-35b-a3b-q8_0"]
    assert model_rep["n_paired_points"] == 30
    assert model_rep["repeats_per_arm_values"] == [8]
    assert set(model_rep["arms"].keys()) == {"raw_tail", "summary", "fifo"}
    assert set(model_rep["contrasts"].keys()) == {
        "raw_tail - summary",
        "raw_tail - fifo",
        "summary - fifo",
    }

    proc_power = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "power",
            "--n-points",
            "30",
            "--repeats",
            "8",
            "--n-sim",
            "1000",
            "--seed",
            "42",
            "--output",
            str(power_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_power.returncode == 0
    power_rep = json.loads(power_path.read_text(encoding="utf-8"))
    assert power_rep["power_meets_target"] is True
