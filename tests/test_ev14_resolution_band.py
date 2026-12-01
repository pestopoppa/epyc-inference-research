"""Serial unit and real-log verification tests for EV-14a & EV-14b."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from scripts.benchmark import eval_suite_resolution_band as mod

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "EV-14A-14B-RESOLUTION-BAND.json"
)


# --------------------------------------------------------------------------- #
# 1. MAD, IQR, Quantization Collapse, and Bootstrap CI Math
# --------------------------------------------------------------------------- #
def test_compute_mad_and_iqr_exact():
    vals = [1.0, 1.5, 2.0, 2.0, 2.5, 3.0]
    med, raw_mad, sigma_mad = mod.compute_mad(vals)
    assert math.isclose(med, 2.0, rel_tol=1e-12)
    assert math.isclose(raw_mad, 0.5, rel_tol=1e-12)
    assert math.isclose(sigma_mad, 0.5 * mod.MAD_CONSISTENCY, rel_tol=1e-12)

    iqr = mod.compute_iqr(vals)
    # Q25 at idx 1.25 -> 1.5 + 0.25*(2.0 - 1.5) = 1.625
    # Q75 at idx 3.75 -> 2.0 + 0.75*(2.5 - 2.0) = 2.375 -> IQR = 0.75
    assert math.isclose(iqr, 0.75, rel_tol=1e-12)


def test_mad_collapse_preserves_std_and_single_flip_quantum():
    # Simulate 2-question suite (quantum=1.5) where 8/10 repeats score 3.0 and 2/10 score 1.5
    scores = [3.0] * 8 + [1.5] * 2
    st = mod.summarize_suite_resolution(
        "agentic", scores, [2] * 10, stratum="synthetic", n_boot=300, seed=7
    )
    assert st.n_runs == 10
    assert st.sufficient_repeats is True
    assert st.repeat_tier == "sufficient_repeats"
    assert st.mad == 0.0
    assert st.mad_collapsed is True
    assert st.std > 0.6
    assert st.effective_sigma == st.std
    assert st.single_flip_quantum == 1.5
    assert st.resolution_band_half_width >= 1.5
    assert st.mde_80pct_power >= st.resolution_band_half_width
    assert st.mean_ci_95[0] <= st.mean <= st.mean_ci_95[1]


def test_bootstrap_deterministic_and_single_run_fallback():
    scores = [0.0, 1.5, 1.5, 3.0, 1.5, 2.0, 1.0, 1.5]
    ci_a = mod.bootstrap_suite_cis(scores, 1.0, n_boot=400, seed=123)
    ci_b = mod.bootstrap_suite_cis(scores, 1.0, n_boot=400, seed=123)
    assert ci_a == ci_b

    single = mod.summarize_suite_resolution("rare_suite", [1.5], [2], n_boot=100)
    assert single.n_runs == 1
    assert single.repeat_tier == "single_run_no_spread"
    assert single.sufficient_repeats is False
    assert single.std == 0.0
    assert single.mad == 0.0
    assert single.resolution_band_half_width == 1.5
    assert single.mean_ci_95 == (1.5, 1.5)


def test_empty_inputs_fail_closed():
    with pytest.raises(ValueError):
        mod.compute_mad([])
    with pytest.raises(ValueError):
        mod.compute_iqr([])
    with pytest.raises(ValueError):
        mod.summarize_suite_resolution("empty", [float("nan")])


# --------------------------------------------------------------------------- #
# 2. Stratification & Clean-Row Filtering
# --------------------------------------------------------------------------- #
def test_clean_filter_and_sufficient_vs_sparse_separation():
    rows = [
        # Corrupted row -> excluded
        {
            "trial_id": 1,
            "tier": 1,
            "reliability": 1.0,
            "bug_corrupted_by": "exogenous_operator_reload",
            "eval_details": {"per_suite_quality": {"general": 3.0}},
        },
        # Below reliability floor -> excluded
        {
            "trial_id": 2,
            "tier": 1,
            "reliability": 0.79,
            "bug_corrupted_by": "",
            "eval_details": {"per_suite_quality": {"general": 3.0}},
        },
        # Wrong tier -> excluded
        {
            "trial_id": 3,
            "tier": 2,
            "reliability": 1.0,
            "bug_corrupted_by": "",
            "eval_details": {"per_suite_quality": {"general": 3.0}},
        },
    ]
    # Add 12 clean rows for 'general' (sufficient) and 3 clean rows for 'aime' (sparse)
    for idx in range(10, 22):
        psq = {"general": 2.4 if idx % 2 == 0 else 3.0}
        psc = {"general": 5}
        if idx < 13:
            psq["aime"] = 0.0 if idx % 2 == 0 else 3.0
            psc["aime"] = 1
        rows.append(
            {
                "trial_id": idx,
                "tier": 1,
                "reliability": 0.95,
                "bug_corrupted_by": "",
                "eval_details": {"per_suite_quality": psq, "details": {"per_suite_counts": psc}},
            }
        )

    clean = [r for r in rows if mod.is_clean_t1_trial(r)]
    assert len(clean) == 12

    summary = mod.analyze_stratum(clean, stratum="unit_test", n_boot=200)
    assert summary["n_trials"] == 12
    assert summary["sufficient_repeat_suites"] == ["general"]
    assert summary["sparse_suites"] == ["aime"]


# --------------------------------------------------------------------------- #
# 3. EV-14b / EV-14b' Asymmetry & Three-State Gate Verdict
# --------------------------------------------------------------------------- #
def test_asymmetric_band_models_pinned_scalar_and_zero_fill():
    sym = mod.compute_asymmetric_band(
        effective_sigma=0.5,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(
            z_upper=2.0,
            z_lower=2.0,
            baseline_is_pinned_scalar=False,
            candidate_reliability=1.0,
        ),
    )
    assert math.isclose(sym.upper_bound, 1.0, rel_tol=1e-6)
    assert math.isclose(sym.lower_bound, 1.0, rel_tol=1e-6)
    assert sym.pin_variance_inflation == 0.0
    assert sym.zero_fill_allowance == 0.0

    asym = mod.compute_asymmetric_band(
        effective_sigma=0.5,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(
            z_upper=2.0,
            z_lower=2.0,
            baseline_replicates=1,
            candidate_replicates=1,
            baseline_is_pinned_scalar=True,
            candidate_reliability=0.90,
            baseline_quality=2.0,
        ),
    )
    # Both upper and lower bounds reflect sqrt(2) pinned-scalar baseline variance;
    # lower bound additionally carries candidate zero-fill allowance (0.10 * 2.0 = 0.2)
    expected_sym_pin = 2.0 * (0.5 * math.sqrt(2.0))
    assert math.isclose(asym.upper_bound, expected_sym_pin, abs_tol=1e-4)
    assert asym.pin_variance_inflation > 0.2
    assert math.isclose(asym.zero_fill_allowance, 0.2, rel_tol=1e-6)
    assert math.isclose(asym.lower_bound, expected_sym_pin + 0.2, abs_tol=1e-4)

    # K=4 replicates shrink sigma_candidate_eff by 1/2 and quantum by 1/4
    rep4 = mod.compute_asymmetric_band(
        effective_sigma=0.5,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(
            z_upper=2.0,
            z_lower=2.0,
            baseline_replicates=4,
            candidate_replicates=4,
            baseline_is_pinned_scalar=True,
            candidate_reliability=1.0,
        ),
    )
    assert rep4.upper_bound < asym.upper_bound
    assert rep4.lower_bound < asym.lower_bound


def test_three_state_gate_verdicts_and_safety_guards():
    # Sub-band positive delta (+0.4 <= upper_bound=1.0) MUST be INCONCLUSIVE, never CLEAR_PASS
    inc_pos = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=2.4,
        baseline_quality=2.0,
        effective_sigma=0.5,
        single_flip_quantum=1.0,
        params=mod.AsymmetryParameters(candidate_reliability=1.0, baseline_n=5),
    )
    assert inc_pos.verdict == mod.ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE
    assert "positive_sub_band_delta_not_promoted" in inc_pos.reasons
    assert inc_pos.recommended_action == "hold_for_paired_replicate"

    # Sub-band negative delta (-1.2 inside -lower_bound ~ -1.414) MUST be INCONCLUSIVE
    inc_neg = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=0.8,
        baseline_quality=2.0,
        effective_sigma=0.5,
        single_flip_quantum=1.0,
        params=mod.AsymmetryParameters(candidate_reliability=1.0, baseline_n=5),
    )
    assert inc_neg.verdict == mod.ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE
    assert "negative_sub_band_delta_not_reverted" in inc_neg.reasons

    # Large improvement above upper_bound (~1.414) -> CLEAR_PASS
    clear_pass = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=3.0,
        baseline_quality=1.5,
        effective_sigma=0.5,
        single_flip_quantum=1.0,
        params=mod.AsymmetryParameters(candidate_reliability=1.0, baseline_n=5),
    )
    assert clear_pass.verdict == mod.ThreeStateVerdict.CLEAR_PASS

    # Large drop below -lower_bound with adequate baseline_n -> CLEAR_REGRESSION
    clear_reg = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=0.0,
        baseline_quality=2.0,
        effective_sigma=0.5,
        single_flip_quantum=1.0,
        params=mod.AsymmetryParameters(candidate_reliability=1.0, baseline_n=5),
    )
    assert clear_reg.verdict == mod.ThreeStateVerdict.CLEAR_REGRESSION

    # Same drop against sparse baseline_n=2 (<5) -> demoted to advisory INCONCLUSIVE
    sparse_guard = mod.evaluate_three_state_gate(
        suite="debugbench",
        candidate_quality=0.0,
        baseline_quality=2.0,
        effective_sigma=0.5,
        single_flip_quantum=1.0,
        params=mod.AsymmetryParameters(candidate_reliability=1.0, baseline_n=2),
    )
    assert sparse_guard.verdict == mod.ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE
    assert sparse_guard.sparse_baseline_advisory is True

    # Reliability below floor -> INCONCLUSIVE retry, never CLEAR_PASS even if score=3.0
    rel_fail = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=3.0,
        baseline_quality=1.0,
        effective_sigma=0.2,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(candidate_reliability=0.75, baseline_n=5),
    )
    assert rel_fail.verdict == mod.ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE
    assert rel_fail.recommended_action == "retry_unmeasured_or_infra_blocked"

    # Non-finite quality -> fail-closed CLEAR_REGRESSION
    nan_fail = mod.evaluate_three_state_gate(
        suite="hotpotqa",
        candidate_quality=float("nan"),
        baseline_quality=2.0,
        effective_sigma=0.2,
        single_flip_quantum=0.5,
    )
    assert nan_fail.verdict == mod.ThreeStateVerdict.CLEAR_REGRESSION


def test_aggregate_gate_rollup():
    s_pass = mod.evaluate_three_state_gate(
        suite="s1",
        candidate_quality=2.8,
        baseline_quality=1.5,
        effective_sigma=0.3,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(baseline_n=10),
    )
    s_reg = mod.evaluate_three_state_gate(
        suite="s2",
        candidate_quality=0.1,
        baseline_quality=2.5,
        effective_sigma=0.3,
        single_flip_quantum=0.5,
        params=mod.AsymmetryParameters(baseline_n=10),
    )
    # Even if aggregate delta is positive, a non-advisory regressing suite triggers CLEAR_REGRESSION
    agg = mod.evaluate_aggregate_three_state_gate(
        aggregate_candidate_quality=2.2,
        aggregate_baseline_quality=1.8,
        aggregate_sigma=0.1,
        aggregate_quantum=0.06,
        suite_decisions=[s_pass, s_reg],
    )
    assert agg.verdict == mod.ThreeStateVerdict.CLEAR_REGRESSION
    assert agg.regressing_suites == ("s2",)

    # Sub-band aggregate improvement with no regressing suites -> INCONCLUSIVE
    agg_inc = mod.evaluate_aggregate_three_state_gate(
        aggregate_candidate_quality=1.85,
        aggregate_baseline_quality=1.80,
        aggregate_sigma=0.1,
        aggregate_quantum=0.06,
        suite_decisions=[s_pass],
    )
    assert agg_inc.verdict == mod.ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE


# --------------------------------------------------------------------------- #
# 4. Calibrated Curves & EV-14b Decision Package
# --------------------------------------------------------------------------- #
def test_calibration_curves_and_decision_package():
    cal = mod.calibrate_false_alarm_vs_missed_regression(n_mc=800, seed=42)
    curves = cal["curves"]
    # K=1 has 2 modes x 5 z = 10; K=2,3 have 3 modes x 5 z = 30 -> total 40
    assert len(curves) == 40

    def get(mode: str, k: int, z: float) -> dict:
        return next(
            r
            for r in curves
            if r["mode"] == mode and r["candidate_replicates"] == k and r["z_threshold"] == z
        )

    asym_k1 = get("asymmetric_ev14b_pinned", 1, 2.0)
    sym_k1 = get("symmetric_3state", 1, 2.0)
    paired_k3 = get("paired_replicate_ev14b", 3, 2.0)

    # Asymmetric EV-14b' reduces K=1 null false-alarm revert rate relative to symmetric z=2.0
    assert asym_k1["null_false_alarm_revert_rate"] < sym_k1["null_false_alarm_revert_rate"]
    # Paired replicates (Option B) strictly improve regression detection at delta=-1.00
    assert (
        paired_k3["missed_regression_rate_by_delta"]["-1.00"]
        < asym_k1["missed_regression_rate_by_delta"]["-1.00"]
    )
    # Legacy binary MAD_ZERO_MIN_DELTA=0.2 has high false-promotion noise
    assert cal["legacy_binary_gate"]["null_false_promotion_rate"] > 0.25

    pkg = mod.build_ev14b_decision_package(cal)
    assert pkg["recommended_option"] == mod.InconclusivePolicy.HOLD_FOR_PAIRED_REPLICATE.value
    option_names = [o["option"] for o in pkg["options"]]
    assert option_names == [
        "BLOCK_PROMOTION_AND_REVERT",
        "HOLD_FOR_PAIRED_REPLICATE",
        "SOFT_WARN_ALLOW",
    ]


# --------------------------------------------------------------------------- #
# 5. Real Retained Logs & Receipt Hygiene Integration Check
# --------------------------------------------------------------------------- #
def test_real_logs_and_receipt_hygiene():
    if not mod.DEFAULT_JOURNAL_DIR.is_dir():
        pytest.skip("epyc-orchestrator orchestration directory not present")

    assert RECEIPT_PATH.is_file(), f"Missing durable receipt at {RECEIPT_PATH}"
    raw_text = RECEIPT_PATH.read_text(encoding="utf-8")
    assert "/tmp/" not in raw_text
    long_digits = re.findall(r"(?<![0-9])[0-9]{12,19}(?![0-9])", raw_text)
    assert long_digits == [], f"Found forbidden 12-19 digit tokens: {long_digits}"

    receipt = json.loads(raw_text)
    assert receipt["receipt_id"] == "EV-14A-14B-RESOLUTION-BAND"
    assert receipt["gpu_or_cpu_inference_executed"] is False
    assert receipt["scope_boundaries_respected"]["epyc_orchestrator_untouched"] is True

    sb50 = receipt["ev14a_strata"]["unchanged_seed_batch_n50"]
    assert sb50["n_trials"] == 37
    assert sb50["n_suites"] == 20
    assert sb50["n_sufficient_repeat_suites"] == 20
    assert sb50["n_sparse_suites"] == 0

    all_sb = receipt["ev14a_strata"]["all_clean_seed_batch"]
    assert all_sb["n_suites"] == 39
    assert all_sb["n_sufficient_repeat_suites"] == 21
    assert all_sb["n_sparse_suites"] == 18

    cal_single = receipt["ev14a_strata"]["calibration_2026_08_28_single_repeat"]
    assert cal_single["n_trials"] == 1
    assert cal_single["n_sufficient_repeat_suites"] == 0
    assert cal_single["n_sparse_suites"] == 38

    assert (
        receipt["ev14b_decision_package"]["recommended_option"]
        == "HOLD_FOR_PAIRED_REPLICATE"
    )
