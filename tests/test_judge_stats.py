"""Unit tests for dual-regime LLM-as-a-judge statistics (EV-JUDGE-STATS-DUAL-1)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval import judge_stats as js  # noqa: E402

EV13B_DIR = _REPO_ROOT / "data" / "ev13b-review-f1-20260916"


# ---------------------------------------------------------------------------
# 1. Live EV-13b bank exact reproduction & fail-closed MCAR rejection
# ---------------------------------------------------------------------------


def test_ev13b_live_bank_reproduces_006pp_rg_collapse_and_optimal_splits():
    assert EV13B_DIR.is_dir(), f"Expected live EV-13b data dir at {EV13B_DIR}"
    report = js.analyze_ev13b_directory(EV13B_DIR, alpha=0.05)

    assert report["calibration_design_enforced"] == "stratified_or_shifted"
    swap = report["swap_comparison"]

    # Raw swap delta fails 2.0 pp gate (+2.9430 pp)
    assert swap["raw_mean_f1_gemma"] == pytest.approx(0.337880817, abs=1e-6)
    assert swap["raw_mean_f1_qwen"] == pytest.approx(0.367310690, abs=1e-6)
    assert swap["raw_mean_f1_delta_pp"] == pytest.approx(2.942987, abs=1e-4)

    # Rogan-Gladen harmonic F1 collapses gap to 0.06 pp (0.3416 vs 0.3410)
    assert swap["rg_harmonic_f1_gemma"] == pytest.approx(0.341594, abs=1e-5)
    assert swap["rg_harmonic_f1_qwen"] == pytest.approx(0.341042, abs=1e-5)
    assert swap["rg_harmonic_f1_abs_delta_pp"] == pytest.approx(0.055269, abs=1e-4)
    assert round(swap["rg_harmonic_f1_abs_delta_pp"], 2) == 0.06

    # Exact judge-level Lang-Reiczigel 95% CIs and Prop. 5.2 optimal (m0, m1)
    gemma = report["judges"]["gemma-4-26B-A4B-it-ORIG__Q4_K_M"]
    qwen = report["judges"]["Qwen3.6-35B-A3B-MTP__Q8_0"]

    gp = gemma["calibrated_rogan_gladen"]["precision"]
    assert gp["raw_prevalence"] == pytest.approx(107 / 342, abs=1e-9)
    assert gp["theta_hat"] == pytest.approx(0.3161, abs=1e-4)
    assert gp["ci_lower"] == pytest.approx(0.2481, abs=1e-4)
    assert gp["ci_upper"] == pytest.approx(0.3647, abs=1e-4)
    assert gp["ci_width_pp"] == pytest.approx(11.66, abs=0.02)

    qp = qwen["calibrated_rogan_gladen"]["precision"]
    assert qp["raw_prevalence"] == pytest.approx(116 / 340, abs=1e-9)
    assert qp["theta_hat"] == pytest.approx(0.3137, abs=1e-4)
    assert qp["ci_lower"] == pytest.approx(0.2288, abs=1e-4)
    assert qp["ci_upper"] == pytest.approx(0.3725, abs=1e-4)
    assert qp["ci_width_pp"] == pytest.approx(14.37, abs=0.02)

    gr = gemma["calibrated_rogan_gladen"]["recall"]
    assert gr["theta_hat"] == pytest.approx(0.3715, abs=1e-4)
    assert gr["ci_lower"] == pytest.approx(0.3000, abs=1e-4)
    assert gr["ci_upper"] == pytest.approx(0.4267, abs=1e-4)
    assert gr["ci_width_pp"] == pytest.approx(12.66, abs=0.02)

    qr = qwen["calibrated_rogan_gladen"]["recall"]
    assert qr["theta_hat"] == pytest.approx(0.3736, abs=1e-4)
    assert qr["ci_lower"] == pytest.approx(0.2881, abs=1e-4)
    assert qr["ci_upper"] == pytest.approx(0.4366, abs=1e-4)
    assert qr["ci_width_pp"] == pytest.approx(14.84, abs=0.02)

    # Prop. 5.2 optimal splits at m=147 (actual was inverted 50/97!)
    g_opt = gemma["optimal_m0_m1_at_current_budget"]["precision"]
    q_opt = qwen["optimal_m0_m1_at_current_budget"]["precision"]
    assert (g_opt["m0_opt"], g_opt["m1_opt"]) == (100, 47)
    assert (q_opt["m0_opt"], q_opt["m1_opt"]) == (121, 26)
    assert g_opt["width_reduction_vs_actual_pp"] == pytest.approx(0.6374, abs=0.01)
    assert q_opt["width_reduction_vs_actual_pp"] == pytest.approx(1.1809, abs=0.01)

    # Split table monotonically narrows CI width with increasing budget
    widths = [row["projected_lr_ci_width_pp"] for row in qwen["optimal_m0_m1_split_table"]["precision"]]
    assert all(widths[i] > widths[i + 1] for i in range(len(widths) - 1))

    # Hypothetical MCAR planning projection matches Sweep 4 Table B
    assert gemma["hypothetical_mcar_planning_projection"]["precision"]["hypothetical_mcar_eif_ci_width_pp"] == pytest.approx(8.38, abs=0.03)
    assert qwen["hypothetical_mcar_planning_projection"]["precision"]["hypothetical_mcar_eif_ci_width_pp"] == pytest.approx(9.29, abs=0.03)

    # MCAR fail-closed guard rejected BOTH judges with and without metadata
    for judge_data in (gemma, qwen):
        guard = judge_data["mcar_fail_closed_guard"]
        assert guard["rejected_with_metadata"] is True
        assert guard["rejected_by_data_shift_without_metadata"] is True
        assert guard["surrogate_shift_check"]["p_value"] < 1e-10


def test_ev13b_cli_writes_valid_json(tmp_path):
    out_path = tmp_path / "ev13b_out.json"
    rc = js.main(["ev13b", "--ev13b-dir", str(EV13B_DIR), "--out", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "epyc.eval.judge_stats.ev13b_calibrated.v1"
    assert round(payload["swap_comparison"]["rg_harmonic_f1_abs_delta_pp"], 2) == 0.06


# ---------------------------------------------------------------------------
# 2. Strict fail-closed calibration_design gating
# ---------------------------------------------------------------------------


def test_stratified_or_shifted_forbids_mcar_estimators():
    rng = np.random.default_rng(7)
    y_cal = rng.binomial(1, 0.5, size=60).astype(float)
    y_hat_cal = y_cal.copy()
    y_hat_test = rng.binomial(1, 0.5, size=100).astype(float)

    with pytest.raises(js.CalibrationDesignError, match="mcar_in_distribution"):
        js.eif_binary(y_cal, y_hat_cal, y_hat_test, calibration_design="stratified_or_shifted")

    with pytest.raises(js.CalibrationDesignError, match="mcar_in_distribution"):
        js.ppi_plus_plus(y_cal, y_hat_cal, y_hat_test, calibration_design="stratified_or_shifted")

    with pytest.raises(js.CalibrationDesignError, match="mcar_in_distribution"):
        js.eif_ordinal_gam(y_cal, y_hat_cal, y_hat_test, calibration_design="stratified_or_shifted")

    for forbidden in ("eif", "ppi++", "ppi", "eif_gam", "eif_category"):
        with pytest.raises(js.CalibrationDesignError):
            js.estimate_judge_prevalence(
                y_cal, y_hat_cal, y_hat_test,
                calibration_design="stratified_or_shifted",
                estimator=forbidden,
            )


def test_mcar_rejects_stratified_and_shifted_banks_fail_closed():
    # Even if data arrays look identical, metadata flags MUST refuse fail-closed
    rng = np.random.default_rng(11)
    y_cal = rng.binomial(1, 0.4, size=80).astype(float)
    y_hat_cal = y_cal.copy()
    y_hat_test = rng.binomial(1, 0.4, size=200).astype(float)

    bad_metadata_cases = [
        {"stratified": True},
        {"reused_bank": True},
        {"shifted": True},
        {"mcar": False},
        {"sampling_scheme": "class_stratified"},
        {"schema": "epyc.orchestrator.coherence_judge_set.v1"},
        {"n_positive": 97, "n_negative": 50, "positive_rate": 0.99, "negative_rate": 1.0},
    ]
    for meta in bad_metadata_cases:
        with pytest.raises(js.CalibrationDesignError):
            js.eif_binary(
                y_cal, y_hat_cal, y_hat_test,
                calibration_design="mcar_in_distribution",
                calibration_metadata=meta,
            )
        with pytest.raises(js.CalibrationDesignError):
            js.ppi_plus_plus(
                y_cal, y_hat_cal, y_hat_test,
                calibration_design="mcar_in_distribution",
                calibration_metadata=meta,
            )

    # Without any metadata, class-stratified EV-13b-like arrays (66% cal vs 31% test)
    # MUST still be rejected fail-closed by the surrogate distribution-shift guard!
    y_strat = np.concatenate([np.ones(97), np.zeros(50)])
    y_hat_strat = np.concatenate([np.ones(97), np.zeros(48), np.ones(2)])
    y_hat_test_low = np.concatenate([np.ones(116), np.zeros(224)])

    with pytest.raises(js.CalibrationDesignError, match="shift"):
        js.eif_binary(
            y_strat, y_hat_strat, y_hat_test_low,
            calibration_design="mcar_in_distribution",
        )
    with pytest.raises(js.CalibrationDesignError, match="shift"):
        js.ppi_plus_plus(
            y_strat, y_hat_strat, y_hat_test_low,
            calibration_design="mcar_in_distribution",
        )

    # Shifted ordinal bank must also fail closed in eif_ordinal_gam
    ord_cal_hat = rng.choice([3.0, 4.0, 5.0], size=120)
    ord_cal_y = ord_cal_hat * 2.0 + rng.normal(0.0, 0.5, size=120)
    ord_test_hat = rng.choice([1.0, 2.0, 3.0], size=250)
    with pytest.raises(js.CalibrationDesignError, match="shift"):
        js.eif_ordinal_gam(
            ord_cal_y, ord_cal_hat, ord_test_hat,
            calibration_design="mcar_in_distribution",
        )


def test_invalid_design_token_and_mismatched_rg_fail_closed():
    with pytest.raises(js.CalibrationDesignError):
        js.rogan_gladen_lang_reiczigel(
            0.3, 100, 0.95, 50, 0.95, 50,
            calibration_design="mcar_in_distribution",  # type: ignore[arg-type]
        )
    with pytest.raises(js.CalibrationDesignError):
        js.rogan_gladen_lang_reiczigel(
            0.3, 100, 0.95, 50, 0.95, 50,
            calibration_design="unknown_mode",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 3. Lee et al. (stratified_or_shifted): shift invariance, coverage, allocator, Prop 6.1
# ---------------------------------------------------------------------------


def test_rogan_gladen_shift_invariance_and_lang_reiczigel_coverage():
    rng = np.random.default_rng(2026)
    theta_true = 0.25
    q0_true, q1_true = 0.80, 0.90
    m0, m1, n_test = 120, 80, 400  # Deliberately stratified (m1/m = 0.40 != 0.25)
    p_true = theta_true * q1_true + (1.0 - theta_true) * (1.0 - q0_true)

    n_reps = 400
    rg_ests = np.empty(n_reps)
    covered = 0
    for b in range(n_reps):
        k_tn = int(rng.binomial(m0, q0_true))
        k_tp = int(rng.binomial(m1, q1_true))
        k_test = int(rng.binomial(n_test, p_true))
        res = js.rogan_gladen_from_counts(
            k_test, n_test, k_tn, m0, k_tp, m1,
            calibration_design="stratified_or_shifted",
            alpha=0.05,
        )
        rg_ests[b] = res.theta_hat
        if res.ci_lower <= theta_true <= res.ci_upper:
            covered += 1

    # Unbiased under label-prevalence shift (raw p_true = 0.375 has +12.5 pp bias!)
    assert abs(float(np.mean(rg_ests)) - theta_true) < 0.015
    assert covered / n_reps >= 0.93


def test_lang_reiczigel_nonzero_width_at_perfect_boundary_and_degenerate_refusal():
    res = js.rogan_gladen_from_counts(
        100, 200, 15, 15, 15, 15,
        calibration_design="stratified_or_shifted",
    )
    # Naive Wald has zero calibration variance at q0=q1=1; Lang-Reiczigel does not
    assert res.ci_width_pp > 15.0
    assert res.ci_lower < res.theta_hat < res.ci_upper

    with pytest.raises(ValueError, match="no better than chance"):
        js.rogan_gladen_lang_reiczigel(0.5, 100, 0.4, 50, 0.5, 50)


def test_prop52_allocator_and_prop61_human_dominance_and_multicategory():
    alloc = js.allocate_asymmetric_calibration_budget(
        total_budget_m=200,
        p_hat=0.30,
        q0_hat=0.70,
        m0_pilot=20,
        q1_hat=0.90,
        m1_pilot=20,
        n_test=10000,
        m_pilot_floor=10,
    )
    assert alloc.m0_opt + alloc.m1_opt == 200
    assert alloc.m0_opt > alloc.m1_opt  # Low p_hat and higher FPR -> allocate heavily to m0
    assert alloc.projected_lr_ci_width_pp < alloc.symmetric_lr_ci_width_pp

    # Proposition 6.1 symmetric threshold: 0.5 + 1/(2*sqrt(2)) ~= 0.853553
    p61_low = js.check_human_only_variance_dominance(0.5, 0.80, 0.80)
    assert p61_low["dominates_human_only"] is False
    assert p61_low["symmetric_q_threshold"] == pytest.approx(0.85355339, abs=1e-6)
    assert p61_low["mean_q_clears_symmetric_threshold"] is False

    p61_hi = js.check_human_only_variance_dominance(0.5, 0.95, 0.95)
    assert p61_hi["dominates_human_only"] is True
    assert p61_hi["symmetric_favorable_theta_interval"] is not None

    # Multi-category confusion-matrix inversion on coherence_judge_client 4-class verdicts
    cmat = np.array(
        [
            [0.90, 0.08, 0.02, 0.02],
            [0.06, 0.85, 0.05, 0.03],
            [0.02, 0.04, 0.88, 0.05],
            [0.02, 0.03, 0.05, 0.90],
        ]
    )
    true_dist = np.array([0.60, 0.20, 0.12, 0.08])
    obs_dist = cmat @ true_dist
    inv = js.multicategory_confusion_inversion(
        cmat, obs_dist, labels=js.COHERENCE_VERDICTS
    )
    for idx, lbl in enumerate(js.COHERENCE_VERDICTS):
        assert inv["theta_hat"][lbl] == pytest.approx(true_dist[idx], abs=1e-6)

    # Coherence verdict schema extractor refuses uncalibrated verdicts fail-closed
    verdicts_ok = [
        {"verdict": "COHERENT_EQUIVALENT", "calibration_id": "cal-1", "confidence": 0.95},
        {"verdict": "DEGRADED", "calibration_id": "cal-1", "confidence": 0.80},
    ]
    extracted = js.extract_coherence_verdicts(verdicts_ok)
    assert extracted["y_hat_binary"].tolist() == [1.0, 0.0]
    assert extracted["y_hat_class_index"].tolist() == [0, 1]

    with pytest.raises(js.CalibrationDesignError, match="calibration_id=None"):
        js.extract_coherence_verdicts([{"verdict": "COHERENT_EQUIVALENT", "calibration_id": None}])


# ---------------------------------------------------------------------------
# 4. Chen et al. (mcar_in_distribution): EIF == PPI++ < PPI < RG & EIF-GAM
# ---------------------------------------------------------------------------


def _sample_mcar_binary(rng: np.random.Generator, theta: float, q0: float, q1: float, m: int, n: int):
    y_all = rng.binomial(1, theta, size=m + n).astype(np.float64)
    prob_hat = np.where(y_all == 1.0, q1, 1.0 - q0)
    y_hat_all = rng.binomial(1, prob_hat).astype(np.float64)
    return y_all[:m], y_hat_all[:m], y_hat_all[m:]


def test_mcar_binary_eif_matches_ppi_pp_and_dominates_ppi_rg_and_human():
    rng = np.random.default_rng(42)
    theta_true, q0, q1 = 0.35, 0.70, 0.75
    m, n = 150, 600
    y_cal, y_hat_cal, y_hat_test = _sample_mcar_binary(rng, theta_true, q0, q1, m, n)

    res_eif = js.eif_binary(
        y_cal, y_hat_cal, y_hat_test,
        calibration_design="mcar_in_distribution",
        alpha=0.10,
    )
    res_ppipp = js.ppi_plus_plus(
        y_cal, y_hat_cal, y_hat_test,
        calibration_design="mcar_in_distribution",
        alpha=0.10,
    )
    res_ppi = js.ppi_plus_plus(
        y_cal, y_hat_cal, y_hat_test,
        calibration_design="mcar_in_distribution",
        lam=1.0,
        alpha=0.10,
    )
    res_rg = js.rogan_gladen_from_arrays(
        y_cal, y_hat_cal, y_hat_test,
        calibration_design="stratified_or_shifted",
        alpha=0.10,
    )

    # Exact algebraic equivalence of binary EIF and optimally tuned PPI++
    assert res_eif.theta_hat == pytest.approx(res_ppipp.theta_hat, abs=1e-12)
    assert res_eif.se == pytest.approx(res_ppipp.se, rel=0.05)

    # Efficiency hierarchy: EIF/PPI++ < PPI < RG, AND EIF beats human-only even below q=0.8536!
    assert res_eif.ci_width_pp < res_ppi.ci_width_pp
    assert res_ppi.ci_width_pp < res_rg.ci_width_pp
    assert res_eif.variance_ratio_vs_human < 1.0


def test_mcar_binary_monte_carlo_coverage_and_ci_shrinkage():
    rng = np.random.default_rng(20261130)
    theta_true, q0, q1 = 0.35, 0.72, 0.78
    m, n = 120, 480
    n_reps = 250

    eif_cov = 0
    ppi_cov = 0
    eif_widths = []
    ppi_widths = []
    rg_widths = []
    eif_ests = []

    for _ in range(n_reps):
        y_cal, y_hat_cal, y_hat_test = _sample_mcar_binary(rng, theta_true, q0, q1, m, n)
        r_eif = js.eif_binary(
            y_cal, y_hat_cal, y_hat_test,
            calibration_design="mcar_in_distribution",
            alpha=0.10,
            mcar_shift_alpha=1e-5,
        )
        r_ppi = js.ppi_plus_plus(
            y_cal, y_hat_cal, y_hat_test,
            calibration_design="mcar_in_distribution",
            lam=1.0,
            alpha=0.10,
            mcar_shift_alpha=1e-5,
        )
        r_rg = js.rogan_gladen_from_arrays(
            y_cal, y_hat_cal, y_hat_test,
            calibration_design="stratified_or_shifted",
            alpha=0.10,
        )
        eif_ests.append(r_eif.theta_hat)
        eif_widths.append(r_eif.ci_width_pp)
        ppi_widths.append(r_ppi.ci_width_pp)
        rg_widths.append(r_rg.ci_width_pp)
        if r_eif.ci_lower <= theta_true <= r_eif.ci_upper:
            eif_cov += 1
        if r_ppi.ci_lower <= theta_true <= r_ppi.ci_upper:
            ppi_cov += 1

    assert abs(float(np.mean(eif_ests)) - theta_true) < 0.012
    assert 0.85 <= eif_cov / n_reps <= 0.96
    assert 0.85 <= ppi_cov / n_reps <= 0.96
    assert float(np.mean(eif_widths)) < float(np.mean(ppi_widths))
    assert float(np.mean(rg_widths)) > 1.8 * float(np.mean(eif_widths))


def test_ordinal_eif_gam_beats_linear_ppi_pp_under_nonlinear_rubric():
    """Reproduces Chen et al. §5.4 nonlinear ordinal-to-continuous setting."""
    rng = np.random.default_rng(1234)
    # 5-level ordinal judge ratings (1..5) with strongly nonlinear true quality E[Y|Z]
    true_means = np.array([1.0, 1.2, 1.5, 2.0, 11.0])
    theta_true = float(np.mean(true_means))
    m, n = 250, 1750

    gam_errs = []
    lin_errs = []
    gam_widths = []
    lin_widths = []
    gam_cov = 0
    n_reps = 60

    for rep in range(n_reps):
        z_all = rng.integers(0, 5, size=m + n)
        y_hat_all = (z_all + 1).astype(np.float64)
        y_all = true_means[z_all] + rng.normal(0.0, 0.8, size=m + n)

        y_cal, y_hat_cal, y_hat_test = y_all[:m], y_hat_all[:m], y_hat_all[m:]
        r_gam = js.eif_ordinal_gam(
            y_cal, y_hat_cal, y_hat_test,
            calibration_design="mcar_in_distribution",
            mode="gam",
            alpha=0.10,
            n_folds=5,
            mcar_shift_alpha=1e-5,
            seed=rep,
        )
        r_lin = js.ppi_plus_plus(
            y_cal, y_hat_cal, y_hat_test,
            calibration_design="mcar_in_distribution",
            alpha=0.10,
            bounded_unit_interval=False,
            mcar_shift_alpha=1e-5,
        )
        gam_errs.append(r_gam.theta_hat - theta_true)
        lin_errs.append(r_lin.theta_hat - theta_true)
        gam_widths.append(r_gam.ci_width)
        lin_widths.append(r_lin.ci_upper - r_lin.ci_lower)
        if r_gam.ci_lower <= theta_true <= r_gam.ci_upper:
            gam_cov += 1

    gam_rmse = math.sqrt(float(np.mean(np.square(gam_errs))))
    lin_rmse = math.sqrt(float(np.mean(np.square(lin_errs))))

    assert abs(float(np.mean(gam_errs))) < 0.08
    assert gam_cov / n_reps >= 0.83
    # Nonparametric EIF-GAM strictly beats linear PPI++ on nonlinear E[Y | Y_hat]
    assert gam_rmse < 0.8 * lin_rmse
    assert float(np.mean(gam_widths)) < 0.8 * float(np.mean(lin_widths))
