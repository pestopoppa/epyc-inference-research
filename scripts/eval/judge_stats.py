#!/usr/bin/env python3
"""Dual-regime LLM-as-a-judge statistical calibration and uncertainty engine.

Clean-room implementation of two strictly separated statistical regimes, gated
explicitly on ``calibration_design`` so incompatible estimators fail closed:

1. ``stratified_or_shifted`` — Lee et al., *How to Correctly Report
   LLM-as-a-Judge Evaluations* (arXiv:2511.21140v4, CC BY-SA 4.0; intake-3221):
   - Rogan-Gladen plug-in prevalence debiasing (Eq. 7), unbiased under arbitrary
     label-prevalence shift Pr_test(Y) != Pr_cal(Y) when conditional judge error
     rates (q0, q1) are invariant.
   - Lang-Reiczigel add-two adjusted Wald exact-coverage CI (Eq. 8-12).
   - Proposition 5.2 & Algorithm 1 optimal asymmetric ``(m0, m1)`` calibration
     budget allocation.
   - Proposition 6.1 human-only variance dominance diagnostic (q > 0.8536).
   - Appendix B ``k x k`` confusion-matrix inversion for multi-category rubrics
     (e.g., ``coherence_judge_client.py`` 4-class verdicts).
   - NEVER permits MCAR EIF / PPI++ (which incur +11 pp bias on stratified
     controls like EV-13b).

2. ``mcar_in_distribution`` — Chen et al., *Efficient Inference for Noisy
   LLM-as-a-Judge Evaluation* (arXiv:2601.05420v1, CC BY 4.0; intake-3226):
   - Semiparametric Efficient Influence Function (EIF) binary estimator
     (Prop. 5-6, Eq. 14-17) with logit-transformed delta-method CI (§5.2).
   - Power-tuned PPI++ (Prop. 3, Eq. 10-12) and plain PPI (lambda=1).
   - Nonparametric ordinal/continuous EIF-GAM (penalized B-spline smoother with
     GCV roughness selection and K-fold cross-fitting), category-wise EIF, and
     linear EIF (§4 Eq. 19, §5.4).
   - EXPLICITLY REJECTS class-stratified, synthetic-control, cross-model-reused,
     or distribution-shifted calibration banks fail-closed at both metadata and
     two-sample surrogate distribution-shift levels.

No live inference is performed; all routines operate purely on saved calibration
and evaluation counts/arrays/JSON digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import ks_2samp, norm, ttest_ind

CALIBRATION_DESIGNS: tuple[str, ...] = ("stratified_or_shifted", "mcar_in_distribution")
CalibrationDesign = Literal["stratified_or_shifted", "mcar_in_distribution"]

# Compatible with epyc-orchestrator/scripts/coherence_judge_client.py schema.
COHERENCE_PASS_VERDICT = "COHERENT_EQUIVALENT"
COHERENCE_VERDICTS: tuple[str, ...] = (
    "COHERENT_EQUIVALENT",
    "DEGRADED",
    "INCOHERENT",
    "OFF_TASK",
)

_STRATIFIED_SAMPLING_MARKERS = frozenset(
    {
        "stratified",
        "class_stratified",
        "synthetic_controls",
        "synthetic",
        "reused",
        "reused_bank",
        "shifted",
        "label_shifted",
        "fixed_class_counts",
        "stratified_or_shifted",
    }
)

_PROP61_SYMMETRIC_THRESHOLD = 0.5 + 1.0 / (2.0 * math.sqrt(2.0))


class CalibrationDesignError(ValueError):
    """Raised fail-closed when estimator and calibration design are incompatible."""


@dataclass(frozen=True)
class McarShiftCheck:
    """Two-sample surrogate-distribution shift check between cal and test sets."""

    passed: bool
    test_name: str
    statistic: float
    p_value: float
    cal_mean: float
    test_mean: float
    delta_cal_minus_test: float
    alpha: float
    m_cal: int
    n_test: int
    detail: str


@dataclass(frozen=True)
class RoganGladenResult:
    """Result of Rogan-Gladen debiasing + Lang-Reiczigel CI (Lee et al.)."""

    calibration_design: str
    estimator: str
    raw_prevalence: float
    n_test: int
    q0_specificity: float
    m0_negatives: int
    q1_sensitivity: float
    m1_positives: int
    youden_j: float
    theta_unclipped: float
    theta_hat: float
    clipped: bool
    raw_bias_pp: float
    asymptotic_se: float
    tilde_p: float
    tilde_q0: float
    tilde_q1: float
    tilde_theta: float
    d_tilde_theta: float
    lang_reiczigel_se: float
    ci_lower: float
    ci_upper: float
    ci_width_pp: float
    alpha: float
    confidence_level: float
    ci_method: str
    variance_dominates_human_only: bool
    prop61_details: dict[str, Any]


@dataclass(frozen=True)
class AllocationResult:
    """Optimal asymmetric (m0, m1) calibration budget allocation (Prop. 5.2 / Alg. 1)."""

    calibration_design: str
    total_budget_m: int
    p_hat: float
    q0_tilde: float
    q1_tilde: float
    kappa: float
    m0_opt: int
    m1_opt: int
    m_pilot_floor: int
    n_test_ref: int | None
    projected_lr_ci_width_pp: float
    symmetric_m0: int
    symmetric_m1: int
    symmetric_lr_ci_width_pp: float
    width_reduction_vs_symmetric_pp: float
    width_reduction_vs_symmetric_pct: float
    actual_m0: int | None = None
    actual_m1: int | None = None
    actual_lr_ci_width_pp: float | None = None
    width_reduction_vs_actual_pp: float | None = None


@dataclass(frozen=True)
class McarBinaryResult:
    """Result of MCAR binary EIF / PPI++ / PPI estimation (Chen et al.)."""

    calibration_design: str
    estimator: str
    theta_unclipped: float
    theta_hat: float
    se: float
    ci_lower: float
    ci_upper: float
    ci_width_pp: float
    ci_method: str
    alpha: float
    confidence_level: float
    n_test: int
    m_cal: int
    n_total: int
    p_test: float
    p_cal: float
    y_cal_mean: float
    mu_hat_0: float | None
    mu_hat_1: float | None
    lambda_star: float | None
    asymptotic_v_eif_se: float | None
    human_only_se: float
    variance_ratio_vs_human: float
    mcar_shift_check: dict[str, Any]


@dataclass(frozen=True)
class OrdinalEifResult:
    """Result of MCAR nonparametric EIF-GAM / EIF-category / EIF-linear (Chen et al. §4)."""

    calibration_design: str
    estimator: str
    theta_hat: float
    se: float
    ci_lower: float
    ci_upper: float
    ci_width: float
    ci_method: str
    alpha: float
    confidence_level: float
    n_test: int
    m_cal: int
    n_total: int
    y_cal_mean: float
    naive_test_mean: float
    cross_fitted: bool
    n_folds: int
    gcv_smoothing_lambda: float | None
    residual_mse_cal: float
    human_only_se: float
    variance_ratio_vs_human: float
    mcar_shift_check: dict[str, Any]


# ---------------------------------------------------------------------------
# Internal math & fail-closed validation helpers
# ---------------------------------------------------------------------------


def _validate_alpha(alpha: float) -> float:
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    return float(alpha)


def _z_critical(alpha: float) -> float:
    return float(norm.ppf(1.0 - alpha / 2.0))


def _clip_unit(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _expit(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _binary_ci(
    theta_hat: float,
    se: float,
    alpha: float,
    ci_method: str = "logit",
) -> tuple[float, float, str]:
    """Compute binary CI (Chen et al. §5.2 logit-delta or clipped Wald)."""
    z = _z_critical(alpha)
    if se <= 0.0:
        c = _clip_unit(theta_hat)
        return c, c, ci_method
    if ci_method == "logit" and 1e-12 < theta_hat < 1.0 - 1e-12:
        logit_est = _logit(theta_hat)
        logit_se = se / (theta_hat * (1.0 - theta_hat))
        lo = _expit(logit_est - z * logit_se)
        hi = _expit(logit_est + z * logit_se)
        return float(lo), float(hi), "logit_delta"
    if ci_method not in ("logit", "wald"):
        raise ValueError(f"unknown ci_method {ci_method!r}; expected 'logit' or 'wald'")
    lo = _clip_unit(theta_hat - z * se)
    hi = _clip_unit(theta_hat + z * se)
    return float(lo), float(hi), "wald_clipped"


def _to_1d_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _assert_binary_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{name} must contain binary 0/1 values only")
    return arr


def _validate_design_token(calibration_design: Any) -> CalibrationDesign:
    if not isinstance(calibration_design, str) or calibration_design not in CALIBRATION_DESIGNS:
        raise CalibrationDesignError(
            f"explicit calibration_design required in {CALIBRATION_DESIGNS}, "
            f"got {calibration_design!r}"
        )
    return calibration_design  # type: ignore[return-value]


def _inspect_metadata_for_non_mcar(calibration_metadata: Mapping[str, Any] | None) -> str | None:
    """Return a refusal reason if metadata marks a stratified/shifted/synthetic bank."""
    if calibration_metadata is None:
        return None
    if not isinstance(calibration_metadata, Mapping):
        raise CalibrationDesignError(
            f"calibration_metadata must be a mapping when provided, got {type(calibration_metadata).__name__}"
        )

    for bool_key in ("stratified", "is_stratified", "shifted", "label_shifted", "reused_bank", "synthetic_controls"):
        if calibration_metadata.get(bool_key) is True:
            return f"calibration metadata flag {bool_key}=True"

    if calibration_metadata.get("mcar") is False or calibration_metadata.get("is_mcar") is False:
        return "calibration metadata explicitly sets mcar=False"

    for str_key in ("calibration_design", "sampling_design", "sampling_scheme", "design", "bank_type"):
        val = calibration_metadata.get(str_key)
        if isinstance(val, str) and val.strip().lower() in _STRATIFIED_SAMPLING_MARKERS:
            return f"calibration metadata {str_key}={val!r} indicates non-MCAR design"

    # Coherence-judge light calibration sets are synthetic fixed-count stratified banks.
    schema = str(calibration_metadata.get("schema") or "")
    if schema.startswith("epyc.orchestrator.coherence_judge_set"):
        return f"coherence judge synthetic calibration set ({schema}) is class-stratified"

    # EV-13b digest signature: fixed n_positive/n_negative synthetic control arms.
    if "n_positive" in calibration_metadata and "n_negative" in calibration_metadata:
        rows = calibration_metadata.get("rows")
        if isinstance(rows, Sequence) and rows:
            kinds = {
                str(r.get("kind")).lower()
                for r in rows
                if isinstance(r, Mapping) and "kind" in r
            }
            if kinds and kinds.issubset({"positive", "negative"}):
                return (
                    "calibration digest contains class-stratified synthetic positive/negative "
                    f"control arms (n_positive={calibration_metadata['n_positive']}, "
                    f"n_negative={calibration_metadata['n_negative']})"
                )
        if calibration_metadata.get("positive_rate") is not None and calibration_metadata.get("negative_rate") is not None:
            return (
                "calibration digest records separate stratified positive/negative control arms "
                f"(n_positive={calibration_metadata['n_positive']}, "
                f"n_negative={calibration_metadata['n_negative']})"
            )

    return None


def check_mcar_surrogate_shift(
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    alpha: float = 1e-3,
    is_binary: bool | None = None,
) -> McarShiftCheck:
    """Test H0: Pr_cal(Y_hat) == Pr_test(Y_hat) required under MCAR.

    Under MCAR, the surrogate predictions ``Y_hat`` in the calibration slice and
    the unlabeled test slice come from the same marginal distribution. A strong
    rejection detects class-stratified or label-shifted calibration banks even
    when no metadata is attached.
    """
    if not (0.0 <= float(alpha) < 1.0):
        raise ValueError(f"mcar_shift_alpha must lie in [0, 1), got {alpha!r}")
    cal = _to_1d_float_array(y_hat_cal, "y_hat_cal")
    tst = _to_1d_float_array(y_hat_test, "y_hat_test")
    m = int(cal.size)
    n = int(tst.size)
    cal_mean = float(np.mean(cal))
    test_mean = float(np.mean(tst))
    delta = cal_mean - test_mean

    if is_binary is None:
        is_binary = bool(
            np.all((cal == 0.0) | (cal == 1.0)) and np.all((tst == 0.0) | (tst == 1.0))
        )

    if is_binary:
        p_pool = (float(np.sum(cal)) + float(np.sum(tst))) / (m + n)
        if p_pool <= 0.0 or p_pool >= 1.0:
            stat, p_val = 0.0, 1.0
        else:
            se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / m + 1.0 / n))
            stat = delta / se if se > 0.0 else 0.0
            p_val = float(2.0 * norm.sf(abs(stat)))
        test_name = "two_proportion_z_test"
    else:
        ks_res = ks_2samp(cal, tst, method="auto")
        p_ks = float(ks_res.pvalue)
        stat_ks = float(ks_res.statistic)
        if float(np.std(cal)) > 0.0 or float(np.std(tst)) > 0.0:
            t_res = ttest_ind(cal, tst, equal_var=False)
            p_welch = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
        else:
            p_welch = 1.0 if cal_mean == test_mean else 0.0
        p_val = min(p_ks, p_welch)
        stat = stat_ks
        test_name = "ks_and_welch_min_p"

    passed = True if alpha == 0.0 else (p_val >= alpha)
    detail = (
        f"{test_name}: cal_mean={cal_mean:.4f} (m={m}) vs test_mean={test_mean:.4f} "
        f"(n={n}), delta={delta:+.4f}, stat={stat:.4f}, p={p_val:.3e}, alpha={alpha:.3e}"
    )
    return McarShiftCheck(
        passed=passed,
        test_name=test_name,
        statistic=stat,
        p_value=p_val,
        cal_mean=cal_mean,
        test_mean=test_mean,
        delta_cal_minus_test=delta,
        alpha=float(alpha),
        m_cal=m,
        n_test=n,
        detail=detail,
    )


def _guard_mcar_design(
    calibration_design: Any,
    *,
    calibration_metadata: Mapping[str, Any] | None,
    y_hat_cal: np.ndarray,
    y_hat_test: np.ndarray,
    is_binary: bool,
    mcar_shift_alpha: float,
    estimator_name: str,
) -> McarShiftCheck:
    """Fail-closed 3-layer gate for all MCAR estimators (EIF / PPI++ / EIF-GAM)."""
    design = _validate_design_token(calibration_design)
    if design != "mcar_in_distribution":
        raise CalibrationDesignError(
            f"{estimator_name} requires calibration_design='mcar_in_distribution', "
            f"got {design!r}. NEVER apply MCAR EIF/PPI++ to stratified or shifted "
            f"calibration banks — use Rogan-Gladen + Lang-Reiczigel under "
            f"calibration_design='stratified_or_shifted' instead."
        )

    meta_reason = _inspect_metadata_for_non_mcar(calibration_metadata)
    if meta_reason is not None:
        raise CalibrationDesignError(
            f"{estimator_name} rejected non-MCAR calibration bank fail-closed: "
            f"{meta_reason}. Use calibration_design='stratified_or_shifted' "
            f"(Rogan-Gladen + Lang-Reiczigel) instead."
        )

    shift = check_mcar_surrogate_shift(
        y_hat_cal, y_hat_test, alpha=mcar_shift_alpha, is_binary=is_binary
    )
    if not shift.passed:
        raise CalibrationDesignError(
            f"{estimator_name} rejected calibration/test surrogate shift fail-closed "
            f"({shift.detail}). Calibration bank appears class-stratified or shifted "
            f"relative to test distribution — use calibration_design='stratified_or_shifted' "
            f"(Rogan-Gladen + Lang-Reiczigel) instead."
        )
    return shift


# ---------------------------------------------------------------------------
# Regime 1: stratified_or_shifted (Lee et al., arXiv:2511.21140v4)
# ---------------------------------------------------------------------------


def check_human_only_variance_dominance(
    theta: float,
    q0: float,
    q1: float,
    *,
    frac_m0: float = 0.5,
) -> dict[str, Any]:
    """Evaluate Lee et al. Proposition 6.1 (Eq. 16-17) human-only variance dominance.

    Compares asymptotic calibrated-judge calibration variance (n -> inf, budget m
    split as m0 = frac_m0 * m, m1 = (1 - frac_m0) * m) against direct human
    evaluation on m items (variance theta*(1 - theta)/m).
    """
    if not (0.0 <= theta <= 1.0):
        raise ValueError(f"theta must lie in [0, 1], got {theta!r}")
    if not (0.0 <= q0 <= 1.0 and 0.0 <= q1 <= 1.0):
        raise ValueError(f"q0, q1 must lie in [0, 1], got ({q0!r}, {q1!r})")
    if not (0.0 < frac_m0 < 1.0):
        raise ValueError(f"frac_m0 must lie strictly in (0, 1), got {frac_m0!r}")
    youden = q0 + q1 - 1.0
    if youden <= 0.0:
        raise ValueError(f"degenerate judge: q0 + q1 - 1 = {youden:.6f} <= 0")

    frac_m1 = 1.0 - frac_m0
    rg_cal_var_factor = (
        ((1.0 - theta) ** 2) * q0 * (1.0 - q0) / frac_m0
        + (theta**2) * q1 * (1.0 - q1) / frac_m1
    ) / (youden**2)
    human_var_factor = theta * (1.0 - theta)

    dominates = bool(rg_cal_var_factor < human_var_factor)
    q_sym = 0.5 * (q0 + q1)
    symmetric_interval: tuple[float, float] | None = None
    if q_sym > _PROP61_SYMMETRIC_THRESHOLD:
        rad = math.sqrt(max(0.0, 0.5 - 1.0 / (4.0 * (2.0 * q_sym - 1.0) ** 2)))
        symmetric_interval = (max(0.0, 0.5 - rad), min(1.0, 0.5 + rad))

    return {
        "dominates_human_only": dominates,
        "rg_cal_variance_factor": float(rg_cal_var_factor),
        "human_only_variance_factor": float(human_var_factor),
        "variance_ratio_rg_over_human": (
            float(rg_cal_var_factor / human_var_factor)
            if human_var_factor > 0.0
            else (0.0 if rg_cal_var_factor == 0.0 else float("inf"))
        ),
        "frac_m0": float(frac_m0),
        "symmetric_q_threshold": _PROP61_SYMMETRIC_THRESHOLD,
        "mean_q_clears_symmetric_threshold": bool(q_sym > _PROP61_SYMMETRIC_THRESHOLD),
        "symmetric_favorable_theta_interval": (
            [symmetric_interval[0], symmetric_interval[1]]
            if symmetric_interval is not None
            else None
        ),
    }


def rogan_gladen_lang_reiczigel(
    p_hat: float,
    n_test: int,
    q0: float,
    m0: int,
    q1: float,
    m1: int,
    *,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
    alpha: float = 0.05,
) -> RoganGladenResult:
    """Rogan-Gladen debiased prevalence + Lang-Reiczigel exact-coverage CI.

    Implements Lee et al. (arXiv:2511.21140v4) Eq. 7-12 & Eq. 15 verbatim.
    """
    design = _validate_design_token(calibration_design)
    if design != "stratified_or_shifted":
        raise CalibrationDesignError(
            "rogan_gladen_lang_reiczigel requires calibration_design='stratified_or_shifted', "
            f"got {design!r}. For MCAR in-distribution calibration banks, use "
            "eif_binary / ppi_plus_plus / eif_ordinal_gam instead."
        )
    alpha = _validate_alpha(alpha)
    if n_test <= 0 or m0 <= 0 or m1 <= 0:
        raise ValueError(f"sample sizes must be positive: n_test={n_test}, m0={m0}, m1={m1}")
    if not (0.0 <= p_hat <= 1.0 and 0.0 <= q0 <= 1.0 and 0.0 <= q1 <= 1.0):
        raise ValueError(f"rates must lie in [0, 1]: p_hat={p_hat}, q0={q0}, q1={q1}")

    youden = q0 + q1 - 1.0
    if youden <= 0.0:
        raise ValueError(
            f"judge is no better than chance (q0 + q1 - 1 = {youden:.6f} <= 0); "
            "Rogan-Gladen inversion is undefined"
        )

    theta_unclipped = (p_hat + q0 - 1.0) / youden
    theta_hat = _clip_unit(theta_unclipped)
    clipped = theta_hat != theta_unclipped

    # Asymptotic delta-method variance (Eq. 15)
    asymp_var = (
        p_hat * (1.0 - p_hat) / n_test
        + ((1.0 - theta_hat) ** 2) * q0 * (1.0 - q0) / m0
        + (theta_hat**2) * q1 * (1.0 - q1) / m1
    ) / (youden**2)
    asymptotic_se = math.sqrt(max(0.0, asymp_var))

    # Lang-Reiczigel add-two adjusted Wald CI (Eq. 8-12)
    z = _z_critical(alpha)
    z2 = z * z
    n_tilde = n_test + z2
    m0_tilde = m0 + 2.0
    m1_tilde = m1 + 2.0

    p_tilde = (n_test * p_hat + 0.5 * z2) / n_tilde
    q0_tilde = (m0 * q0 + 1.0) / m0_tilde
    q1_tilde = (m1 * q1 + 1.0) / m1_tilde
    denom_tilde = q0_tilde + q1_tilde - 1.0
    if denom_tilde <= 0.0:
        raise ValueError(
            f"add-two smoothed judge accuracy q0_tilde + q1_tilde - 1 = {denom_tilde:.6f} <= 0"
        )

    theta_tilde = (p_tilde + q0_tilde - 1.0) / denom_tilde
    d_theta_tilde = 2.0 * z2 * (
        -(1.0 - theta_tilde) * q0_tilde * (1.0 - q0_tilde) / m0_tilde
        + theta_tilde * q1_tilde * (1.0 - q1_tilde) / m1_tilde
    )
    lr_var_num = (
        p_tilde * (1.0 - p_tilde) / n_tilde
        + ((1.0 - theta_tilde) ** 2) * q0_tilde * (1.0 - q0_tilde) / m0_tilde
        + (theta_tilde**2) * q1_tilde * (1.0 - q1_tilde) / m1_tilde
    )
    lr_se = math.sqrt(max(0.0, lr_var_num)) / denom_tilde

    center = theta_tilde + d_theta_tilde
    ci_lower = _clip_unit(center - z * lr_se)
    ci_upper = _clip_unit(center + z * lr_se)

    prop61 = check_human_only_variance_dominance(
        theta_hat, q0, q1, frac_m0=m0 / (m0 + m1)
    )

    return RoganGladenResult(
        calibration_design=design,
        estimator="rogan_gladen_lang_reiczigel",
        raw_prevalence=float(p_hat),
        n_test=int(n_test),
        q0_specificity=float(q0),
        m0_negatives=int(m0),
        q1_sensitivity=float(q1),
        m1_positives=int(m1),
        youden_j=float(youden),
        theta_unclipped=float(theta_unclipped),
        theta_hat=float(theta_hat),
        clipped=bool(clipped),
        raw_bias_pp=float((p_hat - theta_hat) * 100.0),
        asymptotic_se=float(asymptotic_se),
        tilde_p=float(p_tilde),
        tilde_q0=float(q0_tilde),
        tilde_q1=float(q1_tilde),
        tilde_theta=float(theta_tilde),
        d_tilde_theta=float(d_theta_tilde),
        lang_reiczigel_se=float(lr_se),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        ci_width_pp=float((ci_upper - ci_lower) * 100.0),
        alpha=float(alpha),
        confidence_level=float(1.0 - alpha),
        ci_method="lang_reiczigel_add_two_wald",
        variance_dominates_human_only=bool(prop61["dominates_human_only"]),
        prop61_details=prop61,
    )


def rogan_gladen_from_counts(
    k_test_pos: int,
    n_test: int,
    k_cal_tn: int,
    m0: int,
    k_cal_tp: int,
    m1: int,
    *,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
    alpha: float = 0.05,
) -> RoganGladenResult:
    """Convenience wrapper taking integer success/total counts."""
    if not (0 <= k_test_pos <= n_test and 0 <= k_cal_tn <= m0 and 0 <= k_cal_tp <= m1):
        raise ValueError(
            f"counts out of bounds: test={k_test_pos}/{n_test}, "
            f"neg={k_cal_tn}/{m0}, pos={k_cal_tp}/{m1}"
        )
    return rogan_gladen_lang_reiczigel(
        p_hat=k_test_pos / n_test,
        n_test=n_test,
        q0=k_cal_tn / m0,
        m0=m0,
        q1=k_cal_tp / m1,
        m1=m1,
        calibration_design=calibration_design,
        alpha=alpha,
    )


def rogan_gladen_from_arrays(
    y_cal: Sequence[float] | np.ndarray,
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
    alpha: float = 0.05,
) -> RoganGladenResult:
    """Compute Rogan-Gladen + Lang-Reiczigel directly from binary label arrays."""
    yc = _assert_binary_array(_to_1d_float_array(y_cal, "y_cal"), "y_cal")
    yhc = _assert_binary_array(_to_1d_float_array(y_hat_cal, "y_hat_cal"), "y_hat_cal")
    yht = _assert_binary_array(_to_1d_float_array(y_hat_test, "y_hat_test"), "y_hat_test")
    if yc.size != yhc.size:
        raise ValueError(f"y_cal and y_hat_cal length mismatch: {yc.size} != {yhc.size}")
    neg_mask = yc == 0.0
    pos_mask = yc == 1.0
    m0 = int(np.sum(neg_mask))
    m1 = int(np.sum(pos_mask))
    if m0 == 0 or m1 == 0:
        raise ValueError(f"calibration set needs both classes present: m0={m0}, m1={m1}")
    k_tn = int(np.sum(yhc[neg_mask] == 0.0))
    k_tp = int(np.sum(yhc[pos_mask] == 1.0))
    return rogan_gladen_from_counts(
        k_test_pos=int(np.sum(yht == 1.0)),
        n_test=int(yht.size),
        k_cal_tn=k_tn,
        m0=m0,
        k_cal_tp=k_tp,
        m1=m1,
        calibration_design=calibration_design,
        alpha=alpha,
    )


def allocate_asymmetric_calibration_budget(
    total_budget_m: int,
    p_hat: float,
    q0_hat: float,
    m0_pilot: int,
    q1_hat: float,
    m1_pilot: int,
    *,
    n_test: int | None = None,
    m_pilot_floor: int = 1,
    alpha: float = 0.05,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
) -> AllocationResult:
    """Optimal asymmetric (m0, m1) calibration budget allocator (Lee et al. Prop. 5.2 & Alg. 1).

    Given pilot/observed calibration specificity/sensitivity ``(q0_hat, m0_pilot)``
    and ``(q1_hat, m1_pilot)`` plus raw test prevalence ``p_hat``, allocates
    ``total_budget_m = m0 + m1`` to minimize Lang-Reiczigel CI length:
        kappa = (1 - q0_tilde) / (1 - q1_tilde)
        m1* = round(m / (1 + (1/p_hat - 1) * sqrt(kappa)))
    """
    design = _validate_design_token(calibration_design)
    if design != "stratified_or_shifted":
        raise CalibrationDesignError(
            "asymmetric (m0, m1) allocation applies to calibration_design='stratified_or_shifted', "
            f"got {design!r}"
        )
    alpha = _validate_alpha(alpha)
    if total_budget_m < 2:
        raise ValueError(f"total_budget_m must be >= 2, got {total_budget_m}")
    if m0_pilot <= 0 or m1_pilot <= 0:
        raise ValueError(f"pilot counts must be positive: m0_pilot={m0_pilot}, m1_pilot={m1_pilot}")
    if not (0.0 <= p_hat <= 1.0 and 0.0 <= q0_hat <= 1.0 and 0.0 <= q1_hat <= 1.0):
        raise ValueError(f"rates must lie in [0, 1]: p_hat={p_hat}, q0={q0_hat}, q1={q1_hat}")
    if m_pilot_floor < 1 or 2 * m_pilot_floor > total_budget_m:
        raise ValueError(
            f"m_pilot_floor must satisfy 1 <= m_pilot_floor <= total_budget_m // 2 "
            f"(got m_pilot_floor={m_pilot_floor}, total_budget_m={total_budget_m})"
        )

    q0_tilde = (m0_pilot * q0_hat + 1.0) / (m0_pilot + 2.0)
    q1_tilde = (m1_pilot * q1_hat + 1.0) / (m1_pilot + 2.0)
    kappa = (1.0 - q0_tilde) / (1.0 - q1_tilde)

    if p_hat <= 0.0:
        m1_star = m_pilot_floor
    elif p_hat >= 1.0:
        m1_star = total_budget_m - m_pilot_floor
    else:
        m1_star = int(round(total_budget_m / (1.0 + (1.0 / p_hat - 1.0) * math.sqrt(kappa))))

    m1_opt = min(max(m1_star, m_pilot_floor), total_budget_m - m_pilot_floor)
    m0_opt = total_budget_m - m1_opt

    sym_m1 = total_budget_m // 2
    sym_m0 = total_budget_m - sym_m1
    n_eval = int(n_test) if n_test is not None else 10**9

    opt_ci = rogan_gladen_lang_reiczigel(
        p_hat, n_eval, q0_hat, m0_opt, q1_hat, m1_opt,
        calibration_design="stratified_or_shifted", alpha=alpha,
    ).ci_width_pp
    sym_ci = rogan_gladen_lang_reiczigel(
        p_hat, n_eval, q0_hat, sym_m0, q1_hat, sym_m1,
        calibration_design="stratified_or_shifted", alpha=alpha,
    ).ci_width_pp

    red_sym_pp = sym_ci - opt_ci
    red_sym_pct = (red_sym_pp / sym_ci * 100.0) if sym_ci > 0.0 else 0.0

    actual_ci: float | None = None
    red_actual_pp: float | None = None
    actual_m0: int | None = None
    actual_m1: int | None = None
    if m0_pilot + m1_pilot == total_budget_m:
        actual_m0 = int(m0_pilot)
        actual_m1 = int(m1_pilot)
        actual_ci = rogan_gladen_lang_reiczigel(
            p_hat, n_eval, q0_hat, actual_m0, q1_hat, actual_m1,
            calibration_design="stratified_or_shifted", alpha=alpha,
        ).ci_width_pp
        red_actual_pp = actual_ci - opt_ci

    return AllocationResult(
        calibration_design=design,
        total_budget_m=int(total_budget_m),
        p_hat=float(p_hat),
        q0_tilde=float(q0_tilde),
        q1_tilde=float(q1_tilde),
        kappa=float(kappa),
        m0_opt=int(m0_opt),
        m1_opt=int(m1_opt),
        m_pilot_floor=int(m_pilot_floor),
        n_test_ref=n_test,
        projected_lr_ci_width_pp=float(opt_ci),
        symmetric_m0=int(sym_m0),
        symmetric_m1=int(sym_m1),
        symmetric_lr_ci_width_pp=float(sym_ci),
        width_reduction_vs_symmetric_pp=float(red_sym_pp),
        width_reduction_vs_symmetric_pct=float(red_sym_pct),
        actual_m0=actual_m0,
        actual_m1=actual_m1,
        actual_lr_ci_width_pp=actual_ci,
        width_reduction_vs_actual_pp=red_actual_pp,
    )


def build_optimal_split_table(
    budgets: Sequence[int],
    p_hat: float,
    q0_hat: float,
    m0_pilot: int,
    q1_hat: float,
    m1_pilot: int,
    *,
    n_test: int | None = None,
    m_pilot_floor: int = 10,
    alpha: float = 0.05,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
) -> list[dict[str, Any]]:
    """Build a multi-budget optimal (m0, m1) split table."""
    rows: list[dict[str, Any]] = []
    for m in budgets:
        floor = min(m_pilot_floor, max(1, m // 2))
        alloc = allocate_asymmetric_calibration_budget(
            total_budget_m=int(m),
            p_hat=p_hat,
            q0_hat=q0_hat,
            m0_pilot=m0_pilot,
            q1_hat=q1_hat,
            m1_pilot=m1_pilot,
            n_test=n_test,
            m_pilot_floor=floor,
            alpha=alpha,
            calibration_design=calibration_design,
        )
        rows.append(asdict(alloc))
    return rows


def _project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the unit probability simplex {w >= 0, sum(w) = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def multicategory_confusion_inversion(
    confusion_matrix: Sequence[Sequence[float]] | np.ndarray,
    test_probs: Sequence[float] | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    calibration_design: CalibrationDesign = "stratified_or_shifted",
    project_simplex: bool = True,
    max_cond: float = 1e6,
) -> dict[str, Any]:
    """Multi-category confusion-matrix inversion (Lee et al. Appendix B, Eq. 22).

    ``confusion_matrix[a, b] = Pr_Q(Z_hat = a | Z = b)`` (columns sum to 1).
    """
    design = _validate_design_token(calibration_design)
    if design != "stratified_or_shifted":
        raise CalibrationDesignError(
            "multicategory_confusion_inversion requires calibration_design='stratified_or_shifted', "
            f"got {design!r}"
        )
    cmat = np.asarray(confusion_matrix, dtype=np.float64)
    pvec = np.asarray(test_probs, dtype=np.float64)
    if cmat.ndim != 2 or cmat.shape[0] != cmat.shape[1] or cmat.shape[0] < 2:
        raise ValueError(f"confusion_matrix must be square k x k (k >= 2), got {cmat.shape}")
    k = cmat.shape[0]
    if pvec.ndim != 1 or pvec.size != k:
        raise ValueError(f"test_probs length {pvec.size} != k={k}")
    col_sums = np.sum(cmat, axis=0)
    if not np.allclose(col_sums, 1.0, atol=1e-4):
        raise ValueError(f"confusion_matrix columns must sum to 1 (got {col_sums.tolist()})")
    if not math.isclose(float(np.sum(pvec)), 1.0, abs_tol=1e-4):
        raise ValueError(f"test_probs must sum to 1 (got {float(np.sum(pvec)):.6f})")

    cond = float(np.linalg.cond(cmat))
    if not math.isfinite(cond) or cond > max_cond:
        raise ValueError(f"confusion_matrix is singular or ill-conditioned (cond={cond:.3e})")

    raw_theta = np.linalg.solve(cmat, pvec)
    theta_hat = _project_probability_simplex(raw_theta) if project_simplex else raw_theta
    label_names = list(labels) if labels is not None else [str(i) for i in range(k)]
    if len(label_names) != k:
        raise ValueError(f"labels length {len(label_names)} != k={k}")

    return {
        "calibration_design": design,
        "labels": label_names,
        "raw_test_probs": {label_names[i]: float(pvec[i]) for i in range(k)},
        "theta_unprojected": {label_names[i]: float(raw_theta[i]) for i in range(k)},
        "theta_hat": {label_names[i]: float(theta_hat[i]) for i in range(k)},
        "condition_number": cond,
        "projected_to_simplex": bool(project_simplex),
    }


# ---------------------------------------------------------------------------
# Regime 2: mcar_in_distribution (Chen et al., arXiv:2601.05420v1)
# ---------------------------------------------------------------------------


def _asymptotic_v_eif_se(
    theta: float,
    q0: float,
    q1: float,
    n_test: int,
    m_cal: int,
) -> float | None:
    """Compute Chen et al. Prop. 6 Eq. (17) asymptotic SE = sqrt(V_EIF / N)."""
    p = theta * q1 + (1.0 - theta) * (1.0 - q0)
    if p <= 1e-12 or p >= 1.0 - 1e-12 or theta <= 1e-12 or theta >= 1.0 - 1e-12:
        return None
    n_total = n_test + m_cal
    gamma1 = n_test / m_cal
    v_eif = (theta * (1.0 - theta) / (p * (1.0 - p))) * (
        theta * (1.0 - theta) * ((q0 + q1 - 1.0) ** 2)
        + (gamma1 + 1.0) * (q1 * (1.0 - q1) * theta + q0 * (1.0 - q0) * (1.0 - theta))
    )
    return float(math.sqrt(max(0.0, v_eif / n_total)))


def eif_binary(
    y_cal: Sequence[float] | np.ndarray,
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    calibration_design: CalibrationDesign,
    calibration_metadata: Mapping[str, Any] | None = None,
    alpha: float = 0.05,
    ci_method: str = "logit",
    mcar_shift_alpha: float = 1e-3,
) -> McarBinaryResult:
    """Semiparametric binary EIF estimator (Chen et al. Prop. 5-6, Eq. 14-17).

    Strictly gated on ``calibration_design='mcar_in_distribution'`` and rejects
    stratified or shifted calibration banks fail-closed.
    """
    alpha = _validate_alpha(alpha)
    yc = _assert_binary_array(_to_1d_float_array(y_cal, "y_cal"), "y_cal")
    yhc = _assert_binary_array(_to_1d_float_array(y_hat_cal, "y_hat_cal"), "y_hat_cal")
    yht = _assert_binary_array(_to_1d_float_array(y_hat_test, "y_hat_test"), "y_hat_test")
    if yc.size != yhc.size:
        raise ValueError(f"y_cal and y_hat_cal length mismatch: {yc.size} != {yhc.size}")
    if yc.size < 2:
        raise ValueError("y_cal must have at least 2 observations")

    shift = _guard_mcar_design(
        calibration_design,
        calibration_metadata=calibration_metadata,
        y_hat_cal=yhc,
        y_hat_test=yht,
        is_binary=True,
        mcar_shift_alpha=mcar_shift_alpha,
        estimator_name="eif_binary",
    )

    m = int(yc.size)
    n = int(yht.size)
    n_total = n + m
    pi_hat = m / n_total
    y_cal_mean = float(np.mean(yc))

    mask1 = yhc == 1.0
    mask0 = yhc == 0.0
    mu1 = float(np.mean(yc[mask1])) if np.any(mask1) else y_cal_mean
    mu0 = float(np.mean(yc[mask0])) if np.any(mask0) else y_cal_mean

    y_hat_all = np.concatenate([yhc, yht])
    mu_all = np.where(y_hat_all == 1.0, mu1, mu0)
    mu_cal = np.where(yhc == 1.0, mu1, mu0)

    # Eq. (15) one-step EIF estimator
    theta_unclipped = float(np.mean(mu_all) + np.mean(yc - mu_cal))
    theta_hat = _clip_unit(theta_unclipped)

    # Empirical influence function vector phi_i over N = m + n observations
    phi = np.empty(n_total, dtype=np.float64)
    phi[:m] = (mu_cal - theta_unclipped) + (yc - mu_cal) / pi_hat
    phi[m:] = mu_all[m:] - theta_unclipped
    se = float(math.sqrt(max(0.0, float(np.sum(phi * phi)) / (n_total * (n_total - 1)))))

    ci_lo, ci_hi, ci_kind = _binary_ci(theta_hat, se, alpha, ci_method=ci_method)

    # Asymptotic plug-in SE from Eq. (17) for diagnostics
    neg_c = yc == 0.0
    pos_c = yc == 1.0
    asymp_se = None
    if np.any(neg_c) and np.any(pos_c):
        q0_hat = float(np.mean(yhc[neg_c] == 0.0))
        q1_hat = float(np.mean(yhc[pos_c] == 1.0))
        asymp_se = _asymptotic_v_eif_se(theta_hat, q0_hat, q1_hat, n, m)

    human_var = float(np.var(yc, ddof=1)) / m
    human_se = math.sqrt(max(0.0, human_var))
    var_ratio = (se * se / human_var) if human_var > 0.0 else (0.0 if se == 0.0 else float("inf"))
    lam_equiv = (n / n_total) * (mu1 - mu0)

    return McarBinaryResult(
        calibration_design="mcar_in_distribution",
        estimator="eif_binary",
        theta_unclipped=theta_unclipped,
        theta_hat=theta_hat,
        se=se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ci_width_pp=float((ci_hi - ci_lo) * 100.0),
        ci_method=ci_kind,
        alpha=alpha,
        confidence_level=float(1.0 - alpha),
        n_test=n,
        m_cal=m,
        n_total=n_total,
        p_test=float(np.mean(yht)),
        p_cal=float(np.mean(yhc)),
        y_cal_mean=y_cal_mean,
        mu_hat_0=mu0,
        mu_hat_1=mu1,
        lambda_star=float(lam_equiv),
        asymptotic_v_eif_se=asymp_se,
        human_only_se=human_se,
        variance_ratio_vs_human=float(var_ratio),
        mcar_shift_check=asdict(shift),
    )


def ppi_plus_plus(
    y_cal: Sequence[float] | np.ndarray,
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    calibration_design: CalibrationDesign,
    calibration_metadata: Mapping[str, Any] | None = None,
    alpha: float = 0.05,
    lam: float | None = None,
    ci_method: str = "logit",
    bounded_unit_interval: bool = True,
    mcar_shift_alpha: float = 1e-3,
) -> McarBinaryResult:
    """Power-tuned PPI++ (Chen et al. Prop. 3, Eq. 10-12) or plain PPI (lam=1.0).

    Strictly gated on ``calibration_design='mcar_in_distribution'``.
    """
    alpha = _validate_alpha(alpha)
    yc = _to_1d_float_array(y_cal, "y_cal")
    yhc = _to_1d_float_array(y_hat_cal, "y_hat_cal")
    yht = _to_1d_float_array(y_hat_test, "y_hat_test")
    if yc.size != yhc.size:
        raise ValueError(f"y_cal and y_hat_cal length mismatch: {yc.size} != {yhc.size}")
    if yc.size < 2 or yht.size < 2:
        raise ValueError("ppi_plus_plus requires at least 2 calibration and 2 test items")

    is_bin = bool(
        np.all((yc == 0.0) | (yc == 1.0))
        and np.all((yhc == 0.0) | (yhc == 1.0))
        and np.all((yht == 0.0) | (yht == 1.0))
    )
    est_name = "ppi" if lam is not None and math.isclose(lam, 1.0) else "ppi++"
    shift = _guard_mcar_design(
        calibration_design,
        calibration_metadata=calibration_metadata,
        y_hat_cal=yhc,
        y_hat_test=yht,
        is_binary=is_bin,
        mcar_shift_alpha=mcar_shift_alpha,
        estimator_name=est_name,
    )

    m = int(yc.size)
    n = int(yht.size)
    n_total = n + m
    gamma1 = n / m

    y_cal_mean = float(np.mean(yc))
    p_cal = float(np.mean(yhc))
    p_test = float(np.mean(yht))

    if lam is None:
        var_yhc = float(np.var(yhc, ddof=1))
        if var_yhc <= 1e-15:
            lam_used = 0.0
        else:
            cov_cal = float(np.cov(yc, yhc, ddof=1)[0, 1])
            lam_used = (gamma1 / (1.0 + gamma1)) * (cov_cal / var_yhc)
    else:
        lam_used = float(lam)

    # Eq. (10)
    theta_unclipped = y_cal_mean + lam_used * (p_test - p_cal)
    theta_hat = _clip_unit(theta_unclipped) if bounded_unit_interval else theta_unclipped

    # Exact finite-sample variance estimator matching Proposition 3(ii) Eq. (11)
    var_cal_term = float(np.var(yc - lam_used * yhc, ddof=1)) / m
    var_test_term = (lam_used**2) * float(np.var(yht, ddof=1)) / n
    se = float(math.sqrt(max(0.0, var_cal_term + var_test_term)))

    if bounded_unit_interval:
        ci_lo, ci_hi, ci_kind = _binary_ci(theta_hat, se, alpha, ci_method=ci_method)
        ci_width_pp = (ci_hi - ci_lo) * 100.0
    else:
        z = _z_critical(alpha)
        ci_lo = float(theta_hat - z * se)
        ci_hi = float(theta_hat + z * se)
        ci_kind = "normal_wald"
        ci_width_pp = (ci_hi - ci_lo) * 100.0

    human_var = float(np.var(yc, ddof=1)) / m
    human_se = math.sqrt(max(0.0, human_var))
    var_ratio = (se * se / human_var) if human_var > 0.0 else (0.0 if se == 0.0 else float("inf"))

    mu0 = float(np.mean(yc[yhc == 0.0])) if is_bin and np.any(yhc == 0.0) else None
    mu1 = float(np.mean(yc[yhc == 1.0])) if is_bin and np.any(yhc == 1.0) else None
    asymp_se = None
    if is_bin and np.any(yc == 0.0) and np.any(yc == 1.0):
        q0_hat = float(np.mean(yhc[yc == 0.0] == 0.0))
        q1_hat = float(np.mean(yhc[yc == 1.0] == 1.0))
        asymp_se = _asymptotic_v_eif_se(_clip_unit(theta_hat), q0_hat, q1_hat, n, m)

    return McarBinaryResult(
        calibration_design="mcar_in_distribution",
        estimator=est_name,
        theta_unclipped=float(theta_unclipped),
        theta_hat=float(theta_hat),
        se=se,
        ci_lower=float(ci_lo),
        ci_upper=float(ci_hi),
        ci_width_pp=float(ci_width_pp),
        ci_method=ci_kind,
        alpha=alpha,
        confidence_level=float(1.0 - alpha),
        n_test=n,
        m_cal=m,
        n_total=n_total,
        p_test=p_test,
        p_cal=p_cal,
        y_cal_mean=y_cal_mean,
        mu_hat_0=mu0,
        mu_hat_1=mu1,
        lambda_star=float(lam_used),
        asymptotic_v_eif_se=asymp_se,
        human_only_se=human_se,
        variance_ratio_vs_human=float(var_ratio),
        mcar_shift_check=asdict(shift),
    )


def _fit_penalized_bspline_gam(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    max_basis: int = 12,
) -> tuple[Any, float]:
    """Fit a GCV-tuned penalized B-spline GAM mu_hat(x) = B(x) beta."""
    uniq = np.unique(x_train)
    n_train = x_train.size
    if uniq.size <= 1:
        const_val = float(np.mean(y_train))
        return (lambda x: np.full(np.asarray(x, dtype=np.float64).shape, const_val)), 0.0

    x_min = float(uniq[0])
    x_max = float(uniq[-1])
    span = max(x_max - x_min, 1e-12)

    degree = min(3, uniq.size - 1)
    # Choose interior knots cleanly from unique quantiles
    n_basis_target = min(max_basis, uniq.size, max(degree + 1, n_train // 4))
    n_interior = max(0, n_basis_target - (degree + 1))
    if n_interior > 0:
        qs = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
        interior = np.unique(np.quantile(x_train, qs))
        interior = interior[(interior > x_min + 1e-12 * span) & (interior < x_max - 1e-12 * span)]
    else:
        interior = np.array([], dtype=np.float64)

    knots = np.concatenate(
        [
            np.full(degree + 1, x_min, dtype=np.float64),
            interior,
            np.full(degree + 1, x_max, dtype=np.float64),
        ]
    )
    n_basis = knots.size - degree - 1

    def _design_matrix(x_vals: np.ndarray) -> np.ndarray:
        xc = np.clip(np.asarray(x_vals, dtype=np.float64), x_min, x_max)
        return BSpline.design_matrix(xc, knots, degree).toarray()

    bmat = _design_matrix(x_train)
    btb = bmat.T @ bmat
    bty = bmat.T @ y_train

    # 2nd-order finite-difference roughness penalty (or 1st-order if n_basis <= 2)
    if n_basis >= 3:
        diff = np.diff(np.eye(n_basis), n=2, axis=0)
    else:
        diff = np.diff(np.eye(n_basis), n=1, axis=0)
    penalty = diff.T @ diff + 1e-10 * np.eye(n_basis)

    lam_grid = np.concatenate([[0.0], np.logspace(-6, 3, 28)])
    best_gcv = float("inf")
    best_beta = np.zeros(n_basis, dtype=np.float64)
    best_lam = 0.0

    for lam in lam_grid:
        lhs = btb + (lam * penalty if lam > 0.0 else 1e-10 * np.eye(n_basis))
        try:
            lhs_inv = np.linalg.inv(lhs)
        except np.linalg.LinAlgError:
            lhs_inv = np.linalg.pinv(lhs)
        beta = lhs_inv @ bty
        resid = y_train - bmat @ beta
        rss = float(np.dot(resid, resid))
        # Effective degrees of freedom tr(H) = tr(lhs_inv @ btb)
        edf = float(np.trace(lhs_inv @ btb))
        denom = max(1e-6, (1.0 - edf / n_train) ** 2)
        gcv = (rss / n_train) / denom
        if gcv < best_gcv:
            best_gcv = gcv
            best_beta = beta
            best_lam = float(lam)

    def _predict(x_new: np.ndarray) -> np.ndarray:
        return _design_matrix(x_new) @ best_beta

    return _predict, best_lam


def _fit_category_mean(x_train: np.ndarray, y_train: np.ndarray) -> Any:
    global_mean = float(np.mean(y_train))
    mapping: dict[float, float] = {}
    for lvl in np.unique(x_train):
        mapping[float(lvl)] = float(np.mean(y_train[x_train == lvl]))

    def _predict(x_new: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_new, dtype=np.float64)
        out = np.empty_like(arr)
        for idx, val in enumerate(arr):
            out[idx] = mapping.get(float(val), global_mean)
        return out

    return _predict


def _fit_linear_mean(x_train: np.ndarray, y_train: np.ndarray) -> Any:
    var_x = float(np.var(x_train))
    mean_x = float(np.mean(x_train))
    mean_y = float(np.mean(y_train))
    slope = float(np.mean((x_train - mean_x) * (y_train - mean_y)) / var_x) if var_x > 1e-15 else 0.0
    intercept = mean_y - slope * mean_x

    def _predict(x_new: np.ndarray) -> np.ndarray:
        return intercept + slope * np.asarray(x_new, dtype=np.float64)

    return _predict


def eif_ordinal_gam(
    y_cal: Sequence[float] | np.ndarray,
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    calibration_design: CalibrationDesign,
    calibration_metadata: Mapping[str, Any] | None = None,
    mode: Literal["gam", "category", "linear"] = "gam",
    alpha: float = 0.05,
    n_folds: int = 5,
    bounded_unit_interval: bool = False,
    mcar_shift_alpha: float = 1e-3,
    seed: int = 0,
) -> OrdinalEifResult:
    """Nonparametric EIF-GAM / EIF-category / EIF-linear for ordinal/continuous scores.

    Implements Chen et al. (arXiv:2601.05420v1) §4 Eq. (19) & §5.4. Strictly gated
    on ``calibration_design='mcar_in_distribution'`` with fail-closed shift checks.
    """
    alpha = _validate_alpha(alpha)
    if mode not in ("gam", "category", "linear"):
        raise ValueError(f"mode must be 'gam', 'category', or 'linear', got {mode!r}")

    yc = _to_1d_float_array(y_cal, "y_cal")
    yhc = _to_1d_float_array(y_hat_cal, "y_hat_cal")
    yht = _to_1d_float_array(y_hat_test, "y_hat_test")
    if yc.size != yhc.size:
        raise ValueError(f"y_cal and y_hat_cal length mismatch: {yc.size} != {yhc.size}")
    if yc.size < 4:
        raise ValueError("eif_ordinal_gam requires at least 4 calibration observations")

    est_name = {"gam": "eif_gam", "category": "eif_category", "linear": "eif_linear"}[mode]
    shift = _guard_mcar_design(
        calibration_design,
        calibration_metadata=calibration_metadata,
        y_hat_cal=yhc,
        y_hat_test=yht,
        is_binary=False,
        mcar_shift_alpha=mcar_shift_alpha,
        estimator_name=est_name,
    )

    m = int(yc.size)
    n = int(yht.size)
    n_total = n + m
    pi_hat = m / n_total

    def _fit(xt: np.ndarray, yt: np.ndarray) -> tuple[Any, float | None]:
        if mode == "gam":
            fn, lam_gcv = _fit_penalized_bspline_gam(xt, yt)
            return fn, lam_gcv
        if mode == "category":
            return _fit_category_mean(xt, yt), None
        return _fit_linear_mean(xt, yt), None

    effective_folds = min(int(n_folds), m) if n_folds and n_folds >= 2 else 1
    mu_cal = np.empty(m, dtype=np.float64)
    gcv_lams: list[float] = []

    if effective_folds >= 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(m)
        folds = np.array_split(perm, effective_folds)
        mu_test_folds = np.zeros(n, dtype=np.float64)
        for fold_idx in folds:
            train_mask = np.ones(m, dtype=bool)
            train_mask[fold_idx] = False
            pred_fn, lam_val = _fit(yhc[train_mask], yc[train_mask])
            if lam_val is not None:
                gcv_lams.append(lam_val)
            mu_cal[fold_idx] = pred_fn(yhc[fold_idx])
            mu_test_folds += pred_fn(yht) / effective_folds
        mu_test = mu_test_folds
        cross_fitted = True
    else:
        pred_fn, lam_val = _fit(yhc, yc)
        if lam_val is not None:
            gcv_lams.append(lam_val)
        mu_cal = pred_fn(yhc)
        mu_test = pred_fn(yht)
        cross_fitted = False

    mu_all = np.concatenate([mu_cal, mu_test])
    resid_cal = yc - mu_cal

    # Eq. (19) plug-in EIF estimator
    theta_hat = float(np.mean(mu_all) + np.mean(resid_cal))
    if bounded_unit_interval:
        theta_hat = _clip_unit(theta_hat)

    # Empirical EIF standard error
    phi = np.empty(n_total, dtype=np.float64)
    phi[:m] = (mu_cal - theta_hat) + resid_cal / pi_hat
    phi[m:] = mu_test - theta_hat
    se = float(math.sqrt(max(0.0, float(np.sum(phi * phi)) / (n_total * (n_total - 1)))))

    if bounded_unit_interval:
        ci_lo, ci_hi, ci_kind = _binary_ci(theta_hat, se, alpha, ci_method="logit")
    else:
        z = _z_critical(alpha)
        ci_lo = float(theta_hat - z * se)
        ci_hi = float(theta_hat + z * se)
        ci_kind = "normal_wald"

    human_var = float(np.var(yc, ddof=1)) / m
    human_se = math.sqrt(max(0.0, human_var))
    var_ratio = (se * se / human_var) if human_var > 0.0 else (0.0 if se == 0.0 else float("inf"))

    return OrdinalEifResult(
        calibration_design="mcar_in_distribution",
        estimator=est_name,
        theta_hat=theta_hat,
        se=se,
        ci_lower=float(ci_lo),
        ci_upper=float(ci_hi),
        ci_width=float(ci_hi - ci_lo),
        ci_method=ci_kind,
        alpha=alpha,
        confidence_level=float(1.0 - alpha),
        n_test=n,
        m_cal=m,
        n_total=n_total,
        y_cal_mean=float(np.mean(yc)),
        naive_test_mean=float(np.mean(yht)),
        cross_fitted=cross_fitted,
        n_folds=effective_folds,
        gcv_smoothing_lambda=(float(np.median(gcv_lams)) if gcv_lams else None),
        residual_mse_cal=float(np.mean(resid_cal * resid_cal)),
        human_only_se=human_se,
        variance_ratio_vs_human=float(var_ratio),
        mcar_shift_check=asdict(shift),
    )


def estimate_judge_prevalence(
    y_cal: Sequence[float] | np.ndarray,
    y_hat_cal: Sequence[float] | np.ndarray,
    y_hat_test: Sequence[float] | np.ndarray,
    *,
    calibration_design: CalibrationDesign,
    estimator: str = "auto",
    calibration_metadata: Mapping[str, Any] | None = None,
    alpha: float = 0.05,
    mcar_shift_alpha: float = 1e-3,
) -> RoganGladenResult | McarBinaryResult | OrdinalEifResult:
    """Unified dual-regime dispatcher strictly gated on ``calibration_design``."""
    design = _validate_design_token(calibration_design)
    yc = _to_1d_float_array(y_cal, "y_cal")
    yhc = _to_1d_float_array(y_hat_cal, "y_hat_cal")
    yht = _to_1d_float_array(y_hat_test, "y_hat_test")

    if design == "stratified_or_shifted":
        if estimator in ("auto", "rogan_gladen"):
            return rogan_gladen_from_arrays(
                yc, yhc, yht, calibration_design=design, alpha=alpha
            )
        raise CalibrationDesignError(
            f"estimator={estimator!r} is forbidden under calibration_design='stratified_or_shifted'. "
            "MCAR EIF/PPI++ estimators are strictly prohibited on stratified or shifted banks."
        )

    # design == "mcar_in_distribution"
    is_bin = bool(
        np.all((yc == 0.0) | (yc == 1.0))
        and np.all((yhc == 0.0) | (yhc == 1.0))
        and np.all((yht == 0.0) | (yht == 1.0))
    )
    if estimator == "auto":
        estimator = "eif" if is_bin else "eif_gam"

    if estimator == "eif":
        return eif_binary(
            yc, yhc, yht,
            calibration_design=design,
            calibration_metadata=calibration_metadata,
            alpha=alpha,
            mcar_shift_alpha=mcar_shift_alpha,
        )
    if estimator == "ppi++":
        return ppi_plus_plus(
            yc, yhc, yht,
            calibration_design=design,
            calibration_metadata=calibration_metadata,
            alpha=alpha,
            bounded_unit_interval=is_bin,
            mcar_shift_alpha=mcar_shift_alpha,
        )
    if estimator == "ppi":
        return ppi_plus_plus(
            yc, yhc, yht,
            calibration_design=design,
            calibration_metadata=calibration_metadata,
            alpha=alpha,
            lam=1.0,
            bounded_unit_interval=is_bin,
            mcar_shift_alpha=mcar_shift_alpha,
        )
    if estimator in ("eif_gam", "eif_category", "eif_linear"):
        mode_map: dict[str, Literal["gam", "category", "linear"]] = {
            "eif_gam": "gam",
            "eif_category": "category",
            "eif_linear": "linear",
        }
        return eif_ordinal_gam(
            yc, yhc, yht,
            calibration_design=design,
            calibration_metadata=calibration_metadata,
            mode=mode_map[estimator],
            alpha=alpha,
            mcar_shift_alpha=mcar_shift_alpha,
        )
    raise CalibrationDesignError(
        f"estimator={estimator!r} is not valid under calibration_design='mcar_in_distribution'"
    )


def mcar_asymptotic_planning_bounds(
    theta: float,
    q0: float,
    q1: float,
    n_test: int,
    m_cal: int,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Theoretical MCAR planning CI widths (Chen et al. Prop. 1-4, 6-7; Sweep 4 Table B).

    Pure power/planning calculation — NEVER used to estimate prevalence from a
    stratified calibration bank.
    """
    alpha = _validate_alpha(alpha)
    z = _z_critical(alpha)
    n_total = n_test + m_cal
    gamma1 = n_test / m_cal
    p = theta * q1 + (1.0 - theta) * (1.0 - q0)
    youden = q0 + q1 - 1.0

    # Asymptotic MCAR RG (expected m0 = (1-theta)*m, m1 = theta*m)
    m0_exp = max(1e-9, (1.0 - theta) * m_cal)
    m1_exp = max(1e-9, theta * m_cal)
    rg_var = (
        p * (1.0 - p) / n_test
        + ((1.0 - theta) ** 2) * q0 * (1.0 - q0) / m0_exp
        + (theta**2) * q1 * (1.0 - q1) / m1_exp
    ) / (youden**2)
    rg_w = 2.0 * z * math.sqrt(max(0.0, rg_var)) * 100.0

    # Asymptotic MCAR PPI (lam = 1)
    ppi_var = (
        theta * (1.0 - theta) / m_cal
        + p * (1.0 - p) * (1.0 / n_test + 1.0 / m_cal)
        - 2.0 * theta * (q1 - p) / m_cal
    )
    ppi_w = 2.0 * z * math.sqrt(max(0.0, ppi_var)) * 100.0

    # Asymptotic MCAR EIF / PPI++(lambda*) / MLE
    eif_se = _asymptotic_v_eif_se(theta, q0, q1, n_test, m_cal)
    eif_w = (2.0 * z * eif_se * 100.0) if eif_se is not None else 0.0

    # Full-oracle N = n + m floor and human-only m floor
    oracle_w = 2.0 * z * math.sqrt(theta * (1.0 - theta) / n_total) * 100.0
    human_w = 2.0 * z * math.sqrt(theta * (1.0 - theta) / m_cal) * 100.0

    return {
        "hypothetical_mcar_asymptotic_rg_ci_width_pp": float(rg_w),
        "hypothetical_mcar_ppi_ci_width_pp": float(ppi_w),
        "hypothetical_mcar_eif_ci_width_pp": float(eif_w),
        "ratio_rg_over_eif": float(rg_w / eif_w) if eif_w > 0.0 else float("inf"),
        "full_oracle_N_ci_width_pp": float(oracle_w),
        "human_only_m_ci_width_pp": float(human_w),
        "gamma1_n_over_m": float(gamma1),
    }


# ---------------------------------------------------------------------------
# Compatibility helper for coherence_judge_client.py verdict schema
# ---------------------------------------------------------------------------


def extract_coherence_verdicts(
    records: Sequence[Mapping[str, Any] | Any],
    *,
    allow_uncalibrated: bool = False,
) -> dict[str, Any]:
    """Extract binary pass flags and 4-class indices from coherence_judge_client Verdicts."""
    verdict_to_idx = {v: i for i, v in enumerate(COHERENCE_VERDICTS)}
    passed_list: list[int] = []
    class_list: list[int] = []
    confidences: list[float | None] = []
    calibration_ids: set[str | None] = set()

    for idx, rec in enumerate(records):
        if isinstance(rec, Mapping):
            label = rec.get("verdict")
            cal_id = rec.get("calibration_id")
            conf = rec.get("confidence")
        else:
            label = getattr(rec, "verdict", None)
            cal_id = getattr(rec, "calibration_id", None)
            conf = getattr(rec, "confidence", None)

        if label not in verdict_to_idx:
            raise ValueError(f"record[{idx}] has invalid coherence verdict {label!r}")
        if cal_id is None and not allow_uncalibrated:
            raise CalibrationDesignError(
                f"record[{idx}] has calibration_id=None (uncalibrated coherence judge refused fail-closed)"
            )
        passed_list.append(1 if label == COHERENCE_PASS_VERDICT else 0)
        class_list.append(verdict_to_idx[label])
        confidences.append(float(conf) if conf is not None else None)
        calibration_ids.add(str(cal_id) if cal_id is not None else None)

    return {
        "n_records": len(passed_list),
        "labels": list(COHERENCE_VERDICTS),
        "y_hat_binary": np.asarray(passed_list, dtype=np.float64),
        "y_hat_class_index": np.asarray(class_list, dtype=np.int64),
        "confidences": confidences,
        "calibration_ids": sorted(c for c in calibration_ids if c is not None),
    }


# ---------------------------------------------------------------------------
# Live local EV-13b bank calibration analysis (zero inference)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _harmonic_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _calibration_arrays_from_ev13b_digest(digest: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct binary (y_cal, y_hat_cal) arrays from an EV-13b calibration digest."""
    rows = digest.get("rows")
    if isinstance(rows, Sequence) and rows:
        y_true: list[float] = []
        y_hat: list[float] = []
        for row in rows:
            kind = str(row["kind"])
            ok = bool(row["ok"])
            if kind == "positive":
                y_true.append(1.0)
                y_hat.append(1.0 if ok else 0.0)
            elif kind == "negative":
                y_true.append(0.0)
                y_hat.append(0.0 if ok else 1.0)
            else:
                raise ValueError(f"unexpected EV-13b calibration row kind {kind!r}")
        return np.asarray(y_true, dtype=np.float64), np.asarray(y_hat, dtype=np.float64)

    m1 = int(digest["n_positive"])
    m0 = int(digest["n_negative"])
    k_tp = int(round(m1 * float(digest["positive_rate"])))
    k_tn = int(round(m0 * float(digest["negative_rate"])))
    y_true_arr = np.concatenate([np.ones(m1), np.zeros(m0)])
    y_hat_arr = np.concatenate(
        [np.ones(k_tp), np.zeros(m1 - k_tp), np.zeros(k_tn), np.ones(m0 - k_tn)]
    )
    return y_true_arr, y_hat_arr


def analyze_ev13b_directory(
    ev13b_dir: Path | str,
    *,
    alpha: float = 0.05,
    split_budgets: Sequence[int] = (100, 147, 200, 300, 500, 1000),
) -> dict[str, Any]:
    """Run dual-regime statistical calibration audit on the live local EV-13b bank.

    Reads ``_summary.semantic.<judge>.json`` and ``judge_calibration.<judge>.digest.json``
    from ``ev13b_dir`` (zero inference), verifies fail-closed rejection of MCAR
    EIF/PPI++ on the stratified controls, reproduces the Rogan-Gladen collapse
    (0.3416 vs 0.3410 = 0.06 pp), and emits calibrated Lang-Reiczigel CIs plus
    optimal asymmetric ``(m0, m1)`` split tables.
    """
    base = Path(ev13b_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"EV-13b directory not found: {base}")

    summary_files = sorted(base.glob("_summary.semantic.*.json"))
    if not summary_files:
        raise FileNotFoundError(f"No _summary.semantic.*.json files found in {base}")

    judges_out: dict[str, Any] = {}
    source_hashes: dict[str, str] = {}

    for summary_path in summary_files:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        judge_key = str(summary["judge_key"])
        cal_path = base / f"judge_calibration.{judge_key}.digest.json"
        if not cal_path.is_file():
            raise FileNotFoundError(f"Missing calibration digest for {judge_key}: {cal_path}")
        digest = json.loads(cal_path.read_text(encoding="utf-8"))

        source_hashes[summary_path.name] = _sha256_file(summary_path)
        source_hashes[cal_path.name] = _sha256_file(cal_path)

        m1 = int(digest["n_positive"])
        m0 = int(digest["n_negative"])
        q1 = float(digest["positive_rate"])
        q0 = float(digest["negative_rate"])
        k_tp = int(round(m1 * q1))
        k_tn = int(round(m0 * q0))
        m_total = m0 + m1

        per_run = list(summary["per_run"])
        pooled_tp = sum(int(r["tp"]) for r in per_run)
        pooled_fp = sum(int(r["fp"]) for r in per_run)
        pooled_fn = sum(int(r["fn"]) for r in per_run)
        n_prec = pooled_tp + pooled_fp
        n_rec = pooled_tp + pooled_fn

        prec_rg = rogan_gladen_from_counts(
            pooled_tp, n_prec, k_tn, m0, k_tp, m1,
            calibration_design="stratified_or_shifted", alpha=alpha,
        )
        rec_rg = rogan_gladen_from_counts(
            pooled_tp, n_rec, k_tn, m0, k_tp, m1,
            calibration_design="stratified_or_shifted", alpha=alpha,
        )

        raw_pooled_f1 = _harmonic_f1(prec_rg.raw_prevalence, rec_rg.raw_prevalence)
        rg_harmonic_f1 = _harmonic_f1(prec_rg.theta_hat, rec_rg.theta_hat)

        per_run_calibrated: list[dict[str, Any]] = []
        for r in per_run:
            r_tp = int(r["tp"])
            r_fp = int(r["fp"])
            r_fn = int(r["fn"])
            r_prec = rogan_gladen_from_counts(
                r_tp, r_tp + r_fp, k_tn, m0, k_tp, m1,
                calibration_design="stratified_or_shifted", alpha=alpha,
            )
            r_rec = rogan_gladen_from_counts(
                r_tp, r_tp + r_fn, k_tn, m0, k_tp, m1,
                calibration_design="stratified_or_shifted", alpha=alpha,
            )
            per_run_calibrated.append(
                {
                    "run_index": int(r["run_index"]),
                    "tp": r_tp,
                    "fp": r_fp,
                    "fn": r_fn,
                    "raw_precision": float(r["precision"]),
                    "raw_recall": float(r["recall"]),
                    "raw_f1": float(r["f1"]),
                    "rg_precision": r_prec.theta_hat,
                    "rg_precision_ci": [r_prec.ci_lower, r_prec.ci_upper],
                    "rg_recall": r_rec.theta_hat,
                    "rg_recall_ci": [r_rec.ci_lower, r_rec.ci_upper],
                    "rg_harmonic_f1": _harmonic_f1(r_prec.theta_hat, r_rec.theta_hat),
                }
            )

        # Demonstrate fail-closed rejection of MCAR EIF/PPI++ on this stratified bank
        y_cal_arr, y_hat_cal_arr = _calibration_arrays_from_ev13b_digest(digest)
        y_hat_test_prec = np.concatenate(
            [np.ones(pooled_tp, dtype=np.float64), np.zeros(n_prec - pooled_tp, dtype=np.float64)]
        )
        mcar_meta_rejection = None
        try:
            eif_binary(
                y_cal_arr, y_hat_cal_arr, y_hat_test_prec,
                calibration_design="mcar_in_distribution",
                calibration_metadata=digest,
                alpha=alpha,
            )
        except CalibrationDesignError as exc:
            mcar_meta_rejection = str(exc)

        mcar_shift_rejection = None
        try:
            eif_binary(
                y_cal_arr, y_hat_cal_arr, y_hat_test_prec,
                calibration_design="mcar_in_distribution",
                calibration_metadata=None,
                alpha=alpha,
            )
        except CalibrationDesignError as exc:
            mcar_shift_rejection = str(exc)

        shift_diag = check_mcar_surrogate_shift(y_hat_cal_arr, y_hat_test_prec, is_binary=True)

        # Optimal (m0, m1) split tables for precision and recall
        prec_split_table = build_optimal_split_table(
            split_budgets, prec_rg.raw_prevalence, q0, m0, q1, m1,
            n_test=n_prec, m_pilot_floor=10, alpha=alpha,
        )
        rec_split_table = build_optimal_split_table(
            split_budgets, rec_rg.raw_prevalence, q0, m0, q1, m1,
            n_test=n_rec, m_pilot_floor=10, alpha=alpha,
        )
        prec_opt_current_m = allocate_asymmetric_calibration_budget(
            m_total, prec_rg.raw_prevalence, q0, m0, q1, m1,
            n_test=n_prec, m_pilot_floor=10, alpha=alpha,
        )
        rec_opt_current_m = allocate_asymmetric_calibration_budget(
            m_total, rec_rg.raw_prevalence, q0, m0, q1, m1,
            n_test=n_rec, m_pilot_floor=10, alpha=alpha,
        )

        # Hypothetical MCAR planning projection (Sweep 4 Table B — NOT applied to stratified controls)
        prec_mcar_plan = mcar_asymptotic_planning_bounds(
            prec_rg.theta_hat, q0, q1, n_prec, m_total, alpha=alpha
        )
        rec_mcar_plan = mcar_asymptotic_planning_bounds(
            rec_rg.theta_hat, q0, q1, n_rec, m_total, alpha=alpha
        )

        judges_out[judge_key] = {
            "judge_config": summary["judge_config"],
            "calibration_design": "stratified_or_shifted",
            "calibration_controls": {
                "m0_negatives": m0,
                "k_tn": k_tn,
                "q0_specificity": q0,
                "m1_positives": m1,
                "k_tp": k_tp,
                "q1_sensitivity": q1,
                "m_total": m_total,
                "cal_positive_prevalence": m1 / m_total,
                "parse_fail": int(digest.get("parse_fail", 0)),
            },
            "pooled_counts": {
                "n_runs": int(summary["n_runs"]),
                "tp": pooled_tp,
                "fp": pooled_fp,
                "fn": pooled_fn,
                "n_precision_denom": n_prec,
                "n_recall_denom": n_rec,
            },
            "raw_metrics": {
                "mean_per_run_f1": float(summary["mean_f1"]),
                "std_per_run_f1": float(summary["std_f1"]),
                "pooled_precision": prec_rg.raw_prevalence,
                "pooled_recall": rec_rg.raw_prevalence,
                "pooled_harmonic_f1": raw_pooled_f1,
            },
            "calibrated_rogan_gladen": {
                "precision": asdict(prec_rg),
                "recall": asdict(rec_rg),
                "pooled_harmonic_f1": rg_harmonic_f1,
                "mean_per_run_rg_harmonic_f1": float(
                    np.mean([r["rg_harmonic_f1"] for r in per_run_calibrated])
                ),
            },
            "per_run_calibrated": per_run_calibrated,
            "optimal_m0_m1_at_current_budget": {
                "precision": asdict(prec_opt_current_m),
                "recall": asdict(rec_opt_current_m),
            },
            "optimal_m0_m1_split_table": {
                "precision": prec_split_table,
                "recall": rec_split_table,
            },
            "mcar_fail_closed_guard": {
                "rejected_with_metadata": mcar_meta_rejection is not None,
                "metadata_rejection_reason": mcar_meta_rejection,
                "rejected_by_data_shift_without_metadata": mcar_shift_rejection is not None,
                "shift_rejection_reason": mcar_shift_rejection,
                "surrogate_shift_check": asdict(shift_diag),
            },
            "hypothetical_mcar_planning_projection": {
                "note": (
                    "Planning-only asymptotic CI width bounds if a fresh i.i.d. MCAR "
                    "subsample of size m=147 were labeled (NEVER applied to existing "
                    "class-stratified EV-13b controls)."
                ),
                "precision": prec_mcar_plan,
                "recall": rec_mcar_plan,
            },
        }

    # Swap-gate comparison between gemma-4 and Qwen3.6 (or any 2 judges)
    judge_keys = sorted(judges_out.keys())
    swap_comparison: dict[str, Any] = {}
    if len(judge_keys) == 2:
        gemma_key = next((k for k in judge_keys if "gemma" in k.lower()), judge_keys[0])
        qwen_key = next((k for k in judge_keys if k != gemma_key), judge_keys[1])
        g = judges_out[gemma_key]
        q = judges_out[qwen_key]
        raw_mean_f1_delta_pp = (
            q["raw_metrics"]["mean_per_run_f1"] - g["raw_metrics"]["mean_per_run_f1"]
        ) * 100.0
        raw_pooled_f1_delta_pp = (
            q["raw_metrics"]["pooled_harmonic_f1"] - g["raw_metrics"]["pooled_harmonic_f1"]
        ) * 100.0
        raw_prec_delta_pp = (
            q["raw_metrics"]["pooled_precision"] - g["raw_metrics"]["pooled_precision"]
        ) * 100.0
        raw_rec_delta_pp = (
            q["raw_metrics"]["pooled_recall"] - g["raw_metrics"]["pooled_recall"]
        ) * 100.0

        rg_prec_delta_pp = (
            q["calibrated_rogan_gladen"]["precision"]["theta_hat"]
            - g["calibrated_rogan_gladen"]["precision"]["theta_hat"]
        ) * 100.0
        rg_rec_delta_pp = (
            q["calibrated_rogan_gladen"]["recall"]["theta_hat"]
            - g["calibrated_rogan_gladen"]["recall"]["theta_hat"]
        ) * 100.0
        rg_f1_g = g["calibrated_rogan_gladen"]["pooled_harmonic_f1"]
        rg_f1_q = q["calibrated_rogan_gladen"]["pooled_harmonic_f1"]
        rg_f1_delta_pp = (rg_f1_q - rg_f1_g) * 100.0

        swap_comparison = {
            "reference_cross_family_judge": gemma_key,
            "comparison_same_family_judge": qwen_key,
            "swap_gate_tolerance_pp": float(g["judge_config"].get("swap_tolerance_pp", 2.0)),
            "raw_mean_f1_gemma": g["raw_metrics"]["mean_per_run_f1"],
            "raw_mean_f1_qwen": q["raw_metrics"]["mean_per_run_f1"],
            "raw_mean_f1_delta_pp": raw_mean_f1_delta_pp,
            "raw_pooled_precision_delta_pp": raw_prec_delta_pp,
            "raw_pooled_recall_delta_pp": raw_rec_delta_pp,
            "raw_pooled_f1_delta_pp": raw_pooled_f1_delta_pp,
            "rg_precision_delta_pp": rg_prec_delta_pp,
            "rg_recall_delta_pp": rg_rec_delta_pp,
            "rg_harmonic_f1_gemma": rg_f1_g,
            "rg_harmonic_f1_qwen": rg_f1_q,
            "rg_harmonic_f1_delta_pp": rg_f1_delta_pp,
            "rg_harmonic_f1_abs_delta_pp": abs(rg_f1_delta_pp),
            "ci_widths_pp": {
                "gemma_precision": g["calibrated_rogan_gladen"]["precision"]["ci_width_pp"],
                "qwen_precision": q["calibrated_rogan_gladen"]["precision"]["ci_width_pp"],
                "gemma_recall": g["calibrated_rogan_gladen"]["recall"]["ci_width_pp"],
                "qwen_recall": q["calibrated_rogan_gladen"]["recall"]["ci_width_pp"],
            },
            "caveats": [
                "Diagnostic recomputation ONLY — does NOT retro-pass EV-13b.",
                "Synthetic negative controls may be easier than real non-matching review "
                "findings (conditional invariance Pr_P(Z_hat|Z) == Pr_Q(Z_hat|Z) must be "
                "verified on real findings).",
                "Pooled 3-run counts share the same 50 PRs across runs (cluster correlation "
                "would widen CIs further).",
                "11.66-14.84 pp Lang-Reiczigel 95% CIs (and even 8.24-9.06 pp full-oracle "
                "binomial floor) prove a 2.0 pp marginal swap gate is statistically "
                "unresolvable at m0=50 / n~340 without paired per-finding variance.",
            ],
        }

    return {
        "schema": "epyc.eval.judge_stats.ev13b_calibrated.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(base.resolve()),
        "source_sha256": source_hashes,
        "alpha": alpha,
        "confidence_level": 1.0 - alpha,
        "calibration_design_enforced": "stratified_or_shifted",
        "judges": judges_out,
        "swap_comparison": swap_comparison,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dual-regime LLM-as-a-judge statistical calibration CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ev = sub.add_parser(
        "ev13b",
        help="Run stratified Rogan-Gladen + Lang-Reiczigel calibration on EV-13b directory.",
    )
    p_ev.add_argument(
        "--ev13b-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "ev13b-review-f1-20260916",
    )
    p_ev.add_argument("--alpha", type=float, default=0.05)
    p_ev.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[100, 147, 200, 300, 500, 1000],
    )
    p_ev.add_argument("--out", type=Path, default=None)

    p_rg = sub.add_parser(
        "rogan-gladen",
        help="Compute Rogan-Gladen + Lang-Reiczigel CI for stratified/shifted banks.",
    )
    p_rg.add_argument("--p-hat", type=float, required=True)
    p_rg.add_argument("--n-test", type=int, required=True)
    p_rg.add_argument("--q0", type=float, required=True)
    p_rg.add_argument("--m0", type=int, required=True)
    p_rg.add_argument("--q1", type=float, required=True)
    p_rg.add_argument("--m1", type=int, required=True)
    p_rg.add_argument("--alpha", type=float, default=0.05)
    p_rg.add_argument(
        "--calibration-design",
        choices=CALIBRATION_DESIGNS,
        default="stratified_or_shifted",
    )

    args = parser.parse_args(argv)
    if args.command == "ev13b":
        report = analyze_ev13b_directory(
            args.ev13b_dir, alpha=args.alpha, split_budgets=args.budgets
        )
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"Wrote EV-13b calibrated report to {args.out}")
        else:
            print(text, end="")
        return 0

    if args.command == "rogan-gladen":
        res = rogan_gladen_lang_reiczigel(
            p_hat=args.p_hat,
            n_test=args.n_test,
            q0=args.q0,
            m0=args.m0,
            q1=args.q1,
            m1=args.m1,
            calibration_design=args.calibration_design,
            alpha=args.alpha,
        )
        print(json.dumps(asdict(res), indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
