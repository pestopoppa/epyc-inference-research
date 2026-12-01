#!/usr/bin/env python3
"""EV-14a & EV-14b/14b' Per-Suite Resolution Band (MAD) & Three-State Gate Analyzer.

Implements:
1. Per-suite empirical MAD (``1.4826 * MAD``), sample SD, Wilson score SE floor,
   deterministic bootstrap SE floor & 95% CIs, and sample-size resolution
   thresholds (``score_scale_max / k_q``) over retained repeated evaluation runs.
2. Explicit sparsity accounting: suites with ``< 2`` repeats or sparse support
   fail honestly/explicitly with ``SupportStatus`` diagnostics instead of
   fabricating dispersion.
3. Three-state gate classification (``PASS`` / ``INCONCLUSIVE_BAND`` / ``FAIL``)
   modeling the **EV-14b'** structural asymmetry: the candidate is evaluated live
   with finite-sample noise and potential zero-fill/infra degradation, whereas the
   baseline is a pinned prior scalar never re-measured.
4. Read-only ``--analyze-disk`` over retained AutoPilot/EvalTower artifacts and
   deterministic ``--self-test`` CLI mode emitting hygiene-clean JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORCH_ROOT = WORKTREE_ROOT.parent / "epyc-orchestrator"
if not DEFAULT_ORCH_ROOT.is_dir():
    DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")

DEFAULT_JOURNAL_DIR = DEFAULT_ORCH_ROOT / "orchestration"
DEFAULT_STATE_PATH = DEFAULT_JOURNAL_DIR / "autopilot_state.json"
DEFAULT_CALIBRATION_JSONL = (
    WORKTREE_ROOT
    / "data"
    / "eval-tower-bands-2026-08-28"
    / "core_v2_band_ev14a_20260828.jsonl"
)
if not DEFAULT_CALIBRATION_JSONL.is_file():
    DEFAULT_CALIBRATION_JSONL = Path(
        "/workspace/repos/epyc-inference-research/data/eval-tower-bands-2026-08-28/core_v2_band_ev14a_20260828.jsonl"
    )

SCHEMA_VERSION = "epyc.ev14_resolution_band_gate.v1"

SCORE_SCALE_MAX = 3.0
MAD_CONSISTENCY = 1.4826
MAD_Z_THRESHOLD = 2.0
MAD_ZERO_MIN_DELTA = 0.2
PER_SUITE_REGRESSION_FLOOR = 0.1
PER_SUITE_BASELINE_HARD_MIN_N = 5
PER_SUITE_BINDING_MIN_COUNT = 5
RELIABILITY_FLOOR = 0.8
BOUNDARY_EPS = 1e-9
Z_95 = 1.959964

MIN_REPEATS_EMPIRICAL_SPREAD = 2
MIN_REPEATS_SUFFICIENT_BAND = 10

_LONG_DIGIT_RE = re.compile(r"(?<![0-9a-fA-F])[0-9]{12,19}(?![0-9a-fA-F])")
_VIDYA_BELIEF_RE = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)


class GateVerdict(str, Enum):
    """Three-state gate decision replacing binary pass/fail."""

    PASS = "PASS"
    INCONCLUSIVE_BAND = "INCONCLUSIVE_BAND"
    FAIL = "FAIL"


class SuiteSupportStatus(str, Enum):
    """Honest repeat-support classification for a suite's resolution band."""

    SUFFICIENT = "SUFFICIENT"
    SPARSE_LOW_REPEATS = "SPARSE_LOW_REPEATS"
    INSUFFICIENT_SINGLE_RUN = "INSUFFICIENT_SINGLE_RUN"
    NO_DATA = "NO_DATA"


@dataclass(frozen=True)
class SuiteResolutionBand:
    """Empirical MAD, Wilson/bootstrap SE floors, and resolution band for one suite."""

    suite: str
    n_runs: int
    support_status: SuiteSupportStatus
    sufficient_for_band: bool
    honest_sparsity_reason: str | None
    k_q_median: int | None
    k_q_min: int | None
    k_q_max: int | None
    mean: float
    median: float
    sample_std: float
    mad: float
    sigma_mad: float
    mad_collapsed: bool
    wilson_se_floor: float
    bootstrap_se_floor: float
    bootstrap_mean_ci_95: tuple[float, float]
    bootstrap_mad_ci_95: tuple[float, float]
    sample_size_threshold: float
    effective_sigma: float
    resolution_band_half_width: float
    score_scale_max: float


@dataclass(frozen=True)
class GateAsymmetryConfig:
    """Configuration for symmetric vs EV-14b' asymmetric gate evaluation."""

    asymmetric_mode: bool = True
    z_upper: float = MAD_Z_THRESHOLD
    z_lower: float = MAD_Z_THRESHOLD
    baseline_is_pinned_scalar: bool = True
    baseline_replicates: int = 1
    candidate_replicates: int = 1
    candidate_reliability: float = 1.0
    candidate_infra_failed_count: int = 0
    candidate_n: int | None = None
    baseline_n: int | None = None
    quality_measured: bool = True
    unlucky_draw_slack_sigmas: float = 0.25
    respect_sparse_baseline_guard: bool = True
    score_scale_max: float = SCORE_SCALE_MAX


@dataclass(frozen=True)
class GateBounds:
    """Resolved upper/lower decision bounds and asymmetry attribution."""

    asymmetric_mode: bool
    quantum_eff: float
    sigma_candidate_eff: float
    sigma_delta_eff: float
    pin_variance_inflation: float
    zero_fill_allowance: float
    unlucky_draw_allowance: float
    effective_reliability: float
    upper_bound: float
    lower_bound: float
    symmetric_reference_bound: float


@dataclass(frozen=True)
class SuiteGateDecision:
    """Three-state gate verdict for a single suite comparison."""

    suite: str
    verdict: GateVerdict
    delta: float
    bounds: GateBounds
    reasons: tuple[str, ...]
    sparse_baseline_advisory: bool
    would_false_fail_if_symmetric: bool
    recommended_action: str


@dataclass(frozen=True)
class AggregateGateDecision:
    """Rollup three-state decision across suites and aggregate quality."""

    verdict: GateVerdict
    aggregate_delta: float
    aggregate_bounds: GateBounds
    passing_suites: tuple[str, ...]
    inconclusive_suites: tuple[str, ...]
    failing_suites: tuple[str, ...]
    advisory_suites: tuple[str, ...]
    reasons: tuple[str, ...]
    recommended_action: str


def _r6(value: float) -> float:
    """Round finite floats to 6 decimal places for receipt hygiene."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float encountered: {value!r}")
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0.0 else rounded


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile for q in [0, 1]."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_mad(values: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(median, raw_mad, 1.4826 * raw_mad)`` for finite values."""
    if not values:
        raise ValueError("Cannot compute MAD of empty sequence")
    vals = [float(x) for x in values]
    if any(not math.isfinite(x) for x in vals):
        raise ValueError("Cannot compute MAD with non-finite values")
    med = float(statistics.median(vals))
    raw_mad = float(statistics.median(abs(x - med) for x in vals))
    return med, raw_mad, MAD_CONSISTENCY * raw_mad


def compute_wilson_se_floor(
    mean_score: float,
    k_q: int | None,
    *,
    score_scale_max: float = SCORE_SCALE_MAX,
    z: float = Z_95,
) -> float:
    """Compute Wilson-score standard error floor in quality units.

    Even when empirical MAD collapses (e.g. all repeats score 0.0 or 3.0),
    Wilson score uncertainty remains strictly positive for finite ``k_q``.
    """
    if k_q is None or k_q <= 0 or score_scale_max <= 0.0:
        return 0.0
    p_hat = max(0.0, min(1.0, float(mean_score) / float(score_scale_max)))
    n = float(k_q)
    denom = 1.0 + (z * z) / n
    radicand = (p_hat * (1.0 - p_hat) / n) + ((z * z) / (4.0 * n * n))
    wilson_se_p = math.sqrt(max(0.0, radicand)) / denom
    return float(score_scale_max) * wilson_se_p


def compute_bootstrap_floors(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic bootstrap SE floor and 95% CIs for mean and MAD."""
    vals = [float(x) for x in values]
    n = len(vals)
    if n == 0:
        raise ValueError("Cannot bootstrap empty sequence")
    if n == 1:
        v = _r6(vals[0])
        return {
            "bootstrap_se_floor": 0.0,
            "bootstrap_mean_ci_95": (v, v),
            "bootstrap_mad_ci_95": (0.0, 0.0),
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    boot_mads: list[float] = []
    for _ in range(max(1, n_boot)):
        draw = [vals[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(draw) / n)
        _, raw_mad, _ = compute_mad(draw)
        boot_mads.append(raw_mad)

    se_mean = float(statistics.stdev(boot_means)) if len(boot_means) >= 2 else 0.0
    boot_means.sort()
    boot_mads.sort()
    return {
        "bootstrap_se_floor": _r6(se_mean),
        "bootstrap_mean_ci_95": (
            _r6(_linear_quantile(boot_means, 0.025)),
            _r6(_linear_quantile(boot_means, 0.975)),
        ),
        "bootstrap_mad_ci_95": (
            _r6(_linear_quantile(boot_mads, 0.025)),
            _r6(_linear_quantile(boot_mads, 0.975)),
        ),
    }


def compute_sample_size_threshold(
    k_q: int | None,
    *,
    score_scale_max: float = SCORE_SCALE_MAX,
) -> float:
    """Single-flip resolution floor derived from suite question count ``k_q``."""
    if k_q is None or k_q <= 0:
        return MAD_ZERO_MIN_DELTA
    quantum = float(score_scale_max) / float(k_q)
    return max(PER_SUITE_REGRESSION_FLOOR, quantum)


def compute_suite_resolution_band(
    suite: str,
    scores: Sequence[float],
    question_counts: Sequence[int] = (),
    *,
    score_scale_max: float = SCORE_SCALE_MAX,
    z_band: float = MAD_Z_THRESHOLD,
    min_repeats_sufficient: int = MIN_REPEATS_SUFFICIENT_BAND,
    n_boot: int = 1000,
    seed: int = 42,
) -> SuiteResolutionBand:
    """Compute per-suite MAD, Wilson/bootstrap SE floors, and resolution band."""
    finite_scores = [float(x) for x in scores if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
    valid_counts = [int(c) for c in question_counts if isinstance(c, int) and not isinstance(c, bool) and c > 0]
    k_q_median = int(round(statistics.median(valid_counts))) if valid_counts else None
    k_q_min = min(valid_counts) if valid_counts else None
    k_q_max = max(valid_counts) if valid_counts else None
    sample_thresh = compute_sample_size_threshold(k_q_median, score_scale_max=score_scale_max)

    n_runs = len(finite_scores)
    if n_runs == 0:
        return SuiteResolutionBand(
            suite=suite,
            n_runs=0,
            support_status=SuiteSupportStatus.NO_DATA,
            sufficient_for_band=False,
            honest_sparsity_reason="zero_finite_observations",
            k_q_median=k_q_median,
            k_q_min=k_q_min,
            k_q_max=k_q_max,
            mean=0.0,
            median=0.0,
            sample_std=0.0,
            mad=0.0,
            sigma_mad=0.0,
            mad_collapsed=True,
            wilson_se_floor=0.0,
            bootstrap_se_floor=0.0,
            bootstrap_mean_ci_95=(0.0, 0.0),
            bootstrap_mad_ci_95=(0.0, 0.0),
            sample_size_threshold=_r6(sample_thresh),
            effective_sigma=0.0,
            resolution_band_half_width=_r6(sample_thresh),
            score_scale_max=_r6(score_scale_max),
        )

    mean_val = float(statistics.fmean(finite_scores))
    med_val, raw_mad, sigma_mad = compute_mad(finite_scores)
    sample_std = float(statistics.stdev(finite_scores)) if n_runs >= 2 else 0.0
    wilson_se = compute_wilson_se_floor(
        mean_val, k_q_median, score_scale_max=score_scale_max
    )
    suite_seed = seed + sum((idx + 1) * ord(ch) for idx, ch in enumerate(suite))
    boot = compute_bootstrap_floors(finite_scores, n_boot=n_boot, seed=suite_seed)
    boot_se = float(boot["bootstrap_se_floor"])

    if n_runs >= min_repeats_sufficient:
        support_status = SuiteSupportStatus.SUFFICIENT
        sufficient = True
        sparsity_reason = None
    elif n_runs >= MIN_REPEATS_EMPIRICAL_SPREAD:
        support_status = SuiteSupportStatus.SPARSE_LOW_REPEATS
        sufficient = False
        sparsity_reason = (
            f"only_{n_runs}_repeats_observed_below_sufficient_floor_{min_repeats_sufficient}"
        )
    else:
        support_status = SuiteSupportStatus.INSUFFICIENT_SINGLE_RUN
        sufficient = False
        sparsity_reason = "single_run_only_no_empirical_repeat_spread"

    effective_sigma = max(sigma_mad, sample_std, wilson_se, boot_se)
    band_hw = max(sample_thresh, float(z_band) * effective_sigma)

    return SuiteResolutionBand(
        suite=suite,
        n_runs=n_runs,
        support_status=support_status,
        sufficient_for_band=sufficient,
        honest_sparsity_reason=sparsity_reason,
        k_q_median=k_q_median,
        k_q_min=k_q_min,
        k_q_max=k_q_max,
        mean=_r6(mean_val),
        median=_r6(med_val),
        sample_std=_r6(sample_std),
        mad=_r6(raw_mad),
        sigma_mad=_r6(sigma_mad),
        mad_collapsed=(raw_mad == 0.0),
        wilson_se_floor=_r6(wilson_se),
        bootstrap_se_floor=_r6(boot_se),
        bootstrap_mean_ci_95=boot["bootstrap_mean_ci_95"],
        bootstrap_mad_ci_95=boot["bootstrap_mad_ci_95"],
        sample_size_threshold=_r6(sample_thresh),
        effective_sigma=_r6(effective_sigma),
        resolution_band_half_width=_r6(band_hw),
        score_scale_max=_r6(score_scale_max),
    )


def compute_gate_bounds(
    *,
    effective_sigma: float,
    sample_size_threshold: float,
    baseline_quality: float | None,
    config: GateAsymmetryConfig,
) -> GateBounds:
    """Compute upper/lower gate bounds under symmetric or EV-14b' asymmetric rules."""
    sigma = max(0.0, float(effective_sigma))
    quantum = max(0.0, float(sample_size_threshold))
    k_cand = max(1, int(config.candidate_replicates))
    m_base = max(1, int(config.baseline_replicates))

    quantum_eff = quantum / k_cand
    sigma_cand_eff = sigma / math.sqrt(k_cand)

    if config.asymmetric_mode and config.baseline_is_pinned_scalar:
        sigma_delta_eff = sigma * math.sqrt((1.0 / k_cand) + (1.0 / m_base))
    else:
        sigma_delta_eff = sigma_cand_eff
    pin_inflation = max(0.0, sigma_delta_eff - sigma_cand_eff)

    r_eff = max(0.0, min(1.0, float(config.candidate_reliability)))
    if (
        config.candidate_n is not None
        and config.candidate_n > 0
        and config.candidate_infra_failed_count > 0
    ):
        r_infra = max(
            0.0, 1.0 - float(config.candidate_infra_failed_count) / float(config.candidate_n)
        )
        r_eff = min(r_eff, r_infra)

    if config.asymmetric_mode and config.quality_measured and RELIABILITY_FLOOR <= r_eff < 1.0:
        anchor_q = (
            float(baseline_quality)
            if (baseline_quality is not None and math.isfinite(baseline_quality) and baseline_quality > 0.0)
            else float(config.score_scale_max)
        )
        zero_fill_allowance = (1.0 - r_eff) * anchor_q
    else:
        zero_fill_allowance = 0.0

    if (
        config.asymmetric_mode
        and config.baseline_is_pinned_scalar
        and k_cand == 1
        and m_base == 1
    ):
        unlucky_draw_allowance = max(0.0, float(config.unlucky_draw_slack_sigmas)) * sigma
    else:
        unlucky_draw_allowance = 0.0

    sym_ref = max(quantum_eff, float(config.z_lower) * sigma_cand_eff)
    upper_bound = max(quantum_eff, float(config.z_upper) * sigma_delta_eff)
    lower_bound = (
        max(quantum_eff, float(config.z_lower) * sigma_delta_eff)
        + zero_fill_allowance
        + unlucky_draw_allowance
    )

    return GateBounds(
        asymmetric_mode=bool(config.asymmetric_mode),
        quantum_eff=_r6(quantum_eff),
        sigma_candidate_eff=_r6(sigma_cand_eff),
        sigma_delta_eff=_r6(sigma_delta_eff),
        pin_variance_inflation=_r6(pin_inflation),
        zero_fill_allowance=_r6(zero_fill_allowance),
        unlucky_draw_allowance=_r6(unlucky_draw_allowance),
        effective_reliability=_r6(r_eff),
        upper_bound=_r6(upper_bound),
        lower_bound=_r6(lower_bound),
        symmetric_reference_bound=_r6(sym_ref),
    )


def decide_three_state_gate(
    *,
    suite: str,
    candidate_quality: float,
    baseline_quality: float | None,
    effective_sigma: float,
    sample_size_threshold: float,
    config: GateAsymmetryConfig | None = None,
) -> SuiteGateDecision:
    """Classify a candidate vs baseline delta into PASS / INCONCLUSIVE_BAND / FAIL."""
    cfg = config or GateAsymmetryConfig()
    bounds = compute_gate_bounds(
        effective_sigma=effective_sigma,
        sample_size_threshold=sample_size_threshold,
        baseline_quality=baseline_quality,
        config=cfg,
    )

    if not math.isfinite(candidate_quality) or (
        baseline_quality is not None and not math.isfinite(baseline_quality)
    ):
        return SuiteGateDecision(
            suite=suite,
            verdict=GateVerdict.FAIL,
            delta=0.0,
            bounds=bounds,
            reasons=("non_finite_quality",),
            sparse_baseline_advisory=False,
            would_false_fail_if_symmetric=False,
            recommended_action="revert",
        )

    if not cfg.quality_measured or bounds.effective_reliability < RELIABILITY_FLOOR:
        reason = (
            "quality_unmeasured"
            if not cfg.quality_measured
            else f"candidate_reliability_below_floor_{bounds.effective_reliability:.3f}"
        )
        return SuiteGateDecision(
            suite=suite,
            verdict=GateVerdict.INCONCLUSIVE_BAND,
            delta=0.0,
            bounds=bounds,
            reasons=(reason,),
            sparse_baseline_advisory=False,
            would_false_fail_if_symmetric=False,
            recommended_action="retry_unmeasured_or_infra_blocked",
        )

    if baseline_quality is None:
        return SuiteGateDecision(
            suite=suite,
            verdict=GateVerdict.INCONCLUSIVE_BAND,
            delta=0.0,
            bounds=bounds,
            reasons=("missing_baseline_reference",),
            sparse_baseline_advisory=False,
            would_false_fail_if_symmetric=False,
            recommended_action="hold_for_baseline_seed",
        )

    delta = float(candidate_quality) - float(baseline_quality)
    sparse_baseline = (
        cfg.baseline_n is not None
        and 0 < int(cfg.baseline_n) < PER_SUITE_BASELINE_HARD_MIN_N
    )
    would_sym_fail = delta < -(bounds.symmetric_reference_bound + BOUNDARY_EPS)

    if delta > bounds.upper_bound + BOUNDARY_EPS:
        reasons = ["exceeds_upper_resolution_band"]
        if bounds.zero_fill_allowance > 0.0:
            reasons.append("cleared_upper_band_despite_partial_reliability")
        return SuiteGateDecision(
            suite=suite,
            verdict=GateVerdict.PASS,
            delta=_r6(delta),
            bounds=bounds,
            reasons=tuple(reasons),
            sparse_baseline_advisory=sparse_baseline,
            would_false_fail_if_symmetric=False,
            recommended_action="accept",
        )

    if delta < -(bounds.lower_bound + BOUNDARY_EPS):
        if cfg.asymmetric_mode and cfg.respect_sparse_baseline_guard and sparse_baseline:
            return SuiteGateDecision(
                suite=suite,
                verdict=GateVerdict.INCONCLUSIVE_BAND,
                delta=_r6(delta),
                bounds=bounds,
                reasons=("sparse_baseline_below_hard_min_n_advisory_only",),
                sparse_baseline_advisory=True,
                would_false_fail_if_symmetric=would_sym_fail,
                recommended_action="hold_for_paired_replicate",
            )
        return SuiteGateDecision(
            suite=suite,
            verdict=GateVerdict.FAIL,
            delta=_r6(delta),
            bounds=bounds,
            reasons=("below_lower_resolution_band",),
            sparse_baseline_advisory=sparse_baseline,
            would_false_fail_if_symmetric=False,
            recommended_action="revert",
        )

    reasons_inc = ["within_resolution_band"]
    if delta > 0.0:
        reasons_inc.append("positive_sub_band_delta_not_promoted")
    elif delta < 0.0:
        reasons_inc.append("negative_sub_band_delta_not_reverted")
    if bounds.zero_fill_allowance > 0.0:
        reasons_inc.append("candidate_zero_fill_asymmetry_active")
    if bounds.unlucky_draw_allowance > 0.0:
        reasons_inc.append("pinned_scalar_single_draw_asymmetry_active")
    if cfg.asymmetric_mode and would_sym_fail:
        reasons_inc.append("ev14b_prime_prevented_symmetric_false_fail")

    return SuiteGateDecision(
        suite=suite,
        verdict=GateVerdict.INCONCLUSIVE_BAND,
        delta=_r6(delta),
        bounds=bounds,
        reasons=tuple(reasons_inc),
        sparse_baseline_advisory=sparse_baseline,
        would_false_fail_if_symmetric=bool(cfg.asymmetric_mode and would_sym_fail),
        recommended_action="hold_for_paired_replicate",
    )


def decide_aggregate_gate(
    *,
    aggregate_candidate_quality: float,
    aggregate_baseline_quality: float | None,
    aggregate_sigma: float,
    aggregate_threshold: float,
    suite_decisions: Sequence[SuiteGateDecision],
    config: GateAsymmetryConfig | None = None,
) -> AggregateGateDecision:
    """Fold per-suite decisions and aggregate quality delta into one verdict."""
    cfg = config or GateAsymmetryConfig()
    agg_bounds = compute_gate_bounds(
        effective_sigma=aggregate_sigma,
        sample_size_threshold=aggregate_threshold,
        baseline_quality=aggregate_baseline_quality,
        config=cfg,
    )

    failing = tuple(
        d.suite
        for d in suite_decisions
        if d.verdict == GateVerdict.FAIL and not d.sparse_baseline_advisory
    )
    inconclusive = tuple(
        d.suite for d in suite_decisions if d.verdict == GateVerdict.INCONCLUSIVE_BAND
    )
    passing = tuple(
        d.suite for d in suite_decisions if d.verdict == GateVerdict.PASS
    )
    advisory = tuple(d.suite for d in suite_decisions if d.sparse_baseline_advisory)

    if not cfg.quality_measured or agg_bounds.effective_reliability < RELIABILITY_FLOOR:
        return AggregateGateDecision(
            verdict=GateVerdict.INCONCLUSIVE_BAND,
            aggregate_delta=0.0,
            aggregate_bounds=agg_bounds,
            passing_suites=passing,
            inconclusive_suites=inconclusive,
            failing_suites=failing,
            advisory_suites=advisory,
            reasons=("aggregate_reliability_or_unmeasured_hold",),
            recommended_action="retry_unmeasured_or_infra_blocked",
        )

    if aggregate_baseline_quality is None:
        return AggregateGateDecision(
            verdict=GateVerdict.INCONCLUSIVE_BAND,
            aggregate_delta=0.0,
            aggregate_bounds=agg_bounds,
            passing_suites=passing,
            inconclusive_suites=inconclusive,
            failing_suites=failing,
            advisory_suites=advisory,
            reasons=("missing_aggregate_baseline",),
            recommended_action="hold_for_baseline_seed",
        )

    agg_delta = float(aggregate_candidate_quality) - float(aggregate_baseline_quality)
    if failing or agg_delta < -(agg_bounds.lower_bound + BOUNDARY_EPS):
        reasons_fail: list[str] = []
        if failing:
            reasons_fail.append(f"per_suite_fail:{len(failing)}")
        if agg_delta < -(agg_bounds.lower_bound + BOUNDARY_EPS):
            reasons_fail.append("aggregate_below_lower_resolution_band")
        return AggregateGateDecision(
            verdict=GateVerdict.FAIL,
            aggregate_delta=_r6(agg_delta),
            aggregate_bounds=agg_bounds,
            passing_suites=passing,
            inconclusive_suites=inconclusive,
            failing_suites=failing,
            advisory_suites=advisory,
            reasons=tuple(reasons_fail),
            recommended_action="revert",
        )

    if agg_delta > agg_bounds.upper_bound + BOUNDARY_EPS:
        return AggregateGateDecision(
            verdict=GateVerdict.PASS,
            aggregate_delta=_r6(agg_delta),
            aggregate_bounds=agg_bounds,
            passing_suites=passing,
            inconclusive_suites=inconclusive,
            failing_suites=failing,
            advisory_suites=advisory,
            reasons=("aggregate_exceeds_upper_resolution_band_no_suite_fail",),
            recommended_action="accept",
        )

    return AggregateGateDecision(
        verdict=GateVerdict.INCONCLUSIVE_BAND,
        aggregate_delta=_r6(agg_delta),
        aggregate_bounds=agg_bounds,
        passing_suites=passing,
        inconclusive_suites=inconclusive,
        failing_suites=failing,
        advisory_suites=advisory,
        reasons=("aggregate_within_resolution_band",),
        recommended_action="hold_for_paired_replicate",
    )


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_folded_journal_rows(journal_dir: Path) -> list[dict[str, Any]]:
    """Load and fold ``autopilot_journal*.jsonl`` shards by ``trial_id`` (read-only)."""
    if not journal_dir.is_dir():
        return []

    def batch_key(path: Path) -> tuple[int, str]:
        stem = path.stem
        if stem == "autopilot_journal":
            return (0, path.name)
        if stem.startswith("autopilot_journal_"):
            suffix = stem.removeprefix("autopilot_journal_")
            if suffix.isdigit():
                return (int(suffix), path.name)
        return (10**6, path.name)

    by_trial: dict[int, dict[str, Any]] = {}
    for shard in sorted(journal_dir.glob("autopilot_journal*.jsonl"), key=batch_key):
        for obj in _load_jsonl_rows(shard):
            tid = obj.get("trial_id")
            if tid is None or isinstance(tid, bool):
                continue
            try:
                tid_int = int(tid)
            except (TypeError, ValueError):
                continue
            by_trial[tid_int] = obj
    return [by_trial[tid] for tid in sorted(by_trial)]


def load_baseline_state(state_path: Path) -> dict[str, Any]:
    """Read pinned ``baseline_state`` from ``autopilot_state.json`` (read-only)."""
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    bs = raw.get("baseline_state")
    return dict(bs) if isinstance(bs, dict) else {}


def is_clean_t1_row(row: Mapping[str, Any]) -> bool:
    """Filter to clean tier-1 EvalTower rows with measured per-suite scores."""
    if row.get("tier") != 1:
        return False
    if row.get("bug_corrupted_by"):
        return False
    rel = row.get("reliability")
    if not isinstance(rel, (int, float)) or isinstance(rel, bool):
        return False
    if not math.isfinite(float(rel)) or float(rel) < RELIABILITY_FLOOR:
        return False
    ed = row.get("eval_details")
    psq = (ed.get("per_suite_quality") if isinstance(ed, Mapping) else None) or row.get(
        "per_suite_quality"
    )
    return isinstance(psq, Mapping) and len(psq) > 0


def extract_suite_series(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, list[int]], int]:
    """Extract per-suite score series and question-count series from rows."""
    scores: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, list[int]] = defaultdict(list)
    n_rows = 0
    for row in rows:
        n_rows += 1
        ed = row.get("eval_details")
        if isinstance(ed, Mapping):
            psq = ed.get("per_suite_quality") or row.get("per_suite_quality") or {}
            psc = (
                (ed.get("details") or {}).get("per_suite_counts")
                or row.get("per_suite_counts")
                or {}
            )
        else:
            psq = row.get("per_suite_quality") or {}
            psc = row.get("per_suite_counts") or {}
        if not isinstance(psq, Mapping):
            continue
        for suite, val in psq.items():
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                continue
            fval = float(val)
            if not math.isfinite(fval):
                continue
            scores[str(suite)].append(fval)
            if isinstance(psc, Mapping) and suite in psc:
                cnt = psc[suite]
                if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0:
                    counts[str(suite)].append(cnt)
    return dict(scores), dict(counts), n_rows


def analyze_suite_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    stratum_name: str,
    n_boot: int = 1000,
    seed: int = 42,
    min_repeats_sufficient: int = MIN_REPEATS_SUFFICIENT_BAND,
) -> dict[str, Any]:
    """Analyze a stratum of eval rows, honestly flagging sparse/single-run suites."""
    scores_map, counts_map, n_rows = extract_suite_series(rows)
    if n_rows == 0 or not scores_map:
        return {
            "stratum": stratum_name,
            "status": SuiteSupportStatus.NO_DATA.value,
            "n_rows": n_rows,
            "n_suites": 0,
            "n_sufficient_suites": 0,
            "n_sparse_suites": 0,
            "n_insufficient_single_run_suites": 0,
            "honest_status_note": "no_clean_per_suite_rows_found_on_disk",
            "suites": [],
        }

    bands: list[SuiteResolutionBand] = [
        compute_suite_resolution_band(
            suite,
            scores_map[suite],
            counts_map.get(suite, ()),
            min_repeats_sufficient=min_repeats_sufficient,
            n_boot=n_boot,
            seed=seed,
        )
        for suite in sorted(scores_map)
    ]

    sufficient = [b for b in bands if b.support_status == SuiteSupportStatus.SUFFICIENT]
    sparse = [b for b in bands if b.support_status == SuiteSupportStatus.SPARSE_LOW_REPEATS]
    single = [b for b in bands if b.support_status == SuiteSupportStatus.INSUFFICIENT_SINGLE_RUN]

    if sufficient and not sparse and not single:
        status = SuiteSupportStatus.SUFFICIENT.value
    elif sufficient or sparse:
        status = SuiteSupportStatus.SPARSE_LOW_REPEATS.value
    else:
        status = SuiteSupportStatus.INSUFFICIENT_SINGLE_RUN.value

    return {
        "stratum": stratum_name,
        "status": status,
        "n_rows": n_rows,
        "n_suites": len(bands),
        "n_sufficient_suites": len(sufficient),
        "n_sparse_suites": len(sparse),
        "n_insufficient_single_run_suites": len(single),
        "sufficient_suites": [b.suite for b in sufficient],
        "sparse_suites": [b.suite for b in sparse],
        "insufficient_single_run_suites": [b.suite for b in single],
        "mad_collapsed_suites": [b.suite for b in bands if b.mad_collapsed],
        "suites": [
            {
                **asdict(b),
                "support_status": b.support_status.value,
            }
            for b in bands
        ],
    }


def _to_json_dict(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, tuple):
        return [_to_json_dict(x) for x in obj]
    if isinstance(obj, list):
        return [_to_json_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_dict(v) for k, v in obj.items()}
    return obj


def validate_receipt_hygiene(payload: Any) -> list[str]:
    """Verify zero /tmp/, zero 12-19 digit tokens, zero Vidya belief tags, finite floats <=6dp."""
    errors: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                errors.append(f"{path}: non-finite float")
            elif abs(node - round(node, 6)) > 1e-12:
                errors.append(f"{path}: float exceeds 6 decimal places ({node})")
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]")

    walk(payload, "$")
    serialized = json.dumps(_to_json_dict(payload), sort_keys=True)
    if "/tmp/" in serialized:
        errors.append("contains forbidden '/tmp/' substring")
    long_nums = _LONG_DIGIT_RE.findall(serialized)
    if long_nums:
        errors.append(f"contains 12-19 digit token(s): {long_nums[:5]}")
    if _VIDYA_BELIEF_RE.search(serialized):
        errors.append("contains forbidden Vidya belief tag")
    return errors


def analyze_disk_artifacts(
    *,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    state_path: Path = DEFAULT_STATE_PATH,
    calibration_jsonl: Path = DEFAULT_CALIBRATION_JSONL,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Scan retained disk eval logs/journals and evaluate EV-14a/14b/14b' gate behavior."""
    journal_rows = load_folded_journal_rows(journal_dir)
    clean_t1 = [r for r in journal_rows if is_clean_t1_row(r)]
    unchanged_seed_n50 = [
        r
        for r in clean_t1
        if r.get("action_type") == "seed_batch"
        and 1058 <= int(r.get("trial_id") or 0) <= 1436
        and ((r.get("eval_details") or {}).get("details") or {}).get("core_id")
        == "legacy_pool_seed_42_n50"
        and (r.get("config_snapshot") or {}).get("n_questions") == 50
    ]
    all_seed_batch = [r for r in clean_t1 if r.get("action_type") == "seed_batch"]
    cal_rows = _load_jsonl_rows(calibration_jsonl)
    baseline_state = load_baseline_state(state_path)

    strata = {
        "unchanged_seed_batch_n50": analyze_suite_rows(
            unchanged_seed_n50,
            stratum_name="unchanged_seed_batch_n50",
            n_boot=n_boot,
            seed=seed,
        ),
        "all_clean_seed_batch": analyze_suite_rows(
            all_seed_batch,
            stratum_name="all_clean_seed_batch",
            n_boot=n_boot,
            seed=seed,
        ),
        "calibration_2026_08_28": analyze_suite_rows(
            cal_rows,
            stratum_name="calibration_2026_08_28",
            n_boot=n_boot,
            seed=seed,
        ),
    }

    t1_base_psq = (baseline_state.get("per_suite_quality_by_tier") or {}).get("1") or {}
    t1_base_psc = (baseline_state.get("per_suite_counts_by_tier") or {}).get("1") or {}
    sb50_by_suite = {s["suite"]: s for s in strata["unchanged_seed_batch_n50"]["suites"]}

    pinned_gate_audits: list[dict[str, Any]] = []
    for suite in sorted(set(sb50_by_suite) & set(t1_base_psq)):
        band_info = sb50_by_suite[suite]
        base_q = float(t1_base_psq[suite])
        cand_q = float(band_info["median"])
        base_n = t1_base_psc.get(suite)
        cand_n = band_info["k_q_median"]

        sym_dec = decide_three_state_gate(
            suite=suite,
            candidate_quality=cand_q,
            baseline_quality=base_q,
            effective_sigma=float(band_info["effective_sigma"]),
            sample_size_threshold=float(band_info["sample_size_threshold"]),
            config=GateAsymmetryConfig(
                asymmetric_mode=False,
                baseline_is_pinned_scalar=False,
                candidate_reliability=0.90,
                baseline_n=base_n,
                candidate_n=cand_n,
            ),
        )
        asym_dec = decide_three_state_gate(
            suite=suite,
            candidate_quality=cand_q,
            baseline_quality=base_q,
            effective_sigma=float(band_info["effective_sigma"]),
            sample_size_threshold=float(band_info["sample_size_threshold"]),
            config=GateAsymmetryConfig(
                asymmetric_mode=True,
                baseline_is_pinned_scalar=True,
                candidate_reliability=0.90,
                baseline_n=base_n,
                candidate_n=cand_n,
            ),
        )
        pinned_gate_audits.append(
            {
                "suite": suite,
                "candidate_median": _r6(cand_q),
                "pinned_baseline": _r6(base_q),
                "baseline_n": base_n,
                "candidate_n": cand_n,
                "delta": asym_dec.delta,
                "symmetric_verdict_at_r0_90": sym_dec.verdict.value,
                "asymmetric_ev14b_prime_verdict_at_r0_90": asym_dec.verdict.value,
                "upper_bound": asym_dec.bounds.upper_bound,
                "lower_bound": asym_dec.bounds.lower_bound,
                "would_false_fail_if_symmetric": asym_dec.would_false_fail_if_symmetric,
                "sparse_baseline_advisory": asym_dec.sparse_baseline_advisory,
            }
        )

    sources_present = any(
        [
            len(journal_rows) > 0,
            len(cal_rows) > 0,
            len(t1_base_psq) > 0,
        ]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "analyze_disk",
        "sources_present": sources_present,
        "source_counts": {
            "folded_journal_rows": len(journal_rows),
            "clean_t1_rows": len(clean_t1),
            "unchanged_seed_batch_n50_rows": len(unchanged_seed_n50),
            "all_clean_seed_batch_rows": len(all_seed_batch),
            "calibration_2026_08_28_rows": len(cal_rows),
            "pinned_t1_baseline_suites": len(t1_base_psq),
        },
        "calibration_2026_08_28_honest_status": strata["calibration_2026_08_28"]["status"],
        "strata": strata,
        "pinned_t1_asymmetry_comparison_at_r0_90": pinned_gate_audits,
    }


def run_self_test() -> dict[str, Any]:
    """Run deterministic offline self-test and return hygiene-verified summary."""
    # 1. Collapsed MAD suite (2-question quantum = 1.5)
    collapsed_band = compute_suite_resolution_band(
        "agentic", [3.0] * 8 + [1.5] * 2, [2] * 10, n_boot=300, seed=7
    )
    assert collapsed_band.mad == 0.0
    assert collapsed_band.mad_collapsed is True
    assert collapsed_band.wilson_se_floor > 0.0
    assert collapsed_band.effective_sigma > 0.0
    assert collapsed_band.resolution_band_half_width >= 1.5

    # 2. Symmetric vs EV-14b' asymmetric boundary proof (zero-fill r=0.88)
    sym = decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=1.0,
        baseline_quality=2.1,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=GateAsymmetryConfig(
            asymmetric_mode=False,
            baseline_is_pinned_scalar=False,
            candidate_reliability=0.88,
            baseline_n=10,
        ),
    )
    asym = decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=1.0,
        baseline_quality=2.1,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=GateAsymmetryConfig(
            asymmetric_mode=True,
            baseline_is_pinned_scalar=True,
            candidate_reliability=0.88,
            baseline_n=10,
        ),
    )
    assert sym.verdict == GateVerdict.FAIL
    assert asym.verdict == GateVerdict.INCONCLUSIVE_BAND
    assert asym.would_false_fail_if_symmetric is True

    # 3. Clear PASS and Clear FAIL
    clear_pass = decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=3.0,
        baseline_quality=1.4,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=GateAsymmetryConfig(baseline_n=10),
    )
    clear_fail = decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=0.1,
        baseline_quality=2.5,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=GateAsymmetryConfig(baseline_n=10),
    )
    assert clear_pass.verdict == GateVerdict.PASS
    assert clear_fail.verdict == GateVerdict.FAIL

    # 4. Sparse single-run honesty
    single = compute_suite_resolution_band("sparse_suite", [1.5], [2], n_boot=100, seed=7)
    assert single.support_status == SuiteSupportStatus.INSUFFICIENT_SINGLE_RUN
    assert single.sufficient_for_band is False

    payload = {
        "schema_version": SCHEMA_VERSION,
        "mode": "self_test",
        "verdict": "PASS",
        "checks": {
            "mad_collapse_protected": collapsed_band.mad_collapsed and collapsed_band.wilson_se_floor > 0.0,
            "symmetric_false_fail_reproduced": sym.verdict.value,
            "asymmetric_ev14b_prime_verdict": asym.verdict.value,
            "clear_pass_verdict": clear_pass.verdict.value,
            "clear_fail_verdict": clear_fail.verdict.value,
            "single_run_honest_status": single.support_status.value,
        },
        "collapsed_band_sample": {
            **asdict(collapsed_band),
            "support_status": collapsed_band.support_status.value,
        },
        "asymmetric_vs_symmetric_delta_neg_1_1": {
            "symmetric_lower_bound": sym.bounds.lower_bound,
            "asymmetric_upper_bound": asym.bounds.upper_bound,
            "asymmetric_lower_bound": asym.bounds.lower_bound,
            "zero_fill_allowance": asym.bounds.zero_fill_allowance,
            "pin_variance_inflation": asym.bounds.pin_variance_inflation,
            "unlucky_draw_allowance": asym.bounds.unlucky_draw_allowance,
        },
    }
    hygiene = validate_receipt_hygiene(payload)
    assert hygiene == [], f"Hygiene check failed: {hygiene}"
    payload["hygiene_violations"] = 0
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline self-test.")
    parser.add_argument(
        "--analyze-disk",
        action="store_true",
        help="Scan retained eval logs/journals on disk (read-only).",
    )
    parser.add_argument("--journal-dir", type=Path, default=DEFAULT_JOURNAL_DIR)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--calibration-jsonl", type=Path, default=DEFAULT_CALIBRATION_JSONL)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, help="Optional path to write JSON output.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.self_test and not args.analyze_disk:
        args.self_test = True

    output: dict[str, Any] = {}
    if args.self_test and args.analyze_disk:
        st = run_self_test()
        dk = analyze_disk_artifacts(
            journal_dir=args.journal_dir,
            state_path=args.state_path,
            calibration_jsonl=args.calibration_jsonl,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        output = {
            "schema_version": SCHEMA_VERSION,
            "self_test": st,
            "disk_analysis": dk,
        }
    elif args.analyze_disk:
        output = analyze_disk_artifacts(
            journal_dir=args.journal_dir,
            state_path=args.state_path,
            calibration_jsonl=args.calibration_jsonl,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    else:
        output = run_self_test()

    clean_obj = _to_json_dict(output)
    hygiene = validate_receipt_hygiene(clean_obj)
    if hygiene:
        raise SystemExit(f"Receipt hygiene violation: {'; '.join(hygiene)}")

    serialized = json.dumps(clean_obj, indent=2, sort_keys=False) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)

    if args.analyze_disk:
        disk_section = clean_obj.get("disk_analysis", clean_obj)
        if not disk_section.get("sources_present", False):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
