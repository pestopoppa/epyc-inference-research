#!/usr/bin/env python3
"""EV-14a & EV-14b offline per-suite resolution band and asymmetric three-state gate analysis.

Reads retained EvalTower / AutoPilot journal shards and calibration logs (read-only),
computes per-suite empirical MAD, scaled MAD, IQR, bootstrap 95% CIs, and quantization-aware
minimum detectable effects (separating sufficient-repeat suites from sparse suites), models
the EV-14b / EV-14b' live-candidate vs pinned-baseline asymmetry (including one-sided
candidate zero-fill / partial reliability truncation), implements a three-state gate verdict
(CLEAR_PASS / IN_RESOLUTION_BAND_INCONCLUSIVE / CLEAR_REGRESSION), calibrates false-alarm
vs missed-regression curves, and emits the EV-14b decision package + durable JSON receipt.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RESEARCH_ROOT = Path(__file__).resolve().parents[2]
ORCH_ROOT = RESEARCH_ROOT.parent / "epyc-orchestrator"

DEFAULT_JOURNAL_DIR = ORCH_ROOT / "orchestration"
DEFAULT_STATE_PATH = ORCH_ROOT / "orchestration" / "autopilot_state.json"
DEFAULT_CALIBRATION_JSONL = (
    RESEARCH_ROOT
    / "data"
    / "eval-tower-bands-2026-08-28"
    / "core_v2_band_ev14a_20260828.jsonl"
)
DEFAULT_RECEIPT_PATH = (
    RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "EV-14A-14B-RESOLUTION-BAND.json"
)

# Constants mirrored from epyc-orchestrator scripts/autopilot/safety_gate.py
# and scripts/autopilot/self_criticism.py for offline audit parity.
SCORE_SCALE_MAX = 3.0
MAD_CONSISTENCY = 1.4826
MAD_Z_THRESHOLD = 2.0
MAD_HISTORY_DEPTH = 10
MAD_MIN_SAMPLES = 3
MAD_ZERO_MIN_DELTA = 0.2
PER_SUITE_REGRESSION = -0.1
PER_SUITE_BINDING_MIN_COUNT = 5
PER_SUITE_BASELINE_HARD_MIN_N = 5
PER_SUITE_LOW_SUPPORT_CATASTROPHIC_DROP = 2.5
PER_SUITE_EPS = 1e-9
RELIABILITY_FLOOR = 0.8
SELF_CRITICISM_MIN_DELTA = 0.02

# Repeat sufficiency policy for EV-14a suite reporting.
MIN_REPEATS_FOR_BAND = 2
MIN_REPEATS_SUFFICIENT = 10

# Normal quantiles for two-sided alpha=0.05 and power=0.80.
Z_ALPHA_95 = 1.959963984540054
Z_BETA_80 = 0.8416212335729143
Z_MDE_80_95 = Z_ALPHA_95 + Z_BETA_80  # ~2.801585


class ThreeStateVerdict(str, Enum):
    """Three-state gate verdict closing the EV-14b binary-gate gap."""

    CLEAR_PASS = "CLEAR_PASS"
    IN_RESOLUTION_BAND_INCONCLUSIVE = "IN_RESOLUTION_BAND_INCONCLUSIVE"
    CLEAR_REGRESSION = "CLEAR_REGRESSION"


class InconclusivePolicy(str, Enum):
    """EV-14b policy options for IN_RESOLUTION_BAND_INCONCLUSIVE."""

    BLOCK_PROMOTION_AND_REVERT = "BLOCK_PROMOTION_AND_REVERT"
    HOLD_FOR_PAIRED_REPLICATE = "HOLD_FOR_PAIRED_REPLICATE"
    SOFT_WARN_ALLOW = "SOFT_WARN_ALLOW"


@dataclass(frozen=True)
class SuiteResolutionStats:
    """Empirical dispersion and resolution band statistics for one suite."""

    suite: str
    stratum: str
    n_runs: int
    repeat_tier: str
    sufficient_repeats: bool
    k_q_median: int | None
    k_q_min: int | None
    k_q_max: int | None
    single_flip_quantum: float | None
    mean: float
    median: float
    std: float
    mad: float
    sigma_mad: float
    iqr: float
    empirical_min: float
    empirical_max: float
    empirical_range: float
    mad_collapsed: bool
    effective_sigma: float
    resolution_band_half_width: float
    mde_80pct_power: float
    mean_ci_95: tuple[float, float]
    mad_ci_95: tuple[float, float]
    iqr_ci_95: tuple[float, float]
    mde_ci_95: tuple[float, float]


@dataclass(frozen=True)
class AsymmetryParameters:
    """Parameters capturing EV-14b / EV-14b' live-candidate vs pinned-baseline asymmetry."""

    z_upper: float = MAD_Z_THRESHOLD
    z_lower: float = MAD_Z_THRESHOLD
    baseline_replicates: int = 1
    candidate_replicates: int = 1
    baseline_is_pinned_scalar: bool = True
    candidate_reliability: float = 1.0
    baseline_quality: float | None = None
    baseline_n: int | None = None
    candidate_n: int | None = None
    quality_measured: bool = True
    respect_sparse_baseline_guard: bool = True


@dataclass(frozen=True)
class AsymmetricBand:
    """Asymmetric lower/upper resolution bounds for a single suite comparison."""

    single_flip_quantum: float
    sigma_candidate_eff: float
    sigma_delta_eff: float
    zero_fill_allowance: float
    pin_variance_inflation: float
    upper_bound: float
    lower_bound: float


@dataclass(frozen=True)
class SuiteGateDecision:
    """Three-state gate decision for one suite under EV-14b/14b'."""

    suite: str
    verdict: ThreeStateVerdict
    delta: float
    band: AsymmetricBand
    reasons: tuple[str, ...]
    sparse_baseline_advisory: bool = False
    zero_fill_exposed: bool = False
    recommended_action: str = "accept"


@dataclass(frozen=True)
class AggregateGateDecision:
    """Aggregate multi-suite three-state gate rollup."""

    verdict: ThreeStateVerdict
    aggregate_delta: float
    aggregate_band: AsymmetricBand
    regressing_suites: tuple[str, ...]
    inconclusive_suites: tuple[str, ...]
    passing_suites: tuple[str, ...]
    advisory_suites: tuple[str, ...]
    reasons: tuple[str, ...]
    recommended_action: str


def existing_instrument_audit() -> dict[str, Any]:
    """Structured audit of existing EV-14a/14b instruments in the workspace."""
    return {
        "calibration_runner": {
            "repo": "epyc-orchestrator",
            "path": "scripts/autopilot/core_v2_calibrate.py",
            "contract": (
                "Runs repeated T1 passes at fixed n and seed into standalone JSONL rows "
                "(schema_version=1, event_type='core_v2_calibration') preserving per_suite_quality, "
                "per_suite_counts, quality_measured, and infra_failed_count."
            ),
        },
        "band_projection_adapter": {
            "repo": "epyc-root",
            "path": "scripts/vidya/adapters/eval_tower_band.py",
            "contract": (
                "build_band_artifact emits one self-hashed .band.json per suite via "
                "retained_spread_unchanged_config (min/max/median/width), failing closed on "
                "<2 scored repeats, non-identical k, quality_measured=False, or reference_moved=True."
            ),
        },
        "safety_gate_mad_and_quantum": {
            "repo": "epyc-orchestrator",
            "path": "scripts/autopilot/safety_gate.py",
            "constants": {
                "MAD_HISTORY_DEPTH": MAD_HISTORY_DEPTH,
                "MAD_MIN_SAMPLES": MAD_MIN_SAMPLES,
                "MAD_Z_THRESHOLD": MAD_Z_THRESHOLD,
                "MAD_CONSISTENCY": MAD_CONSISTENCY,
                "MAD_ZERO_MIN_DELTA": MAD_ZERO_MIN_DELTA,
                "PER_SUITE_REGRESSION": PER_SUITE_REGRESSION,
                "PER_SUITE_BINDING_MIN_COUNT": PER_SUITE_BINDING_MIN_COUNT,
                "PER_SUITE_BASELINE_HARD_MIN_N": PER_SUITE_BASELINE_HARD_MIN_N,
                "RELIABILITY_FLOOR": RELIABILITY_FLOOR,
            },
            "identified_gaps": [
                "mad_noise_leg runs ONLY when improved=True (quality > baseline_q), never blocks, and never inspects negative deltas.",
                "When discrete suite quantization collapses MAD to 0, MAD_ZERO_MIN_DELTA=0.2 ignores actual per-suite 3/k_q quanta (0.60-1.50 on T1 core).",
                "per_suite_regression_threshold uses analytic -max(0.1, 3/n_res, 3/n_base) with binary pass/fail; no third inconclusive state exists.",
                "Candidate is evaluated live once while baseline is a pinned prior scalar (EV-14b' variance + zero-fill asymmetry unmodeled).",
            ],
        },
        "self_criticism_third_state": {
            "repo": "epyc-orchestrator",
            "path": "scripts/autopilot/self_criticism.py",
            "constant": {"SELF_CRITICISM_MIN_DELTA": SELF_CRITICISM_MIN_DELTA},
            "identified_gap": (
                "generate_self_criticism computes keep_or_revert='unchanged' inside "
                "max(0.02, 3.0/n) on aggregate n, but only stores narrative text and "
                "never feeds a third inconclusive state back into SafetyGate or baseline ratchet."
            ),
        },
        "retained_2026_08_28_calibration_attempt": {
            "repo": "epyc-inference-research",
            "path": "data/eval-tower-bands-2026-08-28/core_v2_band_ev14a_20260828.jsonl",
            "status": "1_of_3_repeats_completed_17_infra_failed_band_refused",
            "n_repeats_completed": 1,
            "requested_n": 300,
        },
    }


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated quantile for q in [0, 1]."""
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
    """Return (median, raw_mad, normal_consistent_sigma_mad)."""
    if not values:
        raise ValueError("Cannot compute MAD of empty sequence")
    med = float(statistics.median(values))
    raw_mad = float(statistics.median(abs(float(x) - med) for x in values))
    return med, raw_mad, MAD_CONSISTENCY * raw_mad


def compute_iqr(values: Sequence[float]) -> float:
    """Return interquartile range Q75 - Q25 via linear quantile interpolation."""
    if not values:
        raise ValueError("Cannot compute IQR of empty sequence")
    s = sorted(float(x) for x in values)
    return float(_linear_quantile(s, 0.75) - _linear_quantile(s, 0.25))


def _mde_from_values(
    values: Sequence[float],
    single_flip_quantum: float | None,
    z_alpha: float = Z_ALPHA_95,
    z_beta: float = Z_BETA_80,
) -> float:
    n = len(values)
    sd = float(statistics.stdev(values)) if n >= 2 else 0.0
    _, _, sigma_mad = compute_mad(values)
    sigma_eff = max(sd, sigma_mad)
    quantum = single_flip_quantum if single_flip_quantum is not None else 0.0
    return max(quantum, (z_alpha + z_beta) * sigma_eff)


def bootstrap_suite_cis(
    values: Sequence[float],
    single_flip_quantum: float | None,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    z_alpha: float = Z_ALPHA_95,
    z_beta: float = Z_BETA_80,
) -> dict[str, tuple[float, float]]:
    """Deterministic percentile bootstrap 95% CIs for mean, MAD, IQR, and MDE."""
    if not values:
        raise ValueError("Cannot bootstrap empty sequence")
    n = len(values)
    vals = [float(x) for x in values]
    if n == 1:
        vr = round(vals[0], 6)
        mde = round(
            _mde_from_values(vals, single_flip_quantum, z_alpha=z_alpha, z_beta=z_beta),
            6,
        )
        return {
            "mean_ci_95": (vr, vr),
            "mad_ci_95": (0.0, 0.0),
            "iqr_ci_95": (0.0, 0.0),
            "mde_ci_95": (mde, mde),
        }

    rng = random.Random(seed)
    means: list[float] = []
    mads: list[float] = []
    iqrs: list[float] = []
    mdes: list[float] = []
    quantum = single_flip_quantum if single_flip_quantum is not None else 0.0

    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.asarray(vals, dtype=np.float64)
        np_rng = np.random.default_rng(seed)
        idx = np_rng.integers(0, n, size=(n_boot, n))
        samples = arr[idx]
        b_means = samples.mean(axis=1)
        b_meds = np.median(samples, axis=1, keepdims=True)
        b_mads = np.median(np.abs(samples - b_meds), axis=1)
        b_sigma_mad = MAD_CONSISTENCY * b_mads
        b_iqrs = np.quantile(samples, 0.75, axis=1) - np.quantile(samples, 0.25, axis=1)
        b_sds = samples.std(axis=1, ddof=1)
        b_sigma_eff = np.maximum(b_sds, b_sigma_mad)
        b_mdes = np.maximum(quantum, (z_alpha + z_beta) * b_sigma_eff)

        def np_pct_ci(vec: Any) -> tuple[float, float]:
            lo, hi = np.quantile(vec, [0.025, 0.975])
            return (round(float(lo), 6), round(float(hi), 6))

        return {
            "mean_ci_95": np_pct_ci(b_means),
            "mad_ci_95": np_pct_ci(b_mads),
            "iqr_ci_95": np_pct_ci(b_iqrs),
            "mde_ci_95": np_pct_ci(b_mdes),
        }
    except ImportError:
        for _ in range(n_boot):
            sample = [vals[rng.randrange(n)] for _ in range(n)]
            means.append(sum(sample) / n)
            _, raw_mad, sigma_mad = compute_mad(sample)
            mads.append(raw_mad)
            iqrs.append(compute_iqr(sample))
            sd = statistics.stdev(sample)
            sigma_eff = max(sd, sigma_mad)
            mdes.append(max(quantum, (z_alpha + z_beta) * sigma_eff))

        def pct_ci(xs: list[float]) -> tuple[float, float]:
            xs.sort()
            return (
                round(_linear_quantile(xs, 0.025), 6),
                round(_linear_quantile(xs, 0.975), 6),
            )

        return {
            "mean_ci_95": pct_ci(means),
            "mad_ci_95": pct_ci(mads),
            "iqr_ci_95": pct_ci(iqrs),
            "mde_ci_95": pct_ci(mdes),
        }


def summarize_suite_resolution(
    suite: str,
    scores: Sequence[float],
    question_counts: Sequence[int] = (),
    *,
    stratum: str = "custom",
    min_repeats_sufficient: int = MIN_REPEATS_SUFFICIENT,
    n_boot: int = 2000,
    seed: int = 42,
    z_band: float = MAD_Z_THRESHOLD,
) -> SuiteResolutionStats:
    """Compute full EV-14a dispersion & resolution band stats for one suite."""
    vals = [float(x) for x in scores if math.isfinite(float(x))]
    if not vals:
        raise ValueError(f"Suite {suite!r} has no finite scores")

    n_runs = len(vals)
    valid_counts = [int(c) for c in question_counts if int(c) > 0]
    k_q_median = int(round(statistics.median(valid_counts))) if valid_counts else None
    k_q_min = min(valid_counts) if valid_counts else None
    k_q_max = max(valid_counts) if valid_counts else None
    quantum = (SCORE_SCALE_MAX / k_q_median) if (k_q_median and k_q_median > 0) else None

    mean = float(statistics.fmean(vals))
    med, mad, sigma_mad = compute_mad(vals)
    iqr = compute_iqr(vals)
    sd = float(statistics.stdev(vals)) if n_runs >= 2 else 0.0
    emp_min = min(vals)
    emp_max = max(vals)
    emp_range = emp_max - emp_min

    # Discrete 0-3 scoring on small k_q frequently yields MAD == 0 even when std > 0.
    # Use max(sigma_mad, std) so effective_sigma does not collapse silently to zero.
    effective_sigma = max(sigma_mad, sd)
    quantum_floor = quantum if quantum is not None else 0.0
    band_half_width = max(quantum_floor, z_band * effective_sigma, z_band * sigma_mad)
    mde_80 = max(quantum_floor, Z_MDE_80_95 * effective_sigma)

    # Mix suite name deterministically into seed so per-suite bootstrap is order-independent.
    suite_seed = seed + sum((idx + 1) * ord(ch) for idx, ch in enumerate(suite))
    cis = bootstrap_suite_cis(
        vals,
        quantum,
        n_boot=n_boot,
        seed=suite_seed,
    )

    if n_runs >= min_repeats_sufficient:
        repeat_tier = "sufficient_repeats"
    elif n_runs >= MIN_REPEATS_FOR_BAND:
        repeat_tier = "sparse_repeats"
    else:
        repeat_tier = "single_run_no_spread"

    return SuiteResolutionStats(
        suite=suite,
        stratum=stratum,
        n_runs=n_runs,
        repeat_tier=repeat_tier,
        sufficient_repeats=n_runs >= min_repeats_sufficient,
        k_q_median=k_q_median,
        k_q_min=k_q_min,
        k_q_max=k_q_max,
        single_flip_quantum=round(quantum, 6) if quantum is not None else None,
        mean=round(mean, 6),
        median=round(med, 6),
        std=round(sd, 6),
        mad=round(mad, 6),
        sigma_mad=round(sigma_mad, 6),
        iqr=round(iqr, 6),
        empirical_min=round(emp_min, 6),
        empirical_max=round(emp_max, 6),
        empirical_range=round(emp_range, 6),
        mad_collapsed=(mad == 0.0),
        effective_sigma=round(effective_sigma, 6),
        resolution_band_half_width=round(band_half_width, 6),
        mde_80pct_power=round(mde_80, 6),
        mean_ci_95=cis["mean_ci_95"],
        mad_ci_95=cis["mad_ci_95"],
        iqr_ci_95=cis["iqr_ci_95"],
        mde_ci_95=cis["mde_ci_95"],
    )


def compute_asymmetric_band(
    *,
    effective_sigma: float,
    single_flip_quantum: float,
    params: AsymmetryParameters,
) -> AsymmetricBand:
    """Compute asymmetric EV-14b / EV-14b' upper & lower resolution bounds.

    Upper bound (to certify CLEAR_PASS improvement):
      scales with candidate replicates K (1/sqrt(K)) and discrete quantum (quantum/K).
    Lower bound (to certify CLEAR_REGRESSION):
      accounts for (a) pinned-scalar baseline variance inflation sqrt(sigma^2/K + sigma^2/m_base)
      when baseline is a pinned prior scalar rather than paired, and (b) one-sided candidate
      zero-fill / partial reliability truncation allowance when RELIABILITY_FLOOR <= r < 1.0.
    """
    k_cand = max(1, int(params.candidate_replicates))
    m_base = max(1, int(params.baseline_replicates))
    sigma = max(0.0, float(effective_sigma))
    quantum = max(0.0, float(single_flip_quantum))

    quantum_eff = quantum / k_cand
    sigma_cand_eff = sigma / math.sqrt(k_cand)

    if params.baseline_is_pinned_scalar:
        sigma_delta_eff = sigma * math.sqrt((1.0 / k_cand) + (1.0 / m_base))
    else:
        sigma_delta_eff = sigma_cand_eff

    pin_inflation = sigma_delta_eff - sigma_cand_eff

    # Candidate-side zero-fill / partial reliability degradation allowance:
    # Only the live candidate can be zero-filled while passing RELIABILITY_FLOOR=0.80.
    r_cand = max(0.0, min(1.0, float(params.candidate_reliability)))
    if params.quality_measured and RELIABILITY_FLOOR <= r_cand < 1.0:
        anchor_q = (
            float(params.baseline_quality)
            if params.baseline_quality is not None and params.baseline_quality > 0.0
            else SCORE_SCALE_MAX
        )
        zero_fill_allowance = (1.0 - r_cand) * anchor_q
    else:
        zero_fill_allowance = 0.0

    upper_bound = max(quantum_eff, float(params.z_upper) * sigma_delta_eff)
    lower_bound = max(quantum_eff, float(params.z_lower) * sigma_delta_eff) + zero_fill_allowance

    return AsymmetricBand(
        single_flip_quantum=round(quantum_eff, 6),
        sigma_candidate_eff=round(sigma_cand_eff, 6),
        sigma_delta_eff=round(sigma_delta_eff, 6),
        zero_fill_allowance=round(zero_fill_allowance, 6),
        pin_variance_inflation=round(pin_inflation, 6),
        upper_bound=round(upper_bound, 6),
        lower_bound=round(lower_bound, 6),
    )


def evaluate_three_state_gate(
    *,
    suite: str,
    candidate_quality: float,
    baseline_quality: float | None,
    effective_sigma: float,
    single_flip_quantum: float,
    params: AsymmetryParameters | None = None,
) -> SuiteGateDecision:
    """Evaluate a single suite comparison under the EV-14b / EV-14b' three-state gate."""
    cfg = params or AsymmetryParameters(baseline_quality=baseline_quality)
    if cfg.baseline_quality is None and baseline_quality is not None:
        cfg = AsymmetryParameters(
            z_upper=cfg.z_upper,
            z_lower=cfg.z_lower,
            baseline_replicates=cfg.baseline_replicates,
            candidate_replicates=cfg.candidate_replicates,
            baseline_is_pinned_scalar=cfg.baseline_is_pinned_scalar,
            candidate_reliability=cfg.candidate_reliability,
            baseline_quality=baseline_quality,
            baseline_n=cfg.baseline_n,
            candidate_n=cfg.candidate_n,
            quality_measured=cfg.quality_measured,
            respect_sparse_baseline_guard=cfg.respect_sparse_baseline_guard,
        )

    band = compute_asymmetric_band(
        effective_sigma=effective_sigma,
        single_flip_quantum=single_flip_quantum,
        params=cfg,
    )

    if not math.isfinite(candidate_quality) or (
        baseline_quality is not None and not math.isfinite(baseline_quality)
    ):
        return SuiteGateDecision(
            suite=suite,
            verdict=ThreeStateVerdict.CLEAR_REGRESSION,
            delta=0.0,
            band=band,
            reasons=("non_finite_quality",),
            recommended_action="revert",
        )

    if not cfg.quality_measured or cfg.candidate_reliability < RELIABILITY_FLOOR:
        reason = (
            "quality_unmeasured"
            if not cfg.quality_measured
            else f"candidate_reliability_below_floor:{cfg.candidate_reliability:.3f}"
        )
        return SuiteGateDecision(
            suite=suite,
            verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
            delta=0.0,
            band=band,
            reasons=(reason,),
            zero_fill_exposed=True,
            recommended_action="retry_unmeasured_or_infra_blocked",
        )

    if baseline_quality is None:
        return SuiteGateDecision(
            suite=suite,
            verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
            delta=0.0,
            band=band,
            reasons=("missing_baseline_reference",),
            recommended_action="hold_for_baseline_seed",
        )

    delta = float(candidate_quality) - float(baseline_quality)
    zero_fill_exposed = band.zero_fill_allowance > 0.0
    sparse_baseline = (
        cfg.baseline_n is not None
        and 0 < int(cfg.baseline_n) < PER_SUITE_BASELINE_HARD_MIN_N
    )

    if delta > band.upper_bound + PER_SUITE_EPS:
        reasons = ["exceeds_upper_resolution_band"]
        if zero_fill_exposed:
            reasons.append("candidate_partial_reliability_cleared_upper_band")
        return SuiteGateDecision(
            suite=suite,
            verdict=ThreeStateVerdict.CLEAR_PASS,
            delta=round(delta, 6),
            band=band,
            reasons=tuple(reasons),
            sparse_baseline_advisory=sparse_baseline,
            zero_fill_exposed=zero_fill_exposed,
            recommended_action="accept",
        )

    if delta < -(band.lower_bound + PER_SUITE_EPS):
        if sparse_baseline and cfg.respect_sparse_baseline_guard:
            return SuiteGateDecision(
                suite=suite,
                verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
                delta=round(delta, 6),
                band=band,
                reasons=("sparse_baseline_below_hard_min_n_advisory_only",),
                sparse_baseline_advisory=True,
                zero_fill_exposed=zero_fill_exposed,
                recommended_action="hold_for_paired_replicate",
            )
        return SuiteGateDecision(
            suite=suite,
            verdict=ThreeStateVerdict.CLEAR_REGRESSION,
            delta=round(delta, 6),
            band=band,
            reasons=("below_asymmetric_lower_resolution_band",),
            sparse_baseline_advisory=sparse_baseline,
            zero_fill_exposed=zero_fill_exposed,
            recommended_action="revert",
        )

    reasons_inc = ["within_asymmetric_resolution_band"]
    if delta > 0.0:
        reasons_inc.append("positive_sub_band_delta_not_promoted")
    elif delta < 0.0:
        reasons_inc.append("negative_sub_band_delta_not_reverted")
    if zero_fill_exposed:
        reasons_inc.append("candidate_zero_fill_asymmetry_active")
    return SuiteGateDecision(
        suite=suite,
        verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
        delta=round(delta, 6),
        band=band,
        reasons=tuple(reasons_inc),
        sparse_baseline_advisory=sparse_baseline,
        zero_fill_exposed=zero_fill_exposed,
        recommended_action="hold_for_paired_replicate",
    )


def evaluate_aggregate_three_state_gate(
    *,
    aggregate_candidate_quality: float,
    aggregate_baseline_quality: float | None,
    aggregate_sigma: float,
    aggregate_quantum: float,
    suite_decisions: Sequence[SuiteGateDecision],
    params: AsymmetryParameters | None = None,
) -> AggregateGateDecision:
    """Fold per-suite and aggregate three-state decisions into a single gate verdict."""
    cfg = params or AsymmetryParameters(baseline_quality=aggregate_baseline_quality)
    agg_band = compute_asymmetric_band(
        effective_sigma=aggregate_sigma,
        single_flip_quantum=aggregate_quantum,
        params=cfg,
    )

    regressing = tuple(
        d.suite
        for d in suite_decisions
        if d.verdict == ThreeStateVerdict.CLEAR_REGRESSION and not d.sparse_baseline_advisory
    )
    inconclusive = tuple(
        d.suite
        for d in suite_decisions
        if d.verdict == ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE
    )
    passing = tuple(
        d.suite for d in suite_decisions if d.verdict == ThreeStateVerdict.CLEAR_PASS
    )
    advisory = tuple(d.suite for d in suite_decisions if d.sparse_baseline_advisory)

    if not cfg.quality_measured or cfg.candidate_reliability < RELIABILITY_FLOOR:
        return AggregateGateDecision(
            verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
            aggregate_delta=0.0,
            aggregate_band=agg_band,
            regressing_suites=regressing,
            inconclusive_suites=inconclusive,
            passing_suites=passing,
            advisory_suites=advisory,
            reasons=("aggregate_reliability_or_unmeasured_gate",),
            recommended_action="retry_unmeasured_or_infra_blocked",
        )

    if aggregate_baseline_quality is None:
        return AggregateGateDecision(
            verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
            aggregate_delta=0.0,
            aggregate_band=agg_band,
            regressing_suites=regressing,
            inconclusive_suites=inconclusive,
            passing_suites=passing,
            advisory_suites=advisory,
            reasons=("missing_aggregate_baseline",),
            recommended_action="hold_for_baseline_seed",
        )

    agg_delta = float(aggregate_candidate_quality) - float(aggregate_baseline_quality)

    if regressing or agg_delta < -(agg_band.lower_bound + PER_SUITE_EPS):
        reasons_reg = []
        if regressing:
            reasons_reg.append(f"per_suite_clear_regression:{len(regressing)}")
        if agg_delta < -(agg_band.lower_bound + PER_SUITE_EPS):
            reasons_reg.append("aggregate_below_asymmetric_lower_band")
        return AggregateGateDecision(
            verdict=ThreeStateVerdict.CLEAR_REGRESSION,
            aggregate_delta=round(agg_delta, 6),
            aggregate_band=agg_band,
            regressing_suites=regressing,
            inconclusive_suites=inconclusive,
            passing_suites=passing,
            advisory_suites=advisory,
            reasons=tuple(reasons_reg),
            recommended_action="revert",
        )

    if agg_delta > agg_band.upper_bound + PER_SUITE_EPS:
        return AggregateGateDecision(
            verdict=ThreeStateVerdict.CLEAR_PASS,
            aggregate_delta=round(agg_delta, 6),
            aggregate_band=agg_band,
            regressing_suites=regressing,
            inconclusive_suites=inconclusive,
            passing_suites=passing,
            advisory_suites=advisory,
            reasons=("aggregate_exceeds_upper_resolution_band_no_suite_regression",),
            recommended_action="accept_and_eligible_for_ratchet",
        )

    return AggregateGateDecision(
        verdict=ThreeStateVerdict.IN_RESOLUTION_BAND_INCONCLUSIVE,
        aggregate_delta=round(agg_delta, 6),
        aggregate_band=agg_band,
        regressing_suites=regressing,
        inconclusive_suites=inconclusive,
        passing_suites=passing,
        advisory_suites=advisory,
        reasons=("aggregate_within_asymmetric_resolution_band",),
        recommended_action="hold_for_paired_replicate",
    )


def _fold_journal_rows(raw_rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return latest non-null-trial_id journal rows (read-only)."""
    by_trial: dict[int, dict[str, Any]] = {}
    for row in raw_rows:
        tid = row.get("trial_id")
        if tid is None or isinstance(tid, bool):
            continue
        try:
            tid_int = int(tid)
        except (TypeError, ValueError):
            continue
        by_trial[tid_int] = dict(row)
    return [by_trial[tid] for tid in sorted(by_trial)]


def load_journal_rows(journal_dir: Path = DEFAULT_JOURNAL_DIR) -> list[dict[str, Any]]:
    """Load and fold autopilot_journal*.jsonl shards in numeric batch order."""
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

    shards = sorted(journal_dir.glob("autopilot_journal*.jsonl"), key=batch_key)
    raw_rows: list[dict[str, Any]] = []
    for shard in shards:
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    raw_rows.append(obj)
    return _fold_journal_rows(raw_rows)


def load_calibration_rows(jsonl_path: Path = DEFAULT_CALIBRATION_JSONL) -> list[dict[str, Any]]:
    """Load standalone core_v2_calibrate.py JSONL rows."""
    if not jsonl_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_baseline_state(state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    """Read pinned baseline_state from autopilot_state.json (read-only)."""
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    bs = data.get("baseline_state")
    return dict(bs) if isinstance(bs, dict) else {}


def is_clean_t1_trial(
    row: Mapping[str, Any], *, min_reliability: float = RELIABILITY_FLOOR
) -> bool:
    """Filter to clean T1 EvalTower trials with valid per_suite_quality."""
    if row.get("tier") != 1:
        return False
    if row.get("bug_corrupted_by"):
        return False
    rel = row.get("reliability")
    if rel is None or not math.isfinite(float(rel)) or float(rel) < min_reliability:
        return False
    ed = row.get("eval_details")
    if not isinstance(ed, Mapping) or not ed.get("per_suite_quality"):
        return False
    return True


def extract_suite_observations(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, list[int]], int]:
    """Extract per-suite scores and question counts from EvalTower journal rows."""
    scores_by_suite: dict[str, list[float]] = defaultdict(list)
    counts_by_suite: dict[str, list[int]] = defaultdict(list)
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
        for suite, val in psq.items():
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                scores_by_suite[str(suite)].append(fval)
                if suite in psc:
                    try:
                        cnt = int(psc[suite])
                    except (TypeError, ValueError):
                        cnt = 0
                    if cnt > 0:
                        counts_by_suite[str(suite)].append(cnt)
    return dict(scores_by_suite), dict(counts_by_suite), n_rows


def analyze_stratum(
    rows: Iterable[Mapping[str, Any]],
    *,
    stratum: str,
    min_repeats_sufficient: int = MIN_REPEATS_SUFFICIENT,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-suite resolution band summary for one trial stratum."""
    scores_by_suite, counts_by_suite, n_rows = extract_suite_observations(rows)
    suites: list[SuiteResolutionStats] = []
    for suite in sorted(scores_by_suite):
        suites.append(
            summarize_suite_resolution(
                suite,
                scores_by_suite[suite],
                counts_by_suite.get(suite, ()),
                stratum=stratum,
                min_repeats_sufficient=min_repeats_sufficient,
                n_boot=n_boot,
                seed=seed,
            )
        )
    sufficient = [s for s in suites if s.sufficient_repeats]
    sparse = [s for s in suites if not s.sufficient_repeats]
    return {
        "stratum": stratum,
        "n_trials": n_rows,
        "n_suites": len(suites),
        "n_sufficient_repeat_suites": len(sufficient),
        "n_sparse_suites": len(sparse),
        "sufficient_repeat_suites": [s.suite for s in sufficient],
        "sparse_suites": [s.suite for s in sparse],
        "mad_collapsed_suites": [s.suite for s in suites if s.mad_collapsed],
        "suites": [asdict(s) for s in suites],
    }


def calibrate_false_alarm_vs_missed_regression(
    *,
    k_q: int = 5,
    true_p: float = 2.0 / 3.0,
    degrade_prob: float = 0.25,
    degrade_rel_range: tuple[float, float] = (0.85, 0.96),
    z_grid: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0),
    replicate_counts: Sequence[int] = (1, 2, 3),
    regression_effects: Sequence[float] = (-0.25, -0.50, -0.75, -1.00, -1.50),
    n_mc: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate EV-14b' asymmetric sampling + zero-fill truncation across z and K.

    Models discrete 0-3 Binomial scoring on `k_q` questions per suite (`score = 3 * X / k_q`),
    comparing:
      - `symmetric_3state`: ignores pinned-baseline variance and candidate zero-fill;
      - `asymmetric_ev14b_pinned`: accounts for pinned single-run baseline variance + zero-fill;
      - `paired_replicate_ev14b`: Option B paired replicate (`m_base = K`, `k_cand = K`).
    """
    rng = random.Random(seed)
    sigma_binomial = SCORE_SCALE_MAX * math.sqrt(true_p * (1.0 - true_p) / k_q)
    quantum = SCORE_SCALE_MAX / k_q

    def draw_score(p_correct: float, *, allow_zero_fill: bool) -> tuple[float, float]:
        hits = sum(1 for _ in range(k_q) if rng.random() < p_correct)
        rel = 1.0
        if allow_zero_fill and rng.random() < degrade_prob:
            rel = rng.uniform(degrade_rel_range[0], degrade_rel_range[1])
            kept_hits = sum(1 for _ in range(hits) if rng.random() < rel)
            hits = kept_hits
        return (SCORE_SCALE_MAX * hits / k_q), rel

    def simulate_arm_delta(
        true_delta: float, k_rep: int, m_base: int
    ) -> list[tuple[float, float, float]]:
        p_cand = max(0.0, min(1.0, true_p + true_delta / SCORE_SCALE_MAX))
        out: list[tuple[float, float, float]] = []
        for _ in range(n_mc):
            base_scores = [draw_score(true_p, allow_zero_fill=False)[0] for _ in range(m_base)]
            cand_scores: list[float] = []
            cand_rels: list[float] = []
            for _rep in range(k_rep):
                cq, rel = draw_score(p_cand, allow_zero_fill=True)
                cand_scores.append(cq)
                cand_rels.append(rel)
            out.append(
                (sum(cand_scores) / k_rep, sum(base_scores) / m_base, sum(cand_rels) / k_rep)
            )
        return out

    # Legacy binary gate baseline (k=1): PER_SUITE_REGRESSION = -max(0.1, 3/k_q)
    legacy_threshold = -max(abs(PER_SUITE_REGRESSION), quantum)
    null_k1 = simulate_arm_delta(0.0, 1, 1)
    legacy_far_revert = sum(
        1 for cq, bq, _ in null_k1 if (cq - bq) < legacy_threshold - PER_SUITE_EPS
    ) / n_mc
    legacy_false_positive_keep = sum(
        1 for cq, bq, _ in null_k1 if (cq - bq) > MAD_ZERO_MIN_DELTA
    ) / n_mc
    legacy_mrr: dict[str, float] = {}
    for eff in regression_effects:
        trials_eff = simulate_arm_delta(eff, 1, 1)
        missed = sum(
            1 for cq, bq, _ in trials_eff if (cq - bq) >= legacy_threshold - PER_SUITE_EPS
        ) / n_mc
        legacy_mrr[f"{eff:+.2f}"] = round(missed, 4)

    curves: list[dict[str, Any]] = []
    mode_specs = (
        ("symmetric_3state", False, False),
        ("asymmetric_ev14b_pinned", True, False),
        ("paired_replicate_ev14b", True, True),
    )
    for k_rep in replicate_counts:
        for mode, pinned, paired_base in mode_specs:
            if paired_base and k_rep == 1:
                continue
            m_base = k_rep if paired_base else 1
            null_trials = simulate_arm_delta(0.0, k_rep, m_base)
            reg_trial_map = {
                eff: simulate_arm_delta(eff, k_rep, m_base) for eff in regression_effects
            }
            for z in z_grid:
                fa_revert = 0
                fa_promote = 0
                inc_null = 0
                for cq, bq, rel in null_trials:
                    params = AsymmetryParameters(
                        z_upper=z,
                        z_lower=z,
                        baseline_replicates=m_base,
                        candidate_replicates=k_rep,
                        baseline_is_pinned_scalar=pinned,
                        candidate_reliability=rel if pinned else 1.0,
                        baseline_quality=bq,
                    )
                    dec = evaluate_three_state_gate(
                        suite="calibrated_t1_suite",
                        candidate_quality=cq,
                        baseline_quality=bq,
                        effective_sigma=sigma_binomial,
                        single_flip_quantum=quantum,
                        params=params,
                    )
                    if dec.verdict == ThreeStateVerdict.CLEAR_REGRESSION:
                        fa_revert += 1
                    elif dec.verdict == ThreeStateVerdict.CLEAR_PASS:
                        fa_promote += 1
                    else:
                        inc_null += 1

                mrr_by_eff: dict[str, float] = {}
                for eff, trials_eff in reg_trial_map.items():
                    missed = 0
                    for cq, bq, rel in trials_eff:
                        params = AsymmetryParameters(
                            z_upper=z,
                            z_lower=z,
                            baseline_replicates=m_base,
                            candidate_replicates=k_rep,
                            baseline_is_pinned_scalar=pinned,
                            candidate_reliability=rel if pinned else 1.0,
                            baseline_quality=bq,
                        )
                        dec = evaluate_three_state_gate(
                            suite="calibrated_t1_suite",
                            candidate_quality=cq,
                            baseline_quality=bq,
                            effective_sigma=sigma_binomial,
                            single_flip_quantum=quantum,
                            params=params,
                        )
                        if dec.verdict != ThreeStateVerdict.CLEAR_REGRESSION:
                            missed += 1
                    mrr_by_eff[f"{eff:+.2f}"] = round(missed / n_mc, 4)

                curves.append(
                    {
                        "mode": mode,
                        "candidate_replicates": k_rep,
                        "baseline_replicates": m_base,
                        "z_threshold": z,
                        "null_false_alarm_revert_rate": round(fa_revert / n_mc, 4),
                        "null_false_promotion_rate": round(fa_promote / n_mc, 4),
                        "null_inconclusive_rate": round(inc_null / n_mc, 4),
                        "missed_regression_rate_by_delta": mrr_by_eff,
                    }
                )

    return {
        "simulation_params": {
            "k_q": k_q,
            "true_p": round(true_p, 4),
            "sigma_binomial": round(sigma_binomial, 4),
            "single_flip_quantum": round(quantum, 4),
            "degrade_prob": degrade_prob,
            "degrade_rel_range": list(degrade_rel_range),
            "n_mc": n_mc,
            "seed": seed,
        },
        "legacy_binary_gate": {
            "regression_threshold": round(legacy_threshold, 4),
            "positive_mad_zero_min_delta": MAD_ZERO_MIN_DELTA,
            "null_false_alarm_revert_rate": round(legacy_far_revert, 4),
            "null_false_promotion_rate": round(legacy_false_positive_keep, 4),
            "missed_regression_rate_by_delta": legacy_mrr,
        },
        "curves": curves,
    }


def build_ev14b_decision_package(calibration: Mapping[str, Any]) -> dict[str, Any]:
    """Build the EV-14b / EV-14b' decision package from calibrated operating points."""
    curves = calibration["curves"]

    def find_point(mode: str, k_rep: int, z: float) -> dict[str, Any]:
        for row in curves:
            if (
                row["mode"] == mode
                and row["candidate_replicates"] == k_rep
                and row["z_threshold"] == z
            ):
                return row
        raise KeyError((mode, k_rep, z))

    asym_k1_z2 = find_point("asymmetric_ev14b_pinned", 1, 2.0)
    paired_k2_z2 = find_point("paired_replicate_ev14b", 2, 2.0)
    paired_k3_z2 = find_point("paired_replicate_ev14b", 3, 2.0)
    sym_k1_z2 = find_point("symmetric_3state", 1, 2.0)
    legacy = calibration["legacy_binary_gate"]

    return {
        "question": (
            "Should IN_RESOLUTION_BAND_INCONCLUSIVE block promotion/revert, hold for a paired "
            "replicate, or only soft-warn — accounting for the EV-14b' candidate/baseline asymmetry?"
        ),
        "recommended_option": InconclusivePolicy.HOLD_FOR_PAIRED_REPLICATE.value,
        "rationale": (
            "At K=1 live candidate vs pinned scalar baseline, symmetric z=2.0 ignores both pinned "
            f"baseline variance and candidate zero-fill, causing {sym_k1_z2['null_false_alarm_revert_rate']:.1%} "
            f"null false-alarm reverts and {sym_k1_z2['null_false_promotion_rate']:.1%} false promotions, "
            f"while legacy MAD_ZERO_MIN_DELTA=0.2 lets {legacy['null_false_promotion_rate']:.1%} of null "
            "noise trials falsely clear positive filtering. Asymmetric EV-14b' bounds cut K=1 null "
            f"false-alarm reverts to {asym_k1_z2['null_false_alarm_revert_rate']:.1%} and false promotions "
            f"to {asym_k1_z2['null_false_promotion_rate']:.1%}, while holding inconclusive trials for a "
            f"paired replicate (K=2..3) cuts false promotions to "
            f"{paired_k2_z2['null_false_promotion_rate']:.1%} and lowers missed regression at delta=-1.00 "
            f"from {asym_k1_z2['missed_regression_rate_by_delta']['-1.00']:.1%} (K=1 pinned) to "
            f"{paired_k2_z2['missed_regression_rate_by_delta']['-1.00']:.1%} (K=2 paired) and "
            f"{paired_k3_z2['missed_regression_rate_by_delta']['-1.00']:.1%} (K=3 paired) without rollback thrash."
        ),
        "options": [
            {
                "option": InconclusivePolicy.BLOCK_PROMOTION_AND_REVERT.value,
                "label": "Option A: Hard-block promotion AND revert on IN_RESOLUTION_BAND_INCONCLUSIVE",
                "behavior": (
                    "Any delta inside [-lower_bound, +upper_bound] fails the gate and triggers rollback."
                ),
                "calibrated_metrics": {
                    "effective_null_revert_rate_k1_z2": round(
                        asym_k1_z2["null_false_alarm_revert_rate"]
                        + asym_k1_z2["null_inconclusive_rate"],
                        4,
                    ),
                    "null_false_promotion_rate_k1_z2": asym_k1_z2["null_false_promotion_rate"],
                },
                "pros": [
                    "Zero sub-band noise promotion into baseline or Pareto archive.",
                    "Zero missed regressions since inconclusive trials are also reverted.",
                ],
                "cons": [
                    f"Reverts ~{asym_k1_z2['null_inconclusive_rate']:.1%} of true-null candidates on K=1 low-k_q suites.",
                    "Reproduces the 2026-06-06 / 2026-07-16 rollback-thrash deadlock.",
                ],
            },
            {
                "option": InconclusivePolicy.HOLD_FOR_PAIRED_REPLICATE.value,
                "label": "Option B (Recommended): Block promotion/ratchet, do NOT revert; hold for paired replicate",
                "behavior": (
                    "Sub-band delta records as IN_RESOLUTION_BAND_INCONCLUSIVE: never ratchets baseline "
                    "or memory (closing EV-14b), never hard-reverts on first draw (closing EV-14b'), "
                    "and requests K>=2 paired replicate before final keep/revert."
                ),
                "calibrated_metrics": {
                    "k1_pinned_null_false_alarm_revert_rate": asym_k1_z2["null_false_alarm_revert_rate"],
                    "k1_pinned_null_false_promotion_rate": asym_k1_z2["null_false_promotion_rate"],
                    "k2_paired_null_false_alarm_revert_rate": paired_k2_z2["null_false_alarm_revert_rate"],
                    "k2_paired_null_false_promotion_rate": paired_k2_z2["null_false_promotion_rate"],
                    "k2_paired_missed_regression_at_neg_1_00": paired_k2_z2["missed_regression_rate_by_delta"]["-1.00"],
                    "k3_paired_missed_regression_at_neg_1_00": paired_k3_z2["missed_regression_rate_by_delta"]["-1.00"],
                },
                "pros": [
                    "Eliminates sub-band positive noise promotion (no baseline ratchet on noise).",
                    "Protects live candidates from one-sided zero-fill / unlucky-draw rollback thrash.",
                    "Targeted K=2..3 paired replicate cost paid ONLY when a candidate lands in the inconclusive band.",
                ],
                "cons": [
                    "Requires bounded paired replicate budget when a candidate lands in the inconclusive band.",
                    "Needs explicit tie-break rule if still inconclusive after max replicates (fail-closed: reject without rollback penalty).",
                ],
            },
            {
                "option": InconclusivePolicy.SOFT_WARN_ALLOW.value,
                "label": "Option C: Soft-warn only (log warning, allow trial & keep eligible)",
                "behavior": (
                    "Emits advisory warning like mad_noise_leg without blocking promotion or holding."
                ),
                "calibrated_metrics": {
                    "legacy_null_false_alarm_revert_rate": legacy["null_false_alarm_revert_rate"],
                    "legacy_null_false_promotion_rate": legacy["null_false_promotion_rate"],
                    "legacy_missed_regression_at_neg_0_50": legacy["missed_regression_rate_by_delta"]["-0.50"],
                },
                "pros": [
                    "Zero added evaluation wall-time; zero risk of promotion deadlock.",
                ],
                "cons": [
                    "Fails EV-14b: sub-band noise still counts as improvement and ratchets baseline.",
                    "Allows slow negative drift inside the noisy tail across consecutive updates.",
                ],
            },
        ],
    }


def _git_head_sha(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _validate_receipt_hygiene(payload: Any) -> list[str]:
    """Ensure receipt JSON has zero /tmp/ strings and zero 12-19 digit numeric strings."""
    text = json.dumps(payload, sort_keys=True)
    problems: list[str] = []
    if "/tmp/" in text:
        problems.append("receipt contains forbidden '/tmp/' substring")
    long_nums = re.findall(r"(?<![0-9])[0-9]{12,19}(?![0-9])", text)
    if long_nums:
        problems.append(f"receipt contains 12-19 digit numeric token(s): {long_nums[:5]}")
    return problems


def build_full_analysis(
    *,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    state_path: Path = DEFAULT_STATE_PATH,
    calibration_jsonl: Path = DEFAULT_CALIBRATION_JSONL,
    n_boot: int = 2000,
    n_mc: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full offline EV-14a & EV-14b analysis over retained workspace logs."""
    journal_rows = load_journal_rows(journal_dir)
    clean_t1 = [row for row in journal_rows if is_clean_t1_trial(row)]

    unchanged_seed_n50 = [
        row
        for row in clean_t1
        if row.get("action_type") == "seed_batch"
        and 1058 <= int(row.get("trial_id") or 0) <= 1436
        and ((row.get("eval_details") or {}).get("details") or {}).get("core_id")
        == "legacy_pool_seed_42_n50"
        and (row.get("config_snapshot") or {}).get("n_questions") == 50
    ]
    all_clean_seed_batch = [
        row for row in clean_t1 if row.get("action_type") == "seed_batch"
    ]

    cal_rows = load_calibration_rows(calibration_jsonl)
    baseline_state = load_baseline_state(state_path)

    strata = {
        "unchanged_seed_batch_n50": analyze_stratum(
            unchanged_seed_n50,
            stratum="unchanged_seed_batch_n50",
            n_boot=n_boot,
            seed=seed,
        ),
        "all_clean_seed_batch": analyze_stratum(
            all_clean_seed_batch,
            stratum="all_clean_seed_batch",
            n_boot=n_boot,
            seed=seed,
        ),
        "all_clean_t1_trials": analyze_stratum(
            clean_t1,
            stratum="all_clean_t1_trials",
            n_boot=n_boot,
            seed=seed,
        ),
        "calibration_2026_08_28_single_repeat": analyze_stratum(
            cal_rows,
            stratum="calibration_2026_08_28_single_repeat",
            n_boot=n_boot,
            seed=seed,
        ),
    }

    # Derive representative calibration parameters from real retained T1 core (k_q=5 median)
    calibration_curves = calibrate_false_alarm_vs_missed_regression(
        k_q=5,
        true_p=2.0 / 3.0,
        degrade_prob=0.25,
        degrade_rel_range=(0.85, 0.96),
        n_mc=n_mc,
        seed=seed,
    )
    decision_package = build_ev14b_decision_package(calibration_curves)

    # Demonstrate real-data three-state gate evaluation on baseline_state tier-1 pin
    t1_base_psq = (baseline_state.get("per_suite_quality_by_tier") or {}).get("1") or {}
    t1_base_psc = (baseline_state.get("per_suite_counts_by_tier") or {}).get("1") or {}
    sb50_map = {s["suite"]: s for s in strata["unchanged_seed_batch_n50"]["suites"]}
    sample_suite_checks: list[dict[str, Any]] = []
    for suite in ("hotpotqa", "general", "tool_use", "agentic"):
        if suite in sb50_map and suite in t1_base_psq:
            st = sb50_map[suite]
            base_q = float(t1_base_psq[suite])
            cand_q = float(st["median"])
            dec = evaluate_three_state_gate(
                suite=suite,
                candidate_quality=cand_q,
                baseline_quality=base_q,
                effective_sigma=float(st["effective_sigma"]),
                single_flip_quantum=float(st["single_flip_quantum"] or 0.1),
                params=AsymmetryParameters(
                    candidate_reliability=0.92,
                    baseline_quality=base_q,
                    baseline_n=t1_base_psc.get(suite),
                    candidate_n=st["k_q_median"],
                ),
            )
            sample_suite_checks.append(
                {
                    "suite": suite,
                    "candidate_median": round(cand_q, 6),
                    "pinned_baseline_t1": round(base_q, 6),
                    "baseline_n": t1_base_psc.get(suite),
                    "verdict": dec.verdict.value,
                    "delta": dec.delta,
                    "upper_bound": dec.band.upper_bound,
                    "lower_bound": dec.band.lower_bound,
                    "sparse_baseline_advisory": dec.sparse_baseline_advisory,
                    "reasons": list(dec.reasons),
                }
            )

    receipt = {
        "receipt_schema": "epyc.c26_campaign_receipt.v1",
        "receipt_id": "EV-14A-14B-RESOLUTION-BAND",
        "handoff_source": "handoffs/active/eval-tower-program.md:116-160",
        "task_class": "non-inference",
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "gpu_or_cpu_inference_executed": False,
        "canonical_repo": "epyc-inference-research",
        "base_head_sha": _git_head_sha(RESEARCH_ROOT),
        "orchestrator_head_sha": _git_head_sha(ORCH_ROOT),
        "committed": False,
        "existing_instruments_audited": existing_instrument_audit(),
        "log_sources": {
            "autopilot_journal_dir": "repos/epyc-orchestrator/orchestration",
            "total_folded_journal_rows": len(journal_rows),
            "clean_t1_rows": len(clean_t1),
            "unchanged_seed_batch_n50_rows": len(unchanged_seed_n50),
            "all_clean_seed_batch_rows": len(all_clean_seed_batch),
            "calibration_2026_08_28_rows": len(cal_rows),
            "baseline_state_tiers": sorted((baseline_state.get("baselines_by_tier") or {}).keys()),
        },
        "ev14a_strata": strata,
        "ev14b_calibrated_curves": calibration_curves,
        "ev14b_decision_package": decision_package,
        "pinned_t1_sample_three_state_checks": sample_suite_checks,
        "scope_boundaries_respected": {
            "epyc_orchestrator_untouched": True,
            "handoff_indices_untouched": True,
            "scripts_coordination_untouched": True,
            "gpu_touched": False,
            "live_inference_executed": False,
            "git_commits_or_pushes": 0,
        },
    }

    hygiene_errors = _validate_receipt_hygiene(receipt)
    if hygiene_errors:
        raise ValueError(f"Receipt hygiene failed: {'; '.join(hygiene_errors)}")
    return receipt


def write_receipt(receipt: Mapping[str, Any], out_path: Path = DEFAULT_RECEIPT_PATH) -> Path:
    """Write receipt JSON with deterministic formatting and hygiene validation."""
    hygiene_errors = _validate_receipt_hygiene(receipt)
    if hygiene_errors:
        raise ValueError(f"Receipt hygiene failed: {'; '.join(hygiene_errors)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal-dir", type=Path, default=DEFAULT_JOURNAL_DIR)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--calibration-jsonl", type=Path, default=DEFAULT_CALIBRATION_JSONL)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_RECEIPT_PATH)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-mc", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = build_full_analysis(
        journal_dir=args.journal_dir,
        state_path=args.state_path,
        calibration_jsonl=args.calibration_jsonl,
        n_boot=args.n_boot,
        n_mc=args.n_mc,
        seed=args.seed,
    )
    out = write_receipt(receipt, args.out_json)
    sb50 = receipt["ev14a_strata"]["unchanged_seed_batch_n50"]
    print(
        f"Wrote {out} | clean_t1={receipt['log_sources']['clean_t1_rows']} "
        f"| sb50_suites={sb50['n_suites']} | recommended={receipt['ev14b_decision_package']['recommended_option']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
