#!/usr/bin/env python3
"""HG-4 Escalation-Precision Human-Audit Protocol & Power Calculator.

Deterministic sample-size, Wilson / Clopper-Pearson CI half-width, stratified
confidence-band precision, binomial FPR-exhaustion circuit-breaker power, and
operator time-budget calculator for ``handoffs/active/reviewer-control-plane.md``
(``HG-4``).

Produces a 3-option operator decision package comparing sampling rates
(``5%``, ``10%``, ``20%``) across ``weekly`` and ``biweekly`` cadences,
stratified by confidence band and aligned with ``HG-1``, ``HG-2``, ``HG-3``,
``HG-5``, and ``RCP-CONTROL-TWO-REGIME-1`` (``p = 0.03`` circuit breaker).

Zero GPU touches, zero live inference, zero edits to ``epyc-orchestrator``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Sequence

from scipy.stats import beta as beta_dist
from scipy.stats import binom as binom_dist
from scipy.stats import norm

DEFAULT_ORCH_ROOT = Path("/mnt/raid0/llm/epyc-orchestrator")
DEFAULT_SAMPLING_RATES: tuple[float, ...] = (0.05, 0.10, 0.20)
DEFAULT_CADENCES: tuple[str, ...] = ("weekly", "biweekly")
DEFAULT_ALPHA: float = 0.05
DEFAULT_BREAKER_P_THRESHOLD: float = 0.03
DEFAULT_PINNED_FPR: float = 0.02
DEFAULT_MINUTES_PER_AUDIT: float = 3.0


@dataclass(frozen=True)
class ConfidenceStratum:
    """Confidence-band stratum for stratified escalation precision auditing."""

    stratum_id: str
    label: str
    population_share: float
    sample_share: float
    expected_escalation_precision: float
    expected_false_escalation_rate: float


DEFAULT_CONFIDENCE_STRATA: tuple[ConfidenceStratum, ...] = (
    ConfidenceStratum(
        stratum_id="low_conf_lt_0.70",
        label="[0.00, 0.70)",
        population_share=0.45,
        sample_share=0.35,
        expected_escalation_precision=0.78,
        expected_false_escalation_rate=0.22,
    ),
    ConfidenceStratum(
        stratum_id="med_conf_0.70_to_0.90",
        label="[0.70, 0.90)",
        population_share=0.35,
        sample_share=0.40,
        expected_escalation_precision=0.65,
        expected_false_escalation_rate=0.35,
    ),
    ConfidenceStratum(
        stratum_id="high_conf_0.90_to_1.00",
        label="[0.90, 1.00]",
        population_share=0.20,
        sample_share=0.25,
        expected_escalation_precision=0.50,
        expected_false_escalation_rate=0.50,
    ),
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _round(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def wilson_interval(k: int, n: int, alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
    """Exact two-sided Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k={k} must satisfy 0 <= k <= n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    phat = k / n
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_interval(k: int, n: int, alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval using Beta quantiles."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k={k} must satisfy 0 <= k <= n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (max(0.0, lo), min(1.0, hi))


def interval_half_width(lo: float, hi: float) -> float:
    """Return half-width (hi - lo) / 2."""
    return 0.5 * (float(hi) - float(lo))


def finite_population_adjusted_half_width(half_width: float, n: int, population_n: int) -> float:
    """Apply finite-population correction sqrt((N - n) / (N - 1)) when N > 1."""
    if population_n <= 1 or n <= 0 or n >= population_n:
        return 0.0 if n >= population_n else float(half_width)
    fpc = math.sqrt((population_n - n) / (population_n - 1))
    return float(half_width) * fpc


def required_sample_size(
    target_half_width: float,
    p: float = 0.65,
    *,
    alpha: float = DEFAULT_ALPHA,
    method: str = "clopper_pearson",
    max_n: int = 10_000,
) -> int:
    """Smallest n such that two-sided CI half-width at k=round(p*n) <= target_half_width."""
    if not (0.0 < target_half_width < 0.5):
        raise ValueError("target_half_width must be in (0, 0.5)")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0, 1]")
    if method not in ("clopper_pearson", "wilson"):
        raise ValueError(f"unsupported method: {method}")
    fn = clopper_pearson_interval if method == "clopper_pearson" else wilson_interval
    for n in range(1, max_n + 1):
        k = min(n, max(0, round(p * n)))
        lo, hi = fn(k, n, alpha=alpha)
        if interval_half_width(lo, hi) <= target_half_width:
            return n
    return max_n


def circuit_breaker_power(
    n: int,
    *,
    pinned_fpr: float = DEFAULT_PINNED_FPR,
    alternative_fpr: float = 0.10,
    p_threshold: float = DEFAULT_BREAKER_P_THRESHOLD,
) -> dict[str, Any]:
    """Exact one-sided binomial power of RCP-CONTROL-TWO-REGIME-1 p=0.03 breaker.

    Trips when P(Binomial(n, pinned_fpr) >= X) < p_threshold.
    """
    if n <= 0:
        return {"n": 0, "critical_fp_count": None, "actual_alpha": 0.0, "power": 0.0}
    crit_k: int | None = None
    actual_alpha = 0.0
    for k in range(1, n + 1):
        # Upper-tail p-value P(X >= k) under H0: p = pinned_fpr
        p_val = float(binom_dist.sf(k - 1, n, pinned_fpr))
        if p_val < p_threshold:
            crit_k = k
            actual_alpha = p_val
            break
    if crit_k is None:
        return {"n": n, "critical_fp_count": None, "actual_alpha": 0.0, "power": 0.0}
    power = float(binom_dist.sf(crit_k - 1, n, alternative_fpr))
    return {
        "n": n,
        "critical_fp_count": crit_k,
        "actual_alpha": _round(actual_alpha, 6),
        "power": _round(power, 6),
    }


def allocate_stratified_counts(
    total_sample_n: int,
    strata: Sequence[ConfidenceStratum] = DEFAULT_CONFIDENCE_STRATA,
) -> list[dict[str, Any]]:
    """Deterministic largest-remainder allocation across confidence strata."""
    if total_sample_n <= 0:
        return [
            {
                "stratum_id": s.stratum_id,
                "label": s.label,
                "n": 0,
                "population_share": s.population_share,
                "sample_share": s.sample_share,
            }
            for s in strata
        ]
    raw = [total_sample_n * s.sample_share for s in strata]
    floors = [int(math.floor(x)) for x in raw]
    rem = total_sample_n - sum(floors)
    order = sorted(range(len(strata)), key=lambda i: (raw[i] - floors[i], -i), reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    out: list[dict[str, Any]] = []
    for s, n_h in zip(strata, floors):
        k_prec = min(n_h, max(0, round(s.expected_escalation_precision * n_h))) if n_h > 0 else 0
        k_fer = n_h - k_prec
        if n_h > 0:
            w_lo, w_hi = wilson_interval(k_prec, n_h)
            cp_lo, cp_hi = clopper_pearson_interval(k_prec, n_h)
            fer_cp_lo, fer_cp_hi = clopper_pearson_interval(k_fer, n_h)
            w_hw = interval_half_width(w_lo, w_hi)
            cp_hw = interval_half_width(cp_lo, cp_hi)
            fer_cp_hw = interval_half_width(fer_cp_lo, fer_cp_hi)
        else:
            w_lo = w_hi = cp_lo = cp_hi = w_hw = cp_hw = fer_cp_hw = None
        out.append(
            {
                "stratum_id": s.stratum_id,
                "label": s.label,
                "population_share": s.population_share,
                "sample_share": s.sample_share,
                "n": n_h,
                "expected_precision": s.expected_escalation_precision,
                "expected_false_escalation_rate": s.expected_false_escalation_rate,
                "wilson95_precision_ci": [_round(w_lo, 4), _round(w_hi, 4)] if n_h > 0 else None,
                "wilson95_half_width": _round(w_hw, 4),
                "clopper_pearson95_precision_ci": [_round(cp_lo, 4), _round(cp_hi, 4)]
                if n_h > 0
                else None,
                "clopper_pearson95_half_width": _round(cp_hw, 4),
                "clopper_pearson95_fer_half_width": _round(fer_cp_hw, 4),
            }
        )
    return out


def evaluate_sampling_plan(
    *,
    sampling_rate: float,
    cadence: str,
    weekly_escalation_volume: int,
    strata: Sequence[ConfidenceStratum] = DEFAULT_CONFIDENCE_STRATA,
    minutes_per_audit: float = DEFAULT_MINUTES_PER_AUDIT,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Evaluate exact CIs, stratified precision, power, and time budget for one cell."""
    if cadence not in ("weekly", "biweekly"):
        raise ValueError(f"cadence must be 'weekly' or 'biweekly', got {cadence!r}")
    if not (0.0 < sampling_rate <= 1.0):
        raise ValueError(f"sampling_rate must be in (0, 1], got {sampling_rate}")
    if weekly_escalation_volume <= 0:
        raise ValueError("weekly_escalation_volume must be positive")

    cadence_weeks = 1 if cadence == "weekly" else 2
    cycle_population_n = weekly_escalation_volume * cadence_weeks
    cycle_sample_n = max(1, round(cycle_population_n * sampling_rate))
    monthly_sample_n = max(1, round((weekly_escalation_volume * 4) * sampling_rate))

    # Population-weighted expected escalation precision & FER
    pop_prec = sum(s.population_share * s.expected_escalation_precision for s in strata)
    pop_fer = 1.0 - pop_prec
    k_cycle_prec = min(cycle_sample_n, max(0, round(pop_prec * cycle_sample_n)))
    k_cycle_fer = cycle_sample_n - k_cycle_prec

    w_lo, w_hi = wilson_interval(k_cycle_prec, cycle_sample_n, alpha=alpha)
    cp_lo, cp_hi = clopper_pearson_interval(k_cycle_prec, cycle_sample_n, alpha=alpha)
    fer_w_lo, fer_w_hi = wilson_interval(k_cycle_fer, cycle_sample_n, alpha=alpha)
    fer_cp_lo, fer_cp_hi = clopper_pearson_interval(k_cycle_fer, cycle_sample_n, alpha=alpha)

    w_hw = interval_half_width(w_lo, w_hi)
    cp_hw = interval_half_width(cp_lo, cp_hi)
    fer_w_hw = interval_half_width(fer_w_lo, fer_w_hi)
    fer_cp_hw = interval_half_width(fer_cp_lo, fer_cp_hi)

    # 4-week rolling window CIs
    k_mo_prec = min(monthly_sample_n, max(0, round(pop_prec * monthly_sample_n)))
    mo_w_lo, mo_w_hi = wilson_interval(k_mo_prec, monthly_sample_n, alpha=alpha)
    mo_cp_lo, mo_cp_hi = clopper_pearson_interval(k_mo_prec, monthly_sample_n, alpha=alpha)

    # Stratified allocation & stratified SE half-width
    strat_rows = allocate_stratified_counts(cycle_sample_n, strata=strata)
    strat_var = 0.0
    for s, row in zip(strata, strat_rows):
        n_h = max(1, int(row["n"]))
        p_h = s.expected_escalation_precision
        strat_var += (s.population_share ** 2) * (p_h * (1.0 - p_h) / n_h)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    strat_hw = z * math.sqrt(strat_var)

    # Operator workload
    cycle_minutes = cycle_sample_n * minutes_per_audit
    weekly_minutes = cycle_minutes / cadence_weeks
    weekly_hours = weekly_minutes / 60.0

    # Breaker power at cycle_sample_n and 4-week rolling sample_n (detecting 10% or 15% tail FPR vs 2% pinned)
    breaker_cycle_10pct = circuit_breaker_power(cycle_sample_n, pinned_fpr=0.02, alternative_fpr=0.10)
    breaker_monthly_10pct = circuit_breaker_power(
        monthly_sample_n, pinned_fpr=0.02, alternative_fpr=0.10
    )

    return {
        "sampling_rate": sampling_rate,
        "sampling_rate_pct": round(sampling_rate * 100.0, 1),
        "cadence": cadence,
        "cadence_weeks": cadence_weeks,
        "weekly_escalation_volume": weekly_escalation_volume,
        "cycle_population_n": cycle_population_n,
        "cycle_sample_n": cycle_sample_n,
        "monthly_rolling_sample_n": monthly_sample_n,
        "expected_escalation_precision": _round(pop_prec, 4),
        "expected_false_escalation_rate": _round(pop_fer, 4),
        "cycle_precision_ci": {
            "wilson95": [_round(w_lo, 4), _round(w_hi, 4)],
            "wilson95_half_width": _round(w_hw, 4),
            "wilson95_fpc_half_width": _round(
                finite_population_adjusted_half_width(w_hw, cycle_sample_n, cycle_population_n), 4
            ),
            "clopper_pearson95": [_round(cp_lo, 4), _round(cp_hi, 4)],
            "clopper_pearson95_half_width": _round(cp_hw, 4),
            "clopper_pearson95_fpc_half_width": _round(
                finite_population_adjusted_half_width(cp_hw, cycle_sample_n, cycle_population_n), 4
            ),
            "stratified_normal95_half_width": _round(strat_hw, 4),
        },
        "cycle_false_escalation_ci": {
            "wilson95": [_round(fer_w_lo, 4), _round(fer_w_hi, 4)],
            "wilson95_half_width": _round(fer_w_hw, 4),
            "clopper_pearson95": [_round(fer_cp_lo, 4), _round(fer_cp_hi, 4)],
            "clopper_pearson95_half_width": _round(fer_cp_hw, 4),
        },
        "monthly_rolling_precision_ci": {
            "wilson95": [_round(mo_w_lo, 4), _round(mo_w_hi, 4)],
            "wilson95_half_width": _round(interval_half_width(mo_w_lo, mo_w_hi), 4),
            "clopper_pearson95": [_round(mo_cp_lo, 4), _round(mo_cp_hi, 4)],
            "clopper_pearson95_half_width": _round(interval_half_width(mo_cp_lo, mo_cp_hi), 4),
        },
        "strata_allocation": strat_rows,
        "operator_time_budget": {
            "minutes_per_audited_case": minutes_per_audit,
            "cycle_minutes": _round(cycle_minutes, 1),
            "weekly_minutes": _round(weekly_minutes, 1),
            "weekly_hours": _round(weekly_hours, 3),
        },
        "circuit_breaker_power_10pct_vs_2pct": {
            "per_cycle": breaker_cycle_10pct,
            "monthly_rolling_4w": breaker_monthly_10pct,
        },
    }


def read_empirical_review_escalation_baseline(orch_root: Path) -> dict[str, Any]:
    """Read-only summary of historical escalation/review volumes on disk."""
    out: dict[str, Any] = {"read_only": True}
    rl_path = orch_root / "data" / "trace" / "review_ledger.sqlite"
    if rl_path.exists():
        conn = sqlite3.connect(f"file:{rl_path}?mode=ro", uri=True)
        cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM review_ledger").fetchone()[0]
        decisions = {
            str(k): int(v)
            for k, v in cur.execute(
                "SELECT decision, COUNT(*) FROM review_ledger GROUP BY decision"
            ).fetchall()
        }
        conn.close()
        out["review_ledger_sqlite"] = {
            "rows": int(total),
            "decisions": dict(sorted(decisions.items())),
        }
    ev_path = orch_root / "data" / "trace" / "events.sqlite"
    if ev_path.exists():
        conn = sqlite3.connect(f"file:{ev_path}?mode=ro", uri=True)
        cur = conn.cursor()
        post_counts = {
            str(k): int(v)
            for k, v in cur.execute(
                "SELECT category, COUNT(*) FROM event WHERE ts_utc >= '2026-07-23' "
                "GROUP BY category"
            ).fetchall()
        }
        conn.close()
        out["events_sqlite_post_0723"] = dict(sorted(post_counts.items()))
    return out


DISAGREEMENT_CAUSES = ("missing_context", "policy_ambiguity", "model_error", "infra_failure")


def extract_disagreement_cause(record: Any) -> str:
    """Return enum cause, 'unclassified' (absent/None) or 'invalid' (fail-closed)."""
    if not isinstance(record, dict):
        return "unclassified"
    value = record.get("disagreement_cause")
    if value is None:
        hist = record.get("outcome_history")
        if isinstance(hist, (list, tuple)):
            for entry in reversed(hist):
                if isinstance(entry, dict) and entry.get("disagreement_cause") is not None:
                    value = entry["disagreement_cause"]
                    break
    if value is None:
        return "unclassified"
    if isinstance(value, str) and value in DISAGREEMENT_CAUSES:
        return value
    return "invalid"


def is_retraining_eligible(record: Any) -> bool:
    """Fail-closed: only disagreement_cause == 'model_error' qualifies."""
    return extract_disagreement_cause(record) == "model_error"


def summarize_disagreement_causes(records: Sequence[Any] | None) -> dict[str, Any]:
    counts: dict[str, int] = {c: 0 for c in DISAGREEMENT_CAUSES}
    unclassified = invalid = 0
    for rec in records or []:
        cause = extract_disagreement_cause(rec)
        if cause == "unclassified":
            unclassified += 1
        elif cause == "invalid":
            invalid += 1
        else:
            counts[cause] += 1
    out: dict[str, Any] = {
        "disagreement_cause_counts": counts,
        "retraining_eligible_model_error_count": counts["model_error"],
        "records_total": len(records or []),
    }
    if unclassified:
        counts_u = unclassified
        out["disagreement_cause_counts"]["unclassified"] = counts_u
    if invalid:
        out["disagreement_cause_counts"]["invalid"] = invalid
    return out


def render_disagreement_markdown(summary: dict[str, Any]) -> str:
    lines = ["## Disagreement cause breakdown", ""]
    for k, v in summary["disagreement_cause_counts"].items():
        lines.append(f"- {k}: {v}")
    lines.append(
        f"- retraining_eligible_model_error_count: {summary['retraining_eligible_model_error_count']}"
    )
    return "\n".join(lines) + "\n"


def build_hg4_decision_package(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    nominal_weekly_escalations: int = 200,
    minutes_per_audit: float = DEFAULT_MINUTES_PER_AUDIT,
    audit_records: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build the full HG-4 deterministic audit matrix & 3-option operator decision package."""
    rates = DEFAULT_SAMPLING_RATES
    cadences = DEFAULT_CADENCES
    volume_scenarios = (100, 200, 400)

    # Full 3x2 grid at nominal weekly escalation volume (plus sensitivity across 100/200/400)
    grid: dict[str, dict[str, Any]] = {}
    for rate in rates:
        rate_key = f"{int(round(rate * 100))}pct"
        grid[rate_key] = {}
        for cadence in cadences:
            grid[rate_key][cadence] = evaluate_sampling_plan(
                sampling_rate=rate,
                cadence=cadence,
                weekly_escalation_volume=nominal_weekly_escalations,
                minutes_per_audit=minutes_per_audit,
            )

    volume_sensitivity: dict[str, dict[str, Any]] = {}
    for vol in volume_scenarios:
        vkey = f"{vol}_per_week"
        volume_sensitivity[vkey] = {
            f"{int(round(r * 100))}pct_{c}": evaluate_sampling_plan(
                sampling_rate=r,
                cadence=c,
                weekly_escalation_volume=vol,
                minutes_per_audit=minutes_per_audit,
            )
            for r in rates
            for c in cadences
        }

    # Exact sample-size benchmarks for target CI half-widths at baseline p=0.65 (URE-1 ~0.633-0.693)
    sample_size_benchmarks = {
        f"half_width_{int(round(hw * 1000)) / 10:.1f}pp": {
            "target_half_width": hw,
            "wilson_min_n": required_sample_size(hw, p=0.65, method="wilson"),
            "clopper_pearson_min_n": required_sample_size(hw, p=0.65, method="clopper_pearson"),
        }
        for hw in (0.10, 0.075, 0.05)
    }

    opt_a = grid["5pct"]["biweekly"]
    opt_b = grid["10pct"]["weekly"]
    opt_c = grid["20pct"]["weekly"]

    options = [
        {
            "option_id": "OPTION_A_LEAN_5PCT_BIWEEKLY",
            "label": "Option A: 5% Stratified Sampling, Biweekly Cadence (Lean Sentinel)",
            "sampling_rate": 0.05,
            "cadence": "biweekly",
            "recommended": False,
            "nominal_weekly_volume": nominal_weekly_escalations,
            "cycle_sample_n": opt_a["cycle_sample_n"],
            "monthly_rolling_sample_n": opt_a["monthly_rolling_sample_n"],
            "cycle_clopper_pearson_half_width": opt_a["cycle_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "cycle_wilson_half_width": opt_a["cycle_precision_ci"]["wilson95_half_width"],
            "monthly_clopper_pearson_half_width": opt_a["monthly_rolling_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "operator_time_budget_weekly_minutes": opt_a["operator_time_budget"][
                "weekly_minutes"
            ],
            "operator_time_budget_weekly_hours": opt_a["operator_time_budget"]["weekly_hours"],
            "breaker_power_monthly_10pct_vs_2pct": opt_a["circuit_breaker_power_10pct_vs_2pct"][
                "monthly_rolling_4w"
            ]["power"],
            "tradeoffs": (
                f"Lowest operator burden ({opt_a['operator_time_budget']['weekly_minutes']:.0f} "
                f"min/wk at {nominal_weekly_escalations} esc/wk), but slow 2-week detection lag "
                f"and wide per-batch Clopper-Pearson CI (+/-"
                f"{opt_a['cycle_precision_ci']['clopper_pearson95_half_width'] * 100.0:.1f} pp "
                f"on n={opt_a['cycle_sample_n']}; monthly "
                f"{opt_a['circuit_breaker_power_10pct_vs_2pct']['monthly_rolling_4w']['power'] * 100.0:.1f}% "
                "breaker power)."
            ),
        },
        {
            "option_id": "OPTION_B_BALANCED_10PCT_WEEKLY",
            "label": "Option B: 10% Stratified Sampling, Weekly Cadence (RECOMMENDED)",
            "sampling_rate": 0.10,
            "cadence": "weekly",
            "recommended": True,
            "nominal_weekly_volume": nominal_weekly_escalations,
            "cycle_sample_n": opt_b["cycle_sample_n"],
            "monthly_rolling_sample_n": opt_b["monthly_rolling_sample_n"],
            "cycle_clopper_pearson_half_width": opt_b["cycle_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "cycle_wilson_half_width": opt_b["cycle_precision_ci"]["wilson95_half_width"],
            "monthly_clopper_pearson_half_width": opt_b["monthly_rolling_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "operator_time_budget_weekly_minutes": opt_b["operator_time_budget"][
                "weekly_minutes"
            ],
            "operator_time_budget_weekly_hours": opt_b["operator_time_budget"]["weekly_hours"],
            "breaker_power_monthly_10pct_vs_2pct": opt_b["circuit_breaker_power_10pct_vs_2pct"][
                "monthly_rolling_4w"
            ]["power"],
            "tradeoffs": (
                f"Best precision-to-cost frontier ({opt_b['operator_time_budget']['weekly_minutes']:.0f} "
                f"min/wk at {nominal_weekly_escalations} esc/wk): weekly drift visibility, +/-"
                f"{opt_b['monthly_rolling_precision_ci']['clopper_pearson95_half_width'] * 100.0:.1f} pp "
                f"rolling 4-week Clopper-Pearson CI (n={opt_b['monthly_rolling_sample_n']}), and "
                f"{opt_b['circuit_breaker_power_10pct_vs_2pct']['monthly_rolling_4w']['power'] * 100.0:.1f}% "
                "rolling 4-week power for the RCP p=0.03 FPR-exhaustion breaker."
            ),
        },
        {
            "option_id": "OPTION_C_HIGH_POWER_20PCT_WEEKLY",
            "label": "Option C: 20% Stratified Sampling, Weekly Cadence (Burn-In / Tight CI)",
            "sampling_rate": 0.20,
            "cadence": "weekly",
            "recommended": False,
            "nominal_weekly_volume": nominal_weekly_escalations,
            "cycle_sample_n": opt_c["cycle_sample_n"],
            "monthly_rolling_sample_n": opt_c["monthly_rolling_sample_n"],
            "cycle_clopper_pearson_half_width": opt_c["cycle_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "cycle_wilson_half_width": opt_c["cycle_precision_ci"]["wilson95_half_width"],
            "monthly_clopper_pearson_half_width": opt_c["monthly_rolling_precision_ci"][
                "clopper_pearson95_half_width"
            ],
            "operator_time_budget_weekly_minutes": opt_c["operator_time_budget"][
                "weekly_minutes"
            ],
            "operator_time_budget_weekly_hours": opt_c["operator_time_budget"]["weekly_hours"],
            "breaker_power_monthly_10pct_vs_2pct": opt_c["circuit_breaker_power_10pct_vs_2pct"][
                "monthly_rolling_4w"
            ]["power"],
            "tradeoffs": (
                f"Tightest CI (+/-"
                f"{opt_c['cycle_precision_ci']['clopper_pearson95_half_width'] * 100.0:.1f} pp "
                f"weekly on n={opt_c['cycle_sample_n']}; +/-"
                f"{opt_c['monthly_rolling_precision_ci']['clopper_pearson95_half_width'] * 100.0:.1f} pp "
                f"monthly on n={opt_c['monthly_rolling_sample_n']}) and "
                f"{opt_c['circuit_breaker_power_10pct_vs_2pct']['monthly_rolling_4w']['power'] * 100.0:.1f}% "
                f"monthly breaker power, at 2x Option B load ({opt_c['operator_time_budget']['weekly_minutes']:.0f} "
                f"min/wk at {nominal_weekly_escalations} esc/wk). Reserve for 2-week burn-in or post-breaker trip."
            ),
        },
    ]

    disagreement = summarize_disagreement_causes(audit_records)
    disagreement["markdown"] = render_disagreement_markdown(disagreement)
    return {
        "disagreement_cause_breakdown": disagreement,
        "schema_version": "hg4.escalation_audit_protocol.v1",
        "generated_at_utc": _iso_now(),
        "read_only": True,
        "live_inference_executed": False,
        "gpu_touches": 0,
        "nominal_assumptions": {
            "nominal_weekly_escalation_volume": nominal_weekly_escalations,
            "minutes_per_audited_case": minutes_per_audit,
            "alpha": DEFAULT_ALPHA,
            "circuit_breaker_p_threshold": DEFAULT_BREAKER_P_THRESHOLD,
            "pinned_fpr_null": DEFAULT_PINNED_FPR,
            "strata": [asdict(s) for s in DEFAULT_CONFIDENCE_STRATA],
            "deterministic_policy_exclusions": (
                "HG-3 5 protected-action classes and HG-2 conclusive verifier disagreements "
                "escalate mandatorily and are audited for policy compliance separately from "
                "discretionary escalation precision."
            ),
            "tail_ranking_integration": (
                "Within each confidence stratum, sample deterministically by combining "
                "top-k% heavy-tail suspicion score (RCP-CONTROL-TWO-REGIME-1) with uniform "
                "SHA-256 reservoir sampling so both tail failures and baseline precision are unbiased."
            ),
        },
        "empirical_baseline_on_disk": read_empirical_review_escalation_baseline(orch_root),
        "sample_size_benchmarks_p65": sample_size_benchmarks,
        "sampling_cadence_grid_nominal": grid,
        "volume_sensitivity": volume_sensitivity,
        "operator_decision_package": {
            "recommended_option_id": "OPTION_B_BALANCED_10PCT_WEEKLY",
            "recommendation_summary": (
                "Adopt Option B (10% stratified sampling on a weekly cadence: 35% low-conf "
                "[0.00, 0.70), 40% boundary [0.70, 0.90), 25% high-conf [0.90, 1.00]), with a "
                "temporary 20% burn-in rate for the first 2 weeks post-relaunch or whenever the "
                "RCP p=0.03 FPR-exhaustion circuit breaker trips."
            ),
            "options": options,
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--weekly-escalations", type=int, default=200)
    parser.add_argument("--minutes-per-audit", type=float, default=DEFAULT_MINUTES_PER_AUDIT)
    parser.add_argument("--records", type=Path, default=None, help="JSON list or JSONL of audit records")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    records = None
    if args.records:
        txt = args.records.read_text(encoding="utf-8").strip()
        records = json.loads(txt) if txt.startswith("[") else [
            json.loads(ln) for ln in txt.splitlines() if ln.strip()
        ]
    pkg = build_hg4_decision_package(
        audit_records=records,
        orch_root=args.orch_root,
        nominal_weekly_escalations=args.weekly_escalations,
        minutes_per_audit=args.minutes_per_audit,
    )
    rendered = json.dumps(pkg, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
