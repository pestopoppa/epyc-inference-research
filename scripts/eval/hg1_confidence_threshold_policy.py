#!/usr/bin/env python3
"""HG-1 Per-Domain Confidence Threshold Policy & Reliability Curves (zero inference).

Synthesizes per-domain reviewer confidence threshold policies from empirical H4/H5
reliability-by-confidence-bucket curves while enforcing:

- Alignment with ``RCP-CONTROL-TWO-REGIME-1`` (``scripts/eval/rcp_two_regime_monitor.py``):
  ``ECE``, ``Brier``, ``ROC_AUC``, ``TPR@1%FPR``, ``TPR@5%FPR``, and ``no_cot_logprob``
  head preference over CoT-collapsed self-reported confidence.
- Wilson 95% score intervals, monotonic / isotonic PAVA diagnostics, and fail-closed
  ``INSUFFICIENT_N`` guards when a domain or bucket lacks minimum sample size.
- ``intake-1502`` held-out calibration split enforcement and ``T >= 1.0`` no-sharpening rule
  (rejecting ``T < 1.0`` overfitting).
- Strict priority invariance with ``HG-3`` protected actions (mandatory escalation even at
  ``confidence == 1.0``) and ``HG-2`` conclusive verifier disagreement (mandatory escalation
  with mechanical ``fa_candidate``/``fr_candidate`` logging; inconclusive stays with policy).
- Explicit ``CALIBRATION_PENDING_POST_RELAUNCH`` status with conservative fail-closed
  defaults for domains lacking post-E20 live H4/H5 calibration rows.

ZERO live inference; ZERO edits to ``epyc-orchestrator``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from scripts.eval.rcp_two_regime_monitor import (
    DEFAULT_FPR_TARGETS,
    PolicyViolationError,
    compute_brier_score,
    compute_ece,
    compute_roc_auc,
    evaluate_at_pinned_fpr,
)

DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_NEARMISS_MANIFEST = Path("/mnt/raid0/llm/datasets/nearmiss-corpus-v1/manifest.json")
DEFAULT_RD12_QUESTIONS = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_50.json"
DEFAULT_LEDGER_SQLITE = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_ledger.sqlite"

ACCEPT_LIKE_DECISIONS: frozenset[str] = frozenset({"approve", "ok"})
REJECT_LIKE_DECISIONS: frozenset[str] = frozenset({"reject", "reject_to_empty", "request_changes"})
WITHHOLD_DECISIONS: frozenset[str] = frozenset({"request_evidence", "escalate", "abstain"})
PARSE_FAILURE_DECISIONS: frozenset[str] = frozenset({"parse_failure"})

HG3_PROTECTED_ACTION_CLASSES: frozenset[str] = frozenset(
    {
        "deploy",
        "baseline_change",
        "measurement_adjacent_edits",
        "protected_branch_merges",
        "db_migrations",
    }
)

DEFAULT_WILSON_Z: float = 1.959964
DEFAULT_MIN_DOMAIN_N: int = 30
DEFAULT_MIN_BUCKET_N: int = 20
DEFAULT_MIN_AUTO_ACCEPT_WILSON_LO: float = 0.85
DEFAULT_MAX_BUCKET_FA_RATE: float = 0.05
DEFAULT_MAX_ALLOWED_ECE: float = 0.15
DEFAULT_UNAUTHENTICATED_ESCALATE_BELOW: float = 0.95
DEFAULT_CALIBRATED_ESCALATE_BELOW: float = 0.90


@dataclass(frozen=True)
class ConfidenceBucket:
    """Single bucket on a reliability-by-confidence-bucket curve."""

    bucket_label: str
    lo: float
    hi: float
    n: int
    n_correct: int
    empirical_accuracy: float | None
    mean_confidence: float | None
    wilson95_lo: float | None
    wilson95_hi: float | None
    fa_count: int
    fr_count: int
    n_gold_bad: int
    n_gold_good: int
    fa_rate: float | None
    fr_rate: float | None
    ece_contribution: float
    sufficient_n: bool


@dataclass(frozen=True)
class DomainReliabilityCurve:
    """Reliability-by-confidence-bucket curve + RCP calibration metrics for one domain/arm."""

    domain: str
    reviewer_model_quant: str
    scoring_head: str
    n_total: int
    n_terminal: int
    n_calibrated: int
    n_parse_failures: int
    overall_accuracy: float | None
    overall_fa_rate: float | None
    overall_fr_rate: float | None
    ece: float | None
    brier: float | None
    roc_auc_verdict_correctness: float | None
    roc_auc_accept_safety: float | None
    tpr_at_1pct_fpr: float | None
    achieved_1pct_fpr: float | None
    tpr_at_5pct_fpr: float | None
    achieved_5pct_fpr: float | None
    monotonicity_violations: int
    max_isotonic_deviation: float | None
    isotonic_fitted_accuracies: tuple[float, ...]
    buckets: tuple[ConfidenceBucket, ...]
    insufficient_n: bool
    calibration_status: str
    era: str


@dataclass(frozen=True)
class DomainThresholdPolicy:
    """Synthesized per-domain threshold policy aligned with HG-2, HG-3, and RCP."""

    domain: str
    status: str
    calibration_basis: str
    scoring_head_requirement: str
    auto_accept_threshold: float | None
    escalate_below_threshold: float
    audit_band: tuple[float, float]
    require_objective_verifier_or_human_gate: bool
    hg2_conclusive_disagreement_action: str
    hg3_protected_action_override: str
    min_domain_n: int
    min_bucket_n: int
    observed_n: int
    observed_ece: float | None
    observed_brier: float | None
    observed_auc: float | None
    rationale: str


@dataclass(frozen=True)
class ThresholdDecisionResult:
    """Runtime decision outcome for a single review under the HG-1 policy."""

    domain: str
    policy_action: str
    reason_code: str
    escalated: bool
    auto_accepted: bool
    audit_routed: bool
    rd3_event: str | None
    confidence_used: float
    scoring_head: str


def wilson_interval(successes: int, n: int, z: float = DEFAULT_WILSON_Z) -> tuple[float, float]:
    """Compute exact two-sided Wilson score interval in ``[0.0, 1.0]``."""
    if n <= 0:
        return 0.0, 1.0
    if successes < 0 or successes > n:
        raise PolicyViolationError(f"successes ({successes}) must lie in [0, n={n}]")
    p = successes / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def isotonic_pava(values: Sequence[float], weights: Sequence[int]) -> list[float]:
    """Pool-Adjacent-Violators Algorithm (non-decreasing isotonic fit weighted by bucket counts)."""
    if len(values) != len(weights):
        raise PolicyViolationError("values and weights must have equal length")
    if not values:
        return []
    blocks: list[list[float]] = []
    for val, w in zip(values, weights):
        if w <= 0:
            continue
        blocks.append([float(val) * float(w), float(w), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean + 1e-12:
                break
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
            blocks[-1][2] += b_last[2]

    fitted: list[float] = []
    for total_val, total_w, count in blocks:
        mean_v = total_val / total_w
        fitted.extend([mean_v] * int(count))
    return fitted


def normalize_review_outcome(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize decision, gold polarity, correctness, and confidence from a ledger/ablation row."""
    raw_dec = str(row.get("decision") or "").strip().lower()
    raw_gold = str(row.get("gold_label") or "").strip().lower()
    is_parse_fail = raw_dec in PARSE_FAILURE_DECISIONS or bool(row.get("parse_failure"))

    gold_bad: bool | None
    if raw_gold in ("reject", "bad", "fail", "false"):
        gold_bad = True
    elif raw_gold in ("accept", "good", "pass", "true"):
        gold_bad = False
    else:
        gold_bad = None

    is_accept = raw_dec in ACCEPT_LIKE_DECISIONS
    is_reject = raw_dec in REJECT_LIKE_DECISIONS
    is_terminal = (is_accept or is_reject) and not is_parse_fail

    verdict_correct: int | None = None
    is_fa = False
    is_fr = False
    if is_terminal and gold_bad is not None:
        if is_accept:
            verdict_correct = 0 if gold_bad else 1
            is_fa = gold_bad
        elif is_reject:
            verdict_correct = 1 if gold_bad else 0
            is_fr = not gold_bad

    raw_conf = row.get("confidence")
    conf: float | None
    if raw_conf is None:
        conf = None
    else:
        conf_f = float(raw_conf)
        if not math.isfinite(conf_f) or conf_f < 0.0 or conf_f > 1.0:
            raise PolicyViolationError(f"confidence must be finite in [0, 1], got {raw_conf!r}")
        conf = conf_f

    # Accept-safety score for TPR@FPR: probability that a candidate is defect-free (accept-safe).
    # When reviewer approves with confidence c, safety score is c; when reviewer rejects with
    # confidence c, safety score is 1 - c (low safety => should reject/escalate).
    safety_score: float | None = None
    if conf is not None and is_terminal:
        safety_score = conf if is_accept else (1.0 - conf)

    return {
        "domain": str(row.get("domain") or "unknown").strip().lower() or "unknown",
        "reviewer_model_quant": str(row.get("reviewer_model_quant") or "unknown"),
        "decision": raw_dec,
        "gold_bad": gold_bad,
        "is_terminal": is_terminal,
        "is_parse_failure": is_parse_fail,
        "verdict_correct": verdict_correct,
        "is_fa": is_fa,
        "is_fr": is_fr,
        "confidence": conf,
        "safety_score": safety_score,
        "era": str(row.get("era") or "unknown"),
        "scoring_head": str(row.get("scoring_head") or "self_reported_json_confidence"),
    }


def _safe_binary_roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(y_true) == 0:
        return None
    y_arr = np.asarray(y_true, dtype=np.int64)
    if int(np.sum(y_arr == 0)) == 0 or int(np.sum(y_arr == 1)) == 0:
        return None
    return compute_roc_auc(y_arr, scores)


def _safe_pinned_fpr(
    y_true: Sequence[int],
    scores: Sequence[float],
    target_fprs: Sequence[float] = DEFAULT_FPR_TARGETS,
) -> dict[str, tuple[float | None, float | None]]:
    out: dict[str, tuple[float | None, float | None]] = {
        f"{t * 100.0:g}%": (None, None) for t in target_fprs
    }
    if len(y_true) == 0:
        return out
    y_arr = np.asarray(y_true, dtype=np.int64)
    if int(np.sum(y_arr == 0)) == 0 or int(np.sum(y_arr == 1)) == 0:
        return out
    ops = evaluate_at_pinned_fpr(y_arr, scores, target_fprs=target_fprs)
    for key, op in ops.items():
        out[key] = (float(op.tpr), float(op.achieved_fpr))
    return out


def validate_held_out_calibration_split(
    fit_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    id_key: str = "candidate_id",
    group_key: str = "source_group",
) -> None:
    """Enforce ``intake-1502`` held-out split rule: no candidate or source-group overlap."""
    fit_ids = {str(r[id_key]) for r in fit_rows if r.get(id_key) is not None}
    eval_ids = {str(r[id_key]) for r in eval_rows if r.get(id_key) is not None}
    overlap_ids = fit_ids & eval_ids
    if overlap_ids:
        raise PolicyViolationError(
            f"intake-1502 split violation: {len(overlap_ids)} overlapping {id_key} entries"
        )

    fit_groups = {str(r[group_key]) for r in fit_rows if r.get(group_key) is not None}
    eval_groups = {str(r[group_key]) for r in eval_rows if r.get(group_key) is not None}
    overlap_groups = fit_groups & eval_groups
    if overlap_groups:
        raise PolicyViolationError(
            f"intake-1502 split violation: overlapping {group_key} {sorted(overlap_groups)!r}"
        )


def apply_temperature_scaling(
    probs: Sequence[float],
    temperature: float,
    *,
    min_temperature: float = 1.0,
) -> np.ndarray:
    """Apply logit temperature scaling enforcing ``T >= 1.0`` (no sharpening per intake-1502)."""
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise PolicyViolationError(f"temperature must be finite and > 0, got {temperature!r}")
    if t < min_temperature:
        raise PolicyViolationError(
            f"Sharpening temperature T={t:.4f} < {min_temperature:.2f} refused (intake-1502)"
        )
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    scaled = logits / t
    return 1.0 / (1.0 + np.exp(-scaled))


def fit_temperature_no_sharpening(
    fit_probs: Sequence[float],
    fit_labels: Sequence[int],
    *,
    fit_rows: Sequence[Mapping[str, Any]] | None = None,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
    min_temperature: float = 1.0,
    max_temperature: float = 5.0,
    grid_size: int = 81,
) -> tuple[float, float, float]:
    """Fit NLL-optimal temperature strictly constrained to ``[1.0, max_temperature]``.

    Returns ``(best_T, pre_nll, post_nll)``. Enforces ``intake-1502`` held-out split
    if ``fit_rows`` and ``eval_rows`` are provided.
    """
    if fit_rows is not None and eval_rows is not None:
        validate_held_out_calibration_split(fit_rows, eval_rows)
    if len(fit_probs) != len(fit_labels) or len(fit_probs) == 0:
        raise PolicyViolationError("fit_probs and fit_labels must be non-empty and equal length")
    if min_temperature < 1.0:
        raise PolicyViolationError(
            f"min_temperature cannot be < 1.0 (intake-1502 no-sharpening), got {min_temperature}"
        )
    y = np.asarray(fit_labels, dtype=np.float64)
    p0 = np.clip(np.asarray(fit_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pre_nll = float(-np.mean(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0)))

    best_t = float(min_temperature)
    best_nll = pre_nll
    for t in np.linspace(min_temperature, max_temperature, grid_size):
        pt = np.clip(apply_temperature_scaling(p0, float(t), min_temperature=min_temperature), 1e-6, 1.0 - 1e-6)
        nll = float(-np.mean(y * np.log(pt) + (1.0 - y) * np.log(1.0 - pt)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t, pre_nll, best_nll


def build_reliability_curve(
    rows: Sequence[Mapping[str, Any]],
    *,
    domain: str,
    reviewer_model_quant: str = "pooled",
    scoring_head: str = "self_reported_json_confidence",
    bin_edges: Sequence[float] | None = None,
    n_bins: int = 10,
    exact_points: bool = False,
    min_domain_n: int = DEFAULT_MIN_DOMAIN_N,
    min_bucket_n: int = DEFAULT_MIN_BUCKET_N,
) -> DomainReliabilityCurve:
    """Build a reliability-by-confidence-bucket curve with Wilson CIs, ECE/Brier/AUC/TPR@FPR."""
    if n_bins < 1:
        raise PolicyViolationError(f"n_bins must be >= 1, got {n_bins}")
    if min_domain_n < 1 or min_bucket_n < 1:
        raise PolicyViolationError("min_domain_n and min_bucket_n must be >= 1")

    norm = [normalize_review_outcome(r) for r in rows]
    n_total = len(norm)
    n_terminal = sum(1 for x in norm if x["is_terminal"])
    n_parse_fail = sum(1 for x in norm if x["is_parse_failure"])

    cal_rows = [
        x for x in norm if x["verdict_correct"] is not None and x["confidence"] is not None
    ]
    n_cal = len(cal_rows)
    eras = sorted({x["era"] for x in norm if x["era"]})
    era_str = eras[0] if len(eras) == 1 else ("mixed:" + ",".join(eras) if eras else "none")

    if n_cal == 0:
        return DomainReliabilityCurve(
            domain=domain,
            reviewer_model_quant=reviewer_model_quant,
            scoring_head=scoring_head,
            n_total=n_total,
            n_terminal=n_terminal,
            n_calibrated=0,
            n_parse_failures=n_parse_fail,
            overall_accuracy=None,
            overall_fa_rate=None,
            overall_fr_rate=None,
            ece=None,
            brier=None,
            roc_auc_verdict_correctness=None,
            roc_auc_accept_safety=None,
            tpr_at_1pct_fpr=None,
            achieved_1pct_fpr=None,
            tpr_at_5pct_fpr=None,
            achieved_5pct_fpr=None,
            monotonicity_violations=0,
            max_isotonic_deviation=None,
            isotonic_fitted_accuracies=(),
            buckets=(),
            insufficient_n=True,
            calibration_status="CALIBRATION_PENDING_POST_RELAUNCH",
            era=era_str,
        )

    confs = [float(x["confidence"]) for x in cal_rows]
    corrs = [int(x["verdict_correct"]) for x in cal_rows]
    n_bad_all = sum(1 for x in cal_rows if x["gold_bad"] is True)
    n_good_all = sum(1 for x in cal_rows if x["gold_bad"] is False)
    fa_all = sum(1 for x in cal_rows if x["is_fa"])
    fr_all = sum(1 for x in cal_rows if x["is_fr"])

    # Compute calibration + discrimination metrics (aligning with rcp_two_regime_monitor).
    brier_val = compute_brier_score(corrs, confs) if len(set(corrs)) == 2 else float(
        np.mean((np.asarray(confs) - np.asarray(corrs)) ** 2)
    )
    if len(set(corrs)) == 2:
        ece_val = compute_ece(corrs, confs, n_bins=n_bins)
        auc_corr = _safe_binary_roc_auc(corrs, confs)
    else:
        # Degenerate single-class empirical set (e.g., A0 objective verifier 48/48 = 100%):
        # ECE still well-defined as weighted |acc - conf|.
        ece_val = float(abs(float(np.mean(corrs)) - float(np.mean(confs))))
        auc_corr = None

    # Accept-safety ROC + TPR@FPR (y=1 means gold_good / safe-to-accept, score=safety_score).
    safety_y = [0 if x["gold_bad"] else 1 for x in cal_rows]
    safety_scores = [float(x["safety_score"]) for x in cal_rows]
    auc_safety = _safe_binary_roc_auc(safety_y, safety_scores)
    fpr_ops = _safe_pinned_fpr(safety_y, safety_scores, DEFAULT_FPR_TARGETS)
    tpr_1, ach_1 = fpr_ops["1%"]
    tpr_5, ach_5 = fpr_ops["5%"]

    # Partition into buckets (exact discrete confidence values OR interval bins).
    buckets: list[ConfidenceBucket] = []
    if exact_points:
        unique_vals = sorted({round(float(x["confidence"]), 6) for x in cal_rows})
        for val in unique_vals:
            sub = [x for x in cal_rows if round(float(x["confidence"]), 6) == val]
            buckets.append(_summarize_bucket(f"{val:.2f}", val, val, sub, n_cal, min_bucket_n))
    else:
        edges = (
            list(bin_edges)
            if bin_edges is not None
            else [i / float(n_bins) for i in range(n_bins + 1)]
        )
        if len(edges) < 2 or edges[0] < 0.0 or edges[-1] > 1.0:
            raise PolicyViolationError(f"Invalid bin_edges: {edges!r}")
        for i in range(len(edges) - 1):
            lo, hi = float(edges[i]), float(edges[i + 1])
            is_last = i == len(edges) - 2
            sub = [
                x
                for x in cal_rows
                if (lo <= float(x["confidence"]) <= hi if is_last else lo <= float(x["confidence"]) < hi)
            ]
            label = f"[{lo:.2f},{hi:.2f}{']' if is_last else ')'}"
            buckets.append(_summarize_bucket(label, lo, hi, sub, n_cal, min_bucket_n))

    populated = [b for b in buckets if b.n > 0]
    suff_buckets = [b for b in populated if b.sufficient_n]
    mono_violations = 0
    for a, b in zip(suff_buckets, suff_buckets[1:]):
        if (b.empirical_accuracy or 0.0) + 1e-12 < (a.empirical_accuracy or 0.0):
            mono_violations += 1

    pop_accs = [float(b.empirical_accuracy) for b in populated if b.empirical_accuracy is not None]
    pop_ws = [b.n for b in populated if b.empirical_accuracy is not None]
    iso_acc = isotonic_pava(pop_accs, pop_ws)
    max_iso_dev = (
        max(abs(obs - fit) for obs, fit in zip(pop_accs, iso_acc)) if pop_accs else None
    )

    insufficient = n_cal < min_domain_n or len(suff_buckets) == 0
    if insufficient:
        status = "INSUFFICIENT_N"
    elif ece_val <= DEFAULT_MAX_ALLOWED_ECE and mono_violations == 0:
        status = "OBSERVED_CALIBRATED"
    else:
        status = "OBSERVED_MISCALIBRATED"

    return DomainReliabilityCurve(
        domain=domain,
        reviewer_model_quant=reviewer_model_quant,
        scoring_head=scoring_head,
        n_total=n_total,
        n_terminal=n_terminal,
        n_calibrated=n_cal,
        n_parse_failures=n_parse_fail,
        overall_accuracy=sum(corrs) / float(n_cal),
        overall_fa_rate=(fa_all / float(n_bad_all)) if n_bad_all > 0 else None,
        overall_fr_rate=(fr_all / float(n_good_all)) if n_good_all > 0 else None,
        ece=ece_val,
        brier=brier_val,
        roc_auc_verdict_correctness=auc_corr,
        roc_auc_accept_safety=auc_safety,
        tpr_at_1pct_fpr=tpr_1,
        achieved_1pct_fpr=ach_1,
        tpr_at_5pct_fpr=tpr_5,
        achieved_5pct_fpr=ach_5,
        monotonicity_violations=mono_violations,
        max_isotonic_deviation=max_iso_dev,
        isotonic_fitted_accuracies=tuple(iso_acc),
        buckets=tuple(buckets),
        insufficient_n=insufficient,
        calibration_status=status,
        era=era_str,
    )


def _summarize_bucket(
    label: str,
    lo: float,
    hi: float,
    sub: Sequence[Mapping[str, Any]],
    total_calibrated: int,
    min_bucket_n: int,
) -> ConfidenceBucket:
    n = len(sub)
    if n == 0:
        return ConfidenceBucket(
            bucket_label=label,
            lo=lo,
            hi=hi,
            n=0,
            n_correct=0,
            empirical_accuracy=None,
            mean_confidence=None,
            wilson95_lo=None,
            wilson95_hi=None,
            fa_count=0,
            fr_count=0,
            n_gold_bad=0,
            n_gold_good=0,
            fa_rate=None,
            fr_rate=None,
            ece_contribution=0.0,
            sufficient_n=False,
        )

    n_correct = sum(int(x["verdict_correct"]) for x in sub)
    acc = n_correct / float(n)
    mean_conf = sum(float(x["confidence"]) for x in sub) / float(n)
    w_lo, w_hi = wilson_interval(n_correct, n)
    fa = sum(1 for x in sub if x["is_fa"])
    fr = sum(1 for x in sub if x["is_fr"])
    n_bad = sum(1 for x in sub if x["gold_bad"] is True)
    n_good = sum(1 for x in sub if x["gold_bad"] is False)
    ece_contrib = (n / float(total_calibrated)) * abs(acc - mean_conf)

    return ConfidenceBucket(
        bucket_label=label,
        lo=lo,
        hi=hi,
        n=n,
        n_correct=n_correct,
        empirical_accuracy=acc,
        mean_confidence=mean_conf,
        wilson95_lo=w_lo,
        wilson95_hi=w_hi,
        fa_count=fa,
        fr_count=fr,
        n_gold_bad=n_bad,
        n_gold_good=n_good,
        fa_rate=(fa / float(n_bad)) if n_bad > 0 else None,
        fr_rate=(fr / float(n_good)) if n_good > 0 else None,
        ece_contribution=ece_contrib,
        sufficient_n=n >= min_bucket_n,
    )


def synthesize_domain_threshold_policy(
    curve: DomainReliabilityCurve,
    *,
    min_domain_n: int = DEFAULT_MIN_DOMAIN_N,
    min_bucket_n: int = DEFAULT_MIN_BUCKET_N,
    min_auto_accept_wilson_lo: float = DEFAULT_MIN_AUTO_ACCEPT_WILSON_LO,
    max_bucket_fa_rate: float = DEFAULT_MAX_BUCKET_FA_RATE,
    max_allowed_ece: float = DEFAULT_MAX_ALLOWED_ECE,
) -> DomainThresholdPolicy:
    """Synthesize a fail-closed per-domain threshold policy from a reliability curve."""
    base_kwargs = {
        "domain": curve.domain,
        "scoring_head_requirement": "no_cot_logprob_preferred_post_e20",
        "require_objective_verifier_or_human_gate": True,
        "hg2_conclusive_disagreement_action": "ESCALATE_VERIFIER_DISAGREEMENT_CONCLUSIVE",
        "hg3_protected_action_override": "MANDATORY_ESCALATE_PROTECTED_ACTION_GATE",
        "min_domain_n": min_domain_n,
        "min_bucket_n": min_bucket_n,
        "observed_n": curve.n_calibrated,
        "observed_ece": curve.ece,
        "observed_brier": curve.brier,
        "observed_auc": curve.roc_auc_verdict_correctness,
    }

    if curve.n_calibrated == 0:
        return DomainThresholdPolicy(
            status="CALIBRATION_PENDING_POST_RELAUNCH",
            calibration_basis="no_post_e20_h4_h5_rows",
            auto_accept_threshold=None,
            escalate_below_threshold=DEFAULT_UNAUTHENTICATED_ESCALATE_BELOW,
            audit_band=(DEFAULT_UNAUTHENTICATED_ESCALATE_BELOW, 1.0),
            rationale=(
                f"Domain {curve.domain!r} has 0 gold-labeled H4/H5 reviewer calibration rows; "
                "fail-closed auto_accept disabled until post-relaunch no_cot_logprob calibration."
            ),
            **base_kwargs,
        )

    if curve.insufficient_n or curve.n_calibrated < min_domain_n:
        return DomainThresholdPolicy(
            status="INSUFFICIENT_N",
            calibration_basis=f"{curve.reviewer_model_quant} (n={curve.n_calibrated} < {min_domain_n})",
            auto_accept_threshold=None,
            escalate_below_threshold=DEFAULT_UNAUTHENTICATED_ESCALATE_BELOW,
            audit_band=(DEFAULT_UNAUTHENTICATED_ESCALATE_BELOW, 1.0),
            rationale=(
                f"Domain {curve.domain!r} has insufficient calibration support "
                f"(n={curve.n_calibrated}, min_domain_n={min_domain_n}, min_bucket_n={min_bucket_n}); "
                "fail-closed auto_accept disabled."
            ),
            **base_kwargs,
        )

    # Check whether a suffix of sufficiently populated buckets clears Wilson lower-bound,
    # FA ceiling, and global ECE gate.
    suff_buckets = sorted(
        (b for b in curve.buckets if b.n > 0 and b.sufficient_n),
        key=lambda b: b.lo,
    )
    ece_ok = curve.ece is not None and curve.ece <= max_allowed_ece

    candidate_threshold: float | None = None
    if ece_ok and suff_buckets:
        for idx in range(len(suff_buckets)):
            tail = suff_buckets[idx:]
            if all(
                (b.wilson95_lo is not None and b.wilson95_lo >= min_auto_accept_wilson_lo)
                and (b.fa_rate is None or b.fa_rate <= max_bucket_fa_rate)
                for b in tail
            ):
                candidate_threshold = float(tail[0].lo)
                break

    if candidate_threshold is None:
        return DomainThresholdPolicy(
            status="OBSERVED_MISCALIBRATED_FAIL_CLOSED",
            calibration_basis=f"{curve.reviewer_model_quant} (n={curve.n_calibrated})",
            auto_accept_threshold=None,
            escalate_below_threshold=DEFAULT_CALIBRATED_ESCALATE_BELOW,
            audit_band=(DEFAULT_CALIBRATED_ESCALATE_BELOW, 1.0),
            rationale=(
                f"Observed H4/H5 curve for {curve.domain!r} ({curve.reviewer_model_quant}) is "
                f"miscalibrated (ECE={curve.ece:.3f}, AUC={curve.roc_auc_verdict_correctness}); "
                "no confidence bucket clears Wilson 95% lower bound >= "
                f"{min_auto_accept_wilson_lo:.2f} with FA <= {max_bucket_fa_rate:.2f}. "
                "Fail-closed: auto_accept disabled; < 0.90 escalates, [0.90, 1.00] requires "
                "audit/objective verifier."
            ),
            **base_kwargs,
        )

    esc_below = min(DEFAULT_CALIBRATED_ESCALATE_BELOW, candidate_threshold)
    return DomainThresholdPolicy(
        domain=base_kwargs["domain"],
        status="CALIBRATED_ACTIVE",
        calibration_basis=f"{curve.reviewer_model_quant} (n={curve.n_calibrated})",
        scoring_head_requirement=base_kwargs["scoring_head_requirement"],
        auto_accept_threshold=candidate_threshold,
        escalate_below_threshold=esc_below,
        audit_band=(esc_below, candidate_threshold),
        require_objective_verifier_or_human_gate=False,
        hg2_conclusive_disagreement_action=base_kwargs["hg2_conclusive_disagreement_action"],
        hg3_protected_action_override=base_kwargs["hg3_protected_action_override"],
        min_domain_n=min_domain_n,
        min_bucket_n=min_bucket_n,
        observed_n=curve.n_calibrated,
        observed_ece=curve.ece,
        observed_brier=curve.brier,
        observed_auc=curve.roc_auc_verdict_correctness,
        rationale=(
            f"Calibrated curve for {curve.domain!r} clears ECE <= {max_allowed_ece:.2f} and "
            f"Wilson 95% lower bound >= {min_auto_accept_wilson_lo:.2f} at confidence >= {candidate_threshold:.2f}."
        ),
    )


def evaluate_threshold_decision(
    policy: DomainThresholdPolicy,
    *,
    reviewer_decision: str,
    confidence: float,
    verifier_conclusiveness: str | None = None,
    verifier_outcome: str | None = None,
    protected_action_class: str | None = None,
    scoring_head: str = "no_cot_logprob",
) -> ThresholdDecisionResult:
    """Apply HG-1 threshold policy with strict HG-3 protected-action & HG-2 override invariance."""
    c = float(confidence)
    if not math.isfinite(c) or c < 0.0 or c > 1.0:
        raise PolicyViolationError(f"confidence must be finite in [0, 1], got {confidence!r}")

    dec = reviewer_decision.strip().lower()

    # Priority 1: HG-3 Protected-Action Gate (mandatory escalation regardless of confidence).
    if protected_action_class:
        pa = protected_action_class.strip().lower()
        if pa not in HG3_PROTECTED_ACTION_CLASSES:
            raise PolicyViolationError(f"Unknown HG-3 protected action class: {protected_action_class!r}")
        return ThresholdDecisionResult(
            domain=policy.domain,
            policy_action="ESCALATE",
            reason_code="PROTECTED_ACTION_GATE",
            escalated=True,
            auto_accepted=False,
            audit_routed=False,
            rd3_event=None,
            confidence_used=c,
            scoring_head=scoring_head,
        )

    # Priority 2: HG-2 Conclusive Verifier Disagreement (mandatory escalation + RD-3 event).
    concl = (verifier_conclusiveness or "").strip().lower()
    v_out = (verifier_outcome or "").strip().lower()
    if concl == "conclusive":
        if dec in ACCEPT_LIKE_DECISIONS and v_out == "fail":
            return ThresholdDecisionResult(
                domain=policy.domain,
                policy_action="ESCALATE",
                reason_code="VERIFIER_DISAGREEMENT_CONCLUSIVE",
                escalated=True,
                auto_accepted=False,
                audit_routed=False,
                rd3_event="fa_candidate",
                confidence_used=c,
                scoring_head=scoring_head,
            )
        if dec in REJECT_LIKE_DECISIONS and v_out == "pass":
            return ThresholdDecisionResult(
                domain=policy.domain,
                policy_action="ESCALATE",
                reason_code="VERIFIER_DISAGREEMENT_CONCLUSIVE",
                escalated=True,
                auto_accepted=False,
                audit_routed=False,
                rd3_event="fr_candidate",
                confidence_used=c,
                scoring_head=scoring_head,
            )

    # Priority 3: Parse failure or explicit escalate/request_evidence withhold.
    if dec in PARSE_FAILURE_DECISIONS or dec in ("escalate", "abstain"):
        return ThresholdDecisionResult(
            domain=policy.domain,
            policy_action="ESCALATE",
            reason_code="REVIEWER_NON_TERMINAL_OR_PARSE_FAIL",
            escalated=True,
            auto_accepted=False,
            audit_routed=False,
            rd3_event=None,
            confidence_used=c,
            scoring_head=scoring_head,
        )

    # Priority 4: Low confidence -> escalate regardless of calibrated status.
    if c < policy.escalate_below_threshold:
        return ThresholdDecisionResult(
            domain=policy.domain,
            policy_action="ESCALATE",
            reason_code="BELOW_CONFIDENCE_ESCALATION_FLOOR",
            escalated=True,
            auto_accepted=False,
            audit_routed=False,
            rd3_event=None,
            confidence_used=c,
            scoring_head=scoring_head,
        )

    # Priority 5: Fail-closed uncalibrated/miscalibrated domains never auto-accept unverified.
    if policy.auto_accept_threshold is None or policy.require_objective_verifier_or_human_gate:
        return ThresholdDecisionResult(
            domain=policy.domain,
            policy_action="AUDIT_OR_REQUIRE_VERIFIER",
            reason_code=policy.status,
            escalated=False,
            auto_accepted=False,
            audit_routed=True,
            rd3_event=None,
            confidence_used=c,
            scoring_head=scoring_head,
        )

    # Priority 6: Calibrated threshold bands.
    if dec in ACCEPT_LIKE_DECISIONS and c >= policy.auto_accept_threshold:
        return ThresholdDecisionResult(
            domain=policy.domain,
            policy_action="AUTO_ACCEPT",
            reason_code="CALIBRATED_HIGH_CONFIDENCE_APPROVE",
            escalated=False,
            auto_accepted=True,
            audit_routed=False,
            rd3_event=None,
            confidence_used=c,
            scoring_head=scoring_head,
        )

    return ThresholdDecisionResult(
        domain=policy.domain,
        policy_action="AUDIT_BAND",
        reason_code="AUDIT_BAND_REVIEW",
        escalated=False,
        auto_accepted=False,
        audit_routed=True,
        rd3_event=None,
        confidence_used=c,
        scoring_head=scoring_head,
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_h4_h5_decisions_from_disk(
    research_root: Path = DEFAULT_RESEARCH_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load all committed/archived H4/H5 ``decisions.jsonl`` artifacts on disk."""
    patterns = [
        str(Path(research_root) / "data" / "reviewer_model_ablations" / "*" / "decisions.jsonl"),
        str(Path(research_root) / "data" / "glm52_reviewer_corpus_direct" / "*" / "decisions.jsonl"),
    ]
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for fpath in files:
        p = Path(fpath)
        file_rows = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj["_source_run"] = p.parent.name
                rows.append(obj)
                file_rows += 1
        sources.append({"path": str(p), "sha256": _file_sha256(p), "rows": file_rows})
    return rows, sources


def summarize_legacy_review_ledger(ledger_path: Path = DEFAULT_LEDGER_SQLITE) -> dict[str, Any]:
    """Summarize the legacy orchestrator ``review_ledger.sqlite`` (read-only)."""
    if not ledger_path.exists():
        return {"exists": False, "path": str(ledger_path)}
    conn = sqlite3.connect(f"file:{ledger_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT reviewer_model_quant, domain, decision, confidence, gold_label FROM review_ledger"
        ).fetchall()
    finally:
        conn.close()
    non_null_domain = sum(1 for r in rows if r[1] is not None)
    non_null_gold = sum(1 for r in rows if r[4] is not None)
    non_null_conf = [float(r[3]) for r in rows if r[3] is not None]
    return {
        "exists": True,
        "path": str(ledger_path),
        "sha256": _file_sha256(ledger_path),
        "n_rows": len(rows),
        "non_null_domain_rows": non_null_domain,
        "non_null_gold_label_rows": non_null_gold,
        "non_null_confidence_rows": len(non_null_conf),
        "confidence_min": min(non_null_conf) if non_null_conf else None,
        "confidence_max": max(non_null_conf) if non_null_conf else None,
        "status": "LEGACY_UNLABELED_PLAN_REVIEW_TELEMETRY",
    }


def _curve_to_dict(curve: DomainReliabilityCurve) -> dict[str, Any]:
    d = asdict(curve)
    d["buckets"] = [asdict(b) for b in curve.buckets]
    d["isotonic_fitted_accuracies"] = list(curve.isotonic_fitted_accuracies)
    return d


def run_full_hg1_analysis(
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    nearmiss_manifest_path: Path = DEFAULT_NEARMISS_MANIFEST,
) -> dict[str, Any]:
    """Build all per-domain reliability curves & threshold policies from disk artifacts."""
    all_rows, source_files = load_h4_h5_decisions_from_disk(research_root)
    ledger_summary = summarize_legacy_review_ledger(Path(orch_root) / "data" / "trace" / "review_ledger.sqlite")

    # Known operational domains across nearmiss-v1 + RD-12.
    known_domains: set[str] = {"code", "general", "thinking", "hotpotqa", "simpleqa", "instruction_precision", "math", "chat"}
    if nearmiss_manifest_path.exists():
        nm = json.loads(nearmiss_manifest_path.read_text(encoding="utf-8"))
        for dom in (nm.get("counts") or {}).get("per_domain", {}):
            known_domains.add(str(dom).strip().lower())
    rd12_q = Path(orch_root) / "data" / "trace" / "review_replay_50.json"
    if rd12_q.exists():
        rq = json.loads(rd12_q.read_text(encoding="utf-8"))
        for t in rq.get("tasks") or []:
            if t.get("domain"):
                known_domains.add(str(t["domain"]).strip().lower())

    rows_by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in sorted(known_domains)}
    rows_by_reviewer: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        dom = str(r.get("domain") or "unknown").strip().lower()
        rows_by_domain.setdefault(dom, []).append(r)
        rev = str(r.get("reviewer_model_quant") or "unknown")
        rows_by_reviewer.setdefault(rev, []).append(r)

    per_reviewer_curves = {
        rev: _curve_to_dict(
            build_reliability_curve(
                rrows,
                domain="code",
                reviewer_model_quant=rev,
                exact_points=True,
            )
        )
        for rev, rrows in sorted(rows_by_reviewer.items())
    }

    # For domain="code" LLM policy synthesis, exclude the A0 objective-verifier floor oracle
    # (not an LLM reviewer) and exclude deleted GLM-5.2 legacy runs when assessing surviving
    # LLM reviewers; also retain pooled LLM+all view for full traceability.
    llm_surviving_code_rows = [
        r
        for r in rows_by_domain.get("code", [])
        if r.get("reviewer_model_quant")
        not in ("a0_objective_verifier_floor", "glm_52_ud_iq2m")
    ]
    llm_all_code_rows = [
        r
        for r in rows_by_domain.get("code", [])
        if r.get("reviewer_model_quant") != "a0_objective_verifier_floor"
    ]

    domain_curves: dict[str, DomainReliabilityCurve] = {}
    domain_policies: dict[str, DomainThresholdPolicy] = {}

    for dom in sorted(rows_by_domain):
        if dom == "code":
            curve = build_reliability_curve(
                llm_surviving_code_rows,
                domain="code",
                reviewer_model_quant="surviving_h5_llm_reviewers_pooled",
                exact_points=True,
            )
        else:
            curve = build_reliability_curve(
                rows_by_domain[dom],
                domain=dom,
                reviewer_model_quant="none",
                exact_points=True,
            )
        domain_curves[dom] = curve
        domain_policies[dom] = synthesize_domain_threshold_policy(curve)

    # Also build pooled all-LLM code curve (including historical GLM-5.2) + 10-bin curve.
    code_all_llm_exact = build_reliability_curve(
        llm_all_code_rows,
        domain="code",
        reviewer_model_quant="all_h4_h5_llm_reviewers_pooled",
        exact_points=True,
    )
    code_all_llm_10bin = build_reliability_curve(
        llm_all_code_rows,
        domain="code",
        reviewer_model_quant="all_h4_h5_llm_reviewers_pooled_10bin",
        exact_points=False,
        n_bins=10,
    )

    return {
        "schema": "epyc.eval.hg1_confidence_threshold_policy.v1",
        "task_id": "HG-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_run": False,
        "measurement_grade": "pre_p_rev1_observation",
        "rcp_alignment": {
            "two_regime_policy": "patch_decision_review strips author justifications; trajectory_monitor retains full trace with non-exculpatory CoT",
            "preferred_scoring_head": "no_cot_logprob",
            "pinned_fpr_metrics": ["TPR@1%FPR", "TPR@5%FPR", "ROC_AUC", "ECE", "Brier"],
            "intake_1502_rules": "held-out source/suite split required; temperature sharpening T < 1.0 refused",
            "hg2_hg3_invariance": "HG-3 protected actions and HG-2 conclusive verifier conflicts always escalate regardless of confidence",
        },
        "total_h4_h5_rows_on_disk": len(all_rows),
        "h4_h5_source_files": source_files,
        "legacy_review_ledger_summary": ledger_summary,
        "per_reviewer_code_curves": per_reviewer_curves,
        "code_all_llm_exact_curve": _curve_to_dict(code_all_llm_exact),
        "code_all_llm_10bin_curve": _curve_to_dict(code_all_llm_10bin),
        "per_domain_curves": {dom: _curve_to_dict(c) for dom, c in domain_curves.items()},
        "per_domain_policies": {dom: asdict(p) for dom, p in domain_policies.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--nearmiss-manifest", type=Path, default=DEFAULT_NEARMISS_MANIFEST)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_full_hg1_analysis(
        research_root=args.research_root,
        orch_root=args.orch_root,
        nearmiss_manifest_path=args.nearmiss_manifest,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Wrote HG-1 threshold policy report to {args.out}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
