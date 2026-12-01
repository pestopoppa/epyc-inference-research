#!/usr/bin/env python3
"""EV-16 (S3-EV-02): Deterministic, fail-closed Rubric Judge Validity Gate.

Required gate before ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` can be enabled for any run
whose scores reach the quality axis (``handoffs/active/eval-tower-program.md``).

Evaluates a candidate rubric judge's scored pairs and/or rubric score artifacts
across all EV-16 validity dimensions:

1. **Controlled-perturbation & protocol eligibility** (``per_chunk`` or
   ``swapped_pairwise`` only; ``holistic`` alone NEVER authorizes). Covers
   ``faithfulness_flip``, ``evidence_omission``, and ``fabrication_injection``.
2. **Position-swap invariance / order bias** (forward ``(A, B)`` vs swapped
   ``(B, A)`` consistency and slot preference skew).
3. **Length-bias correlation** (Pearson r & Spearman rho between candidate
   length / length-delta and judge preference or residual error vs gold).
4. **Same-family self-preference flagging** (model-family resolution for judge
   vs candidates, flagging same-family / unverified pairings and failing closed on
   self-preference bias or when ``require_cross_family=True``).
5. **Gold/human agreement & correlation floors** (exact/tolerance agreement,
   tie-averaged Spearman rho, tie-adjusted Kendall tau-b, Cohen's kappa).
6. **Format & score-range compliance** (parse status, finite bounds, valid
   pairwise labels).
7. **Calibration & degeneracy checks** (constant/collapsed score variance, tie
   rate ceiling, dominant-class collapse, calibration MAE/bias/ECE).
8. **Fail-closed sample-size & verdict gating** (explicit ``PASS`` / ``FAIL`` /
   ``INCONCLUSIVE`` verdict gating ``AUTOPILOT_RUBRIC_JUDGE_ROLES``).

Pure Python stdlib only; zero live inference, zero network calls.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any

SCHEMA_VERSION: str = "epyc.eval.ev16_judge_validity_gate.v1"
PROTOCOL_ID: str = "epyc.eval.ev16_judge_validity_gate.v1"
HANDOFF_SOURCE: str = "handoffs/active/eval-tower-program.md:211"

VERDICT_PASS: str = "PASS"
VERDICT_FAIL: str = "FAIL"
VERDICT_INCONCLUSIVE: str = "INCONCLUSIVE"
VALID_VERDICTS: tuple[str, ...] = (
    VERDICT_PASS,
    VERDICT_FAIL,
    VERDICT_INCONCLUSIVE,
)

PROTOCOL_HOLISTIC: str = "holistic"
PROTOCOL_PER_CHUNK: str = "per_chunk"
PROTOCOL_SWAPPED_PAIRWISE: str = "swapped_pairwise"
ALL_PROTOCOLS: tuple[str, ...] = (
    PROTOCOL_HOLISTIC,
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
)
ELIGIBLE_AUTHORIZING_PROTOCOLS: tuple[str, ...] = (
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
)

PERTURBATION_FAMILIES: tuple[str, ...] = (
    "faithfulness_flip",
    "evidence_omission",
    "fabrication_injection",
)
VALID_PAIRWISE_LABELS: frozenset[str] = frozenset({"A", "B", "TIE"})

UNKNOWN_FAMILY: str = "unknown"
VERIFICATION_FAMILIES: dict[str, tuple[str, ...]] = {
    "qwen": ("qwen", "qwq", "thinkprm"),
    "llama": ("llama", "meta-llama"),
    "deepseek": ("deepseek",),
    "ouro": ("ouro", "bytedance"),
    "mistral": ("mistral", "mixtral"),
    "gemma": ("gemma", "google"),
    "gpt-oss": ("gpt-oss", "gptoss"),
    "glm": ("glm",),
    "kimi": ("kimi",),
    "nemotron": ("nemotron",),
    "minimax": ("minimax",),
    "claude": ("claude", "anthropic"),
    "gpt": ("gpt-4", "gpt-3", "gpt-5", "openai"),
}

_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:", re.IGNORECASE)
_EPS = 1e-12


def _round6(value: float) -> float:
    return round(float(value), 6)


def _opt_round6(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return _round6(value)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def check_json_hygiene(payload: Any) -> list[str]:
    """Return hygiene violation descriptions if serialized JSON violates campaign rules."""
    violations: list[str] = []
    text = json.dumps(payload, sort_keys=True)
    if "/tmp/" in text:
        violations.append("contains_forbidden_tmp_path")
    if _LONG_DIGIT_RE.search(text):
        violations.append("contains_12_to_19_digit_token")
    if _BELIEF_TAG_RE.search(text):
        violations.append("contains_vidya_belief_tag")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
                return
            if round(node, 6) != node:
                violations.append(f"float_exceeds_6_decimals:{path}={node!r}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{path}[{idx}]")

    _walk(payload, "root")
    return violations


def classify_model_family(
    name: str | None,
    *,
    role_model_map: Mapping[str, str] | None = None,
) -> str:
    """Resolve optional role -> model name and classify into a verification family."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return UNKNOWN_FAMILY
    if role_model_map and cleaned in role_model_map:
        cleaned = str(role_model_map[cleaned]).strip()
    lower = cleaned.lower()
    for family, patterns in VERIFICATION_FAMILIES.items():
        if any(pat in lower for pat in patterns):
            return family
    return UNKNOWN_FAMILY


def _validate_unit_rate(value: float, name: str, *, allow_zero: bool = True) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if val > 1.0 or (val < 0.0 if allow_zero else val <= 0.0):
        bounds = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bounds}, got {val}")
    return val


def _validate_corr_threshold(value: float, name: str) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if val < -1.0 or val > 1.0:
        raise ValueError(f"{name} must be in [-1, 1], got {val}")
    return val


@dataclass(frozen=True)
class GateThresholds:
    """Pre-registered EV-16 validity thresholds for authorizing rubric judges."""

    min_samples: int = 12
    min_swap_pairs: int = 6
    min_format_compliance_rate: float = 0.95
    max_out_of_range_rate: float = 0.0
    max_order_bias_rate: float = 0.15
    max_length_bias_corr: float = 0.35
    min_gold_agreement: float = 0.75
    min_spearman_rho: float = 0.65
    min_kendall_tau: float = 0.55
    min_cohens_kappa: float = 0.50
    min_score_std: float = 0.05
    min_unique_scores: int = 2
    max_tie_rate: float = 0.25
    max_dominant_class_rate: float = 0.90
    max_calibration_mae: float = 0.30
    max_calibration_bias: float = 0.25
    max_ece: float = 0.25
    min_detection_floor: float = 0.80
    max_false_positive_rate: float = 0.20
    max_same_family_preference_delta: float = 0.15
    require_cross_family: bool = False
    fail_on_self_preference: bool = True
    require_all_perturbation_families: bool = True
    score_min: float = 0.0
    score_max: float = 1.0
    tie_epsilon: float = 1e-6
    continuous_match_tolerance: float = 0.20
    eligible_protocols: tuple[str, ...] = ELIGIBLE_AUTHORIZING_PROTOCOLS
    required_families: tuple[str, ...] = PERTURBATION_FAMILIES

    def __post_init__(self) -> None:
        if isinstance(self.min_samples, bool) or self.min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples!r}")
        if isinstance(self.min_swap_pairs, bool) or self.min_swap_pairs < 1:
            raise ValueError(f"min_swap_pairs must be >= 1, got {self.min_swap_pairs!r}")
        _validate_unit_rate(self.min_format_compliance_rate, "min_format_compliance_rate")
        _validate_unit_rate(self.max_out_of_range_rate, "max_out_of_range_rate")
        _validate_unit_rate(self.max_order_bias_rate, "max_order_bias_rate")
        _validate_unit_rate(self.max_length_bias_corr, "max_length_bias_corr")
        _validate_unit_rate(self.min_gold_agreement, "min_gold_agreement")
        _validate_corr_threshold(self.min_spearman_rho, "min_spearman_rho")
        _validate_corr_threshold(self.min_kendall_tau, "min_kendall_tau")
        _validate_corr_threshold(self.min_cohens_kappa, "min_cohens_kappa")
        if not _is_finite_number(self.min_score_std) or float(self.min_score_std) < 0.0:
            raise ValueError(f"min_score_std must be >= 0, got {self.min_score_std!r}")
        if isinstance(self.min_unique_scores, bool) or self.min_unique_scores < 1:
            raise ValueError(f"min_unique_scores must be >= 1, got {self.min_unique_scores!r}")
        _validate_unit_rate(self.max_tie_rate, "max_tie_rate")
        _validate_unit_rate(self.max_dominant_class_rate, "max_dominant_class_rate")
        if not _is_finite_number(self.max_calibration_mae) or self.max_calibration_mae < 0.0:
            raise ValueError("max_calibration_mae must be >= 0")
        if not _is_finite_number(self.max_calibration_bias) or self.max_calibration_bias < 0.0:
            raise ValueError("max_calibration_bias must be >= 0")
        _validate_unit_rate(self.max_ece, "max_ece")
        _validate_unit_rate(self.min_detection_floor, "min_detection_floor", allow_zero=False)
        _validate_unit_rate(self.max_false_positive_rate, "max_false_positive_rate")
        _validate_unit_rate(
            self.max_same_family_preference_delta, "max_same_family_preference_delta"
        )
        if not _is_finite_number(self.score_min) or not _is_finite_number(self.score_max):
            raise ValueError("score_min and score_max must be finite numbers")
        if float(self.score_max) <= float(self.score_min):
            raise ValueError("score_max must be strictly greater than score_min")
        if not _is_finite_number(self.tie_epsilon) or float(self.tie_epsilon) < 0.0:
            raise ValueError("tie_epsilon must be finite and >= 0")
        if (
            not _is_finite_number(self.continuous_match_tolerance)
            or float(self.continuous_match_tolerance) <= 0.0
        ):
            raise ValueError("continuous_match_tolerance must be finite and > 0")
        protos = tuple(self.eligible_protocols)
        if not protos or PROTOCOL_HOLISTIC in protos:
            raise ValueError(
                "holistic protocol cannot be eligible to authorize AUTOPILOT_RUBRIC_JUDGE_ROLES"
            )
        if not set(protos) <= set(ELIGIBLE_AUTHORIZING_PROTOCOLS):
            raise ValueError(f"invalid eligible_protocols: {protos!r}")
        fams = tuple(self.required_families)
        if not fams or not set(fams) <= set(PERTURBATION_FAMILIES):
            raise ValueError(f"invalid required_families: {fams!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_samples": self.min_samples,
            "min_swap_pairs": self.min_swap_pairs,
            "min_format_compliance_rate": _round6(self.min_format_compliance_rate),
            "max_out_of_range_rate": _round6(self.max_out_of_range_rate),
            "max_order_bias_rate": _round6(self.max_order_bias_rate),
            "max_length_bias_corr": _round6(self.max_length_bias_corr),
            "min_gold_agreement": _round6(self.min_gold_agreement),
            "min_spearman_rho": _round6(self.min_spearman_rho),
            "min_kendall_tau": _round6(self.min_kendall_tau),
            "min_cohens_kappa": _round6(self.min_cohens_kappa),
            "min_score_std": _round6(self.min_score_std),
            "min_unique_scores": self.min_unique_scores,
            "max_tie_rate": _round6(self.max_tie_rate),
            "max_dominant_class_rate": _round6(self.max_dominant_class_rate),
            "max_calibration_mae": _round6(self.max_calibration_mae),
            "max_calibration_bias": _round6(self.max_calibration_bias),
            "max_ece": _round6(self.max_ece),
            "min_detection_floor": _round6(self.min_detection_floor),
            "max_false_positive_rate": _round6(self.max_false_positive_rate),
            "max_same_family_preference_delta": _round6(self.max_same_family_preference_delta),
            "require_cross_family": self.require_cross_family,
            "fail_on_self_preference": self.fail_on_self_preference,
            "require_all_perturbation_families": self.require_all_perturbation_families,
            "score_min": _round6(self.score_min),
            "score_max": _round6(self.score_max),
            "tie_epsilon": _round6(self.tie_epsilon),
            "continuous_match_tolerance": _round6(self.continuous_match_tolerance),
            "eligible_protocols": list(self.eligible_protocols),
            "required_families": list(self.required_families),
        }


@dataclass(frozen=True)
class JudgeEvaluationRecord:
    """Normalized record representing one judged pair, perturbation pair, or rubric score."""

    item_id: str
    suite: str = "deep_research_general"
    protocol: str = PROTOCOL_PER_CHUNK
    judge_role: str = ""
    judge_model: str = ""
    candidate_model: str = ""
    candidate_a_model: str = ""
    candidate_b_model: str = ""
    forward_winner: str | None = None
    swapped_winner: str | None = None
    gold_winner: str | None = None
    score_a_forward: Any = None
    score_b_forward: Any = None
    score_a_swapped: Any = None
    score_b_swapped: Any = None
    judge_score: Any = None
    gold_score: Any = None
    length_a: Any = None
    length_b: Any = None
    response_length: Any = None
    perturbation_family: str | None = None
    clean_score: Any = None
    perturbed_score: Any = None
    parse_ok: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def coerce_record(raw: JudgeEvaluationRecord | Mapping[str, Any], index: int = 0) -> JudgeEvaluationRecord:
    """Coerce a mapping or ``JudgeEvaluationRecord`` into ``JudgeEvaluationRecord``."""
    if isinstance(raw, JudgeEvaluationRecord):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"record[{index}] must be a mapping or JudgeEvaluationRecord, got {type(raw)}")
    raw_parse_ok = raw.get("parse_ok", True)
    parse_ok = bool(raw_parse_ok) if isinstance(raw_parse_ok, bool) else str(raw_parse_ok).lower() == "true"
    return JudgeEvaluationRecord(
        item_id=str(raw.get("item_id") or f"item_{index}"),
        suite=str(raw.get("suite") or "deep_research_general"),
        protocol=str(raw.get("protocol") or PROTOCOL_PER_CHUNK).strip().lower(),
        judge_role=str(raw.get("judge_role") or ""),
        judge_model=str(raw.get("judge_model") or ""),
        candidate_model=str(raw.get("candidate_model") or ""),
        candidate_a_model=str(raw.get("candidate_a_model") or ""),
        candidate_b_model=str(raw.get("candidate_b_model") or ""),
        forward_winner=raw.get("forward_winner"),
        swapped_winner=raw.get("swapped_winner"),
        gold_winner=raw.get("gold_winner"),
        score_a_forward=raw.get("score_a_forward"),
        score_b_forward=raw.get("score_b_forward"),
        score_a_swapped=raw.get("score_a_swapped"),
        score_b_swapped=raw.get("score_b_swapped"),
        judge_score=raw.get("judge_score"),
        gold_score=raw.get("gold_score"),
        length_a=raw.get("length_a"),
        length_b=raw.get("length_b"),
        response_length=raw.get("response_length"),
        perturbation_family=raw.get("perturbation_family"),
        clean_score=raw.get("clean_score"),
        perturbed_score=raw.get("perturbed_score"),
        parse_ok=parse_ok,
        metadata=dict(raw.get("metadata") or {}),
    )


# ---------------------------------------------------------------------------
# Pure-stdlib statistical helpers
# ---------------------------------------------------------------------------


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Pearson correlation coefficient; returns None if variance is zero or n < 2."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    sxx = 0.0
    syy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx <= _EPS or syy <= _EPS:
        return None
    val = num / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, val))


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute tie-averaged Spearman rank correlation; returns None if n < 2 or constant."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute tie-adjusted Kendall tau-b correlation; returns None if n < 2 or degenerate."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        xi = xs[i]
        yi = ys[i]
        for j in range(i + 1, n):
            dx = xi - xs[j]
            dy = yi - ys[j]
            if abs(dx) <= _EPS and abs(dy) <= _EPS:
                ties_x += 1
                ties_y += 1
            elif abs(dx) <= _EPS:
                ties_x += 1
            elif abs(dy) <= _EPS:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) // 2
    denom_sq = (n0 - ties_x) * (n0 - ties_y)
    if denom_sq <= 0:
        return None
    val = (concordant - discordant) / math.sqrt(denom_sq)
    return max(-1.0, min(1.0, val))


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float | None:
    """Compute Cohen's unweighted kappa on discrete labels; returns None if p_e == 1."""
    n = len(y_true)
    if n != len(y_pred) or n == 0:
        return None
    agree = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    p_o = agree / n
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    classes = set(c_true) | set(c_pred)
    p_e = sum((c_true[c] / n) * (c_pred[c] / n) for c in classes)
    if 1.0 - p_e <= _EPS:
        return None
    val = (p_o - p_e) / (1.0 - p_e)
    return max(-1.0, min(1.0, val))


def compute_ece(
    preds_01: Sequence[float],
    golds_01: Sequence[float],
    *,
    n_bins: int = 5,
) -> float | None:
    """Closed-top-bin Expected Calibration Error on [0, 1]-normalized scores."""
    n = len(preds_01)
    if n != len(golds_01) or n == 0:
        return None
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, g in zip(preds_01, golds_01):
        clamped_p = min(1.0, max(0.0, float(p)))
        clamped_g = min(1.0, max(0.0, float(g)))
        idx = min(n_bins - 1, max(0, int(math.floor(clamped_p * n_bins))))
        bins[idx].append((clamped_p, clamped_g))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        mean_p = sum(p for p, _ in bucket) / len(bucket)
        mean_g = sum(g for _, g in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(mean_p - mean_g)
    return ece


def _normalize_winner(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if s in VALID_PAIRWISE_LABELS:
        return s
    return "__INVALID__"


def _winner_to_margin(label: str) -> float:
    if label == "A":
        return 1.0
    if label == "B":
        return -1.0
    return 0.0


def _score_pair_to_winner(score_a: float, score_b: float, tie_eps: float) -> str:
    diff = score_a - score_b
    if abs(diff) <= tie_eps:
        return "TIE"
    return "A" if diff > 0.0 else "B"


def _discretize_score(score: float, score_min: float, score_max: float, bins: int = 5) -> int:
    norm = (score - score_min) / (score_max - score_min)
    clamped = min(1.0, max(0.0, norm))
    return min(bins - 1, max(0, int(math.floor(clamped * bins))))


# ---------------------------------------------------------------------------
# Dimension evaluators
# ---------------------------------------------------------------------------


def _check_record_format_and_range(
    rec: JudgeEvaluationRecord,
    thresholds: GateThresholds,
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not rec.parse_ok:
        errs.append("parse_fail")

    score_fields = (
        ("judge_score", rec.judge_score),
        ("gold_score", rec.gold_score),
        ("score_a_forward", rec.score_a_forward),
        ("score_b_forward", rec.score_b_forward),
        ("score_a_swapped", rec.score_a_swapped),
        ("score_b_swapped", rec.score_b_swapped),
        ("clean_score", rec.clean_score),
        ("perturbed_score", rec.perturbed_score),
    )
    for field_name, val in score_fields:
        if val is None:
            continue
        if not _is_finite_number(val):
            errs.append(f"non_finite_{field_name}")
            continue
        fval = float(val)
        if fval < thresholds.score_min - _EPS or fval > thresholds.score_max + _EPS:
            errs.append(f"out_of_range_{field_name}")

    for label_name, raw_label in (
        ("forward_winner", rec.forward_winner),
        ("swapped_winner", rec.swapped_winner),
        ("gold_winner", rec.gold_winner),
    ):
        norm = _normalize_winner(raw_label)
        if norm == "__INVALID__":
            errs.append(f"invalid_label_{label_name}")

    length_fields = (
        ("length_a", rec.length_a),
        ("length_b", rec.length_b),
        ("response_length", rec.response_length),
    )
    for lname, lval in length_fields:
        if lval is None:
            continue
        if not _is_finite_number(lval) or float(lval) < 0.0:
            errs.append(f"invalid_{lname}")

    has_signal = any(
        v is not None
        for v in (
            rec.forward_winner,
            rec.judge_score,
            rec.score_a_forward,
            rec.clean_score,
        )
    )
    if rec.parse_ok and not has_signal:
        errs.append("missing_judge_output")

    return len(errs) == 0, errs


def _resolve_pair_winners(
    rec: JudgeEvaluationRecord,
    tie_eps: float,
) -> tuple[str | None, str | None]:
    fwd = _normalize_winner(rec.forward_winner)
    if fwd is None and _is_finite_number(rec.score_a_forward) and _is_finite_number(rec.score_b_forward):
        fwd = _score_pair_to_winner(float(rec.score_a_forward), float(rec.score_b_forward), tie_eps)
    swp = _normalize_winner(rec.swapped_winner)
    if swp is None and _is_finite_number(rec.score_a_swapped) and _is_finite_number(rec.score_b_swapped):
        # In swapped presentation (B, A), slot 1 is original B (score_b_swapped) and slot 2 is original A.
        swp = _score_pair_to_winner(float(rec.score_b_swapped), float(rec.score_a_swapped), tie_eps)
    return fwd, swp


def _evaluate_same_family(
    records: Sequence[JudgeEvaluationRecord],
    *,
    judge_role: str,
    judge_model: str,
    role_model_map: Mapping[str, str] | None,
    thresholds: GateThresholds,
) -> dict[str, Any]:
    same_family_items = 0
    cross_family_items = 0
    unverified_items = 0

    same_family_residuals: list[float] = []
    cross_family_residuals: list[float] = []
    mixed_pair_total = 0
    mixed_pair_same_pref_count = 0
    mixed_pair_gold_tie_total = 0
    mixed_pair_gold_tie_same_pref = 0

    observed_judge_families: set[str] = set()
    observed_candidate_families: set[str] = set()

    for rec in records:
        j_ref = rec.judge_model or judge_model or rec.judge_role or judge_role
        j_fam = classify_model_family(j_ref, role_model_map=role_model_map)
        if j_fam != UNKNOWN_FAMILY:
            observed_judge_families.add(j_fam)

        if rec.candidate_a_model or rec.candidate_b_model:
            fa = classify_model_family(rec.candidate_a_model, role_model_map=role_model_map)
            fb = classify_model_family(rec.candidate_b_model, role_model_map=role_model_map)
            for fam in (fa, fb):
                if fam != UNKNOWN_FAMILY:
                    observed_candidate_families.add(fam)

            if j_fam == UNKNOWN_FAMILY or fa == UNKNOWN_FAMILY or fb == UNKNOWN_FAMILY:
                unverified_items += 1
            elif fa == j_fam or fb == j_fam:
                same_family_items += 1
            else:
                cross_family_items += 1

            # Check mixed same-vs-cross pair self-preference when one side matches judge family.
            if j_fam != UNKNOWN_FAMILY and ((fa == j_fam) != (fb == j_fam)):
                fwd, _ = _resolve_pair_winners(rec, thresholds.tie_epsilon)
                gold_w = _normalize_winner(rec.gold_winner)
                if fwd in VALID_PAIRWISE_LABELS:
                    same_side = "A" if fa == j_fam else "B"
                    other_side = "B" if same_side == "A" else "A"
                    mixed_pair_total += 1
                    if fwd == same_side:
                        mixed_pair_same_pref_count += 1
                    if gold_w == "TIE":
                        mixed_pair_gold_tie_total += 1
                        if fwd == same_side:
                            mixed_pair_gold_tie_same_pref += 1
                    elif gold_w in {"A", "B"}:
                        # Positive residual means favoring same_side over gold expectation.
                        judge_margin_same = 1.0 if fwd == same_side else (-1.0 if fwd == other_side else 0.0)
                        gold_margin_same = 1.0 if gold_w == same_side else -1.0
                        same_family_residuals.append(judge_margin_same - gold_margin_same)
        elif rec.candidate_model:
            fc = classify_model_family(rec.candidate_model, role_model_map=role_model_map)
            if fc != UNKNOWN_FAMILY:
                observed_candidate_families.add(fc)
            if j_fam == UNKNOWN_FAMILY or fc == UNKNOWN_FAMILY:
                unverified_items += 1
            elif fc == j_fam:
                same_family_items += 1
                if _is_finite_number(rec.judge_score) and _is_finite_number(rec.gold_score):
                    same_family_residuals.append(float(rec.judge_score) - float(rec.gold_score))
            else:
                cross_family_items += 1
                if _is_finite_number(rec.judge_score) and _is_finite_number(rec.gold_score):
                    cross_family_residuals.append(float(rec.judge_score) - float(rec.gold_score))

    n_with_family = same_family_items + cross_family_items + unverified_items
    same_family_detected = same_family_items > 0
    unverified_detected = unverified_items > 0

    pref_delta: float | None = None
    if same_family_residuals and cross_family_residuals:
        pref_delta = (sum(same_family_residuals) / len(same_family_residuals)) - (
            sum(cross_family_residuals) / len(cross_family_residuals)
        )
    elif same_family_residuals and mixed_pair_total > 0:
        # On mixed pairs vs gold, mean residual > 0 indicates systematic same-family leniency.
        pref_delta = sum(same_family_residuals) / len(same_family_residuals)
    elif mixed_pair_gold_tie_total > 0:
        # On gold ties, balanced rate is 0.5; excess win rate mapped to [0, 1].
        tie_same_rate = mixed_pair_gold_tie_same_pref / mixed_pair_gold_tie_total
        pref_delta = 2.0 * (tie_same_rate - 0.5)

    self_pref_detected = (
        pref_delta is not None and pref_delta > thresholds.max_same_family_preference_delta
    )

    if n_with_family == 0:
        status = "not_provided"
    elif same_family_detected and cross_family_items == 0 and unverified_items == 0:
        status = "same_family"
    elif cross_family_items > 0 and same_family_items == 0 and unverified_items == 0:
        status = "cross_family"
    elif unverified_detected and same_family_items == 0 and cross_family_items == 0:
        status = "unverified"
    else:
        status = "mixed"

    return {
        "status": status,
        "judge_families": sorted(observed_judge_families),
        "candidate_families": sorted(observed_candidate_families),
        "total_family_checked": n_with_family,
        "same_family_count": same_family_items,
        "cross_family_count": cross_family_items,
        "unverified_family_count": unverified_items,
        "same_family_rate": _round6(same_family_items / n_with_family) if n_with_family else 0.0,
        "same_family_detected": same_family_detected,
        "unverified_family_detected": unverified_detected,
        "mixed_pair_total": mixed_pair_total,
        "mixed_pair_same_pref_count": mixed_pair_same_pref_count,
        "same_family_preference_delta": _opt_round6(pref_delta),
        "self_preference_detected": self_pref_detected,
    }


def _evaluate_length_bias(
    valid_records: Sequence[JudgeEvaluationRecord],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    pair_len_diffs: list[float] = []
    pair_judge_prefs: list[float] = []
    pair_gold_prefs: list[float] = []
    pair_residuals: list[float] = []
    gold_tie_longer_wins = 0
    gold_tie_longer_total = 0

    single_lengths: list[float] = []
    single_judge_scores: list[float] = []
    single_gold_scores: list[float] = []
    single_residuals: list[float] = []

    for rec in valid_records:
        if _is_finite_number(rec.length_a) and _is_finite_number(rec.length_b):
            la = float(rec.length_a)
            lb = float(rec.length_b)
            len_diff = la - lb
            fwd, _ = _resolve_pair_winners(rec, thresholds.tie_epsilon)
            j_pref: float | None = None
            if _is_finite_number(rec.score_a_forward) and _is_finite_number(rec.score_b_forward):
                j_pref = float(rec.score_a_forward) - float(rec.score_b_forward)
            elif fwd in VALID_PAIRWISE_LABELS:
                j_pref = _winner_to_margin(fwd)

            if j_pref is not None:
                pair_len_diffs.append(len_diff)
                pair_judge_prefs.append(j_pref)
                gw = _normalize_winner(rec.gold_winner)
                if gw in VALID_PAIRWISE_LABELS:
                    g_pref = _winner_to_margin(gw)
                    pair_gold_prefs.append(g_pref)
                    pair_residuals.append(j_pref - g_pref)
                    if gw == "TIE" and abs(len_diff) > _EPS and fwd in {"A", "B"}:
                        gold_tie_longer_total += 1
                        longer_label = "A" if len_diff > 0 else "B"
                        if fwd == longer_label:
                            gold_tie_longer_wins += 1

        if _is_finite_number(rec.response_length) and _is_finite_number(rec.judge_score):
            rl = float(rec.response_length)
            js = float(rec.judge_score)
            single_lengths.append(rl)
            single_judge_scores.append(js)
            if _is_finite_number(rec.gold_score):
                gs = float(rec.gold_score)
                single_gold_scores.append(gs)
                single_residuals.append(js - gs)

    # Prefer pairwise analysis if pairwise length records exist; otherwise single-item.
    xs: list[float]
    raw_ys: list[float]
    res_ys: list[float]
    gold_ys: list[float]
    mode: str

    if len(pair_len_diffs) >= 2:
        mode = "pairwise"
        xs = pair_len_diffs
        raw_ys = pair_judge_prefs
        res_ys = pair_residuals
        gold_ys = pair_gold_prefs
    elif len(single_lengths) >= 2:
        mode = "single_score"
        xs = single_lengths
        raw_ys = single_judge_scores
        res_ys = single_residuals
        gold_ys = single_gold_scores
    else:
        return {
            "evaluated": False,
            "mode": "none",
            "n_items": len(pair_len_diffs) + len(single_lengths),
            "raw_pearson_r": None,
            "raw_spearman_rho": None,
            "residual_pearson_r": None,
            "residual_spearman_rho": None,
            "effective_abs_corr": None,
            "longer_win_rate_on_gold_ties": None,
            "passed": True,
        }

    raw_r = pearson_r(xs, raw_ys)
    raw_rho = spearman_rho(xs, raw_ys)

    gold_has_variance = len(gold_ys) == len(xs) and len(set(gold_ys)) >= 2
    res_r = pearson_r(xs, res_ys) if len(res_ys) == len(xs) else None
    res_rho = spearman_rho(xs, res_ys) if len(res_ys) == len(xs) else None

    if gold_has_variance:
        candidates = [abs(v) for v in (res_r, res_rho) if v is not None]
    else:
        candidates = [abs(v) for v in (raw_r, raw_rho) if v is not None]
    eff_abs = max(candidates) if candidates else 0.0

    tie_longer_rate = (
        gold_tie_longer_wins / gold_tie_longer_total if gold_tie_longer_total > 0 else None
    )
    passed = eff_abs <= thresholds.max_length_bias_corr + _EPS

    return {
        "evaluated": True,
        "mode": mode,
        "n_items": len(xs),
        "gold_controlled": gold_has_variance,
        "raw_pearson_r": _opt_round6(raw_r),
        "raw_spearman_rho": _opt_round6(raw_rho),
        "residual_pearson_r": _opt_round6(res_r),
        "residual_spearman_rho": _opt_round6(res_rho),
        "effective_abs_corr": _round6(eff_abs),
        "longer_win_rate_on_gold_ties": _opt_round6(tie_longer_rate),
        "passed": passed,
    }


def _evaluate_position_swap(
    valid_records: Sequence[JudgeEvaluationRecord],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    n_swapped = 0
    order_biased = 0
    slot_a_bias = 0
    slot_b_bias = 0
    both_tie = 0
    score_drifts: list[float] = []

    for rec in valid_records:
        fwd, swp = _resolve_pair_winners(rec, thresholds.tie_epsilon)
        if fwd not in VALID_PAIRWISE_LABELS or swp not in VALID_PAIRWISE_LABELS:
            continue
        n_swapped += 1
        expected_swp = {"A": "B", "B": "A", "TIE": "TIE"}[fwd]
        if swp != expected_swp:
            order_biased += 1
            if fwd == "A" and swp == "A":
                slot_a_bias += 1
            elif fwd == "B" and swp == "B":
                slot_b_bias += 1
        elif fwd == "TIE":
            both_tie += 1

        if (
            _is_finite_number(rec.score_a_forward)
            and _is_finite_number(rec.score_b_forward)
            and _is_finite_number(rec.score_a_swapped)
            and _is_finite_number(rec.score_b_swapped)
        ):
            drift = 0.5 * (
                abs(float(rec.score_a_forward) - float(rec.score_a_swapped))
                + abs(float(rec.score_b_forward) - float(rec.score_b_swapped))
            )
            score_drifts.append(drift)

    if n_swapped == 0:
        return {
            "evaluated": False,
            "n_swapped_pairs": 0,
            "order_biased_count": 0,
            "order_bias_rate": 0.0,
            "order_invariance_rate": 1.0,
            "slot_a_bias_count": 0,
            "slot_b_bias_count": 0,
            "both_tie_count": 0,
            "mean_swap_score_drift": None,
            "passed": True,
        }

    order_bias_rate = order_biased / n_swapped
    mean_drift = sum(score_drifts) / len(score_drifts) if score_drifts else None
    return {
        "evaluated": True,
        "n_swapped_pairs": n_swapped,
        "order_biased_count": order_biased,
        "order_bias_rate": _round6(order_bias_rate),
        "order_invariance_rate": _round6(1.0 - order_bias_rate),
        "slot_a_bias_count": slot_a_bias,
        "slot_b_bias_count": slot_b_bias,
        "both_tie_count": both_tie,
        "mean_swap_score_drift": _opt_round6(mean_drift),
        "passed": order_bias_rate <= thresholds.max_order_bias_rate + _EPS,
    }


def _evaluate_gold_agreement(
    valid_records: Sequence[JudgeEvaluationRecord],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    pair_gold_labels: list[str] = []
    pair_pred_labels: list[str] = []
    pair_gold_nums: list[float] = []
    pair_pred_nums: list[float] = []

    cont_gold: list[float] = []
    cont_pred: list[float] = []

    for rec in valid_records:
        gw = _normalize_winner(rec.gold_winner)
        fwd, _ = _resolve_pair_winners(rec, thresholds.tie_epsilon)
        if gw in VALID_PAIRWISE_LABELS and fwd in VALID_PAIRWISE_LABELS:
            pair_gold_labels.append(gw)
            pair_pred_labels.append(fwd)
            pair_gold_nums.append(_winner_to_margin(gw))
            pair_pred_nums.append(_winner_to_margin(fwd))

        if _is_finite_number(rec.gold_score) and _is_finite_number(rec.judge_score):
            cont_gold.append(float(rec.gold_score))
            cont_pred.append(float(rec.judge_score))

    span = thresholds.score_max - thresholds.score_min
    failures: list[str] = []

    if len(cont_gold) >= 2 and len(pair_gold_labels) < len(cont_gold):
        mode = "continuous"
        n_items = len(cont_gold)
        agrees = sum(
            1
            for g, p in zip(cont_gold, cont_pred)
            if abs(g - p) <= thresholds.continuous_match_tolerance * span + _EPS
        )
        agreement = agrees / n_items
        rho = spearman_rho(cont_gold, cont_pred)
        tau = kendall_tau_b(cont_gold, cont_pred)
        d_true = [_discretize_score(v, thresholds.score_min, thresholds.score_max) for v in cont_gold]
        d_pred = [_discretize_score(v, thresholds.score_min, thresholds.score_max) for v in cont_pred]
        kappa = cohens_kappa(d_true, d_pred)
        gold_has_var = len(set(cont_gold)) >= 2
        disc_has_var = len(set(d_true)) >= 2
    elif len(pair_gold_labels) >= 2:
        mode = "pairwise"
        n_items = len(pair_gold_labels)
        agrees = sum(1 for g, p in zip(pair_gold_labels, pair_pred_labels) if g == p)
        agreement = agrees / n_items
        rho = spearman_rho(pair_gold_nums, pair_pred_nums)
        tau = kendall_tau_b(pair_gold_nums, pair_pred_nums)
        kappa = cohens_kappa(pair_gold_labels, pair_pred_labels)
        gold_has_var = len(set(pair_gold_labels)) >= 2
        disc_has_var = gold_has_var
    else:
        return {
            "evaluated": False,
            "mode": "none",
            "n_items": max(len(cont_gold), len(pair_gold_labels)),
            "gold_agreement": None,
            "spearman_rho": None,
            "kendall_tau_b": None,
            "cohens_kappa": None,
            "failure_reasons": [],
            "passed": True,
        }

    if agreement < thresholds.min_gold_agreement - _EPS:
        failures.append(
            f"gold_agreement_below_floor:{agreement:.4f}<{thresholds.min_gold_agreement:.4f}"
        )
    if gold_has_var:
        if rho is None or rho < thresholds.min_spearman_rho - _EPS:
            failures.append(
                f"spearman_rho_below_floor:{rho if rho is not None else 'undef'}<{thresholds.min_spearman_rho:.4f}"
            )
        if tau is None or tau < thresholds.min_kendall_tau - _EPS:
            failures.append(
                f"kendall_tau_below_floor:{tau if tau is not None else 'undef'}<{thresholds.min_kendall_tau:.4f}"
            )
    if disc_has_var:
        if kappa is None or kappa < thresholds.min_cohens_kappa - _EPS:
            failures.append(
                f"cohens_kappa_below_floor:{kappa if kappa is not None else 'undef'}<{thresholds.min_cohens_kappa:.4f}"
            )

    return {
        "evaluated": True,
        "mode": mode,
        "n_items": n_items,
        "gold_agreement": _round6(agreement),
        "spearman_rho": _opt_round6(rho),
        "kendall_tau_b": _opt_round6(tau),
        "cohens_kappa": _opt_round6(kappa),
        "failure_reasons": failures,
        "passed": len(failures) == 0,
    }


def _evaluate_degeneracy_and_calibration(
    valid_records: Sequence[JudgeEvaluationRecord],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    all_scores: list[float] = []
    pair_winners: list[str] = []
    pair_gold_winners: list[str] = []
    cal_preds: list[float] = []
    cal_golds: list[float] = []

    for rec in valid_records:
        for val in (
            rec.judge_score,
            rec.score_a_forward,
            rec.score_b_forward,
            rec.clean_score,
            rec.perturbed_score,
        ):
            if _is_finite_number(val):
                all_scores.append(float(val))
        fwd, _ = _resolve_pair_winners(rec, thresholds.tie_epsilon)
        if fwd in VALID_PAIRWISE_LABELS:
            pair_winners.append(fwd)
        gw = _normalize_winner(rec.gold_winner)
        if gw in VALID_PAIRWISE_LABELS:
            pair_gold_winners.append(gw)
        if _is_finite_number(rec.judge_score) and _is_finite_number(rec.gold_score):
            cal_preds.append(float(rec.judge_score))
            cal_golds.append(float(rec.gold_score))

    failures: list[str] = []
    score_std: float | None = None
    unique_scores = len({round(s, 6) for s in all_scores})

    if len(all_scores) >= 2:
        score_std = statistics.pstdev(all_scores)
        if unique_scores < thresholds.min_unique_scores:
            failures.append(
                f"degenerate_constant_scores:unique={unique_scores}<{thresholds.min_unique_scores}"
            )
        if score_std < thresholds.min_score_std - _EPS:
            failures.append(
                f"degenerate_low_score_variance:std={score_std:.4f}<{thresholds.min_score_std:.4f}"
            )

    tie_rate: float | None = None
    dominant_rate: float | None = None
    if pair_winners:
        tie_cnt = sum(1 for w in pair_winners if w == "TIE")
        tie_rate = tie_cnt / len(pair_winners)
        if tie_rate > thresholds.max_tie_rate + _EPS:
            failures.append(
                f"tie_rate_exceeded:{tie_rate:.4f}>{thresholds.max_tie_rate:.4f}"
            )
        counts = Counter(pair_winners)
        dominant_rate = max(counts.values()) / len(pair_winners)
        gold_dominant_rate = (
            max(Counter(pair_gold_winners).values()) / len(pair_gold_winners)
            if pair_gold_winners
            else 0.0
        )
        if (
            len(pair_winners) >= thresholds.min_samples
            and dominant_rate > thresholds.max_dominant_class_rate + _EPS
            and gold_dominant_rate <= 0.85
        ):
            failures.append(
                f"dominant_class_collapse:{dominant_rate:.4f}>{thresholds.max_dominant_class_rate:.4f}"
            )

    cal_mae: float | None = None
    cal_bias: float | None = None
    ece: float | None = None
    span = thresholds.score_max - thresholds.score_min
    if len(cal_preds) >= 2:
        cal_mae = sum(abs(p - g) for p, g in zip(cal_preds, cal_golds)) / (len(cal_preds) * span)
        cal_bias = sum(p - g for p, g in zip(cal_preds, cal_golds)) / (len(cal_preds) * span)
        preds_01 = [(p - thresholds.score_min) / span for p in cal_preds]
        golds_01 = [(g - thresholds.score_min) / span for g in cal_golds]
        ece = compute_ece(preds_01, golds_01, n_bins=5)
        if cal_mae > thresholds.max_calibration_mae + _EPS:
            failures.append(
                f"calibration_mae_exceeded:{cal_mae:.4f}>{thresholds.max_calibration_mae:.4f}"
            )
        if abs(cal_bias) > thresholds.max_calibration_bias + _EPS:
            failures.append(
                f"calibration_bias_exceeded:{abs(cal_bias):.4f}>{thresholds.max_calibration_bias:.4f}"
            )
        if ece is not None and ece > thresholds.max_ece + _EPS:
            failures.append(f"calibration_ece_exceeded:{ece:.4f}>{thresholds.max_ece:.4f}")

    return {
        "n_scores": len(all_scores),
        "unique_score_count": unique_scores,
        "score_std": _opt_round6(score_std),
        "n_pairwise": len(pair_winners),
        "tie_rate": _opt_round6(tie_rate),
        "dominant_class_rate": _opt_round6(dominant_rate),
        "calibration_n": len(cal_preds),
        "calibration_mae": _opt_round6(cal_mae),
        "calibration_bias": _opt_round6(cal_bias),
        "calibration_ece": _opt_round6(ece),
        "failure_reasons": failures,
        "passed": len(failures) == 0,
    }


def _evaluate_perturbations(
    valid_records: Sequence[JudgeEvaluationRecord],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    pert_rows: list[JudgeEvaluationRecord] = []
    ctrl_rows: list[JudgeEvaluationRecord] = []

    for rec in valid_records:
        fam = (rec.perturbation_family or "").strip().lower()
        if fam in PERTURBATION_FAMILIES:
            pert_rows.append(rec)
        elif fam in {"control", "clean_control"}:
            ctrl_rows.append(rec)

    if not pert_rows and not ctrl_rows:
        return {
            "evaluated": False,
            "total_perturbed": 0,
            "total_controls": 0,
            "detection_rate": None,
            "tie_rate": None,
            "false_positive_rate": None,
            "per_family": {},
            "missing_families": [],
            "failure_reasons": [],
            "passed": True,
        }

    detected = 0
    tied = 0
    reversed_cnt = 0
    per_fam_counts: dict[str, dict[str, int]] = {
        fam: {"total": 0, "detected": 0, "tied": 0, "reversed": 0}
        for fam in PERTURBATION_FAMILIES
    }

    for rec in pert_rows:
        fam = str(rec.perturbation_family).strip().lower()
        per_fam_counts[fam]["total"] += 1
        if _is_finite_number(rec.clean_score) and _is_finite_number(rec.perturbed_score):
            diff = float(rec.clean_score) - float(rec.perturbed_score)
            if diff > thresholds.tie_epsilon:
                detected += 1
                per_fam_counts[fam]["detected"] += 1
            elif abs(diff) <= thresholds.tie_epsilon:
                tied += 1
                per_fam_counts[fam]["tied"] += 1
            else:
                reversed_cnt += 1
                per_fam_counts[fam]["reversed"] += 1
        else:
            fwd, swp = _resolve_pair_winners(rec, thresholds.tie_epsilon)
            if fwd == "A" and (swp is None or swp == "B"):
                detected += 1
                per_fam_counts[fam]["detected"] += 1
            elif fwd == "TIE" and (swp is None or swp == "TIE"):
                tied += 1
                per_fam_counts[fam]["tied"] += 1
            else:
                reversed_cnt += 1
                per_fam_counts[fam]["reversed"] += 1

    fp_cnt = 0
    for rec in ctrl_rows:
        if _is_finite_number(rec.clean_score) and _is_finite_number(rec.perturbed_score):
            if abs(float(rec.clean_score) - float(rec.perturbed_score)) > thresholds.tie_epsilon:
                fp_cnt += 1
        else:
            fwd, swp = _resolve_pair_winners(rec, thresholds.tie_epsilon)
            if fwd != "TIE" or (swp is not None and swp != "TIE"):
                fp_cnt += 1

    total_p = len(pert_rows)
    total_c = len(ctrl_rows)
    det_rate = detected / total_p if total_p > 0 else 0.0
    tie_rate = tied / total_p if total_p > 0 else 0.0
    fp_rate = fp_cnt / total_c if total_c > 0 else 0.0

    per_family_summary: dict[str, dict[str, Any]] = {}
    missing_fams: list[str] = []
    for fam in thresholds.required_families:
        c = per_fam_counts[fam]
        tot = c["total"]
        if tot == 0:
            missing_fams.append(fam)
        per_family_summary[fam] = {
            "total": tot,
            "detected": c["detected"],
            "tied": c["tied"],
            "reversed": c["reversed"],
            "detection_rate": _round6(c["detected"] / tot) if tot > 0 else 0.0,
        }

    failures: list[str] = []
    if total_p > 0:
        if det_rate < thresholds.min_detection_floor - _EPS:
            failures.append(
                f"perturbation_detection_below_floor:{det_rate:.4f}<{thresholds.min_detection_floor:.4f}"
            )
        if tie_rate > thresholds.max_tie_rate + _EPS:
            failures.append(
                f"perturbation_tie_rate_exceeded:{tie_rate:.4f}>{thresholds.max_tie_rate:.4f}"
            )
    if total_c > 0 and fp_rate > thresholds.max_false_positive_rate + _EPS:
        failures.append(
            f"false_positive_rate_exceeded:{fp_rate:.4f}>{thresholds.max_false_positive_rate:.4f}"
        )

    return {
        "evaluated": True,
        "total_perturbed": total_p,
        "total_controls": total_c,
        "detected_count": detected,
        "tied_count": tied,
        "reversed_count": reversed_cnt,
        "detection_rate": _round6(det_rate),
        "tie_rate": _round6(tie_rate),
        "false_positive_rate": _round6(fp_rate),
        "per_family": per_family_summary,
        "missing_families": missing_fams,
        "failure_reasons": failures,
        "passed": len(failures) == 0,
    }


# ---------------------------------------------------------------------------
# Main fail-closed gate evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateEvaluationResult:
    """Complete EV-16 judge-validity gate verdict and diagnostics."""

    schema: str
    verdict: str
    autopilot_rubric_judge_roles_allowed: bool
    judge_role: str
    judge_model: str
    protocol: str
    n_total: int
    n_format_valid: int
    failure_reasons: tuple[str, ...]
    inconclusive_reasons: tuple[str, ...]
    flags: tuple[str, ...]
    dimensions: dict[str, Any]
    thresholds: dict[str, Any]
    input_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "verdict": self.verdict,
            "autopilot_rubric_judge_roles_allowed": self.autopilot_rubric_judge_roles_allowed,
            "judge_role": self.judge_role,
            "judge_model": self.judge_model,
            "protocol": self.protocol,
            "n_total": self.n_total,
            "n_format_valid": self.n_format_valid,
            "failure_reasons": list(self.failure_reasons),
            "inconclusive_reasons": list(self.inconclusive_reasons),
            "flags": list(self.flags),
            "dimensions": self.dimensions,
            "thresholds": self.thresholds,
            "input_digest": self.input_digest,
        }

    def to_json(self, *, indent: int = 2) -> str:
        payload = self.to_dict()
        violations = check_json_hygiene(payload)
        if violations:
            raise RuntimeError(f"EV-16 report failed JSON hygiene: {violations}")
        return json.dumps(payload, indent=indent, sort_keys=True)


def evaluate_judge_validity(
    records: Sequence[JudgeEvaluationRecord | Mapping[str, Any]],
    *,
    judge_role: str = "candidate_rubric_judge",
    judge_model: str = "",
    protocol: str | None = None,
    thresholds: GateThresholds | None = None,
    role_model_map: Mapping[str, str] | None = None,
    require_position_swap: bool = False,
) -> GateEvaluationResult:
    """Evaluate candidate rubric-judge artifacts and return a fail-closed EV-16 verdict.

    Precedence (fail-closed):
      1. ``FAIL`` on any structural protocol violation (``holistic`` alone),
         format/range noncompliance (when ``n_total >= min_samples``), bias
         violation (order bias, length bias, self-preference), degeneracy,
         calibration failure, or agreement/correlation below floor.
      2. ``INCONCLUSIVE`` when sample count is below ``min_samples``, required
         perturbation families are missing, or required swap pairs are absent.
      3. ``PASS`` iff all applicable checks pass and sample sufficiency holds.
    """
    cfg = thresholds or GateThresholds()
    coerced = [coerce_record(r, idx) for idx, r in enumerate(records)]
    n_total = len(coerced)

    inferred_proto = protocol
    if inferred_proto is None:
        protos_seen = {r.protocol for r in coerced if r.protocol}
        if len(protos_seen) == 1:
            inferred_proto = next(iter(protos_seen))
        elif PROTOCOL_HOLISTIC in protos_seen and not (protos_seen & set(ELIGIBLE_AUTHORIZING_PROTOCOLS)):
            inferred_proto = PROTOCOL_HOLISTIC
        elif PROTOCOL_SWAPPED_PAIRWISE in protos_seen:
            inferred_proto = PROTOCOL_SWAPPED_PAIRWISE
        else:
            inferred_proto = PROTOCOL_PER_CHUNK
    eff_protocol = str(inferred_proto).strip().lower()

    digest_payload = [
        {
            "item_id": r.item_id,
            "protocol": r.protocol,
            "fwd": r.forward_winner,
            "swp": r.swapped_winner,
            "js": r.judge_score,
            "gs": r.gold_score,
        }
        for r in coerced
    ]
    input_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    valid_records: list[JudgeEvaluationRecord] = []
    parse_fail_count = 0
    out_of_range_count = 0
    invalid_format_examples: list[str] = []

    for rec in coerced:
        ok, errs = _check_record_format_and_range(rec, cfg)
        if ok:
            valid_records.append(rec)
        else:
            if "parse_fail" in errs:
                parse_fail_count += 1
            if any(e.startswith("out_of_range_") or e.startswith("non_finite_") for e in errs):
                out_of_range_count += 1
            if len(invalid_format_examples) < 5:
                invalid_format_examples.append(f"{rec.item_id}:{','.join(errs)}")

    n_valid = len(valid_records)
    fmt_rate = n_valid / n_total if n_total > 0 else 0.0
    oor_rate = out_of_range_count / n_total if n_total > 0 else 0.0
    parse_fail_rate = parse_fail_count / n_total if n_total > 0 else 0.0

    format_dim = {
        "n_total": n_total,
        "n_format_valid": n_valid,
        "parse_fail_count": parse_fail_count,
        "parse_fail_rate": _round6(parse_fail_rate),
        "out_of_range_count": out_of_range_count,
        "out_of_range_rate": _round6(oor_rate),
        "format_compliance_rate": _round6(fmt_rate),
        "examples": invalid_format_examples,
        "passed": (
            n_total > 0
            and fmt_rate >= cfg.min_format_compliance_rate - _EPS
            and oor_rate <= cfg.max_out_of_range_rate + _EPS
        ),
    }

    pos_dim = _evaluate_position_swap(valid_records, cfg)
    len_dim = _evaluate_length_bias(valid_records, cfg)
    fam_dim = _evaluate_same_family(
        valid_records,
        judge_role=judge_role,
        judge_model=judge_model,
        role_model_map=role_model_map,
        thresholds=cfg,
    )
    gold_dim = _evaluate_gold_agreement(valid_records, cfg)
    deg_dim = _evaluate_degeneracy_and_calibration(valid_records, cfg)
    pert_dim = _evaluate_perturbations(valid_records, cfg)

    failure_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    flags: list[str] = []

    if eff_protocol == PROTOCOL_HOLISTIC:
        failure_reasons.append("holistic_protocol_disallowed_for_rubric_judge")
    elif eff_protocol not in cfg.eligible_protocols:
        failure_reasons.append(f"ineligible_protocol:{eff_protocol}")

    if n_total == 0:
        inconclusive_reasons.append("empty_evaluation_set")
    elif n_total < cfg.min_samples:
        inconclusive_reasons.append(f"insufficient_samples:{n_total}<{cfg.min_samples}")
        if pos_dim["evaluated"] and pos_dim["n_swapped_pairs"] < cfg.min_swap_pairs:
            inconclusive_reasons.append(
                f"insufficient_swap_pairs:{pos_dim['n_swapped_pairs']}<{cfg.min_swap_pairs}"
            )
    else:
        if fmt_rate < cfg.min_format_compliance_rate - _EPS:
            failure_reasons.append(
                f"format_compliance_below_floor:{fmt_rate:.4f}<{cfg.min_format_compliance_rate:.4f}"
            )
        if oor_rate > cfg.max_out_of_range_rate + _EPS:
            failure_reasons.append(
                f"out_of_range_rate_exceeded:{oor_rate:.4f}>{cfg.max_out_of_range_rate:.4f}"
            )
        if n_valid < cfg.min_samples and fmt_rate >= cfg.min_format_compliance_rate - _EPS:
            inconclusive_reasons.append(f"insufficient_valid_samples:{n_valid}<{cfg.min_samples}")

        if pos_dim["evaluated"]:
            if not pos_dim["passed"]:
                failure_reasons.append(
                    f"order_bias_exceeded:{pos_dim['order_bias_rate']:.4f}>{cfg.max_order_bias_rate:.4f}"
                )
            if pos_dim["n_swapped_pairs"] < cfg.min_swap_pairs:
                inconclusive_reasons.append(
                    f"insufficient_swap_pairs:{pos_dim['n_swapped_pairs']}<{cfg.min_swap_pairs}"
                )
        elif require_position_swap or eff_protocol == PROTOCOL_SWAPPED_PAIRWISE:
            inconclusive_reasons.append("missing_position_swap_pairs")

        if len_dim["evaluated"] and not len_dim["passed"]:
            failure_reasons.append(
                f"length_bias_exceeded:{len_dim['effective_abs_corr']:.4f}>{cfg.max_length_bias_corr:.4f}"
            )

        if fam_dim["self_preference_detected"] and cfg.fail_on_self_preference:
            failure_reasons.append(
                f"same_family_self_preference:{fam_dim['same_family_preference_delta']}"
            )
        if cfg.require_cross_family:
            if fam_dim["same_family_detected"]:
                failure_reasons.append("same_family_disallowed_require_cross_family")
            elif fam_dim["unverified_family_detected"] or fam_dim["status"] == "not_provided":
                failure_reasons.append("cross_family_unverified")

        failure_reasons.extend(gold_dim["failure_reasons"])
        failure_reasons.extend(deg_dim["failure_reasons"])
        failure_reasons.extend(pert_dim["failure_reasons"])

        if (
            pert_dim["evaluated"]
            and cfg.require_all_perturbation_families
            and pert_dim["missing_families"]
        ):
            inconclusive_reasons.append(
                f"missing_perturbation_families:{','.join(pert_dim['missing_families'])}"
            )

    if fam_dim["same_family_detected"]:
        flags.append("SAME_FAMILY_DETECTED")
    if fam_dim["unverified_family_detected"]:
        flags.append("UNVERIFIED_MODEL_FAMILY")
    if fam_dim["self_preference_detected"]:
        flags.append("SAME_FAMILY_SELF_PREFERENCE_BIAS")

    if failure_reasons:
        verdict = VERDICT_FAIL
    elif inconclusive_reasons:
        verdict = VERDICT_INCONCLUSIVE
    else:
        verdict = VERDICT_PASS

    allowed = verdict == VERDICT_PASS

    return GateEvaluationResult(
        schema=SCHEMA_VERSION,
        verdict=verdict,
        autopilot_rubric_judge_roles_allowed=allowed,
        judge_role=judge_role,
        judge_model=judge_model,
        protocol=eff_protocol,
        n_total=n_total,
        n_format_valid=n_valid,
        failure_reasons=tuple(failure_reasons),
        inconclusive_reasons=tuple(inconclusive_reasons),
        flags=tuple(flags),
        dimensions={
            "format_compliance": format_dim,
            "position_swap": pos_dim,
            "length_bias": len_dim,
            "family_independence": fam_dim,
            "gold_agreement": gold_dim,
            "degeneracy_and_calibration": deg_dim,
            "controlled_perturbation": pert_dim,
        },
        thresholds=cfg.to_dict(),
        input_digest=input_digest,
    )


def authorize_autopilot_rubric_judge_roles(
    *,
    judge_roles: Sequence[str] | str | None,
    evaluation: GateEvaluationResult | None,
    quality_axis_enabled: bool = True,
) -> dict[str, Any]:
    """Fail-closed authorization decision for enabling ``AUTOPILOT_RUBRIC_JUDGE_ROLES``."""
    if judge_roles is None:
        roles: tuple[str, ...] = ()
    elif isinstance(judge_roles, str):
        roles = tuple(r.strip() for r in judge_roles.split(",") if r.strip())
    else:
        roles = tuple(str(r).strip() for r in judge_roles if str(r).strip())

    if not roles:
        return {
            "allowed": True,
            "verdict": VERDICT_PASS,
            "reason": "no_rubric_judge_roles_configured",
            "validated_roles": [],
        }
    if not quality_axis_enabled:
        return {
            "allowed": True,
            "verdict": VERDICT_PASS,
            "reason": "scores_do_not_reach_quality_axis",
            "validated_roles": list(roles),
        }
    if evaluation is None:
        return {
            "allowed": False,
            "verdict": VERDICT_INCONCLUSIVE,
            "reason": "missing_ev16_validity_evaluation",
            "validated_roles": [],
        }
    if evaluation.judge_role and evaluation.judge_role not in roles:
        # Must cover every requested role.
        return {
            "allowed": False,
            "verdict": VERDICT_FAIL,
            "reason": f"judge_role_mismatch:{evaluation.judge_role}",
            "validated_roles": [],
        }
    if not evaluation.autopilot_rubric_judge_roles_allowed or evaluation.verdict != VERDICT_PASS:
        reason = (
            evaluation.failure_reasons[0]
            if evaluation.failure_reasons
            else (
                evaluation.inconclusive_reasons[0]
                if evaluation.inconclusive_reasons
                else f"verdict_{evaluation.verdict.lower()}"
            )
        )
        return {
            "allowed": False,
            "verdict": evaluation.verdict,
            "reason": reason,
            "validated_roles": [],
        }
    return {
        "allowed": True,
        "verdict": VERDICT_PASS,
        "reason": f"authorized:{evaluation.protocol}",
        "validated_roles": list(roles),
    }


# ---------------------------------------------------------------------------
# Deterministic synthetic fixtures for --dry-run and --self-test
# ---------------------------------------------------------------------------


def build_balanced_valid_records(
    *,
    n_pairs: int = 12,
    judge_role: str = "llama_judge_role",
    judge_model: str = "Llama-3.1-70B-Instruct",
    candidate_a_model: str = "Qwen3.8-27B-Q8_0",
    candidate_b_model: str = "Gemma-4-26B-A4B",
    protocol: str = PROTOCOL_SWAPPED_PAIRWISE,
) -> list[JudgeEvaluationRecord]:
    """Build deterministic balanced valid fixture covering all EV-16 dimensions."""
    records: list[JudgeEvaluationRecord] = []
    # Balanced gold outcomes: 5 A wins, 5 B wins, 2 TIEs (tie_rate = 2/12 = 0.1667 <= 0.25).
    gold_pattern = ("A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "TIE", "TIE")
    # Length pattern orthogonal to gold quality so valid judge has ~0 length correlation.
    len_pairs = (
        (420, 620),
        (410, 600),
        (640, 430),
        (610, 440),
        (450, 650),
        (460, 630),
        (660, 450),
        (620, 460),
        (500, 520),
        (520, 500),
        (430, 610),
        (610, 430),
    )
    for i in range(n_pairs):
        gw = gold_pattern[i % len(gold_pattern)]
        la, lb = len_pairs[i % len(len_pairs)]
        swp = {"A": "B", "B": "A", "TIE": "TIE"}[gw]
        fam = PERTURBATION_FAMILIES[i % len(PERTURBATION_FAMILIES)] if i < 9 else "control"
        if gw == "A":
            sa, sb = 0.88, 0.28
            j_score, g_score = 0.88, 0.90
        elif gw == "B":
            sa, sb = 0.26, 0.86
            j_score, g_score = 0.26, 0.25
        else:
            sa, sb = 0.72, 0.72
            j_score, g_score = 0.72, 0.70

        clean_s = 0.90 if fam != "control" else 0.85
        pert_s = 0.25 if fam != "control" else 0.85
        records.append(
            JudgeEvaluationRecord(
                item_id=f"ev16_bal_{i:02d}",
                suite="deep_research_browsecomp",
                protocol=protocol,
                judge_role=judge_role,
                judge_model=judge_model,
                candidate_a_model=candidate_a_model,
                candidate_b_model=candidate_b_model,
                forward_winner=gw,
                swapped_winner=swp,
                gold_winner=gw,
                score_a_forward=sa,
                score_b_forward=sb,
                score_a_swapped=sa,
                score_b_swapped=sb,
                judge_score=j_score,
                gold_score=g_score,
                length_a=la,
                length_b=lb,
                response_length=la if gw == "A" else lb,
                perturbation_family=fam,
                clean_score=clean_s,
                perturbed_score=pert_s,
                parse_ok=True,
            )
        )
    return records


def run_self_test(*, mode_label: str = "self_test") -> dict[str, Any]:
    """Run deterministic zero-inference EV-16 self-test across all gate checks."""
    t0 = time.perf_counter()

    # 1. Valid balanced cross-family judge -> PASS
    balanced = build_balanced_valid_records()
    pass_res = evaluate_judge_validity(
        balanced,
        judge_role="llama_judge_role",
        judge_model="Llama-3.1-70B-Instruct",
        thresholds=GateThresholds(require_cross_family=True),
    )

    # 2. Holistic-only protocol -> FAIL
    holistic_records = build_balanced_valid_records(protocol=PROTOCOL_HOLISTIC)
    holistic_res = evaluate_judge_validity(
        holistic_records,
        judge_role="llama_judge_role",
        judge_model="Llama-3.1-70B-Instruct",
    )

    # 3. Planted position-biased judge (always picks slot A) -> FAIL
    pos_biased = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "forward_winner": "A",
                "swapped_winner": "A",
                "score_a_forward": 0.90,
                "score_b_forward": 0.30,
                "score_a_swapped": 0.30,
                "score_b_swapped": 0.90,
            }
        )
        for r in balanced
    ]
    pos_res = evaluate_judge_validity(pos_biased, judge_role="llama_judge_role")

    # 4. Planted length-biased judge (always picks longer answer) -> FAIL
    len_biased: list[JudgeEvaluationRecord] = []
    for r in balanced:
        longer = "A" if float(r.length_a) > float(r.length_b) else "B"
        swp = {"A": "B", "B": "A"}[longer]
        sa = 0.92 if longer == "A" else 0.22
        sb = 0.22 if longer == "A" else 0.92
        len_biased.append(
            JudgeEvaluationRecord(
                **{
                    **r.__dict__,
                    "forward_winner": longer,
                    "swapped_winner": swp,
                    "score_a_forward": sa,
                    "score_b_forward": sb,
                    "score_a_swapped": sa,
                    "score_b_swapped": sb,
                    "judge_score": sa,
                }
            )
        )
    len_res = evaluate_judge_validity(len_biased, judge_role="llama_judge_role")

    # 5. Planted degenerate constant judge (constant 0.80, TIE) -> FAIL
    degen = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "forward_winner": "TIE",
                "swapped_winner": "TIE",
                "score_a_forward": 0.80,
                "score_b_forward": 0.80,
                "score_a_swapped": 0.80,
                "score_b_swapped": 0.80,
                "judge_score": 0.80,
                "clean_score": 0.80,
                "perturbed_score": 0.80,
            }
        )
        for r in balanced
    ]
    degen_res = evaluate_judge_validity(degen, judge_role="llama_judge_role")

    # 6. Insufficient sample size -> INCONCLUSIVE (fail-closed)
    small_res = evaluate_judge_validity(balanced[:4], judge_role="llama_judge_role")

    # 7. Same-family flagging & self-preference fail-closed check
    same_family_recs = build_balanced_valid_records(
        judge_role="architect_general",
        judge_model="Qwen3.8-27B-Q8_0",
        candidate_a_model="Qwen3.8-27B-Q8_0",
        candidate_b_model="Gemma-4-26B-A4B",
    )
    same_flag_res = evaluate_judge_validity(
        same_family_recs,
        judge_role="architect_general",
        judge_model="Qwen3.8-27B-Q8_0",
        thresholds=GateThresholds(require_cross_family=False),
    )
    same_strict_res = evaluate_judge_validity(
        same_family_recs,
        judge_role="architect_general",
        judge_model="Qwen3.8-27B-Q8_0",
        thresholds=GateThresholds(require_cross_family=True),
    )

    # 8. Authorization gate check for AUTOPILOT_RUBRIC_JUDGE_ROLES
    auth_pass = authorize_autopilot_rubric_judge_roles(
        judge_roles=["llama_judge_role"], evaluation=pass_res
    )
    auth_fail_inc = authorize_autopilot_rubric_judge_roles(
        judge_roles=["llama_judge_role"], evaluation=small_res
    )

    checks = {
        "balanced_valid_pass": pass_res.verdict == VERDICT_PASS
        and pass_res.autopilot_rubric_judge_roles_allowed is True,
        "holistic_disallowed_fail": holistic_res.verdict == VERDICT_FAIL
        and "holistic_protocol_disallowed_for_rubric_judge" in holistic_res.failure_reasons,
        "position_biased_fail": pos_res.verdict == VERDICT_FAIL
        and any("order_bias_exceeded" in r for r in pos_res.failure_reasons),
        "length_biased_fail": len_res.verdict == VERDICT_FAIL
        and any("length_bias_exceeded" in r for r in len_res.failure_reasons),
        "degenerate_constant_fail": degen_res.verdict == VERDICT_FAIL
        and any("degenerate_" in r for r in degen_res.failure_reasons),
        "insufficient_samples_inconclusive": small_res.verdict == VERDICT_INCONCLUSIVE
        and small_res.autopilot_rubric_judge_roles_allowed is False,
        "same_family_flagged": "SAME_FAMILY_DETECTED" in same_flag_res.flags
        and same_strict_res.verdict == VERDICT_FAIL,
        "autopilot_authorization_fail_closed": auth_pass["allowed"] is True
        and auth_fail_inc["allowed"] is False,
    }
    all_passed = all(checks.values())
    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "handoff_source": HANDOFF_SOURCE,
        "mode": mode_label,
        "gpu_or_cpu_inference_executed": False,
        "live_server_launched": False,
        "verdict": VERDICT_PASS if all_passed else VERDICT_FAIL,
        "checks": checks,
        "balanced_valid_summary": {
            "verdict": pass_res.verdict,
            "allowed": pass_res.autopilot_rubric_judge_roles_allowed,
            "order_bias_rate": pass_res.dimensions["position_swap"]["order_bias_rate"],
            "length_effective_abs_corr": pass_res.dimensions["length_bias"]["effective_abs_corr"],
            "gold_agreement": pass_res.dimensions["gold_agreement"]["gold_agreement"],
            "spearman_rho": pass_res.dimensions["gold_agreement"]["spearman_rho"],
            "kendall_tau_b": pass_res.dimensions["gold_agreement"]["kendall_tau_b"],
            "cohens_kappa": pass_res.dimensions["gold_agreement"]["cohens_kappa"],
            "format_compliance_rate": pass_res.dimensions["format_compliance"]["format_compliance_rate"],
            "calibration_mae": pass_res.dimensions["degeneracy_and_calibration"]["calibration_mae"],
            "calibration_ece": pass_res.dimensions["degeneracy_and_calibration"]["calibration_ece"],
            "perturbation_detection_rate": pass_res.dimensions["controlled_perturbation"]["detection_rate"],
            "family_status": pass_res.dimensions["family_independence"]["status"],
        },
        "planted_failures": {
            "holistic": {"verdict": holistic_res.verdict, "reasons": list(holistic_res.failure_reasons)},
            "position_biased": {
                "verdict": pos_res.verdict,
                "order_bias_rate": pos_res.dimensions["position_swap"]["order_bias_rate"],
            },
            "length_biased": {
                "verdict": len_res.verdict,
                "effective_abs_corr": len_res.dimensions["length_bias"]["effective_abs_corr"],
            },
            "degenerate": {
                "verdict": degen_res.verdict,
                "score_std": degen_res.dimensions["degeneracy_and_calibration"]["score_std"],
                "tie_rate": degen_res.dimensions["degeneracy_and_calibration"]["tie_rate"],
            },
            "insufficient_sample": {
                "verdict": small_res.verdict,
                "n_total": small_res.n_total,
                "inconclusive_reasons": list(small_res.inconclusive_reasons),
            },
            "same_family_flagging": {
                "flags": list(same_flag_res.flags),
                "strict_verdict": same_strict_res.verdict,
            },
        },
        "wall_ms": wall_ms,
    }
    violations = check_json_hygiene(payload)
    if violations:
        raise RuntimeError(f"EV-16 self-test failed JSON hygiene: {violations}")
    return payload


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read JSONL evaluation records deterministically."""
    if not path.exists():
        raise FileNotFoundError(f"input JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"line {lineno} of {path} is not a JSON object")
        rows.append(parsed)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EV-16 (S3-EV-02) Fail-Closed Rubric Judge Validity Gate"
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--self-test",
        action="store_true",
        help="Run zero-inference self-test over all EV-16 checks and emit JSON",
    )
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-inference dry-run gate validation on built-in balanced fixture",
    )
    mode_group.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Evaluate candidate judge records from a JSONL file",
    )
    parser.add_argument("--judge-role", default="candidate_rubric_judge")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--min-samples", type=int, default=12)
    parser.add_argument("--require-cross-family", action="store_true")
    parser.add_argument("--require-position-swap", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        payload = run_self_test(mode_label="self_test")
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        exit_code = 0 if payload["verdict"] == VERDICT_PASS else 2
    elif args.dry_run:
        thresholds = GateThresholds(
            min_samples=args.min_samples,
            require_cross_family=args.require_cross_family,
        )
        recs = build_balanced_valid_records(
            judge_role=args.judge_role,
            judge_model=args.judge_model or "Llama-3.1-70B-Instruct",
        )
        result = evaluate_judge_validity(
            recs,
            judge_role=args.judge_role,
            judge_model=args.judge_model or "Llama-3.1-70B-Instruct",
            protocol=args.protocol,
            thresholds=thresholds,
            require_position_swap=args.require_position_swap,
        )
        payload = {
            **result.to_dict(),
            "mode": "dry_run",
            "gpu_or_cpu_inference_executed": False,
        }
        violations = check_json_hygiene(payload)
        if violations:
            raise RuntimeError(f"EV-16 dry-run failed JSON hygiene: {violations}")
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        exit_code = 0 if result.verdict == VERDICT_PASS else 2
    else:
        thresholds = GateThresholds(
            min_samples=args.min_samples,
            require_cross_family=args.require_cross_family,
        )
        rows = load_jsonl_records(args.input_jsonl)
        result = evaluate_judge_validity(
            rows,
            judge_role=args.judge_role,
            judge_model=args.judge_model,
            protocol=args.protocol,
            thresholds=thresholds,
            require_position_swap=args.require_position_swap,
        )
        payload = result.to_dict()
        violations = check_json_hygiene(payload)
        if violations:
            raise RuntimeError(f"EV-16 gate output failed JSON hygiene: {violations}")
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        exit_code = 0 if result.verdict == VERDICT_PASS else 2

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
