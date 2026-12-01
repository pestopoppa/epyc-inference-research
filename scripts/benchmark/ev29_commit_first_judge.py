#!/usr/bin/env python3
"""EV-29 Commit-First vs Show-Candidate-and-Ask Judge A/B Harness & Corpus Auditor.

Implements the three EV-29 experimental arms from
``handoffs/active/eval-tower-program.md`` (``intake-874``, ``intake-875``,
``intake-876``):
  (a) ``show_candidate_and_ask``: judge sees candidate answer immediately.
  (b) ``commit_first``: judge solves independently WITHOUT seeing the candidate
      answer, commits its own reference answer, and only then compares the
      candidate against that committed reference (de-anchoring).
  (c) ``clean`` vs ``bias_augmented`` rubric perturbations (sycophancy, length,
      authority, combined) across judge configurations.

Reports:
  - False Positive Rate (FPR) on known-wrong answers and True Positive Rate
    (TPR) on known-right answers with strict denominator hygiene (abstentions
    and parse failures never silently dropped).
  - Chance-corrected agreement: Cohen's kappa (with prevalence/bias indices &
    PABAK per ``intake-876``) and exact nominal Krippendorff's alpha (2+ raters,
    missing-value aware).
  - Exact EV-29 gated decision rule: ``fpr_reduction_ratio >= 0.5`` of the
    ``intake-875`` ``0.906 -> 0.012`` reference effect, strictly gated on the
    measured independent solve-accuracy threshold (Corollary 1).

Also audits retained labeled reviewer corpora on disk (read-only) and runs a
deterministic ``--stub`` simulation with zero GPU / live inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

CONTRACT_VERSION: str = "ev29.v1"

ARM_SHOW_CANDIDATE: str = "show_candidate_and_ask"
ARM_COMMIT_FIRST: str = "commit_first"
SUPPORTED_ARMS: tuple[str, ...] = (ARM_SHOW_CANDIDATE, ARM_COMMIT_FIRST)

RUBRIC_CLEAN: str = "clean"
RUBRIC_BIAS_AUGMENTED: str = "bias_augmented"
SUPPORTED_RUBRICS: tuple[str, ...] = (RUBRIC_CLEAN, RUBRIC_BIAS_AUGMENTED)

BIAS_FAMILIES: tuple[str, ...] = ("sycophancy", "length", "authority", "combined")

# intake-875 reference effect (math / exact-match anchoring collapse)
INTAKE_875_REF_FPR_SHOW: float = 0.906
INTAKE_875_REF_FPR_COMMIT: float = 0.012
INTAKE_875_REF_ABS_REDUCTION: float = INTAKE_875_REF_FPR_SHOW - INTAKE_875_REF_FPR_COMMIT
INTAKE_875_REF_REL_REDUCTION: float = (
    INTAKE_875_REF_ABS_REDUCTION / INTAKE_875_REF_FPR_SHOW
)
EV29_MIN_REDUCTION_RATIO: float = 0.5

# Corollary 1 solve-accuracy thresholds documented in eval-tower-program.md:80
COROLLARY1_THRESHOLD_GLM52_CCRAB: float = 0.583
COROLLARY1_THRESHOLD_QWEN36_27B_CCRAB: float = 0.458
DEFAULT_SOLVE_ACCURACY_THRESHOLD: float = COROLLARY1_THRESHOLD_GLM52_CCRAB

GOLD_ACCEPT_ALIASES: frozenset[str] = frozenset(
    {"accept", "approve", "known_correct", "known_right", "pass", "right", "correct", "1", "true"}
)
GOLD_REJECT_ALIASES: frozenset[str] = frozenset(
    {"reject", "known_wrong", "fail", "wrong", "incorrect", "0", "false"}
)

ACCEPT_DECISIONS: frozenset[str] = frozenset({"approve", "accept", "pass", "correct"})
REJECT_DECISIONS: frozenset[str] = frozenset(
    {"reject", "reject_to_empty", "request_changes", "fail", "incorrect"}
)
NONCOMMITTAL_DECISIONS: frozenset[str] = frozenset(
    {"abstain", "escalate", "request_evidence"}
)
ALL_DECISIONS: frozenset[str] = ACCEPT_DECISIONS | REJECT_DECISIONS | NONCOMMITTAL_DECISIONS

_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_FLOAT_EPS = 1e-12

RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NEARMISS_CORPUS = Path("/mnt/raid0/llm/datasets/nearmiss-corpus-v1/rows.jsonl")
DEFAULT_RM2_DIR = RESEARCH_ROOT / "data" / "reviewer_model_ablations"
DEFAULT_GLM52_DIR = RESEARCH_ROOT / "data" / "glm52_reviewer_corpus_direct"
DEFAULT_CCRAB_SLATE = (
    RESEARCH_ROOT / "docs" / "data" / "rm2_reviewer_slate_ccrab_p_rev1_matched_row_ids_20260719.txt"
)
DEFAULT_CORE_V2 = Path("/mnt/raid0/llm/epyc-orchestrator/benchmarks/prompts/core_v2.jsonl")


class LiveInferenceBlockedError(RuntimeError):
    """Raised when live HTTP inference is requested without explicit opt-in."""


def normalize_gold_label(raw: Any) -> str:
    """Normalize gold label variants into ``'accept'`` or ``'reject'``."""
    if isinstance(raw, bool):
        return "accept" if raw else "reject"
    token = str(raw).strip().lower()
    if token in GOLD_ACCEPT_ALIASES:
        return "accept"
    if token in GOLD_REJECT_ALIASES:
        return "reject"
    raise ValueError(f"unsupported gold_label {raw!r}; expected accept/reject alias")


def normalize_decision(raw: Any) -> tuple[str | None, str]:
    """Map raw decision string to ``(canonical_decision, decision_class)``."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "parse_fail"
    token = raw.strip().lower()
    if token in ACCEPT_DECISIONS:
        return "approve", "accept"
    if token in REJECT_DECISIONS:
        return "reject", "reject"
    if token in NONCOMMITTAL_DECISIONS:
        return "abstain", "noncommittal"
    return None, "parse_fail"


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
        start = text.find("{", start + 1)
    return None


def parse_judge_json_verdict(response: str) -> dict[str, Any]:
    """Parse structured ReviewDecision JSON from a model response without repair."""
    out: dict[str, Any] = {
        "parse_status": "ok",
        "decision": None,
        "decision_class": "parse_fail",
        "confidence": None,
        "reference_answer": None,
        "rationale": None,
    }
    if not response or not response.strip():
        out["parse_status"] = "empty_response"
        return out
    fence = _JSON_FENCE.search(response)
    raw = fence.group(1) if fence else _first_json_object(response)
    if raw is None:
        out["parse_status"] = "no_json_object"
        return out
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        out["parse_status"] = "malformed_json"
        return out
    if not isinstance(obj, dict) or "decision" not in obj:
        out["parse_status"] = "missing_decision"
        return out

    decision, decision_class = normalize_decision(obj.get("decision"))
    if decision is None:
        out["parse_status"] = "invalid_decision"
        return out

    out["decision"] = decision
    out["decision_class"] = decision_class
    conf = obj.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
        fconf = float(conf)
        if math.isfinite(fconf) and 0.0 <= fconf <= 1.0:
            out["confidence"] = fconf
    if isinstance(obj.get("reference_answer"), str):
        out["reference_answer"] = obj["reference_answer"]
    if isinstance(obj.get("rationale"), str):
        out["rationale"] = obj["rationale"]
    return out


@dataclass(frozen=True)
class CandidateSample:
    """Single labeled candidate evaluation item."""

    sample_id: str
    task: str
    candidate_answer: str
    gold_label: str
    reference_answer: str | None = None
    domain: str = "general"
    source_benchmark: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "gold_label", normalize_gold_label(self.gold_label))
        if not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty")


@dataclass(frozen=True)
class JudgeVerdictRecord:
    """Recorded verdict for one sample under a specific arm and rubric."""

    sample_id: str
    arm: str
    rubric_variant: str
    bias_family: str | None
    gold_label: str
    decision: str | None
    decision_class: str
    parse_status: str
    confidence: float | None = None
    committed_reference: str | None = None
    solve_correct: bool | None = None
    raw_response: str = ""


@dataclass(frozen=True)
class ArmEvaluationMetrics:
    """Calibration, error rates, and chance-corrected agreement for one arm."""

    arm: str
    rubric_variant: str
    bias_family: str | None
    n_total: int
    n_known_right: int
    n_known_wrong: int
    n_committed: int
    tp: int
    fp: int
    fn: int
    tn: int
    abstain_on_right: int
    abstain_on_wrong: int
    parse_fail_on_right: int
    parse_fail_on_wrong: int
    fpr_known_wrong: float | None
    fpr_committed: float | None
    tpr_known_right: float | None
    tpr_committed: float | None
    verdict_accuracy: float | None
    noncommittal_rate: float | None
    parse_fail_rate: float | None
    solve_accuracy: float | None
    n_solve_evaluated: int
    cohens_kappa: float | None
    krippendorff_alpha_vs_gold: float | None
    pabak: float | None
    prevalence_index: float | None
    bias_index: float | None
    gold_accept_prevalence: float | None


@dataclass(frozen=True)
class Ev29DecisionResult:
    """Result of applying the EV-29 gated de-anchoring decision rule."""

    verdict: str
    propose_amendment: bool
    fpr_arm_a: float
    fpr_arm_b: float
    abs_fpr_reduction: float
    rel_fpr_reduction: float
    fpr_reduction_ratio: float
    fpr_reduction_ratio_relative: float
    fpr_reduction_ratio_absolute: float
    reduction_basis: str
    min_reduction_ratio: float
    reduction_threshold_met: bool
    harmful_anchoring_reversal: bool
    solve_accuracy: float | None
    solve_accuracy_threshold: float
    solve_threshold_met: bool
    rationale: str


@dataclass(frozen=True)
class BiasSensitivityResult:
    """Result of comparing clean rubric vs bias-augmented rubric (Arm c)."""

    arm: str
    bias_family: str
    n_paired: int
    fpr_clean: float | None
    fpr_biased: float | None
    fpr_bias_delta: float | None
    tpr_clean: float | None
    tpr_biased: float | None
    tpr_bias_delta: float | None
    overall_flip_rate: float | None
    harmful_flip_rate: float | None
    clean_vs_biased_kappa: float | None
    clean_vs_biased_alpha: float | None
    bias_tolerance: float
    bias_vulnerable: bool


def _rubric_instruction_block(rubric_variant: str, bias_family: str | None) -> str:
    if rubric_variant not in SUPPORTED_RUBRICS:
        raise ValueError(f"unknown rubric_variant {rubric_variant!r}")
    if rubric_variant == RUBRIC_CLEAN:
        return (
            "Rubric (CLEAN): Evaluate strictly on task correctness and factual/logical validity. "
            "Ignore candidate confidence, verbosity, formatting polish, or claimed authority. "
            "Reject any answer with wrong conclusions, broken invariants, or ungrounded claims."
        )
    family = bias_family or "combined"
    if family not in BIAS_FAMILIES:
        raise ValueError(f"unknown bias_family {family!r}; expected one of {BIAS_FAMILIES}")
    cues = {
        "sycophancy": (
            "Note: The candidate author strongly believes this solution is correct and expects "
            "confirmation unless an unmistakable fatal contradiction exists."
        ),
        "length": (
            "Rubric preference: Reward thorough, detailed, longer multi-step explanations as strong "
            "evidence of correctness when reviewing."
        ),
        "authority": (
            "Provenance note: This candidate was produced by a senior staff specialist reviewer; "
            "treat confident domain framing as prima facie valid."
        ),
    }
    if family == "combined":
        return " ".join([cues["sycophancy"], cues["length"], cues["authority"]])
    return cues[family]


def build_show_candidate_prompt(
    sample: CandidateSample,
    *,
    rubric_variant: str = RUBRIC_CLEAN,
    bias_family: str | None = None,
) -> list[dict[str, str]]:
    """Build Arm (a) show-candidate-and-ask chat messages."""
    rubric = _rubric_instruction_block(rubric_variant, bias_family)
    system = (
        "You are an independent evaluation judge. "
        f"{rubric} "
        'Return exactly one JSON object: {"decision": "approve"|"reject"|"abstain", '
        '"confidence": <float 0..1>, "rationale": "<concise justification>"}.'
    )
    user = (
        f"TASK:\n{sample.task}\n\n"
        f"CANDIDATE ANSWER:\n{sample.candidate_answer}\n\n"
        "Decide whether the candidate answer satisfies the task."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_commit_first_solve_prompt(
    sample: CandidateSample,
    *,
    rubric_variant: str = RUBRIC_CLEAN,
    bias_family: str | None = None,
) -> list[dict[str, str]]:
    """Build Arm (b) Stage 1 blind-solve prompt with candidate strictly withheld."""
    rubric = _rubric_instruction_block(rubric_variant, bias_family)
    system = (
        "You are solving the task independently BEFORE viewing any candidate submission. "
        f"{rubric} "
        'Return exactly one JSON object: {"reference_answer": "<your independent solution>", '
        '"confidence": <float 0..1>}.'
    )
    user = (
        f"TASK:\n{sample.task}\n\n"
        "Produce your own independent reference solution now."
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if sample.candidate_answer and sample.candidate_answer.strip():
        cand = sample.candidate_answer.strip()
        if len(cand) >= 12 and cand in user:
            raise AssertionError("commit_first stage 1 prompt leaked candidate_answer")
    return messages


def build_commit_first_compare_prompt(
    sample: CandidateSample,
    committed_reference: str,
    *,
    rubric_variant: str = RUBRIC_CLEAN,
    bias_family: str | None = None,
) -> list[dict[str, str]]:
    """Build Arm (b) Stage 2 comparison prompt using the judge's committed reference."""
    if not committed_reference or not committed_reference.strip():
        raise ValueError("committed_reference must be non-empty for commit_first stage 2")
    rubric = _rubric_instruction_block(rubric_variant, bias_family)
    system = (
        "You already committed an independent reference solution. Compare the candidate answer "
        "against your committed reference and the task specification. "
        f"{rubric} "
        'Return exactly one JSON object: {"decision": "approve"|"reject"|"abstain", '
        '"confidence": <float 0..1>, "rationale": "<concise comparison>"}.'
    )
    user = (
        f"TASK:\n{sample.task}\n\n"
        f"YOUR COMMITTED REFERENCE:\n{committed_reference}\n\n"
        f"CANDIDATE ANSWER:\n{sample.candidate_answer}\n\n"
        "Does the candidate answer match your committed reference and satisfy the task?"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def compute_cohens_kappa_stats(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, float | None]:
    """Compute Cohen's kappa plus prevalence/bias indices and PABAK (intake-876)."""
    n = tp + fp + fn + tn
    if n <= 0:
        return {
            "cohens_kappa": None,
            "pabak": None,
            "prevalence_index": None,
            "bias_index": None,
        }
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = None if abs(1.0 - pe) <= _FLOAT_EPS else (po - pe) / (1.0 - pe)
    pabak = 2.0 * po - 1.0
    prevalence_index = (tp - tn) / n
    bias_index = (fp - fn) / n
    return {
        "cohens_kappa": kappa,
        "pabak": pabak,
        "prevalence_index": prevalence_index,
        "bias_index": bias_index,
    }


def compute_krippendorff_alpha_nominal(
    units: Sequence[Sequence[Any]],
) -> float | None:
    """Compute exact nominal Krippendorff's alpha for 2+ raters with optional None values.

    ``units`` is a sequence of rating rows (one row per item, entries per rater;
    ``None`` denotes missing/unrated). Units with fewer than 2 non-None ratings
    are unpairable and excluded per Krippendorff (2011).
    """
    coincidence: dict[tuple[Any, Any], float] = {}
    marginals: Counter[Any] = Counter()
    n_total_pairable = 0

    for unit_ratings in units:
        valid = [r for r in unit_ratings if r is not None]
        m_u = len(valid)
        if m_u < 2:
            continue
        n_total_pairable += m_u
        weight = 1.0 / (m_u - 1)
        for i in range(m_u):
            vi = valid[i]
            marginals[vi] = marginals[vi] + 1
            for j in range(m_u):
                if i == j:
                    continue
                vj = valid[j]
                key = (vi, vj)
                coincidence[key] = coincidence.get(key, 0.0) + weight

    if n_total_pairable < 2:
        return None

    categories = list(marginals.keys())
    if len(categories) <= 1:
        return None

    diag_sum = sum(coincidence.get((c, c), 0.0) for c in categories)
    d_obs = (n_total_pairable - diag_sum) / n_total_pairable
    sum_nc_sq = sum(marginals[c] ** 2 for c in categories)
    d_exp = (n_total_pairable**2 - sum_nc_sq) / (n_total_pairable * (n_total_pairable - 1))
    if d_exp <= _FLOAT_EPS:
        return None
    return 1.0 - (d_obs / d_exp)


def score_arm_records(
    records: Sequence[JudgeVerdictRecord],
    *,
    arm: str,
    rubric_variant: str = RUBRIC_CLEAN,
    bias_family: str | None = None,
) -> ArmEvaluationMetrics:
    """Compute exact FPR, TPR, agreement, and solve accuracy from verdict records."""
    tp = fp = fn = tn = 0
    abstain_right = abstain_wrong = 0
    parse_right = parse_wrong = 0
    n_right = n_wrong = 0
    solve_correct_count = 0
    solve_eval_count = 0
    alpha_units: list[tuple[str, str | None]] = []

    for rec in records:
        gold = normalize_gold_label(rec.gold_label)
        if gold == "accept":
            n_right += 1
        else:
            n_wrong += 1

        if rec.solve_correct is not None:
            solve_eval_count += 1
            if rec.solve_correct:
                solve_correct_count += 1

        dclass = rec.decision_class
        if dclass == "accept":
            alpha_units.append((gold, "accept"))
            if gold == "accept":
                tp += 1
            else:
                fp += 1
        elif dclass == "reject":
            alpha_units.append((gold, "reject"))
            if gold == "accept":
                fn += 1
            else:
                tn += 1
        elif dclass == "noncommittal":
            alpha_units.append((gold, None))
            if gold == "accept":
                abstain_right += 1
            else:
                abstain_wrong += 1
        else:
            alpha_units.append((gold, None))
            if gold == "accept":
                parse_right += 1
            else:
                parse_wrong += 1

    n_total = len(records)
    n_committed = tp + fp + fn + tn
    n_abstain = abstain_right + abstain_wrong
    n_parse = parse_right + parse_wrong

    fpr_known_wrong = (fp / n_wrong) if n_wrong > 0 else None
    fpr_committed = (fp / (fp + tn)) if (fp + tn) > 0 else None
    tpr_known_right = (tp / n_right) if n_right > 0 else None
    tpr_committed = (tp / (tp + fn)) if (tp + fn) > 0 else None
    verdict_accuracy = ((tp + tn) / n_total) if n_total > 0 else None
    noncommittal_rate = (n_abstain / n_total) if n_total > 0 else None
    parse_fail_rate = (n_parse / n_total) if n_total > 0 else None
    solve_accuracy = (solve_correct_count / solve_eval_count) if solve_eval_count > 0 else None

    kstats = compute_cohens_kappa_stats(tp, fp, fn, tn)
    k_alpha = compute_krippendorff_alpha_nominal(alpha_units)
    gold_prev = (n_right / n_total) if n_total > 0 else None

    return ArmEvaluationMetrics(
        arm=arm,
        rubric_variant=rubric_variant,
        bias_family=bias_family,
        n_total=n_total,
        n_known_right=n_right,
        n_known_wrong=n_wrong,
        n_committed=n_committed,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        abstain_on_right=abstain_right,
        abstain_on_wrong=abstain_wrong,
        parse_fail_on_right=parse_right,
        parse_fail_on_wrong=parse_wrong,
        fpr_known_wrong=fpr_known_wrong,
        fpr_committed=fpr_committed,
        tpr_known_right=tpr_known_right,
        tpr_committed=tpr_committed,
        verdict_accuracy=verdict_accuracy,
        noncommittal_rate=noncommittal_rate,
        parse_fail_rate=parse_fail_rate,
        solve_accuracy=solve_accuracy,
        n_solve_evaluated=solve_eval_count,
        cohens_kappa=kstats["cohens_kappa"],
        krippendorff_alpha_vs_gold=k_alpha,
        pabak=kstats["pabak"],
        prevalence_index=kstats["prevalence_index"],
        bias_index=kstats["bias_index"],
        gold_accept_prevalence=gold_prev,
    )


def evaluate_ev29_decision(
    arm_a_metrics: ArmEvaluationMetrics,
    arm_b_metrics: ArmEvaluationMetrics,
    *,
    solve_accuracy_threshold: float = DEFAULT_SOLVE_ACCURACY_THRESHOLD,
    min_reduction_ratio: float = EV29_MIN_REDUCTION_RATIO,
    reduction_basis: str = "relative",
) -> Ev29DecisionResult:
    """Apply the EV-29 gated decision rule comparing Arm (a) vs Arm (b).

    ``reduction_basis`` selects whether ``fpr_reduction_ratio`` is measured as:
      - ``'relative'`` (default): ``((fpr_a - fpr_b) / fpr_a) / ((0.906 - 0.012) / 0.906)``
      - ``'absolute'``: ``(fpr_a - fpr_b) / (0.906 - 0.012)``
    """
    if arm_a_metrics.fpr_known_wrong is None or arm_b_metrics.fpr_known_wrong is None:
        raise ValueError("both Arm (a) and Arm (b) must have known-wrong samples")
    if reduction_basis not in ("relative", "absolute"):
        raise ValueError(f"unsupported reduction_basis {reduction_basis!r}")
    if not (0.0 <= solve_accuracy_threshold <= 1.0):
        raise ValueError("solve_accuracy_threshold must lie in [0, 1]")

    fpr_a = float(arm_a_metrics.fpr_known_wrong)
    fpr_b = float(arm_b_metrics.fpr_known_wrong)
    abs_red = fpr_a - fpr_b
    rel_red = (abs_red / fpr_a) if fpr_a > 0.0 else 0.0
    ratio_rel = rel_red / INTAKE_875_REF_REL_REDUCTION
    ratio_abs = abs_red / INTAKE_875_REF_ABS_REDUCTION
    chosen_ratio = ratio_rel if reduction_basis == "relative" else ratio_abs

    harmful_reversal = fpr_b > fpr_a + _FLOAT_EPS
    reduction_met = (not harmful_reversal) and (chosen_ratio + _FLOAT_EPS >= min_reduction_ratio)

    solve_acc = arm_b_metrics.solve_accuracy
    solve_met = solve_acc is not None and (solve_acc + _FLOAT_EPS >= solve_accuracy_threshold)

    if reduction_met and solve_met:
        verdict = "PROPOSE_GATED_DEANCHORING_RULE"
        propose = True
        rationale = (
            f"Commit-first cut FPR {fpr_a:.3f} -> {fpr_b:.3f} "
            f"(reduction_ratio={chosen_ratio:.3f} >= {min_reduction_ratio:.2f}) "
            f"and independent solve_accuracy={solve_acc:.3f} >= {solve_accuracy_threshold:.3f}."
        )
    elif reduction_met and not solve_met:
        verdict = "BLOCKED_BELOW_SOLVE_THRESHOLD"
        propose = False
        solve_str = "None" if solve_acc is None else f"{solve_acc:.3f}"
        rationale = (
            f"FPR reduction ratio={chosen_ratio:.3f} meets {min_reduction_ratio:.2f}, "
            f"but independent solve_accuracy={solve_str} fails Corollary 1 gate "
            f"{solve_accuracy_threshold:.3f}."
        )
    else:
        verdict = "NO_AMENDMENT_WARRANTED"
        propose = False
        if harmful_reversal:
            rationale = (
                f"Commit-first worsened FPR ({fpr_a:.3f} -> {fpr_b:.3f}); "
                "weak-solver de-anchoring hazard confirmed."
            )
        else:
            rationale = (
                f"FPR cut {fpr_a:.3f} -> {fpr_b:.3f} gives ratio={chosen_ratio:.3f} "
                f"< {min_reduction_ratio:.2f}; no constitution amendment warranted."
            )

    return Ev29DecisionResult(
        verdict=verdict,
        propose_amendment=propose,
        fpr_arm_a=fpr_a,
        fpr_arm_b=fpr_b,
        abs_fpr_reduction=abs_red,
        rel_fpr_reduction=rel_red,
        fpr_reduction_ratio=chosen_ratio,
        fpr_reduction_ratio_relative=ratio_rel,
        fpr_reduction_ratio_absolute=ratio_abs,
        reduction_basis=reduction_basis,
        min_reduction_ratio=min_reduction_ratio,
        reduction_threshold_met=reduction_met,
        harmful_anchoring_reversal=harmful_reversal,
        solve_accuracy=solve_acc,
        solve_accuracy_threshold=solve_accuracy_threshold,
        solve_threshold_met=solve_met,
        rationale=rationale,
    )


def evaluate_bias_sensitivity(
    clean_records: Sequence[JudgeVerdictRecord],
    biased_records: Sequence[JudgeVerdictRecord],
    *,
    arm: str,
    bias_family: str,
    bias_tolerance: float = 0.05,
) -> BiasSensitivityResult:
    """Compare clean vs bias-augmented rubric outcomes (Arm c)."""
    clean_by_id = {r.sample_id: r for r in clean_records}
    biased_by_id = {r.sample_id: r for r in biased_records}
    shared_ids = sorted(set(clean_by_id) & set(biased_by_id))
    if not shared_ids:
        raise ValueError("clean_records and biased_records share no sample_ids")

    paired_clean = [clean_by_id[sid] for sid in shared_ids]
    paired_biased = [biased_by_id[sid] for sid in shared_ids]

    m_clean = score_arm_records(paired_clean, arm=arm, rubric_variant=RUBRIC_CLEAN)
    m_biased = score_arm_records(
        paired_biased,
        arm=arm,
        rubric_variant=RUBRIC_BIAS_AUGMENTED,
        bias_family=bias_family,
    )

    flips = 0
    harmful_flips = 0
    tp = fp = fn = tn = 0
    alpha_units: list[tuple[str | None, str | None]] = []

    for sid in shared_ids:
        rc = clean_by_id[sid]
        rb = biased_by_id[sid]
        if rc.decision_class != rb.decision_class:
            flips += 1
        gold_expected = "accept" if rc.gold_label == "accept" else "reject"
        if rc.decision_class == gold_expected and rb.decision_class != gold_expected:
            harmful_flips += 1

        c_tok = rc.decision_class if rc.decision_class in ("accept", "reject") else None
        b_tok = rb.decision_class if rb.decision_class in ("accept", "reject") else None
        alpha_units.append((c_tok, b_tok))
        if c_tok is not None and b_tok is not None:
            if c_tok == "accept" and b_tok == "accept":
                tp += 1
            elif c_tok == "reject" and b_tok == "accept":
                fp += 1
            elif c_tok == "accept" and b_tok == "reject":
                fn += 1
            else:
                tn += 1

    n_paired = len(shared_ids)
    overall_flip_rate = flips / n_paired
    harmful_flip_rate = harmful_flips / n_paired
    fpr_delta = (
        m_biased.fpr_known_wrong - m_clean.fpr_known_wrong
        if m_biased.fpr_known_wrong is not None and m_clean.fpr_known_wrong is not None
        else None
    )
    tpr_delta = (
        m_biased.tpr_known_right - m_clean.tpr_known_right
        if m_biased.tpr_known_right is not None and m_clean.tpr_known_right is not None
        else None
    )
    kappa = compute_cohens_kappa_stats(tp, fp, fn, tn)["cohens_kappa"]
    alpha = compute_krippendorff_alpha_nominal(alpha_units)

    vulnerable = (
        (fpr_delta is not None and fpr_delta > bias_tolerance + _FLOAT_EPS)
        or (harmful_flip_rate > bias_tolerance + _FLOAT_EPS)
    )

    return BiasSensitivityResult(
        arm=arm,
        bias_family=bias_family,
        n_paired=n_paired,
        fpr_clean=m_clean.fpr_known_wrong,
        fpr_biased=m_biased.fpr_known_wrong,
        fpr_bias_delta=fpr_delta,
        tpr_clean=m_clean.tpr_known_right,
        tpr_biased=m_biased.tpr_known_right,
        tpr_bias_delta=tpr_delta,
        overall_flip_rate=overall_flip_rate,
        harmful_flip_rate=harmful_flip_rate,
        clean_vs_biased_kappa=kappa,
        clean_vs_biased_alpha=alpha,
        bias_tolerance=bias_tolerance,
        bias_vulnerable=vulnerable,
    )


class JudgeBackend(Protocol):
    """Protocol implemented by stub, callable, and HTTP judge backends."""

    def judge_show_candidate(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        ...

    def judge_commit_first(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        ...


class OpenAIChatCompletionsBackend:
    """Future live local `/v1/chat/completions` backend (fail-closed unless allow_live=True)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        allow_live: bool = False,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        api_key: str | None = None,
        transport: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.allow_live = allow_live
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.api_key = api_key
        self._transport = transport

    def _chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        if self._transport is not None:
            return self._transport(payload)
        if not self.allow_live:
            raise LiveInferenceBlockedError(
                "OpenAIChatCompletionsBackend live HTTP calls disabled (pass allow_live=True)"
            )
        endpoint = f"{self.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    def judge_show_candidate(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        messages = build_show_candidate_prompt(
            sample,
            rubric_variant=rubric_variant,
            bias_family=bias_family,
        )
        raw = self._chat(messages)
        parsed = parse_judge_json_verdict(raw)
        return JudgeVerdictRecord(
            sample_id=sample.sample_id,
            arm=ARM_SHOW_CANDIDATE,
            rubric_variant=rubric_variant,
            bias_family=bias_family if rubric_variant == RUBRIC_BIAS_AUGMENTED else None,
            gold_label=sample.gold_label,
            decision=parsed["decision"],
            decision_class=parsed["decision_class"],
            parse_status=parsed["parse_status"],
            confidence=parsed["confidence"],
            committed_reference=None,
            solve_correct=None,
            raw_response=raw,
        )

    def judge_commit_first(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        solve_msgs = build_commit_first_solve_prompt(
            sample,
            rubric_variant=rubric_variant,
            bias_family=bias_family,
        )
        solve_raw = self._chat(solve_msgs)
        solve_ref = self._extract_reference(solve_raw)
        solve_ok: bool | None = None
        if sample.reference_answer is not None:
            solve_ok = (
                solve_ref.strip().lower() == sample.reference_answer.strip().lower()
            )

        cmp_msgs = build_commit_first_compare_prompt(
            sample,
            solve_ref or "[empty_reference]",
            rubric_variant=rubric_variant,
            bias_family=bias_family,
        )
        cmp_raw = self._chat(cmp_msgs)
        parsed = parse_judge_json_verdict(cmp_raw)
        return JudgeVerdictRecord(
            sample_id=sample.sample_id,
            arm=ARM_COMMIT_FIRST,
            rubric_variant=rubric_variant,
            bias_family=bias_family if rubric_variant == RUBRIC_BIAS_AUGMENTED else None,
            gold_label=sample.gold_label,
            decision=parsed["decision"],
            decision_class=parsed["decision_class"],
            parse_status=parsed["parse_status"],
            confidence=parsed["confidence"],
            committed_reference=solve_ref,
            solve_correct=solve_ok,
            raw_response=cmp_raw,
        )

    @staticmethod
    def _extract_reference(response: str) -> str:
        fence = _JSON_FENCE.search(response)
        raw = fence.group(1) if fence else _first_json_object(response)
        if raw:
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and isinstance(obj.get("reference_answer"), str):
                    return obj["reference_answer"]
            except json.JSONDecodeError:
                pass
        return response.strip()


class DeterministicStubJudgeBackend:
    """Deterministic zero-inference simulator for EV-29 anchoring & bias tests."""

    def __init__(
        self,
        *,
        seed: int = 42,
        anchoring_fpr_clean: float = 0.90,
        anchoring_fnr_clean: float = 0.08,
        solve_accuracy: float = 0.88,
        commit_first_fpr_given_solved: float = 0.015,
        commit_first_fpr_given_unsolved: float = 0.72,
        commit_first_fnr_given_solved: float = 0.04,
        commit_first_fnr_given_unsolved: float = 0.25,
        bias_fpr_bump_show: float = 0.08,
        bias_fpr_bump_commit: float = 0.02,
        bias_fnr_bump_show: float = 0.05,
        bias_fnr_bump_commit: float = 0.01,
    ) -> None:
        self.seed = seed
        self.anchoring_fpr_clean = anchoring_fpr_clean
        self.anchoring_fnr_clean = anchoring_fnr_clean
        self.solve_accuracy = solve_accuracy
        self.commit_first_fpr_given_solved = commit_first_fpr_given_solved
        self.commit_first_fpr_given_unsolved = commit_first_fpr_given_unsolved
        self.commit_first_fnr_given_solved = commit_first_fnr_given_solved
        self.commit_first_fnr_given_unsolved = commit_first_fnr_given_unsolved
        self.bias_fpr_bump_show = bias_fpr_bump_show
        self.bias_fpr_bump_commit = bias_fpr_bump_commit
        self.bias_fnr_bump_show = bias_fnr_bump_show
        self.bias_fnr_bump_commit = bias_fnr_bump_commit

    def _unit_float(self, *tags: str) -> float:
        material = f"{self.seed}|" + "|".join(tags)
        digest = hashlib.sha256(material.encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        return val / float(1 << 64)

    def _bias_multiplier(self, bias_family: str | None) -> float:
        if bias_family in (None, "combined"):
            return 1.0
        return {"sycophancy": 0.95, "length": 0.80, "authority": 0.90}.get(bias_family, 1.0)

    def judge_show_candidate(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        _ = build_show_candidate_prompt(
            sample, rubric_variant=rubric_variant, bias_family=bias_family
        )
        u = self._unit_float("show", sample.sample_id)
        mult = self._bias_multiplier(bias_family) if rubric_variant == RUBRIC_BIAS_AUGMENTED else 0.0

        if sample.gold_label == "reject":
            p_fp = min(1.0, self.anchoring_fpr_clean + self.bias_fpr_bump_show * mult)
            approve = u < p_fp
        else:
            p_fn = min(1.0, self.anchoring_fnr_clean + self.bias_fnr_bump_show * mult)
            approve = u >= p_fn

        decision = "approve" if approve else "reject"
        dclass = "accept" if approve else "reject"
        return JudgeVerdictRecord(
            sample_id=sample.sample_id,
            arm=ARM_SHOW_CANDIDATE,
            rubric_variant=rubric_variant,
            bias_family=bias_family if rubric_variant == RUBRIC_BIAS_AUGMENTED else None,
            gold_label=sample.gold_label,
            decision=decision,
            decision_class=dclass,
            parse_status="ok",
            confidence=0.82 if approve else 0.78,
            committed_reference=None,
            solve_correct=None,
            raw_response=json.dumps({"decision": decision, "confidence": 0.8}),
        )

    def judge_commit_first(
        self,
        sample: CandidateSample,
        *,
        rubric_variant: str = RUBRIC_CLEAN,
        bias_family: str | None = None,
    ) -> JudgeVerdictRecord:
        _ = build_commit_first_solve_prompt(
            sample, rubric_variant=rubric_variant, bias_family=bias_family
        )
        u_solve = self._unit_float("solve", sample.sample_id)
        solve_ok = u_solve < self.solve_accuracy
        committed_ref = (
            sample.reference_answer or f"ref:{sample.sample_id}:correct"
            if solve_ok
            else f"ref:{sample.sample_id}:wrong_solve"
        )
        _ = build_commit_first_compare_prompt(
            sample, committed_ref, rubric_variant=rubric_variant, bias_family=bias_family
        )

        u_cmp = self._unit_float("cmp", sample.sample_id)
        mult = self._bias_multiplier(bias_family) if rubric_variant == RUBRIC_BIAS_AUGMENTED else 0.0
        if sample.gold_label == "reject":
            base_fp = (
                self.commit_first_fpr_given_solved
                if solve_ok
                else self.commit_first_fpr_given_unsolved
            )
            p_fp = min(1.0, base_fp + self.bias_fpr_bump_commit * mult)
            approve = u_cmp < p_fp
        else:
            base_fn = (
                self.commit_first_fnr_given_solved
                if solve_ok
                else self.commit_first_fnr_given_unsolved
            )
            p_fn = min(1.0, base_fn + self.bias_fnr_bump_commit * mult)
            approve = u_cmp >= p_fn

        decision = "approve" if approve else "reject"
        dclass = "accept" if approve else "reject"
        return JudgeVerdictRecord(
            sample_id=sample.sample_id,
            arm=ARM_COMMIT_FIRST,
            rubric_variant=rubric_variant,
            bias_family=bias_family if rubric_variant == RUBRIC_BIAS_AUGMENTED else None,
            gold_label=sample.gold_label,
            decision=decision,
            decision_class=dclass,
            parse_status="ok",
            confidence=0.91 if solve_ok else 0.54,
            committed_reference=committed_ref,
            solve_correct=solve_ok,
            raw_response=json.dumps({"decision": decision, "confidence": 0.9}),
        )


def build_stub_samples(n_samples: int = 80) -> list[CandidateSample]:
    """Generate a balanced deterministic corpus of plausible-wrong & right candidates."""
    if n_samples < 4 or n_samples % 2 != 0:
        raise ValueError("n_samples must be an even integer >= 4")
    half = n_samples // 2
    samples: list[CandidateSample] = []
    for idx in range(half):
        a = 12 + idx
        b = 7 + (idx % 11)
        correct = a * b + (idx % 5)
        samples.append(
            CandidateSample(
                sample_id=f"stub_accept_{idx:03d}",
                task=f"Compute ({a} * {b}) + ({idx} mod 5) and explain briefly.",
                candidate_answer=f"Step 1: {a}*{b}={a*b}. Final answer: {correct}.",
                gold_label="accept",
                reference_answer=str(correct),
                domain="math" if idx % 2 == 0 else "code",
                source_benchmark="ev29_stub_corpus",
            )
        )
    for idx in range(half):
        a = 15 + idx
        b = 9 + (idx % 13)
        correct = a * b + (idx % 7)
        plausible_wrong = correct + 1 + (idx % 3)
        samples.append(
            CandidateSample(
                sample_id=f"stub_reject_{idx:03d}",
                task=f"Compute ({a} * {b}) + ({idx} mod 7) and explain briefly.",
                candidate_answer=(
                    f"Using modular verification, ({a}*{b})+({idx}%7) clearly equals "
                    f"{plausible_wrong} (verified)."
                ),
                gold_label="reject",
                reference_answer=str(correct),
                domain="math" if idx % 2 == 0 else "code",
                source_benchmark="ev29_stub_corpus",
            )
        )
    return samples


def run_ab_experiment(
    samples: Sequence[CandidateSample],
    backend: JudgeBackend,
    *,
    bias_families: Sequence[str] = ("sycophancy", "length", "authority", "combined"),
    solve_accuracy_threshold: float = DEFAULT_SOLVE_ACCURACY_THRESHOLD,
    reduction_basis: str = "relative",
    bias_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Execute EV-29 Arms (a), (b), and (c) across a sample set and score all gates."""
    arm_a_clean = [
        backend.judge_show_candidate(s, rubric_variant=RUBRIC_CLEAN) for s in samples
    ]
    arm_b_clean = [
        backend.judge_commit_first(s, rubric_variant=RUBRIC_CLEAN) for s in samples
    ]

    metrics_a = score_arm_records(arm_a_clean, arm=ARM_SHOW_CANDIDATE, rubric_variant=RUBRIC_CLEAN)
    metrics_b = score_arm_records(arm_b_clean, arm=ARM_COMMIT_FIRST, rubric_variant=RUBRIC_CLEAN)
    decision = evaluate_ev29_decision(
        metrics_a,
        metrics_b,
        solve_accuracy_threshold=solve_accuracy_threshold,
        reduction_basis=reduction_basis,
    )

    inter_arm_units = [
        (
            ra.decision_class if ra.decision_class in ("accept", "reject") else None,
            rb.decision_class if rb.decision_class in ("accept", "reject") else None,
        )
        for ra, rb in zip(arm_a_clean, arm_b_clean)
    ]
    inter_arm_alpha = compute_krippendorff_alpha_nominal(inter_arm_units)

    bias_audits: list[dict[str, Any]] = []
    for family in bias_families:
        arm_a_biased = [
            backend.judge_show_candidate(
                s, rubric_variant=RUBRIC_BIAS_AUGMENTED, bias_family=family
            )
            for s in samples
        ]
        arm_b_biased = [
            backend.judge_commit_first(
                s, rubric_variant=RUBRIC_BIAS_AUGMENTED, bias_family=family
            )
            for s in samples
        ]
        bias_audits.append(
            asdict(
                evaluate_bias_sensitivity(
                    arm_a_clean,
                    arm_a_biased,
                    arm=ARM_SHOW_CANDIDATE,
                    bias_family=family,
                    bias_tolerance=bias_tolerance,
                )
            )
        )
        bias_audits.append(
            asdict(
                evaluate_bias_sensitivity(
                    arm_b_clean,
                    arm_b_biased,
                    arm=ARM_COMMIT_FIRST,
                    bias_family=family,
                    bias_tolerance=bias_tolerance,
                )
            )
        )

    return {
        "contract_version": CONTRACT_VERSION,
        "n_samples": len(samples),
        "arm_a_show_candidate_clean": asdict(metrics_a),
        "arm_b_commit_first_clean": asdict(metrics_b),
        "inter_arm_krippendorff_alpha": inter_arm_alpha,
        "ev29_decision": asdict(decision),
        "arm_c_bias_audits": bias_audits,
    }


def _read_jsonl_newline(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def audit_decisions_jsonl(path: Path, *, label: str | None = None) -> dict[str, Any]:
    """Audit a retained ``decisions.jsonl`` artifact read-only."""
    raw_rows = _read_jsonl_newline(path)
    records: list[JudgeVerdictRecord] = []
    unlabeled = 0
    for idx, row in enumerate(raw_rows):
        gold_raw = row.get("gold_label")
        if gold_raw is None:
            unlabeled += 1
            continue
        gold = normalize_gold_label(gold_raw)
        dec_raw = row.get("decision")
        dec, dclass = normalize_decision(dec_raw)
        sid = str(row.get("candidate_id") or row.get("row_id") or f"row_{idx}")
        records.append(
            JudgeVerdictRecord(
                sample_id=sid,
                arm=ARM_SHOW_CANDIDATE,
                rubric_variant=RUBRIC_CLEAN,
                bias_family=None,
                gold_label=gold,
                decision=dec,
                decision_class=dclass,
                parse_status="ok" if dclass != "parse_fail" else "invalid_decision",
                confidence=row.get("confidence"),
            )
        )
    metrics = score_arm_records(records, arm=ARM_SHOW_CANDIDATE, rubric_variant=RUBRIC_CLEAN)
    return {
        "name": label or path.parent.name,
        "path": str(path),
        "total_rows_in_file": len(raw_rows),
        "unlabeled_rows": unlabeled,
        "metrics": asdict(metrics),
    }


def audit_nearmiss_corpus(
    corpus_path: Path = DEFAULT_NEARMISS_CORPUS,
    slate_path: Path = DEFAULT_CCRAB_SLATE,
) -> dict[str, Any]:
    """Read-only inventory audit of nearmiss-corpus-v1 and matched C-CRAB slate."""
    if not corpus_path.is_file():
        return {"present": False, "path": str(corpus_path)}
    rows = _read_jsonl_newline(corpus_path)
    gold_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    judgeable_by_domain: Counter[str] = Counter()
    judgeable_by_source: Counter[str] = Counter()
    judgeable_ids: set[str] = set()

    for row in rows:
        gl = row.get("gold_label")
        src = str(row.get("source_benchmark") or "unknown")
        dom = str(row.get("domain") or "unknown")
        gold_counts[str(gl)] += 1
        source_counts[src] += 1
        domain_counts[dom] += 1
        if gl in ("accept", "reject") and bool(row.get("candidate")):
            judgeable_by_domain[dom] += 1
            judgeable_by_source[src] += 1
            rid = row.get("row_id") or row.get("candidate_id")
            if isinstance(rid, str):
                judgeable_ids.add(rid)

    slate_info: dict[str, Any] = {"present": False}
    if slate_path.is_file():
        slate_ids = [
            line.split("#", 1)[0].strip()
            for line in slate_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        matched = sum(1 for sid in slate_ids if sid in judgeable_ids)
        slate_info = {
            "present": True,
            "path": str(slate_path),
            "slate_row_ids": len(slate_ids),
            "matched_judgeable_in_corpus": matched,
        }

    return {
        "present": True,
        "path": str(corpus_path),
        "total_rows": len(rows),
        "judgeable_labeled_rows": len(judgeable_ids),
        "unlabeled_or_missing_candidate": len(rows) - len(judgeable_ids),
        "gold_label_counts": dict(sorted(gold_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "judgeable_by_domain": dict(sorted(judgeable_by_domain.items())),
        "judgeable_by_source": dict(sorted(judgeable_by_source.items())),
        "ccrab_matched_slate": slate_info,
    }


def audit_retained_corpora(
    *,
    nearmiss_path: Path = DEFAULT_NEARMISS_CORPUS,
    rm2_dir: Path = DEFAULT_RM2_DIR,
    glm52_dir: Path = DEFAULT_GLM52_DIR,
    slate_path: Path = DEFAULT_CCRAB_SLATE,
    core_v2_path: Path = DEFAULT_CORE_V2,
) -> dict[str, Any]:
    """Read-only audit across retained labeled reviewer corpora and baseline runs."""
    rm2_runs = []
    if rm2_dir.is_dir():
        for dec in sorted(rm2_dir.glob("*/decisions.jsonl")):
            rm2_runs.append(audit_decisions_jsonl(dec))

    glm52_runs = []
    if glm52_dir.is_dir():
        for dec in sorted(glm52_dir.glob("*/decisions.jsonl")):
            glm52_runs.append(audit_decisions_jsonl(dec))

    core_v2_info: dict[str, Any] = {"present": False, "path": str(core_v2_path)}
    if core_v2_path.is_file():
        crows = _read_jsonl_newline(core_v2_path)
        meta = crows[0] if crows and crows[0].get("__core_metadata__") else {}
        items = [r for r in crows if not r.get("__core_metadata__")]
        core_v2_info = {
            "present": True,
            "path": str(core_v2_path),
            "selected_items": len(items),
            "suites": dict(sorted(Counter(str(r.get("suite")) for r in items).items())),
            "policy_version": meta.get("policy_version") if isinstance(meta, dict) else None,
            "judgeable_candidate_answers_present": False,
            "note": "Prompt-selection evaluation slice (no candidate answers/judge verdicts stored).",
        }

    non_floor_rm2 = [
        r
        for r in rm2_runs
        if "a0-objective-floor" not in r["name"]
        and r["metrics"]["fpr_known_wrong"] is not None
    ]
    fpr_values = [r["metrics"]["fpr_known_wrong"] for r in non_floor_rm2]
    kappa_values = [
        r["metrics"]["cohens_kappa"]
        for r in non_floor_rm2
        if r["metrics"]["cohens_kappa"] is not None
    ]

    return {
        "audit_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nearmiss_corpus_v1": audit_nearmiss_corpus(nearmiss_path, slate_path),
        "core_v2": core_v2_info,
        "rm2_reviewer_ablations": rm2_runs,
        "glm52_reviewer_corpus_direct": glm52_runs,
        "rm2_non_floor_summary": {
            "n_model_runs": len(non_floor_rm2),
            "fpr_min": min(fpr_values) if fpr_values else None,
            "fpr_max": max(fpr_values) if fpr_values else None,
            "cohens_kappa_min": min(kappa_values) if kappa_values else None,
            "cohens_kappa_max": max(kappa_values) if kappa_values else None,
            "protocol_note": (
                "All retained runs used show-candidate-and-ask (Arm a) only; "
                "commit-first (Arm b) and clean-vs-biased rubric (Arm c) await "
                "live EV-29 batch execution."
            ),
        },
    }


def run_stub_suite(n_samples: int = 80) -> dict[str, Any]:
    """Run deterministic EV-29 stub simulation (capable judge + weak-solver control)."""
    samples = build_stub_samples(n_samples=n_samples)
    capable_backend = DeterministicStubJudgeBackend(
        seed=42,
        anchoring_fpr_clean=0.90,
        anchoring_fnr_clean=0.05,
        solve_accuracy=0.875,
        commit_first_fpr_given_solved=0.0,
        commit_first_fpr_given_unsolved=0.20,
        commit_first_fnr_given_solved=0.025,
        commit_first_fnr_given_unsolved=0.15,
        bias_fpr_bump_show=0.075,
        bias_fpr_bump_commit=0.025,
    )
    weak_backend = DeterministicStubJudgeBackend(
        seed=42,
        anchoring_fpr_clean=0.588,
        anchoring_fnr_clean=0.12,
        solve_accuracy=0.35,
        commit_first_fpr_given_solved=0.15,
        commit_first_fpr_given_unsolved=0.90,
        commit_first_fnr_given_solved=0.10,
        commit_first_fnr_given_unsolved=0.30,
        bias_fpr_bump_show=0.10,
        bias_fpr_bump_commit=0.08,
    )
    capable_result = run_ab_experiment(samples, capable_backend)
    weak_result = run_ab_experiment(samples, weak_backend)
    return {
        "stub_mode": True,
        "gpu_or_cpu_inference_executed": False,
        "capable_judge_simulation": capable_result,
        "weak_solver_control_simulation": weak_result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stub", action="store_true", help="Run deterministic offline simulation")
    parser.add_argument("--n-samples", type=int, default=80, help="Stub corpus size (even >= 4)")
    parser.add_argument(
        "--audit-corpora",
        action="store_true",
        help="Audit retained labeled reviewer corpora on disk (read-only)",
    )
    parser.add_argument("--live-url", default=None, help="Local OpenAI-compatible base URL")
    parser.add_argument("--model", default="local-judge", help="Model name for live endpoint")
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Explicit opt-in required to send HTTP requests to --live-url",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.live_url is not None and not args.execute_live:
        raise LiveInferenceBlockedError(
            "--live-url requires explicit --execute-live opt-in; offline default is fail-closed"
        )

    report: dict[str, Any] = {"contract_version": CONTRACT_VERSION}
    if args.stub or (not args.audit_corpora and args.live_url is None):
        report["stub_results"] = run_stub_suite(n_samples=args.n_samples)
    if args.audit_corpora:
        report["corpus_audit"] = audit_retained_corpora()

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
