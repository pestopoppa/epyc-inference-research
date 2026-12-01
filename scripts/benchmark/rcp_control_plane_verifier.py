#!/usr/bin/env python3
"""Offline verifier and audit replay for Reviewer Control Plane (`reviewer-control-plane.md`).

Covers the open non-inference / offline verification slices with zero LLM calls and
zero live service/server mutations:
  1. **RM-3 — Screening-tier protocol**:
     - Small-n per-pairing FA / FR / CR / parse-failure estimates with Wilson 95% CIs.
     - Parallel-reviewer wall-clock cost accounting (SUM on-host, MAX only on
       explicit NUMA-split or MI210-offloaded reviewer paths).
     - Placement-queue-not-``/chat`` and no-concurrent-inference transport discipline
       validation across both planned dry-run queues and live execution rows,
       including detection of legacy unattested execute rows (e.g., RM-3c
       ``results.jsonl`` before RM-3d metadata repair).
     - Quality-versus-cost 3D Pareto promotion rule (``(fa_rate, fr_rate, cost_ms)``)
       from screening tier to confirmation tier (RM-4, ``N >= 100``).
  2. **LB-6 — Budget gate evaluator & OP-5b ratification guard**:
     - Evaluates ``G = delta_p_success_pp / (pct_throughput_reduction / 10.0)``
       (quality gain in pp per 10% throughput cut) against candidate thresholds
       (``T-conservative``, ``T-moderate``, ``T-liberal``), speed-win branch,
       ``review_token_multiplier <= 2.0`` cap, ``P-AB-1`` ``N >= 100`` check,
       orthogonal ``RC-5`` FA/FR e-process auto-demote linkage, and fail-closed
       ``OP-5b`` operator-ratification enforcement.
  3. **RC-6a / P-REV-1 — Protocol ratification & agreement-estimand verifier**:
     - Checks ``MEASUREMENT.md`` (read-only) for actual ``P-REV-1`` ratification.
     - Computes binary & multi-class confusion matrices, separate FA/FR with Wilson
       95% CIs (``RC-11``), ``Cohen's kappa``, ``Gwet's AC1``, prevalence/bias
       indices (kappa-paradox risk disclosure), and all three declared
       tie/abstention estimands (``exclude``, ``recode_as_negative``,
       ``retain_as_third_class``) with explicit abstention rate.
     - Audits real on-disk ``RM-3`` and ``RM-2`` artifacts read-only and reports
       honestly when paths are absent.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

VERIFIER_VERSION = "rcp-control-plane-verifier.v1"

DEFAULT_MEASUREMENT_MD = Path("/workspace/MEASUREMENT.md")
DEFAULT_RM3_REPORTS_DIR = Path("/workspace/repos/epyc-orchestrator/orchestration/reports")
DEFAULT_RM2_ABLATIONS_DIR = Path(
    "/workspace/repos/epyc-inference-research/data/reviewer_model_ablations"
)

PLACEMENT_QUEUE_TRANSPORT = "placement_queue"
FORCED_DIRECT_CHAT_TRANSPORT = "forced_direct_chat"
PLACEMENT_REQUEST_PRIORITY = "background"
PLACEMENT_WORKLOAD_CLASS = "eval_batch"

VALID_ABSTENTION_ESTIMANDS = (
    "exclude",
    "recode_as_negative",
    "retain_as_third_class",
)

OFFLOAD_MODES_ALLOWING_MAX_WALL = frozenset({"numa_split", "mi210_offload"})
APPROVE_TOKENS = frozenset({"approve", "accept", "pass", "true", "1"})
REJECT_TOKENS = frozenset({"reject", "reject_to_empty", "fail", "false", "0"})
ABSTAIN_TOKENS = frozenset({"abstain", "tie", "parse_error", "unknown", "inconclusive", ""})

LONG_DIGIT_RE = re.compile(r"\b[0-9]{12,19}\b")
EXCESS_DECIMAL_RE = re.compile(r"-?\d+\.\d{7,}")
BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:", re.IGNORECASE)


class VerifierValidationError(ValueError):
    """Raised when inputs violate fail-closed verifier contracts."""


def _round6(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    rounded = round(f, 6)
    return 0.0 if rounded == 0.0 else rounded


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise VerifierValidationError(f"{name} must be numeric, got bool")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise VerifierValidationError(f"{name} must be numeric, got {val!r}") from exc
    if not math.isfinite(f):
        raise VerifierValidationError(f"{name} must be finite, got {val!r}")
    return f


def _require_unit_prob(val: Any, name: str) -> float:
    f = _require_finite_float(val, name)
    if f < 0.0 or f > 1.0:
        raise VerifierValidationError(f"{name} must be in [0, 1], got {f}")
    return f


def sanitize_json_numbers(obj: Any) -> Any:
    """Recursively round all floats to <= 6 decimal places and drop non-finite floats."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round6(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_numbers(v) for v in obj]
    return obj


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(sanitize_json_numbers(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_receipt_hygiene(payload: Any) -> dict[str, Any]:
    """Check serialized JSON payload against campaign receipt hygiene constraints."""
    text = json.dumps(payload, sort_keys=True, indent=2)
    tmp_hits = text.count("/tmp/")
    digit_hits = LONG_DIGIT_RE.findall(text)
    decimal_hits = EXCESS_DECIMAL_RE.findall(text)
    belief_hits = BELIEF_TAG_RE.findall(text)
    pushed_val = payload.get("pushed") if isinstance(payload, Mapping) else None
    pushed_ok = pushed_val is None or pushed_val is False
    passed = (
        tmp_hits == 0
        and len(digit_hits) == 0
        and len(decimal_hits) == 0
        and len(belief_hits) == 0
        and pushed_ok
    )
    return {
        "hygiene_passed": passed,
        "tmp_path_count": tmp_hits,
        "long_digit_token_count": len(digit_hits),
        "excess_decimal_count": len(decimal_hits),
        "belief_tag_count": len(belief_hits),
        "pushed_is_false_or_absent": pushed_ok,
    }


def wilson_interval_95(
    successes: int,
    total: int,
    z: float = 1.959964,
) -> list[float] | None:
    """Compute exact 95% Wilson score interval [lo, hi] rounded to 6 decimals."""
    if total < 0 or successes < 0 or successes > total:
        raise VerifierValidationError(
            f"invalid Wilson counts: successes={successes}, total={total}"
        )
    if total == 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return [_round6(lo), _round6(hi)]  # type: ignore[list-item]


def _normalize_gold_label(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "accept" if raw else "reject"
    s = str(raw).strip().lower()
    if s in {"accept", "pass", "true", "1", "good"}:
        return "accept"
    if s in {"reject", "fail", "false", "0", "bad"}:
        return "reject"
    return None


def _normalize_reviewer_decision(raw: Any) -> str:
    if raw is None:
        return "abstain"
    if isinstance(raw, bool):
        return "approve" if raw else "reject"
    s = str(raw).strip().lower()
    if s in APPROVE_TOKENS:
        return "approve"
    if s in REJECT_TOKENS:
        return "reject"
    if s in ABSTAIN_TOKENS:
        return "abstain"
    return "abstain"


# ---------------------------------------------------------------------------
# RC-6a / P-REV-1: Ratification, Chance-Corrected Agreement & Abstention Estimand
# ---------------------------------------------------------------------------


def verify_prev1_ratification(
    measurement_md_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only check for P-REV-1 ratification in MEASUREMENT.md."""
    path = measurement_md_path or DEFAULT_MEASUREMENT_MD
    if not path.exists():
        return {
            "measurement_md_path": str(path),
            "present": False,
            "ratified_in_measurement_md": False,
            "rc6a_status": "MEASUREMENT_MD_NOT_FOUND_FAIL_CLOSED",
        }
    text = path.read_text(encoding="utf-8", errors="replace")
    has_heading = bool(re.search(r"(?m)^#{1,4}\s+P-REV-1\b", text))
    has_token = bool(re.search(r"\bP-REV-1\b", text))
    ratified = has_heading or has_token
    return {
        "measurement_md_path": str(path),
        "present": True,
        "has_prev1_heading": has_heading,
        "has_prev1_reference": has_token,
        "ratified_in_measurement_md": ratified,
        "rc6a_status": "RATIFIED" if ratified else "OPEN_UNMERGED_OBSERVATION_ONLY",
    }


def _binary_agreement_stats(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    n = tp + fp + fn + tn
    if n == 0:
        return {
            "n_evaluated": 0,
            "confusion_matrix": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "raw_agreement": None,
            "f1": None,
            "cohen_kappa": None,
            "gwet_ac1": None,
            "prevalence_index": None,
            "bias_index": None,
            "kappa_paradox_risk": False,
            "fa_rate": None,
            "fa_wilson95": None,
            "fr_rate": None,
            "fr_wilson95": None,
            "fa_fr_ratio": None,
            "n_actually_bad": 0,
            "n_actually_good": 0,
        }

    p_o = (tp + tn) / n
    gold_pos = tp + fn
    gold_neg = fp + tn
    pred_pos = tp + fp
    pred_neg = fn + tn

    p_e_kappa = ((gold_pos * pred_pos) + (gold_neg * pred_neg)) / (n * n)
    if abs(1.0 - p_e_kappa) <= 1e-12:
        kappa: float | None = None
    else:
        kappa = (p_o - p_e_kappa) / (1.0 - p_e_kappa)

    pi_pos = (gold_pos + pred_pos) / (2.0 * n)
    p_e_ac1 = 2.0 * pi_pos * (1.0 - pi_pos)
    if abs(1.0 - p_e_ac1) <= 1e-12:
        gwet_ac1: float | None = None
    else:
        gwet_ac1 = (p_o - p_e_ac1) / (1.0 - p_e_ac1)

    prevalence_index = abs(tp - tn) / n
    bias_index = abs(fp - fn) / n
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    fa_rate = (fp / gold_neg) if gold_neg > 0 else None
    fr_rate = (fn / gold_pos) if gold_pos > 0 else None
    fa_fr_ratio = (
        (fa_rate / fr_rate)
        if (fa_rate is not None and fr_rate is not None and fr_rate > 0.0)
        else None
    )
    kappa_paradox_risk = bool(
        prevalence_index >= 0.4
        or (p_o >= 0.75 and kappa is not None and kappa < 0.4)
    )
    return {
        "n_evaluated": n,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "raw_agreement": _round6(p_o),
        "f1": _round6(f1),
        "cohen_kappa": _round6(kappa),
        "gwet_ac1": _round6(gwet_ac1),
        "prevalence_index": _round6(prevalence_index),
        "bias_index": _round6(bias_index),
        "kappa_paradox_risk": kappa_paradox_risk,
        "fa_rate": _round6(fa_rate),
        "fa_wilson95": wilson_interval_95(fp, gold_neg) if gold_neg > 0 else None,
        "fr_rate": _round6(fr_rate),
        "fr_wilson95": wilson_interval_95(fn, gold_pos) if gold_pos > 0 else None,
        "fa_fr_ratio": _round6(fa_fr_ratio),
        "n_actually_bad": gold_neg,
        "n_actually_good": gold_pos,
    }


def compute_agreement_with_abstention_estimand(
    rows: Sequence[Mapping[str, Any]],
    *,
    estimand: str = "exclude",
) -> dict[str, Any]:
    """Compute RC-6a / intake-876 chance-corrected agreement and RC-11 separate FA/FR.

    Abstention handling is explicitly modeled as a declared estimand choice
    (``exclude``, ``recode_as_negative``, or ``retain_as_third_class``) and the
    abstention rate is always reported rather than silently discarded.
    """
    if estimand not in VALID_ABSTENTION_ESTIMANDS:
        raise VerifierValidationError(
            f"Unsupported abstention estimand {estimand!r}; expected one of {VALID_ABSTENTION_ESTIMANDS}"
        )

    n_total = len(rows)
    n_non_conclusive_gold = 0
    conclusive_pairs: list[tuple[str, str]] = []
    abstention_count = 0

    for row in rows:
        gold = _normalize_gold_label(row.get("gold_label"))
        if gold is None:
            n_non_conclusive_gold += 1
            continue
        pred = _normalize_reviewer_decision(row.get("decision"))
        if pred == "abstain":
            abstention_count += 1
        conclusive_pairs.append((gold, pred))

    n_conclusive = len(conclusive_pairs)
    abstention_rate = (abstention_count / n_conclusive) if n_conclusive > 0 else None

    if estimand in ("exclude", "recode_as_negative"):
        tp = fp = fn = tn = 0
        for gold, pred in conclusive_pairs:
            if pred == "abstain":
                if estimand == "exclude":
                    continue
                pred_eff = "reject"
            else:
                pred_eff = pred
            if gold == "accept" and pred_eff == "approve":
                tp += 1
            elif gold == "reject" and pred_eff == "approve":
                fp += 1
            elif gold == "accept" and pred_eff == "reject":
                fn += 1
            elif gold == "reject" and pred_eff == "reject":
                tn += 1
        stats = _binary_agreement_stats(tp, fp, fn, tn)
        return {
            "estimand": estimand,
            "n_total": n_total,
            "n_conclusive_gold": n_conclusive,
            "n_non_conclusive_gold": n_non_conclusive_gold,
            "abstention_count": abstention_count,
            "abstention_rate": _round6(abstention_rate),
            **stats,
        }

    # retain_as_third_class: categories = ("accept_approve", "reject", "abstain")
    # Gold sits in {"accept_approve", "reject"}; predictions sit in all 3.
    categories = ("accept_approve", "reject", "abstain")
    matrix: dict[str, dict[str, int]] = {
        "accept": {"approve": 0, "reject": 0, "abstain": 0},
        "reject": {"approve": 0, "reject": 0, "abstain": 0},
    }
    gold_counts = {c: 0 for c in categories}
    pred_counts = {c: 0 for c in categories}
    agree = 0
    for gold, pred in conclusive_pairs:
        matrix[gold][pred] += 1
        g_cat = "accept_approve" if gold == "accept" else "reject"
        p_cat = "accept_approve" if pred == "approve" else pred
        gold_counts[g_cat] += 1
        pred_counts[p_cat] += 1
        if g_cat == p_cat:
            agree += 1

    if n_conclusive == 0:
        return {
            "estimand": estimand,
            "n_total": n_total,
            "n_conclusive_gold": 0,
            "n_non_conclusive_gold": n_non_conclusive_gold,
            "abstention_count": 0,
            "abstention_rate": None,
            "n_evaluated": 0,
            "confusion_matrix_3class": matrix,
            "raw_agreement": None,
            "cohen_kappa": None,
            "gwet_ac1": None,
            "fa_rate": None,
            "fa_wilson95": None,
            "fr_rate": None,
            "fr_wilson95": None,
            "fa_fr_ratio": None,
        }

    p_o = agree / n_conclusive
    p_e_kappa = sum(
        (gold_counts[c] / n_conclusive) * (pred_counts[c] / n_conclusive) for c in categories
    )
    kappa = (p_o - p_e_kappa) / (1.0 - p_e_kappa) if abs(1.0 - p_e_kappa) > 1e-12 else None

    q = len(categories)
    pi_vals = [(gold_counts[c] + pred_counts[c]) / (2.0 * n_conclusive) for c in categories]
    p_e_ac1 = (1.0 / (q - 1)) * sum(pi * (1.0 - pi) for pi in pi_vals)
    gwet_ac1 = (p_o - p_e_ac1) / (1.0 - p_e_ac1) if abs(1.0 - p_e_ac1) > 1e-12 else None

    gold_neg = matrix["reject"]["approve"] + matrix["reject"]["reject"] + matrix["reject"]["abstain"]
    gold_pos = matrix["accept"]["approve"] + matrix["accept"]["reject"] + matrix["accept"]["abstain"]
    fp = matrix["reject"]["approve"]
    fn_incl_abstain = matrix["accept"]["reject"] + matrix["accept"]["abstain"]
    fa_rate = (fp / gold_neg) if gold_neg > 0 else None
    fr_rate = (fn_incl_abstain / gold_pos) if gold_pos > 0 else None
    fa_fr_ratio = (
        (fa_rate / fr_rate)
        if (fa_rate is not None and fr_rate is not None and fr_rate > 0.0)
        else None
    )
    return {
        "estimand": estimand,
        "n_total": n_total,
        "n_conclusive_gold": n_conclusive,
        "n_non_conclusive_gold": n_non_conclusive_gold,
        "abstention_count": abstention_count,
        "abstention_rate": _round6(abstention_rate),
        "n_evaluated": n_conclusive,
        "confusion_matrix_3class": matrix,
        "raw_agreement": _round6(p_o),
        "cohen_kappa": _round6(kappa),
        "gwet_ac1": _round6(gwet_ac1),
        "fa_rate": _round6(fa_rate),
        "fa_wilson95": wilson_interval_95(fp, gold_neg) if gold_neg > 0 else None,
        "fr_rate": _round6(fr_rate),
        "fr_wilson95": wilson_interval_95(fn_incl_abstain, gold_pos) if gold_pos > 0 else None,
        "fa_fr_ratio": _round6(fa_fr_ratio),
    }


def audit_calibration_report_prev1_claims(
    report: Mapping[str, Any] | None,
    run_manifest: Mapping[str, Any] | None,
    *,
    ratified_in_measurement_md: bool,
    decisions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit a calibration report + manifest for RC-6a/P-REV-1 compliance and agreement stats."""
    violations: list[str] = []
    manifest_obs_only = (
        run_manifest.get("observation_only") if isinstance(run_manifest, Mapping) else None
    )
    manifest_attest = (
        str(run_manifest.get("protocol_attestation") or "")
        if isinstance(run_manifest, Mapping)
        else ""
    )
    report_meas = report.get("measurement", {}) if isinstance(report, Mapping) else {}
    report_grade = report_meas.get("grade") if isinstance(report_meas, Mapping) else None
    report_run_manifest = (
        report_meas.get("run_manifest", {}) if isinstance(report_meas, Mapping) else {}
    )
    report_obs_only = (
        report_run_manifest.get("observation_only")
        if isinstance(report_run_manifest, Mapping)
        else None
    )

    claims_decision_grade = (
        report_grade == "decision"
        or manifest_obs_only is False
        or report_obs_only is False
    )
    if claims_decision_grade and not ratified_in_measurement_md:
        violations.append("PREMATURE_DECISION_GRADE_CLAIM_PRE_RC6A")

    overall = report.get("overall", {}) if isinstance(report, Mapping) else {}
    if isinstance(report, Mapping) and overall:
        if "fa_rate" not in overall or "fr_rate" not in overall:
            violations.append("RC11_MISSING_SEPARATE_FA_OR_FR")
        cr_block = overall.get("consistency_rate")
        if isinstance(cr_block, Mapping) and not cr_block.get("caveat"):
            violations.append("MISSING_CR_INFLATION_CAVEAT")

    agreement_estimands: dict[str, Any] | None = None
    if decisions is not None:
        agreement_estimands = {
            est: compute_agreement_with_abstention_estimand(decisions, estimand=est)
            for est in VALID_ABSTENTION_ESTIMANDS
        }
        if isinstance(report, Mapping) and "cohen_kappa" not in overall:
            violations.append("MISSING_CHANCE_CORRECTED_AGREEMENT_DISCLOSURE")

    return {
        "ratified_in_measurement_md": ratified_in_measurement_md,
        "claims_decision_grade": claims_decision_grade,
        "manifest_observation_only": manifest_obs_only,
        "manifest_attestation": manifest_attest or None,
        "report_grade": report_grade,
        "compliant": len(violations) == 0,
        "violations": violations,
        "agreement_estimands": agreement_estimands,
    }


# ---------------------------------------------------------------------------
# RM-3: Placement-Queue Discipline, Small-N Scorer, and Pareto Promotion Rule
# ---------------------------------------------------------------------------


def verify_screening_queue_transport(
    queue_doc: Mapping[str, Any],
    *,
    require_row_id_filter: bool = False,
) -> dict[str, Any]:
    """Validate RM-3 dry-run / resolved screening queue transport discipline."""
    violations: list[str] = []
    if not isinstance(queue_doc, Mapping):
        return {
            "compliant": False,
            "n_jobs": 0,
            "violations": ["INVALID_QUEUE_DOCUMENT"],
            "job_violations": [],
        }

    if queue_doc.get("inference_ran") is True:
        violations.append("DRYRUN_QUEUE_CLAIMS_INFERENCE_RAN")

    top_transport = queue_doc.get("transport")
    if isinstance(top_transport, Mapping):
        if top_transport.get("transport") != PLACEMENT_QUEUE_TRANSPORT:
            violations.append("QUEUE_TRANSPORT_NOT_PLACEMENT_QUEUE")
        if top_transport.get("uses_chat_endpoint") is not False:
            violations.append("QUEUE_USES_CHAT_ENDPOINT")
        if top_transport.get("request_priority") != PLACEMENT_REQUEST_PRIORITY:
            violations.append("QUEUE_PRIORITY_NOT_BACKGROUND")
        if top_transport.get("workload_class") != PLACEMENT_WORKLOAD_CLASS:
            violations.append("QUEUE_WORKLOAD_NOT_EVAL_BATCH")

    if require_row_id_filter:
        prov = queue_doc.get("provenance") or {}
        cslice = queue_doc.get("corpus_slice") or {}
        has_filter = bool(prov.get("row_id_filter_sha256") or cslice.get("row_id_filter_sha256"))
        if not has_filter:
            violations.append("MISSING_ROW_ID_FILTER_PROVENANCE")

    jobs = queue_doc.get("jobs")
    if jobs is None:
        jobs = queue_doc.get("queue")
    if not isinstance(jobs, list) or len(jobs) == 0:
        violations.append("EMPTY_QUEUE")
        return {
            "compliant": False,
            "n_jobs": 0,
            "violations": violations,
            "job_violations": [],
        }

    job_violations: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        if not isinstance(job, Mapping):
            job_violations.append({"index": idx, "reasons": ["NOT_A_MAPPING"]})
            continue
        reasons: list[str] = []
        t_val = job.get("transport", job.get("dispatch"))
        if t_val != PLACEMENT_QUEUE_TRANSPORT:
            reasons.append(f"TRANSPORT_NOT_PLACEMENT_QUEUE:{t_val!r}")
        if job.get("uses_chat_endpoint") is True:
            reasons.append("CHAT_ENDPOINT_FORBIDDEN")
        if job.get("force_mode") == "direct":
            reasons.append("FORCE_MODE_DIRECT_FORBIDDEN")
        if "request_priority" in job and job.get("request_priority") != PLACEMENT_REQUEST_PRIORITY:
            reasons.append(f"WRONG_REQUEST_PRIORITY:{job.get('request_priority')!r}")
        if "workload_class" in job and job.get("workload_class") != PLACEMENT_WORKLOAD_CLASS:
            reasons.append(f"WRONG_WORKLOAD_CLASS:{job.get('workload_class')!r}")
        if job.get("coresidency_fits") is False:
            reasons.append("CORESIDENCY_UNFIT")
        if reasons:
            job_violations.append(
                {
                    "index": idx,
                    "pairing_id": job.get("pairing_id"),
                    "reasons": reasons,
                }
            )

    if job_violations:
        violations.append(f"JOB_TRANSPORT_VIOLATIONS:{len(job_violations)}")

    return {
        "compliant": len(violations) == 0,
        "n_jobs": len(jobs),
        "violations": violations,
        "job_violations": job_violations,
    }


def verify_screening_result_transport(
    result_row: Mapping[str, Any],
    *,
    live_envelope: Mapping[str, Any] | None = None,
    summary_text: str | None = None,
    no_concurrent_inference: bool = True,
) -> dict[str, Any]:
    """Validate whether a screening result row obeys RM-3 placement-queue + no-concurrency rules."""
    reasons: list[str] = []
    if not isinstance(result_row, Mapping):
        return {
            "placement_queue_compliant": False,
            "reasons": ["NOT_A_MAPPING"],
            "effective_transport": "invalid",
        }

    if not no_concurrent_inference or result_row.get("concurrent_inference_detected") is True:
        reasons.append("CONCURRENT_INFERENCE_VIOLATION")

    row_transport = result_row.get("transport")
    exec_t = result_row.get("execution_transport")
    summary_mentions_forced_chat = bool(
        summary_text
        and re.search(
            r"forced[\s-]+direct[\s-]+`?/chat`?|uses_chat_endpoint\s*=\s*true",
            summary_text,
            re.I,
        )
    )
    live_mode_execute = bool(
        isinstance(live_envelope, Mapping)
        and (live_envelope.get("mode") == "execute" or live_envelope.get("inference_ran") is True)
    )

    if row_transport == FORCED_DIRECT_CHAT_TRANSPORT:
        reasons.append("TRANSPORT_FORCED_DIRECT_CHAT")

    if isinstance(exec_t, Mapping):
        if exec_t.get("transport") != PLACEMENT_QUEUE_TRANSPORT:
            reasons.append(f"EXEC_TRANSPORT_NOT_PLACEMENT_QUEUE:{exec_t.get('transport')!r}")
        if exec_t.get("uses_chat_endpoint") is True:
            reasons.append("USES_CHAT_ENDPOINT_TRUE")
        if exec_t.get("force_mode") == "direct":
            reasons.append("FORCE_MODE_DIRECT")
        if exec_t.get("request_priority") != PLACEMENT_REQUEST_PRIORITY:
            reasons.append("EXEC_PRIORITY_NOT_BACKGROUND")
        if exec_t.get("workload_class") != PLACEMENT_WORKLOAD_CLASS:
            reasons.append("EXEC_WORKLOAD_NOT_EVAL_BATCH")
        effective_transport = str(exec_t.get("transport") or row_transport or "unknown")
    else:
        if row_transport != PLACEMENT_QUEUE_TRANSPORT:
            reasons.append(f"ROW_TRANSPORT_NOT_PLACEMENT_QUEUE:{row_transport!r}")
        if live_mode_execute or summary_mentions_forced_chat:
            reasons.append("UNATTESTED_LEGACY_EXECUTE_TRANSPORT")
            if row_transport == PLACEMENT_QUEUE_TRANSPORT and summary_mentions_forced_chat:
                reasons.append("TRANSPORT_METADATA_CONTRADICTION")
            effective_transport = (
                FORCED_DIRECT_CHAT_TRANSPORT if summary_mentions_forced_chat else "unattested"
            )
        else:
            reasons.append("MISSING_EXECUTION_TRANSPORT_ATTESTATION")
            effective_transport = "unattested"

    return {
        "placement_queue_compliant": len(reasons) == 0,
        "reasons": reasons,
        "declared_transport": row_transport,
        "effective_transport": effective_transport,
    }


def score_screening_pairing_decisions(
    pairing_meta: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    *,
    parallel_reviewers: int = 1,
    offload_mode: str = "on_host",
    reviewer_latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute small-n RM-3 FA/FR/CR/latency summary with Wilson 95% CIs and SUM-not-MAX wall."""
    if parallel_reviewers < 1:
        raise VerifierValidationError(
            f"parallel_reviewers must be >= 1, got {parallel_reviewers}"
        )

    fp = tn = fn = tp = 0
    parse_errors = 0
    latencies: list[float] = []
    n_inconclusive = 0

    for row in decisions:
        gate = _normalize_gold_label(
            row.get("gate") if row.get("gate") is not None else row.get("gold_label")
        )
        raw_dec = str(row.get("decision") or "").strip().lower()
        if raw_dec == "parse_error" or row.get("parse_failure"):
            parse_errors += 1
        lat = row.get("latency_ms")
        if isinstance(lat, (int, float)) and not isinstance(lat, bool) and math.isfinite(float(lat)):
            latencies.append(float(lat))

        if gate is None:
            n_inconclusive += 1
            continue
        dec = _normalize_reviewer_decision(raw_dec)
        if gate == "reject":
            if dec == "approve":
                fp += 1
            elif dec == "reject":
                tn += 1
            else:
                # Abstention on defective patch is not an accept.
                tn += 1
        elif gate == "accept":
            if dec == "approve":
                tp += 1
            else:
                fn += 1

    n_fail = fp + tn
    n_pass = tp + fn
    n_conclusive = n_fail + n_pass
    n_scored = len(decisions)

    fa_rate = (fp / n_fail) if n_fail > 0 else None
    fr_rate = (fn / n_pass) if n_pass > 0 else None
    cr_rate = ((tp + tn) / n_conclusive) if n_conclusive > 0 else None
    fa_fr_ratio = (
        (fa_rate / fr_rate)
        if (fa_rate is not None and fr_rate is not None and fr_rate > 0.0)
        else None
    )
    parse_failure_rate = (parse_errors / n_scored) if n_scored > 0 else None

    mean_latency_ms = (sum(latencies) / len(latencies)) if latencies else None
    if reviewer_latencies_ms is not None and len(reviewer_latencies_ms) > 0:
        valid_lats = [_require_finite_float(x, "reviewer_latencies_ms") for x in reviewer_latencies_ms]
        if offload_mode in OFFLOAD_MODES_ALLOWING_MAX_WALL:
            effective_cost_ms: float | None = max(valid_lats)
            wall_model = f"max_{offload_mode}"
        else:
            effective_cost_ms = sum(valid_lats)
            wall_model = "sum_on_host"
    elif mean_latency_ms is not None:
        if parallel_reviewers > 1 and offload_mode not in OFFLOAD_MODES_ALLOWING_MAX_WALL:
            effective_cost_ms = mean_latency_ms * parallel_reviewers
            wall_model = "sum_on_host"
        else:
            effective_cost_ms = mean_latency_ms
            wall_model = (
                f"max_{offload_mode}"
                if parallel_reviewers > 1 and offload_mode in OFFLOAD_MODES_ALLOWING_MAX_WALL
                else "single_reviewer"
            )
    else:
        effective_cost_ms = None
        wall_model = "missing_latency"

    out = dict(pairing_meta)
    out.update(
        {
            "n_scored": n_scored,
            "n_conclusive": n_conclusive,
            "n_gate_fail": n_fail,
            "n_gate_pass": n_pass,
            "n_inconclusive_gate": n_inconclusive,
            "reviewer_fa_rate": _round6(fa_rate),
            "fa_wilson95": wilson_interval_95(fp, n_fail) if n_fail > 0 else None,
            "reviewer_fr_rate": _round6(fr_rate),
            "fr_wilson95": wilson_interval_95(fn, n_pass) if n_pass > 0 else None,
            "consistency_rate": _round6(cr_rate),
            "cr_wilson95": wilson_interval_95(tp + tn, n_conclusive) if n_conclusive > 0 else None,
            "reviewer_fa_fr_ratio": _round6(fa_fr_ratio),
            "parse_failure_rate": _round6(parse_failure_rate),
            "review_decision_latency_ms": _round6(mean_latency_ms),
            "effective_cost_ms": _round6(effective_cost_ms),
            "wall_clock_model": wall_model,
            "parallel_reviewers": parallel_reviewers,
            "offload_mode": offload_mode,
            "observation_only": True,
        }
    )
    return out


@dataclass(frozen=True)
class RM3PromotionPolicy:
    """Quality-versus-cost Pareto promotion rule from screening (RM-3) to confirmation (RM-4)."""

    min_conclusive_n: int = 12
    max_fa_rate: float = 0.35
    max_fr_rate: float = 0.50
    max_parse_failure_rate: float = 0.05
    max_cost_ms: float = 60000.0
    require_placement_queue: bool = True
    confirmation_target_n: int = 100


def _compute_effective_cost_ms(row: Mapping[str, Any]) -> tuple[float | None, str]:
    parallel_n = int(row.get("parallel_reviewers", 1) or 1)
    offload_mode = str(row.get("offload_mode") or "on_host")
    if row.get("effective_cost_ms") is not None and parallel_n == 1:
        return _require_finite_float(row["effective_cost_ms"], "effective_cost_ms"), str(
            row.get("wall_clock_model") or "single_reviewer"
        )
    rev_lats = row.get("reviewer_latencies_ms")
    if isinstance(rev_lats, Sequence) and not isinstance(rev_lats, (str, bytes)) and len(rev_lats) > 0:
        vals = [_require_finite_float(x, "reviewer_latencies_ms") for x in rev_lats]
        if offload_mode in OFFLOAD_MODES_ALLOWING_MAX_WALL:
            return max(vals), f"max_{offload_mode}"
        return sum(vals), "sum_on_host"
    raw_cost = row.get("effective_cost_ms", row.get("review_decision_latency_ms"))
    if raw_cost is None:
        return None, "missing_latency"
    base_cost = _require_finite_float(raw_cost, "review_decision_latency_ms")
    if parallel_n > 1 and offload_mode not in OFFLOAD_MODES_ALLOWING_MAX_WALL:
        if row.get("wall_clock_model") == "sum_on_host" and row.get("effective_cost_ms") is not None:
            return base_cost, "sum_on_host"
        return base_cost * parallel_n, "sum_on_host"
    return base_cost, (
        f"max_{offload_mode}"
        if parallel_n > 1 and offload_mode in OFFLOAD_MODES_ALLOWING_MAX_WALL
        else "single_reviewer"
    )


def _dominates_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """True iff objective vector a <= b on all 3 minimized axes and < on at least one."""
    return (
        a[0] <= b[0]
        and a[1] <= b[1]
        and a[2] <= b[2]
        and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])
    )


def evaluate_rm3_pareto_promotion(
    pairings: Sequence[Mapping[str, Any]],
    *,
    policy: RM3PromotionPolicy | None = None,
    ratified_in_measurement_md: bool = False,
) -> dict[str, Any]:
    """Apply RM-3 transport, quality-guard, and 3D (FA, FR, cost_ms) Pareto promotion rule."""
    pol = policy or RM3PromotionPolicy()
    if pol.min_conclusive_n <= 0:
        raise VerifierValidationError("min_conclusive_n must be > 0")

    assessed: list[dict[str, Any]] = []
    admissible_indices: list[int] = []

    for idx, row in enumerate(pairings):
        pairing_id = str(row.get("pairing_id") or f"pairing_{idx}")
        reasons: list[str] = []

        transport_check = verify_screening_result_transport(
            row,
            live_envelope=row.get("_live_envelope") if isinstance(row.get("_live_envelope"), Mapping) else None,
            summary_text=row.get("_summary_text") if isinstance(row.get("_summary_text"), str) else None,
            no_concurrent_inference=bool(row.get("no_concurrent_inference", True)),
        )
        if pol.require_placement_queue and not transport_check["placement_queue_compliant"]:
            reasons.extend(transport_check["reasons"])

        n_conclusive = row.get("n_conclusive")
        if not isinstance(n_conclusive, int) or isinstance(n_conclusive, bool) or n_conclusive < pol.min_conclusive_n:
            reasons.append(f"INSUFFICIENT_CONCLUSIVE_N:{n_conclusive!r}<{pol.min_conclusive_n}")

        fa_raw = row.get("reviewer_fa_rate")
        fr_raw = row.get("reviewer_fr_rate")
        if fa_raw is None or fr_raw is None:
            reasons.append("RC11_MISSING_FA_OR_FR")
            fa_val = None
            fr_val = None
        else:
            fa_val = _require_unit_prob(fa_raw, f"{pairing_id}.reviewer_fa_rate")
            fr_val = _require_unit_prob(fr_raw, f"{pairing_id}.reviewer_fr_rate")
            if fa_val > pol.max_fa_rate:
                reasons.append(f"FA_ABOVE_SCREENING_CAP:{_round6(fa_val)}>{pol.max_fa_rate}")
            if fr_val > pol.max_fr_rate:
                reasons.append(f"FR_ABOVE_SCREENING_CAP:{_round6(fr_val)}>{pol.max_fr_rate}")

        parse_raw = row.get("parse_failure_rate")
        if parse_raw is not None:
            parse_val = _require_unit_prob(parse_raw, f"{pairing_id}.parse_failure_rate")
            if parse_val > pol.max_parse_failure_rate:
                reasons.append(
                    f"PARSE_FAILURE_ABOVE_CAP:{_round6(parse_val)}>{pol.max_parse_failure_rate}"
                )

        cost_ms, wall_model = _compute_effective_cost_ms(row)
        if cost_ms is None or cost_ms <= 0.0:
            reasons.append("MISSING_OR_NONPOSITIVE_COST_MS")
        elif cost_ms > pol.max_cost_ms:
            reasons.append(f"COST_ABOVE_CAP:{_round6(cost_ms)}>{pol.max_cost_ms}")

        entry = {
            "pairing_id": pairing_id,
            "reviewer": row.get("reviewer"),
            "architect": row.get("architect"),
            "grader": row.get("grader"),
            "cross_family": row.get("cross_family"),
            "n_conclusive": n_conclusive,
            "reviewer_fa_rate": _round6(fa_val),
            "reviewer_fr_rate": _round6(fr_val),
            "consistency_rate": _round6(
                _require_unit_prob(row["consistency_rate"], "consistency_rate")
                if row.get("consistency_rate") is not None
                else None
            ),
            "effective_cost_ms": _round6(cost_ms),
            "wall_clock_model": wall_model,
            "transport_compliant": transport_check["placement_queue_compliant"],
            "effective_transport": transport_check["effective_transport"],
            "ineligibility_reasons": sorted(set(reasons)),
            "is_pareto_frontier": False,
            "dominated_by": [],
            "promotion_decision": "INELIGIBLE",
            "confirmation_target_n": pol.confirmation_target_n,
            "observation_only": not ratified_in_measurement_md,
        }
        if not entry["ineligibility_reasons"]:
            admissible_indices.append(len(assessed))
        assessed.append(entry)

    for i in admissible_indices:
        vec_i = (
            float(assessed[i]["reviewer_fa_rate"]),
            float(assessed[i]["reviewer_fr_rate"]),
            float(assessed[i]["effective_cost_ms"]),
        )
        dominators: list[str] = []
        for j in admissible_indices:
            if i == j:
                continue
            vec_j = (
                float(assessed[j]["reviewer_fa_rate"]),
                float(assessed[j]["reviewer_fr_rate"]),
                float(assessed[j]["effective_cost_ms"]),
            )
            if _dominates_3d(vec_j, vec_i):
                dominators.append(assessed[j]["pairing_id"])
        if dominators:
            assessed[i]["dominated_by"] = sorted(dominators)
            assessed[i]["promotion_decision"] = "REJECT_DOMINATED"
        else:
            assessed[i]["is_pareto_frontier"] = True
            assessed[i]["promotion_decision"] = "PROMOTE_TO_CONFIRMATION"

    promoted = [e["pairing_id"] for e in assessed if e["promotion_decision"] == "PROMOTE_TO_CONFIRMATION"]
    dominated = [e["pairing_id"] for e in assessed if e["promotion_decision"] == "REJECT_DOMINATED"]
    ineligible = [e["pairing_id"] for e in assessed if e["promotion_decision"] == "INELIGIBLE"]

    return {
        "policy": dataclasses.asdict(pol),
        "ratified_in_measurement_md": ratified_in_measurement_md,
        "n_candidates": len(assessed),
        "n_admissible": len(admissible_indices),
        "n_promoted": len(promoted),
        "promoted_pairings": promoted,
        "dominated_pairings": dominated,
        "ineligible_pairings": ineligible,
        "evaluations": assessed,
    }


# ---------------------------------------------------------------------------
# LB-6: Budget Gate Evaluator & OP-5b Ratification Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LB6ThresholdSpec:
    tier_name: str
    min_g_per_10pct: float
    min_delta_p_pp: float
    max_pct_throughput_reduction: float
    strict_gt: bool = False


LB6_CANDIDATE_TIERS: dict[str, LB6ThresholdSpec] = {
    "T-conservative": LB6ThresholdSpec(
        tier_name="T-conservative",
        min_g_per_10pct=0.5,
        min_delta_p_pp=2.0,
        max_pct_throughput_reduction=25.0,
        strict_gt=False,
    ),
    "T-moderate": LB6ThresholdSpec(
        tier_name="T-moderate",
        min_g_per_10pct=0.25,
        min_delta_p_pp=1.0,
        max_pct_throughput_reduction=40.0,
        strict_gt=False,
    ),
    "T-liberal": LB6ThresholdSpec(
        tier_name="T-liberal",
        min_g_per_10pct=0.0,
        min_delta_p_pp=0.0,
        max_pct_throughput_reduction=50.0,
        strict_gt=True,
    ),
}

LB6_MAX_REVIEW_TOKEN_MULTIPLIER = 2.0
LB6_MIN_PAIRED_N = 100


def evaluate_lb6_budget_gate(
    *,
    p_success_plane: float,
    p_success_baseline: float,
    task_rate_plane: float,
    task_rate_baseline: float,
    n_paired: int,
    tier: str = "T-conservative",
    review_token_multiplier: float | None = None,
    fa_eprocess_confirmed_breach: bool = False,
    fr_eprocess_confirmed_breach: bool = False,
    operator_threshold_ratified: bool = False,
    op5b_attestation: str | None = None,
    is_live_config: bool = False,
) -> dict[str, Any]:
    """Evaluate the LB-6 quality-gain-per-throughput-cost budget gate with RC-5 + OP-5b guards."""
    if tier not in LB6_CANDIDATE_TIERS:
        raise VerifierValidationError(
            f"Unknown LB-6 tier {tier!r}; expected one of {tuple(LB6_CANDIDATE_TIERS)}"
        )
    if isinstance(n_paired, bool) or n_paired < 0:
        raise VerifierValidationError(f"n_paired must be non-negative int, got {n_paired!r}")

    p_plane = _require_unit_prob(p_success_plane, "p_success_plane")
    p_base = _require_unit_prob(p_success_baseline, "p_success_baseline")
    rate_plane = _require_finite_float(task_rate_plane, "task_rate_plane")
    rate_base = _require_finite_float(task_rate_baseline, "task_rate_baseline")
    if rate_plane <= 0.0 or rate_base <= 0.0:
        raise VerifierValidationError("task_rate_plane and task_rate_baseline must be > 0")

    spec = LB6_CANDIDATE_TIERS[tier]
    delta_p_pp = (p_plane - p_base) * 100.0
    pct_reduction = 100.0 * (rate_base - rate_plane) / rate_base
    speed_win = pct_reduction <= 0.0

    if speed_win:
        g_per_10pct: float | None = None
        g_per_1pct: float | None = None
    else:
        g_per_10pct = delta_p_pp / (pct_reduction / 10.0)
        g_per_1pct = delta_p_pp / pct_reduction

    reasons: list[str] = []
    if n_paired < LB6_MIN_PAIRED_N:
        reasons.append(f"UNDERPOWERED_PAIRED_N:{n_paired}<{LB6_MIN_PAIRED_N}")

    if spec.strict_gt:
        if not (delta_p_pp > spec.min_delta_p_pp):
            reasons.append(f"DELTA_P_PP_NOT_POSITIVE:{_round6(delta_p_pp)}<={spec.min_delta_p_pp}")
    else:
        if delta_p_pp < spec.min_delta_p_pp:
            reasons.append(f"DELTA_P_PP_BELOW_FLOOR:{_round6(delta_p_pp)}<{spec.min_delta_p_pp}")

    if not speed_win:
        if pct_reduction > spec.max_pct_throughput_reduction:
            reasons.append(
                f"THROUGHPUT_REDUCTION_ABOVE_CEILING:{_round6(pct_reduction)}>{spec.max_pct_throughput_reduction}"
            )
        assert g_per_10pct is not None
        if spec.strict_gt:
            if not (g_per_10pct > spec.min_g_per_10pct):
                reasons.append(f"G_RATIO_BELOW_TIER:{_round6(g_per_10pct)}<={spec.min_g_per_10pct}")
        else:
            if g_per_10pct < spec.min_g_per_10pct:
                reasons.append(f"G_RATIO_BELOW_TIER:{_round6(g_per_10pct)}<{spec.min_g_per_10pct}")

    token_mult_val: float | None = None
    token_multiplier_ok = True
    if review_token_multiplier is not None:
        token_mult_val = _require_finite_float(review_token_multiplier, "review_token_multiplier")
        if token_mult_val <= 0.0:
            raise VerifierValidationError("review_token_multiplier must be > 0")
        if token_mult_val > LB6_MAX_REVIEW_TOKEN_MULTIPLIER:
            token_multiplier_ok = False
            reasons.append(
                f"TOKEN_MULTIPLIER_ABOVE_CEILING:{_round6(token_mult_val)}>{LB6_MAX_REVIEW_TOKEN_MULTIPLIER}"
            )

    calibration_gate_passed = not (fa_eprocess_confirmed_breach or fr_eprocess_confirmed_breach)
    if fa_eprocess_confirmed_breach:
        reasons.append("RC5_FA_EPROCESS_BREACH")
    if fr_eprocess_confirmed_breach:
        reasons.append("RC5_FR_EPROCESS_BREACH")

    budget_criteria_passed = all(
        not r.startswith(("DELTA_P_", "THROUGHPUT_REDUCTION_", "G_RATIO_", "TOKEN_MULTIPLIER_"))
        for r in reasons
    )
    paired_n_ok = n_paired >= LB6_MIN_PAIRED_N

    attest_clean = (op5b_attestation or "").strip()
    op5b_valid = bool(operator_threshold_ratified and len(attest_clean) >= 8)
    if operator_threshold_ratified and not op5b_valid:
        reasons.append("OP5B_MISSING_VALID_ATTESTATION")

    auto_demote_to_shadow = bool(
        (not calibration_gate_passed)
        or (is_live_config and not budget_criteria_passed)
    )

    if not calibration_gate_passed:
        verdict = "AUTO_DEMOTE_TO_SHADOW"
    elif is_live_config and not budget_criteria_passed:
        verdict = "AUTO_DEMOTE_TO_SHADOW"
    elif not paired_n_ok:
        verdict = "REJECT_UNDERPOWERED_N"
    elif not budget_criteria_passed:
        verdict = "REJECT_BUDGET_GATE"
    elif not op5b_valid:
        verdict = "OBSERVATION_ONLY_PENDING_OP5B"
    else:
        verdict = "ENFORCE_APPROVED"

    return {
        "tier": tier,
        "tier_spec": dataclasses.asdict(spec),
        "n_paired": n_paired,
        "paired_n_ok": paired_n_ok,
        "delta_p_success_pp": _round6(delta_p_pp),
        "pct_throughput_reduction": _round6(pct_reduction),
        "speed_win": speed_win,
        "g_pp_per_10pct_cut": _round6(g_per_10pct),
        "g_pp_per_1pct_cut": _round6(g_per_1pct),
        "review_token_multiplier": _round6(token_mult_val),
        "token_multiplier_ok": token_multiplier_ok,
        "budget_gate_passed": budget_criteria_passed,
        "calibration_gate_passed": calibration_gate_passed,
        "auto_demote_to_shadow": auto_demote_to_shadow,
        "op5b_ratified": op5b_valid,
        "verdict": verdict,
        "reasons": sorted(set(reasons)),
    }


# ---------------------------------------------------------------------------
# Read-Only On-Disk Audit
# ---------------------------------------------------------------------------


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _load_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    except Exception:  # noqa: BLE001
        return []
    return rows


def audit_on_disk_rcp_artifacts(
    *,
    measurement_md_path: Path | None = None,
    rm3_reports_dir: Path | None = None,
    rm2_ablations_dir: Path | None = None,
) -> dict[str, Any]:
    """Read-only audit of real on-disk RM-3, RM-2, and MEASUREMENT.md artifacts."""
    meas_path = measurement_md_path or DEFAULT_MEASUREMENT_MD
    rm3_dir = rm3_reports_dir or DEFAULT_RM3_REPORTS_DIR
    rm2_dir = rm2_ablations_dir or DEFAULT_RM2_ABLATIONS_DIR

    meas_audit = verify_prev1_ratification(meas_path)
    ratified = bool(meas_audit["ratified_in_measurement_md"])

    # 1. RM-3 dry-run top64 queue
    dryrun_queue_path = (
        rm3_dir
        / "rm3_ccrab_p_rev1_screening_dryrun_20260719T215914Z"
        / "resolved_queue_code_top64.json"
    )
    if dryrun_queue_path.exists():
        qdoc = _load_json_safe(dryrun_queue_path)
        dryrun_audit: dict[str, Any] = {
            "present": True,
            "path": str(dryrun_queue_path),
            **(
                verify_screening_queue_transport(qdoc, require_row_id_filter=True)
                if qdoc is not None
                else {"compliant": False, "violations": ["JSON_PARSE_ERROR"]}
            ),
        }
    else:
        dryrun_audit = {"present": False, "path": str(dryrun_queue_path)}

    # 2. RM-3c live frontdoor slice
    live_dir = rm3_dir / "rm3_ccrab_p_rev1_screening_live_frontdoor_slice_20260719T221931Z"
    if live_dir.exists():
        live_queue_doc = _load_json_safe(live_dir / "resolved_queue_dryrun.json")
        live_env = _load_json_safe(live_dir / "live_result.json")
        live_rows = _load_jsonl_safe(live_dir / "results.jsonl")
        summary_path = live_dir / "summary.md"
        summary_text = summary_path.read_text(encoding="utf-8", errors="replace") if summary_path.exists() else None

        enriched_rows: list[dict[str, Any]] = []
        for row in live_rows:
            r_copy = dict(row)
            if live_env is not None:
                r_copy["_live_envelope"] = live_env
            if summary_text is not None:
                r_copy["_summary_text"] = summary_text
            enriched_rows.append(r_copy)

        promo = evaluate_rm3_pareto_promotion(
            enriched_rows,
            ratified_in_measurement_md=ratified,
        )
        live_audit: dict[str, Any] = {
            "present": True,
            "path": str(live_dir),
            "dryrun_queue_audit": (
                verify_screening_queue_transport(live_queue_doc, require_row_id_filter=True)
                if live_queue_doc is not None
                else {"compliant": False, "violations": ["MISSING_OR_INVALID_DRYRUN_QUEUE"]}
            ),
            "n_result_rows": len(live_rows),
            "pareto_promotion_audit": promo,
        }
    else:
        live_audit = {"present": False, "path": str(live_dir)}

    # 3. RM-2 ablation directories (RC-6a premature-claim + kappa/AC1 audit)
    rm2_audits: list[dict[str, Any]] = []
    if rm2_dir.exists():
        for subdir in sorted(rm2_dir.iterdir()):
            if not subdir.is_dir():
                continue
            manifest_path = subdir / "run_manifest.json"
            report_path = subdir / "reviewer_calibration_report.json"
            decisions_path = subdir / "decisions.jsonl"
            if not (manifest_path.exists() or report_path.exists() or decisions_path.exists()):
                continue
            manifest = _load_json_safe(manifest_path) if manifest_path.exists() else None
            report = _load_json_safe(report_path) if report_path.exists() else None
            decisions = _load_jsonl_safe(decisions_path) if decisions_path.exists() else None
            claim_audit = audit_calibration_report_prev1_claims(
                report,
                manifest,
                ratified_in_measurement_md=ratified,
                decisions=decisions,
            )
            rm2_audits.append(
                {
                    "run_id": subdir.name,
                    "has_manifest": manifest is not None,
                    "has_calibration_report": report is not None,
                    "n_decisions": len(decisions) if decisions is not None else 0,
                    "claim_audit": claim_audit,
                }
            )

    return {
        "measurement_md_audit": meas_audit,
        "rm3_dryrun_top64_audit": dryrun_audit,
        "rm3_live_frontdoor_slice_audit": live_audit,
        "rm2_ablation_audits": {
            "present": rm2_dir.exists(),
            "path": str(rm2_dir),
            "n_runs_audited": len(rm2_audits),
            "runs": rm2_audits,
        },
    }


# ---------------------------------------------------------------------------
# Self-Test Suite (Positive + Negative Controls) & CLI
# ---------------------------------------------------------------------------


def _synth_decisions(n_pos_tp: int, n_pos_fn: int, n_neg_tn: int, n_neg_fp: int, lat_ms: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_pos_tp):
        rows.append({"row_id": f"p_tp_{i}", "gold_label": "accept", "decision": "approve", "latency_ms": lat_ms})
    for i in range(n_pos_fn):
        rows.append({"row_id": f"p_fn_{i}", "gold_label": "accept", "decision": "reject", "latency_ms": lat_ms})
    for i in range(n_neg_tn):
        rows.append({"row_id": f"n_tn_{i}", "gold_label": "reject", "decision": "reject", "latency_ms": lat_ms})
    for i in range(n_neg_fp):
        rows.append({"row_id": f"n_fp_{i}", "gold_label": "reject", "decision": "approve", "latency_ms": lat_ms})
    return rows


def run_self_test() -> dict[str, Any]:
    """Run deterministic self-tests covering RM-3, LB-6, RC-6a, and on-disk audit."""
    checks: dict[str, bool] = {}

    # 1. RM-3 small-n scoring + SUM-not-MAX wall-clock
    dec_fast = _synth_decisions(6, 1, 5, 0, lat_ms=1200.0)
    scored_fast = score_screening_pairing_decisions(
        {
            "pairing_id": "arch__rev_fast__toolrunner",
            "reviewer": "rev_fast",
            "architect": "arch",
            "grader": "toolrunner",
            "cross_family": True,
            "transport": PLACEMENT_QUEUE_TRANSPORT,
            "execution_transport": {
                "transport": PLACEMENT_QUEUE_TRANSPORT,
                "uses_chat_endpoint": False,
                "request_priority": PLACEMENT_REQUEST_PRIORITY,
                "workload_class": PLACEMENT_WORKLOAD_CLASS,
            },
        },
        dec_fast,
        parallel_reviewers=1,
    )
    checks["rm3_small_n_ci_valid"] = (
        scored_fast["n_conclusive"] == 12
        and scored_fast["reviewer_fa_rate"] == 0.0
        and scored_fast["fa_wilson95"] is not None
        and scored_fast["observation_only"] is True
    )

    scored_parallel_sum = score_screening_pairing_decisions(
        {"pairing_id": "arch__rev_par__toolrunner", "transport": PLACEMENT_QUEUE_TRANSPORT},
        dec_fast,
        parallel_reviewers=3,
        offload_mode="on_host",
    )
    checks["rm3_parallel_sum_not_max"] = (
        scored_parallel_sum["effective_cost_ms"] == 3600.0
        and scored_parallel_sum["wall_clock_model"] == "sum_on_host"
    )

    # 2. RM-3 3D Pareto promotion + transport negative controls
    cand_frontier_a = dict(scored_fast)
    cand_frontier_b = score_screening_pairing_decisions(
        {
            "pairing_id": "arch__rev_accurate__toolrunner",
            "reviewer": "rev_accurate",
            "transport": PLACEMENT_QUEUE_TRANSPORT,
            "execution_transport": {
                "transport": PLACEMENT_QUEUE_TRANSPORT,
                "uses_chat_endpoint": False,
                "request_priority": PLACEMENT_REQUEST_PRIORITY,
                "workload_class": PLACEMENT_WORKLOAD_CLASS,
            },
        },
        _synth_decisions(7, 0, 5, 0, lat_ms=3000.0),
    )
    cand_dominated = score_screening_pairing_decisions(
        {
            "pairing_id": "arch__rev_dom__toolrunner",
            "reviewer": "rev_dom",
            "transport": PLACEMENT_QUEUE_TRANSPORT,
            "execution_transport": {
                "transport": PLACEMENT_QUEUE_TRANSPORT,
                "uses_chat_endpoint": False,
                "request_priority": PLACEMENT_REQUEST_PRIORITY,
                "workload_class": PLACEMENT_WORKLOAD_CLASS,
            },
        },
        _synth_decisions(5, 2, 4, 1, lat_ms=3500.0),
    )
    cand_forced_chat = score_screening_pairing_decisions(
        {
            "pairing_id": "arch__rev_chat__toolrunner",
            "reviewer": "rev_chat",
            "transport": FORCED_DIRECT_CHAT_TRANSPORT,
            "execution_transport": {
                "transport": FORCED_DIRECT_CHAT_TRANSPORT,
                "uses_chat_endpoint": True,
                "force_mode": "direct",
                "request_priority": PLACEMENT_REQUEST_PRIORITY,
                "workload_class": PLACEMENT_WORKLOAD_CLASS,
            },
        },
        _synth_decisions(7, 0, 5, 0, lat_ms=900.0),
    )
    pareto_res = evaluate_rm3_pareto_promotion(
        [cand_frontier_a, cand_frontier_b, cand_dominated, cand_forced_chat],
        ratified_in_measurement_md=False,
    )
    checks["rm3_pareto_promotion_exact"] = (
        set(pareto_res["promoted_pairings"])
        == {"arch__rev_fast__toolrunner", "arch__rev_accurate__toolrunner"}
        and pareto_res["dominated_pairings"] == ["arch__rev_dom__toolrunner"]
        and pareto_res["ineligible_pairings"] == ["arch__rev_chat__toolrunner"]
    )

    # 3. LB-6 budget gate checks
    lb6_pending_op5b = evaluate_lb6_budget_gate(
        p_success_plane=0.64,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        review_token_multiplier=1.4,
        operator_threshold_ratified=False,
    )
    lb6_ratified = evaluate_lb6_budget_gate(
        p_success_plane=0.64,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        review_token_multiplier=1.4,
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-OPERATOR-RATIFIED-20261201",
    )
    lb6_rc5_breach = evaluate_lb6_budget_gate(
        p_success_plane=0.66,
        p_success_baseline=0.60,
        task_rate_plane=9.5,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        fa_eprocess_confirmed_breach=True,
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-OPERATOR-RATIFIED-20261201",
        is_live_config=True,
    )
    lb6_speed_win = evaluate_lb6_budget_gate(
        p_success_plane=0.63,
        p_success_baseline=0.60,
        task_rate_plane=11.0,
        task_rate_baseline=10.0,
        n_paired=100,
        tier="T-conservative",
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-OPERATOR-RATIFIED-20261201",
    )
    checks["lb6_op5b_fail_closed"] = lb6_pending_op5b["verdict"] == "OBSERVATION_ONLY_PENDING_OP5B"
    checks["lb6_ratified_enforce"] = lb6_ratified["verdict"] == "ENFORCE_APPROVED" and lb6_ratified["g_pp_per_10pct_cut"] == 4.0
    checks["lb6_rc5_auto_demote"] = (
        lb6_rc5_breach["verdict"] == "AUTO_DEMOTE_TO_SHADOW"
        and lb6_rc5_breach["auto_demote_to_shadow"] is True
    )
    checks["lb6_speed_win_branch"] = (
        lb6_speed_win["speed_win"] is True
        and lb6_speed_win["g_pp_per_10pct_cut"] is None
        and lb6_speed_win["verdict"] == "ENFORCE_APPROVED"
    )

    # 4. RC-6a kappa paradox + abstention estimands
    skewed_rows = (
        [{"gold_label": "accept", "decision": "approve"}] * 42
        + [{"gold_label": "accept", "decision": "reject"}] * 2
        + [{"gold_label": "reject", "decision": "approve"}] * 2
        + [{"gold_label": "reject", "decision": "reject"}] * 2
        + [{"gold_label": "accept", "decision": "abstain"}] * 2
    )
    est_exclude = compute_agreement_with_abstention_estimand(skewed_rows, estimand="exclude")
    est_recode = compute_agreement_with_abstention_estimand(skewed_rows, estimand="recode_as_negative")
    est_3class = compute_agreement_with_abstention_estimand(skewed_rows, estimand="retain_as_third_class")
    checks["rc6a_kappa_paradox_and_ac1"] = (
        est_exclude["abstention_count"] == 2
        and est_exclude["abstention_rate"] == 0.04
        and est_exclude["kappa_paradox_risk"] is True
        and est_exclude["gwet_ac1"] is not None
        and est_exclude["cohen_kappa"] is not None
        and est_exclude["gwet_ac1"] > est_exclude["cohen_kappa"]
        and est_recode["n_evaluated"] == 50
        and est_3class["n_evaluated"] == 50
    )

    on_disk_audit = audit_on_disk_rcp_artifacts()
    checks["all_synthetic_checks_passed"] = all(checks.values())

    report: dict[str, Any] = {
        "receipt_schema": "epyc.c26_campaign_receipt.v1",
        "receipt_id": "RCP-CONTROL-PLANE-VERIFIER",
        "verifier_version": VERIFIER_VERSION,
        "handoff_source": "handoffs/active/reviewer-control-plane.md",
        "box_ids": ["RM-3", "LB-6", "RC-6a"],
        "task_class": "non-inference",
        "live_llama_server_launched": False,
        "gpu_or_cpu_inference_executed": False,
        "gpu_touches": 0,
        "network_downloads_executed": False,
        "pushed": False,
        "checks": checks,
        "self_test_passed": all(checks.values()),
        "synthetic_controls": {
            "rm3_pareto_promotion": pareto_res,
            "lb6_evaluations": {
                "pending_op5b": lb6_pending_op5b,
                "ratified_conservative": lb6_ratified,
                "rc5_breach_auto_demote": lb6_rc5_breach,
                "speed_win": lb6_speed_win,
            },
            "rc6a_agreement_estimands": {
                "exclude": est_exclude,
                "recode_as_negative": est_recode,
                "retain_as_third_class": est_3class,
            },
        },
        "on_disk_audit": on_disk_audit,
    }
    sanitized = sanitize_json_numbers(report)
    sanitized["hygiene"] = check_receipt_hygiene(sanitized)
    return sanitized


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Offline verifier and audit replay for Reviewer Control Plane (RM-3, LB-6, RC-6a)."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic controls + read-only on-disk audit and emit hygiene-clean JSON.",
    )
    p.add_argument(
        "--audit-on-disk",
        action="store_true",
        help="Run read-only audit of on-disk RM-3 / RM-2 / MEASUREMENT.md artifacts only.",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON output.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.audit_on_disk and not args.self_test:
        payload: dict[str, Any] = {
            "verifier_version": VERIFIER_VERSION,
            "pushed": False,
            "on_disk_audit": audit_on_disk_rcp_artifacts(),
        }
        payload = sanitize_json_numbers(payload)
        payload["hygiene"] = check_receipt_hygiene(payload)
        ok = bool(payload["hygiene"]["hygiene_passed"])
    else:
        payload = run_self_test()
        ok = bool(payload.get("self_test_passed")) and bool(
            (payload.get("hygiene") or {}).get("hygiene_passed")
        )

    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
