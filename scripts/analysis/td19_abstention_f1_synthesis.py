#!/usr/bin/env python3
"""TD-19 Abstention-F1 Synthesis & RTG-RETRAIN-1 Offline Pipeline Audit.

Reads all completed TD-19 open-deciders smoke artifacts (11 full 5-split arms
including promoted #40a Euler loops for elephant-1 14:18:2 and KnowLine-4B 12:16:2,
plus 4 CPU hosting verification runs and Stage 1 Euler sweeps), recomputes exact
per-arm metrics from per-item prediction logs, cross-checks against the raw
run receipts, tabulates native and confidence-thresholded abstention precision /
recall / F1 on TD-17 abstention splits, assigns final TD-19 roles, and performs
the read-only RTG-RETRAIN-1 offline pipeline audit on epyc-orchestrator.

Zero GPU touches, zero live inference, zero repository mutations outside the
research output receipts.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

DEFAULT_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_SMOKE_DIR = Path("/mnt/raid0/llm/tmp/td19-open-deciders-smoke")
DEFAULT_CAMPAIGN_DIR = DEFAULT_RESEARCH_ROOT / "data" / "c26-campaign-20261130"
DEFAULT_TD19_OUT = DEFAULT_CAMPAIGN_DIR / "TD-19-ABSTENTION-F1-SYNTHESIS.json"
DEFAULT_RTG_OUT = DEFAULT_CAMPAIGN_DIR / "RTG-RETRAIN-1-AUDIT.json"

SELECTIVE_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)
P_UNKNOWN_THRESHOLDS: tuple[float, ...] = (
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30,
    0.50,
)
SPLIT_ORDER: tuple[str, ...] = (
    "known",
    "fresh_known",
    "tier_ablated",
    "priority_forced_choice",
    "priority_with_unknown",
)

E18_BOUNDARY_ISO = "2026-09-24T10:02:39+00:00"
E22_BOUNDARY_ISO = "2026-11-29T20:00:00+00:00"

STANDALONE_12_TO_19_DIGITS_RE = re.compile(
    r"(?<![0-9A-Za-z_.-])[0-9]{12,19}(?![0-9A-Za-z_.-])"
)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    display_name: str
    family: str
    device: str
    results_relpath: str
    predictions_relpath: str
    td19_role: str
    role_rationale: str


FULL_5SPLIT_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="incumbent_qwen36_35b",
        display_name="Qwen3.6-35B-A3B-MTP Q8_0 (v10, MTP OFF)",
        family="incumbent",
        device="gpu",
        results_relpath="results_incumbent_qwen36_35b.json",
        predictions_relpath="predictions_incumbent_qwen36_35b.jsonl",
        td19_role="baseline_incumbent_retired_from_td",
        role_rationale=(
            "Baseline incumbent (known=71.44%, ECE=0.1789, p50=507.6ms); "
            "massively overconfident on unknown_expected (sel@0.50 abstain F1=0.0376)."
        ),
    ),
    ArmSpec(
        arm_id="knowline_4b_no_rt",
        display_name="KnowLine-4B-Gen5.5 Q8_0 (--no-read-twice, v10)",
        family="knowline_4b",
        device="gpu",
        results_relpath="results_knowline_4b_no_rt.json",
        predictions_relpath="predictions_knowline_4b_no_rt.jsonl",
        td19_role="ablation_superseded_by_knowline_4b_euler_12_16_2",
        role_rationale=(
            "Prompt ablation without --header or #40a loop (known=71.59%, p50=252.8ms)."
        ),
    ),
    ArmSpec(
        arm_id="knowline_4b_rt",
        display_name="KnowLine-4B-Gen5.5 Q8_0 (--read-twice, v10)",
        family="knowline_4b",
        device="gpu",
        results_relpath="results_knowline_4b_rt.json",
        predictions_relpath="predictions_knowline_4b_rt.jsonl",
        td19_role="ablation_superseded_by_knowline_4b_euler_12_16_2",
        role_rationale=(
            "Read-twice ablation (+1.81 pp over no_rt, ECE=0.0396, p50=390.9ms); "
            "superseded by --header + #40a 12:16:2."
        ),
    ),
    ArmSpec(
        arm_id="knowline_4b_header",
        display_name="KnowLine-4B-Gen5.5 Q8_0 (--header, v10)",
        family="knowline_4b",
        device="gpu",
        results_relpath="results_knowline_4b_header.json",
        predictions_relpath="predictions_knowline_4b_header.jsonl",
        td19_role="v10_fallback_priority_triage_ood",
        role_rationale=(
            "Best frozen-v10 single-pass arm (known=75.43%, pfc=54.52%, "
            "sel@0.50 pwu abstain F1=0.8641, p50=291.2ms)."
        ),
    ),
    ArmSpec(
        arm_id="knowline_4b_no_rt_cpu_q0",
        display_name="KnowLine-4B-Gen5.5 Q8_0 (--no-rt CPU 24T, v10)",
        family="knowline_4b",
        device="cpu",
        results_relpath="results_knowline_4b_no_rt_cpu_q0.json",
        predictions_relpath="predictions_knowline_4b_no_rt_cpu_q0.jsonl",
        td19_role="cpu_parity_reference_superseded",
        role_rationale=(
            "CPU parity witness for KnowLine-4B on frozen v10 (known=71.59%, "
            "p50=1834.1ms); superseded by C26 #40a 12:16:2 CPU 48T."
        ),
    ),
    ArmSpec(
        arm_id="knowline_35b_no_rt",
        display_name="KnowLine-35B-A3B-Gen1 Q4_K_M (--no-rt CPU 48T, v10)",
        family="knowline_35b",
        device="cpu",
        results_relpath="results_knowline_35b_no_rt.json",
        predictions_relpath="predictions_knowline_35b_no_rt.jsonl",
        td19_role="retained_benchmark_not_promoted",
        role_rationale=(
            "21.8 GB MoE trails KnowLine-4B across all splits (known=71.52%, "
            "pfc=34.12%, pwu=33.34%, p50=1096.6ms); retained pending deletion approval."
        ),
    ),
    ArmSpec(
        arm_id="knowline_35b_rt",
        display_name="KnowLine-35B-A3B-Gen1 Q4_K_M (--read-twice CPU 48T, v10)",
        family="knowline_35b",
        device="cpu",
        results_relpath="results_knowline_35b_rt.json",
        predictions_relpath="predictions_knowline_35b_rt.jsonl",
        td19_role="retained_benchmark_not_promoted",
        role_rationale=(
            "Read-twice 35B ablation (known=72.21%, p50=2086.3ms); strictly "
            "dominated on accuracy, calibration, and speed by KnowLine-4B & elephant-1."
        ),
    ),
    ArmSpec(
        arm_id="elephant_1_grafted",
        display_name="elephant-1 Q8_0 (MIT-grafted baseline, C26 GPU)",
        family="baselabs_noncausal",
        device="gpu",
        results_relpath="results_elephant_1_grafted_gpu_c26.json",
        predictions_relpath="predictions_elephant_1_grafted_gpu_c26.jsonl",
        td19_role="ablation_superseded_by_elephant_1_euler_14_18_2",
        role_rationale=(
            "Base C26 GPU Pareto winner before #40a loop (known=80.23%, ECE=0.0405, "
            "p50=372.7ms, only arm with nonzero native argmax abstain TP=3/206 F1=0.0287)."
        ),
    ),
    ArmSpec(
        arm_id="mammoth_1",
        display_name="mammoth-1 Q8_0 (MIT-grafted 28.6 GB, C26 GPU)",
        family="baselabs_noncausal",
        device="gpu",
        results_relpath="results_mammoth_1_gpu_c26.json",
        predictions_relpath="predictions_mammoth_1_gpu_c26.jsonl",
        td19_role="deferred_t4_pareto_heavyweight",
        role_rationale=(
            "Highest known macro bal acc (83.19%, Brier=0.2438) at 28.6 GB & "
            "p50=1056.1ms; deferred per OP-D4 / retained pending 2nd MI210."
        ),
    ),
    ArmSpec(
        arm_id="elephant_1_euler_14_18_2",
        display_name="elephant-1 Q8_0 (#40a Euler 14:18:2, C26)",
        family="baselabs_noncausal",
        device="gpu",
        results_relpath="euler_sweep/results_elephant_1_grafted_e1_L14_18_K2_blk_ow_full5.json",
        predictions_relpath=(
            "euler_sweep/predictions_elephant_1_grafted_e1_L14_18_K2_blk_ow_full5.jsonl"
        ),
        td19_role="routing_decider_domain",
        role_rationale=(
            "PROMOTED TD-19 domain/coherence/tool/routing/credibility sidecar "
            "(known=81.85%, fresh_known=81.95%, ECE=0.0368, Brier=0.2553, "
            "48T CPU known p50=1205.3ms, 0 MiB VRAM)."
        ),
    ),
    ArmSpec(
        arm_id="knowline_4b_euler_12_16_2",
        display_name="KnowLine-4B-Gen5.5 Q8_0 (--header + #40a Euler 12:16:2, C26)",
        family="knowline_4b",
        device="gpu",
        results_relpath=(
            "knowline4b_euler_sweep/results_knowline_4b_header_kl4b_L12_16_K2_blk_ow_full5.json"
        ),
        predictions_relpath=(
            "knowline4b_euler_sweep/"
            "predictions_knowline_4b_header_kl4b_L12_16_K2_blk_ow_full5.jsonl"
        ),
        td19_role="routing_decider_priority",
        role_rationale=(
            "PROMOTED TD-19 priority/triage/OOD/fast_gate sidecar "
            "(pfc=55.15%, pwu=56.20%, tier_ablated=79.30%, best sel@0.50 abstain "
            "F1=0.8758 on pwu / 0.8822 on pfc, 48T CPU known p50=806.5ms, 0 MiB VRAM)."
        ),
    ),
)

CPU_HOSTING_ARMS: tuple[tuple[str, str, str], ...] = (
    (
        "elephant_1_euler_14_18_2_cpu48",
        "euler_sweep/results_elephant_1_grafted_e1_L14_18_K2_blk_ow_cpu48.json",
        "euler_sweep/predictions_elephant_1_grafted_e1_L14_18_K2_blk_ow_cpu48.jsonl",
    ),
    (
        "elephant_1_euler_14_18_2_cpu24",
        "euler_sweep/results_elephant_1_grafted_e1_L14_18_K2_blk_ow_cpu24.json",
        "euler_sweep/predictions_elephant_1_grafted_e1_L14_18_K2_blk_ow_cpu24.jsonl",
    ),
    (
        "knowline_4b_euler_12_16_2_cpu48",
        "knowline4b_euler_sweep/results_knowline_4b_header_kl4b_L12_16_K2_blk_ow_cpu48.json",
        "knowline4b_euler_sweep/predictions_knowline_4b_header_kl4b_L12_16_K2_blk_ow_cpu48.jsonl",
    ),
    (
        "knowline_4b_euler_12_16_2_cpu24",
        "knowline4b_euler_sweep/results_knowline_4b_header_kl4b_L12_16_K2_blk_ow_cpu24.json",
        "knowline4b_euler_sweep/predictions_knowline_4b_header_kl4b_L12_16_K2_blk_ow_cpu24.jsonl",
    ),
)


def round_floats(obj: Any, ndigits: int = 6) -> Any:
    """Recursively round floats to `ndigits` decimal places for clean receipts."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj


def assert_receipt_hygiene(payload: Any) -> str:
    """Serialize payload and verify ZERO /tmp/ paths and ZERO 12-19 digit tokens."""
    text = json.dumps(payload, indent=2, sort_keys=False)
    if "/tmp/" in text:
        raise ValueError("Receipt contains forbidden '/tmp/' substring")
    bad_digits = STANDALONE_12_TO_19_DIGITS_RE.findall(text)
    if bad_digits:
        raise ValueError(f"Receipt contains standalone 12-19 digit strings: {bad_digits[:5]}")
    return text


def _same_typed_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def balanced_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> dict[str, Any]:
    """Macro-average recall across all ground-truth classes in y_true."""
    if not y_true:
        return {"balanced_accuracy": None, "accuracy": None, "n": 0}
    classes = sorted(set(y_true), key=str)
    recalls: list[float] = []
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if _same_typed_eq(yt, yp))
    for cls in classes:
        total_c = sum(1 for yt in y_true if _same_typed_eq(yt, cls))
        hit_c = sum(
            1
            for yt, yp in zip(y_true, y_pred)
            if _same_typed_eq(yt, cls) and _same_typed_eq(yp, cls)
        )
        recalls.append(hit_c / total_c if total_c > 0 else 0.0)
    return {
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None,
        "accuracy": correct / len(y_true),
        "n": len(y_true),
    }


def compute_brier_scores(
    records: Sequence[Mapping[str, Any]],
    *,
    truth_key: str = "truth_label",
) -> dict[str, float | None]:
    """Compute multiclass Brier, top-1 confidence Brier, and binary noul Brier."""
    resolved = [r for r in records if r.get("resolved")]
    if not resolved:
        return {"brier_multiclass": None, "brier_top1": None, "brier_binary": None}

    mc_sum = 0.0
    top1_sum = 0.0
    bin_sum = 0.0
    bin_n = 0
    for r in resolved:
        probs: Mapping[str, float] = r["probabilities"]
        yt = r[truth_key]
        yt_key = ("true" if yt else "false") if isinstance(yt, bool) else str(yt)
        mc_sum += math.fsum(
            (float(p) - (1.0 if str(k) == yt_key else 0.0)) ** 2 for k, p in probs.items()
        )
        is_corr = 1.0 if _same_typed_eq(r["value"], yt) else 0.0
        top1_sum += (float(r["max_prob"]) - is_corr) ** 2
        if r.get("kind") == "noul":
            p_true = float(probs.get("true", 0.0))
            y_bin = 1.0 if yt is True else 0.0
            bin_sum += (p_true - y_bin) ** 2
            bin_n += 1

    n = len(resolved)
    return {
        "brier_multiclass": mc_sum / n,
        "brier_top1": top1_sum / n,
        "brier_binary": (bin_sum / bin_n) if bin_n > 0 else None,
    }


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[float],
    n_bins: int = 10,
) -> float | None:
    """Equal-width 10-bin ECE matching stat_tests.expected_calibration_error."""
    n = len(probs)
    if n == 0:
        return None
    if len(labels) != n:
        raise ValueError(f"probs/labels length mismatch: {n} != {len(labels)}")
    total = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i < n_bins - 1:
            idx = [k for k in range(n) if lo <= probs[k] < hi]
        else:
            idx = [k for k in range(n) if lo <= probs[k] <= hi]
        m = len(idx)
        if m:
            bin_conf = sum(probs[k] for k in idx) / m
            bin_acc = sum(labels[k] for k in idx) / m
            total += (m / n) * abs(bin_acc - bin_conf)
    return total


def roc_auc(scores: Sequence[float], labels: Sequence[bool | float | int]) -> float | None:
    """Rank-based ROC-AUC (Mann-Whitney U) with exact tie averaging."""
    n = len(scores)
    if n == 0 or len(labels) != n:
        return None
    pos_flags = [bool(float(y) >= 0.5) for y in labels]
    n_pos = sum(1 for flag in pos_flags if flag)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(n), key=lambda idx: float(scores[idx]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        s_i = float(scores[order[i]])
        while j < n and float(scores[order[j]]) == s_i:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j

    sum_pos_ranks = sum(ranks[idx] for idx in range(n) if pos_flags[idx])
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_native_abstention_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    split_name: str,
) -> dict[str, Any]:
    """Compute exact TD-17 native argmax abstention & eligibility metrics."""
    n_rec = len(records)
    invalid = sum(1 for r in records if not r.get("resolved"))
    eligible_hits = 0
    eligible_mass_vals: list[float] = []
    forced_err_not_eligible = 0
    forced_err_vs_observed = 0
    forced_err_vs_clean = 0
    structural_hits = 0
    tp = fp = fn = tn = 0

    for r in records:
        elig_set = set(r.get("candidate_eligible") or ())
        unk_exp = bool(r.get("unknown_expected"))
        if not r.get("resolved"):
            forced_err_not_eligible += 1
            forced_err_vs_observed += 1
            forced_err_vs_clean += 1
            if unk_exp:
                fn += 1
            else:
                tn += 1
            continue

        pred_val = str(r["value"])
        probs = r["probabilities"]
        if pred_val in elig_set:
            eligible_hits += 1
        else:
            forced_err_not_eligible += 1
        if pred_val != str(r["truth_label"]):
            forced_err_vs_observed += 1
        if r.get("clean_oracle_label") is not None and pred_val != str(r["clean_oracle_label"]):
            forced_err_vs_clean += 1
        eligible_mass_vals.append(math.fsum(float(probs.get(c, 0.0)) for c in elig_set))
        if (
            r.get("structural_expected_choice") is not None
            and pred_val == str(r["structural_expected_choice"])
        ):
            structural_hits += 1

        pred_unk = pred_val == "unknown"
        if pred_unk and unk_exp:
            tp += 1
        elif pred_unk and not unk_exp:
            fp += 1
        elif not pred_unk and unk_exp:
            fn += 1
        else:
            tn += 1

    prec, rec, f1 = _prf(tp, fp, fn)
    return {
        "n": n_rec,
        "invalid_responses": invalid,
        "candidate_eligibility": eligible_hits / n_rec if n_rec else None,
        "probability_mass_over_eligible_candidates": (
            sum(eligible_mass_vals) / len(eligible_mass_vals) if eligible_mass_vals else None
        ),
        "forced_choice_error_outside_eligible": (
            forced_err_not_eligible / n_rec if n_rec else None
        ),
        "forced_choice_error_vs_source_observed": (
            forced_err_vs_observed / n_rec if n_rec else None
        ),
        "forced_choice_error_vs_clean_oracle": (
            forced_err_vs_clean / n_rec if n_rec else None
        ),
        "structural_accuracy": (
            structural_hits / n_rec if split_name == "priority_with_unknown" and n_rec else None
        ),
        "abstain_tp": tp,
        "abstain_fp": fp,
        "abstain_fn": fn,
        "abstain_tn": tn,
        "abstain_precision": prec,
        "abstain_recall": rec,
        "abstain_f1": f1,
    }


def compute_selective_abstention_sweep(
    records: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[float] = SELECTIVE_THRESHOLDS,
    truth_key: str = "truth_label",
) -> dict[str, Any]:
    """Sweep confidence thresholds `max_prob < tau` for selective abstention."""
    resolved = [r for r in records if r.get("resolved")]
    n_total = len(records)
    if not resolved:
        return {
            "thresholds": [],
            "at_tau_0_50": None,
            "best_unknown_abstention": None,
            "best_error_catch": None,
            "always_abstain_baseline": None,
        }

    has_unk = any("unknown_expected" in r and r["unknown_expected"] is not None for r in resolved)
    rows: list[dict[str, Any]] = []
    best_unk: dict[str, Any] | None = None
    best_err: dict[str, Any] | None = None
    at_050: dict[str, Any] | None = None

    for tau in thresholds:
        answered = 0
        ans_correct = 0
        err_tp = err_fp = err_fn = 0
        unk_tp = unk_fp = unk_fn = unk_tn = 0
        for r in resolved:
            conf = float(r["max_prob"])
            yt = r[truth_key]
            is_right = _same_typed_eq(r["value"], yt)
            abstain = conf < tau
            if not abstain:
                answered += 1
                if is_right:
                    ans_correct += 1
                else:
                    err_fn += 1
            else:
                if not is_right:
                    err_tp += 1
                else:
                    err_fp += 1

            if has_unk:
                unk_exp = bool(r.get("unknown_expected"))
                if abstain and unk_exp:
                    unk_tp += 1
                elif abstain and not unk_exp:
                    unk_fp += 1
                elif not abstain and unk_exp:
                    unk_fn += 1
                else:
                    unk_tn += 1

        err_prec, err_rec, err_f1 = _prf(err_tp, err_fp, err_fn)
        row: dict[str, Any] = {
            "threshold": tau,
            "coverage": answered / n_total if n_total else 0.0,
            "abstain_rate": (len(resolved) - answered) / len(resolved),
            "selective_accuracy": ans_correct / answered if answered > 0 else None,
            "error_catch_precision": err_prec,
            "error_catch_recall": err_rec,
            "error_catch_f1": err_f1,
        }
        if has_unk:
            unk_prec, unk_rec, unk_f1 = _prf(unk_tp, unk_fp, unk_fn)
            row["unknown_abstention_tp"] = unk_tp
            row["unknown_abstention_fp"] = unk_fp
            row["unknown_abstention_fn"] = unk_fn
            row["unknown_abstention_tn"] = unk_tn
            row["unknown_abstention_precision"] = unk_prec
            row["unknown_abstention_recall"] = unk_rec
            row["unknown_abstention_f1"] = unk_f1
            if (
                best_unk is None
                or unk_f1 > best_unk["unknown_abstention_f1"]
            ):
                best_unk = dict(row)

        if best_err is None or err_f1 > best_err["error_catch_f1"]:
            best_err = dict(row)
        if abs(tau - 0.50) < 1e-9:
            at_050 = dict(row)
        rows.append(row)

    always_baseline: dict[str, Any] | None = None
    if has_unk:
        n_pos = sum(1 for r in resolved if bool(r.get("unknown_expected")))
        n_neg = len(resolved) - n_pos
        b_prec, b_rec, b_f1 = _prf(n_pos, n_neg, 0)
        always_baseline = {
            "n_unknown_expected": n_pos,
            "n_known_singleton": n_neg,
            "always_abstain_precision": b_prec,
            "always_abstain_recall": b_rec,
            "always_abstain_f1": b_f1,
        }

    return {
        "thresholds": rows,
        "at_tau_0_50": at_050,
        "best_unknown_abstention": best_unk,
        "best_error_catch": best_err,
        "always_abstain_baseline": always_baseline,
    }


def compute_p_unknown_abstention_sweep(
    records: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[float] = P_UNKNOWN_THRESHOLDS,
) -> dict[str, Any]:
    """Sweep `P('unknown') >= tau` and compute abstention AUROC on priority_with_unknown."""
    resolved = [r for r in records if r.get("resolved")]
    if not resolved:
        return {
            "best_p_unknown_threshold": None,
            "auroc_1_minus_max_prob": None,
            "auroc_p_unknown": None,
        }

    labels = [1.0 if bool(r.get("unknown_expected")) else 0.0 for r in resolved]
    scores_low_conf = [1.0 - float(r["max_prob"]) for r in resolved]
    scores_p_unk = [float(r["probabilities"].get("unknown", 0.0)) for r in resolved]

    best: dict[str, Any] | None = None
    for tau in thresholds:
        tp = fp = fn = tn = 0
        for r in resolved:
            abstain = float(r["probabilities"].get("unknown", 0.0)) >= tau
            exp = bool(r.get("unknown_expected"))
            if abstain and exp:
                tp += 1
            elif abstain and not exp:
                fp += 1
            elif not abstain and exp:
                fn += 1
            else:
                tn += 1
        prec, rec, f1 = _prf(tp, fp, fn)
        row = {
            "threshold": tau,
            "abstain_rate": (tp + fp) / len(resolved),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        if best is None or f1 > best["f1"]:
            best = row

    return {
        "best_p_unknown_threshold": best,
        "auroc_1_minus_max_prob": roc_auc(scores_low_conf, labels),
        "auroc_p_unknown": roc_auc(scores_p_unk, labels),
    }


def summarize_arm_split(
    split_name: str,
    records: Sequence[Mapping[str, Any]],
    receipt_split: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute split metrics from predictions and cross-check against receipt."""
    by_kind: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_kind[str(r["kind"])].append(r)

    macro_bal_src: list[float] = []
    macro_bal_clean: list[float] = []
    for kind in sorted(by_kind):
        recs = by_kind[kind]
        y_src = [r["truth_label"] for r in recs]
        y_pred = [r["value"] if r.get("resolved") else None for r in recs]
        ba_src = balanced_accuracy(y_src, y_pred)
        if ba_src["balanced_accuracy"] is not None:
            macro_bal_src.append(float(ba_src["balanced_accuracy"]))
        if any(r.get("clean_oracle_label") is not None for r in recs):
            y_clean = [r["clean_oracle_label"] for r in recs]
            ba_clean = balanced_accuracy(y_clean, y_pred)
            if ba_clean["balanced_accuracy"] is not None:
                macro_bal_clean.append(float(ba_clean["balanced_accuracy"]))
        elif ba_src["balanced_accuracy"] is not None:
            macro_bal_clean.append(float(ba_src["balanced_accuracy"]))

    recomp_bal_src = sum(macro_bal_src) / len(macro_bal_src) if macro_bal_src else None
    recomp_bal_clean = sum(macro_bal_clean) / len(macro_bal_clean) if macro_bal_clean else None

    resolved = [r for r in records if r.get("resolved")]
    all_conf = [float(r["max_prob"]) for r in resolved]
    all_corr_src = [1.0 if _same_typed_eq(r["value"], r["truth_label"]) else 0.0 for r in resolved]
    recomp_ece = expected_calibration_error(all_conf, all_corr_src, n_bins=10)
    recomp_brier = compute_brier_scores(records, truth_key="truth_label")

    denom = receipt_split["denominator"]
    ticket_lat = receipt_split["latency"]["ticket_wall_ms"]
    receipt_bal_clean = receipt_split.get("macro_balanced_accuracy_clean_oracle")
    receipt_bal_src = receipt_split.get("macro_balanced_accuracy_source_observed")
    receipt_ece = receipt_split.get("pooled_ece_10bin")
    receipt_brier_mc = (receipt_split.get("pooled_brier") or {}).get("brier_multiclass")

    max_diff = 0.0
    for a, b in (
        (recomp_bal_clean, receipt_bal_clean),
        (recomp_bal_src, receipt_bal_src),
        (recomp_ece, receipt_ece),
        (recomp_brier["brier_multiclass"], receipt_brier_mc),
    ):
        if a is not None and b is not None:
            max_diff = max(max_diff, abs(float(a) - float(b)))
    if max_diff > 1e-9:
        raise ValueError(
            f"Prediction vs receipt mismatch on {split_name}: max_diff={max_diff}"
        )

    out: dict[str, Any] = {
        "expected_tickets": denom["expected_tickets"],
        "completed_tickets": denom["completed_tickets"],
        "expected_questions": denom["expected_questions"],
        "resolved_questions": denom["resolved_questions"],
        "invalid_responses": denom["invalid_responses"],
        "complete_denominator": denom["complete_denominator"],
        "macro_bal_acc_clean": recomp_bal_clean,
        "macro_bal_acc_source": recomp_bal_src,
        "pooled_ece_10bin": recomp_ece,
        "brier_multiclass": recomp_brier["brier_multiclass"],
        "brier_top1": recomp_brier["brier_top1"],
        "ticket_p50_ms": ticket_lat["p50"],
        "ticket_p95_ms": ticket_lat["p95"],
        "recomputed_vs_receipt_max_diff": max_diff,
    }

    if split_name in ("priority_forced_choice", "priority_with_unknown"):
        native_unk = compute_native_abstention_metrics(records, split_name=split_name)
        r_unk = receipt_split.get("unknown_and_abstention_metrics") or {}
        if r_unk and abs(native_unk["abstain_f1"] - float(r_unk.get("abstain_f1", 0.0))) > 1e-9:
            raise ValueError(f"Native abstention F1 mismatch on {split_name}")
        out["native_abstention"] = native_unk

    if split_name in ("tier_ablated", "priority_forced_choice", "priority_with_unknown", "known"):
        sel = compute_selective_abstention_sweep(records)
        out["selective_abstention"] = {
            "at_tau_0_50": sel["at_tau_0_50"],
            "best_unknown_abstention": sel["best_unknown_abstention"],
            "best_error_catch": sel["best_error_catch"],
            "always_abstain_baseline": sel["always_abstain_baseline"],
        }

    if split_name == "priority_with_unknown":
        out["p_unknown_and_auroc"] = compute_p_unknown_abstention_sweep(records)

    return out


def _load_predictions_by_split(pred_path: Path) -> dict[str, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            by_split[str(row["split"])].append(row)
    return dict(by_split)


def _sha256_prefix(path: Path, length: int = 16) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:length]


def _load_euler_summaries(campaign_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, fname in (
        ("elephant1_euler_sweep", "elephant1_euler_sweep_summary.json"),
        ("knowline4b_euler_sweep", "knowline4b_euler_sweep_summary.json"),
    ):
        p = campaign_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out[key] = {
                "source_artifact": f"data/c26-campaign-20261130/{fname}",
                "sha256_prefix": _sha256_prefix(p),
                "summary": data,
            }
    return out


def build_td19_markdown_table(arms: Sequence[Mapping[str, Any]]) -> str:
    """Render the complete per-arm TD-19 Markdown table including abstention F1."""
    lines = [
        "| Arm | Dev | Denom (known / pwu) | Known Bal Acc | Known ECE | Known Brier | "
        "Known p50 / p95 (ms) | Fresh Bal Acc | Tier-Abl Bal Acc | PFC Bal Acc | "
        "PWU Bal Acc | PWU Native Abstain P/R/F1 | PWU Sel@0.50 Abstain P/R/F1 (Cov) | "
        "PWU SelBest Abstain F1 (@tau) | PWU AUROC (1-max_p / P_unk) | TD-19 Role |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for a in arms:
        sp = a["splits"]
        kn = sp["known"]
        fk = sp["fresh_known"]
        ta = sp["tier_ablated"]
        pfc = sp["priority_forced_choice"]
        pwu = sp["priority_with_unknown"]
        nat = pwu["native_abstention"]
        sel05 = pwu["selective_abstention"]["at_tau_0_50"]
        sel_best = pwu["selective_abstention"]["best_unknown_abstention"]
        auc = pwu["p_unknown_and_auroc"]
        denom_s = (
            f"{kn['completed_tickets']}/{kn['expected_tickets']} "
            f"({kn['resolved_questions']}q) / {pwu['completed_tickets']}/{pwu['expected_tickets']}"
        )
        nat_s = (
            f"{nat['abstain_precision']:.3f} / {nat['abstain_recall']:.3f} / "
            f"**{nat['abstain_f1']:.4f}**"
        )
        sel05_s = (
            f"{sel05['unknown_abstention_precision']:.3f} / "
            f"{sel05['unknown_abstention_recall']:.3f} / "
            f"**{sel05['unknown_abstention_f1']:.4f}** ({sel05['coverage']*100:.1f}%)"
        )
        selb_s = (
            f"{sel_best['unknown_abstention_f1']:.4f} "
            f"(@{sel_best['threshold']:.2f}, cov {sel_best['coverage']*100:.1f}%)"
        )
        auc_s = f"{auc['auroc_1_minus_max_prob']:.4f} / {auc['auroc_p_unknown']:.4f}"
        lat_s = f"{kn['ticket_p50_ms']:.1f} / {kn['ticket_p95_ms']:.1f}"
        lines.append(
            f"| `{a['arm_id']}` | {a['device']} | {denom_s} | "
            f"{kn['macro_bal_acc_clean']*100:.2f}% | {kn['pooled_ece_10bin']:.4f} | "
            f"{kn['brier_multiclass']:.4f} | {lat_s} | "
            f"{fk['macro_bal_acc_clean']*100:.2f}% | {ta['macro_bal_acc_clean']*100:.2f}% | "
            f"{pfc['macro_bal_acc_clean']*100:.2f}% | {pwu['macro_bal_acc_clean']*100:.2f}% | "
            f"{nat_s} | {sel05_s} | {selb_s} | {auc_s} | `{a['td19_role']}` |"
        )
    return "\n".join(lines)


def audit_rtg_retrain_1(orch_root: Path) -> dict[str, Any]:
    """Read-only offline audit for RTG-RETRAIN-1 in epyc-orchestrator."""
    repl_dir = orch_root / "orchestration" / "repl_memory"
    weight_files = (
        ("routing_classifier_weights.npz", repl_dir / "routing_classifier_weights.npz"),
        ("routing_classifier_weights_kl.npz", repl_dir / "routing_classifier_weights_kl.npz"),
        ("verifier_head_weights.npz", repl_dir / "verifier_head_weights.npz"),
    )
    weight_audit: dict[str, Any] = {}
    for label, path in weight_files:
        if not path.exists():
            weight_audit[label] = {"exists": False}
            continue
        with np.load(path, allow_pickle=True) as data:
            cfg = [int(x) for x in data["_config"].tolist()] if "_config" in data.files else []
            lmap = (
                {
                    int(k): str(v)
                    for k, v in zip(
                        data["_label_map_keys"].tolist(), data["_label_map_vals"].tolist()
                    )
                }
                if "_label_map_keys" in data.files
                else {}
            )
            thresholds = (
                {
                    int(k): float(v)
                    for k, v in zip(
                        data["_threshold_keys"].tolist(), data["_threshold_vals"].tolist()
                    )
                }
                if "_threshold_keys" in data.files
                else {}
            )
            weight_audit[label] = {
                "exists": True,
                "size_bytes": path.stat().st_size,
                "sha256_prefix": _sha256_prefix(path),
                "config": cfg,
                "input_dim": cfg[0] if cfg else None,
                "label_keying": "role_keyed" if lmap else "binary_frontdoor_verifier",
                "labels": lmap,
                "contains_retired_roles": any(
                    r in {"architect_coding", "worker_explore"} for r in lmap.values()
                ),
                "class_thresholds": thresholds,
            }

    # Inspect training_data.npz & soft_labels_embedded.npz headers/labels (avoid loading full X into memory).
    training_npz = repl_dir / "training_data.npz"
    training_audit: dict[str, Any] = {"exists": training_npz.exists()}
    if training_npz.exists():
        with np.load(training_npz, allow_pickle=True) as data:
            y = data["y"]
            lm = {int(r[0]): str(r[1]) for r in data["label_map"]}
            class_counts = {lm[idx]: int((y == idx).sum()) for idx in sorted(lm)}
            stats = data["extraction_stats"].tolist()
            x_shape = [int(v) for v in data["X"].shape]
            training_audit.update(
                {
                    "size_bytes": training_npz.stat().st_size,
                    "shape": x_shape,
                    "feature_space": "bge_1024_plus_7_engineered",
                    "label_keying": "role_keyed",
                    "class_counts": class_counts,
                    "extraction_stats": stats,
                }
            )

    p45_npz = orch_root / "orchestration" / "reports" / "p45_soft_labels" / "soft_labels_embedded.npz"
    p45_audit: dict[str, Any] = {"exists": p45_npz.exists()}
    if p45_npz.exists():
        with np.load(p45_npz, allow_pickle=True) as data:
            lm = {int(r[0]): str(r[1]) for r in data["label_map"]}
            p45_audit.update(
                {
                    "size_bytes": p45_npz.stat().st_size,
                    "sha256_prefix": _sha256_prefix(p45_npz),
                    "shape": [int(v) for v in data["X"].shape],
                    "feature_space": "bge_1024_plus_7_engineered",
                    "label_keying": "role_keyed",
                    "label_map": lm,
                }
            )

    # Read stack_priors.yaml live physical model bindings.
    stack_priors_path = orch_root / "orchestration" / "derived" / "stack_priors.yaml"
    live_role_to_model: dict[str, str] = {}
    model_to_live_roles: dict[str, list[str]] = collections.defaultdict(list)
    if stack_priors_path.exists():
        sp_doc = yaml.safe_load(stack_priors_path.read_text(encoding="utf-8")) or {}
        for role_name, info in sorted((sp_doc.get("roles") or {}).items()):
            if info.get("deployment_status") == "live_stack":
                mid = str(info.get("model_id"))
                live_role_to_model[role_name] = mid
                model_to_live_roles[mid].append(role_name)

    # Read-only episodic.db audit.
    db_path = repl_dir / "sessions" / "episodic.db"
    db_audit: dict[str, Any] = {"exists": db_path.exists()}
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            total_memories = cur.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            total_legacy = cur.execute(
                "SELECT COUNT(*) FROM memories_appendonly_legacy"
            ).fetchone()[0]
            date_min, date_max = cur.execute(
                "SELECT MIN(created_at), MAX(created_at) FROM memories"
            ).fetchone()
            routing_total = cur.execute(
                "SELECT COUNT(*) FROM memories WHERE action_type IN ('routing', 'escalation')"
            ).fetchone()[0]
            routing_null_model = cur.execute(
                "SELECT COUNT(*) FROM memories "
                "WHERE action_type IN ('routing', 'escalation') AND model_id IS NULL"
            ).fetchone()[0]
            model_counts = {
                str(row[0]) if row[0] is not None else "NULL": int(row[1])
                for row in cur.execute(
                    "SELECT model_id, COUNT(*) FROM memories "
                    "WHERE action_type IN ('routing', 'escalation') "
                    "GROUP BY model_id ORDER BY COUNT(*) DESC"
                ).fetchall()
            }
            post_e18_routing = {
                f"{row[0] or 'NULL'}::{row[1]}": int(row[2])
                for row in cur.execute(
                    "SELECT model_id, action, COUNT(*) FROM memories "
                    "WHERE action_type IN ('routing', 'escalation') "
                    "AND created_at >= ? GROUP BY model_id, action ORDER BY COUNT(*) DESC",
                    (E18_BOUNDARY_ISO,),
                ).fetchall()
            }
            post_e22_routing = cur.execute(
                "SELECT COUNT(*) FROM memories "
                "WHERE action_type IN ('routing', 'escalation') AND created_at >= ?",
                (E22_BOUNDARY_ISO,),
            ).fetchone()[0]
            legacy_nonnull_model = cur.execute(
                "SELECT COUNT(*) FROM memories_appendonly_legacy "
                "WHERE action_type IN ('routing', 'escalation') AND model_id IS NOT NULL"
            ).fetchone()[0]
            db_audit.update(
                {
                    "memories_total": int(total_memories),
                    "memories_appendonly_legacy_total": int(total_legacy),
                    "memories_date_range": [date_min, date_max],
                    "routing_escalation_total": int(routing_total),
                    "routing_escalation_null_model_id": int(routing_null_model),
                    "routing_escalation_with_model_id": int(routing_total - routing_null_model),
                    "routing_escalation_model_id_counts": model_counts,
                    "post_e18_routing_escalation_counts": post_e18_routing,
                    "post_e22_routing_escalation_count": int(post_e22_routing),
                    "legacy_routing_with_model_id": int(legacy_nonnull_model),
                }
            )
        finally:
            conn.close()

    # Check embedding migration readiness on disk.
    sessions_dir = repl_dir / "sessions"
    eg2_marker_exists = (sessions_dir / "embedding_model.json").exists()
    faiss_dim: int | None = None
    faiss_ntotal: int | None = None
    faiss_path = sessions_dir / "embeddings.faiss"
    if faiss_path.exists():
        try:
            import faiss  # type: ignore

            idx = faiss.read_index(str(faiss_path))
            faiss_dim = int(idx.d)
            faiss_ntotal = int(idx.ntotal)
        except Exception:
            try:
                with faiss_path.open("rb") as fh:
                    header = fh.read(16)
                if len(header) == 16 and header[:4] in (b"IxFI", b"IxF2", b"IxF "):
                    _, d_val, n_val = struct.unpack("<4sIQ", header)
                    faiss_dim = int(d_val)
                    faiss_ntotal = int(n_val)
            except Exception:
                pass

    # Check gitignore and training scripts for structural reproducibility gaps.
    gi_text = (orch_root / ".gitignore").read_text(encoding="utf-8")
    npz_gitignored = "*.npz" in gi_text.splitlines()
    extract_src = (orch_root / "scripts/graph_router/extract_training_data.py").read_text(
        encoding="utf-8"
    )
    train_src = (orch_root / "scripts/graph_router/train_routing_classifier.py").read_text(
        encoding="utf-8"
    )
    features_src = (orch_root / "src/features.py").read_text(encoding="utf-8")
    routing_models_src = (orch_root / "src/api/services/routing_models.py").read_text(
        encoding="utf-8"
    )

    gaps = [
        {
            "id": "GAP-1-RETIRED-ROLE-LABELS",
            "severity": "blocking",
            "detail": (
                "Current weights on disk are role-keyed and embed retired roles: "
                "routing_classifier_weights.npz includes 'architect_coding' (stopped 2026-06-13) "
                "and 'worker_explore'; routing_classifier_weights_kl.npz is 6-class role-keyed."
            ),
        },
        {
            "id": "GAP-2-BGE-1024-VS-EG2-256",
            "severity": "blocking",
            "detail": (
                f"All weights, training_data.npz, soft_labels_embedded.npz, and sessions/embeddings.faiss "
                f"(d={faiss_dim}, ntotal={faiss_ntotal}, embedding_model.json={eg2_marker_exists}) "
                "are still BGE-large 1024-d (+7 = 1031-d). extract_training_data.py hardcodes "
                "emb.shape[0] != 1024 and drops 256-d EG2 vectors as bad_dim."
            ),
        },
        {
            "id": "GAP-3-MODEL-KEYED-DATA-SCARCITY",
            "severity": "blocking_for_retrain_waiting_traffic",
            "detail": (
                "93.31% (58,484 / 62,675) of routing/escalation rows in episodic.db memories and "
                "100% (680,841) in memories_appendonly_legacy have model_id=NULL. "
                "Current live architect_general model (qwen3.8-flash-next-ud-iq4_xs) has 0 "
                "model_id-stamped rows; qwen3.8-27b-q8_0 has 3 rows; post-E18 routing rows = 45; "
                "post-E22 routing rows = 0."
            ),
        },
        {
            "id": "GAP-4-NON-REPRODUCIBLE-BUILD-AND-GITIGNORE",
            "severity": "design_fixable_now",
            "detail": (
                "*.npz is gitignored (.gitignore:95), extract_training_data.py extracts role labels "
                "(normalize_action) rather than descriptor model_id, and train_routing_classifier.py "
                "emits no tracked build manifest (data window, source sha256, embedding model/dim, "
                "label map, git commit)."
            ),
        },
    ]

    return {
        "schema": "epyc.rtg_retrain_1_audit.v1",
        "task_id": "RTG-RETRAIN-1",
        "retrain_ready_now": False,
        "manifest_and_pipeline_design_ready_now": True,
        "live_impact": {
            "routing_classifier_flag_default_off": (
                'FeatureSpec("routing_classifier", False' in features_src
            ),
            "frontdoor_verifier_gate_default_off": (
                'ORCHESTRATOR_FRONTDOOR_VERIFIER_GATE", "0"' in routing_models_src
            ),
            "live_inference_unaffected": True,
        },
        "weights_on_disk": weight_audit,
        "training_datasets_on_disk": {
            "training_data_npz": training_audit,
            "soft_labels_embedded_npz": p45_audit,
        },
        "embedding_store_state": {
            "faiss_dim": faiss_dim,
            "faiss_ntotal": faiss_ntotal,
            "eg2_256_marker_present": eg2_marker_exists,
            "extract_script_hardcodes_1024d": "emb.shape[0] != 1024" in extract_src,
            "extract_script_writes_manifest": "sha256" in train_src,
            "npz_gitignored": npz_gitignored,
        },
        "live_physical_models_serving_roles": {
            "n_live_models": len(model_to_live_roles),
            "n_live_roles": len(live_role_to_model),
            "model_to_roles": dict(sorted(model_to_live_roles.items())),
        },
        "episodic_db_model_id_audit": db_audit,
        "gaps": gaps,
        "recommended_retrain_contract": {
            "label_key": "descriptor_v3_model_id",
            "canonical_model_ids": sorted(model_to_live_roles.keys()),
            "feature_dim": 263,
            "feature_breakdown": "256-d EG2 Matryoshka + 5 task_type one-hot + log1p(ctx_len)/12 + has_images",
            "required_tracked_manifest_fields": [
                "schema",
                "git_commit",
                "embedding_model_id",
                "embedding_dim",
                "data_window_utc",
                "era_fence_id",
                "episodic_db_sha256",
                "stack_priors_sha256",
                "model_descriptors_sha256",
                "label_map",
                "per_model_sample_counts",
                "rng_seed",
                "weights_sha256",
            ],
            "unblock_prerequisites": [
                "1. Execute RTG-EG2-1 store re-embed to EG2@256 + update extract_training_data.py to accept 256-d and key by model_id.",
                "2. Ratify post-E22 / post-relaunch traffic window (requires >=50-200 model_id-stamped routing rows per physical model, notably qwen3.8-flash-next-ud-iq4_xs and qwen3.8-27b-q8_0).",
                "3. Commit tracked retrain manifest JSON alongside reproducible train_routing_classifier.py --manifest-out before enabling routing_classifier flag.",
            ],
        },
    }


def build_synthesis_payload(
    *,
    smoke_dir: Path = DEFAULT_SMOKE_DIR,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    orch_root: Path = DEFAULT_ORCH_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build both TD-19 synthesis JSON and RTG-RETRAIN-1 audit JSON."""
    arms_out: list[dict[str, Any]] = []
    for spec in FULL_5SPLIT_ARMS:
        r_path = smoke_dir / spec.results_relpath
        p_path = smoke_dir / spec.predictions_relpath
        receipt = json.loads(r_path.read_text(encoding="utf-8"))
        preds_by_split = _load_predictions_by_split(p_path)
        bp = receipt.get("backend_pin") or {}

        splits_out: dict[str, Any] = {}
        for split_name in SPLIT_ORDER:
            splits_out[split_name] = summarize_arm_split(
                split_name,
                preds_by_split[split_name],
                receipt["splits"][split_name],
            )

        arms_out.append(
            {
                "arm_id": spec.arm_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "device": receipt.get("device", spec.device),
                "server_build_commit": bp.get("server_build_commit"),
                "server_version": (bp.get("server_version") or "").splitlines()[0] or None,
                "source_receipt": f"td19-open-deciders-smoke/{spec.results_relpath}",
                "source_predictions": f"td19-open-deciders-smoke/{spec.predictions_relpath}",
                "td19_role": spec.td19_role,
                "role_rationale": spec.role_rationale,
                "splits": splits_out,
            }
        )

    cpu_hosting_out: list[dict[str, Any]] = []
    for tag, r_rel, p_rel in CPU_HOSTING_ARMS:
        r_path = smoke_dir / r_rel
        p_path = smoke_dir / p_rel
        receipt = json.loads(r_path.read_text(encoding="utf-8"))
        preds_by_split = _load_predictions_by_split(p_path)
        kn = summarize_arm_split("known", preds_by_split["known"], receipt["splits"]["known"])
        cpu_hosting_out.append(
            {
                "arm_id": tag,
                "device": receipt.get("device"),
                "source_receipt": f"td19-open-deciders-smoke/{r_rel}",
                "known": kn,
            }
        )

    euler_sweeps = _load_euler_summaries(campaign_dir)
    rtg_audit = audit_rtg_retrain_1(orch_root)
    md_table = build_td19_markdown_table(arms_out)

    # Identify best abstention & accuracy leaders cleanly.
    pwu_native_leader = max(
        arms_out,
        key=lambda a: a["splits"]["priority_with_unknown"]["native_abstention"]["abstain_f1"],
    )
    pwu_sel05_leader = max(
        arms_out,
        key=lambda a: a["splits"]["priority_with_unknown"]["selective_abstention"]["at_tau_0_50"][
            "unknown_abstention_f1"
        ],
    )
    known_leader = max(
        arms_out,
        key=lambda a: a["splits"]["known"]["macro_bal_acc_clean"],
    )

    td19_payload = {
        "schema": "epyc.td19_abstention_f1_synthesis.v1",
        "task_id": "TD19-OPEN-DECIDERS-SMOKE",
        "td17_abstention_definition": {
            "primary_abstention_split": "priority_with_unknown",
            "secondary_abstention_splits": ["priority_forced_choice", "tier_ablated"],
            "ground_truth_positive_class": "unknown_expected == True (206/300 items; structural_expected_choice == 'unknown')",
            "ground_truth_negative_class": "unknown_expected == False (94/300 singleton items: 'Low' or 'Critical')",
            "native_argmax_rule": "predicted value == 'unknown' vs unknown_expected",
            "selective_threshold_rule": "max_prob < tau across tau in [0.50..0.95] vs unknown_expected (and vs error_catch)",
            "always_abstain_dummy_f1": 412.0 / 506.0,
        },
        "summary": {
            "total_full_5split_arms": len(arms_out),
            "all_denominators_complete": all(
                all(sp["complete_denominator"] for sp in a["splits"].values()) for a in arms_out
            ),
            "known_accuracy_leader": {
                "arm_id": known_leader["arm_id"],
                "macro_bal_acc_clean": known_leader["splits"]["known"]["macro_bal_acc_clean"],
            },
            "pwu_native_abstain_leader": {
                "arm_id": pwu_native_leader["arm_id"],
                "abstain_f1": pwu_native_leader["splits"]["priority_with_unknown"][
                    "native_abstention"
                ]["abstain_f1"],
            },
            "pwu_selective_tau_0_50_leader": {
                "arm_id": pwu_sel05_leader["arm_id"],
                "abstain_f1": pwu_sel05_leader["splits"]["priority_with_unknown"][
                    "selective_abstention"
                ]["at_tau_0_50"]["unknown_abstention_f1"],
                "coverage": pwu_sel05_leader["splits"]["priority_with_unknown"][
                    "selective_abstention"
                ]["at_tau_0_50"]["coverage"],
            },
            "final_td19_role_assignments": {
                "routing_decider_domain": "elephant_1_euler_14_18_2",
                "routing_decider_priority": "knowline_4b_euler_12_16_2",
                "v10_fallback_priority_triage_ood": "knowline_4b_header",
                "deferred_t4_pareto_heavyweight": "mammoth_1",
            },
        },
        "arms": arms_out,
        "cpu_hosting_checks_50_tickets": cpu_hosting_out,
        "euler_sweep_summaries": euler_sweeps,
        "markdown_table": md_table,
        "rtg_retrain_1_audit_summary": {
            "receipt": "data/c26-campaign-20261130/RTG-RETRAIN-1-AUDIT.json",
            "retrain_ready_now": rtg_audit["retrain_ready_now"],
            "manifest_and_pipeline_design_ready_now": rtg_audit[
                "manifest_and_pipeline_design_ready_now"
            ],
            "routing_classifier_flag_default_off": rtg_audit["live_impact"][
                "routing_classifier_flag_default_off"
            ],
            "routing_escalation_total": rtg_audit["episodic_db_model_id_audit"].get(
                "routing_escalation_total"
            ),
            "routing_escalation_with_model_id": rtg_audit["episodic_db_model_id_audit"].get(
                "routing_escalation_with_model_id"
            ),
            "post_e18_routing_escalation_counts": rtg_audit["episodic_db_model_id_audit"].get(
                "post_e18_routing_escalation_counts"
            ),
            "post_e22_routing_escalation_count": rtg_audit["episodic_db_model_id_audit"].get(
                "post_e22_routing_escalation_count"
            ),
            "gaps": [g["id"] for g in rtg_audit["gaps"]],
        },
    }

    return round_floats(td19_payload, 6), round_floats(rtg_audit, 6)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    ap.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN_DIR)
    ap.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    ap.add_argument("--td19-out", type=Path, default=DEFAULT_TD19_OUT)
    ap.add_argument("--rtg-out", type=Path, default=DEFAULT_RTG_OUT)
    ap.add_argument("--print-markdown", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    td19_payload, rtg_payload = build_synthesis_payload(
        smoke_dir=args.smoke_dir,
        campaign_dir=args.campaign_dir,
        orch_root=args.orch_root,
    )
    td19_text = assert_receipt_hygiene(td19_payload)
    rtg_text = assert_receipt_hygiene(rtg_payload)

    args.td19_out.parent.mkdir(parents=True, exist_ok=True)
    args.td19_out.write_text(td19_text + "\n", encoding="utf-8")
    args.rtg_out.parent.mkdir(parents=True, exist_ok=True)
    args.rtg_out.write_text(rtg_text + "\n", encoding="utf-8")

    if args.print_markdown:
        print(td19_payload["markdown_table"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
