#!/usr/bin/env python3
"""CJ-1e / CJ-2e / CJ-3e Offline Fleet-Model Discrimination Audit.

Zero GPU touches, zero live inference. Reads retained CJ-1 (GPQA-Diamond),
CJ-2 (LiveCodeBench), and CJ-3 (BFCL) corpora, vendor-key definitions in
``epyc-orchestrator/orchestration/public_benchmarks.yaml``, and retained run
logs/result artifacts on disk. Computes exact per-suite item counts, vendor-key
coverage, and pairwise model discrimination metrics (accuracy spread, McNemar
exact two-sided p-value, paired disagreement rate, Cohen's kappa, ceiling/floor
item shares), and reports honest ``DISCRIMINATED`` vs
``INSUFFICIENT_FLEET_RUNS_NEEDS_INFERENCE`` verdicts with exact missing-model
launch recipes.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_SCRATCH_CJ_ROOT = Path("/mnt/raid0/llm/tmp/canonical-judge-suite-revamp")
DEFAULT_OUTPUT_JSON = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "CJ-DISCRIMINATION-AND-AKX13A.json"
)

STATUS_DISCRIMINATED = "DISCRIMINATED"
STATUS_INSUFFICIENT = "INSUFFICIENT_FLEET_RUNS_NEEDS_INFERENCE"


def round_floats(obj: Any, digits: int = 6) -> Any:
    """Recursively round floats to ``digits`` decimal places."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, digits) for v in obj]
    if isinstance(obj, tuple):
        return [round_floats(v, digits) for v in obj]
    return obj


def sanitize_path_label(path: Path, roots: dict[str, Path]) -> str:
    """Return a clean, `/tmp/`-free relative label for a filesystem path."""
    resolved = path.resolve() if path.exists() else path
    for prefix_name, root in roots.items():
        try:
            rel = resolved.relative_to(root.resolve() if root.exists() else root)
            return f"{prefix_name}/{rel.as_posix()}"
        except ValueError:
            continue
    return str(path).replace("/tmp/", "/<scratch>/")


def exact_mcnemar_p_two_sided(only_a: int, only_b: int) -> float:
    """Exact two-sided binomial sign test on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * cdf)


def mcnemar_chi2_cc(only_a: int, only_b: int) -> float:
    """Continuity-corrected McNemar chi-squared statistic."""
    n = only_a + only_b
    if n == 0:
        return 0.0
    num = max(0, abs(only_a - only_b) - 1) ** 2
    return num / float(n)


def cohens_kappa(both_correct: int, only_a: int, only_b: int, neither_correct: int) -> float | None:
    """Cohen's kappa for paired binary outcomes; None when marginal variance is zero."""
    n = both_correct + only_a + only_b + neither_correct
    if n == 0:
        return None
    p_o = (both_correct + neither_correct) / float(n)
    p_a_pos = (both_correct + only_a) / float(n)
    p_b_pos = (both_correct + only_b) / float(n)
    p_a_neg = 1.0 - p_a_pos
    p_b_neg = 1.0 - p_b_pos
    p_e = (p_a_pos * p_b_pos) + (p_a_neg * p_b_neg)
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return None
    return (p_o - p_e) / denom


@dataclass(frozen=True)
class RetainedArmRun:
    """Normalized representation of a retained per-item benchmark run on disk."""

    arm_id: str
    model_name: str
    suite_key: str
    instrument_key: str
    era: str
    enable_thinking: bool | None
    artifact_label: str
    n_reported: int
    correct_reported: int
    accuracy_reported: float
    truncated: int | None
    per_item_correct: dict[str, bool]


def compute_pairwise_metrics(
    arm_a: RetainedArmRun,
    arm_b: RetainedArmRun,
) -> dict[str, Any] | None:
    """Compute paired discrimination metrics over intersecting item IDs."""
    shared_ids = sorted(set(arm_a.per_item_correct) & set(arm_b.per_item_correct))
    if not shared_ids:
        return None

    both_correct = 0
    only_a = 0
    only_b = 0
    neither_correct = 0
    for qid in shared_ids:
        ca = arm_a.per_item_correct[qid]
        cb = arm_b.per_item_correct[qid]
        if ca and cb:
            both_correct += 1
        elif ca and not cb:
            only_a += 1
        elif cb and not ca:
            only_b += 1
        else:
            neither_correct += 1

    n = len(shared_ids)
    acc_a = (both_correct + only_a) / float(n)
    acc_b = (both_correct + only_b) / float(n)
    disagreement_rate = (only_a + only_b) / float(n)
    p_two = exact_mcnemar_p_two_sided(only_a, only_b)
    chi2_cc = mcnemar_chi2_cc(only_a, only_b)
    kappa = cohens_kappa(both_correct, only_a, only_b, neither_correct)

    return {
        "arm_a": arm_a.arm_id,
        "model_a": arm_a.model_name,
        "arm_b": arm_b.arm_id,
        "model_b": arm_b.model_name,
        "suite_key": arm_a.suite_key,
        "n_paired": n,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "accuracy_spread_pp": (acc_a - acc_b) * 100.0,
        "abs_accuracy_spread_pp": abs(acc_a - acc_b) * 100.0,
        "both_correct": both_correct,
        "only_a": only_a,
        "only_b": only_b,
        "neither_correct": neither_correct,
        "ceiling_item_share": both_correct / float(n),
        "floor_item_share": neither_correct / float(n),
        "paired_disagreement_rate": disagreement_rate,
        "mcnemar_exact_p_two_sided": p_two,
        "mcnemar_chi2_cc": chi2_cc,
        "cohens_kappa": kappa,
        "statistically_discriminated_p05": p_two < 0.05,
    }


def load_vendor_key_coverage(public_benchmarks_path: Path) -> dict[str, Any]:
    """Summarize vendor-key coverage from ``public_benchmarks.yaml``."""
    raw = yaml.safe_load(public_benchmarks_path.read_text(encoding="utf-8"))
    axes: dict[str, str] = raw.get("axes", {})
    universal_keys: list[str] = list(raw.get("universal_keys", []))
    models: dict[str, dict[str, Any]] = raw.get("models", {})

    def summarize_key(bench_key: str) -> dict[str, Any]:
        reporting: dict[str, float] = {}
        absent: list[str] = []
        for model_id, rec in models.items():
            bmarks = rec.get("benchmarks", {}) or {}
            abs_list = rec.get("absent_from_card", []) or []
            if bench_key in bmarks:
                reporting[model_id] = float(bmarks[bench_key])
            elif bench_key in abs_list:
                absent.append(model_id)
            else:
                absent.append(model_id)
        vals = list(reporting.values())
        min_v = min(vals) if vals else None
        max_v = max(vals) if vals else None
        return {
            "benchmark_key": bench_key,
            "axis": axes.get(bench_key),
            "is_universal_key": bench_key in universal_keys,
            "reporting_models": reporting,
            "reporting_count": len(reporting),
            "absent_models": absent,
            "min_score": min_v,
            "max_score": max_v,
            "vendor_spread_pp": ((max_v - min_v) * 100.0) if (min_v is not None and max_v is not None) else None,
        }

    return {
        "schema_version": raw.get("schema_version"),
        "retrieved": str(raw.get("retrieved")),
        "catalog_model_count": len(models),
        "universal_keys": universal_keys,
        "cj1_gpqa_diamond": summarize_key("gpqa_diamond"),
        "cj2_livecodebench_v6": summarize_key("livecodebench_v6"),
        "cj3_bfcl_v3": summarize_key("bfcl_v3"),
        "cj3_bfcl_v4": summarize_key("bfcl_v4"),
        "cj3_local_baseline_tool_compliance_local": {
            "models": {
                m: float((rec.get("local_benchmarks") or {})["tool_compliance_local"])
                for m, rec in models.items()
                if "tool_compliance_local" in (rec.get("local_benchmarks") or {})
            },
            "note": "9 LLM-judged rubric questions across fleet (0.704-0.852); execution-verified BFCL replaces this proxy.",
        },
    }


def _load_v7_result_run(
    path: Path,
    arm_id: str,
    model_name: str,
    era: str,
    instrument_key: str,
    roots: dict[str, Path],
) -> RetainedArmRun | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta", {}) or {}
    suites = data.get("suites", []) or []
    if not suites:
        return None
    suite_rec = suites[0]
    raw_items = suite_rec.get("per_item", {}) or {}
    per_item = {str(k): bool(v.get("correct", 0)) for k, v in raw_items.items()}
    return RetainedArmRun(
        arm_id=arm_id,
        model_name=model_name,
        suite_key=str(suite_rec.get("suite", "")),
        instrument_key=instrument_key,
        era=era,
        enable_thinking=meta.get("enable_thinking"),
        artifact_label=sanitize_path_label(path, roots),
        n_reported=int(suite_rec.get("n", len(per_item))),
        correct_reported=int(suite_rec.get("correct", sum(per_item.values()))),
        accuracy_reported=float(suite_rec.get("accuracy", 0.0)),
        truncated=suite_rec.get("truncated"),
        per_item_correct=per_item,
    )


def _summarize_arm(arm: RetainedArmRun) -> dict[str, Any]:
    out = asdict(arm)
    out.pop("per_item_correct", None)
    out["per_item_count"] = len(arm.per_item_correct)
    return out


def _compute_all_pairs(arms: list[RetainedArmRun]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for a, b in combinations(arms, 2):
        res = compute_pairwise_metrics(a, b)
        if res is not None:
            pairs.append(res)
    return pairs


def _count_pinned_questions(path: Path, suite_key: str) -> int:
    if not path.is_file():
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        suites = payload.get("suites")
        if isinstance(suites, dict):
            if suite_key in suites and isinstance(suites[suite_key], list):
                return len(suites[suite_key])
            return sum(len(v) for v in suites.values() if isinstance(v, list))
    return 0


def audit_cj1_gpqa(
    research_root: Path,
    vendor_coverage: dict[str, Any],
    roots: dict[str, Path],
) -> dict[str, Any]:
    """Audit retained GPQA-Diamond runs and CJ-1e discrimination."""
    pinned_path = research_root / "data/gpqa-cj1-2026-08-25/pinned_questions.json"
    pinned_count = _count_pinned_questions(pinned_path, "gpqa_diamond_cot")

    candidates = [
        ("cj1e_qwen38_27b_dflash2_champ", "Qwen3.8-27B-Q8_0+DFlash2", "champ-ef81196d5", "gpqa_diamond_cot_n198",
         research_root / "data/cj1e-gpqa-pair-20260916/qwen3.8-27b-q8-dflash2/result.json"),
        ("cj1e_qwen36_35b_a3b_mtp_champ", "Qwen3.6-35B-A3B-MTP-Q8_0", "champ-ef81196d5", "gpqa_diamond_cot_n198",
         research_root / "data/cj1e-gpqa-pair-20260916/qwen3.6-35b-a3b-q8-mtp/result.json"),
        ("v9_0814_qwen38_27b_cot", "Qwen3.8-27B-Q8_0", "v9", "gpqa_diamond_cot_n198",
         research_root / "artifacts/architect-bench-gpu-20260814/gpqa_diamond_cot/result.json"),
        ("v9_0720_qwen36_27b_cot", "Qwen3.6-27B-MTP-Q8_0", "v9", "gpqa_diamond_cot_n198",
         research_root / "artifacts/architect-bench-gpu-20260720/full_gpqa_cot/A3_qwen36_27b_dense_q8/run_20260721T005528Z_full198_seed42_ldhip/result.json"),
        ("v9_0720_a1_122b_iq2_cot50", "Qwen3.5-122B-A10B-UD-IQ2_M", "v9", "gpqa_diamond_cot_n50",
         research_root / "artifacts/architect-bench-gpu-20260720/ablation_thinking/A1_architect_122b_iq2_thinkoff/result.json"),
        ("v9_0720_a4_35b_a3b_cot50", "Qwen3.6-35B-A3B-MTP-Q8_0", "v9", "gpqa_diamond_cot_n50",
         research_root / "artifacts/architect-bench-gpu-20260720/ablation_thinking/A4_frontdoor_35b_a3b_thinkoff/result.json"),
        ("v9_0720_a1_122b_letter", "Qwen3.5-122B-A10B-UD-IQ2_M", "v9", "gpqa_diamond_letter_n198",
         research_root / "artifacts/architect-bench-gpu-20260720/runs/gpqa_diamond/A1_qwen35_122b_iq2m/result.json"),
        ("v9_0720_a3_27b_letter", "Qwen3.6-27B-MTP-Q8_0", "v9", "gpqa_diamond_letter_n198",
         research_root / "artifacts/architect-bench-gpu-20260720/runs/gpqa_diamond/A3_qwen36_27b_dense_q8/result.json"),
        ("v9_0720_a4_35b_letter", "Qwen3.6-35B-A3B-MTP-Q8_0", "v9", "gpqa_diamond_letter_n198",
         research_root / "artifacts/architect-bench-gpu-20260720/runs/gpqa_diamond/A4_qwen36_35b_a3b_q8/result.json"),
        ("v9_0814_qwen38_27b_letter", "Qwen3.8-27B-Q8_0", "v9", "gpqa_diamond_letter_n198",
         research_root / "artifacts/architect-bench-gpu-20260814/gpqa_diamond/result.json"),
        ("cpu_0923_q38fn_gpqa_cap16384", "Qwen3.8-Flash-Next-UD-IQ4_XS", "v10-cpu", "gpqa_noncot_cpu_n195",
         research_root / "artifacts/architect-bench-cpu-20260923/runs/gpqa/flashnext_ud_iq4xs_mtp_cap16384/result.json"),
    ]

    arms: list[RetainedArmRun] = []
    for arm_id, model_name, era, instr, path in candidates:
        run = _load_v7_result_run(path, arm_id, model_name, era, instr, roots)
        if run is not None:
            arms.append(run)

    cot_198_arms = [a for a in arms if a.instrument_key == "gpqa_diamond_cot_n198"]
    cot_50_arms = [a for a in arms if a.instrument_key == "gpqa_diamond_cot_n50"]
    letter_198_arms = [a for a in arms if a.instrument_key == "gpqa_diamond_letter_n198"]

    cot_198_pairs = _compute_all_pairs(cot_198_arms)
    cot_50_pairs = _compute_all_pairs(cot_50_arms)
    letter_198_pairs = _compute_all_pairs(letter_198_arms)

    distinct_cot_198_models = sorted({a.model_name.split("+")[0] for a in cot_198_arms})
    has_two_fleet_models = len(distinct_cot_198_models) >= 2
    verdict = STATUS_DISCRIMINATED if has_two_fleet_models else STATUS_INSUFFICIENT

    cj1e_pair = next(
        (
            p for p in cot_198_pairs
            if {p["arm_a"], p["arm_b"]}
            == {"cj1e_qwen38_27b_dflash2_champ", "cj1e_qwen36_35b_a3b_mtp_champ"}
        ),
        None,
    )
    any_sig_cot_198 = any(p["statistically_discriminated_p05"] for p in cot_198_pairs)

    missing_recipes = [
        {
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS",
            "role": "architect_general (:8074)",
            "instrument_key": "gpqa_diamond_cot",
            "launch_command": (
                "numactl --interleave=all -- taskset -c 0-95 "
                "/mnt/raid0/llm/kernels/production/cpu/llama-server "
                "-m /mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf "
                "-md /mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf "
                "-ngl 0 -dev none -t 48 -tb 96 -np 1 -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa on "
                "--cpu-iqk-fa on --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.5 "
                "--host 127.0.0.1 --port 18373 --metrics --slots"
            ),
            "runner_command": (
                "python3 scripts/benchmark/v7_quality_gate_runner.py --port 18373 "
                "--arm q38fn-iq4xs-gpqa-cot --suites gpqa_diamond_cot "
                "--questions-in data/gpqa-cj1-2026-08-25/pinned_questions.json "
                "--n 198 --seed 42 --endpoint chat --no-enable-thinking "
                "--temperature 0.6 --top-p 0.95 --top-k 20 --max-tokens 8192 --concurrency 1 --repeats 1"
            ),
        },
        {
            "model": "Qwen3-Next-80B-A3B-Instruct-Q4_K_M",
            "role": "ingest_long_context (vendor GPQA=0.729 gap check)",
            "instrument_key": "gpqa_diamond_cot",
            "launch_command": (
                "numactl --interleave=all -- taskset -c 0-95 "
                "/mnt/raid0/llm/kernels/production/cpu/llama-server "
                "-m /mnt/raid0/llm/models/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf "
                "-ngl 0 -dev none -t 96 -tb 96 -np 1 -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa on "
                "--host 127.0.0.1 --port 18374 --metrics --slots"
            ),
            "runner_command": (
                "python3 scripts/benchmark/v7_quality_gate_runner.py --port 18374 "
                "--arm qwen3-next-80b-gpqa-cot --suites gpqa_diamond_cot "
                "--questions-in data/gpqa-cj1-2026-08-25/pinned_questions.json "
                "--n 198 --seed 42 --endpoint chat --no-enable-thinking "
                "--temperature 0.0 --max-tokens 8192 --concurrency 1 --repeats 1"
            ),
        },
    ]

    return {
        "box_id": "CJ-1e",
        "suite": "gpqa_diamond_cot",
        "verdict": verdict,
        "cj1e_champion_pair_statistically_resolved": bool(
            cj1e_pair and cj1e_pair["statistically_discriminated_p05"]
        ),
        "any_cot_n198_pair_statistically_resolved": any_sig_cot_198,
        "verdict_rationale": (
            "Retained gpqa_diamond_cot (n=198) runs exist for >=2 fleet models "
            "(Qwen3.8-27B-Q8_0, Qwen3.6-35B-A3B-MTP-Q8_0, Qwen3.6-27B-MTP-Q8_0), "
            "plus n=50 A1 122B-IQ2 vs A4 35B-A3B and n=198 letter-only gpqa_diamond across 4 models. "
            "Note: the specific same-era CJ-1e champion pair (27B-DFlash2 76.77% vs 35B-A3B-MTP 79.80%) "
            "was NOT statistically resolved at n=198 (p=0.405032; 28 vs 8 truncations at max_tokens=8192), "
            "whereas v9 Qwen3.8-27B (81.31%) vs Qwen3.6-27B (74.24%) IS resolved (p=0.028817)."
        ),
        "corpus_item_counts": {
            "gpqa_diamond_cot_pinned": pinned_count,
            "gpqa_cpu_noncot_manifest": 195,
        },
        "vendor_key_coverage": vendor_coverage["cj1_gpqa_diamond"],
        "retained_fleet_models_cot_n198": distinct_cot_198_models,
        "retained_arms": [_summarize_arm(a) for a in arms],
        "pairwise_discrimination": {
            "gpqa_diamond_cot_n198": cot_198_pairs,
            "gpqa_diamond_cot_n50": cot_50_pairs,
            "gpqa_diamond_letter_n198": letter_198_pairs,
        },
        "additional_fleet_launch_recipes": missing_recipes,
    }


def audit_cj2_lcb(
    research_root: Path,
    vendor_coverage: dict[str, Any],
    roots: dict[str, Path],
) -> dict[str, Any]:
    """Audit retained LiveCodeBench runs and CJ-2e discrimination."""
    q_hard_path = research_root / "artifacts/architect-code-eval-20260724/questions_livecodebench_hard.json"
    hard_count = len(json.loads(q_hard_path.read_text(encoding="utf-8"))) if q_hard_path.is_file() else 0

    candidates = [
        ("lcb_hard_a1_122b_iq2", "Qwen3.5-122B-A10B-UD-IQ2_M", "v7", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/architect-code-eval-20260724/lcb_A1_122b_iq2/r.json"),
        ("lcb_hard_a3_27b_dense", "Qwen3.6-27B-MTP-Q8_0", "v7", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/architect-code-eval-20260724/lcb_A3_27b_dense/r.json"),
        ("lcb_hard_a4_35b_a3b", "Qwen3.6-35B-A3B-MTP-Q8_0", "v7", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/architect-code-eval-20260724/lcb_A4_35b_a3b/r.json"),
        ("lcb_hard_qwen38_27b", "Qwen3.8-27B-Q8_0", "v9", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/architect-bench-gpu-20260814/livecodebench_hard/result.json"),
        ("lcb_hard_laguna_iq2", "Laguna-S-2.1-UD-IQ2_M", "v8", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/architect-laguna-iq2-v8-20260726/lcb-hard-port18090/runner.json"),
        ("lcb_hard_fable_27b", "Qwen3.6-27B-Fable-Fus-Q8_0", "v8", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/np_context_study_v8_20260727/A3_ff_fable_non_mtp_q8/quality_livecodebench_hard/summary.json"),
        ("lcb_hard_thinkingcap_27b", "ThinkingCap-Qwen3.6-27B-Q8_0", "v8", "livecodebench_hard_2023_05_2024_03",
         research_root / "artifacts/np_context_study_v8_20260727/A3_tc_thinkingcap_q8/quality_livecodebench_hard/summary.json"),
    ]

    arms: list[RetainedArmRun] = []
    for arm_id, model_name, era, instr, path in candidates:
        run = _load_v7_result_run(path, arm_id, model_name, era, instr, roots)
        if run is not None:
            arms.append(run)

    hard_pairs = _compute_all_pairs(arms)

    missing_recipes = [
        {
            "step": "CJ-2a prerequisite",
            "description": "Acquire and materialize post-cutoff LiveCodeBench v5/v6 window (non-overlapping with 2023-05..2024-03 cached release) via code_exec_scorer.py.",
            "benchmark_key": "livecodebench_v6",
        },
        {
            "model": "Qwen3.8-27B-Q8_0 + DFlash2",
            "role": "architect_critic (:8083)",
            "instrument_key": "livecodebench_v6",
            "launch_command": (
                "env -u HSA_OVERRIDE_GFX_VERSION LD_LIBRARY_PATH=/mnt/raid0/llm/kernels/production/gpu "
                "taskset -c 184-191 /mnt/raid0/llm/kernels/production/gpu/llama-server "
                "-m /mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf "
                "-md /mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf -ngld 99 "
                "--spec-type draft-dflash --spec-draft-n-max 7 "
                "-np 4 -c 65536 -t 8 -tb 8 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 "
                "--device ROCm0 -ngl 99 -fa on --kv-unified --no-mmap "
                "--host 127.0.0.1 --port 18381 --metrics --slots"
            ),
            "runner_command": (
                "python3 scripts/benchmark/v7_quality_gate_runner.py --port 18381 "
                "--arm qwen38-27b-lcb-v6 --suites livecodebench_v6 "
                "--questions-in data/lcb-v6-cj2a/questions_livecodebench_v6.json "
                "--endpoint chat --no-enable-thinking --temperature 0.0 --max-tokens 4096 --concurrency 4"
            ),
        },
        {
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
            "role": "frontdoor / worker_summarize",
            "instrument_key": "livecodebench_v6",
            "launch_command": (
                "env -u HSA_OVERRIDE_GFX_VERSION LD_LIBRARY_PATH=/mnt/raid0/llm/kernels/production/gpu "
                "taskset -c 184-191 /mnt/raid0/llm/kernels/production/gpu/llama-server "
                "-m /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf "
                "--spec-type draft-mtp --spec-draft-n-max 4 "
                "-np 4 -c 65536 -t 8 -tb 8 -b 2048 -ub 2048 -ctk f16 -ctv f16 "
                "--device ROCm0 -ngl 99 -fa on --no-kv-unified "
                "--host 127.0.0.1 --port 18382 --metrics --slots"
            ),
            "runner_command": (
                "python3 scripts/benchmark/v7_quality_gate_runner.py --port 18382 "
                "--arm qwen36-35b-a3b-lcb-v6 --suites livecodebench_v6 "
                "--questions-in data/lcb-v6-cj2a/questions_livecodebench_v6.json "
                "--endpoint chat --no-enable-thinking --temperature 0.0 --max-tokens 4096 --concurrency 4"
            ),
        },
    ]

    return {
        "box_id": "CJ-2e",
        "suite": "livecodebench_v6",
        "verdict": STATUS_INSUFFICIENT,
        "historical_window_status": STATUS_DISCRIMINATED,
        "verdict_rationale": (
            "CJ-2e requires a post-cutoff LiveCodeBench v5/v6 window (`livecodebench_v6` key), "
            "for which 0 fleet runs exist on disk (CJ-2a corpus acquisition open; prb-t4-tale-gpu "
            "livecodebench used a vacuous substring 'def ' scorer and is invalid for quality). "
            "On the cached pre-cutoff `livecodebench_hard` window (53 items, 2023-05-13..2024-03-02), "
            "7 retained runs exist across fleet and candidate models (26.42%-56.60%), significantly "
            "discriminating fleet Qwen models from Laguna-2.1 (p<=0.041389) but not resolving "
            "close fleet pairs at n=53."
        ),
        "corpus_item_counts": {
            "livecodebench_v6_post_cutoff": 0,
            "livecodebench_hard_cached_2023_05_2024_03": hard_count,
            "note_prb_t4_vacuous_substring_def": 100,
        },
        "vendor_key_coverage": vendor_coverage["cj2_livecodebench_v6"],
        "retained_arms_livecodebench_v6": [],
        "retained_arms_livecodebench_hard_historical": [_summarize_arm(a) for a in arms],
        "pairwise_discrimination_livecodebench_hard_historical": hard_pairs,
        "missing_model_launch_recipes": missing_recipes,
    }


def _load_bfcl_per_case_results(run_dir: Path) -> dict[str, bool]:
    if not run_dir.is_dir():
        return {}
    out: dict[str, bool] = {}
    for p in sorted(run_dir.glob("*.result.json")):
        case_id = p.name[: -len(".result.json")]
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("status") == "scored" and isinstance(data.get("valid"), bool):
            out[case_id] = bool(data["valid"])
    return out


def audit_cj3_bfcl(
    research_root: Path,
    workspace_root: Path,
    scratch_cj_root: Path,
    vendor_coverage: dict[str, Any],
    roots: dict[str, Path],
) -> dict[str, Any]:
    """Audit retained BFCL corpus, diagnostic captures, and CJ-3e discrimination."""
    bfcl_summary_path = research_root / "data/bfcl-cj3-2026-08-25/summary.json"
    bfcl_summary = (
        json.loads(bfcl_summary_path.read_text(encoding="utf-8"))
        if bfcl_summary_path.is_file()
        else {}
    )
    supported_lock_path = workspace_root / "proposed/cj567/bfcl-supported-frame-lock.json"
    supported_lock = (
        json.loads(supported_lock_path.read_text(encoding="utf-8"))
        if supported_lock_path.is_file()
        else {}
    )

    ev_dir = workspace_root / "docs/evidence/bfcl-cj3d-native-bridge-20261119"
    evidence_records: list[dict[str, Any]] = []
    for fname in (
        "multi-turn-verdict-20261120.json",
        "single-turn-verdict-20261120.json",
        "second-arm-single-turn-verdict-20261120.json",
        "supported-frame-second-arm-35b-20261120.json",
    ):
        ep = ev_dir / fname
        if ep.is_file():
            d = json.loads(ep.read_text(encoding="utf-8"))
            evidence_records.append(
                {
                    "file": sanitize_path_label(ep, roots),
                    "row": d.get("row"),
                    "box": d.get("box"),
                    "verdict": d.get("verdict"),
                    "counts": d.get("counts"),
                }
            )

    single_27b_items = _load_bfcl_per_case_results(
        scratch_cj_root / "bfcl-cj3d-single-27b-20261120/run"
    )
    single_35b_items = _load_bfcl_per_case_results(
        scratch_cj_root / "bfcl-cj3e-single-35b-20261120/run"
    )
    supported_27b_items = _load_bfcl_per_case_results(
        scratch_cj_root / "bfcl-cj3d-supported-27b-20261120/run"
    )
    supported_35b_items = _load_bfcl_per_case_results(
        scratch_cj_root / "bfcl-cj3e-supported-35b-20261120/run"
    )

    diagnostic_arms: list[RetainedArmRun] = []
    if single_27b_items:
        diagnostic_arms.append(
            RetainedArmRun(
                arm_id="bfcl_single14_27b_incomplete",
                model_name="Qwen3.8-27B-Q8_0",
                suite_key="bfcl_v3_single_14_diagnostic",
                instrument_key="bfcl_v3_native_single14_incomplete",
                era="v10-cpu",
                enable_thinking=False,
                artifact_label=sanitize_path_label(
                    scratch_cj_root / "bfcl-cj3d-single-27b-20261120/run", roots
                ),
                n_reported=14,
                correct_reported=sum(single_27b_items.values()),
                accuracy_reported=sum(single_27b_items.values()) / float(len(single_27b_items)),
                truncated=None,
                per_item_correct=single_27b_items,
            )
        )
    if single_35b_items:
        diagnostic_arms.append(
            RetainedArmRun(
                arm_id="bfcl_single14_35b_complete",
                model_name="Qwen3.6-35B-A3B-MTP-Q8_0",
                suite_key="bfcl_v3_single_14_diagnostic",
                instrument_key="bfcl_v3_native_single14_complete",
                era="v10-cpu",
                enable_thinking=False,
                artifact_label=sanitize_path_label(
                    scratch_cj_root / "bfcl-cj3e-single-35b-20261120/run", roots
                ),
                n_reported=14,
                correct_reported=sum(single_35b_items.values()),
                accuracy_reported=sum(single_35b_items.values()) / float(len(single_35b_items)),
                truncated=None,
                per_item_correct=single_35b_items,
            )
        )
    if supported_27b_items:
        diagnostic_arms.append(
            RetainedArmRun(
                arm_id="bfcl_supported120_27b_partial",
                model_name="Qwen3.8-27B-Q8_0",
                suite_key="bfcl_v3_native_supported_frame_local",
                instrument_key="bfcl_v3_native_supported120_partial",
                era="v10-cpu",
                enable_thinking=False,
                artifact_label=sanitize_path_label(
                    scratch_cj_root / "bfcl-cj3d-supported-27b-20261120/run", roots
                ),
                n_reported=120,
                correct_reported=sum(supported_27b_items.values()),
                accuracy_reported=sum(supported_27b_items.values()) / float(len(supported_27b_items)),
                truncated=None,
                per_item_correct=supported_27b_items,
            )
        )
    if supported_35b_items:
        diagnostic_arms.append(
            RetainedArmRun(
                arm_id="bfcl_supported120_35b_partial",
                model_name="Qwen3.6-35B-A3B-MTP-Q8_0",
                suite_key="bfcl_v3_native_supported_frame_local",
                instrument_key="bfcl_v3_native_supported120_partial",
                era="v10-cpu",
                enable_thinking=False,
                artifact_label=sanitize_path_label(
                    scratch_cj_root / "bfcl-cj3e-supported-35b-20261120/run", roots
                ),
                n_reported=120,
                correct_reported=sum(supported_35b_items.values()),
                accuracy_reported=sum(supported_35b_items.values()) / float(len(supported_35b_items)),
                truncated=None,
                per_item_correct=supported_35b_items,
            )
        )

    diagnostic_pairs = _compute_all_pairs(
        [a for a in diagnostic_arms if a.suite_key == "bfcl_v3_single_14_diagnostic"]
    ) + _compute_all_pairs(
        [a for a in diagnostic_arms if a.suite_key == "bfcl_v3_native_supported_frame_local"]
    )

    missing_recipes = [
        {
            "model": "Qwen3.8-27B-Q8_0",
            "instrument_key": "bfcl_v3_native_supported_frame_local",
            "cohort_size": 120,
            "prerequisite_fix": "Resolve parse_error UNKNOWN (`finish_reason != tool_calls` on java_90) and ensure >=4096 max_tokens + tool-call grammar tolerance.",
            "launch_command": (
                "taskset -c 0-47 numactl --membind=0,1 -- "
                "/mnt/raid0/llm/kernels/production/cpu/llama-server "
                "-m /mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf "
                "-ngl 0 -dev none -t 48 -tb 48 -np 1 -c 16384 -ctk f16 -ctv f16 -fa on --jinja "
                "--host 127.0.0.1 --port 18391 --metrics --slots"
            ),
        },
        {
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
            "instrument_key": "bfcl_v3_native_supported_frame_local",
            "cohort_size": 120,
            "prerequisite_fix": "Resolve parse_error UNKNOWN on java_85 so all 120 supported-frame items complete with known checker verdicts.",
            "launch_command": (
                "taskset -c 0-47 numactl --membind=0,1 -- "
                "/mnt/raid0/llm/kernels/production/cpu/llama-server "
                "-m /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf "
                "-ngl 0 -dev none -t 48 -tb 48 -np 1 -c 16384 -ctk f16 -ctv f16 -fa on --jinja "
                "--host 127.0.0.1 --port 18392 --metrics --slots"
            ),
        },
    ]

    return {
        "box_id": "CJ-3e",
        "suite": "bfcl_v3_native_supported_frame_local",
        "verdict": STATUS_INSUFFICIENT,
        "complete_fleet_arms_count": 0,
        "verdict_rationale": (
            "All retained BFCL-V3 native captures on disk ended INCONCLUSIVE: "
            "multi-turn 27B timed out at 0/10; single-turn 27B ended 8/14 known (1 UNKNOWN, 5 unexposed) "
            "while single-turn 35B completed 14/14 (13/14 passed); supported-frame 120-ID arms stopped at "
            "first UNKNOWN (27B: 15/120 completed, 14 known, 6 passed, java_90 UNKNOWN; "
            "35B: 5/120 completed, 4 known, 3 passed, java_85 UNKNOWN). Zero complete cohorts exist for >=2 models."
        ),
        "corpus_item_counts": {
            "bfcl_v3_total_rows": bfcl_summary.get("rows_total", 0),
            "bfcl_v3_checker_only_rows": (bfcl_summary.get("execution_split") or {}).get(
                "checker_only_runnable_now_rows", 0
            ),
            "bfcl_v3_exec_mock_rows": (bfcl_summary.get("execution_split") or {}).get(
                "exec_mock_substrate_rows", 0
            ),
            "bfcl_v3_live_api_declined_rows": (bfcl_summary.get("execution_split") or {}).get(
                "live_api_rows", 0
            ),
            "supported_frame_selected_ids": supported_lock.get("total_selected", 120),
        },
        "vendor_key_coverage": {
            "bfcl_v3": vendor_coverage["cj3_bfcl_v3"],
            "bfcl_v4": vendor_coverage["cj3_bfcl_v4"],
            "tool_compliance_local": vendor_coverage["cj3_local_baseline_tool_compliance_local"],
        },
        "evidence_verdict_records": evidence_records,
        "partial_diagnostic_arms": [_summarize_arm(a) for a in diagnostic_arms],
        "partial_diagnostic_overlap_pairs": diagnostic_pairs,
        "missing_model_launch_recipes": missing_recipes,
    }


def run_cj_audit(
    *,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    scratch_cj_root: Path = DEFAULT_SCRATCH_CJ_ROOT,
) -> dict[str, Any]:
    """Run the complete offline CJ-1e / CJ-2e / CJ-3e fleet discrimination audit."""
    roots = {
        "epyc-inference-research": research_root,
        "epyc-orchestrator": orch_root,
        "canonical-judge-suite-revamp-scratch": scratch_cj_root,
        "epyc-root": workspace_root,
    }
    vendor_coverage = load_vendor_key_coverage(
        orch_root / "orchestration" / "public_benchmarks.yaml"
    )
    cj1 = audit_cj1_gpqa(research_root, vendor_coverage, roots)
    cj2 = audit_cj2_lcb(research_root, vendor_coverage, roots)
    cj3 = audit_cj3_bfcl(research_root, workspace_root, scratch_cj_root, vendor_coverage, roots)

    return round_floats(
        {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vendor_catalog_summary": {
                "catalog_model_count": vendor_coverage["catalog_model_count"],
                "universal_keys": vendor_coverage["universal_keys"],
                "retrieved": vendor_coverage["retrieved"],
            },
            "verdicts": {
                "CJ-1e": cj1["verdict"],
                "CJ-2e": cj2["verdict"],
                "CJ-3e": cj3["verdict"],
            },
            "suites": {
                "CJ-1e": cj1,
                "CJ-2e": cj2,
                "CJ-3e": cj3,
            },
        }
    )


def build_combined_receipt(
    *,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    scratch_cj_root: Path = DEFAULT_SCRATCH_CJ_ROOT,
) -> dict[str, Any]:
    """Build combined durable receipt for CJ-1e/2e/3e discrimination and AKX-ALL-13a."""
    import sys

    if str(research_root) not in sys.path:
        sys.path.insert(0, str(research_root))
    from scripts.benchmark.akx_all_13a_threads_batch_arm import build_q38fn_abba_manifest

    audit = run_cj_audit(
        research_root=research_root,
        orch_root=orch_root,
        workspace_root=workspace_root,
        scratch_cj_root=scratch_cj_root,
    )
    akx13a = build_q38fn_abba_manifest()
    return round_floats(
        {
            "schema": "epyc.cj_discrimination_and_akx13a.v1",
            "generated_at_utc": audit["generated_at_utc"],
            "zero_gpu_zero_inference": True,
            "cj_discrimination_audit": audit,
            "akx_all_13a_threads_batch_arm": akx13a,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--scratch-cj-root", type=Path, default=DEFAULT_SCRATCH_CJ_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--combined-receipt",
        action="store_true",
        help="Include AKX-ALL-13a runtime arm spec and ABBA manifest in output JSON.",
    )
    args = parser.parse_args(argv)

    if args.combined_receipt:
        report = build_combined_receipt(
            research_root=args.research_root,
            orch_root=args.orch_root,
            workspace_root=args.workspace_root,
            scratch_cj_root=args.scratch_cj_root,
        )
    else:
        report = run_cj_audit(
            research_root=args.research_root,
            orch_root=args.orch_root,
            workspace_root=args.workspace_root,
            scratch_cj_root=args.scratch_cj_root,
        )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
