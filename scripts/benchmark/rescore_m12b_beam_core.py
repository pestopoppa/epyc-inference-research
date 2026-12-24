#!/usr/bin/env python3
"""M-12b: offline five-ability-core rescore of the saved 2026-09-18 BEAM arms.

NO inference. Reads the stored judged/scored/reader JSON (read-only), re-applies
the fold, and writes one deterministic receipt with input SHA-256s, per-arm
tables, paired arm comparisons and an audit of what the saved files do NOT prove.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from beam_scoring import JUDGE_COMPARISON_FIELDS, infer_model_family, judge_arm_affinity
from score_beam_run import (  # noqa: E402
    DISCRIMINATING_CORE_ABILITIES,
    SEPARATE_REPORT_ABILITIES,
    score_judged_payload,
)

SCHEMA = "epyc.m12b_beam_five_ability_rescore.v1"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = Path("/mnt/raid0/llm/epyc-inference-research/benchmarks/results/runs")
DEFAULT_OUT = REPO / "data/c26-campaign-20261208/M12B-BEAM-FIVE-ABILITY-RESCORE.json"
ARM_RUNS = {"full": "20260918_195111", "rag": "20260918_221626", "trace": "20260918_232546"}
READER_FILE = "qwen36_35b_a3b_mtp_q8_local_baseline.json"
COMPARISONS = (("trace", "full"), ("trace", "rag"), ("rag", "full"))
SEED = 20261208
RESAMPLES = 10_000
PASS_THRESHOLD = 0.5


def _read(path: Path) -> tuple[dict, dict]:
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def exact_two_sided_binomial(wins: int, losses: int) -> float:
    """Exact p-value against p=0.5 over discordant pairs; 1.0 when there are none."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def _percentile_ci(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[int(0.025 * (len(values) - 1))], values[math.ceil(0.975 * (len(values) - 1))]]


def paired_comparison(a: dict, b: dict, *, seed: int = SEED, resamples: int = RESAMPLES) -> dict:
    """``a - b`` on core questions. Both map question_id -> (ability, score)."""
    core = set(DISCRIMINATING_CORE_ABILITIES)
    ids_a = {q for q, (ab, _) in a.items() if ab in core}
    ids_b = {q for q, (ab, _) in b.items() if ab in core}
    if ids_a != ids_b or any(a[q][0] != b[q][0] for q in ids_a):
        raise ValueError("arms do not align on core question ids and abilities")
    ids = sorted(ids_a)
    delta = {q: a[q][1] - b[q][1] for q in ids}
    strata = [[delta[q] for q in ids if a[q][0] == ab] for ab in DISCRIMINATING_CORE_ABILITIES]
    if not all(strata):
        raise ValueError("a core ability has no paired questions")

    def core_mean(groups) -> float:
        return sum(sum(g) / len(g) for g in groups) / len(groups)

    rng = random.Random(seed)
    boot = [core_mean([rng.choices(g, k=len(g)) for g in strata]) for _ in range(resamples)]
    # Sensitivity: questions from one conversation are not independent.
    clusters: dict[str, list[str]] = {}
    for q in ids:
        clusters.setdefault(q.split(f"_{a[q][0]}_")[0], []).append(q)
    names = sorted(clusters)
    rng = random.Random(seed)
    cluster_boot = []
    for _ in range(resamples):
        drawn = [q for c in rng.choices(names, k=len(names)) for q in clusters[c]]
        groups = [[delta[q] for q in drawn if a[q][0] == ab] for ab in DISCRIMINATING_CORE_ABILITIES]
        cluster_boot.append(core_mean([g for g in groups if g]))

    wins = sum(d > 0 for d in delta.values())
    losses = sum(d < 0 for d in delta.values())
    only_a = sum(a[q][1] >= PASS_THRESHOLD > b[q][1] for q in ids)
    only_b = sum(b[q][1] >= PASS_THRESHOLD > a[q][1] for q in ids)
    return {
        "n_paired": len(ids),
        "paired_mean_delta": core_mean(strata),
        "bootstrap_ci95": _percentile_ci(boot),
        "bootstrap": {"seed": seed, "resamples": resamples,
                      "unit": "question, stratified by ability"},
        "conversation_cluster_bootstrap_ci95": _percentile_ci(cluster_boot),
        "n_conversation_clusters": len(names),
        "sign_test": {"wins": wins, "losses": losses, "ties": len(ids) - wins - losses,
                      "p_two_sided": exact_two_sided_binomial(wins, losses)},
        "mcnemar_exact": {"pass_rule": f"question score >= {PASS_THRESHOLD}",
                          "only_first_passes": only_a, "only_second_passes": only_b,
                          "p_two_sided": exact_two_sided_binomial(only_a, only_b)},
    }


def load_arm(runs_dir: Path, arm: str, run_id: str) -> dict:
    run = runs_dir / run_id
    judged, judged_ref = _read(run / f"judged-{arm}.json")
    saved, saved_ref = _read(run / f"scored-beam-{arm}.json")
    reader, reader_ref = _read(run / READER_FILE)
    scored = score_judged_payload(judged)
    summary = scored["summary"]
    if summary["context_mode_by_row"] != {arm: len(judged["records"])}:
        raise ValueError(f"{run_id}: rows do not all record arm {arm!r}")
    if scored["per_question"] != saved["per_question"] or \
            summary["headline"] != saved["summary"]["headline"]:
        raise ValueError(f"{run_id}: refold disagrees with the saved scored file")
    scores = {r["question_id"]: (r["ability"], r["score"]) for r in scored["per_question"]}
    rows = reader["results"]["beam"]
    if set(rows) != set(scores):
        raise ValueError(f"{run_id}: reader rows and judged records name different questions")
    truncated = set(summary["truncated_question_ids"])
    per_ability = {
        ability: {"n": cell["questions"], "mean": cell["score"],
                  "truncated": sum(scores[q][0] == ability for q in truncated),
                  "in_core": ability in DISCRIMINATING_CORE_ABILITIES}
        for ability, cell in summary["per_ability"].items()
    }
    judge_family = summary["judge_family"] or infer_model_family(summary["judge_model"])
    arm_family = infer_model_family(reader.get("model_path") or summary["model_role"])
    return {
        "report": {
            "run_id": run_id,
            "inputs": {"judged": judged_ref, "scored": saved_ref, "reader_results": reader_ref},
            "model_role": summary["model_role"],
            "judge_family": judge_family,
            "judge_model": summary["judge_model"],
            "judge_url": summary["judge_url"],
            "judge_arm_affinity": (summary["judge_arm_affinity"] or {}).get(arm)
            or judge_arm_affinity(judge_family, arm_family),
            "judge_prompt_version": summary["judge_prompt_version"],
            "n_questions": summary["n_questions"],
            "truncated_rows": len(truncated),
            "legacy_ten_ability_macro_mean": summary["headline"],
            **{k: summary[k] for k in (
                "five_ability_core_mean", "five_ability_core_breakdown",
                "separate_abilities", "abstention_excluded_from_core",
                "event_ordering_basis")},
            "per_ability": per_ability,
        },
        "scores": scores,
        "rows": rows,
    }


def audit_receipts(runs_dir: Path, arms: dict) -> dict:
    """What the saved files show, split into recorded, observed-only and missing."""
    from long_context_adapters import beam_context_kind_of_prompt

    rows = {a: arms[a]["rows"] for a in arms}
    qids = sorted(rows["full"])
    turns_match = all(
        len({rows[a][q]["prompt"].rsplit("\n\n---\n\n", 1)[-1] for a in rows}) == 1 for q in qids)
    headers = {a: sorted({beam_context_kind_of_prompt(r["prompt"]) for r in rows[a].values()})
               for a in rows}
    settings = {a: sorted({json.dumps(r.get("inference"), sort_keys=True)
                           for r in rows[a].values()}) for a in rows}
    settings_match = len({tuple(v) for v in settings.values()}) == 1
    both_roles = {
        a: sum("User: " in r["prompt"] and "Assistant: " in r["prompt"] for r in rows[a].values())
        for a in rows}
    budgets = {a: sorted({str((r.get("provenance") or {}).get("retrieval_top_k"))
                          for r in rows[a].values()}) for a in rows}
    chars = {a: sum(len(r["prompt"]) for r in rows[a].values()) / len(rows[a]) for a in rows}
    run_receipts = {a: (runs_dir / ARM_RUNS[a] / "beam_run_receipt.json").is_file() for a in rows}

    def recorded(field: str) -> dict:
        return {a: all(field in (r.get("provenance") or {}) for r in rows[a].values())
                for a in rows}

    checks = {
        "prompt_matching": {
            "status": "partial",
            "observed": {"final_question_turn_identical_across_arms": turns_match,
                         "context_header_kind_by_arm": headers,
                         "recorded_inference_settings_identical": settings_match},
            "not_proven": "No prompt_sha256 or closed_book field, and no record of the system "
                          "prompt or chat template the server applied. Headers differ between "
                          "full and retrieved arms by design.",
        },
        "both_role_ingestion": {
            "status": "partial",
            "observed": {"prompts_containing_both_role_labels": both_roles},
            "not_proven": "No ingest_roles or indexed_role_counts: label presence in a prompt "
                          "does not show every turn of both roles was indexed.",
            "indexed_role_counts_recorded": recorded("indexed_role_counts"),
        },
        "matched_retrieval_budget": {
            "status": "partial",
            "observed": {"retrieval_top_k_by_arm": budgets, "mean_prompt_chars_by_arm": chars},
            "not_proven": "rag and trace record the same top_k, but no token budget or "
                          "retrieved-chunk count. full is unbudgeted, so comparisons with it "
                          "are not budget-matched.",
        },
        "dataset_sha256": {
            "status": "missing",
            "observed": {"dataset_sha256_recorded": recorded("dataset_sha256")},
            "not_proven": "No dataset digest was captured at run time; hashing today's file "
                          "would not prove what these runs read.",
        },
    }
    return {
        "beam_run_receipt_present": run_receipts,
        "checks": checks,
        "missing_receipt_fields": [
            "prompt_sha256", "closed_book", "system_prompt/chat_template", "ingest_roles",
            "indexed_role_counts", "retrieved_chunk_count", "retrieval_token_budget",
            "dataset_sha256", "beam_run_receipt.json"],
        "m12b_satisfied": False,
        "verdict": "Descriptive rescore only. M-12b needs a fresh prompt-matched run that "
                   "writes beam_run_receipt.json for every arm.",
    }


def build_receipt(runs_dir: Path) -> dict:
    arms = {arm: load_arm(runs_dir, arm, run_id) for arm, run_id in ARM_RUNS.items()}
    return {
        "schema": SCHEMA,
        "task": "M-12b / EVL-10",
        "inference_performed": False,
        "core_abilities": list(DISCRIMINATING_CORE_ABILITIES),
        "separate_abilities_list": list(SEPARATE_REPORT_ABILITIES),
        "arms": {a: arms[a]["report"] for a in arms},
        "paired_core_comparisons": {
            f"{x}_vs_{y}": {
                **paired_comparison(arms[x]["scores"], arms[y]["scores"]),
                "judge_by_arm": {
                    arm: {k: arms[arm]["report"][k] for k in JUDGE_COMPARISON_FIELDS}
                    for arm in (x, y)
                },
            }
            for x, y in COMPARISONS},
        "comparison_notes": "p-values are not corrected for the three comparisons. One reader, "
                            "one judge, one pass; judge-human agreement is not measured here.",
        "receipt_gap_audit": audit_receipts(runs_dir, arms),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    receipt = build_receipt(args.runs_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    for arm, r in receipt["arms"].items():
        print(arm, r["legacy_ten_ability_macro_mean"], r["five_ability_core_mean"])
    for name, c in receipt["paired_core_comparisons"].items():
        print(name, c["paired_mean_delta"], c["bootstrap_ci95"],
              c["conversation_cluster_bootstrap_ci95"], c["sign_test"]["p_two_sided"],
              c["mcnemar_exact"]["p_two_sided"])
    audit = receipt["receipt_gap_audit"]
    print(json.dumps({k: v["observed"] for k, v in audit["checks"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
