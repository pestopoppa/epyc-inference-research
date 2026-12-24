#!/usr/bin/env python3
"""Build a KnowLine counterfactual dataset from measured Eval Tower sidecars."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from colab_common import write_atomic
from extract_dm_transition_trajectories import ROLE_TO_TIER, window

TMP = Path("/mnt/raid0/llm/tmp")
T4 = Path("/mnt/raid0/llm/data/eval/t4_live_work_v1/t4_v1.2.jsonl")
MANIFEST = Path(__file__).resolve().parents[2] / "data/t4-live-work/t4_live_work_v1.2.manifest.json"
POOL = Path("/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/question_pool.jsonl")
PREFIX = "dm_counterfactual_v3_dropin"
ROLES = ("worker_fast", *ROLE_TO_TIER)
EDGES = ("pre_routing", "post_frontdoor", "post_specialist", "fast_worker_gate")
HOLDOUT_N = 60
THINKING = dict(zip((*ROLE_TO_TIER.values(), "uncertain"), ("none", "concise", "deep", "concise")))


@dataclass(frozen=True)
class Outcome:
    correct: bool
    cost_s: float
    answer: str = ""
    tokens: int | None = None
    attribution: str = "solo"

    def utility(self, lambda_time):
        return int(self.correct) - lambda_time * self.cost_s


def best_role(outcomes, lambda_time):
    return min(outcomes, key=lambda role: (
        -outcomes[role].utility(lambda_time), outcomes[role].cost_s, ROLES.index(role)
    ))


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def t4_split(tasks):
    """Match production assign_t4_split, including its per-archetype sorted order."""
    groups = defaultdict(list)
    for task in tasks:
        groups[task["archetype"]].append(task["task_id"])
    return {qid for ids in groups.values() for qid in sorted(ids)[::3]}


def load_t4(dataset, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    raw = dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["jsonl_sha256"]:
        raise ValueError("T4 release digest mismatch")
    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    index = {task["task_id"]: task for task in tasks}
    if not (len(index) == len(tasks) == manifest["n_tasks"]
            and index.keys() == set(manifest["task_ids"])):
        raise ValueError("T4 release QID mismatch")
    holdout = t4_split(tasks)
    if len(holdout) != HOLDOUT_N:
        raise ValueError(f"T4 release has {len(holdout)} holdout QIDs, expected {HOLDOUT_N}")
    return index, holdout


def sidecar(path, tier):
    batches = defaultdict(list)
    started = {}
    completed = {}
    for row in jsonl(path):
        label = row["label"]
        tier_label = label.partition(":")[0]
        if tier_label != f"T{tier}":
            continue
        batch = (label, row["eval_batch_id"])
        row_type = row["row_type"]
        if row_type == "batch_start":
            started[batch] = row["requested_n"]
        elif row_type == "batch_complete":
            if batch in completed or row["complete"] is not True:
                raise ValueError(f"Invalid completion marker for batch {batch} in {path}")
            completed[batch] = row
        elif row_type == "question_result":
            batches[batch].append(row)
    if not batches or batches.keys() != completed.keys() or started.keys() - completed.keys():
        raise ValueError(f"Incomplete or missing T{tier} batch in {path}")
    out = {}
    ambiguous = set()
    for batch, items in batches.items():
        marker = completed[batch]
        if not len(items) == marker["completed_n"] == marker.get("requested_n", len(items)) == started.get(
            batch, len(items)
        ):
            raise ValueError(f"Incomplete batch {batch} in {path}")
        for row in items:
            result = row["result"]
            qid = result["question_id"]
            if qid in out:
                ambiguous.add(qid)
            out[qid] = row
    return {qid: row for qid, row in out.items() if qid not in ambiguous}


def observation(row, attribution="solo"):
    result = row["result"]
    seconds = row["elapsed_s"]
    if type(result.get("correct")) is not bool or not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid scored outcome for {result['question_id']}")
    return Outcome(result["correct"], seconds, row.get("answer") or "",
                   result.get("tokens_generated"), attribution)


def get_role_rows(fast, frontdoor, stacks, holdout, allowed=None):
    """Return three-source pairs and the best observed result for each specialist."""
    def rank(outcome):
        return (outcome.correct, outcome.attribution == "stack_single_role", -outcome.cost_s)

    paired = {}
    for qid in sorted((fast.keys() & frontdoor.keys()) - holdout):
        if allowed is not None and qid not in allowed:
            raise ValueError(f"Unknown T4 QID {qid}")
        runs = [rows[qid] for rows in stacks if qid in rows]
        if not runs:
            continue
        outcomes = {}
        for role, row in (("worker_fast", fast[qid]), ("frontdoor", frontdoor[qid])):
            if row["result"]["route"] != role:
                raise ValueError(f"Unexpected solo route for {qid}: {row['result']['route']}")
            outcomes[role] = observation(row)
        for row in runs:
            result = row["result"]
            role = result.get("route")
            if role not in ("coder_escalation", "architect_general"):
                continue
            history = (result.get("details") or {}).get("role_history")
            if not history or history == [role]:
                attribution = "stack_single_role"
            elif isinstance(history, list) and len(history) >= 2 and history[-1] == role:
                attribution = "stack_escalated"
            else:
                continue
            candidate = observation(row, attribution)
            if role not in outcomes or rank(candidate) > rank(outcomes[role]):
                outcomes[role] = candidate
        paired[qid] = outcomes, observation(runs[0])
    return paired


def build_examples(qid, tier, features, outcomes, lambda_time):
    winner = best_role(outcomes, lambda_time)
    downstream = {role: outcome for role, outcome in outcomes.items() if role != "worker_fast"}
    route = best_role(downstream, lambda_time)
    route_tier = ROLE_TO_TIER[route] if downstream[route].correct else "uncertain"
    metadata = {"group_key": qid, "question_id": qid, "tier": tier, "oracle_role": winner,
                "role_attribution": {role: outcome.attribution for role, outcome in outcomes.items()}}

    def row(edge, labels, state, suffix=""):
        return {"edge": edge, "task_id": qid + suffix, "features": state,
                "labels": labels, "metadata": metadata}

    yield row("pre_routing", {"route_tier": route_tier, "thinking_tier": THINKING[route_tier]}, features)
    gate_yes = winner == "worker_fast" and outcomes[winner].correct
    yield row("fast_worker_gate", {"decision": "yes" if gate_yes else "no"}, features)
    for role, outcome in downstream.items():
        if not outcome.answer or outcome.answer.startswith("[ERROR:"):
            continue
        state = {"request": features["request"], "candidate_answer": window(outcome.answer, 400),
                 "answer_chars": len(outcome.answer)}
        if role == "frontdoor":
            yield row("post_frontdoor", {"decision": "accept" if outcome.correct else "escalate"},
                      {**state, "tokens_generated": outcome.tokens})
        else:
            yield row("post_specialist",
                      {"decision": "finalize" if outcome.correct else "reinvestigate"},
                      {**state, "specialist": role}, f":{role}")


def split_qids(strata, seed=42):
    """Allocate the rounded 15% validation quota by largest remainder."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for qid, stratum in sorted(strata.items()):
        buckets[stratum].append(qid)
    quotas = {key: len(ids) * 15 // 100 for key, ids in buckets.items()}
    extra = round(len(strata) * 0.15) - sum(quotas.values())
    ranked = sorted(buckets, key=lambda key: (-(len(buckets[key]) * 15 % 100), key))
    for key in ranked[:extra]:
        quotas[key] += 1
    val = set()
    for key, ids in sorted(buckets.items()):
        rng.shuffle(ids)
        val.update(ids[:quotas[key]])
    return {"train": strata.keys() - val, "val": val}


def audit_splits(data, holdout):
    qids = {split: {row["metadata"]["question_id"] for row in rows} for split, rows in data.items()}
    if qids["train"] & qids["val"]:
        raise ValueError("Train and val share QIDs")
    overlap = len((qids["train"] | qids["val"]) & holdout)
    if overlap:
        raise ValueError(f"T4 holdout leak: {overlap} QIDs")
    return overlap


def oracle_metrics(groups, lambda_time):
    def stats(outcomes):
        n = len(outcomes)
        return {"n": n, "accuracy": sum(o.correct for o in outcomes) / n if n else None,
                "cost_s": sum(o.cost_s for o in outcomes) / n if n else None,
                "utility": sum(o.utility(lambda_time) for o in outcomes) / n if n else None}

    return {
        "paired_qids": len(groups),
        "four_way_qids": sum(len(roles) == len(ROLES) for roles, _ in groups),
        "role_coverage": Counter(len(roles) for roles, _ in groups),
        "specialist_attribution": Counter(o.attribution for roles, _ in groups for o in roles.values()
                                          if o.attribution != "solo"),
        "oracle": stats([roles[best_role(roles, lambda_time)] for roles, _ in groups]),
        "four_way_oracle": stats([roles[best_role(roles, lambda_time)]
                                  for roles, _ in groups if len(roles) == len(ROLES)]),
        "latest_stack": stats([stack for _, stack in groups]),
        "roles": {role: stats([roles[role] for roles, _ in groups if role in roles]) for role in ROLES},
    }


def extract(args):
    t4, holdout = load_t4(args.t4_dataset, args.t4_manifest)
    trials = {
        1: (1929, 1894),
        2: (1928, 1927, 1907, 1896, 1880),
        3: (1926, 1924, 1901, 1877, 1871, 1829),
        4: (1925, 1923, 1922),
    }
    specs = {tier: tuple(f"eval_tower_trials/trial_{trial}/question_results.jsonl" for trial in ids)
             for tier, ids in trials.items()}
    specs[4] += ("t4v12_baseline_sidecar/question_results.T4-all.jsonl",)
    groups = {}
    for tier, paths in specs.items():
        def solo(model, run):
            files = sorted((args.input_dir / f"{model}_solo_battery_20261223/{run}/t{tier}").glob(
                "question_results*.jsonl"
            ))
            if len(files) != 1:
                raise ValueError(f"Expected one T{tier} solo sidecar for {model}, found {files}")
            return sidecar(files[0], tier)

        groups[tier] = get_role_rows(
            solo("lfm25", "run-vl4ediz3"), solo("qwen4", "run-vhcc3pe9"),
            [sidecar(args.input_dir / path, tier) for path in paths], holdout,
            allowed=set(t4) if tier == 4 else None,
        )

    wanted = set().union(*(groups[tier].keys() for tier in (1, 2, 3)))
    prompts = {item["id"]: item for item in jsonl(args.prompt_pool) if item.get("id") in wanted}
    examples, strata, emitted_pairs = {}, {}, {}
    missing = Counter()
    for tier, pairs in groups.items():
        for qid, (roles, stack) in pairs.items():
            task = (t4 if tier == 4 else prompts).get(qid)
            if task is None or not task.get("prompt"):
                missing[tier] += 1
                continue
            prompt, context = task["prompt"], task.get("context")
            if context is not None and not isinstance(context, str):
                context = json.dumps(context, ensure_ascii=False, sort_keys=True)
            features = {"request": window(prompt, 800), "context": window(context or "", 200)}
            if qid in examples:
                continue  # Keep the first tier for repeated canonical QIDs.
            examples[qid] = list(build_examples(qid, tier, features, roles, args.lambda_time))
            strata[qid] = (tier, best_role(roles, args.lambda_time))
            emitted_pairs[qid] = (roles, stack)

    splits = split_qids(strata)
    data = {split: [{**row, "split": split} for qid in sorted(ids) for row in examples[qid]]
            for split, ids in splits.items()}
    overlap = audit_splits(data, holdout)
    if any({row["edge"] for row in rows} != set(EDGES) for rows in data.values()):
        raise ValueError("At least one split lacks a required edge")
    all_rows = data["train"] + data["val"]
    summary = {
        "t4_holdout_overlap": overlap, "t4_holdout_qids": sorted(holdout),
        "t4_manifest": str(args.t4_manifest), "stack_sidecars_newest_first": specs,
        "lambda_time": args.lambda_time, "seed": 42,
        "qid_counts": {split: len(ids) for split, ids in splits.items()},
        "edge_counts_by_split": {split: Counter(row["edge"] for row in rows)
                                 for split, rows in data.items()},
        "emitted_counterfactual": oracle_metrics(list(emitted_pairs.values()), args.lambda_time),
        "qid_counts_by_tier": Counter(tier for tier, _ in strata.values()),
        "missing_prompts_by_tier": missing,
        "edge_counts": Counter(row["edge"] for row in all_rows),
        "oracle_role_labels": Counter(role for _, role in strata.values()),
        "label_distributions": {
            edge: {key: Counter(row["labels"][key] for row in all_rows if row["edge"] == edge)
                   for key in next(row["labels"] for row in all_rows if row["edge"] == edge)}
            for edge in EDGES
        },
        "paired_counterfactual": {
            tier: oracle_metrics(list(pairs.values()), args.lambda_time) for tier, pairs in groups.items()
        },
        "sha256": {},
    }
    for split, rows in data.items():
        name = f"{PREFIX}_{split}.jsonl"
        raw = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()
        write_atomic(args.output_dir / name, raw)
        summary["sha256"][name] = hashlib.sha256(raw).hexdigest()
    write_atomic(args.output_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True).encode())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-time", type=float, default=0.002)
    parser.add_argument("--input-dir", type=Path, default=TMP)
    parser.add_argument("--output-dir", type=Path, default=TMP / "dm_lora_v3_counterfactual")
    parser.add_argument("--prompt-pool", type=Path, default=POOL)
    parser.add_argument("--t4-dataset", type=Path, default=T4)
    parser.add_argument("--t4-manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if not math.isfinite(args.lambda_time) or args.lambda_time < 0:
        parser.error("--lambda-time must be finite and nonnegative")
    print(json.dumps(extract(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
