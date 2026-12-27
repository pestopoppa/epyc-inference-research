#!/usr/bin/env python3
"""Build the DM-LoRA v4 counterfactual dataset from four measured v14 solo sidecars.

Roles: worker_fast (LFM2.5), frontdoor (Qwen4), coder_escalation (Qwen3.8-27B) and
architect_general (DS41F-1214 stratified 1/3, merged T1+T2 / T3+T4 / optional retry overlay,
with v3 architect outcomes carried forward for QIDs outside the DS41F subset). The audited
EK-FAC top-16 manifest is applied strictly and splits are cluster-disjoint (fail closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from colab_common import write_atomic
from extract_dm_counterfactual_v3 import (
    EDGES, POOL, T4, MANIFEST, TMP, Outcome, best_role, build_examples, jsonl,
    load_t4, observation, oracle_metrics, sidecar, split_qids,
)
from extract_dm_transition_trajectories import window

PREFIX = "dm_counterfactual_v4_dropin"
EKFAC_MANIFEST = (Path(__file__).resolve().parents[2]
                  / "data/s4-colab-wave7-t2-knowline/ekfac_top16_dm_lora_v4_prune_manifest.json")
V3_ARCHITECT_COST_S = 145.38185522748816  # v3 summary roles.architect_general.cost_s (imputed)
DOWNWEIGHT = 0.5
PRUNE, REVIEW, KEEP = "PRUNE_EXTREME_OUTLIER", "REVIEW_OR_DOWNWEIGHT", "KEEP_HARD_VALID"
SOLO_ROLES = {"worker_fast": "lfm25", "frontdoor": "qwen4", "coder_escalation": "qwen38",
              "architect_general": "ds41f"}


def is_error(row, role):
    result = row.get("result") or {}
    answer = row.get("answer") or ""
    return (result.get("route") != role or type(result.get("correct")) is not bool
            or answer.startswith("[ERROR:") or not isinstance(row.get("elapsed_s"), (int, float)))


def tier_files(root, tier):
    return sorted(root.rglob(f"t{tier}/question_results*.jsonl"))


def load_solo(root, tiers=(1, 2, 3, 4)):
    """{qid: (tier, row)} from strict, completion-marked sidecars under ``root``."""
    out = {}
    for tier in tiers:
        for path in tier_files(root, tier):
            for qid, row in sidecar(path, tier).items():
                out.setdefault(qid, (tier, row))
    return out


def load_overlay(root):
    """Lenient reader for retry dirs: any question_result rows, tier taken from the label."""
    out = {}
    for path in sorted(root.rglob("question_results*.jsonl")):
        for row in jsonl(path):
            if row.get("row_type") != "question_result":
                continue
            match = re.match(r"T(\d)", row.get("label", ""))
            if match:
                out[row["result"]["question_id"]] = (int(match.group(1)), row)
    return out


def merge_layers(layers, role):
    """Later layers replace earlier ones, but an error row never replaces a clean one."""
    merged, replaced = {}, 0
    for layer in layers:
        for qid, (tier, row) in layer.items():
            old = merged.get(qid)
            if old is None or not is_error(row, role):
                replaced += old is not None
                merged[qid] = (tier, row)
    return merged, replaced


def load_v3(v3_dir):
    """Per-QID carry-forward: thinking labels and architect outcomes from v3 drop-in rows."""
    carry = defaultdict(dict)
    if v3_dir is None:
        return carry
    for split in ("train", "val"):
        path = v3_dir / f"dm_counterfactual_v3_dropin_{split}.jsonl"
        if not path.exists():
            continue
        for row in jsonl(path):
            qid = row["metadata"]["question_id"]
            if row["edge"] == "pre_routing":
                carry[qid]["route_tier"] = row["labels"]["route_tier"]
                carry[qid]["thinking_tier"] = row["labels"]["thinking_tier"]
            elif row["edge"] == "post_specialist" and row["task_id"].endswith(":architect_general"):
                carry[qid]["architect"] = Outcome(
                    row["labels"]["decision"] == "finalize", V3_ARCHITECT_COST_S,
                    row["features"]["candidate_answer"], None, "v3_carry_forward")
    return carry


def cluster_of(task_id):
    return task_id.split(":")[0]


def load_ekfac(path):
    manifest = json.loads(path.read_text())
    rows = manifest["audited_rows"]
    prune = {(r["task_id"], r["edge"]) for r in rows if r["disposition"] == PRUNE}
    listed = {(k["task_id"], k["edge"]) for k in manifest["prune_keys"]}
    for task_id, edge in listed:
        if not (isinstance(task_id, str) and task_id == task_id.strip() and task_id
                and isinstance(edge, str) and edge == edge.strip() and edge):
            raise ValueError("EK-FAC prune key must be non-empty trimmed strings")
    if prune != listed or len(listed) != len(manifest["prune_keys"]):
        raise ValueError("EK-FAC prune_keys disagree with PRUNE dispositions")
    dispositions = {(r["task_id"], r["edge"]): r["disposition"] for r in rows}
    return listed, dispositions


def apply_ekfac(rows, prune, dispositions):
    kept, counts = [], Counter()
    for row in rows:
        key = (row["task_id"], row["edge"])
        if key in prune:
            counts["dropped"] += 1
            continue
        disposition = dispositions.get(key)
        if disposition == REVIEW:
            row["metadata"] = {**row["metadata"], "ekfac_disposition": REVIEW,
                               "sample_weight": DOWNWEIGHT}
            counts["downweighted"] += 1
        elif disposition == KEEP:
            row["metadata"] = {**row["metadata"], "ekfac_disposition": KEEP}
            counts["kept_hard_valid"] += 1
        kept.append(row)
    missing = prune - {(r["task_id"], r["edge"]) for r in rows}
    return kept, counts, sorted(missing)


def split_clusters(rows_by_qid, strata, seed=42):
    """Cluster-level split: all QIDs sharing a task_id stem land in the same split."""
    clusters = defaultdict(list)
    for qid in rows_by_qid:
        clusters[cluster_of(qid)].append(qid)
    cluster_strata = {c: strata[sorted(q)[0]] for c, q in clusters.items()}
    split = split_qids(cluster_strata, seed)
    data = {name: [{**row, "split": name} for c in sorted(cs) for qid in sorted(clusters[c])
                   for row in rows_by_qid[qid]] for name, cs in split.items()}
    return data, split


def audit_clusters(data, holdout):
    clusters = {s: {cluster_of(r["task_id"]) for r in rows} for s, rows in data.items()}
    if not clusters["train"].isdisjoint(clusters["val"]):
        raise ValueError(f"Cluster leakage: {sorted(clusters['train'] & clusters['val'])[:5]}")
    qids = {s: {r["metadata"]["question_id"] for r in rows} for s, rows in data.items()}
    if qids["train"] & qids["val"]:
        raise ValueError("Train and val share QIDs")
    if (qids["train"] | qids["val"]) & holdout:
        raise ValueError("T4 holdout leak")


def extract(args):
    t4, holdout = load_t4(args.t4_dataset, args.t4_manifest)
    solo = {role: load_solo(args.solo_dirs[role]) for role in ("worker_fast", "frontdoor",
                                                                 "coder_escalation")}
    layers = [load_solo(args.ds41f_dirs[0]), load_solo(args.ds41f_dirs[1], (3, 4))]
    if args.ds41f_retry_dir:
        layers.append(load_overlay(args.ds41f_retry_dir))
    architect, replaced = merge_layers(layers, "architect_general")
    # T3/T4 dir supersedes the first (infra-failed) pass; clean first-pass rows only fill gaps.
    carry = load_v3(args.v3_dir)
    wanted = set.intersection(*(set(s) for s in solo.values()))
    prompts = {i["id"]: i for i in jsonl(args.prompt_pool) if i.get("id") in wanted}
    prune, dispositions = load_ekfac(args.ekfac_manifest)

    examples, strata, pairs = {}, {}, {}
    dropped, source = Counter(), Counter()
    thinking = Counter()
    for qid in sorted(wanted):
        tier = solo["worker_fast"][qid][0]
        if qid in holdout:
            dropped["t4_holdout"] += 1
            continue
        task = (t4 if tier == 4 else prompts).get(qid)
        if task is None or not task.get("prompt"):
            dropped["missing_prompt"] += 1
            continue
        if any(is_error(solo[role][qid][1], role) for role in solo):
            dropped["solo_error"] += 1
            continue
        outcomes = {role: observation(solo[role][qid][1]) for role in solo}
        if qid in architect and not is_error(architect[qid][1], "architect_general"):
            outcomes["architect_general"] = observation(architect[qid][1])
            source["ds41f_solo"] += 1
        elif "architect" in carry.get(qid, {}):
            outcomes["architect_general"] = carry[qid]["architect"]
            source["v3_carry_forward"] += 1
        else:
            source["no_architect"] += 1
        context = task.get("context")
        if context is not None and not isinstance(context, str):
            context = json.dumps(context, ensure_ascii=False, sort_keys=True)
        features = {"request": window(task["prompt"], 800), "context": window(context or "", 200)}
        rows = list(build_examples(qid, tier, features, outcomes, args.lambda_time))
        v3 = carry.get(qid, {})
        for row in rows:
            if row["edge"] == "pre_routing" and "thinking_tier" in v3:
                if v3.get("route_tier") == row["labels"]["route_tier"]:
                    row["labels"]["thinking_tier"] = v3["thinking_tier"]
                    thinking["v3_carried"] += 1
                else:
                    thinking["route_mismatch_kept_derived"] += 1
        examples[qid] = rows
        strata[qid] = (tier, best_role(outcomes, args.lambda_time))
        pairs[qid] = (outcomes, observation(solo["frontdoor"][qid][1]))

    flat = [row for rows in examples.values() for row in rows]
    survivors, ekfac_counts, missing_prune = apply_ekfac(flat, prune, dispositions)
    by_qid = defaultdict(list)
    for row in survivors:
        by_qid[row["metadata"]["question_id"]].append(row)
    data, split = split_clusters(by_qid, strata)
    audit_clusters(data, holdout)
    if any({r["edge"] for r in rows} != set(EDGES) for rows in data.values()):
        raise ValueError("At least one split lacks a required edge")
    all_rows = data["train"] + data["val"]
    summary = {
        "prefix": PREFIX, "lambda_time": args.lambda_time, "seed": 42,
        "ekfac_manifest": str(args.ekfac_manifest),
        "ekfac": {"dropped": ekfac_counts["dropped"], "downweighted": ekfac_counts["downweighted"],
                  "kept_hard_valid": ekfac_counts["kept_hard_valid"], "sample_weight": DOWNWEIGHT,
                  "prune_keys": sorted(map(list, prune)), "prune_keys_not_found": missing_prune},
        "architect_source": dict(source), "ds41f_overlay_replacements": replaced,
        "ds41f_merged_qids": len(architect), "thinking_tier": dict(thinking),
        "dropped_qids": dict(dropped), "t4_holdout_qids": sorted(holdout),
        "qid_counts": {s: len({r["metadata"]["question_id"] for r in rows}) for s, rows in data.items()},
        "cluster_counts": {s: len(c) for s, c in split.items()},
        "cluster_leakage": 0,
        "edge_counts_by_split": {s: Counter(r["edge"] for r in rows) for s, rows in data.items()},
        "edge_counts": Counter(r["edge"] for r in all_rows),
        "emitted_counterfactual": oracle_metrics(
            [pairs[q] for q in by_qid], args.lambda_time),
        "sha256": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        fname = f"{PREFIX}_{name}.jsonl"
        raw = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode()
        write_atomic(args.output_dir / fname, raw)
        summary["sha256"][fname] = hashlib.sha256(raw).hexdigest()
    sraw = json.dumps(summary, indent=2, sort_keys=True).encode()
    write_atomic(args.output_dir / "summary.json", sraw)
    sums = {**summary["sha256"], "summary.json": hashlib.sha256(sraw).hexdigest()}
    write_atomic(args.output_dir / "SHA256SUMS",
                 "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())).encode())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lambda-time", type=float, default=0.002)
    p.add_argument("--output-dir", type=Path, default=TMP / "dm_lora_v4_counterfactual")
    p.add_argument("--prompt-pool", type=Path, default=POOL)
    p.add_argument("--t4-dataset", type=Path, default=T4)
    p.add_argument("--t4-manifest", type=Path, default=MANIFEST)
    p.add_argument("--ekfac-manifest", type=Path, default=EKFAC_MANIFEST)
    p.add_argument("--v3-dir", type=Path, default=TMP / "dm_lora_v3_counterfactual")
    p.add_argument("--lfm25-dir", type=Path, default=TMP / "lfm25_solo_battery_20261223")
    p.add_argument("--qwen4-dir", type=Path, default=TMP / "qwen4_solo_battery_20261223")
    p.add_argument("--qwen38-dir", type=Path, default=TMP / "solo_battery_sidecars/qwen38_27b_20261226")
    p.add_argument("--ds41f-t1t2-dir", type=Path,
                   default=TMP / "solo_battery_sidecars/ds41f_strat1of3_20261226")
    p.add_argument("--ds41f-t3t4-dir", type=Path,
                   default=TMP / "solo_battery_sidecars/ds41f_strat1of3_t3t4_20261227")
    p.add_argument("--ds41f-retry-dir", type=Path, default=None)
    args = p.parse_args()
    if not math.isfinite(args.lambda_time) or args.lambda_time < 0:
        p.error("--lambda-time must be finite and nonnegative")
    args.solo_dirs = {"worker_fast": args.lfm25_dir, "frontdoor": args.qwen4_dir,
                      "coder_escalation": args.qwen38_dir}
    args.ds41f_dirs = (args.ds41f_t1t2_dir, args.ds41f_t3t4_dir)
    print(json.dumps(extract(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
