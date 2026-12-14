#!/usr/bin/env python3
"""Offline checkpoint screen; token identities are integer segments, not model tokens.

Each request restores its deepest matching checkpoint and prefills the remainder.
Checkpoint insertion is at request end; first-user is an explicit shared boundary.
Geometric pruning removes the older member of the closest violating pair, then
applies the same rule to the closest pair when K forces further eviction.
A coupled eviction also discards dependent descendant checkpoints (KV tails).
This deliberately simplified prefix-tree model is not a llama-server replay.
"""

import argparse
import json
from pathlib import Path

BUDGETS = (2, 4, 8, 16)
POLICIES = ("lru", "lru_firstuser", "geometric", "geometric_firstuser_coupled")


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def simulate(requests, firstuser, k, policy):
    if k < 1 or policy not in POLICIES:
        raise ValueError("invalid budget or policy")
    checkpoints = {}  # prefix -> last access epoch
    total = 0
    pinned = policy in ("lru_firstuser", "geometric_firstuser_coupled")
    geometric = policy.startswith("geometric")
    coupled = policy.endswith("coupled")
    for epoch, request in enumerate(requests):
        matches = [p for p in checkpoints if request[:len(p)] == p]
        best = max(matches, key=len, default=())
        total += len(request) - len(best)
        if best:
            checkpoints[best] = epoch
        if request[:len(firstuser)] == firstuser:
            checkpoints.setdefault(firstuser, epoch)
        checkpoints[request] = epoch
        while len(checkpoints) > k:
            eligible = [p for p in checkpoints if not (pinned and p == firstuser)]
            if geometric:
                # Compare positions on the currently requested branch. Off-branch
                # checkpoints use LRU because positions there are incomparable.
                branch = sorted((p for p in checkpoints if request[:len(p)] == p), key=len)
                pairs = [(q, p) for q, p in zip(branch, branch[1:]) if q in eligible]
                violating = [(q, p) for q, p in pairs
                             if 2 * (len(p) - len(q)) < len(request) - len(p)]
                choices = violating or pairs
                victim = (min(choices, key=lambda pair: (len(pair[1]) - len(pair[0]), len(pair[0])))[0]
                          if choices else min(eligible, key=checkpoints.get))
            else:
                victim = min(eligible, key=checkpoints.get)
            del checkpoints[victim]
            if coupled:
                for descendant in list(checkpoints):
                    if len(descendant) > len(victim) and descendant[:len(victim)] == victim:
                        del checkpoints[descendant]
    return total


def segment(start, length):
    return tuple(range(start, start + length))


def workloads():
    first = segment(0, 1024)
    workloads = {}
    # Archived measured prompt/cache lengths; the artifact contains no token IDs
    # or edit positions, so identity and unreported common prefixes are assumptions.
    a1 = first + segment(10000, 3128 - len(first))
    a2 = a1[:2600] + segment(20000, 3201 - 2600)
    a3 = a2[:2685] + segment(30000, 3282 - 2685)
    a4 = a3[:2766] + segment(40000, 3378 - 2766)
    workloads["archived_kpf_lengths_inferred_prefixes"] = [a1, a2, a3, a4]
    # Deterministic stress: tool loops, edits within turns, sibling branches,
    # and compaction rewriting history after the first-user boundary.
    current = first
    sequence = [first]
    for i in range(48):
        current += segment(100000 + i * 2000, (96, 512, 220, 768)[i % 4])
        sequence.append(current)
        if i % 6 == 5:
            cut = max(len(first), len(current) - 1500)
            sequence.append(current[:cut] + segment(300000 + i * 1000, 350))
            sequence.append(current)
        if i in (15, 31):
            current = first + segment(500000 + i * 1000, 700)
            sequence.append(current)
    workloads["synthetic_agentic_stress"] = sequence
    return first, workloads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, cases = workloads()
    results = {}
    for name, requests in cases.items():
        results[name] = {}
        for k in BUDGETS:
            totals = {p: simulate(requests, first, k, p) for p in POLICIES}
            baseline = totals["lru_firstuser"]
            results[name][str(k)] = {p: {"re_prefill_tokens": n,
                                      "reduction_vs_lru_firstuser_pct": 100 * (baseline - n) / baseline}
                                    for p, n in totals.items()}
            results[name][str(k)]["verdict"] = (
                "GO" if results[name][str(k)]["geometric_firstuser_coupled"]["reduction_vs_lru_firstuser_pct"] >= 15 else "DROP")
    receipt = {"schema": "kpf_ckpt_geometric_sim.v1", "results": results,
               "source": "data/c26-campaign-20261130/KPF-HYBRID-PREFIX-REPLAY-CPU-Q38FN.json baseline A turns",
               "limitations": "Archived lengths measured; token identities, first-user boundary, A2 edit and A4 prefix inferred. Synthetic stress is not production frequency. Coupled tail eviction modeled as descendant invalidation, no byte budget or latency. Verdict is per workload and K."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
