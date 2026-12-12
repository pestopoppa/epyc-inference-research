#!/usr/bin/env python3
"""Clean-room weight-proxy mixed precision allocator; no activation calibration."""
import argparse
import json
import math
import re
from functools import reduce
from pathlib import Path

import gguf
import numpy as np


def metrics(ref, candidate):
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(candidate, dtype=np.float64).ravel()
    saliency = np.abs(a) ** 1.5
    error = np.sum(saliency * (a - b) ** 2) / max(np.sum(saliency * a * a), 1e-30)
    x, y = a / 10, b / 10
    x, y = x - x.max(), y - y.max()
    p, q = np.exp(x), np.exp(y)
    p, q = p / p.sum(), q / q.sum()
    kl = np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))))
    cosine = 1 - np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)
    return np.array([error, max(0.0, kl), max(0.0, cosine)])


def composite(deltas):
    values = np.maximum(np.asarray(deltas, dtype=float), 0)
    scale = np.max(values, axis=0)
    return (values / np.where(scale > 0, scale, 1)) @ np.array([0.6, 0.1, 0.3])


def knapsack(costs, values, budget):
    """Solve 0/1 allocation exactly using integer costs."""
    if not costs:
        return []
    unit = reduce(math.gcd, costs)
    capacity = budget // unit
    states = {0: (0.0, ())}
    for i, (cost, value) in enumerate(zip(costs, values, strict=True)):
        updated = dict(states)
        for used, (score, selected) in states.items():
            new = used + cost // unit
            if new <= capacity and (new not in updated or score + value > updated[new][0]):
                updated[new] = (score + value, selected + (i,))
        states = updated
    return list(max(states.values(), key=lambda x: x[0])[1])


def manifest_line(name, kind):
    return f"^{re.escape(name)}$={kind.lower()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--q4", required=True)
    parser.add_argument("--q8", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    readers = [gguf.GGUFReader(p) for p in (args.source, args.q4, args.q8)]
    maps = [{t.name: t for t in r.tensors} for r in readers]
    rows = []
    for t in readers[0].tensors:
        if len(t.shape) != 2 or not t.name.endswith(".weight"):
            continue
        tensors = [m[t.name] for m in maps]
        if tensors[1].tensor_type.name != "Q4_K" or tensors[2].tensor_type.name != "Q8_0":
            raise ValueError(f"unsupported candidate types: {t.name}")
        indices = np.linspace(0, t.data.shape[0] - 1, min(32, t.data.shape[0]), dtype=int)
        arrays = [gguf.dequantize(x.data[indices], x.tensor_type) for x in tensors]
        m4, m8 = metrics(arrays[0], arrays[1]), metrics(arrays[0], arrays[2])
        rows.append(dict(name=t.name, q4_bytes=tensors[1].n_bytes, q8_bytes=tensors[2].n_bytes,
                         q4_metrics=m4.tolist(), q8_metrics=m8.tolist(), delta=(m4 - m8).tolist()))
    scores = composite([r["delta"] for r in rows])
    base = sum(r["q4_bytes"] for r in rows)
    costs = [r["q8_bytes"] - r["q4_bytes"] for r in rows]
    budget = sum(costs) // 2
    chosen = set(knapsack(costs, scores.tolist(), budget))
    for i, row in enumerate(rows):
        row["score"] = float(scores[i])
        row["type"] = "Q8_0" if i in chosen else "Q4_K"
    Path(args.manifest).write_text("\n".join(manifest_line(r["name"], r["type"]) for r in rows) + "\n")
    report = dict(method="sampled weight-value proxy; no activation calibration; not model-output KL",
                  tensor_payload_bytes=dict(q4=base, q8=base + sum(costs),
                      heuristic_fc_q8=base + sum(costs[i] for i, r in enumerate(rows) if r["name"] == "fc.weight"),
                      mixed=base + sum(costs[i] for i in chosen), budget=base + budget), tensors=rows)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
