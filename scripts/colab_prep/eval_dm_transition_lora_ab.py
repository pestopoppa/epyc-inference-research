#!/usr/bin/env python3
"""Paired per-transition versus multitask LoRA decision gate."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

EDGES = ("ingress", "post_frontdoor", "phase_a", "post_specialist")
FIELDS = ("task_id", "edge", "y_true", "y_pred", "thinking_true", "thinking_pred",
          "thinking_probs", "latency_ms")


def load(path):
    rows = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            row = dict(row)
            main = "route_tier" if row.get("edge") == "ingress" else "decision"
            row.setdefault("y_true", row.get("gold", row.get(f"{main}_gold")))
            row.setdefault("y_pred", row.get("pred", row.get(f"{main}_pred")))
            row.setdefault("thinking_true", row.get("thinking_gold"))
            row.setdefault("thinking_pred", None)
            row.setdefault("thinking_probs", None)
        if not isinstance(row, dict) or any(k not in row for k in FIELDS):
            raise ValueError(f"{path}:{number}: missing prediction fields")
        key = (row["edge"], row["task_id"], row["split"]) if "split" in row else (row["edge"], row["task_id"])
        if row["edge"] not in EDGES or not isinstance(row["task_id"], str) or not row["task_id"]:
            raise ValueError(f"{path}:{number}: invalid edge or task_id")
        if key in rows:
            raise ValueError(f"{path}:{number}: duplicate edge/task_id")
        if any(not isinstance(row[k], str) or not row[k] for k in
               ("y_true", "y_pred")):
            raise ValueError(f"{path}:{number}: labels must be nonempty strings")
        if any(value is not None and (not isinstance(value, str) or not value)
               for value in (row["thinking_true"], row["thinking_pred"])):
            raise ValueError(f"{path}:{number}: invalid thinking labels")
        if (row["thinking_true"] is None) != (row["thinking_pred"] is None):
            raise ValueError(f"{path}:{number}: incomplete thinking labels")
        latency = row["latency_ms"]
        if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{path}:{number}: invalid latency")
        probs = row["thinking_probs"]
        if probs is not None and (not isinstance(probs, dict) or not probs or row["thinking_pred"] not in probs
                or any(not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or not 0 <= v <= 1 for k, v in probs.items())
                or not math.isclose(sum(probs.values()), 1, abs_tol=1e-6)):
            raise ValueError(f"{path}:{number}: invalid thinking_probs")
        if probs is not None and probs[row["thinking_pred"]] != max(probs.values()):
            raise ValueError(f"{path}:{number}: thinking_pred must be a maximum-probability tier")
        rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no predictions")
    return rows


def macro_f1(rows, labels=None):
    labels = labels or sorted({r["y_true"] for r in rows} | {r["y_pred"] for r in rows})
    scores = []
    for label in labels:
        tp = sum(r["y_true"] == label and r["y_pred"] == label for r in rows)
        fp = sum(r["y_true"] != label and r["y_pred"] == label for r in rows)
        fn = sum(r["y_true"] == label and r["y_pred"] != label for r in rows)
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def percentile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def metrics(rows, labels):
    thinking = [r for r in rows if r["thinking_true"] is not None]
    correct = [r["thinking_true"] == r["thinking_pred"] for r in thinking]
    bins = [[] for _ in range(10)]
    calibrated = [(row, hit) for row, hit in zip(thinking, correct) if row["thinking_probs"] is not None]
    for row, hit in calibrated:
        confidence = row["thinking_probs"][row["thinking_pred"]]
        bins[min(int(confidence * 10), 9)].append((confidence, hit))
    ece = sum(abs(sum(c for c, _ in b) / len(b) - sum(hit for _, hit in b) / len(b))
              * len(b) / len(calibrated) for b in bins if b) if calibrated else None
    return {"macro_f1": macro_f1(rows, labels), "thinking_tier_accuracy": sum(correct) / len(correct) if correct else None,
            "thinking_tier_ece": ece, "p95_latency_ms": percentile([r["latency_ms"] for r in rows], .95)}


def compare(baseline, treatment, seed=42, bootstrap_samples=2000, min_n=50):
    if min_n < 1 or bootstrap_samples < 1:
        raise ValueError("min_n and bootstrap_samples must be positive")
    if set(baseline) != set(treatment):
        raise ValueError("paired task_id/edge alignment mismatch")
    keys = sorted(baseline)
    for key in keys:
        if any(baseline[key][field] != treatment[key][field] for field in ("y_true", "thinking_true")):
            raise ValueError(f"paired ground truth mismatch: {key}")
    rng = random.Random(seed)
    def group(group_keys):
        a, b = [baseline[k] for k in group_keys], [treatment[k] for k in group_keys]
        labels = sorted({r[k] for r in a + b for k in ("y_true", "y_pred")})
        am, bm = metrics(a, labels), metrics(b, labels)
        deltas = []
        for _ in range(bootstrap_samples):
            indices = [rng.randrange(len(a)) for _ in a]
            deltas.append(100 * (macro_f1([b[i] for i in indices], labels)
                                 - macro_f1([a[i] for i in indices], labels)))
        return {"n_paired": len(a), "baseline": am, "treatment": bm,
                "delta_macro_f1_pp": 100 * (bm["macro_f1"] - am["macro_f1"]),
                "delta_macro_f1_pp_ci95": [percentile(deltas, .025), percentile(deltas, .975)],
                "delta_p95_latency_ms": bm["p95_latency_ms"] - am["p95_latency_ms"]}
    overall = group(keys)
    per_edge = {edge: group([k for k in keys if k[0] == edge]) for edge in EDGES if any(k[0] == edge for k in keys)}
    min_paired = min((per_edge[e]["n_paired"] if e in per_edge else 0) for e in EDGES)
    failures = []
    if overall["delta_macro_f1_pp"] < 2.0:
        failures.append(f"delta_macro_f1_pp {overall['delta_macro_f1_pp']:.6f} < 2.0")
    if overall["delta_p95_latency_ms"] > 5.0:
        failures.append(f"delta_p95_latency_ms {overall['delta_p95_latency_ms']:.6f} > 5.0")
    if min_paired < min_n:
        failures.append(f"min_n_paired {min_paired} < {min_n}")
    return {"overall": overall, "per_edge": per_edge, "min_n_paired": min_paired,
            "verdict": "STOP_PREFER_MULTITASK_LORA" if failures else "GO_PER_TRANSITION",
            "failing_gate_reasons": failures, "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--treatment", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args(argv)
    result = compare(load(args.baseline), load(args.treatment), args.seed, args.bootstrap_samples, args.min_n)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
