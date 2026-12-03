#!/usr/bin/env python3
"""Paired problem-level bootstrap for base/tuned checkpoints and two prompts.

Input JSON: {"rows": [{"id": "...", "base_a": [0,1], "base_b": [...],
"tuned_a": [...], "tuned_b": [...]}]}. Arrays are independent samples per
problem; their ordering is not assumed paired. The same problem indices are
resampled jointly across all cells. Results condition on observed samples.
"""
import argparse
import json
import math
import random
from statistics import NormalDist

CELLS = ("base_a", "base_b", "tuned_a", "tuned_b")


def pass_at_k(samples, k):
    n, c = len(samples), sum(samples)
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and every cell's sample count")
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 0.0)


def quantile(values, p):
    x = sorted(values)
    index = min(max(p, 0), 1) * (len(x) - 1)
    lo = int(index)
    return x[lo] + (x[min(lo + 1, len(x) - 1)] - x[lo]) * (index - lo)


def analyze(rows, k=1, resamples=2000, seed=42, confidence=0.95, method="bca"):
    if len(rows) < 2 or resamples < 2 or not 0 < confidence < 1:
        raise ValueError("need >=2 rows and resamples, and confidence in (0,1)")
    if method not in ("bca", "percentile"):
        raise ValueError("unknown interval method")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("rows require unique nonempty string ids")
    values = []
    for row in rows:
        cells = []
        for cell in CELLS:
            samples = row[cell]
            if not isinstance(samples, list) or not samples or any(type(x) not in (int, bool) or x not in (0, 1) for x in samples):
                raise ValueError("cells must be nonempty binary sample arrays")
            cells.append(pass_at_k(samples, k))
        values.append(cells)

    def metrics(indices):
        means = [sum(values[i][j] for i in indices) / len(indices) for j in range(4)]
        a, b, c, d = means
        return dict(zip(CELLS, means, strict=True)) | {
            "checkpoint_a": c - a, "checkpoint_b": d - b,
            "prompt_base": b - a, "prompt_tuned": d - c,
            "interaction": (d - b) - (c - a),
        }

    n = len(rows)
    point = metrics(range(n))
    rng = random.Random(seed)
    draws = [metrics([rng.randrange(n) for _ in range(n)]) for _ in range(resamples)]
    jack = [metrics([j for j in range(n) if j != i]) for i in range(n)]
    normal = NormalDist()
    alpha = (1 - confidence) / 2
    intervals = {}
    for name, estimate in point.items():
        samples = [draw[name] for draw in draws]
        probs = [alpha, 1 - alpha]
        used = method
        if method == "bca":
            # Midrank handles ties; clamp avoids infinite bias correction.
            fraction = (sum(x < estimate for x in samples) + 0.5 * sum(x == estimate for x in samples)) / resamples
            z0 = normal.inv_cdf(max(0.5 / resamples, min(1 - 0.5 / resamples, fraction)))
            js = [item[name] for item in jack]
            avg = sum(js) / n
            diffs = [avg - x for x in js]
            denom = 6 * sum(x * x for x in diffs) ** 1.5
            acceleration = sum(x ** 3 for x in diffs) / denom if denom else 0.0
            adjusted = []
            for p in probs:
                z = z0 + normal.inv_cdf(p)
                divisor = 1 - acceleration * z
                adjusted.append(normal.cdf(z0 + z / divisor) if divisor > 0 else None)
            if all(p is not None for p in adjusted):
                probs = adjusted
            else:
                used = "percentile_fallback"
        intervals[name] = {"estimate": estimate, "low": quantile(samples, probs[0]),
                           "high": quantile(samples, probs[1]), "method": used}
    # Expected discordant mass of two independent draws within each problem.
    decomposition = {}
    for label, left, right in (("checkpoint_a", 0, 2), ("checkpoint_b", 1, 3),
                                ("prompt_base", 0, 1), ("prompt_tuned", 2, 3)):
        gain = sum((1 - v[left]) * v[right] for v in values) / n
        loss = sum(v[left] * (1 - v[right]) for v in values) / n
        decomposition[label] = {"gain": gain, "loss": loss, "net": gain - loss}
    return {"n": n, "k": k, "seed": seed, "resamples": resamples,
            "confidence": confidence, "intervals": intervals, "discordant_mass": decomposition}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON input path")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--method", choices=("bca", "percentile"), default="bca")
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as source:
        rows = json.load(source)["rows"]
    print(json.dumps(analyze(rows, args.k, args.resamples, args.seed, args.confidence, args.method), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
