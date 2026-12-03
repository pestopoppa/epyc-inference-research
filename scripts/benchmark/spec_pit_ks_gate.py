#!/usr/bin/env python3
"""SPEC-PIT.1 randomized PIT gate; numpy and standard library only.

KS statistics are exact empirical distances. P-values use the asymptotic
Kolmogorov distribution with Stephens adjustment, not finite-sample exact KS.
Captured arms are JSON objects with a nonempty ``results`` list, each containing
``temperature``, ``top_p``, and ``pit_values`` (the live output format).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import urllib.request

import numpy as np

ALPHA = 1e-5


def samples(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("samples must be a nonempty finite vector")
    return np.sort(x)


def kolmogorov_pvalue(d, n):
    """Stephens-adjusted asymptotic survival probability (100 terms)."""
    if not math.isfinite(d) or not 0 <= d <= 1 or not math.isfinite(n) or n <= 0:
        raise ValueError("require 0 <= D <= 1 and positive effective sample size")
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if lam == 0:
        return 1.0
    # Equivalent theta transform avoids cancellation for very small lambda.
    if lam < 0.5:
        cdf = math.sqrt(2 * math.pi) / lam * math.fsum(
            math.exp(-((2 * k - 1) ** 2) * math.pi**2 / (8 * lam**2))
            for k in range(1, 101)
        )
        return min(1.0, max(0.0, 1 - cdf))
    return min(1.0, max(0.0, 2 * math.fsum(
        (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        for k in range(1, 101)
    )))


def result(d, n):
    p = kolmogorov_pvalue(d, n)
    return {"n": n, "ks_d": float(d), "ks_p": p,
            "verdict": "PASS" if p > ALPHA else "FAIL"}


def ks_uniform(values):
    x = samples(values)
    if x[0] < 0 or x[-1] > 1:
        raise ValueError("PIT samples must lie in [0, 1]")
    n = len(x)
    d = max(np.max(np.arange(1, n + 1) / n - x),
            np.max(x - np.arange(n) / n))
    return result(d, n)


def ks_two_sample(a, b):
    a, b = samples(a), samples(b)
    points = np.union1d(a, b)
    d = np.max(np.abs(np.searchsorted(a, points, side="right") / len(a)
                      - np.searchsorted(b, points, side="right") / len(b)))
    out = result(d, len(a) * len(b) / (len(a) + len(b)))
    out.update(n_plain=len(a), n_spec=len(b))
    return out


def randomized_pit(records, rng):
    lower = np.asarray([r["sum_smaller_probs"] for r in records], dtype=float)
    mass = np.asarray([r["pit_prob"] for r in records], dtype=float)
    if not len(lower) or not np.isfinite(lower).all() or not np.isfinite(mass).all():
        raise ValueError("missing or nonfinite PIT diagnostics")
    if (lower < 0).any() or (mass <= 0).any() or (lower + mass > 1 + 1e-6).any():
        raise ValueError("invalid PIT probability interval")
    return np.clip(lower + rng.uniform(size=len(lower)) * mass, 0, 1)


def dry_fixture(seed=42):
    rng = np.random.default_rng(seed)
    n = 128 * 64
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    lower = np.concatenate(([0.0], np.cumsum(probs)[:-1]))
    indices = rng.choice(len(probs), size=n, p=probs)
    records = [{"sum_smaller_probs": lower[i], "pit_prob": probs[i]} for i in indices]
    unbiased = ks_uniform(randomized_pit(records, rng))
    biased = ks_uniform(rng.uniform(size=n) ** 2)
    return {"mode": "dry-fixture", "alpha": ALPHA, "unbiased": unbiased,
            "biased": biased, "verdict": "PASS" if
            unbiased["ks_p"] > 0.05 and biased["ks_p"] <= ALPHA else "FAIL"}


def capture(args):
    rng = np.random.default_rng(args.seed)
    results = []
    for pair in args.pairs.split(","):
        temperature, top_p = map(float, pair.split(":"))
        if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("pairs require positive finite T and 0 < top_p <= 1")
        values = []
        lengths = []
        for trajectory in range(args.trajectories):
            payload = {"prompt": args.prompt, "n_predict": args.tokens,
                       "temperature": temperature, "top_p": top_p, "n_probs": 1,
                       "post_sampling_probs": True, "pit_probs": True,
                       "seed": args.seed + trajectory, "cache_prompt": False,
                       "stream": False}
            request = urllib.request.Request(
                args.url.rstrip("/") + "/completion",
                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                body = json.load(response)
            draws = randomized_pit(body["completion_probabilities"], rng)
            values.extend(draws.tolist())
            lengths.append(len(draws))
        results.append({"temperature": temperature, "top_p": top_p,
                        "trajectory_lengths": lengths, "pit_values": values,
                        **ks_uniform(values)})
    return {"mode": "live", "alpha": ALPHA, "results": results,
            "verdict": "PASS" if all(r["verdict"] == "PASS" for r in results) else "FAIL"}


def compare(paths):
    arms = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        arm = {}
        for row in data["results"]:
            key = (float(row["temperature"]), float(row["top_p"]))
            if key in arm:
                raise ValueError("duplicate captured sampling pair")
            arm[key] = row["pit_values"]
        arms.append(arm)
    if not arms[0] or arms[0].keys() != arms[1].keys():
        raise ValueError("captured arms must have identical nonempty sampling pairs")
    rows = [{"temperature": t, "top_p": p, **ks_two_sample(arms[0][t, p], arms[1][t, p])}
            for t, p in arms[0]]
    return {"mode": "compare", "alpha": ALPHA, "results": rows,
            "verdict": "PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--url")
    modes.add_argument("--dry-fixture", action="store_true")
    modes.add_argument("--compare-json", nargs=2, metavar=("PLAIN", "SPEC"))
    parser.add_argument("--trajectories", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--pairs", default="1.0:1.0,1.0:0.95,4.0:0.95")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--prompt", default="Continue this story: Once upon a time")
    args = parser.parse_args(argv)
    if args.trajectories <= 0 or args.tokens <= 0 or args.timeout <= 0:
        parser.error("trajectories, tokens and timeout must be positive")
    try:
        out = (dry_fixture(args.seed) if args.dry_fixture else
               compare(args.compare_json) if args.compare_json else capture(args))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"verdict": "ERROR", "error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, allow_nan=False))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
