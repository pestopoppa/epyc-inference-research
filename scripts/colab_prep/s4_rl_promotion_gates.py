"""CPU post-checkpoint audits over paired, verifier-scored rollout receipts.

Run with `python -m scripts.colab_prep.s4_rl_promotion_gates coverage input.json`
or choose `tail`. Input is a JSON array, with one row per prompt and Boolean
`base` and `tuned` draws generated under the same decoding protocol.
Tail rows additionally specify dataset, closed_book, popularity and two
log-odds margins (correct answer vs. base model's most frequent wrong answer).
Supply held-out facts independently screened for baseline recall.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from .colab_tilda_4b_self_distill import pass_at_k

COVERAGE_K = (1, 4, 16, 64)
TAIL_DATASETS = ("PopQA", "EntityQuestions")


def _paired_counts(rows, min_draws):
    counts = {}
    for row in rows:
        key = row["id"]
        base, tuned = row["base"], row["tuned"]
        if not key or key in counts or len(base) != len(tuned) or len(base) < min_draws:
            raise ValueError("expected unique prompt IDs and enough matched draws")
        if any(type(value) is not bool for draws in (base, tuned) for value in draws):
            raise ValueError("draws must be Boolean verifier outcomes")
        counts[key] = (len(base), sum(base), sum(tuned))
    if not counts:
        raise ValueError("missing paired evidence")
    if len({n for n, _, _ in counts.values()}) != 1:
        raise ValueError("every prompt must use the same draw budget")
    return counts


def coverage_boundary(rows, max_loss=0.01):
    """Apply the absolute pass@64 non-regression threshold."""
    if not 0 <= max_loss <= 1:
        raise ValueError("invalid maximum coverage loss")
    counts = _paired_counts(rows, 64)
    base = {k: mean(pass_at_k(n, b, k) for n, b, _ in counts.values()) for k in COVERAGE_K}
    tuned = {k: mean(pass_at_k(n, t, k) for n, _, t in counts.values()) for k in COVERAGE_K}
    delta = {k: tuned[k] - base[k] for k in COVERAGE_K}
    return {
        "passed": delta[64] >= -max_loss or math.isclose(delta[64], -max_loss, abs_tol=1e-12),
        "max_pass64_loss": max_loss,
        "base": base,
        "tuned": tuned,
        "delta": delta,
        "sampling_efficiency_gap": {"base": base[64] - base[1], "tuned": tuned[64] - tuned[1]},
        "base_only_solved": sum(b > 0 and t == 0 for _, b, t in counts.values()),
        "tuned_only_solved": sum(t > 0 and b == 0 for _, b, t in counts.values()),
        "correct_draw_histogram": {
            "base": dict(sorted(Counter(b for _, b, _ in counts.values()).items())),
            "tuned": dict(sorted(Counter(t for _, _, t in counts.values()).items())),
        },
    }


def _sharpening_beta(rows):
    base_mean = mean(row["base_margin"] for row in rows)
    tuned_mean = mean(row["tuned_margin"] for row in rows)
    variance = math.fsum((row["base_margin"] - base_mean) ** 2 for row in rows)
    covariance = math.fsum((row["base_margin"] - base_mean) * (row["tuned_margin"] - tuned_mean)
                           for row in rows)
    return covariance / variance if variance else None


def tail_audit(rows):
    """Score five popularity quintiles per dataset, ordered from rare to common.

    Beta is the fitted slope with an intercept on matched answer pairs, as in
    Gao et al. (arXiv:2612.45716). A slope above one indicates sharpening.
    Undefined slopes from constant base margins are reported as null.
    """
    if any(row["dataset"] not in TAIL_DATASETS or row["closed_book"] is not True for row in rows):
        raise ValueError("tail audit requires closed-book PopQA or EntityQuestions draws")
    result = {}
    for dataset in TAIL_DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        if len(subset) < 5:
            raise ValueError(f"{dataset} needs at least five prompts")
        if any(not (0 <= r["popularity"] < math.inf and math.isfinite(r["base_margin"])
                    and math.isfinite(r["tuned_margin"])) for r in subset):
            raise ValueError("invalid popularity or paired log-odds margins")
        counts = _paired_counts(subset, 16)
        subset.sort(key=lambda row: (row["popularity"], row["id"]))
        bins = []
        for i in range(5):
            group = subset[i * len(subset) // 5:(i + 1) * len(subset) // 5]
            paired = [counts[row["id"]] for row in group]
            base = mean(pass_at_k(n, b, 16) for n, b, _ in paired)
            tuned = mean(pass_at_k(n, t, 16) for n, _, t in paired)
            bins.append({"bin": i + 1, "n": len(group), "base_pass16": base, "tuned_pass16": tuned,
                         "delta_pass16": tuned - base, "beta": _sharpening_beta(group)})
        result[dataset] = {"bins": bins, "beta": _sharpening_beta(subset)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", choices=("coverage", "tail"))
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.input.read_text())
    result = coverage_boundary(rows) if args.audit == "coverage" else tail_audit(rows)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.audit == "coverage" and not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
