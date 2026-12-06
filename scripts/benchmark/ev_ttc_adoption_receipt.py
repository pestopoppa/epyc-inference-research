#!/usr/bin/env python3
"""Paired test-time-compute evidence receipt; no adoption decision is implied.

Pairs contain an id, boolean baseline/candidate outcomes and stop flags. The paired
interval uses Bonferroni-adjusted exact binomial intervals for the gain and loss
probabilities; it has at least 95% coverage without assuming independent arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, binomtest

REQUIRED_FIELDS = ("paired_outcomes", "identity_or_rerun_arm", "both_stopped_subset",
                   "wall_clock_per_correct")
SOURCE_URL = ("https://huggingface.co/datasets/akhilaaa3/"
              "qwen4-35b-looped-vs-stock-eval/resolve/a508dfeb/data/traces.jsonl")
SOURCE_SHA256 = "ec984d152a609bd96a743fb3261b2be6cb2dd40df34d630dbf9d4be831bc5ab3"


def score_pairs(items):
    """Score paired binary outcomes; positive differences favor the candidate."""
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a nonempty list")
    ids = set()
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"] or item["id"] in ids
                or any(type(item.get(k)) is not bool for k in ("baseline", "candidate"))):
            raise ValueError("pairs require unique ids and boolean outcomes")
        ids.add(item["id"])
    n = len(items)
    gains = sum(not x["baseline"] and x[candidate] for x in items for candidate in ["candidate"])
    losses = sum(x["baseline"] and not x["candidate"] for x in items)
    discordant = gains + losses
    p = binomtest(gains, discordant, 0.5).pvalue if discordant else 1.0

    def bounds(k):
        # Two 97.5% intervals yield a joint confidence of at least 95%.
        lo = beta.ppf(0.0125, k, n - k + 1) if k else 0.0
        hi = beta.ppf(0.9875, k + 1, n - k) if k < n else 1.0
        return float(lo), float(hi)

    gl, gu = bounds(gains)
    ll, lu = bounds(losses)
    return {"n": n, "baseline_solved": sum(x["baseline"] for x in items),
            "candidate_solved": sum(x["candidate"] for x in items),
            "gained": gains, "lost": losses, "difference": (gains - losses) / n,
            "mcnemar_exact_p": float(p), "paired_95_ci": [gl - lu, gu - ll],
            "ci_method": "Bonferroni exact binomial bounds for paired gain minus loss"}


def required_paired_n(discordance_rate, effect, alpha=0.05, power=0.80):
    """Smallest n attaining unconditional exact two-sided McNemar power.

    Assumes independent item pairs, discordance probability d, and gain-minus-loss
    probability effect. The rejection region is conditional on discordant count.
    """
    if not (0 < discordance_rate <= 1 and 0 < effect <= discordance_rate
            and 0 < alpha < 1 and 0 < power < 1):
        raise ValueError("require 0 < effect <= discordance_rate <= 1 and 0 < alpha,power < 1")
    q = (discordance_rate + effect) / (2 * discordance_rate)
    # Cache conditional power for each possible discordant count.
    conditional = [0.0]
    for n in range(1, 100001):
        m = n
        k = np.arange(m + 1)
        reject = np.minimum(1.0, 2 * binom.cdf(np.minimum(k, m - k), m, 0.5)) <= alpha + 1e-14
        conditional.append(float(np.sum(binom.pmf(k[reject], m, q))))
        if n >= 2:
            achieved = np.dot(binom.pmf(np.arange(n + 1), n, discordance_rate), conditional)
            if achieved >= power:
                return n
    raise ValueError("required n exceeds 100000")


def validate_claim(claim):
    """Return (valid, errors); required evidence must be internally consistent."""
    errors = []
    if not isinstance(claim, dict):
        return False, ["claim must be an object"]
    for field in REQUIRED_FIELDS:
        if not isinstance(claim.get(field), dict) or not claim[field]:
            errors.append(field)
    pairs = claim.get("paired_outcomes", {}).get("items") if isinstance(claim.get("paired_outcomes"), dict) else None
    try:
        result = score_pairs(pairs)
        if result["n"] < 400:
            errors.append("paired_outcomes.n must be >= 400")
    except (ValueError, TypeError):
        errors.append("paired_outcomes.items")
        result = None
    control = claim.get("identity_or_rerun_arm")
    if isinstance(control, dict) and control:
        if control.get("type") not in ("identity", "same_config_rerun"):
            errors.append("identity_or_rerun_arm.type")
        try:
            score_pairs(control.get("items"))
        except (ValueError, TypeError):
            errors.append("identity_or_rerun_arm.items")
    subset = claim.get("both_stopped_subset")
    if isinstance(subset, dict) and subset and result:
        items = claim["paired_outcomes"]["items"]
        if any(type(x.get(k)) is not bool for x in items for k in ("baseline_stopped", "candidate_stopped")):
            errors.append("both_stopped_subset.stop_flags")
        else:
            selected = [x for x in items if x["baseline_stopped"] and x["candidate_stopped"]]
            if not selected or subset.get("item_ids") != [x["id"] for x in selected]:
                errors.append("both_stopped_subset.item_ids")
    timing = claim.get("wall_clock_per_correct")
    if isinstance(timing, dict) and timing:
        for arm in ("baseline", "candidate"):
            v = timing.get(arm)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                errors.append(f"wall_clock_per_correct.{arm}")
    return not errors, errors


def build_example(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("trace SHA-256 does not match pinned source")
    pairs = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = (row["suite"], row["seed_idx"], row["idx"], str(row["question_id"]))
        arm = {"stock_t1": "baseline", "looped_t3": "candidate"}[row["arm"]]
        pair = pairs.setdefault(key, {"id": "/".join(map(str, key))})
        if arm in pair:
            raise ValueError("duplicate trace arm")
        pair[arm] = row["passed"]
        pair[arm + "_stopped"] = row["finish_reason"] == "stop"
    items = [pairs[k] for k in sorted(pairs)]
    result = score_pairs(items)
    stopped = [x for x in items if x["baseline_stopped"] and x["candidate_stopped"]]
    return {"schema": "epyc.ttc_adoption_receipt.v1", "source": {"url": SOURCE_URL,
            "sha256": SOURCE_SHA256}, "paired_outcomes": {"items": items, "score": result},
            "both_stopped_subset": {"item_ids": [x["id"] for x in stopped],
                                    "score": score_pairs(stopped)},
            "identity_or_rerun_arm": None, "wall_clock_per_correct": None,
            "limitations": ["Five seeds per AIME problem are not independent item pairs.",
                            "No same-config control or wall-clock seconds per correct supplied; "
                            "this example does not satisfy the adoption evidence gate."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="Pinned public traces.jsonl")
    parser.add_argument("output", help="Output receipt JSON")
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(build_example(args.trace), indent=2) + "\n")


if __name__ == "__main__":
    main()
