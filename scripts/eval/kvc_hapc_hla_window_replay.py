"""Offline KV pruning and distance interventions.

Run from the repo root with python -m scripts.eval.kvc_hapc_hla_window_replay.
The caller supplies cached probe attention and a stateless continuation evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import rankdata

from scripts.benchmark.v141_bf16_act_qwen4_ab import kl_per_position

PROBES = (
    "What is this document mainly about?",
    "Who is the main person or group described?",
    "When did the main event happen?",
    "Where did it take place?",
    "How many are there?",
)
PROBE_PROMPTS = tuple(f"Question: {question}\nAnswer with a short phrase only." for question in PROBES)
BUCKETS = (("1-31", 1, 32), ("32-127", 32, 128), ("128-1023", 128, 1024), (">=1024", 1024, None))
EXPERIMENT = "KVC-HAPC-AND-HLA-WINDOW-REPLAY-1"


def _scores(values):
    scores = np.asarray(values, dtype=float)
    if scores.ndim < 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected finite [..., heads, tokens] scores")
    return scores


def hapc_scores(baseline, probe_attention: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return blended scores and the EMA attention used for head allocation.

    Each probe is shaped like baseline after averaging its query tokens and
    grouped query heads. The prefix axis excludes the probe's own tokens.
    """
    base = _scores(baseline)
    if len(probe_attention) != len(PROBES):
        raise ValueError("exactly five probes are required")
    weights = 0.95 ** np.arange(4, -1, -1)
    attention = np.zeros_like(base)
    for probe, weight in zip(probe_attention, weights / weights.sum(), strict=True):
        probe = _scores(probe)
        mass = probe.sum(axis=-1, keepdims=True)
        if probe.shape != base.shape or (probe < 0).any() or (mass <= 0).any():
            raise ValueError("probe attention must match baseline and have positive mass per head")
        attention += weight * (probe / mass)
    ranks = rankdata(base, axis=-1, method="average")
    ranks /= ranks.sum(axis=-1, keepdims=True)
    return 0.5 * (ranks + attention), attention


def _head_budgets(budgets, scores):
    budgets = np.asarray(budgets)
    if (budgets.shape != scores.shape[:-1] or budgets.dtype.kind not in "iu"
            or (budgets < 0).any() or (budgets > scores.shape[-1]).any()):
        raise ValueError("need one integer budget per head within prefix capacity")
    return budgets.astype(np.int64)


def allocate_heads(attention, base_budgets, minimum=4) -> np.ndarray:
    """Move 12.5% toward the global probe top-B split, with an exact total.

    The minimum can incorporate sinks, rare-section quotas and the larger tail.
    """
    scores = _scores(attention)
    budgets = _head_budgets(base_budgets, scores)
    tokens = scores.shape[-1]
    lower = _head_budgets(np.broadcast_to(minimum, budgets.shape), scores).ravel()
    total = int(budgets.sum())
    if lower.sum() > total:
        raise ValueError("minimums exceed total budget")
    top = np.argsort(-scores.ravel(), kind="stable")[:total]
    probe_split = np.bincount(top // tokens, minlength=budgets.size)
    target = 0.875 * budgets.ravel() + 0.125 * probe_split
    # Positive weights let initially empty heads absorb capacity under constraints.
    target = np.maximum(target, np.finfo(float).eps)
    low, high = 0.0, tokens / target.min()
    for _ in range(128):
        mid = (low + high) / 2
        if np.clip(mid * target, lower, tokens).sum() <= total:
            low = mid
        else:
            high = mid
    shares = np.clip(low * target, lower, tokens)
    rounded = np.floor(shares).astype(int)
    eligible = np.flatnonzero(rounded < tokens)
    remainder = total - int(rounded.sum())
    priority = np.argsort(-(shares - rounded)[eligible], kind="stable")
    rounded[eligible[priority[:remainder]]] += 1
    return rounded.reshape(budgets.shape)


def _protected_entries(scores, rare_spans, rare_floor, sinks, window):
    tokens = scores.shape[-1]
    if any(type(n) is not int or n < 0 for n in (rare_floor, sinks, window)):
        raise ValueError("floor, sinks and window must be nonnegative integers")
    mask = np.zeros(scores.shape, dtype=bool)
    mask[..., :sinks] = True
    mask[..., max(0, tokens - window):] = True
    end = 0
    for start, stop in sorted(rare_spans):
        if not end <= start < stop <= tokens:
            raise ValueError("rare spans must be disjoint and within the prefix")
        end = stop
        for row, keep in zip(scores.reshape(-1, tokens), mask.reshape(-1, tokens), strict=True):
            needed = min(rare_floor, stop - start) - np.count_nonzero(keep[start:stop])
            if needed > 0:
                available = start + np.flatnonzero(~keep[start:stop])
                priority = np.argsort(-row[available], kind="stable")
                keep[available[priority[:needed]]] = True
    return mask


def select_entries(scores, budgets, *, rare_spans=(), rare_floor=1, sinks=4, window=0):
    """Return original-coordinate keep masks with a per-head rare-span floor.

    Exact tail and sink entries count toward the floor and budget.
    """
    scores = _scores(scores)
    budgets = _head_budgets(budgets, scores)
    tokens = scores.shape[-1]
    mask = _protected_entries(scores, rare_spans, rare_floor, sinks, window)
    if np.any(mask.sum(axis=-1) > budgets):
        raise ValueError("protected entries exceed a head budget")
    for row, keep, budget in zip(
        scores.reshape(-1, tokens), mask.reshape(-1, tokens), budgets.flat, strict=True
    ):
        available = np.flatnonzero(~keep)
        priority = np.argsort(-row[available], kind="stable")
        keep[available[priority[:budget - keep.sum()]]] = True
    return mask


def hapc_plan(baseline, probe_attention, base_budgets, *, rare_spans=(),
              rare_floor=1, sinks=4, windows=(0,)):
    """Produce scores and one shared head split for the requested windows."""
    scores, attention = hapc_scores(baseline, probe_attention)
    minimum = np.maximum.reduce([
        _protected_entries(scores, rare_spans, rare_floor, sinks, window).sum(axis=-1)
        for window in windows
    ])
    return scores, allocate_heads(attention, base_budgets, minimum)


def replay_windows(
    scores, budgets, query_positions, evaluate: Callable[[np.ndarray], np.ndarray], **protection
) -> dict:
    """Evaluate equal-entry-budget pruning with W=32 and W=128.

    evaluate accepts [step, ..., heads, prefix_tokens] keep masks and returns
    [step, vocabulary] logits on the same teacher-forced continuation. The
    mask controls only the original prefix. Continuation KV stays exact.
    Bucket interventions restore all dropped entries outside the bucket for
    that query's original absolute position. Bucket KLs are nonadditive.
    """
    scores = _scores(scores)
    tokens = scores.shape[-1]
    positions = np.asarray(query_positions)
    if (positions.ndim != 1 or not positions.size or positions.dtype.kind not in "iu"
            or np.any(positions < tokens) or np.any(positions[1:] <= positions[:-1])):
        raise ValueError("need increasing integer query positions after the prefix")
    masks = {
        window: select_entries(scores, budgets, window=window, **protection)
        for window in (32, 128)
    }
    lag = positions.astype(np.int64)[:, None] - np.arange(tokens)
    full = np.ones((positions.size, *scores.shape), dtype=bool)
    reference = np.asarray(evaluate(full), dtype=float).copy()

    def divergence(logits):
        logits = np.asarray(logits, dtype=float)
        if (reference.ndim != 2 or reference.shape[0] != positions.size
                or reference.shape[1] < 2 or logits.shape != reference.shape
                or not np.isfinite(reference).all() or not np.isfinite(logits).all()):
            raise ValueError("evaluator must return finite [step, vocabulary] logits")
        return np.maximum(kl_per_position(reference, logits), 0)

    results = {}
    lag_shape = (positions.size, *((1,) * (scores.ndim - 1)), tokens)
    for window, mask in masks.items():
        joint = divergence(evaluate(np.broadcast_to(mask, full.shape)))
        buckets = {}
        for label, lo, hi in BUCKETS:
            distance = (lag >= lo) & (True if hi is None else lag < hi)
            active = distance.any(axis=-1)
            dropped = distance.reshape(lag_shape) & ~mask
            values = divergence(evaluate(~dropped))[active] if active.any() else []
            buckets[label] = {
                "steps": int(active.sum()),
                "dropped_head_entries": int(dropped.sum()),
                "mean_kl_nats": float(np.mean(values)) if active.any() else None,
            }
        results[str(window)] = {
            "retained_entries": int(mask.sum()),
            "joint_mean_kl_nats": float(joint.mean()),
            "lag_buckets": buckets,
        }
    return results


def probe_wall_time_ratio(probe_seconds: Sequence[float], baseline_seconds: float) -> float:
    """Return incremental probe wall time / baseline wall time."""
    if (len(probe_seconds) != len(PROBES)
            or not math.isfinite(baseline_seconds) or baseline_seconds <= 0
            or any(not math.isfinite(t) or t < 0 for t in probe_seconds)):
        raise ValueError("need five nonnegative probe times and a positive baseline")
    return sum(t / baseline_seconds for t in probe_seconds)


def synthetic_replay(keep: float) -> dict:
    """Exercise all buckets with a deterministic two-head toy logit evaluator."""
    tokens = 1200
    positions = np.arange(tokens)
    baseline = np.stack((-positions, positions))
    probe = np.ones_like(baseline, dtype=float)
    probe[:, [50, 900]] = 10
    rare_spans = [(50, 55)]
    scores, budgets = hapc_plan(
        baseline, [probe] * len(PROBES), [int(tokens * keep)] * 2,
        rare_spans=rare_spans, windows=(32, 128),
    )
    weights = np.exp(-(tokens - positions) / 120) / 40 + 0.0002

    def evaluate(mask):
        signal = (mask * weights).sum(axis=(-2, -1))
        return np.column_stack((signal, -signal))

    arms = replay_windows(scores, budgets, [1200, 1201], evaluate, rare_spans=rare_spans)
    return {"keep": keep, "head_budgets": budgets.tolist(), "windows": arms}


def _summarize_rows(rows, kl_fields):
    return {
        "items": len(rows),
        "strict_correct": sum(row["strict"] is True for row in rows),
        "strict_by_kind": {
            kind: sum(row["strict"] is True for row in rows if row["kind"] == kind)
            for kind in sorted({row["kind"] for row in rows})
        },
        **{f"mean_{field}": mean(row[field] for row in rows) for field in kl_fields},
    }


def build_receipt(data: Path) -> dict:
    ea = "2026-12-25/ea_pool_screen_mi210"
    moe = "s4-colab-gatesight-qwen4-estimator"
    dense = "2026-12-28/kvc-gdn-scorer-replay-1"
    colab = "s4-colab-wave6-pack4-kvc-gdn/KVC-GDN-SCORER-REPLAY-1.json"
    files = {}

    def read(relative, *, jsonl=False):
        raw = (data / relative).read_bytes()
        files[relative] = hashlib.sha256(raw).hexdigest()
        return [json.loads(row) for row in raw.splitlines()] if jsonl else json.loads(raw)

    fixture_path = f"{ea}/ea_pool_60items.json"
    fixture = read(fixture_path)
    spans = read(f"{ea}/value_spans.json")
    ea_rows = read(f"{ea}/results.jsonl", jsonl=True)
    qwen4 = read(f"{moe}/KVC-GATESIGHT-QWEN4-ESTIMATOR-1.json")["stage3"]
    head_stats = read(f"{moe}/gate_heads.json")
    stage_a = read(f"{dense}/KVC-GDN-STAGE-A.json")
    stage_b = read(f"{dense}/KVC-GDN-STAGE-B.json")
    colab_replay = read(colab)
    fixture_hash = files[fixture_path]
    if fixture_hash != qwen4["fixture_sha256"] or fixture_hash != stage_b["pool_sha256"]:
        raise ValueError("archived result fixture mismatch")
    if any(row["manifest"] != fixture_hash for row in ea_rows):
        raise ValueError("archived timing fixture mismatch")
    moe_arms = {
        arm: _summarize_rows([item["arms"][arm] for item in qwen4["items"]],
                             ("top20_kl", "full_vocab_kl"))
        for arm in ("gatesight_max@0.5", "gatesight_block4_max@0.5")
    }
    dense_controls = {
        label: _summarize_rows(
            [row for row in stage_b["rows"] if (row["arm"], row["keep"]) == (arm, keep)],
            ("kl_mean",),
        )
        for label, arm, keep in (("full", "full", 1.0), ("gatesight_gate@0.5", "gatesight_gate", 0.5))
    }
    ratios = []
    for row in ea_rows:
        if row["arm"] == "FULL":
            timing = row["timings"]
            unit = timing["prompt_ms"] / timing["prompt_n"]
            ratios.append(probe_wall_time_ratio(
                [10 * unit] * len(PROBES), timing["prompt_ms"] + timing["predicted_ms"]
            ))
    return {
        "experiment": EXPERIMENT,
        "status": "OFFLINE_REPLAY_COMPLETE_AWAITING_48T_TIMING",
        "remaining": "Capture raw per-head probe attention, baseline scores and matched "
                     "continuation logits. Score EA-60 and 16/16 NIAH and time probes on Cool-48T.",
        "replayable_model_traces": 0,
        "archive_sha256_by_data_path": files,
        "archive_fixture": {"items": len(fixture), "value_spans": len(spans), "result_rows": len(ea_rows)},
        "frontiers": {
            "Qwen4-35B-A3B": {"keep": 0.5, "archived_verdict": qwen4["verdict"],
                             "archived_outcome_rescore": moe_arms,
                             "aggregate_gate_stat_layers": len(head_stats["full_layers"])},
            "Qwen3.8-27B": {"keep": 0.3, "archived_target_rows": sum(row["keep"] == 0.3 for row in stage_b["rows"]),
                            "archived_control_rescore": dense_controls,
                            "aggregate_rank_prefixes": len(stage_a["prefixes"]),
                            "colab_archived_keeps": colab_replay["plan"]["keeps"]},
        },
        "probe_wall_time_estimate": {
            "median_incremental_ratio": median(ratios),
            "samples": len(ratios),
            "assumed_tokens_per_probe": 10,
            "basis": "Five cached-prefill segments at archived Qwen3.8-27B MI210 FULL "
                     "suffix ms/token divided by suffix prompt plus decode time. "
                     "Excludes capture overhead and is not a Cool-48T estimate.",
        },
        "synthetic_only": {
            "interpretation": "Logical KV entry budget, fixed bytes per retained entry. "
                              "Bucket-isolated interventions are nonadditive.",
            "arms": [synthetic_replay(keep) for keep in (0.5, 0.3)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(build_receipt(args.data), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
