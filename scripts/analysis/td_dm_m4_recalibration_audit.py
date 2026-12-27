#!/usr/bin/env python3
"""Replay the TD-DM M4 calibration audit from local receipts and a pinned fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean

if __package__:
    from .td_dm_single_fact_sensitivity import EDGES, N_PER_EDGE, load_catalog, wilson_95
else:
    from td_dm_single_fact_sensitivity import EDGES, N_PER_EDGE, load_catalog, wilson_95


TASK_ID = "TD-DM-M4-HARD-NEGATIVE-AND-THRESHOLD-RECALIBRATION-1"
ROOT = Path(__file__).resolve().parents[2]
TMP = Path("/mnt/raid0/llm/tmp")
DATED = ROOT / "data/2026-12-27"
CALIBRATION_DIR = ROOT / "data/s4-colab-dm-lora-v4"
MIN_FLIP, MIN_WILSON, MIN_INERT = 0.90, 0.85, 0.98
THRESHOLDS = tuple(i / 100 for i in range(5, 96))
TEMPERATURES = tuple(i / 4 for i in range(2, 33))
HOLDOUT_SEARCH = [
    "/mnt/raid0/llm/tmp/dm_lora_v4*",
    "data/s4-colab-dm-lora-v4/",
    "/mnt/raid0/llm/tmp/dm_ab_v4_gpu8198*.json",
]


@dataclass(frozen=True)
class Pair:
    cue: str
    base: float
    flipped: float
    control: float
    anchor: float


def logit(p: float) -> float:
    if not 0 <= p <= 1:
        raise ValueError("probability must be in [0, 1]")
    p = max(math.nextafter(0.0, 1.0), min(math.nextafter(1.0, 0.0), p))
    return math.log(p) - math.log1p(-p)


def recover_margin(p: float, temperature: float) -> float:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    return temperature * logit(p)


def binary_auc(negatives: list[float], positives: list[float]) -> float | None:
    if not negatives or not positives:
        return None
    wins = sum(2 * (positive > negative) + (positive == negative)
               for positive in positives for negative in negatives)
    return wins / (2 * len(negatives) * len(positives))


def quantiles(values: list[float]) -> list[float]:
    ordered = sorted(values)
    result = []
    for q in (0, 0.1, 0.5, 0.9, 1):
        index = q * (len(ordered) - 1)
        low, high = ordered[math.floor(index)], ordered[math.ceil(index)]
        result.append(low + (index % 1) * (high - low))
    return result


def meets_gate(flips: int, invariant: int, total: int) -> bool:
    return (
        flips / total >= MIN_FLIP
        and wilson_95(flips, total)[0] >= MIN_WILSON
        and invariant / total >= MIN_INERT
    )


def measure(pairs: list[Pair], base_positive: bool, tau: float) -> dict:
    flips = sum(
        ((pair.base >= tau) == base_positive) and ((pair.flipped >= tau) != base_positive)
        for pair in pairs
    )
    invariant = sum((pair.control >= tau) == (pair.anchor >= tau) for pair in pairs)
    n = len(pairs)
    return {
        "directional_flips": flips, "flip_rate": flips / n, "wilson_95": wilson_95(flips, n),
        "inert_invariant": invariant, "inert_invariance": invariant / n,
        "clears_gate": meets_gate(flips, invariant, n),
    }


def margin_analysis(pairs: list[Pair], base_positive: bool) -> dict:
    # Under >=, all decisions are constant on each (previous, current] interval.
    scores = sorted({score for pair in pairs for score in (pair.base, pair.flipped, pair.control)})
    thresholds = [scores[0]]
    for left, right in pairwise(scores):
        midpoint = left + (right - left) / 2
        # A rounded midpoint can land on the excluded endpoint.
        thresholds.append(midpoint if midpoint > left else right)
    thresholds.append(scores[-1] + max(1.0, abs(scores[-1]) / 2))
    candidates = [dict(tau=tau, **measure(pairs, base_positive, tau)) for tau in thresholds]

    def key(row: dict) -> tuple:
        return (row["directional_flips"], row["inert_invariant"], -abs(row["tau"]))

    feasible = [row for row in candidates if row["inert_invariance"] >= MIN_INERT]
    sign = -1 if base_positive else 1
    return {
        "base": quantiles([pair.base for pair in pairs]),
        "flipped": quantiles([pair.flipped for pair in pairs]),
        "inert_control": quantiles([pair.control for pair in pairs]),
        "flipped_minus_base": quantiles([pair.flipped - pair.base for pair in pairs]),
        "correct_direction_count": sum(sign * (pair.flipped - pair.base) > 0 for pair in pairs),
        "base_vs_flipped_auroc": binary_auc(
            [sign * pair.base for pair in pairs], [sign * pair.flipped for pair in pairs],
        ),
        "oracle_threshold_count": len(thresholds),
        "oracle": max(candidates, key=key),
        "oracle_inert_constrained": max(feasible, key=key),
    }


def recover_pairs(raw: dict, summary: dict) -> tuple[dict[str, list[Pair]], int]:
    catalog = load_catalog()
    expected = {pair["id"]: pair for pair in catalog["pairs"]}
    if (raw["fixture_sha256"] != catalog["fixture_sha256"]
            or raw["observations"].keys() != EDGES.keys()
            or any(raw[k] != summary[k] for k in (
                "fixture_sha256", "temperature_map", "decision_thresholds", "edges",
            ))):
        raise ValueError("shadow receipts do not match the pinned fixture and each other")
    result = {}
    clamped = 0
    for edge, observations in raw["observations"].items():
        recorded = raw["decision_thresholds"][edge]
        label = recorded["label"]
        if label != EDGES[edge].threshold_label:
            raise ValueError(f"unexpected threshold label for {edge}")
        t0 = raw["temperature_map"][edge]
        pairs = []
        for row in observations:
            fixture = expected.pop(row["id"])
            if (fixture["edge"] != edge or fixture["cue_type"] != row["cue_type"]
                    or row["scores"].keys() != {"base", "flipped", "control"}):
                raise ValueError(f"observation does not match fixture for {row['id']}")
            probabilities = {arm: item["probabilities"][label]
                             for arm, item in row["scores"].items()}
            clamped += sum(p in (0, 1) for p in probabilities.values())
            margins = {arm: recover_margin(p, t0) for arm, p in probabilities.items()}
            pairs.append(Pair(row["cue_type"], **margins, anchor=margins[fixture["control"]["anchor"]]))
        base_positive = label == EDGES[edge].labels[0]
        baseline = measure(pairs, base_positive, recover_margin(recorded["threshold"], t0))
        if (len(pairs) != N_PER_EDGE
                or baseline["directional_flips"] != raw["edges"][edge]["directional_flip_count"]
                or baseline["inert_invariant"] != raw["edges"][edge]["inert_invariant_count"]):
            raise ValueError(f"recovered decisions do not reproduce the {edge} baseline")
        result[edge] = pairs
    if expected:
        raise ValueError("missing fixture pairs")
    return result, clamped


@dataclass(frozen=True)
class Holdout:
    temperature: float
    accuracy: float
    auroc: float | None
    nll: float
    records: tuple[tuple[float, int], ...] = ()  # margin of threshold label, binary gold


def load_holdout_scores(document: dict, receipt: dict) -> dict:
    """Accept the evaluator's per-head raw arrays, or full per-row probability arrays."""
    section = document["t4_holdout_60"]
    if document["arm"] != "v4" or section["n_qids"] != receipt["n_qids"]:
        raise ValueError("expected the v4 T4-60 score export")
    heads = {}
    all_qids = set()
    for edge, spec in EDGES.items():
        key = f"{edge}/decision"
        if key not in receipt["per_head"]:
            continue
        head = section["per_head_raw"][key]
        positive = spec.labels.index(spec.threshold_label)
        records = []
        values = head["logits"] if "logits" in head else head["probabilities"]
        for qid, gold, (a, b) in zip(head["qids"], head["gold"], values, strict=True):
            if not isinstance(qid, str) or not qid or gold not in (0, 1):
                raise ValueError(f"invalid {key} QID or binary gold label")
            all_qids.add(qid)
            margin = b - a if "logits" in head else recover_margin(b, head["temperature"])
            if not math.isfinite(margin):
                raise ValueError(f"invalid {key} margin")
            records.append((margin if positive == 1 else -margin, int(gold == positive)))
        if len(records) != receipt["per_head"][key]["n"]:
            raise ValueError(f"wrong T4 row count for {key}")
        heads[edge] = tuple(records)
    if len(all_qids) != receipt["n_qids"]:
        raise ValueError("T4 scores must cover all holdout QIDs")
    return heads


def score_nll(records: tuple[tuple[float, int], ...], temperature: float) -> float:
    losses = []
    for margin, gold in records:
        x = margin / temperature if gold else -margin / temperature
        loss = max(0.0, -x) + math.log1p(math.exp(-abs(x)))
        losses.append(min(loss, -math.log(1e-12)))  # Historical T4 evaluator probability floor.
    return mean(losses)


def refit_temperature(records: tuple[tuple[float, int], ...]) -> float:
    # Fit standard binary NLL, convex in inverse temperature. Stay inside the sweep bounds.
    low, high = 1 / max(TEMPERATURES), 1 / min(TEMPERATURES)
    signed = [margin if gold else -margin for margin, gold in records]
    for _ in range(60):
        beta = (low + high) / 2
        derivative = -sum(
            margin * math.exp(min(0, -beta * margin)) / (1 + math.exp(-abs(beta * margin)))
            for margin in signed
        )
        if derivative < 0:
            low = beta
        else:
            high = beta
    return 1 / ((low + high) / 2)


def holdout_impact(holdout: Holdout | None, temperature: float, tau: float, baseline: float) -> dict | None:
    if holdout is None:
        return None
    records = holdout.records
    delta_nll = None
    if temperature == holdout.temperature:
        delta_nll = 0.0
    elif records:
        delta_nll = score_nll(records, temperature) - score_nll(records, holdout.temperature)
    gate_acc = gate_delta = None
    if records:
        gate_acc = mean(int((margin >= tau) == gold) for margin, gold in records)
        gate_delta = gate_acc - mean(int((margin >= baseline) == gold) for margin, gold in records)
    elif tau == baseline:
        gate_delta = 0.0
    return {
        "argmax_accuracy_delta": 0.0, "auroc_delta": 0.0 if holdout.auroc is not None else None,
        "nll_delta": delta_nll, "gate_accuracy": gate_acc, "gate_accuracy_delta": gate_delta,
    }


def sweep(
    pairs: list[Pair], base_positive: bool, fixed_t: float, t0: float, validation_t: float,
    starting_threshold: float, holdout: Holdout | None,
) -> dict:
    refit = refit_temperature(holdout.records) if holdout and holdout.records else None
    temperatures = sorted({*TEMPERATURES, fixed_t, t0, validation_t, *(() if refit is None else (refit,))})
    baseline = recover_margin(starting_threshold, fixed_t)
    candidates = []
    for temperature in temperatures:
        for threshold in THRESHOLDS:
            tau = recover_margin(threshold, temperature)
            scores = measure(pairs, base_positive, tau)
            if scores["inert_invariance"] >= MIN_INERT:
                candidates.append({
                    "temperature": temperature, "threshold": threshold, "tau": tau, **scores,
                    "t4_impact": holdout_impact(holdout, temperature, tau, baseline),
                })

    def objectives(row: dict) -> tuple:
        primary = (row["directional_flips"], row["inert_invariant"])
        if holdout and holdout.records:
            return (*primary, row["t4_impact"]["gate_accuracy"], -row["t4_impact"]["nll_delta"])
        return primary

    def preference(row: dict) -> tuple:
        return (*objectives(row), row["temperature"] == fixed_t, -abs(row["tau"] - baseline),
                -abs(row["temperature"] - fixed_t), -row["threshold"], -row["temperature"])

    def best_fixed(temperature: float) -> dict | None:
        return max((row for row in candidates if row["temperature"] == temperature),
                   key=preference, default=None)

    unique = {}
    for row in sorted(candidates, key=preference, reverse=True):
        unique.setdefault(objectives(row), row)
    frontier = [
        row for point, row in unique.items()
        if not any(other != point and all(a >= b for a, b in zip(other, point, strict=True))
                   for other in unique)
    ]
    return {
        "temperatures": temperatures, "t4_refit_temperature": refit,
        "evaluated_candidates": len(temperatures) * len(THRESHOLDS),
        "inert_feasible_candidates": len(candidates),
        "fixed_t_best": best_fixed(fixed_t),
        "validation_t_best": best_fixed(validation_t),
        "shadow_t_best": best_fixed(t0),
        "joint_best": frontier[0] if frontier else None,
        "joint_pareto_frontier": frontier,
    }


def classify(fixed: dict | None, joint: dict | None, oracle: dict) -> str:
    if fixed and fixed["clears_gate"]:
        return "recalibration_alone_sufficient"
    if (joint and joint["clears_gate"]) or oracle["clears_gate"]:
        return "mixed"
    return "needs_m4_hard_negative_finetuning"


def recommendation(edge: str, cause: str, baseline: dict, search: dict) -> str:
    if cause == "needs_m4_hard_negative_finetuning":
        return "Prioritize v5 hard negatives for failed cues and matched inert controls."
    if cause == "mixed":
        return "Check a finer fixed-T grid and validate T4 impact before deciding on v5 training."
    if edge == "ure1_abstention":
        return "Use the threshold candidate for the DM shadow probe only. URE-1 has no fitted v4 head."
    if baseline["clears_gate"]:
        return "Retain the current gate. The tuned threshold is an optional shadow candidate."
    shadow = search["shadow_t_best"]
    if shadow and shadow["clears_gate"]:
        return f"Propose threshold {shadow['threshold']:.2f} at the existing shadow temperature."
    return f"Propose threshold {search['fixed_t_best']['threshold']:.2f} at the T4 v4 temperature."


def assemble(raw: dict, summary: dict, ab: dict, calibration: dict, arm: dict, scores: dict) -> dict:
    recovered, clamps = recover_pairs(raw, summary)
    t4 = ab["t4_holdout_60"]
    if arm["arm"] != "v4" or arm["t4_holdout_60"]["n_qids"] != t4["n_qids"]:
        raise ValueError("T4 arm does not match the v4 holdout")
    t4_heads = arm["t4_holdout_60"]["metrics"]["heads"]
    edges = {}
    for edge, pairs in recovered.items():
        threshold = raw["decision_thresholds"][edge]["threshold"]
        label = raw["decision_thresholds"][edge]["label"]
        base_positive = label == EDGES[edge].labels[0]
        t0 = raw["temperature_map"][edge]
        key = f"{edge}/decision"
        head = t4_heads.get(key)
        holdout = None
        if head:
            for metric, field in (("accuracy", "acc"), ("auroc", "auroc"), ("nll", "nll")):
                if head[metric] != t4["per_head"][key][f"v4_{field}"]:
                    raise ValueError(f"T4 arm and A/B receipt disagree for {key}: {metric}")
            holdout = Holdout(head["temperature"], head["accuracy"], head["auroc"], head["nll"],
                              scores.get(edge, ()))
        validation_t = calibration["edges"].get(edge, {}).get("decision", {}).get("temperature", t0)
        fixed_t = holdout.temperature if holdout else validation_t
        baseline_tau = recover_margin(threshold, t0)
        baseline = measure(pairs, base_positive, baseline_tau)
        margins = margin_analysis(pairs, base_positive)
        search = sweep(pairs, base_positive, fixed_t, t0, validation_t, threshold, holdout)
        cause = classify(search["fixed_t_best"], search["joint_best"], margins["oracle_inert_constrained"])
        by_cue = defaultdict(list)
        for pair in pairs:
            by_cue[pair.cue].append(pair)
        cues = {}
        for cue, group in sorted(by_cue.items()):
            cue_baseline = measure(group, base_positive, baseline_tau)
            reported = summary["per_cue_breakdown"][edge][cue]
            if (len(group), cue_baseline["directional_flips"]) != (reported["total"], reported["flips"]):
                raise ValueError(f"recovered decisions do not reproduce the {edge}/{cue} baseline")
            cues[cue] = {
                "pairs": len(group), "margins": margin_analysis(group, base_positive),
                "baseline": cue_baseline,
                **{name: measure(group, base_positive, search[name]["tau"]) if search[name] else None
                   for name in ("fixed_t_best", "joint_best")},
            }
        edges[edge] = {
            "pairs": len(pairs), "threshold_positive_label": label, "base_expected_positive": base_positive,
            "baseline": dict(temperature=t0, threshold=threshold, tau=baseline_tau, **baseline),
            "validation_fitted_temperature": validation_t if holdout else None,
            "fixed_temperature": fixed_t,
            "t4_v4_reported": {k: head[k] for k in ("n", "accuracy", "auroc", "nll")} if head else None,
            "margins": margins, **search, "cues": cues, "root_cause": cause,
            "recommendation": recommendation(edge, cause, baseline, search),
        }
    return {
        "task_id": TASK_ID, "receipt_version": 1, "mode": "offline",
        "counts": {"pairs": sum(len(pairs) for pairs in recovered.values()),
                   "inert_controls": sum(len(pairs) for pairs in recovered.values()),
                   "observations": 3 * sum(len(pairs) for pairs in recovered.values()), "clamped": clamps},
        "sources": {"shadow_archive_sha256": summary["raw_observations_archive"]["sha256"],
                    "fixture_sha256": raw["fixture_sha256"], "t4_score_search": HOLDOUT_SEARCH},
        "method": {
            "threshold_equivalence": "P_T(pos) >= thr iff d_ell >= tau = T * logit(thr), for T > 0.",
            "recovery": "d_ell = T0 * logit(P_T0(pos)); only exact 0/1 get an interior float clamp.",
            "quantiles": ["min", "p10", "median", "p90", "max"],
            "auc_orientation": "Flipped is the positive class; negate gate margins for base-positive edges.",
            "oracle": "Exhaustive decision intervals. Oracle rates and rank AUROC are invariant to T > 0.",
            "intervals": "Wilson 95% intervals are descriptive after threshold selection on these pairs.",
            "threshold_grid": {"min": THRESHOLDS[0], "max": THRESHOLDS[-1], "step": 0.01},
            "temperature_grid": {"min": TEMPERATURES[0], "max": TEMPERATURES[-1], "step": 0.25},
            "gate": {"min_flip": MIN_FLIP, "min_wilson_lower": MIN_WILSON, "min_inert": MIN_INERT},
            "ranking": (
                "Pareto objectives are flip count and inert count, plus T4 gate accuracy and -NLL "
                "when records exist. Select lexicographically by objectives, then prefer fixed T "
                "and smallest shift from the current effective threshold."
            ),
            "classification": (
                "Fixed pass: recalibration alone sufficient. Joint or inert-constrained oracle pass "
                "only: mixed. Inert-constrained oracle failure: needs M4 hard negatives."
            ),
            "rounding": "All calculations use unrounded inputs; output decimals are rounded to 9 places.",
        },
        "t4": {
            "qids": t4["n_qids"], "score_status": "available" if scores else "aggregate_only",
            "fixed_t_basis": "Use the exact T in the v4 T4 arm receipt; validation fit and shadow T can differ.",
            "impact_scope": (
                "Binary AUROC and argmax accuracy are invariant to positive T and gate-threshold changes. "
                "NLL depends on T and is exactly unchanged at fixed T. Gate accuracy can change with tau."
            ),
            "refit_scope": (
                "T4 refit and rescoring use the same rows and are exploratory." if scores else
                "No labeled per-QID v4 scores found. Changed-T NLL and changed-tau gate accuracy are unknown."
            ),
        },
        "edges": edges,
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(item) for item in value]
    return value


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=TMP / "td_dm_single_fact_sensitivity_live_20261227.json")
    parser.add_argument("--summary", type=Path, default=DATED / "td_dm_single_fact_sensitivity_live_20261227.json")
    parser.add_argument("--t4-ab", type=Path, default=DATED / "dm_lora_v4_vs_v3_t4_holdout_ab_20261227.json")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_DIR / "validation_calibration.json")
    parser.add_argument("--t4-arm", type=Path, default=TMP / "dm_ab_v4_gpu8198_clean.json")
    parser.add_argument("--t4-scores", type=Path, help="Local v4 T4-60 per_head_raw score export, if available")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = read_json(args.summary)
    raw_bytes = args.raw.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() != summary["raw_observations_archive"]["sha256"]:
        raise ValueError("raw observations do not match the committed archive SHA-256")
    ab = read_json(args.t4_ab)
    scores = load_holdout_scores(read_json(args.t4_scores), ab["t4_holdout_60"]) if args.t4_scores else {}
    receipt = assemble(json.loads(raw_bytes), summary, ab, read_json(args.calibration),
                       read_json(args.t4_arm), scores)
    output = json.dumps(rounded(receipt), separators=(",", ":"), allow_nan=False) + "\n"
    if len(output.encode()) >= 30_000 or re.search(r"\d{12,}", output):
        raise ValueError("receipt exceeds the size or digit-run limit")
    args.out.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
