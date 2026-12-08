#!/usr/bin/env python3
"""INF-59 long-context gate: multi-fact aggregation + non-termination (offline, no inference).

Spec: docs/design/inf59_aggregation_nonterm_and_memento_gate_20261208.md

A run record is ``{"item_id", "finish_reason", "hit_max_steps", "output"}``. Gold answers always
come from the fixture, never from the record.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
from pathlib import Path

SEED = 20261208
OPS = ("count", "sum", "union", "intersection")
ITEMS_PER_OP = 15
FILLER_LINES = 1200

MAX_AGG_DROP = 0.05  # 3 of 60 items
MAX_NONTERM_RATE = 0.10
MAX_NONTERM_DELTA = 0.05
MIN_BASELINE_ACCURACY = 0.80
MIN_GATE_ITEMS = 60

NORMAL_FINISH = frozenset({"stop", "eos"})
CORRECT, WRONG, UNFINISHED = "finished_correct", "finished_wrong", "unfinished"

_ANSWER = re.compile(r"^\s*ANSWER:[ \t]*(\S.*?)\s*$", re.MULTILINE)
_WORDS = ("amber basalt cedar delta ember fjord garnet harbor indigo juniper kestrel lagoon "
          "marble nectar onyx prairie quartz russet saffron tundra umber violet willow zephyr").split()


# ---------------------------------------------------------------- fixture

def _scatter(rng: random.Random, facts: list[str], n_filler: int) -> str:
    """Place one fact at a random point inside each of len(facts) equal strata."""
    lines = [f"Log {i:05d}: routine {rng.choice(_WORDS)} check, nothing to record."
             for i in range(n_filler)]
    step = n_filler // len(facts)
    spots = [k * step + rng.randrange(step) for k in range(len(facts))]
    for spot, fact in sorted(zip(spots, facts), reverse=True):
        lines.insert(spot, fact)
    return "\n".join(lines)


def _item(op: str, index: int, seed: int, n_filler: int) -> dict:
    rng = random.Random(f"{seed}:{op}:{index}")
    if op in ("count", "sum"):
        target, other = rng.sample(_WORDS, 2)
        n = rng.randint(5, 12)
        values = [rng.randint(11, 99) for _ in range(n)]
        facts = [f"Shipment record: depot {target} received {v} crates." for v in values]
        facts += [f"Shipment record: depot {other} received {rng.randint(11, 99)} crates."
                  for _ in range(6)]
        if op == "count":
            question = f"How many shipment records are there for depot {target}?"
            gold: object = n
        else:
            question = f"What is the total number of crates received by depot {target}?"
            gold = sum(values)
        form = "a single integer"
    else:
        words = rng.sample(_WORDS, 12)
        shared, only_a, only_b = words[:4], words[4:8], words[8:]
        facts = [f"Roster note: team Alpha holds the {w} badge." for w in shared + only_a]
        facts += [f"Roster note: team Beta holds the {w} badge." for w in shared + only_b]
        if op == "union":
            question = "List every badge held by team Alpha or team Beta."
            gold = sorted(words)
        else:
            question = "List every badge held by both team Alpha and team Beta."
            gold = sorted(shared)
        form = "a comma-separated list"
    rng.shuffle(facts)
    prompt = (f"{_scatter(rng, facts, n_filler)}\n\nQuestion: {question}\n"
              f"Finish with one line 'ANSWER: <{form}>'.")
    return {"item_id": f"agg-{op}-{index:02d}", "op": op, "prompt": prompt, "gold": gold,
            "facts": facts}


def build_fixture(per_op: int = ITEMS_PER_OP, seed: int = SEED,
                  n_filler: int = FILLER_LINES) -> list[dict]:
    return [_item(op, i, seed, n_filler) for op in OPS for i in range(per_op)]


# ---------------------------------------------------------------- scoring

def terminal_answer(output: object) -> str | None:
    """Last 'ANSWER:' line, only if nothing but whitespace follows it."""
    if not isinstance(output, str):
        return None
    matches = list(_ANSWER.finditer(output))
    if not matches or output[matches[-1].end():].strip():
        return None
    return matches[-1].group(1)


def score_answer(item: dict, answer: str) -> dict:
    """exact, set precision/recall/F1 (numeric items: all equal to exact)."""
    if item["op"] in ("count", "sum"):
        text = answer.strip().rstrip(".").replace(",", "")
        hit = float(bool(re.fullmatch(r"-?\d+", text)) and int(text) == item["gold"])
        return {"exact": hit, "precision": hit, "recall": hit, "f1": hit}
    got = {p.strip(" .'\"").lower() for p in re.split(r"[,;]", answer)} - {""}
    gold = set(item["gold"])
    tp = len(got & gold)
    precision = tp / len(got) if got else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"exact": float(got == gold), "precision": precision, "recall": recall, "f1": f1}


def unfinished_reasons(record: dict) -> list[str]:
    """Why an episode did not terminate normally; empty list means it finished."""
    reasons = []
    finish = record.get("finish_reason")
    if finish == "length":
        reasons.append("length")
    elif finish not in NORMAL_FINISH:
        reasons.append("abnormal_finish")  # timeout, context limit, error, absent
    if record.get("hit_max_steps") is not False:
        reasons.append("max_steps")  # an absent flag is not evidence of termination
    if terminal_answer(record.get("output")) is None:
        reasons.append("missing_terminal_answer")
    return reasons


def classify(item: dict, record: dict) -> dict:
    reasons = unfinished_reasons(record)
    zero = {"exact": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if reasons:
        return {"status": UNFINISHED, "reasons": reasons, **zero}
    scores = score_answer(item, terminal_answer(record["output"]))
    return {"status": CORRECT if scores["exact"] else WRONG, "reasons": [], **scores}


def _classify_arm(fixture: list[dict], records: list[dict], arm: str) -> dict:
    by_id = {r.get("item_id"): r for r in records}
    ids = [i["item_id"] for i in fixture]
    if len(by_id) != len(records) or len(set(ids)) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"{arm}: records must cover each fixture item exactly once")
    return {i["item_id"]: classify(i, by_id[i["item_id"]]) for i in fixture}


def non_termination_rate(rows: list[dict]) -> float:
    if not rows:
        raise ValueError("no episodes")
    return sum(r["status"] == UNFINISHED for r in rows) / len(rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summary(rows: list[dict]) -> dict:
    done = [r for r in rows if r["status"] != UNFINISHED]
    return {
        "n": len(rows),
        "counts": {s: sum(r["status"] == s for r in rows) for s in (CORRECT, WRONG, UNFINISHED)},
        "accuracy_all": _mean([r["exact"] for r in rows]),
        "accuracy_finished": _mean([r["exact"] for r in done]),
        "mean_set_recall": _mean([r["recall"] for r in rows]),
        "mean_f1": _mean([r["f1"] for r in rows]),
        "non_termination_rate": non_termination_rate(rows),
    }


# ---------------------------------------------------------------- gate

def evaluate_inf59_gate(candidate: list[dict], baseline: list[dict], fixture: list[dict] | None = None,
                        *, max_drop: float = MAX_AGG_DROP,
                        max_nonterm_rate: float = MAX_NONTERM_RATE,
                        max_nonterm_delta: float = MAX_NONTERM_DELTA) -> dict:
    """Compare a candidate with the paired full-KV baseline. Any doubt is a FAIL.

    Thresholds may be tightened, never loosened.
    """
    fixture = build_fixture() if fixture is None else fixture
    try:
        for value, ceiling in ((max_drop, MAX_AGG_DROP), (max_nonterm_rate, MAX_NONTERM_RATE),
                               (max_nonterm_delta, MAX_NONTERM_DELTA)):
            if not (math.isfinite(value) and 0.0 <= value <= ceiling):
                raise ValueError(f"threshold {value} outside [0, {ceiling}]")
        if len(fixture) < MIN_GATE_ITEMS or {i["op"] for i in fixture} != set(OPS):
            raise ValueError(f"gate needs >= {MIN_GATE_ITEMS} items covering {OPS}")
        cand = _classify_arm(fixture, candidate, "candidate")
        base = _classify_arm(fixture, baseline, "baseline")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"verdict": "FAIL", "failures": [f"invalid_input: {exc}"]}

    c, b = _summary(list(cand.values())), _summary(list(base.values()))
    paired = [k for k in cand if UNFINISHED not in (cand[k]["status"], base[k]["status"])]
    drop_all = b["accuracy_all"] - c["accuracy_all"]
    drop_finished = (_mean([base[k]["exact"] for k in paired])
                     - _mean([cand[k]["exact"] for k in paired])) if paired else 1.0
    delta = c["non_termination_rate"] - b["non_termination_rate"]
    eps = 1e-9
    failures = []
    if b["accuracy_all"] < MIN_BASELINE_ACCURACY - eps:
        failures.append("baseline_uninformative")
    if drop_finished > max_drop + eps:
        failures.append("aggregation_accuracy_drop_finished")
    if drop_all > max_drop + eps:
        failures.append("aggregation_accuracy_drop_all")
    if c["non_termination_rate"] > max_nonterm_rate + eps:
        failures.append("non_termination_rate")
    if delta > max_nonterm_delta + eps:
        failures.append("delta_non_termination_rate")
    return {"verdict": "FAIL" if failures else "PASS", "failures": failures,
            "candidate": c, "baseline": b, "n_paired_finished": len(paired),
            "aggregation_accuracy_drop_finished": drop_finished,
            "aggregation_accuracy_drop_all": drop_all,
            "delta_non_termination_rate": delta}


# ---------------------------------------------------------------- MEMENTO pre-registration

_PREREG = {
    "schema": "inf59.memento_prereg.v1",
    "blocked_on": "EA-POOL-SCREEN",
    "model": "Qwen3.8-27B-Q8_0",
    "eviction_unit": "whole_position",
    "keep_ratio": 0.8,
    "seed": SEED,
    "arms": ["FULL", "EA", "EA_POOLED_BEST", "RANDOM_SPAN64", "MEMENTO_POS"],
    "pooled_arm_candidates": ["P7", "P15", "P63", "CE10"],
    "tasks": {"retrieval_am_port_2b": 60, "multi_fact_aggregation": len(OPS) * ITEMS_PER_OP},
    "gate": {"max_aggregation_drop": MAX_AGG_DROP, "max_nonterm_rate": MAX_NONTERM_RATE,
             "max_nonterm_delta": MAX_NONTERM_DELTA,
             "min_baseline_accuracy": MIN_BASELINE_ACCURACY},
    "futility": {"paired_against": "EA", "metric": "teacher_forced_kl_vs_FULL",
                 "first_n_prefixes": 12, "stop_if_memento_wins_at_most": 6,
                 "interim_paired_items": 30, "interim_against": "EA_POOLED_BEST",
                 "stop_if_net_items_at_most": -4},
    "go": {"max_retrieval_items_below_full": 3, "aggregation_nonterm_gate": "PASS",
           "min_net_items_over_pooled": 4, "sign_test_one_sided_p_max": 0.05},
    "otherwise": "DROP",
}
_EXECUTION_KEYS = ("ea_pool_screen_receipt_sha256", "pooled_arm")


def build_memento_prereg() -> dict:
    return {**copy.deepcopy(_PREREG), **{k: None for k in _EXECUTION_KEYS}}


def _same(a: object, b: object) -> bool:
    """Equality that does not let True pass for 1."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def validate_memento_prereg(manifest: object, *, for_execution: bool = False) -> list[str]:
    """Return errors (empty = valid). Execution also needs the filed EA-POOL-SCREEN result."""
    if not isinstance(manifest, dict):
        return ["manifest is not an object"]
    expected = set(_PREREG) | set(_EXECUTION_KEYS)
    errors = [f"missing field: {k}" for k in sorted(expected - set(manifest))]
    errors += [f"unknown field: {k}" for k in sorted(set(manifest) - expected, key=str)]
    errors += [f"frozen field changed: {k}" for k, v in _PREREG.items()
               if k in manifest and not _same(manifest[k], v)]
    sha = manifest.get("ea_pool_screen_receipt_sha256")
    arm = manifest.get("pooled_arm")
    if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
        errors.append("ea_pool_screen_receipt_sha256 is not a sha256")
    if arm is not None and arm not in _PREREG["pooled_arm_candidates"]:
        errors.append("pooled_arm is not a registered candidate")
    if for_execution and (sha is None or arm is None):
        errors.append("execution blocked: EA-POOL-SCREEN receipt and pooled_arm required")
    return errors


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fixture", help="print fixture items as JSONL")
    gate = sub.add_parser("gate", help="gate candidate JSONL against full-KV JSONL")
    gate.add_argument("candidate", type=Path)
    gate.add_argument("baseline", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "fixture":
        for item in build_fixture():
            print(json.dumps(item))
        return 0
    arms = [[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            for p in (args.candidate, args.baseline)]
    result = evaluate_inf59_gate(*arms)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
