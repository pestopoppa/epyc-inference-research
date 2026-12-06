#!/usr/bin/env python3
"""Offline-capable Qwen4 sampler experiment; input and output are JSON/JSONL.

Tasks contain task_id and messages; the harness endpoint must return a JSON
object with a boolean resolved field and usage.completion_tokens. A tap file
contains the actual intercepted request bodies, one JSON object per line.
"""
import argparse
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

ARMS = {f"t{t}_p{p}": {"temperature": t, "top_p": 0.95, "top_k": 20, "min_p": p}
        for t in (1.0, 0.6, 0.2) for p in (0.0, 0.1)}
LANE_REFERENCE = {"temperature": 0.3, "top_k": 40, "repeat_penalty": 1.1}
OFFICIAL = "t1.0_p0.0"
FIELDS = ("temperature", "top_p", "min_p", "top_k")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def post(url, body, timeout=610):
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, text = response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        status, text = error.code, error.read().decode(errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        status, text = None, str(error)
    return {"http_status": status, "wall_s": time.monotonic() - start, "response_text": text}


def tap_check(records, expected):
    if len(records) != 10:
        raise ValueError("tap must contain exactly 10 intercepted requests")
    turns = [{field: record.get(field) for field in FIELDS} for record in records]
    return {"turns": turns, "expected": expected,
            "matches": all(all(row[k] == expected[k] for k in FIELDS) for row in turns)}


def reasoning_off_probe(url, model):
    return post(url, {"model": model, "messages": [{"role": "user", "content": "Hello"}],
                      "chat_template_kwargs": {"enable_thinking": False}})


def is_hang(row):
    return row["wall_s"] > 600 or row["output_tokens"] > 30000


def screen(rows):
    result = {}
    for arm in ARMS:
        calls = [r for r in rows if r["arm"] == arm]
        if len(calls) != 48 or len({r["task_id"] for r in calls}) != 48:
            raise ValueError(f"{arm} requires 48 distinct screen tasks")
        n = sum(is_hang(r) for r in calls)
        result[arm] = {"hangs": n, "denominator": len(calls), "hang_rate": n / len(calls)}
    return {"arms": result, "dropped_arms": [a for a, r in result.items() if r["hang_rate"] > .10],
            "surviving_arms": [a for a, r in result.items() if r["hang_rate"] <= .10]}


def paired_ci(a, b, iterations=10000):
    """Bootstrap task-level majority differences, resampling paired tasks."""
    diffs = [a[k] - b[k] for k in sorted(a)]
    if not diffs or set(a) != set(b):
        raise ValueError("paired task sets must match and be nonempty")
    rng = random.Random(0)
    samples = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs)
                     for _ in range(iterations))
    return [samples[int(.025 * (iterations - 1))], samples[int(.975 * (iterations - 1))]]


def score(rows, screened, tap, probe, tasks=198, attempts=3):
    survivors = screened["surviving_arms"]
    if OFFICIAL not in survivors:
        raise ValueError("official control did not survive; paired comparison unavailable")
    grouped = {}
    for arm in survivors:
        calls = [r for r in rows if r["arm"] == arm]
        by_task = {}
        for r in calls:
            if not isinstance(r.get("resolved"), bool):
                raise ValueError("resolved must be a boolean")
            by_task.setdefault(r["task_id"], []).append(r)
        if len(by_task) != tasks or any(len(v) != attempts or len({r['attempt'] for r in v}) != attempts for v in by_task.values()):
            raise ValueError(f"{arm}: incomplete or duplicate task attempts")
        grouped[arm] = by_task
    control = {k: int(sum(r["resolved"] for r in v) > attempts / 2)
               for k, v in grouped[OFFICIAL].items()}
    results = {}
    for arm, by_task in grouped.items():
        majority = {k: int(sum(r["resolved"] for r in v) > attempts / 2) for k, v in by_task.items()}
        ci = paired_ci(majority, control)
        calls = [r for v in by_task.values() for r in v]
        results[arm] = {"sampler": ARMS[arm], "resolved_rate": statistics.mean(majority.values()),
                        "paired_difference": statistics.mean(majority.values()) - statistics.mean(control.values()),
                        "paired_ci_95": ci, "task_denominator": len(by_task),
                        "hang_rate": sum(is_hang(r) for r in calls) / len(calls),
                        "call_denominator": len(calls),
                        "mean_output_tokens": statistics.mean(r["output_tokens"] for r in calls),
                        "mean_wall_s": statistics.mean(r["wall_s"] for r in calls)}
    futile = []
    for t in (1.0, 0.6, 0.2):
        a, b = f"t{t}_p0.0", f"t{t}_p0.1"
        if a in grouped and b in grouped:
            keys = sorted(grouped[a])[:100]
            if len(keys) >= 100:
                def rate(arm):
                    return statistics.mean(sum(r['resolved'] for r in grouped[arm][k]) > attempts / 2 for k in keys)
                if abs(rate(a) - rate(b)) < .03 - 1e-12:
                    futile.append(b)
    eligible = [a for a in survivors if a not in futile and a != OFFICIAL
                and results[a]["paired_ci_95"][0] > 0]
    selected = max(eligible, key=lambda a: results[a]["resolved_rate"], default=OFFICIAL)
    return {"schema": "harness-qwen4-sampler-ab.v1", "tap_check": tap,
            "reasoning_off_probe": probe, "screen": screened, "futility_dropped_arms": futile,
            "selected_default_sampler": ARMS[selected], "selected_arm": selected,
            "kept_official_default": selected == OFFICIAL,
            "dropped_arms": screened["dropped_arms"], "arm_results": results}


def run_tasks(url, model, tasks, arms, attempts, require_resolved=True, timeout=610):
    rows = []
    for task in tasks:
        for attempt in range(attempts):
            for arm in arms:
                body = {"model": model, "messages": task["messages"], "seed": attempt, **ARMS[arm]}
                result = post(url, body, timeout=timeout)
                try:
                    payload = json.loads(result["response_text"])
                except ValueError:
                    payload = {}
                if result["http_status"] is None:
                    rows.append({
                        "task_id": task["task_id"], "attempt": attempt, "arm": arm,
                        "resolved": False, "timed_out": True,
                        "wall_s": max(result["wall_s"], 600.01), "output_tokens": 0,
                        "error": result["response_text"],
                    })
                    continue
                if result["http_status"] != 200:
                    raise ValueError(f"endpoint error on {task['task_id']}: {result}")
                if require_resolved and not isinstance(payload.get("resolved"), bool):
                    raise ValueError(f"harness failed to score {task['task_id']}: {result}")
                usage = payload.get("usage") or {}
                rows.append({
                    "task_id": task["task_id"], "attempt": attempt, "arm": arm,
                    "resolved": bool(payload.get("resolved", False)),
                    "timed_out": False, "wall_s": result["wall_s"],
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tap-check", "reasoning-off-probe", "hang-screen", "full-ab", "score"])
    parser.add_argument("--url")
    parser.add_argument("--model", default="Qwen4-35B-A3B-Q8_0")
    parser.add_argument("--input", help="JSONL tasks, call results, or captured tap requests")
    parser.add_argument("--screen", help="screen JSON receipt")
    parser.add_argument("--tap", help="tap-check JSON receipt")
    parser.add_argument("--probe", help="reasoning-off JSON receipt")
    parser.add_argument("--arm", choices=ARMS, default=OFFICIAL)
    parser.add_argument("--tasks", type=int, default=198)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    def load(path):
        return json.loads(Path(path).read_text())
    if args.command == "tap-check":
        result = tap_check(read_jsonl(args.input), ARMS[args.arm])
    elif args.command == "reasoning-off-probe":
        result = reasoning_off_probe(args.url, args.model)
    elif args.command == "hang-screen":
        rows = read_jsonl(args.input)
        if args.url:
            rows = run_tasks(args.url, args.model, rows, ARMS, 1, require_resolved=False)
        result = screen(rows)
    else:
        screened = load(args.screen)
        rows = read_jsonl(args.input)
        if args.command == "full-ab":
            rows = run_tasks(args.url, args.model, rows, screened["surviving_arms"], args.attempts)
        result = score(rows, screened, load(args.tap), load(args.probe), args.tasks, args.attempts)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
