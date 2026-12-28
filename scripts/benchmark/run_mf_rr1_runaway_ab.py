#!/usr/bin/env python3
"""Read-only baseline census and paired native chat-completions retry evaluation."""

import argparse
import ast
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path("/mnt/raid0/llm/epyc-orchestrator")
POOL = Path("/workspace/repos/epyc-inference-research/benchmarks/prompts/question_pool.jsonl")
SCHEMA = "epyc.benchmarks.mf_rr1_runaway_ab.v1"
BLOCKED_PORTS = {8000, 8070, 8074}
ARMS = {"A": False, "B": True}
RETRY_SUFFIX = (
    "\n\n[SYSTEM: The previous response reached its output-token limit "
    "before producing an executable action or tool call. Thinking is "
    "disabled for this retry. In one concise action, emit the next "
    "executable REPL action or FINAL(...). Do not explain or include "
    "reasoning prose.]"
)
ERROR_REASONS = {
    "exception", "error", "timeout", "read_timeout", "read_timeout_partial",
    "request_error", "http_error", "server_error",
}

sys.path.insert(0, str(ROOT))
from scripts.benchmark.debug_scorer import score_answer
from src.graph.helpers import (
    _backend_infra_sentinel,
    _has_executable_action_or_tool,
)
from src.prompt_builders import extract_code_from_response


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def is_cutoff(reason, fields, cap=None, tokens=None):
    if reason in {"length", "max_tokens", "max_output_tokens"}:
        return True
    if any(fields.get(k) is True for k in ("max_tokens_truncated", "truncated_by_max_tokens")):
        return True
    if reason and reason != "missing" and reason != "unknown":
        return False
    if type(cap) is int and cap > 0 and type(tokens) is int and tokens >= cap:
        return True
    return None


def census_turn(row, serving):
    result = row.get("result") or {}
    request = row.get("request") or {}
    if serving and (
        row.get("dispatched") is False
        or result.get("success") is False
        or row.get("outcome") not in {None, "ok"}
    ):
        return None
    raw = row.get("raw_output", result.get("output"))
    if isinstance(raw, str) and _backend_infra_sentinel(raw):
        return None
    transport = row.get("native_inference_transport")
    if transport == "mock" or result.get("mock") is True:
        return None
    reason = (
        row.get("native_completion_reason_primary") or row.get("finish_reason")
        or result.get("finish_reason") or result.get("completion_reason")
        or row.get("completion_reason")
    )
    if reason in ERROR_REASONS:
        return None
    cutoff = is_cutoff(
        reason, row | result,
        row.get("effective_output_cap") or row.get("requested_output_cap")
        or row.get("max_tokens") or request.get("n_tokens"),
        row.get("native_output_tokens_primary") or row.get("completion_tokens")
        or result.get("tokens_generated"),
    )
    meta = {"completion_reason": reason, "tool_calls": row.get("tool_calls") or result.get("tool_calls")}
    if any(row.get(k) for k in ("extracted_code", "has_final", "dsl_call_substring_signal")) or _has_executable_action_or_tool(raw if isinstance(raw, str) else "", meta):
        action = True
    elif (
        isinstance(raw, str) and row.get("raw_output_truncated") is not True
        and (row.get("trace_schema") or len(raw) < 4000)
    ):
        action = False
    else:
        action = None
    if cutoff is False or action is True:
        return "negative"
    if cutoff is True:
        return "positive" if action is False else "cutoff_action_unknown"
    return "cutoff_unknown"


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def census(root=ROOT):
    files = sorted(
        p for p in (root / "data/bep_sandbox").glob("*/traces/*.jsonl")
        if not p.parent.parent.name.startswith("INVALID-")
        and "stub" not in p.parent.parent.name.lower()
        and "stub" not in p.name.lower()
    )
    serving = root / "logs/serving_calls/serving_calls.jsonl"
    groups = {"bep_traces": files, "serving_calls": [serving] if serving.is_file() else []}
    by_source = {}
    for source, paths in groups.items():
        counts = {"positive": 0, "negative": 0, "cutoff_unknown": 0, "cutoff_action_unknown": 0, "skipped": 0}
        for path in paths:
            for row in jsonl(path):
                status = census_turn(row, serving=source == "serving_calls")
                counts[status or "skipped"] += 1
        by_source[source] = dict(files=len(paths), **counts)
    totals = {key: sum(group[key] for group in by_source.values()) for key in counts}
    eligible = totals["positive"] + totals["negative"]
    observed = eligible + totals["cutoff_unknown"] + totals["cutoff_action_unknown"]
    return {
        "numerator": totals["positive"], "denominator": eligible,
        "cutoff_without_code_rate": rate(totals["positive"], eligible),
        "observed_turns": observed,
        "observed_rate_lower_bound": rate(totals["positive"], observed),
        "unknown_turns": observed - eligible, "sources": by_source,
    }


def select_items(path, count, seed):
    # AIME problems and Python output prediction use deterministic text scoring.
    groups = {"aime25": {}, "cruxeval": {}}
    for item in jsonl(path):
        suite = item.get("suite")
        if (
            suite in groups and item.get("scoring_method") == "exact_match"
            and item.get("expected") is not None and item.get("prompt") and item.get("id")
            and (suite != "cruxeval" or item["id"].startswith("cruxeval_output_"))
        ):
            groups[suite][item["id"]] = item
    rng = random.Random(seed)
    selected = []
    for suite, quota in zip(groups, ((count + 1) // 2, count // 2)):
        candidates = groups[suite]
        if len(candidates) < quota:
            raise ValueError(f"{suite} has {len(candidates)} eligible items, need {quota}")
        selected.extend(candidates[key] for key in rng.sample(sorted(candidates), quota))
    rng.shuffle(selected)
    return selected


def make_payload(item, model, max_tokens, seed):
    context = item.get("context")
    prompt = (context + "\n\n" if context else "") + item["prompt"]
    return {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "seed": seed, "stream": False,
    }


def finish(payload, send):
    response = send(payload)
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reason = choice.get("finish_reason")
    meta = {"completion_reason": reason, "tool_calls": message.get("tool_calls")}
    if message.get("function_call"):
        meta["tool_calls"] = [message["function_call"]]
    usage = response.get("usage") or {}
    return {
        "finish_reason": reason, "content": content,
        "action": _has_executable_action_or_tool(content, meta),
        "error": response.get("error") or _backend_infra_sentinel(content) or reason in ERROR_REASONS,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def score(item, content):
    # The retry contract emits FINAL(...). Unwrap a literal without executing it.
    try:
        tree = ast.parse(extract_code_from_response(content))
    except (SyntaxError, ValueError):
        tree = None
    if tree:
        for stmt in reversed(tree.body):
            call = stmt.value if isinstance(stmt, ast.Expr) else None
            if (
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "FINAL" and len(call.args) == 1
                and isinstance(call.args[0], ast.Constant)
            ):
                content = str(call.args[0].value)
                break
    config = dict(item.get("scoring_config") or {})
    if item["suite"] == "aime25" and config.get("extract_patterns"):
        # The pool's legacy pattern-list config is not consumed by debug_scorer.
        config["extract_pattern"] = config["extract_patterns"][0]
    return bool(score_answer(content, item["expected"], item["scoring_method"], config))


def trial(item, arm, payload, send):
    start = time.monotonic()
    primary = finish(payload, send)
    if primary["error"]:
        raise RuntimeError(f"primary inference failed for {item['id']}: {primary['error']}")
    cutoff = primary["finish_reason"] == "length" and not primary["action"]
    triggered = ARMS[arm] and cutoff
    final = primary
    retry = None
    retry_error = None
    if triggered:
        retry_payload = payload | {
            "messages": [{"role": "user", "content": payload["messages"][0]["content"] + RETRY_SUFFIX}],
            "chat_template_kwargs": {"enable_thinking": False}, "stop": ["\n```\n"],
        }
        try:
            retry = finish(retry_payload, send)
            if retry["error"]:
                retry_error = str(retry["error"])
            else:
                final = retry
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as exc:
            retry_error = f"{type(exc).__name__}: {exc}"
    calls = [primary] + ([retry] if retry else [])
    return {
        "arm": arm, "item_id": item["id"], "reasoning_runaway_retry": ARMS[arm],
        "primary_finish_reason": primary["finish_reason"], "finish_reason": final["finish_reason"],
        "primary_cutoff_without_code": cutoff,
        "cutoff_without_code": final["finish_reason"] == "length" and not final["action"],
        "retry_triggered": triggered, "retry_rescued": final is not primary and final["action"],
        "retry_error": retry_error, "correct": score(item, final["content"]),
        "wall_s": time.monotonic() - start,
        **{
            key: sum(call[key] for call in calls)
            if not (triggered and retry is None) and all(type(call[key]) is int for call in calls)
            else None
            for key in ("prompt_tokens", "completion_tokens")
        },
    }


def summarize(rows, items):
    arms = {}
    for arm, enabled in ARMS.items():
        trials = [r for (a, _), r in rows.items() if arm == a]
        arms[arm] = {
            "reasoning_runaway_retry": enabled,
            "n": len(trials),
            "accuracy": rate(sum(r["correct"] for r in trials), len(trials)),
            "cutoff_without_code_rate": rate(sum(r["cutoff_without_code"] for r in trials), len(trials)),
            "primary_cutoff_without_code_rate": rate(
                sum(r["primary_cutoff_without_code"] for r in trials), len(trials)
            ),
            "retry_triggered_count": sum(r["retry_triggered"] for r in trials),
            "retry_rescued_count": sum(r["retry_rescued"] for r in trials),
            "wall_s": sum(r["wall_s"] for r in trials),
            **{
                key: sum(r[key] for r in trials)
                if trials and all(r[key] is not None for r in trials) else None
                for key in ("prompt_tokens", "completion_tokens")
            },
        }
    pairs = [
        (rows["A", item["id"]]["correct"], rows["B", item["id"]]["correct"])
        for item in items if all((arm, item["id"]) in rows for arm in ARMS)
    ]
    off_only = pairs.count((True, False))
    on_only = pairs.count((False, True))
    discordant = off_only + on_only
    p_value = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(off_only, on_only) + 1))
                  / (2 ** discordant))
    return {
        "arms": arms, "accuracy_off": arms["A"]["accuracy"], "accuracy_on": arms["B"]["accuracy"],
        "mcnemar": {
            "pairs": len(pairs), "off_only_correct": off_only, "on_only_correct": on_only,
            "both_correct": pairs.count((True, True)), "neither_correct": pairs.count((False, False)),
            "exact_two_sided_p": p_value if pairs else None,
        },
    }


def evaluation(args):
    endpoint = urlsplit(args.url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("--url must be an HTTP(S) endpoint")
    items = select_items(POOL, args.n_items, args.seed)
    settings = {key: getattr(args, key) for key in ("url", "model", "max_tokens", "seed", "timeout", "n_items")}
    fingerprint = hashlib.sha256(
        json.dumps([SCHEMA, settings, items], sort_keys=True).encode()
    ).hexdigest()
    rows = {}
    total = 2 * len(items)
    if not args.dry_run:
        if args.checkpoint and args.checkpoint.exists():
            for row in jsonl(args.checkpoint):
                if row.get("fingerprint") != fingerprint:
                    raise ValueError("checkpoint belongs to a different evaluation")
                key = (row["arm"], row["item_id"])
                if key in rows and row != rows[key]:
                    raise ValueError(f"conflicting checkpoint rows for {key}")
                rows[key] = row
        with httpx.Client(timeout=args.timeout, trust_env=False, follow_redirects=False) as client:
            def send(payload):
                response = client.post(args.url, json=payload)
                response.raise_for_status()
                return response.json()

            for index, item in enumerate(items):
                payload = make_payload(item, args.model, args.max_tokens, args.seed)
                order = ("A", "B") if index % 2 == 0 else ("B", "A")
                for arm in order:
                    key = (arm, item["id"])
                    if key not in rows:
                        row = trial(item, arm, payload, send) | {"fingerprint": fingerprint}
                        if args.checkpoint:
                            with args.checkpoint.open("a") as stream:
                                stream.write(json.dumps(row) + "\n")
                        rows[key] = row
                        if len(rows) % 10 == 0 or len(rows) == total:
                            print(f"{len(rows)}/{total} trials complete", file=sys.stderr)
    return {
        "settings": settings, "fingerprint": fingerprint, "planned_trials": total,
        "items": [{"item_id": item["id"], "suite": item["suite"]} for item in items],
        "trials": [rows[arm, item["id"]] for item in items for arm in ARMS if (arm, item["id"]) in rows],
        **summarize(rows, items),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--census-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8074/v1/chat/completions")
    parser.add_argument("--model", default="DS41F-1214")
    parser.add_argument("--n-items", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.n_items < 1 or args.max_tokens < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--n-items, --max-tokens, and --timeout must be positive")
    if args.out and args.checkpoint and args.out.resolve() == args.checkpoint.resolve():
        parser.error("--out and --checkpoint must be distinct")
    mode = "census-only" if args.census_only else "dry-run" if args.dry_run else "live"
    try:
        receipt = {"schema": SCHEMA, "mode": mode, "baseline_census": census()}
        if not args.census_only:
            receipt.update(evaluation(args))
    except (ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
        parser.exit(1, f"{exc}\n")
    output = json.dumps(receipt, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
