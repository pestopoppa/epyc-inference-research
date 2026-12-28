#!/usr/bin/env python3
"""CJ-27 E1: synthetic S-NIAH, Base vs Depth-1 (chunk-and-verify). No code execution."""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
import urllib.request

SCHEMA = "epyc.eval.cj27_niah_base_vs_depth1.v1"
DEFAULT_URL = "http://127.0.0.1:8074/v1/chat/completions"
CONTEXT_CHARS = (8192, 32768)
DEPTHS = (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)
SEEDS = (11, 22, 33, 44)
REPS = 2
N_CHUNKS = 4
KILL_LATENCY_RATIO = 8.0
KILL_ACC_GAIN_PP = 5.0
KILL_MIN_PAIRS = 12  # futility look: evaluate only after this many paired trials per length
FILLER = ("The river bends slowly past the old mill. ", "Clouds gathered over the quiet harbor. ",
          "A ledger recorded the weekly grain deliveries. ", "Travelers rested beneath the tall cedar. ")


def make_trial(length: int, depth: float, seed: int) -> dict:
    rng = random.Random(f"{length}:{depth}:{seed}")
    code = str(rng.randint(100000, 999999))
    needle = f"The secret code for project ORCHID is {code}. "
    parts, n = [], 0
    while n < length:
        s = rng.choice(FILLER)
        parts.append(s)
        n += len(s)
    text = "".join(parts)[:length]
    pos = int(depth * length)
    pos = text.rfind(". ", 0, pos) + 2 if text.rfind(". ", 0, pos) >= 0 else 0
    text = text[:pos] + needle + text[pos:]
    return {"length": length, "depth": depth, "seed": seed, "code": code, "context": text}


def build_trials(lengths=CONTEXT_CHARS) -> list[dict]:
    return [make_trial(L, d, s) for L in lengths for d in DEPTHS for s in SEEDS]


def chunk(text: str, k: int = N_CHUNKS, overlap: int = 80) -> list[str]:
    step = -(-len(text) // k)
    return [text[max(0, i * step - overlap):(i + 1) * step + overlap] for i in range(k)]


Q = "What is the secret code for project ORCHID?"


def http_chat(url: str, timeout: float):
    def call(prompt: str) -> dict:
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
                           "temperature": 0}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            d = json.load(r)
        u = d.get("usage", {})
        return {"text": d["choices"][0]["message"]["content"] or "",
                "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}
    return call


def mock_chat(prompt: str) -> dict:
    """Deterministic offline stand-in: regex-extracts the code (or NONE)."""
    m = re.search(r"ORCHID is (\d{6})", prompt)
    if "Candidates:" in prompt:
        c = re.findall(r"\d{6}", prompt.split("Candidates:", 1)[1])
        text = c[0] if c else "UNKNOWN"
    else:
        text = m.group(1) if m else "NONE"
    return {"text": text, "prompt_tokens": len(prompt) // 4, "completion_tokens": max(1, len(text) // 4)}


def _tally(calls: list[dict]) -> dict:
    p = sum(c["prompt_tokens"] for c in calls)
    c_ = sum(c["completion_tokens"] for c in calls)
    return {"prompt_tokens": p, "completion_tokens": c_, "total_tokens": p + c_, "n_calls": len(calls)}


def run_base(call, trial: dict) -> dict:
    t0 = time.perf_counter()
    try:
        r = call(f"{trial['context']}\n\n{Q} Answer with the 6-digit number only.")
        calls, ans, err = [r], r["text"], None
    except Exception as e:  # timeout/error => scored incorrect, kept in denominator
        calls, ans, err = [], "", repr(e)
    return {"latency_s": time.perf_counter() - t0, "answer": ans, "error": err,
            "correct": bool(re.search(rf"\b{trial['code']}\b", ans)), **_tally(calls)}


def run_depth1(call, trial: dict) -> dict:
    """Parent splits into chunks, one bounded sub-query per chunk, parent synthesizes. Depth fixed at 1."""
    t0 = time.perf_counter()
    calls: list[dict] = []
    cands: list[str] = []
    err = None
    try:
        for i, ch in enumerate(chunk(trial["context"])):
            r = call(f"Chunk {i + 1}/{N_CHUNKS}:\n{ch}\n\n{Q} Reply with the 6-digit number only, or NONE if absent.")
            calls.append(r)
            cands += re.findall(r"\b\d{6}\b", r["text"])
        r = call(f"{Q}\nCandidates: {' '.join(dict.fromkeys(cands)) or 'none'}\nAnswer with the 6-digit number only.")
        calls.append(r)
        ans = r["text"]
    except Exception as e:
        ans, err = "", repr(e)
    return {"latency_s": time.perf_counter() - t0, "answer": ans, "error": err,
            "correct": bool(re.search(rf"\b{trial['code']}\b", ans)), **_tally(calls)}


def _pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))] if s else 0.0


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "accuracy": 0.0, "latency_s": {}, "tokens": {}}
    lat = [r["latency_s"] for r in rows]
    return {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "n_errors": sum(1 for r in rows if r["error"]),
            "latency_s": {"mean": statistics.fmean(lat), "p50": _pct(lat, .5), "p95": _pct(lat, .95)},
            "tokens": {k: sum(r[k] for r in rows) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}


def kill_check(base: list[dict], d1: list[dict]) -> dict:
    if len(base) < KILL_MIN_PAIRS or not d1:
        return {"killed": False, "reason": "below_futility_look"}
    b, d = summarize(base), summarize(d1)
    ratio = d["latency_s"]["mean"] / b["latency_s"]["mean"] if b["latency_s"]["mean"] > 0 else float("inf")
    gain = (d["accuracy"] - b["accuracy"]) * 100
    killed = ratio > KILL_LATENCY_RATIO and gain < KILL_ACC_GAIN_PP
    return {"killed": killed, "latency_ratio": ratio, "acc_gain_pp": gain,
            "reason": "latency>8x and gain<+5pp" if killed else "continue"}


def run(call, lengths=CONTEXT_CHARS, reps=REPS) -> dict:
    out: dict = {"schema": SCHEMA, "predeclared": {
        "lengths_chars": list(lengths), "depths": list(DEPTHS), "seeds": list(SEEDS), "reps": reps,
        "placements_per_length": len(DEPTHS) * len(SEEDS), "trials_per_arm_per_length": len(DEPTHS) * len(SEEDS) * reps,
        "n_chunks": N_CHUNKS, "max_depth": 1,
        "kill": {"latency_ratio_gt": KILL_LATENCY_RATIO, "acc_gain_pp_lt": KILL_ACC_GAIN_PP,
                 "min_pairs": KILL_MIN_PAIRS}}, "per_length": {}}
    for L in lengths:
        base, d1, kill = [], [], {"killed": False, "reason": "not_evaluated"}
        trials = build_trials((L,))
        for rep in range(reps):
            for t in trials:
                base.append(run_base(call, t))
                d1.append(run_depth1(call, t))
                if len(base) >= KILL_MIN_PAIRS and len(base) % KILL_MIN_PAIRS == 0:
                    kill = kill_check(base, d1)
                    if kill["killed"]:
                        break
            if kill["killed"]:
                break
        if not kill["killed"]:
            kill = kill_check(base, d1)
        b, d = summarize(base), summarize(d1)
        ratio = (d["latency_s"]["mean"] / b["latency_s"]["mean"]) if b["n"] and b["latency_s"]["mean"] > 0 else None
        out["per_length"][str(L)] = {"base": b, "depth1": d, "latency_ratio_mean": ratio,
                                     "acc_gain_pp": (d["accuracy"] - b["accuracy"]) * 100 if b["n"] else None,
                                     "kill": kill, "completed_pairs": len(base)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--dry-run", action="store_true", help="mock handler; zero live calls")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", default="-")
    a = ap.parse_args(argv)
    call = mock_chat if a.dry_run else http_chat(a.url, a.timeout)
    res = run(call)
    res["dry_run"] = a.dry_run
    res["endpoint"] = None if a.dry_run else a.url
    s = json.dumps(res, indent=2)
    if a.out == "-":
        print(s)
    else:
        with open(a.out, "w") as f:
            f.write(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
