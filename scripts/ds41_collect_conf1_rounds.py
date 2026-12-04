#!/usr/bin/env python3
"""Legacy probability-proxy diagnostic (synthetic only); native collection uses ds41_run_p6_conf1_live.py.

Historical DS41-CONF.1 collector: >= 500 uncensored draft-confidence rounds -> JSONL for ds41_verify_p6_cpu_calib.py --conf-rounds.

A "round" is one draft proposal, logged for EVERY position regardless of any controller decision (uncensored):
  * the draft llama-server (already running, port 18400-18499) is asked for the next token at temperature 0 with
    n_probs=K -> draft top-1 token, its probability p (the confidence) and the top-K distribution (entropy);
  * the target llama-server (already running, port 18400-18499) is asked for its greedy next token on the same prefix;
  * accepted = (draft top-1 == target greedy token). The prefix then advances along the TARGET trajectory, which is
    exactly the sequence greedy speculative decoding would emit, so every round has a defined label.
Prompts are rendered with the pinned chat-template date (chat_template_kwargs {"date_string": DATE}) via /apply-template.

Row schema (consumed by p6.conf1_summary: keys p, accepted, censored):
  {"schema", "round", "prompt_id", "pos", "p", "accepted", "censored": false, "logit_p", "draft_token",
   "target_token", "draft_top_probs", "draft_entropy", "draft_entropy_topk_mass", "target_p", "chat_template_date"}
A row is censored if p is missing/non-finite/outside [0,1] or the acceptance label is undefined; any censored row
makes the run fail (exit 2) and no OK receipt is printed.

--dry-run uses a deterministic synthetic backend (no network), validates request construction and the row schema,
runs p6.conf1_summary on the synthetic rows, and writes nothing unless --out is given explicitly.
This script never launches llama-server and never pins / uses cores itself.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import urllib.request
from pathlib import Path
from typing import Callable

_P6_PATH = Path(__file__).resolve().parent / "ds41_verify_p6_cpu_calib.py"
_spec = importlib.util.spec_from_file_location("ds41_p6_for_conf1", _P6_PATH)
p6 = importlib.util.module_from_spec(_spec)
sys.modules["ds41_p6_for_conf1"] = p6
_spec.loader.exec_module(p6)

SCHEMA = "epyc.ds41.conf1_round.v1"
TASK_ID = "DS41-CONF.1"
MIN_ROUNDS = p6.MIN_CONF_ROUNDS
DEFAULT_DATE = p6.DEFAULT_DATE
DEFAULT_DRAFT_PORT, DEFAULT_TARGET_PORT = 18413, 18412
DEFAULT_OUT = p6.REPO / "data" / "ds41-verify-20261204" / "conf1_rounds.jsonl"
N_PROBS = 10
ROW_KEYS = ("schema", "round", "prompt_id", "pos", "p", "accepted", "censored", "logit_p", "draft_token",
            "target_token", "draft_top_probs", "draft_entropy", "draft_entropy_topk_mass", "target_p",
            "chat_template_date")

PROMPTS = [
    "Explain how a NUMA-aware memory allocator reduces remote DRAM traffic.",
    "Write a short Python function that computes a moving average over a list.",
    "Summarise the trade-offs of speculative decoding with a small draft model.",
    "Describe the roofline model and how arithmetic intensity bounds throughput.",
    "List the steps to profile a memory-bound GEMV kernel on a 96-core CPU.",
    "What is mixture-of-experts routing and why does it complicate batching?",
    "Give a concise proof that the sum of the first n odd numbers is n squared.",
    "Write a haiku about cache lines and then explain its imagery.",
    "Compare MXFP4 and Q4_K quantisation in terms of accuracy and bandwidth.",
    "Explain temperature scaling for calibrating a binary classifier.",
    "Draft an email asking a colleague to review a benchmark methodology.",
    "Describe how a KV cache grows with context length in a transformer.",
]


# ----------------------------------------------------------------------------------------------- pure helpers
def check_ports(draft_port: int, target_port: int) -> tuple[int, int]:
    d, t = p6.check_port(draft_port), p6.check_port(target_port)
    if d == t:
        raise ValueError("draft and target ports must differ")
    return d, t


def template_request(prompt: str, date: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": p6.chat_template_kwargs(date)}


def next_token_request(prefix: str, n_probs: int = N_PROBS, seed: int = 0) -> dict:
    return {"prompt": prefix, "n_predict": 1, "temperature": 0.0, "top_k": 1, "n_probs": int(n_probs),
            "post_sampling_probs": False, "seed": seed, "cache_prompt": True, "samplers": ["top_k"]}


def parse_next_token(resp: dict) -> tuple[str, list[tuple[str, float]]]:
    """Return (greedy token, top-K [(token, prob)]) from a llama-server /completion response (new or legacy format)."""
    cps = resp.get("completion_probabilities") or []
    if cps:
        cp = cps[0]
        if "top_logprobs" in cp:  # new format: logprobs
            top = [(str(e["token"]), math.exp(float(e["logprob"]))) for e in cp["top_logprobs"]]
            tok = str(cp.get("token", top[0][0] if top else ""))
        elif "top_probs" in cp:  # post_sampling_probs=True format
            top = [(str(e["token"]), float(e["prob"])) for e in cp["top_probs"]]
            tok = str(cp.get("token", top[0][0] if top else ""))
        else:  # legacy: {"content", "probs": [{"tok_str", "prob"}]}
            top = [(str(e["tok_str"]), float(e["prob"])) for e in cp.get("probs", [])]
            tok = str(cp.get("content", top[0][0] if top else ""))
        return tok, top
    return str(resp.get("content", "")), []


def entropy_topk(top: list[tuple[str, float]]) -> tuple[float | None, float]:
    """Shannon entropy (nats) over top-K + one residual bucket for the untruncated mass; returns (H, top-K mass)."""
    probs = [max(0.0, p) for _, p in top]
    mass = sum(probs)
    if not probs:
        return None, 0.0
    resid = max(0.0, 1.0 - mass)
    h = -sum(p * math.log(p) for p in [*probs, resid] if p > 0)
    return h, min(mass, 1.0)


def make_row(rnd: int, prompt_id: int, pos: int, draft_tok: str | None, draft_top: list[tuple[str, float]],
             target_tok: str | None, target_top: list[tuple[str, float]], date: str) -> dict:
    p = None
    if draft_tok is not None:
        p = next((q for t, q in draft_top if t == draft_tok), draft_top[0][1] if draft_top else None)
    accepted = None if (draft_tok is None or target_tok is None) else bool(draft_tok == target_tok)
    h, mass = entropy_topk(draft_top)
    tp = next((q for t, q in target_top if t == target_tok), None) if target_tok is not None else None
    ok_p = p is not None and math.isfinite(p) and 0.0 <= p <= 1.0
    return {"schema": SCHEMA, "round": rnd, "prompt_id": prompt_id, "pos": pos,
            "p": float(p) if ok_p else None, "accepted": accepted,
            "censored": bool(not ok_p or accepted is None),
            "logit_p": p6._logit(p) if ok_p else None, "draft_token": draft_tok, "target_token": target_tok,
            "draft_top_probs": [[t, q] for t, q in draft_top], "draft_entropy": h, "draft_entropy_topk_mass": mass,
            "target_p": tp, "chat_template_date": date}


def validate_rows(rows: list[dict], min_rounds: int = MIN_ROUNDS) -> dict:
    bad_schema = [r.get("round") for r in rows if any(k not in r for k in ROW_KEYS) or r.get("schema") != SCHEMA]
    n_cens = sum(1 for r in rows if r.get("censored") or r.get("p") is None or r.get("accepted") is None)
    rounds = [r["round"] for r in rows]
    dupes = len(rounds) - len(set(rounds))
    if bad_schema:
        status = "BAD_SCHEMA"
    elif n_cens:
        status = "CENSORED_ROWS"
    elif dupes:
        status = "DUPLICATE_ROUNDS"
    elif len(rows) < min_rounds:
        status = "INSUFFICIENT_ROUNDS"
    else:
        status = "OK"
    return {"status": status, "n_rounds": len(rows), "n_censored": n_cens, "n_bad_schema": len(bad_schema),
            "n_duplicate_rounds": dupes, "min_rounds": min_rounds}


# ----------------------------------------------------------------------------------------------- backends
Fetch = Callable[[str, str, dict], dict]  # (role "draft"/"target"/"template", path, body) -> json


def http_fetch_factory(draft_port: int, target_port: int, timeout: float = 600) -> Fetch:
    def fetch(role: str, path: str, body: dict) -> dict:
        port = draft_port if role == "draft" else target_port
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    return fetch


def synthetic_fetch_factory(seed: int = 0, vocab: int = 32) -> Fetch:
    """Deterministic fake llama-server: draft agrees with target with probability ~ its own confidence."""
    def fetch(role: str, path: str, body: dict) -> dict:
        if path == "/apply-template":
            return {"prompt": f"<|date:{body['chat_template_kwargs']['date_string']}|>{body['messages'][0]['content']}"}
        h = int(hashlib.sha256(body["prompt"].encode()).hexdigest()[:12], 16)
        rng = random.Random(h ^ seed)
        conf = 0.2 + 0.79 * rng.random()
        tgt = f"t{rng.randrange(vocab)}"
        if role == "target":
            return {"content": tgt, "completion_probabilities": [
                {"token": tgt, "logprob": math.log(0.9), "top_logprobs": [{"token": tgt, "logprob": math.log(0.9)}]}]}
        tok = tgt if rng.random() < conf else f"t{(int(tgt[1:]) + 1) % vocab}"
        alt = f"t{(int(tok[1:]) + 7) % vocab}"
        rest = (1 - conf) / 2
        return {"content": tok, "completion_probabilities": [
            {"token": tok, "logprob": math.log(conf),
             "top_logprobs": [{"token": tok, "logprob": math.log(conf)}, {"token": alt, "logprob": math.log(rest)}]}]}
    return fetch


# ----------------------------------------------------------------------------------------------- collection
def collect(fetch: Fetch, n_rounds: int, date: str, per_prompt: int = 48, n_probs: int = N_PROBS,
            progress: bool = False) -> list[dict]:
    rows: list[dict] = []
    pid = 0
    while len(rows) < n_rounds:
        prompt = PROMPTS[pid % len(PROMPTS)]
        if pid >= len(PROMPTS):
            prompt = f"{prompt} (variant {pid // len(PROMPTS)})"
        prefix = fetch("target", "/apply-template", template_request(prompt, date))["prompt"]
        for pos in range(per_prompt):
            if len(rows) >= n_rounds:
                break
            body = next_token_request(prefix, n_probs, seed=pid)
            d_tok, d_top = parse_next_token(fetch("draft", "/completion", body))
            t_tok, t_top = parse_next_token(fetch("target", "/completion", body))
            rows.append(make_row(len(rows), pid, pos, d_tok, d_top, t_tok, t_top, date))
            if not t_tok:  # target emitted EOS / empty -> next prompt
                break
            prefix += t_tok
        if progress and pid % 4 == 0:
            print(f"[conf1] prompt {pid}: {len(rows)}/{n_rounds} rounds", flush=True)
        pid += 1
    return rows


def native_rows(records: list[dict], date: str) -> list[dict]:
    """Use depth-one verify rounds: every logged confidence has a native label.

    Deeper blocks contain unevaluated tails after the first rejection; these must
    never be converted into negative labels or silently dropped for calibration.
    """
    rows = []
    seen = set()
    for record in records:
        key = (record["round"], record["slot"])
        if key in seen:
            raise ValueError("duplicate native verify round")
        seen.add(key)
        conf, labels, evaluated = record["conf"], record["accepted"], record["evaluated"]
        if record["block"] != 1 or len(conf) != 1 or len(labels) != 1 or evaluated != [1]:
            raise ValueError("native CONF.1 requires uncensored depth-one rounds")
        q, label = conf[0], labels[0]
        if not isinstance(q, (int, float)) or not math.isfinite(q) or not 0 <= q <= 1:
            raise ValueError("invalid native confidence")
        if label not in (0, 1) or record["n_accepted"] != label:
            raise ValueError("invalid native acceptance label")
        rows.append({"schema": "epyc.ds41.conf1_native_round.v1", "round": record["round"],
                     "slot": record["slot"], "n_past": record["n_past"], "p": q,
                     "accepted": bool(label), "censored": False,
                     "confidence_source": "dspark_confidence_head", "chat_template_date": date})
    return rows


def write_jsonl(rows: list[dict], out: Path) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    out.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="synthetic backend, no network; writes only if --out")
    ap.add_argument("--draft-port", type=int, default=DEFAULT_DRAFT_PORT)
    ap.add_argument("--target-port", type=int, default=DEFAULT_TARGET_PORT)
    ap.add_argument("--date", default=DEFAULT_DATE, help="pinned chat-template date string")
    ap.add_argument("--rounds", type=int, default=MIN_ROUNDS)
    ap.add_argument("--per-prompt", type=int, default=48)
    ap.add_argument("--n-probs", type=int, default=N_PROBS)
    ap.add_argument("--cost", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=None, help=f"JSONL path (live default {DEFAULT_OUT})")
    a = ap.parse_args(argv)

    if a.rounds < MIN_ROUNDS:
        ap.error(f"--rounds must be >= {MIN_ROUNDS}")
    dp, tp = check_ports(a.draft_port, a.target_port)
    if not a.dry_run:
        ap.error("standalone DSpark probability proxy is invalid; use ds41_run_p6_conf1_live.py for native telemetry")
    fetch = synthetic_fetch_factory()
    rows = collect(fetch, a.rounds, a.date, a.per_prompt, a.n_probs, progress=not a.dry_run)
    val = validate_rows(rows)
    summary = {"task_id": TASK_ID, "dry_run": a.dry_run, "draft_port": dp, "target_port": tp,
               "chat_template_date": a.date, "validation": val,
               "conf1": p6.conf1_summary(rows, a.cost) if val["status"] == "OK" else None}
    out = a.out if (a.out or a.dry_run) else DEFAULT_OUT
    if out is not None and val["n_censored"] == 0:
        summary["out"], summary["jsonl_sha256"] = str(out), write_jsonl(rows, out)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if val["status"] != "OK" or summary["conf1"] is None or summary["conf1"]["status"] != "OK":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
