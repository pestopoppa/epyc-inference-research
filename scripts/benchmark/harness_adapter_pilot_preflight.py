#!/usr/bin/env python3
"""HARNESS-ADAPTER-PILOT-PREFLIGHT-1 offline runner (no training step ever).

Subcommands: cpu-rollout, time-swap, gpu-rescore, score-receipt.
stdlib only; torch/peft are imported lazily inside ``gpu-rescore``.
NEVER point at the frozen v11 llama.cpp store (experimental builds only).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

SCHEMA = "harness-adapter-pilot-preflight.v1"
MIN_PROMPTS = 20
FROZEN_RE = re.compile(r"v11", re.I)

_TOPICS = [
    "binary search", "a LRU cache", "quicksort", "string reversal", "prime sieve",
    "a linked list", "matrix transpose", "fibonacci memoization", "a JSON parser",
    "merge sort", "a rate limiter", "breadth-first search", "run-length encoding",
    "a stack-based calculator", "debouncing", "a trie", "gcd and lcm",
    "palindrome check", "word frequency counting", "a retry decorator",
    "topological sort", "bit counting", "a ring buffer",
]
BUILTIN_PROMPTS: list[dict[str, str]] = [
    {"prompt_id": f"fx{i:02d}", "prompt": f"Write a concise Python function implementing {t}, with one-line docstring."}
    for i, t in enumerate(_TOPICS)
]


# ---------------------------------------------------------------- trace
def _lp_of(entry: dict[str, Any]) -> float | None:
    if isinstance(entry.get("logprob"), (int, float)):
        return float(entry["logprob"])
    p = entry.get("prob")
    if isinstance(p, (int, float)):
        return math.log(p) if p > 0 else float("-inf")
    return None


def extract_trace(prompt_id: str, prompt_token_ids: list[int], payload: dict[str, Any],
                  wall_s: float = 0.0) -> dict[str, Any]:
    """Build a TrainingTrace dict from a llama-server /completion payload. Fails closed."""
    trace: dict[str, Any] = {
        "prompt_id": prompt_id, "prompt_token_ids": list(prompt_token_ids),
        "completion_token_ids": [], "per_token_logprobs": [], "loss_mask": [],
        "wall_s": wall_s, "ok": False, "error": None,
    }
    toks = payload.get("tokens")
    probs = payload.get("completion_probabilities")
    if not isinstance(toks, list) or not toks:
        trace["error"] = "missing tokens (return_tokens unsupported)"
        return trace
    if not isinstance(probs, list) or not probs:
        trace["error"] = "missing completion_probabilities (n_probs unsupported)"
        return trace
    if len(probs) != len(toks):
        trace["error"] = f"length mismatch tokens={len(toks)} probs={len(probs)}"
        return trace
    lps = [_lp_of(e) if isinstance(e, dict) else None for e in probs]
    if any(lp is None for lp in lps):
        trace["error"] = "completion_probabilities entry lacks logprob/prob"
        return trace
    ids = [e.get("id") for e in probs]
    if any(i is not None and i != t for i, t in zip(ids, toks)):
        trace["error"] = "token id mismatch between tokens and completion_probabilities"
        return trace
    trace.update(completion_token_ids=[int(t) for t in toks], per_token_logprobs=lps,
                 loss_mask=[1] * len(toks), ok=True)
    return trace


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read())


def run_cpu_rollout(prompts: list[dict[str, str]], server: str, n_predict: int = 64,
                    timeout: float = 300.0, post: Callable[..., dict[str, Any]] = _post
                    ) -> dict[str, Any]:
    traces = []
    for p in prompts:
        t0 = time.monotonic()
        try:
            ptoks = post(f"{server}/tokenize", {"content": p["prompt"], "add_special": True},
                         timeout)["tokens"]
            payload = post(f"{server}/completion", {
                "prompt": ptoks, "n_predict": n_predict, "temperature": 0.0, "seed": 0,
                "cache_prompt": False, "n_probs": 1, "return_tokens": True,
                "post_sampling_probs": False}, timeout)
            tr = extract_trace(p["prompt_id"], ptoks, payload, time.monotonic() - t0)
        except Exception as e:  # timeouts/failures stay in the denominator
            tr = {"prompt_id": p["prompt_id"], "prompt_token_ids": [], "completion_token_ids": [],
                  "per_token_logprobs": [], "loss_mask": [], "wall_s": time.monotonic() - t0,
                  "ok": False, "error": f"{type(e).__name__}: {e}"}
        traces.append(tr)
    n_ok = sum(t["ok"] for t in traces)
    stop = None
    if n_ok == 0:
        stop = "stop_on_futility: llama-server returned no exact token ids + per-token logprobs"
    return {"traces": traces, "denominator": len(traces), "n_ok": n_ok, "stop_reason": stop}


# ---------------------------------------------------------------- stats
def _pct(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def dlogp_stats(cpu_traces: list[dict[str, Any]], gpu_rows: list[dict[str, Any]]) -> dict[str, Any]:
    gpu = {r["prompt_id"]: r for r in gpu_rows if "prompt_id" in r}
    diffs: list[float] = []
    scored = 0
    for t in cpu_traces:
        g = gpu.get(t["prompt_id"])
        if not t.get("ok") or not g or not g.get("ok"):
            continue
        a, b = t["per_token_logprobs"], g.get("logprobs_mi210", [])
        if len(a) != len(b) or not a:
            continue
        diffs.extend(abs(x - y) for x, y in zip(a, b))
        scored += 1
    base = {"n_tokens": len(diffs), "n_prompts_scored": scored, "denominator": len(cpu_traces)}
    if not diffs:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None, **base}
    s = sorted(diffs)
    return {"mean": sum(s) / len(s), "p50": _pct(s, .5), "p95": _pct(s, .95),
            "p99": _pct(s, .99), "max": s[-1], **base}


def score_receipt(cpu_traces: list[dict[str, Any]], gpu_rows: list[dict[str, Any]],
                  swap: dict[str, Any] | None = None) -> dict[str, Any]:
    header = next((r for r in gpu_rows if r.get("_header")), {})
    gpu_body = [r for r in gpu_rows if not r.get("_header")]
    load_cpu = any(t.get("ok") for t in cpu_traces)
    load_gpu = bool(header.get("load_success")) if "load_success" in header \
        else any(r.get("ok") for r in gpu_body)
    n_ok = sum(1 for t in cpu_traces if t.get("ok"))
    stats = dlogp_stats(cpu_traces, gpu_body)
    reasons = []
    if not load_cpu:
        reasons.append("CPU load/rollout failed or llama-server returned no token ids+logprobs")
    if not load_gpu:
        reasons.append("MI210 load failed")
    if len(cpu_traces) < MIN_PROMPTS:
        reasons.append(f"fewer than {MIN_PROMPTS} prompts in denominator ({len(cpu_traces)})")
    if load_cpu and n_ok == 0:
        reasons.append("no trace with logprobs")
    all_cpu_lps = [lp for t in cpu_traces if t.get("ok") for lp in t.get("per_token_logprobs", [])]
    if all_cpu_lps and all(lp == 0.0 for lp in all_cpu_lps):
        reasons.append("degenerate all-zero cpu logprobs (post_sampling_probs=True under temperature=0.0)")
    if load_cpu and load_gpu and stats["n_prompts_scored"] < MIN_PROMPTS:
        reasons.append(f"only {stats['n_prompts_scored']} prompts scored (<{MIN_PROMPTS})")
    upd = None
    if swap:
        upd = {k: swap.get(k) for k in ("path", "n_trials", "convert_s", "restart_s", "total_s")}
    else:
        reasons.append("adapter_update_seconds missing")
    sample = next((t for t in cpu_traces if t.get("ok")), None)
    return {
        "schema": SCHEMA, "load_success_cpu": load_cpu, "load_success_mi210": load_gpu,
        "training_trace_sample": sample, "dlogp_drift": stats,
        "adapter_update_seconds": upd,
        "verdict": "STOP_ON_FUTILITY" if reasons else "GO",
        "stop_reason": "; ".join(reasons) if reasons else None,
    }


# ---------------------------------------------------------------- swap timing
def _default_health(url: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            hurl = url if url.rstrip("/").endswith("/health") else f"{url.rstrip('/')}/health"
            with urllib.request.urlopen(hurl, timeout=5) as r:  # noqa: S310
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def time_swap(path: str, trials: int, convert_cmd: list[str] | None, restart_cmd: list[str],
              health_url: str = "", health_timeout: float = 300.0,
              runner: Callable[..., Any] = subprocess.run,
              health: Callable[[str, float], bool] = _default_health,
              clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    if path not in ("restart_lora", "offline_merge"):
        raise ValueError("path must be restart_lora or offline_merge")
    for cmd in (convert_cmd or [], restart_cmd):
        if any(FROZEN_RE.search(c) for c in cmd):
            raise ValueError("refusing command referencing frozen v11")
    rows = []
    for _ in range(trials):
        t0 = clock()
        if convert_cmd:
            runner(convert_cmd, check=True)
        t1 = clock()
        runner(restart_cmd, check=True)
        healthy = health(health_url, health_timeout)
        t2 = clock()
        rows.append({"convert_s": t1 - t0, "restart_s": t2 - t1, "total_s": t2 - t0,
                     "healthy": bool(healthy)})
    n = len(rows) or 1
    avg = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    return {"path": path, "n_trials": len(rows), "trials": rows, "convert_s": avg("convert_s"),
            "restart_s": avg("restart_s"), "total_s": avg("total_s"),
            "all_healthy": all(r["healthy"] for r in rows)}


# ---------------------------------------------------------------- gpu rescore
def run_gpu_rescore(traces: list[dict[str, Any]], model: str, dtype: str,
                    adapter: str | None) -> list[dict[str, Any]]:
    if re.search(r"fp8|float8", f"{model} {dtype}", re.I):
        raise SystemExit("refusing FP8: use bf16/fp16/fp32")
    if dtype not in ("bfloat16", "float16", "float32"):
        raise SystemExit("dtype must be bfloat16, float16 or float32")
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except Exception as e:
        return [{"_header": True, "load_success": False, "error": f"import: {e}"}]
    try:
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype))
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter)
        m = m.to("cuda").eval()
        assert next(m.parameters()).dtype == getattr(torch, dtype)
    except Exception as e:
        return [{"_header": True, "load_success": False, "error": f"load: {e}"}]
    rows: list[dict[str, Any]] = [{"_header": True, "load_success": True, "dtype": dtype}]
    for t in traces:
        if not t.get("ok"):
            rows.append({"prompt_id": t["prompt_id"], "ok": False, "error": "cpu trace not ok"})
            continue
        try:
            p, c = t["prompt_token_ids"], t["completion_token_ids"]
            ids = torch.tensor([p + c], device="cuda")
            with torch.no_grad():
                logits = m(ids).logits[0].float()
            lp = torch.log_softmax(logits, -1)
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device="cuda")
            tgt = torch.tensor(c, device="cuda")
            vals = lp[pos, tgt].tolist()
            rows.append({"prompt_id": t["prompt_id"], "ok": True, "logprobs_mi210": vals})
        except Exception as e:
            rows.append({"prompt_id": t["prompt_id"], "ok": False, "error": str(e)})
    return rows


# ---------------------------------------------------------------- CLI
def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _load_prompts(path: str | None) -> list[dict[str, str]]:
    if not path:
        return BUILTIN_PROMPTS
    return [r if isinstance(r, dict) else {"prompt_id": f"p{i:02d}", "prompt": str(r)}
            for i, r in enumerate(load_jsonl(path))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu-rollout")
    c.add_argument("--server", required=True, help="experimental llama-server base URL")
    c.add_argument("--out", required=True)
    c.add_argument("--prompts-file")
    c.add_argument("--n-predict", type=int, default=64)
    c.add_argument("--timeout", type=float, default=300.0)
    t = sub.add_parser("time-swap")
    t.add_argument("--path", choices=["restart_lora", "offline_merge"], required=True)
    t.add_argument("--trials", type=int, default=3)
    t.add_argument("--convert-cmd", help="shell-split command (convert_lora_to_gguf.py or merge)")
    t.add_argument("--restart-cmd", required=True)
    t.add_argument("--health-url", required=True)
    t.add_argument("--health-timeout", type=float, default=300.0)
    t.add_argument("--out", required=True)
    g = sub.add_parser("gpu-rescore")
    g.add_argument("--trace", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--dtype", default="bfloat16")
    g.add_argument("--adapter")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score-receipt")
    s.add_argument("--cpu-trace", required=True)
    s.add_argument("--gpu-rescore", required=True)
    s.add_argument("--swap-json")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import shlex
    if a.cmd == "cpu-rollout":
        if FROZEN_RE.search(a.server):
            raise SystemExit("refusing frozen v11 server")
        res = run_cpu_rollout(_load_prompts(a.prompts_file), a.server.rstrip("/"),
                              a.n_predict, a.timeout)
        _write_jsonl(a.out, res["traces"])
        print(json.dumps({k: v for k, v in res.items() if k != "traces"}))
        return 1 if res["stop_reason"] else 0
    if a.cmd == "time-swap":
        res = time_swap(a.path, a.trials, shlex.split(a.convert_cmd) if a.convert_cmd else None,
                        shlex.split(a.restart_cmd), a.health_url.rstrip("/"), a.health_timeout)
        Path(a.out).write_text(json.dumps(res, indent=2))
        return 0 if res["all_healthy"] else 1
    if a.cmd == "gpu-rescore":
        rows = run_gpu_rescore(load_jsonl(a.trace), a.model, a.dtype, a.adapter)
        _write_jsonl(a.out, rows)
        return 0 if rows and rows[0].get("load_success") else 1
    swap = json.loads(Path(a.swap_json).read_text()) if a.swap_json else None
    rec = score_receipt(load_jsonl(a.cpu_trace), load_jsonl(a.gpu_rescore), swap)
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(rec["verdict"], rec["stop_reason"] or "")
    return 0 if rec["verdict"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
