#!/usr/bin/env python3
"""Cool-48T live verification for V141-CH18B-FOLD (646583561, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BIN = Path("/mnt/raid0/llm/tmp/build-v141-ch18b-swa-reuse/bin/llama-server")
GEMMA_1B = Path("/mnt/raid0/llm/models/gemma-3-1b-it-Q8_0.gguf")
GEMMA_31B = Path("/mnt/raid0/llm/models/gemma-4-31B-it-Q4_K_M.gguf")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-CH18B-FOLD-48T-RECEIPT.json")
PORT = 18411


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def http_json(path: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(proc: subprocess.Popen, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            r = http_json("/health", timeout=2.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server health timeout")


def start_server(model: Path, swa_reuse: int, ub: int, ctx: int = 4096) -> subprocess.Popen:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["LLAMA_SERVER_SWA_REUSE"] = str(swa_reuse)
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(BIN),
        "-m", str(model),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "48", "-tb", "48",
        "-np", "1", "-c", str(ctx),
        "-b", str(max(ub, 512)), "-ub", str(ub),
        "--cache-reuse", "1",
        "--ctx-checkpoints", "0",
        "--no-mmap",
    ]
    log_path = OUT_JSON.parent / f"ch18b_{model.stem}_reuse{swa_reuse}.log"
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(proc)
    except Exception:
        proc.terminate()
        proc.wait(timeout=10)
        raise
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def make_prompt_tokens(target_len: int, seed_text: str) -> list[int]:
    toks = http_json("/tokenize", {"content": seed_text * 40, "add_special": True})["tokens"]
    if len(toks) < target_len + 64:
        toks = (toks * ((target_len + 64) // max(1, len(toks)) + 2))
    return toks[:target_len]


def run_completion(tokens: list[int], n_predict: int = 16, n_probs: int = 5) -> dict:
    payload = {
        "prompt": tokens,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": True,
        "n_probs": n_probs,
    }
    t0 = time.perf_counter()
    res = http_json("/completion", payload)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    timings = res.get("timings", {})
    top_lps = []
    for entry in res.get("completion_probabilities", []):
        probs = entry.get("top_logprobs") or entry.get("probs") or []
        if probs:
            lp = probs[0].get("logprob")
            if lp is None and "prob" in probs[0] and probs[0]["prob"] > 0:
                lp = math.log(probs[0]["prob"])
            top_lps.append(float(lp) if lp is not None else 0.0)
    return {
        "content": res.get("content", ""),
        "tokens_cached": int(timings.get("cache_n", res.get("tokens_cached", 0))),
        "prompt_n": int(timings.get("prompt_n", 0)),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 6),
        "predicted_n": int(timings.get("predicted_n", 0)),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 6),
        "wall_ms": round(wall_ms, 6),
        "top_lps": top_lps,
    }


def eval_model(model: Path, ub: int, aligned_lens: list[int], unaligned_lens: list[int], abba_len: int) -> dict:
    seed_prefix = (
        "In distributed systems and high-performance inference kernels, sliding-window attention "
        "maintains bounded memory occupancy across long contexts while preserving deterministic "
        "prefix-cache semantics across repeated system prompts and multi-turn tool trajectories. "
    )
    suffix_a = " Summarize the invariant in one concise sentence:"
    suffix_b = " Explain the cache eviction boundary clearly:"

    # Helper: run one isolated case on a fresh server so prior cases never contaminate slot state
    def run_isolated(swa_reuse: int, pref: list[int], suf_a: list[int], suf_b: list[int]) -> dict:
        proc = start_server(model, swa_reuse=swa_reuse, ub=ub)
        try:
            _ = run_completion(pref + suf_a, n_predict=8)
            return run_completion(pref + suf_b, n_predict=16)
        finally:
            stop_server(proc)

    # Tokenize once on a short server boot
    proc_tok = start_server(model, swa_reuse=0, ub=ub)
    try:
        tok_suf_a = http_json("/tokenize", {"content": suffix_a, "add_special": False})["tokens"]
        tok_suf_b = http_json("/tokenize", {"content": suffix_b, "add_special": False})["tokens"]
        aligned_prompts = {L: make_prompt_tokens(L, seed_prefix) for L in aligned_lens}
        unaligned_prompts = {L: make_prompt_tokens(L, seed_prefix) for L in unaligned_lens}
        abba_prefix = make_prompt_tokens(abba_len, seed_prefix)
    finally:
        stop_server(proc_tok)

    off_aligned = {L: run_isolated(0, pref, tok_suf_a, tok_suf_b) for L, pref in aligned_prompts.items()}
    on_aligned = {L: run_isolated(1, pref, tok_suf_a, tok_suf_b) for L, pref in aligned_prompts.items()}
    off_unaligned = {L: run_isolated(0, pref, tok_suf_a, tok_suf_b) for L, pref in unaligned_prompts.items()}
    on_unaligned = {L: run_isolated(1, pref, tok_suf_a, tok_suf_b) for L, pref in unaligned_prompts.items()}

    # ABBA timing (3 pairs: A=OFF, B=ON, B=ON, A=OFF -> 3 pairs ON vs OFF)
    abba_pairs = []
    # Run 3 interleaved pairs on fresh server restarts (ON, OFF, OFF, ON, ON, OFF)
    order = [1, 0, 0, 1, 1, 0]
    raw_abba = []
    for swa_flag in order:
        proc = start_server(model, swa_reuse=swa_flag, ub=ub)
        try:
            _ = run_completion(abba_prefix + tok_suf_a, n_predict=8)
            r = run_completion(abba_prefix + tok_suf_b, n_predict=16)
            raw_abba.append((swa_flag, r))
        finally:
            stop_server(proc)
    on_runs = [r for f, r in raw_abba if f == 1]
    off_runs = [r for f, r in raw_abba if f == 0]
    for on_r, off_r in zip(on_runs, off_runs):
        abba_pairs.append({
            "warm_prompt_ms": on_r["prompt_ms"],
            "off_prompt_ms": off_r["prompt_ms"],
            "warm_cache_n": on_r["tokens_cached"],
            "off_cache_n": off_r["tokens_cached"],
            "speedup_x": round(off_r["prompt_ms"] / max(on_r["prompt_ms"], 1e-6), 6),
        })

    def compare(on_map: dict, off_map: dict) -> dict:
        max_lp_diff = 0.0
        greedy_all_eq = True
        warm_cache_ns = []
        off_cache_ns = []
        for L in sorted(on_map):
            a, b = on_map[L], off_map[L]
            warm_cache_ns.append(a["tokens_cached"])
            off_cache_ns.append(b["tokens_cached"])
            if a["content"] != b["content"]:
                greedy_all_eq = False
            for x, y in zip(a["top_lps"], b["top_lps"]):
                max_lp_diff = max(max_lp_diff, abs(x - y))
        return {
            "lens": sorted(on_map),
            "warm_cache_n": warm_cache_ns,
            "off_cache_n": off_cache_ns,
            "greedy_text_exact_match": greedy_all_eq,
            "max_abs_top1_logprob_diff": round(max_lp_diff, 6),
        }

    med_warm = sorted(p["warm_prompt_ms"] for p in abba_pairs)[len(abba_pairs) // 2]
    med_off = sorted(p["off_prompt_ms"] for p in abba_pairs)[len(abba_pairs) // 2]
    return {
        "model": model.name,
        "ub": ub,
        "aligned": compare(on_aligned, off_aligned),
        "unaligned": compare(on_unaligned, off_unaligned),
        "abba_len": abba_len,
        "abba_pairs": abba_pairs,
        "abba_median_warm_prompt_ms": round(med_warm, 6),
        "abba_median_off_prompt_ms": round(med_off, 6),
        "abba_median_speedup_x": round(med_off / max(med_warm, 1e-6), 6),
    }


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    res_1b = eval_model(GEMMA_1B, ub=128, aligned_lens=[256, 384], unaligned_lens=[200, 350], abba_len=350)
    res_31b = eval_model(GEMMA_31B, ub=512, aligned_lens=[512], unaligned_lens=[400], abba_len=400)
    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    pass_1b = (
        res_1b["aligned"]["greedy_text_exact_match"]
        and res_1b["unaligned"]["greedy_text_exact_match"]
        and all(c > 0 for c in res_1b["aligned"]["warm_cache_n"])
        and all(c == 0 for c in res_1b["aligned"]["off_cache_n"])
        and res_1b["abba_median_speedup_x"] > 1.5
    )
    pass_31b = (
        res_31b["aligned"]["greedy_text_exact_match"]
        and res_31b["unaligned"]["greedy_text_exact_match"]
        and all(c > 0 for c in res_31b["aligned"]["warm_cache_n"])
        and all(c == 0 for c in res_31b["aligned"]["off_cache_n"])
        and res_31b["abba_median_speedup_x"] > 1.5
    )
    out = {
        "box": "V141-CH18B-FOLD",
        "branch": "fork/experimental/v14.1-ch18b-swa-reuse-20261227@646583561",
        "base": "v14@3be46ad2a",
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "gemma_3_1b_it_q8_0": res_1b,
        "gemma_4_31b_it_q4_k_m": res_31b,
        "verdict": "GO" if (pass_1b and pass_31b) else "HOLD",
        "pass_1b": pass_1b,
        "pass_31b": pass_31b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        "gemma1b_speedup_x": res_1b["abba_median_speedup_x"],
        "gemma1b_aligned_lp_diff": res_1b["aligned"]["max_abs_top1_logprob_diff"],
        "gemma31b_speedup_x": res_31b["abba_median_speedup_x"],
        "gemma31b_aligned_lp_diff": res_31b["aligned"]["max_abs_top1_logprob_diff"],
    }, indent=2))
    return 0 if out["verdict"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
