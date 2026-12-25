#!/usr/bin/env python3
"""MODEL-QWEN4-THINKINGLESS-AND-THINKINGCAP-1: MI210 screen for Thinkingless LoRA + ThinkingCap Q4_K_M."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

V14_BIN = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/llama-server")
V14_LIB = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin:/opt/rocm/lib"
OUT_DIR = Path("/mnt/raid0/llm/tmp/s1_thinkingless")

BASE_Q4 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
TCAP_Q4 = "/mnt/raid0/llm/cache/bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF/Q4_K_M/ThinkingCap-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
LORA_TL = "/mnt/raid0/llm/cache/Ash-Eriga/Qwen4-35B-A3B-Thinkingless/adapters/thinkingless_lora.gguf"
LORA_CTRL = "/mnt/raid0/llm/cache/Ash-Eriga/Qwen4-35B-A3B-Thinkingless/adapters/thinkingless_control.gguf"

# 12 deterministic T2/T3/T4 reasoning, math, science & coding holdout prompts with exact verifiers
PROMPTS = [
    ("math_01", "math", "Find the remainder when 7^100 is divided by 13. Put only the final integer on the last line.", lambda s: bool(re.search(r"\b9\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("math_02", "math", "How many positive integers n <= 1000 are divisible by 3 or 5 but NOT by 15? Put only the final integer on the last line.", lambda s: bool(re.search(r"\b401\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("math_03", "math", "A fair 6-sided die is rolled twice. What is the probability that the sum is prime? Express as a reduced fraction a/b on the last line.", lambda s: "5/12" in (s.strip().splitlines()[-1] if s.strip() else "")),
    ("math_04", "math", "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0. List the sum of squares of the roots as a single integer on the last line.", lambda s: bool(re.search(r"\b14\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("logic_01", "logic", "Alice is taller than Bob. Charlie is shorter than Bob. Diana is taller than Alice. Eve is between Bob and Alice in height. Who is the third tallest? Put only the name on the last line.", lambda s: "eve" in (s.strip().splitlines()[-1].lower() if s.strip() else "")),
    ("logic_02", "logic", "In a room of 25 people, everyone shakes hands with everyone else exactly once. How many handshakes occur? Put only the integer on the last line.", lambda s: bool(re.search(r"\b300\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("sci_01", "science", "What is the exact number of neutrons in a neutral Carbon-14 atom? Put only the integer on the last line.", lambda s: bool(re.search(r"\b8\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("sci_02", "science", "An ideal Carnot engine operates between 600 K and 300 K. What is its thermal efficiency as a percentage (integer)? Put only the integer on the last line.", lambda s: bool(re.search(r"\b50\b", s.strip().splitlines()[-1] if s.strip() else ""))),
    ("code_01", "code", "Write a Python function `def longest_pal(s: str) -> str:` returning the longest palindromic substring of s (any tie valid). Output ONLY a ```python``` block.", lambda s: _check_code_01(s)),
    ("code_02", "code", "Write a Python function `def merge_intervals(iv: list[list[int]]) -> list[list[int]]:` merging all overlapping [start,end] intervals sorted ascending. Output ONLY a ```python``` block.", lambda s: _check_code_02(s)),
    ("code_03", "code", "Write a Python function `def min_coins(coins: list[int], amount: int) -> int:` returning minimum coins needed for amount or -1 if impossible. Output ONLY a ```python``` block.", lambda s: _check_code_03(s)),
    ("code_04", "code", "Write a Python function `def topo_order(n: int, edges: list[tuple[int,int]]) -> list[int]:` returning a valid topological ordering of 0..n-1 or [] if a cycle exists. Output ONLY a ```python``` block.", lambda s: _check_code_04(s)),
]


def _extract_py(text: str) -> str:
    m = re.findall(r"```python\s*(.*?)```", text, flags=re.S)
    return m[-1] if m else text


def _run_py(code: str, test_src: str) -> bool:
    ns: dict = {}
    try:
        exec(compile(code, "<gen>", "exec"), ns)
        exec(compile(test_src, "<test>", "exec"), ns)
        return True
    except Exception:
        return False


def _check_code_01(s: str) -> bool:
    return _run_py(_extract_py(s), "assert longest_pal('babad') in ('bab','aba'); assert longest_pal('cbbd') == 'bb'; assert longest_pal('racecar') == 'racecar'")


def _check_code_02(s: str) -> bool:
    return _run_py(_extract_py(s), "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]]) == [[1,5]]")


def _check_code_03(s: str) -> bool:
    return _run_py(_extract_py(s), "assert min_coins([1,2,5], 11) == 3; assert min_coins([2], 3) == -1; assert min_coins([1], 0) == 0")


def _check_code_04(s: str) -> bool:
    return _run_py(
        _extract_py(s),
        "r=topo_order(4,[(0,1),(0,2),(1,3),(2,3)]); assert set(r)=={0,1,2,3} and r.index(0)<r.index(1)<r.index(3) and r.index(2)<r.index(3); assert topo_order(2,[(0,1),(1,0)])==[]",
    )


def http_post(url: str, payload: dict, timeout: float = 300.0) -> tuple[dict, float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 180) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 2)
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("health timeout")


def run_arm(name: str, model: str, extra_args: list[str], hip: int, port: int, cores: str, max_tokens: int = 2048) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{V14_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HIP_VISIBLE_DEVICES"] = str(hip)
    cmd = [
        "taskset", "-c", cores,
        str(V14_BIN),
        "-m", model,
        "-ngl", "99",
        "-c", "8192", "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "on", "--kv-unified",
        "-t", "4", "-tb", "4",
        "--host", "127.0.0.1", "--port", str(port),
        *extra_args,
    ]
    log_p = OUT_DIR / f"srv_{name}.log"
    lf = log_p.open("wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        load_s = wait_health(port, proc)
        # Warmup
        http_post(f"http://127.0.0.1:{port}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 16, "temperature": 0.0, "seed": 42, "cache_prompt": False,
        })
        rows = []
        for pid, cat, prompt, verifier in PROMPTS:
            body, wall = http_post(f"http://127.0.0.1:{port}/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "cache_prompt": False,
            })
            ch = body["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = body.get("usage", {})
            timings = body.get("timings", {})
            ok = verifier(content)
            rows.append({
                "id": pid, "cat": cat, "pass": ok,
                "finish_reason": ch.get("finish_reason"),
                "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "pred_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "wall_s": round(wall, 3),
                "content_sha12": hashlib.sha256(content.encode()).hexdigest()[:12],
            })
        n_pass = sum(r["pass"] for r in rows)
        tot_toks = sum(r["completion_tokens"] for r in rows)
        tot_rchars = sum(r["reasoning_chars"] for r in rows)
        mean_tps = round(sum(r["pred_tps"] for r in rows) / len(rows), 2)
        tot_wall = round(sum(r["wall_s"] for r in rows), 2)
        trunc = sum(1 for r in rows if r["finish_reason"] == "length")
        lora_loaded = "lora" in log_p.read_text(errors="ignore").lower()
        res = {
            "arm": name, "model": Path(model).name, "extra_args": extra_args,
            "load_s": load_s, "lora_log_seen": lora_loaded,
            "pass_count": n_pass, "total": len(rows),
            "accuracy": round(n_pass / len(rows), 4),
            "truncated_n": trunc,
            "total_completion_tokens": tot_toks,
            "mean_completion_tokens": round(tot_toks / len(rows), 1),
            "total_reasoning_chars": tot_rchars,
            "mean_pred_tps": mean_tps,
            "total_wall_s": tot_wall,
            "rows": rows,
        }
        (OUT_DIR / f"arm_{name}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(
            f"[{name:20s}] pass={n_pass:2d}/12 trunc={trunc} toks={tot_toks:5d} "
            f"(mean={res['mean_completion_tokens']:5.1f}) rchars={tot_rchars:6d} "
            f"tps={mean_tps:6.2f} wall={tot_wall:5.1f}s",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hip", type=int, default=1)
    ap.add_argument("--port", type=int, default=18326)
    ap.add_argument("--cores", default="4-7")
    ap.add_argument("--arms", nargs="+", default=["base_q4", "base_budget512", "thinkingless_1p0", "thinkingless_2p0", "control_placebo_2p0"])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    arm_defs = {
        "base_q4": (BASE_Q4, []),
        "base_budget512": (BASE_Q4, ["--reasoning-budget", "512"]),
        "thinkingless_1p0": (BASE_Q4, ["--lora-scaled", f"{LORA_TL}:1.0"]),
        "thinkingless_2p0": (BASE_Q4, ["--lora-scaled", f"{LORA_TL}:2.0"]),
        "control_placebo_2p0": (BASE_Q4, ["--lora-scaled", f"{LORA_CTRL}:2.0"]),
        "thinkingcap_q4": (TCAP_Q4, []),
    }
    for a in args.arms:
        m, ex = arm_defs[a]
        run_arm(a, m, ex, args.hip, args.port, args.cores)


if __name__ == "__main__":
    main()
