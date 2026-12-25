#!/usr/bin/env python3
"""Extended T3/T4 long-CoT + Q8_0+DFlash2 compatibility screen for MODEL-QWEN4-THINKINGLESS-AND-THINKINGCAP-1."""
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
OUT_DIR = Path("/mnt/raid0/llm/tmp/s1_thinkingless/t34_hard")

BASE_Q4 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
BASE_Q8 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
QWEN4_DF = "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
TCAP_Q4 = "/mnt/raid0/llm/cache/bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF/Q4_K_M/ThinkingCap-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
LORA_TL = "/mnt/raid0/llm/cache/Ash-Eriga/Qwen4-35B-A3B-Thinkingless/adapters/thinkingless_lora.gguf"
LORA_CTRL = "/mnt/raid0/llm/cache/Ash-Eriga/Qwen4-35B-A3B-Thinkingless/adapters/thinkingless_control.gguf"


def _last_int(text: str, target: int) -> bool:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return False
    nums = re.findall(r"-?\d+", lines[-1])
    return bool(nums and int(nums[-1]) == target)


def _run_py(text: str, test_src: str) -> bool:
    m = re.findall(r"```python\s*(.*?)```", text, flags=re.S)
    code = m[-1] if m else text
    ns: dict = {}
    try:
        exec(compile(code, "<gen>", "exec"), ns)
        exec(compile(test_src, "<test>", "exec"), ns)
        return True
    except Exception:
        return False


# 10 harder T3/T4 multi-step reasoning, combinatorics, number theory, DP & algorithms prompts
HARD_PROMPTS = [
    ("t4_num_01", "math", "Find the number of ordered pairs of positive integers (a, b) such that lcm(a, b) = 2^3 * 3^2 * 5^1 = 360. Think step by step, then put ONLY the final integer on the last line.", lambda s: _last_int(s, 105)),
    ("t4_num_02", "math", "What is the remainder when 2^2025 + 3^2025 is divided by 7? Think carefully, then put ONLY the final integer on the last line.", lambda s: _last_int(s, 0)),
    ("t4_comb_01", "math", "How many ways can 5 distinguishable letters be placed into 5 addressed envelopes so that NO letter goes into its own envelope (derangements D_5)? Put ONLY the final integer on the last line.", lambda s: _last_int(s, 44)),
    ("t4_comb_02", "math", "How many 6-bit binary strings contain NO two consecutive 1s? Think step by step, then put ONLY the final integer on the last line.", lambda s: _last_int(s, 21)),
    ("t4_alg_01", "math", "Let x + 1/x = 4. Find the exact integer value of x^4 + 1/x^4. Put ONLY the final integer on the last line.", lambda s: _last_int(s, 194)),
    ("t4_logic_01", "logic", "A snail starts at the bottom of a 30-meter well. Each day it climbs 3 meters up, and each night it slides 2 meters down. On which day number does it first reach the top (30 meters)? Put ONLY the integer day number on the last line.", lambda s: _last_int(s, 28)),
    ("t4_dp_01", "code", "Write a Python function `def edit_dist(a: str, b: str) -> int:` computing Levenshtein edit distance (insert/delete/substitute cost 1). Output ONLY a ```python``` block.", lambda s: _run_py(s, "assert edit_dist('kitten','sitting')==3; assert edit_dist('horse','ros')==3; assert edit_dist('','abc')==3; assert edit_dist('abc','abc')==0")),
    ("t4_dp_02", "code", "Write a Python function `def lis_len(nums: list[int]) -> int:` returning the length of the strictly increasing longest subsequence in O(n log n). Output ONLY a ```python``` block.", lambda s: _run_py(s, "assert lis_len([10,9,2,5,3,7,101,18])==4; assert lis_len([0,1,0,3,2,3])==4; assert lis_len([7,7,7])==1; assert lis_len([])==0")),
    ("t4_graph_01", "code", "Write a Python function `def count_islands(grid: list[list[int]]) -> int:` counting 4-connected components of 1s in a 2D 0/1 grid without mutating input. Output ONLY a ```python``` block.", lambda s: _run_py(s, "g=[[1,1,0,0],[1,0,0,1],[0,0,1,1]]; g2=[r[:] for r in g]; assert count_islands(g)==2 and g==g2; assert count_islands([[0,0],[0,0]])==0")),
    ("t4_alg_02", "code", "Write a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation with +,-,*,/ where division truncates toward zero. Output ONLY a ```python``` block.", lambda s: _run_py(s, "assert eval_rpn(['2','1','+','3','*'])==9; assert eval_rpn(['4','13','5','/','+'])==6; assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22")),
]


def http_post(url: str, payload: dict, timeout: float = 300.0) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), time.perf_counter() - t0


def wait_health(port: int, proc: subprocess.Popen) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 240:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                return round(time.perf_counter() - t0, 2)
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("health timeout")


def run_arm(name: str, model: str, extra: list[str], hip: int, port: int, cores: str) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{V14_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HIP_VISIBLE_DEVICES"] = str(hip)
    cmd = [
        "taskset", "-c", cores, str(V14_BIN),
        "-m", model, "-ngl", "99", "-c", "8192", "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified",
        "-t", "4", "-tb", "4", "--host", "127.0.0.1", "--port", str(port),
        *extra,
    ]
    lf = (OUT_DIR / f"srv_{name}.log").open("wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        load_s = wait_health(port, proc)
        http_post(f"http://127.0.0.1:{port}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 16, "temperature": 0.0, "seed": 42, "cache_prompt": False,
        })
        rows = []
        tot_dn = tot_da = 0
        for pid, cat, prompt, ver in HARD_PROMPTS:
            body, wall = http_post(f"http://127.0.0.1:{port}/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 3072, "temperature": 0.0, "seed": 42, "cache_prompt": False,
            })
            ch = body["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            t = body.get("timings", {})
            u = body.get("usage", {})
            dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            tot_dn += dn
            tot_da += da
            rows.append({
                "id": pid, "cat": cat, "pass": ver(content),
                "finish_reason": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens", t.get("predicted_n", 0)),
                "reasoning_chars": len(reasoning), "content_chars": len(content),
                "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
                "wall_s": round(wall, 3),
                "content_sha12": hashlib.sha256(content.encode()).hexdigest()[:12],
            })
        n_pass = sum(r["pass"] for r in rows)
        tot_tok = sum(r["completion_tokens"] for r in rows)
        tot_rc = sum(r["reasoning_chars"] for r in rows)
        mean_tps = round(sum(r["pred_tps"] for r in rows) / len(rows), 2)
        tot_wall = round(sum(r["wall_s"] for r in rows), 2)
        trunc = sum(1 for r in rows if r["finish_reason"] == "length")
        res = {
            "arm": name, "model": Path(model).name, "extra_args": extra, "load_s": load_s,
            "pass_count": n_pass, "total": len(rows), "accuracy": round(n_pass / len(rows), 4),
            "truncated_n": trunc, "total_completion_tokens": tot_tok,
            "mean_completion_tokens": round(tot_tok / len(rows), 1),
            "total_reasoning_chars": tot_rc, "mean_pred_tps": mean_tps,
            "total_wall_s": tot_wall,
            "draft_accept_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
            "rows": rows,
        }
        (OUT_DIR / f"arm_{name}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(
            f"[{name:24s}] pass={n_pass:2d}/10 trunc={trunc} toks={tot_tok:5d} "
            f"(mean={res['mean_completion_tokens']:5.1f}) rchars={tot_rc:6d} "
            f"tps={mean_tps:6.2f} acc={res['draft_accept_rate']} wall={tot_wall:5.1f}s",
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
        lf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hip", type=int, default=0)
    ap.add_argument("--port", type=int, default=18316)
    ap.add_argument("--cores", default="0-3")
    ap.add_argument("--arms", nargs="+", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    defs = {
        "base_q4": (BASE_Q4, []),
        "base_q4_budget512": (BASE_Q4, ["--reasoning-budget", "512"]),
        "thinkingless_q4_1p0": (BASE_Q4, ["--lora-scaled", f"{LORA_TL}:1.0"]),
        "thinkingless_q4_2p0": (BASE_Q4, ["--lora-scaled", f"{LORA_TL}:2.0"]),
        "placebo_q4_2p0": (BASE_Q4, ["--lora-scaled", f"{LORA_CTRL}:2.0"]),
        "base_q8_df2": (BASE_Q8, ["-md", QWEN4_DF, "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngld", "99"]),
        "thinkingless_q8_df2_2p0": (BASE_Q8, ["-md", QWEN4_DF, "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngld", "99", "--lora-scaled", f"{LORA_TL}:2.0"]),
        "thinkingcap_q4": (TCAP_Q4, []),
        "thinkingcap_q4_df2": (TCAP_Q4, ["-md", QWEN4_DF, "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngld", "99"]),
    }
    for a in args.arms:
        m, ex = defs[a]
        run_arm(a, m, ex, args.hip, args.port, args.cores)


if __name__ == "__main__":
    main()
