#!/usr/bin/env python3
"""Cool-48T live A/B verification for V141-UFH14-A7-GENCKPT (8a62144d1, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/build-v141-ufh14-a7-genckpt/bin")
LLAMA_SERVER = BIN_DIR / "llama-server"
UNIT_TEST = BIN_DIR / "test-kpf-gen-boundary-ckpt"
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-UFH14-A7-GENCKPT-48T-RECEIPT.json")
PORT = 18421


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
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            if http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server health timeout")


def run_arm(label: str, extra_flags: list[str]) -> dict:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(LLAMA_SERVER),
        "-m", str(MODEL),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "48", "-tb", "48",
        "-np", "1", "-c", "8192",
        "-b", "512", "-ub", "512",
        "--ctx-checkpoints", "8",
        "--reasoning", "off",
        *extra_flags,
    ]
    log_f = (OUT_JSON.parent / f"genckpt_{label}.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(proc)
        seed_prompt = (
            "Write a structured 4-paragraph engineering note explaining KV cache checkpointing, "
            "sliding-window eviction invariants, NUMA memory bandwidth on Zen 5, and deterministic "
            "greedy verification for multi-turn agentic workloads. Separate each paragraph with a blank line.\n\n"
        )
        # Turn 1: long generation (160 tokens)
        t0 = time.perf_counter()
        r1 = http_json("/completion", {
            "prompt": seed_prompt,
            "n_predict": 160,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": True,
        })
        t1_wall_ms = (time.perf_counter() - t0) * 1000.0
        gen_text = r1.get("content", "")
        tm1 = r1.get("timings", {})

        # Turn 2a: Full-turn continuation (matches --checkpoint-after-gen)
        full_cont_prompt = seed_prompt + gen_text + "\n\nSummary bullet:"
        r2_full = http_json("/completion", {
            "prompt": full_cont_prompt,
            "n_predict": 24,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": True,
        })
        tm2f = r2_full.get("timings", {})

        # Turn 2b: Mid-generation branch (truncate generated text at ~60% — tests periodic/boundary gen ckpts!)
        cut = max(1, int(len(gen_text) * 0.6))
        mid_prompt = seed_prompt + gen_text[:cut] + "\n\nAlternate continuation:"
        r2_mid = http_json("/completion", {
            "prompt": mid_prompt,
            "n_predict": 24,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": True,
        })
        tm2m = r2_mid.get("timings", {})

        return {
            "flags": extra_flags,
            "turn1_gen": {
                "predicted_n": int(tm1.get("predicted_n", 0)),
                "predicted_ms": round(float(tm1.get("predicted_ms", 0.0)), 6),
                "predicted_per_second": round(float(tm1.get("predicted_per_second", 0.0)), 6),
                "wall_ms": round(t1_wall_ms, 6),
                "content": gen_text,
            },
            "turn2_full_resume": {
                "cache_n": int(tm2f.get("cache_n", 0)),
                "prompt_n": int(tm2f.get("prompt_n", 0)),
                "prompt_ms": round(float(tm2f.get("prompt_ms", 0.0)), 6),
                "content": r2_full.get("content", ""),
            },
            "turn2_mid_resume": {
                "cache_n": int(tm2m.get("cache_n", 0)),
                "prompt_n": int(tm2m.get("prompt_n", 0)),
                "prompt_ms": round(float(tm2m.get("prompt_ms", 0.0)), 6),
                "content": r2_mid.get("content", ""),
            },
        }
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    ut = subprocess.run(
        ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95", str(UNIT_TEST)],
        env=env, capture_output=True, text=True, check=True,
    )
    ut_tail = ut.stdout.strip().splitlines()[-1] if ut.stdout.strip() else "PASS"

    arm_upstream = run_arm("upstream_after_gen", ["--checkpoint-after-gen"])
    arm_ufh14 = run_arm(
        "ufh14_a7_genckpt",
        ["--checkpoint-after-gen", "--checkpoint-gen-interval", "48", "--checkpoint-gen-tail-margin", "16"],
    )

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    gen_exact = arm_upstream["turn1_gen"]["content"] == arm_ufh14["turn1_gen"]["content"]
    full_exact = arm_upstream["turn2_full_resume"]["content"] == arm_ufh14["turn2_full_resume"]["content"]
    mid_exact = arm_upstream["turn2_mid_resume"]["content"] == arm_ufh14["turn2_mid_resume"]["content"]
    gen_overhead_pct = round(
        (arm_ufh14["turn1_gen"]["wall_ms"] - arm_upstream["turn1_gen"]["wall_ms"])
        / max(arm_upstream["turn1_gen"]["wall_ms"], 1e-6) * 100.0,
        6,
    )
    mid_resume_speedup_x = round(
        arm_upstream["turn2_mid_resume"]["prompt_ms"]
        / max(arm_ufh14["turn2_mid_resume"]["prompt_ms"], 1e-6),
        6,
    )

    passed = gen_exact and full_exact and mid_exact
    out = {
        "box": "V141-UFH14-A7-GENCKPT",
        "branch": "fork/experimental/v14.1-ufh14-a7-genckpt-20261227@8a62144d1",
        "base": "v14@3be46ad2a",
        "model": MODEL.name,
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "unit_test_tail": ut_tail,
        "arm_upstream_after_gen": arm_upstream,
        "arm_ufh14_a7_genckpt": arm_ufh14,
        "summary": {
            "turn1_gen_exact_match": gen_exact,
            "turn2_full_resume_exact_match": full_exact,
            "turn2_mid_resume_exact_match": mid_exact,
            "gen_overhead_pct": gen_overhead_pct,
            "upstream_mid_cache_n": arm_upstream["turn2_mid_resume"]["cache_n"],
            "ufh14_mid_cache_n": arm_ufh14["turn2_mid_resume"]["cache_n"],
            "mid_resume_speedup_x": mid_resume_speedup_x,
        },
        "verdict": "GO" if passed else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        **out["summary"],
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
