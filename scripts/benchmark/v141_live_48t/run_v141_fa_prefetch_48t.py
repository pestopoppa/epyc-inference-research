#!/usr/bin/env python3
"""Cool-48T live verification for V141-CPU-FA-PREFETCH-HEADMAJOR (d51ac8958, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/build-v141-cpu-fa-prefetch-headmajor/bin")
LLAMA_BENCH = BIN_DIR / "llama-bench"
LLAMA_SERVER = BIN_DIR / "llama-server"
UNIT_TEST = BIN_DIR / "test-cpu-fa-prefetch-headmajor"
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-CPU-FA-PREFETCH-HEADMAJOR-48T-RECEIPT.json")
PORT = 18413


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def run_pinned(cmd: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    if extra_env:
        env.update(extra_env)
    full = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        *cmd,
    ]
    return subprocess.run(full, env=env, capture_output=True, text=True, check=True)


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


def run_served_check(pf_flag: int) -> dict:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["GGML_CPU_FA_ROW_PREFETCH"] = str(pf_flag)
    env["GGML_CPU_FA_PF_DIST"] = "8"
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(LLAMA_SERVER),
        "-m", str(MODEL),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "48", "-tb", "48",
        "-np", "1", "-c", "20480",
        "-b", "2048", "-ub", "512",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--reasoning", "off",
    ]
    log_f = (OUT_JSON.parent / f"fa_pf{pf_flag}_server.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(proc)
        seed = (
            "Detailed kernel telemetry log entry for sliding-window and Q8_0 quantized key-value "
            "flash attention prefetch distance tuning on AMD EPYC Zen 5 DDR5-5600 memory channels. "
        )
        toks = http_json("/tokenize", {"content": seed * 700, "add_special": True})["tokens"][:16384]
        res = http_json(
            "/completion",
            {
                "prompt": toks,
                "n_predict": 32,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": False,
            },
        )
        timings = res.get("timings", {})
        return {
            "content": res.get("content", ""),
            "prompt_n": int(timings.get("prompt_n", 0)),
            "prompt_per_second": round(float(timings.get("prompt_per_second", 0.0)), 6),
            "predicted_n": int(timings.get("predicted_n", 0)),
            "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 6),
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

    # 1. Bit-exact unit test (2,160 checks across Q8_0/F16, prefetch + head-major)
    ut = run_pinned([str(UNIT_TEST)])
    ut_out = ut.stdout.strip()

    # 2. Isolated Q8_0 KV long-ctx llama-bench ABBA (0, 1, 1, 0) at d=16384 and d=32768
    arms: dict[str, dict[str, list[float]]] = {
        "pf_0": {"d16384_tg16": [], "d32768_tg16": []},
        "pf_1": {"d16384_tg16": [], "d32768_tg16": []},
    }
    for flag in [0, 1, 1, 0]:
        r = run_pinned(
            [
                str(LLAMA_BENCH),
                "-m", str(MODEL),
                "-t", "48",
                "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "-p", "0", "-n", "16", "-d", "16384,32768",
                "-r", "2", "-o", "json",
            ],
            {"GGML_CPU_FA_ROW_PREFETCH": str(flag), "GGML_CPU_FA_PF_DIST": "8"},
        )
        rows = json.loads(r.stdout)
        key = f"pf_{flag}"
        for row in rows:
            d = row.get("n_depth", 0)
            if d in (16384, 32768) and row.get("n_gen") == 16:
                arms[key][f"d{d}_tg16"].append(float(row["avg_ts"]))

    bench_summary = {}
    for metric in ["d16384_tg16", "d32768_tg16"]:
        m0 = statistics.median(arms["pf_0"][metric])
        m1 = statistics.median(arms["pf_1"][metric])
        bench_summary[metric] = {
            "pf_0_samples": [round(x, 6) for x in arms["pf_0"][metric]],
            "pf_1_samples": [round(x, 6) for x in arms["pf_1"][metric]],
            "pf_0_median_ts": round(m0, 6),
            "pf_1_median_ts": round(m1, 6),
            "delta_pct": round((m1 - m0) / max(m0, 1e-9) * 100.0, 6),
        }

    # 3. Served llama-server parity + d16k decode (pf=0 vs pf=1)
    srv0 = run_served_check(0)
    srv1 = run_served_check(1)
    served_parity = (srv0["content"] == srv1["content"]) and (srv0["predicted_n"] > 0)

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    out = {
        "box": "V141-CPU-FA-PREFETCH-HEADMAJOR",
        "branch": "fork/experimental/v14.1-cpu-fa-prefetch-headmajor-20261227@d51ac8958",
        "base": "v14@3be46ad2a",
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "unit_test_output": ut_out,
        "llama_bench_q8_0_kv": bench_summary,
        "served_d16k": {
            "pf_0": srv0,
            "pf_1": srv1,
            "greedy_exact_match": served_parity,
            "decode_delta_pct": round(
                (srv1["predicted_per_second"] - srv0["predicted_per_second"])
                / max(srv0["predicted_per_second"], 1e-9) * 100.0,
                6,
            ),
        },
        "verdict": "GO" if served_parity else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        "d16384_delta_pct": bench_summary["d16384_tg16"]["delta_pct"],
        "d32768_delta_pct": bench_summary["d32768_tg16"]["delta_pct"],
        "served_parity": served_parity,
        "served_decode_delta_pct": out["served_d16k"]["decode_delta_pct"],
    }, indent=2))
    return 0 if served_parity else 1


if __name__ == "__main__":
    raise SystemExit(main())
