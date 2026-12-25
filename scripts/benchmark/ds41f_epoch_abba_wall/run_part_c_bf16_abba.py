#!/usr/bin/env python3
"""Part C of DS41F-EPOCH-INDEXER-AND-ABBA-WALL-1:
Independent 4-launch ABBA ablation of GGML_ROUTER_BF16=0 vs 1 on DS41F-1214
strictly within 48T Nodes 2+3 (cores 48-95, --interleave=2,3, HIP_VISIBLE_DEVICES=-1).
"""
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

BENCH = "/mnt/raid0/llm/tmp/wt-s2-v14-unified-cert/build-cpu-llg/bin/llama-bench"
MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
OUT = Path("/mnt/raid0/llm/tmp/ds41f_epoch_abba_wall/part_c_router_bf16_abba.json")

ARMS = [
    ("A0_bf16_0", "0"),
    ("B0_bf16_1", "1"),
    ("B1_bf16_1", "1"),
    ("A1_bf16_0", "0"),
]


def run_arm(name: str, val: str) -> dict:
    env = os.environ.copy()
    env.update({
        "HIP_VISIBLE_DEVICES": "-1",
        "ROCR_VISIBLE_DEVICES": "-1",
        "CUDA_VISIBLE_DEVICES": "-1",
        "GGML_ROUTER_BF16": val,
    })
    cmd = [
        "numactl", "--physcpubind=48-95", "--interleave=2,3",
        BENCH, "-m", MODEL,
        "-t", "48", "-ngl", "0", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-mmp", "1",
        "-p", "1,2,4,8,32", "-n", "64", "-r", "5", "-o", "json",
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    wall = round(time.monotonic() - t0, 3)
    rows = json.loads(p.stdout)
    router_log = [ln for ln in p.stderr.splitlines() if "router" in ln.lower() or "bf16" in ln.lower()][:10]
    cleaned = []
    for r in rows:
        cleaned.append({
            "n_prompt": r["n_prompt"],
            "n_gen": r["n_gen"],
            "avg_ts": round(r["avg_ts"], 6),
            "stddev_ts": round(r["stddev_ts"], 6),
            "samples_ts": [round(x, 6) for x in r.get("samples_ts", [])],
        })
    return {
        "arm": name,
        "GGML_ROUTER_BF16": int(val),
        "wall_s": wall,
        "router_stderr_lines": router_log,
        "rows": cleaned,
    }


def main() -> None:
    if os.sched_getaffinity(0) != set(range(48, 96)):
        raise SystemExit("Must run under taskset -c 48-95")
    runs = []
    for name, val in ARMS:
        runs.append(run_arm(name, val))

    # Summarize paired ABBA comparison per (n_prompt, n_gen)
    keys = sorted({(r["n_prompt"], r["n_gen"]) for run in runs for r in run["rows"]})
    summary = {}
    for np_, ng in keys:
        label = f"pp{np_}" if np_ > 0 else f"tg{ng}"
        bf0 = [r["avg_ts"] for run in runs if run["GGML_ROUTER_BF16"] == 0 for r in run["rows"] if (r["n_prompt"], r["n_gen"]) == (np_, ng)]
        bf1 = [r["avg_ts"] for run in runs if run["GGML_ROUTER_BF16"] == 1 for r in run["rows"] if (r["n_prompt"], r["n_gen"]) == (np_, ng)]
        m0 = statistics.mean(bf0)
        m1 = statistics.mean(bf1)
        summary[label] = {
            "bf16_0_arms_ts": bf0,
            "bf16_1_arms_ts": bf1,
            "bf16_0_mean_ts": round(m0, 6),
            "bf16_1_mean_ts": round(m1, 6),
            "delta_pct": round((m1 - m0) / m0 * 100.0, 4) if m0 else 0.0,
        }

    out = {
        "task_id": "DS41F-EPOCH-INDEXER-AND-ABBA-WALL-1",
        "part": "C_router_bf16_abba",
        "binary": BENCH,
        "model": Path(MODEL).name,
        "cpu_partition": "48-95_interleave_2_3",
        "cross_device_wait_ms_pure_cpu": 0.0,
        "router_f32_total_mb": 314.5728,
        "runs": runs,
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
