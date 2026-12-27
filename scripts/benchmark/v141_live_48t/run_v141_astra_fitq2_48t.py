#!/usr/bin/env python3
"""Cool-48T live verification for V141-ASTRA-AUDIT-1-2-FITQ2 (cc83dd4d2, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

LLAMA_BENCH = Path("/mnt/raid0/llm/tmp/build-v141-astra-audit-1-2-fitq2/bin/llama-bench")
UNIT_TEST = Path("/mnt/raid0/llm/tmp/build-v141-astra-audit-1-2-fitq2/bin/test-astra-audit-1-2-fitq2")
FITQ2_BENCH = Path("/mnt/raid0/llm/tmp/s2_v141_fitq2_bench/fitq2_nb2_bench")
DS41F_GGUF = Path(
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
    "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
)
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-ASTRA-AUDIT-1-2-FITQ2-48T-RECEIPT.json")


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


def run_fitq2_48t() -> dict:
    verify_results = {}
    for N, K, seed in [(4096, 4096, 42), (2048, 2560, 7)]:
        r = run_pinned([str(FITQ2_BENCH), "verify", str(N), str(K), str(seed)])
        nb2_ok = "nb2_y_bitexact_vs_ref=1" in r.stdout
        nb4_ok = "nb4_y_bitexact_vs_ref=1" in r.stdout
        verify_results[f"{N}x{K}"] = {"nb2_bitexact": nb2_ok, "nb4_bitexact": nb4_ok}

    omp_env = {
        "OMP_NUM_THREADS": "48",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
    }
    shapes = [(4096, 4096, 200), (2560, 2048, 400), (8192, 4096, 120)]
    bench_results = {}
    for N, K, reps in shapes:
        nb4_vals: list[float] = []
        nb2_vals: list[float] = []
        nb4_cs: set[str] = set()
        nb2_cs: set[str] = set()
        # ABBA x 2
        for nb in [4, 2, 2, 4, 4, 2, 2, 4]:
            r = run_pinned([str(FITQ2_BENCH), "bench", str(N), str(K), str(reps), str(nb), "48"], omp_env)
            m_ns = re.search(r"ns_per_call=([0-9]+(?:\.[0-9]+)?)", r.stdout)
            m_cs = re.search(r"checksum=([0-9a-fA-F]+)", r.stdout)
            if not m_ns or not m_cs:
                raise RuntimeError(f"unexpected fitq2_nb2_bench output: {r.stdout!r}")
            val = float(m_ns.group(1))
            cs = m_cs.group(1).lower()
            if nb == 4:
                nb4_vals.append(val)
                nb4_cs.add(cs)
            else:
                nb2_vals.append(val)
                nb2_cs.add(cs)
        med4 = statistics.median(nb4_vals)
        med2 = statistics.median(nb2_vals)
        pct = (med4 - med2) / med2 * 100.0
        bench_results[f"{N}x{K}"] = {
            "unit": "ns_per_call",
            "nb4_samples_ns": [round(x, 6) for x in nb4_vals],
            "nb2_samples_ns": [round(x, 6) for x in nb2_vals],
            "nb4_median_ns": round(med4, 6),
            "nb2_median_ns": round(med2, 6),
            "speedup_pct": round(pct, 6),
            "checksum_nb4": sorted(nb4_cs),
            "checksum_nb2": sorted(nb2_cs),
            "checksum_bitexact": (len(nb4_cs) == 1 and nb4_cs == nb2_cs),
        }
    return {"verify": verify_results, "bench_48t": bench_results}


def run_mxfp4_ds41f_48t() -> dict:
    # Run unit parity binary first
    ut = run_pinned([str(UNIT_TEST)])
    ut_line = ut.stdout.strip().splitlines()[-1] if ut.stdout.strip() else "ok"

    # ABBA (0, 1, 1, 0) on DS41F-1214-AD-MXFP4 at 48T
    arms: dict[str, dict[str, list[float]]] = {
        "z1z2_0": {"pp512": [], "tg32": []},
        "z1z2_1": {"pp512": [], "tg32": []},
    }
    for flag in [0, 1, 1, 0]:
        r = run_pinned(
            [
                str(LLAMA_BENCH),
                "-m", str(DS41F_GGUF),
                "-t", "48",
                "-p", "512", "-n", "32",
                "-r", "2",
                "-fa", "1",
                "-o", "json",
            ],
            {"GGML_CPU_IQK_MXFP4_Z1Z2": str(flag)},
        )
        rows = json.loads(r.stdout)
        key = f"z1z2_{flag}"
        for row in rows:
            if row.get("n_prompt") == 512 and row.get("n_gen") == 0:
                arms[key]["pp512"].append(float(row["avg_ts"]))
            elif row.get("n_prompt") == 0 and row.get("n_gen") == 32:
                arms[key]["tg32"].append(float(row["avg_ts"]))

    def summarize(metric: str) -> dict:
        m0 = statistics.median(arms["z1z2_0"][metric])
        m1 = statistics.median(arms["z1z2_1"][metric])
        return {
            "z1z2_0_samples": [round(x, 6) for x in arms["z1z2_0"][metric]],
            "z1z2_1_samples": [round(x, 6) for x in arms["z1z2_1"][metric]],
            "z1z2_0_median_ts": round(m0, 6),
            "z1z2_1_median_ts": round(m1, 6),
            "delta_pct": round((m1 - m0) / max(m0, 1e-9) * 100.0, 6),
        }

    return {
        "unit_test_tail": ut_line,
        "model": DS41F_GGUF.name,
        "pp512": summarize("pp512"),
        "tg32": summarize("tg32"),
    }


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    fitq2 = run_fitq2_48t()
    mxfp4 = run_mxfp4_ds41f_48t()
    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    fitq2_all_exact = all(v["nb2_bitexact"] and v["nb4_bitexact"] for v in fitq2["verify"].values())
    out = {
        "box": "V141-ASTRA-AUDIT-1-2-FITQ2",
        "branch": "fork/experimental/v14.1-astra-audit-1-2-fitq2-20261227@cc83dd4d2",
        "base": "v14@3be46ad2a",
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "fitq2_nb2": fitq2,
        "mxfp4_z1z2_ds41f": mxfp4,
        "fitq2_all_bitexact": fitq2_all_exact,
        "verdict": "GO" if fitq2_all_exact else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        "fitq2_4096x4096_pct": fitq2["bench_48t"]["4096x4096"]["speedup_pct"],
        "fitq2_2560x2048_pct": fitq2["bench_48t"]["2560x2048"]["speedup_pct"],
        "fitq2_8192x4096_pct": fitq2["bench_48t"]["8192x4096"]["speedup_pct"],
        "ds41f_tg32_delta_pct": mxfp4["tg32"]["delta_pct"],
        "ds41f_pp512_delta_pct": mxfp4["pp512"]["delta_pct"],
    }, indent=2))
    return 0 if fitq2_all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
