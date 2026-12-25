#!/usr/bin/env python3
"""Astra Audit #1 (Z1 + Z2): Live 48T Zen 5 paired ABBA & perf stat on DS41F-1214-AD-MXFP4.

Isolated experimental builds off v14@3be46ad2a (sealed v14 untouched, 0 GPU libs, HIP_VISIBLE_DEVICES=-1).
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess as sp
import sys
import time
from pathlib import Path

HERE = Path("/mnt/raid0/llm/tmp/s2_z1z2_mxfp4")
MODEL = Path(
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/"
    "AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
)
PERF = "/usr/lib/linux-tools-6.8.0-149/perf"
PERF_EVENTS = "cycles,instructions,L1-dcache-loads,L1-dcache-load-misses"
NUMA = ["numactl", "--interleave=2,3", "taskset", "-c", "48-95"]
TEMP_MAX_C = 75.0
PII_RE = re.compile(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])")
BANNED_GPU = ("libamdhip", "libhsa", "libcuda", "libroc", "libhip", "libkfd", "libggml-hip")
RECEIPT = HERE / "ASTRA-Z1Z2-MXFP4-ZEN5-ABBA.json"
CACHE = HERE / "abba_cache"


def k10temp_c() -> float:
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = d / "name"
        if name_p.exists() and name_p.read_text().strip() == "k10temp":
            vals = [int(p.read_text()) / 1000.0 for p in d.glob("temp*_input")]
            if vals:
                return max(vals)
    raise RuntimeError("k10temp not found")


def thermal_gate(limit: float = TEMP_MAX_C) -> float:
    for _ in range(12):
        t = k10temp_c()
        if t <= limit:
            return t
        print(f"  [thermal] {t:.1f}C > {limit}C, cooling 5s...", flush=True)
        time.sleep(5)
    raise RuntimeError(f"k10temp stayed > {limit}C")


def env_for(snap: str) -> dict[str, str]:
    e = dict(os.environ)
    e["HIP_VISIBLE_DEVICES"] = "-1"
    e["LD_LIBRARY_PATH"] = str(HERE / f"bin-{snap}")
    return e


def check_snap(snap: str) -> dict:
    bdir = HERE / f"bin-{snap}"
    bench = bdir / "llama-bench"
    so = bdir / "libggml-cpu.so.0"
    assert bench.exists() and so.exists(), f"missing {snap}"
    out = sp.check_output(["ldd", str(bench)], env=env_for(snap), text=True)
    gpu_hits = [lib for lib in BANNED_GPU if lib in out.lower()]
    local_so = str(so) in out
    assert not gpu_hits, f"GPU libs in {snap}: {gpu_hits}"
    assert local_so, f"{snap} llama-bench did not resolve local libggml-cpu.so.0:\n{out}"
    return {"exists": True, "gpu_libs": gpu_hits, "resolves_local_cpu_so": local_so}


def objdump_audit(snap: str) -> dict:
    so = HERE / f"bin-{snap}" / "libggml-cpu.so.0"
    nm_out = sp.check_output(["nm", "-C", str(so)], text=True)
    outlined = any(
        "mul_mat_mxfp4_q8_2H_zmm_up_gate_ny1" in ln and "lambda" in ln
        for ln in nm_out.splitlines()
    )
    nm_raw = sp.check_output(["nm", str(so)], text=True)
    ny_refs = {}
    for k in (4, 8):
        sym = next(
            ln.split()[2]
            for ln in nm_raw.splitlines()
            if f"mul_mat_mxfp4_q8_2H_zmm_nyNILi{k}E" in ln
        )
        dis = sp.check_output(["objdump", "-d", "-M", "intel", f"--disassemble={sym}", str(so)], text=True)
        refs = sum(
            1
            for ln in dis.splitlines()
            if re.search(r"zmm.*\[(rsp|rbp)|\[(rsp|rbp).*zmm", ln, re.IGNORECASE)
        )
        ny_refs[f"ny{k}_zmm_stack_refs"] = refs
    return {"z1_dot_row_outlined": outlined, **ny_refs}


def run_bench_cell(snap: str, p_arg: str, n_arg: str, reps: int = 3) -> dict:
    t0 = thermal_gate()
    bench = HERE / f"bin-{snap}" / "llama-bench"
    cmd = NUMA + [
        str(bench),
        "-m", str(MODEL),
        "-ngl", "0",
        "-t", "48",
        "-fa", "1",
        "-mmp", "1",
        "-p", p_arg,
        "-n", n_arg,
        "-r", str(reps),
        "-o", "json",
    ]
    res = sp.run(cmd, env=env_for(snap), text=True, encoding="utf-8", errors="replace", capture_output=True, check=True)
    rows = json.loads(res.stdout)
    parsed = {}
    for r in rows:
        if r["n_prompt"] > 0 and r["n_gen"] == 0:
            key = f"pp{r['n_prompt']}"
        elif r["n_gen"] > 0 and r["n_prompt"] == 0:
            key = f"tg{r['n_gen']}"
        else:
            key = f"p{r['n_prompt']}_n{r['n_gen']}"
        parsed[key] = {
            "avg_ts": r["avg_ts"],
            "stddev_ts": r["stddev_ts"],
            "samples_ts": r["samples_ts"],
            "avg_ms": r["avg_ns"] / 1e6,
        }
    return {"snap": snap, "k10temp_start_c": t0, "k10temp_end_c": k10temp_c(), "metrics": parsed}


def run_abba(tag: str, snap_a: str, snap_b: str, p_arg: str, n_arg: str, reps: int = 3) -> dict:
    CACHE.mkdir(exist_ok=True)
    cp = CACHE / f"{tag}.json"
    if cp.exists():
        print(f"[cache] {tag}", flush=True)
        return json.loads(cp.read_text())
    order = [("A1", snap_a), ("B1", snap_b), ("B2", snap_b), ("A2", snap_a)]
    runs = []
    for lbl, snap in order:
        print(f"  [{tag}] {lbl}={snap} (-p {p_arg} -n {n_arg} -r {reps})...", flush=True)
        r = run_bench_cell(snap, p_arg, n_arg, reps=reps)
        r["slot"] = lbl
        runs.append(r)
        s_str = " ".join(f"{k}={v['avg_ts']:.2f}" for k, v in r["metrics"].items())
        print(f"    -> {s_str} (temp={r['k10temp_end_c']:.1f}C)", flush=True)
    keys = list(runs[0]["metrics"].keys())
    summary = {}
    for k in keys:
        a_vals = [r["metrics"][k]["avg_ts"] for r in runs if r["slot"].startswith("A")]
        b_vals = [r["metrics"][k]["avg_ts"] for r in runs if r["slot"].startswith("B")]
        a_all = [x for r in runs if r["slot"].startswith("A") for x in r["metrics"][k]["samples_ts"]]
        b_all = [x for r in runs if r["slot"].startswith("B") for x in r["metrics"][k]["samples_ts"]]
        a_med = statistics.median(a_all)
        b_med = statistics.median(b_all)
        a_mean = statistics.mean(a_vals)
        b_mean = statistics.mean(b_vals)
        summary[k] = {
            "base_mean_ts": a_mean,
            "cand_mean_ts": b_mean,
            "delta_pct_mean": (b_mean / a_mean - 1.0) * 100.0,
            "base_median_ts": a_med,
            "cand_median_ts": b_med,
            "delta_pct_median": (b_med / a_med - 1.0) * 100.0,
            "ratio_median": b_med / a_med,
            "n_samples_per_arm": len(a_all),
        }
    out = {"tag": tag, "base": snap_a, "cand": snap_b, "runs": runs, "summary": summary}
    cp.write_text(json.dumps(out, indent=2))
    return out


def run_perf(snap: str) -> dict:
    CACHE.mkdir(exist_ok=True)
    cp = CACHE / f"perf-{snap}.json"
    if cp.exists():
        print(f"[cache] perf-{snap}", flush=True)
        return json.loads(cp.read_text())
    thermal_gate()
    bench = HERE / f"bin-{snap}" / "llama-bench"
    cmd = NUMA + [
        PERF, "stat", "-x,", "-e", PERF_EVENTS, "--",
        str(bench),
        "-m", str(MODEL),
        "-ngl", "0", "-t", "48", "-fa", "1", "-mmp", "1",
        "-p", "4,8", "-n", "64", "-r", "1", "-o", "json",
    ]
    print(f"  [perf] {snap}...", flush=True)
    res = sp.run(cmd, env=env_for(snap), text=True, encoding="utf-8", errors="replace", capture_output=True, check=True)
    counters_m = {}
    for ln in res.stderr.splitlines():
        parts = ln.split(",")
        if len(parts) >= 3 and parts[2].strip() in PERF_EVENTS.split(","):
            try:
                counters_m[parts[2].strip() + "_millions"] = float(parts[0].strip()) / 1e6
            except ValueError:
                pass
    rows = json.loads(res.stdout)
    ts = {f"{'pp' + str(r['n_prompt']) if r['n_prompt'] else 'tg' + str(r['n_gen'])}": r["avg_ts"] for r in rows}
    out = {"snap": snap, "counters_millions": counters_m, "ts": ts, "k10temp_end_c": k10temp_c()}
    cp.write_text(json.dumps(out, indent=2))
    return out


def rnd(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    return x


def main() -> int:
    snaps = ("base", "1a", "1b", "1ab-z2")
    print("[1/5] Checking binaries & objdump...", flush=True)
    checks = {s: check_snap(s) for s in snaps}
    disasm = {s: objdump_audit(s) for s in snaps}
    print("  disasm:", json.dumps(disasm), flush=True)

    print("[2/5] Warmup load DS41F-1214-AD-MXFP4 into page cache...", flush=True)
    run_bench_cell("base", "4", "16", reps=1)

    print("[3/5] Live 48T ABBA Pair 1: base vs 1a (Z1 clean C++ de-outlining, tg128)...", flush=True)
    abba_1a = run_abba("abba_base_vs_1a_tg128", "base", "1a", "0", "128", reps=3)

    print("[4/5] Live 48T ABBA Pair 2: base vs 1b (Z1 vpermb + scale overlap, tg128)...", flush=True)
    abba_1b = run_abba("abba_base_vs_1b_tg128", "base", "1b", "0", "128", reps=3)

    print("[5/5] Live 48T ABBA Pair 3: base vs 1ab-z2 (Z1 1A+1B + Z2 ny4/8, tg128 + pp4 + pp8) + perf stat...", flush=True)
    abba_1ab_z2 = run_abba("abba_base_vs_1abz2_w1_w4_w8", "base", "1ab-z2", "4,8", "128", reps=3)
    perf_base = run_perf("base")
    perf_cand = run_perf("1ab-z2")

    perf_deltas = {}
    for ev in PERF_EVENTS.split(","):
        k = ev + "_millions"
        if k in perf_base["counters_millions"] and k in perf_cand["counters_millions"] and perf_base["counters_millions"][k] > 0:
            perf_deltas[ev] = (perf_cand["counters_millions"][k] / perf_base["counters_millions"][k] - 1.0) * 100.0

    receipt = {
        "schema": "ASTRA-Z1Z2-MXFP4-ZEN5-ABBA-1",
        "baseline_commit": "3be46ad2a",
        "model": MODEL.name,
        "hardware": "Zen 5 NUMA nodes 2+3 cores 48-95, 48T, --interleave=2,3, pure CPU, HIP_VISIBLE_DEVICES=-1",
        "binaries": checks,
        "objdump": disasm,
        "abba": {
            "z1_1a_only": abba_1a,
            "z1_1b_only": abba_1b,
            "z1_1ab_plus_z2": abba_1ab_z2,
        },
        "perf_stat": {
            "base": perf_base,
            "cand_1ab_z2": perf_cand,
            "delta_pct": perf_deltas,
        },
        "k10temp_end_c": k10temp_c(),
    }
    text = json.dumps(rnd(receipt), indent=2, allow_nan=False) + "\n"
    hits = PII_RE.findall(text)
    assert not hits, f"PII bare 12-19 digit hits: {hits[:5]}"
    RECEIPT.write_text(text)
    print(f"WROTE {RECEIPT} ({len(text)} B, pii_hits=0)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
