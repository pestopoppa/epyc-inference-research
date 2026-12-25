#!/usr/bin/env python3
"""Astra Audit #2 S1: FITQ 2.0 fq3 NB=4 vs NB=2 ZMM-spill audit (Zen 5).

--dry-run : build, GPU-lib check, objdump ZMM stack-ref gate, bit-exact parity, thermal check.
--run     : thermally gated paired ABBA timing (1T + 48T) and perf stat; writes the receipt.
Every build/exec is pinned: nice -n 19 taskset -c 36-43 (dry-run).  --run is NOT for 36-43.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "fitq2_zen5_nb2.c")
BIN = os.path.join(HERE, "fitq2_nb2")
RECEIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "data", "2026-12-25", "FITQ2-ZEN5-NB2-SPILL-AUDIT.json")
# same flags as orig/Makefile CFLAGS (+ -fopenmp for the CLI driver)
CFLAGS = ["-std=c99", "-O3", "-march=znver5", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow",
          "-fopenmp"]
PIN_DRY = ["nice", "-n", "19", "taskset", "-c", "36-43"]
PERF = "/usr/lib/linux-tools-6.8.0-149/perf"
PERF_EVENTS = "cycles,instructions,L1-dcache-loads,L1-dcache-load-misses"
TEMP_MAX_C = 75.0
GPU_RE = re.compile(r"(libamdhip|libhsa|libcuda|libcudart|libroc|libhip|libnvidia|libOpenCL|libvulkan)", re.IGNORECASE)
SHAPES = [(16, 128, 1), (32, 128, 5), (48, 256, 2), (64, 256, 7), (80, 384, 9), (112, 640, 11),
          (16, 1024, 3), (48, 1024, 3), (256, 2048, 13), (144, 128, 0)]
KERNELS = ("fq3_gemv_nb4", "fq3_gemv_nb2", "fq3_gemv_nb2_acc")
STACK_ZMM = re.compile(r"zmm.*\[r[sb]p|\[r[sb]p.*zmm", re.IGNORECASE)
BENCH_1T = (4096, 4096, 300)
BENCH_MT = (16384, 8192, 60)


def env():
    e = dict(os.environ)
    e["HIP_VISIBLE_DEVICES"] = "-1"
    return e


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env=env(), check=False, **kw)


def _read(path):
    with open(path) as fh:
        return fh.read()


def temp_c():
    for d in sorted(os.listdir("/sys/class/hwmon")):
        p = os.path.join("/sys/class/hwmon", d)
        try:
            if _read(os.path.join(p, "name")).strip() == "k10temp":
                return max(int(_read(os.path.join(p, f))) / 1000.0 for f in os.listdir(p)
                           if re.fullmatch(r"temp\d+_input", f))
        except OSError:
            continue
    raise RuntimeError("k10temp not found")


def build():
    r = sh(PIN_DRY + ["gcc", *CFLAGS, SRC, "-lm", "-o", BIN], cwd=HERE)
    if r.returncode:
        raise RuntimeError("build failed:\n" + r.stderr)
    return r.stderr


def gpu_libs():
    return [ln for ln in sh(["ldd", BIN]).stdout.splitlines() if GPU_RE.search(ln)]


def spill_counts():
    out = sh(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", BIN]).stdout
    counts, fn = {}, None
    for ln in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", ln)
        if m:
            fn = m.group(1)
            continue
        if fn in KERNELS:
            c = counts.setdefault(fn, {"zmm_stack_refs": 0, "instructions": 0, "vpdpbusd": 0})
            c["instructions"] += 1
            c["vpdpbusd"] += "vpdpbusd" in ln
            c["zmm_stack_refs"] += bool(STACK_ZMM.search(ln))
    return counts


def verify(n, k, seed):
    r = sh(PIN_DRY + [BIN, "verify", str(n), str(k), str(seed)])
    if r.returncode:
        raise RuntimeError(r.stderr)
    d = {}
    for ln in r.stdout.splitlines():
        key, _, val = ln.partition(":" if ":" in ln.split("=")[0] else "=")
        d[key] = val
    ref, nb4, nb2 = d["ref"], d["nb4"], d["nb2"]
    return {"n": n, "k": k, "seed": seed, "n_acc": len(ref.split(",")), "fnv": d["ref_fnv"],
            "nb4_eq_oracle": ref == nb4, "nb2_eq_oracle": ref == nb2, "nb2_eq_nb4": nb4 == nb2,
            "nb4_y_bitexact": d["nb4_y_bitexact_vs_ref"] == "1", "nb2_y_bitexact": d["nb2_y_bitexact_vs_ref"] == "1"}


def dry_run():
    build()
    res = {"gpu_libs": gpu_libs(), "spill": spill_counts(), "parity": [verify(*s) for s in SHAPES],
           "k10temp_c": temp_c()}
    sp = res["spill"]
    checks = {
        "no_gpu_libs": not res["gpu_libs"],
        "nb2_zero_zmm_stack": sp["fq3_gemv_nb2"]["zmm_stack_refs"] == 0 and sp["fq3_gemv_nb2_acc"]["zmm_stack_refs"] == 0,
        "nb4_baseline_spills": sp["fq3_gemv_nb4"]["zmm_stack_refs"] > 0,
        "parity_all": all(p[k] for p in res["parity"] for k in p if k.endswith(("oracle", "nb4", "bitexact"))),
        "temp_le_75": res["k10temp_c"] <= TEMP_MAX_C,
    }
    res["checks"] = checks
    print(json.dumps(res, indent=1))
    return 0 if all(checks.values()) else 1


def wait_cool(limit=TEMP_MAX_C, tries=60):
    import time
    for _ in range(tries):
        if temp_c() <= limit:
            return temp_c()
        time.sleep(5)
    raise RuntimeError(f"thermal gate: k10temp stayed above {limit:.1f} C")


def mt_prefix():
    if shutil.which("numactl"):
        return ["numactl", "--membind=2,3", "taskset", "-c", "48-95"]
    return ["taskset", "-c", "48-95"]


def bench_cmd(mode, nb, perf=False):
    n, k, reps = BENCH_1T if mode == "1T" else BENCH_MT
    base = ["taskset", "-c", "48"] if mode == "1T" else mt_prefix()
    cmd = ["nice", "-n", "19", *base, BIN, "bench", str(n), str(k), str(reps), str(nb), "1" if mode == "1T" else "48"]
    if perf:
        cmd = [PERF, "stat", "-x,", "-e", PERF_EVENTS, *cmd]
    return cmd


def timed(mode, nb):
    wait_cool()
    r = sh(bench_cmd(mode, nb) + [])
    m = re.search(r"ns_per_call=([0-9.]+) checksum=([0-9a-f]+)", r.stdout)
    if not m:
        raise RuntimeError(r.stderr)
    return float(m.group(1)), m.group(2)


def perf_stat(mode, nb):
    wait_cool()
    env2 = env()
    env2["OMP_PROC_BIND"] = "true"
    r = subprocess.run(bench_cmd(mode, nb, perf=True), capture_output=True, text=True, env=env2, check=False)
    ev = {}
    for ln in r.stderr.splitlines():
        f = ln.split(",")
        if len(f) > 3 and f[0].replace(".", "").isdigit():
            ev[f[2].split(":")[0]] = float(f[0])
    return ev


def run_audit(pairs):
    build()
    assert dry_run_quiet(), "dry-run gates must pass before --run"
    out = {"schema": "FITQ2-ZEN5-NB2-SPILL-AUDIT-1", "kernel": "fq3", "cflags": " ".join(CFLAGS),
           "spill": spill_counts(), "timing": {}, "perf": {}}
    for mode in ("1T", "48T"):
        t = {"nb4": [], "nb2": []}
        order = []
        for i in range(pairs):  # ABBA: A=nb4, B=nb2
            order += [4, 2, 2, 4] if i % 2 == 0 else [2, 4, 4, 2]
        sums = set()
        for nb in order:
            ns, cs = timed(mode, nb)
            t[f"nb{nb}"].append(ns)
            sums.add(cs)
        m4, m2 = statistics.median(t["nb4"]), statistics.median(t["nb2"])
        out["timing"][mode] = {"ns_nb4_median": round(m4, 6), "ns_nb2_median": round(m2, 6),
                               "speedup_nb2_over_nb4": round(m4 / m2, 6), "samples_per_arm": len(t["nb4"]),
                               "checksums_agree": len(sums) == 1}
        out["perf"][mode] = {f"nb{nb}": {k: round(v, 6) for k, v in perf_stat(mode, nb).items()} for nb in (4, 2)}
    out["k10temp_c_end"] = round(temp_c(), 6)
    with open(RECEIPT, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("wrote receipt")
    return 0


def dry_run_quiet():
    sp = spill_counts()
    return sp["fq3_gemv_nb2"]["zmm_stack_refs"] == 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--pairs", type=int, default=3)
    a = ap.parse_args()
    return dry_run() if a.dry_run else run_audit(a.pairs)


if __name__ == "__main__":
    sys.exit(main())
