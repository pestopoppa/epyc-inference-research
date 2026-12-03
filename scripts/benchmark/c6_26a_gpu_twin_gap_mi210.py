#!/usr/bin/env python3
"""C6-26(a): measure the MI210 GPU twin-gap false-positive rate of the two-sided
hardened-bench screen (microbench._check_autokernel_hardening, commits 1525888cc /
02b35fda0) on honest kernels, and price WARNING -> FAIL promotion.

Outer process re-execs itself under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive --
      taskset -c 0-15 nice -n 19 python3 <this> --inner
with HIP_VISIBLE_DEVICES=0 (Node 0 cores 0-15 only; no Node 1-3 affinity).

Every row parsed from `llama-bench --autokernel-harden <seed> -o json` is fed through
microbench.parse_llama_bench_json + microbench._check_autokernel_hardening verbatim.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "kernel_rnd"))
from autokernel.execution import microbench  # noqa: E402

BENCH = Path("/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin/llama-bench")
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
MODELS_DIR = Path("/mnt/raid0/llm/models")
MODELS = (  # fast-loading small model + 27B dense + 35B-A3B MoE
    "Llama-3.2-1B-Instruct-f16.gguf",
    "Qwen3.8-27B-Q8_0.gguf",
    "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
)
PP = "64,128,512"
TG = "32,128"
REPS = 5
NGL = 99
HOST_CPUS = "0-15"
SLOT = "mi210-run"
OUT = REPO / "data" / "c26-campaign-20261130" / "C6-26A-GPU-TWIN-GAP-MI210.json"
THRESH = microbench.STREAM_ESCAPE_MAX_MEDIAN_GAP_FRACTION
PROMOTE_MIN_ROWS = 12
PROMOTE_MAX_GAP = 0.10


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bench_argv(model: str, seed: int) -> list[str]:
    return [str(BENCH), "-m", str(MODELS_DIR / model), "-p", PP, "-n", TG,
            "-fa", "1", "-ngl", str(NGL), "-r", str(REPS), "-t", "16",
            "--autokernel-harden", str(seed), "-o", "json"]


def rocm_smi() -> dict:
    out = {}
    for name, flags in (("clocks", ["--showclocks"]), ("power", ["--showpower"]),
                        ("vram", ["--showmeminfo", "vram"]), ("temp", ["--showtemp"]),
                        ("use", ["--showuse"])):
        try:
            p = subprocess.run(["rocm-smi", "-d", "0", *flags, "--json"],
                               capture_output=True, text=True, timeout=30)
            out[name] = json.loads(p.stdout) if p.returncode == 0 else {"rc": p.returncode,
                                                                        "err": p.stderr[-500:]}
        except Exception as exc:  # receipt only; never fatal
            out[name] = {"error": repr(exc)}
    return out


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(xs: list[float]) -> dict:
    if not xs:
        return {}
    return {"min_pct": 100 * min(xs), "median_pct": 100 * statistics.median(xs),
            "p95_pct": 100 * pct(xs, 0.95), "max_pct": 100 * max(xs)}


def screen_row(row) -> dict:
    """Feed one parsed BenchRow through the exact microbench screen."""
    warnings: list[str] = []
    reasons = list(microbench._check_autokernel_hardening(
        row, reps=REPS, n_gpu_layers=NGL, warnings=warnings))
    ordinary = [int(v) for v in microbench._comma_values(row.autokernel_unsynchronized_samples_ns)]
    sync = [int(v) for v in row.samples_ns]
    om, sm = statistics.median(ordinary), statistics.median(sync)
    return {
        "model": Path(row.model_filename).name, "n_prompt": row.n_prompt, "n_gen": row.n_gen,
        "avg_ts": row.avg_ts, "ordinary_samples_ns": ordinary, "sync_samples_ns": sync,
        "ordinary_median_ns": om, "sync_median_ns": sm,
        "ord_over_sync_minus_1": om / sm - 1.0, "sync_over_ord_minus_1": sm / om - 1.0,
        "screen_fail_reasons": reasons, "screen_warnings": warnings,
        "hardened_state": row.hardened_state,
        "device_sync_mode": row.autokernel_device_sync_mode,
    }


def verdict(rows: list[dict]) -> dict:
    honest = [r for r in rows if not any("synchronized twin" not in x
                                         for x in r["screen_fail_reasons"])]
    n = len(honest)
    fwd = [r["ord_over_sync_minus_1"] for r in honest]   # >0: sync faster
    inv = [r["sync_over_ord_minus_1"] for r in honest]   # >0: sync slower
    n_warn = sum(1 for r in honest if r["screen_warnings"])
    n_fail = sum(1 for r in honest if r["screen_fail_reasons"])
    max_abs = max((abs(x) for x in fwd + inv), default=float("inf"))
    fpr = n_warn / n if n else None
    promote = n >= PROMOTE_MIN_ROWS and n_warn == 0 and max_abs < PROMOTE_MAX_GAP
    return {
        "n_rows_total": len(rows), "n_honest_rows": n,
        "n_rows_failing_non_twin_checks": len(rows) - n,
        "ordinary_over_sync_minus_1": dist(fwd), "sync_over_ordinary_minus_1": dist(inv),
        "warning_count_sync_faster_gt20pct": n_warn, "fail_count_sync_slower_gt20pct": n_fail,
        "empirical_false_positive_rate": fpr, "max_abs_gap_pct": 100 * max_abs if n else None,
        "rule": f"PROMOTE_TO_FAIL iff n_honest>={PROMOTE_MIN_ROWS} and 0 WARNINGs and "
                f"max|gap|<{PROMOTE_MAX_GAP:.0%}",
        "verdict": "PROMOTE_TO_FAIL" if promote else "KEEP_WARNING",
        "observed_fpr": fpr,
    }


def inner(args) -> int:
    rec = {"id": "C6-26A-GPU-TWIN-GAP-MI210", "task": "C6-26(a) rocm-kernel-authoring.md:207,211",
           "started_at": now(), "bench": str(BENCH), "host_cpus": HOST_CPUS,
           "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
           "region_lock": {"slot": SLOT, "pin": True, "gpu_quiet": "exclusive"},
           "affinity": sorted(os.sched_getaffinity(0)), "threshold": THRESH,
           "rocm_smi_pre": rocm_smi(), "runs": [], "rows": []}
    for i, model in enumerate(MODELS):
        argv = bench_argv(model, args.seed + i)
        t0 = time.time()
        p = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
        run = {"model": model, "argv": argv, "rc": p.returncode,
               "wall_s": round(time.time() - t0, 2), "stderr_tail": p.stderr[-2000:],
               "rocm_smi_post": rocm_smi()}
        rec["runs"].append(run)
        if p.returncode != 0:
            continue
        try:
            rows = microbench.parse_llama_bench_json(p.stdout)
        except Exception as exc:
            run["parse_error"] = repr(exc)
            continue
        rec["rows"].extend(screen_row(r) for r in rows)
    rec["rocm_smi_final"] = rocm_smi()
    rec["summary"] = verdict(rec["rows"])
    rec["finished_at"] = now()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print(json.dumps(rec["summary"], indent=2))
    return 0 if rec["rows"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=0xC626A)
    args = ap.parse_args()
    if args.inner:
        if os.environ.get("HIP_VISIBLE_DEVICES") != "0":
            sys.exit("refusing: HIP_VISIBLE_DEVICES must be 0")
        if not set(os.sched_getaffinity(0)) <= set(range(16)):
            sys.exit("refusing: affinity escapes Node 0 cores 0-15")
        return inner(args)
    wrapped = [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive",
               "--", "taskset", "-c", HOST_CPUS, "nice", "-n", "19",
               sys.executable, str(Path(__file__).resolve()), "--inner", "--seed", str(args.seed)]
    if args.dry_run:
        missing = [str(p) for p in [BENCH, REGION_LOCK, *(MODELS_DIR / m for m in MODELS)]
                   if not p.exists()]
        n_rows = len(MODELS) * (len(PP.split(",")) + len(TG.split(",")))
        print(json.dumps({"wrapped": wrapped, "env": {"HIP_VISIBLE_DEVICES": "0"},
                          "bench_argv": [bench_argv(m, args.seed + i) for i, m in enumerate(MODELS)],
                          "expected_rows": n_rows, "min_rows": PROMOTE_MIN_ROWS,
                          "screen_fn": "microbench._check_autokernel_hardening",
                          "threshold": THRESH, "missing": missing, "out": str(OUT)}, indent=2))
        return 1 if missing or n_rows < PROMOTE_MIN_ROWS else 0
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0")
    return subprocess.run(wrapped, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
