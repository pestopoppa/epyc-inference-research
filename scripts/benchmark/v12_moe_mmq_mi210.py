#!/usr/bin/env python3
"""V12 gate: upstream MoE MMQ/MMF (#31047 + #32067, db6e603d6) vs s1-postv11 baseline (c1f2d3daa) on MI210.

Every GPU command runs under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- <cmd>
with HIP_VISIBLE_DEVICES=0 and LD_LIBRARY_PATH=<bin_dir>:/opt/rocm/lib.

Steps: (1) test-backend-ops MUL_MAT_ID on the MMQ build (fail-closed), (2) ABBA pairs of llama-bench
(baseline, mmq_opt, mmq_opt, baseline), (3) JSON receipt: KEEP_V12 / NEUTRAL / REGRESS / FAIL_CORRECTNESS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WTS = Path("/mnt/raid0/llm/worktrees-cow/worktrees")
ARMS = {
    "baseline": {"wt": WTS / "s1-postv11-gpu-20261203", "bin": WTS / "s1-postv11-gpu-20261203/build-hip/bin",
                 "expect": "c1f2d3daa"},
    "mmq_opt": {"wt": WTS / "s1-moe-mmq-20261204", "bin": WTS / "s1-moe-mmq-20261204/build-hip-mmq/bin",
                "expect": "db6e603d6"},
}
TBO = ARMS["mmq_opt"]["bin"] / "test-backend-ops"
MODELS = Path("/mnt/raid0/llm/models")
MODEL_CANDIDATES = ("Qwen3.6-35B-A3B-Q8_0.gguf", "Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
SLOT = "mi210-run"
OUT = REPO / "data/c26-campaign-20261130/V12-MOE-MMQ-MI210.json"
KEEP_PCT, REGRESS_PCT = 2.0, -2.0  # geomean thresholds
BENCH_ARGS = ["-ngl", "99", "-fa", "1", "-p", "512,2048", "-n", "128", "-r", "3", "-o", "json"]
PASSED_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+tests passed")


def env(arm: str) -> dict:
    e = dict(os.environ)
    e["HIP_VISIBLE_DEVICES"] = "0"
    e["LD_LIBRARY_PATH"] = f"{ARMS[arm]['bin']}:/opt/rocm/lib"
    return e


def locked(cmd: list[str]) -> list[str]:
    return [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--", *cmd]


def run(cmd: list[str], e: dict, dry: bool, timeout: int = 3600) -> tuple[int, str, str]:
    print("+", " ".join(cmd), flush=True)
    if dry:
        return 0, "", ""
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def pick_model() -> Path | None:
    for name in MODEL_CANDIDATES:
        p = MODELS / name
        if p.is_file():
            return p
    return None


def sha(wt: Path) -> str:
    return subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def correctness(dry: bool) -> dict:
    rc, so, se = run(locked([str(TBO), "test", "-b", "ROCm0", "-o", "MUL_MAT_ID"]), env("mmq_opt"), dry)
    txt = so + se
    m = PASSED_RE.findall(txt)
    passed, total = (int(m[-1][0]), int(m[-1][1])) if m else (None, None)
    ok = dry or (rc == 0 and total is not None and total > 0 and passed == total)
    return {"op": "MUL_MAT_ID", "rc": rc, "passed": passed, "total": total, "ok": ok,
            "fail_lines": [ln.strip() for ln in txt.splitlines() if "FAIL" in ln][:20], "tail": txt[-1500:]}


def bench(arm: str, model: Path, dry: bool) -> tuple[dict, dict]:
    rc, so, se = run(locked([str(ARMS[arm]["bin"] / "llama-bench"), "-m", str(model), *BENCH_ARGS]), env(arm), dry)
    tests: dict[str, float] = {}
    try:
        for r in json.loads(so) if so.strip() else []:
            key = f"pp{r['n_prompt']}" if r.get("n_gen", 0) == 0 else f"tg{r['n_gen']}"
            tests[key] = float(r["avg_ts"])
    except (json.JSONDecodeError, KeyError, TypeError) as ex:
        return {}, {"rc": rc, "parse_error": repr(ex), "tail": (so + se)[-800:]}
    return tests, {"rc": rc, "stderr_tail": se[-400:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=3, help="interleaved ABBA pairs")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    model = a.model or pick_model()
    need = [TBO, REGION_LOCK, *(ARMS[k]["bin"] / "llama-bench" for k in ARMS)]
    missing = [str(p) for p in need if not p.exists()] + ([] if model else ["<Qwen3.6-35B-A3B Q8_0 gguf>"])
    rec: dict = {"id": "V12-MOE-MMQ-MI210", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dry_run": a.dry_run,
                 "targets": {"moe_mmq_mmf": "#31047+#32067/db6e603d6", "baseline": "c1f2d3daa"},
                 "arms": {k: {"worktree": str(v["wt"]), "bin": str(v["bin"]), "commit": sha(v["wt"]),
                              "expected": v["expect"]} for k, v in ARMS.items()},
                 "model": str(model) if model else None, "bench_args": BENCH_ARGS, "missing": missing,
                 "region_lock": {"slot": SLOT, "pin": True, "gpu_quiet": "exclusive"}}
    if missing and not a.dry_run:
        print("missing:", missing, file=sys.stderr)
        return 2

    corr = correctness(a.dry_run)
    rec["correctness"] = corr
    runs: list[dict] = []
    samples: dict[str, dict[str, list[float]]] = {}
    if corr["ok"]:
        for pair in range(a.pairs):
            for arm in ("baseline", "mmq_opt", "mmq_opt", "baseline"):
                tests, meta = bench(arm, model or Path("<model>"), a.dry_run)
                runs.append({"pair": pair, "arm": arm, **meta, "tests": tests})
                for t, v in tests.items():
                    samples.setdefault(t, {"baseline": [], "mmq_opt": []})[arm].append(v)
    rec["bench_runs"] = runs

    per_test, ratios = {}, []
    for t, d in samples.items():
        if d["baseline"] and d["mmq_opt"]:
            b, m = statistics.median(d["baseline"]), statistics.median(d["mmq_opt"])
            ratios.append(m / b)
            per_test[t] = {"baseline_ts_med": b, "mmq_opt_ts_med": m, "speedup_pct": round((m / b - 1) * 100, 2),
                           "n": [len(d["baseline"]), len(d["mmq_opt"])]}
    geo = math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None
    rec["per_test"] = per_test
    rec["geomean_speedup_pct"] = round((geo - 1) * 100, 2) if geo else None

    if not corr["ok"]:
        verdict = "FAIL_CORRECTNESS"
    elif geo is None:
        verdict = "DRY_RUN" if a.dry_run else "REGRESS"
    elif (geo - 1) * 100 < REGRESS_PCT or any(v["speedup_pct"] < 2 * REGRESS_PCT for v in per_test.values()):
        verdict = "REGRESS"
    elif (geo - 1) * 100 >= KEEP_PCT:
        verdict = "KEEP_V12"
    else:
        verdict = "NEUTRAL"
    rec["verdict"] = verdict
    rec["verdict_rule"] = (f"FAIL_CORRECTNESS if MUL_MAT_ID passed!=total; REGRESS if geomean<{REGRESS_PCT}% or any "
                           f"test<{2 * REGRESS_PCT}%; KEEP_V12 if geomean>={KEEP_PCT}%; else NEUTRAL")

    if a.dry_run:
        print(json.dumps({k: rec[k] for k in ("model", "verdict", "missing")}, indent=1))
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"verdict={verdict} geomean={rec['geomean_speedup_pct']}% -> {a.out}")
    return 0 if verdict in ("KEEP_V12", "NEUTRAL") else 1


if __name__ == "__main__":
    sys.exit(main())
