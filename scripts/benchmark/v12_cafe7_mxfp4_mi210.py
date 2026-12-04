#!/usr/bin/env python3
"""V12 gate: CAFE-7 (P4) direct-packed exact MXFP4 path (GGML_CUDA_CAFE7_MXFP4_EXACT) on MI210.

Every GPU command runs under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- <cmd>
with HIP_VISIBLE_DEVICES=0 and LD_LIBRARY_PATH=<bin_dir>:/opt/rocm/lib.

Steps: (a) host-only test-cafe7-seqmoe must PASS; (b) live witness: with EXACT=1 the stderr line
"[CAFE7-MXFP4] direct-packed exact path active" must fire and with EXACT=0 it must not. Vehicle preference:
test-backend-ops MUL_MAT/MUL_MAT_ID (if built; also checks correctness) else llama-bench on the smallest
MXFP4 GGUF under /mnt/raid0/llm/models that fits --max-model-gb. No vehicle => NO_WITNESS_VEHICLE.
Verdicts: KEEP_V12 / FAIL_HOST / FAIL_CORRECTNESS / NO_WITNESS / NO_WITNESS_VEHICLE.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WT = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-p4-cafe7-20261204")
BIN_DIR = WT / "build-hip-cafe7/bin"
SEQMOE, TBO, BENCH = BIN_DIR / "test-cafe7-seqmoe", BIN_DIR / "test-backend-ops", BIN_DIR / "llama-bench"
MODELS = Path("/mnt/raid0/llm/models")
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
SLOT = "mi210-run"
OUT = REPO / "data/c26-campaign-20261130/V12-CAFE7-MXFP4-MI210.json"
WITNESS = "[CAFE7-MXFP4] direct-packed exact path active"
PASSED_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+tests passed")
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def env(exact: int | None) -> dict:
    e = dict(os.environ)
    e["HIP_VISIBLE_DEVICES"] = "0"
    e["LD_LIBRARY_PATH"] = f"{BIN_DIR}:/opt/rocm/lib"
    if exact is not None:
        e["GGML_CUDA_CAFE7_MXFP4_EXACT"] = str(exact)
    return e


def locked(cmd: list[str]) -> list[str]:
    return [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--", *cmd]


def run(cmd: list[str], e: dict, dry: bool, timeout: int = 1800) -> tuple[int, str]:
    print("+", " ".join(cmd), flush=True)
    if dry:
        return 0, ""
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def mxfp4_models(max_gb: float) -> list[dict]:
    """MXFP4 GGUFs (shard sets grouped), smallest first, with fit flag vs max_gb."""
    groups: dict[str, dict] = {}
    for p in MODELS.rglob("*.gguf"):
        if "mxfp4" not in p.name.lower():
            continue
        m = SHARD_RE.search(p.name)
        key = str(p.parent / SHARD_RE.sub("", p.name)) if m else str(p)
        g = groups.setdefault(key, {"first": None, "bytes": 0, "files": 0})
        g["bytes"] += p.stat().st_size
        g["files"] += 1
        if not m or m.group(1) == "00001":
            g["first"] = str(p)
    out = [{"model": g["first"], "gb": round(g["bytes"] / 1e9, 2), "files": g["files"],
            "fits": g["bytes"] / 1e9 <= max_gb} for g in groups.values() if g["first"]]
    return sorted(out, key=lambda x: x["gb"])


def host_suite(dry: bool) -> dict:
    rc, txt = run([str(SEQMOE)], env(None), dry, timeout=600)  # host-only: no region-lock / GPU
    return {"rc": rc, "ok": dry or (rc == 0 and "FAIL" not in txt), "tail": txt[-1500:]}


def tbo_witness(op: str, exact: int, dry: bool) -> dict:
    rc, txt = run(locked([str(TBO), "test", "-b", "ROCm0", "-o", op]), env(exact), dry)
    m = PASSED_RE.findall(txt)
    passed, total = (int(m[-1][0]), int(m[-1][1])) if m else (None, None)
    return {"vehicle": "test-backend-ops", "op": op, "exact": exact, "rc": rc, "passed": passed, "total": total,
            "ok": dry or (rc == 0 and total is not None and total > 0 and passed == total),
            "witness": WITNESS in txt, "tail": txt[-1200:]}


def bench_witness(model: str, exact: int, dry: bool) -> dict:
    cmd = [str(BENCH), "-m", model, "-ngl", "99", "-fa", "1", "-p", "512", "-n", "32", "-r", "1", "-o", "json"]
    rc, txt = run(locked(cmd), env(exact), dry, timeout=3600)
    return {"vehicle": "llama-bench", "model": model, "exact": exact, "rc": rc, "ok": dry or rc == 0,
            "witness": WITNESS in txt, "tail": txt[-1200:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-model-gb", type=float, default=56.0, help="MI210 64 GB VRAM headroom")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    missing = [str(p) for p in (SEQMOE, REGION_LOCK) if not p.exists()]
    sha = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    models = mxfp4_models(a.max_model_gb)
    fit = [m for m in models if m["fits"]]
    vehicle = "test-backend-ops" if TBO.exists() else ("llama-bench" if fit and BENCH.exists() else None)
    rec: dict = {"id": "V12-CAFE7-MXFP4-MI210", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": sha,
                 "worktree": str(WT), "bin_dir": str(BIN_DIR), "dry_run": a.dry_run, "missing": missing,
                 "tbo_built": TBO.exists(), "mxfp4_models": models, "vehicle": vehicle, "witness_string": WITNESS,
                 "region_lock": {"slot": SLOT, "pin": True, "gpu_quiet": "exclusive"}}
    if missing and not a.dry_run:
        print("missing:", missing, file=sys.stderr)
        return 2

    host = host_suite(a.dry_run)
    rec["host_suite"] = host
    live: list[dict] = []
    if host["ok"] and vehicle == "test-backend-ops":
        live = [tbo_witness(op, x, a.dry_run) for op in ("MUL_MAT", "MUL_MAT_ID") for x in (1, 0)]
    elif host["ok"] and vehicle == "llama-bench":
        live = [bench_witness(fit[0]["model"], x, a.dry_run) for x in (1, 0)]
    rec["live"] = live

    on = [r for r in live if r["exact"] == 1]
    off = [r for r in live if r["exact"] == 0]
    if not host["ok"]:
        verdict = "FAIL_HOST"
    elif vehicle is None:
        verdict = "NO_WITNESS_VEHICLE"
    elif a.dry_run:
        verdict = "DRY_RUN"
    elif not all(r["ok"] for r in live):
        verdict = "FAIL_CORRECTNESS"
    elif not any(r["witness"] for r in on) or any(r["witness"] for r in off):
        verdict = "NO_WITNESS"
    else:
        verdict = "KEEP_V12"
    rec["verdict"] = verdict
    rec["verdict_rule"] = ("FAIL_HOST if test-cafe7-seqmoe rc!=0/FAIL; FAIL_CORRECTNESS if any live run fails; "
                           "NO_WITNESS unless witness fires with EXACT=1 and never with EXACT=0")

    if a.dry_run:
        print(json.dumps({k: rec[k] for k in ("commit", "vehicle", "verdict", "missing")}, indent=1))
        print("mxfp4_models:", json.dumps(models))
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"verdict={verdict} vehicle={vehicle} -> {a.out}")
    return 0 if verdict == "KEEP_V12" else 1


if __name__ == "__main__":
    sys.exit(main())
