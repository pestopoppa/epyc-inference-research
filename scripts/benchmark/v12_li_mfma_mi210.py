#!/usr/bin/env python3
"""V12 gate: CDNA2 gfx90a MFMA lightning indexer (#29050 / 04db937fe) + PAD_REFLECT_1D (#32179 / 724b575d1) on MI210.

Every GPU command runs under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- <cmd>
with HIP_VISIBLE_DEVICES=0 and LD_LIBRARY_PATH=<bin_dir>:/opt/rocm/lib.

Steps: (1) correctness LI MFMA on/off + PAD_REFLECT_1D, (2) perf ABBA (BASE, MFMA, MFMA, BASE) x reps,
(3) JSON receipt with verdict KEEP_V12 / CORRECTNESS_FAIL / REGRESS.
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
WT = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
BIN_DIR = WT / "build-hip/bin"
TBO = BIN_DIR / "test-backend-ops"
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
SLOT = "mi210-run"
OUT = REPO / "data/c26-campaign-20261130/V12-LI-MFMA-MI210.json"
REGRESS_PCT = -2.0  # geomean below this => REGRESS

PASSED_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+tests passed")
PERF_RE = re.compile(
    r"^\s*(?P<shape>[A-Z_0-9]+\(.*?\)):\s+(?P<runs>\d+)\s+runs\s+-\s+(?P<us>[\d.]+)\s+us/run"
    r"(?:\s+-\s+(?P<work>[\d.]+)\s+(?P<wunit>[KMGT]?FLOP|[kMG]?B)/run\s+-\s+(?P<rate>[\d.]+)\s+(?P<runit>[KMGT]?FLOPS|[kMGT]?B/s))?"
)


def env(mfma: int | None) -> dict:
    e = dict(os.environ)
    e["HIP_VISIBLE_DEVICES"] = "0"
    e["LD_LIBRARY_PATH"] = f"{BIN_DIR}:/opt/rocm/lib"
    if mfma is not None:
        e["GGML_CUDA_DISABLE_LI_MFMA"] = "0" if mfma else "1"
    return e


def locked(cmd: list[str]) -> list[str]:
    return [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--", *cmd]


def run(cmd: list[str], e: dict, dry: bool, timeout: int = 1800) -> tuple[int, str]:
    print("+", " ".join(cmd), flush=True)
    if dry:
        return 0, ""
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def rocm_smi(dry: bool) -> dict:
    if dry:
        return {"dry_run": True}
    out = {}
    for name, flags in {"clocks": ["-c"], "temp": ["-t"], "power": ["-P"]}.items():
        try:
            p = subprocess.run(["rocm-smi", "-d", "0", *flags, "--json"], capture_output=True, text=True, timeout=30)
            out[name] = json.loads(p.stdout) if p.returncode == 0 else {"rc": p.returncode, "err": p.stderr[-400:]}
        except Exception as ex:  # noqa: BLE001
            out[name] = {"error": repr(ex)}
    return out


def correctness(op: str, mfma: int | None, dry: bool) -> dict:
    rc, txt = run(locked([str(TBO), "test", "-b", "ROCm0", "-o", op]), env(mfma), dry)
    m = PASSED_RE.findall(txt)
    passed, total = (int(m[-1][0]), int(m[-1][1])) if m else (None, None)
    fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln][:20]
    ok = dry or (rc == 0 and total is not None and total > 0 and passed == total)
    return {"op": op, "mfma_env": mfma, "rc": rc, "passed": passed, "total": total, "ok": ok,
            "fail_lines": fails, "tail": txt[-1500:]}


def perf(mfma: int, dry: bool) -> tuple[dict, dict]:
    rc, txt = run(locked([str(TBO), "perf", "-b", "ROCm0", "-o", "LIGHTNING_INDEXER"]), env(mfma), dry)
    shapes = {}
    for ln in txt.splitlines():
        m = PERF_RE.match(ln)
        if m:
            shapes[m["shape"]] = {"us": float(m["us"]), "runs": int(m["runs"]),
                                  "rate": float(m["rate"]) if m["rate"] else None, "rate_unit": m["runit"]}
    return shapes, {"rc": rc, "n_shapes": len(shapes), "tail": txt[-800:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=2, help="ABBA repetitions")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    missing = [str(p) for p in (TBO, REGION_LOCK) if not p.exists()]
    if missing and not a.dry_run:
        print("missing:", missing, file=sys.stderr)
        return 2
    sha = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec: dict = {"id": "V12-LI-MFMA-MI210", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": sha,
                 "worktree": str(WT), "binary": str(TBO), "targets": {"li_mfma": "#29050/04db937fe",
                 "pad_reflect_1d": "#32179/724b575d1"}, "dry_run": a.dry_run, "missing": missing,
                 "region_lock": {"slot": SLOT, "pin": True, "gpu_quiet": "exclusive"},
                 "env": {"HIP_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": f"{BIN_DIR}:/opt/rocm/lib"}}
    rec["rocm_smi_pre"] = rocm_smi(a.dry_run)

    corr = {"li_mfma_on": correctness("LIGHTNING_INDEXER", 1, a.dry_run),
            "li_mfma_off": correctness("LIGHTNING_INDEXER", 0, a.dry_run),
            "pad_reflect_1d": correctness("PAD_REFLECT_1D", None, a.dry_run)}
    rec["correctness"] = corr
    corr_ok = all(c["ok"] for c in corr.values())

    runs: list[dict] = []
    samples: dict[str, dict[str, list[float]]] = {}
    if corr_ok:
        for rep in range(a.reps):
            for arm in ("BASE", "MFMA", "MFMA", "BASE"):
                shapes, meta = perf(1 if arm == "MFMA" else 0, a.dry_run)
                runs.append({"rep": rep, "arm": arm, **meta, "shapes": shapes})
                for s, v in shapes.items():
                    samples.setdefault(s, {"BASE": [], "MFMA": []})[arm].append(v["us"])
    rec["perf_runs"] = runs

    per_shape, ratios = {}, []
    for s, d in samples.items():
        if d["BASE"] and d["MFMA"]:
            b, m = statistics.median(d["BASE"]), statistics.median(d["MFMA"])
            x = b / m
            ratios.append(x)
            per_shape[s] = {"base_us_med": b, "mfma_us_med": m, "speedup_x": round(x, 4),
                            "speedup_pct": round((x - 1) * 100, 2), "n_base": len(d["BASE"]), "n_mfma": len(d["MFMA"])}
    geo = math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None
    rec["per_shape"] = per_shape
    rec["geomean_speedup_x"] = round(geo, 4) if geo else None
    rec["geomean_speedup_pct"] = round((geo - 1) * 100, 2) if geo else None
    rec["rocm_smi_post"] = rocm_smi(a.dry_run)

    if not corr_ok:
        verdict = "CORRECTNESS_FAIL"
    elif geo is None:
        verdict = "DRY_RUN" if a.dry_run else "REGRESS"
        rec["note"] = "no perf shapes parsed" if not a.dry_run else "dry run"
    elif (geo - 1) * 100 < REGRESS_PCT:
        verdict = "REGRESS"
    else:
        verdict = "KEEP_V12"
    rec["verdict"] = verdict
    rec["verdict_rule"] = f"CORRECTNESS_FAIL if any test rc!=0 or passed!=total; REGRESS if geomean < {REGRESS_PCT}%"

    if a.dry_run:
        print(json.dumps({k: rec[k] for k in ("commit", "verdict", "missing")}, indent=1))
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"verdict={verdict} geomean={rec['geomean_speedup_pct']}% -> {a.out}")
    return 0 if verdict == "KEEP_V12" else 1


if __name__ == "__main__":
    sys.exit(main())
