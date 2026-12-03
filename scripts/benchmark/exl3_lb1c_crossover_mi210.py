#!/usr/bin/env python3
"""EXL3-LB1c: per-type MMVQ-vs-MMQ crossover sweep on gfx90a (MI210).

Spec: handoffs/active/quantization-and-low-bit.md:108 (EXL3-LB1c).

Kernel forcing
--------------
The stock tree has NO runtime switch that forces MMVQ or MMQ:
GGML_CUDA_FORCE_MMQ is a compile-time define (CMakeLists.txt:139) and does
not override the CDNA2 MMVQ route table in mmvq.cu (ggml_cuda_should_use_mmvq).
Clean forcing needs a build carrying the lb1c_direct.py patch
(scripts/fillers/v11/lb1c_direct.py), which adds GGML_LB1C_PATH=MMVQ|MMQ
and logs "LB1C_DIRECT_V1". Without that marker in libggml-hip.so, forced
arms are refused (recorded, never faked) and only the routed baseline runs.
Direct patch limits: MMVQ widths <= 8, MMQ widths <= 9; wider cells are routed only.

Every launch sets GGML_CUDA_LOG_MMVQ_ROUTE=1 so the kernel actually taken
is proven from the log, not assumed.

Usage:
  exl3_lb1c_crossover_mi210.py --dry-run
  exl3_lb1c_crossover_mi210.py [--build DIR] [--model-27b GGUF --model-g31 GGUF]
The script re-execs itself under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive
unless --no-lock is given.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
DEFAULT_BUILD = Path("/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11")
MMVQ_SRC = Path(
    "/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203/ggml/src/ggml-cuda/mmvq.cu"
)
OUT = REPO / "data/c26-campaign-20261130/EXL3-LB1C-MI210.json"
PIN = ["nice", "-n", "19", "taskset", "-c", "16-23"]

# LB1c spec types + user-requested extras (Q8_0, Q4_0 as reference rows).
QUANTS = ["q4_K", "q6_K", "iq4_xs", "iq4_nl", "iq3_s", "q5_K", "q3_K", "q8_0", "q4_0"]
NE11 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
DIRECT_MAX = {"MMVQ": 8, "MMQ": 9}

# Projection (m=rows out, k=reduction) shapes. Override with --shape name:m:k.
SHAPES = {
    "q38_27b.qkv": (10240, 5120),
    "q38_27b.o": (5120, 6144),
    "q38_27b.ffn_up": (17408, 5120),
    "q38_27b.ffn_down": (5120, 17408),
    "g4_31b.q": (8192, 5376),
    "g4_31b.o": (5376, 8192),
    "g4_31b.ffn_up": (21504, 5376),
    "g4_31b.ffn_down": (5376, 21504),
}

PERF_RE = re.compile(
    r"MUL_MAT\(type_a=(?P<ta>[\w]+),type_b=f32,m=(?P<m>\d+),n=(?P<n>\d+),k=(?P<k>\d+)[^)]*\)"
    r".*?(?P<runs>\d+) runs - +(?P<us>[\d.]+) us/run"
)
ROUTE_RE = re.compile(r"GGML_CUDA_MMVQ_ROUTE_DECISION type=(\w+) cc=\d+ ne11=(\d+) use_mmvq=(\d)")


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sh(cmd: list[str], env: dict | None = None, timeout: int = 1800) -> tuple[int, str]:
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def source_thresholds() -> dict:
    """Parse the CDNA2 branch of ggml_cuda_should_use_mmvq: type -> max MMVQ ne11."""
    out: dict[str, int | str] = {}
    if not MMVQ_SRC.exists():
        return {"error": f"missing {MMVQ_SRC}"}
    txt = MMVQ_SRC.read_text()
    i = txt.find("// tuned for CDNA2")
    if i < 0:
        return {"error": "CDNA2 block not found"}
    block = txt[i : txt.find("return log_decision(ne11 <= MMVQ_MAX_BATCH_SIZE);\n}", i)]
    pending: list[str] = []
    for line in block.splitlines():
        m = re.search(r"case GGML_TYPE_(\w+):", line)
        if m:
            pending.append(m.group(1).lower().replace("_k", "_K"))
            continue
        m = re.search(r"log_decision\(ne11 <= (\w+)\)", line)
        if m:
            v = m.group(1)
            for t in pending or ["default"]:
                out[t] = int(v) if v.isdigit() else v
            pending = []
    return out


def has_direct(build: Path) -> bool:
    lib = build / "bin/libggml-hip.so"
    try:
        return b"LB1C_DIRECT_V1" in lib.read_bytes()
    except OSError:
        return False


def rocm_smi() -> dict:
    rc, out = sh(["rocm-smi", "--showclocks", "--showpower", "--showtemp", "--showuse", "--json"], timeout=60)
    try:
        return {"rc": rc, "data": json.loads(out[out.find("{"):])}
    except ValueError:
        return {"rc": rc, "raw": out[-4000:]}


def perf_cell(build: Path, qt: str, n: int, arm: str, shapes: dict, reps: int) -> dict:
    """One test-backend-ops perf launch for (type, ne11, arm)."""
    env = dict(os.environ, GGML_CUDA_LOG_MMVQ_ROUTE="1", HIP_VISIBLE_DEVICES="0")
    if arm != "ROUTED":
        env["GGML_LB1C_PATH"] = arm
    flt = f"type_a={qt},type_b=f32,m=.*,n={n},"
    cmd = PIN + [str(build / "bin/test-backend-ops"), "perf", "-o", "MUL_MAT", "-b", "ROCm0", "-p", flt]
    rec: dict = {"type": qt, "ne11": n, "arm": arm, "cmd": shlex.join(cmd), "launches": []}
    want = {(m, k) for (m, k) in shapes.values()}
    for r in range(reps):
        rc, out = sh(cmd, env=env)
        rows = [
            {"m": int(x["m"]), "k": int(x["k"]), "us": float(x["us"]), "runs": int(x["runs"])}
            for x in PERF_RE.finditer(out)
            if x["ta"] == qt and int(x["n"]) == n
        ]
        routes = {f"{t}:{e}": int(u) for t, e, u in ROUTE_RE.findall(out)}
        marker = "LB1C_DIRECT_V1" in out
        ok = rc == 0 and rows and (arm == "ROUTED" or marker)
        rec["launches"].append({
            "rep": r, "rc": rc, "valid": bool(ok), "direct_marker": marker,
            "route_log": routes, "rows": rows,
            "matched_shapes": sorted({(x["m"], x["k"]) for x in rows} & want),
            "tail": out[-1500:] if not ok else "",
        })
    good = [ln for ln in rec["launches"] if ln["valid"]]
    if good:
        per: dict[str, list[float]] = {}
        for ln in good:
            for x in ln["rows"]:
                per.setdefault(f'{x["m"]}x{x["k"]}', []).append(x["us"])
        rec["us_median"] = {s: sorted(v)[len(v) // 2] for s, v in per.items()}
    return rec


def crossover(cells: list[dict], qt: str) -> dict:
    """Smallest ne11 at which MMQ beats MMVQ on the sum of common shapes."""
    by = {(c["arm"], c["ne11"]): c.get("us_median") for c in cells if c["type"] == qt}
    detail = []
    for n in NE11:
        a, b = by.get(("MMVQ", n)), by.get(("MMQ", n))
        if not a or not b:
            continue
        common = sorted(set(a) & set(b))
        if not common:
            continue
        ta, tb = sum(a[s] for s in common), sum(b[s] for s in common)
        detail.append({"ne11": n, "mmvq_us": ta, "mmq_us": tb, "mmq_speedup": ta / tb, "shapes": common})
    x = next((d["ne11"] for d in detail if d["mmq_speedup"] > 1.0), None)
    return {"measured_crossover_ne11": x, "detail": detail}


def llama_bench(build: Path, model: Path, reps: int) -> dict:
    pp = ",".join(str(n) for n in NE11)
    cmd = PIN + [str(build / "bin/llama-bench"), "-m", str(model), "-ngl", "99",
                 "-p", pp, "-n", "128", "-r", str(reps), "-o", "json"]
    rc, out = sh(cmd, env=dict(os.environ, HIP_VISIBLE_DEVICES="0"), timeout=3600)
    try:
        data = json.loads(out[out.find("["): out.rfind("]") + 1])
    except ValueError:
        data = None
    return {"model": str(model), "cmd": shlex.join(cmd), "rc": rc, "results": data,
            "tail": out[-1500:] if data is None else ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=DEFAULT_BUILD)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quants", default=",".join(QUANTS))
    ap.add_argument("--shape", action="append", default=[], help="name:m:k (replaces defaults)")
    ap.add_argument("--model-27b", type=Path)
    ap.add_argument("--model-g31", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="skip region-lock re-exec (debug only)")
    a = ap.parse_args()

    quants = a.quants.split(",")
    shapes = SHAPES
    if a.shape:
        shapes = {s.split(":")[0]: (int(s.split(":")[1]), int(s.split(":")[2])) for s in a.shape}
    direct = has_direct(a.build)
    arms = ["ROUTED"] + (["MMVQ", "MMQ"] if direct else [])
    plan = [(q, n, arm) for q in quants for n in NE11 for arm in arms
            if arm == "ROUTED" or n <= DIRECT_MAX[arm]]
    thr = source_thresholds()

    if a.dry_run:
        print(json.dumps({
            "build": str(a.build), "direct_patch_present": direct, "arms": arms,
            "cells": len(plan), "reps": a.reps, "shapes": shapes,
            "source_cdna2_mmvq_max_ne11": thr, "out": str(a.out),
            "lock": f"{REGION_LOCK} run --slot mi210-run --pin --gpu-quiet exclusive",
            "binaries_ok": all((a.build / "bin" / b).exists() for b in ("test-backend-ops", "llama-bench")),
        }, indent=2))
        return 0

    if not a.no_lock and os.environ.get("EXL3_LB1C_LOCKED") != "1":
        cmd = [str(REGION_LOCK), "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive",
               "--tag", "EXL3-LB1C-MI210", "--", sys.executable, *sys.argv]
        os.environ["EXL3_LB1C_LOCKED"] = "1"
        os.execvpe(cmd[0], cmd, os.environ)

    receipt: dict = {
        "id": "EXL3-LB1C-MI210", "spec": "handoffs/active/quantization-and-low-bit.md:108",
        "started_utc": utc(), "build": str(a.build), "gpu": "MI210 gfx90a",
        "direct_patch_present": direct, "arms": arms, "ne11": NE11, "shapes": shapes,
        "source_cdna2_mmvq_max_ne11": thr, "rocm_smi_pre": rocm_smi(), "cells": [],
    }
    if not direct:
        receipt["refusal"] = ("forced MMVQ/MMQ arms refused: build lacks LB1C_DIRECT_V1 "
                              "(GGML_CUDA_FORCE_MMQ is compile-time and does not force the "
                              "CDNA2 MMVQ route); only ROUTED timings recorded, no crossover claimed")
    for q, n, arm in plan:
        receipt["cells"].append(perf_cell(a.build, q, n, arm, shapes, a.reps))
        print(f"[{utc()}] {q} ne11={n} {arm} done", flush=True)
    receipt["rocm_smi_post"] = rocm_smi()

    if direct:
        cmp = {}
        for q in quants:
            x = crossover(receipt["cells"], q)
            cur = thr.get(q, thr.get("default"))
            x["source_mmvq_max_ne11"] = cur
            if isinstance(cur, int) and x["measured_crossover_ne11"] is not None:
                x["source_matches"] = cur + 1 == x["measured_crossover_ne11"]
            cmp[q] = x
        receipt["crossover"] = cmp

    receipt["llama_bench"] = [llama_bench(a.build, m, a.reps) for m in (a.model_27b, a.model_g31) if m]
    receipt["rocm_smi_end"] = rocm_smi()
    receipt["finished_utc"] = utc()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
