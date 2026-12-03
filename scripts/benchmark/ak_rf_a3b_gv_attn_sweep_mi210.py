#!/usr/bin/env python3
"""AK-RF-A3B-GV-ATTN step 1 (+ AK-RF-A3B-Q8_1-FOLD step-1 share check) on the MI210.

autokernel-loop.md:420 (GV-ATTN) / :406 (Q8_1-FOLD). Model Qwen3.6-35B-A3B-MTP-Q8_0
(GGUF: qwen35moe, head_dim 256 K/V, 16 Q / 2 KV heads -> GQA 8, block_count 41 incl. 1 nextn,
full_attention_interval 4 -> 10 full-attention layers). head_dim 256 == GV_D, so
fattn-gqa-verify.cu admits it for f16/f16 and q8_0/q8_0 KV at n_q in [MIN_NQ,16]
(decode n_q=1 and verify-shaped -p 2..16); -p 512 prefill is rejected by design (n_q > 16).

Sweep: GGML_CUDA_FA_GQA_VERIFY_SPLITS {0,1,2,4,8} x GGML_HIP_GV_LDS_ALIAS {0,1}
  x KV {f16, q8_0} x depth {4096, 16384}; tests -n 64 -p 0, verify -p 2,4,8,16, prefill -p 512;
  -fa 1 -ngl 99 -r 3. Optional --rocprof: rocprofv3 kernel-trace snapshot (C21-default arm,
  f16 KV, d=8192, -p 4 verify) -> gv_fattn us/call + quantize_q8_1 share
  (Q8_1-FOLD stop-on-futility if share < 3 %; GV-ATTN futility if gv share < 2 %).

Outer process re-execs itself under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive --
      taskset -c 0-15 nice -n 19 python3 <this> --inner
with HIP_VISIBLE_DEVICES=0 (Node 0 cores 0-15).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD = Path("/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11")
BENCH = BUILD / "bin" / "llama-bench"
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
OUT = REPO / "data" / "c26-campaign-20261130" / "AK-RF-A3B-GV-ATTN-SWEEP-MI210.json"
SLOT = "mi210-run"
HOST_CPUS = "0-15"
SPLITS = (0, 1, 2, 4, 8)
LDS_ALIAS = (0, 1)
KV_TYPES = ("f16", "q8_0")
DEPTHS = (4096, 16384)
VERIFY_P = "2,4,8,16"
REPS = 3
Q8_1_FUTILITY_SHARE = 0.03
GV_FUTILITY_SHARE = 0.02
GV_D = 256


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- GGUF header (read-only, no numpy)
def gguf_meta(path: Path) -> dict:
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    out: dict = {}
    with path.open("rb") as f:
        def rd(fmt: str):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def val(t: int):
            if t == 8:
                return f.read(rd("Q")).decode("utf-8", "replace")
            if t == 9:
                et, n = rd("I"), rd("Q")
                return [val(et) for _ in range(n)]
            return rd(scal[t])

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd("I")
        rd("Q")
        for _ in range(rd("Q")):
            k = f.read(rd("Q")).decode()
            v = val(rd("I"))
            if not k.startswith("tokenizer."):
                out[k] = v
    return out


def geometry(meta: dict) -> dict:
    a = meta["general.architecture"]
    g = lambda k, d=None: meta.get(f"{a}.{k}", d)  # noqa: E731
    blocks, nextn = g("block_count"), g("nextn_predict_layers", 0)
    interval = g("full_attention_interval", 1)
    main = blocks - nextn
    n_attn = sum(1 for i in range(main) if (i + 1) % interval == 0)
    hq, hkv = g("attention.head_count"), g("attention.head_count_kv")
    dk, dv = g("attention.key_length"), g("attention.value_length")
    return {"arch": a, "block_count": blocks, "nextn_layers": nextn, "full_attention_interval": interval,
            "full_attention_layers_main": n_attn, "head_count": hq, "head_count_kv": hkv,
            "gqa_ratio": hq // hkv, "head_dim_k": dk, "head_dim_v": dv,
            "gv_head_dim_ok": dk == GV_D and dv == GV_D,
            "gv_fires_expected": {"decode_n_q_1": dk == GV_D, "verify_n_q_2_16": dk == GV_D and (hq // hkv) * 16 <= 192,
                                  "prefill_p512": False, "kv_types_admitted": ["f16/f16", "q8_0/q8_0"]}}


# ---------------------------------------------------------------- sweep
def arms() -> list[dict]:
    return [{"splits": s, "lds_alias": a, "kv": kv}
            for s, a, kv in itertools.product(SPLITS, LDS_ALIAS, KV_TYPES)]


def arm_env(arm: dict) -> dict:
    return {"GGML_CUDA_FA_GQA_VERIFY_SPLITS": str(arm["splits"]), "GGML_HIP_GV_LDS_ALIAS": str(arm["lds_alias"])}


def bench_argv(arm: dict) -> list[str]:
    d = ",".join(map(str, DEPTHS))
    return [str(BENCH), "-m", str(MODEL), "-fa", "1", "-ngl", "99", "-r", str(REPS), "-t", "16",
            "-ctk", arm["kv"], "-ctv", arm["kv"], "-d", d, "-o", "json"]


def tests() -> list[tuple[str, list[str]]]:
    return [("decode", ["-n", "64", "-p", "0"]),
            ("verify", ["-n", "0", "-p", VERIFY_P]),
            ("prefill", ["-n", "0", "-p", "512"])]


def run_json(argv: list[str], env: dict) -> tuple[list, str]:
    p = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    try:
        rows = json.loads(p.stdout) if p.stdout.strip() else []
    except json.JSONDecodeError:
        rows = []
    return rows, (p.stderr[-4000:] if p.returncode else "")


def slim(row: dict) -> dict:
    keep = ("n_prompt", "n_gen", "n_depth", "type_k", "type_v", "avg_ts", "stddev_ts", "samples_ts", "avg_ns")
    return {k: row.get(k) for k in keep}


# ---------------------------------------------------------------- rocprofv3 snapshot
def rocprof_snapshot() -> dict:
    exe = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    if not Path(exe).exists():
        return {"status": "skipped", "reason": "rocprofv3 not found"}
    with tempfile.TemporaryDirectory(prefix="akrf_a3b_") as td:
        argv = [exe, "--kernel-trace", "--output-format", "csv", "-d", td, "-o", "trace", "--",
                str(BENCH), "-m", str(MODEL), "-fa", "1", "-ngl", "99", "-r", "1", "-t", "16",
                "-ctk", "f16", "-ctv", "f16", "-d", "8192", "-p", "4", "-n", "0"]
        env = dict(os.environ, GGML_HIP_GV_DEBUG="1")
        p = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
        files = list(Path(td).rglob("*kernel_trace.csv"))
        if not files:
            return {"status": "failed", "rc": p.returncode, "stderr_tail": p.stderr[-2000:]}
        per: dict[str, list[float]] = {}
        for fp in files:
            with fp.open() as fh:
                for r in csv.DictReader(fh):
                    ns = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
                    per.setdefault(r["Kernel_Name"], []).append(ns)
    total = sum(sum(v) for v in per.values()) or 1

    def agg(pred) -> dict:
        ks = {k: v for k, v in per.items() if pred(k)}
        ns = sum(sum(v) for v in ks.values())
        calls = sum(len(v) for v in ks.values())
        return {"kernels": sorted(ks)[:8], "calls": calls, "total_us": ns / 1e3,
                "us_per_call": (ns / 1e3 / calls) if calls else None, "share": ns / total}

    gv = agg(lambda k: "gqa_verify" in k or "gv_" in k)
    q81 = agg(lambda k: "quantize_q8_1" in k)
    top = sorted(((k, sum(v)) for k, v in per.items()), key=lambda x: -x[1])[:15]
    return {"status": "ok", "shape": "f16 KV, d=8192, -p 4 (verify n_q=4), C21-default env",
            "total_kernel_us": total / 1e3, "gv_fattn": gv, "quantize_q8_1": q81,
            "top15": [{"kernel": k[:160], "share": ns / total} for k, ns in top],
            "q8_1_fold_step1_verdict": "STOP (futility: share < 3 %)" if q81["share"] < Q8_1_FUTILITY_SHARE
            else "CONTINUE (share >= 3 %)",
            "gv_attn_share_verdict": "STOP (futility: gv share < 2 %)" if gv["share"] < GV_FUTILITY_SHARE
            else "CONTINUE (gv share >= 2 %)"}


# ---------------------------------------------------------------- driver
def inner(args) -> None:
    if os.environ.get("HIP_VISIBLE_DEVICES") != "0":
        sys.exit("refusing: HIP_VISIBLE_DEVICES must be 0")
    geo = geometry(gguf_meta(MODEL))
    receipt = {"id": "AK-RF-A3B-GV-ATTN-SWEEP-MI210", "started": now(), "build": str(BUILD),
               "model": str(MODEL), "geometry": geo, "region_lock": {"slot": SLOT, "pin": True, "gpu_quiet": "exclusive"},
               "host_cpus": HOST_CPUS, "hip_visible_devices": "0", "reps": REPS, "results": []}
    for arm in arms():
        env = dict(os.environ, **arm_env(arm))
        for name, extra in tests():
            argv = bench_argv(arm) + extra
            rows, err = run_json(argv, env)
            receipt["results"].append({"arm": arm, "test": name, "rows": [slim(r) for r in rows],
                                       **({"error": err} if err else {})})
            print(f"[{now()}] {arm} {name}: {len(rows)} rows", flush=True)
            OUT.write_text(json.dumps(receipt, indent=1))
    if args.rocprof:
        receipt["rocprof"] = rocprof_snapshot()
    receipt["finished"] = now()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, indent=1))
    print(f"wrote {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rocprof", action="store_true", help="add rocprofv3 gv / quantize_q8_1 share snapshot")
    args = ap.parse_args()
    if args.inner:
        inner(args)
        return
    me = [sys.executable, str(Path(__file__).resolve()), "--inner"] + (["--rocprof"] if args.rocprof else [])
    wrapped = [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--",
               "taskset", "-c", HOST_CPUS, "nice", "-n", "19", *me]
    if args.dry_run:
        missing = [str(p) for p in (BENCH, REGION_LOCK, MODEL) if not p.exists()]
        geo = geometry(gguf_meta(MODEL)) if MODEL.exists() else None
        a = arms()
        print(json.dumps({"wrapped": wrapped, "env": {"HIP_VISIBLE_DEVICES": "0"}, "geometry": geo,
                          "n_arms": len(a), "n_bench_invocations": len(a) * len(tests()),
                          "example_argv": bench_argv(a[0]) + tests()[1][1], "example_env": arm_env(a[0]),
                          "out": str(OUT), "missing": missing}, indent=1))
        return
    os.execvpe(wrapped[0], wrapped, dict(os.environ, HIP_VISIBLE_DEVICES="0"))


if __name__ == "__main__":
    main()
