#!/usr/bin/env python3
"""Astra Audit #4: MI210 D=512 MLA flash_attn_mla_d512_q8 SDWA BYTE_n conversion audit driver.

Stages (python3 run_astra_mla_d512.py <stage>): gen, build, isa, exact, oracle, abba, prof, receipt.
GPU stages run on HIP_VISIBLE_DEVICES=1 pinned to cores 4-7; builds/python on cores 16-21.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V14 = Path("/mnt/raid0/llm/tmp/s1_wt_v14_super")
WT = HERE / "wt_mla"
HDR = "ggml/src/ggml-cuda/fattn-mla-d512.cuh"
V14_LIB = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/libggml-hip.so")
GATE_DIR = Path("/mnt/raid0/llm/tmp/s1_ak_isa_superopt")
OUT = HERE / "out"
GEN = HERE / "gen"
BENCH_SRC = HERE / "bench_mla_d512_sdwa_gfx90a.hip"
BENCH_BIN = HERE / "bench_mla_d512_sdwa_gfx90a"
BENCH_S = HERE / "bench_mla_d512_sdwa_gfx90a-hip-amdgcn-amd-amdhsa-gfx90a.s"
CLANG_DIR = Path("/opt/rocm/llvm/bin")
BUILD_CPUS = "16-21"
GPU_CPUS = "4-7"
GPU_ENV = {**os.environ, "HIP_VISIBLE_DEVICES": "1"}
SMI_DEV = "0"  # rocm-smi -d 0 == HIP:1 on this host
HBM_MAX_C = 62.0
KERNEL = "flash_attn_mla_d512_q8"
NQ = (1, 2, 4)
NKV = (2048, 16384, 65536)
HQ = (16, 32, 64, 128)
NKV_LABEL = {2048: "2K", 16384: "16K", 65536: "64K"}


def sh(cmd: list[str], *, gpu: bool = False, check: bool = True, **kw) -> subprocess.CompletedProcess:
    pin = ["taskset", "-c", GPU_CPUS] if gpu else ["nice", "-n", "19", "taskset", "-c", BUILD_CPUS]
    r = subprocess.run(pin + cmd, env=GPU_ENV if gpu else None, check=False, text=True, capture_output=True, **kw)
    if check and r.returncode:
        raise RuntimeError(f"rc={r.returncode}: {' '.join(cmd)}\n{r.stderr[-3000:]}")
    return r


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- ISA ---------------------------------------------------------------------------------------------------------
def kernel_body(asm: str, needle: str) -> str:
    """Text of the first function whose label line contains needle (objdump or clang .s)."""
    m = re.search(rf"^(?:[0-9a-f]+ <)?(_Z\w*{needle}\w*)>?:[^\n]*$", asm, re.MULTILINE)
    if not m:
        raise ValueError(f"kernel {needle} not found")
    start = m.end()
    end = re.search(r"^(?:[0-9a-f]+ <_Z\w*>:|\s*\.Lfunc_end\d+:)", asm[start:], re.MULTILINE)
    return asm[start:start + end.start()] if end else asm[start:]


def isa_counts(body: str) -> dict:
    ops = re.findall(r"^\s+([sv]_[a-z0-9_]+|global_\w+|ds_\w+|buffer_\w+|scratch_\w+)", body, re.MULTILINE)
    sels = re.findall(r"v_cvt_f32_i32_sdwa[^\n]*src0_sel:(\w+)", body)
    return {
        "insts": len(ops),
        "v_bfe_i32": ops.count("v_bfe_i32"),
        "v_lshrrev_b32": sum(o.startswith("v_lshrrev_b32") for o in ops),
        "v_cvt_f32_i32_sdwa": ops.count("v_cvt_f32_i32_sdwa"),
        "sdwa_src0_sel": {s: sels.count(s) for s in sorted(set(sels))},
        "valu_static": sum(o.startswith("v_") for o in ops),
        "scratch_ops": sum(o.startswith(("scratch_", "buffer_store", "buffer_load")) for o in ops),
        "v_accvgpr": sum(o.startswith("v_accvgpr") for o in ops),
    }


def s_meta(asm: str, sym_needle: str) -> dict:
    """VGPR/AGPR/SGPR/scratch/occupancy from clang .s metadata comments of one kernel."""
    m = re.search(rf"^(_Z\w*{sym_needle}\w*):[^\n]*$", asm, re.MULTILINE)
    sym = m.group(1)
    blk = asm[m.end():]
    nxt = re.search(r"^_Z\w*:", blk, re.MULTILINE)
    blk = blk[:nxt.start()] if nxt else blk

    def num(pat: str) -> int:
        mm = re.search(pat, blk)
        return int(mm.group(1)) if mm else -1
    return {"symbol": sym,
            "vgpr": num(r"; NumVgprs:\s+(\d+)"), "agpr": num(r"; NumAgprs:\s+(\d+)"),
            "total_vgpr": num(r"; TotalNumVgprs:\s+(\d+)"), "sgpr": num(r"; NumSgprs:\s+(\d+)"),
            "scratch_size": num(r"; ScratchSize:\s+(\d+)"), "occupancy": num(r"; Occupancy:\s+(\d+)"),
            "lds": num(r"; LDSByteSize:\s+(\d+)")}


def hazard_audit(asm_text: str) -> dict:
    sys.path.insert(0, str(GATE_DIR))
    import gfx90a_hazard_gate as g
    r = g.audit(asm_text)
    return {"status": r["status"], "findings": len(r["findings"]),
            "mfma_hazards": sum("mfma" in f["rule"].lower() or "mai" in f["rule"].lower() for f in r["findings"]),
            "reasons": r["reasons"], "cfg": r.get("cfg")}


def precise_vmcnt_audit(asm_text: str) -> dict:
    """In-order VMEM model (gfx9: loads/stores retire vmcnt in issue order): s_waitcnt vmcnt(N) leaves the N newest
    ops outstanding. Flags any non-VMEM read/write, or VMEM address/data read, of a register still owed by an
    outstanding load. Reuses the hazard gate's parser/CFG; also sees SDWA sext(vN) operands the gate tokenizer skips."""
    sys.path.insert(0, str(GATE_DIR))
    import gfx90a_hazard_gate as g
    ins = g.parse(asm_text)
    blocks, succ = g.blocks_of(ins)

    def regs(i):
        d, s = g._dests_srcs(i)
        for t in i.get("ops", [])[1:]:
            mm = re.fullmatch(r"(?:sext|neg|abs)\((v\d+)\)", t)
            if mm:
                s.add(mm.group(1))
        return d, s

    def step(q, i, out):
        op = i["op"]
        if op is None or op.startswith("."):
            return q
        if op == "s_waitcnt":
            txt = " ".join(i["ops"])
            mm = re.search(r"vmcnt\((\d+)\)", txt)
            n = int(mm.group(1)) if mm else (0 if txt.strip() in ("0", "0x0") else None)
            return q if n is None else (q[len(q) - n:] if n < len(q) else q)
        d, s = regs(i)
        owed = set().union(*q) if q else set()
        kind = g._kind(op)
        hit = (s & owed) | (d & owed if kind != "vmem" else set())
        if hit and out is not None:
            out.append({"line": i["line"], "op": op, "regs": sorted(hit)})
        if kind == "vmem":
            q = q + (frozenset(d) if "load" in op else frozenset(),)
            q = q[-63:]
        return q

    def join(a, b):
        n = max(len(a), len(b))
        a2 = (frozenset(),) * (n - len(a)) + a
        b2 = (frozenset(),) * (n - len(b)) + b
        return tuple(x | y for x, y in zip(a2, b2))

    state = {b["id"]: None for b in blocks}
    state[0] = ()
    work = [0]
    while work:
        bid = work.pop(0)
        q = state[bid]
        for k in range(blocks[bid]["start"], blocks[bid]["end"]):
            q = step(q, ins[k], None)
        for sc in succ[bid]:
            new = q if state[sc] is None else join(state[sc], q)
            if new != state[sc]:
                state[sc] = new
                work.append(sc)
    found: list[dict] = []
    for b in blocks:
        if state[b["id"]] is None:
            continue
        q = state[b["id"]]
        for k in range(b["start"], b["end"]):
            q = step(q, ins[k], found)
    return {"status": "OK" if not found else "VIOLATIONS", "violations": len(found), "examples": found[:5]}


def kernel_only_s(asm: str, needle: str) -> str:
    """Kernel function text (.s), with directives, for the hazard gate."""
    m = re.search(rf"^(_Z\w*{needle}\w*):[^\n]*$", asm, re.MULTILINE)
    end = asm.index(".Lfunc_end", m.end())
    return asm[m.start():end]


def bundle_gfx90a(lib: Path, needle: bytes, dst: Path) -> Path:
    """Extract the gfx90a code object containing needle from a HIP fat binary (.hip_fatbin section)."""
    import struct
    fat = dst.with_suffix(".fatbin")
    sh([str(CLANG_DIR / "llvm-objcopy"), f"--dump-section=.hip_fatbin={fat}", str(lib), "/dev/null"])
    d = fat.read_bytes()
    fat.unlink()
    for mm in re.finditer(rb"__CLANG_OFFLOAD_BUNDLE__", d):
        s = mm.start()
        n = struct.unpack_from("<Q", d, s + 24)[0]
        p = s + 32
        for _ in range(n):
            off, sz, tl = struct.unpack_from("<QQQ", d, p)
            p += 24
            trip = d[p:p + tl].decode()
            p += tl
            blob = d[s + off:s + off + sz]
            if "gfx90a" in trip and needle in blob:
                dst.write_bytes(blob)
                return dst
    raise ValueError("no gfx90a bundle with kernel")


def objdump_kernel(co: Path) -> tuple[str, dict]:
    dis = sh([str(CLANG_DIR / "llvm-objdump"), "-d", "--mcpu=gfx90a", str(co)]).stdout
    body = kernel_body(dis, KERNEL)
    return body, isa_counts(body)


# ---- stages ------------------------------------------------------------------------------------------------------
def strip_header(src: str) -> str:
    return "\n".join(ln for ln in src.splitlines() if not ln.startswith(("#pragma once", "#include"))) + "\n"


def stage_gen() -> dict:
    GEN.mkdir(exist_ok=True)
    (GEN / "mla_base.inc").write_text(strip_header((V14 / HDR).read_text()))
    (GEN / "mla_sdwa.inc").write_text(strip_header((WT / HDR).read_text()))
    return {"base_header_sha256": sha256(V14 / HDR), "sdwa_header_sha256": sha256(WT / HDR)}


def stage_build() -> dict:
    stage_gen()
    tmp = HERE / "build_bench"
    tmp.mkdir(exist_ok=True)
    cmd = [str(CLANG_DIR / "clang++"), "-x", "hip", "-O3", "-DNDEBUG", "-std=gnu++17", "--offload-arch=gfx90a",
           "-fsigned-char", "-DGGML_USE_HIP", "-D__HIP_PLATFORM_AMD__=1", "-save-temps",
           f"-I{V14}/ggml/src", f"-I{V14}/ggml/include", f"-I{HERE}", str(BENCH_SRC), "-o", str(BENCH_BIN),
           "--rocm-path=/opt/rocm", "-L/opt/rocm/lib", "-lamdhip64"]
    sh(cmd, cwd=tmp)
    s = next(tmp.glob("*hip-amdgcn-amd-amdhsa-gfx90a.s"))
    BENCH_S.write_text(s.read_text())
    return {"cmd": " ".join(cmd), "s": str(BENCH_S)}


def stage_isa() -> dict:
    asm = BENCH_S.read_text()
    res = {}
    for ns in ("base", "sdwa"):
        needle = rf"{len(ns)}{ns}L22{KERNEL}E"
        body = kernel_body(asm, needle)
        res[ns] = {**s_meta(asm, needle), **isa_counts(body), "hazard_gate": hazard_audit(kernel_only_s(asm, needle)),
                   "precise_vmcnt": precise_vmcnt_audit(kernel_only_s(asm, needle))}
    # sealed v14 library (as shipped)
    co = bundle_gfx90a(V14_LIB, KERNEL.encode(), OUT / "v14_fattn_gfx90a.co")
    res["v14_lib"] = {**objdump_kernel(co)[1], "code_object_sha256": sha256(co)}
    lib = HERE / "build_mla/bin/libggml-hip.so"
    if lib.exists():
        co2 = bundle_gfx90a(lib, KERNEL.encode(), OUT / "sdwa_fattn_gfx90a.co")
        res["sdwa_lib"] = {**objdump_kernel(co2)[1], "code_object_sha256": sha256(co2)}
    return res


def stage_exact() -> dict:
    r = sh([str(BENCH_BIN), "bytes"], gpu=True, check=False)
    res = {"exhaustive_u32": json.loads(r.stdout), "rc": r.returncode}
    import numpy as np
    lanes = OUT / "lanes.bin"
    sh([str(BENCH_BIN), "lanes", str(lanes)], gpu=True)
    t = np.fromfile(lanes, dtype=np.float32).reshape(2, 4, 256)
    ref = np.array([float(np.int8(np.uint8(v))) for v in range(256)], dtype=np.float32)
    res["lanes_256x4"] = {
        "values": 256, "lanes": 4,
        "base_vs_ref_mismatch": int((t[0].view(np.uint32) != ref.view(np.uint32)[None]).sum()),
        "sdwa_vs_ref_mismatch": int((t[1].view(np.uint32) != ref.view(np.uint32)[None]).sum()),
        "sdwa_vs_base_mismatch": int((t[1].view(np.uint32) != t[0].view(np.uint32)).sum()),
        "min": float(t[1].min()), "max": float(t[1].max()),
    }
    return res


def fp64_attention(q, k, v, mask, nq, nkv, h, scale=0.0416666679):
    import numpy as np

    def deq(raw):
        b = raw.reshape(nkv, 16, 34)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float64)
        qs = b[:, :, 2:].view(np.int8).astype(np.float64)
        return (qs * d).reshape(nkv, 512)
    kk, vv = deq(k), deq(v)
    qq = q.reshape(nq, h, 512).astype(np.float64)
    m = mask.view(np.float16).reshape(nq, nkv).astype(np.float64)
    s = np.einsum("ihd,kd->ihk", qq, kk) * np.float64(np.float32(scale)) + m[:, None, :]
    s -= s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    return np.einsum("ihk,kd->ihd", p, vv).reshape(-1)


def stage_oracle(heads=(16,)) -> dict:
    import numpy as np
    sys.path.insert(0, str(GATE_DIR))
    import ak_nocompiler_cert_fp64_oracle as orc
    res = []
    tmp = OUT / "attn"
    tmp.mkdir(parents=True, exist_ok=True)
    for h in heads:
        for nkv in NKV:
            for nq in NQ:
                pre = tmp / f"h{h}_kv{nkv}_nq{nq}"
                r = sh([str(BENCH_BIN), "attn", str(nq), str(nkv), str(h), "7", str(pre)], gpu=True, check=False)
                row = {"H": h, "n_kv": nkv, "nq": nq, **json.loads(r.stdout)}
                q = np.fromfile(f"{pre}_q.bin", np.float32)
                k = np.fromfile(f"{pre}_k.bin", np.uint8)
                v = np.fromfile(f"{pre}_v.bin", np.uint8)
                m = np.fromfile(f"{pre}_mask.bin", np.uint16)
                ob = np.fromfile(f"{pre}_out_base.bin", np.float32).astype(np.float64)
                oc = np.fromfile(f"{pre}_out_sdwa.bin", np.float32).astype(np.float64)
                o = orc.evaluate_fp64_oracle_ceiling(
                    lambda q_, k_, v_, m_, nq=nq, nkv=nkv, h=h: fp64_attention(
                        q_.astype(np.float32), k_.astype(np.uint8), v_.astype(np.uint8),
                        m_.astype(np.uint16), nq, nkv, h),
                    (q, k, v, m), ob, oc, tol=0.0)
                row["fp64_oracle"] = {"verdict": o["verdict"], "base_max_abs": o.get("eager_baseline_errors", {}).get("max_abs"),
                                      "sdwa_max_abs": o.get("candidate_errors", {}).get("max_abs"),
                                      "max_ulp_fp64_vs_oracle": o.get("candidate_errors", {}).get("max_ulp"),
                                      "reason": o.get("reason")}
                row["ulp_vs_base"] = int(np.abs(ob.astype(np.float32).view(np.int32).astype(np.int64)
                                                - oc.astype(np.float32).view(np.int32).astype(np.int64)).max())
                res.append(row)
                for f in tmp.glob(f"{pre.name}_*.bin"):
                    f.unlink()
    return {"cases": res, "all_bit_exact": all(r["bit_mismatches"] == 0 and r["ulp_vs_base"] == 0 for r in res),
            "all_oracle_pass": all(r["fp64_oracle"]["verdict"] == "PASS" for r in res)}


def smi() -> dict:
    out = subprocess.run(["rocm-smi", "-d", SMI_DEV, "--showtemp", "--showclocks", "--showpower"],
                         text=True, capture_output=True, check=False).stdout
    hbm = [float(x) for x in re.findall(r"HBM \d\) \(C\): ([\d.]+)", out)]
    sclk = re.search(r"sclk clock level: \d+: \((\d+)Mhz\)", out)
    pw = re.search(r"Power \(W\): ([\d.]+)", out)
    return {"hbm_max_c": max(hbm) if hbm else None, "sclk_mhz": int(sclk.group(1)) if sclk else None,
            "power_w": float(pw.group(1)) if pw else None, "t": time.time()}


def wait_cool(limit: float = HBM_MAX_C, timeout: float = 600) -> dict:
    t0 = time.time()
    while True:
        s = smi()
        if s["hbm_max_c"] is not None and s["hbm_max_c"] <= limit:
            return {**s, "waited_s": round(time.time() - t0, 1)}
        if time.time() - t0 > timeout:
            raise RuntimeError(f"HBM did not cool below {limit}C: {s}")
        time.sleep(5)


def verdict(gain_pct: float, bit_exact: bool, spills: int) -> str:
    if not bit_exact or spills:
        return "NO_KEEP"
    if gain_pct >= 3.0:
        return "GO_POST_V14"
    if gain_pct >= 1.0:
        return "MARGINAL"
    return "NO_KEEP"


def abba_cell(segs: list[dict]) -> dict:
    """segs: ABBA medians in order; speedup = base/sdwa - 1 from the paired means."""
    a = [s["median_us"] for s in segs if s["seg"] == "A"]
    b = [s["median_us"] for s in segs if s["seg"] == "B"]
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    return {"base_us": round(ma, 3), "sdwa_us": round(mb, 3), "gain_pct": round(100.0 * (ma / mb - 1.0), 3)}


def stage_abba(epochs: int = 3, reps: int = 200) -> dict:
    cells = []
    for h in HQ:
        for nkv in NKV:
            for nq in NQ:
                ep = []
                for e in range(epochs):
                    pre = wait_cool()
                    r = sh([str(BENCH_BIN), "time", str(nq), str(nkv), str(h), "ABBA", str(reps)], gpu=True)
                    post = smi()
                    segs = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
                    ep.append({"epoch": e, "pre": pre, "post": post, "segs": segs, **abba_cell(segs)})
                gains = [x["gain_pct"] for x in ep]
                cells.append({"H": h, "n_kv": nkv, "kv": NKV_LABEL[nkv], "nq": nq, "epochs": ep,
                              "gain_pct_mean": round(statistics.fmean(gains), 3),
                              "gain_pct_min": min(gains), "gain_pct_max": max(gains)})
                print(json.dumps({k: cells[-1][k] for k in ("H", "kv", "nq", "gain_pct_mean", "gain_pct_min")}),
                      flush=True)
    return {"epochs": epochs, "reps_per_segment": reps, "cells": cells}


def stage_prof() -> dict:
    pmc = OUT / "pmc.txt"
    pmc.write_text("pmc: SQ_INSTS_VALU SQ_INSTS_SALU FETCH_SIZE\n")
    res = {}
    for var in ("base", "sdwa"):
        d = OUT / f"prof_{var}"
        sh(["rm", "-rf", str(d)])
        sh(["/opt/rocm/bin/rocprofv3", "-i", str(pmc), "-d", str(d), "-o", "run", "--output-format", "csv", "--",
            str(BENCH_BIN), "prof", var, "1", "16384", "64", "5"], gpu=True)
        csvs = list(d.rglob("*counter_collection.csv"))
        import csv
        rows = [r for c in csvs for r in csv.DictReader(c.open())]
        agg: dict[str, list[float]] = {}
        for r in rows:
            if KERNEL in r["Kernel_Name"]:
                agg.setdefault(r["Counter_Name"], []).append(float(r["Counter_Value"]))
        res[var] = {"csv_rows": len(rows), "csvs": [str(c) for c in csvs],
                    **{k: statistics.median(v) for k, v in agg.items()}}
    for k in ("SQ_INSTS_VALU", "SQ_INSTS_SALU", "FETCH_SIZE"):
        if k in res["base"] and k in res["sdwa"] and res["base"][k]:
            res[f"{k}_delta_pct"] = round(100.0 * (res["sdwa"][k] / res["base"][k] - 1.0), 3)
    res["shape"] = {"nq": 1, "n_kv": 16384, "H": 64, "launches": 5}
    return res


def stage_receipt() -> dict:
    j = {k: json.loads((OUT / f"{k}.json").read_text()) for k in ("isa", "build", "exact", "oracle", "abba", "prof")}
    isa, ex, orc, ab = j["isa"], j["exact"], j["oracle"], j["abba"]
    spills = isa["sdwa"]["scratch_size"] + isa["sdwa"]["scratch_ops"]
    bit_exact = (ex["exhaustive_u32"]["mismatches"] == 0 and ex["lanes_256x4"]["sdwa_vs_ref_mismatch"] == 0
                 and orc["all_bit_exact"] and orc["all_oracle_pass"])
    gains = [c["gain_pct_mean"] for c in ab["cells"]]
    hot = max(max(e["pre"]["hbm_max_c"], e["post"]["hbm_max_c"]) for c in ab["cells"] for e in c["epochs"])
    geo = 100.0 * (statistics.geometric_mean([1 + g / 100 for g in gains]) - 1)
    rec = {
        "audit": "ASTRA-AUDIT-4", "track": "H", "device": "MI210 gfx90a (HIP_VISIBLE_DEVICES=1, rocm-smi -d 0)",
        "kernel": KERNEL, "file": HDR, "patch": "mla_d512_sdwa_byte_cvt.patch",
        "patch_sha256": sha256(HERE / "mla_d512_sdwa_byte_cvt.patch"),
        "isa": {v: {k: isa[v][k] for k in ("vgpr", "sgpr", "occupancy", "scratch_size", "scratch_ops", "insts",
                                            "valu_static", "v_bfe_i32", "v_lshrrev_b32", "v_cvt_f32_i32_sdwa",
                                            "sdwa_src0_sel")}
                for v in ("base", "sdwa")},
        "spills": spills,
        "hazards": {v: {"mfma_hazards": isa[v]["hazard_gate"]["mfma_hazards"],
                        "coarse_vmem_dest_outstanding": isa[v]["hazard_gate"]["findings"],
                        "precise_vmcnt_violations": isa[v]["precise_vmcnt"]["violations"]} for v in ("base", "sdwa")},
        "exact": {"exhaustive_u32_mismatches": ex["exhaustive_u32"]["mismatches"], **ex["lanes_256x4"]},
        "oracle": {"cases": len(orc["cases"]), "all_bit_exact": orc["all_bit_exact"],
                   "all_oracle_pass": orc["all_oracle_pass"]},
        "abba": {"epochs": ab["epochs"], "cells": len(ab["cells"]), "hbm_max_c_seen": hot,
                 "hbm_limit_c": HBM_MAX_C, "gain_pct_geomean": round(geo, 3), "gain_pct_min": min(gains),
                 "gain_pct_max": max(gains),
                 "table": [{k: c[k] for k in ("H", "kv", "nq", "gain_pct_mean", "gain_pct_min", "gain_pct_max")}
                           for c in ab["cells"]]},
        "prof": j["prof"],
        "test_backend_ops": "NOT_RUN: full ggml-hip (CK FMHA + FA instances) build far exceeds ~3 min on 6 cores",
    }
    rec["verdict"] = verdict(geo, bit_exact, spills)
    (HERE / "ASTRA-AUDIT-4-MLA-D512-SDWA-MI210.json").write_text(json.dumps(rec, indent=1))
    return rec


STAGES = {"gen": stage_gen, "build": stage_build, "isa": stage_isa, "exact": stage_exact,
          "oracle": stage_oracle, "abba": stage_abba, "prof": stage_prof, "receipt": stage_receipt}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    stage = sys.argv[1]
    res = STAGES[stage]()
    (OUT / f"{stage}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
