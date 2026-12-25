#!/usr/bin/env python3
"""AMD upstream / MI210 claim-ledger live re-measurement campaign (2026-12-25).

Phases (each resumable, raw data appended to raw/*.jsonl):
  inventory  hardware / privilege / toolchain inventory          -> raw/inventory.json
  part1      v14 llama-bench C-2 (hm=0/1 x d32k/64k/128k) + C-6    -> raw/part1_bench.jsonl
  c4         v14 test-backend-ops FLASH_ATTN_EXT perf (C-4)        -> raw/c4_fattn.jsonl
  tcell      SET_ROWS single-process cell wall time (T_cell)       -> raw/tcell.jsonl
  g1abba     G1 baseline-vs-patched ABBA x4 crossover + sha256     -> raw/g1_abba.jsonl
  g0         upstream test-backend-ops -o SET_ROWS, base + G1      -> raw/g0_tests.json
  assemble   master receipt + figures + PINS.json + raw/upstream.json

GPU work: HIP_VISIBLE_DEVICES=1 (== rocm-smi -d 0, PCI 0000:23:00.0), taskset -c 4-7.
Every GPU process is preceded by a thermal gate (max HBM temp <= 62.0 C on rocm-smi -d 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
V14_BIN = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin")
V14_SHA = "3be46ad2aeaff3f2907535607935b1ed50b7249c"
MODEL_27B = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
HIP_DEV = "1"
SMI_DEV = "0"
GPU_CORES = "4-7"
HBM_GATE_C = 62.0
DEPTHS = (32768, 65536, 131072)
ABBA10 = "ABBAABBAAB"  # 5 A + 5 B per depth, balanced positions
DATASHEET_GBPS = 1638.0
ACHIEVABLE_GBPS = 1433.34
RECEIPT_NAME = "AMD-UPSTREAM-MI210-CAMPAIGN-20261225.json"

# t-distribution two-sided 97.5% quantiles for small df
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 19: 2.093, 29: 2.045}


# --------------------------------------------------------------------------- stats
def t975(df: int) -> float:
    if df in T975:
        return T975[df]
    keys = sorted(T975)
    for k in keys:
        if k >= df:
            return T975[k]
    return 1.96


def summarize(xs: list[float]) -> dict:
    n = len(xs)
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    half = t975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    srt = sorted(xs)
    p95 = srt[min(n - 1, math.ceil(0.95 * n) - 1)]
    return {"n": n, "mean": mean, "sd": sd, "ci95_half": half,
            "ci95": [mean - half, mean + half], "median": statistics.median(xs),
            "min": srt[0], "max": srt[-1], "p95": p95}


# ----------------------------------------------------------------------- telemetry
def _num(s: str) -> float:
    return float(str(s).strip("()").replace("Mhz", "").replace("MHz", ""))


def telemetry() -> dict:
    out = subprocess.run(
        ["rocm-smi", "-d", SMI_DEV, "--showtemp", "--showmeminfo", "vram",
         "--showpower", "--showclocks", "--json"],
        check=False, capture_output=True, text=True, timeout=30).stdout
    card = next(iter(json.loads(out).values()))
    hbm = [float(v) for k, v in card.items() if "Sensor HBM" in k]
    power = next((float(v) for k, v in card.items() if "Power" in k), float("nan"))
    return {
        "t": time.time(),
        "hbm_c": hbm,
        "hbm_max_c": max(hbm),
        "edge_c": float(card.get("Temperature (Sensor edge) (C)", "nan")),
        "junction_c": float(card.get("Temperature (Sensor junction) (C)", "nan")),
        "sclk_mhz": _num(card["sclk clock speed:"]),
        "mclk_mhz": _num(card["mclk clock speed:"]),
        "power_w": power,
        "vram_used_mib": int(card["VRAM Total Used Memory (B)"]) / 2**20,
        "vram_total_mib": int(card["VRAM Total Memory (B)"]) / 2**20,
    }


def thermal_gate(limit: float = HBM_GATE_C, max_wait_s: float = 1800) -> dict:
    t0 = time.time()
    while True:
        tel = telemetry()
        if tel["hbm_max_c"] <= limit:
            tel["gate_wait_s"] = time.time() - t0
            tel["gate_limit_c"] = limit
            return tel
        if time.time() - t0 > max_wait_s:
            raise RuntimeError(f"thermal gate timeout: HBM {tel['hbm_max_c']} C")
        time.sleep(5)


class Sampler(threading.Thread):
    """Polls rocm-smi during a run: peak VRAM, sclk/power samples."""

    def __init__(self, period: float = 2.0):
        super().__init__(daemon=True)
        self.period, self.samples, self._stop_ev = period, [], threading.Event()
        self.errors: list[str] = []

    def run(self):
        while not self._stop_ev.is_set():
            try:
                self.samples.append(telemetry())
            except Exception as e:  # noqa: BLE001 - telemetry is best effort mid-run
                self.errors.append(repr(e)[:200])
            self._stop_ev.wait(self.period)

    def stop(self) -> dict:
        self._stop_ev.set()
        self.join(timeout=30)
        s = self.samples
        if not s:
            return {"n_samples": 0}
        return {
            "n_samples": len(s),
            "vram_peak_mib": max(x["vram_used_mib"] for x in s),
            "power_peak_w": max(x["power_w"] for x in s),
            "power_median_w": statistics.median(x["power_w"] for x in s),
            "sclk_median_mhz": statistics.median(x["sclk_mhz"] for x in s),
            "sclk_min_mhz": min(x["sclk_mhz"] for x in s),
            "mclk_median_mhz": statistics.median(x["mclk_mhz"] for x in s),
            "hbm_peak_c": max(x["hbm_max_c"] for x in s),
        }


def gpu_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = HIP_DEV
    env.update(extra or {})
    return env


def run_gated(cmd: list[str], env_extra: dict, sample: bool = True, timeout: float = 3600) -> dict:
    pre = thermal_gate()
    smp = Sampler() if sample else None
    if smp:
        smp.start()
    t0 = time.perf_counter()
    p = subprocess.run(["taskset", "-c", GPU_CORES, *cmd], env=gpu_env(env_extra),
                       check=False, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    during = smp.stop() if smp else {}
    post = telemetry()
    return {"rc": p.returncode, "wall_s": wall, "stdout": p.stdout, "stderr_tail": p.stderr[-2000:],
            "pre": pre, "post": post, "during": during, "env": env_extra}


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# --------------------------------------------------------------------------- part 1
def part1_plan() -> list[dict]:
    plan = []
    for d in DEPTHS:
        for pos, arm in enumerate(ABBA10):
            plan.append({"series": "C2", "depth": d, "pos": pos, "arm": arm,
                         "hm": 0 if arm == "A" else 1, "ctk": "q8_0", "ctv": "q8_0"})
    for pos, arm in enumerate(ABBA10):  # C-6: A = q8/q8, B = q8/q4, hm=1, d=128k
        plan.append({"series": "C6", "depth": 131072, "pos": pos, "arm": arm, "hm": 1,
                     "ctk": "q8_0", "ctv": "q8_0" if arm == "A" else "q4_0"})
    return plan


def cmd_part1(_a) -> None:
    out = RAW / "part1_bench.jsonl"
    done = {(r["cell"]["series"], r["cell"]["depth"], r["cell"]["pos"]) for r in load(out) if r["rc"] == 0}
    for cell in part1_plan():
        key = (cell["series"], cell["depth"], cell["pos"])
        if key in done:
            continue
        cmd = [str(V14_BIN / "llama-bench"), "-m", str(MODEL_27B), "-fa", "1",
               "-ctk", cell["ctk"], "-ctv", cell["ctv"], "-ngl", "99", "-p", "512", "-n", "32",
               "-r", "1", "-d", str(cell["depth"]), "-o", "json"]
        r = run_gated(cmd, {"LLAMA_KV_HEAD_MAJOR": str(cell["hm"])})
        rows = json.loads(r.pop("stdout")) if r["rc"] == 0 else []
        r["cell"] = cell
        r["tg32_ts"] = next((x["avg_ts"] for x in rows if x["n_gen"] == 32), None)
        r["pp512_ts"] = next((x["avg_ts"] for x in rows if x["n_prompt"] == 512), None)
        r["build_commit"] = rows[0].get("build_commit") if rows else None
        r["gpu_info"] = rows[0].get("gpu_info") if rows else None
        append(out, r)
        print(f"[part1] {key} {cell['arm']} tg32={r['tg32_ts']} wall={r['wall_s']:.1f}s "
              f"preHBM={r['pre']['hbm_max_c']} vram={r['during'].get('vram_peak_mib')}", flush=True)


# ------------------------------------------------------------------------------ C-4
# v14 perf corpus only registers long-context FA shapes via the cpu_fa_longctx_v1 selector:
# D=256, 2 KV heads x GQA 12, F16 K/V, nb (= n_q) in 1..5 -> nq=8 is not available; nq=5 is the max.
C4_CASES = [(d, nq) for d in (65536, 131072) for nq in (1, 4, 5)]
C4_ENV = {"AUTOKERNEL_CORRECTNESS_CASE_SET": "cpu_fa_longctx_v1"}


def cmd_c4(a) -> None:
    out = RAW / "c4_fattn.jsonl"
    done = {(r["kv"], r["nq"], r["rep"]) for r in load(out) if r["rc"] == 0}
    tbo = str(V14_BIN / "test-backend-ops")
    for rep in range(5):
        for kv, nq in C4_CASES:
            if (kv, nq, rep) in done:
                continue
            pat = f"^hsk=256,hsv=256,nh=2,nr23=\\[12,1\\],kv={kv},nb={nq},"
            cmd = [tbo, "perf", "-o", "FLASH_ATTN_EXT", "-b", "ROCm0", "-p", pat]
            r = run_gated(cmd, C4_ENV, sample=False)
            r.update({"kv": kv, "nq": nq, "rep": rep, "pattern": pat})
            r["perf_lines"] = [ln for ln in r.pop("stdout").splitlines() if "FLASH_ATTN_EXT" in ln]
            append(out, r)
            print(f"[c4] kv={kv} nq={nq} rep={rep} lines={len(r['perf_lines'])}", flush=True)


# --------------------------------------------------------------------- SET_ROWS ABBA
# (d_head, n_kv_head, n_rows): blocks = d_head*n_kv_head*n_rows/32
TCELL_SHAPES = [(128, 8, 1), (128, 8, 64), (128, 4, 384), (128, 4, 512), (128, 8, 512)]
G1_SHAPES = [(128, 2, 1), (128, 8, 1), (128, 8, 8), (128, 4, 64), (128, 8, 64), (128, 4, 384),
             (128, 4, 512), (128, 8, 256), (128, 8, 512), (256, 4, 512)]


def blocks(shape) -> int:
    dh, nh, nr = shape
    return dh * nh * nr // 32


def setrows_cell(binary: Path, shape, tag: str, dump_dir: Path) -> dict:
    dh, nh, nr = shape
    dump_dir.mkdir(parents=True, exist_ok=True)
    dump = dump_dir / f"{tag}_{dh}x{nh}x{nr}.bin"
    cmd = [str(binary), str(dh), str(nh), str(nr), "200", str(dump)]
    r = run_gated(cmd, {}, sample=False, timeout=600)
    try:
        r["result"] = json.loads(r.pop("stdout").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        r["result"] = None
    r["dst_sha256"] = hashlib.sha256(dump.read_bytes()).hexdigest() if dump.exists() else None
    if dump.exists():
        dump.unlink()
    r.update({"shape": list(shape), "blocks": blocks(shape)})
    return r


def cmd_tcell(a) -> None:
    out = RAW / "tcell.jsonl"
    done = {(tuple(r["shape"]), r["pos"]) for r in load(out) if r["rc"] == 0}
    bins = {"A": Path(a.bin_a), "B": Path(a.bin_b)}
    for shape in TCELL_SHAPES:
        for pos, arm in enumerate("ABBA"):
            if (tuple(shape), pos) in done:
                continue
            r = setrows_cell(bins[arm], shape, f"tcell_{arm}{pos}", RAW / "dumps")
            r.update({"pos": pos, "arm": arm})
            append(out, r)
            print(f"[tcell] {shape} {arm}{pos} wall={r['wall_s']:.3f}s", flush=True)


def cmd_g1abba(a) -> None:
    out = RAW / "g1_abba.jsonl"
    done = {(tuple(r["shape"]), r["seq"], r["pos"]) for r in load(out) if r["rc"] == 0}
    bins = {"A": Path(a.bin_a), "B": Path(a.bin_b)}
    for seq in range(4):
        for shape in G1_SHAPES:
            for pos, arm in enumerate("ABBA"):
                if (tuple(shape), seq, pos) in done:
                    continue
                r = setrows_cell(bins[arm], shape, f"g1_{arm}{seq}{pos}", RAW / "dumps")
                r.update({"seq": seq, "pos": pos, "arm": arm})
                append(out, r)
                med = (r["result"] or {}).get("median_us")
                print(f"[g1] seq{seq} {shape} {arm}{pos} med_us={med} sha={str(r['dst_sha256'])[:12]}",
                      flush=True)


# ------------------------------------------------------------------------------- G0
def parse_tbo(text: str) -> dict:
    import re
    m = re.search(r"(\d+)/(\d+) tests passed", text)
    passed, total = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    return {"passed": passed, "total": total,
            "n_ok_lines": len(re.findall(r"\bOK\b", text)),
            "n_fail_lines": len(re.findall(r"\bFAIL\b", text)),
            "all_pass": passed is not None and passed == total and total > 0
                        and not re.search(r"\bFAIL\b", text)}


def cmd_g0(a) -> None:
    res = {}
    for name, binary in (("base", a.tbo_base), ("g1", a.tbo_g1)):
        r = run_gated([binary, "test", "-o", "SET_ROWS", "-b", "ROCm0"], {}, sample=False, timeout=1800)
        txt = r.pop("stdout") + r["stderr_tail"]
        (RAW / f"g0_{name}.log").write_text(txt)
        res[name] = {"binary": Path(binary).parent.parent.name + "/bin/" + Path(binary).name,
                     "rc": r["rc"], "wall_s": r["wall_s"], **parse_tbo(txt),
                     "pre_hbm_max_c": r["pre"]["hbm_max_c"], "cmd": "test-backend-ops test -o SET_ROWS -b ROCm0"}
        print(f"[g0] {name}: rc={r['rc']} {res[name]['passed']}/{res[name]['total']}", flush=True)
    (RAW / "g0_tests.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------ inventory
def sh(cmd: str) -> dict:
    p = subprocess.run(cmd, shell=True, check=False, capture_output=True, text=True, timeout=120)
    return {"cmd": cmd, "rc": p.returncode, "out": (p.stdout + p.stderr).strip()[-4000:]}


def cmd_inventory(_a) -> None:
    inv = {
        "rocm_smi": sh("rocm-smi --showproductname --showbus"),
        "rocm_smi_concise": sh("rocm-smi"),
        "gcn_arch": sh("rocminfo | grep -E '^\\s+Name:\\s+gfx' | sed 's/ *$//' | sort | uniq -c"),
        "rocminfo_gpu_agents": sh("rocminfo | sed 's/ *$//' | grep -cE '^\\s+Name:\\s+gfx90a$'"),
        "hipcc_version": sh("hipcc --version"),
        "rocm_version": sh("cat /opt/rocm/.info/version"),
        "hip_visible_1_devmap": sh(f"HIP_VISIBLE_DEVICES=1 {ROOT}/tools/devmap"),
        "hip_all_devmap": sh(f"{ROOT}/tools/devmap"),
        "perf_event_paranoid": sh("cat /proc/sys/kernel/perf_event_paranoid"),
        "rocprofv3_version": sh("rocprofv3 --version 2>&1 | head -5"),
        "rocprofv3_counters": sh(
            "HIP_VISIBLE_DEVICES=1 taskset -c 4-7 rocprofv3 -L 2>&1 | grep -oE "
            "'\\b(SQ_INSTS_VALU|FETCH_SIZE|WRITE_SIZE|SQ_WAVES|GRBM_GUI_ACTIVE)\\b' | sort | uniq -c"),
        "rocprofv3_pmc_probe": sh(
            "mkdir -p /tmp/s1_rocprof_probe && echo 'pmc: SQ_INSTS_VALU FETCH_SIZE' > /tmp/s1_rocprof_probe/in.txt && "
            f"cd /tmp && HIP_VISIBLE_DEVICES=1 taskset -c 4-7 rocprofv3 -i /tmp/s1_rocprof_probe/in.txt "
            f"-d /tmp/s1_rocprof_probe -o probe --output-format csv -- {ROOT}/tools/devmap 2>&1 | tail -5; "
            "ls -R /tmp/s1_rocprof_probe 2>/dev/null | head; rm -rf /tmp/s1_rocprof_probe"),
        "taskset_self": sh("taskset -pc $$"),
        "cpu_model": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|NUMA node0'"),
        "groups": sh("id -Gn"),
        "render_access": sh("ls -l /dev/kfd /dev/dri/renderD* 2>&1 | head"),
        "kernel": sh("uname -r"),
        "python": sys.version.split()[0],
        "telemetry_now": telemetry(),
    }
    RAW.mkdir(exist_ok=True)
    (RAW / "inventory.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: (v["out"][:200] if isinstance(v, dict) and "out" in v else v)
                      for k, v in inv.items()}, indent=1))


# ------------------------------------------------------------------------- assemble
def part1_summary() -> dict:
    recs = [r for r in load(RAW / "part1_bench.jsonl") if r["rc"] == 0 and r["tg32_ts"]]
    out = {"C2": {}, "C6": {}}
    for series, depths in (("C2", DEPTHS), ("C6", (131072,))):
        for d in depths:
            arms = {}
            for arm in "AB":
                rs = [r for r in recs if r["cell"]["series"] == series and r["cell"]["depth"] == d
                      and r["cell"]["arm"] == arm]
                if not rs:
                    continue
                arms[arm] = {
                    "env_or_cfg": ({"LLAMA_KV_HEAD_MAJOR": rs[0]["cell"]["hm"]} if series == "C2"
                                   else {"ctk": rs[0]["cell"]["ctk"], "ctv": rs[0]["cell"]["ctv"],
                                         "LLAMA_KV_HEAD_MAJOR": 1}),
                    "tg32_ts": [r["tg32_ts"] for r in rs],
                    "pp512_ts": [r["pp512_ts"] for r in rs],
                    "tg32": summarize([r["tg32_ts"] for r in rs]),
                    "pp512": summarize([r["pp512_ts"] for r in rs]),
                    "vram_peak_mib": [r["during"].get("vram_peak_mib") for r in rs],
                    "pre_hbm_max_c": [r["pre"]["hbm_max_c"] for r in rs],
                    "post_hbm_max_c": [r["post"]["hbm_max_c"] for r in rs],
                    "pre_sclk_mhz": [r["pre"]["sclk_mhz"] for r in rs],
                    "pre_mclk_mhz": [r["pre"]["mclk_mhz"] for r in rs],
                    "pre_power_w": [r["pre"]["power_w"] for r in rs],
                    "post_power_w": [r["post"]["power_w"] for r in rs],
                    "run_sclk_median_mhz": [r["during"].get("sclk_median_mhz") for r in rs],
                    "run_power_peak_w": [r["during"].get("power_peak_w") for r in rs],
                    "wall_s": [r["wall_s"] for r in rs],
                    "positions": [r["cell"]["pos"] for r in rs],
                }
            if "A" in arms and "B" in arms:
                ma, mb = arms["A"]["tg32"]["mean"], arms["B"]["tg32"]["mean"]
                xa, xb = arms["A"]["tg32_ts"], arms["B"]["tg32_ts"]
                se = math.sqrt(statistics.variance(xa) / len(xa) + statistics.variance(xb) / len(xb))
                dfw = len(xa) + len(xb) - 2
                arms["delta_B_vs_A_pct"] = 100 * (mb - ma) / ma
                arms["welch_diff_ts"] = mb - ma
                arms["welch_diff_ci95"] = [mb - ma - t975(dfw) * se, mb - ma + t975(dfw) * se]
                arms["ci_excludes_zero"] = not (arms["welch_diff_ci95"][0] <= 0 <= arms["welch_diff_ci95"][1])
            out[series][str(d)] = arms
    out["n_records"] = len(recs)
    out["build_commits"] = sorted({r["build_commit"] for r in recs if r["build_commit"]})
    out["gpu_info"] = sorted({r["gpu_info"] for r in recs if r["gpu_info"]})
    return out


def tcell_summary(h_build_s: float | None) -> dict:
    recs = [r for r in load(RAW / "tcell.jsonl") if r["rc"] == 0]
    walls = [r["wall_s"] for r in recs]
    if not walls:
        return {}
    s = summarize(walls)
    out = {
        "cells": [{k: r[k] for k in ("shape", "blocks", "arm", "pos", "wall_s", "dst_sha256")}
                  | {"pre_hbm_max_c": r["pre"]["hbm_max_c"], "post_hbm_max_c": r["post"]["hbm_max_c"],
                     "pre_sclk_mhz": r["pre"]["sclk_mhz"], "pre_mclk_mhz": r["pre"]["mclk_mhz"],
                     "pre_power_w": r["pre"]["power_w"], "post_power_w": r["post"]["power_w"],
                     "gate_wait_s": r["pre"]["gate_wait_s"],
                     "median_us": (r["result"] or {}).get("median_us")} for r in recs],
        "T_cell_s": s,
        "T_cell_mean_s": s["mean"],
        "T_cell_p95_s": s["p95"],
        "gate_wait_s_mean": statistics.fmean(r["pre"]["gate_wait_s"] for r in recs),
    }
    if h_build_s is not None:
        h_build_h = h_build_s / 3600
        t = s["mean"]
        out["H_build_h"] = h_build_h
        out["H_pilot_formula"] = "H_pilot = (78 * 16 * T_cell) / 3600 + H_build"
        out["H_pilot_h"] = (78 * 16 * t) / 3600 + h_build_h
        out["H_pilot_p95_h"] = (78 * 16 * s["p95"]) / 3600 + h_build_h
        out["H_expanded_formula"] = "H_expanded = (3 * 78 * 16 * T_cell) / 3600 + H_build  (C=3: G1+G2+G3, same S,R)"
        out["H_expanded_h"] = (3 * 78 * 16 * t) / 3600 + h_build_h
        out["note"] = ("T_cell excludes the thermal-gate wait (reported separately as gate_wait_s_mean); "
                       "H_profile/H_retest are operator-chosen fractions and not included; no pricing.")
    return out


def g1_summary() -> dict:
    recs = [r for r in load(RAW / "g1_abba.jsonl") if r["rc"] == 0 and r["result"]]
    if not recs:
        return {}
    shapes = []
    for shp in G1_SHAPES:
        rs = [r for r in recs if tuple(r["shape"]) == shp]
        if not rs:
            continue
        a = [r["result"]["median_us"] for r in rs if r["arm"] == "A"]
        b = [r["result"]["median_us"] for r in rs if r["arm"] == "B"]
        shas = {r["dst_sha256"] for r in rs}
        sa, sb = summarize(a), summarize(b)
        shapes.append({
            "shape": {"d_head": shp[0], "n_kv_head": shp[1], "n_rows": shp[2]}, "blocks": blocks(shp),
            "gate_on": blocks(shp) <= 6144, "W64_us": sa, "G1_us": sb,
            "delta_pct": 100 * (sb["mean"] - sa["mean"]) / sa["mean"],
            "n_per_arm": len(a), "bit_exact": len(shas) == 1, "dst_sha256": sorted(shas),
            "pre_hbm_max_c_max": max(r["pre"]["hbm_max_c"] for r in rs),
            "pre_sclk_mhz": sorted({r["pre"]["sclk_mhz"] for r in rs}),
            "pre_power_w_range": [min(r["pre"]["power_w"] for r in rs), max(r["pre"]["power_w"] for r in rs)],
        })
    return {"shapes": shapes, "all_bit_exact": all(s["bit_exact"] for s in shapes),
            "n_records": len(recs)}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=False, capture_output=True, text=True).stdout.strip()


def write_upstream_and_pins() -> dict:
    up = ROOT / "upstream_llama"
    head = _git("-C", str(up), "rev-parse", "HEAD")
    up_rec = {
        "repo": "https://github.com/ggml-org/llama.cpp",
        "head_sha": head, "head_commit_date": _git("-C", str(up), "log", "-1", "--format=%cI", head),
        "compat_sha": _git("-C", str(ROOT / "wt_compat"), "rev-parse", "HEAD"),
        "compat_commit_date": _git("-C", str(up), "log", "-1", "--format=%cI", "dd099a6bf"),
        "rocm_floor_commit": "278a89cb (CUDA/HIP: Refactor the use of _sync warp primitives, #31617)",
        "head_status_rocm_6_2": {
            "configure": "FAIL: ggml/src/ggml-hip/CMakeLists.txt:55 'At least ROCM/HIP V6.3 is required'",
            "probe_with_floor_bypassed": "FAIL compiling set-rows.cu (and every TU including common.cuh): "
                                        "vendors/hip.h:257 unknown type name '__hip_fp8_e4m3'",
            "compiler": "AMD clang 18.0.0git roc-6.2.0 24292, HIP 6.2.41133-dd7f95766",
            "patch_applies_to_head": True,
            "built_on_this_host": False,
        },
        "head_patch": "g1_set_rows_upstream_head.diff",
        "compat_patch": "g1_set_rows_compat_dd099a6bf.diff",
        "rocm_ge_6_3_status": "not built or tested here (no ROCm >= 6.3 install on this host)",
    }
    (RAW / "upstream.json").write_text(json.dumps(up_rec, indent=1))
    hip = subprocess.run(["hipcc", "--version"], check=False, capture_output=True, text=True).stdout
    pins = {
        "rocm": (Path("/opt/rocm/.info/version").read_text().strip()
                 if Path("/opt/rocm/.info/version").exists() else "unknown"),
        "hip": next((ln.split(": ", 1)[1] for ln in hip.splitlines() if ln.startswith("HIP version: ")), "unknown"),
        "hip_clang": "AMD clang 18.0.0git roc-6.2.0 24292",
        "arch": "gfx90a",
        "llama_cpp_commit": up_rec["compat_sha"],
        "llama_cpp_head_at_campaign": head,
        "patch_compat": "g1_set_rows_compat_dd099a6bf.diff",
        "patch_compat_sha256": hashlib.sha256((ROOT / "g1_set_rows_compat_dd099a6bf.diff").read_bytes()).hexdigest(),
        "patch_head": "g1_set_rows_upstream_head.diff",
        "patch_head_sha256": hashlib.sha256((ROOT / "g1_set_rows_upstream_head.diff").read_bytes()).hexdigest(),
        "harness": "tools/set_rows_cell.cpp",
        "harness_sha256": hashlib.sha256((ROOT / "tools/set_rows_cell.cpp").read_bytes()).hexdigest(),
        "cmake_flags": "-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx90a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF",
        "hbm_gate_c": HBM_GATE_C,
        "abba": "ABBA x4 per shape, 200 timed iters/process, 20 warmup",
        "g1_gate_max_blocks": 6144,
    }
    (ROOT / "PINS.json").write_text(json.dumps(pins, indent=1) + "\n")
    return pins


def cmd_assemble(a) -> None:
    pins = write_upstream_and_pins()
    build = json.loads((RAW / "build.json").read_text()) if (RAW / "build.json").exists() else {}
    g0 = json.loads((RAW / "g0_tests.json").read_text()) if (RAW / "g0_tests.json").exists() else {}
    c4 = load(RAW / "c4_fattn.jsonl")
    inv = json.loads((RAW / "inventory.json").read_text()) if (RAW / "inventory.json").exists() else {}
    h_build = build.get("H_build_wall_s")
    receipt = {
        "id": "AMD-UPSTREAM-MI210-CAMPAIGN-20261225",
        "date": "2026-12-25",
        "scope": "MI210 (gfx90a), ROCm 6.2.0-66, single device HIP_VISIBLE_DEVICES=1 (rocm-smi -d 0)",
        "open_boxes": ["amd-upstream-contribution.md:L248", "L251", "L290", "L302"],
        "protocol": {
            "thermal_gate_hbm_max_c": HBM_GATE_C, "gpu_cpu_affinity": GPU_CORES,
            "build_cpu_affinity": "16-21", "independent_process_per_rep": True,
        },
        "inventory": inv,
        "part1_R1": {
            "binary": "v14_super_hip/bin/llama-bench (sealed, read-only)",
            "commit": V14_SHA, "model": MODEL_27B.name,
            "recipe": "-fa 1 -ctk q8_0 -ctv {q8_0|q4_0} -ngl 99 -p 512 -n 32 -r 1 -d {32768,65536,131072}",
            "design": f"per depth interleaved {ABBA10} (5 A / 5 B), one process per rep",
            "summary": part1_summary(),
            "C4_fattn": summarize_c4(c4),
        },
        "part2_bundle": {"tcell": tcell_summary(h_build), "build": build},
        "part3_G1": {"build": build, "g0": g0, "abba": g1_summary(),
                     "upstream": json.loads((RAW / "upstream.json").read_text())
                     if (RAW / "upstream.json").exists() else {}},
        "pins": pins,
        "bandwidth_ceilings_gbps": {"datasheet": DATASHEET_GBPS, "sustained_copy_best": ACHIEVABLE_GBPS,
                                    "source": "BWPROBE 2026-08-03 (not re-measured here)"},
    }
    (ROOT / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1))
    make_figures(receipt)
    print("wrote", RECEIPT_NAME)


def summarize_c4(recs: list[dict]) -> dict:
    import re
    out = {}
    for kv, nq in C4_CASES:
        us, gbs, tfl = [], [], []
        kv_bytes = 2 * kv * 256 * 2 * 2  # K+V, hs=256, 2 KV heads, F16
        for r in recs:
            if r["kv"] != kv or r["nq"] != nq or r["rc"] != 0:
                continue
            for ln in r["perf_lines"]:
                ln = re.sub(r"\x1b\[[0-9;]*m", "", ln)
                m = re.search(r"([\d.]+) us/run", ln)
                if m:
                    us.append(float(m.group(1)))
                    gbs.append(kv_bytes / (float(m.group(1)) * 1e-6) / 1e9)
                    mt = re.search(r"([\d.]+) TFLOPS", ln)
                    if mt:
                        tfl.append(float(mt.group(1)))
                    break
        if us:
            out[f"kv{kv}_nq{nq}"] = {"us_per_run": summarize(us), "GBps": summarize(gbs),
                                     "TFLOPS": summarize(tfl) if tfl else None,
                                     "pre_hbm_max_c": [r["pre"]["hbm_max_c"] for r in recs
                                                       if r["kv"] == kv and r["nq"] == nq and r["rc"] == 0],
                                     "pct_of_datasheet": 100 * statistics.fmean(gbs) / DATASHEET_GBPS,
                                     "pct_of_sustained": 100 * statistics.fmean(gbs) / ACHIEVABLE_GBPS}
    if recs:
        out["pattern_example"] = recs[0]["pattern"]
        out["geometry"] = ("hsk=hsv=256, nh(kv)=2, GQA 12, F16 K/V, mask on; nq in {1,4,5} "
                           "(nq=8 not registered in the sealed v14 perf corpus; nq=5 is its max)")
        out["note"] = ("GBps = K+V F16 bytes (2*kv*256*2*2) / us_per_run (byte model, "
                       "not a hardware counter; mode=perf, reps = independent processes")
    return out


# -------------------------------------------------------------------------- figures
def make_figures(rc: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = rc["part1_R1"]["summary"]
    c_a, c_b = "#4C78A8", "#E45756"
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    xs = list(range(len(DEPTHS)))
    w = 0.36
    for off, arm, col, lab in ((-w / 2, "A", c_a, "LLAMA_KV_HEAD_MAJOR=0 (default)"),
                               (w / 2, "B", c_b, "LLAMA_KV_HEAD_MAJOR=1 (per-head KV)")):
        means = [s["C2"][str(d)][arm]["tg32"]["mean"] for d in DEPTHS]
        errs = [s["C2"][str(d)][arm]["tg32"]["ci95_half"] for d in DEPTHS]
        ax.bar([x + off for x in xs], means, w, yerr=errs, capsize=4, color=col, label=lab, alpha=0.9)
        for i, d in enumerate(DEPTHS):
            pts = s["C2"][str(d)][arm]["tg32_ts"]
            ax.scatter([xs[i] + off] * len(pts), pts, s=9, color="black", zorder=3)
            ax.text(xs[i] + off, means[i] + errs[i] + 0.4, f"{means[i]:.2f}", ha="center", fontsize=8)
    for i, d in enumerate(DEPTHS):
        dl = s["C2"][str(d)]["delta_B_vs_A_pct"]
        ax.text(xs[i], 1.0, f"{dl:+.1f}%", ha="center", fontsize=9, fontweight="bold", color="white")
    ax.set_xticks(xs, [f"d={d // 1024}K" for d in DEPTHS])
    ax.set_ylabel("tg32 decode throughput (tokens/s)")
    ax.set_title("Qwen3.8-27B Q8_0, MI210 (gfx90a) ROCm 6.2.0\n"
                 f"v14@{V14_SHA[:9]}  -fa 1 -ctk/-ctv q8_0  n=5/arm, mean ± 95% CI (t), dots = reps",
                 fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_mi210_kv_head_major_v14_n5.png")
    plt.close(fig)

    c6 = s["C6"]["131072"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), dpi=150)
    labs = ["K q8_0 / V q8_0", "K q8_0 / V q4_0"]
    for ax, key, ylab in ((axs[0], "tg32", "tg32 (tokens/s)"), (axs[1], "vram", "peak VRAM used (GiB)")):
        vals, errs, pts = [], [], []
        for arm in "AB":
            if key == "tg32":
                vals.append(c6[arm]["tg32"]["mean"])
                errs.append(c6[arm]["tg32"]["ci95_half"])
                pts.append(c6[arm]["tg32_ts"])
            else:
                v = [x / 1024 for x in c6[arm]["vram_peak_mib"] if x]
                sm = summarize(v)
                vals.append(sm["mean"])
                errs.append(sm["ci95_half"])
                pts.append(v)
        ax.bar([0, 1], vals, 0.6, yerr=errs, capsize=4, color=[c_a, "#54A24B"])
        for i in range(2):
            ax.scatter([i] * len(pts[i]), pts[i], s=9, color="black", zorder=3)
            ax.text(i, vals[i] * 1.01 + errs[i], f"{vals[i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks([0, 1], labs, fontsize=8)
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_title(f"d=128K, hm=1: {c6['delta_B_vs_A_pct']:+.1f}% tg32", fontsize=9)
    va = statistics.fmean(x for x in c6["A"]["vram_peak_mib"] if x)
    vb = statistics.fmean(x for x in c6["B"]["vram_peak_mib"] if x)
    axs[1].set_title(f"device VRAM peak (rocm-smi): {100 * (vb - va) / va:+.1f}%", fontsize=9)
    ax = axs[2]
    ax.barh([1, 0], [DATASHEET_GBPS, ACHIEVABLE_GBPS], color=["#BAB0AC", "#4C78A8"], height=0.55)
    ax.set_yticks([1, 0], ["datasheet\nroofline", "sustained copy\n(BWPROBE)"], fontsize=8)
    for y, v in ((1, DATASHEET_GBPS), (0, ACHIEVABLE_GBPS)):
        ax.text(v - 20, y, f"{v:.1f} GB/s", va="center", ha="right", color="white", fontsize=9)
    ax.set_xlabel("HBM2e bandwidth (GB/s)")
    ax.set_title(f"achievable = {100 * ACHIEVABLE_GBPS / DATASHEET_GBPS:.1f}% of datasheet", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"MI210 Qwen3.8-27B Q8_0 @ d=131072: V-cache q8_0 vs q4_0 (v14@{V14_SHA[:9]}, ROCm 6.2.0, "
                 "n=5/arm, mean ± 95% CI) and bandwidth ceilings", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_mi210_q8q8_vs_q8q4_and_bw_ceiling.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "part1", "c4", "assemble"):
        sub.add_parser(name)
    p = sub.add_parser("g0")
    p.add_argument("--tbo-base", required=True, help="baseline test-backend-ops")
    p.add_argument("--tbo-g1", required=True, help="G1 test-backend-ops")
    for name in ("tcell", "g1abba"):
        p = sub.add_parser(name)
        p.add_argument("--bin-a", required=True, help="baseline (W64) set_rows bench binary")
        p.add_argument("--bin-b", required=True, help="G1 (gated W32) set_rows bench binary")
    a = ap.parse_args()
    {"inventory": cmd_inventory, "part1": cmd_part1, "c4": cmd_c4, "tcell": cmd_tcell,
     "g1abba": cmd_g1abba, "g0": cmd_g0, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
