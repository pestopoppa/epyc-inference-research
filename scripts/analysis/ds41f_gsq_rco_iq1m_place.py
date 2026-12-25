#!/usr/bin/env python3
"""DS41F-GSQ-RCO-IQ1M-KLD-PLACE-1: 2x MI210 + 48T placement/KLD receipt compiler.

Offline: builds commands as data, parses result JSONs, never launches anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

TASK_ID = "DS41F-GSQ-RCO-IQ1M-KLD-PLACE-1"
THERMAL_STOP_C = 80.0
MAX_THREADS = 48
BIN_DIR = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin"
NATIVE_MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
NATIVE_ENGRAM_SHARD = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00003-of-00010.gguf"
IQ1M_MODEL = "/mnt/raid0/llm/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf"
IQ4NL_ENGRAM_SHARD = "/mnt/raid0/llm/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
IQ1M_SHARDS = tuple(f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-0000{i}-of-00005.gguf" for i in range(1, 6))
SHA_FILES = IQ1M_SHARDS + ("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",)
PREFIX = ["numactl", "--interleave=2,3", "taskset", "-c", "48-95"]

ARMS = {
    "arm1_native": {"model": NATIVE_MODEL, "ple": None,
                        "ot": [r"per_layer_token_embd\.weight=CPU,blk\.([7-9]|[12][0-9]|3[0-2])\.ffn_(gate|up|down)_exps\.weight=CPU"]},
    "arm2_iq1m_q5k_engram": {"model": IQ1M_MODEL, "ple": NATIVE_ENGRAM_SHARD,
                                 "ot": [r"per_layer_token_embd\.weight=CPU,blk\.(25|38|39)\.ffn_(gate|up|down)_exps\.weight=CPU"]},
    "arm3_iq1m_iq4nl_engram": {"model": IQ1M_MODEL, "ple": IQ4NL_ENGRAM_SHARD,
                                   "ot": [r"per_layer_token_embd\.weight=CPU,blk\.(25|38|39)\.ffn_(gate|up|down)_exps\.weight=CPU"]},
}


def build_command(arm: str, threads: int = 48, thermal_c: float | None = None,
                  tool: str = "llama-batched-bench") -> list[str]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if threads > MAX_THREADS:
        raise ValueError(f"threads={threads} > {MAX_THREADS}: 96T violates cooling constraint")
    if thermal_c is not None and thermal_c >= THERMAL_STOP_C:
        raise ValueError(f"thermal {thermal_c} C >= {THERMAL_STOP_C} C: abort")
    a = ARMS[arm]
    cmd = PREFIX + [f"{BIN_DIR}/{tool}", "-m", a["model"]]
    if a["ple"]:
        cmd += ["--ple", a["ple"]]
    cmd += ["-ngl", "99", "-fa", "1", "-t", str(threads), "-tb", str(threads), "-c", "16384"]
    for o in a["ot"]:
        cmd += ["-ot", o]
    return cmd


# ------------------------------------------------------------------ sha256
def parse_sha_manifest(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 2 and len(p[0]) == 64:
            out[Path(p[-1].lstrip("*")).name] = p[0].lower()
    return out


def verify_sha(manifest: dict[str, str], root: str | None = None) -> dict:
    """Manifest must cover all 5 shards + Engram; if root given, hash files on disk."""
    missing = [f for f in SHA_FILES if f not in manifest]
    bad = []
    if root:
        for f in SHA_FILES:
            if f in manifest:
                h = hashlib.sha256()
                p = Path(root) / f
                if not p.is_file():
                    bad.append(f)
                    continue
                with p.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
                if h.hexdigest() != manifest[f]:
                    bad.append(f)
    return {"ok": not missing and not bad, "missing": missing, "mismatch": bad}


# ------------------------------------------------------------------ parsing
def _speeds(block: dict) -> dict:
    """{(pp, pl): (mean speed_pp, mean speed_tg)} across reps."""
    acc: dict = {}
    for run in block.get("runs", []):
        for r in run.get("rows", []):
            acc.setdefault((r["pp"], r["pl"]), []).append((r["speed_pp"], r["speed_tg"]))
    return {k: (sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)) for k, v in acc.items()}


def extract_speeds(arm: dict) -> dict:
    s = _speeds(arm.get("batched_bench_2gpu", {}))
    d = _speeds(arm.get("batched_bench_2gpu_d4k", {}))
    c = _speeds(arm.get("batched_bench_1gpu_c26_ctrl", {}))
    g = lambda m, k, i: m[k][i] if k in m else None
    return {
        "np1_pp512": g(s, (512, 1), 0), "np1_tg128": g(s, (512, 1), 1),
        "np4_pp512": g(s, (512, 4), 0), "np4_tg128": g(s, (512, 4), 1),
        "d4096_pp": g(d, (4096, 1), 0), "d4096_tg": g(d, (4096, 1), 1),
        "c26_1gpu_np1_tg128": g(c, (512, 1), 1), "c26_1gpu_np1_pp512": g(c, (512, 1), 0),
    }


def max_thermal(arm: dict) -> float:
    vals = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("max_temp_c", "gpu_max_temp_c") and isinstance(v, (int, float)):
                    vals.append(float(v))
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(arm)
    return max(vals) if vals else float("nan")


KLD_KEYS = ("ppl_q", "mean_kld", "max_kld", "same_top_p_pct", "ear_full_vocab_pct", "ear_pinsker_floor_pct")


def kld_metrics(arm: dict, which: str) -> dict | None:
    blk = arm.get(which)
    if not blk:
        return None
    m = blk.get("metrics", blk)
    out = {k: m.get(k) for k in KLD_KEYS}
    out["ppl"] = m.get("ppl_q")
    return out


def _ratio(a, b):
    return None if a is None or not b else a / b


def compile_receipt(arm1_json, arm2_json, arm3_json, sha_manifest=None,
                    kld_threshold=0.01, t4_max_drop=1) -> dict:
    sp = {n: extract_speeds(j) for n, j in (("arm1", arm1_json), ("arm2", arm2_json), ("arm3", arm3_json))}
    speedups = {
        "arm2_over_arm1": {k: _ratio(sp["arm2"][k], sp["arm1"][k]) for k in sp["arm1"] if not k.startswith("c26")},
        "arm3_over_arm1": {k: _ratio(sp["arm3"][k], sp["arm1"][k]) for k in sp["arm1"] if not k.startswith("c26")},
        "arm3_over_c26_1gpu": {
            "np1_tg128": _ratio(sp["arm3"]["np1_tg128"], sp["arm1"]["c26_1gpu_np1_tg128"]),
            "np1_pp512": _ratio(sp["arm3"]["np1_pp512"], sp["arm1"]["c26_1gpu_np1_pp512"]),
        },
    }
    aa = kld_metrics(arm1_json, "kld_aa_floor")
    k2 = (kld_metrics(arm2_json, "kld_vs_native") or kld_metrics(arm2_json, "kld_vs_arm1")
          or kld_metrics(arm2_json, "kld_vs_ref"))
    k3 = (kld_metrics(arm3_json, "kld_vs_native") or kld_metrics(arm3_json, "kld_vs_arm1")
          or kld_metrics(arm3_json, "kld_vs_ref"))
    k32 = kld_metrics(arm3_json, "kld_vs_arm2") or kld_metrics(arm3_json, "kld_engram_iq4nl_vs_q5k")
    engram_derived = False
    if k32 is None and k2 and k3 and k2["mean_kld"] is not None and k3["mean_kld"] is not None:
        k32 = {"mean_kld": max(0.0, k3["mean_kld"] - k2["mean_kld"])}
        engram_derived = True
    mk = lambda m: None if m is None else m.get("mean_kld")
    decomposition = {
        "aa_floor": aa, "backbone_delta_arm2_vs_arm1": k2,
        "engram_delta_arm3_vs_arm2": k32, "engram_delta_derived_by_subtraction": engram_derived,
        "end_to_end_arm3_vs_arm1": k3,
    }
    t4 = {}
    for n, j in (("arm1", arm1_json), ("arm2", arm2_json), ("arm3", arm3_json)):
        h = j.get("t4_holdout", {})
        s = h.get("summary", {})
        t4[n] = {"total_pass": s.get("total_passed_int"), "total_items": s.get("total_items"),
                 "by_group": s.get("by_group"), "np4_http_sum_slot_tps": h.get("np4_http", {}).get("sum_slot_tps")}
    drop = None
    if t4["arm1"]["total_pass"] is not None and t4["arm3"]["total_pass"] is not None:
        drop = t4["arm1"]["total_pass"] - t4["arm3"]["total_pass"]
    therm = max(max_thermal(j) for j in (arm1_json, arm2_json, arm3_json))
    sha = verify_sha(sha_manifest) if sha_manifest is not None else None

    failing = []
    e2e = mk(k3)
    if e2e is None or e2e > kld_threshold:
        failing.append(f"end_to_end_kld({e2e}) > {kld_threshold}")
    eng = mk(k32)
    if eng is None or eng > kld_threshold / 2:
        failing.append(f"engram_delta_kld({eng}) > {kld_threshold / 2}")
    if drop is None or drop > t4_max_drop:
        failing.append(f"t4_drop({drop}) > {t4_max_drop}")
    if math.isnan(therm) or therm >= THERMAL_STOP_C:
        failing.append(f"thermal_max({therm}) >= {THERMAL_STOP_C} or missing")
    sg = speedups["arm3_over_c26_1gpu"]["np1_tg128"]
    sg1 = speedups["arm3_over_arm1"]["np1_tg128"]
    if sg is None or sg1 is None or sg < 1.0 or sg1 < 1.0:
        failing.append(f"speed_gate(arm3/c26={sg}, arm3/arm1={sg1}) < 1.0")
    if sha is not None and not sha["ok"]:
        failing.append("sha256_manifest_failed")
    return {
        "task": TASK_ID, "kld_threshold": kld_threshold, "t4_max_drop": t4_max_drop,
        "speeds": sp, "speedups": speedups, "kld_decomposition": decomposition,
        "t4": t4, "t4_drop_arm3_vs_arm1": drop, "thermal_max_c": therm, "sha256": sha,
        "failing_gates": failing, "verdict": "PROMOTE_CANDIDATE" if not failing else "NO_KEEP",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm1", required=True)
    ap.add_argument("--arm2", required=True)
    ap.add_argument("--arm3", required=True)
    ap.add_argument("--sha-manifest")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--kld-threshold", type=float, default=0.01)
    ap.add_argument("--t4-max-drop", type=int, default=1)
    a = ap.parse_args(argv)
    load = lambda p: json.loads(Path(p).read_text())
    man = parse_sha_manifest(Path(a.sha_manifest).read_text()) if a.sha_manifest else None
    r = compile_receipt(load(a.arm1), load(a.arm2), load(a.arm3), man, a.kld_threshold, a.t4_max_drop)
    Path(a.out_json).write_text(json.dumps(r, indent=2))
    print(r["verdict"], r["failing_gates"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
