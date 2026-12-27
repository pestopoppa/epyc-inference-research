#!/usr/bin/env python3
"""Cool-48T live KLD screen for V141-KVQ-SEALKV-FOLD: F16 KV ref vs -ctk q4_1 vs q4_0 vs q4_0+LLAMA_KV_SEALKV_BMS=1.
All arms -fa off (BMS live scoring path is non-FA CPU only). Rotation is auto-on for quantized K; *_norot arms set LLAMA_ATTN_ROT_K=0."""
from __future__ import annotations
import json, os, re, subprocess, time
from pathlib import Path

BIN = Path("/mnt/raid0/llm/tmp/build-v141-kvq-sealkv/bin/llama-perplexity")
MODEL = Path("/mnt/raid0/llm/models/gemma-3-1b-it-Q8_0.gguf")
WIKI = Path("/mnt/raid0/llm/data/wiki.test.raw")
WORK = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/kvq_sealkv_work")
OUT = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-KVQ-SEALKV-FOLD-48T-RECEIPT.json")
HELD_OUT_OFFSET, HELD_OUT_BYTES = 32 * 1024, 64 * 1024  # same split as run_v141_q4k_hessian_48t.py


def run(args, extra_env=None):
    env = os.environ.copy(); env["HIP_VISIBLE_DEVICES"] = "-1"; env.update(extra_env or {})
    cmd = ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95", str(BIN), *args]
    t = time.time(); r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + "\n" + r.stderr, time.time() - t


def parse(text):
    g = lambda p: (m := re.search(p, text)) and float(m.group(1))
    return {"mean_kld": g(r"Mean\s+KLD:\s*([0-9.eE+-]+)"), "ppl": g(r"Mean\s+PPL\(Q\)\s*:\s*([0-9.]+)") or g(r"Final estimate: PPL\s*=\s*([0-9.]+)"),
            "same_top_p_pct": g(r"Same top p:\s*([0-9.]+)"), "bms_active": "SealKV BMS ACTIVE" in text}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    val = WORK / "heldout.txt"
    val.write_bytes(WIKI.read_bytes()[HELD_OUT_OFFSET:HELD_OUT_OFFSET + HELD_OUT_BYTES])
    common = ["-m", str(MODEL), "-f", str(val), "-t", "48", "-c", "512", "-b", "512", "-ub", "512", "--chunks", "16", "-fa", "off"]
    base = WORK / "ref_f16kv.kld"
    rc, out, dt = run(common + ["--kl-divergence-base", str(base)])
    arms = {"f16_ref": {"rc": rc, "sec": round(dt, 1), **parse(out)}}
    spec = {
        "q4_1": (["-ctk", "q4_1"], {}),
        "q4_0_plain": (["-ctk", "q4_0"], {}),
        "q4_0_bms32": (["-ctk", "q4_0"], {"LLAMA_KV_SEALKV_BMS": "1", "LLAMA_KV_SEALKV_BLOCK": "32"}),
        "q4_1_norot": (["-ctk", "q4_1"], {"LLAMA_ATTN_ROT_K": "0"}),
        "q4_0_bms32_norot": (["-ctk", "q4_0"], {"LLAMA_KV_SEALKV_BMS": "1", "LLAMA_KV_SEALKV_BLOCK": "32", "LLAMA_ATTN_ROT_K": "0"}),
    }
    for name, (flags, env) in spec.items():
        rc, out, dt = run(common + flags + ["--kl-divergence", "--kl-divergence-base", str(base)], env)
        arms[name] = {"rc": rc, "sec": round(dt, 1), "env": env, **parse(out)}
    res = {"lever": "V141-KVQ-SEALKV-FOLD", "model": MODEL.name, "corpus": str(WIKI), "heldout": [HELD_OUT_OFFSET, HELD_OUT_BYTES],
           "pin": "numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48 HIP_VISIBLE_DEVICES=-1", "arms": arms,
           "notes": "BMS arms: sealed blocks scored from fp16 mu + q4_0 residual (in-ubatch reconstruction), unsealed tail raw F32; non-FA only; KV bytes/row 160 vs q4_1 160 for d=256 is analytic"}
    OUT.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
