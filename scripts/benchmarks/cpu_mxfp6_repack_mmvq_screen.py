#!/usr/bin/env python3
"""CPU-MXFP6-REPACK-AND-MMVQ-SCREEN-1: offline MXFP6_E2M3 oracle, MI210 MMVQ screen, Cool-48T ladder.

Pure stdlib. No GPU imports. Nothing here executes benchmarks; it only emits plans.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

BLOCK_ELEMS = 32
BLOCK_BYTES = 25
NAN_SCALE = 0xFF
E2M3_MAX = 7.5

# Magnitudes for codes 0..31 (exp bits + mantissa bits), bias=1.
E2M3_MAG = [
    (m / 8.0) if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 1)
    for e in range(4)
    for m in range(8)
]
# Exact integer table (value * 8) for int8 dot products.
E2M3_X8 = [int(v * 8) for v in E2M3_MAG]


def e8m0_to_float(e: int) -> float:
    if e == NAN_SCALE:
        return math.nan
    return math.ldexp(1.0, e - 127)


def _round_code(a: float) -> int:
    """Nearest E2M3 magnitude code for a>=0, ties-to-even (on code index), clamped."""
    if a >= E2M3_MAG[31]:
        return 31
    best = 0
    for c in range(32):
        if E2M3_MAG[c] <= a:
            best = c
        else:
            break
    lo, hi = best, best + 1
    dl, dh = a - E2M3_MAG[lo], E2M3_MAG[hi] - a
    if dl < dh:
        return lo
    if dh < dl:
        return hi
    return lo if lo % 2 == 0 else hi


def _pack_codes(codes: list[int]) -> bytes:
    acc = 0
    for i, c in enumerate(codes):
        acc |= (c & 0x3F) << (6 * i)
    return acc.to_bytes(24, "little")


def _unpack_codes(payload: bytes) -> list[int]:
    acc = int.from_bytes(payload, "little")
    return [(acc >> (6 * i)) & 0x3F for i in range(BLOCK_ELEMS)]


def quantize_mxfp6_e2m3_block(values: list[float]) -> bytes:
    if len(values) != BLOCK_ELEMS:
        raise ValueError("block needs 32 values")
    if any(math.isnan(v) or math.isinf(v) for v in values):
        return bytes([NAN_SCALE]) + bytes(24)
    max_abs = max(abs(v) for v in values)
    if max_abs == 0.0:
        e = 127
    else:
        e = math.ceil(math.log2(max_abs / E2M3_MAX)) + 127
        e = max(0, min(254, e))
        # guard against log2 rounding
        while e < 254 and max_abs / math.ldexp(1.0, e - 127) > E2M3_MAX:
            e += 1
        while e > 0 and max_abs / math.ldexp(1.0, e - 1 - 127) <= E2M3_MAX:
            e -= 1
    codes = []
    for v in values:
        mag = _round_code(math.ldexp(abs(v), 127 - e))
        sign = 1 if (v < 0 and mag != 0) else 0  # +0 for anything rounding to zero
        codes.append((sign << 5) | mag)
    return bytes([e]) + _pack_codes(codes)


def dequantize_mxfp6_e2m3_block(block: bytes) -> list[float]:
    if len(block) != BLOCK_BYTES:
        raise ValueError("block must be 25 bytes")
    e = block[0]
    if e == NAN_SCALE:
        return [math.nan] * BLOCK_ELEMS
    s = e8m0_to_float(e)
    return [(-1.0 if c & 32 else 1.0) * E2M3_MAG[c & 31] * s for c in _unpack_codes(block[1:])]


def repack_mxfp6_two_plane_8x8(blocks: list[bytes]) -> bytes:
    """Layout: scales[n] | nibble plane[16n] | sign+exp(2-bit) plane[8n]. Same size as input."""
    scales, nib, hi = bytearray(), bytearray(), bytearray()
    for b in blocks:
        if len(b) != BLOCK_BYTES:
            raise ValueError("block must be 25 bytes")
        scales.append(b[0])
        codes = _unpack_codes(b[1:])
        for i in range(0, 32, 2):
            nib.append((codes[i] & 0xF) | ((codes[i + 1] & 0xF) << 4))
        h = 0
        for i, c in enumerate(codes):
            h |= (c >> 4) << (2 * i)
        hi += h.to_bytes(8, "little")
    return bytes(scales + nib + hi)


def unrepack_mxfp6_two_plane_8x8(packed: bytes, n_blocks: int) -> list[bytes]:
    if len(packed) != n_blocks * BLOCK_BYTES:
        raise ValueError("size mismatch")
    n = n_blocks
    scales = packed[:n]
    nib = packed[n:n + 16 * n]
    hi = packed[n + 16 * n:]
    out = []
    for k in range(n):
        nb = nib[16 * k:16 * k + 16]
        h = int.from_bytes(hi[8 * k:8 * k + 8], "little")
        codes = []
        for i in range(32):
            low = (nb[i // 2] >> (4 * (i % 2))) & 0xF
            codes.append(low | (((h >> (2 * i)) & 3) << 4))
        out.append(bytes([scales[k]]) + _pack_codes(codes))
    return out


def dot_mxfp6_q8_0(block: bytes, q8_vals: list[int], q8_scale: float) -> float:
    if block[0] == NAN_SCALE:
        return math.nan
    acc = 0
    for c, q in zip(_unpack_codes(block[1:]), q8_vals):
        t = E2M3_X8[c & 31]
        acc += (-t if c & 32 else t) * q
    return acc * (e8m0_to_float(block[0]) * q8_scale / 8.0)


# ---------------------------------------------------------------- MI210 screen
BPW = {"MXFP6_E2M3": 6.25, "Q4_K_M": 4.85, "Q6_K": 6.56, "Q8_0": 8.50}
MI210 = {"cus": 104, "hbm_gbps": 1638.0, "isa": "gfx90a", "wave": 64}
DEFAULT_SHAPES = [{"name": "Qwen4-35B-A3B-active", "active_params_b": 3.0}]
# Thresholds for GO_EXPERIMENTAL_HIP
GO_MIN_GAIN_VS_Q6K = 1.10   # adjusted ceiling tok/s >= 1.10x Q6_K
GO_MIN_VS_Q4KM = 0.85       # and >= 0.85x Q4_K_M
GO_MAX_LOAD_PENALTY = 1.5


def screen_mi210_mxfp6_mmvq_feasibility(shapes: list[dict] | None = None) -> dict:
    shapes = shapes or DEFAULT_SHAPES
    dword_loads = math.ceil(BLOCK_BYTES / 4)          # 7 dword loads + byte assembly
    aligned_loads = math.ceil(BLOCK_BYTES / 16)       # 2 x global_load_dwordx4
    load_penalty = dword_loads / aligned_loads        # 3.5
    # HBM efficiency model: unaligned path issue-bound by extra loads + ~3-byte assembly.
    unaligned_bw_eff = min(1.0, 1.0 / (1.0 + 0.1 * (load_penalty - 1.0)))
    valu_per_block = 8 * 10 + 8 + 2                    # 8 groups x 10 unpack, 8 dp4a, 2 scale
    rows = []
    for sh in shapes:
        p = float(sh["active_params_b"]) * 1e9
        ceil = {}
        for q, bpw in BPW.items():
            bytes_tok = p * bpw / 8.0
            ceil[q] = MI210["hbm_gbps"] * 1e9 / bytes_tok
        adj = ceil["MXFP6_E2M3"] * unaligned_bw_eff
        rows.append({
            "shape": sh.get("name", "shape"),
            "ceiling_tok_s": {k: round(v, 2) for k, v in ceil.items()},
            "mxfp6_unaligned_adjusted_tok_s": round(adj, 2),
            "gain_vs_q6k": round(adj / ceil["Q6_K"], 4),
            "ratio_vs_q4km": round(adj / ceil["Q4_K_M"], 4),
            "ratio_vs_q8_0": round(adj / ceil["Q8_0"], 4),
        })
    go = all(
        r["gain_vs_q6k"] >= GO_MIN_GAIN_VS_Q6K and r["ratio_vs_q4km"] >= GO_MIN_VS_Q4KM
        for r in rows
    ) and load_penalty <= GO_MAX_LOAD_PENALTY
    # prefill: dequant to fp16 then rocBLAS; bytes/weight moved
    prefill_bytes = BPW["MXFP6_E2M3"] / 8 + 2 + 2
    native_bytes = BPW["Q6_K"] / 8
    return {
        "device": MI210,
        "bpw": BPW,
        "block_bytes": BLOCK_BYTES,
        "unaligned_load_penalty": load_penalty,
        "dword_loads_per_block": dword_loads,
        "aligned_dwordx4_loads_per_block": aligned_loads,
        "unaligned_bw_efficiency": round(unaligned_bw_eff, 4),
        "valu_unpack_instr_per_block": valu_per_block,
        "shapes": rows,
        "prefill_dequant_penalty": {
            "bytes_per_weight_dequant_path": round(prefill_bytes, 4),
            "bytes_per_weight_native_q6k": round(native_bytes, 4),
            "ratio": round(prefill_bytes / native_bytes, 3),
        },
        "thresholds": {
            "min_gain_vs_q6k": GO_MIN_GAIN_VS_Q6K,
            "min_ratio_vs_q4km": GO_MIN_VS_Q4KM,
            "max_load_penalty": GO_MAX_LOAD_PENALTY,
        },
        "verdict": "GO_EXPERIMENTAL_HIP" if go else "HOLD_ANALYTICAL_ONLY",
    }


# ---------------------------------------------------------------- Cool-48T ladder
def build_cool48t_mxfp6_ladder_plan(model_prefix: str = "Qwen4-35B-A3B") -> dict:
    pin = "nice -n 19 taskset -c 48-95"
    variants = [
        ("MXFP6_E2M3", False, ""),
        ("MXFP6_E2M3", True, "GGML_CPU_MXFP6_REPACK=1 "),
        ("Q4_K_M", False, ""),
        ("Q6_K", False, ""),
        ("Q8_0", False, ""),
    ]
    cmds = []
    for quant, rep, env in variants:
        tag = quant + ("-repack" if rep else "")
        gguf = f"{model_prefix}-{quant}.gguf"
        cmds.append({
            "variant": tag, "quant": quant, "repacked": rep,
            "bench": f"{env}{pin} llama-bench -m {gguf} -t 48 -p 512 -n 128 -r 3 -o json",
            "kld": (f"{env}{pin} llama-perplexity -m {gguf} -t 48 "
                    f"--kl-divergence-base {model_prefix}-f16.kld --kl-divergence "
                    "-f heldout.txt"),
        })
    return {"cores": "48-95", "nodes": [2, 3], "model_prefix": model_prefix,
            "metrics": ["pp512", "tg128", "kld"], "commands": cmds}


def evaluate_mxfp6_ladder_receipt(rows: list[dict]) -> dict:
    def get(q, rep):
        for r in rows:
            if r["quant"] == q and bool(r.get("repacked", False)) == rep:
                return r
        return None
    base, rp = get("MXFP6_E2M3", False), get("MXFP6_E2M3", True)
    q6, q4, q8 = get("Q6_K", False), get("Q4_K_M", False), get("Q8_0", False)
    if not (base and rp and q6 and q4):
        return {"verdict": "INCOMPLETE"}
    out = {
        "repack_speedup_pp512": rp["pp512"] / base["pp512"],
        "repack_speedup_tg128": rp["tg128"] / base["tg128"],
        "kld_vs_q6k": rp["kld"] - q6["kld"],
        "kld_vs_q4km": rp["kld"] - q4["kld"],
        "tg128_delta_vs_q6k": rp["tg128"] / q6["tg128"] - 1.0,
        "tg128_delta_vs_q4km": rp["tg128"] / q4["tg128"] - 1.0,
    }
    if q8:
        out["tg128_delta_vs_q8_0"] = rp["tg128"] / q8["tg128"] - 1.0
    ok = out["repack_speedup_tg128"] > 1.05 and out["kld_vs_q4km"] < 0
    out["verdict"] = "PROMOTE" if ok else "HOLD"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model-prefix", default="Qwen4-35B-A3B")
    a = ap.parse_args(argv)
    receipt = {
        "receipt_dir": "data/s2_v152_mxfp6_screen_20270102/",
        "task": "CPU-MXFP6-REPACK-AND-MMVQ-SCREEN-1",
        "dry_run": a.dry_run,
        "mi210_screen": screen_mi210_mxfp6_mmvq_feasibility(),
        "cool48t_plan": build_cool48t_mxfp6_ladder_plan(a.model_prefix),
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
