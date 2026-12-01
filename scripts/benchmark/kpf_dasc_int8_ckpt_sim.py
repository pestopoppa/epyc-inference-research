#!/usr/bin/env python3
"""KPF-DASC-INT8-CKPT-SMOKE offline simulator + MI210 smoke-gate evaluator.

Models DASC (W_max checkpoint window) + BF16 / per-(l,h,k) INT8 GDN checkpoint compression.
Pure stdlib, deterministic (seeded), no inference, no GPU. Numeric proxy only: the real
16-chunk KLD and paired AP-W66/UFH14-A7 TTFT verdict still need the MI210 run.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data/c26-campaign-20261130/KPF-DASC-INT8-CKPT-PREP.json"
W_MAX = 64
BF16_MIN_RATIO = 2.5
INT8_MIN_RATIO = 5.0
KLD_THRESHOLD = 0.005
N_CHUNKS = 16


def bf16_round(x: float) -> float:
    """Round-to-nearest-even fp32 -> bf16 -> fp32."""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]


def int8_quant_row(row: list[float]) -> tuple[list[int], float]:
    m = max((abs(v) for v in row), default=0.0)
    scale = m / 127.0 if m else 1.0
    return [max(-127, min(127, round(v / scale))) for v in row], scale


def int8_roundtrip(state: list[list[float]]) -> list[list[float]]:
    """Per-key-row scale (one fp32 scale per (l,h,k))."""
    out = []
    for row in state:
        q, s = int8_quant_row(row)
        out.append([v * s for v in q])
    return out


def bf16_roundtrip(state):
    return [[bf16_round(v) for v in row] for row in state]


def ckpt_bytes(mode: str, layers: int, heads: int, k_dim: int, v_dim: int) -> int:
    n = layers * heads * k_dim * v_dim
    if mode == "fp32":
        return 4 * n
    if mode == "bf16":
        return 2 * n
    if mode == "int8":
        return n + 4 * layers * heads * k_dim  # + fp32 scale per (l,h,k)
    raise ValueError(mode)


def dasc_kept(n_dense: int, w_max: int = W_MAX) -> int:
    """DASC caps retained checkpoints to the window W_max."""
    return min(n_dense, w_max)


def footprint(mode, layers, heads, k_dim, v_dim, ctx_tokens, chunk=64, w_max=W_MAX) -> dict:
    n_dense = math.ceil(ctx_tokens / chunk)
    kept = dasc_kept(n_dense, w_max)
    base = n_dense * ckpt_bytes("fp32", layers, heads, k_dim, v_dim)
    comp = kept * ckpt_bytes(mode, layers, heads, k_dim, v_dim)
    return {"mode": mode, "n_dense": n_dense, "n_kept": kept, "baseline_fp32_bytes": base,
            "compressed_bytes": comp, "ratio_total": base / comp,
            "ratio_encoding_only": ckpt_bytes("fp32", layers, heads, k_dim, v_dim)
            / ckpt_bytes(mode, layers, heads, k_dim, v_dim)}


def footprint_gate(fp_bf16: dict, fp_int8: dict) -> dict:
    return {"bf16_ratio": fp_bf16["ratio_total"], "bf16_pass": fp_bf16["ratio_total"] >= BF16_MIN_RATIO,
            "int8_ratio": fp_int8["ratio_total"], "int8_pass": fp_int8["ratio_total"] >= INT8_MIN_RATIO}


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def kld(p, q):
    return sum(pi * math.log(pi / max(qi, 1e-30)) for pi, qi in zip(p, q, strict=True) if pi > 0)


def simulate_kld(mode, layers=2, heads=2, k_dim=16, v_dim=16, vocab=64, n_chunks=N_CHUNKS,
                 seed=0, decay=0.9, logit_scale=1.0) -> dict:
    """Recurrent S <- decay*S + k v^T per chunk; the quantized arm round-trips its checkpoint
    each chunk (error compounds). KLD(exact || quantized) on a fixed readout, per chunk."""
    rnd = random.Random(seed)
    n_s = layers * heads
    # outlier-prone per-key-row scales stress per-row INT8
    row_scale = [[math.exp(rnd.gauss(0, 0.7)) for _ in range(k_dim)] for _ in range(n_s)]
    readout = [[rnd.gauss(0, 1) / math.sqrt(n_s * v_dim) for _ in range(n_s * v_dim)] for _ in range(vocab)]
    q_vec = [rnd.gauss(0, 1) for _ in range(k_dim)]
    exact = [[[0.0] * v_dim for _ in range(k_dim)] for _ in range(n_s)]
    quant = [[r[:] for r in s] for s in exact]
    rt = {"int8": int8_roundtrip, "bf16": bf16_roundtrip}[mode]
    klds = []
    for _ in range(n_chunks):
        for si in range(n_s):
            kvec = [rnd.gauss(0, 1) * row_scale[si][i] for i in range(k_dim)]
            vvec = [rnd.gauss(0, 1) for _ in range(v_dim)]
            for st in (exact[si], quant[si]):
                for i in range(k_dim):
                    for j in range(v_dim):
                        st[i][j] = decay * st[i][j] + kvec[i] * vvec[j]
            quant[si] = rt(quant[si])

        def feats(S):
            return [sum(q_vec[i] * S[si][i][j] for i in range(k_dim)) / math.sqrt(k_dim)
                    for si in range(n_s) for j in range(v_dim)]

        fe, fq = feats(exact), feats(quant)
        le = [logit_scale * sum(w * x for w, x in zip(r, fe, strict=True)) for r in readout]
        lq = [logit_scale * sum(w * x for w, x in zip(r, fq, strict=True)) for r in readout]
        klds.append(kld(_softmax(le), _softmax(lq)))
    return {"mode": mode, "per_chunk_kld": klds, "mean_kld": sum(klds) / len(klds),
            "max_kld": max(klds)}


def decide(kld_int8_mean: float, threshold=KLD_THRESHOLD, footprint_ok=True) -> dict:
    if not footprint_ok:
        return {"decision": "FOOTPRINT_GATE_FAIL", "reason": "ratio below 2.5x/5.0x"}
    if kld_int8_mean <= threshold:
        return {"decision": "DASC_INT8_PROCEED", "reason": f"kld {kld_int8_mean:.3g} <= {threshold}"}
    return {"decision": "WEAVE_ESCALATE", "reason": f"kld {kld_int8_mean:.3g} > {threshold}"}


def evaluate(layers=2, heads=2, k_dim=16, v_dim=16, ctx_tokens=32768, seed=0, shape=None) -> dict:
    sh = shape or {"layers": 48, "heads": 32, "k_dim": 128, "v_dim": 128}
    fb = footprint("bf16", ctx_tokens=ctx_tokens, **sh)
    fi = footprint("int8", ctx_tokens=ctx_tokens, **sh)
    gate = footprint_gate(fb, fi)
    kb = simulate_kld("bf16", layers, heads, k_dim, v_dim, seed=seed)
    ki = simulate_kld("int8", layers, heads, k_dim, v_dim, seed=seed)
    dec = decide(ki["mean_kld"], footprint_ok=gate["bf16_pass"] and gate["int8_pass"])
    return {"item": "KPF-DASC-INT8-CKPT-SMOKE", "schema": 1, "w_max": W_MAX,
            "assumptions": {"baseline": "dense FP32 checkpoint every 64-token chunk",
                            "footprint_shape_PLACEHOLDER": sh, "ctx_tokens": ctx_tokens,
                            "int8_scale": "one fp32 scale per (l,h,k) key row",
                            "kld_model": "synthetic recurrent proxy; not model KLD"},
            "thresholds": {"bf16_min_ratio": BF16_MIN_RATIO, "int8_min_ratio": INT8_MIN_RATIO,
                           "kld": KLD_THRESHOLD, "chunks": N_CHUNKS},
            "footprint": {"bf16": fb, "int8": fi, "gate": gate},
            "kld_proxy": {"bf16": kb, "int8": ki}, "proxy_decision": dec,
            "pending_mi210": ["real 16-chunk KLD on Qwen3.5-class GDN checkpoints",
                              "paired AP-W66/UFH14-A7 returning-turn TTFT verdict"],
            "authoritative": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="print result, write nothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx-tokens", type=int, default=32768)
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    res = evaluate(ctx_tokens=a.ctx_tokens, seed=a.seed)
    if a.dry_run:
        print(json.dumps({k: res[k] for k in ("footprint", "proxy_decision")}, indent=1)[:3000])
        return 0
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{res['proxy_decision']['decision']} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
