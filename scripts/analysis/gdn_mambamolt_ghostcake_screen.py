#!/usr/bin/env python3
"""GDN-MAMBAMOLT-AND-GHOSTCAKE-SCREEN-1: pure-CPU offline feasibility screen.

(1) Low-rank recurrent state simulator: fp16 stochastic-rounded U/V, fp32 S,
    readout-before-truncation, vs fp32 full-state reference.
(2) Rank-warming rejection gate (unstable heads > 1%).
(3) Analytical PCIe / DDR5 / HBM transfer model with break-even thresholds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

UNSTABLE_FRAC_MAX = 0.01
DRIFT_THRESHOLD = 0.10
ORTHO_TOL = 1e-2
PCIE_UNI, PCIE_BI = 25e9, 50e9
DRAM_BW = (486e9, 539e9)
HBM_BW = 1433e9


def sr_fp16(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stochastic rounding fp32 -> fp16 (returned as fp32 values on the fp16 grid)."""
    x = x.astype(np.float32)
    h = x.astype(np.float16)
    hf = h.astype(np.float32)
    lo = np.where(hf > x, np.nextafter(h, np.float16(-np.inf)), h).astype(np.float32)
    hi = np.where(hf > x, h, np.nextafter(h, np.float16(np.inf))).astype(np.float32)
    gap = hi - lo
    p = np.where(gap > 0, (x - lo) / np.where(gap > 0, gap, 1), 0.0)
    return np.where(rng.random(x.shape) < p, hi, lo).astype(np.float32)


def ortho_err(U: np.ndarray) -> float:
    return float(np.linalg.norm(U.T @ U - np.eye(U.shape[1])))


def simulate_head(seed: int, d: int = 64, rank: int = 8, steps: int = 256,
                  decay: float = 0.97, warm: bool = False, reorth: bool = True,
                  stochastic: bool = True):
    """Returns dict(drift, ortho_u, ortho_v) for one head."""
    rng = np.random.default_rng(seed)
    r = rank + (4 if warm else 0)
    S_ref = np.zeros((d, d), np.float32)
    U = np.zeros((d, r), np.float32)
    V = np.zeros((d, r), np.float32)
    U[:, 0] = 0
    s = np.zeros(r, np.float32)
    errs = []
    rnd = (lambda x: sr_fp16(x, rng)) if stochastic else (lambda x: x.astype(np.float16).astype(np.float32))
    # low-rank signal + noise write stream
    basis = rng.standard_normal((d, 4)).astype(np.float32)
    for _ in range(steps):
        q = rng.standard_normal(d).astype(np.float32) / np.sqrt(d)
        c = rng.standard_normal(4).astype(np.float32)
        k = (basis @ c + 0.1 * rng.standard_normal(d)).astype(np.float32)
        v = (basis @ rng.standard_normal(4).astype(np.float32) + 0.1 * rng.standard_normal(d)).astype(np.float32)
        k /= np.linalg.norm(k) + 1e-6
        beta = 0.5
        # readout first (old state), shares factor reads with the core build
        y_ref = S_ref.T @ q
        y = (V * s) @ (U.T @ q)            # S^T q with S=U diag(s) V^T
        errs.append(np.linalg.norm(y - y_ref) / (np.linalg.norm(y_ref) + 1e-8))
        S_ref = decay * S_ref + beta * np.outer(k, v)
        # core update: [U,ru] K [V,rv]^T
        cu, cv = U.T @ k, V.T @ v
        ru, rv = k - U @ cu, v - V @ cv
        nu, nv = np.linalg.norm(ru), np.linalg.norm(rv)
        ru = ru / nu if nu > 1e-6 else np.zeros_like(ru)
        rv = rv / nv if nv > 1e-6 else np.zeros_like(rv)
        a = np.concatenate([cu, [nu]])
        b = np.concatenate([cv, [nv]])
        K = np.zeros((r + 1, r + 1), np.float32)
        K[:r, :r] = np.diag(decay * s)
        K += beta * np.outer(a, b)
        Uc, sc, Vct = np.linalg.svd(K)
        Ub = np.concatenate([U, ru[:, None]], 1)
        Vb = np.concatenate([V, rv[:, None]], 1)
        U = rnd(Ub @ Uc[:, :r])
        V = rnd(Vb @ Vct.T[:, :r])
        s = sc[:r].astype(np.float32)
        tol = ORTHO_TOL if not warm else 10.0  # warming path skips reorthogonalization
        if reorth and max(ortho_err(U[:, s > 1e-6]), ortho_err(V[:, s > 1e-6])) > tol:
            Qu, Ru = np.linalg.qr(U)
            Qv, Rv = np.linalg.qr(V)
            Uc, sc, Vct = np.linalg.svd(Ru @ np.diag(s) @ Rv.T)
            U = rnd(Qu @ Uc)
            V = rnd(Qv @ Vct.T)
            s = sc.astype(np.float32)
    live = s > 1e-6
    return {"drift": float(np.mean(errs[steps // 2:])),
            "ortho_u": ortho_err(U[:, live]), "ortho_v": ortho_err(V[:, live])}


def run_sim(seeds=(42, 137, 2026), heads: int = 100, **kw):
    out = {}
    for seed in seeds:
        rs = [simulate_head(seed * 1000 + h, **kw) for h in range(heads)]
        dr = np.array([x["drift"] for x in rs])
        out[str(seed)] = {
            "mean_drift": float(dr.mean()), "max_drift": float(dr.max()),
            "unstable_frac": float((dr > DRIFT_THRESHOLD).mean()),
            "max_ortho": float(max(max(x["ortho_u"], x["ortho_v"]) for x in rs)),
        }
    return out


def rank_warming_gate(unstable_frac: float) -> dict:
    ok = unstable_frac <= UNSTABLE_FRAC_MAX
    return {"unstable_frac": unstable_frac, "limit": UNSTABLE_FRAC_MAX,
            "decision": "ACCEPT" if ok else "REJECT"}


def state_bytes(layers=36, heads=16, dk=128, dv=128, rank=None, batch=1) -> int:
    if rank is None:
        return batch * layers * heads * dk * dv * 4  # fp32 dense
    return batch * layers * heads * (rank * (dk + dv) * 2 + rank * 4)


def touched_bytes(footprint: int, rank: int | None, rw: float = 2.0) -> float:
    """Bytes moved per token: read + write whole state (factors are fully rewritten)."""
    return footprint * rw


def transfer_time(batch, rank=None, link="pcie", bidir=False, **cfg) -> float:
    b = touched_bytes(state_bytes(rank=rank, batch=batch, **cfg), rank)
    if link == "pcie":  # ship state to GPU and back (read+write counted in b)
        bw = PCIE_BI if bidir else PCIE_UNI
    elif link == "dram":
        bw = DRAM_BW[0]
    else:
        bw = HBM_BW
    return b / bw


def breakeven(rank=8, hbm_free_gb=96.0, kv_bytes_per_tok=36 * 2 * 4 * 128 * 2 // 3, **cfg) -> dict:
    dense = state_bytes(rank=None, **cfg)
    fact = state_bytes(rank=rank, **cfg)
    # batch where host DRAM update (dense) is cheaper than shipping over PCIe
    # both scale linearly in batch -> ratio constant; report the per-seq ratio.
    out = {
        "dense_state_MB_per_seq": dense / 1e6, "factor_state_MB_per_seq": fact / 1e6,
        "compression_x": dense / fact,
        "dram_vs_pcie_uni_speedup": PCIE_UNI and DRAM_BW[0] / PCIE_UNI,
        "t_us_per_tok_per_seq": {
            "pcie_uni_dense": transfer_time(1, None, "pcie", **cfg) * 1e6,
            "pcie_uni_factor": transfer_time(1, rank, "pcie", **cfg) * 1e6,
            "dram_dense": transfer_time(1, None, "dram", **cfg) * 1e6,
            "dram_factor": transfer_time(1, rank, "dram", **cfg) * 1e6,
            "hbm_dense": transfer_time(1, None, "hbm", **cfg) * 1e6,
            "hbm_factor": transfer_time(1, rank, "hbm", **cfg) * 1e6,
        },
        # context where the KV cache of a full-attention layer-equivalent matches state bytes
        "break_even_context_tokens_vs_kv": dense / max(kv_bytes_per_tok, 1),
        "max_batch_hbm_resident_dense": int(hbm_free_gb * 1e9 // dense),
        "max_batch_hbm_resident_factor": int(hbm_free_gb * 1e9 // fact),
    }
    # batch at which host-DRAM-resident dense update exceeds a 25 ms decode-step budget
    out["max_batch_dram_dense_25ms"] = int(0.025 * DRAM_BW[0] // touched_bytes(dense, None))
    out["max_batch_dram_factor_25ms"] = int(0.025 * DRAM_BW[0] // touched_bytes(fact, rank))
    out["max_batch_pcie_dense_25ms"] = int(0.025 * PCIE_UNI // touched_bytes(dense, None))
    out["max_batch_pcie_factor_25ms"] = int(0.025 * PCIE_UNI // touched_bytes(fact, rank))
    return out


def verdict(sim, gate, be) -> tuple[str, str]:
    stable = all(v["unstable_frac"] <= UNSTABLE_FRAC_MAX for v in sim.values())
    if not stable:
        return "DROP", "baseline factorized path exceeds 1% unstable heads"
    if be["compression_x"] < 2:
        return "DROP", "compression below 2x"
    return "HOLD", ("numerics screen passes (host-side only); transfer model shows host-resident "
                    "update is bandwidth-bound; needs real-weight/HRC quality pilot before GO")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gdn_mambamolt_ghostcake_screen_20261231")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--heads", type=int, default=40)
    a = ap.parse_args(argv)
    seeds = (42, 137, 2026)
    base = run_sim(seeds, heads=a.heads, rank=a.rank)
    warm = run_sim(seeds, heads=a.heads, rank=a.rank, warm=True)
    worst_warm = max(v["unstable_frac"] for v in warm.values())
    gate = rank_warming_gate(worst_warm)
    be = breakeven(rank=a.rank)
    v, why = verdict(base, gate, be)
    receipt = {"task": "GDN-MAMBAMOLT-AND-GHOSTCAKE-SCREEN-1", "seeds": list(seeds),
               "rank": a.rank, "baseline": base, "rank_warming": warm,
               "rank_warming_gate": gate, "transfer": be, "verdict": v, "reason": why}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    t = be["t_us_per_tok_per_seq"]
    md = f"""# GDN MambaMolt / GhostCake feasibility memo

**Verdict: {v}** - {why}

## Numerics (fp16 SR U/V + fp32 S, readout-first, rank {a.rank})
""" + "\n".join(f"- seed {k}: mean drift {x['mean_drift']:.4f}, unstable {x['unstable_frac']:.3f}, max ortho {x['max_ortho']:.4f}"
                for k, x in base.items()) + f"""

## Rank-warming gate: **{gate['decision']}** (worst unstable frac {worst_warm:.3f}, limit {UNSTABLE_FRAC_MAX})

## Transfer model (36 GDN layers, 16 heads, 128x128)
- dense {be['dense_state_MB_per_seq']:.1f} MB/seq vs factors {be['factor_state_MB_per_seq']:.2f} MB/seq ({be['compression_x']:.1f}x)
- us/token/seq: PCIe dense {t['pcie_uni_dense']:.0f}, PCIe factor {t['pcie_uni_factor']:.0f}, DRAM dense {t['dram_dense']:.0f}, DRAM factor {t['dram_factor']:.0f}, HBM dense {t['hbm_dense']:.0f}, HBM factor {t['hbm_factor']:.0f}
- max batch within 25 ms step: DRAM dense {be['max_batch_dram_dense_25ms']}, DRAM factor {be['max_batch_dram_factor_25ms']}, PCIe dense {be['max_batch_pcie_dense_25ms']}, PCIe factor {be['max_batch_pcie_factor_25ms']}
- HBM-resident capacity (96 GB free): dense {be['max_batch_hbm_resident_dense']}, factor {be['max_batch_hbm_resident_factor']}
- state is context-independent; state bytes equal KV bytes at ~{be['break_even_context_tokens_vs_kv']:.0f} tokens (per-token KV estimate)
"""
    (out / "feasibility_memo.md").write_text(md)
    print(v, why)


if __name__ == "__main__":
    main()
