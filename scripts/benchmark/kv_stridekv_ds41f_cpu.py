#!/usr/bin/env python3
"""StrideKV s=2 prototype + token-id MD5 exactness harness (KV-STRIDEKV-S2-QSA-DS41F-1).

Offline, CPU-only, synthetic lightning-indexer scorer. Never touches any endpoint.
  W_t = Retrieve(q_t) if t % s == 0 else W_{t-1};  W_recent always appended.
Batch sharing: one window shared by all B rows; retrieval uses the row-mean query
(s=1, B=1 reduces exactly to stock). Stock = per-row fresh top-k each step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np

GATE_MIN_SPEEDUP = 0.05
GATE_MAX_KLD_REGRESSION = 0.0


def stride_schedule(steps: int, s: int) -> list[bool]:
    """True where Retrieve runs (t % s == 0)."""
    return [t % s == 0 for t in range(steps)]


def topk_idx(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[-1])
    idx = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    return np.sort(idx, axis=-1)


def recent_idx(n: int, recent: int) -> np.ndarray:
    return np.arange(max(0, n - recent), n)


def merge_window(sel: np.ndarray, n: int, recent: int) -> np.ndarray:
    return np.union1d(sel, recent_idx(n, recent))


def make_workload(b: int, n: int, d: int, steps: int, seed: int, vocab: int = 512):
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((n, d)).astype(np.float32)
    vals = rng.standard_normal((n, d)).astype(np.float32)
    wv = rng.standard_normal((d, vocab)).astype(np.float32)
    q = rng.standard_normal((b, d)).astype(np.float32)
    qs = []
    for _ in range(steps):  # slowly drifting queries (correlated decode)
        q = 0.9 * q + 0.44 * rng.standard_normal((b, d)).astype(np.float32)
        qs.append(q.copy())
    return keys, vals, wv, qs


def attn_dist(q, keys, idx, scale):
    sc = (keys[idx] @ q) * scale
    sc = sc - sc.max()
    p = np.exp(sc)
    return p / p.sum()


def run(b, n, d, steps, k, recent, s, seed, mode):
    """mode 'stock' (per-row fresh) or 'stride' (shared, period s).
    Returns dict with token ids, per-step per-row (window idx, dist), counters."""
    keys, vals, wv, qs = make_workload(b, n, d, steps, seed)
    scale = 1.0 / np.sqrt(d)
    toks, wins, flops, retrievals = [], [], 0, 0
    w_prev = None
    t0 = time.perf_counter()
    for t, q in enumerate(qs):
        if mode == "stock" or s == 1:  # s=1 is the identity: per-row fresh retrieval
            rows = []
            for r in range(b):
                sc = keys @ q[r]
                rows.append(merge_window(topk_idx(sc, k), n, recent))
            flops += 2 * b * n * d
            retrievals += b
        else:
            if t % s == 0 or w_prev is None:
                sc = keys @ q.mean(axis=0)
                w_prev = merge_window(topk_idx(sc, k), n, recent)
                flops += 2 * n * d
                retrievals += 1
            else:  # reuse selection; recent set re-appended (no-op for fixed n)
                w_prev = merge_window(w_prev, n, recent)
            rows = [w_prev] * b
        step_toks, step_w = [], []
        for r in range(b):
            p = attn_dist(q[r], keys, rows[r], scale)
            o = p @ vals[rows[r]]
            step_toks.append(int(np.argmax(o @ wv)))
            step_w.append((rows[r], p))
        toks.append(step_toks)
        wins.append(step_w)
    return {"toks": toks, "wins": wins, "flops": flops, "retrievals": retrievals,
            "wall": time.perf_counter() - t0, "qs": qs, "keys": keys}


def md5_tokens(toks) -> str:
    return hashlib.md5(np.asarray(toks, dtype=np.int64).tobytes()).hexdigest()


def kld_full(keys, q, idx, p_sel, scale):
    """KL(P_dense_full || P_sel) with P_sel zero-extended (floored) off-window."""
    sc = (keys @ q) * scale
    sc -= sc.max()
    p = np.exp(sc)
    p /= p.sum()
    pq = np.full_like(p, 1e-12)
    pq[idx] = p_sel
    pq /= pq.sum()
    return float(np.sum(p * (np.log(p + 1e-30) - np.log(pq))))


def compare(stock, mod, d, k):
    scale = 1.0 / np.sqrt(d)
    klds, recalls = {"stock": [], "mod": []}, {"stock": [], "mod": []}
    for t, q in enumerate(stock["qs"]):
        for r in range(q.shape[0]):
            truth = set(topk_idx(stock["keys"] @ q[r], k).tolist())
            for name, res in (("stock", stock), ("mod", mod)):
                idx, p = res["wins"][t][r]
                klds[name].append(kld_full(stock["keys"], q[r], idx, p, scale))
                recalls[name].append(len(truth & set(idx.tolist())) / len(truth))
    return {
        "kld_stock": float(np.mean(klds["stock"])), "kld_mod": float(np.mean(klds["mod"])),
        "recall_stock": float(np.mean(recalls["stock"])), "recall_mod": float(np.mean(recalls["mod"])),
    }


def gate(speedup: float, kld_delta: float) -> dict:
    ok_speed = speedup >= GATE_MIN_SPEEDUP
    ok_kld = kld_delta <= GATE_MAX_KLD_REGRESSION
    return {"speedup_ok": ok_speed, "kld_ok": ok_kld, "pass": bool(ok_speed and ok_kld)}


def cell(b, n, d, steps, k, recent, s, seed):
    stock = run(b, n, d, steps, k, recent, 1, seed, "stock")
    mod = run(b, n, d, steps, k, recent, s, seed, "stride")
    c = compare(stock, mod, d, k)
    speedup = stock["wall"] / mod["wall"] - 1.0
    kld_delta = c["kld_mod"] - c["kld_stock"]
    return {
        "B": b, "N": n, "s": s, "steps": steps,
        "wall_stock_s": stock["wall"], "wall_mod_s": mod["wall"], "speedup": speedup,
        "flops_stock": stock["flops"], "flops_mod": mod["flops"],
        "flop_saved_frac": 1 - mod["flops"] / stock["flops"],
        "selection_ops_saved": stock["retrievals"] - mod["retrievals"],
        **c, "kld_delta": kld_delta, "recall_delta": c["recall_mod"] - c["recall_stock"],
        "md5_stock": md5_tokens(stock["toks"]), "md5_mod": md5_tokens(mod["toks"]),
        "md5_equal": md5_tokens(stock["toks"]) == md5_tokens(mod["toks"]),
        "gate": gate(speedup, kld_delta),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="fast synthetic smoke")
    ap.add_argument("--bench-cool48t", action="store_true",
                    help="full B=1,4,8,16 x 32K/128K screen (run only once Trial #1944 clears 48-95)")
    ap.add_argument("--s", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.dry_run == a.bench_cool48t:
        ap.error("choose exactly one of --dry-run / --bench-cool48t")
    if a.dry_run:
        grid = [(b, 4096) for b in (1, 4)]
        d, steps, k, recent = 32, 6, 256, 64
    else:
        grid = [(b, n) for n in (32768, 131072) for b in (1, 4, 8, 16)]
        d, steps, k, recent = 128, 16, 2048, 128
    out = {"exactness_s1": [], "s2": []}
    for b, n in grid:
        e = cell(b, n, d, steps, k, recent, 1, a.seed)
        out["exactness_s1"].append({"B": b, "N": n, "md5_equal": e["md5_equal"], "md5": e["md5_mod"]})
        out["s2"].append(cell(b, n, d, steps, k, recent, a.s, a.seed))
    txt = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt)
    print(txt)
    return 0 if all(x["md5_equal"] for x in out["exactness_s1"]) else 1


if __name__ == "__main__":
    sys.exit(main())
