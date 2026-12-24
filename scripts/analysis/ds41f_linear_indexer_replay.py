#!/usr/bin/env python3
"""DS41F offline CPU replay: exact Lightning Indexer vs Linear (direct/refined), MISA, PIVOT.

Synthetic cone-structured activations (no real captures on disk); geometry from the GGUF.
Recall numbers are therefore a mechanism replay, NOT a quality claim for the real model.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

GGUF = ("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
        "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf")
DEFAULT_GEOM = {"n_head": 32, "head_dim": 128, "top_k_gguf": 512, "top_k": 2048,
                "n_layer": 40, "source_layers": [2, 8, 14, 20, 24, 28, 32, 36]}


def read_geometry(path: str = GGUF) -> dict:
    """Read indexer geometry + sample tensor shapes from the GGUF; fall back to defaults."""
    g = dict(DEFAULT_GEOM)
    g["source"] = "defaults"
    try:
        import gguf
        r = gguf.GGUFReader(path)
        f = r.fields
        g["n_head"] = int(f["deepseek41.attention.indexer.head_count"].contents())
        g["head_dim"] = int(f["deepseek41.attention.indexer.key_length"].contents())
        g["top_k_gguf"] = int(f["deepseek41.attention.indexer.top_k"].contents())
        g["n_layer"] = int(f["deepseek41.block_count"].contents())
        g["source_layers"] = [int(x) for x in f["deepseek41.attention.indexer.source_layers"].contents()]
        g["tensors_blk2"] = {t.name: [int(x) for x in t.shape] + [t.tensor_type.name]
                             for t in r.tensors if t.name.startswith("blk.2.indexer.")}
        g["source"] = "gguf"
    except Exception as e:  # noqa: BLE001
        g["source_error"] = type(e).__name__
    return g


def synth(S: int, nq: int, H: int, d: int, seed: int = 0, gamma: float = 1.0):
    """Keys in a narrow cone; heads sign-stable; weights opposite to dominant activation sign."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(d).astype(np.float32)
    m /= np.linalg.norm(m)
    keys = (2.0 * m + 0.6 * rng.standard_normal((S, d))).astype(np.float32)
    sgn = np.where(rng.random(H) < 0.5, 1.0, -1.0).astype(np.float32)
    lat = rng.standard_normal((nq, d)).astype(np.float32)
    q = np.empty((nq, H, d), np.float32)
    for h in range(H):
        q[:, h] = sgn[h] * (m * 1.0 + gamma * 0.5 * lat) + 0.5 * rng.standard_normal((nq, d))
    w = (-sgn * (0.5 + rng.random(H)))[None, :] * np.ones((nq, 1)) + 0.05 * rng.standard_normal((nq, H))
    return keys, q, w.astype(np.float32)


def exact_scores(keys, q, w):
    """I[t,s] = sum_h w[t,h] * ReLU(q[t,h] . k_s)."""
    out = np.empty((q.shape[0], keys.shape[0]), np.float32)
    for t in range(q.shape[0]):
        a = keys @ q[t].T
        np.maximum(a, 0, out=a)
        out[t] = a @ w[t]
    return out


def fold_query(q, w):
    return np.einsum("th,thd->td", w, q)


def linear_scores(keys, q, w):
    return fold_query(q, w) @ keys.T


def topk_idx(sc, k):
    k = min(k, sc.shape[-1])
    part = np.argpartition(-sc, k - 1, axis=-1)[..., :k]
    return part


def refined_topk(keys, q, w, lin, B, K):
    out = []
    for t in range(q.shape[0]):
        cand = topk_idx(lin[t], B)
        a = np.maximum(keys[cand] @ q[t].T, 0) @ w[t]
        out.append(cand[topk_idx(a, K)])
    return np.stack(out)


def recall(sel, ref):
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / len(b) for a, b in zip(sel, ref)]))


def _rank(x):
    r = np.empty(len(x), np.float64)
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else 0.0


def ndcg(approx_sel, exact_sc, K):
    """NDCG@K of the approx selection with gain = exact score shifted non-negative."""
    g = exact_sc - exact_sc.min()
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    ideal = np.sort(g)[::-1][:K]
    order = approx_sel[np.argsort(-g[approx_sel])] if len(approx_sel) else approx_sel
    return float((g[order][:K] * disc[:len(order)]).sum() / (ideal * disc).sum())


def mass(sel, sc):
    g = np.maximum(sc, 0) + 1e-9
    return float(g[sel].sum() / g.sum())


def misa_select(keys, q, w, K, n_act=8, block=1024):
    out = []
    S = keys.shape[0]
    nb = S // block
    pooled = keys[:nb * block].reshape(nb, block, -1).mean(1) if nb else keys.mean(0, keepdims=True)
    for t in range(q.shape[0]):
        imp = (np.abs(w[t][None, :] * np.maximum(pooled @ q[t].T, 0))).mean(0)
        hs = np.argsort(-imp)[:n_act]
        a = np.maximum(keys @ q[t, hs].T, 0) @ w[t, hs]
        out.append(topk_idx(a, K))
    return np.stack(out)


def pivot_select(keys, q, w, K, g=4, c=4096, refine=True):
    nq = q.shape[0]
    out = np.zeros((nq, min(K, keys.shape[0])), np.int64)
    for s in range(0, nq, g):
        sl = slice(s, min(s + g, nq))
        qp, wp = q[sl].mean(0), w[sl].mean(0)
        a = np.maximum(keys @ qp.T, 0) @ wp
        if not refine:
            out[sl] = topk_idx(a, K)
            continue
        cand = topk_idx(a, c)
        for t in range(sl.start, sl.stop):
            b = np.maximum(keys[cand] @ q[t].T, 0) @ w[t]
            out[t] = cand[topk_idx(b, K)]
    return out


def flops(S, H, d, B=0):
    exact = S * H * d
    lin = H * d + S * d + B * H * d
    return exact, lin


def best_time(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run(S_list, nq, Bs, seed, time_reps, geom):
    H, d, K = geom["n_head"], geom["head_dim"], geom["top_k"]
    rows = []
    for S in S_list:
        keys, q, w = synth(S, nq, H, d, seed)
        ex = exact_scores(keys, q, w)
        ref = topk_idx(ex, K)
        lin = linear_scores(keys, q, w)
        sub = np.random.default_rng(1).choice(S, min(S, 16384), replace=False)
        sp = float(np.mean([spearman(ex[t, sub], lin[t, sub]) for t in range(nq)]))
        t_ex = best_time(lambda: exact_scores(keys, q[:1], w[:1]), time_reps)
        qb = fold_query(q[:1], w[:1])
        t_lin = best_time(lambda: qb @ keys.T, time_reps)
        row = {"S": S, "spearman_linear": sp, "t_exact_s": t_ex, "t_linear_scan_s": t_lin,
               "variants": {}}
        d_sel = topk_idx(lin, K)
        row["variants"]["direct"] = {
            "recall": recall(d_sel, ref), "mass": float(np.mean([mass(d_sel[t], ex[t]) for t in range(nq)])),
            "ndcg": float(np.mean([ndcg(d_sel[t], ex[t], K) for t in range(nq)])),
            "flop_reduction": flops(S, H, d)[0] / flops(S, H, d)[1], "t_s": t_lin,
            "speedup": t_ex / t_lin}
        for B in Bs:
            if B < K or B > S:
                continue
            sel = refined_topk(keys, q, w, lin, B, K)
            t_ref = t_lin + best_time(lambda: np.maximum(keys[topk_idx(lin[0], B)] @ q[0].T, 0) @ w[0], time_reps)
            fe, fl = flops(S, H, d, B)
            row["variants"][f"refined_B{B}"] = {
                "recall": recall(sel, ref), "mass": float(np.mean([mass(sel[t], ex[t]) for t in range(nq)])),
                "ndcg": float(np.mean([ndcg(sel[t], ex[t], K) for t in range(nq)])),
                "flop_reduction": fe / fl, "t_s": t_ref, "speedup": t_ex / t_ref}
        for name, sel, fl in (
            ("misa_8heads_blk1024", misa_select(keys, q, w, K), 8 * S * d + (S // 1024) * H * d + S * d // 1024),
            ("pivot_g4_c4096_refine", pivot_select(keys, q, w, K), (S * H * d) / 4 + 4096 * H * d),
            ("pivot_g4_reuse", pivot_select(keys, q, w, K, refine=False), (S * H * d) / 4),
        ):
            row["variants"][name] = {
                "recall": recall(sel, ref), "mass": float(np.mean([mass(sel[t], ex[t]) for t in range(nq)])),
                "ndcg": float(np.mean([ndcg(sel[t], ex[t], K) for t in range(nq)])),
                "flop_reduction": S * H * d / fl}
        rows.append(row)
    cross = {}
    for B in Bs:
        k = f"refined_B{B}"
        ok = [r["S"] for r in rows if k in r["variants"] and r["variants"][k]["speedup"] > 1.0]
        cross[k] = {"S_min_measured": min(ok) if ok else None,
                    "S_min_flop": int(np.ceil((B * H * d + H * d) / (H * d - d))) if H > 1 else None}
    return rows, cross


def clean(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def pii_ok(text: str) -> bool:
    return re.search(r"\d{12,19}", text) is None


AMDAHL_HOOK = {
    "hook": "GGML_CPU_PROF=1 (build with -DGGML_CPU_PROF) in ggml/src/ggml-cpu/ggml-cpu.c ~L6354",
    "env": ["GGML_CPU_PROF=1", "GGML_CPU_PROF_SKIP=0 (do not skip prefill)",
            "GGML_CPU_PROF_NODES=1", "GGML_CPU_PROF_NODES_FILE=<path>"],
    "ops_to_sum": ["LIGHTNING_INDEXER", "TOP_K", "GET_ROWS (candidate gather only: select by node name lid_*/cand* from node table)"],
    "caveat": "GGML_CPU_LID_TOPK_FUSED=1 fuses LIGHTNING_INDEXER->TOP_K into one node (ggml-cpu.c ~L10500); "
              "run with it unset (default OFF) for separable shares, then once ON to confirm fused wall.",
    "cmd": "llama-bench -m <AD-MXFP4 gguf> -t 48 -p 16384,32768,65536,131072 -n 0 -r 1 (Nodes 2+3, numactl); "
           "share = (ns[LIGHTNING_INDEXER]+ns[TOP_K]+ns[GET_ROWS_cand]) / total_wall_ns; use wall (post-barrier), not compute.",
    "gate": "Amdahl >= 10% of prefill -> proceed to prototype; else park.",
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/s2-dec24-ds41f-linear-indexer-20261224")
    ap.add_argument("--S", type=int, nargs="+", default=[4096, 16384, 32768, 65536, 131072])
    ap.add_argument("--B", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--nq", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args(argv)
    geom = read_geometry()
    rows, cross = run(a.S, a.nq, a.B, 0, a.reps, geom)
    rec = clean({"item": "DS41F-LINEAR-INDEXER-REPLAY-AND-PORT-1", "date": "2026-12-24",
                 "kind": "offline_cpu_replay_synthetic_cone", "geometry": geom, "nq": a.nq,
                 "note": "top_k=2048 per task; GGUF top_k=512 / candidate_top_k_blocks=2048 recorded in geometry. "
                         "Real indexer activations unavailable -> recall is synthetic; no quality claim.",
                 "rows": rows, "S_min": cross, "amdahl_hook": AMDAHL_HOOK,
                 "epoch_indexer_inspection": "DS41F-EPOCH-INDEXER-AND-ABBA-WALL-1 lives in cpu-decode-roofline-program.md "
                                             "L569; not executed here (needs op-identity verification + live runs)."})
    txt = json.dumps(rec, indent=1)
    assert pii_ok(txt)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "DS41F-LINEAR-INDEXER-OFFLINE-REPLAY.json").write_text(txt + "\n")
    md = ["# DS41F-LINEAR-INDEXER-OFFLINE-REPLAY (2026-12-24)", "",
          f"Geometry: H={geom['n_head']} d={geom['head_dim']} layers={geom['n_layer']} src={geom['source']}; K=2048. Synthetic cone replay.", "",
          "| S | variant | recall@2048 | mass | ndcg | FLOP red. | speedup |", "|---|---|---|---|---|---|---|"]
    for r in clean(rows):
        for k, v in r["variants"].items():
            md.append(f"| {r['S']} | {k} | {v['recall']} | {v['mass']} | {v['ndcg']} | {v['flop_reduction']} | {v.get('speedup', '-')} |")
    md += ["", f"S_min: `{json.dumps(cross)}`", "", "## Amdahl hook", "```", json.dumps(AMDAHL_HOOK, indent=1), "```"]
    assert pii_ok("\n".join(md))
    (out / "DS41F-LINEAR-INDEXER-OFFLINE-REPLAY.md").write_text("\n".join(md) + "\n")
    print(json.dumps(cross))


if __name__ == "__main__":
    main()
