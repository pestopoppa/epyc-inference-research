#!/usr/bin/env python3
"""QSA-LIGER-GROUPING-RECALL-SCREEN-1: offline recall/FLOP screen of LIGER-style query-tile
representatives + head grouping + union refinement on Qwen4-35B-A3B QSA indexer scoring.

QSA model: 10 layers (3,7,..,39), indexer_n_heads=4, kv_heads=1, idx_dim=128, pool ratio 4,
top_k=2048, score(t,b)=sum_h relu(q_h.k_b) (positive-only, no per-head weights).
Block b visible to token t iff b*ratio <= t (rope position of pooled block).
Verdict GO/DROP is ONLY emitted from real dumps; otherwise BLOCKED_MISSING_KV_DUMPS.
Real dump format: <dump-dir>/{256k,1m}.npz with q_<L> [T,4,128], k_<L> [NB,128].
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LAYERS = tuple(range(3, 40, 4))
N_HEADS, KV_HEADS, IDX_DIM, RATIO, TOP_K = 4, 1, 128, 4, 2048
GROUPS = (1, 2, 4)
RECALL_GATE, FLOP_GATE = 0.995, 2.0
TRACE_DIR = "/mnt/raid0/llm/tmp/qsa_topk_traces_20261212/"
CAPTURE_CMD = (
    "Add dump hooks at qwen4exp.cpp:1118 (indexer_q) and :1126 (indexer_k pooled), batched with "
    "S1 QSA-GVR-TOPK-1 capture; run 256K and 1M prefill on Qwen4-35B-A3B, save "
    "<dump-dir>/{256k,1m}.npz with q_<L>[T,4,128], k_<L>[NB,128] for L in 3,7,..,39; then run: "
    "python scripts/analysis/qsa_liger_grouping_recall_screen.py --dump-dir <dump-dir> --out <receipt.json>"
)


def exact_scores(q, k):
    """q [T,H,D], k [NB,D] -> [T,NB] sum_h relu(q_h.k_b)."""
    return np.maximum(np.einsum("thd,bd->thb", q, k), 0).sum(1)


def visible(t, nb, ratio=RATIO):
    """Number of visible blocks for token position t (blocks 0..n-1)."""
    return int(min(nb, t // ratio + 1))


def group_q(q, g):
    """Mean-merge H heads into g groups -> [T,g,D] scaled by H/g (sum-preserving for equal heads)."""
    t, h, d = q.shape
    assert h % g == 0
    return q.reshape(t, g, h // g, d).mean(2) * (h // g)


def _topk(row, k):
    if len(row) <= k:
        return np.arange(len(row))
    return np.argpartition(-row, k - 1)[:k]


def tiled_select(q, k, g, C, top_k=TOP_K, B=512, r=8, ratio=RATIO, int8=False, positions=None):
    """Return (selected list per token, flops dict). positions = token indices to evaluate."""
    T, H, D = q.shape
    nb = k.shape[0]
    if int8:
        s = np.abs(k).max() / 127.0 or 1.0
        k_c = np.round(k / s).astype(np.int8).astype(np.float32) * s
    else:
        k_c = k
    sel, coarse, refine, full = {}, 0, 0, 0
    pos = np.arange(T) if positions is None else np.asarray(positions)
    for t0 in range(0, T, B):
        tile = np.arange(t0, min(T, t0 + B))
        reps = tile[np.linspace(0, len(tile) - 1, min(r, len(tile))).round().astype(int)]
        if not any(t in pos_set(pos) for t in tile):
            coarse += sum(2 * g * D * visible(a, nb, ratio) for a in reps)
            continue
        cand = set()
        for a in reps:
            va = visible(a, nb, ratio)
            qa = group_q(q[a:a + 1], g)
            sc = np.maximum(np.einsum("tgd,bd->tgb", qa, k_c[:va]), 0).sum(1)[0]
            cand.update(_topk(sc, min(C, va)).tolist())
            coarse += 2 * g * D * va
        cand = np.array(sorted(cand))
        for t in tile:
            if t not in pos_set(pos):
                continue
            vt = visible(t, nb, ratio)
            ct = cand[cand < vt]  # C_T intersect V_t
            sc = exact_row(q[t], k, ct)
            kk = min(top_k, vt)
            sel[int(t)] = ct[_topk(sc, kk)] if len(ct) else ct
            refine += 2 * H * D * len(ct)
            full += 2 * H * D * vt
    return sel, {"coarse": coarse, "refine": refine, "full": full}


_PS = {}


def pos_set(pos):
    key = id(pos)
    if key not in _PS or _PS[key][0] is not pos:
        _PS[key] = (pos, set(int(x) for x in pos))
    return _PS[key][1]


def exact_row(qt, k, idx):
    return np.maximum(qt @ k[idx].T, 0).sum(0)


def screen(q, k, g, C, top_k=TOP_K, B=512, r=8, int8=False, sample=None):
    """Recall vs exact full-prefix + FLOP reduction. Coarse FLOPs counted for all tiles but
    exact/refine FLOPs only for sampled tokens, so rescale refine/full to all tokens."""
    T = q.shape[0]
    nb = k.shape[0]
    pos = np.arange(T) if sample is None else np.unique(np.linspace(0, T - 1, sample).astype(int))
    sel, fl = tiled_select(q, k, g, C, top_k, B, r, int8=int8, positions=pos)
    recs = []
    for t, s in sel.items():
        vt = visible(t, nb)
        kk = min(top_k, vt)
        ex = _topk(exact_scores(q[t:t + 1], k[:vt])[0], kk)
        recs.append(len(np.intersect1d(ex, s)) / kk)
    scale = T / len(pos)
    full = fl["full"] * scale
    cost = fl["coarse"] + fl["refine"] * scale
    return {"G": g, "C": C, "int8": int8, "recall": float(np.mean(recs)),
            "flop_coarse": int(fl["coarse"]), "flop_refine": float(fl["refine"] * scale),
            "flop_full": float(full), "flop_reduction": float(full / cost) if cost else float("inf")}


def verdict(rows):
    ok = [x for x in rows if not x["int8"] and x["recall"] >= RECALL_GATE and x["flop_reduction"] >= FLOP_GATE]
    return "GO" if ok else "DROP"


def blocked_receipt(dump_dir, missing, checked):
    return {
        "id": "QSA-LIGER-GROUPING-RECALL-SCREEN-1", "lane": "S2",
        "verdict": "BLOCKED_MISSING_KV_DUMPS",
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dump_dir": str(dump_dir), "missing_paths": missing, "checked_paths": checked,
        "existing_assets_note": f"{TRACE_DIR} holds only int32 top-k indices at 32K/130K; no indexer_q/indexer_k tensors",
        "structural_finding": "Qwen4 QSA indexer_n_heads=4 (not 64): head-grouping sweep is G in {1,2,4}; kv_heads=1, idx_dim=128, ratio=4, top_k=2048, no per-head weights",
        "gate": {"recall": RECALL_GATE, "flop_reduction": FLOP_GATE},
        "unblock": CAPTURE_CMD,
        "note": "No GO/DROP emitted: synthetic data is never used for verdicts.",
    }


def load_real(dump_dir, allow_missing_1m=False):
    d = Path(dump_dir) if dump_dir else None
    depths = ("32k", "256k") if allow_missing_1m else ("256k", "1m")
    need = [d / f"{n}.npz" for n in depths] if d else []
    checked = [str(p) for p in need] + [TRACE_DIR]
    missing = []
    if d is None or not d.is_dir():
        return None, [str(d) if d else "<--dump-dir not given>"] + [str(p) for p in need], checked
    data = {}
    for p in need:
        if not p.is_file():
            missing.append(str(p))
            continue
        z = np.load(p)
        for L in LAYERS:
            for pre in ("q", "k"):
                if f"{pre}_{L}" not in z.files:
                    missing.append(f"{p}:{pre}_{L}")
        if not any(m.startswith(str(p)) for m in missing):
            data[p.stem] = {L: (z[f"q_{L}"].astype(np.float32), z[f"k_{L}"].astype(np.float32)) for L in LAYERS}
    return (None if missing else data), missing, checked


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=int, default=8192)
    ap.add_argument("--sample", type=int, default=64)
    ap.add_argument("--allow-missing-1m", action="store_true", help="screen 32k and 256k; report a partial verdict")
    a = ap.parse_args(argv)
    data, missing, checked = load_real(a.dump_dir, a.allow_missing_1m)
    if data is None:
        rec = blocked_receipt(a.dump_dir, missing, checked)
    else:
        res = {}
        allrows = []
        for name, layers in data.items():
            rows = []
            for L, (q, k) in layers.items():
                for g in GROUPS:
                    for i8 in (False, True):
                        x = screen(q, k, g, a.C, int8=i8, sample=a.sample)
                        x["layer"] = L
                        rows.append(x)
            res[name] = rows
            allrows += rows
        rec = {"id": "QSA-LIGER-GROUPING-RECALL-SCREEN-1", "lane": "S2", "verdict": verdict(allrows),
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": res}
        if a.allow_missing_1m:
            manifest = Path(a.dump_dir).parent / "cap_a_manifest.json"
            rec["measured_verdict"] = rec["verdict"]
            rec["verdict"] = "PARTIAL"
            rec["bound_1m"] = (json.loads(manifest.read_text()).get("bound_1m", "Not reported")
                               if manifest.is_file() else "Manifest unavailable; 1M not assessed")
            rec["gate"] = {"recall": RECALL_GATE, "flop_reduction": FLOP_GATE}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(rec["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
