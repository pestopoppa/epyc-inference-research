#!/usr/bin/env python3
"""QSA-PHASE-RESIDUE-AND-HEAD-PROBE-1 offline analysis + live-probe harness.

Subcommands: analyze (real qsa_gvr_score_dumps), plan (needle-offset probe plan),
compare (LLAMA_DSV41_CAND_COMPACT=1 vs 0 recall comparator).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

R = 4  # QSA compress ratio


def chi_square_uniform(counts: np.ndarray) -> dict:
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum()
    k = len(counts)
    exp = n / k
    chi2 = float(((counts - exp) ** 2 / exp).sum()) if n else 0.0
    crit = {4: 7.814728, 8: 14.067140}.get(k)  # df=k-1, p=0.05
    return {"n": int(n), "chi2": round(chi2, 6), "df": k - 1, "crit_p05": crit,
            "reject_uniform": bool(crit is not None and chi2 > crit)}


def residue_hist(idx: np.ndarray, mod: int) -> np.ndarray:
    return np.bincount(np.asarray(idx).ravel() % mod, minlength=mod)


def block_constant_fraction(scores: np.ndarray, r: int = R) -> float:
    """Fraction of aligned r-token groups with identical finite scores."""
    n = scores.shape[-1] // r * r
    g = scores[..., :n].reshape(*scores.shape[:-1], n // r, r)
    fin = np.isfinite(g).all(-1)
    same = (g == g[..., :1]).all(-1) & fin
    return float(same.sum() / max(fin.sum(), 1))


def recurrence(sel: np.ndarray, S: int, mod: int = R) -> dict:
    """r vs r+S: Jaccard of selected sets and cosine of residue histograms."""
    jac, cos = [], []
    for r in range(0, sel.shape[0] - S, max(1, (sel.shape[0] - S) // 64)):
        a, b = set(sel[r].tolist()), set(sel[r + S].tolist())
        jac.append(len(a & b) / len(a | b))
        ha, hb = residue_hist(sel[r], mod).astype(float), residue_hist(sel[r + S], mod).astype(float)
        cos.append(float(ha @ hb / (np.linalg.norm(ha) * np.linalg.norm(hb))))
    return {"S": S, "mean_jaccard": round(float(np.mean(jac)), 6), "mean_hist_cos": round(float(np.mean(cos)), 6)}


def head_mass(q: np.ndarray, k: np.ndarray, sel_blocks: list[np.ndarray], pos: np.ndarray) -> np.ndarray:
    """q (rows,H,D), k (nb,D). Returns per-head mean mass of sel_blocks under causal softmax.
    pos = absolute token position of each row. Output shape (H,)."""
    rows, H, D = q.shape
    nb = k.shape[0]
    logits = np.einsum("rhd,jd->rhj", q, k) / np.sqrt(D)
    valid = (np.arange(nb)[None, :] <= (pos[:, None] // R))
    logits = np.where(valid[:, None, :], logits, -np.inf)
    logits -= logits.max(-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(-1, keepdims=True)
    out = np.zeros((rows, H))
    for i in range(rows):
        out[i] = p[i][:, sel_blocks[i]].sum(-1)
    return out.mean(0)


def select_controls(topk_tok: np.ndarray, pos: np.ndarray, nb: int, rng: np.random.Generator):
    """Return captured / random / recency block selections with the same block budget."""
    cap, rnd, rec = [], [], []
    for i in range(topk_tok.shape[0]):
        valid = int(pos[i] // R) + 1
        c = np.unique(topk_tok[i] // R)
        c = c[c < valid]
        m = len(c)
        cap.append(c)
        rnd.append(rng.choice(valid, size=min(m, valid), replace=False))
        rec.append(np.arange(max(0, valid - m), valid))
    return cap, rnd, rec


def load_layer_step(d: Path, layer: int, step: int, c: int):
    topk = np.fromfile(next(d.glob(f"indexer_top_k-{layer}_step{step:03d}_*c2051.bin")), dtype=np.int32).reshape(-1, 2051)
    topk_name = next(d.glob(f"indexer_top_k-{layer} (view)_step{step:03d}_*c2051.bin"), None) if step % 2 else None
    if topk_name is not None:
        topk = np.fromfile(topk_name, dtype=np.int32).reshape(-1, 2051)
    sc = np.fromfile(next(d.glob(f"indexer_score_tokens-{layer}_step{step:03d}_r2048_c{c}.bin")), dtype=np.float32).reshape(2048, c)
    return topk, sc


def analyze_dir(d: Path, layers, steps, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    res = {"dir": d.name, "phase": [], "head": [], "recurrence": []}
    agg = np.zeros(R)
    for layer in layers:
        for step in steps:
            c = 4096 + 2048 * step
            try:
                topk, sc = load_layer_step(d, layer, step, c)
            except StopIteration:
                continue
            pos = c - 2048 + np.arange(2048)
            sel = topk[:, 3:]
            valid_tok = pos + 1
            sat = valid_tok > 2048  # rows where top-k is a real choice (not saturated)
            h = residue_hist(sel[sat], R)
            agg += h
            ph = chi_square_uniform(h)
            res["phase"].append({"layer": layer, "step": step, "rows_nonsat": int(sat.sum()),
                                 "hist_mod4": h.tolist(), "chi2": ph["chi2"], "reject": ph["reject_uniform"],
                                 "score_block_const_frac": round(block_constant_fraction(sc[sat]), 6)})
            if step == 0 and layer == layers[0]:
                for S in (1, 4, 8):
                    res["recurrence"].append(recurrence(sel[sat], S))
            # head recall
            try:
                kf = next(d.glob(f"indexer_k-{layer}_step{step:03d}_*.bin"))
                qf = next(d.glob(f"indexer_q-{layer} (reshaped)_step{step:03d}_*.bin"), None) or next(d.glob(f"indexer_q-{layer}_step{step:03d}_*.bin"))
            except StopIteration:
                continue
            k = np.fromfile(kf, dtype=np.float32).reshape(-1, 128)
            q = np.fromfile(qf, dtype=np.float32).reshape(2048, 4, 128)
            if k.shape[0] * R < c:
                continue
            idx = np.where(sat)[0][::16]
            cap, rnd, rec = select_controls(sel[idx], pos[idx], k.shape[0], rng)
            m = {n: head_mass(q[idx], k, s, pos[idx]) for n, s in (("captured", cap), ("random", rnd), ("recency", rec))}
            res["head"].append({"layer": layer, "step": step, "rows": len(idx),
                                **{f"R_head_{n}": [round(float(x), 6) for x in v] for n, v in m.items()}})
    res["phase_aggregate"] = {"hist_mod4": agg.astype(int).tolist(), **chi_square_uniform(agg)}
    return res


def plan_probe(model: str, ctx: int, n_offsets: int | None = None) -> dict:
    mod = 8 if model == "dsv41" else 4
    n = n_offsets or mod
    base = ctx // 2
    base -= base % mod
    cases = [{"residue": r, "needle_pos": base + r, "pad_in_sequence": model != "dsv41"} for r in range(n)]
    return {"model": model, "mod": mod, "ctx": ctx, "cases": cases,
            "env_matrix": {"LLAMA_DSV41_CAND_COMPACT": [0, 1]} if model == "dsv41" else {}}


def compare_compact(res0: dict, res1: dict) -> dict:
    """res*: {residue: [hit,...]}. Returns per-residue recall and Delta_mod gap."""
    def rec(d):
        return {int(k): float(np.mean(v)) for k, v in d.items()}
    r0, r1 = rec(res0), rec(res1)
    out = {"recall_compact0": r0, "recall_compact1": r1}
    for name, r in (("compact0", r0), ("compact1", r1)):
        out[f"delta_{name}"] = round(max(r.values()) - min(r.values()), 6) if r else None
    out["delta_compact1_minus_0"] = {k: round(r1[k] - r0[k], 6) for k in r0 if k in r1}
    return out


def round_floats(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: round_floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [round_floats(v) for v in o]
    return o


def pii_clean(text: str) -> bool:
    return re.search(r"\d{12,19}", text) is None


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--dumps", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--layers", type=int, nargs="*", default=[3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
    a.add_argument("--steps", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5, 6, 7])
    p = sub.add_parser("plan")
    p.add_argument("--model", choices=["qwen4", "dsv41"], required=True)
    p.add_argument("--ctx", type=int, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--compact0", type=Path, required=True)
    c.add_argument("--compact1", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        out = {"ctx_dirs": {}}
        for name in ("ctx32k", "ctx256k"):
            out["ctx_dirs"][name] = analyze_dir(args.dumps / name, args.layers, args.steps)
        a32 = {f.name: f.stat().st_size for f in (args.dumps / "ctx32k").glob("*.bin")}
        same = all(np.array_equal(np.fromfile(args.dumps / "ctx32k" / n, dtype=np.uint8),
                                  np.fromfile(args.dumps / "ctx256k" / n, dtype=np.uint8))
                   for n in sorted(a32)[:: max(1, len(a32) // 12)])
        out["ctx32k_vs_ctx256k_sampled_files_identical"] = bool(same)
        out["inf77_captures_found"] = False
        text = json.dumps(round_floats(out), indent=1)
        assert pii_clean(text)
        args.out.write_text(text)
    elif args.cmd == "plan":
        print(json.dumps(plan_probe(args.model, args.ctx), indent=1))
    else:
        print(json.dumps(compare_compact(json.loads(args.compact0.read_text()), json.loads(args.compact1.read_text())), indent=1))


if __name__ == "__main__":
    main()
