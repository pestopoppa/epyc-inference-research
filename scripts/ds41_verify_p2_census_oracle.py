#!/usr/bin/env python3
"""DS41-VERIFY-1-CENSUS-ORACLE-1 (P2): offline byte-weighted verify-route census + retrospective optimal-depth oracle.

Inputs: the RT-10 DS41-Flash routing-trace manifest (data/c26-campaign-20261130/RT10-DS41F-TRACE-MANIFEST.json) and the
retained epyc.moe.routing_trace.v1 shard binaries it pins by sha256. No model is loaded (non-inference).

Census (40 routed layers, 0 hash-routed: DeepSeek V4.1 has NO hash-routed layers, deepseek41.cpp:L109-111):
  for every decode position t and verify depth d in 0..D_MAX, the verify step covers rows t..t+d; per layer l the
  unique routed experts U_l = |union_j experts_l(j)|; active bytes = sum_l U_l * B_l, with B_l the per-expert
  gate+up+down bytes of layer l (MXFP4 GGUF: 3 * 2406481920 / 384 = 18,800,640 B, uniform across all 40 layers).
  Reported per d: unique experts/step, active bytes/step, layer-wise mean-unique distribution and byte share.

Cost model (byte-weighted, explicit d=0 sunk draft latency):
  cycle cost = c_base + c_expert * active_bytes / ref_bytes + c_draft * d + (c_sunk if d == 0)
  with ref_bytes = full single-token footprint sum_l K_l * B_l. tokens = 1 + leading run of acc==1 on rows t+1..t+d.
  Renewal rate = total tokens / total cost.

Oracle: retrospective optimal depth path over d=0..4 (Dinkelbach + DP, exact max renewal rate).
Held-out gate (leave-one-window-out): static best depth is chosen on the training windows and scored on the held-out
window; the oracle is scored on the held-out window. Gain = oracle / static_best - 1 (also vs a fixed depth). Because
the oracle is an upper bound for any causal predictor, a trained §7 predictor is only worth building if the pooled
held-out gain exceeds GATE (5%).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / "data/c26-campaign-20261130/RT10-DS41F-TRACE-MANIFEST.json"
DEFAULT_OUT = REPO / "data/ds41-verify-20261204/p2_census_oracle.json"
DEFAULT_SEARCH_ROOTS = (REPO / "data/ds41-verify-20261204/traces", REPO / "data/c26-campaign-20261130/rt10-traces",
                        Path("/mnt/raid0/llm/tmp"))
ROW_DTYPE = np.dtype([("sample_id", "<u4"), ("pos", "<u4"), ("step", "<u4"),
                      ("spec_block", "<u2"), ("phase", "u1"), ("acc", "u1")])
DECODE = 1
D_MAX = 4
N_LAYERS = 40
N_HASH_LAYERS = 0  # deepseek41.cpp:L109-111 -- no hash-routed layers in DeepSeek V4.1
# GGUF DeepSeek-V4.1-Flash-1017-MXFP4: ffn_{gate,up,down}_exps each 2406481920 B over 384 experts, every layer.
EXPS_TENSOR_BYTES = 2406481920
N_EXPERTS = 384
EXPERT_BYTES = 3 * EXPS_TENSOR_BYTES // N_EXPERTS  # 18,800,640
GATE = 0.05
DEFAULT_FIXED_DEPTH = 1


@dataclass(frozen=True)
class CostModel:
    c_base: float = 1.0
    c_expert: float = 1.0
    c_draft: float = 0.15
    c_sunk: float = 0.10  # explicit d=0 sunk draft latency


class Window:
    """One decode window: routes [T, L, K] (-1 pad) and acceptance labels [T]."""

    def __init__(self, ids: np.ndarray, acc: np.ndarray):
        self.ids = np.asarray(ids)
        self.acc = np.asarray(acc, dtype=bool)
        self.T, self.L = int(self.ids.shape[0]), int(self.ids.shape[1])
        self.sets = [[frozenset(int(e) for e in self.ids[t, li] if e >= 0) for li in range(self.L)]
                     for t in range(self.T)]

    def unique_per_layer(self, t: int, d: int) -> list[int]:
        return [len(frozenset().union(*(self.sets[j][li] for j in range(t, t + d + 1)))) for li in range(self.L)]

    def n_accepted(self, t: int, d: int) -> int:
        n = 0
        for j in range(t + 1, t + 1 + d):
            if not self.acc[j]:
                break
            n += 1
        return n


def layer_bytes(n_layers: int = N_LAYERS, expert_bytes: int = EXPERT_BYTES) -> np.ndarray:
    return np.full(n_layers, float(expert_bytes))


def routed_layers(n_layers: int, n_hash: int = N_HASH_LAYERS) -> int:
    if not 0 <= n_hash <= n_layers:
        raise ValueError("n_hash out of range")
    return n_layers - n_hash


def active_bytes(uniq: list[int], lb: np.ndarray) -> float:
    return float(np.dot(np.asarray(uniq, dtype=float), lb))


# ------------------------------------------------------------------------------------------------ census
def _stats(x) -> dict:
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def census(windows, lb: np.ndarray, top_k: int, d_max: int = D_MAX, n_hash: int = N_HASH_LAYERS) -> dict:
    L = windows[0].L
    nr = routed_layers(L, n_hash)
    ref = float(top_k * lb.sum())
    out = {"n_layers": L, "n_hash_layers": n_hash, "n_routed_layers": nr, "top_k": top_k,
           "bytes_per_expert_per_layer": [float(b) for b in lb], "ref_single_token_bytes": ref, "by_depth": {}}
    for d in range(d_max + 1):
        uniq, byt, per_layer = [], [], []
        for w in windows:
            for t in range(w.T - d):
                u = w.unique_per_layer(t, d)
                per_layer.append(u)
                uniq.append(sum(u))
                byt.append(active_bytes(u, lb))
        if not per_layer:
            out["by_depth"][str(d)] = {"verify_steps": 0}
            continue
        pl = np.asarray(per_layer, dtype=float)
        mean_l = pl.mean(axis=0)
        lbytes = mean_l * lb
        out["by_depth"][str(d)] = {
            "verify_steps": len(uniq), "verify_width": d + 1,
            "unique_experts_per_step": _stats(uniq),
            "unique_experts_per_layer_per_step_mean": float(mean_l.mean()),
            "dedup_ratio_vs_no_sharing": float(np.mean(uniq) / (nr * top_k * (d + 1))),
            "active_bytes_per_step": _stats(byt),
            "active_bytes_per_step_over_ref": float(np.mean(byt) / ref),
            "layerwise_mean_unique": [round(float(v), 4) for v in mean_l],
            "layerwise_byte_share": [round(float(v), 6) for v in lbytes / lbytes.sum()],
            "layerwise_cv": float(mean_l.std() / mean_l.mean()) if mean_l.mean() else 0.0,
        }
    return out


# ------------------------------------------------------------------------------------------------ oracle
def cycle(w: Window, t: int, d: int, cm: CostModel, lb: np.ndarray, ref: float):
    d = min(d, w.T - 1 - t)
    a = w.n_accepted(t, d)
    cost = (cm.c_base + cm.c_expert * active_bytes(w.unique_per_layer(t, d), lb) / ref + cm.c_draft * d
            + (cm.c_sunk if d == 0 else 0.0))
    return 1 + a, cost, t + 1 + a, d


def _edges(windows, cm, lb, ref, d_max):
    return [[[cycle(w, t, d, cm, lb, ref) for d in range(min(d_max, w.T - 1 - t) + 1)] for t in range(w.T)]
            for w in windows]


def fixed_rate(windows, d: int, cm: CostModel, lb, ref) -> tuple[float, float]:
    tok = cost = 0.0
    for w in windows:
        t = 0
        while t < w.T:
            n, c, t, _ = cycle(w, t, d, cm, lb, ref)
            tok += n
            cost += c
    return tok, cost


def oracle(windows, cm: CostModel, lb, ref, d_max: int = D_MAX, iters: int = 100, edges=None) -> dict:
    """Exact max over depth paths of sum(tokens)/sum(cost) via Dinkelbach on a per-window DP."""
    edges = edges if edges is not None else _edges(windows, cm, lb, ref, d_max)
    lam, tok, cost, hist = 0.0, 0.0, 0.0, np.zeros(d_max + 1, dtype=int)
    for _ in range(iters):
        tok = cost = 0.0
        hist = np.zeros(d_max + 1, dtype=int)
        for e in edges:
            T = len(e)
            best = [0.0] * (T + 1)
            arg = [0] * (T + 1)
            for t in range(T - 1, -1, -1):
                vals = [n - lam * c + best[nt] for (n, c, nt, _) in e[t]]
                i = int(np.argmax(vals))
                best[t], arg[t] = vals[i], i
            t = 0
            while t < T:
                n, c, nt, d = e[t][arg[t]]
                tok, cost = tok + n, cost + c
                hist[d] += 1
                t = nt
        new = tok / cost
        if abs(new - lam) < 1e-12:
            break
        lam = new
    return {"rate": tok / cost, "tokens": tok, "cost": cost, "depth_hist": hist.tolist()}


def static_best(windows, cm, lb, ref, d_max: int = D_MAX) -> tuple[int, float]:
    rates = [(lambda tc: tc[0] / tc[1])(fixed_rate(windows, d, cm, lb, ref)) for d in range(d_max + 1)]
    d = int(np.argmax(rates))
    return d, rates[d]


def heldout_gate(windows, cm, lb, ref, d_max: int = D_MAX, fixed_depth: int = DEFAULT_FIXED_DEPTH,
                 gate: float = GATE) -> dict:
    """Leave-one-window-out: static best depth trained on the rest, oracle on the held-out window."""
    if len(windows) < 2:
        return {"status": "NOT_EVALUATED_NEED_2_WINDOWS", "gate": gate}
    folds, o_tok, o_cost, s_tok, s_cost, f_tok, f_cost = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for i, w in enumerate(windows):
        train = windows[:i] + windows[i + 1:]
        d_s, _ = static_best(train, cm, lb, ref, d_max)
        st, sc = fixed_rate([w], d_s, cm, lb, ref)
        ft, fc = fixed_rate([w], fixed_depth, cm, lb, ref)
        o = oracle([w], cm, lb, ref, d_max)
        folds.append({"heldout": i, "static_best_depth_train": d_s, "static_rate": st / sc, "fixed_rate": ft / fc,
                      "oracle_rate": o["rate"], "gain_vs_static": o["rate"] / (st / sc) - 1,
                      "gain_vs_fixed": o["rate"] / (ft / fc) - 1, "oracle_depth_hist": o["depth_hist"]})
        o_tok, o_cost, s_tok, s_cost = o_tok + o["tokens"], o_cost + o["cost"], s_tok + st, s_cost + sc
        f_tok, f_cost = f_tok + ft, f_cost + fc
    g_s = (o_tok / o_cost) / (s_tok / s_cost) - 1
    g_f = (o_tok / o_cost) / (f_tok / f_cost) - 1
    passed = bool(g_s > gate)
    return {"status": "EVALUATED", "gate": gate, "fixed_depth": fixed_depth, "folds": folds,
            "pooled_oracle_rate": o_tok / o_cost, "pooled_static_rate": s_tok / s_cost,
            "pooled_fixed_rate": f_tok / f_cost, "pooled_gain_vs_static_best": g_s, "pooled_gain_vs_fixed": g_f,
            "gate_pass": passed,
            "decision": ("GO: oracle headroom > 5% over held-out static best; trained §7 predictor may proceed"
                         if passed else
                         "NO-GO: oracle upper bound <= 5% over held-out static best; skip trained §7 predictor")}


def run_domain(windows, top_k: int, cm: CostModel = CostModel(), lb=None, d_max: int = D_MAX,
               fixed_depth: int = DEFAULT_FIXED_DEPTH) -> dict:
    lb = layer_bytes(windows[0].L) if lb is None else lb
    ref = float(top_k * lb.sum())
    fixed = {}
    for d in range(d_max + 1):
        tk, c = fixed_rate(windows, d, cm, lb, ref)
        fixed[str(d)] = tk / c
    d_s, r_s = static_best(windows, cm, lb, ref, d_max)
    orc = oracle(windows, cm, lb, ref, d_max)
    return {"census": census(windows, lb, top_k, d_max), "fixed_depth_rates": fixed,
            "static_best_depth_insample": d_s, "static_best_rate_insample": r_s, "oracle_insample": orc,
            "oracle_gain_vs_static_insample": orc["rate"] / r_s - 1,
            "heldout": heldout_gate(windows, cm, lb, ref, d_max, fixed_depth)}


# ------------------------------------------------------------------------------------------------ IO
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_windows(shard_dir: Path, manifest: dict) -> list:
    rows = np.fromfile(shard_dir / "routing_trace.rows.bin", dtype=ROW_DTYPE)
    nl, mk = len(manifest["layers"]), max(x["top_k"] for x in manifest["layers"])
    ids = np.fromfile(shard_dir / "routing_trace.ids.i16", dtype="<i2").reshape(rows.size, nl, mk)
    out = []
    dec = rows["phase"] == DECODE
    for sid in sorted(set(rows["sample_id"][dec].tolist())):
        idx = np.nonzero(dec & (rows["sample_id"] == sid))[0]
        idx = idx[np.argsort(rows["pos"][idx], kind="stable")]
        if idx.size >= 2:
            out.append(Window(ids[idx], rows["acc"][idx]))
    return out


def find_shards(entry: dict, roots) -> Path | None:
    want = entry["ids"]["sha256"]
    for root in map(Path, roots):
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dp, dns, fns in os.walk(root):
            if len(Path(dp).parts) - base >= 5:
                dns[:] = []
            if "routing_trace.json" in fns and "routing_trace.ids.i16" in fns:
                try:
                    m = json.loads((Path(dp) / "routing_trace.json").read_text())
                except (OSError, ValueError):
                    continue
                if m.get("ids", {}).get("sha256") == want:
                    return Path(dp)
    return None


def canonical_sha(doc: dict) -> str:
    s = json.dumps({k: v for k, v in doc.items() if k != "content_sha256"}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--trace-dir", action="append", default=[], help="domain=DIR (overrides search)")
    ap.add_argument("--search-root", action="append", type=Path, default=None)
    ap.add_argument("--fixed-depth", type=int, default=DEFAULT_FIXED_DEPTH)
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text())
    cm = CostModel()
    explicit = dict(x.split("=", 1) for x in a.trace_dir)
    roots = a.search_root or list(DEFAULT_SEARCH_ROOTS)
    n_layers = int(man.get("n_layers", N_LAYERS))
    doc = {"task_id": "DS41-VERIFY-1-CENSUS-ORACLE-1", "phase": "P2", "date": "2026-12-04",
           "kind": "offline_byte_weighted_verify_census_and_optimal_depth_oracle", "model": man.get("model"),
           "manifest": str(a.manifest), "manifest_sha256": sha256_file(a.manifest),
           "n_layers": n_layers, "n_hash_layers": N_HASH_LAYERS, "n_routed_layers": routed_layers(n_layers),
           "hash_layer_source": "deepseek41.cpp:L109-111 (DeepSeek V4.1 has no hash-routed layers)",
           "byte_weighting": {"expert_bytes_per_layer": EXPERT_BYTES, "uniform_across_layers": True,
                              "source": "GGUF blk.*.ffn_{gate,up,down}_exps MXFP4 = 3 x 2406481920 B / 384 experts"},
           "cost_model": cm.__dict__, "d_max": D_MAX, "fixed_depth": a.fixed_depth, "gate": GATE,
           "oracle": "retrospective optimal-depth path over d=0..4 (Dinkelbach + DP), explicit d=0 sunk latency",
           "domains": {}}
    status = "OK"
    for dom in ("prose", "code"):
        ent = man[f"{dom}_manifest"]
        rec = {"ids_sha256_expected": ent["ids"]["sha256"], "rows_sha256_expected": ent["rows_sha256"]}
        d = Path(explicit[dom]) if dom in explicit else find_shards(ent, roots)
        if d is None or not (d / "routing_trace.ids.i16").exists():
            rec.update(status="BLOCKED_TRACE_BINARIES_NOT_RETAINED",
                       searched_roots=[str(r) for r in ([explicit[dom]] if dom in explicit else roots)])
            status = "BLOCKED_TRACE_BINARIES_NOT_RETAINED"
            doc["domains"][dom] = rec
            continue
        ids_sha, rows_sha = sha256_file(d / "routing_trace.ids.i16"), sha256_file(d / "routing_trace.rows.bin")
        rec.update(trace_dir=str(d), ids_sha256=ids_sha, rows_sha256=rows_sha)
        if ids_sha != ent["ids"]["sha256"] or rows_sha != ent["rows_sha256"]:
            rec["status"] = status = "BLOCKED_SHA256_MISMATCH"
            doc["domains"][dom] = rec
            continue
        wins = load_windows(d, ent)
        if not wins or not any(w.acc.any() for w in wins):
            rec["status"] = "BLOCKED_NO_ACCEPTANCE_LABELS"
            status = rec["status"] if status == "OK" else status
            doc["domains"][dom] = rec
            continue
        rec.update(run_domain(wins, int(ent["layers"][0]["top_k"]), cm, fixed_depth=a.fixed_depth), status="OK",
                   decode_windows=len(wins), decode_rows=int(sum(w.T for w in wins)))
        doc["domains"][dom] = rec
    doc["status"] = status
    ok = [v["heldout"] for v in doc["domains"].values() if v.get("status") == "OK"]
    if ok and all(h.get("status") == "EVALUATED" for h in ok):
        doc["gate_result"] = {"gate_pass": all(h["gate_pass"] for h in ok),
                              "pooled_gain_vs_static_best": {k: v["heldout"]["pooled_gain_vs_static_best"]
                                                             for k, v in doc["domains"].items()
                                                             if v.get("status") == "OK"}}
    else:
        doc["gate_result"] = {"gate_pass": None, "status": "NOT_EVALUATED",
                              "note": "Gate cannot be evaluated without the RT-10 shard binaries; the trained §7 "
                                      "predictor stays blocked until this gate passes. Re-run with "
                                      "--trace-dir prose=DIR --trace-dir code=DIR once retained."}
    doc["content_sha256"] = canonical_sha(doc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": status, "gate_result": doc["gate_result"], "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
