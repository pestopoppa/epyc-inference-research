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
import re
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
        self.acc = np.asarray(acc)
        if not np.isin(self.acc, [0, 1, 255]).all():
            raise ValueError("invalid acceptance label")
        self.T, self.L = int(self.ids.shape[0]), int(self.ids.shape[1])
        self.sets = [[frozenset(int(e) for e in self.ids[t, li] if e >= 0) for li in range(self.L)]
                     for t in range(self.T)]

    def unique_per_layer(self, t: int, d: int) -> list[int]:
        return [len(frozenset().union(*(self.sets[j][li] for j in range(t, t + d + 1)))) for li in range(self.L)]

    def n_accepted(self, t: int, d: int) -> int:
        n = 0
        for j in range(t + 1, t + 1 + d):
            if self.acc[j] == 255:
                raise ValueError("unknown acceptance label")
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



def route_ledger(domains):
    """Count distinct expert objects per layer and verify window; static frequency-ranked residency."""
    result = {"n_hash_layers": 0, "expert_bytes": EXPERT_BYTES, "domains": {},
              "ddr5_concurrent_cost_fit": {"status": "UNMEASURED", "residual": None,
                                           "reason": "Routing traces contain no concurrent DDR5 timings."}}
    for domain, windows in domains.items():
        by_depth = {}
        for d in range(8):
            counts = np.zeros((windows[0].L, N_EXPERTS), dtype=np.int64)
            occupancy = np.zeros(d + 2, dtype=np.int64)
            steps = 0
            for w in windows:
                for t in range(w.T - d):
                    steps += 1
                    for li in range(w.L):
                        freq = np.zeros(N_EXPERTS, dtype=np.int64)
                        for j in range(t, t + d + 1):
                            for expert in w.sets[j][li]:
                                freq[expert] += 1
                        counts[li] += freq > 0
                        occupancy += np.bincount(freq[freq > 0], minlength=d + 2)
            ranked = np.sort(counts, axis=1)[:, ::-1]
            totals = counts.sum(axis=1)
            curves = [([float(x / total) for x in np.cumsum(row)] if total else [0.0] * N_EXPERTS)
                      for row, total in zip(ranked, totals)]
            ranked_global = np.sort(counts.ravel())[::-1]
            total = int(ranked_global.sum())
            residency = {}
            for budget in (4, 8, 12, 16, 20, 24):
                slots = budget * (1 << 30) // EXPERT_BYTES
                hits = int(ranked_global[:slots].sum())
                rate = hits / total if total else 0.0
                residency[str(budget)] = {"expert_slots": slots, "object_hit_rate": rate,
                                          "byte_weighted_hit_rate": rate}
            by_depth[str(d)] = {"verify_width": d + 1, "verify_steps": steps,
                                "layer_mean_union": [float(x / steps) if steps else 0.0 for x in totals],
                                "layer_union_curve_fraction_by_rank": curves,
                                "occupancy_histogram": {str(i): int(occupancy[i]) for i in range(1, d + 2)},
                                "residency_by_gib": residency}
        result["domains"][domain] = by_depth
    result["curve_definition"] = "Per layer, cumulative fraction of verify-window expert unions captured by top r experts ranked on the same trace; r=1..384."
    result["residency_definition"] = "In-sample static global frequency ranking of layer/expert objects; uniform bytes make byte and object request hit rates equal."
    return result


# ------------------------------------------------------------------------------------------------ DDR5 C(d) + alpha sweep
DEFAULT_HW = REPO / "data/c26-campaign-20261130/DS41-VERIFY-3-HYBRID-STATIC-SCORER.json"
DEFAULT_CALIB = REPO / "data/ds41-verify-20261204/p6_conf1_calib_report.json"
DEFAULT_SWEEP = REPO / "data/ds41-verify-20261204/p6_cpu_calib_receipt.json"
ALPHAS = (0.3, 0.5, 0.7, 0.75, 0.85, 1.0)
N_SEEDS = 8
SEED0 = 20261204
FIT_GATE = 0.05
LEDGER_DEPTHS = 8
DRAFT_FRAC = 0.15  # assumed DSpark per-draft-token cost as a fraction of the measured no-spec step (not measured)


@dataclass(frozen=True)
class DDR5Model:
    """Concurrent-contention DDR5 expert-stream model: each unique (layer, expert) object is streamed once per verify
    step at effective bandwidth bw*max(contention, min_fraction); compute amortises sublinearly in its token occupancy
    (cpu_us(n) = cpu_us(1) * n**exponent, DS41-VERIFY-3 sublinear_cpu_scaling)."""
    ddr5_bw_gb_s: float = 500.0
    contention_factor: float = 1.0
    min_ddr5_fraction: float = 0.05
    token_exponent: float = 0.2
    expert_bytes: int = EXPERT_BYTES

    @property
    def bw_eff(self) -> float:
        return self.ddr5_bw_gb_s * 1e3 * max(self.contention_factor, self.min_ddr5_fraction)  # bytes/us

    def expert_us(self, occ: np.ndarray) -> float:
        occ = np.asarray(occ, dtype=float)
        return float((self.expert_bytes / self.bw_eff) * np.power(occ[occ > 0], self.token_exponent).sum())


def load_hw(path: Path | None, overrides: dict) -> tuple[DDR5Model, dict]:
    kw, prov = {}, {"source": None}
    if path is not None and Path(path).exists():
        doc = json.loads(Path(path).read_text())
        rep = doc.get("replay", doc)
        hm = rep.get("hardware_model", {})
        kw = {"ddr5_bw_gb_s": float(hm["ddr5_bw_gb_s"]), "contention_factor": float(hm["ddr5_contention_factor"]),
              "min_ddr5_fraction": float(hm["min_ddr5_fraction"]), "token_exponent": float(hm["cpu_token_exponent"]),
              "expert_bytes": int(rep.get("expert_bytes", EXPERT_BYTES))}
        tp = doc.get("trace_provenance", {})
        prov = {"source": str(path), "task_id": doc.get("task_id"), "trace_source_kind": tp.get("trace_source_kind"),
                "sha256": sha256_file(Path(path)),
                "honesty_note": ("DS41-VERIFY-3 hardware_model values are configured replay parameters of a "
                                 "calibrated-synthetic scorer (ddr5_contention_factor=1.0, i.e. no contention "
                                 "measured), not wall-clock DDR5/PCIe measurements; C(d) here is therefore a "
                                 "model-consistent fit, not a hardware-timing fit.")}
        sub = rep.get("sublinear_cpu_scaling")
        if sub:
            m = DDR5Model(**kw)
            pred = [m.expert_us(np.array([r["tokens"]])) for r in sub]
            prov["sublinear_table_max_rel_err"] = float(max(abs(p - r["cpu_us"]) / r["cpu_us"]
                                                            for p, r in zip(pred, sub)))
    kw.update({k: v for k, v in overrides.items() if v is not None})
    if overrides and any(v is not None for v in overrides.values()):
        prov["cli_overrides"] = {k: v for k, v in overrides.items() if v is not None}
    return DDR5Model(**kw), prov


def load_alpha(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {"status": "MISSING", "base_rate": None}
    doc = json.loads(Path(path).read_text())
    c = doc["conf1"]
    v = doc.get("validation", {})
    return {"status": c.get("status"), "base_rate": float(c["base_rate"]), "n_rounds": int(c["n_rounds"]),
            "n_censored": int(v.get("n_censored", 0)), "depth": v.get("depth"), "source": str(path),
            "sha256": sha256_file(Path(path))}


def load_nospec(path: Path | None, ctx: str = "d1k") -> dict:
    if path is None or not Path(path).exists():
        return {"status": "MISSING"}
    sw = json.loads(Path(path).read_text())["sweep"]
    ns = sw[ctx]["nospec"]
    out = {"status": "OK", "ctx": ctx, "nospec_tok_s": float(ns["mean"]), "cv": float(ns["cv"]),
           "cv_ok": bool(ns["cv_ok"]), "step_us": 1e6 / float(ns["mean"]), "source": str(path),
           "spec_depth_arms_draft_n": {k: int(v.get("draft_n", 0)) for k, v in sw[ctx].items()}}
    if all(n == 0 for k, n in out["spec_depth_arms_draft_n"].items() if k != "nospec"):
        out["caveat"] = ("p6 d0..d4 arms report draft_n=0 (no draft tokens issued), so no measured per-depth verify "
                         "cost exists; only the no-spec step time is used, as the absolute anchor.")
    return out


def occupancy(w: Window, t: int, d: int, li: int) -> np.ndarray:
    freq = np.zeros(N_EXPERTS, dtype=np.int64)
    for j in range(t, min(t + d + 1, w.T)):
        for e in w.sets[j][li]:
            freq[e] += 1
    return freq


def step_table(windows, hw: DDR5Model, d_max: int) -> list:
    """Per window: arr[t, d] = (reference expert_us, unique bytes, total routed slots) for verify rows t..t+d."""
    out = []
    for w in windows:
        arr = np.full((w.T, d_max + 1, 3), np.nan)
        for t in range(w.T):
            for d in range(min(d_max, w.T - 1 - t) + 1):
                us = ub = sl = 0.0
                for li in range(w.L):
                    f = occupancy(w, t, d, li)
                    us += hw.expert_us(f)
                    ub += float((f > 0).sum()) * hw.expert_bytes
                    sl += float(f.sum())
                arr[t, d] = (us, ub, sl)
        out.append(arr)
    return out


def fit_cost(tables, hw: DDR5Model, d_max: int, gate: float = FIT_GATE) -> dict:
    """Fit compact C(d) forms over census unique-byte curves against the per-step reference DDR5 model."""
    rows = [(d, *tb[t, d]) for tb in tables for t in range(tb.shape[0]) for d in range(d_max + 1)
            if not np.isnan(tb[t, d, 0])]
    D = np.array([r[0] for r in rows], dtype=float)
    y, ub, sl = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    x = ub / hw.bw_eff
    occ = sl / (ub / hw.expert_bytes)
    fits = {}
    A = np.c_[np.ones_like(x), x]
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    fits["linear_bytes"] = {"form": "C = a + b * U_bytes / BW_eff", "a_us": float(a), "b": float(b),
                            "pred": a + b * x}
    lb_, g = np.linalg.lstsq(np.c_[np.ones_like(occ), np.log(occ)], np.log(y / x), rcond=None)[0]
    fits["bytes_x_occupancy_power"] = {"form": "C = k * U_bytes / BW_eff * mean_occupancy**gamma",
                                       "k": float(np.exp(lb_)), "gamma": float(g),
                                       "pred": np.exp(lb_) * x * occ ** g}
    out = {"n_steps": int(y.size), "depths": list(range(d_max + 1)), "gate_abs_rel_residual": gate, "fits": {}}
    for name, f in fits.items():
        rel = (f.pop("pred") - y) / y
        per_d = {str(d): {"n": int((D == d).sum()), "mean_rel": float(rel[D == d].mean()),
                          "max_abs_rel": float(np.abs(rel[D == d]).max()),
                          "C_mean_us": float(y[D == d].mean())} for d in range(d_max + 1) if (D == d).any()}
        f.update(rms_rel=float(np.sqrt(np.mean(rel ** 2))), p95_abs_rel=float(np.percentile(np.abs(rel), 95)),
                 max_abs_rel=float(np.abs(rel).max()), per_depth=per_d,
                 within_gate=bool(np.abs(rel).max() < gate))
        out["fits"][name] = f
    best = min(out["fits"], key=lambda k: out["fits"][k]["max_abs_rel"])
    out["selected"] = best
    out["verified_lt_5pct"] = out["fits"][best]["within_gate"]
    out["C_d_mean_us"] = {str(d): float(y[D == d].mean()) for d in range(d_max + 1) if (D == d).any()}
    return out


def draw_labels(T: int, alpha: float, rng) -> np.ndarray:
    if alpha >= 1.0:
        return np.ones(T, dtype=np.uint8)
    return (rng.random(T) < alpha).astype(np.uint8)


def n_acc(acc: np.ndarray, t: int, d: int) -> int:
    n = 0
    for j in range(t + 1, t + 1 + d):
        if not acc[j]:
            break
        n += 1
    return n


def time_edges(tb: np.ndarray, acc: np.ndarray, base_us: float, draft_us: float, d_max: int) -> list:
    T = tb.shape[0]
    e = []
    for t in range(T):
        row = []
        for d in range(min(d_max, T - 1 - t) + 1):
            a = n_acc(acc, t, d)
            row.append((1 + a, base_us + tb[t, d, 0] + draft_us * d, t + 1 + a, d))
        e.append(row)
    return e


def walk(edges, policy) -> tuple[float, float]:
    tok = cost = 0.0
    for wi, e in enumerate(edges):
        t = 0
        while t < len(e):
            row = e[t]
            n, c, t, _ = row[min(policy(wi, t), len(row) - 1)]
            tok, cost = tok + n, cost + c
    return tok, cost


def zone(meta, wi: int, t: int, T: int) -> str:
    return f"{meta[wi]}|{'early' if t < T // 2 else 'late'}"


def fit_static_z(edges, meta, d_max: int) -> tuple[dict, int]:
    """Context-conditioned static C(d,z): z = (domain, early/late half of decode window); coordinate ascent."""
    Ts = [len(e) for e in edges]
    zs = sorted({zone(meta, wi, t, Ts[wi]) for wi in range(len(edges)) for t in range(Ts[wi])})
    rates = [(lambda tc: tc[0] / tc[1])(walk(edges, lambda wi, t, d=d: d)) for d in range(d_max + 1)]
    g = int(np.argmax(rates))
    pol = {z: g for z in zs}
    for _ in range(3):
        for z in zs:
            best = (-1.0, pol[z])
            for d in range(d_max + 1):
                trial = dict(pol, **{z: d})
                tk, c = walk(edges, lambda wi, t, p=trial: p.get(zone(meta, wi, t, Ts[wi]), g))
                if tk / c > best[0] + 1e-12:
                    best = (tk / c, d)
            pol[z] = best[1]
    return pol, g


def routing_oracle_policy(tb: np.ndarray, alpha: float, base_us: float, draft_us: float, d_max: int,
                          iters: int = 60) -> tuple[list, float]:
    """Non-clairvoyant-in-acceptance oracle: knows the window's true future routing costs, but only the acceptance
    law (iid Bernoulli(alpha)). Dinkelbach on E[tokens]/E[cost] with exact expected-value DP: upper bound for any
    learned routing predictor at this alpha."""
    T = tb.shape[0]

    def pa(d):  # P(a = k), k = 0..d
        p = [(alpha ** k) * (1 - alpha) for k in range(d)] + [alpha ** d]
        return np.array(p)

    lam, pol = 0.0, [0] * T
    for _ in range(iters):
        V = np.zeros(T + 2)
        for t in range(T - 1, -1, -1):
            best, arg = -np.inf, 0
            for d in range(min(d_max, T - 1 - t) + 1):
                p = pa(d)
                k = np.arange(d + 1)
                val = float((p * (1 + k - lam * (base_us + tb[t, d, 0] + draft_us * d) + V[np.minimum(t + 1 + k, T)]))
                            .sum())
                if val > best + 1e-12:
                    best, arg = val, d
            V[t], pol[t] = best, arg
        prob, et, ec = np.zeros(T + 1), 0.0, 0.0
        prob[0] = 1.0
        for t in range(T):
            if prob[t] == 0:
                continue
            d = pol[t]
            p = pa(d)
            for k in range(d + 1):
                et += prob[t] * p[k] * (1 + k)
                prob[min(t + 1 + k, T)] += prob[t] * p[k]
            ec += prob[t] * (base_us + tb[t, d, 0] + draft_us * d)
        new = et / ec
        if abs(new - lam) < 1e-15:
            break
        lam = new
    return pol, lam


def alpha_sweep(tables, meta, base_us: float, draft_us: float, alphas=ALPHAS, n_seeds: int = N_SEEDS,
                d_max: int = D_MAX, gate: float = GATE, seed0: int = SEED0) -> dict:
    """Leave-one-window-out held-out evaluation per alpha, pooled over seeds and folds."""
    res = {}
    for alpha in alphas:
        seeds = 1 if alpha >= 1.0 else n_seeds
        acc = {k: 0.0 for k in ("o_t", "o_c", "r_t", "r_c", "z_t", "z_c", "g_t", "g_c", "n_t", "n_c")}
        per_seed, zpols = [], []
        rpol = {wi: routing_oracle_policy(tb, alpha, base_us, draft_us, d_max)[0] for wi, tb in enumerate(tables)}
        for s in range(seeds):
            rng = np.random.default_rng(seed0 + s)
            labels = [draw_labels(tb.shape[0], alpha, rng) for tb in tables]
            E = [time_edges(tb, lab, base_us, draft_us, d_max) for tb, lab in zip(tables, labels)]
            sd = {k: 0.0 for k in acc}
            for i in range(len(E)):
                tr = E[:i] + E[i + 1:]
                trm = meta[:i] + meta[i + 1:]
                pol, g = fit_static_z(tr, trm, d_max)
                zpols.append(pol)
                held = [E[i]]
                T = len(E[i])
                o = oracle(None, None, None, None, d_max, edges=held)
                vals = {"o": (o["tokens"], o["cost"]),
                        "r": walk(held, lambda wi, t: rpol[i][t]),
                        "z": walk(held, lambda wi, t: pol.get(zone([meta[i]], 0, t, T), g)),
                        "g": walk(held, lambda wi, t: g),
                        "n": walk(held, lambda wi, t: 0)}
                for k, (tk, c) in vals.items():
                    sd[k + "_t"] += tk
                    sd[k + "_c"] += c
            for k in acc:
                acc[k] += sd[k]
            per_seed.append({"seed": seed0 + s,
                             "oracle_gain_vs_static_z": (sd["o_t"] / sd["o_c"]) / (sd["z_t"] / sd["z_c"]) - 1,
                             "routing_oracle_gain_vs_static_z":
                                 (sd["r_t"] / sd["r_c"]) / (sd["z_t"] / sd["z_c"]) - 1})
        rate = {k: acc[k + "_t"] / acc[k + "_c"] * 1e6 for k in ("o", "r", "z", "g", "n")}  # tokens/s
        rg = [p["routing_oracle_gain_vs_static_z"] for p in per_seed]
        res[f"{alpha:g}"] = {
            "alpha": alpha, "seeds": seeds,
            "label_kind": "deterministic_all_accept_envelope" if alpha >= 1.0 else "iid_bernoulli_geometric_runs",
            "heldout_rate_tok_s": {"clairvoyant_oracle": rate["o"], "routing_oracle": rate["r"],
                                   "static_C_d_z": rate["z"], "static_global_best_d": rate["g"],
                                   "true_no_spec_d0": rate["n"]},
            "clairvoyant_oracle_gain_vs_static_z": rate["o"] / rate["z"] - 1,
            "routing_oracle_gain_vs_static_z": rate["r"] / rate["z"] - 1,
            "routing_oracle_gain_seed_range": [float(min(rg)), float(max(rg))],
            "routing_oracle_gain_vs_best_static": rate["r"] / max(rate["z"], rate["g"]) - 1,
            "static_z_gain_vs_no_spec": rate["z"] / rate["n"] - 1,
            "static_z_gain_vs_global_static": rate["z"] / rate["g"] - 1,
            "static_z_policies_seen": sorted({json.dumps(p, sort_keys=True) for p in zpols}),
            "routing_gate_pass": bool(rate["r"] / rate["z"] - 1 > gate)}
    return res


def verdict(sweep: dict, primary: float, gate: float = GATE) -> dict:
    key = f"{primary:g}"
    p = sweep[key]
    any_pass = [k for k, v in sweep.items() if v["routing_gate_pass"]]
    go = bool(p["routing_gate_pass"])
    return {"gate": gate, "primary_alpha": primary,
            "primary_routing_oracle_gain_vs_static_z": p["routing_oracle_gain_vs_static_z"],
            "primary_clairvoyant_oracle_gain_vs_static_z": p["clairvoyant_oracle_gain_vs_static_z"],
            "primary_routing_oracle_gain_seed_range": p["routing_oracle_gain_seed_range"],
            "primary_routing_oracle_gain_vs_best_static": p["routing_oracle_gain_vs_best_static"],
            "alphas_passing_routing_gate": any_pass,
            "verdict": "GO" if go else "NO-GO",
            "decision": (("GO: held-out routing-aware oracle exceeds static C(d,z) by >5% at empirical alpha; a learned "
                          "routing predictor may proceed.") if go else
                         ("NO-GO: held-out routing-aware oracle (true future routing known) gains <=5% over static "
                          "C(d,z) at empirical alpha; learned routing predictors cannot clear the gate.")),
            "interpretation": ("clairvoyant_oracle gains under synthetic iid labels measure foresight of independent "
                               "coin flips, which no routing feature can predict; only routing_oracle gains are "
                               "attributable to routing and are used for the gate. alpha=1.0 is the deterministic "
                               "all-accept envelope where both oracles coincide."),
            "sample_caveat": ("pooled over few short decode windows; per-seed routing gains span the reported "
                              "seed range, so single seeds can exceed 5% while the pooled estimate does not.")}


# ------------------------------------------------------------------------------------------------ PII guard
PII_INT_LIMIT = 10 ** 11
_LONG_DIGITS = re.compile(r"\d{12,}")


def sanitize(obj, ndigits: int = 6):
    """Round floats (avoids 12+ digit mantissa runs) and refuse integers/floats >= 1e11."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) >= PII_INT_LIMIT:
            raise ValueError(f"PII guard: integer >= 1e11 ({len(str(abs(int(obj))))} digits)")
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if not np.isfinite(x):
            return None
        if abs(x) >= PII_INT_LIMIT:
            raise ValueError("PII guard: float >= 1e11")
        return round(x, ndigits)
    if isinstance(obj, dict):
        return {str(k): sanitize(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, ndigits) for v in obj]
    raise TypeError(f"unserialisable {type(obj)}")


def guarded_dumps(obj) -> str:
    """Serialise and refuse any 12-19 digit numeric run outside a sha256 hex digest."""
    text = json.dumps(sanitize(obj), indent=1, sort_keys=True) + "\n"
    for tok in re.findall(r'"(?:[^"\\]|\\.)*"|[-0-9.eE+]+', text):
        if tok.startswith('"') and _is_hex_digest(tok[1:-1]):
            continue
        if _LONG_DIGITS.search(tok):
            raise ValueError("PII guard: 12-19 digit numeric run in output")
    return text


def _is_hex_digest(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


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
    ap.add_argument("--hw-json", type=Path, default=DEFAULT_HW, help="DS41-VERIFY-3 hybrid static scorer receipt")
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB, help="p6 CONF.1 live acceptance report")
    ap.add_argument("--sweep-json", type=Path, default=DEFAULT_SWEEP, help="p6 CPU calib sweep (no-spec anchor)")
    ap.add_argument("--ddr5-bw-gbs", type=float, default=None)
    ap.add_argument("--contention-factor", type=float, default=None)
    ap.add_argument("--cpu-token-exponent", type=float, default=None)
    ap.add_argument("--draft-frac", type=float, default=DRAFT_FRAC)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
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
    all_windows = {}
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
        if not wins:
            rec["status"] = "BLOCKED_NO_ACCEPTANCE_LABELS"
            status = rec["status"] if status == "OK" else status
            doc["domains"][dom] = rec
            continue
        all_windows[dom] = wins
        if any(np.any(w.acc == 255) for w in wins):
            rec.update(census=census(wins, layer_bytes(n_layers), int(ent["layers"][0]["top_k"])),
                       status="OK", oracle_status="BLOCKED_UNKNOWN_ACCEPTANCE_LABELS",
                       heldout={"status": "NOT_EVALUATED_UNKNOWN_ACCEPTANCE_LABELS"})
        else:
            rec.update(run_domain(wins, int(ent["layers"][0]["top_k"]), cm, fixed_depth=a.fixed_depth), status="OK")
        rec.update(decode_windows=len(wins), decode_rows=int(sum(w.T for w in wins)))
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
                              "note": "Gate requires valid acceptance labels and trace binaries; inspect domain status."}
    ledger = route_ledger(all_windows)
    receipt = {"task_id": "DS41-VERIFY-1-CENSUS-ORACLE-1", "status": "NOT_EVALUATED", "verdict": "UNDETERMINED",
               "acceptance_labels": "255 denotes unknown, never accepted",
               "holdout_trace_labels": {k: v.get("heldout") for k, v in doc["domains"].items()}}
    if all_windows:
        hw, hw_prov = load_hw(a.hw_json, {"ddr5_bw_gb_s": a.ddr5_bw_gbs, "contention_factor": a.contention_factor,
                                          "token_exponent": a.cpu_token_exponent})
        alpha_info, nospec = load_alpha(a.calib_json), load_nospec(a.sweep_json)
        doms = sorted(all_windows)
        wins = [w for dm in doms for w in all_windows[dm]]
        meta = [dm for dm in doms for _ in all_windows[dm]]
        tables = step_table(wins, hw, LEDGER_DEPTHS - 1)
        fit = fit_cost(tables, hw, LEDGER_DEPTHS - 1)
        c0 = fit["C_d_mean_us"]["0"]
        if nospec.get("status") == "OK":
            step_us = nospec["step_us"]
            base_us, base_src = step_us - c0, "measured p6 no-spec step minus modelled d=0 expert stream"
        else:
            step_us, base_us, base_src = 2 * c0, c0, "fallback CostModel c_base=c_expert (no measured anchor)"
        draft_us = a.draft_frac * step_us
        ledger["ddr5_concurrent_cost_fit"] = dict(fit, status="FIT_MODEL_CONSISTENT", hardware_model=hw.__dict__,
                                                  bw_eff_bytes_per_us=hw.bw_eff, provenance=hw_prov)
        primary = alpha_info["base_rate"] if alpha_info.get("base_rate") is not None else 0.75
        alphas = tuple(sorted(set(ALPHAS) | {primary}))
        sw = alpha_sweep([tb[:, :D_MAX + 1] for tb in tables], meta, base_us, draft_us, alphas, a.seeds)
        receipt.update(
            status="EVALUATED_SYNTHETIC_ACCEPTANCE", verdict=verdict(sw, primary)["verdict"],
            gate_decision=verdict(sw, primary), alpha_sweep=sw,
            routing_only_caveat=("llama-moe-trace rows carry spec_accepted=255 (routing-only, no DSpark acceptance "
                                 "labels); acceptance is synthesised per decode window from the empirical live "
                                 "CONF.1 base rate and a parametric sensitivity grid, so acceptance/routing "
                                 "correlation is NOT represented."),
            empirical_alpha=alpha_info, no_spec_anchor=nospec,
            timing={"base_us_non_expert": base_us, "base_source": base_src, "draft_us_per_token": draft_us,
                    "draft_source": f"ASSUMED {a.draft_frac} x measured no-spec step (DSpark draft cost unmeasured)",
                    "modelled_expert_share_of_nospec_step": c0 / step_us,
                    "cost_fit_selected": fit["selected"], "cost_fit_verified_lt_5pct": fit["verified_lt_5pct"]},
            cost_residual_accounting={k: {"rms_rel": v["rms_rel"], "max_abs_rel": v["max_abs_rel"]}
                                      for k, v in fit["fits"].items()},
            protocol={"heldout": "leave-one-decode-window-out over all windows (domains pooled, z includes domain)",
                      "d_range": [0, D_MAX], "no_spec": "d=0 is true no-spec: zero draft latency, no sunk cost",
                      "static_C_d_z": "per-context depth z=(domain, early/late window half) fit on training folds",
                      "routing_oracle": "knows held-out future routing costs, acceptance only in law (alpha)",
                      "clairvoyant_oracle": "knows held-out routing AND realised labels (Dinkelbach+DP)",
                      "seeds": a.seeds, "seed0": SEED0, "decode_windows": len(wins),
                      "decode_rows": int(sum(w.T for w in wins))})
        doc["alpha_sweep_verdict"] = receipt["gate_decision"]
    for name, body in (("DS41-VERIFY-CENSUS-bytes-ledger.json", ledger), ("DS41-VERIFY-ORACLE.json", receipt)):
        a.out.parent.mkdir(parents=True, exist_ok=True)
        (a.out.parent / name).write_text(guarded_dumps(body))
    doc["content_sha256"] = canonical_sha(doc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(guarded_dumps(doc))
    print(json.dumps({"status": status, "verdict": receipt["verdict"], "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
