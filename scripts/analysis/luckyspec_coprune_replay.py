#!/usr/bin/env python3
"""SPEC-LUCKYSPEC-COPRUNE-REPLAY-1: LuckySpec CoPrune / CoPrune-Cost offline replay on DS41F traces.

Rank-ordered expert IDs only => core-only CoPrune is exact. Weighted residual admission
(lam > 0) needs real routing weights and is only exercised when ``weights`` are supplied.
Nothing here fabricates weights or task accuracy.
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

N_LAYERS, N_EXPERTS, TOP_K = 40, 384, 6
HIDDEN, FF = 5120, 2304
EXPERT_BYTES = 3 * HIDDEN * FF * 17 // 32  # 18,800,640
DDR5_48T_BW, DDR5_96T_BW, HBM_BW, PCIE_SUSTAINED = 248.8e9, 539.3e9, 1.6e12, 24.0e9
BOUNDARY_LAYERS = frozenset({0, N_LAYERS - 1})
WINDOWS, K_MINS, CAPS = (4, 6, 8), (2, 3, 4), (24, 39, 53, 63)
TRACE_FILE = "shard-000000/routing_trace.ids.i16"
DEFAULT_ROOT = "/mnt/raid0/llm/epyc-inference-research/data/ds41-verify-20261204/traces"


def load_trace(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int16).reshape(-1, N_LAYERS, TOP_K).astype(np.int32)


def plan_window(ids, weights=None, *, layer, k_min, mode, resident=frozenset(), lam=0.0):
    """Return (keep_mask [W,K] bool, new_weights|None) for one window/layer.

    mode: 'unpruned' | 'core' | 'cost'. ids is rank ordered; token 0 is the exact anchor.
    """
    ids = np.asarray(ids)
    W, K = ids.shape
    keep = np.ones((W, K), bool)
    if mode == "unpruned" or k_min >= K or layer in BOUNDARY_LAYERS:
        return keep, (None if weights is None else np.array(weights, float))
    keep[:] = False
    keep[:, :k_min] = True
    keep[0, :] = True  # exact token-0 anchor
    fetched = set(ids[keep].tolist())
    if mode == "cost":
        fetched |= set(resident)  # resident experts: HBM-only cost, no fetch
    keep |= np.isin(ids, list(fetched))  # zero-extra-fetch recurrences
    if lam > 0 and weights is not None:  # weighted residual-mass admission
        w = np.asarray(weights, float)
        mass: dict[int, float] = {}
        for e, wt in zip(ids[~keep].tolist(), w[~keep].tolist()):
            mass[e] = mass.get(e, 0.0) + wt
        adm = {e for e, m in mass.items() if m > lam}
        keep |= np.isin(ids, list(adm))
    if weights is None:
        return keep, None
    w = np.asarray(weights, float)
    nw = np.where(keep, w, 0.0)
    s = nw.sum(1, keepdims=True)
    nw = np.where(s > 0, nw * w.sum(1, keepdims=True) / np.where(s > 0, s, 1), 0.0)
    return keep, nw


class LRU:
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()

    def touch(self, es):
        for e in es:
            self.d[e] = None
            self.d.move_to_end(e)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)


def _zero():
    return dict(windows=0, unique_experts=0, ddr_bytes=0, hbm_bytes=0, pcie_bytes=0,
                cpu_expert_invocations=0, invocations=0, dropped_invocations=0, inexact_windows=0)


def replay(trace, *, W, k_min, arm, weights=None, lam=0.0, cap=None, per_layer=False):
    """arm: unpruned_target | coprune_core | coprune_cost. cap=None => pure-CPU accounting
    (all unique experts from DDR); cap=int => hybrid MI210+CPU LRU cache per layer."""
    mode = {"unpruned_target": "unpruned", "coprune_core": "core", "coprune_cost": "cost"}[arm]
    hybrid = cap is not None
    caches = [LRU(cap) for _ in range(N_LAYERS)] if hybrid else None
    layers = [_zero() for _ in range(N_LAYERS)]
    T = (trace.shape[0] // W) * W
    for t0 in range(0, T, W):
        for L in range(N_LAYERS):
            ids = trace[t0:t0 + W, L]
            wts = None if weights is None else weights[t0:t0 + W, L]
            res = frozenset(caches[L].d) if hybrid else frozenset()
            use_res = hybrid and mode == "cost"
            keep, _ = plan_window(ids, wts, layer=L, k_min=k_min, mode=mode,
                                  resident=res if use_res else frozenset(), lam=lam)
            s = layers[L]
            kept = ids[keep]
            uniq = np.unique(kept)
            s["windows"] += 1
            s["unique_experts"] += len(uniq)
            s["invocations"] += ids.size
            s["dropped_invocations"] += int((~keep).sum())
            s["inexact_windows"] += int((~keep).any())
            if hybrid:
                hit = [e for e in uniq.tolist() if e in res]
                miss = [e for e in uniq.tolist() if e not in res]
                s["hbm_bytes"] += len(hit) * EXPERT_BYTES
                s["ddr_bytes"] += len(miss) * EXPERT_BYTES
                s["pcie_bytes"] += len(miss) * EXPERT_BYTES  # fill; reuse is never free
                s["cpu_expert_invocations"] += int(np.isin(kept, miss).sum())
                caches[L].touch(uniq.tolist())
            else:
                s["ddr_bytes"] += len(uniq) * EXPERT_BYTES
                s["cpu_expert_invocations"] += int(keep.sum())
    agg = _zero()
    for s in layers:
        for k in agg:
            agg[k] += s[k]
    n = max(agg["windows"] // N_LAYERS, 1)
    out = {"arm": arm, "W": W, "k_min": k_min, "cap": cap, "lam": lam, "n_windows": n,
           "unique_experts_per_window_layer": agg["unique_experts"] / max(agg["windows"], 1),
           "unique_experts_per_window": agg["unique_experts"] / n,
           **{k: agg[k] for k in ("ddr_bytes", "hbm_bytes", "pcie_bytes", "cpu_expert_invocations")},
           "dropped_expert_invocation_rate": agg["dropped_invocations"] / max(agg["invocations"], 1),
           "non_exact_window_rate": agg["inexact_windows"] / max(agg["windows"], 1)}
    if hybrid:
        t = agg["hbm_bytes"] / HBM_BW + agg["ddr_bytes"] / DDR5_96T_BW + agg["pcie_bytes"] / PCIE_SUSTAINED
        out["bandwidth_ms_per_window"] = 1e3 * t / n
    else:
        out["bandwidth_ms_per_window_48T"] = 1e3 * agg["ddr_bytes"] / DDR5_48T_BW / n
        out["bandwidth_ms_per_window_96T"] = 1e3 * agg["ddr_bytes"] / DDR5_96T_BW / n
    if per_layer:
        out["per_layer"] = layers
    return out


class DriftGuardController:
    """Default-OFF relaxation guard. Never used inside CoPrune arms. When disabled, relaxation
    is always refused (exact verification)."""

    def __init__(self, enabled=False, protected_tokens=(), prob_floor=0.05, ratio=0.5,
                 max_consecutive=2, ledger_budget=1.0, leak=0.9, deficit_clip=0.5):
        self.enabled, self.protected = enabled, set(protected_tokens)
        self.prob_floor, self.ratio, self.max_consecutive = prob_floor, ratio, max_consecutive
        self.budget, self.leak, self.clip = ledger_budget, leak, deficit_clip
        self.ledger, self.consecutive = 0.0, 0

    def allow_relax(self, token, p, p_ref):
        if not self.enabled:
            return False
        ok = (token not in self.protected and p >= self.prob_floor
              and p_ref > 0 and p / p_ref >= self.ratio
              and self.consecutive < self.max_consecutive)
        deficit = min(max(p_ref - p, 0.0), self.clip)
        new_ledger = self.ledger * self.leak + deficit
        if ok and new_ledger <= self.budget:
            self.ledger, self.consecutive = new_ledger, self.consecutive + 1
            return True
        self.ledger *= self.leak
        self.consecutive = 0
        return False


def protected_mask(token_strs, markers=('{', '}', '[', ']', '"', ':', ',', '<tool_call>',
                                        '</tool_call>', '(', ')', ';', '=', 'def', 'return')):
    return [i for i, s in enumerate(token_strs) if s.strip() in markers]


def run(root, domains, out, weights_path=None, caps=CAPS):
    weights_present = weights_path is not None
    res = {"task": "SPEC-LUCKYSPEC-COPRUNE-REPLAY-1", "weights_present": weights_present,
           "qwen4_traces_present": False,
           "live_task_changes_status": "REQUIRES_LIVE_VERIFIER_ROLLOUT",
           "constants": {"expert_bytes": EXPERT_BYTES, "ddr5_48t_bw": DDR5_48T_BW,
                         "ddr5_96t_bw": DDR5_96T_BW, "hbm_bw": HBM_BW,
                         "pcie_sustained": PCIE_SUSTAINED},
           "drift_guard": "default_off_not_in_coprune_arms", "domains": {}}
    for dom in domains:
        tr = load_trace(Path(root) / dom / TRACE_FILE)
        wts = np.load(weights_path) if weights_present else None
        d = {"trace_shape": list(tr.shape), "rows": []}
        for W in WINDOWS:
            for km in K_MINS:
                for arm in ("unpruned_target", "coprune_core", "coprune_cost"):
                    d["rows"].append({"mode": "pure_cpu", **replay(tr, W=W, k_min=km, arm=arm, weights=wts)})
                    for cap in caps:
                        d["rows"].append({"mode": "hybrid", **replay(tr, W=W, k_min=km, arm=arm,
                                                                     weights=wts, cap=cap)})
        res["domains"][dom] = d
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-root", default=DEFAULT_ROOT)
    ap.add_argument("--domains", nargs="+", default=["code", "prose"])
    ap.add_argument("--weights", default=None, help="optional .npy [T,40,6] real routing weights")
    ap.add_argument("--out", default="data/s2-dec17-intake-20261217/SPEC-LUCKYSPEC-COPRUNE-REPLAY-1.json")
    a = ap.parse_args(argv)
    run(a.trace_root, a.domains, a.out, a.weights)
    print(a.out)


if __name__ == "__main__":
    main()
