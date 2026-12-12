#!/usr/bin/env python3
"""DS41F-PREFETCH-BYPASS-REPLAY-1: byte-conserving offline expert-cache replay.

Fixes the three capacity-law-serving defects (w2c/d03): (1) no staging/bypass arm,
(2) lag-2 == LRU vacuity at cap=2k (documented via lag2_equals_lru_at_2k),
(3) total_transfer_bytes = demand_miss_bytes + ALL speculative prefetch bytes.
"""
from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

N_LAYERS, N_EXPERTS, TOP_K = 40, 384, 6
HIDDEN, FF = 5120, 2304  # from blk.N.ffn_*_exps dims in the DS41F GGUF header
EXPERT_BYTES = 3 * HIDDEN * FF * 17 // 32  # MXFP4: 17 B / 32 elems
CAPS = [12, 24, 39, 53, 63, 96]
REALISTIC = [24, 39, 53, 63]  # 96*40*EXPERT_BYTES ~72 GB > MI210 65.5 GB
PCIE_H2D, PCIE_SUSTAINED = 28.9e9, 24.0e9
DDR5_BW = 539.3e9
HBM_BW = 1.6e12
TRACE_ROOT = Path("/mnt/raid0/llm/epyc-inference-research/data/ds41-verify-20261204/traces")
STOP_PCT = 5.0
SAMPLE_ROWS = 544


def load_trace(path: Path) -> np.ndarray:
    a = np.fromfile(path, dtype=np.int16)
    return a.reshape(-1, N_LAYERS, TOP_K).astype(np.int32)


class Stats:
    def __init__(self) -> None:
        self.accesses = self.hits = self.misses = self.prefetch_n = self.prefetch_used = 0

    def out(self, eb: int) -> dict:
        d = self.misses * eb
        p = self.prefetch_n * eb
        return {"accesses": self.accesses, "hits": self.hits, "misses": self.misses,
                "prefetch_loads": self.prefetch_n, "prefetch_used": self.prefetch_used,
                "demand_miss_bytes": d, "speculative_prefetch_bytes": p,
                "total_transfer_bytes": d + p}


class Layer:
    """One layer's HBM pool (+ optional staging/ghost) with strict capacity."""

    def __init__(self, cap: int, policy: str, stage: int = TOP_K) -> None:
        self.cap, self.policy, self.stage = cap, policy, stage
        self.pool: OrderedDict[int, None] = OrderedDict()
        self.staging: OrderedDict[int, bool] = OrderedDict()  # id -> is_prefetch_unused
        self.ghost: OrderedDict[int, None] = OrderedDict()

    def _insert(self, e: int) -> None:
        if e in self.pool:
            self.pool.move_to_end(e)
            return
        if len(self.pool) >= self.cap:
            self.pool.popitem(last=False)
        self.pool[e] = None

    def _stage(self, e: int, pf: bool) -> None:
        self.staging[e] = pf
        self.staging.move_to_end(e)
        while len(self.staging) > self.stage:
            self.staging.popitem(last=False)

    def demand(self, e: int, st: Stats) -> None:
        st.accesses += 1
        if e in self.pool:
            st.hits += 1
            self.pool.move_to_end(e)
            return
        if self.policy == "lru":
            st.misses += 1
            self._insert(e)
        elif self.policy == "bypass":
            if e in self.staging:  # second touch while staged -> promote, no refetch
                st.hits += 1
                del self.staging[e]
                self._insert(e)
            else:
                st.misses += 1
                if len(self.pool) < self.cap:
                    self._insert(e)  # free slot: no eviction needed
                else:
                    self._stage(e, False)  # served from staging; warm LRU untouched
        elif self.policy == "second_touch":
            if e in self.ghost:
                st.misses += 1
                del self.ghost[e]
                self._insert(e)
            else:
                st.misses += 1
                if len(self.pool) < self.cap:
                    self._insert(e)
                else:
                    self.ghost[e] = None
                    while len(self.ghost) > self.cap:
                        self.ghost.popitem(last=False)
        elif self.policy == "predictor":
            if e in self.staging:
                if self.staging[e]:
                    st.prefetch_used += 1
                st.hits += 1
                del self.staging[e]
                self._insert(e)
            else:
                st.misses += 1
                self._insert(e)
        else:
            raise ValueError(self.policy)

    def prefetch(self, e: int, st: Stats) -> None:
        if e in self.pool or e in self.staging:
            return
        st.prefetch_n += 1  # every issued prefetch is charged, used or wasted
        self._stage(e, True)


def replay_policy(trace: np.ndarray, cap: int, policy: str, pf_width: int = TOP_K,
                  eb: int = EXPERT_BYTES) -> dict:
    """Replay one sample; per-layer pools. Predictor is strictly causal."""
    st = Stats()
    layers = [Layer(cap, policy) for _ in range(N_LAYERS)]
    co = (np.zeros((N_LAYERS - 1, N_EXPERTS, N_EXPERTS), dtype=np.int32)
          if policy == "predictor" else None)
    for t in range(trace.shape[0]):
        for L in range(N_LAYERS):
            for e in trace[t, L]:
                layers[L].demand(int(e), st)
            if co is not None and L + 1 < N_LAYERS:
                # predict L+1 from L's active set using counts from rows < t only
                score = co[L][trace[t, L]].sum(axis=0)
                if score.max() > 0:
                    for e in np.argsort(-score, kind="stable")[:pf_width]:
                        if score[e] > 0:
                            layers[L + 1].prefetch(int(e), st)
        if co is not None:  # update AFTER row t fully consumed -> no leakage
            for L in range(N_LAYERS - 1):
                co[L][np.ix_(trace[t, L], trace[t, L + 1])] += 1
    return st.out(eb)


def static_oracle(trace: np.ndarray, cap: int, eb: int = EXPERT_BYTES) -> dict:
    """Non-causal utility-greedy bound: pin top-cap by frequency; charge initial load."""
    st = Stats()
    for L in range(N_LAYERS):
        cnt = np.bincount(trace[:, L].ravel(), minlength=N_EXPERTS)
        pinned = set(np.argsort(-cnt, kind="stable")[:cap].tolist())
        st.misses += int(sum(c for e, c in enumerate(cnt) if e not in pinned))
        st.hits += int(sum(cnt[e] for e in pinned))
        st.accesses += int(cnt.sum())
        st.misses += 0
        st.prefetch_n += len([e for e in pinned if cnt[e] > 0])  # one-time load, charged
    return st.out(eb)


def lag2_vs_lru_misses(trace: np.ndarray, layer: int = 0) -> tuple[int, int]:
    """Documented bug: at cap=2k, lag-2 re-insertion is a no-op over LRU (vacuous)."""
    def run(lag2: bool) -> int:
        lay, st, prev = Layer(2 * TOP_K, "lru"), Stats(), []
        for t in range(trace.shape[0]):
            for e in trace[t, layer]:
                lay.demand(int(e), st)
            if lag2:
                for e in list(trace[t, layer]) + prev:
                    if int(e) in lay.pool:
                        lay.pool.move_to_end(int(e))
            prev = list(trace[t, layer])
        return st.misses
    return run(False), run(True)


def sample_slices(tr: np.ndarray) -> list[np.ndarray]:
    return [tr[i:i + SAMPLE_ROWS] for i in range(0, tr.shape[0], SAMPLE_ROWS)]


def run_policy(traces: dict, cap: int, policy: str) -> dict:
    tot: dict = {}
    for tr in traces.values():
        for s in sample_slices(tr):
            r = static_oracle(s, cap) if policy == "oracle" else replay_policy(s, cap, policy)
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
    return tot


def breakeven() -> dict:
    t_pcie = {"h2d_plateau": EXPERT_BYTES / PCIE_H2D, "sustained": EXPERT_BYTES / PCIE_SUSTAINED}
    t_cpu, t_hbm = EXPERT_BYTES / DDR5_BW, EXPERT_BYTES / HBM_BW
    out = {"expert_bytes": EXPERT_BYTES, "t_cpu_gemv_us": t_cpu * 1e6, "t_hbm_gemv_us": t_hbm * 1e6}
    for k, v in t_pcie.items():
        out[f"t_pcie_{k}_us"] = v * 1e6
        # fetch pays off only if n*(t_cpu - t_hbm) > t_pcie  -> touches per admitted expert
        out[f"breakeven_touches_{k}"] = v / (t_cpu - t_hbm)
    out["cpu_branch_always_cheaper_for_single_touch"] = t_cpu < min(t_pcie.values())
    return out


def main() -> int:
    traces = {n: load_trace(TRACE_ROOT / n / "shard-000000" / "routing_trace.ids.i16")
              for n in ("prose", "code")}
    pols = ["lru", "bypass", "second_touch", "predictor", "oracle"]
    res: dict = {}
    for cap in CAPS:
        res[cap] = {p: run_policy(traces, cap, p) for p in pols}
        # iso-capacity: staging slots (TOP_K) carved out of the same HBM budget
        res[cap]["bypass_iso"] = run_policy(traces, cap - TOP_K, "bypass")
    verdict_rows, best = [], 0.0
    for cap in REALISTIC:
        base = res[cap]["lru"]["total_transfer_bytes"]
        for p in ("bypass", "bypass_iso", "second_touch", "predictor"):
            red = 100.0 * (base - res[cap][p]["total_transfer_bytes"]) / base
            verdict_rows.append({"cap": cap, "policy": p, "total_byte_reduction_pct": round(red, 3)})
            if p != "bypass":  # plain bypass has +TOP_K free slots/layer (not iso-capacity)
                best = max(best, red)
    be = breakeven()
    lru_reuse = {c: res[c]["lru"]["accesses"] / max(1, res[c]["lru"]["misses"]) for c in CAPS}
    receipt = {
        "task": "DS41F-PREFETCH-BYPASS-REPLAY-1",
        "trace_files": [str(TRACE_ROOT / n / "shard-000000/routing_trace.ids.i16") for n in traces],
        "rows": {n: int(t.shape[0]) for n, t in traces.items()},
        "expert_bytes": EXPERT_BYTES, "caps": CAPS, "realistic_caps": REALISTIC,
        "lag2_vs_lru_misses_cap2k_layer0_prose": lag2_vs_lru_misses(traces["prose"]),
        "results": res, "reductions_vs_lru": verdict_rows, "cpu_breakeven": be,
        "lru_accesses_per_miss": lru_reuse,
        "best_total_byte_reduction_pct": round(best, 3),
        "stop_rule": f">= {STOP_PCT}% total bytes vs LRU at realistic caps",
        "verdict": "KEEP" if best >= STOP_PCT else "DROP",
    }
    out = Path(__file__).resolve().parents[2] / "data/p2-cpu-probes/DS41F-PREFETCH-BYPASS-REPLAY-1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1))
    print(receipt["verdict"], receipt["best_total_byte_reduction_pct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
