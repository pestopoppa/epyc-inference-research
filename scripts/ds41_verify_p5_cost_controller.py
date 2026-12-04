#!/usr/bin/env python3
"""DS41-VERIFY-4-COST-CONTROLLER-SPEC-1 (P5): offline, exact-routing-only speculative-depth controller replay.

Inputs: an RT-10 DS41-Flash routing-trace manifest (e.g. data/ds41-verify-20261204/traces/RT10R-DS41F-TRACE-MANIFEST.json)
and the retained epyc.moe.routing_trace.v1 shard binaries it pins by sha256 (routing_trace.rows.bin / .ids.i16).
Nothing here loads a model; it replays the EXACT captured routes (no router predictor) under a fixed cost model.

Replay model (per decode window, causal):
  * at position t a controller picks a draft depth d in 0..D_MAX and a predicted hot-expert set per layer;
  * verify batch = rows t..t+d; accepted drafts n_acc = leading run of acc==1 over rows t+1..t+d (ground truth labels);
  * tokens emitted = 1 + n_acc; cycle cost = c_base + c_expert * sum_l |union_{verify rows} experts_l| / (L*K)
    + c_draft * d + (c_sunk if d == 0)   <- explicit d=0 sunk draft latency (drafter armed, nothing verified);
  * the controller observes only the verified rows (their exact routes and acceptance outcome) before the next cycle.
Renewal rate = total tokens / total cost. The retrospective optimal-depth oracle maximises that ratio exactly over every
depth path (Dinkelbach iteration on a DP over the same cycle DAG), so every controller's regret is >= 0 by construction.
Depth-choice regret = mean per-cycle Q-gap V*(t) - Q*(t, d_chosen) under the oracle's final Dinkelbach lambda (>= 0).
Top-k recall/F1: each controller's predicted hot set (pred_k experts per layer) vs the true union routed by the verify
batch (no binary accuracy is reported anywhere).

Acceptance labels: llama-moe-trace has no speculative tap, so RT-10/RT-10R rows carry spec_accepted == 255 (null).
For such routing-only traces the acceptance labels are SYNTHETIC: i.i.d. Bernoulli(alpha) per drafted row, over the
sensitivity grid ALPHAS, with LABEL_SEEDS deterministic replicates per decode window. Routes are always the exact
captured ones. If real 0/1 labels are present they are replayed as a 'measured' scenario as well.

Per scenario (alpha or measured) and per domain the report carries:
  * full-trace replay (all windows) AND held-out evaluation (leave-one-window-out; a first-half->second-half split
    when a domain has a single window), with renewal rate, p95_step_cost, depth-choice regret, top-k recall/F1,
    controller_overhead_us_per_step (time.perf_counter_ns around depth()/hot()/observe()) and an extra-sync audit
    (every controller read outside the verify batch's own outputs counts as an extra per-step sync; must be 0);
  * baselines: true no-spec (d=0, no draft and no sunk cost) and corrected static SpecFit (fixed d* in 0..D_MAX selected
    on the TRAIN split only, d*=0 == true no-spec);
  * the AdaSpec multi-slot np check (np in NP_SWEEP; np>1 must change the policy vs np=1).
A top-level go_nogo_verdict (GO_RULE) gates any runtime or trained-predictor work.

Controllers (zero-training):
  turbospec_d0   TurboSpec + d=0: renewal-rate search over d=0..4 from EWMA acceptance and EWMA marginal route cost,
                 charging the explicit d=0 sunk draft latency. Hot set = most recent verified token's experts.
  adaspec_np     AdaSpec np>1: adaptive multi-candidate / multi-depth threshold. Extends depth while the np-candidate
                 survival estimate 1-(1-a^d)^np clears an adaptive threshold tau (raised on early rejection, lowered on
                 full acceptance). Hot set = frequency over the last np verified tokens.
  r0_ewma_stmoe  R0 EWMA / ST-MoE: per-layer EWMA of per-expert activation (hot set = top pred_k) and EWMA route cost
                 per verify width; depth = argmax expected tokens / expected cost.
  fate_r4_floor  Fate zero-training R4 floor: no learned state; consecutive-token routing overlap (mean Jaccard of the
                 last two verified tokens) is the acceptance proxy; below the floor -> d=0, else d=round(4*overlap)
                 clipped to [1, 4] (R4). Hot set = last token's experts, then previous token's.

If the shard binaries are not found (or fail sha256), the receipt is written with status BLOCKED_* and no numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / "data/ds41-verify-20261204/traces/RT10R-DS41F-TRACE-MANIFEST.json"
DEFAULT_OUT = REPO / "data/ds41-verify-20261204/p5_cost_controller_replay.json"
DEFAULT_SEARCH_ROOTS = (REPO / "data/ds41-verify-20261204/traces", REPO / "data/c26-campaign-20261130/rt10-traces",
                        Path("/mnt/raid0/llm/tmp"))
SCHEMA_ID = "epyc.moe.routing_trace.v1"
ROW_DTYPE = np.dtype([("sample_id", "<u4"), ("pos", "<u4"), ("step", "<u4"),
                      ("spec_block", "<u2"), ("phase", "u1"), ("acc", "u1")])
DECODE = 1
ACC_NULL = 255
D_MAX = 4
CONTROLLERS = ("turbospec_d0", "adaspec_np", "r0_ewma_stmoe", "fate_r4_floor")
ALPHAS = (0.3, 0.5, 0.7, 0.85)
REFERENCE_ALPHA = 0.7
LABEL_SEEDS = 8
NP_SWEEP = (1, 2, 4)
GO_MARGIN = 0.02            # best controller must beat max(no-spec, static SpecFit) held-out by >= 2 %
LOSS_TOLERANCE = 0.01       # ... and never lose to it by more than 1 % at any alpha / domain
GO_ALPHAS = (0.7, 0.85)     # plausible DSpark acceptance regime in which the margin is required
OVERHEAD_BUDGET_US = 100.0  # controller wall-clock per step (pure-Python replay upper bound)
TIMING_KEYS = ("controller_overhead_us_per_step", "controller_overhead_us_max_step")
GO_RULE = (f"GO iff for every domain: (a) best zero-training controller held-out renewal rate >= (1+{GO_MARGIN}) x "
           f"max(no-spec, static SpecFit) held-out at every alpha in {list(GO_ALPHAS)} (or on measured labels), (b) it "
           f"never loses to that baseline by > {LOSS_TOLERANCE:.0%} at any alpha, (c) extra per-step syncs == 0 and "
           f"(d) controller_overhead_us_per_step <= {OVERHEAD_BUDGET_US}. Otherwise NO_GO.")
ROUTING_ONLY_CAVEAT = ("llama-moe-trace has no speculative tap: every trace row has spec_accepted=255 (null), so there "
                       "are NO DSpark acceptance labels. Routes are exact; acceptance is synthetic i.i.d. "
                       "Bernoulli(alpha). All renewal-rate / regret / verdict numbers are conditional on alpha and on "
                       "independence between acceptance and routing; a DSpark-tapped capture is needed to confirm.")


@dataclass(frozen=True)
class CostModel:
    c_base: float = 1.0     # non-expert per-forward cost (attention, dense, launch)
    c_expert: float = 1.0   # cost of a full single-token expert footprint (L*K unique experts)
    c_draft: float = 0.15   # per drafted token
    c_sunk: float = 0.10    # explicit d=0 sunk draft latency


@dataclass(eq=False)   # identity equality (ndarray fields)
class Window:
    """One decode window: exact routes [T, L, K] (-1 pad) and acceptance labels [T]."""
    ids: np.ndarray
    acc: np.ndarray
    sets: list = field(default_factory=list)  # [T][L] frozenset
    acc_null: bool = False                    # True -> labels absent in the trace (spec_accepted == 255)

    def __post_init__(self):
        if not self.sets:
            self.sets = [[frozenset(int(e) for e in self.ids[t, li] if e >= 0) for li in range(self.ids.shape[1])]
                         for t in range(self.ids.shape[0])]

    @property
    def T(self) -> int:
        return int(self.ids.shape[0])

    @property
    def L(self) -> int:
        return int(self.ids.shape[1])

    def relabel(self, acc: np.ndarray) -> Window:
        return Window(self.ids, np.asarray(acc, bool), self.sets, False)

    def slice(self, lo: int, hi: int) -> Window:
        return Window(self.ids[lo:hi], self.acc[lo:hi], self.sets[lo:hi], self.acc_null)


# ------------------------------------------------------------------------------------------------ cost / transitions
def n_accepted(w: Window, t: int, d: int) -> int:
    n = 0
    for j in range(t + 1, t + 1 + d):
        if not w.acc[j]:
            break
        n += 1
    return n


def union_size(w, t: int, d: int) -> int:
    return sum(len(frozenset().union(*(w.sets[j][li] for j in range(t, t + d + 1)))) for li in range(w.L))


def cycle(w: Window, t: int, d: int, cm: CostModel, k_norm: int):
    """(tokens, cost, next_t) for depth d at position t (d clipped to the window tail)."""
    d = min(d, w.T - 1 - t)
    a = n_accepted(w, t, d)
    cost = cm.c_base + cm.c_expert * union_size(w, t, d) / k_norm + cm.c_draft * d + (cm.c_sunk if d == 0 else 0.0)
    return 1 + a, cost, t + 1 + a, d


def _edges(w: Window, cm: CostModel, k_norm: int):
    return [[cycle(w, t, d, cm, k_norm) for d in range(min(D_MAX, w.T - 1 - t) + 1)] for t in range(w.T)]


def _values(e, T: int, lam: float):
    best, arg = [0.0] * (T + 1), [0] * (T + 1)
    for t in range(T - 1, -1, -1):
        best[t], arg[t] = max((tk - lam * c + best[nt], i) for i, (tk, c, nt, _d) in enumerate(e[t]))
    return best, arg


@dataclass
class OracleSolution:
    rate: float
    edges: dict   # id(window) -> edge table
    values: dict  # id(window) -> V*(t) under the final lambda


def oracle_solve(windows, cm: CostModel, k_norm: int, iters: int = 60) -> OracleSolution:
    """Exact max over depth paths of sum(tokens)/sum(cost) (Dinkelbach on a per-window DP)."""
    edges = {id(w): (w.T, _edges(w, cm, k_norm)) for w in windows}
    lam = 0.0
    for _ in range(iters):
        tok = cost = 0.0
        for T, e in edges.values():
            _b, arg = _values(e, T, lam)
            t = 0
            while t < T:
                tk, c, nt, _d = e[t][arg[t]]
                tok, cost, t = tok + tk, cost + c, nt
        new = tok / cost
        if abs(new - lam) < 1e-13:
            lam = new
            break
        lam = new
    vals = {k: _values(e, T, lam)[0] for k, (T, e) in edges.items()}
    return OracleSolution(lam, {k: e for k, (_T, e) in edges.items()}, vals)


def oracle_rate(windows, cm: CostModel, k_norm: int, iters: int = 60) -> float:
    return oracle_solve(windows, cm, k_norm, iters).rate


# ------------------------------------------------------------------------------------------------ controllers
def _topk_from_counts(counts: dict, k: int) -> frozenset:
    return frozenset(e for e, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k])


class Controller:
    name = "base"

    def __init__(self, L: int, k_norm: int, cm: CostModel, pred_k: int):
        self.L, self.k_norm, self.cm, self.pred_k = L, k_norm, cm, pred_k
        self.alpha = 0.5                      # EWMA acceptance estimate (shared prior)
        self.hist = []                        # verified per-token route sets (most recent last)

    def reset_window(self):
        self.hist = []

    def observe(self, w: Window, t: int, d: int, n_acc: int):
        if d > 0:
            # per-draft acceptance: accepted ones + the first rejection (if any) are Bernoulli observations
            obs = [1] * n_acc + ([0] if n_acc < d else [])
            for o in obs:
                self.alpha = 0.8 * self.alpha + 0.2 * o
        self.hist.extend(w.sets[j] for j in range(t, t + 1 + n_acc))
        self.hist = self.hist[-8:]

    def _exp_tokens(self, d: int) -> float:
        a = min(max(self.alpha, 1e-6), 1 - 1e-6)
        return (1 - a ** (d + 1)) / (1 - a)

    def _cost(self, d: int, route: float) -> float:
        return self.cm.c_base + self.cm.c_expert * route + self.cm.c_draft * d + (self.cm.c_sunk if d == 0 else 0.0)

    def depth(self) -> int:
        raise NotImplementedError

    def hot(self) -> list:
        raise NotImplementedError


class TurboSpecD0(Controller):
    name = "turbospec_d0"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.r1, self.dr = 1.0, 0.6   # EWMA normalised route cost of 1 token and marginal per extra token

    def observe(self, w, t, d, n_acc):
        u1 = union_size(w, t, 0) / self.k_norm
        self.r1 = 0.8 * self.r1 + 0.2 * u1
        if d > 0:
            self.dr = 0.8 * self.dr + 0.2 * max(union_size(w, t, d) / self.k_norm - u1, 0.0) / d
        super().observe(w, t, d, n_acc)

    def depth(self):
        rates = [self._exp_tokens(d) / self._cost(d, self.r1 + self.dr * d) for d in range(D_MAX + 1)]
        return int(np.argmax(rates))

    def hot(self):
        return [self.hist[-1][li] if self.hist else frozenset() for li in range(self.L)]


class AdaSpecNP(Controller):
    name = "adaspec_np"

    def __init__(self, *a, n_cand: int = 2, tau0: float = 0.5, **kw):
        super().__init__(*a, **kw)
        self.np_, self.tau = n_cand, tau0

    def observe(self, w, t, d, n_acc):
        if d > 0:
            self.tau = min(0.95, self.tau + 0.05) if n_acc < d else max(0.05, self.tau - 0.05)
        super().observe(w, t, d, n_acc)

    def depth(self):
        d = 0
        while d < D_MAX and 1 - (1 - self.alpha ** (d + 1)) ** self.np_ >= self.tau:
            d += 1
        return d

    def hot(self):
        out = []
        for li in range(self.L):
            c = {}
            for s in self.hist[-self.np_:]:
                for e in s[li]:
                    c[e] = c.get(e, 0) + 1
            out.append(_topk_from_counts(c, self.pred_k))
        return out


class R0EwmaSTMoE(Controller):
    name = "r0_ewma_stmoe"

    def __init__(self, *a, beta: float = 0.3, **kw):
        super().__init__(*a, **kw)
        self.beta = beta
        self.score = [dict() for _ in range(self.L)]
        self.route = {d: 1.0 + 0.6 * d for d in range(D_MAX + 1)}   # EWMA route cost per verify width

    def observe(self, w, t, d, n_acc):
        for j in range(t, t + 1 + n_acc):
            for li in range(self.L):
                sc = self.score[li]
                for e in list(sc):
                    sc[e] *= 1 - self.beta
                for e in w.sets[j][li]:
                    sc[e] = sc.get(e, 0.0) + self.beta
        dd = min(d, w.T - 1 - t)
        self.route[dd] = 0.7 * self.route[dd] + 0.3 * union_size(w, t, dd) / self.k_norm
        super().observe(w, t, d, n_acc)

    def depth(self):
        rates = [self._exp_tokens(d) / self._cost(d, self.route[d]) for d in range(D_MAX + 1)]
        return int(np.argmax(rates))

    def hot(self):
        return [_topk_from_counts(self.score[li], self.pred_k) for li in range(self.L)]


class FateR4Floor(Controller):
    name = "fate_r4_floor"

    def __init__(self, *a, floor: float = 0.2, **kw):
        super().__init__(*a, **kw)
        self.floor = floor

    def overlap(self) -> float:
        if len(self.hist) < 2:
            return 0.0
        a, b = self.hist[-1], self.hist[-2]
        js = [len(a[li] & b[li]) / len(a[li] | b[li]) for li in range(self.L) if a[li] | b[li]]
        return float(np.mean(js)) if js else 0.0

    def depth(self):
        ov = self.overlap()
        return 0 if ov < self.floor else int(min(D_MAX, max(1, round(D_MAX * ov))))

    def hot(self):
        out = []
        for li in range(self.L):
            last = sorted(self.hist[-1][li]) if self.hist else []
            prev = sorted(self.hist[-2][li] - self.hist[-1][li]) if len(self.hist) > 1 else []
            out.append(frozenset((last + prev)[: self.pred_k]))
        return out


class FixedDepth(Controller):
    """Baseline policy: constant depth, empty hot set (no prefetch prediction)."""
    name = "fixed"

    def __init__(self, *a, d: int = 0, **kw):
        super().__init__(*a, **kw)
        self.d = d

    def observe(self, w, t, d, n_acc):
        pass

    def depth(self):
        return self.d

    def hot(self):
        return [frozenset()] * self.L


CLASSES = {c.name: c for c in (TurboSpecD0, AdaSpecNP, R0EwmaSTMoE, FateR4Floor)}


# ------------------------------------------------------------------------------------------------ sync audit
class _GuardedRows:
    def __init__(self, view):
        self._v = view

    def __getitem__(self, j):
        v = self._v
        if not v.lo <= j <= v.hi:
            v.extra_reads += 1
        return v._w.sets[j]


class VerifiedView:
    """What the runtime already has on the host after one verify step: routes of rows t..t+d (the verify batch) and
    the accepted count (passed separately). Any read outside that range is an EXTRA per-step sync and is counted."""

    def __init__(self, w: Window, t: int, d: int):
        self._w, self.lo, self.hi, self.T, self.L = w, t, t + d, w.T, w.L
        self.extra_reads = 0
        self.sets = _GuardedRows(self)

    @property
    def acc(self):
        self.extra_reads += 1   # raw labels are never on the host; controllers get n_acc only
        return self._w.acc


# ------------------------------------------------------------------------------------------------ replay
def prf(tp: int, n_pred: int, n_true: int):
    recall = tp / n_true if n_true else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return recall, precision, f1


def _new_stats() -> dict:
    return {"tok": 0.0, "cost": 0.0, "tp": 0, "n_pred": 0, "n_true": 0, "depths": [0] * (D_MAX + 1),
            "step_costs": [], "overhead_ns": 0, "overhead_max_ns": 0, "extra_syncs": 0, "q_regret": 0.0}


def _merge(a: dict, b: dict) -> dict:
    out = _new_stats()
    for k in ("tok", "cost", "tp", "n_pred", "n_true", "overhead_ns", "extra_syncs", "q_regret"):
        out[k] = a[k] + b[k]
    out["overhead_max_ns"] = max(a["overhead_max_ns"], b["overhead_max_ns"])
    out["depths"] = [x + y for x, y in zip(a["depths"], b["depths"])]
    out["step_costs"] = a["step_costs"] + b["step_costs"]
    return out


def _run_policy(windows, make_ctl, cm: CostModel, k_norm: int, sol: OracleSolution | None = None) -> dict:
    """Replay one policy; returns raw (mergeable) stats. Depth-choice Q-regret uses the oracle's own edge table."""
    L = windows[0].L
    ctl = make_ctl(L)
    st = _new_stats()
    pc = time.perf_counter_ns
    for w in windows:
        ctl.reset_window()
        V = sol.values.get(id(w)) if sol is not None else None
        E = sol.edges.get(id(w)) if sol is not None else None
        t = 0
        while t < w.T:
            t0 = pc()
            d_req = ctl.depth()
            hot = ctl.hot()
            dt = pc() - t0
            tk, c, nt, d = cycle(w, t, d_req, cm, k_norm)
            for li in range(L):
                true = frozenset().union(*(w.sets[j][li] for j in range(t, t + d + 1)))
                st["tp"] += len(hot[li] & true)
                st["n_pred"] += len(hot[li])
                st["n_true"] += len(true)
            view = VerifiedView(w, t, d)
            t0 = pc()
            ctl.observe(view, t, d, tk - 1)
            dt += pc() - t0
            st["overhead_ns"] += dt
            st["overhead_max_ns"] = max(st["overhead_max_ns"], dt)
            st["extra_syncs"] += view.extra_reads
            if V is not None:
                etk, ec, ent, _ = E[t][d]
                st["q_regret"] += V[t] - (etk - sol.rate * ec + V[ent])
            st["depths"][d] += 1
            st["step_costs"].append(c)
            st["tok"], st["cost"], t = st["tok"] + tk, st["cost"] + c, nt
    return st


def _finalize(st: dict, oracle: float | None) -> dict:
    r, p, f1 = prf(st["tp"], st["n_pred"], st["n_true"])
    rate = st["tok"] / st["cost"]
    cyc = sum(st["depths"])
    sc = np.asarray(st["step_costs"], float)
    out = {"renewal_rate": rate, "tokens": int(st["tok"]), "cost": st["cost"], "cycles": cyc,
           "tokens_per_cycle": st["tok"] / cyc,
           "depth_histogram": {str(d): n for d, n in enumerate(st["depths"])},
           "topk_recall": r, "topk_precision": p, "topk_f1": f1,
           "mean_step_cost": float(sc.mean()), "p95_step_cost": float(np.percentile(sc, 95)),
           "controller_overhead_us_per_step": st["overhead_ns"] / 1e3 / cyc,
           "controller_overhead_us_max_step": st["overhead_max_ns"] / 1e3,
           "extra_syncs_total": st["extra_syncs"], "extra_syncs_per_step": st["extra_syncs"] / cyc,
           "zero_extra_syncs_verified": st["extra_syncs"] == 0}
    if oracle is not None:
        out["renewal_regret"] = oracle - rate
        out["renewal_regret_rel"] = (oracle - rate) / oracle
        out["depth_choice_regret_per_cycle"] = st["q_regret"] / cyc
        out["depth_choice_regret_total"] = st["q_regret"]
    return out


def _ctl_factory(name: str, cm: CostModel, k_norm: int, pred_k: int, **kw):
    return lambda L: CLASSES[name](L, k_norm, cm, pred_k, **kw)


def _fixed_factory(d: int, cm: CostModel, k_norm: int):
    return lambda L: FixedDepth(L, k_norm, cm, 0, d=d)


def nospec_cost(cm: CostModel) -> CostModel:
    """True no-spec: no drafter armed -> no draft cost and no sunk d=0 latency."""
    return replace(cm, c_sunk=0.0)


def replay(windows, name: str, cm: CostModel, k_norm: int, pred_k: int, oracle: float | None = None,
           sol: OracleSolution | None = None, **ctl_kw) -> dict:
    if sol is not None and oracle is None:
        oracle = sol.rate
    return _finalize(_run_policy(windows, _ctl_factory(name, cm, k_norm, pred_k, **ctl_kw), cm, k_norm, sol), oracle)


def replay_fixed(windows, d: int, cm: CostModel, k_norm: int, sol: OracleSolution | None = None) -> dict:
    """Static depth d (d == 0 is charged as TRUE no-spec: no sunk draft latency)."""
    cmx = nospec_cost(cm) if d == 0 else cm
    out = _finalize(_run_policy(windows, _fixed_factory(d, cmx, k_norm), cmx, k_norm, sol),
                    sol.rate if sol is not None else None)
    for k in ("topk_recall", "topk_precision", "topk_f1"):
        out.pop(k)
    return out


def select_static_depth(train, cm: CostModel, k_norm: int) -> tuple:
    rates = {d: replay_fixed(train, d, cm, k_norm)["renewal_rate"] for d in range(D_MAX + 1)}
    return max(rates, key=lambda d: (rates[d], -d)), rates


def run_all(windows, cm: CostModel = CostModel(), k: int = 6, pred_k: int = 12) -> dict:
    """Full-trace replay of the 4 zero-training controllers (backwards-compatible entry point)."""
    k_norm = windows[0].L * k
    sol = oracle_solve(windows, cm, k_norm)
    return {"oracle_renewal_rate": sol.rate,
            "controllers": {n: replay(windows, n, cm, k_norm, pred_k, sol=sol) for n in CONTROLLERS}}


# ------------------------------------------------------------------------------------------------ held-out evaluation
def make_splits(groups: list) -> tuple:
    """Leave-one-window-out over the original decode windows (each group = label replicates of one window).
    With a single window, fall back to a causal first-half -> second-half train/test split."""
    if len(groups) >= 2:
        return "leave_one_window_out", [([w for j, g in enumerate(groups) if j != i for w in g], list(g))
                                        for i, g in enumerate(groups)]
    g = groups[0]
    h = g[0].T // 2
    return "first_half_train_second_half_test", [([w.slice(0, h) for w in g], [w.slice(h, w.T) for w in g])]


def evaluate_scenario(groups: list, cm: CostModel, k: int, pred_k: int) -> dict:
    """Full-trace + held-out replay of controllers and baselines for one label scenario."""
    all_w = [w for g in groups for w in g]
    k_norm = all_w[0].L * k
    sol = oracle_solve(all_w, cm, k_norm)
    ctl = {n: replay(all_w, n, cm, k_norm, pred_k, sol=sol) for n in CONTROLLERS}
    d_full, _ = select_static_depth(all_w, cm, k_norm)
    base = {"no_spec": replay_fixed(all_w, 0, cm, k_norm, sol),
            "static_specfit": dict(replay_fixed(all_w, d_full, cm, k_norm, sol), selected_depth=d_full,
                                   selection="in-sample (all windows)")}
    split_kind, splits = make_splits(groups)
    test_all = [w for _tr, te in splits for w in te]
    sol_ho = oracle_solve(test_all, cm, k_norm)
    acc = {n: None for n in CONTROLLERS}
    acc_np = {n: None for n in NP_SWEEP}
    acc_ns = acc_st = None
    folds = []
    for train, test in splits:
        for n in CONTROLLERS:
            s = _run_policy(test, _ctl_factory(n, cm, k_norm, pred_k), cm, k_norm, sol_ho)
            acc[n] = s if acc[n] is None else _merge(acc[n], s)
        for npv in NP_SWEEP:
            s = _run_policy(test, _ctl_factory("adaspec_np", cm, k_norm, pred_k, n_cand=npv), cm, k_norm, sol_ho)
            acc_np[npv] = s if acc_np[npv] is None else _merge(acc_np[npv], s)
        d_star, train_rates = select_static_depth(train, cm, k_norm)
        cmx = nospec_cost(cm)
        s_ns = _run_policy(test, _fixed_factory(0, cmx, k_norm), cmx, k_norm, sol_ho)
        cms = cmx if d_star == 0 else cm
        s_st = _run_policy(test, _fixed_factory(d_star, cms, k_norm), cms, k_norm, sol_ho)
        acc_ns = s_ns if acc_ns is None else _merge(acc_ns, s_ns)
        acc_st = s_st if acc_st is None else _merge(acc_st, s_st)
        folds.append({"train_windows": len(train), "test_windows": len(test), "static_d_star": d_star,
                      "static_train_rates": {str(d): r for d, r in train_rates.items()}})
    for n in CONTROLLERS:
        ctl[n]["held_out"] = _finalize(acc[n], sol_ho.rate)
    base["no_spec"]["held_out"] = _finalize(acc_ns, sol_ho.rate)
    base["static_specfit"]["held_out"] = _finalize(acc_st, sol_ho.rate)
    for b in base.values():
        for kk in ("topk_recall", "topk_precision", "topk_f1"):
            b["held_out"].pop(kk)
    nps = {}
    for npv in NP_SWEEP:
        full = replay(all_w, "adaspec_np", cm, k_norm, pred_k, sol=sol, n_cand=npv)
        ho = _finalize(acc_np[npv], sol_ho.rate)
        nps[str(npv)] = {kk: {"renewal_rate": r["renewal_rate"], "depth_histogram": r["depth_histogram"],
                              "topk_recall": r["topk_recall"], "topk_f1": r["topk_f1"]}
                         for kk, r in (("full", full), ("held_out", ho))}
    np1, npm = nps["1"]["full"], [nps[str(v)]["full"] for v in NP_SWEEP if v > 1]
    np_check = {"np_values": list(NP_SWEEP), "results": nps,
                "np_gt1_changes_policy": any(r["depth_histogram"] != np1["depth_histogram"]
                                             or r["topk_recall"] != np1["topk_recall"] for r in npm)}
    best_c = max(CONTROLLERS, key=lambda n: ctl[n]["held_out"]["renewal_rate"])
    best_b = max(base, key=lambda n: base[n]["held_out"]["renewal_rate"])
    rc, rb = ctl[best_c]["held_out"]["renewal_rate"], base[best_b]["held_out"]["renewal_rate"]
    syncs = sum(ctl[n]["extra_syncs_total"] + ctl[n]["held_out"]["extra_syncs_total"] for n in CONTROLLERS)
    ovh = max(ctl[n]["held_out"]["controller_overhead_us_per_step"] for n in CONTROLLERS)
    gain = rc / rb - 1.0
    return {"oracle_renewal_rate": sol.rate, "held_out_oracle_renewal_rate": sol_ho.rate,
            "windows": len(all_w), "held_out_split": split_kind, "folds": folds,
            "controllers": ctl, "baselines": base, "adaspec_np_multislot_check": np_check,
            "summary": {"best_controller_held_out": best_c, "best_controller_held_out_rate": rc,
                        "best_baseline_held_out": best_b, "best_baseline_held_out_rate": rb,
                        "held_out_gain_vs_best_baseline": gain, "extra_syncs_total": syncs,
                        "max_controller_overhead_us_per_step": ovh,
                        "passes_margin": gain >= GO_MARGIN, "within_loss_tolerance": gain >= -LOSS_TOLERANCE}}


def synth_groups(windows, alpha: float, seeds: int, salt: int = 0) -> list:
    """Deterministic Bernoulli(alpha) acceptance replicates per window (routes untouched)."""
    return [[w.relabel(np.random.default_rng([salt, i, s, int(round(alpha * 1000))]).random(w.T) < alpha)
             for s in range(seeds)] for i, w in enumerate(windows)]


def sensitivity_row(key: str, alpha, sc: dict) -> dict:
    row = {"scenario": key, "alpha": alpha, "oracle_rate": sc["oracle_renewal_rate"],
           "held_out_oracle_rate": sc["held_out_oracle_renewal_rate"],
           "no_spec_held_out_rate": sc["baselines"]["no_spec"]["held_out"]["renewal_rate"],
           "static_specfit_held_out_rate": sc["baselines"]["static_specfit"]["held_out"]["renewal_rate"],
           "static_specfit_d_star_per_fold": [f["static_d_star"] for f in sc["folds"]]}
    for n in CONTROLLERS:
        row[f"{n}_held_out_rate"] = sc["controllers"][n]["held_out"]["renewal_rate"]
    row.update(best_controller=sc["summary"]["best_controller_held_out"],
               gain_vs_best_baseline=sc["summary"]["held_out_gain_vs_best_baseline"])
    return row


def evaluate_domain(wins: list, cm: CostModel, k: int, pred_k: int, seeds: int = LABEL_SEEDS, salt: int = 0) -> dict:
    labels_null = all(w.acc_null for w in wins)
    scen, table = {}, []
    if not labels_null:
        scen["measured"] = evaluate_scenario([[w] for w in wins], cm, k, pred_k)
        table.append(sensitivity_row("measured", None, scen["measured"]))
    for a in ALPHAS:
        key = f"alpha_{a:.2f}"
        scen[key] = evaluate_scenario(synth_groups(wins, a, seeds, salt), cm, k, pred_k)
        table.append(sensitivity_row(key, a, scen[key]))
    ref = "measured" if not labels_null else f"alpha_{REFERENCE_ALPHA:.2f}"
    gate_keys = ["measured"] if not labels_null else [f"alpha_{a:.2f}" for a in GO_ALPHAS]
    s = {k_: scen[k_]["summary"] for k_ in scen}
    ok = (all(s[g]["passes_margin"] for g in gate_keys) and all(v["within_loss_tolerance"] for v in s.values())
          and all(v["extra_syncs_total"] == 0 for v in s.values())
          and all(v["max_controller_overhead_us_per_step"] <= OVERHEAD_BUDGET_US for v in s.values()))
    rec = {"acceptance_labels": "null_routing_only_synthetic_bernoulli" if labels_null else "measured",
           "label_seeds_per_window": seeds if labels_null else None, "reference_scenario": ref,
           "oracle_renewal_rate": scen[ref]["oracle_renewal_rate"], "controllers": scen[ref]["controllers"],
           "baselines": scen[ref]["baselines"], "scenarios": scen,
           "acceptance_sensitivity_table": {"alphas": list(ALPHAS), "rows": table,
                                            "caveat": ROUTING_ONLY_CAVEAT if labels_null else None},
           "domain_go": ok, "go_gate_scenarios": gate_keys}
    return rec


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
        m = dec & (rows["sample_id"] == sid)
        idx = np.nonzero(m)[0]
        idx = idx[np.argsort(rows["pos"][idx], kind="stable")]
        if idx.size >= 2:
            raw = rows["acc"][idx]
            out.append(Window(ids[idx], raw == 1, acc_null=bool(np.all(raw == ACC_NULL))))
    return out


def find_shards(manifest_entry: dict, roots) -> Path | None:
    want = manifest_entry["ids"]["sha256"]
    for root in roots:
        root = Path(root)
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


_BIG_STR = re.compile(r"^-?\d{12,19}$")


def find_big_numbers(obj, path: str = "$") -> list:
    """Paths holding ints >= 1e11 or 12-19 digit numeric strings (forbidden in receipts)."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int):
        return [path] if abs(obj) >= 10 ** 11 else []
    if isinstance(obj, str):
        return [path] if _BIG_STR.match(obj) else []
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in find_big_numbers(v, f"{path}.{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in find_big_numbers(v, f"{path}[{i}]")]
    return []


def strip_timing(obj):
    """Copy without wall-clock fields (for determinism comparisons)."""
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items()
                if k not in TIMING_KEYS and k not in ("max_controller_overhead_us_per_step", "content_sha256")}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def go_nogo(domains: dict) -> tuple:
    ok = [d for d in domains.values() if d.get("status", "").startswith("OK")]
    if not ok or len(ok) != len(domains):
        return "NO_GO", "not every domain produced numbers (BLOCKED)"
    fails = [k for k, d in domains.items() if not d["domain_go"]]
    if fails:
        return "NO_GO", f"GO_RULE failed in domain(s): {', '.join(fails)}"
    return "GO", "GO_RULE satisfied in every domain"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--trace-dir", action="append", default=[], help="domain=DIR (overrides search)")
    ap.add_argument("--search-root", action="append", type=Path, default=None)
    ap.add_argument("--pred-k", type=int, default=12)
    ap.add_argument("--label-seeds", type=int, default=LABEL_SEEDS)
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text())
    cm = CostModel()
    explicit = dict(x.split("=", 1) for x in a.trace_dir)
    roots = a.search_root or [a.manifest.parent, *DEFAULT_SEARCH_ROOTS]
    doc = {"task_id": "DS41-VERIFY-4-COST-CONTROLLER-SPEC-1", "phase": "P5", "date": "2026-12-04",
           "kind": "offline_exact_routing_only_controller_replay", "model": man.get("model"),
           "manifest": str(a.manifest), "manifest_sha256": sha256_file(a.manifest),
           "cost_model": cm.__dict__, "d_max": D_MAX, "pred_k": a.pred_k, "controllers": list(CONTROLLERS),
           "baselines": {"no_spec": "d=0 every step, no draft cost and no sunk d=0 latency",
                         "static_specfit": "fixed d* in 0..D_MAX selected on the TRAIN split only (d*=0 == no_spec)"},
           "oracle": "retrospective optimal-depth path (Dinkelbach + DP, exact max renewal rate)",
           "depth_choice_regret": "mean per-cycle V*(t) - Q*(t, d_chosen) under the oracle's final lambda (token units)",
           "held_out": "leave-one-window-out over decode windows (zero-training controllers start cold; static "
                       "SpecFit's d* is fit on the train fold); pooled over folds",
           "controller_overhead": "time.perf_counter_ns around depth()+hot()+observe() per step (pure Python)",
           "extra_sync_audit": "controller reads outside the verify batch rows t..t+d (or of raw labels) counted",
           "alphas": list(ALPHAS), "go_rule": GO_RULE, "domains": {}}
    status = "OK"
    for dom in ("prose", "code"):
        ent = man[f"{dom}_manifest"]
        rec = {"ids_sha256_expected": ent["ids"]["sha256"], "rows_sha256_expected": ent["rows_sha256"]}
        d = Path(explicit[dom]) if dom in explicit else find_shards(ent, roots)
        if d is None or not (d / "routing_trace.ids.i16").exists():
            rec["status"] = "BLOCKED_TRACE_BINARIES_NOT_RETAINED"
            rec["searched_roots"] = [str(r) for r in ([explicit[dom]] if dom in explicit else roots)]
            status = "BLOCKED_TRACE_BINARIES_NOT_RETAINED"
            doc["domains"][dom] = rec
            continue
        ids_sha, rows_sha = sha256_file(d / "routing_trace.ids.i16"), sha256_file(d / "routing_trace.rows.bin")
        rec.update(trace_dir=str(d), ids_sha256=ids_sha, rows_sha256=rows_sha)
        if ids_sha != ent["ids"]["sha256"] or rows_sha != ent["rows_sha256"]:
            rec["status"] = "BLOCKED_SHA256_MISMATCH"
            status = "BLOCKED_SHA256_MISMATCH"
            doc["domains"][dom] = rec
            continue
        wins = load_windows(d, ent)
        n_acc_rows = int(sum(w.acc.sum() for w in wins))
        null = bool(wins) and all(w.acc_null for w in wins)
        rec.update(decode_windows=len(wins), decode_rows=int(sum(w.T for w in wins)), accepted_label_rows=n_acc_rows,
                   acceptance_labels_null=null)
        if not wins or (n_acc_rows == 0 and not null):
            rec["status"] = "BLOCKED_NO_ACCEPTANCE_LABELS"
            status = "BLOCKED_NO_ACCEPTANCE_LABELS" if status == "OK" else status
            doc["domains"][dom] = rec
            continue
        rec.update(evaluate_domain(wins, cm, int(ent["layers"][0]["top_k"]), a.pred_k, a.label_seeds),
                   status="OK_ROUTING_ONLY_SYNTHETIC_ACCEPTANCE" if null else "OK")
        if null and status == "OK":
            status = "OK_ROUTING_ONLY_SYNTHETIC_ACCEPTANCE"
        doc["domains"][dom] = rec
    doc["status"] = status
    verdict, why = go_nogo(doc["domains"])
    doc["go_nogo_verdict"] = verdict
    doc["go_nogo_reason"] = why
    doc["go_nogo_scope"] = "gates any runtime integration or trained-predictor work for P5"
    if status.startswith("OK_ROUTING_ONLY"):
        doc["routing_only_caveat"] = ROUTING_ONLY_CAVEAT
    if not status.startswith("OK"):
        doc["note"] = ("No controller numbers emitted: the RT-10 shard binaries pinned by the manifest sha256 were not "
                       "found/valid. Re-run with --trace-dir prose=DIR --trace-dir code=DIR once retained.")
    big = find_big_numbers(doc)
    if big:
        raise ValueError(f"forbidden >=1e11 ints / 12-19 digit numeric strings at {big[:5]}")
    doc["content_sha256"] = canonical_sha(doc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": status, "go_nogo_verdict": verdict, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
