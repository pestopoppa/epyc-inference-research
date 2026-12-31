#!/usr/bin/env python3
"""SPEC-TUNDRA-ADAPTIVE-WIDTH-AND-ANS-1: offline zero-GPU replay (pure CPU).

Policies: Tundra calibrated position-acceptance width (0..7, MIT Tundra@d421e099),
llama.cpp #33429/#34109 ANS online verify-time pricing, complete-step DFlash2-vs-MTP
picker, fixed n_max=7, and CAFE-3/SPEC-CONF.1 confidence-threshold baseline.
All adaptive policies pay an explicit shape-transition / HIP-graph-rebuild penalty.

DATA SOURCE: no raw per-step 624-trace file is archived under data/ (only summaries:
data/dec8-intake/SPEC-WIDTH-468-MI210-db4588bf2.json and
data/c26-campaign-20261204/INF50-QWEN4-DFLASH2-AND-SPECFIT-CONTROLLER-1.json).
We therefore use a documented fallback generator: 624 seeded synthetic traces whose
cost curve is fit to the measured MI210 ms/round (plain 26.52, w4 37.77, w6 42.0,
w8 46.27) and whose acceptance is calibrated to measured accept rates; the >2048-token
bucket applies the 40.2% acceptance drop. The receipt records this (data_source=fallback).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

MAX_W = 7
N_TRACES = 624
STEPS = 48
LONG_CTX = 2048
LONG_DROP = 0.402
VERIFY_BASE_MS = 26.52
VERIFY_ROW_MS = 2.8  # fit: (46.27-26.52)/7 ~ 2.8
DF2_DRAFT_FIXED_MS = 3.0
DF2_DRAFT_ROW_MS = 0.15
MTP_DRAFT_ROW_MS = 1.3
MTP_MAX_W = 3  # structural AL ceiling 4.0
TRANSITION_MS = 6.0  # HIP graph rebuild on verify-shape change
ANS_MENU = (4, 7)
SOURCES = [
    "data/dec8-intake/SPEC-WIDTH-468-MI210-db4588bf2.json",
    "data/c26-campaign-20261204/INF50-QWEN4-DFLASH2-AND-SPECFIT-CONTROLLER-1.json",
]


def verify_ms(k: int) -> float:
    return VERIFY_BASE_MS + VERIFY_ROW_MS * k


def draft_ms(k: int, family: str = "df2") -> float:
    if k == 0:
        return 0.0
    if family == "mtp":
        return MTP_DRAFT_ROW_MS * k
    return DF2_DRAFT_FIXED_MS + DF2_DRAFT_ROW_MS * k


def expected_tokens(p: list[float], k: int) -> float:
    """E[tokens] = 1 + sum_{j<k} prod_{i<=j} p_i (bonus token + chained accepts)."""
    e, c = 1.0, 1.0
    for j in range(k):
        c *= p[j]
        e += c
    return e


def tundra_width(p, prev, penalty=TRANSITION_MS, family="df2", max_w=MAX_W):
    """argmax_k E[tok(k)] / (draft+verify+transition penalty if shape changes)."""
    best, best_v = 0, -1.0
    for k in range(0, max_w + 1):
        pen = penalty if (prev is not None and k != prev) else 0.0
        v = expected_tokens(p, k) / (draft_ms(k, family) + verify_ms(k) + pen)
        if v > best_v + 1e-12:
            best, best_v = k, v
    return best


def gen_traces(n=N_TRACES, seed=20261231):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ctx = rng.choice([512, 1024, 1536, 2048, 3072, 4096, 6144, 8192])
        base = min(0.9, max(0.3, rng.gauss(0.68, 0.08)))
        decay = rng.uniform(0.90, 0.97)
        scale = (1 - LONG_DROP) if ctx > LONG_CTX else 1.0
        p = [min(0.98, base * (decay ** j) * scale) for j in range(MAX_W)]
        pm = [min(0.95, max(0.1, rng.gauss(0.5, 0.05))) * (0.85 if ctx > LONG_CTX else 1.0)] * MTP_MAX_W
        out.append({"id": i, "ctx": ctx, "p_df2": p, "p_mtp": pm, "seed": rng.randrange(2**31)})
    return out


class Est:
    """Online per-position acceptance estimator (EMA of observed accept/trial)."""

    def __init__(self, n, prior=0.6, a=0.15):
        self.p, self.a = [prior] * n, a

    def update(self, k, acc):
        for j in range(k):
            if acc >= j:  # position j was reached
                self.p[j] += self.a * ((1.0 if acc > j else 0.0) - self.p[j])


def _sample_accept(rng, p, k):
    n = 0
    while n < k and rng.random() < p[n]:
        n += 1
    return n


def run_policy(trace, policy, penalty=TRANSITION_MS):
    rng = random.Random(trace["seed"])
    est_df, est_mtp = Est(MAX_W), Est(MTP_MAX_W, 0.5)
    ring = {}  # ANS measured cycle-time EMA per verify width
    prev, tok, ms, trans = None, 0.0, 0.0, 0
    for _ in range(STEPS):
        fam, k = "df2", MAX_W
        if policy == "fixed7":
            pass
        elif policy == "tundra":
            k = tundra_width(est_df.p, prev, penalty)
        elif policy == "cafe3":
            cum, k = 1.0, 0
            for j in range(MAX_W):  # confidence threshold, cost-blind, no hysteresis
                cum *= est_df.p[j]
                if cum >= 0.30:
                    k = j + 1
        elif policy == "ans":
            best_v = -1.0
            for w in ANS_MENU:
                t = ring.get(w, draft_ms(w) + verify_ms(w))
                pen = penalty if (prev is not None and w != prev) else 0.0
                phat = [min(0.99, x * 1.1) for x in est_df.p]  # uncalibrated drafter probs
                v = expected_tokens(phat, w) / (t + pen)
                if v > best_v:
                    best_v, k = v, w
        elif policy == "picker":
            cands = [("df2", tundra_width(est_df.p, prev, penalty, "df2", MAX_W)),
                     ("mtp", tundra_width(est_mtp.p, prev, penalty, "mtp", MTP_MAX_W))]
            def score(c):
                f, w = c
                p = est_df.p if f == "df2" else est_mtp.p
                pen = penalty if (prev is not None and w != prev) else 0.0
                return expected_tokens(p, w) / (draft_ms(w, f) + verify_ms(w) + pen)
            fam, k = max(cands, key=score)
        pen = penalty if (prev is not None and k != prev) else 0.0
        trans += 1 if pen else 0
        p_true = trace["p_df2"] if fam == "df2" else trace["p_mtp"]
        acc = _sample_accept(rng, p_true, k)
        cyc = draft_ms(k, fam) + verify_ms(k) * (1 + rng.uniform(-0.03, 0.03))
        tok += acc + 1
        ms += cyc + pen
        (est_df if fam == "df2" else est_mtp).update(k, acc)
        if k:
            ring[k] = cyc if k not in ring else ring[k] + 0.2 * (cyc - ring[k])
        prev = k
    return {"tok": tok, "ms": ms, "tps": 1000 * tok / ms, "transitions": trans}


def oracle_tps(trace):
    best = 0.0
    for fam, p, mw in (("df2", trace["p_df2"], MAX_W), ("mtp", trace["p_mtp"], MTP_MAX_W)):
        for k in range(mw + 1):
            best = max(best, 1000 * expected_tokens(p, k) / (draft_ms(k, fam) + verify_ms(k)))
    return best


POLICIES = ["fixed7", "cafe3", "tundra", "ans", "picker"]


def _mean(x):
    return sum(x) / len(x) if x else 0.0


def _ci(x):
    if len(x) < 2:
        return 0.0
    m = _mean(x)
    return 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def replay(traces, penalty=TRANSITION_MS):
    res = {p: [run_policy(t, p, penalty) for t in traces] for p in POLICIES}
    orc = [oracle_tps(t) for t in traces]
    long_idx = [i for i, t in enumerate(traces) if t["ctx"] > LONG_CTX]
    summ = {}
    for p, rs in res.items():
        tps = [r["tps"] for r in rs]
        reg = [o - v for o, v in zip(orc, tps)]
        lt = [tps[i] for i in long_idx]
        summ[p] = {
            "mean_tps": _mean(tps), "mean_regret_tps": _mean(reg),
            "mean_transitions": _mean([r["transitions"] for r in rs]),
            "long_ctx_mean_tps": _mean(lt),
        }
    paired = {}
    for p in POLICIES:
        for base in ("fixed7", "cafe3"):
            if p == base:
                continue
            d = [res[p][i]["tps"] - res[base][i]["tps"] for i in range(len(traces))]
            dl = [d[i] for i in long_idx]
            paired[f"{p}_vs_{base}"] = {
                "delta_tps_mean": _mean(d), "delta_tps_ci95": _ci(d),
                "delta_pct": 100 * _mean(d) / summ[base]["mean_tps"],
                "long_ctx_delta_pct": 100 * _mean(dl) / summ[base]["long_ctx_mean_tps"],
                "regret_reduction_tps": summ[base]["mean_regret_tps"] - summ[p]["mean_regret_tps"],
            }
    return summ, paired


def gate(summ, paired, min_gain_pct=3.0):
    best = max(("tundra", "ans", "picker"), key=lambda p: paired[f"{p}_vs_fixed7"]["delta_pct"])
    a, b = paired[f"{best}_vs_fixed7"], paired[f"{best}_vs_cafe3"]
    ok = (a["delta_pct"] >= min_gain_pct and a["delta_tps_mean"] - a["delta_tps_ci95"] > 0
          and b["delta_tps_mean"] > 0 and a["long_ctx_delta_pct"] >= 0
          and summ[best]["mean_transitions"] < STEPS / 2)
    return {"verdict": "GO" if ok else "DROP", "best_policy": best,
            "delta_pct_vs_fixed7": a["delta_pct"], "delta_pct_vs_cafe3": b["delta_pct"],
            "long_ctx_delta_pct_vs_fixed7": a["long_ctx_delta_pct"],
            "criteria": f">= {min_gain_pct}% vs fixed7 (CI>0), > cafe3, no >2048 degradation, <{STEPS//2} transitions/trace"}


def build_receipt(penalty=TRANSITION_MS):
    traces = gen_traces()
    summ, paired = replay(traces, penalty)
    sweep = {}
    for pen in (0.0, 3.0, 6.0, 12.0):
        s, pr = replay(traces, pen)
        sweep[str(pen)] = {p: pr[f"{p}_vs_fixed7"]["delta_pct"] for p in ("tundra", "ans", "picker")}
    return {
        "task_id": "SPEC-TUNDRA-ADAPTIVE-WIDTH-AND-ANS-1", "tier": 1, "gpu": False,
        "data_source": "fallback_synthetic_generator_calibrated_to_summaries",
        "raw_624_trace_found": False, "trace_count": len(traces), "steps_per_trace": STEPS,
        "calibration_sources": SOURCES,
        "params": {"transition_ms": penalty, "verify_base_ms": VERIFY_BASE_MS,
                   "verify_row_ms": VERIFY_ROW_MS, "long_ctx_drop": LONG_DROP,
                   "long_ctx_threshold": LONG_CTX, "ans_menu": list(ANS_MENU)},
        "n_long_ctx_traces": sum(t["ctx"] > LONG_CTX for t in traces),
        "policies": summ, "paired": paired, "transition_penalty_sweep_delta_pct_vs_fixed7": sweep,
        "gate": gate(summ, paired),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/spec_tundra_adaptive_width_ans_20261231/receipt.json")
    ap.add_argument("--transition-ms", type=float, default=TRANSITION_MS)
    a = ap.parse_args(argv)
    r = build_receipt(a.transition_ms)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(json.dumps(r["gate"], indent=2))


if __name__ == "__main__":
    main()
