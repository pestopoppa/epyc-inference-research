#!/usr/bin/env python3
"""SPEC-STOP-EQ7-1: offline replay of the cost-aware draft-stop rule (intake-2876 Eq 7).

Pure numpy/stdlib, no model, no server. Ported from scripts/speculative/spec_stop_eq7_replay.py
(research 9a05b4840) into a testable, ruff-clean module that emits the c26 campaign receipt.

Step 1  C(K) = a + b*K + c*E_union(K) by OLS on CAFE-2 r2 native verify timings (24 threads,
        widths 1..9 rows = K+1); E_union = mean per-layer routed-expert union from the census.
        Futility if R^2 (per-width medians) < 0.9.
Calib   served-context verify scale s and per-drafted-token MTP cost d from CAFE-1-SERVED-T
        time-phase requests: predicted_ms = s * R * C(Kbar) + d * draft_n.
Step 2  On CAFE-1-SERVED-T A0 (D=4) dist captures, each round gives draft probs p1..p4 and the
        accepted length a. Policy K yields min(a, K) + 1 tokens for d*K + s*C(K) ms. Fixed p_min:
        K = leading run of p_i >= p_min. Eq 7: K* = argmin_K (d*K + s*C(K)) / E[tokens | K],
        E[tokens | K] = 1 + sum_{i<=K} prod_{j<=i} p_j. Tasks split 50/50 by seeded hash; on the
        held-out half, task-level bootstrap of the tok/s ratio Eq7 / fixed.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence

import numpy as np

KMAX = 4
RULES: list = ["eq7", 0.0, 0.5, 0.75]
DEF_CAFE1 = "/mnt/raid0/llm/tmp/ak-cafe1-served-t-cpu-20261123-r2/out"
DEF_CAFE2 = "/mnt/raid0/llm/tmp/inf50-runs-20261107/cafe2-verify-cost-native-r2/out"
DEF_OUT = "data/c26-campaign-20261130/SPEC-STOP-EQ7-1.json"


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def ols_fit(X: np.ndarray, y: np.ndarray) -> dict:
    """OLS with R^2 and RMSE."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"coef": coef, "r2": r2, "rmse": float(np.sqrt(ss_res / len(y)))}


def fit_cost_model(widths: np.ndarray, ms: np.ndarray, e_union: dict[int, float]) -> dict:
    """Fit C(K)=a+b*K+c*E_union on raw cells and on per-width medians (K = width - 1)."""
    widths = np.asarray(widths, dtype=int)
    ms = np.asarray(ms, dtype=float)
    X = np.c_[np.ones(len(widths)), widths - 1, [e_union[int(w)] for w in widths]]
    cells = ols_fit(X, ms)
    ws = sorted(set(widths.tolist()))
    med = np.array([np.median(ms[widths == w]) for w in ws])
    Xm = np.c_[np.ones(len(ws)), np.array(ws) - 1, [e_union[w] for w in ws]]
    m = ols_fit(Xm, med)
    a, b, c = (float(v) for v in m["coef"])
    return {
        "a_ms": a, "b_ms_per_K": b, "c_ms_per_expert": c,
        "r2_medians": m["r2"], "rmse_medians_ms": m["rmse"],
        "r2_cells": cells["r2"], "rmse_cells_ms": cells["rmse"],
        "cells_coef": [float(v) for v in cells["coef"]], "n_cells": len(ms),
        "widths": ws, "median_ms": med.tolist(), "e_union": {str(w): e_union[w] for w in ws},
    }


def make_cost(fit: dict) -> Callable[[float], float]:
    ws = np.array(fit["widths"], dtype=float)
    eu = np.array([fit["e_union"][str(w)] for w in fit["widths"]])

    def cost(K: float) -> float:
        return fit["a_ms"] + fit["b_ms_per_K"] * K + fit["c_ms_per_expert"] * float(np.interp(K, ws - 1, eu))

    return cost


def expected_tokens(p: Sequence[float], K: int) -> float:
    return 1.0 + float(np.cumprod(np.asarray(p[:K], dtype=float)).sum()) if K > 0 else 1.0


def eq7_k(p: Sequence[float], round_cost: Callable[[int], float], kmax: int = KMAX) -> int:
    """Eq 7: K* = argmin_K round_cost(K) / E[tokens | K] (ties -> smallest K)."""
    vals = [round_cost(K) / expected_tokens(p, K) for K in range(kmax + 1)]
    return int(np.argmin(vals))


def pmin_k(p: Sequence[float], pmin: float, kmax: int = KMAX) -> int:
    K = 0
    while K < kmax and p[K] >= pmin:
        K += 1
    return K


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    """num/den: (n_tasks, 2) arrays of (tokens, ms). Ratio of pooled tok/s, task-level resample."""
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    a = num[idx].sum(1)
    b = den[idx].sum(1)
    r = (a[:, 0] / a[:, 1]) / (b[:, 0] / b[:, 1])
    point = float((num[:, 0].sum() / num[:, 1].sum()) / (den[:, 0].sum() / den[:, 1].sum()))
    return {"ratio": point, "gain_pct": (point - 1) * 100,
            "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def verdict(vs_by_temp: dict[str, dict[str, dict]], futility: bool) -> str:
    """KEEP: gain>=3% & CI lo>1 vs every fixed p_min at both T. CLOSE: vs strongest fixed,
    gain<1% & CI hi<1.02 at both T. Else INCONCLUSIVE."""
    if futility:
        return "FUTILITY (step-1 R^2 < 0.9)"
    allv = [v for d in vs_by_temp.values() for v in d.values()]
    if all(v["gain_pct"] >= 3 and v["ci95"][0] > 1.0 for v in allv):
        return "KEEP candidate"
    best = [min(d.values(), key=lambda v: v["ratio"]) for d in vs_by_temp.values()]
    if all(v["gain_pct"] < 1 and v["ci95"][1] < 1.02 for v in best):
        return "CLOSE"
    return "INCONCLUSIVE"


def load_cafe2(cafe2_dir: str) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    with open(os.path.join(cafe2_dir, "RESULT.json")) as fh:
        res = json.load(fh)
    eu = {int(k): float(v) for k, v in res["stats"]["mean_layer_union"].items()}
    w, y = [], []
    with open(os.path.join(cafe2_dir, "results.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("mode") != "full" or r.get("threads") != 24 or "rows" not in r:
                continue
            if r["unit_id"].startswith("timing-i0"):  # warm-up
                continue
            w.append(r["rows"])
            y.append(r["ns"] / 1e6)
    return np.array(w), np.array(y), eu


def calibrate(cost: Callable[[float], float], cafe1_dir: str) -> dict:
    rows, ys = [], []
    with open(os.path.join(cafe1_dir, "results.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("phase") != "time":
                continue
            for q in r["requests"]:
                R = q["predicted_n"] - q["draft_n_accepted"]
                if R <= 0:
                    continue
                rows.append([R * cost(q["draft_n"] / R), q["draft_n"]])
                ys.append(q["predicted_ms"])
    X, y = np.array(rows), np.array(ys)
    f = ols_fit(X, y)
    coef = np.maximum(f["coef"], 0)
    pred = X @ coef
    r2 = 1 - float(((y - pred) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    return {"s": float(coef[0]), "d_ms": float(coef[1]), "r2": r2, "n_requests": len(y)}


def load_rounds(cap_dir: str, T: str) -> tuple[list[str], dict[str, list]]:
    tasks: dict[str, list] = {}
    files = sorted(glob.glob(os.path.join(cap_dir, f"cap-dist-b*-T{T}-A0.jsonl")))
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r["k"] != "round" or r["n_draft"] != KMAX:
                    continue
                p = [{e[0]: e[2] for e in r["mtp_top"][i]}.get(t, 0.0) for i, t in enumerate(r["chain"])]
                tasks.setdefault(f"{os.path.basename(f)}:{r['task']}", []).append((p, len(r["acc"]) - 1))
    return files, tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cafe1-out", default=DEF_CAFE1)
    ap.add_argument("--cafe2-out", default=DEF_CAFE2)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args(argv)

    out: dict = {"schema": "spec-stop-eq7-1.v2", "box": "SPEC-STOP-EQ7-1", "inputs": {}, "missing_inputs": []}
    need = [os.path.join(a.cafe2_out, "RESULT.json"), os.path.join(a.cafe2_out, "results.jsonl"),
            os.path.join(a.cafe1_out, "results.jsonl"), os.path.join(a.cafe1_out, "capture")]
    out["missing_inputs"] = [p for p in need if not os.path.exists(p)]
    if out["missing_inputs"]:
        out["verdict"] = "INCONCLUSIVE"
        out["verdict_basis"] = "required input(s) missing on disk; no data fabricated"
    else:
        for p in need[:3]:
            out["inputs"][p] = sha256(p)
        fit = fit_cost_model(*load_cafe2(a.cafe2_out))
        fit["futility"] = bool(fit["r2_medians"] < 0.9)
        cost = make_cost(fit)
        cal = calibrate(cost, a.cafe1_out)

        def round_cost(K: float) -> float:
            return cal["d_ms"] * K + cal["s"] * cost(K)

        out["step1"] = {"model": "C(K)=a+b*K+c*E_union(K) ms, 24t, CAFE-2 r2 native", **fit}
        out["calibration"] = cal
        out["temps"] = {}
        rng = np.random.default_rng(a.seed)
        for T in ("0.3", "1.0"):
            files, tasks = load_rounds(os.path.join(a.cafe1_out, "capture"), T)
            for f in files:
                out["inputs"][f] = sha256(f)
            if not tasks:
                out["missing_inputs"].append(os.path.join(a.cafe1_out, "capture", f"cap-dist-b*-T{T}-A0.jsonl"))
                continue
            names = sorted(tasks)
            held = [n for n in names if int(hashlib.sha256(f"{a.seed}:{n}".encode()).hexdigest(), 16) % 2 == 1]

            def stats(rule, held=held, tasks=tasks):
                res = []
                for n in held:
                    tok = ms = 0.0
                    for p, acc in tasks[n]:
                        K = eq7_k(p, round_cost) if rule == "eq7" else pmin_k(p, rule)
                        tok += min(acc, K) + 1
                        ms += round_cost(K)
                    res.append((tok, ms))
                return np.array(res)

            st = {str(r): stats(r) for r in RULES}
            tps = {k: float(v[:, 0].sum() / v[:, 1].sum() * 1000) for k, v in st.items()}
            vs = {f"p_min={r}": bootstrap_ratio(st["eq7"], st[str(r)], a.boot, rng) for r in RULES[1:]}
            khist = np.bincount([eq7_k(p, round_cost) for n in held for p, _ in tasks[n]], minlength=KMAX + 1)
            out["temps"][T] = {"n_tasks": len(names), "n_heldout": len(held),
                               "n_rounds_heldout": int(sum(len(tasks[n]) for n in held)),
                               "modelled_tok_s": tps, "eq7_K_hist": khist.tolist(), "vs_fixed": vs}
        if len(out["temps"]) < 2:
            out["verdict"] = "INCONCLUSIVE"
            out["verdict_basis"] = "capture files missing for a temperature"
        else:
            out["verdict"] = verdict({T: v["vs_fixed"] for T, v in out["temps"].items()}, fit["futility"])
            out["verdict_basis"] = "KEEP vs every fixed p_min; CLOSE vs strongest fixed p_min (min ratio)"
        out["bootstrap"] = {"n": a.boot, "seed": a.seed, "unit": "task", "split": "sha256(seed:task)%2==1 held out"}
        out["limits"] = ["modelled, not measured, tok/s",
                         "C(K) shape from one 7-token prompt (CAFE-2 r2), scaled to served ctx by s",
                         "E_union near-collinear with K; c not separately identifiable"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out.get(k) for k in ("missing_inputs", "verdict")}))
    for T, v in out.get("temps", {}).items():
        print(T, json.dumps(v["vs_fixed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
