#!/usr/bin/env python3
"""DF2-LAT-VITERBI-OFFLINE: zero-training selectors over the captured DFlash2 top-16 lattice (CPU only).

Lattice dump semantics (src/models/dflash.cpp df2_lat_dump_op): per slot, scores[pred*K+succ] = unary[succ] + pair,
slot 0's rows are identical (anchor predecessor). Greedy (arm B) = prefix-first argmax of scores[pred], pred0 = 0,
ties -> lowest index. Window rule identical to df2_lat_diag.score_request (n_predict clamp, anchor resync).

Arms: A unary argmax; B greedy (must match server draft_n_accepted on all requests, else VOID);
V(alpha) exact Viterbi max sum(unary + alpha*pair); E(T) exact expected-accepted-length DP with
p_t(j|i) = softmax_j(scores_t[i]/T), V_t(i) = max_j p(j|i)(1+V_{t+1}(j)); tree(K) = oracle tau when verifying
K root-branching paths (top-K slot-0 candidates by score, each continued with greedy) -- max accepted over paths.
alpha / T are tuned on dev and evaluated on holdout; bootstrap 95% CI (requests resampled) on holdout.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
RUN = "/mnt/raid0/llm/tmp/df2-lat-20261203-221523"
OUT = "/mnt/raid0/llm/epyc-inference-research/data/c26-campaign-20261130/DF2-LAT-VITERBI-OFFLINE.json"
N_MAX, K = 7, 16
ALPHAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
TEMPS = (0.25, 0.5, 1.0, 2.0, 4.0)
TREES = (2, 4)


def lattice(st):
    U = np.array([s["unary"] for s in st["slots"]], dtype=np.float64)            # [S,K]
    S = np.array([s["scores"] for s in st["slots"]], dtype=np.float64).reshape(len(U), K, K)
    return U, S - U[:, None, :], S                                               # unary, pair, total


def greedy(S, start=0, first=None):
    path, pred = [], start
    for t in range(len(S)):
        j = first if (t == 0 and first is not None) else int(np.argmax(S[t, pred]))  # argmax -> lowest idx tie
        path.append(j)
        pred = j
    return path


def viterbi(U, P, alpha):
    W = U[:, None, :] + alpha * P                                                # [S,pred,succ]
    best = W[0, 0].copy()
    back = []
    for t in range(1, len(W)):
        cand = best[:, None] + W[t]
        back.append(np.argmax(cand, axis=0))
        best = cand.max(axis=0)
    j = int(np.argmax(best))
    path = [j]
    for b in reversed(back):
        j = int(b[j])
        path.append(j)
    return path[::-1]


def exp_len(S, T):
    Z = S / T
    Z = Z - Z.max(axis=2, keepdims=True)
    Pr = np.exp(Z)
    Pr /= Pr.sum(axis=2, keepdims=True)                                          # p(succ|pred)
    n = len(S)
    V = np.zeros(K)
    arg = [None] * n
    for t in range(n - 1, -1, -1):
        cand = Pr[t] * (1.0 + V[None, :])
        arg[t] = np.argmax(cand, axis=1)
        V = cand.max(axis=1)
    path, pred = [], 0
    for t in range(n):
        pred = int(arg[t][pred])
        path.append(pred)
    return path


def prefix(path_ids, ver):
    n = 0
    for c, v in zip(path_ids, ver):
        if c != v:
            break
        n += 1
    return n


def arms_for(st):
    U, P, S = lattice(st)
    ids = [s["ids"] for s in st["slots"]]
    to_ids = lambda p: [ids[t][j] for t, j in enumerate(p)]
    out = {"A": [[ids[t][int(np.argmax(U[t]))] for t in range(len(U))]], "B": [to_ids(greedy(S))]}
    for a in ALPHAS:
        out[f"V{a}"] = [to_ids(viterbi(U, P, a))]
    for T in TEMPS:
        out[f"E{T}"] = [to_ids(exp_len(S, T))]
    order = list(np.argsort(-S[0, 0], kind="stable"))
    for k in TREES:
        out[f"tree{k}"] = [to_ids(greedy(S, first=int(j))) for j in order[:k]]
    return out


def score_request(steps, gen, n_predict):
    p, acc = 0, {}
    n, b_acc = 0, 0
    for st in steps:
        if p >= len(gen):
            break
        if gen[p] != st["anchor"]:
            q = next((j for j in range(p, len(gen)) if gen[j] == st["anchor"]), None)
            if q is None:
                continue
            p = q
        ver = gen[p + 1:p + 1 + max(0, min(N_MAX, n_predict - (p + 1) - 1))]
        if not ver:
            break
        chosen = st["chosen"][:len(ver)]
        ab = prefix(chosen, ver)
        arms = arms_for(st)
        n += 1
        b_acc += ab
        acc.setdefault("Bdump", 0)
        acc["Bdump"] += ab + 1
        acc.setdefault("B_recompute_mismatch", 0)
        acc["B_recompute_mismatch"] += arms["B"][0][:len(ver)] != chosen
        for name, paths in arms.items():
            acc[name] = acc.get(name, 0) + max(prefix(pp[:len(ver)], ver) for pp in paths) + 1
        acc["C16"] = acc.get("C16", 0) + prefix([v if v in s["ids"] else -1 for s, v in zip(st["slots"], ver)], ver) + 1
        p += ab + 1
    return n, b_acc, acc


def tau(rows, arm):
    n = sum(r["n"] for r in rows)
    return sum(r["acc"].get(arm, 0) for r in rows) / n if n else float("nan")


def boot(rows, arm, reps, seed=20261203):
    rng = random.Random(seed)
    ts, rs = [], []
    for _ in range(reps):
        smp = [rows[rng.randrange(len(rows))] for _ in rows]
        ta, tb = tau(smp, arm), tau(smp, "B")
        ts.append(ta)
        rs.append(ta / tb - 1)
    ts.sort(); rs.sort()
    lo, hi = int(0.025 * reps), min(reps - 1, int(0.975 * reps))
    return [ts[lo], ts[hi]], [rs[lo], rs[hi]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=RUN)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    data = (rd / "lattice.jsonl").read_bytes()
    reqs = [json.loads(l) for l in (rd / "requests.jsonl").read_text().splitlines() if l.strip()]
    rows, parity_fail = [], []
    for rq in reqs:
        steps = [json.loads(l) for l in data[rq["off0"]:rq["off1"]].decode().splitlines() if l.strip()]
        n, b_acc, acc = score_request(steps, rq["tokens"], a.n_predict)
        srv = rq["timings"].get("draft_n_accepted")
        ok = srv is not None and int(srv) == b_acc and rq["error"] is None and acc.get("B_recompute_mismatch", 0) == 0
        if not ok:
            parity_fail.append({"id": rq["id"], "server": srv, "replay": b_acc,
                                "recompute_mismatch": acc.get("B_recompute_mismatch")})
        rows.append({"split": rq["split"], "id": rq["id"], "n": n, "acc": acc, "parity": ok})
        print(f"{rq['id']}: steps={n} parity={ok}", file=sys.stderr, flush=True)
    dev = [r for r in rows if r["split"] == "dev" and r["n"]]
    hold = [r for r in rows if r["split"] == "holdout" and r["n"]]
    arms = [k for k in rows[0]["acc"] if k not in ("Bdump", "B_recompute_mismatch")]
    res = {s: {arm: tau(rr, arm) for arm in arms} for s, rr in (("dev", dev), ("holdout", hold))}
    best_a = max(ALPHAS, key=lambda x: res["dev"][f"V{x}"])
    best_t = max(TEMPS, key=lambda x: res["dev"][f"E{x}"])
    sel = {"A": "A", "B": "B", "viterbi_dev_tuned": f"V{best_a}", "explen_dev_tuned": f"E{best_t}",
           "tree2": "tree2", "tree4": "tree4", "oracle_C16": "C16"}
    hold_ci = {}
    for lab, arm in sel.items():
        ci, rel = boot(hold, arm, a.bootstrap)
        hold_ci[lab] = {"arm": arm, "tau": res["holdout"][arm], "tau_boot95": ci,
                        "rel_vs_B": res["holdout"][arm] / res["holdout"]["B"] - 1, "rel_vs_B_boot95": rel,
                        "headroom_captured": (res["holdout"][arm] - res["holdout"]["B"]) /
                                             (res["holdout"]["C16"] - res["holdout"]["B"])}
    doc = {"schema": "df2-lat-viterbi-offline-v1", "updated_at": datetime.now(timezone.utc).isoformat(),
           "run_dir": str(rd), "n_predict": a.n_predict, "n_max": N_MAX, "top_k": K,
           "parity": {"requests": len(rows), "pass": sum(r["parity"] for r in rows), "failures": parity_fail},
           "verdict_valid": not parity_fail,
           "tree_note": "treeK: K paths sharing nothing but the anchor (K*7 draft nodes: 14 / 28), slot-0 top-K by "
                        "score, greedy continuation; tau = 1 + max accepted over paths (verifier oracle-free: "
                        "tree verify picks the longest accepted branch exactly)",
           "dev_tuned": {"alpha": best_a, "T": best_t},
           "tau_all_arms": res, "holdout_selected": hold_ci,
           "per_request": [{"split": r["split"], "id": r["id"], "n": r["n"], "parity": r["parity"],
                            **{k: r["acc"][k] for k in sel.values()}} for r in rows]}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"parity": doc["parity"]["pass"], "dev_tuned": doc["dev_tuned"],
                      "dev": {k: round(res["dev"][v], 3) for k, v in sel.items()},
                      "holdout": {k: [round(v["tau"], 3), [round(x, 3) for x in v["rel_vs_B_boot95"]],
                                      round(v["headroom_captured"], 3)] for k, v in hold_ci.items()},
                      "all_holdout": {k: round(v, 3) for k, v in res["holdout"].items()}}, indent=0))


if __name__ == "__main__":
    main()
