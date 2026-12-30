#!/usr/bin/env python3
"""MEM-WEAVE-8B-RELATIONAL-REPLAY-1: Weave-8B same/stance/order replay on frozen MemRL/SkillBank rooms.

License: eltokh7/weave-8b-v0.1 is CC-BY-NC-4.0 (non-commercial research only; cleared by operator 2026-12-30).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

MODEL_ID = "eltokh7/weave-8b-v0.1"
HERE = Path(__file__).resolve().parent
ROOMS_JSON = HERE / "frozen_memrl_skillbank_rooms.json"
RULE_SAME = "Same underlying strategy, rule, or duplicate memory entry"
RULE_STANCE = "Entry A supports or directly contradicts/conflicts with Entry B"
RULE_ORDER = "Higher utility, more reliable, and more broadly applicable operational strategy"
LICENSE = {"model": MODEL_ID, "license": "CC-BY-NC-4.0", "use": "non-commercial personal research lab only",
           "cleared_by": "operator 2026-12-30"}
NEG = {"not", "never", "no", "nothing", "without", "don't", "avoid", "dont"}
TOK = re.compile(r"[a-z0-9_]+")


# ---------------------------------------------------------------- backends
class DummyWeave:
    """Deterministic CPU backend: symmetric same, signed stance, skew-symmetric order."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def _tok(self, t):
        return set(TOK.findall(t.lower()))

    def _score(self, t):
        h = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
        return (h % 1000) / 1000.0

    def same(self, texts, rule=RULE_SAME, mode="fast"):
        n = len(texts)
        ts = [self._tok(t) for t in texts]
        P = np.eye(n)
        for i, j in itertools.combinations(range(n), 2):
            u = ts[i] | ts[j]
            P[i, j] = P[j, i] = len(ts[i] & ts[j]) / len(u) if u else 0.0
        return P

    def stance(self, texts, rule=RULE_STANCE, mode="fast"):
        n = len(texts)
        ts = [self._tok(t) for t in texts]
        S = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            u = ts[i] | ts[j]
            ov = len(ts[i] & ts[j]) / len(u) if u else 0.0
            flip = bool(ts[i] & NEG) != bool(ts[j] & NEG)
            S[i, j] = S[j, i] = -ov * (1.6 if mode == "deep" else 1.4) if flip else ov
        return np.clip(S, -1, 1)

    def order(self, texts, rule=RULE_ORDER, mode="fast"):
        s = np.array([self._score(t) for t in texts])
        P = 1 / (1 + np.exp(-(s[:, None] - s[None, :]) * 6))
        return {"matrix": P, "curl_ratio": 0.0}


class WeaveAdapter:
    """Real Weave wrapper matching keltokhy/weave Relation API (positional criterion, (N,N,3) stance)."""

    def __init__(self, w):
        self.w = w

    @staticmethod
    def _m(r):
        if isinstance(r, dict):
            r = r.get("matrix", r.get("probs"))
        elif hasattr(r, "matrix"):
            r = r.matrix
        return np.asarray(r, dtype=float)

    def same(self, texts, rule=RULE_SAME, mode="fast"):
        return self._m(self.w.same(texts, rule, mode=mode))

    def stance(self, texts, rule=RULE_STANCE, mode="fast"):
        arr = self._m(self.w.stance(texts, rule, mode=mode))
        # Weave Relation.matrix for stance is (N, N, 3) = [p_support, p_oppose, p_neither].
        # Convert to signed stance (p_support - p_oppose) in [-1, 1] so conflict = -S >= thr.
        if arr.ndim == 3 and arr.shape[-1] >= 2:
            return arr[:, :, 0] - arr[:, :, 1]
        return arr

    def order(self, texts, rule=RULE_ORDER, mode="fast"):
        r = self.w.order(texts, rule, mode=mode)
        curl = r.get("curl_ratio") if isinstance(r, dict) else getattr(r, "curl_ratio", None)
        return {"matrix": self._m(r), "curl_ratio": None if curl is None else float(curl)}


# ---------------------------------------------------------------- metrics
def align(P: np.ndarray, perm) -> np.ndarray:
    """P computed on texts[perm] -> original indexing (inverse permutation mapping)."""
    perm = np.asarray(perm)
    out = np.zeros_like(P)
    out[np.ix_(perm, perm)] = P
    return out


def pair_coverage(M: np.ndarray, lo=0.0, hi=1.0, signed=False):
    n = M.shape[0]
    req = n * (n - 1) // 2
    lo = -1.0 if signed else lo
    ev = bad = 0
    for i, j in itertools.combinations(range(n), 2):
        v = M[i, j]
        if np.isfinite(v) and lo - 1e-9 <= v <= hi + 1e-9:
            ev += 1
        else:
            bad += 1
    return req, ev, bad


def count_3cycles(P: np.ndarray) -> int:
    n = P.shape[0]
    A = P > 0.5
    c = 0
    for i, j, k in itertools.combinations(range(n), 3):
        if (A[i, j] and A[j, k] and A[k, i]) or (A[j, i] and A[k, j] and A[i, k]):
            c += 1
    return c


def cycle_rate(P: np.ndarray) -> float:
    n = P.shape[0]
    tri = math.comb(n, 3)
    return count_3cycles(P) / tri if tri else 0.0


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def f1_over_rooms(rooms, preds, label):
    """preds[room_id] = set of (i,j) i<j predicted positive."""
    tp = fp = fn = 0
    for r in rooms:
        gold = {(p["i"], p["j"]) for p in r["pairs"] if p["label"] == label}
        pr = preds[r["room_id"]]
        tp += len(gold & pr)
        fp += len(pr - gold)
        fn += len(gold - pr)
    return prf(tp, fp, fn)


def f1_joint(rooms, dup_preds, conf_preds):
    tp = fp = fn = 0
    for r in rooms:
        gold = {(p["i"], p["j"], p["label"]) for p in r["pairs"]}
        pr = {(i, j, "duplicate") for i, j in dup_preds[r["room_id"]]} | {(i, j, "conflict") for i, j in conf_preds[r["room_id"]]}
        tp += len(gold & pr)
        fp += len(pr - gold)
        fn += len(gold - pr)
    return prf(tp, fp, fn)


def thresh_pairs(M, thr, sign=1):
    n = M.shape[0]
    return {(i, j) for i, j in itertools.combinations(range(n), 2) if sign * M[i, j] >= thr}


def conflict_matrix_from_stance(S):
    return np.clip(-S, 0, 1)


# ---------------------------------------------------------------- baseline
def tfidf_matrix(texts):
    toks = [TOK.findall(t.lower()) for t in texts]
    df = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    n = len(texts)
    vecs = []
    for t in toks:
        v = {}
        for w in t:
            v[w] = v.get(w, 0) + 1
        v = {w: c * (math.log((1 + n) / (1 + df[w])) + 1) for w, c in v.items()}
        nm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({w: x / nm for w, x in v.items()})
    C = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        C[i, j] = C[j, i] = sum(x * vecs[j].get(w, 0.0) for w, x in vecs[i].items())
    return C, toks


def baseline_room(texts, dup_thr=0.75, conf_thr=0.45):
    C, toks = tfidf_matrix(texts)
    n = len(texts)
    dup = {(i, j) for i, j in itertools.combinations(range(n), 2) if C[i, j] >= dup_thr}
    conf = {(i, j) for i, j in itertools.combinations(range(n), 2)
            if conf_thr <= C[i, j] < dup_thr and (bool(set(toks[i]) & NEG) != bool(set(toks[j]) & NEG))}
    return dup, conf


def select_dedup(items, dup_pairs, k):
    """Q-preserving selection: greedy by Q desc, skip duplicates of already selected; Q values untouched."""
    dups = {}
    for i, j in dup_pairs:
        dups.setdefault(i, set()).add(j)
        dups.setdefault(j, set()).add(i)
    chosen = []
    for i in sorted(range(len(items)), key=lambda x: (-items[x]["q_value"], x)):
        if len(chosen) >= k:
            break
        if not (dups.get(i, set()) & set(chosen)):
            chosen.append(i)
    return chosen


def selection_stats(rooms, dup_preds, k=5):
    tot_q = base_q = 0.0
    gold_dup_left = 0
    for r in rooms:
        items = r["items"]
        sel = select_dedup(items, dup_preds[r["room_id"]], k)
        top = sorted(range(len(items)), key=lambda x: (-items[x]["q_value"], x))[:k]
        tot_q += sum(items[i]["q_value"] for i in sel)
        base_q += sum(items[i]["q_value"] for i in top)
        g = {(p["i"], p["j"]) for p in r["pairs"] if p["label"] == "duplicate"}
        gold_dup_left += sum(1 for i, j in g if i in sel and j in sel)
    return {"q_retained_ratio": tot_q / base_q if base_q else 1.0, "gold_dup_pairs_left_in_selection": gold_dup_left, "k": k}


# ---------------------------------------------------------------- replay
def _vram_gib():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2**30
    except (ImportError, RuntimeError):
        return 0.0
    return 0.0


def run_room(backend, texts, mode):
    return backend.same(texts, RULE_SAME, mode), backend.stance(texts, RULE_STANCE, mode), backend.order(texts, RULE_ORDER, mode)


def invariance(backend, texts, mode, base, seed):
    n = len(texts)
    rng = np.random.default_rng(seed)
    perms = {"reversed": list(range(n))[::-1], "random": list(rng.permutation(n))}
    Ps, Ss, Os = base
    res = {"same_diff": [], "stance_diff": [], "order_diff": [], "flips": 0, "decisions": 0}
    for perm in perms.values():
        texts_p = [texts[i] for i in perm]
        P2, S2, O2 = run_room(backend, texts_p, mode)
        P2, S2, O2m = align(P2, perm), align(S2, perm), align(O2["matrix"], perm)
        iu = np.triu_indices(n, 1)
        res["same_diff"] += list(np.abs(Ps[iu] - P2[iu]))
        res["stance_diff"] += list(np.abs(Ss[iu] - S2[iu]))
        om = np.asarray(Os["matrix"])
        res["order_diff"] += list(np.abs(om[iu] - O2m[iu]))
        for a, b in ((Ps, P2), (-Ss, -S2), (om, O2m)):
            res["flips"] += int(np.sum((a[iu] >= 0.5) != (b[iu] >= 0.5)))
            res["decisions"] += len(iu[0])
    return res


def evaluate(backend, rooms_obj, mode, seed=42, dup_thr=0.5, conf_thr=0.5):
    out = {"mode": mode}
    cov = {"requested_pairs": 0, "evaluated_pairs": 0, "unmatched_output_count": 0}
    lat, sym, skew, cyc, curl = [], [], [], [], []
    inv = {"same_diff": [], "stance_diff": [], "order_diff": [], "flips": 0, "decisions": 0}
    pred_dup, pred_conf = {}, {}
    all_rooms = rooms_obj["candidate_rooms"] + rooms_obj["adjudication_rooms"]
    for r in all_rooms:
        texts = [it["text"] for it in r["items"]]
        t0 = time.perf_counter()
        base = run_room(backend, texts, mode)
        lat.append((time.perf_counter() - t0) * 1000)
        P, S, O_res = base
        om = np.asarray(O_res["matrix"], dtype=float)
        for M, lo, signed in ((P, 0.0, False), (S, -1.0, True), (om, 0.0, False)):
            if M.shape != (len(texts), len(texts)):
                cov["unmatched_output_count"] += len(texts) * (len(texts) - 1) // 2
                cov["requested_pairs"] += len(texts) * (len(texts) - 1) // 2
                continue
            rq, ev, bad = pair_coverage(M, lo, 1.0, signed)
            cov["requested_pairs"] += rq
            cov["evaluated_pairs"] += ev
            cov["unmatched_output_count"] += bad
        iu = np.triu_indices(len(texts), 1)
        sym.append(float(np.max(np.abs(P - P.T))))
        skew.append(float(np.max(np.abs(om + om.T - 1)[iu])) if len(iu[0]) else 0.0)
        cyc.append(cycle_rate(np.nan_to_num(om, nan=0.5)))
        if O_res.get("curl_ratio") is not None:
            curl.append(O_res["curl_ratio"])
        d = invariance(backend, texts, mode, base, seed)
        for k in ("same_diff", "stance_diff", "order_diff"):
            inv[k] += d[k]
        inv["flips"] += d["flips"]
        inv["decisions"] += d["decisions"]
        if r["kind"] == "adjudication":
            pred_dup[r["room_id"]] = thresh_pairs(np.nan_to_num(P), dup_thr)
            pred_conf[r["room_id"]] = thresh_pairs(conflict_matrix_from_stance(np.nan_to_num(S)), conf_thr)
    cov["coverage_ratio"] = cov["evaluated_pairs"] / cov["requested_pairs"] if cov["requested_pairs"] else 0.0
    out["coverage"] = cov
    out["invariance"] = {
        "same_mean_abs_diff": float(np.mean(inv["same_diff"])), "same_max_abs_diff": float(np.max(inv["same_diff"])),
        "stance_mean_abs_diff": float(np.mean(inv["stance_diff"])),
        "order_mean_abs_diff": float(np.mean(inv["order_diff"])), "order_max_abs_diff": float(np.max(inv["order_diff"])),
        "same_symmetry_error_max": float(max(sym)), "order_skew_error_max": float(max(skew)),
        "swap_flip_rate": inv["flips"] / inv["decisions"] if inv["decisions"] else 0.0}
    out["cycles"] = {"cycle_rate_mean": float(np.mean(cyc)), "cycle_rate_max": float(np.max(cyc)),
                     "curl_ratio_mean": float(np.mean(curl)) if curl else None}
    out["latency_ms_per_room"] = {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))}
    out["peak_vram_gib"] = _vram_gib()
    adj = {s: [r for r in rooms_obj["adjudication_rooms"] if r["split"] == s] for s in ("dev", "heldout")}
    out["weave"] = {}
    for s, rs in adj.items():
        out["weave"][s] = {"duplicate": f1_over_rooms(rs, pred_dup, "duplicate"), "conflict": f1_over_rooms(rs, pred_conf, "conflict"),
                           "joint": f1_joint(rs, pred_dup, pred_conf), "selection": selection_stats(rs, pred_dup)}
    return out


def evaluate_baseline(rooms_obj):
    pd, pc = {}, {}
    for r in rooms_obj["adjudication_rooms"]:
        pd[r["room_id"]], pc[r["room_id"]] = baseline_room([it["text"] for it in r["items"]])
    res = {}
    for s in ("dev", "heldout"):
        rs = [r for r in rooms_obj["adjudication_rooms"] if r["split"] == s]
        res[s] = {"duplicate": f1_over_rooms(rs, pd, "duplicate"), "conflict": f1_over_rooms(rs, pc, "conflict"),
                  "joint": f1_joint(rs, pd, pc), "selection": selection_stats(rs, pd)}
    return res


def verdict(dup_f1, conf_f1, base_dup, base_conf, flip, cyc, unmatched):
    reasons = []
    if dup_f1 < base_dup + 0.05:
        reasons.append(f"duplicate_f1 {dup_f1:.3f} < baseline {base_dup:.3f} + 0.05")
    if conf_f1 < base_conf + 0.05:
        reasons.append(f"conflict_f1 {conf_f1:.3f} < baseline {base_conf:.3f} + 0.05")
    if flip > 0.05:
        reasons.append(f"swap_flip_rate {flip:.3f} > 0.05")
    if cyc > 0.05:
        reasons.append(f"cycle_rate {cyc:.3f} > 0.05")
    if unmatched != 0:
        reasons.append(f"unmatched_output_count {unmatched} != 0")
    return {"verdict": "DROP" if reasons else "GO", "reasons": reasons}


def decide(res, base):
    v = {}
    for mode, r in res.items():
        h = r["weave"]["heldout"]
        b = base["heldout"]
        v[mode] = verdict(h["duplicate"]["f1"], h["conflict"]["f1"], b["duplicate"]["f1"], b["conflict"]["f1"],
                          r["invariance"]["swap_flip_rate"], r["cycles"]["cycle_rate_mean"], r["coverage"]["unmatched_output_count"])
    best = "deep" if "deep" in v else next(iter(v))
    for m, vm in v.items():
        if vm["verdict"] == "GO":
            best = m
            break
    return {"per_mode": v, "verdict": v[best]["verdict"], "reasons": v[best]["reasons"], "decided_on_mode": best}


# ---------------------------------------------------------------- real model / export
def load_real():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/keltokhy/weave.git",
                           "huggingface_hub", "safetensors"])
    from huggingface_hub import HfApi
    info = HfApi().model_info(MODEL_ID, files_metadata=True)
    prov = {"hf_commit_sha": info.sha, "files": {s.rfilename: (getattr(getattr(s, "lfs", None), "sha256", None) or getattr(s, "blob_id", None))
                                                    for s in (info.siblings or [])}}
    from weave import Weave
    return WeaveAdapter(Weave.from_pretrained(MODEL_ID)), prov


def export(receipt, out_dir: Path, out_tar: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True, default=float))
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out_dir.glob("eval_receipt.json"))]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if out_tar:
        with tarfile.open(out_tar, "w:gz") as t:
            for n in ("eval_receipt.json", "SHA256SUMS"):
                t.add(out_dir / n, arcname=n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default=str(ROOMS_JSON))
    ap.add_argument("--out-dir", default="weave_out")
    ap.add_argument("--out-tar", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    rp = Path(a.rooms)
    if not rp.exists():
        rp = Path(__file__).resolve().parents[2] / "data" / "s4-mem-weave-8b-relational-replay-1" / "frozen_memrl_skillbank_rooms.json"
    rooms = json.loads(rp.read_text())
    if a.dry_run:
        backend, prov = DummyWeave(a.seed), {"hf_commit_sha": None, "files": {}, "note": "dry-run DummyWeave, no network"}
    else:
        backend, prov = load_real()
    res = {m: evaluate(backend, rooms, m, a.seed) for m in ("fast", "deep")}
    base = evaluate_baseline(rooms)
    dec = decide(res, base)
    receipt = {"task": "MEM-WEAVE-8B-RELATIONAL-REPLAY-1", "dry_run": a.dry_run, "license_governance": LICENSE,
               "provenance": prov, "rooms_sha256": rooms.get("sha256"), "weave": res, "baseline": base, "decision": dec,
               "thresholds": {"dup_prob": 0.5, "conflict_prob": 0.5}}
    export(receipt, Path(a.out_dir), Path(a.out_tar) if a.out_tar else None)
    print("[summary] " + json.dumps({"verdict": dec["verdict"], "reasons": dec["reasons"], "mode": dec["decided_on_mode"],
                                     "dry_run": a.dry_run}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
