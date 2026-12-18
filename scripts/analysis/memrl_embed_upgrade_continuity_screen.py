#!/usr/bin/env python3
"""MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1 (J2): closed-form embedding alignment screen.

Real-data run reads ONLY copies of the MemRL stores under COPY_DIR (never the live
episodic.db / skills.db).  Pure-numpy core; faiss is imported lazily in the loader.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import resource
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

COPY_DIR = Path("/mnt/raid0/llm/tmp/s2-j2-memrl-copy")
LIVE_ROOT = Path("/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory")
OLD_SRC = LIVE_ROOT / "sessions.pre-eg2-20261213T194022Z-f00d3f"
NEW_SRC = LIVE_ROOT / "sessions"
EG2_MANIFEST = Path("/mnt/raid0/llm/tmp/eg2-migration-20261213/manifest-20261213T194022Z-f00d3f.json")
N_CAL_GRID = (10, 30, 100, 300, 1000)
N_QUERIES = 1000
TOPK = 10
SEED = 20261218
BOOT_N = 1000
MIN_CORPUS = 10000
HIGH_Q = 0.5
GATES = {
    "ndcg_lb": -0.01,
    "route_lb_pp": -1.0,
    "critical_miss_delta": 0,
    "p95_ms": 1.0,
    "cost_speedup": 2.0,
    "shuffled_margin": 0.05,
}
ALIGN_METHODS = ("rank_limited_procrustes", "ridge_regression")
ORIENTATIONS = ("query_to_old", "old_to_new")
DIGIT_RUN = re.compile(r"(?<![0-9A-Za-z])\d{12,19}(?![0-9A-Za-z])")


# ----------------------------------------------------------------------------- utils
def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def problem_key(context: str | None) -> str | None:
    """Normalised objective hash (planner-context suffix stripped); None if unusable."""
    try:
        obj = json.loads(context or "").get("objective")
    except (ValueError, AttributeError, TypeError):
        return None
    if not obj or not isinstance(obj, str):
        return None
    obj = obj.split("### Planner Context")[0].strip().lower()
    if not obj:
        return None
    return hashlib.sha256(re.sub(r"\s+", " ", obj).encode()).hexdigest()[:16]


def r6(x):
    """Recursively round floats to <= 6 decimals."""
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6)
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r6(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def pii_scan(text: str) -> list[str]:
    return DIGIT_RUN.findall(text)


# ----------------------------------------------------------------------------- split
def build_split(meta: list[dict], n_queries: int = N_QUERIES, n_cal: int = 1000, seed: int = SEED,
                min_corpus: int = MIN_CORPUS) -> dict:
    """Temporal + problem-disjoint split over rows [{idx,key,created_at,action_type,...}].

    Queries: the n_queries problem keys whose FIRST appearance is latest (earliest row each).
    Earlier pool: rows with created_at < T (T = earliest first-seen among queries).
    Calibration: n_cal distinct earlier keys (one row each); corpus: earlier routing rows
    whose key is not a calibration key.
    """
    first: dict[str, str] = {}
    for m in meta:
        k = m["key"]
        if k is None:
            continue
        if k not in first or m["created_at"] < first[k]:
            first[k] = m["created_at"]
    order = sorted(first.items(), key=lambda kv: (kv[1], kv[0]))
    if len(order) < n_queries:
        raise ValueError("not enough problem keys for held-out queries")
    q_keys = [k for k, _ in order[-n_queries:]]
    t_cut = first[q_keys[0]]
    qset = set(q_keys)
    by_key: dict[str, list[dict]] = {}
    for m in meta:
        if m["key"] in qset:
            by_key.setdefault(m["key"], []).append(m)
    queries = [min(by_key[k], key=lambda m: (m["created_at"], m["idx"])) for k in q_keys]
    earlier = [m for m in meta if m["key"] is not None and m["created_at"] < t_cut]
    rng = np.random.default_rng(seed)
    pool: dict[str, dict] = {}
    for m in sorted(earlier, key=lambda m: (m["created_at"], m["idx"])):
        if m["action_type"] == "routing":
            pool.setdefault(m["key"], m)
    pool_keys = sorted(pool)
    if len(pool_keys) < n_cal:
        raise ValueError("not enough earlier keys for calibration pool")
    perm = rng.permutation(len(pool_keys))[:n_cal]
    cal_keys = {pool_keys[i] for i in perm}
    cal = [pool[pool_keys[i]] for i in perm]  # permutation order => nested subsets
    corpus = [m for m in earlier if m["action_type"] == "routing" and m["key"] not in cal_keys]
    if len(corpus) < min_corpus:
        raise ValueError(f"retrieval corpus {len(corpus)} < {min_corpus}")
    return {"queries": queries, "cal": cal, "corpus": corpus, "t_cut": t_cut}


def validate_split(split: dict, n_queries: int = N_QUERIES) -> dict:
    """Leakage validator: raises AssertionError on any violation."""
    q, c, k = split["queries"], split["cal"], split["corpus"]
    qk = {m["key"] for m in q}
    ck = {m["key"] for m in c}
    kk = {m["key"] for m in k}
    qi = {m["idx"] for m in q}
    ci = {m["idx"] for m in c}
    ki = {m["idx"] for m in k}
    assert len(q) == n_queries and len(qk) == n_queries, "queries must be distinct problems"
    assert not (qk & kk), "problem-key leakage: queries vs corpus"
    assert not (qk & ck), "problem-key leakage: queries vs calibration"
    assert not (ck & kk), "problem-key leakage: calibration vs corpus"
    assert not (qi & (ci | ki)) and not (ci & ki), "row-index overlap"
    assert len(ck) == len(c), "calibration pairs must be distinct problems"
    t = split["t_cut"]
    assert all(m["created_at"] >= t for m in q), "query not strictly later than cutoff"
    assert all(m["created_at"] < t for m in c + k), "corpus/cal not earlier than cutoff"
    return {
        "n_queries": len(q), "n_cal_pool": len(c), "n_corpus": len(k),
        "key_overlap_query_corpus": 0, "key_overlap_query_cal": 0, "key_overlap_cal_corpus": 0,
        "row_overlap": 0, "t_cut": t,
    }


def query_validity(m: dict) -> bool:
    return bool(m["action_type"] == "routing" and m["outcome"] in ("success", "failure") and m["action"])


# ----------------------------------------------------------------------------- aligners
def fit_procrustes(xs: np.ndarray, yd: np.ndarray) -> dict:
    """Centered orthogonal Procrustes (partial isometry), rank <= min(n-1, ds, dd)."""
    n = xs.shape[0]
    mu_s, mu_d = xs.mean(0), yd.mean(0)
    xc, yc = xs - mu_s, yd - mu_d
    u, s, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    rank = int(min(n - 1, xs.shape[1], yd.shape[1]))
    rank = max(rank, 1)
    w = (u[:, :rank] @ vt[:rank]).astype(np.float32)
    return {"W": w, "mu_s": mu_s.astype(np.float32), "mu_d": mu_d.astype(np.float32), "rank": rank}


def fit_ridge(xs: np.ndarray, yd: np.ndarray, n_lambda: int = 25) -> dict:
    """Centered closed-form ridge; lambda by GCV on calibration only."""
    n = xs.shape[0]
    mu_s, mu_d = xs.mean(0), yd.mean(0)
    xc, yc = (xs - mu_s).astype(np.float64), (yd - mu_d).astype(np.float64)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    keep = s > 1e-8 * max(s[0], 1e-12)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    uty = u.T @ yc
    resid0 = float((yc**2).sum() - (uty**2).sum())
    best = None
    for lam in np.logspace(-6, 2, n_lambda) * float(s[0] ** 2):
        shrink = lam / (s**2 + lam)  # (I-H) on U-subspace
        rss = resid0 + float(((shrink[:, None] * uty) ** 2).sum())
        tr_h = float((s**2 / (s**2 + lam)).sum())
        gcv = n * rss / max(n - tr_h, 1e-6) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, lam)
    lam = best[1]
    w = vt.T @ ((s / (s**2 + lam))[:, None] * uty)
    return {"W": w.astype(np.float32), "mu_s": mu_s.astype(np.float32),
            "mu_d": mu_d.astype(np.float32), "lambda": float(lam), "rank": int(len(s))}


def apply_affine(fit: dict, x: np.ndarray) -> np.ndarray:
    return l2norm((np.asarray(x, dtype=np.float32) - fit["mu_s"]) @ fit["W"] + fit["mu_d"])


def pad_or_trunc(x: np.ndarray, d: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] >= d:
        return x[:, :d]
    return np.concatenate([x, np.zeros((x.shape[0], d - x.shape[1]), np.float32)], axis=1)


def make_mapper(method: str, xs_cal: np.ndarray, yd_cal: np.ndarray, seed: int = 0):
    """Return (transform_fn, info).  Shuffled variants break pairing with a fixed permutation."""
    d_dst = yd_cal.shape[1]
    if method == "unaligned":
        return (lambda x: l2norm(pad_or_trunc(x, d_dst))), {"rank": 0}
    if method == "mean_shift":
        shift = yd_cal.mean(0) - pad_or_trunc(xs_cal, d_dst).mean(0)
        return (lambda x: l2norm(pad_or_trunc(x, d_dst) + shift)), {"rank": 0}
    base = method.replace("shuffled_", "")
    if method.startswith("shuffled_"):
        perm = np.random.default_rng(seed + 7919).permutation(len(yd_cal))
        yd_cal = yd_cal[perm]
    fit = fit_procrustes(xs_cal, yd_cal) if base == "rank_limited_procrustes" else fit_ridge(xs_cal, yd_cal)
    info = {"rank": fit["rank"]}
    if "lambda" in fit:
        info["lambda"] = fit["lambda"]
    return (lambda x: apply_affine(fit, x)), {**info, "fit": fit}


# ----------------------------------------------------------------------------- retrieval + metrics
def topk_ids(q: np.ndarray, corpus: np.ndarray, k: int = TOPK, chunk: int = 256) -> np.ndarray:
    out = np.empty((q.shape[0], k), dtype=np.int64)
    for s in range(0, q.shape[0], chunk):
        sim = q[s:s + chunk] @ corpus.T
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(sim, part, axis=1)
        out[s:s + chunk] = np.take_along_axis(part, np.argsort(-ps, axis=1), axis=1)
    return out


def ndcg_recall(gold: np.ndarray, cand: np.ndarray, k: int = TOPK) -> tuple[np.ndarray, np.ndarray]:
    """Graded nDCG@k with rel=(k+1-rank)/k over gold top-k; recall@k = overlap/k."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rel_g = (k + 1 - np.arange(1, k + 1)) / k
    idcg = float((rel_g * disc).sum())
    nd = np.zeros(gold.shape[0])
    rc = np.zeros(gold.shape[0])
    for i in range(gold.shape[0]):
        pos = {int(g): r for r, g in enumerate(gold[i])}
        dcg = 0.0
        hit = 0
        for r, c in enumerate(cand[i]):
            g = pos.get(int(c))
            if g is not None:
                dcg += rel_g[g] * disc[r]
                hit += 1
        nd[i] = dcg / idcg
        rc[i] = hit / k
    return nd, rc


def route_outcomes(top: np.ndarray, sims: np.ndarray, c_action: np.ndarray, c_q: np.ndarray,
                   q_action: list[str], q_outcome: list[str], q_valid: np.ndarray,
                   top_route: int = 5, high_q: float = HIGH_Q) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Q-weighted vote over top-5.  success: pred==true; failure: pred!=true.
    critical miss: valid success query, pred wrong, top-1 retrieved q >= high_q.
    Invalid/abstaining queries stay in the denominator as incorrect, non-critical."""
    n = top.shape[0]
    ok = np.zeros(n)
    crit = np.zeros(n)
    preds: list[str] = []
    for i in range(n):
        votes: dict[str, float] = {}
        for j in range(top_route):
            a = c_action[top[i, j]]
            votes[a] = votes.get(a, 0.0) + float(max(c_q[top[i, j]], 0.0)) * float(max(sims[i, j], 0.0))
        pred = max(votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
        preds.append(pred)
        if not q_valid[i]:
            continue
        if q_outcome[i] == "success":
            good = pred == q_action[i]
            ok[i] = float(good)
            if not good and float(c_q[top[i, 0]]) >= high_q:
                crit[i] = 1.0
        else:
            ok[i] = float(pred != q_action[i])
    return ok, crit, preds


def paired_bootstrap(delta: np.ndarray, n_boot: int = BOOT_N, seed: int = SEED) -> dict:
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[idx].mean(1)
    return {"mean": float(delta.mean()), "lb95": float(np.percentile(means, 2.5)),
            "ub95": float(np.percentile(means, 97.5))}


def latency_ms(fn, d_src: int, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    xs = l2norm(rng.standard_normal((n, d_src)).astype(np.float32))
    for i in range(20):
        fn(xs[i:i + 1])
    t = np.empty(n)
    for i in range(n):
        a = time.perf_counter()
        fn(xs[i:i + 1])
        t[i] = (time.perf_counter() - a) * 1e3
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "n_calls": n}


# ----------------------------------------------------------------------------- decision
def decide(candidates: list[dict], shuffled_best_ndcg: dict, cost_speedup: float,
           leakage_ok: bool = True) -> dict:
    """Each candidate: orientation, n_cal, method, ndcg_mean, ndcg_delta_lb, route_delta_lb_pp,
    critical_miss_delta, p95_ms.  GO iff some candidate clears every gate."""
    rows = []
    for c in candidates:
        sh = shuffled_best_ndcg.get((c["orientation"], c["n_cal"]), 0.0)
        g = {
            "ndcg_lb": c["ndcg_delta_lb"] >= GATES["ndcg_lb"],
            "route_lb": c["route_delta_lb_pp"] >= GATES["route_lb_pp"],
            "critical_miss": c["critical_miss_delta"] <= GATES["critical_miss_delta"],
            "latency": c["p95_ms"] <= GATES["p95_ms"],
            "cost": cost_speedup >= GATES["cost_speedup"],
            "shuffled_margin": c["ndcg_mean"] > sh + GATES["shuffled_margin"],
            "leakage": bool(leakage_ok),
        }
        rows.append({**{k: c[k] for k in ("orientation", "n_cal", "method")}, "gates": g,
                     "passes_all": all(g.values())})
    passing = [r for r in rows if r["passes_all"]]
    return {"verdict": "GO" if passing else "DROP", "n_candidates": len(rows),
            "n_passing": len(passing), "passing": passing[:5],
            "gate_pass_counts": {k: sum(1 for r in rows if r["gates"][k]) for k in
                                 ("ndcg_lb", "route_lb", "critical_miss", "latency", "cost",
                                  "shuffled_margin", "leakage")}}


# ----------------------------------------------------------------------------- real data
def snapshot_stores(copy_dir: Path = COPY_DIR) -> dict:
    """Copy (read-only source) store artifacts; hash them.  Live DBs opened mode=ro only."""
    import shutil
    man = {}
    for tag, src in (("old", OLD_SRC), ("new", NEW_SRC)):
        d = copy_dir / tag
        d.mkdir(parents=True, exist_ok=True)
        for fn in ("embeddings.faiss", "id_map.npy", "embedding_model.json"):
            if (src / fn).exists() and not (d / fn).exists():
                shutil.copy2(src / fn, d / fn)
        if not (d / "episodic.db").exists():
            a = sqlite3.connect(f"file:{src / 'episodic.db'}?mode=ro", uri=True)
            b = sqlite3.connect(str(d / "episodic.db"))
            a.backup(b)
            b.close()
            a.close()
        for p in sorted(d.iterdir()):
            if p.is_file():
                man[f"{tag}/{p.name}"] = {"sha256": sha256_file(p), "mb": round(p.stat().st_size / 1e6, 3)}
    return man


def load_pairs(copy_dir: Path = COPY_DIR):
    import faiss  # lazy: unit tests run without faiss

    out = {}
    for tag in ("old", "new"):
        idx = faiss.read_index(str(copy_dir / tag / "embeddings.faiss"))
        ids = np.load(copy_dir / tag / "id_map.npy", allow_pickle=True)
        out[tag] = (idx.reconstruct_n(0, idx.ntotal).astype(np.float32), [str(i) for i in ids])
    old_x, old_ids = out["old"]
    new_x, new_ids = out["new"]
    new_pos = {u: i for i, u in enumerate(new_ids)}
    common = [(i, new_pos[u]) for i, u in enumerate(old_ids) if u in new_pos]
    ids = [old_ids[i] for i, _ in common]
    xo = old_x[[i for i, _ in common]]
    xn = new_x[[j for _, j in common]]
    db = sqlite3.connect(f"file:{copy_dir / 'old' / 'episodic.db'}?mode=ro", uri=True)
    rows = {r[0]: r for r in db.execute(
        "select id,action,action_type,context,outcome,q_value,created_at from memories")}
    db.close()
    meta = []
    for n, u in enumerate(ids):
        r = rows.get(u)
        if r is None:
            continue
        meta.append({"idx": n, "id": u, "action": r[1], "action_type": r[2], "key": problem_key(r[3]),
                     "outcome": r[4], "q_value": float(r[5] or 0.0), "created_at": r[6]})
    return xo, xn, meta


def evaluate(xo, xn, split, n_cal_grid=N_CAL_GRID, seed=SEED, raw_rows=None, lat_calls=1000) -> dict:
    q, cal, corpus = split["queries"], split["cal"], split["corpus"]
    qi = np.array([m["idx"] for m in q])
    ci = np.array([m["idx"] for m in corpus])
    cal_i = np.array([m["idx"] for m in cal])
    c_action = np.array([m["action"] for m in corpus], dtype=object)
    c_q = np.array([m["q_value"] for m in corpus], dtype=np.float32)
    q_action = [m["action"] for m in q]
    q_out = [m["outcome"] for m in q]
    q_valid = np.array([query_validity(m) for m in q])
    qid = [m["id"] for m in q]
    old_c, new_c = l2norm(xo[ci]), l2norm(xn[ci])
    old_q, new_q = l2norm(xo[qi]), l2norm(xn[qi])
    gold = topk_ids(new_q, new_c)

    def score(top_idx, q_vecs, c_vecs):
        sims = np.einsum("qd,qkd->qk", q_vecs, c_vecs[top_idx])
        return route_outcomes(top_idx, sims, c_action, c_q, q_action, q_out, q_valid)

    g_sims = np.einsum("qd,qkd->qk", new_q, new_c[gold])
    g_ok, g_crit, g_pred = route_outcomes(gold, g_sims, c_action, c_q, q_action, q_out, q_valid)
    results: dict = {"gold": {"route_acc": float(g_ok.mean()), "critical_misses": int(g_crit.sum())}}
    cands = []
    shuffled_best: dict = {}

    def record(orient, n_cal, method, top_idx, q_vecs, c_vecs, extra):
        nd, rc = ndcg_recall(gold, top_idx)
        ok, crit, preds = score(top_idx, q_vecs, c_vecs)
        b_nd = paired_bootstrap(nd - 1.0 if method != "full_reembed_eg2" else nd - nd, seed=seed)
        b_rt = paired_bootstrap((ok - g_ok) * 100.0, seed=seed)
        entry = {
            "orientation": orient, "n_cal": n_cal, "method": method,
            "ndcg_mean": float(nd.mean()), "recall_mean": float(rc.mean()),
            "ndcg_delta_vs_full": b_nd, "route_acc": float(ok.mean()),
            "route_delta_pp_vs_full": b_rt, "critical_misses": int(crit.sum()),
            "critical_miss_delta": int(crit.sum() - g_crit.sum()), **extra,
        }
        if raw_rows is not None:
            for i in range(len(qid)):
                raw_rows.append({"orientation": orient, "n_cal": n_cal, "method": method, "qid": qid[i],
                                 "valid": bool(q_valid[i]), "ndcg": round(float(nd[i]), 6),
                                 "recall": round(float(rc[i]), 6), "route_ok": int(ok[i]),
                                 "critical_miss": int(crit[i]), "pred": preds[i],
                                 "top1": int(top_idx[i, 0]), "top1_gold": int(gold[i, 0])})
        return entry

    flat = []
    flat.append(record("native", 0, "full_reembed_eg2", gold, new_q, new_c, {}))
    old_top = topk_ids(old_q, old_c)
    flat.append(record("native", 0, "old_bge_native", old_top, old_q, old_c, {}))
    shuf_methods = ("shuffled_rank_limited_procrustes", "shuffled_ridge_regression")
    methods = ("unaligned", "mean_shift", "rank_limited_procrustes", "ridge_regression") + shuf_methods
    for orient in ORIENTATIONS:
        src_q, src_c = (new_q, None) if orient == "query_to_old" else (None, old_c)
        # pairs for fitting: source->dest
        s_cal, d_cal = (l2norm(xn[cal_i]), l2norm(xo[cal_i])) if orient == "query_to_old" else \
            (l2norm(xo[cal_i]), l2norm(xn[cal_i]))
        for n_cal in n_cal_grid:
            for method in methods:
                t0 = time.perf_counter()
                fn, info = make_mapper(method, s_cal[:n_cal], d_cal[:n_cal], seed=seed)
                fit_s = time.perf_counter() - t0
                if orient == "query_to_old":
                    qv, cv = fn(src_q), old_c
                    xfm_s = 0.0
                else:
                    t1 = time.perf_counter()
                    cv, qv = fn(src_c), new_q
                    xfm_s = time.perf_counter() - t1
                top_idx = topk_ids(qv, cv)
                lat = latency_ms(fn, s_cal.shape[1], n=lat_calls) if method in ALIGN_METHODS else None
                ex = {"rank": info.get("rank"), "fit_s": fit_s, "corpus_transform_s": xfm_s}
                if "lambda" in info:
                    ex["lambda"] = info["lambda"]
                if lat:
                    ex["latency"] = lat
                    ex["matrix_bytes_mb"] = s_cal.shape[1] * d_cal.shape[1] * 4 / 1e6
                e = record(orient, n_cal, method, top_idx, qv, cv, ex)
                flat.append(e)
                if method.startswith("shuffled_"):
                    key = (orient, n_cal)
                    shuffled_best[key] = max(shuffled_best.get(key, 0.0), e["ndcg_mean"])
                if method in ALIGN_METHODS:
                    cands.append({"orientation": orient, "n_cal": n_cal, "method": method,
                                  "ndcg_mean": e["ndcg_mean"], "ndcg_delta_lb": e["ndcg_delta_vs_full"]["lb95"],
                                  "route_delta_lb_pp": e["route_delta_pp_vs_full"]["lb95"],
                                  "critical_miss_delta": e["critical_miss_delta"],
                                  "p95_ms": lat["p95_ms"], "fit_s": fit_s, "xfm_s": xfm_s})
    results["rows"] = flat
    results["candidates"] = cands
    results["shuffled_best_ndcg"] = shuffled_best
    results["n_valid"] = int(q_valid.sum())
    results["query_ids"] = qid
    return results


def cost_accounting(cands: list[dict], n_corpus_total: int, xo: np.ndarray) -> dict:
    """Adapter update cost vs full EG2 re-embed (wall time from manifest timestamps)."""
    man = json.loads(EG2_MANIFEST.read_text())
    run_id = man["run_id"]
    t0 = datetime.strptime(run_id.split("-")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    t1 = datetime.strptime(man["created_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    full_s = (t1 - t0).total_seconds()
    texts = man["embedding"]["texts"]
    per_text_s = full_s / texts
    # time a full-store corpus transform (old->new, 1024->256) on 4 cores
    rng = np.random.default_rng(1)
    w = rng.standard_normal((xo.shape[1], 256)).astype(np.float32)
    a = time.perf_counter()
    _ = l2norm(xo @ w)
    corpus_xfm_s = time.perf_counter() - a
    out = {"full_reembed_wall_s": full_s, "full_reembed_texts": texts,
           "full_reembed_requests": man["embedding"]["requests"],
           "full_reembed_gguf_mb": man["gguf"]["bytes"] / 1e6,
           "full_reembed_new_store_mb": man["units"][0]["new_files"]["embeddings.faiss"]["bytes"] / 1e6,
           "full_store_corpus_transform_s": corpus_xfm_s, "n_store_vectors": int(xo.shape[0]),
           "basis": "wall = created_utc - run_id start (upper bound incl. validation); runtime CPU -t 2",
           "per_n_cal": {}}
    fits = {}
    for c in cands:
        fits.setdefault((c["orientation"], c["n_cal"], c["method"]), c["fit_s"])
    for n_cal in N_CAL_GRID:
        fit_s = max(v for (o, n, m), v in fits.items() if n == n_cal)
        embed_s = n_cal * per_text_s  # new-model embeddings of the calibration docs
        total = embed_s + fit_s + corpus_xfm_s
        out["per_n_cal"][str(n_cal)] = {"calib_embed_s": embed_s, "fit_s": fit_s,
                                        "total_adapter_update_s": total,
                                        "speedup_vs_full": full_s / total}
    out["min_speedup_over_grid"] = min(v["speedup_vs_full"] for v in out["per_n_cal"].values())
    return out


def run_real(args) -> dict:
    t_start = time.perf_counter()
    manifest = snapshot_stores()
    xo, xn, meta = load_pairs()
    split = build_split(meta)
    leak = validate_split(split)
    raw: list[dict] = []
    res = evaluate(xo, xn, split, raw_rows=raw)
    cost = cost_accounting(res["candidates"], len(meta), xo)
    dec = decide(res["candidates"], res["shuffled_best_ndcg"], cost["min_speedup_over_grid"], True)
    raw_path = COPY_DIR / "j2_per_query_raw.jsonl.gz"
    with gzip.open(raw_path, "wt") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    mem = json.loads((COPY_DIR / "new" / "embedding_model.json").read_text())
    n_valid = res["n_valid"]
    rows = res["rows"]
    best = max((r for r in rows if r["method"] in ALIGN_METHODS), key=lambda r: r["ndcg_mean"])
    receipt = {
        "schema": "memrl-embed-upgrade-continuity-screen/v1", "id": "MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1",
        "task": "J2", "verdict": dec["verdict"], "decision": dec, "gates": GATES,
        "seed": SEED, "bootstrap_resamples": BOOT_N,
        "stores": {"old_model": "BGE-large-en-v1.5 (assumed legacy)", "old_dim": int(xo.shape[1]),
                   "new_model": mem.get("arm_id"), "new_dim": int(xn.shape[1]),
                   "new_revision": mem.get("revision"), "paired_vectors": int(xo.shape[0]),
                   "artifact_manifest": manifest, "copy_dir": str(COPY_DIR)},
        "split": {**leak, "n_total": N_QUERIES, "n_valid": n_valid,
                  "n_invalid_or_abstain": N_QUERIES - n_valid, "n_cal_pool": len(split["cal"]),
                  "n_cal_grid": list(N_CAL_GRID), "n_corpus": len(split["corpus"]),
                  "query_rule": "last-first-seen 1000 problem keys, earliest row each",
                  "corpus_rule": "earlier routing rows, calibration keys removed"},
        "gold": res["gold"], "results": rows, "best_aligned": {k: best[k] for k in
                                                              ("orientation", "n_cal", "method", "ndcg_mean")},
        "cost": cost,
        "raw_outputs": {"path": str(raw_path), "sha256": sha256_file(raw_path), "lines": len(raw),
                        "queries_per_cell": N_QUERIES,
                        "n_failure_rows_route_wrong": int(sum(1 for r in raw if not r["route_ok"])),
                        "n_critical_miss_rows": int(sum(r["critical_miss"] for r in raw))},
        "resources": {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "run_wall_s": time.perf_counter() - t_start,
                      "pinning": "taskset -c 24-27, OPENBLAS_NUM_THREADS=4"},
        "caveats": [
            "Legacy and EG2 vectors come from the same texts; objective-hash disjointness is the leakage guard.",
            "Adapter latency measured on single-vector transforms; old_to_new has no query-time adapter.",
            "full re-embed wall time is an upper bound from manifest timestamps, runtime CPU -t 2.",
        ],
    }
    receipt = r6(receipt)
    text = json.dumps(receipt, indent=1, default=str)
    assert not pii_scan(text), "12-19 digit run in receipt"
    Path(args.output_json).write_text(text + "\n")
    md = render_md(receipt)
    assert not pii_scan(md), "12-19 digit run in markdown"
    Path(args.output_md).write_text(md)
    return receipt


def render_md(r: dict) -> str:
    d = r["decision"]
    L = [f"# {r['id']} (J2) — verdict: **{r['verdict']}**", "",
         f"Paired vectors: {r['stores']['paired_vectors']} (old {r['stores']['old_dim']}d -> new {r['stores']['new_dim']}d). "
         f"Queries n_total={r['split']['n_total']}, n_valid={r['split']['n_valid']}, "
         f"n_invalid_or_abstain={r['split']['n_invalid_or_abstain']}; corpus={r['split']['n_corpus']}; "
         f"cal pool={r['split']['n_cal_pool']}; zero key overlap (validated).", "",
         f"Gate pass counts over {d['n_candidates']} aligned candidates: {d['gate_pass_counts']}", "",
         "| orient | n_cal | method | nDCG@10 | recall@10 | dNDCG LB95 | route acc | dRoute LB95 pp | crit miss d |",
         "|---|---|---|---|---|---|---|---|---|"]
    for x in r["results"]:
        L.append(f"| {x['orientation']} | {x['n_cal']} | {x['method']} | {x['ndcg_mean']:.4f} | "
                 f"{x['recall_mean']:.4f} | {x['ndcg_delta_vs_full']['lb95']:.4f} | {x['route_acc']:.4f} | "
                 f"{x['route_delta_pp_vs_full']['lb95']:.2f} | {x['critical_miss_delta']} |")
    c = r["cost"]
    L += ["", f"Cost: full EG2 re-embed {c['full_reembed_wall_s']:.0f}s ({c['full_reembed_texts']} texts); "
          f"min adapter-update speedup over grid {c['min_speedup_over_grid']:.1f}x.",
          f"Raw per-query: `{r['raw_outputs']['path']}` sha256 `{r['raw_outputs']['sha256']}` "
          f"({r['raw_outputs']['lines']} lines).", "", f"Best aligned: {r['best_aligned']}.",
          "", "Caveats: " + " ".join(r["caveats"]), ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-real", action="store_true")
    ap.add_argument("--output-json", default="data/s2-dec18-audit-recovery-20261218/MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1.json")
    ap.add_argument("--output-md", default="data/s2-dec18-audit-recovery-20261218/MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1.md")
    args = ap.parse_args()
    if not args.run_real:
        ap.error("pass --run-real")
    rec = run_real(args)
    print(rec["verdict"], rec["decision"]["gate_pass_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
