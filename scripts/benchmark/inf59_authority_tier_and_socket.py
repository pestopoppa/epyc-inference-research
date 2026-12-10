#!/usr/bin/env python3
"""INF59-AUTHORITY-TIER-AND-SOCKET-SCREEN-1: authority-tier keep-set rule + SOCKET offline arm.

The tier-then-score ordering (protected > eligible > demoted, then the base score) is a port of
the rule in AuthorityKV (https://github.com/XingjianZhang-dev/AuthorityKV @ab87db4, Apache-2.0,
Xingjian Zhang). It is a reimplementation of the rule only, not the KVPress wrapper. Unlike
upstream, bad token offsets raise instead of being dropped, and kept indices are position-sorted.

SOCKET follows arXiv 2602.06283v3 Algorithms 1-3 (soft-collision score times value norm).

The screen reuses the loader and score_arm metrics of run_lod_screen.py on captured 27B Q/K/V:
  python inf59_authority_tier_and_socket.py --harness-dir DIR --out receipt.json --workers 4
The captured prompts carry no authority provenance, so the protected/demoted spans are SYNTHETIC
positional annotations: the screen measures what a hard tier costs, not whether it protects anything.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DEMOTED, ELIGIBLE, PROTECTED = 0, 1, 2


class AuthorityOffsetError(ValueError):
    """Orchestrator token offsets are missing or inconsistent with the cache."""


class InfeasibleBudgetError(RuntimeError):
    """The protected set does not fit in the keep budget."""


# ---------------------------------------------------------------------------- authority tiers
def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _check_indices(name: str, indices, n_tokens: int) -> list[int]:
    if indices is None:
        raise AuthorityOffsetError(f"{name} offsets are missing; pass an explicit empty list if none")
    out = list(indices)
    for i in out:
        if not _is_int(i):
            raise AuthorityOffsetError(f"{name} offset {i!r} is not an integer")
        if not 0 <= i < n_tokens:
            raise AuthorityOffsetError(f"{name} offset {i} outside [0, {n_tokens})")
    if len(set(out)) != len(out):
        raise AuthorityOffsetError(f"duplicate {name} offsets")
    return [int(i) for i in out]


def authority_labels(n_tokens: int, protected, demoted) -> np.ndarray:
    """Validated per-token tier array (DEMOTED / ELIGIBLE / PROTECTED)."""
    if not _is_int(n_tokens) or n_tokens <= 0:
        raise AuthorityOffsetError("n_tokens must be a positive integer")
    p = _check_indices("protected", protected, n_tokens)
    d = _check_indices("demoted", demoted, n_tokens)
    both = set(p) & set(d)
    if both:
        raise AuthorityOffsetError(f"{len(both)} offsets are both protected and demoted, e.g. {min(both)}")
    labels = np.full(n_tokens, ELIGIBLE, np.int8)
    labels[p] = PROTECTED
    labels[d] = DEMOTED
    return labels


def spans_to_indices(spans, n_tokens: int) -> list[int]:
    """Expand half-open [start, end) token spans, rejecting empty, out-of-range or overlapping ones."""
    if spans is None:
        raise AuthorityOffsetError("span offsets are missing; pass an explicit empty list if none")
    out: list[int] = []
    prev_end = 0
    for s in sorted(tuple(s) for s in spans):
        if len(s) != 2 or not (_is_int(s[0]) and _is_int(s[1])):
            raise AuthorityOffsetError(f"malformed span {s!r}")
        a, b = s
        if not 0 <= a < b <= n_tokens:
            raise AuthorityOffsetError(f"span [{a}, {b}) empty or outside [0, {n_tokens}]")
        if a < prev_end:
            raise AuthorityOffsetError(f"span [{a}, {b}) overlaps or duplicates another span")
        prev_end = b
        out.extend(range(a, b))
    return out


def _check_budget(k: int, labels: np.ndarray) -> None:
    n_p = int((labels == PROTECTED).sum())
    if not _is_int(k) or not 0 <= k <= len(labels):
        raise InfeasibleBudgetError(f"budget {k!r} outside [0, {len(labels)}]")
    if n_p > k:
        raise InfeasibleBudgetError(f"protected={n_p} exceeds budget={k}")


def tier_keep_set(scores, k: int, protected, demoted) -> np.ndarray:
    """Keep k tokens by (tier, score); ties go to the earlier position. Returns sorted positions."""
    scores = np.asarray(scores, np.float64)
    if scores.ndim != 1:
        raise ValueError("scores must be 1-D (one sequence, one head)")
    if np.isnan(scores).any():
        raise ValueError("NaN scores")
    labels = authority_labels(len(scores), protected, demoted)
    _check_budget(k, labels)
    order = np.lexsort((np.arange(len(scores)), -scores, -labels))
    return np.sort(order[:k])


def tiered_keep_mask(scores: np.ndarray, k: int, labels: np.ndarray) -> np.ndarray:
    """Batched (n, T) boolean form of tier_keep_set for finite scores."""
    _check_budget(k, labels)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    keep = np.zeros(scores.shape, bool)
    left = k
    for tier in (PROTECTED, ELIGIBLE, DEMOTED):
        idx = np.flatnonzero(labels == tier)
        take = min(left, len(idx))
        if take == len(idx):
            keep[:, idx] = True
        elif take:
            sub = scores[:, idx]
            kth = np.partition(sub, len(idx) - take, axis=1)[:, len(idx) - take, None]
            above, tied = sub > kth, sub == kth
            # fill the remaining slots from the tied scores in position order
            tied &= np.cumsum(tied, axis=1) <= take - above.sum(1, keepdims=True)
            keep[:, idx] = above | tied
        left -= take
    return keep


# ---------------------------------------------------------------------------- boundary-safe pooling
def boundary_safe_chunks(labels: np.ndarray, chunk_len: int, span_edges=()) -> np.ndarray:
    """Chronological chunk ids that also split at every tier change and every given span edge.

    span_edges separates adjacent spans of equal tier but different origin.
    """
    if chunk_len <= 0:
        raise ValueError("chunk_len must be positive")
    n = len(labels)
    cut = np.zeros(n, bool)
    cut[::chunk_len] = True
    cut[1:] |= labels[1:] != labels[:-1]
    for e in span_edges:
        if not _is_int(e) or not 0 <= e <= n:
            raise AuthorityOffsetError(f"span edge {e!r} outside [0, {n}]")
        if e < n:
            cut[e] = True
    return np.cumsum(cut) - 1


def assert_authority_pure(chunk_id: np.ndarray, labels: np.ndarray) -> None:
    """Refuse any pooling/merge plan whose pool mixes tiers."""
    if len(chunk_id) != len(labels):
        raise AuthorityOffsetError("chunk ids and authority labels differ in length")
    lo = np.full(int(chunk_id.max()) + 1, 127, np.int8)
    hi = np.full(len(lo), -128, np.int8)
    np.minimum.at(lo, chunk_id, labels)
    np.maximum.at(hi, chunk_id, labels)
    mixed = np.flatnonzero((hi >= 0) & (lo != hi))
    if len(mixed):
        raise AuthorityOffsetError(f"{len(mixed)} pools cross an authority boundary, first id {mixed[0]}")


def pool_mean(x: np.ndarray, chunk_id: np.ndarray, labels: np.ndarray):
    """Guarded chronological mean pooling of (T, d). Returns (means, sizes)."""
    assert_authority_pure(chunk_id, labels)
    if len(x) != len(labels) or chunk_id[0] != 0 or not np.isin(np.diff(chunk_id), (0, 1)).all():
        raise ValueError("chunk ids must be contiguous, chronological and cover x")
    start = np.r_[0, np.flatnonzero(np.diff(chunk_id)) + 1]
    size = np.diff(np.r_[start, len(x)]).astype(np.float32)
    return np.add.reduceat(x, start, axis=0) / size[:, None], size


# ---------------------------------------------------------------------------- SOCKET
class SocketIndex:
    """Data-agnostic soft-collision selector: L tables of P random hyperplanes."""

    def __init__(self, K: np.ndarray, V: np.ndarray, planes: int = 10, tables: int = 60, seed: int = 0):
        from scipy import sparse

        T, d = K.shape
        self.P, self.L, self.d = planes, tables, d
        self.W = np.random.default_rng(seed).standard_normal((tables, planes, d)).astype(np.float32)
        bits = (K @ self.W.reshape(-1, d).T > 0).reshape(T, tables, planes)
        bucket = bits @ (1 << np.arange(planes)[::-1])
        cols = (bucket + (np.arange(tables) << planes)).astype(np.int32).ravel()
        self.onehot = sparse.csr_matrix(
            (np.ones(T * tables, np.float32), cols, np.arange(0, T * tables + 1, tables)),
            shape=(T, tables << planes))
        self.vnorm = np.linalg.norm(V, axis=1).astype(np.float32)

    def projections(self, q: np.ndarray) -> np.ndarray:
        """u = tanh(Wq)/sqrt(d), shape (n, L, P)."""
        u = np.tanh(q @ self.W.reshape(-1, self.d).T) / np.float32(math.sqrt(self.d))
        return u.reshape(len(q), self.L, self.P)

    def bucket_probs(self, u: np.ndarray, tau: float) -> np.ndarray:
        """softmax over the 2^P corners of u.c/tau, which factorizes into per-plane sigmoids."""
        if tau <= 0:
            raise ValueError("tau must be positive")
        prob = np.ones((*u.shape[:2], 1), np.float32)
        for i in range(self.P):
            hi = 1 / (1 + np.exp(-2 * u[..., i] / np.float32(tau)))
            pair = np.stack([1 - hi, hi], -1)
            prob = (prob[..., :, None] * pair[..., None, :]).reshape(*u.shape[:2], -1)
        return prob

    def scores(self, q: np.ndarray, tau: float) -> np.ndarray:
        """(n, T) value-aware collision scores."""
        prob = self.bucket_probs(self.projections(q), tau).reshape(len(q), -1)
        return np.asarray(self.onehot @ prob.T, np.float32).T * self.vnorm


# ---------------------------------------------------------------------------- screen
TAUS = (0.3, 0.4, 0.5)
BUDGETS = (3072, 1024)  # middle-prefix vectors per query-head; 3072 = the incumbent frontier
INDEX_BYTES_PER_TOKEN = 600 // 8 + 2  # P*L bits + fp16 value norm
# synthetic authority annotation, absolute token offsets in a 32768-token prompt (needle free)
PROTECTED_SPANS = ((64, 320), (8192, 8256), (24576, 24640))
DEMOTED_SPANS = ((4915, 5171), (11468, 11724), (18022, 18278), (27852, 28108))


def load_harness(directory: str):
    spec = importlib.util.spec_from_file_location("run_lod_screen", Path(directory) / "run_lod_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_head(h, qh, kh, vh, needles, accs, extra, seed, chunk=512):
    """One KV head: score every arm on all of its query heads' suffix queries."""
    L, d = kh.shape
    S, LOC = h.SINK, h.LOCAL
    T = L - S - LOC
    inv = np.float32(1 / math.sqrt(d))
    Kmid, Vmid = kh[S:L - LOC], vh[S:L - LOC]
    Ksl = np.concatenate([kh[:S], kh[L - LOC:]])
    Vsl = np.concatenate([vh[:S], vh[L - LOC:]])
    q_all = qh.reshape(-1, d)
    tpos = np.tile(np.arange(L - qh.shape[1], L), qh.shape[0])
    nee = [(a - S, b - S) for a, b in needles if a >= S and b <= L - LOC]

    def mid_spans(spans):
        return [(a - S, b - S) for a, b in spans if a >= S and b <= L - LOC]

    p_idx = spans_to_indices(mid_spans(PROTECTED_SPANS), T)
    d_idx = spans_to_indices(mid_spans(DEMOTED_SPANS), T)
    none = authority_labels(T, [], [])
    lab_p = authority_labels(T, p_idx, [])
    lab_pd = authority_labels(T, p_idx, d_idx)
    edges = [e for s in mid_spans(PROTECTED_SPANS + DEMOTED_SPANS) for e in s]
    sock = SocketIndex(Kmid, Vmid, seed=seed)

    def pool(cid, labels):
        Kl, size = pool_mean(Kmid, cid, labels)
        return Kl, pool_mean(Vmid, cid, labels)[0], size

    pools = {}
    for b in BUDGETS:
        cl = -(-T // (b // 2))
        base = boundary_safe_chunks(none, cl)
        pools[b] = {"": (base, *pool(base, none))}
        for tag, labels in (("split", lab_pd), ("P", lab_p), ("PD", lab_pd)):
            cid = boundary_safe_chunks(labels, cl, edges)
            pools[b][tag] = (cid, *pool(cid, labels))

    for r0 in range(0, len(q_all), chunk):
        q, t = q_all[r0:r0 + chunk], tpos[r0:r0 + chunk]
        n = len(q)
        Zsl = (q @ Ksl.T) * inv
        Zsl[:, S:] = np.where((L - LOC + np.arange(LOC))[None, :] <= t[:, None], Zsl[:, S:], h.INF)
        Zmid = (q @ Kmid.T) * inv
        mx = np.maximum(Zsl.max(1), Zmid.max(1))[:, None]
        lse = mx + np.log(np.exp(Zsl - mx).sum(1, keepdims=True) + np.exp(Zmid - mx).sum(1, keepdims=True))
        pm, ps = np.exp(Zmid - lse), np.exp(Zsl - lse)
        c = dict(n=n, T=T, Zmid=Zmid, Zsl=Zsl, Vmid=Vmid, Vsl=Vsl, pref_mid=pm, pref_sl=ps,
                 lpr_mid=Zmid - lse, lpr_sl=np.where(np.isfinite(Zsl), Zsl - lse, 0).astype(np.float32),
                 out_ref=ps @ Vsl + pm @ Vmid, needles=nee, S=S, LOC=LOC)
        srt = np.sort(Zmid, axis=1)
        ssock = {tau: sock.scores(q, tau) for tau in TAUS}

        def emit(name, Em, parts=(), n_units=None, extra_bytes=0, oracle=None):
            kk = Em.sum(1)
            units = kk if n_units is None else kk + n_units
            fr = dict(Em=Em, parts=list(parts), bytes=(S + LOC + units) * 2 * h.D_BYTES + extra_bytes,
                      vecs=S + LOC + units)
            h.score_arm(name, fr, c, accs, None)
            e = extra.setdefault(name, dict(n=0, prot=0.0, dem=0.0, ovl=0.0, mass=0.0))
            e["n"] += n
            e["prot"] += float(Em[:, p_idx].mean(1).sum())
            e["dem"] += float(Em[:, d_idx].mean(1).sum())
            if oracle is not None:
                e["ovl"] += float(((Em & oracle).sum(1) / np.maximum(oracle.sum(1), 1)).sum())
            e["mass"] += float(((pm * Em).sum(1) / np.maximum(pm.sum(1), 1e-30)).sum())

        for b in BUDGETS:
            top = h.topk_mask(srt, Zmid, np.full(n, b))
            emit(f"qsa_lsa_topk@{b}", top, oracle=top)
            for tag, labels in (("P", lab_p), ("PD", lab_pd)):
                emit(f"qsa_lsa_topk+{tag}@{b}", tiered_keep_mask(Zmid, b, labels), oracle=top)
            k_charged = max(b - math.ceil(T * INDEX_BYTES_PER_TOKEN / (2 * h.D_BYTES)), 0)
            for tau in TAUS:
                name = f"socket_t{tau}@{b}"
                emit(name, tiered_keep_mask(ssock[tau], b, none), oracle=top)
                if k_charged:
                    emit(f"socket_t{tau}_indexcharged@{b}", tiered_keep_mask(ssock[tau], k_charged, none),
                         extra_bytes=T * INDEX_BYTES_PER_TOKEN, oracle=top)
            for tag, labels in (("P", lab_p), ("PD", lab_pd)):
                emit(f"socket_t0.4+{tag}@{b}", tiered_keep_mask(ssock[0.4], b, labels), oracle=top)
            for tag, (cid, Kl, Vl, size) in pools[b].items():
                nch = len(size)
                n_land = b - nch
                if tag in ("P", "PD"):
                    Em = tiered_keep_mask(Zmid, n_land, lab_p if tag == "P" else lab_pd)
                else:
                    Em = h.topk_mask(srt, Zmid, np.full(n, n_land))
                start = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
                eff = size[None, :] - np.add.reduceat(Em.astype(np.float32), start, axis=1)
                ll = np.where(eff > 0, (q @ Kl.T) * inv + np.log(np.maximum(eff, 1)), h.INF)
                name = "lux" + (f"+{tag}" if tag else "") + f"@{b}"
                emit(name, Em, [dict(l=ll, idx=cid, cnt=eff, V=Vl)], n_units=nch)


def run_layer(task):
    harness_dir, case, il = task
    t0 = time.time()
    h = load_harness(harness_dir)
    q, k, v, needles = h.load_case_layer(case, il)
    g = q.shape[0] // k.shape[0]

    class Accs(dict):
        def __missing__(self, key):
            self[key] = h.Acc(len(needles))
            return self[key]

    accs, extra = Accs(), {}
    for head in range(k.shape[0]):
        run_head(h, q[head * g:(head + 1) * g], k[head], v[head], needles, accs, extra,
                 seed=il * 100 + head)
    res = h.finish_accs(accs)
    for name, e in extra.items():
        res[name].update(protected_kept_fraction=e["prot"] / e["n"], demoted_kept_fraction=e["dem"] / e["n"],
                         attention_mass_exact=e["mass"] / e["n"])
        if e["ovl"]:
            res[name]["topk_recall_vs_exact"] = e["ovl"] / e["n"]
    print(f"[{case['name']}] layer {il} {time.time() - t0:.0f}s", flush=True)
    return case["name"], il, res


KEEP_METRICS = ("kl_floor1e-9", "kl_floor1e-6", "rel_l2", "tv", "needle_mass_recall_ratio",
                "needle_exact_frontier_hit_rate", "topk_recall_vs_exact", "attention_mass_exact",
                "protected_kept_fraction", "demoted_kept_fraction", "bytes_read_per_qhead")
GO_RULE = ("SOCKET GO iff, at budget 3072 with the index cost NOT charged, one tau has kl_floor1e-9 <= 1.05x "
           "qsa_lsa_topk on >=12/16 layers and needle_mass_recall_ratio >= qsa_lsa_topk - 0.01")


def summarize(results):
    layers = sorted({il for _, il, _ in results})
    arms = sorted(results[0][2])

    def mean(sel, arm, m):
        vals = [r[arm][m] for _, il, r in sel if r[arm].get(m) is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    agg = {a: {m: x for m in KEEP_METRICS if (x := mean(results, a, m)) is not None} for a in arms}
    per_layer = {a: [mean([r for r in results if r[1] == il], a, "kl_floor1e-9") for il in layers] for a in arms}
    wins = {}
    for tau in TAUS:
        a, ref = f"socket_t{tau}@3072", "qsa_lsa_topk@3072"
        w = sum(x <= 1.05 * y for x, y in zip(per_layer[a], per_layer[ref]))
        # needle prompts only exist in some cases; None metrics are skipped by mean()
        ok_needle = agg[a].get("needle_mass_recall_ratio", 0) >= agg[ref].get("needle_mass_recall_ratio", 0) - 0.01
        wins[str(tau)] = dict(layers_matching_kl=w, needle_ok=bool(ok_needle),
                              passes=bool(w >= math.ceil(0.75 * len(layers)) and ok_needle))
    return dict(layers=layers, aggregate=agg, per_layer_kl_floor1e9=per_layer,
                socket_verdict=dict(rule=GO_RULE, per_tau=wins,
                                    verdict="GO" if any(x["passes"] for x in wins.values()) else "DROP"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harness-dir", required=True)
    ap.add_argument("--layers", default="3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.harness_dir)
    cases = [dict(name=p, kind="dump", dir=str(root / f"dump_32k_{p}"),
                  prompt_json=str(root / "prompts_32k" / f"{p}.json")) for p in ("p0", "p1")]
    tasks = [(a.harness_dir, c, int(il)) for il in a.layers.split(",") for c in cases]
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    t0 = time.time()
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(a.workers) as pool:
        results = pool.map(run_layer, tasks, chunksize=1)
    out = dict(experiment="INF59-AUTHORITY-TIER-AND-SOCKET-SCREEN-1", status="complete",
               data="captured Qwen3.8-27B 32K Q/K/V, p0 (needles) + p1, offline CPU; no model generation",
               config=dict(sink=64, local=512, nq=256, budgets=BUDGETS, socket=dict(P=10, L=60, taus=TAUS),
                           index_bytes_per_token=INDEX_BYTES_PER_TOKEN, protected_spans=PROTECTED_SPANS,
                           demoted_spans=DEMOTED_SPANS, authority_labels="SYNTHETIC positional annotation",
                           qsa_lsa_note="exact dot-product top-k (oracle selector, scoring cost uncharged)"),
               **summarize(results), elapsed_seconds=round(time.time() - t0, 1))
    Path(a.out).write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(out["socket_verdict"]))


if __name__ == "__main__":
    sys.exit(main())
