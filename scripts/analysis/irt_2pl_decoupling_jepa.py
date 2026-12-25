"""CPU-only 2PL IRT, fast-vs-slow decoupling, A^2-JEPA q(v), PRH/Procrustes probes.

Pure NumPy/stdlib. No GPU, no external APIs. Synthetic/offline diagnostics only.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def _rank(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _corr(x, y) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def fit_irt_2pl(responses, n_quad: int = 41, max_iter: int = 60, tol: float = 1e-5,
                a_bound: float = 6.0) -> dict:
    """MML-EM 2PL fit on a (persons x items) binary matrix, N(0,1) prior, grid quadrature.

    Model: P(x=1) = sigmoid(a_j * (theta - b_j)). Negative ``a`` is permitted so
    inverted items can be detected.
    """
    X = np.asarray(responses, dtype=float)
    n, m = X.shape
    nodes = np.linspace(-4.0, 4.0, n_quad)
    prior = np.exp(-0.5 * nodes ** 2)
    prior /= prior.sum()
    p0 = np.clip(X.mean(0), 0.02, 0.98)
    a = np.ones(m)
    c = np.log(p0 / (1 - p0))  # logit = a*theta + c
    prev_ll = -np.inf
    ll = prev_ll
    for _ in range(max_iter):
        z = np.outer(nodes, a) + c  # (Q, m)
        P = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
        logL = X @ np.log(P).T + (1 - X) @ np.log1p(-P).T  # (n, Q)
        logpost = logL + np.log(prior)
        mx = logpost.max(1, keepdims=True)
        w = np.exp(logpost - mx)
        tot = w.sum(1, keepdims=True)
        ll = float((np.log(tot) + mx).sum())
        W = w / tot  # (n, Q)
        r = W.T @ X  # (Q, m) expected correct
        N = W.sum(0)[:, None] * np.ones((1, m))  # (Q, m)
        for j in range(m):
            aj, cj = a[j], c[j]
            for _it in range(8):
                pj = 1 / (1 + np.exp(-(aj * nodes + cj)))
                res = r[:, j] - N[:, j] * pj
                v = N[:, j] * pj * (1 - pj)
                g = np.array([res @ nodes - 1e-3 * aj, res.sum()])
                H = np.array([[v @ nodes ** 2 + 1e-3, v @ nodes], [v @ nodes, v.sum() + 1e-6]])
                step = np.linalg.solve(H, g)
                aj = float(np.clip(aj + step[0], -a_bound, a_bound))
                cj = float(cj + step[1])
                if np.abs(step).max() < 1e-7:
                    break
            a[j], c[j] = aj, cj
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    theta = W @ nodes
    safe_a = np.where(np.abs(a) < 1e-6, 1e-6, a)
    b = -c / safe_a
    rest = X.sum(1, keepdims=True) - X
    item_total = np.array([_corr(X[:, j], rest[:, j]) for j in range(m)])
    item_ability = np.array([_corr(X[:, j], theta) for j in range(m)])
    flagged = [int(j) for j in range(m) if a[j] <= 0 or item_total[j] < 0 or item_ability[j] < 0]
    return {"a": a, "b": b, "theta": theta, "loglik": ll, "item_total_corr": item_total,
            "item_ability_corr": item_ability, "non_monotone_items": flagged}


def leave_one_benchmark_sensitivity(responses, benchmark_labels: Sequence, **fit_kw) -> dict:
    """Refit with each benchmark's items removed; report Spearman vs full-fit ability."""
    X = np.asarray(responses, dtype=float)
    labels = np.asarray(list(benchmark_labels))
    full = fit_irt_2pl(X, **fit_kw)
    out = {}
    for bm in sorted(set(labels.tolist()), key=str):
        keep = labels != bm
        if keep.sum() < 2:
            continue
        sub = fit_irt_2pl(X[:, keep], **fit_kw)
        rho = spearman(full["theta"], sub["theta"])
        out[bm] = {"spearman_vs_full": rho, "n_items_kept": int(keep.sum()),
                   "max_abs_rank_shift": int(np.abs(_rank(full["theta"]) - _rank(sub["theta"])).max()),
                   "theta": sub["theta"]}
    return {"full": full, "per_benchmark": out,
            "min_spearman": min((v["spearman_vs_full"] for v in out.values()), default=1.0)}


def _default_judge(output, reference) -> bool:
    return str(output).strip().lower() == str(reference).strip().lower()


def _binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def evaluate_decoupling_transitions(fast_outputs, slow_outputs, references,
                                    judge: Callable | None = None) -> dict:
    """Exact McNemar discordant accounting of fast vs slow paths (local judge only)."""
    judge = judge or _default_judge
    if not (len(fast_outputs) == len(slow_outputs) == len(references)):
        raise ValueError("length mismatch")
    f = np.array([bool(judge(o, r)) for o, r in zip(fast_outputs, references)])
    s = np.array([bool(judge(o, r)) for o, r in zip(slow_outputs, references)])
    fast_only = int((f & ~s).sum())
    slow_only = int((~f & s).sum())
    return {"fast_only": fast_only, "slow_only": slow_only, "both": int((f & s).sum()),
            "neither": int((~f & ~s).sum()), "n": len(f), "net_gain_slow_over_fast": slow_only - fast_only,
            "mcnemar_p": _binom_two_sided(min(fast_only, slow_only), fast_only + slow_only)}


def compute_a2jepa_continuation_bias(actions, contexts) -> dict:
    """q(v) = E_v[ tr Cov(a | v) ]. ~0 means continuation-bias collapse (action fixed by v)."""
    A = np.asarray(actions)
    ctx = np.asarray(contexts)
    if A.ndim == 1:
        k = int(A.max()) + 1 if np.issubdtype(A.dtype, np.integer) else None
        if k is None:
            A = A.astype(float)[:, None]
        else:
            A = np.eye(k)[A.astype(int)]
    A = A.astype(float)
    ctx_keys = [tuple(np.atleast_1d(c).tolist()) for c in ctx]
    groups: dict = {}
    for i, key in enumerate(ctx_keys):
        groups.setdefault(key, []).append(i)
    n = len(A)
    q = 0.0
    for idx in groups.values():
        q += len(idx) / n * float(np.var(A[idx], axis=0).sum())
    marginal = float(np.var(A, axis=0).sum())
    return {"q": q, "marginal_var": marginal, "q_over_marginal": q / marginal if marginal > 0 else 0.0,
            "n_contexts": len(groups), "collapsed": bool(q < 1e-6 and marginal > 1e-6) or bool(marginal <= 1e-6)}


def compute_prh_scene_rho(features, scene_ids) -> dict:
    """Scene-explained variance rho = between-scene SS / total SS, in [0,1]."""
    F = np.asarray(features, dtype=float)
    ids = np.asarray(scene_ids)
    mu = F.mean(0)
    total = float(((F - mu) ** 2).sum())
    between = 0.0
    for s in np.unique(ids):
        g = F[ids == s]
        between += len(g) * float(((g.mean(0) - mu) ** 2).sum())
    rho = between / total if total > 0 else 0.0
    return {"rho": min(max(rho, 0.0), 1.0), "n_scenes": int(len(np.unique(ids)))}


def _linear_cka(X, Y) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else 0.0


def orthogonal_procrustes_alignment(X, Y) -> dict:
    """Find orthogonal R minimizing ||XR - Y||_F via SVD of X^T Y (R = U V^T)."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape != Y.shape:
        raise ValueError("X and Y must share shape")
    U, _, Vt = np.linalg.svd(X.T @ Y)
    R = U @ Vt
    Z = X @ R
    err = float(np.linalg.norm(Z - Y) / max(np.linalg.norm(Y), 1e-12))
    cos = float(np.mean(np.sum(Z * Y, 1) / np.maximum(np.linalg.norm(Z, axis=1) * np.linalg.norm(Y, axis=1), 1e-12)))
    return {"R": R, "error": err, "mean_cosine": cos, "cka_before": _linear_cka(X, Y),
            "cka_after": _linear_cka(Z, Y)}


def _auc(scores, labels) -> float:
    labels = np.asarray(labels).astype(bool)
    r = _rank(scores) + 1
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return 0.5
    return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def rank_frozen_visual_prefilter(features, labels, k: int = 10) -> dict:
    """Prototype (mean-difference) linear prefilter on frozen features; even/odd train/test split."""
    F = np.asarray(features, dtype=float)
    y = np.asarray(labels).astype(bool)
    tr = np.arange(len(F)) % 2 == 0
    te = ~tr
    w = F[tr & y].mean(0) - F[tr & ~y].mean(0)
    scores = F[te] @ w
    yt = y[te]
    kk = min(k, len(scores))
    top = np.argsort(-scores, kind="mergesort")[:kk]
    npos = int(yt.sum())
    recall = float(yt[top].sum() / npos) if npos else 0.0
    return {"roc_auc": _auc(scores, yt), f"top{kk}_recall": recall, "top_k": kk, "n_test": int(te.sum())}
