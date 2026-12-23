#!/usr/bin/env python3
"""ROUTE-ACT-PROBE-DEADEND-SCREEN-1: offline ridge-probe / Procrustes screen (0 G4-h, 0 inference).

Capture dir (``--captures DIR``) must hold three npz files:
  pregen.npz     X[n,d] y[n] kl[n] eg2[n]                      (gate a)
  deadend.npz    X[m,d] traj[m] turn[m] entropy[m]             (gate b; turn 1-based)
                 verifier_outcome[T] success_predicate[T]     (Unicode strings)
                 Metadata is indexed by trajectory ID 0..T-1.
  translatent.npz Xs[n,ds] Xt[n,dt] y[n] eg2[n] (paired rows, same prompts)  (gate c)
Absent captures => honest BLOCKED_MISSING_RESIDUAL_CAPTURES receipt (never fabricated).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

GATES = {
    "a_kl_lift": 0.02, "a_eg2_lift": 0.03,
    "b_entropy_lift": 0.05, "b_caught_t2": 0.30, "b_false_abort": 0.05, "b_turns_saved": 2.0,
    "c_eg2_lift": 0.02,
}
REQUIRED = {
    "pregen.npz": ("X", "y", "kl", "eg2"),
    "deadend.npz": ("X", "traj", "turn", "entropy", "verifier_outcome", "success_predicate"),
    "translatent.npz": ("Xs", "Xt", "y", "eg2"),
}


class VerifierOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    INFRA_ERROR = "infra_error"
    TIMEOUT = "timeout"


class InvalidVerifierCapture(ValueError):
    """The capture cannot supply verified model labels."""


@dataclass(frozen=True)
class VerifierResult:
    outcome: VerifierOutcome
    success_predicate: str

    def __post_init__(self):
        if not isinstance(self.outcome, VerifierOutcome):
            raise InvalidVerifierCapture("invalid verifier outcome")
        if not isinstance(self.success_predicate, str) or not self.success_predicate.strip():
            raise InvalidVerifierCapture("success_predicate must be a nonempty string")

    @property
    def deadend_label(self) -> int | None:
        return {VerifierOutcome.SUCCESS: 0, VerifierOutcome.FAILURE: 1}.get(self.outcome)


def verified_trajectories(traj, verifier_outcome, success_predicate):
    """Return a row mask, label array, and counts of captured trajectories."""
    traj = np.asarray(traj)
    outcomes = np.asarray(verifier_outcome)
    predicates = np.asarray(success_predicate)
    if outcomes.ndim != 1 or predicates.shape != outcomes.shape:
        raise InvalidVerifierCapture("verifier metadata must be aligned 1-D arrays")
    if outcomes.dtype.kind != "U" or predicates.dtype.kind != "U":
        raise InvalidVerifierCapture("verifier metadata must contain Unicode strings")
    if traj.ndim != 1 or traj.dtype.kind not in "iu" or np.any(traj < 0) or np.any(traj >= len(outcomes)):
        raise InvalidVerifierCapture("trajectory IDs must index verifier metadata")
    labels = np.full(len(outcomes), -1, dtype=int)
    counts = dict.fromkeys((outcome.value for outcome in VerifierOutcome), 0)
    captured = set(np.unique(traj))
    for index, (outcome, predicate) in enumerate(zip(outcomes, predicates)):
        try:
            result = VerifierResult(VerifierOutcome(outcome), predicate)
        except ValueError as exc:
            raise InvalidVerifierCapture(f"trajectory {index}: {exc}") from exc
        label = result.deadend_label
        if label is not None:
            labels[index] = label
        if index in captured:
            counts[result.outcome.value] += 1
    return labels[traj] >= 0, labels, counts


def auroc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ridge_fit(X, y, lam=1.0):
    mu = X.mean(0)
    sd = X.std(0) + 1e-8
    Z = (X - mu) / sd
    t = y.astype(float) - y.mean()
    d = Z.shape[1]
    if d > len(Z):  # dual form
        w = Z.T @ np.linalg.solve(Z @ Z.T + lam * np.eye(len(Z)), t)
    else:
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(d), Z.T @ t)
    return mu, sd, w


def ridge_score(model, X):
    mu, sd, w = model
    return ((X - mu) / sd) @ w


def oof_scores(X, y, lam, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    out = np.zeros(len(y))
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        out[te] = ridge_score(ridge_fit(X[tr], y[tr], lam), X[te])
    return out


def _z(a, ref):
    return (a - ref.mean()) / (ref.std() + 1e-8)


def stack_fit(cols_tr, y, lam=1e-2):
    A = np.column_stack(cols_tr)
    return ridge_fit(A, y, lam)


def matched_norm_noise(X, rng):
    """Random Gaussian rows with each row's L2 norm equal to the real row's."""
    N = rng.standard_normal(X.shape)
    N *= (np.linalg.norm(X, axis=1) / (np.linalg.norm(N, axis=1) + 1e-12))[:, None]
    return N


def split_idx(n, seed=0, frac=0.5, groups=None):
    rng = np.random.default_rng(seed)
    if groups is None:
        p = rng.permutation(n)
        c = int(n * frac)
        return np.sort(p[:c]), np.sort(p[c:])
    ug = np.unique(groups)
    rng.shuffle(ug)
    gtr = set(ug[: int(len(ug) * frac)].tolist())
    m = np.array([g in gtr for g in groups], dtype=bool)
    return np.where(m)[0], np.where(~m)[0]


def _stack_lift(X, y, base, tr, te, lam, seed):
    """AUROC(base) vs AUROC(stack[base, probe]) on te; probe OOF on train."""
    p_tr = oof_scores(X[tr], y[tr], lam, seed=seed)
    p_te = ridge_score(ridge_fit(X[tr], y[tr], lam), X[te])
    st = stack_fit([_z(base[tr], base[tr]), _z(p_tr, p_tr)], y[tr])
    s_te = ridge_score(st, np.column_stack([_z(base[te], base[tr]), _z(p_te, p_tr)]))
    b = auroc(y[te], base[te])
    return b, auroc(y[te], s_te), auroc(y[te], p_te)


def pregen_screen(X, y, kl, eg2, lam=100.0, seed=0, n_shuf=20):
    y = np.asarray(y).astype(int)
    tr, te = split_idx(len(y), seed)
    res = {}
    rng = np.random.default_rng(seed + 1)
    for name, base in (("kl", kl), ("eg2", eg2)):
        b, s, p = _stack_lift(X, y, base, tr, te, lam, seed)
        sh = []
        for _ in range(n_shuf):
            ysh = y.copy()
            ysh[tr] = rng.permutation(y[tr])
            # shuffled-label probe, but evaluate vs TRUE test labels
            p_tr = oof_scores(X[tr], ysh[tr], lam, seed=seed)
            p_te = ridge_score(ridge_fit(X[tr], ysh[tr], lam), X[te])
            st = stack_fit([_z(base[tr], base[tr]), _z(p_tr, p_tr)], y[tr])
            sh.append(auroc(y[te], ridge_score(st, np.column_stack([_z(base[te], base[tr]), _z(p_te, p_tr)]))) - b)
        Xn = matched_norm_noise(X, rng)
        _, sn, _ = _stack_lift(Xn, y, base, tr, te, lam, seed)
        res[name] = {"base_auroc": b, "probe_auroc": p, "stack_auroc": s, "lift": s - b,
                     "shuffled_lift_median": float(np.median(sh)),
                     "shuffled_lift_p95": float(np.percentile(sh, 95)),
                     "matched_norm_lift": sn - b}
    ok = (res["kl"]["lift"] >= GATES["a_kl_lift"] and res["eg2"]["lift"] >= GATES["a_eg2_lift"]
          and _controls_clean(res, ("kl", "eg2"), ("a_kl_lift", "a_eg2_lift")))
    return {"gate": "a", "pass": bool(ok), **res}


def _controls_clean(res, names, gkeys):
    return all(res[n]["shuffled_lift_median"] < GATES[g] and res[n]["matched_norm_lift"] < GATES[g]
               for n, g in zip(names, gkeys))


def _deadend_eval(scores, traj, turn, y_traj, entropy, tr_m, te_m, ntur):
    """Threshold set at <=5% false aborts on train good trajectories, applied to test."""
    def traj_max(mask, s, upto=None):
        d = {}
        for t, k, v in zip(traj[mask], turn[mask], s[mask]):
            if upto is None or k <= upto:
                d[t] = max(d.get(t, -np.inf), v)
        return d
    good_tr = [t for t in np.unique(traj[tr_m]) if not y_traj[t]]
    mx = traj_max(tr_m, scores)
    q = 1 - GATES["b_false_abort"] / 2  # half-budget safety margin
    thr = float(np.quantile([mx[t] for t in good_tr], q)) if good_tr else np.inf
    rows = te_m & (turn >= 2)
    out = {"row_auroc_probe": auroc(y_traj[traj[rows]], scores[rows]),
           "row_auroc_entropy": auroc(y_traj[traj[rows]], entropy[rows])}
    mt = traj_max(te_m, scores)
    dead = [t for t in mt if y_traj[t]]
    good = [t for t in mt if not y_traj[t]]
    t2 = traj_max(te_m, scores, upto=2)
    out["false_abort"] = float(np.mean([mt[t] > thr for t in good])) if good else float("nan")
    out["caught_by_turn2"] = float(np.mean([t2.get(t, -np.inf) > thr for t in dead])) if dead else 0.0
    saved = []
    for t in dead:
        m = te_m & (traj == t) & (scores > thr)
        if m.any():
            saved.append(ntur[t] - int(turn[m].min()))
    out["turns_saved_mean"] = float(np.mean(saved)) if saved else 0.0
    out["auroc_lift"] = out["row_auroc_probe"] - out["row_auroc_entropy"]
    return out


def deadend_screen(X, traj, turn, entropy, verifier_outcome, success_predicate, lam=100.0, seed=0, n_shuf=20):
    keep, y_traj, counts = verified_trajectories(traj, verifier_outcome, success_predicate)
    X, traj, turn, entropy = (np.asarray(values)[keep] for values in (X, traj, turn, entropy))
    ntur = {t: int(turn[traj == t].max()) for t in np.unique(traj)}
    tr, te = split_idx(len(traj), seed, groups=traj)
    for split in (tr, te):
        eligible = split[turn[split] >= 2]
        if len(np.unique(y_traj[traj[eligible]])) != 2:
            return {"gate": "b", "pass": False, "status": "BLOCKED_INSUFFICIENT_VERIFIED_TRAJECTORIES",
                    "verifier_outcome_counts": counts}
    tr_m = np.zeros(len(traj), bool)
    tr_m[tr] = True
    te_m = ~tr_m
    y_row = y_traj[traj]

    def run(Xf, yr):
        sc = np.zeros(len(traj))
        sc[tr_m & (turn >= 2)] = oof_scores(Xf[tr_m & (turn >= 2)], yr[tr_m & (turn >= 2)], lam, seed=seed)
        mdl = ridge_fit(Xf[tr_m & (turn >= 2)], yr[tr_m & (turn >= 2)], lam)
        sc[te_m] = ridge_score(mdl, Xf[te_m])
        return sc
    real = _deadend_eval(run(X, y_row), traj, turn, y_traj, entropy, tr_m, te_m, ntur)
    rng = np.random.default_rng(seed + 2)
    sh = []
    for _ in range(n_shuf):
        ys = y_row.copy()
        m = tr_m & (turn >= 2)
        ys[m] = rng.permutation(ys[m])
        sh.append(_deadend_eval(run(X, ys), traj, turn, y_traj, entropy, tr_m, te_m, ntur)["auroc_lift"])
    mn = _deadend_eval(run(matched_norm_noise(X, rng), y_row), traj, turn, y_traj, entropy, tr_m, te_m, ntur)
    real["shuffled_lift_median"] = float(np.nanmedian(sh))
    real["shuffled_lift_p95"] = float(np.nanpercentile(sh, 95))
    real["matched_norm_lift"] = mn["auroc_lift"]
    ok = (real["auroc_lift"] >= GATES["b_entropy_lift"] and real["caught_by_turn2"] >= GATES["b_caught_t2"]
          and real["false_abort"] <= GATES["b_false_abort"] and real["turns_saved_mean"] >= GATES["b_turns_saved"]
          and real["shuffled_lift_median"] < GATES["b_entropy_lift"] and real["matched_norm_lift"] < GATES["b_entropy_lift"])
    return {"gate": "b", "pass": bool(ok), "verifier_outcome_counts": counts, **real}


def procrustes(Xs, Xt):
    """Orthogonal R minimising ||Xs R - Xt||_F after centring; dims zero-padded to equal."""
    d = max(Xs.shape[1], Xt.shape[1])
    pad = lambda A: np.pad(A, ((0, 0), (0, d - A.shape[1])))  # noqa: E731
    As, At = pad(Xs - Xs.mean(0)), pad(Xt - Xt.mean(0))
    U, _, Vt = np.linalg.svd(As.T @ At, full_matrices=False)
    return U @ Vt, d


def translatent_screen(Xs, Xt, y, eg2, lam=100.0, seed=0, n_shuf=20):
    """Probe trained on target-model rows; applied to source rows rotated into target frame.
    Rotation fit on train-split anchor pairs only."""
    y = np.asarray(y).astype(int)
    tr, te = split_idx(len(y), seed)
    R, d = procrustes(Xs[tr], Xt[tr])
    pad = lambda A: np.pad(A, ((0, 0), (0, d - A.shape[1])))  # noqa: E731
    Xs_rot = (pad(Xs) - pad(Xs[tr]).mean(0)) @ R + pad(Xt[tr]).mean(0)
    Xtp = pad(Xt)

    def lift(yt, Xr):
        mdl = ridge_fit(Xtp[tr], yt[tr], lam)
        return auroc(y[te], ridge_score(mdl, Xr[te]))
    a = lift(y, Xs_rot)
    base = auroc(y[te], eg2[te])
    rng = np.random.default_rng(seed + 3)
    sh = []
    for _ in range(n_shuf):
        ys = y.copy()
        ys[tr] = rng.permutation(y[tr])
        sh.append(lift(ys, Xs_rot) - base)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))  # random-rotation / matched-norm control
    ctrl = lift(y, (pad(Xs) - pad(Xs[tr]).mean(0)) @ Q + pad(Xt[tr]).mean(0)) - base
    res = {"gate": "c", "rotated_probe_auroc": a, "eg2_auroc": base, "lift": a - base,
           "shuffled_lift_median": float(np.median(sh)), "shuffled_lift_p95": float(np.percentile(sh, 95)), "random_rotation_lift": ctrl}
    res["pass"] = bool(res["lift"] >= GATES["c_eg2_lift"] and res["shuffled_lift_median"] < GATES["c_eg2_lift"]
                       and ctrl < GATES["c_eg2_lift"])
    return res


def run_captures(cap: Path):
    missing = [f for f in REQUIRED if not (cap / f).is_file()]
    if missing:
        return None, missing
    with np.load(cap / "deadend.npz") as z:
        missing_fields = set(REQUIRED["deadend.npz"]) - set(z.files)
        if missing_fields:
            raise InvalidVerifierCapture(f"deadend.npz missing fields: {', '.join(sorted(missing_fields))}")
        try:
            outcomes, predicates = z["verifier_outcome"], z["success_predicate"]
        except ValueError as exc:
            raise InvalidVerifierCapture("invalid verifier metadata arrays") from exc
        b = deadend_screen(z["X"], z["traj"], z["turn"], z["entropy"], outcomes, predicates)
    if "status" in b:
        return {"b": b}, []
    with np.load(cap / "pregen.npz") as z:
        a = pregen_screen(z["X"], z["y"], z["kl"], z["eg2"])
    with np.load(cap / "translatent.npz") as z:
        c = translatent_screen(z["Xs"], z["Xt"], z["y"], z["eg2"])
    return {"a": a, "b": b, "c": c}, []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", type=Path, default=Path("/mnt/raid0/llm/tmp/act_probe_captures"))
    ap.add_argument("--out", type=Path, default=Path("data/wave6-offline-screens-20261221/ROUTE-ACT-PROBE-DEADEND-SCREEN-1.json"))
    args = ap.parse_args(argv)
    try:
        res, missing = run_captures(args.captures)
    except InvalidVerifierCapture as exc:
        rec = {"id": "ROUTE-ACT-PROBE-DEADEND-SCREEN-1", "verdict": "BLOCKED_INVALID_VERIFIER_CAPTURE",
               "captures_dir": str(args.captures), "error": str(exc), "live_claims": False}
    else:
        rec = capture_receipt(args.captures, res, missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print(rec["verdict"])
    return 0


def capture_receipt(captures, res, missing):
    if res is None:
        rec = {"id": "ROUTE-ACT-PROBE-DEADEND-SCREEN-1", "verdict": "BLOCKED_MISSING_RESIDUAL_CAPTURES",
               "captures_dir": str(captures), "missing_capture_files": missing, "gates": GATES,
               "live_claims": False}
    else:
        go = all(r["pass"] for r in res.values())
        verdict = res["b"].get("status", "GO" if go else "DROP")
        rec = {"id": "ROUTE-ACT-PROBE-DEADEND-SCREEN-1", "verdict": verdict,
               "gates": GATES, "results": res, "live_claims": False}
    return rec


if __name__ == "__main__":
    sys.exit(main())
