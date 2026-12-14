#!/usr/bin/env python3
"""AQUAKV-HYBRID-PREDICT-PROBE-1: closed-form ridge R^2 between adjacent global layers.

Zero GPU. Fits X_prev -> X_curr per adjacent global-layer pair with a
deterministic contiguous train/held-out token split (lambda chosen on a
validation slice carved from train, never on held-out), and reports held-out R^2.
Input: .npz with keys ``k_<layer>`` / ``v_<layer>`` shaped [tokens, heads, head_dim] or [tokens, dim].
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GO_THRESHOLD = 0.80
DEFAULT_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
CAPTURE_CMD = (
    "Capture pre-RoPE K and V for the 10 global-attention layers of Qwen4-35B-A3B "
    "(e.g. llama-eval-callback / photon capture hook) and save "
    "np.savez(path, k_<L>=[tokens,heads,head_dim], v_<L>=...) then run: "
    "python scripts/analysis/aquakv_hybrid_predict_probe.py --npz <path> --receipt <out.json>"
)


def _flat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.reshape(x.shape[0], -1)


def split_indices(n: int, train_frac: float = 0.7, val_frac: float = 0.15):
    """Contiguous split: train | val (lambda selection) | held-out."""
    if n < 10:
        raise ValueError("need >= 10 tokens")
    a = int(n * train_frac)
    b = a + max(1, int(n * val_frac))
    b = min(b, n - 1)
    return slice(0, a), slice(a, b), slice(b, n)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * Xc.shape[0] * np.eye(d), Xc.T @ Yc)
    return W, mx, my


def r2(Y: np.ndarray, P: np.ndarray, train_mean: np.ndarray) -> float:
    """Explained variance vs. the train-mean baseline (variance-weighted over dims)."""
    den = float(((Y - train_mean) ** 2).sum())
    if den <= 0:
        return float("nan")
    return 1.0 - float(((Y - P) ** 2).sum()) / den


def probe_pair(Xp, Xc, lambdas=DEFAULT_LAMBDAS) -> dict:
    Xp, Xc = _flat(Xp), _flat(Xc)
    if Xp.shape[0] != Xc.shape[0]:
        raise ValueError("token count mismatch")
    tr, va, ho = split_indices(Xp.shape[0])
    best = None
    sweep = {}
    for lam in lambdas:
        W, mx, my = ridge_fit(Xp[tr], Xc[tr], lam)
        v = r2(Xc[va], (Xp[va] - mx) @ W + my, my)
        sweep[str(lam)] = v
        if best is None or v > best[0]:
            best = (v, lam)
    lam = best[1]
    # refit on train+val, evaluate once on untouched held-out
    trv = slice(0, va.stop)
    W, mx, my = ridge_fit(Xp[trv], Xc[trv], lam)
    ho_r2 = r2(Xc[ho], (Xp[ho] - mx) @ W + my, my)
    return {"lambda": lam, "val_r2_by_lambda": sweep, "heldout_r2": ho_r2,
            "n_train": trv.stop, "n_heldout": ho.stop - ho.start}


def _stats(vals):
    a = np.array([v for v in vals if np.isfinite(v)])
    if a.size == 0:
        return {"mean": None, "median": None, "min": None}
    return {"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min())}


def run_probe(layers: dict, lambdas=DEFAULT_LAMBDAS) -> dict:
    """layers: {layer_id: {"k": arr, "v": arr}} ordered by layer id."""
    ids = sorted(layers)
    pairs = []
    for a, b in zip(ids[:-1], ids[1:]):
        rec = {"prev": a, "curr": b}
        for t in ("k", "v"):
            rec[t] = probe_pair(layers[a][t], layers[b][t], lambdas)
        pairs.append(rec)
    summ = {t: _stats([p[t]["heldout_r2"] for p in pairs]) for t in ("k", "v")}
    verdict = "GO" if summ["k"]["mean"] is not None and summ["k"]["mean"] >= GO_THRESHOLD else "DROP"
    return {"pairs": pairs, "summary": summ, "verdict": verdict, "go_threshold_k_r2": GO_THRESHOLD}


def load_npz(path: Path) -> dict:
    z = np.load(path)
    layers: dict = {}
    for key in z.files:
        m = re.fullmatch(r"([kv])_(\d+)", key)
        if m:
            layers.setdefault(int(m.group(2)), {})[m.group(1)] = z[key]
    return {i: d for i, d in layers.items() if "k" in d and "v" in d}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--receipt", type=Path,
                    default=Path("/mnt/raid0/llm/tmp/dec14_probes/aquakv_hybrid_probe_receipt.json"))
    ap.add_argument("--searched", nargs="*", default=[])
    a = ap.parse_args(argv)
    now = datetime.now(timezone.utc).isoformat()
    if a.npz and a.npz.exists():
        layers = load_npz(a.npz)
        rec = {"status": "OK", "source": str(a.npz), "n_layers": len(layers), **run_probe(layers)}
    else:
        rec = {"status": "BLOCKED_MISSING_TENSORS", "verdict": None, "searched_paths": a.searched,
               "capture_command": CAPTURE_CMD}
    rec["generated_utc"] = now
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(rec, indent=2))
    print(rec["status"], rec.get("verdict"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
