#!/usr/bin/env python3
"""Small fixed-rate spherical-code GPTQ mechanism probe; not a Leech codec."""
import argparse
import json
from pathlib import Path

import numpy as np

BLOCK = 8
GAIN_STEP = 1 / 32


def hadamard(n):
    if n < 1 or n & (n - 1):
        raise ValueError("Hadamard dimension must be a power of two")
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def codebook():
    rng = np.random.default_rng(413)
    half = rng.normal(size=(128, BLOCK))
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    return np.concatenate((half, -half))


def quantize_column(column, book):
    blocks = column.reshape(-1, BLOCK)
    norms = np.linalg.norm(blocks, axis=1)
    # Fixed, globally specified 8-bit gain grid: no per-layer scale metadata.
    gains = np.clip(np.rint(norms / GAIN_STEP), 0, 255) * GAIN_STEP
    indices = np.argmax(blocks @ book.T, axis=1)
    return (book[indices] * gains[:, None]).reshape(-1)


def reset_shells(values, radii):
    blocks = values.reshape(-1, BLOCK, values.shape[-1])
    norms = np.linalg.norm(blocks, axis=1)
    scale = np.divide(radii, norms, out=np.ones_like(norms), where=norms > 1e-15)
    return (blocks * scale[:, None, :]).reshape(values.shape)


def quantize(w, x, spherical=False, feedback=True):
    h = x @ x.T / x.shape[1]
    h.flat[:: len(h) + 1] += 0.01 * np.mean(np.diag(h))
    inv_chol = np.linalg.cholesky(np.linalg.inv(h)).T
    work = w.copy()
    result = np.empty_like(w)
    book = codebook()
    for i in range(w.shape[1]):
        q = quantize_column(work[:, i], book)
        result[:, i] = q
        if feedback and i + 1 < w.shape[1]:
            future = work[:, i + 1:]
            radii = np.linalg.norm(future.reshape(-1, BLOCK, future.shape[1]), axis=1)
            future -= ((work[:, i] - q) / inv_chol[i, i])[:, None] * inv_chol[i, i + 1:]
            if spherical:
                work[:, i + 1:] = reset_shells(future, radii)
    return result


def metrics(w, q, x, head):
    y, yq = w @ x, q @ x
    mse = np.sum((y - yq) ** 2) / np.sum(y ** 2)
    logits, logits_q = head @ y, head @ yq
    logits -= logits.max(axis=0)
    logits_q -= logits_q.max(axis=0)
    p = np.exp(logits)
    p /= p.sum(axis=0)
    logp = logits - np.log(np.exp(logits).sum(axis=0))
    logq = logits_q - np.log(np.exp(logits_q).sum(axis=0))
    return {"weighted_mse": float(mse), "proxy_kld": float(np.mean(np.sum(p * (logp - logq), axis=0)))}


def experiment(seed=91):
    rng = np.random.default_rng(seed)
    n, rows = 32, 32
    layers = {}
    for kind in ("linear", "moe"):
        w = rng.standard_t(5 if kind == "linear" else 3, size=(rows, n)) * 0.12
        cov = rng.normal(size=(n, n)) / np.sqrt(n)
        cal = cov @ rng.normal(size=(n, 256))
        held = cov @ rng.normal(size=(n, 256))
        head = rng.normal(size=(16, rows)) / np.sqrt(rows)
        layers[kind] = (w, cal, held, head)
    arms = {}
    for rotated in (False, True):
        for spherical in (False, True):
            name = ("spherical" if spherical else "euclidean") + ("_on" if rotated else "_off")
            per_layer = {}
            for kind, (w, cal, held, head) in layers.items():
                h = hadamard(n) if rotated else np.eye(n)
                q = quantize(w @ h, h.T @ cal, spherical=spherical) @ h.T
                per_layer[kind] = metrics(w, q, held, head)
            arms[name] = {"layers": per_layer, **{key: float(np.mean([v[key] for v in per_layer.values()])) for key in ("weighted_mse", "proxy_kld")}}
    deltas = {}
    for rotation in ("off", "on"):
        a, b = arms["euclidean_" + rotation], arms["spherical_" + rotation]
        deltas[rotation] = {k: b[k] - a[k] for k in ("weighted_mse", "proxy_kld")}
    wins = [d["weighted_mse"] < 0 and d["proxy_kld"] < 0 for d in deltas.values()]
    verdict = "GO" if all(wins) else "DROP" if not any(wins) and all(d["weighted_mse"] > 0 and d["proxy_kld"] > 0 for d in deltas.values()) else "HOLD"
    return {"experiment": "QUANT-LLVQ-SPHERICAL-GPTQ-1", "seed": seed, "arms": arms, "spherical_minus_euclidean": deltas, "verdict": verdict, "verdict_rule": "GO if both metrics improve in both rotation settings; DROP if both worsen in both; otherwise HOLD", "accounting": {"block_weights": 8, "shape_index_bits": 8, "gain_bits": 8, "gain_step": GAIN_STEP, "codebook": "fixed deterministic 256 unit vectors, shared external specification", "effective_bpw": 2.0, "metadata": "fixed codebook, gain grid and Hadamard are shared specifications; no per-layer metadata or padding", "finetune_tokens": 0}, "limitations": ["Synthetic heavy-tailed layers only; no model quality or throughput claim", "Random spherical codebook is a mechanism proxy, not the Leech lattice or LLVQ codec", "Codebook specification and transform compute are excluded from per-weight storage", "Shell reset uses the current pre-update radius per eight output weights and future column"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = experiment()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arms": result["arms"], "deltas": result["spherical_minus_euclidean"], "verdict": result["verdict"]}, indent=2))


if __name__ == "__main__":
    main()
