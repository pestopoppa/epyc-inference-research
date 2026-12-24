#!/usr/bin/env python3
"""MOE-CASE-ALPHA-1 offline screen: per-expert weight-norm dispersion and
CASE (p_i*||W_i||) vs gate-only (p_i) top-k rank-flip rate on a real GGUF."""
from __future__ import annotations

import argparse
import glob
import json
import re

import numpy as np

QK = 32
BLK = 34  # Q8_0 block: fp16 scale + 32 int8


def q8_0_expert_sqnorm(raw: np.ndarray, n_expert: int) -> np.ndarray:
    """Exact squared Frobenius norm per expert from raw Q8_0 bytes (expert-major)."""
    blocks = raw.reshape(n_expert, -1, BLK)
    d = blocks[:, :, :2].copy().view(np.float16).astype(np.float64)[:, :, 0]
    q = blocks[:, :, 2:].view(np.int8).astype(np.float64)
    return (d * d * (q * q).sum(-1)).sum(-1)


def dispersion(norms: np.ndarray) -> dict:
    n = np.asarray(norms, dtype=np.float64)
    return {"mean": float(n.mean()), "cv": float(n.std() / n.mean()),
            "min_max_ratio": float(n.min() / n.max()), "var": float(n.var())}


def rank_flip(norms: np.ndarray, k: int, sigma: float, trials: int, seed: int) -> dict:
    """Synthetic router probs softmax(N(0,sigma)); flip = topk(p) != topk(p*norm)."""
    rng = np.random.default_rng(seed)
    n = np.asarray(norms, dtype=np.float64)
    n = n / n.mean()
    logits = rng.normal(0, sigma, (trials, n.size))
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    a = np.argpartition(-p, k - 1, axis=1)[:, :k]
    b = np.argpartition(-(p * n), k - 1, axis=1)[:, :k]
    sa = np.zeros(p.shape, bool)
    sb = np.zeros(p.shape, bool)
    np.put_along_axis(sa, a, True, 1)
    np.put_along_axis(sb, b, True, 1)
    swapped = (sa & ~sb).sum(1)
    w = p * n  # contribution proxy; mass captured by each selection
    cm = float(((w * sb).sum(1) / (w * sa).sum(1)).mean())
    return {"k": k, "sigma": sigma, "set_flip_rate": float((swapped > 0).mean()),
            "mean_swapped_experts": float(swapped.mean()), "frac_slots_swapped": float(swapped.mean() / k),
            "case_over_gate_contrib_mass": cm}


def scan(gguf_glob: str, layers: list[int], kinds=("down", "gate", "up")) -> dict:
    from gguf import GGUFReader
    want = {f"blk.{li}.ffn_{k}_exps.weight": (li, k) for li in layers for k in kinds}
    out: dict = {}
    for f in sorted(glob.glob(gguf_glob)):
        for t in GGUFReader(f).tensors:
            if t.name in want and t.tensor_type.name == "Q8_0":
                ne = int(t.shape[-1])
                li, k = want[t.name]
                out.setdefault(li, {})[k] = np.sqrt(q8_0_expert_sqnorm(np.asarray(t.data).reshape(-1), ne))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-0000*.gguf")
    ap.add_argument("--layers", default="0,10,20,30,39")
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--out", required=True, help="output json path")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    norms = scan(a.gguf, layers)
    res = {"model": "Qwen4-35B-A3B-Q8_0", "norm": "frobenius", "layers": {}, "rank_flip": {}}
    for li, d in sorted(norms.items()):
        res["layers"][str(li)] = {k: {kk: round(v, 6) for kk, v in dispersion(x).items()} for k, x in d.items()}
        comb = np.sqrt(sum(x ** 2 for x in d.values()))
        res["layers"][str(li)]["combined"] = {kk: round(v, 6) for kk, v in dispersion(comb).items()}
        for k in (4, 6):
            for s in (1.0, 2.0):
                r = rank_flip(d.get("down", comb), k, s, a.trials, li)
                res["rank_flip"][f"L{li}_k{k}_s{s}"] = {kk: round(v, 6) for kk, v in r.items()}
    cvs = [v["down"]["cv"] for v in res["layers"].values() if "down" in v]
    fl = [v["set_flip_rate"] for v in res["rank_flip"].values()]
    res["summary"] = {"down_cv_mean": round(float(np.mean(cvs)), 6), "down_cv_max": round(float(np.max(cvs)), 6),
                      "flip_rate_mean": round(float(np.mean(fl)), 6), "flip_rate_max": round(float(np.max(fl)), 6)}
    s = json.dumps(res, indent=1)
    assert not re.search(r"\d{12,19}", s)
    with open(a.out, "w") as fh:
        fh.write(s)
    print(json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
