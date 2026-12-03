#!/usr/bin/env python3
"""Offline local-affine K-cache simulation (KVQ-LOCAL-AFFINE-AND-SCALE-GATES-1).

Extends the closed KVQ-KMEAN-SIM-1 harness idea with two arms families, NumPy only,
zero GPU / llama.cpp:

1. **Rotated key-projection bias subtract/restore.** Keys carry a per-channel
   projection bias ``b``. After an orthonormal Walsh-Hadamard rotation ``H`` the bias
   becomes ``b @ H``; we subtract it before quantization and restore it after
   dequantization (``K_hat = deq(q(K_rot - bH)) + bH``). Attention logits are invariant
   to the orthonormal rotation, so any difference vs the un-rotated reference is
   purely quantization error.
2. **Token-wise vs channel-wise grouping** of asymmetric (min/max affine) 2/4-bit K
   quantization. Token-wise groups ``g`` consecutive channels of one token; channel-wise
   groups ``g`` consecutive tokens of one channel (KIVI-style).

Every arm is scored on attention KLD vs the FP32 reference AND on a task loss
(cross-entropy of a fixed readout against the reference greedy labels). MSE is
reported for diagnostics only and is never decisive (``decisive_metrics`` excludes it).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import sys
from typing import Any

import numpy as np

SCHEMA_VERSION = "epyc.kvq_local_affine_sim.v1"
TASK_ID = "KVQ-LOCAL-AFFINE-AND-SCALE-GATES-1"
GROUPINGS = ("token", "channel")
BITS = (2, 4)
DECISIVE_METRICS = ("attn_kld", "task_loss_delta")


# --------------------------------------------------------------------------- rotation
def hadamard(d: int) -> np.ndarray:
    """Orthonormal Sylvester Hadamard matrix of size ``d`` (power of two)."""
    if d <= 0 or d & (d - 1):
        raise ValueError(f"hadamard size must be a positive power of two, got {d}")
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


# ------------------------------------------------------------------------ quantization
def affine_quant_dequant(x: np.ndarray, bits: int, group: int, grouping: str) -> np.ndarray:
    """Asymmetric min/max affine quantize->dequantize of a ``(T, d)`` K matrix.

    ``grouping='token'``: groups of ``group`` channels within each token row.
    ``grouping='channel'``: groups of ``group`` tokens within each channel column.
    """
    if bits not in BITS:
        raise ValueError(f"bits must be one of {BITS}, got {bits}")
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}, got {grouping!r}")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("expected a 2-D (tokens, channels) matrix")
    work = x if grouping == "token" else x.T
    rows, cols = work.shape
    if group <= 0 or cols % group:
        raise ValueError(f"group={group} must divide the grouped axis length {cols}")
    blocks = work.reshape(rows, cols // group, group)
    lo = blocks.min(axis=-1, keepdims=True)
    hi = blocks.max(axis=-1, keepdims=True)
    qmax = (1 << bits) - 1
    scale = (hi - lo) / qmax
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint((blocks - lo) / safe), 0, qmax)
    deq = (q * scale + lo).reshape(rows, cols)
    return deq if grouping == "token" else deq.T


# ----------------------------------------------------------------------------- metrics
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def attention_probs(q: np.ndarray, k: np.ndarray, causal: bool = True) -> np.ndarray:
    logits = (q @ k.T) / np.sqrt(q.shape[-1])
    if causal and q.shape[0] == k.shape[0]:
        mask = np.triu(np.ones(logits.shape, dtype=bool), k=1)
        logits = np.where(mask, -np.inf, logits)
    return _softmax(logits)


def mean_kld(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=-1)))


def task_loss(out: np.ndarray, readout: np.ndarray, labels: np.ndarray) -> float:
    """Mean next-token cross-entropy of ``out @ readout`` against ``labels``."""
    logp = np.log(np.clip(_softmax(out @ readout), 1e-12, 1.0))
    return float(-np.mean(logp[np.arange(labels.shape[0]), labels]))


# ------------------------------------------------------------------------------ fixture
@dataclass(frozen=True)
class SimConfig:
    tokens: int = 128
    dim: int = 64
    vocab: int = 32
    bias_scale: float = 6.0
    bias_channels: int = 8
    seed: int = 0


def make_fixture(cfg: SimConfig) -> dict[str, np.ndarray]:
    """Synthetic Q/K/V with a strong sparse key-projection bias (the regime that motivates
    bias subtraction: a few outlier channels dominate the per-group dynamic range)."""
    rng = np.random.default_rng(cfg.seed)
    q = rng.standard_normal((cfg.tokens, cfg.dim))
    k_core = rng.standard_normal((cfg.tokens, cfg.dim))
    bias = np.zeros(cfg.dim)
    idx = rng.choice(cfg.dim, size=min(cfg.bias_channels, cfg.dim), replace=False)
    bias[idx] = cfg.bias_scale * rng.choice([-1.0, 1.0], size=idx.size)
    v = rng.standard_normal((cfg.tokens, cfg.dim))
    readout = rng.standard_normal((cfg.dim, cfg.vocab)) * 2.0
    return {"q": q, "k": k_core + bias, "v": v, "bias": bias, "readout": readout}


# --------------------------------------------------------------------------------- arms
def run_arm(
    fx: dict[str, np.ndarray],
    *,
    bits: int,
    grouping: str,
    group: int,
    rotate: bool,
    bias_mode: str,
) -> dict[str, Any]:
    """Quantize K under one arm and score it against the FP32 reference.

    ``bias_mode``: ``none`` | ``known`` (subtract the true projection bias) |
    ``estimated`` (subtract the per-channel mean of K, i.e. a calibrated bias).
    """
    if bias_mode not in ("none", "known", "estimated"):
        raise ValueError(f"unknown bias_mode {bias_mode!r}")
    q, k, v, readout = fx["q"], fx["k"], fx["v"], fx["readout"]
    p_ref = attention_probs(q, k)
    out_ref = p_ref @ v
    labels = np.argmax(out_ref @ readout, axis=-1)
    loss_ref = task_loss(out_ref, readout, labels)

    h = hadamard(k.shape[1]) if rotate else np.eye(k.shape[1])
    k_rot, q_rot = k @ h, q @ h
    if bias_mode == "known":
        mu = fx["bias"] @ h
    elif bias_mode == "estimated":
        mu = k_rot.mean(axis=0)
    else:
        mu = np.zeros(k.shape[1])
    k_hat = affine_quant_dequant(k_rot - mu, bits, group, grouping) + mu  # restore
    p_hat = attention_probs(q_rot, k_hat)
    out_hat = p_hat @ v
    loss_hat = task_loss(out_hat, readout, labels)
    return {
        "bits": bits,
        "grouping": grouping,
        "group": group,
        "rotate": rotate,
        "bias_mode": bias_mode,
        "attn_kld": mean_kld(p_ref, p_hat),
        "task_loss": loss_hat,
        "task_loss_ref": loss_ref,
        "task_loss_delta": loss_hat - loss_ref,
        "greedy_agreement": float(np.mean(np.argmax(out_hat @ readout, -1) == labels)),
        "k_mse_diagnostic_only": float(np.mean((k_hat - k_rot) ** 2)),
    }


@dataclass(frozen=True)
class GateThresholds:
    min_kld_reduction: float = 0.10  # bias-subtract must cut KLD by >=10% vs baseline
    max_task_loss_regression: float = 1e-9  # must not worsen task loss (fp noise tol)


def gate_bias_subtract(baseline: dict[str, Any], candidate: dict[str, Any],
                       th: GateThresholds = GateThresholds()) -> dict[str, Any]:
    """Fail-closed accept/reject of a candidate arm vs its baseline on KLD + task loss.

    MSE is never consulted. Non-finite metrics reject.
    """
    reasons: list[str] = []
    for m in DECISIVE_METRICS:
        for name, arm in (("baseline", baseline), ("candidate", candidate)):
            if m not in arm or not np.isfinite(arm[m]):
                reasons.append(f"{name} missing/non-finite {m}")
    if reasons:
        return {"accept": False, "reasons": reasons}
    b_kld, c_kld = baseline["attn_kld"], candidate["attn_kld"]
    kld_red = (b_kld - c_kld) / b_kld if b_kld > 0 else 0.0
    loss_reg = candidate["task_loss_delta"] - baseline["task_loss_delta"]
    if kld_red < th.min_kld_reduction:
        reasons.append(f"kld_reduction {kld_red:.4f} < {th.min_kld_reduction}")
    if loss_reg > th.max_task_loss_regression:
        reasons.append(f"task_loss regression {loss_reg:.6f} > {th.max_task_loss_regression}")
    return {
        "accept": not reasons,
        "kld_reduction": kld_red,
        "task_loss_regression": loss_reg,
        "reasons": reasons,
        "decisive_metrics": list(DECISIVE_METRICS),
    }


def run_sweep(cfg: SimConfig, group: int = 32) -> dict[str, Any]:
    fx = make_fixture(cfg)
    arms: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    for bits in BITS:
        for grouping in GROUPINGS:
            base = run_arm(fx, bits=bits, grouping=grouping, group=group, rotate=True,
                           bias_mode="none")
            arms.append(base)
            for mode in ("known", "estimated"):
                cand = run_arm(fx, bits=bits, grouping=grouping, group=group, rotate=True,
                               bias_mode=mode)
                arms.append(cand)
                gates.append({"bits": bits, "grouping": grouping, "bias_mode": mode,
                              **gate_bias_subtract(base, cand)})
    best = {}
    for bits in BITS:
        by_g = {a["grouping"]: a for a in arms if a["bits"] == bits and a["bias_mode"] == "none"}
        best[str(bits)] = min(by_g, key=lambda g: (by_g[g]["attn_kld"], by_g[g]["task_loss"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "config": asdict(cfg),
        "group": group,
        "decisive_metrics": list(DECISIVE_METRICS),
        "arms": arms,
        "bias_subtract_gates": gates,
        "best_grouping_by_bits_no_bias": best,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--bias-scale", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = SimConfig(tokens=args.tokens, dim=args.dim, bias_scale=args.bias_scale, seed=args.seed)
    json.dump(run_sweep(cfg, group=args.group), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
