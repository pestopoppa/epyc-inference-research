#!/usr/bin/env python3
"""INF-80 3-Test KV-Quant Causality & Prefix-Consistency Gate (KVQ-CAUSAL-LEAK-GATE-1).

Implements the three-test causality gate derived from:
  - Sarvam AI (`arXiv:2611.36044v1`, intake-3233): Tests A & B
  - MatX (`matx.com/research/leaky_quantization`, intake-3248): Test C + <=4-bit FP16/BF16 diagonal rule

Tests:
  A. Fixed-shape 2^10 suffix-V intervention at coprime cuts
     `c_b = 32*b + ((7*b + 1) % 32)` over 2^10 (1024) tokens -> requires 0.0 causal bleed.
  B. Full-sequence vs prefix-only prefill consistency -> top-1 flip rate & mean KL vs F16.
  C. MatX parallel-prefill vs token-by-token autoregressive NLL gap -> |dNLL| <= 1e-4.

Also validates KV quantization policies, enforcing head-dim-local layout (`v_trans=false`,
C27-r3 `-fa on` structurally immune baseline) or mandatory unquantized FP16/BF16 diagonal
tiles (`b_i == b_j`) for any future <=4-bit token-axis V kernel.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np

SCHEMA_VERSION = "epyc.kvq_causal_leak_gate.v1"
TASK_ID = "KVQ-CAUSAL-LEAK-GATE-1"
DEFAULT_BLOCK_SIZE = 32
DEFAULT_SEQ_LEN = 1024
DEFAULT_SUFFIX_SCALE = 1024.0  # 2^10
GATE_MAX_ABS_BLEED = 0.0
GATE_MAX_ABS_DNLL = 1e-4
GATE_FLIP_MULT_VS_F16 = 1.5
GATE_KL_MULT_VS_F16 = 4.0
GATE_ZERO_F16_FLIP_FLOOR = 1e-4
GATE_ZERO_F16_KL_FLOOR = 1e-7

# Verified against llama.cpp-experimental C27-r3 commit dc7f6eb49
C27_R3_KV_IMMUNITY_EVIDENCE: dict[str, Any] = {
    "commit": "dc7f6eb49",
    "flash_attn_default_flag": "-fa on",
    "v_trans_when_fa_on": False,
    "status": "structurally_immune",
    "source_anchors": [
        {
            "file": "src/llama-model.cpp",
            "line": 2456,
            "expression": "/* attn_v_trans */ !cparams.flash_attn",
            "note": "Also identically set for hybrid_idx (line 2476) and hybrid (line 2497).",
        },
        {
            "file": "src/llama-kv-cache.cpp",
            "lines": "1489-1496",
            "expression": (
                "if (!v_trans) { ggml_view_4d(ctx, v, hparams.n_embd_head_v(il), "
                "hparams.n_head_kv(il), n_kv, ns, ...); }"
            ),
            "note": (
                "When v_trans == false, V is contiguous along head_dim (ne[0]=n_embd_head_v); "
                "32-element Q8_0/Q4_0/IQ4_NL blocks pack 32 features of a single token (zero cross-token scale sharing)."
            ),
        },
    ],
}

# MXFP4 E2M1 positive levels: {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, plus 0.0
_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_LEVELS = np.concatenate([-_E2M1_POS[:0:-1], _E2M1_POS])


@dataclass(frozen=True)
class KVQuantPolicy:
    """Declarative KV-cache V-tensor quantization & boundary layout policy."""

    name: str
    bits: int
    v_trans: bool
    diagonal_dtype: str  # "fp16" | "bf16" | "fp32" | "quantized"
    causal_boundary_mode: str  # "head_dim_local" | "unquantized_diagonal" | "token_local_scale_fold" | "shared_token_block"
    block_size: int = DEFAULT_BLOCK_SIZE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyCheckResult:
    passed: bool
    policy_name: str
    reason: str
    structurally_immune: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_kv_quant_policy(policy: KVQuantPolicy) -> PolicyCheckResult:
    """Validate whether a KV V-quantization policy preserves strict causal prefix invariance."""
    if policy.bits <= 0:
        return PolicyCheckResult(
            passed=False,
            policy_name=policy.name,
            reason=f"Invalid bit width {policy.bits}",
            structurally_immune=False,
        )

    if not policy.v_trans:
        if policy.causal_boundary_mode == "head_dim_local":
            return PolicyCheckResult(
                passed=True,
                policy_name=policy.name,
                reason="head_dim_local (v_trans=false): strictly token-local blocks, zero cross-token scale sharing.",
                structurally_immune=True,
            )
        return PolicyCheckResult(
            passed=False,
            policy_name=policy.name,
            reason=(
                f"v_trans=false requires causal_boundary_mode='head_dim_local', "
                f"got '{policy.causal_boundary_mode}'."
            ),
            structurally_immune=False,
        )

    # Token-axis V blocking (v_trans=True)
    if policy.causal_boundary_mode == "shared_token_block":
        return PolicyCheckResult(
            passed=False,
            policy_name=policy.name,
            reason=(
                "Rejected: shared_token_block on token-axis V leaks masked future tokens "
                "through shared block scales across the causal boundary."
            ),
            structurally_immune=False,
        )

    if policy.bits <= 4:
        if (
            policy.causal_boundary_mode == "unquantized_diagonal"
            and policy.diagonal_dtype.lower() in {"fp16", "bf16", "fp32"}
        ):
            return PolicyCheckResult(
                passed=True,
                policy_name=policy.name,
                reason=(
                    f"<=4-bit token-axis V approved with mandatory {policy.diagonal_dtype.upper()} "
                    "unquantized block-diagonal tile (b_i == b_j)."
                ),
                structurally_immune=True,
            )
        return PolicyCheckResult(
            passed=False,
            policy_name=policy.name,
            reason=(
                f"<=4-bit token-axis V ({policy.bits}-bit) MUST use causal_boundary_mode='unquantized_diagonal' "
                f"with FP16/BF16 diagonal tile (got mode='{policy.causal_boundary_mode}', "
                f"diagonal_dtype='{policy.diagonal_dtype}'). Scale folding fails under <=4-bit dynamic range."
            ),
            structurally_immune=False,
        )

    # >= 8-bit token-axis V
    if (
        policy.causal_boundary_mode == "unquantized_diagonal"
        and policy.diagonal_dtype.lower() in {"fp16", "bf16", "fp32"}
    ):
        return PolicyCheckResult(
            passed=True,
            policy_name=policy.name,
            reason=f">={policy.bits}-bit token-axis V approved with {policy.diagonal_dtype.upper()} diagonal tile.",
            structurally_immune=True,
        )
    if policy.causal_boundary_mode == "token_local_scale_fold":
        return PolicyCheckResult(
            passed=True,
            policy_name=policy.name,
            reason=f">={policy.bits}-bit token-axis V approved with token-local boundary scale folding.",
            structurally_immune=True,
        )
    return PolicyCheckResult(
        passed=False,
        policy_name=policy.name,
        reason=(
            f"Unsupported boundary config for {policy.bits}-bit token-axis V: "
            f"mode='{policy.causal_boundary_mode}', diagonal_dtype='{policy.diagonal_dtype}'."
        ),
        structurally_immune=False,
    )


def enforce_fp16_bf16_diagonal(policy: KVQuantPolicy) -> PolicyCheckResult:
    """Enforce the FP16/BF16 diagonal requirement (raises ValueError on unsafe <=4-bit token-axis V)."""
    res = validate_kv_quant_policy(policy)
    if not res.passed:
        raise ValueError(res.reason)
    return res


def coprime_cuts(seq_len: int, block_size: int = DEFAULT_BLOCK_SIZE) -> list[int]:
    """Generate Sarvam coprime cut indices c_b = 32*b + ((7*b + 1) % 32) < seq_len - 1."""
    if block_size != 32:
        raise ValueError("Coprime cut formula 32*b + ((7*b + 1) % 32) requires block_size=32.")
    cuts: list[int] = []
    num_blocks = (seq_len + block_size - 1) // block_size
    for b in range(num_blocks):
        c_b = block_size * b + ((7 * b + 1) % block_size)
        if c_b < seq_len - 1:
            cuts.append(c_b)
    return cuts


def _round_to_fp16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float64)


def _round_to_bf16(x: np.ndarray) -> np.ndarray:
    arr = x.astype(np.float32)
    u32 = arr.view(np.uint32)
    # Round-to-nearest-even to upper 16 bits
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32).astype(np.float64)


def _quantize_mxfp4_block(block: np.ndarray, *, axis: int | None = None) -> np.ndarray:
    """Quantize array slice using shared maxabs MXFP4 E2M1 scale (max level 6.0)."""
    if axis is None:
        maxabs = float(np.max(np.abs(block)))
        if maxabs == 0.0:
            return np.zeros_like(block, dtype=np.float64)
        scale = maxabs / 6.0
        norm = block / scale
        idx = np.abs(norm[..., None] - _E2M1_LEVELS).argmin(axis=-1)
        return _E2M1_LEVELS[idx] * scale

    maxabs = np.max(np.abs(block), axis=axis, keepdims=True)
    safe_scale = np.where(maxabs > 0.0, maxabs / 6.0, 1.0)
    norm = block / safe_scale
    idx = np.abs(norm[..., None] - _E2M1_LEVELS).argmin(axis=-1)
    q = _E2M1_LEVELS[idx] * safe_scale
    return np.where(maxabs > 0.0, q, 0.0)


def _quantize_symmetric_block(
    block: np.ndarray, bits: int = 4, *, axis: int | None = None
) -> np.ndarray:
    """Quantize array slice with shared symmetric integer/E2M1 RTN block scale."""
    if bits == 4:
        return _quantize_mxfp4_block(block, axis=axis)
    qmax = float((1 << (bits - 1)) - 1)
    if axis is None:
        maxabs = float(np.max(np.abs(block)))
        if maxabs == 0.0:
            return np.zeros_like(block, dtype=np.float64)
        scale = maxabs / qmax
        return np.clip(np.round(block / scale), -qmax, qmax) * scale

    maxabs = np.max(np.abs(block), axis=axis, keepdims=True)
    safe_scale = np.where(maxabs > 0.0, maxabs / qmax, 1.0)
    q = np.clip(np.round(block / safe_scale), -qmax, qmax) * safe_scale
    return np.where(maxabs > 0.0, q, 0.0)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _kl_divergence(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    log_p = _log_softmax(logits_p)
    log_q = _log_softmax(logits_q)
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(0.0, kl)


class CausalEvaluator(Protocol):
    """Protocol implemented by models/harnesses evaluated by the 3-test causality gate."""

    @property
    def name(self) -> str: ...

    @property
    def policy(self) -> KVQuantPolicy: ...

    def forward_logits_with_v_suffix_scale(
        self,
        seq_idx: int,
        cut_pos: int | None,
        suffix_scale: float,
    ) -> np.ndarray:
        """Return logits [seq_len, vocab] with V[j > cut_pos] scaled by `suffix_scale`."""
        ...

    def forward_full_and_prefix_at_cut(
        self,
        seq_idx: int,
        cut_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (logits_full[cut_pos], logits_prefix[cut_pos]) of shape [vocab]."""
        ...

    def compute_nll_parallel_and_ar(self, seq_idx: int) -> tuple[float, float]:
        """Return (mean_nll_parallel, mean_nll_ar) over a single sequence."""
        ...


class SyntheticCausalAttentionHarness:
    """Deterministic pure-NumPy causal attention + LM head simulator for KV-quant verification.

    Supports four concrete KV quantization modes:
      - ``f16_reference``: unquantized FP16 V (`v_trans=False`).
      - ``head_dim_blocked``: head-dim-local 32-elem block quantization (`v_trans=False`,
        mirroring C27-r3 `-fa on` Q8_0/Q4_0/IQ4_NL layout).
      - ``leaky_token_axis``: token-axis 32-token V block quantization (`v_trans=True`),
        optionally planted on a single block (`planted_leak_block != None`) with all other
        blocks head-dim-local to model a localized regression.
      - ``causal_diagonal_token_axis``: token-axis 32-token V block quantization for strictly
        past blocks (`b_j < b_i`) paired with mandatory FP16/BF16 unquantized diagonal tile
        (`b_j == b_i`).
    """

    def __init__(
        self,
        *,
        mode: str,
        bits: int = 4,
        diagonal_dtype: str = "fp16",
        block_size: int = DEFAULT_BLOCK_SIZE,
        seq_len: int = DEFAULT_SEQ_LEN,
        d_head: int = 64,
        vocab_size: int = 128,
        num_sequences: int = 16,
        seed: int = 20261201,
        planted_leak_block: int | None = None,
    ) -> None:
        if d_head % block_size != 0:
            raise ValueError(f"d_head ({d_head}) must be divisible by block_size ({block_size}).")
        self.mode = mode
        self.bits = bits
        self.diagonal_dtype = diagonal_dtype
        self.block_size = block_size
        self.seq_len = seq_len
        self.d_head = d_head
        self.vocab_size = vocab_size
        self.num_sequences = num_sequences
        self.seed = seed
        self.planted_leak_block = planted_leak_block

        if mode == "f16_reference":
            self._policy = KVQuantPolicy(
                name="f16_reference",
                bits=16,
                v_trans=False,
                diagonal_dtype="fp16",
                causal_boundary_mode="head_dim_local",
                block_size=block_size,
            )
        elif mode == "head_dim_blocked":
            self._policy = KVQuantPolicy(
                name=f"head_dim_q{bits}_v_trans_false",
                bits=bits,
                v_trans=False,
                diagonal_dtype="quantized",
                causal_boundary_mode="head_dim_local",
                block_size=block_size,
            )
        elif mode == "leaky_token_axis":
            suffix = f"_block{planted_leak_block}" if planted_leak_block is not None else ""
            self._policy = KVQuantPolicy(
                name=f"leaky_token_axis_q{bits}{suffix}",
                bits=bits,
                v_trans=True,
                diagonal_dtype="quantized",
                causal_boundary_mode="shared_token_block",
                block_size=block_size,
            )
        elif mode == "causal_diagonal_token_axis":
            self._policy = KVQuantPolicy(
                name=f"causal_diag_{diagonal_dtype}_token_axis_q{bits}",
                bits=bits,
                v_trans=True,
                diagonal_dtype=diagonal_dtype,
                causal_boundary_mode="unquantized_diagonal",
                block_size=block_size,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        rng = np.random.default_rng(seed)
        self._w_out = rng.normal(0.0, 1.0 / np.sqrt(d_head), size=(d_head, vocab_size))
        self._sequences: list[dict[str, np.ndarray]] = []
        self._full_logits_cache: dict[int, np.ndarray] = {}
        for s_idx in range(num_sequences):
            s_rng = np.random.default_rng(seed + 1009 * (s_idx + 1))
            q = s_rng.normal(0.0, 1.0, size=(seq_len, d_head))
            k = s_rng.normal(0.0, 1.0, size=(seq_len, d_head))
            # Realistic heavy-tailed V (with occasional token outliers that trigger
            # cross-token underflow when quantized along the token axis, as in MatX/Sarvam).
            v = s_rng.normal(0.0, 0.25, size=(seq_len, d_head))
            outlier_cols = min(16, d_head)
            for b in range(seq_len // block_size):
                outlier_pos = b * block_size + (block_size - 2)
                if outlier_pos < seq_len:
                    v[outlier_pos, :outlier_cols] = 8.0 if (b % 2 == 0) else -8.0
            targets = s_rng.integers(0, vocab_size, size=(seq_len - 1,))

            scores = (q @ k.T) / np.sqrt(float(d_head))
            mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
            scores_masked = scores + mask
            scores_masked -= np.max(scores_masked, axis=-1, keepdims=True)
            exp_s = np.exp(scores_masked)
            exp_s *= np.tril(np.ones((seq_len, seq_len), dtype=np.float64))
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

            self._sequences.append({"q": q, "k": k, "v": v, "probs": probs, "targets": targets})

    @property
    def name(self) -> str:
        return self._policy.name

    @property
    def policy(self) -> KVQuantPolicy:
        return self._policy

    def _quantize_v_head_dim(self, v: np.ndarray) -> np.ndarray:
        n_tok, d = v.shape
        bs = self.block_size
        v_blk = v.reshape(n_tok, d // bs, bs)
        return _quantize_symmetric_block(v_blk, self.bits, axis=-1).reshape(n_tok, d)

    def _quantize_v_token_blocks(
        self,
        v: np.ndarray,
        *,
        active_limit: int | None = None,
        only_block: int | None = None,
    ) -> np.ndarray:
        n_tok, d = v.shape
        bs = self.block_size
        if only_block is None and active_limit is None and n_tok % bs == 0:
            v_blk = v.reshape(n_tok // bs, bs, d)
            return _quantize_symmetric_block(v_blk, self.bits, axis=1).reshape(n_tok, d)

        out = self._quantize_v_head_dim(v) if only_block is not None else np.empty_like(v, dtype=np.float64)
        num_blocks = (n_tok + bs - 1) // bs
        for b in range(num_blocks):
            if only_block is not None and b != only_block:
                continue
            r0 = b * bs
            r1 = min(n_tok, r0 + bs)
            r_eff_end = min(r1, active_limit + 1) if active_limit is not None else r1
            if r_eff_end <= r0:
                continue
            out[r0:r_eff_end, :] = _quantize_symmetric_block(
                v[r0:r_eff_end, :], self.bits, axis=0
            )
        return out

    def _diag_cast(self, v: np.ndarray) -> np.ndarray:
        if self.diagonal_dtype.lower() == "bf16":
            return _round_to_bf16(v)
        if self.diagonal_dtype.lower() == "fp16":
            return _round_to_fp16(v)
        return v.astype(np.float64)

    def _compute_attn_outputs(
        self,
        probs: np.ndarray,
        v: np.ndarray,
        *,
        n_active: int | None = None,
        ar_step: int | None = None,
    ) -> np.ndarray:
        v_eff = v if n_active is None else v[:n_active]
        p_eff = probs if n_active is None else probs[:n_active, :n_active]

        if self.mode == "f16_reference":
            v_q = _round_to_fp16(v_eff)
            return p_eff @ v_q

        if self.mode == "head_dim_blocked":
            v_q = self._quantize_v_head_dim(v_eff)
            return p_eff @ v_q

        if self.mode == "leaky_token_axis":
            v_q = self._quantize_v_token_blocks(
                v_eff,
                active_limit=ar_step,
                only_block=self.planted_leak_block,
            )
            return p_eff @ v_q

        # causal_diagonal_token_axis:
        # Completed blocks b_j < b_i use token-axis quantized V;
        # Diagonal tile b_j == b_i uses mandatory unquantized FP16/BF16 V!
        bs = self.block_size
        v_quant_blocks = self._quantize_v_token_blocks(v_eff, active_limit=ar_step)
        v_diag_unquant = self._diag_cast(v_eff)

        m_tok = p_eff.shape[0]
        out = np.zeros((m_tok, self.d_head), dtype=np.float64)
        num_blocks = (m_tok + bs - 1) // bs
        for b in range(num_blocks):
            r0 = b * bs
            r1 = min(m_tok, r0 + bs)
            if r0 > 0:
                out[r0:r1] += p_eff[r0:r1, :r0] @ v_quant_blocks[:r0]
            out[r0:r1] += p_eff[r0:r1, r0:r1] @ v_diag_unquant[r0:r1]
        return out

    def forward_logits_with_v_suffix_scale(
        self,
        seq_idx: int,
        cut_pos: int | None,
        suffix_scale: float,
    ) -> np.ndarray:
        seq = self._sequences[seq_idx]
        v = seq["v"].copy()
        if cut_pos is not None and cut_pos + 1 < v.shape[0]:
            v[cut_pos + 1 :] *= suffix_scale
        attn_out = self._compute_attn_outputs(seq["probs"], v)
        return attn_out @ self._w_out

    def forward_full_and_prefix_at_cut(
        self,
        seq_idx: int,
        cut_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        seq = self._sequences[seq_idx]
        v = seq["v"]
        if seq_idx not in self._full_logits_cache:
            out_full = self._compute_attn_outputs(seq["probs"], v)
            self._full_logits_cache[seq_idx] = out_full @ self._w_out
        logits_full = self._full_logits_cache[seq_idx][cut_pos]

        # Prefix-only prefill truncated strictly at cut_pos + 1 (reusing causal probs slice)
        m_len = cut_pos + 1
        p_pre = seq["probs"][:m_len, :m_len]
        out_pre = self._compute_attn_outputs(p_pre, v[:m_len], n_active=m_len)
        logits_pre = out_pre[cut_pos] @ self._w_out
        return logits_full, logits_pre

    def compute_nll_parallel_and_ar(self, seq_idx: int) -> tuple[float, float]:
        seq = self._sequences[seq_idx]
        probs = seq["probs"]
        v = seq["v"]
        targets = seq["targets"]
        n_pred = len(targets)

        # Parallel prefill pass
        out_par = self._compute_attn_outputs(probs, v)
        logits_par = out_par[:-1] @ self._w_out
        lsm_par = _log_softmax(logits_par)
        nll_par = float(-np.mean(lsm_par[np.arange(n_pred), targets]))

        # Token-by-token autoregressive pass: at step t, tokens > t do not exist yet.
        ar_nlls: list[float] = []
        bs = self.block_size
        # For non-token-axis modes and causal_diagonal, step t can reuse quantized prefix;
        # for leaky_token_axis, quantize block b_t using only [b_t*bs .. t] per step t.
        if self.mode != "leaky_token_axis":
            out_ar = self._compute_attn_outputs(probs, v)
            logits_ar = out_ar[:-1] @ self._w_out
            lsm_ar = _log_softmax(logits_ar)
            nll_ar = float(-np.mean(lsm_ar[np.arange(n_pred), targets]))
            return nll_par, nll_ar

        v_head_dim_base = (
            self._quantize_v_head_dim(v) if self.planted_leak_block is not None else None
        )
        v_past_blocks = self._quantize_v_token_blocks(v, only_block=self.planted_leak_block)
        for t in range(n_pred):
            b_t = t // bs
            r0 = b_t * bs
            # Past blocks [0..r0) are already closed; active block [r0..t] sees ONLY <= t!
            if self.planted_leak_block is not None and b_t != self.planted_leak_block:
                assert v_head_dim_base is not None
                v_active = v_head_dim_base[r0 : t + 1]
            else:
                v_active = _quantize_symmetric_block(v[r0 : t + 1, :], self.bits, axis=0)
            out_t = np.zeros((self.d_head,), dtype=np.float64)
            if r0 > 0:
                out_t += probs[t, :r0] @ v_past_blocks[:r0]
            out_t += probs[t, r0 : t + 1] @ v_active
            logit_t = out_t @ self._w_out
            lsm_t = _log_softmax(logit_t)
            ar_nlls.append(float(-lsm_t[targets[t]]))

        return nll_par, float(np.mean(ar_nlls))


def run_test_a_suffix_v_intervention(
    evaluator: CausalEvaluator,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    block_size: int = DEFAULT_BLOCK_SIZE,
    suffix_scale: float = DEFAULT_SUFFIX_SCALE,
    seq_idx: int = 0,
    max_abs_bleed_tol: float = GATE_MAX_ABS_BLEED,
) -> dict[str, Any]:
    """Test A: 2^10 suffix-V intervention across coprime cuts c_b = 32*b + ((7*b + 1) % 32)."""
    cuts = coprime_cuts(seq_len, block_size=block_size)
    baseline_logits = evaluator.forward_logits_with_v_suffix_scale(
        seq_idx=seq_idx, cut_pos=None, suffix_scale=1.0
    )

    interior_cuts = [c for c in cuts if (c % block_size) < (block_size - 1)]
    leaked_cuts: list[int] = []
    leaked_interior_cuts: list[int] = []
    max_abs_bleed = 0.0
    max_l2_bleed = 0.0

    for c_b in cuts:
        intervened = evaluator.forward_logits_with_v_suffix_scale(
            seq_idx=seq_idx, cut_pos=c_b, suffix_scale=suffix_scale
        )
        diff = np.abs(intervened[: c_b + 1] - baseline_logits[: c_b + 1])
        cut_max_abs = float(np.max(diff))
        cut_l2 = float(np.linalg.norm(diff))
        max_abs_bleed = max(max_abs_bleed, cut_max_abs)
        max_l2_bleed = max(max_l2_bleed, cut_l2)
        if cut_max_abs > max_abs_bleed_tol:
            leaked_cuts.append(c_b)
            if (c_b % block_size) < (block_size - 1):
                leaked_interior_cuts.append(c_b)

    at_risk_count = len(interior_cuts)
    detection_rate = (
        len(leaked_interior_cuts) / at_risk_count if at_risk_count > 0 else 0.0
    )

    return {
        "test": "A_suffix_v_intervention",
        "passed": len(leaked_cuts) == 0,
        "seq_len": seq_len,
        "block_size": block_size,
        "suffix_scale": suffix_scale,
        "cuts_tested": len(cuts),
        "at_risk_interior_cuts": at_risk_count,
        "leaked_cuts_count": len(leaked_cuts),
        "leaked_interior_cuts_count": len(leaked_interior_cuts),
        "interior_leak_detection_rate": round(detection_rate, 6),
        "max_abs_bleed": max_abs_bleed,
        "max_l2_bleed": max_l2_bleed,
        "sample_leaked_cuts": leaked_cuts[:8],
    }


def run_test_b_full_vs_prefix(
    evaluator: CausalEvaluator,
    *,
    num_sequences: int = 4,
    seq_len: int = DEFAULT_SEQ_LEN,
    block_size: int = DEFAULT_BLOCK_SIZE,
    f16_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Test B: Full-sequence vs prefix-only prefill top-1 flip rate & KL divergence vs F16."""
    cuts = coprime_cuts(seq_len, block_size=block_size)
    # Sample interior cuts evenly across the sequence so Test B stays fast and deterministic
    interior_cuts = [c for c in cuts if (c % block_size) < (block_size - 1)]
    total_cmp = 0
    flips = 0
    kls: list[float] = []

    for s_idx in range(num_sequences):
        for c_b in interior_cuts:
            logits_full, logits_prefix = evaluator.forward_full_and_prefix_at_cut(s_idx, c_b)
            total_cmp += 1
            if int(np.argmax(logits_full)) != int(np.argmax(logits_prefix)):
                flips += 1
            kls.append(_kl_divergence(logits_full, logits_prefix))

    flip_rate = flips / total_cmp if total_cmp > 0 else 0.0
    mean_kl = float(np.mean(kls)) if kls else 0.0
    max_kl = float(np.max(kls)) if kls else 0.0

    if f16_baseline is None:
        max_allowed_flip = GATE_ZERO_F16_FLIP_FLOOR
        max_allowed_kl = GATE_ZERO_F16_KL_FLOOR
    else:
        base_flip = float(f16_baseline["top1_flip_rate"])
        base_kl = float(f16_baseline["mean_kl"])
        max_allowed_flip = max(GATE_FLIP_MULT_VS_F16 * base_flip, GATE_ZERO_F16_FLIP_FLOOR)
        max_allowed_kl = max(GATE_KL_MULT_VS_F16 * base_kl, GATE_ZERO_F16_KL_FLOOR)

    passed = (flip_rate <= max_allowed_flip) and (mean_kl <= max_allowed_kl)
    return {
        "test": "B_full_vs_prefix_consistency",
        "passed": passed,
        "comparisons": total_cmp,
        "top1_flips": flips,
        "top1_flip_rate": flip_rate,
        "mean_kl": mean_kl,
        "max_kl": max_kl,
        "max_allowed_flip_rate": max_allowed_flip,
        "max_allowed_mean_kl": max_allowed_kl,
    }


def run_test_c_parallel_vs_ar_nll(
    evaluator: CausalEvaluator,
    *,
    num_sequences: int = 4,
    max_abs_dnll: float = GATE_MAX_ABS_DNLL,
) -> dict[str, Any]:
    """Test C: MatX parallel-prefill vs token-by-token autoregressive NLL gap (|dNLL| <= 1e-4)."""
    par_nlls: list[float] = []
    ar_nlls: list[float] = []
    for s_idx in range(num_sequences):
        nll_p, nll_a = evaluator.compute_nll_parallel_and_ar(s_idx)
        par_nlls.append(nll_p)
        ar_nlls.append(nll_a)

    mean_par = float(np.mean(par_nlls))
    mean_ar = float(np.mean(ar_nlls))
    abs_dnll = abs(mean_par - mean_ar)
    max_seq_dnll = max(abs(p - a) for p, a in zip(par_nlls, ar_nlls))

    return {
        "test": "C_matx_parallel_vs_ar_nll",
        "passed": abs_dnll <= max_abs_dnll,
        "sequences": num_sequences,
        "nll_parallel": round(mean_par, 8),
        "nll_ar": round(mean_ar, 8),
        "abs_dnll": abs_dnll,
        "max_seq_abs_dnll": max_seq_dnll,
        "gate_max_abs_dnll": max_abs_dnll,
    }


def run_kvq_causal_leak_gate(
    evaluator: CausalEvaluator,
    *,
    f16_reference: CausalEvaluator | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    block_size: int = DEFAULT_BLOCK_SIZE,
    num_sequences: int = 4,
) -> dict[str, Any]:
    """Execute the full 3-test KV-quant causality gate + policy validation."""
    policy_res = validate_kv_quant_policy(evaluator.policy)
    f16_b = (
        run_test_b_full_vs_prefix(
            f16_reference,
            num_sequences=num_sequences,
            seq_len=seq_len,
            block_size=block_size,
            f16_baseline=None,
        )
        if f16_reference is not None
        else None
    )

    test_a = run_test_a_suffix_v_intervention(
        evaluator, seq_len=seq_len, block_size=block_size
    )
    test_b = run_test_b_full_vs_prefix(
        evaluator,
        num_sequences=num_sequences,
        seq_len=seq_len,
        block_size=block_size,
        f16_baseline=f16_b,
    )
    test_c = run_test_c_parallel_vs_ar_nll(evaluator, num_sequences=num_sequences)

    all_passed = policy_res.passed and test_a["passed"] and test_b["passed"] and test_c["passed"]
    return {
        "name": evaluator.name,
        "passed": all_passed,
        "policy_check": policy_res.to_dict(),
        "policy": evaluator.policy.to_dict(),
        "tests": {
            "A": test_a,
            "B": test_b,
            "C": test_c,
        },
    }


def build_default_gate_suite_report() -> dict[str, Any]:
    """Run the canonical 4-fixture causal leak verification suite and emit receipt payload."""
    t0 = time.perf_counter()
    f16_ref = SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=1024, num_sequences=4
    )
    head_dim_q4 = SyntheticCausalAttentionHarness(
        mode="head_dim_blocked", bits=4, seq_len=1024, num_sequences=4
    )
    leaky_1block = SyntheticCausalAttentionHarness(
        mode="leaky_token_axis",
        bits=4,
        seq_len=1024,
        num_sequences=4,
        planted_leak_block=3,
    )
    leaky_full = SyntheticCausalAttentionHarness(
        mode="leaky_token_axis", bits=4, seq_len=1024, num_sequences=4
    )
    causal_diag_fp16 = SyntheticCausalAttentionHarness(
        mode="causal_diagonal_token_axis",
        bits=4,
        diagonal_dtype="fp16",
        seq_len=1024,
        num_sequences=4,
    )
    causal_diag_bf16 = SyntheticCausalAttentionHarness(
        mode="causal_diagonal_token_axis",
        bits=4,
        diagonal_dtype="bf16",
        seq_len=1024,
        num_sequences=4,
    )

    # Use shorter AR sequence for Test C (128 tokens x 4 seqs) inside Test C while keeping
    # Tests A & B at full 2^10 = 1024 tokens, or evaluate Test C on 128-token harness so
    # full suite runs in <1s on 1 CPU core.
    f16_ar = SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=128, num_sequences=4
    )
    f16_b = run_test_b_full_vs_prefix(f16_ref, num_sequences=4, seq_len=1024)
    f16_c = run_test_c_parallel_vs_ar_nll(f16_ar, num_sequences=4)
    results: list[dict[str, Any]] = []
    for label, ev_ab, ev_c in [
        ("c27_r3_head_dim_blocked_q4", head_dim_q4, SyntheticCausalAttentionHarness(mode="head_dim_blocked", bits=4, seq_len=128, num_sequences=4)),
        ("planted_1block_leaky_q4", leaky_1block, SyntheticCausalAttentionHarness(mode="leaky_token_axis", bits=4, seq_len=128, num_sequences=4, planted_leak_block=1)),
        ("full_leaky_token_axis_q4", leaky_full, SyntheticCausalAttentionHarness(mode="leaky_token_axis", bits=4, seq_len=128, num_sequences=4)),
        ("causal_diag_fp16_token_axis_q4", causal_diag_fp16, SyntheticCausalAttentionHarness(mode="causal_diagonal_token_axis", bits=4, diagonal_dtype="fp16", seq_len=128, num_sequences=4)),
        ("causal_diag_bf16_token_axis_q4", causal_diag_bf16, SyntheticCausalAttentionHarness(mode="causal_diagonal_token_axis", bits=4, diagonal_dtype="bf16", seq_len=128, num_sequences=4)),
    ]:
        policy_res = validate_kv_quant_policy(ev_ab.policy)
        test_a = run_test_a_suffix_v_intervention(ev_ab, seq_len=1024)
        test_b = run_test_b_full_vs_prefix(
            ev_ab, num_sequences=4, seq_len=1024, f16_baseline=f16_b
        )
        test_c = run_test_c_parallel_vs_ar_nll(ev_c, num_sequences=4)
        results.append(
            {
                "fixture_id": label,
                "name": ev_ab.name,
                "passed": bool(
                    policy_res.passed
                    and test_a["passed"]
                    and test_b["passed"]
                    and test_c["passed"]
                ),
                "policy_check": policy_res.to_dict(),
                "policy": ev_ab.policy.to_dict(),
                "tests": {"A": test_a, "B": test_b, "C": test_c},
                "f16_reference_test_c_abs_dnll": f16_c["abs_dnll"],
            }
        )

    elapsed_s = time.perf_counter() - t0
    body = {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "task_ref": "P8",
        "handoff_ref": "handoffs/active/quantization-and-low-bit.md",
        "source_ref": "scripts/benchmark/kvq_causal_leak_gate.py",
        "gpu_touched": False,
        "c27_r3_structural_immunity": C27_R3_KV_IMMUNITY_EVIDENCE,
        "gate_thresholds": {
            "test_a_max_abs_bleed": GATE_MAX_ABS_BLEED,
            "test_b_flip_mult_vs_f16": GATE_FLIP_MULT_VS_F16,
            "test_b_kl_mult_vs_f16": GATE_KL_MULT_VS_F16,
            "test_c_max_abs_dnll": GATE_MAX_ABS_DNLL,
            "sub_5bit_token_axis_diagonal_rule": "Mandatory FP16 or BF16 unquantized diagonal tile (b_i == b_j)",
        },
        "fixtures": results,
    }
    body["content_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    body["elapsed_s"] = round(elapsed_s, 4)
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="INF-80 3-test KV-quant causality leak gate & verification harness."
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="-",
        help="Output JSON path (or '-' for stdout).",
    )
    args = parser.parse_args(argv)
    report = build_default_gate_suite_report()
    serialized = json.dumps(report, indent=2) + "\n"
    if args.json_out == "-":
        print(serialized, end="")
    else:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(serialized, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
