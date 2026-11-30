#!/usr/bin/env python3
"""Unit tests for `scripts/models/siliqwen_gauge.py` (`QUANT-SILIQWEN-GAUGE-SMOKE`).

Strictly CPU-only (zero GPU usage). Verifies:
  1. Exact FP32 & BF16 functional equivalence (`max_abs_err < 1e-5`) across synthetic Qwen3.8
     Gated-Attention (WITH `cur * sigmoid(gate)` + GQA), GatedDeltaNet, SwiGLU MLP, and
     Q38FN 4-stream Hyper-Connections for EVERY safe gauge (`G1`, `G2`, `G2b`, `FA_Dv`, `GDN_G1_out`),
     including HF zero-centered `(1+w)` RMSNorm handling and `power2` pure-BF16 weight parity.
  2. Negative proofs confirming why `G4` Walsh-Hadamard breaks Gated Attention, why `G2b` must
     not touch `gate_proj`, and why non-stream-tied `G1` breaks Q38FN HC.
  3. Explicit fail-closed rejection (`ForbiddenGaugeError`) for `G3`, `G4` Hadamard, and online
     Kronecker FlatQuant flags (`104.1 KiB > 64 KiB` MI210 LDS).
  4. Strict monotone quantization-MSE safeguard (`Q4_K`, `IQ4_XS`, `Q8_0`) + FlatQuant LCT
     + imatrix loaders (GGUF, legacy `.dat`, `.json`).
  5. LoRA adapter conjugation (`Looped-Qwen3.8-27B` compatibility) across all 5 gauges.
  6. End-to-end streaming GGUF `Q8_0` round-trip & HF BF16 safetensors round-trip.
  7. Header inspection against real `/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf` (`866` tensors)
     confirming all 256 trunk gauge pairs are cleanly discovered with zero missing tensors.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_SCRIPTS_MODELS_DIR = _TESTS_DIR.parent / "scripts" / "models"
if str(_SCRIPTS_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_MODELS_DIR))

import siliqwen_gauge as sg  # noqa: E402
import unified_qwen_tune as uqt  # noqa: E402

REAL_QWEN38_GGUF = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")


# ---------------------------------------------------------------------------
# Helpers: Synthetic Qwen3.8 Mini-Checkpoints (GGUF Q8_0 & HF BF16 Safetensors)
# ---------------------------------------------------------------------------


def _inject_column_outliers(arr: np.ndarray, *, factor: float = 14.0, stride: int = 32) -> np.ndarray:
    """Inject realistic per-32-block channel outliers so offline gauge equilibration has clear signal."""
    out = arr.astype(np.float32).copy()
    out[..., ::stride] *= np.float32(factor)
    return out


def _build_synthetic_qwen38_gguf(
    out_path: Path,
    *,
    seed: int = 42,
    d_model: int = 64,
    n_ff: int = 128,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int = 32,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_v_dim: int = 32,
    vocab: int = 64,
    include_mtp_block: bool = True,
) -> tuple[Path, dict[str, np.ndarray]]:
    """Create a valid GGUF v3 `Q8_0` mini-Qwen3.8 checkpoint (Layer 0 GDN, Layer 1 FA, optional Layer 2 MTP)."""
    rng = np.random.default_rng(seed)
    conv_dim = 2 * num_k_heads * head_v_dim + num_v_heads * head_v_dim
    val_dim = num_v_heads * head_v_dim

    tensors: dict[str, tuple[np.ndarray, str]] = {
        "token_embd.weight": (rng.standard_normal((vocab, d_model), dtype=np.float32) * 0.02, "Q8_0"),
        "output_norm.weight": ((1.0 + rng.standard_normal(d_model, dtype=np.float32) * 0.05).astype(np.float32), "F32"),
        "output.weight": (rng.standard_normal((vocab, d_model), dtype=np.float32) * 0.02, "Q8_0"),
        # Layer 0: GatedDeltaNet (GDN)
        "blk.0.attn_norm.weight": ((1.0 + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32), "F32"),
        "blk.0.attn_qkv.weight": (_inject_column_outliers(rng.standard_normal((conv_dim, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.attn_gate.weight": (_inject_column_outliers(rng.standard_normal((val_dim, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.ssm_alpha.weight": (_inject_column_outliers(rng.standard_normal((num_v_heads, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.ssm_beta.weight": (_inject_column_outliers(rng.standard_normal((num_v_heads, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.ssm_conv1d.weight": (rng.standard_normal((conv_dim, 4), dtype=np.float32) * 0.1, "F32"),
        "blk.0.ssm_dt.bias": (rng.standard_normal(num_v_heads, dtype=np.float32) * 0.1, "F32"),
        "blk.0.ssm_a": ((-np.abs(rng.standard_normal(num_v_heads, dtype=np.float32)) - 0.1).astype(np.float32), "F32"),
        "blk.0.ssm_norm.weight": ((0.9 + rng.standard_normal(head_v_dim, dtype=np.float32) * 0.05).astype(np.float32), "F32"),
        "blk.0.ssm_out.weight": (_inject_column_outliers(rng.standard_normal((d_model, val_dim), dtype=np.float32) * 0.02, stride=32), "Q8_0"),
        "blk.0.post_attention_norm.weight": ((1.0 + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32), "F32"),
        "blk.0.ffn_gate.weight": (_inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.ffn_up.weight": (_inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.0.ffn_down.weight": (_inject_column_outliers(rng.standard_normal((d_model, n_ff), dtype=np.float32) * 0.02), "Q8_0"),
        # Layer 1: Gated Full-Attention (FA) with GQA
        "blk.1.attn_norm.weight": ((1.0 + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32), "F32"),
        "blk.1.attn_q.weight": (_inject_column_outliers(rng.standard_normal((n_head * 2 * head_dim, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.1.attn_k.weight": (_inject_column_outliers(rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.1.attn_v.weight": (_inject_column_outliers(rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.1.attn_q_norm.weight": ((1.0 + rng.standard_normal(head_dim, dtype=np.float32) * 0.05).astype(np.float32), "F32"),
        "blk.1.attn_k_norm.weight": ((1.0 + rng.standard_normal(head_dim, dtype=np.float32) * 0.05).astype(np.float32), "F32"),
        "blk.1.attn_output.weight": (_inject_column_outliers(rng.standard_normal((d_model, n_head * head_dim), dtype=np.float32) * 0.02, stride=32), "Q8_0"),
        "blk.1.post_attention_norm.weight": ((1.0 + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32), "F32"),
        "blk.1.ffn_gate.weight": (_inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.1.ffn_up.weight": (_inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02), "Q8_0"),
        "blk.1.ffn_down.weight": (_inject_column_outliers(rng.standard_normal((d_model, n_ff), dtype=np.float32) * 0.02), "Q8_0"),
    }

    if include_mtp_block:
        tensors.update(
            {
                "blk.2.attn_norm.weight": (np.ones(d_model, dtype=np.float32), "F32"),
                "blk.2.attn_q.weight": (rng.standard_normal((n_head * 2 * head_dim, d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.attn_k.weight": (rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.attn_v.weight": (rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.attn_q_norm.weight": (np.ones(head_dim, dtype=np.float32), "F32"),
                "blk.2.attn_k_norm.weight": (np.ones(head_dim, dtype=np.float32), "F32"),
                "blk.2.attn_output.weight": (rng.standard_normal((d_model, n_head * head_dim), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.post_attention_norm.weight": (np.ones(d_model, dtype=np.float32), "F32"),
                "blk.2.ffn_gate.weight": (rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.ffn_up.weight": (rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.ffn_down.weight": (rng.standard_normal((d_model, n_ff), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.nextn.eh_proj.weight": (rng.standard_normal((d_model, 2 * d_model), dtype=np.float32) * 0.02, "Q8_0"),
                "blk.2.nextn.enorm.weight": (np.ones(d_model, dtype=np.float32), "F32"),
                "blk.2.nextn.hnorm.weight": (np.ones(d_model, dtype=np.float32), "F32"),
                "blk.2.nextn.shared_head_norm.weight": (np.ones(d_model, dtype=np.float32), "F32"),
            }
        )

    kv_meta = {
        "general.architecture": "qwen35",
        "general.name": "synthetic-qwen38-mini",
        "qwen35.block_count": 3 if include_mtp_block else 2,
        "qwen35.nextn_predict_layers": 1 if include_mtp_block else 0,
        "qwen35.embedding_length": d_model,
        "qwen35.feed_forward_length": n_ff,
        "qwen35.attention.head_count": n_head,
        "qwen35.attention.head_count_kv": n_head_kv,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.ssm.group_count": num_k_heads,
        "qwen35.ssm.time_step_rank": num_v_heads,
        "qwen35.ssm.state_size": head_v_dim,
        "qwen35.ssm.inner_size": val_dim,
        "qwen35.ssm.conv_kernel": 4,
    }
    specs = [(name, arr.shape, dt) for name, (arr, dt) in tensors.items()]
    writer = uqt.GGUFWriter(out_path, tensor_specs=specs, kv_metadata=kv_meta)
    for name, (arr, dt) in tensors.items():
        writer.write_tensor_f32(name, arr, dtype=dt)
    writer.finalize()
    return out_path, {k: v[0] for k, v in tensors.items()}


def _build_synthetic_qwen38_safetensors(
    out_dir: Path,
    *,
    seed: int = 77,
    d_model: int = 64,
    n_ff: int = 128,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int = 32,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_v_dim: int = 32,
    zero_centered_norms: bool = True,
) -> Path:
    """Create a valid HF BF16 safetensors mini-Qwen3.8 checkpoint (with zero-centered `(1+w)` norms)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_dim = 2 * num_k_heads * head_v_dim + num_v_heads * head_v_dim
    val_dim = num_v_heads * head_v_dim
    base_norm = 0.0 if zero_centered_norms else 1.0

    cfg = {
        "model_type": "qwen3_5" if zero_centered_norms else "qwen2",
        "architectures": ["Qwen3_5ForCausalLM" if zero_centered_norms else "Qwen2ForCausalLM"],
        "hidden_size": d_model,
        "intermediate_size": n_ff,
        "num_hidden_layers": 2,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_head_kv,
        "head_dim": head_dim,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    writer = uqt.ShardedSafetensorsWriter(out_dir)
    tensors = {
        # Layer 0: GDN
        "model.layers.0.input_layernorm.weight": (base_norm + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32),
        "model.layers.0.linear_attn.in_proj_qkv.weight": _inject_column_outliers(rng.standard_normal((conv_dim, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.linear_attn.in_proj_z.weight": _inject_column_outliers(rng.standard_normal((val_dim, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.linear_attn.in_proj_a.weight": _inject_column_outliers(rng.standard_normal((num_v_heads, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.linear_attn.in_proj_b.weight": _inject_column_outliers(rng.standard_normal((num_v_heads, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.linear_attn.conv1d.weight": rng.standard_normal((conv_dim, 1, 4), dtype=np.float32) * 0.1,
        "model.layers.0.linear_attn.dt_bias": rng.standard_normal(num_v_heads, dtype=np.float32) * 0.1,
        "model.layers.0.linear_attn.A_log": rng.standard_normal(num_v_heads, dtype=np.float32) * 0.1,
        # CRITICAL: `linear_attn.norm.weight` is ALWAYS non-zero-centered (~1.0) in HF!
        "model.layers.0.linear_attn.norm.weight": (0.9 + rng.standard_normal(head_v_dim, dtype=np.float32) * 0.05).astype(np.float32),
        "model.layers.0.linear_attn.out_proj.weight": _inject_column_outliers(rng.standard_normal((d_model, val_dim), dtype=np.float32) * 0.02),
        "model.layers.0.post_attention_layernorm.weight": (base_norm + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": _inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.mlp.up_proj.weight": _inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02),
        "model.layers.0.mlp.down_proj.weight": _inject_column_outliers(rng.standard_normal((d_model, n_ff), dtype=np.float32) * 0.02),
        # Layer 1: Gated FA
        "model.layers.1.input_layernorm.weight": (base_norm + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32),
        "model.layers.1.self_attn.q_proj.weight": _inject_column_outliers(rng.standard_normal((n_head * 2 * head_dim, d_model), dtype=np.float32) * 0.02),
        "model.layers.1.self_attn.k_proj.weight": _inject_column_outliers(rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02),
        "model.layers.1.self_attn.v_proj.weight": _inject_column_outliers(rng.standard_normal((n_head_kv * head_dim, d_model), dtype=np.float32) * 0.02),
        "model.layers.1.self_attn.q_norm.weight": (base_norm + rng.standard_normal(head_dim, dtype=np.float32) * 0.05).astype(np.float32),
        "model.layers.1.self_attn.k_norm.weight": (base_norm + rng.standard_normal(head_dim, dtype=np.float32) * 0.05).astype(np.float32),
        "model.layers.1.self_attn.o_proj.weight": _inject_column_outliers(rng.standard_normal((d_model, n_head * head_dim), dtype=np.float32) * 0.02),
        "model.layers.1.post_attention_layernorm.weight": (base_norm + rng.standard_normal(d_model, dtype=np.float32) * 0.08).astype(np.float32),
        "model.layers.1.mlp.gate_proj.weight": _inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02),
        "model.layers.1.mlp.up_proj.weight": _inject_column_outliers(rng.standard_normal((n_ff, d_model), dtype=np.float32) * 0.02),
        "model.layers.1.mlp.down_proj.weight": _inject_column_outliers(rng.standard_normal((d_model, n_ff), dtype=np.float32) * 0.02),
    }
    for name, arr in tensors.items():
        writer.add_f32(name, arr, dtype="BF16")
    writer.finalize()
    return out_dir


# ---------------------------------------------------------------------------
# 1. Exact FP32 & BF16 Functional Equivalence Proofs (`max_abs_err < 1e-5`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_offset,norm_dtype", [(0.0, "F32"), (0.0, "BF16"), (1.0, "BF16")])
def test_exact_equivalence_gated_fa_g1_and_dv(norm_offset: float, norm_dtype: str) -> None:
    """Prove G1, FA_Dv, and composed G1+FA_Dv are exact (< 1e-5) on Qwen3.8 Gated Attention with GQA."""
    rng = np.random.default_rng(101)
    t_len, d, nh, nh_kv, hd = 6, 64, 6, 2, 32
    n_rep = nh // nh_kv
    x_f32 = rng.standard_normal((t_len, d), dtype=np.float32) * 0.5
    x_bf16 = uqt.bf16_to_f32(uqt.f32_to_bf16(x_f32))

    attn_norm = sg.round_to_storage_dtype(
        ((0.0 if norm_offset == 1.0 else 1.0) + rng.standard_normal(d, dtype=np.float32) * 0.15).astype(np.float32),
        norm_dtype,
    )
    wq = rng.standard_normal((nh * 2 * hd, d), dtype=np.float32) * 0.05
    wk = rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.05
    wv = rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.05
    wo = rng.standard_normal((d, nh * hd), dtype=np.float32) * 0.05
    q_norm = ((0.0 if norm_offset == 1.0 else 1.0) + rng.standard_normal(hd, dtype=np.float32) * 0.1).astype(np.float32)
    k_norm = ((0.0 if norm_offset == 1.0 else 1.0) + rng.standard_normal(hd, dtype=np.float32) * 0.1).astype(np.float32)

    # Test G1 alone
    s_g1 = rng.uniform(0.3, 3.0, size=d).astype(np.float32)
    norm_g1, s_g1_ex = sg.compute_round_compensated_norm_scale(
        attn_norm, s_g1, norm_dtype=norm_dtype, norm_offset=norm_offset
    )
    # Test FA_Dv alone (diagonal scaling commutes elementwise with `cur * sigmoid(gate)`!)
    s_dv = rng.uniform(0.3, 3.0, size=(nh_kv, hd)).astype(np.float32)
    s_dv_flat = s_dv.reshape(-1)
    s_o = np.repeat(s_dv, n_rep, axis=0).reshape(-1)

    for x_in in (x_f32, x_bf16):
        y_ref = sg.forward_qwen38_gated_fa_block(
            x_in, attn_norm=attn_norm, wq=wq, wk=wk, wv=wv, wo=wo,
            q_norm=q_norm, k_norm=k_norm, n_head=nh, n_head_kv=nh_kv, head_dim=hd,
            norm_offset=norm_offset,
        )
        y_g1 = sg.forward_qwen38_gated_fa_block(
            x_in, attn_norm=norm_g1, wq=wq * s_g1_ex[None, :], wk=wk * s_g1_ex[None, :],
            wv=wv * s_g1_ex[None, :], wo=wo, q_norm=q_norm, k_norm=k_norm,
            n_head=nh, n_head_kv=nh_kv, head_dim=hd, norm_offset=norm_offset,
        )
        y_dv = sg.forward_qwen38_gated_fa_block(
            x_in, attn_norm=attn_norm, wq=wq, wk=wk, wv=wv / s_dv_flat[:, None],
            wo=wo * s_o[None, :], q_norm=q_norm, k_norm=k_norm,
            n_head=nh, n_head_kv=nh_kv, head_dim=hd, norm_offset=norm_offset,
        )
        y_both = sg.forward_qwen38_gated_fa_block(
            x_in, attn_norm=norm_g1, wq=wq * s_g1_ex[None, :], wk=wk * s_g1_ex[None, :],
            wv=(wv * s_g1_ex[None, :]) / s_dv_flat[:, None], wo=wo * s_o[None, :],
            q_norm=q_norm, k_norm=k_norm, n_head=nh, n_head_kv=nh_kv, head_dim=hd,
            norm_offset=norm_offset,
        )
        assert float(np.max(np.abs(y_ref - y_g1))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_dv))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_both))) < 1e-5


def test_negative_proof_g4_hadamard_breaks_gated_attention() -> None:
    """Mathematically verify WHY G4 Walsh-Hadamard is forbidden on Qwen3.8 Gated Attention."""
    rng = np.random.default_rng(102)
    t_len, d, nh, nh_kv, hd = 5, 64, 4, 2, 16
    x = rng.standard_normal((t_len, d), dtype=np.float32) * 0.8
    attn_norm = np.ones(d, dtype=np.float32)
    wq = rng.standard_normal((nh * 2 * hd, d), dtype=np.float32) * 0.2
    wk = rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.2
    wv = rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.2
    wo = rng.standard_normal((d, nh * hd), dtype=np.float32) * 0.2
    q_norm = np.ones(hd, dtype=np.float32)
    k_norm = np.ones(hd, dtype=np.float32)

    # Construct normalized Sylvester Walsh-Hadamard matrix H_{hd}
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < hd:
        h = np.block([[h, h], [h, -h]])
    h = (h / np.sqrt(float(hd))).astype(np.float32)

    y_ref = sg.forward_qwen38_gated_fa_block(
        x, attn_norm=attn_norm, wq=wq, wk=wk, wv=wv, wo=wo,
        q_norm=q_norm, k_norm=k_norm, n_head=nh, n_head_kv=nh_kv, head_dim=hd,
    )
    # Apply G4 Walsh-Hadamard H_hd to v_proj and o_proj:
    wv_h = np.einsum("ab,gbc->gac", h.T, wv.reshape(nh_kv, hd, d)).reshape(nh_kv * hd, d)
    wo_h = np.einsum("mhc,cd->mhd", wo.reshape(d, nh, hd), h).reshape(d, nh * hd)
    y_had = sg.forward_qwen38_gated_fa_block(
        x, attn_norm=attn_norm, wq=wq, wk=wk, wv=wv_h, wo=wo_h,
        q_norm=q_norm, k_norm=k_norm, n_head=nh, n_head_kv=nh_kv, head_dim=hd,
    )
    # Non-commutation with `cur * sigmoid(gate)` produces huge functional drift!
    assert float(np.max(np.abs(y_ref - y_had))) > 1e-2


@pytest.mark.parametrize("norm_offset,norm_dtype", [(0.0, "F32"), (0.0, "BF16"), (1.0, "BF16")])
def test_exact_equivalence_gdn_g1_and_g1_out(norm_offset: float, norm_dtype: str) -> None:
    """Prove G1 (all 4 input projs) and GDN_G1_out (`ssm_norm <-> ssm_out`) are exact (< 1e-5)."""
    rng = np.random.default_rng(103)
    t_len, d, n_kh, n_vh, hk, hv = 6, 64, 2, 4, 32, 32
    conv_dim = 2 * n_kh * hk + n_vh * hv
    x_f32 = rng.standard_normal((t_len, d), dtype=np.float32) * 0.5
    x_bf16 = uqt.bf16_to_f32(uqt.f32_to_bf16(x_f32))

    attn_norm = sg.round_to_storage_dtype(
        ((0.0 if norm_offset == 1.0 else 1.0) + rng.standard_normal(d, dtype=np.float32) * 0.12).astype(np.float32),
        norm_dtype,
    )
    w_qkv = rng.standard_normal((conv_dim, d), dtype=np.float32) * 0.04
    w_z = rng.standard_normal((n_vh * hv, d), dtype=np.float32) * 0.04
    w_a = rng.standard_normal((n_vh, d), dtype=np.float32) * 0.04
    w_b = rng.standard_normal((n_vh, d), dtype=np.float32) * 0.04
    conv1d_w = rng.standard_normal((conv_dim, 4), dtype=np.float32) * 0.1
    dt_bias = rng.standard_normal(n_vh, dtype=np.float32) * 0.1
    ssm_a = (-np.abs(rng.standard_normal(n_vh, dtype=np.float32)) - 0.1).astype(np.float32)
    # `ssm_norm` is ALWAYS standard multiplicative (offset=0.0) in both GGUF and HF!
    ssm_norm = sg.round_to_storage_dtype(
        (0.9 + rng.standard_normal(hv, dtype=np.float32) * 0.1).astype(np.float32), norm_dtype
    )
    ssm_out = rng.standard_normal((d, n_vh * hv), dtype=np.float32) * 0.04

    s_g1 = rng.uniform(0.3, 3.0, size=d).astype(np.float32)
    norm_g1, s_g1_ex = sg.compute_round_compensated_norm_scale(
        attn_norm, s_g1, norm_dtype=norm_dtype, norm_offset=norm_offset
    )
    s_g1out = rng.uniform(0.3, 3.0, size=hv).astype(np.float32)
    ssm_norm_new, s_g1out_ex = sg.compute_round_compensated_norm_scale(
        ssm_norm, s_g1out, norm_dtype=norm_dtype, norm_offset=0.0
    )
    s_tiled = np.tile(s_g1out_ex, n_vh)

    for x_in in (x_f32, x_bf16):
        y_ref = sg.forward_qwen38_gdn_block(
            x_in, attn_norm=attn_norm, w_qkv=w_qkv, w_z=w_z, w_a=w_a, w_b=w_b,
            conv1d_w=conv1d_w, dt_bias=dt_bias, ssm_a=ssm_a, ssm_norm=ssm_norm,
            ssm_out=ssm_out, num_k_heads=n_kh, num_v_heads=n_vh, head_k_dim=hk, head_v_dim=hv,
            norm_offset=norm_offset,
        )
        y_g1 = sg.forward_qwen38_gdn_block(
            x_in, attn_norm=norm_g1, w_qkv=w_qkv * s_g1_ex[None, :], w_z=w_z * s_g1_ex[None, :],
            w_a=w_a * s_g1_ex[None, :], w_b=w_b * s_g1_ex[None, :],
            conv1d_w=conv1d_w, dt_bias=dt_bias, ssm_a=ssm_a, ssm_norm=ssm_norm,
            ssm_out=ssm_out, num_k_heads=n_kh, num_v_heads=n_vh, head_k_dim=hk, head_v_dim=hv,
            norm_offset=norm_offset,
        )
        y_g1out = sg.forward_qwen38_gdn_block(
            x_in, attn_norm=attn_norm, w_qkv=w_qkv, w_z=w_z, w_a=w_a, w_b=w_b,
            conv1d_w=conv1d_w, dt_bias=dt_bias, ssm_a=ssm_a, ssm_norm=ssm_norm_new,
            ssm_out=ssm_out * s_tiled[None, :], num_k_heads=n_kh, num_v_heads=n_vh,
            head_k_dim=hk, head_v_dim=hv, norm_offset=norm_offset,
        )
        y_both = sg.forward_qwen38_gdn_block(
            x_in, attn_norm=norm_g1, w_qkv=w_qkv * s_g1_ex[None, :], w_z=w_z * s_g1_ex[None, :],
            w_a=w_a * s_g1_ex[None, :], w_b=w_b * s_g1_ex[None, :],
            conv1d_w=conv1d_w, dt_bias=dt_bias, ssm_a=ssm_a, ssm_norm=ssm_norm_new,
            ssm_out=ssm_out * s_tiled[None, :], num_k_heads=n_kh, num_v_heads=n_vh,
            head_k_dim=hk, head_v_dim=hv, norm_offset=norm_offset,
        )
        assert float(np.max(np.abs(y_ref - y_g1))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_g1out))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_both))) < 1e-5


@pytest.mark.parametrize("norm_offset,norm_dtype", [(0.0, "F32"), (0.0, "BF16"), (1.0, "BF16")])
def test_exact_equivalence_swiglu_mlp_g2_and_g2b(norm_offset: float, norm_dtype: str) -> None:
    """Prove G2, G2b (ONLY up_proj<->down_proj, NOT gate_proj!), and G2+G2b are exact (< 1e-5)."""
    rng = np.random.default_rng(104)
    t_len, d, n_ff = 6, 64, 128
    x_f32 = rng.standard_normal((t_len, d), dtype=np.float32) * 0.5
    x_bf16 = uqt.bf16_to_f32(uqt.f32_to_bf16(x_f32))

    post_norm = sg.round_to_storage_dtype(
        ((0.0 if norm_offset == 1.0 else 1.0) + rng.standard_normal(d, dtype=np.float32) * 0.12).astype(np.float32),
        norm_dtype,
    )
    w_gate = rng.standard_normal((n_ff, d), dtype=np.float32) * 0.05
    w_up = rng.standard_normal((n_ff, d), dtype=np.float32) * 0.05
    w_down = rng.standard_normal((d, n_ff), dtype=np.float32) * 0.05

    s_g2 = rng.uniform(0.3, 3.0, size=d).astype(np.float32)
    norm_g2, s_g2_ex = sg.compute_round_compensated_norm_scale(
        post_norm, s_g2, norm_dtype=norm_dtype, norm_offset=norm_offset
    )
    s_g2b = rng.uniform(0.3, 3.0, size=n_ff).astype(np.float32)

    for x_in in (x_f32, x_bf16):
        y_ref = sg.forward_qwen38_swiglu_mlp(
            x_in, post_norm=post_norm, w_gate=w_gate, w_up=w_up, w_down=w_down, norm_offset=norm_offset
        )
        y_g2 = sg.forward_qwen38_swiglu_mlp(
            x_in, post_norm=norm_g2, w_gate=w_gate * s_g2_ex[None, :],
            w_up=w_up * s_g2_ex[None, :], w_down=w_down, norm_offset=norm_offset,
        )
        y_g2b = sg.forward_qwen38_swiglu_mlp(
            x_in, post_norm=post_norm, w_gate=w_gate, w_up=w_up * s_g2b[:, None],
            w_down=w_down / s_g2b[None, :], norm_offset=norm_offset,
        )
        y_both = sg.forward_qwen38_swiglu_mlp(
            x_in, post_norm=norm_g2, w_gate=w_gate * s_g2_ex[None, :],
            w_up=(w_up * s_g2_ex[None, :]) * s_g2b[:, None],
            w_down=w_down / s_g2b[None, :], norm_offset=norm_offset,
        )
        assert float(np.max(np.abs(y_ref - y_g2))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_g2b))) < 1e-5
        assert float(np.max(np.abs(y_ref - y_both))) < 1e-5

    # Negative proof: mistakenly scaling `w_gate` by `s_g2b` breaks SiLU nonlinearity!
    y_ref0 = sg.forward_qwen38_swiglu_mlp(
        x_f32, post_norm=post_norm, w_gate=w_gate, w_up=w_up, w_down=w_down, norm_offset=norm_offset
    )
    y_wrong_gate = sg.forward_qwen38_swiglu_mlp(
        x_f32, post_norm=post_norm, w_gate=w_gate * s_g2b[:, None], w_up=w_up,
        w_down=w_down / s_g2b[None, :], norm_offset=norm_offset,
    )
    assert float(np.max(np.abs(y_ref0 - y_wrong_gate))) > 1e-3


def test_exact_equivalence_q38fn_stream_tied_hc() -> None:
    """Prove Q38FN 4-stream HC stream-tied G1 preserves both mixed outputs and inject (< 1e-5)."""
    rng = np.random.default_rng(105)
    t_len, hc, d, rank = 5, 4, 64, 16
    x_streams = rng.standard_normal((t_len, hc, d), dtype=np.float32) * 0.5
    hc_norm = (1.0 + rng.standard_normal(hc * d, dtype=np.float32) * 0.1).astype(np.float32)
    hc_down = rng.standard_normal((rank, hc * d), dtype=np.float32) * 0.05
    hc_up = rng.standard_normal((hc * d, rank), dtype=np.float32) * 0.05
    hc_inject = rng.standard_normal((hc, hc * d), dtype=np.float32) * 0.05
    cons = [rng.standard_normal((64, d), dtype=np.float32) * 0.05]

    outs_ref, inj_ref = sg.forward_q38fn_hc_mix_and_proj(
        x_streams, hc_norm=hc_norm, hc_down=hc_down, hc_up=hc_up, hc_inject=hc_inject, consumers=cons
    )

    # Stream-tied `[d]` diagonal replicated across all `hc=4` streams -> EXACT!
    s = rng.uniform(0.4, 2.5, size=d).astype(np.float32)
    s_rep = np.tile(s, hc)
    outs_tied, inj_tied = sg.forward_q38fn_hc_mix_and_proj(
        x_streams,
        hc_norm=hc_norm / s_rep,
        hc_down=hc_down * s_rep[None, :],
        hc_up=hc_up,
        hc_inject=hc_inject * s_rep[None, :],
        consumers=[c * s[None, :] for c in cons],
    )
    assert float(np.max(np.abs(outs_ref[0] - outs_tied[0]))) < 1e-5
    assert float(np.max(np.abs(inj_ref - inj_tied))) < 1e-5

    # Untied per-stream diagonal breaks `mean_d1`!
    s_untied = rng.uniform(0.4, 2.5, size=hc * d).astype(np.float32)
    outs_bad, _ = sg.forward_q38fn_hc_mix_and_proj(
        x_streams,
        hc_norm=hc_norm / s_untied,
        hc_down=hc_down * s_untied[None, :],
        hc_up=hc_up,
        hc_inject=hc_inject * s_untied[None, :],
        consumers=[c * s_untied[:d][None, :] for c in cons],
    )
    assert float(np.max(np.abs(outs_ref[0] - outs_bad[0]))) > 1e-3


def test_self_check_cli_passes() -> None:
    res = sg.run_synthetic_equivalence_self_check(seed=20261130)
    assert res["pass_1e_5"] is True
    assert res["overall_max_abs_err"] < 1e-5


# ---------------------------------------------------------------------------
# 2. Explicit Fail-Closed Rejection of Forbidden G3 / G4 Hadamard / Kronecker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_gauge",
    ["G3", "g3", "G4", "g4", "hadamard", "walsh_hadamard", "kronecker", "online_kronecker", "flatquant_kronecker", "spinquant", "quarot"],
)
def test_reject_forbidden_gauge_names(bad_gauge: str) -> None:
    with pytest.raises(sg.ForbiddenGaugeError):
        sg.validate_gauge_selection(["G1", bad_gauge])


def test_reject_forbidden_flags_and_rotation_modes(tmp_path: Path) -> None:
    with pytest.raises(sg.ForbiddenGaugeError, match="Gated Attention"):
        sg.validate_gauge_selection(sg.SAFE_GAUGES, allow_g4_hadamard=True)

    with pytest.raises(sg.ForbiddenGaugeError, match="104.1 KiB"):
        sg.validate_gauge_selection(sg.SAFE_GAUGES, online_kronecker=True)

    with pytest.raises(sg.ForbiddenGaugeError, match="104.1 KiB"):
        sg.validate_gauge_selection(sg.SAFE_GAUGES, flatquant_kronecker=True)

    with pytest.raises(sg.ForbiddenGaugeError, match="104.1 KiB"):
        sg.validate_gauge_selection(sg.SAFE_GAUGES, rotation_mode="kronecker")

    with pytest.raises(sg.ForbiddenGaugeError):
        sg.main(["apply", str(tmp_path / "dummy.gguf"), "--dry-run", "--online-kronecker"])

    with pytest.raises(sg.ForbiddenGaugeError):
        sg.main(["apply", str(tmp_path / "dummy.gguf"), "--dry-run", "--allow-g4-hadamard"])

    with pytest.raises(sg.ForbiddenGaugeError):
        sg.main(["inspect", str(tmp_path / "dummy.gguf"), "--gauges", "G1,G4"])


# ---------------------------------------------------------------------------
# 3. Strict Monotone Quantization-MSE Safeguard + FlatQuant LCT + Imatrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_quant", ["Q4_K", "IQ4_XS", "Q8_0"])
def test_monotone_mse_guard_reverts_harmful_scale_and_accepts_outlier_fix(target_quant: str) -> None:
    """Verify harmful scales revert to identity `s=1`, while outlier equilibration strictly improves MSE."""
    rng = np.random.default_rng(201)
    # 64 x 256 weight matrix with severe 20x outlier on column 0 of every 32-elem sub-block
    w = rng.standard_normal((64, 256), dtype=np.float32) * 0.02
    w[:, ::32] *= 20.0

    # 1. Adversarial harmful scale: amplifies the ALREADY huge outlier column 4x!
    s_bad = np.ones(256, dtype=np.float32)
    s_bad[::32] = 4.0
    res_bad = sg.apply_monotone_mse_guard(
        [w], s_bad, target_quant=target_quant, lct_grid=sg.DEFAULT_LCT_GRID
    )
    assert res_bad.accepted is False
    assert res_bad.reason == "monotone_mse_guard_reverted"
    assert np.allclose(res_bad.scale, 1.0)
    assert res_bad.mse_after == res_bad.mse_before
    assert res_bad.rel_delta == 0.0

    # 2. Equilibrating scale: compresses outlier column toward group geometric mean -> strict improvement!
    s_good = sg.compute_group_column_scales([w], group_size=32, alpha=0.85, max_scale=4.0)
    res_good = sg.apply_monotone_mse_guard(
        [w], s_good, target_quant=target_quant, lct_grid=sg.DEFAULT_LCT_GRID
    )
    assert res_good.accepted is True
    assert res_good.mse_after < res_good.mse_before
    assert res_good.rel_delta < -0.15  # Substantial (>15%) quant MSE reduction on outlier channels!

    # 3. Non-positive / NaN scale must also be rejected safely to identity
    s_nan = np.ones(256, dtype=np.float32)
    s_nan[3] = float("nan")
    res_nan = sg.apply_monotone_mse_guard([w], s_nan, target_quant=target_quant)
    assert res_nan.accepted is False
    assert np.allclose(res_nan.scale, 1.0)


def test_flatquant_lct_improves_quant_mse_and_weight_clip_is_monotone() -> None:
    """Verify FlatQuant LCT grid-search improves or matches beta=1.0 on heavy-tailed weights."""
    rng = np.random.default_rng(202)
    # Heavy-tailed Student-t-like weight distribution (Gaussian + sparse spikes)
    w = rng.standard_normal((64, 256), dtype=np.float32) * 0.02
    spikes = rng.random(w.shape) < 0.03
    w[spikes] *= 6.0

    for tq in ("Q4_K", "IQ4_XS"):
        mse_no_lct, _, beta_no = sg.compute_functional_quant_mse(w, target_quant=tq, lct_grid=(1.0,))
        mse_lct, _, beta_lct = sg.compute_functional_quant_mse(
            w, target_quant=tq, lct_grid=sg.DEFAULT_LCT_GRID
        )
        assert beta_no == 1.0
        assert mse_lct <= mse_no_lct
        assert beta_lct < 1.0

    w_clip, stat = sg.apply_lct_weight_clip_monotone(w, target_quant="Q4_K")
    assert stat["mse_after"] <= stat["mse_before"]
    assert stat["applied_blocks"] > 0
    assert w_clip.shape == w.shape


def test_parallel_workers_deterministic_parity() -> None:
    """Verify multi-threaded chunked functional quant MSE matches single-threaded to float64 precision."""
    rng = np.random.default_rng(209)
    # Large enough (> _PARALLEL_MIN_ELEMS = 1.5M) to trigger multi-threaded row-chunking path
    w = rng.standard_normal((1024, 1536), dtype=np.float32) * 0.02
    w[:, ::32] *= 10.0
    s = sg.compute_group_column_scales([w], group_size=32, alpha=0.5)
    m1, pb1, b1 = sg.compute_functional_quant_mse(
        w, col_scale=s, target_quant="Q4_K", lct_grid=(0.85, 1.0), block_size=256, workers=1
    )
    m4, pb4, b4 = sg.compute_functional_quant_mse(
        w, col_scale=s, target_quant="Q4_K", lct_grid=(0.85, 1.0), block_size=256, workers=4
    )
    assert np.isclose(m1, m4, rtol=1e-12, atol=1e-15)
    assert np.allclose(pb1, pb4, rtol=1e-12, atol=1e-15)
    assert np.isclose(b1, b4, rtol=1e-6)


def test_imatrix_loaders_gguf_legacy_dat_and_json(tmp_path: Path) -> None:
    """Verify GGUF imatrix, legacy `.dat` imatrix, and JSON imatrix loaders + activation-aware scaling."""
    rng = np.random.default_rng(203)
    d = 64
    e_vec = (1.0 + np.arange(d, dtype=np.float32)) * 0.5
    e_vec[5] = 200.0  # Salient activation channel

    # 1. JSON imatrix
    p_json = tmp_path / "imatrix.json"
    p_json.write_text(json.dumps({"blk.0.ffn_up.weight": e_vec.tolist()}), encoding="utf-8")
    im_json = sg.load_imatrix(p_json)
    assert np.allclose(im_json["blk.0.ffn_up.weight"], e_vec)

    # 2. Legacy `.dat` imatrix
    p_dat = tmp_path / "imatrix.dat"
    tname = b"blk.0.ffn_up.weight"
    ncall = 10
    with p_dat.open("wb") as fh:
        fh.write(struct.pack("<i", 1))
        fh.write(struct.pack("<i", len(tname)))
        fh.write(tname)
        fh.write(struct.pack("<ii", ncall, d))
        fh.write((e_vec * ncall).astype("<f4").tobytes())
    im_dat = sg.load_imatrix(p_dat)
    assert np.allclose(im_dat["blk.0.ffn_up.weight"], e_vec, rtol=1e-5)

    # 3. GGUF imatrix (`<name>.in_sum2` + `<name>.counts`)
    p_gguf = tmp_path / "imatrix.gguf"
    w = uqt.GGUFWriter(
        p_gguf,
        tensor_specs=[
            ("blk.0.ffn_up.weight.in_sum2", (d,), "F32"),
            ("blk.0.ffn_up.weight.counts", (1,), "F32"),
        ],
        kv_metadata={"general.architecture": "imatrix"},
    )
    w.write_tensor_f32("blk.0.ffn_up.weight.in_sum2", e_vec * 4.0)
    w.write_tensor_f32("blk.0.ffn_up.weight.counts", np.array([4.0], dtype=np.float32))
    w.finalize()
    im_gguf = sg.load_imatrix(p_gguf)
    assert np.allclose(im_gguf["blk.0.ffn_up.weight"], e_vec, rtol=1e-5)

    # Verify imatrix-weighted scaling boosts the salient channel `5` to reduce weighted Q4_K MSE
    mat = rng.standard_normal((64, d), dtype=np.float32) * 0.02
    s_awq = sg.compute_group_column_scales([mat], group_size=32, alpha=0.5, gamma_act=0.25, act_energy=e_vec)
    assert float(s_awq[5]) > float(np.median(s_awq[:32]))
    guard = sg.apply_monotone_mse_guard([mat], s_awq, col_weights=e_vec, target_quant="Q4_K")
    assert guard.accepted is True
    assert guard.mse_after < guard.mse_before


# ---------------------------------------------------------------------------
# 4. LoRA Conjugation Hook (`Looped-Qwen3.8-27B` Compatibility)
# ---------------------------------------------------------------------------


def test_lora_conjugation_exact_across_all_five_gauges(tmp_path: Path) -> None:
    """Verify `(W' + (alpha/r) B' A') x' == (W + (alpha/r) B A) x` across G1, G2, G2b, FA_Dv, GDN_G1_out."""
    rng = np.random.default_rng(301)
    d, n_ff, rank, nh, nh_kv, hd, n_vh, hv = 64, 128, 8, 4, 2, 32, 4, 32
    alpha_scale = 2.0 / float(rank)
    x = rng.standard_normal((4, d), dtype=np.float32)

    s_g1 = rng.uniform(0.5, 2.0, size=d).astype(np.float32)
    s_g2 = rng.uniform(0.5, 2.0, size=d).astype(np.float32)
    s_g2b = rng.uniform(0.5, 2.0, size=n_ff).astype(np.float32)
    s_dv = rng.uniform(0.5, 2.0, size=nh_kv * hd).astype(np.float32)
    s_g1out = rng.uniform(0.5, 2.0, size=hv).astype(np.float32)

    # Base weights + LoRA factors on layer 24 (core loop layer)
    w_v = rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.05
    b_v = rng.standard_normal((nh_kv * hd, rank), dtype=np.float32) * 0.02
    a_v = rng.standard_normal((rank, d), dtype=np.float32) * 0.02

    w_o = rng.standard_normal((d, nh * hd), dtype=np.float32) * 0.05
    b_o = rng.standard_normal((d, rank), dtype=np.float32) * 0.02
    a_o = rng.standard_normal((rank, nh * hd), dtype=np.float32) * 0.02

    w_up = rng.standard_normal((n_ff, d), dtype=np.float32) * 0.05
    b_up = rng.standard_normal((n_ff, rank), dtype=np.float32) * 0.02
    a_up = rng.standard_normal((rank, d), dtype=np.float32) * 0.02

    w_down = rng.standard_normal((d, n_ff), dtype=np.float32) * 0.05
    b_down = rng.standard_normal((d, rank), dtype=np.float32) * 0.02
    a_down = rng.standard_normal((rank, n_ff), dtype=np.float32) * 0.02

    w_ssm_out = rng.standard_normal((d, n_vh * hv), dtype=np.float32) * 0.05
    b_ssm_out = rng.standard_normal((d, rank), dtype=np.float32) * 0.02
    a_ssm_out = rng.standard_normal((rank, n_vh * hv), dtype=np.float32) * 0.02

    adapter_in = {
        "model.layers.24.self_attn.v_proj.lora_A.weight": a_v,
        "model.layers.24.self_attn.v_proj.lora_B.weight": b_v,
        "model.layers.24.self_attn.o_proj.lora_A.weight": a_o,
        "model.layers.24.self_attn.o_proj.lora_B.weight": b_o,
        "model.layers.24.mlp.up_proj.lora_A.weight": a_up,
        "model.layers.24.mlp.up_proj.lora_B.weight": b_up,
        "model.layers.24.mlp.down_proj.lora_A.weight": a_down,
        "model.layers.24.mlp.down_proj.lora_B.weight": b_down,
        "model.layers.25.linear_attn.out_proj.lora_A.weight": a_ssm_out,
        "model.layers.25.linear_attn.out_proj.lora_B.weight": b_ssm_out,
    }
    scales_path = tmp_path / "scales.npz"
    np.savez(
        scales_path,
        **{
            "layer.24.G1": s_g1,
            "layer.24.G2": s_g2,
            "layer.24.G2b": s_g2b,
            "layer.24.FA_Dv": s_dv,
            "meta.layer.24.fa_heads": np.array([nh, nh_kv, hd], dtype=np.int64),
            "layer.25.GDN_G1_out": s_g1out,
        },
    )

    # Round-trip through safetensors adapter file + CLI helper
    in_st_dir = tmp_path / "lora_in"
    w_st = uqt.ShardedSafetensorsWriter(in_st_dir)
    for k, v in adapter_in.items():
        w_st.add_f32(k, v, dtype="F32")
    w_st.finalize()

    out_st = tmp_path / "lora_out.safetensors"
    summary = sg.conjugate_lora_safetensors(in_st_dir, out_st, scales_path)
    assert summary["conjugated_count"] == 7  # v_A, v_B, o_A, up_A, up_B, down_A, ssm_out_A

    with uqt.ShardedSafetensorsCheckpoint(out_st) as ckpt:
        c = {k: ckpt.read_f32(k) for k in ckpt.keys()}

    # Check composed G1 + FA_Dv on v_proj -> GQA expand -> o_proj:
    s_o = np.repeat(s_dv.reshape(nh_kv, hd), nh // nh_kv, axis=0).reshape(nh * hd)
    gate = sg._sigmoid_f32(rng.standard_normal((4, nh * hd), dtype=np.float32))
    v_ref = x @ (w_v + alpha_scale * (b_v @ a_v)).T
    v_ref_gqa = np.repeat(v_ref.reshape(4, nh_kv, hd), nh // nh_kv, axis=1).reshape(4, nh * hd)
    out_fa_ref = (v_ref_gqa * gate) @ (w_o + alpha_scale * (b_o @ a_o)).T

    x_g1 = x / s_g1[None, :]
    w_v_g = (w_v * s_g1[None, :]) / s_dv[:, None]
    w_o_g = w_o * s_o[None, :]
    v_g = x_g1 @ (w_v_g + alpha_scale * (c["model.layers.24.self_attn.v_proj.lora_B.weight"] @ c["model.layers.24.self_attn.v_proj.lora_A.weight"])).T
    v_g_gqa = np.repeat(v_g.reshape(4, nh_kv, hd), nh // nh_kv, axis=1).reshape(4, nh * hd)
    out_fa_g = (v_g_gqa * gate) @ (w_o_g + alpha_scale * (c["model.layers.24.self_attn.o_proj.lora_B.weight"] @ c["model.layers.24.self_attn.o_proj.lora_A.weight"])).T
    assert float(np.max(np.abs(out_fa_ref - out_fa_g))) < 1e-5

    # Check composed G2 + G2b on up_proj -> down_proj:
    g_silu = rng.standard_normal((4, n_ff), dtype=np.float32)
    up_ref = x @ (w_up + alpha_scale * (b_up @ a_up)).T
    out_mlp_ref = (g_silu * up_ref) @ (w_down + alpha_scale * (b_down @ a_down)).T

    x_g2 = x / s_g2[None, :]
    w_up_g = (w_up * s_g2[None, :]) * s_g2b[:, None]
    w_down_g = w_down / s_g2b[None, :]
    up_g = x_g2 @ (w_up_g + alpha_scale * (c["model.layers.24.mlp.up_proj.lora_B.weight"] @ c["model.layers.24.mlp.up_proj.lora_A.weight"])).T
    out_mlp_g = (g_silu * up_g) @ (w_down_g + alpha_scale * (c["model.layers.24.mlp.down_proj.lora_B.weight"] @ c["model.layers.24.mlp.down_proj.lora_A.weight"])).T
    assert float(np.max(np.abs(out_mlp_ref - out_mlp_g))) < 1e-5

    # Check GDN_G1_out on linear_attn.out_proj:
    h_ssm = rng.standard_normal((4, n_vh * hv), dtype=np.float32)
    s_tiled = np.tile(s_g1out, n_vh)
    out_ssm_ref = h_ssm @ (w_ssm_out + alpha_scale * (b_ssm_out @ a_ssm_out)).T
    out_ssm_g = (h_ssm / s_tiled[None, :]) @ (
        (w_ssm_out * s_tiled[None, :])
        + alpha_scale * (c["model.layers.25.linear_attn.out_proj.lora_B.weight"] @ c["model.layers.25.linear_attn.out_proj.lora_A.weight"])
    ).T
    assert float(np.max(np.abs(out_ssm_ref - out_ssm_g))) < 1e-5


# ---------------------------------------------------------------------------
# 5. Direct GGUF Q8_0 Round-Trip & HF BF16 Safetensors Round-Trip Tests
# ---------------------------------------------------------------------------


def test_direct_gguf_q8_0_roundtrip_and_f32_equivalence(tmp_path: Path) -> None:
    """End-to-end streaming GGUF Q8_0 -> gauged Q8_0 / F32 GGUF with provenance & exact forward parity."""
    in_gguf = tmp_path / "mini_qwen38_q8_0.gguf"
    _build_synthetic_qwen38_gguf(in_gguf, include_mtp_block=True)

    # 1. Round-trip preserving Q8_0 dtype
    out_q8 = tmp_path / "mini_qwen38_gauged_q8_0.gguf"
    rep_q8_path = tmp_path / "report_q8.json"
    scales_path = tmp_path / "scales.npz"
    cfg_q8 = sg.GaugeConfig(
        gauges=sg.SAFE_GAUGES,
        target_quant="Q4_K",
        lct_enabled=True,
        probe_rows=0,
        verify_equivalence=True,
        output_dtype="preserve",
    )
    rep_q8 = sg.apply_offline_gauge_equilibration(
        in_gguf, out_q8, config=cfg_q8, report_path=rep_q8_path, scales_path=scales_path
    )
    assert rep_q8_path.is_file() and scales_path.is_file()
    assert rep_q8["discovery"]["zero_missing_tensors"] is True
    assert rep_q8["discovery"]["gauge_counts"] == {"G1": 2, "G2": 2, "G2b": 2, "FA_Dv": 1, "GDN_G1_out": 1}
    assert rep_q8["summary"]["total_gauges_evaluated"] == 8
    assert rep_q8["summary"]["accepted"] >= 6  # Outlier-injected layers must accept gauges
    assert rep_q8["summary"]["strict_monotone_satisfied"] is True
    assert rep_q8["summary"]["aggregate_mse_after"] < rep_q8["summary"]["aggregate_mse_before"]
    assert rep_q8["summary"]["exact_bf16_equivalence_pass"] is True
    assert rep_q8["summary"]["max_equiv_err_fp32"] < 1e-5
    assert rep_q8["summary"]["max_equiv_err_bf16"] < 1e-5

    # Verify structural GGUF v3 cleanliness + untouched tensor bit-identity
    hdr_in = uqt.parse_gguf_header(in_gguf)
    hdr_out = uqt.parse_gguf_header(out_q8)
    assert hdr_out.version == 3
    assert hdr_out.file_size == hdr_out.expected_eof_offset
    assert hdr_out.tensor_order == hdr_in.tensor_order
    assert hdr_out.metadata["epyc.siliqwen_gauge.schema"] == sg.SCHEMA_VERSION
    assert hdr_out.metadata["epyc.siliqwen_gauge.monotone_guard"] is True
    with uqt.GGUFCheckpoint(in_gguf) as c_in, uqt.GGUFCheckpoint(out_q8) as c_out:
        # MTP layer (blk.2) and embeddings must be 100% bit-identical
        for untouched in ("token_embd.weight", "output.weight", "blk.0.ssm_conv1d.weight", "blk.2.attn_q.weight"):
            assert c_in.tensor_sha256(untouched) == c_out.tensor_sha256(untouched)

    # 2. Lossless pre-quantization F32 output from Q8_0 input -> exact full-layer forward parity < 1e-5!
    out_f32 = tmp_path / "mini_qwen38_gauged_f32.gguf"
    cfg_f32 = sg.GaugeConfig(
        gauges=sg.SAFE_GAUGES,
        target_quant="IQ4_XS",
        lct_enabled=True,
        probe_rows=0,
        output_dtype="F32",
    )
    rep_f32 = sg.apply_offline_gauge_equilibration(in_gguf, out_f32, config=cfg_f32)
    assert rep_f32["summary"]["accepted"] >= 6

    rng = np.random.default_rng(401)
    x = rng.standard_normal((5, 64), dtype=np.float32) * 0.5
    with uqt.GGUFCheckpoint(in_gguf) as c0, uqt.GGUFCheckpoint(out_f32) as c1:
        # Full Layer 0 (GDN + MLP) forward comparison
        gdn0 = sg.forward_qwen38_gdn_block(
            x,
            attn_norm=c0.read_f32("blk.0.attn_norm.weight"),
            w_qkv=c0.read_f32("blk.0.attn_qkv.weight"),
            w_z=c0.read_f32("blk.0.attn_gate.weight"),
            w_a=c0.read_f32("blk.0.ssm_alpha.weight"),
            w_b=c0.read_f32("blk.0.ssm_beta.weight"),
            conv1d_w=c0.read_f32("blk.0.ssm_conv1d.weight"),
            dt_bias=c0.read_f32("blk.0.ssm_dt.bias"),
            ssm_a=c0.read_f32("blk.0.ssm_a"),
            ssm_norm=c0.read_f32("blk.0.ssm_norm.weight"),
            ssm_out=c0.read_f32("blk.0.ssm_out.weight"),
            num_k_heads=2, num_v_heads=4, head_k_dim=32, head_v_dim=32,
        )
        gdn1 = sg.forward_qwen38_gdn_block(
            x,
            attn_norm=c1.read_f32("blk.0.attn_norm.weight"),
            w_qkv=c1.read_f32("blk.0.attn_qkv.weight"),
            w_z=c1.read_f32("blk.0.attn_gate.weight"),
            w_a=c1.read_f32("blk.0.ssm_alpha.weight"),
            w_b=c1.read_f32("blk.0.ssm_beta.weight"),
            conv1d_w=c1.read_f32("blk.0.ssm_conv1d.weight"),
            dt_bias=c1.read_f32("blk.0.ssm_dt.bias"),
            ssm_a=c1.read_f32("blk.0.ssm_a"),
            ssm_norm=c1.read_f32("blk.0.ssm_norm.weight"),
            ssm_out=c1.read_f32("blk.0.ssm_out.weight"),
            num_k_heads=2, num_v_heads=4, head_k_dim=32, head_v_dim=32,
        )
        assert float(np.max(np.abs(gdn0 - gdn1))) < 1e-5

        # Full Layer 1 (Gated FA + MLP) forward comparison
        fa0 = sg.forward_qwen38_gated_fa_block(
            x,
            attn_norm=c0.read_f32("blk.1.attn_norm.weight"),
            wq=c0.read_f32("blk.1.attn_q.weight"),
            wk=c0.read_f32("blk.1.attn_k.weight"),
            wv=c0.read_f32("blk.1.attn_v.weight"),
            wo=c0.read_f32("blk.1.attn_output.weight"),
            q_norm=c0.read_f32("blk.1.attn_q_norm.weight"),
            k_norm=c0.read_f32("blk.1.attn_k_norm.weight"),
            n_head=4, n_head_kv=2, head_dim=32,
        )
        fa1 = sg.forward_qwen38_gated_fa_block(
            x,
            attn_norm=c1.read_f32("blk.1.attn_norm.weight"),
            wq=c1.read_f32("blk.1.attn_q.weight"),
            wk=c1.read_f32("blk.1.attn_k.weight"),
            wv=c1.read_f32("blk.1.attn_v.weight"),
            wo=c1.read_f32("blk.1.attn_output.weight"),
            q_norm=c1.read_f32("blk.1.attn_q_norm.weight"),
            k_norm=c1.read_f32("blk.1.attn_k_norm.weight"),
            n_head=4, n_head_kv=2, head_dim=32,
        )
        assert float(np.max(np.abs(fa0 - fa1))) < 1e-5

        mlp0 = sg.forward_qwen38_swiglu_mlp(
            x,
            post_norm=c0.read_f32("blk.1.post_attention_norm.weight"),
            w_gate=c0.read_f32("blk.1.ffn_gate.weight"),
            w_up=c0.read_f32("blk.1.ffn_up.weight"),
            w_down=c0.read_f32("blk.1.ffn_down.weight"),
        )
        mlp1 = sg.forward_qwen38_swiglu_mlp(
            x,
            post_norm=c1.read_f32("blk.1.post_attention_norm.weight"),
            w_gate=c1.read_f32("blk.1.ffn_gate.weight"),
            w_up=c1.read_f32("blk.1.ffn_up.weight"),
            w_down=c1.read_f32("blk.1.ffn_down.weight"),
        )
        assert float(np.max(np.abs(mlp0 - mlp1))) < 1e-5


def test_hf_bf16_safetensors_zero_centered_and_power2_exact_roundtrip(tmp_path: Path) -> None:
    """Verify HF BF16 safetensors discovery, `(1+w)` RMSNorm handling, and exact BF16 `power2` parity."""
    # 1. Zero-centered Qwen3.5/3.8 HF safetensors auto-detection & streaming apply
    st_zc = _build_synthetic_qwen38_safetensors(tmp_path / "hf_zc", zero_centered_norms=True)
    out_zc = tmp_path / "hf_zc_out"
    rep_zc = sg.apply_offline_gauge_equilibration(
        st_zc,
        out_zc,
        config=sg.GaugeConfig(gauges=sg.SAFE_GAUGES, target_quant="Q4_K", probe_rows=0),
    )
    assert rep_zc["discovery"]["hf_norm_mode"] == "zero_centered"
    assert rep_zc["discovery"]["zero_missing_tensors"] is True
    assert rep_zc["discovery"]["gauge_counts"] == {"G1": 2, "G2": 2, "G2b": 2, "FA_Dv": 1, "GDN_G1_out": 1}
    assert rep_zc["summary"]["accepted"] >= 6
    assert rep_zc["summary"]["exact_bf16_equivalence_pass"] is True
    assert (out_zc / "config.json").is_file()

    # 2. Pure-BF16 weight storage round-trip using `scale_mode="power2"` (zero BF16 mantissa loss!)
    st_std = _build_synthetic_qwen38_safetensors(tmp_path / "hf_std", zero_centered_norms=False)
    out_std = tmp_path / "hf_std_p2_out"
    rep_std = sg.apply_offline_gauge_equilibration(
        st_std,
        out_std,
        config=sg.GaugeConfig(
            gauges=sg.SAFE_GAUGES, target_quant="Q4_K", scale_mode="power2", probe_rows=0
        ),
    )
    assert rep_std["summary"]["accepted"] >= 6
    rng = np.random.default_rng(501)
    x = uqt.bf16_to_f32(uqt.f32_to_bf16(rng.standard_normal((4, 64), dtype=np.float32) * 0.5))
    with uqt.ShardedSafetensorsCheckpoint(st_std) as c0, uqt.ShardedSafetensorsCheckpoint(out_std) as c1:
        # Even AFTER BF16 quantization of ALL stored weights + norms, `power2` gives < 1e-5 error!
        y_fa0 = sg.forward_qwen38_gated_fa_block(
            x,
            attn_norm=c0.read_f32("model.layers.1.input_layernorm.weight"),
            wq=c0.read_f32("model.layers.1.self_attn.q_proj.weight"),
            wk=c0.read_f32("model.layers.1.self_attn.k_proj.weight"),
            wv=c0.read_f32("model.layers.1.self_attn.v_proj.weight"),
            wo=c0.read_f32("model.layers.1.self_attn.o_proj.weight"),
            q_norm=c0.read_f32("model.layers.1.self_attn.q_norm.weight"),
            k_norm=c0.read_f32("model.layers.1.self_attn.k_norm.weight"),
            n_head=4, n_head_kv=2, head_dim=32,
        )
        y_fa1 = sg.forward_qwen38_gated_fa_block(
            x,
            attn_norm=c1.read_f32("model.layers.1.input_layernorm.weight"),
            wq=c1.read_f32("model.layers.1.self_attn.q_proj.weight"),
            wk=c1.read_f32("model.layers.1.self_attn.k_proj.weight"),
            wv=c1.read_f32("model.layers.1.self_attn.v_proj.weight"),
            wo=c1.read_f32("model.layers.1.self_attn.o_proj.weight"),
            q_norm=c1.read_f32("model.layers.1.self_attn.q_norm.weight"),
            k_norm=c1.read_f32("model.layers.1.self_attn.k_norm.weight"),
            n_head=4, n_head_kv=2, head_dim=32,
        )
        assert float(np.max(np.abs(y_fa0 - y_fa1))) < 1e-5

        y_mlp0 = sg.forward_qwen38_swiglu_mlp(
            x,
            post_norm=c0.read_f32("model.layers.1.post_attention_layernorm.weight"),
            w_gate=c0.read_f32("model.layers.1.mlp.gate_proj.weight"),
            w_up=c0.read_f32("model.layers.1.mlp.up_proj.weight"),
            w_down=c0.read_f32("model.layers.1.mlp.down_proj.weight"),
        )
        y_mlp1 = sg.forward_qwen38_swiglu_mlp(
            x,
            post_norm=c1.read_f32("model.layers.1.post_attention_layernorm.weight"),
            w_gate=c1.read_f32("model.layers.1.mlp.gate_proj.weight"),
            w_up=c1.read_f32("model.layers.1.mlp.up_proj.weight"),
            w_down=c1.read_f32("model.layers.1.mlp.down_proj.weight"),
        )
        assert float(np.max(np.abs(y_mlp0 - y_mlp1))) < 1e-5


# ---------------------------------------------------------------------------
# 6. Real Qwen3.8-27B-Q8_0.gguf (866 Tensors) Header Discovery & Dry-Run Check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_QWEN38_GGUF.is_file(), reason="Qwen3.8-27B-Q8_0.gguf not present on host")
def test_real_qwen38_27b_gguf_header_discovery_and_dry_run(tmp_path: Path) -> None:
    """Header-only inspection of real 29 GB Qwen3.8-27B-Q8_0.gguf confirming 866 tensors & 0 missing."""
    disc = sg.discover_checkpoint_gauges(REAL_QWEN38_GGUF)
    assert disc.checkpoint_format == "gguf"
    assert disc.architecture == "qwen35"
    assert disc.total_tensors == 866
    assert disc.num_trunk_layers == 64
    assert len(disc.gdn_layers) == 48
    assert len(disc.fa_layers) == 16
    assert disc.mtp_layers == [64]
    assert disc.missing_tensors == []
    assert disc.warnings == []
    assert disc.gauge_counts == {
        "G1": 64,
        "G2": 64,
        "G2b": 64,
        "FA_Dv": 16,
        "GDN_G1_out": 48,
    }
    assert len(disc.gauge_pairs) == 256

    # Verify exact GQA & GDN geometry discovered from real Qwen3.8-27B tensors
    fa_dv_specs = [p for p in disc.gauge_pairs if p.gauge_type == "FA_Dv"]
    assert all(p.head_dim == 256 and p.n_head == 24 and p.n_head_kv == 4 for p in fa_dv_specs)
    gdn_out_specs = [p for p in disc.gauge_pairs if p.gauge_type == "GDN_G1_out"]
    assert all(p.head_dim == 128 and p.num_v_heads == 48 for p in gdn_out_specs)
    gdn_g1_specs = [p for p in disc.gauge_pairs if p.gauge_type == "G1" and p.layer_kind == "gdn"]
    assert all(len(p.consumer_tensors) == 4 for p in gdn_g1_specs)

    # Also check --include-mtp adds blk.64 cleanly (4 extra gauges = 260 total, 0 missing)
    disc_mtp = sg.discover_checkpoint_gauges(REAL_QWEN38_GGUF, include_mtp=True)
    assert disc_mtp.missing_tensors == []
    assert len(disc_mtp.gauge_pairs) == 260

    # Dry-run CLI check emitting JSON provenance report
    dry_rep = tmp_path / "qwen38_dry_run.json"
    rc = sg.main(
        [
            "apply",
            str(REAL_QWEN38_GGUF),
            "--dry-run",
            "--target-quant",
            "Q4_K_M",
            "--report-json",
            str(dry_rep),
        ]
    )
    assert rc == 0
    payload = json.loads(dry_rep.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry_run"
    assert payload["discovery"]["total_tensors"] == 866
    assert payload["discovery"]["zero_missing_tensors"] is True
