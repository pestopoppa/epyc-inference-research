"""Unit tests for scripts/benchmark/quant_rot_probe.py (QUANT-ROT-1 + M1(a))."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import quant_rot_probe as qrp  # noqa: E402


def test_hadamard_and_fwht_exact_orthogonality() -> None:
    for n in (32, 256, 512):
        h = qrp.hadamard_matrix(n)
        assert h.shape == (n, n)
        ortho_err = float(np.linalg.norm(h.T @ h - np.eye(n), ord="fro"))
        assert ortho_err < 1e-11

    rng = np.random.default_rng(7)
    x = rng.standard_normal((5, 512))
    for blk in (32, 256, 512):
        y_fwht = qrp.fwht_blocks(x, block_size=blk)
        h = qrp.hadamard_matrix(blk)
        y_mat = (x.reshape(5, 512 // blk, blk) @ h).reshape(5, 512)
        assert float(np.max(np.abs(y_fwht - y_mat))) < 1e-12
        x_rt = qrp.fwht_blocks(y_fwht, block_size=blk)
        assert float(np.max(np.abs(x_rt - x))) < 1e-12


def test_signed_hadamard_512_exact_roundtrip_and_norm_preservation() -> None:
    rng = np.random.default_rng(11)
    k = 1024
    x = rng.standard_normal((6, k))
    signs = qrp.generate_rademacher_signs(k, seed=42)
    assert set(np.unique(signs).tolist()) == {-1.0, 1.0}

    y = qrp.apply_signed_hadamard(x, signs, block_size=512)
    x_rt = qrp.apply_signed_hadamard_inverse(y, signs, block_size=512)
    assert float(np.max(np.abs(x_rt - x))) < 1e-12
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-12)


def test_mambaquant_eq13_klt_plus_hadamard_equalizes_correlated_block_variance() -> None:
    """Verify MambaQuant Theorem 1 / Eq. 13: K_b @ H_32 equalizes channel variance exactly."""
    rng = np.random.default_rng(123)
    k = 64
    blk = 32
    idx = np.arange(blk)
    # Strong AR(1) correlation + heterogeneous channel scales
    cov_base = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    scales = np.geomspace(0.2, 8.0, blk)
    cov_target = (scales[:, None] * cov_base) * scales[None, :]
    chol = np.linalg.cholesky(cov_target)

    z = rng.standard_normal((400, k // blk, blk))
    x_cal = np.einsum("nbi,ji->nbj", z, chol).reshape(400, k)

    klt = qrp.fit_block_klt_plus_hadamard(x_cal, block_size=32)
    assert klt["max_ortho_fro_err"] < 1e-11
    assert klt["calibration_var_eq_max_rel_err"] < 1e-10
    assert klt["calibration_klt_h_intra_block_var_cv"] < 1e-10
    # Plain Hadamard alone fails to equalize correlated channel variances.
    assert klt["calibration_plain_h_intra_block_var_cv"] > 0.05

    # Direct check on transformed centered calibration data
    x_rot = qrp.apply_block_ortho(x_cal - np.mean(x_cal, axis=0, keepdims=True), klt["q_blocks"])
    for b in range(k // blk):
        col_vars = np.var(x_rot[:, b * blk : (b + 1) * blk], axis=0, ddof=1)
        assert float(np.max(np.abs(col_vars - np.mean(col_vars))) / np.mean(col_vars)) < 1e-10


def test_q4k_and_q8k_exact_integer_dot_product_identity() -> None:
    """Exact integer-accumulated vec_dot_q4_K_q8_K must match float dequantized dot product."""
    rng = np.random.default_rng(99)
    w = rng.normal(0.0, 0.05, size=(12, 512)).astype(np.float32)
    # Include edge-case rows: all zeros and constant negative
    w[0, :] = 0.0
    w[1, :256] = -0.25
    x = rng.normal(0.0, 1.5, size=(8, 512)).astype(np.float32)
    x[0, :] = 0.0
    x[1, 17] = 45.0  # strong outlier channel

    q4k = qrp.quantize_q4_K(w)
    q8k = qrp.quantize_q8_K(x, group_size=256)

    y_int = qrp.vec_dot_q4_K_q8_K_exact(q4k, q8k)
    y_flt = (q8k.dequant.astype(np.float64) @ q4k.dequant.astype(np.float64).T).astype(np.float32)
    rel_diff = float(np.linalg.norm(y_int - y_flt) / max(float(np.linalg.norm(y_flt)), 1e-12))
    assert rel_diff < 1e-5
    assert np.all(y_int[0, :] == 0.0)
    assert np.all(y_int[:, 0] == 0.0)

    # Verify Q4_K weight reconstruction error is realistic (~4-8% rel-L2 on Gaussian weights)
    w_rel = float(np.linalg.norm(q4k.dequant[2:] - w[2:]) / np.linalg.norm(w[2:]))
    assert 0.02 < w_rel < 0.12


def test_q8_0_and_q8_k_granularity_edge_cases() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float32)
    x[0, :] = 0.0
    x[1, 3] = 100.0  # single outlier in block 0

    dq_256 = qrp.quantize_q8_K(x, group_size=256).dequant
    dq_32 = qrp.quantize_q8_K(x, group_size=32).dequant
    dq_q80, amax_q80 = qrp.quantize_q8_0(x)

    assert np.all(dq_256[0] == 0.0)
    assert np.all(dq_q80[0] == 0.0)
    assert amax_q80[1, 0] == pytest.approx(100.0, rel=1e-6)
    # Narrowing g=256 -> g=32 strictly cuts error on the single-outlier vector!
    err_256 = float(np.linalg.norm(dq_256[1] - x[1]))
    err_32 = float(np.linalg.norm(dq_32[1] - x[1]))
    err_q80 = float(np.linalg.norm(dq_q80[1] - x[1]))
    assert err_32 < err_256 * 0.5
    assert err_q80 < err_256 * 0.5


def test_exact_forward_kld_properties() -> None:
    rng = np.random.default_rng(31)
    logits = rng.normal(0.0, 2.0, size=(16, 128))
    kld_zero = qrp.exact_forward_kld_per_token(logits, logits)
    assert float(np.max(kld_zero)) < 1e-14

    # Shift invariance: adding per-token constant leaves KL identically 0
    shifted = logits + rng.normal(0.0, 10.0, size=(16, 1))
    assert float(np.max(qrp.exact_forward_kld_per_token(logits, shifted))) < 1e-13

    # Perturbed logits produce strictly positive KL
    perturbed = logits + rng.normal(0.0, 0.2, size=logits.shape)
    kld_pos = qrp.exact_forward_kld_per_token(logits, perturbed)
    assert np.all(kld_pos > 0.0)


def test_quant_rot_probe_strong_outlier_vs_isotropic_null() -> None:
    """Verify stop-rule beats control on heavy outliers & confirms MambaQuant granularity shrinkage."""
    rng = np.random.default_rng(2026)
    k = 512
    w = rng.normal(0.0, 0.04, size=(8, k)).astype(np.float32)

    # Case 1: Strong sparse outlier channels (100x RMS spikes)
    rms_out = np.ones(k, dtype=np.float32) * 0.3
    rms_out[[5, 70, 140, 300, 420]] = 30.0
    x_cal, x_eval = qrp.synthesize_heavy_tailed_activations(
        w, rms_out, n_cal=192, n_eval=96, seed=101, df_student_t=5.0, intra_block_rho=0.75
    )
    res_out = qrp.evaluate_quant_rot_tensor(
        "synthetic.outlier", w, x_cal, x_eval, n_boot=200, seed=101, include_256_diagnostics=True
    )
    assert res_out["stop_rule"]["g256_q8k_act_window_rel_l2"]["beats_ctrl_gt_2sigma"] is True
    for arm in ("hadamard_32", "klt_plus_hadamard"):
        mq = res_out["mambaquant_preregistered_check"][arm]
        assert mq["positive_sign_at_g256"] is True
        assert mq["abs_effect_g32_lt_g256"] is True
        assert mq["abs_effect_ratio_g32_over_g256"] < 0.5

    # Case 2: Isotropic Gaussian (uniform channel scales, no outliers -> mag_sorted_perm should be NULL)
    x_iso_cal = rng.normal(0.0, 1.0, size=(192, k)).astype(np.float32)
    x_iso_eval = rng.normal(0.0, 1.0, size=(96, k)).astype(np.float32)
    res_iso = qrp.evaluate_quant_rot_tensor(
        "synthetic.isotropic",
        w,
        x_iso_cal,
        x_iso_eval,
        n_boot=200,
        seed=202,
        include_256_diagnostics=False,
    )
    perm_stat = res_iso["arms"]["mag_sorted_perm"]["granularities"]["g256"]["act_window_rel_l2"]
    assert abs(perm_stat["rel_reduction_pct"]) < 3.0


def test_m1a_sq8_vs_q8_0_storage_and_heavy_tail_behavior() -> None:
    st = qrp.compute_sq8_vs_q8_0_storage(k_dim=5120, n_rows=17408)
    assert st["q8_0_bpw"] == pytest.approx(8.5)
    assert st["sq8_payload_bpw"] == pytest.approx(8.0)
    assert st["asymptotic_byte_saving_pct"] == pytest.approx(100.0 * 0.5 / 8.5, rel=1e-9)
    assert st["effective_byte_saving_fp32_scale_pct"] < st["asymptotic_byte_saving_pct"]
    assert st["effective_byte_saving_fp32_scale_pct"] > 5.7

    # Heavy-tailed weight rows: signed H_512 must strongly beat unrotated per-channel INT8,
    # while per-32 Q8_0 remains finer than per-channel SQ8.
    rng = np.random.default_rng(77)
    k = 1024
    w_cont = rng.normal(0.0, 0.03, size=(16, k)).astype(np.float32)
    w_cont[:, 19] *= 15.0  # weight outlier channel
    w_cont[:, 600] *= 12.0
    x_eval = rng.normal(0.0, 1.0, size=(32, k)).astype(np.float32)

    res_bf16 = qrp.evaluate_m1a_sq8_vs_q8_0(
        "synthetic.bf16", w_cont, x_eval, source_is_native_bf16=True, seed=77
    )
    assert res_bf16["signed_h512_roundtrip_max_err"] < 1e-11
    we = res_bf16["direct_vs_checkpoint"]["weight_error"]
    assert we["sq8_signed_h512"]["rel_l2"] < we["pc_int8_unrotated"]["rel_l2"] * 0.7
    assert we["q8_0_per32"]["rel_l2"] < we["sq8_signed_h512"]["rel_l2"]

    # Sub-LSB dither removes Q8_0 grid-lock bias cleanly
    w_q80, amax = qrp.quantize_q8_0(w_cont)
    q8_scales = (amax / np.float32(127.0)).astype(np.float16).astype(np.float32)
    res_q80 = qrp.evaluate_m1a_sq8_vs_q8_0(
        "synthetic.q8_0",
        w_q80,
        x_eval,
        q8_block_scales=q8_scales,
        source_is_native_bf16=False,
        seed=77,
    )
    assert res_q80["direct_vs_checkpoint"]["weight_error"]["q8_0_per32"]["rel_l2"] < 1e-6
    dith = res_q80["continuous_source_sub_lsb_dithered"]
    assert dith is not None
    # Dithered continuous Q8_0 rel-L2 matches native continuous Q8_0 floor closely!
    assert dith["weight_error"]["q8_0_per32"]["rel_l2"] == pytest.approx(
        we["q8_0_per32"]["rel_l2"], rel=0.15
    )


def test_mtp_tap_boundary_invariant_and_json_hygiene() -> None:
    inv = qrp.verify_mtp_tap_boundary_invariant(hidden_size=5120)
    assert inv["all_selfchecks_passed"] is True
    assert inv["residual_stream_rotation_requires_inverse_before_mtp_tap"] is True
    assert inv["per_linear_internal_rotation_tap_compatible"] is True
    assert inv["fwht_selfchecks"]["H_32"]["uninverted_basis_abs_cosine"] < 0.1
    assert inv["fwht_selfchecks"]["H_512"]["uninverted_basis_abs_cosine"] < 0.1

    assert qrp.check_json_hygiene({"ok": 123, "nested": [1.5, "clean/path"]}) == []
    assert len(qrp.check_json_hygiene({"bad_int": 10**11})) == 1
    assert len(qrp.check_json_hygiene({"bad_path": "/tmp/foo.json"})) == 1
    assert len(qrp.check_json_hygiene({"bad_float": math.nan})) == 1


def test_gguf_header_and_row_reader_roundtrip(tmp_path: Path) -> None:
    """Build a minimal valid GGUF v3 file with Q8_0 and BF16 tensors and verify exact row reads."""
    rng = np.random.default_rng(19)
    n_rows, k = 4, 64
    w_src = rng.normal(0.0, 0.2, size=(n_rows, k)).astype(np.float32)

    # Encode Q8_0 blocks manually
    blocks = w_src.reshape(n_rows, k // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / np.where(d_f32 > 0, d_f32, 1.0), 0.0)
    qs = np.clip(qrp._nearest_int_f32(blocks * inv_d), -127.0, 127.0).astype(np.int8)
    q8_struct = np.empty((n_rows, k // 32), dtype=qrp._Q8_0_BLOCK_DTYPE)
    q8_struct["d"] = d_f16[..., 0]
    q8_struct["qs"] = qs
    q8_bytes = q8_struct.tobytes()

    # Encode BF16 payload
    bf16_u16 = (w_src.view(np.uint32) >> np.uint32(16)).astype("<u2")
    bf16_bytes = bf16_u16.tobytes()
    expected_bf16 = ((bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)).reshape(
        n_rows, k
    )

    def _enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Assemble minimal GGUF v3
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 2, 1)  # version=3, n_tensors=2, n_kv=1
    # KV: general.architecture = "qwen35"
    buf += _enc_str("general.architecture")
    buf += struct.pack("<I", 8)  # STRING
    buf += _enc_str("qwen35")
    # Tensor 0: t_q8_0 (dims: ne0=64, ne1=4, type=Q8_0=8, rel_offset=0)
    buf += _enc_str("t_q8_0")
    buf += struct.pack("<IQQIQ", 2, k, n_rows, qrp.GGML_TYPE_Q8_0, 0)
    # Tensor 1: t_bf16 (rel_offset aligned to 32)
    off1 = qrp._align_up(len(q8_bytes), 32)
    buf += _enc_str("t_bf16")
    buf += struct.pack("<IQQIQ", 2, k, n_rows, qrp.GGML_TYPE_BF16, off1)
    # Pad header to 32-byte alignment
    pad_hdr = qrp._align_up(len(buf), 32) - len(buf)
    buf += b"\x00" * pad_hdr
    # Data section
    buf += q8_bytes
    buf += b"\x00" * (off1 - len(q8_bytes))
    buf += bf16_bytes

    gguf_file = tmp_path / "mini.gguf"
    gguf_file.write_bytes(bytes(buf))

    idx = qrp.read_gguf_index(gguf_file)
    assert idx.architecture == "qwen35"
    assert set(idx.tensors.keys()) == {"t_q8_0", "t_bf16"}

    got_q8, got_scales = qrp.read_gguf_rows(
        idx, "t_q8_0", row_indices=[1, 3], return_q8_scales=True
    )
    assert got_q8.shape == (2, k)
    assert got_scales is not None and got_scales.shape == (2, k // 32)
    expected_q8 = (d_f32 * qs.astype(np.float32)).reshape(n_rows, k)
    assert np.allclose(got_q8, expected_q8[[1, 3]], atol=1e-7)

    got_bf = qrp.read_gguf_rows(idx, "t_bf16", row_indices=[0, 2])
    assert np.allclose(got_bf, expected_bf16[[0, 2]], atol=0.0)
