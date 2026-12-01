"""Bit-exact NumPy MFMA 16x16x16 lane-map oracle tests for AK-GVFATTN-Q4KV-DESIGN.

Verifies (pure CPU / NumPy, zero GPU execution):
1. Stock ``block_q4_0`` layout & ``dequantize_row_q4_0`` bit-exactness.
2. Exhaustive IEEE-754 ``float16`` bit-exactness of the ``0x64006400`` magic-number
   decode across all 63,488 finite ``float16`` scales x 16 nibbles (1,015,808 pairs).
3. Stock ``block_q4_0`` K -> 16x16x16 MFMA fragment map (1 dword/lane, zero permutation,
   zero shuffles), bit-exact vs ``dequantize_row_q4_0`` in both ``f32`` and ``f16``.
4. Token-contiguous ``V^T`` packing -> 16x16x16 MFMA fragment map (1 dword/lane + 4
   broadcast scales), exact bijection coverage and bit-exact vs ``dequantize_row_q4_0``.
5. Swapped-operand ``S^T = K @ Q^T`` -> register-resident ``P^T`` -> ``O^T = V^T @ P^T``
   exact lane bijection and end-to-end attention parity at 27B shapes.
6. ``5141da459`` ``store_raw`` nibble-loop parity against ``dequantize_row_q4_0``.
7. FOSCAR affine-folding algebraic identity and ``g = 2*h_q`` break-even.
8. ``AK-GVFATTN-LONGCTX`` premise correction (27B ``gqa=6, n_q=7 -> R=42, 3 tiles``)
   and machine-verified ``AK-GVFATTN-Q4KV-DESIGN.json`` receipt invariants.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.kernel_rnd import gvfattn_q4kv_oracle as oracle

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "data/c26-campaign-20261130/AK-GVFATTN-Q4KV-DESIGN.json"


def _random_q4_blocks(rng: np.random.Generator, shape_prefix: tuple[int, ...]) -> np.ndarray:
    """Generate random valid stock ``block_q4_0`` raw bytes (finite scales, all 16 nibbles)."""
    scales = rng.uniform(-2.0, 2.0, size=shape_prefix).astype(np.float16)
    nibbles = rng.integers(0, 16, size=(*shape_prefix, oracle.QK4_0), dtype=np.uint8)
    return oracle.pack_block_q4_0(scales, nibbles)


def test_block_q4_0_layout_and_dequantize_row_matches_ggml_definition():
    """Verify exact 18-byte ``block_q4_0`` layout and split low/high nibble ordering."""
    d = np.array([[0.25]], dtype=np.float16)
    nibbles = (np.arange(32, dtype=np.uint8) % 16).reshape((1, 1, 32))
    raw = oracle.pack_block_q4_0(d, nibbles)
    assert raw.shape == (1, 1, 18)

    assert raw[0, 0, :2].view(np.float16)[0] == np.float16(0.25)
    for j in range(16):
        byte = int(raw[0, 0, 2 + j])
        assert (byte & 0x0F) == int(nibbles[0, 0, j])
        assert (byte >> 4) == int(nibbles[0, 0, j + 16])

    y = oracle.dequantize_row_q4_0(raw)
    expected = ((nibbles.astype(np.int32) - 8).astype(np.float32) * np.float32(0.25)).reshape(1, 32)
    assert np.array_equal(y.view(np.uint32), expected.view(np.uint32))


def test_magic_f16_decode_exhaustive_bit_exact_over_all_finite_scales():
    """Prove ``0x64006400`` magic-number packed-f16 decode is bit-exact for all 63,488 finite f16 d."""
    all_u16 = np.arange(65536, dtype=np.uint16)
    d_all = all_u16.view(np.float16)
    d_fin = d_all[np.isfinite(d_all)]
    assert d_fin.size == 63488

    g = np.arange(4, dtype=np.uint32)
    b0 = (4 * g + 0) | ((15 - (4 * g + 0)) << 4)
    b1 = (4 * g + 1) | ((15 - (4 * g + 1)) << 4)
    b2 = (4 * g + 2) | ((15 - (4 * g + 2)) << 4)
    b3 = (4 * g + 3) | ((15 - (4 * g + 3)) << 4)
    w_row = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).astype(np.uint32)
    w_grid = np.broadcast_to(w_row[None, :], (d_fin.size, 4))
    d_grid = np.broadcast_to(d_fin[:, None], (d_fin.size, 4))

    # Intentional float16 overflow at extreme scales (> 8192) must match bit-for-bit
    with np.errstate(over="ignore"):
        lo_f16, hi_f16 = oracle.decode_dword_q4_0_magic_f16(w_grid, d_grid, pair_order_0213=False)

        lo_nib = np.arange(16, dtype=np.int32).reshape((1, 4, 4))
        hi_nib = (15 - np.arange(16, dtype=np.int32)).reshape((1, 4, 4))
        ref_lo = (d_fin.astype(np.float32)[:, None, None] * (lo_nib - 8).astype(np.float32)).astype(
            np.float16
        )
        ref_hi = (d_fin.astype(np.float32)[:, None, None] * (hi_nib - 8).astype(np.float32)).astype(
            np.float16
        )

    assert np.array_equal(lo_f16.view(np.uint16), ref_lo.view(np.uint16))
    assert np.array_equal(hi_f16.view(np.uint16), ref_hi.view(np.uint16))


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_k_q4_0_mfma_lane_map_one_dword_per_lane_bit_exact(head_dim: int):
    """Prove stock ``block_q4_0`` K matches 16x16x16 MFMA (1 dword/lane) bit-exact vs ``dequantize_row_q4_0``."""
    kmap = oracle.k_q4_0_lane_map(head_dim=head_dim)
    assert kmap.n_blocks == head_dim // 32
    assert list(kmap.aos_qs_mod4[:2]) == [2, 0]

    rng = np.random.default_rng(20261201 + head_dim)
    raw_k = _random_q4_blocks(rng, (16, kmap.n_blocks))
    ref_f32 = oracle.dequantize_row_q4_0(raw_k)
    ref_f16 = ref_f32.astype(np.float16)

    frags_f32 = oracle.decode_k_tile_q4_0_to_mfma(raw_k, dtype="f32")
    got_f32 = oracle.reassemble_k_from_mfma(frags_f32)
    assert np.array_equal(got_f32.view(np.uint32), ref_f32.view(np.uint32))

    frags_f16 = oracle.decode_k_tile_q4_0_to_mfma(
        raw_k, dtype="f16", magic_f16=True, pair_order_0213=False
    )
    got_f16 = oracle.reassemble_k_from_mfma(frags_f16, pair_order_0213=False)
    assert np.array_equal(got_f16.view(np.uint16), ref_f16.view(np.uint16))

    frags_f16_0213 = oracle.decode_k_tile_q4_0_to_mfma(
        raw_k, dtype="f16", magic_f16=True, pair_order_0213=True
    )
    got_f16_0213 = oracle.reassemble_k_from_mfma(frags_f16_0213, pair_order_0213=True)
    assert np.array_equal(got_f16_0213.view(np.uint16), ref_f16.view(np.uint16))


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_v_q4_0_token_contiguous_packing_bit_exact(head_dim: int):
    """Prove token-contiguous ``V^T`` packing is a bijection and bit-exact vs ``dequantize_row_q4_0``."""
    vmap = oracle.v_q4_0_token_contiguous_perm(head_dim=head_dim)
    assert vmap.n_blocks == head_dim // 32

    rng = np.random.default_rng(20261299 + head_dim)
    raw_v = _random_q4_blocks(rng, (16, vmap.n_blocks))
    ref_f32 = oracle.dequantize_row_q4_0(raw_v)
    ref_f16 = ref_f32.astype(np.float16)

    vq_words, vd_scales = oracle.pack_v_q4_0_token_contiguous(raw_v)
    assert vq_words.shape == (vmap.n_blocks, 16, 4)
    assert vd_scales.shape == (vmap.n_blocks, 4, 4)
    assert vq_words.nbytes + vd_scales.nbytes == raw_v.nbytes

    vt_f32 = oracle.decode_v_tile_q4_0_to_mfma(vq_words, vd_scales, dtype="f32")
    got_f32 = oracle.reassemble_v_from_mfma(vt_f32)
    assert np.array_equal(got_f32.view(np.uint32), ref_f32.view(np.uint32))

    vt_f16 = oracle.decode_v_tile_q4_0_to_mfma(
        vq_words, vd_scales, dtype="f16", magic_f16=True, pair_order_0213=False
    )
    got_f16 = oracle.reassemble_v_from_mfma(vt_f16, pair_order_0213=False)
    assert np.array_equal(got_f16.view(np.uint16), ref_f16.view(np.uint16))

    vt_f16_0213 = oracle.decode_v_tile_q4_0_to_mfma(
        vq_words, vd_scales, dtype="f16", magic_f16=True, pair_order_0213=True
    )
    got_f16_0213 = oracle.reassemble_v_from_mfma(vt_f16_0213, pair_order_0213=True)
    assert np.array_equal(got_f16_0213.view(np.uint16), ref_f16.view(np.uint16))


def test_5141da459_store_raw_q4_indexing_matches_dequantize_row_q4_0():
    """Verify ``5141da459`` ``fattn-gqa-verify.cu:535-551`` nibble loops match ``dequantize_row_q4_0``."""
    rng = np.random.default_rng(5141)
    raw = _random_q4_blocks(rng, (4, 8))  # 4 keys x 8 blocks (D=256)
    ref_f16 = oracle.dequantize_row_q4_0(raw).astype(np.float16)

    # Exact emulation of fattn-gqa-verify.cu:531-551 (9 halfwords rk[0..8], rv[0..8])
    sk = np.empty((4, 256), dtype=np.float16)
    svt = np.empty((256, 4), dtype=np.float16)
    for key in range(4):
        for b in range(8):
            rk = raw[key, b].view(np.uint16)
            d = float(rk[0:1].view(np.float16)[0])
            for g in range(4):
                for t in range(8):
                    k = 8 * (g % 2) + t
                    byte = (int(rk[1 + k // 2]) >> (8 * (k % 2))) & 0xFF
                    n = (byte & 0xF) if g < 2 else (byte >> 4)
                    sk[key, b * 32 + 8 * g + t] = np.float16(np.float32(d) * np.float32(n - 8))
            for k in range(16):
                byte = (int(rk[1 + k // 2]) >> (8 * (k % 2))) & 0xFF
                svt[b * 32 + k, key] = np.float16(np.float32(d) * np.float32((byte & 0xF) - 8))
                svt[b * 32 + k + 16, key] = np.float16(np.float32(d) * np.float32((byte >> 4) - 8))

    assert np.array_equal(sk.view(np.uint16), ref_f16.view(np.uint16))
    assert np.array_equal(svt.T.view(np.uint16), ref_f16.view(np.uint16))


def test_foscar_affine_fold_identity_matches_dequantize_row_q4_0():
    """Verify FOSCAR affine-fold exact identity in f64 and why f32 prefers pre-centering (intake-2870)."""
    rng = np.random.default_rng(2879)
    raw_k = _random_q4_blocks(rng, (16, 8))  # 16 keys x 8 blocks (D=256)
    q = rng.normal(0.0, 0.5, size=(48, 256)).astype(np.float32)

    k_ref = oracle.dequantize_row_q4_0(raw_k)
    s_ref_f64 = k_ref.astype(np.float64) @ q.astype(np.float64).T
    s_ref_f32 = k_ref @ q.T

    # 1. Exact algebraic identity in f64: d * (dot(k_raw, q') + K0) == dot(d*(c-8), q)
    # 2. Centered symmetric acc-fold in f32: d * dot(c - 8, q) (no 1024 cancellation)
    # 3. Uncentered 1024+c affine fold in f32 (demonstrates 10-bit cancellation per intake-2870)
    s_fold_f64 = np.zeros((16, 48), dtype=np.float64)
    s_sym_f32 = np.zeros((16, 48), dtype=np.float32)
    s_uncentered_f32 = np.zeros((16, 48), dtype=np.float32)
    for b in range(8):
        d32 = raw_k[:, b, :2].copy().view(np.float16).reshape(16).astype(np.float32)
        d64 = d32.astype(np.float64)
        qs = raw_k[:, b, 2:]
        c_lo = (qs & np.uint8(0x0F)).astype(np.float32)
        c_hi = (qs >> np.uint8(4)).astype(np.float32)

        q_lo = q[:, b * 32 : b * 32 + 16]
        q_hi = q[:, b * 32 + 16 : b * 32 + 32]

        # Symmetric centered acc-fold (f32)
        s_sym_f32 += d32[:, None] * ((c_lo - 8.0) @ q_lo.T + (c_hi - 8.0) @ q_hi.T)

        # Uncentered 1024+c affine fold (f64 exact vs f32 cancellation)
        q_hi_s64 = q_hi.astype(np.float64) / 16.0
        k0_64 = -(1032.0 * np.sum(q_lo.astype(np.float64), axis=-1) + 1152.0 * np.sum(q_hi_s64, axis=-1))
        grp_64 = (1024.0 + c_lo.astype(np.float64)) @ q_lo.astype(np.float64).T + (
            1024.0 + 16.0 * c_hi.astype(np.float64)
        ) @ q_hi_s64.T
        s_fold_f64 += d64[:, None] * (grp_64 + k0_64[None, :])

        q_hi_s32 = q_hi / np.float32(16.0)
        k0_32 = -(np.float32(1032.0) * np.sum(q_lo, axis=-1) + np.float32(1152.0) * np.sum(q_hi_s32, axis=-1))
        grp_32 = (np.float32(1024.0) + c_lo) @ q_lo.T + (np.float32(1024.0) + np.float32(16.0) * c_hi) @ q_hi_s32.T
        s_uncentered_f32 += d32[:, None] * (grp_32 + k0_32[None, :])

    np.testing.assert_allclose(s_fold_f64, s_ref_f64, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(s_sym_f32, s_ref_f32, rtol=1e-5, atol=1e-4)
    # Pre-centering strictly reduces f32 rounding error vs uncentered 1024+c folding
    err_sym = float(np.max(np.abs(s_sym_f32 - s_ref_f64)))
    err_unc = float(np.max(np.abs(s_uncentered_f32 - s_ref_f64)))
    assert err_sym < 1e-4 and err_unc > 10.0 * err_sym


def test_swapped_operand_p_register_bijection_and_end_to_end_attention():
    """Verify ``S^T = K @ Q^T`` -> register ``P^T`` -> ``O^T = V^T @ P^T`` at 27B shapes (R=6,12,24,42,48)."""
    assert oracle.verify_swapped_p_register_bijection()

    rng = np.random.default_rng(42)
    head_dim = 256
    n_kv = 64
    scale = float(1.0 / np.sqrt(head_dim))

    k_float = rng.normal(0.0, 0.5, size=(n_kv, head_dim)).astype(np.float32)
    v_float = rng.normal(0.0, 0.5, size=(n_kv, head_dim)).astype(np.float32)
    raw_k = oracle.quantize_row_q4_0_ref(k_float)
    raw_v = oracle.quantize_row_q4_0_ref(v_float)

    k_ref = oracle.dequantize_row_q4_0(raw_k).astype(np.float16).astype(np.float32)
    v_ref = oracle.dequantize_row_q4_0(raw_v).astype(np.float16).astype(np.float32)

    for r_rows in (6, 12, 24, 42, 48):
        q = rng.normal(0.0, 0.5, size=(r_rows, head_dim)).astype(np.float16)

        scores = (q.astype(np.float32) @ k_ref.T) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        p_f32 = np.exp(scores)
        p_norm_f16 = (p_f32 / np.sum(p_f32, axis=-1, keepdims=True)).astype(np.float16)
        o_ref = p_norm_f16.astype(np.float32) @ v_ref

        o_nat = oracle.gv_swapped_q4kv_attention_oracle(
            q, raw_k, raw_v, scale, pair_order_0213=False
        )
        o_0213 = oracle.gv_swapped_q4kv_attention_oracle(
            q, raw_k, raw_v, scale, pair_order_0213=True
        )
        np.testing.assert_allclose(o_0213, o_nat, rtol=1e-4, atol=2e-5)
        np.testing.assert_allclose(o_0213, o_ref, rtol=2e-3, atol=2e-3)


def test_longctx_premise_correction_and_lds_foscar_metrics():
    """Lock deliverable (d) ``R = 42, 3 tiles`` plus LDS, FOSCAR, and byte-floor arithmetic."""
    g_27b_nq7 = oracle.gv_tile_geometry(gqa=6, n_q=7)
    assert g_27b_nq7["R"] == 42
    assert g_27b_nq7["ntiles"] == 3
    assert g_27b_nq7["nwaves"] == 4
    assert g_27b_nq7["ot_acc_regs_if_single_wave_loops_ntiles"] == 192

    g_27b_nq8 = oracle.gv_tile_geometry(gqa=6, n_q=8)
    assert g_27b_nq8["R"] == 48
    assert g_27b_nq8["ntiles"] == 3
    assert g_27b_nq8["useful_row_fraction"] == 1.0

    smem_5141 = oracle.gv_smem_bytes_5141da459(nwaves=4, kc=32)
    assert smem_5141["sK"] == 16896
    assert smem_5141["sVt"] == 20480
    assert smem_5141["kv_f16_total"] == 37376
    assert smem_5141["sP"] == 5120
    assert smem_5141["smask"] == 2048
    assert smem_5141["total"] == 44544

    smem_q4 = oracle.gv_smem_bytes_q4_staged(kc=32)
    assert smem_q4["kv_q4_total"] == 9216
    assert smem_q4["sP"] == 0
    assert smem_q4["total"] == 11264

    f16 = oracle.foscar_folding_analysis(R=16, g=32)
    assert f16["scalar_acc_fold_affine_ops"] == pytest.approx(1.0)
    f48 = oracle.foscar_folding_analysis(R=48, g=32)
    assert f48["scalar_acc_fold_affine_ops"] == pytest.approx(3.0)
    assert f48["mfma_acc_fold_symmetric_scale_valu"] == pytest.approx(1.5)
    assert f48["mfma_per_value_scale_valu"] == pytest.approx(0.5)

    bfr = oracle.byte_floor_ratio(us_q4=367.53, us_q8=341.75)
    assert bfr == pytest.approx(2.0313, rel=1e-3)


def test_design_receipt_json_integrity_and_invariants():
    """Verify ``AK-GVFATTN-Q4KV-DESIGN.json`` schema, counts, and internal math invariants."""
    assert RECEIPT_PATH.is_file(), f"Missing receipt {RECEIPT_PATH}"
    d = json.loads(RECEIPT_PATH.read_text())

    assert d["schema"] == "epyc.ak_gvfattn_q4kv_design.v1"
    assert d["task_id"] == "AK-GVFATTN-Q4KV-DESIGN"
    assert d["gpu_or_cpu_inference_executed"] is False
    assert d["reviewed_kernel_and_row"]["kernel_commit_short"] == "5141da459"
    assert d["reviewed_kernel_and_row"]["gqa_verify_code_object_parity_5141_vs_70f0"]["diffs"] == 0

    # Part (a) invariants
    assert d["part_a_mfma_oracle"]["k_side_stock_q4_0_fit"]["dwords_per_lane_per_block"] == 1
    assert d["part_a_mfma_oracle"]["k_side_stock_q4_0_fit"]["bit_exact_magic_f16_exhaustive_pairs"]["bit_diffs"] == 0
    assert d["part_a_mfma_oracle"]["swapped_operand_p_bijection"]["verified"] is True

    # Part (b) invariants: per-value packed-f16 strictly beats every acc-fold arm at all N_tiles 1..3
    by_strat = {}
    for row in d["part_b_disassembly_counts"]["compiled_kernels"]:
        by_strat[(row["strategy"], row["N_tiles"])] = row
    for nt in (1, 2, 3):
        pv = by_strat[("per_value_packed_f16_and_or", nt)]
        assert pv["v_accvgpr_read_b32"] == 0
        assert pv["decode_fold_valu_plus_agpr_per_value"] == pytest.approx(1.625)
        for fold_strat in (
            "acc_fold_symmetric_swapped",
            "acc_fold_symmetric_unswapped",
            "acc_fold_affine_foscar_swapped",
        ):
            af = by_strat[(fold_strat, nt)]
            assert af["v_accvgpr_read_b32"] == 4 * nt
            assert pv["decode_fold_valu_plus_agpr_per_value"] < af["decode_fold_valu_plus_agpr_per_value"]
            assert pv["vgpr_total"] < af["vgpr_total"]

    # Part (c) invariants: every r4 cell byte-floor ratio matches formula
    cells = d["part_c_review_5141da459"]["byte_floor_ratio_metric"]["r4_measured_cells"]
    assert len(cells) == 9
    for cell_data in cells.values():
        expected_bfr = oracle.byte_floor_ratio(cell_data["us_q4_native"], cell_data["us_q8_OFF"])
        assert cell_data["byte_floor_ratio_vs_q8_OFF"] == pytest.approx(expected_bfr, rel=1e-4)

    # Part (d) invariants
    p_corr = d["part_d_longctx_premise_correction"]["primary_correction"]
    assert p_corr["census_n_q"] == 7
    assert p_corr["actual_R"] == 42
    assert p_corr["actual_ntiles"] == 3
    assert d["part_d_longctx_premise_correction"]["secondary_lds_sum_correction"]["actual_bytes"] == 44544
