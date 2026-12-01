"""Unit and artifact verification tests for scripts/benchmark/iq4_perm_placement_audit.py."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import iq4_perm_placement_audit as mod


# ---------------------------------------------------------------------------
# 1. Bit-exact IQ4_NL & IQ4_XS Oracle + Fail-Closed Rejection Tests
# ---------------------------------------------------------------------------

def test_kvalues_iq4nl_tables_and_hip_words() -> None:
    assert mod.KVALUES_IQ4NL == (
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113,
    )
    assert mod.KVALUES_IQ4NL_U8_SHIFTED == tuple(v + 128 for v in mod.KVALUES_IQ4NL)
    assert mod.KVALUES_IQ4NL_U32_HEX == ("bfad9881", "f6eaddcf", "26190d01", "71594535")


def test_amd_v_perm_b32_exact_semantics() -> None:
    src0 = 0x77665544  # bytes 4..7 = 44, 55, 66, 77
    src1 = 0x33221100  # bytes 0..3 = 00, 11, 22, 33
    assert mod.amd_v_perm_b32(src0, src1, 0x03020100) == 0x33221100
    assert mod.amd_v_perm_b32(src0, src1, 0x07060504) == 0x77665544
    assert mod.amd_v_perm_b32(src0, src1, 0x07020500) == 0x77225500
    assert mod.amd_v_perm_b32(src0, src1, 0x0C0D0C0C) == 0x00FF0000


def test_hip_get_int_from_table_16_exhaustive_256_bytes() -> None:
    for lo_byte in range(0, 256, 4):
        b0, b1, b2, b3 = lo_byte, lo_byte + 1, lo_byte + 2, lo_byte + 3
        q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        rx, ry = mod.hip_get_int_from_table_16(q4)
        got_even = mod.unpack_i8x4(rx)
        got_odd = mod.unpack_i8x4(ry)
        exp_even = tuple(mod.KVALUES_IQ4NL[b & 0x0F] for b in (b0, b1, b2, b3))
        exp_odd = tuple(mod.KVALUES_IQ4NL[b >> 4] for b in (b0, b1, b2, b3))
        assert got_even == exp_even
        assert got_odd == exp_odd


def test_iq4_xs_scale_formulas_agree_across_mmq_mmvq_cpu() -> None:
    for base in range(64):
        scales_u6 = [(base + 7 * ib) % 64 for ib in range(8)]
        raw = mod.pack_iq4_xs_block(0x3C00, scales_u6, bytes(128))
        (scales_h,) = struct.unpack_from("<H", raw, 2)
        scales_l = raw[4:8]
        exp = [s - 32 for s in scales_u6]
        assert mod.decode_iq4_xs_scales_mmq(scales_l, scales_h) == exp
        assert mod.decode_iq4_xs_scales_mmvq(scales_l, scales_h) == exp
        assert mod.decode_iq4_xs_scales_cpu_quants(scales_l, scales_h) == exp


def test_oracle_verification_passes_bit_exact_and_rejects_all_faults() -> None:
    res = mod.run_oracle_verification()
    assert res["oracle_frozen_pass"] is True
    assert res["iq4_nl_exhaustive"]["int8_mismatches"] == 0
    assert res["iq4_nl_exhaustive"]["max_abs_f32_err"] == 0.0
    assert res["iq4_xs_exhaustive"]["scale_reconstruction_mismatches_across_mmq_mmvq_cpu"] == 0
    assert res["iq4_xs_exhaustive"]["int8_mismatches"] == 0
    assert res["iq4_xs_exhaustive"]["max_abs_f32_err"] == 0.0
    assert res["dot_product_parity"]["total_int_mismatches"] == 0
    assert res["dot_product_parity"]["max_abs_f32_err"] == 0.0
    assert res["fail_closed_corruption_suite"]["all_faults_rejected"] is True
    assert res["fail_closed_corruption_suite"]["tests_passed"] == 7


def test_fail_closed_individual_corruptions() -> None:
    raw = mod.pack_iq4_xs_block(0x3C00, [0, 15, 16, 32, 33, 47, 48, 63], bytes(range(128)))
    _, sc_gold, q_gold, _ = mod.decode_iq4_xs_scalar_oracle(raw)

    # Nibble swap must mismatch
    assert mod.decode_iq4_xs_hip_perm(raw, swap_nibbles=True)[2] != q_gold
    # Wrong MSB mask must mismatch
    assert mod.decode_iq4_xs_hip_perm(raw, msb_mask=0x04040404)[2] != q_gold
    # Sign flip in LUT must mismatch
    bad_lut = tuple(-v if i == 15 else v for i, v in enumerate(mod.KVALUES_IQ4NL))
    assert mod.decode_iq4_xs_hip_perm(raw, table=bad_lut)[2] != q_gold
    # Scale bias omission and scales_h shift corruption must mismatch
    assert mod.decode_iq4_xs_hip_perm(raw, omit_scale_bias=True)[1] != sc_gold
    assert mod.decode_iq4_xs_hip_perm(raw, corrupt_scales_h=True)[1] != sc_gold

    # Saturation corner: u=241 (nibble 15 -> +113 + 128), q8=+127 => 2*241*127=61214 > 32767
    sat_raw = mod.pack_iq4_xs_block(0x3C00, [63] * 8, bytes([0xFF] * 128))
    exact_int, _ = mod.cpu_iqk_iq4_xs_dot_q8k(sat_raw, [127] * 256, 1.0)
    sat_int, _ = mod.cpu_iqk_iq4_xs_dot_q8k(
        sat_raw, [127] * 256, 1.0, simulate_maddubs_i16_sat_bug=True
    )
    assert exact_int != sat_int


# ---------------------------------------------------------------------------
# 2. Synthetic ISA Parsers, LDS Sizing & Wave64 Occupancy Cliff Tests
# ---------------------------------------------------------------------------

def test_mmq_dynamic_lds_bytes_and_64kb_occupancy_cliffs() -> None:
    # Unpacked int8 tile_x: 38,912 B + tile_y_padded + ids
    assert mod.compute_mmq_dynamic_lds_bytes(16)["total_lds_bytes"] == 43072
    assert mod.compute_mmq_dynamic_lds_bytes(32)["total_lds_bytes"] == 45184
    assert mod.compute_mmq_dynamic_lds_bytes(48)["total_lds_bytes"] == 47296
    assert mod.compute_mmq_dynamic_lds_bytes(64)["total_lds_bytes"] == 49408

    # Packed 4-bit tile_x saves exactly 16,384 B
    for j_tile, exp_packed in [(16, 26688), (32, 28800), (48, 30912), (64, 33024)]:
        unpacked = mod.compute_mmq_dynamic_lds_bytes(j_tile)["total_lds_bytes"]
        packed = mod.compute_mmq_dynamic_lds_bytes(j_tile, packed_4bit_tile_x=True)["total_lds_bytes"]
        assert unpacked - packed == 16384
        assert packed == exp_packed

    # J=64 packed still cannot fit 2 WGs/CU in 65,536 B
    assert 2 * 33024 > 65536

    # Occupancy cliffs on gfx90a:
    # 64 VGPR -> 8 w/s; 65 VGPR -> 7 w/s (granule 8 -> 72 VGPR -> 512 // 72 = 7)
    assert mod.gfx90a_occupancy_from_resources(64, 32, 0, 256)["effective_waves_per_simd"] == 8
    assert mod.gfx90a_occupancy_from_resources(65, 32, 0, 256)["effective_waves_per_simd"] == 7
    # MMQ J=16 fb=0 unpacked (43,072 B, 92 VGPR, 512 threads) -> LDS-capped 2 w/s
    occ_j16_cur = mod.gfx90a_occupancy_from_resources(92, 68, 43072, 512)
    assert occ_j16_cur["effective_waves_per_simd"] == 2
    assert occ_j16_cur["occupancy_limiter"] == "lds_64kb"
    # MMQ J=16 fb=0 packed 4b (26,688 B, 104 VGPR, 512 threads) -> lifts to 4 w/s (2 WGs/CU)
    occ_j16_p4 = mod.gfx90a_occupancy_from_resources(104, 68, 26688, 512)
    assert occ_j16_p4["effective_waves_per_simd"] == 4
    assert occ_j16_p4["workgroups_per_cu"] == 2
    # MMQ J=16 fb=1 packed 4b (26,688 B, 132 VGPR > 128 cliff, 512 threads) -> stuck at 1 WG/CU = 2 w/s!
    occ_j16_fb1 = mod.gfx90a_occupancy_from_resources(132, 72, 26688, 512)
    assert occ_j16_fb1["effective_waves_per_simd"] == 2
    assert occ_j16_fb1["workgroups_per_cu"] == 1


def test_amdgpu_disassembly_parser_and_mmq_three_phase_split() -> None:
    synthetic_disasm = """\
00000000000a1000 <_ZL9mul_mat_qIL9ggml_type23ELi16ELb0EE>:
\ts_mov_b32 s16, 0xf6eaddcf // 0000000a1000: BE9000FF F6EADDCF
\tv_mov_b32_e32 v24, 0xbfad9881 // 0000000a1008: 7E3002FF BFAD9881
\ts_mov_b32 s17, 0x71594535 // 0000000a1010: BE9100FF 71594535
\tv_mov_b32_e32 v25, 0x26190d01 // 0000000a1018: 7E3202FF 26190D01
\tglobal_load_dword v10, v[0:1], off // 0000000a1020: DC508000 0A7F0000
\ts_waitcnt vmcnt(0) // 0000000a1028: BF8C0F70
\tv_and_b32_e32 v11, 0x7070707, v10 // 0000000a102C: 261614FF 07070707
\tv_perm_b32 v12, s16, v24, v11 // 0000000a1034: D1ED000C 042E3010
\tds_write_b32 v2, v12 // 0000000a103C: D8340000 00000C02
\ts_barrier // 0000000a1044: BF8A0000
\tds_read_b32 v13, v2 // 0000000a1048: D8D80000 0D000002
\tv_mfma_i32_16x16x16i8 a[0:3], v13, v14, a[0:3] // 0000000a1050: D3960000 04031D0D
\ts_barrier // 0000000a1058: BF8A0000
\tbuffer_load_dword v22, off, s[68:71], 0 offset:4 // 0000000a105C: E0500004 80111600
\ts_cbranch_scc1 65520 // 0000000a1064: BF85FFF0 <_ZL9mul_mat_qIL9ggml_type23ELi16ELb0EE+0x20>
"""
    funcs = mod.parse_amdgpu_disassembly_functions(synthetic_disasm)
    insts = funcs["_ZL9mul_mat_qIL9ggml_type23ELi16ELb0EE"]
    whole = mod.count_amdgpu_ops(insts)
    assert whole["lut_imm_materializations"] == 4
    assert whole["v_perm_b32"] == 1
    assert whole["v_mfma"] == 1
    assert whole["scratch_spill_ops"] == 1

    hl = mod.extract_hot_loop(insts, is_mmq=True)
    assert hl["found"] is True
    split = hl["mmq_phase_split"]
    assert split["load_tiles_and_y0_phase"]["v_perm_b32"] == 1
    assert split["load_tiles_and_y0_phase"]["v_mfma"] == 0
    assert split["vec_dot_mfma_and_y1_phase"]["v_mfma"] == 1
    assert split["vec_dot_mfma_and_y1_phase"]["scratch_spill_ops"] == 0
    assert split["post_vec_dot_loop_tail_phase"]["scratch_spill_ops"] == 1


def test_x86_disassembly_parser_handles_vex_prefix_and_counts() -> None:
    synthetic_x86 = """\
  294754:\tvpshufb %ymm12,%ymm2,%ymm12
  2947d9:\t{vex} vpdpbusd -0x40(%rsi),%ymm10,%ymm15
  1c3937:\tvpermt2q %zmm1,%zmm14,%zmm6
  1c3a18:\tvpmulld %zmm0,%zmm11,%zmm11
  ee3520:\tvmovdqa32 %zmm7,0x500(%rsp)
  ee2cdc:\tvpsignb %ymm3,%ymm3,%ymm4
"""
    c = mod.parse_x86_disassembly_counts(synthetic_x86)
    assert c["vpshufb"] == 1
    assert c["vpdpbusd"] == 1
    assert c["vpermt2q"] == 1
    assert c["vpmulld"] == 1
    assert c["vpsignb"] == 1
    assert c["zmm_insts"] == 3
    assert c["ymm_insts"] == 3
    assert c["rsp_stack_mem_ops"] == 1


# ---------------------------------------------------------------------------
# 3. JSON Hygiene Guard Tests
# ---------------------------------------------------------------------------

def test_json_hygiene_rejects_tmp_and_large_integers() -> None:
    assert mod.check_json_hygiene({"ok": 1234567890, "path": "/mnt/raid0/llm/kernels/x"}) == []
    assert len(mod.check_json_hygiene({"bad_tmp": "/tmp/leak.json"})) == 1
    assert len(mod.check_json_hygiene({"bad_raid_tmp": "/mnt/raid0/llm/tmp/leak.json"})) == 1
    assert len(mod.check_json_hygiene({"bad_int": 10**11})) == 1
    assert len(mod.check_json_hygiene({"bad_nan": float("nan")})) == 1
    with pytest.raises(ValueError):
        mod.dump_hygienic_json({"bad_tmp": "/mnt/raid0/llm/tmp/foo"})
    with pytest.raises(ValueError):
        mod.dump_hygienic_json({"bad_int": 15063465216})


# ---------------------------------------------------------------------------
# 4. Real Emitted Artifact & C27 Binary Consistency Verification (Read-Only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not mod.DEFAULT_OUT_JSON.exists(),
    reason="IQ4-PERM-PLACEMENT.json not generated yet",
)
def test_emitted_iq4_perm_placement_artifact_integrity() -> None:
    raw_text = mod.DEFAULT_OUT_JSON.read_text(encoding="utf-8")
    assert "/tmp/" not in raw_text
    doc = json.loads(raw_text)
    assert mod.check_json_hygiene(doc) == []

    assert doc["task_id"] == "IQ4-PERM-PLACEMENT"
    assert doc["gpu_or_cpu_inference_executed"] is False
    assert doc["oracle_verification"]["oracle_frozen_pass"] is True
    assert doc["disposition"]["verdict"] == "KEEP_CURRENT"
    assert doc["disposition"]["move_iq4_decode_placement"] is False
    assert doc["disposition"]["extend_to_exl3"] is False

    mmq = doc["gpu_gfx90a_audit"]["mmq_inventory"]
    mmvq = doc["gpu_gfx90a_audit"]["mmvq_inventory"]
    assert mmq["count"] == 14
    assert mmvq["count"] == 31
    assert mmq["summary"]["all_kernels_use_in_register_lut"] is True
    assert mmq["summary"]["hot_loop_v_perm_b32_per_k_tile"] == [48]
    assert mmq["summary"]["effective_waves_per_simd_all_configs"] == [2]
    assert mmvq["summary"]["all_kernels_use_in_register_lut"] is True
    assert mmvq["summary"]["all_kernels_zero_mfma"] is True
    assert mmvq["summary"]["all_kernels_zero_spills"] is True
    assert mmvq["summary"]["served_decode_wpr_and_moe_occ_waves_per_simd"] == [8]

    # Verify every MMQ kernel has 0 spills inside the vec_dot MFMA phase
    for k in mmq["kernels"]:
        split = k["isa_hot_loop"]["mmq_phase_split"]
        assert split["vec_dot_mfma_and_y1_phase"]["scratch_spill_ops"] == 0
        assert split["load_tiles_and_y0_phase"]["v_perm_b32"] == 48
        assert split["vec_dot_mfma_and_y1_phase"]["v_perm_b32"] == 0

    cpu_kernels = {k["label"]: k for k in doc["cpu_zen5_analogue_audit"]["kernels"]}
    assert len(cpu_kernels) == 10
    assert all(k["found"] is True for k in cpu_kernels.values())
    assert cpu_kernels["IQ4_XS_iqk_avx512_ny1"]["isa"]["vpdpbusd"] == 4
    assert cpu_kernels["IQ4_XS_iqk_avx512_ny4"]["isa"]["vpdpbusd"] == 16
    assert cpu_kernels["IQ4_XS_iqk_avx512_ny8"]["isa"]["vpdpbusd"] == 32
    assert cpu_kernels["IQ4_XS_iqk_avx512_ny8"]["isa"]["vpsignb"] == 0
    assert cpu_kernels["IQ4_NL_repack_8x8_gemm"]["isa"]["vpdpbusd"] == 128
    assert cpu_kernels["IQ4_NL_repack_8x8_gemm"]["isa"]["vpsignb"] == 96
    assert cpu_kernels["IQ4_NL_iqk_q82h_ny8"]["isa"]["vpdpbusd"] == 32
    assert cpu_kernels["IQ4_NL_iqk_q82h_ny8"]["isa"]["vpsignb"] == 0
