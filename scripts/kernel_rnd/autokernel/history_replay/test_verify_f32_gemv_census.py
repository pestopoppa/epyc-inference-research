"""Tests for VERIFY-F32-GEMV-CENSUS offline replay & durable receipt."""
from __future__ import annotations

import json
import re

import pytest

from scripts.kernel_rnd.autokernel.history_replay import verify_f32_gemv_census as mod

RECEIPT_PATH = mod.DEFAULT_OUTPUT


def test_receipt_exists_and_clean_json():
    assert RECEIPT_PATH.is_file(), f"Missing durable receipt: {RECEIPT_PATH}"
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw)
    mod._assert_json_clean(payload)
    # Zero ephemeral /tmp/ paths (RAID0 /mnt/raid0/llm/tmp/ is persistent archive, not /tmp/).
    assert not re.search(r'(?<![a-zA-Z0-9_/-])/tmp/', raw)
    # Zero raw integer literals >= 10^11 anywhere in JSON.
    for match in re.finditer(r'(?<!["\w.-])(-?\d+)(?!["\w.])', raw):
        assert abs(int(match.group(1))) < 10**11, f"large int literal: {match.group(0)}"


def test_policy_compliance_no_adreno_or_opencl_cutoff():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    pol = payload["policy_compliance"]
    assert pol["adreno_subgroups_imported"] is False
    assert pol["opencl_m_le_512_or_256wg_threshold_imported"] is False
    assert pol["width_1_preserved"] is True
    assert pol["wide_m_preserved"] is True
    assert pol["train_test_split_by_request"] is True


def test_gguf_inventory_zero_wide_m_f32_and_zero_27b_f32():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    inv = payload["gguf_weight_inventory"]
    assert inv["Qwen3.8-27B-Q8_0"]["total_f32_matmul_weight_tensors"] == 0
    assert inv["Qwen3.8-27B-DFlash2-Q8_0"]["total_f32_matmul_weight_tensors"] == 0
    assert inv["Qwen3.6-35B-A3B-MTP-Q8_0"]["total_f32_matmul_weight_tensors"] == 80
    assert inv["Qwen3.8-Flash-Next-UD-IQ4_XS"]["total_f32_matmul_weight_tensors"] == 264
    for model, info in inv.items():
        assert info["wide_m_gt_512_f32_matmul_weights"] == 0, model
        assert info["wide_m_gt_512_non_f32_matmul_weights"] > 0, model


def test_dense_27b_train_test_split_zero_f32():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    dense = payload["gpu_dense_27b"]
    assert dense["disposition"] == "STOP_ZERO_ELIGIBLE"
    train = dense["splits"]["train_request_1"]
    test = dense["splits"]["test_holdout_request_2"]
    assert train["all_matmul_dispatches"] > 30000
    assert test["all_matmul_dispatches"] > 30000
    assert train["f32_eligible_dispatches"] == 0
    assert test["f32_eligible_dispatches"] == 0
    assert train["f32_eligible_pct_of_decode"] == 0.0
    assert test["f32_eligible_pct_of_decode"] == 0.0


def test_gpu_moe_a3b_surviving_bounds_below_gpu_floor():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    a3b = payload["gpu_moe_a3b"]
    r0 = a3b["c21_c26_incumbent_windows"]["r0_train_rep0"]
    r1 = a3b["c21_c26_incumbent_windows"]["r1_test_rep1"]
    assert r0["m256_recoverable_ub_pct_of_predicted"] < mod.GPU_FLOOR_PCT
    assert r1["m256_recoverable_ub_pct_of_predicted"] < mod.GPU_FLOOR_PCT
    # Verify width 1 preserved in trace rows.
    widths = {row["verify_width_N"] for row in r0["f32_rows"]}
    assert 1 in widths and 4 in widths
    # Verify incumbent GEMV vs tiled GEMM comparison covers N=9..16 chunked wins.
    rows = a3b["incumbent_gemv_vs_tiled_gemm_m256_k2048"]["widths_n1_to_16"]
    n12 = next(r for r in rows if r["verify_width_N"] == 12)
    assert n12["off_route_c19"] == "MMF"
    assert n12["c8_route_c20_c26"] == "MMVF_CHUNK"
    assert n12["speedup_c8_over_off"] > 2.0


def test_cpu_c26_symbol_proof_and_windows():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    cpu = payload["cpu_moe_a3b_and_q38fn"]
    proof = cpu["c26_blocked_gemv_vs_tinyblas_gemm"]["c26_binary_proof"]
    assert proof["source_has_avx512_f32_multicol_gemv"] is True
    assert proof["symbol_present_in_c26_binary"] is True
    assert len(proof["compiled_libs_checked"]) >= 1
    assert any(
        lib["contains_ggml_cpu_try_mul_mat_float_avx512"]
        for lib in proof["compiled_libs_checked"]
    )
    windows = cpu["windows"]
    assert "a3b_24t_width1_control" in windows
    assert "q38fn_24t_width1_control_d1k" in windows
    assert "q38fn_24t_train_d1k_mtp" in windows
    assert "q38fn_24t_test_d32k_mtp" in windows


def test_assert_json_clean_rejects_large_int_and_ephemeral_tmp():
    with pytest.raises(ValueError):
        mod._assert_json_clean({"bad_ns": 10**11})
    with pytest.raises(ValueError):
        mod._assert_json_clean({"bad_path": "/tmp/ephemeral.json"})
    mod._assert_json_clean({"ok_path": "/mnt/raid0/llm/tmp/persistent.json", "ok_int": 999999})
