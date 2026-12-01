"""Unit tests for AK-MMQ-SK2-CENSUS and AK-SHORT-ROW-CENSUS (zero inference, zero compiles)."""
from __future__ import annotations

import json
import re

import pytest

from . import ak_mmq_sk2_and_short_row_census as mod


def test_assert_json_clean_enforces_no_tmp_and_no_large_ints():
    mod.assert_json_clean(
        {
            "ok": True,
            "count": 104,
            "neg_ok": -(10**11 - 1),
            "path": "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/x.json",
        }
    )
    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_json_clean({"bad": "/tmp/scratch.json"})
    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_json_clean({"bad_nested": "/mnt/raid0/llm/tmp/still_forbidden.json"})
    with pytest.raises(ValueError, match="10\\^11"):
        mod.assert_json_clean({"bad_ns": 10**11})
    with pytest.raises(ValueError, match="10\\^11"):
        mod.assert_json_clean({"bad_neg": -(10**11)})


def test_cdna_j_selection_fallback_and_non_fallback():
    # rows % 128 == 0 -> fallback=False, J in {16, 32, 48, 64}
    assert mod.cdna_select_j(17408, 16) == (16, False, 1)
    assert mod.cdna_select_j(17408, 17) == (32, False, 1)
    assert mod.cdna_select_j(17408, 36) == (48, False, 1)
    assert mod.cdna_select_j(17408, 64) == (64, False, 1)
    # mmq.cu picks smallest J minimizing ntx: n=65..96 hits ntx=2 at J=48; n=97..128 needs J=64
    assert mod.cdna_select_j(17408, 65) == (48, False, 2)
    assert mod.cdna_select_j(17408, 96) == (48, False, 2)
    assert mod.cdna_select_j(17408, 97) == (64, False, 2)
    assert mod.cdna_select_j(17408, 128) == (64, False, 2)
    assert mod.cdna_select_j(17408, 256) == (64, False, 4)
    assert mod.cdna_select_j(17408, 512) == (64, False, 8)

    # rows % 128 != 0 (e.g. 27B ssm_alpha 48x5120 or A3B ssm_alpha 32x2048) -> fallback=True, J in {16, 32, 64} (no 48!)
    assert mod.cdna_select_j(48, 36) == (64, True, 1)
    assert mod.cdna_select_j(32, 36) == (64, True, 1)
    assert mod.cdna_select_j(48, 65) == (64, True, 2)
    assert mod.cdna_select_j(48, 16) == (16, True, 1)


def test_dive_k1_dense_27b_tile_arithmetic_exact_match():
    expected_m36 = {
        (17408, 5120): (136, 20, 2720, False, False),
        (5120, 17408): (40, 68, 2720, False, False),
        (12288, 5120): (96, 20, 1920, True, False),   # 96/104 = 92% >= 90% -> force_tiling fires
        (6144, 5120): (48, 20, 960, False, False),
        (1024, 5120): (8, 20, 160, False, False),
    }
    for (rows, k), (ntiles, k_chunks, nwork, ft, skcap) in expected_m36.items():
        c = mod.compute_mmq_tile_cell("Q8_0", rows, k, 36, 0, is_mul_mat_id=False)
        assert c["J_best"] == 48
        assert c["ntx"] == 1
        assert c["ntiles"] == ntiles
        assert c["k_chunks"] == k_chunks
        assert c["nwork"] == nwork
        assert c["force_tiling_fires"] is ft
        assert c["sk_cap_changes_grid"] is skcap
        assert c["route_default"] == "MMQ"
        assert c["pr32921_geometry_precondition_met"] is False
        assert c["pr32921_fires_on_cdna2"] is False

    # ub256/ub512 Q8_0 go to rocBLAS on CDNA2
    c256 = mod.compute_mmq_tile_cell("Q8_0", 17408, 5120, 256, 0)
    assert c256["ntiles"] == 544 and c256["ntx"] == 4
    assert c256["route_default"] == "rocBLAS"
    assert c256["reaches_mmq_default"] is False

    # GGUF-discovered 27B ssm_alpha/beta (48x5120) triggers fallback=True and SK_CAP (nwork=20 < 104)
    c_ssm = mod.compute_mmq_tile_cell("Q8_0", 48, 5120, 36, 0)
    assert c_ssm["fallback"] is True
    assert c_ssm["J_best"] == 64
    assert c_ssm["ntiles"] == 1
    assert c_ssm["nwork"] == 20
    assert c_ssm["sk_cap_changes_grid"] is True
    assert c_ssm["sk_cap_blocks"] == 20


def test_a3b_mul_mat_id_and_routing_cutovers():
    # SPLIT16 default-ON: n=16 routes to MMVQ_MMID_SPLIT16; n=17 enters MMQ_MMID
    c16 = mod.compute_mmq_tile_cell("Q8_0", 512, 2048, 16, 256, is_mul_mat_id=True, expert_used=8)
    assert c16["route_default"] == "MMVQ_MMID_SPLIT16"
    assert c16["route_if_split16_off"] == "MMQ_MMID"
    assert c16["ntiles"] == 1024
    assert c16["nwork"] == 8192
    assert c16["force_tiling_fires"] is True
    assert c16["sk_cap_changes_grid"] is False

    c64 = mod.compute_mmq_tile_cell("Q8_0", 512, 2048, 64, 256, is_mul_mat_id=True, expert_used=8)
    assert c64["route_default"] == "MMQ_MMID"
    assert c64["ntx"] == 1
    assert c64["ntiles"] == 1024
    assert c64["last_wave_eff_pct"] == 98
    assert c64["force_tiling_fires"] is True

    c512 = mod.compute_mmq_tile_cell("Q8_0", 512, 2048, 512, 256, is_mul_mat_id=True, expert_used=8)
    assert c512["route_default"] == "MMQ_MMID"
    assert c512["ntx"] == 8
    assert c512["ntiles"] == 8192
    assert c512["expected_live_cols_per_expert"] == 16.0
    assert c512["uniform_live_col_tiles_per_expert"] == 1

    # C27 IQ3_S MMID cap raised 4 (C21) -> 8/16 (C27)
    assert mod.cdna2_route("IQ3_S", 640, 2560, 8, 512, is_mul_mat_id=True, tree_era="C21") == "MMQ_MMID"
    assert mod.cdna2_route("IQ3_S", 640, 2560, 8, 512, is_mul_mat_id=True, tree_era="C27") == "MMVQ_MMID"
    assert mod.cdna2_route("IQ3_S", 640, 2560, 16, 512, is_mul_mat_id=True, tree_era="C27") == "MMVQ_MMID_SPLIT16"

    # Dense Q4_K vs Q6_K cutovers
    assert mod.cdna2_route("Q4_K", 17408, 5120, 4) == "MMVQ"
    assert mod.cdna2_route("Q4_K", 17408, 5120, 5) == "MMQ"
    assert mod.cdna2_route("Q4_K", 17408, 5120, 256) == "MMQ"
    assert mod.cdna2_route("Q4_K", 17408, 5120, 257) == "rocBLAS"
    assert mod.cdna2_route("Q6_K", 5120, 17408, 128) == "MMQ"
    assert mod.cdna2_route("Q6_K", 5120, 17408, 129) == "rocBLAS"

    # C27 I8PC + Q8_MF=6 -> Q8PC_M32 handles 17..32, M=36 still hits MMQ
    assert mod.cdna2_route("Q8_0", 17408, 5120, 16, i8pc_q8mf6_enabled=True, tree_era="C27") == "Q8_MF6_I8PC_INPLACE"
    assert mod.cdna2_route("Q8_0", 17408, 5120, 32, i8pc_q8mf6_enabled=True, tree_era="C27") == "Q8PC_M32_INPLACE"
    assert mod.cdna2_route("Q8_0", 17408, 5120, 36, i8pc_q8mf6_enabled=True, tree_era="C27") == "MMQ"


def test_wave64_small_k_thresholds_and_c27_overrides():
    # A3B routed Q8_0 K=2048 is exact fit (64 == 64 blocks) on wave64
    ev_a3b_exp = mod.evaluate_mmvq_small_k("Q8_0", 2048, 512, has_ids=True, has_fusion=True, tree_era="C27")
    assert ev_a3b_exp["exact_fit_blocks"] == 64
    assert ev_a3b_exp["exact_fit_K"] == 2048
    assert ev_a3b_exp["at_exact_fit_boundary"] is True
    assert ev_a3b_exp["lane_utilization_at_rpb1"] == 1.0
    assert ev_a3b_exp["effective_small_k_stock"] is False
    assert ev_a3b_exp["effective_small_k_inclusive"] is True
    assert ev_a3b_exp["newly_admitted_by_inclusive_cutoff"] is True

    # A3B shared Q8_0 K=2048 dense -> already forced small_k via CDNA2 4-row override
    ev_a3b_sh = mod.evaluate_mmvq_small_k("Q8_0", 2048, 512, has_ids=False, has_fusion=True, tree_era="C27")
    assert ev_a3b_sh["forced_cdna2_q8_four_row"] is True
    assert ev_a3b_sh["effective_small_k_stock"] is True
    assert ev_a3b_sh["newly_admitted_by_inclusive_cutoff"] is False

    # Q38FN IQ3_S K=2560: blocked by iq_slow_other when fused AND intercepted by C27 lowquant_wpr
    ev_q38 = mod.evaluate_mmvq_small_k("IQ3_S", 2560, 640, has_ids=True, has_fusion=True, tree_era="C27")
    assert ev_q38["exact_fit_K"] == 4096
    assert ev_q38["blocked_by_iq_slow_other"] is True
    assert ev_q38["intercepted_by_c27_lowquant_wpr"] is True
    assert ev_q38["effective_small_k_stock"] is False
    assert ev_q38["effective_small_k_inclusive"] is False

    # DS41 MXFP4 K=5120: C21 exact_fit_K=2048, C27 vdr=4 raises exact_fit_K=4096, K=5120 still > 4096
    ev_ds_c21 = mod.evaluate_mmvq_small_k("MXFP4", 5120, 2304, has_ids=True, has_fusion=True, tree_era="C21")
    ev_ds_c27 = mod.evaluate_mmvq_small_k("MXFP4", 5120, 2304, has_ids=True, has_fusion=True, tree_era="C27")
    assert ev_ds_c21["exact_fit_K"] == 2048
    assert ev_ds_c27["exact_fit_K"] == 4096
    assert ev_ds_c27["intercepted_by_c27_lowquant_wpr"] is True
    assert ev_ds_c27["effective_small_k_inclusive"] is False


def test_wave64_odd_expert_tail_analysis():
    # Pre-fa221af5d odd-M=33 on Q8_0 small_k raced next slot; fa221af5d fixes store bound
    bad = mod.analyze_wave64_odd_tail("Q8_0", 2048, 33, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=False)
    assert bad["pre_fa221af5d_cross_slot_race_or_oob"] is True
    assert bad["store_bound_safe_with_fa221af5d"] is False

    fixed = mod.analyze_wave64_odd_tail("Q8_0", 2048, 33, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=True)
    assert fixed["rows_per_cuda_block"] == 4
    assert fixed["result_lane_wave64"] == 63
    assert fixed["tail_cta_valid_rows"] == 1
    assert fixed["tail_overread_rows"] == 3
    assert fixed["tail_overread_bytes_per_weight_tensor"] == 3 * 64 * 34
    assert fixed["tail_overread_bytes_fused_gate_plus_up"] == 2 * 3 * 64 * 34
    assert fixed["store_bound_safe_with_fa221af5d"] is True
    assert fixed["unbounded_last_expert_weight_overread"] is True

    # Non-small_k (rpb=1) has ZERO overread even on odd M=513
    rpb1 = mod.analyze_wave64_odd_tail("Q8_0", 2048, 513, has_ids=True, small_k=False)
    assert rpb1["rows_per_cuda_block"] == 1
    assert rpb1["tail_overread_rows"] == 0
    assert rpb1["unbounded_last_expert_weight_overread"] is False

    # Served M=512 is a multiple of 4 -> 0 tail overread
    served = mod.analyze_wave64_odd_tail("Q8_0", 2048, 512, has_ids=True, small_k=True)
    assert served["is_multiple_of_rpb"] is True
    assert served["tail_overread_rows"] == 0

    # Q4_K halfwave_rows clamps row_i in-bounds (no weight overread)
    q4k_odd = mod.analyze_wave64_odd_tail("Q4_K", 1536, 127, has_ids=True, small_k=True)
    assert q4k_odd["halfwave_rows"] is True
    assert q4k_odd["result_lane_wave64"] == 31
    assert q4k_odd["unbounded_last_expert_weight_overread"] is False


def test_generated_durable_json_receipts_schema_and_hygiene():
    assert mod.DEFAULT_SK2_OUTPUT.exists(), "AK-MMQ-SK2-CENSUS.json missing"
    assert mod.DEFAULT_SHORT_ROW_OUTPUT.exists(), "AK-SHORT-ROW-CENSUS.json missing"

    sk2_raw = mod.DEFAULT_SK2_OUTPUT.read_text(encoding="utf-8")
    sr_raw = mod.DEFAULT_SHORT_ROW_OUTPUT.read_text(encoding="utf-8")
    sk2 = json.loads(sk2_raw)
    sr = json.loads(sr_raw)

    # Hygiene: strict zero '/tmp/' and zero raw ints >= 10^11
    mod.assert_json_clean(sk2)
    mod.assert_json_clean(sr)
    for raw in (sk2_raw, sr_raw):
        assert "/tmp/" not in raw
        for m in re.finditer(r"(?<![0-9a-fA-F\"])(-?\d{12,})(?![0-9a-fA-F\"])", raw):
            assert abs(int(m.group(1))) < mod.LARGE_INT_LIMIT

    # Task 1 receipt checks
    assert sk2["schema"] == mod.SK2_SCHEMA
    assert sk2["zero_inference"] is True
    assert sk2["zero_compiles"] is True
    assert sk2["disposition"]["ak_mmq_sk2_verdict"] == "CLOSE"
    assert sk2["disposition"]["ak_mmq_sk2_census_verdict"] == "CLOSE"
    assert sk2["source_citations"]["commits"]["c21_baseline"].startswith("98ff8a4")
    assert sk2["source_citations"]["commits"]["c27_unified_candidate"].startswith("a57f61826")
    assert set(sk2["census_families"].keys()) == {
        "dense_27b_q8_0",
        "a3b_q8_0_mul_mat_id_and_shared",
        "q4_k_q6_k_families",
    }
    # Verify A3B GGUF header confirmed shared experts 512x2048 and 2048x512
    a3b_tensors = {
        (t["role"], t["quant_type"], tuple(t["dims"]))
        for t in sk2["gguf_header_verification"]["Qwen3.6-35B-A3B-MTP-Q8_0"]["matrix_tensor_groups"]
    }
    assert ("blk.N.ffn_gate_exps.weight", "Q8_0", (2048, 512, 256)) in a3b_tensors
    assert ("blk.N.ffn_down_exps.weight", "Q8_0", (512, 2048, 256)) in a3b_tensors
    assert ("blk.N.ffn_gate_shexp.weight", "Q8_0", (2048, 512)) in a3b_tensors
    assert ("blk.N.ffn_down_shexp.weight", "Q8_0", (512, 2048)) in a3b_tensors

    # Task 2 receipt checks
    assert sr["schema"] == mod.SHORT_ROW_SCHEMA
    assert sr["zero_inference"] is True
    assert sr["zero_compiles"] is True
    assert sr["overall_disposition"]["verdict"] == "CLOSE"
    assert sr["overall_disposition"]["gpu_timing_warranted"] is False

    # Every acceptance field present on every record; unresolved_reason required when eligible_calls is None
    required_keys = {"quant_type", "K", "output_rows", "fused", "ncols", "eligible_calls"}
    assert len(sr["records"]) >= 50
    for rec in sr["records"]:
        assert required_keys.issubset(rec.keys())
        if rec["eligible_calls"] is None:
            assert isinstance(rec["unresolved_reason"], str) and len(rec["unresolved_reason"]) > 20

    # All 5 roles present with CLOSE disposition and full width coverage 1..32 + prefill
    expected_roles = {
        "Qwen3.8-27B-Q8_0",
        "Qwen3.6-35B-A3B-MTP-Q8_0",
        "Qwen3.8-Flash-Next-UD-IQ4_XS",
        "DeepSeek-V4.1-Flash-1017-MXFP4",
        "Inkling-2-Mini-GSQ-RCO-IQ3_S",
    }
    assert set(sr["role_dispositions"].keys()) == expected_roles
    assert all(v["disposition"] == "CLOSE" for v in sr["role_dispositions"].values())
    assert set(sr["model_width_matrix"].keys()) == expected_roles
    for model_name, width_map in sr["model_width_matrix"].items():
        for w in ("1", "2", "3", "4", "5..8", "9..16", "17..32", "prefill (>32)"):
            assert w in width_map, f"Missing width {w} for {model_name}"

    # Verify Inkling-2-Mini combined ffn_gate_up_exps confirmed from GGUF
    ink_roles = {
        t["role"]
        for t in sr["gguf_header_verification"]["Inkling-2-Mini-GSQ-RCO-IQ3_S"]["matrix_tensor_groups"]
    }
    assert "blk.N.ffn_gate_up_exps.weight" in ink_roles
    assert "blk.N.ffn_gate_exps.weight" not in ink_roles
