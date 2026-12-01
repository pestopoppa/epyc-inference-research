"""Unit and artifact verification tests for scripts/benchmark/quant_scale_rebase_witness.py."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import quant_scale_rebase_witness as mod

ARTIFACT_PATH = REPO_ROOT / "data" / "c26-campaign-20261130" / "QUANT-SCALE-REBASE-WITNESS.json"


# ---------------------------------------------------------------------------
# 1. Bit-Exact NVFP4, OCP FP8 E4M3, and Q8_0 Primitive Tests
# ---------------------------------------------------------------------------


def test_ue4m3_decode_and_encode_exact_boundaries() -> None:
    assert float(mod.ggml_ue4m3_to_fp32(0x00)) == 0.0
    assert float(mod.ggml_ue4m3_to_fp32(0x7F)) == 0.0
    # Smallest subnormal: man=1, exp=0 => 2^-9 * 0.5 = 2^-10
    assert float(mod.ggml_ue4m3_to_fp32(0x01)) == math.ldexp(1.0, -10)
    # 1.0 in E4M3 (exp=7, man=0 -> 0x38) returns 0.5f per kvalues_fp4 doubled convention
    assert float(mod.ggml_ue4m3_to_fp32(0x38)) == 0.5
    # Max finite UE4M3 (0x7E -> exp=14, man=6 -> 1.75 * 2^7 = 224? Wait: exp=15,man=6 -> 1.75*2^8 = 448 -> *0.5 = 224)
    assert float(mod.ggml_ue4m3_to_fp32(0x7E)) == 224.0
    # Encode edge cases
    assert mod.ggml_fp32_to_ue4m3(0.0) == 0
    assert mod.ggml_fp32_to_ue4m3(-5.0) == 0
    assert mod.ggml_fp32_to_ue4m3(1000.0) == 0x7E
    assert mod.ggml_fp32_to_ue4m3(1.0) == 0x38


def test_nvfp4_quant_dequant_and_q8_vecdot_parity() -> None:
    rng = np.random.default_rng(20261130)
    w = rng.uniform(-2.0, 2.0, size=(128,)).astype(np.float32)
    x = rng.uniform(-1.5, 1.5, size=(128,)).astype(np.float32)

    raw = mod.quantize_row_nvfp4(w)
    assert len(raw) == 2 * mod.NVFP4_BLOCK_BYTES
    deq = mod.dequantize_row_nvfp4(raw, 128)
    assert deq.shape == (128,)
    assert np.all(np.isfinite(deq))

    ref_dot = float(np.dot(deq.astype(np.float64), x.astype(np.float64)))
    q8_d, q8_qs = mod.quantize_row_q8_0(x)
    q8_dot = float(mod.vec_dot_nvfp4_q8_0(raw, q8_d, q8_qs, 128))
    assert abs(q8_dot - ref_dot) < 0.08 * max(1.0, abs(ref_dot))

    with pytest.raises(ValueError):
        mod.quantize_row_nvfp4(np.zeros(63, dtype=np.float32))


def test_ocp_fp8_e4m3_exact_codetable_and_roundtrip() -> None:
    assert float(mod.ggml_e4m3_to_fp32(0x00)) == 0.0
    assert math.copysign(1.0, float(mod.ggml_e4m3_to_fp32(0x80))) == -1.0
    assert math.isnan(float(mod.ggml_e4m3_to_fp32(0x7F)))
    assert math.isnan(float(mod.ggml_e4m3_to_fp32(0xFF)))
    assert float(mod.ggml_e4m3_to_fp32(0x7E)) == 448.0
    assert float(mod.ggml_e4m3_to_fp32(0xFE)) == -448.0
    assert float(mod.ggml_e4m3_to_fp32(0x01)) == math.ldexp(1.0, -9)

    vals = np.array([-600.0, -448.0, -1.5, 0.0, 0.25, 3.5, 448.0, 900.0], dtype=np.float32)
    raw = mod.quantize_row_f8_e4m3(vals)
    assert len(raw) == vals.size
    assert 0x7F not in raw and 0xFF not in raw
    deq = mod.dequantize_row_f8_e4m3(raw, vals.size)
    assert np.all(np.isfinite(deq))
    assert float(deq[0]) == -448.0
    assert float(deq[-1]) == 448.0
    assert float(deq[2]) == -1.5
    assert float(deq[5]) == 3.5


# ---------------------------------------------------------------------------
# 2. Scale Contract Validator Tests (All 4 Scale Ranks + Negative Controls)
# ---------------------------------------------------------------------------


def test_dense_contract_accepts_scalar_and_channel_and_rejects_bad_cases() -> None:
    w = mod.TensorSpec("w", "NVFP4", (64, 6, 1, 1), (6, 64))
    x = mod.TensorSpec("x", "F32", (64, 3, 1, 1), (3, 64))

    # Positive scalar & channel
    s_scalar = mod.TensorSpec("s", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    res_s = mod.validate_mul_mat_ext_contract(w, x, s_scalar, np.array([1.25], dtype=np.float32))
    assert res_s["accepted"] is True and res_s["resolved_scale_rank"] == "scalar"

    s_chan = mod.TensorSpec("s", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    res_c = mod.validate_mul_mat_ext_contract(w, x, s_chan, np.array([1, 2, 3, 4, 5, 6], dtype=np.float32))
    assert res_c["accepted"] is True and res_c["resolved_scale_rank"] == "channel"

    # Negative: absent scale on NVFP4 / FP8
    res_miss = mod.validate_mul_mat_ext_contract(w, x, None, None)
    assert res_miss["accepted"] is False and res_miss["error_code"] == "REJECT_MISSING_WEIGHT_SCALE"

    # Negative: non-F32 scale dtype
    s_f16 = mod.TensorSpec("s", "F16", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    res_dt = mod.validate_mul_mat_ext_contract(w, x, s_f16, np.array([1.0], dtype=np.float32))
    assert res_dt["accepted"] is False and res_dt["error_code"] == "REJECT_SCALE_DTYPE_NOT_F32"

    # Negative: wrong axis broadcast ggml ne=[1, 6, 1, 1]
    s_wrong_axis = mod.TensorSpec("s", "F32", (1, 6, 1, 1), (6, 1), canonical_axis="channel")
    res_ax = mod.validate_mul_mat_ext_contract(w, x, s_wrong_axis, np.ones(6, dtype=np.float32))
    assert res_ax["accepted"] is False and res_ax["error_code"] == "REJECT_WRONG_SCALE_AXIS_LAYOUT"

    # Negative: zero / NaN / Inf / subnormal
    for bad_val, exp_code in [
        (0.0, "REJECT_ZERO_OR_NONFINITE_SCALE"),
        (float("nan"), "REJECT_NONFINITE_SCALE"),
        (float("inf"), "REJECT_NONFINITE_SCALE"),
        (1.0e-41, "REJECT_SUBNORMAL_SCALE"),
    ]:
        r = mod.validate_mul_mat_ext_contract(w, x, s_scalar, np.array([bad_val], dtype=np.float32))
        assert r["accepted"] is False and r["error_code"] == exp_code

    # Negative: low-bit activation rejected even with valid scale_input
    x_fp8 = mod.TensorSpec("x_fp8", "F8_E4M3", (64, 3, 1, 1), (3, 64))
    res_lb = mod.validate_mul_mat_ext_contract(
        w, x_fp8, s_scalar, np.array([1.25], dtype=np.float32), scale_x_spec=s_scalar, scale_x_vals=np.array([0.5], dtype=np.float32)
    )
    assert res_lb["accepted"] is False and res_lb["error_code"] == "REJECT_LOWBIT_ACTIVATION_UNSUPPORTED"


def test_routed_contract_accepts_three_layouts_and_rejects_bad_cases() -> None:
    w = mod.TensorSpec("we", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x = mod.TensorSpec("xe", "F32", (64, 1, 3, 1), (3, 1, 64))
    ids = mod.TensorSpec("ids", "I32", (2, 3, 1, 1), (3, 2))

    # Positive: scalar, expert, channel_by_expert
    r_sc = mod.validate_mul_mat_id_ext_contract(
        w, x, ids, mod.TensorSpec("s", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar"), np.array([1.5], dtype=np.float32)
    )
    assert r_sc["accepted"] is True and r_sc["resolved_scale_rank"] == "scalar"

    r_ex = mod.validate_mul_mat_id_ext_contract(
        w, x, ids, mod.TensorSpec("s", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert"), np.ones(4, dtype=np.float32)
    )
    assert r_ex["accepted"] is True and r_ex["resolved_scale_rank"] == "expert"

    r_ce = mod.validate_mul_mat_id_ext_contract(
        w,
        x,
        ids,
        mod.TensorSpec("s", "F32", (5, 1, 4, 1), (1, 5, 4), canonical_axis="channel_by_expert"),
        np.ones((5, 4), dtype=np.float32),
    )
    assert r_ce["accepted"] is True and r_ce["resolved_scale_rank"] == "channel_by_expert"

    # Negative: dense channel-only [M] on routed op
    r_ch = mod.validate_mul_mat_id_ext_contract(
        w, x, ids, mod.TensorSpec("s", "F32", (5, 1, 1, 1), (1, 5), canonical_axis="channel"), np.ones(5, dtype=np.float32)
    )
    assert r_ch["accepted"] is False and r_ch["error_code"] == "REJECT_UNSUPPORTED_ROUTED_SCALE_LAYOUT"

    # Negative: transposed [E, M]
    r_tr = mod.validate_mul_mat_id_ext_contract(
        w,
        x,
        ids,
        mod.TensorSpec("s", "F32", (4, 1, 5, 1), (1, 4, 5), canonical_axis="channel_by_expert"),
        np.ones((4, 5), dtype=np.float32),
    )
    assert r_tr["accepted"] is False and r_tr["error_code"] == "REJECT_TRANSPOSED_CHANNEL_EXPERT_LAYOUT"

    # Negative: mismatched expert count
    r_me = mod.validate_mul_mat_id_ext_contract(
        w, x, ids, mod.TensorSpec("s", "F32", (1, 1, 3, 1), (1, 1, 3), canonical_axis="expert"), np.ones(3, dtype=np.float32)
    )
    assert r_me["accepted"] is False and r_me["error_code"] == "REJECT_SCALE_EXPERT_MISMATCH"

    # Negative: MoE cache un-remapped slot indexing
    r_mc = mod.validate_mul_mat_id_ext_contract(
        w,
        x,
        ids,
        mod.TensorSpec("s", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert"),
        np.ones(4, dtype=np.float32),
        moe_cache_active=True,
        scale_indexed_by="cache_slots_unremapped",
    )
    assert r_mc["accepted"] is False and r_mc["error_code"] == "REJECT_UNREBASED_MOE_CACHE_SLOT_SCALE_MISMATCH"


# ---------------------------------------------------------------------------
# 3. Determinism, Holdout Permutations & Hygiene Guard Tests
# ---------------------------------------------------------------------------


def test_positive_and_negative_suites_are_deterministic_and_green() -> None:
    pos_a = mod.build_positive_fixtures(rocm_version="6.2.0-66")
    pos_b = mod.build_positive_fixtures(rocm_version="6.2.0-66")
    neg_a = mod.build_negative_controls(rocm_version="6.2.0-66")
    neg_b = mod.build_negative_controls(rocm_version="6.2.0-66")

    assert len(pos_a) == 16
    assert len(neg_a) == 18
    assert all(c["pass"] for c in pos_a)
    assert all(c["fail_closed_verified"] for c in neg_a)

    # All 4 scale ranks represented in positive cases
    ranks = {c["scale_rank"] for c in pos_a}
    assert ranks == {"scalar", "channel", "expert", "channel_by_expert"}

    # Bitwise determinism across repeated invocations
    assert [c["reference"]["raw_output_f32_le_sha256"] for c in pos_a] == [
        c["reference"]["raw_output_f32_le_sha256"] for c in pos_b
    ]
    assert [c["actual_error_code"] for c in neg_a] == [c["actual_error_code"] for c in neg_b]

    # Holdout permutations are bitwise invariant
    holdouts = [c for c in pos_a if c["holdout"]]
    assert len(holdouts) == 2
    for h in holdouts:
        assert h["reference"]["bitwise_permutation_invariance"] is True
        assert h["reference"]["permuted_vs_unpermuted"]["max_abs_err"] == 0.0

    # No silent CPU fallback permitted on any case
    for c in pos_a + neg_a:
        assert c["placement_and_refusal"]["silent_cpu_fallback_permitted"] is False


def test_hygiene_validator_rejects_tmp_paths_large_ints_and_missing_keys() -> None:
    minimal = {
        "pinned_incumbent": {},
        "inputs": {},
        "per_item_outcomes": {},
        "missing_cases": [],
        "disposition": {},
    }
    serialized = mod.assert_manifest_hygiene(minimal)
    assert "/tmp/" not in serialized

    # Missing top-level key rejected
    bad_missing = copy.deepcopy(minimal)
    del bad_missing["disposition"]
    with pytest.raises(ValueError, match="missing required top-level keys"):
        mod.assert_manifest_hygiene(bad_missing)

    # /tmp/ citation rejected
    bad_tmp = copy.deepcopy(minimal)
    bad_tmp["inputs"] = {"scratch": "/mnt/raid0/llm/tmp/forbidden"}
    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_manifest_hygiene(bad_tmp)

    # Raw integer >= 10^11 rejected
    bad_int = copy.deepcopy(minimal)
    bad_int["per_item_outcomes"] = {"huge": 10**11}
    with pytest.raises(ValueError, match="10\\^11"):
        mod.assert_manifest_hygiene(bad_int)


# ---------------------------------------------------------------------------
# 4. Durable Artifact Verification (QUANT-SCALE-REBASE-WITNESS.json)
# ---------------------------------------------------------------------------


def _assert_no_raw_int_ge_1e11(obj: object, path: str = "$") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        assert abs(obj) < 10**11, f"Raw integer >= 10^11 at {path}: {obj}"
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_raw_int_ge_1e11(item, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_raw_int_ge_1e11(v, f"{path}.{k}")


def test_durable_witness_artifact_meets_all_acceptance_and_hygiene_gates() -> None:
    assert ARTIFACT_PATH.is_file(), f"Missing artifact: {ARTIFACT_PATH}"
    raw_text = ARTIFACT_PATH.read_text(encoding="utf-8")
    assert "/tmp/" not in raw_text, "Forbidden '/tmp/' citation found in durable JSON artifact"

    data = json.loads(raw_text)
    _assert_no_raw_int_ge_1e11(data)

    for key in ("pinned_incumbent", "inputs", "per_item_outcomes", "missing_cases", "disposition"):
        assert key in data, f"Missing required top-level key: {key}"

    assert data["task_id"] == "QUANT-SCALE-REBASE-WITNESS"
    assert data["gpu_or_cpu_inference_executed"] is False
    assert data["pinned_incumbent"]["production_v10_frozen"]["short_commit"] == "ffc1bac82"
    assert data["pinned_incumbent"]["c27_unified_candidate"]["short_commit"] == "a57f61826"
    assert data["pinned_incumbent"]["upstream_rebase_target"]["release_tag"] == "b12818"

    summary = data["per_item_outcomes"]["summary"]
    assert summary["positive_cases_total"] == 16
    assert summary["positive_cases_passed"] == 16
    assert summary["negative_controls_total"] == 18
    assert summary["negative_controls_fail_closed"] == 18
    assert summary["holdout_permutation_cases_total"] == 2
    assert summary["holdout_permutation_cases_passed"] == 2
    assert summary["all_positive_and_negative_controls_green"] is True
    assert set(summary["scale_ranks_covered"]) == {"scalar", "channel", "expert", "channel_by_expert"}

    # Verify real C27 vs v10 audit findings are pinned
    delta = data["per_item_outcomes"]["source_audit_comparison_c27_vs_v10"]["c27_vs_v10_delta_findings"]
    assert delta["exl3_src_slot_collision_present_in_c27_only"] is True
    assert delta["llama_moe_cache_present_in_c27_only"] is True
    assert delta["dflash_nvfp4_fc_s_present_in_c27_only"] is True
    assert delta["both_lack_b12818_core_scaled_api"] is True

    assert len(data["missing_cases"]) >= 8
    assert data["disposition"]["status"] == "WITNESS_MANIFEST_PINNED_AND_VERIFIED_REBASE_GATED"
    assert data["disposition"]["rebase_safe_without_fixes"] is False
    assert data["disposition"]["hip_compatibility_run_ready"] is False

    # CLI check-only mode succeeds cleanly
    assert mod.main(["--check-only"]) == 0
