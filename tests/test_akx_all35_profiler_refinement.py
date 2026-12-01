"""AKX-ALL-35 (AKX-AUTO-10): Profiler refinement unit and dataset validation tests."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel import profiler_refinement as pr  # noqa: E402


def test_split_prefill_decode_phases_isolates_conflated_stream() -> None:
    events = [
        {
            "op": "MUL_MAT",
            "n_tokens": 512,
            "wall_us": 4200.0,
            "compute_us": 3900.0,
            "bytes": 84_000_000,
        },
        {
            "op": "MUL_MAT_ID",
            "n_tokens": 1,
            "wall_us": 240.0,
            "compute_us": 220.0,
            "bytes": 48_000_000,
        },
        {
            "op": "FLASH_ATTN_EXT",
            "n_tokens": 1,
            "wall_us": 60.0,
            "compute_us": 55.0,
            "bytes": 12_000_000,
        },
        {
            "op": "MUL_MAT_ID",
            "n_tokens": 4,
            "verify_width": 4,
            "wall_us": 320.0,
            "compute_us": 300.0,
            "bytes": 96_000_000,
        },
        {
            "op": "RMS_NORM",
            "wall_us": 10.0,
        },
    ]

    split = pr.split_prefill_decode_phases(events)
    assert split["phase_conflated"] is False
    assert len(split["prefill"]) == 1
    assert len(split["decode"]) == 2
    assert len(split["verify"]) == 1
    assert len(split["unclassified"]) == 1

    # Decode effective GB/s must reflect ONLY decode events (60 MB / 300 us = 200 GB/s),
    # never diluted by the 512-token prefill event (84 MB / 4200 us = 20 GB/s).
    assert split["summary"]["decode"]["total_wall_us"] == pytest.approx(300.0)
    assert split["summary"]["decode"]["effective_gb_s"] == pytest.approx(200.0)
    assert split["summary"]["prefill"]["effective_gb_s"] == pytest.approx(20.0)
    assert split["summary"]["verify"]["effective_gb_s"] == pytest.approx(300.0)


@pytest.mark.parametrize(
    ("qtype", "ne", "expected_bytes"),
    [
        ("Q4_K", [2048, 512], 8 * 144 * 512),
        ("Q8_0", [2048, 512], 64 * 34 * 512),
        ("IQ4_XS", [2048, 512], 8 * 136 * 512),
        ("IQ3_S", [2048, 512], 8 * 110 * 512),
        ("F16", [2048, 512], 2048 * 512 * 2),
        ("BF16", [2048, 512], 2048 * 512 * 2),
        ("F32", [2048, 512], 2048 * 512 * 4),
    ],
)
def test_tensor_bytes_across_ggml_quant_types(
    qtype: str, ne: list[int], expected_bytes: int
) -> None:
    assert pr.tensor_bytes(qtype, ne) == expected_bytes


def test_compute_per_node_bytes_all_ops_and_rooflines() -> None:
    # 1. MUL_MAT (Q4_K weight, f32 act, f32 dst)
    mm = pr.compute_per_node_bytes(
        {
            "op": "MUL_MAT",
            "name": "ffn_down-0",
            "src0_type": "q4_K",
            "src0_ne": [5120, 1536, 1],
            "dst_ne": [1536, 1, 1],
            "wall_us": 200.0,
        },
        lane="e22_48t",
    )
    assert mm["weight_bytes"] == (5120 // 256) * 144 * 1536
    assert mm["activation_bytes"] == 5120 * 4
    assert mm["write_bytes"] == 1536 * 4
    assert mm["kv_bytes"] == 0
    assert mm["selected_ceiling_gb_s"] == pytest.approx(248.8)
    assert set(mm["roofline_utilization"]) >= {
        "e22_24t",
        "e22_48t",
        "e22_96t",
        "mi210",
    }

    # 2. MUL_MAT_ID matching auto10 M2048 Q4_K exact bytes (k=1 and k=9 shared)
    mmid_k1 = pr.compute_per_node_bytes(
        {
            "op": "MUL_MAT_ID",
            "src0_type": "q4_K",
            "src0_ne": [2048, 512, 256],
            "dst_ne": [512, 8, 1],
            "unique_active_experts": 8,
            "wall_us": 23.041,
        },
        lane="e22_48t",
    )
    assert mmid_k1["weight_bytes"] == 4_718_592
    assert mmid_k1["activation_bytes"] == 8_192
    assert mmid_k1["ids_bytes"] == 32
    assert mmid_k1["write_bytes"] == 16_384
    assert mmid_k1["total_bytes"] == 4_743_200
    assert mmid_k1["effective_gb_s"] == pytest.approx(205.859121, rel=1e-5)

    mmid_k9_shared = pr.compute_per_node_bytes(
        {
            "op": "MUL_MAT_ID",
            "src0_type": "q4_K",
            "src0_ne": [2048, 512, 256],
            "dst_ne": [512, 8, 9],
            "unique_active_experts": 8,
            "wall_us": 69.860,
        },
        lane="e22_48t",
    )
    assert mmid_k9_shared["weight_bytes"] == 42_467_328
    assert mmid_k9_shared["unique_active_weight_bytes"] == 4_718_592
    assert mmid_k9_shared["total_bytes"] == 42_688_800
    assert mmid_k9_shared["unique_total_bytes"] == 4_718_592 + 73_728 + 288 + 147_456

    # 3. FLASH_ATTN_EXT with KV cache in Q8_0
    fa = pr.compute_per_node_bytes(
        {
            "op": "FLASH_ATTN_EXT",
            "q_type": "f32",
            "q_ne": [256, 1, 24, 1],
            "k_type": "q8_0",
            "k_ne": [256, 4096, 4, 1],
            "v_type": "q8_0",
            "v_ne": [256, 4096, 4, 1],
            "dst_ne": [256, 24, 1, 1],
            "wall_us": 100.0,
        },
        lane="mi210",
    )
    expected_kv = 2 * ((256 // 32) * 34 * 4096 * 4)
    assert fa["kv_bytes"] == expected_kv
    assert fa["weight_bytes"] == 0
    assert fa["selected_ceiling_gb_s"] == pytest.approx(1638.0)

    # 4. GET_ROWS must charge only gathered rows, never the full vocab table
    gr = pr.compute_per_node_bytes(
        {
            "op": "GET_ROWS",
            "src0_type": "iq4_xs",
            "src0_ne": [5120, 128000],
            "dst_ne": [5120, 2],
            "wall_us": 1.0,
        }
    )
    assert gr["weight_bytes"] == (5120 // 256) * 136 * 2
    assert gr["activation_bytes"] == 8
    assert gr["write_bytes"] == 5120 * 2 * 4

    # 5. RMS_NORM, ROPE, SUM_ROWS, SET_ROWS
    rn = pr.compute_per_node_bytes(
        {"op": "RMS_NORM", "src0_type": "bf16", "src0_ne": [5120, 4], "dst_ne": [5120, 4]}
    )
    assert rn["total_bytes"] == (5120 * 4 * 2) + (5120 * 4 * 4)

    rp = pr.compute_per_node_bytes(
        {"op": "ROPE", "src0_type": "f32", "src0_ne": [128, 24, 2], "dst_ne": [128, 24, 2]}
    )
    assert rp["total_bytes"] == 2 * (128 * 24 * 2 * 4) + 8

    sr = pr.compute_per_node_bytes(
        {"op": "SUM_ROWS", "src0_type": "f32", "src0_ne": [5120, 4], "dst_ne": [1, 4]}
    )
    assert sr["total_bytes"] == (5120 * 4 * 4) + (1 * 4 * 4)

    kv_set = pr.compute_per_node_bytes(
        {"op": "SET_ROWS", "src0_type": "f16", "src0_ne": [256, 4, 2]}
    )
    assert kv_set["kv_bytes"] == 256 * 4 * 2 * 2


def test_bracket_mmid_overlap_bounds_and_efficiency() -> None:
    # Pure 3-arg call
    res = pr.bracket_mmid_overlap(119.831, 111.400, 42_688_800)
    assert res["bw_lower_gbs"] <= res["bw_upper_gbs"]
    assert res["bw_lower_gbs"] == pytest.approx(356.241707, rel=1e-5)
    assert res["bw_upper_gbs"] == pytest.approx(383.202873, rel=1e-5)
    assert res["speedup"] == pytest.approx(119.831 / 111.400, rel=1e-5)
    assert 0.0 < res["overlap_efficiency"] < 1.0

    # Shared-expert call with unique_bytes resolves apparent >ceiling bandwidth
    shared = pr.bracket_mmid_overlap(
        117.581,
        69.860,
        42_688_800,
        unique_bytes=4_940_064,
        k=9,
        lane="e22_48t",
    )
    assert shared["bw_upper_gbs"] == pytest.approx(611.062124, rel=1e-5)
    assert shared["bw_unique_dram_floor_gbs"] == pytest.approx(70.71377, rel=1e-5)
    assert shared["bw_lower_gbs"] == shared["bw_unique_dram_floor_gbs"]
    assert shared["ceiling_analysis"]["cache_reuse_explains_excess"] is True

    with pytest.raises(pr.ProfilerRefinementError):
        pr.bracket_mmid_overlap(0.0, 10.0, 1000)


def test_validate_auto10_m2048_20261104_dataset() -> None:
    if not pr.DEFAULT_AUTO10_RESULTS_PATH.is_file():
        pytest.skip("auto10-m2048-20261104 dataset not present")
    report = pr.analyze_auto10_mmid_dataset()
    assert report["status"] == "observed"
    assert report["record_count"] == 54
    assert report["all_bounds_ordered"] is True
    assert report["all_96t_physical_floors_within_e22_96t_ceiling"] is True
    assert report["all_48t_shared_physical_floors_within_e22_48t_ceiling"] is True
    res = report["ambiguity_resolution"]
    assert res["k1_48t_disjoint_batched_gbs"] == pytest.approx(205.859121, rel=1e-5)
    assert res["k7_96t_disjoint_batched_gbs"] == pytest.approx(410.565104, rel=1e-5)
    assert res["k9_96t_disjoint_batched_gbs"] == pytest.approx(440.176942, rel=1e-5)
    assert res["k9_48t_shared_logical_gbs"] == pytest.approx(611.062124, rel=1e-5)
    assert res["k9_48t_shared_dram_floor_gbs"] == pytest.approx(70.71377, rel=1e-5)


def test_breakdown_by_verify_width_w1_to_w16() -> None:
    events = []
    # Build synthetic multi-op verify steps across w=1,2,4,8,16 with sublinear wall scaling.
    for w in (1, 2, 4, 8, 16):
        step_id = f"step-w{w}"
        events.append(
            {
                "step_id": step_id,
                "verify_width": w,
                "op": "MUL_MAT_ID",
                "src0_type": "q4_K",
                "src0_ne": [2048, 512, 256],
                "dst_ne": [512, 8, w],
                "wall_us": 24.0 + 7.0 * (w - 1),
                "compute_us": 21.0 + 6.5 * (w - 1),
            }
        )
        events.append(
            {
                "step_id": step_id,
                "verify_width": w,
                "op": "FLASH_ATTN_EXT",
                "q_type": "f32",
                "q_ne": [256, w, 24, 1],
                "k_type": "f16",
                "k_ne": [256, 2048, 4, 1],
                "v_type": "f16",
                "v_ne": [256, 2048, 4, 1],
                "dst_ne": [256, 24, w, 1],
                "wall_us": 12.0 + 1.5 * (w - 1),
                "compute_us": 10.0 + 1.2 * (w - 1),
            }
        )
        events.append(
            {
                "step_id": step_id,
                "verify_width": w,
                "op": "RMS_NORM",
                "src0_type": "f32",
                "src0_ne": [2048, w],
                "dst_ne": [2048, w],
                "wall_us": 2.0 + 0.2 * (w - 1),
                "compute_us": 1.8 + 0.15 * (w - 1),
            }
        )

    bd = pr.breakdown_by_verify_width(events, lane="e22_96t")
    assert bd["observed_widths"] == [1, 2, 4, 8, 16]
    assert bd["missing_standard_widths"] == []
    assert bd["skipped_events"] == 0

    for w in (1, 2, 4, 8, 16):
        row = bd["by_width"][w]
        assert row["event_count"] == 3
        assert row["step_count"] == 1
        assert row["total_bytes"] > 0
        assert row["effective_gb_s"] > 0
        assert sum(op["wall_share"] for op in row["op_shares"]) == pytest.approx(1.0, rel=1e-5)
        assert row["op_shares"][0]["op"] == "MUL_MAT_ID"

    for w in (2, 4, 8, 16):
        assert bd["scaling_vs_w1"][w]["sublinear_scaling"] is True
        assert bd["scaling_vs_w1"][w]["bandwidth_gain_vs_w1"] > 1.0
