"""Unit tests for scripts/analysis/q8_served_idle_attribution.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(RESEARCH_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT / "scripts" / "analysis"))

import q8_served_idle_attribution as mod  # noqa: E402


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_synthetic_trace_dir(
    root: Path,
    *,
    name: str,
    n_rounds: int = 4,
    with_model_load_and_prefill: bool = True,
    include_max_stall_ms: float | None = None,
) -> Path:
    """Build a synthetic paired rocprofv3 trace directory with realistic nanosecond timestamps."""
    trace_dir = root / name
    trace_dir.mkdir(parents=True, exist_ok=True)
    base_ns = 169_490_000_000_000  # 15-digit clock to test hygiene stripping
    cur_ns = base_ns
    cid = 1

    k_rows: list[dict[str, object]] = []
    a_rows: list[dict[str, object]] = []

    def add_api(fn: str, s: int, e: int, custom_cid: int | None = None) -> int:
        nonlocal cid
        use_cid = custom_cid if custom_cid is not None else cid
        if custom_cid is None:
            cid += 1
        a_rows.append(
            {
                "Domain": "HIP_RUNTIME_API",
                "Function": fn,
                "Process_Id": 4242,
                "Thread_Id": 4242,
                "Correlation_Id": use_cid,
                "Start_Timestamp": s,
                "End_Timestamp": e,
            }
        )
        return use_cid

    def add_kernel(kname: str, s: int, e: int, qid: int = 1) -> int:
        kcid = add_api("hipLaunchKernel", s - 50_000, s - 45_000)
        k_rows.append(
            {
                "Kind": "KERNEL_DISPATCH",
                "Agent_Id": 4,
                "Queue_Id": qid,
                "Kernel_Id": 1,
                "Kernel_Name": kname,
                "Correlation_Id": kcid,
                "Start_Timestamp": s,
                "End_Timestamp": e,
                "Private_Segment_Size": 0,
                "Group_Segment_Size": 0,
                "Workgroup_Size_X": 256,
                "Workgroup_Size_Y": 1,
                "Workgroup_Size_Z": 1,
                "Grid_Size_X": 64,
                "Grid_Size_Y": 1,
                "Grid_Size_Z": 1,
            }
        )
        return kcid

    if with_model_load_and_prefill:
        # Model load kernel + long hipMalloc gap + hipModuleLoadData
        add_kernel("__amd_rocclr_fillBufferAligned", cur_ns, cur_ns + 500_000)
        cur_ns += 500_000
        add_api("hipMalloc", cur_ns + 100_000, cur_ns + 50_000_000)
        add_api("hipModuleLoadData", cur_ns + 51_000_000, cur_ns + 65_000_000)
        cur_ns += 70_000_000
        # Prefill segment >= 150 ms
        add_kernel("prefill_gemm_f16", cur_ns, cur_ns + 180_000_000)
        cur_ns += 180_000_000
        # Pre-first-verify checkpoint gap (32 hipMemcpyAsync calls)
        for i in range(32):
            mc_s = cur_ns + 1_000_000 + i * 200_000
            add_api("hipMemcpyAsync", mc_s, mc_s + 100_000)
            add_api("hipStreamSynchronize", mc_s + 105_000, mc_s + 140_000)
        cur_ns += 30_000_000

    # Steady-state decode rounds
    for r_idx in range(n_rounds):
        # Verify forward (back-to-back kernels ending in argmax_f32)
        add_kernel("void k_get_rows<32, 1>", cur_ns, cur_ns + 200_000)
        cur_ns += 200_000
        add_kernel("void k_bin_bcast<&op_add>", cur_ns, cur_ns + 150_000)
        cur_ns += 150_000
        add_kernel("void unary_gated_op_kernel", cur_ns, cur_ns + 120_000)
        cur_ns += 120_000
        add_kernel("void q8wv_mul_mat_mfma8<3, 0>", cur_ns, cur_ns + 4_000_000)
        cur_ns += 4_000_000
        add_kernel("argmax_f32(float const*, int*, long)", cur_ns, cur_ns + 100_000)
        cur_ns += 100_000

        # Boundary gap VERIFY -> DF2_ENCODE (800 us: 300 us sync + 200 us memcpy + 300 us no_api)
        add_api("hipStreamSynchronize", cur_ns + 50_000, cur_ns + 350_000)
        add_api("hipMemcpyAsync", cur_ns + 360_000, cur_ns + 560_000)
        cur_ns += 800_000

        # DF2 encode + inject
        add_kernel("q8wv_mfma8_pre_i8", cur_ns, cur_ns + 100_000)
        cur_ns += 100_000
        add_kernel("void rms_norm_f32", cur_ns, cur_ns + 100_000)
        cur_ns += 100_000
        # Small 250 us gap DF2_ENCODE -> INJECT
        add_api("hipStreamSynchronize", cur_ns + 20_000, cur_ns + 120_000)
        cur_ns += 250_000
        add_kernel("void quantize_mmq_q8_1", cur_ns, cur_ns + 100_000)
        cur_ns += 100_000
        add_kernel("void k_set_rows<float, long, __half>", cur_ns, cur_ns + 100_000)
        cur_ns += 100_000

        # Gap DF2_INJECT -> DRAFTER (1.2 ms)
        add_api("hipStreamSynchronize", cur_ns + 50_000, cur_ns + 250_000)
        cur_ns += 1_200_000

        # Drafter forward
        add_kernel("void k_get_rows<32, 1>", cur_ns, cur_ns + 200_000)
        cur_ns += 200_000
        add_kernel("void fill_kernel<float>", cur_ns, cur_ns + 50_000)
        cur_ns += 50_000

        if include_max_stall_ms is not None and r_idx == 1:
            # Inject an anomaly mid-graph stall (no_api + slow hipLaunchKernel)
            stall_ns = int(include_max_stall_ms * 1_000_000)
            launch_ns = min(5_000_000, stall_ns // 4)
            add_api(
                "hipLaunchKernel",
                cur_ns + stall_ns - launch_ns,
                cur_ns + stall_ns,
                custom_cid=900_001,
            )
            cur_ns += stall_ns

        add_kernel("void concat_cont<unsigned int, 1>", cur_ns, cur_ns + 50_000)
        cur_ns += 50_000
        add_kernel("void k_top_k_fast_p1<256, 16>", cur_ns, cur_ns + 80_000)
        cur_ns += 80_000
        add_kernel("void cpy_scalar_contiguous<int, float>", cur_ns, cur_ns + 40_000)
        cur_ns += 40_000

        # Gap DRAFTER_SPLIT1 (900 us)
        add_api("hipStreamSynchronize", cur_ns + 20_000, cur_ns + 220_000)
        add_api("hipMemcpyAsync", cur_ns + 230_000, cur_ns + 430_000)
        cur_ns += 900_000

        add_kernel("void quantize_mmq_q8_1", cur_ns, cur_ns + 50_000)
        cur_ns += 50_000
        add_kernel("void cpy_scalar_contiguous<int, float>", cur_ns, cur_ns + 40_000)
        cur_ns += 40_000

        # Gap DRAFTER_END_SELECTOR_CPU_FALLBACK (6.0 ms on r_idx < n_rounds - 1)
        if r_idx < n_rounds - 1:
            add_api("hipStreamSynchronize", cur_ns + 10_000, cur_ns + 210_000)
            add_api("hipEventSynchronize", cur_ns + 220_000, cur_ns + 240_000)
            add_api("hipMemcpyAsync", cur_ns + 250_000, cur_ns + 350_000)
            # Remaining ~5.65 ms is pure no_api host CPU fallback
            cur_ns += 6_000_000

    _write_csv(
        trace_dir / f"{name}_kernel_trace.csv",
        [
            "Kind",
            "Agent_Id",
            "Queue_Id",
            "Kernel_Id",
            "Kernel_Name",
            "Correlation_Id",
            "Start_Timestamp",
            "End_Timestamp",
            "Private_Segment_Size",
            "Group_Segment_Size",
            "Workgroup_Size_X",
            "Workgroup_Size_Y",
            "Workgroup_Size_Z",
            "Grid_Size_X",
            "Grid_Size_Y",
            "Grid_Size_Z",
        ],
        k_rows,
    )
    _write_csv(
        trace_dir / f"{name}_hip_api_trace.csv",
        [
            "Domain",
            "Function",
            "Process_Id",
            "Thread_Id",
            "Correlation_Id",
            "Start_Timestamp",
            "End_Timestamp",
        ],
        a_rows,
    )
    return trace_dir


def test_phase_separation_excludes_model_load_and_prefill(tmp_path: Path) -> None:
    d = _make_synthetic_trace_dir(tmp_path, name="np1", n_rounds=4)
    report = mod.analyze_arm("df2_np1", d)
    phases = report["phases"]

    assert phases["model_load_kernels"] == 1
    assert phases["prefill_kernels"] == 1
    assert phases["hip_malloc_in_steady_decode"] == 0
    steady = report["steady_state_decode"]
    assert "hipMalloc" not in steady["steady_state_hip_apis"] or (
        steady["steady_state_hip_apis"]["hipMalloc"]["calls"] == 0
    )
    assert steady["n_kernels"] == report["n_kernels_total"] - 2


def test_disjoint_gap_attribution_and_priority(tmp_path: Path) -> None:
    gap = mod.IdleGap(
        start_ns=1_000_000_000,
        end_ns=1_002_000_000,  # 2.0 ms gap
        prev_kernel="void cpy_scalar_contiguous<int, float>",
        next_kernel="void k_get_rows<32, 1>",
        prev_seg_kernels=10,
        next_seg_kernels=10,
    )
    apis = [
        # Sync overlaps [0.0, 0.5] ms
        mod.HipApiEvent(1_000_000_000, 1_000_500_000, "hipStreamSynchronize", 1, 100),
        # Memcpy overlaps [0.2, 0.8] ms -> priority gives [0.0, 0.5] to sync, [0.5, 0.8] to memcpy
        mod.HipApiEvent(1_000_200_000, 1_000_800_000, "hipMemcpyAsync", 2, 101),
        # Launch overlaps [1.8, 2.0] ms
        mod.HipApiEvent(1_001_800_000, 1_002_100_000, "hipLaunchKernel", 3, 100),
    ]
    rec, _ = mod.attribute_gap(gap, apis, 0, 1_000_000_000, include_details=True)

    disjoint = rec["disjoint_attribution_ms"]
    assert sum(disjoint.values()) == pytest.approx(2.0, abs=1e-6)
    assert disjoint["hipStreamSynchronize"] == pytest.approx(0.5, abs=1e-6)
    assert disjoint["hipMemcpyAsync"] == pytest.approx(0.3, abs=1e-6)
    assert disjoint["hipLaunchKernel"] == pytest.approx(0.2, abs=1e-6)
    assert disjoint["host_compute_unattributed"] == pytest.approx(1.0, abs=1e-6)
    assert rec["dominant_cause"] == "host_compute_unattributed"
    assert rec["boundary_class"] == "DRAFTER_END_SELECTOR_CPU_FALLBACK"
    assert len(rec["no_api_subintervals"]) == 1
    assert rec["no_api_subintervals"][0]["duration_ms"] == pytest.approx(1.0, abs=1e-6)


def test_thresholds_stall_ranking_and_lever_headroom(tmp_path: Path) -> None:
    d = _make_synthetic_trace_dir(
        tmp_path, name="np4", n_rounds=4, include_max_stall_ms=25.0
    )
    report = mod.analyze_arm("df2_np4", d)
    steady = report["steady_state_decode"]

    gt100 = steady["gaps_gt_100us"]
    gt500 = steady["gaps_gt_500us"]
    gt5ms = steady["gaps_gt_5ms"]

    assert gt100["count"] >= gt500["count"] >= gt5ms["count"] >= 1
    assert gt5ms["max_ms"] == pytest.approx(25.0, abs=1e-4)

    top_stalls = steady["top_10_stalls"]
    assert len(top_stalls) >= 1
    assert top_stalls[0]["duration_ms"] == pytest.approx(25.0, abs=1e-4)
    assert top_stalls[0]["boundary_class"] == "ANOMALY_MID_GRAPH_LAUNCH_STALL"
    assert "fill_kernel" in top_stalls[0]["prev_kernel"]
    assert "concat_cont" in top_stalls[0]["next_kernel"]
    assert top_stalls[0]["top_overlapping_hip_calls"][0]["function"] == "hipLaunchKernel"

    levers = steady["three_lever_headroom"]
    l1 = levers["lever_1_checkpoint_d2h_h2d_elimination"]
    l2 = levers["lever_2_device_side_accept_and_sync_removal"]
    l3 = levers["lever_3_graph_and_launch_fusion"]

    assert len(l1["pre_decode_create_checkpoint_clusters"]) == 1
    assert l1["ttft_saved_by_removing_pre_decode_ckpts_ms"] == pytest.approx(30.0, abs=1e-3)
    assert l2["dflash2_selector_cpu_fallback_ms"] > 15.0
    assert l2["total_lever2_idle_headroom_ms"] > l2["dflash2_selector_cpu_fallback_ms"]
    assert l3["total_fusion_target_calls"] >= 16
    assert l3["by_kernel_family"]["k_bin_bcast"]["calls"] == 4


def test_cli_comparison_and_output_hygiene(tmp_path: Path) -> None:
    d1 = _make_synthetic_trace_dir(tmp_path, name="np1", n_rounds=3)
    d4 = _make_synthetic_trace_dir(
        tmp_path, name="np4", n_rounds=3, include_max_stall_ms=18.0
    )
    out = tmp_path / "out" / "report.json"

    rc = mod.main(
        [
            "--arm",
            f"df2_np1={d1}",
            "--arm",
            f"df2_np4={d4}",
            "--out",
            str(out),
            "--commit",
            "857d70ad1",
        ]
    )
    assert rc == 0
    raw = out.read_text(encoding="utf-8")
    mod.assert_output_hygiene(raw)

    data = json.loads(raw)
    assert data["verdict"] == "ATTRIBUTION_COMPLETE"
    assert "df2_np1" in data["arms"] and "df2_np4" in data["arms"]
    cmp_block = data["np1_vs_np4_comparison"]
    assert "hipMemcpyAsync" in cmp_block["per_round_hip_api_calls"]
    assert "hipStreamSynchronize" in cmp_block["per_round_hip_api_calls"]
    assert "hipLaunchKernel" in cmp_block["per_round_hip_api_calls"]

    # Check float precision <= 6 decimals
    for m in re.finditer(r"\d+\.(\d+)", raw):
        assert len(m.group(1)) <= 6

    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_output_hygiene(f'{{"p": "/mnt/raid0/llm/{"tmp"}/bad"}}')
    with pytest.raises(ValueError, match="12-19 digit"):
        mod.assert_output_hygiene(f'{{"ts": {"1" * 15}}}')
    with pytest.raises(ValueError, match="belief"):
        mod.assert_output_hygiene(f'{{"note": "[{"belief"}: clm_1]"}}')
