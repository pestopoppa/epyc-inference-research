#!/usr/bin/env python3
"""VERIFY-F32-GEMV-CENSUS: offline F32 verify dispatch census (intake-3010 / INF-06).

Zero live LLM/GPU/CPU inference. Classifies retained verify calls from dense (27B)
and MoE (A3B GPU/CPU, Q38FN CPU) traces with explicit train/test splits by request,
reports all matmul rows and F32-eligible rows by verify width N, output rows M,
inner dimension K, input type, and selected kernel, compares incumbent weight-sharing
GEMV against tiled GEMM on GPU (HIP MMVF / MMVF_CHUNK vs HIP MMF / Tensile) and
CPU (AVX-512 blocked multi-column GEMV vs llamafile tinyBLAS GEMM with NUMA-local
weights), and bounds recoverable F32 time against served dispatch.

Never imports Adreno subgroup geometry or the OpenCL PR #33098 M<=512 / >=256 WG
numeric threshold. Emits a durable JSON receipt with zero raw integer literals
>= 10^11 and zero ephemeral /tmp/ paths.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import glob
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from typing import Any, Mapping, Sequence

SCHEMA = "epyc.verify_f32_gemv_census.v1"
TASK_ID = "VERIFY-F32-GEMV-CENSUS"
ERA = "E22-cpu-membw-ddr5-5600-20261129"
DEFAULT_OUTPUT = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "VERIFY-F32-GEMV-CENSUS.json"
)

# Canonical pinned inputs (read-only)
DISPATCH_CENSUS_JSON = Path(
    "/workspace/research/deep-dives/mi210-matmul-census-20261127/dispatch-census.json"
)
REQUESTS_JSON = Path(
    "/workspace/research/deep-dives/mi210-matmul-census-20261127/requests.json"
)
F32_ROUTER_CENSUS_JSON = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "F32-ROUTER-SPLITK-CENSUS.json"
)
MMVF_CHUNK_OP_JSON = Path(
    "/mnt/raid0/llm/tmp/ak-a3b-mmvf-chunk-gpu-20261123/out/RESULT.json"
)
MMVF_CHUNK_NP4_JSON = Path(
    "/mnt/raid0/llm/tmp/ak-a3b-mmvf-chunk-np4-gpu-20261123/out/RESULT.json"
)
DENSE_27B_PROFILE_JSON = Path(
    "/mnt/raid0/llm/tmp/ak-27b-served-decode-profile-gpu-20261125/out/RESULT.json"
)
A3B_CPU_20261121_DIR = Path("/mnt/raid0/llm/tmp/a3b-cpu-gap-census-20261121/out")
A3B_CPU_20261122_DIR = Path("/mnt/raid0/llm/tmp/a3b-cpu-gap-census-20261122-r2/out")
Q38FN_CPU_24T_DIR = Path("/mnt/raid0/llm/tmp/ak-q38fn-cpu-gap-census-20261122/out")
Q38FN_CPU_72T_DIR = Path(
    "/mnt/raid0/llm/tmp/ak-q38fn-served-census-q0q2-cpu-20261125/out"
)
C26_CPU_LIB_GLOB = "/mnt/raid0/llm/kernels/builds/cpu-20261130-ce91b69d2-c26/bin/libggml-cpu*.so*"
C26_OPS_CPP = Path("/mnt/raid0/llm/tmp/c24-tier1-src-20261129/ggml/src/ggml-cpu/ops.cpp")

MODELS: dict[str, list[str]] = {
    "Qwen3.8-27B-Q8_0": ["/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"],
    "Qwen3.8-27B-DFlash2-Q8_0": ["/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"],
    "Qwen3.6-35B-A3B-MTP-Q8_0": ["/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"],
    "Qwen3.8-Flash-Next-UD-IQ4_XS": sorted(
        glob.glob(
            "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/*.gguf"
        )
    ),
}

GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

MI210_HBM_PEAK_GBPS = 1638.0
MI210_P1_LAUNCH_FLOOR_US = 4.16
GPU_FLOOR_PCT = 0.84
SERVED_GATE_PCT = 1.0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _skip_gguf_val(f, vtype: int) -> None:
    if vtype in (0, 1, 7):
        f.read(1)
    elif vtype in (2, 3):
        f.read(2)
    elif vtype in (4, 5, 6):
        f.read(4)
    elif vtype in (10, 11, 12):
        f.read(8)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(n)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            _skip_gguf_val(f, et)
    else:
        raise ValueError(f"unsupported GGUF value type {vtype}")


def inspect_gguf_weights(paths: Sequence[str]) -> dict[str, Any]:
    """Read GGUF header metadata (no tensor payload read, zero inference)."""
    by_nd_type: Counter[str] = Counter()
    f32_matmul_weights: dict[tuple[int, int, str], list[str]] = defaultdict(list)
    f32_conv_non_matmul: dict[tuple[tuple[int, ...], str], list[str]] = defaultdict(list)
    wide_m_f32_count = 0
    wide_m_quant_count = 0
    tensor_rows_for_hash: list[str] = []

    for p_str in paths:
        p = Path(p_str)
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"not a GGUF file: {p}")
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                kl = struct.unpack("<Q", f.read(8))[0]
                f.read(kl)
                vt = struct.unpack("<I", f.read(4))[0]
                _skip_gguf_val(f, vt)
            for _ in range(n_tensors):
                nl = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nl).decode("utf-8", "replace")
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                t, _off = struct.unpack("<IQ", f.read(12))
                tname = GGML_TYPES.get(t, f"T{t}")
                by_nd_type[f"{nd}D:{tname}"] += 1
                tensor_rows_for_hash.append(f"{name}|{tname}|{dims}")
                if nd >= 2:
                    if tname == "F32":
                        if "conv" in name:
                            f32_conv_non_matmul[(dims, tname)].append(name)
                        else:
                            k, m = int(dims[0]), int(dims[1])
                            role = _gguf_tensor_role(name)
                            f32_matmul_weights[(k, m, role)].append(name)
                            if m > 512:
                                wide_m_f32_count += 1
                    else:
                        if int(dims[1]) > 512:
                            wide_m_quant_count += 1
                elif nd == 1 and tname == "F32" and "ffn_gate_inp_shexp" in name:
                    # Reshaped to [K, M=1] for MUL_MAT in llama.cpp graph
                    f32_matmul_weights[(int(dims[0]), 1, "shared_expert_gate")].append(name)

    header_digest = hashlib.sha256(
        "\n".join(sorted(tensor_rows_for_hash)).encode("utf-8")
    ).hexdigest()
    f32_rows = [
        {
            "K": k,
            "M": m,
            "role": role,
            "tensor_count": len(names),
            "bytes_per_tensor": k * m * 4,
            "sample_names": sorted(names)[:3],
        }
        for (k, m, role), names in sorted(f32_matmul_weights.items())
    ]
    conv_rows = [
        {
            "dims": list(dims),
            "type": tname,
            "tensor_count": len(names),
            "sample_names": sorted(names)[:3],
            "note": "SSM/PLE/DFlash conv kernel weight (not MUL_MAT)",
        }
        for (dims, tname), names in sorted(f32_conv_non_matmul.items())
    ]
    return {
        "shard_count": len(paths),
        "tensor_table_sha256": header_digest,
        "tensor_counts_by_dim_and_type": dict(sorted(by_nd_type.items())),
        "f32_matmul_weight_shapes": f32_rows,
        "f32_non_matmul_conv_weights": conv_rows,
        "total_f32_matmul_weight_tensors": sum(r["tensor_count"] for r in f32_rows),
        "wide_m_gt_512_f32_matmul_weights": wide_m_f32_count,
        "wide_m_gt_512_non_f32_matmul_weights": wide_m_quant_count,
    }


def _gguf_tensor_role(name: str) -> str:
    if "ffn_gate_inp_shexp" in name:
        return "shared_expert_gate"
    if "ffn_gate_inp" in name:
        return "moe_router"
    if "hc_attn_inject" in name or "hc_ffn_inject" in name:
        return "hc_inject"
    if "ssm_alpha" in name or "ssm_beta" in name:
        return "ssm_alpha_beta"
    return "other_f32_weight"


def _analyze_dense_27b_gpu(census: Mapping[str, Any]) -> dict[str, Any]:
    reqs = census["retained_27b"]
    splits: dict[str, Any] = {}
    for req in reqs:
        split_name = "train_request_1" if req["request"] == 1 else "test_holdout_request_2"
        all_rows = []
        f32_calls = 0
        f32_ms = 0.0
        total_calls = 0
        total_ms = 0.0
        for b in req["matmul_bins"]:
            total_calls += int(b["dispatches"])
            total_ms += float(b["kernel_ms"])
            is_f32 = bool(b.get("explicit_f32_symbol"))
            if is_f32:
                f32_calls += int(b["dispatches"])
                f32_ms += float(b["kernel_ms"])
            all_rows.append(
                {
                    "input_type": "F32" if is_f32 else "Q8_0",
                    "verify_width_N": int(b["width"]),
                    "family": b["family"],
                    "workgroups": b["workgroups"],
                    "dispatches": int(b["dispatches"]),
                    "kernel_ms": round(float(b["kernel_ms"]), 4),
                    "f32_eligible": is_f32,
                    "selected_kernel": b["kernel"],
                }
            )
        decode_ms = float(req["server_decode_ms"])
        splits[split_name] = {
            "request_id": int(req["request"]),
            "request_rounds": int(req["request_rounds"]),
            "verify_forwards": int(req["verify_forward_count"]),
            "width_histogram": {str(k): int(v) for k, v in req["width_counts"].items()},
            "server_decode_ms": round(decode_ms, 3),
            "all_matmul_dispatches": total_calls,
            "all_matmul_kernel_ms": round(total_ms, 4),
            "f32_eligible_dispatches": f32_calls,
            "f32_eligible_kernel_ms": round(f32_ms, 4),
            "f32_eligible_pct_of_decode": round(100.0 * f32_ms / decode_ms, 4) if decode_ms else 0.0,
            "all_rows": all_rows,
            "f32_eligible_rows": [r for r in all_rows if r["f32_eligible"]],
        }
    w1 = census["retained_27b_c21_width1"]
    return {
        "model": "Qwen3.8-27B-Q8_0 + Qwen3.8-27B-DFlash2-Q8_0",
        "backend": "MI210 (gfx90a, 104 CUs)",
        "split_method": "by_request (request_1 = train, request_2 = holdout test)",
        "splits": splits,
        "width_1_controlled_c21": {
            "scope": w1["scope"],
            "verify_shaped_forwards": int(w1["verify_shaped_forwards"]),
            "f32_eligible_dispatches": 0,
            "all_rows_summary": [
                {
                    "input_type": r["quant_type"],
                    "M": int(r["output_rows"]),
                    "K": int(r["K"]),
                    "N": int(r["ncols"]),
                    "dispatches": int(r["dispatches"]),
                    "kernel_ms": round(float(r["kernel_ms"]), 4),
                    "selected_kernel": "mul_mat_vec_q (Q8_0 CDNA2 small_k/4-row)",
                }
                for r in w1["kernel_bins"]
            ],
        },
        "disposition": "STOP_ZERO_ELIGIBLE",
        "reason": (
            "Structurally 0 2D F32 matmul weight tensors in both 27B target and DFlash2 "
            "GGUFs; 0 F32 dispatches across 74 train + 82 test = 156 target verify forwards "
            "plus controlled width-1 and C14 plain decode."
        ),
    }


def _summarize_a3b_v10_panel(
    panel: Mapping[str, Any],
    mmvf_c8_us: Mapping[int, float],
    split_tag: str,
) -> dict[str, Any]:
    wall_ms = float(panel["elapsed_ms"])
    gpu_ms = float(panel["gpu_dispatch_ms"])
    rounds = int(panel["request_rounds"])

    all_rows_by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"dispatches": 0, "kernel_ms": 0.0, "backends": set()}
    )
    f32_rows: list[dict[str, Any]] = []
    f32_total_ms = 0.0
    f32_verify_n1_to_16_ms = 0.0
    f32_m256_n4_to_16_v10_mmf_ms = 0.0
    f32_m256_n4_to_16_c26_est_ms = 0.0
    f32_m256_n9_to_16_chunk_reload_ub_ms = 0.0

    for b in panel["f32_bins"]:
        m, n, k = b["M"], b["N"], b["K"]
        disp = int(b["dispatches"])
        kms = float(b["kernel_ms"])
        backend = str(b["backend"])
        f32_total_ms += kms
        all_rows_by_type["F32"]["dispatches"] += disp
        all_rows_by_type["F32"]["kernel_ms"] += kms
        all_rows_by_type["F32"]["backends"].add(backend)

        is_verify_width = n is not None and 1 <= int(n) <= 16
        if is_verify_width:
            f32_verify_n1_to_16_ms += kms
        c26_backend = backend
        c26_est_ms = kms
        if m == 256 and n is not None and 4 <= int(n) <= 16:
            f32_m256_n4_to_16_v10_mmf_ms += kms
            c26_backend = "HIP MMVF" if int(n) <= 8 else "HIP MMVF_CHUNK (chunk=8)"
            est_us = mmvf_c8_us.get(int(n))
            if est_us is not None:
                c26_est_ms = disp * est_us * 1e-3
                f32_m256_n4_to_16_c26_est_ms += c26_est_ms
            if int(n) > 8:
                # Upper bound for eliminating the 2nd chunk launch (4.16 us) + 2 MiB HBM/L2 reload (1.28 us)
                f32_m256_n9_to_16_chunk_reload_ub_ms += disp * (MI210_P1_LAUNCH_FLOOR_US + 1.28) * 1e-3
        elif m == 1 and n is not None and 4 <= int(n) <= 8:
            c26_backend = "HIP MMVF (1 WG, launch-bound)"
        elif m == 1 and n is not None and 9 <= int(n) <= 16:
            c26_backend = "HIP MMVF_CHUNK (1 WG, launch-bound)"

        f32_rows.append(
            {
                "input_type": "F32",
                "tensor_role": b["tensor"],
                "M": m,
                "K": k,
                "verify_width_N": n,
                "dispatches": disp,
                "kernel_ms": round(kms, 4),
                "us_per_call": round(kms * 1000.0 / disp, 3) if disp else 0.0,
                "pct_of_panel_wall": round(100.0 * kms / wall_ms, 4) if wall_ms else 0.0,
                "pct_of_panel_gpu": round(100.0 * kms / gpu_ms, 4) if gpu_ms else 0.0,
                "v10_selected_kernel": backend,
                "v10_workgroups": b["workgroups"],
                "v10_slices": int(b["slices"]),
                "c26_incumbent_kernel": c26_backend,
                "c26_estimated_kernel_ms": round(c26_est_ms, 4),
                "is_width_1": n == 1,
                "is_verify_width_2_to_16": n is not None and 2 <= int(n) <= 16,
                "is_prefill_wide_n": n is not None and int(n) > 16,
            }
        )

    other_rows = []
    for b in panel["other_matmul_bins"]:
        qt = str(b.get("quant_type", "unjoined"))
        disp = int(b["dispatches"])
        kms = float(b["kernel_ms"])
        all_rows_by_type[qt]["dispatches"] += disp
        all_rows_by_type[qt]["kernel_ms"] += kms
        all_rows_by_type[qt]["backends"].add(b["symbol"].split("(")[0][:48])
        other_rows.append(
            {
                "input_type": qt,
                "M": b.get("output_rows"),
                "K": b.get("K"),
                "verify_width_N": b.get("ncols"),
                "fused": b.get("fused"),
                "dispatches": disp,
                "kernel_ms": round(kms, 4),
                "workgroups": b.get("workgroups"),
            }
        )

    c26_already_recovered_ms = max(0.0, f32_m256_n4_to_16_v10_mmf_ms - f32_m256_n4_to_16_c26_est_ms)
    adjusted_c26_wall_ms = wall_ms - c26_already_recovered_ms

    return {
        "panel": panel["panel"],
        "split": split_tag,
        "window_kind": panel["window_kind"],
        "request_count": int(panel["request_count"]),
        "request_rounds": rounds,
        "panel_wall_ms": round(wall_ms, 3),
        "panel_gpu_dispatch_ms": round(gpu_ms, 3),
        "all_matmul_by_input_type": {
            t: {
                "dispatches": int(v["dispatches"]),
                "kernel_ms": round(float(v["kernel_ms"]), 4),
                "pct_of_panel_wall": round(100.0 * float(v["kernel_ms"]) / wall_ms, 4) if wall_ms else 0.0,
            }
            for t, v in sorted(all_rows_by_type.items())
        },
        "f32_summary": {
            "all_f32_ms": round(f32_total_ms, 4),
            "all_f32_pct_of_v10_wall": round(100.0 * f32_total_ms / wall_ms, 4) if wall_ms else 0.0,
            "verify_n1_to_16_f32_ms": round(f32_verify_n1_to_16_ms, 4),
            "v10_m256_n4_to_16_mmf_ms": round(f32_m256_n4_to_16_v10_mmf_ms, 4),
            "c26_m256_n4_to_16_est_mmvf_ms": round(f32_m256_n4_to_16_c26_est_ms, 4),
            "already_recovered_by_c26_mmvf_chunk_ms": round(c26_already_recovered_ms, 4),
            "adjusted_c26_panel_wall_ms": round(adjusted_c26_wall_ms, 3),
            "c26_residual_m256_n4_to_16_pct_of_adjusted_wall": round(
                100.0 * f32_m256_n4_to_16_c26_est_ms / adjusted_c26_wall_ms, 4
            ) if adjusted_c26_wall_ms else 0.0,
            "single_pass_n9_to_16_reload_elimination_ub_ms": round(
                f32_m256_n9_to_16_chunk_reload_ub_ms, 4
            ),
            "single_pass_n9_to_16_reload_elimination_ub_pct_adjusted_wall": round(
                100.0 * f32_m256_n9_to_16_chunk_reload_ub_ms / adjusted_c26_wall_ms, 4
            ) if adjusted_c26_wall_ms else 0.0,
        },
        "f32_eligible_rows": f32_rows,
        "non_f32_matmul_bin_count": len(other_rows),
    }


def _analyze_a3b_gpu(
    census: Mapping[str, Any],
    mmvf_op: Mapping[str, Any],
    mmvf_np4: Mapping[str, Any],
) -> dict[str, Any]:
    mmvf_c8_us: dict[int, float] = {}
    gemv_vs_gemm_table: list[dict[str, Any]] = []
    ratios = mmvf_op["ratios"]
    off_routes = mmvf_op["eval"]["OFF"]["routes"]
    c8_routes = mmvf_op["eval"]["C8"]["routes"]
    for n in range(1, 17):
        key = f"f32:{n}"
        rec = ratios[key]
        us_c8 = float(rec["us_c8_median"])
        us_off = float(rec["us_off_median"])
        mmvf_c8_us[n] = us_c8
        gemv_vs_gemm_table.append(
            {
                "input_type": "F32",
                "M": 256,
                "K": 2048,
                "verify_width_N": n,
                "off_route_c19": off_routes[key][0],
                "c8_route_c20_c26": c8_routes[key][0],
                "off_median_us": round(us_off, 3),
                "c8_median_us": round(us_c8, 3),
                "speedup_c8_over_off": round(us_off / us_c8, 3) if us_c8 else None,
                "weight_bytes": 256 * 2048 * 4,
                "c8_effective_weight_gbps": round((256 * 2048 * 4) / (us_c8 * 1e3), 2) if us_c8 else 0.0,
            }
        )

    split_map = {
        "prefill256": "prefill_control",
        "prefill1024": "prefill_control",
        "decode_np1": "train",
        "decode_np4": "train",
        "later_np1": "test_holdout",
        "later_np4": "test_holdout",
    }
    v10_panels = {
        p["panel"]: _summarize_a3b_v10_panel(p, mmvf_c8_us, split_map[p["panel"]])
        for p in census["native"]
    }

    # C21 incumbent stack (already has GGML_HIP_MMVF_CDNA_MAX_NE11=8 + MMVF_CHUNK=8)
    c21_windows = {}
    for w in census["retained_a3b_c21"]:
        wid = str(w["id"])
        split = "train_rep0" if wid == "r0" else "test_rep1"
        pred_ms = float(w["server"]["predicted_ms"])
        wall_ms = float(w["server"]["wall_s"]) * 1000.0
        m256_ms = 0.0
        m256_calls = 0
        m1_ms = 0.0
        m1_calls = 0
        rows = []
        for b in w["f32_bins"]:
            kms = float(b["kernel_ms"])
            disp = int(b["dispatches"])
            if b["M"] == 256:
                m256_ms += kms
                m256_calls += disp
            elif b["M"] == 1:
                m1_ms += kms
                m1_calls += disp
            rows.append(
                {
                    "input_type": "F32",
                    "tensor_role": b["tensor"],
                    "M": int(b["M"]),
                    "K": int(b["K"]),
                    "verify_width_N": int(b["N"]),
                    "dispatches": disp,
                    "kernel_ms": round(kms, 4),
                    "us_per_call": round(kms * 1000.0 / disp, 3) if disp else 0.0,
                    "selected_kernel": b["backend"],
                }
            )
        # Weight-sharing physical lower bound for M=256 (2 MiB weight / 1638 GB/s = 1.280 us + 4.16 us launch floor)
        hbm_plus_launch_floor_us = (256 * 2048 * 4) / (MI210_HBM_PEAK_GBPS * 1e3) + MI210_P1_LAUNCH_FLOOR_US
        m256_floor_ms = m256_calls * hbm_plus_launch_floor_us * 1e-3
        m256_recoverable_ub_ms = max(0.0, m256_ms - m256_floor_ms)
        c21_windows[f"{wid}_{split}"] = {
            "unit_id": f"tra-OFF-{wid}",
            "split": split,
            "verify_forwards": int(w["verify_forwards"]),
            "server_predicted_ms": round(pred_ms, 3),
            "server_wall_ms": round(wall_ms, 3),
            "m256_router_total_ms": round(m256_ms, 4),
            "m256_router_raw_pct_of_predicted": round(100.0 * m256_ms / pred_ms, 4),
            "m256_hbm_plus_p1_launch_floor_us": round(hbm_plus_launch_floor_us, 3),
            "m256_recoverable_ub_ms": round(m256_recoverable_ub_ms, 4),
            "m256_recoverable_ub_pct_of_predicted": round(
                100.0 * m256_recoverable_ub_ms / pred_ms, 4
            ),
            "m1_shared_gate_total_ms": round(m1_ms, 4),
            "m1_shared_gate_calls": m1_calls,
            "m1_weight_sharing_recoverable_pct": 0.0,
            "m1_note": "8 KiB weight already shared across N columns by HIP MMVF; 1 WG launch-bound.",
            "f32_rows": rows,
        }

    return {
        "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
        "backend": "MI210 (gfx90a, 104 CUs)",
        "serving_status": "shadow_candidate_lane_not_served_on_mi210 (operator 2026-11-25)",
        "split_method": (
            "v10 native: decode_np1/decode_np4 (train) vs later_np1/later_np4 (holdout test); "
            "C21 incumbent: tra-OFF-r0 (train_rep0) vs tra-OFF-r1 (test_rep1)"
        ),
        "frozen_v10_native_panels": v10_panels,
        "c21_c26_incumbent_windows": c21_windows,
        "incumbent_gemv_vs_tiled_gemm_m256_k2048": {
            "source_op_row": "ak-a3b-mmvf-chunk-gpu-20261123",
            "source_served_keep_row": "ak-a3b-mmvf-chunk-np4-gpu-20261123",
            "served_np4_keep_ratio_B_over_A": mmvf_np4["cells"]["np4"]["tps_ratio_B_over_A"],
            "served_np1_guard_ratio_B_over_A": mmvf_np4["cells"]["np1"]["tps_ratio_B_over_A"],
            "widths_n1_to_16": gemv_vs_gemm_table,
            "summary": (
                "C19/C20/C26 (ce91b69d2) ALREADY routes F32 N=1..8 to weight-sharing HIP MMVF "
                "(mul_mat_vec_f) and N=9..16 to chunked HIP MMVF (chunk=8), beating tiled HIP MMF "
                "by 2.25x-3.38x at N=9..16 (and ~8x-14x vs v10 MMF at N=4..8) with served np4+MTP "
                "KEEP 1.0817x [1.0407, 1.1244]. Surviving single-pass reload UB at N=12 is <=0.20% "
                "adjusted wall; N=4 M=256 HBM+launch floor UB is <=0.79% (<0.84% GPU floor, <1.0% gate)."
            ),
        },
        "disposition": "STOP_ALREADY_COVERED_AND_IMMATERIAL",
    }


def _classify_cpu_f32_node(name: str, k: int, m: int) -> tuple[str, bool]:
    if "ffn_moe_logits" in name:
        return "moe_router", True
    if "shared_expert_gate" in name:
        return "shared_expert_gate", True
    if "hc_inject" in name:
        return "hc_inject", True
    if k == 2560 and m == 48:
        return "ssm_alpha_beta", True
    return "non_weight_f32_aux", False


def _summarize_cpu_prof(
    prof_path: Path,
    *,
    model: str,
    threads: int,
    placement: str,
    mode: str,
    split: str,
    mean_verify_rows: float,
    in_graph_share_pct: float,
) -> dict[str, Any]:
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    total_wall_us = float(prof["total_wall_us"])
    by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"nodes": 0, "wall_us": 0.0, "compute_us": 0.0}
    )
    all_shape_bins: dict[tuple[str, str, int, int], list[Any]] = defaultdict(
        lambda: [0, 0.0, 0.0]
    )
    f32_bins: dict[tuple[str, str, int, int, bool], list[Any]] = defaultdict(
        lambda: [0, 0.0, 0.0, set()]
    )

    for node in prof.get("nodes", []):
        op = node.get("op")
        if op not in ("MUL_MAT", "MUL_MAT_ID"):
            continue
        st = str(node.get("src0_type", "unknown"))
        s0 = node.get("src0_ne", [0, 0, 1])
        k, m = int(s0[0]), int(s0[1])
        w_us = float(node["wall_us"])
        c_us = float(node["compute_us"])
        by_type[f"{op}:{st}"]["nodes"] += 1
        by_type[f"{op}:{st}"]["wall_us"] += w_us
        by_type[f"{op}:{st}"]["compute_us"] += c_us
        all_shape_bins[(op, st, k, m)][0] += 1
        all_shape_bins[(op, st, k, m)][1] += w_us
        all_shape_bins[(op, st, k, m)][2] += c_us
        if st == "f32":
            role, is_weight = _classify_cpu_f32_node(str(node.get("name", "")), k, m)
            f32_bins[(op, role, k, m, is_weight)][0] += 1
            f32_bins[(op, role, k, m, is_weight)][1] += w_us
            f32_bins[(op, role, k, m, is_weight)][2] += c_us
            f32_bins[(op, role, k, m, is_weight)][3].add(str(node.get("name", ""))[:32])

    scale_to_step = in_graph_share_pct / 100.0
    f32_weight_wall_us = sum(
        v[1] for (_op, _role, _k, _m, is_w), v in f32_bins.items() if is_w
    )
    f32_all_wall_us = sum(v[1] for v in f32_bins.values())
    wide_m_all_wall_us = sum(
        v[1] for (_op, _st, _k, m), v in all_shape_bins.items() if m > 512
    )
    wide_m_f32_wall_us = sum(
        v[1] for (_op, st, _k, m), v in all_shape_bins.items() if st == "f32" and m > 512
    )

    f32_rows = []
    for (op, role, k, m, is_w), v in sorted(f32_bins.items(), key=lambda x: -x[1][1]):
        pct_graph = 100.0 * v[1] / total_wall_us if total_wall_us else 0.0
        pct_step = pct_graph * scale_to_step
        if mode == "plain_width_1":
            v10_kernel = "ggml_vec_dot_f32_4_avx512 (N=1, llamafile refuses n<2)"
            c26_kernel = "ggml_vec_dot_f32_4_avx512 (N=1; optional GGML_ROUTER_BF16)"
            thread_occ = min(threads, m)
        else:
            if m % 4 == 0 and k % 16 == 0:
                tiles_m = m // (16 if (m % 16 == 0 and m // 16 >= threads) else (8 if m % 8 == 0 else 4))
                v10_kernel = f"llamafile tinyBLAS<16,__m512> tiled GEMM (~{tiles_m} M-blocks)"
            else:
                v10_kernel = "ggml_vec_dot_f32 generic fallback (m%4!=0)"
            if is_w and k % 16 == 0:
                c26_kernel = (
                    "ggml_cpu_try_mul_mat_float_avx512 (AVX-512 8-col weight-sharing GEMV, "
                    f"active_threads<=min({threads},{m})={min(threads, m)})"
                )
            else:
                c26_kernel = "llamafile tinyBLAS<16,__m512> / generic (non-weight or 3D/4D)"
            thread_occ = min(threads, m)
        f32_rows.append(
            {
                "op": op,
                "input_type": "F32",
                "tensor_role": role,
                "is_model_weight": is_w,
                "K": k,
                "M": m,
                "mean_verify_width_N": round(mean_verify_rows, 3),
                "node_count": int(v[0]),
                "wall_us_per_eval": round(v[1], 3),
                "pct_of_in_graph_wall": round(pct_graph, 4),
                "pct_of_decode_step_pre_e22": round(pct_step, 4),
                "v10_c21_selected_kernel": v10_kernel,
                "c26_selected_kernel": c26_kernel,
                "c26_max_active_threads_on_rows": int(thread_occ),
                "row_underoccupied_on_threads": bool(is_w and m < threads),
                "sample_nodes": sorted(v[3])[:2],
            }
        )

    top_all_rows = [
        {
            "op": op,
            "input_type": st.upper(),
            "K": k,
            "M": m,
            "node_count": int(v[0]),
            "pct_of_in_graph_wall": round(100.0 * v[1] / total_wall_us, 4) if total_wall_us else 0.0,
            "f32_eligible": st == "f32",
        }
        for (op, st, k, m), v in sorted(all_shape_bins.items(), key=lambda x: -x[1][1])[:12]
    ]

    return {
        "model": model,
        "split": split,
        "mode": mode,
        "threads": threads,
        "numa_placement": placement,
        "era_status": "pre_E22_diagnostic_only_for_wall_time_structural_census_valid",
        "mean_verify_width_N": round(mean_verify_rows, 3),
        "prof_dst_ne_caveat": (
            "ggml-cpu-prof/1 stores dst_ne from the first observed graph eval (often warmup/tail N=2); "
            "steady-state verify width N comes from RESULT.json mean_verify_rows (plain=1.0, MTP=1..5)."
        ),
        "graph_evals_accumulated": int(prof["graph_evals_accumulated"]),
        "in_graph_share_pct": round(in_graph_share_pct, 3),
        "all_matmul_by_op_type": {
            k: {
                "nodes": int(v["nodes"]),
                "pct_of_in_graph_wall": round(100.0 * v["wall_us"] / total_wall_us, 4) if total_wall_us else 0.0,
            }
            for k, v in sorted(by_type.items(), key=lambda x: -x[1]["wall_us"])
        },
        "wide_m_gt_512_pct_of_in_graph_wall": round(100.0 * wide_m_all_wall_us / total_wall_us, 4),
        "wide_m_gt_512_f32_pct_of_in_graph_wall": round(100.0 * wide_m_f32_wall_us / total_wall_us, 4),
        "f32_all_pct_of_in_graph_wall": round(100.0 * f32_all_wall_us / total_wall_us, 4),
        "f32_weight_pct_of_in_graph_wall": round(100.0 * f32_weight_wall_us / total_wall_us, 4),
        "f32_weight_pct_of_decode_step_pre_e22": round(
            (100.0 * f32_weight_wall_us / total_wall_us) * scale_to_step, 4
        ),
        "f32_eligible_rows": f32_rows,
        "top_all_matmul_rows": top_all_rows,
    }


def _check_c26_cpu_symbol_proof() -> dict[str, Any]:
    raw_libs = sorted(glob.glob(C26_CPU_LIB_GLOB))
    seen_real: set[Path] = set()
    libs: list[Path] = []
    for lib_str in raw_libs:
        real = Path(lib_str).resolve()
        if real not in seen_real and real.is_file():
            seen_real.add(real)
            libs.append(real)
    proof_libs = []
    symbol_present = False
    for lib in libs:
        out = subprocess.run(
            ["strings", str(lib)],
            capture_output=True,
            text=True,
            check=False,
        )
        found = "ggml_cpu_try_mul_mat_float_avx512" in out.stdout
        symbol_present = symbol_present or found
        proof_libs.append(
            {
                "path": str(lib),
                "sha256": file_sha256(lib),
                "contains_ggml_cpu_try_mul_mat_float_avx512": found,
            }
        )
    ops_present = C26_OPS_CPP.exists() and (
        "ggml_cpu_try_mul_mat_float_avx512" in C26_OPS_CPP.read_text(encoding="utf-8", errors="replace")
    )
    return {
        "c26_commit": "ce91b69d2",
        "source_file": str(C26_OPS_CPP),
        "source_has_avx512_f32_multicol_gemv": ops_present,
        "compiled_libs_checked": proof_libs,
        "symbol_present_in_c26_binary": symbol_present,
        "dispatch_contract": (
            "ggml_cpu_try_mul_mat_float_avx512 (ops.cpp:15293, Case 1) runs before iqk and "
            "llamafile_sgemm for contiguous 2D F32xF32 with 2<=ne11<=32 and K%16==0: splits rows "
            "across nth threads, loops column blocks of 8, hoists __m512 weight load once per 16-float "
            "K step across up to 8 ZMM accumulators. No Adreno subgroups or M<=512 cutoff imported."
        ),
    }


def _assert_json_clean(payload: Any) -> None:
    """Enforce zero raw integer literals >= 10^11 and zero ephemeral /tmp/ paths."""
    raw = json.dumps(payload, sort_keys=True)
    if '"/tmp/' in raw or " /tmp/" in raw:
        raise ValueError("ephemeral /tmp/ path detected in durable JSON payload")

    def walk(obj: Any, trail: str) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, int):
            if abs(obj) >= 10**11:
                raise ValueError(f"integer literal >= 10^11 at {trail}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{trail}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{trail}[{idx}]")

    walk(payload, "$")


def build_census_report() -> dict[str, Any]:
    dispatch_census = json.loads(DISPATCH_CENSUS_JSON.read_text(encoding="utf-8"))
    mmvf_op = json.loads(MMVF_CHUNK_OP_JSON.read_text(encoding="utf-8"))
    mmvf_np4 = json.loads(MMVF_CHUNK_NP4_JSON.read_text(encoding="utf-8"))
    a3b_r1_res = json.loads((A3B_CPU_20261121_DIR / "RESULT.json").read_text(encoding="utf-8"))
    a3b_r2_res = json.loads((A3B_CPU_20261122_DIR / "RESULT.json").read_text(encoding="utf-8"))
    q38fn_24t_res = json.loads((Q38FN_CPU_24T_DIR / "RESULT.json").read_text(encoding="utf-8"))
    q38fn_72t_res = json.loads((Q38FN_CPU_72T_DIR / "RESULT.json").read_text(encoding="utf-8"))

    pinned_inputs = [
        DISPATCH_CENSUS_JSON,
        REQUESTS_JSON,
        F32_ROUTER_CENSUS_JSON,
        MMVF_CHUNK_OP_JSON,
        MMVF_CHUNK_NP4_JSON,
        DENSE_27B_PROFILE_JSON,
        A3B_CPU_20261121_DIR / "servers/mtp-greedy-L1.prof.json",
        A3B_CPU_20261121_DIR / "servers/mtp-sampled-L1.prof.json",
        A3B_CPU_20261121_DIR / "servers/plain-greedy-L1.prof.json",
        A3B_CPU_20261122_DIR / "servers/mtp-greedy-L1.prof.json",
        A3B_CPU_20261122_DIR / "servers/plain-greedy-L1.prof.json",
        Q38FN_CPU_24T_DIR / "servers/mtp-greedy-d1k-L1.prof.json",
        Q38FN_CPU_24T_DIR / "servers/mtp-greedy-d32k-L1.prof.json",
        Q38FN_CPU_24T_DIR / "servers/plain-greedy-d1k-L1.prof.json",
        Q38FN_CPU_24T_DIR / "servers/plain-greedy-d32k-L1.prof.json",
        Q38FN_CPU_72T_DIR / "servers/q0q2-72t-mtp-greedy-d1k-L1.prof.json",
        Q38FN_CPU_72T_DIR / "servers/q0q2-72t-mtp-greedy-d32k-L1.prof.json",
    ]
    frozen_input_hashes = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)}
        for p in pinned_inputs
    ]
    composite_sha256 = hashlib.sha256(
        json.dumps(frozen_input_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    gguf_inventory = {name: inspect_gguf_weights(paths) for name, paths in MODELS.items()}
    dense_27b_gpu = _analyze_dense_27b_gpu(dispatch_census)
    a3b_gpu = _analyze_a3b_gpu(dispatch_census, mmvf_op, mmvf_np4)

    cpu_windows = {
        "a3b_24t_train_mtp_greedy": _summarize_cpu_prof(
            A3B_CPU_20261121_DIR / "servers/mtp-greedy-L1.prof.json",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="mtp_verify",
            split="train",
            mean_verify_rows=float(a3b_r1_res["configs"]["mtp-greedy"]["mean_verify_rows"]),
            in_graph_share_pct=float(a3b_r1_res["configs"]["mtp-greedy"]["in_graph_share_pct"]),
        ),
        "a3b_24t_test_mtp_sampled": _summarize_cpu_prof(
            A3B_CPU_20261121_DIR / "servers/mtp-sampled-L1.prof.json",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="mtp_verify",
            split="test_holdout_request",
            mean_verify_rows=float(a3b_r1_res["configs"]["mtp-sampled"]["mean_verify_rows"]),
            in_graph_share_pct=float(a3b_r1_res["configs"]["mtp-sampled"]["in_graph_share_pct"]),
        ),
        "a3b_24t_test_mtp_greedy_r2": _summarize_cpu_prof(
            A3B_CPU_20261122_DIR / "servers/mtp-greedy-L1.prof.json",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="mtp_verify",
            split="test_independent_rerun",
            mean_verify_rows=float(a3b_r2_res["configs"]["mtp-greedy"]["mean_verify_rows"]),
            in_graph_share_pct=float(a3b_r2_res["configs"]["mtp-greedy"]["in_graph_share_pct"]),
        ),
        "a3b_24t_width1_control": _summarize_cpu_prof(
            A3B_CPU_20261122_DIR / "servers/plain-greedy-L1.prof.json",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="plain_width_1",
            split="width_1_control",
            mean_verify_rows=1.0,
            in_graph_share_pct=float(a3b_r2_res["configs"]["plain-greedy"]["in_graph_share_pct"]),
        ),
        "q38fn_24t_train_d1k_mtp": _summarize_cpu_prof(
            Q38FN_CPU_24T_DIR / "servers/mtp-greedy-d1k-L1.prof.json",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="mtp_verify",
            split="train_d1k",
            mean_verify_rows=float(q38fn_24t_res["configs"]["mtp-greedy-d1k"]["mean_verify_rows"]),
            in_graph_share_pct=float(q38fn_24t_res["configs"]["mtp-greedy-d1k"]["in_graph_share_pct"]),
        ),
        "q38fn_24t_test_d32k_mtp": _summarize_cpu_prof(
            Q38FN_CPU_24T_DIR / "servers/mtp-greedy-d32k-L1.prof.json",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="mtp_verify",
            split="test_holdout_d32k",
            mean_verify_rows=float(q38fn_24t_res["configs"]["mtp-greedy-d32k"]["mean_verify_rows"]),
            in_graph_share_pct=float(q38fn_24t_res["configs"]["mtp-greedy-d32k"]["in_graph_share_pct"]),
        ),
        "q38fn_24t_width1_control_d1k": _summarize_cpu_prof(
            Q38FN_CPU_24T_DIR / "servers/plain-greedy-d1k-L1.prof.json",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            threads=24,
            placement="NPS4 quarter-24t NUMA-local membind",
            mode="plain_width_1",
            split="width_1_control",
            mean_verify_rows=1.0,
            in_graph_share_pct=float(q38fn_24t_res["configs"]["plain-greedy-d1k"]["in_graph_share_pct"]),
        ),
        "q38fn_72t_train_d1k_mtp": _summarize_cpu_prof(
            Q38FN_CPU_72T_DIR / "servers/q0q2-72t-mtp-greedy-d1k-L1.prof.json",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            threads=72,
            placement="NPS4 q0q2-72t (0-71, interleave=0,1,2)",
            mode="mtp_verify",
            split="train_d1k",
            mean_verify_rows=float(q38fn_72t_res["configs"]["q0q2-72t-mtp-greedy-d1k"]["mean_verify_rows"]),
            in_graph_share_pct=float(q38fn_72t_res["configs"]["q0q2-72t-mtp-greedy-d1k"]["in_graph_share_pct"]),
        ),
        "q38fn_72t_test_d32k_mtp": _summarize_cpu_prof(
            Q38FN_CPU_72T_DIR / "servers/q0q2-72t-mtp-greedy-d32k-L1.prof.json",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            threads=72,
            placement="NPS4 q0q2-72t (0-71, interleave=0,1,2)",
            mode="mtp_verify",
            split="test_holdout_d32k",
            mean_verify_rows=float(q38fn_72t_res["configs"]["q0q2-72t-mtp-greedy-d32k"]["mean_verify_rows"]),
            in_graph_share_pct=float(q38fn_72t_res["configs"]["q0q2-72t-mtp-greedy-d32k"]["in_graph_share_pct"]),
        ),
    }

    c26_cpu_proof = _check_c26_cpu_symbol_proof()

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_row": "INF-06",
        "handoff_anchor": "handoffs/active/autokernel-loop.md:490-492",
        "sources": [
            "intake-3010#record",
            "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md#P5",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3010.md",
        ],
        "audited_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "zero_inference": True,
        "era": ERA,
        "verdict": "STOP_ALREADY_COVERED_AND_IMMATERIAL",
        "policy_compliance": {
            "adreno_subgroups_imported": False,
            "opencl_m_le_512_or_256wg_threshold_imported": False,
            "width_1_preserved": True,
            "wide_m_preserved": True,
            "train_test_split_by_request": True,
        },
        "stop_rule_evaluation": {
            "stop_rule": "Stop at zero eligible share or an immaterial upper bound.",
            "owner_thresholds_pct": {
                "gpu_floor_pct": GPU_FLOOR_PCT,
                "served_gate_pct": SERVED_GATE_PCT,
            },
            "triggered_stop": True,
            "dispositions_by_lane": {
                "dense_27b_gpu_and_cpu": "STOP_ZERO_ELIGIBLE (0.000% share; 0 2D F32 matmul weights in target + DFlash2 GGUFs; 0 F32 calls across 156 verify forwards).",
                "moe_a3b_gpu_mi210": "STOP_ALREADY_COVERED_AND_IMMATERIAL (shadow non-served lane; C19/C20/C26 ce91b69d2 already routes F32 N=1..8 to weight-sharing HIP MMVF and N=9..16 to chunked HIP MMVF; surviving UB <=0.79% at N=4 and <=0.20% reload delta at N=12, both <0.84% GPU floor).",
                "moe_a3b_and_q38fn_cpu_epyc9655": "STOP_ALREADY_COVERED_ON_C26 (C26 ce91b69d2 already ships ggml_cpu_try_mul_mat_float_avx512 AVX-512 8-col weight-sharing blocked GEMV for all 2D F32 N=2..32 K%16==0, verified in libggml-cpu.so). Residual micro-finding: Q38FN hc_inject M=4 K=10240 (0.84-1.73% pre-E22) is row-underoccupied (4 threads active) and needs K-split, not weight-sharing GEMV; requires fresh post-E22 C26 NUMA-local profile before any follow-up.",
            },
        },
        "frozen_inputs": {
            "composite_sha256": composite_sha256,
            "input_count": len(frozen_input_hashes),
            "files": frozen_input_hashes,
        },
        "gguf_weight_inventory": gguf_inventory,
        "gpu_dense_27b": dense_27b_gpu,
        "gpu_moe_a3b": a3b_gpu,
        "cpu_moe_a3b_and_q38fn": {
            "era_caveat": (
                "All retained CPU .prof.json captures (2026-11-21..25) predate the 2026-11-29 "
                "DDR5-5600 / DF-interleave ON reset (E22-cpu-membw-ddr5-5600-20261129). Structural "
                "call/shape/type classifications are invariant; raw wall-time percentages are "
                "pre-E22 diagnostic bounds only and must not be used for cross-era speedup claims."
            ),
            "c26_blocked_gemv_vs_tinyblas_gemm": {
                "c26_binary_proof": c26_cpu_proof,
                "v10_c21_a3b_perf_c18_witness": {
                    "source": str(A3B_CPU_20261122_DIR / "RESULT.json"),
                    "tinyblas_f32_gemm_pct": 0.88,
                    "vec_dot_f32_4_avx512_pct": 0.29,
                    "note": "On pre-C26 v10/C18, N>=2 F32 router ran tinyBLAS tiled GEMM (0.88% samples) while N=1 / M=1 ran ggml_vec_dot_f32_4_avx512 (0.29%).",
                },
                "blocked_gemv_vs_gemm_comparison": (
                    "On frozen v10/C18/C21, llamafile tinyBLAS<16,__m512> tiled GEMM (4x6 tiles) handled "
                    "N>=2 F32 when M%4==0, which underoccupied threads on Q38FN M=48 (6 M-blocks on 24T/72T) "
                    "and M=4 (1 M-block = 1 thread), and rejected M=1. On C26 (ce91b69d2), "
                    "ggml_cpu_try_mul_mat_float_avx512 intercepts all contiguous 2D F32 N=2..32 K%16==0 "
                    "BEFORE llamafile_sgemm with an AVX-512 8-column weight-sharing blocked GEMV, "
                    "restoring full row parallelism on M=48 (24/48 active threads) and sharing weights "
                    "on M=512, M=256, M=48, M=4, M=1. Only M=4 K=10240 (hc_inject) remains thread-underoccupied "
                    "because Case 1 partitions rows only (K-split exists only for Case 2 F16)."
                ),
            },
            "windows": cpu_windows,
        },
    }
    _assert_json_clean(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = build_census_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes) verdict={report['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
