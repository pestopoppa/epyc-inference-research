"""Shared census kernel keys fixtures."""

from __future__ import annotations


def _trace(row="ak-c18-27b-df2-v5i-trace-gpu-x"):
    top = [{"name": "void rms_norm_f32<1024, true, false, false>(float const*, float*, int, long", "grid_wg": "8192x1x1x1024",
            "mean_us": 6.0, "count_per_seg": 122.2, "ms_per_seg": 0.75},
           {"name": "void rms_norm_f32<256, true, false, false>(float const*, float*)", "grid_wg": "1024x8x1x256",
            "mean_us": 4.6, "count_per_seg": 15.0, "ms_per_seg": 0.07},
           {"name": "void unary_gated_op_kernel<&(op_silu(float)), float>(float const*)", "grid_wg": "139264x1x1x256",
            "mean_us": 4.5, "count_per_seg": 60.6, "ms_per_seg": 0.27}]
    by = {"verify": {"gpu_ms_per_seg": 10.0, "top": top}, "draft": {"gpu_ms_per_seg": 1.0, "top": top}}
    return {"row": row, "summary": {"trace": {"tr-V-r0": {"arm": "V", "by_class": by}}}}
