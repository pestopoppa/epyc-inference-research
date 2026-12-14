"""Active bytes M_step(T, C), three-ceiling roofline and two-tier efficiency target."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .gguf_reader import load_model_spec, to_m_step_spec

CENSUS_PATH = Path(__file__).resolve().parents[1] / "autokernel/loop/census/mi210_bandwidth_census.json"

MI210 = {"sheet": 1638.0, "achievable": 1433.0, "conservative": 1250.0}
MI210_COMPUTE_TF = {"practical": 80.0, "best_measured_exl3": 82.42, "hipblas_fp16": 78.78}
MI210_GEMV_MEASURED_GBPS = 1251.7
MI210_SMALL_GEMV_LATENCY_GBPS = {"2048x2048": 271.0, "2048x5120": 502.0, "5120x5120": 781.0}
MI210_LAUNCH_US = 3.4
CPU_GBPS = {"cpu_24t": 124.0, "cpu_48t": 249.0,
            "cpu_96t_local": 539.3, "cpu_96t_interleaved": 485.9}

# Bytes per element (block bytes / block elements).
QUANT_BYTES = {
    "F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8_0": 34 / 32, "Q8_1": 36 / 32,
    "Q4_0": 18 / 32, "Q4_K": 18 / 32, "Q5_K": 22 / 32, "Q6_K": 26 / 32,
    "IQ4_XS": 136 / 256, "MXFP4": 17 / 32,
}

# alpha_MI210 priors by regime (runbook v1.0 §2.4): R1 single-request, R2 d32k-d128k.
ALPHA_MI210 = {"dense": {"R1": 1.24, "R2": 1.10}, "moe": {"R1": 0.55, "R2": 0.50},
               "hybrid_gdn_hc": {"R1": 0.69, "R2": 0.50},
               "longctx_fa_op": {"R1": None, "R2": 1.17}}
CUDA_REF_BANDS = {"dense": (0.70, 0.80), "moe": (0.60, 0.72),
                  "hybrid_gdn_hc": (0.60, 0.72), "longctx_fa_op": (0.75, 0.85)}


def compute_multidevice_m_step(devices: list[dict], host_bytes: float = 0.0,
                               h2d_bytes: float = 0.0, d2h_bytes: float = 0.0,
                               peer_bytes: float = 0.0) -> dict:
    """Explicit active-byte vector; mirrored bytes count on each consuming device.

    Device records use device/id and sharded_bytes, mirrored_bytes,
    selected_kv_bytes, indexer_bytes, state_bytes, distinct_expert_bytes.
    Transfer scalars are directional aggregate bytes, never added to M_HBM.
    """
    def byte_count(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("active bytes must be finite and non-negative")
        return float(value)

    hbm, detail, warnings = {}, [], []
    for i, device in enumerate(devices):
        key = str(device.get("device", device.get("id", i)))
        if key in hbm:
            raise ValueError(f"duplicate device: {key}")
        parts = {k: byte_count(device.get(k, 0)) for k in (
            "sharded_bytes", "mirrored_bytes", "selected_kv_bytes", "indexer_bytes",
            "state_bytes", "distinct_expert_bytes")}
        hbm[key] = sum(parts.values())
        source = device.get("distinct_expert_bytes_source", "unspecified")
        if source == "synthetic_bench":
            warnings.append(f"C8: device {key} synthetic MoE active bytes require real-text calibration")
        detail.append({"device": key, **parts, "M_HBM": hbm[key],
                       "distinct_expert_bytes_source": source})
    return {"M_HBM": hbm, "devices": detail, "M_host": byte_count(host_bytes),
            "M_H2D": byte_count(h2d_bytes), "M_D2H": byte_count(d2h_bytes),
            "M_peer": byte_count(peer_bytes), "warnings": warnings}


def quant_bytes(name: str) -> float:
    try:
        return QUANT_BYTES[name.upper()]
    except KeyError:
        raise ValueError(f"unknown quant type: {name}") from None


def read_census(path: Path | None = None) -> dict:
    """MI210 ceilings, with the sheet value taken from the census when present."""
    path = Path(path or CENSUS_PATH)
    out = {"mi210": dict(MI210), "census_used": False, "census_cpu_ceiling_gbps": None}
    if path.is_file():
        data = json.loads(path.read_text())
        if data.get("ceiling_gbps"):
            out["mi210"]["sheet"] = float(data["ceiling_gbps"])
            out["census_used"] = True
        # Reported only: the runbook's E22 constants stay authoritative.
        out["census_cpu_ceiling_gbps"] = data.get("cpu", {}).get("ceiling_gbps")
    return out


def expected_unique_experts(n_experts: int, k: int, batch_T: int) -> float:
    return n_experts * (1.0 - (1.0 - k / n_experts) ** batch_T)


def compute_m_step(spec: dict, batch_T: int = 1, ctx_C: int = 1024) -> dict:
    """Bytes touched by one step. KV counts reads over ctx_C (new-token writes excluded)."""
    basis = []
    if "dense_weight_bytes" in spec:
        dense = float(spec["dense_weight_bytes"])
    else:
        dense = spec.get("dense_params", 0) * quant_bytes(spec.get("dense_quant", "Q8_0"))
    basis.append("dense weights once per step")

    moe = 0.0
    if "moe_weight_bytes" in spec:
        moe = float(spec["moe_weight_bytes"])
        basis.append("moe explicit override")
    elif spec.get("expert_params"):
        unique = spec.get("moe_unique_experts_override")
        if unique is None:
            unique = expected_unique_experts(
                spec["n_experts"], spec["active_experts_per_tok"], batch_T)
        # expert_params is per expert per MoE layer.
        moe = (unique * spec["expert_params"] * spec["n_moe_layers"]
               * quant_bytes(spec.get("expert_quant", "Q8_0")))
        basis.append(f"moe E_union={unique:.3f}")

    kv = 0.0
    n_attn = spec.get("n_attn_layers", 0)
    if n_attn:
        topk = spec.get("sparse_kv_topk")
        depth = min(ctx_C, topk) if topk else ctx_C
        per_pos = spec["n_head_kv"] * spec["head_dim"] * (
            quant_bytes(spec.get("kv_quant_k", "F16"))
            + quant_bytes(spec.get("kv_quant_v", "F16")))
        kv = batch_T * n_attn * depth * per_pos
        basis.append(f"kv reads depth={depth} over {n_attn} attn layers")

    recurrent = (2 * batch_T * spec.get("n_recurrent_layers", 0)
                 * spec.get("recurrent_state_elems", 0)
                 * quant_bytes(spec.get("recurrent_state_quant", "F32")))
    basis.append("recurrent state read+write per T")

    if "activation_bytes_per_tok" in spec:
        act = batch_T * float(spec["activation_bytes_per_tok"])
    else:
        act = batch_T * spec.get("n_layers", 0) * spec.get("hidden_dim", 0) * 2 * 4
    basis.append("activations F32 read+write per layer unless overridden")

    parts = {"dense_weight_bytes": dense, "moe_weight_bytes": moe, "kv_bytes": kv,
             "recurrent_state_bytes": recurrent, "activation_bytes": act}
    total = sum(parts.values())
    if total <= 0:
        raise ValueError("spec yields zero active bytes")
    return {**parts, "total_bytes": total, "byte_basis": "; ".join(basis)}


def lane_ceilings(lane: str, b_sust_override: float | None = None,
                  ceiling_mode: str = "conservative") -> dict:
    if ceiling_mode not in MI210:
        raise ValueError(f"unknown ceiling_mode: {ceiling_mode}")
    if lane == "mi210":
        ceilings = read_census()["mi210"]
        if b_sust_override is not None:
            ceilings[ceiling_mode] = float(b_sust_override)
        return ceilings
    if lane not in CPU_GBPS:
        raise ValueError(f"unknown lane: {lane}")
    # A CPU lane has one measured number; a live read-sum replaces it.
    value = float(b_sust_override if b_sust_override is not None else CPU_GBPS[lane])
    return {"sheet": value, "achievable": value, "conservative": value}


def compute_roofline(m_step_bytes: float, steps_per_s: float, lane: str,
                     ceiling_mode: str = "conservative",
                     b_sust_override: float | None = None) -> dict:
    c = lane_ceilings(lane, b_sust_override, ceiling_mode)
    achieved = m_step_bytes * steps_per_s / 1e9
    return {
        "achieved_gbps": achieved,
        "eff_conservative": achieved / c["conservative"],
        "eff_achievable": achieved / c["achievable"],
        "eff_sheet": achieved / c["sheet"],
        "bw_floor_us": m_step_bytes / (c[ceiling_mode] * 1e9) * 1e6,
        "impossible_flag": achieved > c["sheet"] * 1.05,
    }


def compute_target_efficiency(arch_class: str, regime: str, peer_eff: float | None = None,
                              cuda_ref_band: tuple[float, float] | None = None) -> dict:
    """Peer target if known; otherwise CUDA band (default per arch) times alpha prior."""
    if peer_eff is not None:
        return {"tier": "PRIMARY_PEER", "target_eff": 0.90 * peer_eff,
                "rough_prior_never_overrides_skip_rule": False}
    if regime not in ("R1", "R2"):
        raise ValueError(f"unknown regime: {regime}")
    alpha = ALPHA_MI210[arch_class][regime]
    ref = CUDA_REF_BANDS[arch_class] if cuda_ref_band is None else cuda_ref_band
    band = None if alpha is None else [x * alpha for x in ref]
    return {"tier": "NOVEL_CUDA_PRIOR", "alpha_mi210": alpha, "target_eff": band,
            "rough_prior_never_overrides_skip_rule": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--spec", type=Path)
    src.add_argument("--gguf", type=Path, help="GGUF file (first shard if split)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--lane", default="mi210", choices=["mi210", *CPU_GBPS])
    ap.add_argument("--steps-per-s", type=float)
    ap.add_argument("--ceiling-mode", default="conservative", choices=list(MI210))
    ap.add_argument("--b-sust", type=float)
    a = ap.parse_args(argv)
    model = load_model_spec(a.gguf) if a.gguf else None
    spec = to_m_step_spec(model) if model else json.loads(a.spec.read_text())
    out = {"m_step": compute_m_step(spec, a.batch, a.ctx)}
    if model:
        total = out["m_step"]["total_bytes"]
        ceilings = lane_ceilings(a.lane, a.b_sust, a.ceiling_mode)
        out["model_spec"] = model
        out["ceilings"] = {k: {"gbps": v, "bw_floor_us": total / v / 1e3,
                               "max_steps_per_s": v * 1e9 / total}
                           for k, v in ceilings.items()}
    if a.steps_per_s is not None:
        out["roofline"] = compute_roofline(out["m_step"]["total_bytes"], a.steps_per_s,
                                           a.lane, a.ceiling_mode, a.b_sust)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
