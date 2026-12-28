#!/usr/bin/env python3
"""PixRenderer (573aeb68, Apache-2.0) ROCm 6.2 preflight + bounded MI210 screen.

Phase A: op/contract preflight (CPU FP32 reference; device with --device cuda).
Phase B: <=30 GPU-min screen, ONLY with --run-gpu-screen (never default,
never under --cpu-only/--dry-run).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

PIXRENDERER_COMMIT = "573aeb6800fb990bac25380843b2f290cd4667fd"
WIDTH, HEADS, HEAD_DIM = 3072, 24, 128
GRID_H, GRID_W = 22, 40  # 1280x704 patched latent grid
TOKENS_PER_FRAME = GRID_H * GRID_W  # 880
GPU_BUDGET_S = 30 * 60
BLOCK_LATENCY_GATE_S = 3.0
PASS_GATE = 10
HELD_OUT = 12
CALIB = 6
INITIAL_FRAMES, BLOCK_FRAMES = 9, 12


# ---------------------------------------------------------------- Phase A ops
def op_sdpa(device: str, dtype: torch.dtype) -> dict:
    n = 2 * TOKENS_PER_FRAME // 8  # reduced seq for preflight speed
    q, k, v = (torch.randn(1, HEADS, n, HEAD_DIM, device=device, dtype=dtype) for _ in range(3))
    out = F.scaled_dot_product_attention(q, k, v)
    return {"shape": list(out.shape), "finite": bool(torch.isfinite(out.float()).all())}


def op_conv(device: str, dtype: torch.dtype) -> dict:
    c2 = torch.nn.Conv2d(3, 16, 3, padding=1).to(device, dtype)
    c3 = torch.nn.Conv3d(4, 8, 3, padding=1).to(device, dtype)
    y2 = c2(torch.randn(2, 3, 32, 32, device=device, dtype=dtype))
    y3 = c3(torch.randn(1, 4, 5, 16, 16, device=device, dtype=dtype))
    return {"conv2d": list(y2.shape), "conv3d": list(y3.shape),
            "finite": bool(torch.isfinite(y2.float()).all() and torch.isfinite(y3.float()).all())}


def op_grid_sample(device: str, dtype: torch.dtype) -> dict:
    img = torch.randn(1, 3, 32, 48, device=device, dtype=torch.float32)
    flow = torch.zeros(1, 32, 48, 2, device=device, dtype=torch.float32)
    ident = F.grid_sample(img, flow, mode="bilinear", align_corners=True)
    # identity grid must reproduce the image
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 32, device=device),
                            torch.linspace(-1, 1, 48, device=device), indexing="ij")
    grid = torch.stack([xs, ys], -1)[None]
    same = F.grid_sample(img, grid, mode="bilinear", align_corners=True)
    up = F.interpolate(img, scale_factor=2, mode="bilinear", align_corners=False)
    with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
        ro = torch.nn.Conv2d(3, 3, 1).to(device)(same)
    return {"identity_maxerr": float((same - img).abs().max()), "up": list(up.shape),
            "zero_flow": list(ident.shape), "readout_dtype": str(ro.dtype)}


def op_bf16_fp32(device: str, dtype: torch.dtype) -> dict:
    tf = torch.nn.Linear(64, 64).to(device, torch.bfloat16)
    ro = torch.nn.Conv2d(3, 3, 1).to(device, torch.float32)
    y = tf(torch.randn(2, 64, device=device, dtype=torch.bfloat16))
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        z = ro(torch.randn(1, 3, 8, 8, device=device))
    return {"tf_weight": str(tf.weight.dtype), "readout_weight": str(ro.weight.dtype),
            "tf_out": str(y.dtype), "readout_out": str(z.dtype)}


def rotary_table(n: int, dim: int, device: str, theta: float = 10000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim))
    t = torch.arange(n, device=device, dtype=torch.float64)
    return torch.polar(torch.ones(n, dim // 2, device=device, dtype=torch.float64),
                       torch.outer(t, inv))


def op_complex_rotary(device: str, dtype: torch.dtype) -> dict:
    tab = rotary_table(16, HEAD_DIM, device)
    x = torch.randn(1, HEADS, 16, HEAD_DIM, device=device, dtype=torch.float32)
    xc = torch.view_as_complex(x.double().reshape(1, HEADS, 16, HEAD_DIM // 2, 2))
    y = torch.view_as_real(xc * tab).flatten(-2)
    return {"table_dtype": str(tab.dtype), "out": list(y.shape),
            "norm_preserved": bool(torch.allclose(y.norm(dim=-1), x.double().norm(dim=-1), atol=1e-9))}


class RotaryEmbeddingTime:
    """Dynamic time table that doubles capacity when exceeded."""

    def __init__(self, dim: int = HEAD_DIM, capacity: int = 8, device: str = "cpu"):
        self.dim, self.device, self.capacity = dim, device, capacity
        self.table = rotary_table(capacity, dim, device)
        self.growths: list[int] = []

    def ensure(self, n: int) -> torch.Tensor:
        while n > self.capacity:
            self.capacity *= 2
            self.table = rotary_table(self.capacity, self.dim, self.device)
            self.growths.append(self.capacity)
        return self.table[:n]

    def nbytes(self) -> int:
        return self.table.numel() * self.table.element_size()


def op_rotary_growth(device: str, dtype: torch.dtype) -> dict:
    r = RotaryEmbeddingTime(capacity=8, device=device)
    sizes = []
    for n in (4, 8, 9, 16, 17, 40):
        r.ensure(n)
        sizes.append(r.nbytes())
    mem = stream_memory_bytes()
    return {"growths": r.growths, "aux_bytes": sizes, "monotone": sizes == sorted(sizes),
            "stream_memory_bytes": mem}


# ------------------------------------------------------------- StreamMemory
def stream_memory_tokens(b: int = 3, r: int = 9) -> int:
    return (1 + 2 * b + 2 * (r + b)) * TOKENS_PER_FRAME


def stream_memory_shape(b: int = 3, r: int = 9) -> list[int]:
    return [1, HEADS, stream_memory_tokens(b, r), HEAD_DIM]


def stream_memory_bytes(b: int = 3, r: int = 9, layers: int = 1, dtype_bytes: int = 2,
                        kv: int = 2) -> int:
    n = 1
    for d in stream_memory_shape(b, r):
        n *= d
    return n * dtype_bytes * kv * layers


PHASE_A_OPS = {
    "sdpa_head_dim_128": op_sdpa,
    "conv2d_conv3d": op_conv,
    "grid_sample": op_grid_sample,
    "bf16_weights_fp32_readout": op_bf16_fp32,
    "fp64_complex_rotary": op_complex_rotary,
    "rotary_time_growth": op_rotary_growth,
}


def run_phase_a(device: str = "cpu") -> dict:
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    res: dict = {"device": device, "dtype": str(dtype), "ops": {}, "ok": True}
    for name, fn in PHASE_A_OPS.items():
        try:
            res["ops"][name] = {"ok": True, **fn(device, dtype)}
        except Exception as e:  # clean halt on first unsupported op
            res["ops"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            res["ok"] = False
            res["halted_on"] = name
            break
    return res


# ---------------------------------------------------------------- Phase B
class HaltError(RuntimeError):
    pass


def classify_halt(exc: BaseException) -> str:
    msg = str(exc).lower()
    if "out of memory" in msg or isinstance(exc, torch.OutOfMemoryError):
        return "oom"
    if isinstance(exc, NotImplementedError) or "not implemented" in msg or "not supported" in msg:
        return "unsupported_op"
    return "error"


def evaluate_screen(clips: list[dict], elapsed_s: float = 0.0, halted: str | None = None) -> dict:
    """clips: {id, split, boundary_9, boundary_12, block_latency_s:[...], preserved, peak_hbm_gb}"""
    held = [c for c in clips if c.get("split") == "held_out"]
    steady = [t for c in clips for t in c.get("block_latency_s", [])[1:]]
    worst = max(steady) if steady else None
    preserved = sum(1 for c in held if c.get("preserved"))
    boundary_ok = all(c.get("boundary_9") == 1 and c.get("boundary_12", 0) >= 1 for c in clips)
    verdict = {
        "n_calib": sum(1 for c in clips if c.get("split") == "calib"),
        "n_held": len(held),
        "preserved": preserved,
        "pass_preserve": len(held) == HELD_OUT and preserved >= PASS_GATE,
        "worst_steady_block_s": worst,
        "pass_latency": worst is not None and worst <= BLOCK_LATENCY_GATE_S,
        "pass_boundary": bool(clips) and boundary_ok,
        "peak_hbm_gb": max((c.get("peak_hbm_gb", 0.0) for c in clips), default=0.0),
        "elapsed_s": elapsed_s,
        "over_budget": elapsed_s > GPU_BUDGET_S,
        "halted": halted,
    }
    verdict["pass"] = (halted is None and not verdict["over_budget"] and verdict["pass_preserve"]
                       and verdict["pass_latency"] and verdict["pass_boundary"])
    return verdict


def run_phase_b(device: str, max_s: float = GPU_BUDGET_S) -> dict:  # pragma: no cover (GPU)
    """Skeleton driver: real PixRenderer inference hooks in at `_render_clip`."""
    t0 = time.monotonic()
    clips: list[dict] = []
    halted = None
    for i in range(CALIB + HELD_OUT):
        if time.monotonic() - t0 > max_s:
            halted = "watchdog"
            break
        try:
            clips.append(_render_clip(i, "calib" if i < CALIB else "held_out", device))
        except Exception as e:
            halted = classify_halt(e)
            break
    return evaluate_screen(clips, time.monotonic() - t0, halted)


def _render_clip(i: int, split: str, device: str) -> dict:  # pragma: no cover
    raise NotImplementedError("PixRenderer pipeline not wired; fill in during quiet window")


def dry_run_receipt() -> dict:
    return {
        "commit": PIXRENDERER_COMMIT, "mode": "dry_run", "gpu_executed": False,
        "protocol": {"clips": {"calib": CALIB, "held_out": HELD_OUT}, "resolution": "1280x704",
                     "initial_frames": INITIAL_FRAMES, "block_frames": BLOCK_FRAMES,
                     "steps": 4, "b": 3, "r": 9, "budget_gpu_min": 30,
                     "latency_gate_s": BLOCK_LATENCY_GATE_S, "pass_gate": f">={PASS_GATE}/{HELD_OUT}"},
        "stream_memory_shape": stream_memory_shape(),
        "stream_memory_gib_per_layer": stream_memory_bytes() / 2**30,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-gpu-screen", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    device = "cpu" if (a.cpu_only or a.dry_run) else a.device
    receipt = dry_run_receipt()
    receipt["phase_a"] = run_phase_a(device)
    if a.run_gpu_screen and not (a.cpu_only or a.dry_run) and device != "cpu":
        receipt["mode"] = "gpu_screen"
        receipt["gpu_executed"] = True
        receipt["phase_b"] = run_phase_b(device)
    txt = json.dumps(receipt, indent=2, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt)
    else:
        print(txt)
    return 0 if receipt["phase_a"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
