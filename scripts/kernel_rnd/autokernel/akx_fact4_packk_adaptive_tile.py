"""KRN-HIP-FACT4-PACKK-AND-ADAPTIVE-TILE-1: off-GPU prototype (pure CPU).

Group-aligned factored affine dequant (vLLM #74496), PACK_K byte-interleaved
loads (#75117), adaptive routed M-row tiles (#74827).  Native EXL3 trellis
codebooks are a negative control and are never dispatched as affine nibbles.
Never touches a GPU; the optional .hip microbench is compiled offline only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

FP16_BASE_BITS, FP16_BASE = 0x6400, 1024
BF16_BASE_BITS, BF16_BASE = 0x4300, 128
GROUPS = (64, 128)
M_TILE_FLOOR = 16
FORMATS = {"fp16": (FP16_BASE_BITS, FP16_BASE), "bf16": (BF16_BASE_BITS, BF16_BASE)}
AFFINE_FORMATS = ("awq_int4_affine", "gptq_int4_affine")


def _f32(x):
    return np.float32(x)


def biased_nibble(nib: np.ndarray, fmt: str) -> np.ndarray:
    """RegDequant_VGPR: OR nibble into low mantissa of base bits -> value base+nib."""
    bits, _ = FORMATS[fmt]
    n = np.asarray(nib, dtype=np.uint32) & 0xF
    if fmt == "fp16":
        return (n | bits).astype(np.uint16).view(np.float16).astype(np.float32)
    return ((n | bits) << 16).astype(np.uint32).view(np.float32)  # bf16 -> f32 widen


def unpack_byte(byte: np.ndarray):
    """low nibble = even K, high nibble = odd K."""
    b = np.asarray(byte, dtype=np.uint32)
    return b & 0xF, (b >> 4) & 0xF


def decode_corrected(byte, zp, fmt: str):
    """Bias-corrected decode: (base+q) - (base+zp) == q - zp, exact in fp32."""
    _, base = FORMATS[fmt]
    lo, hi = unpack_byte(byte)
    zpb = _f32(base) + np.asarray(zp, dtype=np.float32)
    return biased_nibble(lo, fmt) - zpb, biased_nibble(hi, fmt) - zpb


def pack_zero_points(zp_cols: np.ndarray) -> np.ndarray:
    """Zero point nibble is selected by OUTPUT-COLUMN parity (not K parity)."""
    z = np.asarray(zp_cols, dtype=np.uint8)
    return (z[0::2] | (z[1::2] << 4)).astype(np.uint8)


def unpack_zero_point(zp_packed: np.ndarray, col: int) -> int:
    b = int(zp_packed[col // 2])
    return (b >> 4) & 0xF if col & 1 else b & 0xF


def interleave_packk(packed: np.ndarray) -> np.ndarray:
    """Half-width byte load -> original K order [lo0,hi0,lo1,hi1,...]."""
    lo, hi = unpack_byte(packed)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2], out[..., 1::2] = lo, hi
    return out


def group_dot_eager(a, q, zp, scale, fmt="fp16"):
    """Eager: dequantise every element (q - zp) before the dot, fp32 ordered."""
    acc = _f32(0)
    for ak, qk in zip(a, q):
        acc = _f32(acc + _f32(ak) * _f32(_f32(qk) - _f32(zp)))
    return _f32(_f32(scale) * acc)


def group_dot_deferred(a, q, zp, scale, fmt="fp16"):
    """Deferred: sc * (sum a*(base+q) - (base+zp)*sum a), separately rounded fp32."""
    _, base = FORMATS[fmt]
    dot, rs = _f32(0), _f32(0)
    for ak, qk in zip(a, q):
        dot = _f32(dot + _f32(ak) * _f32(base + int(qk)))
        rs = _f32(rs + _f32(ak))
    corr = _f32(_f32(base + int(zp)) * rs)
    return _f32(_f32(scale) * _f32(dot - corr))


def cancellation_fixture(group: int = 128):
    a = np.zeros(group, np.float32)
    q = np.zeros(group, np.uint8)
    a[0], a[1] = 1.0, 2.0**-18
    q[0], q[1] = 8, 9
    q[2:] = 8
    return a, q, 8, 1.0


def run_cancellation(group: int = 128) -> dict:
    a, q, zp, sc = cancellation_fixture(group)
    ref = float(2.0**-18)
    out = {"reference": ref, "eager": float(group_dot_eager(a, q, zp, sc))}
    for fmt in FORMATS:
        d = float(group_dot_deferred(a, q, zp, sc, fmt))
        out[f"deferred_{fmt}"] = d
        out[f"deferred_{fmt}_rel_err"] = abs(d - ref) / ref
    return out


# ---- PACK_K dispatch ------------------------------------------------------
@dataclass(frozen=True)
class PackKDecision:
    eligible: bool
    path: str
    reason: str


def packk_dispatch(*, K, group, row_stride_bytes, base_offset_bytes=0, inner_stride=1,
                   k_valid=None, fmt="awq_int4_affine", align=16) -> PackKDecision:
    """Eligibility for half-width PACK_K loads; every miss falls back to generic."""
    def no(r):
        return PackKDecision(False, "generic", r)
    if fmt not in AFFINE_FORMATS:
        return no(f"non-affine-format:{fmt}")
    if group not in GROUPS:
        return no("group-not-64-128")
    if K <= 0 or K % group:
        return no("partial-group-K")
    if k_valid is not None and k_valid != K:
        return no("k-tail-padded")
    if inner_stride != 1:
        return no("non-unit-inner-stride")
    if base_offset_bytes % align:
        return no("misaligned-base-offset")
    if row_stride_bytes < K // 2:
        return no("stride-smaller-than-packed-extent")
    if row_stride_bytes % align:
        return no("odd-or-unaligned-row-stride")
    return PackKDecision(True, "packk", "ok")


def packk_dispatch_both(proj1: dict, proj2: dict) -> tuple[PackKDecision, PackKDecision]:
    """Each projection decides independently (second projection's K may differ)."""
    return packk_dispatch(**proj1), packk_dispatch(**proj2)


# ---- adaptive M tile ------------------------------------------------------
def m_tile_ladder(full: int = 64, floor: int = M_TILE_FLOOR) -> list[int]:
    if full < floor or full & (full - 1):
        raise ValueError("full tile must be a power of two >= floor")
    out, t = [], full
    while t >= floor:
        out.append(t)
        t //= 2
    return out[::-1]


def adaptive_m_tile(last_valid_row: int, full: int = 64, floor: int = M_TILE_FLOOR,
                    configured: int | None = None) -> int:
    """Smallest ladder tile covering last_valid_row+1 rows; configured override wins."""
    if configured is not None:
        return configured
    need = last_valid_row + 1
    if need > full:
        raise ValueError("routed rows exceed full tile")
    for t in m_tile_ladder(full, floor):
        if t >= need:
            return t
    return full


# ---- EXL3 negative control ------------------------------------------------
def affine_dispatch(fmt: str) -> str:
    if fmt.startswith("exl3") or "trellis" in fmt:
        raise ValueError(f"EXL3 trellis codebook is not affine nibble: {fmt}")
    if fmt not in AFFINE_FORMATS:
        raise ValueError(f"unsupported format: {fmt}")
    return "affine_nibble"


# ---- offline gfx90a microbench -------------------------------------------
HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>
// Deferred-correction group dot: one thread per output column, PACK_K byte loads.
template <int GROUP>
__global__ void fact4_packk_deferred(const uint8_t* __restrict__ w, const float* __restrict__ a,
    const float* __restrict__ sc, const uint8_t* __restrict__ zp, float* __restrict__ out,
    int K, int N) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const uint8_t* row = w + (size_t)n * (K / 2);
  float zpb = 1024.0f + (float)((zp[n >> 1] >> ((n & 1) * 4)) & 0xF);
  float acc = 0.f;
  for (int g = 0; g < K; g += GROUP) {
    float dot = 0.f, rs = 0.f;
    for (int k = 0; k < GROUP; k += 2) {
      uint8_t b = row[(g + k) >> 1];
      uint16_t lo = 0x6400 | (b & 0xF), hi = 0x6400 | (b >> 4);
      float wl = (float)__builtin_bit_cast(_Float16, lo), wh = (float)__builtin_bit_cast(_Float16, hi);
      float a0 = a[g + k], a1 = a[g + k + 1];
      dot = __builtin_fmaf(a0, wl, dot); dot = __builtin_fmaf(a1, wh, dot); rs += a0 + a1;
    }
    acc += sc[(size_t)n * (K / GROUP) + g / GROUP] * (dot - zpb * rs);
  }
  out[n] = acc;
}
template __global__ void fact4_packk_deferred<64>(const uint8_t*, const float*, const float*, const uint8_t*, float*, int, int);
template __global__ void fact4_packk_deferred<128>(const uint8_t*, const float*, const float*, const uint8_t*, float*, int, int);
"""


def offline_hipcc(workdir: str, hipcc: str = "/opt/rocm/bin/hipcc") -> dict:
    """Compile-only (no device init). Returns VGPR/scratch parsed from remarks."""
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, "fact4_packk.hip")
    with open(src, "w") as f:
        f.write(HIP_SRC)
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
    r = subprocess.run([hipcc, "-O3", "--offload-arch=gfx90a", "-c", src, "-o",
                        os.path.join(workdir, "fact4_packk.o"),
                        "-Rpass-analysis=kernel-resource-usage"],
                       capture_output=True, text=True, env=env, timeout=300)
    txt = r.stderr
    res = {"returncode": r.returncode, "kernels": {}}
    cur = None
    for line in txt.splitlines():
        m = re.search(r"Function Name: (\S+)", line)
        if m:
            cur = res["kernels"].setdefault(m.group(1), {})
        m = re.search(r"remark: .*?(VGPRs|ScratchSize|AGPRs|SGPRs|Occupancy)\w*(?: \[bytes/lane\])?: (\d+)", line)
        if m and cur is not None:
            cur[m.group(1)] = int(m.group(2))
    if r.returncode:
        res["stderr_tail"] = txt[-500:]
    return res


if __name__ == "__main__":
    out = {"cancellation": {str(g): run_cancellation(g) for g in GROUPS}}
    if len(sys.argv) > 1:
        out["hipcc"] = offline_hipcc(sys.argv[1])
    print(json.dumps(out, indent=1))
