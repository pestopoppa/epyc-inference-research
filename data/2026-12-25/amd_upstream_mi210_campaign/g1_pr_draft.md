# HIP: Q8_0 SET_ROWS one-lane-per-element kernel for small row counts (CDNA)

**Scope:** `ggml/src/ggml-cuda/set-rows.cu` only (HIP-guarded `#if defined(GGML_USE_HIP)`); CUDA path unchanged.

## What
For `GGML_TYPE_Q8_0` destinations, SET_ROWS currently runs one thread per 32-element Q8_0 block. On CDNA2 that
leaves most of a 64-wide wavefront idle for decode-sized writes (KV-cache append). This PR adds
`k_set_rows_quant_q8_0_lane`: one 32-lane group per Q8_0 block, one element per lane, with a warp max-reduction for
the scale. It is used only when `blocks <= GGML_SET_ROWS_Q8_0_LANE_MAX_BLOCKS` (6144). Above that, the existing kernel
is kept because it is faster there. The math (amax, `d = amax/127`, `roundf(x/d)`) is the same as
`quantize_f32_q8_0_block`, and max is order-independent, so the output is **bit-exact**.

## Upstream base and toolchain status (please read)
- Upstream HEAD at time of testing: `0376b39f91ade6d482b3a863771cb18114c6fa9e` (2026-12-25T07:43:19-08:00). The patch
  `g1_set_rows_upstream_head.diff` applies cleanly to HEAD.
- **HEAD was not built here.** This host has ROCm 6.2.0-66 (HIP 6.2.41133-dd7f95766, AMD clang 18.0.0git roc-6.2.0 24292).
  HEAD requires ROCm/HIP >= 6.3: FAIL: ggml/src/ggml-hip/CMakeLists.txt:55 'At least ROCM/HIP V6.3 is required'. With the version floor bypassed, the
  probe build still fails in the existing `vendors/hip.h:257` (`__hip_fp8_e4m3` unknown), which is unrelated to this patch.
- All measurements below therefore use the same patch rebased onto `dd099a6bf30c50627f6ae18915fbb687539a704d` (2026-11-15T09:41:44+01:00),
  the last commit before the ROCm 6.3 floor (`g1_set_rows_compat_dd099a6bf.diff`, set-rows.cu only).
- **ROCm >= 6.3: not built or tested here (no ROCm >= 6.3 install on this host).**

## Testing (AMD Instinct MI210, gfx90a, single device, ROCm 6.2.0-66)
Clean gfx90a build of `test-backend-ops` (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx90a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF`, -j6): configure+build 221.9 s, rc=0.

`test-backend-ops test -o SET_ROWS -b ROCm0`:
- baseline `dd099a6bf`: 179/179 passed (rc=0)
- with this patch: 179/179 passed (rc=0)

ABBA x4 crossover (each rep is a separate process, 200 timed iterations and 20 warm-up per process; there is a
thermal pre-gate of HBM <= 62 C before every process). Timing is `ggml_backend_graph_compute`
for one SET_ROWS node (F32 -> Q8_0, 4096-row KV, I64 ids), median us per process. The table shows the mean ± 95%
t-CI across processes. Bit-exact means the SHA-256 of the Q8_0 dst bytes is identical across all
16 processes of both arms.
Shape = d_head x n_kv_head x n_rows. sclk/power are idle pre-gate readings from `rocm-smi`. The short runs are not clock-pinned.

| shape | blocks | path | W64 med us | G1 med us | Δ mean [G1 95% CI] | n/arm | bit-exact (sha256) | max pre HBM C | pre sclk MHz | pre W |
|---|---|---|---|---|---|---|---|---|---|---|
| 128x2x1 | 8 | lane (W32) | 14.43 | 13.57 | -6.3% [13.45, 13.62] | 8 | yes `05c77df45e9b` | 37 | 800 | 41-42 |
| 128x8x1 | 32 | lane (W32) | 15.98 | 14.60 | -8.3% [14.54, 14.68] | 8 | yes `94c0652c9fa3` | 37 | 800 | 41-42 |
| 128x8x8 | 256 | lane (W32) | 19.58 | 16.70 | -13.7% [16.41, 17.38] | 8 | yes `f2cb7df998a1` | 37 | 800 | 41-42 |
| 128x4x64 | 1024 | lane (W32) | 19.50 | 17.13 | -11.9% [17.08, 17.31] | 8 | yes `740977d518a3` | 37 | 800 | 41-42 |
| 128x8x64 | 2048 | lane (W32) | 19.50 | 17.52 | -9.9% [17.21, 18.27] | 8 | yes `efd8bab4e97f` | 37 | 800 | 41-42 |
| 128x4x384 | 6144 | lane (W32) | 19.84 | 19.68 | -0.8% [19.64, 19.74] | 8 | yes `63e020dad6b6` | 37 | 800 | 41-42 |
| 128x4x512 | 8192 | fallback (W64) | 20.13 | 20.19 | +0.2% [20.11, 20.24] | 8 | yes `5486e9b2222e` | 37 | 800 | 41-42 |
| 128x8x256 | 8192 | fallback (W64) | 20.24 | 20.18 | -0.3% [20.13, 20.22] | 8 | yes `cf1045ded574` | 36 | 800 | 41-42 |
| 128x8x512 | 16384 | fallback (W64) | 20.83 | 20.86 | +0.1% [20.79, 20.93] | 8 | yes `18db67d352b6` | 36 | 800 | 41-42 |
| 256x4x512 | 16384 | fallback (W64) | 20.82 | 20.79 | -0.1% [20.76, 20.83] | 8 | yes `05bef56a68c5` | 36 | 800 | 41-42 |

All shapes bit-exact: **True**. Harness: `tools/set_rows_cell.cpp`; runner: `run_abba.sh` (portable,
no host paths, no credentials). Pins: `PINS.json`.

## Not tested / hardware gaps
- **gfx942 (MI300) and gfx950 (MI350): not available. No numbers.** The 6144-block crossover was tuned on gfx90a
  only and may differ on those parts. A reviewer with that hardware can run `./run_abba.sh --src <checkout> --arch gfx942`.
- RDNA (wave32 native) and NVIDIA paths: not affected (`GGML_USE_HIP` + CDNA intent). RDNA was not measured.
- ROCm >= 6.3 / upstream HEAD build: not done on this host (see above).
