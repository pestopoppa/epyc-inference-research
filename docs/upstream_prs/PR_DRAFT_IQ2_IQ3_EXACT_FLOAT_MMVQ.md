# PR draft: CUDA/HIP: fix integer-division truncation in IQ2/IQ3_XXS `vec_dot`

> **Author notes (delete before opening upstream PR — operator approval required per `amd-upstream-contribution.md`)**
> - Source: promoted `champion/llama-cpp` commit `9f1f83d38` (from `08765245b`, `ggml/` hunks only: +10/-12 in `vecdotq.cuh` + `mmvq.cu`). Drop the local Qwen4 test and CMake line.
> - Upstream (`origin/master` `cb82de9b0`) carries the truncating integer-division lines at `ggml/src/ggml-cuda/vecdotq.cuh:1138,1179,1226,1265` (without our fork-only `*_grid_g4` kernel in `mmvq.cu`). Rebase cleanly onto upstream `master` and re-run upstream `test-backend-ops` before opening.
> - CPU reference verification (verified on `406a6fffe`): **zero integer truncation anywhere on CPU** — generic `ggml-cpu/quants.c:906-1050` (`0.125f` / `0.25f`), x86 SIMD `ggml-cpu/arch/x86/quants.c:3360,3415,3554,3712,3805,3897,3964,4021` (`0.125f` / `0.25f`), ARM `ggml-cpu/arch/arm/quants.c:3678-3683,3911-3916` (`(0.5f + nibble)`), and dequantizers `ggml-quants.c:3572-3700` all scale in exact float. This patch brings CUDA/HIP MMVQ into **exact parity** with the CPU reference and dequantizers.
> - Follow upstream `CONTRIBUTING.md` AI-disclosure policy (`Assisted-by:`, never `Co-authored-by:`).

## Summary
The CUDA/HIP `vec_dot` implementations for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ3_XXS` divide integer block sums with truncating C integer division (`/ 8`, `/ 4`, `/ 2`) before converting to `float`, discarding up to `7/8` (`0.875`) of a scaled unit per block. By contrast, the CPU reference implementations (generic `quants.c`, x86 SIMD `arch/x86/quants.c`, ARM `arch/arm/quants.c`) and the dequantizers (`ggml-quants.c`) accumulate the exact integer product and scale once in `float` (`0.125f` / `0.25f`).

Compute the same expression in `float` in `vecdotq.cuh` (eliminating truncation and matching CPU/dequantizer exact math while avoiding integer division):

| Type | Before (truncating int div) | After (exact float scale, matches CPU) |
|---|---|---|
| `IQ2_XXS` | `sumi * ls / 8` | `float(sumi * ls) * 0.125f` |
| `IQ2_XS`, `IQ2_S` | `(s0*ls0 + s1*ls1 + (s0+s1)/2) / 4` | `float(s0*(2*ls0+1) + s1*(2*ls1+1)) * 0.125f` |
| `IQ3_XXS` | `(ls*sumi + sumi/2) / 2` | `float(sumi*(2*ls+1)) * 0.25f` |

## Testing (AMD Instinct MI210, `gfx90a`)
Exhaustive code-space identity check (`MUL_MAT` `n=1`): **`abs_err = 0.0` (down from up to `0.875`), `0` mismatches across `6,741,760` elements**:

| Type | Blocks | Elements | Max abs-err before → after |
|---|---:|---:|---:|
| `IQ2_XXS` | 4,945 | 1,265,920 | `0.875 → 0.0` |
| `IQ2_XS` | 2,831 | 724,736 | `0.750 → 0.0` |
| `IQ2_S` | 5,198 | 1,330,688 | `0.750 → 0.0` |
| `IQ3_XXS` | 13,361 | 3,420,416 | `0.500 → 0.0` |
| **Total** | **26,335** | **6,741,760** | **`0.875 → 0.0`** |

- **Resource gate (`gfx90a`):** `0` VGPR spills, `0` SGPR spills, `0` scratch bytes on all 4 MMVQ kernel families.
- **`test-backend-ops` perf (`m=4096, n=1, k=14336`, MI210):**

| Type | Before (µs) | After (µs) | Speedup |
|---|---:|---:|---:|
| `IQ2_XXS` | 32.61 | 31.82 | **+2.5%** |
| `IQ2_XS` | 27.86 | 26.91 | **+3.5%** |
| `IQ2_S` | 32.01 | 31.65 | **+1.1%** |
| `IQ3_XXS` | 28.88 | 28.87 | **0.0%** |

- Not tested: NVIDIA CUDA hardware (expected identical semantics and equal or better throughput since integer shifts/adds/divs simplify to `int->float` multiply).
