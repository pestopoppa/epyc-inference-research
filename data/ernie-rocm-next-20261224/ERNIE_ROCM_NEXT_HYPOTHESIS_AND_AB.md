# ERNIE-ROCM-NEXT — hypotheses and pre-registered A/B (zero-inference prep, 2026-12-24)

**GPU hold intact.** Nothing was run on a GPU, and no model was loaded. The 2026-09-17 hold stays until the operator lifts it.

## Status, honestly
ERNIE-Image is superseded as the production image backend by Qwen-Image-2.1 (cutover 2026-09-24). The queue row at `model-evaluation-queue.md:344` is still open, but running it only gives diagnostic value. **Recommendation: retire it unless the operator wants the ROCm ≥1024² defect understood. Qwen-Image-2.1 does not depend on it.**

## Grounding
- Recipe §5 is exhausted. Narrow f32, wide f32 and out-proj scale all leave 1024² and 832×1248 at 0/6 (uniform white, mean 255, sd 0). Patch OFF at 960² is also blank.
- Pinned source: sd.cpp `f3a7fe95` (`/mnt/raid0/llm/stable-diffusion.cpp`). Baseline server sha256 `d33cbe6f…`.
- Available flags (`examples/common/common.cpp`): `--vae-on-cpu`, `--vae-tiling`, `--diffusion-fa`, `--vae-conv-direct`.
- FA path (`src/ggml_extend.hpp:1436-1470`): FA is used only when `--diffusion-fa` is set and the backend supports the op. K/V is padded to a multiple of 256, and `ggml_flash_attn_ext_set_prec(F32)` is already set. Otherwise it falls back to `mul_mat` with F32 precision.
- The blank threshold moved from 960² to 1024² with the patch. At 1024² the latent is 128² (16384 tokens, ≥4096 sequence length). The VAE decode size grows at the same threshold.

## Ranked hypotheses (outside the DiT linears)
1. **H1: VAE decode fp16 overflow or NaN.** Isolate with `--vae-on-cpu`. A white frame is the typical result of saturated or NaN decode output.
2. **H2: FA/SDPA kernel on gfx90a at seq_len ≥4096.** Isolate with `--diffusion-fa` on vs off.
3. **H3: VAE conv or attention workspace at large size.** Isolate with `--vae-tiling`.

## Build recipe
Reuse the cmake flags of `build-rocm-variants-20260916` (`-DSD_HIPBLAS=ON`, gfx90a, ROCm 6.2) in a new build dir `build-rocm-nondit-<date>`. A1–A4 need no source patch. Arm A5 needs a small latent-stats log (NaN count and absmax before the VAE).

## Arms
Fixed inputs: same prompt as `cf05eefc`, seed 2026072732, 8 steps, 3 reps, shapes 768, 896, 960, 1024, 832×1248.

| arm | flags | tests |
|---|---|---|
| A0 | none (baseline) | the defect reproduces |
| A1 | `--vae-on-cpu` | H1 |
| A2 | `--vae-tiling` | H3 |
| A3 | `--diffusion-fa` | H2 (FA on) |
| A4 | no flag | H2 (FA off, A3's pair) |
| A5 | `--vae-on-cpu` plus a latent dump | H1 vs H2 split |

## Pre-registered criteria
- **White frame:** per-channel pixel std ≤ 1.0 and mean ≥ 250.
- **Non-blank:** pixel std ≥ 8.0.
- **NaN check:** non-finite counts in the latent and in the decoded image must be 0.
- **FIX:** 1024² and 832×1248 non-blank on every rep, and the 768–960² guard stays non-blank.
- **H1 confirmed:** A1 FIX, or A5 shows non-finite values. **H2 confirmed:** A3 and A4 differ in blankness at ≥1024.
- If all arms fail, H1–H3 are refuted. The next step is a latent dump or an attention kernel unit check.

Machine-readable form: `ERNIE_ROCM_NEXT_PLAN.json`.
