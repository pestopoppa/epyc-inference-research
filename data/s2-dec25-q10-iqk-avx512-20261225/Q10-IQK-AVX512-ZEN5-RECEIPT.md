# AK-IQ1M-GFX90A-MMQ-AND-Q10-IQK-1 — S2 Zen 5 AVX-512 `Q1_0` IQK GEMM/GEMV (`GO`)

- **Branch / Commit:** `s2-v14-q10-iqk-avx512-20261225@0aaef5e2d` (atop `eb237a79b`; kill switch `GGML_IQK_Q1_0=1` default ON, `=0` stock `ggml_vec_dot_q1_0_q8_0`)
- **Patch:** `q10_iqk_avx512_v14.patch` (`ggml/src/ggml-cpu/iqk/iqk_gemm_q1_0.cpp` + dispatch + `tests/test-q10-iqk-bench.cpp`)
- **Kernel Design:** `block_q1_0` (`fp16 d` + 128 sign bits) x `Q8_2_X4_H` (`4 x 32` Q8_0 codes + `isum_k`) via AVX-512 VNNI `_mm512_maskz_mov_epi8` + `dpbusd` with hoisted column ops and 2-row x up-to-8-col tiling (identical integer dot products & scales to stock).
- **Parity:**
  - `test-q10-iqk-bench`: **26/26 PASS** (worst NMSE `7.917e-14`)
  - Exhaustive dense `ny=1..512`: **1,024/1,024 PASS** (worst NMSE `7.338e-14`)
  - `TBO MUL_MAT -b CPU`: **2,044/2,044 PASS** (`45/45` supported `q1_0` PASS)
  - `TBO MUL_MAT_ID -b CPU`: **1,087/1,087 PASS** (`75/75` `q1_0` PASS)
- **Zen 5 Speedups (`GGML_IQK_Q1_0=1` vs `=0`, 4T CPUs 36-39):**
  - Dense `2048x1536`: `1.56x` (`ny=1`) -> `2.61x` (`ny=4`) -> **`3.16x`** (`ny=7`) -> **`2.93x`** (`ny=512`)
  - Dense `7168x2048`: `1.94x` (`ny=1`) -> `2.91x` (`ny=4`) -> **`3.13x`** (`ny=7`) -> `2.31x` (`ny=512`)
  - DS41F `MUL_MAT_ID` `2048x1536`: **`1.98x`** (`ny=1`), **`2.46x`** (`ny=4`), **`3.22x`** (`ny=32`)
  - DS41F `MUL_MAT_ID` `7168x2048`: **`2.05x`** (`ny=1`), **`2.24x`** (`ny=4`), **`2.79x`** (`ny=32`)
- **Status:** S2 Zen 5 CPU `Q1_0` leg **100% DONE (`GO` for `v14`)**; box stays `[ ]` OPEN solely for S1 MI210 `IQ1_M` HIP MMQ leg.
