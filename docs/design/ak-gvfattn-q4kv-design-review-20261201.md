# `AK-GVFATTN-Q4KV-DESIGN` — Design Inputs, gfx90a ISA Counts, and Review of `5141da459`

- **Task ID**: `AK-GVFATTN-Q4KV-DESIGN` (`INF-06`, `handoffs/active/autokernel-loop.md`, `[non-inference]`, zero GPU/CPU inference)
- **Reviewed kernel commit**: `5141da4597df5f09d4a41e7c8054d2cb5909fd70` (`ggml/src/ggml-cuda/fattn-gqa-verify.cu`, behind `GGML_CUDA_FA_GQA_Q4KV=1`, default off) and its perf-cell successor `70f0455f7efaf758abbd24d5f86b0e15100189c7` (identical `gqa_verify` code object across all 29 kernels, `0/29` ISA/register diffs)
- **Evaluated GPU row**: `ak-gvfattn-q4kv-gpu-20261124` → `ak-gvfattn-q4kv-gpu-20261124-r4` (`RESULT.json` SHA-256 `6d4adbcb15c6a83c92f4959e4bde2357240bdd0a22bb7618a744f88b1bce1e7b`, verdict `CLOSE_FUTILE`)
- **Intake inputs**: `intake-2870` (fp4kv, arXiv 2611.30027v1), `intake-2878` (kv4-hopper), `intake-2879` (FOSCAR, arXiv 2611.09722v1), `intake-2880` (UltraQuant, arXiv 2606.20474v3), `intake-2881` (FlagRot, arXiv 2611.03992v1)
- **Artifacts**:
  - NumPy MFMA oracle: `scripts/kernel_rnd/gvfattn_q4kv_oracle.py`
  - Pytest suite: `tests/test_gvfattn_q4kv_mfma_oracle.py`
  - Compile-only gfx90a ISA micro-kernels: `scripts/kernel_rnd/gvfattn_q4kv_isa_snippets.hip`
  - Machine-readable receipt: `data/c26-campaign-20261130/AK-GVFATTN-Q4KV-DESIGN.json`

---

## (a) NumPy MFMA `16×16×16` Lane-Map Oracle (`q4_0` K & Token-Contiguous V)

CDNA2 (`gfx90a`) `v_mfma_f32_16x16x16f16` wave64 lane coordinates (`l in 0..63`, `li = l % 16`, `kq = l // 16`, `fattn-gqa-verify.cu:16-19`):
- `A[i, k]`: `i = li`, `k = 4*kq + 0..3`
- `B[k, j]`: `j = li`, `k = 4*kq + 0..3`
- `D[i, j]`: `i = 4*kq + 0..3`, `j = li`

1. **K side — stock `block_q4_0` fits `16×16×16` MFMA with 1 dword/lane and ZERO write-time permutation.**
   - `block_q4_0` (`ggml-common.h:194-198`, `18 B`): `d` (`ggml_half`, 2 B) + `qs[16]`, where `qs[j]` packs element `j` in its low nibble and element `j + 16` in its high nibble (`ggml-quants.c:459-477`).
   - One 32-dim block spans two 16-wide `k`-tiles (`k_half = 0` for dims `0..15`, `k_half = 1` for dims `16..31`). Lane `(li, kq)` needs `k = 4*kq + 0..3` in both halves — **the exact same 4 contiguous bytes `qs[4*kq .. 4*kq+3]`** of key `li`'s block!
   - Alignment caveat: because `sizeof(block_q4_0) == 18`, `qs` starts at byte offset `(18*b + 2) % 4` (`2` on even blocks, `0` on odd blocks) in stock AoS global memory. Staging K codes in LDS as SoA `(sKq[key][b][4 dwords], sKd[key][b])` makes every `ds_read_b32` 4-byte aligned and bank-conflict-free.
2. **V side — token-contiguous `V^T` packing (done at LDS-store time; stock `block_q4_0` stays unchanged in VRAM).**
   - `O^T = V^T @ P^T` requires 4 consecutive *tokens* `key = 4*kq + 0..3` per lane for a single feature dim (`32*b + li` and `32*b + 16 + li`).
   - Transposing the 16 nibble bytes `qs[key][j]` (`16 × 16 B`) into `sVtq[b][j][key]` at LDS-store time lets lane `(li, kq)` load **one 32-bit dword** `sVtq[b][li][4*kq .. 4*kq+3]` + **4 broadcast `f16` token scales** `sVtd[b][4*kq .. 4*kq+3]` (`1 × ds_read_b64`), unpacking both `d_tile = 2*b` (low nibbles) and `d_tile = 2*b+1` (high nibbles) in registers.
   - Coverage bijection asserted across all `16 × D` `(token, dim)` pairs (`D = 64, 128, 256`).
3. **Bit-exactness verified in `tests/test_gvfattn_q4kv_mfma_oracle.py`**:
   - Both K and V fragment paths reproduce `dequantize_row_q4_0` **bit-exact** (`0` ULP, identical `uint32` bit patterns in `f32`, identical `uint16` bit patterns in `f16`).
   - The `0x64006400` magic-number packed-f16 decode (`lo`: `(w & 0x000F000F) | 0x64006400` + `v_pk_add_f16(-1032.0)`; `hi`: `(w & 0x00F000F0) | 0x64006400` + `v_pk_fma_f16(1/16, -72.0)`; followed by `v_pk_mul_f16(d)`) is proven **bit-exact** against `float16(dequantize_row_q4_0(...))` across **all 63,488 finite IEEE-754 binary16 scales × 16 nibbles = 1,015,808 pairs (0 bit diffs)**, because `(c - 8) in [-8..7]` has ≤ 3 mantissa bits so `f32(d) * f32(c - 8)` undergoes single rounding into `f16`.
   - Zero-shuffle `[0, 2, 1, 3]` pair order (pre-permuting `Q^T` once at load and packing `P^T` in `[0, 2, 1, 3]` in registers) eliminates all `v_perm_b32` inside the inner loop and passes end-to-end swapped-operand MFMA attention at `R = 6, 12, 24, 42, 48`.

---

## (b) gfx90a Disassembly Counts: Per-Value Packed-f16 vs Accumulator Folding (`R = 6, 12, 24, 48`)

Compiled offline with AMD clang 18.0.0 (`roc-6.2.0`, `/opt/rocm/bin/hipcc --offload-arch=gfx90a -O3 --genco`) from `scripts/kernel_rnd/gvfattn_q4kv_isa_snippets.hip` (ELF SHA-256 `b2957d4786421c73bdba00c961ca494f328bf6222ddbb06c4302d4f823f8ff77`) and audited via `llvm-objdump -d --mcpu=gfx90a` and `gfx90a_isa_audit.py`.

### Analytical FOSCAR Break-Even (`g = 2 * h_q`)
- In FOSCAR (arXiv 2611.09722, Eq. 3–4), per-value affine reconstruction costs `1.0` op/value (reused across all `R` query rows), while general affine accumulator folding costs `2 * R / g` scalar ops/value (`R = gqa * n_q`; at `n_q = 1`, `R = h_q`).
- **Exact scalar break-even**: `2 * R / g = 1` ⇔ **`g = 2 * R`** (`g = 2 * h_q` at `n_q = 1`). For `q4_0` (`g = 32`), scalar break-even is `R = 16` (`2*R/32 = 0.375` at `R=6`, `0.75` at `R=12`, `1.50` at `R=24`, `3.00` at `R=48`); if symmetric offset `-8` is absorbed during centering, scalar scale-only folding is `R / g` (break-even `R = 32`).
- **On `gfx90a` MFMA `16×16×16`**, however, work is quantized in `16`-row tiles (`N_tiles = ceil(R / 16) = 1, 1, 2, 3` for `R = 6, 12, 24, 48`), AND `v_mfma_f32_16x16x16f16` accumulates in **AGPRs**: keeping `acc[nt]` in AGPRs across blocks (`per-value`) costs **0 `v_accvgpr_read_b32`**, whereas accumulator folding MUST drain every partial `grp[nt]` from AGPRs into Arch VGPRs (`4 * N_tiles` × `v_accvgpr_read_b32` + `7–12` cycles of `s_nop` RAW-hazard stalls + doubled accumulator register footprint) on every 32-dim block!

### Compiled `gfx90a` Hot-Loop Counts per 32-dim `block_q4_0` (`8` values / lane)

| Strategy (LDS-resident K codes & scales) | `R` (`N_tiles`) | VGPR (`arch+agpr`) | Decode+Fold VALU | `v_accvgpr_read` | Total `(V+A)` / val | `s_nop` stall cyc | MFMA | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Per-value packed-f16 (`v_and_or_b32`)** | `6, 12` (`1`) | `20` (`16+4`) | `13` | `0` | **`1.625`** | `1` | `2` | **WINNER** |
| **Per-value packed-f16 (`v_and_or_b32`)** | `24` (`2`) | `28` (`20+8`) | `13` | `0` | **`1.625`** | `2` | `4` | **WINNER** |
| **Per-value packed-f16 (`v_and_or_b32`)** | `48` (`3`) | `36` (`24+12`) | `13` | `0` | **`1.625`** | `2` | `6` | **WINNER** |
| Per-value packed-f16 (plain C++ `and+or`) | `6..48` (`1..3`) | `20/28/36` | `17` | `0` | `2.125` | `0–2` | `2/4/6` | Beats acc-fold at all `R` (swapped) |
| Acc-fold symmetric (swapped `S^T`, 4 scales) | `6, 12` (`1`) | `28` (`24+4`) | `15` | `4` | `2.375` | `9` | `2` | Loses (`+46%` insts, `+8` VGPR, `+8` cyc) |
| Acc-fold symmetric (swapped `S^T`, 4 scales) | `24` (`2`) | `44` (`36+8`) | `17` | `8` | `3.125` | `10` | `4` | Loses (`+92%` insts, `+16` VGPR) |
| Acc-fold symmetric (swapped `S^T`, 4 scales) | `48` (`3`) | `60` (`48+12`) | `19` | `12` | `3.875` | `9` | `6` | Loses (`+138%` insts, `+24` VGPR) |
| Acc-fold symmetric (unswapped `S`, 1 scale) | `6, 12` (`1`) | `24` (`20+4`) | `12` | `4` | `2.000` | `10` | `2` | Loses (`+23%` insts, `+4` VGPR, `+9` cyc) |
| Acc-fold symmetric (unswapped `S`, 1 scale) | `24` (`2`) | `40` (`32+8`) | `14` | `8` | `2.750` | `9` | `4` | Loses (`+69%` insts, `+12` VGPR) |
| Acc-fold symmetric (unswapped `S`, 1 scale) | `48` (`3`) | `56` (`44+12`) | `16` | `12` | `3.500` | `12` | `6` | Loses (`+115%` insts, `+20` VGPR) |
| Acc-fold full FOSCAR affine (`d*(S+K0)`) | `6, 12` (`1`) | `28` (`24+4`) | `13` | `4` | `2.125` | `9` | `2` | Loses (`+31%` insts, `+8` VGPR) |
| Acc-fold full FOSCAR affine (`d*(S+K0)`) | `24` (`2`) | `44` (`36+8`) | `17` | `8` | `3.125` | `7` | `4` | Loses (`+92%` insts, `+16` VGPR) |
| Acc-fold full FOSCAR affine (`d*(S+K0)`) | `48` (`3`) | `64` (`52+12`) | `21` | `12` | `4.125` | `7` | `6` | Loses (`+154%` insts, `+28` VGPR) |
| **V-side LDS-store transpose + register decode** | `6..48` (`1..3`) | `14` / `24..44` | `8/32 + 15/8` | `0` | **`2.125`** (`1.875` pre-paired `sVtd`) | `0–2` | `2/4/6` | **Well below `4.3`/val D2 threshold → keep stock `q4_0`** |
| **`5141da459` actual `libggml-hip.so` (`store_raw`)** | `R <= 64` (`KC=32`) | `178` (`178+0`) | `314 / 64` | `0` | **`4.906`** (`8.734` full loop) | — | `64` | **Exceeds MI210 `~4.3`/val budget!** |

**gfx90a ISA encoding note**: VOP3 on `gfx90a` forbids 32-bit literal operands and allows at most one SGPR on the constant bus. Plain C++ `(w & 0x000F000F) | 0x64006400` compiles to 2 instructions (`v_and_b32` + `v_or_b32`). Holding `0x64006400` in 1 VGPR and `0x000F000F` / `0x000F00F0` in 2 SGPRs unlocks single-instruction `v_and_or_b32` (`-4` VALU/block = `-0.50` VALU/value).

**Decision (`intake-2879` F1 & `intake-2870` D2)**:
1. **Default unconditionally to per-value packed-f16 reconstruction** — do not build an accumulator-folding arm even for `n_q = 1`.
2. **Keep stock `block_q4_0` in the KV cache** and transpose V bytes into LDS (`8` `v_lshrrev_b32` + `16` `ds_write_b8`/`ds_write_b8_d16_hi` per 32-value block = `0.250` VALU/value; total V transpose + decode = `2.125` VALU/value, less than half MI210's `~4.3` VALU/value issue budget).

---

## (c) Structured Review Note Against `5141da459` (and `ak-gvfattn-q4kv-gpu-20261124-r4`)

### 1. Root-Cause Diagnosis from `5141da459` Source + Real ELF Disassembly
Inspection of `5141da459:ggml/src/ggml-cuda/fattn-gqa-verify.cu` and `gfx90a_isa_audit.py` on `libggml-hip.so.0.16.0` (verified identical across all 29 `gqa_verify` kernels in `5141da459` and `70f0455f7`, `0` diffs) explains why `ak-gvfattn-q4kv-gpu-20261124-r4` closed `CLOSE_FUTILE` at **`0.86–0.96×` of `q8_0`** despite reading **`18/34 = 52.9%`** of the KV bytes:

| Metric (`PIPE=1, ROWS=0, KC=32`) | `q8_0` (`LATE=1`) | `5141da459 q4_0` (`LATE=0`) | Defect in `5141da459` |
|---|---:|---:|---|
| Dynamic LDS at 4 waves (`gv_smem_bytes`) | `44,544 B` (`1 WG/CU`) | `44,544 B` (`1 WG/CU`) | Still stages `37,376 B` f16 `sK+sVt` + `5,120 B` `sP` |
| Hot-loop VALU / 64 KV values | `557` (`8.70`/val) | `559` (`8.73`/val) | Scalar f32 dequant in `store_raw` (`314` VALU = `4.91`/val > `4.3` budget) |
| Hot-loop `s_waitcnt vmcnt(0)` drains | `2` | `4` (**2× worse**) | `LATE` gated to `q8` only (`fattn-gqa-verify.cu:921`: `late = pipe && q8 && ...`) |
| Hot-loop LDS writes (`ds_write_*`) | `47` (`4 b128 + 40 b16 + 3 b32`) | `47` (identical) | Full `f16` `sK` + `sVt` + `sP` traffic unchanged |
| VGPRs / AGPRs / occupancy | `186 / 0 / 2.0 w/SIMD` | `178 / 0 / 2.0 w/SIMD` | Still LDS-capped to `1 WG/CU` (`4/32` wave slots = `12.5%`) |

### 2. Required Kernel Refinements for v2 (`q4_0` Native `gv_fattn`)
1. **Stage raw `q4_0` codes in LDS (`~9 KB` vs `37 KB` f16 K+V)**:
   - `5141da459` (`KC = 32, D = 256, 4 waves`): `sK` (`16,896 B`) + `sVt` (`20,480 B`) = **`37,376 B`** K+V (`44,544 B` total with `sP = 5,120 B` and `smask = 2,048 B` → `1 WG/CU`).
   - Staged raw `q4_0` codes (`KC = 32, D = 256`, 8 blocks/key): `2 × 32 × 8 × 18` = **`9,216 B` (`9.0 KiB`, `4.06×` reduction)** unpadded, or **`10,240 B` (`10.0 KiB`, `3.65×` reduction)** with `+4 B` bank-conflict padding on `sKq`/`sVtq`.
   - Combined with eliminating `sP` (`-5,120 B`), total LDS drops from `44,544 B` to **`11,264–12,288 B` (`11–12 KiB`)**, admitting **up to 5 WG/CU by LDS** at full `KC = 32` (removing the LDS residency ceiling completely without needing `KC = 16` `LDS_CUT`).
2. **Decode in registers with packed-f16 magic-number math + enable `LATE` dword loads**:
   - Load each 18 B `block_q4_0` as `dwordx4 + ushort` under `LATE` opaque scheduling (`vmcnt(0)` back down to `≤ 2`, matching `q8_0`).
   - Stage raw K codes directly (`4` `ds_write_b32` or `1` `ds_write_b128` + `1` `ds_write_b16` per block) and V bytes transposed (`16` `ds_write_b8`/`b8_d16_hi` + `1` `ds_write_b16` per block — halving V LDS write ops from `32` to `16` and cutting LDS write bandwidth by `4×`).
   - Decode K and V in registers via `decode_q4_centered_0213` (`1.625` VALU/value for K, `1.875` for V), reusing each decoded K/V fragment across all active `N_tiles` (or across waves).
3. **Swapped operands (`S^T = K @ Q^T`, `O^T = V^T @ P^T`) keeping `P^T` in registers**:
   - Proven exact lane bijection (`verify_swapped_p_register_bijection()`): `S^T` accumulator `D[4*kq + v, li]` equals `O^T` operand `B[4*kq + t, li]`.
   - Eliminates `sP` (`5,120 B` at 4 waves) and removes 1 `__syncthreads()` per chunk; row softmax reduces across `kq = 0..3` in 2 cross-lane shuffles (`xor 16`, `xor 32`) instead of 4 (`xor 1, 2, 4, 8`).
   - **Register/wave-mapping constraint at `D = 256`**: each 16-row `N_tile` requires `16 × 4 = 64` `f32` `O^T` accumulators per lane. At 27B `n_q = 7..8` (`R = 42..48`, `3` tiles), one wave owning all 3 `N_tiles` needs `192` `O^T` regs (requires AGPRs, limiting occupancy to 1–2 waves/SIMD). Keeping **1 `N_tile` per wave** (`64` `O^T` AGPRs/wave + ~48–64 Arch VGPRs → `≤ 128` total VGPRs → **4 waves/SIMD = 2 WG/CU**!) gives both register-resident `P^T` AND higher occupancy, while reading compact `q4_0` codes from LDS.
4. **Byte-floor ratio (`us_q4 / (us_q8 * 18/34)`, `intake-2880` U1) on all 9 measured `r4` cells**:

| Cell (`27B 24/4 hd256`) | `us_q4_native` | `us_q8_OFF` | `us_q4_C6` | `q4N` vs `q8` | Byte Floor (`q8 × 18/34`) | **Byte-Floor Ratio** | `q4N` GB/s | `q8` GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kv8192:nb1` | `150.14` | `136.99` | `113.57` | `0.912×` | `72.52` | **`2.070×`** | `62.9` | `130.1` |
| `kv8192:nb4` | `163.28` | `147.70` | `282.29` | `0.905×` | `78.19` | **`2.088×`** | `57.8` | `120.7` |
| `kv8192:nb8` | `179.78` | `164.69` | `289.97` | `0.916×` | `87.19` | **`2.062×`** | `52.5` | `108.2` |
| `kv16384:nb1` | `213.09` | `188.81` | `177.96` | `0.886×` | `99.96` | **`2.132×`** | `88.6` | `188.8` |
| `kv16384:nb4` | `222.09` | `200.46` | `603.42` | `0.903×` | `106.13` | **`2.093×`** | `85.0` | `177.8` |
| `kv16384:nb8` | `228.93` | `219.38` | `628.00` | `0.958×` | `116.14` | **`1.971×`** | `82.4` | `162.5` |
| `kv32768:nb1` | `357.93` | `308.86` | `332.91` | `0.863×` | `163.51` | **`2.189×`** | `105.5` | `230.9` |
| `kv32768:nb4` | `359.93` | `312.23` | `1345.07` | `0.868×` | `165.30` | **`2.177×`** | `104.9` | `228.4` |
| **`kv32768:nb8`** (decide) | **`367.53`** | **`341.75`** | **`1383.08`** | **`0.930×`** | **`180.93`** | **`2.031×`** (`1.971×` vs `q8_ON`) | `102.7` | `208.6` |

   - Precedent (`intake-2880` UltraQuant Table 3, MI355X): hardware FP4 scaled-MFMA sat `2.3×` off its byte floor; software codebook LUT (Ultra-TQ) sat `4.7×` off.
   - `5141da459` beat the C6 whole-cache convert baseline by `2.72–3.76×` at `nb4/8` (`16k–32k`), but sat `1.97–2.19×` off its byte floor (`0.86–0.96×` vs `q8_0`). Reaching `≤ 1.50×` of the byte floor (`≤ 271 µs` at `kv32768:nb8`) clears both the `1.20×` `r4` bar and the `1.30×` D1 KEEP target (`≤ 1.45×` byte floor = `≤ 263 µs`).
5. **KV-quality packet follow-ups & `r4` KLD anomaly**:
   - **Keep llama.cpp automatic Walsh-Hadamard rotation ON for `q4_0`** (`src/llama-kv-cache.cpp:317-340`, H256 on K, H64 on V): FlagRot (`intake-2881`) proved whole-head rotation **lowers** uniform INT4 g32 KL on every Qwen3 model including Qwen3.8-27B (`-8.0%`, `6.7e-3 → 6.2e-3`); `fp4kv`'s `10×` rotation blowup was specific to the non-uniform NVFP4 (E2M1) grid. `KVQ-ROT-KLD-1` runs `LLAMA_ATTN_ROT_DISABLE=1` as a falsification check.
   - **K-mean removal is conditional on `KVQ-KMEAN-SIM-1`**: all served Qwen3.5/3.8 configs (`27B`, `35B-A3B`, `Q38FN`, `4B`) have `attention_bias: False`, so Qwen2's k-proj bias mechanism does not exist here. Implement static per-layer K-mean subtraction only if `KVQ-KMEAN-SIM-1` measures mean energy `> 30%` of K energy in any full-attention layer (first full-attention layer is index `3`; layers `0–2` are GDN) or simulated KL reduction `≥ 20%`. Per-layer KV-type override (layer 3 `f16`) stays gated on Monitor M5 (`≥ 2×` median layer simulated KL).
   - **Critical numeric diagnostic from `r4` (`kld_native_vs_c6 = 0.034737`)**: even though `test-backend-ops` passed `112/112` on random data and our oracle confirms `5141da459`'s `q4_0` nibble indexing is bit-exact against `dequantize_row_q4_0`, `r4` measured **`Mean KLD(q4N vs q4C) = 0.034737`** (`Median 0.000936`, **`99.9% = 10.787`, `Max = 36.037`** — `11.6×` over the `0.003` kernel-equivalence gate!) on 16k-context `Qwen3.8-27B`. This extreme `0.1%` tail matches `intake-2870` §Numerics (`sP = (_Float16)p` subnormal flush next to strong attention sinks, invisible to random unit tests). Gate any v2 `q4_0` `gv_fattn` promotion on `RKA-GV-PSCALE-1` (sink-heavy `10^3×` weight test + `P * 2^10` scaling evaluation) so kernel equivalence is proven `≤ 0.003` KLD on 16k context.

---

## (d) Explicit Correction of `AK-GVFATTN-LONGCTX`'s `'R <= 32, 2 tiles'` Premise

In `handoffs/archived/2026-11-pre-reset/autokernel-loop.md:11969`, `AK-GVFATTN-LONGCTX` states:
> `"LDS per WG = 43,520 B (sK 16,896 + sVt 20,480 + sP 5,120 at 4 waves + mask 2,048) against 64 KiB/CU -> 1 WG/CU; R = gqa*n_q <= 32 -> 2 tiles -> 4 waves/WG = 4 of 32 wave slots (12.5%) per CU."`

**Verified against `Qwen3.8-27B-Q8_0.gguf` (`head_count = 24`, `head_count_kv = 4` → `gqa = 6`, `key_length = value_length = 256`) and `fattn-gqa-verify.cu:881-888` (`R = gqa * G`, `ntiles = (R + 15) / 16`, `nwaves = max(ntiles, GV_MIN_WAVES)` with `GV_MIN_WAVES = 4`)**:

1. **Primary correction (`R <= 32, 2 tiles` is FALSE for 27B verify `n_q = 7`)**:
   - At `n_q = 7` (the G3-KTRACE-LONGCTX `n-max 7` census cited in `AK-GVFATTN-LONGCTX`): **`R = 6 × 7 = 42`**, **`ntiles = ceil(42 / 16) = 3` tiles** (`42 / 48 = 87.5%` active rows, NOT `R <= 32, 2 tiles`!).
   - `nwaves` remains `4` (`4` of `32` wave slots = `12.5%`/CU) **only because `GV_MIN_WAVES = 4` floors `nwaves`** (`1` idle wave at `n_q = 7..8`, `0` idle waves at `n_q = 9` where `R = 54, 4 tiles`), NOT because `ntiles = 2`.
   - Design impact: at `R = 42..48` (`3` tiles), a wave looping over all `N_tiles` has **`3×` K-decode reuse** and requires **`16 × 3 × 4 = 192` `O^T` accumulator registers** (requiring AGPRs; under the erroneous 2-tile premise it would have been `128`).
2. **Secondary arithmetic correction (`43,520 B` → `44,544 B`)**:
   - `16,896 (sK) + 20,480 (sVt) + 5,120 (sP at 4 waves) + 2,048 (smask) = 44,544 B` (not `43,520 B`, a `1,024 B` addition error; confirmed by `gv_smem_bytes(4, 32) == 44,544` and `ak-gvfattn-lds-gpu-20261124` witness `base smem=44544`).

| Model (`D = 256`) | `n_head / n_head_kv` (`gqa`) | `n_q` | `R = gqa * n_q` | `ntiles = ceil(R/16)` | `nwaves = max(ntiles, 4)` | Active row util | `LDS_CUT` eligible (`nwaves==4`) | `O^T` regs (1 wave all tiles / 1 tile per wave) |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| Qwen3.8-27B | `24 / 4` (`6`) | `1` | `6` | `1` | `4` | `37.5%` | Yes | `64 / 64` |
| Qwen3.8-27B | `24 / 4` (`6`) | `2` | `12` | `1` | `4` | `75.0%` | Yes | `64 / 64` |
| Qwen3.8-27B | `24 / 4` (`6`) | `4` | `24` | `2` | `4` | `75.0%` | Yes | `128 / 64` |
| **Qwen3.8-27B (census)** | `24 / 4` (`6`) | **`7`** | **`42`** | **`3`** | `4` | `87.5%` | Yes | **`192 / 64`** |
| Qwen3.8-27B (`nb8`) | `24 / 4` (`6`) | `8` | `48` | `3` | `4` | `100.0%` | Yes | `192 / 64` |
| Qwen3.8-27B (DF2 `n=8+1`) | `24 / 4` (`6`) | `9` | `54` | `4` | `4` | `84.4%` | Yes | `256 / 64` |
| Qwen3.8-27B (`ub16`) | `24 / 4` (`6`) | `16` | `96` | `6` | `6` | `100.0%` | No | `384 / 64` |
| Qwen3.6-35B-A3B | `16 / 2` (`8`) | `7` | `56` | `4` | `4` | `87.5%` | Yes | `256 / 64` |
| Qwen3.8-Flash-Next | `24 / 2` (`12`) | `7` | `84` | `6` | `6` | `87.5%` | No | `384 / 64` |
