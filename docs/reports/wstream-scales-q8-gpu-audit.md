# WSTREAM-SCALES-Q8-GPU — Feasibility, Roofline & CDNA2 gfx90a ISA Audit

**Date:** 2026-12-03 · **Mode:** read-only (no GPU, no llama.cpp edits; CPU 16-23, nice 19)
**Verdict:** **STOP_IMMATERIAL / NO-GO**
**Receipt:** `data/c26-campaign-20261130/WSTREAM-SCALES-Q8-GPU-AUDIT.json`

## 1. Box under audit
`rocm-kernel-authoring.md` › track `mi210-q8-dequant-gemv-roofline` › `WSTREAM-SCALES-Q8-GPU`: keep Q8_0 int8 codes
"in place, no block-stride change", move fp16 scales to a per-tensor stream of 32-lane-Huffman-coded 8-bit-or-escape
indices into a per-tensor fp16 table, and decode each row's scales into LDS/VGPRs before the dot loop of
`q8wv_mul_mat<8,1>`. The box's own stop rule: stop at (a) if the converter's real saving is < 3.0%; the GPU floor is 0.84%.

## 2. Kernel facts (`s1-postv11-gpu-20261203/ggml/src/ggml-cuda/mmq-q8-wvsk.cu`)
| Item | Value | Where |
|---|---|---|
| Weight layout | AoS Q8_0, 34 B/block, `vs = rb + bb*34` | L245-258 |
| Loads per (row, lane, step) | `buffer_load_dwordx4` + `dword` (codes, realigned with `alignbyte`) + `buffer_load_short` (scale) | L256-258, L292 |
| Rows per wave / lanes per block | `Q8WV_YT=4`; 2 lanes per block (`h=lane&1`), so both lanes load the same 2 B scale | L54, L227 |
| LDS | `Q8WV_LDS_B=65536`: the activation page fills **all 64 KiB** | L55, L219 |
| VGPR | 16 waves/CU, so a 128-VGPR cap; "UN=2 at M 6..8 spills" | L56, L364 |
| **Routing** | `GGML_HIP_Q8WV_MFMA_SMALLM=1` (default) sends M=2..8 to `q8wv_mul_mat_mfma8`; M=9..16 go to mfma16; M=1 goes to MMVQ/`q8m1_gemv`. `q8wv_mul_mat<8,1>` runs only as the SMALLM=0 / ineligible fallback | L90-106, L1016 |

## 3. Byte model (Q8_0 on MI210 gfx90a)
- Block = 32 B int8 + 2 B fp16 = 34 B = 272 bit, so scales are **2/34 = 5.882%** of streamed bytes. That is the hard ceiling, even with infinite compression.
- **The "codes in place" (34 B stride) design saves 0 HBM bytes.** The 2 B holes stay inside the same 64 B DRAM read lines. This matches the earlier falsified `WSTREAM-SCALES-Q8: 0 byte/load savings`. Any real saving needs a **SoA repack of the codes to a 32 B stride**, which is a different and larger change: it touches every Q8_0 kernel and the converter.
- MI210: 1638 GB/s peak HBM2e, ~1200-1350 GB/s practical, 64 KiB LDS/CU, wave64, no hardware entropy decoder.
- Measured `q8wv_mul_mat` at w8 (Q8-W8-LIMITER-1): 856 GB/s (52.3% of peak), `issue_busy 0.494`, `valu_busy 0.418`,
  `wait_any 0.429`, `insts_per_wbyte 0.101` (LIMITER_MIXED). The track has already reached the single-wave mt=3 compute floor.

## 4. Measured scale entropy, `Qwen3.8-27B-Q8_0.gguf` (full tensors, mmap, 10.8 s CPU)
Method: every fp16 scale in each tensor; real Huffman code lengths; side tables = 16 bit/unique + 32 bit/row offset.

| Tensor | blocks | unique fp16 | H0 bits | Huffman bits | +tables | idx8+esc bits | in-row delta H | save H0 bound | save Huff+tbl | save idx8 |
|---|---|---|---|---|---|---|---|---|---|---|
| blk.1.attn_qkv | 1.64 M | 521 | 7.302 | 7.337 | 7.542 | 8.071 | 8.515 | 3.198% | 3.109% | 2.840% |
| blk.20.ffn_down | 2.79 M | 553 | 7.372 | 7.396 | 7.458 | 8.065 | 8.583 | 3.172% | 3.141% | 2.894% |
| blk.40.ffn_up | 2.79 M | 453 | 7.285 | 7.312 | 7.515 | 8.016 | 8.574 | 3.204% | 3.120% | 2.861% |

- 2 B per block compresses to ~7.5 bit, saving ~1.06 B/block, which is **≤ 3.2% of HBM bytes on real weights** (vs the 5.88% ceiling). Huffman gives 3.11-3.14% *before* 32-lane framing, lane padding and escapes. The box's 1.2-2.1% coder-overhead band (census) would push it under its own **3.0% stop-at-(a) threshold**.
- Delta coding is worse than H0 (8.5 bit), so there is no exploitable row correlation. The exponent alone carries ~0.8 bit.
- A plain 8-bit index + escape (no Huffman) gets 2.84-2.89%, which is **91-93% of the Huffman gain** with no serial decode.

## 5. CDNA2 ISA decode cost vs gain
- **Today:** 1 `buffer_load_short` + 1 `v_cvt_f32_f16` per (row, lane, step). Its latency is fully hidden under the code loads in the same batch.
- **32-lane Huffman, per symbol:** a 64-bit bit-window shift/`v_bfe` (~3 VALU), a length/symbol LUT `ds_read_u16`, an index-to-fp16 `ds_read`, consume plus a divergent refill (`v_cmp` + `s_cbranch_execz`), and a `ds_bpermute`/DPP fan-out to the 2 lanes per block. That is roughly **10-15 VALU + 2 LDS ops**, strictly serial within each lane's stream.
- **Pre-dot-loop storage:** 160-544 blocks/row × 4 rows/wave = 640-2176 scales, or 2.5-8.5 KiB/wave in fp32. At ×16 waves that is **40-136 KiB of LDS, but 0 B are free**. VGPR storage would need 10-34 more VGPRs on top of a 128 cap that already spills.
- **Net cost:** about **+10-15% VALU per weight byte** (`insts_per_wbyte` 0.101 → ~0.112-0.116) on a kernel that is issue/VALU-mixed and at its compute floor.
- **Net gain:** ~3.1% of bytes, of which only ~0.43-1.0 turns into time at 46-52% of peak. That gives **≈1.3-3.0% GEMV time before decode cost**, and the added VALU cancels it. The expected 27B np=1 end-to-end change is **-1.5 to +1.0% (central ≈0)**, below the **0.84% floor**. On top of that, the named kernel is not dispatched by default, so its live share is ≈0.

## 6. Verdict: STOP_IMMATERIAL / NO-GO
Blockers:
1. Wrong target kernel: `q8wv<8,1>` is an M=8 fallback, not batch-1, and not routed by default.
2. The in-place 34 B stride saves 0 B; a SoA repack is required.
3. LDS is 100% used.
4. The VGPR cap is already spilling.
5. The real-weight ceiling is 3.1-3.2% before framing, which falls under the box's own 3.0% gate once coder overhead is included, and serial Huffman VALU costs at least the remaining DRAM gain at the mt=3 compute floor.

**If ever revisited:** use a SoA 32 B code stream plus 8-bit-index scales (2.84-2.89%, decode is a parallel LUT lookup), targeting `q8m1_gemv` (M=1) and `q8wv_mul_mat_mfma8`, and gate it with a CPU converter that measures the file-level saving first.
