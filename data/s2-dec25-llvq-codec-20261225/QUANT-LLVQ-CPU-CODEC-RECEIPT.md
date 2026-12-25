# QUANT-LLVQ-CPU-CODEC receipt (2026-12-25, CPU-only, 0 GPU)

Codec: `scripts/analysis/llvq_cpu_codec.py`; tests `tests/test_llvq_cpu_codec.py` (8/8 PASS, ruff clean).
Source: Qwen4-35B-A3B-Q8_0 `blk.0.ffn_gate_exps.weight` expert 0, first 16 rows x 2040 cols.

- Leech invariants (parity, sum = 4m mod 8, Golay class set, norm 0 or >= 32): 0 violations on 1200 encoded and 300 random-index points.
- Golay G24 weight distribution 1/759/2576/759/1 verified against an independent parity-check matrix.
- Codebook is a bounded sub-codebook of Lambda_24 (47 used index bits in a 48-bit word, 1 reserved). It is not the full shell.
- Roundtrip encode -> pack48 -> unpack48 -> decode: 0 mismatches over 1024 random vectors and 0 over the real 16-row slice.
- Fused vs decoded dot: max_abs_err below 1e-6 on real rows (about 1.5e-8 on a spot check; limit 1e-5).
- Effective BPW = 2.0 + 16/(24*group_blocks): 2.039216 at 17 blocks/scale (used here), 2.666667 at 1 block/scale.
  Reference: IQ2_XXS 2.0625, IQ2_XS 2.3125, EXL3 2.0.

| scheme | BPW | MSE | SNR dB |
|---|---|---|---|
| LLVQ (sub-codebook) | 2.039216 | 0.000129 | 7.703948 |
| IQ2 proxy (Lloyd-Max 4-level, g256) | 2.0625 | 0.000108 | 8.482972 |
| uniform 2-bit, matched group | 2.039216 | 0.000311 | 3.870039 |

Finding: LLVQ beats matched-BPW uniform 2-bit by 3.8 dB but trails the Gaussian Lloyd-Max IQ2 proxy by 0.78 dB.
The sub-codebook and encoder are not optimal (ternary offsets, greedy parity fixer, top-8 codewords).
Quality gap is codec-design driven, so this receipt does not decide GO/DROP. The HIP GEMV and KLD legs are not done.
