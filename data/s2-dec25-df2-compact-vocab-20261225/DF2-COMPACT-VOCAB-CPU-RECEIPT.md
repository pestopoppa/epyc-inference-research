# DF2-COMPACT-VOCAB-SUBHEAD-1 — CPU Prototype & Stratified Lossless Parity (2026-12-25)

- **Branch / Commit:** `s2-v14-df2-compact-vocab-20261225@f93c526ea` (atop `eb237a79b`, toggle `LLAMA_DFLASH_COMPACT_VOCAB=K`, default `0` OFF; `MXFP8`/`NVFP4` rejected fail-closed)
- **Patch:** `df2_compact_vocab_subhead_v14.patch`
- **Microbench (`test-df2-compact-vocab`, `m=248,320 -> 49,152, k=2048, n=8`, 4T):**
  - `Q8_0`: `max_abs_err = 0`, `40.5 -> 5.1 ms` (**`7.95x`**)
  - `F16`: `max_abs_err = 0`, `45.3 -> 7.7 ms` (**`5.92x`**)
- **Live Stratified Lossless Verification (`Qwen4-35B-A3B-Q8_0 + DFlash2-BF16`, `K=49,152` vs full `248,320`, 4T):**
  | Stratum | Lossless Greedy Parity | Full Acc | Compact Acc | Full t/s | Compact t/s | Delta |
  |---|---:|---:|---:|---:|---:|---:|
  | `code` | PASS | 0.594 | 0.594 | 9.168 | 15.082 | **+64.5%** |
  | `rare_id` | PASS | 0.356 | 0.356 | 10.602 | 11.579 | **+9.2%** |
  | `multilingual` | PASS | 0.333 | 0.292 | 10.885 | 10.758 | -1.2% |
  | `prose` | PASS | 0.500 | 0.298 | 12.600 | 10.952 | -13.1% |
- **Key Takeaway:** Target verification is 4/4 bit-exact lossless; contiguous `[0..49151]` excels on code (`+64.5%`) and rare identifiers (`+9.2%`) while dropping prose acceptance (`0.500->0.298`), proving why frequency-ordered remap (`LLAMA_DFLASH_COMPACT_VOCAB_MAP`) is needed for general prose/multilingual traffic.
