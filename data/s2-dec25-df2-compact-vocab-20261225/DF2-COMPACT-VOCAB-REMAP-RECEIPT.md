# DF2-COMPACT-VOCAB-SUBHEAD-1 — Frequency-Remapped Exact `-INF` Scatter (`f083cc254`)

- **Branch / Commit:** `s2-v14-df2-compact-vocab-20261225@f083cc254` (`df2_compact_vocab_subhead_v14_full.patch` off `eb237a79b`)
- **Map:** `/mnt/raid0/llm/tmp/qwen4_compact_vocab_49152.txt` (`K=49,152`, `8,660` IDs `>49,151`, SHA-256 `0fcbe6683163eb42...`)
- **Precision:** Removed `+1024/-1024` workaround -> exact `-INF` scatter; `test-df2-compact-vocab` **`max_abs_err = 0.0`** across `Q8_0/F16/BF16/Q4_K/Q6_K/F32`.
- **Live 4T 3-Way Stratified (`Qwen4-35B-A3B-Q8_0 + DFlash2-BF16`, `temp=0`, `n=32`):**
  | Stratum | Full (248K) | Contiguous 49K | Frequency-Remapped 49K | Remap vs Full | Lossless Parity |
  |---|---:|---:|---:|---:|---:|
  | `code` | `0.594` (`12.99 t/s`) | `0.594` (`13.86`) | **`0.594` (`14.21 t/s`)** | **+9.4%** | PASS (`eq=True`) |
  | `prose` | `0.500` (`12.68 t/s`) | `0.298` (`10.11`) | **`0.500` (`13.11 t/s`)** | **+3.4%** | PASS (`eq=True`) |
  | `rare_id` | `0.356` (`10.19 t/s`) | `0.356` (`10.70`) | **`0.356` (`12.61 t/s`)** | **+23.8%** | PASS (`eq=True`) |
  | `multilingual` | `0.333` (`10.19 t/s`) | `0.292` (`10.15`) | **`0.255` (`10.54 t/s`)** | **+3.4%** | PASS (`eq=True`) |
