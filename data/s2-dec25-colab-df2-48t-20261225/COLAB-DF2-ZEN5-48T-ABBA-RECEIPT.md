# COLAB-DF2-BLOCK16-SWEEP-1 & COLAB-DF2-FT1-REALIGN-PILOT-1 — Zen 5 `48T` ABBA Receipt (2026-12-25)

- **Hardware / Protocol:** AMD EPYC 9655 `48T` cool Nodes `2+3` (`numactl --interleave=2,3 taskset -c 48-95`), `Qwen4-35B-A3B-Q8_0` vs incumbent `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`B8_n7`), frozen `v13.1@b50185a54`, ABBA (`A1,B1,B2,A2`), 4 chat+code prompts (`n=256, T=0.6`), `A==A` `4/4` & `B==B` `4/4` deterministic.

| Arm | `n_max` | Incumbent (`B8_n7`) | Challenger | Delta | Inc Acc | Chal Acc |
|---|---:|---:|---:|---:|---:|---:|
| `df2_ft1_w4_scaleup_n7` | 7 | 49.77 t/s | 47.50 t/s | **-4.56%** | 0.303 | 0.284 |
| `df2_ft1_w5_dfusion_n7` | 7 | 51.66 t/s | 49.85 t/s | **-3.50%** | 0.303 | 0.303 |
| `df2_block16_n7` | 7 | 51.80 t/s | 44.22 t/s | **-14.63%** | 0.303 | 0.240 |
| `df2_block16_n15` | 15 | 51.87 t/s | 32.00 t/s | **-38.31%** | 0.303 | 0.114 |

- **Joint Verdicts (pairing S1 MI210 `EIR@aa5f38370` + `Wrap-Up #364`):**
  1. **`COLAB-DF2-BLOCK16-SWEEP-1` -> UNANIMOUS `DROP`** (`-14.63%` at `n_max=7`, `-38.31%` at `n_max=15` on Zen 5 `48T`, mirroring MI210 collapse).
  2. **`COLAB-DF2-FT1-REALIGN-PILOT-1` -> `GO_MI210_ONLY (W4_n7 +12.5% MI210) / DO_NOT_PROMOTE_CPU`** (`W4_n7 -4.56%`, `W5_n7 -3.50%` on Zen 5 `48T`; keep incumbent BF16 `B8_n7` on CPU, retain `W4_n7` for MI210).
