# MOE-TOKEN-ALPHA-CPU-SCREEN-1 — Zen 5 48T Nodes 2+3 ABBA + KLD Receipt

- **Verdict:** `DROP` (stock `k=8` retained; branch `s2-v14-moe-token-alpha-20261224@dfd5c8319` & patch archived)
- **Model & Hardware:** `Qwen4-35B-A3B-Q8_0` (`qwen4exp`, `k_train=8`), Zen 5 `48T` cool Nodes `2+3` (`48-95`, `--interleave=2,3`)
- **Unit Parity:** `test-moe-token-alpha-parity` **PASS** (`~1e-7 <= 1e-5` vs FP64 ref; bit-exact `alpha=1.0` at `r==k_train`); `TBO MUL_MAT_ID -b CPU` `1087/1087` PASS.

## Paired `tg128` ABBA (`48T` Nodes `2+3`)
| Arm | r | k_train | Run1 (t/s) | Run2 (t/s) | Mean (t/s) | Speedup vs r8 |
|---|---:|---:|---:|---:|---:|---:|
| r8_base | 8 | 0 | 39.34 | 41.94 | 40.64 | 1.0000x |
| r6_alpha | 6 | 8 | 41.75 | 43.82 | 42.78 | 1.0528x |
| r6_noalpha | 6 | 0 | 43.71 | 44.01 | 43.86 | 1.0792x |
| r4_alpha | 4 | 8 | 46.50 | 45.96 | 46.23 | 1.1376x |
| r4_noalpha | 4 | 0 | 46.33 | 46.22 | 46.28 | 1.1387x |

## WikiText-2 KLD vs Stock `k=8` (`32` chunks, `ctx=512`, `48T` Nodes `2+3`)
| Arm | Mean KLD | Median KLD | 95% KLD | 99% KLD | Same Top-1 (%) |
|---|---:|---:|---:|---:|---:|
| r8_aa | -0.000000 | -0.000000 | 0.000023 | 0.000037 | 99.988% |
| r6_alpha | 0.106817 | 0.034410 | 0.426017 | 1.127276 | 87.377% |
| r6_noalpha | 0.166031 | 0.055501 | 0.635198 | 1.749110 | 84.779% |
| r4_alpha | 0.269158 | 0.100361 | 1.064305 | 2.533669 | 80.466% |
| r4_noalpha | 0.532948 | 0.234471 | 2.073664 | 4.457078 | 71.998% |

**Conclusion:** Although Token-Alpha significantly reduces pruning damage vs unscaled pruning (Median KLD `-38%` at `r=6` and `-57%` at `r=4`; Top-1 `+2.60 pp` at `r=6` and `+8.47 pp` at `r=4`), both `r=6` and `r=4` violate the `GO` gate (`>=1.10x tg` at `KLD <=0.005`) by >10x on KLD (`r=6` also misses `1.10x` at `1.053x`). Early futility stop applied (Tool-JSON skipped per KLD gate failure) -> **`DROP`**.
