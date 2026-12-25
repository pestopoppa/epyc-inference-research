# DSPARK-ANCHOR-STRIDED-VIEW-1 — S2 CPU Leg (48T Nodes 2+3 Bit-Exact ABBA Receipt)

- **Verdict:** `GO` (`v14` fold candidate: `eb237a79b` + S2 test/toggle `215cb3d80`; closes box `[x]` alongside S1 MI210 `EIR@6703c3028`).
- **CPU `GET_ROWS` strided `src1` audit:** All CPU kernels in `ggml/src/ggml-cpu/ops.cpp` index via `i10*nb10 + i11*nb11 + i12*nb12` with zero contiguity assert on `src1`; `test-backend-ops test -o GET_ROWS -b CPU` **`121/121` PASS** (incl. new `test_get_rows_strided_ids`).
- **Hardware:** Zen 5 `48T` cool Nodes `2+3` (`48-95`, `--interleave=2,3`), same-binary `A1/B1/B2/A2` (`LLAMA_DFLASH_ANCHOR_STRIDED=0` vs `=1`, `--temp 0 --seed 42`).

| Active Site / Model Pair | Prompt | Bit-Exact (all 4 arms) | Accept (A = B) | A mean (t/s) | B mean (t/s) | Delta % |
|---|---|---:|---:|---:|---:|---:|
| `dflash.cpp:1540` Qwen4-35B-A3B-Q8_0 + DFlash2-BF16 | `code_rbt` | **True (0 diff)** | `152/306` | 51.70 | 52.63 | +1.79% |
| `dflash.cpp:1540` Qwen4-35B-A3B-Q8_0 + DFlash2-BF16 | `math_dp` | **True (0 diff)** | `168/259` | 63.57 | 64.21 | +1.00% |
| `dflash.cpp:770` DS41F-1214-AD-MXFP4 + DSpark-1017 | `code_rbt` | **True (0 diff)** | `84/127` | 9.06 | 9.18 | +1.30% |
| `dflash.cpp:770` DS41F-1214-AD-MXFP4 + DSpark-1017 | `math_dp` | **True (0 diff)** | `78/147` | 9.09 | 9.05 | -0.49% |

- Every arm passes bit-exact greedy parity (`0` diff), identical acceptance counts, and zero regression `> 0.5%` (DS41F mean `+0.41%`, Qwen4 mean `+1.40%`).
