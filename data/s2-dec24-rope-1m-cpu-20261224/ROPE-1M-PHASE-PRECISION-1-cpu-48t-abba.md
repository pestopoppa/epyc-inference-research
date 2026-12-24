# ROPE-1M-PHASE-PRECISION-1 — S2 CPU FP64 Leg (48T Nodes 2+3 ABBA Receipt)

- **Verdict:** `GO` (`v14` fold candidate; branch `s2-v14-rope-1m-cpu-20261224`, commit `7355e4695`, patch `rope_1m_phase_precision_cpu_v14.patch`)
- **Closure:** Completes the final S2 CPU `ops.cpp` leg alongside S1's MI210 `fp64` + shared FP64 oracle leg (`EIR@fae61af3b`).
- **Precision (`test-rope-1m-precision-cpu`, 312 cases, 64K–2M incl. held-out 1M/2M, all 5 modes + fused callers):**
  - Legacy `GGML_CPU_ROPE_FP64=0`: worst `max_abs_err = 8.843e-01`
  - New `GGML_CPU_ROPE_FP64=1`: worst `max_abs_err = 3.866e-07` (**PASS**, 25.9x inside `<= 1e-5` gate)
  - `test-backend-ops test -o ROPE -b CPU`: **PASS** for both `FP64=0` and `FP64=1`.

## End-to-End `Qwen4-35B-A3B-Q8_0` Zen 5 `48T` Nodes `2+3` ABBA (`A=FP64=0` vs `B=FP64=1`)

| Case | Depth | pp | tg | A1 (t/s) | A2 (t/s) | A_mean | B1 (t/s) | B2 (t/s) | B_mean | Delta % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| warm_d0 | 0 | 0 | 128 | 41.63 | 41.92 | 41.78 | 41.79 | 42.01 | 41.90 | +0.29% |
| warm_d0 | 0 | 512 | 0 | 956.42 | 921.38 | 938.90 | 963.52 | 957.17 | 960.35 | +2.28% |
| d8192 | 8192 | 0 | 128 | 39.08 | 39.52 | 39.30 | 39.22 | 39.03 | 39.12 | -0.44% |
| d8192 | 8192 | 512 | 0 | 794.15 | 811.04 | 802.60 | 800.54 | 812.63 | 806.59 | +0.50% |

- **End-to-end latency gate (`<= 1%` overhead): PASS** (`warm_d0` `tg128 +0.29%`, `pp512 +2.28%`; `d8192` `tg128 -0.44%`, `pp512 +0.50%`).
- **Isolated `test-backend-ops perf -o ROPE -b CPU` (56 shapes, 48T):** median `+16.72%` (`mean +17.47%`), completely amortized in full-model inference.
