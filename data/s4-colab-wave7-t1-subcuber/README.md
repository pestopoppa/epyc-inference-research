# Wave 7 Task 1: COLAB-RL-PACKING-AND-NPO-METRICS-1 — SubCuber A100 FP16 Screen (TRIGGERS >=5% HIP GATE!)

- Run: 2026-12-26, Colab NVIDIA A100-SXM4-40GB (`cc=8.0`, CUDA 13.0), `microsoft/subcuber@3ede466b`, `239s` total (`149s` build of 4 Ampere FP16 level-0/1 `.cu` files + `90s` bench), `0.29 CU` (`1670.76 -> 1670.47 CU`; v1 full-22-kernel timeout spent `2.10 CU`).
- Data-plane & NPO metric upgrades landed in `EIR@7d5c9fb8b` (`9/9` bare-Python pytest PASS, `0` ruff; `NPO` RL policy arm remains HELD on `M3`).
- **A100 FP16 Level-1 Strassen-Winograd vs Best Cubic (`cuBLAS`/`cuBLASLt`/`CUTLASS`, `op=TTT`, `streams=7`, `15` iters, `5` warmup):**
  - `2048^3`: cubic `0.0818 ms` (`210.1 TF`) vs SubCuber `0.1552 ms` (`0.527x`) — below crossover
  - `4096^3`: cubic `0.6493 ms` (`211.7 TF`) vs SubCuber `0.7023 ms` (`0.925x`) — below crossover
  - `4096x5120x5120` (Q27 4K proj): cubic `0.7437 ms` (`288.8 TF`) vs SubCuber `0.8287 ms` (`0.897x`) — below crossover
  - `8192x5120x5120` (Q27 8K proj): cubic `1.8821 ms` (`228.2 TF`) vs SubCuber `1.8890 ms` (`0.996x`) — at crossover
  - **`4096x13824x5120` (Q27 4K FFN):** `cublaslt` `2.5437 ms` (`227.9 TF`) vs **`ampere_f16_sw_interleaved_presum_low_fusion` `2.3793 ms` (`243.7 TF`) -> `1.0691x (+6.91%)`** — **TRIGGERS >=5% GATE!**
  - **`8192^3`:** `cublaslt` `3.9543 ms` (`278.1 TF`, `cublas` `4.8064 ms`) vs **`ampere_f16_sw_interleaved_presum_low_fusion` `3.7189 ms` (`295.7 TF`) -> `1.0633x (+6.33% vs cuBLASLt, +29.2% vs cuBLAS)`** — **TRIGGERS >=5% GATE!**
