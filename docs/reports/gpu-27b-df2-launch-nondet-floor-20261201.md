# GPU-27B-DF2-LAUNCH-NONDET Closure: Drafter Trajectory Mechanism & Cross-Server Quality-Gate Floor

- **Task:** `kv-cache-program.md:GPU-27B-DF2-LAUNCH-NONDET`
- **Date:** 2026-12-01
- **Status:** Closed (measurement passed in `ak-27b-df2-launch-nondet-gpu-20261121`; source audit verified on `C27-r3` `dc7f6eb49`; zero GPU / zero inference closure)
- **Durable JSON Receipt:** [GPU-27B-DF2-LAUNCH-NONDET-FLOOR.json](../data/c26-campaign-20261130/GPU-27B-DF2-LAUNCH-NONDET-FLOOR.json)

## 1. Named Mechanism Responsible

The launch-to-launch divergence on the served 27B+DFlash2 MI210 recipe (`-np 2 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa on --spec-type draft-dflash --spec-draft-n-max 7`) is **drafter trajectory amplification of ULP-level split-K atomic noise during multi-token verify (`M = 1..8`)**, not target-only prefill or `M = 1` target decode numerics.

1. **Empirical Isolation (`ak-27b-df2-launch-nondet-gpu-20261121`, `C17` `1b83c6967`, 6,781-token prompt, `N = 6` fresh launches per arm):**
   - **Arm C (target-only, `-ub 2048`, `M = 1` decode):** `15/15` pairs greedy-identical, `max_pairwise_kld = 0.0` (min `0.0`, median `0.0`). Every launch selects token `15` at position 4 (`p = 0.201733` vs token `21` `p = 0.190536`, margin `0.057102` nat).
   - **Arm A (served DFlash2, `-ub 2048`, verify `M = 1..8`):** `7/15` pairs greedy-identical (`8/15` diverge at `k = 4`), `unimodal = false`. At `k = 4`, launches `{A0, A2, A3, A4}` pick token `21` (`margin = 0.018455..0.081757` nat) while `{A1, A5}` pick token `15` (`margin = 0.013740..0.049807` nat).
   - **Up-to-first-diff top-20 KLD across 15 Arm A pairs:** `min = 0.000137`, `p25 = 0.000290`, `median = 0.001804`, `p75 = 0.001932`, `p90 = 0.009511`, `max = 0.010045` (`mean = 0.002948`, `stdev = 0.003733`).
   - **Full-16-token top-20 KLD across 15 Arm A pairs:** `min = 0.000137`, `median = 0.065049`, `max = 0.074492` (`pos 5` immediately after the `k = 4` flip reaches `0.624–0.802` KLD), which directly accounts for the `~0.08` full-window cross-server KLD seen earlier in `ak-kpf64-snapslot-27b-mtp-gpu-20261121-r3`.

2. **Kernel & Drafter Source Audit (`C17` `1b83c6967` vs `C27-r3` `dc7f6eb49`):**
   - **Primary `DET=0` culprit (now default-fixed in `C27-r3`):** Under DFlash2 verify (`M = 1..8`), `ggml_cuda_mul_mat` (`ggml/src/ggml-cuda/ggml-cuda.cu:2150-2262`) dispatches `Q8_0` weights `<= 6 MiB` at `M = 5..16` to `ggml_cuda_q8_skinny` (`mmq-q8-skinny.cu`), which on `C17` (`1b83c6967`) and `C21` (`98ff8a42a`) flushed stream-K wave partials via unordered `unsafeAtomicAdd`. Corroborated by `spec_id_noise2_gpu_arm_b_skinny_off` (`0/64` vs `14–18/64`) and `c26_27b_champ_d16k_det_on` (`0/10` vs `9/10` pairwise mismatches). In `C27-r3` (`dc7f6eb49`), both `GGML_HIP_Q8_SKINNY_DET` (`mmq-q8-skinny.cu:58`) and `GGML_HIP_Q8_MF_DET` (`mmq-q8-mf.cu:136`) default to `1` (agent-scope ticket barriers).
   - **Why drafter trajectories still diverge cross-width / under non-greedy or rocBLAS paths in `C27-r3` (`dc7f6eb49`):**
     - **Cross-width verify transitions:** Even with `DET=1`, target-only (`M = 1`) vs DFlash2 verify (`M = 1..8`) or truncated vs full verify (`M = 1..7` vs `M = 8` in `c26_27b_champ_d16k_det_on`, `25/25` cross-pairs differing) executes different `MMVQ` -> `Q8_SKINNY` -> `FATTN_VEC_TILE_MMA`/`VATTN_RF=7` reduction orders. Any trajectory flip changes subsequent draft block sizes and verify widths `M`, preventing re-convergence.
     - **DFlash2 selector RNG (`common/speculative.cpp:2078-2118`):** Greedy mode (`dp.temperature <= 0.0f`) uses deterministic `std::max_element`, whereas `dp.temperature > 0.0f` with `dp.seed == LLAMA_DEFAULT_SEED` seeds `selector_rng[seq_id]` from `high_resolution_clock`.
     - **Residual `rocBLAS` atomics (`ggml/src/ggml-cuda/common.cuh:1529`, `ggml-cuda.cu:1724-1739`):** `rocblas_set_atomics_mode` is still absent in `dc7f6eb49`, leaving non-quantized F16/BF16/F32 GEMMs (including DFlash2 drafter projections) under `rocblas_atomics_allowed`.

## 2. Documented Per-Launch Floor for Cross-Server Quality Gates (Served 27B Path)

| Regime | Configuration / Scope | Measured Launch-to-Launch Floor | Cross-Server Gate Policy |
|---|---|---|---|
| **Target-only (`no -md`)** | `27B Q8_0`, `-ub 2048`, `M = 1` | **`0.0` KLD** (`0/15` mismatches) | Exact single-launch cross-server greedy & KLD identity (`<= 1e-4` / `0.0`). |
| **Served 27B+DFlash2 (`DET=1`, fixed verify width)** | `C26`/`C27-r3` (`Q8_SKINNY_DET=1`, `Q8_MF_DET=1`, greedy or fixed seed, identical `p_min`/`n_max`) | **`0.0` KLD** within fixed width (`0/10` in `c26_27b_champ_d16k_det_on`) | Valid for same-width A/A; **invalid** across arms that change verify width `M` (`p_min`, `n_max`, spec vs nospec). |
| **Served 27B+DFlash2 (`DET=0` / legacy stores)** | `C17` (`1b83c6967`), `ak-27b-df2-launch-nondet-gpu-20261121` | **`0.010045` KLD** up-to-first-diff (`max`, `median = 0.001804`); **`0.074492` KLD** full 16-tok mean | **Do not use `0.003` single-launch KLD gate.** Use `max(0.0201, 2 * row_AA_max_kld)` up-to-first-diff (or `0.08` full-window) across `R >= 3` launches, **or** gate within-server (`fresh vs restore`). |

### Rule for Cross-Server Quality Gates on Served 27B
1. Single-launch cross-server KLD gates with threshold `<= 0.003` **must not** be run on `DET=0` 27B+DFlash2 servers.
2. Prefer **within-server** (`fresh vs restore` inside one process, ratified in `ak-kpf64-snapslot-27b-mtp-gpu-20261121-r4`) or **target-only (`no -md`)** when testing target numerical equivalence (`floor = 0.0`).
3. For cross-server A/B comparisons on served 27B+DFlash2, require `DET=1` (`C26`/`C27-r3` default) plus `R >= 3` launches per arm with a per-row empirical A/A floor (`spec-decode-run-nondeterminism-20261122.md` §3), or apply the documented `DET=0` floor (`0.0201` up-to-first-diff / `0.08` full-window).

## 3. Optional Follow-Up Fix Box (Ready to File Under `kv-cache-program.md`)

> Note: `GGML_HIP_Q8_SKINNY_DET=1` and `GGML_HIP_Q8_MF_DET=1` already closed the primary `DET=0` atomic source in `C26`/`C27-r3`. The sole unpinned atomic source remaining in `dc7f6eb49` `ggml/src/ggml-cuda/` is `rocblas_atomics_allowed` on non-quantized F16/BF16/F32 GEMMs.

```markdown
- [ ] **GPU-27B-ROCBLAS-ATOMICS-DET** [non-inference] Pin `rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed)` behind `GGML_DETERMINISTIC` / `GGML_HIP_ROCBLAS_DET=1` at handle creation (`ggml/src/ggml-cuda/common.cuh:1529`) on an experimental branch off `C27-r3` (`dc7f6eb49`), closing the residual non-quantized GEMM atomic path for F16/BF16/F32 drafter/target projections.
      · done when: `rocblas_set_atomics_mode` is wired behind the deterministic knob with a unit/build check verifying zero regression vs default path and `GPU-27B-DF2-LAUNCH-NONDET` follow-up parity.
      · gate: none
```
