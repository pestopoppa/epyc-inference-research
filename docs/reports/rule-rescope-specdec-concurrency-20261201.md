# RULE-RESCOPE: Regime-Scoped Speculative Decoding Concurrency Rule

- **Task:** `speculative-decoding.md:RULE-RESCOPE` (INF-50)
- **Date:** 2026-12-01
- **Status:** Re-scoped and empirically verified (zero-GPU / zero-inference synthesis of retained C26/C27, DF2-5, C8, and E22 measurements)
- **Durable Receipt:** [`RULE-RESCOPE.json`](../../data/c26-campaign-20261130/RULE-RESCOPE.json)

## 1. Summary of the Re-Scope

The unqualified `fable5` lever-category rule (`handoffs/completed/mi210-serving-program.md:1129`, folded from `fable5-window2-findings-05c-mi210-lever-category-matrix.md`):

> *"All spec-dec levers (L8/L10/L11/L12/L13) are a single-stream story. Their gain degrades toward zero as batch rises — at B=32 the slots already saturate compute, so a batched verify competes with real work instead of filling an idle pipe. MTP is fundamentally a B=1 lever."*

is **over-broad and contradicted** outside the GPU-MoE/MTP regime where it was derived:

1. **External MTP concurrency (`rtx6kpro`, `docs/research-intake/rtx6kpro-20260907.md`):** MTP speedup remains flat across concurrency (`+51.5%` at C1 to `+52.3%` at C32).
2. **Dense 27B DFlash2 concurrency (`DF2-5`, `handoffs/archived/2026-11-pre-reset/speculative-decoding.md:2193-2206`):** On `Qwen3.8-27B Q8_0 + DFlash2` (`MI210`), DFlash2 outperforms MTP by **`+28.4%` -> `+48.9%` -> `+47.0%` -> `+47.8%`** across `1 -> 2 -> 4 -> 8` in-flight requests (`70.0 -> 117.2 -> 153.6 -> 155.0 t/s` vs no-draft `26.6 -> 31.4 -> 54.2 -> 58.0 t/s`), with flat per-slot acceptance (`0.6205 -> 0.6294` for DFlash2; `0.4782 -> 0.4818` for MTP).
3. **Dense 27B DFlash2 served kernel mechanics (`Q8-MULTICOL-GEMV-1`, `VATTN-LIMITER-1`, `C8`):**
   - Champion `ef81196d5` (`docs/design/champion-max-performance-20260908.md`): `79.25` (`np=1`) -> `109.41` (`np=2`) -> `167.76` (`np=4`) -> `179.12 agg tok/s` (`np=8`).
   - `c8-fold0-gate-20261107` LongHealth ~32.7k decode-only `np=4`: `100.2 -> 119.6 agg tok/s` (`+19.3%`), with `c8-decode-x-sweep-20261107-r2` / Harvest #10 Q2 confirming `X in {3,5,7}` (`block_size=8` cap) holds `np=4` viability (`X=3 ~ X=7`).
   - `Q8-MULTICOL-GEMV-1-EFC36F1B9-MI210.json`: extending `q8wv_multicol` MFMA16 to `ncols=9..16` fixes the `M > 8` verify-batch cliff identified in `VATTN-LIMITER-1-AND-Q8-MULTICOL-MI210.json` (`pp12` `+49.4%` `158.04 -> 236.18 t/s`, `pp16` `+42.2%` `212.46 -> 302.16 t/s`, `548.6 GB/s`) and delivers **`+9.56%` on served `np=4` DFlash2 (`71.03 -> 77.82 t/s`, `wall_s 9.01 -> 8.224 s`)** while `np=1` stays within `-0.4%..-2.0%`.

**Rule replacement:** Replace the unqualified single-stream rule with the three-regime matrix below.

## 2. Three-Regime Speculative Concurrency Matrix

| Regime | Representative Stack | Scaling Behavior (`np=1 -> np=4..8+`) | Binding Mechanism & Guardrails |
|---|---|---|---|
| **(a) GPU-MoE / MTP** | `Qwen3.6-35B-A3B` Q8_0 + MTP, `gemma-4-26B-A4B` MTP (`MI210`) | **Single-stream / neutral-to-degrading at batch.** Plain single-stream GPU MoE (`~101 t/s`) beats/matches MTP (`-1.6%` neutral at production temp `0.1-0.3` with `de447119f`); plain MoE aggregate scales directly (`408.3 t/s` @ `B=32`, `1548 t/s` bf16+`-fa1` @ `B=128`). | **Active-expert-union bound + compute saturation:** each verified batch `M = np * (1 + X)` widens the routed expert union across slots, reading nearly all experts per layer and saturating expert-MMQ/compute (`mmid` low-batch MMQ regresses `-10.5%..-30%`). The original `fable5` single-stream rule remains valid **only within this regime**. |
| **(b) Dense GPU Block Drafters** | `Qwen3.8-27B Q8_0 + DFlash2`, `Inkling-2-Mini + dspark` (`MI210`) | **Scales cleanly across `np=1..8`** (`DF2-5`: `+28.4% -> +47.8%` over MTP; `Q8-MULTICOL-GEMV-1`: `np=4` `77.82 t/s`, `+9.56%`; `INK2-MI210-7615E2F7A-DSPARK-DIAG`: `91.56 t/s` `np=4` `n_max=3` with `AK_CPY_BATCH=1`). | **Dense weight-reuse arithmetic intensity:** dense layers already load 100% of weights per forward pass, so verifying `M = np * (1 + X)` tokens amortizes the same HBM weight sweep across `M` columns. Scaling holds when (1) `M=9..16+` stays on a weight-reuse multi-column/MFMA16 kernel (`q8wv_multicol`) rather than hitting an `M>8` dispatch cliff, (2) drafting is O(1)/low-overhead (`DFlash2` block forward vs deep AR draft; `INK2` `n_max=5` drops to `74.51 / 42.37 t/s` vs `n_max=3` `91.56 / 67.99 t/s`), and (3) `AK_CPY_BATCH` / KV-unified avoids slot serialization. Breaks only at much higher `B` once compute-bound GEMM saturates. |
| **(c) CPU Multi-Stream MTP / DSpark (`E22`)** | `E22` DDR5-5600 (`117.8-124.8` 24T, `248.8` 48T, `485.9-539.3 GB/s` 96T): `Q38FN` + MTP, `35B-A3B` + MTP, `DS41F` + DSpark | **Single-instance `np=1` MTP wins on `E22`** (`Q38FN` 48T `D4_p0.50`: `20.69 t/s` `+63.4%` at `d4k`, `22.88 t/s` `+95.6%` at `d16k`; `A3B` 24T `D4_p0.75`: `27.12 t/s` `+11.2%` at `d4k`). **Multi-stream (`np > 1`) hits NUMA BW + expert-union ceiling.** | **Dual ceiling (NUMA DRAM BW + MoE expert union):** CPU instances saturate NUMA channel bandwidth quickly (`1-NUMA` vs `4xquarter` vs `96T`), and MoE multi-slot verify (`DS41F np=4`: `47.36 sum_slot` / `45.40` steady `-td 4`, `59.6%` acc) expands the active-expert union across concurrent slots (`--spec-draft-p-min 0.0` + `--kv-unified` avoids `split_equal` serialization, but net verify bytes still scale with active expert union). |

## 3. Empirical Anchors (Retained Data)

1. **`Q8-MULTICOL-GEMV-1-EFC36F1B9-MI210.json`** (`data/c26-campaign-20261130/Q8-MULTICOL-GEMV-1-EFC36F1B9-MI210.json`):
   - `Qwen3.8-27B-Q8_0 + DFlash2-Q8_0` (`n_max=15`, `MI210`, `q8_0` KV):
   - `llama-bench` `pp12`: `158.04 -> 236.18 t/s` (`75.93 -> 50.81 ms`, `-33.08%` step time, `+49.4%` t/s); `pp16`: `212.46 -> 302.16 t/s` (`75.31 -> 52.95 ms`, `548.6 GB/s`, `+42.2%` t/s).
   - Served `np=1`: neutral/slightly negative (`-1.96%` `d0`, `-0.43%` `d4k`, `-0.99%` `d16k`).
   - Served `np=4`: **`71.03 -> 77.82 agg t/s` (`+9.56%`, `wall_s 9.01 -> 8.224 s`)** — isolating the multi-column verify gain specifically to concurrent `np=4` serving.
2. **`VATTN-LIMITER-1-AND-Q8-MULTICOL-MI210.json`** (`data/c26-campaign-20261130/VATTN-LIMITER-1-AND-Q8-MULTICOL-MI210.json`):
   - `p=8` `q8wv_mul_mat<8,1>`: `46.73 ms/step` (`621.7 GB/s`) -> `p=16` fallback to `mul_mat_q<Q8_0, mmq_x=16>`: `77.75 ms/step` (`386.5 GB/s`, `+29.2 ms/step` / `+60.2%` cliff), vs `d0 -> d32k` verify-attention delta of only `+6.92 ms` (`8.2%` of step time).
3. **`INK2-MI210-7615E2F7A-DSPARK-DIAG.json`** (`data/c26-campaign-20261130/INK2-MI210-7615E2F7A-DSPARK-DIAG.json`):
   - Plain batched (`kvu0`): `np1=63.38 -> np2=88.12 -> np4=130.6 -> np8=181.66 agg t/s` (`kvu1`: `61.09 -> 76.82 -> 107.03 -> 136.29`).
   - `np=4` DSpark (`n_max=3`): `/completion` `91.4` (`kvu0`), `77.99` (`kvu1`), **`91.56 t/s` (`kvu1 + GGML_CUDA_AK_CPY_BATCH=1`, `acc 0.7378`)**; raising `n_max=5` degrades to `74.51` (`/completion`) and `42.37` (`/v1/chat/completions`, `acc 0.262`), demonstrating that dense GPU concurrent spec-dec scales when draft length and KV-copy overhead stay bounded.
4. **`DF2-5` & `c8-decode-x-sweep-20261107-r2`** (`handoffs/archived/2026-11-pre-reset/speculative-decoding.md:2193-2206`, `handoffs/active/speculative-decoding.md:222,249-253`):
   - `DF2-5`: `DFlash2` `70.0 / 117.2 / 153.6 / 155.0 t/s` across `1/2/4/8` in-flight (`+28.4% / +48.9% / +47.0% / +47.8%` vs MTP; flat per-slot acceptance `0.6205 -> 0.6294`).
   - `c8-decode-x-sweep` / Harvest #10 Q2: `DFlash2` `X in {3,5,7}` (`block_size=8` cap) keeps `np=4` viable (`X=3 ~ X=7`), whereas `n_q=1` GQA-verify (`MIN_NQ=1`) targets non-speculative long-context single-stream decode (`+25%` at `d128k`).
5. **`E22` CPU Spec-Dec Calibration** (`data/c26-campaign-20261130/c26_post1129_specdec_recal_q38fn_48t_nodes23.json`, `c26_post1129_specdec_recal_a3b_24t_node1.json`, `B5-SPECDEC-QUANTKV-A3B-CPU-NODE1.json`, and `DS41F np=4` record at `handoffs/active/speculative-decoding.md:280`):
   - Single-stream `48T` `Q38FN UD-IQ4_XS` (`D4_p0.50`): `20.69 t/s` (`+63.4%` vs `D0 12.66`) at `d4k`, `22.88 t/s` (`+95.6%` vs `D0 11.70`) at `d16k`.
   - Single-stream `24T` `Qwen3.6-35B-A3B Q8_0`: `27.12 t/s` (`+11.2%`, `D4_p0.75`) at `d4k`, `22.81 t/s` (`+5.5%`, `D4_p0.50`) at `d16k`; `B5` confirms `q8_0` KV holds `0.7934` acc and `26.172 t/s` at `d8k` (`Pinsker pass`).
   - Concurrent `DS41F np=4` on CPU+hybrid (`-td 4`): `47.36 sum_slot` (`45.40` steady, `59.6%` acc) — bounded by NUMA bandwidth + MoE expert-union expansion.

## 4. Operational Guidance

- **Do not apply** the `fable5` single-stream/batch-degradation rule to dense GPU block drafters (`Qwen3.8-27B + DFlash2`) or extrapolate dense GPU concurrency scaling to GPU-MoE or NUMA-bound CPU MoE.
- **Keep `fable5` scoped** strictly to GPU-MoE/MTP (`gemma4-MTP`, `Qwen3.6-35B-A3B` GPU-MTP) where active-expert union expands with batch.
- **Evaluate every concurrent spec-dec lever** by `(architecture class x drafter type x substrate x verify batch M = np*(1+X))`, reporting per-slot acceptance, verifier step rate, and aggregate tok/s separately.
