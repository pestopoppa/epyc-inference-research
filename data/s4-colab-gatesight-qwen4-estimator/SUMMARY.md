# S4 Colab Training & Screen: `KVC-GATESIGHT-QWEN4-ESTIMATOR-1`

- **Date:** 2026-12-28
- **Session:** `S4: Colab` (`8077427d-a552-4f90-b883-6d90b39c8a6f`)
- **Model:** `Qwen/Qwen4-35B-A3B` (`revision=c93e56b88723044caa5fb44d752795e41f7a0cc8`, BF16; `40` layers = `30` GDN [`16k/32v`, `head_dim=128`, `gguf_to_hf_head_perm = [2,16]->[16,2]` recorded] + `10` QSA [`16q/2kv`, `head_dim=256`, `partial_rotary_factor=0.25 -> rotary_dim=64`, `indexer_compress_ratio=4`, `indexer_budget=2048`]; PLE `.ngram_embedding` kept on CPU, `70.1 GB` active weights on `G4` RTX PRO 6000 `95 GiB`).
- **Verdict:** **Joint `(0.8, 0.5)` Gate: `DROP` (`PASS@0.8` / `FAIL@0.5`, `FOLD: no-promote`)**.
  - **`keep = 0.8` PASS:** `gatesight_block4_max@0.8` hit **`59/60` strict / `60/60 (100%)` lenient** (`20/20` binding, `19/20` strict / `20/20` lenient lookup, `20/20` niah, **`top20_KL = 0.007860`**); `gatesight_max@0.8` hit **`58/60`** (`top20_KL = 0.008297`), crushing `knorm@0.8` (`36/60`, `KL=0.397`), `random@0.8` (`25/60`), and `ea_deployed@0.8` (`1/60`, `KL=2.208`).
  - **`keep = 0.5` FAIL:** Best uniform GateSight arms (`gatesight_block4_max@0.5` and `gatesight_max@0.5`) hit **`44/60`** (`20/20` binding, `19–20/20` niah, **`4–5/20` lookup**, `KL=0.280–0.462`) vs `>= 57/60` gate (still crushing `knorm@0.5` `29/60`, `random@0.5` `3/60`, and `ea_deployed@0.5` `0/60`, `KL=2.513`).
- **Colab Budget:** **`12.45 CU` total** (`1,572.94 -> 1,560.49 CU`, within `<= 15.0 CU` hard cap): `5.04 CU` final v2 run (`1,720.4s` on `G4`), `5.14 CU` v1 run (`1,500.8s` on `G4`), `1.21 CU` PLE placement debug, `1.06 CU` aborted A100-40GB fallback. Verified idle: `0.00 CU/hr`, `0` active assignments.
- **Permanent Archive (incl. 2.95 MB `mlp_scorers_umax.npz`):** `/mnt/raid0/llm/models/adapters/gatesight_qwen4/`
  - `mlp_scorers_umax.npz` (`121` keys, `free3` `20` MLPs: `d_in=288` L3, `576` L7–L39, `sha256=f1e4d3ab8667670b3e3be762ef5975076968dd8c5685ea230ebddb88ab9eca60`)
  - `gate_heads.json` (`10 x 16` output gate means, `sha256=6bf477f01dd9c2e7234f56672d39de17880280fd1d4208ec21f985a0248ecc96`)

## Verification Gates Passed (v2, `500` Packed 1K Docs = `511,796` Tokens, `0` Leaks)

- **Stage 1 LOO Gates (doc 0):** `GATE-A` `max_abs = 2.83e-6` (`16/16` PASS), `GATE-B` `max_rel_l2 = 0.0135 < 0.05` (PASS), `GATE-C` `max_err = 5.96e-7 < 1e-4` (PASS).
- **Stage 2 Held-Out Validation (`20` heads, `16` epochs, `511,796` tokens):** `mean Spearman rho = 0.4728` (max `0.6629`), `mean overlap@20% = 46.67%`, `mean cov@20% = 64.94%`.
- **Stage 3 QSA Hook Sanity (item 0):** `keep=1.0` A/A identity `max_abs_logit_diff = 0.0`, `top20_kl = 0.0`; middle-eviction anti-no-op `max_abs_logit_diff = 13.71875`.

## Stage 3 v2 60-Item `ea_pool_60items.json` (`sha256=b339748f...`) Results

| Arm | Strict | Lenient | Binding | Lookup | NIAH | Top-20 KL | Full KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full` | 60/60 | 60/60 | 20/20 | 20/20 | 20/20 | 0.000000 | 0.000000 |
| `gatesight_block4_max@0.8` | **59/60** | **60/60** | 20/20 | 19/20 | 20/20 | **0.007860** | 0.009665 |
| `gatesight_max@0.8` | **58/60** | 58/60 | 20/20 | 18/20 | 20/20 | 0.008297 | 0.009269 |
| `gatesight_block4_gate@0.8` | 55/60 | 55/60 | 20/20 | 15/20 | 20/20 | 0.111642 | 0.114008 |
| `gatesight_flat@0.8` | 50/60 | 50/60 | 20/20 | 10/20 | 20/20 | 0.103638 | 0.105300 |
| `gatesight_gate@0.8` | 46/60 | 46/60 | 20/20 | 6/20 | 20/20 | 0.140355 | 0.142911 |
| `knorm@0.8` | 36/60 | 37/60 | 15/20 | 1/20 | 20/20 | 0.397360 | 0.414006 |
| `random@0.8` | 25/60 | 25/60 | 9/20 | 7/20 | 9/20 | 0.455569 | 0.459413 |
| `ea_deployed@0.8` | 1/60 | 1/60 | 0/20 | 1/20 | 0/20 | 2.208099 | 2.289640 |
| `gatesight_block4_max@0.5` | 44/60 | 44/60 | 20/20 | 4/20 | 20/20 | 0.462246 | 0.467282 |
| `gatesight_max@0.5` | 44/60 | 44/60 | 20/20 | 5/20 | 19/20 | 0.280161 | 0.285044 |
| `gatesight_block4_gate@0.5` | 41/60 | 41/60 | 20/20 | 1/20 | 20/20 | 0.590927 | 0.597448 |
| `gatesight_gate@0.5` | 39/60 | 39/60 | 20/20 | 0/20 | 19/20 | 0.475980 | 0.488974 |
| `gatesight_flat@0.5` | 39/60 | 39/60 | 20/20 | 0/20 | 19/20 | 0.404527 | 0.412384 |
| `knorm@0.5` | 29/60 | 30/60 | 13/20 | 0/20 | 16/20 | 0.672255 | 0.723593 |
| `random@0.5` | 3/60 | 3/60 | 2/20 | 0/20 | 1/20 | 1.488293 | 1.522985 |
| `ea_deployed@0.5` | 0/60 | 0/60 | 0/20 | 0/20 | 0/20 | 2.513496 | 2.624009 |

## Key Engineering Findings
1. **Why `block4_max` lifted `@0.8` from `46/60` (`KL=0.140`) to `59/60` strict / `60/60` lenient (`KL=0.00786`):** `Qwen4-35B-A3B` has only `2` KV heads per QSA layer and `indexer_compress_ratio = 4`. Pooling per-head scores via `max` (matching GateSight Flash-Next `head_merge=max`) and aligning to 4-token QSA blocks prevents mid-number digit bisection (`7808556 -> 7808566` in v1) while retaining a single global uniform keep-list (zero ragged per-layer KV surgery).
2. **Why `@0.5` missed (`44/60`):** `binding` (`20/20`) and `niah` (`20/20`) stayed `100%` at 50% eviction, while arbitrary UUID `lookup` collapsed (`4–5/20`), directly matching GateSight Appendix J`s documented verbatim-lookup limitation on QSA hybrids.
3. **Recommendation:** Keep `:8070` Qwen4 QSA integration deferred per `M4`; if QSA KV capacity ever bottlenecks `:8070`, the archived v2 `mlp_scorers_umax.npz` + `block4_max` scorer is immediately ready for a `keep=0.8` local Q8_0 screen (`59/60` strict / `60/60` lenient, `KL=0.00786`).
