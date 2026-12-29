# COLAB-TILDA-4B-SELF-DISTILL-PILOT-1 — CLOSED DROP (No-Promote)

- **Date:** 2026-12-29 (Session `S4: Colab`)
- **Model & Splits:** `Qwen/Qwen3-4B-Thinking-2507` (BF16 + LoRA `r=16, alpha=32`), disjoint GSM8K splits (`train=96`, `selection=32`, locked `heldout=150`), `max_new_tokens=768`, `group_size=4`, `batch_items=8`, `steps=8` (`64` items / `256` rollouts per arm), 2 seeds (`42, 137`), `k=4` held-out evaluation (`600` rollouts per arm per seed).
- **Tests:** `16/16` venv pytest PASS (`tests/test_colab_tilda_4b_self_distill.py`), `0` ruff.
- **Cost (`49.71 CU <= 62.0 CU` cap; torn down cleanly to `0.00/hr`, `Active assignments: 0`, balance `3,492.24 CU`):**
  - v1 (`A100-HM`, `11.18 CU`): verified 10-step interrupt-at-5 disk-resume parity (`loss_diff=8.88e-4`, `lora_w_diff=6.07e-4`) and caught unbatched `10.8h` overrun before upgrading to batched rollouts.
  - v2 (`A100-40GB`, `~29.27 CU` / `10,989s`): verified batched disk-resume parity (`loss_diff=2.23e-4`, `lora_w_diff=2.02e-4`, `ckpt=397 MB`, `within_5_g4h=true`) and ran strict Phase 1 selection-split sweep (`lam=0.25 -> 34.38%`, **`lam=0.50 -> 50.00%` (`lambda*=0.50`)**, `lam=0.75 -> 43.75%`).
  - v3 (`G4` RTX PRO 6000, **`9.26 CU`** / `3,006.7s`): complete 2-seed (`42, 137`) matched comparison of `TILDA(lam*=0.5)` vs `SDPO(lam=1.0)` vs `GRPO` on locked `150`-item held-out split (`batch_items=8`, `steps=8`).
- **Archive:** `/mnt/raid0/llm/artifacts/tilda_4b_self_distill/`.

## Headline 2-Seed Held-Out Results (`150` items × `k=4` = `600` rollouts/arm/seed)

| Arm | Seed 42 `avg@4` | Seed 42 `pass@4` | Seed 137 `avg@4` | Seed 137 `pass@4` | Pooled `avg@4` | Pooled `pass@4` | Mean Len (tok) | Truncation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base`** | `31.67%` | `46.67%` | — | — | `31.67%` | `46.67%` | `719.7` | `71.5%` |
| **`GRPO`** | **`42.83%`** | **`56.00%`** | **`40.50%`** | **`52.67%`** | **`41.67%`** | **`54.33%`** | `696.0` | `61.4%` |
| **`SDPO` (`lam=1.0`)** | `42.50%` | `54.00%` | `37.33%` | `48.67%` | `39.92%` | `51.33%` | **`679.6`** | **`62.6%`** |
| **`TILDA` (`lam*=0.5`)** | `38.33%` | `54.00%` | `36.83%` | `50.67%` | `37.58%` | `52.33%` | `701.6` | `66.0%` |

## Paired Bootstrap Gate Evaluation (`2,000` resamples)
- **`TILDA` vs `SDPO` pooled `avg@4`:** **`-2.33 pp`** (`95% CI [-5.00 pp, +0.25 pp]`; Seed 42 `-4.17 pp` `[-7.50, -1.00]`, Seed 137 `-0.50 pp` `[-3.83, +3.00]`) -> **FAILS `>= +3.0 pp` AND `CI_lo > 0`**.
- **`TILDA` vs `SDPO` pooled `pass@4`:** `+1.00 pp` (`52.33% vs 51.33%`, `95% CI [-3.00 pp, +5.33 pp]`) -> `pass4_loss_le_1pp = true`.
- **`TILDA` vs `GRPO` pooled `avg@4`:** **`-4.08 pp`** (`95% CI [-6.92 pp, -1.42 pp]`; `pass@4` `-2.00 pp` `[-6.33, +2.33]`).
- **Verdict:** **DROP (`FOLD: no-promote`)** — Under matched batched rollout training (`batch_items=8`), both `GRPO` (`41.67%`) and `SDPO` (`39.92%`) outperform `TILDA(lam*=0.5)` (`37.58%`) on both seeds, with `SDPO` also achieving stronger chain-length compression (`679.6` vs `701.6` tok, truncation `62.6%` vs `66.0%`). Do not adopt TILDA mixture damping over SDPO/GRPO.
