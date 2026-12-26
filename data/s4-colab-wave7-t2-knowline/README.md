# Wave 7 Task 2: COLAB-KNOWLINE-LAPLACE-EKFAC-1 (STOP_NO_PROMOTE under <1 G4-h Cap; EK-FAC Influence Scan 16/16 PASS)

- Run: 2026-12-26, Colab NVIDIA A100-SXM4-40GB, `256s` (`0.071 G4-h` << `1 G4-h` cap), `0.47 CU` (`1671.23 -> 1670.76 CU`).
- Model: `PelaAI/KnowLine-4B-Gen5.5` BF16 + `r=8` multitask PEFT LoRA (`sha256=cd17e884...`), `256` curvature rows / `223` cal / `232` untouched holdout (`58` task_id clusters). Zero diagonal Fisher used.
- **Calibration Verdict (`STOP_NO_PROMOTE` — keep per-edge scalar temperature scaling):**
  - `pre_routing/route_tier` (`n=58`): MAP `0.2015`, folded `T=1.50` `0.1660`, **refitted scalar `T=2.29` `0.1366`** vs `laplace_mc 0.1839`, `forward_only 0.2012` (fails `< 0.1050` and matched `T=1.50` gate).
  - `post_frontdoor/decision`: folded `T=1.50` `0.0357`, `laplace_mc 0.0357` (acc `56.9% -> 58.6%`), `forward_only 0.0736`.
  - `post_specialist/decision`: folded `T=1.50` `0.1226`, **refitted scalar `0.0872`**, `laplace_mc 0.1235` (acc `41.4% -> 43.1%`).
  - `fast_worker_gate/decision`: folded `T=1.50` `0.2095`, **refitted scalar `0.1902`**, `laplace_mc 0.2023` (acc `31.0% -> 32.8%`).
  - `pre_routing/thinking_tier`: folded `T=1.50` `0.2104`, **refitted scalar `T=11.31` `0.1628`**, `laplace_mc 0.2554`.
  - Caveat: `bayesian_lora` raised `ImportError: cannot import name jacobian_mean`, falling back cleanly to `torch_last_block_kfac_woodbury` (`layers.31.mlp.down_proj.lora_B`, prior_var=`0.001`). Forward-only head overhead is `0.012 ms` p50 (`0.109 ms` est incremental), but per-edge scalar temperature scaling already dominates ECE across all 5 families.
- **256-Example EK-FAC Influence Scan (ACTIONABLE DATA HYGIENE):**
  - 16-example sign-agreement vs empirical full Fisher: **`16/16` (`100.0%`)**.
  - Damping stability Spearman: **`0.9677`** (`λ/3 vs λ`), **`0.9204`** (`λ vs 3λ`), **`0.8427`** (`λ/3 vs 3λ`).
  - Top flagged outliers: `omniscience_Psychology_0500` (`15.30`), `aime_2024-I-2` (`4.04`), `physreason_cal_problem_01420_sq1` (`2.57`) + 13 additional rows listed in `KNOWLINE-LAPLACE-EKFAC-1.json`.
