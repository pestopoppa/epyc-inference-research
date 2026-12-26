# Wave 6 Priority-2 Pack 4B: KVC-GDN-SCORER-REPLAY-1 (STRONG GO — GateSight 59/60 at keep=0.5!)

- Run: 2026-12-26, Colab A100-HM (80GB), `36.7 min`, `7.96 CU` (`1688.95 -> 1680.99 CU`).
- Model: `Qwen/Qwen3.8-27B` BF16 (`rev=37561816e66b`), exact MI210 `ea_pool_60items.json` (`sha256=b339748f...`), released GateSight `mlp_scorers_umax.npz` + `gate_heads.json` (`hideinsewer/GateSight@328b5e31`).
- **Stage A (non-evicting keep-set agreement, 64 attention heads, L=8K/16K/32K):**
  - `gatesight` vs causal attention mass: top20 `37.1% / 35.1% / 34.0%`, Spearman `0.364 / 0.331 / 0.314` (~2x `key_norm` `0.192 / 0.181 / 0.175`; `random` `0.000`).
- **Stage B (60-item paired exact-match replay, FULL = 60/60 [20 binding, 20 lookup, 20 niah]):**
  - `keep = 0.8`: **`gatesight_flat 60/60`**, **`gatesight_gate 60/60`**, **`ea_mass 60/60`**, `ea_flat 52/60`, `ea_e1 23/60`.
  - `keep = 0.5` (50% KV eviction!): **`gatesight_flat 59/60` (binding 20/20, lookup 19/20, niah 20/20, PASS)**, **`gatesight_gate 58/60` (binding 20/20, lookup 18/20, niah 20/20, PASS)** vs `ea_mass 39/60`, `ea_flat 22/60`, **`ea_e1 2/60`**!
- **Scope note:** HF BF16 replay proves GateSight is a decisive **STRONG GO** scorer replacement ( even at `keep=0.5`); local `llama.cpp` compaction-path keep-list injection + teacher-forced KL screening remains for S1/S2 post-v14 to close the box.
