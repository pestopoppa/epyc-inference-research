# Wave 7B-2 — COLAB-JEPA-PILOT-B-POWERED-N600-1 (`GO_PROMOTE`)

- **Hardware / Budget:** Colab `A100-HM` (fallback when `G4` unavailable), `1,204.78 s` wall (`0.335 GPU-h << 1.0 G4-h` time cap; `4.25 CU` billed due to A100-HM billing rate + transient tail reconnect; balance `1,662.08 CU`, `0.00/hr`, `0` active assignments).
- **Backbone & Strict Decontamination:** `Qwen/Qwen3-1.7B`, LoRA `r=16/a=32`, matched `300` steps / seed `42`, `jepa_lambda=0.25`, `ema_decay=0.996`. Frozen `n=600` held-out evaluation suite (`360` GSM8K + `240` MBPP): raw 13-token overlap `0.0159` -> dropped `280` overlapping train items (`694` clean train items kept) -> **final `overlap_13token = 0.0000`**.
- **3-Arm Results (`n=600` held-out; `65,000`-token WikiText-2 PPL):**
  - `untouched_base`: **`35.17%`** (`211/600`; GSM8K `57.78%`, MBPP `1.25%`), PPL `21.92`, `collapsed=false`.
  - `plain_sft`: **`45.33%`** (`272/600`; GSM8K `53.89%`, MBPP `32.50%`), PPL `17.87`, `collapsed=false`.
  - `jepa_aux_sft`: **`49.17%`** (`295/600`; GSM8K `59.17%`, MBPP `34.17%`), PPL **`17.78`**, `collapsed=false` across all 3 views (`context erank=350.5/0.585`, `answer erank=219.4/0.366`, `predictor erank=112.8/0.188`).
- **Paired Bootstrap (1,000 resamples):**
  - **Overall (`n=600`):** `jepa_minus_base = +14.00 pp` (95% CI `[+9.50, +18.33]`), `jepa_minus_sft = +3.83 pp` (95% CI `[+0.83, +6.83]`) — **BOTH lower 95% CIs strictly `> 0` and BOTH point gains `>= +3 pp`!**
  - **Per-stratum mechanism:** On GSM8K (`n=360`), `plain_sft` suffered `-3.89 pp` forgetting (`57.78% -> 53.89%`) while `jepa_aux_sft` preserved & lifted math to `59.17%` (`+5.28 pp` vs `plain_sft`, 95% CI `[+0.83, +9.72]` strictly `> 0`!); on MBPP (`n=240`), `jepa_aux_sft` also edged `plain_sft` (`34.17%` vs `32.50%`, `+1.67 pp`).
- **Promotion Adapter (local staging, excluded from git):** `/mnt/raid0/llm/tmp/colab_results/w7b_t2_jepa_b_n600_20261226/adapter/adapter_model.safetensors` (`67 MB`, SHA-256 `168075a66d2771d93c1a9977015df7d5447149ad6de290bcb98d0d83638b402d`).
- **Verdict:** **`GO_PROMOTE`** — strictly cleared all pre-registered `n>=600` accuracy, CI, PPL, rank, and zero-overlap gates.
