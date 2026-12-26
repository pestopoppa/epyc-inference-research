# Wave 7 Task 4 — COLAB-JEPA-PILOT-B-AUX-SFT-1 (`STOP_NO_PROMOTE`)

- **Hardware / Budget:** Colab Ultra `G4`, `231.12 s` wall (`0.0642 G4-h << 1.0 G4-h` cap), `0.38 CU` billed (v3; `1,666.76 CU` balance, `0` active assignments).
- **Backbone & Data Hygiene:** `Qwen/Qwen3-1.7B`, LoRA `r=16/a=32`, matched `300` steps / seed `42`, `jepa_lambda=0.25`, `ema_decay=0.996`. Training split decontaminated against frozen `180`-item eval (`120` GSM8K + `60` MBPP): raw 13-token overlap `0.0215` -> dropped `149` overlapping training items (`825` kept) -> final `overlap_13token = 0.0000`.
- **3-Arm Results (`n=180` held-out; `65,000`-token WikiText-2 PPL):**
  - `untouched_base`: **`42.22%`** (`76/180`; GSM8K `62.50%`, MBPP `1.67%`), PPL `21.94`, `collapsed=false`.
  - `plain_sft`: **`43.33%`** (`78/180`; GSM8K `54.17%`, MBPP `21.67%`), PPL `17.50`, `collapsed=false`.
  - `jepa_aux_sft`: **`46.67%`** (`84/180`; GSM8K `55.00%`, MBPP `30.00%`), PPL `17.46`, `collapsed=false` across all 3 views (`context erank=122.7/0.686`, `answer erank=80.7/0.451`, `predictor erank=92.7/0.518`).
- **Paired Bootstrap (1,000 resamples):**
  - `jepa_minus_base`: `+4.44 pp` (95% CI `[-3.33 pp, +12.78 pp]`).
  - `jepa_minus_sft`: `+3.33 pp` (95% CI `[-1.67 pp, +8.33 pp]`).
- **Verdict:** **`STOP_NO_PROMOTE`** (strict fail-closed). Point estimates cleared `+3 pp` vs both arms with zero PPL regression and zero collapse (driven by `+8.33 pp` on MBPP), but both 95% CIs crossed `0` at `n=180`. Do NOT promote to `Q38FN`/`Qwen4-35B-A3B`.
