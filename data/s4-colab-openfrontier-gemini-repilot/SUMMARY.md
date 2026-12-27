# COLAB-OPENFRONTIER-GEMINI-REPILOT-AND-SYMPY-1 (`STOP_NO_PROMOTE`)

- **Part (a) CPU SymPy Math Equivalence Re-Verifier (`0.00 CU`, `EIR@b75d6a448`, `14/14` pytest, `0` ruff):**
  - Live audit over all `184` real `aimar00/OpenFrontier-10K` `preferences_clean` `math_mismatch` rows flipped **`70 / 184` (`38.0%`)** (`67` `normalized_exact`, `3` `sympy_symbolic`, `22` same-model flips, `0/4` false positives on distinct answers, all 5 Discussion `#4` Table-1 failure modes covered) — clearing the `>= 38/184` bar (`sympy_math_mismatch_audit.json`).
- **Part (b)+(c) Strict `antigravity/gemini-4-neon` `Qwen/Qwen3-4B` Re-Pilot (`EIR@e392c28b1`):**
  - **Hardware / Budget:** Colab `A100-SXM4-40GB`, `2,970 s` (`0.825 GPU-h << 4.0 G4-h` cap); `7.98 CU` v3 (`23.71 CU` total across v1–v3 `<< 60 CU` cap; balance `1,638.11 CU`, `0.00/hr`, `0` active).
  - **Data & Training:** Strictly filtered to `model == antigravity/gemini-4-neon` (`non_gemini_train_rows = 0`), sealed `500`-row holdout (`SHA-256 43844546...`), `255` clean decontaminated train traces (`max_length=6144`), `200` LoRA steps (`r=16, alpha=32`, BF16, `Qwen/Qwen3-4B` rev `1cfa9a72...`).
  - **Retention Gate PASS:** `16K` WikiText-2 PPL `9.7262 -> 7.8431`, `16K` full-vocab forward KLD vs base `0.1161` (`<= 0.15`).
  - **Thinking-Budget Integrity Gate DECISIVELY FAILED:**
    - `2,048` budget: `think_integrity_rate = 0.250` (`6/24` valid, `18/24` unended, `mean_think_tokens = 1,455.2`)
    - `4,096` budget: `think_integrity_rate = 0.250` (`6/24` valid, `18/24` unended, `mean_think_tokens = 1,455.2`)
    - `8,192` budget: `think_integrity_rate = 0.250` (`6/24` valid, `18/24` unended, `mean_think_tokens = 1,455.2`)
    - *(Hit `0.85h` wall cap during batch `4/4`; even at 100% on the remaining 8 prompts the upper bound is `14/32 = 0.438 << 0.90`.)*
- **Verdict:** **`STOP_NO_PROMOTE`** — strict `antigravity/gemini-4-neon` filtering plus raising the thinking budget to `8,192` tokens did NOT resolve the `think_integrity` failure (`0.250` identically across `2K/4K/8K`; `75%` unended even at `8K`). Do NOT promote or spend local EPYC/MI210 hours merging/evaluating this adapter; retain `sympy_math_verifier.py` for math/DPO/GRPO grading hygiene.
