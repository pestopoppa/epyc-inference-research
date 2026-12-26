# Wave 7 Task 3: COLAB-JEPA-PILOT-A-SWM-ENCODER-1 (GO_PROMOTE for MEM-SWM-LITE Retrieval — +9.18 pp Recall@1 in 0.07 CU!)

- Run: 2026-12-26, Colab NVIDIA L4, `147.5s` (`0.041 G4-h` << `6 G4-h` cap), `0.07 CU` (`1670.47 -> 1670.40 CU`).
- Model: `BAAI/bge-base-en-v1.5` (`109.5M`, rev `a5beb1e3`), frozen teacher checksum invariant (`e7e558b2... == e7e558b2...`).
- Data hygiene: `2,575` train / `419` held-out after dropping `246` overlapping docs + `627` duplicate shadow logs (`max_kept_overlap = 1.84% < 2.0%`).
- **Results (4 matched arms, 1000-resample paired bootstrap vs `frozen_baseline`):**
  - `frozen_baseline`: `Recall@1 = 30.43%` (`MRR 0.5753`), `escalation AUROC = 0.7202`, `erank = 51.27 (0.122)`.
  - **`salt_sigreg` (`GO_PROMOTE` for `MEM-SWM-LITE` retrieval):** **`Recall@1 = 39.61%` (`+9.18 pp`, 95% CI `[+2.42, +14.98]`, `MRR 0.6510`, PASS `>= +3 pp`!)**, **`erank = 51.74 (0.1235, collapsed=false)`**; caveat: escalation AUROC dipped to `0.6487` (`-7.14 pp`), so do NOT deploy uncalibrated `salt_sigreg` to `_should_escalate`.
  - **`salt_unreg` (SALT without SIGReg):** boosted **BOTH** `escalation AUROC` (**`0.7888`, `+6.87 pp`, 95% CI `[+2.47, +11.34]`**, PASS!) and `Recall@1` (`38.16%`, `+7.73 pp`, CI `[+0.97, +14.01]`), with mild rank dip (`erank 40.25`, `erank_ratio 0.0961 < 0.10`, `min_std 0.308`) -> tuning intermediate SIGReg weight is the clear escalation follow-up.
  - `shuffled_goal_control`: PASS (`Recall@1` collapsed to `0.97%`, energy `9.35 -> 15.10`).
- Staged `60 MB` `student_ranker.pt` locally at `/mnt/raid0/llm/tmp/colab_results/w7_t3_jepa_a_v3_20261226/student_ranker.pt` (SHA-256 in `SHA256SUMS`).
