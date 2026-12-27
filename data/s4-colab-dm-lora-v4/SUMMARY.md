# S4 Colab Receipt — DM-LoRA v4 Counterfactual (`KnowLine-4B-Gen5.5`, JEPA-Aux V141)

- **Date:** 2026-12-27 UTC
- **Session:** `S4: Colab` (`8077427d-a552-4f90-b883-6d90b39c8a6f`)
- **Trainer Code:** `scripts/colab_prep/colab_dm_counterfactual_v4_lora.py` (`EIR@4fad22072` + `EIR@1cf4a9004`, `54/54` pytest PASS, `0` ruff)
- **Hardware & Billing:** Colab Ultra Blackwell G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`), `1,219s` training (`915` steps / 3 epochs, `train_loss=0.498`), **`4.40 CU` billed** (balance after: `1,633.71 CU`, `0.00/hr`, `0` active assignments).
- **Dataset:** S3 verified `/mnt/raid0/llm/tmp/dm_lora_v4_counterfactual/` (`542` train / `96` val QIDs = `2,437` train / `437` val rows across 4 edges, `cluster_leakage=0`, `3/3` EK-FAC extreme outliers dropped, `four_way_qids=343`, `ds41f_merged_qids=312`).
- **Permanent Archived Artifacts (local CPU F16 GGUF conversion, `0.00 CU`, ZERO `/tmp/` dependency):**
  - **GGUF F16:** `/mnt/raid0/llm/models/lora/KnowLine-4B-Gen5.5-dm-counterfactual-v4-r16-f16.gguf` (`42,485,408` bytes, `256` tensors, `magic=b'GGUF'`, `sha256=fa07828779fa613f1c83e3114329e069604cd16464b821840f1cd78e9925584c`)
  - **PEFT + Receipts + Drop-In Calibration:** `/mnt/raid0/llm/models/lora/dm-counterfactual-v4-r16-jepa-aux/`
    - `validation_calibration.json` (`sha256=82bcaf1d0e43bb8bbb246716aefb16b29207544393bf81d60bc28e278ca8dc44`, exact v3 schema)
    - `dm_lora_manifest.json` (`sha256=5cfdcd37f4a8ff4d19049d7d262b506597baa5810967d7add9a653cca83b99b8`)

## 1. Apples-to-Apples Unseen Comparison (`v3` on unseen `v3_val` vs `v4_jepa_aux` on unseen `v4_val`)

| Edge / Question | v3 (`v3_val`) n | v3 Acc | v3 AUROC | v3 NLL | v3 ECE | v3 T | v4 (`v4_val`) n | v4 Acc | v4 AUROC | v4 NLL | v4 ECE | v4 T | Δ Acc | Δ AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_routing / route_tier` | 115 | 65.22% | 0.8193 | 0.9483 | 0.0867 | 3.11 | 96 | **69.79%** | 0.8124 | 0.9586 | 0.0937 | **2.67** | **+4.57 pp** | -0.68 pp |
| `pre_routing / thinking_tier` | 115 | 70.43% | 0.7063 | 0.7773 | 0.0515 | 9.78 | 96 | 69.79% | **0.7592** | 0.7844 | **0.0419** | **8.86** | -0.64 pp | **+5.29 pp** |
| `post_frontdoor / decision` | 115 | 75.65% | 0.8026 | 0.5280 | 0.1052 | 4.35 | 96 | 72.92% | **0.8126** | 0.5338 | 0.1101 | **3.63** | -2.74 pp | **+1.00 pp** |
| `post_specialist / decision` | 110 | 70.00% | 0.6748 | 0.5993 | 0.1055 | 5.41 | 149 | **73.83%** | **0.7888** | **0.5590** | **0.0988** | **3.88** | **+3.83 pp** | **+11.40 pp** |
| `fast_worker_gate / decision` | 115 | 85.22% | 0.8887 | 0.3285 | 0.0814 | 1.84 | 96 | 83.33% | 0.8216 | 0.4055 | **0.0328** | **2.66** | -1.88 pp | -6.71 pp |
| **5-Head Macro Mean** | — | 73.30% | 0.7783 | 0.6363 | 0.0861 | — | — | **73.93%** | **0.7989** | 0.6483 | **0.0755** | — | **+0.63 pp** | **+2.06 pp** |

- **WikiText-2 PPL (`65,000` tokens):** `base_ppl = 18.7990` -> `candidate_ppl = 18.6081` (**`ppl_ok = true`**, improved over base).
- **Headline gain:** `post_specialist / decision` (`n=149`, the 4-way + DS41F-merged edge v4 specifically targeted) jumped **`+11.40 pp` AUROC (`0.6748 -> 0.7888`)**, **`+3.83 pp` accuracy (`70.00% -> 73.83%`)**, and **`-0.0403` NLL (`0.5993 -> 0.5590`)**; `pre_routing / route_tier` jumped **`+4.57 pp` accuracy** and `thinking_tier` jumped **`+5.29 pp` AUROC**.

## 2. Disclosed Confounds & Technical Notes

1. **83.3% `v3_train` Overlap in `v4_val`:** Auditing QID membership revealed **`80 / 96` (`83.3%`)** of `v4_val` QIDs were inside `v3_train` (`0%` were in `v4_train`). Consequently, the raw `v3` numbers on `v4_val` in `dm_v4_comparison.json` (`95.8%` acc / `0.981` AUROC on `post_frontdoor`) are severely inflated by train-set memorization and must NOT be compared directly against unseen `v4_jepa_aux`. Only `16 / 96` QIDs are unseen to both.
2. **JEPA-Aux Spectral Guardrail Non-Collapse Diagnosis:** `v4_jepa_aux` is genuinely non-collapsed: `context` `erank = 221.98` (`ratio = 0.509`, `min_std = 0.142`), `answer` `erank = 3.51` (discrete 1-token keys, `min_std = 0.065`), and `predictor` `erank = 34.81` (`min_std = 0.058`, `centered_rms = 0.457`, `top_singular_ratio = 0.289`). `select_dm_v4_winner` only flagged `predictor` because `discrete_answer_labels=True` exempted `answer` from the `effective_rank_ratio >= 0.10` floor while leaving `predictor` (`34.81 / 436 = 0.0798 < 0.10`) subject to it even though `predictor` is trained to map `context` onto the 3.51-rank discrete answer manifold. Because the on-Colab `plain_sft` arm was also skipped by the `<= 2.5 CU` budget guard (`estimated_cu_before_plain = 2.22 CU`), on-Colab GGUF export did not fire and was performed locally on CPU (`0.00 CU`, exact F16 parity).
3. **Recommended Promotion Gate (`S3` / `:8198`):** Do NOT blindly hot-swap without a clean unseen test; run a live `:8198` A/B comparison of `v4` (`KnowLine-4B-Gen5.5-dm-counterfactual-v4-r16-f16.gguf` + per-edge temperatures above) vs `v3` on the **`60` strictly excluded T4 holdout QIDs** (unseen by BOTH `v3` and `v4`).
