# S4 Colab Receipt — DM-LoRA v5 (`KnowLine-4B-Gen5.5`, TD-DM-M4 Hard Negatives, JEPA-Aux V141)

- **Date:** 2026-12-28 UTC
- **Session:** `S4: Colab` (`8077427d-a552-4f90-b883-6d90b39c8a6f`)
- **Dataset:** S3 verified `/mnt/raid0/llm/artifacts/dm_lora_v5_train/` (`EIR@aa89d0527`, `2,637` train / `437` val byte-identical to `v4_val` + `80` held-out hardneg val; `0/60` T4 holdout overlap, `0` 7-gram overlap with `TD-DM-SINGLE-FACT` 1,200 states).
- **Hardware & Billing:** Colab Ultra `NVIDIA L4` (`bs=2/ga=4`, `990` steps / 3 epochs), **`4.57 CU` billed** (`<= 5.0 CU` cap; balance after: `1,586.95 CU`, `0.00/hr`, `0` active).
- **JEPA-Aux Guardrails:** **`PASSED`** (`base_ppl=18.797` -> `candidate_ppl=18.928`, `+0.7% << 5%` limit).
- **Permanent Archived Artifacts (`/mnt/raid0/llm/models/adapters/dm_lora_v5/`, zero `/tmp/` dependency):**
  - **GGUF F16:** `KnowLine-4B-Gen5.5-dm-counterfactual-v5-r16-f16.gguf` (`42,485,440` B, `256` tensors, `sha256=53fedcc3d2676848388bc6c23d32d2976f04f094520f6bb84783c294303737da`)
  - **Drop-In Calibration:** `validation_calibration.json` (`sha256=bae88a499534e538ed57bdf1f39044df727360a9bb52e130e7afd8e4801ff23b`)
  - **Manifest:** `dm_lora_manifest.json` (`sha256=4ebe665373b0b14d9a8f28e135cb69266bd513bb09bc1aea6702c12057709b65`)

## Apples-to-Apples on Identical Unseen `v4_val` (`n=437`)

| Edge / Question | v4 Acc / AUROC / NLL / ECE | v5 Acc / AUROC / NLL / ECE | v5 Temp | Δ Acc / Δ AUROC / Δ NLL |
|---|---|---|---|---|
| `pre_routing / route_tier` | 69.79% / 0.8124 / 0.9586 / 0.0937 | 66.67% / 0.7591 / 1.0739 / 0.1569 | 3.640 | -3.12 pp / -5.34 pp / +0.1153 |
| `pre_routing / thinking_tier` | 69.79% / 0.7592 / 0.7844 / 0.0419 | 69.79% / **0.7718** / **0.7829** / 0.0837 | 8.305 | +0.00 pp / **+1.26 pp** / -0.0015 |
| `post_frontdoor / decision` | 72.92% / 0.8126 / 0.5338 / 0.1101 | **77.08%** / **0.8247** / **0.5103** / **0.1064** | 3.174 | **+4.17 pp** / **+1.21 pp** / **-0.0234** |
| `post_specialist / decision` | 73.83% / 0.7888 / 0.5590 / 0.0988 | 71.81% / 0.7709 / 0.5624 / **0.0513** | 4.309 | -2.01 pp / -1.79 pp / +0.0034 |
| `fast_worker_gate / decision` | 83.33% / 0.8216 / 0.4055 / 0.0328 | 80.21% / **0.8234** / 0.4118 / 0.0789 | 2.267 | -3.12 pp / **+0.18 pp** / +0.0063 |

Promotion gate handed off to `S3`: live `:8198` paired A/B (`v5` vs `v4`) on `T4-60` + `TD-DM-SINGLE-FACT-SENSITIVITY-1` (400 pairs) + `dm_counterfactual_v5_hardneg_val.jsonl` (40 pairs).
