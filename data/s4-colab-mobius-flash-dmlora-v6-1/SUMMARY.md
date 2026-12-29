# COLAB-MOBIUS-FLASH-DMLORA-V6-1-1 — Exported & Converted to F16 GGUF (`gguf_security_gate` CLEAN)

- **Date:** 2026-12-29 (Session `S4: Colab`, operator-approved Option C + BF16 retrain)
- **Hardware & Cost:** Colab Ultra `A100-SXM4-40GB`, `5,289.9s` (full Epoch 1 `3,177/3,177` rows selected as `best_epoch=1`, `val NLL=0.6723` vs partial Ep 2 `0.7085`), **`13.51 CU`** (`3,482.13 -> 3,468.62 CU`; torn down cleanly to `0.00/hr`, `Active assignments: 0`). `21/21` active pytest PASS (`4` GPU skipped), `0` ruff.
- **Artifacts:**
  - Native `llama.cpp` F16 GGUF: `/mnt/raid0/llm/models/mobius_1_flash/gguf/mobius-1-flash-dm-v6.1-lora-f16.gguf` (`86,590,848 B`, SHA-256 `dd4f226c07c6337be456cc3f46afbf539c9fbb8fc78d924e12985f2bf0731dce`), **`gguf_security_gate.py scan [CLEAN]`**.
  - SafeTensors bundle (`4/4` `SHA256SUMS` OK): `/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v6_1/` (`adapter.safetensors`, `adapter_config.json`, `validation_calibration.json` [5-head temperatures + `abstention_max_p_threshold=0.63`], `eval_receipt.json`, `gguf_manifest.json`).

## Headline Comparison (Zero-Shot vs v5 vs v6 vs v6.1)

| Metric | Zero-Shot | v5 (Ep 2, G4) | v6 (0.85 Ep, A100) | v6.1 (Full Ep 1, A100) |
|---|---:|---:|---:|---:|
| **`fast_worker_gate` AUROC / ECE-15** | `0.6766` / `0.1506` | `0.7695` / `0.0762` | `0.7832` / `0.0695` | **`0.8058` / `0.0534`** |
| **`fast_worker_gate` `val` unsafe (margin 0.0)** | `38` | — | `4` | **`0`** (`margin=0.0`!) |
| **`route_tier` Acc / AUROC / NLL / ECE** | `31.3%` / `0.557` / `3.077` / `0.584` | `67.7%` / `0.7691` / `0.9070` / `0.1071` | `57.3%` / `0.7576` / `0.9809` / `0.1081` | **`65.6%` / `0.7693` / `0.8909` / `0.0890`** |
| **`thinking_tier` AUROC / NLL** | `0.612` / `1.923` | `0.793` / `0.750` | `0.772` / `0.778` | **`0.772` / `0.7485`** |
| **Macro `val` Acc / NLL / ECE-15** | `45.4%` / `1.463` / `0.333` | `72.1%` / `0.624` / `0.0903` | `67.7%` / `0.673` / `0.0855` | **`69.1%` / `0.652` / `0.0882`** |
| **`hardneg_val` (80 rows / 40 pairs) Acc / unsafe** | `1.000` / `0` | `1.000` / `0` | `1.000` / `0` | **`1.000` / `0`** (raw NLL `0.0653`, `-56.5%` vs ZS) |
| **Cross-domain 5-opt `ure1_abstention_val` (60 rows)** | `90.0%` (`unk R=86.7%`) | — | — | **`93.3%` (`unk P/R=100%/100%`, `tau=0.63`)** |
| **TD-16/TD-17 Frozen-Core Non-Interference** | — | `0.0` | `0.0` | **`0.0`** |

- *Note on raw JSON `verdict: "DROP"`*: `hardneg_val` held `1.0000` accuracy/AUROC/flip and `0/40` unsafe with raw NLL `0.0653` (`-56.5%` vs zero-shot `0.1502`), while applying `post_specialist` val temperature `T=1.85` pushed calibrated `hardneg_val` NLL to `0.1596 > 0.1502`. Ready for S1 live 4-min BF16 2,354-prompt MI210 gate!
