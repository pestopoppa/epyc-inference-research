# COLAB-MOBIUS-FLASH-DMLORA-V6-1 — GO (Converted to F16 GGUF, `gguf_security_gate` CLEAN)

- **Date:** 2026-12-29 (Session `S4: Colab`, operator-approved Path B dispatch from `S0`)
- **Hardware & Cost:** Colab Ultra `A100-SXM4-40GB`, `3,501.2s` (`2,672/3,137` rows of Epoch 1, `167` steps before `--max-seconds 3600` graceful export), **`9.07 CU`** (`3,491.20 -> 3,482.13 CU`, `<< 12.0 CU` cap; torn down cleanly to `0.00/hr`, `Active assignments: 0`).
- **Base & Contract:** `vllm-sr/mobius-1-flash@975affaee21d6f93d6e87b07006d71fb7def7691`, native `fork=0` frozen-core LoRA `r=16, alpha=32` (`248` projections, `43,278,336` params). `19/19` active pytest PASS (`4` GPU-only skipped), `0` ruff.
- **Artifacts:**
  - SafeTensors archive: `/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v6/` (`adapter.safetensors` `173,168,640 B`, SHA-256 `2946f3aa0d892804c48dcff76f0e9b6a54437b5c66cbf8a0a00aa76873e3f094`, `adapter_config.json`, `validation_calibration.json`, `eval_receipt.json`, `SHA256SUMS` `4/4` OK).
  - Native `llama.cpp` F16 GGUF: `/mnt/raid0/llm/models/mobius_1_flash/gguf/mobius-1-flash-dm-v6-lora-f16.gguf` (`86,590,848 B`, SHA-256 `89288f887b7d40d897734066c264bbc5129391c4fd81b88b17a77c8ad572de61`), **`gguf_security_gate.py scan [CLEAN]`** (`overlay=0B slack=0B dead_payloads=0 tmpl_risk=0`).

## Targeted Path-B Upgrades & Results (Zero-Shot vs v5 vs v6)

| Metric | Zero-Shot | MOBIUS v5 (Ep 2, G4) | MOBIUS v6 (0.85 Ep, A100) | Delta (v6 vs v5) |
|---|---:|---:|---:|---:|
| **`fast_worker_gate` (`TD-16` head) Acc** | `53.13%` | `82.29%` | **`83.33%`** | **`+1.04 pp`** |
| **`fast_worker_gate` AUROC / ECE-15** | `0.6766` / `0.1506` | `0.7695` / `0.0762` | **`0.7832` / `0.0695`** | **`+0.0137` / `-0.0067`** |
| **`val` unsafe acceptances (`FWG / PFD / PS`)** | `38 / 25 / 32` | — | **`4 / 9 / 17`** | **`-89.5% / -64.0% / -46.9%` vs ZS** |
| **`hardneg_val` (80 rows / 40 pairs) unsafe** | `0` | `0` | **`0`** | **0/40 unsafe** |
| **`hardneg_val` NLL / Brier / ECE-15** | `0.1502` / `0.0471` / `0.1365` | `0.0524` / `0.0079` / `0.0503` | **`0.0289` / `0.0027` / `0.0282`** | **`-44.8%` NLL / `-65.8%` Brier** |
| **Macro `val` ECE-15 (437 rows)** | `0.3329` | `0.0903` | **`0.0855`** | **`-0.0048`** |
| **Macro `val` AUROC / Acc / NLL** | `0.6059` / `45.4%` / `1.463` | `0.7859` / `72.1%` / `0.624` | `0.7689` / `67.7%` / `0.673` | `-0.0170` / `-4.3 pp` / `+0.049` |
| **Synthetic 5-opt `ure1_abstention_val` (40 rows)** | `90.0%` (`ECE 0.0575`) | — | **`100.0%` (`ECE 0.0000`, `unk P/R=1.0/1.0`)** | **+10.0 pp, 0% false abstain** |
| **TD-16/TD-17 Frozen-Core Non-Interference** | — | `0.0` | **`0.0`** | **Exact bit-for-bit `0.0`** |

- **Notes for S1 live MI210 paired test:** `A100` trained `2,672/3,137` rows (`0.85` epochs) under the `3600s` guard with `1.75×` asymmetric safety weights (`no/escalate/reinvestigate`) + `1.50×` `route_tier:uncertain` + `200` leak-free 5-option `Low/Normal/High/Critical/unknown` abstention rows. Ready for immediate native HIP `Q4_K_M + LoRA` verification on `TD-16`, `TD-17`, `TD-19`, `60-QID T4`, and `sensitivity_v1`.
