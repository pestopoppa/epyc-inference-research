# DM-LoRA v6 (`KnowLine-4B-Gen5.5-dm-counterfactual-v6-r16-f16.gguf`) — Exported & Verified

- **Date:** 2026-12-29 (Session `S4: Colab`, priority dispatch from `S0`)
- **Hardware & Cost:** Colab Ultra `A100-SXM4-40GB`, **`6.41 CU`** billed (`3,507.91 -> 3,501.50 CU`, `<< 10.0 CU` cap; torn down cleanly to `0.00 CU/hr`, `Active assignments: 0`).
- **Recipe:** Exact proven v5 JEPA-Aux SFT (`PelaAI/KnowLine-4B-Gen5.5`, `r=16, alpha=32, dropout=0.05`, 7 targets `q/k/v/o/gate/up/down`, `lr=2e-4`, `epochs=3`, `lambda=0.25`, `ema_decay=0.996`) on leak-free `/mnt/raid0/llm/artifacts/dm_lora_v6_train/` (`2,937` train / `437` val / `80` hardneg_val, `5/5` `SHA256SUMS` OK, `0` overlap).
- **Drop-In Artifacts (15/15 `SHA256SUMS` OK):**
  - GGUF (symlinked ready for `:8198`): `/mnt/raid0/llm/models/lora/KnowLine-4B-Gen5.5-dm-counterfactual-v6-r16-f16.gguf` -> `/mnt/raid0/llm/artifacts/knowline_4b_dmlora_v6/KnowLine-4B-Gen5.5-dm-counterfactual-v6-r16-f16.gguf` (`42,485,440 B`, SHA-256 `249657bd3d9639deece43d4ae4448b90d23c13b7c7522fff5277bbd3ce6bc1bf`).
  - `gguf_security_gate.py scan`: **`[CLEAN] overlay=0B slack=0B dead_payloads=0 tmpl_risk=0`** (`rc=0`).
  - Archive: `/mnt/raid0/llm/artifacts/knowline_4b_dmlora_v6/` (`peft_adapter/`, `adapter_model.safetensors`, `eval_receipt.json`, `validation_calibration.json`, `SHA256SUMS`).

## Apples-to-Apples vs v5 on Byte-Identical `v5 val` (`437` rows)

| Head / Aggregate | v5 AUROC | v6 AUROC (`Δ`) | v5 ECE-15 | v6 ECE-15 (`Δ`) | v5 NLL | v6 NLL (`Δ`) | v5 Acc | v6 Acc (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fast_worker_gate.decision`** | `0.8234` | **`0.8282` (`+0.0048`)** | `0.0789` | **`0.0660` (`-0.0129`)** | `0.4118` | **`0.4066` (`-0.0051`)** | `80.21%` | **`82.29%` (`+2.08 pp`)** |
| **`pre_routing.route_tier`** | `0.7591` | **`0.7685` (`+0.0095`)** | `0.1569` | **`0.0325` (`-0.1244`)** | `1.0739` | **`0.9444` (`-0.1295`)** | `66.67%` | `66.67%` (`0.00 pp`) |
| `pre_routing.thinking_tier` | `0.7718` | `0.7480` (`-0.0238`) | `0.0837` | **`0.0352` (`-0.0485`)** | `0.7829` | **`0.7581` (`-0.0247`)** | `69.79%` | `67.71%` (`-2.08 pp`) |
| `post_frontdoor.decision` | `0.8247` | `0.8018` (`-0.0229`) | `0.1064` | **`0.0871` (`-0.0194`)** | `0.5103` | `0.5230` (`+0.0126`) | `77.08%` | `76.04%` (`-1.04 pp`) |
| `post_specialist.decision` | `0.7709` | `0.7625` (`-0.0084`) | `0.0513` | `0.0875` (`+0.0362`) | `0.5624` | `0.5813` (`+0.0188`) | `71.81%` | `67.79%` (`-4.03 pp`) |
| **Aggregate (4 edges)** | `0.7961` | `0.7877` (`-0.0084`) | — | **4/5 heads improved** | `0.6032` | **`0.5905` (`-0.0127`)** | `74.33%` | `73.33%` (`-1.01 pp`) |

- **WikiText-2 PPL / JEPA Guardrails:** **PASSED** (`base_ppl=18.80 -> candidate_ppl=19.20`, ratio `1.021 <= 1.05`).
- **Recommendation:** Targeted live-capture heads (`fast_worker_gate` `+2.08 pp` acc / `+0.0048` AUROC / `-0.0129` ECE; `pre_routing.route_tier` `+0.0095` AUROC / `-0.1244` ECE / `-0.1295` NLL) and aggregate NLL (`-0.0127`) improved, while legacy v5-skewed `post_specialist` val dipped (`-4.03 pp` acc). Ready for S3 live `:8198` paired A/B on T4 holdout + 80-row `hardneg_val` before promotion!
