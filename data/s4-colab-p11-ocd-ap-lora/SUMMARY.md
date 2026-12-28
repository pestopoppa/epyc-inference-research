# S4 Colab Receipt — `COLAB-OCD-AND-AP-LORA-PILOT-1` (`P11`) — **STOP_NO_PROMOTE**

- **Date:** 2026-12-28 UTC
- **Session:** `S4: Colab` (`8077427d-a552-4f90-b883-6d90b39c8a6f`)
- **Hardware & Billing:** Colab Ultra `NVIDIA A100-SXM4-80GB`, `2,027.3s` (`33.8 min`), **`6.93 CU` billed** (`<< 15.0 CU` / `1.0 G4-h` cap; balance after: `1,579.94 CU`, torn down cleanly to `0.00/hr`, `0` active).
- **Model & Suite:** `Qwen/Qwen3-4B-Instruct-2507` over an 8-section structured orchestrator manual (`5,057` Qwen3 BPE tokens), evaluated on **`330` held-out queries** (`150` covered, `90` cross-section confusion, `90` uncovered).
- **Permanent Archive (all 6 exported PEFT adapters + receipts):** `/mnt/raid0/llm/models/adapters/ocd_ap_lora_p11/`

## Results Summary (`0 / 12` Arms Passed Promotion Gates)

| Arm | Covered Acc | Confusion Acc | Uncovered Acc | Mean KL vs Teacher | Intercept Fold Rel-SD |
|---|---:|---:|---:|---:|---:|
| **Teacher (in-context)** | **90.00%** | **86.67%** | **77.78%** | 0.000 | — |
| **Zero-shot base** | 0.00% | 0.00% | 81.11% | 8.116 | — |
| `ocd_mask` (`r64/128/256`) | 0.00% | 0.00% | 0.00% | 8.91–10.61 | 0.203 |
| `ocd_mix` (`10%` doc-free, `r64/128/256`) | 0.00% | 0.00% | 0.00–1.11% | 9.32–11.01 | 0.201 |
| `ap_weight` (`r64/128/256`) | 0.00% | 0.00% | 0.00% | 15.97–17.20 | 0.000 |
| `ap_affine` (`r64/128/256`) | 0.00% | 0.00% | 0.00% | 16.29–18.53 | 0.332 |

## Verdict & Root Cause
- **`STOP_NO_PROMOTE`:** All 12 distilled one-shot ridge / attention-patching LoRA arms (ranks `{64, 128, 256}`) collapsed catastrophically (`0%` covered accuracy, `0–1.1%` uncovered accuracy, `KL 8.91–18.53 >> 0.10` threshold, worse than zero-shot `KL 8.12`).
- Two compounding causes: (1) GGUF LoRAs lack bias tensors, so mean-folding the affine intercept introduces `20–33%` input-norm-dependent relative residual (`intercept_fold_rel_sd = 0.201–0.332`) across all 36 `o_proj` layers; (2) even weight-only `ap_weight` (`rel_sd = 0.0`) collapsed (`KL 16.0–17.2`) because non-sequential per-layer linear patching perturbations compound exponentially across 36 layers on dense exact-lookup rules.
- **Action:** Do NOT run local MI210/Cool-48T `llama-server` A/B on collapsed adapters; retain `llama-server` prefix caching for 3–5K-token structured orchestrator prompts.
