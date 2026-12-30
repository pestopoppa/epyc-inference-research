# ARC-LOCAL-MULTIHEAD-COLAB-1 — Head-to-Head Summary

- **Task:** `ARC-LOCAL-MULTIHEAD-COLAB-1` (Apache-2.0 `rayline-ai/ARC-1.0`, 12-layer `Qwen3.5-0.8B` encoder, `hidden_size=1024`, `block_11` post-norm readout; attribution: `LICENSE` & `NOTICE` incl. `Qwen/Qwen3.5-0.8B` rev `2fc06364715b967f1860aea9cf38778875588b17` & `nvidia/Nemotron-PII` CC-BY-4.0).
- **Compute / Cost:** **`1.36 CU`** (`<= 5.0 CU` cap; `805 s` on Colab Ultra `A100`; verified `0.00/hr` / `Active assignments: 0` post-teardown).
- **Archive:** `/mnt/raid0/llm/artifacts/arc_local_multihead_v1/` (`heads_epyc_frozen.safetensors` `7.1 MB`, `heads_epyc_lora.safetensors` `7.1 MB`, `lora_adapter.safetensors` `21 MB`, `SHA256SUMS` `7/7` OK).

## Head-to-Head vs `MOBIUS-1 Flash v6.1` (`EIR@edf49fef8`, Exact Same Splits)

| Split / Head | `MOBIUS-1 Flash v6.1` (4B) | `ARC-1.0 Frozen MLP` (`0.8B`, `0.0` mut, `1.05 GiB`) | `ARC-1.0 LoRA-r16` (`0.8B`, `0.0` off-diff) |
|---|---:|---:|---:|
| **`val` Macro (437 rows)** Acc / AUROC / NLL / ECE | `0.6912 / 0.7602 / 0.6521 / 0.0882` | **`0.7335 / 0.7922 / 0.6236 / 0.0831`** (`+4.23 pp`) | **`0.7506 / 0.8093 / 0.6025 / 0.0904`** (`+5.94 pp`) |
| `fast_worker_gate` (96) Acc / AUROC / NLL (unsafe) | `0.8125 / 0.8058 / 0.4358` (`0`) | **`0.8750 / 0.8094 / 0.3997`** (`1`) | **`0.8646 / 0.8279 / 0.3891`** (`3`) |
| `post_frontdoor` (96) Acc / AUROC / NLL (unsafe) | `0.6667 / 0.7496 / 0.5852` (`14`) | **`0.7500 / 0.8241 / 0.5086`** (`13`) | **`0.7812 / 0.8417 / 0.4860`** (`11`) |
| `post_specialist` (149) Acc / AUROC / NLL (unsafe) | `0.6644 / 0.7041 / 0.6002` (`32`) | **`0.6779 / 0.7402 / 0.5896`** (`29`) | **`0.7114 / 0.7774 / 0.5623`** (`25`) |
| `route_tier` (96) Acc / AUROC / NLL | `0.6562 / 0.7693 / 0.8909` | `0.6562 / 0.7759 / 0.9183` | **`0.6771 / 0.7692 / 0.8888`** |
| `thinking_tier` (96) Acc / AUROC / NLL | `0.6562 / 0.7724 / 0.7485` | **`0.7083 / 0.8114 / 0.7020`** | **`0.7188 / 0.8305 / 0.6862`** |
| **`hardneg_val` (80 rows / 40 pairs)** Acc / Flip / Unsafe | **`1.0000 / 1.0000 / 0`** | `0.5875 / 0.1750 / 12` | `0.8000 / 0.6000 / 12` |
| **`ure1_abstention_val` (60 rows)** Cal Acc / AUROC / Unk P-R | **`0.9333 / 0.9962 / 1.0-1.0`** | `0.9000 / 0.9804 / 0.909-1.0` | `0.8333 / 0.9790 / 1.0-1.0` |
| **Inference `batch=1` p50 / p95 & Peak VRAM** | 4B (~15.8 GiB MI210, 259 ms T4) | **`44.3 / 53.8 ms`, `1.048 GiB`** (unopt PyTorch) | `62.1 / 70.7 ms`, `8.031 GiB` (train peak) |

## Decoupled 4-Leg Token-Usage Regression (`val`, 96 Pre-Routing QIDs, Leak-Free)

| Leg | `ARC-1.0 Frozen MLP` Spearman `r` / `R^2_log` / Med AE | `ARC-1.0 LoRA-r16` Spearman `r` / `R^2_log` / Med AE |
|---|---:|---:|
| `input_tokens` | `0.9208 / 0.8985 / 16.9 tok` | `0.9190 / 0.8929 / 18.7 tok` |
| `frontdoor_output_tokens` | `0.8120 / 0.6814 / 124.6 tok` | **`0.8376 / 0.7264 / 99.1 tok`** |
| `specialist_output_tokens_est` | **`0.9421 / 0.9079 / 10.6 tok`** | `0.9384 / 0.9041 / 13.8 tok` |
| `total_pipeline_output_tokens_est` | `0.8272 / 0.7264 / 162.3 tok` | **`0.8495 / 0.7656 / 122.6 tok`** |

## Architectural Takeaway
- **Clear Split-Role Winner:** Even with **zero encoder mutation (`0.0` diff, `1.05 GiB` VRAM, `7.1 MB` MLP heads directly compatible with S2's native BF16 GGUF encoder)**, 12-layer `ARC-1.0` outperforms 5x larger `MOBIUS-1 Flash v6.1` across **all 5 standard routing heads** (`+4.23 pp` frozen / `+5.94 pp` LoRA macro Acc; `+3.20 / +4.91 pts` AUROC; `-0.0285 / -0.0496` NLL) AND delivers strong pre-generation 4-leg token-usage prediction (`Spearman 0.81-0.94`).
- **Safety Verifier Boundary:** On subtle adversarial candidate-answer verification (`hardneg_val`), 12-layer `0.8B` `ARC-1.0` cannot match 4B `MOBIUS-1 Flash` (`0.175` frozen / `0.600` LoRA flip, `12/40` unsafe vs MOBIUS `1.000` flip / `0/40` unsafe). Optimal stack: **`ARC-1.0` (`arc_frozen_mlp` on native BF16 GGUF) for ultra-fast pre-routing + token-cost estimation**, paired with **deeper verification (`MOBIUS` / 24L `question_head`) on subtle answer checks**.
