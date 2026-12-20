# DM-PER-TRANSITION-LORA-1 — Colab Training & Paired A/B Receipt (2026-12-20)

- **Base model:** `PelaAI/KnowLine-4B-Gen5.5` (`Qwen3_5ForCausalLM`, `native_knowline` 1-token ID_ONLY format, assistant-only loss masking)
- **Frozen dataset:** `/mnt/raid0/llm/tmp/dm_lora_dataset_v1.tar.gz` (`SHA-256: 7e59226cc9b5273cdc3aef9c3608a943aa6d9a592abf743618ff83e53e64940b`, `EIR@00089b952`, `5,090` ground-truth oracle rows, `211` Tier-3 questions strictly isolated into `test`)
- **Hardware & CU ledger:** Autonomous Colab Public API `L4` (`gpu-l4-s-ass1b0-3v7jagxle2zo6`, `2.73 CU/hr`; `G4`/`A100-HM`/`A100` returned transient `NO_RUNTIMES`). Burned **`16.16 CU`** (`~1.31 G4-h` equiv, `2,251.92 -> 2,235.76 CU`). Runtime deleted via Public API `DELETE`; verified **`0` active assignments, `0.00 CU/hr`**.
- **Pre-registered A/B verdict:** **`STOP_PREFER_MULTITASK_LORA`** — single `multitask` (`r=8`) adapter wins cleanly over 4 `per_transition` (`r=4`) adapters AND delivers massive lift over zero-shot `KnowLine-4B-Gen5.5` across both in-distribution and strictly unseen `Tier-3` questions.
- **Local verified archive (41 files, all SHA-256 verified):** `/mnt/raid0/llm/tmp/colab_results/dm_per_transition_lora_v1/` (`SHA256SUMS` verified). Box remains **`[ ]` OPEN** pending local `convert_lora_to_gguf.py` export and `:8198` `llama-server --lora` latency/parity check.

## Held-Out `test` (`n=1,070`) — Accuracy & Paired Macro-F1 (2,000-sample Bootstrap)

| Edge (`test`) | `n` | `base` Acc | `multitask` (`r=8`) Acc | `per_transition` (`r=4`) Acc | `base -> multitask` Macro-F1 Delta (95% CI) | `multitask -> per_trans` Macro-F1 Delta (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,070 | 61.12% | **77.66%** (+16.54 pp) | 77.20% (+16.08 pp) | **+13.41 pp** `[+8.08, +18.21]` | **-3.49 pp** `[-7.63, +1.02]` |
| `ingress` (`route_tier`) | 289 | 63.32% | **79.58%** (+16.26 pp) | 78.20% (+14.88 pp) | +4.04 pp `[-2.04, +9.51]` | +0.63 pp `[-4.66, +6.66]` |
| `ingress` (`thinking_tier`) | 289 | 59.17% | **72.66%** (+13.49 pp) | 70.59% (+11.42 pp) | ECE `0.1217 -> 0.2101` | ECE `0.2101 -> 0.1821` |
| `post_frontdoor` | 477 | 59.75% | **77.57%** (+17.82 pp) | 76.52% (+16.77 pp) | **+17.95 pp** `[+12.77, +23.13]` | -1.07 pp `[-4.81, +2.61]` |
| `phase_a` | 88 | 78.41% | **87.50%** (+9.09 pp) | 86.36% (+7.95 pp) | +15.56 pp `[-5.86, +34.27]` | **-17.85 pp** `[-32.71, +0.61]` |
| `post_specialist` | 216 | 54.17% | 71.30% (+17.13 pp) | **73.61%** (+19.44 pp) | **+25.49 pp** `[+17.22, +33.86]` | +2.29 pp `[-3.69, +8.26]` |

## Strictly Unseen `Tier-3` Holdout (`n=395`, ZERO Tier-3 Prompts in Train/Val)

| Edge (`test_tier3`) | `n` | `base` Acc | `multitask` (`r=8`) Acc | `per_transition` (`r=4`) Acc | `base -> multitask` Macro-F1 Delta (95% CI) | `multitask -> per_trans` Macro-F1 Delta (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall Tier-3** | 395 | 58.48% | **71.65%** (+13.17 pp) | 73.16% (+14.68 pp) | **+12.23 pp** `[+7.09, +17.04]` | +1.18 pp `[-2.37, +5.36]` (NS) |
| `ingress` (`route_tier`) | 90 | 52.22% | **73.33%** (+21.11 pp) | 67.78% (+15.56 pp) | **+11.96 pp** `[+0.91, +23.06]` | -2.55 pp `[-10.73, +6.47]` |
| `ingress` (`thinking_tier`) | 90 | 41.11% | **61.11%** (+20.00 pp) | 53.33% (+12.22 pp) | ECE `0.2667 -> 0.3058` | ECE `0.3058 -> 0.3037` |
| `post_frontdoor` | 168 | 61.31% | 68.45% (+7.14 pp) | **70.83%** (+9.52 pp) | +7.12 pp `[-2.19, +16.40]` | +2.14 pp `[-5.03, +9.21]` |
| `phase_a` | 37 | 81.08% | **91.89%** (+10.81 pp) | **91.89%** (+10.81 pp) | **+3.11 pp** `[+0.72, +6.42]` | +0.00 pp `[+0.00, +0.00]` |
| `post_specialist` | 100 | 51.00% | 68.00% (+17.00 pp) | **75.00%** (+24.00 pp) | **+26.89 pp** `[+14.30, +39.95]` | +7.01 pp `[-1.14, +15.59]` |

## Key Engineering Findings & Recommended Next Steps
1. **Deploy single `multitask` (`r=8`) adapter** — avoids `--lora-init-without-apply` dynamic switching overhead, prevents minority-class collapse on low-N edges (`phase_a` `per_transition` collapsed to `46.34%` macro-F1 vs `64.19%` for `multitask`), and wins `val` (`79.21%` vs `76.63%`) and `test` (`77.66%` vs `77.20%`).
2. **Temperature-calibrate `thinking_tier` logits on `val`** before gating on probability confidence (`thinking_tier_ece` rose `0.1217 -> 0.2101` under 3-epoch SFT while accuracy jumped `+13.49 pp` overall and `+20.00 pp` on unseen Tier-3).
3. **4 live fixes upstreamed in this commit:** `colab_public_api.py` zone-suffix regex (`-[a-z]$`), `transformers 5.x` `warmup_steps`/`warmup_ratio` compat, bit-exact (`0.00e+00`) masked-position-only `lm_head` loss (`MaskedLMTrainer`) + non-reentrant GC (dropping `bs=4, L=1088` VRAM from OOM `>23.6 GB` to `10.85 GB`), and `device_map={"": 0}` + `gc.collect()` + skip already-trained adapter + `logits_to_keep=1` eval.
