# Gradient accumulation and rounding audit — 2026-12-17

Scope: intake-4209 and intake-4233; no model training or inference; 0 G4-h.
Qwen4 own-harness RL remains blocked. The table covers `gradient_accumulation`
and `.backward()` hits under `scripts/`, plus the requested vendored trainers.

| Script | Finding |
| --- | --- |
| `scripts/benchmark/memento_sft.py` | Fixed: shifted causal labels, sum supervised-token losses and divide gradients by the window token count before clipping; final partial window included. `AutoModelForCausalLM` uses standard causal loss shifting. |
| `research/eagle-official/eagle/train/main.py` | Read-only: Accelerate accumulation of masked, per-batch normalized value and prediction losses; unequal mask counts can weight batches unequally. |
| `research/eagle-official/eagle/train/main_deepspeed.py` | Read-only: DeepSpeed masked normalized losses; configured accumulation is 1. |
| `scripts/speculative/dflash2_ft/train_df2.py` | Custom weighted objective, divides by `accum`; objective-specific normalization needs separate review. |
| `scripts/speculative/dflash2_ft/test_dflash2_prep.py`, `smoke_test.py` | Synthetic backward checks, not training accumulation loops. |
| `scripts/benchmark/harness_adapter_local_pilot.py` | Per-trace GRPO losses averaged over traces; separate objective, not causal SFT token normalization. |
| `scripts/benchmark/calibrate_tide_router.py`, `train_tide_adapter.py` | Independent BCE/MSE batch updates, no accumulation. |
| `scripts/benchmark/test_memento_sft.py` | Backward tests, not an accumulation loop. |
| `scripts/colab_prep/df2_colab_trainer.py` | Scaled custom objective divided by `accum`; objective-specific follow-up. |
| `scripts/colab_prep/colab_selector_fit.py`, `colab_photon_kv_compressor_27b.py` and corresponding notebooks | Backward hits; not modified or validated. |

Note: `git ls-tree 1edca814b scripts/colab_prep` confirms the directory is
tracked at `1edca814b` (the local non-fast-forwarded clone lacked it); it was
left untouched to stay disjoint from `COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1`.

Rounding-site inventory for quantized-base adapter workloads: base checkpoint
quantization/storage and dequantization or compute casts; activation and matmul
compute casts; trainable adapter parameter/gradient accumulation; optimizer
state and parameter update writeback; adapter export or merge and requantization.
These are distinct sites, not evidence that every workload uses every format or
stochastic rounding. Memento loads a configurable BF16/FP32 base and expects
FP32 trainable PEFT parameters; the local harness pilot requires BF16 base and
FP32 adapters. Quantized frozen base weights are not optimizer-updated.
`scripts/audit/stochastic_rounding_parity.py` isolates BF16 parameter writeback:
seeded CPU NumPy simulation of RTN versus stochastic rounding, not a model or
kernel parity benchmark. No claim is made about FP16 or production kernels.
