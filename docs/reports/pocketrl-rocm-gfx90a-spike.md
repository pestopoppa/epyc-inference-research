# PocketRL ROCm gfx90a portability spike

**Verdict: CONDITIONAL-GO for a small native-backend port; NO-GO for production training or a 27B fit claim until tested.** This is a static audit, not a GPU execution or benchmark.

Source snapshot: [dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl/tree/82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09), commit `82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09`; local morning briefs and evaluation queue. Upstream reports 7B 0.61 GiB optimizer and 22.5 GiB peak, and 27B 31.1 GiB/card on four 5090s; these are not MI210 measurements. ROCm host version 6.2.0-66; default Python has neither torch nor triton. No GPU allocated.

MI210 assumptions: gfx90a CDNA2, wave64, 64 KiB LDS per CU, BF16 MFMA, no native FP8 MFMA, 64 GiB HBM2e per card; two cards over PCIe Gen4, peer topology unverified. ROCm PyTorch uses the `torch.cuda` API: its spelling alone is not evidence of NVIDIA-only code.

## Static operation inventory

The upstream package contains no first-party Triton or custom CUDA source in `pocketrl`; fused kernels may reside inside third-party dependencies. This is a source inventory, not a transitive binary audit. CUDA 12.8 is upstream’s RTX 5090 setup, not proof every PyTorch operation is CUDA-specific.

| Operation | Observed | gfx90a replacement / validation | Risk |
|---|---|---|---|
| ActGRA sketch, QR, projection, momentum transport | actgra.py: FP32 sketch/addmm, torch.linalg.qr, BF16 matmuls, rowwise Adam | rocBLAS/hipBLAS and rocSOLVER via ROCm PyTorch; compare QR signs, orthogonality and transported state | medium |
| 4-bit remainder and BF16 update | actgra.py: PyTorch nibble packing, stochastic RNG, carry, casts and chunked matmul; no custom fused kernel | HIP PyTorch reference first; optional ROCm-compatible Triton/HIP fusion, wave64 and LDS-aware tiles; verify RNG and bitwise boundaries | high |
| rollout, attention, sampling | engine.py: native shared-weight decoder, layer device transfers, softmax/multinomial; vllm_rollout.py: optional vLLM shared views | native HIP PyTorch baseline; qualify ROCm vLLM/version and shared-weight aliasing separately; BF16 MFMA where supported | high |
| advantage, policy loss, KL | loss.py and trainer.py: reward grouping and PyTorch policy loss; inspect actual objective before asserting KL | CPU/PyTorch HIP reductions, log-probabilities and clipping; implement KL explicitly only if objective requires it | medium |
| hybrid recurrent attention | optional flash-linear-attention and causal-conv1d dependencies for hybrid models | qualify ROCm builds and correctness or implement equivalent PyTorch/HIP fallback | high |
| device, memory, synchronization, multi-GPU | torch.cuda device/count/memory/synchronize and sequential layer placement in engine.py and vllm_rollout.py | PyTorch ROCm retains torch.cuda namespace; test allocator, peer copies, synchronization and PCIe topology; no assumption of tensor parallelism | high |

## Reproducible planning budgets

All numbers are GiB, rounded to 2 decimals; the JSON retains full precision. They are exact arithmetic for this scenario, **not exact model footprints**: model tensor shapes, rank coverage, sequence/batch lengths, and two-card placement are unspecified. Nominal decimal parameter counts; BF16 weights = 2 bytes/parameter and 4-bit remainder = 0.5 byte/parameter (conservative: upstream stores remainders only on projected matrices). The r=128 optimizer proxy scales upstream 7B 0.61 GiB linearly; actual projected momentum is 2·rows·r bytes, basis 2·r·width bytes, row variance 4·rows bytes, plus small-parameter FP32 Adam. In particular 35B-A3B budgets all 35B stored weights, not 3B active.

Scenario allowances: 4 GiB activations + 4 GiB KV/rollouts + 4 GiB workspace/fragmentation total; no measured workload is implied. Two-card column assumes perfect splitting of every category; actual uneven layer placement, replicated tensors, KV, temporary QR, allocator and hybrid caches can break it.

| Model | Weights | Remainder | Rank-128 state proxy | Activations | KV/rollout | Reserve | 1× total | 2× ideal/card | 1× / 2× scenario fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7B | 13.04 | 3.26 | 0.61 | 4.00 | 4.00 | 4.00 | 28.91 | 14.45 | yes / yes |
| 9B | 16.76 | 4.19 | 0.78 | 4.00 | 4.00 | 4.00 | 33.74 | 16.87 | yes / yes |
| 14B | 26.08 | 6.52 | 1.22 | 4.00 | 4.00 | 4.00 | 45.82 | 22.91 | yes / yes |
| 27B | 50.29 | 12.57 | 2.35 | 4.00 | 4.00 | 4.00 | 77.22 | 38.61 | no / yes |
| 35B-A3B | 65.19 | 16.30 | 3.05 | 4.00 | 4.00 | 4.00 | 96.54 | 48.27 | no / yes |

27B weights plus remainder alone exceed 64 GiB using nominal 27 billion parameters; even perfect 2-card fit is a hypothesis requiring real layer shapes and peaks. Paper-specific 7B numbers differ because actual parameter count and projected coverage differ.

## Port roadmap and gates

1. Pin a mutually compatible ROCm 6.2 PyTorch >=2.6, Transformers, and ROCm Triton stack; validate gfx90a wheel availability and native decoder dependencies without touching production.
2. Run CPU vs HIP layer tests for QR reconstruction/orthogonality, projected updates, BF16 carry/nibble boundaries, deterministic RNG and checkpoint resume; compare numerical tolerances and convergence.
3. Qualify native rollout, attention, loss and KL semantics against reference; test hybrid dependencies separately. Check vLLM aliasing/version only as an optional path.
4. Measure 7B per-phase peak allocated/reserved memory and correctness on one card, then 27B per-card peaks, peer transfers and performance on two, including worst-case context and refresh; reject if either card exhausts its margin. No throughput or quality claim follows from this audit.

## Offline evaluation contract

Use `python3 scripts/benchmark/pocketrl_bootstrap_4cell.py INPUT.json --k 1 --method bca`. Input contains `rows`, each with unique `id` and binary sample arrays `base_a`, `base_b`, `tuned_a`, `tuned_b`. Four cells must cover the same problems; samples within a cell are independent exchangeable draws. The unbiased pass@k estimator is averaged over problems; each bootstrap draw resamples whole problem rows jointly. Checkpoint and prompt effects and their interaction are accompanied by percentile or jackknife BCa intervals. Discordant gain/loss is expected mass under independent within-problem cell draws, reducing to McNemar discordant proportions when each cell is binary; it is not a McNemar significance test. Intervals condition on recorded draws and do not account for training seed, selection, or shared sampling correlation. Replay archived grades and predeclare prompts and checkpoints before interpretation.
