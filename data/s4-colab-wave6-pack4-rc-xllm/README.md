# Wave 6 Priority-2 Pack 4A: RC-XLLM-PREFILL-1 (PASS — 2.26x Prefill Speedup, 14/16 Top-1 Parity)

- Run: 2026-12-26, Colab NVIDIA L4, `605s` (`~10 min`), `0.40 CU` (`1680.99 -> 1680.59 CU`).
- Source: `ifm-ai/xllm-loop@3af99f49` + `primary-3af-device-seams.patch`; bound Part II S artifacts `IFM/LoopedLM-P2-huginn-s-learned-entropy0p01` (`e8317778`) & `IFM/LoopedLM-P2-distilled-s-teacher-init` (`1349e959`), `verify_artifact` & `teacher_manifest_sha256` binding verified.
- Compatibility finding: `xllm-1.0.0` native CUDA extension built cleanly on Python 3.13 / CUDA 13.0 (`MAX_JOBS=8`); `flash-attn 2.8.3.post2` failed source build on Py3.13/CUDA13.0 and was replaced with a narrowly scoped exact PyTorch SDPA `flash_attn_2_cuda` shim (`attention_backend=torch_sdpa_fa2_shim`).
- Results (`depth=5`, `4` prompts x `4` decode steps):
  - Steady-state (`3` non-warmup prompts) prefill speedup: **`2.26x`** (`13.71 ms -> 6.06 ms` mean; `2.29x / 2.32x / 2.17x`).
  - Identical-depth teacher decode latency: **`1.00x`** (`13.1 ms/step` parity).
  - Exact greedy top-1 agreement: **`14/16` (`87.5%`)** (`4/4, 4/4, 3/4, 3/4`).
  - Teacher-forced KL (`16` steps): mean **`0.0416 nats`** (median `0.0311`, range `0.0051..0.1616`).
