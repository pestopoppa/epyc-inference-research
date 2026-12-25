# KVC-GDN / SoloSpec readiness audit (2026-12-25)
## KVC-GDN-SCORER-REPLAY-1: BLOCKED
- GateSight: not on disk; HF `nvidia/Qwen3.8-27B-GateSight` returns 401; HF search finds nothing.
- No saved EA score tensors or BF16 prefixes; gate EA-POOL-SCREEN still open.
- Present: Qwen3.8-27B-Q8_0.gguf, eval_expected_attention.py. No overlap/Spearman/KL was run (nothing to compare).
## SOLOSPEC-LOCAL-PROTO-27B-1: PARTIAL
- `nvidia/Qwen3.8-27B-SoloSpec` is public (HTTP 200, not gated): adapter 369 MB + LiteTree head 33 MB. Not yet downloaded.
- Local: Qwen3.8-27B-Q8_0 and DFlash2-Q8_0 GGUFs present, so the baseline exists.
- Open: adapter was trained on the NVFP4 base, so lossless verify on Q8_0 is unproven; the two-graph llama.cpp prototype is code work.
- Qwen3.8-27B is not retired locally; no Qwen4 SoloSpec release found.
