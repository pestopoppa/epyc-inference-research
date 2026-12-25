# SOLOSPEC-27B Stage 1 (2026-12-25)
- Downloaded 384 MB (adapter F32 + LiteTree head + configs) to /mnt/raid0/llm/tmp/solospec_27b/; 5/5 SHA-256 match SHA256SUMS.
- LoRA: r=128, alpha=256, 128 tensors; o_proj (16 attn layers, il%4==3 -> attn_output) + out_proj (48 GDN layers -> ssm_out); A [128,6144], B [5120,128].
- LiteTree head: 17 tensors, 8.28M params (K=20, depth=31, hid=512, r=512); see JSON.
- GGUF: solospec_lora.gguf (184.6 MB F16, arch qwen35, 128 tensors) and litetree_head.gguf (33.1 MB) written via custom script; stock converters lack qwen35. Load test in llama.cpp NOT yet done.
- Blueprint: LLAMA_GRAPH_CACHE_SLOTS=2; draft/verify graphs separate via loras pointer in allow_reuse. Blockers: per-ubatch non-causal flag (set_causal_attn forces re-reserve), read-only GDN scratch, draft KV rollback, LiteTree host module. Details in JSON.
