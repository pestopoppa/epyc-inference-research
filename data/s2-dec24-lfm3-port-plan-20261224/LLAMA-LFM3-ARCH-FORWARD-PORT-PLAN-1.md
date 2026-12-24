# LLAMA-LFM3-ARCH-FORWARD-PORT-PLAN-1 — receipt (2026-12-24)

**Verdict: plan/audit complete; live CPU/MI210 load + token-parity smoke NOT executed (kept open).**

- Base `v13.1@b50185a54`: only `lfm2`/`lfm2moe` (`llama-arch.h:128-129`, `llama-arch.cpp:124-125`, `src/models/lfm2*.cpp`); no `lfm3`.
- Upstream `origin/master@6db905fd7`: `src/models/lfm3.cpp` (220 LOC), `lfm-base.cpp` (120), `conversion/lfm3.py`, `LFM3.jinja`, mtmd `lfm3a/lfm3a-gen/lfm3vl` (deferrable).
- Delta map: enum + name map + tensor-set cases in `llama-arch.*`; 3-4 switch sites in `llama-model.cpp`; hparams (`n_shortconv_l_cache`, per-layer recurrent/SWA flags, `rope_freq_base_swa`); `models.h` + `CMakeLists`; gguf-py `MODEL_ARCH.LFM3`.
- **API gap**: upstream `llama-arch/model/hparams/models.h` diverge by thousands of lines (per-model class, `build_arch_graph`, `n_layer()`); hand-port, no cherry-pick.
- GGUF keys: `lfm3.{block_count,context_length,embedding_length,feed_forward_length,attention.head_count,head_count_kv[],key/value_length,layer_norm_rms_epsilon,rope.freq_base,rope.freq_base_swa,rope.dimension_count,attention.sliding_window,sliding_window_pattern[],shortconv.l_cache}`, `tokenizer.ggml.pre=lfm2`.
- Tensors: global `token_embd, output_norm, rope_freqs`; all layers `attn_norm, ffn_norm, ffn_{gate,up,down}, post_attention_norm, post_ffw_norm`; conv layers (`head_kv==0`) `shortconv.{conv,in_proj,out_proj}`; attn layers `attn_{q,k,v,output,q_norm,k_norm,gate}` (sigmoid per-head gate).
- Ops: **pure existing ggml ops, zero custom kernels** (sigmoid/mul/reshape/mm/rope/rms_norm/shortconv as in lfm2).
- **Local GGUF exists**: `models/LiquidAI/LFM3-Audio-2B-GGUF/LFM3-Audio-2B-Q8_0.gguf` (arch `lfm3`, 287 tensors, 24 layers = 13 conv + 11 attn, 8 SWA, n_swa 256, l_cache 7); schema verified via gguf-py and matches upstream `load_tensors`. Companion mmproj (`lfm3a`) deferrable. No LFM3-1.7B/Voltron text GGUF locally.
- Effort: Option A text backport 3.0 days (2.5-3.5), ~500-650 LOC; Option B ride v14 rebase 0.5-1.0 day.
- Smoke plan: build experimental CPU -> load 2B text tower -> tokenizer parity -> logits/top-1 vs upstream build -> MI210 repeat.
- No production change; no phone-fit claim.
