# DS41F-1214 DFlash drafter: Stage-1 tap-dump contract

Verified against the live GGUF `.../AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/*-of-00010.gguf`
(header read directly) and llama.cpp `src/models/dflash.cpp`, `common/speculative.cpp`. No C++ change needed.

## Target (DS41F-1214), from GGUF metadata
arch `deepseek41`, n_layer 40, n_embd 5120, n_head 64, n_head_kv 1, vocab 129280, rms_eps 1e-20, rope base 1e4
(yarn x16), hc_mult 4. `token_embd.weight` (shard 4) and `output.weight` (shard 2) are both Q8_0, ne=[5120,129280].
`output_norm.weight` F32 [5120]. No MASK token; `tokenizer.ggml.mask_token_id` absent, so the drafter GGUF
declares id **128799** (`<｜System｜>`, control type 3, the DSpark noise id). bos 0, eos 1, pad 2 (padding_token_id=1).

## Taps (5, proportional to the 64-layer reference `[5,19,33,47,61]+1`)
`dflash.target_layers = [4, 13, 21, 30, 39]` (floor(x*40/64+.5) of 6,20,34,48,62). The runtime taps
`layer_inp[j]` = `build_hc_mean(inpL)` at block j (mean of the 4 HC streams, width 5120), valid range [1,40].
Stage 1 must capture exactly this tensor, not the final-norm output. `tap[k]` pairs with `target_layers[k]`.

## Drafter (dense `LLM_ARCH_DFLASH`, non-DFlash2: no conv/selector keys, no SWA)
n_embd 5120, 5 layers, 32 heads / 8 KV, head_dim 128, n_ff 12288, block_size 8 (16 allowed), rms_eps 1e-6,
rope base 1e6. Trainable 1,336,997,120 params; frozen `token_embd.weight` 661,913,600 (exported in GGUF) +
frozen `output.weight` 661,913,600 (used ONLY during Colab CE training; NOT written to GGUF because dense
`LLM_ARCH_DFLASH` at `dflash.cpp:620-700, 1541-1548` borrows the target's byte-identical `output.weight` via
`ctx_other`, and including `output.weight` causes `llama-model-loader.cpp:2251` `"wrong number of tensors"`).
Q8_0 GGUF **~1.978 GiB** (body Q8_0 + norms F32 + byte-exact Q8_0 `token_embd.weight`); F16-body variant
**~3.145 GiB**. Q8_0 mode is <= 2.0 GiB.
(Not measured against GPU 1 headroom or np=4 KV here; KV at 5 layers x 8 kv x 128 is small.)

## Stage-1 output directory
- `shard_NNNNN.safetensors`, each with, S sequences of fixed length T (pad: loss_mask 0):
  `input_ids` I32 [S,T]; `target_ids` I32 [S,T] (= ids shifted left, last = -1); `loss_mask` U8 [S,T];
  `tap_hidden_states` BF16 [S,T,5,5120]. Row t holds features computed while processing token t.
  (Task text said [T,5,d]; the leading S axis batches sequences, and S=1 reproduces it.)
- `frozen_head_and_embd.safetensors`: `token_embd.weight`, `output.weight`, each U8 [129280, 5440] = raw GGUF
  Q8_0 rows (160 blocks x 34 bytes), copied unmodified so export is byte-exact.
- `tokenizer_bundle.json`: model, pre, tokens(129280), token_type, merges, bos/eos/padding ids, mask_token_id.
- `manifest.json`: schema `ds41f-dflash2-tapdump/1`, n_embd, n_vocab, tap_layers, shards[{file,n_seq,seq_len,
  sha256}], frozen_sha256, tokenizer_sha256, target_gguf{path, sha256 of shard files}, mask_token_id.

## Exported GGUF (arch `dflash`)
Keys: `dflash.{context_length,embedding_length,block_count,feed_forward_length,block_size,target_layers,
target_hidden_size,noise_token_id}`, `dflash.attention.{head_count,head_count_kv,key_length,value_length,
layer_norm_rms_epsilon}`, `dflash.rope.freq_base`, full `tokenizer.ggml.*` incl. `mask_token_id`.
Must NOT contain `dflash.selector_top_k`, conv keys or sliding_window (would select DFlash2/SWA paths).
Tensors: `token_embd.weight` (NO `output.weight` — borrowed from target via `ctx_other`), `fc.weight`
[25600->5120], `enc.output_norm.weight`, `output_norm.weight`, per block `attn_norm, attn_q, attn_k, attn_v,
attn_output, attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_up, ffn_down`. Enforced by `verify_ds41f_dflash_gguf()`.
Attention context mask in training strictly obeys `cpos < anchor` (matching runtime where `id_last` at `anchor`
has not yet been decoded through the target).

## Not yet verified
No llama.cpp load or logit-parity run (no torch/numpy here, and no GPU/CPU model load was attempted). The
trainer's attention/mask layout is my reading of `graph<true>/graph<false>`; compare drafter logits vs
llama-server on one shard before trusting acceptance. Torch training path is untested.
