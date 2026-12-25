# v14@3be46ad2a DFlash audit — DS41F-1214 dense drafter
Audited against `STAGE1_TAP_DUMP_SCHEMA.md` and `run_colab_ds41f_dflash2_drafter.py` (train() :470-788, verify :282-327).
Read-only audit: nothing was built, run or edited.

## A. Target tap hook — YES, already present (the architecture is `deepseek41`, not `deepseek4`)
- The DS41F GGUF arch is `deepseek41`, so the graph that runs is `src/models/deepseek41.cpp`, not `deepseek4.cpp`.
  - deepseek41: the loop starts at :1746. Engram is applied at :1752. The tap is at :1799-1803:
    `res->t_layer_inp[il] = build_hc_mean(inpL)`, taken before attention/hc_post (:1828/:1883).
    The final tap `t_layer_inp[n_layer]` is at :1913-1917. `build_hc_mean` (:610-619) averages the 4 HC streams,
    giving [5120, n_tokens] F32.
  - deepseek4 (V4, which does not apply here) does the same thing at :1306-1309 and :1391-1394 via `dsv4_hc_mean` (:263).
- Indexing: `layer_inp[j]` is the **input of block j** (0-based block index), which is the output of block j-1.
  - Buffers are sized `n_layer+1` (llama-context.cpp:277-278).
  - The runtime only accepts `1 <= id <= n_layer_tgt` (speculative.cpp:1871-1874).
  - Ids are used exactly as written in the GGUF, with no +1 shift: they are loaded raw (dflash.cpp:263) and passed
    straight to `llama_set_embeddings_layer_inp` (speculative.cpp:1879).
  - `[4,13,21,30,39]` therefore means the outputs of 0-based HF layers [3,12,20,29,38]. This matches the reference
    `[5,19,33,47,61]+1` convention. **No off-by-one.**
  - 39 < 40, so the nextn path (speculative.cpp:1399-1400) is not used. All 5 taps go through layer_inp.
- Caveats:
  - (1) The tap includes that layer's Engram injection (:1749-1752, matches model.py:1262-1266). Stage-1 must use the same tensor.
  - (2) Enabling any tap disables the tail fast-path (:1725/:1727). This only costs performance.
  - (3) The tap source is `mean` unless `attn_mix` is selected via GGUF or env (speculative.cpp:1858-1864).
    The schema needs `mean`, so don't set `LLAMA_DFLASH_TAP_SOURCE`.

## B. Dense `LLM_ARCH_DFLASH` on deepseek41 with `--spec-type draft-dflash -np 4` — NO: the verify-PASS GGUF will NOT load
- **BLOCKER: `output.weight` is never created on the dense path.**
  - `create_tensor(LLM_TENSOR_OUTPUT)` exists only at dflash.cpp:441, inside the DSV4 (`hc_mult>0`) branch (:432-441).
  - The dense path (:620-700) creates `fc`, `fc.scale`?, `enc.output_norm`, `output_norm` (:620-623),
    `token_embd` (optional, :676), and the per-block attn_norm/q/k/v/output/q_norm/k_norm/(sinks?) and ffn tensors.
  - The dense graph takes `output` from the target via `ctx_other` (:1541-1548).
  - So a GGUF that carries `output.weight` (which verify requires) fails at
    llama-model-loader.cpp:2251 with "wrong number of tensors".
  - Fix on the exporter side: drop `output.weight` from `expected_tensor_set`. The target's Q8_0 `output.weight` is
    byte-identical anyway.
- `token_embd.weight`: accepted, loaded as TENSOR_NOT_REQUIRED (:676). It is the drafter's own copy and is fine.
- **`dflash.noise_token_id` is ignored for dense DFlash.** It is read only inside the DSV4 branch (dflash.cpp:349-355).
  - With the hparam defaulting to -1 (llama-hparams.h:237), speculative.cpp:1649-1652 falls back to
    `llama_vocab_mask()`, i.e. `tokenizer.ggml.mask_token_id`.
  - The schema writes 128799 there, so the result is correct only because the tokenizer key is present. The extra key is harmless.
- Keys that do take effect: arch `dflash` (llama-arch.cpp:141), `target_layers` (:369, required at dflash.cpp:263),
  `target_hidden_size` (dflash.cpp:293; speculative.cpp:1586), `block_size` (speculative.cpp:1623).
  The standard `dflash.{context_length,embedding_length,block_count,feed_forward_length,attention.*,rope.freq_base}`
  keys are generic llama-arch keys.
- No `selector_top_k`, so `is_dflash2=false` (speculative.cpp:1626-1628). No `hyper_connection.count`, so dense rope
  NEOX (llama-model.cpp:3393-3395). No `causal` key and not laguna, so a non-causal block (speculative.cpp ~1907-1915).
  The forbidden-key list at :308-311 is correct.
- Target width check: `target_hidden_size` 5120 == `llama_model_n_embd(deepseek41)` (speculative.cpp:1609-1612).
  - Risk, not proven: if `n_embd` for an HC model ever returns hc*n_embd this would fail. The comment at :1840-1844
    says layer_inp is a 1-stream mean, so 5120.
- -np 4: dense (non-dflash2) multi-seq batching goes through the single noise-block decode (:2511-2531). No blocker seen.

## C. PyTorch trainer vs dflash.cpp math
Matches:
- fc input order: k-major `tap.reshape(T,-1)` = speculative.cpp:1060-1067. Shape: Linear [5120,25600] = ggml ne [25600,5120] (:620).
- `enc_norm` = `output_norm_enc` RMS (:806).
- Context K/V use the raw `g`, no attn_norm (:1340-1347, non-laguna). K is k_norm'd and roped at the target positions
  (:1352-1355, `batch_inject.pos` = target pos). V has no norm.
- Noise path: `attn_norm` → Q/K/V → q_norm/k_norm → NEOX rope (:1436-1468).
- kq_scale 1/sqrt(128) (:1313). GQA repeat_interleave = ggml broadcast.
- Residuals (:1503, :1529-1530). SwiGLU PAR silu(gate)*up (:1516-1521). `output_norm` (:1535-1536).
- Labels: slot i predicts ids[a+i] (sample :582-585). Block = [id_last, MASK…] at positions n..n+B-1 (speculative.cpp:2524-2531).
**MISMATCH 1 (critical, context leak):** the trainer's mask is `m_ctx = cpos <= anchor` (train :554).
- At runtime the anchor is `id_last`. It has been sampled but not yet run through the target, so the injected context
  covers only positions `< n_past` = `< anchor` (speculative.cpp:2524 `n = dp.n_past`).
- The trainer therefore lets slot 0 see a target feature for the anchor that inference never provides.
- Fix: `cpos < anchors[bid]`.

**MISMATCH 2 (config):** `rms_eps` and `rope_base`. The runtime uses one `f_norm_rms_eps` for every norm (enc/attn/q/k/ffn/out).
- The trainer must use the GGUF `layer_norm_rms_epsilon` (1e-6) and `rope.freq_base` (1e6) consistently.
- I did not inspect `Cfg` (it is outside :470-788). Confirm both values there.

**Not a mismatch, but unverified:**
- `fc.scale` and aux_norm are absent, so neither is used (:789-803).
- `f_embedding_scale` = 0.
- Attention sinks are absent (fine).

## D. Offline `LLAMA_DFLASH_TAP_DUMP_DIR` hook point
- Tensor: `res->t_layer_inp[j]` for j in {4,13,21,30,39}. It is produced by `build_hc_mean` at deepseek41.cpp:1801,
  named `"layer_inp-<j>"` by `cb` (:1802). F32, ne=[5120, n_tokens] (row = token in ubatch order).
- Cleanest place: after `llama_decode(ctx_tgt)`, call `llama_get_embeddings_layer_inp(ctx_tgt, j)` (llama-context.cpp:1538).
  - It returns a host `float[n_tokens_batch * 5120]`, filled by `extract_layer_inputs` (:3721-3745) at
    `token_offset * 5120` across ubatches.
  - Row i corresponds to `batch.token[i]`/`batch.pos[i]`. This is exactly the consumer at speculative.cpp:1061.
  - Enable it with `llama_set_embeddings_layer_inp(ctx, j, true)` before decoding.
- Use one sequence per decode (seq_id 0, pos 0..T-1) so that row t is token t. Convert to BF16 and stack into
  [S,T,5,5120] in target_layers order.
- Alternative: a `cb_eval` callback (cparams.cb_eval, llama-context.cpp:314, the pattern used by kvq_dump at :359-366)
  that matches the name `layer_inp-<j>`.
  - This works but needs the ubatch→pos mapping and fused-graph care.
  - It is not preferred. The callback also disables mmap-evict (:352).
