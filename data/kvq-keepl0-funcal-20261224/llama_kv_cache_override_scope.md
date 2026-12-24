# KeepL0 cache override scope

**M5 remains open.** No retained post-RoPE K/Q payloads were found under
`/mnt/raid0/llm/` (searched for metadata.jsonl, post-RoPE and KVQ dump names,
tensor files and archives). The retained node1_kvq_dump_27b.log.xz is a log.
The synthetic replay cannot establish a need for mixed FlashAttention (FA).
Require real single-layer answer cross-entropy gains on 32 calibration questions,
a ≥10× lead over the runner-up and held-out verification before pursuing M5.
For a GGUF containing `blk.0.attn_k.bias` with q4_0, q4_1 or q5_x keys, the
standalone guard exits 1 to request a KLD comparison against f16 KV before promotion.

## Proposed allocation change only

Read-only review of `/mnt/raid0/llm/llama.cpp/src/llama-kv-cache.cpp`, lines
377–446. Resolve the physical model layer after has_kv and filter checks.
Reject conflicting types on shared or reused storage. Never remap layer 0
to the first attention block in a hybrid. Require a separate explicit choice there.

```diff
@@ llama_kv_cache constructor, per-layer allocation
- ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
- ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;
+ const bool protect = keep_l0 && il == 0;
+ const auto tk = protect ? GGML_TYPE_F16 : type_k;
+ const auto tv = protect && keep_v ? GGML_TYPE_F16 : type_v;
+ ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, tk, n_embd_k_gqa, kv_size, n_stream) : nullptr;
+ ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, tv, n_embd_v_gqa, kv_size, n_stream) : nullptr;
```

This sketch needs per-layer handling of rotation eligibility (624–653),
summary logging (611–612) and callers of type_k()/type_v() (1946–1952),
which read the first allocated layer. Audit views, copies, state reload and
graph reuse against actual tensor types. Include the layout in cache identity.

## Incremental payload and dispatch

For each promoted tensor of row width W, add
`(2W − ggml_row_size(old_type, W)) × kv_size × n_stream` bytes before
allocator alignment. Use the actual padded V width. For equal 512-element
K and V rows, q4_0 uses 18 bytes per 32 elements and q8_0 uses 34.

| Baseline | K only, extra B/token | Both, extra B/token |
|---|---:|---:|
| q4_0/q4_0 | 736 | 1472 |
| q8_0/q8_0 | 480 | 960 |

Prefer both f16 for a first experiment. It reuses homogeneous FA when the
baseline is homogeneous. K-only saves the V increment but needs f16-K/q8_0-V
(or f16-K/q4_0-V) dispatch. Per intake-4510, HIP fattn.cu gates mixed instances
and the type check on GGML_CUDA_FA_ALL_QUANTS. Verify or selectively enable
the pair and supported head sizes before testing gfx90a. Check CPU conversions
and compare both backends with an unfused reference. No kernel changes here.

## Replay receipt

Run `scripts/benchmark/kvq_kvtuner_pareto.py --synthetic` with Python and NumPy.
For real captures repeat `--dump-dir PATH` per model or set
`LLAMA_DUMP_POST_ROPE_KQ_DIR`. The two fixtures plant a 5× first-attention
outlier to exercise separate clusters. Hybrid IDs omit recurrent blocks.
Each restore changes one K tensor with V held at the baseline codec. Attention
KL uses captured Q and original K, averaging up to 64 evenly spaced causal
query rows per prompt, then prompts equally. Gain equals the drop in local
soft-target cross-entropy. Fixed Q excludes downstream propagation.
The direction controls match per-head norms, with one seeded draw per prompt.

KVTuner uses Gaussian proxy V of K shape. Prune nine pairs by block bytes and
output NMSE, cluster matching survivors by relative RMS error distance, then
merge cluster choices with exact additive Pareto pruning. The frontier covers
that restricted space only. It excludes allocator overhead, real V geometry,
recurrent state and kernel eligibility. Neither fixture reaches the 10× lead.
