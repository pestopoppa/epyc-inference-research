# HIP-GRAPH-SLOTMODE-KEY-DESIGN-1: design

Code: `7c367be77` (Wave 32) unless stated. Data: Box #3 `box3_graph_reuse_tail_probe/run/receipt.json` ("receipt").
Labels: **[M]** measured in the receipt, **[C]** read from code, **[E]** estimate from `model.py`. No GPU was used for this box.

## 0. Decision

| | Go / no-go | Why |
|---|---|---|
| **Option B**: pack non-contiguous live slots into one ubatch in `llama-memory-hybrid` | **GO**, as a gated patch, first | Removes the extra GPU pass as well as the rebuild. 27B+DFlash2: 7-15% of burst wall if `f(k)` is only assumed monotone, 18-21% interpolated [E] |
| **Option A**: keyed graph cache | **NO-GO now**; fallback if B fails its gates | Alone: 6.5-8.5% [E]. On top of B: 0.4-2.2 points [E], under the box's 5% rule. Needs the backend changes in section 4 |
| np=1 promotion | **NO-GO** | At most 0.86% [M] |

Receipt line for the decision: on `7c367be77` the verdict is **`undecided`**, not "key the cache". Its largest keyed saving is **4.97%**,
just under the 5% threshold, and it is a lower bound that counts only `build_ms`. "Key the cache" is the verdict for `97163a1a5` only.
The >= 5% for 27B on Wave 32 is therefore this document's estimate, not a Box #3 measurement. Step 1 of section 7 measures it.

## 1. What fails today

One previous graph is kept per context (`llama-context.h:432` `gf_res_prev`, tested at `llama-context.cpp:1892`). It is reused only if
`llm_graph_params::allow_reuse` (`llama-graph.h:868-933`) and every input's `can_reuse` (`llama-graph.cpp:1931`) pass.

| Case | Failing predicate | Cost |
|---|---|---|
| **1. Live set changes** | `n_tokens`, `n_seqs`, `seq_id_unq[]` (870-895); then once more when recurrent `n_rs` shrinks or `copy_identity` settles | 1-2 rebuilds per change, then a HIP capture |
| **2. Ping-pong** | Same fields, but between the ubatches of *one* step. `split_equal(sequential=true)` accepts only `last_seq_id + 1` (`llama-batch.cpp:535`), so mask `0xa` gives ubatches {1} and {3} that evict each other | Every ubatch of every step, plus one extra GPU pass per extra run |
| **3. Rollback flip** (not in the brief) | `copy_identity` (`llama-graph.cpp:442-459`, hybrid form near 1502). For 2-8 seqs it is true only if every `rs_idx == 0` (`llama-memory-recurrent.cpp:1787`), so a partly accepted draft flips it | A rebuild of an otherwise unchanged live set |
| `n_kv` growth | `can_reuse_kq_mask` (`llama-graph.cpp:58-75`), 256-cell steps (`llama-kv-cache.cpp:1719`) | 1 rebuild per 256 cells |

Case 3 is an inference: the probe does not log which field failed. It fits the data. With all 4 slots live and 32 tokens in every step, the 27B
run rebuilds at steps 2, 4, 6, 8 and 9 with reused steps between them [M]; `n_kv` growth cannot explain that many.

### What the receipt shows

| Build, model | np | Rebuilt steps | Split steps (case 2) | Keyed saving | Promotion (A/A floor) |
|---|---|---|---|---|---|
| 97163a1a5 Qwen4 | 4 / 8 | 195/384, 579/768 | 192, 576 | 30.14 / 32.21% (lower bound) | 0.29 / 0.09% |
| 7c367be77 Qwen4 | 4 / 8 | 7/384, 14/768 | 0, 0 | 2.43 / 2.11% | 0.79 / 0.27% |
| 97163a1a5 27B+DFlash2 | 4 / 8 | 42/55, 96/109 | 33, 89 | 7.10 / 6.68% (lower bound) | 0.86 / 0.25% |
| 7c367be77 27B+DFlash2 | 4 / 8 | 42/55, 96/109 | 33, 89 | 4.97 / 4.66% (lower bound) | 0.18 (1.39) / 0.25% |

- **Why 32B-1 fixed Qwen4.** `llama-memory-hybrid-idx.cpp:190-223` uses a non-sequential split when each live slot has one token.
  `llama_kv_cache::get_k/get_v` (1861, 1916) join the stream runs with `ggml_concat`. Split steps went to 0.
- **The remaining Qwen4 2.1-2.4% is mostly out of reach of a cache.** The burst only drains, so no live set returns. The 5 and 12
  post-change rebuilds are first visits. Option A would recover about 0% here, and up to ~2% only if sets recur.
- **Why 27B still splits.** `qwen35` uses plain `llama_memory_hybrid`, whose split is always sequential when KV is per-stream
  (`llama-memory-hybrid.cpp:92`). 32B-1's test also rejects several tokens per slot, which is every DFlash2 verify.
- **Not all 42 and 96 are case 2.** 33 and 89 are. The other 9 and 7 are single-ubatch rebuilds (cases 1 and 3, `n_kv`, odd widths).
- **Why promotion fails.** The one-slot tail is 7.0% / 1.6% of wall. It already reuses its graph after one rebuild and one capture
  (42, 40, then 34 ms), so only about 15 ms is recoverable. The np=4 Wave 32 value is below its own A/A floor.

### Case 2 costs more than `build_ms`
27B, `7c367be77`, median step [M]. "Cached" is the sum of settled one-slot steps (34.0 ms each).

| Live set | Ubatches | Step now | `build_ms` | Cached (A's best) | One pass (B) |
|---|---|---|---|---|---|
| `0xa` / `0x48` (2 slots) | 1+1 | 82.2 / 83.5 | 7.4 / 8.1 | 68 | ~46 [E], <= 70 |
| `0xb` (3 slots) | 2+1 | 95.0 | 7.5 | - | ~58 [E], <= 70 |
| `0x4a` (3 slots) | 1+1+1 | 123.0 | 10.8 | 102 | ~58 [E], <= 70 |
| `0xfb` (7 slots) | 2+5 | 177.9 | 8.7 | - | ~131 [E], <= 139 |

The bounds are the settled 4-slot (70 ms) and 8-slot (139 ms) steps. A rebuilt ubatch costs about 8 ms over a settled one, roughly twice its
`build_ms`, because it also runs without a captured graph. That gap is why Box #3's 4.97% is a low bound.

## 2. Option A: key schema

Two levels. The first bounds and indexes the cache; the second decides correctness.

**Directory key** (the brief's key; 8 x 2 = at most 16 buckets):
`slot bucket = n_seqs (1..8)` x `mode = {plain: n_seq_tokens == 1, verify: 2..n_rs_seq+1}`, verify width stored in the entry.
Ubatches outside this (prompt chunks, > 8 seqs, trees, embeddings, encode) never enter the cache.

**Exact key** (all must match). The bucket alone is unsafe: these values are baked into tensor shapes, view offsets or op params.

| Field | Source | Baked into |
|---|---|---|
| `n_tokens, n_seq_tokens, n_seqs, n_seqs_unq, equal_seqs`, token/embd form, `parent == null` | `llama-graph.h:870-881` | All shapes |
| Ordered `seq_id_unq[]`, and the ordered stream list `strm[]` | 883-895; `slot_info` | KV view offsets and concat runs. `slot_mask` is the index; order still matters |
| Ubatch split: run list of this ubatch | `llama-batch.cpp:535` | One entry per ubatch, not per step |
| `n_outputs`; with samplers also per-token `output[]` and seq | 901-920 | Logit rows |
| `n_kv` (256-padded) | `can_reuse_kq_mask` | Mask and KV views |
| `kv_rows_key, n_rows, n_slices` | `can_reuse_kv_rows` | Flash-attention op params |
| Recurrent `head, n_rs, rs_z, copy_identity`, `rs_replay` | `llm_graph_input_rs`, `_mem_hybrid` | State view offsets, zeroed row, get_rows identity flag |
| Qwen4 only: idxk plan (`on, c, n_blocks, streams`) | `llama-memory-hybrid-idx.cpp:610` | Index-cache split |
| `gtype, arch, cvec, loras, cross`, embedding flags, `causal_attn`, `nextn_layer_offset` | 923-932 | Topology |

Rollback offsets are **not** in the key: `s_copy()` supplies `rs_idx*size + src0` as input data. It also clears `rs_idx`, so all key
tests must run before `set_inputs`.

Rule: do not write a second comparison. Use the directory key to pick candidates, then call the existing `can_reuse()`. A new topology field
then needs one edit. `can_reuse()` overwrites the entry's `mctx` even when it fails, so a probed entry must pass it again before use.

## 3. Option A: residency and budget

- **Layout.** The reserved main scheduler is pinned and never enters the LRU. Beside it, a pool of small entries (`n_tokens <= 64`), each with
  its own `llm_graph_result` and `ggml_backend_sched`, as Wave 32K does for MTP (`llama-context.cpp:1797-1820`).
- **Size.** K = 4 by default, 8 at most. Replay of the np=8 burst (233 target ubatches, flips ignored): 217 misses at K=1, 104 at K=2, 53 at
  K=3 and K=4, 47 at K=8 and above. K must be at least the number of runs per step (up to 4 seen), or ping-pong returns.
- **Eviction.** LRU. Never evict an entry used in the current decode. Evict down to the byte budget before building, not after an allocation
  fails. Always synchronize first.
- **Admission.** Admit on first miss; ping-pong pays back within two steps.

| Cost per entry (27B, 8 slots x 8 tokens) | Amount | Basis |
|---|---|---|
| HBM compute buffer | about 110 MiB; plan for 128 MiB | [E] Logits 64 x 248320 x 4 B = 60.6 MiB; GDN state rows 8 x 3 MiB; FFN and activations ~25 MiB |
| HBM, captured HIP graph | <= 20 MiB | [E] ~5k nodes x 4 KiB kernargs. ROCm's own pools are not covered |
| HBM, concat scratch (A+B only) | 60 MiB at `n_kv` 2048, 7 slots | [C] 1088 B per q8_0 row, K+V, cont+concat |
| Host graph metadata | ~11 MiB with `graph_max_nodes(64)`; ~32 MiB with the 2048-token size OPT-146 uses | [C] 368 B x 27712 or 81920 nodes |
| Host `node_props` | ~5 MiB | [C] 1056 B x ~5k nodes |

**Budget:** 148 MiB HBM per entry, so about 0.6 GiB at K=4 and 1.2 GiB at K=8. Host about 16 MiB per entry plus its pinned input buffer.
The implementation must enforce this with `ggml_backend_sched_get_buffer_size`, default cap 640 MiB. These are bounds, not measurements.
Measure with `GGML_CUDA_GRAPH_MEMLOG=1`, which logs device memory around each instantiate and release.

## 4. Option A: HIP backend interaction

### What already works
- The backend holds **many** captured graphs, keyed by `cgraph->nodes[0]` (`common.cuh:1589`, `ggml-cuda.cu:3401`). An unchanged `uid` takes the
  fast launch path (7276). Separate results and schedulers have distinct node addresses and uids, so they do not evict each other.
- Per graph: first run direct, second captured, third launched (7300-7338). On HIP, a property change releases the capture after a sync.
- All launches share one stream, so captured graphs may share pool scratch. If the pool frees memory it drops every capture (536-545).

### The one-live-graph limit
`GGML_CUDA_GRAPH_OPT=1` keeps one `stream_context().concurrent_events` per backend. Each `graph_optimize` resets it, and evaluating a graph it does
not describe uses or clears another graph's plan. `llama-context.cpp:397-402` therefore disables Wave 32K's second graph when the variable is
set. It is off by default. The same limit applies to these **default** structures, which the comment does not mention:

| Shared state | Effect on a cached graph |
|---|---|
| `mmq_scratch_map` (default on), cleared per `graph_optimize` (7410) | Build A, build B, return to A: A is *captured* with B's map. A's lookup misses, so it falls back to pool scratch. Pointers stay valid but the fusion is lost |
| `ak_tf3_producers`, `ak_tf3_consumer_act` (opt-in) | Same, and the fallback is a different kernel, so bit-identity is not guaranteed |
| `gdn_sublayer_{conv_counts,rms_counts,rms_ss}` (`gdn-sublayer.cu:900-936`) | Pointers are baked into captures. Growth frees them **without** invalidating captures. Not reachable at np <= 8 (needs 384 of 4096), but nothing enforces that |
| `cuda_graphs` 10 s idle sweep (`common.cuh:1599`) | Drops the capture of a still-cached graph; it is captured again after two uses. Safe, slower |

### OPT-146 (`fbb47556a`): solved and missed
Solved: pairs each graph with its scheduler, swaps both on a hit, repoints `gparams.res` and `gparams.sched`, resets all entries at every old reset
site. Not in this branch's history.

Missed for HIP:
1. It requires `backend_ptrs.size() == 1`. A GPU context also has the CPU backend, so **it disables itself on HIP**.
2. The reserved main scheduler joins the LRU. A prompt can then land in an unreserved one and allocate a second full-size prompt buffer.
3. No handling of the per-backend plans above, or of `GGML_CUDA_GRAPH_OPT`.
4. It predates `copy_identity`, `gf_res_catchup` and the Wave 32 reset sites.
5. Entries are sized for the full ubatch, there is no byte budget, and entries are freed without an explicit sync.

It is a reference for the swap logic, not a cherry-pick.

### Required invariants
- **I1** An entry owns its result, scheduler, compute buffer and input buffers. Nothing mutable is shared except stream-ordered pool scratch.
- **I2** A graph may point outside its entry only to weights, KV, recurrent state and context-lifetime buffers. Every offset into those is in the key.
- **I3** If any such buffer is reallocated or reset, all entries are dropped first. Every `graph_cache_reset()` site must cover the pool: lines 994,
  1549-1550, 1574, 1585, 1625, 2272, 2758, 2983, 3385. `set_warmup` (1667) resets by hand and must call it too, as must `sched_reserve` (772-776).
- **I4** `graph_optimize` plans (`mmq_scratch_map`, `ak_tf3_*`, `concurrent_events`) are stored per `cgraph->uid` and selected at compute time.
  Until then the cache must refuse to start with `GGML_CUDA_GRAPH_OPT=1` or `GGML_CUDA_AK_TF3_NORM_Q8MF=1`.
- **I5** Growth of any persistent scratch baked into captures invalidates all captures.
- **I6** Eviction order: synchronize, drop the backend capture (needs a new backend call), free scheduler, free result.
- **I7** Outputs are read through the scheduler that ran the graph. Swap back only at the end of the ubatch loop, as `catchup_guard` does (2760-2770).
  Deferred logits are flushed before any swap (already first in `process_ubatch`).
- **I8** One entry is never in flight twice without the input-copy sync in `ggml_backend_sched_copy_input`.

## 5. Option B: pack the live slots

Change only `llama_memory_hybrid::init_batch` (`llama-memory-hybrid.cpp:68-98`), behind a new env switch, default off until the gates pass:

```cpp
const bool packed = pack_enabled() && !embd_all && !unified && !mem_recr->rs_replay &&
    !mem_recr->needs_sequential_rs_split(balloc) &&   // no idle cell with live snapshots; equal counts
    batch_is_packable(balloc, n_ubatch) &&            // tokens only, no tree, one seq per token, seq ids ascending in
                                                      // contiguous blocks, equal counts (also if n_rs_seq == 0), fits n_ubatch
    pack_copy_bytes(balloc) <= pack_copy_limit();     // depth gate, below
... split_equal(n_ubatch, !packed && (!unified || n_rs_seq > 0), n_keep_tail);
```

Already in place [C]:
- `get_k/get_v` accept gaps. K/V writes use `strm[s]` (2168-2198). 32B-1 added the q8_0 block copy this needs (`cpy.cu:429`), and HIP supports
  q8_0 concat on dim 3 when its inputs are contiguous.
- The server clears a finished slot's rollback snapshots (`server-context.cpp:1153`), so the guard passes after a drain. `llama_memory_hybrid_iswa`
  already packs multi-token verifies behind the same guard, but only for unified KV.
- Reading from a rolled-back row while the cell moves is safe: `s_copy` takes the snapshot from the old row, and the ubatch rewrites all snapshots.

Risks:
1. **Context depth.** Each step copies the live KV: cont plus chained concat over 16 layers. At an assumed 500 GB/s [E]:

   | Live set | `n_kv` 2k | 8k | 32k | 128k |
   |---|---|---|---|---|
   | `0xa` | 0.6 ms | 2.3 | 9.1 | 36.5 |
   | `0xfb` | 2.0 ms | 8.0 | 31.9 | 127.8 |

   Concat scratch for 7 slots is 60 MiB at 2k, 952 MiB at 32k and 3.8 GiB at 128k. Packing stops paying at roughly 32k for `0xfb` and 64k-128k for
   `0xa`. Gate on bytes: start at 128 MiB of scratch, then tune. 32B-1 has no such gate for Qwen4, so check that path at depth too.
   An attention op that takes a stream list would remove the copy, but is a separate project.
2. **Not bit-identical to the split path.** A wider batch can select other kernels. It needs the KLD gate, not only a token match.
3. **Idle cells move.** `find_slot` swaps cells and zeroes the moved cell's `snap_valid`. Test slot resume, checkpoints and the host KV mirror.
4. **Case 3 remains**, and now affects every packed step. Cheapest fix: do not use `copy_identity` for verify widths. That gives up Wave 31J's in-place
   read there, so measure both.
5. Steps with unequal draft lengths (2 of 55 and 7 of 109) still split.

## 6. Comparison

Saving is % of Box #3 burst wall on `7c367be77`, 27B+DFlash2, np=4 / np=8 [E]. Ranges cover a 0.4-0.9 chance that a slot accepts its whole draft.

| | A (K=4) | B | A+B (K=4) |
|---|---|---|---|
| 27B, central | 8.4-8.5 / 6.5-6.8% | 18.1-19.4 / 19.8-21.1% | 20.3-20.7 / 21.1-21.5% |
| 27B, `f(k)` only monotone | same | 7.5-8.8 / 13.6-14.9% | 9.6-10.0 / 14.9-15.3% |
| Qwen4 (max 2.43 / 2.11%) | ~0% draining; up to ~2% if sets recur | 0% (has 32B-1) | as A |
| Fixes | Cases 2 (rebuild only) and 3; 1 only on return visits | Case 2 fully (rebuild and extra pass) | All but first visits |
| HBM | ~0.6 GiB (K=4) | 60 MiB at 2k, grows with depth, gated | Sum |
| Size (guess) | ~250-400 lines: context, backend plans, new backend call | ~40-60 lines plus tests | Sum |
| Main risk | Stale pointers or plans, silent wrong output | Copy cost at depth, KLD | Both |
| Works at 128k | Yes | No, falls back to split | A covers the fallback |

**Recommendation: B first. Build A only if one of these holds:** B fails its KLD or speed gate; the workload runs deep enough that the gate often
blocks packing; or a probe after B still shows >= 5% recoverable.

**Separate lead: the drafter.** Its context reused **0** graphs in every run [M], np=1 included. It alternates an injection pass and a draft pass, and
resets the cache whenever `dflash_dev_inject_offset` changes (2756-2758). Its `build_ms` is 1.4-1.5% of burst wall. The full cost is unknown.
Box #3 excluded it. A two-entry cache like Wave 32K's, with the offset in the key, may be the better use of option A.

### Model limits
`f(2), f(3), f(5..7)` were never measured as single settled passes. Slot positions are averaged. One burst shape, 1k prompts, one run per cell.
Savings apply to this draining burst; a server whose slots stay full has little of case 2.

## 7. Verification plan

**Step 1. Confirm the premise (GPU, about 10 min).** Extend the Box #3 probe to log the first failing predicate per ubatch. Run contiguous bursts with 2, 3, 5,
6 and 7 live slots to measure `f(k)`. **Stop B** if the recomputed saving is under 5%.

**Step 2. CPU unit test.** Extend `tests/test-mixed-slot-graph-reuse.cpp` with a `qwen35` fixture on `llama_memory_hybrid`:

| Test | Pass |
|---|---|
| np 4 and 8, every non-contiguous mask, widths 1, 2, 8; `n_rs_seq` 0 and 7 | One ubatch, streams equal the live slots |
| Same steps packed and split, F32/F16/Q8_0 KV | Byte-equal selected K/V, recurrent rows and snapshots |
| Accept 0..7 of 7 per slot, different per slot, then next verify | State equals a one-slot reference |
| Idle slot with live snapshots; unequal widths; tree; embeddings; `rs_replay`; over the byte gate | Falls back to the sequential split |
| 45 steady verify steps, full accept, inside one `n_kv` step | At least 43 reuses |
| Alternate full and partial accept | Records case 3: a rebuild per flip today, none with the fix |
| Slot leaves, others decode, slot returns | Same output as never moved |
| Option A only: A,B,A,B ubatches; evict; reset at each I3 site; change each key field | Hits bit-equal to fresh builds; every field change misses |

**Step 3. HIP parity.** Switch off must be byte-identical to `7c367be77`.
- *Option A:* logits bit-identical to cache off, graphs on and off, K = 2, 4, 8, 10k steps with churn. Also run with `GGML_CUDA_DISABLE_GRAPHS=1` to
  separate capture faults from cache faults.
- *Option B:* per-position KLD of packed against split, 27B q8_0 KV, at least 20k tokens, masks `0xa 0xb 0x4a 0xfb`, depths 1k, 8k, 32k. Pass if within the
  split-against-split A/A floor. Zero-tolerance: no NaN, no cross-slot leak (each slot has a unique marker to recall).
- *Both:* greedy output per slot against the same request alone, judged against the A/A mismatch rate. Draft acceptance within 0.5 points of 0.87.

**Step 4. Speed.** Rerun `run_probe.py` on both arms, at least 3 interleaved repeats, plus a full-slot run and 8k/32k/128k prompts.
- B passes if 27B burst wall improves >= 5% at np=4 **and** np=8, split steps fall to the odd-width ones, and full-slot, np=1, deep and Qwen4 cells
  are within the A/A floor.
- A passes if it adds >= 5% over the best arm without it.

**Step 5. Memory.** `GGML_CUDA_GRAPH_MEMLOG=1` over 500 live-set changes. Device memory must stay within the section 3 budget and flat after warm-up
(`ggml-cuda.cu:7324` records an earlier leak from repeated captures).

## 8. Brief checklist
| Acceptance item | Where |
|---|---|
| Reuse predicate that fails today | Section 1 |
| Key: slot bucket x spec mode x verify width, at most 8 x 2 | Section 2; that key alone is unsafe, so it only indexes |
| HBM per captured graph | Section 3: bounded at 148 MiB, not measured |
| Go / no-go citing the receipt | Section 0 |
| Note placed in the handoff | **Not done**: this box may write only to its output directory |

Reproduce: `python3 analyze.py` (receipt facts, LRU replay) and `python3 model.py` (savings) in this directory.
The brief's `llama-graph.h` blob `8975c989` is the parent version of OPT-146, not this branch's `ab928d1d`.
