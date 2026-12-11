# MI210 Q4_K / IQ4_XS roofline audit

Date: 2026-12-11. Worktree: /mnt/raid0/llm/worktrees-cow/worktrees/s1-v13-mi210-20261211
Scope: read-only kernel analysis; no GPU binaries, ROCm commands, cmake, or make were run.
The +5-32% Q4_K_M speedup is supplied by the task, not remeasured here. No model tensor inventory,
trace, ISA dump, achieved bandwidth, or register/occupancy report was supplied. Bottleneck rankings
below are source-based hypotheses, not a measured attribution of this particular model's latency.
Line targets refer to the current working tree after the negative-ID and reduction edits.

## Byte roofline versus latency roofline

| Format | Block bytes / weights | Bytes / weight | Weight-only speedup over Q8_0 |
| --- | --- | --- | --- |
| Q8_0 | 34 / 32 | 1.0625 | 1.000x |
| Q4_K | 144 / 256 | 0.5625 | 1.889x |
| IQ4_XS | 136 / 256 | 0.53125 | 2.000x |

Q4_K_M is a mixed tensor quantization, so the pure Q4_K bound is optimistic: tensors retained
at Q6_K or other higher precisions reduce the real byte saving. Activations remain Q8_1/F32,
output traffic remains F32, and routing, attention, synchronization and non-matmul work remain.
A smaller weight file therefore does not imply half the executed work or half the inference time.

For equal pure-Q4_K and Q8_0 matrix shapes, 1.05-1.32x speedup corresponds to only 56-70% of
Q8_0's effective weight-byte throughput. Equivalently, a simple unchanged-cost + ideal-weight-stream
model S = 1 / (f + (1-f)/1.889) needs f about 0.48-0.90 to explain that range. This is an equivalent
cost fraction, not a measurement that 48-90% of runtime belongs to attention or any other component;
decode/issue stalls also contribute to the shortfall.
To reach 1.50-1.60x over Q8_0 from the reported range requires roughly another 12-34% reduction
in current Q4_K latency, assuming a fixed Q8_0 baseline. That target needs kernel measurements.

## Concrete kernel reasons for the shortfall

1. MMVQ pays for representation expansion, not just memory bandwidth.
   At ggml/src/ggml-cuda/vecdotq.cuh:1177, each Q4_K slice loads packed quants and
   reconstructs 6-bit scales/minima, broadcasts metadata with DPP, fetches two Q8_1 subblocks,
   and applies affine minimum/sum correction. Q8_0 consumes signed bytes and one block scale.
   The Q4_K scale-load broadcast already exists; counting it as a new optimization would be wrong.
   At ggml/src/ggml-cuda/vecdotq.cuh:1935, IQ4_XS performs four nibble-table expansions,
   eight dp4a operations, and signed 6-bit subscale extraction for each slice. Its compressed
   bytes do not reduce the number of int8 dot products after expansion.

2. The generic compact Q4_K path still repeats work across tokens.
   ggml/src/ggml-cuda/mmvq.cu:3212 has decode-once specializations for
   IQ4_XS/IQ3_S, but Q4_K falls into the per-token generic loop, re-entering the weight decode
   and dot helper for each routed token. L1 may satisfy repeat loads, but VMEM issue, scale
   reconstruction, integer permutations and address arithmetic still consume cycles.
   ggml/src/ggml-cuda/mmvq.cu:476 already factors weight decode for
   the dense four-column cell; the same reuse is not universal for two/three columns or compact MoE.
   ggml/src/ggml-cuda/mmvq.cu:3170 already shares IQ4 decode across up to four
   tokens, but has multiple activation loads, conditionally live accumulators and scale arithmetic.
   The benefit also depends on real expert overlap: an expert selected by just one token has no reuse.

3. Wave 39 improves reuse but retains shuffle and serial-K costs.
   ggml/src/ggml-cuda/mmvq-q4-moe-w39.cuh:91 loads headers on designated lanes and broadcasts
   them using width-16 shuffles; ggml/src/ggml-cuda/mmvq-q4-moe-w39.cuh:171 serially visits K/256 superblocks,
   decodes each half, loops over C tokens, then performs four XOR shuffle-add stages per output.
   It keeps gate and up accumulators when fused. These are VMEM/VALU/shuffle and register costs
   that are not halved by Q4 compression. The dispatch is constrained to <=8 tokens, eight used
   experts, aligned row counts and supported fusion layouts; see
   ggml/src/ggml-cuda/mmvq.cu:74. Mode 3 excludes its fused gate/up case.

4. Wave 40 is already specialized, but only for a narrow surface.
   ggml/src/ggml-cuda/q4k-moe-w40.cuh:423 requires Q4_K with K/N = 2048/512
   for fused gate/up or 512/2048 for down, eight selected experts, and T=2..8. IQ4_XS and T=1
   do not use it. Actual model metadata must establish whether the named Qwen4 model hits it.
   ggml/src/ggml-cuda/q4k-moe-w40.cuh:81 reconstructs scale/minimum terms and creates
   eight unpacked dwords plus four float coefficients per lane. Fused gate/up retains two such
   weight sets, an activation set and accumulators. The header load is repeated by all eight
   lanes assigned to a superblock, even though its 16 bytes are common to them. Cache merging
   can reduce HBM transactions but does not eliminate each lane's register/issue work.
   At ggml/src/ggml-cuda/q4k-moe-w40.cuh:179, every row workgroup loads the
   routing IDs and elects one owner; duplicate owner workgroups return. Each owner reuses the
   decoded weights across matches, which is good, but ballots, empty CTAs, and per-match activation
   loads/reductions remain. These costs grow relative to the smaller Q4 weight stream.

5. MMQ expands Q4 weights to the same int8 compute/LDS surface as Q8.
   ggml/src/ggml-cuda/mmq-load-tiles.cuh:635 splits low/high nibbles into
   int8 words in LDS and reconstructs per-subblock scale/minimum half2 values.
   ggml/src/ggml-cuda/mmq-load-tiles.cuh:1376 expands through the IQ lookup
   table and writes full int8 words plus float subscales. The ensuing MFMA path uses
   q8_1/q8_1 for Q4_K and q8_0/q8_1 for IQ4_XS:
   ggml/src/ggml-cuda/mmq.cuh:705 and ggml/src/ggml-cuda/mmq.cuh:760. Q4_K uses the affine/sum-aware dot path, while IQ4_XS
   shares Q8_0's signed-byte dot path after its extra decode. There is no native packed-int4
   MFMA consumption in these paths. LDS volume, tile synchronization and compute work do not
   shrink in proportion to HBM weight bytes. Small routed groups also waste padded J columns.

6. The Q8_0 baseline has substantial architecture-specific work already done.
   ggml/src/ggml-cuda/mmq-q8-m1.cu:1836 and ggml/src/ggml-cuda/mmq-q8-m1.cu:2095 use
   coalesced raw-buffer vector loads, prequantized activations, shared expert matching,
   register weight reuse and DPP reductions. The weighted Stream-K MMQ launcher at
   ggml/src/ggml-cuda/mmq.cu:1043 explicitly accepts Q8_0 only.
   Q4_K/IQ4_XS do not inherit that scheduling advantage just by storing fewer bytes.

## Top three concrete gfx90a optimization candidates

1. **Share Q4_K decode across routed tokens and short dense batches.**
   Primary implementation target: ggml/src/ggml-cuda/mmvq.cu:3212;
   reuse the factoring at ggml/src/ggml-cuda/mmvq.cu:476 and the
   multi-accumulator pattern at ggml/src/ggml-cuda/mmvq.cu:3170.
   Decode packed quants and scale/minimum metadata once into registers, apply the decoded
   slice to each live token, and specialize counts 1/2/4 to bound VGPR lifetimes. Extend the
   factored dense Q4_K load to two/three-column cells where beneficial. Keep the existing
   exact Q8_1 integer-sum correction. Do not trade saved loads for local-memory spills.
   This attacks explicit repeated work in the existing generic fallback; IQ4_XS needs
   register/live-range tuning rather than another redundant decode-once implementation.

2. **Reduce metadata issue and shuffle latency in the W39/W40 row engines.**
   Dispatch targets in the allowed source surface:
   ggml/src/ggml-cuda/mmvq.cu:112 and
   ggml/src/ggml-cuda/mmvq.cu:6386.
   Actual underlying implementation targets, read-only in this task:
   ggml/src/ggml-cuda/mmvq-q4-moe-w39.cuh:91, ggml/src/ggml-cuda/mmvq-q4-moe-w39.cuh:189, ggml/src/ggml-cuda/mmvq-q4-moe-w39.cuh:209; ggml/src/ggml-cuda/q4k-moe-w40.cuh:81, ggml/src/ggml-cuda/q4k-moe-w40.cuh:298, ggml/src/ggml-cuda/q4k-moe-w40.cuh:345.
   In W39, replace width-16 shuffle reductions with established DPP group reductions and
   broadcast headers with fixed DPP controls when the lane mapping permits. Schedule the
   next superblock's vector loads ahead of current dp4a/decode without retaining a full
   second fused decoded state. In W40, load the common 16-byte header in designated lanes
   and distribute it within each eight-lane superblock group, then compare that with the
   existing repeated vector load: fewer lane loads can cost more shuffle cycles, so measure.
   Extend shape/type eligibility only after adding matching lane geometry and correctness
   coverage; flipping the predicate alone is unsafe. Particularly useful candidates are
   an IQ4_XS decode variant and a T=1 path when the actual served shapes justify them.

3. **Give Q4_K/IQ4_XS compact, occupancy-aware MMQ scheduling and tile preparation.**
   Launcher target: ggml/src/ggml-cuda/mmq.cu:1043;
   routing target: ggml/src/ggml-cuda/mmq.cu:1494.
   Underlying loader targets, read-only here: ggml/src/ggml-cuda/mmq-load-tiles.cuh:635 and ggml/src/ggml-cuda/mmq-load-tiles.cuh:1376;
   compute selection targets: ggml/src/ggml-cuda/mmq.cuh:705 and ggml/src/ggml-cuda/mmq.cuh:760.
   Extend the existing expert-cost scheduler with type-correct loaders/strides instead of
   sending Q4 through the Q8_0 loader. Select I/J and the MMVQ/MMQ crossover from actual
   per-expert token counts, so short groups avoid padding and excessive fixup/launch cost.
   Pipeline compact global loads, register decode, and the next LDS tile around int8 MFMA;
   share scale metadata within groups and avoid re-expanding the same weights across token
   tiles when LDS/VGPR capacity permits. No int4-native MFMA assumption is needed.

These are candidates for the next measured iteration, not implemented performance changes.
At T=1 with little overlap, prioritize coalescing/issue/decode; at repeated experts prioritize
reuse; at larger batches prioritize MFMA tile utilization. An aggregate +50-60% claim needs
served-shape timings weighted by the model's real tensor mix and workload.

## Correctness changes and parent validation

- Max reduction now uses existing gfx90a DPP update helpers plus fmaxf. Widths 2/4 use quad
  permutations; 8 adds half-row mirror; 16 adds row rotate; 32 adds a halfwave swizzle;
  only 64 performs row_bcast:15, row_bcast:31, and a final lane-63 read to broadcast all four
  rows' maximum. Zero maxima and all-NaN groups retain the original XOR tree to preserve
  its signed-zero / NaN payload choices. Other architectures retain the original path.
- quantize.cu already has separate gfx90a max sequences in its hot quantizers, so this
  common helper change does not replace those sequences. topk-moe.cu explicitly uses
  width 64; fattn-vec.cuh uses the default width (32 here). Do not apply a 64-lane broadcast
  to two logically independent width-32 groups.
- Eight direct MMVQ expert-ID readers now reject negatives before weight/bias/scale reads.
  Compact/W39/W40/Q8 kernels already rejected invalid IDs. A shared strided output kernel
  clears only negative-ID rows, including dispatches that bypass the MMVQ wrapper.
- MMQ helpers already reserve a prefix for negative IDs because their lower-expert counts
  include negatives. Forward-map holes now read activation zero's valid source row; inverse
  negative entries get distinct prefix rows, preventing stale/OOB indices and scatter races.
  Active expert bounds/mappings and quantization layouts are retained.
  Destination-map scratch includes an extra rounded token-column range because generic
  Stream-K fixup reads a tile of IDs before rejecting empty expert columns; a negative-only
  suffix can put col_low at the very end of the compact map. Both pool and shared-scratch
  layouts now reserve and initialize that range.
- Added deterministic tests for Q4_K, IQ4_XS and Q8_0, broadcast and per-slot activations,
  T=1/3/129, alternating negative IDs (including INT32_MIN) and all-negative token rows.
  The T=129 cases use 128 experts to select MMQ on gfx90a rather than the host BLAS fallback.
- Costs introduced by correctness: one negative-row clearing launch per affected invocation,
  plus one single-wave mapping initialization on MMQ preparation. Positive IDs write no
  output in the clearing kernel; scratch-reused MMQ still clears inactive output rows.
  Launch overhead and the serial mapping scan at very large prefill must be measured by
  the parent. They are not included in the supplied +5-32% figures.
- Passed: host C++17 syntax-only compile of tests/test-backend-ops.cpp; CPU topology/numerical
  models across six DPP widths (every winning lane plus 18,000 random/exceptional cases);
  600 forward/inverse MMQ compaction-model cases across wave32/wave64.
- Still required by parent: HIP gfx90a compilation/ISA inspection, actual TBO runs with
  negative_ids=1, W39/W40/fused shared-expert served-shape runs, and performance measurement.
  CPU models validate algorithmic lane coverage and mappings, not device code generation,
  silicon hazard timing, or a full end-to-end GPU result.
