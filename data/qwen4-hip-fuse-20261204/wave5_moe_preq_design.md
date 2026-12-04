# Wave 5: decode MoE output prequantization

Baseline: e2a55dea89a85d26995a8eeb2ce05a176ba75331 (e2a55dea8).
The repository remained read only. The diff changes only mmq-q8-m1.cu and
mmq-q8-m1.cuh. No application link, GPU execution, git staging, commit or
push was performed. All artifacts are in this directory.

## Existing ownership

q8_moe_m1_w64_preq<1,true,AUX> uses 64 threads per CTA. grid.x is N=512,
grid.y is eight selected slots and grid.z is token count. One CTA computes
ONE output row; only lane 63 stores the F32 SwiGLU product. A Q8 block of
32 output rows therefore spans 32 CTAs. Expert identity comes from ids;
output and activation indexing use selected slots, so repeated expert IDs
still have disjoint slot outputs.

The producer input aq/ad from ensure remains live until every producer CTA
finishes. For K=2048, nblk=nblk_pad=64. Broadcast input needs 2304 packed
bytes; non-broadcast one-token/eight-slot input needs 18432 packed bytes.

q8_moe_m1_hw16_w64_preq receives pointers returned by ensure; it does not
inspect a host cache itself. Its vector index is tok*n_used+slot for the
non-broadcast down input. K=512 has nblk=16 but nblk_pad=32. Each expert
has 16 real blocks plus 16 zero tail blocks.

The profiler (256,8) geometry corresponds to 256 launched x threads and
eight vectors: source launch grid=(1,8,1), block=(256,1,1).

## Separate cache region and liveness

GGML_HIP_Q8_MOE_PREQ_EMIT defaults ON on HIP. Setting it to 0 in a fresh
process restores the original allocation size, slot selection and emission
behavior. Existing prequant enable, stream-0, CDNA2, fusion and W64 checks
still apply. No new context fields, global map or allocation owner is added.

| Region | Byte interval | Purpose |
| --- | --- | --- |
| Slot 0 | [0,131072) | Existing activation cache |
| Slot 1 | [131072,262144) | Eight-vector K=512 activation cache |
| Counters | [262144,262656) | 128 unsigned completion counters |

ensure selects slot 1 deterministically only for gate ON, nblk==16 and
n_vecs==8. Other shapes retain slot 0. Existing claim only admits nblk
divisible by 32, so its outputs remain in slot 0. Both ensure miss launches
and hit returns use the same offset rule; capacity remains 128 KiB/slot.
Consumers use ensure-returned pointers, not the backing allocation directly.

The target producer reads slot 0 while writing slot 1. Its input pointers
are captured before output metadata changes. Slot 1 contains 8192 aq bytes
followed by 1024 ad bytes, including all padding. Counters are outside both
slots. These live ranges cannot alias. The down kernel reads slot 1 after
producer completion on the same stream. A later kernel can reuse a slot
after all earlier kernels finish.

All three allocation paths initialize only the counters once, with
cudaMemsetAsync on the context stream. Allocation remains prohibited during
capture; prepare normally allocates beforehand. The existing destructor
frees this single allocation. Enabled size is 262656 bytes, an increase of
131584 bytes/context. Initialization is not repeated per layer, token or
replay and adds no steady-state clear/copy/fixup kernel.

## Completion and publication proof

Emission is limited to fused one-token, eight-slot K=2048,N=512 producers
with aligned F32 output and aligned, non-overlapping slot strides. Existing
dispatch checks enforce F32 type, unit element stride, dimensions and
representable strides. Other geometries retain incumbent behavior. No batch
extension is attempted.

For row r in slot s, counter index is s*16+(r>>5). Exactly 32 CTAs arrive.
Lane 63 stores the unchanged F32 expression, fences, then increments with
agent-scope ACQ_REL semantics. The RMW chain transitively publishes all 32
stores to ticket 31. The last CTA broadcasts its decision to its wave,
reloads stored values with agent-scope acquire loads, emits the real block
and zeros the paired padding block. No CTA spins or waits for another CTA,
so unscheduled CTAs cannot cause a grid deadlock.

The last arrival resets its counter to zero. There are no later arrivals
for that counter in this launch. Subsequent stream-ordered launches and
replays begin after the entire producer finishes, so reset cannot race the
next generation. Existing serialized context/stream-0 execution is required;
concurrent graph replay on one context remains outside that contract.

Valid expert IDs are required, as in the original MoE arithmetic. Invalid
IDs make all CTAs for a slot return before arrival and leave the original
F32 output unwritten too. This patch does not define numerical behavior for
invalid IDs; such a slot does not leave a partially incremented counter.

Metadata is published only after successful producer launch:
source=dst, nblk=16, nblk_pad=32, nvec=8, stride=dst.nb[1], current stream
and graph epoch. Overlap span is 7*dst.nb[1]+2048. A matching down ensure
hits without launching prequant. Source, shape, stride, epoch or stream
mismatches preserve existing miss/fallback behavior.

The fused producer is reached from ggml_cuda_try_fuse via mmvq.cu with
non-null fusion arguments. Existing fused-node handling in ggml-cuda.cu
preserves newly published cache metadata when the source pointer changes.
The generic unfused forward invalidation is not used for this producer.

## Exact quantization contract

The standalone q8_prequant_vecs_f32 arithmetic was moved verbatim into
q8_moe_preq_quantize and both paths call it. F32 reductions, lane ownership
and the SwiGLU expression are unchanged. Emission reloads the actual stored
F32 values. Each eight-lane group receives the same eight float4 values as
the standalone kernel, with identical intra-float4 and DPP max topology.
Only lanes 0..7 store, giving one writer per word and scale.

The helper preserves amax*(1/127), 127/amax, finite/positive guards,
rintf ties-to-even and little-endian four-byte packing, including zero,
underflow and non-finite scale handling. Each real block also zeros qb+16,
covering every tail block. The representation is int32 aq plus F32 ad,
matching the original prequant kernel, rather than a new half-scale layout.
Source identity and shared arithmetic establish intended byte parity;
actual GPU byte parity still requires device execution.

## Exact launch accounting and performance limits

The Wave 4B trace has 2520 targeted decode prequant launches over 63
evaluations: exactly 40/token. For matching producers and hits,
gate/up -> standalone prequant -> down becomes gate/up-with-emission -> down.
Saving is exactly one launch/sequence: 40/token, 2520 over that trace.
Producer and down launch counts stay unchanged. The 914-launch/token
reference would become 874 if every other dispatch stayed identical.
The same shape route applies to both named Qwen4 and Qwen3.6 workloads;
no second-model trace or throughput was measured here.

Removed kernels account for 0.181316714 device ms/token, or 4.53291785
us/sequence. This is gross attribution, not measured net wall saving.
Net device saving is 40*(q_us - incremental_producer_us)/1000 ms/token
under matched conditions. Break-even needs incremental producer cost below
4.53291785 us/sequence using that trace as a proxy.

Each producer adds 4096 fence/atomic arrivals and 128 quantizing last
arrivals; 40 layers add 163840 arrivals and 5120 completed Q8 blocks/token.
Contention, duplicated wave loads, VGPR pressure, occupancy and cache effects
can erase the savings or cause regression. Even zero emission cost transfers
the supplied 98.03 t/s reference only to about 99.804 t/s under the serial
transfer assumption. No 105 t/s claim follows from eliminating these kernels.

## Verification and remaining device work

- Complete staged translation unit compiled at O3 for --offload-arch=gfx90a.
  compile.command.json records the pinned command; compile.log and
  mmq-q8-m1.cu.o are here. The staged header is included by that build.
- verify.py checks literal identity of original quantization arithmetic.
  Its C++ test compiles the actual extracted ensure with host allocation,
  capture and launch mocks. It checks slot offsets, zero initialization,
  producer-publication hits, padding size, strides, epoch/stream misses,
  capacity rejection, capture fallback and gate-off pointer selection.
- Host ownership modeling checks 256 randomized replay schedules,
  1048576 row arrivals and 32768 completed blocks. Every real and padded
  packed word has one owner and every counter rearms to zero.
- git apply --check passes against the clean worktree at e2a55dea8.
  baseline_sha256.json records unchanged source bytes.

These are compilation, source and host-model checks, not hardware race,
logits, KLD or throughput certification. In an isolated runtime build,
compare gate 0/1 on identical deterministic inputs, all aq/ad bytes and F32
producer outputs, including zero/underflow/non-finite fixtures. Then check
repeated graph capture/replay, both models, other shapes falling back,
logits/KLD and ABBA end-to-end decode timing. Count actual prequant launches
and include producer time. No GPU workloads were started by this task.
