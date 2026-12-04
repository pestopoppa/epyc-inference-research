# SiblingAttention on MI210 (intake-3450)

Source: origin/main:research/deep-dives/dec04-2026-morning-brief/wave1c-fa4amd-llmasm-sibling-dovetail.md,
SiblingAttention audit of arXiv:2612.05716, sections 4-6 and W1C-06.
This is a feasibility note based on that supplied audit, not a local paper replication or benchmark.

MI210 gfx90a has 104 CUs, 64 GB HBM2e, wave64 execution and 64 KiB LDS per CU.
The proposal is to overlap compute-heavy MFMA prefill with bandwidth-heavy VALU decode
using dedicated wave64 roles inside one workgroup. Hopper speedups do not establish
AMD gains: MFMA and VALU share issue resources, register ports, LDS and HBM bandwidth.
There is no direct replacement for Hopper TMA, WGMMA or setmaxnreg redistribution.

Start with FP16/BF16 operands, FP32 accumulation and static role allocations.
Measure emitted VGPR/AGPR usage, scratch spills and resident waves; role branches can
still impose a common register residency ceiling. Use explicit coalesced loads,
waitcnt and role-safe synchronization. No workgroup-wide barrier may depend on a
role that can independently exit. Transfer prefill waves to decode only at a safe
tile boundary, with an explicit queue and request/workspace ownership protocol.

An illustrative D128 budget is 16 KiB for prefill K32/V32, 8 KiB for Q32,
and 16 KiB for decode K/V: 40 KiB before padding, barriers and reduction scratch.
Double-buffering prefill K/V raises this to 56 KiB before scratch. The combined
allocation must fit 64 KiB; the paper's packed FP16 accumulator savings are not
assumed for gfx90a. Start small and stop if spills or LDS reduce useful residency.

Pursue only when serving traces show concurrent prefill and decode with enough
work to amortize queueing, and tuned separate kernels leave complementary resources
idle. First compare separate tuned launches, split-CU scheduling and the mixed
workgroup at equal precision and work. Sweep the prefill/decode mix, context length,
head dimension and GQA. Record Tmixed against Tprefill + Tdecode and
max(Tprefill, Tdecode), HBM traffic, occupancy, P95 TTFT and TPOT.
Validate masks, sinks, empty rows, request isolation and graph replay before timing.
Stop on synchronization/resource failures or no measurable overlap. Do not silently
lower precision to make the mixed kernel fit. Pure decode or saturated prefill is
not a reason to add this kernel. No mixed kernel or GPU measurement was performed.
