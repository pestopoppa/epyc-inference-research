# INF-88 caller audit

## Scope and implementation

Port of the float32 GCN/CDNA sequence from https://github.com/ggml-org/llama.cpp/pull/32867, restricted to gfx90a. Define GGML_HIP_NO_DPP_PREFIX_SUM at compile time for the shuffle baseline. This port uses update_dpp directly because the upstream helper changes a file outside this task's allowed scope. No ds_swizzle is needed by the merged GCN/CDNA sequence. Integer, float2 and half2 scans retain the shuffle path.

## Lane-boundary proof

For fully active wave64 lanes, let x[i] denote the original value and S(a,b) the inclusive sum from a through b. For shifts 1, 2, 4, 8, row_shr reads only within each 16-lane row. update_dpp uses old=0, row_mask=0xf, bank_mask=0xf and bound_ctrl=true; excluded or out-of-range sources add zero. Thus after four shifts lane i contains S(16*floor(i/16), i). The 0x142 row_bcast:15 with row_mask=0xa and bank_mask=0xf adds lane 15 to lanes 16..31 and lane 47 to lanes 48..63; rows 0 and 2 add zero. The 0x143 row_bcast:31 with row_mask=0xc adds the now complete lane 31 to lanes 32..63 only. The first broadcast cannot accidentally duplicate lower-row contributions in rows 0 and 2, nor the second in rows 0 and 1. For width 32 the second broadcast is omitted, so the two half-waves are independent.

| lane | after row shifts | after bcast 15 | after bcast 31 (width 64) |
| --- | --- | --- | --- |
| 0 | S(0,0) | S(0,0) | S(0,0) |
| 15 | S(0,15) | S(0,15) | S(0,15) |
| 16 | S(16,16) | S(0,16) | S(0,16) |
| 31 | S(16,31) | S(0,31) | S(0,31) |
| 32 | S(32,32) | S(32,32) | S(0,32) |
| 63 | S(48,63) | S(32,63) | S(0,63) |

A CPU symbolic-set simulation checked all 64 lanes for widths 32 and 64. The same set reasoning applies to exact integer addition, but int32 and uint32 actually use the original shuffle scan, not DPP. Float32 operations have the same mathematical terms but may round differently due to association. Hardware correctness and timing remain untested.

## Graph and CUDA caller audit

- This checkout has qwen4exp.cpp, not src/models/qwen4.cpp. qwen4exp trunk uses recurrent layers via build_recurrent_attn; qwen35.cpp and qwen35moe.cpp similarly build recurrent attention (qwen35 also has special replay/tree/Euler paths). Their MTP graphs are separate; no direct CUMSUM call appears in those model files.
- There is exactly one ggml_cumsum call site across src/models: delta-net-base.cpp:125 in build_delta_net_chunking. Each invocation of that builder emits one CUMSUM graph node. Normal recurrent paths reach it only for n_seq_tokens > 1 and fused_gdn_ch disabled; single-token autoregressive or fused GDN emits zero. Replay, snapshot/tree and other special branches can bypass it. Counts per graph depend on recurrent layers actually built and repeated Euler iterations; execution also depends on backend placement and graph execution. No measured per-token or per-request frequency is available.
- ggml-cuda has two scalar calls in cumsum.cu, executed once per tile per participating wave, plus one warp-0 scan per tile. The CUMSUM CUDA op currently dispatches F32; CUB-enabled paths can bypass this fallback. ggml-cuda.cu has support and dispatch cases, not additional scan callers.
- mmid.cu has two additional scalar scan call sites, both uint32 in compact MoE pair construction; they stay on shuffle, and conditional kernel dispatch and expert-loop lengths govern frequency. No vector overload call sites found. Sampler code has two additional ggml_cumsum graph call sites outside models; these are sampling configuration dependent.

## MI210 measurements to collect

| Shape | shuffle baseline (us) | DPP (us) | delta (%) | correctness |
| --- | --- | --- | --- | --- |
| [fill] | [fill] | [fill] | [fill] | [fill] |

Record ROCm/compiler versions, build flags, test-backend-ops -o CUMSUM command, repetitions and device conditions alongside the results. Neither GPU correctness nor performance has been measured here.
