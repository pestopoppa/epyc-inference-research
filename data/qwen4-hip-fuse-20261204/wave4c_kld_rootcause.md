# Wave 4C KLD investigation

**Status: incomplete. The requested all-on KLD = -0.000000 and preserved-speedup gate has NOT been met.**
The staged `wave4_c_kld_fix.diff` is an experimental arithmetic-compatibility candidate, not a validated final fix.
It must not be represented as fixing the reported 20-chunk KLD. The repository was not edited.

## What was established

The first differing executed tensor in the per-operation four-token probe is **`node_9`, graph index 9, GGML_OP_UNARY / GGML_UNARY_OP_SILU**. Its input is the HC down/inject projection slice created at `src/models/qwen4exp.cpp:306`; the SiLU is created at line 311. The new GPU evaluation occurs at `ggml/src/ggml-cuda/unary.cu:159`. The CPU reference uses `ggml_vec_silu_f32` (`ggml/src/ggml-cpu/vec.cpp:503`) and the AVX-512 exp polynomial at `ggml/src/ggml-cpu/vec.h:1255`. HIP uses `expf` through `ggml/src/ggml-cuda/unary.cuh:100`.

For the identical input at logical element 1:

```
x             = -18.294292449951172    F32 bits 0xc1925ab6
CPU SiLU(x)   = -2.075894798281297e-7  F32 bits 0xb45ee5c3
HIP SiLU(x)   = -2.075894940389844e-7  F32 bits 0xb45ee5c4
```

This is an arithmetic difference, before any consumer can corrupt the result. Across the complete tensor, max absolute error is 5.960464477539063e-8. Importantly, this first SiLU discrepancy does **not** change its following layer-0 HC matmul in this fixture; later beta and Z sigmoid discrepancies propagate into the recurrent path. Therefore, the first unequal bit alone is not proof of the complete corpus KLD's root cause.

`off.tsv`, `on.tsv`, `compare.txt`, and the corresponding binary directories preserve the original measurements. Tokens for these initial probes were the explicit IDs `[1,2,3,4]`, not corpus text.

## All strided unary nodes in the actual T=4 model graph

A metadata-only load of the real Qwen4-35B-A3B-Q8_0 GGUF, with no weight allocation and no inference, intercepted the completed graph before scheduling. It contains **5,815 nodes and 219 unary nodes whose inputs are non-contiguous**. This is not a synthetic shape fixture.

`unary_inventory.tsv` enumerates all 219 nodes, tensor names, graph indices, dimensions, byte strides, and every immediate consumer. `graph_inventory.tsv` records all graph nodes, source indices, view roots, and view offsets, enabling traversal of every downstream path.

| Count | Unary | Input ne | Input nb, bytes | Immediate consumer |
| --- | --- | --- | --- | --- |
| 80 | SILU | 256,4,1,1 | 4,1040,4160,4160 | MUL_MAT: HC up projection |
| 30 | SIGMOID | 1,32,4,1 | 4,4,256,1024 | GATED_DELTA_NET: beta |
| 30 | SIGMOID | 128,32,4,1 | 4,512,49152,196608 | MUL: gated normalization |
| 79 | SIGMOID | 4,4,1,1 | 4,1040,4160,4160 | SCALE: HC injection |

The last attention injection passes through GET_ROWS before its sigmoid, so its input is contiguous and it is excluded from this table.

## Addressing and consumer audit

For flat output index `i`, write

```
i = i0 + ne0*(i1 + ne1*(i2 + ne2*i3)).
```

The strided kernel uses `row=i/ne0`, and computes

```
(i%ne0)*4 + (row%ne1)*nb1 + ((row/ne1)%ne2)*nb2 + (row/(ne1*ne2))*nb3
= i0*4 + i1*nb1 + i2*nb2 + i3*nb3.
```

Thus its offset is exactly the F32 logical address. In particular:

- HC SiLU skips the four injection values between 256-element rows: row stride 1040, not 1024.
- Beta skips the alpha half of each merged 64-value projection: token stride 256, not 128.
- Z skips the QKV portion of the merged projection: token stride 49152, not 16384; the initial view offset already accounts for the first 8192 QKV values.
- HC injection starts at projection byte offset 1024 and retains token stride 1040.

The standalone unary destination is contiguous. Following views use that destination's layout; they do not inherit the input's gaps.

`ggml/src/ggml-alloc.c:658` requires identical layouts before reusing a parent's buffer. A packed unary destination therefore cannot directly reuse its gapped input view under that rule. The additional view-root reference checks are at lines 665-675.

The scheduler's `ggml_dup_tensor_layout` (`ggml/src/ggml-backend.cpp:745`, used at line 1387) preserves strides. A CPU split does not generally turn its copied input into a packed tensor. Both observed CPU copies of beta and Z retained their original gaps.

`ggml_cuda_op_unary_mul` and its matcher require `ggml_is_contiguous_1`. For beta and Z, the token gap is in dimension 2, so the predicate rejects those layouts at T=4. The HC SiLU has a row gap but its consumer is MUL_MAT, not MUL. Injection's next operator is SCALE. A false `contiguous_1` acceptance was not demonstrated for these four classes.

The binary broadcast implementation accepts explicit source strides. The SSM convolution consumes the separate concatenated QKV/history tensor, not a unary input that silently becomes packed. No incorrect standalone offset or direct gallocr reuse was established in the inspected paths. This does not certify every fused path or every full-model placement.

## Causal intervention and quantization proof

With Q4 HC and generic HC fusion disabled, the original strided kernel's relative RMS discrepancy at layer outputs grows as follows for `[1,2,3,4]`:

```
layer 0: 1.24319e-7
layer 1: 4.76040e-6
layer 2: 1.62839e-3
layer 7: 3.10871e-2
```

A control probe stops at the same strided unary boundaries in both runs. Replacing only those outputs by evaluations of the actual CPU backend makes **all eight layer outputs bit-identical**. The unreplaced control still reaches 3.12018e-2 relative RMS at layer 7. See `unary7*`, `restored7*`, and `parity_summary.json`. This demonstrates a sufficient arithmetic mechanism for that isolated divergence; it is stronger evidence than blaming strides from the final KLD alone.

Activation quantization makes small differences discontinuous. `ggml/src/ggml-cuda/quantize.cu:122` computes `d=amax/127`; line 123 computes `q=roundf(x/d)`. For actual recorded layer-2 HC inputs:

```
logical index 820:
x0 = -1.938517451286316, d0 = 0.025675974786281586
x1 = -1.9385772943496704, d1 = 0.02567620575428009
F32(x0/d0) = -75.49927520751953 -> q0 = -75
F32(x1/d1) = -75.50092315673828 -> q1 = -76
```

A continuous perturbation has become a full quantization-step change. Five such integer changes were found in this input. Their exact values are in `quantization_discontinuity.json`. For a dot product, a changed activation quant contributes approximately `weight_scale * activation_scale * weight_quant * delta_activation_quant`, rather than the original tiny unary rounding error. Subsequent normalization, gates, and expert routing can amplify it further. This explains why disabling individual named fusions can leave substantial divergence; it does not calculate the reported full-model KL value.

## Fusions introduce additional arithmetic differences

With production fusion enabled, the first materialized HC mix output `hc_mixed-0` at T=4 differs by up to 0.21784019470214844. Q4 HC is newly eligible when the CPU split disappears. Its Q8 arithmetic contract explicitly differs from stock MMVQ: `ggml/src/ggml-cuda/qwen4-hc-fuse.cuh:14` documents FP32 activations against dequantized weights instead of quantized Q8_1 activations. Replacing the standalone unary kernel cannot fix a node elided by this fusion.

GDN sublayer fusion similarly evaluates its own beta and Z sigmoids: `gdn-sublayer.cu:290`, `:644`, `:669`, and `:748`. HC combine evaluates its own injection sigmoid at `qwen4-hc-fuse.cu:558`. **The HC max-T limit constrains mix, not ordinary combine: combine was observed running at T=512.** The Wave 2B combined kernel has another injection sigmoid at `qwen4-wave2b.cuh:55`.

Experimental GDN and HC-combine variants are retained in this output directory, but were excluded from the final diff because they did not close the parity gate. Correcting two sigmoid calls inside GDN was insufficient to establish equality of the whole fused computation.

## Candidate diff and validation limits

`wave4_c_kld_fix.diff` changes only `unary.cu` and `unary.cuh`, relative to the CURRENT working-tree bytes, retaining Wave 4C's scheduler support and strided addressing. It substitutes CPU-reference arithmetic for strided SiLU and sigmoid on this host. The SiLU follows the existing AVX-512 polynomial. Sigmoid follows this system's scalar libm expf range reduction and polynomial; simply using FP64 exp and casting was insufficient because libm expf itself differs by one F32 ULP at some inputs. The constants and resolved implementation offset are recorded in `libm_expf_constants.json`.

This is host-specific diagnostic code: it assumes the measured AVX-512 SiLU reference and default `GGML_VEC_SIGMOID=0`. It is not a portable numerical contract for every CPU/libm or every possible SiLU row length.

The candidate compiled for gfx90a and linked outside the worktree. The final candidate gives bit-identical layer outputs 0-7 at T=4 with fusion disabled (`final_verified4*`, `final_verification.json`). All six recorded strided unary outputs also matched on the real first 512 corpus tokens (`corpus_unary0*`), but later layer output still differed. Therefore matching standalone unary values is **insufficient to certify the requested full fix**.

The first 512 corpus tokens were read directly from the supplied baseline file `/mnt/raid0/llm/tmp/s1-queue/out/kld/q4_q8_run1.kld` into `corpus512.tokens`; no baseline was rewritten. `corpus_aa7*` runs the original strided=0 baseline twice. Its eight layer outputs are bit-identical. The candidate with production fusion still diverges (`corpus_bulk7*`, `corpus_ddiv7*`). An additional per-operation bulk trace found a later first discrepancy at `shared_expert_gate-0` / MUL_MAT, max 2.9802322387695312e-8, despite the captured strided unary results matching; see `bulk_ffn0_compare.log`. Its precise remaining dispatch/arithmetic cause was not closed.

Each inference process was pinned to HIP device 0, NUMA node 0, CPUs 0-15, at nice 19, with a 4.8-second kill watchdog. Successful partial-model runs took about 1-3 seconds. CPU-only compilation, linking, comparison, and staging used nice 19 and CPUs 16-23. Only layers 0-7 were placed on the GPU for the executing probes; other weights were mapped on the host. This changes full-model placement and limits extrapolation.

Two full-model GPU-loading attempts hit the watchdog before evaluation. No full-model logits KL, 20-chunk KLD, end-to-end speed benchmark, or restored 112.08 t/s result is claimed.

## Handoff

- The exact first unary difference, complete T=4 inventory, counterfactual CPU-output intervention, and concrete quantization-step example are reproducible evidence.
- The complete root cause of the reported corpus KLD remains unclosed; standalone CPU/HIP unary arithmetic is a demonstrated contributor, not a sufficient final diagnosis.
- The staged diff is reviewable and checked for applicability, but is **not ready to apply as the requested all-on fix**.
- Remaining work is to resolve the production fusion/dispatch arithmetic differences and run full-model KLD plus throughput validation in an execution window that accommodates model loading.
- No stash, commit, push, repository source edit, or baseline-file edit was performed.
