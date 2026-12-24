# AMD-UP-3 Library / runtime / compiler ownership scout (2026-12-24)

Offline. No network, no GPU execution, so **no live duplicate issue/PR search was done**; every duplicate check below is an open gate. Extends `docs/reports/amd-upstream/library-runtime-scout.md` (2026-12-08). Repo-home facts marked (B) are background knowledge, not verified today.

Local toolchain: ROCm 6.2.0-66, HIP 6.2.41133-dd7f95766, AMD clang 18.0.0git roc-6.2.0.

| Repo | Owns | Our touch point | Root-cause justified? |
|---|---|---|---|
| Composable Kernel | tiled GEMM/attention templates | none; candidates are hand-written HIP | No |
| hipBLASLt | GEMM algorithm selection | none; rocBLAS Tensile overrides (`dad79160d`) were rejected as version-specific | No |
| ROCm Systems (HIP runtime, ROCr, profiling) (B) | runtime | no runtime defect reproduced | No |
| Triton | AMD backend lowering | none | No |
| vLLM | serving, scheduling | none; no candidate is a serving mechanism | No |
| ZenDNN | EPYC CPU primitives | C1-C3 are ggml ops/block formats, not ZenDNN defects | No |
| AITER | fused operators, mainly gfx942/950 | questions-only issue A1; no selected operator | Not yet |

Verdict: G1-G3 and C1-C4 all belong in llama.cpp. No candidate traces to a defect in a library, runtime or compiler.

Rejected explicitly: speculative multi-repo ports (e.g. porting G1/G3 into CK, hipBLASLt or Triton "for coverage"). A library change needs a standalone reproduction on a current ROCm release plus a duplicate search; none exists.

Open gates: live duplicate searches per repo; pinned AITER SHA; ROCm >= 6.3 reproduction (host is 6.2.0).
