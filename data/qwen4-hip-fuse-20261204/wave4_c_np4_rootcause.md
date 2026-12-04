# Wave 4C: CPU proof of scheduler fragmentation

Base: e2a55dea89a85d26995a8eeb2ce05a176ba75331 (HEAD). The worktree remains unchanged.

## Result

The CPU harness reproduces zero HC and zero GDN fusion after real ggml scheduler splitting. The first blocker is outside the four files permitted for the requested patch: `ggml/src/ggml-cuda/ggml-cuda.cu:7612` requires unary inputs to satisfy `ggml_is_contiguous`. Merged projection slices fail this requirement when T*B > 1. Changing only planner predicates cannot put CPU-assigned nodes back into the GPU split.

No implementation diff is issued. In particular, no gfx90a compilation, bit-exact device parity, or git apply validation of a candidate patch is claimed. A four-file patch presented as fixing this would leave the demonstrated scheduling barrier in place.

## Harness and reproducibility

- `test_match.cpp`: real ggml graph constructors for merged HC down/inject, HC combine, merged QKV/Z, merged beta/alpha, convolution rollback CPYs (including CONT), recurrent gathers, state-tail CPY, and sigmoid-gated normalization.
- `mock_scheduler.h`: CPU-only mock HIP/CPU devices passed to the actual `ggml_backend_sched_split_graph` in libggml-base. The mock HIP unary support decision copies the production contiguous-input rule. Other operations are admitted to isolate that rule. Leaves are assigned to mock HIP. Mock devices never execute a kernel.
- `baseline/`: original planner headers with return-false tracing; `#line` preserves original source line numbers.
- `clean/`: byte-for-byte copies of the original planner headers, without instrumentation.
- `reproduce.py`: builds both variants, links only `build-hip/bin/libggml-base.so` plus system runtime libraries, and runs all CPU proofs. Each subprocess uses `nice -n 19 taskset -c 16-19`; compiler temporary files and all explicit outputs go into this directory.
- Run: `nice -n 19 taskset -c 16-19 python3 -B /mnt/raid0/llm/tmp/s1-q4-fuse/wave4_c/reproduce.py`.
- `source_sha256.json` records the source bytes investigated.

The fixture uses E=2048, HC=4, R=256, S_v=128, H_k=4, H_v=8. These are explicit synthetic geometry parameters, not a loaded GGUF or a server graph dump. The builders follow the source operations and stride formulas, including the nested Z view. T=2/3/4 uses K=4 rollback slots, decode/np=4 uses K=1. Zero and one extra recurrent gather rows are covered; empty state-zero views are included. K=1 state output uses the actual 4D view and 2D cache destination; K>1 uses 3D snapshot views. Tree verify is a separate negative case.

## Measured CPU results

With GGML_USE_HIP defined for the header-only environment helper and default Wave 3B enabled:

| T | B | Whole graph: HC mix/combine/GDN | Real scheduler, current unary rule | Scheduler, hypothetical strided unary support |
|---|---|---|---|---|
| 1 | 1 | 1/1/1 | 1 split, 1/1/1 | 1 split, 1/1/1 |
| 2 | 1 | 1/1/1 | 9 splits, 0/0/0 | 1 split, 1/1/1 |
| 3 | 1 | 1/1/1 | 9 splits, 0/0/0 | 1 split, 1/1/1 |
| 4 | 1 | 1/1/1 | 9 splits, 0/0/0 | 1 split, 1/1/1 |
| 1 | 4 | 1/1/1 | 9 splits, 0/0/0 | 1 split, 1/1/1 |

Whole-graph address checks also retain every anchor with n_unsafe=0. The buffers are allocated by the synthetic ggml context; this does not establish safety for an actual server gallocr layout.

See `baseline.log`, `baseline_scheduler.log`, `clean.log`, and `clean_scheduler.log`. Both clean and instrumented variants pass the regression suite. The scheduler suite expects the current batched failure and verifies that changing only the mock capability decision restores pattern matching. That hypothetical capability is not an implemented or tested HIP fallback.

## Exact failing predicates

The traces in `baseline_scheduler.log` preserve source line numbers at e2a55dea8:

1. HC MIX: `qwen4-hc-fuse-plan.h:160`, the SILU producer check `!is_unary(silu, GGML_UNARY_OP_SILU) || !inner1(c, silu) || !f32c(silu)`. A cross-backend copy replaces the CPU-computed SiLU dependency. It is no longer the required unary producer in the HIP split.
2. HC COMBINE: `qwen4-hc-fuse-plan.h:113`, `inner_n` rejects a required node outside the split, reached from `qwen4-hc-fuse-plan.h:266` (REPEAT input eligibility). Additionally, the public HC plan builder at line 470 requires a MEAN_D1 in the split, so isolated combine splits cannot be planned at all.
3. GDN: `gdn-sublayer-plan.h:222`, epilogue eligibility `!nw || !sl || !inner_uses(c, nw, 1) || !inner_uses(c, sl, 1)`. The sigmoid on strided merged Z is computed across a CPU boundary, destroying the required epilogue structure.
4. Independent tree verify guard: `gdn-sublayer-plan.h:299` rejects `gdn->src[6] != nullptr || ggml_get_op_params_i32(gdn, 1) != 0`. `baseline_tree.log` proves this with ggml_gated_delta_net_tree at T=3/B=1/K=3. The test expects this rejection and exits successfully. Removing this guard without implementing parent-aware recurrence would be unsafe.

The failures are not caused by SiLU output retaining the input strides: `ggml_unary` calls `ggml_dup_tensor`, producing a contiguous output. The input is what fails backend eligibility.

## Layout witness

At T=3/B=1:

- HC lo: ne=[256,3,1,1], nb=[4,1040,3120,3120], non-contiguous; the 1040-byte row contains 256 lo plus four inject floats.
- HC SiLU output: nb=[4,1024,3072,3072], contiguous.
- Z: ne=[128,8,3,1], nb=[4,512,12288,36864], non-contiguous.
- alpha: ne=[8,3,1,1], nb=[4,64,192,192], non-contiguous.
- beta: ne=[1,8,3,1], nb=[4,4,64,192], non-contiguous.

At T=1/B=4, total HC token count is four; merged lo, inject, beta, and Z inputs are again non-contiguous. At T=B=1 the unused-dimension strides do not make those views non-contiguous, so unary placement remains on HIP.

The merged layouts originate in `src/models/qwen4exp.cpp:306-308`, `:719-722`, `:1242-1245`, and `:1369-1372`. Recurrent GET_ROWS and CPY geometry is admitted by the whole-graph planners for both batch cases. B>1 correctly disables only read-side GET_ROWS elision, not GDN fusion itself. No gather-elision guard was weakened.

## Minimum next implementation scope

The user's requirement to touch ONLY qwen4-hc-fuse-plan.h, qwen4-hc-fuse.cu, gdn-sublayer-plan.h, and gdn-sublayer.cu conflicts with the demonstrated scheduler barrier.

A safe candidate needs permission to also change:

- `ggml/src/ggml-cuda/ggml-cuda.cu`: admit the specific strided F32 SiLU/sigmoid operations under GGML_HIP_Q4_WAVE4C (default on), with matching fallback support.
- `ggml/src/ggml-cuda/unary.cu`: implement a strided fallback using the existing scalar unary operation functions. Its current contiguous assertion is at line 150; simply widening supports_op would hit this assertion when fusion falls back.

Tree MTP additionally needs parent-aware GDN execution or a proven chain-only eligibility contract; a gate-only relaxation is insufficient. Real HIP numerical/state-cache parity, gfx90a compilation, and patch application checks follow implementation. CPU pattern matching cannot certify bit-exact GPU arithmetic.

The synthetic evidence is consistent with the reported kernel-count pattern, including the separate unmerged HC path surviving. It does not prove which environment settings, graph variants, or allocation addresses were present in the supplied rocprof runs.
