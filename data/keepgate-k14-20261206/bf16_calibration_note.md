# bf16_reduct_order: MI210 calibration (3 clean failures, 2026-12-06)

## Root cause: the GEMM output is stored as BF16
- In `ggml_cuda_mul_mat_cublas_impl`, `prefer_f32_output` is false for BF16 compute on CDNA. rocBLAS writes a BF16 temporary, which is then widened to F32.
- The three failing shapes (n=128, n=512, n=9 bs=[3,1]) are the ones that missed the F32-output kernels. n=1 and n=9 passed, consistent with MMVF/MMF. The route is inferred from the dispatch code; the log was not route-traced.
- err = 4*2^-126 is half a BF16 ulp for values in [2^10, 2^11)*2^-126. oracle = 0.00284301 matches 4/1407, a worst-case BF16 rounding (bound 2^-8 = 0.0039).
- It is not FTZ (all inputs, products and sums are >= 2^-126), not reduction order (integer sums < 2^24 are exact in F32), and not F32-to-BF16 rounding of b (values 1..7 are exact).
- The old canary's assumption, that the output is the exact F32 sum on every route, was wrong.

## Fix
- Legal outputs: exact F32, or nearest-BF16 of exact. One form for the whole tensor, tolerance 0.
- No ties: a is odd except at l=0 and b is in {1,3,5,7}, so every sum is odd. The rounding tie rule therefore cannot matter.
- Input data changed (a, b as above), so the old MI210 numbers do not carry over to the new inputs.
- eps = 2^-7 is rejected from either form (oracle = 0.0078125), because BF16 rounding moves a value by less than 2^-8.

## Verification
- CPU self-test: 91/91 clean; zeros, constant, eps, swap 91/91 caught; race 17/17; redzone 9/9.
- CPU only produces the exact-F32 form. The BF16 form was checked by an offline Python replica of the inputs and oracle (0 ties; clean = 0; eps = 0.0078125).
- Not yet run on MI210.
