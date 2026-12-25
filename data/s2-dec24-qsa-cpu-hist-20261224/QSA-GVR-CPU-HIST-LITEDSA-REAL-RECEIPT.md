# QSA-GVR-SELF-SAMPLE-TOPK-1 CPU leg receipt (2026-12-24)

Verdict: **DROP** the CPU AVX-512 256-bin histogram Top-K for ops.cpp. **GO** to evaluate LiteDSA KV-union gather.

## Caveats (read first)
- The `ctx32k` and `ctx256k` score dumps are bit-identical (sha12 match per case). Both contain only prefill-chunk score tensors with N=4096..18432 (2048 query rows), not true N=32K/256K rows. Rows are causally masked with -inf and contain heavy ties.
- So the "32K" and "256K" legs here are really N<=18432. A real 32K/256K decode-row capture is still needed.
- LiteDSA sets use stable lowest-index tie-break (set-level replay), not the legacy heap tie order.

## (a) Top-K, K=2048, Zen 5 cores 28-31, -O3 -march=native, best of 5, 64 rows/case
- Parity vs legacy `ggml_topk_exact_row` (ordered output, memcmp): 0 mismatches for both the in-tree radix11 and the new hist256, on all 12 cases. Set mismatches: 0. Fallbacks: 0.
- Speed (us/row, legacy -> hist256 speedup): N=4096 ~116-120 us, 0.97-0.99x; N=10240 ~204-233 us, 0.96-0.97x; N=18432 ~274-297 us, 0.94-0.96x.
- The in-tree radix11 prefill path is ~0.98-0.996x of legacy (no gain on these rows).
- Per-case numbers: JSON receipt. Gate was >=5% latency reduction; hist256 is 1-6% slower.

## (b) LiteDSA 16-query union (16 consecutive rows, last 256 rows of each dump)
|U16|/2048: 1.67-1.72x at N=4096, 2.58-2.67x at N=10240, 3.18-3.32x at N=18432.
Dedup factor (16*2048/|U16|): 9.6/9.3x, 6.2/6.0x, 5.0/4.8x. Unique-row KV DRAM read reduction vs independent gather: 79-90%.
Union grows with N; extrapolation to 32K/256K is not validated.
