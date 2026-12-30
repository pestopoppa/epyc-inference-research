# DS41F offline lookahead and prefill split

**M2 unverified.** Only the M=16 and M=24 Markov cache proxies clear 75%. No recall score clears 75%. RT10R is 1017, like RT10. Four windows (two code, two prose), each 512 prefill + 32 decode. IDs and row metadata only. No router inputs, norms or logits. The staged 1214 dump is absent and its five nonadjacent HC means would lack paired router labels. No true LES or 200-window result.

1214 shard 1 metadata confirms 40 layers, 384 experts, top 6, hidden 5120, FF 2304. No gate_inp tensors in shards 1–2. No model payload used.

Train on both domains at the opposite window index, including prefill. Sum conditional next-layer expert frequencies over current IDs, with target marginals for unseen IDs. Score 29,952 adjacent-layer selections. Cache starts empty per window with 57 slots/layer. LFU breaks ties by age. Prefetch into LRU in reverse rank order before probing, assuming timely arrival. Layer 0 demand only. All 30,720 decode selections count.

LRU 61.3574%, LFU 61.3607%.

| M | Recall of six | Cache hit | Prefetch fills |
|---:|---:|---:|---:|
| 6 | 36.6687% | 69.4368% | 4341 |
| 8 | 42.7851% | 71.4258% | 6156 |
| 12 | 51.2053% | 73.8770% | 10009 |
| 16 | 57.2583% | 75.3483% | 14520 |
| 24 | 64.9472% | 77.5098% | 26519 |

## Prefill service model

Mean over 40 layers and four real prefix windows. Simulation uses two training folds, sampling eight without replacement from 256 most frequent experts (+0.5 smoothing). Hot set is the top 15% rounded down. Assume grouped weight reuse throughout. The group field separately tracks planner eligibility. Times are modeled µs per layer.

FP32 gather reads and writes each route. Join reads routes and writes tokens. Add both to the maximum of CPU, GPU plus 5 µs launch and round trip, shared DDR and PCIe floors. One vector each way per token if GPU active. Legacy layer_us prices unique experts without batch scaling.

| Tokens | Real unique | Real µs | Sim unique | Sim µs |
|---:|---:|---:|---:|---:|
| 1 | 6.00 | 386.11 | 8.00 | 257.92 |
| 2 | 10.67 | 663.02 | 14.98 | 514.71 |
| 4 | 18.47 | 1106.21 | 27.00 | 998.42 |
| 8 | 30.73 | 1794.63 | 46.44 | 1912.83 |
| 16 | 50.19 | 2758.15 | 74.40 | 3518.20 |
| 32 | 75.80 | 4306.11 | 110.91 | 6113.77 |
| 64 | 106.06 | 6358.88 | 153.54 | 9801.70 |
| 128 | 143.01 | 9278.21 | 195.51 | 14309.95 |
| 256 | 187.43 | 13346.38 | 226.21 | 18928.55 |
| 512 | 233.56 | 18822.95 | 244.65 | 23622.33 |

## SiLU boundary stress

Gaussian x at measured HC tap RMS; SiLU(Q8_0(x)) vs SiLU(x), absmax/127 per 32, nearest even, stored FP16 scale. Compare clipped INT8 codes on reference output grid; near = within 0.05 of half-integer.

2,560 synthetic tokens at 40 measured scales. Token RMS-relative p99 0.576974%, worst 0.596876%, max absolute 14.2651. Near-grid crossings 135449/398311 (34.0058% conditional, 2.2964% overall). All code flips 11.7297%.

## Node 1 AVX-512 VNNI row benchmark

N=1..64, 31 alternating pairs, ns [direct q1 median q3, once q1 median q3]. Warm prime or CLFLUSHOPT weights, scratch, vectors and sums. Precomputed activation sums, unit activation scale. Numeric equality checked.

Requested 7168 × 2048 proxy, both row directions. Synthetic packed weights. Direct expands per dot, reuse writes a decoded row once per call. N* is the first median win sustained through 64. Timing noise can move a crossing. No end-to-end inference claim.

| Format, K, state | First win | N* |
|---|---:|---:|---:|
| MXFP4_7168_warm | 3 | 3 |
| MXFP4_7168_cold | 43 | None |
| MXFP4_2048_warm | 4 | 4 |
| MXFP4_2048_cold | 6 | 6 |
| Q4_K_7168_warm | 2 | 2 |
| Q4_K_7168_cold | 1 | 1 |
| Q4_K_2048_warm | 2 | 2 |
| Q4_K_2048_cold | 1 | 1 |
