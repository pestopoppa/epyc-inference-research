# QSA-LIGER-GROUPING-RECALL-SCREEN-1

**Verdict: PARTIAL.** The existing gate yields DROP on the measured 32K and 256K rows; 1M was not measured. Do not close the full-depth box as a definitive DROP or GO. Close the CAP-A measured-depth screen as DROP, and keep 1M open or explicitly waive it.

Real Qwen/Qwen4-35B-A3B CAP-A dumps; layers 3–39 in steps of four, 64 evenly spaced token positions per layer, C=8192, tile=512, 8 representatives, top-k=2048. Recall is mean per sampled position; FLOP reduction is an estimate, not measured throughput. The existing gate requires FP recall ≥0.995 and estimated reduction ≥2× on the same row; INT8 rows are diagnostic.

| Depth | FP groups | Recall: minimum / mean / maximum across layers | FLOP reduction range | Gate passes |
|---|---:|---:|---:|---:|
| 32k | 1 | 1.000000 / 1.000000 / 1.000000 | 0.996–0.996× | 0/10 |
| 32k | 2 | 1.000000 / 1.000000 / 1.000000 | 0.992–0.992× | 0/10 |
| 32k | 4 | 1.000000 / 1.000000 / 1.000000 | 0.985–0.985× | 0/10 |
| 256k | 1 | 0.954391 / 0.976829 / 0.989899 | 1.620–1.838× | 0/10 |
| 256k | 2 | 0.963829 / 0.980076 / 0.990036 | 1.579–1.872× | 0/10 |
| 256k | 4 | 0.972908 / 0.983020 / 0.989784 | 1.639–1.876× | 0/10 |

**1M capture bound from CAP-A manifest:** 1M (1048576 tok) NOT captured: prefill time; FA KV at 1M = 10*2*2*1048576*256*2B = 21.5 GB (fits), q-full fp16 per layer 1.07 GB; capture bounded by wall-clock, not VRAM; use 256K as proxy

The supplied manifest attributes the missing 1M capture to prefill wall-clock time and says the estimated FA KV fits; it does not document a 1M VRAM OOM. Its reported 256K peak VRAM is 79.68 GB. The 256K capture is a proxy, not a 1M measurement.

Full per-layer FP and INT8 results and source paths are in the adjacent JSON receipt.
