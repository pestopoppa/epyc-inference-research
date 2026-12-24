# DS41F-LINEAR-INDEXER-OFFLINE-REPLAY (2026-12-24)

Geometry: H=32 d=128 layers=40 src=gguf; K=2048. Synthetic cone replay.

| S | variant | recall@2048 | mass | ndcg | FLOP red. | speedup |
|---|---|---|---|---|---|---|
| 4096 | direct | 0.96228 | 1.0 | 0.999038 | 31.751938 | 16.012011 |
| 4096 | refined_B2048 | 0.96228 | 1.0 | 0.999038 | 1.881488 | 0.969486 |
| 4096 | refined_B4096 | 1.0 | 1.0 | 1.0 | 0.969467 | 0.579715 |
| 4096 | misa_8heads_blk1024 | 0.919678 | 0.998264 | 0.995407 | 3.983951 | - |
| 4096 | pivot_g4_c4096_refine | 1.0 | 1.0 | 1.0 | 0.8 | - |
| 4096 | pivot_g4_reuse | 0.686218 | 0.835876 | 0.935824 | 4.0 | - |
| 16384 | direct | 0.914734 | 0.745471 | 0.997948 | 31.937622 | 13.441287 |
| 16384 | refined_B2048 | 0.914734 | 0.745471 | 0.997948 | 6.397501 | 2.323967 |
| 16384 | refined_B4096 | 1.0 | 0.755405 | 1.0 | 3.554784 | 1.490396 |
| 16384 | misa_8heads_blk1024 | 0.739319 | 0.669606 | 0.980254 | 3.983951 | - |
| 16384 | pivot_g4_c4096_refine | 0.552917 | 0.534683 | 0.948464 | 2.0 | - |
| 16384 | pivot_g4_reuse | 0.352783 | 0.348868 | 0.864884 | 4.0 | - |
| 32768 | direct | 0.882446 | 0.448989 | 0.997084 | 31.96878 | 9.432464 |
| 32768 | refined_B2048 | 0.882446 | 0.448989 | 0.997084 | 10.663196 | 3.563873 |
| 32768 | refined_B4096 | 0.999634 | 0.455598 | 0.999998 | 6.39875 | 2.663589 |
| 32768 | misa_8heads_blk1024 | 0.653625 | 0.393985 | 0.973532 | 3.983951 | - |
| 32768 | pivot_g4_c4096_refine | 0.406311 | 0.311585 | 0.930715 | 2.666667 | - |
| 32768 | pivot_g4_reuse | 0.251282 | 0.193856 | 0.847948 | 4.0 | - |
| 65536 | direct | 0.868591 | 0.267933 | 0.996577 | 31.984383 | 5.290321 |
| 65536 | refined_B2048 | 0.868591 | 0.267933 | 0.996577 | 15.996095 | 3.515976 |
| 65536 | refined_B4096 | 0.998474 | 0.271715 | 0.999992 | 10.664931 | 2.92263 |
| 65536 | misa_8heads_blk1024 | 0.535828 | 0.225652 | 0.955998 | 3.983951 | - |
| 65536 | pivot_g4_c4096_refine | 0.353149 | 0.183267 | 0.920947 | 3.2 | - |
| 65536 | pivot_g4_reuse | 0.22583 | 0.121309 | 0.842477 | 4.0 | - |
| 131072 | direct | 0.82428 | 0.141443 | 0.995452 | 31.992189 | 4.093263 |
| 131072 | refined_B2048 | 0.82428 | 0.141443 | 0.995452 | 21.329862 | 3.191943 |
| 131072 | refined_B4096 | 0.990417 | 0.144035 | 0.999919 | 15.998047 | 2.953659 |
| 131072 | misa_8heads_blk1024 | 0.412781 | 0.109415 | 0.940725 | 3.983951 | - |
| 131072 | pivot_g4_c4096_refine | 0.251221 | 0.097659 | 0.914644 | 3.555556 | - |
| 131072 | pivot_g4_reuse | 0.161438 | 0.064486 | 0.843066 | 4.0 | - |

S_min: `{"refined_B1024": {"S_min_measured": null, "S_min_flop": 1059}, "refined_B2048": {"S_min_measured": 16384, "S_min_flop": 2116}, "refined_B4096": {"S_min_measured": 16384, "S_min_flop": 4230}}`

## Amdahl hook
```
{
 "hook": "GGML_CPU_PROF=1 (build with -DGGML_CPU_PROF) in ggml/src/ggml-cpu/ggml-cpu.c ~L6354",
 "env": [
  "GGML_CPU_PROF=1",
  "GGML_CPU_PROF_SKIP=0 (do not skip prefill)",
  "GGML_CPU_PROF_NODES=1",
  "GGML_CPU_PROF_NODES_FILE=<path>"
 ],
 "ops_to_sum": [
  "LIGHTNING_INDEXER",
  "TOP_K",
  "GET_ROWS (candidate gather only: select by node name lid_*/cand* from node table)"
 ],
 "caveat": "GGML_CPU_LID_TOPK_FUSED=1 fuses LIGHTNING_INDEXER->TOP_K into one node (ggml-cpu.c ~L10500); run with it unset (default OFF) for separable shares, then once ON to confirm fused wall.",
 "cmd": "llama-bench -m <AD-MXFP4 gguf> -t 48 -p 16384,32768,65536,131072 -n 0 -r 1 (Nodes 2+3, numactl); share = (ns[LIGHTNING_INDEXER]+ns[TOP_K]+ns[GET_ROWS_cand]) / total_wall_ns; use wall (post-barrier), not compute.",
 "gate": "Amdahl >= 10% of prefill -> proceed to prototype; else park."
}
```
