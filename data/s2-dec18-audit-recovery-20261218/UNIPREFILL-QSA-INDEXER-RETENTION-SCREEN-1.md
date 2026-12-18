# QSA indexer retention screen

Real model status: **BLOCKED_MISSING_QSA_GVR_TOPK_SCORE_DUMPS**.
The local top-k trace files contain selected IDs, not raw indexer scores.
The supplied capture record does not specify a binary header; binary score files remain unverified.
Colab G4 hours: 0.0. Hybrid 3:1 reference: 1.68x TTFT at 128K, +68% throughput; dense LLaMA 2.1x is rejected as a transfer.

## Synthetic harness validation

- sparse_concentrated: BOUND_REPORTED_FOR_GATED_IMPL; median retention at 0.98 / 0.99: 0.187500 / 0.187500.
- diffuse_high_retention: DROP; median retention at 0.98 / 0.99: 1.000000 / 1.000000.

Bounds are idealized ceilings under uniform layer FLOPs and zero overhead, not measured speedups.
Full block masks, denominator ledgers, manifest and per-layer bounds are in the JSON artifact.
