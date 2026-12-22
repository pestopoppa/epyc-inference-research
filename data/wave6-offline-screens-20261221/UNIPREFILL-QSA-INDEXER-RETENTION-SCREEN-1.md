# UNIPREFILL-QSA-INDEXER-RETENTION-SCREEN-1 (CAP-A real Qwen4-35B-A3B)

Overall verdict: **BOUND_REPORTED_FOR_GATED_IMPL** (fail-closed DROP if median retention >= 70% at either top-p).

- 32k: BOUND_REPORTED_FOR_GATED_IMPL; valid 10/10; median retention 0.98 / 0.99: 0.09375 / 0.10546875.
- 256k: BOUND_REPORTED_FOR_GATED_IMPL; valid 10/10; median retention 0.98 / 0.99: 0.00390625 / 0.00390625.

Hybrid 3:1 reference 1.68x TTFT at 128K; bounds are idealized ceilings, not measurements.
