# QSA-LEASE-AND-QUEST-OFFLINE-SCREEN-1 (CAP-A, Qwen4-35B-A3B)
Verdict: **BLOCKED_MISSING_TENSORS** (Lease certified fraction not computable; Quest not computable). Box NOT closable.

Depths run: 32K (32768), 256K (262144). 704K (720896) not captured by CAP-A (1M also uncaptured, wall-clock bound); not fabricated.

Data: trace bins 640 recs (32K) / 640 recs (256K), layout layer,k=2048,ids[2048]; liger npz has attention q, pooled indexer k, qtail; uniprefill has scores (128,N/4).

Missing for Lease/Quest: indexer weights w, per-step Q_ind, V/full K, causal mask, LSA scores. Gates (<30% -> DROP) untouched; no script changes.
