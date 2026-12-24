# PAW-2: CPU compile receipt and Compact GPT-2 caveat

## Closure summary

The requested target-host feasibility work is complete: the 2026-10-29 `inf76-paw2-20261029` receipt records an end-to-end local compile and SDK invocation on CPU, before MI210. It produced a modern `bundle.paw` (21.8 MB; containing `adapter.gguf`, `prompt_template.txt`, `meta.json`, and `pseudo_program.txt`) and the local interpreter returned `positive`. Compile plus call took 108.0 s wall; sampled process-tree peak RSS was 6.16 GB (666 samples, so brief transients may be missed). The filing also records a 125.3 MB program store and 8.2 GiB compiler weights. This establishes that CPU-only compile and execution are workable on this host; it is a feasibility receipt, not a throughput or quality claim.

## Exact Compact GPT-2 canonicalization caveat

The official Compact GPT-2 card specifies positional embeddings extended from 1024 to 2048 and `n_ctx=2048` (`intake-1481#05`, card snapshot `9a0cb5e3`). The unofficial server serves that profile with `n_ctx=1024`. At SDK revision `2779f5f8`, `_normalize_runtime_manifest` requires normalized and canonical manifests to match in both `supported` and `n_ctx`; the 1024/2048 mismatch makes it return `None`. The official SDK then silently falls back to its own canonical manifest, so the server-side 1024-token enforcement is void. Therefore do not claim Compact GPT-2 SDK compatibility or a verified 1024-token runtime; the canonical card/SDK contract is 2048, while the server's 1024 rationale (GPT-2 `wpe` has 1024 rows) is contradicted by the card, GGUF metadata, and SDK manifest. The model's actual runtime behavior at 2048 remains unverified.

## Sources

- `/mnt/raid0/llm/views/epyc-root-main/handoffs/active/model-evaluation-queue.md`, PAW-2 entry around line 434: 2026-10-29 host result and receipt path `/mnt/raid0/llm/tmp/inf76-paw-runtime-20261029/results/real-1793235276*/result.json`.
- `/mnt/raid0/llm/views/epyc-root-main/research/intake_index.yaml`, `intake-1481`, claims and contradicting evidence; claim anchor 5 at `programasweights/cache.py:477-482 @ 2779f5f8`.
- `/mnt/raid0/llm/views/epyc-root-main/research/deep-dives/intake-digests/2026-09-17-ids-1462-1492.md`, `intake-1481#05` and Compact compiler card evidence (`README.md card @ 9a0cb5e3`).

**Disposition:** the CPU-only compile/call is demonstrated and the precise caveat is now recorded; PAW-2's remaining documentation condition is satisfied.
