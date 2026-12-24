# TOC-CMP-8 OOLONG Adoption Evaluation (2026-12-24)

**DEFER.** OOL-1 clears the pinned sources and the existing adapter supplies a counting and aggregation instrument. The naturally delegating depth A/B needs a native capture bridge and a frozen context roster and power plan. The readiness receipt sets `inference_row_publishable: false`. `views/epyc-root-main/handoffs/active/context-and-token-economy.md:210-212`, `views/epyc-root-main/artifacts/research/rao-oolong-adoption-readiness-20261102.json:31-49`.

## Source and licence

OOL-1 records MIT for `abertsch72/oolong` and both datasets, `oolongbench/oolong-synth@81d2f8d9349f6ff329d695f9be494051e9f05cb9` and `oolongbench/oolong-real@3ae6ab58ffcc4253ed52daeb58e02ed4cfea5784`. The unmodified scorer from `src/eval/eval_helpers.py` at `0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c` matches the recorded SHA-256. `views/epyc-root-main/handoffs/archived/2026-11-pre-reset/context-and-token-economy.md:1914-1916`, `scripts/benchmark/vendor/oolong/VENDOR.json:2-8`.

## Sample size for the depth gap

Pair binary scores from depths 0 and 1 on identical questions. Use 25 complete pairs per context, two-sided α = 0.05 and 80% power. With planning accuracy p = 0.5 and within-question arm correlation r = 0.5, the normal approximation uses variance 2p(1−p)(1−r) and the clustering multiplier 1 + 24ρ. Here ρ is the within-context ICC of paired score differences. Multiply the unrounded independent-pair estimate by the clustering multiplier, divide by 25, then round up.

| Depth gap | Independent paired questions | Contexts at ρ = 0.2 | Contexts at ρ = 0.4 |
|---|---:|---:|---:|
| 10 pp | 197 | 46 | 84 |
| 15 pp | 88 | 21 | 37 |
| 20 pp | 50 | 12 | 21 |
| 25 pp | 32 | 8 | 14 |

At ρ = 0.2, the 10 pp and 15 pp targets need 1,150 and 525 paired questions, respectively. These are planning estimates. Use clustered simulations to refine small-context estimates and incomplete pairs, and freeze distinct context IDs and sizing assumptions before a confirmatory run. Use pilot estimates of paired variance and ICC if available.

## Overlap with the five existing suites

LongBench v2, ZeroSCROLLS and L-Eval overlap on single-step long-context comprehension, QA or generation. RULER and parameterized NIAH cover retrieval. OOLONG adds counting and aggregation across records in a shared context. A fixed-context OOLONG pilot leaves degradation under agent-driven context growth unmeasured. The prior 120 OOLONG items tested YaRN context extension. `views/epyc-root-main/handoffs/completed/long-context-eval-datasets.md:14-61,110-117`, `views/epyc-root-main/artifacts/research/rao-oolong-adoption-readiness-20261102.json:18-28`.

## Native depth bridge

The adapter runs thinking-on/off through a direct client, and the belief writer accepts those two arms. There is no OOLONG suite registration or source-bound native depth bridge in the inspected implementation. `scripts/benchmark/oolong_adapter.py:355-382`, `views/epyc-root-main/artifacts/research/rao-oolong-adoption-readiness-20261102.json:10-28`.

GO requires offline fixtures that reuse the labels-blind prompt builder and pinned scorer, freeze source/question/context IDs and row/prompt hashes, reject unmatched pairs and malformed terminal events, and prove no child at depth 0 and a cap of one at depth 1. Preserve unknown outcomes. Hold model, thinking, prompt bytes, output-credit budget and scorer fixed. Capture depth and delegation separately from correctness and thinking, validate belief emission and the planning-context canary, and freeze a feasible clustered sample plan for the naturally delegating A/B. Drop the pilot if the eligible roster or budget cannot support the chosen detectable gap. `views/epyc-root-main/artifacts/research/rao-oolong-adoption-readiness-20261102.json:31-49`.
