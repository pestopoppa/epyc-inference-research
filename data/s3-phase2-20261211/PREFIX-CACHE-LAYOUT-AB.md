# PREFIX-CACHE-LAYOUT-AB — Paired Readout on Qwen4-35B-A3B (2026-12-11)

- **Model / Stack:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`)
- **Workload:** `n = 30` paired 4-turn multi-turn chat tasks (`120` turns/arm, `0` errors) with `ORCHESTRATOR_REPL_TURN_MEMORY=4` in both arms.
- **Toggled flags (OFF vs ON):** `ORCHESTRATOR_PROMPT_STABLE_PREFIX`, `ORCHESTRATOR_HISTORY_APPEND_ONLY`, `ORCHESTRATOR_TOOL_OUTPUT_BOUND`.

| Arm | Tasks | Turns | Errors | Prompt Tokens | Cached Tokens | Cache Hit Rate | Total Wall (s) | Mean Task Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (3 flags OFF) | 30 | 120 | 0 | 352,082 | 95,885 | `27.23%` | 222.7 | 7.42 |
| `treatment` (3 flags ON) | 30 | 120 | 0 | 410,212 | 111,740 | `27.24%` | 236.1 | 7.87 |

- **Paired hit-rate delta:** `+0.0047 pp` (bootstrap 95% CI: `[-0.0004 pp, +0.0111 pp]`).
- **Wall-time delta:** `+0.445 s/task` (`+6.1%` slower in treatment due to slightly longer completions).
- **Verdict:** **`INCONCLUSIVE` -> DO NOT FLIP DEFAULT-ON** (keep all 3 Bucket B flags default-OFF; CI spans 0 on the OpenAI chat surface; REPL-internal prefix stability is evaluated directly under `UFH14-B-8`).
- **Raw artifact SHA-256:** `baa6b6cc9139481e43f567c78053108103535ca23c539144e08f00bf1a499b71` (`/mnt/raid0/llm/tmp/s3-phase2-prep/runners/results/prefix_cache_layout_ab_20261211/PREFIX-CACHE-LAYOUT-AB.json`).
