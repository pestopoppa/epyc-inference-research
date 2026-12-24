# UFH14-C1 Holistic Audit (2026-12-24)
Offline static audit of epyc-orchestrator `ab2f9aa3d`. No inference run. See caveat in matrix JSON (SHAs not re-bisected).

## Roles
| role | port | model |
|---|---|---|
| frontdoor | 8070 | Qwen4-35B-A3B (MI210 GPU0) |
| coder_escalation | 8083 | Qwen3.8-Flash-Next (MI210 GPU1) |
| architect_general | 8074 | DS41F-1214 (CPU 48T) |
| worker_fast | 8084 | LFM2.5-1.2B (CPU) |
| embedder | 8090 | EmbeddingGemma-2 (CPU 2T) |

## Dimensions (all roles)
| dimension | status | cite |
|---|---|---|
| routing | role-scoped; frontdoor only multi-endpoint; passthrough 422 by design | src/api/routes/chat_pipeline/routing.py:305@c07f12604 |
| admission | per-backend semaphores from stack_priors; embedders (8090-8095) ungated (A:88) | src/api/admission.py:91@547af5f70 |
| compaction | B1 D1-D5 task-prompt pin/reinject are opt-in actor helpers (EIR f993d403b); A4a post-compaction ~32k re-prefill OPEN | src/context_compression.py:93@8018851b2 |
| caching | cache_ram/ctx_checkpoints per-role in registry; prefix_stable_order default off (B4c A/B pending) | src/backends/context_limits.py:285@24a674e11 |
| telemetry | finish_reason persisted via finish_reason.py/parse_events.py; LB2 100% unknown_stop and LB6 19 records remain OPEN | src/backends/serving_calls.py:532@50be57970 |
| per_model_parameters | cache_ram 32768/65536 per role; B4 offline validator EIR f7e06f4ce; B1c/B1d need live inference | orchestration/model_registry.yaml:7418@24a674e11 |

## Per-fix fold status
| fix | status | file:line@sha |
|---|---|---|
| UFH14-A5 | RETIRED (27B-only verdict, 2026-12-21) |  |
| UFH14-B1e | landed default-off | src/features.py:558@2b50095e6 |
| UFH14-B1g | repl_answer_force landed default-off; enable decision open | src/features.py:354@638559683 |
| UFH14-B4c | prefix_stable_order default off; A/B open | src/features.py:316@24a674e11 |
| UFH14-B4 | registry policy + offline validator; live proof open | src/backends/context_limits.py:285@1c3f8e777; orchestration/model_registry.yaml:7418@24a674e11 |
| UFH14-TOOLS-1 | counter/cap landed, flag default off | src/features.py:425@3b85be78a |
| UFH14-LB2 | finish_reason persisted; classification open | src/structured_output/parse_events.py:97@625ed0ce2; src/api/routes/chat_pipeline/finish_reason.py:22@1eb8d58ca |
| UFH14-LB6 | serving_calls hook live; restoration proof open | src/backends/serving_calls.py:532@50be57970 |

## Delete-lens (MUST NOT become generic)
- **UFH14-B1 D1-D5 codex/opencode compaction overrides** — actor-seat client quirks; keep opt-in, not role defaults
- **DS41F cache_ram==0 / ctx_checkpoints==0 / cache_prompt=false** — unpatched-DS41F safety invariant; must not leak to GPU roles
- **repl_answer_force / provisional_answer** — REPL-role only; never for worker_fast or embedder
- **--no-cache-idle-slots (B4j)** — PFX-SEL-1 field for :8083 only
- **per-role request timeouts (B1d)** — full-context prefill differs per role

## 422 by design
Operator decision 2026-11-02: keep 422 on multi-endpoint passthrough (chat.py:299). Preserved.

## Ranked follow-ups
1. UFH14-LB2/LB6 stop-reason + serving_calls restoration (harness-program.md)
2. UFH14-B4k/B4b/B4c prefix-cache A/Bs on :8083 (harness-program.md)
3. UFH14-A4a post-compaction re-prefill diff (harness-program.md)
4. UFH14-B1g/B1h enable decisions (harness-program.md)
5. UFH14-TOOLS-1 per-role allowlist population (harness-program.md)

Recommendation: keep all B-fixes per-role and default-off until A/Bs land; C1 box stays open pending operator ratification.
