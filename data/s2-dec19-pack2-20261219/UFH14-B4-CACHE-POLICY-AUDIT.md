# UFH14-B4 cache-policy audit (epyc-orchestrator@154d9d6a)

Verdict: **PASS**; total cache_ram MiB: 98304

| server | port | alias | arch | cache_ram | ckpt | cache_prompt |
|---|---|---|---|---|---|---|
| frontdoor | 8070 | - | hybrid_recurrent_or_swa | 32768 | 32 | None |
| coder_escalation | 8083 | architect_critic | hybrid_recurrent_or_swa | None | None | None |
| worker | 8070 | frontdoor | hybrid_recurrent_or_swa | None | None | None |
| worker_vision | 8086 | - | dense_or_decision | 0 | None | None |
| architect_critic | 8083 | - | hybrid_recurrent_or_swa | 65536 | 32 | None |
| architect_general | 8074 | - | dsv4_compressed | 0 | 0 | False |
| ingest_long_context | 8070 | frontdoor | hybrid_recurrent_or_swa | None | None | None |

Violations: none

Watch ports with no server_mode entry (not audited): 8090, 8197, 8198

Note: server_mode carries no cache_prompt; the role-level value is used when present. DS41F is assumed unpatched unless dsv4_pr26756_patched is set.
