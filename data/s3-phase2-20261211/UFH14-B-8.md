# UFH14-B-8 — RTE-Prefix Live A/B (`ORCHESTRATOR_PREFIX_STABLE_ORDER=0` vs `1`) on Qwen4-35B-A3B (2026-12-11)

- **Model / Stack:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`)
- **Workload:** `n = 8` paired `frontdoor:repl` multi-turn Python verification tasks (`max_turns=4`).

| Arm | Completed | Accuracy | Mean Turns | Mean Tokens | Cache Hit Rate | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (`PREFIX_STABLE_ORDER=0`) | 7/8 | 85.7% | 2 | 167.3 | 0.0 | 2.885 |
| `prefix_stable` (`PREFIX_STABLE_ORDER=1`) | 8/8 | 50.0% | 2.25 | 249.1 | 0.0 | 3.49 |

- **Deltas:** accuracy `-0.3571`, cache hit rate `0.0`, mean wall `0.605s`.
- **`s4_omega_ab.py --live` preflight rc:** `2`.
- **Verdict:** **`KEEP_DEFAULT_OFF`** (keep `ORCHESTRATOR_PREFIX_STABLE_ORDER` default-OFF unless both cache benefit and neutral/better full S4 Omega accuracy pass).
