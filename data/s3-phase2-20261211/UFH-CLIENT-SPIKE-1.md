# UFH-CLIENT-SPIKE-1 Part 2 — Live Local-Model Readout (2026-12-11)

- **Model:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`)
- **Candidates:** `opencode v2.4.2` (executed, `10` frozen coding tasks), `pi` (`not_installed` on host)
- **OpenCode summary (`n=9` clean + `1` `parser_kv` resolved-with-`client_rc=1`):**
  - Resolved rate: `100.0%` (`10/10` verifiers passed; `9/9` clean non-infra runs)
  - Tool-call validity (`toolcall_fidelity_verifier.py`): `100.0%` (`138/138` clean; `0` invalid JSON, `0` schema mismatch, `0` arg leaks)
  - `SKILL.md` loaded / adopted: `100.0%` / `100.0%`
  - Prefix-cache hit rate: `96.84%`
  - Mean wall time (clean tasks): `15.63s/task`

| Task | Resolved | InfraErr | Calls | Valid | Skill | CacheHit | Wall (s) |
|---|---|---|---:|---:|---|---:|---:|
| `off_by_one` | `True` | `False` | 9 | 9 | `True` | 88.8% | 10.9 |
| `regex_semver` | `True` | `False` | 7 | 7 | `True` | 94.8% | 8.9 |
| `parser_kv` | `True` | `True` | 94 | 94 | `True` | 99.0% | 118.4 |
| `async_gather` | `True` | `False` | 17 | 17 | `True` | 97.0% | 23.9 |
| `state_machine` | `True` | `False` | 10 | 10 | `True` | 96.2% | 13.7 |
| `cli_args` | `True` | `False` | 25 | 25 | `True` | 98.2% | 19.1 |
| `dataclass_default` | `True` | `False` | 7 | 7 | `True` | 95.7% | 8.1 |
| `lru_ttl` | `True` | `False` | 14 | 14 | `True` | 96.8% | 14.4 |
| `intervals_multifile` | `True` | `False` | 14 | 14 | `True` | 97.1% | 13.8 |
| `retry_backoff` | `True` | `False` | 35 | 35 | `True` | 98.4% | 27.9 |

- **Verdict:** OpenCode **PASSES** every HS-4/HS-7 shell metric on `Qwen4-35B-A3B` (`100%` resolved, `100%` tool-call validity, `100%` `SKILL.md` adoption, `96.84%` prefix-cache hit rate, `15.6s/task`). Box stays `[ ]` open solely if operator requires installing `pi` for a paired second candidate; otherwise ready for operator GO on OpenCode.
