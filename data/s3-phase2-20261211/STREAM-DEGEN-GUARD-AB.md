# STREAM-DEGEN-GUARD-AB — Paired Streaming Readout on Qwen4-35B-A3B (2026-12-11)

- **Model / Stack:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`, 4 uvicorn workers)
- **Workload:** `n = 300` paired streamed requests per arm (`150` normal coding/DB + `150` repetition-stress, `max_tokens=1024`, `stream=True`).
- **Toggled flag:** `ORCHESTRATOR_STREAM_DEGENERATION_GUARD=0` (baseline) vs `1` (treatment).

| Arm | Stratum | `n` | `finish_reason` | Total Tokens | Mean Tokens | Mean Wall (s) | Client Errors |
|---|---|---:|---|---:|---:|---:|---:|
| `baseline` (`guard=0`) | normal | 150 | `stop:87, length:63` | 104,778 | 698.5 | 4.98 | 0 |
| `baseline` (`guard=0`) | stress | 150 | `stop:98, length:52` | 56,248 | 375.0 | 2.61 | 0 |
| `treatment` (`guard=1`) | normal | 150 | `stop:110, length:40` | 96,625 | 644.2 | 4.69 | 0 |
| `treatment` (`guard=1`) | stress | 150 | **`stop:150, length:0`** | **2,989** | **19.9** | **1.74** | 0 |

- **Stress tokens saved:** **`53,259` tokens (`-94.7%`)**, eliminating `52/150 -> 0/150` `length`-capped repetition loops (truncating `'alpha alpha ...'` cleanly at ~14–20 tokens).
- **Overall paired wall-time delta:** **`-0.578 s/req`** (`3.79s -> 3.22s`, `-15.2%`).
- **False-abort audit (`150` normal requests):** **`0` false aborts**, `0` SSE/client errors.
- **Verdict:** **`GO — KEEP DEFAULT-ON`** (validates Bucket A1 `stream_degeneration_guard: True` on `Qwen4-35B-A3B` + MTP).
- **Raw artifact SHA-256:** `70b0e0c6f4aa92fe8c26fdc7261b384d7fe15ca2a41a8d56859218304a166ee8` (`/mnt/raid0/llm/tmp/s3-phase2-prep/runners/results/stream_degen_ab_20261211/STREAM-DEGEN-GUARD-AB.json`).
