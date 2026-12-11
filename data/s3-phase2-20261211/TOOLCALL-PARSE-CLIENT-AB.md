# TOOLCALL-PARSE-CLIENT-AB — Paired Client Tool-Calling Readout on Qwen4-35B-A3B (2026-12-11)

- **Model / Stack:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`)
- **Workload:** `n = 120` paired client tool-call requests/arm (`240` total, `x_tool_mode='client'`, `x_memory='off'`, `x_session_id` per request, `tool_choice='required'`; escaped quotes, nested JSON, multiline Python code).
- **Toggled flags:** `ORCHESTRATOR_TOOL_CALL_PARSE_ERROR_RETRY` + `ORCHESTRATOR_TOOL_CALL_ARG_LEAK_GUARD` (`0` vs `1`).

| Arm | Completed | Tool Calls | Fully Valid | Invalid JSON | Arg Leaks | Propensity | Mean Latency (ms) | Retries Triggered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (both OFF) | 120/120 | 120 | 120 (`100.0%`) | 0 | 0 | `100.0%` | 701.2 | 0 |
| `treatment` (both ON) | 120/120 | 120 | 120 (`100.0%`) | 0 | 0 | `100.0%` | 695.2 | 0 |

- **Verdict:** **`SAFE / ZERO REGRESSION`** (`adequate_tool_calls: true`, `100.0%` native tool-call validity on `Qwen4-35B-A3B-Q8_0` across `240` tricky calls, `0` false retries, `0` arg leaks, latency parity `701.2 vs 695.2 ms`). Validates keeping Bucket A1 guards enabled safely.
- **Raw artifact SHA-256:** `36bbc7cdc87c096566b4338cb7fb52719a0d2abc037a9a6b19163ee81e7160bf` (`/mnt/raid0/llm/tmp/s3-phase2-prep/runners/results/toolcall_parse_ab_v3_20261211/TOOLCALL-PARSE-CLIENT-AB.json`).
