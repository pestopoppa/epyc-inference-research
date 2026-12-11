# HARNESS-QWEN4-PROPERTY-ARMS-1 — Paired 3-Seed Readout on Qwen4-35B-A3B (2026-12-11)

- **Model:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070` via `:8000` `v12-deploy-orchestrator@963f0f3c`)
- **Design:** 3 single-property paired A/B arms × 10 frozen coding tasks × 3 seeds = **180 runs** (`opencode v2.4.2`; `pi_status: not_installed`)
- **Stop rule:** Close any property moving paired resolved rate `<= 20 pp`; extend to `>= 30` tasks only if `> 20 pp`.

| Property | Arm A (ref) | Arm B | Paired `n` | Resolved A | Resolved B | Paired Delta | Tool Validity (A / B) | Wall (A / B) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `reasoning_replay` | `replay_on` (n=25) | `replay_off` (n=23) | 20 | 96.0% | 95.7% | +0.0 pp | 100% / 100% | 22.8s / 37.3s | **closed (<=20pp)** |
| `edit_format` | `single_edit` (n=26) | `multi_edit` (n=23) | 20 | 92.3% | 100.0% | +5.0 pp | 100% / 100% | 46.6s / 18.6s | **closed (<=20pp)** |
| `tool_set` | `default_tools` (n=23) | `minimal4` (n=25) | 20 | 100.0% | 100.0% | +0.0 pp | 100% / 100% | 33.8s / 49.0s | **closed (<=20pp)** |

## Operational Takeaways (Efficiency Signal Despite <=20pp Resolved-Rate Closure)
- **`reasoning_replay`:** `0.0 pp` resolved delta -> **CLOSED**, but `replay_on` is `1.63x` faster (`22.8s` vs `37.3s`) with `2.28x` fewer tool calls (`344` vs `783`). Keep `reasoning_content` replay ON.
- **`edit_format`:** `+5.0 pp` resolved delta -> **CLOSED**, and `multi_edit` is `2.51x` faster (`18.6s` vs `46.7s`) with `2.91x` fewer tool calls (`358` vs `1040`). Prefer batch/multi-edit when available.
- **`tool_set`:** `0.0 pp` resolved delta -> **CLOSED**, and `default_tools` is `1.45x` faster (`33.8s` vs `49.0s`), `1.86x` fewer tool calls (`774` vs `1437`), and `100%` vs `68%` `SKILL.md` adoption. Keep full default tool set.
- **Overall Verdict:** **ALL 3 PROPERTIES CLOSED (`<= 20 pp`)**; no `>= 30`-task extension required.
