# DS41F-LINEAR-INDEXER-REPLAY-AND-PORT-1 — 48T Prefill Amdahl Gate (`DROP / PARK`)

- **Model / Build:** `DeepSeek-V4.1-Flash-1214-AD-MXFP4` (`eb237a79b`, `-DGGML_CPU_PROF`), Zen 5 `48T` cool Nodes `2+3` (`numactl --interleave=2,3 taskset -c 48-95`)
- **Offline Replay (`EIR@67353d7d7`):** Real GGUF geometry (`H=32, d=128, layers=40, K=2048`): only `refined_B4096` clears high recall (`0.9985` at `64K`, `0.9904` at `128K`), while `MISA` (`0.536`) and `PIVOT` (`0.353`) fail recall.
- **Measured `GGML_CPU_PROF=1` Wall Shares (Amdahl Gate: `>= 10%`):**

| `LID_TOPK_FUSED` | `pp` | `avg t/s` | `wall (s)` | `LID %` | `TOP_K %` | `GET_ROWS %` | `LID+TOPK %` | `+GET_ROWS %` | `FA %` | `MM+MMID %` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 16384 | 194.85 | 84.085 | 2.56% | 0.44% | 2.32% | 3.0% | 5.32% | 20.79% | 37.23% |
| `0` | 32768 | 185.803 | 176.359 | 4.67% | 0.57% | 0.82% | 5.24% | 6.06% | 22.32% | 35.9% |
| `0` | 65536 | 167.348 | 391.615 | 8.38% | 0.72% | 0.8% | 9.1% | 9.9% | 22.0% | 33.35% |
| `1` | 16384 | 201.181 | 81.439 | 2.01% | 0.32% | 0.11% | 2.33% | **2.44%** | 21.09% | 37.97% |
| `1` | 32768 | 192.008 | 170.659 | 3.6% | 0.41% | 0.08% | 4.01% | **4.09%** | 22.14% | 36.57% |
| `1` | 65536 | 172.62 | 379.654 | 6.34% | 0.5% | 0.05% | 6.84% | **6.89%** | 24.38% | 33.0% |

- **Verdict (`DROP / PARK`):** Fails the `>= 10%` Amdahl gate across `16K/32K/64K` (`2.44% / 4.09% / 6.89%` under existing `GGML_CPU_LID_TOPK_FUSED=1`, which itself already speeds up prefill by **`+3.25% / +3.34% / +3.15%`**; even unfused is `5.32% / 6.06% / 9.90% < 10%`). Extrapolated `128K` fused share is `~11.8%` (~6-7% end-to-end ceiling even at 2.9x kernel speedup). Park `LIGHTNING_INDEXER_LINEAR` prototype; keep `GGML_CPU_LID_TOPK_FUSED=1`.
