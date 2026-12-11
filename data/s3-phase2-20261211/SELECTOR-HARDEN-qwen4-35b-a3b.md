# SELECTOR-HARDEN — Qwen4-35B-A3B Live Picker Readout (`A`, `A_pick`, `B`; 198 Units, 2026-12-11)

- **Model:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070`, HBM `53 -> 81 -> 68°C`)
- **Design:** `198` full episodes (`66`/arm × 3 stages `n=20/50/100` × 3 seeds `0,1,2`), arms `A` (full catalog), `A_pick` (per-request `core_search` picker), `B` (unhardened codemode).

| Arm | `n` | Success | Stage 1 | Stage 2 | Stage 3 | Param Accuracy | Mean Turns | Mean Wall (s) | Cache Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (baseline) | 66 | 32/66 (`48.5%`) | 14/30 | 6/12 | 12/24 | `51.4%` | 24.09 | 32.98 | `97.1%` |
| **`A_pick` (picker)** | 66 | **51/66 (`77.3%`)** | **24/30** | **10/12** | **17/24** | **`90.0%`** | **11.64** | 35.75 | `87.2%` |
| `B` (codemode) | 66 | 1/66 (`1.5%`) | 1/30 | 0/12 | 0/24 | `23.2%` | 5.82 | 6.19 | `47.0%` |

- **`A_pick` vs `A` gains:** **`+28.8 pp` task success** (`48.5% -> 77.3%`), **`+38.6 pp` parameter accuracy** (`51.4% -> 90.0%`), **`-51.7%` turns** (`24.09 -> 11.64`), picker latency **`0.9 ms` median / `1.1 ms` p95** (`66` selections, `702` cache-reused selections).
- **Verdict (35B row):** **`STRONG GO` for per-request tool picker (`A_pick`)** on `Qwen4-35B-A3B`. Box stays `[ ]` open solely pending Flash (`:8074` DS41F) row and embedder-backed arms (`B1/B2/C3`).
