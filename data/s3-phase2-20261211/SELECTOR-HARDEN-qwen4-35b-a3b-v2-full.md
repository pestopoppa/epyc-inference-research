# SELECTOR-HARDEN — Qwen4-35B-A3B Complete v2 6-Arm Matrix (`396` Units, 2026-12-11)

- **Model:** `Qwen4-35B-A3B-Q8_0` + MTP (`v12 fdfabc802`, `ROCm0` `:8070`, HBM `37 -> 62°C` on `B1/B2/C3`)
- **Embedder:** `bge-large-en-v1.5-f16.gguf` (`:8090`, 2T CPU pinned to cool Node 3 `78-79`)
- **Design:** Full `v2` arm-set (`A`, `A_pick`, `B`, `B1`, `B2`, `C3`) × `66` episodes/arm (`3` stages × `3` seeds) = **`396` full episodes**.

| Arm | `n` | Success | Stage 1 | Stage 2 | Stage 3 | Param Accuracy | Mean Turns | Mean Wall (s) | Cache Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 66 | 32/66 (`48.5%`) | 14/30 | 6/12 | 12/24 | `51.4%` | 24.09 | 32.98 | `97.1%` |
| `B` | 66 | 1/66 (`1.5%`) | 1/30 | 0/12 | 0/24 | `23.2%` | 5.82 | 6.19 | `47.0%` |
| `A_pick` | 66 | 51/66 (`77.3%`) | 24/30 | 10/12 | 17/24 | `90.0%` | 11.64 | 35.75 | `87.2%` |
| `B1` | 66 | 52/66 (`78.8%`) | 22/30 | 11/12 | 19/24 | `95.6%` | 9.65 | 9.86 | `73.6%` |
| `B2` | 66 | 59/66 (`89.4%`) | 29/30 | 9/12 | 21/24 | `95.8%` | 3.12 | 3.65 | `62.6%` |
| **`C3`** | 66 | **66/66 (`100.0%`)** | 30/30 | 12/12 | 24/24 | **`100.0%`** | **1.00** | **1.07** | `0.7%` |

- **Headline `C3` vs `A`:** **`+51.5 pp` success** (`48.5% -> 100.0%`, `66/66` across all 3 stages!), **`+48.6 pp` param accuracy** (`51.4% -> 100.0%`), **`24.1x` fewer turns** (`24.09 -> 1.00`), **`30.8x` faster wall time** (`32.98s -> 1.07s`)!
- **Verdict (`Qwen4-35B-A3B` row):** **`STRONG GO` (`C3` > `B2` > `B1` > `A_pick` >> `A` >> `B`)** — embedder-backed selection (`C3`) completely eliminates codemode failure (`1.5% -> 100.0%`). Box stays `[ ]` open solely pending Flash (`:8074` DS41F) row when Node 0/1 thermals permit.
