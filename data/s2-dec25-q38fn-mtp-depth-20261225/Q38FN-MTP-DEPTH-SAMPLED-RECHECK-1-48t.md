# Q38FN-MTP-DEPTH-SAMPLED-RECHECK-1 — Zen 5 48T Nodes 2+3 Sampled ABBA Receipt

- **Verdict:** `GO` -> **adopt `--spec-draft-n-max 3` (`d=3`)** for sampled `Qwen3.8-Flash-Next` CPU serving (`+6.28%` warm / `+13.34%` full ABBA over `d=5`, 4/4 prompts win; `d=2` `+3.73%` warm).
- **Hardware:** Zen 5 `48T` cool Nodes `2+3` (`48-95`, `--interleave=2,3`; `96T` omitted per cooling rule).
- **Model + Draft:** `Qwen3.8-Flash-Next-UD-IQ4_XS` + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `T=0.6`, `top_p=0.95`, `top_k=40`, `n_predict=256`, counterbalanced `5,1,2,3,3,2,1,5`.

| Depth `d` | Mean (t/s) | Warm (t/s) | Delta vs warm `d=5` | Delta vs full `d=5` | Accept Rate | Draft Acc/Round (`d*acc`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | 32.56 | 32.56 | -1.93% | +4.58% | 80.67% | 0.807 |
| `2` | 34.44 | 34.44 | +3.74% | +10.63% | 67.63% | 1.353 |
| `3` | 35.28 | 35.28 | +6.28% | +13.34% | 56.63% | 1.699 |
| `5` | 31.13 | 33.20 | +0.00% | +0.00% | 47.16% | 2.358 |

### Per-Prompt Breakdown (`d=3` mean vs warm `d=5` `r2`)
- `chat_arch`: `33.95` vs `32.04` (`+5.96%`)
- `chat_plan`: `34.14` vs `30.65` (`+11.39%`)
- `code_rust`: `35.47` vs `33.09` (`+7.19%`)
- `code_py`: `37.59` vs `37.01` (`+1.57%`)
