# COLAB-TORCHSPEC-V2-DF2-REPLAY-PILOT-1 — GO (TorchSpec v2 Capture-Once + Strided Replay Validated)

- **Date:** 2026-12-29 (Session `S4: Colab`)
- **Hardware & Cost:** Colab Ultra `A100` (`40 GiB`), `192.82s` total wall time, `0.00 CU` immediate delta (`1,549.87 -> 1,549.87 CU`, `<= 0.6 CU` if settled asynchronously, `<< 38.0 CU` cap; torn down cleanly to `0.00 CU/hr`, `Active assignments: 0`).
- **Model & Dataset:** `Qwen/Qwen3-4B-Instruct-2507` (BF16, 36 layers, hidden 2560, taps `[6,12,18,24,30]`) with 2-layer DFlash2 drafter (`block_size=8`, `anchor_cap=64`, `fc_norm=true`), `ultrachat_200k` (`n_train=128`, `n_val=32`, 3 epochs, `seed=42`, `crc32c` immutable shard store).
- **Tests:** `15/15` venv pytest PASS (`tests/test_colab_torchspec_v2_df2_replay.py`), `0` ruff.
- **Permanent Archive:** `/mnt/raid0/llm/artifacts/torchspec_v2_df2_replay/`.

## Headline Results

| Gate / Arm | Result | Notes |
|---|---|---|
| **Capture-Once Speedup** | **`3.21x`** (`P=18.66s`, `R_2=8.65s`; online `S=20.21s`, **`2.34x`** online/replay epoch 2) | Target backbone deleted after capture; epochs 1/2/3 took `9.05s / 8.65s / 8.68s` |
| **20-Step Interrupt-at-10 Disk Resume** | **PASS (`exact=true`)** | `max_abs_weight_diff=0.0`, `max_abs_loss_diff=0.0`, identical SHA-256 `c0ec50c7...`, final loss `7.785991668701172` |
| **Template / Token-ID / Loss-Mask Parity** | **PASS (`ok=true`)** | `4/4` multi-turn conversations, `0` token mismatches, `0` mask mismatches, `0` prefix violations |
| **`strided` (`epoch_schedule/v1` resampled)** | **`MAL = 1.1946`**, `CE = 6.9529`, `acc@1 = 19.12%` | **Winner** (`+0.0459 MAL` / `-0.269 CE` vs `dense`; `+0.0043 MAL` / `-0.056 CE` vs `fixed_epoch0`, less train overfit `5.730` vs `5.047`) |
| **`fixed_epoch0`** | `MAL = 1.1903`, `CE = 7.0085`, `acc@1 = 18.61%` | Overfits earlier (`final_train_loss=5.047`) |
| **`dense`** | `MAL = 1.1487`, `CE = 7.2221`, `acc@1 = 14.84%` | Weakest held-out MAL & CE across `7,755` val anchors (`61,060` supervised positions) |

## Decision
**GO** — Adopt TorchSpec v2 capture-once `crc32c` hidden-state replay + `strided` epoch-specific anchor resampling + disk-persisted checkpoint/resume as the default training harness whenever `COLAB-DS41F-1214-DFLASH2-DRAFTER-1` (still on strict `0.00 CU` hold) is un-held.
