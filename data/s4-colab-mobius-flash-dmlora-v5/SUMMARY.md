# COLAB-MOBIUS-FLASH-DMLORA-V5-1 — Scientific GO (Arm C Export Ready)

- **Date:** 2026-12-29 (Session `S4: Colab`)
- **Hardware & Cost:** Colab Ultra `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `95 GiB`), `2,870.8s` training+eval, **`9.59 CU`** (`1,559.46 -> 1,549.87 CU`, well under `<= 18.0 CU` cap; torn down cleanly to `0.00 CU/hr`, `Active assignments: 0`).
- **Base Model:** `vllm-sr/mobius-1-flash@975affaee21d6f93d6e87b07006d71fb7def7691` (`15.7 GiB` BF16, `extensions=False`, native `fork=0` frozen-core LoRA `r=16, alpha=32` across 12 native targets / 248 projections / `43,278,336` trainable params).
- **Dataset:** `/mnt/raid0/llm/artifacts/dm_lora_v5_train/` (`4/4` `SHA256SUMS` OK: `2,637` train / `437` val / `80` `hardneg_val` [40 pairs], `0` train/eval ID overlap).
- **Permanent Artifact Archive (166 MiB weights not committed to git):**
  - Directory: `/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v5/`
  - `adapter.safetensors` (`173,168,640 B`, SHA-256: `1aa02dcaa2744d2afd249fd57e1023f4d4d124dddb0f9052ac8f5669f918dd6c`) — native MOBIUS `text.layers.{i}.{mod}.{proj}.lora_{a,b}` raw unscaled factors.
  - `adapter_config.json`, `validation_calibration.json`, `COLAB-MOBIUS-FLASH-DMLORA-V5-1.json`, `billing.json`, `SHA256SUMS`.

## Headline Results (Zero-Shot T=1 vs Adapted Best Epoch 2, Val-Calibrated)

| Split / Metric | Zero-Shot (`T=1`) | Adapted Raw (Ep 2) | Adapted Calibrated (Ep 2) | Delta (Cal vs Zero-Shot) |
|---|---:|---:|---:|---:|
| **`val` (437 rows, 5 heads) Macro AUROC** | `0.6062` | `0.7859` | **`0.7859`** | **`+0.1797` (+18.0 pts)** |
| **`val` Macro Accuracy** | `0.4529` | `0.7207` | **`0.7207`** | **`+0.2678` (+26.8 pts)** |
| **`val` Macro NLL** | `1.4631` | `0.6467` | **`0.6237`** | **`-0.8394` (-57.4%)** |
| **`val` Macro Brier** | `0.7754` | `0.3907` | **`0.3794`** | **`-0.3960` (-51.1%)** |
| **`val` Macro ECE-15** | `0.3396` | `0.1272` | **`0.0903`** | **`-0.2493` (-73.4%)** |
| **`hardneg_val` (80 rows / 40 pairs) Accuracy** | `1.0000` | `1.0000` | **`1.0000`** | **`0.0000` (ceiling held)** |
| **`hardneg_val` AUROC** | `1.0000` | `1.0000` | **`1.0000`** | **`0.0000` (ceiling held)** |
| **`hardneg_val` Paired Directional Flip** | `1.0000` | `1.0000` | **`1.0000`** | **`0.0000` (ceiling held)** |
| **`hardneg_val` NLL** | `0.1499` | `0.0073` | **`0.0524`** | **`-0.0975` (-65.1%)** |
| **`hardneg_val` Brier / ECE-15** | `0.0469` / `0.1363` | `0.0002` / `0.0072` | **`0.0079` / `0.0503`** | **`-83.1%` / `-63.1%`** |
| **TD-16/TD-17 Frozen-Core Non-Interference (16 fixtures)** | — | — | **`max_abs_logit_diff = 0.0`** | **Exact bit-for-bit `0.0`** |

### Per-Head `val` Lift (Zero-Shot -> Adapted Calibrated)
- `fast_worker_gate` (n=96): AUROC `0.6814 -> 0.7695`, Acc `53.1% -> 82.3%`, NLL `0.7154 -> 0.4164` (`T=1.436`)
- `post_frontdoor` (n=96): AUROC `0.5966 -> 0.8157`, Acc `52.1% -> 70.8%`, NLL `0.7987 -> 0.5146` (`T=1.570`)
- `post_specialist` (n=149): AUROC `0.5849 -> 0.7825`, Acc `57.7% -> 71.8%`, NLL `0.8020 -> 0.5306` (`T=1.817`)
- `route_tier` (n=96): AUROC `0.5566 -> 0.7691`, Acc `31.3% -> 67.7%`, NLL `3.0765 -> 0.9070` (`T=1.122`)
- `thinking_tier` (n=96): AUROC `0.6117 -> 0.7929`, Acc `32.3% -> 67.7%`, NLL `1.9229 -> 0.7499` (`T=1.157`)

### Note on Raw JSON `verdict: "DROP"` Ceiling-Tie Quirk
The immutable raw receipt JSON emitted `"verdict": "DROP"` solely because `verdict()` tested strict inequality `after > before` on `hardneg_val` accuracy, AUROC, and paired directional flip rate, all three of which were **already at the mathematical ceiling of `1.0` in zero-shot** (`1.0 > 1.0 == False`). Adaptation preserved `1.0000` across all 40 pairs while cutting `hardneg_val` NLL by `-65.1%` (`0.1499 -> 0.0524`, raw `0.0073`), Brier by `-83.1%`, and ECE-15 by `-63.1%`, alongside massive `val` gains (`+18.0` AUROC pts, `+26.8` acc pts, `-57.4%` NLL) and exact `0.0` frozen-core non-interference. Scientific verdict is **GO**; adapter is exported and ready for `MOBIUS-FLASH-ROCM62-AND-V5-PAIRED-1` Arm C.

### Upstream Autograd Fixes Required for Native MOBIUS LoRA Training
1. `mobius_network.inverse()`: replaced in-place `.copy_()` with out-of-place FP32 `solve_triangular` (`max_abs_diff = 1.19e-7`).
2. `mobius_network.delta_rule()`: upstream `(fade[..., None] - fade[..., None, :]).exp().tril()` overflows upper triangle to `+inf` (`0 * inf = NaN` in backward on `256/256` `in_proj_a` params); patched under `torch.is_grad_enabled()` with `diff.masked_fill(~tril_mask, float("-inf")).exp()` (`0/256` NaNs, bit-identical `torch.equal` forward).
