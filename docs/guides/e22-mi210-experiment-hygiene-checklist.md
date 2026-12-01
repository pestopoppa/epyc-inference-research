# EPYC 9655 (`E22`) & MI210 (`gfx90a`) Experiment-Hygiene Checklist

On-demand AutoKernel & benchmark checklist (`OP-D3` option A). Distills `intake-3106` discipline under `MEASUREMENT.md` and `AGENTS.md` without installing raw Zen 2 / GeForce priors or adding always-on prompt tokens.

## 1. Hardware Era, Lock & Residency Preflight

- **EPYC 9655 (`E22-cpu-membw-ddr5-5600-20261129`, Zen 5 NPS4, 12ch DDR5-5600, AVX-512 VNNI/VBMI):** Run `scripts/session/preflight_membw.sh` before (and after sustained sweeps; `hsmp.py` retired). Floors: q0 24T `>=105 GB/s` (nominal `117.8-124.8`), 48T `248.8 GB/s`, 96T `>=420 GB/s` (local `539.3`, `--interleave=all` `485.9`), host `DIMMA~F < 85C`. Pre-2026-11-29 CPU timings are cross-era invalid; never reopen DF-interleave/APBDIS/FCLK. Check NUMA page-cache state (`AG-15`: buffered page cache beats `O_DIRECT` `+45-66%` under memory caps).
- **MI210 (`gfx90a` CDNA2 wave64, 104 CUs, 64 GB HBM2e, ROCm 6.2, PCIe 4.0 x16):** Acquire `region-lock` (CPU) or an MI210 window before compute. Never nest `region-lock` around self-locking tools; never treat SMT siblings (`96-191`) or `nice 19` as isolation; never let subagents run unlocked compute.
- **Store & GPU residency:** Serve production v10 from `/mnt/raid0/llm/kernels/production/{cpu,gpu}` (never `llama.cpp/build/bin`). Prove binary contents via `SHA256SUMS` or `strings <lib> | grep <KNOB>` (never `mtime`). Prepend the build's `LD_LIBRARY_PATH`, run `scripts/utils/verify_ggml_linkage.sh`, and sample non-zero VRAM + KFD process count **during** the run (never `ldd` alone or post-exit).

## 2. Pre-Coding Situation Card, Cost Fit & Controls

- **Declare upfront:** arm category (`OPTIMUM | BASELINE | CANDIDATE`), `instrument_class` (`serving` vs `bench` — cross-class comparisons refused), exact served vs delta artifacts, and stop/futility rule (formal gates are futility-only at interim looks).
- **Linear verify-cost law (`SD-05`):** Fit `a + b*rows` (+ `c*rows*miss` for MoE) before tuning draft depth `K` or `--spec-draft-p-min`; optimal `p_min` scales with `b/a` (`SD-03`).
- **Vocab, FT & CPU verify priors:** Audit code/symbol/non-EN coverage before trimming draft sub-heads (`SD-04`). Apply the `SD-06` 3-model negative prior against same-horizon quant-mismatch FT (distinct from untrained horizon gaps like `block=8->16`). On Zen 5 MoE verify, check dot-product work splitting across threads (`MS-10`).
- **Two-sided fired-knob control (`BOUNDED-NULL-1`):** Confirm fast-path log witness and positive control in **both** arms; missing power or fired-knob witness = `untested`, not negative.

## 3. Replay, Shape & Equivalence Traps

- **No fixed-anchor offline `tau` scoring:** Fixed-stride scoring inflates accepted length (`3.03` vs live `2.50`) by skipping hard post-rejection decode starts.
- **No forced-answer acceptance:** Forced replay inflates acceptance (`0.89-0.90` vs free-gen `0.83-0.86`); reserve forced replay for A/A timing spread (`~0.06%`).
- **No short-run, warm-cache, or repeat-prompt extrapolation:** Short runs (`+27%->+2%`), warm caches (`+21%->+0.3%`), and repeat prompts against context-reading drafters (`ngram-mod`) inflate gains; always include a non-context control arm.
- **Floor unit & rolling windows (`FLOOR-UNIT-1`):** Calibrate gating floors at `n >= 24` with explicit `unit` (`arm | session | process`) and report worst rolling window alongside aggregate.
- **3-level equivalence & verify shape:** Declare equivalence level (bit-exact / margin-class near-tie / distribution KLD) and verify/LM-head shape (`-ub`, `-b`, `K`, `np`). Never blame tree/KV logic for shape-induced attention flips without matched-prefix linear replay; outside exact-identity regimes use fail-closed KLD (`PL-23` / `MG-18`). Rescore banked outputs deterministically before regenerating inference.

## 4. Excluded Zen 2 / GeForce Inversions (`intake-3106` — DO NOT APPLY)

Raw `alesha-pro/inference-optimization-playbook` targets Zen 2 (EPYC 7642, AVX2, NPS1, DDR4, PCIe 3.0) + RTX 3090 GeForce. All 6 items below invert on EPYC 9655 `E22` + MI210 `gfx90a`:

| Playbook ID | Zen 2 / GeForce Premise | Why Excluded on EPYC 9655 `E22` / MI210 `gfx90a` |
|---|---|---|
| `MS-03` PDEP workaround | Zen 2 PDEP runs in slow microcode | Zen 5 executes 3-cycle hardware PDEP — do not rewrite around PDEP. |
| `MS-17` AVX2-only fallback | Zen 2 lacks AVX-512 | Zen 5 has native 512-bit AVX-512 VNNI/VBMI (`GGML_IQK=1`). |
| `MS-04` NPS1 near-CCX pin | 1-socket NPS1 4ch DDR4 | `E22` is NPS4 12ch DDR5-5600; test local/quarter/half vs `--interleave=all`. |
| `MS-14` 24T CPU cap | 4-8ch DDR4 saturates at 24T | 12ch DDR5-5600 scales to 48T (`248.8 GB/s`) & 96T (`539.3 GB/s`); physical cores only. |
| `PL-07` PCIe 3.0 prefetch | PCIe 3.0 H2D/D2H bottleneck | Host uses PCIe 4.0 x16 (`~22-25 GB/s` pinned DMA, ~2x bandwidth). |
| `PF-07` `gpu-unlock` FP32 | Consumer GeForce FP32 cap | MI210 `gfx90a` CDNA2 wave64 has full-rate MFMA FP32 + 64 GB HBM2e (`1.64 TB/s` peak). |

## 5. CI Hygiene & Verdict Provenance

- Run `python3 scripts/checks/hygiene_prose_to_lint.py scripts/ docs/guides/` (`HYG001`-`HYG005`).
- Record commit SHA + artifact path + protocol ID directly on verdicts; never emit quarantined Vidya belief tags or ephemeral OS temp paths in durable docs or receipts.
