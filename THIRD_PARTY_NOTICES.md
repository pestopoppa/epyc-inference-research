# Third-Party Notices

This repository's first-party material is licensed under MITNC-1.0 (`LicenseRef-MITNC-1.0`, see `LICENSE`).
The third-party material listed below is **outside that grant**: it keeps its own upstream license, its own license
files must be preserved, and nothing here relicenses it. Inventory source: `research/deep-dives/intake-20261223-dec23/w0d.md`
(epyc-root), verified against tracked files at the time of the relicense.

| Path | Upstream / holder | License |
|---|---|---|
| `research/eagle-official/` | SafeAI Lab (SAIL), EAGLE (90 tracked files) | Apache-2.0 (LICENSE) |
| `scripts/benchmark/vendor/oolong/` | Amanda Bertsch (oolong) | MIT (LICENSE) |
| `scripts/kernel_rnd/exl3/fixtures/sushi_mit/` | Theinruj Toranavikrai; David Dalcu | MIT (LICENSE) |
| `scripts/toc/LICENSE-slipstream-MIT.txt (covers helpers in scripts/toc/compaction_judge_shim.py)` | Kilian A. Lieret, Carlos E. Jimenez (slipstream) | MIT |
| `research/frspec/FR-Spec/ (164 tracked files)` | thunlp FR-Spec (arXiv:2502.14856) | NO license file is vendored. The vendored README carries an MIT badge, which is unverified here (no network at sweep time). OUTSIDE the MITNC-1.0 grant; upstream terms govern and must be confirmed against the upstream repository before any redistribution. |
| `research/specmquant/SpecMQuant/ (336 tracked files)` | thunlp SpecMQuant (arXiv:2505.22179) | NO license file is vendored. The vendored README carries an MIT badge, which is unverified here. OUTSIDE the MITNC-1.0 grant. Five source files (src/reduction_utils.cuh, src/qgemm/w4a8_qqq/w4a8_gemm_qqq.cu, src/qgemm/w4a8_qqq/common/{mem,base}.h, src/qgemm/gptq_marlin/gptq_marlin.cu) carry their own Apache-2.0 headers. |
