# AMD-UP-4 Provenance, measurement and license review (2026-12-24)

Offline, read-only. Builds on `data/amd-up4-20261204/amd_up4_provenance_audit.json` and `amd_up4_rocm624_abba_receipt.json`; nothing re-measured.

## Candidate provenance
| ID | Provenance | License | Status |
|---|---|---|---|
| G1 | fork-owner authored; warp-parallel rewrite of upstream `quantize_f32_q8_0_block` (MIT); audit PASS | MIT; no Apache-2.0 introduced | strongest |
| G2, G3, C2, C3, C4 | own code, per earlier ledgers | MIT-compatible (not re-audited today) | needs evidence |
| C1 | `56fe8ef0a`/`93f975c87` touch IQK files; fresh clean re-implementation required | pending attribution review | blocked |
| A1 / AITER | not reviewed; `3d9acf320` embeds AITER `.co` binaries | AITER license UNVERIFIED | no code to contribute |

## Production-era discipline
Source refs are `production-consolidated-v13.1` (`b50185a54`) and `experimental/v14-*` (SHAs in the ledger). v14 branches are experimental and not a basis for upstream claims. CPU microbenchmarks predating the 2026-11-29 bandwidth reset (C1) must be re-measured before quoting.

## gfx90a capability / guard verification
`ggml/src/ggml-cuda/set-rows.cu` selects the W32 kernel only under `GGML_CUDA_CC_IS_CDNA2(...)` (line ~406; the file comment at line 113 describes it), within `GGML_USE_HIP` per the 2026-12-04 audit. Static check only; no GPU run today. Recorded ABBA (ROCm 6.2.x, MI210): bit-exact on 16/16 runs; faster at n_rows<=64, up to +50.4% slower at n_rows=512, so an upstream PR needs the low-block-count gate.

## License audit (MIT / Apache-2.0)
llama.cpp is MIT. The reviewed G1 hunk has no copyright/SPDX/"adapted"/AITER strings and no Apache-2.0 code. Not audited today: other candidates' hunks line by line, AITER (license unknown offline), vendored `.co` blobs. DCO sign-off requires the operator.

## Hardware disclosure
Measured (prior receipts): MI210 gfx90a, ROCm 6.2.x host. MI300X, MI350X and MI350P are **unmeasured locally**; no claim about them is made. Any public text must also disclose the fork build and ROCm 6.2.x (upstream needs >= 6.3), and that the target is 2x MI210 64 GiB + EPYC 9655 96T per the brief, which this review did not live-verify.
