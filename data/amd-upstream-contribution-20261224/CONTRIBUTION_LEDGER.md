# AMD-UP-0 Contribution Ledger (2026-12-24)

Offline, read-only. No GPU execution, no network, nothing posted. Builds on AMD-UP-1/2 (`cpu-candidates.md`, `gpu-candidates.md`) and the 2026-12-08 ledger/`candidate-register.md`; dispositions are carried over, not upgraded. Machine-readable twin: `CONTRIBUTION_LEDGER.json`.

## Source refs (`/mnt/raid0/llm/llama.cpp`)
| Branch | SHA | Subject |
|---|---|---|
| `production-consolidated-v13.1` | `b50185a545b9a21511a828424ae4be5f69121d56` | fix(hip-exl3,fattn,dflash): v13.1 EXL3 M=33..63 guard + 4-wave BK32 + moe_small32 + mixed Q8/Q4 FA_ROWS_INPLACE + adaptive DFlash2 np4 cap |
| `experimental/v14-consolidated-20261221` | `398afd226df67d1f053778b48bea883b3489bdf6` | feat(v14-consolidated): fold DS41F dual-schema, TD-SERVER-PRETEMP, 3-PR pre-tokenizer regex uplift |
| `experimental/v14-davetha-mmq-20261221` | `fecf7b799fe15ae3f7f7dc988865366fc3e3ba73` | feat(hip-v14): default-off GGML_HIP_MMQ_CDNA_NO_STREAMK & GGML_HIP_MMQ_IQ4_NL levers |
| `experimental/v14-glimmer15-20261221` | `4ad48b4e19760f64ef8e5ef383ca1c8115db6814` | feat(v14-glimmer15): Phase A forward-port #26841/#35153/#35170 + EOM parser |
| `experimental/v14-lever-registry-sprawl-20261221` | `aa4f5884ea2525543585fd8f8487f71c94125603` | chore(v14-hygiene): register 307 post-7c367be77 levers (339 total) |
| `experimental/v14-loyal-tq1-fwht-20261222` | `c7d0fd0872c1371c39f199b3bd2d2afbce19d3b9` | feat(quant,fwht,hip): port LoyalAI explicit-post Hadamard metadata/graph & gfx90a TQ1_0 matvec/dequant |
| `experimental/v14-spec-ns-rollback-20261222` | `7f5552681f4f78739d57c2b455dbd553e28ccaf1` | test(spec): SPEC-NS-ROLLBACK-AND-PADBLOCK-DET-1 offline W=8 sweep |

Toolchain (version checks only): ROCm 6.2.0-66, HIP 6.2.41133-dd7f95766, AMD clang 18.0.0git (roc-6.2.0). The handoff's "ROCm 6.2.4" is not what this host reports; upstream master needs ROCm >= 6.3.

## Handoff overlap
AMD-UP-1/2 are complete: reused, not redone. AMD-UP-3/4 deliverables are in this directory. AMD-UP-5/6 untouched. G1 receipts stay in `data/amd-up4-20261204/`.

## Candidate register
| ID | Target | Dev | Candidate | SHAs | Disposition | License |
|---|---|---|---|---|---|---|
| G1 | llama.cpp | gpu | Q8_0 SET_ROWS 32-lane sub-warp kernel (set-rows.cu hunk) | 97873eae1 | selected-seq1-not-draft-ready | MIT (llama.cpp); no Apache-2.0 introduced |
| G2 | llama.cpp | gpu | multi-WG float4 ARGMAX | d3c836d57, 932491382 | needs-evidence | MIT |
| G3 | llama.cpp | gpu | M=1 wave64 GEMV (mmvf.cu hunk of a8ca0cc48) | a8ca0cc48 | needs-evidence | MIT |
| C1 | llama.cpp | cpu | AVX-512 quantize_row_q8_K | 56fe8ef0a, 93f975c87 | needs-evidence | pending attribution review |
| C2 | llama.cpp | cpu | radix ARGSORT for MoE router rows | 9cb1c3d61 | needs-evidence | MIT |
| C3 | llama.cpp | cpu | parallel radix TOP_K | 7a9293152 | needs-evidence | MIT |
| C4 | llama.cpp | cpu | AVX-512 ggml_vec_tanh_f32 (reserve) | 87abdb232 | discover-reserve | MIT |
| A1 | AITER | gpu | gfx90a support / semantic-mapping issue (questions only) | 3d9acf320 (embeds AITER .co binaries; not a contribution) | draft-questions-only | UNVERIFIED (AITER license not reviewed offline) |

Only G1 has a durable receipt; its gate (W32 only for low block counts, since n_rows=512 regressed up to +50.4%) remains unmet. Nothing here is ready to file.

## Stale README / hardware reconciliation
- Stated target hardware: 2x MI210 (64 GiB each) + EPYC 9655 96T. This work ran no device query, so it does not attest that; the 2026-12-08 ledger recorded one MI210 visible from its container. Treat the count as unreconciled until a live inventory.
- README: still cites v10 production and the internal "AMD AI Lab" name publicly (see 2026-12-08 ledger section 4); not modified here.
- Handoff ROCm 6.2.4 vs host 6.2.0.
- MI300X / MI350X / MI350P: unmeasured locally. No claims made.
