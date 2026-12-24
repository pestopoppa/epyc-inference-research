# CPU-IQ2-VNNI-CODEGEN-SCREEN-1 (2026-12-24) — preliminary DROP
- Audit: shipped GCC libggml-cpu IQ2_XXS/XS/S, IQ1_S/M dots have 0 `vpdpbusd`, 0 zmm; AVX2 `vpmaddubsw`+`vpmaddwd` only. Handoff premise (existing VNNI IQ2 kernels / MSVC-only PR) is false here.
- Microkernel (1 core, Zen5, decoded u8 x s8, per-32 scales): parity EXACT. Cache-resident 1.35x; DRAM-sized stream 1.06x.
- Cache-resident VNNI dot = ~25 GB/s IQ2_XXS-equivalent vs ~13 GB/s per-core DDR5 share (52.5 GB/s over 4 cores): dot is not the bottleneck; grid decode is.
- 48T/pp512 ABBA not run: no patched kernel exists. Only GGUF on disk: Qwen3.5-2B-UD-IQ2_M (no IQ1).
- Verdict: DROP (preliminary); reopen only as a new "write VNNI IQ2 kernel with vectorized decode" task.
