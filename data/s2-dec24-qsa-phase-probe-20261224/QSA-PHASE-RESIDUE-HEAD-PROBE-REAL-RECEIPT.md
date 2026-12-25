# QSA-PHASE-RESIDUE-AND-HEAD-PROBE-1 — offline real-capture receipt (2026-12-25)

Inputs: `qsa_gvr_score_dumps/{ctx32k,ctx256k}` (Qwen4-35B-A3B, 10 layers, steps 0-7). Script: `scripts/analysis/qsa_phase_residue_head_probe.py`. JSON: same name `.json`.

**Caveat 1:** ctx32k and ctx256k are byte-identical (all 280 files, sha256). The 256k dump is NOT an independent capture (same first ~18K-token window). Counted once.
**Caveat 2:** no INF-77 / `LLAMA_DSV41_CAND_COMPACT` capture exists on disk. The R_head compaction table and the DS41F mod-8 test are not run. The comparator and plan are harness-only.

## t mod 4 phase (top-k token indices, non-saturated rows only)
- Aggregate hist [41983980, 41943040, 41902100, 41943040], chi2 = 79.921894 (df 3, crit 7.814728). Statistically rejects uniformity at n = 1.7e8, but the max deviation is about 0.1% (tiny effect).
- Per (layer, step), 40 cells: 0 reject, max chi2 = 2.0.
- Token scores are block-constant in 4-token groups (fraction 1.0). The indexer selects whole 4-blocks, so t mod 4 aliasing is structurally absent at this granularity. The residual skew comes from row-edge truncation.
- r vs r+S recurrence (layer 3, step 0): Jaccard 0.834871 (S=1), 0.757183 (S=4), 0.724259 (S=8). Residue-histogram cosine = 1.0. There is no phase drift between r and r+S.

## R_head (softmax mass of selected blocks, 4 heads, layer x step 0 only)
Mean over 10 layers: captured [0.7925, 0.8138, 0.7899, 0.8118], random control about 0.697, recency/echo control [0.6073, 0.6921, 0.6555, 0.6663]. Captured beats random by about 0.1, but some layers have a captured minimum of 0.5921. Proxy: plain q.k/sqrt(128) softmax over causal compressed keys, not the true indexer weighting.

## Live needle pass
Remains. It needs the Qwen4 t mod 4 In-sequence-Padding needle sweep at 32K/64K, DS41F t mod 8, and INF-77 captures with COMPACT=1 vs 0.
