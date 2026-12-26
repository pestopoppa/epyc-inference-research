# Wave 6 Priority-1 Pack 2 v3: Gate 2 MemoryAgentBench Paired 4-Split Reproduction (PASS — 1.354x vs 1.31x Paper!)

- Run: 2026-12-26, Colab Blackwell G4 (96GB), `1,765s` (`29.4 min`), `5.58 CU` (`1678.91 -> 1673.33 CU`).
- Model: `Qwen/Qwen3-4B-Instruct-2507` + local `delta_mem_adapter.pt`, `transformers==4.57.6` (`sdpa`), `0.0` degenerate rate across `136/136` paired evaluations (`68` paired questions across `7` official sources covering all `4/4` MemoryAgentBench splits; skips the `197K` `sdpa` bottleneck).
- **Per-split strictly paired results:**
  - `Conflict_Resolution` (`sh_6k` + `mh_6k`, `n=20`): baseline `0.2167` -> DeltaMem **`0.2667`** (**`1.231x`**; `sh_6k 0.30 -> 0.40`, `mh_6k 0.1333 -> 0.1333`).
  - `Accurate_Retrieval` (`eventqa_65536`, `n=20`): baseline `0.7500` -> DeltaMem `0.7500` (`1.000x` exact tie).
  - `Test_Time_Learning` (`icl_banking77` + `icl_trec_coarse`, `n=20`): baseline `0.6500` -> DeltaMem `0.6500` (`1.000x` exact tie).
  - `Long_Range_Understanding` (`detective_qa` `n=6` + `infbench_sum_eng_shots2` `n=2`, `n=8`): baseline `0.1147` -> DeltaMem **`0.2507`** (**`2.186x`**; `detective_qa 0.0639 -> 0.2320`, `infbench_sum 0.2669 -> 0.3067`).
- **Aggregate:** `mean_split_ratio = 1.354x` (**PASS**, within `+/-20%` of paper `1.31x`; `+3.4%`); unweighted macro-average quality `0.4328 -> 0.4793` (`1.107x`).
- **Caveats:** Bounded `68`-question paired sample across `7` sources (vs `3,671` full matrix); `detective_qa` (`n=6`) drives a large share of the `2.186x` LRU ratio. Proves `transformers==4.57.6` eliminates the Wave 4B (`5.24.1`) repetition-collapse bug (`0.0` degenerate rate throughout). Trimmed per-question JSONLs retained locally under `/mnt/raid0/llm/tmp/colab_results/wave6_pack2_deltamem_v3_20261226/` (hashes in `SHA256SUMS`).
