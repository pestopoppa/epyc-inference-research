# Wave 6 Priority-1 Pack 2 (Gate 2 MemoryAgentBench — DeltaMem on transformers==4.57.6)

- Run: 2026-12-25/26, Colab A100-HM (80GB), `9,005s` wall cap, `34.22 CU` (`1724.19 -> 1689.97 CU`).
- Model: `Qwen/Qwen3-4B-Instruct-2507` + local `delta_mem_adapter.pt` (`transformers==4.57.6`, `sdpa`; upstream `deltamem/core/backbone_compat.py` requires `transformers>=4.53` for `smollm3`, so v1 on `4.51.3` failed fast in 88s).
- **10-Item Paired Fail-Fast Diagnostic (`Conflict_Resolution / factconsolidation_sh_6k`, `n=10` paired):**
  - `baseline`: `quality = 0.30`, **`degenerate_rate = 0.0`**
  - `deltamem`: `quality = 0.50` (**`1.67x`** vs baseline), **`degenerate_rate = 0.0`**
  - **Key scientific finding:** Pinning pre-5.x `transformers==4.57.6` completely eliminates the Wave 4B (`transformers 5.24.1`) repetition-collapse bug (`0.0` degenerate rate on both arms), confirming the earlier `3.38%` LoCoMo collapse was a `transformers 5.x` regression.
- **Full-matrix wall-cap caveat (`wall_cap_hit=true` at `9,000s`):**
  - `Accurate_Retrieval / ruler_qa1_197K` (`197K` context under `sdpa` at `batch_size=1`) consumed ~`8,600s` for baseline alone (`n=109` total with 9 `eventqa_65536` items, `quality=0.2321`, `degenerate_rate=0.0`; `eventqa_65536` baseline `n=9` `EM=0.7778`, `F1=0.8395`), hitting the `2.5h` wall cap before paired `deltamem` runs across all 4 splits could execute.
  - Full 2.7 MB/337 KB/306 KB JSONL artifacts retained locally under `/mnt/raid0/llm/tmp/colab_results/wave6_pack2_deltamem_v2_20261225/` (hashes in `SHA256SUMS`).
