# DF2-DRAFT-SHARED-COMPUTE-BUF-1 — Safe CPU Prototype & Live Parity (`93ab7d3c7`)

- **Branch / Commit:** `s2-v14-df2-shared-buf-20261225@93ab7d3c7` (atop `eb237a79b`, `+311/-6` LOC + `tests/test-shared-compute-buf.cpp`, default-OFF `LLAMA_SHARE_COMPUTE_BUFFERS=0/1`)
- **Patch:** `df2_shared_compute_buf_v14.patch`
- **Safety Guards:** Generation counter on shared buffer growth -> `ggml_backend_sched_buffers_stale` forces graph rebuild (`can_reuse` / OPT-146 cache safely bypassed), cross-context sync before compute, fail-closed refusal on PP / `LLAMA_GRAPH_CACHE_SLOTS>1` / `sched_catchup`.
- **Unit Test (`test-shared-compute-buf`):** **ALL PASS** (`gen 1->2` stale invalidation PASS, `11/11` interleaved bit-exact, peak compute-buffer bytes `98,304 -> 65,536`, **`-33.3%`**).
- **Live CPU Parity (`Qwen4-35B-A3B-Q8_0 + DFlash2-BF16`):** Log confirmed `draft context shares the target compute buffers`; **`2/2` bit-exact greedy parity**, identical draft acceptance **`19/26` vs `19/26`** (CPU `RssAnon` delta negligible at `-3.74 MiB`; primary payoff is MI210 VRAM).
- **Next Gate:** S1 MI210 HIP graph-capture invalidation guard + live VRAM savings receipt to close `[x]`.
