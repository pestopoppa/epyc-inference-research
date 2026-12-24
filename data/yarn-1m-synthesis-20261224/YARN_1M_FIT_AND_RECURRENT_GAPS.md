# YARN-1M: 1M fit and recurrent-state evidence

## 1M fit and recommended route

The strongest measured 1M route in the current receipts is **Qwen4-35B-A3B-Q4_K_M on one MI210 using native QSA, `-ctk q8_0 -ctv q4_0`, and the QSA VRAM fix**. The certified real-filled-depth NIAH receipt records 9/9 exact passkey retrievals at 256K, 512K, and 1.0M (10/50/90% depth); at 1M it processed 999,507–1,000,104 tokens, used 62,187 MiB peak VRAM, and decoded at 89.4–97.9 tok/s with zero PCIe paging. This proves the 1M shape fits on a single MI210; it does not require the second card or CPU offload. Use `-ub 2048` for the certified 1M config (`QSA-2M-VRAM-FIX-MI210-CERTIFIED.json`); the separate real-depth ladder also reports 1M at `-ub 256`.

For the older Qwen3.8-27B Q8_0 YaRN line, the filed evidence is weaker for 1M: it records 128K/240K/500K decode at 17/12/7 tok/s and attention KV reads around 10% of HBM, while the 512K YaRN plan explicitly hinges on memory fit. The earlier fit estimates (about 54 GiB with q4_0 KV; about 69.9 GiB lean) were called optimistic by roughly 15 GiB after the 500K A1 run measured 63.9 GiB. Consequently, this receipt set does not establish a 27B 1M fit or recommend that route. The route recommendation above is the measured Qwen4 QSA shape; it should not be generalized to the 27B model.

## Gated-DeltaNet / linear-recurrent state past 262K

The available evidence documents the state mechanism and snapshot semantics, but **does not establish long-range quality or information retention past 262,144 tokens**. The Qwen4 1M certification demonstrates end-to-end NIAH retrieval on a hybrid model through 1M, but it does not isolate Gated-DeltaNet state retention from QSA attention retrieval. The 27B 500K throughput receipt is likewise not a recurrent-state retention test.

Implementation evidence describes Gated-DeltaNet as order-dependent recurrent state: checkpoints serialize recurrent state (and convolution history) at selected rollback slots; attention KV is separate. The KPF analysis explicitly says attention-KV selection/injection does not establish parity for the order-dependent GDN state and calls for separately validated recurrent composition plus full-state parity/drift. Its design proposes per-layer composed-versus-sequential state error curves and continuation scoring (KL, top-1, logits NMSE), but these are gates/plans, not measured retention results. Thus beyond 262K, the defensible finding is “mechanism and checkpoint behavior documented; recurrent-state quality/retention unmeasured.”

## Sources

- `data/2026-12-12/QSA-1M-NIAH-CERT-MI210.json`: measured 1M configuration, retrieval cells, throughput, and VRAM.
- `data/2026-12-12/QSA-2M-VRAM-FIX-MI210-CERTIFIED.json`: 1M `-ub 2048` and 2M `-ub 256` resident certification; `data/2026-12-12/QSA-1M-UB256-RESIDENT-REAL-DEPTH-MI210.json`: filled-depth ladder.
- `/mnt/raid0/llm/views/epyc-root-main/handoffs/active/long-context-program.md:327-329`: QSA fit progression and certification; `:164-169`: YARN-1M question and 27B memory caveat.
- `/mnt/raid0/llm/views/epyc-root-main/handoffs/active/long-context-program.md:365`: 27B 128K/240K/500K decode and attention-HBM observation, attributed there to `/mnt/raid0/llm/tmp/inf22-strategy-memo-20261107/MEMO.md` (that scratch file is absent in this workspace view).
- `/mnt/raid0/llm/views/epyc-root-main/research/kpf-analysis/ak-intake-20261121/SNAPSLOT-READ.md:9-19`: GDN state and convolution snapshot semantics and numerical caveat.
- `/mnt/raid0/llm/views/epyc-root-main/research/kpf-analysis/ak-intake-20261121/cacheclip-DESIGN.md:182-185`: native-window scope and proposed hybrid recurrent drift/quality gates.
- `/mnt/raid0/llm/views/epyc-root-main/research/deep-dives/intake-20261209-dec9/w2d-kv-recomp-and-memory-bench.md:28`: recurrent parity gap is distinct from attention KV evidence.

**Disposition:** a measured single-MI210 1M route is established for Qwen4-35B-A3B QSA. The 27B 1M fit and isolated GDN retention past 262K remain unsupported by the cited measurements; do not present either as proven.
