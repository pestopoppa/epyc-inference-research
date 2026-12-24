# DS41F-EPOCH op-identity audit (2026-12-24) — BLOCKED
- Exists: lightning indexer graph op `src/models/deepseek41.cpp:994,1002`; CPU kernel `ggml/src/ggml-cpu/ops.cpp:25969`; TOPK fusion `ops.cpp:26591-26650`, `ggml-cpu.c:10500`.
- Missing: any epoch/generation-stamp membership structure (0 grep hits).
- Companion `github:i-qbu/singul` is not pinned/present, so epoch reset and ordering invariants (RI4501-A01) cannot be checked. Op identity is UNPROVEN.
- Note: `GGML_CPU_LID_TOPK_FUSED` comment says default OFF, but code (`ops.cpp:26603`) enables it unless set to 0. Pin it explicitly.
- A C++ patch is needed (`GGML_CPU_LID_EPOCH` toggle). BF16 gate fusion is ablated separately.
- Script: `/mnt/raid0/llm/tmp/run_ds41f_epoch_abba.sh` (aborts if the binary lacks the toggle).
