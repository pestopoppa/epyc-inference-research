# MaxCrush (intake-4199) vs DS41F-1214 evidence packet

Task `DS41F-1214-GAP-96T-DSPARK-PREP-1`. Offline; no server contacted.

## Capacity

- Backbone: 91.47 GiB; with 43L+MTP+1M packed MLA (895.38 MiB): 94.02 GiB (100.95 GB)
- Host Engram RAM: 24.32 GiB
- exceeds_single_mi210_64gib = True
- dual_mi210_no_xgmi_pcie_accounting_required = True
- 96 GB decimal = 89.41 GiB < 94.02 GiB; do not conflate GB/GiB

## Evidence checklist

- [ ] Obtain codec/decoder access (closed invram-run, NVIDIA-specific kernels): not available locally
- [ ] Paired KLD vs AD-MXFP4 1214 on identical prompts/tokenizer/template (none in supplied evidence)
- [ ] Confirm LoRA parity (comparator runs uncensored LoRA; card does not)
- [ ] GiB/GB device-capacity accounting incl. 1M packed MLA and host Engram RAM
- [ ] Dual MI210 split: PCIe traffic accounting, no XGMI
- [ ] Matched 1214 baseline from this prep (not the 1017 artifact)

## Comparator

Current :8074 is 1214 AD-MXFP4 + LoRA; 1017 Nov 30 receipts are `historical_1017_feasibility_context` only.

## EXO intake-4230 (quarantined)

- single_stream_tps: ~201 — `QUARANTINED_STAGE1_UNVERIFIED`
- c8_aggregate_tps: 854 (claimed 123.1/user; 854/8=106.75) — `QUARANTINED_STAGE1_UNVERIFIED`
- c16_aggregate_tps: 1127 (claimed 80.4/user; 1127/16=70.44) — `QUARANTINED_STAGE1_UNVERIFIED`
- c32_aggregate_tps: ~1802 — `QUARANTINED_STAGE1_UNVERIFIED`
- ttft_25k_s: 5.01 — `QUARANTINED_STAGE1_UNVERIFIED`
