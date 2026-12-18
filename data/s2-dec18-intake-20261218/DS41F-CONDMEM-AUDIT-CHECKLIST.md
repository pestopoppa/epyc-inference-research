# DS41F-CONDMEM-AUDIT-PATTERNS-1 audit checklist

no unlicensed CHORUS code copied; no retraining

| Gate | Passed | Failures |
|---|---|---|
| residency_and_bytes | False | simulated prefetch: nn.Embedding + model.to(device) without real CPU offload; FSDP FULL_SHARD/HYBRID_SHARD without real CPU offload is not residency evidence; missing measured counter minflt (ggml_gather_rows_e4m3_e8m0_prof_read); missing measured counter majflt (ggml_gather_rows_e4m3_e8m0_prof_read); missing measured counter n_bytes_src (ggml_gather_rows_e4m3_e8m0_prof_read) |
| distribution_parity | True | - |
| serving_cost | False | stored param growth (+50.65% on 1B) ignored; learned linear FLOPs (+0.91%) ignored; chunked FP32 Sigsoftmax buffer (0.49 GiB) ignored; depth comparison not compute-matched (24L+250M vs 28L); exporter format mismatch (torch.save .pt vs documented BF16 safetensors) |
| aggregate_task_means | False | win claimed on 7/8 tasks but full mean 54.84->54.67 does not improve |
| license_eval_reference | False | repository has no LICENSE: no code copying or reproduction claim; eval_paper_suite.py depends on missing external eval_reference (paper_eval_reference) |
| dsv41_engram_receipts | True | - |

## Checklist

- [ ] Real residency: measured minflt/majflt/n_bytes_src, not nn.Embedding+to(device)
- [ ] Folded I/O parity: keep z+logsigmoid(alpha*z+gamma), separate in/out tables, quant parity
- [ ] Total serving cost: params, FLOPs, 0.49 GiB FP32 buffer, compute-matched depth, export format
- [ ] Full 8/8 task mean, never k-of-N subsets
- [ ] LICENSE and eval_reference present before copying/reproducing
- [ ] Reuse llama-dsv41-engram.cpp profiler receipts; no CHORUS/Voltron loader there
