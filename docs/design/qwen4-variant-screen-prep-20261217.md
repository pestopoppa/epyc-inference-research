# Qwen4 optional variant screening preparation

This is an offline plan, not a conversion, inference result, or deployment recommendation. All gates are pending; define thresholds and datasets before execution. The referenced intake file was unavailable in this worktree environment; the intake details below come from the task request and require source verification.

- **Lean v3 (intake-4197):** isolate the attention delta `base + 1.15*(Swift-base)`; hold NVFP4 and expert quantization unchanged. Gate conversion and load on tensor-diff, metadata, and KLD parity against the intended reference; document tolerances and measured results before deciding.
- **HyperAlignment (intake-4200):** compare base with the scale-1.0 LoRA adapter under DFlash2 interactive and MTP batch configurations. Gate conversion/load and metadata parity, then repeat refusal and safety evaluations on both arms.
- **TableFree (intake-4201):** prepare Q3 and Q4 GGUF candidates. The intake reports a 22.9 percentage-point TriviaQA closed-book drop; this is a reported result, not a reproduction. Require both closed-book trivia and retrieval-grounded slices for each candidate, in addition to conversion/load and metadata parity.

For every candidate record source and base revisions and hashes, tensor names/shapes/dtypes, architecture and quantization, tokenizer and special tokens, chat template, conversion and loader revisions and arguments. Record adapter revision/hash and target modules for LoRA. Record reference artifacts, datasets, tolerances, actual measurements and failures alongside each future gate; a checklist is not evidence that a gate passed.

## Graphene side-quest carryover

Keep this separate from TableFree screening: plan footprint, ABI compatibility and thermal studies. No phone-fit claim is made; the validator requires `phone_fit_claimed=false`. No training or production weight swap is authorized by this plan.
