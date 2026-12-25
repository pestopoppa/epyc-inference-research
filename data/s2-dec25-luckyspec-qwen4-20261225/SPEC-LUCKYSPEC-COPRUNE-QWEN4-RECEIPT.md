# SPEC-LUCKYSPEC-COPRUNE-REPLAY-1 · 2026-12-25

Captured the first 128 tokens of each existing DS41F corpus input, code and prose, after tokenizing with Qwen4 and enabling tokenizer special-token handling. Each input ran in a fresh Qwen4-35B-A3B-Q8_0 context, with one prefill batch, CPU affinity 40–43, four inference threads, and GPU offload disabled.

`LLAMA_MOER_EXTRACT=1` in the prebuilt `wt-s2-route-moer-cpp/build-moer-cpu/bin` library reported 40 layers, 256 experts, 128 tokens and zero nonfinite logit values for both passes. Its stderr output summarizes the last token and batch aggregates. The capture executable links to that library and chains its own evaluation callback to copy the graph tensors at each layer.

[Code trace](code.npz) · [Prose trace](prose.npz) · [Replay JSON](SPEC-LUCKYSPEC-COPRUNE-QWEN4-RECEIPT.json)

Each NPZ contains `tokens` [128], `logits` [128,40,256] from `ffn_moe_logits`, and `ids` and `weights` [128,40,8] from `ffn_moe_topk` and the fused `ffn_moe_weights` node. The packer checks every rank against the saved logits and verifies that the exact captured FP32 weights agree with softmax over the selected eight at FP32 tolerance. The extractor’s mean top‑8 mass statistic uses the full 256-way softmax. Replay uses the captured top‑8-normalized weights.

Replay compares unpruned target, core-only CoPrune and residency-aware CoPrune-Cost with windows 4, 6 and 8, minimum ranks 2, 3 and 4, and pure CPU or per-layer cache caps of 24, 39, 53 and 63. The extra Qwen4 CoPrune-Cost sweep uses a residual-mass threshold of 0.1. DS41F uses the existing rank-only traces and zero residual threshold. Qwen4 accounting uses 3,342,336 bytes per routed expert, verified from the three Q8_0 GGUF expert matrices across all 40 layers. The hybrid cache model charges misses for both DDR and PCIe transfers.

DriftGuard remains isolated and default-off. Results describe offline routed-expert traffic and dropped routing mass on the captured token windows. Live verifier acceptance, task accuracy and throughput require a live rollout.

## Representative replay

Window 6, minimum rank 3, 39 resident slots per layer. CoPrune-Cost uses zero residual threshold in this comparison.

| Model / domain | Unpruned DDR GB | CoPrune DDR GB | CoPrune-Cost DDR GB | CoPrune dropped routes | CoPrune-Cost dropped routes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 code | 29.299 | 14.202 | 14.048 | 27.65% | 14.87% |
| Qwen4 prose | 39.162 | 21.668 | 21.361 | 29.54% | 17.91% |
| DS41F code | 1336.293 | 722.490 | 704.573 | 24.59% | 13.43% |
| DS41F prose | 1652.877 | 991.508 | 972.764 | 25.21% | 15.52% |

## Reproduction

Run from the research worktree. The capture executable uses the existing MOER build. Compile only the callback driver.

```bash
export HIP_VISIBLE_DEVICES=-1 LLAMA_MOER_EXTRACT=1
p() { nice -n 19 taskset -c 40-43 "$@"; }
base=/mnt/raid0/llm
kernel="$base/tmp/wt-s2-route-moer-cpp"
lib="$kernel/build-moer-cpu/bin"
research="$base/epyc-inference-research"
py="$research/.venv/bin/python"
model="$base/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
corpus="$research/data/ds41-verify-20261204/traces/corpus"
output=data/s2-dec25-luckyspec-qwen4-20261225
raw=$(p mktemp -d)
p g++ -std=c++17 -O2 -I"$kernel/include" -I"$kernel/ggml/include" \
  scripts/analysis/luckyspec_router_capture.cpp "$lib/libllama.so.0.0.11518" \
  "$lib/libggml-base.so.0.16.0" -Wl,-rpath,"$lib" -o "$raw/capture"
for domain in code prose; do
  p "$raw/capture" "$model" "$corpus/$domain.txt" "$raw/$domain" \
    >"$raw/$domain.log" 2>&1 || exit 1
  p "$py" scripts/analysis/luckyspec_router_pack.py "$raw/$domain" "$output/$domain.npz" || exit 1
done
p "$py" scripts/analysis/luckyspec_coprune_replay.py --qwen-root "$output" --residual-lam 0.1 \
  --out "$output/SPEC-LUCKYSPEC-COPRUNE-QWEN4-RECEIPT.json"
```
