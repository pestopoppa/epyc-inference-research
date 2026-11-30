# DFlash2 drafter fine-tune pipeline (DF2-FT-1 / DF2-BLOCK16 / DF2-SPECZIP-DPACE-PREP-1)

Target: Qwen3.8-27B (zero-rewrite portable to Qwen3.8-Flash-Next and Qwen4-27B via `model_profile.yaml`).
Drafter: z-lab DFlash2 (block 8 now; block 16 planned). Champion: C14 `eee3da838` / C25 `e2248eb21`.
Pilot plan: `/mnt/raid0/llm/tmp/df2-block16-train-20261118/spec.draft.json` (not published).

| file | role |
|---|---|
| `df2_feature_dump.cpp`, `CMakeLists.txt` | on-policy target feature dump; out-of-tree build against the champion store |
| `df2_dump_format.py` | `df2-feat-v1` (BF16) and `df2-speczip-v1` (SpecZip 16x) shard contract: writers, reader, `seal`, `check`, `prep-requests` |
| `speczip_codec.py` | SpecZip 16x PCA-RWF hidden-state compression/decompression codec (`arXiv:2611.35534v1`), `fc.bias=False` centering resolution (`mean_in_subspace`), direct-on-code GEMM, serving `W <- (W B) B^T` fold, exact `NMSE = E_perp + E_q` logging |
| `model_profile.yaml`, `model_profile.py` | declarative profile registry (`qwen38_27b`, `qwen38_flash_next`, `qwen4_27b`) isolating target/drafter geometry for zero-rewrite portability |
| `df2_model.py` | PyTorch DFlash2 drafter with llama.cpp semantics + CE/KL/selector losses, D-PACE/D-PAKL (`valid_tokens` norm + two-stage masking), SpecZip direct-on-code path, and left-padding invariance |
| `train_df2.py`, `train_block16.yaml` | offline-feature trainer (reference and Automodel fallback), CLI flags for `--profile`, `--loss-weighting`, `--dpace-norm`, `--speczip-direct`, `--fold-speczip-on-save` |
| `gguf_to_hf.py` | BF16 drafter GGUF -> HF dir; warm-start without downloading the z-lab repo |
| `export_gguf.sh`, `verify_drafter_gguf.py` | HF -> `convert_hf_to_gguf.py` (DFlash2DraftModel) -> Q8_0, then metadata/tensor gate |
| `smoke_test.py`, `test_dflash2_prep.py` | CPU smoke (33 checks w/ `--roundtrip`) + `unittest` suite covering D-PACE, SpecZip 16x, `model_profile.yaml`, and 6 left-padding invariance tests |

## Facts these tools rely on (C14 `eee3da838` / `DF2-SPECZIP-DPACE-PREP-1`)

- **No llama.cpp change is needed for the dump.** `llama_set_embeddings_layer_inp` and
  `llama_get_embeddings_layer_inp` (`src/llama-ext.h:178,182`) give layer-input hidden states for every token
  of a decode. The DFlash speculative path already uses them (`common/speculative.cpp:918,1003`), and the
  store's `libllama.so` exports them. The tap ids are layer-input ids, i.e. HF `target_layer_ids + 1`
  (`conversion/qwen.py:706-709`). For the 27B that is `[6,20,34,48,62]`. qwen35 records
  `t_layer_inp[il]` only for `il < n_layer` (`src/models/qwen35.cpp:156`), so the final hidden comes from
  `llama_get_embeddings_ith` with pooling NONE.
- **Block 16 adds no parameters.** The drafter has no per-position weights: the MASK embedding is shared, the
  model uses NeoX RoPE, the conv is a kernel-2 in-block shift, and the selector is token-indexed. A
  block-8 checkpoint therefore loads into a block-16 model unchanged. Only `dflash_config.block_size`
  changes. `smoke_test.py` asserts both points: the parameter count is identical, and slots 0-7 still shift
  when 8 MASK rows join the non-causal block. That shift is why the config uses a {8,16} curriculum.
- **D-PACE `valid_tokens` normalization (`arXiv:2605.18810v1`, `Lucas-TY/D-PACE @ f36bad6`).** Official
  SpecForge D-PACE divides by `float(bsz)`, which in `df2_model.py` (`bsz=1`, `A=64`, `B=16`) inflates
  `main` by `128x-3,456x` and drowns `selector_weight * sel_loss`. Defaulting `dpace_norm="valid_tokens"`
  divides by the constant valid-token count (independent of `q`/`W`), preserving exact D-PACE block-to-block
  gradient proportionality and invariance across batch/anchor counts while keeping `main` O(1) balanced with
  `sel_loss`. Two-stage masking (`smooth -> 1.0` before `cumprod`, `prefix * valid` before reverse `cumsum`)
  handles both cropped tails and internal holes cleanly.
- **SpecZip 16x PCA-RWF & `fc.bias=False` centering (`arXiv:2611.35534v1`).** `llama.cpp/src/models/dflash.cpp`
  has no `fc.bias` tensor (`fc.weight` feeds directly into `enc.output_norm` RMSNorm). Using
  `basis_mode="mean_in_subspace"` puts the unit mean direction `u0 = mu / ||mu||` explicitly in the orthonormal
  retained subspace `B` (with `b_0 >= 1`), guaranteeing `(I - P_S) mu == 0` to machine precision (`~1e-15`).
  Training runs direct-on-code `(y_hat + bar_c) @ (W @ B).T` and serving folds `W <- (W @ B) @ B.T` with
  zero residual bias and zero GGUF schema change.
- **Runtime.** C14/C25 reads `dflash.block_size` from the GGUF (default 16 if the key is absent, so
  `verify_drafter_gguf.py` treats absence as a defect). It clamps n_max to `block_size - 1`
  (`common/speculative.cpp:1457-1462`). Graph sizes follow `dflash_block_size`.

## Dependencies & CPU Verification

- Available now: torch 2.6 CPU, numpy, safetensors, transformers, gguf and pyyaml in
  `/mnt/raid0/llm/venvs/llama-gguf-convert`. Run both:
  - `/mnt/raid0/llm/venvs/llama-gguf-convert/bin/python -m unittest -v test_dflash2_prep.py`
  - `/mnt/raid0/llm/venvs/llama-gguf-convert/bin/python smoke_test.py --work /tmp/df2-smoke --roundtrip`
- Not installed: NeMo Automodel, and any ROCm torch. System `python3` has no torch or numpy. The
  `ml-training` venv is empty.
