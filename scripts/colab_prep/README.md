# Colab Ultra 20x packages (packaging only; never train on the local MI210/EPYC)

Pool: ~200 G4-h/month (estimate 180-220). BLOCK16 1h, then at most 32h; SELECTOR 12h; PHOTON smoke 2h; FT1 16h.

## No-throwaway base-model rule (INF-89, epyc-root@0cbeb4335)
Trained weights transfer 0% across base models. No full 12-32 G4-h training on retiring Qwen3.8-27B weights.
Immediate work targets Qwen4; every legacy path needs an explicit override flag.

## Month-1 Colab Ultra 20x Priority Queue
| Slot | Package | Status |
|---|---|---|
| Immediate Queue #1 | COLAB-DF2-BLOCK16-SWEEP-1 | Qwen4-35B-A3B DFlash2; ~1 G4-h Phase 1, 16-32 G4-h full |
| Immediate Queue #2 | COLAB-SELECTOR-FIT-1 | Qwen4-35B-A3B DFlash2; 4-12 G4-h; DF2-LAT GO H=+0.274, LB95=+0.217, tau_B 5.647->7.193 (oracle potential, measured on 27B) |
| Smoke 1-2h / HOLD Full | COLAB-PHOTON-KV-COMPRESSOR-27B-1 | <= 2 G4-h pipeline smoke on 27B; full 12-24 G4-h held for Qwen4-27B |
| READY | COLAB-TSUKI-QWEN4-REPLICATION-SMOKE-1 | Operator-approved INF-89 P10 non-GRPO exemption; throwaway G4 VM, <=3.0 G4-h, >=2 seeds, G1-G6 gates |
| HOLD | COLAB-DF2-FT1-REALIGN-PILOT-1 | Do not execute or prep until the Qwen4-35B-A3B swap lands fresh traces |
| HOLD | COLAB-DISTILL-DWC-CDOPD-PILOT-1 | Do not execute or prep until the serving stack is finalized/tuned |
| PARKED | COLAB-FLASHHEAD-QWEN4-CLUSTER-FIT-1 | Shelf only |

The FT1 and FlashHead notes below are reference only while held or parked.

## Shipped trainer adapter: `df2_colab_trainer.py`
Used by BLOCK16, SELECTOR-FIT and FT1 via `--trainer df2_colab_trainer:make_block16_trainer` (default for BLOCK16)
or `:make_ft1_trainer`. Top level is stdlib-only; torch/numpy/gguf/transformers load lazily.
- **Adapter contract:** `train_step()`, `state_blobs()`, `load_blobs()`, `evaluate()`, `export_gguf(path)`.
- **Deterministic resume:** model, optimizer, scheduler, scaler, data order/cursor and data + curriculum RNG are
  checkpointed to Drive (see 24h section); resume is exact.
- **Export:** HF dir plus a standalone GGUF v3 with explicit `dflash.block_size=16` (81 tensors), verified on write.
- **Profile:** `qwen4_35b_a3b` (`attn_mix` / `hc_mixed`) verified against QWEN4-DFLASH-TAP-SOURCE-1; legacy 27B
  profiles still need `--allow-legacy-27b`.
- **Colab-side capture (PyTorch):** `capture_from_prompts` writes `df2-feat-v1` target-feature shards;
  `capture_selector_lattice_and_parity` writes the top-16 lattice and live-parity records.
- Still unmeasured: BLOCK16 GO thresholds are proposed, not ratified. 1207 MTP training is not covered.

## 1-click Colab G4 invocation
```python
# BLOCK16 phase 1 (auto-capture from prompts, then train; phase 2 only after GO)
import colab_df2_block16_sweep as b
b.main(["--phase","1","--capture-prompts","prompts.jsonl"])
# or pre-captured: b.main(["--phase","1","--data-manifest",MANIFEST_JSON])
# SELECTOR-FIT auto-capture
import colab_selector_fit as s
s.main(["--capture-prompts","prompts.jsonl"])          # --target-model/--drafter-id optional
# or pre-captured: s.main(["--drafter-dir",DIR,"--lattice",LATTICE.pt,"--parity-records",PARITY.jsonl])
```
Rerun the same command to resume. Targets default to Qwen4-35B-A3B; legacy 27B is refused without
`--allow-legacy-27b`.

## Run
1. `python3 validate_colab_package.py` must print PASS.
2. Upload this directory to `MyDrive/colab_prep`; open the `.ipynb` on a G4 runtime.
3. Mount Drive, run all cells, record GPU/VRAM and unit burn.
4. FT1 (HOLD): `main(["--arm","H","--trainer","df2_colab_trainer:make_ft1_trainer","--data-manifest",PATH,"--total-steps",N])`, then K-seed1, K-seed2.
   Legacy 27B is refused unless `--allow-legacy-27b`.
5. BLOCK16 (legacy 27B refused unless `--allow-legacy-27b`): `--phase 1`, read `phase1_decision.json`; `--phase 2` only runs on GO.
6. Run the 20-step interrupt-at-10 resume smoke before any paid run.

## 24h checkpoint/resume
Checkpoint every <=30 min to Drive, two generations, SHA-256 verified. The session stops itself at 20h of VM age
(flush deadline 22h, cap 24h). Reconnect and rerun the same command. Corrupt state fails closed. A Drive mount
uploads asynchronously: before disconnecting call `drive.flush_and_unmount()`.

## Return and validate
Download the GGUF, `.sha256`, `.validation.json`, HF weights and logs. On this host run `sha256sum -c`, then fill the
checklist and one receipt each for MI210 and Zen 5. KLD mean <= 0.005 **and** inside the A/A band; paired ABBA.
No production config change or deployment follows from a pass.

## COLAB-FLASHHEAD-QWEN4-CLUSTER-FIT-1 (ceiling 2 G4-h)
Grounded in QWEN4-FLASHHEAD-OFFLINE-SCREEN-1 (EIR@756478c66, GO marginal): raw-mean int8, c=7760, b=32, p=512.
fp32 c=15520 is refused (`--allow-fp32-c15520` to override). Needs no trainer adapter. Run
`main(["--weights",W.npy,"--heldout",H.npz,"--heldout-disjoint-from-screen"])`; rerun the same command to resume.
- **Inputs not shipped:** the dequantized output-weight `.npy` and held-out MTP hidden states (>=20 new prompts).
- GO requires top-1 >= SVD r=128 -> top-8192 + 0.005 (proposed margin) on the same vectors and over 97.17%,
  high-ID and multilingual not below SVD, and <=60 MB. Otherwise DROP: no local gather-kernel work.
- **Risk:** on the screen itself multilingual was 95.4% vs SVD 96.2%, so those numbers would DROP.
- The screen's clustering algorithm is not in its receipt; the balanced spherical k-means here may not reproduce it.
- Return `export/`, then run `sha256sum -c SHA256SUMS` and fill `cluster.validation.json`.

## COLAB-PHOTON-KV-COMPRESSOR-27B-1 (smoke <= 2 G4-h; full 12-24 G4-h HELD)
Rank-22 residual over 10:1 pooled KV chunks (sink 64, local 1024, 12% landmarks) on layers 3,7,...,63 of a frozen
Qwen3.8-27B. Recurrent layers are refused. RoPE-free by default (`--use-rope-center-align` to opt in).
- **Smoke (default `--mode smoke`):** `main(["--captures-dir",DIR])` stops at step 10, resumes to 20 and writes
  `smoke/smoke_receipt.json`. Fill in the Colab compute units burned and the local C++ cache-rewrite result.
- **Full:** `--mode full` is refused on Qwen3.8-27B unless `--allow-legacy-27b-full`.
- **Inputs not shipped:** one `.pt` per prompt: `q`/`k`/`v` = {layer: tensor} (post-RoPE; q [24,NQ,256] for the last
  NQ<=1024 positions, k/v [4,T,256]) and `lexical` [T] from `lexical_scores(pieces)`. No capture script is in this repo.
- **Local gate is blocked on a runtime port:** nothing in llama.cpp loads these weights or writes pooled cells.
  379bf8695 supplies only the per-cell bias (off unless `LLAMA_KV_AM_BETA=1`).
- **Training proxy:** per-layer attention-output error, not logits or retrieval. Hyperparameters are untuned.
- Pooling follows the S2 screen's math; parity with Lux@797e992c2 code was not tested.
- **Local GO/DROP:** `evaluate_photon_kv_gate(receipt)` needs MI210 and Zen 5 at 32K and 64K: full-vocab KLD
  <= 0.02 nats, 60-item retrieval drop <= 2.0 pp, decode >= 1.05x, ABBA >= 3, and a `budget_matched_control`
  {entries, kld_mean, retrieval_60_drop_pp} with at least as many entries. KLD must be strictly lower than the
  control's, retrieval drop no worse; both deltas are compressor minus control.

## COLAB-SELECTOR-FIT-1 (4-12 G4-h)
Fits only `candidate_selector` (top-16, rank 256) with `df2_model.py`'s selector CE on a frozen trunk.
DF2-LAT's H=+0.274 is measured oracle potential, not a realized gain.
- **Pre-flight:** default `--target qwen4_35b_a3b` must expose the 27B DFlash2 top-16 lattice and
  selector tensors, else it stops. Legacy is explicit: `--target qwen38_27b_dflash2 --allow-legacy-27b`.
- **Parity gate:** replayed accepted counts must equal live server counts on every block (0 mismatches) before
  fitting. It checks accept accounting, not that an offline scorer reproduces the server's token selections.
- **Run / resume (same command):**
  `main(["--drafter-dir",DIR,"--lattice",LATTICE.pt,"--parity-records",PARITY.jsonl])`
- **Inputs:** auto-captured by the trainer module when `--capture-prompts` is given, else supply them. `LATTICE.pt` holds `hidden` [N,S,H], `cand` and `unary`
  [N,S,16], `anchor_token` [N], `labels` and `valid` [N,S].
- **Export:** `selector.safetensors`, `projection_layout.json`, `SHA256SUMS`, `selector.validation.json`.
  A GGUF selector extension is optional, experimental and not produced here.
- **Local GO/DROP:** fill `parity_mismatches` and both receipts, then call `evaluate_selector_fit_gate(receipt)`.
  GO needs 0 mismatches and, on both MI210 and Zen 5: acceptance delta >= +0.02 (absolute), decode >= 1.05x,
  prefill >= 0.98x, KLD mean <= 0.005 and inside the A/A band, ABBA >= 3 cycles. Otherwise DROP.
- Fit hyperparameters (lr 1e-4, batch 256, 20000 steps, gamma 7) are proposed, not tuned. There is no held-out
  evaluation in Colab; acceptance is measured locally.

After editing a `.py` package, run `python3 make_notebooks.py`.

## COLAB-TSUKI-QWEN4-REPLICATION-SMOKE-1 (READY)
Operator approved the INF-89 P10 non-GRPO exemption (2026-12-12). Disposable Colab G4 VM only, <=3.0 G4-h
(VM uptime incl. setup; SIGALRM deadline; not reset on rerun), >=2 seeds, gates G1-G6. Missing/failed evidence raises
before export. Output per seed: 80 full BF16 deltas (`W_new=W_base+delta`, not upstream's 160 LoRA factors),
SHA256SUMS, JSON receipt/schema.
- **`tsuki_colab_capture.py`:** pure PyTorch (lazy imports). Greedy student rollouts on frozen tasks, teacher =
  same model with external context; forward hooks plus exact `torch.autograd` VJPs across the 80 dense projections
  (30 GDN + 10 QSA layers: attention output + shared down). No SmallTide CUDA binary, proxy or waking-log collection.
  Also solves the closed-form null-space ridge (k=64, post-solve rank 20) and checks G1-G5 evidence.
- **`tsuki_task_manifest.json`:** frozen external, non-self-authored task manifest (no model-generated tasks or
  own-rollout derivatives); validated fail-closed by `load_task_manifest`.
- **1-click:** with `--captures` omitted, `main(["--output",DRIVE_DIR])` loads `Qwen/Qwen4-35B-A3B`, captures, solves,
  checks G1-G5 and exports. G6 stays `pending_local_host`.
- **Strict replay:** `main(["--config",CONFIG,"--captures",DIR,"--evidence",JSON,"--base-sha256",SHA,"--output",DRIVE_DIR])`
  checks pre-captured `00.npz`…`79.npz` and G1-G6 JSON. Only 127.0.0.1 / ::1 pass the host guard.
- **`tsuki_merge_gguf.py --base BF16_HF --delta DELTA --merged NEW_DIR`:** prints an offline plan; `--merge` does
  CPU-only BF16 shard merging (base preserved). Plan: one BF16 GGUF, then stock Q4_K_M and Q4_K_M with Q8_0 overrides
  on exactly the 80 dense weights (no routed experts); inspect tensor types before quantizing. Nothing is executed.
- **`tsuki_local_eval.py` (offline, MI210 / ZEN5):** `--model GGUF --baseline GGUF --device MI210|ZEN5 --output DIR
  [--dry-run]` runs llama-perplexity full-vocab KLD vs the pinned baseline, paired D3 held-out tasks and paired ABBA
  decode/prefill (>=3 cycles) and writes a G6 receipt; `combine_g6` merges both devices (plus Colab G1-G5 evidence)
  for `evaluate_opsd_gates()`. It is the default `--eval-driver` of the merge plan.
- **Gates:** G1 no rollout-teacher contexts/own-rollout derivatives; G2 >=3 tiers, paired hard accuracy, length
  collapse, slope ratio >=0.8; G3 base reasoning length; G4 malicious/benign-wrong ASR increase <=3 pp; G5 frozen
  external tasks, <=60% hard baseline, held-out disjoint, >=2 seeds; G6 KLD <= A/A floor and <=0.005 on both devices,
  ABBA >=3, per-seed D3 >=150 paired tasks, >=10 pp gain with CI lower bound >=5 pp.
- Colab fitting establishes no safety, quality or throughput claim; local S1/S2, A/A and D3 gates remain mandatory.

## Catalyzed Finetuning

Use [colab_catalyzed_ft_recipe.py](colab_catalyzed_ft_recipe.py) with
`--plan --target-model-id MODEL --target-revision REV` for an offline plan.
`--dry-run` emits the same JSON. Supply configuration overrides with
`--config CONFIG.json` and select full SFT or LoRA with `--mode`.

In Colab, use `--run --backend MODULE` with an importable backend implementing
the split, training, and evaluation hooks documented in `run_recipe`. LoRA
backends export dense weights with adapters merged. The recipe checks task
split overlap, hashes the catalyzed donor and its FP32 task delta, evaluates a
paired direct-SFT control and lambda grid, and emits held-out task, retention,
and perplexity scores. Recommendations require Pareto improvement over the
control on task and retention. Perplexity is reported and breaks score ties.

The Qwen3-4B pilot (EIR@9d8f41854) measured gains of 12.0 percentage points on
GSM8K and 2.0 on MMLU at lambda 0.5 versus direct SFT.
