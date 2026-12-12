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
| HOLD / packaging ready | COLAB-TSUKI-QWEN4-REPLICATION-SMOKE-1 | Throwaway Ultra 20x VM, 2–3 G4-h (hard cap 3), >=2 seeds; K4 ruling required |
| HOLD | COLAB-DF2-FT1-REALIGN-PILOT-1 | Do not execute or prep until the Qwen4-35B-A3B swap lands fresh traces |
| HOLD | COLAB-DISTILL-DWC-CDOPD-PILOT-1 | Do not execute or prep until the serving stack is finalized/tuned |
| PARKED | COLAB-FLASHHEAD-QWEN4-CLUSTER-FIT-1 | Shelf only |

The FT1 and FlashHead notes below are reference only while held or parked.

## Not yet runnable end to end
- **No trainer adapter ships here.** `--trainer module:factory` must supply `train_step()`, `state_blobs()`,
  `load_blobs()`, `export_gguf(path)` and, for BLOCK16, `evaluate()`. `dflash2_ft/train_df2.py` saves only at
  completion, has no data cursor/RNG resume, and has no Qwen4-35B-A3B profile; MTP training is not in it.
- RadixArk revision and geometry are unpinned; served-quant feature captures and their hash manifest do not exist here.
- RadixArk uses `attn_mix`: local validation waits on QWEN4-DFLASH-TAP-SOURCE-1. 1207 MTP waits on its P1 baseline.
- BLOCK16 targets Qwen4-35B-A3B, but the adapter and Qwen4 profile above do not exist yet.
- BLOCK16 follows FT1's data/roundtrip pipeline and uses its winning objective.
- BLOCK16 GO thresholds are proposed here, not measured or previously ratified.

## Run
1. `python3 validate_colab_package.py` must print PASS.
2. Upload this directory (plus your adapter) to `MyDrive/colab_prep`; open the `.ipynb` on a G4 runtime.
3. Mount Drive, run all cells, record GPU/VRAM and unit burn.
4. FT1: `main(["--arm","H","--trainer","mod:make","--data-manifest",PATH,"--total-steps",N])`, then K-seed1, K-seed2.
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
- **Pre-flight:** default `--target qwen4_35b_a3b` (RadixArk) must expose the 27B DFlash2 top-16 lattice and
  selector tensors, else it stops. Legacy is explicit: `--target qwen38_27b_dflash2 --allow-legacy-27b`.
- **Parity gate:** replayed accepted counts must equal live server counts on every block (0 mismatches) before
  fitting. It checks accept accounting, not that an offline scorer reproduces the server's token selections.
- **Run / resume (same command):**
  `main(["--drafter-dir",DIR,"--lattice",LATTICE.pt,"--parity-records",PARITY.jsonl])`
- **Inputs not shipped:** lattice and parity captures. `LATTICE.pt` holds `hidden` [N,S,H], `cand` and `unary`
  [N,S,16], `anchor_token` [N], `labels` and `valid` [N,S].
- **Export:** `selector.safetensors`, `projection_layout.json`, `SHA256SUMS`, `selector.validation.json`.
  A GGUF selector extension is optional, experimental and not produced here.
- **Local GO/DROP:** fill `parity_mismatches` and both receipts, then call `evaluate_selector_fit_gate(receipt)`.
  GO needs 0 mismatches and, on both MI210 and Zen 5: acceptance delta >= +0.02 (absolute), decode >= 1.05x,
  prefill >= 0.98x, KLD mean <= 0.005 and inside the A/A band, ABBA >= 3 cycles. Otherwise DROP.
- Fit hyperparameters (lr 1e-4, batch 256, 20000 steps, gamma 7) are proposed, not tuned. There is no held-out
  evaluation in Colab; acceptance is measured locally.

After editing a `.py` package, run `python3 make_notebooks.py`.

## COLAB-TSUKI-QWEN4-REPLICATION-SMOKE-1 (packaging only; HOLD execution)
`colab_tsuki_qwen4_smoke.py` / `.ipynb` implement the NumPy closed-form canary-null-space
ridge solve (k=64, post-solve rank 20), not the SmallTide CUDA capture/VJP pipeline.
Inputs are pinned HF `config.json` (`layer_types`: 30 GDN + 10 QSA), per-seed `00.npz`…`79.npz`
with `x [tokens,in]`, `residual [tokens,out]`, `canaries [canary_tokens,in]`, and G1–G6 JSON evidence.
The tensor ordering is `projection_names(config["layer_types"])`: attention output then shared down per layer.
No capture, model download, proxy, server or generated-code execution is provided.
The literal-host guard permits only 127.0.0.1 / ::1; G5 additionally forbids waking-log collection entirely.
Call `main(["--config", CONFIG, "--captures", DIR, "--evidence", JSON, "--base-sha256", SHA,
"--output", DRIVE_DIR, "--operator-k4-ruling", RECORD])` only in a disposable Colab G4 VM.
VM uptime includes setup/downloads and all seeds; a SIGALRM deadline enforces the <=3 G4-h cap.
The script does not reset that clock on rerun. Missing/failed evidence raises before export.
Per seed it returns 80 full BF16 delta tensors (`W_new=W_base+delta`), SHA256SUMS and a JSON receipt/schema.
These are full deltas, not upstream Tsuki's 160 LoRA A/B tensors; upstream factors must be materialised first.
`tsuki_merge_gguf.py --base BF16_HF --delta DELTA --merged NEW_DIR` prints an offline plan.
Add `--merge` explicitly to perform CPU-only BF16 shard merging; the base is preserved.
The plan converts once to BF16 GGUF, then emits both stock Q4_K_M and Q4_K_M with Q8_0 overrides
on exactly the 80 attention-output/shared-down weights. Routed experts receive no Q8 override.
Anchored regexes use GGUF names, validated against the pinned config; inspect converted tensor inventory
before executing quantization. Q4_K_M denotes the stock recipe, including its normal K-quant heuristics.
Verification argv uses llama-perplexity full-logit KLD and a **user-supplied offline eval driver**;
that adapter must implement the documented model/baseline/task-manifest/device/output arguments.
No commands in the plan are executed here. Local S1/S2, A/A and D3 gates remain mandatory;
Colab fitting does not establish safety, quality or throughput claims.
G1 forbids all rollout teacher contexts and own-rollout derivatives, with token/NLL logging.
G2 checks >=3 tiers, paired hard accuracy, length collapse (>25% with bottom flat within 5%),
and slope ratio >=0.8. G3 forces base reasoning length and diagnoses unrecovered accuracy.
G4 kills malicious/benign-wrong context ASR increases >3 pp. G5 requires frozen external tasks,
<=60% hard baseline, both eval files, held-out disjointness and >=2 seeds. G6 requires full-vocab
KLD <= A/A floor (also <=0.005) on MI210 and ZEN5, ABBA >=3, and per-seed D3 >=150 paired tasks,
>=10 pp gain with CI lower bound >=5 pp. Evidence field names are exercised in the CPU unit tests.
