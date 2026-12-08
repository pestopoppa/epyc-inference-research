# Colab Ultra 20x packages (packaging only; never train on the local MI210/EPYC)

Pool: ~200 G4-h/month (estimate 180-220). FT1 ceiling 16h; BLOCK16 1h, then at most 32h.

## Not yet runnable end to end
- **No trainer adapter ships here.** `--trainer module:factory` must supply `train_step()`, `state_blobs()`,
  `load_blobs()`, `export_gguf(path)` and, for BLOCK16, `evaluate()`. `dflash2_ft/train_df2.py` saves only at
  completion, has no data cursor/RNG resume, and has no Qwen4-35B-A3B profile; MTP training is not in it.
- RadixArk revision and geometry are unpinned; served-quant feature captures and their hash manifest do not exist here.
- RadixArk uses `attn_mix`: local validation waits on QWEN4-DFLASH-TAP-SOURCE-1. 1207 MTP waits on its P1 baseline.
- BLOCK16 still targets Qwen3.8-27B (existing tooling). Confirm or retarget before spending hours.
- BLOCK16 follows FT1's data/roundtrip pipeline and uses its winning objective.
- BLOCK16 GO thresholds are proposed here, not measured or previously ratified.

## Run
1. `python3 validate_colab_package.py` must print PASS.
2. Upload this directory (plus your adapter) to `MyDrive/colab_prep`; open the `.ipynb` on a G4 runtime.
3. Mount Drive, run all cells, record GPU/VRAM and unit burn.
4. FT1: `main(["--arm","H","--trainer","mod:make","--data-manifest",PATH,"--total-steps",N])`, then K-seed1, K-seed2.
   Legacy 27B is refused unless `--allow-legacy-27b`.
5. BLOCK16: `--phase 1`, read `phase1_decision.json`; `--phase 2` only runs on GO.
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

After editing a `.py` package, run `python3 make_notebooks.py`.
