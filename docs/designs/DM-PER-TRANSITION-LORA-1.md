# DM per-transition LoRA design

## Goal and motivation

Specialize `:8198` `KnowLine-4B-Gen5.5.Q8_0` (`PelaAI/KnowLine-4B-Gen5.5`,
Apache-2.0) across `ingress`, `post_frontdoor`, `phase_a`, and
`post_specialist`. Separate adapters let each transition learn its own decision
dynamics. Include the Wave CG `c4555d99` one-token `thinking_tier` decision
(`none`, `concise`, `deep`) where applicable, preserving its edge context.

## Why native GPU LoRA

PTE tuning (`intake-4304`) requires CPU-only, 4 KiB-aligned BF16 weights
(~8 GB), incurs 38.2 ms mmap/TLB shootdowns per swap, and breaks on Q8_0's
34-byte block alignment and GPU 2 MiB VMM. `:8198` runs on ROCm0 MI210 with
`-ngl 99 -np 4`.

Native `llama-server --lora` targets one shared frozen Q8_0 base and multiple
rank-4/8 GGUF adapters (~8–16 MB each). The intended per-request/per-slot
selection is `lora: [{"id": k, "scale": 1.0}]`, with ~0.5–1.5 ms overhead,
zero weight-swap mmap or associated TLB shootdowns, and full KV prefix-cache
preservation per adapter slot. Verify concurrent selection, cache isolation and
reuse, adapter sizes, and overhead on the deployed binary before relying on
these assumptions; stop rollout if unsupported.

## Data and leakage controls

Extract post-Wave-CE/CF/CG `logs/progress/*.jsonl` with
`scripts/colab_prep/extract_dm_transition_trajectories.py`; optionally include
`autopilot_journal_1.jsonl`. Produce views for the four exact edges and a
`multitask` baseline view containing their union. Record source versions,
extraction configuration, schema, edge, task ID, decision label, and applicable
`thinking_tier` label. Exclude rows without valid labels or task IDs and report
counts and exclusions by edge and source. Target >= 500–2,000 labeled rows per
edge; report shortfalls before training.

Assign every task and all its edges to one deterministic split using
`sha256(seed:task_id)`, mapping the digest uniformly to 80% train, 10% val,
10% test. Normalize task IDs before hashing; deduplicate trajectories and keep
related examples under the same canonical task ID. Freeze the seed, manifest,
and splits before training. Fit preprocessing and calibration on train/val
only; reserve test for the single pre-registered comparison.

## Training and paired gate

Use `scripts/colab_prep/colab_dm_transition_lora.py` on Colab Ultra with a total
target budget of ~0.5–1.0 G4-hours. First run the mandatory 20-step Drive resume
smoke: interrupt at step 10, resume from Drive, and verify completion and
checkpoint/optimizer continuity. Train a shared rank-8 multitask adapter and
four edge-specific rank-4/8 adapters using the frozen splits; predeclare rank,
training budget, and selection criteria using val only. Export GGUF LoRAs with
`convert_lora_to_gguf.py` and publish a SHA-256 manifest covering base identity,
adapters, data/split manifest, and training configuration. Verify budget,
artifact sizes, and script interfaces.

Run `scripts/colab_prep/eval_dm_transition_lora_ab.py` on the same held-out
examples and server conditions, pairing predictions and latency by task and
edge. Arm A uses one prefix-cached multitask rank-8 LoRA; Arm B uses four
per-transition rank-4/8 LoRAs. Report per-edge and macro F1, delta macro F1 in
percentage points, per-arm p95 latency and its difference in ms, and calibrated
`thinking_tier` ECE with sample counts. Fit calibration on val only and apply
it unchanged to test; report ECE by tier and edge where sample size permits.
Record warmup, concurrency, cache state, failures, and edge sample counts.
Use equal traffic and measurement conditions.

Pre-register the decision before inspecting test results:

- `GO_PER_TRANSITION` iff `delta_macro_f1 >= +2.0 pp` AND
  `delta_p95_latency_ms <= +5.0 ms`, with calibrated `thinking_tier` ECE
  reported and calibration validated on held-out data.
- Otherwise `STOP_PREFER_MULTITASK_LORA`. Missing metrics, invalid calibration,
  unsupported selection, or incomplete paired evaluation also stop promotion.

Define latency as end-to-end request latency and delta as B minus A; compute
macro F1 as the unweighted mean of the four edge-level F1 scores, with each
edge's label averaging fixed in the evaluation manifest before the test run.
No numerical ECE threshold is implied by this gate; investigate calibration
regressions before enforcement.

## Local rollout and rollback

After verifying the deployed binary's flag and request semantics, restart the
existing `:8198` launch with its current base, ROCm device, `-ngl 99 -np 4`,
and these additional flags in this exact order:

```sh
--lora /path/to/ingress.gguf --lora /path/to/post_frontdoor.gguf \
--lora /path/to/phase_a.gguf --lora /path/to/post_specialist.gguf
```

Confirm server-reported IDs and map each edge to its ID; do not assume IDs
from filenames. Select the corresponding adapter with
`"lora": [{"id": k, "scale": 1.0}]`. Load the multitask adapter in a separate
comparable serving configuration for Arm A; verify hashes and base compatibility.
Shadow first: preserve existing authoritative decisions, run paired adapter
requests, and check edge mapping, tier calibration, errors, latency, concurrency,
and prefix-cache isolation before enforcement. Enforce only after the gate and
shadow checks pass, with an explicit operator rollout decision.

For immediate request-level rollback set the selected adapter's scale to `0.0`
if the server confirms that behavior; otherwise route traffic to the existing
baseline. Remove `--lora` flags and restart to unload adapters as the persistent
rollback. Confirm baseline outputs and health after rollback; removing flags
requires a restart and is not instantaneous.

## Morphik 4B Recipe Fold (2026-12-20, intake-4350)

- Optional `--best-of-n` selects passing teachers by reward, token cost, then task ID.
- Frozen pre-decision tool outputs receive a canonical SHA-256 and bounded metadata preview;
  decision features retain their existing leakage controls.
- Assistant-only SFT loss masking is on by default and recorded in the training plan;
  prompt, system, user, and tool-output tokens do not contribute to loss.
- An optional 24-feature self-agreement GBDT estimates escalation probability from votes;
  assess calibration on held-out data before operational use.
- Additional Colab budget: **0.0 G4-h**.
