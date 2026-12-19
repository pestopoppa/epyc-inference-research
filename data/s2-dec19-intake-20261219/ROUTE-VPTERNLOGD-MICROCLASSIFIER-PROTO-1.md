# ROUTE-VPTERNLOGD-MICROCLASSIFIER-PROTO-1

**Verdict: GO_SHADOW**

SPEECH-MACOS-SCREEN-SIDECAR-GATE-1 has no real Mac dataset on disk; this prototype was screened on real frozen orchestrator uncertainty_shadow telemetry.

## Gate checks
- exhaustive_parity_pct_eq_100: PASS
- text_le_32KiB_and_vpternlogd_present: PASS
- p95_us_with_packing_lt_5: PASS
- heldout_accuracy_ge_incumbent: PASS

## Dataset
- File: `/mnt/raid0/llm/views/epyc-orchestrator-main/data/trace/uncertainty_shadow.jsonl`
- SHA-256: `9a2c4c421f8e643183faaad3fa6cdbecf83124c465a94056bc7e5286cab81019`
- Rows: 21414 (train 14989 / calibration 2142 / held-out 4283), deterministic temporal 70/10/20 (file order); zero index overlap
- Classes: frontdoor, none, coder_escalation, other; input bits: 85
- Held-out bit-vectors also present in train: 450 of 751 unique
- chosen_action: frontdoor*, None(no model action), coder_escalation, other; decision_source is a shared feature, so many rows are rule-determined.

## Accuracy (same held-out split)
- Incumbent (logistic_l2): 0.860378
- Micro-classifier raw: 0.90474; with margin fallback (threshold 0): 0.90474
- Net coverage 1.0, fallback rate 0.0; delta vs incumbent 4.436143 pp (raw 4.436143 pp)

## Binary (Zen 5, gcc -O3 -march=znver5)
- vpternlogd instructions: 708; .text bytes: 16327 (cap 32768); gates: 1056

## Exhaustive parity (2^12 inputs)
| network | inputs | mismatched samples | parity % | distinct imm8 |
|---|---|---|---|---|
| multilayer_direct | 4096 | 0 | 100.0 | 256 |
| depth1_direct_width_mismatch | 4096 | 0 | 100.0 | 256 |
| indirect_clipped | 4096 | 0 | 100.0 | 256 |

Held-out parity: batch mismatches 0, single mismatches 0 over 4283 samples.

## Latency (pinned CPUs [26], 20000 iters)
| path | p50 us | p95 us | p99 us |
|---|---|---|---|
| batch=1 ctypes incl. bit packing (gate) | 0.51 | 0.58 | 0.59 |
| batch=1 C-side clock | 0.25 | 0.29 | 0.29 |
| batch=1 + Python dict extraction | 1.31 | 1.79 | 2.08 |
| incumbent logistic (numpy, single) | 7.04 | 7.14 | 7.22 |
| batch=512 (per call) | 4.97 | 5.08 | 5.16 |
| batch=1024 (per call) | 9.36 | 9.6 | 9.93011 |

Per-sample p50: batch512 0.009707 us, batch1024 0.009141 us.
ctypes call, raw float32 feature vector -> in-kernel bit packing -> vpternlogd net -> votes/argmax/margin (excludes Python dict parsing, reported separately).

Both layers.py static defects (depth-1 direct output count, indirect clipped-input stride) are fixed and covered by tests. Offline only; live routing untouched; compiled .so files live outside the repo.
