# SPEECH-AUDIO-ANCHOR-TAGGING-SCREEN-1 (J4)

**Real-screen status:** `BLOCKED_MISSING_M18_CORPUS_AND_AUDIO_ANCHOR` (no real-audio scores produced).

- does_not_replace_whisper_or_tts: true
- colab_g4h_spent: 0.0
- M18 state: monitor

## Disk readiness (read-only)

- status: `BLOCKED_MISSING_M18_CORPUS_AND_AUDIO_ANCHOR`
- environmental anchors found: 0
- environmental corpora found: 0
- speech-only assets present (not substitutes): 5

## Protocol

- calibration_clips: `300`
- test_clips: `1000`
- ladder_pairs: `[10, 30, 100, 300]`
- arms: `["generic_text", "platonic_map", "linear_probe", "prototype", "vad_baseline"]`
- gates: `{"min_paired_lb_macro_f1_delta": 0.02, "max_rare_recall_loss": 0.05, "max_unknown_fp_rate": 0.05, "n_half": 500, "cpu_s_per_clip": 1.0, "gpu_ms_per_clip": 100.0, "gpu_vram_gb": 2.0, "cpu_cores": 4}`
- required_strata: `["speech", "music", "unknown_noise", "rare_classes"]`
- decision: `"fail-closed GO/DROP; wide CI => INCONCLUSIVE (real run only)"`
- fit_cap: `"<=1 CPU-hour; GPU eval <=30 min; 0 Colab G4-h"`
- best_baseline: `"max macro_f1 over linear_probe, prototype, generic_text, vad_baseline"`
- denominators: `"invalid/abstain retained in macro-F1 denominator"`

## synthetic_harness_validation (NOT real audio)

- manifest valid: True
- all GO/DROP/N-2 paths ok: True

| path | decision | reasons |
|---|---|---|
| GO | GO | - |
| DROP_no_gain | DROP | early_stop_n_half, n_half_gain_upper_ci_le_0 |
| DROP_n_half_early_stop | DROP | early_stop_n_half, n_half_gain_upper_ci_le_0 |
| DROP_n_half_rare_coverage | DROP | early_stop_n_half, n_half_rare_class_coverage_invalid |
| DROP_latency | DROP | latency_budget_fail |

| cal pairs | platonic rank | rank bound |
|---|---|---|
| 10 | 9 | 9 |
| 30 | 16 | 16 |
| 100 | 16 | 16 |
| 300 | 16 | 16 |

## Unblock requires

- frozen environmental audio anchor (EAT/CLAP/BEATs/AST) on disk
- environmental corpus with 300 cal + 1000 source-disjoint test clips
- M18 consumer scheduled
