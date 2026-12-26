# Wave 6 Priority-2 Pack 4C: CS-10 Stock Voice-Model Latency-Hiding Probe (Stage-1)

- Run: 2026-12-26, Colab Blackwell G4, `351.8s` (`~5.9 min`), `1.68 CU` (`1680.59 -> 1678.91 CU`).
- Models: `stepfun-ai/Step-Audio-2-mini@e36fdd5d` (`transformers==4.49.0`) & `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79` (`transformers==4.57.6`) on public JFK WAV clips (`jfk_a`, `jfk_b`, `sha256=59dfb9a4...`).
- **Qwen3-Omni-30B-A3B-Instruct (PASS — oracle Thinker->Talker injection works cleanly):**
  - Oracle: `"The confirmation code is BIRCH-7419. Your package is ready for collection."`
  - `omni_audio_conditioned`: `first_audio_s = 1.526s / 1.415s` (`8` frames), `full_audio_s = 5.52s / 5.61s`, `dur = 5.02s / 5.34s`, `rms = 0.050 / 0.053`, `median_f0 = 165.7 / 157.3 Hz`.
  - `omni_plain`: `first_audio_s = 2.120s / 1.017s`, `full_audio_s = 7.02s / 5.94s`, `dur = 6.14s / 6.14s`, `rms = 0.039 / 0.039`, `median_f0 = 151.1 / 151.1 Hz`.
  - Audio conditioning measurably shifts prosody (higher RMS, shorter crisp delivery, clip-specific F0) with ~1.4-1.5s first-chunk latency and zero training.
- **Step-Audio-2-mini (STAGE-1 CAVEAT — declarative speech clip defaulted to ASR):**
  - `native_tool_call`: `0/2` tool calls / preambles emitted; `ta4_text_append`: `0/2` TA4 boundaries emitted (model transcribed JFK speech verbatim as text-only ASR). Spoken imperative/question prompts (rather than declarative speech clips) are needed to trigger Step conversational speech + tool calls.
- Generated WAV files (1.9 MB total) retained locally under `/mnt/raid0/llm/tmp/colab_results/wave6_pack4_cs10_v2_20261225/` (hashes in `SHA256SUMS`).
