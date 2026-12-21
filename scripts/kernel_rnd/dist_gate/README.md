# dist_gate - speculative-decoding distribution and identity gates

`spec_dist_gate.py` (stdlib only, no inference):

- **SPEC-PIT.1** `gate(arm, ref=None, select=..., match_keys=...)` -> PASS / FAIL / INCONCLUSIVE.
  Primary test: KS of randomized PIT (`F(x-) + U*m(x)`) over the arm's post-sampler target probs
  (`post_sampler_probs`: top_k -> top_p -> min_p -> temperature). FAIL on KS p <= 1e-5 or any token
  out of support. Secondary: rank (top-20 + other) chi-square vs the reference arm, SELECTION-MATCHED
  (`select` = the arm's selection rule applied to the reference, or `match_keys` = co-captured positions)
  and tested by request-level permutation (2000 perms); FAIL on p < 1e-3. INCONCLUSIVE when < 2000
  tokens, < 8 requests, or the reference arm fails its own KS. Thresholds: `THRESHOLDS`.
- **SPEC-ID-GATE-1** `margin_class`, `classify_divergence`, `paired_count_test`. Protocol:
  epyc-root `docs/guides/agent-workflows/spec-identity-gate-protocol.md`.

Tests: `python3 -m pytest scripts/kernel_rnd/dist_gate -q` (16 tests, ~5 s CPU). They cover exact samplers
passing under three sampler configs, a sharpened sampler failing, and the selection-bias case (an exact
arm that only emits at confident positions FAILS the unmatched chi-square and PASSES once matched).
Origin of the matching/permutation requirement: `data/pmin-dist-investigation-20261123/`.

## TRIDENT free-running gates (SPEC-TRIDENT-FREE-RUNNING-GATES-1)

`trident_free_running_gates.py` (stdlib only): drafter-promotion gates T1-T6 over frozen paired traces.
T1 natural-EOS thinking-on accL / tok/s is primary (forced `ignore_eos` gains never override a flat natural
result -> `forced_decode_false_positive` FAIL); T2 decomposed wall-time (tokens, accL, step_ms) over >=3 boots;
T3 hygiene (unclosed think, cap hits, 2-gram stutter); T4 exact McNemar + MDE power statement; T5 step_ms sweep at
B in {1,2,4}; T6 <= 1.0 D2H sync/round. Plus `dpo_beta_lambda_guard` (beta/lambda <= 0.30 FAILs) and
`evaluate_trident_gates(payload)`. CLI: `python3 scripts/kernel_rnd/dist_gate/trident_free_running_gates.py traces.json`
(exit 0 PASS / 1 FAIL / 3 INCONCLUSIVE). Payload schema and `THRESHOLDS` are in the module docstring.
Tests: `pytest tests/test_trident_free_running_gates.py`.
