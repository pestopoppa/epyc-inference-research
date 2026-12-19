# Decision-model routing threshold calibration

Schema `decision_routing_threshold_cal.v1`; seed 20261219; bootstrap 1000; offline, read-only, task-agnostic.

## Schema honesty

- Questions parsed (T1703..T1738): 5179; with confidence: 3944 (source ['code_execution_binary_proxy', 'completion_probabilities_geomean']); with wall time: 5179; with role: 5178
- :8197 disagreement per question: 0; :8198 confidence per question: 0 (absent, not fabricated)
- confidence is completion_probabilities_geomean of the serving model, used as the KnowLine-confidence PROXY; no :8197/:8198 raw margins exist in T1703..T1738
- Dispatch ports seen: {'None': 553, '8083': 8509, '8070': 31514, '8074': 2579, '8086': 10}
- Serving-calls :8197/:8198 rows: 0/0
- Progress stream port mentions: {'8197': 0, '8198': 0, 'logprob': 5291}

## Pre-BP vs post-BP regime

Boundary (last :8074 dispatch with cached tokens): `2026-12-18T17:35:38.626+00:00`

| regime | trials | n | pass | wall mean s | wall p95 s |
|---|---|---|---|---|---|
| post_BP_clean | 31 | 4599 | 0.587302 | 45.624684 | 256.0734 |
| pre_BP_cache_poisoned | 3 | 580 | 0.563793 | 40.827631 | 207.7323 |

## KnowLine-proxy confidence sweep (calibration split, clean only)

Split: calibration trials <= 1724 (n=2444), held-out n=1060, leakage-free=True

| tau | coverage | esc rate | pass (accepted) | wall mean s |
|---|---|---|---|---|
| 0.4 | 1.0 | 0.0 | 0.638298 | 26.970976 |
| 0.45 | 1.0 | 0.0 | 0.638298 | 26.970976 |
| 0.5 | 0.999591 | 0.000409 | 0.63815 | 26.979497 |
| 0.55 | 0.998773 | 0.001227 | 0.638673 | 27.000627 |
| 0.6 | 0.996727 | 0.003273 | 0.639984 | 27.052454 |
| 0.65 | 0.988953 | 0.011047 | 0.638808 | 26.773929 |
| 0.7 | 0.965221 | 0.034779 | 0.641373 | 23.511729 |
| 0.75 | 0.923486 | 0.076514 | 0.646433 | 20.076922 |
| 0.8 | 0.845745 | 0.154255 | 0.662796 | 16.910681 |
| 0.85 | 0.707038 | 0.292962 | 0.70081 | 14.84373 |
| 0.9 | 0.492635 | 0.507365 | 0.770764 | 10.2691 |
| 0.95 | 0.247954 | 0.752046 | 0.793729 | 6.464183 |

Pareto taus: [0.95]; selected: 0.85

## Held-out evaluation

tau=0.85 n=1060 coverage=0.684906 escalation=0.315094
- pass accepted 0.709366 vs all 0.639623; paired delta {'point': 0.069744, 'lo': 0.049316, 'hi': 0.090037, 'n_boot': 1000}
- wall delta {'point': -12.566769, 'lo': -15.529272, 'hi': -9.647996, 'n_boot': 1000}
- wall accepted {'n': 726, 'p50': 4.631, 'mean': 13.968415, 'p95': 48.73275}; all {'n': 1060, 'p50': 6.1155, 'mean': 26.535184, 'p95': 154.3186}
- role mix all {'architect_general': 0.104717, 'coder_escalation': 0.137736, 'frontdoor': 0.757547}; accepted {'architect_general': 0.030303, 'coder_escalation': 0.18595, 'frontdoor': 0.783747}

| role | n | pass | pass CI | wall p50 | wall mean | wall p95 | esc |
|---|---|---|---|---|---|---|---|
| architect_general | 111 | 0.54955 | [0.45045, 0.63964] | 151.877 | 162.637595 | 308.9625 | 0.801802 |
| coder_escalation | 146 | 0.678082 | [0.60274, 0.746575] | 28.097 | 31.518918 | 71.20375 | 0.075342 |
| frontdoor | 803 | 0.645081 | [0.611457, 0.676245] | 3.666 | 6.815392 | 21.9659 | 0.291407 |

## Elephant override

NOT_EVALUABLE_ON_REAL_DATA: no per-question :8197 disagreement field logged

## Decision-model shadow (defer rate only)

- calibration: n=12848 uncertainty {'n': 12848, 'p50': 0.3177, 'mean': 0.417696, 'p95': 0.8} role mix {'architect_critic': 0.000233, 'architect_general': 0.013076, 'coder_escalation': 0.053549, 'frontdoor': 0.601572, 'ingest_long_context': 0.019614, 'none': 0.291174, 'worker_general': 0.018369, 'worker_vision': 0.002413}
- held_out: n=8566 uncertainty {'n': 8566, 'p50': 0.4216, 'mean': 0.429312, 'p95': 0.8} role mix {'architect_critic': 0.001167, 'architect_general': 0.023698, 'coder_escalation': 0.06339, 'frontdoor': 0.854775, 'ingest_long_context': 0.024982, 'none': 0.002685, 'worker_general': 0.029302}

## Recommendations

- KnowLine-proxy tau=0.85 (calibration, coverage floor 0.6); held-out pass delta 0.069744 CI [0.049316, 0.090037] -> significant
- Caveat: accepted-vs-all deltas are selective-prediction contrasts on logged routes (confident answers are easier/shorter); no counterfactual outcome exists for escalated queries, so this is not a causal routing gain.
- Calibrate ONLY on post_BP_clean trials; exclude pre_BP_cache_poisoned rows from train_routing_models.
- Log per question: knowline_8198_conf, elephant_8197_disagreement_margin, both raw logprob summaries, escalation_decision, cache_n for :8074, and request_id joinable to uncertainty_shadow rows.
- Do not enable Elephant override_on_disagree until margins are logged; offline engine is ready and tested.
- uncertainty_shadow lacks outcome/wall fields, so it can calibrate defer-rate only, not quality.
