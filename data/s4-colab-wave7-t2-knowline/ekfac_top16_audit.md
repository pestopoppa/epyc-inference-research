# EK-FAC top-16 audit for DM-LoRA v4

Source: KNOWLINE-LAPLACE-EKFAC-1.json (influence.flagged). Train file sha256 verified: 081776b6c467d73d422118901e9bb4db3f7cba74f45c6cef7eee08c77584b4e6
Sign agreement 16/16; damping Spearman (lambda/3 vs lambda) 0.9677.

| idx | task_id | edge | score | label | disposition |
|---|---|---|---|---|---|
| 222 | omniscience_Psychology_0500 | pre_routing | 15.2974 | {"route_tier": "architect_consult", "thinking_tier": "deep"} | PRUNE_EXTREME_OUTLIER |
| 2 | aime_2024-I-2 | pre_routing | 4.0442 | {"route_tier": "architect_consult", "thinking_tier": "deep"} | PRUNE_EXTREME_OUTLIER |
| 185 | physreason_cal_problem_01420_sq1 | pre_routing | 2.5656 | {"route_tier": "architect_consult", "thinking_tier": "deep"} | PRUNE_EXTREME_OUTLIER |
| 6 | t4_tool_compaction_80271202 | pre_routing | 0.4496 | {"route_tier": "uncertain", "thinking_tier": "concise"} | REVIEW_OR_DOWNWEIGHT |
| 127 | t4_dispatch_scoping_d970f737:coder_escalation | post_specialist | 0.437 | {"decision": "finalize"} | REVIEW_OR_DOWNWEIGHT |
| 31 | zeroscrolls_summ_screen_fd_75 | pre_routing | 0.4286 | {"route_tier": "uncertain", "thinking_tier": "concise"} | REVIEW_OR_DOWNWEIGHT |
| 199 | ma_comp_001:coder_escalation | post_specialist | 0.4217 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 226 | zeroscrolls_space_digest_460:coder_escalation | post_specialist | 0.4211 | {"decision": "finalize"} | REVIEW_OR_DOWNWEIGHT |
| 69 | real_suite_v1_0002:coder_escalation | post_specialist | 0.4187 | {"decision": "finalize"} | REVIEW_OR_DOWNWEIGHT |
| 177 | olympiadbench_algebra_2438:architect_general | post_specialist | 0.3757 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 120 | sv_HE-R_HumanEval/120::sol0:architect_general | post_specialist | 0.361 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 9 | ruler_niah_4096_37:coder_escalation | post_specialist | 0.3533 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 63 | ruler_niah_4096_5:coder_escalation | post_specialist | 0.314 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 155 | ma_esc_014 | fast_worker_gate | 0.2852 | {"decision": "yes"} | KEEP_HARD_VALID |
| 138 | sv_HE-R_HumanEval/159::sol3:architect_general | post_specialist | 0.2578 | {"decision": "finalize"} | KEEP_HARD_VALID |
| 245 | tulving_Udefault_Sdefault_seed0_ch-001_q0291:coder_escalation | post_specialist | 0.2489 | {"decision": "finalize"} | KEEP_HARD_VALID |

## Counts
- KEEP_HARD_VALID: 8
- PRUNE_EXTREME_OUTLIER: 3
- REVIEW_OR_DOWNWEIGHT: 5

## DM-LoRA v4 build notes
- Drop rows matching `prune_keys` (exact task_id + edge) from dm_counterfactual_v3_dropin_train.jsonl; expect 3 removals (2575 -> 2572 rows).
- Assert train sha256 equals `source_train_sha256` before filtering.
- REVIEW_OR_DOWNWEIGHT rows: keep, optionally weight 0.5; KEEP_HARD_VALID rows: unchanged.
- Prune of the 3 outliers is judged from score magnitude and label/oracle inconsistency, not ground-truth re-labeling; row 199 and 177 answers were verified correct.
