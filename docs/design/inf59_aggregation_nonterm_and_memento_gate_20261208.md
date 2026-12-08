# INF-59 gate: aggregation, non-termination, and MEMENTO whole-position pre-registration

Row: INF59-AGGREGATION-AND-NONTERM-GATE-1. Date: 2026-12-08. No inference has been run.
Code: `scripts/benchmark/inf59_aggregation_nonterm_gate.py`.
Sources (epyc-root `research/deep-dives/intake-20261208-dec8/`): d04 (Jet-QSparse), d09 (MEMENTO).

## 1. Scope

Applies to any INF-59 / QSA long-context candidate (eviction, selection, sparse attention) against
the **paired full-KV baseline**: same model, build, prompts, sampling, output cap and step cap.
It adds to retrieval gates and replaces none of them.

Jet-QSparse (precursor engine) lost up to 19.8 points on aggregation while needles held, and one
model left 17.3% of episodes unfinished against 3.6%. The thresholds below are our own choices.

## 2. Fixture and scoring

- 60 items, seed 20261208: 15 each of count, sum, union, intersection, with facts scattered through
  filler. At run time, record the served-tokenizer `prompt_n`; the fixture claims no token length.
  The default is 1200 filler lines. A longer-context variant needs its own registration.
- The terminal answer is a final `ANSWER: ...` line with nothing after it.
- Accuracy is exact match (integer, or set equality). Set recall and F1 are reported, not gated.

## 3. Episode classes

| Class | Rule |
|---|---|
| `unfinished` | `finish_reason == "length"`, or any value other than `stop`/`eos` (timeout, context limit, error, absent); `hit_max_steps` not `false`; or no terminal answer |
| `finished_wrong` | terminated normally with a wrong answer |
| `finished_correct` | terminated normally with the exact answer |

`non_termination_rate = unfinished / all episodes`.
`delta_non_termination_rate = candidate rate - full-KV rate`.

## 4. Thresholds (all must hold; they may be tightened, not loosened)

| Check | Limit |
|---|---|
| Aggregation accuracy drop, items finished in both arms | <= 0.05 |
| Aggregation accuracy drop, all items (unfinished scores 0) | <= 0.05 |
| Candidate non-termination rate | <= 0.10 |
| Non-termination delta | <= 0.05 |
| Full-KV accuracy, all items (else uninformative) | >= 0.80 |

Missing, duplicate or extra items, fewer than 60 items, or a missing op also FAIL. The all-items
check stops two losses, each inside its own limit, from adding up.

## 5. Pre-registration: whole-position MEMENTO vs pooled-block EA

**Question.** At the same budget, does a reread score aggregated to whole positions beat the best
pooled-block Expected-Attention (EA) scorer on the hybrid 27B?

**Blocked on** EA-POOL-SCREEN filing its result. Before the first MEMENTO run, fill
`ea_pool_screen_receipt_sha256` and `pooled_arm` (the candidate with the most correct items at keep
0.8; ties go to the earlier name in the list). `validate_memento_prereg(m, for_execution=True)`
must return no errors. If EA-POOL-SCREEN finds "mechanics", the comparison still needs these fields;
whether to spend the GPU time is then an operator decision.

**Arms** (keep_ratio 0.8, identical kept-position count in every evicting arm): FULL, EA (unpooled,
E1), EA_POOLED_BEST, RANDOM_SPAN64, MEMENTO_POS. MEMENTO_POS builds offline keep sets from the
non-fused attention dump. A per-(layer, head) keep set may be logged as a diagnostic (A-D09-2); it
cannot earn GO. The paper never tests position-level eviction, so its numbers set no expectation.

**Tasks.** The frozen AM-PORT-2B 60 retrieval items and the 60 aggregation items. Non-termination is
gated per task set, with the section 4 ceilings. For retrieval, the harness's frozen scorer judges
correctness; episode classes follow section 3, using that harness's terminal-answer rule.

**Paired stop-on-futility** (stop means DROP):

1. First 12 prefixes, teacher-forced KL against FULL: stop if MEMENTO_POS has lower KL than EA on
   6 or fewer.
2. After 30 paired items (15 retrieval, then 15 aggregation spanning all four ops, in fixture-seed
   order): stop if MEMENTO_POS minus EA_POOLED_BEST net correct items is -4 or worse.

A FULL arm below 0.80 accuracy makes the run invalid, not a DROP.

**GO** needs all of: MEMENTO_POS within 3 retrieval items of FULL; section 4 PASS on aggregation and
both non-termination limits on retrieval; net +4 or more over EA_POOLED_BEST on the 120 items; and a
one-sided paired sign test p <= 0.05. Otherwise **DROP**. GO permits a server-side design only, not
promotion.

**Not covered by code.** The module gates aggregation records and validates the manifest. The runner
that executes this protocol must apply the futility, retrieval and sign-test rules.

```json
{
  "schema": "inf59.memento_prereg.v1",
  "blocked_on": "EA-POOL-SCREEN",
  "model": "Qwen3.8-27B-Q8_0",
  "eviction_unit": "whole_position",
  "keep_ratio": 0.8,
  "seed": 20261208,
  "arms": [
    "FULL",
    "EA",
    "EA_POOLED_BEST",
    "RANDOM_SPAN64",
    "MEMENTO_POS"
  ],
  "pooled_arm_candidates": [
    "P7",
    "P15",
    "P63",
    "CE10"
  ],
  "tasks": {
    "retrieval_am_port_2b": 60,
    "multi_fact_aggregation": 60
  },
  "gate": {
    "max_aggregation_drop": 0.05,
    "max_nonterm_rate": 0.1,
    "max_nonterm_delta": 0.05,
    "min_baseline_accuracy": 0.8
  },
  "futility": {
    "paired_against": "EA",
    "metric": "teacher_forced_kl_vs_FULL",
    "first_n_prefixes": 12,
    "stop_if_memento_wins_at_most": 6,
    "interim_paired_items": 30,
    "interim_against": "EA_POOLED_BEST",
    "stop_if_net_items_at_most": -4
  },
  "go": {
    "max_retrieval_items_below_full": 3,
    "aggregation_nonterm_gate": "PASS",
    "min_net_items_over_pooled": 4,
    "sign_test_one_sided_p_max": 0.05
  },
  "otherwise": "DROP",
  "ea_pool_screen_receipt_sha256": null,
  "pooled_arm": null
}
```
