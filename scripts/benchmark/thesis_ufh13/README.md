# UFH-13 thesis runner: orchestrator vs. the strongest model alone

epyc-root handoff: `handoffs/active/thesis-experiment-orchestrator-vs-strongest-model.md` (TE-3 driver,
TE-5 run, TE-6 verdict). Orchestrator side: TE-1, flag `v1_escalation` plus the per-request key
`x_escalation` (epyc-orchestrator `9959e8db`, made opt-in by the follow-up commit).

**Written, not run.** `pilot` and `run` send inference; only the session that owns the window runs them.

## Arms (`arms.py`)

| arm | serves the answer | `/v1` body keys |
|---|---|---|
| A0 | the consultant alone (`architect_general`) | `x_force_role=architect_general`, `x_escalation=off` |
| A1 | frontdoor alone | `x_escalation=off` |
| A2 | frontdoor, escalating to the consultant | `x_escalation=architect_general` |

All arms use client tool mode with `x_show_routing`, temperature 0, seed 42 and max_tokens 16384.
`enable_thinking` is set by each role's registry `chat_template_kwargs`, not by the request body.
A2 names the consultant rather than using `auto`, because `coder_escalation` stays on the 27B after the role swap.

## Suite (`suite.py`)

`data/kernel-v8-candidate/quality-gate/run-20260725T204443Z-fullcontract-both-mode/questions.json` holds
MMLU-Pro 200 and GPQA 195 items. Its sha256 is `1532906b…adb1`, checked on every load, and the loader
refuses any drift. The scorer is `answer_scoring.extract_letter_answer`, the same for every arm; its
sha256 goes into the run manifest.

## Records (`records.py`)

`records.jsonl` gets one fsynced line per (arm, item), written as soon as the item finishes. A rerun
skips every item already on disk. Failures and timeouts are final and count as wrong; they are never
retried. Each record carries:

- the full escalation receipts (`receipts`);
- `escalation_enabled`, `escalation_triggers`, `escalation_to_roles`, `escalation_models`,
  `review_verdicts` and `final_answer_role`;
- `consultant_device_seconds`, `request_device_seconds` and `non_consultant_device_seconds`;
- `cost_problems`.

For A0, the consultant cost is the whole request, and the runner checks that the pinned role served it.
An unmeasured cost is recorded as `None`, never as 0.

## Commands (from the research repo root)

```bash
# zero network
python3 scripts/benchmark/thesis_ufh13/run_thesis.py plan

# SENDS INFERENCE. A2 only on N pilot-pool items (outside the frozen 395); writes pilot_report.json
python3 scripts/benchmark/thesis_ufh13/run_thesis.py pilot 20 \
    --out /mnt/raid0/llm/tmp/ufh13/pilot-<date> --run-id pilot-<date> --seed 7 \
    --orchestrator-commit <sha the live API serves>

# SENDS INFERENCE. A0/A1/A2 interleaved; rerun the same command to resume
python3 scripts/benchmark/thesis_ufh13/run_thesis.py run \
    --out /mnt/raid0/llm/tmp/ufh13/run-<date> --run-id run-<date> --seed 42 \
    --orchestrator-commit <sha>

# zero network: freeze / verify launch manifest, score, pilot-report
python3 scripts/benchmark/thesis_ufh13/run_thesis.py freeze-manifest \
    --out data/c26-campaign-20261130/thesis_ufh13_manifest \
    --run-id ufh13-c26-frozen-launch --orchestrator-commit <sha>
python3 scripts/benchmark/thesis_ufh13/run_thesis.py verify-manifest \
    --out data/c26-campaign-20261130/thesis_ufh13_manifest
python3 scripts/benchmark/thesis_ufh13/run_thesis.py score --out /mnt/raid0/llm/tmp/ufh13/run-<date>
python3 scripts/benchmark/thesis_ufh13/run_thesis.py pilot-report --out /mnt/raid0/llm/tmp/ufh13/pilot-<date>

# tests (no inference)
pytest scripts/benchmark/thesis_ufh13/tests/
```

Per TE-3a (a), `--transport v1` is the chosen transport (recording the deviation from the
superseded OpenCode headless driver) because `/v1` pins `temperature=0`, `seed=42`, and
`max_tokens=16384` per request while the OpenCode epyc plugin forwards only `x_*` keys.
`--transport opencode` remains available offline-tested only.

`tap_aggregator.py` (`aggregate_tap_consultant_seconds`) aggregates consultant device-seconds
across structured tap `v1_escalation` receipts and `timings` events (`(prompt_ms + gen_ms) / 1000`),
including rotated `inference_tap_events.jsonl.<n>` files and cross-checks.

## Pilot (`pilot_pool.py`): outside the frozen 395 by construction

The pilot draws only from `data/ufh13-thesis/pilot_pool.json` (sha256 `0898013e…a3c5`, pinned). The
pool was built once, from data already on disk, with nothing downloaded, by
`python -m scripts.benchmark.thesis_ufh13.pilot_pool` under the research venv (it needs pyarrow).

| part | source | items | subject mix |
|---|---|---|---|
| MMLU-Pro | TIGER-Lab test snapshot `b189ec76` (sha `0e24a191…`, 12,032 rows) | 200 | exactly the frozen suite's 14 category counts |
| GPQA | `ankner/gpqa` train, the 448-question main set (sha `f6a75ab5…`) | 253 | every non-suite main item; 121 are also diamond questions, 132 are main-only |

- **Why all 253 GPQA items:** the frozen 195 GPQA items are a main-set sample, 78 of which are also diamond
  questions. No extended split is on disk, and the diamond mirror is a subset of main. So the 253 are
  all the non-suite GPQA data available. Their subdomain mix cannot match the suite's: main's 62
  Molecular Biology items are all in the suite.
- **Proof of rendering:** the build re-renders all 395 frozen items from their source rows. They are
  byte-identical to the frozen file, so pool items are rendered exactly as the suite's items were.
- **What the build excludes:** the frozen rows, and any candidate whose normalised question stem or
  full prompt hashes to a frozen question. Duplicate questions inside the sources are also dropped.
  In total 391 MMLU-Pro rows go.
- **The runner refuses** a pool file whose sha256 has changed. It also refuses any pilot item whose
  question hash is in the frozen suite, checked both when the pool loads and again before the pilot runs.
- **`pilot N` sampling:** it takes N pool items allocated by the frozen suite's mix, first across
  suites, then across subjects within each suite (largest remainder, capped by availability). The
  sample is deterministic per `--seed`.

The pilot report adds `pilot_pool_sha256` and `pilot_items_composition` to these fields:

- `escalation_rate`, plus `items_by_trigger` for `review_gate`, `review_gate_revision` and `quality_escalation`;
- `review_verdicts`, where `wrong` means a revision and `ok_or_unavailable` means the frontdoor answer was kept;
- `escalation_to_roles`, `escalation_models` and `escalation_not_enabled`;
- consultant seconds.

`score` refuses a pilot run.

## Scorer (`score.py`)

The pre-registered rule has these parts:

- `G = (Q_A2 − Q_A1)/(Q_A0 − Q_A1)` on pooled accuracy.
- `d = DS_A2/DS_A0` in consultant device-seconds.
- A paired bootstrap over items with 10,000 resamples, stratified by suite, with a recorded seed and
  percentile intervals. Resamples where G is undefined are dropped and counted.

The verdicts are evaluated in this order:

1. REFUTED if A2 is worse than A1 by more than one pooled quantum.
2. NO GAP if the CI of `Q_A0 − Q_A1` includes 0.
3. SUPPORTED if `G ≥ X`, `d ≤ Y` and the lower bound of G is `> d`.
4. REFUTED if the upper bound of G is `< d`.
5. INCONCLUSIVE otherwise.

X = 0.75 and Y = 0.50 are the proposed values; the operator confirms them at TE-0.

`score` writes `score.json` and `belief_measurements.jsonl`, whose rows use the field names of
`scripts/vidya/claim_tuple.py::ClaimTuple`. Their `protocol_id` is empty until a protocol is codified.
No adapter is registered yet (see the epyc-root `scripts/vidya/adapters/README.md` source table).

### Non-Gating Coordination Metrics (`coordination.py`), Guards (`guards.py`), and Prop. 6 Confound

Alongside the frozen OP-66 decision rule (unchanged), `score.json` emits three non-gating sections:

- **`coordination_metrics`** (*Organizing Intelligence*, `arXiv:2611.05417v1`):
  1. `Delta_L_mosaic`: `Acc(Oracle(A0, A1)) - max(Acc(A0), Acc(A1))` (pooled and by suite).
  2. `eta_coord`: `(Acc(A2) - Acc(A1)) / (Acc(Oracle(A0, A1)) - Acc(A1))` (with `A1` = frontdoor baseline).
  3. `a_lambda`: `Correct / (DevSec_frontdoor + c * DevSec_consultant)` per arm plus Propositions 4–5 chord curvature (`concave` vs `convex`).
  4. `Delta_y_star`: Proposition 7 net coordination yield `TP_catch_rate * V_defect - FP_reject_rate * C_rework - C_review_dev_sec` (pooled and by suite).
  5. `gamma_hat`: Proposition 3 / §8 log-log scaling exponent `log Q(m) = log A + gamma_hat * log m` over explicit `fanout_arms` when declared or effective team size `A1 -> A2`, compared against Ord (2026) `[0.48, 0.68]`.
- **`contamination_guard`** (`emit_results.py` / `emit_robustness.py` discipline): fails closed with `ContaminationError` (subclass of `IncompleteRun`) on missing arms, unexpected arms or item IDs, duplicate / `avg@k` sample-census contamination, mismatched task counts across arms, placeholder rows, torn/corrupted JSONL lines, mixed `run_id`s, or generation length truncation (`finish_reason == "length"` / `truncated == True`), unless explicitly waived (`--allow-incomplete`, `--allow-truncation`).
- **`confounds` & `a2_escalation_trigger` (`manifest.py`)**: `build_manifest` and `score.json` explicitly record the Proposition 6 pre-ARCHSWAP confound note (A2 escalation Q-values newest `2026-09-24` vs ARCHSWAP `2026-09-28`) unless `--q-store-post-archswap` clears it. Per TE-pre-A2, `run_manifest.json` also names the A2 escalation trigger explicitly (`x_escalation=auto` Q-value + review-gate trigger post-RI-23, `RI-18c` removal note, and `architect_general` pin) and documents the registered `A2_consultant_answers` variant without modifying the frozen OP-66 rule. `freeze-manifest` writes deterministic `run_manifest.json`, `suite_questions.sha256`, and `FROZEN-AT-LAUNCH.sha256`.
