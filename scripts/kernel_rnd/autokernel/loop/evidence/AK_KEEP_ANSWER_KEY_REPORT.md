# AK-KEEP-ANSWER-KEY — Past AutoKernel Keep Answer Key & Keep-Gate Scorecard

- **Generated:** `2026-12-01T03:15:03Z` (offline replay; zero live inference)
- **Verdict:** **`READY`** (27 failed keeps across 69 labelled DB keeps; threshold `>= 10` -> **NOT futile**)
- **Dataset:** 70 `status='kept'` rows across all 4 historical `experiments.db` journals (`70/70` with stored per-pair `anchor_samples`/`candidate_samples`), yielding **69 labelled keeps** (42 `held`, 27 `failed`) + 1 `unverified` (`runtime-arm-omp-places-48-sib`, excluded from scored split) + 3 git-only `bundle-bff30cebee0d` keeps noted in provenance.
- **Chronological Split (zero temporal leakage):**
  - **Tuning half (older 34):** `2026-08-29T08:56:09Z` -> `2026-09-27T08:11:34Z` (`28 held`, `6 failed`: {'failed_replication': 3, 'failed_serving_gate': 3})
  - **Test half (later 35):** `2026-09-27T22:13:39Z` -> `2026-10-08T14:32:06Z` (`14 held`, `21 failed`: {'failed_cross_target_gate': 1, 'failed_loo': 2, 'failed_serving_gate': 18})

## Headline: Current Keep Gate on the Test Half

Re-applying the deployed keep gate (`loop.py:2149-2158`: `decisive and effect > 0` on bench/runtime; `accumulate_valid_positive=True` on experimental serving source keeps) to the **35** later test-half keeps (14 `held`, 21 `failed`):

- **Kept by current gate:** `35/35` (`TP=14`, `FP=21`, `TN=0`, `FN=0`)
- **False-Keep Rate (FDR = `FP / (TP + FP)`):** **`60.00%`** (`21/35`)
- **False-Positive Rate (FPR = `FP / (FP + TN)`):** **`100.00%`** (`21/21`)
- **True-Keep Recall (`TP / (TP + FN)`):** **`100.00%`**

Why: all 21 test-half failed keeps were CPU experimental serving source keeps with `decisive=False` admitted solely through `accumulate_valid_positive=True` (`0/21` cleared their matched serving floor).

## Keep-Gate Scorecard (Tuning vs Test Half)

| Gate | Tuning Kept | Tuning FDR | Tuning FPR | Test Kept | **Test FDR** | **Test FPR** | Test Recall | Test (TP/FP/TN/FN) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `current_keep_gate_deployed` | 34/34 | 17.6% | 100.0% | 35/35 | **60.0%** | **100.0%** | 100.0% | 14/21/0/0 |
| `strict_decisive_only` | 32/34 | 18.8% | 100.0% | 6/35 | **0.0%** | **0.0%** | 42.9% | 6/0/21/8 |
| `ratio_ge_050_or_decisive` | 34/34 | 17.6% | 100.0% | 14/35 | **35.7%** | **23.8%** | 64.3% | 9/5/16/5 |
| `ratio_ge_075_or_decisive` | 33/34 | 18.2% | 100.0% | 8/35 | **12.5%** | **4.8%** | 50.0% | 7/1/20/7 |
| `all_pairs_positive_and_current` | 12/34 | 33.3% | 66.7% | 13/35 | **38.5%** | **23.8%** | 57.1% | 8/5/16/6 |
| `paired_80pct_pos_and_ratio_ge_050` | 34/34 | 17.6% | 100.0% | 12/35 | **25.0%** | **14.3%** | 64.3% | 9/3/18/5 |
| `current_plus_cross_target_hard_gate` | 34/34 | 17.6% | 100.0% | 34/35 | **58.8%** | **95.2%** | 100.0% | 14/20/1/0 |
| `current_plus_futility_look_z25_z35` | 29/34 | 20.7% | 100.0% | 19/35 | **36.8%** | **33.3%** | 85.7% | 12/7/14/2 |

## Sensitivity Checks (Test Half, Current Gate vs Strict Decisive)

| Variant | Labelled | Total Failed | Current Gate Test FDR | Current Gate Test FPR | Strict Decisive Test FDR | Strict Decisive Test Recall |
|---|---:|---:|---:|---:|---:|---:|
| `exclude_d1_nondecisive_4_keeps` | 65 | 23 | 51.5% (17/33) | 100.0% | 0.0% (0/6) | 37.5% (6/16) |
| `strictest_ironclad_only` | 63 | 21 | 50.0% (16/32) | 100.0% | 14.3% (1/7) | 37.5% (6/16) |

## Failure Breakdown (27 Failed Keeps)

- **3 `failed_replication` (GPU, 2026-08-29, tuning):** D9 per-commit marginal replay demoted `bbbce33c8b` (-0.209%), `2a52f805f0` (-0.478%), `b04fad244c` (-2.864%) off champion.
- **3 `failed_serving_gate` (GPU, 2026-09-06..07, tuning):** `bundle-bff30cebee0d.json` diverged (bench +5.958% vs serving n=5 -5.19% decisive / n=10 -2.176%); +3 git-only sibling keeps in provenance.
- **14 `failed_serving_gate` (DS41-main, 2026-09-29..10-04, test):** 8 keeps in `bundle-dca32b0e3441.json` (+0.101% `decisive=False`, COR held; includes C112 regression `9b148baab7`) + 6 keeps appended to Bundle Z (`fold-allkeeps-20261004`: -2.509% DS41, -1.403% Q38FN).
- **4 `failed_serving_gate` (DS41-b0ba, 2026-10-05, test):** `blockB (d1)` DS41 serving gate `dd3d9721c` vs `b0ba1d427` returned +1.015% (`decisive=False` vs 4.533% floor).
- **2 `failed_loo` (Q38FN-b0ba, 2026-10-06, test):** `385998e10a`/`a331665d4` (`R3` quiet confirm P4K +1.256%, P32K -0.313% neutral CI) and `0b982f1d56`/`4348de400` (`L4` 1.0144/1.0141 + joint `R1234` neutral).
- **1 `failed_cross_target_gate` (Q38FN-b0ba, 2026-10-08, test):** `e530a831e8` (`akm-cpu-q8-next-tile-prefetch`) failed cross-target check: DS41 peer regressed -4.139% decisively beyond 3.469% matched floor.

## Scoring Future Keep-Gate Changes

```python
from autokernel.history_replay.ak_keep_answer_key import load_answer_key, score_gate
key = load_answer_key()
test_rows = [r for r in key['records'] if r['split'] == 'test']
print(score_gate(test_rows, my_new_keep_gate))
```
