# Operator Ruling Brief — `COLAB-PRL-JOLT-ZERO-CU-AUDIT-1` -> `COLAB-PRL-HARD-CODE-PILOT-1`

**Date:** 2026-12-23 (`0.00 CU` burned; `2,079.93 CU` remaining)  
**Receipt:** `data/prl-jolt-zero-cu-audit-20261223/prl_jolt_zero_cu_audit_receipt.json`  
**Status:** `COLAB-PRL-JOLT-ZERO-CU-AUDIT-1` **COMPLETE**. **`COLAB-PRL-HARD-CODE-PILOT-1` (`6–10 G4-h`, `~90–150 CU`) remains GATED on the two explicit operator rulings below.**

---

## Ruling 1 (Mandatory): `G1` (`median_train_nll_bits < 0.5`) Governance for PRL Reachable Demos

### Empirical Findings (`Qwen3-4B-Instruct-2507-Q8_0`, `n = 65` stratified CDOPD v3 rows, `4,004` scored answer tokens)
1. **Existing `G1` Definition Split:**
   - `scripts/colab_prep/distill_dwc_cdopd_trainer.py` computes `G1` at **token-level median** (`statistics.median(bits)`), which yields **`0.1271 bits/tok`** (`< 0.5` FAIL!) even on raw external specialist rows because `>50%` of syntactic code/prose tokens have near-zero surprisal (while mean is `2.0058 bits/tok` and p90 is `7.1606 bits/tok`).
   - Wave 3–5 runners (`run_cdopd_pure_e23_r32.py`) compute `G1` at **row-mean median**, which yields **`1.3844 bits/tok`** (`>= 0.5` PASS!) on `Qwen3-4B-Instruct-2507` (`external_codex` `3.321`, `external_claude` `2.923`, `external_Q38FN` `1.099`, `external_DS41F-1214` `0.651`; coding slice `2.072`, non-coding `0.562`) — matching historical Qwen4-35B external receipts (`1.95–2.64 bits/tok` vs `0.1489 bits/tok` on self-rollouts).
2. **PRL Reachable Demonstrations Cross Below `0.5 bits/tok` Under BOTH Definitions:**
   - Selecting the easiest-to-follow demonstrations (smallest `G_jump` smooth-max spike — invariant across all five $\beta \in \{0.25, 0.5, 1.0, 1.5, 5.0\}$):
     - **Top-25% easiest (`k=16`):** token median = **`0.0302 bits/tok`**, **row-mean median = `0.4064 bits/tok` (`< 0.5` FAIL)**.
     - **Top-10% easiest (`k=6`):** token median = **`0.00013 bits/tok`**, **row-mean median = `0.0633 bits/tok` (`< 0.5` FAIL)**.
   - Exact PRL sigmoid surprisal gating (`prl_surprisal_weights`, $\kappa=1.0$, $b=-2.0$ nats) retains `68.32%` mean token weight while suppressing `88.1%` of `>4-nat` spikes and `100.0%` of `>8-nat` spikes below `0.1×` mean weight.

### Operator Ruling Options for `G1`
- **Option G1-A (Recommended):** Standardize `G1 >= 0.5 bits/tok` explicitly as **row-mean median** for non-PRL external distillation (`CD-OPD` / `DWC`), and for **PRL self-teacher arms** (which optimize for low student NLL by design on all-fail prompts) **waive the raw `0.5 bits/tok` floor in favor of a three-part anti-collapse & anti-shortcut guard**:
  1. `student_base_pass@8 == 0%` on every training problem (proving genuine all-fail non-triviality),
  2. `JoltKlDriftMonitor` per-step reverse-KL drift kill + `detect_prl_shortcut_leak` regex hard kill gate (`<= 5%` leak rate), and
  3. Post-training local MI210/EPYC full-vocab KLD gate + `T4-v1.2` easy-retention slice check.
- **Option G1-B (Strict):** Keep `G1 >= 0.5 bits/tok` (row-mean median) strictly enforced on PRL sweep 1 (high probability of killing a genuinely reachable PRL sweep).
- **Option G1-C (Lowered Floor):** Lower PRL row-mean `G1` floor to `0.15 bits/tok` alongside the shortcut-leak and KL-drift kill gates.

---

## Ruling 2: Closing the `>= 200` All-Fail Unit-Test Coding Task Gap (`143` vs `200`)

### Empirical Findings (`1,751` active AutoPilot trials, `87,589` rows, `2,062` coding qids + `T4-v1.2` `179` tasks + `question_pool.jsonl`)
- **AutoPilot journals alone** contain `833` strict all-routes all-fail coding qids (`479` with any `c`, `322` in `question_pool.jsonl`), of which **`143`** are strict single-turn unit-test-verified (`code_execution`) tasks (`115` train / `28` holdout — **`57` short of `200`**; `frontdoor` all-fail eligible = `113`).
- **`T4-v1.2` (`179` tasks, `97` failed):** `25` failed tasks carry targeted unit tests, all requiring a multi-file repo worktree rather than single-turn sandbox execution.
- **Canonical gold code vs unit tests:** In `question_pool.jsonl`, `bigcodebench` (`1,140`), `livecodebench` (`704`), `usaco` (`520`), and `mode_advantage`/`real_suite_v1` (`75`) total **`2,439` single-turn executable unit-test (`code_execution`) tasks** — however, `expected` stores entry-point identifiers rather than full gold reference code (only **`1`** journal all-fail task had both substantive reference code and unit tests; `29` frontdoor-all-fail tasks had verified specialist sibling passes).

### Operator Ruling Options for Dataset Sourcing
- **Option D-1 (Recommended — `~0.5 G4-h` Phase-0 screen inside the `6–10 G4-h` cap):** Screen `Qwen3-4B-Instruct-2507` (`pass@8 == 0`) over `~500` `bigcodebench` + `livecodebench` + `usaco` tasks from `question_pool.jsonl` (prioritizing the `143` journal all-fail qids first) to assemble **`>= 240` verified 4B-student all-fail unit-test tasks (`200` train + `40` disjoint holdout)**, using hidden unit-test specs + failing execution feedback (and sibling passes where available) as privileged context `c` (exact `intake-4482` LCBv6 recipe; zero external dataset download required).
- **Option D-2 (Journal-Only Narrow Pilot):** Run `COLAB-PRL-HARD-CODE-PILOT-1` on the `143` already-observed journal all-fail unit-test tasks (`115` train / `28` holdout), accepting the smaller `n=28` holdout CI width.
- **Option D-3 (Hold Pilot):** Hold `COLAB-PRL-HARD-CODE-PILOT-1` at `0 CU` until canonical reference solutions are hydrated into `question_pool.jsonl`.
