# WRAP-9 part (a): within-arm Phase-R eviction re-derivation (2026-12-24)

Source: INF-70 champion-3 window-3 raw rescue (`docs/design/inf70-r2362-evidence-20261102/raw-evidence.tar.gz`, sha256 aac4a5e533134784d2cc4cab2ccf07ad0e8be88849f553aa12a99c36e4f688bc); `runs/R_C{1,3}_r{1,2,3}.{rows.jsonl,timeline}`. Replay: `scripts/analysis/wrap9_within_arm_phase_r.py <extracted>/runs`. Result: `RESULT.json`. Arms never pooled for the estimate.

- Eviction seconds reproduce the filed imbalance: R_C1 107/129/139 (mean 125 s); R_C3 140/83/0 (mean 74.3 s).
- Per-round decode t/s (pred_n>=16): R_C1 20.456/19.324/18.833 (mean 19.538); R_C3 20.491/20.530/20.748 (mean 20.590). Arm-mean ratio **1.0539** (+5.39%).
- Within-arm slopes (t/s per evict-s): R_C1 -0.0509, R_C3 -0.0019 (both negative; n=3 each, descriptive only).
- Pooled cross-arm slope -0.0088 is also negative: **no Simpson sign inversion reproduced** on this data; the filed claim is not confirmed here (it may have come from a different, per-prompt/time-resolved record).
- Matched-eviction (nearest-evict, one-to-one) ratios 1.0143 / 1.0624 / 1.0880 (gaps -107/-46/+1 s), mean **1.0549**; only one pair is within 30 s (1.0880). The slope-adjusted ratio at common eviction (0.986) extrapolates a 3-point slope and is NOT a usable estimate.
- The filed "+8.60%" is not reproduced by any estimator here (1.0539 round-level; AUDIT.md's 1.7151/2.1857 are other estimands). So the "~1-3 point inflation" cannot be quantified: evidence says within-arm eviction cost matters for R_C1 (~-0.05 t/s per s) but the 3-round design cannot separate it from launch order/contention.
- Recommendation: close part (a) as RE-DERIVED_INCONCLUSIVE (n=3/arm); do not quote +8.60% or a corrected figure. Part (b) labels 1.4993x/1.5149x remain SUPERSEDED.
