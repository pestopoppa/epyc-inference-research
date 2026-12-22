# BIRCH-FARFIELD-OFFLINE-ARM-1

Verdict: **DROP** | budget_in_target_8_12pct: False | candidate: birch_hp | layers: 16 (CAP-B Qwen3.8-27B 32K KV, workers=16, ~4m34s wall)

| arm | mean KL | rel_l2 | byte_ratio | kl_reduction_vs_hard_prune | extra_byte_overhead | in_target |
|---|---|---|---|---|---|---|
| hard_prune | 3.38598 | 0.0390984 | 0.09998 | - | - | True |
| lux | 2.61987 | 0.506843 | 0.09952 | 1.2924241876355467 | -0.00045549869537353516 | True |
| birch_drop | 13.169 | 0.16493 | 0.05600 | 0.25711782853555915 | -0.043970972299575806 | False |
| birch_p0 | 0.469883 | 0.103739 | 0.06476 | 7.206013437392009 | -0.0352158919752886 | False |
| birch_hp | 0.399788 | 0.0827133 | 0.09971 | 8.469445269849833 | -0.00026370359895130924 | True |

Per-layer KL range (min..max):
- hard_prune: 1.57588 .. 6.85324
- lux: 1.42369 .. 3.79032
- birch_drop: 6.66511 .. 21.5365
- birch_p0: 0.208618 .. 0.803111
- birch_hp: 0.173596 .. 0.701773
