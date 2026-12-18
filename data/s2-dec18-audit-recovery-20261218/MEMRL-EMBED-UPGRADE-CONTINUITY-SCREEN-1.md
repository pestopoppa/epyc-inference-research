# MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1 (J2) — verdict: **DROP**

Paired vectors: 64515 (old 1024d -> new 256d). Queries n_total=1000, n_valid=697, n_invalid_or_abstain=303; corpus=25214; cal pool=1000; zero key overlap (validated).

Gate pass counts over 20 aligned candidates: {'ndcg_lb': 0, 'route_lb': 0, 'critical_miss': 3, 'latency': 20, 'cost': 20, 'shuffled_margin': 11, 'leakage': 20}

| orient | n_cal | method | nDCG@10 | recall@10 | dNDCG LB95 | route acc | dRoute LB95 pp | crit miss d |
|---|---|---|---|---|---|---|---|---|
| native | 0 | full_reembed_eg2 | 1.0000 | 1.0000 | 0.0000 | 0.2500 | 0.00 | 0 |
| native | 0 | old_bge_native | 0.4254 | 0.3648 | -0.5948 | 0.2430 | -3.20 | 19 |
| query_to_old | 10 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2050 | -7.40 | 79 |
| query_to_old | 10 | mean_shift | 0.0000 | 0.0000 | -1.0000 | 0.1430 | -13.60 | 149 |
| query_to_old | 10 | rank_limited_procrustes | 0.0085 | 0.0070 | -0.9946 | 0.1890 | -9.00 | 108 |
| query_to_old | 10 | ridge_regression | 0.0103 | 0.0086 | -0.9931 | 0.2010 | -7.70 | 91 |
| query_to_old | 10 | shuffled_rank_limited_procrustes | 0.0063 | 0.0051 | -0.9960 | 0.2130 | -6.50 | 76 |
| query_to_old | 10 | shuffled_ridge_regression | 0.0073 | 0.0063 | -0.9953 | 0.2230 | -5.80 | 65 |
| query_to_old | 30 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2050 | -7.40 | 79 |
| query_to_old | 30 | mean_shift | 0.0000 | 0.0000 | -1.0000 | 0.1820 | -9.70 | 101 |
| query_to_old | 30 | rank_limited_procrustes | 0.0111 | 0.0113 | -0.9926 | 0.1900 | -8.90 | 89 |
| query_to_old | 30 | ridge_regression | 0.0136 | 0.0137 | -0.9903 | 0.2040 | -7.50 | 82 |
| query_to_old | 30 | shuffled_rank_limited_procrustes | 0.0014 | 0.0011 | -1.0000 | 0.1660 | -11.40 | 114 |
| query_to_old | 30 | shuffled_ridge_regression | 0.0011 | 0.0012 | -1.0000 | 0.1670 | -11.30 | 121 |
| query_to_old | 100 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2050 | -7.40 | 79 |
| query_to_old | 100 | mean_shift | 0.0000 | 0.0000 | -1.0000 | 0.1960 | -8.40 | 86 |
| query_to_old | 100 | rank_limited_procrustes | 0.0429 | 0.0416 | -0.9648 | 0.2410 | -3.80 | 28 |
| query_to_old | 100 | ridge_regression | 0.0540 | 0.0474 | -0.9555 | 0.2380 | -4.20 | 47 |
| query_to_old | 100 | shuffled_rank_limited_procrustes | 0.0000 | 0.0000 | -1.0000 | 0.1860 | -9.50 | 102 |
| query_to_old | 100 | shuffled_ridge_regression | 0.0001 | 0.0001 | -1.0000 | 0.2060 | -7.10 | 83 |
| query_to_old | 300 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2050 | -7.40 | 79 |
| query_to_old | 300 | mean_shift | 0.0000 | 0.0000 | -1.0000 | 0.1860 | -9.50 | 80 |
| query_to_old | 300 | rank_limited_procrustes | 0.1385 | 0.1244 | -0.8753 | 0.2580 | -2.10 | 9 |
| query_to_old | 300 | ridge_regression | 0.0523 | 0.0482 | -0.9554 | 0.2360 | -4.41 | 32 |
| query_to_old | 300 | shuffled_rank_limited_procrustes | 0.0008 | 0.0007 | -1.0000 | 0.1790 | -10.10 | 92 |
| query_to_old | 300 | shuffled_ridge_regression | 0.0000 | 0.0000 | -1.0000 | 0.2410 | -4.60 | 33 |
| query_to_old | 1000 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2050 | -7.40 | 79 |
| query_to_old | 1000 | mean_shift | 0.0000 | 0.0000 | -1.0000 | 0.2210 | -6.10 | 46 |
| query_to_old | 1000 | rank_limited_procrustes | 0.2620 | 0.2250 | -0.7566 | 0.2470 | -3.10 | 1 |
| query_to_old | 1000 | ridge_regression | 0.1432 | 0.1228 | -0.8707 | 0.2500 | -2.80 | 12 |
| query_to_old | 1000 | shuffled_rank_limited_procrustes | 0.0001 | 0.0003 | -1.0000 | 0.1870 | -9.20 | 82 |
| query_to_old | 1000 | shuffled_ridge_regression | 0.0000 | 0.0000 | -1.0000 | 0.2410 | -4.60 | 33 |
| old_to_new | 10 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2170 | -6.60 | 69 |
| old_to_new | 10 | mean_shift | 0.0009 | 0.0007 | -1.0000 | 0.1720 | -11.00 | 88 |
| old_to_new | 10 | rank_limited_procrustes | 0.0121 | 0.0119 | -0.9917 | 0.2190 | -6.10 | 55 |
| old_to_new | 10 | ridge_regression | 0.0110 | 0.0118 | -0.9926 | 0.2280 | -5.20 | 46 |
| old_to_new | 10 | shuffled_rank_limited_procrustes | 0.0070 | 0.0066 | -0.9957 | 0.2540 | -2.50 | 5 |
| old_to_new | 10 | shuffled_ridge_regression | 0.0088 | 0.0089 | -0.9944 | 0.2260 | -5.40 | 26 |
| old_to_new | 30 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2170 | -6.60 | 69 |
| old_to_new | 30 | mean_shift | 0.0006 | 0.0006 | -1.0000 | 0.1840 | -9.80 | 80 |
| old_to_new | 30 | rank_limited_procrustes | 0.0284 | 0.0306 | -0.9779 | 0.2310 | -5.00 | 41 |
| old_to_new | 30 | ridge_regression | 0.0328 | 0.0344 | -0.9743 | 0.2330 | -4.70 | 34 |
| old_to_new | 30 | shuffled_rank_limited_procrustes | 0.0001 | 0.0001 | -1.0000 | 0.2160 | -6.50 | 49 |
| old_to_new | 30 | shuffled_ridge_regression | 0.0004 | 0.0008 | -1.0000 | 0.1810 | -10.00 | 76 |
| old_to_new | 100 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2170 | -6.60 | 69 |
| old_to_new | 100 | mean_shift | 0.0003 | 0.0004 | -1.0000 | 0.1930 | -8.60 | 79 |
| old_to_new | 100 | rank_limited_procrustes | 0.0977 | 0.0886 | -0.9133 | 0.2430 | -3.80 | 28 |
| old_to_new | 100 | ridge_regression | 0.0903 | 0.0835 | -0.9203 | 0.2280 | -5.10 | 32 |
| old_to_new | 100 | shuffled_rank_limited_procrustes | 0.0000 | 0.0000 | -1.0000 | 0.2080 | -7.40 | 58 |
| old_to_new | 100 | shuffled_ridge_regression | 0.0020 | 0.0019 | -0.9996 | 0.2000 | -8.10 | 75 |
| old_to_new | 300 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2170 | -6.60 | 69 |
| old_to_new | 300 | mean_shift | 0.0002 | 0.0004 | -1.0000 | 0.1840 | -9.50 | 91 |
| old_to_new | 300 | rank_limited_procrustes | 0.1959 | 0.1741 | -0.8195 | 0.2580 | -2.30 | -9 |
| old_to_new | 300 | ridge_regression | 0.1533 | 0.1311 | -0.8606 | 0.2280 | -5.00 | 26 |
| old_to_new | 300 | shuffled_rank_limited_procrustes | 0.0000 | 0.0000 | -1.0000 | 0.1920 | -8.90 | 83 |
| old_to_new | 300 | shuffled_ridge_regression | 0.0010 | 0.0019 | -0.9998 | 0.1860 | -9.30 | 89 |
| old_to_new | 1000 | unaligned | 0.0000 | 0.0001 | -1.0000 | 0.2170 | -6.60 | 69 |
| old_to_new | 1000 | mean_shift | 0.0002 | 0.0004 | -1.0000 | 0.1920 | -8.71 | 82 |
| old_to_new | 1000 | rank_limited_procrustes | 0.3291 | 0.2867 | -0.6890 | 0.2650 | -1.30 | -16 |
| old_to_new | 1000 | ridge_regression | 0.3784 | 0.3290 | -0.6408 | 0.2570 | -2.00 | -4 |
| old_to_new | 1000 | shuffled_rank_limited_procrustes | 0.0006 | 0.0009 | -0.9999 | 0.2130 | -6.60 | 60 |
| old_to_new | 1000 | shuffled_ridge_regression | 0.0008 | 0.0006 | -1.0000 | 0.1850 | -9.70 | 78 |

Cost: full EG2 re-embed 2345s (65977 texts); min adapter-update speedup over grid 65.6x.
Raw per-query: `/mnt/raid0/llm/tmp/s2-j2-memrl-copy/j2_per_query_raw.jsonl.gz` sha256 `3c77561c9a83d6c308b9f0be5e377f5ac0d6f1e2922be565b501f63ed3f9103d` (62000 lines).

Best aligned: {'orientation': 'old_to_new', 'n_cal': 1000, 'method': 'ridge_regression', 'ndcg_mean': 0.378421}.

Caveats: Legacy and EG2 vectors come from the same texts; objective-hash disjointness is the leakage guard. Adapter latency measured on single-vector transforms; old_to_new has no query-time adapter. full re-embed wall time is an upper bound from manifest timestamps, runtime CPU -t 2.
