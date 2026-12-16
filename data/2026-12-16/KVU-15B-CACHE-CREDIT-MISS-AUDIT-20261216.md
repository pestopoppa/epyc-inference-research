# KVU-15b cache-credit miss audit

Miss rate uses comparable credited calls; shortfalls and ratios summarize misses. P90 uses linear interpolation. Equal chronological windows omit the middle call when odd and exclude missing timestamps.

Included 20801 records; duplicates 0; SLOTS_DEBUG excluded 0.

| Port | Calls | Credited | Comparable | Misses | Miss rate | Zero-cache misses | Window miss rates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| :8070 | 16799 | 690 | 687 | 617 | 89.8% | 0 | 87.2% / 92.4% |
| :8083 | 3210 | 12 | 12 | 12 | 100.0% | 12 | 100.0% / 100.0% |
| :8074 | 792 | 0 | 0 | 0 | n/a | 0 | n/a / n/a |

## Verdict

- :8083: >=200 credited calls: no; both windows >5%: yes; Insufficient evidence for a persistent-threshold recommendation.
- :8070: >=200 credited calls: yes; both windows >5%: yes; Consider narrowing or removing fp_history credit.

Detailed port and role statistics, shortfalls, sources, unavailability reasons, and window counts are in the JSON report.
