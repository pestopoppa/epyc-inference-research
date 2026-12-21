# KVU-15b cache-credit miss audit

Miss rate uses comparable credited calls; shortfalls and ratios summarize misses. P90 uses linear interpolation. Equal chronological windows omit the middle call when odd and exclude missing timestamps.

Included 6899 records; duplicates 0; SLOTS_DEBUG excluded 0.

| Port | Calls | Credited | Comparable | Misses | Miss rate | Zero-cache misses | Window miss rates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| :8070 | 3832 | 0 | 0 | 0 | n/a | 0 | n/a / n/a |
| :8083 | 2240 | 130 | 130 | 104 | 80.0% | 76 | 80.0% / 80.0% |
| :8074 | 827 | 0 | 0 | 0 | n/a | 0 | n/a / n/a |

## Verdict

- :8083: >=200 credited calls: no; both windows >5%: yes; Insufficient evidence for a persistent-threshold recommendation.
- :8070: >=200 credited calls: no; both windows >5%: no; Insufficient evidence for a persistent-threshold recommendation.

Detailed port and role statistics, shortfalls, sources, unavailability reasons, and window counts are in the JSON report.

Snapshot at ~16:34 UTC; the live file continues to grow. Separate historical orchestrator log: 258 records, :8070 0/0 credited/comparable, :8083 1/1; not merged.

Wave AU commit `d1777c4bb` is in origin/main; it defaults :8070 fp_history to disabled. The live sample reports `disabled_port` 3,660 times on :8070. :8083 has 130 fp_history credits and remains **OPEN** below 200, with 52/65 misses in each window; the :8070 mitigation does not close :8083. No matching subject appeared in the latest 40 commits.
