# Q38FN routing trace audit

**No verified raw Q38FN routing trace found; replay and Q38FN GO/STOP remain unevaluated.** Recursive filename searches covered `/mnt/raid0/llm/archive`, `/mnt/raid0/llm/epyc-inference-research/data`, and `/mnt/raid0/llm/tmp`, including trace/router/routing/INF-72 names and npz, jsonl and bin candidates. Unlabelled or compressed data cannot be excluded.

Original `/mnt/raid0/llm/tmp/roi-prep-20261023/INF-72-RT1/results` and archive `/mnt/raid0/llm/archive/scratch-evidence-20261125/roi-prep-20261023/INF-72-RT1/results` were not located. Git history for `data/moe-routing-rt1-q38fn-20261023` identifies commit `d3db98e281`; the README says 27 raw shards were not committed, while analysis outputs remain. The prior intake reports a 2026-11-25 reclaim; this search cannot independently establish the cause. Q38FN trace geometry was 48 layers, 512 experts, top 10.

The existing DS41F replay reports **STOP_DS41F, 0/36 configurations passing** equal-total gate; that is not a Q38FN result. Source: `data/s2-dec19-intake-20261219/MOE-CACHE-STRATA-HEAT-REPLAY-1.json`.
