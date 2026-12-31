# GDN MambaMolt / GhostCake feasibility memo

**Verdict: HOLD** - numerics screen passes (host-side only); transfer model shows host-resident update is bandwidth-bound; needs real-weight/HRC quality pilot before GO

## Numerics (fp16 SR U/V + fp32 S, readout-first, rank 8)
- seed 42: mean drift 0.0048, unstable 0.000, max ortho 0.0097
- seed 137: mean drift 0.0050, unstable 0.000, max ortho 0.0097
- seed 2026: mean drift 0.0049, unstable 0.000, max ortho 0.0094

## Rank-warming gate: **ACCEPT** (worst unstable frac 0.000, limit 0.01)

## Transfer model (36 GDN layers, 16 heads, 128x128)
- dense 37.7 MB/seq vs factors 2.38 MB/seq (15.9x)
- us/token/seq: PCIe dense 3020, PCIe factor 190, DRAM dense 155, DRAM factor 10, HBM dense 53, HBM factor 3
- max batch within 25 ms step: DRAM dense 160, DRAM factor 2554, PCIe dense 8, PCIe factor 131
- HBM-resident capacity (96 GB free): dense 2543, factor 40374
- state is context-independent; state bytes equal KV bytes at ~1536 tokens (per-token KV estimate)
