# M00 calibration of the K14 gate (Box #14), 2026-12-06

Status: calibrated offline from the first MI210 control run. The new binary has **not** run on the MI210, and no mutant has run there
yet (the v1 control failed, so the table stopped before M01). `new_canaries.diff` sha256 `d05c9634...43cdfa`.

## 4 QSA_SPARSE_ATTN failures (repeat only): summation order, not a kernel race
- All four are edge/contrast, nb=32. `k_qsa_sparse_attn_w29b` and its combine have no atomics.
- The cause is upstream of it: `top-k.cu` appends selected cells with `atomicAdd`, so the order of the 259 cells differs per launch and
  so does the f32 sum. The needle probe (one nonzero term) repeated bit for bit 20/20 on the same kernel, which fits. This is inferred
  from code and probe pattern; the index order was not captured on the device.
- **The exact max diff over the 20 MI210 repeats is not recoverable**: v1 only logged pass/fail. Estimates: a f32 model of the kernel
  over 20 random orders gives 2.2e-6 relative / 6.0e-7 absolute (`work/qsa_order_sim.py`); recorded oracle errors (<= 1.8e-6) suggest
  about 3.6e-6 between two launches. The log now prints `repeat_rel` and `repeat_tol`.
- New rule: relative 1e-5 per element for QSA edge/contrast. Everything else, needle included, stays bitwise.
- One lost low-class cell moves a contrast output by >= 7.0e-3, 700x the bound. M08 is still timing dependent: a kill is not guaranteed.
- The seeded race fault on these cases flips mantissa bit 10 (6e-5 .. 1.2e-4) instead of the LSB, which is now inside the tolerance.

## 6 FLASH_ATTN_EXT failures (oracle only): two different causes
1. **Flush, hs=64 edge (2 cases, 0.00725).** The rocWMMA kernel stores P/8 (`FATTN_KQ_MAX_OFFSET`), so the probe's 2^-13 becomes 2^-16,
   below the f16 normal limit. My v1 claim that all operands stay above 2^-14 was wrong for this kernel. Flushing the 236 low keys that
   share a 256-key chunk with a high key predicts O/V = 0.992927; recorded values lie in [0.992745, 0.992825]. The device oracle now
   uses that prediction (remaining error <= 1.9e-4).
2. **f16 accumulation (4 contrast cases, 0.0013 .. 0.0071).** rocWMMA (hs=64) and vec (nb=1, F16 KV) accumulate PV in f16. These
   bounds are empirical, not derived.

| Leg | Old bound | New bound | Worst seen on MI210 |
|---|---|---|---|
| hs=64, all probes; hs=256 nb=1 F16 kv=1024 | 0.00101 | 0.0039 (2^-8) | 0.0019 |
| hs=256 nb=1 F16 kv=131072, contrast | 0.00488 | 0.0085 | 0.00707 |
| all other legs | unchanged | unchanged | |

**Why not a blanket 0.01:** the seeded eps fault is 2^-7 = 0.0078, so it would pass; a trial with 0.01 on the last leg alone already missed
it. M04 moves O by only about 0.029, so 0.01 would also leave 3x, not 10x. The M04 legs (hs=256, nb=5 and 8, Q8_0) keep 0.0011 and
0.0049, i.e. about 26x and 6x. M07 is a SOFT_MAX mutant; its bound did not change.

## Checks (CPU only)
- Self-test: K14 0/68 false positives; zeros, constant, eps, swap 68/68 caught; race 15/15. P8: 0/211 false positives, catches unchanged.
- Replay of the recorded MI210 control with the new bounds (`work/replay_m00.py`): 0 false positives, 0 missed zeros/constant/eps/swap.
  v1 missed eps on the two hs=64 edge cases because the flush cancelled it. The replay **assumes** the 4 QSA repeats are within 1e-5.
- The CPU self-test does not execute the flush model (device only); the replay covers it with bounds from the recorded numbers.
- `MODE=build ./run_kill_table.sh`: control and M01..M10 compile, link, load, and differ in gfx90a code.

## Box #13-v2
    env -u AUTOKERNEL_CANARY_REF_SELFTEST GPU=0 BUILD_CPUS=0-15 ./run_kill_table.sh
Check first in `runs/M00_control/post.k14_none.log`: `repeat_rel` on the 4 QSA edge/contrast nb=32 cases must be <= 1e-5. If it is
larger, do not raise the bound before finding out why. The control still aborts the table if it fails.

Saved: v1 run in `runs/M00_control_v1`, v1 patch in `work/new_canaries.v1.diff`. `design.md`,
`keepgate_numeric_class_and_canaries.json` and `work/dryrun.json` still describe v1; this file supersedes their tolerances and FTZ claim.
