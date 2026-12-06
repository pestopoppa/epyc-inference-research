# Keep gate: numeric classes, K14 canaries and the HIP mutation table

Base: Super-Champion `97163a1a5`. Nothing here has run on the MI210 yet, and no model was run.

- **Box #14** (AK-KEEPGATE-NUMERIC-CLASS-AND-CANARIES-1): the CPU half is done. The box stays open: the champion false-positive
  check needs the GPU, and some canary families in the box text are missing (listed below).
- **Box #13** (AKX-MUTATION-KILL-TABLE-1), HIP half: 10 mutants compile, link and change the gfx90a code. The kill table itself is
  still to be run. The AVX-512 half is not part of this directory.

Terms: **P8** is the existing gate (211 random-value cases). **K14** is the new set of 68 cases with inputs whose correct output is
known in closed form. **PRE** is P8; **POST** is P8 plus K14.

## Box #14

### Numeric class per op leg

| Op | Class | K14 cases | Value tolerance | Oracle tolerance | Why |
|---|---|---|---|---|---|
| CONCAT | INT-EXACT | 2 | 0 | - | Pure element copy, no arithmetic. K14 compares values with max abs diff 0; the repeat probe compares bytes. |
| ARGSORT | INT-EXACT | 2 | 0 | - | Integer output, unique keys, so exactly one valid order. |
| TOP_K | INT-EXACT | 2 | 0 | - | Integer output whose order inside a row is unspecified. Compared as a set per row; the base test compares one multiset over the whole tensor and misses exchanged rows. |
| MOE_WEIGHTED_REDUCTION | FMA-CHAIN | 3 | 0 | - | Serial f32 multiply-add over experts. The K14 probe uses small integers times powers of two, so every partial sum is exact and tolerance 0 holds in any order. |
| QSA_SPARSE_ATTN | FMA-CHAIN | 12 | 0.0005 | 0.0011 | K/V (F16 or Q8_0) are widened to f32 before f32 multiply-adds; no f16 MFMA. Reduction order differs from the CPU and the softmax uses expf, so not bit-exact. |
| FLASH_ATTN_EXT | FTZ-MULADD | 36 | 0.0005 | 0.00101, 0.0011, 0.00488 | S = QK^T and O = PV use v_mfma_f32_16x16x16f16, with P rounded to f16: f16 operands below 2^-14 are the flush hazard. Also contains expf. One label covers the whole op; the kernel chosen per shape has not been witnessed on the device. |
| SOFT_MAX | TRANSCENDENTAL | 10 | 1e-06 | 6.1e-05 | f32 expf, sum and reciprocal. expf differs between libm and ROCm, so bit identity with the CPU is not a valid requirement. |
| TOPK_MOE | TRANSCENDENTAL | 1 | 1e-07 | - | Mixed leg: ids are INT-EXACT, weights come from a softmax. Labelled by the weaker class. |

Value tolerance is NMSE against the CPU reference, or exact comparison where it is 0. Oracle tolerance is the worst single-element
error against the closed form: relative, except absolute for the needle probe.

- TRANSCENDENTAL is an addition; the box text names only the other three classes.
- There is no quantized-dot leg. No gate op computes an integer dot product: Q8_0 K/V is dequantized to f16 (FLASH_ATTN_EXT) or f32 (QSA) first. MUL_MAT / MUL_MAT_ID are outside this gate.
- These files changed in the five latest champion commits but no gate case exercises them, so they have no class: `hc-fuse.cu`, `qwen4-hc-fuse.cu`, `qwen4-hc-batch-w31c.cuh`, `qwen4-wave2b.cuh`, `qsa-score-fuse.cuh`, `ssm-conv.cu`, `rope.cu`, `convert.cu`, `gdn-sublayer-plan.h`.

### Dequantized weights below 2^-14

Elements x with 0 < |x| < 2^-14, the values an f16 MFMA operand on gfx90a would flush. Every element of the listed GGUFs was counted.

| Type | Files | Elements | Below 2^-14 | Fraction | Worst tensor fraction |
|---|---|---|---|---|---|
| Q6_K | 1 representative | 155,582,464 | 0 | 0.00e+00 | 0.00e+00 |
| Q6_K | 2 served | 5,803,868,160 | 2 | 3.45e-10 | 9.93e-09 |
| Q4_0 | 1 representative | 595,984,384 | 0 | 0.00e+00 | 0.00e+00 |
| F16 | 2 representative | 1,831,731,200 | 4,581,652 | 2.50e-03 | 8.24e-03 |
| BF16 | 7 served | 2,135,984,128 | 1,324,618 | 6.20e-04 | 6.60e-02 |
| Q8_0 | 8 served | 109,831,323,648 | 1,108,915 | 1.01e-05 | 3.13e-02 |
| IQ4_NL | 3 served | 107,751,718,912 | 381,830 | 3.54e-06 | 7.45e-06 |
| Q4_K | 1 served | 25,351,159,808 | 69,156,330 | 2.73e-03 | 1.99e-02 |
| IQ3_S | 2 served | 78,852,915,200 | 0 | 0.00e+00 | 0.00e+00 |
| IQ4_XS | 1 served | 1,677,721,600 | 3 | 1.79e-09 | 3.58e-09 |

"Served" means seen running on this host on 2026-12-06 or named in an active handoff. No served file holds Q4_0 or F16 weights, so
those rows use stand-in files.

### New canaries and the CPU self-test

- **edge**: V equal for all visible keys, so O = V; a P dropped from PV but kept in sum(p) lowers O.
- **contrast**: two key classes, logit gap about 2.9..4.9; exposes a relative logit-scale error.
- **needle**: one matching key per (token, head) at a distinct cell, beside a better match hidden by the mask; exposes wrong index, head or mask.
- **fp64_rows**: softmax against FP64: uniform, spread, leading -inf, one-hot last.
- **exact_ints**: all partial sums exact.
- **bytes**: transposed copy through the LDS tile path.
- **ids**: exact sort order.
- **row_sets**: index set per row.

The smallest f16 operand that must contribute is P = exp(-9) = 1.23e-4 = 2^-12.98 (edge probe, P relative to the running maximum). It sits above 2^-14 by
construction, so a correct kernel does not depend on flush behaviour.

The self-test uses the CPU reference as the candidate and adds one fault per pass. It proves the checker, not the device kernels.

| Fault | K14 caught | by value tolerance alone | P8 caught |
|---|---|---|---|
| zeros | 68/68 | 68 | 209/211 |
| constant | 68/68 | 68 | 207/211 |
| eps | 68/68 | 20 | 138/211 |
| swap | 68/68 | 68 | 162/211 |
| race | 15/15 | 0 | not in this self-test |

- Clean pass: 0 false positives in 68 K14 and 211 P8 cases.
- All-zeros and constant outputs at length 131072 fail the numeric tolerance alone: attention 12/12 and softmax 2/2 for each fault.
- The eps fault (outputs 0.8 % too large) passes the 5e-4 NMSE tolerance in every attention case. Only the oracle catches it.
- The optimized CPU kernel (not the reference) fails 10 of 68 K14 cases, all attention with F16 KV. The cause has not been
  investigated. It does not affect the gate, which compares the device with the CPU reference.

### Coverage of the box text

| Item | Status | Note |
|---|---|---|
| numeric class per op leg | covered for the 8 gate ops | Printed per case by K14 and collected in the receipt op_legs. Other legs: see touched_files_outside_gate. |
| every new canary catches its seeded fault | covered (CPU) | Faults are written into the host copy of the output (race: into the repeat buffer). Proves the checker, not device kernels. |
| zero false positives on champions within the budget | OPEN | Needs the MI210 control run (M00_control). Budget: 60 s per pass. |
| QDEC sub-2^-14 count per served type | covered | qdec_sub14.json; first shards (11 MB each) of the two split models were not scanned. |
| FTZ-MULADD: bit-exact against a pinned GPU config plus flush-aware CPU envelope | not implemented | K14 uses closed-form oracles with operands above the flush limit instead. Flushing below 2^-14 is avoided, not modelled. |
| leading -inf rows | covered | SOFT_MAX fp64_rows pattern 2. |
| eps mutation the tolerance must reject | covered | x *= 1 + 2^-7. |
| output-location canary | covered | needle probe and swap fault. |
| poison-fill | partial | Repeat probe fills fresh outputs with 0xA5 / 0xFF (0xFF.. is NaN in f32), on repeat cases only. Existing P8 mechanism. |
| num_splits == 1 with NaN-poisoned outputs | not targeted | No case pins the split count. |
| zero-length | partial | P8 has one CONCAT case with an empty source; K14 adds none. |
| red zones | not enabled in this gate | Guard bands exist in test-backend-ops (AKX_GUARD_BANDS=1) but neither runner sets it. |
| 2^31 offsets | not in this gate | Only the opt-in MUL_MAT_ID case GGML_TEST_MMVF_I64=1. |
| seqused-only varlen | missing |  |
| cross-config reduction order incl. bf16 vs bf16_1k, values >= 2^-126 | missing |  |

## Box #13: HIP mutants

| Mutant | Family | Kernel | Fault | Predicted PRE | Predicted POST |
|---|---|---|---|---|---|
| M01_off_by_one_tail | boundary | `soft_max_f32 (runtime width)` | exp loop stops one column early | killed | killed |
| M02_wrong_stride | index | `moe_weighted_reduction_f32_vec4` | token stride is one expert short | survived | killed |
| M03_missing_barrier | synchronization | `concat_dim0_tiled_w29g` | barrier between LDS tile load and store removed | survived | killed |
| M04_ftz_early_flush | precision | `gv7_softmax (RF7 verify attention, Q8_0 KV)` | P below 2^-12 is flushed before the PV product but stays in sum(p) | survived | killed |
| M05_scale_error | precision | `k_qsa_sparse_attn_w29b` | logit scale 1 % too large | survived | killed |
| M06_wrong_mask_plane | index | `soft_max_f32` | mask plane offset i12 dropped | survived | killed |
| M07_constant_softmax | precision | `soft_max_f32<use_shared = false> (> 16k columns)` | writes a constant row | survived | killed |
| M08_lds_race | synchronization | `k_qsa_sparse_attn_w29b` | barrier removed: batch m overwrites LDS while other waves still read batch m-1 | survived | uncertain |
| M09_wrong_head_index | index | `k_qsa_sparse_attn_w25d` | output head index interleaved instead of grouped | survived | killed |
| M10_sign_flip | precision | `soft_max_f32_short_masked (<= 8 columns)` | mask subtracted | killed | killed |

The last two columns are predictions from reading the code, not results. M08 depends on timing and may survive.

### Running it

Hold the GPU lease, then:

    cd /mnt/raid0/llm/tmp/s1-q4-fuse/box13_14_akx_keepgate
    env -u AUTOKERNEL_CANARY_REF_SELFTEST GPU=0 BUILD_CPUS=0-15 ./run_kill_table.sh

1. Builds the POST test binary from the worktree source plus `new_canaries.diff`, in a temporary directory.
2. Rebuilds the unmodified kernels as M00_control and runs PRE and the full POST gate, seeded faults included. If either fails, it stops
   before any mutant. This run is also the missing champion false-positive check.
3. For each mutant: patches one file, rebuilds `libggml-hip.so` beside the champion's, checks that it is the library loaded and that the
   device code differs, then runs P8 (PRE) and the clean K14 pass. POST counts as killed if either kills it.
4. Writes `hip_mutation_kill_table.json` with the first killing cases and totals per family. Verdicts are `killed_pre`,
   `killed_by_new_canary`, `unresolved` (survived both) or `invalid` (the gate did not run).

The worktree must be at `97163a1a5` with no local changes under `ggml/`. The script writes nothing there.

CPU pinning: builds use `BUILD_CPUS` (default 19). Both gates use cores 22-23; P8 hardcodes them, and `GATE_CPUS` changes K14 only.
No gate uses core 19. This was checked by logging every `taskset` request (`work/pincheck.log`).

Two fixes were made to the scripts in this pass:

- `run_keepgate.py` now drops `AUTOKERNEL_CANARY_REF_SELFTEST` on any non-CPU backend. Left set, it replaces the device output with the
  CPU reference, and wrong output values would pass K14.
- `kill_table.py` deletes old receipts before each gate, so a rerun cannot score a stale one.

Check any `killed_by_crash_or_timeout` row by hand: a K14 pass took about 32 s of its 60 s budget in the CPU dry run, so a busy host could
cause a timeout that looks like a kill.
