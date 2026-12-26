# AutoKernel hardware notes

## AMD Instinct MI210 · gfx90a (CDNA 2)

- **Execution.** Wavefronts have 64 lanes across 104 CUs. Use wave64 MFMA
  lane/fragment layouts for FP16, BF16 and INT8. Select opcodes and accumulator
  types explicitly (FP32 for common FP16/BF16 variants, INT32 for INT8).
- **Memory.** Budget 64 KiB LDS per CU. Include padding and every stage of a
  double buffer when estimating resident workgroups. Keep global access
  coalesced and check LDS bank conflicts. The 64 GB HBM2e device has a rated
  peak of 1.6 TB/s. Measure sustained bandwidth for the actual access pattern.
- **Occupancy.** VGPR/AGPR allocation granularity and accumulator placement can
  drop resident waves abruptly. Inspect the emitted code object's register,
  LDS and scratch usage after changing a tile or unroll factor. Compare
  adjacent tile sizes around each occupancy cliff and check for spills.
- **Ordering.** Match wait counters to outstanding VMEM and LDS operations and
  use a workgroup barrier for cross-wave exchange. Hand-written MFMA sequences
  need dependency issue spacing too. Use the repository's offline
  [gfx90a hazard audit](../../analysis/gfx90a_hazard_gate.py) as a review aid.
- **Replay.** Capture once. Overwrite the captured input allocation with X and
  X+delta before the two launches, then synchronize before each readback.
  Apply the judge's 5–10 s thermal-settle hook outside timing and record
  board temperature and clock before measuring.

[AMD MI210 specifications](https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html) ·
[AMD GCN ISA guide](https://rocm.blogs.amd.com/software-tools-optimization/amdgcn-isa/README.html)

## AMD EPYC 9655 · znver5 (Zen 5)

- **Execution.** Target native 512-bit AVX-512, with VNNI integer dot products
  and BF16 dot products into FP32. BIOS can select narrower AVX-512 execution.
  Inspect emitted code and measure throughput on the active configuration.
- **Caches.** Each core has 32 KiB L1I, 48 KiB L1D and 1 MiB private L2.
  Each CCD shares a 32 MiB L3. Size register and cache tiles for the active
  threads on one CCD and count packing buffers in the working set.
- **NUMA.** NPS4 gives four NUMA domains per socket when L3-as-NUMA is
  disabled, with memory interleaved across three DDR5 channels within each
  quadrant. Verify the actual topology. Pin workers and first-touch their
  partitions locally. Use cross-node interleaving deliberately for shared
  streaming data and record placement with results.
- **Tails and irregular access.** Gathers still pay for each distinct cache
  line and page. Compare packing or contiguous loads plus shuffles when reuse
  pays for the copy. Benchmark sparse masked stores and partial-line tails
  separately from full-width stores. Include odd sizes and unaligned strides
  in correctness checks.

[AMD EPYC 9005 tuning guide](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/58467_amd-epyc-9005-tg-bios-and-workload.pdf) ·
[AMD Zen 5 execution notes](https://www.amd.com/en/blogs/2025/leadership-hpc-performance-with-5th-generation-amd.html)
