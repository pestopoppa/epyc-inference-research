# GFX90A tile map — TernaryNet/llama.cpp commit 4fa92f14 (ggml/src/ggml-cuda/), static audit only
Types: T3_7 (ternary 640-blk), P5_4 (quinary 640-blk), U27_1 (27-level, attn/shared); P5_0/2, T3_1/2/3, U81_1 siblings.
## Inventory (file: count of T3_7|P5_4|U27_1 refs)
- mmq.cu:14 (dispatch l.20-48; fused lo/hi T3_7+P5_4 expert path l.873-1036; l.274 640=5x128 units)
- mmq.cuh:18 (traits l.68-81, dp4a txs l.419-428, vec_dot l.643-699, load_tiles l.879-933, extern l.1858-1867)
- mmq-load-tiles.cuh:9; vecdotq.cuh:15 (VDR l.115-142; T3_7 dot l.906; P5_4 dot l.1317; U27_1 l.1003-1141)
- mmvq.cu:26; convert.cu:25 (dequant l.276,540-811); dequantize.cuh:3; getrows.cu:4; ggml-cuda.cu:7; common.cuh:16 (traits l.1187-1289)
- template-instances/mmq-instance-{t3_7,p5_4,u27_1}.cu + generate_cu_files.py (present)
- mmq-config-cdna.cuh (262 lines): T3_7/P5_4/U27_1 CASEs: 256 thr, 2 occ, tile 64, J=16/32/48/64 (l.4-92); MI210 covered
- Other configs also carry types: ampere(48), rdna2/3/3-5/4, gcn, pascal-dp4a/older; blackwell has none.
## Wavefront assumptions
- common.cuh:46 WARP_SIZE=32 logical; ggml_cuda_get_physical_warp_size() (l.427) gives 64 on AMD; shfl helpers default to it.
- Fork kernels reuse P5_2/T3_3 128-weight unit dot (kbx=unit, iqs=chunk 0..3); no fork-specific warpSize==32 literal found in type code.
- Risk: tile loaders assume WARP_SIZE-strided loops; verify under wave64 (256 thr = 4 waves).
## MMA / dp4a / MFMA
- Fork dots are dp4a-based (VDR defines, int8 lanes); all types declare MMQ_DP4A_TXS_Q8_0 / Q8_0 SRAM layout.
- CDNA configs flag (true,true)/(true,false): MFMA path gated by amd_mfma_available(cc) (mmq.cuh:200-220); MFMA path reuses Q8_0 int8 tiles, so no new MFMA kernel needed in principle.
- mmq.cu:524-528: CDNA3 avoids rocblas; CDNA2 (gfx90a) takes MFMA int8 path. mmq.cu:584: CDNA with ne11>=MMQ_DP4A_MAX_BATCH_SIZE avoids dp4a.
- Gap: no evidence of gfx90a-validated numerics; no test-backend-ops run done here (GPU forbidden).
## Effort estimate (MI210 gfx90a)
- Compile (GGML_HIP=ON, AMDGPU_TARGETS=gfx90a): 0.5 d, expect few fixes; 3 instance .cu files are heavy.
- Correctness vs CPU (test-backend-ops MUL_MAT/MUL_MAT_ID, T3_7/P5_4/U27_1): 1-2 d.
- Perf tune (tile/J/occupancy for 64 KB LDS): 2-4 d. Total ~4-7 d; GPU-only, outside this offline prep.
- Memory: 37.81 GB core + KV fits 64 GB.
