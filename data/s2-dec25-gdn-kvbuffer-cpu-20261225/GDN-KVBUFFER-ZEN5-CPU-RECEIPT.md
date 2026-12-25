# GDN-KVBUFFER-VERIFY-AND-FOLD-1 — Zen 5 CPU `libllama` Engine & Microbench (`716d51607`)

- **Branch / Commit:** `s2-v14-gdn-kvbuffer-cpu-20261225@716d51607` (atop `eb237a79b`; `src/llama-gdn-kvbuffer.{h,cpp}`, runtime-dispatched AVX-512, default-OFF `LLAMA_GDN_KVBUFFER=0/1`, `LLAMA_GDN_KVBUFFER_M in {4,8,16,22,32}`)
- **Patch:** `gdn_kvbuffer_cpu_v14.patch`
- **Verification (`test-gdn-kvbuffer-cpu` + `test-recurrent-state-rollback` qwen35/nemotron-h, toggle 0 & 1: ALL PASS):**
  - 1,024-step parity across all `m`: worst output drift **`2.0e-8`**, `S` drift **`1.0e-7`** (same at Qwen `H_k=16, H_v=48, d=128`).
  - Exact rollback (`W=8`, every `j=0..8`): **`0.0`** err vs unspeculated prefix (`<= 6e-8` vs dense `S`).
  - Multi-seq isolation (`np=1, 4, 8`): `3,264` checks, **`0` bytes** leaked. Save/load bit-exact.
- **Zen 5 1T Microbench (`m=16`, cores `24-27`):**
  | `H_v` | `W` | Verify p50 / p99 (us) | Full Flush p99 (us) | State Memory / Slot / Layer | Reduction |
  |---:|---:|---:|---:|---:|---:|
  | 32 | 4 | 133 / 175 | 475 | 2.45 vs 10.0 MiB | **4.1x** |
  | 32 | 8 | 286 / 363 | 582 | 2.54 vs 18.0 MiB | **7.1x** |
  | 48 | 4 | 198 / 258 | 719 | 3.60 vs 15.0 MiB | **4.2x** |
  | 48 | 8 | 429 / 556 | 868 | 3.72 vs 27.0 MiB | **7.3x** |
- **Status:** Zen 5 CPU `libllama` engine & unit/rollback/isolation/save-load parity DONE; box stays `[ ]` OPEN for live graph-op integration & S1 MI210 HIP leg.
