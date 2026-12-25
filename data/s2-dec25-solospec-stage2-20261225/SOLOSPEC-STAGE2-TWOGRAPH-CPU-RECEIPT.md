# SOLOSPEC-LOCAL-PROTO-27B-1 — Stage-2 Two-Graph CPU Parity Receipt (2026-12-25)

- **Branch / Commit:** `s2-v14-solospec-proto-20261225@63bd5aa2e` (atop `b50185a54`; `+39/-3` LOC in `src/llama-context.{h,cpp}` + `tests/test-solospec-twograph-cpu.cpp`)
- **Patch:** `solospec_twograph_cpu_v14.patch`
- **Model + Adapter:** `Qwen3.8-27B-Q8_0.gguf` + `solospec_lora.gguf` (`r=128`, F16, converted from `nvidia/Qwen3.8-27B-SoloSpec` in Stage-1 `EIR@37716b8cb`)
- **Result (`test-solospec-twograph-cpu`, 4T cores `36-39`):**
  - `cycle 0`: verify `max_abs_err = 0` (draft LoRA active `|d - ref| = 3.39`)
  - `cycle 1`: verify `max_abs_err = 0` (draft LoRA active `|d - ref| = 1.76`)
  - **`PASS (worst max_abs_err = 0)`** — bit-exact lossless target verification!
  - `sched reserves`: `total = 2`, **`during cycle >= 1 = 0`** (2-slot OPT-146 graph cache: `hits = 2`, `misses = 3` -> zero re-reservation overhead toggling LoRA ON/OFF!)
- **Status:** Stage-2 CPU two-graph parity DONE; box remains `[ ]` OPEN for S1 MI210 27B SoloSpec vs incumbent DFlash2 acceptance/tok/s ABBA.
