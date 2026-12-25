# MOE-CACHE-HOST-SWIGLU-KLD-FIX-1 — C++ Backport & Graph-Order Unit Test (2026-12-25)

- **Branch / Commit:** `s2-v14-moe-cache-swiglu-fix-20261225@6952ec3d9` (atop `eb237a79b`; `+17` LOC + `tests/test-moe-cache-swiglu-order.cpp`)
- **Patch:** `moe_cache_host_swiglu_kld_fix_v14.patch`
- **Changes:** Backported `ggml_build_forward_order` (`ggml.h`/`ggml.c`) and ordered `get_experts(gate_exps)` then `get_experts(up_exps)` in `src/llama-moe-cache.cpp` (`build_lookup`) after `ggml_build_forward_expand(g.gf, slots)`. Standalone GPU MoE and S2 `cpu_ids` chains untouched.
- **Verification:**
  - `test-moe-cache-swiglu-order`: **PASS** (old interleaved `gate=1, up=3, glu=4` non-fusable -> fixed `gate=2, up=3, glu=4` consecutive, `ggml_can_fuse_ext` PASS for `{gate, GLU}` and `{up, GLU}`).
  - S1 `test_moe_cache_swiglu_kld.py`: **15/15 PASS**.
- **Status:** Ready for S1 MI210 paired KLD gate (`<= 1e-4`, 100% top-token parity) to close `[x]`.
