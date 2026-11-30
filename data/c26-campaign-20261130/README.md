# C26 Campaign Verified Receipts (`2026-11-30`, Era `E22-cpu-membw-ddr5-5600-20261129`)

Durable evidence bundle for the `C26` unified candidate (`llama.cpp-experimental-c24-tier1-20261129`, final tip `ce91b69d29330832656eed11601d61fab54f571a` / `llama_version 10817`, 33 linear commits atop `C25` `e2248eb21`). Frozen production `v10` (`ffc1bac82`, `10303`), `whisper.cpp`, and `qwentts.cpp` remain untouched.

## Persisted Kernel Stores

- CPU store: `/mnt/raid0/llm/kernels/builds/cpu-20261130-ce91b69d2-c26` (`SHA256SUMS` OK, `verify_ggml_linkage.sh` PASS)
- GPU store: `/mnt/raid0/llm/kernels/builds/gpu-20261130-ce91b69d2-c26` (`SHA256SUMS` OK, `verify_ggml_linkage.sh` PASS; `resources.json` SHA-256 `5b35d6e2f62b2fee47580227cf5d5f8c8942fb568f89b126bc52c4cc502ec745`, `6,477/6,477` HIP kernels matched, `0` violations)

## Included Receipts

| File | Commit / Scope | Key Verified Outcome |
|---|---|---|
| `ds41f_np4_final_35h.json` | `59536262b` (`#35h-cpu`) | DS41F pure-CPU `np=4` 96T graph profile: `78.64 ms` wall (`62.87 ms` compute), `expert_mul_mat_id` `514.97 GB/s` wall (`96%` DDR5-5600), `FLASH_ATTN_EXT` `3.97 ms` (`GGML_FA_MQA512=1`), `dense_mul_mat` `287.60 GB/s` wall / `346.83 GB/s` compute |
| `c26_ds41f_post1129_recheck_59536262b.json` | `59536262b` (`POST1129-DS41-RECHECK`) | Pure-CPU DS41F `llama-server` HTTP (`--no-mmap`, `p=801`): 96T interleave `np=1/4/8/16` `20.23 / 46.37 / 45.76 / 80.31 steady` t/s; 48T half `np=1 13.61`, `np=4 29.48 t/s` |
| `c26_ds41f_post1129_recheck_59536262b_mmap.json` | `59536262b` (`POST1129-DS41-RECHECK`) | Pure-CPU DS41F `llama-server` HTTP (`mmap` 4-node 25%×4 after `--reclaim-stale-cache` + parallel warm, `p=801`, load `12.42 s`): 96T `np=1 20.98` (`vol_sw=0`), `np=4 46.85`, `np=8 48.00`, `np=16 84.30 t/s` steady (`vol_sw=2`) |
| `c26_ds41f_purecpu_np_bench.json` | `a1791d95b` (`POST1129-DS41-RECHECK` pre-`#35h-cpu` local vs interleave anchor) | 96T `--interleave=all` (`16.20 / 39.34 / 51.84`) vs `96T local` first-touch (`8.18 / 23.45 / 36.29`), proving 4-node interleave advantage on pure-CPU DS41F |
| `c26_iqk_vbmi_iq23_smoke_59536262b.json` | `e120912cc` + `59536262b` + `ce91b69d2` (`C26-IQK-VBMI-IQ23-SMOKE`) | `preflight_membw.sh` PASS (`q0=124.7`, `96T=527.4 GB/s`), `219/219 + 28/28` TBO PASS; `IQ3_S` `2.118x` 48T / `1.436x` 96T (`4B-IQ3_S` `+4.1%` tg128 / `+5.7%` pp512 48T → default ON in `ce91b69d2`); `IQ3_XXS` `1.85–1.90x` 48T / `1.38–1.54x` 96T (`Q38FN-GSQ-IQ3_XXS` `+1.5%` tg / `+3.3%` pp 48T); `IQ2_*` `1.18–1.39x` op (`2B-UD-IQ2_M` `+8.8–9.7%` pp) |
| `c26_splitk_det_poison_tamper_receipt.json` | `3e74a8ef1` + `50154e299` + `ce91b69d2` (`C26-SPLITK-DETERMINISTIC-PLAN-1`) | 4/4 deterministic split-K paths (`q8_skinny_det`, `q8_mf3_det`, `q8_mf6_det`, `q8_pc_det`): `10/10` bit-exact, `<2e-7` rel vs atomic, `0` bits diff under `0xa5` poison, `1/1` planted 1-bit tamper caught (`idx=0, xor=0x1`); `AUTOKERNEL_PROPERTY_SELF_TEST sensitivity=1.000 specificity=1.000`; `6,477/6,477` HIP kernels `0` violations |
| `c26_step37a_det_27b_champion_smoke.json` | `50154e299` (`SPEC-ID-NOISE-2`) | Canonical 27B `architect_critic` `4/4` cells `0/20` drift (`65.52 / 66.26 / 57.51 / 57.13 t/s`) |
| `c26_step35g_lid_recheck_q38fn.json` | `309a10f39` (`Q38FN` hybrid) | `Q38FN` half-GPU `62.68 t/s` `d1k` / `59.16 t/s` `d24k` (`78.7%` acc, `sha=d35818cb`) |
| `c26_step35g_lid_recheck_ds41f.json` | `309a10f39` (`DS41F` `n=1` hybrid) | `DS41F` solo `18.79 t/s`; `DSpark n_max=4` `25.62 d1k` / `23.31 d64k` (`70%` VRAM, `sha=50d5f682`) |
| `c26_ds41f_np4_bench_v3_kvu_p0.json` | `309a10f39` (`DS41F` `np=4` hybrid) | `DS41F np=4` `-ncmoe 36 --kv-unified --p-min 0.0`: `49.49 sum_slot` / `47.02 steady` / `46.68 wall agg` |
| `c26_ds41f_np4_bench_v6c_nc35_nozos_td4.json` | `a1791d95b` (`DS41F` `np=4` batched) | `DS41F np=4` batched `process()` + `dev_inject=1` + `-td 4`: `47.36 sum_slot` / `45.90 wall agg` (`4/4` coherent) |
| `elephant1_euler_sweep_summary.json` | `858ab4376` (`#40a` CPU routing) | `elephant-1 Q8_0` (`14:18:2:block:0.0:overwrite`): `81.85% known` (`+1.62 pp`), `81.95% fresh_known`, `ECE=0.0368`, `0 MiB` VRAM |
| `knowline4b_euler_sweep_summary.json` | `858ab4376` (`#40a` CPU routing) | `KnowLine-4B Q8_0` (`12:16:2:block:0.0:overwrite`): `55.15% pfc` (`+0.63 pp`), `56.20% pwu` (`+2.46 pp`), `79.30% tier_ablated`, `0 MiB` VRAM |

## Verification

```bash
cd /workspace/repos/epyc-inference-research
sha256sum -c data/c26-campaign-20261130/SHA256SUMS
```
