# S2 Phase-1 Cool-48T `v14.2.4` Assay Certification (2027-01-01)

- **Hardware:** AMD EPYC 9655, Cool-48T Nodes 2+3 (`taskset -c 48-95`, `numactl --cpunodebind=2,3 --interleave=2,3`), `HIP_VISIBLE_DEVICES=-1`, `Tctl` `60.25–68.0°C`.
- **Production untouched:** `/mnt/raid0/llm/kernels/production/` not modified.

## Verdict Table

| Candidate | SHA | Cool-48T Result | Fold Verdict |
|---|---|---|---|
| `v14.2.4-consolidated` vs `prod@05e7969ab` | `906330b238` | `Qwen4-Q4_K_M` `tg128` `46.53 -> 46.91 t/s` (`+0.82%`); `RMS_FIXED_ORDER=1` & `--kv-exact-tail 128` 100% SHA-256 bit-identical (`fac40407...`); `GDN_WY2=1` noise-flat (`KEEP_DEFAULT_OFF`) | **GO** (Base) |
| `CPU-NPS4-FUSED-REDUCE-AND-TUNDRA-LANE-1` | `3369e61dd` | `world=2`: `1.24x–1.86x` (`4K..4M`); `world=3/4`: `1.31x–3.73x` `<=256K` (`<1x` at `>=1M`); Tundra Q4_K `1.78x–2.57x`; `0 ULP` | **GO** (`<=256K` cutoff `w>=3`) |
| `CPU-MMID-INACTIVE-SKIP` (`#35105`) | `50fcbe15a5` | Masked IQK=ON `+3.6%..+4.8%`, `180/180` parity, `102/102` poison-NaN, `36/36` scratch; live unmasked `Q8_0` neutral | **GO** (default ON) |
| `CPU-MMID-COMPACT-WORKSTEAL-VNNI4` | `070b635577` | `CSR=1` (`#36437`): `+1.8%`, `-9.41 MB` (**GO**); `WORKSTEAL=1` (`#25048`): **`3.77x` slower** (**NO-GO**, keep OFF); `VNNI4=1` (`#36471`): `+5.4%` warm non-IQK + `-128` safe (**GO** opt-in OFF) | **PARTIAL GO** |
| `KRN-FROST-GFX90A-ZEN5` (CPU, MIT) | `fae9602ad8` | `M=16`: `404.57` (`FROST3`) / `448.17` (`FROST4`) Gweights/s, `max_abs=0`, `1,015,680` exact Q8 sums | **GO** |
| `KRN-AMD-MOE-OFFLOAD-FP16-CLAMP` (CPU, **Codex-only `MITNC-1.0`**) | `0b357fb2e5` | `K=7168`: `1.90M` (`IQ4_XS`) / `3.44M` (`Q4_K`) fused rows/s (`max_abs=0`); FP16 clamp `63,520` values `0` Inf/NaN | **GO** |
| `KV-LOFAR-ROPE-BANDDROP` (CPU+CLI) | `e5b6c2a31c` | Default-off `--rope-lofar-*`, `0.0` near distortion vs YaRN `4.155`, `8.57e-7` algebraic cal, `25.61%` (`13.17%` partial) `128K` KV savings | **GO** (default OFF) |
| `CPU-LEANNATIVE-NARROW-ACC-SCREEN-1` | `daae872e5e` | Regresses `-26%..-31%` at `K=2048/5120/7168` (`+10.8%` only at `K=256`). Caught **7 real `-128` raw incumbent sign-overflow mismatches** each in `IQ4_XS` (`7112`) & `Q8_0` (`224`) | **NO-GO** (stop cleanly; file Bucket-1 overflow note) |
| `SPEC-GGUFLASH-TAPEFOLD` (CPU) | `4555849303` | **`10.95x` faster rollback** (`289.1 -> 26.4 ms`), `0 ULP` (`204/204`), `-925.7 MiB` (`10.1x`), width `1..16` `0 ULP`, keyed RNG `240/240` | **GO** |
| `KV-HOST-LAYERMAJOR-COALESCE` (CPU) | `99f10a022a` | `36/48/64` regions `x 1..8192`: `0.001–24.93 ms`, `171/171`, `0` pin violations, `120/120` `memcmp==0`, `8/8` `<=64 MiB` splitter | **GO** |
| `KV-SPACED-CHECKPOINTS` (S1 `#36375`, CPU verify) | `6dbc39aede` | Cool-48T verified: `2/2` CTest PASS, `23,320/23,320` thinning checks | **GO** |
