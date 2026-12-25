"""Reviewed site paths, artifact digests, and dispatch census for GPU discovery."""

import os
from pathlib import Path
from types import MappingProxyType

from . import gpu_source_evidence as evidence


_STATIC_IDS = MappingProxyType({
    "environment_profile": "sealed-codex",
    "source_builder": "gpu-source-v1",
    "evidence_plan": "reviewed-gpu-source-evidence-v1",
    "runner_args": "qwen05b-tg128",
    "experiment_template_registry": "gpu-source-templates-v2",
    "inference_window_lease": "mi210-window-v1",
    "production_snapshot": "llama-v9-artifacts",
})
_LOAD_PROFILE_ID = "mi210-qwen05b-tg128-fallback-only-v1"
_FALLBACK_ONLY_HEADROOM_SENTINEL = 1 << 60
_ROCPROF_V3_SDK = Path("/mnt/raid0/llm/tools/rocprofiler-sdk-6.2.0-66/opt/rocm-6.2.0")
_ROCPROF_V3 = _ROCPROF_V3_SDK / "bin/rocprofv3"
_ROCPROF_V3_SHA256 = "c753449eb635ecb4d8be794e8b66439b200b252c157555920d260df5cbac767a"
_ROCPROF_V3_PACKAGE = Path(
    "/mnt/raid0/llm/tools/rocprofiler-sdk-6.2.0-66/"
    "rocprofiler-sdk_0.4.0-66~20.04_amd64.deb")
_ROCPROF_V3_PACKAGE_SHA256 = "e22b4f30a45c18b9e90fe1abd032c102e1c706d119084d1ca8a48bcd5a1f7baa"
_ROCPROF_V3_PYTHON = evidence.ROCPROF_V3_PYTHON
_ROCPROF_V3_PYTHON_SHA256 = "dc9c6efba6e3583b8a2570140928b5278d8d39858dfcfe3792ca39daba7e045f"
_ROCPROF_V3_SDK_LIB = _ROCPROF_V3_SDK / "lib/librocprofiler-sdk.so.0.4.0"
_ROCPROF_V3_SDK_LIB_SHA256 = "44d8548b9e31c7ab4ecad3023878d9b9d8bcf62b69350ba3837c01270d45639c"
_ROCPROF_V3_TOOL_LIB = (
    _ROCPROF_V3_SDK / "lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.0.4.0")
_ROCPROF_V3_TOOL_LIB_SHA256 = "5da10b776a105ab4dc013d5bbee606dd74855494224d4448c77e37dbcaa72670"
_ROCPROF_V3_OLD_LIB = Path(
    "/mnt/raid0/llm/tools/rocm-profilers-6.2/opt/rocm-6.2.0/lib")
_ROCPROF_V3_AQL_LIB = _ROCPROF_V3_OLD_LIB / "libhsa-amd-aqlprofile64.so.1.0.60200"
_ROCPROF_V3_AQL_LIB_SHA256 = "2b984d7f29b4477a80a056e4e343815592c4fa4b23623b8bd406ea04ae6797ed"
_ROCPROF_V3_PCI_LIB_DIR = Path(
    "/mnt/raid0/llm/tools/rocm-profilers-6.2/usr/lib/x86_64-linux-gnu")
_ROCPROF_V3_PCI_LIB = _ROCPROF_V3_PCI_LIB_DIR / "libpciaccess.so.0.11.1"
_ROCPROF_V3_PCI_LIB_SHA256 = "9b83c428c743cd3ce54a03d5eb6bc8879d272c2cee51e0b7094364ac8d8f7c8a"
_ROCPROF_V3_HSA_LIB = Path("/opt/rocm/lib/libhsa-runtime64.so.1.14.60200")
_ROCPROF_V3_HSA_LIB_SHA256 = "013887a0ee59a2a088c2b95875cae3f48d2d661b4a6badcaa0541f116619c068"
_ROCPROF_V3_REGISTER_LIB = Path("/opt/rocm/lib/librocprofiler-register.so.0.4.0")
_ROCPROF_V3_REGISTER_LIB_SHA256 = "4f095b333e6f4cb123f4ba2f59850304f51387a254acba89d457a6ff6a76dfc4"
_CORRECTNESS_SUITE_SEED = 2026081301
# C10 (2026-11-10): the instrument checkout must have the champion's tree CHECKED
# OUT, because the C6 harness compiles against its working-tree public headers and
# refuses when they differ from the instrument commit. The shared
# `llama.cpp-experimental` checkout sits on a v9 branch with local edits, so the
# instrument reads the clean detached C10 worktree (same repository, so
# `refs/heads/<_INSTRUMENT_BRANCH>` still resolves). It is a protected root: builds
# never write into it.
# C14 (2026-11-19): clean detached C14 worktree of the same repository.
_INSTRUMENT_PATH = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
# CH-3 (2026-08-27): the measurement instrument IS the champion.
#
# AutoKernel screens a candidate against this tree, so pointing it at the
# champion branch is what makes gains COMPOUND: each experiment must beat the
# accumulated state rather than re-deriving a delta against frozen production
# forever. No controller change was needed -- the anchor arm has always been
# built from the instrument, and _verify_instrument only requires the branch to
# be a descendant of the frozen production head (which the champion is, by
# construction, since Champion0 = production).
#
# Production remains the PROMOTION reference: a composed champion still has to
# earn its own T0/T1/T2 against the sealed production anchor before it means
# anything, which is the drift catcher for a chain of small unreplicated wins.
# RESEEDED 2026-09-22 at the v10 freeze. The branch above was promoted WHOLESALE
# into `production-consolidated-v10`, so the champion was re-cut from the new
# production tip and the retired name kept as the tag
# `retired/ak-champion-llama-cpp-0db32c06e3e5`.
#
# These two move TOGETHER and cannot be split: `_instrument_review_receipt`
# requires `refs/heads/<branch>` to resolve to exactly `_INSTRUMENT_COMMIT`, and
# the new branch is at `ffc1bac82`, not `270b48ed6`.
#
# The consequence to understand before reading further: the instrument IS
# production for this cycle, so the reviewed delta below is EMPTY. That is
# correct, and it is the whole point of the reset -- the champion's standing
# versus production is zero by construction until the first keep of the new
# cycle. See `_INSTRUMENT_DIFF_SHA256`.
_INSTRUMENT_BRANCH = "experimental/s1-postv11-gpu-20261203"
# REPINNED 2026-11-10 to champion C10 (operator decision: GPU discovery binds to
# the CHAMPION, not production). C10 = `7f1bd044b`, the C9 tip folded with its
# admitted keeps; it descends from production v10 `ffc1bac82`. Every constant
# below that was "EMPTY because instrument == production" is re-derived from the
# real v10..C10 delta, and the reviewed-target identity check now compares the
# instrument's bytes with THESE champion pins (production is recorded, not required
# to match).
# REPINNED 2026-11-19 to champion C14 `eee3da838` (operator 2026-11-10: GPU discovery binds to
# the CHAMPION; the champion branch advanced C10 -> C14 and rejected every C10 bundle).
# Delta `git diff --binary ffc1bac82..eee3da838`: 283 paths.
_INSTRUMENT_COMMIT = "076cfb5013ad6f948c9d2c2029a7618de44c5d55"

#: CH-2 champion seeding: the ratified production `llama-server` digests, per backend,
#: copied from the single source of truth `scripts/session/verify_llama_cpp.sh`
#: (EXPECTED_CPU_SERVER_SHA256 / EXPECTED_HIP_SERVER_SHA256). `champion_seed` refuses to
#: seed when a measured binary does not match, because anchoring Champion0 on an
#: unratified build would silently re-anchor every later comparison. Keys are the
#: `schemas.SOURCE_TREE_BY_BACKEND` backend names for llama.cpp.
_RATIFIED_PRODUCTION_SERVER_SHA256 = MappingProxyType({
    "llama_cpu": "8ebb1355593121a231735d7b58ad076f4539d2c5e3847fa09d2922fa8a980499",
    "llama_gpu": "21cfb750dc0ba4b3add0674fcb9dd061d77b3604ebf8e1d063ba0e2c51902feb",
})
# EMPTY DIFF, 2026-09-22. `sha256("")` -- `git diff --binary <prod>..<instrument>`
# produces no bytes because the instrument commit IS the production commit after
# the wholesale v10 promotion. Not a placeholder and not a disabled check: it is
# the exact digest `_instrument_review_receipt` will compute, and it will start
# differing again the moment the champion takes its first keep, at which point
# this constant and `_INSTRUMENT_DIFF_PATHS` are re-derived from the new tip.
# (Was `d17c66f6e...`, the v9-champion delta.)
# C10 (2026-11-10): `git diff --binary ffc1bac82..7f1bd044b`, 279 paths.
_INSTRUMENT_DIFF_SHA256 = (
    "b490951404dc72fbcde07dc075e4b236902f901decd94aa39f9b57c0cd455be5")  # v11 32a68f07a..S1 076cfb501
# REPINNED to v10's blob. This is the ONE reviewed blob whose bytes actually
# moved across the promotion (llama-bench.cpp, its README and the ready-continue
# contract are byte-identical at v10, so their constants below are unchanged):
# v10 carries upstream's new `test-backend-ops` cases for GGML_OP_MEAN_D1 and
# GGML_OP_MOE_TOPK_NORM. Was `7571a536b...` at the v9-era champion.
_INSTRUMENT_TEST_SOURCE_SHA256 = (
    "3d6cf125e8f2b5cb760ad58541f47fee1f543762dffc74fa66656e38a1a84801")  # promoted v11 32a68f07a blob, untouched by S1 076cfb501
_READY_CONTINUE_CONTRACT_SHA256 = "1411f5e81c1b0b3db6952523922c672d88a78aaff5945865c9ccc2b4fc5fd99f"
# CHANGED by the champion: MoE-Spec adds an 8-line env-var fallback so
# llama-bench (which has its own arg parser) can read --moe-spec-budget.
# The flag DEFAULTS TO 0 and is inert unless a role selects it. The
# correctness oracle test-backend-ops.cpp is UNCHANGED, which is the blob
# that matters for verdicts.
_INSTRUMENT_BENCH_SOURCE_SHA256 = "0c037dcc14d4ad44c4aa7c8a77173df441a9a269245c092824f1e39cd7483779"  # C10
_INSTRUMENT_BENCH_README_SHA256 = "6429015fe5025d35b65e6271520ea668267910f82922e618b27b80c909cec33f"
# EMPTY, 2026-09-22, for the same reason as `_INSTRUMENT_DIFF_SHA256`: the
# instrument commit IS the production commit, so `git diff --name-only` between
# them names nothing. `_instrument_review_receipt` compares the OBSERVED path set
# against this one for equality, so an empty set here is an assertion ("the
# champion changes nothing yet"), not an absent check. The v9-era set -- the iqk
# sources, test-backend-ops, llama-bench, plus admitted members MoE-Spec
# c7c37a0d9 and DFlash2 2046c64e9 -- is in git history at the commit that
# retired it; it is all inside v10 now.
# C10 (2026-11-10): the v10..C10 path set is 279 names, so it is pinned as a
# digest -- sha256 of the sorted UTF-8 names joined by NUL -- plus its count;
# the receipt still records the full observed list.
# 2026-12-03: base is promoted v11 32a68f07a (FROZEN_PRODUCTION_HEAD), NOT v10 ffc1bac82;
# delta 32a68f07a..076cfb501 is the audited S1 wave: 16 paths.
_INSTRUMENT_DIFF_PATH_COUNT = 16  # v11 32a68f07a..S1 076cfb501
_INSTRUMENT_DIFF_PATHS_SHA256 = (
    "3bd4918f7c73744ac153987054fd0fc95a7808eaca93ec29f00dcb5e47f154e5")  # v11..076cfb501


# REPINNED to v10, 2026-09-22, read-only from `ffc1bac82`. Six of the ten blobs
# moved with the promotion (fattn.cu, mmvq.cu, rope.cu, norm.cu, quantize.cu,
# vecdotq.cuh); fattn-common.cuh, fattn-tile.cu, fattn-tile.cuh and set-rows.cu
# are byte-identical across it.
#
# WHAT THIS CHECK IS: `_reviewed_actor_source` materialises each file FROM the
# instrument commit and refuses if it does not hash to the value here, so this
# manifest is a CONSISTENCY pin between the planner's reviewed-source package and
# the instrument it is generated against. Leaving v9 digests beside a v10
# instrument does not preserve a review — it asserts an equality that is false and
# hard-fails every deployment. Repinning restores the invariant the check exists
# for.
#
# WHAT IT IS NOT: a statement that anyone has READ the six files at v10. The FILE
# SET is unchanged and still the reviewed target set; the CONTENT of six of them
# advanced with the promotion. If the reviewed-source package is meant to carry a
# human reading of these bytes, that reading is outstanding and is tracked
# separately — it is not something a digest can record.
# REPINNED to C14 `eee3da838`, 2026-11-19 (fattn.cu, fattn-common.cuh and fattn-tile.cuh moved C10 -> C14;
# the other seven are byte-identical to C10). Earlier, C10 `7f1bd044b`, 2026-11-10: fattn.cu, fattn-common.cuh,
# fattn-tile.cuh, mmvq.cu, quantize.cu and vecdotq.cuh moved v10 -> C10; the other
# four are byte-identical to v10. Same caveat as above: a consistency pin, not a reading.
_TARGET_SOURCE_SHA256 = MappingProxyType({
    "ggml/src/ggml-cuda/fattn.cu": "3c403c9bcb77a227aa6a8dc157a3b02c8347fff53e77e957fe2a6600728f8d78",
    "ggml/src/ggml-cuda/fattn-common.cuh": "c859ccd98aa3a445a9294dea6b60eca3b08de3db6e6c87a0de98d538919c2a96",
    "ggml/src/ggml-cuda/fattn-tile.cu": "842288ef69eef396ab52e7510c77d748ec4e0ed62e3b91225ecf478c6a75ba0c",
    "ggml/src/ggml-cuda/fattn-tile.cuh": "f3596d8e8cc52c46e8dccd02906ae6d7312fe6fba73b44117338cb0f9af8f022",
    "ggml/src/ggml-cuda/mmvq.cu": "8b00ed8b00cd7daf9153a99399e0905a12adbc57e4e62e1bb72355177f31504f",
    "ggml/src/ggml-cuda/rope.cu": "075c85368b4b19537571df4a2a53374c83f7cacb32e2e856ecd934e894c3c771",
    "ggml/src/ggml-cuda/norm.cu": "7e83e94417f14bf3064af39675274432aa45ae4f0012135b685c93d50459bf35",
    "ggml/src/ggml-cuda/quantize.cu": "7eba1ab7d0263233ef28c4a1e57d86459e10cb852bccbd0409f60158630a5c9b",
    "ggml/src/ggml-cuda/set-rows.cu": "a8a04c15241d74357c0865b4640b6ddf1c2ae72d1df7042433376d4fb7e9762e",
    "ggml/src/ggml-cuda/vecdotq.cuh": "0889ba0cf1c877dd106c963c7401a461e510580874c1d798a8d2c74a3d86f3c1",
})
_SAFE_ACTOR_ENVIRONMENT = MappingProxyType({
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/home/node",
    "CODEX_HOME": "/home/node/.codex",
    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
})
_SAFE_CRITIC_ENVIRONMENT = MappingProxyType({
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
})
# The screening workload. It must dispatch the kernels PRODUCTION dispatches:
# `workload_contract.verify_workload` censuses the tensor table on every
# `DiscoveryDeployment.revalidate()` and refuses anything that does not.
#
# SUPERSEDED 2026-08-28 -- Qwen2.5-Coder-0.5B-Q4_K_M.gguf. Despite the filename it is
# 132x Q5_0 and 12x Q4_K: n_embd=896 is not divisible by the 256-element K-quant
# superblock, so llama.cpp fell back silently and every screen for a month measured
# `mul_mat_vec_q<Q5_0>` -- a path production never dispatches. CH-6 measured the
# consequence: MMQ_MFMA OFF-vs-ON is +23.09% there and +0.50% on Qwen3.8-27B.
#
# Replacement census, read from the GGUF rather than the name: n_embd=1536
# (divisible), Q4_K x169, Q6_K x29 -- production's actual dispatch path, at ~1 GB.
# The model-root reorg moved the GGUF under its publisher directory (p7_3a missing_pinned_model).
_SITE_MODEL = Path(
    "/mnt/raid0/llm/models/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/"
    "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf")
_PROFILE_TRACE_RECEIPT = Path(
    "/mnt/raid0/llm/autokernel/screens/ak-gpu-qwen05b-tg128-rocprof-attribution-20260813/receipt.json")
_PROFILE_TRACE_RECEIPT_SHA256 = "20742be4a69abf5bb70c228660ff0629bf416ed4452c4f69b9765ef74a933cd8"
_PROFILE_TRACE_CSV = Path(
    "/mnt/raid0/llm/autokernel/screens/ak-gpu-qwen05b-tg128-rocprof-attribution-20260813/timestamps.csv")
_PROFILE_TRACE_CSV_SHA256 = "a11bc20a03dfd5ca157990c1766ebbb5edb70a5c036d73d85d806e4f39a222a8"
# REPINNED 2026-11-10 to the C10 champion decode trace (C6-C10-REPIN): row
# c10-c6-dispatch-reprofile-20261110-r2, same v13 anchor recipe (rocprofv3
# --kernel-trace, Qwen2.5-Coder-0.5B Q4_K_M tg128, -fa on, graphs off), store
# gpu-20261109-7f1bd044b-c10fold. The v13 2026-08-19 trace had drifted from v10
# itself: v10 already dispatches flash_attn_ext_vec (not flash_attn_tile) at decode,
# the 8-argument mul_mat_vec_q<> signature, Q8_0 at grid 16384/19447808 wg 512,
# rope_neox wg 256, rms_norm_f32<256, true, false, false> and quantize_q8_1_1d wg 64.
# RE-PINNED 2026-11-19 to the C14 eee3da838 decode trace (row ak-c14-c6-dispatch-reprofile-20261119-r2):
# every anchor tuple (calls, grid, workgroup, LDS) and the 60,054 row count and the agent CSV are
# byte-identical to C10; only the trace sha changed. C14 FLASH_ATTN_EXT corpus is 3339 supported cases.
# C10 additionally splits quantize_q8_1_1d into <false>/<true> instantiations.
_PROFILE_V3_TRACE_CSV = Path(
    "/mnt/raid0/llm/autokernel/diagnostics/"
    "c14-rocprofv3-anchor-tg128-20261119/raw/c14_kernel_trace.csv")
_PROFILE_V3_TRACE_CSV_SHA256 = "a93823a001595526f4d4bc130ea0d6f44d2afc09751d0a64424d4be9e866d32e"
_PROFILE_V3_TRACE_ROWS = 60_054
_PROFILE_V3_AGENT_CSV = _PROFILE_V3_TRACE_CSV.with_name("c14_agent_info.csv")
_PROFILE_V3_AGENT_CSV_SHA256 = "c0ab0a4b292919218f8d748024af16fc8edebf3879b51c52f4740913c50a786b"
# Re-sealed 2026-11-07 after review of f8167767a (MI210-port DNR + H4/H9 evidence) and
# a4e2201bf (isa_schedule validation only; existing fingerprints recomputed identical).
# Review: scripts/kernel_rnd/autokernel/evidence/portfolio-reseal-20261107-REVIEW.md
_PORTFOLIO_SEMANTIC_SHA256 = "936ae176e3a43597046a472bced3c8efec9943472bd064f00ec456bb080f36f2"
_PORTFOLIO_FILE_SHA256 = "13c560267ae1b67519e06657cc64770221a19cfd4f87aeebf2b76913d2c64556"
_PORTFOLIO_CONTRACT_SHA256 = "96f207733e5fc27a722763cf1b3c542f327eb70d41e04b9948aaec086b3facd4"
_SITE_WINDOW_LOCK = Path("/mnt/raid0/llm/tmp/model-call.lock")
_SITE_ACTOR_WRAPPER = Path(
    "/usr/local/share/npm-global/lib/node_modules/@openai/codex/bin/codex.js")
# The Claude critic wrapper must be an absolute NON-SYMLINK path (the critic
# actor refuses a symlink), so resolve the stable launcher to its current
# versioned target instead of a version literal.  The checked-in 2.1.231 pin
# was orphaned when Claude auto-updated (2.1.238/240/241 installed, 2.1.231
# gone), which made `initialize_static_deployment_bundle` — and therefore every
# new deployment — fail with FileNotFoundError.  Resolving the launcher tracks
# whatever version is installed at bundle-initialization time.
# The user-local install when present, else the container npm global (as loop/actors.py CLAUDE):
# a hardcoded local path made the factory refuse in a container without it.
_SITE_CRITIC_LOCAL = Path("/home/node/.local/bin/claude")
_SITE_CLAUDE_AUTH_ROOT = Path("/home/node/.claude")

_CROSS_PROFILER_PROJECTION_SHA256 = "8bf84656cd12eecf8e9881fd0f2b6f9f8da7e4485a0a668dcb08065e930fbc54"


def _resolve_site_critic_wrapper() -> Path:
    launcher = (_SITE_CRITIC_LOCAL if os.access(_SITE_CRITIC_LOCAL, os.X_OK)
                else Path("/usr/local/share/npm-global/bin/claude"))
    return launcher.resolve()


def _dispatch_census():
    """Build fresh dispatch rows and template semantics for each registry."""
    # C10 decode trace (C6-C10-REPIN 2026-11-10); rows are
    # (pattern, calls, grid threads, workgroup threads, LDS rounded up to 512 B).
    def mmvq_pattern(type_id, flags):
        return (rf"^void mul_mat_vec_q<\(ggml_type\){type_id}, 1, {flags}>\(.*\)$")
    mmvq_anchor = (
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 6063, 57344, 128, 1024),
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 4644, 8192, 128, 1024),
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 3096, 311296, 128, 1024),
        (mmvq_pattern(6, "false, true, 0, false, false, false"), 129, 57344, 128, 512),
        (mmvq_pattern(12, "true, false, 0, false, true, false"), 1548, 114688, 128, 512),
        (mmvq_pattern(14, "true, false, 0, false, false, false"), 1548, 114688, 128, 512),
        (mmvq_pattern(8, "true, true, 0, false, false, true"), 1548, 16384, 512, 14336),
        (mmvq_pattern(8, "false, true, 0, false, false, true"), 129, 19447808, 512, 7168),
    )
    # Decode FA on v10 and C10 runs the VEC kernel; flash_attn_tile is not
    # dispatched by the tg128 workload at all (see _PROFILE_V3_TRACE_CSV note).
    fattn_tile_anchor = ((
        r"^void flash_attn_ext_vec<64, 1, \(ggml_type\)1, \(ggml_type\)1, false, false>\(.*\)$",
        3096, 7168, 128, 2560),)
    fattn_common_anchor = (*fattn_tile_anchor, (
        r"^void flash_attn_combine_results<64>\(.*\)$",
        3096, 896, 64, 512))
    quantize_anchor = (
        (r"^void quantize_q8_1_1d<false>\(.*\)$", 15609, 1024, 64, 0),
        (r"^void quantize_q8_1_1d<false>\(.*\)$", 1548, 5120, 64, 0),
        (r"^void quantize_q8_1_1d<true>\(.*\)$", 1548, 5120, 64, 0),
    )
    rope_anchor = (
        (r"^void rope_neox<true, false, float, __half>\(.*\)$",
         3096, 256, 256, 0),
        (r"^void rope_neox<true, false, float, float>\(.*\)$",
         3096, 1024, 256, 0),
    )
    norm_anchor = ((
        r"^void rms_norm_f32<256, true, false, false>\(.*\)$",
        6321, 256, 256, 512),)
    set_rows_anchor = ((
        r"^void k_set_rows<float, long, __half>\(.*\)$",
        3096, 256, 256, 0),)
    gqa7_candidate_variants = {
        "gqa7_bulk_pairs": {
            "kernel_name": "void flash_attn_tile<64, 64, 1, 2, false>",
            "calls": 3096, "grid": 3072, "workgroup": 64,
            "lds_bytes": 5120, "gqa_ratio": 7, "head_size": 64,
            "ncols2": 2,
        },
        "gqa7_scalar_tail": {
            "kernel_name": "void flash_attn_tile<64, 64, 2, 1, false>",
            "calls": 3096, "grid": 1024, "workgroup": 64,
            "lds_bytes": 5120, "gqa_ratio": 7, "head_size": 64,
            "ncols2": 1,
        },
    }
    gqa7_correctness_cases = [
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 128,
         "mask": False, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=128,nb=1,mask=0,"},
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 512,
         "mask": True, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=512,nb=1,mask=1,"},
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 2048,
         "mask": True, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=2048,nb=1,mask=1,"},
    ]
    families = (
        {"id": "cuda-fattn-v2", "path": "ggml/src/ggml-cuda/fattn.cu",
         "primary": "ggml_cuda_get_best_fattn_kernel",
         "symbols": ("ggml_cuda_get_best_fattn_kernel", "ggml_cuda_flash_attn_ext",
            "ggml_cuda_flash_attn_ext_vec", "ggml_cuda_flash_attn_ext_mma_f16",
            "ggml_cuda_flash_attn_ext_supported", "ggml_cuda_flash_attn_ext_get_alloc_size"),
         "markers": ("flash_attn_tile<", "flash_attn_vec<", "flash_attn_ext_vec<",
                     "flash_attn_combine_results<"),
         "op": "FLASH_ATTN_EXT", "cases": 3339, "anchor": fattn_tile_anchor,
         "replays": ({"trace": "VEC selector", "symbol": "ggml_cuda_get_best_fattn_kernel"},)},
        {"id": "cuda-fattn-tile-v1", "path": "ggml/src/ggml-cuda/fattn-tile.cuh",
         "primary": "ggml_cuda_fattn_tile_get_config_amd",
         "symbols": ("ggml_cuda_fattn_tile_get_config_amd", "ggml_cuda_fattn_tile_get_config_amd_rdna",
            "ggml_cuda_fattn_tile_get_config", "ggml_cuda_fattn_tile_get_nthreads",
            "ggml_cuda_fattn_tile_get_occupancy", "ggml_cuda_fattn_tile_get_nbatch_fa",
            "ggml_cuda_fattn_tile_get_nbatch_K", "flash_attn_tile_load_tile",
            "flash_attn_tile_iter_KQ", "flash_attn_tile_iter", "flash_attn_tile",
            "launch_fattn_tile_switch_ncols1", "launch_fattn_tile_switch_ncols2",
            "ggml_cuda_flash_attn_ext_tile_case", "ggml_cuda_flash_attn_ext_tile"),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<"), "op": "FLASH_ATTN_EXT", "cases": 3339,
         "anchor": fattn_tile_anchor,
         "replays": ({"trace": "D64 Q1 TILE geometry", "symbol": "ggml_cuda_fattn_tile_get_config_amd"},)},
        {"id": "cuda-fattn-tile-entry-v1", "path": "ggml/src/ggml-cuda/fattn-tile.cu",
         "primary": "ggml_cuda_flash_attn_ext_tile", "symbols": ("ggml_cuda_flash_attn_ext_tile",),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<"), "op": "FLASH_ATTN_EXT", "cases": 3339,
         "anchor": fattn_tile_anchor, "replays": ()},
        {"id": "cuda-fattn-common-v1", "path": "ggml/src/ggml-cuda/fattn-common.cuh",
         "primary": "launch_fattn",
         "symbols": ("ggml_cuda_flash_attn_ext_get_f16_extra_data", "vec_dot_fattn_vec_KQ_f16",
            "vec_dot_fattn_vec_KQ_bf16", "vec_dot_fattn_vec_KQ_q4_0", "vec_dot_fattn_vec_KQ_q4_1",
            "vec_dot_fattn_vec_KQ_q5_0", "vec_dot_fattn_vec_KQ_q5_1", "vec_dot_fattn_vec_KQ_q8_0",
            "quantize_q8_1_to_shared", "dequantize_V_f16", "dequantize_V_bf16", "dequantize_V_q4_0",
            "dequantize_V_q4_1", "dequantize_V_q5_0", "dequantize_V_q5_1", "dequantize_V_q8_0",
            "flash_attn_mask_to_KV_max", "flash_attn_stream_k_fixup_uniform",
            "flash_attn_stream_k_fixup_general", "flash_attn_combine_results", "launch_fattn"),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<", "flash_attn_combine_results<"),
         "op": "FLASH_ATTN_EXT", "cases": 3339, "anchor": fattn_common_anchor, "replays": ()},
        {"id": "cuda-mmvq-v2", "path": "ggml/src/ggml-cuda/mmvq.cu",
         "primary": "ggml_cuda_op_mul_mat_vec_q",
         "symbols": ("ggml_cuda_op_mul_mat_vec_q", "ggml_cuda_mul_mat_vec_q",
            "mul_mat_vec_q_switch_type", "mul_mat_vec_q_switch_ncols_dst",
            "mul_mat_vec_q_moe_launch", "mul_mat_vec_q_switch_fusion",
            "mul_mat_vec_q8_0_prefetch_launch"),
         "markers": ("mul_mat_vec_q<",), "op": "MUL_MAT", "cases": 1699,
         "anchor": mmvq_anchor,
         "replays": tuple({"trace": f"{q} exact dispatch", "symbol": "mul_mat_vec_q_switch_type"}
                          for q in ("Q4_K", "Q5_0", "Q6_K"))},
        {"id": "cuda-vecdotq-v1", "path": "ggml/src/ggml-cuda/vecdotq.cuh",
         "primary": "vec_dot_q5_0_q8_1",
         "symbols": ("get_int_b1", "get_int_b2", "get_int_b4", "get_int_from_table_16", "unpack_ksigns",
            "vec_dot_q4_0_q8_1_impl", "vec_dot_q4_1_q8_1_impl", "vec_dot_q5_0_q8_1_impl",
            "vec_dot_q5_1_q8_1_impl", "vec_dot_q8_0_q8_1_impl", "vec_dot_q8_1_q8_1_impl",
            "vec_dot_q8_0_16_q8_1_impl", "vec_dot_mxfp4_q8_1", "vec_dot_nvfp4_q8_1",
            "vec_dot_q2_K_q8_1_impl_mmvq", "vec_dot_q2_K_q8_1_impl_mmq",
            "vec_dot_q3_K_q8_1_impl_mmvq", "vec_dot_q3_K_q8_1_impl_mmq",
            "vec_dot_q4_K_q8_1_impl_vmmq", "vec_dot_q4_K_q8_1_impl_mmq",
            "vec_dot_q5_K_q8_1_impl_vmmq", "vec_dot_q5_K_q8_1_impl_mmq",
            "vec_dot_q6_K_q8_1_impl_mmvq", "vec_dot_q6_K_q8_1_impl_mmq",
            "vec_dot_q1_0_q8_1", "vec_dot_q4_0_q8_1", "vec_dot_q4_1_q8_1",
            "vec_dot_q5_0_q8_1", "vec_dot_q5_1_q8_1", "vec_dot_q8_0_q8_1",
            "vec_dot_q2_K_q8_1", "vec_dot_q3_K_q8_1", "vec_dot_q4_K_q8_1",
            "vec_dot_q5_K_q8_1", "vec_dot_q6_K_q8_1", "vec_dot_iq2_xxs_q8_1",
            "vec_dot_iq2_xs_q8_1", "vec_dot_iq2_s_q8_1", "vec_dot_iq3_xxs_q8_1",
            "vec_dot_iq3_s_q8_1", "vec_dot_iq1_s_q8_1", "vec_dot_iq1_m_q8_1",
            "vec_dot_iq4_nl_q8_1", "vec_dot_iq4_xs_q8_1"),
         "markers": ("mul_mat_vec_q<",), "op": "MUL_MAT", "cases": 1699,
         "anchor": mmvq_anchor, "replays": (),
         "planner_target_exclusions": ({
             "kernel_pattern": mmvq_anchor[3][0], "calls": 129,
             "grid": 57344, "workgroup": 128, "lds_bytes": 512,
             "reason": "Q5 false/true tail is not the reviewed true/true dequant route"},)},
        {"id": "cuda-quantize-q8-v1", "path": "ggml/src/ggml-cuda/quantize.cu",
         "primary": "quantize_q8_1",
         "symbols": ("quantize_q8_1", "quantize_q8_1_1d", "quantize_mmq_nvfp4", "quantize_mmq_mxfp4",
            "quantize_mmq_q8_1", "quantize_row_q8_1_cuda", "quantize_mmq_q8_1_cuda",
            "quantize_scatter_mmq_q8_1_cuda", "quantize_scatter_mmq_fp4_cuda",
            "quantize_mmq_fp4_cuda"),
         "markers": ("quantize_q8_1",), "op": "MUL_MAT", "cases": 1699,
         "anchor": quantize_anchor,
         "replays": ({"trace": "Q8_1 block128 nonreplication", "symbol": "quantize_q8_1"},)},
        {"id": "cuda-rope-v2", "path": "ggml/src/ggml-cuda/rope.cu",
         "primary": "ggml_cuda_op_rope_impl",
         "symbols": ("ggml_cuda_op_rope_impl", "ggml_cuda_op_rope", "ggml_cuda_op_rope_back",
            "ggml_cuda_op_rope_fused", "rope_norm", "rope_neox", "rope_multi", "rope_vision",
            "rope_norm_cuda", "rope_neox_cuda", "rope_multi_cuda", "rope_vision_cuda"),
         "markers": ("rope_neox<",), "op": "ROPE", "cases": 428,
         "anchor": rope_anchor, "replays": ({"trace": "RoPE64 top-K", "symbol": "ggml_cuda_op_rope_impl"},)},
        {"id": "cuda-norm-v2", "path": "ggml/src/ggml-cuda/norm.cu",
         "primary": "ggml_cuda_op_rms_norm",
         "symbols": ("ggml_cuda_op_norm", "ggml_cuda_op_group_norm", "ggml_cuda_op_rms_norm",
            "ggml_cuda_op_rms_norm_fused", "ggml_cuda_op_rms_norm_fused_add",
            "ggml_cuda_op_rms_norm_back", "ggml_cuda_op_l2_norm", "norm_f32", "group_norm_f32",
            "rms_norm_f32", "rms_norm_back_f32", "l2_norm_f32", "norm_f32_cuda",
            "group_norm_f32_cuda", "rms_norm_f32_cuda", "rms_norm_mul_f32_cuda",
            "rms_norm_back_f32_cuda", "l2_norm_f32_cuda"),
         "markers": ("rms_norm_f32<",), "op": "RMS_NORM", "cases": 21,
         "anchor": norm_anchor, "replays": ({"trace": "RMS128 negative", "symbol": "ggml_cuda_op_rms_norm"},)},
        {"id": "cuda-set-rows-v1", "path": "ggml/src/ggml-cuda/set-rows.cu",
         "primary": "ggml_cuda_op_set_rows",
         "symbols": ("k_set_rows_quant", "set_rows_cuda_quant", "k_set_rows", "set_rows_cuda",
                     "ggml_cuda_op_set_rows"),
         "markers": ("k_set_rows<",), "op": "SET_ROWS", "cases": 159,
         "anchor": set_rows_anchor, "replays": ()},
    )
    target_runtime_screen = {
        "stage_id": "target_runtime_graphs_on_screen",
        "workload": "decode_tg128",
        "hip_graphs": True,
        "paired": True,
        "decision_required": True,
        "exact_invocations": 1,
        "resume_without_repeat": True,
        "authority": (
            "whole-model reward direction only; graphs-off attribution remains "
            "a separate route/device-time receipt"),
    }
    decision_evidence = {
        "all_exact_routes_have_duration": True,
        "exact_attribution_gain_required": True,
        "target_runtime_graphs_on_gain_required": True,
        "combination": "conjunction",
        "direction": "lower_exact_duration_and_higher_throughput",
        "short_circuit_graphs_on_when_exact_nonpositive": True,
    }
    stage_fsm = {
        "stages": [
            "correctness", "candidate_attribution", "anchor_attribution",
            "measurement_graphs_off_screen",
            "target_runtime_graphs_on_screen"],
        "crash_after_test_points": [
            "correctness", "candidate_attribution", "anchor_attribution",
            "measurement_graphs_off_screen",
            "target_runtime_graphs_on_screen"],
        "completed_stage_policy": "revalidate_receipt_and_reuse",
        "first_incomplete_stage_policy": "execute_once",
        "reject_identity_drift": True,
        "attribution_arm_order_schedule": {
            "counterbalanced": True,
            "s1": ["candidate", "anchor"],
            "s2": ["anchor", "candidate"],
            "authority": "deployment+manifest keyed; S2 reverses S1",
        },
    }
    gqa7_semantics = {
        "candidate_dispatch_variants": gqa7_candidate_variants,
        "required_correctness_cases": gqa7_correctness_cases,
        "correctness_invocations": [
            {"invocation_id": "generic_flash_attn_ext",
             "case_set": "generic_flash_attn_ext_v1",
             "expected_cases": 2868,
             "required_cases": [],
             "environment_overrides": []},
            {"invocation_id": "odd_gqa7_d64_q1",
             "case_set": "odd_gqa7_d64_q1_v1",
             "expected_cases": len(gqa7_correctness_cases),
             "required_cases": gqa7_correctness_cases,
             "environment_overrides": [[
                 "AUTOKERNEL_CORRECTNESS_CASE_SET",
                 "odd_gqa7_d64_q1_v1"]]},
        ],
        "candidate_dispatch_authority":
            "derived_from_anchor_by_exact_7_equals_3x2_plus_1_partition"
    }

    return families, {
        "target_runtime_screen": target_runtime_screen,
        "stage_fsm": stage_fsm,
        "decision_evidence": decision_evidence,
    }, gqa7_semantics
