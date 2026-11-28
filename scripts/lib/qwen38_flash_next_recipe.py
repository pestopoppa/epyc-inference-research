"""Canonical serving recipe for Qwen3.8-Flash-Next on the EPYC 9655 CPU path.

REPO PATH: epyc-inference-research/scripts/lib/qwen38_flash_next_recipe.py
(landed 2026-09-14 by WRAP-10; drafted in scratch, which is why the PROVENANCE block
below still names paths under /mnt/raid0/llm/tmp/inf70 — those are the SOURCES the
constants were read from, not a runtime dependency.)

★ THIS RECIPE DESCRIBES ONE SURFACE: **CPU decode**. See SURFACE / SURFACE_RECIPES.
  The launch recipe is PER-SURFACE and `GGML_NOHUGEPAGE_PROCESS=1` must NOT be carried
  onto the GPU serving path (R23-58 measured a bounded null there).

WHY THIS FILE EXISTS
--------------------
The INF-70 CPU-decode campaign carried its serving recipe in PROSE, spread over ~10
occurrences in a 3900-line handoff. Prose gets transcribed wrong, and it did:

  * an agent wrote ``--fa 1``. That long-form flag DOES NOT EXIST (``-fa 1``, ``-fa on``
    and ``--flash-attn on`` are all valid; the long name is ``--flash-attn``, never
    ``--fa``). ``llama-server`` dies at argument-parse time, BEFORE model load.
    Two agents lost arms to it in one session; SYNC-10 lost ALL SEVEN MTP arms of a
    hard-won region-lock turn.
  * the PROD-1 prose recipe also states ``GGML_FA_SPLIT_KV=0`` for the 23.16 t/s arms.
    The live ``/proc/PID/environ`` readback of those arms shows it was NOT exported and
    no ``-fa`` flag was passed at all. The prose was a HYBRID of two configurations.

So: the recipe is DATA. Import the constants. Do not retype them, and do not read them
out of the handoff.

The operator's standing direction (OP-35, 2026-09-05, resolved): the MTP head is part of
the MODEL, not an experiment. **Every serving path for this model carries its MTP head by
default.** ``build_serve_command()`` therefore emits the MTP flags unless a caller passes
``mtp=False``, and ``assert_mtp_present()`` exists so a launcher can fail closed.

VALIDATE, DO NOT TRUST
----------------------
``assert_flag_forms_exist(binary)`` dry-runs every flag in this module against a real
``llama-server`` with a nonexistent model path. The parse either reaches model load
(flag exists) or reports ``invalid argument`` (flag does not). It costs ~1 second per
flag and needs no model, no GPU and no region lock. Run it in preflight. It is the
mechanism that would have caught ``--fa 1`` in one second.

PROVENANCE
----------
Every constant below is sourced from a file on disk, not from the handoff prose:

  arm script   /mnt/raid0/llm/tmp/inf70/agents/champion3/arm.sh
  driver       /mnt/raid0/llm/tmp/inf70/agents/champion3/driver3.sh
  build        /mnt/raid0/llm/tmp/inf70/agents/champion3/build3.sh
  env readback /mnt/raid0/llm/tmp/inf70/agents/champion3/runs/Q_C3_r1.env
  digests      /mnt/raid0/llm/tmp/inf70/agents/champion3/binaries.sha256
  workload     /mnt/raid0/llm/tmp/inf70/agents/champion3/client.py
  handoff      handoffs/active/cpu-decode-roofline-program.md (CHAMPION-3 record, ~L1297)

Related codified recipe (the CPU llama-bench baseline, a DIFFERENT object — that one is
``-t 96`` bare llama-bench, this one is ``-t 48`` served llama-server with MTP):
  epyc-inference-research/scripts/lib/canonical_recipe.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Iterable, Optional

RECIPE_ID = "qwen38-flash-next-cpu-mtp"
RECIPE_REVISION = "2026-11-28"   # Preserve historical reasoning in the serving template.
# 2026-10-20: trunk retargeted to UD-IQ4_XS; IQ4_XS-uniform retired (MEASURED_TRUNK).
# 2026-09-14: WRAP-10 landed in git; champion branch reconciled.
# 2026-09-08: CHAMP-2 THP shim ADOPTED into the recipe (previous revision).

# ★ THE SURFACE THIS RECIPE DESCRIBES. The champion's launch recipe is PER-SURFACE and
# the two surfaces DISAGREE on exactly one knob. Carrying one surface's recipe onto the
# other is the failure this constant exists to make impossible to do silently.
SURFACE = "cpu-decode"
SURFACE_RECIPES = {
    "cpu-decode": {
        "GGML_NOHUGEPAGE_PROCESS": "1",
        "status": "ADOPTED (CHAMP-2, operator ruling 2026-09-08)",
        "recipe": "THIS MODULE",
    },
    "gpu-serving": {
        "GGML_NOHUGEPAGE_PROCESS": None,   # ★ NOT SET. Do not add.
        "status": (
            "BOUNDED NULL -- R23-58, 2026-09-08, 48 launches: T0/D0, p95_dev ratio "
            "OFF/ON 0.713 (p=0.3159), ON arm if anything WIDER; mechanism proven to "
            "have fired (AnonHugePages 0.0%, THP_enabled correct 48/48)."
        ),
        "recipe": "docs/design/champion-max-performance-20260908.md (epyc-root) -- CANONICAL",
    },
}


class RecipeViolation(AssertionError):
    """Raised when a command/env does not match the codified recipe."""


# ---------------------------------------------------------------------------
# 1. ARTIFACT IDENTITY
# ---------------------------------------------------------------------------
# ★★ THE TRUNK WAS RETARGETED 2026-10-20 (operator: "focus on UD-IQ4 XS instead";
# keeper ruling 2026-09-15 RECLAIM-2). It is now the PRODUCTION-SERVED 3-shard
# UD-IQ4_XS set -- the file the :8074 server loads, the INF-67 megakernel was benched
# on, and the AutoKernel q38fn lane targets. The previous trunk, the locally-requantised
# `IQ4_XS-uniform` single file, is RETIRED and recorded below as MEASURED_TRUNK: every
# number in HEADLINES was measured on THAT file, not on this one.
#
# ⚠ THE MEASUREMENT EPOCH RESETS WITH THIS CHANGE. OP-32 (2026-09-01) chose the uniform
# file as the campaign baseline because it decoded +15.2% faster than UD (tg128 t48,
# 10.52 vs 9.13 t/s, llama-bench, observation grade). UD streams 5.839 GB/token against
# the uniform file's 4.166 (+40%), so a CPU-decode number re-measured on this trunk is
# EXPECTED to be lower and is NOT comparable to any HEADLINES entry. Re-baseline; never
# splice the two epochs.
#
# llama.cpp loads a split set from its FIRST shard, so TRUNK_GGUF names shard 1. Shard 1
# holds METADATA ONLY (0 tensors): any identity check must cover all three shards, which
# is why TRUNK_SHARDS exists and the validators iterate it.
TRUNK_DIR = "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS"
TRUNK_GGUF = TRUNK_DIR + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
# (path, bytes, sha256). Bytes: stat 2026-10-20. sha256: the per-shard `.sha256`
# sidecars written 2026-09-02, which equal the HF LFS oids recorded in
# .cache/huggingface/download/UD-IQ4_XS/*.metadata (revision c8b5954a).
TRUNK_SHARDS = (
    (TRUNK_GGUF, 10_946_624,
     "5ce89370720f8bf90890f439361282104c1aa1482d4013bb9a50923e758e71a4"),
    (TRUNK_DIR + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf", 49_835_229_856,
     "577a38a2392b40ca2193cea502e1d92f60b8cd370675d308e0ec21885d9daaa7"),
    (TRUNK_DIR + "/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf", 43_836_407_744,
     "d4634e6d84f0ebb0940be15c90d3790bf6464e3dea3a1cddc567dc0e83ad8833"),
)
TRUNK_BYTES = 93_682_584_224     # sum over TRUNK_SHARDS (registry artifact_status.file_bytes)
TRUNK_PROVENANCE = "hf:unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS/ @ revision c8b5954a"
TRUNK_ARCH = "qwen4exp"          # general.architecture
TRUNK_TENSORS = 1224             # split.tensors.count (0 + 373 + 851 over the shards)

# Census computed 2026-10-20 with gguf-py over the shard headers, counting every
# non-expert, non-gather tensor once and each *_exps tensor at 10/512. The SAME script
# reproduces the retired file's 4.166 / 6.671 / 4.995 exactly, so the two are comparable.
TRUNK_EFFECTIVE_BPW = 7.002      # dense Q8_0 dominates; NOT 4.25 "because the name says IQ4_XS"
TRUNK_ACTIVE_PARAMS_B = 6.671    # a property of the architecture: identical for both files
TRUNK_BYTES_PER_TOKEN_GB = 5.839 # 6.671e9 * 7.002 / 8 — the roofline denominator

TRUNK_QUANT_CENSUS = {          # tensor count by dtype
    "Q8_0": 502,                 # 496 dense (attention, GDN, hc_*, shexp, ple) + 5 ffn_down_exps + 1 gather
    "IQ3_S": 94,                 # ffn_gate_exps / ffn_up_exps, 47 layers each
    "IQ4_NL": 44,                # 43 ffn_down_exps + per_layer_token_embd (gather-only)
    "BF16": 24,                  # indexer q_proj / k_proj
    "IQ4_XS": 2,                 # ffn_gate_exps / ffn_up_exps, ONE layer
    "Q6_K": 1,                   # output.weight (lm_head)
    # remainder: 557 F32 (norms, routers, ssm_*, conv1d)
}
TRUNK_QUANT_COMPOSITION = {      # tensor class -> (stored dtype, bpw, GB/token)
    "dense: attn_*, ssm_out, hc_*, *_shexp, ple_*": ("Q8_0",   8.50, 3.802),
    "output.weight (lm_head)":                      ("Q6_K",   6.56, 0.521),
    "ffn_down_exps (43 layers)":                    ("IQ4_NL", 4.50, 0.396),
    "ffn_gate_exps + ffn_up_exps (47 layers)":      ("IQ3_S",  3.44, 0.662),
    "norms, ffn_gate_inp routers, ssm_*, conv1d":   ("F32",   32.00, 0.313),
    "ffn_down_exps (5 layers)":                     ("Q8_0",   8.50, 0.087),
    "indexer q_proj / k_proj":                      ("BF16",  16.00, 0.039),
    "ffn_gate_exps + ffn_up_exps (1 layer)":        ("IQ4_XS", 4.25, 0.018),
    # gather-only, NOT streamed per token: token_embd (Q8_0) + per_layer_token_embd
    # (IQ4_NL), 29.48 GB on disk.
}

# ★ THE RETIRED TRUNK -- where every HEADLINES number was measured. KEEP THIS BLOCK.
# File retired 2026-10-20 (operator); the weights may already be deleted, so nothing
# may resolve a serve or a bench to MEASURED_TRUNK["path"]. It is the identity of a
# past measurement, not an artifact you can load.
# NOTE ITS NAME LIED: "IQ4_XS-uniform" was NOT uniform (mixed per-class dtypes,
# 4.995 effective bpw, not 4.0; budgeting from the name was ~25% low). It was a
# quant-from-quant of the UD file above (llama-quantize --allow-requantize ... IQ4_XS,
# build 10151 7cdd7c97b; epyc-inference-research data/inf68-uniform-iq4xs-ab-20260831/
# requant.log), NOT published on HF. Regenerable from UD with that command; bit-identity
# of a regeneration is unproven.
MEASURED_TRUNK = {
    "path": ("/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/"
             "IQ4_XS-uniform/Qwen3.8-Flash-Next-IQ4_XS-uniform.gguf"),
    "status": "RETIRED 2026-10-20 (operator); keeper is UD-IQ4_XS (TRUNK_SHARDS)",
    "bytes": 98_392_912_256,
    "sha256": "4bfb98496364f8721c1e3ea084a238d690c52b1042a317e05fb43b756c9f8957",
    "tensors": 1224,
    "effective_bpw": 4.995,
    "active_params_b": 6.671,
    "bytes_per_token_gb": 4.166,
    "chosen_by": "OP-32 (2026-09-01): +15.2% decode vs UD, observation grade",
    "census": {"IQ4_XS": 586, "IQ4_NL": 182, "Q5_K": 54, "Q5_1": 12, "Q6_K": 1},
    "composition": {             # tensor class -> (stored dtype, bpw, GB/token)
        "ffn_gate_inp (router), all norms, ssm_conv1d": ("F32",   32.00, 0.259),
        "output.weight (lm_head)":                      ("Q6_K",   6.56, 0.522),
        "attn_qkv (36 GDN layers), attn_v":             ("Q5_K",   5.50, 0.660),
        "ffn_down_exps (42 layers), ffn_down_shexp, hc_*_up": ("IQ4_NL", 4.50, 0.510),
        "ffn_down_exps (layers 0-5)":                   ("Q5_1",   5.50, None),
        "everything else":                              ("IQ4_XS", 4.25, 2.215),
    },
}

# The MTP head. A SEPARATE GGUF loaded as the draft model (-md), not embedded.
#
# ★ IT IS THE *SHARED* HEAD, AND THAT IS A FEATURE, NOT AN INHERITANCE.
# The shared head carries NO output.weight and NO token_embd.weight of its own:
# `build_qwen4exp_mtp` falls through to `model.output` (src/models/qwen4exp.cpp:582,
# `layer.nextn.shared_head_head ? ... : model.output`), and the loader logs
# `borrow_shared_tensor: tensor output.weight taken from the target model`.
# So ONE 521.5 MB q6_K slab has TWO consumers, and each verification step re-warms
# exactly the bytes the next draft step reads — very likely the reason B10 measured
# 1.6x the DRAM ceiling. B12 tested giving the draft its OWN head and REFUTED it:
# a private head ADDS to the working set rather than replacing it (521.5 + 337.7 =
# 859.2 MB, +64.8%, against ~402 MB of L3), and both requantised candidates measured
# SLOWER than the borrowed q6_K baseline (1.077x Q4_K, 1.097x IQ4_XS wall).
# Generalisable rule from that miss: when a change gives a consumer its OWN copy of
# a shared tensor, cost the WORKING SET, not the tensor.
#
# B12's dependency on PROD-1 is therefore DISCHARGED IN FAVOUR OF THE STATUS QUO:
# the head artifact is frozen as shared-Q8_0.
MTP_HEAD_GGUF = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/"
    "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
)
MTP_HEAD_KIND = "shared-Q8_0"
MTP_HEAD_BYTES = 2_786_568_256
MTP_HEAD_SHA256 = "5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6"
MTP_HEAD_PROVENANCE = "hf:unsloth/Qwen3.8-Flash-Next-GGUF MTP/ @ revision 5d16c055"

# Do NOT substitute the self-contained head. It exists
# (.../MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf, 4,137,429,120 B, LFS oid cd87e5d1...)
# and it is the WRONG choice for exactly the working-set reason above.
MTP_HEAD_REJECTED = {
    "mtp-Qwen3.8-Flash-Next-Q8_0.gguf": "self-contained head: +64.8% head working set",
    "mtp-shared-Q8_0-headIQ4_XS.gguf": "B12 candidate, 1.097x wall vs borrowed q6_K — NO-GO",
    "mtp-shared-Q8_0-headQ4_K.gguf": "B12 candidate, 1.077x wall vs borrowed q6_K — NO-GO",
}

# Artifact-axis history (RESOLVED 2026-10-20). The router-F16 variants of the retired
# trunk -- `IQ4_XS-uniform-r16` (98,267,083,136 B; B4's GO: +1.69% MTP, +0.63% plain,
# PPL null at MDE 1.041%) and `IQ4_XS-uniform-gateup-r16` (98,267,079,776 B, sha256
# 6468558b...c7ce47d7, the Axis B/D comparison baseline) -- were DELETED 2026-09-15
# (RECLAIM-2). NOTE: an earlier revision of this comment attributed B4's numbers to
# `-gateup-r16`; they were measured on `-uniform-r16`. Neither was ever the recipe's
# artifact (the only non-bit-identical lever; adopting it would have retired the
# digest-match promotability of the champion kernel). PROD-3's served-vs-anchor
# reconciliation is answered by the operator: the served UD-IQ4_XS set IS the trunk.

# ---------------------------------------------------------------------------
# 2. KERNEL IDENTITY (the champion)
# ---------------------------------------------------------------------------
# ★★ THE CHAMPION IS NOT A COMMIT. IT IS A COMMIT PLUS A LAUNCH RECIPE.
#    ef81196d5 + GGML_NOHUGEPAGE_PROCESS=1 at launch (see CHAMPION_GGML_ENV /
#    THP_SHIM). Naming only the commit names a different, slower, ~8x noisier
#    thing. This constant block is HALF the artifact; the env block is the other.
#
# ★ THE CHAMPION MOVED 2026-09-08 (the fold). `inf70/champion3` @ 9c4f73e29 is now
#   an ANCESTOR, not the champion -- it is contained in ef81196d5 by ancestry.
#   Standing rule: THE CHAMPION IS ALWAYS CURRENT.
# ★ THE PIN IS NOT YET RESOLVED TO THE CURRENT CHAMPION, AND THE MODULE SAYS SO.
# CHAMPION_* below still name the PIN-VERIFIABLE artifact (champion3, build 10241),
# because that is the only tree whose object digests AND served numbers were measured
# TOGETHER. Rather than pin a half-known artifact or silently keep naming a superseded
# one, the module carries BOTH and refuses to certify identity while
# CHAMPION_PIN_RESOLVED is False. A recipe that quietly names last week's champion is
# the failure this module exists to prevent.
#
# ★ 2026-09-14 (WRAP-10 follow-up): ef81196d5 DOES have digested builds now -- two of
#   them, one per surface -- and they are recorded in CURRENT_CHAMPION["builds"]. The
#   gap that keeps the flag False is NO LONGER "no build exists"; it is that neither of
#   them is the binary the canonical headline was measured on. See CHAMPION_PIN_GAP.
# ⚠⚠ THE CHAMPION_* NAMES BELOW ARE THE **MEASUREMENT PIN**, NOT THE CURRENT CHAMPION.
# They name champion3 (`9c4f73e29`, build 10241) because that is the ONLY tree whose
# object digests, knob markers and served numbers were ever measured. Every digest,
# build number and bindir in this section is provenance for THAT artifact. Do NOT
# relabel them `ef81196d5`: silently moving a measurement onto a later commit is the
# exact defect this module exists to prevent. The current champion is CURRENT_CHAMPION.
CHAMPION_BRANCH = "inf70/champion3"
CHAMPION_COMMIT = "9c4f73e2965ff347593ef335d52aea585af92106"
CHAMPION_BUILD_NUMBER = 10241
CHAMPION_TREE = "/mnt/raid0/llm/worktrees/inf70/champion2"  # branch inf70/champion3
CHAMPION_BINDIR = "/mnt/raid0/llm/worktrees/inf70/champion2/build-cpu/bin"

# ★ Explicit provenance label for everything in the CHAMPION_* block. Read this before
# quoting any digest or build number from this module.
CHAMPION_PIN_MEASURED_AT = {
    "measured_at_commit": CHAMPION_COMMIT,
    "measured_at_commit_short": CHAMPION_COMMIT[:9],
    "measured_at_branch": CHAMPION_BRANCH,
    "measured_at_build_number": CHAMPION_BUILD_NUMBER,
    "role": "ANCESTOR of the current champion; measurement pin only",
    "is_current_champion": False,
}

# ★★ THE CURRENT CHAMPION. commit + recipe; the commit alone under-specifies it.
# Reconciled 2026-09-14 (WRAP-10) against handoffs/active/CURRENT-CAMPAIGN.md (top
# banner) and docs/design/champion-max-performance-20260908.md, both in epyc-root.
CURRENT_CHAMPION = {
    "commit": "ef81196d5",          # short form, as every record quotes it
    # ★ FULL SHA, recorded 2026-09-14. Source: docs/design/champion-max-performance-
    # 20260908.md §2.1 (epyc-root, CANONICAL), and confirmed independently by
    # `git rev-parse HEAD` in the build's own source tree (clean, see source_dir).
    "commit_full": "ef81196d5bdd4190b46dff4ae7eecc333a46c8ce",
    "source_dir": "/mnt/raid0/llm/tmp/champ2",   # tree CLEAN at the full sha above
    "source_tree_clean": True,
    # ★ THE CONSOLIDATED CHAMPION BRANCH. Was "inf70/fold-candidate-20260908" in the
    # draft -- that was the FOLD CANDIDATE, the branch the merge was staged on, not the
    # branch the champion lives on. The consolidated champion is on the AutoKernel
    # champion branch; CURRENT-CAMPAIGN.md's banner is the source of truth.
    # ★ RENAMED 2026-09-22 at the v10 freeze: the branch this champion lives on
    # was `ak/champion/llama-cpp-0db32c06e3e5` and is now
    # `ak/champion/llama-cpp-ffc1bac82eec` (the old name was promoted wholesale
    # into production-consolidated-v10 and retained as the tag
    # `retired/ak-champion-llama-cpp-0db32c06e3e5`). ef81196d5 is still reachable
    # from the new name -- same lineage, new label.
    "branch": "ak/champion/llama-cpp-ffc1bac82eec",
    "fold_candidate_branch": "inf70/fold-candidate-20260908",  # provenance of the merge
    "recipe": "GGML_NOHUGEPAGE_PROCESS=1 at launch (see CHAMPION_GGML_ENV / THP_SHIM)",
    "recipe_surface": SURFACE,      # ★ CPU DECODE ONLY -- see SURFACE_RECIPES
    # ⚠ THESE TWO STAY None ON PURPOSE. They describe the binary the CANONICAL HEADLINE
    # was measured on, and that binary is UNIDENTIFIED (build 10303 -- see
    # CHAMPION_PIN_GAP and HEADLINES[...]["binary_gap"]). The builds of ef81196d5 that
    # DO exist and ARE digested live in "builds" below; they are not this. Filling these
    # in from "builds" would assert that a headline came off a binary it never touched.
    "build_number": None,
    "sha256": None,
    # ★ DIGESTED BUILDS OF ef81196d5, one entry per surface. Recorded 2026-09-14 by
    # inspection only -- no build, no exec: build numbers come from each build dir's
    # generated `common/build-info.cpp` (`LLAMA_BUILD_NUMBER`), surface flags from its
    # `CMakeCache.txt`, digests from `sha256sum` over the objects on disk.
    "builds": {
        "gpu-serving": {
            "build_dir": "/mnt/raid0/llm/tmp/build-fold-ef81196d5",
            "build_number": 10301,
            "commit_in_build_info": "ef81196d5",
            "compiler": "GNU 15.2.0",
            "surface_flags": "GGML_HIP=ON, AMDGPU_TARGETS=gfx90a, "
                             "GGML_HIP_ROCWMMA_FATTN=ON, GGML_NATIVE=ON, GGML_CUDA=OFF",
            "is_hip_build": True,
            "digests": {
                # ★ These two REPRODUCE the digests recorded in
                # docs/design/champion-max-performance-20260908.md §2.1 -- verified byte
                # for byte on 2026-09-14, so the doc and the tree agree.
                "llama-server":
                    "869effe5f5cda7f72bd78c8ee168a30f5878b3f32558cd0c02cd38a62a77db37",
                "libllama-common.so.0.0.10301":
                    "51e26826d5c183451c3d77f664439ad283259c3887c6f49497e9b7d5de389b4b",
                # Not in the doc; digested here so the build is fully identified.
                "libggml-hip.so.0.16.0":
                    "2aae58a1d437c51c1d54dca4206f82fa017b9df1297024c17c94f24066a28e5c",
                "libggml-cpu.so.0.16.0":
                    "ab20aab32aa70a3b1ce354617448ee74ef1eb95833ebfeaca3b760e9d1460def",
                "libggml-base.so.0.16.0":
                    "884d1bd7a7bcae4f4c89c824fe0774f73609425f0575dc9a372c3a4044a30731",
                "libllama.so.0.0.10301":
                    "7c50f6c27e76d3a3c41e31910841cadf54ff5457cbf4bb041e87f529ca34c630",
            },
            "digests_confirmed_against_doc": True,
            "note": (
                "A HIP build. It ships a libggml-cpu.so like every llama.cpp build "
                "does, but that object is NOT this recipe's CPU artifact: its digest "
                "differs from the CPU-surface build's because the two were configured "
                "differently. Do not pin a CPU recipe to a HIP build's CPU backend."
            ),
        },
        "cpu-decode": {
            "build_dir": "/mnt/raid0/llm/tmp/build-champion-ef81196d5-cpu-20260909",
            "build_number": 10301,
            "commit_in_build_info": "ef81196d5",
            "compiler": "GNU 15.2.0",
            "surface_flags": "GGML_HIP=OFF, GGML_CUDA=OFF, GGML_BLAS=OFF, "
                             "GGML_NATIVE=ON, GGML_OPENMP=ON, GGML_LLAMAFILE=ON, "
                             "GGML_BACKEND_DL=OFF, GGML_CPU_ALL_VARIANTS=OFF, "
                             "BUILD_SHARED_LIBS=ON, Release",
            "is_hip_build": False,
            "cmake_matches_champion_cmake_args": True,
            "digests": {
                "llama-server":
                    "49dd0219f0490cee98ad713c7e8ea45d78069cf8b06809c053b711680c45b236",
                "libllama-common.so.0.0.10301":
                    "64948e27bfd575020748c5f30d37b9e7be2e48686d6886213963d287667a493a",
                "libggml-cpu.so.0.16.0":
                    "08da58d0fc8d9604f6ecdd38aa70977afbfb1335cc0d188592e435221d8b1748",
                "libggml-base.so.0.16.0":
                    "bd232a742722e3ccc1cf99a28e6f48ea15e2778ff8cd75d181991d5d80bbdd14",
                "libllama.so.0.0.10301":
                    "1b3885c8b93a8377592f2808550068b571d2264a3d1d8e02064c92117462a006",
            },
            "digests_confirmed_against_doc": False,   # no doc records them; first record
            "note": (
                "★ A GENUINE CPU-SURFACE BUILD OF THE CURRENT CHAMPION EXISTS, and its "
                "cmake configuration matches CHAMPION_CMAKE_ARGS. It is still NOT a "
                "valid pin for this module's numbers: built 2026-09-09, a DAY AFTER the "
                "canonical headline window, and it appears in no handoff or run record. "
                "Nothing was ever measured on it. See CHAMPION_PIN_GAP."
            ),
        },
    },
    "folded": "2026-09-08",
    "consolidated": "2026-09-08",   # FOLD-2 G1-G5 all PASS; fold queue EMPTY
    "identity": "ef81196d5 = GPU tip bff30cebe + CPU champion3 9c4f73e29",
    "lineages_by_ancestry": {
        "gpu_tip":            "bff30cebe",
        "champion_of_record": "445e93a8",
        "cpu_lineage":        "9c4f73e29",   # == CHAMPION_COMMIT above (now an ANCESTOR)
        # NOT repinned to v10, and that is the point: this field names the frozen
        # production ef81196d5 DESCENDS FROM, and ef81196d5 cannot descend from a
        # freeze that descends from it. v10 (`ffc1bac82`, binary 10303) was cut
        # FROM this champion lineage on 2026-09-22; v9 stays the ancestor of
        # record here.
        "frozen_production":  "0db32c06e",   # production v9 at fold time, binary 10125
    },
    "fold_properties": (
        "zero files deleted; exactly one --no-ff merge; NO cherry-picks; "
        "57 akm- keeps reachable; pre-fold rollback tag on the fork; "
        "FOLD-2 passed in full (G1 SSM_SCAN 7/7 incl. K=4/K=3 rollback, "
        "G2 MUL_MAT 1140/1140, G3 GDN 39/39, G4 dispatch observed -- 27,516 nodes, "
        "SSM_SCAN=0, recurrent ops on ROCm0; G5 tg128 +0.052% NOT decisive)"
    ),
    "do_not_fold": {
        "inf70/sync17-fix2 @ 2516c9807": (
            "GGML_SCALE_SPLIT and GGML_SOLO_YIELD_ROWCOL BOTH DEFAULT ON, and that "
            "default IS the -2.136% regression. Flip both OFF before any fold."
        ),
        "inf70/retest1-fix1 @ 2516c9807": (
            "measurement instrument only -- all five knobs runtime-switchable; "
            "it is the binary the final numbers came from. Do NOT merge."
        ),
        "feature/tree-draft-v6": (
            "the champion carries a LATER CONTRADICTING DECISION. Folding a superseded "
            "decision is a failure class ancestry cannot see, and cherry-equivalence "
            "waves it through."
        ),
    },
}

# ---------------------------------------------------------------------------
# 2b. ★★ THE BINARY THE CANONICAL HEADLINE ACTUALLY CAME OFF
# ---------------------------------------------------------------------------
# Captured 2026-09-14 (WRAP-10 follow-up) because this tree is scratch and would have
# been collected with it, taking the only identity the campaign's headline numbers have.
# Inspection only: digests from sha256sum, build number and commit from the build's own
# generated common/build-info.cpp. NO BINARY EXECUTED.
#
# ★ THE NUANCE THAT MATTERS, AND IT CUTS BOTH WAYS.
#   2516c9807 is a DESCENDANT of ef81196d5 -- `git merge-base --is-ancestor` confirms it,
#   and the delta is exactly two commits, both INSTRUMENTATION:
#     8f6487f38  HARNESS-1 runtime knob page (cherry-pick of eae02f2dc)
#     2516c9807  SYNC-17 FIX-1/2/3 + SYNC-18 enforcement, all runtime-switchable
#   So calling the headline run "ef81196d5" is not a wrong LINEAGE -- it is an
#   unstated DELTA. That is better than a fabricated identity and still not good
#   enough to pin on: the module's own do_not_fold entry records this branch as a
#   "measurement instrument only", its knobs are runtime-switchable, and no
#   bit-identity between 10303 and either 10301 build was ever established.
#   Two of its five knobs DEFAULT ON and that default is a measured -2.136%
#   regression (see do_not_fold), so "same source plus dead code" is NOT available
#   as an argument here.
HEADLINE_BINARY = {
    "build_number": 10303,
    "commit": "2516c9807",
    "commit_full": "2516c9807b8a92d472c8e75a0a1ce8558d2e34a7",
    "branch": "inf70/retest1-fix1",
    "bindir": "/mnt/raid0/llm/tmp/inf70/agents/retest1/bin-r1",
    "worktree": "/mnt/raid0/llm/tmp/inf70/retest1wt",   # tree CLEAN at commit_full
    "compiler": "GNU 15.2.0",
    "role": (
        "the binary the canonical CPU headline numbers came from; NOT the champion "
        "commit"
    ),
    "headline": "champion_final_20260908",
    "descends_from_champion": "ef81196d5",
    "delta_from_champion": (
        "exactly 2 instrumentation commits: 8f6487f38 (HARNESS-1 runtime knob page, "
        "cherry-pick of eae02f2dc) and 2516c9807 (SYNC-17 FIX-1/2/3 + SYNC-18 "
        "enforcement, all runtime-switchable)"
    ),
    "digests": {
        "llama-server":
            "c96c7d892898cfda476597078ffeabddaa658c7119d55d87b1608b23e7971a35",
        "libggml-cpu.so.0.16.0":
            "d59543423ceb4ad125acec3c0e268b5684dfecaef930d994b844448e52966acc",
        "libllama-common.so.0.0.10303":
            "96e01fa02a84ad2258286fb840d69350725386d6166f2c66b2beb7ee7643b8a5",
        "libggml-base.so.0.16.0":
            "aee53568deb0bc88b8398c7478fb1148a2ed6a9151aa87d709c1a961e05c334d",
        "libllama.so.0.0.10303":
            "75b2088650ca70ea9b6a3778f971337cbe1f2e27a6d62762d84fd3579d90740c",
    },
    # ★ Four of the five reproduce the digest file the build script itself wrote at
    # build time (retest1/binaries.sha256) -- an independent record, not this capture.
    # libllama-common was NOT in that file; it is first recorded here.
    "digests_confirmed_against_build_record":
        "/mnt/raid0/llm/tmp/inf70/agents/retest1/binaries.sha256 (4 of 5 match; "
        "libllama-common.so.0.0.10303 absent there, first recorded here)",
    "record": "/mnt/raid0/llm/tmp/inf70/agents/retest1/CHAMPION-FINAL.md "
              "(names this arm 'bin-r1 (10303)'); build_retest1.sh is its build script",
    # ⚠ SCRATCH. If this path is gone, the headline numbers lose their only identity and
    # these digests become the entire record. Do not delete this entry.
    "storage": "SCRATCH -- /mnt/raid0/llm/tmp is not durable",
}

# ★ FAIL-CLOSED. assert_binary_identity() and the headline both depend on this.
# While False, the module can verify the PRIOR artifact and must NOT be read as
# certifying the current champion's binary.
CHAMPION_PIN_RESOLVED = False
CHAMPION_PIN_GAP = (
    "NARROWED 2026-09-14 (WRAP-10 follow-up). The gap is NO LONGER 'ef81196d5 has no "
    "digested build' -- it has two, both build 10301, both recorded in "
    "CURRENT_CHAMPION['builds']: a GPU/HIP build at /mnt/raid0/llm/tmp/build-fold-"
    "ef81196d5 (digests reproduce docs/design/champion-max-performance-20260908.md "
    "byte for byte) and a CPU-surface build at /mnt/raid0/llm/tmp/build-champion-"
    "ef81196d5-cpu-20260909 whose cmake matches CHAMPION_CMAKE_ARGS. "
    "THE GAP THAT REMAINS IS NARROWER AND WORSE: neither is the binary this module's "
    "CANONICAL HEADLINE was measured on. The final-characterisation run record "
    "(retest1/CHAMPION-FINAL.md, the 18-launch window behind "
    "HEADLINES['champion_final_20260908']) identifies its champion arm as 'bin-r1 "
    "(10303)' -- build 10303, NOT 10301 -- and the module's own do_not_fold entry says "
    "inf70/retest1-fix1 @ 2516c9807 'is the binary the final numbers came from'. So the "
    "headline was produced by an INSTRUMENT build that is not ef81196d5, and the "
    "ef81196d5 CPU build that does exist postdates that window by a day and appears in "
    "no run record: nothing was ever measured on it. "
    "★ THAT BINARY IS NOW IDENTIFIED AND DIGESTED -- see HEADLINE_BINARY: build 10303, "
    "2516c9807b8a92d472c8e75a0a1ce8558d2e34a7 on inf70/retest1-fix1, bindir "
    "/mnt/raid0/llm/tmp/inf70/agents/retest1/bin-r1 (captured 2026-09-14 before that "
    "scratch tree could be collected). It DESCENDS from ef81196d5 by exactly two "
    "instrumentation commits, so the headline's label is an unstated DELTA rather than a "
    "wrong lineage -- but it is still the instrument tree do_not_fold refuses, two of "
    "whose knobs default ON for a measured -2.136%, and no bit-identity with either "
    "10301 build was ever established. "
    "Setting this flag True would therefore certify a binary that produced none of the "
    "numbers here -- the same defect one level up. It stays False, with a loud refusal "
    "in preflight (assert_current_champion_identity, plus the stderr banner preflight() "
    "always prints). Closing it needs a MEASUREMENT on a digested ef81196d5 CPU build, "
    "not another digest."
)
# Byte-identical preserved copy of the same binaries (survives a worktree rebuild):
CHAMPION_BINDIR_ARCHIVE = "/mnt/raid0/llm/tmp/inf70/agents/champion3/bin-c3"

# sha256 of the shipped objects, from champion3/binaries.sha256. Check these before
# quoting a number against this recipe.
CHAMPION_SHA256 = {
    "llama-server": "9f69bac917d70b5288caa87427a38c64446be2175974bbb24eb45182053171bc",
    "libggml-cpu.so.0.16.0": "2fb5b67ec39ab747e604ba2e6dd1ea898c199e3b664197851c99b92617e9ad87",
    "libggml-base.so.0.16.0": "fa004e2a782690315d66de29bd89656dd0c3f7a6ca79a7d03605c694848b2df0",
    "libllama-common.so.0.0.10241": "27b654efe66fa3ca654cfeab98d1d1f1283d24c2092006899757601d9e33352a",
}

# Exactly the cmake line that produced the champion (build3.sh). NOT a reconstruction.
CHAMPION_CMAKE_ARGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DGGML_NATIVE=ON",
    "-DGGML_OPENMP=ON",
    "-DGGML_LLAMAFILE=ON",
    "-DGGML_BACKEND_DL=OFF",
    "-DGGML_CPU_ALL_VARIANTS=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_HIP=OFF",
    "-DGGML_BLAS=OFF",
    "-DGGML_RPC=OFF",
    "-DLLAMA_CURL=OFF",
    "-DBUILD_SHARED_LIBS=ON",
]
CHAMPION_BUILD_TARGETS = ["llama-server", "llama-cli", "test-backend-ops"]
CHAMPION_COMPILER = "GNU 15.2.0"


# ---------------------------------------------------------------------------
# 3. PROCESS WRAPPING + OMP ENV STACK  (MANDATORY — omitting silently changes the number)
# ---------------------------------------------------------------------------
# taskset BEFORE numactl; that order is what the canonical baseline protocol asserts.
# 0-95 = the 96 physical cores of the bench region. 184-191 are the SMT SIBLINGS of
# 88-95 and are INSIDE this region's contention domain even though a naive
# "disjoint from 0-95" test calls them disjoint (a mislabel that shipped in every
# champion-1-derived co-residency report).
SERVE_PREFIX = ["taskset", "-c", "0-95", "numactl", "--interleave=all"]

CANONICAL_OMP_ENV = {
    "OMP_PROC_BIND": "spread",
    "OMP_PLACES": "cores",
    "OMP_WAIT_POLICY": "active",   # 'passive' is a measured -81.6% trap
    "OMP_DYNAMIC": "false",
}

# GGML runtime env. The first three are EXACTLY as read back from the live
# champion-3 process (champion3/runs/Q_C3_r1.env). ★ THE FOURTH IS NOT: the
# champion-3 arms did NOT carry GGML_NOHUGEPAGE_PROCESS -- it was adopted
# 2026-09-08 on separate, later evidence (CHAMP-2), and adding it here is a
# DELIBERATE change of the measured condition, not a transcription of that
# readback. See THP_SHIM and the HEADLINES caveat.
# GGML_IQK defaults to OFF in this tree
# (iqk_dispatch.cpp: `s && atoi(s) != 0`) — the kernels are compiled in but
# runtime-gated, so omitting GGML_IQK=1 measures a different kernel entirely.
CHAMPION_GGML_ENV = {
    "GGML_IQK": "1",
    "GGML_FUSED_DECODE_OFF": "1",  # champion runs the GRAPH path, not the megakernel
    "GGML_FA_SPLIT_KV": "0",       # BE-2: makes 1-row decode and n-row verify row-exact
    # ★ CHAMP-2, ADOPTED 2026-09-08 (operator-ruled). UNIT = SESSION (one process
    # launch), set AT LAUNCH. See THP_SHIM below for the full record. This entry is
    # what makes the champion artifact "commit + recipe" rather than "commit".
    "GGML_NOHUGEPAGE_PROCESS": "1",
}

# ---------------------------------------------------------------------------
# 3b. ★ THE THP SHIM (CHAMP-2) — ADOPTED, AND ITS UNIT IS THE SESSION
# ---------------------------------------------------------------------------
# ★ THE CHAMPION COMMIT ALONE UNDER-SPECIFIES THE CHAMPION.
# The artifact is `ef81196d5` + GGML_NOHUGEPAGE_PROCESS=1 AT LAUNCH. Quoting the
# commit without this env entry names a different, slower, ~8x noisier thing.
#
# ⚠⚠ TWO KNOBS, NOT ONE. NEVER WRITE ONE AND MEAN THE OTHER. Spell both out:
#
#   GGML_NOHUGEPAGE          madvise(MADV_NOHUGEPAGE) on the model buffer inside
#                            ggml_aligned_malloc (libggml-base). ALREADY ON by
#                            compiled default; 86.4% of the champion. LEAVE UNSET.
#   GGML_NOHUGEPAGE_PROCESS  prctl(PR_SET_THP_DISABLE) for the WHOLE PROCESS, taken
#                            BEFORE the 92 GB model allocation (common/common.cpp).
#                            Compiled default OFF (opt-in). ★ EXPORT IT =1.
#
# Conflating them discards 86.4% of the champion. They have different mechanisms
# (madvise vs prctl), different scopes (one buffer vs the whole process), and
# different default states.
#
# GATING: the process shim requires the madvise knob to be on --
#   common_thp_env_on("GGML_NOHUGEPAGE") && common_thp_env_opt_in("GGML_NOHUGEPAGE_PROCESS")
# so GGML_NOHUGEPAGE=0 is a MASTER OFF that silently disables this too.
THP_SHIM = {
    "knob": "GGML_NOHUGEPAGE_PROCESS",
    "value": "1",
    "mechanism": "prctl(PR_SET_THP_DISABLE) before the 92 GB model allocation",
    "set_at": "LAUNCH (process environment)",
    # ★ THE FIELD PEOPLE GET WRONG. A floor carries its harness, its n, its
    # contention model, its host state AND ITS UNIT.
    "unit": "SESSION (one process launch) -- NEVER the arm",
    "compiled_default": "OFF (opt-in)",
    "recommended_default": "ON",
    "not_this_knob": "GGML_NOHUGEPAGE (madvise, already ON, 86.4% of the champion)",
    "requires": "GGML_NOHUGEPAGE on (its own default)",
    # Verification, also session-unit: 1 = THP allowed (shim OFF), 0 = prctl in force
    # (shim ON). Read ONCE PER LAUNCH, fail-closed -- abort a session whose requested
    # state does not match the observed one. AnonHugePages is NOT a valid
    # discriminator (0.06% of Rss at load, ~6% minutes later on the same process).
    "verify": "grep ^THP_enabled /proc/<pid>/status   # 0 = shim ON, 1 = shim OFF",
    "verify_expect": "0",
    "fail_closed": True,
    # Evidence. Pre-registered paired sign test, PREREG-THP-DECISION.md frozen
    # 14:08:05Z (sha256 337200315c6b...) BEFORE the lock; boundary in tools/decide.py,
    # unit-tested before the run.
    "decision": "ADOPTED -- likely improvement, KEEP (operator-ruled 2026-09-08)",
    "design": "paired sign test, 6 pairs (12 sessions), order-balanced, early stop at first look",
    "result": "6/6 pairs ON-faster",
    # ★ EXACT alpha, ENUMERATED over all 2**10 sequences with nested stopping.
    # A union bound would have said 0.078 and been OVER BUDGET SILENTLY.
    "alpha_exact_two_sided": 0.0430,
    "alpha_union_bound_would_have_said": 0.078,
    # ★ DIRECTION IS CLAIMED. MAGNITUDE IS NOT -- the design sized for direction only.
    "magnitude_claimed": False,
    "median_effect_pct": 5.23,
    "pair_effects_pct": (4.843, 5.617, 5.934, 5.664, 0.321, 0.558),
    # ★ It bought PRECISION as well as throughput -- this may outlast the speed result.
    "between_launch_sd_pct_off": 5.081,   # 9 launches, range 12.55% -- RETIRED config
    "between_launch_sd_pct_on": 0.609,    # 6 launches, range 1.79%  -- ADOPTED config
    "sd_ratio": 8.3,
    "variance_ratio": 70,
    "paired_test_variance_ratio": 25.3,
    # Launches needed for a given 95% CI, ON vs OFF.
    "launches_for_ci": {"1.0%": (2, 100), "0.5%": (6, 397), "0.25%": (23, 1587)},
    # ★ NO FOLD, NO BRANCH, NO REBUILD. The champion binary stays ef81196d5,
    # BIT-IDENTICAL. This is a RECIPE change, not a kernel change, and the evidence
    # was collected via exactly this per-session env route.
    "delivery": "launcher env only -- no code change, no rebuild, trivially reversible",
    "binary_unchanged": "ef81196d5",
    # Correctness: page backing, not arithmetic. Every champion-state comparison in
    # the campaign was 24/24 byte-identical, including cross-binary. No shim-ON-vs-OFF
    # specific correctness gate was run, and none is claimed.
    "correctness": "24/24 byte-identical across the campaign; no shim-specific gate run",
    # ★ THE 1200-FOLD ERROR THIS FIELD EXISTS TO PREVENT.
    # Applying the ARM floor (0.501% within-session) to this SESSION-unit question
    # said "4 sessions/side" for +0.16%. The correct session-unit answer is 4780.
    # The shim cannot be switched between arms in a live process; a per-arm number
    # for it is meaningless BY CONSTRUCTION.
    "arm_floor_does_not_transfer": (
        "within-session arm sd 0.501% vs between-session launch sd 2.793% (~13x coarser). "
        "Using the arm floor here gave 4 sessions/side where the answer is 4780 -- a "
        "1200-fold error."
    ),
    "record": "handoffs/active/cpu-decode-roofline-program.md (CHAMP-2); "
              "/mnt/raid0/llm/tmp/inf70/agents/retest1/FOLD-RECORD-THP.md",
}

# No GOMP_* and no KMP_* anywhere in this recipe: the build is libgomp (GNU 15.2.0),
# so OpenMP is controlled entirely through OMP_*. KMP_BLOCKTIME belongs to the
# ik_llama/Intel-OpenMP path and does not apply here.


# ---------------------------------------------------------------------------
# 4. KNOBS COMPILED INTO THE CHAMPION, WITH THEIR INTENDED DEFAULT STATE
# ---------------------------------------------------------------------------
# Verified against the shipped binary with `strings`, not read off the handoff. The
# binary self-describes via these markers; assert_knob_markers() re-checks them.
CHAMPION_MARKERS = [
    "INF70_CHAMPION_CPU_DEFAULT_ON=GGML_ROWCOL_SPLIT,GGML_TINY_SOLO,GGML_EMPTY_SKIP"
    ";DEFAULT_OFF=GGML_VEC_SIGMOID",
    "INF70_CHAMPION3_CPU_DEFAULT_ON=GGML_QSPLIT(multi-row-only,GGML_QSPLIT_MIN=INT64_MAX)"
    ";DEFAULT_INERT=GGML_TINY_SOLO_ROWS=1,GGML_TINY_SOLO_ROWS_MAX",
    "INF70_CHAMPION3_QUANTS_DEFAULT_ON=GGML_VEC_Q8K",
    "INF70_CHAMPION3_PROCESS_THP_DISABLE=DEFAULT_OFF"
    ";OPT_IN=GGML_NOHUGEPAGE_PROCESS=1;MASTER_OFF=GGML_NOHUGEPAGE=0",
]

# name -> (intended state, how the default is reached, source of truth in the tree)
# "leave unset" means the compiled default IS the champion state. Setting a knob to
# its default value is harmless; setting it to the other value leaves the champion.
CHAMPION_KNOBS = {
    # --- must be EXPORTED (compiled default is NOT the champion state) ---
    "GGML_IQK":               ("1",  "export", "compiled default OFF; iqk kernels runtime-gated"),
    "GGML_FUSED_DECODE_OFF":  ("1",  "export", "compiled default: fused decode ON; champion runs graph path"),
    "GGML_FA_SPLIT_KV":       ("0",  "export", "compiled default ON (ops.cpp: e ? atoi(e)!=0 : true)"),
    # ★ CHAMP-2 ADOPTED 2026-09-08. Was ("off","leave unset") through 2026-09-07.
    # UNIT = SESSION. NOT GGML_NOHUGEPAGE (see THP_SHIM). Requires GGML_NOHUGEPAGE on.
    "GGML_NOHUGEPAGE_PROCESS":("1",  "export", "CHAMP-2 prctl(PR_SET_THP_DISABLE) shim, compiled default OFF (opt-in); ADOPTED -- 6/6 pairs ON-faster, exact alpha 0.0430, unit=SESSION; verify THP_enabled==0 per launch"),
    # --- default ON, leave unset ---
    "GGML_ROWCOL_SPLIT":      ("on", "leave unset", "common.h: unset/empty => true; =0 restores upstream row-only split"),
    "GGML_TINY_SOLO":         ("on", "leave unset", "ggml-cpu.c: unset/empty => true"),
    "GGML_EMPTY_SKIP":        ("on", "leave unset", "ggml-cpu.c: unset/empty => true"),
    "GGML_VEC_Q8K":           ("on", "leave unset", "quants.c: unset/empty => 1 (CHAMPION-3)"),
    "GGML_QSPLIT":            ("on", "leave unset", "iqk_dispatch.cpp: unset/empty => true (CHAMPION-3)"),
    "GGML_MMID_SLAB":         ("on", "leave unset", "B3-k expert slab partition; unset => enabled"),
    "GGML_CPU_CONCAT_DIM0_ROWS": ("on", "leave unset", "ops.cpp: explicit opt-OUT only"),
    "GGML_NOHUGEPAGE":        ("on", "leave unset", "the ggml_aligned_malloc madvise in libggml-base; 86.4% of the champion"),
    # --- default OFF / inert, leave unset ---
    "GGML_QSPLIT_MIN":        ("INT64_MAX", "leave unset", "multi-row branch only; verified in machine code (movabs 0x7fffffffffffffff)"),
    "GGML_ROWEXACT_N":        ("0",  "leave unset", "ggml-cpu.c GGML_ROWEXACT_DEFAULT_N 0 — inert"),
    "GGML_VEC_SIGMOID":       ("off","leave unset", "common.h: set-and-nonzero required; not bit-identical to libm expf"),
    # (GGML_NOHUGEPAGE_PROCESS moved to the EXPORTED block above -- CHAMP-2 adopted
    #  2026-09-08. Its former note quoted "pooled +0.16%, 73/120 = zero", which was an
    #  ARM-unit result for a SESSION-unit knob: SUPERSEDED, see THP_SHIM.)
    "GGML_TINY_SOLO_ROWS":    ("1",  "leave unset", "SYNC-15 widened predicate; 1 = champion"),
    "GGML_IQK_Q8_0":          ("off","leave unset", "iqk_dispatch.cpp: set-and-nonzero required"),
    "GGML_ROWCOL_MIN_ELEMS":  ("512","leave unset", "common.h default"),
    "GGML_GET_ROWS_MIN_BYTES":("65536","leave unset", "ggml-cpu.c default 64*1024"),
}

# ⚠ GGML_NOHUGEPAGE vs GGML_NOHUGEPAGE_PROCESS are DIFFERENT KNOBS and conflating them
# discards 86.4% of the champion. The first is the madvise inside ggml_aligned_malloc
# (libggml-base) and STAYS ON — proven live at AnonHugePages 0.057% of RSS against
# pristine's 99.888%. Only the process-wide PR_SET_THP_DISABLE in libllama-common
# (GGML_NOHUGEPAGE_PROCESS) is default-OFF *in the binary* — and as of 2026-09-08 the
# RECIPE turns it ON. Compiled default OFF, recipe default ON: both statements are
# true and they are not in conflict. See THP_SHIM (§3b) for the unit and the evidence.


# ---------------------------------------------------------------------------
# 5. SERVER FLAGS
# ---------------------------------------------------------------------------
THREADS = 48                     # NOT 96: the served decode optimum on this model
CONTEXT = 8192
PARALLEL_SLOTS = 1
SERVING_TEMPLATE_ENV = {"LLAMA_ARG_CHAT_TEMPLATE_KWARGS": '{"preserve_thinking":true}'}

# Base flags for every serve of this model.
BASE_SERVER_FLAGS = [
    "--no-webui",
    "-np", str(PARALLEL_SLOTS),
    "-c", str(CONTEXT),
    "-t", str(THREADS),
    "--no-mmap",                 # mmap SHARES NUMA placement; only --no-mmap respects
                                 # numactl --interleave=all for the weights
    "-lv", "4",
]

# Flash attention. THE FLAG NAME IS `-fa` (short) OR `--flash-attn` (long).
# `--fa` DOES NOT EXIST. Never construct this string by hand.
FLASH_ATTN_FLAGS = ["-fa", "on"]

# KV cache: f16, per B9. DO NOT QUANTISE THE KV CACHE for this model. Quantising it
# costs acceptance directly (alpha 0.8274 -> 0.8166), so the KV saving is paid back
# out of the speculation multiplier — the wrong end of the trade.
KV_CACHE_FLAGS = ["-ctk", "f16", "-ctv", "f16"]

# MTP. OP-35 resolved 2026-09-05: this is part of the model, not an experiment.
# n-max 4 is the CODING-ROLE value per the 2026-09-04 operator ruling (fleet default 3).
# p-min 0.5 is the measured optimum: alpha rises monotonically with p_min
# (0.752 / 0.827 / 0.920 / 0.963 at 0 / 0.5 / 0.75 / 0.9) while drafted-per-token falls
# (0.994 / 0.890 / 0.763 / 0.693), and throughput peaks IN BETWEEN, at 0.5.
MTP_N_MAX = 4
MTP_P_MIN = 0.5
MTP_SPEC_TYPE = "draft-mtp"

# Measured acceptance. TWO values exist and they are DIFFERENT MEASUREMENTS — never
# cross-quote them as one:
#   0.8274 (dpt 0.8900) — speed-claim claim-grade ABA, build 10221, f16 KV, arm B1-3.
#                         Reproduces to 4 dp across all seven n-max-4 arms.
#   0.8209 (dpt 0.8961) — champion-3 / SYNC-15 arms, build 10241. Every MTP arm of
#                         every binary in that window.
# alpha is KV-precision-sensitive: B9 measured 0.8274 -> 0.8166 under quantised KV.
# That is one of the two reasons the KV cache stays f16.
MTP_ALPHA = {
    "speed_claim_b1_3_build10221_kvf16": 0.8274,
    "champion3_build10241_kvf16": 0.8209,
    "b9_quantised_kv": 0.8166,   # the cost of quantising KV — do not do it
}
MTP_FLAGS = [
    "-md", MTP_HEAD_GGUF,
    "--spec-type", MTP_SPEC_TYPE,
    "--spec-draft-n-max", str(MTP_N_MAX),
    "--spec-draft-p-min", str(MTP_P_MIN),
]

# Flag STRINGS this recipe may emit, for the dry-run existence check.
_FLAG_FORMS_TO_VERIFY = [
    ["-fa", "on"],
    ["--flash-attn", "on"],
    ["-ctk", "f16"],
    ["-ctv", "f16"],
    ["--spec-type", MTP_SPEC_TYPE],
    ["--spec-draft-n-max", str(MTP_N_MAX)],
    ["--spec-draft-p-min", str(MTP_P_MIN)],
    ["-t", str(THREADS)],
    ["-c", str(CONTEXT)],
    ["-np", str(PARALLEL_SLOTS)],
    ["--no-mmap"],
    ["--no-webui"],
]

# Forms known NOT to exist. Kept so a launcher can assert it is not about to emit one,
# and so the failure has a name instead of being rediscovered a third time.
KNOWN_BAD_FLAG_FORMS = {
    "--fa": "does not exist; the long form is --flash-attn (SYNC-10 lost 7 MTP arms to this)",
}


# ---------------------------------------------------------------------------
# 6. MEASURED HEADLINE — quote the RATIOS, not the absolutes
# ---------------------------------------------------------------------------
# The host drifts ~3%/hours but repeats to 1.1% within a window, so absolutes are only
# comparable inside the window that produced them. Both entries below are real; they are
# different binaries in different windows and MUST NOT be mixed.
# ★ EVERY ENTRY BELOW WAS MEASURED ON MEASURED_TRUNK (the retired IQ4_XS-uniform file),
# verified 2026-10-20 from the arm scripts that produced them (speed-claim/arm.sh,
# champion3/arm.sh, retest1/session*.sh all set TRUNK=...IQ4_XS-uniform.gguf). The recipe's
# TRUNK is now UD-IQ4_XS, which streams +40% bytes/token: these numbers DO NOT TRANSFER
# to it and must not be quoted as the current recipe's throughput. Re-measure on TRUNK.
MEASURED_TRUNK_LABEL = "MEASURED_TRUNK: IQ4_XS-uniform single file, sha256 4bfb9849...c9f8957 (retired 2026-10-20)"
HEADLINES = {
    "champion3": {
        "binary": "build 10241 (9c4f73e29)",
        "measured_on_artifact": MEASURED_TRUNK_LABEL,   # ★ NOT the current TRUNK -- see section 1
        # ★ Provenance kept explicit. These numbers were measured at 9c4f73e29 and must
        # never be relabelled to the folded champion ef81196d5.
        "measured_at_commit": "9c4f73e29",
        "window": "2026-09-07, region-lock tag inf70-champion3-confirm",
        "mtp_served_tps": 33.370,          # window 3; 34.433 in window 1
        "plain_served_tps": 20.589,
        "ratio_vs_champion1": 1.0427,      # 117/120 paired per-prompt wins
        "ratio_vs_pristine_mtp": 1.4993,   # 120/120
        "ratio_vs_pristine_plain": 1.7151,
        "alpha": 0.8209,
        "drafted_per_token": 0.8961,
        # CLS-RECT 2026-10-04: the former value "20 COHERENT + 4 SHORT in all 48 arms" was an INF-70
        # classify.py label computed on synthetic token ids (tokens=list(range(n)): uniq/top/run
        # vacuous, only the words/ascii rules could fire). It is history, not output evidence.
        # What champion-3's evidence supports is EQUIVALENCE to pristine c51e4dabf, per serving
        # mode, never absolute coherence:
        #   - identity gate (tmp/inf70/agents/champion3/REPORT.md section 3): greedy, max 256 tokens,
        #     5 prompts at 59/96/175/318/329 prompt tokens, sha256 of the full completion text;
        #     16 arm-pairs, 0 differing; pristine -> champion-3 5/5 plain and 5/5 MTP.
        #   - recomputed 2026-10-04 from champion3/runs/*.rows.jsonl (stored text, no inference):
        #     each of the 24 production rows is text-sha256-identical across all 30 MTP arms and
        #     across all 18 plain arms of the 48 (pristine, champion-1/-2/-3, leave-one-out, shim).
        #     Plain and MTP differ from EACH OTHER on 13/24 rows; equivalence is within a mode.
        # Whether those outputs are coherent or correct is UNVERIFIED pending coherence_gate.
        "coherence": ("output byte-identical to pristine c51e4dabf within each serving mode: 5/5 "
                      "greedy 256-token streams sha256-identical plain and MTP (16 arm-pairs, 0 "
                      "differing; champion3 REPORT.md s3) and all 24 production rows text-identical "
                      "across every MTP arm and every plain arm of the 48; absolute coherence "
                      "UNVERIFIED pending coherence_gate (the former '20 COHERENT + 4 SHORT' is a "
                      "synthetic-id classify.py label, CLS-RECT 2026-10-04); no round or arm excluded"),
        "note": "the ~36.9 t/s anchor-referred figure is a PROJECTION, not a measurement",
    },
    "speed_claim_aba": {
        "binary": "build 10221 (c51e4dabf) — pristine + BE-1/BE-2, NOT the champion",
        "measured_on_artifact": MEASURED_TRUNK_LABEL,   # ★ NOT the current TRUNK -- see section 1
        "window": "2026-09-04, single lock window, ABA x3",
        "mtp_served_tps": 23.16,           # sd 0.14, spread 1.1%, range 23.01-23.26
        "plain_served_tps": 12.35,         # sd 0.24
        "ratio": 1.876,                    # per-round 1.845 / 1.886 / 1.897; B won 20/20 every round
        "alpha": 0.8274,
        "drafted_per_token": 0.8900,
        "note": (
            "CLAIM-GRADE. Supersedes the unreplicated 23.623 / 1.892 single arm. "
            "⚠ These arms passed NO -fa flag (ran on 'auto') and did NOT export "
            "GGML_FA_SPLIT_KV; the handoff's PROD-1 prose adds both retroactively, so "
            "the prose recipe is NOT the configuration that produced 23.16."
        ),
    },
}
# ★ THE FINAL CHARACTERISATION, 2026-09-08. Unit = LAUNCH; precision = between-launch.
# 18 launches, none dropped, all 24/24 rows complete, shim ON verified per launch.
HEADLINES["champion_final_20260908"] = {
    "binary": "ef81196d5 (folded champion) + GGML_NOHUGEPAGE_PROCESS=1 at launch",
    "measured_on_artifact": MEASURED_TRUNK_LABEL,   # ★ NOT the current TRUNK -- see section 1
    # ⚠ THE BINARY THIS HEADLINE ACTUALLY CAME OFF IS NOT IDENTIFIED. Recorded
    # 2026-09-14; do not remove this field to make the entry look tidy.
    "binary_build_number": 10303,
    "binary_gap": (
        "The run record (retest1/CHAMPION-FINAL.md §2) names the champion arm "
        "'bin-r1 (10303)'. Both digested builds of ef81196d5 are build 10301, so the "
        "headline's binary is NEITHER of them -- it is the retest1-fix1 instrument "
        "(@ 2516c9807), which do_not_fold already records as 'the binary the final "
        "numbers came from'. The prose calls it ef81196d5 because that was the "
        "baseline; the build number says otherwise. ★ IT IS NOW FULLY IDENTIFIED AND "
        "DIGESTED -- see HEADLINE_BINARY -- and it DESCENDS from ef81196d5 by exactly "
        "two instrumentation commits, so this is an unstated delta, not a wrong "
        "lineage. Quote these numbers against HEADLINE_BINARY, never against a bare "
        "'ef81196d5'. This is why CHAMPION_PIN_RESOLVED is False."
    ),
    # ★ The one pointer to follow before quoting anything in this entry.
    "binary_record": "HEADLINE_BINARY",
    "window": "2026-09-08 15:05:39Z-16:12:47Z, GPU loop down, host exclusive",
    "prereg": "PREREG-FINAL.md frozen 15:05:15Z sha256 1d8f4ddc... BEFORE the lock",
    "unit": "LAUNCH",
    "plain_served_tps": 27.893,        # n=6, between-launch sd 0.609%, CI +/-0.487%
    "mtp_served_tps": 43.281,          # n=6, between-launch sd 0.356%, CI +/-0.285%
    "pristine_plain_tps": 12.762,      # n=3, sd 0.360%
    "pristine_mtp_tps": 23.709,        # n=3, sd 0.926%
    "ratio_vs_pristine_plain": 2.1857, # CI [2.1730, 2.1974]
    "ratio_vs_pristine_mtp": 1.8255,   # CI [1.8081, 1.8399]
    "ratio_mtp_over_plain": 1.5516,    # CI [1.5439, 1.5598]
    "alpha": 0.821,                    # identical on champion and pristine
    # ★ HEADLINE FORM IS A SIGN CLAIM WITH A BOUNDED MAGNITUDE (operator-ruled).
    # Bounds are the LOWER ENDS of 95% bootstrap CIs over launches, not point
    # estimates. Do NOT restate as "2.19x".
    "headline": ("champion beats pristine by >=117% plain and >=81% served-MTP; "
                 "MTP beats plain by >=54%"),
    # ⚠ CAVEAT 1 -- must travel with EVERY ratio.
    "ratio_is_recipe_to_recipe": (
        "NOT knob-controlled. Pristine contains NEITHER THP knob (0 occurrences of "
        "both, no marker), so equal shim state is impossible BY CONSTRUCTION. What IS "
        "controlled: same harness, window, prompt set, server flags, host state, and "
        "adjacent interleaved launches. ★ RETROACTIVE COROLLARY: no champion-vs-"
        "pristine ratio this campaign ever quoted was knob-controlled either -- the "
        "THP difference sat inside all of them, unlabelled."
    ),
    # ⚠ CAVEAT 2 -- must travel with EVERY ratio.
    "open_flag": (
        "CHAMPION-DIVERGENCE.md STAYS OPEN: 2.1857x here vs the standing 1.7151x. Two "
        "conditions differ at once (shim state AND harness/window). Pristine reproduces "
        "across both (12.762 vs 12.366, +3.2%); the champion does not. Adoption explains "
        "PART of the movement and the instability -- NOT asserted to explain all of it."
    ),
    "supersedes": ("1.5149x, +4.50%, 1.7151x, 1.4993x, +4.27%, 33.370 t/s and the "
                   "~36.9 t/s projection -- all champion3 / shim OFF / old harness. "
                   "MARK THEM SUPERSEDED; do not silently replace."),
}

# ★ The prior headlines were measured WITHOUT the adopted knob and on a retired
# harness. Adopting a launch-time knob CHANGES THE MEASURED CONDITION and invalidates
# a recipe's floor until it is re-calibrated -- the same rule cpu_list carries.
HEADLINES["champion3"]["status"] = (
    "SUPERSEDED 2026-09-08 by champion_final_20260908; measured shim OFF on the "
    "retired harness. Retained as the record of a configuration, not as the champion."
)
HEADLINES["speed_claim_aba"]["status"] = (
    "build-10221 number, NEVER a champion number (already flagged); also pre-shim."
)

CANONICAL_HEADLINE = "champion_final_20260908"

# The workload the headline was measured on. Reproducing the number requires this too.
WORKLOAD = {
    "endpoint": "/v1/chat/completions",
    "prompts": "/mnt/raid0/llm/tmp/inf70/agents/e3-alpha/prompts.json",  # 24-prompt production mix
    "max_tokens": 200,
    "temperature": 0.0,                 # greedy
    "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": False},
    "client": "/mnt/raid0/llm/tmp/inf70/agents/champion3/client.py",
    "rate": "token-weighted over prompts with pred_n >= 16",
}

# Preconditions the arm script enforces before EVERY arm. A number measured without
# these is not comparable to the headline.
PRECONDITIONS = {
    "region_lock": "region-lock run --cpu-list 0-95 --role bench",
    "page_cache_eviction": "/mnt/raid0/llm/tmp/inf70/evict_nodes_force.sh 58   # GiB per node",
    "load_gate": "wait until 1-min loadavg < 10 (max 300 s)",
    "linkage_proof": "the libggml-cpu.so in /proc/PID/maps must be under the arm's own bindir",
    "placement_proof": "numastat -p PID; max per-node deviation <= 15%, else re-evict and retry",
    "env_readback": "tr '\\0' '\\n' < /proc/PID/environ | grep -E '^(GGML_|OMP_|LLAMA_)'",
    # ⚠ AnonHugePages/Rss is NOT a valid discriminator for the PROCESS shim: it reads
    # 0.06% of Rss at load and ~6% minutes later ON THE SAME PROCESS, so a pass or a
    # fail depends on WHEN you looked. It remains a useful sanity read for the
    # madvise knob (GGML_NOHUGEPAGE), and only for that.
    "thp_readback_madvise_only": "AnonHugePages / Rss from /proc/PID/smaps_rollup (champion ~0.057%)",
    # ★ THE AUTHORITATIVE, TIME-INVARIANT CHECK for CHAMP-2. Read ONCE PER LAUNCH.
    # 0 = prctl in force (shim ON, what the champion recipe wants); 1 = THP allowed.
    # FAIL CLOSED: abort the session on a mismatch. A launch that cannot prove its
    # shim state did not measure the champion.
    "thp_process_shim": (
        "grep ^THP_enabled /proc/PID/status  ==  'THP_enabled:\t0'   # fail-closed, once per LAUNCH"
    ),
}

# ★ Unit register. A floor, a knob and a claim each carry a UNIT, and mixing them is
# the 1200-fold error (arm floor 0.501% vs launch floor 2.793%, ~13x coarser).
MEASUREMENT_UNITS = {
    "GGML_NOHUGEPAGE_PROCESS": "SESSION (process launch)",
    "champion_vs_pristine_ratio": "LAUNCH",
    "arm-scoped GGML_* knobs": "ARM (within one server process)",
}
FLOORS = {
    # (unit, sd %, what it governs)
    "arm_best_case":      ("arm, within session",       0.071, "4 consecutive undisturbed arms"),
    "arm_routine":        ("arm, within session",       0.433, "A/A gate, 5 kept arms"),
    "arm_campaign":       ("arm, within session",       0.501, "arm-scoped knobs"),
    "session":            ("session, between launches", 2.793, "PROCESS-scoped knobs -- e.g. CHAMP-2"),
    "launch_shim_on":     ("launch, shim ON",           0.609, "the adopted recipe (champion plain, n=6)"),
    "launch_shim_off":    ("launch, shim OFF",          5.081, "RETIRED config (n=9, range 12.55%)"),
}


# ---------------------------------------------------------------------------
# 7. BUILDERS
# ---------------------------------------------------------------------------
def build_serve_env(
    bindir: str = CHAMPION_BINDIR,
    extra: Optional[dict] = None,
    base_env: Optional[dict] = None,
) -> dict:
    """Full environment for a champion serve. LD_LIBRARY_PATH is PREPENDED with the
    binary's own directory: three ggml generations live on this host and a binary that
    inherits another tree's ggml runs silently wrong."""
    env = dict(base_env if base_env is not None else os.environ)
    env.update(CANONICAL_OMP_ENV)
    env.update(CHAMPION_GGML_ENV)
    env.update(SERVING_TEMPLATE_ENV)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bindir}:{prev}" if prev else bindir
    if extra:
        env.update(extra)
    return env


def build_serve_command(
    bindir: str = CHAMPION_BINDIR,
    model: str = TRUNK_GGUF,
    mtp: bool = True,
    host: str = "127.0.0.1",
    port: int = 18497,
    extra_flags: Optional[Iterable[str]] = None,
) -> list[str]:
    """The ONLY blessed way to construct a serve command for this model.

    ``mtp=False`` produces the PLAIN CONTROL ARM, not a production configuration:
    OP-35 says production always carries the head.
    """
    cmd = list(SERVE_PREFIX)
    cmd.append(str(Path(bindir) / "llama-server"))
    cmd += BASE_SERVER_FLAGS
    cmd += ["--host", host, "--port", str(port)]
    cmd += ["-m", model]
    cmd += FLASH_ATTN_FLAGS
    cmd += KV_CACHE_FLAGS
    if mtp:
        cmd += MTP_FLAGS
    if extra_flags:
        cmd += list(extra_flags)
    return cmd


# ---------------------------------------------------------------------------
# 8. VALIDATORS
# ---------------------------------------------------------------------------
def assert_canonical_prefix(cmd: list[str]) -> None:
    if cmd[: len(SERVE_PREFIX)] != SERVE_PREFIX:
        raise RecipeViolation(
            f"command must begin with {SERVE_PREFIX!r} (taskset BEFORE numactl); got {cmd[:5]!r}"
        )


def assert_no_bad_flag_forms(cmd: list[str]) -> None:
    for tok in cmd:
        if tok in KNOWN_BAD_FLAG_FORMS:
            raise RecipeViolation(f"{tok}: {KNOWN_BAD_FLAG_FORMS[tok]}")


def assert_mtp_present(cmd: list[str]) -> None:
    """OP-35: the MTP head is part of the model. Fail closed if a serve drops it."""
    missing = [f for f in ("-md", "--spec-type") if f not in cmd]
    if missing:
        raise RecipeViolation(
            f"MTP head missing from serve command ({missing}); OP-35 requires every "
            f"serving path for {RECIPE_ID} to carry it"
        )
    if cmd[cmd.index("--spec-type") + 1] != MTP_SPEC_TYPE:
        raise RecipeViolation(f"--spec-type must be {MTP_SPEC_TYPE}")


def assert_kv_f16(cmd: list[str]) -> None:
    for flag in ("-ctk", "-ctv"):
        if flag in cmd and cmd[cmd.index(flag) + 1] != "f16":
            raise RecipeViolation(f"{flag} must be f16 for this model (B9): do not quantise the KV cache")


def assert_canonical_env(env: dict) -> None:
    for k, v in {**CANONICAL_OMP_ENV, **CHAMPION_GGML_ENV}.items():
        if env.get(k) != v:
            raise RecipeViolation(f"env {k}={env.get(k)!r}, recipe requires {v!r}")
    for knob, (state, how, _why) in CHAMPION_KNOBS.items():
        if how == "leave unset" and knob in env:
            raise RecipeViolation(
                f"env {knob} is set to {env[knob]!r}; the champion state is the COMPILED "
                f"default ({state}) and this knob must be left unset"
            )


def _trunk_parts(model: str) -> tuple:
    """(path, bytes, sha256) for every file the trunk consists of. The trunk is a SPLIT
    set named by its first shard, and that shard holds metadata only, so checking
    ``model`` alone would certify 10.9 MB of a 93.7 GB artifact."""
    if model == TRUNK_GGUF:
        return TRUNK_SHARDS
    if model == MEASURED_TRUNK["path"]:
        raise RecipeViolation(
            f"{model} is the RETIRED measurement trunk ({MEASURED_TRUNK['status']}); "
            f"this recipe's trunk is {TRUNK_GGUF}"
        )
    raise RecipeViolation(f"{model} is not this recipe's trunk ({TRUNK_GGUF})")


def assert_artifacts_exist(model: str = TRUNK_GGUF, head: str = MTP_HEAD_GGUF) -> None:
    """Presence + SIZE of every trunk shard and the head. Size is a cheap identity check
    that catches a truncated or swapped artifact without hashing 93 GB; use
    assert_artifact_digests() when the stakes justify the read."""
    parts = [(path, want) for path, want, _sha in _trunk_parts(model)]
    for path, want_bytes in (*parts, (head, MTP_HEAD_BYTES)):
        f = Path(path)
        if not f.is_file():
            raise RecipeViolation(f"artifact missing: {path}")
        got = f.stat().st_size
        if got != want_bytes:
            raise RecipeViolation(f"{path}: {got} bytes, recipe pins {want_bytes}")


def assert_artifact_digests(model: str = TRUNK_GGUF, head: str = MTP_HEAD_GGUF) -> None:
    """Full sha256 of every trunk shard and the head. Reads ~96 GB; run it when
    promoting or when a number disagrees with the recipe, not on every serve."""
    parts = [(path, sha) for path, _bytes, sha in _trunk_parts(model)]
    for path, want in (*parts, (head, MTP_HEAD_SHA256)):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise RecipeViolation(f"{path}: sha256 {h.hexdigest()} != recipe {want}")


def assert_knob_markers(bindir: str = CHAMPION_BINDIR) -> None:
    """Prove the knob defaults this recipe claims are the ones actually COMPILED IN.

    The champion embeds self-describing marker strings; if a rebuild changes a default
    the marker changes with it, so the recipe cannot silently drift from the binary.
    """
    libs = [str(p) for p in Path(bindir).glob("lib*.so.*") if p.is_file()]
    if not libs:
        raise RecipeViolation(f"no shared libraries found under {bindir}")
    out = subprocess.run(["strings", "-a", *libs], capture_output=True, text=True).stdout
    for marker in CHAMPION_MARKERS:
        if marker not in out:
            raise RecipeViolation(f"marker absent from {bindir}: {marker}")


def assert_current_champion_identity() -> None:
    """★ THE LOUD REFUSAL. Fail closed when asked to certify the CURRENT champion.

    ``CHAMPION_SHA256`` / ``CHAMPION_BUILD_NUMBER`` describe champion3 (``9c4f73e29``),
    an ANCESTOR of the current champion ``ef81196d5``. Nothing in this module can prove
    a binary IS the current champion until that tree is rebuilt and re-digested. Any
    caller about to quote a number *as a current-champion number* must call this.
    """
    if not CHAMPION_PIN_RESOLVED:
        raise RecipeViolation(
            "this module CANNOT certify the current champion's binary: "
            + CHAMPION_PIN_GAP
        )


def assert_binary_identity(bindir: str = CHAMPION_BINDIR) -> None:
    """sha256 every object this recipe pins.

    ⚠ This verifies the MEASUREMENT PIN (champion3, ``9c4f73e29``, build 10241), NOT the
    current champion ``ef81196d5``. A pass here means "this is the tree the numbers were
    measured on"; it does NOT mean "this is the champion". Use
    ``assert_current_champion_identity()`` for that, and expect it to refuse.
    """
    for name, want in CHAMPION_SHA256.items():
        p = Path(bindir) / name
        if not p.is_file():
            raise RecipeViolation(f"missing {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != want:
            raise RecipeViolation(f"{p}: sha256 {h} != recipe {want}")


def assert_flag_forms_exist(binary: str, forms: Optional[list[list[str]]] = None) -> None:
    """Dry-run every flag form against a REAL llama-server with a nonexistent model.

    This is the check that would have saved SYNC-10's seven arms. It needs no model,
    no lock and no GPU, and costs about a second per flag: argument parsing happens
    before model load, so a bad flag reports `invalid argument` while a good one
    reaches `failed to open GGUF file`.
    """
    bad = []
    for form in forms if forms is not None else _FLAG_FORMS_TO_VERIFY:
        r = subprocess.run(
            [binary, "-m", "/nonexistent-recipe-flagcheck.gguf", *form, "--no-warmup"],
            capture_output=True, text=True, timeout=60,
        )
        blob = r.stdout + r.stderr
        if "invalid argument" in blob or "unrecognized" in blob.lower():
            bad.append(" ".join(form))
    if bad:
        raise RecipeViolation(f"{binary} rejects these flag forms: {bad}")


PIN_GAP_BANNER = (
    "\n"
    "================================================================================\n"
    "  WARNING -- THIS RECIPE'S BINARY PIN IS NOT THE CURRENT CHAMPION.\n"
    f"  pin      : {CHAMPION_COMMIT[:9]} (champion3, build {CHAMPION_BUILD_NUMBER}) -- digests measured\n"
    f"  champion : {CURRENT_CHAMPION['commit_full']}\n"
    f"             on {CURRENT_CHAMPION['branch']}\n"
    "  builds   : "
    + ", ".join(
        "%s=b%s" % (surface, spec["build_number"])
        for surface, spec in CURRENT_CHAMPION["builds"].items()
    )
    + " (digested, but NOTHING was measured on either)\n"
    f"  headline : came off build {HEADLINE_BINARY['build_number']}"
    f" ({HEADLINE_BINARY['commit']} on {HEADLINE_BINARY['branch']}), which is NEITHER\n"
    "             of those -- an instrument tree 2 commits past the champion."
    " See HEADLINE_BINARY.\n"
    "  A number produced under this pin is a champion3 number. Do NOT quote it as a\n"
    "  current-champion number. See CHAMPION_PIN_GAP.\n"
    "================================================================================\n"
)


def preflight(
    bindir: str = CHAMPION_BINDIR,
    check_digests: bool = True,
    require_pin_resolved: bool = False,
) -> None:
    """Composite gate. Run this before a serve; it is cheap and needs no lock.

    ``require_pin_resolved=True`` turns the pin gap from a loud warning into a hard
    refusal — that is the mode a promotion or claim-grade gate must use.
    """
    if not CHAMPION_PIN_RESOLVED:
        import sys as _sys
        print(PIN_GAP_BANNER, file=_sys.stderr, flush=True)
    if require_pin_resolved:
        assert_current_champion_identity()
    assert_artifacts_exist()
    assert_knob_markers(bindir)
    if check_digests:
        assert_binary_identity(bindir)
    assert_flag_forms_exist(str(Path(bindir) / "llama-server"))
    cmd = build_serve_command(bindir=bindir)
    assert_canonical_prefix(cmd)
    assert_no_bad_flag_forms(cmd)
    assert_mtp_present(cmd)
    assert_kv_f16(cmd)
    assert_canonical_env(build_serve_env(bindir=bindir, base_env={}))


def recipe_sha256() -> str:
    """Provenance: a recipe whose content cannot be hashed is not a codified recipe."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------
def _main(argv: list[str]) -> int:
    import argparse
    import json
    import shlex

    ap = argparse.ArgumentParser(prog="qwen38_flash_next_recipe")
    ap.add_argument("subcommand",
                    choices=["emit-serve-command", "preflight", "check-flags", "show-knobs"])
    ap.add_argument("--bindir", default=CHAMPION_BINDIR)
    ap.add_argument("--model", default=TRUNK_GGUF)
    ap.add_argument("--port", type=int, default=18497)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--plain", action="store_true",
                    help="drop the MTP head — CONTROL ARM ONLY, never a serving config (OP-35)")
    ap.add_argument("--skip-digests", action="store_true",
                    help="preflight without hashing the binaries")
    ap.add_argument("--require-pin-resolved", action="store_true",
                    help="preflight REFUSES unless the binary pin is the current "
                         "champion (promotion / claim-grade mode)")
    a = ap.parse_args(argv[1:])

    if a.subcommand == "emit-serve-command":
        cmd = build_serve_command(bindir=a.bindir, model=a.model, mtp=not a.plain,
                                  host=a.host, port=a.port)
        print(json.dumps({
            "recipe_id": RECIPE_ID,
            "recipe_revision": RECIPE_REVISION,
            "recipe_sha256": recipe_sha256(),
            "mtp": not a.plain,
            "cmd": cmd,
            "env": {**CANONICAL_OMP_ENV, **CHAMPION_GGML_ENV, **SERVING_TEMPLATE_ENV},
            "ld_library_path_prefix": a.bindir,
            "shell": " ".join(shlex.quote(c) for c in cmd),
        }, indent=2))
        return 0
    if a.subcommand == "preflight":
        preflight(a.bindir, check_digests=not a.skip_digests,
                  require_pin_resolved=a.require_pin_resolved)
        print(f"PREFLIGHT OK  recipe_sha256={recipe_sha256()}")
        return 0
    if a.subcommand == "check-flags":
        assert_flag_forms_exist(str(Path(a.bindir) / "llama-server"))
        print("FLAG FORMS OK")
        return 0
    if a.subcommand == "show-knobs":
        for k, (state, how, why) in sorted(CHAMPION_KNOBS.items()):
            print(f"{k:28s} {state:10s} {how:12s} {why}")
        return 0
    return 2


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
