#!/usr/bin/env python3
"""Offline fixed-width repeat & cross-width first-divergence determinism analyzer.

Implements the KV-NONDET-FIRST-DIFF (handoffs/active/kv-cache-program.md:739-741)
offline analysis over retained long-context determinism inputs, dispatch receipts,
and verified C21/C22/C26/C27 reduction-route source lines.

Strict properties:
- Zero GPU/CPU inference and zero compilation.
- Distinguishes within-width run-to-run variation (repeat_pair) from
  width-dependent route/reduction differences (width_pair) or explicitly records
  missing_inputs.
- Never fabricates ``first_different_op`` when per-op ``cb_eval`` node-hash traces
  were not captured on disk.
- Durable JSON output enforces 0 ``/tmp/`` substrings and 0 raw integers >= 10^11.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "epyc.kv_nondet_first_diff.v1"
TASK_ID = "KV-NONDET-FIRST-DIFF"
HANDOFF_REF = "handoffs/active/kv-cache-program.md:739-741"
MAX_ALLOWED_RAW_INT = 10**11 - 1

REQUIRED_KEYS = (
    "prompt_sha",
    "repeat_pair",
    "width_pair",
    "first_different_op",
    "reduction_route",
)

# Exact source-verified reduction-route catalog anchored to:
# - C21: 98ff8a42a00ce816522fc913bbcfc414fe850d54
# - C22 devhandoff: de93797dc07dad60597f8b4a3ca6ace2d5ebb7a2
# - C26 unified: ce91b69d29330832656eed11601d61fab54f571a
# - C27 unified: a57f61826c9dae56789ac5e6e1e61dc259191331 / 16ba80e29e7f9c2298c3d1125436f425940a94ea
REDUCTION_ROUTE_CATALOG: dict[str, dict[str, Any]] = {
    "GGML_CUDA_MUL_MAT_CASCADE": {
        "kernel_family": "ggml_cuda_mul_mat dispatch priority cascade",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "all M >= 1 (dispatches Q8_W8_INPLACE -> Q8_MF_INPLACE -> MMQ_Q8_INPLACE -> CUBLAS_Q8_INPLACE -> MMVF_CHUNK -> MMVF -> MMF -> Q8_W8 -> Q8_MF -> Q8_WVSK -> Q8_SKINNY -> MMVQ -> MMQ -> CUBLAS)",
        "within_width_deterministic_c21": False,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "width-dependent kernel transition across M=1, M=2..4, M=5..8, M=9..16, M=17..32, M>32",
        "atomic_hazard": "delegated to selected downstream GEMM kernel",
        "deterministic_fix": "C26 #37a/#37b default-ON ticket barriers in q8_skinny and q8_mf/q8_pc",
        "c21_source_refs": ["ggml/src/ggml-cuda/ggml-cuda.cu:2075-2079"],
        "c26_c27_source_refs": ["ggml/src/ggml-cuda/ggml-cuda.cu:2150-2262"],
    },
    "Q8_SKINNY": {
        "kernel_family": "q8sk_mul_mat (small Q8_0 weights <= 6 MiB, e.g. 27B attn_kv 1024x5120, ssm_ab 48x5120, DFlash2 selector 256x5120)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "M in [5..16] (GGML_HIP_Q8_SKINNY_MIN=5 .. MAX=16), Q8_0 weight <= 6 MiB",
        "within_width_deterministic_c21": False,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "persistent stream-K LDS-DMA 1-wave WGs over 16x(8*32) work items; split tiles flushed across waves",
        "atomic_hazard": "C21/C22/DET=0: unordered f32 global_atomic_add_f32 (unsafeAtomicAdd) across waves into pre-zeroed dst",
        "deterministic_fix": "C26 #37a (3e74a8ef1): default-ON GGML_HIP_Q8_SKINNY_DET=1 non-blocking last-CTA agent-scope release/acquire ticket barrier summing partials in ascending WG order gg=g0..g1",
        "c21_source_refs": [
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:68-82",
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:236-243",
        ],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:58",
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:71-85",
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:155-160",
            "ggml/src/ggml-cuda/mmq-q8-skinny.cu:260-325",
        ],
    },
    "Q8_MF6_AND_Q8_PC": {
        "kernel_family": "q8mf6_mul_mat / q8pc_mul_mat / q8pc_mul_mat_m32 (V5 4-WG/CU half-tile packed Q8_0 & I8PC per-channel int8)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "M in [1..16] (or M in [17..32] for q8pc_m32) when GGML_HIP_Q8_MF=6 + INPLACE=1|2 (default MIN=1 for V5I/champion)",
        "within_width_deterministic_c21": False,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "persistent stream-K 4-WG/CU 32-row half-tile units; boundary half-tiles split across adjacent WGs (fixed order at M<=16 under DET=1, switches to q8pc_m32 at M=17..32)",
        "atomic_hazard": "C21/C22/DET=0: unordered f32 unsafeAtomicAdd on split (!full) half-tiles into pre-zeroed dst",
        "deterministic_fix": "C26 #37b (50154e299): default-ON GGML_HIP_Q8_MF_DET=1 q8mf6_det_epilogue non-blocking last-CTA agent-scope ticket barrier with ordered gg=g0..g1 glc loads",
        "c21_source_refs": [
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:1303-1313",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:1450-1455",
        ],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:134-141",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2018-2093",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2212",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2259",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2626",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2801-2823",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:2874",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:3029",
        ],
    },
    "Q8_MF3": {
        "kernel_family": "V3 2-WG/CU 3-stage stream-K small-M Q8_0 (GGML_HIP_Q8_MF=3 / INPLACE=0 fallback)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "M in [mmin..16] (> 6 MiB Q8_0 weights)",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "stream-K boundary partials reduced in fixed ascending WG order via release/acquire fences (no f32 atomics)",
        "atomic_hazard": "none (fixed WG-order combine; verified 0-bit diff det vs atomic)",
        "deterministic_fix": "deterministic by construction",
        "c21_source_refs": ["ggml/src/ggml-cuda/mmq-q8-mf.cu:566"],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:644-655",
            "ggml/src/ggml-cuda/mmq-q8-mf.cu:902-926",
        ],
    },
    "Q8_WVSK": {
        "kernel_family": "q8wv_mul_mat (wvSplitK-style Q8_0 GEMV for large weights > 6 MiB)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "M in [5..11] default ([5..16] with GGML_HIP_Q8_WVSK_MAX=16), Q8_0 weight > 6 MiB",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "in-wave 64-lane split-K reduced with fixed 6-step DPP tree (row_shr 8/4/2, wave_shr 1, row_bcast 15/31); UNRL=2 at M<=5 vs UNRL=1 at M>5 and LDS page P shrinks with M",
        "atomic_hazard": "none (no cross-wave split-K, no atomics)",
        "deterministic_fix": "deterministic by construction",
        "c21_source_refs": ["ggml/src/ggml-cuda/mmq-q8-wvsk.cu:8-16"],
        "c26_c27_source_refs": ["ggml/src/ggml-cuda/mmq-q8-wvsk.cu:14-48"],
    },
    "MMVQ": {
        "kernel_family": "mul_mat_vec_q (quantized GEMV fallback for small M <= MMVQ_MAX_BATCH_SIZE)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "ne11 <= 8 (or fallback when Q8_SKINNY=0 / M=1..4 below Q8_SKINNY/WVSK min)",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "MMVQ_PARAMETERS_GCN calc_nwarps changes cross-warp K-split with ncols_dst: Q8_0 n=1 uses nwarps=8 (4-row small_k) or 4, n=2..4 uses nwarps=2 (rpb=4 at n=4), n=5..8 uses nwarps=1",
        "atomic_hazard": "none (block-local shared-memory warp reduction)",
        "deterministic_fix": "within-width deterministic; cross-width invariance would require pinning nwarps & rpb across n=1..16",
        "c21_source_refs": ["ggml/src/ggml-cuda/mmvq.cu:813-866"],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/mmvq.cu:817-870",
            "ggml/src/ggml-cuda/mmvq.cu:947-984",
        ],
    },
    "MMQ": {
        "kernel_family": "mul_mat_q (quantized tiled matrix multiply for M > MMVQ_MAX_BATCH_SIZE / prefill)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "ne11 > MMVQ_MAX_BATCH_SIZE (or packed MMQ_Q8_INPLACE for prefill)",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "mmq_select_J picks tile width J in {8..128} from ncols_opt; stream-K uses deterministic tmp_fixup buffer without float atomics, but tile J and K-partition boundaries vary with ne11",
        "atomic_hazard": "none (stream-K fixup pass is ordered)",
        "deterministic_fix": "within-width deterministic; cross-width invariance requires fixed J and fixed K-split",
        "c21_source_refs": ["ggml/src/ggml-cuda/mmq.cu:82-104"],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/mmq.cu:82-104",
            "ggml/src/ggml-cuda/mmq.cuh:172",
            "ggml/src/ggml-cuda/mmq.cuh:904-905",
            "ggml/src/ggml-cuda/mmq.cuh:962-1045",
        ],
    },
    "ROCBLAS_GEMM": {
        "kernel_family": "ggml_cuda_mul_mat_cublas (hipBLAS / rocBLAS Tensile GEMM for F16/BF16/F32 and large-M)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "non-quantized weights (e.g. F16/BF16 drafter projections) or large prefill M",
        "within_width_deterministic_c21": False,
        "within_width_deterministic_c26_c27": False,
        "cross_width_invariant": False,
        "reduction_geometry": "Tensile picks (m,n,k)-dependent GEMM solution and global-split-U; default handle leaves rocblas_atomics_allowed unless GGML_DETERMINISTIC=1",
        "atomic_hazard": "rocblas_atomics_allowed permits split-U atomic reduction on select Tensile solutions",
        "deterministic_fix": "rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed) under GGML_DETERMINISTIC=1 (validated in ak-determ-knob-gpu-r2-20261122)",
        "c21_source_refs": [
            "ggml/src/ggml-cuda/common.cuh:1529",
            "ggml/src/ggml-cuda/ggml-cuda.cu:1724-1739",
        ],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/ggml-cuda.cu:1746-1806",
            "ggml/src/ggml-cuda/ggml-cuda.cu:1823-1859",
        ],
    },
    "FATTN_GV_RF7": {
        "kernel_family": "ggml_cuda_fattn_gqa_verify RF7 (GGML_HIP_VATTN_RF=7 wave-independent split-K q8_0 verify attention)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "hd=256, q8_0 KV, R = gqa*G <= 192, n_q >= gv_min_nq(q8_0)=1",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "R = gqa*G -> nrt = ceil(R/16) changes with n_q (on 27B gqa=6: n_q=1..2 -> nrt=1, n_q=3..5 -> nrt=2, n_q=6..8 -> nrt=3); at n_kv>=16384 mt switches 1->2->3 and wg_per_cu drops 2->1; n_splits = min(max(1,(wg_per_cu*nsm)/(n_head_kv*nrt_grid*n_vseq)), max(1,n_chunks/(4*GV7_WAVES))) changes KV chunk boundaries and ordered LSE merge order with n_q",
        "atomic_hazard": "none (two-pass Opart/MLpart ordered LSE merge in s=0..n_splits-1)",
        "deterministic_fix": "within-width deterministic; cross-width invariance requires pinning GGML_CUDA_FA_GQA_VERIFY_SPLITS and GGML_HIP_VATTN_RF7_MT=0",
        "c21_source_refs": ["ggml/src/ggml-cuda/fattn-gqa-verify.cu:56-62"],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/fattn-gqa-verify.cu:56-62",
            "ggml/src/ggml-cuda/fattn-gqa-verify.cu:1812-1865",
        ],
    },
    "FATTN_VEC_TILE_MMA": {
        "kernel_family": "launch_fattn (fattn-vec vs fattn-tile vs fattn-mma-f16 / CK-tile prefill)",
        "device": "MI210 (gfx90a / CDNA2)",
        "width_eligibility": "f16 KV at n_q=1 (gv_min_nq=2 routes n_q=1 to fattn-vec, n_q>=2 to gv), or non-gv heads / prefill n_q > 16",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "fattn.cu switches VEC (n_q<=1..2) -> TILE -> MMA_F16 (Q->ne[1] >= CDNA_D256_MMA_MIN_ROWS=9); launch_fattn wave-efficiency search picks parallel_blocks from ntiles_dst(n_q), shifting KV chunk boundaries and LSE combine order",
        "atomic_hazard": "none (ordered parallel_blocks combine / stream-K fixup)",
        "deterministic_fix": "within-width deterministic; for f16 KV n_q=1 vs verify, GGML_CUDA_FA_GQA_VERIFY_MIN_NQ=1 aligns kernel family",
        "c21_source_refs": [
            "ggml/src/ggml-cuda/fattn-common.cuh:1514-1594",
            "ggml/src/ggml-cuda/fattn.cu:645-777",
        ],
        "c26_c27_source_refs": [
            "ggml/src/ggml-cuda/fattn.cu:645-777",
            "ggml/src/ggml-cuda/fattn-common.cuh:1513-1612",
        ],
    },
    "CPU_MATMUL_WIDTH_ROUTE": {
        "kernel_family": "ggml-cpu / IQK / llamafile width-dependent GEMV vs GEMM dispatch (generic-vecdot vs batched tile)",
        "device": "EPYC Zen 5 CPU",
        "width_eligibility": "n=1 (rowexact_n=1 / vec_dot) vs n>=2 (batched GEMM / IQK multi-column kernel)",
        "within_width_deterministic_c21": True,
        "within_width_deterministic_c26_c27": True,
        "cross_width_invariant": False,
        "reduction_geometry": "fixed-thread chunk assignment is within-width bit-exact at np=1, but n=1 vs n>=2 switches vec_dot/GEMM tile and K-reduction order (localized to node_13 blk.0.attn_qkv.weight in CH-31-DEF1)",
        "atomic_hazard": "none (no float atomics in CPU matmul)",
        "deterministic_fix": "within-width deterministic at np=1; rowexact_n=4 fixed route eliminates cross-width diff in CH-31-DEF1",
        "c21_source_refs": ["ggml/src/ggml-cpu/ggml-cpu.c:620", "ggml/src/ggml-cpu/ggml-cpu.c:754"],
        "c26_c27_source_refs": ["ggml/src/ggml-cpu/ggml-cpu.c:620", "ggml/src/ggml-cpu/ggml-cpu.c:754"],
    },
    "CPU_CONCURRENT_KV_LAYOUT": {
        "kernel_family": "llama_kv_cache::find_slot / get_n_kv physical KV-cell hole placement under np>=4 concurrent rollback",
        "device": "EPYC Zen 5 CPU",
        "width_eligibility": "np >= 2 concurrent slots with variable-depth speculative seq_rm rollback",
        "within_width_deterministic_c21": False,
        "within_width_deterministic_c26_c27": False,
        "cross_width_invariant": False,
        "reduction_geometry": "HTTP arrival timing + rollback depth creates timing-dependent KV-cell holes and different physical cell order / n_kv padding -> softmax/FA accumulation order shifts",
        "atomic_hazard": "none (state/layout timing hazard, not kernel atomics)",
        "deterministic_fix": "fresh server or seq_rm + defrag per identity request (gate-side control)",
        "c21_source_refs": ["src/llama-kv-cache.cpp:916", "src/llama-kv-cache.cpp:1322"],
        "c26_c27_source_refs": ["src/llama-kv-cache.cpp:916", "src/llama-kv-cache.cpp:1322"],
    },
}

# Prompt literals from ak-determ-knob-gpu-r2-20261122/job.py:49-58
DETERM_KNOB_R2_PROMPTS: tuple[str, ...] = (
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "The history of the Roman Empire can be divided into several periods. The first",
    "#include <stdio.h>\n\n/* Parse a CSV line into fields. */\nint parse_csv(const char *line, char **fields, int max_fields) {\n",
    "Photosynthesis is the process by which green plants convert light energy into chemical energy. In the first stage,",
    "import numpy as np\n\ndef softmax(x, axis=-1):\n",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "SELECT customer_id, SUM(amount) AS total\nFROM orders\n",
    "The three laws of thermodynamics state that",
)

LONG_CTX_OFFSETS: tuple[int, ...] = (0, 14000, 28000, 42000, 56000, 70000)
LONG_CTX_WIN_CHARS = 28000
LONG_CTX_SUFFIX = (
    "\n\nSummarize the section above in detail, then list every command-line option it mentions."
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_float(val: float | None, sig: int = 6) -> float | None:
    """Format a float to bounded significant digits so serialized JSON stays clean."""
    if val is None:
        return None
    if val == 0.0:
        return 0.0
    return float(f"{val:.{sig}g}")


def reconstruct_c26_champion_prompt(n_words: int) -> str:
    """Exact mirror of run_step37a_det_27b_smoke.py::make_prompt(n_words)."""
    chunk = (
        "Section {i}: struct Tile {{ float acc[8]; int idx[8]; }}; "
        "void fn_{i}(float* y, const float* x) {{ y[0] += x[0] * 0.25f; }}\n"
    )
    parts = ["Review these C++20 kernel tiles and write a concise optimization summary:\n"]
    i = 0
    while len(" ".join(parts).split()) < n_words:
        parts.append(chunk.format(i=i))
        i += 1
    parts.append("\nSummarize the optimization plan in 6 bullet points.")
    return "".join(parts)


def reconstruct_long_ctx_prompts(
    corpus_text: str,
    offsets: Sequence[int] = LONG_CTX_OFFSETS,
    win_chars: int = LONG_CTX_WIN_CHARS,
    suffix: str = LONG_CTX_SUFFIX,
) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for idx, off in enumerate(offsets):
        text = corpus_text[off : off + win_chars] + suffix
        prompts.append(
            {
                "prompt_idx": idx,
                "offset": off,
                "chars": len(text),
                "prompt_sha": sha256_text(text),
                "holdout_status": "held_out_later_prompt" if idx >= 4 else "primary_diagnostic",
            }
        )
    return prompts


def compare_token_sequences(seq_a: Sequence[int | str], seq_b: Sequence[int | str]) -> dict[str, Any]:
    """Compare two generated token-ID sequences and locate the first divergence."""
    n_min = min(len(seq_a), len(seq_b))
    for k in range(n_min):
        if seq_a[k] != seq_b[k]:
            return {
                "exact_match": False,
                "first_diff_token_idx": k,
                "tok_a": seq_a[k],
                "tok_b": seq_b[k],
                "prefix_match_len": k,
                "len_a": len(seq_a),
                "len_b": len(seq_b),
            }
    if len(seq_a) != len(seq_b):
        return {
            "exact_match": False,
            "first_diff_token_idx": n_min,
            "tok_a": seq_a[n_min] if len(seq_a) > n_min else None,
            "tok_b": seq_b[n_min] if len(seq_b) > n_min else None,
            "prefix_match_len": n_min,
            "len_a": len(seq_a),
            "len_b": len(seq_b),
        }
    return {
        "exact_match": True,
        "first_diff_token_idx": None,
        "tok_a": None,
        "tok_b": None,
        "prefix_match_len": n_min,
        "len_a": len(seq_a),
        "len_b": len(seq_b),
    }


def compare_sha_repeats(shas: Sequence[str]) -> dict[str, Any]:
    """Summarize fixed-width repeat identity across output SHAs."""
    n_runs = len(shas)
    unique_shas = sorted(set(shas))
    n_pairs = n_runs * (n_runs - 1) // 2
    pairwise_mismatches = sum(1 for a, b in itertools.combinations(shas, 2) if a != b)
    mismatches_vs_first = sum(1 for s in shas[1:] if s != shas[0]) if n_runs > 1 else 0
    return {
        "n_runs": n_runs,
        "n_pairs": n_pairs,
        "unique_shas": unique_shas,
        "n_unique_shas": len(unique_shas),
        "mismatches_vs_first": mismatches_vs_first,
        "pairwise_mismatches": pairwise_mismatches,
        "within_width_variation_detected": len(unique_shas) > 1,
    }


_CB_EVAL_KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")


def parse_cb_eval_log(text: str) -> list[dict[str, Any]]:
    """Parse LLAMA_NODE_HASH_LOG / cb_eval node-hash lines into ordered records.

    Accepts lines containing ``node=<name>`` and ``sha256=<hex>`` (or ``hash=<hex>``),
    plus optional ``step=<int>``, ``idx=<int>``, ``op=<op_name>``, ``shape=<dims>``.
    """
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines()):
        pairs = dict(_CB_EVAL_KV_RE.findall(raw))
        node = pairs.get("node") or pairs.get("name")
        digest = pairs.get("sha256") or pairs.get("hash")
        if not node or not digest:
            continue
        rec: dict[str, Any] = {
            "line_no": line_no,
            "step": int(pairs["step"]) if "step" in pairs and pairs["step"].isdigit() else 0,
            "idx": int(pairs["idx"]) if "idx" in pairs and pairs["idx"].isdigit() else len(records),
            "node": node,
            "op": pairs.get("op", "UNKNOWN_OP"),
            "sha256": digest,
        }
        if "shape" in pairs:
            rec["shape"] = pairs["shape"]
        records.append(rec)
    return records


def compare_node_hash_traces(
    trace_a: Sequence[dict[str, Any]],
    trace_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare two ordered cb_eval node-hash traces and locate the first differing op."""
    n_min = min(len(trace_a), len(trace_b))
    first_diff: dict[str, Any] | None = None
    n_differing = 0
    for i in range(n_min):
        a = trace_a[i]
        b = trace_b[i]
        same_node = a.get("node") == b.get("node") and a.get("op") == b.get("op")
        same_hash = a.get("sha256") == b.get("sha256")
        if not (same_node and same_hash):
            n_differing += 1
            if first_diff is None:
                node_name = a.get("node") if a.get("node") == b.get("node") else f"{a.get('node')}|{b.get('node')}"
                op_name = a.get("op") if a.get("op") == b.get("op") else f"{a.get('op')}|{b.get('op')}"
                first_diff = {
                    "first_different_op": f"{node_name} ({op_name})",
                    "first_different_node": node_name,
                    "first_different_op_type": op_name,
                    "first_different_step": a.get("step"),
                    "first_different_idx": i,
                    "sha256_a": a.get("sha256"),
                    "sha256_b": b.get("sha256"),
                }
    if first_diff is None and len(trace_a) != len(trace_b):
        n_differing += abs(len(trace_a) - len(trace_b))
        extra = trace_a[n_min] if len(trace_a) > n_min else trace_b[n_min]
        first_diff = {
            "first_different_op": f"{extra.get('node')} ({extra.get('op', 'LENGTH_MISMATCH')})",
            "first_different_node": extra.get("node"),
            "first_different_op_type": extra.get("op", "LENGTH_MISMATCH"),
            "first_different_step": extra.get("step"),
            "first_different_idx": n_min,
            "sha256_a": trace_a[n_min].get("sha256") if len(trace_a) > n_min else None,
            "sha256_b": trace_b[n_min].get("sha256") if len(trace_b) > n_min else None,
        }
    if first_diff is None:
        return {
            "exact_match": True,
            "first_different_op": None,
            "first_different_node": None,
            "first_different_op_type": None,
            "first_different_step": None,
            "first_different_idx": None,
            "n_nodes_compared": n_min,
            "n_nodes_differing": 0,
        }
    return {
        "exact_match": False,
        **first_diff,
        "n_nodes_compared": n_min,
        "n_nodes_differing": n_differing,
    }


def classify_replay(
    repeat_pair: dict[str, Any],
    width_pair: dict[str, Any],
    missing_inputs: Sequence[str],
) -> str:
    """Classify a replay strictly separating within-width vs cross-width effects."""
    rep_eval = repeat_pair.get("status") == "evaluated"
    wid_eval = width_pair.get("status") == "evaluated"
    if not rep_eval and not wid_eval:
        return "insufficient_inputs"
    rw = bool(repeat_pair.get("within_width_variation_detected")) if rep_eval else None
    ww = bool(width_pair.get("width_dependent_difference_detected")) if wid_eval else None
    if rw is True and ww is True:
        return "within_width_plus_cross_width_confounded"
    if rw is True:
        return "within_width_nondeterminism"
    if ww is True and rw is False:
        return "width_dependent_route_difference"
    if ww is True and rw is None:
        return "width_dependent_uncontrolled_repeat"
    if rw is False and (ww is False or ww is None):
        return "deterministic_exact_match"
    if missing_inputs:
        return "insufficient_inputs"
    return "deterministic_exact_match"


_DISPATCH_WITNESS_PATTERNS = (
    "ggml_cuda_q8_skinny:",
    "ggml_cuda_q8_mf:",
    "ggml_cuda_q8pc:",
    "ggml_cuda_q8ip:",
    "[ggml_cuda_q8ip]",
    "ggml_cuda_fattn_gqa_verify:",
    "ggml_cuda_fa_ck:",
    "ggml_cuda_gdn_chunked:",
    "GDN_FUSED:",
    "GDN_FUSED_COLS:",
    "ggml_cuda_ak_tf2:",
    "ggml_cuda_top_k_fast:",
    "ggml_cuda_h20:",
)


def extract_dispatch_witnesses(log_paths: Sequence[Path]) -> list[str]:
    """Extract unique kernel dispatch witness markers from retained logs (sanitized)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for path in log_paths:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for raw_line in text.splitlines():
            for pat in _DISPATCH_WITNESS_PATTERNS:
                idx = raw_line.find(pat)
                if idx != -1:
                    cleaned = raw_line[idx:].strip()
                    if "/tmp/" in cleaned:
                        cleaned = cleaned.replace("/tmp/", "<scratch>/")
                    if cleaned not in seen:
                        seen.add(cleaned)
                        ordered.append(cleaned)
                    break
    return ordered


def resolve_reduction_route(
    *,
    device: str,
    era: str,
    env: dict[str, str],
    widths: Sequence[int],
    kv_type: str = "q8_0",
    dispatch_witnesses: Sequence[str] | None = None,
    route_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a source-grounded ``reduction_route`` descriptor for a replay."""
    active_ids: list[str] = list(route_ids) if route_ids else []
    if not active_ids:
        if device.lower().startswith("cpu"):
            active_ids = ["CPU_MATMUL_WIDTH_ROUTE"]
            if env.get("CONCURRENT_NP", "1") != "1":
                active_ids.append("CPU_CONCURRENT_KV_LAYOUT")
        else:
            active_ids.append("GGML_CUDA_MUL_MAT_CASCADE")
            if env.get("GGML_HIP_Q8_MF", "0") == "6" and env.get("GGML_HIP_Q8_MF_INPLACE", "0") != "0":
                active_ids.append("Q8_MF6_AND_Q8_PC")
            elif env.get("GGML_HIP_Q8_MF", "0") in ("3", "6") and env.get("GGML_HIP_Q8_MF_INPLACE", "0") == "0":
                active_ids.append("Q8_MF3")
            if env.get("GGML_HIP_Q8_SKINNY", "1") != "0" and any(w >= 5 for w in widths):
                active_ids.append("Q8_SKINNY")
            if env.get("GGML_HIP_Q8_WVSK", "1") != "0" and any(w >= 5 for w in widths):
                active_ids.append("Q8_WVSK")
            if any(w <= 8 for w in widths):
                active_ids.append("MMVQ")
            if any(w > 8 for w in widths):
                active_ids.append("MMQ")
            if env.get("GGML_HIP_VATTN_RF", "0") == "7" and kv_type == "q8_0":
                active_ids.append("FATTN_GV_RF7")
            else:
                active_ids.append("FATTN_VEC_TILE_MMA")

    atomic_sources: list[str] = []
    det_barriers: list[str] = []
    cross_width_transitions: list[str] = []
    source_refs: list[str] = []

    is_c26_plus = era in ("c26", "c27", "c26_c27")
    skinny_on = env.get("GGML_HIP_Q8_SKINNY", "1") != "0"
    skinny_det = env.get("GGML_HIP_Q8_SKINNY_DET", "1" if is_c26_plus else "0") != "0"
    mf6_on = env.get("GGML_HIP_Q8_MF", "0") == "6" and env.get("GGML_HIP_Q8_MF_INPLACE", "0") != "0"
    mf_det = env.get("GGML_HIP_Q8_MF_DET", "1" if is_c26_plus else "0") != "0"
    ggml_det = env.get("GGML_DETERMINISTIC", "0") != "0"

    if "Q8_SKINNY" in active_ids:
        if skinny_on and not (skinny_det or ggml_det):
            atomic_sources.append("mmq-q8-skinny.cu unsafeAtomicAdd stream-K wave flush (M=5..16, <=6 MiB)")
        elif skinny_on and skinny_det:
            det_barriers.append("GGML_HIP_Q8_SKINNY_DET=1 last-CTA agent-scope ticket barrier (mmq-q8-skinny.cu:270-325)")
    if "Q8_MF6_AND_Q8_PC" in active_ids:
        if mf6_on and not (mf_det or ggml_det):
            atomic_sources.append("mmq-q8-mf.cu V5/I8PC unsafeAtomicAdd split half-tile flush (GGML_HIP_Q8_MF=6)")
        elif mf6_on and mf_det:
            det_barriers.append("GGML_HIP_Q8_MF_DET=1 q8mf6_det_epilogue agent-scope ticket barrier (mmq-q8-mf.cu:2018-2093)")
    if ggml_det:
        det_barriers.append("GGML_DETERMINISTIC=1 (fixed WG-order V5 ticket + skinny disabled + rocblas_atomics_not_allowed)")

    sorted_w = sorted(set(widths))
    if len(sorted_w) >= 2:
        lo_w, hi_w = sorted_w[0], sorted_w[-1]
        if device.lower().startswith("cpu"):
            cross_width_transitions.append(
                f"CPU width {lo_w} vs {hi_w}: generic-vecdot (n=1) -> batched matmul/IQK tile (n>={hi_w})"
            )
        else:
            if lo_w <= 4 and hi_w >= 5:
                cross_width_transitions.append(
                    f"GPU Q8_0 <=6 MiB width {lo_w}->{hi_w}: MMVQ (nwarps=4/8 at n=1, 2 at n=2..4) -> Q8_SKINNY (M=5..16)"
                )
            if lo_w == 1 and hi_w >= 2:
                cross_width_transitions.append(
                    f"GPU MMVQ width 1->{hi_w}: calc_nwarps changes K-split (n=1: nwarps=8/4 -> n=2..4: nwarps=2 -> n=5..8: nwarps=1)"
                )
            if "FATTN_GV_RF7" in active_ids and hi_w >= 3:
                cross_width_transitions.append(
                    f"GPU VATTN_RF=7 width {lo_w}->{hi_w}: R=gqa*G changes nrt=ceil(R/16) (1->2->3), mt (1->2->3 at n_kv>=16384), wg_per_cu (2->1), and n_splits"
                )
            elif "FATTN_VEC_TILE_MMA" in active_ids:
                cross_width_transitions.append(
                    f"GPU FA width {lo_w}->{hi_w}: fattn_vec / fattn_tile / gv switch and parallel_blocks(ntiles_dst) split change"
                )

    for rid in active_ids:
        entry = REDUCTION_ROUTE_CATALOG.get(rid)
        if not entry:
            continue
        refs = entry["c26_c27_source_refs"] if is_c26_plus else entry["c21_source_refs"]
        for ref in refs:
            if ref not in source_refs:
                source_refs.append(ref)

    return {
        "device": device,
        "era": era,
        "kv_type": kv_type,
        "widths_evaluated": sorted_w,
        "active_routes": active_ids,
        "atomic_nondeterminism_sources": atomic_sources,
        "deterministic_barriers_active": det_barriers,
        "cross_width_route_transitions": cross_width_transitions,
        "source_refs": source_refs,
        "dispatch_witnesses": list(dispatch_witnesses or []),
    }


def _provenance(row_id: str, commit: str | None, artifact_ref: str, receipt_sha256: str | None) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "commit": commit,
        "artifact_ref": artifact_ref,
        "receipt_sha256": receipt_sha256,
    }


def replay_c26_champion_smoke(
    smoke_json: Path,
    log_paths: Sequence[Path] | None = None,
) -> list[dict[str, Any]]:
    """Replay durable C26+ 27B architect_critic champion smoke (d4k & d16k, DET on/off, p00 vs p50)."""
    if not smoke_json.is_file():
        return [
            {
                "replay_id": "c26_27b_champ_smoke_missing",
                "title": "C26+ 27B architect_critic champion smoke",
                "prompt_sha": None,
                "repeat_pair": {"status": "missing_inputs"},
                "width_pair": {"status": "missing_inputs"},
                "first_different_op": None,
                "reduction_route": resolve_reduction_route(
                    device="MI210", era="c26", env={}, widths=[1, 8], kv_type="q8_0"
                ),
                "classification": "insufficient_inputs",
                "missing_inputs": ["c26_step37a_det_27b_champion_smoke_json_missing"],
                "holdout_status": "primary_diagnostic",
                "provenance": _provenance("c26_step37a_det_27b_champion_smoke", "858ab4376", "missing", None),
            }
        ]

    data = json.loads(smoke_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(smoke_json)
    by_arm = {arm["arm"]: arm for arm in data.get("arms", [])}
    witnesses = extract_dispatch_witnesses(log_paths or [])
    artifact_ref = "repos/epyc-inference-research/data/c26-campaign-20261130/c26_step37a_det_27b_champion_smoke.json"

    prompt_specs = (
        ("d16k", 6200, "primary_diagnostic"),
        ("d4k", 1500, "primary_diagnostic"),
    )
    replays: list[dict[str, Any]] = []
    for depth_key, n_words, holdout in prompt_specs:
        prompt_text = reconstruct_c26_champion_prompt(n_words)
        p_sha = sha256_text(prompt_text)

        for det_flag, det_label in ((1, "det_on"), (0, "det_off")):
            arm_p00 = by_arm.get(f"{det_label}_p00")
            arm_p50 = by_arm.get(f"{det_label}_p50")
            if not arm_p00 or not arm_p50:
                continue
            d_p00 = arm_p00["depths"][depth_key]
            d_p50 = arm_p50["depths"][depth_key]
            shas_p00 = [r["sha"] for r in d_p00["runs"]]
            shas_p50 = [r["sha"] for r in d_p50["runs"]]
            rep_p00 = compare_sha_repeats(shas_p00)
            rep_p50 = compare_sha_repeats(shas_p50)

            within_var = rep_p00["within_width_variation_detected"] or rep_p50["within_width_variation_detected"]
            repeat_pair = {
                "status": "evaluated",
                "arm_a": f"{det_label}_p00 ({depth_key}, M=8 full verify)",
                "arm_b": f"{det_label}_p50 ({depth_key}, M=1..7 truncated verify)",
                "prompt_n": d_p00["runs"][0]["prompt_n"],
                "n_predict": d_p00["runs"][0]["pred_n"],
                "full_width_p00": {
                    **rep_p00,
                    "draft_n": d_p00["runs"][0]["draft_n"],
                    "draft_acc": d_p00["runs"][0]["draft_acc"],
                    "mean_tg_tps": d_p00["mean_tg"],
                },
                "truncated_width_p50": {
                    **rep_p50,
                    "draft_n": d_p50["runs"][0]["draft_n"],
                    "draft_acc": d_p50["runs"][0]["draft_acc"],
                    "mean_tg_tps": d_p50["mean_tg"],
                },
                "within_width_variation_detected": within_var,
            }

            cross_pairs_total = len(shas_p00) * len(shas_p50)
            cross_pairs_diff = sum(1 for a in shas_p00 for b in shas_p50 if a != b)
            width_diff = set(shas_p00) != set(shas_p50) or cross_pairs_diff > 0
            width_pair = {
                "status": "evaluated",
                "arm_narrow": f"{det_label}_p50 (p_min=0.50, mean_draft_n={round(sum(r['draft_n'] for r in d_p50['runs'])/len(d_p50['runs']), 1)})",
                "arm_wide": f"{det_label}_p00 (p_min=0.0, mean_draft_n={round(sum(r['draft_n'] for r in d_p00['runs'])/len(d_p00['runs']), 1)})",
                "width_narrow": "M in 1..7 (DFlash2 p_min=0.50 truncated verify)",
                "width_wide": "M=8 (DFlash2 p_min=0.0 full-block verify)",
                "unique_shas_narrow": rep_p50["unique_shas"],
                "unique_shas_wide": rep_p00["unique_shas"],
                "cross_pairs_differing": cross_pairs_diff,
                "cross_pairs_total": cross_pairs_total,
                "width_dependent_difference_detected": width_diff,
                "first_diff_token_idx": None,
            }

            missing = [
                "cb_eval_node_hash_trace",
                "per_token_logits_and_ids_not_retained",
                "width_1_nospec_arm_not_in_champion_smoke",
            ]
            cls = classify_replay(repeat_pair, width_pair, missing)
            env = {
                "GGML_HIP_Q8_MF": "6",
                "GGML_HIP_Q8_MF_INPLACE": "1",
                "GGML_HIP_I8PC": "1",
                "GGML_HIP_Q8_SKINNY": "1",
                "GGML_HIP_Q8_SKINNY_DET": str(det_flag),
                "GGML_HIP_Q8_MF_DET": str(det_flag),
                "GGML_HIP_VATTN_RF": "7",
            }
            route = resolve_reduction_route(
                device="MI210",
                era="c26",
                env=env,
                widths=[1, 4, 8],
                kv_type="q8_0",
                dispatch_witnesses=witnesses,
                route_ids=[
                    "GGML_CUDA_MUL_MAT_CASCADE",
                    "Q8_MF6_AND_Q8_PC",
                    "Q8_SKINNY",
                    "MMVQ",
                    "FATTN_GV_RF7",
                ],
            )
            replays.append(
                {
                    "replay_id": f"c26_27b_champ_{depth_key}_{det_label}",
                    "title": f"C26+ 27B DFlash2 champion {depth_key} (p={d_p00['runs'][0]['prompt_n']}) {det_label}: fixed-width repeat & p00-vs-p50 cross-width",
                    "prompt_sha": p_sha,
                    "repeat_pair": repeat_pair,
                    "width_pair": width_pair,
                    "first_different_op": None,
                    "reduction_route": route,
                    "classification": cls,
                    "missing_inputs": missing,
                    "holdout_status": holdout,
                    "provenance": _provenance(
                        "c26_step37a_det_27b_champion_smoke",
                        "858ab4376+50154e299",
                        artifact_ref,
                        receipt_sha,
                    ),
                }
            )
    return replays


def replay_longctx_bisect_and_g3(
    bisect_result_json: Path,
    long_ctx_txt: Path | None = None,
    g3_result_json: Path | None = None,
    g3_results_jsonl: Path | None = None,
    g3_log_paths: Sequence[Path] | None = None,
) -> list[dict[str, Any]]:
    """Replay GPU-27B-LONGCTX-SECOND-NONDET (ak-27b-longctx-nondet-bisect + g3 trigger)."""
    if not bisect_result_json.is_file():
        return []

    bisect = json.loads(bisect_result_json.read_text(encoding="utf-8"))
    bisect_sha = sha256_file(bisect_result_json)
    prompt_meta: list[dict[str, Any]] = []
    corpus_sha: str | None = None
    if long_ctx_txt and long_ctx_txt.is_file():
        corpus_text = long_ctx_txt.read_text(encoding="utf-8")
        corpus_sha = sha256_text(corpus_text)
        prompt_meta = reconstruct_long_ctx_prompts(corpus_text)

    # Verify g3 OFF vs OFF2 overlap with bisect BASE tokens_sha
    g3_overlap_matches = 0
    g3_off_vs_off2_diff_prompts: list[int] = []
    g3_sha: str | None = None
    if g3_result_json and g3_result_json.is_file():
        g3_sha = sha256_file(g3_result_json)
    g3_shas_by_prompt: dict[int, dict[str, str]] = {}
    if g3_results_jsonl and g3_results_jsonl.is_file():
        for line in g3_results_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "identity" or "output_sha" in rec:
                p_idx = int(rec["prompt"])
                g3_shas_by_prompt.setdefault(p_idx, {})[rec["arm"]] = rec["output_sha"]
        for p_idx, arms in sorted(g3_shas_by_prompt.items()):
            if "OFF" in arms and "OFF2" in arms and arms["OFF"] != arms["OFF2"]:
                g3_off_vs_off2_diff_prompts.append(p_idx)

    witnesses = extract_dispatch_witnesses(g3_log_paths or [])

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for unit in bisect.get("units", []):
        by_arm.setdefault(unit["arm"], []).append(unit)
    for arm in by_arm:
        by_arm[arm].sort(key=lambda u: u["run"])

    base_units = by_arm.get("BASE", [])
    skinny0_units = by_arm.get("SKINNY0", [])
    for p_idx in range(6):
        base_set = {u["req"][p_idx]["tokens_sha"] for u in base_units}
        if p_idx in g3_shas_by_prompt:
            if any(sha in base_set for sha in g3_shas_by_prompt[p_idx].values()):
                g3_overlap_matches += 1

    replays: list[dict[str, Any]] = []
    for p_idx in range(6):
        p_info = prompt_meta[p_idx] if p_idx < len(prompt_meta) else None
        p_sha = p_info["prompt_sha"] if p_info else None
        holdout = p_info["holdout_status"] if p_info else ("held_out_later_prompt" if p_idx >= 4 else "primary_diagnostic")

        base_shas = [u["req"][p_idx]["tokens_sha"] for u in base_units]
        skinny0_shas = [u["req"][p_idx]["tokens_sha"] for u in skinny0_units]
        rep_base = compare_sha_repeats(base_shas)
        rep_skinny0 = compare_sha_repeats(skinny0_shas)

        other_arms_summary: dict[str, dict[str, Any]] = {}
        for arm_name in ("GDNCH0", "H20OFF", "GVSPLIT1"):
            arm_units = by_arm.get(arm_name, [])
            if arm_units:
                arm_shas = [u["req"][p_idx]["tokens_sha"] for u in arm_units]
                other_arms_summary[arm_name] = compare_sha_repeats(arm_shas)

        skinny0_matches_any_base = skinny0_shas[0] in set(base_shas) if skinny0_shas else False
        any_skinny_on_diverged = rep_base["within_width_variation_detected"] or any(
            arm_rep["within_width_variation_detected"] for arm_rep in other_arms_summary.values()
        )

        repeat_pair = {
            "status": "evaluated",
            "arm_a": "BASE (GGML_HIP_Q8_MF_INPLACE=0, GGML_HIP_Q8_SKINNY=1 atomic)",
            "arm_b": "SKINNY0 (GGML_HIP_Q8_MF_INPLACE=0, GGML_HIP_Q8_SKINNY=0 fallback)",
            "width_label": "DFlash2 n_max=7 verify (M=1..8, np=1, 28k-char prompt)",
            "base_atomic_repeat": rep_base,
            "skinny0_control_repeat": rep_skinny0,
            "other_bisect_arms": other_arms_summary,
            "skinny0_vs_base_same_width_route_diff": not skinny0_matches_any_base,
            "g3_off_vs_off2_diverged": p_idx in g3_off_vs_off2_diff_prompts,
            "base_within_width_variation_detected": rep_base["within_width_variation_detected"],
            "any_skinny_on_arm_diverged": any_skinny_on_diverged,
            "within_width_variation_detected": any_skinny_on_diverged,
            "cleared_by_skinny0": not rep_skinny0["within_width_variation_detected"],
        }
        width_pair = {
            "status": "missing_inputs",
            "arm_narrow": None,
            "arm_wide": "BASE / SKINNY0 (DFlash2 verify M=1..8)",
            "width_narrow": None,
            "width_wide": "M=1..8",
            "width_dependent_difference_detected": None,
            "reason": "GPU-27B-LONGCTX-SECOND-NONDET bisect ran fixed-width DFlash2 verify arms only; no paired width-1 (nospec) arm was executed on these 6 28k-char prompts",
        }
        missing = [
            "width_1_nospec_arm_not_run_in_bisect",
            "cb_eval_node_hash_trace",
            "per_token_logits_and_ids_not_retained",
        ]
        if p_sha is None:
            missing.append("long_ctx_prompt_bytes_missing")

        cls = classify_replay(repeat_pair, width_pair, missing)
        route = resolve_reduction_route(
            device="MI210",
            era="c22",
            env={
                "GGML_HIP_Q8_MF": "6",
                "GGML_HIP_Q8_MF_INPLACE": "0",
                "GGML_HIP_Q8_SKINNY": "1",
                "GGML_HIP_Q8_SKINNY_DET": "0",
                "GGML_HIP_Q8_WVSK_MAX": "16",
            },
            widths=[1, 5, 8],
            kv_type="q8_0",
            dispatch_witnesses=witnesses,
            route_ids=[
                "GGML_CUDA_MUL_MAT_CASCADE",
                "Q8_MF3",
                "Q8_WVSK",
                "Q8_SKINNY",
                "MMVQ",
                "FATTN_VEC_TILE_MMA",
            ],
        )
        replays.append(
            {
                "replay_id": f"longctx_28k_bisect_p{p_idx}",
                "title": f"GPU-27B-LONGCTX-SECOND-NONDET 28k-char prompt {p_idx} (offset={LONG_CTX_OFFSETS[p_idx]}): BASE vs SKINNY0 4-run bisect",
                "prompt_sha": p_sha,
                "corpus_sha256": corpus_sha,
                "repeat_pair": repeat_pair,
                "width_pair": width_pair,
                "first_different_op": None,
                "reduction_route": route,
                "classification": cls,
                "missing_inputs": missing,
                "holdout_status": holdout,
                "provenance": {
                    **_provenance("ak-27b-longctx-nondet-bisect-gpu-20261125", "de93797dc", "out/RESULT.json", bisect_sha),
                    "trigger_row_id": "ak-c22-df2-devhandoff-gate-gpu-20261125-g3",
                    "trigger_receipt_sha256": g3_sha,
                    "g3_bisect_prompt_sha_overlap_count": g3_overlap_matches,
                },
            }
        )
    return replays


def _load_noise_pass_tokens(results_jsonl: Path) -> dict[str, dict[int, list[int]]]:
    """Load pass -> {prompt_idx: token_ids} from spec-id-noise results.jsonl."""
    out: dict[str, dict[int, list[int]]] = {}
    if not results_jsonl.is_file():
        return out
    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pass_name = rec.get("pass")
        if not pass_name:
            continue
        for req in rec.get("reqs", []):
            p_idx = int(req["prompt"])
            out.setdefault(pass_name, {})[p_idx] = req.get("tokens", [])
    return out


def _compare_pass_pair(
    tokens_a: dict[int, list[int]],
    tokens_b: dict[int, list[int]],
) -> dict[str, Any]:
    common = sorted(set(tokens_a.keys()) & set(tokens_b.keys()))
    first_diffs: list[dict[str, Any]] = []
    for p_idx in common:
        cmp = compare_token_sequences(tokens_a[p_idx], tokens_b[p_idx])
        if not cmp["exact_match"]:
            first_diffs.append(
                {
                    "prompt": p_idx,
                    "first_diff_token_idx": cmp["first_diff_token_idx"],
                    "tok_a": cmp["tok_a"],
                    "tok_b": cmp["tok_b"],
                }
            )
    earliest = min((d["first_diff_token_idx"] for d in first_diffs), default=None)
    return {
        "n_prompts": len(common),
        "n_diverged": len(first_diffs),
        "div_rate": round(len(first_diffs) / len(common), 4) if common else None,
        "earliest_first_diff_token_idx": earliest,
        "sample_divergences": first_diffs[:5],
    }


def replay_spec_id_noise_gpu(
    result_json: Path,
    results_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay ak-spec-id-noise-27b-dflash2-gpu-20261123 (NS1/NS2/NS4/M1/M2/M4a/M4b/SER/RED)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    prompts_sha = data.get("prompts_sha256")
    commit = data.get("commit", "37c3322d0")
    pairs = data.get("summary", {}).get("pairs", {})

    pass_tokens = _load_noise_pass_tokens(results_jsonl) if results_jsonl else {}

    def _pair_stats(pair_key: str, pa: str, pb: str) -> dict[str, Any]:
        if pa in pass_tokens and pb in pass_tokens:
            st = _compare_pass_pair(pass_tokens[pa], pass_tokens[pb])
        else:
            p = pairs.get(pair_key, {})
            divs = p.get("divergences", [])
            st = {
                "n_prompts": p.get("n_prompts", 64),
                "n_diverged": p.get("n_diverged", len(divs)),
                "div_rate": p.get("div_rate"),
                "earliest_first_diff_token_idx": min((d["k"] for d in divs if "k" in d), default=None),
                "sample_divergences": [
                    {"prompt": d.get("p"), "first_diff_token_idx": d.get("k"), "min_margin": d.get("min_margin")}
                    for d in divs[:5]
                ],
            }
        p_raw = pairs.get(pair_key, {})
        st["dl5_q99"] = clean_float(p_raw.get("dl5_q99"))
        st["dm_q99"] = clean_float(p_raw.get("dm_q99"))
        st["margin_class_hist"] = p_raw.get("margin_class_hist")
        return st

    ns1_ns2 = _pair_stats("NS1-NS2", "NS1", "NS2")
    ns1_ns4 = _pair_stats("NS1-NS4", "NS1", "NS4")
    m1_m2 = _pair_stats("M1-M2", "M1", "M2")
    m4a_m4b = _pair_stats("M4a-M4b", "M4a", "M4b")
    ns1_m1 = _pair_stats("NS1-M1", "NS1", "M1")
    m1_m4a = _pair_stats("M1-M4a", "M1", "M4a")

    # Replay A: nospec n=1 repeat (0/64 exact) vs np=4 cross-width (22/64)
    rep_ns = {
        "status": "evaluated",
        "arm_a": "NS1 (nospec, np=1, width=1)",
        "arm_b": "NS2 (nospec, np=1, width=1)",
        "width_label": "n=1 nospec",
        **ns1_ns2,
        "within_width_variation_detected": (ns1_ns2["n_diverged"] or 0) > 0,
    }
    wid_ns = {
        "status": "evaluated",
        "arm_narrow": "NS1 (nospec, np=1, width=1)",
        "arm_wide": "NS4 (nospec, np=4, concurrent width 1..4)",
        "width_narrow": "n=1 (np=1)",
        "width_wide": "n=1..4 (np=4)",
        **ns1_ns4,
        "width_dependent_difference_detected": (ns1_ns4["n_diverged"] or 0) > 0,
    }
    missing_ns = ["cb_eval_node_hash_trace", "ns4_repeat_launch_not_captured"]
    route_ns = resolve_reduction_route(
        device="MI210",
        era="c19",
        env={"GGML_HIP_Q8_SKINNY": "1", "GGML_HIP_Q8_SKINNY_DET": "0"},
        widths=[1, 4],
        kv_type="q8_0",
        route_ids=["GGML_CUDA_MUL_MAT_CASCADE", "MMVQ", "FATTN_VEC_TILE_MMA"],
    )

    # Replay B: spec verify repeat M1-M2 (20/64) + M4a-M4b (21/64) vs cross-width NS1-M1 (16/64) & M1-M4a (20/64)
    rep_spec = {
        "status": "evaluated",
        "arm_a": "M1 (DFlash2 verify, np=1, width=1..8)",
        "arm_b": "M2 (DFlash2 verify, np=1, width=1..8)",
        "width_label": "DFlash2 verify M=1..8",
        "m1_vs_m2": m1_m2,
        "m4a_vs_m4b": m4a_m4b,
        "within_width_variation_detected": (m1_m2["n_diverged"] or 0) > 0,
    }
    wid_spec = {
        "status": "evaluated",
        "arm_narrow": "NS1 (nospec, np=1, width=1)",
        "arm_wide": "M1 (DFlash2 verify, np=1, width=1..8) / M4a (np=4)",
        "width_narrow": "n=1",
        "width_wide": "M=1..8 (np=1) and np=4",
        "ns1_vs_m1": ns1_m1,
        "m1_vs_m4a": m1_m4a,
        "width_dependent_difference_detected": (ns1_m1["n_diverged"] or 0) > 0,
    }
    missing_spec = ["cb_eval_node_hash_trace", "atomic_free_skinny_arm_not_in_c19_row"]
    route_spec = resolve_reduction_route(
        device="MI210",
        era="c19",
        env={"GGML_HIP_Q8_SKINNY": "1", "GGML_HIP_Q8_SKINNY_DET": "0"},
        widths=[1, 8],
        kv_type="q8_0",
        route_ids=["GGML_CUDA_MUL_MAT_CASCADE", "Q8_SKINNY", "Q8_WVSK", "MMVQ", "FATTN_VEC_TILE_MMA"],
    )

    return [
        {
            "replay_id": "spec_id_noise_gpu_ns1_ns2_vs_ns4",
            "title": "27B MI210 nospec fixed-width repeat (NS1-NS2: 0/64) vs cross-width np=4 (NS1-NS4: 22/64)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_ns,
            "width_pair": wid_ns,
            "first_different_op": None,
            "reduction_route": route_ns,
            "classification": classify_replay(rep_ns, wid_ns, missing_ns),
            "missing_inputs": missing_ns,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise-27b-dflash2-gpu-20261123", commit, "out/RESULT.json", receipt_sha
            ),
        },
        {
            "replay_id": "spec_id_noise_gpu_m1_m2_vs_ns1_m1",
            "title": "27B MI210 DFlash2 verify repeat (M1-M2: 20/64) vs cross-width (NS1-M1: 16/64, M1-M4a: 20/64)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_spec,
            "width_pair": wid_spec,
            "first_different_op": None,
            "reduction_route": route_spec,
            "classification": classify_replay(rep_spec, wid_spec, missing_spec),
            "missing_inputs": missing_spec,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise-27b-dflash2-gpu-20261123", commit, "out/RESULT.json", receipt_sha
            ),
        },
    ]


def replay_spec_id_noise2_gpu(
    result_json: Path,
    results_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay SPEC-ID-NOISE-2 Arms A/B (ak-spec-id-noise2-27b-dflash2-gpu-20261124)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    prompts_sha = data.get("prompts_sha256")
    commit = data.get("commit", "98ff8a42a")
    summary = data.get("summary", {})
    arm_a = summary.get("arm_a", {})
    arm_b = summary.get("arm_b", {})
    pass_tokens = _load_noise_pass_tokens(results_jsonl) if results_jsonl else {}

    a_pairs: dict[str, Any] = {}
    for pa, pb in itertools.combinations(("A1", "A2", "A3", "A4"), 2):
        key = f"{pa}-{pb}"
        if pa in pass_tokens and pb in pass_tokens:
            a_pairs[key] = _compare_pass_pair(pass_tokens[pa], pass_tokens[pb])
        else:
            raw_p = arm_a.get("pairs", {}).get(key, {})
            a_pairs[key] = {
                "n_prompts": raw_p.get("n_prompts", 64),
                "n_diverged": raw_p.get("n_diverged"),
                "div_rate": raw_p.get("div_rate"),
            }

    b_pairs: dict[str, Any] = {}
    for pa, pb in itertools.combinations(("B1", "B2", "B3"), 2):
        key = f"{pa}-{pb}"
        if pa in pass_tokens and pb in pass_tokens:
            b_pairs[key] = _compare_pass_pair(pass_tokens[pa], pass_tokens[pb])
        else:
            raw_p = arm_b.get("pairs", {}).get(key, {})
            b_pairs[key] = {
                "n_prompts": raw_p.get("n_prompts", 64),
                "n_diverged": raw_p.get("n_diverged", 0),
                "div_rate": raw_p.get("div_rate", 0.0),
            }

    max_a_div = max((v["n_diverged"] for v in a_pairs.values() if v.get("n_diverged") is not None), default=0)
    max_b_div = max((v["n_diverged"] for v in b_pairs.values() if v.get("n_diverged") is not None), default=0)
    b_vs_a1 = arm_b.get("vs_A1", {})

    rep_a = {
        "status": "evaluated",
        "arm_a": "A1..A4 (C21 default GGML_HIP_Q8_SKINNY=1 atomic, 4 launches)",
        "arm_b": "all 6 pairwise launch pairs (A1..A4)",
        "width_label": "DFlash2 verify M=1..8 (np=1)",
        "pairs": a_pairs,
        "max_pair_diverged": max_a_div,
        "within_width_variation_detected": max_a_div > 0,
    }
    wid_missing = {
        "status": "missing_inputs",
        "arm_narrow": None,
        "arm_wide": "A1..A4 / B1..B3 (DFlash2 verify M=1..8)",
        "width_narrow": None,
        "width_wide": "M=1..8",
        "width_dependent_difference_detected": None,
        "reason": "SPEC-ID-NOISE-2 ran verify-only Arms A and B on C21; no width-1 nospec arm was included and Arm C (cb_eval LLAMA_NODE_HASH_LOG @ 38de04b3a) was never built or run",
    }
    missing_a = [
        "width_1_nospec_arm_not_run_in_noise2",
        "cb_eval_node_hash_trace",
        "spec_id_noise2_arm_c_38de04b3a_not_built_or_run",
    ]

    rep_b = {
        "status": "evaluated",
        "arm_a": "B1..B3 (C21 GGML_HIP_Q8_SKINNY=0 fallback, 3 launches)",
        "arm_b": "all 3 pairwise launch pairs (B1..B3)",
        "width_label": "DFlash2 verify M=1..8 (np=1)",
        "pairs": b_pairs,
        "max_pair_diverged": max_b_div,
        "cross_route_vs_A1_same_width": b_vs_a1,
        "within_width_variation_detected": max_b_div > 0,
    }
    missing_b = [
        "width_1_nospec_arm_not_run_in_noise2",
        "cb_eval_node_hash_trace",
        "spec_id_noise2_arm_c_38de04b3a_not_built_or_run",
    ]

    return [
        {
            "replay_id": "spec_id_noise2_gpu_arm_a_skinny_on",
            "title": "SPEC-ID-NOISE-2 Arm A (C21 98ff8a42a, Q8_SKINNY=1 atomic, 4 launches x 64 prompts)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_a,
            "width_pair": wid_missing,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c21",
                env={"GGML_HIP_Q8_SKINNY": "1", "GGML_HIP_Q8_SKINNY_DET": "0"},
                widths=[1, 5, 8],
                kv_type="q8_0",
                route_ids=["GGML_CUDA_MUL_MAT_CASCADE", "Q8_SKINNY", "Q8_WVSK", "MMVQ"],
            ),
            "classification": classify_replay(rep_a, wid_missing, missing_a),
            "missing_inputs": missing_a,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise2-27b-dflash2-gpu-20261124", commit, "out/RESULT.json", receipt_sha
            ),
        },
        {
            "replay_id": "spec_id_noise2_gpu_arm_b_skinny_off",
            "title": "SPEC-ID-NOISE-2 Arm B (C21 98ff8a42a, Q8_SKINNY=0 fallback, 3 launches x 64 prompts: 0/64 repeat, 16/64 vs A1)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_b,
            "width_pair": wid_missing,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c21",
                env={"GGML_HIP_Q8_SKINNY": "0"},
                widths=[1, 5, 8],
                kv_type="q8_0",
                route_ids=["GGML_CUDA_MUL_MAT_CASCADE", "Q8_WVSK", "MMVQ", "MMQ"],
            ),
            "classification": classify_replay(rep_b, wid_missing, missing_b),
            "missing_inputs": missing_b,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise2-27b-dflash2-gpu-20261124", commit, "out/RESULT.json", receipt_sha
            ),
        },
    ]


def replay_df2_launch_nondet(
    result_json: Path,
    results_jsonl: Path,
    corpus_txt: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay GPU-27B-DF2-LAUNCH-NONDET (ak-27b-df2-launch-nondet-gpu-20261121, ~7.4k prompt)."""
    if not result_json.is_file() or not results_jsonl.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    prompt_sha: str | None = None
    if corpus_txt and corpus_txt.is_file():
        prompt_sha = sha256_text(corpus_txt.read_text(encoding="utf-8")[:30000])

    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    arm_a = [r for r in rows if r.get("arm") == "A"]
    arm_c = [r for r in rows if r.get("arm") == "C"]
    a_seqs = [[p["id"] for p in r["positions"]] for r in arm_a]
    c_seqs = [[p["id"] for p in r["positions"]] for r in arm_c]

    a_pairs_diff = sum(1 for x, y in itertools.combinations(a_seqs, 2) if x != y)
    c_pairs_diff = sum(1 for x, y in itertools.combinations(c_seqs, 2) if x != y)
    a_vs_c_diffs = [compare_token_sequences(s, c_seqs[0]) for s in a_seqs] if c_seqs else []
    n_a_vs_c_diff = sum(1 for d in a_vs_c_diffs if not d["exact_match"])
    first_k = min((d["first_diff_token_idx"] for d in a_vs_c_diffs if not d["exact_match"]), default=None)

    stats = data.get("stats", {})
    repeat_pair = {
        "status": "evaluated",
        "arm_a": "Arm C (target-only, width=1, 6 fresh launches)",
        "arm_b": "Arm A (DFlash2 verify, width=1..8, 6 fresh launches)",
        "width_label": "width=1 vs DFlash2 verify (30k-char ~7.4k-token prompt, f16 KV)",
        "arm_c_width1": {
            "n_runs": len(c_seqs),
            "n_pairs": len(c_seqs) * (len(c_seqs) - 1) // 2,
            "pairwise_mismatches": c_pairs_diff,
            "max_pairwise_kld": clean_float(stats.get("C", {}).get("max_pairwise_kld")),
            "unimodal": stats.get("C", {}).get("unimodal"),
        },
        "arm_a_verify": {
            "n_runs": len(a_seqs),
            "n_pairs": len(a_seqs) * (len(a_seqs) - 1) // 2,
            "pairwise_mismatches": a_pairs_diff,
            "max_pairwise_kld": clean_float(stats.get("A", {}).get("max_pairwise_kld")),
            "unimodal": stats.get("A", {}).get("unimodal"),
        },
        "within_width_variation_detected": a_pairs_diff > 0 or c_pairs_diff > 0,
    }
    width_pair = {
        "status": "evaluated",
        "arm_narrow": "Arm C (target-only width=1, unimodal 0/15)",
        "arm_wide": "Arm A (DFlash2 verify width=1..8, bimodal 8/15)",
        "width_narrow": "n=1",
        "width_wide": "M=1..8",
        "n_verify_runs_differing_from_width1": n_a_vs_c_diff,
        "n_verify_runs_total": len(a_seqs),
        "first_diff_token_idx": first_k,
        "width_dependent_difference_detected": n_a_vs_c_diff > 0,
    }
    missing = ["cb_eval_node_hash_trace"]
    if prompt_sha is None:
        missing.append("long50k_prompt_corpus_missing")

    return [
        {
            "replay_id": "df2_launch_nondet_7k_arm_c_vs_arm_a",
            "title": "GPU-27B-DF2-LAUNCH-NONDET (C17, 7.4k prompt, f16 KV): width-1 target-only (0/15) vs DFlash2 verify (bimodal, first_diff k=4)",
            "prompt_sha": prompt_sha,
            "repeat_pair": repeat_pair,
            "width_pair": width_pair,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c17",
                env={"GGML_HIP_Q8_SKINNY": "1", "GGML_HIP_Q8_SKINNY_DET": "0"},
                widths=[1, 8],
                kv_type="f16",
                route_ids=["GGML_CUDA_MUL_MAT_CASCADE", "Q8_SKINNY", "MMVQ", "FATTN_VEC_TILE_MMA", "ROCBLAS_GEMM"],
            ),
            "classification": classify_replay(repeat_pair, width_pair, missing),
            "missing_inputs": missing,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-27b-df2-launch-nondet-gpu-20261121", "1b83c6967", "out/RESULT.json", receipt_sha
            ),
        }
    ]


def replay_determ_knob_r2(result_json: Path) -> list[dict[str, Any]]:
    """Replay GGML-DETERMINISTIC-KNOB r2 (ak-determ-knob-gpu-r2-20261122, fork bef2e4c7d)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    summary = data.get("summary", {})
    bundle_sha = sha256_text("\n---\n".join(DETERM_KNOB_R2_PROMPTS))

    aa_off_divs = summary.get("aa_off_divs", [])
    aa_on_divs = summary.get("aa_on_divs", [])
    on_off_divs = summary.get("on_off_divs", [])

    wid_missing = {
        "status": "missing_inputs",
        "arm_narrow": None,
        "arm_wide": "OFF / ON (DFlash2 verify M=1..8, V5I env)",
        "width_narrow": None,
        "width_wide": "M=1..8",
        "width_dependent_difference_detected": None,
        "reason": "ak-determ-knob-gpu-r2-20261122 evaluated fixed-width DFlash2 verify OFF vs ON only; no width-1 nospec arm was run",
    }
    missing = ["width_1_nospec_arm_not_run_in_determ_knob_r2", "cb_eval_node_hash_trace"]

    rep_off = {
        "status": "evaluated",
        "arm_a": "OFF (V5I GGML_HIP_Q8_MF=6 + Q8_SKINNY atomic, 3 launches x 8 prompts)",
        "arm_b": "OFF repeat launches",
        "width_label": "DFlash2 verify M=1..8 (f16 KV)",
        "aa_ratio_str": summary.get("aa_off"),
        "n_diverged": len(aa_off_divs),
        "earliest_first_diff_token_idx": min((d["k"] for d in aa_off_divs), default=None),
        "margin_range_nat": [
            round(min(d["margin"] for d in aa_off_divs), 6),
            round(max(d["margin"] for d in aa_off_divs), 6),
        ]
        if aa_off_divs
        else None,
        "within_width_variation_detected": len(aa_off_divs) > 0,
    }
    rep_on = {
        "status": "evaluated",
        "arm_a": "ON (GGML_DETERMINISTIC=1: V5 ticket + skinny off + rocblas_atomics_not_allowed, 3 launches x 8 prompts)",
        "arm_b": "ON repeat launches",
        "width_label": "DFlash2 verify M=1..8 (f16 KV)",
        "aa_ratio_str": summary.get("aa_on"),
        "n_diverged": len(aa_on_divs),
        "cross_route_on_vs_off_str": summary.get("on_vs_off"),
        "cross_route_on_vs_off_n_diverged": len(on_off_divs),
        "on_off_ms_round_ratio_ci95": summary.get("on_off_ms_round_ratio_ci95"),
        "within_width_variation_detected": len(aa_on_divs) > 0,
    }

    return [
        {
            "replay_id": "determ_knob_r2_off_atomic",
            "title": "GGML-DETERMINISTIC-KNOB r2 OFF arm (V5I + Q8_SKINNY atomics: 7/16 repeat divergence)",
            "prompt_sha": bundle_sha,
            "repeat_pair": rep_off,
            "width_pair": wid_missing,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c17",
                env={
                    "GGML_HIP_Q8_MF": "6",
                    "GGML_HIP_Q8_MF_INPLACE": "1",
                    "GGML_HIP_Q8_MF_DET": "0",
                    "GGML_HIP_Q8_SKINNY": "1",
                    "GGML_HIP_Q8_SKINNY_DET": "0",
                },
                widths=[1, 8],
                kv_type="f16",
                route_ids=["Q8_MF6_AND_Q8_PC", "Q8_SKINNY", "ROCBLAS_GEMM", "FATTN_VEC_TILE_MMA"],
            ),
            "classification": classify_replay(rep_off, wid_missing, missing),
            "missing_inputs": missing,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-determ-knob-gpu-r2-20261122", data.get("commit", "bef2e4c7d"), "out/RESULT.json", receipt_sha
            ),
        },
        {
            "replay_id": "determ_knob_r2_on_deterministic",
            "title": "GGML-DETERMINISTIC-KNOB r2 ON arm (GGML_DETERMINISTIC=1: 0/16 repeat, 6/24 vs OFF)",
            "prompt_sha": bundle_sha,
            "repeat_pair": rep_on,
            "width_pair": wid_missing,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c17",
                env={
                    "GGML_DETERMINISTIC": "1",
                    "GGML_HIP_Q8_MF": "6",
                    "GGML_HIP_Q8_MF_INPLACE": "1",
                    "GGML_HIP_Q8_SKINNY": "0",
                },
                widths=[1, 8],
                kv_type="f16",
                route_ids=["Q8_MF6_AND_Q8_PC", "MMVQ", "ROCBLAS_GEMM", "FATTN_VEC_TILE_MMA"],
            ),
            "classification": classify_replay(rep_on, wid_missing, missing),
            "missing_inputs": missing,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-determ-knob-gpu-r2-20261122", data.get("commit", "bef2e4c7d"), "out/RESULT.json", receipt_sha
            ),
        },
    ]


def replay_second_ctx_v5i_bisect(result_json: Path) -> list[dict[str, Any]]:
    """Replay GPU-27B-SECOND-CONTEXT-NONDET (ak-27b-second-ctx-nondet-bisect-gpu-20261125, SKINNY=0)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    aa_by_arm = data.get("aa_mismatches_by_arm", {})

    repeat_pair = {
        "status": "evaluated",
        "arm_a": "BASE (GGML_HIP_Q8_SKINNY=0, GGML_HIP_Q8_MF=6, INPLACE=1 atomic V5I)",
        "arm_b": "INPLACE0 (GGML_HIP_Q8_SKINNY=0, GGML_HIP_Q8_MF_INPLACE=0 -> V3 fixed-order)",
        "width_label": "DFlash2 AA identity test (4 embedded prompts, SKINNY=0)",
        "aa_mismatches_by_arm": aa_by_arm,
        "within_width_variation_detected": sum(aa_by_arm.get("BASE", [])) > 0,
        "cleared_by_inplace0": sum(aa_by_arm.get("INPLACE0", [])) == 0,
    }
    width_pair = {
        "status": "missing_inputs",
        "arm_narrow": None,
        "arm_wide": "BASE / INPLACE0 (DFlash2 verify M=1..8)",
        "width_narrow": None,
        "width_wide": "M=1..8",
        "width_dependent_difference_detected": None,
        "reason": "AA bisect only; no width-1 nospec comparison arm",
    }
    missing = [
        "embedded_test_prompt_bytes_not_exported_in_receipt",
        "width_1_nospec_arm_not_run",
        "cb_eval_node_hash_trace",
    ]
    return [
        {
            "replay_id": "second_ctx_v5i_bisect_skinny0",
            "title": "GPU-27B-SECOND-CONTEXT-NONDET (SKINNY=0): V5I INPLACE=1 atomic (1,3/4 AA) cleared by INPLACE=0 -> V3 (0,0/4)",
            "prompt_sha": None,
            "repeat_pair": repeat_pair,
            "width_pair": width_pair,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="MI210",
                era="c22",
                env={
                    "GGML_HIP_Q8_MF": "6",
                    "GGML_HIP_Q8_MF_INPLACE": "1",
                    "GGML_HIP_Q8_MF_DET": "0",
                    "GGML_HIP_Q8_SKINNY": "0",
                },
                widths=[1, 8],
                kv_type="q8_0",
                route_ids=["Q8_MF6_AND_Q8_PC", "Q8_MF3"],
            ),
            "classification": classify_replay(repeat_pair, width_pair, missing),
            "missing_inputs": missing,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-27b-second-ctx-nondet-bisect-gpu-20261125", "de93797dc", "out/RESULT.json", receipt_sha
            ),
        }
    ]


def replay_c26_splitk_op_controls(
    poison_tamper_json: Path,
    trial64_json: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay durable op-level GPU split-K tensor bit-diff & poison/tamper controls (C26 ce91b69d2)."""
    if not poison_tamper_json.is_file():
        return []
    data = json.loads(poison_tamper_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(poison_tamper_json)
    trial64 = (
        json.loads(trial64_json.read_text(encoding="utf-8")).get("cases", {})
        if trial64_json and trial64_json.is_file()
        else {}
    )
    artifact_ref = "repos/epyc-inference-research/data/c26-campaign-20261130/c26_splitk_det_poison_tamper_receipt.json"

    route_map = {
        "q8_skinny_det": ("Q8_SKINNY", "MUL_MAT(Q8_0, F32) q8sk_mul_mat [M=8, N=1024, K=5120]"),
        "q8_mf3_det": ("Q8_MF3", "MUL_MAT(Q8_0, F32) q8mf3_mul_mat [M=8, N=5120, K=6144]"),
        "q8_mf6_det": ("Q8_MF6_AND_Q8_PC", "MUL_MAT(Q8_0, F32) q8mf6_mul_mat [M=8, N=5120, K=6144]"),
        "q8_pc_det": ("Q8_MF6_AND_Q8_PC", "MUL_MAT(Q8_0, F32) q8pc_mul_mat [M=8, N=5120, K=6144]"),
    }
    trial64_key_map = {
        "q8_skinny_det": "skinny_attn_kv_M8",
        "q8_mf6_det": "q8_mf6_M8",
    }

    replays: list[dict[str, Any]] = []
    for case_name, c in data.get("cases", {}).items():
        route_id, op_desc = route_map.get(case_name, ("GGML_CUDA_MUL_MAT_CASCADE", f"MUL_MAT {case_name}"))
        base = c["base"]
        atomic = c["atomic"]
        det_vs_atomic = c["det_vs_atomic"]
        poison = c["base_vs_poison"]
        tamper = c["base_vs_tamper"]

        atomic_drifted = atomic["bit_exact"] < atomic["reps"]
        det_drifted = base["bit_exact"] < base["reps"]
        t64 = trial64.get(trial64_key_map.get(case_name, ""))

        det_vs_atomic_clean = {
            **det_vs_atomic,
            "max_abs_diff": clean_float(det_vs_atomic.get("max_abs_diff")),
            "rel_diff": clean_float(det_vs_atomic.get("rel_diff")),
        }
        repeat_pair = {
            "status": "evaluated",
            "arm_a": f"{case_name} deterministic (DET=1, reps={base['reps']}, bit_exact={base['bit_exact']}/{base['reps']}, hash={base['hash']})",
            "arm_b": f"{case_name} legacy atomic (DET=0, reps={atomic['reps']}, bit_exact={atomic['bit_exact']}/{atomic['reps']}, hash={atomic['hash']})",
            "width_label": f"M={base['M']}, N={base['N']}, K={base['K']} (isolated single-op MUL_MAT)",
            "det_bit_exact": f"{base['bit_exact']}/{base['reps']}",
            "det_64trial_audit": t64.get("divergence") if t64 else None,
            "atomic_bit_exact": f"{atomic['bit_exact']}/{atomic['reps']}",
            "det_vs_atomic_bit_diff": det_vs_atomic_clean,
            "poison_0xa5_bit_identical": poison["bit_identical"],
            "planted_1bit_tamper_caught": not tamper["bit_identical"] and tamper["total_bits_diff"] == 1,
            "within_width_variation_detected": atomic_drifted,
            "cleared_by_det_ticket": not det_drifted and poison["bit_identical"],
        }
        width_pair = {
            "status": "missing_inputs",
            "arm_narrow": None,
            "arm_wide": f"M={base['M']} single-op tensor control",
            "width_narrow": None,
            "width_wide": f"M={base['M']}",
            "width_dependent_difference_detected": None,
            "reason": "Isolated single-op poison/tamper receipt tested M=8 only (64-trial skinny audit also covered M=5,8,16 independently without cross-M column slice comparison)",
        }
        missing = ["single_op_synthetic_tensor_no_text_prompt", "cross_width_column_slice_comparison_not_in_op_receipt"]
        cls = "within_width_nondeterminism" if atomic_drifted else "deterministic_exact_match"
        # For atomic-hazard paths, the single op itself IS the located divergent op.
        first_op = op_desc if (atomic_drifted or not det_vs_atomic["bit_identical"]) else None

        replays.append(
            {
                "replay_id": f"c26_op_splitk_{case_name}",
                "title": f"C26 isolated single-op {case_name} (M={base['M']} N={base['N']} K={base['K']}): DET=1 vs DET=0 atomic tensor bit-diff & 0xa5/tamper controls",
                "prompt_sha": None,
                "repeat_pair": repeat_pair,
                "width_pair": width_pair,
                "first_different_op": first_op,
                "reduction_route": resolve_reduction_route(
                    device="MI210",
                    era="c26",
                    env={"GGML_HIP_Q8_SKINNY_DET": "1", "GGML_HIP_Q8_MF_DET": "1", "GGML_HIP_Q8_MF": "6", "GGML_HIP_Q8_MF_INPLACE": "2"},
                    widths=[base["M"]],
                    kv_type="none",
                    dispatch_witnesses=base.get("path_log", []) + atomic.get("path_log", []),
                    route_ids=[route_id],
                ),
                "classification": cls,
                "missing_inputs": missing,
                "holdout_status": "op_level_control",
                "provenance": _provenance("c26_splitk_det_poison_tamper_receipt", "ce91b69d2", artifact_ref, receipt_sha),
            }
        )
    return replays


def replay_cpu_q38fn_batch_invariance(result_json: Path) -> list[dict[str, Any]]:
    """Replay Q38FN CPU 54k-token batch-invariance (b1 vs b1rep vs b2/b4/b8)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    cfg = data.get("row_config", {})
    dec = data.get("decision", {})
    det = data.get("detail", {})

    windows_summary = []
    for w in det.get("windows", []):
        windows_summary.append(
            {
                "start": w["start"],
                "predicts_gen": w["predicts_gen"],
                "b1rep_max_abs_dlogit": clean_float(w["modes"]["b1rep"]["max_abs_dlogit"]),
                "b2_max_abs_dlogit": clean_float(w["modes"]["b2"]["max_abs_dlogit"]),
                "b2_top1_agree": w["modes"]["b2"]["top1_agree"],
                "b4_max_abs_dlogit": clean_float(w["modes"]["b4"]["max_abs_dlogit"]),
                "b8_max_abs_dlogit": clean_float(w["modes"]["b8"]["max_abs_dlogit"]),
            }
        )

    repeat_pair = {
        "status": "evaluated",
        "arm_a": "b1 (serial width=1, 54,329-token prompt)",
        "arm_b": "b1rep (serial width=1 repeat, 3 windows x 8 positions)",
        "width_label": "CPU b=1 (72T, f16 KV, FA on)",
        "aa_bitwise_equal": det.get("aa_bitwise_equal"),
        "max_abs_dlogit": 0.0 if det.get("aa_bitwise_equal") else None,
        "within_width_variation_detected": not bool(det.get("aa_bitwise_equal")),
    }
    raw_by_mode = dec.get("max_abs_dlogit_by_mode") or {}
    clean_by_mode = {k: clean_float(v) for k, v in raw_by_mode.items()}
    width_pair = {
        "status": "evaluated",
        "arm_narrow": "b1 (width=1)",
        "arm_wide": "b2 / b4 / b8 (batch widths 2, 4, 8)",
        "width_narrow": "b=1",
        "width_wide": "b=2,4,8",
        "max_abs_dlogit_by_mode": clean_by_mode,
        "worst_max_abs_dlogit": clean_float(dec.get("worst")),
        "large_starts_at_batch": dec.get("large_starts_at_batch"),
        "windows": windows_summary,
        "width_dependent_difference_detected": (dec.get("worst") or 0.0) > 0.0,
    }
    missing = ["cb_eval_node_hash_trace"]
    return [
        {
            "replay_id": "cpu_q38fn_54k_batch_invariance",
            "title": "Q38FN CPU 54,329-token long-context: b1==b1rep (0.0 bitwise) vs b2/b4/b8 (max |dlogit|=2.147)",
            "prompt_sha": cfg.get("corpus_sha256"),
            "repeat_pair": repeat_pair,
            "width_pair": width_pair,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="CPU (EPYC Zen 5 72T)",
                era="c22",
                env={"CONCURRENT_NP": "1"},
                widths=[1, 2, 4, 8],
                kv_type="f16",
                route_ids=["CPU_MATMUL_WIDTH_ROUTE"],
            ),
            "classification": classify_replay(repeat_pair, width_pair, missing),
            "missing_inputs": missing,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-q38fn-batch-invariance-cpu-20261124", "9e8dc418d", "out/RESULT.json", receipt_sha
            ),
        }
    ]


def replay_cpu_spec_id_noise(result_json: Path) -> list[dict[str, Any]]:
    """Replay Q38FN CPU SPEC-ID-NOISE (NS1-NS2 0/64, M1-M2 0/64, NS1-M1 36/64, M4a-M4b 35/64)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    prompts_sha = data.get("prompts_sha256")
    commit = data.get("commit", "a6a32c135")
    pairs = data.get("summary", {}).get("pairs", {})

    def _p(k: str) -> dict[str, Any]:
        v = pairs.get(k, {})
        return {
            "n_prompts": v.get("n_prompts", 64),
            "n_diverged": v.get("n_diverged"),
            "div_rate": v.get("div_rate"),
        }

    ns1_ns2 = _p("NS1-NS2")
    m1_m2 = _p("M1-M2")
    ns1_m1 = _p("NS1-M1")
    m4a_m4b = _p("M4a-M4b")
    m1_m4a = _p("M1-M4a")

    rep_np1 = {
        "status": "evaluated",
        "arm_a": "NS1-NS2 (width=1, np=1: 0/64)",
        "arm_b": "M1-M2 (MTP verify, np=1: 0/64)",
        "width_label": "CPU np=1 (both fixed-width arms deterministic)",
        "ns1_vs_ns2": ns1_ns2,
        "m1_vs_m2": m1_m2,
        "within_width_variation_detected": (ns1_ns2["n_diverged"] or 0) > 0 or (m1_m2["n_diverged"] or 0) > 0,
    }
    wid_np1 = {
        "status": "evaluated",
        "arm_narrow": "NS1 (nospec width=1, np=1)",
        "arm_wide": "M1 (MTP verify width=1..5, np=1)",
        "width_narrow": "n=1",
        "width_wide": "M=1..5 (MTP)",
        **ns1_m1,
        "width_dependent_difference_detected": (ns1_m1["n_diverged"] or 0) > 0,
    }
    missing_np1 = ["cb_eval_node_hash_trace"]

    rep_np4 = {
        "status": "evaluated",
        "arm_a": "M4a (MTP verify, np=4 concurrent)",
        "arm_b": "M4b (MTP verify, np=4 concurrent fresh launch)",
        "width_label": "CPU np=4 concurrent unified KV",
        **m4a_m4b,
        "within_width_variation_detected": (m4a_m4b["n_diverged"] or 0) > 0,
    }
    wid_np4 = {
        "status": "evaluated",
        "arm_narrow": "M1 (MTP, np=1)",
        "arm_wide": "M4a (MTP, np=4)",
        "width_narrow": "np=1",
        "width_wide": "np=4",
        **m1_m4a,
        "width_dependent_difference_detected": (m1_m4a["n_diverged"] or 0) > 0,
    }
    missing_np4 = ["cb_eval_node_hash_trace", "per_slot_kv_cell_hole_dump_not_retained"]

    return [
        {
            "replay_id": "cpu_q38fn_spec_id_noise_np1_width_diff",
            "title": "Q38FN CPU np=1: fixed-width NS1-NS2 (0/64) & M1-M2 (0/64) vs cross-width NS1-M1 (36/64)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_np1,
            "width_pair": wid_np1,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="CPU (EPYC Zen 5)",
                era="c19",
                env={"CONCURRENT_NP": "1"},
                widths=[1, 5],
                kv_type="f16",
                route_ids=["CPU_MATMUL_WIDTH_ROUTE"],
            ),
            "classification": classify_replay(rep_np1, wid_np1, missing_np1),
            "missing_inputs": missing_np1,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise-q38fn-cpu-20261123-r2", commit, "out/RESULT.json", receipt_sha
            ),
        },
        {
            "replay_id": "cpu_q38fn_spec_id_noise_np4_concurrent",
            "title": "Q38FN CPU np=4 concurrent: M4a-M4b repeat (35/64) & M1-M4a cross-np (41/64)",
            "prompt_sha": prompts_sha,
            "repeat_pair": rep_np4,
            "width_pair": wid_np4,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="CPU (EPYC Zen 5)",
                era="c19",
                env={"CONCURRENT_NP": "4"},
                widths=[1, 4],
                kv_type="f16",
                route_ids=["CPU_MATMUL_WIDTH_ROUTE", "CPU_CONCURRENT_KV_LAYOUT"],
            ),
            "classification": classify_replay(rep_np4, wid_np4, missing_np4),
            "missing_inputs": missing_np4,
            "holdout_status": "primary_diagnostic",
            "provenance": _provenance(
                "ak-spec-id-noise-q38fn-cpu-20261123-r2", commit, "out/RESULT.json", receipt_sha
            ),
        },
    ]


def replay_cpu_ch31_node13(
    result_json: Path,
    meta_txt: Path | None = None,
    route_txt: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay CH-31-DEF1 CPU cb_eval first-divergent-op capture (node_13 blk.0.attn_qkv.weight)."""
    if not result_json.is_file():
        return []
    data = json.loads(result_json.read_text(encoding="utf-8"))
    receipt_sha = sha256_file(result_json)
    rows = data.get("rows", [])

    op_detail = "node_13"
    route_label = "generic-vecdot"
    if meta_txt and meta_txt.is_file():
        meta_text = meta_txt.read_text(encoding="utf-8", errors="replace")
        m_src0 = re.search(r"src0 name=(\S+) type=(\S+) ne=(\S+)", meta_text)
        if m_src0:
            op_detail = f"node_13 (MUL_MAT {m_src0.group(1)} {m_src0.group(2)} ne={m_src0.group(3)})"
    if route_txt and route_txt.is_file():
        route_label = route_txt.read_text(encoding="utf-8", errors="replace").strip()

    solo_rows = [r for r in rows if r.get("seqs") == 1]
    batch_r0 = [r for r in rows if r.get("seqs") == 4 and r.get("route") == 0]
    batch_r4 = [r for r in rows if r.get("seqs") == 4 and r.get("route") == 4]

    solo_diff_nodes = sum(int(n[1]) for r in solo_rows for n in r.get("nodes", []))
    r0_first_ops = sorted({n[2] for r in batch_r0 for n in r.get("nodes", []) if n[2] != "-"})
    r0_max_dlogit = max((float(lg[3]) for r in batch_r0 for lg in r.get("logits", [])), default=0.0)
    r4_diff_nodes = sum(int(n[1]) for r in batch_r4 for n in r.get("nodes", []))
    r4_max_dlogit = max((float(lg[3]) for r in batch_r4 for lg in r.get("logits", [])), default=0.0)

    rep_solo = {
        "status": "evaluated",
        "arm_a": "solo_r0 (seqs=1, route=0)",
        "arm_b": "solo_r4 (seqs=1, route=4)",
        "width_label": "CPU seqs=1 (Qwen3.5-0.8B Q8_0, 24T)",
        "n_nodes_differing": solo_diff_nodes,
        "max_abs_dlogit": 0.0,
        "within_width_variation_detected": solo_diff_nodes > 0,
    }
    wid_r0 = {
        "status": "evaluated",
        "arm_narrow": "solo_r0 (seqs=1, route=0)",
        "arm_wide": "batch_{0..3}_r0 (seqs=4, default width-switched route=0, 16 rows)",
        "width_narrow": "seqs=1",
        "width_wide": "seqs=4",
        "n_batch_rows": sum(len(r.get("nodes", [])) for r in batch_r0),
        "first_different_nodes_observed": r0_first_ops,
        "max_abs_dlogit": r0_max_dlogit,
        "width_dependent_difference_detected": len(r0_first_ops) > 0,
    }
    wid_r4 = {
        "status": "evaluated",
        "arm_narrow": "solo_r4 (seqs=1, route=4)",
        "arm_wide": "batch_{0..3}_r4 (seqs=4, pinned rowexact route=4, 16 rows)",
        "width_narrow": "seqs=1",
        "width_wide": "seqs=4",
        "n_batch_rows": sum(len(r.get("nodes", [])) for r in batch_r4),
        "n_nodes_differing": r4_diff_nodes,
        "max_abs_dlogit": r4_max_dlogit,
        "width_dependent_difference_detected": r4_diff_nodes > 0,
    }

    missing_prompt = ["rowexact_prompt_text_bytes_not_exported_in_receipt"]
    return [
        {
            "replay_id": "cpu_ch31_node13_route0_cb_eval",
            "title": "CH-31-DEF1 CPU cb_eval route=0 (seqs=1 vs seqs=4): first_different_op localized to node_13",
            "prompt_sha": None,
            "repeat_pair": rep_solo,
            "width_pair": wid_r0,
            "first_different_op": op_detail if r0_first_ops else None,
            "reduction_route": resolve_reduction_route(
                device="CPU (EPYC Zen 5 24T)",
                era="c5",
                env={"CONCURRENT_NP": "1"},
                widths=[1, 4],
                kv_type="f16",
                dispatch_witnesses=[f"ch31 node_13 route={route_label} rowexact_n=0 (default width switch)"],
                route_ids=["CPU_MATMUL_WIDTH_ROUTE"],
            ),
            "classification": classify_replay(rep_solo, wid_r0, missing_prompt),
            "missing_inputs": missing_prompt,
            "holdout_status": "cb_eval_reference_control",
            "provenance": _provenance(
                "akx-ch31-node13-route-cap4096-r2-20261104", "c72ec82f5", "RESULT.json", receipt_sha
            ),
        },
        {
            "replay_id": "cpu_ch31_node13_route4_pinned_cb_eval",
            "title": "CH-31-DEF1 CPU cb_eval route=4 pinned (seqs=1 vs seqs=4): 0/1127 nodes differ, 0.0 dlogit",
            "prompt_sha": None,
            "repeat_pair": rep_solo,
            "width_pair": wid_r4,
            "first_different_op": None,
            "reduction_route": resolve_reduction_route(
                device="CPU (EPYC Zen 5 24T)",
                era="c5",
                env={"CONCURRENT_NP": "1"},
                widths=[1, 4],
                kv_type="f16",
                dispatch_witnesses=[f"ch31 node_13 route={route_label} rowexact_n=4 (pinned invariant route)"],
                route_ids=["CPU_MATMUL_WIDTH_ROUTE"],
            ),
            "classification": classify_replay(rep_solo, wid_r4, missing_prompt),
            "missing_inputs": missing_prompt,
            "holdout_status": "cb_eval_reference_control",
            "provenance": _provenance(
                "akx-ch31-node13-route-cap4096-r2-20261104", "c72ec82f5", "RESULT.json", receipt_sha
            ),
        },
    ]


def replay_from_cb_eval_logs(
    *,
    replay_id: str,
    title: str,
    prompt_text: str | None,
    device: str,
    era: str,
    env: dict[str, str],
    width_narrow: int,
    width_wide: int,
    kv_type: str = "q8_0",
    repeat_log_a: str | None = None,
    repeat_log_b: str | None = None,
    wide_log: str | None = None,
    commit: str | None = None,
) -> dict[str, Any]:
    """Reusable end-to-end replay helper for future LLAMA_NODE_HASH_LOG cb_eval captures."""
    missing: list[str] = []
    p_sha = sha256_text(prompt_text) if prompt_text is not None else None
    if p_sha is None:
        missing.append("prompt_bytes_missing")

    trace_a = parse_cb_eval_log(repeat_log_a) if repeat_log_a is not None else []
    trace_b = parse_cb_eval_log(repeat_log_b) if repeat_log_b is not None else []
    trace_w = parse_cb_eval_log(wide_log) if wide_log is not None else []

    if trace_a and trace_b:
        rep_cmp = compare_node_hash_traces(trace_a, trace_b)
        repeat_pair: dict[str, Any] = {
            "status": "evaluated",
            "arm_a": f"width={width_narrow} repeat_a",
            "arm_b": f"width={width_narrow} repeat_b",
            "width_label": f"M={width_narrow}",
            **rep_cmp,
            "within_width_variation_detected": not rep_cmp["exact_match"],
        }
    else:
        repeat_pair = {
            "status": "missing_inputs",
            "within_width_variation_detected": None,
        }
        missing.append("repeat_pair_cb_eval_log_missing")

    if trace_a and trace_w:
        wid_cmp = compare_node_hash_traces(trace_a, trace_w)
        width_pair: dict[str, Any] = {
            "status": "evaluated",
            "arm_narrow": f"width={width_narrow}",
            "arm_wide": f"width={width_wide}",
            "width_narrow": f"M={width_narrow}",
            "width_wide": f"M={width_wide}",
            **wid_cmp,
            "width_dependent_difference_detected": not wid_cmp["exact_match"],
        }
    else:
        width_pair = {
            "status": "missing_inputs",
            "width_dependent_difference_detected": None,
        }
        missing.append("width_pair_cb_eval_log_missing")

    first_op = (
        repeat_pair.get("first_different_op")
        if repeat_pair.get("within_width_variation_detected")
        else width_pair.get("first_different_op")
    )
    if not trace_a and not trace_b and not trace_w:
        missing.append("cb_eval_node_hash_trace")

    cls = classify_replay(repeat_pair, width_pair, missing)
    return {
        "replay_id": replay_id,
        "title": title,
        "prompt_sha": p_sha,
        "repeat_pair": repeat_pair,
        "width_pair": width_pair,
        "first_different_op": first_op,
        "reduction_route": resolve_reduction_route(
            device=device,
            era=era,
            env=env,
            widths=[width_narrow, width_wide],
            kv_type=kv_type,
        ),
        "classification": cls,
        "missing_inputs": missing,
        "holdout_status": "cb_eval_capture",
        "provenance": _provenance(replay_id, commit, "cb_eval_node_hash_log", None),
    }


def validate_output_payload(payload: dict[str, Any]) -> list[str]:
    """Validate schema contract, anti-fabrication, and durability hygiene rules."""
    errors: list[str] = []
    for k in REQUIRED_KEYS:
        if k not in payload:
            errors.append(f"top-level missing required key: {k}")

    replays = payload.get("replays")
    if not isinstance(replays, list) or not replays:
        errors.append("replays must be a non-empty list")
    else:
        for i, rep in enumerate(replays):
            rid = rep.get("replay_id", f"index_{i}")
            for k in REQUIRED_KEYS:
                if k not in rep:
                    errors.append(f"replay {rid} missing required key: {k}")
            if "classification" not in rep:
                errors.append(f"replay {rid} missing classification")
            if "missing_inputs" not in rep or not isinstance(rep["missing_inputs"], list):
                errors.append(f"replay {rid} missing_inputs must be a list")
            # Anti-fabrication guard: never fabricate first_different_op when cb_eval trace is missing
            # (only isolated single-op controls can populate first_different_op without cb_eval)
            if (
                rep.get("first_different_op") is not None
                and "cb_eval_node_hash_trace" in (rep.get("missing_inputs") or [])
            ):
                errors.append(f"replay {rid} fabricated first_different_op despite missing cb_eval_node_hash_trace")
            # If divergent and first_different_op is None, missing_inputs must explain why
            if (
                rep.get("classification")
                in (
                    "within_width_nondeterminism",
                    "width_dependent_route_difference",
                    "within_width_plus_cross_width_confounded",
                    "width_dependent_uncontrolled_repeat",
                )
                and rep.get("first_different_op") is None
                and not rep.get("missing_inputs")
            ):
                errors.append(f"replay {rid} has null first_different_op without missing_inputs explanation")

    # Hygiene check 1: 0 /tmp/ substrings anywhere in serialized JSON
    serialized = json.dumps(payload, indent=2, sort_keys=False)
    if "/tmp/" in serialized:
        errors.append("serialized JSON contains forbidden '/tmp/' substring")

    # Hygiene check 2: 0 raw integers >= 10^11 anywhere in parsed tree
    def _walk_ints(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            if abs(obj) > MAX_ALLOWED_RAW_INT:
                errors.append(f"raw integer >= 10^11 at {path}: {obj}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk_ints(item, f"{path}[{idx}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk_ints(v, f"{path}.{k}")

    _walk_ints(payload, "$")
    return errors


def build_default_report(
    *,
    research_data_dir: Path,
    scratch_root: Path | None = None,
) -> dict[str, Any]:
    """Run all offline replay adapters over retained receipts on disk and build the report."""
    replays: list[dict[str, Any]] = []

    # 1. Durable C26+ 27B champion smoke (d16k & d4k, DET on/off, p00 vs p50)
    champ_json = research_data_dir / "c26_step37a_det_27b_champion_smoke.json"
    champ_logs = (
        [
            scratch_root / "c26-campaign-20261130" / f"step37a_27b_champ_{arm}.log"
            for arm in ("det_on_p00", "det_off_p00", "det_on_p50", "det_off_p50")
        ]
        if scratch_root
        else []
    )
    replays.extend(replay_c26_champion_smoke(champ_json, champ_logs))

    # 2. GPU-27B-LONGCTX-SECOND-NONDET bisect + g3 trigger (6 x 28k-char prompts; p4..p5 held out)
    if scratch_root:
        g3_dir = scratch_root / "ak-c22-df2-devhandoff-gate-gpu-20261125-g3"
        g3_logs = sorted((g3_dir / "out" / "logs").glob("c-id-OFF-p*.log")) if (g3_dir / "out" / "logs").is_dir() else []
        replays.extend(
            replay_longctx_bisect_and_g3(
                bisect_result_json=scratch_root / "ak-27b-longctx-nondet-bisect-gpu-20261125" / "out" / "RESULT.json",
                long_ctx_txt=g3_dir / "inputs" / "long_ctx.txt",
                g3_result_json=g3_dir / "out" / "RESULT.json",
                g3_results_jsonl=g3_dir / "out" / "results.jsonl",
                g3_log_paths=g3_logs,
            )
        )

        # 3. 27B MI210 SPEC-ID-NOISE full width/repeat matrix (64 prompts)
        n1_dir = scratch_root / "ak-spec-id-noise-27b-dflash2-gpu-20261123"
        replays.extend(
            replay_spec_id_noise_gpu(
                result_json=n1_dir / "out" / "RESULT.json",
                results_jsonl=n1_dir / "out" / "results.jsonl",
            )
        )

        # 4. 27B MI210 SPEC-ID-NOISE-2 Arms A/B (64 prompts, C21)
        n2_dir = scratch_root / "ak-spec-id-noise2-27b-dflash2-gpu-20261124"
        replays.extend(
            replay_spec_id_noise2_gpu(
                result_json=n2_dir / "out" / "RESULT.json",
                results_jsonl=n2_dir / "out" / "results.jsonl",
            )
        )

        # 5. GPU-27B-DF2-LAUNCH-NONDET (7.4k prompt, Arm C width-1 vs Arm A verify)
        ln_dir = scratch_root / "ak-27b-df2-launch-nondet-gpu-20261121"
        replays.extend(
            replay_df2_launch_nondet(
                result_json=ln_dir / "out" / "RESULT.json",
                results_jsonl=ln_dir / "out" / "results.jsonl",
                corpus_txt=ln_dir / "inputs" / "long50k.txt",
            )
        )

        # 6. GGML-DETERMINISTIC-KNOB r2 (OFF 7/16 vs ON 0/16)
        replays.extend(
            replay_determ_knob_r2(
                result_json=scratch_root / "ak-determ-knob-gpu-r2-20261122" / "out" / "RESULT.json"
            )
        )

        # 7. GPU-27B-SECOND-CONTEXT-NONDET (V5I INPLACE=1 vs INPLACE=0 under SKINNY=0)
        replays.extend(
            replay_second_ctx_v5i_bisect(
                result_json=scratch_root / "ak-27b-second-ctx-nondet-bisect-gpu-20261125" / "out" / "RESULT.json"
            )
        )

    # 8. Durable C26 op-level split-K poison/tamper tensor bit-diff receipts
    replays.extend(
        replay_c26_splitk_op_controls(
            poison_tamper_json=research_data_dir / "c26_splitk_det_poison_tamper_receipt.json",
            trial64_json=(scratch_root / "c26-campaign-20261130" / "c26_arm3_skinny_64trial_audit_ce91b69d2.json")
            if scratch_root
            else None,
        )
    )

    if scratch_root:
        # 9. CPU Q38FN 54k-token batch invariance (b1==b1rep vs b2/b4/b8)
        replays.extend(
            replay_cpu_q38fn_batch_invariance(
                result_json=scratch_root / "ak-q38fn-batch-invariance-cpu-20261124" / "out" / "RESULT.json"
            )
        )

        # 10. CPU Q38FN SPEC-ID-NOISE (np=1 width diff vs np=4 concurrent KV-hole layout)
        replays.extend(
            replay_cpu_spec_id_noise(
                result_json=scratch_root / "ak-spec-id-noise-q38fn-cpu-20261123-r2" / "out" / "RESULT.json"
            )
        )

        # 11. CPU CH-31-DEF1 cb_eval first-divergent-op capture (node_13)
        ch31_dir = scratch_root / "akagg" / "ch31-cap4096-r2-retained-20261104"
        replays.extend(
            replay_cpu_ch31_node13(
                result_json=ch31_dir / "RESULT.json",
                meta_txt=ch31_dir / "full" / "batch_0_r0" / "ch31-3861424-0000-meta.txt",
                route_txt=ch31_dir / "full" / "batch_0_r0" / "ch31-3861424-0000-route.txt",
            )
        )

    # Classification rollup & missing-input audit
    class_counts: dict[str, int] = {}
    missing_counts: dict[str, int] = {}
    for rep in replays:
        cls = rep["classification"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
        for m in rep.get("missing_inputs", []):
            missing_counts[m] = missing_counts.get(m, 0) + 1

    # Select the canonical primary long-context GPU replay (C26+ d16k DET=1) to anchor top-level required keys
    primary = next(
        (r for r in replays if r["replay_id"] == "c26_27b_champ_d16k_det_on"),
        replays[0] if replays else {},
    )

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "handoff_ref": HANDOFF_REF,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_constraints": {
            "live_inference_run": False,
            "compiles_run": False,
            "frozen_v10_untouched": True,
            "analysis_mode": "offline_retained_receipts_and_source_audit",
        },
        # Top-level required contract keys anchored to primary long-context diagnosis
        "prompt_sha": primary.get("prompt_sha"),
        "repeat_pair": {
            "primary_replay_id": primary.get("replay_id"),
            "primary_summary": primary.get("repeat_pair"),
            "within_width_nondeterminism_replays": [
                r["replay_id"]
                for r in replays
                if r["classification"] in ("within_width_nondeterminism", "within_width_plus_cross_width_confounded")
            ],
            "deterministic_within_width_replays": [
                r["replay_id"]
                for r in replays
                if r["repeat_pair"].get("status") == "evaluated"
                and not r["repeat_pair"].get("within_width_variation_detected")
            ],
        },
        "width_pair": {
            "primary_replay_id": primary.get("replay_id"),
            "primary_summary": primary.get("width_pair"),
            "clean_width_dependent_replays": [
                r["replay_id"] for r in replays if r["classification"] == "width_dependent_route_difference"
            ],
            "confounded_cross_width_replays": [
                r["replay_id"]
                for r in replays
                if r["classification"] == "within_width_plus_cross_width_confounded"
            ],
            "missing_cross_width_arm_replays": [
                r["replay_id"] for r in replays if r["width_pair"].get("status") != "evaluated"
            ],
        },
        "first_different_op": primary.get("first_different_op"),
        "located_ops_across_replays": [
            {
                "replay_id": r["replay_id"],
                "classification": r["classification"],
                "first_different_op": r["first_different_op"],
            }
            for r in replays
            if r.get("first_different_op") is not None
        ],
        "reduction_route": {
            "primary_replay_route": primary.get("reduction_route"),
            "catalog": REDUCTION_ROUTE_CATALOG,
            "key_c26_c27_findings": [
                "Within-width GPU nondeterminism on 27B DFlash2 had TWO independent unordered f32 unsafeAtomicAdd sources: mmq-q8-skinny.cu (M=5..16, <=6 MiB, C21:242) and mmq-q8-mf.cu V5/I8PC split half-tiles (GGML_HIP_Q8_MF=6, C21:1454). Both are eliminated to 0/20 drift (and 64/64 op trials, 0 bits diff under 0xa5 poison) by C26 default-ON agent-scope last-CTA ticket barriers GGML_HIP_Q8_SKINNY_DET=1 (#37a, 3e74a8ef1) + GGML_HIP_Q8_MF_DET=1 (#37b, 50154e299).",
                "Once within-width atomics are eliminated in C26+, cross-width divergence cleanly isolates on long context: at d16k (prompt_n=14658), det_on_p00 (M=8 full verify, 5/5 bit-exact 44ddf0aa6e5c5be1) and det_on_p50 (M=1..7 truncated verify, 5/5 bit-exact fcfa45cabb0fe589) reproducibly diverge across two independent launches without any within-width drift.",
                "New C26/C27 FA finding: unlike legacy C21 gv (width-invariant n_splits for q8_0 KV at n_q=1..16), GGML_HIP_VATTN_RF=7 (fattn-gqa-verify.cu:1812-1865) derives nrt=ceil(gqa*G/16), multi-tile mt in {1,2,3} (switching at n_kv>=16384), wg_per_cu in {1,2}, and n_splits from n_q — joining MMVQ calc_nwarps (mmvq.cu:817-870), Q8_SKINNY vs MMVQ transition at M=4->5, Q8_WVSK page/UNRL change, and MMQ tile-J selection as width-dependent GPU reduction routes.",
                "On CPU (Zen 5), np=1 repeats are 0/64 (Q38FN SPEC-ID-NOISE) and 0.0 dlogit bitwise exact (54,329-token Q38FN b1 vs b1rep), whereas cross-width switching causes 36/64 token divergence (NS1-M1) and max |dlogit|=2.147 at b=2; CH-31-DEF1 cb_eval directly localizes CPU width-switched first divergence to node_13 (MUL_MAT blk.0.attn_qkv.weight q8_0 1024x6144), cleared to 0/1127 nodes by pinned route=4.",
            ],
        },
        "summary": {
            "total_replays": len(replays),
            "classification_counts": class_counts,
            "missing_input_counts": missing_counts,
            "gpu_cb_eval_node_hash_status": "NOT_CAPTURED_ON_DISK (SPEC-ID-NOISE-2 Arm C build script for 38de04b3a LLAMA_NODE_HASH_LOG was prepared 2026-11-24 but never built or executed; first_different_op is null on all full-model GPU replays)",
            "holdout_policy": "Prompts p4 and p5 (offsets 56000, 70000) of the 6-prompt 28k-char long_ctx corpus are tagged held_out_later_prompt per KV-NONDET-FIRST-DIFF brief.",
        },
        "replays": replays,
    }

    errors = validate_output_payload(payload)
    if errors:
        raise ValueError("KV-NONDET-FIRST-DIFF validation failed: " + "; ".join(errors))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline fixed-width repeat & cross-width first-divergence determinism analyzer."
    )
    parser.add_argument(
        "--research-data-dir",
        type=Path,
        default=Path("/workspace/repos/epyc-inference-research/data/c26-campaign-20261130"),
        help="Directory holding durable C26 campaign JSON receipts.",
    )
    parser.add_argument(
        "--scratch-root",
        type=Path,
        default=Path("/mnt/raid0/llm/tmp"),
        help="Optional root containing retained historical row receipts (read-only; paths never written to output).",
    )
    parser.add_argument(
        "--no-scratch",
        action="store_true",
        help="Analyze only durable in-repo receipts without reading scratch_root.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/KV-NONDET-FIRST-DIFF.json"),
        help="Destination path for durable KV-NONDET-FIRST-DIFF.json.",
    )
    args = parser.parse_args(argv)

    scratch = None if args.no_scratch else (args.scratch_root if args.scratch_root.is_dir() else None)
    payload = build_default_report(
        research_data_dir=args.research_data_dir,
        scratch_root=scratch,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out} ({len(payload['replays'])} replays, "
        f"sha256={sha256_file(args.out)}, classes={payload['summary']['classification_counts']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
