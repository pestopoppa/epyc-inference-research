"""Unit tests for autokernel.reprofile_gate (pure hotspot-overlap gate)."""
from __future__ import annotations

from types import SimpleNamespace
import subprocess

import pytest

from autokernel import reprofile_gate as rg

REAL_CPP_HOTSPOTS = [
    {"dso": "/usr/lib/libgomp.so.1", "symbol": "[unknown]", "period": 500},
    {
        "dso": "/build/bin/libggml-cpu.so.0.16.0",
        "symbol": (
            "void (anonymous namespace)::tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float>"
            "::gemm4xN<3>(long, long, long, long)"
        ),
        "period": 400,
    },
    {
        "dso": "/build/bin/libggml-cpu.so.0.16.0",
        "symbol": (
            "void (anonymous namespace)::mul_mat_qX_K_q8_2_X4_T<"
            "(anonymous namespace)::DequantizerQ4K_AVX2, 1>"
            "(int, void const*, unsigned long, DataInfo const&, int)"
        ),
        "period": 300,
    },
    {
        "dso": "/build/bin/libggml-cpu.so.0.16.0",
        "symbol": (
            "void gemv_q4_b32_8x8_q8_0_lut_avx<block<4, 8> >"
            "(int, float*, unsigned long, void const*, void const*, int, int, "
            "long long __vector(4)) [clone .isra.0]"
        ),
        "period": 200,
    },
    {
        "dso": "/build/bin/libggml-cpu.so.0.16.0",
        "symbol": "ggml_compute_forward_flash_attn_ext",
        "period": 150,
    },
]

DISJOINT_RMSNORM_DIFF = """diff --git a/ggml/src/ggml-cpu/ops.cpp b/ggml/src/ggml-cpu/ops.cpp
--- a/ggml/src/ggml-cpu/ops.cpp
+++ b/ggml/src/ggml-cpu/ops.cpp
@@ -4115,4 +4115,6 @@ static void ggml_compute_forward_rms_norm_f32(
-    ggml_float sum = 0.0;
+    double sum0 = 0.0, sum1 = 0.0;
+    ggml_float sum = sum0 + sum1;
"""

TINYBLAS_DIFF = """diff --git a/ggml/src/ggml-cpu/llamafile/sgemm.cpp b/ggml/src/ggml-cpu/llamafile/sgemm.cpp
--- a/ggml/src/ggml-cpu/llamafile/sgemm.cpp
+++ b/ggml/src/ggml-cpu/llamafile/sgemm.cpp
@@ -1534,3 +1534,3 @@ class tinyBLAS_Q0_AVX {
-    for (int64_t l = 0; l < k; ++l) {
+    for (int64_t l = 0; l + 1 < k; l += 2) {
"""

POLICY_FUNCTOR_DIFF = """diff --git a/ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp b/ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp
--- a/ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp
+++ b/ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp
@@ -210,3 +210,3 @@ struct DequantizerQ4K_AVX2 {
-    const uint8_t * qs = x->qs;
+    const uint8_t * __restrict qs = x->qs;
"""


def test_cpp_demangled_hotspot_name_never_extracts_keywords():
    assert rg.hotspot_name(REAL_CPP_HOTSPOTS[0]) is None
    assert rg.hotspot_name(REAL_CPP_HOTSPOTS[1]) == "gemm4xN"
    assert rg.hotspot_name(REAL_CPP_HOTSPOTS[2]) == "mul_mat_qX_K_q8_2_X4_T"
    assert rg.hotspot_name(REAL_CPP_HOTSPOTS[3]) == "gemv_q4_b32_8x8_q8_0_lut_avx"
    assert rg.hotspot_name(REAL_CPP_HOTSPOTS[4]) == "ggml_compute_forward_flash_attn_ext"
    assert rg.hotspot_name("libggml-cpu.so:ns::foo<int>(float)") == "foo"
    assert rg.hotspot_name({"symbol": "ggml_vec_dot_q8_0_q8_0.cold"}) == "ggml_vec_dot_q8_0_q8_0"
    gpu_hs = SimpleNamespace(signature="void mul_mat_q<(ggml_type)12, 64>(void const*, float*)")
    assert rg.hotspot_name(gpu_hs) == "mul_mat_q"
    for row in REAL_CPP_HOTSPOTS:
        syms = rg.hotspot_symbols(row)
        assert "void" not in syms and "auto" not in syms


def test_disjoint_keep_skips_and_cpp_class_or_functor_overlap_reprofiles():
    d_disjoint = rg.evaluate(DISJOINT_RMSNORM_DIFF, REAL_CPP_HOTSPOTS)
    assert d_disjoint.skip is True
    assert d_disjoint.reason_code == rg.REASON_CODE
    assert d_disjoint.detail.startswith("disjoint_hotspot:")

    d_class = rg.evaluate(TINYBLAS_DIFF, REAL_CPP_HOTSPOTS)
    assert d_class.skip is False
    assert d_class.reason_code == "hotspot_symbol_overlap"
    assert "tinyBLAS_Q0_AVX" in d_class.matched_symbols

    d_policy = rg.evaluate(POLICY_FUNCTOR_DIFF, REAL_CPP_HOTSPOTS)
    assert d_policy.skip is False
    assert d_policy.reason_code == "hotspot_symbol_overlap"
    assert "DequantizerQ4K_AVX2" in d_policy.matched_symbols


def test_hotspot_file_path_overlap_triggers_reprofile():
    hs_with_file = [{"symbol": "unrelated_sym", "file": "ggml/src/ggml-cpu/ops.cpp"}]
    dec = rg.evaluate(DISJOINT_RMSNORM_DIFF, hs_with_file)
    assert dec.skip is False
    assert dec.reason_code == "hotspot_file_overlap"
    assert dec.matched_files == ("ggml/src/ggml-cpu/ops.cpp",)


@pytest.mark.parametrize(
    "path",
    [
        "ggml/src/ggml-cpu/ggml-cpu-impl.h",
        "ggml/src/ggml-cpu/simd-mappings.hpp",
        "ggml/src/ggml-cuda/common.cuh",
        "ggml/src/ggml-cpu/quants.inc",
        "ggml/src/ggml-cpu/CMakeLists.txt",
        "cmake/common.cmake",
        "Makefile",
    ],
)
def test_header_shared_include_and_build_changes_fail_open(path):
    diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -10,3 +10,3 @@ static inline void helper_macro_x(\n"
        "-    int stride = 4;\n"
        "+    int stride = 8;\n"
    )
    dec = rg.evaluate(diff, REAL_CPP_HOTSPOTS)
    assert dec.skip is False
    assert dec.reason_code == "shared_header_or_build_change"
    assert rg.skip_reason(diff, REAL_CPP_HOTSPOTS) is None


@pytest.mark.parametrize(
    "bad_diff",
    [
        "",
        "   \n",
        "fatal: bad revision HEAD^",
        "+unframed_line_without_headers\n",
        "diff --git a/foo.cpp b/foo.cpp\nBinary files a/foo.cpp and b/foo.cpp differ\n",
        "diff --git a/foo.cpp b/foo.cpp\n--- a/foo.cpp\n+++ b/foo.cpp\n+missing_hunk_header\n",
    ],
)
def test_unparseable_or_binary_diff_fails_open(bad_diff):
    dec = rg.evaluate(bad_diff, REAL_CPP_HOTSPOTS)
    assert dec.skip is False
    assert dec.reason_code == "unparseable_or_empty_diff"
    assert rg.skip_reason(bad_diff, REAL_CPP_HOTSPOTS) is None


def test_empty_inventory_and_same_commit_fail_open():
    d_empty = rg.evaluate(DISJOINT_RMSNORM_DIFF, [])
    assert d_empty.skip is False and d_empty.reason_code == "empty_hotspot_inventory"

    d_unknown = rg.evaluate(DISJOINT_RMSNORM_DIFF, [{"symbol": "[unknown]"}])
    assert d_unknown.skip is False and d_unknown.reason_code == "empty_hotspot_inventory"

    d_same = rg.evaluate(
        DISJOINT_RMSNORM_DIFF,
        REAL_CPP_HOTSPOTS,
        prior_commit="deadbeef",
        keep_head="deadbeef",
    )
    assert d_same.skip is False and d_same.reason_code == "same_commit_reprofile"


def test_safe_keep_diff_fails_open_on_git_error_or_same_commit():
    def boom(*_args):
        raise subprocess.CalledProcessError(128, ["git", "diff"])

    assert rg.safe_keep_diff(boom, "/wt", "abc123") == ""
    called = []
    assert (
        rg.safe_keep_diff(
            lambda *a: called.append(a) or "diff",
            "/wt",
            "abc123",
            prior_commit="abc123",
        )
        == ""
    )
    assert called == []
