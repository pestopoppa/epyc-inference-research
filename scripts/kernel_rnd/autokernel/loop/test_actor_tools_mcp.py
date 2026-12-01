"""Bounded-output autokernel profile tools, tested without a live perf binary.

HS-4-P6 moved source exploration (``code_search``, ``peek``/``read_range``, ``grep``,
``peek_grep``) to the shared ``orchestrator`` MCP server; ``actor_tools_mcp`` stays
shrunk to the two autokernel-owned profile tools (``profile_top``, ``symbol_annotate``)
plus the C/C++ outline heuristic (``_outline_c``) consumed by ``hs4_p6_shared_core``.
"""
import asyncio
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autokernel.loop import actor_tools_mcp as t
from autokernel.loop import perf_cache as pc

CPP_FIXTURE = """\
#include <vector>
// void commented_out(int x) {
namespace iqk {

struct Scales8K {
    template <typename Q8>
    inline int process(const Q8& q8, int i) {
        if (i > 0) {
            for (int j = 0; j < i; ++j) { helper(j); }
        }
        return i;
    }
};

void prototype_only(int n);

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_K(int n, const void * vx,
                         size_t bx) {
    Dequantizer deq(vx, bx);
    call_something(n);
}

enum class Kind { A, B };

}  // namespace iqk

int main(int argc, char ** argv) {
    return 0;
}
"""


class OutlineHeuristic(unittest.TestCase):
    """`_outline_c` stays preserved for `hs4_p6_shared_core.load_actor_parser`."""

    def test_finds_functions_structs_and_templates_without_prototypes(self):
        entries = t._outline_c(CPP_FIXTURE.splitlines())
        rendered = "\n".join(text for _ln, _depth, text in entries)
        self.assertIn("namespace iqk", rendered)
        self.assertIn("struct Scales8K", rendered)
        self.assertIn("template <typename Q8> inline int process", rendered)
        self.assertIn("template <typename Dequantizer, int nrc_y> static void mul_mat_qX_K", rendered)
        self.assertIn("enum class Kind", rendered)
        self.assertIn("int main", rendered)
        for absent in ("prototype_only", "helper(", "call_something", "commented_out"):
            self.assertNotIn(absent, rendered)

    def test_hs4_p6_shared_core_imports_actor_parser_from_this_checkout(self):
        shared_core_path = Path("/workspace/scripts/harness/hs4_p6_shared_core.py")
        if not shared_core_path.is_file():
            self.skipTest("epyc-root hs4_p6_shared_core.py not present")
        spec = importlib.util.spec_from_file_location("hs4_p6_shared_core", shared_core_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        checkout = Path(__file__).resolve().parents[4]
        parser = mod.load_actor_parser(checkout)
        self.assertIs(parser, t._outline_c)


PERF_REPORT = """\
# To display the perf.data header info, please use --header/--header-only options.
#
# Samples: 12K of event 'cycles:P'
# Event count (approx.): 987654321
#
# Overhead  Shared Object     Symbol
# ........  ................  ......
#
""" + "".join(f"    {50 - i * 0.5:.2f}%  libggml-cpu.so    [.] kernel_{i}\n" for i in range(95)) + """

#
# (Cannot load tips.txt file, please install perf!)
#
"""

ANNOTATE_LINES = [" Percent |\tSource code & Disassembly of libggml-cpu.so for cycles:P "
                  "(900 samples, percent: local period)",
                  # address built, not literal: the PII pre-commit hook reads a
                  # 16-digit run as an account number
                  "-" * 60, "         :", f"         : 5    {0x1140:016x} <kernel_0>:"]
for _i in range(300):
    _pct = 0.0
    if _i in (100, 101, 150):
        _pct = {100: 30.0, 101: 20.0, 150: 10.0}[_i]
    elif _i % 10 == 0:
        _pct = 0.5
    ANNOTATE_LINES.append(f"  {_pct:6.2f} :   {0x1140 + _i * 4:x}:   vpdpbusd %zmm{_i % 32},%zmm1,%zmm2")
PERF_ANNOTATE = "\n".join(ANNOTATE_LINES) + "\n"


class Profiles(unittest.TestCase):

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.pdir = base / "profiles"
        (self.pdir / "run1").mkdir(parents=True)
        self.prof = self.pdir / "run1" / "perf.data"
        self.prof.write_bytes(b"\0" * 2048)
        (self.pdir / "notes.txt").write_text("x")
        self.outside = base / "other.data"
        self.outside.write_bytes(b"\0")
        os.symlink(self.outside, self.pdir / "link.data")
        self.dirs = [str(self.pdir)]

    def tearDown(self):
        self._td.cleanup()

    def _perf(self, stdout="", stderr="", rc=0):
        return mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], rc, stdout=stdout, stderr=stderr))

    def test_lists_profiles_when_none_given(self):
        out = t.profile_top(self.dirs)
        self.assertIn("1 profile(s)", out)
        self.assertIn("run1/perf.data", out)
        self.assertNotIn("notes.txt", out)
        self.assertNotIn("link.data", out)   # symlink leaving the dir is not listed

    def test_top_rows_truncated_and_clamped(self):
        with self._perf(PERF_REPORT) as run:
            out = t.profile_top(self.dirs, "run1/perf.data", limit=500, dso="libggml-cpu.so")
        argv = run.call_args[0][0]
        self.assertEqual(argv[:3], ["perf", "report", "--stdio"])
        for flag in ("--no-children", "--percent-limit", "--sort"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--sort") + 1], "dso,symbol")
        self.assertEqual(argv[argv.index("--dsos") + 1], "libggml-cpu.so")
        self.assertIn("limit clamped from 500 to max 80", out)
        rows = [ln for ln in out.splitlines() if "[.] kernel_" in ln]
        self.assertEqual(len(rows), 80)
        self.assertIn("showing top 80 of 95 rows", out)
        self.assertIn("Samples: 12K", out)
        self.assertNotIn("tips.txt", out)

    def test_no_samples_is_said_plainly(self):
        with self._perf("", "Error:\nThe perf.data data has no samples!\n", rc=255):
            out = t.profile_top(self.dirs, str(self.prof))
        self.assertIn("no samples", out)

    def test_profile_confined_to_profiles_dirs(self):
        with mock.patch.object(t.subprocess, "run") as run:
            for bad in (str(self.outside), "../other.data", "link.data", "/etc/passwd"):
                with self.subTest(bad=bad):
                    with self.assertRaises(t.ToolError):
                        t.profile_top(self.dirs, bad)
                    with self.assertRaises(t.ToolError):
                        t.symbol_annotate(self.dirs, bad, "kernel_0", "libggml-cpu.so")
        run.assert_not_called()

    def test_no_profiles_configured(self):
        self.assertIn("no --profiles", t.profile_top([]))
        with self.assertRaises(t.ToolError):
            t.profile_top([], "perf.data")

    def test_annotate_keeps_hottest_lines_in_order(self):
        with self._perf(PERF_ANNOTATE) as run:
            out = t.symbol_annotate(self.dirs, "run1/perf.data", "kernel_0", "libggml-cpu.so",
                                    max_lines=5000)
        argv = run.call_args[0][0]
        self.assertEqual(argv[:3], ["perf", "annotate", "--stdio"])
        self.assertEqual(argv[-1], "kernel_0")
        self.assertEqual(argv[argv.index("--dsos") + 1], "libggml-cpu.so")
        self.assertIn("max_lines clamped from 5000 to max 200", out)
        body = [ln for ln in out.splitlines() if " :   " in ln]
        self.assertLessEqual(len(body), 200)
        self.assertIn("[truncated:", out)
        pos = [out.index(f"{0x1140 + i * 4:x}:") for i in (100, 101, 150)]
        self.assertEqual(pos, sorted(pos))               # asm order preserved
        self.assertIn("     ...", out)                   # gaps marked

    def test_annotate_small_budget_keeps_only_the_hottest(self):
        with self._perf(PERF_ANNOTATE):
            out = t.symbol_annotate(self.dirs, "run1/perf.data", "kernel_0", "libggml-cpu.so",
                                    max_lines=3)
        body = [ln for ln in out.splitlines() if " :   " in ln]
        self.assertEqual(len(body), 3)
        for pct in ("30.00", "20.00", "10.00"):
            self.assertTrue(any(ln.strip().startswith(pct) for ln in body), pct)

    def test_annotate_no_samples(self):
        with self._perf("", "Error:\nThe perf.data data has no samples!\n", rc=0):
            out = t.symbol_annotate(self.dirs, "run1/perf.data", "nope", "libggml-cpu.so")
        self.assertIn("no samples for symbol 'nope'", out)


# `perf report --sort symbol --dsos libggml-cpu.so.0.16.0` rows as DS41 run 7's real
# profile prints them (cpu-raw-0316509f..., 2026-09-24; names verbatim).
Q4K1 = ("void (anonymous namespace)::mul_mat_qX_K_q8_2_X4_T<(anonymous namespace)::"
        "DequantizerQ4K_AVX2, 1>(int, void const*, unsigned long, DataInfo const&, int)")
Q4K2 = Q4K1.replace("AVX2, 1>", "AVX2, 2>")
Q4K3 = Q4K1.replace("AVX2, 1>", "AVX2, 3>")
GEMM3 = ("void (anonymous namespace)::tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float>"
         "::gemm4xN<3>(long, long, long, long)")
GEMM2 = GEMM3.replace("gemm4xN<3>", "gemm4xN<2>")
# perf 6.17 pads each `--sort symbol` row with `IPC  [IPC Coverage]` columns, which
# read `-      -` without branch data (seen verbatim in the 2026-09-24 smoke).
SYMBOL_REPORT = "# Samples: 114K of event 'cycles:u'\n#\n" + "".join(
    f"    {pct:.2f}%  [.] {name}{' ' * 45}-      -\n" for pct, name in (
        (19.28, Q4K1), (16.80, GEMM3), (3.93, Q4K2), (2.60, GEMM2), (2.14, Q4K3),
        (1.71, "ggml_compute_forward_flash_attn_ext"), (1.20, "ggml_vec_dot_f16")))
SYMBOLS = [(19.28, Q4K1), (16.80, GEMM3), (3.93, Q4K2), (2.60, GEMM2), (2.14, Q4K3),
           (1.71, "ggml_compute_forward_flash_attn_ext"), (1.20, "ggml_vec_dot_f16")]
NO_SAMPLES = subprocess.CompletedProcess(
    [], 0, stdout="", stderr="Error:\nThe measurement-record.data data has no samples!\n")


class SymbolResolution(unittest.TestCase):
    """DS41-C23: the planner typed `mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>`; perf
    matched it against the full demangled name, found nothing, and said the 114K-sample
    profile "has no samples!"."""

    def test_report_rows_drop_perfs_trailing_ipc_columns(self):
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=SYMBOL_REPORT, stderr="")):
            rows = t._dso_symbols("/x/measurement-record.data", "libggml-cpu.so.0.16.0")
        self.assertEqual(rows, SYMBOLS)

    def test_the_run7_short_name_resolves_to_the_full_name(self):
        self.assertEqual(t.resolve_symbol("mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>", SYMBOLS),
                         ("resolved", Q4K1))

    def test_spacing_and_namespace_do_not_matter(self):
        for typed in ("(anonymous namespace)::mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2,1>",
                      "mul_mat_qX_K_q8_2_X4_T<(anonymous namespace)::DequantizerQ4K_AVX2, 1>(int, "
                      "void const*, unsigned long, DataInfo const&, int)"):
            with self.subTest(typed=typed):
                self.assertEqual(t.resolve_symbol(typed, SYMBOLS), ("resolved", Q4K1))

    def test_template_instances_are_never_guessed_between(self):
        kind, found = t.resolve_symbol("mul_mat_qX_K_q8_2_X4_T", SYMBOLS)
        self.assertEqual(kind, "ambiguous")
        self.assertEqual([name for _p, name in found], [Q4K1, Q4K2, Q4K3])

    def test_exact_and_plain_c_names_and_misses(self):
        self.assertEqual(t.resolve_symbol(Q4K1, SYMBOLS), ("exact", Q4K1))
        self.assertEqual(t.resolve_symbol("ggml_vec_dot_f16", SYMBOLS), ("exact", "ggml_vec_dot_f16"))
        self.assertEqual(t.resolve_symbol("gemm4xN<3>", SYMBOLS), ("resolved", GEMM3))
        self.assertEqual(t.resolve_symbol("not_a_symbol", SYMBOLS), ("none", None))

    def _profiles(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        pdir = Path(td.name) / "profiles"
        pdir.mkdir()
        (pdir / "measurement-record.data").write_bytes(b"\0" * 2048)
        return [str(pdir)]

    def test_annotate_resolves_then_annotates_the_full_name(self):
        dirs = self._profiles()
        calls = [NO_SAMPLES,
                 subprocess.CompletedProcess([], 0, stdout=SYMBOL_REPORT, stderr=""),
                 subprocess.CompletedProcess([], 0, stdout=PERF_ANNOTATE, stderr="")]
        with mock.patch.object(t.subprocess, "run", side_effect=calls) as run:
            out = t.symbol_annotate(dirs, "measurement-record.data",
                                    "mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>",
                                    "libggml-cpu.so.0.16.0")
        report_argv = run.call_args_list[1][0][0]
        self.assertEqual(report_argv[report_argv.index("--sort") + 1], "symbol")
        self.assertEqual(report_argv[report_argv.index("--dsos") + 1], "libggml-cpu.so.0.16.0")
        self.assertEqual(run.call_args_list[2][0][0][-1], Q4K1)
        self.assertIn("resolved", out)
        self.assertIn("30.00", out)
        self.assertNotIn("no samples", out)

    def test_an_exact_name_costs_one_perf_call(self):
        dirs = self._profiles()
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_ANNOTATE, stderr="")) as run:
            t.symbol_annotate(dirs, "measurement-record.data", Q4K1, "libggml-cpu.so.0.16.0")
        self.assertEqual(run.call_count, 1)

    def test_ambiguous_returns_the_candidates_and_does_not_annotate(self):
        dirs = self._profiles()
        calls = [NO_SAMPLES, subprocess.CompletedProcess([], 0, stdout=SYMBOL_REPORT, stderr="")]
        with mock.patch.object(t.subprocess, "run", side_effect=calls) as run:
            out = t.symbol_annotate(dirs, "measurement-record.data", "mul_mat_qX_K_q8_2_X4_T",
                                    "libggml-cpu.so.0.16.0")
        self.assertEqual(run.call_count, 2)
        self.assertIn("matches 3 sampled symbols", out)
        for name in (Q4K1, Q4K2, Q4K3):
            self.assertIn(name, out)
        self.assertIn("19.28%", out)

    def test_a_real_miss_says_so_after_checking_the_symbol_list(self):
        dirs = self._profiles()
        calls = [NO_SAMPLES, subprocess.CompletedProcess([], 0, stdout=SYMBOL_REPORT, stderr="")]
        with mock.patch.object(t.subprocess, "run", side_effect=calls):
            out = t.symbol_annotate(dirs, "measurement-record.data", "not_a_symbol",
                                    "libggml-cpu.so.0.16.0")
        self.assertIn("no samples for symbol 'not_a_symbol'", out)
        self.assertIn("no sampled symbol of that dso matches", out)


class PerfCacheIntegration(unittest.TestCase):
    """DS41-C20d: `profile_top`/`symbol_annotate` served from a `PerfCache` must be
    byte-identical to the uncached call, must never serve a changed profile from a
    stale entry, and must lazily cache `symbol_annotate` per symbol -- all without
    a real `perf` (every `perf` invocation here is `subprocess.run`, mocked)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = Path(self._td.name)
        self.pdir = base / "profiles"
        self.pdir.mkdir()
        self.prof = self.pdir / "measurement-record.data"
        self.prof.write_bytes(b"\0" * 4096)
        self.dirs = [str(self.pdir)]
        self.cache_root = str(base / "cache")

    def _cache(self):
        return pc.PerfCache(cache_root=self.cache_root, perf_ver="perf version 6.17.13 (test)")

    def test_cache_hit_is_byte_identical_to_the_uncached_call(self):
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")):
            uncached = t.profile_top(self.dirs, "measurement-record.data", limit=50,
                                     dso="libggml-cpu.so")
        cache = self._cache()
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")) as run:
            first = t.profile_top(self.dirs, "measurement-record.data", limit=50,
                                  dso="libggml-cpu.so", cache=cache)
            second = t.profile_top(self.dirs, "measurement-record.data", limit=50,
                                   dso="libggml-cpu.so", cache=cache)
        self.assertEqual(run.call_count, 1)          # second call never re-ran perf
        self.assertEqual(first, uncached)             # identical to today's uncached output
        self.assertEqual(second, uncached)

    def test_bounds_still_hold_through_the_cache(self):
        cache = self._cache()
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")):
            out = t.profile_top(self.dirs, "measurement-record.data", limit=500,
                                dso="libggml-cpu.so", cache=cache)
            out2 = t.profile_top(self.dirs, "measurement-record.data", limit=500,
                                 dso="libggml-cpu.so", cache=cache)  # served from cache
        for text in (out, out2):
            self.assertIn("limit clamped from 500 to max 80", text)
            rows = [ln for ln in text.splitlines() if "[.] kernel_" in ln]
            self.assertEqual(len(rows), 80)
            self.assertIn("showing top 80 of 95 rows", text)

    def test_a_new_limit_is_served_from_the_same_cached_report_call(self):
        """`limit` never reaches perf's own argv, so varying it must cost zero
        extra perf calls once the (profile, dso) report is cached."""
        cache = self._cache()
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")) as run:
            small = t.profile_top(self.dirs, "measurement-record.data", limit=5,
                                  dso="libggml-cpu.so", cache=cache)
            large = t.profile_top(self.dirs, "measurement-record.data", limit=40,
                                  dso="libggml-cpu.so", cache=cache)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(len([ln for ln in small.splitlines() if "[.] kernel_" in ln]), 5)
        self.assertEqual(len([ln for ln in large.splitlines() if "[.] kernel_" in ln]), 40)

    def test_a_changed_profile_is_never_served_stale(self):
        cache = self._cache()
        report_v2 = PERF_REPORT.replace("987654321", "111111111")
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")) as run:
            first = t.profile_top(self.dirs, "measurement-record.data", cache=cache)
        # The loop writes a NEW profile at the same path (a fresh measurement round).
        import time
        time.sleep(0.01)
        self.prof.write_bytes(b"\1" * 8192)
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=report_v2, stderr="")) as run2:
            second = t.profile_top(self.dirs, "measurement-record.data", cache=cache)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run2.call_count, 1)          # not zero: the change was NOT a hit
        self.assertIn("987654321", first)
        self.assertIn("111111111", second)
        self.assertNotIn("111111111", first)

    def test_symbol_annotate_lazily_caches_per_symbol(self):
        cache = self._cache()
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_ANNOTATE, stderr="")) as run:
            first = t.symbol_annotate(self.dirs, "measurement-record.data", "kernel_0",
                                      "libggml-cpu.so", cache=cache)
            second = t.symbol_annotate(self.dirs, "measurement-record.data", "kernel_0",
                                       "libggml-cpu.so", cache=cache)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(first, second)
        self.assertIn("kernel_0", first)

    def test_a_different_symbol_is_a_separate_lazy_entry(self):
        cache = self._cache()
        annotate_calls = []

        def fake_run(cmd, **kw):
            annotate_calls.append(cmd[-1])
            return subprocess.CompletedProcess([], 0, stdout=PERF_ANNOTATE, stderr="")

        with mock.patch.object(t.subprocess, "run", side_effect=fake_run):
            t.symbol_annotate(self.dirs, "measurement-record.data", "kernel_0",
                              "libggml-cpu.so", cache=cache)
            t.symbol_annotate(self.dirs, "measurement-record.data", "kernel_1",
                              "libggml-cpu.so", cache=cache)
            t.symbol_annotate(self.dirs, "measurement-record.data", "kernel_0",
                              "libggml-cpu.so", cache=cache)  # repeat: must not re-run
        self.assertEqual(annotate_calls, ["kernel_0", "kernel_1"])

    def test_the_resolve_helper_call_is_also_cached(self):
        """symbol_annotate's short-name resolution (DS41-C23) shells to `perf report
        --sort symbol` on its own; a repeat lookup for a DIFFERENT short name that
        resolves against the same dso's symbol list must not re-run that report --
        only the actual (per-symbol) annotate calls differ."""
        cache = self._cache()
        calls = {"report": 0, "annotate": 0}
        no_samples = ("", "Error:\nThe measurement-record.data data has no samples!\n")

        def fake_run(cmd, **kw):
            if cmd[1] == "report":
                calls["report"] += 1
                return subprocess.CompletedProcess([], 0, stdout=SYMBOL_REPORT, stderr="")
            calls["annotate"] += 1
            symbol = cmd[-1]
            if symbol in (Q4K1, Q4K2):  # perf's own full demangled names: real samples
                return subprocess.CompletedProcess([], 0, stdout=PERF_ANNOTATE, stderr="")
            stdout, stderr = no_samples   # a short/typed name perf cannot match verbatim
            return subprocess.CompletedProcess([], 0, stdout=stdout, stderr=stderr)

        with mock.patch.object(t.subprocess, "run", side_effect=fake_run):
            t.symbol_annotate(self.dirs, "measurement-record.data",
                              "mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>",
                              "libggml-cpu.so.0.16.0", cache=cache)
            t.symbol_annotate(self.dirs, "measurement-record.data",
                              "mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 2>",
                              "libggml-cpu.so.0.16.0", cache=cache)
        # One `perf report --sort symbol` resolves BOTH short names from the cached
        # symbol list. Four annotate calls (2 per symbol_annotate: the short-name
        # probe that misses verbatim, then the resolved full name) are each a
        # genuinely distinct perf argv -- caching cannot and should not collapse
        # those, only the shared resolve-report call.
        self.assertEqual(calls["report"], 1)
        self.assertEqual(calls["annotate"], 4)

    def test_no_cache_argument_is_unchanged_behavior(self):
        """cache=None (every call site that predates DS41-C20d) must still run perf
        every time -- the cache is opt-in per call, never a hidden global."""
        with mock.patch.object(t.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=PERF_REPORT, stderr="")) as run:
            t.profile_top(self.dirs, "measurement-record.data", dso="libggml-cpu.so")
            t.profile_top(self.dirs, "measurement-record.data", dso="libggml-cpu.so")
        self.assertEqual(run.call_count, 2)


class ServerEntry(unittest.TestCase):

    def test_args_accept_repeated_profiles_with_or_without_root(self):
        ns = t.parse_args(["--root", "/x", "--profiles", "/a", "--profiles", "/b"])
        self.assertEqual(ns.root, "/x")
        self.assertEqual(ns.profiles, ["/a", "/b"])
        ns2 = t.parse_args(["--profiles", "/a"])
        self.assertIsNone(ns2.root)
        self.assertEqual(ns2.profiles, ["/a"])

    def test_module_imports_without_mcp_and_exposes_profile_tools_only(self):
        # the SDK is imported only in build_server(); plain functions must not need it
        self.assertTrue(callable(t.profile_top))
        self.assertTrue(callable(t.symbol_annotate))
        self.assertNotIn("mcp", t.__dict__)
        for moved in ("read_range", "grep", "outline", "code_search"):
            self.assertNotIn(moved, t.__dict__)

    def test_build_server_registers_only_profile_top_and_symbol_annotate(self):
        try:
            from fastmcp import Client
        except ImportError:
            self.skipTest("fastmcp not installed in this environment")
        with tempfile.TemporaryDirectory() as tmp:
            server = t.build_server(profile_dirs=[tmp])

            async def _names():
                async with Client(server) as client:
                    return {tool.name for tool in await client.list_tools()}

            self.assertEqual(asyncio.run(_names()), {"profile_top", "symbol_annotate"})


if __name__ == "__main__":
    unittest.main()
