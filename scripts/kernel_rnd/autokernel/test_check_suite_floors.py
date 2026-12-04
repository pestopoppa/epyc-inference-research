#!/usr/bin/env python3
"""The suite-floor guard, mutation-tested.

A guard is only worth its line count if it goes red when the thing it watches breaks.
Every test here drives the guard through a REAL pytest collection in a temporary
directory, because the failure this guard exists to catch -- a suite that quietly got
smaller -- is invisible to any check that trusts a number it was handed.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from autokernel import check_suite_floors as floors


_ONE_TEST = """
def test_a():
    assert True
"""

_THREE_TESTS = _ONE_TEST + """
def test_b():
    assert True


def test_c():
    assert True
"""

_DOES_NOT_IMPORT = """
import a_module_that_is_not_installed_anywhere  # noqa: F401


def test_a():
    assert True
"""


class Collection(unittest.TestCase):
    def suite(self, body: str):
        tmp = tempfile.TemporaryDirectory()
        (Path(tmp.name) / "test_sample.py").write_text(body, encoding="utf-8")
        return tmp

    def test_it_counts_what_pytest_actually_collects(self):
        with self.suite(_THREE_TESTS) as tmp:
            self.assertEqual(floors.collected(("test_sample.py",), root=Path(tmp)), 3)

    def test_a_suite_that_shrank_is_a_different_number(self):
        """The mutation: the same path, fewer tests. This is the whole point."""
        with self.suite(_THREE_TESTS) as tmp:
            before = floors.collected(("test_sample.py",), root=Path(tmp))
        with self.suite(_ONE_TEST) as tmp:
            after = floors.collected(("test_sample.py",), root=Path(tmp))
        self.assertEqual((before, after), (3, 1))

    def test_a_collection_error_raises_and_is_never_laundered_to_zero(self):
        """A suite that fails to import must not read as a suite that shrank to 0.

        Returning 0 here would be the exact defect the guard refuses -- an error
        rendered as a plausible number -- and it would then be reported as a floor
        violation, which names the wrong cause.
        """
        with self.suite(_DOES_NOT_IMPORT) as tmp:
            with self.assertRaises(RuntimeError):
                floors.collected(("test_sample.py",), root=Path(tmp))

    def test_a_path_matching_nothing_raises_rather_than_returning_zero(self):
        with self.suite(_ONE_TEST) as tmp:
            with self.assertRaises(RuntimeError):
                floors.collected(("no_such_test_file.py",), root=Path(tmp))


class Floors(unittest.TestCase):
    def test_every_declared_floor_is_met_by_the_real_suites(self):
        """The guard's own subject. If this fails, a suite really did shrink."""
        for name, (floor, paths) in floors.SUITE_FLOORS.items():
            with self.subTest(suite=name):
                self.assertGreaterEqual(floors.collected(paths), floor)

    def test_the_declared_paths_all_exist(self):
        """A floor over a path that no longer exists is a floor over nothing."""
        for name, (_floor, paths) in floors.SUITE_FLOORS.items():
            for path in paths:
                with self.subTest(suite=name, path=path):
                    self.assertTrue((floors.REPO_ROOT / path).exists(), path)

    def test_the_workflow_runs_every_suite_through_the_floor_runner(self):
        """C5-14/C6-13: CI executes `--run <suite>`, so the floored paths ARE the run.

        The paths used to be written twice -- here and in the workflow -- and drifted.
        Now the workflow names the suite, and the paths live only in SUITE_FLOORS.
        """
        workflow = (floors.REPO_ROOT
                    / ".github/workflows/autokernel-guards.yml").read_text("utf-8")
        for name in floors.SUITE_FLOORS:
            with self.subTest(suite=name):
                self.assertIn(f'check_suite_floors.py --run "{name}"', workflow)
        for path in floors.SUITE_FLOORS["the decision arithmetic"][1]:
            with self.subTest(path=path):
                self.assertNotIn(path, workflow, "paths belong only to SUITE_FLOORS")

    def test_no_workflow_job_is_gated_behind_another(self):
        """C5-01/C6-01: a red guard must never skip the tests (no `needs:`)."""
        workflow = (floors.REPO_ROOT
                    / ".github/workflows/autokernel-guards.yml").read_text("utf-8")
        self.assertIsNone(re.search(r"(?m)^\s+needs:", workflow))
        for job in ("size-guard:", "lint:", "decision-arithmetic:", "resource-plane:",
                    "loop-tests:", "standalone-c6:"):
            self.assertIn(f"\n  {job}\n", workflow)

    def test_main_refuses_a_floor_the_suite_cannot_meet(self):
        """Mutation-test of the exit code, not just of the count."""
        original = dict(floors.SUITE_FLOORS)
        try:
            floors.SUITE_FLOORS.clear()
            floors.SUITE_FLOORS["impossible"] = (
                10_000, ("scripts/kernel_rnd/autokernel/loop/",))
            self.assertEqual(floors.main([]), 1)
            floors.SUITE_FLOORS.clear()
            floors.SUITE_FLOORS["met"] = (1, ("scripts/kernel_rnd/autokernel/loop/",))
            self.assertEqual(floors.main([]), 0)
        finally:
            floors.SUITE_FLOORS.clear()
            floors.SUITE_FLOORS.update(original)


class RunSuite(unittest.TestCase):
    """`--run`: one pytest invocation, floor checked from that run (C5-14)."""

    def _run(self, files: dict[str, str], floor: int) -> tuple[int, str]:
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in files.items():
                (Path(tmp) / name).write_text(body, encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = floors.run_suite("s", root=Path(tmp),
                                        floors={"s": (floor, tuple(sorted(files)))})
            return code, out.getvalue()

    def test_a_met_floor_exits_zero(self):
        code, out = self._run({"test_sample.py": _THREE_TESTS}, 3)
        self.assertEqual(code, 0)
        self.assertIn("3 ran, floor 3", out)

    def test_a_floor_above_the_count_exits_one(self):
        code, out = self._run({"test_sample.py": _THREE_TESTS}, 4)
        self.assertEqual(code, 1)
        self.assertIn("SHRANK", out)

    def test_exit_status_is_pytests_own_on_failure(self):
        code, _ = self._run({"test_sample.py": "def test_a():\n    assert False\n"}, 1)
        self.assertEqual(code, 1)  # pytest: tests failed

    def test_an_import_error_prints_the_root_cause_in_full(self):
        code, out = self._run({"test_sample.py": _DOES_NOT_IMPORT,
                               "test_other.py": _ONE_TEST}, 1)
        self.assertEqual(code, 2)  # pytest: interrupted by collection errors
        self.assertIn("ModuleNotFoundError", out)
        self.assertIn("a_module_that_is_not_installed_anywhere", out)


class FirstErrorBlock(unittest.TestCase):
    def test_it_returns_the_first_block_not_the_tail(self):
        output = ("==== ERRORS ====\n"
                  "____ ERROR collecting test_a.py ____\n"
                  "E   ModuleNotFoundError: No module named 'yaml'\n"
                  "____ ERROR collecting test_b.py ____\n"
                  "E   something else\n"
                  "==== short test summary info ====\n")
        block = floors.first_error_block(output)
        self.assertIn("No module named 'yaml'", block)
        self.assertNotIn("something else", block)

    def test_it_falls_back_to_the_tail_without_an_error_block(self):
        self.assertEqual(floors.first_error_block("x" * 3000), "x" * 2000)


if __name__ == "__main__":
    unittest.main()
