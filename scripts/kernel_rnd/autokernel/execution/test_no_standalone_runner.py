"""C6-18: pytest is the only supported runner (conftest.py isolates the host).

Checks every test module in the AutoKernel package for standalone runners.
"""
import pathlib
import re
import unittest

_AUTOKERNEL = pathlib.Path(__file__).resolve().parents[1]
_MAIN_CALL = re.compile(r"\bunittest\.main\s*\(")
_STANDALONE_DOC = re.compile(r"\brun\s+standalone\b", re.IGNORECASE)


def _package_test_files():
    return sorted(_AUTOKERNEL.rglob("test_*.py"))


class NoStandaloneRunner(unittest.TestCase):
    def test_execution_tests_have_no_main_footer(self):
        here = pathlib.Path(__file__)
        footer = 'if __name__ == "__main__"'
        offenders = [
            p.name
            for p in here.parent.glob("test_*.py")
            if p != here and footer in p.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [])

    def test_no_unittest_main_call_regrows_in_package(self):
        offenders = [
            str(p.relative_to(_AUTOKERNEL))
            for p in _package_test_files()
            if _MAIN_CALL.search(p.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])

    def test_no_standalone_docstring_regrows_in_package(self):
        offenders = [
            str(p.relative_to(_AUTOKERNEL))
            for p in _package_test_files()
            if _STANDALONE_DOC.search(p.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])
