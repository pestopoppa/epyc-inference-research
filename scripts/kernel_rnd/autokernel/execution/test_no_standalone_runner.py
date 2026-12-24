"""C6-18: pytest is the only supported runner (conftest.py isolates the host).

Guards against standalone-runner footers and stale "Run standalone" docstrings
regrowing in the test trees that were cleaned: execution/, evaluator/, loop/,
resource/, adapters/, and the top-level autokernel/test_*.py files.
"""
import pathlib
import re
import unittest

_AUTOKERNEL = pathlib.Path(__file__).resolve().parents[1]
_MAIN_CALL = re.compile(r"\bunittest\.main\s*\(")
_STANDALONE_DOC = re.compile(r"Run standalone \(no pytest needed\)", re.IGNORECASE)
_SUBTREES = ("execution", "evaluator", "loop", "resource", "adapters")


def _scoped_test_files():
    here = pathlib.Path(__file__).resolve()
    files = []
    for sub in _SUBTREES:
        files += sorted((_AUTOKERNEL / sub).glob("test_*.py"))
    files += sorted(_AUTOKERNEL.glob("test_*.py"))
    return [p for p in files if p != here]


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

    def test_no_unittest_main_call_regrows_in_scoped_trees(self):
        offenders = [
            str(p.relative_to(_AUTOKERNEL))
            for p in _scoped_test_files()
            if _MAIN_CALL.search(p.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])

    def test_no_standalone_docstring_regrows_in_scoped_trees(self):
        offenders = [
            str(p.relative_to(_AUTOKERNEL))
            for p in _scoped_test_files()
            if _STANDALONE_DOC.search(p.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])
