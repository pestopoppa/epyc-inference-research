"""C6-18: pytest is the only supported runner (conftest.py isolates the host)."""
import pathlib
import unittest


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
