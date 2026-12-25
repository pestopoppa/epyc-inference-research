"""No test_*.py module may import another test_*.py module (LOOP-91 D10 C6-10)."""
import ast
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DIRS = ("controller", "execution", "evaluator")


def _violations() -> list[str]:
    found = []
    for sub in _DIRS:
        for path in sorted((_ROOT / sub).rglob("test_*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    names = [a.name for a in node.names]
                    mods = (node.module or "").split(".") + names
                elif isinstance(node, ast.Import):
                    mods = [p for a in node.names for p in a.name.split(".")]
                else:
                    continue
                if any(m.startswith("test_") and m != "test_support" for m in mods):
                    found.append(f"{path.relative_to(_ROOT)}:{node.lineno}")
    return found


class TestNoTestToTestImports(unittest.TestCase):
    def test_zero_test_to_test_imports(self):
        offenders = {v.rsplit(":", 1)[0] for v in _violations()}
        self.assertEqual(sorted(offenders - _PENDING), [])  # ratchet: no new ones

    def test_pending_list_only_shrinks(self):
        offenders = {v.rsplit(":", 1)[0] for v in _violations()}
        self.assertEqual(sorted(_PENDING - offenders), [])  # delete fixed files here


# Controller files still importing another test module (controller/ code budget has
# only ~400 lines of headroom, so their fixtures need a home outside controller/).
_PENDING = {
    "controller/test_all_strategy_acceptance_red.py",
    "controller/test_asm_planner_surface.py",
    "controller/test_c6_admission_integration.py",
    "controller/test_champion.py",
    "controller/test_gpu_source_adapter.py",
    "controller/test_gpu_source_correctness_parser.py",
}
