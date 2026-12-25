"""Prevent tests and shared fixtures from importing test modules (LOOP-91 D10 C6-10)."""

import ast
import re
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DIRS = ("controller", "execution", "evaluator")
_PENDING = set()


def _is_test_module(name: str) -> bool:
    return any(part.startswith("test_") and part != "test_support"
               for part in re.split(r"[./\\]", name))


def _import_lines(source: str) -> list[int]:
    nodes = list(ast.walk(ast.parse(source)))
    importlib_names = {"importlib"}
    dynamic_names = {"__import__"}
    for node in nodes:
        if isinstance(node, ast.Import):
            importlib_names.update(
                alias.asname or "importlib" for alias in node.names
                if alias.name.split(".")[0] == "importlib"
            )
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "importlib":
                dynamic_names.update(alias.asname or alias.name for alias in node.names)

    dynamic_names.update(importlib_names)
    found = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            names = [node.module or "", *(alias.name for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.Call):
            target = node.func
            while isinstance(target, ast.Attribute):
                target = target.value
            known_loader = isinstance(node.func, ast.Attribute) and node.func.attr in {
                "import_module", "spec_from_file_location",
            }
            if not known_loader and not (isinstance(target, ast.Name)
                                         and target.id in dynamic_names):
                continue
            names = [arg.value for arg in ast.walk(node)
                     if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        else:
            continue
        if any(_is_test_module(name) for name in names):
            found.append(node.lineno)
    return found


def _violations() -> list[str]:
    paths = [path for sub in _DIRS for path in (_ROOT / sub).rglob("test_*.py")]
    paths.extend((_ROOT / "test_support").rglob("*.py"))
    return [
        f"{path.relative_to(_ROOT)}:{line}"
        for path in sorted(paths)
        for line in _import_lines(path.read_text(encoding="utf-8"))
    ]


class TestNoTestToTestImports(unittest.TestCase):
    def test_zero_test_to_test_imports(self):
        offenders = {v.rsplit(":", 1)[0] for v in _violations()}
        self.assertEqual(sorted(offenders - _PENDING), [])

    def test_pending_list_only_shrinks(self):
        offenders = {v.rsplit(":", 1)[0] for v in _violations()}
        self.assertEqual(sorted(_PENDING - offenders), [])

    def test_shared_fixture_import_scan(self):
        for source in (
            "from . import test_example",
            "import package.test_example",
            'import importlib as il\nil.import_module(".test_example", __package__)',
            'from importlib import import_module as load\nload(name="pkg.test_example")',
            'importlib.util.spec_from_file_location("example", "/tmp/test_example.py")',
            '__import__("pkg.test_example")',
        ):
            with self.subTest(source=source):
                self.assertEqual(_import_lines(source),
                                 [len(source.splitlines())])
        self.assertEqual(_import_lines("from ..test_support import discovery"), [])
