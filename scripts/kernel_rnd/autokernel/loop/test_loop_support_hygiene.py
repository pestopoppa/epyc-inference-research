from __future__ import annotations

import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / "loop_test_support"
RETIRED = {"test_resolved_recipe", "test_unified_planner", "test_campaign_control",
           "test_unified_driver", "test_driver_execution"}


def _imported(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[-1] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or "").split(".")[-1]
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.split(".")[-1].startswith("test_"):  # importlib.import_module
                yield node.value.split(".")[-1]


def test_support_package_never_imports_test_modules():
    bad = {p.name: n for p in SUPPORT.glob("*.py") for n in _imported(p) if n.startswith("test_")}
    assert not bad


def test_no_loop_test_imports_a_retired_hub():
    bad = {p.name: n for p in HERE.glob("test_*.py") if p != Path(__file__).resolve()
           for n in _imported(p) if n in RETIRED}
    assert not bad
