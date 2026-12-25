"""Keep loop tests and their shared fixtures independent of test modules."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / "loop_test_support"
LOADERS = {"import_module", "spec_from_file_location", "SourceFileLoader", "__import__"}


def _literal_targets(node, assignments, visited=frozenset()):
    """Resolve literal module names and path fragments, including local aliases."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.Name):
        if node.id not in visited:
            for value in assignments[node.id]:
                yield from _literal_targets(value, assignments, visited | {node.id})
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        left = list(_literal_targets(node.left, assignments, visited))
        right = list(_literal_targets(node.right, assignments, visited))
        yield from left
        yield from right
        if isinstance(node.op, ast.Add):
            yield from (prefix + suffix for prefix in left for suffix in right)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _literal_targets(child, assignments, visited)


def _imported(source):
    nodes = list(ast.walk(ast.parse(source)))
    importlib_modules = {"importlib"}
    loaders = {"__import__"}
    assignments = defaultdict(list)

    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "importlib":
                    importlib_modules.add(alias.asname or "importlib")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "importlib":
            for alias in node.names:
                if alias.name in LOADERS:
                    loaders.add(alias.asname or alias.name)
                elif alias.name in {"util", "machinery"}:
                    importlib_modules.add(alias.asname or alias.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    assignments[target.id].append(node.value)

    def is_loader(node, visited=frozenset()):
        if isinstance(node, ast.Name):
            return node.id in loaders or (
                node.id not in visited and any(
                    is_loader(value, visited | {node.id}) for value in assignments[node.id]
                )
            )
        if isinstance(node, ast.Attribute) and node.attr in LOADERS:
            base = node.value
            while isinstance(base, ast.Attribute):
                base = base.value
            return isinstance(base, ast.Name) and base.id in importlib_modules
        return False

    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                yield node.lineno, node.module
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.Call) and is_loader(node.func):
            for argument in [*node.args, *(kw.value for kw in node.keywords)]:
                for value in _literal_targets(argument, assignments):
                    yield node.lineno, value
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "import " in node.value:
            # Subprocess programs may embed imports in source strings.
            try:
                for _, value in _imported(node.value):
                    yield node.lineno, value
            except SyntaxError:
                pass


def _violations(paths, allowed=()):
    return sorted({
        (str(path.relative_to(HERE.parent)), line, module)
        for path in paths
        for line, target in _imported(path.read_text(encoding="utf-8"))
        for module in re.split(r"[./\\]", target)
        if module.isidentifier() and module.startswith("test_") and module not in allowed
    })


def test_support_package_never_imports_test_modules():
    assert not _violations(SUPPORT.rglob("*.py"))


def test_loop_tests_never_import_test_modules():
    assert not _violations(HERE.glob("test_*.py"), {"test_support", "loop_test_support"})
