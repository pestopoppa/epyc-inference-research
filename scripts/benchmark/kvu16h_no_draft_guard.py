#!/usr/bin/env python3
"""Refuse request-local disabling of drafting and audit benchmark payloads."""

import argparse
import ast
import json
from pathlib import Path


class NoDraftIsolationError(ValueError):
    """A no-draft request would be sent to a drafted server."""


def assert_no_draft_server_isolation(payload: dict, *, server_has_draft: bool, arm_name: str = "") -> None:
    nested = payload.get("speculative")
    if server_has_draft and (payload.get("speculative.n_max") == 0 or
                             isinstance(nested, dict) and nested.get("n_max") == 0):
        raise NoDraftIsolationError(
            f"{arm_name or 'benchmark'}: speculative.n_max=0 requires a dedicated no-draft server"
        )


def _key(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def scan_bench_runners(root: Path) -> dict:
    """Inventory payload construction sites; unknown sites are violations (fail closed).

    This is a conservative syntactic audit, not a proof of arbitrary Python data flow.
    Established cross-function guards are checked explicitly and new sites require review.
    """
    base = root / "scripts" / "benchmark"
    if not base.is_dir():
        raise ValueError(f"benchmark directory not found: {base}")
    inventory, violations = [], []
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if path.name.startswith("test_") or path.name == "kvu16h_no_draft_guard.py":
            continue
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeError) as exc:
            violations.append({"path": rel, "reason": f"cannot parse: {exc}"})
            continue
        functions = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        sites = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if _key(key) == "speculative.n_max" or (_key(key) == "speculative" and isinstance(value, ast.Dict) and any(_key(k) == "n_max" for k in value.keys)):
                        sites.append(node.lineno)
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Subscript) and _key(t.slice) == "speculative.n_max" for t in node.targets):
                    sites.append(node.lineno)
            elif isinstance(node, ast.keyword) and node.arg == "speculative_n_max":
                sites.append(node.value.lineno)
        if not sites:
            continue
        def guarded(name):
            fn = functions.get(name)
            return bool(fn and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "assert_no_draft_server_isolation" for n in ast.walk(fn)))

        # These cross-function relationships are deliberately specific: an unrelated
        # import or guard elsewhere in a file must never silence a new finding.
        safe = False
        reason = "unreviewed speculative payload construction"
        if rel == "scripts/benchmark/kpf18/kpf18_gate.py" and len(sites) == 1 and functions["body_for"].lineno <= sites[0] <= functions["body_for"].end_lineno:
            safe = guarded("_req") and guarded("stream")
            reason = "both HTTP send paths refuse zero"
        elif rel == "scripts/benchmark/spec_rng_1_2/spec_rng_1_2.py":
            safe = guarded("post") and guarded("drive") and len(sites) == 2
            reason = "drafted-server send and drive refuse zero"
        elif rel == "scripts/benchmark/run_benchmark.py":
            # Each speculative_n_max call must be in a function with a guard.
            safe = all(any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno <= line <= n.end_lineno and guarded(n.name) for n in ast.walk(tree)) for line in sites)
            reason = "each executor caller refuses zero"
        elif rel == "scripts/benchmark/k35_stack_context_matrix_runner.py":
            check = functions.get("validate_scenario_speculation")
            safe = bool(check and any(isinstance(n, ast.Raise) for n in ast.walk(check)) and "has_draft_server" in ast.unparse(check) and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "validate_scenario_speculation" for n in ast.walk(tree))) and len(sites) == 1
            reason = "scenario validation refuses zero on drafted launches"
        elif rel == "scripts/benchmark/nemo_native_join.py":
            safe = len(sites) == 1 and "phase_payloads" in functions and not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in {"urlopen", "post", "request"} for n in ast.walk(tree))
            reason = "historical capture validation; no HTTP sender"
        record = {"path": rel, "lines": sorted(set(sites)), "guarded": safe, "reason": reason}
        inventory.append(record)
        if not safe:
            violations.append(record)
    return {"runners": inventory, "violations": violations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    result = scan_bench_runners(args.root)
    print(json.dumps(result, indent=2))
    return int(args.check and bool(result["violations"]))


if __name__ == "__main__":
    raise SystemExit(main())
