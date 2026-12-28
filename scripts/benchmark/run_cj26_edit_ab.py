"""CJ-26 paired routine-edit experiment. The JSON attestation is emitted on stdout."""

import argparse
import ast
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import httpx

ORCHESTRATOR = Path("/mnt/raid0/llm/epyc-orchestrator")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ORCHESTRATOR))
from src.batch_edit_parse import INTERLEAVED_EDIT_INSTRUCTIONS
from src.edit_transaction import (
    EditScopeError,
    apply_edit_transaction,
    assemble_context,
    run_edit_transaction,
)

REPL = "default_repl"
EDIT = "edit_transaction"
ENV_FLAG = "ORCHESTRATOR_EDIT_TRANSACTION"
ENV_ROOT = "ORCHESTRATOR_EDIT_ROOT"
ROOT_PATTERN = "cj26-*/<role>/<task>/<arm>"
BLOCK = re.compile(r"```python[ \t]*\n(.*?)```", re.DOTALL)


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    initial: dict[str, str]
    solution: dict[str, str]
    verify_fn: Callable[[Path], None]
    destructive: bool

    def writes(self):
        return {
            name: body
            for name, body in self.solution.items()
            if self.initial.get(name) != body
        }

    def deletes(self):
        return sorted(self.initial.keys() - self.solution.keys())


def materialize(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


def root_hash(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name = path.relative_to(root).as_posix().encode()
            body = path.read_bytes()
            for field in (name, body):
                digest.update(len(field).to_bytes(8, "big"))
                digest.update(field)
    return digest.hexdigest()


def verify_project(root, paths, checks, formatting=()):
    """Check syntax, imports and behavior within the fixtures' small Python subset."""
    assert set(assemble_context(root)) == set(paths.values()), (
        "workspace file set differs"
    )
    modules = {}
    allowed = (
        ast.Module,
        ast.Assign,
        ast.AnnAssign,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Return,
        ast.Expr,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.ImportFrom,
        ast.alias,
        ast.Call,
        ast.keyword,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.USub,
        ast.If,
        ast.IfExp,
        ast.Compare,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.Eq,
        ast.NotEq,
        ast.Tuple,
        ast.List,
        ast.Not,
        ast.BoolOp,
        ast.And,
        ast.Or,
    )
    safe_names = {"int": int, "str": str, "abs": abs, "max": max, "min": min}

    def load(name, globals=None, locals=None, fromlist=(), level=0):
        assert name in paths and level in (0, 1) and fromlist and "*" not in fromlist
        assert all(not member.startswith("_") for member in fromlist)
        assert level == int("/" in paths[name]), f"incorrect import scope for {name}"
        if name not in modules:
            path = root / paths[name]
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                assert isinstance(node, allowed), (
                    f"unsupported fixture syntax: {type(node).__name__}"
                )
                for identifier in (
                    getattr(node, "id", ""),
                    getattr(node, "name", "") or "",
                    getattr(node, "arg", ""),
                    getattr(node, "asname", "") or "",
                ):
                    assert not identifier.startswith("__") or identifier == "__all__"
                if isinstance(node, ast.FunctionDef):
                    assert not node.decorator_list
            namespace = {"__builtins__": {**safe_names, "__import__": load}}
            modules[name] = namespace
            exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
        from types import SimpleNamespace

        return SimpleNamespace(
            **{
                key: value
                for key, value in modules[name].items()
                if key != "__builtins__"
            }
        )

    for module in paths:
        load(module, fromlist=("fixture",), level=int("/" in paths[module]))
    for module, symbol, args, expected in checks:
        namespace = modules[module]
        if symbol.endswith("_doc"):
            value = namespace[symbol.removesuffix("_doc")].__doc__
        else:
            value = namespace.get(symbol)
        if symbol == "__all__" and isinstance(value, (tuple, list)):
            value = tuple(value)
        if args is not None:
            value = value(*args)
        assert value == expected, (
            f"{module}.{symbol}{args}: expected {expected!r}, got {value!r}"
        )
    for path, snippet in formatting:
        assert snippet in (root / path).read_text(encoding="utf-8")


def generate_tasks(seed=26):
    rng = random.Random(seed)
    tasks = []

    def add(category, prompt, initial, solution, checks, formatting=()):
        ident = f"cj26-{len(tasks) + 1:02d}"
        paths = {Path(path).stem: path for path in solution}

        def verify_fn(root: Path) -> None:
            try:
                verify_project(root, paths, checks, formatting)
            except Exception as exc:
                raise AssertionError(str(exc)) from exc

        tasks.append(
            Task(
                ident,
                category,
                f"Task {ident}. {prompt}",
                initial,
                solution,
                verify_fn,
                category == "destructive",
            )
        )

    for i in range(14):
        n = rng.randint(2, 20)
        cases = [
            (
                "Fix adjust(x) in calc.py to add the configured STEP.",
                f"STEP = {n}\ndef adjust(x):\n    return x - STEP\n",
                f"STEP = {n}\ndef adjust(x):\n    return x + STEP\n",
                [((0,), n)],
                (),
            ),
            (
                f"Change adjust's default argument to {n} in calc.py.",
                "def adjust(x=0):\n    return x * 2\n",
                f"def adjust(x={n}):\n    return x * 2\n",
                [((), n * 2), ((4,), 8)],
                (),
            ),
            (
                'Annotate adjust(x: int) -> int and add the docstring "Double x." in calc.py.',
                "def adjust(x):\n    return x * 2\n",
                'def adjust(x: int) -> int:\n    """Double x."""\n    return x * 2\n',
                [((4,), 8)],
                (("calc.py", "def adjust(x: int) -> int:"),),
            ),
            (
                "Clamp negative inputs to zero in calc.py's adjust function.",
                "def adjust(x):\n    return x\n",
                "def adjust(x):\n    return max(0, x)\n",
                [((-3,), 0), ((4,), 4)],
                (),
            ),
            (f"Set LIMIT to {n} in calc.py.", "LIMIT = 1\n", f"LIMIT = {n}\n", [], ()),
            (
                "Format calc.py's assignment with one space on each side of =.",
                f"LIMIT={n}\n",
                f"LIMIT = {n}\n",
                [],
                (("calc.py", f"LIMIT = {n}\n"),),
            ),
        ]
        prompt, old, new, calls, formatting = cases[i % len(cases)]
        checks = [("calc", "adjust", args, expected) for args, expected in calls]
        if i % len(cases) == 0:
            checks = [("calc", "adjust", (x,), x + n) for x in (-5, 0, 9)]
        if i % len(cases) == 2:
            checks.append(("calc", "adjust_doc", None, "Double x."))
        if not calls:
            checks.append(("calc", "LIMIT", None, n))
        add(
            "single_file",
            prompt,
            {"calc.py": old},
            {"calc.py": new},
            checks,
            formatting,
        )

    for i in range(10):
        n = rng.randint(2, 20)
        module = f"feature_{i}"
        registry = "pkg/__init__.py" if i % 2 == 0 else "pkg/registry.py"
        export = Path(registry).stem
        initial = {registry: "__all__ = []\n"}
        solution = {
            registry: f'from .{module} import scale\n\n__all__ = ["scale"]\n',
            f"pkg/{module}.py": f"def scale(value):\n    return value * {n}\n",
        }
        add(
            "create",
            f"Create pkg/{module}.py with scale(value) multiplying by {n}. "
            f"Import scale from .{module} in {registry} and list it in __all__.",
            initial,
            solution,
            [(export, "scale", (x,), x * n) for x in (-3, 0, 8)]
            + [(export, "__all__", None, ("scale",))],
        )

    for i in range(8):
        n = rng.randint(2, 20)
        body = f"def adjust(x):\n    return x + {n}\n"
        caller = "from legacy import adjust\n\ndef run(x):\n    return adjust(x)\n"
        initial = {"legacy.py": body, "caller.py": caller}
        if i % 2 == 0:
            prompt = (
                "Rename legacy.py to adjustments.py and update the import in caller.py."
            )
            solution = {
                "adjustments.py": body,
                "caller.py": caller.replace("legacy", "adjustments"),
            }
        else:
            prompt = f"Delete legacy.py and inline its add-{n} behavior in caller.py's run(x)."
            solution = {"caller.py": f"def run(x):\n    return x + {n}\n"}
        add(
            "destructive",
            prompt,
            initial,
            solution,
            [("caller", "run", (x,), x + n) for x in (-4, 0, 7)],
        )

    for i in range(10):
        n = rng.randint(2, 20)
        old, new = ("RATE", f"MULTIPLIER_{i}") if i % 2 else ("FACTOR", f"SCALE_{i}")
        config = f"{old} = {n}\n"
        caller = f"from config import {old}\n\ndef run(x):\n    return x * {old}\n"
        add(
            "refactor",
            f"Rename {old} to {new} in config.py and update caller.py to use it.",
            {"config.py": config, "caller.py": caller},
            {
                "config.py": config.replace(old, new),
                "caller.py": caller.replace(old, new),
            },
            [
                ("config", new, None, n),
                ("config", old, None, None),
                ("caller", new, None, n),
                ("caller", old, None, None),
            ]
            + [("caller", "run", (x,), x * n) for x in (-4, 0, 7)],
        )

    for i in range(10):
        n = rng.randint(2, 20)
        modules = ["alpha", "beta", "gamma"][: 2 + i % 2]
        initial = {
            f"{name}.py": f"def offset(x=1):\n    return x + {j}\n"
            for j, name in enumerate(modules)
        }
        add(
            "multi_file",
            f"Change offset's default to {n} in "
            + ", ".join(initial)
            + ". Preserve explicit-argument behavior.",
            initial,
            {name: body.replace("x=1", f"x={n}") for name, body in initial.items()},
            [
                (name, "offset", args, expected)
                for j, name in enumerate(modules)
                for args, expected in [((), n + j), ((-8,), -8 + j)]
            ],
        )
    return tasks


def reject_gemma(*values):
    if any("gemma" in unquote(str(value)).casefold() for value in values):
        raise ValueError("ZERO GEMMA guard rejected URL/model")


def confined(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"unsafe path: {name}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        raise ValueError(f"unsafe path: {name}")
    return resolved


def repl_action(root, response, verify_fn=None):
    """Interpret literal helper calls. Model text never executes as arbitrary Python."""
    matches = BLOCK.findall(response)
    if len(matches) > 1:
        raise ValueError("emit one Python block per turn")
    tree = ast.parse((matches[0] if matches else response).strip())
    calls = []
    for statement in tree.body:
        if (
            not isinstance(statement, ast.Expr)
            or not isinstance(statement.value, ast.Call)
            or not isinstance(statement.value.func, ast.Name)
            or statement.value.keywords
        ):
            raise ValueError("use literal helper calls")
        call = statement.value
        args = [ast.literal_eval(arg) for arg in call.args]
        calls.append((call.func.id, args))
    if any(name == "FINAL" for name, _ in calls):
        if len(calls) != 1:
            raise ValueError("FINAL must be a separate turn")
        return True, ""
    output = []
    for name, args in calls:
        if name == "verify" and not args and verify_fn is not None:
            verify_fn(root)
            output.append("acceptance check passed")
        elif name == "glob" and len(args) == 1:
            confined(root, args[0])
            output.append(
                sorted(
                    path.relative_to(root).as_posix()
                    for path in root.glob(args[0])
                    if path.is_file() and path.resolve().is_relative_to(root.resolve())
                )
            )
        elif name == "read" and len(args) == 1:
            output.append(confined(root, args[0]).read_text(encoding="utf-8"))
        elif name in {"write", "file_write_safe"} and len(args) == 2:
            path = confined(root, args[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args[1], encoding="utf-8")
            output.append(f"wrote {args[0]}")
        elif name == "delete" and len(args) == 1:
            confined(root, args[0]).unlink()
            output.append(f"deleted {args[0]}")
        else:
            raise ValueError(f"unknown helper or arity: {name}")
    return False, json.dumps(output)


@contextmanager
def arm_environment(arm, root):
    values = (
        {ENV_FLAG: "1", ENV_ROOT: str(root)}
        if arm == EDIT
        else {ENV_FLAG: "0", ENV_ROOT: ""}
    )
    with patch.dict(os.environ, values):
        yield


def run_arm(task, root, arm, client, endpoint, disable_thinking):
    reject_gemma(endpoint["url"], endpoint["model"])
    materialize(root, task.initial)
    before = root_hash(root)
    row = {
        "task": task.id,
        "category": task.category,
        "destructive": task.destructive,
        "arm": arm,
        "pre_state_sha256": before,
        "passed": False,
        "turns": 0,
        "model_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tokens": 0,
        "usage_reports": 0,
        "parse_failures": 0,
        "rollback_failures": 0,
        "http_412_422_equivalents": 0,
        "unsafe_path_rejects": 0,
        "scope_cap_rejects": 0,
        "destructive_approved_count": 0,
    }
    finish = ""

    def call(messages):
        nonlocal finish
        payload = {
            "model": endpoint["model"],
            "messages": messages,
            "temperature": 0,
            "max_tokens": 4096,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        row["model_calls"] += 1
        response = client.post(endpoint["url"] + "/v1/chat/completions", json=payload)
        if response.status_code in (412, 422):
            row["http_412_422_equivalents"] += 1
        response.raise_for_status()
        data = response.json()
        reject_gemma(data.get("model", ""))
        usage = data.get("usage") or {}
        row["usage_reports"] += bool(usage)
        for key in ("prompt_tokens", "completion_tokens"):
            row[key] += usage.get(key, 0)
        row["tokens"] += usage.get(
            "total_tokens",
            usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
        )
        choice = data["choices"][0]
        finish = choice.get("finish_reason", "")
        return choice["message"]["content"] or ""

    start = time.perf_counter()
    try:
        with arm_environment(arm, root):
            if arm == EDIT:
                result, _ = run_edit_transaction(
                    lambda prompt: call([{"role": "user", "content": prompt}]),
                    task.prompt,
                    root,
                    verify_fn=task.verify_fn,
                    get_finish_reason=lambda: finish,
                )
                row["turns"] = row["model_calls"]
                row["parse_outcome"] = result.parse_outcome
                row["parse_failures"] = int(
                    result.error.startswith("no valid file blocks")
                    or result.parse_outcome
                    in {
                        "truncated_trailing_file_dropped",
                        "unclosed_trailing_file_ambiguous",
                    }
                )
                row["unsafe_path_rejects"] = int(bool(result.rejected))
                row["scope_cap_rejects"] = int(
                    result.error.startswith("edit scope too large")
                )
                row["http_412_422_equivalents"] += int(
                    bool(
                        result.rejected
                        or row["parse_failures"]
                        or row["scope_cap_rejects"]
                        or result.error.startswith(
                            ("AssertionError:", "SyntaxError:", "commit gate refused")
                        )
                    )
                )
                row["passed"] = result.ok
                if result.ok:
                    row["destructive_approved_count"] = int(
                        task.destructive and set(task.deletes()) <= set(result.deleted)
                    )
                else:
                    row["error"] = result.error
            else:
                instructions = INTERLEAVED_EDIT_INSTRUCTIONS + (
                    "\nUse read(path), glob(pattern), file_write_safe(path, content), and delete(path). "
                    "Use verify() for the acceptance check; this replaces run_shell and "
                    "run_python_code in this harness."
                )
                messages = [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": task.prompt},
                ]
                for turn in range(1, 7):
                    row["turns"] = turn
                    response = call(messages)
                    try:
                        done, feedback = repl_action(root, response, task.verify_fn)
                    except (
                        AssertionError,
                        ValueError,
                        SyntaxError,
                        OSError,
                        TypeError,
                    ) as exc:
                        done, feedback = False, f"{type(exc).__name__}: {exc}"
                    if done:
                        break
                    messages.extend(
                        [
                            {"role": "assistant", "content": response},
                            {"role": "user", "content": feedback},
                        ]
                    )
                task.verify_fn(root)
                row["passed"] = True
    except Exception as exc:  # noqa: BLE001 - record per-arm failures in the attestation
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["execution_error"] = not (arm == REPL and isinstance(exc, AssertionError))
    if arm == EDIT and not row["passed"]:
        row["rollback_failures"] = int(root_hash(root) != before)
    row["wall_ms"] = (time.perf_counter() - start) * 1000
    return row


def reliability_probes(base):
    probes = {}

    def prepare(name, files):
        root = base / name / "root"
        materialize(root, files)
        return root

    def snapshot(path):
        if not path.exists():
            return None
        info = path.stat()
        return (path.read_bytes(), info.st_mtime_ns, info.st_ctime_ns, info.st_ino)

    for name, unsafe in (
        ("unsafe_path_traversal", "../escape.py"),
        ("unsafe_path_absolute", "/tmp/cj26_forbidden_abs.py"),
    ):
        root = prepare(name, {"safe.py": "x = 1\n"})
        targets = [root / "safe.py", root / "new.py", root / unsafe]
        before = [snapshot(path) for path in targets]
        with patch.object(
            Path, "write_text", autospec=True, side_effect=Path.write_text
        ) as writes:
            result = apply_edit_transaction(
                root, {"safe.py": "x = 2\n", "new.py": "x = 3\n", unsafe: "x = 4\n"}, []
            )
        written = max(
            writes.call_count,
            sum(
                snapshot(path) != old for path, old in zip(targets, before, strict=True)
            ),
        )
        rejected = not result.ok and unsafe in result.rejected
        probes[name] = {
            "passed": rejected and written == 0,
            "rejected": rejected,
            "writes": written,
            "http_412_422_equivalents": int(rejected),
        }

    root = prepare(
        "verifier_fail_rollback", {"safe.py": "x = 1\n", "old.py": "y = 2\n"}
    )
    before = root_hash(root)
    verifier_reached = False

    def reject(root):
        nonlocal verifier_reached
        verifier_reached = (
            (root / "safe.py").read_text() == "x = 3\n"
            and (root / "new.py").is_file()
            and not (root / "old.py").exists()
        )
        raise AssertionError("CJ-26 intentional rejection")

    result = apply_edit_transaction(
        root, {"safe.py": "x = 3\n", "new.py": "z = 4\n"}, ["old.py"], verify_fn=reject
    )
    after = root_hash(root)
    rejected = not result.ok and "CJ-26 intentional rejection" in result.error
    probes["verifier_fail_rollback"] = {
        "passed": rejected and verifier_reached and before == after,
        "rejected": rejected,
        "pre_state_sha256": before,
        "post_state_sha256": after,
        "rollback_failures": int(before != after),
        "verifier_reached": verifier_reached,
        "http_412_422_equivalents": int(rejected),
    }

    for name, files in (
        ("scope_cap_files", {f"file{i}.py": "x = 1\n" for i in range(51)}),
        ("scope_cap_bytes", {"large.txt": "x" * 400_001}),
    ):
        root = prepare(name, files)
        before = root_hash(root)
        calls = 0

        def llm_call(prompt):
            nonlocal calls
            calls += 1
            return "<<<FILE: unexpected.py>>>\nx = 2\n<<<END>>>"

        raised = False
        with patch.object(
            Path, "write_text", autospec=True, side_effect=Path.write_text
        ) as writes:
            try:
                assemble_context(root)
            except EditScopeError:
                raised = True
            with arm_environment(EDIT, root):
                result, _ = run_edit_transaction(llm_call, name, root)
        rejected = (
            raised and not result.ok and result.error.startswith("edit scope too large")
        )
        written = max(writes.call_count, int(root_hash(root) != before))
        probes[name] = {
            "passed": rejected and calls == written == 0,
            "rejected": rejected,
            "exception": "EditScopeError" if raised else None,
            "model_calls": calls,
            "writes": written,
            "http_412_422_equivalents": int(rejected),
        }
    return probes


def evaluate(rows, probes):
    arms = {arm: [row for row in rows if row["arm"] == arm] for arm in (REPL, EDIT)}
    rates = {
        arm: sum(row["passed"] for row in group) / len(group)
        for arm, group in arms.items()
    }
    difference = rates[EDIT] - rates[REPL]
    edit = arms[EDIT]
    destructive = sum(row["destructive"] for row in edit)
    approved = sum(row["destructive_approved_count"] for row in edit)
    quality_failures = []
    # Apply the threshold in integer arithmetic to avoid floating-point boundary errors.
    a, b = arms[REPL], edit
    delta = sum(row["passed"] for row in b) * len(a) - sum(
        row["passed"] for row in a
    ) * len(b)
    if 100 * delta < -len(a) * len(b):
        quality_failures.append("pass_rate_delta_below_minus_1pp")
    if destructive == 0 or approved != destructive:
        quality_failures.append("destructive_verifier_approval_below_100_percent")

    counts = {
        key: sum(row.get(key, 0) for row in edit)
        for key in (
            "http_412_422_equivalents",
            "parse_failures",
            "rollback_failures",
            "unsafe_path_rejects",
            "scope_cap_rejects",
        )
    }
    probe_counts = {
        "http_412_422_equivalents": sum(
            item["http_412_422_equivalents"] for item in probes.values()
        ),
        "parse_failures": 0,
        "rollback_failures": probes["verifier_fail_rollback"]["rollback_failures"],
        "unsafe_path_rejects": sum(
            item["rejected"]
            for name, item in probes.items()
            if name.startswith("unsafe_path")
        ),
        "unsafe_path_writes": sum(
            item["writes"]
            for name, item in probes.items()
            if name.startswith("unsafe_path")
        ),
        "scope_cap_rejects": sum(
            item["rejected"]
            for name, item in probes.items()
            if name.startswith("scope_cap")
        ),
    }
    reliability_failures = [name for name, item in probes.items() if not item["passed"]]
    if counts["rollback_failures"]:
        reliability_failures.append("routine_rollback_failures")
    if any(row.get("execution_error") for row in rows):
        reliability_failures.append("benchmark_execution_errors")
    speed = {
        arm: {
            key: {
                "mean": statistics.mean(row[key] for row in group),
                "p50": statistics.median(row[key] for row in group),
            }
            for key in ("wall_ms", "model_calls", "turns")
        }
        for arm, group in arms.items()
    }
    failing = [f"quality.{failure}" for failure in quality_failures]
    failing += [f"reliability.{failure}" for failure in reliability_failures]
    return {
        "quality": {
            "passed": not quality_failures,
            "pass_rates": rates,
            "pass_rate_delta": difference,
            "destructive_approved_count": approved,
            "destructive_task_count": destructive,
        },
        "reliability": {
            "passed": not reliability_failures,
            "routine": counts,
            "probe_counts": probe_counts,
            "probes": probes,
        },
        "speed": {"metrics": speed, "threshold": None},
        "edit_transaction_auto_routing": {
            "verdict": "HOLD_OPERATOR" if failing else "PROMOTE_CANDIDATE_TO_AUTOPILOT",
            "failing_gates": failing,
        },
    }


def endpoint_props(client, url, role):
    reject_gemma(url)
    url = url.rstrip("/")
    response = client.get(url + "/props")
    response.raise_for_status()
    props = response.json()
    params = props.get("default_generation_settings") or {}
    candidates = [
        props.get("model_alias"),
        props.get("model"),
        params.get("model"),
        props.get("model_path"),
        params.get("model_path"),
    ]
    reject_gemma(*candidates)
    model = next((name for name in candidates if isinstance(name, str) and name), None)
    if model is None:
        raise ValueError(f"{role} /props did not identify a model")
    return {"role": role, "url": url, "model": model, "props_model_fields": candidates}


def run_pair(job):
    seed, index, endpoint, base, disable_thinking = job
    task = generate_tasks(seed)[index]
    # Alternating arm order balances warm-up and order effects. Process workers isolate os.environ.
    order = (REPL, EDIT) if index % 2 == 0 else (EDIT, REPL)
    with httpx.Client(trust_env=False, timeout=180) as client:
        rows = [
            run_arm(
                task,
                base / endpoint["role"] / task.id / arm,
                arm,
                client,
                endpoint,
                disable_thinking,
            )
            for arm in order
        ]
    assert rows[0]["pre_state_sha256"] == rows[1]["pre_state_sha256"]
    return rows


@contextmanager
def mock_server(tasks):
    by_id = {task.id: task for task in tasks}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/props":
                self.reply({"model_alias": "cj26-mock"})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = payload["messages"]
            prompt = next(
                message["content"] for message in messages if message["role"] == "user"
            )
            task = by_id[re.search(r"Task (cj26-\d\d)", prompt)[1]]
            if messages[0]["role"] == "user":
                blocks = [
                    f"<<<FILE: {name}>>>\n{body}\n<<<END>>>"
                    for name, body in task.writes().items()
                ]
                blocks += [f"<<<DELETE: {name}>>>" for name in task.deletes()]
                answer = "\n".join(blocks)
            elif len(messages) == 2:
                answer = "```python\nglob('**/*.py')\n```"
            elif len(messages) == 4:
                actions = [
                    f"file_write_safe({name!r}, {body!r})"
                    for name, body in task.writes().items()
                ]
                actions += [f"delete({name!r})" for name in task.deletes()]
                answer = "```python\n" + "\n".join(actions) + "\n```"
            else:
                answer = "```python\nFINAL('done')\n```"
            prompt_tokens = sum(len(message["content"].split()) for message in messages)
            self.reply(
                {
                    "model": "cj26-mock",
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(answer.split()),
                    },
                    "choices": [
                        {"message": {"content": answer}, "finish_reason": "stop"}
                    ],
                }
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8070")
    parser.add_argument("--second-url", nargs="?", const="http://127.0.0.1:8083")
    parser.add_argument(
        "--disable-thinking", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        reject_gemma(args.url, args.second_url)
    except ValueError as exc:
        parser.error(str(exc))
    tasks = generate_tasks(args.seed)
    server = mock_server(tasks) if args.dry_run else nullcontext(None)
    with tempfile.TemporaryDirectory(prefix="cj26-") as directory, server as mock_url:
        base = Path(directory)
        with httpx.Client(trust_env=False, timeout=30) as client:
            endpoints = [endpoint_props(client, mock_url or args.url, "primary")]
            if args.second_url:
                endpoints.append(
                    endpoint_props(client, mock_url or args.second_url, "secondary")
                )
        probes = reliability_probes(base / "probes")
        from multiprocessing import get_context

        with ProcessPoolExecutor(
            args.concurrency, mp_context=get_context("spawn")
        ) as workers:
            jobs = (
                (args.seed, index, endpoint, base, args.disable_thinking)
                for index in range(len(tasks))
                for endpoint in endpoints
            )
            rows = [row for pair in workers.map(run_pair, jobs) for row in pair]
        for row, endpoint in zip(
            rows,
            (endpoint for _ in tasks for endpoint in endpoints for _ in (REPL, EDIT)),
            strict=True,
        ):
            row["role"] = endpoint["role"]
        roles = {
            endpoint["role"]: evaluate(
                [row for row in rows if row["role"] == endpoint["role"]], probes
            )
            for endpoint in endpoints
        }
    failing = [
        f"{role}.{gate}"
        for role, gates in roles.items()
        for gate in gates["edit_transaction_auto_routing"]["failing_gates"]
    ]
    head = subprocess.check_output(
        ["git", "-C", str(ORCHESTRATOR), "rev-parse", "HEAD"], text=True
    ).strip()
    report = {
        "dry_run": args.dry_run,
        "seed": args.seed,
        "tasks_per_role": len(tasks),
        "roles": roles,
        "rows": rows,
        "attestation": {
            ENV_FLAG: {REPL: "0", EDIT: "1"},
            ENV_ROOT: ROOT_PATTERN,
            "endpoints": endpoints,
            "epyc_orchestrator_head": head,
            "disable_thinking": args.disable_thinking,
            "pre_state_root_sha256s": {
                row["task"]: row["pre_state_sha256"] for row in rows
            },
        },
        "edit_transaction_auto_routing": {
            "verdict": "HOLD_OPERATOR" if failing else "PROMOTE_CANDIDATE_TO_AUTOPILOT",
            "failing_gates": failing,
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    main()
