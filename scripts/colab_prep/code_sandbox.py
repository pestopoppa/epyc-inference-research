"""Process-isolated benchmark scoring for trusted oracles and model-generated Python.

Temporary directories and process groups isolate ordinary benchmark side effects.
Use an OS security boundary when running adversarial submissions.
"""

import ast
from concurrent.futures import ProcessPoolExecutor
import io
from itertools import repeat
import json
import keyword
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import zipfile


_PREAMBLE = """\
from typing import List, Optional, Tuple, Dict, Set, Any
from collections import defaultdict, deque, Counter
import math, heapq, bisect, itertools, functools

"""
_FIXTURE_ARCHIVE = "prl_pilot_stdin_cases.zip"
_FIXTURE_PREFIX = (
    'TEST_CASES = __import__("json").loads('
    f'__import__("zipfile").ZipFile("{_FIXTURE_ARCHIVE}").read('
)
_FIXTURE_SUFFIX = "))"
_PARENT_DEATH_GUARD = """\
import ctypes as _sc_ctypes, os as _sc_os, signal as _sc_signal
if _sc_ctypes.CDLL(None, use_errno=True).prctl(1, _sc_signal.SIGKILL, 0, 0, 0) != 0:
    raise RuntimeError("Unable to install parent-death guard")
if _sc_os.getppid() == 1:
    raise SystemExit("Scorer parent exited")
del _sc_ctypes, _sc_os, _sc_signal
""" if sys.platform == "linux" else ""


def extract_code_block(answer: str, language: str = "python") -> str:
    """Extract the first preferred fence, a raw module, or a code snippet."""
    for pattern in (rf"```{re.escape(language)}\s*\n(.*?)```", r"```\w*\s*\n(.*?)```"):
        match = re.search(pattern, answer, re.DOTALL)
        if match:
            return match.group(1).strip()

    code = answer.strip()
    if language == "python":
        try:
            module = ast.parse(code)
        except (SyntaxError, ValueError):
            pass
        else:
            if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                   for node in module.body):
                return code
        match = re.search(r"((?:def|class)\s+\w+.*?)(?:\n\n|\Z)", answer, re.DOTALL)
        if match:
            return match.group(1).strip()

    if code.startswith(("def ", "class ", "import ", "from ", "n ", "t ",
                        "for ", "while ", "if ", "#")) or _uses_stdin(code):
        return code
    return ""


def _uses_stdin(code):
    return "input()" in code or "sys.stdin" in code


def _prepend_preamble(code):
    preamble = _PARENT_DEATH_GUARD + _PREAMBLE
    try:
        tree = ast.parse(code)
        futures = [node for node in tree.body
                   if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
        if futures:
            compile(code, "<solution>", "exec", dont_inherit=True)
            last = futures[-1]
            lines = code.encode().splitlines(keepends=True)
            cut = sum(map(len, lines[:last.end_lineno - 1])) + last.end_col_offset
            encoded = code.encode()
            tail = encoded[cut:].decode()
            if tail.lstrip(" \t").startswith(";"):
                tail = tail.lstrip(" \t")[1:].lstrip(" \t")
            return encoded[:cut].decode() + "\n" + preamble + tail
    except (SyntaxError, ValueError):
        pass
    return preamble + code


def _stdin_cases(test_code):
    """Read the pool's literal fixture without executing it in the parent."""
    if test_code.startswith(_FIXTURE_PREFIX) and test_code.endswith(_FIXTURE_SUFFIX):
        member = ast.literal_eval(test_code[len(_FIXTURE_PREFIX):-len(_FIXTURE_SUFFIX)])
        if not isinstance(member, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+\.json", member):
            raise ValueError("Invalid stdin fixture name")
        try:
            with zipfile.ZipFile(Path(__file__).with_name(_FIXTURE_ARCHIVE)) as archive:
                cases = json.loads(archive.read(member))
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Unable to read {_FIXTURE_ARCHIVE} fixture {member}: {exc}") from exc
    else:
        tree = ast.parse(test_code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
            raise ValueError("Expected a literal TEST_CASES assignment")
        assignment = tree.body[0]
        target, = assignment.targets
        if not isinstance(target, ast.Name) or target.id != "TEST_CASES":
            raise ValueError("Expected a TEST_CASES assignment")
        cases = ast.literal_eval(assignment.value)
    if not isinstance(cases, (tuple, list)) or not cases or not all(
        isinstance(case, (tuple, list)) and len(case) == 2
        and all(isinstance(value, str) for value in case) for case in cases
    ):
        raise ValueError("Expected non-empty (stdin, stdout) string pairs")
    return cases


def _oracle(task):
    config = task.get("scoring_config") or task
    test = config.get("test_code") or ""
    if not isinstance(test, str):
        raise ValueError("test_code must be a string")
    if test.strip().startswith("TEST_CASES"):
        return "stdin", _stdin_cases(test.strip())
    if test:
        tree = ast.parse(test)
        compile(tree, "<test_code>", "exec")
        unittest_case = "unittest.TestCase" in test or "(TestCase)" in test
        assertion = any(isinstance(node, ast.Assert)
                        and not (isinstance(node.test, ast.Constant) and node.test.value is True)
                        for node in ast.walk(tree))
        if not (unittest_case or assertion):
            raise ValueError("test_code has no executable assertions or unittest cases")
        if unittest_case and "unittest.main" not in test:
            test += "\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main()\n"
        return "tests", test

    entry = config.get("entry_point") or ""
    cases = config.get("entry_point_cases")
    if not isinstance(entry, str) or not all(
        part.isidentifier() and not keyword.iskeyword(part) for part in entry.split(".")
    ) or not isinstance(cases, list) or not cases:
        raise ValueError("Missing or invalid entry-point oracle")
    normalized = []
    for case in cases:
        if isinstance(case, dict) and "expected" in case:
            args, kwargs, expected = case.get("args", []), case.get("kwargs", {}), case["expected"]
        elif isinstance(case, (tuple, list)) and len(case) == 2:
            args, expected = case
            kwargs = {}
        else:
            raise ValueError("Invalid entry-point case")
        if not isinstance(args, (tuple, list)) or not isinstance(kwargs, dict) or not all(
            isinstance(key, str) for key in kwargs
        ):
            raise ValueError("Invalid entry-point arguments")
        normalized.append((args, kwargs, expected))
    return "entry", (entry, normalized)


def _entry_script(entry, cases):
    return f"""
import reprlib as _sc_reprlib
import sys as _sc_sys
import traceback as _sc_traceback

_sc_repr = _sc_reprlib.Repr()
_sc_repr.maxstring = _sc_repr.maxother = 140
_sc_repr.maxlist = _sc_repr.maxtuple = _sc_repr.maxdict = 20

def _sc_run_cases():
    for index, (args, kwargs, expected) in enumerate({cases!r}):
        details = (f"Case {{index}} args={{_sc_repr.repr(args)}} "
                   f"kwargs={{_sc_repr.repr(kwargs)}} expected={{_sc_repr.repr(expected)}}")
        print(details[:370], file=_sc_sys.stderr, flush=True)
        try:
            if {entry!r}.split(".")[0] in globals():
                target = {entry}
            else:
                target = getattr(Solution(), {entry!r})
            result = target(*args, **kwargs)
            if result == expected:
                continue
        except Exception:
            _sc_traceback.print_exc(limit=-3)
            return 1
        print(f"got={{_sc_repr.repr(result)}}", file=_sc_sys.stderr)
        return 2
    return 0

raise SystemExit(_sc_run_cases())
"""


def _result(error_type="", feedback="", extracted=True):
    return {"passed": not error_type, "error_type": error_type,
            "feedback": feedback.strip()[:600], "code_extracted": extracted}


def _stdout_matches(file, expected):
    expected = expected.strip()
    offset = 0
    stream = io.TextIOWrapper(file, encoding="utf-8", errors="replace", newline=None)
    try:
        while chunk := stream.read(8192):
            if offset == 0:
                chunk = chunk.lstrip()
            length = min(len(chunk), len(expected) - offset)
            if chunk[:length] != expected[offset:offset + length] or chunk[length:].strip():
                return False
            offset += length
        return offset == len(expected)
    finally:
        stream.detach()


def _run(script, stdin, timeout, expected=None):
    # Regular files keep descendants holding an inherited descriptor from
    # blocking collection. Always reap the direct child and kill its group.
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(stdin.encode())
        inp.seek(0)
        process = subprocess.Popen(
            [sys.executable, "-B", str(script)], cwd=script.parent,
            stdin=inp, stdout=out, stderr=err, start_new_session=True,
            env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
        )
        try:
            process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                process.wait()

        def read(file, tail=False):
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - 8192) if tail else 0)
            return file.read(8192).decode("utf-8", errors="replace").replace("\r\n", "\n")

        stdout = read(out)
        stderr = read(err, tail=True)
        matches = False
        if expected is not None and not timed_out and process.returncode == 0:
            out.seek(0)
            matches = _stdout_matches(out, expected)
        return process.returncode, timed_out, stdout, stderr, matches


def evaluate_code_task(
    answer: str, task: dict, timeout: float = 4.0, max_stdin_cases: int | None = 6
) -> dict:
    """Score one answer. Case indices are zero-based. None runs all stdin cases."""
    config = task.get("scoring_config") or task
    if config.get("language", "python") != "python":
        return _result("unsupported_language", "Only Python is supported.", False)
    code = extract_code_block(answer)
    if not code:
        return _result("no_code", "No Python code extracted.", False)
    try:
        kind, oracle = _oracle(task)
        if kind == "stdin" and max_stdin_cases is not None and max_stdin_cases < 1:
            raise ValueError("max_stdin_cases must be positive or None")
    except (SyntaxError, ValueError, TypeError) as exc:
        return _result("invalid_oracle", str(exc))

    try:
        with tempfile.TemporaryDirectory(prefix="prl-sandbox-") as directory:
            script = Path(directory) / "solution.py"
            full_code = _prepend_preamble(code)
            if kind == "stdin":
                if not _uses_stdin(code):
                    inp, want = oracle[0]
                    return _result("stdin_required", f"Case 0 input={inp[:140]!r} "
                                   f"expected={want[:140]!r} got=<program must read stdin>")
                script.write_text(full_code, encoding="utf-8")
                for index, (inp, want) in enumerate(oracle[:max_stdin_cases]):
                    status, timed_out, got, err, matches = _run(script, inp, timeout, want)
                    if not matches:
                        label = "timeout" if timed_out else "runtime_error" if status else "wrong_output"
                        return _result(label, f"Case {index} input={inp[:100]!r} "
                                       f"expected={want.strip()[:100]!r} got={got.strip()[:100]!r}\n{err[-220:]}")
                return _result()

            script.write_text(full_code + "\n\n" + (
                _entry_script(*oracle) if kind == "entry" else oracle
            ), encoding="utf-8")
            status, timed_out, out, err, _ = _run(script, "", timeout)
            details = err.strip() or out.strip() or f"Python exited with status {status}."
            if kind == "entry":
                last_case = list(re.finditer(r"(?m)^Case \d+ args=", details))
                if last_case:
                    details = details[last_case[-1].start():]
                    case, _, trace = details.partition("\n")
                    if len(details) > 600:
                        details = case[:360] + "\n…\n" + trace[-235:]
            if timed_out:
                return _result("timeout", f"Exceeded {timeout:g}s.\n{details}")
            if status:
                if kind == "tests" and len(details) > 600:
                    details = details[:130] + "\n…\n" + details[-465:]
                return _result("test_failure", details)
            return _result()
    except (OSError, ValueError) as exc:
        return _result("harness_error", str(exc))


def evaluate_batch(pairs: list[tuple[str, dict]], max_workers: int = 8,
                   timeout: float = 4.0) -> list[dict]:
    """Score in parallel and preserve input order."""
    if not pairs:
        return []
    answers, tasks = zip(*pairs)
    with ProcessPoolExecutor(max_workers=min(max_workers, len(pairs))) as executor:
        return list(executor.map(evaluate_code_task, answers, tasks, repeat(timeout)))


def format_privileged_hint(task: dict, failing_feedbacks: list[str],
                           sibling_pass: str | None = None, max_chars: int = 1600) -> str:
    """Build deterministic context across the oracle, failures, and optional pass."""
    if max_chars <= 0:
        return ""
    try:
        kind, spec = _oracle(task)
        if kind == "entry":
            entry, cases = spec
            oracle = f"{entry}(*args, **kwargs) == expected, {len(cases)} cases.\n{cases[:2]!r}"
        elif kind == "stdin":
            oracle = f"Compare stripped stdout, {len(spec)} cases.\n{spec[:2]!r}"
        else:
            oracle = spec.strip()
    except (SyntaxError, ValueError, TypeError) as exc:
        oracle = str(exc)
    sections = ["Oracle\n" + oracle]
    failures = list(dict.fromkeys(trace.strip() for trace in failing_feedbacks if trace.strip()))
    if failures:
        sections.append("Execution failures\n" + "\n".join(failures))
    if sibling_pass and sibling_pass.strip():
        sections.append("Passing sibling\n" + sibling_pass.strip())

    remaining = max_chars - 2 * (len(sections) - 1)
    if remaining < len(sections):
        return "\n\n".join(sections)[:max_chars]
    rendered = []
    for i, section in enumerate(sections):
        budget = min(len(section), remaining // (len(sections) - i))
        rendered.append(section if budget == len(section) else section[:budget - 1].rstrip() + "…")
        remaining -= len(rendered[-1])
    return "\n\n".join(rendered)
