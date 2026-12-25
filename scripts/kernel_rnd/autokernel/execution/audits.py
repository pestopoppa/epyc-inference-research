"""Structural checks for execution modules and control submissions."""

from __future__ import annotations

import ast
import re
from dataclasses import fields
from pathlib import Path
from typing import Any, Sequence

from .. import schemas


def _parse_source(source: str | Path) -> ast.Module:
    if isinstance(source, Path):
        source = source.read_text(encoding="utf-8")
    return ast.parse(source)


def _callee_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_shell_true(keyword: ast.keyword) -> bool:
    return (keyword.arg == "shell" and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True)


# =============================================================================
# Self-audit
# =============================================================================

#: Name-pattern process tools. Every one of them takes a NAME and matches
#: whatever else on this shared host happens to carry it — including a guard
#: process whose argv necessarily contains the names it guards
#: (INC-20260731-broad-process-pattern-kills: `earlyoom` died because its own
#: command line reads `--ignore ^(llama-server|sd-server)$`).
_T0_FORBIDDEN_PROCESS_NAMES = frozenset({
    "pkill", "pgrep", "killall", "system", "popen", "spawnl", "spawnlp", "spawnv",
    "spawnvp", "getoutput", "getstatusoutput", "check_output", "call", "check_call",
})

_FORBIDDEN_IMPORTS = frozenset({"pty", "commands"})


def audit_process_discipline(source: str | Path) -> schemas.Check:
    """Prove from this module's own AST that it cannot make a name-pattern kill.

    Three things are checked, and each one is a rule this module could otherwise
    break silently:

    1. **No name-pattern process call.** `pkill`, `pgrep`, `killall`,
       `os.system`, `subprocess.call/check_output/...` — every one of them can
       either take a name or hand a command line to a shell.
    2. **No `shell=True`.** A shell turns argv into a string, and a string can
       carry a pipeline.
    3. **Signals go to a captured pid.** Report direct signal calls and the
       owned communication and cleanup calls that can escalate through the
       shared group helper.

    COULD_NOT_CHECK when the source cannot be read: an unreadable module is not
    an audited one.
    """
    try:
        tree = _parse_source(source)
    except OSError as exc:
        return schemas.Check(schemas.COULD_NOT_CHECK, (f"could not read {source}: {exc}",))
    except SyntaxError as exc:
        return schemas.Check(schemas.COULD_NOT_CHECK, (f"could not parse module source: {exc}",))

    findings: list = []
    signal_sites: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _callee_name(node)
            if name in _T0_FORBIDDEN_PROCESS_NAMES:
                findings.append(
                    f"line {node.lineno}: call to {name!r} — a name-pattern or shell-bearing "
                    "process call. Capture the pid you spawned and signal only that "
                    "(INC-20260731).")
            if name in ("kill", "killpg", "_communicate_owned", "abort_known"):
                signal_sites.append(f"line {node.lineno}: {name}")
            for keyword in node.keywords:
                if _is_shell_true(keyword):
                    findings.append(
                        f"line {node.lineno}: shell=True. A shell renders argv as a string, "
                        "and a string can carry a pipeline; llama binaries must never be "
                        "piped (feedback_pipe_hazards).")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""])
            for module_name in names:
                if module_name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    findings.append(f"line {node.lineno}: imports {module_name!r}")
    if findings:
        return schemas.Check(schemas.FAIL, tuple(findings))
    return schemas.Check(schemas.PASS, (
        "no name-pattern process call, no shell=True, no pty/commands import",
        f"signal call sites (each must target a pid this module captured): {signal_sites}",
    ))


# =============================================================================
# Structural self-audit
# =============================================================================

#: Every spelling of "find a process by what it is called and signal it". The
#: origin is INC-20260731-broad-process-pattern-kills: a `pkill`-style name match
#: killed another agent's `llama-server` twice, and killed `earlyoom`, because a
#: guard process's argv necessarily contains the names of the things it guards.
_MICROBENCH_FORBIDDEN_PROCESS_NAMES = frozenset({
    "pkill", "pgrep", "killall", "kill", "system", "popen", "spawnl", "spawnv",
    "spawnlp", "spawnvp", "execv", "execvp", "process_iter", "pidof",
})

#: `os.kill` and `signal.*` reach any pid, including pids this loop never
#: launched. Termination here goes through `Popen.terminate` / `Popen.kill`,
#: which can only reach the handle this module itself created.
_FORBIDDEN_ATTRIBUTES = frozenset({"kill", "killpg", "system", "popen", "psutil"})


#: Callables that START something. A string is dangerous only when it reaches
#: one of these — everywhere else it is prose.
_LAUNCHER_CALLEES = frozenset({
    "Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput",
    "system", "spawnl", "spawnv", "spawnlp", "spawnvp", "execv", "execvp", "execl",
})


def _launcher_string_arguments(call: ast.Call):
    """Yield strings anywhere in launcher arguments, including f-string segments."""
    for operand in [*call.args, *(kw.value for kw in call.keywords)]:
        for node in ast.walk(operand):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield node.value


def audit_no_name_pattern_process_paths(source: str | Path) -> schemas.Check:
    """Prove from the AST that this module cannot find a process by name.

    A comment promising process discipline is worth nothing; this walks the
    module's own syntax tree. It permits `Popen.terminate()` and `Popen.kill()`
    on the handle this module created, and refuses `os.kill`, `os.killpg`,
    `os.system`, the `signal` module, `psutil`, and any process-matching utility
    named in a string that is handed to a call.
    """
    tree = _parse_source(source)
    reasons: list = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("psutil", "signal"):
                    reasons.append(f"imports {alias.name!r}: it can signal a pid this "
                                   f"module never launched")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in ("psutil", "signal"):
                reasons.append(f"imports from {node.module!r}")
            elif root == "os":
                # `from os import kill` unbinds the name from its module, and the
                # `os.kill` attribute check below then never sees it. The bare
                # call `kill(pid, 9)` reaches any pid on the host.
                for alias in node.names:
                    if alias.name in _FORBIDDEN_ATTRIBUTES or \
                            alias.name in _MICROBENCH_FORBIDDEN_PROCESS_NAMES:
                        reasons.append(
                            f"imports {alias.name!r} from os, which unbinds it from the "
                            f"module and puts a call that can reach ANY pid one bare name "
                            f"away; termination must go through the Popen handle this "
                            f"module created")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in ("os", "signal") \
                    and node.attr in _FORBIDDEN_ATTRIBUTES:
                reasons.append(
                    f"uses {node.value.id}.{node.attr}, which can reach any pid; "
                    f"termination must go through the Popen handle this module created")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("kill", "killpg", "system"):
            # A BARE name only. `proc.kill()` is an ast.Attribute and stays
            # permitted — it is the one termination path this module is allowed,
            # and a guard that forbids its own compliant idiom gets deleted.
            reasons.append(
                f"calls {node.func.id}() as a bare name; that is a module-level function "
                f"reaching an arbitrary pid, not Popen.{node.func.id}() on a handle this "
                f"module created")

        if not isinstance(node, ast.Call):
            continue
        callee = _callee_name(node)
        if callee not in _LAUNCHER_CALLEES:
            continue
        for literal in _launcher_string_arguments(node):
            for token in re.split(r"[\s;|&]+", literal.strip().lower()):
                base = token.rsplit("/", 1)[-1].strip("'\"`")
                if base in _MICROBENCH_FORBIDDEN_PROCESS_NAMES:
                    reasons.append(
                        f"hands {base!r} to a process launcher; INC-20260731 is exactly this, "
                        f"and a name pattern on a shared host is a wildcard over other "
                        f"sessions' processes — including guard processes whose own argv "
                        f"contains the names they guard")
        if any(_is_shell_true(kw) for kw in node.keywords):
            reasons.append(f"calls {callee} with shell=True; a shell turns any argument into a "
                           f"pattern and makes the argv un-auditable")

    if reasons:
        return schemas.Check(schemas.FAIL, tuple(sorted(set(reasons))))
    return schemas.Check(schemas.PASS, (
        "no name-pattern process lookup, no os.kill/killpg, no signal module, no psutil; "
        "the only termination path is Popen.terminate()/kill() on a handle this module "
        "created itself",))


# =============================================================================
# Self-audit — the process-discipline property, proven from this module's AST
#
# `evaluator/integrity.py` proves it CANNOT spawn. This module must spawn, so it
# proves the weaker but load-bearing property instead: it only ever signals a
# process group it created, it never invokes a name-pattern process tool, and it
# never asks a shell to re-interpret an argv it validated.
# =============================================================================

#: The local used to pass the reserved session leader's PID to group signalling.
_OWNED_PGID_NAMES = ("pgid",)


def _dotted(node: ast.AST) -> str:
    parts: list = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def audit_no_name_pattern_process_ops(source: str | Path, *,
                                      denylist: Sequence[str]) -> schemas.Check:
    """Prove from the AST that this module cannot do a name-pattern process op.

    Four findings, each with a test that fails without it:

    * `NAME_PATTERN_BINARY_IN_ARGV` — a `pkill`/`pgrep`/`killall`/… literal used
      as a command. INC-20260731 in one rule.
    * `UNOWNED_SIGNAL` — `os.kill(...)` at all, or group signalling (directly
      or through the shared helper) without the owned-pgid local.
    * `SHELL_TRUE` — `shell=True` anywhere; it hands a validated argv back to a
      word-splitter.
    * `SUBPROCESS_OUTSIDE_RUN_OWNED` — a `subprocess.*` call outside
      `_run_owned` or the closed `_run_guarded_patch_input` route.

    The denylist is a PARAMETER so a test can pass a shorter one and watch a
    finding disappear; `test_worktree.py` separately asserts the module default
    still contains every entry, because an audit whose denylist can be emptied is
    an audit you pass by deleting what it inspects.
    """
    try:
        tree = _parse_source(source)
    except SyntaxError as exc:  # pragma: no cover - the module imported
        return schemas.Check(schemas.COULD_NOT_CHECK, reasons=(f"AST_PARSE_FAILED: {exc}",))

    forbidden = set(denylist)
    findings: list = []
    nodes = tuple(ast.walk(tree))

    # The module-level denylist assignment is the one place these names may
    # appear as literals. It is exempted by NODE, not by value, so a literal
    # smuggled in anywhere else is still caught.
    exempt_nodes = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("_NAME_PATTERN"):
                    for sub in ast.walk(node.value):
                        exempt_nodes.add(id(sub))

    # `_validate_argv` refuses these at runtime and names them in its message;
    # that guard's own comparison must not read as a violation of itself.
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and node.name == "_validate_argv":
            for sub in ast.walk(node):
                exempt_nodes.add(id(sub))

    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in exempt_nodes:
                continue
            if node.value in forbidden:
                findings.append(
                    f"NAME_PATTERN_BINARY_IN_ARGV: string literal {node.value!r} at line "
                    f"{node.lineno}")
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name == "os.kill":
                findings.append(
                    f"UNOWNED_SIGNAL: os.kill at line {node.lineno}; signal the process "
                    "GROUP this module created, never a bare pid")
            if name in {"os.killpg", "_process_group.terminate_process_group"}:
                first = node.args[0] if node.args else None
                if not (isinstance(first, ast.Name) and first.id in _OWNED_PGID_NAMES):
                    findings.append(
                        f"UNOWNED_SIGNAL: {name} at line {node.lineno} whose first "
                        f"argument is not one of {list(_OWNED_PGID_NAMES)}")
            for kw in node.keywords:
                if _is_shell_true(kw):
                    findings.append(f"SHELL_TRUE: shell=True at line {node.lineno}")

    for node in nodes:
        if not isinstance(node, ast.FunctionDef) or node.name in {
                "_run_owned", "_run_guarded_patch_input"}:
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            name = _dotted(sub.func)
            if name.startswith("subprocess.") and name != "subprocess.TimeoutExpired":
                findings.append(
                    f"SUBPROCESS_OUTSIDE_RUN_OWNED: {name} in {node.name} at "
                    f"line {sub.lineno}")

    if findings:
        return schemas.Check(schemas.FAIL, reasons=tuple(sorted(set(findings))))
    return schemas.Check(schemas.PASS, reasons=(
        "no name-pattern process tool in any argv; every signal targets the process group "
        "this module created; no shell=True; subprocess is reached only through "
        "_run_owned or the immutable guarded patch-input route",))


# =============================================================================
# Self-audit — "one code path", proved from the AST rather than promised
# =============================================================================

#: Evaluator entry points that would constitute a SECOND way to obtain a verdict.
#: `ExecutedControlRunner` must reach the gate only through
#: `CandidatePipeline.evaluate`, so none of these may appear inside its body.
_SECOND_PATH_CALLS = frozenset({
    "dispatch", "compute_verdict", "run_gates", "reduce_blocks", "reduce",
    "check_void_conditions", "check_preconditions", "evaluate_search_grade",
    "build_evaluation_event", "rank_candidates", "_derive",
})

#: The one call. Exactly one call site, because two call sites are two code paths
#: even when both call the same method — the second one is where a special case
#: for controls would go.
_SINGLE_PATH_CALL = "evaluate"


def audit_single_evaluation_path(source: str | Path) -> schemas.Check:
    """Prove from this module's AST that a control has ONE way to be evaluated.

    Structural rather than documented. The class that runs controls may not call
    the dispatcher, the reducer, the verdict computer or the search-grade
    evaluator; it may call `.evaluate(...)` and it may do so exactly once. If a
    later edit adds `if definition.control_id == ...: <other path>`, the second
    call site is what this catches — the branch itself is invisible to any test
    that only checks the observations came out right.

    COULD_NOT_CHECK when the source cannot be read or parsed: an unaudited module
    is not an audited one.
    """
    try:
        tree = _parse_source(source)
    except OSError as exc:
        return schemas.Check(schemas.COULD_NOT_CHECK, (f"could not read {source}: {exc}",))
    except SyntaxError as exc:
        return schemas.Check(schemas.COULD_NOT_CHECK,
                             (f"could not parse the module source: {exc}",))

    target = None
    module_functions = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ExecutedControlRunner":
            target = node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module_functions.setdefault(node.name, node)
    if target is None:
        return schemas.Check(
            schemas.COULD_NOT_CHECK,
            ("ExecutedControlRunner was not found in the parsed source; an audit that "
             "cannot find its subject has not audited it",))

    # The class body is not the whole reachable surface. A second route to a
    # verdict placed in a module-level helper and called from `run_control` is
    # invisible to an audit that walks only the ClassDef — which is precisely
    # where someone avoiding this check would put it. So the audit follows the
    # module-level functions the class calls, transitively, and says so when it
    # cannot resolve one.
    reasons = []
    evaluate_calls = 0
    scanned: set = set()
    frontier = [("ExecutedControlRunner", target)]
    while frontier:
        owner, node_root = frontier.pop()
        if owner in scanned:
            continue
        scanned.add(owner)
        for node in ast.walk(node_root):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = _callee_name(node)
            if name in _SECOND_PATH_CALLS:
                reasons.append(
                    f"{owner} calls {name!r} on line {node.lineno}: that is a second route "
                    "to a verdict, and a control that runs down a different code path "
                    "proves nothing about the path that matters")
            if name == _SINGLE_PATH_CALL:
                evaluate_calls += 1
            # A bare `helper(...)` naming a module-level def is reachable code.
            if isinstance(func, ast.Name) and func.id in module_functions \
                    and func.id not in scanned:
                frontier.append((func.id, module_functions[func.id]))
    if evaluate_calls != 1:
        reasons.append(
            f"ExecutedControlRunner contains {evaluate_calls} call(s) to "
            f"{_SINGLE_PATH_CALL!r}; there must be exactly one, because a second call site "
            "is where a special case for controls would live even when both sites call the "
            "same method")
    if reasons:
        return schemas.Check(schemas.FAIL, tuple(reasons))
    return schemas.Check(schemas.PASS)


#: Field-name tokens that would let a submission tell the pipeline what it is, or
#: hand it the number it is supposed to compute.
_SUBMISSION_BANNED_TOKENS = ("control", "kind", "fixture", "effect", "estimate",
                             "synthetic", "replay")


def audit_submission_carries_no_control_marker(submission_type: Any) -> schemas.Check:
    """Prove a submission type cannot tell the pipeline it is a control.

    Read off the dataclass's own fields rather than asserted in prose, so adding
    `is_control: bool = False` — the natural, well-meant next edit — fails this
    instead of quietly reintroducing the branch the whole design forbids.

    `submission_type` is a parameter so the guard has a failing case to be tested
    against: a checker with no reachable FAIL branch is a checker nobody has
    shown to work.
    """
    try:
        declared = fields(submission_type)
    except TypeError:
        return schemas.Check(
            schemas.COULD_NOT_CHECK,
            (f"{submission_type!r} is not a dataclass, so its fields cannot be read; an "
             "unreadable submission type is not an audited one",))
    offending = [
        f.name for f in declared
        if any(token in f.name.lower() for token in _SUBMISSION_BANNED_TOKENS)
    ]
    if offending:
        return schemas.Check(
            schemas.FAIL,
            (f"{getattr(submission_type, '__name__', submission_type)!r} carries "
             f"{offending}; the pipeline must not be able to tell a control from a "
             "candidate, and must not be handed an effect estimate it is supposed to "
             "compute",))
    return schemas.Check(schemas.PASS)
