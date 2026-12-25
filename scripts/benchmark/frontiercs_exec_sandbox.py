#!/usr/bin/env python3
"""EV-9 FrontierCS Python evaluator with Linux Landlock and seccomp isolation.

CLI manifests contain a "submissions" list. Each item has a "problem" object
and inline Python "source". Problems name a problem_id and test_cases. A case
contains args and expected for solve-style evaluation, or input and expected
for stdin/stdout evaluation. An optional entrypoint overrides "solve".
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

PROTOCOL_ID = "epyc.ev9.frontiercs_exec_sandbox.v1"
PASS = "PASS"
WRONG_ANSWER = "WRONG_ANSWER"
TLE = "TLE"
MLE_OR_RUNTIME_ERROR = "MLE_OR_RUNTIME_ERROR"
COMPILE_ERROR = "COMPILE_ERROR"
SANDBOX_VIOLATION = "SANDBOX_VIOLATION"
VERDICTS = (PASS, WRONG_ANSWER, TLE, MLE_OR_RUNTIME_ERROR, COMPILE_ERROR, SANDBOX_VIOLATION)
RESTRICTED_IMPORTS = {"socket", "urllib", "http.client", "requests", "subprocess"}
OUTPUT_LIMIT = 1024 * 1024
SOURCE_LIMIT = 256 * 1024


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _screen(source, allowed):
    if not source.strip() or len(source) > SOURCE_LIMIT:
        return COMPILE_ERROR
    try:
        tree = ast.parse(source, filename="candidate.py")
        compile(tree, "candidate.py", "exec")
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return COMPILE_ERROR
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            if module == "http" and any(alias.name == "*" for alias in node.names):
                modules.append("http.client")
        else:
            continue
        for module in modules:
            for restricted in RESTRICTED_IMPORTS:
                if module == restricted or module.startswith(restricted + "."):
                    if restricted not in allowed:
                        return SANDBOX_VIOLATION
    return None


class _PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _restrict_filesystem():
    # Landlock syscall numbers shared by the supported Linux architectures.
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise OSError("Landlock requires supported Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError("cannot set no_new_privs")
    abi = libc.syscall(444, None, 0, 1)  # LANDLOCK_CREATE_RULESET_VERSION
    if abi < 3:
        raise OSError("Landlock ABI 3 or later required")
    # Handle filesystem rights through TRUNCATE (ABI 3) and IOCTL_DEV (ABI 5).
    handled = ctypes.c_uint64((1 << (16 if abi >= 5 else 15)) - 1)
    ruleset = libc.syscall(444, ctypes.byref(handled), ctypes.sizeof(handled), 0)
    if ruleset < 0:
        raise OSError("cannot create Landlock ruleset")
    try:
        stdlib = Path(sysconfig.get_path("stdlib")).resolve()
        platstdlib = Path(sysconfig.get_path("platstdlib")).resolve()
        for path in {stdlib, platstdlib}:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _PathRule((1 << 2) | (1 << 3), fd)  # READ_FILE | READ_DIR
                if libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
                    raise OSError("cannot add Landlock path rule")
            finally:
                os.close(fd)
        if libc.syscall(446, ruleset, 0) != 0:
            raise OSError("cannot enforce Landlock ruleset")
    finally:
        os.close(ruleset)


def _restrict_syscalls(seccomp):
    # Default TRAP terminates the worker with SIGSYS on a forbidden syscall.
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
    ]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    allowed = """
        read write readv writev close fstat newfstatat stat lstat statx
        lseek mmap mmap2 mprotect munmap mremap madvise brk
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack
        openat getdents64 readlink readlinkat access faccessat faccessat2
        getcwd getpid gettid getuid geteuid getgid getegid
        clock_gettime clock_nanosleep nanosleep gettimeofday getrandom
        futex sched_yield fcntl ioctl exit exit_group
    """
    context = seccomp.seccomp_init(0x00030000)
    if not context:
        raise OSError("cannot initialize seccomp")
    try:
        for name in allowed.split():
            syscall = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if syscall >= 0 and seccomp.seccomp_rule_add(context, 0x7FFF0000, syscall, 0):
                raise OSError(f"cannot allow syscall {name}")
        if seccomp.seccomp_load(context):
            raise OSError("cannot enforce seccomp")
    finally:
        seccomp.seccomp_release(context)


def _worker(ready_fd, entrypoint, timeout_sec, memory_limit_mb):
    source = Path("candidate.py").read_bytes()
    code = compile(source, "candidate.py", "exec")
    cpu = max(1, math.ceil(timeout_sec))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    memory = memory_limit_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    seccomp = ctypes.CDLL("libseccomp.so.2")
    _restrict_filesystem()
    _restrict_syscalls(seccomp)
    os.write(ready_fd, b"1")
    os.close(ready_fd)

    namespace = {"__name__": "__main__", "__file__": "candidate.py"}
    if not entrypoint:
        exec(code, namespace)
        return
    args = json.load(sys.stdin)
    # Reserve stdout for the function result.
    result_stream = sys.stdout
    sys.stdout = sys.stderr
    exec(code, namespace)
    result = namespace[entrypoint](*args)
    result_stream.write(_json(result))


def _compare(actual, expected, comparator, abs_tol, rel_tol):
    if comparator == "exact":
        return actual == expected
    actual_tokens = actual.split()
    expected_tokens = expected.split()
    if comparator == "whitespace":
        return actual_tokens == expected_tokens
    if len(actual_tokens) != len(expected_tokens):
        return False
    for left, right in zip(actual_tokens, expected_tokens):
        try:
            a, b = float(left), float(right)
        except (ValueError, OverflowError):
            return False
        if not (math.isfinite(a) and math.isfinite(b) and
                math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol)):
            return False
    return True


def _run_case(directory, payload, entrypoint, timeout_sec, memory_limit_mb):
    env = {
        "PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": str(directory),
        "NO_PROXY": "*", "no_proxy": "*",
    }
    start = time.perf_counter()
    status, infra_error, output = MLE_OR_RUNTIME_ERROR, True, b""
    with (
        tempfile.TemporaryFile(dir=directory) as stdin,
        tempfile.TemporaryFile(dir=directory) as stdout,
        tempfile.TemporaryFile(dir=directory) as ready,
    ):
        stdin.write(payload)
        stdin.seek(0)
        cmd = [
            sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
            "--worker", str(ready.fileno()), entrypoint, str(timeout_sec), str(memory_limit_mb),
        ]
        try:
            with subprocess.Popen(
                cmd, cwd=directory, env=env, stdin=stdin, stdout=stdout,
                stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(ready.fileno(),),
            ) as child:
                timed_out = False
                try:
                    child.wait(timeout=timeout_sec)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                ready.seek(0)
                infra_error = ready.read(1) != b"1"
                if not infra_error:
                    if timed_out or child.returncode == -signal.SIGXCPU:
                        status = TLE
                    elif child.returncode == -signal.SIGSYS:
                        status = SANDBOX_VIOLATION
                    elif child.returncode == 0:
                        status = PASS
                        stdout.seek(0)
                        output = stdout.read(OUTPUT_LIMIT)
        except OSError:
            pass
    return status, infra_error, output, round((time.perf_counter() - start) * 1000, 6)


def evaluate_candidate_in_sandbox(
    problem, candidate_code, *, timeout_sec=5.0, memory_limit_mb=512,
):
    """Return one JSON-compatible submission receipt with every case retained."""
    if not math.isfinite(timeout_sec) or timeout_sec <= 0 or memory_limit_mb <= 0:
        raise ValueError("execution limits must be positive and finite")
    cases = problem["test_cases"]
    if not cases:
        raise ValueError("test_cases must contain at least one case")
    comparator = problem.get("comparator", "exact")
    if comparator not in {"exact", "whitespace", "float"}:
        raise ValueError(f"unknown comparator {comparator!r}")
    abs_tol = problem.get("abs_tol", 1e-9)
    rel_tol = problem.get("rel_tol", 1e-9)
    if any(not math.isfinite(value) or value < 0 for value in (abs_tol, rel_tol)):
        raise ValueError("comparison tolerances must be finite and nonnegative")
    source = candidate_code.encode("utf-8")
    rejected = _screen(source, problem.get("allowed_imports", ()))
    details = []
    with tempfile.TemporaryDirectory(prefix="ev9_fcs_exec_") as tmp:
        directory = Path(tmp)
        if rejected is None:
            (directory / "candidate.py").write_bytes(source)
        for index, case in enumerate(cases):
            stdin_mode = "input" in case
            payload = (case["input"] if stdin_mode else _json(case["args"])).encode("utf-8")
            expected = case["expected"] if stdin_mode else _json(case["expected"])
            entrypoint = "" if stdin_mode else problem.get("entrypoint", "solve")
            status, infra_error, elapsed_ms = rejected, False, 0.0
            if status is None:
                status, infra_error, output, elapsed_ms = _run_case(
                    directory, payload, entrypoint, timeout_sec, memory_limit_mb,
                )
                if status == PASS:
                    try:
                        matches = _compare(output.decode("utf-8"), expected, comparator,
                                           abs_tol, rel_tol)
                    except UnicodeDecodeError:
                        matches = False
                    status = PASS if matches else WRONG_ANSWER
            details.append({
                "case_index": index, "status": status, "infra_error": infra_error,
                "elapsed_ms": elapsed_ms, "input_sha256": _sha256(payload),
            })
    passed = sum(case["status"] == PASS for case in details)
    return {
        "protocol_id": PROTOCOL_ID, "problem_id": problem["problem_id"],
        "submission_sha256": _sha256(source), "manifest_sha256": _sha256(_json(problem).encode()),
        "score": passed / len(details), "passed_cases": passed, "total_cases": len(details),
        "infra_error": any(case["infra_error"] for case in details),
        "elapsed_ms": round(sum(case["elapsed_ms"] for case in details), 6),
        "case_details": details,
    }


def aggregate_results(results):
    """Aggregate one first-attempt receipt per planned submission."""
    total = len(results)
    breakdown = dict.fromkeys(VERDICTS, 0)
    for result in results:
        for case in result["case_details"]:
            breakdown[case["status"]] += 1
    denominator = total or 1
    return {
        "protocol_id": PROTOCOL_ID,
        "total_submissions": total,
        "mean_score": sum(result["score"] for result in results) / denominator,
        "pass_at_1": sum(result["score"] == 1 for result in results) / denominator,
        "error_class_breakdown": {verdict: breakdown[verdict] for verdict in VERDICTS if verdict != PASS},
        "infra_error_rate": sum(result["infra_error"] for result in results) / denominator,
    }


def _self_test():
    problem = {"problem_id": "self_check", "test_cases": [{"args": [41], "expected": 42}]}
    examples = {
        PASS: "def solve(n): return n + 1",
        WRONG_ANSWER: "def solve(n): return n",
        TLE: "def solve(n):\n while True: pass",
        MLE_OR_RUNTIME_ERROR: "def solve(n): return 1 / 0",
        COMPILE_ERROR: "def solve(",
        SANDBOX_VIOLATION: "import socket",
    }
    receipts = [
        evaluate_candidate_in_sandbox(problem, code, timeout_sec=0.5)
        for code in examples.values()
    ]
    observed = [result["case_details"][0]["status"] for result in receipts]
    ok = observed == list(examples) and not any(result["infra_error"] for result in receipts)
    print(_json({"ok": ok, "observed": observed, **aggregate_results(receipts)}))
    return 0 if ok else 1


def main():
    if sys.argv[1:2] == ["--worker"]:
        _, _, fd, entrypoint, timeout, memory = sys.argv
        _worker(int(fd), entrypoint, float(timeout), int(memory))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    results = [
        evaluate_candidate_in_sandbox(item["problem"], item["source"])
        for item in manifest["submissions"]
    ]
    print(_json({
        **aggregate_results(results), "manifest_sha256": _sha256(raw), "results": results,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
