"""Run the live MF-VBS-2 interleaved-edit benchmark."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

REPO = Path("/mnt/raid0/llm/epyc-orchestrator")
sys.path.insert(0, str(REPO))
from scripts.analysis import mf_vbs1_verify_before_stop as analysis
from src.batch_edit_parse import INTERLEAVED_EDIT_INSTRUCTIONS

TASKS = REPO / "data/bep_sandbox/tasks.jsonl"
DB = REPO / "orchestration/repl_memory/sessions/episodic.db"
SHIM = REPO / "src/repl_environment/_fence_kernel_shim.py"
SCRATCH = Path("/tmp/bep_scratch_mf_vbs2")
RECEIPT = REPO.parent / "tmp/mf_vbs2_bep_receipt.json"
URL = "http://127.0.0.1:8083/v1/chat/completions"
PIN = ["nice", "-n", "19", "taskset", "-c", "28-29"]
ENV = {"PATH": "/usr/bin:/bin", "HIP_VISIBLE_DEVICES": "-1",
       "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"}
TOOLS = {"file_write_safe": ("path", "content"), "read_file": ("path",),
         "run_shell": ("cmd",), "run_python_code": ("code",), "FINAL": ("answer",)}
assert all(fragment in INTERLEAVED_EDIT_INSTRUCTIONS for fragment in (
    "only AFTER you have written every file", "stated acceptance check through",
    "run_shell(cmd=", "run_python_code(code=", "Inspect the result",
    "a separate `FINAL(...)` block",
))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, payload=None):
    if urlsplit(url).port in {8000, 8070, 8074}:
        raise ValueError("This port is excluded from the benchmark")
    data = None if payload is None else json.dumps(payload).encode()
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(Request(url, data, {"Content-Type": "application/json"}), timeout=120) as response:
        return json.load(response)


def load_tasks():
    tasks = [json.loads(line) for line in TASKS.read_text().splitlines() if line.strip()]
    ids = {task["id"] for task in tasks}
    if len(tasks) != 5 or len(ids) != 5 or not all(re.fullmatch(r"[a-z0-9_]+", x) for x in ids):
        raise ValueError("Expected five unique BEP task IDs")
    return tasks


def safe_path(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
        raise ValueError("Expected a scratch-relative file path outside .git")
    target = (root / path).resolve()
    relative = target.relative_to(root)
    if not relative.parts or ".git" in relative.parts:
        raise ValueError("Expected a scratch file")
    return target


def init_scratch(root, files):
    root.mkdir(mode=0o700, parents=True)
    for name, content in files.items():
        path = safe_path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git_env = dict(ENV, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
                   GIT_AUTHOR_NAME="BEP Sandbox", GIT_COMMITTER_NAME="BEP Sandbox",
                   GIT_AUTHOR_EMAIL="bep@localhost", GIT_COMMITTER_EMAIL="bep@localhost")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, env=git_env, text=True).strip()

    git("init", "-q")
    git("add", "--all")
    git("update-ref", "HEAD", git("commit-tree", git("write-tree"), "-m", "Initial fixture"))


def execute(root, argv):
    # Reuse the production kernel shim. Allow scratch plus OS runtime files.
    module_spec = importlib.util.spec_from_file_location("_fence_kernel_shim", SHIM)
    shim = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(shim)
    if shim._k_abi(shim._k_libc()) < 6:
        raise RuntimeError("Landlock ABI 6 or later is required")
    rules = [[str(root), 1]]
    rules.extend([name, 1] for name in ("/usr/bin", "/usr/lib", "/usr/lib64", "/usr/share/locale"))
    spec = {"mode": "landlock", "rules": rules, "netdeny": True, "scope": True,
            "masks": {"handled": 0x7FFF, "full": 0x7FFF, "file": 0x4007}}
    with tempfile.NamedTemporaryFile(mode="w") as config:
        json.dump(spec, config)
        config.flush()
        command = [*PIN, "/usr/bin/python3", "-I", str(SHIM), config.name, "--", *argv]
        with subprocess.Popen(command, cwd=root, env=ENV, start_new_session=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace") as process:
            try:
                output, _ = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                output, _ = process.communicate()
                return {"returncode": 124, "output": output[-12000:] + "\nExecution timed out"}
    return {"returncode": process.returncode, "output": output[-12000:]}


def parse_calls(raw):
    blocks = re.findall(r"```python[ \t]*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if len(blocks) != 1:
        raise ValueError("Emit exactly one closed Python code block")
    calls = []
    for statement in ast.parse(blocks[0]).body:
        call = statement.value if isinstance(statement, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise TypeError("Only direct tool calls are supported")
        name = call.func.id
        if name not in TOOLS:
            raise ValueError(f"Unknown tool {name}")
        signature = TOOLS[name]
        args = dict(zip(signature, call.args))
        for kw in call.keywords:
            if kw.arg in args or kw.arg not in signature:
                raise ValueError("Invalid keyword argument")
            args[kw.arg] = kw.value
        if len(call.args) > len(signature) or args.keys() != set(signature):
            raise ValueError(f"Expected arguments {signature}")
        values = {key: ast.literal_eval(value) for key, value in args.items()}
        if not all(isinstance(value, str) for value in values.values()):
            raise ValueError("Tool arguments must be strings")
        calls.append((name, values))
    return calls


def run_tool(root, name, args):
    if name == "run_shell":
        return execute(root, ["/bin/bash", "-c", args["cmd"]])
    if name == "run_python_code":
        return execute(root, ["/usr/bin/python3", "-c", args["code"]])
    path = safe_path(root, args["path"])
    if name == "read_file":
        if not path.is_file():
            raise ValueError("Expected a regular file")
        return path.read_text()[:12000]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        raise ValueError("Expected a regular file")
    path.write_text(args["content"])
    return f"Wrote {args['path']}"


def touched_files(root, initial):
    actual = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name != ".git"]
        for name in names:
            path = Path(directory) / name
            actual[str(path.relative_to(root))] = (
                path.read_bytes() if not path.is_symlink() and path.is_file() else None
            )
    before = {name: content.encode() for name, content in initial.items()}
    return sorted(name for name in before.keys() | actual.keys()
                  if before.get(name, False) != actual.get(name, False))


def run_trajectory(task, rep, root, output, chat):
    start = time.monotonic()
    init_scratch(root, task["files"])
    task_id = task["id"]
    verifier = task["verifier_cmd"]
    messages = [
        {"role": "system", "content": INTERLEAVED_EDIT_INSTRUCTIONS},
        {"role": "user", "content": (
            f"{task['prompt']}\n\nInitial files: {', '.join(task['files']) or '(empty)'}.\n"
            f"Acceptance check (exit status 0 means pass):\n{verifier}\n"
            "Tools: file_write_safe(path, content), read_file(path), run_shell(cmd), "
            "run_python_code(code), FINAL(answer). Use Python string literals as arguments."
        )},
    ]
    trace_rel = f"traces/{task_id}-vbs2-rep{rep}.jsonl"
    trace_path = output / trace_rel
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    answer = "[Max turns (8) reached]"
    turns = 0
    with trace_path.open("x") as trace:
        for turn in range(1, 9):
            try:
                raw = chat(messages, 20261228 + rep)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                answer = f"[ERROR] {exc}"
                break
            turns = turn
            calls = []
            outcomes = []
            executed = set()
            final = None
            try:
                calls = parse_calls(raw)
                names = {name for name, _ in calls}
                if len(calls) == 1 and calls[0][0] == "FINAL":
                    final = calls[0][1]["answer"]
                elif len(calls) != 1 and names != {"file_write_safe"}:
                    raise ValueError("Use one action per block. FINAL requires its own turn.")
                else:
                    for name, args in calls:
                        executed.add(name)
                        outcomes.append(run_tool(root, name, args))
            except (SyntaxError, TypeError, ValueError, OSError) as exc:
                outcomes.append(f"REPL error: {exc}")
            trace.write(json.dumps({
                "turn": turn, "raw_output": raw, "has_final": any(n == "FINAL" for n, _ in calls),
                **{f"calls_{name}": name in executed for name in
                   ("file_write_safe", "run_shell", "run_python_code")},
                "tool_results": outcomes,
            }) + "\n")
            trace.flush()
            if final is not None:
                answer = final
                break
            messages.extend([{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"REPL result: {json.dumps(outcomes)}"}])
    check = execute(root, ["/bin/bash", "-c", verifier])
    passed = check["returncode"] == 0
    return {
        "mode": "real", "role": "coder_escalation", "task_id": task_id, "task": task_id,
        "arm": "vbs2", "block": rep, "touched_files": touched_files(root, task["files"]),
        "verifier_pass": passed, "quality_pass": passed, "answer_preview": answer[:500],
        "trace_path": trace_rel, "trace": {"path": trace_rel}, "turns": turns,
        "latency_s": round(time.monotonic() - start, 3), "verifier_result": check,
    }


def measure(output, rows):
    trajectories = []
    for row in rows:
        trajectory = analysis.Trajectory(
            resdir=str(output), task=row["task"], arm=row["arm"], block=row["block"],
            turns=row["turns"], quality_pass=row["quality_pass"],
            touched_files=row["touched_files"], answer_preview=row["answer_preview"],
            trace_path=row["trace_path"],
            trace_turns=analysis._load_jsonl(str(output / row["trace_path"])),
        )
        analysis.classify(trajectory)
        trajectories.append(trajectory)
    report = analysis.summarize(trajectories)
    voluntary = report["corpus"]["n_voluntary"]
    counts = {letter: sum(t.vbs_class == letter for t in trajectories) for letter in "abcd"}
    passes = sum(row["verifier_pass"] for row in rows)
    return {
        "class_counts": counts, "edit_executed": {"numerator": counts["b"], "denominator": voluntary,
                                                 "rate": counts["b"] / voluntary if voluntary else None},
        "verifier_pass": {"numerator": passes, "denominator": len(rows),
                          "rate": passes / len(rows) if rows else None},
        "trajectories": [{**row, "vbs_class": t.vbs_class or None, "stop_type": t.stop_type}
                         for row, t in zip(rows, trajectories, strict=True)],
        "classifier_report": report,
    }


def hash_db():
    fd = os.open(DB, os.O_RDONLY | os.O_NOATIME)
    with os.fdopen(fd, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--reps", default=2, type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--scratch-root", type=Path, default=SCRATCH)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    opts = parser.parse_args()
    if opts.reps < 1:
        parser.error("--reps must be positive")
    if not opts.url.endswith("/chat/completions"):
        parser.error("--url must end in /chat/completions")
    tasks = load_tasks()
    before = hash_db()
    model = request(opts.url.removesuffix("/chat/completions") + "/models")["data"][0]["id"]
    output = opts.out_dir or Path(tempfile.mkdtemp(prefix="mf_vbs2_bep_", dir=RECEIPT.parent))
    output.mkdir(parents=True, exist_ok=True)
    scratch = opts.scratch_root.resolve()
    roots = [(task, rep, scratch / f"{task['id']}_rep{rep}")
             for task in tasks for rep in range(opts.reps)]
    if any(root.exists() or root.is_symlink() for _, _, root in roots):
        parser.error("Scratch trajectory directories already exist. Use a fresh --scratch-root.")

    def chat(messages, seed):
        result = request(opts.url, {"model": model, "messages": messages, "seed": seed,
                                    "temperature": 0.0, "max_tokens": 2048})
        return result["choices"][0]["message"]["content"] or ""

    rows = []
    with (output / "results.jsonl").open("x") as results:
        for task, rep, root in roots:
            row = run_trajectory(task, rep, root, output, chat)
            rows.append(row)
            results.write(json.dumps(row) + "\n")
            results.flush()
            print(f"{row['task_id']} rep={rep} turns={row['turns']} pass={row['verifier_pass']}", flush=True)
    post = measure(output, rows)
    after = hash_db()
    receipt = {
        "schema": "epyc.benchmarks.mf_vbs2_bep.v1", "output_dir": str(output.resolve()),
        "url": opts.url, "model": model, "reps": opts.reps, "max_turns": 8, "max_tokens": 2048,
        "temperature": 0.0, "seed_base": 20261228,
        "historical_baseline": {"source": "MF-VBS-1 historical baseline supplied for this run",
                                "class_counts": {"a": 0, "b": 0, "c": 15, "d": 0},
                                "class_c": {"numerator": 15, "denominator": 15, "rate": 1.0}},
        "post_mf_vbs2": post,
        "episodic_db": {"path": str(DB), "sha256_before": before,
                        "sha256_after": after, "unchanged": before == after},
    }
    opts.receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(opts.receipt, flush=True)


if __name__ == "__main__":
    main()
