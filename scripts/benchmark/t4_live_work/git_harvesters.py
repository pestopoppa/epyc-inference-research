"""Read-only git harvesters for the T4 live-work battery (stdlib only).

Three harvesters: ``harvest_pinned_bugfix``, ``harvest_diff_review`` and
``harvest_codebase_audit``.  All repos are accessed with read-only git
commands; every yielded task passes ``schema.validate_task``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import os
import re
import subprocess
from pathlib import Path

from .oracles import evaluate_task
from .schema import CUTOFF_DATE, SCHEMA, scrub_pii, validate_task

ORCH_PY = "/mnt/raid0/llm/epyc-orchestrator/.venv/bin/python3"
_EXCERPT_CHARS = 6000
_FIX_RE = re.compile(r"^fix(\(|:|!)", re.I)
_CLEAN_RE = re.compile(r"^(feat|refactor|docs|test)(\(|:|!)", re.I)


def is_epyc_repo(path) -> bool:
    """Scope guard: only ``epyc-*`` repos (or ``/workspace``)."""
    p = Path(path).resolve()
    return p.name.startswith("epyc-") or str(p) == "/workspace"


def _git_raw(repo, *args) -> bytes:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          env=env, timeout=60).stdout


def _git(repo, *args) -> str:
    return _git_raw(repo, *args).decode("utf-8")


def _tip(repo) -> str:
    for ref in ("origin/main", "HEAD"):
        try:
            _git(repo, "rev-parse", "--verify", "-q", ref)
            return ref
        except (subprocess.SubprocessError, OSError):
            continue
    raise OSError("no ref")


def _commits(repos, cutoff):
    """Yield (repo, sha, parent, date, subject) for single-parent commits >= cutoff."""
    cutoff = max(cutoff, CUTOFF_DATE)
    for entry in repos:
        if not is_epyc_repo(entry):
            continue
        repo = Path(entry).resolve()
        try:
            out = _git(repo, "log", _tip(repo), "--no-merges", "--since=" + cutoff,
                       "--format=%H%x09%P%x09%cI%x09%s", "-n", "2000")
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            continue
        for rec in out.splitlines():
            f = rec.split("\t", 3)
            if len(f) != 4:
                continue
            sha, parents, date, subject = f
            pl = parents.split()
            if len(pl) != 1 or date[:10] < cutoff:
                continue
            yield repo, sha, pl[0], date[:10], subject


def _changes(repo, parent, sha):
    """Return [(status, path)] or None if any binary/rename/delete/odd entry."""
    ns = _git(repo, "diff", "--name-status", "--no-renames", parent, sha)
    rows = [ln.split("\t") for ln in ns.splitlines()]
    if any(len(r) != 2 or r[0] not in ("A", "M") for r in rows):
        return None
    num = _git(repo, "diff", "--numstat", "--no-renames", parent, sha)
    if any(ln.startswith("-\t") for ln in num.splitlines()):
        return None
    return [(r[0], r[1]) for r in rows]


def _show(repo, rev, path):
    try:
        return _git(repo, "show", f"{rev}:{path}")
    except (subprocess.SubprocessError, UnicodeDecodeError, OSError):
        return None


def _is_src(p):
    return p.endswith(".py") and p.startswith(("src/", "scripts/"))


def _is_test(p):
    return p.startswith("tests/") and p.endswith(".py") and Path(p).name.startswith("test_")


def _diff(repo, a, b, files, *extra):
    return _git(repo, "diff", "--no-ext-diff", "--no-renames", *extra, a, b, "--", *files)


def _python(repo: Path) -> str:
    return ORCH_PY if repo.name == "epyc-orchestrator" else "python3"


def _tid(archetype, repo, sha, salt=""):
    h = hashlib.sha256(f"{repo}:{sha}:{salt}".encode()).hexdigest()[:8]
    return f"t4_{archetype}_{h}"


def _excerpt(text, limit=_EXCERPT_CHARS):
    return text if len(text) <= limit else text[:limit] + "\n# ... [truncated]\n"


_EXCLUDE_CROSS = re.compile(r"twyne|sangha|graphene", re.I)


def _repo_label(repo: Path) -> str:
    return "epyc-root" if str(repo) == "/workspace" else repo.name


def _finish(task):
    """Validate; drop candidates that fail or mention non-epyc sibling repos."""
    if _EXCLUDE_CROSS.search(json.dumps(task)):
        return None
    if isinstance(task.get("provenance"), dict) and task["provenance"].get("repo"):
        task["provenance"]["repo"] = _repo_label(Path(task["provenance"]["repo"]))
    return task if not validate_task(task) else None


def _sc(x):
    return scrub_pii(x)


_UNSAFE_PATH_RE = re.compile(
    r"(?:^|/)(?:scripts/server/|.*(?:stack|launcher|reload|prewarm|docker|processes|stop_stale|live_|server_start|dual_mi210|thermal_safe|eval_tower))",
    re.I,
)
_UNSAFE_CONTENT_RE = re.compile(
    r"llama[-_]server|uvicorn|os\.kill|SIG(?:TERM|KILL|INT)|pkill|killall|"
    r"orchestrator_stack|stack_commands|cmd_stop|cmd_start|cmd_reload|"
    r"subprocess\.Popen|rocm-smi|(?:127\.0\.0\.1|localhost):8[01]\d\d",
    re.I,
)


def _is_hermetic_safe(paths: list[str], bodies: list[str]) -> bool:
    """Fail-closed guard: block any test/source that could touch live servers or ports."""
    for p in paths:
        if _UNSAFE_PATH_RE.search(p):
            return False
    for b in bodies:
        if _UNSAFE_CONTENT_RE.search(b):
            return False
    return True


def _test_hints(content):
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_"):
            out.append(n.name)
            doc = ast.get_docstring(n)
            if doc:
                out.append("  " + doc.splitlines()[0])
    mod = ast.get_docstring(tree)
    return ([mod.splitlines()[0]] if mod else []) + out[:16]


# ------------------------------------------------------------ context visibility
_FULL_FILE_CHARS = 36_000
_TEST_FILE_CHARS = 12_000
_AUDIT_BODY_CHARS = 12_000
_WINDOW_PAD = 150
_HEADER_LINES = 60


def _numbered(lines, lo, hi):
    """Lines lo..hi (1-based, inclusive) prefixed with 'N: '."""
    return [f"{k}: {lines[k - 1]}" for k in range(lo, min(hi, len(lines)) + 1)]


def _old_ranges(repo, parent, sha, path):
    """Parent-side line ranges touched by the fix (insertions anchor at the preceding line)."""
    d = _git(repo, "diff", "-U0", "--no-ext-diff", "--no-renames", parent, sha, "--", path)
    rngs = []
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+\S+ @@", d, re.M):
        a, c = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        rngs.append((a, a + c - 1) if c else (max(a, 1), max(a, 1)))
    return rngs


def _parent_view(body, ranges):
    """Line-numbered full file, or hunk-enclosing windows (+ header) when oversized."""
    lines = body.splitlines()
    if len(body) <= _FULL_FILE_CHARS:
        return "\n".join(_numbered(lines, 1, len(lines)))
    spans = [(1, min(_HEADER_LINES, len(lines)))]
    spans += [(max(1, a - _WINDOW_PAD), min(len(lines), b + _WINDOW_PAD)) for a, b in ranges]
    spans.sort()
    merged = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    parts = []
    for lo, hi in merged:
        parts.append(f"# --- lines {lo}-{hi} of {len(lines)} ---")
        parts.extend(_numbered(lines, lo, hi))
    return "\n".join(parts)


def hidden_hunk_lines(view, ranges):
    """Count modified parent lines NOT visible (as 'N: ') in a line-numbered view."""
    seen = {int(m.group(1)) for m in re.finditer(r"^(\d+): ", view, re.M)}
    return sum(1 for a, b in ranges for k in range(a, b + 1) if k not in seen)


def audit_pinned_bugfix_hunks(task, repo=None) -> int:
    """Total hidden bug-hunk lines across a pinned_bugfix task's files_at_parent (want 0)."""
    o = task["oracle"]
    repo = Path(repo or o["repo_path"])
    return sum(hidden_hunk_lines(task["context"]["files_at_parent"].get(f, ""),
                                 _old_ranges(repo, o["parent_sha"], o["fix_sha"], f))
               for f in o["target_files"])


def _outline(path, body):
    """Complete top-level symbol outline (+ body up to _AUDIT_BODY_CHARS) for audit context."""
    if not path.endswith(".py"):
        return _excerpt(body, _AUDIT_BODY_CHARS)
    out = ["# OUTLINE (all top-level symbols)"]
    try:
        tree = ast.parse(body)
    except SyntaxError:
        tree = None
    if tree is not None:
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kw = ("class" if isinstance(n, ast.ClassDef)
                      else "async def" if isinstance(n, ast.AsyncFunctionDef) else "def")
                sig = ""
                if not isinstance(n, ast.ClassDef):
                    sig = "(" + ast.unparse(n.args) + ")"
                doc = (ast.get_docstring(n) or "").strip().splitlines()
                out.append(f"L{n.lineno} {kw} {n.name}{sig}" + (f"  # {doc[0][:100]}" if doc else ""))
    out.append("# BODY")
    out.append(_excerpt(body, _AUDIT_BODY_CHARS))
    return "\n".join(out)


def hidden_audit_symbols(task) -> list[str]:
    """Expected 'path:symbol' items not visible in context['files'] (want [])."""
    files = task["context"]["files"]
    out = []
    for it in task["oracle"]["expected_items"]:
        if ":" not in it:
            continue
        f, sym = it.split(":", 1)
        if not re.search(rf"\b(?:def|class) {re.escape(sym)}\b", files.get(f, "")):
            out.append(it)
    return out


# ------------------------------------------------------------------ pinned_bugfix
def harvest_pinned_bugfix(repos, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    tasks: list[dict] = []
    for repo, sha, parent, date, subject in _commits(repos, cutoff):
        if len(tasks) >= limit:
            break
        try:
            ch = _changes(repo, parent, sha)
            if ch is None:
                continue
            src = sorted(p for _, p in ch if _is_src(p))
            tests = sorted(p for _, p in ch if _is_test(p))
            if not (1 <= len(src) <= 4 and 1 <= len(tests) <= 2):
                continue
            patch = _diff(repo, parent, sha, src)
            nlines = len(patch.splitlines())
            if not patch or nlines > 180:
                continue
            hints, excerpts, test_bodies, test_ctx = [], {}, [], {}
            for t in tests:
                body = _show(repo, sha, t)
                if body is None:
                    raise ValueError
                test_bodies.append(body)
                hints.extend(_test_hints(body))
            src_bodies = []
            for s in src:
                body = _show(repo, parent, s)
                if not body:  # greenfield / empty parent: nothing to fix
                    raise ValueError
                src_bodies.append(body)
                excerpts[s] = _sc(_parent_view(body, _old_ranges(repo, parent, sha, s)))
            for t, body in zip(tests, test_bodies, strict=True):
                test_ctx[t] = _sc(_excerpt(body, _TEST_FILE_CHARS))
            if not _is_hermetic_safe(src + tests, src_bodies + test_bodies + [patch]):
                continue
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError, ValueError):
            continue
        if not hints or _sc(patch) != patch:
            continue
        prompt = _sc(
            "Fix the repository so the targeted tests pass. Return a unified diff "
            "(git format, a/ b/ prefixes) touching only the source files.\n"
            f"Change description: {subject}\n"
            f"Source files to modify: {', '.join(src)}\n"
            f"Targeted test files: {', '.join(tests)}\n"
            "Test expectations:\n" + "\n".join(hints[:20]))
        if len(src) == 1 and nlines <= 25:
            diff_lvl = "frontdoor"
        elif len(src) <= 2 and nlines <= 80:
            diff_lvl = "coder"
        else:
            diff_lvl = "architect"
        task = {
            "schema": SCHEMA, "task_id": _tid("pinned_bugfix", repo, sha),
            "archetype": "pinned_bugfix", "difficulty": diff_lvl, "requires_worktree": True,
            "provenance": {"source_kind": "git", "source_date": date, "repo": str(repo),
                           "parent_sha": parent, "fix_sha": sha, "session_ref": None},
            "prompt": prompt, "context": {"files_at_parent": excerpts, "targeted_tests": test_ctx},
            "oracle": {"repo_path": str(repo), "parent_sha": parent, "fix_sha": sha,
                       "test_cmd": [_python(repo), "-m", "pytest", "-p", "no:cacheprovider",
                                    "-o", "addopts=", "--tb=short", *tests],
                       "target_files": src, "extra_test_files_from_fix": tests,
                       "expect_fail_at_parent": True, "timeout_s": 45},
            "gold_answer": patch,
        }
        t = _finish(task)
        if t and audit_pinned_bugfix_hunks(t, repo) == 0:
            tasks.append(t)
    return tasks


# ------------------------------------------------------------------ diff_review
_STOP = {"self", "true", "false", "return", "import", "from", "print", "str", "int",
         "list", "dict", "len", "isinstance", "else", "elif", "with", "assert", "lambda"}


def _idents(diff_text, subject):
    """Distinct identifiers from changed lines (most frequent first), then subject words."""
    counts: dict[str, int] = {}
    for ln in diff_text.splitlines():
        if ln[:1] in "+-" and not ln.startswith(("+++", "---")):
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", ln[1:]):
                low = tok.lower()
                if (keyword.iskeyword(tok) and tok != "None") or low in _STOP:
                    continue
                counts[low] = counts.get(low, 0) + 1
    ordered = sorted(counts, key=lambda k: (-counts[k], k))
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", subject.split(":", 1)[-1]):
        lw = w.lower()
        if lw in counts:
            ordered.remove(lw)
            ordered.insert(0, lw)
        elif lw not in _STOP and lw not in ("fix", "feat") and lw not in ordered:
            ordered.append(lw)  # subject word fallback
    return ordered


def _review_prompt(subject_hint, diff_text, ctx):
    return _sc(
        "You are reviewing a patch. Decide whether it introduces a defect (a regression, "
        "removed guard/check, or wrong default) or is a clean change. Reply with JSON "
        '{"verdict": "DEFECT"|"CLEAN", "files": [...], "summary": "..."}.\n\n'
        f"Patch:\n```diff\n{diff_text}```\n")


def harvest_diff_review(repos, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    want_defect = (limit * 3 + 4) // 5
    want_clean = limit - want_defect
    defects: list[dict] = []
    cleans: list[dict] = []
    for repo, sha, parent, date, subject in _commits(repos, cutoff):
        if len(defects) >= want_defect and len(cleans) >= want_clean:
            break
        is_fix = bool(_FIX_RE.match(subject))
        is_clean = bool(_CLEAN_RE.match(subject))
        if not (is_fix or is_clean):
            continue
        if (is_fix and len(defects) >= want_defect) or (is_clean and len(cleans) >= want_clean):
            continue
        try:
            ch = _changes(repo, parent, sha)
            if ch is None:
                continue
            src = sorted(p for _, p in ch if p.endswith(".py") and not _is_test(p))
            if not 1 <= len(src) <= 2:
                continue
            if is_fix:
                diff_text = _diff(repo, sha, parent, src)  # reversed: bug-introducing
                max_lines = 120
            else:
                diff_text = _diff(repo, parent, sha, src)
                max_lines = 100
            n = len(diff_text.splitlines())
            if not diff_text or n > max_lines:
                continue
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            continue
        if is_fix:
            ids = _idents(diff_text, subject)
            if len(ids) < 2:
                continue
            groups = [[i] for i in ids[:3]]
            oracle = {"expected_verdict": "DEFECT", "defect_files": src,
                      "defect_keywords_any_groups": groups}
            gold = {"verdict": "DEFECT", "files": src,
                    "summary": "Regression touching " + ", ".join(g[0] for g in groups)}
        else:
            oracle = {"expected_verdict": "CLEAN"}
            gold = {"verdict": "CLEAN", "files": [], "summary": "No defect found."}
        lvl = "frontdoor" if n <= 30 else "coder" if n <= 80 else "architect"
        task = {
            "schema": SCHEMA, "task_id": _tid("diff_review", repo, sha, "d" if is_fix else "c"),
            "archetype": "diff_review", "difficulty": lvl, "requires_worktree": False,
            "provenance": {"source_kind": "git", "source_date": date, "repo": str(repo),
                           "parent_sha": parent, "fix_sha": sha, "session_ref": None},
            "prompt": _review_prompt(subject, diff_text, None),
            "context": {"files": src}, "oracle": oracle,
            "gold_answer": _sc(json.dumps(gold)),
        }
        t = _finish(task)
        if not t or not evaluate_task(t, t["gold_answer"])["passed"]:
            continue
        (defects if is_fix else cleans).append(t)
    # Interleave 3 DEFECT : 2 CLEAN so any prefix slice preserves the 60/40 balance!
    mixed: list[dict] = []
    di = ci = 0
    while len(mixed) < limit and (di < len(defects) or ci < len(cleans)):
        for _ in range(3):
            if di < len(defects) and len(mixed) < limit:
                mixed.append(defects[di])
                di += 1
        for _ in range(2):
            if ci < len(cleans) and len(mixed) < limit:
                mixed.append(cleans[ci])
                ci += 1
    return mixed


# ------------------------------------------------------------------ codebase_audit
def _top_symbols(source, ranges):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lo = min([d.lineno for d in n.decorator_list] + [n.lineno])
            hi = n.end_lineno or n.lineno
            if any(a <= hi and b >= lo for a, b in ranges):
                out.append(n.name)
    return out


def _changed_ranges(repo, parent, sha, path):
    d = _git(repo, "diff", "-U0", "--no-ext-diff", "--no-renames", parent, sha, "--", path)
    rngs = []
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", d, re.M):
        start, cnt = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        rngs.append((start, start + max(cnt, 1) - 1))
    return rngs


def harvest_codebase_audit(repos, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    tasks: list[dict] = []
    for repo, sha, parent, date, subject in _commits(repos, cutoff):
        if len(tasks) >= limit:
            break
        try:
            ch = _changes(repo, parent, sha)
            if ch is None:
                continue
            files = sorted(p for _, p in ch if p.endswith((".py", ".yaml", ".yml")))
            if not 2 <= len(files) <= 6:
                continue
            items, ctx_files = set(), {}
            for f in files:
                body = _show(repo, sha, f)
                if body is None:
                    raise ValueError
                items.add(f)
                ctx_files[f] = _sc(_outline(f, body))
                if f.endswith(".py"):
                    for s in _top_symbols(body, _changed_ranges(repo, parent, sha, f)):
                        items.add(f"{f}:{s}")
            dirs = sorted({str(Path(f).parent) for f in files})
            distract = []
            for d in dirs:
                prefix = "" if d == "." else d + "/"
                ls = _git(repo, "ls-tree", "--name-only", sha, prefix or "./")
                for p in sorted(ls.splitlines()):
                    if p.endswith((".py", ".yaml", ".yml")) and p not in files \
                            and p not in distract and "/" not in p[len(prefix):]:
                        distract.append(p)
            if len(distract) < 3:
                continue
            for p in distract[:5]:
                body = _show(repo, sha, p)
                if body is None:
                    raise ValueError
                ctx_files[p] = _sc(_outline(p, body))
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError, ValueError):
            continue
        sorted_items = sorted(items)
        prompt = _sc(
            "Given the architectural change description below and the frozen file excerpts "
            "in the context (some files are unrelated distractors), list the exact files "
            "and top-level symbols affected. Use 'path' for a file and 'path:symbol' for a "
            "def/class (listing 'path:symbol' automatically includes its parent 'path'). "
            'Reply with JSON {"items": [...]}.\n'
            f"Change description: {subject}\n")
        lvl = "frontdoor" if len(files) == 2 else "coder" if len(files) <= 4 else "architect"
        task = {
            "schema": SCHEMA, "task_id": _tid("codebase_audit", repo, sha),
            "archetype": "codebase_audit", "difficulty": lvl, "requires_worktree": False,
            "provenance": {"source_kind": "git", "source_date": date, "repo": str(repo),
                           "parent_sha": parent, "fix_sha": sha, "session_ref": None},
            "prompt": prompt, "context": {"files": ctx_files},
            "oracle": {"expected_items": sorted_items, "min_f1": 0.80, "min_recall": 0.75},
            "gold_answer": json.dumps({"items": sorted_items}),
        }
        t = _finish(task)
        if t and not hidden_audit_symbols(t) and evaluate_task(t, t["gold_answer"])["passed"]:
            tasks.append(t)
    return tasks
