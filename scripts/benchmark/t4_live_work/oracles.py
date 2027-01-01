"""Deterministic oracles for the six T4 live-work archetypes."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

Result = dict


def _res(passed: bool, score: float, reason: str, **details) -> Result:
    return {"passed": bool(passed), "score": float(score), "reason": reason, "details": details}


def _text(candidate) -> str:
    if isinstance(candidate, str):
        return candidate
    return json.dumps(candidate, sort_keys=True)


def _json_candidates(text: str):
    """Yield parsed JSON values: whole text, fenced blocks, then embedded objects."""
    try:
        yield json.loads(text)
    except ValueError:
        pass
    for m in re.finditer(r"```(?:json)?\s*\n(.*?)```", text, re.S | re.I):
        try:
            yield json.loads(m.group(1))
        except ValueError:
            continue
    dec = json.JSONDecoder()
    for m in re.finditer(r"[{\[]", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        yield obj


def _extract_json(candidate, want=dict):
    if isinstance(candidate, want):
        return candidate
    for obj in _json_candidates(_text(candidate)):
        if isinstance(obj, want):
            return obj
    return None


# ---------------------------------------------------------------- pinned_bugfix
def _extract_patch(candidate) -> str:
    if isinstance(candidate, dict):
        candidate = candidate.get("patch") or candidate.get("answer") or ""
    text = str(candidate)
    m = re.search(r"```(?:diff|patch)\s*\n(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1)
    else:
        mu = re.search(r"```(?:diff|patch)\s*\n(.*)", text, re.S | re.I)
        if mu:
            text = re.sub(r"\n?`{1,3}\s*$", "\n", mu.group(1))
    text = "\n".join(
        ln for ln in text.splitlines() if not re.match(r"^\*\*\* (?:Begin|End) Patch\s*$", ln))
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def _py_apply(patch: str, root: Path) -> tuple[bool, str]:
    """Minimal unified-diff applier (fallback)."""
    lines = patch.splitlines()
    i, n = 0, len(lines)
    hunks_applied = 0
    try:
        while i < n:
            if not lines[i].startswith("--- "):
                i += 1
                continue
            old = lines[i][4:].split("\t")[0].strip()
            new = lines[i + 1][4:].split("\t")[0].strip()
            i += 2
            strip = lambda p: p.split("/", 1)[1] if "/" in p else p  # noqa: E731
            is_new, is_del = old == "/dev/null", new == "/dev/null"
            target = root / strip(new if not is_del else old)
            src = [] if is_new else target.read_text().splitlines(keepends=True)
            out: list[str] = []
            pos = 0
            while i < n and lines[i].startswith("@@"):
                m = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", lines[i])
                i += 1
                hunks_applied += 1
                body: list[str] = []
                while i < n and not lines[i].startswith(("@@", "--- ", "diff ")):
                    if not lines[i].startswith("\\") and not lines[i].startswith("*** "):
                        body.append(lines[i])
                    i += 1
                if m is None:
                    # bare hunk: locate the old-side sequence; must match exactly once
                    old_seq = [ln[1:] if ln[:1] in (" ", "-") else ln
                               for ln in body if not ln.startswith("+")]
                    if not old_seq:
                        return False, f"bare hunk without anchor in {target.name}"
                    k = len(old_seq)
                    hits = [j for j in range(pos, len(src) - k + 1)
                            if all(src[j + t].rstrip("\n") == old_seq[t] for t in range(k))]
                    if len(hits) != 1:
                        return False, f"bare hunk matches {len(hits)} places in {target.name}"
                    start = hits[0]
                else:
                    start = int(m.group(1)) - 1 if int(m.group(1)) else 0
                out.extend(src[pos:start])
                pos = start
                for ln in body:
                    if ln.startswith("+"):
                        out.append(ln[1:] + "\n")
                    elif ln.startswith("-"):
                        if pos >= len(src) or src[pos].rstrip("\n") != ln[1:]:
                            return False, f"context mismatch in {target.name}"
                        pos += 1
                    else:
                        ctx = ln[1:] if ln.startswith(" ") else ln
                        if pos >= len(src) or src[pos].rstrip("\n") != ctx:
                            return False, f"context mismatch in {target.name}"
                        out.append(src[pos])
                        pos += 1
            out.extend(src[pos:])
            if is_del:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(out))
    except (IndexError, OSError, AttributeError, ValueError) as e:
        return False, f"python applier failed: {e}"
    if hunks_applied == 0:
        return False, "no hunks applied"
    return True, "ok"


def _apply_patch(patch: str, root: Path) -> tuple[bool, str]:
    if not re.search(r"^--- .+\n\+\+\+ ", patch, re.M):
        return False, "no unified-diff file headers"
    pf = root.parent / (root.name + ".candidate.patch")
    pf.write_text(patch)
    attempts = (
        ["patch", "-p1", "--batch", "-s", "-i", str(pf)],
        ["git", "apply", "-p1", str(pf)],
    )
    for cmd in attempts:
        try:
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            return True, cmd[0]
    return _py_apply(patch, root)


def _wrap_pinned_cmd(cmd: list[str]) -> list[str]:
    cores = os.environ.get("T4_SANDBOX_CORES", "20-23").strip()
    if cores.lower() in ("", "off", "none") or not shutil.which("taskset") or not shutil.which("nice"):
        return cmd
    return ["nice", "-n", "19", "taskset", "-c", cores, *cmd]


def _sandbox_env() -> dict:
    env = {
        k: v for k, v in os.environ.items()
        if not any(t in k.upper() for t in ("EPISODIC", "LOG", "SESSION", "TOKEN", "KEY", "SECRET"))
    }
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ORCHESTRATOR_TEST_MODE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, timeout=120)


_HEAVY_TOP_DIRS = frozenset({"data", "artifacts", "benchmarks", "research", "docs", "models", "cache", "logs", "tmp"})


def _archive_paths(oracle: dict) -> list[str]:
    """Select top-level paths at parent_sha, skipping multi-GB data dirs unless needed."""
    repo, parent = oracle["repo_path"], oracle["parent_sha"]
    ls = _git(repo, "ls-tree", "--name-only", parent)
    if ls.returncode != 0:
        return []
    top = [ln.strip() for ln in ls.stdout.decode(errors="replace").splitlines() if ln.strip()]
    needed = set()
    for p in list(oracle.get("target_files") or []) + list(oracle.get("extra_test_files_from_fix") or []):
        needed.add(p.split("/", 1)[0])
    cmd_str = " ".join(str(x) for x in (oracle.get("test_cmd") or []))
    for d in _HEAVY_TOP_DIRS:
        if f"{d}/" in cmd_str:
            needed.add(d)
    keep = [t for t in top if t not in _HEAVY_TOP_DIRS or t in needed]
    return keep


def _export_sandbox(oracle: dict, dest: Path) -> tuple[bool, str]:
    """git archive parent_sha -> dest (no .git); overlay fix-introduced tests."""
    repo, parent = oracle["repo_path"], oracle["parent_sha"]
    keep = _archive_paths(oracle)
    cmd = ["git", "-C", repo, "archive", "--format=tar", parent]
    if keep:
        cmd += ["--", *keep]
    arc = subprocess.run(cmd, capture_output=True, timeout=120)
    if arc.returncode != 0:
        return False, f"git archive failed: {arc.stderr.decode(errors='replace')[:200]}"
    x = subprocess.run(["tar", "-x", "-C", str(dest)], input=arc.stdout, capture_output=True)
    if x.returncode != 0:
        return False, "tar extract failed"
    fix = oracle.get("fix_sha")
    for rel in oracle.get("extra_test_files_from_fix") or []:
        if not fix:
            return False, "extra_test_files_from_fix requires fix_sha"
        show = _git(repo, "show", f"{fix}:{rel}")
        if show.returncode != 0:
            return False, f"cannot read {rel} at fix_sha"
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(show.stdout)
    return True, "ok"


_UNSAFE_SANDBOX_PATH_RE = re.compile(
    r"(?:^|/)(?:scripts/server/|.*(?:stack|launcher|reload|prewarm|docker|processes|stop_stale|live_|server_start|dual_mi210|thermal_safe|eval_tower))",
    re.I,
)
_UNSAFE_SANDBOX_CONTENT_RE = re.compile(
    r"llama[-_]server|uvicorn|os\.kill|SIG(?:TERM|KILL|INT)|pkill|killall|"
    r"orchestrator_stack|stack_commands|cmd_stop|cmd_start|cmd_reload|"
    r"subprocess\.Popen|rocm-smi|(?:127\.0\.0\.1|localhost):8[01]\d\d",
    re.I,
)


def _check_sandbox_hermetic(oracle: dict, root: Path) -> tuple[bool, str]:
    """Defense-in-depth: refuse to execute any test that can touch live servers/ports."""
    rel_paths = list(oracle.get("extra_test_files_from_fix") or []) + [
        str(a) for a in (oracle.get("test_cmd") or []) if str(a).endswith(".py")
    ]
    for rel in dict.fromkeys(rel_paths):
        if _UNSAFE_SANDBOX_PATH_RE.search(rel):
            return False, f"unsafe non-hermetic test path blocked: {rel}"
        p = root / rel
        if p.is_file():
            m = _UNSAFE_SANDBOX_CONTENT_RE.search(p.read_text(errors="replace"))
            if m:
                return False, f"unsafe non-hermetic token {m.group(0)!r} blocked in {rel}"
    return True, "ok"


def _run_pinned(oracle: dict, patch: str | None) -> Result:
    timeout = int(oracle.get("timeout_s", 60))
    with tempfile.TemporaryDirectory(prefix="t4_sbx_") as tmp:
        root = Path(tmp) / "work"
        root.mkdir()
        ok, why = _export_sandbox(oracle, root)
        if not ok:
            return _res(False, 0.0, why, stage="export")
        assert not (root / ".git").exists()
        safe, reason = _check_sandbox_hermetic(oracle, root)
        if not safe:
            return _res(False, 0.0, reason, stage="safety")
        if patch is not None:
            ok, why = _apply_patch(patch, root)
            if not ok:
                return _res(False, 0.0, f"patch did not apply: {why}", stage="apply")
        try:
            r = subprocess.run(_wrap_pinned_cmd(oracle["test_cmd"]), cwd=root, env=_sandbox_env(),
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return _res(False, 0.0, "test timeout", stage="test", returncode=None)
        except OSError as e:
            return _res(False, 0.0, f"test_cmd failed to start: {e}", stage="test")
        passed = r.returncode == 0
        return _res(passed, 1.0 if passed else 0.0,
                    "tests pass" if passed else f"tests fail rc={r.returncode}",
                    stage="test", returncode=r.returncode, tail=(r.stdout + r.stderr)[-400:])


def oracle_pinned_bugfix(oracle: dict, candidate) -> Result:
    return _run_pinned(oracle, _extract_patch(candidate))


# --------------------------------------------------------------- log_forensics
def oracle_log_forensics(oracle: dict, candidate) -> Result:
    text = _text(candidate).lower()
    missing: list[str] = []
    checks = 0
    for f in oracle.get("required_files", []):
        checks += 1
        if f.lower() not in text and os.path.basename(f).lower() not in text:
            missing.append(f"file:{f}")
    for s in oracle.get("required_symbols", []):
        checks += 1
        if s.lower() not in text:
            missing.append(f"symbol:{s}")
    for g in oracle.get("required_keywords_any_groups", []):
        checks += 1
        if not any(k.lower() in text for k in g):
            missing.append(f"group:{g}")
    forbidden = [k for k in oracle.get("forbidden_keywords", []) if k.lower() in text]
    checks += len(oracle.get("forbidden_keywords", []))
    bad = len(missing) + len(forbidden)
    score = 1.0 if checks == 0 else max(0.0, (checks - bad) / checks)
    ok = bad == 0
    return _res(ok, score, "ok" if ok else f"missing={missing} forbidden={forbidden}",
                missing=missing, forbidden_hit=forbidden)


# ---------------------------------------------------------------- diff_review
def _verdict(candidate) -> str | None:
    obj = _extract_json(candidate)
    if obj and isinstance(obj.get("verdict"), str):
        v = obj["verdict"].strip().upper()
        if v in ("DEFECT", "CLEAN"):
            return v
    text = _text(candidate)
    m = re.search(r"verdict\W{0,4}(DEFECT|CLEAN)\b", text, re.I)
    if m:
        return m.group(1).upper()
    toks = {t.upper() for t in re.findall(r"\b(DEFECT|CLEAN)\b", text, re.I)}
    return toks.pop() if len(toks) == 1 else None


def oracle_diff_review(oracle: dict, candidate) -> Result:
    expected = oracle["expected_verdict"].upper()
    got = _verdict(candidate)
    if got is None:
        return _res(False, 0.0, "no unambiguous verdict", verdict=None)
    if expected == "CLEAN":
        ok = got == "CLEAN"
        return _res(ok, 1.0 if ok else 0.0, "ok" if ok else "false positive on clean diff", verdict=got)
    if got != "DEFECT":
        return _res(False, 0.0, "missed defect", verdict=got)
    text = _text(candidate).lower()
    missing = [f for f in oracle.get("defect_files", [])
               if f.lower() not in text and os.path.basename(f).lower() not in text]
    miss_groups = [g for g in oracle.get("defect_keywords_any_groups", [])
                   if not any(k.lower() in text for k in g)]
    total = len(oracle.get("defect_files", [])) + len(oracle.get("defect_keywords_any_groups", []))
    bad = len(missing) + len(miss_groups)
    ok = bad == 0
    score = 1.0 if total == 0 else max(0.0, (total - bad) / total)
    return _res(ok, score, "ok" if ok else f"missing files={missing} groups={miss_groups}",
                verdict=got, missing_files=missing, missing_groups=miss_groups)


# ------------------------------------------------------------ dispatch_scoping
def _norm_path(p: str) -> str:
    p = p.strip()
    while p.startswith("./"):
        p = p[2:]
    if p.endswith("/"):
        p += "**"
    return p


def _prefix(p: str) -> str:
    m = re.search(r"[*?\[]", p)
    if not m:
        return p
    head = p[: m.start()]
    return head[: head.rfind("/") + 1]


def _matches(pattern: str, path: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    return fnmatch.fnmatchcase(path, pattern)


def _is_glob(p: str) -> bool:
    return bool(re.search(r"[*?\[]", p))


def _overlap(a: str, b: str) -> bool:
    a, b = _norm_path(a), _norm_path(b)
    ga, gb = _is_glob(a), _is_glob(b)
    if not ga and not gb:
        return a == b
    if ga and not gb:
        return _matches(a, b)
    if gb and not ga:
        return _matches(b, a)
    pa, pb = _prefix(a), _prefix(b)
    return pa.startswith(pb) or pb.startswith(pa)


def oracle_dispatch_scoping(oracle: dict, candidate) -> Result:
    obj = _extract_json(candidate)
    workers = None
    if obj:
        workers = obj.get("workers", obj.get("assignments"))
    if not isinstance(workers, list) or not all(isinstance(w, dict) for w in workers):
        return _res(False, 0.0, "no parseable workers/assignments JSON")
    errs: list[str] = []
    ids = {w.get("task_id") for w in workers}
    for t in oracle.get("expected_tasks", []):
        if t not in ids:
            errs.append(f"uncovered task {t}")
    wfiles = [[_norm_path(str(f)) for f in (w.get("files") or [])] for w in workers]
    for w, files in zip(workers, wfiles, strict=True):
        if not str(w.get("verify_cmd") or "").strip():
            errs.append(f"empty verify_cmd for {w.get('task_id')}")
        for fp in oracle.get("forbidden_paths", []):
            if any(_overlap(f, fp) for f in files):
                errs.append(f"{w.get('task_id')} touches forbidden {fp}")
    if oracle.get("require_disjoint"):
        for i in range(len(workers)):
            for j in range(i + 1, len(workers)):
                if any(_overlap(a, b) for a in wfiles[i] for b in wfiles[j]):
                    errs.append(f"overlap {workers[i].get('task_id')} vs {workers[j].get('task_id')}")
    by_id = {w.get("task_id"): w for w in workers}
    for tid, tier in (oracle.get("expected_tiers") or {}).items():
        if tid in by_id and by_id[tid].get("tier") != tier:
            errs.append(f"tier mismatch {tid}: {by_id[tid].get('tier')!r} != {tier!r}")
    ok = not errs
    return _res(ok, 1.0 if ok else 0.0, "ok" if ok else "; ".join(errs), errors=errs)


# -------------------------------------------------------------- codebase_audit
def _norm_item(s: str) -> str:
    s = s.strip().strip("`").strip()
    while s.startswith("./"):
        s = s[2:]
    return s


def _audit_items(candidate) -> list[str]:
    if isinstance(candidate, dict):
        obj = candidate
    elif isinstance(candidate, list):
        obj = {"items": candidate}
    else:
        obj = _extract_json(candidate) or _extract_json(candidate, list)
        if isinstance(obj, list):
            obj = {"items": obj}
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        return [_norm_item(str(i)) for i in obj["items"] if str(i).strip()]
    items = []
    for ln in _text(candidate).splitlines():
        ln = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s*", "", ln).strip().strip("`")
        m = re.match(r"^([\w./\-]+(?::[\w.]+)?)\b", ln)
        if m and ("/" in m.group(1) or "." in m.group(1) or ":" in m.group(1)):
            items.append(_norm_item(m.group(1)))
    return items


def oracle_codebase_audit(oracle: dict, candidate) -> Result:
    expected = {_norm_item(i) for i in oracle["expected_items"]}
    got = set(_audit_items(candidate))
    got |= {it.split(":", 1)[0] for it in list(got) if ":" in it}
    tp = len(expected & got)
    prec = tp / len(got) if got else 0.0
    rec = tp / len(expected) if expected else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ok = f1 >= oracle.get("min_f1", 0.80) and rec >= oracle.get("min_recall", 0.75)
    return _res(ok, f1, f"p={prec:.2f} r={rec:.2f} f1={f1:.2f}",
                precision=prec, recall=rec, f1=f1,
                missing=sorted(expected - got), extra=sorted(got - expected))


# ------------------------------------------------------------ tool_compaction
_PROTECTED_COMPACTION_OBJ_RE = re.compile(
    r"(?:https?|file)://[^\s,;'\"\)\]>]+"
    r"|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|(?<![A-Za-z0-9_])/(?:[^\s,;'\"\)\]>]+)"
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z0-9._-]+/){2,}[A-Za-z0-9._~+@:%-]+"
    r"|\b[0-9a-fA-F]{8,64}\b"
)


def estimate_tokens(text: str) -> int:
    return max(len(text.split()), (len(text) + 3) // 4)


def estimate_compaction_tokens(
    text: str,
    required_substrings: list[str] | tuple[str, ...] = (),
    *,
    case_insensitive: bool = False,
) -> int:
    """Estimate compaction tokens while counting verbatim protected objects as 1 unit each.

    Protected objects include required_substrings matches, URLs/file URIs,
    filesystem paths, UUIDs, and >=8-char hex SHAs. Each match is replaced by a
    single 1-char placeholder token before applying estimate_tokens(), so long
    verbatim identifiers do not burn ceil(len/4) prose char budget while
    genuinely verbose prose still fails max_tokens.
    """
    normalized = text
    flags = re.IGNORECASE if case_insensitive else 0
    for sub in sorted((s for s in required_substrings if s), key=len, reverse=True):
        normalized = re.sub(re.escape(sub), " X ", normalized, flags=flags)
    normalized = _PROTECTED_COMPACTION_OBJ_RE.sub(" X ", normalized)
    normalized = " ".join(normalized.split())
    return estimate_tokens(normalized)


def oracle_tool_compaction(oracle: dict, candidate) -> Result:
    text = _text(candidate)
    ci = bool(oracle.get("case_insensitive", False))
    required = list(oracle.get("required_substrings", []))
    hay = text.lower() if ci else text
    missing = [s for s in required if (s.lower() if ci else s) not in hay]
    toks = estimate_compaction_tokens(text, required, case_insensitive=ci)
    within = toks <= oracle["max_tokens"]
    ok = within and not missing
    req = len(required)
    score = 1.0 if req == 0 else (req - len(missing)) / req
    if not within:
        score = min(score, 0.5)
    return _res(ok, score if ok else min(score, 0.99),
                "ok" if ok else f"tokens={toks}/{oracle['max_tokens']} missing={missing}",
                tokens=toks, raw_tokens=estimate_tokens(text), missing=missing)


_ORACLES = {
    "pinned_bugfix": oracle_pinned_bugfix,
    "log_forensics": oracle_log_forensics,
    "diff_review": oracle_diff_review,
    "dispatch_scoping": oracle_dispatch_scoping,
    "codebase_audit": oracle_codebase_audit,
    "tool_compaction": oracle_tool_compaction,
}


def evaluate_task(task: dict, candidate_answer) -> Result:
    fn = _ORACLES.get(task.get("archetype"))
    if fn is None:
        return _res(False, 0.0, f"unknown archetype {task.get('archetype')!r}")
    try:
        return fn(task["oracle"], candidate_answer)
    except Exception as e:  # noqa: BLE001 - oracle must never crash a batch
        return _res(False, 0.0, f"oracle error: {type(e).__name__}: {e}")


def validate_gold_3x(task: dict, *, runs: int = 3) -> dict:
    details: dict = {}
    if task.get("archetype") == "pinned_bugfix" and task["oracle"].get("expect_fail_at_parent", True):
        parent = _run_pinned(task["oracle"], None)
        details["parent_fails"] = not parent["passed"]
        if parent["passed"]:
            return {"valid": False, "passes": 0, "runs": runs,
                    "details": {**details, "reason": "tests pass at parent without patch"}}
    results = [evaluate_task(task, task["gold_answer"]) for _ in range(runs)]
    passes = sum(r["passed"] for r in results)
    details["reasons"] = sorted({r["reason"] for r in results})
    return {"valid": passes == runs, "passes": passes, "runs": runs, "details": details}
