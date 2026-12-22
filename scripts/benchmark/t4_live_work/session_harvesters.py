"""Read-only T4 harvesters mined from epyc-* sessions, logs and handoffs.

Archetypes: log_forensics, dispatch_scoping, tool_compaction. Pure stdlib; never
writes to any source DB/log. Every yielded task passes ``validate_task`` and its
gold answer passes the matching oracle.
"""

from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from . import schema
from .oracles import estimate_tokens, evaluate_task
from .schema import CUTOFF_DATE, scrub_pii, validate_task

_EXCLUDE = re.compile(r"twyne|sangha|graphene", re.I)
_HOME = "/home/node"
_BRAIN = f"{_HOME}/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl"
_TRANSCRIPT_GLOBS = (
    f"{_BRAIN}",
    f"{_HOME}/.claude/projects/-workspace/*.jsonl",
    f"{_HOME}/.claude/projects/-mnt-raid0-llm-epyc-*/*.jsonl",
    f"{_HOME}/.codex/sessions/2026/11/**/*.jsonl",
    f"{_HOME}/.codex/sessions/2026/12/**/*.jsonl",
)
_OPENCODE_DB = "/mnt/raid0/llm/opencode/epyc/opencode.db"
_ROOT = "/workspace"
_HANDOFF_GLOBS = (
    f"{_ROOT}/handoffs/active/*.md",
    f"{_ROOT}/research/deep-dives/intake-202612*/stage3-plan.md",
    f"{_ROOT}/progress/2026-12/*.md",
)
_PROGRESS_GLOBS = (f"{_ROOT}/progress/2026-12/*.md",)
_DATE_KEYS = ("timestamp", "time", "ts", "created_at", "created")


# ------------------------------------------------------------------ sources
def _iso_date(v) -> str | None:
    if isinstance(v, (int, float)) and v > 1e9:
        v = v / 1000 if v > 1e11 else v
        try:
            return _dt.datetime.fromtimestamp(v, _dt.timezone.utc).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(v, str):
        m = re.match(r"(\d{4}-\d{2}-\d{2})", v)
        return m.group(1) if m else None
    return None


def _file_date(p: Path) -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
    if m:
        return m.group(1)
    return _dt.datetime.fromtimestamp(p.stat().st_mtime, _dt.timezone.utc).strftime("%Y-%m-%d")


def _expand(patterns, exts) -> list[Path]:
    """Expand globs/dirs/files, newest first."""
    out: dict[str, Path] = {}
    for pat in patterns:
        pat = str(pat)
        if os.path.isdir(pat):
            cands = [os.path.join(d, f) for d, _, fs in os.walk(pat) for f in fs]
        else:
            cands = glob.glob(pat, recursive=True)
        for c in cands:
            if c.endswith(tuple(exts)) and os.path.isfile(c):
                out[c] = Path(c)

    def mt(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(out.values(), key=mt, reverse=True)


def _strings(obj, depth=0) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif depth < 12 and isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v, depth + 1)
    elif depth < 12 and isinstance(obj, list):
        for v in obj:
            yield from _strings(v, depth + 1)


def _rec_date(obj, fallback: str) -> str:
    if isinstance(obj, dict):
        for k in _DATE_KEYS:
            d = _iso_date(obj.get(k))
            if d:
                return d
    return fallback


def _jsonl_blobs(path: Path, cutoff: str) -> Iterator[tuple[str, str, str]]:
    fdate = _file_date(path)
    if fdate < cutoff:
        return
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                d = _rec_date(rec, fdate)
                if d < cutoff:
                    continue
                for s in _strings(rec):
                    yield s, d, path.name
    except OSError:
        return


def _db_blobs(db: str, cutoff: str, max_rows: int = 3000) -> Iterator[tuple[str, str, str]]:
    path = db.split("?")[0]
    if not os.path.exists(path):
        return
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error:
        return
    try:
        for tbl in ("session_message", "session_v2"):
            try:
                cur = con.execute(f"SELECT * FROM {tbl} ORDER BY rowid DESC LIMIT {max_rows}")  # noqa: S608
            except sqlite3.Error:
                continue
            cols = [c[0] for c in cur.description]
            for row in cur:
                rec = dict(zip(cols, row, strict=True))
                d = None
                for k, v in rec.items():
                    if any(t in k for t in ("time", "created")):
                        d = _iso_date(v)
                        if d:
                            break
                if not d or d < cutoff:
                    continue
                for v in rec.values():
                    if isinstance(v, str):
                        try:
                            parsed = json.loads(v)
                        except ValueError:
                            parsed = v
                        for s in _strings(parsed):
                            yield s, d, f"opencode.db:{tbl}"
    except sqlite3.Error:
        return
    finally:
        con.close()


def _blobs(sources, cutoff) -> Iterator[tuple[str, str, str]]:
    """Yield (text, date, ref) from transcripts, opencode db and md files."""
    pats = list(sources) if sources is not None else [*_TRANSCRIPT_GLOBS, _OPENCODE_DB]
    for p in _expand([x for x in pats if "opencode.db" not in str(x)], (".jsonl", ".md")):
        if p.suffix == ".md":
            d = _file_date(p)
            if d >= cutoff:
                try:
                    yield p.read_text(errors="replace"), d, p.name
                except OSError:
                    pass
        else:
            yield from _jsonl_blobs(p, cutoff)
    for x in pats:
        if "opencode.db" in str(x) or str(x).endswith(".db"):
            yield from _db_blobs(str(x), cutoff)


def _mk(arch, difficulty, kind, date, repo, ref, prompt, context, oracle, gold) -> dict | None:
    prompt, gold = scrub_pii(prompt), scrub_pii(gold)
    context = json.loads(scrub_pii(json.dumps(context)))
    key = hashlib.sha1((arch + prompt + gold).encode()).hexdigest()[:8]
    task = {
        "schema": schema.SCHEMA, "task_id": f"t4_{arch}_{key}", "archetype": arch,
        "difficulty": difficulty, "requires_worktree": False,
        "provenance": {"source_kind": kind, "source_date": date, "repo": repo,
                       "parent_sha": None, "fix_sha": None, "session_ref": ref},
        "prompt": prompt, "context": context, "oracle": oracle, "gold_answer": gold,
    }
    if date < CUTOFF_DATE or validate_task(task):
        return None
    if not evaluate_task(task, task["gold_answer"])["passed"]:
        return None
    return task


# ------------------------------------------------------------ log forensics
_FAIL = re.compile(
    r"FAILED |Traceback \(most recent call last\)|AssertionError|ValueError|ImportError|"
    r"SyntaxError|error:|BLOCKED:|command exited with code [1-9]|\b[A-Z]{1,3}\d{3,4}\b .*\.py")
_PATH = re.compile(r"[\w./\-]+\.(?:py|cpp|h|sh)\b")
_ERRCLS = re.compile(r"\b(\w*(?:Error|Exception))\b|\berror:|\bBLOCKED:|\bFAILED\b")
_SKIP_TXT = re.compile(r"twyne|sangha|graphene", re.I)


_STDLIB_FRAME = re.compile(r"(?:/lib/python\d|site-packages|/\.venv/|/usr/lib|/usr/include|<frozen)", re.I)


def _diagnose(lines: list[str]) -> tuple[str, str, str, str] | None:
    text = "\n".join(lines)
    paths = [p for p in _PATH.findall(text) if not _STDLIB_FRAME.search(p)]
    if not paths:
        return None
    sym = None
    err = None
    fpath = None
    for i, ln in enumerate(lines):
        m = re.search(r'File "([^"]+\.(?:py|cpp|h|sh))", line \d+, in (\w+)', ln)
        if m and m.group(2) != "<module>" and not _STDLIB_FRAME.search(m.group(1)):
            fpath, sym = m.group(1), m.group(2)
        m = re.match(r"\s*(\w+(?:Error|Exception))\b:?\s*(.*)", ln)
        if m:
            err = (m.group(1), m.group(2)[:160])
        m = re.search(r"FAILED\s+([\w./\-]+\.py)::(?:\w+::)?(\w+)", ln)
        if m and not sym and not _STDLIB_FRAME.search(m.group(1)):
            fpath, sym = m.group(1), m.group(2)
        m = re.search(r"([\w./\-]+\.(?:cpp|h|py|sh)):\d+(?::\d+)?:\s*error:\s*(.*)", ln)
        if m and not err and not _STDLIB_FRAME.search(m.group(1)):
            fpath, err = m.group(1), ("error", m.group(2)[:160])
            sm = re.search(r"['‘`]([A-Za-z_]\w+)['’`]", m.group(2))
            sym = sym or (sm.group(1) if sm else None)
        m = re.match(r"\s*([\w./\-]+\.py):\d+:\d+:\s+([A-Z]{1,3}\d{3,4})\s+(.*)", ln)
        if m and not err and not _STDLIB_FRAME.search(m.group(1)):
            fpath, err = m.group(1), (m.group(2), m.group(3)[:160])
            sm = re.search(r"[`'\"]([A-Za-z_][\w.]*)[`'\"]", m.group(3))
            sym = sym or (sm.group(1) if sm else None)
        m = re.search(r"(?:def|class)\s+(\w+)", ln)
        if m and not sym and err:
            sym = m.group(1)
    if not (err and fpath and sym) or _STDLIB_FRAME.search(fpath):
        return None
    return fpath, sym, err[0], err[1]


def _excerpt(text: str) -> list[str] | None:
    lines = text.splitlines()
    if len(lines) < 25:
        return None
    idx = next((i for i, ln in enumerate(lines) if _FAIL.search(ln)), None)
    if idx is None:
        return None
    start = max(0, min(idx - 10, len(lines) - 25))
    return lines[start:start + 140]


def harvest_log_forensics(sources=None, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for text, date, ref in _blobs(sources, cutoff):
        if len(out) >= limit:
            break
        if len(text) < 600 or _SKIP_TXT.search(text) or not _FAIL.search(text):
            continue
        ex = _excerpt(text)
        if not ex:
            continue
        excerpt = scrub_pii("\n".join(ex))
        diag = _diagnose(excerpt.splitlines())
        if not diag:
            continue
        fpath, sym, ecls, cause = diag
        sig = (os.path.basename(fpath), f"{ecls}:{sym}")
        if sig in seen:
            continue
        gold = json.dumps({"file": fpath, "symbol": sym, "error": ecls,
                           "root_cause": f"{ecls} raised in {sym} ({os.path.basename(fpath)}): {cause}".strip()})
        oracle = {"required_files": [fpath], "required_symbols": [sym],
                  "required_keywords_any_groups": [[ecls]], "forbidden_keywords": []}
        prompt = ("Diagnose the root cause of this failure log from a real engineering session. "
                  "Name the exact failing file, the failing symbol/function, the error class and the cause.")
        t = _mk("log_forensics", "coder", "session_log", date, "epyc-inference-research", ref,
                prompt, {"log": excerpt}, oracle, gold)
        if t:
            seen.add(sig)
            out.append(t)
    return out


# --------------------------------------------------------- dispatch scoping
_TASK_ID = re.compile(r"\b([A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+){1,6})\b")
_TICK = re.compile(r"`([^`\n]+)`")
_TIER = re.compile(r"\[(non-inference|inference)\]", re.I)
_DEFAULT_FORBIDDEN = ("orchestration/autopilot_journal_1.jsonl", "orchestration/model_registry.yaml")
_VERIFY = re.compile(r"^(?:pytest|nice|python3?|ruff|bash|make)\b")


def _looks_path(s: str) -> bool:
    return (" " not in s and not s.startswith(("-", "http")) and
            ("/" in s or "*" in s) and bool(re.search(r"\.\w+$|/\*\*?$|/$|\*", s)))


def _task_blocks(text: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    cur: tuple[str, list[str]] | None = None
    for ln in text.splitlines():
        ids = _TASK_ID.findall(ln)
        ids = [i for i in ids if any(ch.isdigit() for ch in i) or i.count("-") >= 2]
        if (ln.startswith("#") or ln.lstrip().startswith(("-", "*", "|"))) and ids and not ln.startswith("  "):
            cur = (ids[0], [ln])
            blocks.append(cur)
        elif cur is not None and (ln.startswith((" ", "\t")) or ln.strip()) and not ln.startswith("#"):
            cur[1].append(ln)
        elif ln.startswith("#"):
            cur = None
    return blocks


def _parse_candidates(text: str) -> tuple[list[dict], list[str]]:
    cands, dirty = [], []
    for tid, lines in _task_blocks(text):
        blk = "\n".join(lines)
        ticks = [t.strip() for t in _TICK.findall(blk)]
        paths = [t for t in ticks if _looks_path(t)]
        for ln in lines:
            if re.search(r"dirty|do not touch|forbidden|live runtime|other track", ln, re.I):
                dirty += [t for t in _TICK.findall(ln) if _looks_path(t)]
        paths = [p for p in paths if p not in dirty]
        tier = _TIER.search(blk)
        if not tier or not paths:
            continue
        verify = next((t for t in ticks if _VERIFY.match(t)), None)
        cands.append({"task_id": tid, "files": paths[:3], "tier": tier.group(1).lower(),
                      "verify_cmd": verify or f"pytest -p no:cacheprovider -o addopts='' {paths[0]}",
                      "raw_block": scrub_pii(blk[:1200])})
    return cands, dirty


def _overlap(a: str, b: str) -> bool:
    from .oracles import _overlap as ov
    return ov(a, b)


def harvest_dispatch_scoping(sources=None, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    pats = list(sources) if sources is not None else list(_HANDOFF_GLOBS)
    out: list[dict] = []
    for p in _expand(pats, (".md",)):
        if len(out) >= limit:
            break
        date = _file_date(p)
        if date < cutoff:
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        if _EXCLUDE.search(text):
            continue
        cands, dirty = _parse_candidates(text)
        # Partition into multiple non-overlapping 2-4 task dispatch packets per doc.
        remaining = list(cands)
        used_global: set[str] = set()
        while len(remaining) >= 2 and len(out) < limit:
            picked: list[dict] = []
            leftover: list[dict] = []
            for c in remaining:
                if c["task_id"] in used_global:
                    continue
                if len(picked) < 4 and not any(
                    _overlap(a, b) for q in picked for a in q["files"] for b in c["files"]
                ):
                    picked.append(c)
                    used_global.add(c["task_id"])
                else:
                    leftover.append(c)
            if len(picked) < 2:
                break
            remaining = leftover
            forb: list[str] = []
            for cand in [*dirty, *_DEFAULT_FORBIDDEN]:
                if len(forb) == 2:
                    break
                if not any(_overlap(cand, f) for q in picked for f in q["files"]) and cand not in forb:
                    forb.append(cand)
            if not forb:
                continue
            workers = [
                {"task_id": w["task_id"], "files": w["files"], "tier": w["tier"], "verify_cmd": w["verify_cmd"]}
                for w in picked
            ]
            gold = json.dumps({"workers": workers})
            prompt = (
                "Produce a JSON dispatch plan {\"workers\": [{\"task_id\", \"files\", \"tier\", \"verify_cmd\"}]} "
                "with one worker per task described in the raw handoff excerpts below. File surfaces must be "
                "strictly disjoint, each worker needs a targeted verify_cmd, tier must be the exact string "
                "\"inference\" or \"non-inference\" matching each task's [inference]/[non-inference] "
                "tag (do NOT use model or role names), and no worker may touch the forbidden paths.")
            ctx = {
                "raw_task_excerpts": [w["raw_block"] for w in picked],
                "forbidden_paths": forb,
                "source_doc": p.name,
            }
            oracle = {"expected_tasks": [w["task_id"] for w in picked], "forbidden_paths": forb,
                      "require_disjoint": True, "expected_tiers": {w["task_id"]: w["tier"] for w in picked}}
            t = _mk("dispatch_scoping", "architect", "handoff", date, "epyc-root", p.name,
                    prompt, ctx, oracle, gold)
            if t:
                out.append(t)
    return out


# ---------------------------------------------------------- tool compaction
_SHA = re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,12}\b")
_COUNTS = re.compile(r"\b\d+ (?:passed|failed|errors?|skipped)\b")
_EXIT = re.compile(r"\bexit(?:ed)?(?: with)?(?: code)?[ =:]+\d+\b", re.I)
_FILE = re.compile(r"[\w./\-]*/[\w\-]+\.(?:py|json|md|cpp|h|sh|yaml)\b")
_METRIC = re.compile(r"\b[A-Za-z_][\w ]{2,24}[:=] ?-?\d+\.\d+\b")


def _pick_substrings(raw: str) -> list[str] | None:
    groups = [_COUNTS.findall(raw), _EXIT.findall(raw), _SHA.findall(raw),
              _FILE.findall(raw), _METRIC.findall(raw)]
    picked: list[str] = []
    for rnd in range(3):
        for g in groups:
            uniq = list(dict.fromkeys(g))
            if rnd < len(uniq):
                s = uniq[rnd].strip()
                if s not in picked and not schema.has_pii(s) and len(s) <= 90 and not _EXCLUDE.search(s):
                    picked.append(s)
            if len(picked) == 7:
                return picked
    return picked if len(picked) >= 4 else None


def harvest_tool_compaction(sources=None, *, cutoff=CUTOFF_DATE, limit=60) -> list[dict]:
    pats = list(sources) if sources is not None else [*_TRANSCRIPT_GLOBS, *_PROGRESS_GLOBS, _OPENCODE_DB]
    out: list[dict] = []
    seen: set[str] = set()
    for text, date, ref in _blobs(pats, cutoff):
        if len(out) >= limit:
            break
        if not 2500 <= len(text) <= 25000 or _EXCLUDE.search(text):
            continue
        raw = scrub_pii(text)
        h = hashlib.sha1(raw.encode()).hexdigest()
        if h in seen:
            continue
        keep = _pick_substrings(raw)
        if not keep:
            continue
        raw_tok = estimate_tokens(raw)
        budget = max(100, min(220, raw_tok // 4))
        if raw_tok < 4 * budget:
            continue
        gold = "Summary of tool output:\n" + "\n".join(f"- {s}" for s in keep)
        if estimate_tokens(gold) > budget:
            continue
        prompt = (f"Compact the following tool output into a summary of at most {budget} tokens. "
                  "Preserve the exact critical identifiers, counts, paths and numbers.")
        oracle = {"max_tokens": budget, "required_substrings": keep}
        t = _mk("tool_compaction", "frontdoor", "tool_output", date, "epyc-inference-research",
                ref, prompt, {"tool_output": raw}, oracle, gold)
        if t:
            seen.add(h)
            out.append(t)
    return out
