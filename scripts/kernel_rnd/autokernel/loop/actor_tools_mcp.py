"""Bounded-output profile tools for the autokernel planner/author actor (HS-4-P6).

Code exploration tools (``code_search``, ``peek``/``read_range``, ``grep``,
``peek_grep``) are served by the shared ``orchestrator`` MCP server
(``epyc-orchestrator/src/mcp_server.py``). This autokernel-owned server stays
scoped to the two perf-profile readers (``profile_top``, ``symbol_annotate``)
plus the C/C++ outline heuristic (``_outline_c``) consumed by
``hs4_p6_shared_core``.

Launched by opencode per run as a local stdio MCP server::

    <python> -m scripts.kernel_rnd.autokernel.loop.actor_tools_mcp \\
        [--root <lane worktree>] [--profiles <dir>]...

with cwd = the research repo root. The tool logic is plain stdlib functions
(importable and testable without ``mcp``); the MCP SDK is imported only inside
``build_server()`` / ``main()``.

Confinement: every profile must realpath inside one of the ``--profiles`` dirs.
Symlinks that leave are refused.

DS41-C20d: ``profile_top`` and ``symbol_annotate`` (and the ``_dso_symbols`` short-name
resolution ``symbol_annotate`` uses internally, DS41-C23) take an optional ``cache``
(a ``perf_cache.PerfCache``); the live server (``build_server``) always constructs one,
so real ``perf`` subprocesses run at most once per (profile, dso, sort/symbol) and every
repeat call -- including every ``limit=`` variation, which is applied to the already-
parsed rows and never touches perf's own argv -- is served from that cache without
re-invoking perf. ``cache=None`` (the default for direct calls, e.g. every existing
test) reproduces today's uncached behavior exactly, one real subprocess per call.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from typing import Any, List, Optional, Sequence, Tuple

from . import perf_cache

# ---------------------------------------------------------------------------
# Caps. The model sees these numbers in tool descriptions and truncation notices.
# ---------------------------------------------------------------------------
OUTLINE_MAX_CHARS = 160

PROFILE_DEFAULT_LIMIT = 40
PROFILE_MAX_LIMIT = 80
PROFILE_PERCENT_LIMIT = "0.3"
PROFILE_ROW_CHARS = 240
PROFILE_LIST_MAX = 100
PERF_TIMEOUT_S = 90

ANNOTATE_DEFAULT_LINES = 120
ANNOTATE_MAX_LINES = 200
ANNOTATE_ROW_CHARS = 200


class ToolError(Exception):
    """A refusal or bad argument; rendered to the model as 'ERROR: ...'."""


# ---------------------------------------------------------------------------
# Confinement & shared formatting helpers
# ---------------------------------------------------------------------------
def _real(p: str) -> str:
    return os.path.realpath(os.path.expanduser(p))


def _inside(child_real: str, parent_real: str) -> bool:
    try:
        return os.path.commonpath([child_real, parent_real]) == parent_real
    except ValueError:
        return False


def _clamp(value, lo: int, hi: int, name: str, notes: List[str]) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be an integer, got {value!r}")
    if v > hi:
        notes.append(f"[{name} clamped from {v} to max {hi}]")
        return hi
    if v < lo:
        notes.append(f"[{name} raised from {v} to min {lo}]")
        return lo
    return v


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "\u2026"


# ---------------------------------------------------------------------------
# C/C++ outline heuristic (retained for hs4_p6_shared_core.load_actor_parser)
# ---------------------------------------------------------------------------
_CONTROL = {"if", "for", "while", "switch", "return", "else", "do", "sizeof", "case",
            "catch", "decltype", "alignof", "static_assert", "defined", "new", "delete",
            "throw", "typeid", "co_return", "co_await", "__attribute__", "alignas",
            "_Pragma", "__declspec", "goto"}
_RX_STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_RX_TEMPLATE = re.compile(r"^\s*template\s*<")
_RX_TYPE = re.compile(
    r"^\s*(?:template\s*<.*>\s*)?(?:typedef\s+)?(?:(?:alignas\s*\([^)]*\)|__attribute__\s*\(\(.*?\)\))\s*)*"
    r"(struct|class|union|enum(?:\s+class|\s+struct)?)\s+(?:alignas\s*\([^)]*\)\s*)?"
    r"(?:\w+\s+)*?([A-Za-z_]\w*)\b")
_RX_NAMESPACE = re.compile(r'^\s*(?:inline\s+)?namespace\b\s*([\w:]*)|^\s*extern\s+"C(?:\+\+)?"')
_RX_FUNC = re.compile(
    r"^\s*(?:[A-Za-z_~][^=;(){}]*?)?\b(operator\s*(?:\(\)|[^\s(]+)|~?[A-Za-z_]\w*"
    r"(?:\s*<[^;(){}]*>)?(?:::~?[A-Za-z_]\w*)*)\s*\(")
_RX_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\(")


def _strip_c(line: str, in_block: bool) -> Tuple[str, bool]:
    """Remove comments and string literals from one line; track /* */ state."""
    out = []
    i = 0
    n = len(line)
    while i < n:
        if in_block:
            j = line.find("*/", i)
            if j < 0:
                return "".join(out), True
            i = j + 2
            in_block = False
            continue
        j_block = line.find("/*", i)
        j_line = line.find("//", i)
        cut = [x for x in (j_block, j_line) if x >= 0]
        if not cut:
            out.append(line[i:])
            break
        k = min(cut)
        out.append(line[i:k])
        if k == j_line:
            break
        in_block = True
        i = k + 2
    return _RX_STRING.sub('""', "".join(out)), in_block


def _outline_c(lines: Sequence[str]) -> List[Tuple[int, int, str]]:
    entries: List[Tuple[int, int, str]] = []
    stack: List[str] = []           # scope kinds: ns | type | block
    in_block_comment = False
    template: Optional[Tuple[int, str]] = None
    pending: Optional[Tuple[int, str, str]] = None  # (lineno, text, open_kind)
    for lineno, raw in enumerate(lines, 1):
        code, in_block_comment = _strip_c(raw, in_block_comment)
        s = code.strip()
        if not s:
            continue
        decl = all(k in ("ns", "type") for k in stack)
        if s.startswith("#"):
            m = _RX_DEFINE.match(s)
            if m and decl:
                entries.append((lineno, len(stack), _cut("#define " + m.group(1) + "(...)",
                                                         OUTLINE_MAX_CHARS)))
            continue
        if decl:
            if _RX_TEMPLATE.match(s):
                template = (lineno, s)
            m_ns = _RX_NAMESPACE.match(s)
            m_ty = _RX_TYPE.match(s)
            m_fn = _RX_FUNC.match(s)
            if m_ns:
                pending = (lineno, s, "ns")
            elif m_ty and "(" not in s.split(m_ty.group(2), 1)[0]:
                kind = "block" if m_ty.group(1).startswith("enum") else "type"
                pending = (lineno, s, kind)
            elif m_fn and m_fn.group(1).split("<")[0].strip() not in _CONTROL \
                    and not s.startswith(("return", "else", "case")):
                text, start = s, lineno
                if template is not None and template[0] >= lineno - 2 and template[1] != s:
                    text, start = template[1].rstrip() + " " + s, template[0]
                pending = (start, text, "func")
        for ch in code:
            if ch == "{":
                if pending is not None:
                    ln, text, kind = pending
                    # record on the opening brace: a definition, not a prototype
                    if all(k in ("ns", "type") for k in stack):
                        entries.append((ln, len([k for k in stack if k == "type"]),
                                        _cut(text, OUTLINE_MAX_CHARS)))
                    stack.append("block" if kind == "func" else kind)
                    pending = None
                    template = None
                else:
                    stack.append("block")
            elif ch == "}":
                if stack:
                    stack.pop()
            elif ch == ";" and pending is not None and not stack_decl_paren_open(code):
                # prototype / forward declaration / variable: not a definition
                pending = None
                template = None
    return entries


def stack_decl_paren_open(code: str) -> bool:
    """True when a ';' on this line sits inside parentheses (e.g. a for(;;) header)."""
    depth = 0
    for ch in code:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == ";":
            return depth > 0
    return False


# ---------------------------------------------------------------------------
# 1/2. perf profiles (autokernel-owned)
# ---------------------------------------------------------------------------
def _looks_like_profile(name: str) -> bool:
    return name.endswith(".data") or name.startswith("perf.data")


def list_profiles(profile_dirs: Sequence[str]) -> List[Tuple[str, int, float]]:
    found = []
    for d in profile_dirs:
        dr = _real(d)
        if not os.path.isdir(dr):
            continue
        base_depth = dr.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(dr, followlinks=False):
            if dirpath.count(os.sep) - base_depth >= 3:
                dirnames[:] = []
            for fn in filenames:
                if not _looks_like_profile(fn):
                    continue
                full = os.path.join(dirpath, fn)
                real = _real(full)
                if not _inside(real, dr) or not os.path.isfile(real):
                    continue
                st = os.stat(real)
                found.append((full, st.st_size, st.st_mtime))
    found.sort(key=lambda t: -t[2])
    return found


def resolve_profile(profile_dirs: Sequence[str], profile: str) -> str:
    if not profile_dirs:
        raise ToolError("no --profiles directory was configured for this run")
    reals = [_real(d) for d in profile_dirs]
    refused = ToolError(f"profile {profile!r} resolves outside the --profiles dirs; refused")
    if os.path.isabs(profile):
        real = _real(profile)
        if not any(_inside(real, d) for d in reals):
            raise refused
        candidates = [real]
    else:
        candidates = [_real(os.path.join(d, profile)) for d in reals]
    for real in candidates:
        if not os.path.exists(real):
            continue
        if not any(_inside(real, d) for d in reals):
            raise refused
        if os.path.isfile(real):
            return real
    raise ToolError(f"profile {profile!r} not found; call profile_top() with no profile to list")


def _run_perf(cmd: List[str]) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=PERF_TIMEOUT_S, stdin=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired:
        raise ToolError(f"perf timed out after {PERF_TIMEOUT_S}s; pass dso= to narrow")
    except OSError as e:
        raise ToolError(f"could not run perf: {e}")
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _run_perf_cached(cmd: List[str], real: str,
                     cache: "Optional[perf_cache.PerfCache]") -> Tuple[int, str, str]:
    """`_run_perf`, but served from `cache` on a repeat (profile, argv) call.

    A timeout/OSError from `_run_perf` raises ToolError *before* `get_or_compute`
    would store anything, so a failed or timed-out call is never cached as if it
    were an answer -- the next call tries perf again."""
    if cache is None:
        return _run_perf(cmd)
    sig = perf_cache.sig_from_cmd(cmd, real)
    return cache.get_or_compute(real, sig, lambda: _run_perf(cmd))


def _no_samples(*texts: str) -> bool:
    joined = "\n".join(texts).lower()
    return "no samples" in joined or "has no samples" in joined


def profile_top(profile_dirs: Sequence[str], profile: Optional[str] = None,
                limit: int = PROFILE_DEFAULT_LIMIT, dso: Optional[str] = None,
                cache: "Optional[perf_cache.PerfCache]" = None) -> str:
    if not profile:
        items = list_profiles(profile_dirs)
        if not profile_dirs:
            return "no --profiles directory was configured for this run"
        if not items:
            return f"no perf .data files under: {', '.join(_real(d) for d in profile_dirs)}"
        out = [f"{len(items)} profile(s) (newest first):"]
        for full, size, mtime in items[:PROFILE_LIST_MAX]:
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))
            out.append(f"{full}  {size / 1e6:.1f} MB  {ts}")
        if len(items) > PROFILE_LIST_MAX:
            out.append(f"[truncated: {len(items) - PROFILE_LIST_MAX} more]")
        return "\n".join(out)
    notes: List[str] = []
    lim = _clamp(limit, 1, PROFILE_MAX_LIMIT, "limit", notes)
    real = resolve_profile(profile_dirs, profile)
    cmd = ["perf", "report", "--stdio", "--no-children", "--force", "-i", real,
           "--percent-limit", PROFILE_PERCENT_LIMIT, "--sort", "dso,symbol"]
    if dso:
        cmd += ["--dsos", dso]
    rc, stdout, stderr = _run_perf_cached(cmd, real, cache)
    rows = [ln.rstrip() for ln in stdout.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    meta = [ln.strip("# ").strip() for ln in stdout.splitlines()
            if ln.startswith("# Samples") or ln.startswith("# Event count")]
    if _no_samples(stdout, stderr) or (not rows and rc == 0):
        where = f" for dso {dso!r}" if dso else ""
        return f"no samples in {real}{where} (perf report found nothing to show)"
    if rc != 0 and not rows:
        return f"perf report failed (exit {rc}): {_cut(stderr.strip(), 400)}"
    out = [f"perf report {os.path.basename(real)} (dso,symbol; --no-children; "
           f">= {PROFILE_PERCENT_LIMIT}%)" + (f" dso={dso}" if dso else "")]
    out += notes + meta
    out.append("# Overhead  Shared Object  Symbol")
    out += [_cut(r, PROFILE_ROW_CHARS) for r in rows[:lim]]
    if len(rows) > lim:
        out.append(f"[truncated: showing top {lim} of {len(rows)} rows (limit cap "
                   f"{PROFILE_MAX_LIMIT}); pass dso= to narrow]")
    return "\n".join(out)


_RX_ANN_PCT = re.compile(r"^\s*(\d+\.\d+)(?:\s+\d+\.\d+)*\s+:")
_RX_SYMBOL_ROW = re.compile(r"^\s*(\d+\.\d+)%\s+\[.\]\s+(.*\S)\s*$")
#: How far down the DSO's symbol list a short name is resolved, and how many
#: candidates an ambiguous name lists.
RESOLVE_PERCENT_LIMIT = "0.01"
RESOLVE_MAX_CANDIDATES = 15
_ANON_NS = "(anonymous namespace)::"


def _drop_args(name: str) -> str:
    """`void f<A, 1>(int, long)` -> `void f<A, 1>`: cut the trailing argument list."""
    name = name.strip()
    if not name.endswith(")"):
        return name
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        if name[i] == ")":
            depth += 1
        elif name[i] == "(":
            depth -= 1
            if depth == 0:
                return name[:i].rstrip()
    return name


def _symbol_core(name: str) -> str:
    """The comparable core of a demangled name: no `(anonymous namespace)::`, no
    argument list, no return type, no whitespace. `void (anonymous namespace)::
    mul_mat_qX_K_q8_2_X4_T<(anonymous namespace)::DequantizerQ4K_AVX2, 1>(int, ...)`
    and the planner's `mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>` share one."""
    bare = _drop_args(name.replace(_ANON_NS, ""))
    depth, cut = 0, 0
    for i, ch in enumerate(bare):          # last depth-0 space ends the return type
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        elif ch == " " and depth == 0:
            cut = i + 1
    return re.sub(r"\s+", "", bare[cut:])


def _dso_symbols(real: str, dso: str,
                 cache: "Optional[perf_cache.PerfCache]" = None) -> List[Tuple[float, str]]:
    """(overhead %, full demangled name) for every sampled symbol of `dso`."""
    cmd = ["perf", "report", "--stdio", "--no-children", "--force", "-i", real,
           "--percent-limit", RESOLVE_PERCENT_LIMIT, "--sort", "symbol", "--dsos", dso]
    _rc, stdout, _stderr = _run_perf_cached(cmd, real, cache)
    rows = []
    for ln in stdout.splitlines():
        m = _RX_SYMBOL_ROW.match(ln)
        if m:
            # perf 6.17 appends `IPC  [IPC Coverage]` columns to a `--sort symbol` row
            # (`...DataInfo const&, int)          -      -` on the DS41 profile, smoke
            # 2026-09-24). A demangled name never holds two consecutive spaces, so the
            # name ends at the first run of them.
            rows.append((float(m.group(1)), re.split(r"\s{2,}", m.group(2))[0]))
    return rows


def resolve_symbol(requested: str, symbols: Sequence[Tuple[float, str]]) -> Tuple[str, Any]:
    """Map the name an agent typed to the profile's own full demangled name.

    Returns ("exact", name) | ("resolved", name) | ("ambiguous", [(pct, name), ...])
    | ("none", None). Order: exact full name; then one symbol whose core equals the
    request's core; then one symbol whose whitespace-free, namespace-free name contains
    the request's. More than one match at the first level that has any is ambiguous
    -- never guess between template instances (`<Q4K, 1>` vs `<Q4K, 2>` are different
    code)."""
    names = [name for _pct, name in symbols]
    if requested in names:
        return "exact", requested
    core = _symbol_core(requested)
    same_core = [(pct, name) for pct, name in symbols if _symbol_core(name) == core]
    if len(same_core) == 1:
        return "resolved", same_core[0][1]
    if len(same_core) > 1:
        return "ambiguous", same_core
    needle = re.sub(r"\s+", "", requested.replace(_ANON_NS, ""))
    contains = [(pct, name) for pct, name in symbols
                if needle and needle in re.sub(r"\s+", "", name.replace(_ANON_NS, ""))]
    if len(contains) == 1:
        return "resolved", contains[0][1]
    if contains:
        return "ambiguous", contains
    return "none", None


def _annotate_once(real: str, dso: str, symbol: str,
                   cache: "Optional[perf_cache.PerfCache]" = None
                   ) -> Tuple[int, str, str, List[str], list]:
    cmd = ["perf", "annotate", "--stdio", "--stdio-color", "never", "--force", "-i", real,
           "--dsos", dso, symbol]
    rc, stdout, stderr = _run_perf_cached(cmd, real, cache)
    lines = stdout.splitlines()
    pct_idx = [(i, float(m.group(1))) for i, ln in enumerate(lines)
               for m in [_RX_ANN_PCT.match(ln)] if m]
    return rc, stdout, stderr, lines, pct_idx


def symbol_annotate(profile_dirs: Sequence[str], profile: str, symbol: str, dso: str,
                    max_lines: int = ANNOTATE_DEFAULT_LINES,
                    cache: "Optional[perf_cache.PerfCache]" = None) -> str:
    if not symbol:
        raise ToolError("symbol must be non-empty")
    if not dso:
        raise ToolError("dso must be non-empty (see profile_top's Shared Object column)")
    notes: List[str] = []
    ml = _clamp(max_lines, 1, ANNOTATE_MAX_LINES, "max_lines", notes)
    real = resolve_profile(profile_dirs, profile)
    rc, stdout, stderr, lines, pct_idx = _annotate_once(real, dso, symbol, cache)
    if (_no_samples(stdout, stderr) or not pct_idx) and not (
            rc != 0 and not _no_samples(stdout, stderr) and stderr.strip()):
        # perf matches the symbol against the FULL demangled name and reports a filter
        # that matched nothing as "has no samples!" -- DS41 run 7's planner read a
        # 114K-sample profile as empty that way (DS41-C23). Resolve the typed name
        # against the DSO's own symbol list before concluding anything.
        kind, found = resolve_symbol(symbol, _dso_symbols(real, dso, cache))
        if kind == "ambiguous":
            out = [f"symbol {symbol!r} matches {len(found)} sampled symbols in dso {dso!r} "
                   f"({os.path.basename(real)}); pass one of these exactly:"]
            out += [f"  {pct:6.2f}%  {_cut(name, ANNOTATE_ROW_CHARS)}"
                    for pct, name in found[:RESOLVE_MAX_CANDIDATES]]
            if len(found) > RESOLVE_MAX_CANDIDATES:
                out.append(f"[truncated: {len(found) - RESOLVE_MAX_CANDIDATES} more]")
            return "\n".join(out)
        if kind == "resolved":
            notes.append(f"resolved {symbol!r} -> {found!r} (the profile's full name)")
            symbol = found
            rc, stdout, stderr, lines, pct_idx = _annotate_once(real, dso, symbol, cache)
    if _no_samples(stdout, stderr) or not pct_idx:
        if rc != 0 and not _no_samples(stdout, stderr) and stderr.strip():
            return f"perf annotate failed (exit {rc}): {_cut(stderr.strip(), 400)}"
        return (f"no samples for symbol {symbol!r} in dso {dso!r} ({os.path.basename(real)}); "
                f"no sampled symbol of that dso matches it either -- list them with "
                f"profile_top(profile, dso=...)")
    headers = [ln for ln in lines if "Percent |" in ln or "Source code & Disassembly" in ln]
    hot = sorted(pct_idx, key=lambda t: (-t[1], t[0]))
    keep = {i for i, p in hot[:ml] if p > 0}
    if not keep:
        keep = {i for i, _ in hot[:ml]}
    # spend leftover budget on +-2 neighbours of the hottest lines (loop context)
    budget = ml - len(keep)
    for i, _ in hot:
        if budget <= 0:
            break
        if i not in keep:
            continue
        for j in (i - 1, i + 1, i - 2, i + 2):
            if budget <= 0:
                break
            if 0 <= j < len(lines) and j not in keep and lines[j].strip(" :"):
                keep.add(j)
                budget -= 1
    total_pct_lines = len(pct_idx)
    kept_pct = sum(1 for i, _ in pct_idx if i in keep)
    out = [f"perf annotate {symbol} [{dso}] in {os.path.basename(real)}"] + notes
    out += [_cut(h.strip(), ANNOTATE_ROW_CHARS) for h in headers[:2]]
    prev = None
    for i in sorted(keep):
        if prev is not None and i != prev + 1:
            out.append("     ...")
        out.append(_cut(lines[i].rstrip(), ANNOTATE_ROW_CHARS))
        prev = i
    if kept_pct < total_pct_lines:
        out.append(f"[truncated: kept {len(keep)} hottest/neighbour lines of {total_pct_lines} "
                   f"instruction lines (max_lines cap {ANNOTATE_MAX_LINES}); order preserved]")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------
def _safe(fn, *args, **kwargs) -> str:
    try:
        return fn(*args, **kwargs)
    except ToolError as e:
        return f"ERROR: {e}"
    except Exception as e:  # never kill the server over one bad call
        return f"ERROR: {type(e).__name__}: {e}"


def build_server(root: Optional[str] = None, profile_dirs: Sequence[str] = (),
                 perf_cache_dir: Optional[str] = None):
    del root  # HS-4-P6: source exploration moved to the orchestrator MCP server.
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        from fastmcp import FastMCP  # type: ignore[no-redef]
    pdirs = [_real(p) for p in profile_dirs]
    # DS41-C20d: one PerfCache for the server's lifetime, so a repeat profile_top /
    # symbol_annotate call -- including the resolve helper's own perf report call --
    # never re-shells to perf for a (profile, dso, sort/symbol) it already has.
    pcache = perf_cache.PerfCache(cache_root=perf_cache_dir)
    try:
        server = FastMCP("ak-actor-tools", log_level="WARNING")
    except TypeError:
        server = FastMCP("ak-actor-tools")

    @server.tool()
    def profile_top(profile: Optional[str] = None, limit: int = PROFILE_DEFAULT_LIMIT,
                    dso: Optional[str] = None) -> str:
        """Top rows of a perf profile (perf report --sort dso,symbol, --no-children, >=0.3%).
        limit capped at 80. With no profile, lists the available perf .data files."""
        return _safe(globals()["profile_top"], pdirs, profile, limit, dso, pcache)

    @server.tool()
    def symbol_annotate(profile: str, symbol: str, dso: str,
                        max_lines: int = ANNOTATE_DEFAULT_LINES) -> str:
        """perf annotate one symbol; keeps only the hottest max_lines lines (cap 200) in
        source/asm order. A short or partial name (no return type, no argument list, no
        `(anonymous namespace)::`) is resolved against the dso's sampled symbols; an
        ambiguous one returns the candidates to choose from."""
        return _safe(globals()["symbol_annotate"], pdirs, profile, symbol, dso, max_lines, pcache)

    return server


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=None, help="optional workspace path (kept for CLI compat)")
    ap.add_argument("--profiles", action="append", default=[],
                    help="directory of perf .data files (repeatable)")
    ap.add_argument("--perf-cache-dir", default=None,
                    help="override the perf report/annotate cache location (DS41-C20d); "
                         "default is a .actor_tools_perf_cache/ dir beside each profile")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.root is not None and not os.path.isdir(args.root):
        print(f"actor_tools_mcp: --root {args.root!r} is not a directory", file=sys.stderr)
        return 2
    try:
        server = build_server(args.root, args.profiles, perf_cache_dir=args.perf_cache_dir)
    except ImportError as e:
        print(f"actor_tools_mcp: MCP SDK not importable in {sys.executable}: {e}",
              file=sys.stderr)
        return 3
    server.run()  # stdio transport
    return 0


if __name__ == "__main__":
    sys.exit(main())
