"""AK-EVAL-KEEPTIME: pure hotspot-overlap gate for per-keep reprofiling.

A keep's reprofile re-derives where runtime goes on the new champion binary.
When a kept source diff is cleanly parseable, touches no shared headers or
build files, and misses every profiled hotspot symbol and hotspot source path,
the retained profile observation still describes where the time goes and the
reprofile is skipped with structured reason ``disjoint_hotspot``.

Conservative (fail-open to full reprofile) by construction whenever:
  * no observed hotspot inventory exists (empty or all-unknown symbols),
  * the diff is empty, binary, or not a parseable unified diff,
  * the source commit did not advance (e.g. a runtime-recipe keep),
  * any changed path is a shared header/include/build file,
  * any changed path overlaps a hotspot's recorded source file path, or
  * any changed identifier in hunk headers or added/removed lines overlaps
    a profiled hotspot symbol (or its enclosing C++ class / functor policy).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import re
import subprocess
from typing import Any, Callable, Iterable, Mapping

REASON_CODE = "disjoint_hotspot"

#: Shared header/include suffixes whose edits can alter inlined/templated hotspot
#: kernels without naming the hotspot symbol in the diff hunk.
SHARED_HEADER_SUFFIXES = frozenset({
    ".h", ".hpp", ".hh", ".hxx", ".cuh", ".inl", ".inc", ".def", ".tcc",
})

#: Build configuration filenames and suffixes that can change flags/codegen globally.
BUILD_FILE_NAMES = frozenset({
    "cmakelists.txt", "makefile", "gnumakefile", "meson.build", "build.ninja",
})
BUILD_FILE_SUFFIXES = frozenset({".cmake", ".mk", ".mak"})

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@(.*)$")
_CLONE_SUFFIX_RE = re.compile(r"\s*\[clone[^\]]*\]\s*$")
_DOT_SUFFIX_RE = re.compile(
    r"(?:\.(?:cold|kd|part|isra|constprop|lto_priv)(?:\.[0-9]+)*)+$"
)
_BINARY_MARKERS = ("Binary files ", "GIT binary patch")

#: C/C++/CUDA/HIP keywords, primitive types, and perf metadata tokens that must
#: never act as hotspot symbol identifiers.
_CPP_KEYWORDS = frozenset({
    "void", "auto", "bool", "char", "short", "int", "long", "float", "double",
    "signed", "unsigned", "const", "volatile", "static", "inline", "extern",
    "struct", "class", "enum", "union", "typename", "template", "namespace",
    "anonymous", "virtual", "override", "final", "noexcept", "constexpr",
    "restrict", "__restrict", "__restrict__", "__global__", "__device__",
    "__host__", "__vector", "clone", "isra", "constprop", "cold", "part",
    "unknown", "operator", "std", "size_t", "int8_t", "int16_t", "int32_t",
    "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "ptrdiff_t",
    "uintptr_t", "ggml_type", "ggml_tensor", "ggml_compute_params", "DataInfo",
})

#: Substrings identifying template functor/policy types (e.g. DequantizerQ4K_AVX2)
#: whose code runs inlined inside templated kernel hotspots.
_POLICY_HINTS = ("Dequant", "Quant", "Helper", "Kernel", "BLAS", "Mat")


@dataclass(frozen=True)
class GateDecision:
    """Structured outcome of the hotspot-overlap reprofile gate."""

    skip: bool
    reason_code: str
    detail: str
    changed_paths: tuple[str, ...] = ()
    matched_symbols: tuple[str, ...] = ()
    matched_files: tuple[str, ...] = ()
    hotspot_symbol_count: int = 0


def _normalize_path(raw: str) -> str | None:
    text = raw.strip().strip('"')
    if not text or text == "/dev/null":
        return None
    if text.startswith(("a/", "b/")):
        text = text[2:]
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text or None


def parse_diff_paths(diff_text: str) -> list[str]:
    """Extract unique normalized POSIX paths touched by a unified git diff."""
    paths: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        norm = _normalize_path(raw)
        if norm and norm not in seen:
            seen.add(norm)
            paths.append(norm)

    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                _add(parts[2])
                _add(parts[3])
        elif line.startswith(("--- ", "+++ ")):
            token = line[4:].split("\t", 1)[0]
            _add(token)
        elif line.startswith(("rename from ", "rename to ")):
            _add(line.split(" ", 2)[2])
    return paths


def is_shared_or_build_path(path: str) -> bool:
    """True when a path is a shared header/include or build-config file."""
    norm = _normalize_path(path)
    if not norm:
        return True
    p = PurePosixPath(norm)
    name_low = p.name.lower()
    suffix_low = p.suffix.lower()
    return (
        suffix_low in SHARED_HEADER_SUFFIXES
        or suffix_low in BUILD_FILE_SUFFIXES
        or name_low in BUILD_FILE_NAMES
    )


def is_parseable_unified_diff(diff_text: str) -> bool:
    """True only for a non-empty, non-binary unified diff with paths, hunks, and edits."""
    if not isinstance(diff_text, str) or not diff_text.strip():
        return False
    has_hunk = False
    has_edit = False
    for line in diff_text.splitlines():
        if line.startswith(_BINARY_MARKERS):
            return False
        if _HUNK_RE.match(line):
            has_hunk = True
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            has_edit = True
    return has_hunk and has_edit and bool(parse_diff_paths(diff_text))


def changed_identifiers(diff_text: str) -> set[str]:
    """Identifiers in hunk headers and added/removed lines of a unified diff."""
    found: set[str] = set()
    for line in (diff_text or "").splitlines():
        if line.startswith(("+++", "---")):
            continue
        m = _HUNK_RE.match(line)
        if m:
            found.update(_IDENT.findall(m.group(1)))
        elif line.startswith(("+", "-")):
            found.update(_IDENT.findall(line[1:]))
    return found - _CPP_KEYWORDS


def _strip_balanced(text: str, open_ch: str, close_ch: str) -> str:
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _strip_trailing_params(text: str) -> str:
    text = _CLONE_SUFFIX_RE.sub("", text).strip()
    if text.endswith(")"):
        depth = 0
        for idx in range(len(text) - 1, -1, -1):
            ch = text[idx]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    return text[:idx].strip()
    return text


def _raw_symbol_from_row(row: Any) -> str | None:
    if isinstance(row, Mapping):
        for key in ("symbol", "signature", "kernel", "name"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return val
        return None
    if isinstance(row, str):
        return row
    for attr in ("symbol", "signature", "kernel", "name"):
        val = getattr(row, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _clean_symbol_body(row: Any) -> str | None:
    raw = _raw_symbol_from_row(row)
    if not raw:
        return None
    text = raw.strip()
    if not text or text == "[unknown]":
        return None
    # Strip optional "dso:symbol" prefix (never split C++ "::" or return types).
    if isinstance(row, str):
        head, sep, rest = text.partition(":")
        if sep and not rest.startswith(":") and " " not in head and "(" not in head:
            text = rest.strip()
    text = _strip_trailing_params(text)
    text = _DOT_SUFFIX_RE.sub("", text).strip()
    return text.replace("(anonymous namespace)::", "") or None


def hotspot_name(row: Any) -> str | None:
    """Primary C/C++/HIP symbol identifier from a hotspot row, Hotspot, or string.

    Handles ``dso:sym``, ``[clone .isra.0]``, ``.cold``, C++ return types,
    ``(anonymous namespace)::``, templates ``<...>``, and parameter lists ``(...)``.
    """
    clean = _clean_symbol_body(row)
    if not clean:
        return None
    no_tmpl = _strip_balanced(clean, "<", ">")
    parts = [p.strip() for p in no_tmpl.split("::") if p.strip()]
    if not parts:
        return None
    tokens = [tok for tok in _IDENT.findall(parts[-1]) if tok not in _CPP_KEYWORDS]
    return tokens[-1] if tokens else None


def hotspot_symbols(row: Any) -> set[str]:
    """All hotspot-associated symbol identifiers (primary name + enclosing C++
    class scope + templated functor/policy types)."""
    clean = _clean_symbol_body(row)
    if not clean:
        return set()
    found: set[str] = set()
    for match in re.finditer(r"<([^<>]+)>", clean):
        for tok in _IDENT.findall(match.group(1)):
            if tok not in _CPP_KEYWORDS and not tok.startswith("block_"):
                if any(hint in tok for hint in _POLICY_HINTS):
                    found.add(tok)
    no_tmpl = _strip_balanced(clean, "<", ">")
    parts = [p.strip() for p in no_tmpl.split("::") if p.strip()]
    for seg in parts:
        tokens = [tok for tok in _IDENT.findall(seg) if tok not in _CPP_KEYWORDS]
        if tokens:
            # Last token drops leading return types (e.g. "void" before class/fn name).
            found.add(tokens[-1])
    return found


def hotspot_files(row: Any) -> set[str]:
    """Normalized source file paths declared on a hotspot row, if any."""
    found: set[str] = set()
    values: list[Any] = []
    if isinstance(row, Mapping):
        for key in ("file", "path", "source_file", "src"):
            if key in row:
                values.append(row[key])
        extra = row.get("files")
        if isinstance(extra, (list, tuple, set)):
            values.extend(extra)
    elif not isinstance(row, str):
        for attr in ("file", "path", "source_file", "src"):
            val = getattr(row, attr, None)
            if val is not None:
                values.append(val)
    for val in values:
        if isinstance(val, str):
            norm = _normalize_path(val)
            if norm:
                found.add(norm)
    return found


def _paths_overlap(changed_paths: Iterable[str], hs_files: Iterable[str]) -> list[str]:
    matched: list[str] = []
    hs_list = list(hs_files)
    for cp in changed_paths:
        for hf in hs_list:
            if cp == hf or cp.endswith("/" + hf) or hf.endswith("/" + cp):
                matched.append(cp)
                break
    return sorted(set(matched))


def evaluate(
    diff_text: str,
    hotspots: Iterable[Any] | None,
    *,
    prior_commit: str | None = None,
    keep_head: str | None = None,
) -> GateDecision:
    """Evaluate whether per-keep reprofile may safely be skipped."""
    if prior_commit and keep_head and prior_commit == keep_head:
        return GateDecision(
            skip=False,
            reason_code="same_commit_reprofile",
            detail="source commit unchanged (e.g. runtime-recipe keep); reprofile required",
        )
    hs_syms: set[str] = set()
    hs_files: set[str] = set()
    for row in hotspots or ():
        hs_syms.update(hotspot_symbols(row))
        hs_files.update(hotspot_files(row))
    if not hs_syms and not hs_files:
        return GateDecision(
            skip=False,
            reason_code="empty_hotspot_inventory",
            detail="no retained hotspot symbols or files available; reprofile required",
        )
    if not is_parseable_unified_diff(diff_text):
        return GateDecision(
            skip=False,
            reason_code="unparseable_or_empty_diff",
            detail="keep diff missing, binary, or not a valid unified diff; reprofile required",
            hotspot_symbol_count=len(hs_syms),
        )
    changed_paths = tuple(parse_diff_paths(diff_text))
    shared_paths = [p for p in changed_paths if is_shared_or_build_path(p)]
    if shared_paths:
        return GateDecision(
            skip=False,
            reason_code="shared_header_or_build_change",
            detail=(
                f"keep diff touches shared header/build path(s) "
                f"{', '.join(shared_paths[:3])}; reprofile required"
            ),
            changed_paths=changed_paths,
            matched_files=tuple(shared_paths),
            hotspot_symbol_count=len(hs_syms),
        )
    file_overlap = _paths_overlap(changed_paths, hs_files)
    if file_overlap:
        return GateDecision(
            skip=False,
            reason_code="hotspot_file_overlap",
            detail=(
                f"keep diff touches hotspot source path(s) "
                f"{', '.join(file_overlap[:3])}; reprofile required"
            ),
            changed_paths=changed_paths,
            matched_files=tuple(file_overlap),
            hotspot_symbol_count=len(hs_syms),
        )
    changed_syms = changed_identifiers(diff_text)
    if not changed_syms:
        return GateDecision(
            skip=False,
            reason_code="no_changed_identifiers",
            detail="keep diff yielded no parseable identifiers; reprofile required",
            changed_paths=changed_paths,
            hotspot_symbol_count=len(hs_syms),
        )
    sym_overlap = sorted(hs_syms & changed_syms)
    if sym_overlap:
        return GateDecision(
            skip=False,
            reason_code="hotspot_symbol_overlap",
            detail=(
                f"keep diff overlaps hotspot symbol(s) "
                f"{', '.join(sym_overlap[:4])}; reprofile required"
            ),
            changed_paths=changed_paths,
            matched_symbols=tuple(sym_overlap),
            hotspot_symbol_count=len(hs_syms),
        )
    return GateDecision(
        skip=True,
        reason_code=REASON_CODE,
        detail=(
            f"{REASON_CODE}: kept diff ({len(changed_paths)} path(s), "
            f"{len(changed_syms)} changed identifiers) misses all "
            f"{len(hs_syms)} profiled hotspot symbols; retained observation reused"
        ),
        changed_paths=changed_paths,
        hotspot_symbol_count=len(hs_syms),
    )


def skip_reason(
    diff_text: str,
    hotspots: Iterable[Any] | None,
    *,
    prior_commit: str | None = None,
    keep_head: str | None = None,
) -> str | None:
    """None -> execute full reprofile. String -> logged reason to reuse retained profile."""
    decision = evaluate(
        diff_text, hotspots, prior_commit=prior_commit, keep_head=keep_head
    )
    return decision.detail if decision.skip else None


def safe_keep_diff(
    git_fn: Callable[..., str],
    worktree: Any,
    head: str | None,
    *,
    prior_commit: str | None = None,
) -> str:
    """Fetch ``head^..head`` unified diff, failing open to ``""`` on any git/OS error
    or when ``prior_commit == head`` (e.g. runtime-recipe keeps)."""
    if not worktree or not head or (prior_commit and prior_commit == head):
        return ""
    try:
        return git_fn(worktree, "diff", f"{head}^", head) or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def record_skip(
    *,
    observation: dict[str, Any] | None,
    keep_timer: Any,
    stage: str,
    head: str | None,
    reason: str,
) -> None:
    """Record a hotspot-disjoint reprofile skip on observation and KeepTimer."""
    if observation is not None:
        observation["reprofile_skipped"] = {
            "keep_head": head,
            "reason": REASON_CODE,
            "detail": reason,
        }
    if keep_timer is not None and keep_timer[0] is not None:
        keep_timer[0].skip(
            stage,
            reason,
            commit=head,
            reprofile_skipped=True,
            reason_code=REASON_CODE,
        )


def maybe_skip_reprofile(
    *,
    git_fn: Callable[..., str],
    worktree: Any,
    head: str | None,
    hotspots: Iterable[Any] | None,
    observation: dict[str, Any] | None,
    keep_timer: Any,
    stage: str,
    skip_fn: Callable[..., str | None] = skip_reason,
) -> str | None:
    """Check hotspot overlap for ``head^..head`` and record skip when disjoint."""
    prior_commit = observation.get("anchor_commit") if observation is not None else None
    diff = (
        safe_keep_diff(git_fn, worktree, head, prior_commit=prior_commit)
        if head and hotspots
        else ""
    )
    reason = skip_fn(diff, hotspots)
    if reason is not None:
        record_skip(
            observation=observation,
            keep_timer=keep_timer,
            stage=stage,
            head=head,
            reason=reason,
        )
    return reason


__all__ = [
    "BUILD_FILE_NAMES",
    "BUILD_FILE_SUFFIXES",
    "GateDecision",
    "REASON_CODE",
    "SHARED_HEADER_SUFFIXES",
    "changed_identifiers",
    "evaluate",
    "hotspot_files",
    "hotspot_name",
    "hotspot_symbols",
    "is_parseable_unified_diff",
    "is_shared_or_build_path",
    "maybe_skip_reprofile",
    "parse_diff_paths",
    "record_skip",
    "safe_keep_diff",
    "skip_reason",
]
