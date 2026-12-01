#!/usr/bin/env python3
"""Zero-LLM CI hygiene linter enforcing top 5 recurring AGENTS.md & INCIDENT_LOG.md fixes.

Converts recurring post-incident review prose into deterministic static checks
with violation-site diagnostics, incident provenance, and exact remediation
(Inverse Trust Pyramid / prose-to-lint conversion, intake-3109):

  HYG001  broad-process-pattern-kill
          INC-20260731-broad-process-pattern-kills,
          INC-20261109-autopilot-refresh-process-faults
          Flags `pkill`, `killall`, and name-pattern `pgrep` in shell/Python
          (PID-scoped selectors `-P/-s/-g/-t/-F` without pattern operands pass).

  HYG002  stale-llama-build-bin-or-ldd-proof
          INC-20260731-ggml-linkage-silent-cpu-fallback,
          INC-20261024-false-completions-rc126-and-wrong-binary
          Flags hardcoded pre-v10 in-tree `llama.cpp/build(-hip)?/bin`,
          `epyc-llama/build(-hip)?/bin`, and `ik_llama.cpp/build/bin` paths
          instead of `/mnt/raid0/llm/kernels/production/{cpu,gpu}`, and flags
          direct `ldd` on llama/HIP binaries outside linkage verifiers because
          `libggml-hip.so` is dlopened (making `ldd` blind to CPU fallback).

  HYG003  frozen-kernel-mutation-or-hook-bypass
          INC-20260706-iqk-missing-subsystem,
          INC-20260816-git-clean-shared-clone,
          INC-20260929-piped-gate-push
          Flags (a) destructive `git clean` without `-n`/`--dry-run`,
          (b) `git commit|push|merge|rebase --no-verify` (or `git commit -n`),
          (c) mutations/builds targeting frozen production kernel paths or
          `production-consolidated-*`/`production-speech-*` branches, and
          (d) verification gates or `git push` piped without `pipefail` or
          `PIPESTATUS`.

  HYG004  unsafe-sed-or-glob-rm
          INC-20261107-sed-empty-line-number,
          INC-20261004-glob-rm-deleted-receipt-evidence
          Flags (a) `sed -i` with an unchecked shell-variable line address
          (`${L}a`, `$Nd`) that edits every line if empty, and (b) recursive
          `rm -rf` with an unquoted wildcard glob (`*`, `?`, `[...]`).

  HYG005  ephemeral-tmp-or-quarantined-vidya-tag
          AGENTS.md 2026-11-29 Reset Directive (`vidya-belief-quarantine`),
          scripts/hooks/pre-commit.extras (2026-08-02 durability incident)
          Flags (a) standalone ephemeral OS temp paths in durable receipts,
          docs, and configs (`.json`, `.md`, `.yaml`, `.yml`; `/mnt/raid0/llm/`
          scratch paths are distinct), and (b) banned Vidya belief tags
          under `vidya-belief-quarantine` instead of direct commit SHA +
          artifact path provenance.

Suppress a single reviewed line with `# lint-ok: HYG00X` (or `<!-- lint-ok: HYG00X -->`
in Markdown, or `all`). Stdlib only.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ALL_RULES = ("HYG001", "HYG002", "HYG003", "HYG004", "HYG005")
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".worktrees",
    ".pytest_cache",
}
DURABLE_SUFFIXES = {".json", ".md", ".yaml", ".yml"}

RULE_SPECS: dict[str, dict[str, object]] = {
    "HYG001": {
        "name": "broad-process-pattern-kill",
        "incidents": [
            "INC-20260731-broad-process-pattern-kills",
            "INC-20261109-autopilot-refresh-process-faults",
        ],
        "agents_md_ref": "AGENTS.md § Process Management",
        "summary": "Disallow pkill/killall and name-pattern pgrep on shared host.",
    },
    "HYG002": {
        "name": "stale-llama-build-bin-or-ldd-proof",
        "incidents": [
            "INC-20260731-ggml-linkage-silent-cpu-fallback",
            "INC-20261024-false-completions-rc126-and-wrong-binary",
        ],
        "agents_md_ref": "AGENTS.md § Repository Map & § Debugging",
        "summary": "Disallow stale in-tree llama.cpp/build/bin paths and ldd-only HIP linkage checks.",
    },
    "HYG003": {
        "name": "frozen-kernel-mutation-or-hook-bypass",
        "incidents": [
            "INC-20260706-iqk-missing-subsystem",
            "INC-20260816-git-clean-shared-clone",
            "INC-20260929-piped-gate-push",
        ],
        "agents_md_ref": "AGENTS.md § Experimental Kernel Workflow & Production-Kernel Immutability",
        "summary": "Disallow git clean, --no-verify, frozen kernel mutations, and unguarded piped gates.",
    },
    "HYG004": {
        "name": "unsafe-sed-or-glob-rm",
        "incidents": [
            "INC-20261107-sed-empty-line-number",
            "INC-20261004-glob-rm-deleted-receipt-evidence",
        ],
        "agents_md_ref": "INCIDENT_LOG.md § INC-20261107 & § INC-20261004",
        "summary": "Disallow unchecked variable line addresses in sed -i and wildcard globs in rm -rf.",
    },
    "HYG005": {
        "name": "ephemeral-tmp-or-quarantined-vidya-tag",
        "incidents": [
            "AGENTS-20261129-vidya-belief-quarantine",
            "INC-20261004-glob-rm-deleted-receipt-evidence",
        ],
        "agents_md_ref": "AGENTS.md § 2026-11-29 Reset Directive & pre-commit durability",
        "summary": "Disallow standalone ephemeral OS temp paths in durable artifacts and quarantined Vidya belief tags.",
    },
}

_SHELL_PREFIX_KEYWORDS = {
    "if",
    "elif",
    "then",
    "else",
    "do",
    "while",
    "until",
    "!",
    "time",
    "exec",
    "sudo",
    "env",
    "nohup",
}
_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ENV_FLAG_WITH_ARG = {"-u", "-C", "--unset", "--chdir"}
_SUDO_FLAG_WITH_ARG = {"-u", "-g", "-p", "-h", "-C", "-T"}

# HYG001
_PID_SCOPED_FLAGS = {
    "-P",
    "-s",
    "-g",
    "-t",
    "-F",
    "--parent",
    "--session",
    "--pgroup",
    "--terminal",
    "--pidfile",
}
_PGREP_ARG_FLAGS = {
    "-u",
    "-U",
    "-G",
    "-d",
    "-O",
    "--euid",
    "--uid",
    "--group",
    "--delimiter",
    "--older",
    "--ns",
    "--nslist",
    "--signal",
}
_SIGNAL_NAME_RE = re.compile(
    r"^-(?:[0-9]+|SIG[A-Z0-9]+|HUP|INT|QUIT|KILL|TERM|USR1|USR2|STOP|CONT)$"
)

# HYG002
_DEPRECATED_LLAMA_BIN_RE = re.compile(
    r"(?:/mnt/raid0/llm|(?<![A-Za-z0-9_./-])repos)/"
    r"(?:(?:llama|ik_llama)\.cpp|epyc-llama)/build(?:-hip)?/bin(?:/[A-Za-z0-9._-]+)?\b"
)
_LDD_TARGET_RE = re.compile(
    r"(?:llama-(?:server|bench|cli|perplexity|batched-bench|quantize|speculative|mtmd|run)"
    r"|whisper-(?:server|cli)|qwentts|build-hip|kernels/production/gpu|libggml-hip)"
)
_LDD_HIP_GREP_RE = re.compile(
    r"\b(?:libggml-hip|ggml-hip|amdhip|libamdhip|rocm|hip)\b",
    re.IGNORECASE,
)
_GREP_TOOLS = {"grep", "egrep", "fgrep", "rg", "awk", "gawk", "mawk", "sed"}
_LINKAGE_VERIFIER_BASENAMES = {"verify_ggml_linkage.sh", "verify_build_linkage.sh"}

# HYG003
_PROTECTED_KERNEL_PATH_RE = re.compile(
    r"/mnt/raid0/llm/(?:kernels/(?:production(?:/|$|[\s'\"])|builds/[^/\s'\"]*-ffc1bac82)"
    r"|llama\.cpp/build(?:-hip)?(?:/|$|[\s'\"]))"
)
_FROZEN_TREE_RE = re.compile(r"/mnt/raid0/llm/(?:llama|whisper|qwentts)\.cpp(?:/|$)")
_FROZEN_BRANCH_RE = re.compile(r"production-(?:consolidated|speech)-")
_FS_MUTATORS = {
    "rm",
    "mv",
    "cp",
    "ln",
    "chmod",
    "chown",
    "chgrp",
    "install",
    "rsync",
    "tee",
    "touch",
    "mkdir",
    "rmdir",
    "truncate",
    "unlink",
    "shred",
    "dd",
}
_GIT_MUTATORS = {"commit", "push", "rebase", "reset", "merge", "cherry-pick"}
_GIT_NO_VERIFY_CMDS = {"commit", "push", "merge", "rebase"}
_REDIRECT_PROTECTED_RE = re.compile(
    r">>?\s*['\"]?(/mnt/raid0/llm/(?:kernels/|llama\.cpp/build)[^\s'\";&|)]*)"
)
_GATE_PUSH_RE = re.compile(
    r"(?:index_state\.py\b[^\n]*--check|serialized_push\.py\b"
    r"|verify_(?:llama_cpp|kernel_store|speech_kernels|ggml_linkage)\.sh\b"
    r"|(?:^|[\s/])git(?:\s+-C\s+\S+|\s+-c\s+\S+)*\s+push\b)"
)

# HYG004
_SED_UNCHECKED_ADDR_RE = re.compile(
    r"^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))[aicd](?:$|\s|\\)"
)
_GLOB_CHARS_RE = re.compile(r"(?<!\\)[*?]|(?<!\\)\[[^\]]+\]")

# HYG005 (built without literal banned substrings inside source patterns)
_EPHEMERAL_TMP_CANDIDATE_RE = re.compile(
    r"([A-Za-z0-9_.:/-]*)/t" + r"mp/([^\s'\"`)\]}]*)?"
)
_QUARANTINED_BELIEF_TAG_RE = re.compile(
    r"\[(?:no-)?" + r"belief:\s*[^\]\n]+\]"
)

_PROSE_OUTPUT_CMDS = {"echo", "printf"}
_QUERY_CMDS = {"command", "which", "type", "hash", "alias", "basename", "dirname"}


@dataclass
class Finding:
    """Structured diagnostic emitted by hygiene_prose_to_lint."""

    file: str
    line: int
    rule: str
    name: str
    incidents: list[str]
    agents_md_ref: str
    message: str
    snippet: str
    fix: str
    severity: str = "error"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def format_human(self) -> str:
        inc = ", ".join(self.incidents)
        return (
            f"{self.file}:{self.line}: [{self.rule}] {self.name} ({inc}): {self.message}\n"
            f"    ref:  {self.agents_md_ref}\n"
            f"    code: {self.snippet}\n"
            f"    fix:  {self.fix}"
        )


def _line_suppressed(lines: list[str], start_line: int, end_line: int, rule: str) -> bool:
    lo = max(1, start_line)
    hi = min(len(lines), max(end_line, start_line))
    for ln in range(lo, hi + 1):
        txt = lines[ln - 1]
        m = re.search(r"(?:#|<!--)\s*lint-ok:\s*([A-Za-z0-9_,\s-]+)", txt)
        if not m:
            continue
        tags = {t.strip().upper() for t in re.split(r"[,\s]+", m.group(1)) if t.strip()}
        if "ALL" in tags or rule.upper() in tags:
            return True
    return False


def iter_shell_segments(text: str) -> list[tuple[str, str, int, int]]:
    """Tokenize shell text into (sep_after, segment, start_line, end_line)."""
    n, i, line = len(text), 0, 1
    quote: str | None = None
    param_depth = 0
    buf: list[str] = []
    seg_start = 1
    seg_end = 1
    pending_heredocs: list[tuple[str, bool]] = []
    out: list[tuple[str, str, int, int]] = []

    def flush(op: str) -> None:
        s = "".join(buf).strip()
        if s:
            out.append((op, s, seg_start, seg_end))
        buf.clear()

    while i < n:
        c = text[i]
        if c == "\n":
            if quote is not None:
                buf.append(c)
                line += 1
                seg_end = line
                i += 1
                continue
            flush(";")
            line += 1
            i += 1
            while pending_heredocs:
                delim, strip_tabs = pending_heredocs.pop(0)
                while i < n:
                    j = text.find("\n", i)
                    j = n if j < 0 else j
                    body = text[i:j]
                    i = min(j + 1, n)
                    line += 1
                    candidate = body.lstrip("\t") if strip_tabs else body
                    if candidate == delim:
                        break
            continue

        if not buf:
            if c in " \t":
                i += 1
                continue
            seg_start = line
            seg_end = line

        if c == "\\" and quote != "'":
            if i + 1 < n and text[i + 1] == "\n":
                line += 1
                buf.append(" ")
                i += 2
                continue
            buf.append(text[i : i + 2])
            seg_end = line
            i += 2
            continue

        if quote is not None:
            buf.append(c)
            seg_end = line
            if c == quote:
                quote = None
            i += 1
            continue

        if c in ("'", '"'):
            quote = c
            buf.append(c)
            seg_end = line
            i += 1
            continue

        if c == "#" and (not buf or buf[-1] in " \t\n;&|()"):
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue

        if c == "<" and text.startswith("<<", i) and not text.startswith("<<<", i):
            m = re.match(
                r"<<(-?)\s*(?:(['\"])([A-Za-z0-9_.-]+)\2|\\?([A-Za-z0-9_.-]+))",
                text[i:],
            )
            if m:
                strip_tabs = m.group(1) == "-"
                delim = m.group(3) or m.group(4)
                pending_heredocs.append((delim, strip_tabs))
                buf.append(m.group(0))
                seg_end = line
                i += len(m.group(0))
                continue

        if c == "|":
            if text.startswith("||", i):
                flush("||")
                i += 2
                continue
            i += 2 if text.startswith("|&", i) else 1
            flush("|")
            continue

        if c == "&" and text.startswith("&&", i):
            flush(";")
            i += 2
            continue

        if c == "$" and i + 1 < n and text[i + 1] == "{":
            param_depth += 1
            buf.append("${")
            seg_end = line
            i += 2
            continue

        if param_depth > 0:
            if c == "{":
                param_depth += 1
            elif c == "}":
                param_depth -= 1
            buf.append(c)
            seg_end = line
            i += 1
            continue

        if c in ";(){}":
            flush(";")
            i += 1
            continue

        buf.append(c)
        if c not in " \t":
            seg_end = line
        i += 1

    flush(";")
    return out


def _shlex_words(seg: str) -> list[str]:
    try:
        return shlex.split(seg, comments=False, posix=True)
    except ValueError:
        return seg.split()


def _split_raw_shell_tokens(seg: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i, n = 0, len(seg)
    while i < n:
        c = seg[i]
        if quote is not None:
            buf.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                buf.append(seg[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(seg[i + 1])
            i += 2
            continue
        if c in ("'", '"'):
            quote = c
            buf.append(c)
            i += 1
            continue
        if c in " \t\n":
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            i += 1
            continue
        buf.append(c)
        i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens


def _strip_shell_prefixes(words: list[str]) -> list[str]:
    ws = list(words)
    while ws:
        w = ws[0]
        if w in _SHELL_PREFIX_KEYWORDS or _ASSIGN_RE.match(w):
            ws.pop(0)
            if w == "sudo":
                while ws and ws[0].startswith("-"):
                    fl = ws.pop(0)
                    if fl in _SUDO_FLAG_WITH_ARG and ws:
                        ws.pop(0)
            elif w == "env":
                while ws and (ws[0].startswith("-") or _ASSIGN_RE.match(ws[0])):
                    fl = ws.pop(0)
                    if fl in _ENV_FLAG_WITH_ARG and ws:
                        ws.pop(0)
            continue
        if w == "command":
            if len(ws) > 1 and ws[1] in ("-v", "-V"):
                return ws
            ws.pop(0)
            if ws and ws[0] == "-p":
                ws.pop(0)
            continue
        if w == "timeout":
            ws.pop(0)
            while ws and ws[0].startswith("-"):
                fl = ws.pop(0)
                if fl in ("-k", "-s", "--kill-after", "--signal") and ws:
                    ws.pop(0)
            if ws:
                ws.pop(0)
            continue
        break
    return ws


def _check_pkill_argv(tool: str, args: list[str]) -> str | None:
    base = os.path.basename(tool)
    if base == "killall":
        return "killall targets processes by name across the shared host"
    if base not in ("pkill", "pgrep"):
        return None
    pid_scoped = False
    has_full = False
    operands: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            operands.extend(args[i + 1 :])
            break
        if a in _PID_SCOPED_FLAGS:
            pid_scoped = True
            i += 2
            continue
        if any(a.startswith(fl + "=") for fl in _PID_SCOPED_FLAGS if fl.startswith("--")):
            pid_scoped = True
            i += 1
            continue
        if re.match(r"^-[PsgtF][0-9A-Za-z_$/.-]+$", a):
            pid_scoped = True
            i += 1
            continue
        if a in _PGREP_ARG_FLAGS:
            i += 2
            continue
        if a in ("-f", "--full"):
            has_full = True
            i += 1
            continue
        if a.startswith("--"):
            i += 1
            continue
        if a.startswith("-") and len(a) > 1:
            if _SIGNAL_NAME_RE.match(a):
                i += 1
                continue
            cluster = a[1:]
            if "f" in cluster:
                has_full = True
            if any(ch in cluster for ch in "PsgtF"):
                pid_scoped = True
                if cluster[-1] in "PsgtF":
                    i += 2
                    continue
            if cluster[-1] in "uUGdO":
                i += 2
                continue
            i += 1
            continue
        operands.append(a)
        i += 1

    if pid_scoped and not operands and not has_full:
        return None
    if not operands and not has_full:
        return None
    return f"`{base}` invoked with a process name/argv pattern on shared host"


def _parse_git_subcommand(args: list[str]) -> tuple[str, list[str], list[str]]:
    c_dirs: list[str] = []
    i = 0
    while i < len(args) and args[i].startswith("-"):
        fl = args[i]
        if fl == "-C" and i + 1 < len(args):
            c_dirs.append(args[i + 1])
            i += 2
            continue
        if fl.startswith("-C") and len(fl) > 2:
            c_dirs.append(fl[2:])
            i += 1
            continue
        if fl in ("-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix") and i + 1 < len(args):
            i += 2
            continue
        i += 1
    if i >= len(args):
        return "", [], c_dirs
    return args[i], args[i + 1 :], c_dirs


def _check_git_hyg003(args: list[str]) -> tuple[str, str] | None:
    sub, rest, c_dirs = _parse_git_subcommand(args)
    if not sub:
        return None
    if sub == "clean":
        dry = any(
            a in ("-n", "--dry-run") or (a.startswith("-") and not a.startswith("--") and "n" in a[1:])
            for a in rest
        )
        if not dry:
            return (
                "`git clean` without `-n`/`--dry-run` destroys untracked operational state",
                "INC-20260816-git-clean-shared-clone",
            )
    if sub in _GIT_NO_VERIFY_CMDS:
        has_nv = "--no-verify" in rest or (sub == "commit" and "-n" in rest)
        if has_nv:
            return (
                f"`git {sub} --no-verify` bypasses pre-commit / pre-push safety hooks",
                "INC-20260816-git-clean-shared-clone",
            )
    is_mut = sub in _GIT_MUTATORS or (sub == "branch" and any(a in ("-f", "--force", "-M", "-D") for a in rest))
    if is_mut:
        frozen_branch = next((a for a in rest if _FROZEN_BRANCH_RE.search(a)), None)
        frozen_dir = next((d for d in c_dirs if _FROZEN_TREE_RE.search(d)), None)
        if frozen_branch or frozen_dir:
            target = frozen_branch or frozen_dir
            return (
                f"`git {sub}` mutates frozen production kernel tree/branch `{target}`",
                "INC-20260706-iqk-missing-subsystem",
            )
    return None


def _has_unquoted_shell_glob(raw_tok: str) -> bool:
    quote: str | None = None
    brace_depth = 0
    i, n = 0, len(raw_tok)
    unquoted: list[str] = []
    while i < n:
        c = raw_tok[i]
        if quote is not None:
            if c == "\\" and quote == '"' and i + 1 < n:
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c in ("'", '"'):
            quote = c
            i += 1
            continue
        if c == "$" and i + 1 < n and raw_tok[i + 1] == "{":
            brace_depth += 1
            i += 2
            continue
        if brace_depth > 0:
            if c == "{":
                brace_depth += 1
            elif c == "}":
                brace_depth -= 1
            i += 1
            continue
        unquoted.append(c)
        i += 1
    return bool(_GLOB_CHARS_RE.search("".join(unquoted)))


def _check_rm_rf_glob(args: list[str], raw_args: list[str] | None = None) -> str | None:
    has_r = False
    has_f = False
    operands: list[tuple[str, str]] = []
    after_dd = False
    raw_iter = raw_args if (raw_args is not None and len(raw_args) == len(args)) else args
    for a, raw_a in zip(args, raw_iter):
        if not after_dd and a == "--":
            after_dd = True
            continue
        if not after_dd and a.startswith("-") and len(a) > 1:
            if a == "--recursive":
                has_r = True
            elif a == "--force":
                has_f = True
            elif not a.startswith("--"):
                if "r" in a[1:] or "R" in a[1:]:
                    has_r = True
                if "f" in a[1:]:
                    has_f = True
            continue
        operands.append((a, raw_a))
    if not (has_r and has_f):
        return None
    for op, raw_op in operands:
        if raw_args is not None:
            if _has_unquoted_shell_glob(raw_op):
                return op
        else:
            stripped = re.sub(r"\$\{[^}]*\}", "", op)
            if _GLOB_CHARS_RE.search(stripped):
                return op
    return None


def _check_sed_unchecked_addr(args: list[str]) -> str | None:
    in_place = False
    scripts: list[str] = []
    i = 0
    expect_expr = False
    expect_file = False
    while i < len(args):
        a = args[i]
        if expect_expr:
            scripts.append(a)
            expect_expr = False
            i += 1
            continue
        if expect_file:
            expect_file = False
            i += 1
            continue
        if a == "--":
            if not scripts and i + 1 < len(args):
                scripts.append(args[i + 1])
            break
        if a == "--in-place" or a.startswith("--in-place=") or re.match(r"^-[A-Za-z]*i", a):
            in_place = True
            i += 1
            continue
        if a in ("-e", "--expression"):
            expect_expr = True
            i += 1
            continue
        if a in ("-f", "--file"):
            expect_file = True
            i += 1
            continue
        if a.startswith("-"):
            i += 1
            continue
        if not scripts:
            scripts.append(a)
        i += 1
    if not in_place:
        return None
    for sc in scripts:
        if _SED_UNCHECKED_ADDR_RE.search(sc.strip()):
            return sc
    return None


def _collect_nested_subshells(seg: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(seg)
    while i < n:
        idx = seg.find("$(", i)
        if idx < 0:
            break
        if seg.startswith("$((", idx):
            i = idx + 3
            continue
        depth = 1
        j = idx + 2
        q: str | None = None
        while j < n and depth > 0:
            ch = seg[j]
            if ch == "\\" and q != "'":
                j += 2
                continue
            if q is not None:
                if ch == q:
                    q = None
            elif ch in ("'", '"'):
                q = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if depth == 0:
            inner = seg[idx + 2 : j - 1].strip()
            if inner:
                out.append(inner)
        i = j
    return out


def _find_ephemeral_tmp_match(text: str) -> str | None:
    for m in _EPHEMERAL_TMP_CANDIDATE_RE.finditer(text):
        prefix = m.group(1)
        if prefix in ("", "file://"):
            return m.group(0)
    return None


def scan_shell_text(
    text: str,
    filepath: str = "<shell>",
    enabled_rules: set[str] | None = None,
) -> list[Finding]:
    """Scan shell source text for HYG001-HYG005 violations."""
    rules = set(ALL_RULES) if enabled_rules is None else set(enabled_rules)
    findings: list[Finding] = []
    lines = text.splitlines()
    segs = iter_shell_segments(text)
    basename = os.path.basename(filepath)
    pipefail = False

    def emit(
        rule: str,
        incidents: list[str],
        line: int,
        end_line: int,
        message: str,
        snippet: str,
        fix: str,
    ) -> None:
        if rule not in rules:
            return
        if _line_suppressed(lines, line, end_line, rule):
            return
        spec = RULE_SPECS[rule]
        findings.append(
            Finding(
                file=filepath,
                line=line,
                rule=rule,
                name=str(spec["name"]),
                incidents=incidents,
                agents_md_ref=str(spec["agents_md_ref"]),
                message=message,
                snippet=" ".join(snippet.split())[:180],
                fix=fix,
            )
        )

    def inspect_command(seg_text: str, start_line: int, end_line: int, check_subshells: bool = True) -> None:
        ws_raw = _strip_shell_prefixes(_shlex_words(seg_text))
        cmd = os.path.basename(ws_raw[0]) if ws_raw else ""
        args = ws_raw[1:] if ws_raw else []

        if "HYG001" in rules and cmd not in _PROSE_OUTPUT_CMDS and cmd not in _QUERY_CMDS:
            if cmd in ("pkill", "pgrep", "killall"):
                why = _check_pkill_argv(cmd, args)
                if why:
                    emit(
                        "HYG001",
                        list(RULE_SPECS["HYG001"]["incidents"]),  # type: ignore[arg-type]
                        start_line,
                        end_line,
                        why,
                        seg_text,
                        'Capture child PIDs at launch (pid=$!) and inspect/signal by PID only '
                        '(/proc/$pid or ps -p "$pid"; kill "$pid"), or use PID-scoped selectors '
                        "(-P/-s/-g/-t/-F with no name pattern).",
                    )

        if "HYG002" in rules and cmd not in _PROSE_OUTPUT_CMDS:
            m_dep = _DEPRECATED_LLAMA_BIN_RE.search(seg_text)
            if m_dep:
                emit(
                    "HYG002",
                    ["INC-20260731-ggml-linkage-silent-cpu-fallback", "INC-20261024-false-completions-rc126-and-wrong-binary"],
                    start_line,
                    end_line,
                    f"Hardcoded deprecated in-tree binary path `{m_dep.group(0)}` (v10 serves from kernel store)",
                    seg_text,
                    "Serve from `/mnt/raid0/llm/kernels/production/{cpu,gpu}/llama-*` or an explicit "
                    "`llama.cpp-experimental` / versioned `kernels/builds/<id>/bin` path, and prove "
                    "contents via `verify_ggml_linkage.sh` + SHA256SUMS.",
                )
            if basename not in _LINKAGE_VERIFIER_BASENAMES and cmd == "ldd":
                if _LDD_TARGET_RE.search(" ".join(args)):
                    emit(
                        "HYG002",
                        ["INC-20260731-ggml-linkage-silent-cpu-fallback"],
                        start_line,
                        end_line,
                        "Direct `ldd` on llama/HIP binary cannot prove GPU residency (`libggml-hip.so` is dlopened)",
                        seg_text,
                        "Set explicit `LD_LIBRARY_PATH` to the build's own lib dir, run "
                        "`scripts/utils/verify_ggml_linkage.sh <bin> <dir>`, and sample non-zero VRAM + "
                        "KFD process count during the run.",
                    )

        if "HYG003" in rules:
            m_red = _REDIRECT_PROTECTED_RE.search(seg_text)
            if m_red:
                emit(
                    "HYG003",
                    ["INC-20260706-iqk-missing-subsystem"],
                    start_line,
                    end_line,
                    f"Shell redirection writes to frozen production kernel path `{m_red.group(1)}`",
                    seg_text,
                    "Production kernels are FROZEN (v10). Build in `llama.cpp-experimental` and "
                    "promote via versioned kernel-store ratification.",
                )

        if "HYG003" in rules and cmd not in _PROSE_OUTPUT_CMDS:
            if cmd == "git":
                hit = _check_git_hyg003(args)
                if hit:
                    msg, inc = hit
                    emit(
                        "HYG003",
                        [inc],
                        start_line,
                        end_line,
                        msg,
                        seg_text,
                        "Never run `git clean` in shared clones/worktrees; never pass `--no-verify`; "
                        "branch into `llama.cpp-experimental` rather than mutating frozen production trees.",
                    )
            is_fs_mut = cmd in _FS_MUTATORS or (
                cmd == "sed" and any(a == "--in-place" or a.startswith("-i") for a in args)
            )
            if is_fs_mut:
                hit_p = next((a for a in args if _PROTECTED_KERNEL_PATH_RE.search(a)), None)
                if hit_p:
                    emit(
                        "HYG003",
                        ["INC-20260706-iqk-missing-subsystem"],
                        start_line,
                        end_line,
                        f"`{cmd}` mutates frozen production kernel path `{hit_p}`",
                        seg_text,
                        "Never modify `/mnt/raid0/llm/kernels/production/` or `/mnt/raid0/llm/llama.cpp/build*`; "
                        "build in `llama.cpp-experimental`.",
                    )
            if cmd in ("cmake", "make", "ninja"):
                hit_b = next(
                    (a for a in args if _PROTECTED_KERNEL_PATH_RE.search(a) or _FROZEN_TREE_RE.search(a)),
                    None,
                )
                if hit_b:
                    emit(
                        "HYG003",
                        ["INC-20260706-iqk-missing-subsystem"],
                        start_line,
                        end_line,
                        f"`{cmd}` builds inside frozen production tree `{hit_b}`",
                        seg_text,
                        "Pull fresh production tip into `llama.cpp-experimental` and build there.",
                    )

        if "HYG004" in rules:
            if cmd == "sed":
                bad_sc = _check_sed_unchecked_addr(args)
                if bad_sc:
                    emit(
                        "HYG004",
                        ["INC-20261107-sed-empty-line-number"],
                        start_line,
                        end_line,
                        f"`sed -i` uses unchecked variable line address `{bad_sc}` (edits every line if empty)",
                        seg_text,
                        'Fail-closed guard line variables (`"${L:?line empty}a ..."`) or use a Python '
                        "anchor script asserting exactly one match before editing.",
                    )
            if cmd == "rm":
                raw_ws = _strip_shell_prefixes(_split_raw_shell_tokens(seg_text))
                raw_args = raw_ws[1:] if len(raw_ws) == len(ws_raw) else None
                bad_glob = _check_rm_rf_glob(args, raw_args=raw_args)
                if bad_glob:
                    emit(
                        "HYG004",
                        ["INC-20261004-glob-rm-deleted-receipt-evidence"],
                        start_line,
                        end_line,
                        f"Recursive `rm -rf` with wildcard glob `{bad_glob}` risks deleting sibling evidence",
                        seg_text,
                        "Delete only explicit owned paths (never globs under `rm -rf`) or use "
                        "`scripts/safety/guarded_rm.sh`.",
                    )

        if check_subshells:
            for inner in _collect_nested_subshells(seg_text):
                for _op, sub_seg, _, _ in iter_shell_segments(inner):
                    inspect_command(sub_seg, start_line, end_line, check_subshells=False)

    i = 0
    while i < len(segs):
        j = i
        while j < len(segs) and segs[j][0] == "|":
            j += 1
        group = segs[i : j + 1]
        i = j + 1

        if len(group) == 1:
            ws0 = _strip_shell_prefixes(_shlex_words(group[0][1]))
            if ws0 and ws0[0] == "set":
                for k, w in enumerate(ws0):
                    if w == "pipefail" and k > 0:
                        if re.match(r"^-[A-Za-z]*o$", ws0[k - 1]):
                            pipefail = True
                        elif ws0[k - 1] == "+o":
                            pipefail = False

        for _op, seg_text, sl, el in group:
            inspect_command(seg_text, sl, el)

        if len(group) >= 2:
            pipe_text = " | ".join(g[1] for g in group)
            p_start = group[0][2]
            p_end = group[-1][3]

            if "HYG002" in rules and basename not in _LINKAGE_VERIFIER_BASENAMES:
                first_ws = _strip_shell_prefixes(_shlex_words(group[0][1]))
                if first_ws and os.path.basename(first_ws[0]) == "ldd":
                    later_hip = any(
                        (_strip_shell_prefixes(_shlex_words(g[1]))[:1]
                         and os.path.basename(_strip_shell_prefixes(_shlex_words(g[1]))[0]) in _GREP_TOOLS
                         and _LDD_HIP_GREP_RE.search(g[1]))
                        for g in group[1:]
                    )
                    if later_hip:
                        emit(
                            "HYG002",
                            ["INC-20260731-ggml-linkage-silent-cpu-fallback"],
                            p_start,
                            p_end,
                            "`ldd ... | grep hip/rocm` cannot prove HIP linkage (`libggml-hip.so` is dlopened)",
                            pipe_text,
                            "Use `scripts/utils/verify_ggml_linkage.sh <bin> <dir>` with explicit "
                            "`LD_LIBRARY_PATH`, plus in-run VRAM and KFD process count.",
                        )

            if "HYG003" in rules and not pipefail:
                next_uses_ps = i < len(segs) and "PIPESTATUS" in segs[i][1]
                if not next_uses_ps and "PIPESTATUS" not in pipe_text:
                    for g in group[:-1]:
                        g_ws = _strip_shell_prefixes(_shlex_words(g[1]))
                        g_cmd = os.path.basename(g_ws[0]) if g_ws else ""
                        if g_cmd in _PROSE_OUTPUT_CMDS:
                            continue
                        if _GATE_PUSH_RE.search(g[1]):
                            emit(
                                "HYG003",
                                ["INC-20260929-piped-gate-push"],
                                p_start,
                                p_end,
                                "Verification gate or push is piped without `set -o pipefail` or `PIPESTATUS`",
                                pipe_text,
                                "Enable `set -euo pipefail` at script top or check `${PIPESTATUS[0]}` "
                                "before acting on a piped gate/push.",
                            )
                            break

    if "HYG005" in rules:
        for ln, raw in enumerate(lines, 1):
            m_tag = _QUARANTINED_BELIEF_TAG_RE.search(raw)
            if m_tag:
                emit(
                    "HYG005",
                    ["AGENTS-20261129-vidya-belief-quarantine"],
                    ln,
                    ln,
                    f"Quarantined Vidya belief tag `{m_tag.group(0)}` (vidya-belief-quarantine active)",
                    raw,
                    "Record commit SHA + artifact path directly instead of `[belief: ...]`/`[no-belief: ...]` tags.",
                )

    return findings


def _collect_docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _collect_prose_string_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    ids.add(id(sub))
        elif isinstance(node, ast.Call):
            fn = _call_name(node)
            if fn in {
                "print",
                "emit",
                "Finding",
                "parser.add_argument",
                "ap.add_argument",
                "re.compile",
                "re.search",
                "re.match",
                "re.findall",
                "re.sub",
                "warnings.warn",
                "logging.info",
                "logging.warning",
                "logging.error",
                "logging.debug",
                "logger.info",
                "logger.warning",
                "logger.error",
                "logger.debug",
            }:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        ids.add(id(sub))
    return ids


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = [fn.attr]
        cur = fn.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _const_or_expr_list(node: ast.AST) -> list[str] | None:
    if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
        return None
    out: list[str] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        elif isinstance(elt, ast.Starred):
            out.append("<*expr>")
        else:
            try:
                out.append(f"<{ast.unparse(elt)}>")
            except Exception:
                out.append("<expr>")
    return out


def _string_from_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                parts.append("$VAR")
        return "".join(parts)
    return None


def scan_python_text(
    text: str,
    filepath: str = "<python>",
    enabled_rules: set[str] | None = None,
) -> list[Finding]:
    """Scan Python source text using AST analysis for HYG001-HYG005."""
    rules = set(ALL_RULES) if enabled_rules is None else set(enabled_rules)
    try:
        tree = ast.parse(text, filename=filepath)
    except SyntaxError:
        return []

    findings: list[Finding] = []
    lines = text.splitlines()
    docstrings = _collect_docstring_nodes(tree)
    prose_strs = _collect_prose_string_nodes(tree)

    def emit(rule: str, incidents: list[str], line: int, message: str, snippet: str, fix: str) -> None:
        if rule not in rules:
            return
        if _line_suppressed(lines, line, line, rule):
            return
        spec = RULE_SPECS[rule]
        findings.append(
            Finding(
                file=filepath,
                line=line,
                rule=rule,
                name=str(spec["name"]),
                incidents=incidents,
                agents_md_ref=str(spec["agents_md_ref"]),
                message=message,
                snippet=" ".join(snippet.split())[:180],
                fix=fix,
            )
        )

    def src_line(lineno: int) -> str:
        return lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings or id(node) in prose_strs:
                continue
            if "HYG002" in rules:
                m_dep = _DEPRECATED_LLAMA_BIN_RE.search(node.value)
                if m_dep:
                    emit(
                        "HYG002",
                        ["INC-20260731-ggml-linkage-silent-cpu-fallback", "INC-20261024-false-completions-rc126-and-wrong-binary"],
                        node.lineno,
                        f"Hardcoded deprecated in-tree binary path `{m_dep.group(0)}` (v10 serves from kernel store)",
                        src_line(node.lineno) or node.value,
                        "Serve from `/mnt/raid0/llm/kernels/production/{cpu,gpu}/llama-*` or an explicit "
                        "`llama.cpp-experimental` / versioned `kernels/builds/<id>/bin` path, and verify via "
                        "`verify_ggml_linkage.sh` + SHA256SUMS.",
                    )
            if "HYG005" in rules:
                m_tag = _QUARANTINED_BELIEF_TAG_RE.search(node.value)
                if m_tag:
                    emit(
                        "HYG005",
                        ["AGENTS-20261129-vidya-belief-quarantine"],
                        node.lineno,
                        f"Quarantined Vidya belief tag `{m_tag.group(0)}` (vidya-belief-quarantine active)",
                        src_line(node.lineno) or node.value,
                        "Record commit SHA + artifact path directly instead of `[belief: ...]`/`[no-belief: ...]` tags.",
                    )
            continue

        if not isinstance(node, ast.Call):
            continue

        fn = _call_name(node)
        line = node.lineno

        shell_kw = any(
            kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        )
        if fn in ("os.system", "os.popen") or (shell_kw and node.args):
            cmd_str = _string_from_expr(node.args[0]) if node.args else None
            if cmd_str:
                for sub_f in scan_shell_text(cmd_str, filepath, rules):
                    if _line_suppressed(lines, line, line, sub_f.rule):
                        continue
                    sub_f.line = line
                    findings.append(sub_f)
                continue

        if "HYG003" in rules and fn in ("_git", "git") and node.args:
            git_args = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if git_args:
                hit = _check_git_hyg003(git_args)
                if hit:
                    msg, inc = hit
                    emit(
                        "HYG003",
                        [inc],
                        line,
                        msg,
                        src_line(line),
                        "Never run `git clean` in shared clones/worktrees; never pass `--no-verify`; "
                        "never mutate frozen production kernel trees/branches.",
                    )

        if "HYG003" in rules and fn in {
            "shutil.rmtree",
            "shutil.move",
            "shutil.copy",
            "shutil.copy2",
            "shutil.copytree",
            "os.remove",
            "os.unlink",
            "os.rename",
            "os.replace",
            "os.symlink",
            "os.chmod",
        }:
            for a in node.args:
                s = _string_from_expr(a)
                if s and _PROTECTED_KERNEL_PATH_RE.search(s):
                    emit(
                        "HYG003",
                        ["INC-20260706-iqk-missing-subsystem"],
                        line,
                        f"`{fn}` mutates frozen production kernel path `{s}`",
                        src_line(line),
                        "Production kernels are FROZEN (v10). Never modify `/mnt/raid0/llm/kernels/production/` "
                        "or `/mnt/raid0/llm/llama.cpp/build*`; build in `llama.cpp-experimental`.",
                    )
                    break

        cmd_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "args"), None)
        argv = _const_or_expr_list(cmd_node) if cmd_node is not None else None
        if not argv:
            continue
        tool = os.path.basename(argv[0])
        rest = argv[1:]

        if "HYG001" in rules and tool in ("pkill", "pgrep", "killall"):
            why = _check_pkill_argv(tool, rest)
            if why:
                emit(
                    "HYG001",
                    list(RULE_SPECS["HYG001"]["incidents"]),  # type: ignore[arg-type]
                    line,
                    why,
                    src_line(line),
                    "Capture child PIDs at launch (`proc.pid`), verify via `/proc/<pid>` or `ps -p`, "
                    "and signal by PID only, or use PID-scoped selectors (`-P/-s/-g/-t/-F` with no name pattern).",
                )

        if "HYG002" in rules and tool == "ldd" and _LDD_TARGET_RE.search(" ".join(rest)):
            emit(
                "HYG002",
                ["INC-20260731-ggml-linkage-silent-cpu-fallback"],
                line,
                "Direct `ldd` on llama/HIP binary cannot prove GPU residency (`libggml-hip.so` is dlopened)",
                src_line(line),
                "Set explicit `LD_LIBRARY_PATH` to the build's own lib dir, run "
                "`scripts/utils/verify_ggml_linkage.sh <bin> <dir>`, and verify non-zero VRAM + KFD process count.",
            )

        if "HYG003" in rules:
            if tool == "git":
                hit = _check_git_hyg003(rest)
                if hit:
                    msg, inc = hit
                    emit(
                        "HYG003",
                        [inc],
                        line,
                        msg,
                        src_line(line),
                        "Never run `git clean` in shared clones/worktrees; never pass `--no-verify`; "
                        "never mutate frozen production kernel trees/branches.",
                    )
            elif tool in _FS_MUTATORS or tool in ("cmake", "make", "ninja"):
                hit_p = next(
                    (
                        a
                        for a in rest
                        if _PROTECTED_KERNEL_PATH_RE.search(a)
                        or (tool in ("cmake", "make", "ninja") and _FROZEN_TREE_RE.search(a))
                    ),
                    None,
                )
                if hit_p:
                    emit(
                        "HYG003",
                        ["INC-20260706-iqk-missing-subsystem"],
                        line,
                        f"`{tool}` mutates/builds frozen production kernel path `{hit_p}`",
                        src_line(line),
                        "Production kernels are FROZEN (v10). Build in `llama.cpp-experimental` "
                        "and promote via versioned kernel-store ratification.",
                    )

        if "HYG004" in rules and tool == "rm":
            bad_glob = _check_rm_rf_glob(rest)
            if bad_glob:
                emit(
                    "HYG004",
                    ["INC-20261004-glob-rm-deleted-receipt-evidence"],
                    line,
                    f"Recursive `rm -rf` with wildcard glob `{bad_glob}` risks deleting sibling evidence",
                    src_line(line),
                    "Remove only exact created paths or delete via `scripts/safety/guarded_rm.sh`.",
                )

    return findings


def scan_durable_text(
    text: str,
    filepath: str = "<durable>",
    enabled_rules: set[str] | None = None,
) -> list[Finding]:
    """Scan durable docs, receipts, and configs (.json/.md/.yaml/.yml) for HYG005."""
    rules = set(ALL_RULES) if enabled_rules is None else set(enabled_rules)
    if "HYG005" not in rules:
        return []
    findings: list[Finding] = []
    lines = text.splitlines()
    spec = RULE_SPECS["HYG005"]

    for lineno, raw in enumerate(lines, 1):
        if _line_suppressed(lines, lineno, lineno, "HYG005"):
            continue
        tmp_hit = _find_ephemeral_tmp_match(raw)
        if tmp_hit:
            findings.append(
                Finding(
                    file=filepath,
                    line=lineno,
                    rule="HYG005",
                    name=str(spec["name"]),
                    incidents=["INC-20261004-glob-rm-deleted-receipt-evidence"],
                    agents_md_ref=str(spec["agents_md_ref"]),
                    message=f"Standalone ephemeral OS temp path `{tmp_hit}` in durable artifact",
                    snippet=" ".join(raw.split())[:180],
                    fix="Store durable outputs under repo `data/` or `artifacts/`, or use `/mnt/raid0/llm/tmp/` "
                    "only for explicitly non-durable scratch provenance.",
                )
            )
        m_tag = _QUARANTINED_BELIEF_TAG_RE.search(raw)
        if m_tag:
            findings.append(
                Finding(
                    file=filepath,
                    line=lineno,
                    rule="HYG005",
                    name=str(spec["name"]),
                    incidents=["AGENTS-20261129-vidya-belief-quarantine"],
                    agents_md_ref=str(spec["agents_md_ref"]),
                    message=f"Quarantined Vidya belief tag `{m_tag.group(0)}` (vidya-belief-quarantine active)",
                    snippet=" ".join(raw.split())[:180],
                    fix="Record commit SHA + artifact path directly on verdicts instead of `[belief: ...]`/`[no-belief: ...]` tags.",
                )
            )
    return findings


def detect_file_kind(path: Path) -> str | None:
    if path.suffix == ".py":
        return "python"
    if path.suffix in (".sh", ".bash"):
        return "shell"
    if path.suffix in DURABLE_SUFFIXES:
        return "durable"
    if path.suffix:
        return None
    try:
        with path.open("rb") as f:
            head = f.readline(200)
    except OSError:
        return None
    if head.startswith(b"#!"):
        if b"python" in head:
            return "python"
        if b"bash" in head or b"/sh" in head:
            return "shell"
    return None


def _is_test_path(path: Path) -> bool:
    if "tests" in path.parts:
        return True
    name = path.name
    return name.startswith("test_") or name.endswith("_test.py") or name.endswith("_test.sh")


def iter_target_files(paths: list[str | Path], include_tests: bool = False) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            kind = detect_file_kind(p)
            if kind:
                found.append((p, kind))
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(
                    d for d in dirs if d not in SKIP_DIRS and (include_tests or d != "tests")
                )
                for fn in sorted(files):
                    fp = Path(root) / fn
                    if not fp.is_file():
                        continue
                    if not include_tests and _is_test_path(fp):
                        continue
                    kind = detect_file_kind(fp)
                    if kind:
                        found.append((fp, kind))
        else:
            raise FileNotFoundError(f"path not found: {raw}")
    return found


def scan_file(path: Path, kind: str | None = None, enabled_rules: set[str] | None = None) -> list[Finding]:
    resolved_kind = kind or detect_file_kind(path)
    if resolved_kind is None:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    fp = str(path)
    if resolved_kind == "shell":
        return scan_shell_text(text, fp, enabled_rules)
    if resolved_kind == "python":
        return scan_python_text(text, fp, enabled_rules)
    return scan_durable_text(text, fp, enabled_rules)


def scan_paths(
    paths: list[str | Path],
    enabled_rules: set[str] | None = None,
    include_tests: bool = False,
) -> tuple[list[Path], list[Finding]]:
    targets = iter_target_files(paths, include_tests=include_tests)
    findings: list[Finding] = []
    scanned: list[Path] = []
    for fp, kind in targets:
        scanned.append(fp)
        findings.extend(scan_file(fp, kind=kind, enabled_rules=enabled_rules))
    return scanned, findings


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    paths: list[str] = []
    enabled_rules: set[str] = set()
    as_json = False
    warn_only = False
    include_tests = False

    it = iter(argv)
    for tok in it:
        if tok == "--json":
            as_json = True
        elif tok == "--strict":
            warn_only = False
        elif tok == "--warn-only":
            warn_only = True
        elif tok == "--include-tests":
            include_tests = True
        elif tok == "--list-rules":
            print(json.dumps(RULE_SPECS, indent=2))
            return 0
        elif tok == "--rule":
            nxt = next(it, None)
            if nxt is None or nxt.upper() not in ALL_RULES:
                print(f"error: --rule must be one of {', '.join(ALL_RULES)}", file=sys.stderr)
                return 2
            enabled_rules.add(nxt.upper())
        elif tok in ("-h", "--help"):
            print(__doc__)
            return 0
        elif tok.startswith("-"):
            print(f"error: unknown option {tok}", file=sys.stderr)
            return 2
        else:
            paths.append(tok)

    if not paths:
        print("usage: hygiene_prose_to_lint.py [options] PATH [PATH ...]", file=sys.stderr)
        return 2

    rules = set(ALL_RULES) if not enabled_rules else enabled_rules
    try:
        scanned, findings = scan_paths(paths, enabled_rules=rules, include_tests=include_tests)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if as_json:
            payload = {
                "scanned_files": len(scanned),
                "finding_count": len(findings),
                "rules": sorted(rules),
                "findings": [f.to_dict() for f in findings],
            }
            print(json.dumps(payload, indent=2))
        else:
            for f in findings:
                print(f.format_human())
            print(
                f"hygiene_prose_to_lint: scanned {len(scanned)} file(s); {len(findings)} finding(s)",
                file=sys.stderr,
            )
    except BrokenPipeError:
        pass

    if findings and not warn_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
