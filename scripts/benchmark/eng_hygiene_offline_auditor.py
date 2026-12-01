#!/usr/bin/env python3
"""Offline Engineering Hygiene Auditor for PIN-CLOSURE-CHECK and WG-TOOLPERM-DRIFT.

Implements deterministic, read-only offline auditing and verification for two
open non-inference tasks in ``handoffs/active/engineering-hygiene-backlog.md``:

1. ``PIN-CLOSURE-CHECK``:
   Verifies transitive closure over shell ``source`` / ``.`` statements,
   relative sibling script/helper references, and local Python imports across
   ``scripts/operator/install_supervision_cron_20260916.sh`` (``PIN_FILES``),
   live pin directories under ``/mnt/raid0/llm/ops/hub-supervisor``, and
   ``scripts/coordination/INSTALL.manifest``.

2. ``WG-TOOLPERM-DRIFT``:
   Audits cross-source role-permission drift between legacy
   ``orchestration/tools/executor.py`` (``ROLE_PERMISSIONS``) and canonical
   ``orchestration/model_registry.yaml`` (``roles.*.tool_permissions``), plus
   fail-open vs deny-default handling in ``src/registry/tool_registry.py``.

Zero inference, zero live server calls, zero mutations outside explicit
``--output`` JSON receipt writes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import posixpath
import re
import stat
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "epyc.eng_hygiene_offline_auditor.v1"
DEFAULT_EPYC_ROOT = Path("/workspace")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_PIN_BASE = Path("/mnt/raid0/llm/ops/hub-supervisor")
INSTALLER_REL = "scripts/operator/install_supervision_cron_20260916.sh"
INSTALL_MANIFEST_REL = "scripts/coordination/INSTALL.manifest"
EXECUTOR_REL = "orchestration/tools/executor.py"
MODEL_REGISTRY_REL = "orchestration/model_registry.yaml"
TOOL_REGISTRY_REL = "src/registry/tool_registry.py"

_DIGIT_RUN_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:")
_PIN_FILES_BLOCK_RE = re.compile(r"PIN_FILES=\((.*?)\)", re.DOTALL)
_BASH_VAR_ASSIGN_RE = re.compile(r"^([A-Z0-9_]+)=\"(.*)\"$")
_BASH_SOURCE_CMD_RE = re.compile(r"^(?:source|\.)\s+(.+)$")
_BASH_DIR_EXPR_RE = re.compile(
    r'\$\(\s*cd\s+"\$\(\s*dirname\s+"\$\{(?:BASH_SOURCE\[0\]|0)\}"\s*\)(?:/([^"\s)]*))?"\s*&&\s*pwd\s*\)/([^\s"\';}]+)'
)
_BASH_SELF_DIR_RE = re.compile(
    r'\$\(\s*dirname\s+"\$(?:SELF|0)"\s*\)/([^\s"\';}]+)'
)
_BASH_REL_VAR_RE = re.compile(r"\$\{(_[A-Z0-9_]*DIR)\}/([^\s\"';}]+)")
_SHELL_GUARD_FILE_RE = re.compile(r"(?:\[\[|\[)\s+-[efrxs]\s+\"\$\{([A-Z0-9_]+)\}\"")
_SCRIPT_EXT_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:sh|py))\b")


@dataclass(frozen=True)
class ScriptDependency:
    """Static dependency discovered inside a pinned or manifest script."""

    source_file: str
    target_rel: str
    kind: str  # hard_source | guarded_helper | python_import | python_sibling_ref
    required: bool
    line: int
    raw_ref: str


def _round_floats(obj: Any, decimals: int = 6) -> Any:
    """Recursively round floating-point numbers for receipt hygiene."""
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, list):
        return [_round_floats(item, decimals) for item in obj]
    if isinstance(obj, tuple):
        return [_round_floats(item, decimals) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _round_floats(v, decimals) for k, v in obj.items()}
    return obj


def check_json_hygiene(payload: Any) -> list[str]:
    """Verify serialized JSON contains no ephemeral paths, 12-19 digit IDs, or belief tags."""
    serialized = json.dumps(payload, sort_keys=True)
    issues: list[str] = []
    ephemeral_prefix = "/" + "tmp" + "/"
    if ephemeral_prefix in serialized:
        issues.append("ephemeral_tmp_path_detected")
    if _DIGIT_RUN_RE.search(serialized):
        issues.append("numeric_12_to_19_digit_token_detected")
    if _BELIEF_TAG_RE.search(serialized):
        issues.append("quarantined_vidya_belief_tag_detected")
    if payload.get("pushed") is not False:
        issues.append("pushed_must_be_false")
    return issues


def _normalize_repo_rel(base_dir_rel: str, rel_expr: str) -> str | None:
    """Normalize a path relative to ``base_dir_rel`` without escaping repo root."""
    joined = posixpath.normpath(posixpath.join(base_dir_rel, rel_expr.lstrip("/")))
    if joined == "." or joined.startswith("../") or joined == "..":
        return None
    return joined


def _strip_shell_redirect_tail(expr: str) -> str:
    """Drop trailing shell redirections/comments outside quotes and ``$(...)`` subshells."""
    depth = 0
    in_single = False
    in_double = False
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single:
            if expr[i : i + 2] == "$(":
                depth += 1
                i += 2
                continue
            if ch == ")" and depth > 0:
                depth -= 1
            elif depth == 0 and not in_double:
                if ch == "#":
                    expr = expr[:i]
                    break
                if expr[i : i + 3] in (" 2>",) or expr[i : i + 2] in (" >", " |", " &", " ;"):
                    if expr[i : i + 2] in (" >", " ;") or expr[i : i + 3] in (" 2>", " ||", " &&"):
                        expr = expr[:i]
                        break
        i += 1
    return expr.strip().strip('"').strip("'")


def parse_installer_pin_files(installer_text: str) -> list[str]:
    """Parse ``PIN_FILES=(...)`` entries from the cron supervision installer."""
    match = _PIN_FILES_BLOCK_RE.search(installer_text)
    if not match:
        return []
    raw_block = match.group(1)
    tokens: list[str] = []
    for line in raw_block.splitlines():
        no_comment = line.split("#", 1)[0].strip()
        if not no_comment:
            continue
        for tok in no_comment.split():
            cleaned = tok.strip().strip('"').strip("'")
            if cleaned:
                tokens.append(cleaned)
    return tokens


def has_installer_closure_gate(installer_text: str) -> bool:
    """Detect whether the installer performs static closure or pre-cron pin verification.

    Ignores shell comments and checks only executable lines. Presence of
    ``git cat-file -e`` over the static ``PIN_FILES`` list alone is NOT a
    transitive closure check.
    """
    code_lines = []
    for raw_line in installer_text.splitlines():
        code = raw_line.split("#", 1)[0].strip()
        if code:
            code_lines.append(code)
    code_text = "\n".join(code_lines)

    closure_markers = (
        "check_pin_closure",
        "pin_closure",
        "source_closure",
        "eng_hygiene_offline_auditor",
        "--verify-pin-only",
    )
    lower = code_text.lower()
    if any(m in lower for m in closure_markers):
        return True
    # Running the materialized PIN_SUP (`once` or `--check`) as an actual command
    # (not inside a crontab string assignment like LINE_HUB="...") verifies closure.
    for line in code_lines:
        if re.match(r"^[A-Z0-9_]+=", line):
            continue
        if re.search(r'"?\$\{?PIN_SUP\}?"?\s+(?:once|--check)', line):
            return True
    return False


def _resolve_shell_path_expr(
    expr: str,
    script_dir_rel: str,
    dir_vars: dict[str, str],
) -> tuple[str | None, bool]:
    """Resolve a shell path expression to a repo-relative POSIX path.

    Returns ``(resolved_rel, is_external_runtime)``.
    """
    cleaned = _strip_shell_redirect_tail(expr)
    # Strip default expansion wrapper ${VAR:-default} -> default
    if cleaned.startswith("${") and ":-" in cleaned and cleaned.endswith("}"):
        cleaned = cleaned.split(":-", 1)[1][:-1]

    # Known external/runtime anchors (view, canonical root, .env) are not pin members.
    external_prefixes = (
        "${VIEW}",
        "${EPYC_ROOT}",
        "${HUB_SRC}",
        "${_PROJECT_ROOT}/.env",
        "${ROOT}",
        "${FLAGS}",
    )
    if any(cleaned.startswith(pref) for pref in external_prefixes):
        return None, True

    m_dir = _BASH_DIR_EXPR_RE.search(cleaned)
    if m_dir:
        sub_up = m_dir.group(1) or ""
        tail = m_dir.group(2)
        base = _normalize_repo_rel(script_dir_rel, sub_up) if sub_up else script_dir_rel
        if base is None:
            return None, False
        return _normalize_repo_rel(base, tail), False

    m_self = _BASH_SELF_DIR_RE.search(cleaned)
    if m_self:
        return _normalize_repo_rel(script_dir_rel, m_self.group(1)), False

    m_rel = _BASH_REL_VAR_RE.search(cleaned)
    if m_rel:
        var_name, tail = m_rel.group(1), m_rel.group(2)
        base = dir_vars.get(var_name, script_dir_rel)
        return _normalize_repo_rel(base, tail), False

    if cleaned.startswith("scripts/"):
        return posixpath.normpath(cleaned), False
    if cleaned.startswith("./") or cleaned.startswith("../"):
        return _normalize_repo_rel(script_dir_rel, cleaned), False
    return None, False


def extract_shell_dependencies(rel_path: str, text: str) -> list[ScriptDependency]:
    """Extract static ``source``/``.`` and sibling script dependencies from a shell script."""
    script_dir_rel = posixpath.dirname(rel_path) or "."
    lines = text.splitlines()
    dir_vars: dict[str, str] = {}
    helper_vars: dict[str, tuple[int, str, str]] = {}
    guarded_vars: set[str] = set()
    deps: list[ScriptDependency] = []

    # First pass: collect directory variables, helper path variables, and file-exists guards.
    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Capture _OG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" etc.
        m_assign = _BASH_VAR_ASSIGN_RE.match(stripped)
        if m_assign:
            var_name, rhs = m_assign.group(1), m_assign.group(2)
            if "BASH_SOURCE" in rhs and "dirname" in rhs and var_name.endswith("DIR"):
                # Check if cd has a relative suffix
                m_sub = re.search(
                    r'dirname\s+"\$\{BASH_SOURCE\[0\]\}"\s*\)/([^"\s)]+)', rhs
                )
                if m_sub:
                    norm = _normalize_repo_rel(script_dir_rel, m_sub.group(1))
                    if norm is not None:
                        dir_vars[var_name] = norm
                else:
                    dir_vars[var_name] = script_dir_rel
            else:
                resolved, is_ext = _resolve_shell_path_expr(rhs, script_dir_rel, dir_vars)
                if resolved and not is_ext and _SCRIPT_EXT_RE.search(resolved):
                    helper_vars[var_name] = (lineno, resolved, rhs)

        for g_match in _SHELL_GUARD_FILE_RE.finditer(stripped):
            guarded_vars.add(g_match.group(1))

    # Second pass: collect source / . commands and helper variable references.
    seen: set[tuple[str, str, int]] = set()
    in_guarded_block = False
    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if re.match(r"^(?:if|elif)\s+.*\[.*\s+-[efrxs]\s+", stripped):
            in_guarded_block = True
        elif stripped == "fi" or stripped.startswith("fi;") or stripped.startswith("else"):
            in_guarded_block = False

        # Direct `source ...` or `. ...`
        m_src = _BASH_SOURCE_CMD_RE.match(stripped)
        if m_src:
            arg = m_src.group(1)
            is_optional = in_guarded_block or ("|| true" in stripped)
            resolved, is_ext = _resolve_shell_path_expr(arg, script_dir_rel, dir_vars)
            if resolved and not is_ext:
                kind = "guarded_helper" if is_optional else "hard_source"
                key = (kind, resolved, lineno)
                if key not in seen:
                    seen.add(key)
                    deps.append(
                        ScriptDependency(
                            source_file=rel_path,
                            target_rel=resolved,
                            kind=kind,
                            required=not is_optional,
                            line=lineno,
                            raw_ref=arg.strip(),
                        )
                    )
            continue

        # Handle `elif [ -r "${VAR:-$(dirname "$SELF")/helper.sh}" ]; then` + `source ...`
        if "source " in stripped and ("&&" in stripped or ";" in stripped or stripped.startswith("elif ")):
            after = stripped.split("source ", 1)[1]
            resolved, is_ext = _resolve_shell_path_expr(after, script_dir_rel, dir_vars)
            if resolved and not is_ext:
                is_optional = in_guarded_block or ("|| true" in stripped)
                kind = "guarded_helper" if is_optional else "hard_source"
                key = (kind, resolved, lineno)
                if key not in seen:
                    seen.add(key)
                    deps.append(
                        ScriptDependency(
                            source_file=rel_path,
                            target_rel=resolved,
                            kind=kind,
                            required=not is_optional,
                            line=lineno,
                            raw_ref=after.strip(),
                        )
                    )

    for var_name, (lineno, target_rel, raw_rhs) in sorted(helper_vars.items()):
        if target_rel == rel_path:
            continue
        is_guarded = var_name in guarded_vars
        kind = "guarded_helper" if is_guarded else "hard_source"
        key = (kind, target_rel, lineno)
        if key not in seen:
            seen.add(key)
            deps.append(
                ScriptDependency(
                    source_file=rel_path,
                    target_rel=target_rel,
                    kind=kind,
                    required=not is_guarded,
                    line=lineno,
                    raw_ref=f"{var_name}={raw_rhs}",
                )
            )

    return deps


def extract_python_dependencies(
    rel_path: str,
    text: str,
    known_repo_files: set[str],
) -> list[ScriptDependency]:
    """Extract sibling-module imports and relative repo script references from Python."""
    deps: list[ScriptDependency] = []
    script_dir_rel = posixpath.dirname(rel_path) or "."
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return deps

    sibling_py: dict[str, str] = {}
    for candidate in known_repo_files:
        if candidate.endswith(".py") and posixpath.dirname(candidate) == script_dir_rel:
            mod_name = posixpath.basename(candidate)[:-3]
            if mod_name != "__init__":
                sibling_py[mod_name] = candidate

    seen: set[tuple[str, str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in sibling_py and sibling_py[top] != rel_path:
                    key = ("python_import", sibling_py[top], node.lineno)
                    if key not in seen:
                        seen.add(key)
                        deps.append(
                            ScriptDependency(
                                source_file=rel_path,
                                target_rel=sibling_py[top],
                                kind="python_import",
                                required=True,
                                line=node.lineno,
                                raw_ref=f"import {alias.name}",
                            )
                        )
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in sibling_py and sibling_py[top] != rel_path:
                    key = ("python_import", sibling_py[top], node.lineno)
                    if key not in seen:
                        seen.add(key)
                        deps.append(
                            ScriptDependency(
                                source_file=rel_path,
                                target_rel=sibling_py[top],
                                kind="python_import",
                                required=True,
                                line=node.lineno,
                                raw_ref=f"from {node.module} import ...",
                            )
                        )
            elif node.level == 1 and node.module is None:
                for alias in node.names:
                    if alias.name in sibling_py and sibling_py[alias.name] != rel_path:
                        key = ("python_import", sibling_py[alias.name], node.lineno)
                        if key not in seen:
                            seen.add(key)
                            deps.append(
                                ScriptDependency(
                                    source_file=rel_path,
                                    target_rel=sibling_py[alias.name],
                                    kind="python_import",
                                    required=True,
                                    line=node.lineno,
                                    raw_ref=f"from . import {alias.name}",
                                )
                            )
    return deps


def _collect_repo_file_set(repo_root: Path) -> set[str]:
    """Collect relative POSIX paths of tracked/existing scripts under ``scripts/``."""
    scripts_dir = repo_root / "scripts"
    if not scripts_dir.is_dir():
        return set()
    out: set[str] = set()
    for p in scripts_dir.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            out.add(p.relative_to(repo_root).as_posix())
    return out


def _evaluate_pin_closure(repo_root: Path, pin_files: list[str]) -> dict[str, Any]:
    """Compute transitive closure over shell/python dependencies for ``pin_files``."""
    known_repo_files = _collect_repo_file_set(repo_root)
    pinned_set = set(pin_files)
    queue = list(pin_files)
    visited: set[str] = set()
    missing_from_repo: list[str] = []
    discovered_edges: list[ScriptDependency] = []
    missing_required: list[dict[str, Any]] = []
    missing_guarded_helpers: list[dict[str, Any]] = []

    while queue:
        rel = queue.pop(0)
        if rel in visited:
            continue
        visited.add(rel)

        full_path = repo_root / rel
        if not full_path.is_file():
            missing_from_repo.append(rel)
            continue

        text = full_path.read_text(encoding="utf-8", errors="replace")
        if rel.endswith(".sh"):
            deps = extract_shell_dependencies(rel, text)
        elif rel.endswith(".py"):
            deps = extract_python_dependencies(rel, text, known_repo_files)
        else:
            deps = []

        for dep in deps:
            discovered_edges.append(dep)
            if dep.target_rel not in pinned_set:
                entry = {
                    "source_file": dep.source_file,
                    "missing_target": dep.target_rel,
                    "kind": dep.kind,
                    "line": dep.line,
                    "raw_ref": dep.raw_ref,
                    "severity": "CRITICAL" if dep.required else "HIGH",
                    "impact": (
                        "load-time failure under set -euo pipefail"
                        if dep.required
                        else "silent fail-open degradation when pinned helper absent"
                    ),
                }
                if dep.required:
                    missing_required.append(entry)
                else:
                    missing_guarded_helpers.append(entry)
            if dep.target_rel not in visited and (repo_root / dep.target_rel).is_file():
                queue.append(dep.target_rel)

    closure_complete = (
        len(pin_files) > 0
        and len(missing_from_repo) == 0
        and len(missing_required) == 0
        and len(missing_guarded_helpers) == 0
    )
    return {
        "pin_files_count": len(pin_files),
        "pin_files": pin_files,
        "edges_scanned": len(discovered_edges),
        "edges": [asdict(e) for e in discovered_edges],
        "missing_from_repo": missing_from_repo,
        "missing_required": missing_required,
        "missing_guarded_helpers": missing_guarded_helpers,
        "closure_complete": closure_complete,
    }


def audit_pin_closure(
    repo_root: Path,
    installer_rel: str = INSTALLER_REL,
    override_pin_files: list[str] | None = None,
) -> dict[str, Any]:
    """Audit transitive dependency closure for ``PIN_FILES`` in the cron installer."""
    installer_path = repo_root / installer_rel
    if not installer_path.is_file():
        return {
            "box_id": "PIN-CLOSURE-CHECK",
            "status": "ERROR",
            "error": f"installer not found: {installer_path}",
            "closure_complete": False,
        }

    installer_text = installer_path.read_text(encoding="utf-8", errors="replace")
    pin_files = (
        list(override_pin_files)
        if override_pin_files is not None
        else parse_installer_pin_files(installer_text)
    )
    installer_gate_present = has_installer_closure_gate(installer_text)
    closure = _evaluate_pin_closure(repo_root, pin_files)
    passed = bool(closure["closure_complete"]) and installer_gate_present

    return {
        "box_id": "PIN-CLOSURE-CHECK",
        "installer_rel": installer_rel,
        "installer_has_closure_gate": installer_gate_present,
        **closure,
        "status": "PASS" if passed else "FAIL_CLOSURE_INCOMPLETE",
    }


def audit_live_pin_directories(pin_base: Path) -> dict[str, Any]:
    """Read-only audit of materialized pins under ``/mnt/raid0/llm/ops/hub-supervisor``."""
    if not pin_base.is_dir():
        return {
            "pin_base": str(pin_base),
            "present": False,
            "pins_audited": 0,
            "pins": [],
        }

    results: list[dict[str, Any]] = []
    for entry in sorted(pin_base.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        sums_file = entry / "SHA256SUMS"
        pinned_txt = entry / "PINNED.txt"
        sha_mismatches: list[str] = []
        sha_missing: list[str] = []
        declared_files: list[str] = []

        if sums_file.is_file():
            for line in sums_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                expected_sha, rel_f = parts[0], parts[1].lstrip("*")
                declared_files.append(rel_f)
                target = entry / rel_f
                if not target.is_file():
                    sha_missing.append(rel_f)
                    continue
                actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    sha_mismatches.append(rel_f)

        materialized = sorted(
            p.relative_to(entry).as_posix()
            for p in entry.rglob("*")
            if p.is_file() and p.name not in ("SHA256SUMS", "PINNED.txt")
        )
        closure = _evaluate_pin_closure(entry, materialized)
        sup_path = entry / "scripts/dashboard/hub_supervisor.sh"
        is_readonly = bool(entry.stat().st_mode & stat.S_IWUSR) is False
        sup_exec = bool(sup_path.is_file() and os.access(sup_path, os.X_OK))

        results.append(
            {
                "pin_sha_dir": entry.name,
                "has_pinned_txt": pinned_txt.is_file(),
                "has_sha256sums": sums_file.is_file(),
                "sha_declared_count": len(declared_files),
                "sha_missing": sha_missing,
                "sha_mismatches": sha_mismatches,
                "dir_readonly": is_readonly,
                "hub_supervisor_executable": sup_exec,
                "materialized_files_count": len(materialized),
                "missing_required_in_pin": closure["missing_required"],
                "missing_guarded_helpers_in_pin": closure["missing_guarded_helpers"],
                "pin_closure_complete": closure["closure_complete"],
            }
        )

    return {
        "pin_base": str(pin_base),
        "present": True,
        "pins_audited": len(results),
        "pins_with_incomplete_closure": sum(
            1 for r in results if not r["pin_closure_complete"]
        ),
        "pins_with_sha_errors": sum(
            1 for r in results if r["sha_missing"] or r["sha_mismatches"]
        ),
        "pins": results,
    }


def audit_install_manifest_closure(
    repo_root: Path,
    manifest_rel: str = INSTALL_MANIFEST_REL,
) -> dict[str, Any]:
    """Audit ``INSTALL.manifest`` for uniqueness, Python import closure, and shell source closure."""
    manifest_path = repo_root / manifest_rel
    if not manifest_path.is_file():
        return {
            "manifest_rel": manifest_rel,
            "present": False,
            "status": "ERROR",
        }

    entries: list[tuple[str, str, str]] = []
    for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) >= 2:
            entries.append((fields[0], fields[1], fields[2] if len(fields) > 2 else "hot"))

    pubs = [p for p, _, _ in entries]
    duplicate_pubs = sorted({p for p in pubs if pubs.count(p) > 1})
    missing_sources = [src for _, src, _ in entries if not (repo_root / src).is_file()]

    # Python import closure across manifest source directories
    source_dirs = {
        (repo_root / src).parent
        for _, src, _ in entries
        if (repo_root / src).parent.is_dir()
    }
    repo_modules = {
        f.stem for d in source_dirs for f in d.iterdir() if f.is_file() and f.suffix == ".py"
    }
    installed_py_stems = {
        posixpath.splitext(posixpath.basename(pub))[0]
        for pub, _, _ in entries
        if pub.endswith(".py")
    }
    python_import_gaps: list[dict[str, Any]] = []
    shell_source_gaps: list[dict[str, Any]] = []
    installed_sources = {src for _, src, _ in entries}

    for pub, src, _ in entries:
        src_path = repo_root / src
        if not src_path.is_file():
            continue
        text = src_path.read_text(encoding="utf-8", errors="replace")
        if src.endswith(".py"):
            try:
                tree = ast.parse(text, filename=src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                elif isinstance(node, ast.ImportFrom) and node.level == 1 and not node.module:
                    names = [a.name for a in node.names]
                for mod in names:
                    if mod in repo_modules and mod not in installed_py_stems:
                        python_import_gaps.append(
                            {"published": pub, "source": src, "line": node.lineno, "module": mod}
                        )
        elif src.endswith(".sh"):
            for dep in extract_shell_dependencies(src, text):
                if dep.target_rel not in installed_sources:
                    shell_source_gaps.append(
                        {
                            "published": pub,
                            "source": src,
                            "line": dep.line,
                            "missing_target": dep.target_rel,
                            "kind": dep.kind,
                            "required": dep.required,
                        }
                    )

    clean = (
        not duplicate_pubs
        and not missing_sources
        and not python_import_gaps
        and not shell_source_gaps
    )
    return {
        "manifest_rel": manifest_rel,
        "present": True,
        "entries_count": len(entries),
        "duplicate_published_paths": duplicate_pubs,
        "missing_sources": missing_sources,
        "python_import_gaps": python_import_gaps,
        "shell_source_gaps": shell_source_gaps,
        "status": "PASS" if clean else "GAPS_FOUND",
    }


def parse_executor_role_permissions(executor_path: Path) -> dict[str, list[str]]:
    """AST-extract ``ROLE_PERMISSIONS`` from ``orchestration/tools/executor.py``."""
    text = executor_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=str(executor_path))
    for node in ast.walk(tree):
        target_name = None
        value_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name == "ROLE_PERMISSIONS" and isinstance(value_node, ast.Dict):
            parsed: dict[str, list[str]] = {}
            for k_node, v_node in zip(value_node.keys, value_node.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    cats = ast.literal_eval(v_node)
                    parsed[k_node.value] = sorted(str(c) for c in cats)
            return parsed
    raise ValueError(f"ROLE_PERMISSIONS mapping not found in {executor_path}")


def parse_registry_role_permissions(registry_path: Path) -> dict[str, dict[str, Any] | None]:
    """Parse ``roles.*.tool_permissions`` from ``orchestration/model_registry.yaml``."""
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8", errors="replace")) or {}
    roles = data.get("roles")
    if not isinstance(roles, dict):
        raise ValueError(f"roles mapping missing in {registry_path}")
    out: dict[str, dict[str, Any] | None] = {}
    for role_name, role_cfg in sorted(roles.items()):
        if not isinstance(role_cfg, dict):
            continue
        tp = role_cfg.get("tool_permissions")
        out[str(role_name)] = tp if isinstance(tp, dict) else None
    return out


def audit_tool_registry_loader(tool_registry_path: Path) -> dict[str, Any]:
    """Inspect ``src/registry/tool_registry.py`` for fail-open empty policy chain handling."""
    if not tool_registry_path.is_file():
        return {"present": False, "fail_open_on_missing_tool_permissions": None}
    text = tool_registry_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=str(tool_registry_path))

    loader_skips_missing = False
    cascading_allows_all_on_empty_chain = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "load_permissions_from_registry":
            src = ast.get_source_segment(text, node) or ""
            loader_skips_missing = "if perms:" in src and "set_role_permissions" in src
        elif isinstance(node, ast.FunctionDef) and node.name == "_can_use_tool_cascading":
            src = ast.get_source_segment(text, node) or ""
            # Fails open if it passes all_tools to resolve_policy_chain without requiring a role layer.
            if (
                "all_tools = frozenset(self._tools.keys())" in src
                and "resolve_policy_chain(chain, all_tools)" in src
                and "deny_unlisted" not in src
                and "role not in self._permissions" not in src
            ):
                cascading_allows_all_on_empty_chain = True

    return {
        "present": True,
        "loader_skips_missing_tool_permissions": loader_skips_missing,
        "cascading_empty_chain_fail_open": cascading_allows_all_on_empty_chain,
    }


def scan_role_permissions_consumers(orch_root: Path) -> dict[str, Any]:
    """Read-only AST/text scan classifying live vs legacy permission enforcement consumers."""
    files_referencing_role_permissions: list[str] = []
    files_calling_load_permissions: list[str] = []
    for sub in ("src", "orchestration", "scripts"):
        base = orch_root / sub
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            if "__pycache__" in py_file.parts or ".venv" in py_file.parts:
                continue
            rel = py_file.relative_to(orch_root).as_posix()
            txt = py_file.read_text(encoding="utf-8", errors="replace")
            if "ROLE_PERMISSIONS" in txt:
                files_referencing_role_permissions.append(rel)
            if "load_permissions_from_registry" in txt:
                files_calling_load_permissions.append(rel)
    return {
        "legacy_role_permissions_files": files_referencing_role_permissions,
        "registry_permission_loader_callers": files_calling_load_permissions,
    }


def audit_wg_toolperm_drift(orch_root: Path) -> dict[str, Any]:
    """Audit ``WG-TOOLPERM-DRIFT`` and missing-``tool_permissions`` exposure in ``epyc-orchestrator``."""
    executor_path = orch_root / EXECUTOR_REL
    registry_path = orch_root / MODEL_REGISTRY_REL
    tool_registry_path = orch_root / TOOL_REGISTRY_REL

    for required_path in (executor_path, registry_path):
        if not required_path.is_file():
            return {
                "box_id": "WG-TOOLPERM-DRIFT",
                "status": "ERROR",
                "error": f"missing required file: {required_path}",
            }

    exec_perms = parse_executor_role_permissions(executor_path)
    reg_perms = parse_registry_role_permissions(registry_path)
    loader_audit = audit_tool_registry_loader(tool_registry_path)
    consumers = scan_role_permissions_consumers(orch_root)

    web_drifts: list[dict[str, Any]] = []
    category_drifts: list[dict[str, Any]] = []
    unrestricted_roles: list[str] = []
    restricted_roles: list[str] = []

    for role_name, tp in sorted(reg_perms.items()):
        if tp is None or not tp:
            unrestricted_roles.append(role_name)
        else:
            restricted_roles.append(role_name)

        if role_name in exec_perms:
            exec_cats = set(exec_perms[role_name])
            exec_has_web = "web" in exec_cats
            if tp is not None:
                reg_cats = {str(c) for c in (tp.get("allowed_categories") or [])}
                reg_web = bool(tp.get("web_access", False)) or ("web" in reg_cats)
                if exec_has_web != reg_web:
                    web_drifts.append(
                        {
                            "role": role_name,
                            "executor_grants_web": exec_has_web,
                            "registry_web_access": bool(tp.get("web_access", False)),
                            "registry_effective_web": reg_web,
                            "severity": "HIGH",
                        }
                    )
                if exec_cats != reg_cats:
                    category_drifts.append(
                        {
                            "role": role_name,
                            "executor_categories": sorted(exec_cats),
                            "registry_allowed_categories": sorted(reg_cats),
                            "executor_only": sorted(exec_cats - reg_cats),
                            "registry_only": sorted(reg_cats - exec_cats),
                        }
                    )

    executor_only_roles = sorted(set(exec_perms) - set(reg_perms))
    fail_open = bool(
        loader_audit.get("loader_skips_missing_tool_permissions")
        and loader_audit.get("cascading_empty_chain_fail_open")
    )

    has_findings = bool(web_drifts or category_drifts or (unrestricted_roles and fail_open))
    return {
        "box_id": "WG-TOOLPERM-DRIFT",
        "orch_root": str(orch_root),
        "executor_roles_count": len(exec_perms),
        "registry_roles_count": len(reg_perms),
        "restricted_roles": restricted_roles,
        "unrestricted_roles_missing_tool_permissions": unrestricted_roles,
        "unrestricted_roles_count": len(unrestricted_roles),
        "executor_only_roles": executor_only_roles,
        "web_drifts": web_drifts,
        "category_drifts": category_drifts,
        "tool_registry_loader": loader_audit,
        "consumers": consumers,
        "status": "DRIFT_DETECTED" if has_findings else "CLEAN",
    }


def run_synthetic_self_tests() -> dict[str, Any]:
    """Run deterministic positive and negative control self-tests in isolated temp dirs."""
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="eng_hygiene_selftest_") as tmpdir:
        base = Path(tmpdir)

        # 1. PIN-CLOSURE-CHECK positive control (complete closure + gate)
        repo_ok = base / "repo_ok"
        (repo_ok / "scripts/operator").mkdir(parents=True)
        (repo_ok / "scripts/dashboard").mkdir(parents=True)
        (repo_ok / "scripts/coordination").mkdir(parents=True)
        (repo_ok / "scripts/lib").mkdir(parents=True)
        (repo_ok / "scripts/operator/install_supervision_cron_20260916.sh").write_text(
            "#!/bin/bash\n"
            "PIN_FILES=(scripts/dashboard/hub_supervisor.sh scripts/coordination/observer_guard.sh scripts/lib/env.sh)\n"
            "check_pin_closure \"${PIN_FILES[@]}\"\n",
            encoding="utf-8",
        )
        (repo_ok / "scripts/dashboard/hub_supervisor.sh").write_text(
            '#!/bin/bash\nsource "$(cd "$(dirname "${BASH_SOURCE[0]}")/../coordination" && pwd)/observer_guard.sh"\n',
            encoding="utf-8",
        )
        (repo_ok / "scripts/coordination/observer_guard.sh").write_text(
            '#!/bin/bash\n_OG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nsource "${_OG_DIR}/../lib/env.sh"\n',
            encoding="utf-8",
        )
        (repo_ok / "scripts/lib/env.sh").write_text("#!/bin/bash\nexport OK=1\n", encoding="utf-8")
        res_ok = audit_pin_closure(repo_ok)
        cases.append(
            {
                "name": "pin_closure_positive_control",
                "passed": res_ok["status"] == "PASS" and res_ok["closure_complete"] is True,
                "status": res_ok["status"],
            }
        )

        # 2. PIN-CLOSURE-CHECK negative control (missing required observer_guard.sh)
        res_neg_req = audit_pin_closure(
            repo_ok, override_pin_files=["scripts/dashboard/hub_supervisor.sh"]
        )
        cases.append(
            {
                "name": "pin_closure_negative_missing_required",
                "passed": (
                    res_neg_req["status"] == "FAIL_CLOSURE_INCOMPLETE"
                    and any(
                        m["missing_target"] == "scripts/coordination/observer_guard.sh"
                        for m in res_neg_req["missing_required"]
                    )
                ),
                "missing_required_count": len(res_neg_req["missing_required"]),
            }
        )

        # 3. PIN-CLOSURE-CHECK negative control (missing guarded helper quiet_host.py)
        (repo_ok / "scripts/dashboard/refresh_hub_view.sh").write_text(
            '#!/bin/bash\nQUIET="${HUB_VIEW_QUIET_HOST:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../coordination/quiet_host.py}"\nif [[ -f "${QUIET}" ]]; then python3 "${QUIET}"; fi\n',
            encoding="utf-8",
        )
        (repo_ok / "scripts/coordination/quiet_host.py").write_text("print('ok')\n", encoding="utf-8")
        res_neg_guard = audit_pin_closure(
            repo_ok, override_pin_files=["scripts/dashboard/refresh_hub_view.sh"]
        )
        cases.append(
            {
                "name": "pin_closure_negative_missing_guarded_helper",
                "passed": (
                    res_neg_guard["status"] == "FAIL_CLOSURE_INCOMPLETE"
                    and any(
                        m["missing_target"] == "scripts/coordination/quiet_host.py"
                        for m in res_neg_guard["missing_guarded_helpers"]
                    )
                ),
                "missing_guarded_count": len(res_neg_guard["missing_guarded_helpers"]),
            }
        )

        # 4. WG-TOOLPERM-DRIFT negative control
        orch_bad = base / "orch_bad"
        (orch_bad / "orchestration/tools").mkdir(parents=True)
        (orch_bad / "src/registry").mkdir(parents=True)
        (orch_bad / "orchestration/tools/executor.py").write_text(
            "class ToolRegistry:\n"
            "    ROLE_PERMISSIONS = {\n"
            '        "worker_general": {"web", "data", "math"},\n'
            "    }\n",
            encoding="utf-8",
        )
        (orch_bad / "orchestration/model_registry.yaml").write_text(
            "roles:\n"
            "  worker_general:\n"
            "    tool_permissions:\n"
            "      web_access: false\n"
            "      allowed_categories: [data, math]\n"
            "  worker_math:\n"
            "    description: missing tool_permissions\n",
            encoding="utf-8",
        )
        (orch_bad / "src/registry/tool_registry.py").write_text(
            "class ToolRegistry:\n"
            "    def load_permissions_from_registry(self, path):\n"
            "        if perms:\n"
            "            self.set_role_permissions(role_name, perms)\n"
            "    def _can_use_tool_cascading(self, role, tool_name):\n"
            "        all_tools = frozenset(self._tools.keys())\n"
            "        return resolve_policy_chain(chain, all_tools)\n",
            encoding="utf-8",
        )
        res_bad_tp = audit_wg_toolperm_drift(orch_bad)
        cases.append(
            {
                "name": "wg_toolperm_negative_drift_control",
                "passed": (
                    res_bad_tp["status"] == "DRIFT_DETECTED"
                    and len(res_bad_tp["web_drifts"]) == 1
                    and res_bad_tp["unrestricted_roles_missing_tool_permissions"] == ["worker_math"]
                ),
                "status": res_bad_tp["status"],
            }
        )

        # 5. WG-TOOLPERM-DRIFT positive control (aligned + deny-default)
        orch_clean = base / "orch_clean"
        (orch_clean / "orchestration/tools").mkdir(parents=True)
        (orch_clean / "src/registry").mkdir(parents=True)
        (orch_clean / "orchestration/tools/executor.py").write_text(
            "class ToolRegistry:\n"
            "    ROLE_PERMISSIONS = {\n"
            '        "worker_general": {"data", "math"},\n'
            "    }\n",
            encoding="utf-8",
        )
        (orch_clean / "orchestration/model_registry.yaml").write_text(
            "roles:\n"
            "  worker_general:\n"
            "    tool_permissions:\n"
            "      web_access: false\n"
            "      allowed_categories: [data, math]\n",
            encoding="utf-8",
        )
        (orch_clean / "src/registry/tool_registry.py").write_text(
            "class ToolRegistry:\n"
            "    def load_permissions_from_registry(self, path):\n"
            "        if perms:\n"
            "            self.set_role_permissions(role_name, perms)\n"
            "    def _can_use_tool_cascading(self, role, tool_name):\n"
            "        if role not in self._permissions:\n"
            "            return False\n"
            "        all_tools = frozenset(self._tools.keys())\n"
            "        return resolve_policy_chain(chain, all_tools)\n",
            encoding="utf-8",
        )
        res_clean_tp = audit_wg_toolperm_drift(orch_clean)
        cases.append(
            {
                "name": "wg_toolperm_positive_clean_control",
                "passed": res_clean_tp["status"] == "CLEAN",
                "status": res_clean_tp["status"],
            }
        )

    passed_count = sum(1 for c in cases if c["passed"])
    return {
        "total": len(cases),
        "passed": passed_count,
        "all_passed": passed_count == len(cases),
        "cases": cases,
    }


def run_full_audit(
    epyc_root: Path = DEFAULT_EPYC_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    pin_base: Path = DEFAULT_PIN_BASE,
    include_self_test: bool = False,
) -> dict[str, Any]:
    """Run all offline hygiene audits against real repo surfaces."""
    pin_closure = audit_pin_closure(epyc_root)
    live_pins = audit_live_pin_directories(pin_base)
    install_manifest = audit_install_manifest_closure(epyc_root)
    wg_toolperm = audit_wg_toolperm_drift(orch_root)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_boxes": ["PIN-CLOSURE-CHECK", "WG-TOOLPERM-DRIFT"],
        "epyc_root": str(epyc_root),
        "orch_root": str(orch_root),
        "inference_executed": False,
        "live_server_calls": 0,
        "pushed": False,
        "audits": {
            "pin_closure_check": pin_closure,
            "live_hub_supervisor_pins": live_pins,
            "install_manifest_closure": install_manifest,
            "wg_toolperm_drift": wg_toolperm,
        },
        "summary": {
            "pin_closure_status": pin_closure.get("status"),
            "pin_missing_required": len(pin_closure.get("missing_required", [])),
            "pin_missing_guarded_helpers": len(pin_closure.get("missing_guarded_helpers", [])),
            "installer_has_closure_gate": pin_closure.get("installer_has_closure_gate"),
            "live_pins_incomplete_closure": live_pins.get("pins_with_incomplete_closure", 0),
            "install_manifest_shell_gaps": len(install_manifest.get("shell_source_gaps", [])),
            "install_manifest_python_gaps": len(install_manifest.get("python_import_gaps", [])),
            "wg_toolperm_status": wg_toolperm.get("status"),
            "wg_web_drifts": len(wg_toolperm.get("web_drifts", [])),
            "wg_unrestricted_roles_count": wg_toolperm.get("unrestricted_roles_count", 0),
        },
    }
    if include_self_test:
        payload["self_test"] = run_synthetic_self_tests()

    sanitized = _round_floats(payload, decimals=6)
    hygiene_issues = check_json_hygiene(sanitized)
    sanitized["json_hygiene"] = {
        "clean": len(hygiene_issues) == 0,
        "issues": hygiene_issues,
    }
    return sanitized


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epyc-root", type=Path, default=DEFAULT_EPYC_ROOT)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--pin-base", type=Path, default=DEFAULT_PIN_BASE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if live repo audit surfaces report open gaps or drift.",
    )
    args = parser.parse_args(argv)

    result = run_full_audit(
        epyc_root=args.epyc_root,
        orch_root=args.orch_root,
        pin_base=args.pin_base,
        include_self_test=args.self_test,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if not result["json_hygiene"]["clean"]:
        return 2
    if args.self_test and not result.get("self_test", {}).get("all_passed", False):
        return 3
    if args.strict:
        summary = result["summary"]
        if (
            summary["pin_closure_status"] != "PASS"
            or summary["wg_toolperm_status"] != "CLEAN"
            or summary["install_manifest_shell_gaps"] > 0
            or summary["install_manifest_python_gaps"] > 0
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
