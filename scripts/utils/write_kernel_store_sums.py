#!/usr/bin/env python3
"""Fail-closed kernel-store SHA256SUMS writer, verifier, and backfill auditor.

Supports:
  1. Single-build staging (`--build-dir <dir>`): writes `<dir>/SHA256SUMS` in the
     canonical `sha256sum` format expected by `verify_kernel_store.sh`,
     `canonical_recipe.py`, and `rowflow.py` (`<sha256>  bin/<file>` when `bin/`
     exists, else `<sha256>  <file>`), then immediately verifies round-trip.
  2. Store-wide audit & safe backfill (`--audit-all <builds_root>`): dry-run by
     default; `--backfill-missing` writes `SHA256SUMS` ONLY to writable
     non-production build directories that currently lack one.

Safety invariants (fail-closed):
  - Never modifies, overwrites, or deletes any frozen production build,
    `production/**`, `archive/**`, or source tree (`/mnt/raid0/llm/llama.cpp`, etc.).
  - Never overwrites an existing `SHA256SUMS` file unless `--overwrite` is
    explicitly passed in `--build-dir` mode (and even then refuses protected
    builds). `--audit-all --backfill-missing` NEVER overwrites existing files.
  - Never deletes or modifies any binary/file in any build directory; flags
    `objcopy` leftovers (`*.o`, `*.tmp`, `*objcopy*`) and unlisted binaries in
    JSON output instead.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "epyc.kernel_store_sums_writer.v1"
DEFAULT_STORE_ROOT = Path("/mnt/raid0/llm/kernels")
DEFAULT_BUILDS_ROOT = DEFAULT_STORE_ROOT / "builds"

FROZEN_BUILD_IDS: frozenset[str] = frozenset(
    {
        "cpu-20260921-ffc1bac82",
        "gpu-20260921-ffc1bac82",
        "stt-20260731-b30737922",
        "tts-20260731-2c1b5182e",
    }
)

FROZEN_SOURCE_TREES: tuple[Path, ...] = (
    Path("/mnt/raid0/llm/llama.cpp"),
    Path("/mnt/raid0/llm/whisper.cpp"),
    Path("/mnt/raid0/llm/qwentts.cpp"),
)

_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
_SO_ALIAS_RE = re.compile(r"^lib.*\.so(\.[0-9]+)*$")
_VERSION_SUFFIX_RE = re.compile(r"^[0-9][0-9.]*$")


class SumsRefusalError(RuntimeError):
    """Raised when a fail-closed safety invariant prevents writing SHA256SUMS."""


def _now_utc_iso() -> str:
    return dt.datetime.now(tz=dt.timezone.utc).isoformat(timespec="seconds")


def _is_path_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _is_objcopy_leftover(filename: str) -> bool:
    lower = filename.lower()
    return (
        fnmatch.fnmatch(lower, "*.o")
        or fnmatch.fnmatch(lower, "*.tmp")
        or fnmatch.fnmatch(lower, "*objcopy*")
    )


def _sha256_file(path: Path) -> str:
    if hasattr(hashlib, "file_digest"):
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_symlink_targets(directory: Path) -> set[str]:
    targets: set[str] = set()
    if not directory.is_dir():
        return targets
    for root, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs + files:
            candidate = os.path.join(root, name)
            if os.path.islink(candidate):
                targets.add(os.path.realpath(candidate))
    return targets


def _infer_store_roots(build_dir: Path, store_root: Path | None) -> list[Path]:
    roots: list[Path] = []
    if store_root is not None:
        roots.append(store_root)
    if build_dir.parent.name == "builds":
        candidate = build_dir.parent.parent
        if candidate not in roots:
            roots.append(candidate)
    if DEFAULT_STORE_ROOT.exists() and DEFAULT_STORE_ROOT not in roots:
        roots.append(DEFAULT_STORE_ROOT)
    return roots


def classify_protection(
    build_dir: Path,
    store_root: Path | None = None,
) -> tuple[bool, str | None]:
    """Return (is_protected, reason) for a candidate build directory."""
    abs_build = os.path.abspath(str(build_dir))
    real_build = os.path.realpath(abs_build)

    if os.path.basename(abs_build) in FROZEN_BUILD_IDS or os.path.basename(real_build) in FROZEN_BUILD_IDS:
        return True, "frozen_build_id"

    for src_tree in FROZEN_SOURCE_TREES:
        src_abs = os.path.abspath(str(src_tree))
        src_real = os.path.realpath(src_abs)
        if _is_path_within(abs_build, src_abs) or _is_path_within(real_build, src_real):
            return True, f"frozen_source_tree:{src_tree}"

    if os.path.exists(os.path.join(real_build, ".git")):
        return True, "git_source_tree"

    for root in _infer_store_roots(Path(abs_build), store_root):
        for sub, reason in (("production", "production_protected"), ("archive", "archive_protected")):
            sub_abs = os.path.abspath(str(root / sub))
            sub_real = os.path.realpath(sub_abs)
            if _is_path_within(abs_build, sub_abs) or _is_path_within(real_build, sub_real):
                return True, f"inside_{reason}_dir"
            for target_real in _discover_symlink_targets(root / sub):
                if target_real == real_build or _is_path_within(target_real, real_build):
                    return True, f"{reason}_symlink_target"

    return False, None


def _resolve_layout(build_dir: Path) -> tuple[Path, str]:
    bin_dir = build_dir / "bin"
    if bin_dir.is_dir() and not bin_dir.is_symlink():
        return bin_dir, "bin/"
    return build_dir, ""


def scan_build_anomalies(build_dir: Path) -> dict[str, Any]:
    """Scan build_dir and its payload dir read-only for leftovers and structural issues."""
    payload_dir, rel_prefix = _resolve_layout(build_dir)
    objcopy_leftovers: list[str] = []
    replaced_aliases: list[dict[str, Any]] = []
    symlink_issues: list[dict[str, Any]] = []
    dotfiles: list[str] = []

    seen_leftovers: set[str] = set()
    scan_dirs: list[tuple[Path, str]] = [(build_dir, "")]
    if payload_dir != build_dir:
        scan_dirs.append((payload_dir, rel_prefix))
    lib_dir = build_dir / "lib"
    if lib_dir.is_dir() and not lib_dir.is_symlink() and lib_dir != payload_dir:
        scan_dirs.append((lib_dir, "lib/"))

    for directory, prefix in scan_dirs:
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in names:
            entry = directory / name
            if not entry.is_symlink() and entry.is_file() and _is_objcopy_leftover(name):
                rel = f"{prefix}{name}"
                if rel not in seen_leftovers:
                    seen_leftovers.add(rel)
                    objcopy_leftovers.append(rel)

    try:
        payload_names = sorted(os.listdir(payload_dir))
    except OSError:
        payload_names = []

    regular_payload = [
        name
        for name in payload_names
        if not (payload_dir / name).is_symlink() and (payload_dir / name).is_file()
    ]
    for name in regular_payload:
        if name.startswith(".") and name != "SHA256SUMS":
            dotfiles.append(f"{rel_prefix}{name}")
        if _SO_ALIAS_RE.match(name):
            siblings = [
                other
                for other in regular_payload
                if other.startswith(f"{name}.")
                and _VERSION_SUFFIX_RE.match(other[len(name) + 1 :]) is not None
            ]
            if siblings:
                replaced_aliases.append({"file": f"{rel_prefix}{name}", "versioned_siblings": siblings})

    for name in payload_names:
        entry = payload_dir / name
        if not entry.is_symlink():
            continue
        link_target = os.readlink(entry)
        if "/" in link_target:
            symlink_issues.append(
                {
                    "symlink": f"{rel_prefix}{name}",
                    "target": link_target,
                    "issue": "non_basename_target",
                }
            )
        elif not entry.exists():
            symlink_issues.append(
                {
                    "symlink": f"{rel_prefix}{name}",
                    "target": link_target,
                    "issue": "dangling",
                }
            )

    return {
        "payload_dir": str(payload_dir),
        "rel_prefix": rel_prefix,
        "objcopy_leftovers": objcopy_leftovers,
        "replaced_aliases": replaced_aliases,
        "symlink_issues": symlink_issues,
        "dotfiles": dotfiles,
    }


def compute_intended_entries(build_dir: Path) -> tuple[Path, str, list[tuple[str, Path]], list[str]]:
    """Return (payload_dir, rel_prefix, [(rel_path, abs_path)], excluded_leftovers)."""
    payload_dir, rel_prefix = _resolve_layout(build_dir)
    entries: list[tuple[str, Path]] = []
    excluded_leftovers: list[str] = []

    for name in sorted(os.listdir(payload_dir)):
        if name == "SHA256SUMS" or name.startswith("."):
            continue
        candidate = payload_dir / name
        if candidate.is_symlink() or not candidate.is_file():
            continue
        rel = f"{rel_prefix}{name}"
        if _is_objcopy_leftover(name):
            excluded_leftovers.append(rel)
            continue
        entries.append((rel, candidate))

    return payload_dir, rel_prefix, entries, excluded_leftovers


def _find_existing_sums(build_dir: Path) -> Path | None:
    payload_dir, _ = _resolve_layout(build_dir)
    for candidate in (build_dir / "SHA256SUMS", payload_dir / "SHA256SUMS"):
        if candidate.is_file():
            return candidate
    return None


def verify_sha256sums(build_dir: Path, *, check_hashes: bool = True) -> dict[str, Any]:
    """Verify SHA256SUMS custody and integrity read-only, matching verify_kernel_store.sh."""
    sums_path = _find_existing_sums(build_dir)
    if sums_path is None:
        return {
            "ok": False,
            "present": False,
            "sums_path": None,
            "listed_count": 0,
            "verified_count": 0,
            "missing_files": [],
            "hash_mismatches": [],
            "unlisted_binaries": [],
            "objcopy_leftovers": [],
            "replaced_aliases": [],
            "symlink_issues": [],
            "malformed_lines": [],
            "warnings": [],
            "errors": ["missing SHA256SUMS"],
        }

    payload_dir, rel_prefix = _resolve_layout(build_dir)
    target_real = os.path.realpath(str(payload_dir))
    sums_root = sums_path.parent
    real_build = os.path.realpath(str(build_dir))

    rows: list[tuple[str, str]] = []
    malformed_lines: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    try:
        lines = sums_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {
            "ok": False,
            "present": True,
            "sums_path": str(sums_path),
            "listed_count": 0,
            "verified_count": 0,
            "missing_files": [],
            "hash_mismatches": [],
            "unlisted_binaries": [],
            "objcopy_leftovers": [],
            "replaced_aliases": [],
            "symlink_issues": [],
            "malformed_lines": [],
            "warnings": [],
            "errors": [f"unreadable SHA256SUMS: {exc}"],
        }

    for lineno, raw_line in enumerate(lines, 1):
        if not raw_line.strip() or raw_line.startswith("#"):
            continue
        match = _SHA256_LINE_RE.match(raw_line)
        if not match:
            malformed_lines.append({"line": lineno, "text": raw_line[:120]})
            continue
        rows.append((match.group(1).lower(), match.group(2)))

    if malformed_lines:
        errors.append(f"{len(malformed_lines)} malformed SHA256SUMS line(s)")
    if not rows:
        errors.append("SHA256SUMS lists no files")

    listed_realpaths: set[str] = set()
    missing_files: list[str] = []
    hash_mismatches: list[dict[str, str]] = []
    verified_count = 0

    for want_sha, raw_rel in rows:
        q = raw_rel[2:] if raw_rel.startswith("./") else raw_rel
        if os.path.isabs(q):
            errors.append(f"absolute path in SHA256SUMS: {raw_rel}")
            continue
        bases = (payload_dir, sums_root) if "/" not in q else (sums_root, payload_dir)
        found: str | None = None
        for base in bases:
            candidate = os.path.normpath(os.path.join(str(base), q))
            if not _is_path_within(candidate, os.path.abspath(str(build_dir))):
                continue
            if os.path.lexists(candidate):
                found = candidate
                break
        if found is None:
            missing_files.append(raw_rel)
            continue
        real_found = os.path.realpath(found)
        if not _is_path_within(real_found, real_build):
            errors.append(f"SHA256SUMS path escapes build_dir: {raw_rel}")
            continue
        inside_target = _is_path_within(os.path.dirname(os.path.normpath(found)), target_real)
        if inside_target:
            listed_realpaths.add(real_found)
        if not os.path.isfile(real_found):
            errors.append(f"listed path is not a regular file: {raw_rel}")
            continue
        if check_hashes:
            got_sha = _sha256_file(Path(real_found))
            if got_sha != want_sha:
                hash_mismatches.append(
                    {
                        "path": raw_rel,
                        "expected_prefix": want_sha[:12],
                        "actual_prefix": got_sha[:12],
                    }
                )
            elif inside_target:
                verified_count += 1
        elif inside_target:
            verified_count += 1

    unlisted_binaries: list[str] = []
    objcopy_leftovers: list[str] = []
    replaced_aliases: list[dict[str, Any]] = []
    symlink_issues: list[dict[str, Any]] = []

    payload_names = sorted(os.listdir(payload_dir)) if payload_dir.is_dir() else []
    regular_payload = [
        name
        for name in payload_names
        if not (payload_dir / name).is_symlink() and (payload_dir / name).is_file()
    ]
    for name in regular_payload:
        if name == "SHA256SUMS":
            continue
        abs_entry = payload_dir / name
        real_entry = os.path.realpath(str(abs_entry))
        if real_entry not in listed_realpaths:
            if name.startswith("."):
                warnings.append(f"unlisted dotfile: {rel_prefix}{name}")
            elif _is_objcopy_leftover(name):
                objcopy_leftovers.append(f"{rel_prefix}{name}")
            else:
                unlisted_binaries.append(f"{rel_prefix}{name}")
        if _SO_ALIAS_RE.match(name):
            siblings = [
                other
                for other in regular_payload
                if other.startswith(f"{name}.")
                and _VERSION_SUFFIX_RE.match(other[len(name) + 1 :]) is not None
            ]
            if siblings:
                replaced_aliases.append({"file": f"{rel_prefix}{name}", "versioned_siblings": siblings})

    for name in payload_names:
        entry = payload_dir / name
        if not entry.is_symlink():
            continue
        link_target = os.readlink(entry)
        if "/" in link_target:
            symlink_issues.append(
                {"symlink": f"{rel_prefix}{name}", "target": link_target, "issue": "non_basename_target"}
            )
        elif not entry.exists():
            symlink_issues.append(
                {"symlink": f"{rel_prefix}{name}", "target": link_target, "issue": "dangling"}
            )
        elif os.path.realpath(str(entry)) not in listed_realpaths:
            symlink_issues.append(
                {
                    "symlink": f"{rel_prefix}{name}",
                    "target": link_target,
                    "issue": "resolves_to_unlisted_file",
                }
            )

    if missing_files:
        errors.append(f"{len(missing_files)} listed file(s) missing")
    if hash_mismatches:
        errors.append(f"{len(hash_mismatches)} hash mismatch(es)")
    if unlisted_binaries:
        errors.append(f"{len(unlisted_binaries)} unlisted file(s)")
    if replaced_aliases:
        errors.append(f"{len(replaced_aliases)} replaced .so alias(es)")
    if symlink_issues:
        errors.append(f"{len(symlink_issues)} symlink issue(s)")

    return {
        "ok": len(errors) == 0,
        "present": True,
        "sums_path": str(sums_path),
        "hashes_checked": check_hashes,
        "listed_count": len(rows),
        "verified_count": verified_count,
        "missing_files": missing_files,
        "hash_mismatches": hash_mismatches,
        "unlisted_binaries": unlisted_binaries,
        "objcopy_leftovers": objcopy_leftovers,
        "replaced_aliases": replaced_aliases,
        "symlink_issues": symlink_issues,
        "malformed_lines": malformed_lines,
        "warnings": warnings,
        "errors": errors,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.pending")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, path)


def write_build_sums(
    build_dir: Path,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    store_root: Path | None = None,
) -> dict[str, Any]:
    """Write `<build_dir>/SHA256SUMS` fail-closed and verify round-trip."""
    if not build_dir.exists() or not build_dir.is_dir():
        raise SumsRefusalError(f"build directory does not exist or is not a directory: {build_dir}")

    is_protected, protection_reason = classify_protection(build_dir, store_root=store_root)
    if is_protected:
        raise SumsRefusalError(f"refusing protected target ({protection_reason}): {build_dir}")

    existing = _find_existing_sums(build_dir)
    if existing is not None and not overwrite:
        raise SumsRefusalError(f"refusing to overwrite existing SHA256SUMS without --overwrite: {existing}")

    if not dry_run and not os.access(build_dir, os.W_OK):
        raise SumsRefusalError(f"build directory is not writable: {build_dir}")

    anomalies = scan_build_anomalies(build_dir)
    if anomalies["replaced_aliases"]:
        raise SumsRefusalError(
            f"refusing build with replaced .so alias(es): {anomalies['replaced_aliases']}"
        )
    if anomalies["symlink_issues"]:
        raise SumsRefusalError(
            f"refusing build with symlink issue(s): {anomalies['symlink_issues']}"
        )

    payload_dir, rel_prefix, entries, excluded_leftovers = compute_intended_entries(build_dir)
    if not entries:
        raise SumsRefusalError(f"no regular payload files to hash in {payload_dir}")

    lines = [f"{_sha256_file(abs_path)}  {rel_path}" for rel_path, abs_path in entries]
    manifest_text = "\n".join(lines) + "\n"
    sums_path = build_dir / "SHA256SUMS"

    if dry_run:
        return {
            "build_id": build_dir.name,
            "build_dir": str(build_dir),
            "sums_path": str(sums_path),
            "dry_run": True,
            "wrote": False,
            "file_count": len(entries),
            "rel_prefix": rel_prefix,
            "objcopy_leftovers": anomalies["objcopy_leftovers"],
            "excluded_leftovers": excluded_leftovers,
            "dotfiles": anomalies["dotfiles"],
        }

    _atomic_write_text(sums_path, manifest_text)
    verification = verify_sha256sums(build_dir, check_hashes=True)
    # Every row written must exist, hash-match, and pass symlink checks; unlisted
    # leftovers excluded from SHA256SUMS remain flagged rather than deleted.
    if (
        verification["missing_files"]
        or verification["hash_mismatches"]
        or verification["malformed_lines"]
        or verification["symlink_issues"]
        or verification["replaced_aliases"]
        or verification["verified_count"] != len(entries)
    ):
        raise SumsRefusalError(
            f"post-write round-trip verification failed for {sums_path}: {verification['errors']}"
        )

    return {
        "build_id": build_dir.name,
        "build_dir": str(build_dir),
        "sums_path": str(sums_path),
        "dry_run": False,
        "wrote": True,
        "file_count": len(entries),
        "rel_prefix": rel_prefix,
        "sums_sha256": _sha256_file(sums_path),
        "verification": verification,
        "objcopy_leftovers": anomalies["objcopy_leftovers"],
        "excluded_leftovers": excluded_leftovers,
        "dotfiles": anomalies["dotfiles"],
    }


def audit_and_backfill(
    builds_root: Path,
    *,
    backfill_missing: bool = False,
    store_root: Path | None = None,
    check_existing_hashes: bool = True,
) -> dict[str, Any]:
    """Audit all build directories under builds_root; optionally backfill missing SHA256SUMS."""
    if not builds_root.is_dir():
        raise SumsRefusalError(f"builds root is not a directory: {builds_root}")

    resolved_store = store_root
    if resolved_store is None and builds_root.name == "builds":
        resolved_store = builds_root.parent

    entries = sorted(os.listdir(builds_root))
    non_dir_count = 0
    records: list[dict[str, Any]] = []

    counts: dict[str, int] = {
        "total_build_dirs": 0,
        "non_dir_entries_ignored": 0,
        "production_protected": 0,
        "existing_total": 0,
        "existing_verified": 0,
        "existing_with_findings": 0,
        "missing_total": 0,
        "would_backfill": 0,
        "backfilled": 0,
        "read_only_skipped": 0,
        "skipped_invalid_layout": 0,
        "backfill_failed": 0,
        "builds_with_objcopy_leftovers": 0,
        "objcopy_leftovers_total": 0,
        "builds_with_unlisted_binaries": 0,
    }

    for name in entries:
        build_dir = builds_root / name
        if build_dir.is_symlink() or not build_dir.is_dir():
            non_dir_count += 1
            continue

        counts["total_build_dirs"] += 1
        writable = os.access(build_dir, os.W_OK)
        is_protected, protection_reason = classify_protection(build_dir, store_root=resolved_store)
        if is_protected:
            counts["production_protected"] += 1

        anomalies = scan_build_anomalies(build_dir)
        existing_sums = _find_existing_sums(build_dir)

        rec: dict[str, Any] = {
            "build_id": name,
            "writable": writable,
            "protected": is_protected,
            "protection_reason": protection_reason,
            "has_sums": existing_sums is not None,
            "objcopy_leftovers": anomalies["objcopy_leftovers"],
            "replaced_aliases": anomalies["replaced_aliases"],
            "symlink_issues": anomalies["symlink_issues"],
            "dotfiles": anomalies["dotfiles"],
        }

        if existing_sums is not None:
            counts["existing_total"] += 1
            verification = verify_sha256sums(build_dir, check_hashes=check_existing_hashes)
            rec["sums_path"] = str(existing_sums)
            rec["verification"] = {
                "ok": verification["ok"],
                "hashes_checked": check_existing_hashes,
                "listed_count": verification["listed_count"],
                "verified_count": verification["verified_count"],
                "missing_files": verification["missing_files"],
                "hash_mismatches": verification["hash_mismatches"],
                "unlisted_binaries": verification["unlisted_binaries"],
                "errors": verification["errors"],
            }
            if verification["unlisted_binaries"]:
                counts["builds_with_unlisted_binaries"] += 1
            if verification["ok"]:
                counts["existing_verified"] += 1
            else:
                counts["existing_with_findings"] += 1

            if is_protected:
                rec["disposition"] = "production_protected"
            elif verification["ok"]:
                rec["disposition"] = "existing_verified"
            else:
                rec["disposition"] = "existing_with_findings"
        else:
            counts["missing_total"] += 1
            if is_protected:
                rec["disposition"] = "production_protected"
            elif not writable:
                counts["read_only_skipped"] += 1
                rec["disposition"] = "read_only_skipped"
            elif anomalies["replaced_aliases"] or anomalies["symlink_issues"]:
                counts["skipped_invalid_layout"] += 1
                rec["disposition"] = "skipped_invalid_layout"
            else:
                _, rel_prefix, intended, excluded = compute_intended_entries(build_dir)
                if not intended:
                    counts["skipped_invalid_layout"] += 1
                    rec["disposition"] = "skipped_invalid_layout"
                elif not backfill_missing:
                    counts["would_backfill"] += 1
                    rec["disposition"] = "would_backfill"
                    rec["planned_file_count"] = len(intended)
                    rec["rel_prefix"] = rel_prefix
                    rec["excluded_leftovers"] = excluded
                else:
                    try:
                        written = write_build_sums(
                            build_dir,
                            overwrite=False,
                            dry_run=False,
                            store_root=resolved_store,
                        )
                    except SumsRefusalError as exc:
                        counts["backfill_failed"] += 1
                        rec["disposition"] = "backfill_failed"
                        rec["error"] = str(exc)
                    else:
                        counts["backfilled"] += 1
                        rec["disposition"] = "backfilled"
                        rec["sums_path"] = written["sums_path"]
                        rec["sums_sha256"] = written["sums_sha256"]
                        rec["file_count"] = written["file_count"]
                        rec["excluded_leftovers"] = written["excluded_leftovers"]
                        rec["round_trip_verified"] = True

        leftover_count = len(anomalies["objcopy_leftovers"])
        if leftover_count > 0:
            counts["builds_with_objcopy_leftovers"] += 1
            counts["objcopy_leftovers_total"] += leftover_count

        records.append(rec)

    counts["non_dir_entries_ignored"] = non_dir_count
    return {
        "schema": SCHEMA,
        "generated_at_utc": _now_utc_iso(),
        "builds_root": str(builds_root),
        "store_root": str(resolved_store) if resolved_store is not None else None,
        "mode": "backfill_missing" if backfill_missing else "dry_run_audit",
        "check_existing_hashes": check_existing_hashes,
        "counts": counts,
        "builds": records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fail-closed SHA256SUMS writer and audit/backfill tool for kernel store builds."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--build-dir", type=Path, help="Stage/write SHA256SUMS for a single build directory.")
    target.add_argument("--audit-all", type=Path, help="Audit all build directories under a builds root.")
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Optional kernel store root containing production/ and archive/ symlinks.",
    )
    parser.add_argument(
        "--backfill-missing",
        action="store_true",
        help="Write SHA256SUMS for writable non-production build dirs lacking one (audit mode only).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute SHA256SUMS plan without writing files (default for --audit-all unless --backfill-missing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing SHA256SUMS in --build-dir mode (still refuses protected builds).",
    )
    parser.add_argument(
        "--skip-existing-hashes",
        action="store_true",
        help="In --audit-all mode, verify structure of existing SHA256SUMS without re-hashing existing files.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON output atomically.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.build_dir is not None:
            if args.backfill_missing:
                raise SumsRefusalError("--backfill-missing is only valid with --audit-all")
            result = write_build_sums(
                args.build_dir,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                store_root=args.store_root,
            )
        else:
            if args.overwrite:
                raise SumsRefusalError("--overwrite is refused in --audit-all mode")
            backfill = bool(args.backfill_missing) and not bool(args.dry_run)
            result = audit_and_backfill(
                args.audit_all,
                backfill_missing=backfill,
                store_root=args.store_root,
                check_existing_hashes=not args.skip_existing_hashes,
            )
    except SumsRefusalError as exc:
        err_payload = {
            "schema": SCHEMA,
            "status": "REFUSED",
            "error": str(exc),
        }
        print(json.dumps(err_payload, indent=2), file=sys.stderr)
        return 2

    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(args.json_out, rendered)
    print(rendered, end="")

    if args.audit_all is not None and result["counts"]["backfill_failed"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
