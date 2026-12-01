#!/usr/bin/env python3
"""Split-storage W5s native evidence retention within the unchanged RAID metadata cap.

Why this exists:
  `w5s-retention-r3` (`akagg-w5s-retention-r3-20261105`) completed its native census
  (`native_rc=0`, `first_request_ok=true`, `cleanup_verified=true`) and failed in
  `retain_native.retain()` with:
      ValueError('complete native retention exceeds unchanged RAID metadata cap')

  Root cause (split-storage accounting bug + redundant payload + un-pruned metadata dir):
  1. `storage_custody.py` splits storage across RAID (`METADATA_CAP = 128 MiB`) and
     Micron (`NATIVE_OUTPUT_CAP = 6 GiB`). `retain_native.py` nonetheless summed
     every regular file in the Micron run root (`total`) and required copying all
     of it onto RAID under `total + tree_bytes(packet) + 1 MiB <= 128 MiB`.
  2. The Micron run root contains bulk logs/traces (`*.log`, `*.native-trace.log`,
     `*.capture.jsonl`) plus exact duplicates (`*.evidence.log` = `.log` +
     `.native-trace.log`; `evidence/<sha256>` re-copies of `SOURCES.sha256` files).
  3. The RAID packet directory itself held ~33.32 MiB (`34,934,274` bytes, ~28.71 MiB
     in an un-pruned `producer/` copy), leaving ~93.68 MiB under `128 MiB`.

Fix:
  Keep `METADATA_CAP = 128 MiB` and `NATIVE_OUTPUT_CAP = 6 GiB` unchanged.
  Classify Micron regular files into:
    - `core_metadata`: `SUMMARY.json`, referenced `native_record`, `.belief.jsonl`,
      top-level result/custody JSON receipts, and `*.foreign-load.jsonl`. These are
      copied to RAID (`packet/retained-native/<run>/`), fsynced, and SHA-256 verified;
      if `core_metadata` + existing RAID packet + manifest reserve > `METADATA_CAP`,
      fail closed visibly.
    - `optional_metadata`: small non-duplicate metadata (e.g. `*.requests.json`)
      copied to RAID only when it fits within remaining RAID headroom; otherwise
      retained by SHA-256 on Micron.
    - `redundant_duplicate`: `native-full/out/*/evidence/*` (already sealed by
      `SOURCES.sha256`) and `*.evidence.log` (concatenation of `.log` + `.native-trace.log`).
      Never copied to RAID; SHA-256 + identity recorded in `RETENTION.json`.
    - `bulk_native`: `*.log`, `*.native-trace.log`, `*.capture.jsonl`, `work.log`, or
      large raw outputs. Never copied to RAID; SHA-256 + size + identity recorded in
      `RETENTION.json` while originals remain untouched on Micron.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Callable

SCHEMA = "epyc.w5s.retention_manifest.v2"
METADATA_CAP_BYTES = 128 * 1024 * 1024
NATIVE_OUTPUT_CAP_BYTES = 6 * 1024 * 1024 * 1024
MANIFEST_RESERVE_BYTES = 1 * 1024 * 1024
DEFAULT_OPTIONAL_FILE_CAP_BYTES = 4 * 1024 * 1024

TIER_CORE = "core_metadata"
TIER_OPTIONAL = "optional_metadata"
TIER_DUPLICATE = "redundant_duplicate"
TIER_BULK = "bulk_native"

_TOP_LEVEL_CORE_NAMES = frozenset({
    "WORK-RESULT.json",
    "watch-result.json",
    "result.json",
    "SMOKE-PROFILE.json",
    "REQUEST-SUBMITTED.json",
    "entry-facts.json",
    "out-pre-eviction.json",
    "LAST-RESULT",
    "COMPLETE",
})


@dataclass(frozen=True)
class NativeEntry:
    relpath: str
    path: Path
    size: int
    tier: str
    reason: str
    identity: tuple[int, ...]


@dataclass(frozen=True)
class RetentionPlan:
    metadata_cap_bytes: int
    native_cap_bytes: int
    existing_packet_bytes: int
    manifest_reserve_bytes: int
    available_raid_bytes: int
    total_native_bytes: int
    core_raid_bytes: int
    optional_raid_bytes: int
    planned_raid_copy_bytes: int
    skipped_duplicate_bytes: int
    micron_only_bytes: int
    copied_entries: tuple[NativeEntry, ...]
    micron_entries: tuple[NativeEntry, ...]
    admissible: bool
    refusal_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata_cap_bytes": self.metadata_cap_bytes,
            "native_cap_bytes": self.native_cap_bytes,
            "existing_packet_bytes": self.existing_packet_bytes,
            "manifest_reserve_bytes": self.manifest_reserve_bytes,
            "available_raid_bytes": self.available_raid_bytes,
            "total_native_bytes": self.total_native_bytes,
            "core_raid_bytes": self.core_raid_bytes,
            "optional_raid_bytes": self.optional_raid_bytes,
            "planned_raid_copy_bytes": self.planned_raid_copy_bytes,
            "skipped_duplicate_bytes": self.skipped_duplicate_bytes,
            "micron_only_bytes": self.micron_only_bytes,
            "copied_count": len(self.copied_entries),
            "micron_only_count": len(self.micron_entries),
            "admissible": self.admissible,
            "refusal_reason": self.refusal_reason,
        }


def file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
        info.st_uid,
    )


def tree_bytes(root: Path, cap: int | None = None, *, exclude_rel_prefix: str | None = None) -> int:
    """Sum regular-file sizes under `root`, refusing non-regular/symlink entries."""
    total = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if exclude_rel_prefix and (rel == exclude_rel_prefix or rel.startswith(exclude_rel_prefix + "/")):
            continue
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"unsafe non-regular entry in tree: {rel}")
        total += info.st_size
        if cap is not None and total > cap:
            return total
    return total


def _sha256_verified(path: Path, expected_identity: tuple[int, ...] | None = None) -> tuple[str, tuple[int, ...]]:
    before = path.lstat()
    ident_before = file_identity(before)
    if expected_identity is not None and ident_before != expected_identity:
        raise ValueError(f"source identity changed before read: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if file_identity(os.fstat(fd)) != ident_before:
            raise ValueError(f"source identity changed on open: {path}")
        with os.fdopen(fd, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except BaseException:
        raise
    after = path.lstat()
    if file_identity(after) != ident_before:
        raise ValueError(f"source changed while hashing: {path}")
    return digest, ident_before


def _validate_native_run_root(root: Path, *, uid: int) -> tuple[Path, Path]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("native run missing or symlinked")
    root_info = root.lstat()
    if root_info.st_uid != uid or root_info.st_mode & 0o077:
        raise ValueError("native root not private and owned")
    summaries = sorted((root / "native-full" / "out").glob("*/SUMMARY.json"))
    if len(summaries) != 1:
        raise ValueError("one native SUMMARY required")
    summary_path = summaries[0]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_native = summary.get("native_record", "")
    if not raw_native:
        raise ValueError("observed native record required")
    native_path = Path(raw_native)
    if not native_path.is_absolute():
        native_path = (summary_path.parent / native_path)
    resolved_root = root.resolve(strict=True)
    resolved_native = native_path.resolve(strict=True)
    resolved_native.relative_to(resolved_root)
    if summary.get("state") != "OBSERVED" or not resolved_native.is_file():
        raise ValueError("observed native record required")
    return summary_path.resolve(strict=True), resolved_native


def classify_native_entry(
    relpath: str,
    size: int,
    *,
    summary_rel: str,
    native_record_rel: str,
    existing_relpaths: set[str],
    optional_file_cap_bytes: int = DEFAULT_OPTIONAL_FILE_CAP_BYTES,
) -> tuple[str, str]:
    """Classify one Micron native run entry into RAID-copied vs Micron-hashed tier."""
    name = Path(relpath).name
    parts = Path(relpath).parts

    if relpath == summary_rel:
        return TIER_CORE, "observed_summary"
    if relpath == native_record_rel:
        return TIER_CORE, "observed_native_record"
    if relpath == Path(native_record_rel).with_suffix(".belief.jsonl").as_posix():
        return TIER_CORE, "belief_sidecar"
    if len(parts) == 1 and name in _TOP_LEVEL_CORE_NAMES:
        return TIER_CORE, "run_receipt"
    if len(parts) == 2 and parts[0] == "native-full" and name in _TOP_LEVEL_CORE_NAMES:
        return TIER_CORE, "native_full_receipt"
    if name.endswith(".foreign-load.jsonl"):
        return TIER_CORE, "foreign_load_intervals"

    # Write-time source evidence cache duplicates sealed SOURCES.sha256 / build_sources.
    if len(parts) >= 4 and parts[0] == "native-full" and parts[1] == "out" and parts[3] == "evidence":
        return TIER_DUPLICATE, "duplicates_sealed_sources_evidence_cache"

    # ServerProbe writes `<tag>.evidence.log` as `<tag>.log + '\n' + <tag>.native-trace.log`.
    if name.endswith(".evidence.log"):
        stem = relpath[: -len(".evidence.log")]
        if f"{stem}.log" in existing_relpaths and f"{stem}.native-trace.log" in existing_relpaths:
            return TIER_DUPLICATE, "duplicates_server_and_native_trace_logs"
        return TIER_BULK, "combined_evidence_log"

    if name == "work.log" or name.endswith((".log", ".native-trace.log", ".capture.jsonl")):
        return TIER_BULK, "bulk_trace_or_log_kept_on_micron"

    if name.endswith(".requests.json") or size <= optional_file_cap_bytes:
        if size > optional_file_cap_bytes:
            return TIER_BULK, "optional_metadata_exceeds_per_file_carry_limit"
        return TIER_OPTIONAL, "compact_metadata"

    return TIER_BULK, "exceeds_per_file_carry_limit"


def plan_retention(
    root: Path,
    packet: Path,
    *,
    metadata_cap_bytes: int = METADATA_CAP_BYTES,
    native_cap_bytes: int = NATIVE_OUTPUT_CAP_BYTES,
    manifest_reserve_bytes: int = MANIFEST_RESERVE_BYTES,
    optional_file_cap_bytes: int = DEFAULT_OPTIONAL_FILE_CAP_BYTES,
    include_optional_within_cap: bool = True,
    packet_bytes_override: int | None = None,
) -> RetentionPlan:
    """Compute a deterministic, fail-closed split-storage retention plan."""
    root = Path(root)
    packet = Path(packet)
    uid = os.getuid()
    summary_abs, native_abs = _validate_native_run_root(root, uid=uid)
    resolved_root = root.resolve(strict=True)
    summary_rel = summary_abs.relative_to(resolved_root).as_posix()
    native_record_rel = native_abs.relative_to(resolved_root).as_posix()

    raw_items: list[tuple[str, Path, int, tuple[int, ...]]] = []
    total_native_bytes = 0
    for path in sorted([root, *root.rglob("*")]):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) and not stat.S_ISREG(info.st_mode):
            raise ValueError("native nonregular entry refused")
        if info.st_uid != uid or info.st_mode & 0o077:
            raise ValueError("native entry not private and owned")
        if stat.S_ISDIR(info.st_mode):
            continue
        rel = path.relative_to(root).as_posix()
        total_native_bytes += info.st_size
        raw_items.append((rel, path, info.st_size, file_identity(info)))

    existing_relpaths = {rel for rel, _, _, _ in raw_items}
    existing_packet_bytes = (
        packet_bytes_override
        if packet_bytes_override is not None
        else tree_bytes(packet, exclude_rel_prefix=f"retained-native/{root.name}")
    )
    available_raid_bytes = metadata_cap_bytes - existing_packet_bytes - manifest_reserve_bytes

    core_entries: list[NativeEntry] = []
    optional_entries: list[NativeEntry] = []
    micron_entries: list[NativeEntry] = []
    skipped_duplicate_bytes = 0

    for rel, path, size, ident in raw_items:
        tier, reason = classify_native_entry(
            rel,
            size,
            summary_rel=summary_rel,
            native_record_rel=native_record_rel,
            existing_relpaths=existing_relpaths,
            optional_file_cap_bytes=optional_file_cap_bytes,
        )
        entry = NativeEntry(relpath=rel, path=path, size=size, tier=tier, reason=reason, identity=ident)
        if tier == TIER_CORE:
            core_entries.append(entry)
        elif tier == TIER_OPTIONAL:
            optional_entries.append(entry)
        else:
            if tier == TIER_DUPLICATE:
                skipped_duplicate_bytes += size
            micron_entries.append(entry)

    core_raid_bytes = sum(entry.size for entry in core_entries)
    copied_entries = list(core_entries)
    optional_raid_bytes = 0

    if available_raid_bytes >= core_raid_bytes and include_optional_within_cap:
        remaining = available_raid_bytes - core_raid_bytes
        # Deterministic packing: smallest optional entries first, tie-broken by relpath.
        for entry in sorted(optional_entries, key=lambda item: (item.size, item.relpath)):
            if entry.size <= remaining:
                copied_entries.append(entry)
                optional_raid_bytes += entry.size
                remaining -= entry.size
            else:
                micron_entries.append(
                    NativeEntry(
                        relpath=entry.relpath,
                        path=entry.path,
                        size=entry.size,
                        tier=entry.tier,
                        reason="deferred_to_micron_raid_budget_full",
                        identity=entry.identity,
                    )
                )
    else:
        for entry in optional_entries:
            micron_entries.append(
                NativeEntry(
                    relpath=entry.relpath,
                    path=entry.path,
                    size=entry.size,
                    tier=entry.tier,
                    reason="deferred_to_micron_raid_budget_full",
                    identity=entry.identity,
                )
            )

    copied_entries.sort(key=lambda item: item.relpath)
    micron_entries.sort(key=lambda item: item.relpath)
    planned_raid_copy_bytes = core_raid_bytes + optional_raid_bytes
    micron_only_bytes = sum(entry.size for entry in micron_entries)

    refusal_reason: str | None = None
    if total_native_bytes > native_cap_bytes:
        refusal_reason = (
            f"native output {total_native_bytes} bytes exceeds Micron native cap {native_cap_bytes}"
        )
    elif available_raid_bytes < 0:
        refusal_reason = (
            f"existing RAID packet ({existing_packet_bytes} bytes) + manifest reserve "
            f"({manifest_reserve_bytes} bytes) exceeds RAID metadata cap ({metadata_cap_bytes} bytes)"
        )
    elif core_raid_bytes > available_raid_bytes:
        refusal_reason = (
            f"required core native metadata ({core_raid_bytes} bytes) exceeds remaining "
            f"RAID metadata headroom ({available_raid_bytes} bytes of {metadata_cap_bytes})"
        )

    return RetentionPlan(
        metadata_cap_bytes=metadata_cap_bytes,
        native_cap_bytes=native_cap_bytes,
        existing_packet_bytes=existing_packet_bytes,
        manifest_reserve_bytes=manifest_reserve_bytes,
        available_raid_bytes=available_raid_bytes,
        total_native_bytes=total_native_bytes,
        core_raid_bytes=core_raid_bytes,
        optional_raid_bytes=optional_raid_bytes,
        planned_raid_copy_bytes=planned_raid_copy_bytes,
        skipped_duplicate_bytes=skipped_duplicate_bytes,
        micron_only_bytes=micron_only_bytes,
        copied_entries=tuple(copied_entries),
        micron_entries=tuple(micron_entries),
        admissible=refusal_reason is None,
        refusal_reason=refusal_reason,
    )


def verify_manifest(
    target: Path,
    manifest: Path,
    original_root: Path,
    expected_payload: dict[str, Any],
) -> bool:
    """Reopen the durable manifest and verify archived RAID files plus budget invariants."""
    with manifest.open("r", encoding="utf-8") as stream:
        recorded = json.load(stream)
    if recorded != expected_payload:
        raise ValueError("retention manifest content mismatch")
    if recorded.get("schema") != SCHEMA or recorded.get("original_root") != str(original_root):
        raise ValueError("retention manifest header mismatch")

    expected: dict[str, dict[str, Any]] = {}
    for row in recorded["files"]:
        rel_str = row.get("path", "")
        rel = Path(rel_str)
        if rel.is_absolute() or not rel.parts or ".." in rel.parts or rel_str in expected:
            raise ValueError("unsafe or duplicate retention manifest path")
        expected[rel_str] = row

    observed: dict[str, Path] = {}
    for path in target.rglob("*"):
        if path == manifest:
            continue
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("nonregular archived entry")
        observed[path.relative_to(target).as_posix()] = path

    if set(observed) != set(expected):
        raise ValueError("retention manifest file set mismatch")

    for rel_str, path in observed.items():
        row = expected[rel_str]
        if path.stat().st_size != row.get("bytes"):
            raise ValueError("retained archive size mismatch: " + rel_str)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row.get("sha256"):
            raise ValueError("retained archive hash mismatch: " + rel_str)

    seen_micron: set[str] = set()
    for row in recorded["micron_hashed_files"]:
        rel_str = row.get("path", "")
        rel = Path(rel_str)
        if (
            rel.is_absolute()
            or not rel.parts
            or ".." in rel.parts
            or rel_str in expected
            or rel_str in seen_micron
        ):
            raise ValueError("unsafe or duplicate micron manifest path")
        seen_micron.add(rel_str)
        sha = row.get("sha256", "")
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            raise ValueError("invalid micron file sha256: " + rel_str)

    budget = recorded["budget"]
    manifest_size = manifest.stat().st_size
    if (
        budget["existing_packet_bytes"] + budget["copied_raid_bytes"] + manifest_size
        > budget["metadata_cap_bytes"]
    ):
        raise ValueError("retained RAID archive plus manifest exceeds metadata cap")
    if budget["total_native_bytes"] > budget["native_cap_bytes"]:
        raise ValueError("native output exceeds Micron native cap")
    return True


def retain_split_storage(
    root: Path,
    packet: Path,
    *,
    storage_check: Callable[[], Any] | None = None,
    metadata_cap_bytes: int = METADATA_CAP_BYTES,
    native_cap_bytes: int = NATIVE_OUTPUT_CAP_BYTES,
    manifest_reserve_bytes: int = MANIFEST_RESERVE_BYTES,
    optional_file_cap_bytes: int = DEFAULT_OPTIONAL_FILE_CAP_BYTES,
    include_optional_within_cap: bool = True,
    packet_bytes_override: int | None = None,
) -> dict[str, Any]:
    """Copy core RAID metadata within `METADATA_CAP_BYTES` and hash-pin bulk Micron files."""
    root = Path(root)
    packet = Path(packet)
    if storage_check is not None:
        storage_check()

    plan = plan_retention(
        root,
        packet,
        metadata_cap_bytes=metadata_cap_bytes,
        native_cap_bytes=native_cap_bytes,
        manifest_reserve_bytes=manifest_reserve_bytes,
        optional_file_cap_bytes=optional_file_cap_bytes,
        include_optional_within_cap=include_optional_within_cap,
        packet_bytes_override=packet_bytes_override,
    )
    if not plan.admissible:
        raise ValueError(plan.refusal_reason or "retention plan refused")

    target = packet / "retained-native" / root.name
    target.mkdir(mode=0o700, parents=True, exist_ok=False)

    copied_rows: list[dict[str, Any]] = []
    micron_rows: list[dict[str, Any]] = []

    try:
        for entry in plan.copied_entries:
            source = entry.path
            dest = target / entry.relpath
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            before = source.lstat()
            if file_identity(before) != entry.identity:
                raise ValueError("source identity changed before copy")
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as src, dest.open("xb") as dst:
                if file_identity(os.fstat(src.fileno())) != entry.identity:
                    raise ValueError("source identity changed before copy")
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            original_digest, _ = _sha256_verified(source, expected_identity=entry.identity)
            with dest.open("rb") as dst:
                copied_digest = hashlib.file_digest(dst, "sha256").hexdigest()
            if copied_digest != original_digest:
                raise ValueError("retention byte mismatch")
            copied_rows.append(
                {
                    "path": entry.relpath,
                    "bytes": entry.size,
                    "sha256": copied_digest,
                    "tier": entry.tier,
                    "reason": entry.reason,
                }
            )

        for entry in plan.micron_entries:
            digest, _ = _sha256_verified(entry.path, expected_identity=entry.identity)
            micron_rows.append(
                {
                    "path": entry.relpath,
                    "bytes": entry.size,
                    "sha256": digest,
                    "tier": entry.tier,
                    "reason": entry.reason,
                    "location": "micron_original_unmoved",
                }
            )

        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "original_root": str(root),
            "files": copied_rows,
            "micron_hashed_files": micron_rows,
            "bytes": plan.planned_raid_copy_bytes,
            "micron_only_bytes": plan.micron_only_bytes,
            "total_native_bytes": plan.total_native_bytes,
            "budget": {
                "metadata_cap_bytes": plan.metadata_cap_bytes,
                "native_cap_bytes": plan.native_cap_bytes,
                "existing_packet_bytes": plan.existing_packet_bytes,
                "manifest_reserve_bytes": plan.manifest_reserve_bytes,
                "copied_raid_bytes": plan.planned_raid_copy_bytes,
                "skipped_duplicate_bytes": plan.skipped_duplicate_bytes,
                "micron_only_bytes": plan.micron_only_bytes,
                "total_native_bytes": plan.total_native_bytes,
            },
        }
        encoded = json.dumps(payload, sort_keys=True)
        if (
            plan.existing_packet_bytes + plan.planned_raid_copy_bytes + len(encoded.encode("utf-8"))
            > plan.metadata_cap_bytes
        ):
            raise ValueError("serialized retention manifest exceeds RAID metadata cap")

        manifest = target / "RETENTION.json"
        with manifest.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())

        verify_manifest(target, manifest, root, payload)

        for directory in sorted(
            [target, *[q for q in target.rglob("*") if q.is_dir()]],
            key=lambda q: len(q.parts),
            reverse=True,
        ):
            fd = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        fd = os.open(target.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

        return {
            "schema": SCHEMA,
            "root": str(target),
            "manifest": str(manifest),
            "files": len(copied_rows),
            "micron_hashed_files": len(micron_rows),
            "bytes": plan.planned_raid_copy_bytes,
            "micron_only_bytes": plan.micron_only_bytes,
            "total_native_bytes": plan.total_native_bytes,
            "budget": payload["budget"],
        }
    except BaseException:
        # Retain incomplete archive for diagnosis, never delete source evidence.
        raise
