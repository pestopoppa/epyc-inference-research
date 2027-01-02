#!/usr/bin/env python3
"""Standalone packet-level W5s retention driver built on `w5s_retention.py`.

Caps stay unchanged (RAID 128 MiB, Micron 6 GiB); inflation is refused. Zero GPU use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w5s_retention as wr  # noqa: E402

METADATA_CAP_BYTES = wr.METADATA_CAP_BYTES
NATIVE_OUTPUT_CAP_BYTES = wr.NATIVE_OUTPUT_CAP_BYTES
MANIFEST_RESERVE_BYTES = wr.MANIFEST_RESERVE_BYTES
RECEIPT_SCHEMA = "epyc.w5s.retain_packet_receipt.v1"
RECEIPT_NAME = "W5S-RETAIN-PACKET-RECEIPT.json"
OVERSIZED_SUBTREE_BYTES = 8 * 1024 * 1024
RETAINED_DIR = "retained-native"


def _check_caps(metadata_cap_bytes: int, native_cap_bytes: int) -> None:
    if metadata_cap_bytes > METADATA_CAP_BYTES:
        raise ValueError(
            f"refusing RAID metadata cap inflation: {metadata_cap_bytes} > {METADATA_CAP_BYTES}"
        )
    if native_cap_bytes > NATIVE_OUTPUT_CAP_BYTES:
        raise ValueError(
            f"refusing Micron native cap inflation: {native_cap_bytes} > {NATIVE_OUTPUT_CAP_BYTES}"
        )


def _top_level_sizes(packet: Path, exclude_run: str | None) -> dict[str, int]:
    sizes: dict[str, int] = {}
    skip = f"{RETAINED_DIR}/{exclude_run}" if exclude_run else None
    for child in sorted(packet.iterdir()):
        info = child.lstat()
        if stat.S_ISDIR(info.st_mode):
            if child.name == RETAINED_DIR and skip:
                total = 0
                for sub in sorted(child.iterdir()):
                    if sub.name != exclude_run:
                        total += wr.tree_bytes(sub) if sub.is_dir() else sub.lstat().st_size
                sizes[child.name + "/"] = total
            else:
                sizes[child.name + "/"] = wr.tree_bytes(child)
        elif stat.S_ISREG(info.st_mode):
            sizes[child.name] = info.st_size
        else:
            raise ValueError(f"unsafe non-regular entry in packet: {child.name}")
    return sizes


def audit_packet_headroom(
    packet_dir: Path,
    metadata_cap_bytes: int = METADATA_CAP_BYTES,
    manifest_reserve_bytes: int = MANIFEST_RESERVE_BYTES,
    *,
    exclude_run: str | None = None,
) -> dict[str, Any]:
    """Per-top-level RAID packet sizes + exact headroom; fails closed if already over cap."""
    packet = Path(packet_dir)
    if packet.is_symlink() or not packet.is_dir():
        raise ValueError("packet dir missing or symlinked")
    _check_caps(metadata_cap_bytes, NATIVE_OUTPUT_CAP_BYTES)
    sizes = _top_level_sizes(packet, exclude_run)
    total = sum(sizes.values())
    headroom = metadata_cap_bytes - total - manifest_reserve_bytes
    oversized = sorted(k for k, v in sizes.items() if v >= OVERSIZED_SUBTREE_BYTES)
    report = {
        "packet_dir": str(packet),
        "metadata_cap_bytes": metadata_cap_bytes,
        "manifest_reserve_bytes": manifest_reserve_bytes,
        "existing_packet_bytes": total,
        "top_level_bytes": sizes,
        "unpruned_producer_bytes": sizes.get("producer/", 0),
        "oversized_subtrees": oversized,
        "remaining_headroom_bytes": headroom,
    }
    if headroom < 0:
        hint = ""
        if "producer/" in sizes:
            hint = f"; un-pruned producer/ holds {sizes['producer/']} bytes"
        raise ValueError(
            f"existing RAID packet ({total} bytes) + manifest reserve ({manifest_reserve_bytes} "
            f"bytes) exceeds RAID metadata cap ({metadata_cap_bytes} bytes){hint}"
        )
    return report


def _find_manifest(packet: Path, micron_run_root: Path | None, explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    base = packet / RETAINED_DIR
    if micron_run_root is not None:
        return base / Path(micron_run_root).name / "RETENTION.json"
    found = sorted(base.glob("*/RETENTION.json")) if base.is_dir() else []
    if len(found) != 1:
        raise ValueError(f"expected exactly one RETENTION.json under {base}, found {len(found)}")
    return found[0]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_w5s_packet_retention(
    packet_dir: Path,
    micron_run_root: Path | None = None,
    *,
    retention_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Re-validate RETENTION.json against RAID files (and Micron originals if given)."""
    packet = Path(packet_dir)
    manifest = _find_manifest(packet, micron_run_root, retention_manifest_path)
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"retention manifest missing: {manifest}")
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    if recorded.get("schema") != wr.SCHEMA:
        raise ValueError("retention manifest schema mismatch")
    budget = recorded.get("budget", {})
    if budget.get("metadata_cap_bytes") != METADATA_CAP_BYTES or budget.get(
        "native_cap_bytes"
    ) != NATIVE_OUTPUT_CAP_BYTES:
        raise ValueError("retention manifest caps differ from unchanged 128 MiB / 6 GiB caps")
    raid_total = wr.tree_bytes(packet)  # raises on symlink / non-regular entries
    if raid_total > METADATA_CAP_BYTES:
        raise ValueError(f"RAID packet tree {raid_total} bytes exceeds metadata cap")
    original_root = Path(recorded.get("original_root", ""))
    wr.verify_manifest(manifest.parent, manifest, original_root, recorded)

    micron_checked = 0
    if micron_run_root is not None:
        root = Path(micron_run_root)
        if str(root) != recorded["original_root"]:
            raise ValueError("micron run root does not match manifest original_root")
        rows = {r["path"]: r for r in [*recorded["files"], *recorded["micron_hashed_files"]]}
        disk: dict[str, Path] = {}
        for path in sorted(root.rglob("*")):
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("micron nonregular entry")
            disk[path.relative_to(root).as_posix()] = path
        if set(disk) != set(rows):
            raise ValueError("micron file set differs from retention manifest")
        for rel, row in rows.items():
            path = disk[rel]
            if path.stat().st_size != row["bytes"] or _sha(path) != row["sha256"]:
                raise ValueError("micron file hash/size mismatch: " + rel)
            micron_checked += 1
    return {
        "verified": True,
        "manifest": str(manifest),
        "raid_tree_bytes": raid_total,
        "raid_files": len(recorded["files"]),
        "micron_hashed_files": len(recorded["micron_hashed_files"]),
        "micron_files_reverified": micron_checked,
        "caps_unchanged": True,
    }


def _tier_counts(plan: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in (*plan.copied_entries, *plan.micron_entries):
        key = f"{entry.tier}:{'raid' if entry in plan.copied_entries else 'micron'}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def retain_w5s_packet(
    packet_dir: Path,
    micron_run_root: Path,
    *,
    run_name: str | None = None,
    metadata_cap_bytes: int = METADATA_CAP_BYTES,
    native_cap_bytes: int = NATIVE_OUTPUT_CAP_BYTES,
    manifest_reserve_bytes: int = MANIFEST_RESERVE_BYTES,
    dry_run: bool = False,
    verify_after_write: bool = True,
) -> dict[str, Any]:
    _check_caps(metadata_cap_bytes, native_cap_bytes)
    packet = Path(packet_dir)
    root = Path(micron_run_root)
    if run_name is not None and run_name != root.name:
        raise ValueError("run_name must equal micron run root directory name")
    audit = audit_packet_headroom(
        packet, metadata_cap_bytes, manifest_reserve_bytes, exclude_run=root.name
    )
    plan = wr.plan_retention(
        root,
        packet,
        metadata_cap_bytes=metadata_cap_bytes,
        native_cap_bytes=native_cap_bytes,
        manifest_reserve_bytes=manifest_reserve_bytes,
    )
    if not plan.admissible:
        raise ValueError(plan.refusal_reason or "retention plan refused")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "run_name": root.name,
        "dry_run": dry_run,
        "plan": plan.to_dict(),
        "tier_counts": _tier_counts(plan),
        "raid_headroom_before_bytes": audit["remaining_headroom_bytes"],
        "top_level_bytes_before": audit["top_level_bytes"],
        "caps_unchanged": metadata_cap_bytes == METADATA_CAP_BYTES
        and native_cap_bytes == NATIVE_OUTPUT_CAP_BYTES,
        "gpu_touches": 0,
    }
    if dry_run:
        receipt["raid_headroom_after_bytes"] = (
            audit["remaining_headroom_bytes"] - plan.planned_raid_copy_bytes
        )
        receipt["verified"] = False
        return receipt

    result = wr.retain_split_storage(
        root,
        packet,
        metadata_cap_bytes=metadata_cap_bytes,
        native_cap_bytes=native_cap_bytes,
        manifest_reserve_bytes=manifest_reserve_bytes,
    )
    receipt["manifest"] = result["manifest"]
    receipt["bytes"] = {
        "raid_copied": result["bytes"],
        "micron_only": result["micron_only_bytes"],
        "total_native": result["total_native_bytes"],
    }
    receipt["verified"] = False
    if verify_after_write:
        receipt["verification"] = verify_w5s_packet_retention(packet, root)
        receipt["verified"] = True
    path = packet / RECEIPT_NAME
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, indent=2, sort_keys=True))
        stream.flush()
        os.fsync(stream.fileno())
    receipt["raid_headroom_after_bytes"] = (
        metadata_cap_bytes - wr.tree_bytes(packet) - manifest_reserve_bytes
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", required=True, type=Path)
    ap.add_argument("--micron-run", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)
    try:
        if args.verify_only:
            out = verify_w5s_packet_retention(args.packet, args.micron_run)
        else:
            if args.micron_run is None:
                raise ValueError("--micron-run is required unless --verify-only")
            out = retain_w5s_packet(args.packet, args.micron_run, dry_run=args.dry_run)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"w5s_retain_packet: FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
