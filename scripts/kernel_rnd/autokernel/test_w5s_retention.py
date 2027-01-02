#!/usr/bin/env python3
"""Deterministic unit tests for split-storage W5s retention metadata-cap logic."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w5s_retention as wr  # noqa: E402
import w5s_retain_packet as rp  # noqa: E402


def _make_w5s_run(
    root: Path,
    *,
    packet_files: dict[str, bytes] | None = None,
    server_log_bytes: int = 36 * 1024 * 1024,
    native_trace_bytes: int = 18 * 1024 * 1024,
    include_evidence_concat_dup: bool = True,
    capture_jsonl_bytes: int = 8 * 1024 * 1024,
    evidence_cache_bytes: int = 30 * 1024 * 1024,
    requests_json_bytes: int = 64 * 1024,
    summary_extra_bytes: int = 0,
    state: str = "OBSERVED",
) -> tuple[Path, Path, Path]:
    """Create a private native run + RAID packet mimicking w5s-retention-r3."""
    native = root / "micron" / "run-20261105T041502Z-fixture"
    packet = root / "raid" / "packet"
    native.mkdir(mode=0o700, parents=True)
    packet.mkdir(mode=0o700, parents=True)

    for rel, content in (packet_files or {}).items():
        dest = packet / rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest.write_bytes(content)

    out_dir = native / "native-full" / "out" / "run-1793852102"
    out_dir.mkdir(mode=0o700, parents=True)

    record = out_dir / "inf75-w5s-current-census-r7-20261031-deadbeef.json"
    record.write_text(json.dumps({"observed": True, "primary_tensors": 1224}) + "\n", encoding="utf-8")
    belief = record.with_suffix(".belief.jsonl")
    belief.write_text('{"kind":"record"}\n', encoding="utf-8")

    summary = out_dir / "SUMMARY.json"
    summary_obj: dict[str, object] = {
        "state": state,
        "native_record": str(record),
        "requests_completed": 3,
    }
    if summary_extra_bytes > 0:
        summary_obj["pad"] = "x" * summary_extra_bytes
    summary.write_text(json.dumps(summary_obj) + "\n", encoding="utf-8")

    (native / "WORK-RESULT.json").write_text('{"rc":0,"first_request_ok":true}\n', encoding="utf-8")
    (native / "watch-result.json").write_text('{"rc":0,"cleanup_verified":true}\n', encoding="utf-8")
    (native / "native-full" / "entry-facts.json").write_text('{"pid":123}\n', encoding="utf-8")

    tag = "inf75-w5s-current-census-r7-20261031-prefill"
    (out_dir / f"{tag}.foreign-load.jsonl").write_text('{"delta":0}\n', encoding="utf-8")
    if requests_json_bytes > 0:
        req_payload = json.dumps({"requests": [1], "pad": "r" * requests_json_bytes})
        (out_dir / f"{tag}.requests.json").write_text(req_payload, encoding="utf-8")

    if server_log_bytes > 0:
        with (out_dir / f"{tag}.log").open("wb") as fh:
            fh.truncate(server_log_bytes)
    if native_trace_bytes > 0:
        with (out_dir / f"{tag}.native-trace.log").open("wb") as fh:
            fh.truncate(native_trace_bytes)
    if include_evidence_concat_dup and server_log_bytes > 0 and native_trace_bytes > 0:
        with (out_dir / f"{tag}.evidence.log").open("wb") as fh:
            fh.truncate(server_log_bytes + native_trace_bytes + 1)
    if capture_jsonl_bytes > 0:
        with (out_dir / f"{tag}.capture.jsonl").open("wb") as fh:
            fh.truncate(capture_jsonl_bytes)

    if evidence_cache_bytes > 0:
        ev_dir = out_dir / "evidence"
        ev_dir.mkdir(mode=0o700, parents=True)
        with (ev_dir / ("a" * 64)).open("wb") as fh:
            fh.truncate(evidence_cache_bytes)

    for item in [native, *native.rglob("*")]:
        os.chmod(item, 0o700 if item.is_dir() else 0o600)
    return native, packet, record


def test_w5s_r3_failure_fixture_passes_under_unchanged_128mib_metacap(tmp_path: Path) -> None:
    """Reproduce exact w5s-retention-r3 overflow (>93.68 MiB headroom) and verify clean retention."""
    native, packet, _record = _make_w5s_run(tmp_path)
    # Reproduce exact observed w5s-retention-r3 packet byte footprint (34,934,274 bytes).
    r3_packet_bytes = 34_934_274

    plan = wr.plan_retention(native, packet, packet_bytes_override=r3_packet_bytes)
    # Legacy full-copy formula would trip ValueError: total + 34,934,274 + 1 MiB > 128 MiB.
    assert plan.total_native_bytes + r3_packet_bytes + wr.MANIFEST_RESERVE_BYTES > wr.METADATA_CAP_BYTES
    assert plan.admissible is True
    assert plan.planned_raid_copy_bytes < 1 * 1024 * 1024
    assert plan.skipped_duplicate_bytes >= 30 * 1024 * 1024 + 54 * 1024 * 1024

    result = wr.retain_split_storage(native, packet, packet_bytes_override=r3_packet_bytes)
    assert result["bytes"] == plan.planned_raid_copy_bytes
    assert result["total_native_bytes"] == plan.total_native_bytes
    assert result["micron_hashed_files"] == len(plan.micron_entries)

    manifest = Path(result["manifest"])
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["schema"] == wr.SCHEMA
    assert data["budget"]["metadata_cap_bytes"] == wr.METADATA_CAP_BYTES
    assert data["budget"]["existing_packet_bytes"] + data["bytes"] + manifest.stat().st_size <= wr.METADATA_CAP_BYTES
    copied_paths = {row["path"] for row in data["files"]}
    assert any(p.endswith("SUMMARY.json") for p in copied_paths)
    assert any(p.endswith(".belief.jsonl") for p in copied_paths)
    assert "WORK-RESULT.json" in copied_paths
    micron_paths = {row["path"] for row in data["micron_hashed_files"]}
    assert any(p.endswith(".evidence.log") for p in micron_paths)
    assert any("/evidence/" in p for p in micron_paths)
    assert native.exists()


def test_exact_raid_metadata_cap_passing_and_failing_boundaries(tmp_path: Path) -> None:
    """Boundary: core metadata + packet + manifest <= cap passes; 1 byte over fails closed."""
    native, packet, _ = _make_w5s_run(
        tmp_path,
        server_log_bytes=4096,
        native_trace_bytes=2048,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=1024,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    probe_plan = wr.plan_retention(native, packet, metadata_cap_bytes=10_000_000, manifest_reserve_bytes=1024)
    exact_cap = probe_plan.existing_packet_bytes + probe_plan.core_raid_bytes + 1024

    passing = wr.plan_retention(
        native,
        packet,
        metadata_cap_bytes=exact_cap,
        manifest_reserve_bytes=1024,
        include_optional_within_cap=False,
    )
    assert passing.admissible is True
    assert passing.available_raid_bytes == passing.core_raid_bytes

    failing = wr.plan_retention(
        native,
        packet,
        metadata_cap_bytes=exact_cap - 1,
        manifest_reserve_bytes=1024,
        include_optional_within_cap=False,
    )
    assert failing.admissible is False
    assert "exceeds remaining RAID metadata headroom" in (failing.refusal_reason or "")
    with pytest.raises(ValueError, match="exceeds remaining RAID metadata headroom"):
        wr.retain_split_storage(
            native,
            packet,
            metadata_cap_bytes=exact_cap - 1,
            manifest_reserve_bytes=1024,
            include_optional_within_cap=False,
        )
    assert native.exists()
    assert not (packet / "retained-native").exists()


def test_unpruned_packet_exceeding_cap_fails_closed(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(
        tmp_path,
        server_log_bytes=1024,
        native_trace_bytes=1024,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    with pytest.raises(ValueError, match="existing RAID packet"):
        wr.retain_split_storage(
            native,
            packet,
            metadata_cap_bytes=4096,
            manifest_reserve_bytes=512,
            packet_bytes_override=3800,
        )


def test_native_micron_cap_passing_and_failing_boundaries(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(
        tmp_path,
        server_log_bytes=4096,
        native_trace_bytes=2048,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    plan = wr.plan_retention(native, packet)
    res = wr.retain_split_storage(native, packet, native_cap_bytes=plan.total_native_bytes)
    assert res["total_native_bytes"] == plan.total_native_bytes

    native2, packet2, _ = _make_w5s_run(
        tmp_path / "second",
        server_log_bytes=4096,
        native_trace_bytes=2048,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    with pytest.raises(ValueError, match="Micron native cap"):
        wr.retain_split_storage(native2, packet2, native_cap_bytes=plan.total_native_bytes - 1)


def test_optional_metadata_overflow_moves_to_micron_hash_manifest(tmp_path: Path) -> None:
    """When optional metadata overflows remaining RAID headroom, it stays hash-pinned on Micron."""
    native, packet, _ = _make_w5s_run(
        tmp_path,
        server_log_bytes=4096,
        native_trace_bytes=0,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=16_384,
    )
    base = wr.plan_retention(native, packet, include_optional_within_cap=False)
    tight_cap = base.existing_packet_bytes + base.core_raid_bytes + 4096
    res = wr.retain_split_storage(
        native,
        packet,
        metadata_cap_bytes=tight_cap,
        manifest_reserve_bytes=4096,
    )
    manifest = json.loads(Path(res["manifest"]).read_text(encoding="utf-8"))
    micron_reasons = {row["path"]: row["reason"] for row in manifest["micron_hashed_files"]}
    assert any(reason == "deferred_to_micron_raid_budget_full" for reason in micron_reasons.values())


def test_serialized_manifest_overflow_fails_closed(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(
        tmp_path,
        server_log_bytes=1024,
        native_trace_bytes=0,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    base = wr.plan_retention(native, packet, manifest_reserve_bytes=16)
    # Give core_raid_bytes + 16 bytes reserve, which is smaller than actual JSON manifest bytes.
    tight_cap = base.existing_packet_bytes + base.core_raid_bytes + 16
    with pytest.raises(ValueError, match="serialized retention manifest exceeds RAID metadata cap"):
        wr.retain_split_storage(
            native,
            packet,
            metadata_cap_bytes=tight_cap,
            manifest_reserve_bytes=16,
            include_optional_within_cap=False,
        )


def test_tamper_symlink_and_non_observed_refusals(tmp_path: Path) -> None:
    # 1. Non-OBSERVED SUMMARY refused
    native_bad, packet_bad, _ = _make_w5s_run(tmp_path / "nonobs", state="UNKNOWN")
    with pytest.raises(ValueError, match="observed native record required"):
        wr.retain_split_storage(native_bad, packet_bad)

    # 2. Group/world readable file refused
    native_perm, packet_perm, record_perm = _make_w5s_run(tmp_path / "perm", requests_json_bytes=0)
    os.chmod(record_perm, 0o644)
    with pytest.raises(ValueError, match="private and owned"):
        wr.retain_split_storage(native_perm, packet_perm)

    # 3. Symlink entry refused
    native_sym, packet_sym, record_sym = _make_w5s_run(tmp_path / "sym", requests_json_bytes=0)
    (native_sym / "alias").symlink_to(record_sym)
    with pytest.raises(ValueError, match="nonregular entry refused"):
        wr.retain_split_storage(native_sym, packet_sym)

    # 4. Archived file tamper before manifest reopen fails closed and preserves Micron source
    native_tamper, packet_tamper, _ = _make_w5s_run(
        tmp_path / "tamper",
        server_log_bytes=1024,
        native_trace_bytes=0,
        include_evidence_concat_dup=False,
        capture_jsonl_bytes=0,
        evidence_cache_bytes=0,
        requests_json_bytes=0,
    )
    orig_verify = wr.verify_manifest

    def tamper_then_verify(target: Path, manifest: Path, original_root: Path, payload: dict) -> bool:
        archived = target / "WORK-RESULT.json"
        archived.write_bytes(b"X" * archived.stat().st_size)
        return orig_verify(target, manifest, original_root, payload)

    with patch.object(wr, "verify_manifest", side_effect=tamper_then_verify):
        with pytest.raises(ValueError, match="hash mismatch"):
            wr.retain_split_storage(native_tamper, packet_tamper)
    assert native_tamper.exists()
    assert hashlib.sha256((native_tamper / "WORK-RESULT.json").read_bytes()).hexdigest()


def _r3_packet() -> dict[str, bytes]:
    return {"producer/blob.bin": os.urandom(30_100_445 // 10) * 10, "model-free-proof.json": b"{}" * 1000}


def test_retain_packet_r3_shape_end_to_end(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(tmp_path, packet_files=_r3_packet())
    audit = rp.audit_packet_headroom(packet)
    assert audit["unpruned_producer_bytes"] >= 30_000_000
    assert "producer/" in audit["oversized_subtrees"]
    rec = rp.retain_w5s_packet(packet, native)
    assert rec["verified"] and rec["caps_unchanged"] is True
    assert rec["raid_headroom_after_bytes"] > 0
    assert rec["raid_headroom_after_bytes"] <= rec["raid_headroom_before_bytes"]
    assert (packet / rp.RECEIPT_NAME).is_file()
    assert wr.tree_bytes(packet) <= wr.METADATA_CAP_BYTES
    assert rp.verify_w5s_packet_retention(packet, native)["micron_files_reverified"] > 5


def test_retain_packet_refuses_cap_inflation(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(tmp_path, server_log_bytes=1024, native_trace_bytes=0)
    with pytest.raises(ValueError, match="inflation"):
        rp.retain_w5s_packet(packet, native, metadata_cap_bytes=wr.METADATA_CAP_BYTES + 1)
    with pytest.raises(ValueError, match="inflation"):
        rp.retain_w5s_packet(packet, native, native_cap_bytes=wr.NATIVE_OUTPUT_CAP_BYTES + 1)
    assert not (packet / "retained-native").exists()


def _tree_snapshot(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_retain_packet_dry_run_does_not_mutate(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(
        tmp_path, packet_files={"producer/x": b"a" * 5000}, server_log_bytes=2048, native_trace_bytes=0
    )
    before = _tree_snapshot(packet)
    rec = rp.retain_w5s_packet(packet, native, dry_run=True)
    assert rec["dry_run"] is True and rec["plan"]["admissible"] is True
    assert _tree_snapshot(packet) == before
    assert not (packet / "retained-native").exists()


def test_verify_detects_post_write_tamper(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(tmp_path, server_log_bytes=4096, native_trace_bytes=0)
    rp.retain_w5s_packet(packet, native)
    retained = packet / "retained-native" / native.name / "WORK-RESULT.json"
    orig = retained.read_bytes()
    retained.write_bytes(b"X" * len(orig))
    with pytest.raises(ValueError, match="hash mismatch"):
        rp.verify_w5s_packet_retention(packet, native)
    retained.write_bytes(orig)
    rp.verify_w5s_packet_retention(packet, native)
    bulk = next(native.rglob("*.native-trace.log"), None) or next(native.rglob("*.log"))
    with bulk.open("r+b") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError, match="micron file hash"):
        rp.verify_w5s_packet_retention(packet, native)
    # RAID-only verification still passes; symlink injection fails closed.
    rp.verify_w5s_packet_retention(packet)
    (packet / "evil").symlink_to(retained)
    with pytest.raises(ValueError, match="non-regular"):
        rp.verify_w5s_packet_retention(packet)


def test_retain_packet_unpruned_overflow_fails_closed(tmp_path: Path) -> None:
    native, packet, _ = _make_w5s_run(
        tmp_path, packet_files={"producer/big": b"p" * 3800}, server_log_bytes=1024, native_trace_bytes=0
    )
    with pytest.raises(ValueError, match="un-pruned producer/"):
        rp.audit_packet_headroom(packet, metadata_cap_bytes=4096, manifest_reserve_bytes=512)
    with pytest.raises(ValueError, match="existing RAID packet"):
        rp.retain_w5s_packet(packet, native, metadata_cap_bytes=4096, manifest_reserve_bytes=512)
    assert not (packet / "retained-native").exists()


def test_retain_packet_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    native, packet, _ = _make_w5s_run(tmp_path, server_log_bytes=2048, native_trace_bytes=0)
    assert rp.main(["--packet", str(packet), "--micron-run", str(native), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    assert not (packet / "retained-native").exists()

    out = tmp_path / "out.json"
    assert rp.main(["--packet", str(packet), "--micron-run", str(native), "--json-out", str(out)]) == 0
    assert json.loads(out.read_text())["verified"] is True

    assert rp.main(["--packet", str(packet), "--micron-run", str(native), "--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    (packet / "retained-native" / native.name / "WORK-RESULT.json").write_bytes(b"bad")
    assert rp.main(["--packet", str(packet), "--micron-run", str(native), "--verify-only"]) == 2
    assert "FAIL-CLOSED" in capsys.readouterr().err
