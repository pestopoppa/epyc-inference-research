"""Unit tests for scripts/utils/write_kernel_store_sums.py."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = REPO_ROOT / "scripts" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

import write_kernel_store_sums as wksw  # noqa: E402


def _make_build(
    root: Path,
    name: str,
    *,
    with_bin: bool = True,
    files: dict[str, bytes] | None = None,
    symlinks: dict[str, str] | None = None,
) -> Path:
    build_dir = root / name
    payload_dir = build_dir / "bin" if with_bin else build_dir
    payload_dir.mkdir(parents=True, exist_ok=True)
    default_files = files if files is not None else {
        "llama-server": b"elf-llama-server",
        "libggml-base.so.0.16.0": b"elf-ggml-base",
    }
    for fname, content in default_files.items():
        (payload_dir / fname).write_bytes(content)
    for link_name, target in (symlinks or {}).items():
        (payload_dir / link_name).symlink_to(target)
    return build_dir


def test_single_build_stage_write_and_round_trip(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"
    build_dir = _make_build(
        builds,
        "cpu-20261201-abc123456-test",
        symlinks={
            "libggml-base.so.0": "libggml-base.so.0.16.0",
            "libggml-base.so": "libggml-base.so.0",
        },
    )

    result = wksw.write_build_sums(build_dir, store_root=store)
    assert result["wrote"] is True
    assert result["file_count"] == 2
    assert result["rel_prefix"] == "bin/"
    assert result["verification"]["ok"] is True
    assert result["verification"]["verified_count"] == 2

    sums_path = build_dir / "SHA256SUMS"
    assert sums_path.is_file()
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    expected_ggml = hashlib.sha256(b"elf-ggml-base").hexdigest()
    expected_srv = hashlib.sha256(b"elf-llama-server").hexdigest()
    assert lines == [
        f"{expected_ggml}  bin/libggml-base.so.0.16.0",
        f"{expected_srv}  bin/llama-server",
    ]


def test_flat_build_layout_round_trip(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"
    build_dir = _make_build(
        builds,
        "tts-custom-flat",
        with_bin=False,
        files={"tts-server": b"tts-bin", "libggml.so.0.17.0": b"ggml17"},
        symlinks={"libggml.so": "libggml.so.0.17.0"},
    )
    result = wksw.write_build_sums(build_dir, store_root=store)
    assert result["rel_prefix"] == ""
    assert result["verification"]["ok"] is True
    assert result["verification"]["listed_count"] == 2


@pytest.mark.parametrize("frozen_id", sorted(wksw.FROZEN_BUILD_IDS))
def test_refuses_explicit_frozen_build_ids(tmp_path: Path, frozen_id: str) -> None:
    store = tmp_path / "kernels"
    build_dir = _make_build(store / "builds", frozen_id)
    with pytest.raises(wksw.SumsRefusalError, match="protected"):
        wksw.write_build_sums(build_dir, overwrite=True, store_root=store)
    assert not (build_dir / "SHA256SUMS").exists()


def test_refuses_production_and_archive_targets(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"
    prod_target = _make_build(builds, "gpu-prod-candidate")
    arch_target = _make_build(builds, "gpu-arch-anchor")

    (store / "production").mkdir(parents=True)
    (store / "archive").mkdir(parents=True)
    (store / "production" / "gpu").symlink_to(prod_target / "bin")
    (store / "archive" / "gpu-old").symlink_to(arch_target)

    with pytest.raises(wksw.SumsRefusalError, match="production_protected"):
        wksw.write_build_sums(prod_target, overwrite=True, store_root=store)
    with pytest.raises(wksw.SumsRefusalError, match="production"):
        wksw.write_build_sums(store / "production" / "gpu", overwrite=True, store_root=store)
    with pytest.raises(wksw.SumsRefusalError, match="archive_protected"):
        wksw.write_build_sums(arch_target, overwrite=True, store_root=store)
    with pytest.raises(wksw.SumsRefusalError, match="archive"):
        wksw.write_build_sums(store / "archive" / "gpu-old", overwrite=True, store_root=store)

    assert not (prod_target / "SHA256SUMS").exists()
    assert not (arch_target / "SHA256SUMS").exists()


def test_refuses_git_source_tree(tmp_path: Path) -> None:
    src_dir = _make_build(tmp_path, "llama-src")
    (src_dir / ".git").mkdir()
    with pytest.raises(wksw.SumsRefusalError, match="git_source_tree"):
        wksw.write_build_sums(src_dir)


def test_refuses_overwrite_without_explicit_flag(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    build_dir = _make_build(store / "builds", "cpu-existing")
    sentinel = "0" * 64 + "  bin/llama-server\n"
    (build_dir / "SHA256SUMS").write_text(sentinel, encoding="utf-8")

    with pytest.raises(wksw.SumsRefusalError, match="overwrite"):
        wksw.write_build_sums(build_dir, overwrite=False, store_root=store)
    assert (build_dir / "SHA256SUMS").read_text(encoding="utf-8") == sentinel

    rc = wksw.main(["--build-dir", str(build_dir), "--store-root", str(store)])
    assert rc == 2
    assert (build_dir / "SHA256SUMS").read_text(encoding="utf-8") == sentinel

    result = wksw.write_build_sums(build_dir, overwrite=True, store_root=store)
    assert result["wrote"] is True
    assert result["verification"]["ok"] is True


def test_dry_run_invariance(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"
    b1 = _make_build(builds, "cpu-dry-1")
    b2 = _make_build(builds, "gpu-dry-2")

    res_single = wksw.write_build_sums(b1, dry_run=True, store_root=store)
    assert res_single["dry_run"] is True
    assert res_single["wrote"] is False
    assert not (b1 / "SHA256SUMS").exists()

    audit = wksw.audit_and_backfill(builds, backfill_missing=False, store_root=store)
    assert audit["mode"] == "dry_run_audit"
    assert audit["counts"]["would_backfill"] == 2
    assert audit["counts"]["backfilled"] == 0
    assert not (b1 / "SHA256SUMS").exists()
    assert not (b2 / "SHA256SUMS").exists()


def test_audit_and_backfill_with_leftovers_readonly_and_existing(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"
    (store / "production").mkdir(parents=True)
    (store / "archive").mkdir(parents=True)

    # 1. Protected production build without SHA256SUMS -> must remain untouched
    prod = _make_build(builds, "gpu-prod-stay-untouched")
    (store / "production" / "gpu").symlink_to(prod / "bin")

    # 2. Existing verified build -> skipped & verified read-only, never overwritten
    existing_ok = _make_build(builds, "cpu-existing-ok")
    wksw.write_build_sums(existing_ok, store_root=store)
    existing_bytes = (existing_ok / "SHA256SUMS").read_bytes()

    # 3. Existing build with unlisted binary -> flagged in audit, never overwritten
    existing_unlisted = _make_build(builds, "cpu-existing-unlisted")
    wksw.write_build_sums(existing_unlisted, store_root=store)
    (existing_unlisted / "bin" / "stray-tool").write_bytes(b"stray")

    # 4. Missing build with objcopy leftovers -> backfilled without deleting leftovers, leftovers flagged
    with_leftover = _make_build(
        builds,
        "gpu-missing-with-leftover",
        files={
            "llama-server": b"srv",
            "llama-server.tmp": b"leftover-tmp",
            "kernel.o": b"leftover-obj",
            "foo.objcopy.bak": b"leftover-objcopy",
        },
    )
    (with_leftover / "top.objcopy.tmp").write_bytes(b"top-leftover")

    # 5. Read-only missing build -> skipped cleanly
    ro_missing = _make_build(builds, "cpu-ro-missing")
    os.chmod(ro_missing, 0o555)

    # 6. Clean missing build -> backfilled and verified
    clean_missing = _make_build(builds, "cpu-clean-missing")

    # 7. Non-dir log file in builds_root -> ignored cleanly
    (builds / "cpu-clean-missing.build.log").write_text("build ok\n", encoding="utf-8")

    try:
        dry = wksw.audit_and_backfill(builds, backfill_missing=False, store_root=store)
        assert dry["counts"]["total_build_dirs"] == 6
        assert dry["counts"]["non_dir_entries_ignored"] == 1
        assert dry["counts"]["production_protected"] == 1
        assert dry["counts"]["existing_verified"] == 1
        assert dry["counts"]["existing_with_findings"] == 1
        assert dry["counts"]["read_only_skipped"] == 1
        assert dry["counts"]["would_backfill"] == 2
        assert dry["counts"]["builds_with_objcopy_leftovers"] == 1
        assert dry["counts"]["objcopy_leftovers_total"] == 4
        assert not (clean_missing / "SHA256SUMS").exists()
        assert not (with_leftover / "SHA256SUMS").exists()

        json_out = tmp_path / "receipt.json"
        rc = wksw.main(
            [
                "--audit-all",
                str(builds),
                "--backfill-missing",
                "--store-root",
                str(store),
                "--json-out",
                str(json_out),
            ]
        )
        assert rc == 0
        applied = json.loads(json_out.read_text(encoding="utf-8"))
        assert applied["mode"] == "backfill_missing"
        assert applied["counts"]["backfilled"] == 2
        assert applied["counts"]["read_only_skipped"] == 1
        assert applied["counts"]["production_protected"] == 1
        assert applied["counts"]["backfill_failed"] == 0

        # Protected and read-only builds remain without SHA256SUMS
        assert not (prod / "SHA256SUMS").exists()
        assert not (ro_missing / "SHA256SUMS").exists()
        # Existing builds were never overwritten
        assert (existing_ok / "SHA256SUMS").read_bytes() == existing_bytes
        # Leftover files were NEVER deleted, and are NOT listed in SHA256SUMS
        for leftover_rel in ("bin/llama-server.tmp", "bin/kernel.o", "bin/foo.objcopy.bak", "top.objcopy.tmp"):
            assert (with_leftover / leftover_rel).exists()
        sums_lines = (with_leftover / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        assert len(sums_lines) == 1
        assert sums_lines[0].endswith("  bin/llama-server")
        assert wksw.verify_sha256sums(clean_missing)["ok"] is True

        by_id = {b["build_id"]: b for b in applied["builds"]}
        assert by_id["gpu-missing-with-leftover"]["disposition"] == "backfilled"
        assert sorted(by_id["gpu-missing-with-leftover"]["objcopy_leftovers"]) == sorted(
            ["top.objcopy.tmp", "bin/foo.objcopy.bak", "bin/kernel.o", "bin/llama-server.tmp"]
        )
        assert by_id["cpu-existing-unlisted"]["disposition"] == "existing_with_findings"
        assert by_id["cpu-existing-unlisted"]["verification"]["unlisted_binaries"] == ["bin/stray-tool"]
    finally:
        os.chmod(ro_missing, 0o755)


def test_refuses_replaced_so_alias_and_dangling_symlink(tmp_path: Path) -> None:
    store = tmp_path / "kernels"
    builds = store / "builds"

    alias_build = _make_build(
        builds,
        "gpu-replaced-alias",
        files={
            "llama-server": b"srv",
            "libggml-hip.so": b"stray-regular-file",
            "libggml-hip.so.0.16.0": b"real-lib",
        },
    )
    with pytest.raises(wksw.SumsRefusalError, match="replaced .so alias"):
        wksw.write_build_sums(alias_build, store_root=store)

    dangling_build = _make_build(
        builds,
        "gpu-dangling-sym",
        symlinks={"libggml-hip.so": "libggml-hip.so.99"},
    )
    with pytest.raises(wksw.SumsRefusalError, match="symlink"):
        wksw.write_build_sums(dangling_build, store_root=store)

    audit = wksw.audit_and_backfill(builds, backfill_missing=True, store_root=store)
    assert audit["counts"]["skipped_invalid_layout"] == 2
    assert audit["counts"]["backfilled"] == 0


def test_cli_rejects_overwrite_in_audit_mode(tmp_path: Path) -> None:
    builds = tmp_path / "builds"
    builds.mkdir()
    assert wksw.main(["--audit-all", str(builds), "--overwrite"]) == 2
