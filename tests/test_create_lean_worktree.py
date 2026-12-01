"""Unit tests for scripts/utils/create_lean_worktree.py (Tier 2 sparse-checkout + Tier 3A CoW planning)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_UTILS = Path(__file__).resolve().parent.parent / "scripts" / "utils"
if str(SCRIPTS_UTILS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_UTILS))

import create_lean_worktree as clw  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        text=True,
        capture_output=True,
    )
    return proc.stdout.strip()


@pytest.fixture()
def sample_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a bare remote + local working repo containing a heavy artifacts/ directory."""
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)

    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", str(bare), str(repo)], check=True, capture_output=True)
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    (repo / "README.md").write_text("# Sample Repo\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("Guide text\n", encoding="utf-8")
    (repo / "artifacts").mkdir()
    # 2 MiB dummy artifact payload so sparse savings are unambiguous (>90% reduction)
    (repo / "artifacts" / "heavy_blob.bin").write_bytes(b"A" * (2 * 1024 * 1024))

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial commit with heavy artifacts")
    _git(repo, "push", "-u", "origin", "HEAD")
    return bare, repo


def test_default_lean_worktree_excludes_artifacts_and_preserves_git_workflow(
    sample_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    bare, repo = sample_repo
    wt_path = tmp_path / "lean-wt"

    rc = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/lean-test",
            "--path",
            str(wt_path),
            "--json",
        ]
    )
    assert rc == 0
    assert wt_path.exists()
    assert not (wt_path / "artifacts").exists()
    assert (wt_path / "README.md").is_file()
    assert (wt_path / "src" / "app.py").is_file()
    assert (wt_path / "docs" / "guide.md").is_file()

    # Main repo still has artifacts/ intact
    assert (repo / "artifacts" / "heavy_blob.bin").is_file()

    # Size reduction must exceed 90% because 2 MiB artifacts/ is skipped
    _, _, _, wt_bytes = clw._measure_working_tree(wt_path)
    _, _, _, repo_bytes = clw._measure_working_tree(repo)
    assert repo_bytes > 2 * 1024 * 1024
    assert wt_bytes < 10_000

    # Full git history, commit, and push still work from the lean worktree
    log_count = int(_git(wt_path, "rev-list", "--count", "HEAD"))
    assert log_count == 1
    (wt_path / "src" / "app.py").write_text("print('updated')\n", encoding="utf-8")
    _git(wt_path, "config", "user.name", "Test User")
    _git(wt_path, "config", "user.email", "test@example.com")
    _git(wt_path, "add", "src/app.py")
    _git(wt_path, "commit", "-m", "Update app from lean worktree")
    _git(wt_path, "push", "origin", "feat/lean-test")

    remote_branches = _git(bare, "branch")
    assert "feat/lean-test" in remote_branches


def test_include_artifacts_opt_in_checks_out_everything(
    sample_repo: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, repo = sample_repo
    wt_path = tmp_path / "full-wt"

    rc = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/full-test",
            "--path",
            str(wt_path),
            "--include-artifacts",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["artifacts_dir_present"] is True
    assert payload["skipped_sparse_files"] == 0
    assert payload["checked_out_files"] == payload["tracked_files_total"]
    assert (wt_path / "artifacts" / "heavy_blob.bin").is_file()


def test_dry_run_makes_zero_filesystem_writes(
    sample_repo: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, repo = sample_repo
    wt_path = tmp_path / "dry-wt"
    before_wt_list = _git(repo, "worktree", "list", "--porcelain")
    before_branches = _git(repo, "branch")

    rc = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/dry-run",
            "--path",
            str(wt_path),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["dry_run"] is True
    assert payload["plan"]["excluded_dirs"] == ["artifacts"]
    assert "artifacts" not in payload["plan"]["included_top_dirs"]
    assert not wt_path.exists()
    assert _git(repo, "worktree", "list", "--porcelain") == before_wt_list
    assert _git(repo, "branch") == before_branches


def test_refuses_to_overwrite_existing_path(
    sample_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    _, repo = sample_repo
    existing = tmp_path / "existing-dir"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("important", encoding="utf-8")

    rc = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/overwrite",
            "--path",
            str(existing),
        ]
    )
    assert rc == 1
    assert sentinel.read_text(encoding="utf-8") == "important"


def test_cow_xfs_root_enforces_same_fs_placement(
    sample_repo: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, repo = sample_repo
    cow_root = tmp_path / "xfs-cow"
    outside_target = tmp_path / "outside-wt"

    # Reject target path outside cow_root (prevents EXDEV)
    rc_bad = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/cow-bad",
            "--path",
            str(outside_target),
            "--cow-xfs-root",
            str(cow_root),
            "--dry-run",
        ]
    )
    assert rc_bad == 1

    # Relative path inside cow_root plans under <cow_root>/worktrees/<name>
    rc_ok = clw.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "feat/cow-ok",
            "--path",
            "my-cow-wt",
            "--cow-xfs-root",
            str(cow_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["target_path"] == str((cow_root / "worktrees" / "my-cow-wt").resolve())
    assert payload["plan"]["seed_repo"] == str((cow_root / "seeds" / repo.name).resolve())
