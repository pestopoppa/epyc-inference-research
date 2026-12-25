"""Shared patch custody fixtures."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _git(repo: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=False)
    if check and done.returncode:
        raise AssertionError(done.stderr)
    return done.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Archive Test")
    _git(repo, "config", "user.email", "archive@example.invalid")
    (repo / "selected.txt").write_text("base selected\n", encoding="utf-8")
    (repo / "peer.txt").write_text("base peer\n", encoding="utf-8")
    (repo / "nested").mkdir()
    (repo / "nested" / "file.txt").write_text("base nested\n", encoding="utf-8")
    _git(repo, "add", "selected.txt", "peer.txt", "nested/file.txt")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def _index_bytes(repo: Path) -> bytes:
    path = Path(_git(repo, "rev-parse", "--git-path", "index"))
    if not path.is_absolute():
        path = repo / path
    return path.read_bytes()
