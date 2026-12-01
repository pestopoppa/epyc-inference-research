"""One git wrapper: ambient-repo scrub, explicit timeout, explicit check (C1-12)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Mapping

AMBIENT_REPO_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")


def git_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """os.environ minus ambient repo redirection, plus overrides; never mutates os.environ."""
    env = {k: v for k, v in os.environ.items() if k not in AMBIENT_REPO_ENV}
    if overrides:
        env.update(overrides)
    return env


def git(repo: Path | str, *args: str, check: bool = True, timeout: float | None = 600,
        env: Mapping[str, str] | None = None, input: str | bytes | None = None,
        text: bool = True) -> subprocess.CompletedProcess:
    """`git -C repo args`; check=True raises RuntimeError with the first 400 chars of stderr."""
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text,
                          timeout=timeout, env=git_env(env), input=input)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {_err(done)}")
    return done


def _err(done: subprocess.CompletedProcess) -> str:
    err = done.stderr
    if isinstance(err, bytes):
        err = err.decode("utf-8", "replace")
    return err.strip()[:400]


def git_out(repo: Path | str, *args: str, **kwargs) -> str:
    return git(repo, *args, **kwargs).stdout.strip()
