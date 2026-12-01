#!/usr/bin/env python3
"""Create a lean git worktree using cone-mode sparse-checkout (Tier 2) and optional XFS reflink CoW (Tier 3A).

On ext4, checking out a full ``epyc-root`` worktree duplicates ~1.07 GiB of
``artifacts/`` (~75.3% of the 1.39 GiB tracked tree). Using ``git worktree add
--no-checkout`` followed by ``git sparse-checkout init --cone`` and excluding
``artifacts/`` shrinks each new worktree by 75-93% while keeping full git
history, branching, committing, and pushing intact.

When ``--cow-xfs-root`` is provided (Tier 3A), the helper enforces same-FS
placement inside an XFS ``reflink=1`` mount so ``FICLONE`` avoids ``EOPNOTSUPP``
and ``EXDEV``. ``git-coworktree`` cannot clone under sparse checkout, so CoW is
only enabled when exclusions are disabled (``--include-artifacts``); the default
sparse path remains Tier 2 without deduplication.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

COW_TOOLS_BIN = Path("/mnt/raid0/llm/tools/bin")


def _augment_tools_path() -> None:
    """Prefer the shared tools bin so ``git coworktree`` resolves on PATH."""
    if not COW_TOOLS_BIN.is_dir():
        return
    entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(COW_TOOLS_BIN) not in entries:
        os.environ["PATH"] = os.pathsep.join([str(COW_TOOLS_BIN), *entries])


@dataclass
class WorktreePlan:
    repo: str
    effective_repo: str
    target_path: str
    branch: str
    branch_exists: bool
    base_ref: str
    exclude_artifacts: bool
    excluded_dirs: list[str]
    included_top_dirs: list[str]
    cow_xfs_root: str | None
    seed_repo: str | None
    git_coworktree_available: bool
    cow_enabled: bool
    cow_disabled_reason: str | None
    dry_run: bool
    commands: list[list[str]]


@dataclass
class WorktreeResult:
    plan: WorktreePlan
    tracked_files_total: int | None = None
    checked_out_files: int | None = None
    skipped_sparse_files: int | None = None
    working_tree_bytes: int | None = None
    working_tree_mib: float | None = None
    artifacts_dir_present: bool | None = None
    cow_fs_type: str | None = None
    cow_reflink_verified: bool | None = None


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout.strip()}\n"
            f"stderr: {proc.stderr.strip()}"
        )
    return proc


def _git_branch_exists(repo: Path, branch: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0


def _git_current_branch(repo: Path) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo), "symbolic-ref", "--quiet", "--short", "HEAD"],
        text=True,
        capture_output=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _list_top_level_dirs(repo: Path, ref: str) -> list[str]:
    proc = _run(["git", "-C", str(repo), "ls-tree", "-d", "--name-only", ref])
    return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())


def _resolve_repo(repo_arg: str) -> Path:
    repo = Path(repo_arg).expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo}")
    proc = _run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"])
    return Path(proc.stdout.strip()).resolve()


def _verify_xfs_cow_root(cow_root: Path) -> tuple[str, bool]:
    if not cow_root.exists() or not cow_root.is_dir():
        raise FileNotFoundError(f"--cow-xfs-root does not exist or is not a directory: {cow_root}")
    proc = _run(["stat", "-f", "-c", "%T", str(cow_root)])
    fs_type = proc.stdout.strip().lower()
    if fs_type != "xfs":
        raise RuntimeError(
            f"--cow-xfs-root {cow_root} has filesystem type {fs_type!r}, expected 'xfs' with reflink=1"
        )
    # Probe FICLONE via cp --reflink=always inside the same mount
    with tempfile.TemporaryDirectory(dir=cow_root, prefix=".cow_probe_") as tmpdir:
        src = Path(tmpdir) / "src.bin"
        dst = Path(tmpdir) / "dst.bin"
        src.write_bytes(b"epyc-cow-reflink-probe" * 256)
        try:
            _run(["cp", "--reflink=always", str(src), str(dst)])
        except RuntimeError as exc:
            raise RuntimeError(
                f"XFS reflink probe failed under {cow_root} (ensure mkfs.xfs -m reflink=1): {exc}"
            ) from exc
    return fs_type, True


def _measure_working_tree(target_path: Path) -> tuple[int, int, int, int]:
    proc_total = _run(["git", "-C", str(target_path), "ls-tree", "-r", "--name-only", "HEAD"])
    total_tracked = len([ln for ln in proc_total.stdout.splitlines() if ln.strip()])

    proc_ls = _run(["git", "-C", str(target_path), "ls-files", "-t"])
    checked_out = 0
    skipped = 0
    for ln in proc_ls.stdout.splitlines():
        if not ln:
            continue
        if ln.startswith("S "):
            skipped += 1
        else:
            checked_out += 1

    total_bytes = 0
    for root, dirs, files in os.walk(target_path):
        if ".git" in dirs:
            dirs.remove(".git")
        for fname in files:
            fpath = Path(root) / fname
            try:
                total_bytes += fpath.lstat().st_size
            except OSError:
                pass
    return total_tracked, checked_out, skipped, total_bytes


def _worktree_add_args(
    target: Path, branch: str, create_branch: bool, start_point: str
) -> list[str]:
    """Branch/path arguments shared by ``git worktree add`` and ``git coworktree add``."""
    if create_branch:
        return ["-b", branch, str(target), start_point]
    return [str(target), start_point]


def build_plan(
    repo_path: str,
    branch: str,
    target_path_arg: str,
    base_ref: str | None = None,
    exclude_artifacts: bool = True,
    extra_excludes: list[str] | None = None,
    cow_xfs_root: str | None = None,
    dry_run: bool = False,
) -> WorktreePlan:
    _augment_tools_path()
    repo = _resolve_repo(repo_path)
    cow_root: Path | None = Path(cow_xfs_root).expanduser().resolve() if cow_xfs_root else None

    raw_target = Path(target_path_arg).expanduser()
    if cow_root is not None:
        if raw_target.is_absolute():
            target = raw_target.resolve()
            if not target.is_relative_to(cow_root):
                raise ValueError(
                    f"Target path {target} must reside inside --cow-xfs-root {cow_root} to avoid EXDEV"
                )
        else:
            target = (cow_root / "worktrees" / raw_target).resolve()
    else:
        target = raw_target.resolve()

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {target}")

    git_coworktree = shutil.which("git-coworktree") is not None
    seed_repo: Path | None = None
    effective_repo = repo
    if cow_root is not None:
        if repo.is_relative_to(cow_root):
            seed_repo = repo
            effective_repo = repo
        else:
            seed_repo = (cow_root / "seeds" / repo.name).resolve()
            effective_repo = seed_repo

    branch_exists = _git_branch_exists(repo, branch)
    resolved_base = base_ref or (branch if branch_exists else "HEAD")

    using_seed = seed_repo is not None and seed_repo != repo
    if using_seed and branch_exists:
        if branch == _git_current_branch(repo):
            raise ValueError(
                f"Branch {branch!r} is the source repo's checked-out branch, so the seed "
                "clone has it checked out too; create a new branch (or pass --base) instead."
            )
        if seed_repo is not None and seed_repo.exists() and _git_branch_exists(seed_repo, branch):
            create_branch = False
            start_point = branch
        else:
            # In a fresh clone a non-checked-out source branch is only origin/<branch>.
            create_branch = True
            start_point = f"origin/{branch}"
    elif branch_exists and effective_repo == repo:
        create_branch = False
        start_point = branch
    else:
        create_branch = True
        start_point = resolved_base

    excluded_dirs: list[str] = []
    if exclude_artifacts:
        excluded_dirs.append("artifacts")
    for item in extra_excludes or []:
        cleaned = item.strip().strip("/")
        if cleaned and cleaned not in excluded_dirs:
            excluded_dirs.append(cleaned)

    top_dirs = _list_top_level_dirs(repo, resolved_base)
    included_top_dirs = [d for d in top_dirs if d not in set(excluded_dirs)]

    cow_enabled = cow_root is not None and git_coworktree and not excluded_dirs
    cow_disabled_reason: str | None = None
    if cow_root is not None and not cow_enabled:
        cow_disabled_reason = (
            "git-coworktree not installed"
            if not git_coworktree
            else "sparse-checkout exclusions are incompatible with git-coworktree cloning"
        )

    commands: list[list[str]] = []
    if seed_repo is not None and seed_repo != repo and not seed_repo.exists():
        commands.append(["git", "clone", str(repo), str(seed_repo)])
    elif seed_repo is not None and seed_repo != repo and seed_repo.exists():
        commands.append(["git", "-C", str(seed_repo), "fetch", str(repo), "--all"])

    commands.append(["git", "-C", str(effective_repo), "config", "extensions.worktreeConfig", "true"])

    add_args = _worktree_add_args(target, branch, create_branch, start_point)
    if cow_enabled:
        commands.append(["git", "-C", str(effective_repo), "coworktree", "add", *add_args])
    else:
        commands.append(
            ["git", "-C", str(effective_repo), "worktree", "add", "--no-checkout", *add_args]
        )
        if excluded_dirs:
            commands.append(["git", "-C", str(target), "sparse-checkout", "init", "--cone"])
            commands.append(["git", "-C", str(target), "sparse-checkout", "set", *included_top_dirs])
        commands.append(["git", "-C", str(target), "checkout"])

    return WorktreePlan(
        repo=str(repo),
        effective_repo=str(effective_repo),
        target_path=str(target),
        branch=branch,
        branch_exists=branch_exists,
        base_ref=resolved_base,
        exclude_artifacts=exclude_artifacts,
        excluded_dirs=excluded_dirs,
        included_top_dirs=included_top_dirs,
        cow_xfs_root=str(cow_root) if cow_root else None,
        seed_repo=str(seed_repo) if seed_repo else None,
        git_coworktree_available=git_coworktree,
        cow_enabled=cow_enabled,
        cow_disabled_reason=cow_disabled_reason,
        dry_run=dry_run,
        commands=commands,
    )


def execute_plan(plan: WorktreePlan) -> WorktreeResult:
    result = WorktreeResult(plan=plan)
    if plan.dry_run:
        return result

    if plan.cow_xfs_root is not None:
        fs_type, reflink_ok = _verify_xfs_cow_root(Path(plan.cow_xfs_root))
        result.cow_fs_type = fs_type
        result.cow_reflink_verified = reflink_ok

    target = Path(plan.target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if plan.seed_repo is not None:
        Path(plan.seed_repo).parent.mkdir(parents=True, exist_ok=True)

    for cmd in plan.commands:
        _run(cmd)

    total_tracked, checked_out, skipped, total_bytes = _measure_working_tree(target)
    result.tracked_files_total = total_tracked
    result.checked_out_files = checked_out
    result.skipped_sparse_files = skipped
    result.working_tree_bytes = total_bytes
    result.working_tree_mib = round(total_bytes / (1024 * 1024), 3)
    result.artifacts_dir_present = (target / "artifacts").exists()
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a lean git worktree using cone-mode sparse-checkout (excludes artifacts/ by default)."
    )
    parser.add_argument(
        "--repo",
        default="/workspace",
        help="Path to the source git repository (default: /workspace).",
    )
    parser.add_argument(
        "--branch",
        required=True,
        help="Branch name to create or check out in the new worktree.",
    )
    parser.add_argument(
        "--path",
        required=True,
        help="Target directory for the new worktree (must not already exist).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Optional starting commit/ref when creating a new branch (default: HEAD).",
    )
    parser.add_argument(
        "--exclude-artifacts",
        dest="exclude_artifacts",
        action="store_true",
        default=True,
        help="Exclude top-level artifacts/ via cone-mode sparse-checkout (default: enabled).",
    )
    parser.add_argument(
        "--include-artifacts",
        dest="exclude_artifacts",
        action="store_false",
        help="Opt in to checking out artifacts/ (disables artifact exclusion).",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Additional top-level directory to exclude in cone mode (repeatable).",
    )
    parser.add_argument(
        "--cow-xfs-root",
        default=None,
        help="Optional Tier 3A XFS reflink=1 mount root (e.g. /mnt/raid0/llm/worktrees-cow).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands and metadata without modifying the filesystem.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(
            repo_path=args.repo,
            branch=args.branch,
            target_path_arg=args.path,
            base_ref=args.base,
            exclude_artifacts=args.exclude_artifacts,
            extra_excludes=args.exclude_dir,
            cow_xfs_root=args.cow_xfs_root,
            dry_run=args.dry_run,
        )
        result = execute_plan(plan)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if plan.cow_xfs_root and not plan.cow_enabled:
        print(
            f"WARNING: CoW disabled ({plan.cow_disabled_reason}); this worktree will not "
            "share extents with the seed.",
            file=sys.stderr,
        )

    if args.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        mode = "DRY-RUN" if plan.dry_run else "CREATED"
        print(f"[{mode}] worktree: {plan.target_path} (branch={plan.branch}, repo={plan.effective_repo})")
        print(f"  exclude_artifacts={plan.exclude_artifacts} excluded={plan.excluded_dirs}")
        print(f"  included_top_dirs={plan.included_top_dirs}")
        if plan.cow_xfs_root:
            cow_state = (
                "enabled" if plan.cow_enabled else f"disabled ({plan.cow_disabled_reason})"
            )
            print(f"  cow={cow_state}")
        for cmd in plan.commands:
            print(f"  $ {' '.join(cmd)}")
        if not plan.dry_run:
            print(
                f"  verified: tracked={result.tracked_files_total} checked_out={result.checked_out_files} "
                f"sparse_skipped={result.skipped_sparse_files} size_mib={result.working_tree_mib} "
                f"artifacts_present={result.artifacts_dir_present}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
