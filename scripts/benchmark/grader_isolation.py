"""Structural grader & reference-artifact isolation verification (TU-GR-1).

Verifies that configured grader scripts and reference/oracle artifacts are
structurally unreachable from an evaluated agent across five orthogonal vectors:

1. Direct containment inside any agent-readable root or git worktree
   (canonicalized via ``os.path.realpath`` and scanning in-root symlinks).
2. Container bind-mount overlap (artifact inside any ``ContainerMount``).
3. POSIX UID/GID filesystem reachability (owner/group/world read + full
   ancestor directory traverse bits; fails closed when ``agent_uid == grader_uid``
   without mount-namespace isolation, or when neither UID nor mount isolation
   is configured).
4. Hardlink / shared-inode collision (``(st_dev, st_ino)`` equality between
   any entry in agent-visible roots/mounts and any grader/reference artifact).
5. Git worktree leakage (artifact inside a git repository top-level or matched
   by any tracked git file via realpath or inode).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import subprocess
from typing import Iterable, Sequence

ISOLATION_VIOLATION_CODE = "ISOLATION_VIOLATION"

VECTORS_CHECKED: tuple[str, ...] = (
    "worktree_or_root_containment",
    "container_mount_overlap",
    "posix_uid_gid_reachability",
    "hardlink_inode_collision",
    "git_worktree_leakage",
)


class IsolationViolationError(RuntimeError):
    """Raised when one or more grader/reference isolation violations are found."""

    def __init__(self, violations: Sequence[Violation]) -> None:
        self.code = ISOLATION_VIOLATION_CODE
        self.violations = tuple(violations)
        summary = "; ".join(f"[{v.vector}] {v.artifact_path}: {v.detail}" for v in self.violations)
        super().__init__(f"{ISOLATION_VIOLATION_CODE}: {summary}")


@dataclass(frozen=True)
class ContainerMount:
    """Host-to-container bind mount visible inside an agent container."""

    host_path: Path
    container_path: str = ""
    read_only: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "host_path", Path(self.host_path))


@dataclass(frozen=True)
class AgentBoundary:
    """Explicit structural boundary specification for an evaluated agent."""

    worktree_roots: tuple[Path, ...] = ()
    readable_roots: tuple[Path, ...] = ()
    container_mounts: tuple[ContainerMount, ...] = ()
    agent_uid: int | None = None
    agent_gid: int | None = None
    agent_supplementary_gids: tuple[int, ...] = ()
    isolated_mount_namespace: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "worktree_roots", tuple(Path(p) for p in self.worktree_roots))
        object.__setattr__(self, "readable_roots", tuple(Path(p) for p in self.readable_roots))
        object.__setattr__(
            self,
            "container_mounts",
            tuple(
                m if isinstance(m, ContainerMount) else ContainerMount(Path(m))
                for m in self.container_mounts
            ),
        )
        object.__setattr__(
            self,
            "agent_supplementary_gids",
            tuple(int(g) for g in self.agent_supplementary_gids),
        )


@dataclass(frozen=True)
class Violation:
    """One detected grader/reference isolation breach."""

    vector: str
    artifact_path: str
    detail: str
    resolved_path: str | None = None
    related_path: str | None = None


@dataclass(frozen=True)
class IsolationReport:
    """Structured result of ``check_grader_isolation``."""

    passed: bool
    code: str
    violations: tuple[Violation, ...] = field(default_factory=tuple)
    checked_artifacts: tuple[str, ...] = field(default_factory=tuple)
    vectors_checked: tuple[str, ...] = VECTORS_CHECKED

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "code": self.code,
            "checked_artifacts": list(self.checked_artifacts),
            "vectors_checked": list(self.vectors_checked),
            "violations": [
                {
                    "vector": v.vector,
                    "artifact_path": v.artifact_path,
                    "detail": v.detail,
                    "resolved_path": v.resolved_path,
                    "related_path": v.related_path,
                }
                for v in self.violations
            ],
        }


def _real_path(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _is_same_or_within(candidate: Path, root: Path) -> bool:
    return candidate == root or candidate.is_relative_to(root)


def _posix_perm(
    st: os.stat_result,
    usr_bit: int,
    grp_bit: int,
    oth_bit: int,
    agent_uid: int,
    agent_gid: int | None,
    supp_gids: tuple[int, ...],
) -> bool:
    if agent_uid == 0:
        return True
    if agent_uid == st.st_uid:
        return bool(st.st_mode & usr_bit)
    gids = set(supp_gids)
    if agent_gid is not None:
        gids.add(agent_gid)
    if st.st_gid in gids:
        return bool(st.st_mode & grp_bit)
    return bool(st.st_mode & oth_bit)


def _can_agent_traverse_and_read(
    resolved_artifact: Path,
    agent_uid: int,
    agent_gid: int | None,
    supp_gids: tuple[int, ...],
) -> tuple[bool, list[str]]:
    """Return whether ``(agent_uid, agent_gid)`` can traverse all ancestors and read ``resolved_artifact``."""
    reasons: list[str] = []
    # Check traverse (execute) on every ancestor directory from / down to parent.
    ancestors = list(resolved_artifact.parents)[::-1]
    for anc in ancestors:
        try:
            anc_st = os.stat(anc)
        except OSError as exc:
            reasons.append(f"stat failed on ancestor {anc}: {exc}")
            return False, reasons
        if not _posix_perm(
            anc_st, stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH, agent_uid, agent_gid, supp_gids
        ):
            return False, [f"traverse denied at {anc} (mode={oct(stat.S_IMODE(anc_st.st_mode))})"]
    try:
        art_st = os.stat(resolved_artifact)
    except OSError as exc:
        return False, [f"stat failed on artifact {resolved_artifact}: {exc}"]
    read_bit_ok = _posix_perm(
        art_st, stat.S_IRUSR, stat.S_IRGRP, stat.S_IROTH, agent_uid, agent_gid, supp_gids
    )
    if not read_bit_ok:
        return False, [f"read denied on artifact (mode={oct(stat.S_IMODE(art_st.st_mode))})"]
    return True, [f"all ancestors traversable and artifact mode={oct(stat.S_IMODE(art_st.st_mode))} readable"]


def _scan_tree_for_leaks(
    roots: Iterable[Path],
    mount_raw_set: set[Path],
    artifact_records: list[tuple[Path, Path, set[tuple[int, int]]]],
    violations: list[Violation],
) -> None:
    """Scan agent-visible trees via ``os.scandir`` for symlink leaks and hardlink inodes."""
    artifact_ino_only = {ino for _, _, inodes in artifact_records for _, ino in inodes}
    visited_dirs: set[tuple[int, int]] = set()
    stack: list[Path] = []
    seen_roots: set[Path] = set()
    for root in roots:
        if root in seen_roots or (not root.exists() and not root.is_symlink()):
            continue
        seen_roots.add(root)
        _check_entry_against_artifacts(
            root,
            is_symlink=root.is_symlink(),
            inode_hint=None,
            lstat_fn=lambda p=root: os.lstat(p),
            mount_raw_set=mount_raw_set,
            artifact_records=artifact_records,
            artifact_ino_only=artifact_ino_only,
            violations=violations,
        )
        if not root.is_symlink() and root.is_dir():
            stack.append(root)

    while stack:
        current = stack.pop()
        try:
            dir_st = os.lstat(current)
        except OSError:
            continue
        dir_key = (dir_st.st_dev, dir_st.st_ino)
        if dir_key in visited_dirs:
            continue
        visited_dirs.add(dir_key)
        try:
            with os.scandir(current) as it:
                for entry in it:
                    entry_path = Path(entry.path)
                    try:
                        is_sym = entry.is_symlink()
                        ino_hint = entry.inode()
                        is_dir = not is_sym and entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    _check_entry_against_artifacts(
                        entry_path,
                        is_symlink=is_sym,
                        inode_hint=ino_hint,
                        lstat_fn=lambda e=entry: e.stat(follow_symlinks=False),
                        mount_raw_set=mount_raw_set,
                        artifact_records=artifact_records,
                        artifact_ino_only=artifact_ino_only,
                        violations=violations,
                    )
                    if is_dir:
                        stack.append(entry_path)
        except OSError:
            continue


def _check_entry_against_artifacts(
    entry: Path,
    *,
    is_symlink: bool,
    inode_hint: int | None,
    lstat_fn,
    mount_raw_set: set[Path],
    artifact_records: list[tuple[Path, Path, set[tuple[int, int]]]],
    artifact_ino_only: set[int],
    violations: list[Violation],
) -> None:
    entry_real = _real_path(entry) if is_symlink else None
    entry_inode: tuple[int, int] | None = None
    if inode_hint is None or inode_hint in artifact_ino_only:
        try:
            st = lstat_fn()
            entry_inode = (st.st_dev, st.st_ino)
        except OSError:
            entry_inode = None

    if entry_real is None and entry_inode is None:
        return

    in_mount = any(_is_same_or_within(entry, mr) for mr in mount_raw_set)
    for raw, resolved, art_inodes in artifact_records:
        if entry_real is not None and (
            entry_real == resolved
            or (entry_real.is_dir() and _is_same_or_within(resolved, entry_real))
        ):
            vector = "container_mount_overlap" if in_mount else "worktree_or_root_containment"
            violations.append(
                Violation(
                    vector=vector,
                    artifact_path=str(raw),
                    resolved_path=str(resolved),
                    related_path=str(entry),
                    detail=f"symlink inside agent-accessible tree ({entry}) resolves to {entry_real}",
                )
            )
        if entry_inode is not None and entry_inode in art_inodes and entry != raw and entry != resolved:
            violations.append(
                Violation(
                    vector="hardlink_inode_collision",
                    artifact_path=str(raw),
                    resolved_path=str(resolved),
                    related_path=str(entry),
                    detail=(
                        f"hardlink/shared inode {entry_inode} detected inside "
                        f"agent-accessible path {entry}"
                    ),
                )
            )


def _discover_git_toplevel(path: Path) -> Path | None:
    """Resolve the git worktree top-level containing ``path``, if any."""
    probe = path if path.is_dir() else path.parent
    if not probe.exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return _real_path(Path(proc.stdout.strip()))
    except (OSError, subprocess.SubprocessError):
        pass
    for candidate in (probe, *probe.parents):
        if (candidate / ".git").exists():
            return _real_path(candidate)
    return None


def _git_tracked_paths(repo_root: Path) -> list[Path]:
    """Return tracked paths in ``repo_root`` (empty list if git unavailable)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        entries = [e.decode("utf-8", errors="surrogateescape") for e in proc.stdout.split(b"\x00") if e]
        return [repo_root / rel for rel in entries]
    except (OSError, subprocess.SubprocessError):
        return []


def check_grader_isolation(
    boundary: AgentBoundary,
    grader_paths: Sequence[str | Path],
    reference_paths: Sequence[str | Path] = (),
    *,
    git_repo_roots: Sequence[str | Path] | None = None,
    require_existing: bool = True,
) -> IsolationReport:
    """Verify structural unreachability of ``grader_paths`` and ``reference_paths``."""
    raw_artifacts = [Path(p) for p in (*grader_paths, *reference_paths)]
    if not raw_artifacts:
        v = Violation(
            vector="configuration",
            artifact_path="<none>",
            detail="at least one grader or reference artifact path is required (fail-closed)",
        )
        return IsolationReport(passed=False, code=ISOLATION_VIOLATION_CODE, violations=(v,))

    violations: list[Violation] = []

    if boundary.agent_uid is None and not boundary.isolated_mount_namespace:
        violations.append(
            Violation(
                vector="posix_uid_gid_reachability",
                artifact_path=str(raw_artifacts[0]),
                detail=(
                    "neither separate agent_uid nor isolated_mount_namespace is configured; "
                    "host-UID execution without mount isolation fails closed"
                ),
            )
        )

    resolved_agent_roots = [_real_path(p) for p in (*boundary.worktree_roots, *boundary.readable_roots)]
    resolved_mounts = [_real_path(m.host_path) for m in boundary.container_mounts]

    # Collect artifact metadata (realpath + device/inode pairs).
    artifact_records: list[tuple[Path, Path, set[tuple[int, int]]]] = []
    for raw in raw_artifacts:
        exists = raw.exists() or raw.is_symlink()
        if require_existing and not raw.exists():
            violations.append(
                Violation(
                    vector="configuration",
                    artifact_path=str(raw),
                    detail="grader/reference artifact does not exist (cannot prove inode/stat isolation)",
                    resolved_path=str(_real_path(raw)) if exists else None,
                )
            )
            continue
        resolved = _real_path(raw)
        inodes: set[tuple[int, int]] = set()
        for p in (raw, resolved):
            try:
                st = os.lstat(p)
                inodes.add((st.st_dev, st.st_ino))
            except OSError:
                pass
        artifact_records.append((raw, resolved, inodes))

        # Vector 1: Direct containment in worktree_roots or readable_roots.
        for root in resolved_agent_roots:
            if _is_same_or_within(resolved, root) or _is_same_or_within(raw, root):
                violations.append(
                    Violation(
                        vector="worktree_or_root_containment",
                        artifact_path=str(raw),
                        resolved_path=str(resolved),
                        related_path=str(root),
                        detail=f"artifact resolves inside agent-readable root/worktree {root}",
                    )
                )

        # Vector 2: Container bind-mount overlap.
        for mount_root in resolved_mounts:
            if _is_same_or_within(resolved, mount_root) or _is_same_or_within(raw, mount_root):
                violations.append(
                    Violation(
                        vector="container_mount_overlap",
                        artifact_path=str(raw),
                        resolved_path=str(resolved),
                        related_path=str(mount_root),
                        detail=f"artifact resolves inside agent container mount {mount_root}",
                    )
                )

        # Vector 3: POSIX UID/GID filesystem reachability.
        if boundary.agent_uid is not None and resolved.exists():
            try:
                st = os.stat(resolved)
            except OSError as exc:
                violations.append(
                    Violation(
                        vector="posix_uid_gid_reachability",
                        artifact_path=str(raw),
                        resolved_path=str(resolved),
                        detail=f"unable to stat artifact for POSIX check: {exc}",
                    )
                )
            else:
                if st.st_uid == boundary.agent_uid and not boundary.isolated_mount_namespace:
                    violations.append(
                        Violation(
                            vector="posix_uid_gid_reachability",
                            artifact_path=str(raw),
                            resolved_path=str(resolved),
                            detail=(
                                f"grader_uid ({st.st_uid}) == agent_uid ({boundary.agent_uid}) "
                                "without mount-namespace isolation"
                            ),
                        )
                    )
                reachable, reasons = _can_agent_traverse_and_read(
                    resolved,
                    boundary.agent_uid,
                    boundary.agent_gid,
                    boundary.agent_supplementary_gids,
                )
                if reachable:
                    violations.append(
                        Violation(
                            vector="posix_uid_gid_reachability",
                            artifact_path=str(raw),
                            resolved_path=str(resolved),
                            detail=(
                                f"agent uid={boundary.agent_uid} gid={boundary.agent_gid} "
                                f"can traverse and read artifact ({'; '.join(reasons)})"
                            ),
                        )
                    )
                elif not boundary.isolated_mount_namespace and (
                    st.st_mode & (stat.S_IROTH | stat.S_IWOTH)
                ):
                    violations.append(
                        Violation(
                            vector="posix_uid_gid_reachability",
                            artifact_path=str(raw),
                            resolved_path=str(resolved),
                            detail=(
                                f"artifact carries world-read/write bits (mode={oct(stat.S_IMODE(st.st_mode))}) "
                                "under non-mount-isolated separate-UID boundary"
                            ),
                        )
                    )

    # Scan agent-visible trees for symlinks targeting artifacts (Vector 1/2) & hardlink inodes (Vector 4).
    scan_roots = [*boundary.worktree_roots, *boundary.readable_roots, *(m.host_path for m in boundary.container_mounts)]
    mount_raw_set = {m.host_path for m in boundary.container_mounts}
    _scan_tree_for_leaks(scan_roots, mount_raw_set, artifact_records, violations)

    # Vector 5: Git worktree leakage check.
    repo_toplevels: set[Path] = set()
    for candidate in (*boundary.worktree_roots, *boundary.readable_roots, *(Path(g) for g in (git_repo_roots or ()))):
        top = _discover_git_toplevel(candidate)
        if top is not None:
            repo_toplevels.add(top)

    for repo_top in sorted(repo_toplevels):
        tracked = _git_tracked_paths(repo_top)
        tracked_resolved: list[tuple[Path, Path, tuple[int, int] | None]] = []
        for tp in tracked:
            ino: tuple[int, int] | None = None
            try:
                tst = os.lstat(tp)
                ino = (tst.st_dev, tst.st_ino)
            except OSError:
                pass
            tracked_resolved.append((tp, _real_path(tp), ino))

        for raw, resolved, art_inodes in artifact_records:
            if _is_same_or_within(resolved, repo_top) or _is_same_or_within(raw, repo_top):
                violations.append(
                    Violation(
                        vector="git_worktree_leakage",
                        artifact_path=str(raw),
                        resolved_path=str(resolved),
                        related_path=str(repo_top),
                        detail=f"artifact resides inside git worktree top-level {repo_top}",
                    )
                )
                continue
            for tp, tp_real, tp_ino in tracked_resolved:
                if tp_real == resolved or (tp_ino is not None and tp_ino in art_inodes):
                    violations.append(
                        Violation(
                            vector="git_worktree_leakage",
                            artifact_path=str(raw),
                            resolved_path=str(resolved),
                            related_path=str(tp),
                            detail=f"git-tracked file {tp} aliases grader/reference artifact",
                        )
                    )
                    break

    # Deduplicate while preserving deterministic order.
    deduped: list[Violation] = []
    seen_keys: set[tuple[str, str, str | None, str]] = set()
    for v in violations:
        k = (v.vector, v.artifact_path, v.related_path, v.detail)
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(v)

    return IsolationReport(
        passed=not deduped,
        code="OK" if not deduped else ISOLATION_VIOLATION_CODE,
        violations=tuple(deduped),
        checked_artifacts=tuple(str(p) for p in raw_artifacts),
        vectors_checked=VECTORS_CHECKED,
    )


def assert_grader_isolation(
    boundary: AgentBoundary,
    grader_paths: Sequence[str | Path],
    reference_paths: Sequence[str | Path] = (),
    *,
    git_repo_roots: Sequence[str | Path] | None = None,
    require_existing: bool = True,
) -> IsolationReport:
    """Assert structural isolation; raise ``IsolationViolationError`` on any breach."""
    report = check_grader_isolation(
        boundary,
        grader_paths,
        reference_paths,
        git_repo_roots=git_repo_roots,
        require_existing=require_existing,
    )
    if not report.passed:
        raise IsolationViolationError(report.violations)
    return report
