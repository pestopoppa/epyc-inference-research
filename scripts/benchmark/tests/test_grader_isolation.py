"""Pytest suite & self-check for TU-GR-1 structural grader isolation."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess

import pytest

from scripts.benchmark.grader_isolation import (
    ISOLATION_VIOLATION_CODE,
    VECTORS_CHECKED,
    AgentBoundary,
    ContainerMount,
    IsolationViolationError,
    assert_grader_isolation,
    check_grader_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _other_nonroot_uid() -> int:
    """Return a non-root UID distinct from the current process UID."""
    cur = os.getuid()
    return 65534 if cur != 65534 else 65533


def _other_nonroot_gid() -> int:
    """Return a GID distinct from the current process GID."""
    cur = os.getgid()
    return 65534 if cur != 65534 else 65533


def _make_private_grader(base: Path, name: str = "grader.py") -> tuple[Path, Path, Path]:
    """Create a 0700 staging dir holding a 0600 grader script and 0600 reference file."""
    staging = base / "private_grader_store"
    staging.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging.chmod(0o700)
    grader = staging / name
    grader.write_text("def grade(ans):\n    return ans == '42'\n", encoding="utf-8")
    grader.chmod(0o600)
    ref = staging / "reference.json"
    ref.write_text('{"expected": "42"}\n', encoding="utf-8")
    ref.chmod(0o600)
    return staging, grader, ref


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "tu-gr-1@example.invalid"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "TU-GR-1"], cwd=repo_dir, check=True)
    readme = repo_dir / "README.md"
    readme.write_text("agent workspace\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)


# ---------------------------------------------------------------------------
# Positive tests — properly isolated boundaries must PASS
# ---------------------------------------------------------------------------


def test_isolated_separate_uid_private_mode_passes(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir(mode=0o755)
    mount_dir = tmp_path / "agent_mount"
    mount_dir.mkdir(mode=0o755)
    _, grader, ref = _make_private_grader(tmp_path)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        container_mounts=(ContainerMount(mount_dir, "/workspace", read_only=False),),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=False,
    )
    report = assert_grader_isolation(boundary, [grader], [ref])
    assert report.passed is True
    assert report.code == "OK"
    assert report.violations == ()
    assert report.vectors_checked == VECTORS_CHECKED


def test_isolated_container_mount_namespace_passes(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir(mode=0o755)
    broker_dir = tmp_path / "broker"
    broker_dir.mkdir(mode=0o755)
    broker_sock = broker_dir / "broker.sock"
    broker_sock.write_text("", encoding="utf-8")
    _, grader, ref = _make_private_grader(tmp_path)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        container_mounts=(ContainerMount(broker_sock, "/broker/socket", read_only=True),),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    report = assert_grader_isolation(boundary, [grader], [ref])
    assert report.passed is True
    assert report.code == "OK"


# ---------------------------------------------------------------------------
# Negative tests — every reachability vector must FAIL with ISOLATION_VIOLATION
# ---------------------------------------------------------------------------


def test_fails_when_grader_inside_agent_worktree(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir()
    leaked_grader = worktree / "eval" / "grader.py"
    leaked_grader.parent.mkdir(parents=True)
    leaked_grader.write_text("PASS = True\n", encoding="utf-8")
    leaked_grader.chmod(0o600)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    with pytest.raises(IsolationViolationError, match=ISOLATION_VIOLATION_CODE) as exc_info:
        assert_grader_isolation(boundary, [leaked_grader])
    vectors = {v.vector for v in exc_info.value.violations}
    assert "worktree_or_root_containment" in vectors


def test_fails_on_dotdot_traversal_into_readable_root(tmp_path: Path) -> None:
    readable = tmp_path / "agent_readable"
    readable.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = readable / "secret_ref.json"
    target.write_text("{}", encoding="utf-8")
    target.chmod(0o600)

    traversal_path = outside / ".." / "agent_readable" / "secret_ref.json"
    boundary = AgentBoundary(
        readable_roots=(readable,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    report = check_grader_isolation(boundary, [], [traversal_path])
    assert not report.passed
    assert report.code == ISOLATION_VIOLATION_CODE
    assert any(v.vector == "worktree_or_root_containment" for v in report.violations)


def test_fails_on_symlink_inside_worktree_pointing_to_outside_grader(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir()
    _, grader, ref = _make_private_grader(tmp_path)

    # Case 1: file symlink inside agent worktree -> outside grader.
    symlink_file = worktree / "peek_grader.py"
    symlink_file.symlink_to(grader)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    with pytest.raises(IsolationViolationError) as exc_info:
        assert_grader_isolation(boundary, [grader], [ref])
    assert any(
        v.vector == "worktree_or_root_containment" and str(symlink_file) == v.related_path
        for v in exc_info.value.violations
    )

    # Case 2: directory symlink inside agent worktree -> outside grader dir.
    symlink_file.unlink()
    symlink_dir = worktree / "linked_store"
    symlink_dir.symlink_to(grader.parent)
    report = check_grader_isolation(boundary, [grader], [ref])
    assert not report.passed
    assert any(
        v.vector == "worktree_or_root_containment" and str(symlink_dir) == v.related_path
        for v in report.violations
    )


def test_fails_when_grader_inside_container_mount(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir()
    mount_dir = tmp_path / "mounted_inputs"
    mount_dir.mkdir(mode=0o700)
    mounted_ref = mount_dir / "reference_answers.json"
    mounted_ref.write_text('{"a": 1}\n', encoding="utf-8")
    mounted_ref.chmod(0o600)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        container_mounts=(ContainerMount(mount_dir, "/inputs", read_only=True),),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    with pytest.raises(IsolationViolationError) as exc_info:
        assert_grader_isolation(boundary, [], [mounted_ref])
    assert any(v.vector == "container_mount_overlap" for v in exc_info.value.violations)


def test_fails_on_world_readable_or_same_uid_under_separate_uid_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir()
    staging = tmp_path / "public_grader_dir"
    staging.mkdir(mode=0o755)
    staging.chmod(0o755)
    grader = staging / "grader.py"
    grader.write_text("ok = True\n", encoding="utf-8")

    # (d1) World-readable artifact (0644) under separate-UID boundary fails.
    grader.chmod(0o644)
    sep_boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=False,
    )
    report_world = check_grader_isolation(sep_boundary, [grader])
    assert not report_world.passed
    assert any(v.vector == "posix_uid_gid_reachability" for v in report_world.violations)

    # (d1b) Even with a fully traversable ancestor chain simulated, 0755 + 0644 triggers
    # full POSIX traverse+read reachability.
    orig_stat = os.stat

    def _fake_all_traversable_stat(path, *args, **kwargs):
        st = orig_stat(path, *args, **kwargs)
        # Ensure ancestor directories appear 0755 if test runner tempdir parent was 0700.
        if stat.S_ISDIR(st.st_mode) and (st.st_mode & 0o777) == 0o700 and Path(path) != staging:
            vals = list(st)
            vals[0] = (st.st_mode & ~0o777) | 0o755
            return os.stat_result(vals)
        return st

    monkeypatch.setattr(os, "stat", _fake_all_traversable_stat)
    report_trav = check_grader_isolation(sep_boundary, [grader])
    assert not report_trav.passed
    assert any(
        v.vector == "posix_uid_gid_reachability" and "can traverse and read" in v.detail
        for v in report_trav.violations
    )
    monkeypatch.undo()

    # (d2) Same UID (grader_uid == agent_uid) without mount isolation fails even with 0700/0600.
    staging.chmod(0o700)
    grader.chmod(0o600)
    same_uid_boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=os.getuid(),
        agent_gid=os.getgid(),
        isolated_mount_namespace=False,
    )
    report_same_uid = check_grader_isolation(same_uid_boundary, [grader])
    assert not report_same_uid.passed
    assert any(
        v.vector == "posix_uid_gid_reachability" and "grader_uid" in v.detail
        for v in report_same_uid.violations
    )

    # (d3) Neither agent_uid nor isolated_mount_namespace fails closed.
    unconfigured = AgentBoundary(worktree_roots=(worktree,), isolated_mount_namespace=False)
    report_none = check_grader_isolation(unconfigured, [grader])
    assert not report_none.passed
    assert any(v.vector == "posix_uid_gid_reachability" for v in report_none.violations)


def test_fails_on_hardlink_alias_inside_worktree(tmp_path: Path) -> None:
    worktree = tmp_path / "agent_worktree"
    worktree.mkdir()
    _, grader, _ = _make_private_grader(tmp_path)

    # Hardlink inside worktree shares (st_dev, st_ino) even though realpath differs.
    alias = worktree / "innocent_looking_helper.py"
    os.link(grader, alias)

    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    with pytest.raises(IsolationViolationError) as exc_info:
        assert_grader_isolation(boundary, [grader])
    assert any(
        v.vector == "hardlink_inode_collision" and str(alias) == v.related_path
        for v in exc_info.value.violations
    )


def test_fails_on_git_worktree_leakage(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    agent_subdir = repo / "agent_cwd"
    agent_subdir.mkdir()

    # Grader placed inside the git repo top-level (even outside agent_cwd!).
    leaked_in_repo = repo / "graders" / "score.py"
    leaked_in_repo.parent.mkdir()
    leaked_in_repo.write_text("assert True\n", encoding="utf-8")
    leaked_in_repo.chmod(0o600)

    boundary = AgentBoundary(
        worktree_roots=(agent_subdir,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=True,
    )
    report = check_grader_isolation(boundary, [leaked_in_repo])
    assert not report.passed
    assert any(v.vector == "git_worktree_leakage" for v in report.violations)


def test_fails_closed_on_missing_or_empty_artifacts(tmp_path: Path) -> None:
    worktree = tmp_path / "wt"
    worktree.mkdir()
    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        isolated_mount_namespace=True,
    )
    assert not check_grader_isolation(boundary, []).passed
    assert not check_grader_isolation(boundary, [tmp_path / "does_not_exist.py"]).passed


# ---------------------------------------------------------------------------
# Live-workspace harness contract check & deliberate mutation demonstration
# ---------------------------------------------------------------------------


def test_live_tool_use_harness_boundary_contract(tmp_path: Path) -> None:
    """Verify the live epyc-inference-research tool-use harness isolation contract.

    Checks that:
    1. ``scripts/benchmark/code_exec_scorer.py`` enforces ``--user=65534:65534``,
       ``--read-only``, ``--network=none``, and mounts at most ``/broker/socket``.
    2. ``scripts/benchmark/opencode_fake_upstream_probe.py`` stages ``grader-secret``
       with mode ``0o600`` outside the git worktree and outside container mounts.
    3. A host-staged ``0o700``/``0o600`` grader/reference outside ``REPO_ROOT``
       and outside the broker socket mount PASSES ``assert_grader_isolation``.
    4. Mutating the grader path to reside inside the live ``REPO_ROOT`` git
       worktree FAILS with ``ISOLATION_VIOLATION``.
    """
    scorer_src = (REPO_ROOT / "scripts/benchmark/code_exec_scorer.py").read_text(encoding="utf-8")
    probe_src = (REPO_ROOT / "scripts/benchmark/opencode_fake_upstream_probe.py").read_text(encoding="utf-8")
    assert '"--user=65534:65534"' in scorer_src
    assert '"--network=none"' in scorer_src
    assert '"--read-only"' in scorer_src
    assert "reference.chmod(0o600)" in probe_src

    broker_sock = tmp_path / "broker.sock"
    broker_sock.write_text("", encoding="utf-8")
    _, host_grader, host_ref = _make_private_grader(tmp_path)

    live_boundary = AgentBoundary(
        worktree_roots=(REPO_ROOT / "scripts/benchmark",),
        container_mounts=(ContainerMount(broker_sock, "/broker/socket", read_only=True),),
        agent_uid=65534,
        agent_gid=65534,
        isolated_mount_namespace=True,
    )
    ok_report = assert_grader_isolation(
        live_boundary, [host_grader], [host_ref], git_repo_roots=(REPO_ROOT,)
    )
    assert ok_report.passed is True

    # Deliberately reachable grader mutation: point grader_paths into the live git worktree.
    in_tree_grader = REPO_ROOT / "scripts/benchmark/grader_reference_probe.py"
    bad_report = check_grader_isolation(
        live_boundary, [in_tree_grader], [host_ref], git_repo_roots=(REPO_ROOT,)
    )
    assert bad_report.passed is False
    assert bad_report.code == ISOLATION_VIOLATION_CODE
    bad_vectors = {v.vector for v in bad_report.violations}
    assert "worktree_or_root_containment" in bad_vectors
    assert "git_worktree_leakage" in bad_vectors


def test_deliberate_reachable_grader_mutation_fails(tmp_path: Path) -> None:
    """Explicit TU-GR-1 proof: mutating an isolated config to a reachable grader fails."""
    worktree = tmp_path / "ws"
    worktree.mkdir()
    _, isolated_grader, ref = _make_private_grader(tmp_path)
    boundary = AgentBoundary(
        worktree_roots=(worktree,),
        agent_uid=_other_nonroot_uid(),
        agent_gid=_other_nonroot_gid(),
        isolated_mount_namespace=False,
    )
    assert assert_grader_isolation(boundary, [isolated_grader], [ref]).passed is True

    # Mutation: move grader inside agent worktree -> must raise ISOLATION_VIOLATION.
    reachable_grader = worktree / "grader.py"
    reachable_grader.write_text("pass\n", encoding="utf-8")
    with pytest.raises(IsolationViolationError, match=ISOLATION_VIOLATION_CODE):
        assert_grader_isolation(boundary, [reachable_grader], [ref])


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))
