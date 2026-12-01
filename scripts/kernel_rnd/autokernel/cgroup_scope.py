#!/usr/bin/env python3
"""DS41-W-34 (DS41-C94): Per-call cgroup v2 scope & process-group reaping helper.

Closes the remaining DS41-C84 gap where a ``SIGKILL``ed parent process
(such as ``run.py`` or ``ak_check.py``) can leave cookie-less or
``setsid()``-detached children/grandchildren (e.g. ``llama-server``, compiler
trees) alive.

Architecture (pure Python stdlib; zero ``/tmp/`` files; never uses ``pkill``/``pgrep``):
1. ``probe_host_cgroup_capabilities()`` inspects kernel/procfs/cgroup v2/``systemd-run --user``
   and ``PR_SET_PDEATHSIG`` availability cleanly without failing on container or
   non-systemd hosts.
2. ``ScopedSubprocessRunner`` / ``run_in_scope()`` supports three backends:
   - ``systemd_user_scope``: ``systemd-run --user --scope --unit=<unit>
     --property=CollectMode=inactive-or-failed -- ...`` with
     ``systemctl --user stop <unit>`` teardown.
   - ``cgroup2_leaf``: creates an ephemeral cgroup v2 leaf under ``/sys/fs/cgroup``
     (or configured parent), moves ONLY the workload child into ``cgroup.procs``
     prior to ``exec``, and tears down atomically via ``cgroup.kill``.
   - ``pdeathsig_pgid``: deterministic Linux ``PR_SET_PDEATHSIG(SIGKILL)`` +
     dedicated session/process-group (``start_new_session=True``) + ``/proc/<pid>/stat``
     descendant tree census + ``os.killpg`` / pidfd-verified termination.
3. By default, a tiny stdlib scope supervisor sits between the caller and the
   target workload (``caller -> supervisor -> child -> grandchildren``) connected
   via an anonymous death-pipe + ``PR_SET_PDEATHSIG(SIGTERM)``. If the caller is
   ``SIGKILL``ed, the kernel closes the pipe and delivers ``SIGTERM`` to the
   supervisor, which snapshots ``/proc`` descendants before the child exits and
   atomically reaps the entire scope (even cookie-less ``setsid()`` grandchildren)
   and verifies death via ``/proc/<pid>/stat``.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

SCHEMA = "epyc.autokernel.cgroup_scope.v1"
PROBE_SCHEMA = "epyc.autokernel.cgroup_scope_probe.v1"

BACKEND_SYSTEMD_USER = "systemd_user_scope"
BACKEND_CGROUP2_LEAF = "cgroup2_leaf"
BACKEND_PDEATHSIG_PGID = "pdeathsig_pgid"
VALID_BACKENDS = (BACKEND_SYSTEMD_USER, BACKEND_CGROUP2_LEAF, BACKEND_PDEATHSIG_PGID)

DEFAULT_CGROUP_PARENT = Path("/sys/fs/cgroup")
DEFAULT_PROC_ROOT = Path("/proc")
DEFAULT_GRACE_S = 2.0
DEFAULT_KILL_WAIT_S = 5.0
DEAD_STATES = frozenset({"Z", "X"})

PR_SET_PDEATHSIG = 1
PR_GET_PDEATHSIG = 2


class CgroupScopeError(RuntimeError):
    """Raised when a requested scope backend cannot be initialized or torn down."""


@dataclass(frozen=True)
class ProcStat:
    """Minimal verified fields from ``/proc/<pid>/stat``."""

    pid: int
    ppid: int
    pgrp: int
    session: int
    state: str
    start_ticks: int


@dataclass(frozen=True)
class TeardownReceipt:
    """Verified scope teardown record."""

    backend: str
    unit_name: str | None
    cgroup_path: str | None
    target_pid: int | None
    pgid: int | None
    tracked_pids: tuple[int, ...] = ()
    signalled_term: tuple[int, ...] = ()
    signalled_kill: tuple[int, ...] = ()
    survivors: tuple[int, ...] = ()
    cgroup_removed: bool | None = None
    systemd_stopped: bool | None = None
    verified_dead: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "unit_name": self.unit_name,
            "cgroup_path": self.cgroup_path,
            "target_pid": self.target_pid,
            "pgid": self.pgid,
            "tracked_pids": list(self.tracked_pids),
            "signalled_term": list(self.signalled_term),
            "signalled_kill": list(self.signalled_kill),
            "survivors": list(self.survivors),
            "cgroup_removed": self.cgroup_removed,
            "systemd_stopped": self.systemd_stopped,
            "verified_dead": self.verified_dead,
        }


@dataclass(frozen=True)
class ScopedRunResult:
    """Result returned by ``run_in_scope()`` / ``ScopedSubprocessRunner.run()``."""

    argv: tuple[str, ...]
    backend: str
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    child_pid: int | None
    pgid: int | None
    unit_name: str | None
    cgroup_path: str | None
    teardown: TeardownReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "argv": list(self.argv),
            "backend": self.backend,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "child_pid": self.child_pid,
            "pgid": self.pgid,
            "unit_name": self.unit_name,
            "cgroup_path": self.cgroup_path,
            "teardown": self.teardown.to_dict(),
        }


def _load_libc() -> ctypes.CDLL | None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if hasattr(libc, "prctl"):
            libc.prctl.argtypes = [
                ctypes.c_int,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            libc.prctl.restype = ctypes.c_int
            return libc
    except OSError:
        return None
    return None


def _prctl_set_pdeathsig(sig: int) -> bool:
    libc = _load_libc()
    if libc is None:
        return False
    res = libc.prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0)
    return res == 0


def _prctl_get_pdeathsig() -> int | None:
    libc = _load_libc()
    if libc is None:
        return None
    out = ctypes.c_int(0)
    res = libc.prctl(PR_GET_PDEATHSIG, ctypes.addressof(out), 0, 0, 0)
    if res != 0:
        return None
    return int(out.value)


def read_proc_stat(pid: int, proc_root: Path = DEFAULT_PROC_ROOT) -> ProcStat | None:
    """Parse ``/proc/<pid>/stat`` safely without falling over comm spaces/parens."""
    try:
        text = (Path(proc_root) / str(pid) / "stat").read_text(errors="replace")
        head, sep, tail = text.rpartition(") ")
        if not sep or head.split(" (", 1)[0].strip() != str(pid):
            return None
        fields = tail.split()
        return ProcStat(
            pid=pid,
            ppid=int(fields[1]),
            pgrp=int(fields[2]),
            session=int(fields[3]),
            state=fields[0],
            start_ticks=int(fields[19]),
        )
    except (OSError, ValueError, IndexError):
        return None


def snapshot_proc_tree(proc_root: Path = DEFAULT_PROC_ROOT) -> dict[int, ProcStat]:
    """Snapshot all readable processes from ``proc_root``."""
    table: dict[int, ProcStat] = {}
    try:
        names = os.listdir(proc_root)
    except OSError:
        return table
    for name in names:
        if not name.isdigit():
            continue
        stat = read_proc_stat(int(name), proc_root)
        if stat is not None:
            table[stat.pid] = stat
    return table


def collect_descendant_pids(
    table: Mapping[int, ProcStat],
    root_pid: int,
    *,
    include_root: bool = True,
) -> list[int]:
    """Return all live (non-Z/X) descendant PIDs of ``root_pid`` via ``ppid`` walk."""
    children: dict[int, list[int]] = {}
    for stat in table.values():
        children.setdefault(stat.ppid, []).append(stat.pid)
    ordered: list[int] = []
    seen: set[int] = set()
    stack = [root_pid]
    while stack:
        current = stack.pop(0)
        if current in seen:
            continue
        seen.add(current)
        stat = table.get(current)
        if stat is not None and stat.state not in DEAD_STATES:
            if include_root or current != root_pid:
                ordered.append(current)
        for child_pid in sorted(children.get(current, ())):
            if child_pid not in seen:
                stack.append(child_pid)
    return ordered


def collect_pgid_pids(table: Mapping[int, ProcStat], pgid: int) -> list[int]:
    """Return all live PIDs currently belonging to ``pgid``."""
    return sorted(
        stat.pid
        for stat in table.values()
        if stat.pgrp == pgid and stat.state not in DEAD_STATES
    )


def is_pid_alive(
    pid: int,
    *,
    expected_start_ticks: int | None = None,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> bool:
    """True only if ``pid`` is present, non-zombie/dead, and matches ``start_ticks``."""
    stat = read_proc_stat(pid, proc_root)
    if stat is None or stat.state in DEAD_STATES:
        return False
    if expected_start_ticks is not None and stat.start_ticks != expected_start_ticks:
        return False
    return True


def _send_signal_verified(
    pid: int,
    sig: int,
    *,
    expected_start_ticks: int | None = None,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> bool:
    """Pin ``pid`` with ``pidfd_open`` when available, re-check identity, and signal."""
    if pid <= 0 or pid == os.getpid():
        return False
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(pid)
        except OSError:
            return False
        try:
            current = read_proc_stat(pid, proc_root)
            if current is None or current.state in DEAD_STATES:
                return False
            if expected_start_ticks is not None and current.start_ticks != expected_start_ticks:
                return False
            signal.pidfd_send_signal(fd, sig)
            return True
        except OSError:
            return False
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
    current = read_proc_stat(pid, proc_root)
    if current is None or current.state in DEAD_STATES:
        return False
    if expected_start_ticks is not None and current.start_ticks != expected_start_ticks:
        return False
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def _read_self_cgroup(proc_root: Path = DEFAULT_PROC_ROOT) -> str | None:
    try:
        text = (Path(proc_root) / "self" / "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("0::"):
            return line[3:].strip() or "/"
    return text.strip() or None


def _is_cgroup2_mounted(cgroup_parent: Path, proc_root: Path = DEFAULT_PROC_ROOT) -> bool:
    try:
        mounts = (Path(proc_root) / "mounts").read_text(encoding="utf-8", errors="replace")
        parent_str = os.path.realpath(str(cgroup_parent))
        for line in mounts.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] == "cgroup2":
                mount_point = os.path.realpath(parts[1])
                if parent_str == mount_point or parent_str.startswith(mount_point.rstrip("/") + "/"):
                    return True
    except OSError:
        pass
    return (cgroup_parent / "cgroup.controllers").exists() and (cgroup_parent / "cgroup.procs").exists()


def probe_host_cgroup_capabilities(
    *,
    cgroup_parent: Path | str = DEFAULT_CGROUP_PARENT,
    proc_root: Path | str = DEFAULT_PROC_ROOT,
    probe_systemd_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Probe host cgroup v2, systemd user scopes, and ``PR_SET_PDEATHSIG`` availability.

    Never raises on non-systemd or containerized hosts.
    """
    parent = Path(cgroup_parent)
    proc_path = Path(proc_root)
    uname = os.uname()
    pid = os.getpid()

    procfs_available = read_proc_stat(pid, proc_path) is not None
    pidfd_open_available = False
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
            os.close(fd)
            pidfd_open_available = True
        except OSError:
            pidfd_open_available = False

    pr_get_ok = _prctl_get_pdeathsig() is not None
    setpriv_bin = shutil.which("setpriv")
    pr_set_pdeathsig_available = pr_get_ok or bool(setpriv_bin and os.access(setpriv_bin, os.X_OK))

    cgroup2_mounted = _is_cgroup2_mounted(parent, proc_path)
    cgroup_self_path = _read_self_cgroup(proc_path)
    cgroup2_leaf_creatable = False
    cgroup_kill_available = False
    cgroup_leaf_error: str | None = None

    if cgroup2_mounted and parent.is_dir():
        probe_leaf = parent / f".ak_scope_probe_{pid}_{uuid.uuid4().hex[:8]}"
        try:
            probe_leaf.mkdir()
            cgroup2_leaf_creatable = True
            cgroup_kill_available = (probe_leaf / "cgroup.kill").exists()
        except OSError as exc:
            cgroup_leaf_error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if probe_leaf.exists():
                    probe_leaf.rmdir()
            except OSError:
                pass
    elif not cgroup2_mounted:
        cgroup_leaf_error = f"cgroup2 not mounted at {parent}"
    else:
        cgroup_leaf_error = f"cgroup parent directory missing: {parent}"

    systemd_run_bin = shutil.which("systemd-run")
    systemctl_bin = shutil.which("systemctl")
    systemd_user_scope_available = False
    systemd_user_error: str | None = None

    if systemd_run_bin and systemctl_bin:
        probe_unit = f"ak-scope-probe-{pid}-{uuid.uuid4().hex[:8]}.scope"
        try:
            proc = subprocess.run(
                [
                    systemd_run_bin,
                    "--user",
                    "--scope",
                    "--quiet",
                    f"--unit={probe_unit}",
                    "--property=CollectMode=inactive-or-failed",
                    "--",
                    "true",
                ],
                capture_output=True,
                text=True,
                timeout=max(0.5, float(probe_systemd_timeout_s)),
                check=False,
            )
            if proc.returncode == 0:
                systemd_user_scope_available = True
            else:
                detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
                systemd_user_error = detail[:300]
        except (OSError, subprocess.TimeoutExpired) as exc:
            systemd_user_error = f"{type(exc).__name__}: {exc}"[:300]
    else:
        missing = [
            name
            for name, found in (("systemd-run", systemd_run_bin), ("systemctl", systemctl_bin))
            if not found
        ]
        systemd_user_error = f"missing binary: {', '.join(missing)}"

    if systemd_user_scope_available:
        recommended_backend = BACKEND_SYSTEMD_USER
    elif cgroup2_leaf_creatable and cgroup_kill_available:
        recommended_backend = BACKEND_CGROUP2_LEAF
    else:
        recommended_backend = BACKEND_PDEATHSIG_PGID

    return {
        "schema": PROBE_SCHEMA,
        "kernel_release": uname.release,
        "machine": uname.machine,
        "uid": os.getuid(),
        "pid": pid,
        "procfs_available": procfs_available,
        "pidfd_open_available": pidfd_open_available,
        "pr_set_pdeathsig_available": pr_set_pdeathsig_available,
        "prctl_get_pdeathsig_ok": pr_get_ok,
        "setpriv_binary": setpriv_bin,
        "cgroup_parent": str(parent),
        "cgroup2_mounted": cgroup2_mounted,
        "cgroup_self_path": cgroup_self_path,
        "cgroup2_leaf_creatable": cgroup2_leaf_creatable,
        "cgroup_kill_available": cgroup_kill_available,
        "cgroup_leaf_error": cgroup_leaf_error,
        "systemd_run_binary": systemd_run_bin,
        "systemctl_binary": systemctl_bin,
        "systemd_user_scope_available": systemd_user_scope_available,
        "systemd_user_error": systemd_user_error,
        "recommended_backend": recommended_backend,
    }


def build_systemd_scope_command(
    argv: Sequence[str],
    *,
    unit_name: str,
    systemd_run_bin: str = "systemd-run",
) -> list[str]:
    """Construct the ``systemd-run --user --scope`` invocation with CollectMode."""
    return [
        systemd_run_bin,
        "--user",
        "--scope",
        f"--unit={unit_name}",
        "--property=CollectMode=inactive-or-failed",
        "--",
        *[str(arg) for arg in argv],
    ]


def _make_unit_name(prefix: str = "ak-scope") -> str:
    safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in prefix).strip("-")
    safe_prefix = safe_prefix or "ak-scope"
    return f"{safe_prefix}-{os.getpid()}-{uuid.uuid4().hex[:10]}.scope"


def _stop_systemd_unit(unit_name: str, *, systemctl_bin: str | None, timeout_s: float = 5.0) -> bool:
    if not systemctl_bin:
        return False
    try:
        proc = subprocess.run(
            [systemctl_bin, "--user", "stop", unit_name],
            capture_output=True,
            text=True,
            timeout=max(0.5, timeout_s),
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _kill_cgroup2_leaf(
    leaf_path: Path,
    *,
    timeout_s: float = DEFAULT_KILL_WAIT_S,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> tuple[list[int], list[int], bool]:
    """Atomically kill all tasks in ``leaf_path`` and remove the directory."""
    killed: list[int] = []
    if not leaf_path.exists():
        return killed, [], True

    procs_file = leaf_path / "cgroup.procs"
    kill_file = leaf_path / "cgroup.kill"

    def _read_members() -> list[int]:
        try:
            raw = procs_file.read_text(encoding="ascii", errors="replace")
            return [int(tok) for tok in raw.split() if tok.isdigit()]
        except OSError:
            return []

    initial = _read_members()
    if initial and kill_file.exists():
        try:
            kill_file.write_text("1", encoding="ascii")
            killed.extend(initial)
        except OSError:
            pass

    deadline = time.monotonic() + max(0.2, timeout_s)
    survivors: list[int] = _read_members()
    while survivors and time.monotonic() < deadline:
        for pid in survivors:
            if _send_signal_verified(pid, signal.SIGKILL, proc_root=proc_root):
                if pid not in killed:
                    killed.append(pid)
        time.sleep(0.01)
        survivors = _read_members()

    removed = False
    if not survivors:
        try:
            leaf_path.rmdir()
            removed = not leaf_path.exists()
        except OSError:
            removed = not leaf_path.exists()
    return sorted(set(killed)), sorted(set(survivors)), removed


def _terminate_tree_and_pgid(
    *,
    target_pid: int | None,
    pgid: int | None,
    tracked_identities: Mapping[int, int] | None = None,
    grace_s: float = DEFAULT_GRACE_S,
    kill_wait_s: float = DEFAULT_KILL_WAIT_S,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Terminate tracked descendants and PGID members; verify death via ``/proc``."""
    table = snapshot_proc_tree(proc_root)
    targets: dict[int, int] = dict(tracked_identities or {})

    if target_pid is not None and target_pid in table:
        for pid in collect_descendant_pids(table, target_pid, include_root=True):
            targets.setdefault(pid, table[pid].start_ticks)
    if pgid is not None:
        for pid in collect_pgid_pids(table, pgid):
            targets.setdefault(pid, table[pid].start_ticks)

    targets.pop(os.getpid(), None)
    if not targets:
        return [], [], [], []

    term_sent: list[int] = []
    kill_sent: list[int] = []

    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            pass
    for pid, start_ticks in sorted(targets.items()):
        if _send_signal_verified(pid, signal.SIGTERM, expected_start_ticks=start_ticks, proc_root=proc_root):
            term_sent.append(pid)

    deadline = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < deadline:
        live = {
            pid: st
            for pid, st in targets.items()
            if is_pid_alive(pid, expected_start_ticks=st, proc_root=proc_root)
        }
        if not live:
            break
        time.sleep(0.01)

    live = {
        pid: st
        for pid, st in targets.items()
        if is_pid_alive(pid, expected_start_ticks=st, proc_root=proc_root)
    }
    if live:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        for pid, start_ticks in sorted(live.items()):
            if _send_signal_verified(
                pid, signal.SIGKILL, expected_start_ticks=start_ticks, proc_root=proc_root
            ):
                kill_sent.append(pid)

        kill_deadline = time.monotonic() + max(0.1, kill_wait_s)
        while time.monotonic() < kill_deadline:
            live = {
                pid: st
                for pid, st in targets.items()
                if is_pid_alive(pid, expected_start_ticks=st, proc_root=proc_root)
            }
            if not live:
                break
            time.sleep(0.01)

    survivors = sorted(
        pid
        for pid, st in targets.items()
        if is_pid_alive(pid, expected_start_ticks=st, proc_root=proc_root)
    )
    return sorted(targets), sorted(set(term_sent)), sorted(set(kill_sent)), survivors


def _teardown_scope(
    *,
    backend: str,
    target_pid: int | None,
    pgid: int | None,
    unit_name: str | None = None,
    cgroup_path: Path | None = None,
    systemctl_bin: str | None = None,
    tracked_identities: Mapping[int, int] | None = None,
    grace_s: float = DEFAULT_GRACE_S,
    kill_wait_s: float = DEFAULT_KILL_WAIT_S,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> TeardownReceipt:
    """Execute backend teardown + ``/proc`` verification."""
    # Snapshot descendants BEFORE killing the root child so ppid links remain intact.
    table = snapshot_proc_tree(proc_root)
    snapshot_ids: dict[int, int] = dict(tracked_identities or {})
    if target_pid is not None and target_pid in table:
        for pid in collect_descendant_pids(table, target_pid, include_root=True):
            snapshot_ids.setdefault(pid, table[pid].start_ticks)
    if pgid is not None:
        for pid in collect_pgid_pids(table, pgid):
            snapshot_ids.setdefault(pid, table[pid].start_ticks)

    systemd_stopped: bool | None = None
    if backend == BACKEND_SYSTEMD_USER and unit_name:
        systemd_stopped = _stop_systemd_unit(unit_name, systemctl_bin=systemctl_bin)

    cgroup_killed: list[int] = []
    cgroup_survivors: list[int] = []
    cgroup_removed: bool | None = None
    if cgroup_path is not None:
        for member in _read_cgroup_pids(cgroup_path):
            stat = table.get(member) or read_proc_stat(member, proc_root)
            if stat is not None:
                snapshot_ids.setdefault(member, stat.start_ticks)
        cgroup_killed, cgroup_survivors, cgroup_removed = _kill_cgroup2_leaf(
            cgroup_path, timeout_s=kill_wait_s, proc_root=proc_root
        )

    tracked, term_sent, kill_sent, proc_survivors = _terminate_tree_and_pgid(
        target_pid=target_pid,
        pgid=pgid,
        tracked_identities=snapshot_ids,
        grace_s=grace_s,
        kill_wait_s=kill_wait_s,
        proc_root=proc_root,
    )
    all_kill = sorted(set(kill_sent) | set(cgroup_killed))
    all_survivors = sorted(set(proc_survivors) | set(cgroup_survivors))
    all_tracked = sorted(set(tracked) | set(all_kill))
    verified_dead = (not all_survivors) and (cgroup_removed in (None, True))

    return TeardownReceipt(
        backend=backend,
        unit_name=unit_name,
        cgroup_path=str(cgroup_path) if cgroup_path is not None else None,
        target_pid=target_pid,
        pgid=pgid,
        tracked_pids=tuple(all_tracked),
        signalled_term=tuple(term_sent),
        signalled_kill=tuple(all_kill),
        survivors=tuple(all_survivors),
        cgroup_removed=cgroup_removed,
        systemd_stopped=systemd_stopped,
        verified_dead=verified_dead,
    )


def _read_cgroup_pids(cgroup_path: Path) -> list[int]:
    try:
        raw = (cgroup_path / "cgroup.procs").read_text(encoding="ascii", errors="replace")
        return [int(tok) for tok in raw.split() if tok.isdigit()]
    except OSError:
        return []


def _make_preexec(*, cgroup_path: Path | None, pdeathsig: int = signal.SIGKILL):
    leaf_procs = str(cgroup_path / "cgroup.procs") if cgroup_path is not None else None

    def _preexec() -> None:
        if leaf_procs is not None:
            fd = os.open(leaf_procs, os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            finally:
                os.close(fd)
        _prctl_set_pdeathsig(pdeathsig)

    return _preexec


class ScopedProcess:
    """Handle to a running scoped subprocess with verified teardown."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[Any],
        backend: str,
        unit_name: str | None,
        cgroup_path: Path | None,
        systemctl_bin: str | None,
        child_pid: int,
        pgid: int,
        child_start_ticks: int | None,
        death_w: int | None,
        supervisor_mode: bool,
        grace_s: float,
        kill_wait_s: float,
        proc_root: Path,
    ) -> None:
        self._proc = proc
        self.backend = backend
        self.unit_name = unit_name
        self.cgroup_path = cgroup_path
        self._systemctl_bin = systemctl_bin
        self.pid = child_pid
        self.pgid = pgid
        self.supervisor_pid = proc.pid if supervisor_mode else None
        self._child_start_ticks = child_start_ticks
        self._death_w = death_w
        self._supervisor_mode = supervisor_mode
        self._grace_s = grace_s
        self._kill_wait_s = kill_wait_s
        self._proc_root = proc_root
        self._closed = False
        self.teardown_receipt: TeardownReceipt | None = None

    @property
    def stdout(self):
        return self._proc.stdout

    @property
    def stderr(self):
        return self._proc.stderr

    @property
    def stdin(self):
        return self._proc.stdin

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    def poll(self) -> int | None:
        return self._proc.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._proc.wait(timeout=timeout)

    def communicate(self, input: Any = None, timeout: float | None = None) -> tuple[Any, Any]:
        return self._proc.communicate(input=input, timeout=timeout)

    def terminate(self) -> None:
        self.close()

    def kill(self) -> None:
        self.close(grace_s=0.0)

    def close(self, *, grace_s: float | None = None) -> TeardownReceipt:
        if self._closed and self.teardown_receipt is not None:
            return self.teardown_receipt
        effective_grace = self._grace_s if grace_s is None else float(grace_s)

        # Snapshot child descendants before shutting down so any escaped grandchild is tracked.
        tracked_identities: dict[int, int] = {}
        table = snapshot_proc_tree(self._proc_root)
        if self.pid in table:
            for desc_pid in collect_descendant_pids(table, self.pid, include_root=True):
                tracked_identities[desc_pid] = table[desc_pid].start_ticks
        elif self._child_start_ticks is not None:
            tracked_identities[self.pid] = self._child_start_ticks

        if self._death_w is not None:
            try:
                os.close(self._death_w)
            except OSError:
                pass
            self._death_w = None

        if self._supervisor_mode and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass
            wait_budget = max(0.5, effective_grace + self._kill_wait_s)
            try:
                self._proc.wait(timeout=wait_budget)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.kill()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

        receipt = _teardown_scope(
            backend=self.backend,
            target_pid=self.pid,
            pgid=self.pgid,
            unit_name=self.unit_name,
            cgroup_path=self.cgroup_path,
            systemctl_bin=self._systemctl_bin,
            tracked_identities=tracked_identities,
            grace_s=effective_grace,
            kill_wait_s=self._kill_wait_s,
            proc_root=self._proc_root,
        )

        if self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass

        self.teardown_receipt = receipt
        self._closed = True
        return receipt


class ScopedSubprocessRunner:
    """Launches subprocesses inside per-call cgroup/systemd/PDEATHSIG+PGID scopes."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        cgroup_parent: Path | str = DEFAULT_CGROUP_PARENT,
        proc_root: Path | str = DEFAULT_PROC_ROOT,
        grace_s: float = DEFAULT_GRACE_S,
        kill_wait_s: float = DEFAULT_KILL_WAIT_S,
        use_supervisor: bool = True,
        unit_prefix: str = "ak-scope",
    ) -> None:
        if backend != "auto" and backend not in VALID_BACKENDS:
            raise ValueError(f"unsupported backend {backend!r}; expected 'auto' or {VALID_BACKENDS}")
        self.requested_backend = backend
        self.cgroup_parent = Path(cgroup_parent)
        self.proc_root = Path(proc_root)
        self.grace_s = float(grace_s)
        self.kill_wait_s = float(kill_wait_s)
        self.use_supervisor = bool(use_supervisor)
        self.unit_prefix = unit_prefix
        self._capabilities: dict[str, Any] | None = None

    def capabilities(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._capabilities is None or refresh:
            self._capabilities = probe_host_cgroup_capabilities(
                cgroup_parent=self.cgroup_parent,
                proc_root=self.proc_root,
            )
        return dict(self._capabilities)

    def resolve_backend(self) -> str:
        caps = self.capabilities()
        if self.requested_backend == "auto":
            return str(caps["recommended_backend"])
        if self.requested_backend == BACKEND_SYSTEMD_USER and not caps["systemd_user_scope_available"]:
            raise CgroupScopeError(
                f"systemd_user_scope requested but unavailable: {caps['systemd_user_error']}"
            )
        if self.requested_backend == BACKEND_CGROUP2_LEAF and not (
            caps["cgroup2_leaf_creatable"] and caps["cgroup_kill_available"]
        ):
            raise CgroupScopeError(
                f"cgroup2_leaf requested but unavailable: {caps['cgroup_leaf_error']}"
            )
        return self.requested_backend

    def popen(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        stdin: Any = subprocess.DEVNULL,
        stdout: Any = None,
        stderr: Any = None,
        text: bool = True,
        pass_fds: Sequence[int] = (),
    ) -> ScopedProcess:
        if not argv:
            raise ValueError("argv must not be empty")
        backend = self.resolve_backend()
        caps = self.capabilities()
        unit_name = _make_unit_name(self.unit_prefix)
        cgroup_path: Path | None = None
        if backend == BACKEND_CGROUP2_LEAF:
            cgroup_path = self.cgroup_parent / unit_name
            cgroup_path.mkdir(parents=False, exist_ok=False)

        launch_argv = [str(a) for a in argv]
        if backend == BACKEND_SYSTEMD_USER:
            systemd_run_bin = caps.get("systemd_run_binary") or "systemd-run"
            launch_argv = build_systemd_scope_command(
                launch_argv,
                unit_name=unit_name,
                systemd_run_bin=systemd_run_bin,
            )

        child_env = dict(os.environ if env is None else env)
        child_env["AK_CGROUP_SCOPE_BACKEND"] = backend
        child_env["AK_CGROUP_SCOPE_UNIT"] = unit_name
        if cgroup_path is not None:
            child_env["AK_CGROUP_SCOPE_PATH"] = str(cgroup_path)

        systemctl_bin = caps.get("systemctl_binary")

        if not self.use_supervisor:
            try:
                proc = subprocess.Popen(
                    launch_argv,
                    cwd=str(cwd) if cwd is not None else None,
                    env=child_env,
                    stdin=stdin,
                    stdout=stdout,
                    stderr=stderr,
                    text=text,
                    start_new_session=True,
                    pass_fds=tuple(pass_fds),
                    preexec_fn=_make_preexec(cgroup_path=cgroup_path, pdeathsig=signal.SIGKILL),
                )
            except BaseException:
                if cgroup_path is not None and cgroup_path.exists():
                    try:
                        cgroup_path.rmdir()
                    except OSError:
                        pass
                raise
            stat = read_proc_stat(proc.pid, self.proc_root)
            return ScopedProcess(
                proc=proc,
                backend=backend,
                unit_name=unit_name if backend == BACKEND_SYSTEMD_USER else None,
                cgroup_path=cgroup_path,
                systemctl_bin=systemctl_bin,
                child_pid=proc.pid,
                pgid=proc.pid,
                child_start_ticks=stat.start_ticks if stat else None,
                death_w=None,
                supervisor_mode=False,
                grace_s=self.grace_s,
                kill_wait_s=self.kill_wait_s,
                proc_root=self.proc_root,
            )

        death_r, death_w = os.pipe()
        info_r, info_w = os.pipe()
        os.set_inheritable(death_r, True)
        os.set_inheritable(info_w, True)
        os.set_inheritable(death_w, False)
        os.set_inheritable(info_r, False)

        supervisor_spec = json.dumps(
            {
                "argv": launch_argv,
                "cwd": str(cwd) if cwd is not None else None,
                "backend": backend,
                "unit_name": unit_name if backend == BACKEND_SYSTEMD_USER else None,
                "cgroup_path": str(cgroup_path) if cgroup_path is not None else None,
                "systemctl_bin": systemctl_bin,
                "parent_pid": os.getpid(),
                "death_r": death_r,
                "info_w": info_w,
                "grace_s": self.grace_s,
                "kill_wait_s": self.kill_wait_s,
                "proc_root": str(self.proc_root),
                "pass_fds": [int(fd) for fd in pass_fds],
            }
        )

        sup_argv = [sys.executable, str(Path(__file__).resolve()), "--_supervisor", supervisor_spec]
        sup_pass = tuple(sorted(set(pass_fds) | {death_r, info_w}))

        try:
            proc = subprocess.Popen(
                sup_argv,
                cwd=str(cwd) if cwd is not None else None,
                env=child_env,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                text=text,
                pass_fds=sup_pass,
            )
        except BaseException:
            for fd in (death_r, death_w, info_r, info_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            if cgroup_path is not None and cgroup_path.exists():
                try:
                    cgroup_path.rmdir()
                except OSError:
                    pass
            raise
        finally:
            for fd in (death_r, info_w):
                try:
                    os.close(fd)
                except OSError:
                    pass

        try:
            raw_info = _read_line_fd(info_r, timeout_s=5.0)
        finally:
            try:
                os.close(info_r)
            except OSError:
                pass

        if not raw_info:
            try:
                os.close(death_w)
            except OSError:
                pass
            proc.wait(timeout=2.0)
            if cgroup_path is not None and cgroup_path.exists():
                try:
                    cgroup_path.rmdir()
                except OSError:
                    pass
            raise CgroupScopeError("scope supervisor failed to report child PID")

        info = json.loads(raw_info)
        if "error" in info:
            try:
                os.close(death_w)
            except OSError:
                pass
            proc.wait(timeout=2.0)
            raise CgroupScopeError(f"scope supervisor failed: {info['error']}")

        return ScopedProcess(
            proc=proc,
            backend=backend,
            unit_name=unit_name if backend == BACKEND_SYSTEMD_USER else None,
            cgroup_path=cgroup_path,
            systemctl_bin=systemctl_bin,
            child_pid=int(info["child_pid"]),
            pgid=int(info["pgid"]),
            child_start_ticks=info.get("start_ticks"),
            death_w=death_w,
            supervisor_mode=True,
            grace_s=self.grace_s,
            kill_wait_s=self.kill_wait_s,
            proc_root=self.proc_root,
        )

    @contextmanager
    def popen_scope(
        self,
        argv: Sequence[str],
        **kwargs: Any,
    ) -> Iterator[ScopedProcess]:
        """Context manager ensuring verified scope teardown on any exit path."""
        scoped = self.popen(argv, **kwargs)
        try:
            yield scoped
        finally:
            scoped.close()

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        stdin_text: str | None = None,
    ) -> ScopedRunResult:
        """Run ``argv`` inside a scope, enforce timeout, and guarantee clean teardown."""
        stdin_arg = subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL
        scoped = self.popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=stdin_arg,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        timed_out = False
        stdout = ""
        stderr = ""
        try:
            stdout, stderr = scoped.communicate(input=stdin_text, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            scoped.close()
            try:
                rest_out, rest_err = scoped.communicate(timeout=2.0)
                stdout = (stdout or "") + (rest_out or "")
                stderr = (stderr or "") + (rest_err or "")
            except (subprocess.TimeoutExpired, ValueError, OSError):
                pass
        finally:
            receipt = scoped.close()

        rc = -9 if timed_out else (scoped.returncode if scoped.returncode is not None else -1)
        return ScopedRunResult(
            argv=tuple(str(a) for a in argv),
            backend=scoped.backend,
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            child_pid=scoped.pid,
            pgid=scoped.pgid,
            unit_name=scoped.unit_name,
            cgroup_path=str(scoped.cgroup_path) if scoped.cgroup_path is not None else None,
            teardown=receipt,
        )


def run_in_scope(
    argv: Sequence[str],
    *,
    backend: str = "auto",
    timeout_s: float | None = None,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    cgroup_parent: Path | str = DEFAULT_CGROUP_PARENT,
    grace_s: float = DEFAULT_GRACE_S,
    kill_wait_s: float = DEFAULT_KILL_WAIT_S,
    use_supervisor: bool = True,
) -> ScopedRunResult:
    """Convenience one-shot wrapper around ``ScopedSubprocessRunner.run()``."""
    runner = ScopedSubprocessRunner(
        backend=backend,
        cgroup_parent=cgroup_parent,
        grace_s=grace_s,
        kill_wait_s=kill_wait_s,
        use_supervisor=use_supervisor,
    )
    return runner.run(argv, timeout_s=timeout_s, cwd=cwd, env=env)


def loop_integration_hooks() -> dict[str, Any]:
    """Read-only integration specification for custody-pinned ``autokernel/loop/``."""
    return {
        "schema": "epyc.autokernel.cgroup_scope_integration.v1",
        "module": "scripts/kernel_rnd/autokernel/cgroup_scope.py",
        "non_invasive": True,
        "target_call_sites": [
            {
                "file": "scripts/kernel_rnd/autokernel/loop/ak_check.py",
                "function": "run_bounded",
                "lines": "762-796",
                "hook": (
                    "Replace direct subprocess.Popen + _pdeathsig_prefix() with "
                    "ScopedSubprocessRunner(backend='auto').popen_scope(command, ...) so "
                    "a SIGKILLed ak-check or run.py reaps cookie-less cc1plus/test-backend-ops trees."
                ),
            },
            {
                "file": "scripts/kernel_rnd/autokernel/loop/actors.py",
                "function": "_run_stoppable_in",
                "lines": "834-890",
                "hook": (
                    "Wrap subprocess.Popen inside ScopedSubprocessRunner.popen_scope() alongside "
                    "procguard.current().call_scope(), closing the gap for setsid() tool subshells."
                ),
            },
            {
                "file": "scripts/kernel_rnd/autokernel/loop/serving.py",
                "function": "_measure_once",
                "lines": "1293-1315",
                "hook": (
                    "Launch llama-server via ScopedSubprocessRunner.popen_scope() so a SIGKILLed "
                    "run.py never leaves a port-holding or CPU-burning llama-server orphan."
                ),
            },
            {
                "file": "scripts/kernel_rnd/autokernel/loop/procguard.py",
                "function": "Guard.call_scope",
                "lines": "472-494",
                "hook": (
                    "Keep AK_PROC_SCOPE provenance cookie for cross-process census/MeasurementWatch "
                    "while delegating hard process-tree containment to cgroup_scope.ScopedSubprocessRunner."
                ),
            },
        ],
    }


def _read_line_fd(fd: int, *, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    chunks: list[bytes] = []
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    while time.monotonic() < deadline:
        left_ms = max(1, int((deadline - time.monotonic()) * 1000))
        events = poller.poll(left_ms)
        if not events:
            break
        data = os.read(fd, 4096)
        if not data:
            break
        chunks.append(data)
        if b"\n" in data:
            break
    return b"".join(chunks).decode("utf-8", errors="replace").splitlines()[0] if chunks else ""


def _supervisor_main(spec_json: str) -> int:
    spec = json.loads(spec_json)
    death_r = int(spec["death_r"])
    info_w = int(spec["info_w"])
    parent_pid = int(spec["parent_pid"])
    backend = str(spec["backend"])
    unit_name = spec.get("unit_name")
    cgroup_raw = spec.get("cgroup_path")
    cgroup_path = Path(cgroup_raw) if cgroup_raw else None
    systemctl_bin = spec.get("systemctl_bin")
    grace_s = float(spec.get("grace_s", DEFAULT_GRACE_S))
    kill_wait_s = float(spec.get("kill_wait_s", DEFAULT_KILL_WAIT_S))
    proc_root = Path(spec.get("proc_root", "/proc"))

    _prctl_set_pdeathsig(signal.SIGTERM)
    stop_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        child = subprocess.Popen(
            spec["argv"],
            cwd=spec.get("cwd"),
            start_new_session=True,
            close_fds=True,
            pass_fds=tuple(int(fd) for fd in spec.get("pass_fds", ())),
            preexec_fn=_make_preexec(cgroup_path=cgroup_path, pdeathsig=signal.SIGKILL),
        )
    except Exception as exc:
        os.write(info_w, (json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n").encode())
        os.close(info_w)
        os.close(death_r)
        return 1

    stat = read_proc_stat(child.pid, proc_root)
    payload = {
        "child_pid": child.pid,
        "pgid": child.pid,
        "start_ticks": stat.start_ticks if stat else None,
    }
    os.write(info_w, (json.dumps(payload) + "\n").encode())
    os.close(info_w)

    poller = select.poll()
    poller.register(death_r, select.POLLIN | select.POLLHUP | select.POLLERR)

    child_rc: int | None = None
    tracked_identities: dict[int, int] = {}

    while True:
        # Refresh descendant census while child is alive so setsid() grandchildren stay known.
        table = snapshot_proc_tree(proc_root)
        if child.pid in table:
            for pid in collect_descendant_pids(table, child.pid, include_root=True):
                tracked_identities.setdefault(pid, table[pid].start_ticks)
        if cgroup_path is not None:
            for pid in _read_cgroup_pids(cgroup_path):
                pstat = table.get(pid) or read_proc_stat(pid, proc_root)
                if pstat is not None:
                    tracked_identities.setdefault(pid, pstat.start_ticks)

        child_rc = child.poll()
        if child_rc is not None:
            break

        if stop_requested or os.getppid() != parent_pid:
            stop_requested = True
            break

        try:
            events = poller.poll(25)
        except InterruptedError:
            events = []
        except OSError:
            stop_requested = True
            break

        if events:
            for _fd, mask in events:
                if mask & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                    stop_requested = True
                    break
                if mask & select.POLLIN:
                    try:
                        if not os.read(death_r, 64):
                            stop_requested = True
                            break
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EINTR):
                            stop_requested = True
                            break
        if stop_requested:
            break

    try:
        os.close(death_r)
    except OSError:
        pass

    # On parent death or normal exit, sweep any remaining processes in the scope.
    effective_grace = 0.0 if stop_requested else min(0.2, grace_s)
    _teardown_scope(
        backend=backend,
        target_pid=child.pid,
        pgid=child.pid,
        unit_name=unit_name,
        cgroup_path=cgroup_path,
        systemctl_bin=systemctl_bin,
        tracked_identities=tracked_identities,
        grace_s=effective_grace,
        kill_wait_s=kill_wait_s,
        proc_root=proc_root,
    )
    if child_rc is None:
        try:
            child_rc = child.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child_rc = child.wait()
    return int(child_rc)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="DS41-W-34 cgroup v2 scope helper")
    parser.add_argument("--_supervisor", dest="supervisor_spec", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--probe", action="store_true", help="Print host cgroup/scope capabilities")
    args = parser.parse_args()
    if args.supervisor_spec is not None:
        return _supervisor_main(args.supervisor_spec)
    if args.probe:
        print(json.dumps(probe_host_cgroup_capabilities(), indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
