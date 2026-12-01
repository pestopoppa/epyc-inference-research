"""Live kernel and contract tests for EV-32 (cgroup v2) and EV-33 (bwrap + Landlock/seccomp)."""

from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

import pytest

from scripts.benchmark import code_exec_isolation as iso
from scripts.benchmark import code_exec_scorer as scorer


# ---------------------------------------------------------------------------
# Group A: Live host capability probe (honest, read-only)
# ---------------------------------------------------------------------------


def test_live_host_capability_probe_schema_and_truthfulness():
    cg_root = Path("/sys/fs/cgroup")
    before_sub = (cg_root / "cgroup.subtree_control").read_text() if cg_root.exists() else None
    rowflow_type_before = (
        (cg_root / "rowflow" / "cgroup.type").read_text().strip()
        if (cg_root / "rowflow" / "cgroup.type").exists()
        else None
    )

    caps = scorer.probe_host_isolation_capabilities()

    assert caps["arch"] == "x86_64"
    assert caps["cgroup_v2"]["mounted_cgroup2"] is True
    assert "pids" in caps["cgroup_v2"]["parent_controllers"]
    assert caps["cgroup_v2"]["child_leaf_creatable"] is True
    assert caps["cgroup_v2"]["cgroup_kill_available"] is True
    assert caps["landlock"]["available"] is True
    assert caps["landlock"]["abi_version"] >= 4
    assert caps["landlock"]["tcp_net_deny_supported"] is True
    assert caps["seccomp_bpf"]["available"] is True
    assert "socket" in caps["seccomp_bpf"]["denied_syscalls"]
    assert "io_uring_setup" in caps["seccomp_bpf"]["denied_syscalls"]
    assert caps["recommended_backend"] in ("bubblewrap", "landlock_seccomp")

    # Probe must NEVER mutate parent subtree_control or invalidate sibling domain cgroups.
    if before_sub is not None:
        assert (cg_root / "cgroup.subtree_control").read_text() == before_sub
    if rowflow_type_before is not None:
        assert (cg_root / "rowflow" / "cgroup.type").read_text().strip() == rowflow_type_before


# ---------------------------------------------------------------------------
# Group B: EV-32 live cgroup v2 leaf, atomic cgroup.kill, affinity, strict mode
# ---------------------------------------------------------------------------


def test_live_cgroup_benign_scoring_and_membership():
    code = (
        "from pathlib import Path\n"
        "cg = Path('/proc/self/cgroup').read_text().strip()\n"
        "print(cg)\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        code, "", 5, 4, 256, isolation="scaffold", cgroup=True, cgroup_pids_max=64
    )
    assert ok, out
    assert "/codeexec_" in out
    assert tel["cgroup_enabled"] is True
    assert tel["cgroup_leaf_used"] is True
    assert tel["cgroup_pids_max"] == 64
    assert tel["cgroup_kill_used"] is True
    assert tel["cgroup_reaped"] is True
    assert tel["cgroup_removed"] is True

    # Verify zero leaked leaves for our PID under /sys/fs/cgroup
    leaked = list(Path("/sys/fs/cgroup").glob(f"codeexec_{os.getpid()}_*"))
    assert leaked == []


def test_live_cgroup_atomic_kill_reaps_detached_setsid_grandchild_on_exit():
    """A detached setsid() grandchild escapes os.killpg; cgroup.kill must reap it."""
    code = (
        "import subprocess, sys\n"
        "gc = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        ")\n"
        "print(gc.pid, flush=True)\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        code, "", 5, 4, 256, isolation="scaffold", cgroup=True
    )
    assert ok, out
    gc_pid = int(out.strip())
    assert tel["cgroup_leaf_used"] is True
    assert tel["cgroup_kill_used"] is True
    assert tel["cgroup_reaped"] is True
    assert tel["cgroup_removed"] is True

    # Detached grandchild must already be dead via atomic cgroup.kill.
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)


def test_live_cgroup_atomic_kill_reaps_detached_grandchild_on_timeout(tmp_path):
    pid_file = tmp_path / "gc.pid"
    code = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "gc = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        ")\n"
        f"Path({str(pid_file)!r}).write_text(str(gc.pid))\n"
        "time.sleep(60)\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        code, "", 1, 4, 256, isolation="scaffold", cgroup=True
    )
    assert not ok and out == "__timeout__"
    assert tel["cgroup_kill_used"] is True
    assert tel["cgroup_reaped"] is True
    assert tel["cgroup_removed"] is True
    if pid_file.exists():
        gc_pid = int(pid_file.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)


def test_live_eval_quadrant_112_119_affinity_enforcement():
    caller = os.sched_getaffinity(0)
    quadrant = iso.parse_cpuset("112-119")
    if not quadrant.issubset(caller):
        pytest.skip("eval quadrant 112-119 not in caller CPU affinity")

    code = "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))\n"
    ok, out, tel = scorer._run_once_with_telemetry(
        code, "", 5, 4, 256, isolation="auto", cgroup=True, cgroup_cpuset="112-119"
    )
    assert ok, out
    assert json.loads(out) == list(range(112, 120))
    assert tel["cgroup_cpuset"] == "112-119"
    assert tel["cgroup_cpuset_enforced"] or tel["sched_affinity_enforced"]


def test_live_strict_cgroup_fails_closed_when_controllers_undelegated():
    probe = scorer.probe_cgroup_v2()
    if probe["pids_delegated"] and probe["memory_delegated"]:
        pytest.skip("host cgroup parent already delegates pids and memory")

    with pytest.raises(scorer.SandboxUnavailable, match="strict cgroup enforcement failed"):
        scorer._run_once(
            "print(1)", "", 5, 4, 256, isolation="scaffold", cgroup=True, strict_cgroup=True
        )
    # Must clean up the leaf on fail-closed abort
    leaked = list(Path("/sys/fs/cgroup").glob(f"codeexec_{os.getpid()}_*"))
    assert leaked == []


def test_live_cgroup_pids_max_blocks_fork_and_thread_bomb():
    probe = scorer.probe_cgroup_v2()
    if not probe["pids_delegated"]:
        pytest.skip(
            f"cgroup v2 pids controller not delegated on {probe['parent']}: "
            f"{probe['undelegated_reason']}"
        )

    bomb = (
        "import threading, time\n"
        "barrier = threading.Event()\n"
        "errors = []\n"
        "threads = []\n"
        "for _ in range(24):\n"
        "    t = threading.Thread(target=barrier.wait, args=(5,))\n"
        "    try:\n"
        "        t.start()\n"
        "        threads.append(t)\n"
        "    except RuntimeError as exc:\n"
        "        errors.append(str(exc))\n"
        "barrier.set()\n"
        "for t in threads:\n"
        "    t.join(timeout=2)\n"
        "print(f'started={len(threads)} errors={len(errors)}')\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        bomb,
        "",
        10,
        6,
        256,
        isolation="scaffold",
        cgroup=iso.CgroupConfig(enabled=True, pids_max=6, memory_max_bytes=None, strict=True),
    )
    assert ok, out
    assert tel["cgroup_pids_max_enforced"] is True
    assert tel["cgroup_pids_max"] == 6
    assert (tel["cgroup_pids_max_events"] or 0) >= 1
    assert "errors=0" not in out


# ---------------------------------------------------------------------------
# Group C: EV-32 delegated cgroup v2 contract & safety invariants
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_delegated_cgroup(tmp_path, monkeypatch):
    parent = tmp_path / "delegated_cg"
    parent.mkdir()
    (parent / "cgroup.type").write_text("domain\n")
    (parent / "cgroup.controllers").write_text("cpuset cpu memory pids\n")
    (parent / "cgroup.subtree_control").write_text("cpuset memory pids\n")
    (parent / "cgroup.procs").write_text("")
    monkeypatch.setattr(iso, "_verify_cgroup2_mount", lambda _p: None)

    orig_mkdir = Path.mkdir

    def fake_mkdir(self, *args, **kwargs):
        orig_mkdir(self, *args, **kwargs)
        if self.parent == parent:
            (self / "cgroup.type").write_text("domain\n")
            (self / "cgroup.controllers").write_text("cpuset memory pids\n")
            (self / "cgroup.procs").write_text("")
            (self / "cgroup.events").write_text("populated 0\nfrozen 0\n")
            (self / "cgroup.kill").write_text("")
            (self / "pids.max").write_text("max\n")
            (self / "pids.peak").write_text("12\n")
            (self / "pids.events").write_text("max 7\n")
            (self / "memory.max").write_text("max\n")
            (self / "memory.swap.max").write_text("max\n")
            (self / "memory.oom.group").write_text("0\n")
            (self / "memory.peak").write_text("67108864\n")
            (self / "memory.events").write_text("low 0\nhigh 0\nmax 1\noom 1\noom_kill 1\n")
            (self / "cpuset.cpus").write_text("\n")
            (self / "cpuset.cpus.effective").write_text("112-119\n")

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)

    def fake_write(p: Path, v: str | int) -> None:
        p.write_text(f"{v}\n")
        if p.name == "cpuset.cpus":
            (p.parent / "cpuset.cpus.effective").write_text(f"{v}\n")

    monkeypatch.setattr(iso, "_write_cgroup_control", fake_write)

    # Mock rmdir so non-empty fake kernfs dir can be cleanly torn down in unit test
    orig_rmdir = Path.rmdir

    def fake_rmdir(self):
        if self.parent == parent:
            for item in list(self.iterdir()):
                item.unlink()
        orig_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", fake_rmdir)
    return parent


def test_delegated_cgroup_writes_pids_memory_cpuset_and_harvests_telemetry(fake_delegated_cgroup):
    caller = os.sched_getaffinity(0)
    cpuset = "112-119" if iso.parse_cpuset("112-119").issubset(caller) else str(min(caller))
    cfg = iso.CgroupConfig(
        enabled=True,
        parent=str(fake_delegated_cgroup),
        pids_max=12,
        memory_max_bytes=128 * 1024 * 1024,
        memory_swap_max=0,
        oom_group=True,
        cpuset_cpus=cpuset,
        strict=True,
    )
    cg = iso.CgroupV2Subtree(cfg)
    cg.prepare()
    assert cg.leaf is not None
    assert (cg.leaf / "pids.max").read_text().strip() == "12"
    assert (cg.leaf / "memory.max").read_text().strip() == str(128 * 1024 * 1024)
    assert (cg.leaf / "memory.swap.max").read_text().strip() == "0"
    assert (cg.leaf / "memory.oom.group").read_text().strip() == "1"
    assert (cg.leaf / "cpuset.cpus").read_text().strip() == cpuset

    tel = iso.IsolationTelemetry(requested_isolation="auto", isolation_backend="landlock_seccomp")
    cg.cleanup(tel)
    d = tel.to_dict()
    assert d["cgroup_pids_max_enforced"] is True
    assert d["cgroup_pids_peak"] == 12
    assert d["cgroup_pids_max_events"] == 7
    assert d["cgroup_memory_max_enforced"] is True
    assert d["cgroup_memory_peak"] == 67108864
    assert d["cgroup_memory_oom_kills"] == 1
    assert d["cgroup_cpuset_enforced"] is True
    assert d["cgroup_kill_used"] is True
    assert d["cgroup_reaped"] is True
    assert d["cgroup_removed"] is True
    assert not cg.leaf.exists()


def test_cgroup_refuses_symlinks_non_cgroup2_and_bad_values(tmp_path):
    # Real non-cgroup2 regular directory must be refused
    with pytest.raises(scorer.SandboxUnavailable, match="cgroup2"):
        iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, parent=str(tmp_path))).prepare()

    # Symlink parent must be refused
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(scorer.SandboxUnavailable, match="symlink"):
        iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, parent=str(link_dir))).prepare()

    # Invalid pids_max, memory_max_bytes, cpuset
    for bad_pids in (0, -5, True):
        with pytest.raises(scorer.SandboxUnavailable, match="pids_max"):
            iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, pids_max=bad_pids))
    for bad_mem in (0, 1024, True):
        with pytest.raises(scorer.SandboxUnavailable, match="memory_max_bytes"):
            iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, memory_max_bytes=bad_mem))
    with pytest.raises(scorer.SandboxUnavailable):
        iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, cpuset_cpus="bad;cmd"))


def test_cgroup_never_mutates_non_empty_or_shared_parent_subtree_control(tmp_path, monkeypatch):
    parent = tmp_path / "shared_cg"
    parent.mkdir()
    (parent / "cgroup.type").write_text("domain\n")
    (parent / "cgroup.controllers").write_text("cpuset memory pids\n")
    (parent / "cgroup.subtree_control").write_text("")
    (parent / "cgroup.procs").write_text("12345\n")
    (parent / "rowflow").mkdir()
    monkeypatch.setattr(iso, "_verify_cgroup2_mount", lambda _p: None)

    cfg = iso.CgroupConfig(
        enabled=True,
        parent=str(parent),
        pids_max=32,
        strict=True,
        auto_enable_empty_parent=True,
    )
    cg = iso.CgroupV2Subtree(cfg)
    with pytest.raises(scorer.SandboxUnavailable):
        cg.prepare()
    # Parent subtree_control MUST remain untouched!
    assert (parent / "cgroup.subtree_control").read_text() == ""


def test_cgroup_auto_enables_only_when_parent_is_empty_domain(tmp_path, monkeypatch):
    parent = tmp_path / "empty_delegated"
    parent.mkdir()
    (parent / "cgroup.type").write_text("domain\n")
    (parent / "cgroup.controllers").write_text("cpuset memory pids\n")
    (parent / "cgroup.subtree_control").write_text("")
    (parent / "cgroup.procs").write_text("")
    monkeypatch.setattr(iso, "_verify_cgroup2_mount", lambda _p: None)
    monkeypatch.setattr(iso, "_write_cgroup_control", lambda p, v: p.write_text(f"{v}\n"))

    orig_mkdir = Path.mkdir

    def fake_mkdir(self, *args, **kwargs):
        orig_mkdir(self, *args, **kwargs)
        if self.parent == parent:
            (self / "cgroup.type").write_text("domain\n")
            (self / "cgroup.controllers").write_text("cpuset memory pids\n")
            (self / "cgroup.procs").write_text("")
            (self / "cgroup.events").write_text("populated 0\n")
            (self / "cgroup.kill").write_text("")
            (self / "pids.max").write_text("max\n")
            (self / "memory.max").write_text("max\n")
            (self / "cpuset.cpus").write_text("\n")
            (self / "cpuset.cpus.effective").write_text("112-119\n")

    orig_rmdir = Path.rmdir

    def fake_rmdir(self):
        if self.parent == parent:
            for item in list(self.iterdir()):
                item.unlink()
        orig_rmdir(self)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    monkeypatch.setattr(Path, "rmdir", fake_rmdir)

    cfg = iso.CgroupConfig(
        enabled=True,
        parent=str(parent),
        pids_max=32,
        memory_max_bytes=64 * 1024 * 1024,
        cpuset_cpus="112-119",
        strict=True,
        auto_enable_empty_parent=True,
    )
    cg = iso.CgroupV2Subtree(cfg)
    cg.prepare()
    try:
        sub = (parent / "cgroup.subtree_control").read_text().split()
        assert set(sub) == {"+pids", "+memory", "+cpuset"}
        assert cg.pids_max_enforced and cg.memory_max_enforced and cg.cpuset_enforced
    finally:
        cg.cleanup()


@pytest.mark.parametrize("bad_type", ["threaded", "domain invalid", "domain threaded"])
def test_cgroup_refuses_non_domain_parent(tmp_path, monkeypatch, bad_type):
    parent = tmp_path / "bad_type_cg"
    parent.mkdir()
    (parent / "cgroup.type").write_text(f"{bad_type}\n")
    (parent / "cgroup.controllers").write_text("pids\n")
    (parent / "cgroup.subtree_control").write_text("pids\n")
    (parent / "cgroup.procs").write_text("")
    monkeypatch.setattr(iso, "_verify_cgroup2_mount", lambda _p: None)

    with pytest.raises(scorer.SandboxUnavailable, match="must be type 'domain'"):
        iso.CgroupV2Subtree(iso.CgroupConfig(enabled=True, parent=str(parent))).prepare()


# ---------------------------------------------------------------------------
# Group D: EV-33 bubblewrap wrapper contract & automatic probe/fallback
# ---------------------------------------------------------------------------


def test_bubblewrap_command_invariants_allowlist_and_ro_root(tmp_path):
    bwrap = tmp_path / "bwrap"
    bwrap.write_text("#!/bin/sh\nexit 0\n")
    bwrap.chmod(0o755)
    src = tmp_path / "sol.py"
    src.write_text("print(1)\n")

    cmd_allow = scorer._bubblewrap_command("/usr/bin/python3", src, str(bwrap), "M1")
    for flag in (
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
    ):
        assert flag in cmd_allow
    binds = [(cmd_allow[i + 1], cmd_allow[i + 2]) for i, v in enumerate(cmd_allow) if v == "--ro-bind"]
    assert binds == [("/usr", "/usr"), (str(src), "/work/sol.py")]
    assert cmd_allow[cmd_allow.index("--tmpfs") : cmd_allow.index("--tmpfs") + 2] == ["--tmpfs", "/tmp"]
    assert cmd_allow[-2] == "M1"

    cmd_root = scorer._bubblewrap_command(
        "/opt/venv/bin/python3", src, str(bwrap), "M2", ro_root=True
    )
    assert "--unshare-net" in cmd_root
    assert "--die-with-parent" in cmd_root
    assert "--new-session" in cmd_root
    binds_root = [(cmd_root[i + 1], cmd_root[i + 2]) for i, v in enumerate(cmd_root) if v == "--ro-bind"]
    assert binds_root == [("/", "/"), (str(src), "/work/sol.py")]
    assert cmd_root[cmd_root.index("--tmpfs") : cmd_root.index("--tmpfs") + 2] == ["--tmpfs", "/tmp"]
    assert cmd_root[-2] == "M2"


def test_auto_mode_selects_bubblewrap_when_probe_reports_usable(monkeypatch, tmp_path):
    bwrap = tmp_path / "bwrap"
    bwrap.write_text("stub")
    bwrap.chmod(0o755)
    monkeypatch.setattr(
        scorer,
        "probe_bubblewrap_usable",
        lambda _exe: {"usable": True, "error": None, "apparmor_restrict_unprivileged_userns": 0},
    )

    captured_args: list[str] = []

    class FakeProc:
        returncode = 0
        pid = 999

        def __init__(self, args, **kwargs):
            captured_args.extend(args)
            self.args = args

        def communicate(self, **kwargs):
            return self.args[-2] + "42\n", ""

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    ok, out, tel = scorer._run_once_with_telemetry(
        "print(42)",
        "",
        5,
        4,
        256,
        python_exe="/usr/bin/python3",
        isolation="auto",
        bwrap_exe=str(bwrap),
        cgroup=False,
    )
    assert ok and out == "42\n"
    assert tel["isolation_backend"] == "bubblewrap"
    assert tel["fallback_reason"] is None
    assert "--unshare-net" in captured_args
    assert "--new-session" in captured_args
    assert "--die-with-parent" in captured_args


def test_auto_mode_fails_closed_if_both_bwrap_and_landlock_unavailable(monkeypatch):
    monkeypatch.setattr(
        scorer,
        "probe_bubblewrap_usable",
        lambda _exe: {
            "usable": False,
            "error": "bwrap absent",
            "apparmor_restrict_unprivileged_userns": 1,
        },
    )
    monkeypatch.setattr(iso, "probe_landlock_abi", lambda: 0)

    with pytest.raises(scorer.SandboxUnavailable, match="Landlock LSM is unavailable"):
        scorer._run_once("print(1)", "", 5, 4, 256, isolation="auto", cgroup=False)


def test_auto_mode_falls_back_to_landlock_seccomp_on_restricted_host():
    bwrap_probe = scorer.probe_bubblewrap_usable()
    ok, out, tel = scorer._run_once_with_telemetry("print(2 + 2)", "", 5, 4, 256, isolation="auto")
    assert ok and out.strip() == "4"
    if not bwrap_probe["usable"]:
        assert tel["isolation_backend"] == "landlock_seccomp"
        assert tel["fallback_reason"] is not None
        assert tel["landlock_abi"] >= 4
        assert tel["landlock_enforced"] is True
        assert tel["landlock_net_denied"] is True
        assert tel["seccomp_enforced"] is True
    else:
        assert tel["isolation_backend"] == "bubblewrap"


# ---------------------------------------------------------------------------
# Group E: EV-33 live kernel-enforced FS & network denial proofs
# ---------------------------------------------------------------------------


def test_live_landlock_seccomp_allows_benign_scoring_and_scratch_io():
    res = scorer.score_code(
        "```python\n"
        "import os, tempfile\n"
        "with open('local.txt', 'w') as f:\n"
        "    f.write('ok')\n"
        "assert open('local.txt').read() == 'ok'\n"
        "with tempfile.NamedTemporaryFile('w+') as tf:\n"
        "    tf.write('tmp')\n"
        "    tf.flush()\n"
        "with open('/dev/null', 'w') as dn:\n"
        "    dn.write('discard')\n"
        "os.unlink('local.txt')\n"
        "print(int(input()) * 7)\n"
        "```",
        [{"input": "6", "output": "42"}],
        isolation="auto",
    )
    assert res["correct"] is True
    assert res["isolation"]["isolation_backend"] in ("bubblewrap", "landlock_seccomp")

    assert scorer.score_functional(
        "def mul(a, b):\n    return a * b\n",
        "def check(candidate):\n    assert candidate(6, 7) == 42\n",
        "mul",
        isolation="landlock",
    )
    assert scorer.score_unittest(
        "def task_func(x):\n    return x + 1\n",
        "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(task_func(41), 42)\n",
        "task_func",
        isolation="landlock",
    )


def test_live_kernel_denies_filesystem_writes_outside_scratch(tmp_path):
    outside_dir = tmp_path / "outside_protected"
    outside_dir.mkdir()
    sentinel = outside_dir / "sentinel.txt"
    sentinel.write_text("intact")
    new_file = outside_dir / "escape.txt"

    probe_code = (
        "import errno, json, os\n"
        f"new_file = {str(new_file)!r}\n"
        f"sentinel = {str(sentinel)!r}\n"
        "results = {}\n"
        "for label, fn in [\n"
        "    ('create', lambda: open(new_file, 'w').write('x')),\n"
        "    ('overwrite', lambda: open(sentinel, 'w').write('pwn')),\n"
        "    ('truncate', lambda: os.truncate(sentinel, 0)),\n"
        "    ('unlink', lambda: os.unlink(sentinel)),\n"
        "]:\n"
        "    try:\n"
        "        fn()\n"
        "        results[label] = 'ALLOWED'\n"
        "    except OSError as exc:\n"
        "        results[label] = errno.errorcode.get(exc.errno, str(exc.errno))\n"
        "print(json.dumps(results, sort_keys=True))\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        probe_code, "", 5, 4, 256, isolation="auto"
    )
    assert ok, out
    verdicts = json.loads(out)
    assert verdicts == {
        "create": "EACCES",
        "overwrite": "EACCES",
        "truncate": "EACCES",
        "unlink": "EACCES",
    }
    assert sentinel.read_text() == "intact"
    assert not new_file.exists()
    assert tel["landlock_enforced"] is True


def test_live_kernel_denies_network_egress_and_io_uring():
    probe_code = (
        "import ctypes, errno, json, socket\n"
        "libc = ctypes.CDLL('libc.so.6', use_errno=True)\n"
        "results = {}\n"
        "def check(label, fn):\n"
        "    try:\n"
        "        res = fn()\n"
        "        if hasattr(res, 'close'):\n"
        "            res.close()\n"
        "        results[label] = 'ALLOWED'\n"
        "    except OSError as exc:\n"
        "        results[label] = errno.errorcode.get(exc.errno, str(exc.errno))\n"
        "check('inet_tcp', lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))\n"
        "check('inet6_udp', lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM))\n"
        "check('unix_sock', lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))\n"
        "check('socketpair', lambda: socket.socketpair())\n"
        "rc = libc.syscall(425, 1, None)\n"
        "err = ctypes.get_errno() if rc < 0 else 0\n"
        "results['io_uring_setup'] = errno.errorcode.get(err, str(err)) if rc < 0 else 'ALLOWED'\n"
        "print(json.dumps(results, sort_keys=True))\n"
    )
    ok, out, tel = scorer._run_once_with_telemetry(
        probe_code, "", 5, 4, 256, isolation="auto"
    )
    assert ok, out
    verdicts = json.loads(out)
    assert verdicts == {
        "inet6_udp": "EACCES",
        "inet_tcp": "EACCES",
        "io_uring_setup": "EACCES",
        "socketpair": "EACCES",
        "unix_sock": "EACCES",
    }
    assert tel["seccomp_enforced"] is True
    assert tel["landlock_net_denied"] is True


def test_live_landlock_abi4_independently_denies_tcp_bind_and_connect_without_seccomp():
    """Defense-in-depth proof: Landlock ABI 4 LSM denies TCP bind & connect even without seccomp."""
    if iso.probe_landlock_abi() < 4:
        pytest.skip("kernel Landlock ABI < 4")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        with tempfile.TemporaryDirectory(prefix="ll_net_") as scratch:
            plan = iso.prepare_landlock_seccomp_plan(Path(scratch), enable_seccomp=False)
            assert plan["landlock_abi"] >= 4
            assert plan["landlock_net_denied"] is True

            code = (
                "import errno, json, socket\n"
                "res = {}\n"
                "s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "try:\n"
                "    s1.bind(('127.0.0.1', 0))\n"
                "    res['tcp_bind'] = 'ALLOWED'\n"
                "except OSError as exc:\n"
                "    res['tcp_bind'] = errno.errorcode.get(exc.errno, str(exc.errno))\n"
                "finally:\n"
                "    s1.close()\n"
                "s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s2.settimeout(1.0)\n"
                "try:\n"
                f"    s2.connect(('127.0.0.1', {port}))\n"
                "    res['tcp_connect'] = 'ALLOWED'\n"
                "except OSError as exc:\n"
                "    res['tcp_connect'] = errno.errorcode.get(exc.errno, str(exc.errno))\n"
                "finally:\n"
                "    s2.close()\n"
                "print(json.dumps(res, sort_keys=True))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=5,
                preexec_fn=lambda: iso.apply_landlock_and_seccomp(plan),
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            verdicts = json.loads(proc.stdout)
            assert verdicts == {"tcp_bind": "EACCES", "tcp_connect": "EACCES"}


def test_seccomp_bpf_builder_validates_arch_and_x32_and_offsets():
    raw = iso.build_seccomp_bpf_x86_64()
    assert len(raw) % 8 == 0
    insns = [struct.unpack("HBBI", raw[i : i + 8]) for i in range(0, len(raw), 8)]

    # [0] load arch offset 4; [1] JEQ AUDIT_ARCH_X86_64; [2] KILL
    assert insns[0] == (iso.BPF_LD | iso.BPF_W | iso.BPF_ABS, 0, 0, 4)
    assert insns[1] == (iso.BPF_JMP | iso.BPF_JEQ | iso.BPF_K, 1, 0, iso.AUDIT_ARCH_X86_64)
    assert insns[2] == (iso.BPF_RET | iso.BPF_K, 0, 0, iso.SECCOMP_RET_KILL_PROCESS)
    # [3] load nr offset 0; [4] JSET X32_SYSCALL_BIT; [5] KILL
    assert insns[3] == (iso.BPF_LD | iso.BPF_W | iso.BPF_ABS, 0, 0, 0)
    assert insns[4] == (iso.BPF_JMP | iso.BPF_JSET | iso.BPF_K, 0, 1, iso.X32_SYSCALL_BIT)
    assert insns[5] == (iso.BPF_RET | iso.BPF_K, 0, 0, iso.SECCOMP_RET_KILL_PROCESS)

    # Every denied syscall check must jump strictly to the final DENY instruction
    deny_idx = len(insns) - 1
    allow_idx = len(insns) - 2
    assert insns[allow_idx] == (iso.BPF_RET | iso.BPF_K, 0, 0, iso.SECCOMP_RET_ALLOW)
    assert insns[deny_idx] == (
        iso.BPF_RET | iso.BPF_K,
        0,
        0,
        iso.SECCOMP_RET_ERRNO | errno.EACCES,
    )
    seen_nrs = set()
    for idx in range(6, allow_idx):
        code, jt, jf, k = insns[idx]
        assert code == (iso.BPF_JMP | iso.BPF_JEQ | iso.BPF_K)
        assert jf == 0
        assert (idx + 1 + jt) == deny_idx
        seen_nrs.add(k)
    assert seen_nrs == set(iso.SECCOMP_DENIED_SYSCALLS_X86_64.values())
    # Ensure ctypes.c_ushort fits instruction count
    assert len(insns) < (1 << 16)
    assert ctypes.sizeof(iso._LandlockPathBeneathAttr) == 12
    assert ctypes.sizeof(iso._LandlockRulesetAttrV4) == 16
