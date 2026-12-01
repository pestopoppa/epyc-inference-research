"""DS41-W-34 (DS41-C94): Per-call cgroup v2 scope & process-group reaping tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from unittest import mock

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel import cgroup_scope as cs  # noqa: E402


def _wait_pid_dead(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not cs.is_pid_alive(pid):
            return True
        time.sleep(0.02)
    return not cs.is_pid_alive(pid)


def test_probe_host_cgroup_capabilities_non_failing(tmp_path: Path) -> None:
    caps = cs.probe_host_cgroup_capabilities()
    assert caps["schema"] == cs.PROBE_SCHEMA
    assert isinstance(caps["procfs_available"], bool)
    assert caps["procfs_available"] is True
    assert caps["pr_set_pdeathsig_available"] is True
    assert caps["recommended_backend"] in cs.VALID_BACKENDS

    # Simulate non-systemd / missing cgroup parent cleanly without raising.
    missing_cg = tmp_path / "no-such-cgroup"
    with mock.patch.object(shutil, "which", return_value=None):
        degraded = cs.probe_host_cgroup_capabilities(cgroup_parent=missing_cg)
    assert degraded["systemd_user_scope_available"] is False
    assert degraded["cgroup2_leaf_creatable"] is False
    assert degraded["recommended_backend"] == cs.BACKEND_PDEATHSIG_PGID


def test_systemd_scope_command_and_mock_teardown() -> None:
    cmd = cs.build_systemd_scope_command(
        ["llama-server", "--port", "8080"],
        unit_name="ak-scope-test.scope",
        systemd_run_bin="/usr/bin/systemd-run",
    )
    assert cmd == [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--unit=ak-scope-test.scope",
        "--property=CollectMode=inactive-or-failed",
        "--",
        "llama-server",
        "--port",
        "8080",
    ]

    fake_caps = {
        "schema": cs.PROBE_SCHEMA,
        "systemd_user_scope_available": True,
        "systemd_run_binary": sys.executable,
        "systemctl_binary": "/usr/bin/systemctl",
        "cgroup2_leaf_creatable": False,
        "cgroup_kill_available": False,
        "recommended_backend": cs.BACKEND_SYSTEMD_USER,
    }
    runner = cs.ScopedSubprocessRunner(backend=cs.BACKEND_SYSTEMD_USER, use_supervisor=False)
    runner._capabilities = fake_caps

    # Verify build_systemd_scope_command is invoked and systemctl --user stop is called on teardown.
    stop_calls: list[list[str]] = []

    def _fake_stop(unit_name: str, *, systemctl_bin: str | None, timeout_s: float = 5.0) -> bool:
        stop_calls.append([str(systemctl_bin), "--user", "stop", unit_name])
        return True

    fake_proc = mock.MagicMock()
    fake_proc.pid = 999999
    fake_proc.poll.return_value = 0
    fake_proc.returncode = 0
    fake_proc.communicate.return_value = ("ok\n", "")

    with (
        mock.patch.object(cs.subprocess, "Popen", return_value=fake_proc) as popen_mock,
        mock.patch.object(cs, "_stop_systemd_unit", side_effect=_fake_stop),
        mock.patch.object(cs, "read_proc_stat", return_value=None),
    ):
        result = runner.run(["echo", "hi"])

    launched_argv = popen_mock.call_args.args[0]
    assert "--user" in launched_argv
    assert "--scope" in launched_argv
    assert "--property=CollectMode=inactive-or-failed" in launched_argv
    assert result.backend == cs.BACKEND_SYSTEMD_USER
    assert result.teardown.systemd_stopped is True
    assert len(stop_calls) == 1
    assert stop_calls[0][1:3] == ["--user", "stop"]


def _run_sigkill_parent_grandchild_test(tmp_path: Path, backend: str) -> None:
    """Spawn parent -> scoped child -> cookie-less setsid() grandchild; SIGKILL parent."""
    pid_file = tmp_path / f"grandchild_{backend}.json"
    module_dir = str(Path(cs.__file__).resolve().parent)

    parent_script = f"""
import json, os, sys, time
sys.path.insert(0, {module_dir!r})
import cgroup_scope as cs

grand_code = '''
import json, os, sys, time
tmp_out = sys.argv[1] + '.part'
with open(tmp_out, 'w') as fh:
    json.dump({{
        'grandchild_pid': os.getpid(),
        'grandchild_sid': os.getsid(0),
        'has_ak_cookie': 'AK_PROC_SCOPE' in os.environ,
    }}, fh)
os.replace(tmp_out, sys.argv[1])
time.sleep(60)
'''

child_code = '''
import os, subprocess, sys, time
env = {{'PATH': os.environ.get('PATH', '/usr/bin:/bin')}}
subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], env=env, start_new_session=True)
time.sleep(60)
'''

runner = cs.ScopedSubprocessRunner(backend={backend!r}, grace_s=0.1, kill_wait_s=3.0)
with runner.popen_scope([sys.executable, '-c', child_code, grand_code, {str(pid_file)!r}]) as scoped:
    meta_tmp = {str(tmp_path / f'meta_{backend}.json.part')!r}
    with open(meta_tmp, 'w') as fh:
        json.dump({{
            'child_pid': scoped.pid,
            'supervisor_pid': scoped.supervisor_pid,
            'cgroup_path': str(scoped.cgroup_path) if scoped.cgroup_path else None,
        }}, fh)
    os.replace(meta_tmp, {str(tmp_path / f'meta_{backend}.json')!r})
    time.sleep(60)
"""
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        env=clean_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and (
        not pid_file.exists() or not (tmp_path / f"meta_{backend}.json").exists()
    ):
        if parent.poll() is not None:
            out, err = parent.communicate()
            pytest.fail(f"parent exited prematurely rc={parent.returncode} err={err!r}")
        time.sleep(0.02)

    assert pid_file.exists(), "grandchild did not start in time"
    grand_info = json.loads(pid_file.read_text(encoding="utf-8"))
    meta_info = json.loads((tmp_path / f"meta_{backend}.json").read_text(encoding="utf-8"))

    grandchild_pid = int(grand_info["grandchild_pid"])
    child_pid = int(meta_info["child_pid"])
    assert grand_info["has_ak_cookie"] is False
    assert cs.is_pid_alive(grandchild_pid) is True
    assert cs.is_pid_alive(child_pid) is True

    # Uncatchable SIGKILL to parent (simulates OOM/timeout SIGKILL of run.py).
    os.kill(parent.pid, signal.SIGKILL)
    parent.wait(timeout=5.0)

    try:
        assert _wait_pid_dead(child_pid, timeout_s=5.0), f"child {child_pid} survived SIGKILL"
        assert _wait_pid_dead(grandchild_pid, timeout_s=5.0), (
            f"cookie-less setsid grandchild {grandchild_pid} survived parent SIGKILL ({backend})"
        )
        if meta_info.get("cgroup_path"):
            cg_path = Path(meta_info["cgroup_path"])
            cg_deadline = time.monotonic() + 3.0
            while cg_path.exists() and time.monotonic() < cg_deadline:
                time.sleep(0.02)
            assert not cg_path.exists(), f"cgroup leaf not removed: {cg_path}"
    finally:
        # Defensive test cleanup only if an assertion is about to fail.
        for pid in (grandchild_pid, child_pid):
            if cs.is_pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def test_sigkilled_parent_reaps_cookieless_setsid_grandchild_pdeathsig_pgid(tmp_path: Path) -> None:
    _run_sigkill_parent_grandchild_test(tmp_path, cs.BACKEND_PDEATHSIG_PGID)


def test_sigkilled_parent_reaps_cookieless_grandchild_cgroup2_leaf(tmp_path: Path) -> None:
    caps = cs.probe_host_cgroup_capabilities()
    if not (caps["cgroup2_leaf_creatable"] and caps["cgroup_kill_available"]):
        pytest.skip(f"cgroup2 leaf not creatable on host: {caps.get('cgroup_leaf_error')}")
    _run_sigkill_parent_grandchild_test(tmp_path, cs.BACKEND_CGROUP2_LEAF)


def test_run_in_scope_timeout_kills_descendants(tmp_path: Path) -> None:
    pid_file = tmp_path / "timeout_grand.txt"
    child_code = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True); "
        "open(sys.argv[1], 'w').write(str(p.pid)); "
        "time.sleep(60)"
    )
    res = cs.run_in_scope(
        [sys.executable, "-c", child_code, str(pid_file)],
        backend="auto",
        timeout_s=0.35,
        grace_s=0.1,
        kill_wait_s=3.0,
    )
    assert res.timed_out is True
    assert res.returncode == -9
    assert res.teardown.verified_dead is True
    assert res.teardown.survivors == ()
    if pid_file.exists():
        grand_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_dead(grand_pid, timeout_s=3.0)


def test_no_pkill_or_pgrep_and_loop_integration_hooks() -> None:
    source = Path(cs.__file__).read_text(encoding="utf-8")
    assert '"pkill"' not in source
    assert "'pkill'" not in source
    assert '"pgrep"' not in source
    assert "'pgrep'" not in source

    hooks = cs.loop_integration_hooks()
    files = {row["file"] for row in hooks["target_call_sites"]}
    assert "scripts/kernel_rnd/autokernel/loop/ak_check.py" in files
    assert "scripts/kernel_rnd/autokernel/loop/actors.py" in files
    assert "scripts/kernel_rnd/autokernel/loop/serving.py" in files
    assert "scripts/kernel_rnd/autokernel/loop/procguard.py" in files
