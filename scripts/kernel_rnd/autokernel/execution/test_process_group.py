"""Regression coverage for owned process-group escalation."""

import ctypes
import os
import signal
import subprocess
import time

import pytest

from ._process_group import terminate_process_group


@pytest.fixture
def child_subreaper():
    """Adopt the orphan so its zombie can be reaped by the test."""
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    try:
        yield
    finally:
        assert libc.prctl(36, previous.value, 0, 0, 0) == 0


def test_sigterm_is_enough():
    with subprocess.Popen(["sleep", "60"], start_new_session=True) as proc:
        def pump(delay):
            time.sleep(delay)
            proc.poll()

        try:
            assert terminate_process_group(proc.pid, grace_s=2, pump=pump) == ("SIGTERM",)
            assert proc.returncode == -signal.SIGTERM
        finally:
            if proc.poll() is None:
                proc.kill()


def test_reaped_leader_with_live_descendant_escalates(child_subreaper):
    with subprocess.Popen(
        ["sh", "-c", "trap '' TERM; sleep 60 >/dev/null 2>&1 & printf '%s\\n' \"$!\""],
        start_new_session=True, stdout=subprocess.PIPE, text=True,
    ) as leader:
        output, _ = leader.communicate(timeout=5)
        assert leader.returncode == 0
        child_pid = int(output)
        child_status = None

        def pump(delay):
            nonlocal child_status
            time.sleep(delay)
            if child_status is None:
                reaped_pid, status = os.waitpid(child_pid, os.WNOHANG)
                if reaped_pid:
                    child_status = status

        try:
            assert os.getpgid(child_pid) == leader.pid
            assert terminate_process_group(
                leader.pid, grace_s=0.1, kill_grace_s=2, pump=pump,
            ) == ("SIGTERM", "SIGKILL")
            assert child_status is not None
            assert os.waitstatus_to_exitcode(child_status) == -signal.SIGKILL
            with pytest.raises(ProcessLookupError):
                os.killpg(leader.pid, 0)
        finally:
            if child_status is None:
                os.kill(child_pid, signal.SIGKILL)
                os.waitpid(child_pid, 0)


@pytest.mark.parametrize("pgid", [0, -1, True, 1.5])
def test_invalid_pgid_is_rejected(pgid):
    with pytest.raises(ValueError, match="pgid must be a positive integer"):
        terminate_process_group(pgid, grace_s=0)
