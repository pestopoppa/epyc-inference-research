"""Shared host claim provider fixtures."""

from __future__ import annotations

from ..loop import host_claim_provider as hcp
from ..loop import worker_lifecycle as wl

BOOT = "00000000-0000-4000-8000-000000000000"


class Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        self.value += 0.001
        return self.value


class FakeLockBackend:
    """FIXTURE backend: in-memory claims, labelled fake; not host evidence."""

    label = "fake-lock-backend-fixture"

    def __init__(self) -> None:
        self.busy = False
        self.status = "held"
        self.acquired, self.released, self.timeouts = [], [], []
        self.lock_owners: tuple[int, ...] | None = ()
        self.alive = False
        self.boot = BOOT

    def acquire(self, spec, timeout_s):
        self.timeouts.append(timeout_s)
        if self.busy:
            raise hcp.LockBusy("fixture holder")
        index = len(self.acquired) + 1
        handle = hcp.LockHandle(
            self.boot, 4242, 777, (f"{self.boot}:flock:64768:{9000 + index}",), 1,
            0.25 if spec.backend == "cpu" else 0.0,
            () if spec.backend == "cpu" else (spec.device_id,),
            tuple(str(cpu) for cpu in spec.logical_cpus), token=index)
        self.acquired.append(handle)
        return handle

    def observe(self, handle):
        return self.status

    def release(self, handle):
        self.released.append(handle)
        return True

    def owners(self, claim_ids):
        return self.lock_owners

    def holder_alive(self, pid, start_ticks):
        return self.alive

    def current_boot(self):
        return self.boot


def _binding(backend="cpu"):
    return wl.AccountingBinding("a" * 64, "b" * 64, "c" * 64, "d" * 64,
                                "proposal-fixture", backend, "search")


def _request(tmp_path, backend="cpu", binding=True):
    return wl.StageRequest(
        "request-fixture", "b" * 64, "lineage-fixture", "stage-fixture", "sampling",
        ("/usr/bin/true",), {}, tmp_path, "c" * 64, 5.0, 1.0, 0,
        _binding(backend) if binding else None)
