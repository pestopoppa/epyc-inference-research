from __future__ import annotations

import os
from pathlib import Path
import signal
import time
from ..loop import worker_lifecycle as lifecycle


class MockOwnedContainer:
    """PID-identity mock only; it makes no real containment claim."""

    def __init__(self, root: Path, name: str) -> None:
        self.path = root / name
        self._owned: dict[int, lifecycle.ProcessIdentity] = {}
        self.signals: list[tuple[int, int, int]] = []
        self.killed: list[tuple[int, int]] = []

    def create(self) -> None:
        self.path.mkdir(mode=0o700)

    def identity(self):
        info = self.path.stat()
        return {"path": str(self.path), "dev": info.st_dev, "ino": info.st_ino,
                "uid": info.st_uid, "nlink": info.st_nlink,
                "mode": info.st_mode & 0o777}

    def add(self, pid: int) -> None:
        self._owned[pid] = lifecycle.process_identity(pid)

    def _capture_descendants(self) -> None:
        pending = list(self._owned)
        seen = set(pending)
        while pending:
            parent = pending.pop()
            try:
                raw = Path(f"/proc/{parent}/task/{parent}/children").read_text()
            except OSError:
                continue
            for text in raw.split():
                pid = int(text)
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    self._owned[pid] = lifecycle.process_identity(pid)
                except lifecycle.LifecycleRefused:
                    continue
                pending.append(pid)

    def pids(self) -> tuple[int, ...]:
        self._capture_descendants()
        return tuple(sorted(pid for pid, identity in self._owned.items()
                            if lifecycle.same_process(identity)))

    def populated(self) -> bool:
        return bool(self.pids())

    def signal_all(self, signum: int, identities):
        sent = False
        self._capture_descendants()
        for pid in self.pids():
            identity = self._owned[pid]
            if identities.get(pid) != identity.start_ticks:
                continue
            os.kill(pid, signum)
            self.signals.append((pid, identity.start_ticks, signum))
            sent = True
        return sent

    def kill(self) -> None:
        self._capture_descendants()
        for pid in reversed(self.pids()):
            identity = self._owned[pid]
            if lifecycle.same_process(identity):
                try:
                    os.kill(pid, signal.SIGKILL)
                    self.killed.append((pid, identity.start_ticks))
                except ProcessLookupError:
                    pass

    def wait_empty(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # A local subreaper may adopt an exact owned bootstrap child.
            # Reap only identities captured by this mock; live children return 0
            # and children still parented elsewhere raise ChildProcessError.
            for pid, identity in tuple(self._owned.items()):
                if lifecycle.same_process(identity):
                    try:
                        os.waitpid(pid, os.WNOHANG)
                    except (ChildProcessError, ProcessLookupError):
                        pass
            if not self.populated():
                return True
            time.sleep(0.005)
        return not self.populated()

    def close_and_remove(self) -> None:
        if self.populated():
            raise lifecycle.ContainmentFailure("mock container remains populated")
        self.path.rmdir()
