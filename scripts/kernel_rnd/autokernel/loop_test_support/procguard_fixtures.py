"""Shared procguard fixtures."""

from __future__ import annotations

import os
from pathlib import Path

from ..loop import procguard


class FakeProc:
    def __init__(self, root: Path):
        self.root = root

    def add(self, pid, *, ppid=1, start=1000, state="S", cpu=0, tty=0, cwd="/", exe="/usr/bin/x",
            scope=None):
        d = self.root / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        tail = [state, ppid, pid, pid, tty, -1, 0, 0, 0, 0, 0, cpu, 0, 0, 0, 20, 0, 1, 0, start,
                0, 0]
        (d / "stat").write_text(f"{pid} (x) " + " ".join(str(v) for v in tail) + "\n")
        env = b"PATH=/bin\0" + ((procguard.ENV_SCOPE + "=" + scope).encode() + b"\0"
                                 if scope else b"")
        (d / "environ").write_bytes(env)
        for name, target in (("cwd", cwd), ("exe", exe)):
            link = d / name
            if link.is_symlink():
                link.unlink()
            os.symlink(target, link)

    def burn(self, pid, cpu):
        stat = (self.root / str(pid) / "stat").read_text().split()
        stat[13] = str(cpu)      # utime (field 14)
        (self.root / str(pid) / "stat").write_text(" ".join(stat) + "\n")
