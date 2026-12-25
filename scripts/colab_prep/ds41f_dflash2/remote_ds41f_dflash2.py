#!/usr/bin/env python3
"""Colab-side launcher: runs the DS41F DFlash2 drafter trainer with a 20 s heartbeat and atomically packs
the outputs to /content/ds41f_dflash2_out.tar.gz (tmp + os.replace, so a partial tar is never visible)."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("DS41F_OUT_DIR", "/content/ds41f_dflash2_out"))
TARBALL = Path(os.environ.get("DS41F_TARBALL", "/content/ds41f_dflash2_out.tar.gz"))
HEARTBEAT_S = float(os.environ.get("DS41F_HEARTBEAT_S", "20"))


def pack(out_dir: Path | None = None, tarball: Path | None = None) -> Path:
    out_dir, tarball = out_dir or OUT_DIR, tarball or TARBALL
    tmp = Path(str(tarball) + ".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for p in sorted(out_dir.rglob("*")):
            if (p.is_file() and not p.name.endswith(".tmp") and p.name != "ckpt.pt"
                    and "synthetic_dump" not in p.parts):
                tf.add(p, arcname=str(p.relative_to(out_dir.parent)))
    os.replace(tmp, tarball)
    return tarball


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = [sys.executable, "-u", str(HERE / "run_colab_ds41f_dflash2_drafter.py"), "--out-dir", str(OUT_DIR), *args]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0, stop = time.time(), threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_S):
            print(f"[heartbeat] t+{int(time.time() - t0)}s trainer alive", flush=True)

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        rc = subprocess.call(cmd)
    finally:
        stop.set()
        th.join(timeout=1)
    pack()  # pack even on failure so logs/checkpoints can be pulled
    print(f"[done] rc={rc} tarball={TARBALL}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
