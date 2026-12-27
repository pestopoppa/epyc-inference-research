#!/usr/bin/env python3
"""Colab-side launcher: runs the DS41F DFlash2 drafter trainer with a 20 s heartbeat and atomically packs
the outputs to /content/ds41f_dflash2_out.tar.gz (tmp + os.replace, so a partial tar is never visible)."""
from __future__ import annotations

import argparse
import os
import shutil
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
TRAINER = "run_colab_ds41f_dflash2_drafter.py"
REPLAY_CONTRACT = "torchspec_replay_contract.py"


def stage_bundle(stage_dir: Path) -> None:
    """Prepare a flat directory for upload to Colab."""
    contract = HERE / REPLAY_CONTRACT
    if not contract.is_file():
        contract = HERE.parent / REPLAY_CONTRACT
    stage_dir.mkdir(parents=True, exist_ok=True)
    for source in (contract, HERE / TRAINER, Path(__file__).resolve()):
        destination = stage_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)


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
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--stage-dir", type=Path)
    options, args = parser.parse_known_args(argv)
    if options.stage_dir is not None:
        if args:
            parser.error("--stage-dir only prepares the upload bundle")
        stage_bundle(options.stage_dir)
        return 0
    cmd = [sys.executable, "-u", str(HERE / TRAINER), "--out-dir", str(OUT_DIR), *args]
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
