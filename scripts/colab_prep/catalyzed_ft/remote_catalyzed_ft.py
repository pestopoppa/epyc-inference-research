#!/usr/bin/env python3
"""Colab driver: heartbeat, pip installs, run pilot, atomically pack /content/catalyzed_out.tar.gz."""
import os
import subprocess
import sys
import tarfile
import threading
import time

OUT = os.environ.get("CAT_OUT", "/content/catalyzed_out_dir")
TAR = os.environ.get("CAT_TAR", "/content/catalyzed_out.tar.gz")
T0 = time.time()
STOP = threading.Event()


def heartbeat():
    while not STOP.wait(20):
        print(f"[hb {int(time.time() - T0)}s]", flush=True)


def pack():
    os.makedirs(OUT, exist_ok=True)
    tmp = TAR + ".tmp"
    with tarfile.open(tmp, "w:gz") as t:
        t.add(OUT, arcname="catalyzed_out")
    os.replace(tmp, TAR)
    print(f"[pack] {TAR}", flush=True)


def stage(cmd):
    r = subprocess.run(cmd, check=False)
    pack()
    return r.returncode


def main():
    threading.Thread(target=heartbeat, daemon=True).start()
    rc = 1
    try:
        os.makedirs(OUT, exist_ok=True)
        if stage([sys.executable, "-m", "pip", "install", "-q", "datasets==3.6.0", "accelerate", "transformers"]):
            return 1
        here = os.path.dirname(os.path.abspath(__file__))
        rc = stage([sys.executable, os.path.join(here, "run_colab_catalyzed_ft_pilot.py"), "--out", OUT] + sys.argv[1:])
    finally:
        STOP.set()
        pack()
    return rc


if __name__ == "__main__":
    sys.exit(main())
