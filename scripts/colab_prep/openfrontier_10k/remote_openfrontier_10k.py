"""Colab launcher with heartbeat, a process timeout, and atomic artifact export."""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from run_colab_openfrontier_10k_pilot import RECEIPT, write_json

ARCHIVE = Path("/content/openfrontier_out.tar.gz")
MAX_ARCHIVE_BYTES = 80_000_000


def heartbeat(stop, start):
    while not stop.wait(20):
        print(f"[hb {int(time.monotonic() - start)}s]", flush=True)


def pack(output, archive):
    receipt = output / RECEIPT
    state = json.loads(receipt.read_text())
    files = [receipt, *sorted(output.glob("*_manifest.json"))]
    if state.get("adapter_exported"):
        files.extend(output / "adapter" / name for name in
                     ("adapter_config.json", "adapter_model.safetensors"))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with tarfile.open(pending, "w:gz", compresslevel=3) as bundle:
            for file in files:
                bundle.add(file, arcname=str(file.relative_to(output)), recursive=False)
        if pending.stat().st_size >= MAX_ARCHIVE_BYTES:
            raise ValueError(f"Archive exceeds the {MAX_ARCHIVE_BYTES:,}-byte limit")
        os.replace(pending, archive)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Packaged {archive} ({archive.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/openfrontier_run"))
    args, pilot_args = parser.parse_known_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / RECEIPT
    if (output / "checkpoint.pt").exists() and "--resume" not in pilot_args:
        parser.error("Existing checkpoint requires --resume or a new output directory")
    started = time.monotonic()
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, started), daemon=True)
    thread.start()
    write_json(receipt, {"status": "launching", "decision": "NO_GO"})
    try:
        dry_run = "--dry-run" in pilot_args
        if not dry_run:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "peft==0.16.0",
                 "datasets==3.6.0", "accelerate==1.8.1", "transformers==4.53.3"],
                check=True, timeout=360,
            )
        remaining = max(1, 2640 - (time.monotonic() - started))
        script = Path(__file__).with_name("run_colab_openfrontier_10k_pilot.py")
        # Inherit stdout and stderr to stream each unbuffered child update.
        subprocess.run(
            [sys.executable, "-u", str(script), "--output-dir", str(output), *pilot_args],
            check=True, timeout=remaining,
        )
    except BaseException as error:
        state = json.loads(receipt.read_text())
        state.update(status="failed", decision="NO_GO",
                     launcher_error=f"{type(error).__name__}: {error}")
        write_json(receipt, state)
        raise
    finally:
        try:
            pack(output, ARCHIVE)
        finally:
            stop.set()
            thread.join()


if __name__ == "__main__":
    main()
