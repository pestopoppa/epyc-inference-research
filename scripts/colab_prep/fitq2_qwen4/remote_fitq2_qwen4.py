"""Install the pinned CUDA converter and run the gated pilot on Colab."""

import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from run_colab_fitq2_qwen4_pilot import FITQ_SHA, PILOT, cli_main, command, parser

ARCHIVE = Path("/content/fitq2_out.tar.gz")
REPO = "https://github.com/Morrowmake/fitq.git"
LIMIT_BYTES = 200_000_000


def heartbeat(stop):
    start = time.monotonic()
    while not stop.wait(20):
        print(f"[hb {int(time.monotonic() - start)}s]", flush=True)


def setup(root, deadline):
    checkout = Path("/content/fitq-source") / FITQ_SHA
    checkout.mkdir(parents=True, exist_ok=True)
    if not (checkout / ".git").exists():
        command(["git", "init", checkout], deadline)
    git = ["git", "-C", checkout]
    command([*git, "fetch", "--depth=1", REPO, FITQ_SHA], deadline)
    command([*git, "checkout", "--detach", FITQ_SHA], deadline)
    actual = subprocess.check_output([*map(str, git), "rev-parse", "HEAD"],
                                     text=True, timeout=max(0.01, deadline - time.monotonic()))
    if actual.strip() != FITQ_SHA:
        raise ValueError("unexpected FITQ checkout SHA")
    command([sys.executable, "-m", "pip", "install", f"{checkout}[cuda]",
             "datasets==3.6.0", "accelerate", "transformers==5.27.1"], deadline)


def publish(root):
    output = root / "checkpoint"
    control = [
        root / name for name in (f"{PILOT}.json", f"{PILOT}.synthetic.json", "export.json",
                                 "aa.json", "evaluation.json", "budget.json",
                                 "fitq-work/pipeline_state.json")
    ]
    if (output / "fitq_manifest.json").is_file():
        control.extend(output.glob("*.json"))
        control.extend(output.glob("*.sha256"))
    files = [path for path in control if path.is_file()]
    weights = sorted(output.glob("*.safetensors")) if (root / "export.json").is_file() else []
    weights.extend(sorted(root.glob("synthetic-layer-*.bin")))
    if sum(path.stat().st_size for path in files + weights) < LIMIT_BYTES - 1_000_000:
        files.extend(weights)
    with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            with tarfile.open(fileobj=target, mode="w:gz", compresslevel=1) as archive:
                for path in files:
                    archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
            target.flush()
            if temp.stat().st_size >= LIMIT_BYTES:
                raise ValueError("archive exceeds the 200 MB transfer limit")
            temp.replace(ARCHIVE)
        finally:
            temp.unlink(missing_ok=True)


def main():
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        cli = parser(Path("/content/fitq2-pilot"))
        default_receipt = Path("/content/s2_fitq2_go_receipt.json")
        defaults = {"cache_dir": Path("/content/fitq-hub")}
        if default_receipt.is_file():
            defaults["gate_receipt"] = default_receipt
        cli.set_defaults(**defaults)
        return cli_main(cli, setup, publish)
    finally:
        stop.set()
        thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
