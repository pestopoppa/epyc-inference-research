"""Shared stdlib-only logic for the two Colab packages: guards, 24h checkpoint/resume, export contract."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pickle
import random
import shutil
import struct
import subprocess
import time
from pathlib import Path

LEGACY_MARKERS = ("27b",)
STATE_KEYS = ("model", "optimizer", "scheduler", "scaler", "rng", "data_cursor")
SESSION_STOP_H = 20.0
FLUSH_DEADLINE_H = 22.0
CKPT_EVERY_S = 1800.0
KEEP_GENERATIONS = 2


class GateError(RuntimeError):
    """Any contract violation. Always fails closed."""


def check_target(ids: list[str], allow_legacy_27b: bool = False) -> None:
    legacy = [i for i in ids if any(m in i.lower() for m in LEGACY_MARKERS)]
    if legacy:
        if not allow_legacy_27b:
            raise GateError(f"legacy 27B rejected (pass --allow-legacy-27b): {legacy}")
        return
    bad = [i for i in ids if "qwen4-35b-a3b" not in i.lower()]
    if bad or not ids:
        raise GateError(f"target/drafter must be Qwen4-35B-A3B: {bad or ids}")


def require_colab(env=os.environ) -> str:
    """Refuse to train anywhere but a Colab NVIDIA allocation (never local MI210/EPYC)."""
    if not env.get("COLAB_RELEASE_TAG"):
        raise GateError("not a Colab runtime; local training is forbidden")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise GateError(f"no NVIDIA GPU: {exc}") from exc
    if not out:
        raise GateError("no NVIDIA GPU")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def capture_rng() -> dict:
    state = {"python": random.getstate()}
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    try:
        import torch
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    if "numpy" in state:
        import numpy as np
        np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch
        torch.set_rng_state(state["torch"])
        if "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])


class CheckpointStore:
    """Generations on persistent storage (Drive). LATEST flips only after every blob re-hashes on the destination."""

    def __init__(self, root: str | Path, binding: dict, sync_hook=None):
        self.root = Path(root)
        self.binding = binding          # base/dataset/tokenizer/arm hashes; must match on resume
        self.sync_hook = sync_hook      # called with the published generation dir (e.g. Drive flush)

    def latest(self) -> str | None:
        p = self.root / "LATEST"
        if p.exists():
            return p.read_text().strip()
        if self.root.exists() and any(self.root.glob("gen-*[0-9]")):
            raise GateError(f"generations exist but LATEST is missing under {self.root}")
        return None

    def save(self, progress: dict, blobs: dict[str, bytes]) -> Path:
        missing = set(STATE_KEYS) - set(blobs)
        if missing:
            raise GateError(f"incomplete state, missing {sorted(missing)}")
        name = f"gen-{int(progress['step']):09d}"
        gen = self.root / name
        files = {}
        for key, data in blobs.items():
            write_atomic(gen / f"{key}.bin", data)
            digest = hashlib.sha256(data).hexdigest()
            if sha256_file(gen / f"{key}.bin") != digest:
                raise GateError(f"readback mismatch: {key}")
            files[key] = digest
        ledger = {"progress": progress, "binding": self.binding, "files": files}
        write_atomic(gen / "ledger.json", json.dumps(ledger, indent=1, sort_keys=True).encode())
        if self.sync_hook:
            self.sync_hook(gen)
        write_atomic(self.root / "LATEST", name.encode())
        for old in sorted(self.root.glob("gen-*[0-9]"))[:-KEEP_GENERATIONS]:
            shutil.rmtree(old)
        return gen

    def load(self, name: str | None = None) -> tuple[dict, dict[str, bytes]] | None:
        """None only for a fresh run. Corrupt state raises; roll back only by naming a generation."""
        name = name or self.latest()
        if name is None:
            return None
        try:
            ledger = json.loads((self.root / name / "ledger.json").read_text())
            blobs = {k: (self.root / name / f"{k}.bin").read_bytes() for k in ledger["files"]}
        except (OSError, ValueError, KeyError) as exc:
            raise GateError(f"unreadable checkpoint {name}: {exc}") from exc
        if ledger["binding"] != self.binding:
            raise GateError("checkpoint binding differs from this run (base/data/arm changed)")
        if set(STATE_KEYS) - set(blobs):
            raise GateError("incomplete checkpoint")
        for k, data in blobs.items():
            if hashlib.sha256(data).hexdigest() != ledger["files"][k]:
                raise GateError(f"sha256 mismatch in {name}/{k}")
        return ledger["progress"], blobs


def vm_uptime_s() -> float:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except OSError:
        return 0.0


def run_session(adapter, store: CheckpointStore, total_steps: int, budget_h: float,
                clock=time.monotonic, session_age_s: float = 0.0) -> str:
    """Drive an adapter until done, session stop or budget ceiling.

    Adapter: train_step() -> {"epoch": int, "val_kl": float|None, "loss": float} (one optimizer boundary);
    state_blobs() -> bytes for every STATE_KEYS entry except "rng"; load_blobs(dict).
    """
    progress = {"step": 0, "epoch": 0, "best_val_kl": None, "gpu_hours": 0.0}
    found = store.load()
    if found:
        progress, blobs = found
        adapter.load_blobs(blobs)
        restore_rng(pickle.loads(blobs["rng"]))   # only our own hash-verified checkpoint
    start = last_save = last = clock()
    longest_step = ckpt_cost = 0.0

    def save():
        nonlocal last_save, ckpt_cost
        t = clock()
        store.save(dict(progress), {**adapter.state_blobs(), "rng": pickle.dumps(capture_rng())})
        last_save = clock()
        ckpt_cost = max(ckpt_cost, last_save - t)

    while progress["step"] < total_steps:
        age = session_age_s + clock() - start
        if progress["gpu_hours"] >= budget_h:
            status = "BUDGET_STOP"
            break
        if age + longest_step + 2 * ckpt_cost >= SESSION_STOP_H * 3600:
            status = "SESSION_STOP"
            break
        t = clock()
        result = adapter.train_step()
        now = clock()
        longest_step = max(longest_step, now - t)
        if not abs(result["loss"]) < float("inf"):
            raise GateError(f"non-finite loss at step {progress['step']}")
        progress["step"] += 1
        progress["epoch"] = result["epoch"]
        progress["gpu_hours"] += (now - last) / 3600
        last = now
        kl = result.get("val_kl")
        if kl is not None and (progress["best_val_kl"] is None or kl < progress["best_val_kl"]):
            progress["best_val_kl"] = kl
        if clock() - last_save + longest_step >= CKPT_EVERY_S:
            save()
    else:
        status = "COMPLETE"
    save()
    return status


def load_adapter(spec: str, **kwargs):
    if ":" not in spec:
        raise GateError("--trainer must be module:factory")
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)(**kwargs)


def read_gguf_metadata(path: str | Path) -> dict:
    """Scalar and string KVs of a GGUF v2/v3 header (arrays are skipped)."""
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def num(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def string():
            return f.read(num("Q")).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                sub, n = num("I"), num("Q")
                for _ in range(n):
                    value(sub)
                return None
            return num(fmt[t])

        if f.read(4) != b"GGUF" or num("I") < 2:
            raise GateError(f"not a GGUF v2+ file: {path}")
        num("Q")
        out = {}
        for _ in range(num("Q")):
            key = string()
            out[key] = value(num("I"))
        return out


def require_block16(metadata: dict) -> None:
    got = metadata.get("dflash.block_size")
    if type(got) is not int or got != 16:   # absent must fail: runtime silently defaults to 16
        raise GateError(f"explicit dflash.block_size=16 required, got {got!r}")


def export_contract(gguf: Path, manifest: dict) -> Path:
    """Write <gguf>.sha256 and the local validation checklist next to a converted GGUF."""
    meta = read_gguf_metadata(gguf)
    if manifest["export"].get("require_block_size") == 16:
        require_block16(meta)
    digest = sha256_file(gguf)
    write_atomic(Path(f"{gguf}.sha256"), f"{digest}  {gguf.name}\n".encode())
    receipt = {"package": manifest["id"], "gguf": gguf.name, "sha256": digest,
               "checklist": [{"check": c, "result": None} for c in manifest["local_validation"]["checklist"]],
               "receipts": [{f: None for f in manifest["local_validation"]["receipt_fields"]} | {"device": d}
                            for d in manifest["local_validation"]["devices"]]}
    out = Path(f"{gguf}.validation.json")
    write_atomic(out, json.dumps(receipt, indent=1).encode())
    return out
