"""Shared I/O for controller receipts and experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def canonical_bytes(payload: object) -> bytes:
    """Preserve the ASCII-escaped encoding used by existing controller hashes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(payload: object) -> str:
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def atomic_write(path: Path, content: bytes, *, fsync_dir: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    handle = temporary.open("xb")
    try:
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if fsync_dir:
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, payload: object, *, fsync_dir: bool = False) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    atomic_write(path, content, fsync_dir=fsync_dir)
