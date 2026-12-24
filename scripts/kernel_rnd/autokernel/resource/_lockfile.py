"""Shared primitives for CPU and GPU claim lockfiles."""

from __future__ import annotations

import errno
import fcntl
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Mapping

from ..schemas import canonical_json


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


def utc_now_iso(now: float | None = None) -> str:
    moment = datetime.now(timezone.utc) if now is None else datetime.fromtimestamp(
        now, tz=timezone.utc
    )
    return moment.isoformat()


def write_payload(fd: int, payload: Mapping[str, Any]) -> None:
    data = (canonical_json(payload) + "\n").encode("utf-8")
    os.ftruncate(fd, 0)
    os.pwrite(fd, data, 0)
    os.fsync(fd)


def clear_payload(fd: int) -> None:
    os.ftruncate(fd, 0)
    os.fsync(fd)


def try_flock_ex(fd: int) -> bool:
    """Non-blocking LOCK_EX. True on success, False if another OFD holds it."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return False
        raise


def unlock_and_close(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def parse_iso(value: Any, field_name: str, *, error: type[Exception], expected: str) -> datetime:
    if not isinstance(value, str):
        raise error(f"{field_name}: expected {expected}, got {value!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise error(f"{field_name}: {value!r} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise error(f"{field_name}: {value!r} has no timezone offset")
    return parsed
