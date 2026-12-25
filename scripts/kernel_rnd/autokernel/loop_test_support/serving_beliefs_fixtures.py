"""Shared serving beliefs fixtures."""

from __future__ import annotations

import hashlib
import json

import pytest


def _strict_reader(monkeypatch, *, required=True):
    import importlib
    import os
    from pathlib import Path
    root = os.environ.get("EPYC_ROOT_REPO") or os.environ.get("EPYC_ROOT")
    if not root:
        if not required:
            return None
        pytest.skip("named ROOT required for producer/strict-reader integration")
    expected = Path(root).resolve() / "scripts/vidya/adapters/autokernel_legacy_serving.py"
    monkeypatch.syspath_prepend(str(expected.parents[1]))
    reader = importlib.import_module("adapters.autokernel_legacy_serving")
    assert Path(reader.__file__).resolve() == expected
    return reader


def _read_final(reader, path):
    raw = path.read_bytes()
    return reader.native_rows_v2(json.loads(raw), receipt_locator=f"autokernel:{path}",
                                 receipt_sha256=hashlib.sha256(raw).hexdigest())
