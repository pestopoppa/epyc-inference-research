"""Shared fixtures for runtime treatment tests."""

from __future__ import annotations

import socket

from ..loop import serving
from ..loop.unified_planner import RuntimeDimension, enumerate_runtime_dimensions
from . import legacy_cpu_serving_fixtures as _legacy_cpu_serving


def _fixture(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    model = tmp_path / "not-a-model"
    model.write_bytes(b"fixture: no model is loaded")
    recipe = serving.Recipe(name="runtime-http", model=str(model), device="none", ngl=0,
                            np=2, n_predict=8, cpu_list=None, temperature=0.6)
    anchor, log, pids = _legacy_cpu_serving._server(tmp_path / "same-build", recipe, port, 10.0)
    pair = enumerate_runtime_dimensions(anchor, (RuntimeDimension(
        "threads-test", "threads", recipe.threads, recipe.threads + 1,
        "original-hypothesis:threads-test"),))[0]
    return pair, log, pids
