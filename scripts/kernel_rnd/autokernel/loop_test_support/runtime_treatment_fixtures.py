"""Shared fixtures for runtime treatment tests."""

from __future__ import annotations

import socket

from ..loop import serving
from ..loop.unified_planner import RuntimeDimension, enumerate_runtime_dimensions
from . import legacy_cpu_serving_fixtures as _legacy_cpu_serving
from pathlib import Path
from ..loop import resolved_recipe as rr
from . import resolved_recipe_fixtures as _resolved_recipe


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


KEYS = ("GGML_IQK", "GGML_IQK_Q8_0", "GGML_REPACK_THREADS", "OMP_PLACES")


def _launch(build: Path, env=None, *, port=18641):
    recipe = serving.Recipe(name="ds41-fixture", model="/models/ds41-fixture.gguf", device="none",
                            ngl=0, threads=48, cpu_list="0-95", np=1, ctx=8192, n_predict=256,
                            temperature=0.0, top_k=1)
    command = recipe.server_argv(build, port)[3:] + ["--no-mmap", "--no-webui"]
    prefix = ["taskset", "-c", "0-95", "numactl", "--interleave=all"]
    template = rr.canonical_recipe_projection(name="ds41-fixture", command_argv=command,
        topology_prefix=prefix, n_predict=256, temperature=0.0, top_k=1)
    launch_env = {"LD_LIBRARY_PATH": str(build / "bin"), "GGML_IQK": "1", "OMP_PLACES": "cores",
                  **(env or {})}
    return rr.resolve_canonical_launch(template, build_dir=build, command_argv=command,
        topology_prefix=prefix, launch_environment=launch_env,
        artifact_identities=_resolved_recipe._artifacts(template, build=build), backend="cpu",
        environment_policy=_resolved_recipe._policy(*KEYS), port=port,
        runtime_binary_dir=str(build / "bin"), runtime_ld_paths=(str(build / "bin"),),
        provenance={"export_sha256": "a" * 64, "instance_mode": "full",
                    "source:fixture": "b" * 64})
