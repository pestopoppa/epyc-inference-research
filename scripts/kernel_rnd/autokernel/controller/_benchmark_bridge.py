"""Lazy bridge to ``scripts.benchmark`` modules (breaks upward/circular imports).

Controller modules must not import ``scripts.benchmark`` at top level. Each module
exposes the benchmark modules as lazily resolved attributes via PEP 562
``__getattr__``; in-module uses go through :func:`resolve`, which honours a value
already placed in module globals (e.g. by ``monkeypatch.setattr``).
"""
from __future__ import annotations

import importlib
from typing import Any, Mapping, MutableMapping

BENCHMARK_MODULES: Mapping[str, str] = {
    "autokernel_progression": "scripts.benchmark.autokernel_progression",
    "gpu_discovery": "scripts.benchmark.run_autokernel_gpu_discovery",
    "autokernel_gpu_discovery_beliefs": "scripts.benchmark.autokernel_gpu_discovery_beliefs",
}


def resolve(module_globals: MutableMapping[str, Any], name: str, allowed: tuple[str, ...]) -> Any:
    """Return the benchmark module bound to ``name``, importing and caching on first use."""
    if name not in allowed:
        raise AttributeError(name)
    if name in module_globals:
        return module_globals[name]
    module = importlib.import_module(BENCHMARK_MODULES[name])
    module_globals[name] = module
    return module
