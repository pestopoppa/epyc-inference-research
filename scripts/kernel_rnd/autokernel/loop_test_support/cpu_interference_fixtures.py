"""Shared cpu interference fixtures."""

from __future__ import annotations

import json
from unittest import mock

from ..loop import residency, serving
from . import resolved_recipe_fixtures as _resolved_recipe
from . import serving_residency_fixtures as _serving_residency


def _proc(root, pid, *, ticks=100, cpus="0-95", mems="0-1"):
    root.mkdir(parents=True, exist_ok=True)
    # Kernel stat fields 3..22: state + eighteen intermediate fields + starttime.
    (root / "stat").write_text(f"{pid} (fixture worker) S " + "0 " * 18 + f"{ticks} 0\n")
    (root / "status").write_text(
        f"Name:\tfixture\nCpus_allowed_list:\t{cpus}\nMems_allowed_list:\t{mems}\n")


def _fixture(tmp_path, **budgets):
    _proc(tmp_path / "4321", 4321)
    _proc(tmp_path / "4321/task/4321", 4321)
    _proc(tmp_path / "4321/task/4322", 4322, ticks=101)
    boot = tmp_path / "sys/kernel/random"
    boot.mkdir(parents=True)
    (boot / "boot_id").write_text("synthetic-boot-id\n")
    sampler = residency.CpuLifecycleSampler(proc_root=tmp_path, **budgets)
    sampler.attach_target(4321)
    return sampler


def _launch(recipe, resolved, proof, evidence=None):
    seen = {}

    class Process:
        pid = 4321
        returncode = 0

        def poll(self):
            return None

        def terminate(self):
            seen["terminated"] = True

        def wait(self, _timeout=None):
            return 0

    def popen(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs["env"]
        return Process()

    class Response:
        def read(self):
            return json.dumps({"timings": {
                "predicted_n": recipe.n_predict,
                "predicted_per_second": 25.0}}).encode()

    # Synthetic launch fixture; actual socket ownership has separate real-child controls.
    with mock.patch.object(serving, "require_free_port"), \
            mock.patch.object(serving, "ServerPortOwner"), \
            mock.patch.object(serving.subprocess, "Popen", side_effect=popen), \
            mock.patch.object(serving.urllib.request, "urlopen", return_value=Response()), \
            mock.patch.object(serving.residency, "Sampler", _serving_residency._sampler_class(proof)), \
            mock.patch.object(serving, "verify_env_readback") as verify:
        value = serving._measure_once(recipe, _resolved_recipe.BUILD, 18311, evidence=evidence,
                                      resolved_recipe=resolved)
    return value, seen, verify
