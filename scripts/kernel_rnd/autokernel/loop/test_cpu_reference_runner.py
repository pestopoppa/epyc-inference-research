"""The five reference oracles keep their compiler and launch contracts."""
import os
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import cpu_fa_reference as fa
from . import cpu_fusion_reference as fusion
from . import cpu_norm_reference as norm
from . import cpu_quant_reference as quant
from . import gdn_reference as gdn


@pytest.mark.parametrize("module, check", [
    (norm, norm.check_rms_norm_suite),
    (fusion, fusion.check_norm_mulmat_suite),
    (quant, quant.check_cpu_quant_suite),
    (gdn, gdn.check_cpu_gdn),
    (fa, fa.check_anchor_identity),
])
def test_probe_subprocess_contract(tmp_path, monkeypatch, module, check):
    source = tmp_path / "source"
    include = source / "ggml/include"
    include.mkdir(parents=True)
    (include / "ggml.h").touch()
    builds = [tmp_path / "candidate"]
    if module is fa:
        builds.insert(0, tmp_path / "anchor")
    for build in builds:
        lib = build / "bin"
        lib.mkdir(parents=True)
        for name in ("libggml.so", "libggml-base.so", "libggml-cpu.so"):
            (lib / name).touch()

    prefix = ("taskset", "-c", "29")
    launch_env = {"LD_LIBRARY_PATH": "/existing", "GGML_FA_SPLIT_KV": "0"}
    runner = Mock(side_effect=[
        *[CompletedProcess([], 0, "", "") for _ in builds],
        CompletedProcess([], 7, "", "fake probe failure"),
    ])
    monkeypatch.setattr("subprocess.run", runner)
    if module is fa:
        recipe = SimpleNamespace(launch_env=launch_env, topology_prefix=prefix)
        result = check(*builds, source, anchor_recipe=recipe, candidate_recipe=recipe,
                       runner=runner)
    else:
        result = check(*builds, source, launch_env=launch_env, topology_prefix=prefix)
    assert result.status == "unavailable"
    assert result.detail == "exit=7; fake probe failure"

    *compiler_calls, launch = runner.call_args_list
    binaries = []
    for build, call in zip(builds, compiler_calls, strict=True):
        lib = build / "bin"
        binary = call.args[0][-1]
        binaries.append(binary)
        extra = ["-ldl"] if module is fa else []
        assert call.args == ([
            "c++", "-std=c++17", "-O2", "-I", str(include), str(module.PROBE),
            "-L", str(lib), f"-Wl,-rpath,{lib}", "-lggml-cpu", "-lggml-base",
            "-lggml", *extra, "-o", binary,
        ],)
        assert call.kwargs == dict(capture_output=True, text=True, env=dict(os.environ),
                                   timeout=180 if module is fa else 120)
    binary = Path(binaries[0])
    if module is fa:
        probe_args = fa.probe_argv(binary, fa.PROBE_CASES[0], fa.ODD_THREADS)
    elif module is quant:
        probe_args = [str(binary), quant.QUANTS[0], quant.OPS[0], str(quant.TOKENS)]
    elif module is gdn:
        probe_args = [str(binary)]
    else:
        probe_args = module.probe_argv(binary, module.CASES[0])
    assert launch.args == ([*prefix, *probe_args],)
    assert launch.kwargs == dict(
        capture_output=True, text=True, timeout=fa.PROBE_TIMEOUT_S if module is fa else 120,
        env={**launch_env, "LD_LIBRARY_PATH": f"{builds[0] / 'bin'}:/existing"},
    )
