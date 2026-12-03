import json
import math
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/kernel_rnd"))

from scripts.kernel_rnd.autokernel.loop import contention_preflight as cp
from scripts.kernel_rnd.autokernel.loop import cpu_screen
from scripts.kernel_rnd.autokernel.loop import resolved_recipe as rr
from scripts.kernel_rnd.autokernel.loop.test_glm_frozen_requests import _canonical_launch


@pytest.mark.parametrize("region", ["q0", "q1", "q2", "q3"])
def test_explicit_quarter_binds_region(region):
    _, full = _canonical_launch(18311)
    result = cpu_screen.prepare_launch(full, "quarter", range(96), region=region)
    node = int(region[1:])
    prefix = result["launch"].topology_prefix
    assert f"--membind={node}" in prefix
    at = prefix.index(f"--cpunodebind={node}")
    assert prefix[at + 1] == f"--membind={node}"
    assert rr._canonical_topology(prefix)[1] == f"--membind={node}"
    assert "--interleave=all" not in prefix
    assert result["regions"] == (region,)


def test_omitted_region_preserves_existing_policy():
    _, full = _canonical_launch(18311)
    implicit = cpu_screen.prepare_launch(full, "quarter", range(96))
    assert implicit["regions"] == ("q0",)
    assert "--membind=0" in implicit["launch"].topology_prefix
    assert not any(arg.startswith("--cpunodebind=") for arg in implicit["launch"].topology_prefix)


@pytest.mark.parametrize("policies", [
    ("--cpunodebind=0", "--membind=1"),
    ("--cpunodebind=4", "--membind=4"),
    ("--cpunodebind=0,1", "--membind=0,1"),
    ("--membind=0", "--cpunodebind=0"),
])
def test_invalid_two_argument_policies_rejected(policies):
    with pytest.raises(rr.ResolutionError):
        rr._canonical_topology(("numactl", *policies, "--", "taskset", "-c", "0-23"))


def test_taskset_first_accepts_matching_node_bindings():
    assert rr._canonical_topology(("taskset", "-c", "24-47", "numactl",
                                   "--cpunodebind=1", "--membind=1")) == (
                                       "24-47", "--membind=1")


@pytest.mark.parametrize("three,two,expected", [(95, 0, 3), (94.99, 95, 2),
                                                (94.99, 94.99, 1)])
def test_threshold_and_fallback(three, two, expected):
    solo = dict.fromkeys(("q0", "q1", "q2"), 100)
    concurrent = {"q0+q1+q2": dict.fromkeys(solo, three),
                  "q0+q2": {"q0": two, "q2": two}}
    assert len(cp.admit(solo, concurrent)[0]) == expected


@pytest.mark.parametrize("bad", [None, 0, -1, math.nan, math.inf, True])
def test_invalid_measurement_never_admits(bad):
    solo = dict.fromkeys(("q0", "q1", "q2"), 100)
    measurements = {"q0+q1+q2": {"q0": 100, "q1": bad, "q2": 100}}
    assert cp.admit(solo, measurements)[0] == ("q0",)


def test_run_and_receipt(tmp_path):
    lock = threading.Lock()
    calls = []
    def probe(q):
        with lock:
            calls.append(q)
        return 100
    receipt = cp.run_preflight(probe)
    assert receipt["admitted"] == ["q0", "q1", "q2"]
    assert len(calls) == 6
    assert list(receipt["tried"]) == ["q0+q1+q2"]
    path = cp.write_receipt(tmp_path / "receipt.json", receipt)
    assert cp.admitted_region(path, "q2") == "q2"
    with pytest.raises(ValueError):
        cp.admitted_region(path, "q3")
    data = json.loads(path.read_text())
    data["streams"] = 9
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="altered"):
        cp.admitted_region(path, "q0")


def test_failed_solo_and_probe_arguments():
    with pytest.raises(ValueError, match="q0 solo"):
        cp.run_preflight(lambda _: None)
    with pytest.raises(ValueError):
        cp.mmap_probe(0, 1)
