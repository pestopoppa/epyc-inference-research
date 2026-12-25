import json
import os
import subprocess
import sys
from array import array

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_colab_catalyzed_ft_pilot as p


class FakeT:
    def __init__(self, shape):
        self.shape = shape


def sds():
    import random
    r = random.Random(0)
    f = lambda sc=1.0: array("f", [r.gauss(0, 1) * sc for _ in range(9)])
    base = {"a": f()}
    cat = {"a": array("f", [x + y for x, y in zip(base["a"], f(1e-2))])}
    cs = {"a": array("f", [x + y for x, y in zip(cat["a"], f())])}
    return base, cat, cs


def test_delta_and_transplant():
    base, cat, cs = sds()
    d = p.extract_delta(cs, cat)
    assert d["a"].typecode == "f"
    assert list(d["a"]) == [array("f", [x - y])[0] for x, y in zip(cs["a"], cat["a"])]
    assert list(p.transplant(base, d, 0.0)["a"]) == list(base["a"])
    assert list(p.transplant(base, d, 1.0)["a"]) == [array("f", [x + y])[0] for x, y in zip(base["a"], d["a"])]
    half = p.transplant(base, d, 0.5)["a"]
    assert all(abs(h - (x + 0.5 * y)) < 1e-6 for h, x, y in zip(half, base["a"], d["a"]))


def test_fp32_from_bf16_like_input():
    a = {"a": [1.0]}
    b = {"a": [1.5]}
    assert p.extract_delta(b, a)["a"].typecode == "f"


def test_k2_guards():
    cfg = {"h": 4}
    p.assert_k2(cfg, cfg, "m", "m")
    with pytest.raises(p.K2Error):
        p.assert_k2(cfg, cfg, "other-base", "m")
    with pytest.raises(p.K2Error):
        p.assert_k2(cfg, {"h": 5}, "m", "m")
    with pytest.raises(p.K2Error):
        p.assert_k2(cfg, cfg, "m", "m", {"a": FakeT((2, 2))}, {"a": FakeT((3, 3))})
    with pytest.raises(p.K2Error):
        p.transplant({"a": [0.0]}, {"b": [0.0]}, 1.0)


def test_pareto_and_decision():
    assert p.dominates((.5, .6), (.4, .6)) and not p.dominates((.5, .6), (.5, .6))
    base = {"task": .3, "retention": .6}
    direct = {"task": .5, "retention": .45}
    good = {0.0: base, 1.0: {"task": .5, "retention": .6}}
    assert p.decide(base, direct, good)["decision"] == "GO_4B"
    bad = {1.0: {"task": .5, "retention": .40}}
    assert p.decide(base, direct, bad)["decision"] == "NO_GO_4B"
    nogain = {1.0: {"task": .31, "retention": .6}}
    assert p.decide(base, {"task": .2, "retention": .5}, nogain)["decision"] == "NO_GO_4B"
    assert "pareto_front" in p.pareto_table(base, direct, good)


def test_overlap():
    assert p.split_overlap(["a", "b"], ["B ", "c"]) == 1


def test_dry_run_cli(tmp_path):
    cmd = [sys.executable, os.path.join(HERE, "run_colab_catalyzed_ft_pilot.py"), "--dry-run", "--out", str(tmp_path)]
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    j = json.loads((tmp_path / p.RECEIPT).read_text())
    assert j["decision"] == "GO_4B" and j["dry_run"] and len(j["grid"]) == 6
    assert j["extra"]["catalysis_tokens"] == 0
