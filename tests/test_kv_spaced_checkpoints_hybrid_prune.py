import importlib.util
import os
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/kv_spaced_checkpoints_hybrid_prune.py"
_s = importlib.util.spec_from_file_location("kvs", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def mk(tmp_path, files):
    for rel, txt in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return tmp_path


def test_guards(tmp_path):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/x")
    link = tmp_path / "lnk"
    link.symlink_to("/mnt/raid0/llm/kernels/production")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(link / "y")
    assert m.assert_experimental_path(tmp_path)
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18299, 18400):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)


def test_live_needs_confirmation():
    assert m.main(["--live", "--port", "18300"]) == 2


GOOD = {
    "tools/server/server-ckpt-policy.h": "server_checkpoint_select(); // forward walk retained anchor\n"
                                         "int ckpt_spacing;\n",
}


def test_audit(tmp_path):
    assert m.audit_spaced_checkpoints_tree(mk(tmp_path, GOOD))["pass"]
    assert not m.audit_spaced_checkpoints_tree(tmp_path / "none")["pass"]
    bad = mk(tmp_path / "b", {"tools/server/server-context.cpp": "nothing\n"})
    assert not m.audit_spaced_checkpoints_tree(bad)["pass"]


def test_simulator_spaced_vs_naive():
    sp = m.simulate_branching("spaced")
    nv = m.simulate_branching("naive")
    assert sp["pass"] and sp["reuse_ratio"] >= 0.75 and sp["chain_reaction_events"] == 0
    assert not nv["pass"] and nv["reuse_ratio"] < 0.75 and nv["chain_reaction_events"] > 0
    assert len(sp["retained"]) <= 16


def test_simulator_capacity_small():
    assert len(m.simulate_branching("spaced", cap=6)["retained"]) <= 6


def test_evaluate_reuse():
    ok = m.evaluate_reuse({"cache_n": 800, "prompt_n": 100}, "x", "x")
    assert ok["verdict"] == "GO"
    assert m.evaluate_reuse({"cache_n": 100, "prompt_n": 800}, "x", "x")["verdict"] == "NO-GO"
    assert m.evaluate_reuse({"cache_n": 800, "prompt_n": 100}, "x", "y")["verdict"] == "NO-GO"
    assert m.evaluate_reuse({}, "", "")["verdict"] == "NO-GO"


def test_live_requires_binary():
    with pytest.raises(m.SafetyError):
        m.run_live(type("A", (), {"confirm_mi210_unlocked": True, "port": 8000})())
    with pytest.raises(m.SafetyError):
        m.run_live(type("A", (), {"confirm_mi210_unlocked": True, "port": 18300,
                                  "binary": None, "model": None})())


def test_offline_preflight_cli(tmp_path):
    mk(tmp_path, GOOD)
    assert m.main(["--offline-preflight", "--llama-src", str(tmp_path)]) == 0


@pytest.mark.skipif(not os.environ.get("LLAMA_SPACED_CKPT_SRC"), reason="live tree not set")
def test_live_tree():
    assert m.audit_spaced_checkpoints_tree(os.environ["LLAMA_SPACED_CKPT_SRC"])["pass"]
