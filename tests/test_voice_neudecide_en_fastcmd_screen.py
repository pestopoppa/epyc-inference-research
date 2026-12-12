"""Deterministic tests for VOICE-NEUDECIDE-EN-FASTCMD-SCREEN-1."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nd_screen", ROOT / "scripts/benchmark/voice_neudecide_en_fastcmd_screen.py")
nd = importlib.util.module_from_spec(spec)
sys.modules["nd_screen"] = nd
spec.loader.exec_module(nd)

SURFACE_CAP = next((p for p in (ROOT / "src/tools/surface_cap.py",
                                Path("/mnt/raid0/llm/epyc-orchestrator/src/tools/surface_cap.py")) if p.exists()), None)


def test_sha256_check(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"abc")
    good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    r = nd.verify_files(tmp_path, {"a.bin": good, "missing.bin": good, "b.bin": "0" * 64})
    assert r["a.bin"]["ok"] and not r["missing.bin"]["ok"]
    (tmp_path / "b.bin").write_bytes(b"x")
    assert not nd.verify_files(tmp_path, {"b.bin": "0" * 64})["b.bin"]["ok"]


def test_pinned_files_verify():
    if not nd.MODEL_DIR.exists():
        pytest.skip("weights absent")
    assert all(v["ok"] for v in nd.verify_files(nd.MODEL_DIR).values())
    assert len(nd.FILES) >= 6


def test_tool_schema_and_surface_cap():
    names = [t["name"] for t in nd.TOOLS]
    assert len(names) == len(set(names)) and nd.NO_ACTION in names
    assert len(names) - 1 <= 10
    for t in nd.TOOLS:
        assert t["parameters"]["type"] == "object"
    for _, tool, args in nd.POSITIVES:
        assert tool in names
        props = next(t for t in nd.TOOLS if t["name"] == tool)["parameters"]["properties"]
        assert set(args) <= set(props)
    assert len(nd.POSITIVES) >= 20 and len(nd.CONVERSATION) + nd.N_REAL_CONV >= 15
    if SURFACE_CAP is None:
        pytest.skip("surface_cap.py absent")
    s = importlib.util.spec_from_file_location("surface_cap_t", SURFACE_CAP)
    m = importlib.util.module_from_spec(s)
    sys.modules["surface_cap_t"] = m
    s.loader.exec_module(m)
    caps = [c.max_tools for c in m.DEFAULT_ROLE_CAPS.values() if c.max_tools]
    assert 4 <= len(names) <= max(caps) == 12


def test_exact_match_math():
    ok = [{"name": "run_tests", "arguments": {"suite": "unit"}}]
    assert nd.score_command(ok, "run_tests", {"suite": "unit"}) == (True, True)
    assert nd.score_command(ok, "run_tests", {"suite": "all"}) == (True, False)
    assert nd.score_command([], "run_tests", {}) == (False, False)
    assert nd.score_command([{"name": "git_status"}], "git_status", {}) == (True, True)
    assert nd.pct(17, 20) == 85.0
    assert nd.parse_calls("garbage") == []


def test_false_trigger_and_gate_math():
    assert not nd.is_trigger([{"name": "no_action", "arguments": {}}])
    assert nd.is_trigger([{"name": "git_status"}])
    lat = {"1T": 10.0, "4T": 5.0}
    wh = {"1T": 20.0, "4T": 8.0}
    assert nd.gate_decision(2.0, 85.0, lat, wh)["verdict"] == "ADOPT"
    assert nd.gate_decision(2.01, 90, lat, wh)["verdict"] == "DROP"
    assert nd.gate_decision(1, 84.9, lat, wh)["verdict"] == "DROP"
    assert nd.gate_decision(1, 90, {"1T": 10, "4T": 9}, wh)["verdict"] == "DROP"
    s = nd.lat_stats([1, 2, 3, 4, 100])
    assert s["median_ms"] == 3 and s["mean_ms"] == 22


def test_onnx_session_smoke():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("sentencepiece")
    pytest.importorskip("llguidance")
    pkg = Path("/mnt/raid0/llm/tmp/neudecide_pkg/x")
    if not (nd.MODEL_DIR / "config.json").exists() or not pkg.exists():
        pytest.skip("weights/package absent")
    sys.path.insert(0, str(pkg))
    from neudecide import NeuDecide

    model = NeuDecide(nd.MODEL_DIR, threads=1)
    emb, alen = model.encode_audio(nd.make_noise("pink", 1, -30.0, 1.0))
    assert emb.shape[0] == 1 and int(alen[0]) > 0
    assert model.encode_tools(nd.TOOLS).shape[0] == 1
