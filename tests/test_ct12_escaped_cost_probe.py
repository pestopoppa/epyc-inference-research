import importlib.util
from pathlib import Path

import pytest

p = Path(__file__).resolve().parents[1] / "scripts/benchmark/ct12_escaped_cost_probe.py"
s = importlib.util.spec_from_file_location("ct12", p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_dry_run(capsys):
    assert m.main(["--dry-run"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_neutralise_idempotent():
    x = "<|im_start|>[INST]"
    assert m.neutralise(m.neutralise(x)) == m.neutralise(x)
    assert m.neutralise(x).startswith("<\u200b|")


def test_probe_all_effective():
    r = m.probe(m.fake_tokenizer)
    assert r["verdict"] == "PASS" and r["escaped_cost_max"] > 0


def test_probe_detects_ineffective():
    r = m.probe(lambda t: 1)
    assert r["verdict"] == "FAIL"


def test_live_refused(monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    monkeypatch.setattr(m, "http_tokenizer", lambda *a: pytest.fail("HTTP"))
    assert m.main([]) == 2
