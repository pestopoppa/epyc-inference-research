import importlib.util
import pathlib

import pytest

p = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmark/hsf2_cpu_metrics_launcher.py"
spec = importlib.util.spec_from_file_location("hsf2", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_argv_has_metrics():
    a = m.build_argv("x.gguf", port=9, threads=2)
    assert a[-1] == "--metrics" and a[a.index("-m") + 1] == "x.gguf" and "9" in a


def test_argv_requires_model():
    with pytest.raises(ValueError):
        m.build_argv("")


def test_parse_gauges():
    r = m.slot_kv_gauges(m.FIXTURE)
    assert r["missing"] == [] and r["gauges"]["llamacpp:kv_cache_tokens"] == 512


def test_parse_labels_and_bad_line():
    s, _ = m.parse_metrics('a{x="1"} 2\n')
    assert s["a"] == [('{x="1"}', 2.0)]
    with pytest.raises(ValueError):
        m.parse_metrics("garbage line here")


def test_dry_run_ok(capsys):
    assert m.main(["--dry-run"]) == 0
    assert '"ok": true' in capsys.readouterr().out


def test_live_refused(monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert m.main([]) == 2
