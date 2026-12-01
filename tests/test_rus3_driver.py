"""Offline tests for scripts/analysis/rus3_driver.py (zero network, zero inference)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "scripts" / "analysis"
sys.path.insert(0, str(ANALYSIS))

import rus3_driver as d  # noqa: E402
import rus3_within_question_sampler as s3  # noqa: E402


def _recs(n_q=10, k=4, trunc_q=(), pure_q=()):
    out = []
    for q in range(n_q):
        for i in range(k):
            passed = True if q in pure_q else i % 2 == 0
            trunc = q in trunc_q
            out.append(s3.build_sample_record(
                question_id=f"q{q:02d}", role="r", suite="math", sample_idx=i, temperature=0.7,
                tokens_generated=100 + 10 * q + (0 if passed else 50 + i), passed=passed,
                finish_reason="length" if trunc else "stop",
                reasoning_trace="a\nb\nWait, let me double-check\nc"))
    return out


def _qs(n=10):
    return [{"question_id": f"q{i:02d}", "prompt": ""} for i in range(n)]


def test_n_predict_floor_blocks_truncation_defect():
    assert d.DEFAULT_N_PREDICT >= d.MIN_N_PREDICT >= 8192
    with pytest.raises(ValueError, match="truncation"):
        d.validate_config(4, 0.7, 4096)
    with pytest.raises(ValueError):
        d.validate_config(3, 0.7, 16384)
    with pytest.raises(ValueError):
        d.validate_config(4, 0.0, 16384)
    d.validate_config(4, 0.7, d.DEFAULT_N_PREDICT)


def test_atomic_writer_certificate_and_no_tmp(tmp_path):
    cert = d.atomic_write_json(tmp_path / "x.json", {"a": 1})
    assert cert["verified"] and cert["sha256"] == d.sha256_file(tmp_path / "x.json")
    assert d.leftover_artifacts(tmp_path) == []


def test_atomic_writer_failure_leaves_old_file_and_no_tmp(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    d.atomic_write_json(p, {"v": 1})

    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(d.os, "replace", boom)
    with pytest.raises(OSError):
        d.atomic_write_json(p, {"v": 2})
    assert json.loads(p.read_text()) == {"v": 1}
    assert d.leftover_artifacts(tmp_path) == []


def test_workdir_removed_on_exception(tmp_path):
    with pytest.raises(RuntimeError):
        with d.workdir(tmp_path) as wd:
            (wd / "f").write_text("x")
            raise RuntimeError
    assert d.cleanup_certificate(tmp_path) == {"certified_clean": True, "leftover": []}


def test_cleanup_certificate_detects_leftover(tmp_path):
    (tmp_path / "a.tmp").write_text("x")
    c = d.cleanup_certificate(tmp_path)
    assert not c["certified_clean"] and c["leftover"] == ["a.tmp"]


def test_stop_success_at_8_of_10_early():
    recs = _recs(pure_q=(8, 9))
    calls = []
    fn = d.fixture_sample_fn(recs)
    res, stop = d.collect(_qs(), lambda q, i: (calls.append(1), fn(q, i))[1], 4)
    assert stop["verdict"] == "STOP_SUCCESS" and stop["questions_run"] == 8 and len(res) == 32


def test_stop_futile_when_too_many_truncated():
    recs = _recs(trunc_q=(0, 1, 2))
    fn = d.fixture_sample_fn(recs)
    _, stop = d.collect(_qs(), fn, 4)
    assert stop["verdict"] == "STOP_FUTILE" and stop["questions_run"] < 10


def test_pooled_auroc_via_rus2_probe(tmp_path):
    recs = _recs()
    with d.workdir(tmp_path) as wd:
        probe = d.run_rus2_probe(recs, wd, "r", "math")
    assert probe["within_questions_mixed"] == 10
    assert probe["within_pooled_auroc"] == 0.0  # correct always shorter
    ref = s3.score_records(recs)["cells"][0]["pooled_auroc"]
    assert ref == probe["within_pooled_auroc"]


def test_full_run_fixture_writes_certified_outputs(tmp_path):
    fn = d.fixture_sample_fn(_recs())
    r = d.run(_qs(), fn, out_dir=tmp_path, role="r", suite="math", k=4, temperature=0.7,
              n_predict=16384, mode="fixture")
    assert r["stop"]["verdict"] == "STOP_SUCCESS"
    assert r["certificate"]["cleanup"]["certified_clean"]
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["rus3.certificate.json", "rus3.result.json", "rus3.samples.jsonl"]
    assert len((tmp_path / "rus3.samples.jsonl").read_text().splitlines()) == 32


def test_dry_run_cli_zero_network(tmp_path, monkeypatch, capsys):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert d.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["network_calls"] == 0 and plan["n_predict"] >= 8192 and plan["planned_samples"] == 40


def test_dry_run_rejects_low_n_predict(capsys):
    assert d.main(["--dry-run", "--n-predict", "4096"]) == 2


def test_fixture_cli_synthetic(tmp_path, capsys):
    assert d.main(["--fixture", "--out-dir", str(tmp_path / "o")]) == 0
    assert json.loads(capsys.readouterr().out)["cleanup"]["certified_clean"]


@pytest.mark.parametrize("val", [None, "0"])
def test_execute_refused_without_window(val, monkeypatch, tmp_path):
    if val is None:
        monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    else:
        monkeypatch.setenv("WINDOW_CONFIRMED", val)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question_id": "q", "prompt": "p"}) + "\n")
    with pytest.raises(SystemExit) as e:
        d.main(["--execute", "--questions", str(q), "--base-url", "http://x/v1"])
    assert e.value.code == 3
