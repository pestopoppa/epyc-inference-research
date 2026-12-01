import importlib.util
import json
import pathlib

import pytest

p = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmark/akx_all32_cross_lane_runner.py"
spec = importlib.util.spec_from_file_location("akxr", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

JOB = {"lane": "laneA", "candidate_commit": "abc", "anchor_commit": "def", "model_id": "mdl",
       "metrics": {"nmse": {"served_shapes": True, "widths": [1], "quant_types": ["q4_0"], "max_nmse": 1e-5},
                   "ppl": {"anchor_ppl": 5.0, "candidate_ppl": 5.01, "reference_ppl": 5.0},
                   "coherence": {"prompts": []}, "canary": {}}}


def _job(tmp_path, job=JOB):
    f = tmp_path / "job.json"
    f.write_text(json.dumps(job))
    return str(f)


def test_load_job_missing(tmp_path):
    with pytest.raises(ValueError):
        m.load_job(_job(tmp_path, {"lane": "x"}))


def test_target_path():
    assert m.target_path("/s", "L").as_posix() == "/s/cross_lane/L.json"


def test_dry_run_writes_nothing(tmp_path, capsys):
    store = tmp_path / "store"
    assert m.main(["--job", _job(tmp_path), "--store", str(store), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["written"] is False and out["target"].endswith("cross_lane/laneA.json")
    assert not store.exists()


def test_live_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    store = tmp_path / "store"
    assert m.main(["--job", _job(tmp_path), "--store", str(store)]) == 2
    assert not store.exists()
