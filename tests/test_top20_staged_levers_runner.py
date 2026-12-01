import importlib.util
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "scripts/benchmark/top20_staged_levers_runner.py"
spec = importlib.util.spec_from_file_location("t20", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_dry_run_all(capsys):
    assert m.main(["--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == set(m.ORDER) and set(out.values()) == {"PASS"}


def test_live_refused(monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert m.main(["--lever", "AP-72"]) == 2


def test_live_needs_measurements(monkeypatch):
    monkeypatch.setenv("WINDOW_CONFIRMED", "1")
    assert m.main(["--lever", "EV-16"]) == 3


def test_live_fail_and_pass(monkeypatch, tmp_path):
    monkeypatch.setenv("WINDOW_CONFIRMED", "1")
    f = tmp_path / "m.json"
    f.write_text(json.dumps({"EV-16": {"balanced_accuracy": 0.5, "valid_parse_rate": 1.0}}))
    assert m.main(["--lever", "EV-16", "--measurements", str(f)]) == 1
    f.write_text(json.dumps({"BEP-2": m.LEVERS["BEP-2"]["fixture"]}))
    assert m.main(["--lever", "BEP-2", "--measurements", str(f)]) == 0


def test_missing_metric_fails():
    assert m.verdict("DCP-6", {})["verdict"] == "FAIL"


def test_prereq_receipts_present():
    for lv in m.ORDER:
        assert m.prerequisites(lv)["present"], lv


def test_ready_prep_six_boxes():
    d = m.build_ready_prep()
    assert [b["box_id"] for b in d["boxes"]] == m.ORDER
    assert all("WINDOW_CONFIRMED=1" in b["ready_to_run_command"] for b in d["boxes"])
