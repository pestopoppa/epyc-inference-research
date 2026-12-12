"""Deterministic e2e: discover_candidates -> pack_to_budget -> DCP-10 scorer on a real git fixture."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "dcp10_zero_decode_eval.py"
_spec = importlib.util.spec_from_file_location("dcp10_zero_decode_eval", _SCRIPT)
ev = importlib.util.module_from_spec(_spec)
sys.modules["dcp10_zero_decode_eval"] = ev
_spec.loader.exec_module(ev)

try:
    ev._import_scorer()
except ImportError as exc:  # pragma: no cover - needs orchestrator venv
    pytest.skip(f"orchestrator scorer not importable: {exc}", allow_module_level=True)


def _run(tmp_path: Path) -> dict:
    row, repo = ev.build_fixture_repo(tmp_path)
    assert (repo / ".git").exists()
    return ev.run_lexical_arm([row], {row["instance_id"]: repo})


def test_end_to_end_scores_and_packs(tmp_path: Path) -> None:
    res = _run(tmp_path)
    pred = res["predictions"][0]
    assert pred["status"] == "ok"
    assert pred["pred_files"][0] == "pkg/widgets.py"
    tables = ev.summarize(res["report"])
    arm = tables["full_cohort"]["a_task_root_lexical"]
    assert arm["denominator_count"] == 1
    assert set(arm) >= {"raw_discovery", "1x", "2x", "4x"}
    raw = arm["raw_discovery"]
    assert raw["file_recall"] == 1.0 and raw["line_recall"] == 1.0
    assert 0.0 < raw["line_precision"] < 1.0
    for label in ("1x", "2x", "4x"):
        assert arm[label]["file_recall"] == 1.0
    assert res["report"]["aggregation"] == "macro_per_task"


def test_deterministic(tmp_path: Path) -> None:
    a = json.dumps(ev.summarize(_run(tmp_path / "a")["report"]), sort_keys=True)
    b = json.dumps(ev.summarize(_run(tmp_path / "b")["report"]), sort_keys=True)
    assert a == b


def test_dataset_probe_fails_closed(tmp_path: Path) -> None:
    assert ev.find_dataset_files([tmp_path]) == []
    (tmp_path / "contextbench_lite.jsonl").write_text(
        json.dumps({"instance_id": "x", "gold_context": []}) + "\n", encoding="utf-8"
    )
    found = ev.find_dataset_files([tmp_path])
    assert len(found) == 1 and len(ev.load_task_rows(Path(found[0]))) == 1
    assert ev.resolve_checkout({"instance_id": "x"}, root=tmp_path) is None
