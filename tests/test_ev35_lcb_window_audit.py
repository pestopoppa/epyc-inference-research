import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/ev35_lcb_window_audit.py"
spec = importlib.util.spec_from_file_location("ev35", SCRIPT)
ev35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev35)

ROWS = [
    {"question_id": "a", "difficulty": "easy", "contest_date": "2024-03-31T00:00:00"},
    {"question_id": "b", "difficulty": "Hard", "contest_date": "2024-04-01T00:00:00"},
    {"question_id": "c", "difficulty": "hard", "contest_date": "2025-01-04"},
    {"question_id": "c", "tier": "3"},
]


def _jsonl(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS) + "\n")
    return path


def test_jsonl_counts_dates_split_and_hash(tmp_path):
    path = _jsonl(tmp_path)
    got = ev35.audit([path])["files"][0]
    assert got["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (got["problem_count"], got["unique_ids"]) == (4, 3)
    assert got["difficulty"] == {"easy": 1, "hard": 3}
    assert (got["contest_date_min"], got["contest_date_max"]) == ("2024-03-31", "2025-01-04")
    assert got["by_quarter"] == {"2024-Q1": 1, "2024-Q2": 1, "2025-Q1": 1}
    assert got["split"]["pre_cutoff"]["count"] == 1
    assert got["split"]["post_cutoff"] == {"count": 2, "difficulty": {"hard": 2}}
    assert got["split"]["undated"]["count"] == 1


def test_configurable_cutoff_json_list_and_cli(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(ROWS))
    out = tmp_path / "r" / "receipt.json"
    assert ev35.main([str(path), "--cutoff", "2025-01-01", "--output", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["cutoff"] == "2025-01-01"
    assert got["files"][0]["split"]["post_cutoff"]["count"] == 1


def test_rejects_non_list_json(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        ev35.audit([path])
