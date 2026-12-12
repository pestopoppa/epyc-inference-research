import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("dcp9a", Path(__file__).parents[1] / "scripts/benchmark/dcp9a_eq4_cache_trajectory.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_dedup_and_identity(tmp_path):
    def row(identifier, read):
        return {"type": "assistant", "timestamp": "2026-01-01T00:00:00Z", "sessionId": "s", "message": {"id": identifier, "usage": {"cache_read_input_tokens": read, "cache_creation_input_tokens": 2, "input_tokens": 1, "output_tokens": 1}}}
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in [row("a", 1), row("a", 7), row("b", 3)]) + "\ninvalid\n")
    result = m.scan(tmp_path)
    assert result["provenance"]["deduplicated_messages"] == 2
    assert result["provenance"]["duplicate_usage_lines"] == 1
    assert result["provenance"]["malformed_lines"] == 1
    q = result["overall"]
    assert q["cache_read"] == 10
    assert abs(q["h"] + q["cache_creation_share"] + q["uncached_input_share"] - 1) < 1e-12


def test_bucket_trajectory():
    rows = [{"usage": [i, 10 - i, 0, 1]} for i in range(1, 11)]
    parts = m.buckets(rows)
    c = m.comparison(parts[0], parts[-1])
    assert len(parts) == 10
    assert abs(c["delta_h"] - .9) < 1e-12
    assert m.comparison([], parts[-1])["delta_h"] is None
