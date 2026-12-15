import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "hsf3", ROOT / "scripts/benchmark/hsf3_intercall_gap_census.py")
hsf3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hsf3)

RECEIPT = ROOT / "data/c26-campaign-20261207/HSF-3-INTERCALL-GAP-CENSUS.json"


def call(key, enqueue, completion, rid=None, role="frontdoor"):
    return {"client_class": "opencode_v1", "key": key, "request_id": rid or f"{key}-{enqueue}",
            "role": role, "enqueue": enqueue, "completion": completion}


def sessions(n):
    """Session i starts at 1000*i and returns after i+1 seconds."""
    return [c for i in range(n) for c in (
        call(f"s{i}", 1000 * i, 1000 * i + 10),
        call(f"s{i}", 1000 * i + 11 + i, 1000 * i + 20 + i))]


def test_gaps_sorted_nonnegative_and_missing_completion():
    calls = [call("a", 30, 40), call("a", 0, 10), call("a", 35, None), call("a", 90, 95)]
    gaps, negative = hsf3.session_gaps(calls)
    assert [g for g, _ in gaps] == [20]
    assert negative == 1


def test_percentiles():
    values = [float(v) for v in range(101)]
    assert [hsf3.percentile(values, q) for q in (50, 90, 99)] == [50, 90, 99]
    assert hsf3.percentile([0.0, 10.0], 50) == 5
    assert hsf3.percentile([], 50) is None


def test_return_within_all_five_horizons_inclusive():
    curve = hsf3.stats([180, 3600, 86400, 259200, 604800, 700000])["return_within"]
    assert list(curve) == ["3m", "1h", "24h", "72h", "7d"]
    assert list(curve.values()) == pytest.approx([i / 6 for i in range(1, 6)])


@pytest.mark.parametrize("n,status", [(49, "deferred_insufficient_n"), (50, "measured")])
def test_deferral_threshold(n, status):
    row = hsf3.census(sessions(n))["opencode_v1"]
    assert (row["status"], row["qualified_sessions"], row["n_gaps"]) == (status, n, n)
    assert (row["p50_s"] is None) == (n < 50)
    assert row["per_role"]["frontdoor"]["status"] == status


def test_single_call_sessions_do_not_qualify_and_duplicates_collapse():
    calls = [call("a", 0, 1, rid="r"), call("a", 0, 1, rid="r"), call("b", 0, 1)]
    row = hsf3.census(calls)["opencode_v1"]
    assert (row["total_sessions"], row["qualified_sessions"], row["n_gaps"]) == (2, 0, 0)


def test_chronological_replicate_split():
    row = hsf3.census(list(reversed(sessions(60))))["opencode_v1"]
    early, late = row["replicate"]["early"], row["replicate"]["late"]
    assert (early["sessions"], late["sessions"]) == (30, 30)
    assert (early["p50_s"], late["p50_s"]) == (15.5, 45.5)


def test_non_production_backends_are_excluded():
    def row(url):
        return {"instance": {"backend_url": url}}

    assert hsf3.is_production(row("http://localhost:8083"))
    for url in ("http://test:8080", "http://usage.invalid", "http://127.0.0.1:18083", None):
        assert not hsf3.is_production(row(url))


def test_tap_events_pair_start_and_end(tmp_path):
    path = tmp_path / "inference_tap_events.jsonl"
    rows = [{"event": "start", "request_id": "r", "ts_epoch": 1.0,
             "request_keys": {"x_session_id": "abc"}},
            {"event": "end", "request_id": "r", "ts_epoch": 2.0}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    calls, info = hsf3.read_tap_events(path)
    assert (calls[0]["enqueue"], calls[0]["completion"]) == (1.0, 2.0)
    assert calls[0]["key"] == hsf3.session_hash("abc")
    assert info["malformed_lines"] == 1


def test_generated_receipt_integrity():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["schema"] == hsf3.SCHEMA
    assert receipt["inference_calls"] == 0
    assert receipt["horizons_s"] == hsf3.HORIZONS
    assert set(hsf3.CLASSES) <= set(receipt["classes"])
    for row in receipt["classes"].values():
        for cell in (row, *row["per_role"].values()):
            deferred = cell["qualified_sessions"] < receipt["min_qualified_sessions"]
            assert cell["status"] == ("deferred_insufficient_n" if deferred else "measured")
            assert set(cell["replicate"]) == {"early", "late"}
            if deferred:
                assert cell["p50_s"] is None and cell["return_within"] is None
    assert receipt["scanned_sources"]
    for source in receipt["scanned_sources"]:
        assert source["path"].startswith("/") and len(source["sha256"]) == 64


def test_serving_calls_census(tmp_path):
    path = tmp_path / "serving.jsonl"
    rows = []
    for i in range(50):
        for start, end in ((i * 10000, i * 10000 + 10),
                           (i * 10000 + 11 + i, i * 10000 + 12 + i)):
            rows.append({"schema": "epyc.orchestrator.serving_call.v1", "ts_start": start,
                         "ts_end": end, "caller": {"task_id": str(i), "role": "worker",
                                                     "source": "autopilot"}})
    rows += [{"schema": "epyc.orchestrator.serving_call.v1", "ts_start": 5, "ts_end": 6,
              "caller": {"task_id": "0", "role": "worker", "source": "autopilot"}},
             {"schema": "epyc.orchestrator.serving_call.v1", "ts_start": 0, "ts_end": 1,
              "x_session_id": "x", "role": "other", "source": "benchmark"},
             {"schema": "other", "ts_start": 0}]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    receipt = hsf3.build_receipt([("serving_calls", path)], serving_calls=True)
    row = receipt["classes"]["autopilot"]
    assert receipt["session_key_basis"] == "caller.task_id"
    assert (row["n_qualified_sessions"], row["n_overlaps_skipped"]) == (50, 1)
    assert row["per_role"]["worker"]["n_overlaps_skipped"] == 1
    assert row["status"] == "measured"
    assert row["return_within"]["3m"] == 1
    assert row["replicate"]["early"]["sessions"] == 25
    assert row["replicate"]["early"]["p50_s"] < row["replicate"]["late"]["p50_s"]
    assert receipt["classes"]["benchmark"]["status"] == "deferred_insufficient_n"
    assert receipt["classes"]["opencode_v1"]["total_sessions"] == 0
