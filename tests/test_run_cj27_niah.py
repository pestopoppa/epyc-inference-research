import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_cj27_niah_base_vs_depth1 as m  # noqa: E402


def test_trials_deterministic_and_needle_present():
    a, b = m.build_trials((8192,)), m.build_trials((8192,))
    assert a == b and len(a) == 24
    assert all(f"ORCHID is {t['code']}" in t["context"] for t in a)


def test_chunks_cover_needle():
    for t in m.build_trials((8192,)):
        assert any(t["code"] in c for c in m.chunk(t["context"]))


def test_dry_run_full_denominator_and_schema():
    r = m.run(m.mock_chat)
    assert r["schema"] == m.SCHEMA
    for v in r["per_length"].values():
        assert v["base"]["n"] == v["depth1"]["n"] == 48
        assert v["base"]["accuracy"] == 1.0 and v["depth1"]["accuracy"] == 1.0
        assert v["depth1"]["tokens"]["total_tokens"] > 0 and "latency_s" in v["depth1"]
        assert v["depth1"]["tokens"] != v["depth1"]["latency_s"]


def test_depth1_makes_n_chunks_plus_one_calls():
    t = m.build_trials((8192,))[0]
    assert m.run_depth1(m.mock_chat, t)["n_calls"] == m.N_CHUNKS + 1
    assert m.run_base(m.mock_chat, t)["n_calls"] == 1


def test_timeout_counts_wrong_in_denominator():
    def boom(_):
        raise TimeoutError("x")
    r = m.run_base(boom, m.build_trials((8192,))[0])
    assert r["correct"] is False and r["error"]


def test_kill_criterion():
    mk = lambda lat, ok: [{"latency_s": lat, "correct": ok, "error": None, "prompt_tokens": 1,  # noqa: E731
                           "completion_tokens": 1, "total_tokens": 2}] * 12
    assert m.kill_check(mk(1, True), mk(9, True))["killed"]
    assert not m.kill_check(mk(1, False), mk(9, True))["killed"]
    assert not m.kill_check(mk(1, True), mk(2, True))["killed"]


def test_cli_dry_run(tmp_path):
    out = tmp_path / "o.json"
    assert m.main(["--dry-run", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["dry_run"] is True
