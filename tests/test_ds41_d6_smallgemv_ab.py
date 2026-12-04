import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_d6_smallgemv_ab.py"
_spec = importlib.util.spec_from_file_location("ds41_d6_smallgemv_ab", _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_abba_order():
    assert m.abba(4) == ["A", "B", "B", "A", "A", "B", "B", "A"]


def test_pairs_cover_required_levers():
    assert m.PAIRS["d6"] == ({m.D6: "0"}, {m.D6: "1"})
    assert m.PAIRS["zmm2"][1][m.ZMM] == "2"
    assert m.PAIRS["zmm3"][1][m.ZMM] == "3"
    assert (m.PAIRS["priv"][0][m.PRIV], m.PAIRS["priv"][1][m.PRIV]) == ("0", "32768")


def test_make_env_strips_inherited_levers():
    env = m.make_env({m.ZMM: "4", m.PRIV: "9", "PATH": "/x"}, {m.D6: "1"})
    assert env == {"PATH": "/x", m.D6: "1", "HIP_VISIBLE_DEVICES": "-1"}


@pytest.mark.parametrize("spec", ["48-95", "48,50-51", "95"])
def test_check_cores_ok(spec):
    assert m.check_cores(spec) <= m.ALLOWED_CORES


@pytest.mark.parametrize("spec", ["32-47", "40-60", "0"])
def test_check_cores_rejects_outside_nodes_2_3(spec):
    with pytest.raises(ValueError):
        m.check_cores(spec)


def test_parse_bench_and_tbo():
    rows = [{"n_prompt": 0, "avg_ts": 10.0}, {"n_prompt": 512, "avg_ts": 200.0}]
    assert m.parse_bench(json.dumps(rows)) == {"pp": [200.0], "tg": [10.0]}
    out = "MUL_MAT(type_a=q8_0,...): 1000 runs - 12.50 us/run\nMUL_MAT(...): 10 runs - 7.5 us/run\n"
    assert m.parse_tbo(out) == {"us_total": [20.0]}


def test_summarize_direction():
    s = m.summarize({"A": {"tg": [10.0, 10.0]}, "B": {"tg": [11.0, 11.0]}})
    assert s["tg"]["B_gain_pct"] == pytest.approx(10.0)
    s = m.summarize({"A": {"us": [10.0]}, "B": {"us": [8.0]}}, lower_is_better=True)
    assert s["us"]["B_gain_pct"] == pytest.approx(25.0)


def test_dry_run_runs_nothing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("subprocess must not run in --dry-run")

    monkeypatch.setattr(m.subprocess, "run", boom)
    assert m.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("+ numactl --physcpubind=48-95 --membind=2,3") == 4 * 8
    assert "GGML_CPU_D6_SMALL_GEMV=1" in out and "GGML_IQK_PRIV_MAX_ELEMS=32768" in out


def test_dry_run_tbo_cmd(capsys):
    assert (
        m.main(
            [
                "--dry-run",
                "--tool",
                "test-backend-ops",
                "--pairs",
                "d6",
                "--trials",
                "1",
                "--pattern",
                "type_a=q8_0",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "test-backend-ops perf -o MUL_MAT -b CPU -p type_a=q8_0" in out


def test_bad_cores_and_pairs_error():
    with pytest.raises(SystemExit):
        m.main(["--dry-run", "--cores", "32-47"])
    with pytest.raises(SystemExit):
        m.main(["--dry-run", "--pairs", "nope"])
