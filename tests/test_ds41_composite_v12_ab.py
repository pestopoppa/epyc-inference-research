import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_composite_v12_ab.py"
_spec = importlib.util.spec_from_file_location("ds41_composite_v12_ab", _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_arms_cover_required_levers():
    assert m.ARMS["baseline"] == {}
    assert m.ARMS["priv_quant"] == {m.MXFP4: "1", m.PRIV: "32768"}
    assert m.ARMS["nta_prefetch"] == {m.MXFP4: "1", m.NTA: "4096"}
    assert m.ARMS["composite_iqk"] == {m.MXFP4: "1", m.D6: "1", m.SIB: "1", m.CCD: "1", m.NTA: "4096"}
    assert set(m.ARMS) == {"baseline", "iqk_mxfp4", "priv_quant", "d6_small_gemv", "opt4_sibling",
                           "opt3_ccd_barrier", "opt2_hina_moe", "nta_prefetch", "composite_iqk"}


def test_make_env_baseline_strips_all_knobs():
    base = {k: "9" for k in m.KNOBS} | {"PATH": "/x"}
    assert m.make_env(base, "baseline") == {"PATH": "/x", "HIP_VISIBLE_DEVICES": "-1"}
    assert m.make_env(base, "opt3_ccd_barrier")[m.CCD] == "1"
    assert m.PRIV not in m.make_env(base, "iqk_mxfp4")


def test_prefix_pinning_and_fallback():
    assert m.prefix("2,3") == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95"]
    assert "--interleave=1,2,3" in m.prefix("1,2,3")
    with pytest.raises(ValueError):
        m.prefix("0,1")


def test_schedule_rotates():
    s = m.schedule(["a", "b", "c"], 3)
    assert [x for _, x in s] == ["a", "b", "c", "b", "c", "a", "c", "a", "b"]


def test_parse_bench():
    rows = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 20.0}]
    assert m.parse_bench(json.dumps(rows)) == {"pp": 100.0, "tg": 20.0}


def test_summarize_gate_and_verdicts():
    s = {"baseline": {"tg": [10.0, 10.0, 10.0]},
         "iqk_mxfp4": {"tg": [11.0, 11.0, 11.0]},
         "opt3_ccd_barrier": {"tg": [9.0, 9.0, 9.0]},
         "d6_small_gemv": {"tg": [10.05, 10.0, 9.95]},
         "opt4_sibling": {"tg": [8.0, 12.0, 11.0]}}
    r = m.summarize(s, list(s))
    assert r["iqk_mxfp4"]["tg"]["delta_pct"] == pytest.approx(10.0)
    assert r["iqk_mxfp4"]["verdict"] == "PROMOTE"
    assert r["opt3_ccd_barrier"]["verdict"] == "REGRESS"
    assert r["d6_small_gemv"]["verdict"] == "NEUTRAL"
    assert r["opt4_sibling"]["tg"]["cv_gate"] is False
    assert r["opt4_sibling"]["verdict"] == "INCONCLUSIVE"
    assert "delta_pct" not in r["baseline"]["tg"]


def test_dry_run_writes_receipt(tmp_path, capsys):
    out = tmp_path / "r.json"
    rc = m.main(["--dry-run", "--models", "/nope.gguf", "--arms", "iqk_mxfp4", "composite_iqk",
                 "--reps", "2", "--out", str(out)])
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("+")]
    assert len(lines) == 6  # 3 arms (baseline auto-added) x 2 reps
    assert all("taskset -c 48-95" in ln and "HIP_VISIBLE_DEVICES=-1" in ln for ln in lines)
    rec = json.loads(out.read_text())
    assert list(rec["arms"]) == ["baseline", "iqk_mxfp4", "composite_iqk"] and rec["dry_run"]


def test_print_server_cmd(capsys):
    assert m.main(["--print-server-cmd", "composite_iqk", "--models", "/x.gguf"]) == 0
    line = capsys.readouterr().out
    assert "llama-server" in line and "GGML_CPU_CCD_BARRIER=1" in line
