import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ds41_opt9_opt10_d32k_ab.py"
_SPEC = importlib.util.spec_from_file_location("ds41_opt9_opt10_d32k_ab", _PATH)
m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(m)


def test_arms_and_inherited_environment():
    assert m.ARM_NAMES == ("opt8_base", "opt9_radix", "opt10_indexer", "full_12patch")
    for i, arm in enumerate(m.ARMS):
        env = m.make_env({key: "999" for key in m.KNOBS}, i)
        assert env == {**arm, "HIP_VISIBLE_DEVICES": "-1"}
        assert arm[m.MXFP4] == arm[m.GATHER] == "1"
        assert arm[m.RADIX] == ("1" if i in (1, 3) else "0")
        assert arm[m.INDEXER] == ("1" if i in (2, 3) else "0")
        for key in (m.SPLIT, m.D6, m.SIBLING):
            assert arm[key] == ("1" if i == 3 else "0")
        assert arm[m.PREFETCH] == ("4096" if i == 3 else "0")


def test_schedule_and_command():
    assert [a for _, a in m.schedule(4, 4)] == [0, 1, 2, 3, 1, 2, 3, 0,
                                                 2, 3, 0, 1, 3, 0, 1, 2]
    cmd = m.bench_cmd(SimpleNamespace(bench="bench", model="model", prompt=512, gen=128), 32768)
    assert cmd[:6] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95"]
    assert cmd[cmd.index("-t") + 1] == "48"
    assert cmd[cmd.index("-d") + 1] == "32768"


def test_frozen_binary_and_symlink(tmp_path):
    frozen = tmp_path / "v11" / "llama-bench"
    frozen.parent.mkdir()
    frozen.touch()
    link = tmp_path / "bench"
    link.symlink_to(frozen)
    for path in (frozen, link, Path("/kernels/production/bin/llama-bench")):
        with pytest.raises(ValueError):
            m.check_binary(path)
        with pytest.raises(SystemExit):
            m.main(["--dry-run", "--bench", str(path)])


def test_parse_and_summary():
    rows = [{"n_prompt": 512, "n_depth": 16384, "avg_ts": 100},
            {"n_prompt": 0, "n_depth": 16384, "avg_ts": 10}]
    assert m.parse_bench(json.dumps(rows), 16384) == {"pp": 100, "tg": 10}
    with pytest.raises(ValueError):
        m.parse_bench(json.dumps(rows), 32768)
    samples = {"0": {"16384": {"pp": [100, 100]}}, "1": {"16384": {"pp": [110, 110]}}}
    result = m.summarize(samples)
    assert result["cv_gate_pass"]
    assert result["arms"]["1"]["16384"]["pp"]["delta_pct"] == 10
    samples["1"]["16384"]["pp"] = [80, 120]
    assert not m.summarize(samples)["cv_gate_pass"]


def test_dry_run_and_real_execution_mocked(tmp_path, monkeypatch, capsys):
    bench = tmp_path / "bench"
    model = tmp_path / "model"
    bench.touch()
    model.touch()
    out = tmp_path / "receipt.json"
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        depth = int(cmd[cmd.index("-d") + 1])
        rows = [{"n_prompt": 512, "n_depth": depth, "avg_ts": 100},
                {"n_prompt": 0, "n_depth": depth, "avg_ts": 10}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")

    monkeypatch.setattr(m.subprocess, "run", run)
    args = ["--bench", str(bench), "--model", str(model), "--depths", "16384", "32768",
            "--trials", "2", "--out", str(out)]
    assert m.main(["--dry-run", *args]) == 0
    assert not calls
    assert capsys.readouterr().out.count("+ HIP_VISIBLE_DEVICES=-1") == 16
    assert json.loads(out.read_text())["dry_run"]
    assert m.main(args) == 0
    assert len(calls) == 16
    receipt = json.loads(out.read_text())
    assert receipt["summary"]["cv_gate_pass"]
    assert receipt["summary"]["arms"]["3"]["32768"]["pp"]["delta_pct"] == 0
    assert all(call[1]["env"]["HIP_VISIBLE_DEVICES"] == "-1" for call in calls)
