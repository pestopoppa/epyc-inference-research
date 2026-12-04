import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "runner", Path(__file__).resolve().parents[1] / "scripts/ds41_flagship15_ab.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_arms_and_schedule():
    assert m.ARM_NAMES == ("baseline_iqk", "prefill_opt8_11", "flagship_15patch")
    for i, arm in enumerate(m.ARMS):
        assert m.make_env(dict.fromkeys(m.KNOBS, "999"), i) == {**arm, "HIP_VISIBLE_DEVICES": "-1"}
        assert arm[m.MXFP4] == "1"
        for key in (m.GATHER, m.RADIX, m.INDEXER, m.INDEXER_F16):
            assert arm[key] == ("1" if i else "0")
        for key in (m.MQA, m.MQA_Q8, m.SPLIT, m.D6, m.SIBLING):
            assert arm[key] == ("1" if i == 2 else "0")
        assert arm[m.PREFETCH] == ("4096" if i == 2 else "0")
        assert arm[m.SKIP] == "0"
    assert [a for _, a in m.schedule(3, 3)] == [0, 1, 2, 1, 2, 0, 2, 0, 1]


def test_commands_and_frozen(tmp_path):
    args = SimpleNamespace(bench="bench", model="model", prompt=512, gen=128)
    cmd = m.bench_cmd(args, 32768, "q8_0")
    assert cmd[:6] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95"]
    assert cmd[cmd.index("-t") + 1] == "48"
    assert cmd[-4:] == ["-ctk", "q8_0", "-ctv", "q8_0"]
    assert "-ctk" not in m.bench_cmd(args, 16384, "f16")
    frozen = tmp_path / "v11" / "llama-bench"
    frozen.parent.mkdir()
    frozen.touch()
    link = tmp_path / "bench"
    link.symlink_to(frozen)
    for path in (frozen, link, Path("/kernels/production/bin/llama-bench")):
        with pytest.raises(ValueError):
            m.check_binary(path)


def test_receipt_and_dry_run(tmp_path, monkeypatch, capsys):
    bench, model, out = (tmp_path / x for x in ("bench", "model", "receipt"))
    bench.touch()
    model.touch()
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        depth = int(cmd[cmd.index("-d") + 1])
        rows = [{"n_prompt": 512, "n_depth": depth, "avg_ts": 100},
                {"n_prompt": 0, "n_depth": depth, "avg_ts": 10}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")

    monkeypatch.setattr(m.subprocess, "run", run)
    args = ["--bench", str(bench), "--model", str(model), "--trials", "2", "--out", str(out)]
    assert m.main(["--dry-run", *args]) == 0
    assert not calls
    assert capsys.readouterr().out.count("+ HIP_VISIBLE_DEVICES=-1") == 24
    assert m.main(args) == 0
    assert len(calls) == 24
    receipt = json.loads(out.read_text())
    assert receipt["summary"]["q8_0"]["cv_gate_pass"]
    assert receipt["summary"]["f16"]["arms"]["2"]["32768"]["pp"]["delta_pct"] == 0
    assert all(call[1]["env"]["HIP_VISIBLE_DEVICES"] == "-1" for call in calls)
    samples = {"0": {"1": {"pp": [100, 100]}}, "1": {"1": {"pp": [80, 120]}}}
    assert not m.summarize(samples)["cv_gate_pass"]
