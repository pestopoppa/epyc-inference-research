import importlib.util
import json
import pathlib

p = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmark/ak_cpu_kshift1_bench.py"
spec = importlib.util.spec_from_file_location("kshift", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_quantize_blocks():
    b = m.quantize_q8_0([float(i) for i in range(64)])
    assert len(b) == 2 and max(abs(v) for v in b[1][1]) == 127


def test_synthetic_check_ok():
    assert m.synthetic_reduction_check()["ok"]


def test_sqnr():
    assert m.sqnr_db([1, 2], [1, 2]) == float("inf")
    assert m.sqnr_db([1.0], [0.9]) > 15


def test_plan_arms():
    plan = m.compile_plan()
    assert "-mavx512vnni" in plan["isa_arms"]["avx512"] and plan["kernel_shift_pin"] == "610e835"


def test_dry_run(capsys):
    assert m.main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["synthetic"]["ok"]


def test_live_refused(monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert m.main([]) == 2
