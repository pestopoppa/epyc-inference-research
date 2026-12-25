"""Offline gate replay. These tests never dispatch GPU work."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "prod_asm_superopt_sweep"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("sweep", ROOT / "run_prod_asm_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


@pytest.fixture(scope="module")
def record():
    return json.loads((ROOT / sweep.receipt).read_text())


@pytest.mark.parametrize(
    ("gain", "eligible", "verdict"),
    [
        (1.99, True, "NO_KEEP"),
        (2, True, "MARGINAL"),
        (4.99, True, "MARGINAL"),
        (5, True, "GO"),
        (6, False, "NO_KEEP"),
    ],
)
def test_threshold(gain, eligible, verdict):
    samples = [{"A_ms": 100 + gain, "B_ms": 100}] * 3
    assert sweep.decide(samples, eligible)["verdict"] == verdict


def test_overlap_and_outlier():
    noisy = [{"A_ms": 1.1 * x, "B_ms": x} for x in [1, 2, 3]]
    assert sweep.decide(noisy, True)["verdict"] == "NO_KEEP"
    inconsistent = [{"A_ms": x, "B_ms": 1} for x in [1.01, 1.12, 1.11]]
    assert sweep.decide(inconsistent, True)["verdict"] == "NO_KEEP"


@pytest.mark.parametrize("build", ["strict", "stock"])
def test_audit(record, build):
    data = record[build]
    directory = ROOT if build == "strict" else ROOT / "stock"
    assert sweep.audit(directory) == data["isa"]
    for path, digest in data["assembly_sha256"].items():
        assert hashlib.sha256((directory / path).read_bytes()).hexdigest() == digest
    for name in sweep.names:
        row = data["isa"][name]
        assert (
            row["spills"]
            == row["AGPR"]
            == row["ScratchSize"]
            == row["mfma_hazards"]
            == 0
        )
        assert (
            row["occupancy"]
            >= data["isa"][name[:-1] + "0" if name != "unpack" else name]["occupancy"]
        )
        if build == "strict":
            assert row["gate"]["status"] == "OK"
    for name, n in [("mx0", 8), ("mx1", 8), ("mx2", 8), ("vec0", 2), ("pair0", 4)]:
        ops = data["isa"][name]["opcodes"]
        assert sum(count for op, count in ops.items() if op.startswith("v_dot4")) == n
    assert data["isa"]["pair0"]["opcodes"]["v_alignbyte_b32"] == 4
    assert data["isa"]["mx0"]["opcodes"]["v_perm_b32"] == 24
    assert data["isa"]["mx2"]["VALU"] < data["isa"]["mx0"]["VALU"]


@pytest.mark.parametrize("build", ["strict", "stock"])
def test_numeric(record, build):
    v = record[build]["verification"]
    assert sweep.exact(v)
    assert set(v) == set(sweep.names)
    for k in ("mx0", "mx1", "mx2"):
        assert v[k]["matched"] == 65536
    for k in ("quant0", "quant1"):
        assert v[k]["matched"] + v[k]["undefined_nonfinite_casts"] == 65536 * 32
        assert v[k]["undefined_nonfinite_casts"] > 0
    for k, n in [("vec0", 4), ("pair0", 2)]:
        assert v[k]["matched"] == 65536 * n
        assert v[k]["nonfinite"] > 0
    broken = json.loads(json.dumps(v))
    broken["mx2"]["bit_diffs"] = 1
    assert not sweep.exact(broken)


@pytest.mark.parametrize("build", ["strict", "stock"])
def test_measurements(record, build):
    d = record[build]
    assert set(d["counters"]) == set(sweep.names) - {"unpack"}
    for c in d["counters"].values():
        assert set(c) == {"SQ_INSTS_VALU", "SQ_INSTS_SALU", "FETCH_SIZE"}
        assert min(c.values()) > 0
    for a, b in [("mx0", "mx1"), ("mx0", "mx2"), ("quant0", "quant1")]:
        result = d["comparisons"][b]
        assert len(result["epochs"]) == 3
        for e in result["epochs"]:
            assert [s["kernel"] for s in e["slots"]] == [a, b, b, a]
            for s in e["slots"]:
                assert s["ms"] >= 15 and s["reps"] >= 1
                assert s["HBM_C"] <= 62 and s["sclk_MHz"] == 1700
                assert s["ms_per_launch"] == pytest.approx(s["ms"] / s["reps"])
            x, y, z, t = [s["ms_per_launch"] for s in e["slots"]]
            assert e["A_ms"] == pytest.approx((x + t) / 2)
            assert e["B_ms"] == pytest.approx((y + z) / 2)
            assert e["speedup_pct"] == pytest.approx(100 * ((x + t) / (y + z) - 1))
        ok = all(d["isa"][k]["gate"]["status"] == "OK" for k in (a, b))
        for key, value in sweep.decide(result["epochs"], ok).items():
            assert result[key] == value


def test_scope(record):
    assert record["protocol"]["primary"] == "stock"
    assert (
        record["protocol"]["source_sha256"]
        == hashlib.sha256((ROOT / sweep.SOURCE).read_bytes()).hexdigest()
    )
    assert len(record["loops"]) == 4
    for loop in record["loops"].values():
        assert ":" in loop["target"]
        if not loop["candidates"]:
            assert loop["basis"].startswith("STOP_ON_FUTILITY")
            assert loop["verdict"] == "NO_KEEP"


def test_counter_replay(record):
    for build in ("strict", "stock"):
        d = record[build]
        for k, folder in d["counter_files"].items():
            assert (
                sweep.read_profile(ROOT / folder, sweep.names.index(k))
                == d["counters"][k]
            )


def test_thermal_gate(monkeypatch):
    from io import StringIO
    from types import SimpleNamespace

    readings = iter([(63, 1700), (52, 1600), (62, 1700)])
    monkeypatch.setattr(sweep, "sensors", lambda: next(readings))
    monkeypatch.setattr(sweep.time, "sleep", lambda delay: None)
    monkeypatch.setattr(Path, "glob", lambda self, pattern: [Path("mock")])
    monkeypatch.setattr(Path, "read_text", lambda self: "40000")
    process = SimpleNamespace(
        stdin=StringIO(), stdout=StringIO("ready\n" * 3 + "110 22.0\n")
    )
    row = sweep.slot(process, 2)
    assert process.stdin.getvalue() == "2\n0\n2\n0\n2\n1\n"
    assert row["HBM_C"] == 62 and row["ms_per_launch"] == pytest.approx(0.2)
