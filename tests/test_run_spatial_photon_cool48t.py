import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/benchmark/odl_bench"))
import run_spatial_photon_cool48t as r  # noqa: E402
import spatial_photon_patch_grouping as sp  # noqa: E402


def _obs(manifest, ms, answers):
    return [sp.Observation(i.case.id, (ms,) * 3, answers(i.case)) for i in manifest.images]


def test_manifest_loading():
    m = sp.load_frozen_manifest()
    assert len(m.images) == 24 and m.schema == sp.MANIFEST_SCHEMA


def test_dry_run_verifies_and_prints_command():
    out = r.dry_run(r.IMAGE_ROOT, "/tmp/x.json", 48, "48-95", 3)
    assert out["images_verified"] == 24
    assert "taskset -c 48-95" in out["command"] and "--mode cool48t" in out["command"]


def test_dry_run_fails_on_missing_root(tmp_path):
    with pytest.raises(Exception):
        r.dry_run(tmp_path, "/tmp/x.json", 48, "48-95", 3)


def test_cer_and_exact():
    assert r.cer("abc", "abd") == pytest.approx(1 / 3)
    assert r.exact(" UK ", ("UK",)) and not r.exact("uk", ("UK",))


def test_paired_aggregate_and_go():
    m = sp.load_frozen_manifest()
    cmp = sp.compare_benchmark(m, _obs(m, 200.0, lambda c: c.answers[0]), _obs(m, 100.0, lambda c: c.answers[0]))
    agg = r.aggregate(m, cmp)
    assert agg["mean_grouped_cer"] == 0 and agg["grouped_exact_pct"] == 100
    assert agg["total_dense_ms"] / agg["total_grouped_ms"] == pytest.approx(2.0)
    assert r.gate(cmp, 0.5)["verdict"] == "GO"


def test_no_go_on_slow_or_no_reduction_or_accuracy():
    m = sp.load_frozen_manifest()
    good = lambda c: c.answers[0]  # noqa: E731
    slow = sp.compare_benchmark(m, _obs(m, 100.0, good), _obs(m, 100.0, good))
    assert r.gate(slow, 0.5)["verdict"] == "NO-GO"
    fast = sp.compare_benchmark(m, _obs(m, 200.0, good), _obs(m, 100.0, good))
    assert r.gate(fast, 0.0)["verdict"] == "NO-GO"
    bad = sp.compare_benchmark(m, _obs(m, 200.0, good), _obs(m, 100.0, lambda c: "zzzz"))
    assert r.gate(bad, 0.5)["verdict"] == "NO-GO"


def test_thermal_guard():
    assert r.check_thermal(reader=lambda: 60.0) == 60.0
    with pytest.raises(RuntimeError):
        r.check_thermal(reader=lambda: 80.0)
