"""Offline adversarial receipts. No hardware probes or process launches."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import v141_hipgraph_boundary_kv_overlap_ab as ab

MANIFEST = dict(route_sha256="a" * 64, model_sha256="b" * 64)


def sample(manifest, job):
    r = dict(manifest, **job, device="MI210", threads=48, max_cpu_temp_c=65,
             numastat="Node 0 Node 1 Node 2 Node 3\nTotal 0 0 50 50 100")
    if "streams" in job:
        return dict(r, elapsed_ns=10**9, expert_bytes=(100 - job["streams"]) * 10**9,
                    h2d_bytes_by_stream=[10**9] * job["streams"])
    evidence = dict(leases=0, pointer_churn=0, extra_kv_bytes=0,
                    output_sha256="c" * 64, reference_sha256="c" * 64)
    return dict(r, levers=ab.levers(job), lever_fires=int(job["arm"] == "B"),
                lifecycle={k: evidence.copy() for k in ab.LIFECYCLE}, output_sha256="c" * 64, tokens_s=106 if job["arm"] == "B" else 100,
                staging_bytes=2048, baseline_staging_bytes=2048, pointer_churn=0,
                extra_kv_bytes=0, leases=0, slots=2,
                events=[dict(slot=i % 2, release=t, overwrite=t+1, table=t+2, ready=t+3, read=t+4)
                        for i, t in enumerate((1, 6, 11))])


def block(values=(100, 106, 106, 100)):
    return [dict(sample(MANIFEST, job), tokens_s=v)
            for job, v in zip(list(ab.plan(1))[3:7], values)]


def test_fixed_slots():
    assert ab.pool_check() == {"pointer_churn": 0, "in_flight": False}
    pool = ab.cafe.FixedHBMSlotPool(ab.cafe.SlotPoolGeometry(2, 1, 256))
    pool.update(0, {0: b"a"})
    before = pool.captured_pointers
    pool.begin_graph()
    with pytest.raises(ValueError):
        pool.update(1, {1: b"b"})
    pool.complete_graph()
    assert pool.lookup(0) == before[0] and pool.lookup(1) is None
    with pytest.raises(ValueError):
        pool.update(1, {0: b"a", 1: b"b"})
    assert pool.captured_pointers == before


@pytest.mark.parametrize("field,value", [
    ("release", 7), ("overwrite", 6), ("ready", 10), ("read", 9), ("table", 7), ("slot", 2),
])
def test_bad_event(field, value):
    r = block()[0]
    r["events"][1][field] = value
    with pytest.raises(ValueError):
        ab.check_fences(r)


def test_shared_table():
    r = block()[0]
    r["events"][1].update(release=2, overwrite=3)
    with pytest.raises(ValueError, match="order"):
        ab.check_fences(r)


@pytest.mark.parametrize("field", ["extra_kv_bytes", "leases", "pointer_churn", "staging_bytes"])
def test_pool_bounds(field):
    with pytest.raises(ValueError, match="pool"):
        ab.check_fences(dict(block()[0], **{field: 1}))


def test_contention():
    rows = [sample(MANIFEST, j) for j in list(ab.plan(1))[:3]]
    data = ab.contention(rows)
    assert [r["expert_GB_s"] for r in data] == [100, 99, 98]
    assert [r["h2d_GB_s"] for r in data] == [0, 1, 2]
    assert data[2]["retained_fraction"] == .98
    with pytest.raises(ValueError):
        ab.contention(rows[::-1])
    rows[2]["h2d_bytes_by_stream"][1] = 0
    with pytest.raises(ValueError):
        ab.contention(rows)


@pytest.mark.parametrize("work,threshold", ab.GATES.items())
def test_gate(work, threshold):
    values = (100, 100 + threshold, 100 + threshold, 100)
    assert ab.gate(work, block(values))["passed"]
    assert not ab.gate(work, block((100, 102, 102, 100)))["passed"]
    noisy = block((100, 101, 111, 100))
    result = ab.gate(work, noisy)
    assert result["ci95_pct"][0] < 0 and not result["passed"] and not result["stop"]
    assert ab.gate(work, noisy * 2)["stop"]
    assert ab.gate(work, block((100, 99, 99, 100)))["stop"]


@pytest.mark.parametrize("key,bad", [
    ("arm", "A"), ("output_sha256", "d" * 64), ("route_sha256", "e" * 64),
    ("tokens_s", float("nan")), ("tokens_s", 0),
])
def test_reject_bad_pair(key, bad):
    rows = block()
    rows[1][key] = bad
    with pytest.raises(ValueError):
        ab.gate("decode", rows)


def test_caps_and_noise():
    with pytest.raises(ValueError, match="A/A"):
        ab.gate("decode", block((100, 107, 107, 103)))
    for n in (0, 3):
        with pytest.raises(ValueError):
            list(ab.plan(n))
        with pytest.raises(ValueError):
            ab.gate("decode", block() * n)


def test_stop_after_success():
    report = {}
    assert ab.execute(MANIFEST, 2, report, sample)
    assert len(report["runs"]) == 15
    assert set(report["gates"]) == set(ab.GATES)


@pytest.mark.parametrize("field,value", [
    ("device", "other"), ("threads", 24), ("max_cpu_temp_c", 80),
    ("numastat", "Node 0 Node 2\nTotal 99 1 100"), ("route_sha256", "f" * 64),
])
def test_fail_closed(field, value):
    report = {}
    with pytest.raises(ValueError):
        ab.execute(MANIFEST, 2, report,
                   lambda m, j: dict(sample(m, j), **{field: value}))
    assert len(report["runs"]) == 1


def test_manifest_binding():
    with pytest.raises(ValueError, match="path"):
        ab.binary(dict(path="llama-server"))
    with pytest.raises(ValueError, match="hash"):
        ab.binary(dict(path=sys.executable, sha256="0" * 64))


def test_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(ab.subprocess, "run", lambda *a, **k: pytest.fail("live probe"))
    assert ab.main(["--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and len(result["plan"]) == 27
    assert [r["arm"] for r in result["plan"][3:7]] == list("ABBA")
    with pytest.raises(SystemExit):
        ab.main(["--execute"])

@pytest.mark.parametrize("stage", ab.LIFECYCLE)
def test_lifecycle(stage):
    r = block()[0]
    r["lifecycle"][stage]["leases"] = 1
    with pytest.raises(ValueError, match="lifecycle"):
        ab.check_fences(r)
    del r["lifecycle"][stage]
    with pytest.raises(ValueError, match="missing"):
        ab.check_fences(r)


def test_separate_levers_and_no_silent_fallback():
    assert ab.levers(dict(arm="A", workload="decode")) == {ab.GRAPH: "0", ab.KV: "0"}
    assert ab.levers(dict(arm="B", workload="decode")) == {ab.GRAPH: "1", ab.KV: "0"}
    assert ab.levers(dict(arm="B", workload="prefill32768")) == {ab.GRAPH: "0", ab.KV: "1"}
    report = {}
    with pytest.raises(ValueError, match="sample"):
        ab.execute(MANIFEST, 2, report, lambda m, j: dict(sample(m, j), lever_fires=0))
    assert len(report["runs"]) == 5
