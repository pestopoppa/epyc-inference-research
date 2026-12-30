"""Offline checks for the CPU receipt, reference cache and routing heads."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark import arc_native_gguf_float64_parity as arc

R = json.loads((arc.DATA / f"{arc.TASK}-CPU.json").read_text())


def test_frozen():
    data, digest = arc.load_frozen()
    assert digest == R["manifest_sha256"]
    items = data["fixtures"]
    assert [len(f["token_ids"]) for f in items[-3:]] == [512, 1024, 2048]
    assert set.union(*(set(f["roles"]) for f in items)) == set(arc.ROLES)
    assert {f["regime"] for f in items} == set(range(5))
    assert data["reset"] == [0, 10, 0]
    split = data["append"]
    assert split["base"] - 1 in items[split["index"]]["offsets"][:-1]
    assert [f["id"] for f in items] == [f["id"] for f in R["fixtures"]]


def test_artifacts():
    assert arc.sha(arc.CACHE) == R["reference_sha256"]
    assert arc.sha(Path(R["native"]["command"][0])) == R["encoder_sha256"]
    assert arc.sha(arc.MODULE) == R["artifacts"]["arc_heads.py"]
    assert arc.sha(arc.HEADS) == R["artifacts"]["runtime/heads.safetensors"]
    sums = (arc.MODEL / "SHA256SUMS").read_text().splitlines()
    for name, digest in R["artifacts"].items():
        if name != "arc_heads.py":
            assert f"{digest}  ./{name}" in sums
    with np.load(arc.CACHE) as cache:
        assert str(cache["manifest"]) == R["manifest_sha256"]
        for i, f in enumerate(R["fixtures"]):
            a, b = cache[f"fp32_{i}"], cache[f"bf16_{i}"]
            assert a.shape == b.shape == (f["rows"], 1024)
            assert arc.hidden_diff(a, b) == pytest.approx(
                R["hidden"]["bf16_vs_fp32"]["fixtures"][i]
            )


def test_reset():
    x = np.array([0], np.float32)
    assert arc.reset_delta(x, x.copy()) == R["native"]["reset_max_abs"] == 0
    with pytest.raises(ValueError, match="GDN"):
        arc.reset_delta(x, -x)
    assert 0 <= R["native"]["append_max_abs"] < 1


def test_scope():
    verified, excluded = arc.head_inventory()
    assert verified == R["verified_routing"]
    assert set(verified) == {"stage_one", "stage_two"}
    assert excluded == R["excluded_static_bytes"]
    assert set(excluded) == {"signals.pii", "signals.topic", "question_head/qh4in-full-e3"}
    assert sum(p.stat().st_size for p in arc.DATA.glob("*.json")) < 5000000


def test_receipt():
    assert R["task"] == arc.TASK and R["backend"] == "cpu"
    native = R["native"]
    assert native["budget_probe_tokens"] == native["health"]["budget"] == 8192
    assert native["health"]["engine"].startswith("llamacpp@b11669-arc+cpu+")
    for label in arc.PAIRS:
        h = R["hidden"][label]
        assert 0 <= h["mean_abs"] <= h["max_abs"]
        assert 0.99 < h["min_cos"] <= 1
        for key in ("stage_one", "stage_two"):
            head = R[key][label]
            assert head["top1_matches"] == sum(d["top1_match"] for d in head["fixtures"]) == 12
            for metric in ("max_abs", "usage_max_rel"):
                assert head[metric] == max(d[metric] for d in head["fixtures"])
    cast = R["stage_one"]["cast_vs_f64"]
    assert 0 < cast["max_abs"] < 1e-5 and cast["top1_matches"] == 12
    for stage in ("stage_one", "stage_two"):
        assert R[stage]["vmrss_mib"] > R[stage]["baseline_mib"] > 0
    for block in (
        native,
        R["fp32"],
        R["bf16"],
        R["stage_one"]["latency"]["native"],
        R["stage_two"]["latency"]["native"],
    ):
        assert len(block["ms"]) == 12
        assert arc.percentiles(block["ms"]) == pytest.approx(
            {k: block[k] for k in ("p50_ms", "p95_ms")}
        )


@pytest.mark.parametrize(
    "stage,count,dtype,score,usage,winner",
    [
        (
            "stage_one",
            56,
            "float64",
            0.7290139758160471,
            [38.35475136697483, 1058392.6724348716, 30826.576207905706, 12669.21811258922],
            6,
        ),
        (
            "stage_two",
            5732,
            "float32",
            0.24807879328727722,
            [0.010071663185954094, 8182055.5, 5042.01025390625, 277.9664611816406],
            267,
        ),
    ],
)
def test_zero_readout(stage, count, dtype, score, usage, winner):
    from safetensors import safe_open

    with safe_open(arc.HEADS, framework="pt" if stage == "stage_one" else "np") as src:
        weights = {
            k.split(".", 1)[1]: src.get_tensor(k) for k in src.keys() if k.startswith(stage + ".")
        }
    predict = getattr(arc, stage)(weights)
    p, u = predict(np.zeros((1, 1024), np.float32), dict(roles=["user"], regime=0))
    assert p.dtype == u.dtype == np.dtype(dtype) and R[stage]["dtype"] == dtype
    assert p.shape == (count,) and u.shape == (count, 4) and R[stage]["count"] == count
    assert np.nanargmax(p) == winner
    tol = 1e-11 if stage == "stage_one" else 2e-6
    assert p[0] == pytest.approx(score, rel=tol)
    np.testing.assert_allclose(u[0], usage, rtol=tol)
    assert (np.isnan(p).sum(), np.isnan(u).sum()) == ((11, 68) if stage == "stage_one" else (0, 0))


def test_ordered_reduction():
    x = np.array([[1e8, 1, -1e8, 3]], np.float32)
    w = np.ones_like(x)
    assert arc.dot(x, w).item() == arc.dot(x[0], w).item() == 3


def test_hip_health_rejects_cpu_fallback():
    assert arc.engine_matches("llamacpp@b11669-arc+rocm+kv-f16+fa", "hip")
    assert not arc.engine_matches(R["native"]["health"]["engine"], "hip")


def test_hip_receipt():
    hip = json.loads((arc.DATA / f"{arc.TASK}-HIP.json").read_text())
    assert hip["task"] == arc.TASK and hip["backend"] == "hip"
    assert hip["manifest_sha256"] == R["manifest_sha256"]
    assert hip["reference_sha256"] == R["reference_sha256"]
    assert hip["artifacts"] == R["artifacts"]
    assert arc.sha(Path(hip["native"]["command"][0])) == hip["encoder_sha256"]
    native = hip["native"]
    assert native["budget_probe_tokens"] == native["health"]["budget"] == 8192
    assert arc.engine_matches(native["health"]["engine"], "hip")
    assert native["reset_max_abs"] == 0.0
    assert 0 <= native["append_max_abs"] < 1
    for label in arc.PAIRS:
        h = hip["hidden"][label]
        assert 0 <= h["mean_abs"] <= h["max_abs"]
        assert 0.99 < h["min_cos"] <= 1
        for key in ("stage_one", "stage_two"):
            head = hip[key][label]
            assert head["top1_matches"] == sum(d["top1_match"] for d in head["fixtures"]) == 12
    vram = hip["gpu_vram"]
    assert vram["pci_bus"] == "0000:43:00.0"
    assert vram["sysfs_delta_mib"] > 500
    assert vram["ggml_rocm0_total_mib"] > 500

