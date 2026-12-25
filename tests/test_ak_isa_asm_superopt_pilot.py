"""Offline gate regressions and independent checks of the live MI210 receipt."""

import json

import numpy as np
import pytest

import sys
from pathlib import Path

_BUNDLE = Path(__file__).resolve().parents[1] / 'data' / '2026-12-25' / 'ak_isa_asm_superopt_pilot'
if str(_BUNDLE) not in sys.path:
    sys.path.insert(0, str(_BUNDLE))

import ak_isa_superopt_gfx90a as pilot  # noqa: E402


@pytest.fixture(scope="module")
def receipt():
    return json.loads(pilot.RECEIPT.read_text())


def test_device_and_artifacts(receipt, tmp_path):
    assert receipt["task"] == pilot.TASK
    device = receipt["device"]
    assert device["hip"] == 0 and "MI210" in device["model"]
    assert device["arch"].split(":")[0] == "gfx90a"
    assert {"-O3", "--offload-arch=gfx90a", "-save-temps"} <= set(receipt["flags"])
    for filename, digest in receipt["sha256"].items():
        if filename.endswith((".hip", ".py", ".s")):
            assert pilot.sha(pilot.ROOT / filename) == digest
    path = tmp_path / "input.bin"
    w, _, _ = pilot.fixture(path)
    assert pilot.sha(path) == receipt["sha256"]["input.bin"]
    domain = np.arange(65536)
    assert np.array_equal(w[0, :, 0] & 65535, domain)
    assert np.array_equal(np.sort(w[0, :, 0] >> 16), domain)


@pytest.mark.parametrize("loop", ["A", "B"])
def test_reaudit_all_kernels(receipt, loop):
    (assembly,) = pilot.ROOT.glob("*-gfx90a.s")
    code = assembly.read_text()
    rows = receipt["loops"][loop]["kernels"]
    assert [r["name"] for r in rows] == [loop + str(i) for i in range(4)]
    assert len({r["isa"]["isa_sha256"] for r in rows}) == 4
    for row in rows:
        isa = pilot.isa_gate(code, row["name"])
        assert isa == row["isa"]
        assert isa["audit"]["status"] == "OK" and not isa["audit"]["findings"]
        assert isa["spills"] == isa["scratch_bytes"] == isa["mfma_hazards"] == 0
        assert min(isa[k] for k in ("sgpr", "vgpr", "valu")) > 0 and isa["agpr"] >= 0
        gate = row["replay"]
        assert gate["patterns"] == gate["bit_exact_pass"] == 65536
        assert gate["mismatches"] == 0
        assert gate["outputs"] == (11 if loop == "A" else 24) * 65536
        assert (
            gate["nan_prefill_finite"]
            and gate["output_canaries"]
            and gate["inputs_unchanged"]
        )
        fp64 = gate["fp64_oracle"]
        assert fp64["verdict"] == gate["verdict"] == isa["verdict"] == "PASS"
        assert (
            fp64["tol"] == 0
            and fp64["candidate_errors"] == fp64["eager_baseline_errors"]
        )


@pytest.mark.parametrize("loop", ["A", "B"])
def test_raw_abba_and_counters(receipt, loop):
    result = receipt["loops"][loop]
    rows = result["kernels"]
    eligible = []
    for row in rows[1:]:
        data = row["abba"]
        assert data["order"] == "ABBA" and data["launches_per_leg"] == 512
        samples = np.array(data["batch_ms"])
        assert samples.shape == (27, 4) and np.all(samples > 0)
        ratios = (samples[:, 0] + samples[:, 3]) / (samples[:, 1] + samples[:, 2])
        epochs = [np.median(w) for w in np.split(ratios, 3)]
        assert data["speedup_pct"] == pytest.approx((np.median(ratios) - 1) * 100)
        assert data["epoch_speedup_pct"] == pytest.approx(
            [(x - 1) * 100 for x in epochs]
        )
        assert data["sustained"] == (min(epochs) >= 1.05 and np.median(ratios) >= 1.05)
        if data["sustained"]:
            eligible.append(row)
        temp = np.asarray(data["junction_C_before_after"])
        clock = np.asarray(data["sclk_MHz"])
        assert temp.shape == (27, 4, 2) and clock.shape == (27, 4)
        assert (
            temp.max() <= receipt["device"]["junction_critical_C"] - 15
            and np.ptp(temp) <= 8
        )
        assert clock.min() >= 1600 and np.ptp(clock) <= 100 and data["thermally_clean"]
        counters = row["rocprofv3"]
        assert set(counters) == {loop + "0", row["name"]}
        for values in counters.values():
            assert set(values) == {"SQ_INSTS_VALU", "SQ_INSTS_SALU", "FETCH_SIZE"}
            assert all(np.isfinite(v) and v > 0 for v in values.values())
    assert result["verdict"] == ("GO" if eligible else "NO_KEEP")
    assert (
        result["best"]
        == max(eligible or rows[1:], key=lambda r: r["abba"]["speedup_pct"])["name"]
    )


@pytest.mark.parametrize("defect", ["spill", "mfma", "wrong_target"])
def test_isa_negative_controls(defect):
    (assembly,) = pilot.ROOT.glob("*-gfx90a.s")
    code = assembly.read_text()
    if defect == "wrong_target":
        with pytest.raises(ValueError):
            pilot.isa_gate(code.replace("gfx90a", "gfx942"), "A0")
        return
    if defect == "spill":
        code = code.replace(".vgpr_spill_count: 0", ".vgpr_spill_count: 1", 1)
    else:
        code = code.replace(
            "A0:",
            "A0:\nv_mfma_f32_16x16x16f16 v[0:3], v4, v5, v[0:3]\nv_add_f32 v9, v0, v8\n",
            1,
        )
    result = pilot.isa_gate(code, "A0")
    assert result["verdict"] == "FAIL"
    assert result["spills" if defect == "spill" else "mfma_hazards"] > 0


@pytest.mark.parametrize("defect", ["bit", "nan", "left", "right", "zero_sign"])
def test_replay_negative_controls(defect):
    n = pilot.N
    data = (np.zeros((1, n, 4), np.uint32), np.zeros((2, n, 4), np.int8), np.ones(n))
    # Every signed dot is zero. Each one-hot lane selects LUT[0].
    expected = np.zeros((11, n), np.float32)
    expected[3:] = -127
    raw = np.pad(
        expected.view(np.uint32),
        ((0, 0), (pilot.GUARD, pilot.GUARD)),
        constant_values=pilot.CANARY,
    )
    if defect == "bit":
        raw[3, pilot.GUARD + 42] ^= 1
    elif defect == "nan":
        raw[0, pilot.GUARD + 42] = 0x7FC01234
    elif defect == "zero_sign":
        raw[0, pilot.GUARD + 42] = 0x80000000
    else:
        raw[0, 0 if defect == "left" else -1] ^= 1
    _, gate = pilot.replay(raw, "A", data, expected)
    assert gate["verdict"] == "FAIL"
    if defect in ("left", "right"):
        assert not gate["output_canaries"]
    else:
        assert gate["first_bad_pattern"] == 42 and gate["bit_exact_pass"] == n - 1
        if defect == "nan":
            assert not gate["nan_prefill_finite"]
        if defect != "zero_sign":
            assert gate["fp64_oracle"]["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "defect",
    ["none", "slow_window", "hot", "clock", "baseline", "replay", "counters", "order"],
)
def test_decision_boundary(defect):
    lines = []
    for i in range(pilot.ROUNDS):
        ms = 104 if defect == "slow_window" and i < 9 else 105
        temp = 90000 if defect == "hot" else 45000
        hz = 800000000 if defect == "clock" else 1700000000
        for k in [0, 1, 0, 1] if defect == "order" else [0, 1, 1, 0]:
            lines.append(f"{i} {k} {100 if k else ms} {temp} {temp} {hz}")
    trace = "\n".join(lines)
    if defect == "order":
        with pytest.raises(ValueError):
            pilot.timing(trace, 1, 100)
        return
    abba = pilot.timing(trace, 1, 100)
    passed = {"verdict": "PASS"}
    failed = {"verdict": "FAIL"}
    rows = [
        {
            "name": "A0",
            "isa": failed if defect == "baseline" else passed,
            "replay": passed,
        },
        {
            "name": "A1",
            "isa": passed,
            "replay": failed if defect == "replay" else passed,
            "abba": abba,
            "rocprofv3": {}
            if defect == "counters"
            else {name: dict.fromkeys(pilot.COUNTERS, 1) for name in ("A0", "A1")},
        },
    ]
    assert pilot.decide(rows)["verdict"] == ("GO" if defect == "none" else "NO_KEEP")
