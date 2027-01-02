"""Offline screen tests. Synthetic codec vectors are not upstream parity evidence."""

import json
import struct
import subprocess

import pytest

from scripts.benchmark import octa_scalar_oracle as oracle
from scripts.benchmark import octa_qwen4_inf80_screen as screen


def test_live_gate(monkeypatch):
    run = subprocess.run
    calls = []

    def checked(cmd, **kwargs):
        assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == "-1"
        assert cmd[2].endswith("/scripts/validate/octa_license_provenance_gate.py")
        result = run(cmd, **kwargs)
        calls.append(json.loads(result.stdout)["verdict"])
        return result

    monkeypatch.setattr(subprocess, "run", checked)
    with pytest.raises(screen.ProvenanceHoldError, match="HOLD"):
        screen.verify_octa_provenance_gate()
    with pytest.raises(screen.ProvenanceHoldError):
        screen.verify_octa_provenance_gate(personal_use_ruling="bogus")
    plan = screen.run_plan(personal_use_ruling=screen.RULING)
    assert calls == ["HOLD", "CLEARED"]
    assert plan["provenance"]["mode"] == "personal-non-commercial"
    assert plan["phase"] == "phase0_offline_prep" and plan["gpu_touched"] is False
    assert plan["gpu"]["arch"] == "gfx90a" and plan["queued_for"] == "v15.2"


@pytest.mark.parametrize("data", [b"bad", b"[]", b'{"verdict":"CLEARED"}'])
def test_invalid_gate(monkeypatch, data):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, data)
    )
    with pytest.raises(screen.ProvenanceHoldError):
        screen.run_plan(personal_use_ruling=screen.RULING)


def test_s4_golden():
    codes = list(range(16)) * 16
    raw = oracle.pack_s4(2, [255, 0, 85, 170], codes)
    assert raw == bytes.fromhex("0040ff0055aa") + bytes.fromhex("1032547698badcfe") * 16
    assert oracle.unpack_s4(raw) == (2, [255, 0, 85, 170], codes)
    values = oracle.dequantize(50, raw)
    assert values[:16] == tuple(range(-15, 16, 2))
    assert values[64:128] == (0,) * 64
    assert values[128] == -5 and values[-1] == 10
    assert oracle.dot(50, raw, [1] * 256) == 0
    assert oracle.check_oracle(oracle.decode_s4(raw[:-1] + b"\xff"), values) > 0
    with pytest.raises(ValueError):
        oracle.decode_s4(raw[:-1])
    with pytest.raises(ValueError):
        oracle.decode_s4(b"\x00\x7c" + raw[2:])


# Deliberately simple fixture functions exercise packing and indexing independently
# of any held upstream tables. No default decoder is inferred from this fixture.
FIXTURE = oracle.CodecFixture(
    split=lambda raw: (raw[:6], raw[6:]),
    join=lambda meta, payload: meta + payload,
    scales=lambda meta: [struct.unpack_from("<e", meta)[0]] * 256,
    e8_point=lambda index: [(-1 if index >> i & 1 else 1) * (1 + (index >> 8)) for i in range(8)],
    trellis=lambda meta, fields: (meta[2], fields),
    hash_pair=lambda state, symbol: (state, symbol),
    gaussian=bytes(range(256)),
)


@pytest.mark.parametrize(
    "kind,size,width,count", [(47, 70, 16, 32), (48, 86, 5, 128), (49, 102, 6, 128)]
)
def test_synthetic_fields(kind, size, width, count):
    layout = oracle.LAYOUTS[kind]
    assert (layout.qk, layout.type_size, layout.bpw) == (256, size, size / 32)
    fields = (1, 2, 3) + (0,) * (count - 4) + ((1 << width) - 1,)
    meta = bytes.fromhex("0038ff000000")
    raw = oracle.pack_fields(kind, meta, fields, FIXTURE)
    assert (
        len(raw) == size and raw[6:8] == {47: b"\x01\x00", 48: b"\x41\x0c", 49: b"\x81\x30"}[kind]
    )
    assert oracle.unpack_fields(kind, raw, FIXTURE) == (meta, fields)
    values = oracle.dequantize(kind, raw, fixture=FIXTURE)
    if kind == 47:
        assert values[:8] == (-0.5,) + (0.5,) * 7 and values[-8:] == (-128,) * 8
    else:
        lut = oracle.pair_lut(kind, FIXTURE)
        assert len(lut) == (16384 if kind == 48 else 32768)
        assert values[:4] == (-0.5, 0.5, (-31 if kind == 48 else -63) / 2, 1)
        assert values == oracle.dequantize(kind, raw, fixture=FIXTURE, lut=lut)
        with pytest.raises(ArithmeticError):
            oracle.dequantize(kind, raw, fixture=FIXTURE, lut=bytes(len(lut)))
    assert oracle.dot(kind, raw, [1] + [0] * 255, fixture=FIXTURE) == values[0]
    flipped = raw[:6] + bytes([raw[6] ^ 1]) + raw[7:]
    assert oracle.check_oracle(oracle.dequantize(kind, flipped, fixture=FIXTURE), values) > 0
    with pytest.raises(ValueError):
        oracle.dequantize(kind, raw[:-1], fixture=FIXTURE)
    with pytest.raises(ValueError):
        oracle.dequantize(kind, raw)
    with pytest.raises(ValueError):
        oracle.pack_fields(kind, meta, (1 << width,) * count, FIXTURE)


def registry():
    reg = oracle.RhtSignVectorRegistry()
    for i, backend in enumerate(oracle.BACKENDS):
        reg.register(backend, 100 * (i + 1), [1, -1, 1, -1])
    return reg


def test_rht():
    reg = registry()
    reg.capture()
    values = [1, 2, 3, 4]
    outputs = oracle.validate_rht_sign_ownership(reg, values)
    assert set(outputs.values()) == {(-1, 5, 0, -2)}
    assert oracle.rht(outputs["CPU"], [1, -1, 1, -1], inverse=True) == tuple(values)
    outputs["ROCm1"] = (-1, 5, -0.0, -2)
    with pytest.raises(ValueError, match="bit mismatch"):
        oracle.validate_rht_sign_ownership(reg, values, replay_outputs=outputs)


@pytest.mark.parametrize("fault", ["missing", "alias", "host", "drift", "different"])
def test_rht_fault(fault):
    reg = registry()
    signs = [1, -1, 1, -1]
    if fault == "missing":
        del reg.buffers[4, "CPU"]
    if fault == "alias":
        reg.register("ROCm1", 100, signs)
    if fault == "host":
        reg.register("ROCm1", 200, signs, owner="CPU")
    if fault == "different":
        reg.register("ROCm1", 200, [1] * 4)
    reg.capture()
    if fault == "drift":
        reg.register("ROCm0", 400, signs)
    with pytest.raises(ValueError):
        oracle.validate_rht_sign_ownership(reg, [1] * 4)


def arm(loss=0, speed=105):
    return dict(
        reference="Q8_0",
        same_base=True,
        full_vocab=True,
        oracle_max_abs_err=0,
        tol=0,
        kld=0.03,
        personal_use_ruling=screen.RULING,
        ref_records=[dict(id=i, correct=True) for i in range(20)],
        cand_records=[dict(id=i, correct=i >= loss) for i in range(20)],
        abba={
            b: {cell: [(100, speed, speed, 100)] * 3 for cell in screen.CELLS}
            for b in screen.BASELINES
        },
    )


@pytest.mark.parametrize(
    "kld,loss,expected",
    [
        (0.03, 0, "GO"),
        (0.04, 0, "REVIEW"),
        (0.05, 0, "REVIEW"),
        (0.051, 0, "FAIL-STOP"),
        (0.02, 1, "REVIEW"),
        (0.02, 2, "FAIL-STOP"),
        (float("nan"), 0, "FAIL-STOP"),
    ],
)
def test_quality(kld, loss, expected):
    result = screen.evaluate_octa_screen_arm(**{**arm(loss), "kld": kld})
    assert result["verdict"] == expected
    if loss:
        assert result["reasoning"]["accuracy_drop_pp"] == 5 * loss


def test_fail_first():
    data = arm()
    data.update(oracle_max_abs_err=1, kld=None, abba=None)
    assert screen.evaluate_octa_screen_arm(**data)["reason"] == "oracle"
    data["personal_use_ruling"] = None
    with pytest.raises(screen.ProvenanceHoldError):
        screen.evaluate_octa_screen_arm(**data)


@pytest.mark.parametrize("baseline", screen.BASELINES)
def test_controls(baseline):
    data = arm(speed=104)
    assert screen.evaluate_octa_screen_arm(**data)["verdict"] == "STOP"
    data["capacity"] = {b: [(100, 101, 101, 100)] * 3 for b in screen.BASELINES}
    assert screen.evaluate_octa_screen_arm(**data)["verdict"] == "GO"
    data["capacity"][baseline] = [(100, 100, 100, 100)] * 3
    assert screen.evaluate_octa_screen_arm(**data)["verdict"] == "STOP"
    data = arm()
    data["abba"][baseline][screen.CELLS[-1]].pop()
    assert screen.evaluate_octa_screen_arm(**data)["verdict"] == "STOP"


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": "Q4_K_M"},
        {"same_base": False},
        {"full_vocab": False},
        {"cand_records": []},
        {"oracle_max_abs_err": float("nan")},
        {"tol": float("inf")},
    ],
)
def test_bad_evidence(changes):
    assert screen.evaluate_octa_screen_arm(**{**arm(), **changes})["verdict"] == "FAIL-STOP"


def test_first_mismatch():
    def lanes():
        yield 1
        yield 2
        pytest.fail("read past mismatch")

    assert oracle.check_oracle(lanes(), [1, 3, 4]) == 1
    with pytest.raises(ValueError):
        oracle.check_oracle([], [])
