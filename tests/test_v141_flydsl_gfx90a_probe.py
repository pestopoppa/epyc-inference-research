import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/benchmark/v141_flydsl_probe"))
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import bench_flydsl_vs_rocblas_mi210 as bench
from flydsl_gfx90a_layout_oracle import (
    Layout,
    coalesce,
    complement,
    compose,
    fragment_layout,
    lds_byte_offset,
    probe_host_toolchain,
    verify_swizzle,
)


def offsets(layout):
    return list(map(layout, range(layout.size)))


def test_nested():
    a = Layout(((2, 3), 1, 4), ((1, 2), 77, 9))
    assert a.size == 24 and a.cosize == 33
    assert a(((1, 2), 0, 1)) == a((5, 0, 1)) == a(11) == 14
    assert coalesce(a) == Layout((6, 4), (1, 9))
    assert offsets(a) == offsets(coalesce(a))
    assert offsets(coalesce(Layout((1, 1), (3, 2)))) == [0]
    for coord in [-1, 24, ((2, 0), 0, 0)]:
        with pytest.raises(IndexError):
            a(coord)
    with pytest.raises(ValueError):
        Layout((2, 3), 1)


def test_composition():
    a = Layout((3, 4), (4, 1))
    b = Layout((2, 6), (6, 1))
    c = Layout((2, (3, 2)), (1, (4, 2)))
    left, right = compose(compose(a, b), c), compose(a, compose(b, c))
    assert offsets(left) == offsets(right) == [a(b(c(i))) for i in range(12)]
    assert left((1, (1, 0))) == a(b(5))
    assert left.cosize == 12
    with pytest.raises(ValueError):
        compose(a, Layout(3, 6))


@pytest.mark.parametrize(
    "layout", [Layout(4, 2), Layout(((2, 2), 2), ((16, 1), 4)), Layout(64, 1)]
)
def test_complement(layout):
    x, y = offsets(layout), offsets(complement(layout, 64))
    assert set(x) & set(y) == {0}
    assert sorted(i + j for i in x for j in y) == list(range(64))


def test_invalid_complement():
    with pytest.raises(ValueError):
        complement(Layout((2, 2), (1, 1)))
    with pytest.raises(ValueError):
        complement(Layout(3, 2), 7)


def test_lds():
    assert verify_swizzle()
    assert not verify_swizzle(lambda r, c: 4 * (32 * r + c))
    assert not verify_swizzle(lambda r, c: 4 * (r ^ c))
    for col in range(32):
        assert {lds_byte_offset(r, col) // 4 % 32 for r in range(32)} == set(range(32))
        for row in range(32):
            assert lds_byte_offset(row, row ^ col) == 128 * row + 4 * col


@pytest.mark.parametrize("suffix", ["f16", "bf16_1k"])
@pytest.mark.parametrize("d,k", [(16, 16), (32, 8)])
def test_wave64(d, k, suffix):
    op = f"v_mfma_f32_{d}x{d}x{k}{suffix}"
    a, b, c = [fragment_layout(op, x) for x in "ABC"]
    for layout, total in [(a, d * k), (b, k * d), (c, d * d)]:
        assert sorted(offsets(layout)) == list(range(total))
    regs = 4 if d == 16 else 16
    assert 64 * regs == d * d
    for lane in range(64):
        group, col = divmod(lane, d)
        for half in range(4):
            reduction = 4 * group + half
            assert divmod(a((lane, half)), k) == (col, reduction)
            assert divmod(b((lane, half)), d) == (reduction, col)
        rows = (
            [4 * group + i for i in range(4)]
            if d == 16
            else [4 * group + block + i for block in (0, 8, 16, 24) for i in range(4)]
        )
        assert [divmod(c((lane, r)), d) for r in range(regs)] == [
            (row, col) for row in rows
        ]


@pytest.mark.parametrize(
    "op",
    [
        "v_mfma_f32_16x16x32_fp8_fp8",
        "BufferLoadAsyncLDS128b",
        "CDNA3_FP8_COPY",
        "v_mfma_f32_16x16x32f16",
    ],
)
def test_illegal(op):
    with pytest.raises(ValueError):
        fragment_layout(op)


def test_order_and_threshold():
    log = []

    def timer(name):
        log.append(name)
        return {"r": 1.02, "f": 1}[name]

    pairs = bench.paired_samples("r", "f", timer, 4)
    assert log == list("rffrrffr")
    assert bench.evaluate(pairs)["status"] == "continue"
    assert (
        bench.evaluate([[101.999, 100], [99, 100], [500, 100]])["status"]
        == "futility_stop"
    )
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            bench.evaluate([(1, bad)])


def test_probe(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    for name in (
        "llvm/bin/clang",
        "include/rocblas/rocblas.h",
        "lib64/librocblas.so.4",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o755)
    probe = probe_host_toolchain()
    assert probe["missing"] == ["fly-opt", "mlir-opt"]
    assert probe["classification"] == "compiler_gap"
    for tool in probe["missing"]:
        (tmp_path / "llvm/bin" / tool).touch(mode=0o755)
    assert probe_host_toolchain()["classification"] == "present_unverified"


def test_receipts(monkeypatch):
    args = SimpleNamespace(
        candidate="fixture", dry_run=True, shape=[2048] * 3, dtype="bf16", pairs=1
    )
    monkeypatch.setattr(
        bench,
        "probe_host_toolchain",
        lambda: {"missing": [], "paths": {"rocblas_library": "fixture"}},
    )
    monkeypatch.setattr(bench, "measure", lambda *_: pytest.fail("entered live path"))
    assert bench.run(args)["status"] == "dry_run"
    args.dry_run = False
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    assert bench.run(args)["status"] == "disabled"
    result = bench.measurement_fields(bench.evaluate([[101, 100]]))
    assert (
        result["status"] == "futility_stop"
        and result["classification"] == "compiler_gap"
    )


def test_cli(tmp_path):
    cmd = [
        "nice",
        "-n",
        "19",
        "taskset",
        "-c",
        "16-21",
        "env",
        "HIP_VISIBLE_DEVICES=-1",
        sys.executable,
        "-B",
        str(Path(bench.__file__)),
        "--dry-run",
        "--candidate",
        "absent",
        "--dtype",
        "bf16",
        "--shape",
        "2049",
        "3072",
        "4096",
    ]
    env = dict(os.environ, ROCM_PATH=str(tmp_path))
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "compiler_gap" and receipt["dry_run"]
    assert receipt["measurement"] is None and receipt["shape"] == [2049, 3072, 4096]
    assert "rocm_llvm" in receipt["toolchain_probe"]["missing"]
    assert (
        subprocess.run(
            cmd[:-1] + ["2047"], check=False, capture_output=True, env=env
        ).returncode
        == 2
    )
