import json
import sys
from pathlib import Path

import pytest

DEST = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "astra_audit3_gv7"
sys.path.insert(0, str(DEST))
import run_astra_gv7_audit as audit


@pytest.fixture(scope="module")
def data():
    return json.loads((DEST / "ASTRA-AUDIT-3-GV7-NT2-VS-NT3-MI210.json").read_text())


def test_elf(data):
    assert audit.metadata() == data["elf"]
    kernels = data["elf"]["kernels"]
    for symbol, vgpr, agpr, waves in [
        ("gv7_kernel<0, false>", 149, 0, 3),
        ("gv7_mt_kernel<2, false>", 232, 0, 2),
        ("gv7_mt_kernel<3, false>", 440, 204, 1),
        ("gv7_rows_mt_kernel<2, false>", 456, 256, 1),
        ("gv7_rows_mt_kernel<3, false>", 497, 241, 1),
    ]:
        (row,) = [r for r in kernels if symbol in r["symbol"]]
        assert (row["vgpr_count"], row["agpr_count"], row["register_wave_limit"]) == (
            vgpr,
            agpr,
            waves,
        )
        assert row["private_segment_fixed_size"] == row["vgpr_spill_count"] == 0
    assert {(312, 77), (504, 137)} <= {
        (r["private_segment_fixed_size"], r["vgpr_spill_count"])
        for r in kernels
        if "flash_attn_ext_mma_q" in r["symbol"]
        and "(ggml_type)8, (ggml_type)8" in r["symbol"]
    }


def test_reject_spill_or_fallback():
    kernels = [
        {
            "nt": i,
            "private_segment_fixed_size": 0,
            "vgpr_spill_count": 0,
            "sgpr_spill_count": 0,
        }
        for i in [1, 2, 3]
    ]
    p = {"calls": 1, "mma_q_hits": 0, "symbols": {"gv7_kernel": {"scratch_max": 0}}}
    assert audit.clean_path(kernels, [p])
    assert not audit.clean_path(kernels, [])
    for change in [
        {"mma_q_hits": 1},
        {"calls": 0},
        {"symbols": {}},
        {"symbols": {"gv7_kernel": {"scratch_max": 4}}},
    ]:
        assert not audit.clean_path(kernels, [p | change])
    for key in ["private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count"]:
        assert not audit.clean_path([kernels[0] | {key: 1}, *kernels[1:]], [p])


def test_arithmetic_and_gate():
    gate = {"hbm": 62, "sclk": 1700}
    slots = [
        {
            "mt": mt,
            "tokens": [1],
            "gate": [gate],
            "timings": {"predicted_per_second": speed},
        }
        for mt, speed in zip([1, 2, 2, 1], [100, 110, 180, 200], strict=True)
    ]
    p = audit.paired(slots)
    assert p["paired_pct"] == pytest.approx([10, -10])
    assert p["ci95_pct"] == pytest.approx([-127.06204736, 127.06204736])
    assert p["A_tps"] == 150 and p["B_tps"] == 145 and p["parity"]
    slots[-1]["tokens"] = [2]
    assert not audit.paired(slots)["parity"]
    for bad in [{"hbm": 62.1}, {"sclk": 1699}]:
        slots[0]["gate"] = [gate | bad]
        with pytest.raises(AssertionError):
            audit.paired(slots)


def test_receipt(data):
    assert set(data["cells"]) == set(audit.CELLS)
    assert data["default_mma_q_hits"] == data["all_mma_q_hits"] == 0
    assert data["zero_spill_gv7_and_no_generic_fallback"]
    for name, c in data["cells"].items():
        p = c["abba"]
        assert p == audit.paired(p["slots"])
        assert [x["directory"] for x in p["slots"]] == [
            name + "-" + s for s in ["A0", "B0", "B1", "A1"]
        ]
        for s in p["slots"]:
            assert len(s["tokens"]) == 128 and s["gate"][-1]["hbm"] == max(
                s["gate"][-1]["temps"]
            )
            assert 1 <= s["accL"] <= 8
        for trace in [c["default"], c["capped"], c["pure"]]:
            if trace is None:
                continue
            assert len(trace["tokens"]) == 64
            phases = trace["phases"]
            for k in ["calls", "ns", "mma_q_hits"]:
                assert (
                    phases["full"][k]
                    == phases["before_decode"][k] + phases["decode"][k]
                )
            assert phases["full"]["mma_q_hits"] == 0
            for phase in phases.values():
                for x in phase["symbols"].values():
                    assert x["pct"] == pytest.approx(100 * x["ns"] / phase["ns"])
                    assert x["ms"] == x["ns"] / 1e6
        if name.startswith("q38"):
            assert c["default_nt3"]["calls"] == (128 if "32768" in name else 272)
            assert (
                c["capped_nt2"]["calls"] > 0
                and not audit.isolated(c["capped"], 3)["calls"]
            )
            assert any(
                "gv7_kernel<0, false>" in s
                for s in c["pure"]["phases"]["decode"]["symbols"]
            )
            assert not audit.isolated(c["pure"], 3)["calls"]
        else:
            assert not c["default_nt3"]["calls"]
            assert any(
                "qsa_sparse_attn" in s
                for s in c["default"]["phases"]["decode"]["symbols"]
            )
