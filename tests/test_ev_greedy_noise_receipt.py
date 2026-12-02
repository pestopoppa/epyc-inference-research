"""EV-GREEDY-NOISE-RECEIPT-1: provenance + cross-device floor guards."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "benchmark"
_spec = importlib.util.spec_from_file_location("aa_nf", BENCH / "autokernel_aa_noise_floor.py")
nf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nf)


def _prov(**over):
    base = dict(device="MI210", concurrency=1, request_order_seed=0, cache_state="warm",
                same_device_aa_flip_rate_floor=0.0, same_device_aa_n=20)
    base.update(over)
    return nf.build_receipt_provenance(**base)


def test_complete_provenance_valid():
    assert nf.validate_receipt_provenance(_prov()) == (True, [])
    assert nf.validate_receipt_provenance({"provenance": _prov()})[0]


def test_np_alias():
    p = _prov()
    p["np"] = p.pop("concurrency")
    assert nf.validate_receipt_provenance(p)[0]


@pytest.mark.parametrize("field", nf.REQUIRED_PROVENANCE_FIELDS)
def test_missing_field_fails_closed(field):
    p = _prov()
    del p[field]
    ok, missing = nf.validate_receipt_provenance(p)
    assert not ok and field in missing


def test_bool_concurrency_rejected():
    ok, missing = nf.validate_receipt_provenance(_prov(concurrency=True))
    assert not ok and "concurrency" in missing


@pytest.mark.parametrize("scope", ["same_device", "single_device"])
def test_cross_device_with_same_device_floor_rejected(scope):
    ok, _ = nf.validate_comparison_floor("MI210", "EPYC", floor_scope=scope,
                                         same_device_aa_floor_pct=0.013)
    assert not ok


def test_cross_device_floor_passes():
    ok, _ = nf.validate_comparison_floor("MI210", "EPYC", floor_scope="cross_device",
                                         cross_device_floor_pct=4.0)
    assert ok
    assert not nf.validate_comparison_floor("MI210", "EPYC", floor_scope="cross_device")[0]


def test_same_device_passes():
    ok, _ = nf.validate_comparison_floor("MI210", "ROCm0", floor_scope="same_device",
                                         same_device_aa_floor_pct=0.013)
    assert ok


def test_rng_scanner_catches_planted(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("import random\nrandom.random()\nrandom.shuffle([1])\n"
                 "r = random.Random(1)\n")
    calls = {h["call"] for h in nf.find_global_rng_calls([f])}
    assert calls == {"random.random", "random.shuffle"}


def test_no_global_rng_in_target_files():
    paths = [BENCH / "autokernel_aa_noise_floor.py", BENCH / "answer_scoring.py"]
    assert nf.find_global_rng_calls(paths) == []


def test_summarise_receipt_has_provenance(capsys):
    result = nf.summarise("decode tg128", [10.0, 10.1, 9.9], [10.0, 10.0, 10.1])
    receipt = {"schema": "epyc.autokernel.aa_noise_floor.v1", "results": [result],
               "provenance": _prov(same_device_aa_n=result["pairs"])}
    assert nf.validate_receipt_provenance(receipt) == (True, [])
