import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import voltron_lfm3_packet as v  # noqa: E402


def test_reject_score_inheritance():
    assert v.check_score_inheritance({"artifact": "gguf_q4_k_m", "config_tag": "gguf"})
    assert not v.check_score_inheritance({"artifact": "bf16", "config_tag": v.HEADLINE_TAG})


def test_reject_phone_fit_from_weights():
    assert v.check_phone_fit({"weights_gb": 1.25})
    full = dict(weights_gb=1.25, kv_gb=0.3, hybrid_state_gb=0.1, scratch_gb=0.2, abi_thermal_gb=0.1)
    assert v.check_phone_fit(full, budget_gb=4.0)  # not measured on phone
    assert not v.check_phone_fit({**full, "measured_on_phone": True}, budget_gb=4.0)
    assert v.check_phone_fit({**full, "measured_on_phone": True}, budget_gb=1.5)


def test_stage3_gate():
    assert v.stage3_advance(-1.0, 0.12, True, True, True)["advance"]
    assert not v.stage3_advance(-2.0, 0.12, True, True, True)["advance"]
    assert not v.stage3_advance(-1.0, 0.09, True, True, True)["advance"]
    assert not v.stage3_advance(-1.0, 0.12, True, True, False)["advance"]
    assert not v.stage3_advance(-1.0, 0.12, False, True, True)["advance"]


def test_license_and_decon_fail_closed():
    lic = v.license_audit()
    assert lic["license"] == "LFM Open License v1.0" and "10M" in lic["revenue_threshold_usd"]
    assert lic["standalone_license_file"] is False and lic["fail_closed"]
    d = v.decontamination_audit()
    assert d["ngram13_sufficient"] is False and d["fail_closed"]


def test_plugin_memmap_audit():
    if not v.PLUGIN_PATH.exists():
        pytest.skip("plugin audit file absent")
    a = v.audit_plugin_memmap()
    assert a["copies_to_device"] and a["zero_vram_claim_refuted"]
    assert any(230 <= n <= 256 for n in a["memmap_copy_lines_225_260"])


def test_llama_gap():
    if not v.LLAMA_ARCH.exists():
        pytest.skip("llama.cpp absent")
    g = v.llama_lfm_gap()
    assert g["has_lfm2"] and g["has_lfm2moe"] and not g["has_lfm3"]


def test_hash_deterministic_and_six_views():
    ids = [5, 9, 300, 7, 11, 13, 2]
    h = v.hash_views(ids, 4096)
    assert h == v.hash_views(ids, 4096) and len(h) == 6
    assert all(0 <= x < 4096 for x in h)
    assert v.TOKEN_ORDERS == (2, 3, 4, 6) and v.STRUCT_ORDERS == (3, 5)
    assert len(set(h)) > 1


def test_dequant_and_rank8():
    q = np.array([[-128, 0, 127]], dtype=np.int8)
    out = v.dequant(q, 0.5)
    assert np.allclose(out, [[-64, 0, 63.5]])
    rng = np.random.default_rng(0)
    lat, u, w = rng.normal(size=(3, 4)), rng.normal(size=(4, 8)), rng.normal(size=(8, 5))
    assert np.allclose(v.rank8_project(lat, u, w), lat @ u @ w, atol=1e-4)
    with pytest.raises(AssertionError):
        v.rank8_project(lat, u[:, :4], w[:4])


def test_kl_properties():
    rng = np.random.default_rng(1)
    base, bias = rng.normal(size=50), rng.normal(size=50)
    r0 = v.m85_cpu_reference(base, bias, 0.0)
    assert r0["kl"] == pytest.approx(0.0, abs=1e-9)
    r = v.m85_cpu_reference(base, bias, 1.0, kl_cap=1e9)
    assert r["kl"] >= 0
    rc = v.m85_cpu_reference(base, bias * 5, 1.0, kl_cap=0.05)
    assert rc["clamped"] and rc["within_cap"] and rc["gate_used"] < 1.0


def test_rollback_slot_reuse_isolation():
    z = v.ZoneRouter(3, threshold=0.5)
    assert z.gate(0, [0.1, 0.2], 1) == -1  # below threshold
    z.gate(0, [0.9, 0.1], 2)
    snap = z.snapshot(0)
    z.gate(0, [0.1, 0.8], 3)
    z.gate(1, [0.7, 0.1], 1)
    other = z.snapshot(1)
    z.rollback(0, snap)
    assert z.snapshot(0) == snap and z.snapshot(1) == other
    z.reset_slot(0)
    assert z.snapshot(0) == (-1, 0, -1) and z.snapshot(1) == other


def test_generated_artifacts(tmp_path):
    r = v.write_all(tmp_path)
    j = json.loads((tmp_path / f"{v.RECEIPT_ID}.json").read_text())
    assert j == json.loads(json.dumps(r))
    assert j["packet_a"]["priority"] == "PRIMARY" and j["packet_b"]["priority"] == "SEPARATE_OPTIONAL"
    assert {c["id"] for c in j["packet_a"]["candidates"]} >= {"incumbent", "lfm3_1p7b_official"}
    assert not v.validate_receipt(j)
    ids = [c for c in j["packet_a"]["candidates"] if "file_gb" in c]
    assert len(ids) == 5
    for name in (f"{v.RECEIPT_ID}.json", "MODEL-VOLTRON-LFM3-GRAPHENE-PACKET.md", "VOLTRON-M85-ABLATION-PACKET.md"):
        assert not re.search(r"\d{12,19}", (tmp_path / name).read_text())
    assert "DO NOT inherit" in (tmp_path / "MODEL-VOLTRON-LFM3-GRAPHENE-PACKET.md").read_text()
    assert "LFM Open License v1.0" in (tmp_path / "VOLTRON-M85-ABLATION-PACKET.md").read_text()
