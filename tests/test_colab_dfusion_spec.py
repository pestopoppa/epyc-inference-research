import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "colab_prep"))
import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402

RECEIPT = ROOT / "data" / "2026-12-16" / "COLAB-DF2-DFUSION-AND-SPECO-HYGIENE-1.json"

# Deterministic offline fixtures (no verl import, no network).
VERL_SPECO = {"format": "dflash2-hf", "block_size": 16, "tap_layers": [1, 9, 17, 25, 33],
              "mix": "attn_mix", "hc_layout": "per_slot", "dtype": "bf16", "token_ids": "target_tokenizer"}
OURS = {"format": "dflash2-hf", "block_size": 16, "tap_layers": [1, 9, 17, 25, 33],
        "mix": "attn_mix", "hc_layout": "concat", "dtype": "bf16", "token_ids": "target_tokenizer",
        "export": "gguf_q8_0"}


def build_receipt() -> dict:
    return {"task": "COLAB-DF2-DFUSION-AND-SPECO-HYGIENE-1", "g4h": b16.SPEND_G4H,
            "dfusion_prechecks": list(b16.DFUSION_PRECHECKS), "speco_prefetch": b16.SPECO_PREFETCH,
            "speco_telemetry_fields": list(b16.SPECO_TELEMETRY_FIELDS),
            "verl_speco_export_diff": b16.verl_speco_export_diff(VERL_SPECO, OURS),
            "pinned_commit": None, "note": "offline fixture; verl-SpeCo commit unpinned, no hardware run"}


def test_cap_enforced():
    assert b16.arm_budget("dfusion_slotmix") == 1.0
    assert b16.arm_budget("dfusion_slotmix", 0.5) == 0.5
    with pytest.raises(cc.GateError):
        b16.arm_budget("dfusion_slotmix", 1.01)


def test_dfusion_gated_before_spend():
    b16.dfusion_gate({"export_ok": True, "load_ok": True, "identity_parity_ok": True})
    for bad in ({}, {"export_ok": True, "load_ok": True}, {"export_ok": True, "load_ok": True, "identity_parity_ok": False}):
        with pytest.raises(cc.GateError):
            b16.dfusion_gate(bad)
    with pytest.raises(cc.GateError):
        b16.main(["--arm", "dfusion_slotmix"])
    with pytest.raises(cc.GateError):
        b16.main(["--arm", "dfusion_slotmix", "--phase", "2"])


def test_vanilla_arm_preserved():
    assert b16.arm_budget("vanilla_phase1") == 1.0
    assert b16.parse_args([]).arm == "vanilla"
    assert b16.DEFAULT_TRAINER == "df2_colab_trainer:make_block16_trainer"
    gate = json.loads(b16.MANIFEST.read_text())["phase1"]["go_gate"]
    assert b16.decide({}, gate)[0] == "DROP"


@pytest.mark.parametrize("arm", ["healing_kv_maps", "qwen4_rl"])
def test_zero_spend_rejected(arm):
    assert b16.SPEND_G4H[arm] == 0.0
    with pytest.raises(cc.GateError, match="0 G4-h"):
        b16.arm_budget(arm)
    with pytest.raises(cc.GateError, match="0 G4-h"):
        b16.main(["--arm", arm])
    assert b16.SPEND_G4H["speco_prefetch_telemetry"] == 0.0


def test_speco_telemetry_schema():
    t = b16.speco_telemetry(30, 10, "v3")
    assert tuple(k for k in t if k != "tokens_per_round") == b16.SPECO_TELEMETRY_FIELDS
    assert t["tokens_per_round"] == 4.0
    for r in (0, None):
        assert b16.speco_telemetry(5, r, "v1")["tokens_per_round"] is None
    assert b16.SPECO_PREFETCH["max_queue_depth"] > 0


def test_verl_speco_export_diff_and_receipt():
    d = b16.verl_speco_export_diff(VERL_SPECO, OURS)
    assert not d["identical"] and set(d["diff"]) == {"hc_layout", "export"}
    assert b16.verl_speco_export_diff(OURS, OURS)["identical"]
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(build_receipt(), indent=1, sort_keys=True) + "\n")
    assert json.loads(RECEIPT.read_text())["g4h"]["dfusion_slotmix"] == 1.0
