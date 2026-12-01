"""Tests for AK-ROOFLINE-TRIPWIRE-1 offline replay & durable receipt."""
from __future__ import annotations

import json
import re

import pytest

from .. import roofline_tripwire as rt
from . import ak_roofline_tripwire_replay as mod

RECEIPT_PATH = mod.DEFAULT_OUTPUT


def test_receipt_exists_and_clean_json():
    assert RECEIPT_PATH.is_file(), f"Missing durable receipt: {RECEIPT_PATH}"
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw)
    mod._assert_json_clean(payload)
    # Zero ephemeral /tmp/ paths (RAID0 /mnt/raid0/llm/tmp/ is persistent archive, not /tmp/).
    assert not re.search(r'(?<![a-zA-Z0-9_/-])/tmp/', raw)
    # Zero raw integer literals >= 10^11 anywhere in JSON.
    for match in re.finditer(r'(?<!["\w.-])(-?\d+)(?!["\w.])', raw):
        assert abs(int(match.group(1))) < 10**11, f"large int literal: {match.group(0)}"


def test_replay_summary_zero_false_holds_and_zero_rejects():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert payload["schema"] == mod.SCHEMA
    assert payload["zero_inference"] is True

    meta = payload["ceilings_and_era_metadata"]
    ceil = meta["authoritative_ceilings_gbps"]
    assert ceil["mi210"] == pytest.approx(1638.0)
    assert ceil["cpu-quarter-24t"] == pytest.approx(129.0)
    assert ceil["cpu-half-48t"] == pytest.approx(259.8)
    assert ceil["cpu-full-host"] == pytest.approx(520.0)
    assert meta["e22_ddr5_5600_reference"]["full_host_96t_local_gbps"] == pytest.approx(539.3)
    assert meta["e22_ddr5_5600_reference"]["full_host_96t_interleaved_gbps"] == pytest.approx(485.9)

    s = payload["summary"]
    assert s["total_recorded_keeps"] >= 100
    assert s["gpu_recorded_keeps"] >= 40
    assert s["cpu_recorded_keeps"] >= 60
    assert s["verified_keeps_suspect_false_holds"] == 0
    assert s["rejected_by_tripwire"] == 0
    assert s["census_records_suspect"] == 0
    assert s["synthetic_canaries_passed"] == s["synthetic_canaries_total"]
    assert s["acceptance_met"] is True


def test_replay_table_covers_db_and_campaign_keeps_without_rejects():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    rows = payload["recorded_keeps_replay_table"]
    assert len(rows) == payload["summary"]["total_recorded_keeps"]
    groups = {r["source_group"] for r in rows}
    assert groups == {"experiments_db", "campaign_keep_receipt"}
    for row in rows:
        assert row["rejected"] is False
        assert row["hold"] is False
        assert row["tripwire_status"] in (rt.STATUS_PLAUSIBLE, rt.STATUS_NOT_APPLICABLE)


def test_synthetic_canaries_prove_suspect_hold_never_reject():
    payload = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    canaries = {c["case_id"]: c for c in payload["synthetic_canary_checks"]}
    for cid in (
        "synth-mi210-above-1638",
        "synth-cpu-quarter-above-129",
        "synth-cpu-half48t-above-259.8",
        "synth-cpu-fullhost-above-520",
    ):
        c = canaries[cid]
        assert c["actual_status"] == rt.STATUS_SUSPECT
        assert c["hold"] is True
        assert c["rejected"] is False
        assert c["requires_recheck"] == ["correctness", "residency"]
        assert c["keep_screen_status"] == "suspect_roofline_hold"

    boundary = canaries["synth-mi210-between-1500-and-1638"]
    assert boundary["actual_status"] == rt.STATUS_PLAUSIBLE
    assert boundary["hold"] is False
    assert boundary["keep_screen_status"] == "confirmed_e2e"


def test_assert_json_clean_guards():
    with pytest.raises(ValueError):
        mod._assert_json_clean({"ns": 10**11})
    with pytest.raises(ValueError):
        mod._assert_json_clean({"p": "/tmp/foo.json"})
    mod._assert_json_clean({"p": "/mnt/raid0/llm/tmp/foo.json", "n": 42})
