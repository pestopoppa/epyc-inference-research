"""Validate AMD-UP-0 ledger (offline; no git/GPU access)."""
import json
import re
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data" / "amd-upstream-contribution-20261224"
LEDGER = json.loads((D / "CONTRIBUTION_LEDGER.json").read_text())
PINNED = {
    "production-consolidated-v13.1": "b50185a545b9a21511a828424ae4be5f69121d56",
    "experimental/v14-loyal-tq1-fwht-20261222": "c7d0fd0872c1371c39f199b3bd2d2afbce19d3b9",
    "experimental/v14-spec-ns-rollback-20261222": "7f5552681f4f78739d57c2b455dbd553e28ccaf1",
}


def test_schema_and_pinned_shas():
    assert LEDGER["id"] == "AMD-UP-0"
    refs = {r["branch"]: r["sha"] for r in LEDGER["source_refs"]}
    for b, s in PINNED.items():
        assert refs[b] == s
    assert len(refs) == 7
    assert all(re.fullmatch(r"[0-9a-f]{40}", s) for s in refs.values())
    md = (D / "CONTRIBUTION_LEDGER.md").read_text()
    assert all(s in md for s in refs.values())


def test_cpu_and_gpu_rows_and_fields():
    c = LEDGER["candidates"]
    assert any(x["device"] == "cpu" and x["target"] == "llama.cpp" for x in c)
    assert any(x["device"] == "gpu" and x["target"] == "llama.cpp" for x in c)
    assert any(x["target"] == "AITER" for x in c)
    for x in c:
        for k in ("license", "provenance", "disposition", "evidence", "source_shas"):
            assert x[k], (x["id"], k)


def test_no_claims_for_unmeasured_hardware():
    unm = set(LEDGER["hardware"]["unmeasured_hardware"])
    assert {"MI300X", "MI350X"} <= unm
    for x in LEDGER["candidates"]:
        assert not (set(x["measured_on_hardware"]) & unm)
        assert set(x["unmeasured_hardware"]) >= {"MI300X", "MI350X"}
    assert "AITER license not reviewed" in " ".join(
        x["license"] for x in LEDGER["candidates"] if x["target"] == "AITER"
    ) or "UNVERIFIED" in LEDGER["candidates"][-1]["license"]
    rev = (D / "PROVENANCE_AND_LICENSE_REVIEW.md").read_text()
    assert "unmeasured locally" in rev and "MIT" in rev and "Apache-2.0" in rev
