import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import NormalDist

import pytest

AUDITS = Path(__file__).resolve().parents[2] / "data" / "noninf-audits-20261224"
P3 = "P3_BULK_CAMPAIGN_DISPOSITION"
OOLONG = "TOC_CMP_8_OOLONG_EVALUATION"

ENTRY_LINES = {
    "DS-E1": 18,
    "A7": 364,
    "XMAS": 464,
    "hermes": 848,
    "kbrag": 945,
    "langgraph": 1044,
    "ODLB-W3-01": 551,
    "ODLB-W3-02": 650,
    "ODLB-W3-03": 749,
    "K-ROPE": 118,
}


def read_receipt(name):
    return json.loads((AUDITS / f"{name}.json").read_text(encoding="utf-8"))


def test_p3_dispositions_and_markdown_agree():
    receipt = read_receipt(P3)
    report = (AUDITS / f"{P3}.md").read_text(encoding="utf-8")
    entries = receipt["entries"]
    assert Counter(entry["id"] for entry in entries) == dict.fromkeys(ENTRY_LINES, 1)
    assert len({entry["task_id"] for entry in entries}) == len(ENTRY_LINES)
    counts = Counter(entry["disposition"] for entry in entries)
    assert counts == {"RUNNABLE": 3, "BLOCKED_PRECONDITION": 7}
    assert receipt["summary"] == {
        "RUNNABLE": 3,
        "BLOCKED_PRECONDITION": 7,
        "RETIRED": 0,
        "MISSING": 0,
        "total": len(ENTRY_LINES),
    }

    runnable = set()
    for entry in entries:
        name = entry["id"]
        citation = f"entries/30-bulk-campaign.yaml:{ENTRY_LINES[name]}"
        disposition = entry["disposition"]
        assert entry["entry_citation"] == citation
        assert f"| {name} | `{citation}` | {disposition} |" in report
        if disposition == "RUNNABLE":
            runnable.add(name)
            assert entry["gate_notes"]
            assert all(entry["gate_notes"])
        else:
            assert entry["blockers"]
            assert all(entry["blockers"])
            assert entry["unblock"]
    assert runnable == {"hermes", "kbrag", "langgraph"}


def test_oolong_verdict_covers_adoption_questions():
    receipt = read_receipt(OOLONG)
    report = (AUDITS / f"{OOLONG}.md").read_text(encoding="utf-8")
    assert receipt["verdict"] == "DEFER"
    assert "**DEFER.**" in report
    questions = receipt["questions"]
    assert set(questions) == {
        "source_and_licence",
        "statistical_power",
        "overlap_with_existing_five_suites",
        "missing_native_depth_bridge",
    }
    sources = questions["source_and_licence"]
    assert "MIT" in sources["answer"]
    assert set(sources["data_sources"]) == {"oolongbench/oolong-synth", "oolongbench/oolong-real"}
    for revision in sources["data_sources"].values():
        assert len(revision) == 40
        assert revision in report
    assert len(questions["overlap_with_existing_five_suites"]["existing_suites"]) == 5
    assert "inference_row_publishable: false" in questions["missing_native_depth_bridge"][
        "readiness_status"
    ]
    assert receipt["gates_to_flip_to_GO"]


@pytest.mark.parametrize("gap_pp", [10, 15, 20, 25])
def test_oolong_power_table_matches_clustered_planning_formula(gap_pp):
    power = read_receipt(OOLONG)["questions"]["statistical_power"]
    row = power["n_required"][f"delta_{gap_pp}pp"]
    normal = NormalDist()
    z_sum = normal.inv_cdf(0.975) + normal.inv_cdf(0.8)
    independent = z_sum**2 * 0.25 / (gap_pp / 100) ** 2
    assert row["items_if_rho_0"] == ceil(independent)
    assert row["contexts_if_rho_0.2"] == ceil(independent * (1 + 24 * 0.2) / 25)
    assert row["contexts_if_rho_0.4"] == ceil(independent * (1 + 24 * 0.4) / 25)

    report = (AUDITS / f"{OOLONG}.md").read_text(encoding="utf-8")
    values = " | ".join(str(value) for value in row.values())
    assert f"| {gap_pp} pp | {values} |" in report
