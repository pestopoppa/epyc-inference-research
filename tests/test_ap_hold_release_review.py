"""Tests for scripts/analysis/ap_hold_release_review.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import yaml

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(RESEARCH_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT / "scripts" / "analysis"))

import ap_hold_release_review as review  # noqa: E402


def _make_synthetic_roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal synthetic workspace, orchestrator, and research roots."""
    ws = tmp_path / "ws"
    orch = tmp_path / "orch"
    res = tmp_path / "res"

    (ws / "handoffs" / "active").mkdir(parents=True)
    (ws / "handoffs" / "archived" / "2026-11-pre-reset").mkdir(parents=True)
    (ws / "scripts" / "session").mkdir(parents=True)
    (ws / "scripts" / "operator").mkdir(parents=True)
    (ws / "artifacts" / "analysis" / "stack-ready-kernel-store-paths-20261109").mkdir(
        parents=True
    )

    (ws / "handoffs" / "active" / "holds.yaml").write_text(
        yaml.safe_dump({"holds": []}), encoding="utf-8"
    )
    (ws / "handoffs" / "active" / "autopilot-program.md").write_text(
        "\n".join(
            f"- [x] **{box}** done"
            for box in (*review.RTG02_NEEDS_RUN_BOXES[:-1], "SEQ-3c")
        )
        + "\n",
        encoding="utf-8",
    )
    (ws / "handoffs" / "active" / "routing-program.md").write_text(
        "\n".join(f"- [x] **{box}** done" for box in review.RTG09_BOXES) + "\n",
        encoding="utf-8",
    )
    (ws / "handoffs" / "active" / "knowledge-pipelines.md").write_text(
        "- [x] **PIP02-PADDLE-STACK-ENTRY — done\n", encoding="utf-8"
    )
    (
        ws / "handoffs" / "archived" / "2026-11-pre-reset" / "vidya-belief-substrate-program.md"
    ).write_text("archived\n", encoding="utf-8")
    (ws / "scripts" / "operator" / "ratify_autopilot_relaunch_era_20261109.sh").write_text(
        "#!/bin/bash\n", encoding="utf-8"
    )

    # Orchestrator files
    (orch / "orchestration" / "derived").mkdir(parents=True)
    (orch / "scripts" / "autopilot" / "species").mkdir(parents=True)
    (orch / "src" / "registry").mkdir(parents=True)
    (orch / "tests" / "unit").mkdir(parents=True)

    clean_reg = {
        "server_mode": {
            "frontdoor": {
                "model_role": "frontdoor",
                "acceleration": {"type": "speculative_decoding", "spec_type": "draft-mtp", "draft_max": 4},
            }
        },
        "roles": {
            "frontdoor": {
                "acceleration": {"type": "speculative_decoding", "spec_type": "draft-mtp", "draft_max": 4},
            }
        },
    }
    (orch / "orchestration" / "model_registry.yaml").write_text(
        yaml.safe_dump(clean_reg), encoding="utf-8"
    )
    (orch / "orchestration" / "launch_manifest.yaml").write_text(
        "services: {}\n", encoding="utf-8"
    )
    (orch / "orchestration" / "stack_topology.yaml").write_text(
        "drafter_selection: {}\n", encoding="utf-8"
    )
    (orch / "orchestration" / "derived" / "stack_priors.yaml").write_text(
        yaml.safe_dump({"source_artifacts": {"registry": {"path": "orchestration/model_registry.yaml"}}}),
        encoding="utf-8",
    )
    (orch / "orchestration" / "instrument_eras.yaml").write_text(
        yaml.safe_dump({"eras": [{"id": "E22-autopilot-relaunch-speed", "scope": "autopilot_speed"}]}),
        encoding="utf-8",
    )
    (orch / "orchestration" / "autopilot_baseline.yaml").write_text("quality: 1.5\n", encoding="utf-8")
    (orch / "orchestration" / "autopilot_state.json").write_text(
        json.dumps(
            {
                "in_flight_trial": None,
                "trial_counter": 1506,
                "active_instrument_eras": {"autopilot_speed": "E22-autopilot-relaunch-speed"},
            }
        ),
        encoding="utf-8",
    )
    (orch / "orchestration" / "autopilot_journal_1.jsonl").write_text(
        json.dumps({"trial_id": 1505, "bug_corrupted_by": "autopilot_killed_mid_trial"}) + "\n",
        encoding="utf-8",
    )

    (orch / "scripts" / "autopilot" / "start_authority_daemon.py").write_text(
        'RUNNING_REFUSAL_EXIT = 75\nAUTHORITY_ENV = {\n    "AUTOPILOT_SEQ_VERDICT": "0",\n}\n',
        encoding="utf-8",
    )
    (orch / "scripts" / "autopilot" / "planner_roster.py").write_text(
        'DEFAULT_ROSTER = "default.json"\n', encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "journal_shards.py").write_text(
        "def journal_shards(): pass\ndef resolve_journal_paths(): pass\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "preflight_audit.py").write_text(
        "from scripts.autopilot.journal_shards import journal_shards, resolve_journal_paths\n",
        encoding="utf-8",
    )
    (orch / "scripts" / "autopilot" / "phase_status.py").write_text(
        "from scripts.autopilot.journal_shards import journal_shards\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "restart_readiness_report.py").write_text(
        "from preflight_audit import _load_jsonl\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "seq_readiness_report.py").write_text(
        "from journal_shards import iter_journal_rows\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "archive_authority_report.py").write_text(
        "from preflight_audit import _load_jsonl\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "loop_beliefs_bridge.py").write_text("# c1\n", encoding="utf-8")
    (orch / "scripts" / "autopilot" / "experiment_journal.py").write_text(
        "# LOOP-SAFETY-C2\n"
        + "\n".join(review.W21_RELEASE_ENV_VARS)
        + "\n",
        encoding="utf-8",
    )
    (orch / "tests" / "unit" / "test_loop_safety_c_failclosed.py").write_text(
        "# c3\n", encoding="utf-8"
    )

    all_flags = sorted(
        {flag for item in review.ORCH_TODAY_ITEMS for flag in item["flags"]}
    )
    features_lines = [
        "class FeatureSpec:\n",
        "    def __init__(self, *a, **kw): pass\n",
        "_FEATURE_REGISTRY = [\n",
    ]
    for flag in all_flags:
        features_lines.append(f'    FeatureSpec("{flag}", False, False, "{flag.upper()}", "desc"),\n')
    features_lines.append("]\n")
    (orch / "src" / "features.py").write_text("".join(features_lines), encoding="utf-8")

    # Research files
    (res / "orchestration").mkdir(parents=True)
    (res / "scripts" / "utils").mkdir(parents=True)
    receipt_dir = res / "data" / "c26-campaign-20261130"
    receipt_dir.mkdir(parents=True)
    (res / "orchestration" / "model_registry.yaml").write_text(
        yaml.safe_dump(clean_reg), encoding="utf-8"
    )
    for item in review.ORCH_TODAY_ITEMS:
        (receipt_dir / item["receipt"]).write_text('{"verdict": "PASS"}\n', encoding="utf-8")
    for item in review.RESEARCH_TODAY_ITEMS:
        (receipt_dir / item["receipt"]).write_text('{"verdict": "PASS"}\n', encoding="utf-8")

    return ws, orch, res


def test_receipt_hygiene_rejects_tmp_and_12_19_digit_tokens() -> None:
    review.assert_receipt_hygiene({"ok": True, "sha": "a" * 40, "date": "2026-12-01"})

    with pytest.raises(ValueError, match="/tmp/"):
        review.assert_receipt_hygiene({"bad": "/mnt/raid0/llm/tmp/foo"})

    with pytest.raises(ValueError, match="12-19 digit"):
        review.assert_receipt_hygiene({"bad": "123456" * 2})

    with pytest.raises(ValueError, match="12-19 digit"):
        review.assert_receipt_hygiene({"bad": int("12345" * 3)})


def test_synthetic_preconditions_detect_blockers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, orch, res = _make_synthetic_roots(tmp_path)
    monkeypatch.setattr(review, "_git_is_ancestor", lambda *_a, **_kw: True)
    monkeypatch.setattr(review, "_git_output", lambda *_a, **_kw: "deadbeef")

    report = review.build_review(
        workspace_root=ws,
        orch_root=orch,
        research_root=res,
        run_shell_verifiers=False,
    )
    by_id = {row["id"]: row for row in report["restart_preconditions"]}
    assert by_id["W-11"]["status"] == "PASS"
    assert by_id["W-13"]["status"] == "PASS"
    assert by_id["W-14"]["status"] == "PASS"
    assert by_id["W-15"]["status"] == "PASS"
    assert by_id["ERA-RESEAT"]["status"] == "PASS"
    assert by_id["W-18"]["status"] == "PASS"
    assert by_id["W-19"]["status"] == "PASS"
    assert by_id["W-20"]["status"] == "PASS"
    assert by_id["W-22"]["status"] == "PASS"
    assert by_id["W-12"]["status"] == "BLOCKED_EXTERNAL"
    assert by_id["W-16"]["status"] == "NEEDS_OPERATOR_DECISION"

    # Inject a research registry drafter conflict and in-flight trial to confirm fail-closed detection.
    broken_reg = {
        "server_mode": {
            "toolrunner": {"host": "frontdoor"},
            "frontdoor": {"shared_with": ["toolrunner"], "draft_model": "A.gguf", "acceleration": {"draft_max": 4}},
        },
        "roles": {
            "toolrunner": {"acceleration": {"draft_role": "draft_b", "k": 8}},
        },
    }
    (res / "orchestration" / "model_registry.yaml").write_text(
        yaml.safe_dump(broken_reg), encoding="utf-8"
    )
    (orch / "orchestration" / "autopilot_state.json").write_text(
        json.dumps({"in_flight_trial": {"trial_id": 1506}, "trial_counter": 1506}),
        encoding="utf-8",
    )

    broken_report = review.build_review(
        workspace_root=ws,
        orch_root=orch,
        research_root=res,
        run_shell_verifiers=False,
    )
    broken_by_id = {row["id"]: row for row in broken_report["restart_preconditions"]}
    assert broken_report["draft_sel_2_master_audit"]["research_conflicts_after"] > 0
    assert broken_by_id["W-14"]["status"] == "NEEDS_OPERATOR_DECISION"
    assert broken_by_id["W-22"]["status"] == "BLOCKED_CODE"


def test_live_repos_and_emitted_receipt_are_consistent() -> None:
    report = review.build_review(run_shell_verifiers=False)
    review.assert_receipt_hygiene(report)

    assert report["overall_ready_to_lift_hold"] is False
    assert report["draft_sel_2_master_audit"]["conflicts_before"] == 11
    assert report["draft_sel_2_master_audit"]["research_conflicts_after"] == 0
    assert report["draft_sel_2_master_audit"]["orchestrator_conflicts"] == []
    assert report["draft_sel_2_master_audit"]["remaining_legacy_drafter_servers_in_orchestrator"] == [
        "architect_general",
        "frontdoor",
        "worker",
    ]

    assert report["summary_counts"]["todays_orchestrator_items"]["PASS"] == 17
    assert report["summary_counts"]["todays_research_items"]["PASS"] == 7
    for row in report["restart_preconditions"]:
        assert row["status"] in review.VALID_STATUSES

    receipt_path = review.DEFAULT_OUTPUT_JSON
    assert receipt_path.is_file()
    on_disk = json.loads(receipt_path.read_text(encoding="utf-8"))
    review.assert_receipt_hygiene(on_disk)
    assert on_disk["draft_sel_2_master_audit"]["research_conflicts_after"] == 0
    assert on_disk["summary_counts"]["todays_orchestrator_items"]["PASS"] == 17
    assert on_disk["summary_counts"]["todays_research_items"]["PASS"] == 7
