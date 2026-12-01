"""Unit and live-config tests for TB-3 production budget ceiling inventory."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.analysis import tb3_budget_ceiling_inventory as tb3  # noqa: E402


def _write_synthetic_orch(root: Path, *, easy: int | None = None, hard: int | None = None) -> None:
    (root / "src" / "config").mkdir(parents=True)
    (root / "src" / "api" / "models").mkdir(parents=True)
    (root / "src" / "api" / "routes" / "chat_pipeline").mkdir(parents=True)
    (root / "src" / "backends").mkdir(parents=True)
    (root / "orchestration").mkdir(parents=True)

    (root / "src" / "config" / "models.py").write_text(
        f"""
class ChatPipelineConfig:
    try_cheap_first_max_tokens: int = 1024
    reasoning_budget_easy: int | None = {easy!r}
    reasoning_budget_hard: int | None = {hard!r}
    generation_max_tokens_easy: int | None = None
    generation_max_tokens_hard: int | None = None
""",
        encoding="utf-8",
    )
    (root / "src" / "config" / "__init__.py").write_text(
        """
class ChatPipelineSettings:
    reasoning_budget_easy: int | None = PydanticField(default=None, ge=0, le=32000)
    reasoning_budget_hard: int | None = PydanticField(default=None, ge=0, le=32000)
    generation_max_tokens_easy: int | None = PydanticField(default=None, ge=1, le=32768)
    generation_max_tokens_hard: int | None = PydanticField(default=None, ge=1, le=32768)
""",
        encoding="utf-8",
    )
    (root / "src" / "api" / "models" / "requests.py").write_text(
        """
class ChatRequest:
    thinking_budget: int = Field(default=0, ge=0, le=32000)
""",
        encoding="utf-8",
    )
    (root / "src" / "api" / "routes" / "chat_pipeline" / "routing_decision.py").write_text(
        "DEFAULT_ROUTING_DECODE_RESERVE_TOKENS = 4096\n",
        encoding="utf-8",
    )
    (root / "src" / "backends" / "repl_thinking_budget.py").write_text(
        'DEFAULT_ANSWER_FLOOR_TOKENS = 256\nANSWER_FLOOR_ENV = "ORCHESTRATOR_THINKING_ANSWER_FLOOR_TOKENS"\n',
        encoding="utf-8",
    )
    (root / "src" / "features.py").write_text(
        """
FeatureSpec("repl_thinking_budget", False, False, "REPL_THINKING_BUDGET")
FeatureSpec("thinking_budget_headroom", False, False, "THINKING_BUDGET_HEADROOM")
""",
        encoding="utf-8",
    )
    (root / "orchestration" / "model_registry.yaml").write_text(
        """
runtime_defaults:
  context_length: 8192
  server_defaults:
    context_length: 65536
  context_limits:
    default: 65536
server_mode:
  frontdoor:
    serving_shape:
      n_ctx: 262144
    chat_template_kwargs:
      enable_thinking: false
    shared_with: [worker_general]
  worker:
    alias_of: frontdoor
roles:
  frontdoor:
    tier: A
    model:
      name: TestFrontdoor
      architecture: qwen35moe
      quant: Q8_0
      ctx_max: 262144
      disable_thinking: true
      reasoning: auto
      max_tokens_multiplier: 4
    generation_defaults:
      n_tokens: -1
  architect_general:
    tier: A
    model:
      name: TestArchitect
      architecture: qwen4exp
      quant: UD-IQ4_XS
      ctx_max: 262144
    generation_defaults:
      n_tokens: 2048
  worker_general:
    tier: C
    model:
      name: TestWorker
      architecture: qwen35moe
      quant: Q8_0
      max_tokens_multiplier: 4
    generation_defaults:
      n_tokens: -1
""",
        encoding="utf-8",
    )


def test_synthetic_inventory_awaiting_and_below_knee_detection(tmp_path: Path) -> None:
    orch = tmp_path / "orch"
    _write_synthetic_orch(orch, easy=2048, hard=12000)

    # Without knees -> all AWAITING_TB1_KNEE
    inv_no_knees = tb3.build_tb3_inventory(
        orch_root=orch,
        cap04_summary_path=None,
        tb7_mining_path=None,
    )
    assert inv_no_knees["summary"]["total_roles_inventoried"] == 4
    assert inv_no_knees["summary"]["verdicts"] == {tb3.AWAITING_TB1_KNEE: 4}
    assert inv_no_knees["global_config_defaults"]["reasoning_budget_easy"]["default"] == 2048
    assert inv_no_knees["global_config_defaults"]["reasoning_budget_hard"]["default"] == 12000

    # With measured knees -> frontdoor below easy ceiling (2048 < 8192), architect_general below n_tokens (2048 < 8192)
    knees_path = tmp_path / "knees.json"
    knees_path.write_text(
        json.dumps(
            {
                "frontdoor": {"knee_tokens": 8192, "suite": "olympiadbench_hard", "valid": True},
                "architect_general": {"knee_tokens": 8192, "suite": "olympiadbench_hard", "valid": True},
                "worker_general": {"knee_tokens": 1024, "suite": "math", "valid": True},
            }
        ),
        encoding="utf-8",
    )
    inv_with_knees = tb3.build_tb3_inventory(
        orch_root=orch,
        tb1_knees_path=knees_path,
        cap04_summary_path=None,
        tb7_mining_path=None,
    )
    by_role = {r["role"]: r for r in inv_with_knees["roles"]}
    assert by_role["frontdoor"]["ceiling_audit_verdict"] == tb3.BELOW_KNEE_VERDICT
    assert any("reasoning_budget_easy=2048 < knee=8192" in n for n in by_role["frontdoor"]["ceiling_gap_notes"])
    assert by_role["architect_general"]["ceiling_audit_verdict"] == tb3.BELOW_KNEE_VERDICT
    assert any("generation_defaults.n_tokens=2048 < knee=8192" in n for n in by_role["architect_general"]["ceiling_gap_notes"])
    assert by_role["worker_general"]["ceiling_audit_verdict"] == tb3.OK_ABOVE_KNEE_VERDICT
    assert by_role["worker"]["ceiling_audit_verdict"] == tb3.AWAITING_TB1_KNEE


def test_cap04_invalid_nested_prefix_does_not_promote_knee(tmp_path: Path) -> None:
    orch = tmp_path / "orch"
    _write_synthetic_orch(orch)
    cap04 = tmp_path / "cap04_summary.json"
    cap04.write_text(
        json.dumps(
            {
                "at": "2026-11-02T23:52:19Z",
                "nested_derivation_valid": False,
                "_nested_check": {"n": 4, "ok": 0},
                "TB": {
                    "frontdoor": {
                        "_items": 20,
                        "_knee": 8192,
                        "suite@32768": {
                            "n": 20,
                            "acc_overall": 0.5,
                            "acc_finished": 0.5,
                            "trunc_rate": 0.0,
                            "n_truncated": 0,
                            "mean_tokens": 2385.55,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    inv = tb3.build_tb3_inventory(orch_root=orch, cap04_summary_path=cap04, tb7_mining_path=None)
    by_role = {r["role"]: r for r in inv["roles"]}
    assert by_role["frontdoor"]["tb1_knee"]["status"] == tb3.AWAITING_TB1_KNEE
    assert by_role["frontdoor"]["tb1_knee"]["knee_tokens"] is None
    obs = by_role["frontdoor"]["tb1_knee"]["cap04_pilot_observation"]
    assert obs["tb1_knee_admissible"] is False
    assert obs["raw_pilot_knee_discarded"] == 8192


def test_cli_output_and_hygiene(tmp_path: Path) -> None:
    orch = tmp_path / "orch"
    _write_synthetic_orch(orch)
    out = tmp_path / "tb3_out.json"
    rc = tb3.main(
        [
            "--orch-root",
            str(orch),
            "--cap04-summary",
            str(tmp_path / "missing.json"),
            "--tb7-mining",
            str(tmp_path / "missing_tb7.json"),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    raw = out.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["schema"] == "epyc.tb3_budget_ceiling_inventory.v1"
    assert not re.search(r"\b[0-9]{12,19}\b", raw)
    assert "[belief:" not in raw and "[no-belief:" not in raw


def test_live_epyc_orchestrator_inventory_read_only() -> None:
    live_orch = Path("/workspace/repos/epyc-orchestrator")
    if not (live_orch / "orchestration" / "model_registry.yaml").is_file():
        pytest.skip("live epyc-orchestrator repo not present")

    inv = tb3.build_tb3_inventory(orch_root=live_orch)
    g = inv["global_config_defaults"]
    assert g["reasoning_budget_easy"]["default"] is None
    assert g["reasoning_budget_hard"]["default"] is None
    assert g["reasoning_budget_easy"]["le"] == 32000
    assert g["thinking_budget_tokens"]["request_thinking_budget_default"] == 0
    assert g["thinking_budget_tokens"]["effective_wire_default"] is None
    assert g["thinking_budget_tokens"]["repl_thinking_budget_flag_default"] is False
    assert g["default_routing_decode_reserve_tokens"] == 4096

    by_role = {r["role"]: r for r in inv["roles"]}
    for required_role in (
        "frontdoor",
        "coder_escalation",
        "ingest_long_context",
        "architect_general",
        "architect_critic",
        "worker_general",
        "worker_math",
        "worker_vision",
        "vision_escalation",
        "worker_summarize",
        "toolrunner",
        "worker",
    ):
        assert required_role in by_role
        assert by_role[required_role]["ceiling_audit_verdict"] == tb3.AWAITING_TB1_KNEE

    assert by_role["frontdoor"]["max_tokens_multiplier"] == 4
    assert by_role["architect_critic"]["max_tokens_multiplier"] == 4
    assert by_role["architect_general"]["max_tokens_multiplier"] is None
    assert by_role["worker_vision"]["max_tokens_multiplier"] is None
    assert inv["summary"]["roles_with_max_tokens_multiplier_count"] == 8
