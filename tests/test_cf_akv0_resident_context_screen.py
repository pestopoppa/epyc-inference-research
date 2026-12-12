"""Unit tests for CF-AKV-0 zero-inference resident-context tool-result share screen."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = RESEARCH_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import cf_akv0_resident_context_screen as mod  # noqa: E402


def _make_turn(
    idx: int,
    *,
    user_tok: int = 0,
    asst_tok: int = 0,
    call_tok: int = 0,
    result_tok: int = 0,
    reported_prompt_tokens: int | None = None,
    reported_output_tokens: int | None = None,
) -> mod.TurnRecord:
    return mod.TurnRecord(
        turn_idx=idx,
        user_prompt_chars=user_tok * 4,
        assistant_reasoning_chars=asst_tok * 4,
        tool_call_chars=call_tok * 4,
        tool_result_chars=result_tok * 4,
        reported_prompt_tokens=reported_prompt_tokens,
        reported_output_tokens=reported_output_tokens,
    )


def test_multiturn_staleness_attribution_and_token_turns() -> None:
    # 4 turns:
    # sys=100; t0..t3 each have user=10, asst=10, call=10, result=100 (except t3 result=0)
    # At t=0: resident = sys(100) + u0(10) = 110, stale=0
    # At t=1: resident = sys(100) + u(20) + a(10) + c(10) + fresh(r0=100) = 240, stale=0
    # At t=2: resident = sys(100) + u(30) + a(20) + c(20) + fresh(r0+r1=200) = 370, stale=0
    # At t=3 (final):
    #   sys=100, user=40, asst=30, call=30
    #   r2 (age=0) -> fresh, r1 (age=1) -> fresh, r0 (age=2 >= stale_age=2) -> stale!
    #   fresh=200, stale=100, total=500
    ep = mod.Episode(
        episode_id="ep_4turn",
        cohort="orchestrator_native",
        source_kind="normalized_json",
        source_path_logical="unit_test",
        system_prefix_chars=100 * 4,
        turns=[
            _make_turn(0, user_tok=10, asst_tok=10, call_tok=10, result_tok=100),
            _make_turn(1, user_tok=10, asst_tok=10, call_tok=10, result_tok=100),
            _make_turn(2, user_tok=10, asst_tok=10, call_tok=10, result_tok=100),
            _make_turn(3, user_tok=10, asst_tok=10, call_tok=10, result_tok=0),
        ],
    )
    m = mod.analyze_episode(ep, stale_age=2, min_turns=4, min_final_tokens=400)
    assert m.turns == 4
    assert m.is_long_loop is True
    assert m.final_blocks_est_tokens == {
        "system_prefix": 100,
        "user_prompt": 40,
        "assistant_reasoning": 30,
        "tool_call": 30,
        "fresh_tool_result": 200,
        "stale_tool_result": 100,
    }
    assert m.final_observed_resident_tokens == 500
    assert m.stale_tool_result_share == pytest.approx(100 / 500)
    assert m.total_resident_token_turns == 110 + 240 + 370 + 500
    assert m.stale_tool_token_turns == 100
    assert m.token_turns_stale_share == pytest.approx(100 / 1220)


def test_stale_age_parameter_variations_and_validation() -> None:
    ep = mod.Episode(
        episode_id="ep_age",
        cohort="orchestrator_native",
        source_kind="normalized_json",
        source_path_logical="unit_test",
        system_prefix_chars=0,
        turns=[
            _make_turn(0, user_tok=10, result_tok=100),
            _make_turn(1, result_tok=100),
            _make_turn(2, result_tok=100),
            _make_turn(3, result_tok=0),
        ],
    )
    m_age1 = mod.analyze_episode(ep, stale_age=1)
    assert m_age1.final_blocks_est_tokens["fresh_tool_result"] == 100
    assert m_age1.final_blocks_est_tokens["stale_tool_result"] == 200

    m_age2 = mod.analyze_episode(ep, stale_age=2)
    assert m_age2.final_blocks_est_tokens["fresh_tool_result"] == 200
    assert m_age2.final_blocks_est_tokens["stale_tool_result"] == 100

    m_age3 = mod.analyze_episode(ep, stale_age=3)
    assert m_age3.final_blocks_est_tokens["fresh_tool_result"] == 300
    assert m_age3.final_blocks_est_tokens["stale_tool_result"] == 0

    with pytest.raises(ValueError, match="stale_age"):
        mod.analyze_episode(ep, stale_age=0)


def test_empty_and_malformed_trace_handling(tmp_path: Path) -> None:
    empty_ep = mod.Episode(
        episode_id="empty",
        cohort="orchestrator_native",
        source_kind="normalized_json",
        source_path_logical="unit_test",
        turns=[],
    )
    m_empty = mod.analyze_episode(empty_ep)
    assert m_empty.turns == 0
    assert m_empty.stale_tool_result_share == 0.0
    assert m_empty.decode_steps == 0

    cc_lines = [
        "{bad json",
        "",
        json.dumps({"type": "system", "subtype": "compact_boundary"}),
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "hello world"},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "id": "m1",
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "abcd" * 5}],
                    "usage": {
                        "input_tokens": 10,
                        "cache_creation_input_tokens": 20,
                        "cache_read_input_tokens": 30,
                        "output_tokens": 5,
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "id": "m1",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu1",
                            "name": "Read",
                            "input": {"file_path": "a.py"},
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "cache_creation_input_tokens": 20,
                        "cache_read_input_tokens": 30,
                        "output_tokens": 5,
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu1", "content": "x" * 400}
                    ],
                },
            }
        ),
    ]
    eps, meta = mod.parse_claude_code_lines(cc_lines, source_path=str(tmp_path / "cc.jsonl"))
    assert meta["bad_lines"] == 1
    assert len(eps) == 1
    assert len(eps[0].turns) == 1  # m1 deduplicated across two lines
    assert eps[0].turns[0].reported_prompt_tokens == 60
    assert eps[0].turns[0].tool_result_chars == 400


def test_codex_compaction_and_token_count_binding() -> None:
    lines = [
        "{not-json",
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "developer", "content": "sys" * 40},
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "user", "content": "task" * 10},
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "custom_tool_call", "name": "bash", "input": "ls"},
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "custom_tool_call_output", "output": "z" * 400},
            }
        ),
        json.dumps(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {"last_token_usage": {"input_tokens": 500, "output_tokens": 20}},
                },
            }
        ),
        json.dumps(
            {
                "type": "compacted",
                "payload": {
                    "message": "summary",
                    "replacement_history": [
                        {"type": "message", "role": "developer", "content": "d" * 80}
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "assistant", "content": "done"},
            }
        ),
    ]
    eps, meta = mod.parse_codex_lines(lines, source_path="codex/rollout.jsonl")
    assert meta["bad_lines"] == 1
    assert len(eps) == 2
    assert eps[0].turns[0].reported_prompt_tokens == 500
    assert eps[0].turns[0].tool_result_chars == 400
    assert eps[1].system_prefix_chars == len("summary") + 80


def test_orchestrator_trajectory_gap_vs_repl_tool_log() -> None:
    # Case 1: Dryrun/legacy trajectory without repl_tool_use/repl_tool_result -> unobservable
    dryrun_lines = [
        json.dumps(
            {
                "schema": "epyc.orchestrator.trajectory_event.v1",
                "event": "turn",
                "turn": 1,
                "prompt_chars": 9000,
                "prompt_tokens": 2200,
                "tool_output_chars": 500,
            }
        ),
        json.dumps(
            {
                "schema": "epyc.orchestrator.trajectory_event.v1",
                "event": "final",
                "turns": 1,
            }
        ),
    ]
    eps_dry, meta_dry = mod.parse_orchestrator_trajectory_lines(
        dryrun_lines, source_path="dryrun/trial.trajectory.jsonl"
    )
    assert eps_dry == []
    assert meta_dry["has_repl_tool_logs"] is False
    assert meta_dry["tool_output_chars_total"] == 500

    # Case 2: Instrumented trajectory with repl_tool_use/repl_tool_result -> observable Episode
    inst_lines = []
    for t in range(8):
        inst_lines.append(
            json.dumps(
                {
                    "event": "turn",
                    "turn": t,
                    "prompt_chars": 4000,
                    "prompt_tokens": 50000 if t >= 5 else 20000,
                    "completion_tokens": 50,
                }
            )
        )
        inst_lines.append(
            json.dumps(
                {
                    "event": "repl_tool_use",
                    "turn": t,
                    "message": {
                        "content": [
                            {"type": "text", "text": "think" * 20},
                            {
                                "type": "tool_use",
                                "id": f"c{t}",
                                "name": "Read",
                                "input": {"file_path": "f.py"},
                            },
                        ]
                    },
                }
            )
        )
        if t < 7:
            inst_lines.append(
                json.dumps(
                    {
                        "event": "repl_tool_result",
                        "turn": t,
                        "message": {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": f"c{t}",
                                    "content": "r" * 20000,
                                }
                            ]
                        },
                    }
                )
            )
    eps_inst, meta_inst = mod.parse_orchestrator_trajectory_lines(
        inst_lines, source_path="live/task.trajectory.jsonl"
    )
    assert meta_inst["has_repl_tool_logs"] is True
    assert len(eps_inst) == 1
    m = mod.analyze_episode(eps_inst[0])
    assert m.is_long_loop is True
    assert m.decode_steps_ge_threshold == 3
    assert m.stale_tool_result_share > 0.40


def test_cohort_separation_and_gate_readout(tmp_path: Path) -> None:
    # Build an auxiliary Codex transcript that triggers >= 40% stale & >= 20% >48K
    aux_dir = tmp_path / "codex"
    aux_dir.mkdir()
    aux_file = aux_dir / "rollout.jsonl"
    rows = [
        {
            "type": "response_item",
            "payload": {"type": "message", "role": "developer", "content": "sys" * 100},
        }
    ]
    for t in range(10):
        rows.append(
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "bash",
                    "input": f"cmd_{t}",
                },
            }
        )
        if t < 9:
            rows.append(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call_output",
                        "output": "x" * 28000,
                    },
                }
            )
        rows.append(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "last_token_usage": {
                            "input_tokens": 55000 if t >= 6 else 20000,
                            "output_tokens": 100,
                        }
                    },
                },
            }
        )
    aux_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Empty orchestrator directories -> zero observable orchestrator loops
    orch_root = tmp_path / "orch"
    res_root = tmp_path / "research"
    ws_root = tmp_path / "ws"
    for d in (orch_root, res_root, ws_root):
        d.mkdir()

    out_json = tmp_path / "out" / "screen.json"
    out_md = tmp_path / "out" / "screen.md"
    rc = mod.main(
        [
            "--orchestrator-root",
            str(orch_root),
            "--research-root",
            str(res_root),
            "--workspace-root",
            str(ws_root),
            "--tap-path",
            str(tmp_path / "missing_tap.jsonl"),
            "--dryrun-trajectory-root",
            str(tmp_path / "missing_dryrun"),
            "--no-cc",
            "--codex-glob",
            str(aux_file),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--format",
            "both",
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    # Strict cohort separation: auxiliary GO signal NEVER promotes orchestrator_gate!
    assert report["gate_readout"]["orchestrator_gate"]["status"] == "INSUFFICIENT_ORCHESTRATOR_DATA"
    assert report["gate_readout"]["auxiliary_agent_readout"]["conflated_with_orchestrator"] is False
    codex_readout = report["gate_readout"]["auxiliary_agent_readout"]["by_source_kind"]["codex"]
    assert codex_readout["signal"] == "GO"
    assert codex_readout["long_loop_count"] == 1
    assert mod.check_hygiene(report) == []
    md_text = out_md.read_text(encoding="utf-8")
    assert "INSUFFICIENT_ORCHESTRATOR_DATA" in md_text
    assert "codex" in md_text


def test_orchestrator_gate_go_and_drop_branches() -> None:
    go_summary = mod.summarize_metrics(
        [
            mod.analyze_episode(
                mod.Episode(
                    episode_id="orch_go",
                    cohort="orchestrator_native",
                    source_kind="orchestrator_trajectory",
                    source_path_logical="live/go.trajectory.jsonl",
                    system_prefix_chars=400,
                    turns=[
                        _make_turn(
                            i,
                            user_tok=10,
                            asst_tok=10,
                            call_tok=10,
                            result_tok=5000 if i < 7 else 0,
                            reported_prompt_tokens=50000 if i >= 5 else 20000,
                        )
                        for i in range(8)
                    ],
                )
            )
        ]
    )
    gate_go = mod.evaluate_cf_akv0_gate(
        orchestrator_summary=go_summary,
        auxiliary_by_kind={},
        auxiliary_pooled_summary=mod.summarize_metrics([]),
    )
    assert gate_go["orchestrator_gate"]["status"] == "GO"

    drop_summary = mod.summarize_metrics(
        [
            mod.analyze_episode(
                mod.Episode(
                    episode_id="orch_drop",
                    cohort="orchestrator_native",
                    source_kind="orchestrator_trajectory",
                    source_path_logical="live/drop.trajectory.jsonl",
                    system_prefix_chars=40000 * 4,
                    turns=[
                        _make_turn(
                            i,
                            user_tok=100,
                            asst_tok=100,
                            call_tok=100,
                            result_tok=200 if i < 7 else 0,
                            reported_prompt_tokens=50000,
                        )
                        for i in range(8)
                    ],
                )
            )
        ]
    )
    gate_drop = mod.evaluate_cf_akv0_gate(
        orchestrator_summary=drop_summary,
        auxiliary_by_kind={},
        auxiliary_pooled_summary=mod.summarize_metrics([]),
    )
    assert gate_drop["orchestrator_gate"]["status"] == "DROP"


def test_hygiene_checker_rejects_violations() -> None:
    dirty = {
        "path": "/t" + "mp/bad",
        "num": int("123456" + "789012"),
        "tag": "[" + "belief: cc]",
        "flt": 0.1234567,
    }
    violations = mod.check_hygiene(dirty)
    assert "standalone_/tmp/_path_present" in violations
    assert "long_12_to_19_digit_token_present" in violations
    assert "belief_tag_present" in violations
    assert "float_exceeds_6_decimals" in violations


def _bench():
    import importlib.util

    path = RESEARCH_ROOT / "scripts" / "benchmark" / "cf_akv0_resident_context_screen.py"
    spec = importlib.util.spec_from_file_location("cf_akv0_replay_bench", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_replay_verdict_fail_closed():
    b = _bench()
    good = {"long_loops": 30, "old_tool_share_median": 0.5, "gt48k_step_share": 0.3}
    assert b.verdict(good, False) == "BLOCKED_INSUFFICIENT_ORCHESTRATOR_TRACES"
    assert b.verdict({**good, "long_loops": 5}, True) == "BLOCKED_INSUFFICIENT_ORCHESTRATOR_TRACES"
    assert b.verdict(good, True) == "ESCALATE_KV_DROP_PROBE"
    assert b.verdict({**good, "gt48k_step_share": 0.1}, True) == "DROP_NO_ESCALATION"
