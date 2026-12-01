"""Unit tests for HG-9 Step 1 Detect/Repair Split Topology (zero live inference)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.eval.hg9_detect_repair_topology import (
    HG3_PROTECTED_ACTION_CLASSES,
    SCHEMA_VERSION,
    DetectRepairMutationSpace,
    DetectRepairSplitConfig,
    FindingRecord,
    RoleCatalogEntry,
    TopologyValidationError,
    apply_mutation,
    build_step1_summary,
    enumerate_valid_mutations,
    evaluate_cost_latency_tradeoff,
    load_orchestrator_role_catalog,
    plan_repair_consultation,
    strip_detector_rationale,
    sweep_finding_rate,
    validate_config,
)


def _sample_finding(
    finding_id: str = "f-001",
    *,
    severity: str = "high",
    evidence_ref: str = "ev-01",
    evidence_kind: str = "test_result",
    unsupported: bool = False,
    envelope_binding_valid: bool = True,
    detector_justification: str = "Detector secret reasoning: I think it might fail.",
    summary: str = "<think>internal cot</think>\nNull dereference in handler.\nRationale: trust me",
    candidate_slice: str = "def f(x):\n    return x.value\nAuthor justification: looks buggy",
    action_context: str | dict[str, object] | None = None,
    verifier_disagreement: dict[str, object] | None = None,
) -> FindingRecord:
    return FindingRecord(
        finding_id=finding_id,
        decision_id="rev-001",
        subtask_id="sub-001",
        detector_role="worker_general",
        severity=severity,
        summary=summary,
        location="src/handler.py:42",
        criterion_id="C-1",
        evidence_ref=evidence_ref,
        evidence_kind=evidence_kind,
        unsupported=unsupported,
        envelope_binding_valid=envelope_binding_valid,
        envelope_digest="sha256:abc123",
        candidate_slice=candidate_slice,
        detector_justification=detector_justification,
        action_context=action_context,
        verifier_disagreement=verifier_disagreement,
    )


def test_live_orchestrator_role_catalog_loads_and_default_validates() -> None:
    catalog = load_orchestrator_role_catalog()
    for role_id in (
        "worker_general",
        "worker_math",
        "worker_summarize",
        "worker_vision",
        "vision_escalation",
        "toolrunner",
        "frontdoor",
        "coder_escalation",
        "architect_critic",
        "architect_general",
    ):
        assert role_id in catalog

    cfg = DetectRepairSplitConfig()
    validated = validate_config(cfg, catalog)
    assert validated.enabled is False
    assert validated.trigger == "finding_emitted"
    assert validated.strip_detector_justification is True
    assert validated.hg2_hg3_override_invariant is True
    assert validated.tr_detector_role == "verifier"
    assert validated.tr_fixer_role == "worker"


@pytest.mark.parametrize(
    "kwargs, match_text",
    [
        ({"detector_role_pool": ()}, "non-empty"),
        ({"detector_role_pool": ("worker_general", "worker_general")}, "duplicates"),
        ({"detector_role_pool": ("nonexistent_role",)}, "not found"),
        ({"detector_role_pool": ("draft_qwen25",)}, "draft tier D"),
        ({"fixer_role": "nonexistent_fixer"}, "not found"),
        ({"fixer_role": "draft_qwen25"}, "draft tier D"),
        ({"trigger": "confidence_below_threshold"}, "finding_emitted"),
        ({"strip_detector_justification": False}, "strip_detector_justification"),
        ({"hg2_hg3_override_invariant": False}, "hg2_hg3_override_invariant"),
        ({"min_finding_severity": "info"}, "min_finding_severity"),
        ({"max_findings_per_consult": 0}, "max_findings_per_consult"),
        ({"max_findings_per_consult": 17}, "max_findings_per_consult"),
        ({"max_findings_per_consult": True}, "max_findings_per_consult"),
        ({"tr_detector_role": "thinker"}, "TR role axis"),
        ({"tr_fixer_role": "verifier"}, "TR role axis"),
        (
            {"detector_role_pool": ("architect_general",), "fixer_role": "architect_general"},
            "cannot contain fixer_role",
        ),
        (
            {"detector_role_pool": ("architect_general",), "fixer_role": "worker_general"},
            "strictly cheaper",
        ),
        (
            {"detector_role_pool": ("coder_escalation",), "fixer_role": "worker_general"},
            "strictly cheaper",
        ),
        (
            {"detector_role_pool": ("architect_critic",), "fixer_role": "coder_escalation"},
            "shares serving process/host",
        ),
        (
            {"detector_role_pool": ("vision_escalation",), "fixer_role": "worker_vision"},
            "shares serving process/host",
        ),
    ],
)
def test_fail_closed_validation_rejects_invalid_configs(
    kwargs: dict[str, object], match_text: str
) -> None:
    catalog = load_orchestrator_role_catalog()
    base = DetectRepairSplitConfig()
    bad_dict = base.to_dict()
    bad_dict.update(kwargs)
    bad_cfg = DetectRepairSplitConfig.from_dict(bad_dict)
    with pytest.raises(TopologyValidationError, match=match_text):
        validate_config(bad_cfg, catalog)


def test_deprecated_role_rejected_fail_closed() -> None:
    catalog = {
        "old_worker": RoleCatalogEntry(
            role_id="old_worker",
            tier="C",
            model_name="old",
            size_gb=10.0,
            optimized_tps=40.0,
            baseline_tps=20.0,
            alias_of=None,
            host_group="h1",
            deprecated=True,
            escalates_to="architect_general",
            relative_cost_weight=1.0,
        ),
        "architect_general": RoleCatalogEntry(
            role_id="architect_general",
            tier="A",
            model_name="arch",
            size_gb=87.25,
            optimized_tps=43.0,
            baseline_tps=27.0,
            alias_of=None,
            host_group="h2",
            deprecated=False,
            escalates_to=None,
            relative_cost_weight=4.0,
        ),
    }
    cfg = DetectRepairSplitConfig(
        detector_role_pool=("old_worker",),
        fixer_role="architect_general",
    )
    with pytest.raises(TopologyValidationError, match="deprecated"):
        validate_config(cfg, catalog)


@pytest.mark.parametrize("protected_class", sorted(HG3_PROTECTED_ACTION_CLASSES))
def test_hg3_protected_actions_cannot_be_suppressed_even_when_disabled(
    protected_class: str,
) -> None:
    catalog = load_orchestrator_role_catalog()
    cfg = DetectRepairSplitConfig(enabled=False, min_finding_severity="critical")
    plan = plan_repair_consultation(
        cfg,
        findings=[],
        action_context={"action_type": protected_class},
        role_catalog=catalog,
    )
    assert plan.consult_triggered is True
    assert plan.hg3_mandatory_escalation is True
    assert plan.tr44_short_circuited is False
    assert plan.trigger_reason == "PROTECTED_ACTION_GATE"
    assert protected_class in plan.protected_action_classes
    assert plan.override_surface["escalated"] is True
    assert plan.override_surface["protected_action_class"] is not None


def test_hg2_conclusive_disagreement_escalates_while_inconclusive_does_not() -> None:
    catalog = load_orchestrator_role_catalog()
    cfg = DetectRepairSplitConfig(enabled=False)

    conclusive_plan = plan_repair_consultation(
        cfg,
        findings=[],
        verifier_disagreement={
            "conclusive": True,
            "reviewer_decision": "approve",
            "outcome": "fail",
        },
        role_catalog=catalog,
    )
    assert conclusive_plan.consult_triggered is True
    assert conclusive_plan.hg2_mandatory_escalation is True
    assert conclusive_plan.trigger_reason == "VERIFIER_DISAGREEMENT_CONCLUSIVE"
    assert conclusive_plan.override_surface["escalated"] is True

    inconclusive_plan = plan_repair_consultation(
        cfg,
        findings=[],
        verifier_disagreement={
            "conclusive": False,
            "reviewer_decision": "approve",
            "outcome": "inconclusive",
        },
        role_catalog=catalog,
    )
    assert inconclusive_plan.consult_triggered is False
    assert inconclusive_plan.hg2_mandatory_escalation is False
    assert inconclusive_plan.trigger_reason == "disabled_incumbent_route"


def test_tr44_short_circuit_and_grounding_filter() -> None:
    catalog = load_orchestrator_role_catalog()
    cfg = DetectRepairSplitConfig(enabled=True, min_finding_severity="high")

    # Empty findings -> TR-4.4 Verifier ACCEPT short-circuit
    empty_plan = plan_repair_consultation(cfg, findings=[], role_catalog=catalog)
    assert empty_plan.consult_triggered is False
    assert empty_plan.tr44_short_circuited is True
    assert empty_plan.tr_handoff == "verifier->accept_short_circuit"
    assert empty_plan.trigger_reason == "tr44_verifier_accept_short_circuit"

    # Low severity, unsupported, wrong evidence kind, stale binding -> TR-4.4 short-circuit
    filtered_out = [
        _sample_finding("f-low", severity="medium"),
        _sample_finding("f-unsup", severity="critical", unsupported=True),
        _sample_finding("f-kind", severity="critical", evidence_kind="prose_note"),
        _sample_finding("f-stale", severity="critical", envelope_binding_valid=False),
        _sample_finding("f-noref", severity="critical", evidence_ref=""),
    ]
    filtered_plan = plan_repair_consultation(cfg, findings=filtered_out, role_catalog=catalog)
    assert filtered_plan.consult_triggered is False
    assert filtered_plan.tr44_short_circuited is True
    assert set(filtered_plan.dropped_finding_ids) == {
        "f-low",
        "f-unsup",
        "f-kind",
        "f-stale",
        "f-noref",
    }


def test_finding_emitted_consultation_strips_justification_and_caps_findings() -> None:
    catalog = load_orchestrator_role_catalog()
    cfg = DetectRepairSplitConfig(
        enabled=True,
        min_finding_severity="medium",
        max_findings_per_consult=2,
    )
    findings = [
        _sample_finding("f-03", severity="medium"),
        _sample_finding("f-01", severity="critical"),
        _sample_finding("f-02", severity="high"),
    ]
    plan = plan_repair_consultation(cfg, findings=findings, role_catalog=catalog)

    assert plan.consult_triggered is True
    assert plan.trigger_reason == "finding_emitted"
    assert plan.tr_handoff == "verifier->worker"
    assert plan.fixer_role == "architect_general"
    assert len(plan.selected_findings) == 2
    assert [item["finding_id"] for item in plan.selected_findings] == ["f-01", "f-02"]
    assert plan.dropped_finding_ids == ("f-03",)
    assert plan.stripped_justification_count >= 6

    for pkt in plan.selected_findings:
        assert "detector_justification" not in pkt
        assert "<think>" not in pkt["summary"]
        assert "Rationale:" not in pkt["summary"]
        assert "Author justification:" not in pkt["candidate_slice"]
        assert "Null dereference in handler." in pkt["summary"]

    assert set(plan.override_surface.keys()) == {
        "escalated",
        "override_requested",
        "override_applied",
        "override_refused_reason",
        "trigger_reason",
        "from_role",
        "to_role",
        "approval_boundary",
        "protected_action_class",
        "request_id",
    }
    assert plan.override_surface["trigger_reason"] == "finding_emitted"
    assert plan.override_surface["approval_boundary"] == (
        "recommend_fix_only_no_patch_write_authority"
    )

    cleaned, count = strip_detector_rationale(
        "<think>hidden</think>\nReal bug line\n## Detector Justification: skip me"
    )
    assert cleaned == "Real bug line"
    assert count == 2


def test_autopilot_mutation_enumeration_and_roundtrip() -> None:
    catalog = load_orchestrator_role_catalog()
    base = DetectRepairSplitConfig()
    space = DetectRepairMutationSpace()
    mutations = enumerate_valid_mutations(base, space, catalog)

    assert len(mutations) > 5
    for m in mutations:
        applied = apply_mutation(base, m, catalog)
        reloaded = DetectRepairSplitConfig.from_dict(applied.to_dict())
        assert validate_config(reloaded, catalog) == applied
        assert applied.to_dict() == m["config_dict"]

    # Mutating to fixer=coder_escalation works, and subsequent enumeration must exclude
    # architect_critic / frontdoor? frontdoor (1.1 < 2.0) is valid, architect_critic is not in pool.
    coder_cfg = apply_mutation(
        base, {"param": "fixer_role", "new_value": "coder_escalation"}, catalog
    )
    assert coder_cfg.fixer_role == "coder_escalation"

    # Attempting to mutate strip_detector_justification=False must fail closed
    with pytest.raises(TopologyValidationError, match="strip_detector_justification"):
        apply_mutation(
            base,
            {"param": "strip_detector_justification", "new_value": False},
            catalog,
        )

    # Attempting unknown mutation field must fail closed
    with pytest.raises(TopologyValidationError, match="Unknown mutation field"):
        apply_mutation(base, {"nonexistent_knob": 123}, catalog)


def test_offline_cost_breakeven_sweep_is_deterministic_and_non_inference() -> None:
    catalog = load_orchestrator_role_catalog()
    cfg = DetectRepairSplitConfig()
    rates = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 0.9, 1.0)

    sweep_rd12 = sweep_finding_rate(
        cfg, rates=rates, regime="uncontended_rd12", role_catalog=catalog
    )
    assert len(sweep_rd12) == len(rates)
    assert all(item.live_inference_executed is False for item in sweep_rd12)
    assert all(
        item.provenance == "offline_analytical_model_from_lb1_and_registry"
        for item in sweep_rd12
    )

    r_star_wall = sweep_rd12[0].break_even_finding_rate_wall
    r_star_tok = sweep_rd12[0].break_even_finding_rate_tokens
    assert 0.0 < r_star_wall < 1.0
    assert 0.0 < r_star_tok < 1.0

    # Strictly monotone in finding_rate
    split_walls = [item.split_expected_wall_ms for item in sweep_rd12]
    assert split_walls == sorted(split_walls)

    # Below break-even split wins; above break-even monolithic wins
    below = evaluate_cost_latency_tradeoff(
        cfg,
        finding_rate=max(0.0, r_star_wall - 0.1),
        regime="uncontended_rd12",
        role_catalog=catalog,
    )
    above = evaluate_cost_latency_tradeoff(
        cfg,
        finding_rate=min(1.0, r_star_wall + 0.1),
        regime="uncontended_rd12",
        role_catalog=catalog,
    )
    assert below.cost_better_than_monolithic is True
    assert above.cost_better_than_monolithic is False

    # Contended CPU region-lock regime shows large speedup at low finding rates
    contended_low = evaluate_cost_latency_tradeoff(
        cfg, finding_rate=0.10, regime="contended_live_region_lock", role_catalog=catalog
    )
    assert contended_low.cost_better_than_monolithic is True
    assert contended_low.wall_speedup_ratio > 5.0


def test_step1_summary_contains_no_tmp_paths(tmp_path: Path) -> None:
    summary = build_step1_summary()
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["live_inference_executed"] is False
    assert summary["autopilot_mutation_count"] > 0

    serialized = json.dumps(summary, indent=2)
    assert "/tmp/" not in serialized

    out_path = tmp_path / "summary.json"
    out_path.write_text(serialized, encoding="utf-8")
    assert json.loads(out_path.read_text(encoding="utf-8"))["schema_version"] == SCHEMA_VERSION
