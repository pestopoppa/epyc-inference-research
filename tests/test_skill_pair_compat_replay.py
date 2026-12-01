"""Unit tests for SKILL-PAIR-COMPAT-REPLAY offline pair-compatibility replay & audit."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

_RESEARCH_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARK_DIR = _RESEARCH_ROOT / "scripts" / "benchmark"
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

import skill_pair_compat_replay as R  # noqa: E402


def _base_contract(models: list[str] | None = None, ceiling: dict | None = None) -> dict:
    return {
        "model": {"pinned_models": models or ["qwen3.8-27b-q8"]},
        "executor": {"name": "test-pair-executor", "schema": R.SCHEMA_VERSION},
        "evidence": {"source": "unit-test-fixture", "sha256": "0" * 64},
        "cost_ceiling": ceiling or dict(R.DEFAULT_COST_CEILING),
    }


def _make_pair(
    pair_id: str,
    task_id: str,
    *,
    model: str = "qwen3.8-27b-q8",
    modality: str = R.MODALITY_TEXT_SKILL,
    split: str = "heldout",
    r_a: float = 1.0,
    r_b: float = 1.0,
    r_ab: float = 0.5,
    r_ba: float = 0.0,
    r_2ab: float = 1.0,
    r_2ba: float = 0.0,
    r_ps: float = 0.0,
    r_cm_ab: float | None = None,
    single_tokens: tuple[int, int] = (500, 200),
    two_call_tokens: tuple[int, int] = (540, 220),
    single_ms: float = 400.0,
    two_call_ms: float = 450.0,
    stale: bool = False,
    invalid: bool = False,
    abstained: bool = False,
    timed_out: bool = False,
    tool_calls: int = 1,
    tool_failures: int = 0,
    interm_ok: bool | None = True,
) -> dict:
    arms = {
        R.ARM_COMPONENT_A: [
            R._make_trial(f"{pair_id}:a:0", r_a, stale=stale, modality=modality),
            R._make_trial(f"{pair_id}:a:1", r_a, stale=stale, modality=modality),
        ],
        R.ARM_COMPONENT_B: [
            R._make_trial(
                f"{pair_id}:b:0",
                r_b,
                tool_calls=tool_calls,
                tool_failures=tool_failures,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:b:1",
                r_b,
                tool_calls=tool_calls,
                tool_failures=tool_failures,
                modality=modality,
            ),
        ],
        R.ARM_COMBINED_AB: [
            R._make_trial(
                f"{pair_id}:ab:0",
                r_ab,
                step_a=r_a,
                step_b=r_ab,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                invalid=invalid,
                abstained=abstained,
                timed_out=timed_out,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:ab:1",
                r_ab,
                step_a=r_a,
                step_b=r_ab,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                invalid=invalid,
                abstained=abstained,
                timed_out=timed_out,
                modality=modality,
            ),
        ],
        R.ARM_COMBINED_BA: [
            R._make_trial(
                f"{pair_id}:ba:0",
                r_ba,
                step_a=r_ba,
                step_b=r_b,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:ba:1",
                r_ba,
                step_a=r_ba,
                step_b=r_b,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                modality=modality,
            ),
        ],
        R.ARM_TWO_CALL_AB: [
            R._make_trial(
                f"{pair_id}:2ab:0",
                r_2ab,
                step_a=r_a,
                step_b=r_2ab,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=2,
                wall_ms=two_call_ms,
                intermediate_parsed_ok=interm_ok,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:2ab:1",
                r_2ab,
                step_a=r_a,
                step_b=r_2ab,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=2,
                wall_ms=two_call_ms,
                intermediate_parsed_ok=interm_ok,
                modality=modality,
            ),
        ],
        R.ARM_TWO_CALL_BA: [
            R._make_trial(
                f"{pair_id}:2ba:0",
                r_2ba,
                step_a=r_2ba,
                step_b=r_b,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=2,
                wall_ms=two_call_ms,
                intermediate_parsed_ok=interm_ok,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:2ba:1",
                r_2ba,
                step_a=r_2ba,
                step_b=r_b,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=2,
                wall_ms=two_call_ms,
                intermediate_parsed_ok=interm_ok,
                modality=modality,
            ),
        ],
        R.ARM_PARTNER_SHUFFLED: [
            R._make_trial(
                f"{pair_id}:ps:0",
                r_ps,
                step_a=r_a,
                step_b=r_ps,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:ps:1",
                r_ps,
                step_a=r_a,
                step_b=r_ps,
                prompt_tokens=single_tokens[0],
                completion_tokens=single_tokens[1],
                wall_ms=single_ms,
                modality=modality,
            ),
        ],
    }
    if r_cm_ab is not None:
        arms[R.ARM_COST_MATCHED_SINGLE_AB] = [
            R._make_trial(
                f"{pair_id}:cm1:0",
                r_cm_ab,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=1,
                wall_ms=two_call_ms,
                modality=modality,
            ),
            R._make_trial(
                f"{pair_id}:cm1:1",
                r_cm_ab,
                prompt_tokens=two_call_tokens[0],
                completion_tokens=two_call_tokens[1],
                model_calls=1,
                wall_ms=two_call_ms,
                modality=modality,
            ),
        ]

    return {
        "pair_id": pair_id,
        "model": model,
        "executor": "test-pair-executor",
        "suite": "unit_test_suite",
        "task_id": task_id,
        "skill_a": "skill_alpha",
        "skill_b": "skill_beta",
        "skill_modality": modality,
        "split": split,
        "order_sensitive": True,
        "arms": arms,
    }


def test_frozen_contract_validation_and_tmp_guard():
    c = R.build_frozen_contract(
        model={"id": "qwen3.8-27b-q8"},
        executor={"id": "replay-v1"},
        evidence={"file": "repo:a.json", "sha256": "a" * 64},
    )
    assert len(c["contract_sha256"]) == 64

    with pytest.raises(R.FrozenConfigError):
        R.build_frozen_contract(model={}, executor={"id": "x"}, evidence={"e": "1"})

    with pytest.raises(R.FrozenConfigError):
        R.build_frozen_contract(
            model={"id": "m"},
            executor={"id": "e"},
            evidence={"f": "1"},
            cost_ceiling={"max_total_tokens_per_task": 0},
        )

    with pytest.raises(ValueError, match="/tmp/"):
        R.build_frozen_contract(
            model={"id": "m"},
            executor={"id": "e"},
            evidence={"bad": "/mnt/raid0/llm/tmp/leak.json"},
        )


def test_strict_soft_prefix_vs_text_skill_separation_fails_closed():
    soft_pair = _make_pair("p_soft", "t_soft", modality=R.MODALITY_SOFT_PREFIX)
    text_pair = _make_pair("p_text", "t_text", modality=R.MODALITY_TEXT_SKILL)

    # 1. Missing modality fails closed
    missing_mod = dict(text_pair)
    missing_mod.pop("skill_modality")
    with pytest.raises(R.ModalityMixError):
        R.assert_modality_purity([missing_mod])

    # 2. Unknown modality fails closed
    bad_mod = dict(text_pair)
    bad_mod["skill_modality"] = "hybrid_prefix_text"
    with pytest.raises(R.ModalityMixError):
        R.assert_modality_purity([bad_mod])

    # 3. Mixed trial inside a single pair fails closed
    mixed_trial = json.loads(json.dumps(text_pair))
    mixed_trial["arms"][R.ARM_TWO_CALL_AB][0]["skill_modality"] = R.MODALITY_SOFT_PREFIX
    with pytest.raises(R.ModalityMixError):
        R.replay_pair_records([mixed_trial], frozen_contract=_base_contract(), n_permutations=20, n_bootstrap=20)

    # 4. Direct bucket purity enforcement rejects wrong modality
    with pytest.raises(R.ModalityMixError):
        R.evaluate_modality_bucket(
            [soft_pair],
            modality=R.MODALITY_TEXT_SKILL,
            cost_ceiling=R.DEFAULT_COST_CEILING,
            n_permutations=20,
            n_bootstrap=20,
        )

    # 5. Soft-prefix strong gain NEVER opens text_skill admission, even when replayed alongside null text_skill
    soft_batch = [
        _make_pair(
            f"sp_{i}",
            f"st_{i}",
            model="qwen-0.5b-soft",
            modality=R.MODALITY_SOFT_PREFIX,
            r_ab=0.0,
            r_ba=0.0,
            r_2ab=1.0,
            r_2ba=1.0,
            r_ps=0.0,
            r_cm_ab=0.0,
        )
        for i in range(12)
    ]
    text_null_batch = [
        _make_pair(
            f"tx_{i}",
            f"tt_{i}",
            model="qwen3.8-27b-q8",
            modality=R.MODALITY_TEXT_SKILL,
            r_ab=0.5,
            r_ba=0.5,
            r_2ab=0.5,
            r_2ba=0.5,
            r_ps=0.5,
        )
        for i in range(12)
    ]
    res = R.replay_pair_records(
        soft_batch + text_null_batch,
        frozen_contract=_base_contract(["qwen3.8-27b-q8", "qwen-0.5b-soft"]),
        n_permutations=99,
        n_bootstrap=100,
        seed=42,
    )
    assert res["modality_separation"]["text_skill_records"] == 12
    assert res["modality_separation"]["soft_prefix_records"] == 12
    assert res["modality_outcomes"][R.MODALITY_SOFT_PREFIX]["cannot_authorize_text_skill_admission"] is True
    assert res["admission_policy"]["recommendation"] == R.VERDICT_KEEP_CLOSED
    assert res["admission_policy"]["evaluated_modality"] == R.MODALITY_TEXT_SKILL


def test_split_leakage_and_schema_errors_fail_closed():
    train_p = _make_pair("p_leak", "t_shared", split="train")
    held_p = _make_pair("p_other", "t_shared", split="heldout")
    with pytest.raises(R.SplitLeakageError, match="task_ids overlap"):
        R.replay_pair_records([train_p, held_p], frozen_contract=_base_contract(), n_permutations=20, n_bootstrap=20)

    # Duplicate trial_id fails closed
    p1 = _make_pair("p1", "t1")
    p2 = _make_pair("p2", "t2")
    p2["arms"][R.ARM_COMPONENT_A][0]["trial_id"] = p1["arms"][R.ARM_COMPONENT_A][0]["trial_id"]
    with pytest.raises(R.PairSchemaError, match="duplicate trial_id"):
        R.replay_pair_records([p1, p2], frozen_contract=_base_contract(), n_permutations=20, n_bootstrap=20)

    # Unrecognized arm fails closed
    bad_arm = _make_pair("p3", "t3")
    bad_arm["arms"]["unknown_arm"] = [R._make_trial("u0", 1.0)]
    with pytest.raises(R.PairSchemaError, match="unrecognized arm"):
        R.replay_pair_records([bad_arm], frozen_contract=_base_contract(), n_permutations=20, n_bootstrap=20)


def test_order_reversal_partner_shuffle_and_cost_matched_reopen_subset():
    pairs = []
    for i in range(12):
        # Model 1: AB works in two-call (91.7%), BA collapses (8.3%), beats cost-matched single-call (50%) and partner-shuffled (8.3%)
        pairs.append(
            _make_pair(
                f"m1_{i:02d}",
                f"task_{i:02d}",
                model="qwen3.8-27b-q8",
                r_a=1.0,
                r_b=1.0,
                r_ab=1.0 if i < 6 else 0.0,
                r_ba=1.0 if i == 0 else 0.0,
                r_2ab=1.0 if i < 11 else 0.0,
                r_2ba=1.0 if i == 0 else 0.0,
                r_ps=1.0 if i == 0 else 0.0,
                r_cm_ab=1.0 if i < 6 else 0.0,
                single_tokens=(500, 200),
                two_call_tokens=(540, 220),
                single_ms=400.0,
                two_call_ms=460.0,
            )
        )
        # Model 2: No improvement over partner-shuffled -> must NOT be in surviving_subsets
        pairs.append(
            _make_pair(
                f"m2_{i:02d}",
                f"task_{i:02d}",
                model="gemma4-26b-q4",
                r_a=1.0,
                r_b=1.0,
                r_ab=1.0 if i < 4 else 0.0,
                r_ba=1.0 if i < 4 else 0.0,
                r_2ab=1.0 if i < 4 else 0.0,
                r_2ba=1.0 if i < 4 else 0.0,
                r_ps=1.0 if i < 4 else 0.0,
            )
        )

    res = R.replay_pair_records(
        pairs,
        frozen_contract=_base_contract(["qwen3.8-27b-q8", "gemma4-26b-q4"]),
        n_permutations=199,
        n_bootstrap=200,
        seed=2026,
    )
    assert res["admission_policy"]["recommendation"] == R.VERDICT_REOPEN_SUBSET
    survivors = res["admission_policy"]["surviving_subsets"]
    assert len(survivors) == 1
    assert survivors[0]["model"] == "qwen3.8-27b-q8"
    assert R.ARM_TWO_CALL_AB in survivors[0]["surviving_arms"]
    assert survivors[0]["version_by_ordered_pair_required"] is True

    m1 = res["modality_outcomes"][R.MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    assert m1["complete_6arm_pairs"] == 12
    assert m1["complete_7arm_pairs"] == 12
    assert m1["order_effects"]["single_call_ab_vs_ba"]["order_reversal_detected"] is True
    assert m1["order_effects"]["two_call_ab_vs_ba"]["order_reversal_detected"] is True
    assert m1["order_effects"]["two_call_ab_vs_ba"]["contrast"]["delta_pp"] > 70.0
    assert m1["two_call_vs_single_call"]["order_ab"]["survives_cost_matched_control"] is True
    assert m1["two_call_vs_single_call"]["order_ab"]["unmatched_compute_confound"] is False
    assert (
        m1["partner_shuffled_controls"]["cross_pair_partner_permutation_null"][R.ARM_TWO_CALL_AB][
            "one_sided_ge_p_value"
        ]
        < 0.05
    )

    m2 = res["modality_outcomes"][R.MODALITY_TEXT_SKILL]["by_model"]["gemma4-26b-q4"]
    assert m2["admission_gate"]["eligible"] is False
    assert "FAILED_SHUFFLED_PARTNER_NULL" in m2["admission_gate"]["blocking_reasons"]


def test_unmatched_compute_confound_and_ceiling_breach_block_reopen():
    # Two-call beats baseline single-call (91.7% vs 25%), but uses 2.2x tokens and ties cost-matched single-call!
    pairs = [
        _make_pair(
            f"cm_{i:02d}",
            f"ct_{i:02d}",
            r_ab=1.0 if i < 3 else 0.0,
            r_ba=1.0 if i < 3 else 0.0,
            r_2ab=1.0 if i < 11 else 0.0,
            r_2ba=1.0 if i < 11 else 0.0,
            r_ps=1.0 if i < 3 else 0.0,
            r_cm_ab=1.0 if i < 11 else 0.0,
            single_tokens=(400, 100),
            two_call_tokens=(800, 300),
            single_ms=300.0,
            two_call_ms=600.0,
        )
        for i in range(12)
    ]
    res = R.replay_pair_records(
        pairs, frozen_contract=_base_contract(), n_permutations=149, n_bootstrap=150, seed=7
    )
    assert res["admission_policy"]["recommendation"] == R.VERDICT_KEEP_CLOSED
    m = res["modality_outcomes"][R.MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    order_ab = m["two_call_vs_single_call"]["order_ab"]
    assert order_ab["raw_two_call_vs_single_call"]["delta_pp"] > 60.0
    assert order_ab["unmatched_compute_confound"] is True
    assert order_ab["within_cost_ceiling"] is False
    assert order_ab["survives_cost_matched_control"] is False
    assert order_ab["status"] == "FAILED_UNMATCHED_COMPUTE_CONFOUND"


def test_denominator_accounting_stale_invalid_abstained_and_ceiling():
    # Invalid, abstained, and timed_out trials must count as 0.0 in denominator and block reopening
    pairs = []
    for i in range(10):
        pairs.append(
            _make_pair(
                f"den_{i:02d}",
                f"dt_{i:02d}",
                r_ab=1.0,  # raw reward 1.0, but invalid/abstained must zero it out!
                r_2ab=1.0,
                r_ps=0.0,
                stale=(i < 2),
                invalid=(i < 5),
                abstained=(i >= 5),
                tool_calls=2,
                tool_failures=1 if i < 4 else 0,
                interm_ok=(i != 0),
                single_tokens=(5000, 4000),  # 9000 > 8192 ceiling!
            )
        )
    res = R.replay_pair_records(
        pairs, frozen_contract=_base_contract(), n_permutations=49, n_bootstrap=50, seed=11
    )
    m = res["modality_outcomes"][R.MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    # Because every combined_ab trial is invalid or abstained, effective pass_rate MUST be 0.0
    assert m["arms"][R.ARM_COMBINED_AB]["pass_rate"] == pytest.approx(0.0)
    da = m["denominator_audit"]
    assert da["stale_skill_trials"] == 4
    assert da["tool_failures"] == 8
    assert da["invalid_completions"] == 10
    assert da["abstentions"] == 10
    assert da["intermediate_parse_failures"] == 4
    assert da["cost_ceiling_breaches"] > 0

    reasons = set(m["admission_gate"]["blocking_reasons"])
    assert "EXCESS_STALE_SKILLS" in reasons
    assert "EXCESS_INVALID_OR_ABSTAINED" in reasons
    assert "COST_CEILING_EXCEEDED" in reasons
    assert res["admission_policy"]["recommendation"] == R.VERDICT_KEEP_CLOSED


def test_deterministic_replay_and_verified_fixture_suite():
    pairs = [_make_pair(f"d_{i}", f"dt_{i}", r_2ab=1.0 if i < 8 else 0.0) for i in range(10)]
    r1 = R.replay_pair_records(
        pairs, frozen_contract=_base_contract(), n_permutations=49, n_bootstrap=50, seed=123
    )
    r2 = R.replay_pair_records(
        pairs, frozen_contract=_base_contract(), n_permutations=49, n_bootstrap=50, seed=123
    )
    assert r1 == r2

    suite = R.run_verified_fixture_suite(n_permutations=99, n_bootstrap=100, seed=R.DEFAULT_SEED)
    assert suite["all_checks_passed"] is True
    assert suite["scenarios_passed"] == 5
    assert suite["scenarios_total"] == 5


def test_real_campaign_report_and_artifact_hygiene():
    report = R.build_campaign_report(n_permutations=49, n_bootstrap=50, seed=R.DEFAULT_SEED)
    assert report["gpu_or_cpu_inference_executed"] is False
    assert report["admission_policy_recommendation"]["verdict"] == R.VERDICT_KEEP_CLOSED
    assert report["admission_policy_recommendation"]["soft_prefix_isolated_from_decision"] is True
    assert report["verified_fixture_suite"]["all_checks_passed"] is True

    gap = report["real_disk_audit"]["gap_summary"]
    assert gap["real_complete_6arm_heldout_pairs_on_disk"] == 0
    assert gap["real_complete_7arm_heldout_pairs_on_disk"] == 0
    assert gap["epyc_local_live_skillbank_count"] == 0
    assert gap["epyc_local_stale_pre_purge_skills"] == 57
    assert gap["epyc_skill_transfer_single_arm_rows"] == 36
    assert gap["epyc_skill_transfer_invalid_missing_answer_tag"] == 36

    if R.DEFAULT_AUDIT_ROOT.is_dir():
        sb = report["real_disk_audit"]["skillsbench_multi_skill_snapshot"]
        assert sb["present"] is True
        assert sb["observational_uplift_by_skill_multiplicity"]["single_1skill"]["paired_cells"] == 409
        assert sb["observational_uplift_by_skill_multiplicity"]["exact_pair_2skill"]["paired_cells"] == 382
        assert sb["observational_uplift_by_skill_multiplicity"]["multi_3plus_skill"]["paired_cells"] == 630
        assert sb["arm_gap_on_exact_2skill_cells"]["complete_6arm_pairs"] == 0
        assert sb["arm_gap_on_exact_2skill_cells"]["complete_7arm_pairs"] == 0

    artifact_path = _RESEARCH_ROOT / "data/c26-campaign-20261130/SKILL-PAIR-COMPAT-REPLAY.json"
    if artifact_path.is_file():
        text = artifact_path.read_text(encoding="utf-8")
        assert "/tmp/" not in text
        # Verify no raw 12-19 digit integer literals (outside decimal floats) for pii_precommit cleanliness
        for line in text.splitlines():
            if re.search(r"\.[0-9]{12,}", line):
                continue
            assert not re.search(r"\b[0-9]{12,19}\b", line), f"long digit run in JSON: {line}"
        disk = json.loads(text)
        assert disk["admission_policy_recommendation"]["verdict"] == R.VERDICT_KEEP_CLOSED
        assert disk["verified_fixture_suite"]["all_checks_passed"] is True
        assert disk["soft_prefix_reference_isolated"]["cannot_authorize_text_skill_admission"] is True
