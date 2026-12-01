"""Tests for EV-28 `instruction_precision` ordering audit and canonical verifier checks."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import answer_scoring as scoring  # noqa: E402
import ev28_instruction_precision_order_audit as ev28  # noqa: E402


def _force_surface_fallback() -> None:
    scoring._SPACY_NLP = None
    scoring._SPACY_TRIED = True


_TOY_LEMMA_MAP = {
    "heating": "heat",
    "titrated": "titrate",
    "titrating": "titrate",
    "running": "run",
    "runs": "run",
    "tests": "test",
}


def _toy_lemmatizer(text: str) -> list[str]:
    return [
        _TOY_LEMMA_MAP.get(tok, re.sub(r"(ing|ed|s)$", "", tok))
        for tok in re.findall(r"[a-z0-9]+", text.lower())
    ]


@pytest.mark.parametrize(
    "prompt",
    [
        'Include the words "alpha", "beta", and "gamma" in that order.',
        "Mention photosynthesis, respiration, and fermentation in the following order.",
        "List 5 European countries in alphabetical order, one per line.",
        "Describe three space missions in chronological order.",
        "First explain TCP handshakes, then compare them to QUIC.",
        'The word "orbit" must appear before "discovery" in your response.',
        "Write a summary of calibration followed by validation.",
        "The first paragraph must introduce inputs and the second paragraph must cover outputs.",
        (
            "Respond in EXACTLY this format:\n"
            "ERROR_TYPE: <type>\n"
            "ROOT_CAUSE: <sentence>\n"
            "FIX: <sentence>"
        ),
        "Each word must start with the last letter of the previous word.",
    ],
)
def test_classifier_positive_ordering_controls(prompt: str) -> None:
    res = ev28.classify_ordering_constraint(prompt, {})
    assert res["specifies_order"] is True
    assert res["constraint_category"] == "explicit_order"
    assert len(res["matched_order_rules"]) >= 1


@pytest.mark.parametrize(
    ("prompt", "cfg", "expected_category", "expected_tag"),
    [
        (
            "Write exactly 5 words describing the ocean.",
            {"verifier": "word_count_range", "min_val": 5, "max_val": 5},
            "word_count",
            None,
        ),
        (
            'Write a paragraph about space exploration. You must include the words '
            '"astronaut", "orbit", and "discovery". Write at least 30 words.',
            {"verifier": "contains_keyword", "keyword": "astronaut"},
            "multi_keyword_unordered",
            "unordered_multi_keyword_set",
        ),
        (
            "List 5 fruits using a numbered list (1. Apple, 2. Banana, etc.)",
            {"verifier": "numbered_list"},
            "list_format_numbered_unordered",
            "numbered_list_marker_only",
        ),
        (
            'Respond with a valid JSON object containing exactly three keys: '
            '"name", "age", and "city".',
            {"verifier": "json_valid"},
            "json_schema_unordered_keys",
            "unordered_json_object_keys",
        ),
        (
            'Start your response with the word "Certainly" and explain what ML is.',
            {"verifier": "starts_with", "text": "Certainly"},
            "boundary_anchor_starts_with",
            "single_boundary_anchor",
        ),
        (
            'Explain the CAP theorem. End with the exact phrase '
            '"consistency, availability, partition tolerance."',
            {
                "verifier": "ends_with",
                "text": "consistency, availability, partition tolerance.",
            },
            "boundary_anchor_exact_phrase_suffix",
            "exact_phrase_suffix_anchor",
        ),
        (
            "Describe the water cycle in exactly 4 sentences.",
            {"verifier": "sentence_count_min", "threshold": 4},
            "sentence_structure",
            "natural_process_topic_no_order_prompt",
        ),
    ],
)
def test_classifier_negative_non_ordering_controls(
    prompt: str,
    cfg: dict[str, object],
    expected_category: str,
    expected_tag: str | None,
) -> None:
    res = ev28.classify_ordering_constraint(prompt, cfg)
    assert res["specifies_order"] is False
    assert res["matched_order_rules"] == []
    assert res["constraint_category"] == expected_category
    assert res["borderline_sensitivity_tag"] == expected_tag


def test_canonical_43_item_debug_suite_audit_closes_under_threshold() -> None:
    audit = ev28.audit_debug_instruction_precision_suite()
    assert audit["total_items"] == 43
    assert audit["tier_breakdown"] == {"tier_1": 13, "tier_2": 17, "tier_3": 13}
    assert len({row["id"] for row in audit["items"]}) == 43
    assert sum(audit["verifier_breakdown"].values()) == 43
    assert len(audit["verifier_breakdown"]) == 15

    # EV-28 primary branch count: 0 < 5 -> close cleanly.
    assert audit["order_specifying_count"] == 0
    assert audit["order_specifying_ids"] == []
    assert audit["order_specifying_rate"] == 0.0
    assert audit["branch_taken"] == "closed_under_threshold"

    # Sensitivity upper bounds stay strictly below 5 even under generous readings.
    bounds = audit["sensitivity_upper_bounds"]
    assert bounds["exact_phrase_suffix_only"]["count"] == 1
    assert bounds["exact_phrase_suffix_only"]["ids"] == ["ifeval_fmt_008"]
    assert bounds["exact_phrase_suffix_only"]["exceeds_threshold"] is False

    assert bounds["all_boundary_anchors_starts_ends_with"]["count"] == 4
    assert bounds["all_boundary_anchors_starts_ends_with"]["ids"] == [
        "ifeval_se_001",
        "ifeval_se_002",
        "ifeval_fmt_007",
        "ifeval_fmt_008",
    ]
    assert bounds["all_boundary_anchors_starts_ends_with"]["exceeds_threshold"] is False

    for row in audit["items"]:
        assert row["rationale"]
        assert row["scoring_method"] == "programmatic"
        assert row["verifier"]


def test_branch_threshold_boundary_synthetic(tmp_path: Path) -> None:
    for n_ordered, expected_branch in [
        (4, "closed_under_threshold"),
        (5, "implement_sequence_verifier"),
    ]:
        questions = []
        for i in range(n_ordered):
            questions.append(
                {
                    "id": f"ord_{i}",
                    "tier": 2,
                    "prompt": f'Include "alpha" and "beta" in that order ({i}).',
                    "scoring_method": "programmatic",
                    "scoring_config": {"verifier": "contains_keyword", "keyword": "alpha"},
                }
            )
        for i in range(10 - n_ordered):
            questions.append(
                {
                    "id": f"plain_{i}",
                    "tier": 1,
                    "prompt": "Write exactly 5 words describing a river.",
                    "scoring_method": "programmatic",
                    "scoring_config": {
                        "verifier": "word_count_range",
                        "min_val": 5,
                        "max_val": 5,
                    },
                }
            )
        suite_file = tmp_path / f"suite_{n_ordered}.yaml"
        suite_file.write_text(
            yaml.safe_dump({"suite": "instruction_precision", "version": "1.0", "questions": questions}),
            encoding="utf-8",
        )
        # Bypass relative_to(REPO_ROOT) by testing classify + threshold directly.
        data = yaml.safe_load(suite_file.read_text(encoding="utf-8"))
        count = sum(
            1
            for q in data["questions"]
            if ev28.classify_ordering_constraint(q["prompt"], q["scoring_config"])[
                "specifies_order"
            ]
        )
        branch = (
            "implement_sequence_verifier"
            if count >= ev28.ORDER_THRESHOLD
            else "closed_under_threshold"
        )
        assert count == n_ordered
        assert branch == expected_branch


def test_canonical_ordered_subsequence_and_lemmatization_fragility() -> None:
    """Pin canonical ID-7 verifier behavior + spaCy-lemmatization fragility class."""
    _force_surface_fallback()

    # Exact in-order pass.
    ok = scoring.score_ordered_subsequence(
        "First acid, then heat, then titrate.", ["acid", "heat", "titrate"]
    )
    assert ok["all_in_order"] is True
    assert ok["coverage"] == 1.0
    assert ok["coverage_in_order"] == 1.0
    assert ok["lemmatized"] is False

    # Out-of-order divergence: order-blind coverage stays 1.0 while ordered metrics drop.
    ooo = scoring.score_ordered_subsequence(
        "Titrate after heat and acid.", ["acid", "heat", "titrate"]
    )
    assert ooo["coverage"] == 1.0
    assert ooo["all_in_order"] is False
    assert ooo["coverage_in_order"] < 1.0

    # Duplicate concepts require repeated occurrences.
    assert scoring.score_ordered_subsequence("x y x", ["x", "x"])["all_in_order"] is True
    assert scoring.score_ordered_subsequence("x y", ["x", "x"])["all_in_order"] is False

    # Early out-of-order mention never shadows a later in-order occurrence.
    assert (
        scoring.score_ordered_subsequence("z then a then z", ["a", "z"])["all_in_order"]
        is True
    )

    # Empty concept list refused (fail closed).
    with pytest.raises(ValueError):
        scoring.score_ordered_subsequence("any text", [])

    # Lemmatization / morphology fragility: inflected verbs miss conservatively
    # under surface-form fallback (lemmatized=False), recover with a lemmatizer
    # (lemmatized=True), and still fail if out of order under lemmatization.
    inflected_in_order = "We started heating the mixture and then titrated the solution."
    surface_res = scoring.score_ordered_subsequence(
        inflected_in_order, ["heat", "titrate"]
    )
    assert surface_res["lemmatized"] is False
    assert surface_res["all_in_order"] is False
    assert surface_res["missing"] == ["heat", "titrate"]

    lemma_res = scoring.score_ordered_subsequence(
        inflected_in_order, ["heat", "titrate"], lemmatizer=_toy_lemmatizer
    )
    assert lemma_res["lemmatized"] is True
    assert lemma_res["all_in_order"] is True

    inflected_out_of_order = "We titrated before heating."
    lemma_ooo = scoring.score_ordered_subsequence(
        inflected_out_of_order, ["heat", "titrate"], lemmatizer=_toy_lemmatizer
    )
    assert lemma_ooo["lemmatized"] is True
    assert lemma_ooo["coverage"] == 1.0
    assert lemma_ooo["all_in_order"] is False


def test_secondary_suites_and_stored_runs_inventory() -> None:
    secondary = ev28.cross_check_secondary_suites()
    assert secondary["v1_rubric_suite"]["total_items"] == 11
    assert secondary["v1_rubric_suite"]["exceeds_threshold"] is False
    assert secondary["question_pool_ifeval"]["total_items"] == 541
    assert secondary["question_pool_ifeval"]["order_or_sequence_instruction_types"] == []

    audit = ev28.audit_debug_instruction_precision_suite()
    debug_ids = {row["id"] for row in audit["items"]}
    stored = ev28.inventory_stored_debug_runs(
        debug_ids=debug_ids,
        order_specifying_ids=set(audit["order_specifying_ids"]),
    )
    assert stored["covers_all_43_debug_items"] is True
    assert stored["unique_debug_ids_covered_json"] == 43
    assert stored["unique_debug_ids_covered_jsonl"] == 43
    assert stored["total_item_arm_predictions_in_json"] == 86
    assert stored["affected_items_under_branch"] == 0
    for arm_metrics in stored["arm_baseline_and_rescore_deltas"].values():
        assert arm_metrics["rescore_delta_passed"] == 0
        assert arm_metrics["rescore_delta_pp"] == 0.0


def test_receipt_generation_and_hygiene_guards() -> None:
    receipt = ev28.build_ev28_receipt()
    assert receipt["status"] == "CLOSED_FEWER_THAN_FIVE_ORDER_ITEMS"
    assert receipt["gpu_or_cpu_inference_executed"] is False
    assert receipt["cites_paper_4bit_vs_api_leaderboard_as_quant_evidence"] is False
    assert receipt["canonical_ordered_subsequence_verifier"]["has_score_ordered_subsequence"] is True
    assert receipt["canonical_ordered_subsequence_verifier"]["modified_by_ev28"] is False
    assert ev28.validate_receipt_hygiene(receipt) == []

    # Hygiene guard mutations must fail loudly.
    bad_tmp = json.loads(json.dumps(receipt))
    bad_tmp["bad_path"] = "/tmp/leak.json"
    assert any("/tmp/" in err for err in ev28.validate_receipt_hygiene(bad_tmp))

    bad_digits = json.loads(json.dumps(receipt))
    bad_digits["bad_id"] = "1234567" + "8901234"
    assert any("12-19" in err for err in ev28.validate_receipt_hygiene(bad_digits))

    bad_float = json.loads(json.dumps(receipt))
    bad_float["bad_float"] = 0.123456789123
    assert any("decimals" in err for err in ev28.validate_receipt_hygiene(bad_float))
