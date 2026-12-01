"""Serial unit tests for the EV-13 offline review-finding-F1 semantic matcher."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.benchmark.review_f1 import offline_matcher as om
from scripts.benchmark.review_f1 import scorer, semantic_judge

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_GOLDEN = (
    RESEARCH_ROOT / "data" / "review_f1" / "fixtures" / "synthetic_golden_set.json"
)
MANIFEST_PATH = RESEARCH_ROOT / "data" / "review_f1" / "augment_v1_manifest.json"


def _load_synthetic() -> dict:
    return json.loads(SYNTHETIC_GOLDEN.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. Exact bipartite 1-to-1 F1 / precision / recall math
# --------------------------------------------------------------------------- #
def test_bipartite_augmenting_path_prevents_greedy_suboptimality():
    case = {
        "case_id": "repo__pr-1",
        "golden_findings": [
            {"golden_id": "g0", "severity": "high", "comment": "null deref in parse_header()"},
            {"golden_id": "g1", "severity": "medium", "comment": "off-by-one in retry loop"},
        ],
    }
    findings = [
        {"comment": "c0"},
        {"comment": "c1"},
    ]
    # f0 matches g0 (0.95) and g1 (0.70); f1 matches only g0 (0.85).
    # Greedy takes f0->g0 leaving f1 unmatched; optimal 1-to-1 assigns f0->g1, f1->g0.
    weights = [[1000.95, 1000.70], [1000.85, 0.0]]
    pairs = om.hungarian_max_weight_matching(weights)
    assert pairs == [(0, 1), (1, 0)]

    res = om.assign_bipartite(case, findings, edges=[["g0", "g1"], ["g0"]])
    assert res["tp"] == 2
    assert res["fp"] == 0
    assert res["fn"] == 0
    assert res["duplicate_fp"] == 0

    counts = scorer.score_pr(
        case["golden_findings"], findings, edges=[["g0", "g1"], ["g0"]]
    )
    assert counts == scorer.Counts(tp=2, fp=0, fn=0)
    prf = scorer.prf(counts.tp, counts.fp, counts.fn)
    assert prf["precision"] == 1.0
    assert prf["recall"] == 1.0
    assert prf["f1"] == 1.0


def test_bipartite_prevents_one_candidate_double_scoring_two_goldens():
    case = {
        "case_id": "repo__pr-2",
        "golden_findings": [
            {"golden_id": "g0", "severity": "high", "comment": "bug A"},
            {"golden_id": "g1", "severity": "high", "comment": "bug B"},
        ],
    }
    findings = [{"comment": "bundled comment covering bug A and bug B"}]
    res = om.assign_bipartite(case, findings, edges=[["g0", "g1"]])
    assert res["tp"] == 1
    assert res["fp"] == 0
    assert res["fn"] == 1
    prf = scorer.prf(res["tp"], res["fp"], res["fn"])
    assert prf["precision"] == 1.0
    assert prf["recall"] == 0.5
    assert abs(prf["f1"] - (2.0 / 3.0)) < 1e-12


def test_bipartite_prevents_two_candidates_double_scoring_one_golden():
    case = {
        "case_id": "repo__pr-3",
        "golden_findings": [
            {"golden_id": "g0", "severity": "high", "comment": "bug A"},
            {"golden_id": "g_low", "severity": "low", "comment": "style nit"},
        ],
    }
    findings = [
        {"comment": "first report of bug A"},
        {"comment": "duplicate report of bug A"},
        {"comment": "matches low severity only"},
        {"comment": "hallucinated issue"},
    ]
    res = om.assign_bipartite(
        case, findings, edges=[["g0"], ["g0"], ["g_low"], []]
    )
    assert res["tp"] == 1
    assert res["fp"] == 2
    assert res["duplicate_fp"] == 1
    assert res["neutral_low"] == 1
    assert res["fn"] == 0
    prf = scorer.prf(res["tp"], res["fp"], res["fn"])
    assert abs(prf["precision"] - (1.0 / 3.0)) < 1e-12
    assert prf["recall"] == 1.0
    assert abs(prf["f1"] - 0.5) < 1e-12

    # scorer.score_pr with match_fn agrees on TP/FP/FN.
    counts = scorer.score_pr(
        case["golden_findings"],
        findings,
        match_fn=lambda f, g: (
            ("bug A" in f["comment"] and g["golden_id"] == "g0")
            or ("low severity" in f["comment"] and g["golden_id"] == "g_low")
        ),
    )
    assert counts == scorer.Counts(tp=1, fp=2, fn=0)


# --------------------------------------------------------------------------- #
# 2. EV-6 cross-family judge guard (fail-closed)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "reader,judge,expected_status",
    [
        ("Qwen3.8-27B", "Qwen3.8-27B", "identical_model"),
        ("Qwen3.8-27B", "Qwen3.6-35B-A3B-MTP", "same_family"),
        ("Qwen3.8-27B", "ThinkPRM-1.5B", "same_family"),
        ("gemma-4-26B-A4B", "google/gemma-3-12b-it", "same_family"),
        ("Llama-3.3-70B", "Meta-Llama-3.1-8B", "same_family"),
        ("DeepSeek-R1", "deepseek-v3", "same_family"),
        ("mystery-model", "Qwen3.8-27B", "unverified"),
        ("Qwen3.8-27B", "", "unverified"),
    ],
)
def test_ev6_cross_family_refuses_same_or_unverified_family(
    reader: str, judge: str, expected_status: str
):
    decision = om.evaluate_cross_family(reader, judge)
    assert decision.cross_family_ok is False
    assert decision.status == expected_status
    with pytest.raises(om.CrossFamilyGuardError):
        om.assert_cross_family(reader, judge)


@pytest.mark.parametrize(
    "reader,judge",
    [
        ("Qwen3.8-27B", "gemma-4-26B-A4B"),
        ("Qwen3.8-27B", "Llama-3.3-70B-Instruct"),
        ("gemma-4-26B-A4B", "DeepSeek-R1"),
        ("Claude-3.7-Sonnet", "gpt-oss-120b"),
    ],
)
def test_ev6_cross_family_allows_distinct_known_families(reader: str, judge: str):
    decision = om.assert_cross_family(reader, judge)
    assert decision.cross_family_ok is True
    assert decision.judge_distinct_from_reader is True
    assert decision.status == "cross_family"


def test_score_offline_dry_run_refuses_same_family_judge():
    golden = _load_synthetic()
    with pytest.raises(om.CrossFamilyGuardError):
        om.score_offline_dry_run(
            golden,
            [{}],
            reader_model="Qwen3.8-27B",
            reader_quant="Q8_0",
            judge_model="Qwen3.6-35B-A3B-MTP",
            judge_quant="Q8_0",
        )


def test_semantic_judge_cli_refuses_same_family_by_default(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "semantic_judge.py",
            "calibrate",
            "--golden",
            str(SYNTHETIC_GOLDEN),
            "--reader-model",
            "Qwen3.8-27B",
            "--judge-model",
            "Qwen3.6-35B-A3B-MTP",
            "--judge-quant",
            "Q8_0",
        ],
    )
    assert semantic_judge.main() == 2


# --------------------------------------------------------------------------- #
# 3. Judge-swap <= 2 pp (<= 0.02) delta check
# --------------------------------------------------------------------------- #
def test_judge_swap_passes_at_or_below_two_pp():
    # Includes 0.32 - 0.30 where naive float abs(0.32 - 0.30) = 0.020000000000000018.
    for f1_a, f1_b in ((0.50, 0.50), (0.80, 0.78), (0.32, 0.30), (0.35, 0.335)):
        res = om.evaluate_judge_swap(
            "gemma-4-26B-A4B__Q4_K_M",
            f1_a,
            "Llama-3.3-70B__Q4_K_M",
            f1_b,
            fail_closed=True,
        )
        assert res.gate_ok is True
        assert res.delta_pp <= 2.0


def test_judge_swap_rejects_above_two_pp():
    for f1_a, f1_b in ((0.3201, 0.30), (0.3673, 0.3379), (0.85, 0.82)):
        res = om.evaluate_judge_swap(
            "gemma-4-26B-A4B__Q4_K_M",
            f1_a,
            "Llama-3.3-70B__Q4_K_M",
            f1_b,
            fail_closed=False,
        )
        assert res.gate_ok is False
        assert res.delta_pp > 2.0
        with pytest.raises(om.JudgeSwapGateError):
            om.evaluate_judge_swap(
                "gemma-4-26B-A4B__Q4_K_M",
                f1_a,
                "Llama-3.3-70B__Q4_K_M",
                f1_b,
                fail_closed=True,
            )


# --------------------------------------------------------------------------- #
# 4. Deterministic control-set calibration (>= 95%; 100% per control category)
# --------------------------------------------------------------------------- #
def test_deterministic_controls_achieve_100_percent_across_all_categories():
    golden = _load_synthetic()
    cal = om.calibrate_controls(golden["cases"], fail_closed=True)
    assert cal["valid"] is True
    assert cal["overall_pass_rate"] == 1.0
    assert cal["control_bar"] == 0.95
    expected_categories = {
        "positive",
        "negative",
        "wrong_identifier",
        "swapped_polarity",
        "paraphrase",
        "location_blind",
    }
    assert set(cal["by_category"]) == expected_categories
    for cat in expected_categories:
        stats = cal["by_category"][cat]
        assert stats["total"] > 0
        assert stats["pass_rate"] == 1.0, (cat, stats)


def test_hard_negatives_and_location_blind_pair_matching():
    golden_null = {
        "golden_id": "g-null",
        "criterion": "runtime_error",
        "location": {"file": "webhooks/verify.ts", "line_start": 22, "line_end": 23},
        "severity": "medium",
        "comment": "Nullable `payload.body` is dereferenced before the guard clause runs.",
    }
    golden_sig = {
        "golden_id": "g-sig",
        "criterion": "security",
        "location": {"file": "webhooks/verify.ts", "line_start": 40, "line_end": 44},
        "severity": "high",
        "comment": "Signature comparison uses == instead of a constant-time compare; timing side-channel.",
    }

    # Location-blind paraphrase matches cleanly
    m_para = om.score_finding_pair(
        {
            "criterion": "unspecified",
            "location": None,
            "comment": "Missing null check before accessing `payload.body` causes a null dereference.",
        },
        golden_null,
    )
    assert m_para.matched is True

    # Wrong identifier hard negative is rejected
    m_wrong_id = om.score_finding_pair(
        {
            "criterion": "unspecified",
            "location": None,
            "comment": "Nullable `request.headers` is dereferenced before the guard clause runs.",
        },
        golden_null,
    )
    assert m_wrong_id.matched is False
    assert m_wrong_id.reason == "wrong_identifier"

    # Swapped polarity (order flip & instead-of flip) is rejected
    m_flip_order = om.score_finding_pair(
        {
            "criterion": "unspecified",
            "location": None,
            "comment": "Guard clause runs before nullable `payload.body` is dereferenced.",
        },
        golden_null,
    )
    assert m_flip_order.matched is False
    assert m_flip_order.reason == "swapped_polarity"

    m_flip_instead = om.score_finding_pair(
        {
            "criterion": "unspecified",
            "location": None,
            "comment": "Signature comparison uses a constant-time compare instead of ==; no timing side-channel.",
        },
        golden_sig,
    )
    assert m_flip_instead.matched is False
    assert m_flip_instead.reason == "swapped_polarity"


def test_calibration_fails_closed_below_95_percent():
    golden = _load_synthetic()
    always_false = lambda f, g: om.PairMatch(False, 0.0, "forced_fail", (), ())  # noqa: E731
    report = om.calibrate_controls(
        golden["cases"], pair_scorer=always_false, fail_closed=False
    )
    assert report["valid"] is False
    assert report["overall_pass_rate"] < 0.95
    with pytest.raises(om.CalibrationGateError):
        om.calibrate_controls(
            golden["cases"], pair_scorer=always_false, fail_closed=True
        )


# --------------------------------------------------------------------------- #
# 5. End-to-end offline dry-run -> validated ev13.review_f1_score.v1 report
# --------------------------------------------------------------------------- #
def test_end_to_end_offline_dry_run_emits_validated_report():
    golden = _load_synthetic()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_cs = manifest["golden_set"]["checksum"]

    # Build 3 realistic offline runs:
    # Run 0: 4 TP, 1 duplicate FP, 1 low-severity neutral, 1 FP, 2 FN
    run0 = {
        "calcom-cal-com__pr-2001": [
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Non-constant-time equality check (==) in webhook signature comparison creates a timing side-channel.",
            },
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Missing null check before accessing `payload.body` causes a null dereference.",
            },
        ],
        "getsentry-sentry__pr-1234": [
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Retry loop iterates one time too many due to an off-by-one boundary condition.",
            },
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Variable name `tmp` is not descriptive.",
            },
        ],
        "grafana-grafana__pr-3300": [
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Cross-tenant ACL leak: permission cache key does not include org id.",
            },
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Permission cache key omits the org id, so users in different orgs share cached ACLs.",
            },
            {
                "criterion": "unspecified",
                "location": None,
                "comment": "Spurious unrelated style warning on function naming.",
            },
        ],
    }
    # Run 1 & Run 2: recall 5/6 (miss one) -> produces non-zero std_f1 and CI width
    run1 = copy.deepcopy(run0)
    run1["getsentry-sentry__pr-1234"].append(
        {
            "criterion": "unspecified",
            "location": None,
            "comment": "Computed backoff delay is missing await so retry attempts flood the broker.",
        }
    )
    run2 = copy.deepcopy(run1)

    report = om.score_offline_dry_run(
        golden,
        [run0, run1, run2],
        reader_model="Qwen3.8-27B",
        reader_quant="Q8_0",
        judge_model="gemma-4-26B-A4B",
        judge_quant="Q4_K_M",
        swap_judge_key="Llama-3.3-70B__Q4_K_M",
        swap_mean_f1=0.73,
        manifest_checksum=manifest_cs,
    )
    om.validate_score_report(report)

    assert report["schema_version"] == "ev13.review_f1_score.v1"
    assert report["dry_run"] is True
    assert report["inference_executed"] is False
    assert report["n_cases"] == 3
    assert report["n_runs"] == 3
    assert report["protocol_ok"] is True
    assert report["ev6_guard"]["cross_family_ok"] is True
    assert report["ev6_guard"]["status"] == "cross_family"
    assert report["calibration"]["valid"] is True
    assert report["calibration"]["overall_pass_rate"] == 1.0
    assert report["duplicate_fp"] == 3
    assert report["neutral_low"] == 3
    assert report["tp"] == 4 + 5 + 5
    assert report["fp"] == 2 * 3  # 1 duplicate_fp + 1 spurious FP per run
    assert report["fn"] == 2 + 1 + 1
    assert report["std_f1"] > 0.0
    assert report["golden_manifest_checksum"] == manifest_cs
    # mean_f1 is ~(2/3 + 10/13 + 10/13)/3 ~= 0.7350; |0.7350 - 0.73| ~= 0.50pp <= 2.0pp
    assert report["judge_swap"]["gate_ok"] is True
    assert report["judge_swap"]["delta_pp"] <= 2.0

    report_fail_swap = om.score_offline_dry_run(
        golden,
        [run0, run1, run2],
        reader_model="Qwen3.8-27B",
        reader_quant="Q8_0",
        judge_model="gemma-4-26B-A4B",
        judge_quant="Q4_K_M",
        swap_judge_key="Llama-3.3-70B__Q4_K_M",
        swap_mean_f1=0.65,
        manifest_checksum=manifest_cs,
    )
    om.validate_score_report(report_fail_swap)
    assert report_fail_swap["judge_swap"]["gate_ok"] is False
    assert report_fail_swap["judge_swap"]["delta_pp"] > 2.0

    boot = report["bootstrap_ci"]
    assert boot["n_cases"] == 3
    for m in ("precision", "recall", "f1"):
        lo, hi = boot[m]["ci95"]
        assert 0.0 <= lo <= hi <= 1.0

    # Validator rejects tampered reports
    bad_schema = copy.deepcopy(report)
    bad_schema["schema_version"] = "wrong.v0"
    with pytest.raises(om.ReportValidationError):
        om.validate_score_report(bad_schema)

    bad_ev6 = copy.deepcopy(report)
    bad_ev6["ev6_guard"]["cross_family_ok"] = False
    with pytest.raises(om.ReportValidationError):
        om.validate_score_report(bad_ev6)


def test_offline_matcher_cli_dry_run_writes_valid_report(tmp_path):
    out_file = tmp_path / "ev13_dry_run.json"
    rc = om.main([
        "--golden",
        str(SYNTHETIC_GOLDEN),
        "--reader-model",
        "Qwen3.8-27B",
        "--judge-model",
        "gemma-4-26B-A4B",
        "--runs",
        "3",
        "--dry-run",
        "--out",
        str(out_file),
    ])
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    om.validate_score_report(report)
    assert report["f1"] == 1.0
    assert report["protocol_ok"] is True
