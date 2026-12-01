"""Unit tests for TB-1 / TB-2 multi-budget curve analyzer."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import tb1_tb2_budget_curve_analyzer as tb  # noqa: E402

SCRIPT_PATH = _BENCH_DIR / "tb1_tb2_budget_curve_analyzer.py"


def _make_cell_records(
    *,
    model: str = "m1",
    arm: str = "baseline",
    suite: str = "olympiadbench_hard",
    budget: int = 8192,
    budget_kind: str = "server_cap_max_tokens",
    n_items: int = 20,
    n_correct: int = 16,
    n_truncated: int = 0,
    n_non_terminated: int = 0,
    n_parse_failure: int = 0,
    tokens_finished: int = 2000,
    seed: int = 42,
    raw_correct_on_truncated: bool = False,
    post_hoc_sliced: bool = False,
    derived_from_budget: int | None = None,
) -> list[dict]:
    assert n_truncated + n_non_terminated + n_parse_failure + n_correct <= n_items
    rows: list[dict] = []
    for i in range(n_items):
        is_tr = i < n_truncated
        is_nt = n_truncated <= i < (n_truncated + n_non_terminated)
        is_pf = (n_truncated + n_non_terminated) <= i < (
            n_truncated + n_non_terminated + n_parse_failure
        )
        is_fin = not is_tr and not is_nt
        is_corr = (
            i >= n_truncated + n_non_terminated + n_parse_failure
            and i < n_truncated + n_non_terminated + n_parse_failure + n_correct
        )
        finish_reason = "length" if is_tr else ("timeout" if is_nt else "stop")
        row: dict = {
            "id": f"{suite}_{i:02d}",
            "seed": seed,
            "model": model,
            "arm": arm,
            "suite": suite,
            "budget": budget,
            "budget_kind": budget_kind,
            "completion_tokens": budget if is_tr else tokens_finished + (i % 5) * 10,
            "finished": is_fin,
            "truncated": is_tr,
            "finish_reason": finish_reason,
            "parse_failure": is_pf,
            "correct": (raw_correct_on_truncated if is_tr else is_corr),
            "post_hoc_sliced": post_hoc_sliced,
        }
        if derived_from_budget is not None:
            row["derived_from_budget"] = derived_from_budget
        rows.append(row)
    return rows


def test_per_cell_schema_and_fail_closed_truncation_scoring():
    rows = _make_cell_records(
        budget=8192,
        budget_kind="server_cap_thinking_budget_tokens",
        n_items=20,
        n_correct=12,
        n_truncated=3,
        n_non_terminated=1,
        n_parse_failure=2,
        tokens_finished=1000,
        raw_correct_on_truncated=True,
    )
    # Replace an originally-correct item (index 6) with an unclosed <think> disguised as "stop".
    rows[6]["finish_reason"] = "stop"
    rows[6]["truncated"] = False
    rows[6]["finished"] = True
    rows[6]["text"] = "<think>still reasoning without closing"
    rows[6]["correct"] = True

    cell = tb.summarize_cell(rows)
    d = cell.to_dict()
    required_keys = {
        "overall_accuracy",
        "finished_only_accuracy",
        "mean_completion_tokens",
        "median_completion_tokens",
        "p95_completion_tokens",
        "truncation_rate",
        "parse_failure_rate",
        "non_termination_rate",
        "quality_per_1k_tokens",
        "budget_kind",
    }
    assert required_keys.issubset(d.keys())
    assert cell.budget_kind == "server_cap_thinking_budget_tokens"
    # 3 truncated + 1 unclosed <think> = 4 truncated; 1 non_terminated => 15 finished.
    assert cell.n_truncated == 4
    assert cell.n_non_terminated == 1
    assert cell.n_finished == 15
    assert cell.truncation_rate == pytest.approx(4 / 20)
    assert cell.non_termination_rate == pytest.approx(1 / 20)
    assert cell.parse_failure_rate == pytest.approx(2 / 20)
    # Note: item 19 (originally correct=True) became unclosed <think>, so 11 valid correct remain.
    assert cell.overall_accuracy == pytest.approx(11 / 20)
    assert cell.finished_only_accuracy == pytest.approx(11 / 15)
    assert cell.quality_per_1k_tokens == pytest.approx(
        (cell.overall_accuracy * 1000.0) / cell.mean_completion_tokens
    )


def test_budget_kind_validation_and_zero_finished_returns_none():
    for kind in tb.BUDGET_KINDS:
        cell = tb.summarize_cell(_make_cell_records(budget_kind=kind, n_items=5, n_correct=3))
        assert cell.budget_kind == kind

    bad = _make_cell_records(n_items=2, n_correct=1)
    bad[0]["budget_kind"] = "unknown_kind"
    with pytest.raises(tb.BudgetCurveError):
        tb.summarize_cell(bad)

    all_trunc = _make_cell_records(n_items=5, n_correct=0, n_truncated=5)
    cell_tr = tb.summarize_cell(all_trunc)
    assert cell_tr.overall_accuracy == 0.0
    assert cell_tr.finished_only_accuracy is None


def test_single_budget_rejection_and_post_hoc_slicing_refusal():
    single = _make_cell_records(budget=32768, n_items=20, n_correct=15)
    res_single = tb.analyze_budget_curve(single)
    assert res_single["status"] == "SINGLE_BUDGET_INADMISSIBLE"
    assert res_single["single_budget_inadmissible"] is True
    assert res_single["admissible"] is False
    assert res_single["knee_budget"] is None

    two_budgets = _make_cell_records(budget=8192, n_items=20, n_correct=10) + _make_cell_records(
        budget=32768, n_items=20, n_correct=16
    )
    res_two = tb.analyze_budget_curve(two_budgets)
    assert res_two["status"] == "INSUFFICIENT_BUDGETS"
    assert res_two["admissible"] is False

    # Post-hoc slicing 8k and 16k from 32k must be rejected even with 3 budgets.
    sliced_curve = (
        _make_cell_records(budget=8192, n_items=20, n_correct=10, derived_from_budget=32768)
        + _make_cell_records(budget=16384, n_items=20, n_correct=14, post_hoc_sliced=True)
        + _make_cell_records(budget=32768, n_items=20, n_correct=16)
    )
    res_sliced = tb.analyze_budget_curve(sliced_curve)
    assert res_sliced["status"] == "SINGLE_BUDGET_INADMISSIBLE"
    assert res_sliced["post_hoc_slicing_detected"] is True
    assert res_sliced["admissible"] is False

    # Also rejected when nested_derivation_valid=False is supplied (CAP-04 0/4 prefix check).
    fresh_3 = (
        _make_cell_records(budget=8192, n_items=20, n_correct=10)
        + _make_cell_records(budget=16384, n_items=20, n_correct=14)
        + _make_cell_records(budget=32768, n_items=20, n_correct=16)
    )
    res_cap04 = tb.analyze_budget_curve(fresh_3, nested_derivation_valid=False)
    assert res_cap04["status"] == "SINGLE_BUDGET_INADMISSIBLE"
    assert res_cap04["post_hoc_slicing_detected"] is True


def test_b_top_censoring_marks_censored_inconclusive():
    # 2/20 truncated at b_top=32768 => truncation_rate=0.10 > 0.05 => CENSORED_INCONCLUSIVE.
    rows = (
        _make_cell_records(budget=8192, n_items=20, n_correct=8, n_truncated=6)
        + _make_cell_records(budget=16384, n_items=20, n_correct=12, n_truncated=4)
        + _make_cell_records(budget=32768, n_items=20, n_correct=14, n_truncated=2)
    )
    res = tb.analyze_budget_curve(rows)
    assert res["status"] == "CENSORED_INCONCLUSIVE"
    assert res["b_top_uncensored"] is False
    assert res["b_top_truncation_rate"] == pytest.approx(0.10)
    assert res["admissible"] is False
    assert res["knee_budget"] is None


def test_overall_vs_finished_only_divergence_catches_false_plateau():
    # finished_only_accuracy stays flat at 0.90 across {4k, 8k, 16k, 32k},
    # while overall_accuracy climbs 0.45 -> 0.72 -> 0.855 -> 0.90 as truncation falls!
    # Wait: with integer counts out of 20:
    # 4k: 10 truncated, 9/10 finished correct => overall=0.45, finished=0.90
    # 8k: 4 truncated, 14/16 finished correct => overall=0.70, finished=0.875
    # 16k: 2 truncated, 16/18 finished correct => overall=0.80, finished=0.8889
    # 32k: 0 truncated, 18/20 finished correct => overall=0.90, finished=0.90
    rows = (
        _make_cell_records(budget=4096, n_items=20, n_correct=9, n_truncated=10)
        + _make_cell_records(budget=8192, n_items=20, n_correct=14, n_truncated=4)
        + _make_cell_records(budget=16384, n_items=20, n_correct=16, n_truncated=2)
        + _make_cell_records(budget=32768, n_items=20, n_correct=18, n_truncated=0)
    )
    res = tb.analyze_budget_curve(rows)
    assert res["status"] == "KNEE_FOUND"
    assert res["knee_budget"] == 32768
    assert res["false_plateau_detected"] is True
    assert res["max_abs_accuracy_divergence"] == pytest.approx(0.45)
    assert any("finished_only_accuracy" in r for r in res["false_plateau_reasons"])


def test_budget_internalized_both_branches_and_controls():
    # Branch 1: plateau from b_mid to b_top (<= 0.005) AND acc_cand(b_top) < acc_base(b_top).
    # Includes exact 0.005 boundary (0.705 - 0.700 in float is 0.0050000000000000044).
    b1 = tb.detect_budget_internalization(
        acc_cand_mid=0.700,
        acc_cand_top=0.705,
        acc_base_top=0.800,
        mean_completion_tokens_cand_top=28000.0,
        b_top=32768,
    )
    assert b1["branch_plateau_below_base"] is True
    assert b1["branch_underfill_below_base"] is False
    assert b1["budget_internalized"] is True

    # Branch 2: underfilled tokens (< 0.7 * b_top) AND acc_cand(b_top) < acc_base(b_top),
    # even when acc_cand gained > 0.005 from b_mid to b_top.
    b2 = tb.detect_budget_internalization(
        acc_cand_mid=0.650,
        acc_cand_top=0.720,
        acc_base_top=0.800,
        mean_completion_tokens_cand_top=18000.0,
        b_top=32768,
    )
    assert b2["branch_plateau_below_base"] is False
    assert b2["branch_underfill_below_base"] is True
    assert b2["budget_internalized"] is True

    # Control: candidate >= baseline at b_top is NOT internalized even if short tokens & flat.
    ctrl_good = tb.detect_budget_internalization(
        acc_cand_mid=0.820,
        acc_cand_top=0.820,
        acc_base_top=0.800,
        mean_completion_tokens_cand_top=8000.0,
        b_top=32768,
    )
    assert ctrl_good["budget_internalized"] is False

    # Control: candidate < baseline at b_top, but scaling (> 0.005) and filling tokens (>= 0.7 * b_top).
    ctrl_scaling = tb.detect_budget_internalization(
        acc_cand_mid=0.700,
        acc_cand_top=0.760,
        acc_base_top=0.800,
        mean_completion_tokens_cand_top=26000.0,
        b_top=32768,
    )
    assert ctrl_scaling["budget_internalized"] is False


def test_tb1_knee_extraction_and_idempotent_resume_filter():
    # Curve: b_top=32768 acc=0.80 (trunc=0.0). 95% threshold = 0.76 (16k hits 16/20=0.80, trunc=0.0).
    # Note 8k has 16/20=0.80 accuracy but trunc_rate=1/20=0.05 (NOT < 0.05!), so knee must skip 8k and pick 16k!
    rows = (
        _make_cell_records(budget=4096, n_items=20, n_correct=10, n_truncated=5)
        + _make_cell_records(budget=8192, n_items=20, n_correct=16, n_truncated=1)
        + _make_cell_records(budget=16384, n_items=20, n_correct=16, n_truncated=0)
        + _make_cell_records(budget=32768, n_items=20, n_correct=16, n_truncated=0)
    )
    res = tb.analyze_budget_curve(rows)
    assert res["status"] == "KNEE_FOUND"
    assert res["knee_budget"] == 16384

    # Low-accuracy 1.0 pp rule check: b_top=0.12 -> 95%=0.114, within 1pp=0.11.
    low_acc_rows = (
        _make_cell_records(budget=4096, n_items=100, n_correct=8, n_truncated=0)
        + _make_cell_records(budget=8192, n_items=100, n_correct=11, n_truncated=0)
        + _make_cell_records(budget=16384, n_items=100, n_correct=12, n_truncated=0)
    )
    res_low = tb.analyze_budget_curve(low_acc_rows)
    assert res_low["knee_budget"] == 8192

    # Idempotent (id, seed) resume filter:
    items = [("q0", 42), ("q1", 42), ("q2", 42), ("q2", 99)]
    # Lowest budget: all 4 pending.
    assert tb.filter_resume_items(items, [], target_budget=4096) == items

    completed_4k = [
        {"id": "q0", "seed": 42, "budget": 4096, "budget_kind": "server_cap_max_tokens", "finished": True, "truncated": False, "finish_reason": "stop", "correct": True, "completion_tokens": 900},
        {"id": "q1", "seed": 42, "budget": 4096, "budget_kind": "server_cap_max_tokens", "finished": False, "truncated": True, "finish_reason": "length", "correct": False, "completion_tokens": 4096},
        {"id": "q2", "seed": 42, "budget": 4096, "budget_kind": "server_cap_max_tokens", "finished": True, "truncated": False, "finish_reason": "stop", "correct": False, "completion_tokens": 1100},
        {"id": "q2", "seed": 99, "budget": 4096, "budget_kind": "server_cap_max_tokens", "finished": False, "truncated": True, "finish_reason": "length", "correct": False, "completion_tokens": 4096},
    ]
    # Next budget 8192 returns ONLY the lower-budget truncated (id, seed) items!
    assert tb.filter_resume_items(items, completed_4k, target_budget=8192) == [("q1", 42), ("q2", 99)]

    # Partial completion at 8192: (q1, 42) finished at 8192 => idempotent skip at 8192,
    # and 16384 only gets (q2, 99) if (q2, 99) truncated at 8192.
    completed_8k = completed_4k + [
        {"id": "q1", "seed": 42, "budget": 8192, "budget_kind": "server_cap_max_tokens", "finished": True, "truncated": False, "finish_reason": "stop", "correct": True, "completion_tokens": 6100},
        {"id": "q2", "seed": 99, "budget": 8192, "budget_kind": "server_cap_max_tokens", "finished": False, "truncated": True, "finish_reason": "length", "correct": False, "completion_tokens": 8192},
    ]
    assert tb.filter_resume_items(items, completed_8k, target_budget=8192) == []
    assert tb.filter_resume_items(items, completed_8k, target_budget=16384) == [("q2", 99)]

    # Carry-forward curve analysis over resumed records reproduces full 4-item denominator.
    completed_16k = completed_8k + [
        {"id": "q2", "seed": 99, "budget": 16384, "budget_kind": "server_cap_max_tokens", "finished": True, "truncated": False, "finish_reason": "stop", "correct": True, "completion_tokens": 12000},
    ]
    resumed_curve = tb.analyze_budget_curve(completed_16k, carry_forward_finished=True)
    assert resumed_curve["admissible"] is True
    assert [c["n_items"] for c in resumed_curve["cells"]] == [4, 4, 4]
    assert resumed_curve["b_top_overall_accuracy"] == pytest.approx(3 / 4)


def test_tb2_single_setting_supported_vs_matrix_needed_vs_censored():
    # SINGLE_DEFAULT_SUPPORTED: both models capture >=90% of max at 8192.
    m1 = tb.analyze_budget_curve(
        _make_cell_records(model="m1", suite="math", budget=4096, n_items=20, n_correct=12)
        + _make_cell_records(model="m1", suite="math", budget=8192, n_items=20, n_correct=18)
        + _make_cell_records(model="m1", suite="math", budget=16384, n_items=20, n_correct=19)
        + _make_cell_records(model="m1", suite="math", budget=32768, n_items=20, n_correct=20)
    )
    m2 = tb.analyze_budget_curve(
        _make_cell_records(model="m2", suite="gpqa", budget=4096, n_items=20, n_correct=10)
        + _make_cell_records(model="m2", suite="gpqa", budget=8192, n_items=20, n_correct=16)
        + _make_cell_records(model="m2", suite="gpqa", budget=16384, n_items=20, n_correct=17)
        + _make_cell_records(model="m2", suite="gpqa", budget=32768, n_items=20, n_correct=17)
    )
    tb2_ok = tb.evaluate_tb2_single_setting([m1, m2])
    assert tb2_ok["status"] == "SINGLE_DEFAULT_SUPPORTED"
    assert tb2_ok["recommended_single_budget"] == 8192
    assert all(
        row["quality_per_1k_tokens"] is not None
        for ev in tb2_ok["budget_evaluations"]
        for row in ev["curves"]
    )

    # PER_TASK_MATRIX_NEEDED: m2_hard only gets 14/20 (< 90% of 20/20=18) at 16384, needing 32768.
    m2_hard = tb.analyze_budget_curve(
        _make_cell_records(model="m2", suite="olympiad", budget=4096, n_items=20, n_correct=6, n_truncated=12)
        + _make_cell_records(model="m2", suite="olympiad", budget=8192, n_items=20, n_correct=10, n_truncated=8)
        + _make_cell_records(model="m2", suite="olympiad", budget=16384, n_items=20, n_correct=14, n_truncated=4)
        + _make_cell_records(model="m2", suite="olympiad", budget=32768, n_items=20, n_correct=20, n_truncated=0)
    )
    tb2_matrix = tb.evaluate_tb2_single_setting([m1, m2_hard])
    assert tb2_matrix["status"] == "PER_TASK_MATRIX_NEEDED"
    assert tb2_matrix["recommended_single_budget"] is None

    # CENSORED_INCONCLUSIVE if any model's b_top is censored (> 5% truncation).
    m_cens = tb.analyze_budget_curve(
        _make_cell_records(model="m3", suite="olympiad", budget=4096, n_items=20, n_correct=6, n_truncated=10)
        + _make_cell_records(model="m3", suite="olympiad", budget=8192, n_items=20, n_correct=10, n_truncated=6)
        + _make_cell_records(model="m3", suite="olympiad", budget=32768, n_items=20, n_correct=14, n_truncated=2)
    )
    tb2_cens = tb.evaluate_tb2_single_setting([m1, m_cens])
    assert tb2_cens["status"] == "CENSORED_INCONCLUSIVE"


def test_adoption_gate_enforces_both_accuracies_and_uncensored_b_top():
    base = tb.analyze_budget_curve(
        _make_cell_records(arm="base", budget=4096, n_items=20, n_correct=10, n_truncated=2, tokens_finished=3000)
        + _make_cell_records(arm="base", budget=8192, n_items=20, n_correct=16, n_truncated=0, tokens_finished=6000)
        + _make_cell_records(arm="base", budget=32768, n_items=20, n_correct=18, n_truncated=0, tokens_finished=22000)
    )
    cand_pass = tb.analyze_budget_curve(
        _make_cell_records(arm="cand", budget=4096, n_items=20, n_correct=12, n_truncated=1, tokens_finished=2000)
        + _make_cell_records(arm="cand", budget=8192, n_items=20, n_correct=16, n_truncated=0, tokens_finished=4000)
        + _make_cell_records(arm="cand", budget=32768, n_items=20, n_correct=18, n_truncated=0, tokens_finished=20000)
    )
    gate_pass = tb.evaluate_adoption_gate(cand_pass, base, operating_budget=8192)
    assert gate_pass["status"] == "ADOPT"
    assert gate_pass["adopted"] is True

    # Reject if overall_accuracy passes at b_op while finished_only_accuracy drops > 1.0 pp!
    # At 8192: base has 2/20 truncated and 16/18=0.8889 finished_only (0.80 overall).
    # cand has 0/20 truncated and 16/20=0.80 finished_only (0.80 overall -> 0.0 delta overall, -8.89pp finished_only!).
    base_tr = tb.analyze_budget_curve(
        _make_cell_records(arm="base", budget=4096, n_items=20, n_correct=10, n_truncated=4, tokens_finished=3000)
        + _make_cell_records(arm="base", budget=8192, n_items=20, n_correct=16, n_truncated=2, tokens_finished=6000)
        + _make_cell_records(arm="base", budget=32768, n_items=20, n_correct=18, n_truncated=0, tokens_finished=22000)
    )
    gate_fin_fail = tb.evaluate_adoption_gate(cand_pass, base_tr, operating_budget=8192)
    assert gate_fin_fail["status"] == "REJECT"
    assert gate_fin_fail["adopted"] is False
    assert gate_fin_fail["checks"]["b_op_overall_non_inferior"] is True
    assert gate_fin_fail["checks"]["b_op_finished_only_non_inferior"] is False

    # Reject when median_completion_tokens does not improve.
    cand_slow = tb.analyze_budget_curve(
        _make_cell_records(arm="cand", budget=4096, n_items=20, n_correct=12, n_truncated=0, tokens_finished=3500)
        + _make_cell_records(arm="cand", budget=8192, n_items=20, n_correct=16, n_truncated=0, tokens_finished=6500)
        + _make_cell_records(arm="cand", budget=32768, n_items=20, n_correct=18, n_truncated=0, tokens_finished=20000)
    )
    gate_slow = tb.evaluate_adoption_gate(cand_slow, base, operating_budget=8192)
    assert gate_slow["status"] == "REJECT"
    assert gate_slow["checks"]["median_completion_tokens_improved"] is False

    # Reject when b_top collapses > 2.5 pp (18/20=0.90 -> 17/20=0.85 is -5pp).
    cand_collapse = tb.analyze_budget_curve(
        _make_cell_records(arm="cand", budget=4096, n_items=20, n_correct=12, n_truncated=0, tokens_finished=2000)
        + _make_cell_records(arm="cand", budget=8192, n_items=20, n_correct=16, n_truncated=0, tokens_finished=4000)
        + _make_cell_records(arm="cand", budget=32768, n_items=20, n_correct=17, n_truncated=0, tokens_finished=10000)
    )
    gate_collapse = tb.evaluate_adoption_gate(cand_collapse, base, operating_budget=8192)
    assert gate_collapse["status"] == "REJECT"
    assert gate_collapse["budget_internalized"] is True
    assert gate_collapse["checks"]["b_top_overall_no_collapse"] is False

    # Reject as CENSORED_INCONCLUSIVE when b_top is censored.
    cand_cens = tb.analyze_budget_curve(
        _make_cell_records(arm="cand", budget=4096, n_items=20, n_correct=12, n_truncated=1, tokens_finished=2000)
        + _make_cell_records(arm="cand", budget=8192, n_items=20, n_correct=16, n_truncated=0, tokens_finished=4000)
        + _make_cell_records(arm="cand", budget=32768, n_items=20, n_correct=18, n_truncated=2, tokens_finished=20000)
    )
    gate_cens = tb.evaluate_adoption_gate(cand_cens, base, operating_budget=8192)
    assert gate_cens["status"] == "CENSORED_INCONCLUSIVE"
    assert gate_cens["adopted"] is False


def test_cli_dry_run_and_input_jsonl(tmp_path: Path):
    dry = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_payload = json.loads(dry.stdout)
    assert dry_payload["schema"] == tb.SCHEMA_VERSION
    assert dry_payload["dry_run"] is True
    assert dry_payload["n_curves"] == 2
    assert dry_payload["tb2_single_setting"]["status"] == "SINGLE_DEFAULT_SUPPORTED"
    assert dry_payload["comparisons"][0]["status"] == "ADOPT"

    in_jsonl = tmp_path / "records.jsonl"
    out_json = tmp_path / "report.json"
    rows = (
        _make_cell_records(budget=4096, n_items=10, n_correct=5)
        + _make_cell_records(budget=8192, n_items=10, n_correct=8)
        + _make_cell_records(budget=16384, n_items=10, n_correct=8)
    )
    in_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input-jsonl",
            str(in_jsonl),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert file_payload["dry_run"] is False
    assert file_payload["n_records"] == 30
    assert file_payload["curves"][0]["knee_budget"] == 8192
