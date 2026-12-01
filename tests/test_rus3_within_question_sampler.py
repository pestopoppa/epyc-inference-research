"""Offline unit tests for scripts/analysis/rus3_within_question_sampler.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = RESEARCH_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import rus2_trace_length_probe as rus2  # noqa: E402
import rus3_within_question_sampler as rus3  # noqa: E402

SAMPLE_REQUIRED_KEYS = {
    "question_id",
    "role",
    "suite",
    "sample_idx",
    "temperature",
    "tokens_generated",
    "passed",
    "finish_reason",
    "reasoning_trace",
    "keyword_chunk_review_ratio",
    "truncated",
}

TRACE_WITH_TWO_REVIEWS = (
    "Step 1: parse the problem statement.\n"
    "Wait, let me double-check the boundary condition.\n"
    "Step 2: solve the simplified equation.\n"
    "Actually, let me verify the sign of the root."
)
TRACE_CLEAN_FOUR_CHUNKS = (
    "Step 1: parse the problem statement.\n"
    "Step 2: factor the quadratic.\n"
    "Step 3: substitute the integer root.\n"
    "Step 4: state the final numeric answer."
)


def _rec(
    qid: str,
    idx: int,
    tokens: int,
    passed: bool,
    *,
    role: str = "architect_general",
    suite: str = "math",
    finish_reason: str = "stop",
    truncated: bool | None = None,
    temperature: float = 0.7,
    trace: str = TRACE_CLEAN_FOUR_CHUNKS,
) -> dict:
    return rus3.build_sample_record(
        question_id=qid,
        role=role,
        suite=suite,
        sample_idx=idx,
        temperature=temperature,
        tokens_generated=tokens,
        passed=passed,
        finish_reason=finish_reason,
        reasoning_trace=trace,
        truncated=truncated,
    )


# ── 1. WINDOW_CONFIRMED=1 gate ────────────────────────────────────────────────


def test_window_confirmed_gate_refuses_when_unset_or_zero(monkeypatch, tmp_path):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    with pytest.raises(SystemExit) as exc:
        rus3.require_window_confirmed()
    assert exc.value.code == 3

    monkeypatch.setenv("WINDOW_CONFIRMED", "0")
    with pytest.raises(SystemExit) as exc2:
        rus3.run_live_sampling(
            [{"question_id": "q0", "prompt": "1+1?"}],
            base_url="http://127.0.0.1:9999/v1",
            model="local",
            role="architect_general",
            suite="math",
        )
    assert exc2.value.code == 3

    qpath = tmp_path / "questions.json"
    qpath.write_text(json.dumps([{"question_id": "q0", "prompt": "1+1?"}]), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ANALYSIS_DIR / "rus3_within_question_sampler.py"),
            "--execute",
            "--questions",
            str(qpath),
            "--base-url",
            "http://127.0.0.1:9999/v1",
        ],
        env={k: v for k, v in dict(**__import__("os").environ).items() if k != "WINDOW_CONFIRMED"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "WINDOW_CONFIRMED=1" in proc.stderr


def test_live_sampling_validates_k_and_nonzero_temperature(monkeypatch):
    monkeypatch.setenv("WINDOW_CONFIRMED", "1")
    with pytest.raises(ValueError, match="k_samples >= 4"):
        rus3.run_live_sampling(
            [],
            base_url="http://127.0.0.1:9999/v1",
            model="local",
            role="architect_general",
            suite="math",
            k_samples=3,
        )
    with pytest.raises(ValueError, match="non-zero temperature"):
        rus3.run_live_sampling(
            [],
            base_url="http://127.0.0.1:9999/v1",
            model="local",
            role="architect_general",
            suite="math",
            temperature=0.0,
        )


# ── 2. RUS-3-TRUNC precondition checks ────────────────────────────────────────


def test_truncation_precondition_passes_at_8_of_10_questions():
    records = []
    for q in range(8):
        for s in range(4):
            records.append(_rec(f"q{q:02d}", s, 100 + s * 10, s % 2 == 0))
    for q in range(8, 10):
        # 3 untruncated + 1 truncated -> fails >=4 untruncated for these 2 questions
        for s in range(3):
            records.append(_rec(f"q{q:02d}", s, 100 + s * 10, True))
        records.append(_rec(f"q{q:02d}", 3, 4096, False, finish_reason="length"))

    pre = rus3.check_truncation_precondition(records)
    assert pre["passed"] is True
    assert pre["status"] == "PASS"
    assert pre["qualifying_questions"] == 8
    assert pre["total_questions"] == 10
    assert pre["failing_question_ids"] == ["q08", "q09"]
    assert pre["truncated_samples"] == 2


def test_truncation_precondition_fails_closed_at_7_of_10_or_fewer_questions():
    # Case A: 7/10 questions have >=4 untruncated, 3/10 have only 3 untruncated
    records = []
    for q in range(7):
        for s in range(4):
            records.append(_rec(f"q{q:02d}", s, 100 + s * 20, s < 2))
    for q in range(7, 10):
        for s in range(3):
            records.append(_rec(f"q{q:02d}", s, 100 + s * 20, s == 0))
        records.append(_rec(f"q{q:02d}", 3, 4096, False, finish_reason="length"))

    scored = rus3.score_records(records)
    assert scored["all_truncation_preconditions_passed"] is False
    cell = scored["cells"][0]
    assert cell["truncation_precondition"]["passed"] is False
    assert cell["truncation_precondition"]["status"] == "TRUNCATION_INSUFFICIENT"
    assert cell["truncation_precondition"]["qualifying_questions"] == 7
    assert cell["rus1_length_row_recommendation"] == "INCONCLUSIVE_TRUNCATION_INSUFFICIENT"

    # Case B: fewer than 8 total questions even if 100% untruncated
    small_records = [
        _rec(f"q{q:02d}", s, 100 + s * 10, s % 2 == 0) for q in range(5) for s in range(4)
    ]
    pre_small = rus3.check_truncation_precondition(small_records)
    assert pre_small["passed"] is False
    assert pre_small["status"] == "TRUNCATION_INSUFFICIENT"


# ── 3. Exact within-question pooled AUROC & stratification ────────────────────


def test_within_question_pooled_auroc_shorter_keep_and_rus2_parity():
    records = []
    # 8 mixed questions: correct samples strictly shorter than incorrect samples
    for q in range(8):
        records.append(_rec(f"q{q:02d}", 0, 80, True))
        records.append(_rec(f"q{q:02d}", 1, 90, True))
        records.append(_rec(f"q{q:02d}", 2, 200, False))
        records.append(_rec(f"q{q:02d}", 3, 250, False))
    # 1 all-correct question & 1 all-wrong question (must be dropped)
    for s in range(4):
        records.append(_rec("q08", s, 100 + s, True))
        records.append(_rec("q09", s, 300 + s, False))

    scored = rus3.score_records(records)
    assert scored["all_truncation_preconditions_passed"] is True
    cell = scored["cells"][0]
    arm = cell["untruncated_arm"]
    assert arm["dropped_all_correct"] == 1
    assert arm["dropped_all_wrong"] == 1
    assert arm["N_mixed_questions"] == 8
    assert arm["N_pairs"] == 8 * (2 * 2)
    assert arm["pooled_auroc"] == 0.0
    assert arm["share_correct_shorter"] == 1.0
    assert cell["rus1_length_row_recommendation"] == "KEEP"
    assert cell["rus1_length_row_direction"] == "correct_shorter"

    # Cross-check exact numeric parity against rus2_trace_length_probe.stat_within
    rus2_qs = {
        f"q{q:02d}": [
            (float(r["tokens_generated"]), r["passed"], r["keyword_chunk_review_ratio"])
            for r in records
            if r["question_id"] == f"q{q:02d}"
        ]
        for q in range(10)
    }
    w_rus2, n_rus2 = rus2.stat_within(rus2_qs)
    assert arm["pooled_auroc"] == w_rus2
    assert arm["N_pairs"] == n_rus2


def test_within_question_pooled_auroc_positive_and_null_drop():
    # Positive direction: correct samples strictly LONGER than incorrect (AUROC=1.0 -> DROP shorter-length row)
    pos_records = []
    for q in range(10):
        pos_records.append(_rec(f"q{q:02d}", 0, 300, True))
        pos_records.append(_rec(f"q{q:02d}", 1, 350, True))
        pos_records.append(_rec(f"q{q:02d}", 2, 100, False))
        pos_records.append(_rec(f"q{q:02d}", 3, 120, False))
    pos_cell = rus3.score_records(pos_records)["cells"][0]
    assert pos_cell["pooled_auroc"] == 1.0
    assert pos_cell["N_mixed_questions"] == 10
    assert pos_cell["N_pairs"] == 40
    assert pos_cell["rus1_length_row_recommendation"] == "DROP"
    assert pos_cell["rus1_length_row_direction"] == "correct_longer"

    # Null direction: identical / symmetric token lengths -> AUROC=0.5 -> DROP
    null_records = []
    for q in range(10):
        null_records.append(_rec(f"q{q:02d}", 0, 100, True))
        null_records.append(_rec(f"q{q:02d}", 1, 200, True))
        null_records.append(_rec(f"q{q:02d}", 2, 100, False))
        null_records.append(_rec(f"q{q:02d}", 3, 200, False))
    null_cell = rus3.score_records(null_records)["cells"][0]
    assert null_cell["pooled_auroc"] == 0.5
    assert null_cell["rus1_length_row_recommendation"] == "DROP"
    assert null_cell["rus1_length_row_direction"] == "null"


def test_truncated_samples_are_stratified_separately_from_untruncated():
    records = []
    # Untruncated stratum: correct ALWAYS shorter (AUROC = 0.0) across 10 questions
    for q in range(10):
        records.append(_rec(f"q{q:02d}", 0, 80, True))
        records.append(_rec(f"q{q:02d}", 1, 90, True))
        records.append(_rec(f"q{q:02d}", 2, 200, False))
        records.append(_rec(f"q{q:02d}", 3, 220, False))
        # Add truncated samples where correct is longer (4096 vs 3000) to verify isolation
        records.append(_rec(f"q{q:02d}", 4, 4096, True, finish_reason="length"))
        records.append(_rec(f"q{q:02d}", 5, 3000, False, finish_reason="length"))

    cell = rus3.score_records(records)["cells"][0]
    assert cell["untruncated_arm"]["pooled_auroc"] == 0.0
    assert cell["untruncated_arm"]["N_pairs"] == 40
    assert cell["truncated_stratum"]["pooled_auroc"] == 1.0
    assert cell["truncated_stratum"]["N_pairs"] == 10


# ── 4. Reasoning trace & keyword-chunk review ratio extraction ────────────────


def test_reasoning_trace_and_review_ratio_extraction():
    # Fewer than 4 chunks -> None
    assert rus3.compute_keyword_chunk_review_ratio("line 1\nWait, check\nline 3") is None
    # 2 of 4 chunks match REVIEW_RE -> 0.5
    assert rus3.compute_keyword_chunk_review_ratio(TRACE_WITH_TWO_REVIEWS) == 0.5
    assert rus3.compute_keyword_chunk_review_ratio(TRACE_CLEAN_FOUR_CHUNKS) == 0.0

    # extract_reasoning_trace prefers reasoning_content, else <think>...</think>
    assert (
        rus3.extract_reasoning_trace(reasoning_content="raw trace", content="<think>other</think>")
        == "raw trace"
    )
    assert (
        rus3.extract_reasoning_trace(
            reasoning_content=None,
            content="<think>\nline1\nWait, check\n</think>\nFinal: 42",
        )
        == "line1\nWait, check"
    )

    # Review-ratio AUROC on synthetic mixed traces
    records = []
    for q in range(10):
        records.append(_rec(f"q{q:02d}", 0, 100, True, trace=TRACE_CLEAN_FOUR_CHUNKS))
        records.append(_rec(f"q{q:02d}", 1, 110, True, trace=TRACE_CLEAN_FOUR_CHUNKS))
        records.append(_rec(f"q{q:02d}", 2, 200, False, trace=TRACE_WITH_TWO_REVIEWS))
        records.append(_rec(f"q{q:02d}", 3, 210, False, trace=TRACE_WITH_TWO_REVIEWS))
    cell = rus3.score_records(records)["cells"][0]
    assert cell["untruncated_arm"]["review_ratio_mixed_questions"] == 10
    assert cell["untruncated_arm"]["review_ratio_pairs"] == 40
    assert cell["untruncated_arm"]["review_ratio_pooled_auroc"] == 0.0


# ── 5. JSONL round-trip, dry-run & mock-records CLI modes ─────────────────────


def test_jsonl_roundtrip_dry_run_and_mock_records_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)

    # Offline --dry-run
    plan_path = tmp_path / "plan.json"
    rc_dry = rus3.main(["--dry-run", "--output-summary", str(plan_path)])
    assert rc_dry == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["mode"] == "dry_run"
    assert plan["network_calls"] == 0
    assert plan["planned_samples"] == 40

    # Synthetic --mock-records emits JSONL with all required keys & passes precondition
    jsonl_path = tmp_path / "samples.jsonl"
    summary_path = tmp_path / "summary.json"
    rc_mock = rus3.main(
        [
            "--mock-records",
            "--output-jsonl",
            str(jsonl_path),
            "--output-summary",
            str(summary_path),
        ]
    )
    assert rc_mock == 0
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 40
    assert all(SAMPLE_REQUIRED_KEYS <= set(row.keys()) for row in rows)

    # Reload JSONL via --mock-records <path>
    summary_reloaded = tmp_path / "summary_reloaded.json"
    rc_reload = rus3.main(
        ["--mock-records", str(jsonl_path), "--output-summary", str(summary_reloaded)]
    )
    assert rc_reload == 0
    summary = json.loads(summary_reloaded.read_text(encoding="utf-8"))
    assert summary["all_truncation_preconditions_passed"] is True
    assert summary["cells"][0]["N_mixed_questions"] == 10
    assert summary["cells"][0]["rus1_length_row_recommendation"] == "KEEP"
    capsys.readouterr()

    # JSONL with insufficient untruncated coverage exits non-zero (fail-closed)
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_rows = []
    for q in range(10):
        for s in range(4):
            bad_rows.append(_rec(f"q{q:02d}", s, 4096, False, finish_reason="length"))
    rus3.write_sample_records(bad_jsonl, bad_rows)
    rc_bad = rus3.main(["--mock-records", str(bad_jsonl)])
    assert rc_bad == 2
