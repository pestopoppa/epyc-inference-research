#!/usr/bin/env python3
"""RUS-3: within-question repeated-sample reasoning-trace sampler & scorer.

Implements:
  1. Multi-sample per-question sampler and structured JSONL record writer
     (`question_id`, `role`, `suite`, `sample_idx`, `temperature`,
      `tokens_generated`, `passed`, `finish_reason`, `reasoning_trace`,
      `keyword_chunk_review_ratio`, `truncated`).
     Live inference is gated strictly behind `WINDOW_CONFIRMED=1` (exit 3 when
     unset). Full offline `--dry-run` and `--mock-records` / `--score-jsonl`
     modes execute with zero network/GPU/CPU inference.
  2. `RUS-3-TRUNC` precondition validator: requires >= 4 untruncated samples per
     question across >= 8 of 10 questions (and >= 80% when total_questions > 10);
     fails closed (`TRUNCATION_INSUFFICIENT`) when unmet.
  3. Exact within-question fixed-effects pooled AUROC scorer matching
     `rus2_trace_length_probe.py`: drops all-correct and all-wrong questions,
     stratifies truncated vs untruncated separately, and reports
     `N_mixed_questions`, `N_pairs`, pooled AUROC per `(role, suite)`, review-ratio
     pooled AUROC, and a `KEEP` / `DROP` recommendation for the `RUS-1` length row.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import rus2_trace_length_probe as rus2  # noqa: E402

REVIEW_RE = rus2.REVIEW_RE
auroc_pairs = rus2.auroc_pairs

DEFAULT_K_SAMPLES = 4
DEFAULT_TEMPERATURE = 0.7
DEFAULT_N_PREDICT = 4096
MIN_UNTRUNCATED_PER_QUESTION = 4
MIN_QUALIFYING_QUESTIONS = 8
MIN_QUALIFYING_FRACTION = 0.8
MIN_MIXED_QUESTIONS_FOR_KEEP = 5
KEEP_SHORTER_AUROC_MAX = 0.45

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")


def r6(value: float | None) -> float | None:
    """Round floating-point outputs to at most 6 decimal places."""
    if value is None:
        return None
    return round(float(value), 6)


def require_window_confirmed() -> None:
    """Fail closed (exit 3) before any live inference unless WINDOW_CONFIRMED=1."""
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        sys.stderr.write(
            "rus3_within_question_sampler: refusing live inference: "
            "WINDOW_CONFIRMED=1 is not set (use --dry-run or --mock-records offline)\n"
        )
        raise SystemExit(3)


def extract_reasoning_trace(
    *,
    reasoning_content: str | None = None,
    content: str | None = None,
) -> str:
    """Extract the full reasoning trace from chat message fields.

    Prefers explicit `reasoning_content`; otherwise extracts `<think>...</think>`
    spans from `content`, falling back to empty string if neither is present.
    """
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        return reasoning_content
    if isinstance(content, str) and content:
        spans = _THINK_TAG_RE.findall(content)
        if spans:
            return "\n".join(span.strip() for span in spans if span.strip())
    return ""


def compute_keyword_chunk_review_ratio(reasoning_trace: str | None) -> float | None:
    """Compute the RUS-2 deterministic keyword-chunk review ratio on `reasoning_trace`.

    Splits on newlines into non-empty chunks; returns None when fewer than 4
    chunks exist, otherwise fraction of chunks matching `REVIEW_RE`.
    """
    ratio = rus2.review_ratio(reasoning_trace or "")
    return r6(ratio)


def is_record_truncated(record: Mapping[str, Any]) -> bool:
    """Return True if a sample record is marked truncated or hit finish_reason='length'."""
    finish_reason = str(record.get("finish_reason") or "").strip().lower()
    return bool(record.get("truncated")) or finish_reason == "length"


def build_sample_record(
    *,
    question_id: str,
    role: str,
    suite: str,
    sample_idx: int,
    temperature: float,
    tokens_generated: int,
    passed: bool,
    finish_reason: str,
    reasoning_trace: str,
    truncated: bool | None = None,
) -> dict[str, Any]:
    """Build one validated RUS-3 JSONL sample record."""
    if not isinstance(question_id, str) or not question_id:
        raise ValueError("question_id must be a non-empty string")
    if not isinstance(role, str) or not role:
        raise ValueError("role must be a non-empty string")
    if not isinstance(suite, str) or not suite:
        raise ValueError("suite must be a non-empty string")
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
        raise ValueError("sample_idx must be a non-negative integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
    ):
        raise ValueError("temperature must be a finite number")
    if (
        isinstance(tokens_generated, bool)
        or not isinstance(tokens_generated, int)
        or tokens_generated < 0
    ):
        raise ValueError("tokens_generated must be a non-negative integer")
    if not isinstance(passed, bool):
        raise ValueError("passed must be a boolean")
    if not isinstance(finish_reason, str) or not finish_reason:
        raise ValueError("finish_reason must be a non-empty string")
    if not isinstance(reasoning_trace, str):
        raise ValueError("reasoning_trace must be a string")

    is_trunc = (
        bool(truncated) or finish_reason.strip().lower() == "length"
        if truncated is not None
        else finish_reason.strip().lower() == "length"
    )
    return {
        "question_id": question_id,
        "role": role,
        "suite": suite,
        "sample_idx": sample_idx,
        "temperature": r6(float(temperature)),
        "tokens_generated": tokens_generated,
        "passed": passed,
        "finish_reason": finish_reason,
        "reasoning_trace": reasoning_trace,
        "keyword_chunk_review_ratio": compute_keyword_chunk_review_ratio(reasoning_trace),
        "truncated": is_trunc,
    }


def load_sample_records(jsonl_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load RUS-3 JSONL records, counting unparsable or malformed rows."""
    records: list[dict[str, Any]] = []
    drops: collections.Counter[str] = collections.Counter()
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError:
                drops["unparsable_json"] += 1
                continue
            if not isinstance(raw, dict):
                drops["non_object_row"] += 1
                continue
            try:
                rec = build_sample_record(
                    question_id=raw.get("question_id"),
                    role=raw.get("role"),
                    suite=raw.get("suite"),
                    sample_idx=raw.get("sample_idx"),
                    temperature=raw.get("temperature"),
                    tokens_generated=raw.get("tokens_generated"),
                    passed=raw.get("passed"),
                    finish_reason=raw.get("finish_reason"),
                    reasoning_trace=raw.get("reasoning_trace", ""),
                    truncated=raw.get("truncated"),
                )
            except (TypeError, ValueError):
                drops["invalid_schema"] += 1
                continue
            records.append(rec)
    return records, dict(drops)


def write_sample_records(jsonl_path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write structured RUS-3 sample records as UTF-8 JSONL."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(dict(rec), ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def check_truncation_precondition(
    records: Sequence[Mapping[str, Any]],
    *,
    min_untruncated_per_question: int = MIN_UNTRUNCATED_PER_QUESTION,
    min_qualifying_questions: int = MIN_QUALIFYING_QUESTIONS,
    min_qualifying_fraction: float = MIN_QUALIFYING_FRACTION,
) -> dict[str, Any]:
    """Evaluate RUS-3-TRUNC precondition on a cell's sample records.

    Requires >= `min_untruncated_per_question` (default 4) untruncated samples
    with `tokens_generated > 0` per question across >= `min_qualifying_questions`
    (default 8) of 10 questions (and >= `min_qualifying_fraction` when more than
    10 questions are present).
    """
    by_q: dict[str, dict[str, int]] = {}
    total_untruncated = 0
    total_truncated = 0
    for rec in records:
        qid = str(rec["question_id"])
        bucket = by_q.setdefault(qid, {"untruncated": 0, "truncated": 0})
        if is_record_truncated(rec):
            bucket["truncated"] += 1
            total_truncated += 1
        elif isinstance(rec.get("tokens_generated"), int) and rec["tokens_generated"] > 0:
            bucket["untruncated"] += 1
            total_untruncated += 1

    total_questions = len(by_q)
    qualifying_ids = sorted(
        qid for qid, counts in by_q.items() if counts["untruncated"] >= min_untruncated_per_question
    )
    failing_ids = sorted(
        qid for qid, counts in by_q.items() if counts["untruncated"] < min_untruncated_per_question
    )
    qualifying_questions = len(qualifying_ids)
    total_samples = len(records)
    qualifying_fraction = (qualifying_questions / total_questions) if total_questions > 0 else 0.0
    passed = (
        total_questions > 0
        and qualifying_questions >= min_qualifying_questions
        and qualifying_fraction >= min_qualifying_fraction - 1e-12
    )
    if passed:
        failure_reason = None
    elif total_questions == 0:
        failure_reason = "no_questions_recorded"
    else:
        failure_reason = (
            f"truncation_insufficient: {qualifying_questions}/{total_questions} questions "
            f"have >= {min_untruncated_per_question} untruncated samples "
            f"(required >= {min_qualifying_questions} questions and "
            f">= {min_qualifying_fraction:.0%})"
        )
    return {
        "passed": passed,
        "status": "PASS" if passed else "TRUNCATION_INSUFFICIENT",
        "failure_reason": failure_reason,
        "min_untruncated_per_question": min_untruncated_per_question,
        "min_qualifying_questions": min_qualifying_questions,
        "min_qualifying_fraction": r6(min_qualifying_fraction),
        "total_questions": total_questions,
        "qualifying_questions": qualifying_questions,
        "qualifying_fraction": r6(qualifying_fraction),
        "failing_question_ids": failing_ids,
        "total_samples": total_samples,
        "untruncated_samples": total_untruncated,
        "truncated_samples": total_truncated,
        "truncation_rate": r6(total_truncated / total_samples) if total_samples else None,
    }


def _score_stratum(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact within-question fixed-effects pooled AUROC for one stratum."""
    by_q: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    dropped_zero_tokens = 0
    for rec in records:
        tok = rec.get("tokens_generated")
        if isinstance(tok, bool) or not isinstance(tok, (int, float)) or tok <= 0:
            dropped_zero_tokens += 1
            continue
        by_q[str(rec["question_id"])].append(rec)

    dropped_single_sample = 0
    dropped_all_correct = 0
    dropped_all_wrong = 0
    mixed_qs: dict[str, list[tuple[float, bool, float | None]]] = {}

    for qid in sorted(by_q):
        samples = by_q[qid]
        if len(samples) < 2:
            dropped_single_sample += 1
            continue
        n_pos = sum(1 for s in samples if s["passed"])
        n_neg = len(samples) - n_pos
        if n_neg == 0:
            dropped_all_correct += 1
            continue
        if n_pos == 0:
            dropped_all_wrong += 1
            continue
        mixed_qs[qid] = [
            (
                float(s["tokens_generated"]),
                bool(s["passed"]),
                s.get("keyword_chunk_review_ratio"),
            )
            for s in samples
        ]

    wins = 0.0
    n_pairs = 0
    shorter_questions = 0
    review_wins = 0.0
    review_pairs = 0
    review_mixed_questions = 0

    for qid in sorted(mixed_qs):
        qs = mixed_qs[qid]
        pos_toks = [t for t, ok, _ in qs if ok]
        neg_toks = [t for t, ok, _ in qs if not ok]
        w, n = auroc_pairs(pos_toks, neg_toks)
        wins += w
        n_pairs += n
        if (sum(pos_toks) / len(pos_toks)) < (sum(neg_toks) / len(neg_toks)):
            shorter_questions += 1

        pos_rev = [rv for _, ok, rv in qs if ok and rv is not None]
        neg_rev = [rv for _, ok, rv in qs if not ok and rv is not None]
        if pos_rev and neg_rev:
            rw, rn = auroc_pairs(pos_rev, neg_rev)
            review_wins += rw
            review_pairs += rn
            review_mixed_questions += 1

    pooled_auroc = r6(wins / n_pairs) if n_pairs > 0 else None
    n_mixed = len(mixed_qs)
    ci95 = rus2.boot(rus2.stat_within, mixed_qs) if n_mixed >= 10 else None
    review_pooled_auroc = r6(review_wins / review_pairs) if review_pairs > 0 else None

    return {
        "total_questions": len(by_q),
        "total_samples": sum(len(v) for v in by_q.values()),
        "dropped_zero_tokens": dropped_zero_tokens,
        "dropped_single_sample": dropped_single_sample,
        "dropped_all_correct": dropped_all_correct,
        "dropped_all_wrong": dropped_all_wrong,
        "N_mixed_questions": n_mixed,
        "N_pairs": n_pairs,
        "pooled_auroc": pooled_auroc,
        "ci95": [r6(ci95[0]), r6(ci95[1])] if ci95 is not None else None,
        "share_correct_shorter": r6(shorter_questions / n_mixed) if n_mixed > 0 else None,
        "review_ratio_mixed_questions": review_mixed_questions,
        "review_ratio_pairs": review_pairs,
        "review_ratio_pooled_auroc": review_pooled_auroc,
    }


def recommend_rus1_length_row(
    precondition: Mapping[str, Any],
    untruncated_arm: Mapping[str, Any],
    *,
    min_mixed_questions: int = MIN_MIXED_QUESTIONS_FOR_KEEP,
    keep_auroc_max: float = KEEP_SHORTER_AUROC_MAX,
) -> dict[str, Any]:
    """Determine KEEP / DROP / INCONCLUSIVE for the RUS-1 shorter-length selector row."""
    if not precondition.get("passed"):
        return {
            "recommendation": "INCONCLUSIVE_TRUNCATION_INSUFFICIENT",
            "direction": "unmeasurable",
            "rationale": (
                "RUS-3-TRUNC precondition failed; fail closed without licensing KEEP or DROP."
            ),
        }

    pooled = untruncated_arm.get("pooled_auroc")
    n_mixed = int(untruncated_arm.get("N_mixed_questions") or 0)
    n_pairs = int(untruncated_arm.get("N_pairs") or 0)
    ci95 = untruncated_arm.get("ci95")

    if pooled is None or n_mixed == 0 or n_pairs == 0:
        return {
            "recommendation": "DROP",
            "direction": "unmeasurable",
            "rationale": (
                "Zero mixed-outcome questions/pairs in untruncated stratum; no within-question "
                "length signal found."
            ),
        }

    if pooled < 0.5:
        direction = "correct_shorter"
    elif pooled > 0.5:
        direction = "correct_longer"
    else:
        direction = "null"

    if n_mixed < min_mixed_questions:
        return {
            "recommendation": "DROP",
            "direction": direction,
            "rationale": (
                f"Only {n_mixed} mixed questions (< {min_mixed_questions}); insufficient evidence "
                "to retain RUS-1 length row."
            ),
        }

    ci_supports_shorter = ci95 is None or ci95[1] < 0.5
    if pooled <= keep_auroc_max and ci_supports_shorter:
        return {
            "recommendation": "KEEP",
            "direction": direction,
            "rationale": (
                f"Within-question untruncated pooled AUROC={pooled:.4f} <= {keep_auroc_max:.2f} "
                f"across {n_mixed} mixed questions ({n_pairs} pairs); shorter traces reliably "
                "correlate with correctness."
            ),
        }

    return {
        "recommendation": "DROP",
        "direction": direction,
        "rationale": (
            f"Within-question untruncated pooled AUROC={pooled:.4f} across {n_mixed} mixed "
            f"questions ({n_pairs} pairs) does not support shorter-is-better selection "
            f"(direction={direction})."
        ),
    }


def score_records(
    records: Sequence[Mapping[str, Any]],
    *,
    min_untruncated_per_question: int = MIN_UNTRUNCATED_PER_QUESTION,
    min_qualifying_questions: int = MIN_QUALIFYING_QUESTIONS,
    min_qualifying_fraction: float = MIN_QUALIFYING_FRACTION,
    min_mixed_questions: int = MIN_MIXED_QUESTIONS_FOR_KEEP,
) -> dict[str, Any]:
    """Score RUS-3 records grouped by `(role, suite)` with truncation stratification."""
    by_cell: dict[tuple[str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_cell[(str(rec["role"]), str(rec["suite"]))].append(rec)

    cells: list[dict[str, Any]] = []
    all_preconditions_passed = True

    for role, suite in sorted(by_cell):
        cell_records = by_cell[(role, suite)]
        precondition = check_truncation_precondition(
            cell_records,
            min_untruncated_per_question=min_untruncated_per_question,
            min_qualifying_questions=min_qualifying_questions,
            min_qualifying_fraction=min_qualifying_fraction,
        )
        if not precondition["passed"]:
            all_preconditions_passed = False

        untruncated_records = [r for r in cell_records if not is_record_truncated(r)]
        truncated_records = [r for r in cell_records if is_record_truncated(r)]

        untruncated_arm = _score_stratum(untruncated_records)
        truncated_arm = _score_stratum(truncated_records)
        decision = recommend_rus1_length_row(
            precondition,
            untruncated_arm,
            min_mixed_questions=min_mixed_questions,
        )
        temps = sorted({float(r["temperature"]) for r in cell_records})

        cells.append(
            {
                "role": role,
                "suite": suite,
                "temperatures_recorded": [r6(t) for t in temps],
                "truncation_precondition": precondition,
                "untruncated_arm": untruncated_arm,
                "truncated_stratum": truncated_arm,
                "N_mixed_questions": untruncated_arm["N_mixed_questions"],
                "N_pairs": untruncated_arm["N_pairs"],
                "pooled_auroc": untruncated_arm["pooled_auroc"],
                "rus1_length_row_recommendation": decision["recommendation"],
                "rus1_length_row_direction": decision["direction"],
                "rus1_length_row_rationale": decision["rationale"],
            }
        )

    if not cells:
        all_preconditions_passed = False

    return {
        "instrument": "rus3_within_question_sampler.v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_records": len(records),
        "total_cells": len(cells),
        "all_truncation_preconditions_passed": all_preconditions_passed,
        "cells": cells,
    }


def _normalize_answer(text: str) -> str:
    boxed = _BOXED_RE.findall(text)
    candidate = boxed[-1] if boxed else text
    return re.sub(r"\s+", " ", candidate.strip()).lower()


def grade_response(content: str, expected: str | None) -> bool:
    """Deterministic offline-testable grader when gold `expected` is provided."""
    if expected is None:
        return False
    norm_exp = _normalize_answer(expected)
    norm_got = _normalize_answer(content)
    if not norm_exp:
        return False
    return norm_exp == norm_got or norm_exp in norm_got.splitlines()[-1:]


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load question specs from JSON list or JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {path}")
        return [dict(item) for item in data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_sampling_plan(
    questions: Sequence[Mapping[str, Any]],
    *,
    role: str,
    suite: str,
    k_samples: int,
    temperature: float,
    n_predict: int,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Validate sampling parameters and build a dry-run / execution plan."""
    if k_samples < DEFAULT_K_SAMPLES:
        raise ValueError(f"RUS-3 requires k_samples >= {DEFAULT_K_SAMPLES}, got {k_samples}")
    if temperature <= 0.0:
        raise ValueError(f"RUS-3 requires non-zero temperature > 0.0, got {temperature}")
    if n_predict < 1:
        raise ValueError(f"n_predict must be >= 1, got {n_predict}")
    return {
        "mode": "dry_run",
        "window_confirmed_required_for_live": True,
        "network_calls": 0,
        "role": role,
        "suite": suite,
        "question_count": len(questions),
        "k_samples": k_samples,
        "planned_samples": len(questions) * k_samples,
        "temperature": r6(temperature),
        "n_predict": n_predict,
        "base_url": base_url,
        "model": model,
        "question_ids": [str(q["question_id"]) for q in questions],
    }


def run_live_sampling(
    questions: Sequence[Mapping[str, Any]],
    *,
    base_url: str,
    model: str,
    role: str,
    suite: str,
    k_samples: int = DEFAULT_K_SAMPLES,
    temperature: float = DEFAULT_TEMPERATURE,
    n_predict: int = DEFAULT_N_PREDICT,
    timeout: float = 300.0,
) -> list[dict[str, Any]]:
    """Run live repeated-sample inference; strictly gated by WINDOW_CONFIRMED=1."""
    require_window_confirmed()
    if not base_url:
        raise ValueError("base_url is required for live sampling")
    if k_samples < DEFAULT_K_SAMPLES:
        raise ValueError(f"RUS-3 requires k_samples >= {DEFAULT_K_SAMPLES}, got {k_samples}")
    if temperature <= 0.0:
        raise ValueError(f"RUS-3 requires non-zero temperature > 0.0, got {temperature}")
    if n_predict < 1:
        raise ValueError(f"n_predict must be >= 1, got {n_predict}")

    endpoint = base_url.rstrip("/") + "/chat/completions"
    records: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q["question_id"])
        q_suite = str(q.get("suite") or suite)
        prompt = str(q["prompt"])
        expected = q.get("expected")
        for idx in range(k_samples):
            body = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": n_predict,
                    "stream": False,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = str(message.get("content") or "")
            reasoning = extract_reasoning_trace(
                reasoning_content=message.get("reasoning_content"),
                content=content,
            )
            finish_reason = str(choice.get("finish_reason") or "unknown")
            usage = payload.get("usage") or {}
            tokens = int(usage.get("completion_tokens") or 0)
            passed = grade_response(content, str(expected) if expected is not None else None)
            records.append(
                build_sample_record(
                    question_id=qid,
                    role=role,
                    suite=q_suite,
                    sample_idx=idx,
                    temperature=temperature,
                    tokens_generated=tokens,
                    passed=passed,
                    finish_reason=finish_reason,
                    reasoning_trace=reasoning,
                )
            )
    return records


def generate_synthetic_mock_records(
    *,
    role: str = "architect_general",
    suite: str = "math",
    n_questions: int = 10,
    k_samples: int = 4,
    temperature: float = 0.7,
) -> list[dict[str, Any]]:
    """Generate deterministic offline mock records exercising mixed within-question signal."""
    records: list[dict[str, Any]] = []
    for q_idx in range(n_questions):
        qid = f"q{q_idx:02d}"
        for s_idx in range(k_samples):
            passed = (s_idx % 2) == 0
            tokens = 120 + q_idx * 10 + (0 if passed else 90 + s_idx * 15)
            trace = (
                "Step 1: parse the question constraints.\n"
                "Step 2: set up the equation.\n"
                "Wait, let me double-check the sign here.\n"
                "Step 3: simplify and conclude."
                if not passed
                else "Step 1: parse the question constraints.\n"
                "Step 2: factor directly.\n"
                "Step 3: evaluate boundary value.\n"
                "Step 4: state the exact answer."
            )
            records.append(
                build_sample_record(
                    question_id=qid,
                    role=role,
                    suite=suite,
                    sample_idx=s_idx,
                    temperature=temperature,
                    tokens_generated=tokens,
                    passed=passed,
                    finish_reason="stop",
                    reasoning_trace=trace,
                )
            )
    return records


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and emit a zero-inference sampling plan (offline).",
    )
    mode.add_argument(
        "--mock-records",
        type=Path,
        nargs="?",
        const=Path("__synthetic__"),
        default=None,
        help=(
            "Offline scoring mode: read JSONL records from PATH, or pass without PATH "
            "to evaluate deterministic synthetic mock records."
        ),
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Run live repeated-sample inference (strictly gated by WINDOW_CONFIRMED=1).",
    )
    parser.add_argument("--questions", type=Path, default=None, help="Questions JSON/JSONL path.")
    parser.add_argument("--role", default="architect_general")
    parser.add_argument("--suite", default="math")
    parser.add_argument("--k-samples", type=int, default=DEFAULT_K_SAMPLES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--n-predict", type=int, default=DEFAULT_N_PREDICT)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default="local")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--output-summary", type=Path, default=None)
    parser.add_argument("--min-untruncated", type=int, default=MIN_UNTRUNCATED_PER_QUESTION)
    parser.add_argument("--min-qualifying-questions", type=int, default=MIN_QUALIFYING_QUESTIONS)
    parser.add_argument("--min-qualifying-fraction", type=float, default=MIN_QUALIFYING_FRACTION)
    parser.add_argument("--min-mixed-questions", type=int, default=MIN_MIXED_QUESTIONS_FOR_KEEP)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.execute:
        require_window_confirmed()
        if not args.questions:
            sys.stderr.write("--questions is required with --execute\n")
            return 2
        if not args.base_url:
            sys.stderr.write("--base-url is required with --execute\n")
            return 2
        questions = load_questions(args.questions)
        records = run_live_sampling(
            questions,
            base_url=args.base_url,
            model=args.model,
            role=args.role,
            suite=args.suite,
            k_samples=args.k_samples,
            temperature=args.temperature,
            n_predict=args.n_predict,
            timeout=args.timeout,
        )
        if args.output_jsonl:
            write_sample_records(args.output_jsonl, records)
        summary = score_records(
            records,
            min_untruncated_per_question=args.min_untruncated,
            min_qualifying_questions=args.min_qualifying_questions,
            min_qualifying_fraction=args.min_qualifying_fraction,
            min_mixed_questions=args.min_mixed_questions,
        )
        if args.output_summary:
            args.output_summary.parent.mkdir(parents=True, exist_ok=True)
            args.output_summary.write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0 if summary["all_truncation_preconditions_passed"] else 2

    if args.dry_run:
        questions = (
            load_questions(args.questions)
            if args.questions is not None
            else [{"question_id": f"q{i:02d}", "prompt": f"Synthetic question {i}"} for i in range(10)]
        )
        plan = build_sampling_plan(
            questions,
            role=args.role,
            suite=args.suite,
            k_samples=args.k_samples,
            temperature=args.temperature,
            n_predict=args.n_predict,
            base_url=args.base_url,
            model=args.model,
        )
        plan["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if args.output_summary:
            args.output_summary.parent.mkdir(parents=True, exist_ok=True)
            args.output_summary.write_text(
                json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    # --mock-records offline path
    if str(args.mock_records) == "__synthetic__":
        records = generate_synthetic_mock_records(
            role=args.role,
            suite=args.suite,
            n_questions=10,
            k_samples=max(args.k_samples, MIN_UNTRUNCATED_PER_QUESTION),
            temperature=args.temperature,
        )
        drops: dict[str, int] = {}
        if args.output_jsonl:
            write_sample_records(args.output_jsonl, records)
    else:
        records, drops = load_sample_records(args.mock_records)
        if args.output_jsonl:
            write_sample_records(args.output_jsonl, records)

    summary = score_records(
        records,
        min_untruncated_per_question=args.min_untruncated,
        min_qualifying_questions=args.min_qualifying_questions,
        min_qualifying_fraction=args.min_qualifying_fraction,
        min_mixed_questions=args.min_mixed_questions,
    )
    summary["drops"] = drops
    summary["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.output_summary:
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["all_truncation_preconditions_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
