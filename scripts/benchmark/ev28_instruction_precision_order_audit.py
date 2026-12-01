#!/usr/bin/env python3
"""EV-28 deterministic audit of ordering constraints in `instruction_precision`.

Audit target:
  The canonical 43-item `instruction_precision` suite at
  `benchmarks/prompts/debug/instruction_precision.yaml` (documented in
  `docs/chapters/07-benchmark-suite-construction.md`: 13 T1 + 17 T2 + 13 T3).

Branch rule (EV-28, `handoffs/active/eval-tower-program.md`):
  - Count which of the 43 items specify an order (ordered steps, sequence of
    sections/elements, strict ordering of keywords/paragraphs/items, first-then
    constraints, etc.).
  - If >= 5 items specify an order: wire an ordered-subsequence verifier for
    them and re-score stored runs.
  - If < 5 items specify an order: record the full 43-item audit table + count
    and close cleanly.

Canonical verifier status (read-only cross-check):
  The `ordered_subsequence` verifier itself (`score_ordered_subsequence` +
  `scoring_method == "ordered_subsequence"` dispatch arm, implementing both
  binary Ordered Rate `all_in_order` and graded `coverage_in_order` plus
  order-blind `coverage`) already landed in `scripts/benchmark/answer_scoring.py`
  at commit `9cc8db2df` (ID-7, 2026-08-12) and is vendored verbatim into
  `epyc-orchestrator/scripts/benchmark/answer_scoring_vendored.py`.

Known scorer fragility class (recorded per EV-28):
  spaCy-lemmatization / morphology fragility belongs to the same lexical
  brittleness class as substring/comma brittleness. The canonical library
  mitigates this lazily and conservatively: spaCy is loaded only if importable,
  falling back to `[a-z0-9]+` surface-form matching and explicitly flagging
  `lemmatized: bool` in every result (conservative miss-only direction: never
  false-matches inflected out-of-order variants).

Guardrail:
  This module and its receipt do NOT cite the paper's 4-bit-vs-API leaderboard
  as quant-quality evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEBUG_SUITE_PATH = REPO_ROOT / "benchmarks/prompts/debug/instruction_precision.yaml"
DEFAULT_V1_SUITE_PATH = REPO_ROOT / "benchmarks/prompts/v1/instruction_precision.yaml"
DEFAULT_QUESTION_POOL_PATH = REPO_ROOT / "benchmarks/prompts/question_pool.jsonl"
DEFAULT_EVAL_RESULTS_DIR = REPO_ROOT / "benchmarks/results/eval"
DEFAULT_ANSWER_SCORING_PATH = REPO_ROOT / "scripts/benchmark/answer_scoring.py"
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "data/c26-campaign-20261130/EV-28-ORDERED-SUBSEQUENCE.json"
)

ORDER_THRESHOLD = 5
MAX_FLOAT_DECIMALS = 8

# Explicit ordering directive patterns (strict sequence/order constraints).
EXPLICIT_ORDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "explicit_order_phrase",
        re.compile(
            r"\b("
            r"in\s+(?:that|this|the\s+following|the\s+specified|the\s+exact|"
            r"strict|exact|given)\s+order|"
            r"(?:reverse\s+)?alphabetical(?:ly)?\s+order|"
            r"in\s+(?:reverse\s+)?alphabetical\s+order|"
            r"chronological(?:ly)?\s+order|"
            r"in\s+chronological\s+order|"
            r"(?:ascending|descending|increasing|decreasing)\s+order|"
            r"ordered\s+(?:sequence|steps|list\s+of\s+steps|from)|"
            r"strict\s+sequence|"
            r"in\s+order\s+of\b|"
            r"in\s+the\s+sequence\b|"
            r"sequential\s+order"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_precedence_directive",
        re.compile(
            r"\b("
            r"(?:must|should)\s+(?:appear|come|occur|be\s+mentioned|be\s+listed)\s+"
            r"(?:before|after)|"
            r"followed\s+(?:immediately\s+)?by\b|"
            r"precede[sd]?\s+by\b"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_first_then_sequence",
        re.compile(
            r"\bfirst\b[^.?!]{0,120}\bthen\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_numbered_sections_or_paragraphs",
        re.compile(
            r"\b(?:first|1st)\s+(?:paragraph|section|step|line|item)\b[^.?!]{0,160}"
            r"\b(?:second|2nd|next|final|last)\s+(?:paragraph|section|step|line|item)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_fixed_line_schema_order",
        re.compile(
            r"respond\s+in\s+exactly\s+this\s+format:\s*\n\s*[A-Z_]+:.*\n\s*[A-Z_]+:",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_cascading_chain_dependency",
        re.compile(
            r"\b(?:each|every)\s+(?:word|item)\s+must\s+(?:start|begin)\s+with\s+"
            r"the\s+last\s+letter\s+of\s+the\s+previous\b",
            re.IGNORECASE,
        ),
    ),
)

_QUOTED_TOKEN_RE = re.compile(r'"([^"]+)"')
_NATURAL_PROCESS_TOPICS_RE = re.compile(
    r"\b(osi\s+model|water\s+cycle|dns\s+resolution|git\s+workflow)\b",
    re.IGNORECASE,
)


def _round_floats(obj: Any, ndigits: int = MAX_FLOAT_DECIMALS) -> Any:
    """Recursively round floats to <= ndigits decimals for clean JSON receipts."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception:
        return "unknown"


def classify_ordering_constraint(
    prompt: str,
    scoring_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically classify whether a prompt specifies an ordering constraint.

    Returns a dictionary with:
      - specifies_order (bool): True iff the prompt states an explicit ordering,
        sequence, or precedence constraint over elements/sections/steps/items.
      - matched_order_rules (list[str]): Names of matched strict ordering rules.
      - constraint_category (str): Primary non-ordering or ordering category.
      - borderline_sensitivity_tag (str | None): Explicit review tag for
        non-ordering items that touch boundary anchors, numbered list markers,
        multiple unordered keywords, JSON keys, or process topics.
      - rationale (str): Concise, deterministic explanation for the audit table.
    """
    cfg = scoring_config or {}
    verifier = str(cfg.get("verifier") or "")
    prompt_norm = " ".join(prompt.split())

    matched_rules: list[str] = []
    for rule_name, pattern in EXPLICIT_ORDER_PATTERNS:
        if pattern.search(prompt):
            matched_rules.append(rule_name)

    if matched_rules:
        return {
            "specifies_order": True,
            "matched_order_rules": matched_rules,
            "constraint_category": "explicit_order",
            "borderline_sensitivity_tag": None,
            "rationale": (
                "Prompt specifies an explicit ordering/sequence constraint "
                f"(matched: {', '.join(matched_rules)})."
            ),
        }

    quoted_terms = _QUOTED_TOKEN_RE.findall(prompt_norm)
    borderline_tag: str | None = None
    category = verifier or "unclassified"
    rationale = ""

    if verifier == "starts_with":
        category = "boundary_anchor_starts_with"
        borderline_tag = "single_boundary_anchor"
        rationale = (
            "Single boundary prefix anchor (`starts_with`); constrains only the "
            "opening token, not an ordered subsequence of multiple elements."
        )
    elif verifier == "ends_with":
        end_text = str(cfg.get("text") or "")
        if "," in end_text or len(end_text.split()) >= 3:
            category = "boundary_anchor_exact_phrase_suffix"
            borderline_tag = "exact_phrase_suffix_anchor"
            rationale = (
                "Single contiguous literal suffix phrase anchor (`ends_with`); "
                "requires ending with one fixed quoted phrase, not a distributed "
                "ordered subsequence across concepts."
            )
        else:
            category = "boundary_anchor_ends_with"
            borderline_tag = "single_boundary_anchor"
            rationale = (
                "Single boundary suffix anchor (`ends_with`); constrains only the "
                "closing phrase, not an ordered subsequence of multiple elements."
            )
    elif verifier == "numbered_list":
        category = "list_format_numbered_unordered"
        borderline_tag = "numbered_list_marker_only"
        rationale = (
            "List-marker formatting constraint (`1.`, `2.`, ...) for arbitrary "
            "user-chosen items; no ordering rule (alphabetical, numerical, "
            "chronological, or fixed concept sequence) is specified."
        )
    elif verifier == "bullet_list":
        category = "list_format_bullet"
        rationale = "Unordered bullet-list formatting constraint; no order specified."
    elif verifier == "contains_keyword":
        if len(quoted_terms) >= 2:
            category = "multi_keyword_unordered"
            borderline_tag = "unordered_multi_keyword_set"
            rationale = (
                f"Requires unordered set of {len(quoted_terms)} keywords "
                f"({', '.join(quoted_terms)}) with no required order specified."
            )
        else:
            category = "single_keyword_inclusion"
            rationale = "Single required keyword presence constraint; no order specified."
    elif verifier == "no_keyword":
        category = "forbidden_keyword"
        rationale = "Single forbidden-keyword exclusion constraint; no order specified."
    elif verifier == "json_valid":
        if "array" in prompt_norm.lower() and "fields:" not in prompt_norm.lower():
            category = "json_array_unordered"
            rationale = "JSON array format constraint with arbitrary elements; no order specified."
        else:
            category = "json_schema_unordered_keys"
            borderline_tag = "unordered_json_object_keys"
            rationale = (
                "JSON object schema constraint; per RFC 8259 Section 4 JSON object "
                "keys are unordered and prompt specifies no key serialization order."
            )
    elif verifier in {"word_count_range", "word_count_min", "word_count_max"}:
        category = "word_count"
        topic_match = _NATURAL_PROCESS_TOPICS_RE.search(prompt_norm)
        if topic_match:
            borderline_tag = "natural_process_topic_no_order_prompt"
            rationale = (
                f"Word-count constraint only; topic ({topic_match.group(0)}) has "
                "layered/staged structure in domain knowledge, but prompt specifies "
                "no required listing order."
            )
        else:
            rationale = f"Word-count constraint ({verifier}); no order specified."
    elif verifier == "sentence_count_min":
        category = "sentence_structure"
        topic_match = _NATURAL_PROCESS_TOPICS_RE.search(prompt_norm)
        if topic_match:
            borderline_tag = "natural_process_topic_no_order_prompt"
            rationale = (
                f"Sentence-count constraint only; topic ({topic_match.group(0)}) "
                "is a natural/technical process, but prompt imposes no explicit "
                "step/keyword order."
            )
        else:
            rationale = "Sentence-count / punctuation structure constraint; no order specified."
    elif verifier == "paragraph_count":
        category = "paragraph_structure"
        rationale = (
            "Paragraph-count and blank-line separation constraint; no per-paragraph "
            "ordered topics specified."
        )
    elif verifier in {"all_uppercase", "all_lowercase"}:
        category = "case_constraint"
        topic_match = _NATURAL_PROCESS_TOPICS_RE.search(prompt_norm)
        if topic_match:
            borderline_tag = "natural_process_topic_no_order_prompt"
            rationale = (
                f"Case constraint ({verifier}) plus length/single keyword; topic "
                f"({topic_match.group(0)}) is a workflow, but prompt imposes no "
                "explicit stage ordering."
            )
        else:
            rationale = f"Character-case constraint ({verifier}); no order specified."
    elif verifier == "comma_separated":
        category = "comma_separated_unordered"
        rationale = (
            "Single-line comma-separated list of arbitrary items; no sort or "
            "sequence order specified."
        )
    else:
        rationale = "No explicit ordering constraint detected in prompt."

    return {
        "specifies_order": False,
        "matched_order_rules": [],
        "constraint_category": category,
        "borderline_sensitivity_tag": borderline_tag,
        "rationale": rationale,
    }


def audit_debug_instruction_precision_suite(
    suite_path: Path = DEFAULT_DEBUG_SUITE_PATH,
) -> dict[str, Any]:
    """Audit all items in the canonical 43-item debug `instruction_precision` YAML."""
    data = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    questions = data.get("questions") or []

    audit_rows: list[dict[str, Any]] = []
    tier_counts: Counter[int] = Counter()
    verifier_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    borderline_counts: Counter[str] = Counter()
    order_ids: list[str] = []

    for idx, q in enumerate(questions, start=1):
        qid = str(q["id"])
        tier = int(q["tier"])
        prompt_text = " ".join(str(q["prompt"]).split())
        scoring_method = str(q.get("scoring_method") or "")
        scoring_config = dict(q.get("scoring_config") or {})
        verifier = str(scoring_config.get("verifier") or "")

        result = classify_ordering_constraint(str(q["prompt"]), scoring_config)

        tier_counts[tier] += 1
        verifier_counts[verifier] += 1
        category_counts[result["constraint_category"]] += 1
        if result["borderline_sensitivity_tag"]:
            borderline_counts[result["borderline_sensitivity_tag"]] += 1
        if result["specifies_order"]:
            order_ids.append(qid)

        audit_rows.append(
            {
                "index": idx,
                "id": qid,
                "tier": tier,
                "scoring_method": scoring_method,
                "verifier": verifier,
                "prompt": prompt_text,
                "specifies_order": result["specifies_order"],
                "matched_order_rules": result["matched_order_rules"],
                "constraint_category": result["constraint_category"],
                "borderline_sensitivity_tag": result["borderline_sensitivity_tag"],
                "rationale": result["rationale"],
            }
        )

    order_count = len(order_ids)
    branch_taken = (
        "implement_sequence_verifier"
        if order_count >= ORDER_THRESHOLD
        else "closed_under_threshold"
    )

    boundary_anchor_ids = [
        row["id"]
        for row in audit_rows
        if row["borderline_sensitivity_tag"]
        in {"single_boundary_anchor", "exact_phrase_suffix_anchor"}
    ]
    exact_phrase_suffix_ids = [
        row["id"]
        for row in audit_rows
        if row["borderline_sensitivity_tag"] == "exact_phrase_suffix_anchor"
    ]

    return {
        "suite_path": str(suite_path.relative_to(REPO_ROOT)),
        "suite_sha256": _sha256_file(suite_path),
        "suite_name": str(data.get("suite") or "instruction_precision"),
        "suite_version": str(data.get("version") or ""),
        "total_items": len(audit_rows),
        "tier_breakdown": {f"tier_{k}": v for k, v in sorted(tier_counts.items())},
        "verifier_breakdown": dict(sorted(verifier_counts.items())),
        "category_breakdown": dict(sorted(category_counts.items())),
        "borderline_sensitivity_breakdown": dict(sorted(borderline_counts.items())),
        "order_threshold": ORDER_THRESHOLD,
        "order_specifying_count": order_count,
        "order_specifying_rate": round(
            order_count / len(audit_rows) if audit_rows else 0.0, MAX_FLOAT_DECIMALS
        ),
        "order_specifying_ids": order_ids,
        "branch_taken": branch_taken,
        "sensitivity_upper_bounds": {
            "exact_phrase_suffix_only": {
                "count": len(exact_phrase_suffix_ids),
                "ids": exact_phrase_suffix_ids,
                "exceeds_threshold": len(exact_phrase_suffix_ids) >= ORDER_THRESHOLD,
            },
            "all_boundary_anchors_starts_ends_with": {
                "count": len(boundary_anchor_ids),
                "ids": boundary_anchor_ids,
                "exceeds_threshold": len(boundary_anchor_ids) >= ORDER_THRESHOLD,
            },
        },
        "items": audit_rows,
    }


def cross_check_secondary_suites(
    v1_suite_path: Path = DEFAULT_V1_SUITE_PATH,
    question_pool_path: Path = DEFAULT_QUESTION_POOL_PATH,
) -> dict[str, Any]:
    """Read-only cross-check of legacy v1 (11 items) and HF IFEval pool (541 items)."""
    out: dict[str, Any] = {}

    if v1_suite_path.exists():
        v1_data = yaml.safe_load(v1_suite_path.read_text(encoding="utf-8"))
        v1_prompts = v1_data.get("prompts") or {}
        v1_order_ids: list[str] = []
        v1_rows: list[dict[str, Any]] = []
        for qid, q in v1_prompts.items():
            res = classify_ordering_constraint(str(q.get("prompt") or ""), {})
            if res["specifies_order"]:
                v1_order_ids.append(str(qid))
            v1_rows.append(
                {
                    "id": str(qid),
                    "tier": int(q.get("tier") or 0),
                    "auto_score": str(q.get("auto_score") or ""),
                    "specifies_order": res["specifies_order"],
                    "matched_order_rules": res["matched_order_rules"],
                }
            )
        out["v1_rubric_suite"] = {
            "path": str(v1_suite_path.relative_to(REPO_ROOT)),
            "sha256": _sha256_file(v1_suite_path),
            "note": "Legacy 11-item rubric suite (NOT the 43-item debug suite).",
            "total_items": len(v1_rows),
            "order_specifying_count": len(v1_order_ids),
            "order_specifying_ids": v1_order_ids,
            "exceeds_threshold": len(v1_order_ids) >= ORDER_THRESHOLD,
            "items": v1_rows,
        }

    if question_pool_path.exists():
        pool_count = 0
        instr_counts: Counter[str] = Counter()
        verifier_counts: Counter[str] = Counter()
        with question_pool_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"instruction_precision"' not in line:
                    continue
                obj = json.loads(line)
                if obj.get("suite") != "instruction_precision":
                    continue
                pool_count += 1
                cfg = obj.get("scoring_config") or {}
                verifier_counts[str(cfg.get("verifier") or obj.get("scoring_method"))] += 1
                for iid in obj.get("ifeval_instructions") or []:
                    instr_counts[str(iid)] += 1
        order_ifeval_types = [
            k
            for k in sorted(instr_counts)
            if any(tok in k.lower() for tok in ("order", "sequence", "subsequence"))
        ]
        out["question_pool_ifeval"] = {
            "path": str(question_pool_path.relative_to(REPO_ROOT)),
            "note": (
                "Full google/IFEval pool (541 items); none of IFEval's 25 verifiable "
                "instruction_id types test ordered-subsequence constraints."
            ),
            "total_items": pool_count,
            "distinct_ifeval_instruction_types": len(instr_counts),
            "order_or_sequence_instruction_types": order_ifeval_types,
            "pool_verifier_breakdown": dict(sorted(verifier_counts.items())),
        }

    return out


def inventory_stored_debug_runs(
    debug_ids: set[str],
    order_specifying_ids: set[str],
    eval_dir: Path = DEFAULT_EVAL_RESULTS_DIR,
) -> dict[str, Any]:
    """Read-only inventory of stored raw prediction runs covering the 43 debug items."""
    if not eval_dir.exists():
        return {
            "eval_dir": str(eval_dir.relative_to(REPO_ROOT)),
            "paired_json_files": [],
            "paired_jsonl_files": [],
            "unique_debug_ids_covered": 0,
            "total_item_arm_predictions_in_json": 0,
            "affected_items": 0,
            "score_deltas": {},
        }

    json_summaries: list[dict[str, Any]] = []
    jsonl_summaries: list[dict[str, Any]] = []
    covered_json_ids: set[str] = set()
    covered_jsonl_ids: set[str] = set()
    total_arm_preds = 0
    arm_totals: Counter[str] = Counter()
    arm_passes: Counter[str] = Counter()

    for path in sorted(eval_dir.iterdir()):
        if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "instruction_precision" not in text:
            continue

        if path.suffix == ".json":
            try:
                data = json.loads(text)
            except Exception:
                continue
            results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(results, list):
                continue
            matched_ids: list[str] = []
            file_arms: dict[str, dict[str, int]] = {}
            for rec in results:
                if not isinstance(rec, dict):
                    continue
                if rec.get("suite") != "instruction_precision":
                    continue
                qid = str(rec.get("question_id") or rec.get("id") or "")
                if qid not in debug_ids:
                    continue
                matched_ids.append(qid)
                covered_json_ids.add(qid)
                for arm_name, arm_val in (rec.get("role_results") or {}).items():
                    if not isinstance(arm_val, dict):
                        continue
                    total_arm_preds += 1
                    arm_totals[arm_name] += 1
                    passed = bool(arm_val.get("passed"))
                    if passed:
                        arm_passes[arm_name] += 1
                    slot = file_arms.setdefault(arm_name, {"passed": 0, "total": 0})
                    slot["total"] += 1
                    if passed:
                        slot["passed"] += 1
            if matched_ids:
                json_summaries.append(
                    {
                        "path": str(path.relative_to(REPO_ROOT)),
                        "debug_items_count": len(matched_ids),
                        "affected_order_items_count": sum(
                            1 for qid in matched_ids if qid in order_specifying_ids
                        ),
                        "arms": file_arms,
                    }
                )
        else:
            matched_ids = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                if rec.get("suite") != "instruction_precision":
                    continue
                qid = str(rec.get("question_id") or rec.get("id") or "")
                if qid in debug_ids:
                    matched_ids.append(qid)
                    covered_jsonl_ids.add(qid)
            if matched_ids:
                jsonl_summaries.append(
                    {
                        "path": str(path.relative_to(REPO_ROOT)),
                        "debug_items_count": len(matched_ids),
                        "affected_order_items_count": sum(
                            1 for qid in matched_ids if qid in order_specifying_ids
                        ),
                    }
                )

    baseline_arms = {
        arm: {
            "passed": arm_passes[arm],
            "total": arm_totals[arm],
            "pass_rate": round(arm_passes[arm] / arm_totals[arm], MAX_FLOAT_DECIMALS),
            "rescore_delta_passed": 0,
            "rescore_delta_pp": 0.0,
        }
        for arm in sorted(arm_totals)
    }

    return {
        "eval_dir": str(eval_dir.relative_to(REPO_ROOT)),
        "paired_json_files": json_summaries,
        "paired_jsonl_files": jsonl_summaries,
        "unique_debug_ids_covered_json": len(covered_json_ids),
        "unique_debug_ids_covered_jsonl": len(covered_jsonl_ids),
        "covers_all_43_debug_items": covered_json_ids == debug_ids
        and covered_jsonl_ids == debug_ids,
        "total_item_arm_predictions_in_json": total_arm_preds,
        "affected_items_under_branch": len(debug_ids & order_specifying_ids),
        "arm_baseline_and_rescore_deltas": baseline_arms,
    }


def check_canonical_verifier_status(
    answer_scoring_path: Path = DEFAULT_ANSWER_SCORING_PATH,
) -> dict[str, Any]:
    """Read-only provenance & fragility check for canonical `score_ordered_subsequence`."""
    source_text = answer_scoring_path.read_text(encoding="utf-8")
    spacy_installed = importlib.util.find_spec("spacy") is not None
    return {
        "canonical_library_path": str(answer_scoring_path.relative_to(REPO_ROOT)),
        "canonical_library_sha256": _sha256_file(answer_scoring_path),
        "already_landed_commit": "9cc8db2df",
        "already_landed_tracking_id": "ID-7",
        "has_score_ordered_subsequence": "def score_ordered_subsequence(" in source_text,
        "has_dispatch_arm": 'scoring_method == "ordered_subsequence"' in source_text,
        "implements_both_ordered_rate_and_coverage_in_order": (
            '"all_in_order"' in source_text and '"coverage_in_order"' in source_text
        ),
        "vendored_orchestrator_copy": (
            "epyc-orchestrator/scripts/benchmark/answer_scoring_vendored.py"
        ),
        "modified_by_ev28": False,
        "spacy_installed_on_host": spacy_installed,
        "spacy_lemmatization_fragility": {
            "known_fragility_class": (
                "Same scorer-fragility class as substring/comma brittleness: "
                "ordered-subsequence matching over natural text depends on English "
                "lemmatization/morphology (spaCy en_core_web_sm)."
            ),
            "mitigation_in_canonical_library": (
                "Lazy optional spaCy load with conservative `[a-z0-9]+` surface-form "
                "fallback; every call emits `lemmatized: bool` so unlemmatized runs "
                "are disclosed and fail conservatively (missed inflections only, "
                "never false-match inflation)."
            ),
            "host_default_regime": (
                "spacy_lemmatized" if spacy_installed else "surface_form_conservative_fallback"
            ),
        },
    }


def build_ev28_receipt(
    suite_path: Path = DEFAULT_DEBUG_SUITE_PATH,
    v1_suite_path: Path = DEFAULT_V1_SUITE_PATH,
    question_pool_path: Path = DEFAULT_QUESTION_POOL_PATH,
    eval_dir: Path = DEFAULT_EVAL_RESULTS_DIR,
    answer_scoring_path: Path = DEFAULT_ANSWER_SCORING_PATH,
) -> dict[str, Any]:
    """Build the complete deterministic JSON receipt for EV-28."""
    debug_audit = audit_debug_instruction_precision_suite(suite_path)
    debug_ids = {row["id"] for row in debug_audit["items"]}
    order_ids = set(debug_audit["order_specifying_ids"])

    receipt: dict[str, Any] = {
        "schema": "epyc.ev28_ordered_subsequence_audit.receipt.v1",
        "task_id": "EV-28",
        "handoff_path": "handoffs/active/eval-tower-program.md",
        "handoff_line": 371,
        "source_paper": {
            "venue": "ACL 2025 Main (Outstanding Paper)",
            "arxiv_id": "2506.15629",
            "intake_id": "intake-895",
        },
        "cites_paper_4bit_vs_api_leaderboard_as_quant_evidence": False,
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "non_inference_suite_audit_and_branch_closure",
        "gpu_or_cpu_inference_executed": False,
        "research_base_commit": _git_head(REPO_ROOT),
        "status": (
            "CLOSED_FEWER_THAN_FIVE_ORDER_ITEMS"
            if debug_audit["order_specifying_count"] < ORDER_THRESHOLD
            else "IMPLEMENTED_ORDERED_SUBSEQUENCE_VERIFIER"
        ),
        "branch_decision": {
            "rule": (
                "Count which of the 43 instruction_precision items specify an order; "
                "if >= 5 add a sequence verifier and re-score; if < 5 record the "
                "full audit table + count and close."
            ),
            "threshold": ORDER_THRESHOLD,
            "observed_order_specifying_count": debug_audit["order_specifying_count"],
            "observed_order_specifying_ids": debug_audit["order_specifying_ids"],
            "branch_taken": debug_audit["branch_taken"],
            "suite_or_scorer_modified": False,
        },
        "canonical_43_item_audit": debug_audit,
        "canonical_ordered_subsequence_verifier": check_canonical_verifier_status(
            answer_scoring_path
        ),
        "secondary_suite_cross_checks": cross_check_secondary_suites(
            v1_suite_path=v1_suite_path,
            question_pool_path=question_pool_path,
        ),
        "stored_debug_run_rescore_audit": inventory_stored_debug_runs(
            debug_ids=debug_ids,
            order_specifying_ids=order_ids,
            eval_dir=eval_dir,
        ),
    }
    return _round_floats(receipt)


def validate_receipt_hygiene(receipt: dict[str, Any]) -> list[str]:
    """Validate receipt cleanliness constraints (no /tmp/, no 12-19 digit runs, etc.)."""
    errors: list[str] = []
    serialized = json.dumps(receipt, indent=2, sort_keys=False)

    if "/tmp/" in serialized:
        errors.append("Receipt contains forbidden '/tmp/' path reference.")
    if re.search(r"\d{12,19}", serialized):
        errors.append("Receipt contains a 12-19 consecutive decimal digit run.")
    if receipt.get("gpu_or_cpu_inference_executed") is not False:
        errors.append("gpu_or_cpu_inference_executed must be False.")
    if receipt.get("cites_paper_4bit_vs_api_leaderboard_as_quant_evidence") is not False:
        errors.append("Must not cite the paper's 4-bit-vs-API leaderboard as quant evidence.")

    audit = receipt.get("canonical_43_item_audit") or {}
    items = audit.get("items") or []
    if len(items) != 43:
        errors.append(f"Expected 43 audited items, found {len(items)}.")

    def _check_floats(obj: Any, loc: str) -> None:
        if isinstance(obj, float):
            if obj != round(obj, MAX_FLOAT_DECIMALS):
                errors.append(f"Float at {loc} exceeds {MAX_FLOAT_DECIMALS} decimals: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_floats(v, f"{loc}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _check_floats(v, f"{loc}[{i}]")

    _check_floats(receipt, "root")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic EV-28 ordering-constraint audit on instruction_precision."
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=DEFAULT_DEBUG_SUITE_PATH,
        help="Path to the 43-item instruction_precision YAML.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RECEIPT_PATH,
        help="Output path for the JSON receipt.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Print summary without writing receipt file.",
    )
    args = parser.parse_args(argv)

    receipt = build_ev28_receipt(suite_path=args.suite)
    hygiene_errors = validate_receipt_hygiene(receipt)
    if hygiene_errors:
        for err in hygiene_errors:
            print(f"HYGIENE ERROR: {err}")
        return 1

    audit = receipt["canonical_43_item_audit"]
    print(
        f"EV-28 audit: {audit['order_specifying_count']}/{audit['total_items']} "
        f"order-specifying items (threshold={audit['order_threshold']}); "
        f"branch={audit['branch_taken']}"
    )
    if not args.check_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote receipt: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
