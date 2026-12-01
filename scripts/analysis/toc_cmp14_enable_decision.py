#!/usr/bin/env python3
"""TOC-CMP-14 Compaction-Quality Flag-Set Enable Decision Package Generator.

Reproducible read-only audit of the Context-Folding / compaction-quality flag set
in ``epyc-orchestrator`` and retained ``CF-3c`` / ``TOC-CMP-4`` receipts in
``epyc-root`` and ``epyc-inference-research``.

Produces a structured 4-option operator decision package (Options A-D matching
``handoffs/active/routing-and-optimization-index.md`` ``RTG-08`` and
``handoffs/active/context-and-token-economy.md`` ``TOC-CMP-14``):
  - Option A: Defer / Hold all compaction-quality flags OFF
  - Option B: Flip destructive compaction flags ON live
  - Option C: Enable non-mutating ``compaction_shadow`` (already landed in
    ``235188cd``) under controlled conditions
  - Option D: Offline replay over stored session logs / trajectories

Zero GPU touches, zero live inference, zero edits to ``epyc-orchestrator`` or
``epyc-root``.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml

DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_OUTPUT_JSON = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "TOC-CMP-14-ENABLE-DECISION.json"
)

COMPACTION_QUALITY_FLAG_SET: tuple[str, ...] = (
    "two_level_condensation",
    "segment_cache_dedup",
    "helpfulness_scoring",
    "process_reward_telemetry",
    "role_aware_compaction",
    "compaction_shadow",
)

RELATED_SESSION_AND_COMPACTION_FLAGS: tuple[str, ...] = (
    "session_log",
    "session_compaction",
    "session_scratchpad",
    "session_log_verbatim",
    "context_arm_ab",
    "session_compaction_llm_index",
    "compaction_failed_action_ledger",
    "context_compression",
)

_MONITOR_KEY_TERMS: tuple[str, ...] = (
    "CompactionQualityMonitor",
    "compaction_quality_monitor",
    "compaction_shadow_stubs",
)


@dataclass(frozen=True)
class FeatureRegistryEntry:
    """Parsed FeatureSpec row from ``epyc-orchestrator/src/features.py``."""

    name: str
    default_test: bool
    default_prod: bool
    env_var: str
    description: str
    dependencies: tuple[str, ...]
    line_number: int


@dataclass(frozen=True)
class CallSiteMatch:
    """Single source/test reference to a flag or monitor symbol."""

    rel_path: str
    line_number: int
    snippet: str


@dataclass(frozen=True)
class FlagAuditRecord:
    """Complete live inventory record for one audited flag."""

    name: str
    group: str
    default_test: bool
    default_prod: bool
    env_var: str
    prefixed_env_var: str
    legacy_env_var: str
    description: str
    declared_dependencies: tuple[str, ...]
    spec_yaml_posture: Any
    prod_wave_override: bool | None
    runtime_flags_json_override: dict[str, Any] | None
    effective_prod_intent: bool
    prompt_mutation_risk: str
    behavior_summary: str
    source_call_sites: tuple[CallSiteMatch, ...]
    test_call_sites: tuple[CallSiteMatch, ...]


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def parse_feature_registry(features_py: Path) -> dict[str, FeatureRegistryEntry]:
    """Parse ``_FEATURE_REGISTRY`` from ``src/features.py`` using AST (no import side effects)."""
    source = features_py.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(features_py))
    entries: dict[str, FeatureRegistryEntry] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id != "_FEATURE_REGISTRY" or not isinstance(node.value, ast.Tuple):
                continue
            for elt in node.value.elts:
                if not isinstance(elt, ast.Call):
                    continue
                func_name = (
                    elt.func.id
                    if isinstance(elt.func, ast.Name)
                    else getattr(elt.func, "attr", "")
                )
                if func_name != "FeatureSpec":
                    continue
                def _safe_lit(expr: ast.expr, default: Any = None) -> Any:
                    try:
                        return ast.literal_eval(expr)
                    except (ValueError, TypeError):
                        return default

                pos = [_safe_lit(a) for a in elt.args]
                kw = {
                    k.arg: _safe_lit(k.value)
                    for k in elt.keywords
                    if k.arg is not None
                }
                name = kw.get("name", pos[0])
                default_test = bool(kw.get("default_test", pos[1]))
                default_prod = bool(kw.get("default_prod", pos[2]))
                env_var = str(kw.get("env_var", pos[3]))
                description = str(
                    kw.get("description", pos[4] if len(pos) > 4 else "")
                )
                deps_raw = kw.get(
                    "dependencies", pos[5] if len(pos) > 5 else ()
                )
                deps = tuple(str(d) for d in (deps_raw or ()))
                entries[name] = FeatureRegistryEntry(
                    name=name,
                    default_test=default_test,
                    default_prod=default_prod,
                    env_var=env_var,
                    description=description,
                    dependencies=deps,
                    line_number=elt.lineno,
                )
    return entries


def parse_validate_checked_flags(features_py: Path) -> set[str]:
    """Inspect ``Features.validate()`` to see which flags have enforced runtime dependency checks."""
    source = features_py.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(features_py))
    checked: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "validate":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                ):
                    checked.add(sub.attr)
    return checked


def parse_prod_wave_overrides(stack_py: Path) -> dict[str, bool]:
    """Parse ``PRODUCTION_FEATURE_WAVE_OVERRIDES`` dict from ``orchestrator_stack.py``."""
    if not stack_py.is_file():
        return {}
    source = stack_py.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(stack_py))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "PRODUCTION_FEATURE_WAVE_OVERRIDES"
            and node.value is not None
        ):
            val = ast.literal_eval(node.value)
            return {str(k): bool(v) for k, v in val.items()}
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "PRODUCTION_FEATURE_WAVE_OVERRIDES"
                ):
                    val = ast.literal_eval(node.value)
                    return {str(k): bool(v) for k, v in val.items()}
    return {}


def parse_runtime_flags_spec(spec_yaml: Path) -> dict[str, Any]:
    """Parse ``orchestration/runtime_flags.spec.yaml`` flags map."""
    if not spec_yaml.is_file():
        return {}
    raw = yaml.safe_load(spec_yaml.read_text(encoding="utf-8")) or {}
    flags = raw.get("flags") or {}
    return dict(flags) if isinstance(flags, dict) else {}


def parse_runtime_flags_json(runtime_json: Path) -> dict[str, dict[str, Any]]:
    """Parse ``orchestration/runtime_flags.json`` live override snapshot."""
    if not runtime_json.is_file():
        return {}
    raw = json.loads(runtime_json.read_text(encoding="utf-8"))
    flags = raw.get("flags") or {}
    return {
        str(k): dict(v)
        for k, v in flags.items()
        if isinstance(v, dict)
    }


def _scan_call_sites(
    root: Path,
    subdirs: tuple[str, ...],
    symbol: str,
    exclude_files: tuple[str, ...] = (),
) -> tuple[CallSiteMatch, ...]:
    pattern = re.compile(rf"\b{re.escape(symbol)}\b")
    matches: list[CallSiteMatch] = []
    for sub in subdirs:
        base = root / sub
        if not base.exists():
            continue
        for py_path in sorted(base.rglob("*.py")):
            rel = py_path.relative_to(root).as_posix()
            if rel in exclude_files:
                continue
            try:
                lines = py_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines, start=1):
                if pattern.search(line):
                    clean_snippet = line.strip()[:160].replace("/tmp/", "<ephemeral_tmp>/")
                    matches.append(
                        CallSiteMatch(
                            rel_path=rel,
                            line_number=idx,
                            snippet=clean_snippet,
                        )
                    )
    return tuple(matches)


def _flag_behavior_metadata(name: str) -> tuple[str, str]:
    table: dict[str, tuple[str, str]] = {
        "two_level_condensation": (
            "HIGH_PROMPT_PATH_SWITCH",
            "Replaces per-2-turn re-summarization in _maybe_refresh_session_summary with "
            "_refresh_two_level_summary (granular blocks + consolidate_segment + "
            "[Session History — Two-Level] prompt formatting). Required gate to reach all "
            "other CF-3c/compaction-quality branches; forbidden confounder in context_arm_ab.",
        ),
        "segment_cache_dedup": (
            "LOW_CACHE_WITHIN_TWO_LEVEL",
            "Within _refresh_two_level_summary, hashes pending_granular_blocks via SegmentCache "
            "to skip duplicate consolidate_segment LLM calls.",
        ),
        "helpfulness_scoring": (
            "HIGH_DESTRUCTIVE_COMPACTION_GATE",
            "Within _refresh_two_level_summary (when len(consolidated_segments) > 4 and "
            "role_aware_compaction is ON and compaction_shadow is OFF), gates overwriting "
            "seg.consolidated with '[Compacted] {first_sentence}', altering rendered prompts.",
        ),
        "process_reward_telemetry": (
            "LOW_METADATA_ONLY",
            "Within _refresh_two_level_summary, computes RewardSignals via "
            "compute_reward_signals(seg_records) and stores segment.reward_signals without "
            "mutating rendered prompt text.",
        ),
        "role_aware_compaction": (
            "HIGH_DESTRUCTIVE_COMPACTION_GATE",
            "Within _refresh_two_level_summary (when len(consolidated_segments) > 4 and "
            "helpfulness_scoring is ON and compaction_shadow is OFF), selects per-role "
            "CompactionProfile and overwrites seg.consolidated with '[Compacted] ...' stubs; "
            "also creates CompactionQualityMonitor inside the overwrite branch.",
        ),
        "compaction_shadow": (
            "NONE_WHEN_ISOLATED_BUT_REQUIRES_TWO_LEVEL",
            "RTG-08 Option C non-mutating shadow (235188cd): computes CompactionProfile + "
            "segment_helpfulness, populates TaskState.compaction_shadow_stubs (never rendered), "
            "creates CompactionQualityMonitor, and counts hypothetical reference misses without "
            "writing seg.consolidated (wins even if role_aware_compaction/helpfulness_scoring "
            "are ON). Still unreachable unless two_level_condensation=True and session_log=True.",
        ),
        "session_log": (
            "MODERATE_PREREQUISITE",
            "Initializes TaskState.session_log_path and records TurnRecord entries; "
            "_maybe_refresh_session_summary exits early if session_log_path or "
            "session_log_records is empty. Currently overridden to false in live runtime_flags.json.",
        ),
        "session_compaction": (
            "HIGH_CONTEXT_COMPACTION",
            "Enables TaskState.context index/spill compaction in src/graph/compaction.py "
            "(separate path from _refresh_two_level_summary; forbidden confounder in context_arm_ab).",
        ),
        "session_scratchpad": (
            "MODERATE_LEGACY_SUMMARY_ADDON",
            "Extracts semantic insights in legacy per-2-turn worker summary path and injects "
            "[Key Insights] in _session_log_prompt_block; forbidden confounder in context_arm_ab.",
        ),
        "session_log_verbatim": (
            "LOW_AUDIT_CAPTURE_UNLESS_AB",
            "Records verbatim turn output/error via context_arm_ab.record_turn; prerequisite for "
            "context_arm_ab.",
        ),
        "context_arm_ab": (
            "HIGH_EXPERIMENT_ROUTER",
            "Routes _session_log_prompt_block to context_arm_ab.render (TOC-CMP-4 / CF-AB-1 arms) "
            "and returns early from _maybe_refresh_session_summary. Explicitly rejects "
            "two_level_condensation, session_compaction, session_scratchpad, tool_result_clearing.",
        ),
        "session_compaction_llm_index": (
            "MODERATE_COMPACTION_INDEX",
            "Uses worker_general LLM compaction index inside src/graph/compaction.py; forbidden "
            "confounder in context_arm_ab.",
        ),
        "compaction_failed_action_ledger": (
            "MODERATE_COMPACTION_INTEGRITY",
            "HAR-COMPACT-LEDGER-1: preserves failed tool-call lines and pinned pointers across "
            "src/graph/compaction.py compaction.",
        ),
        "context_compression": (
            "MODERATE_V1_HISTORY_COMPRESSION",
            "B2 protected-zone context compression on /v1/chat/completions history (>8 messages).",
        ),
    }
    return table.get(name, ("UNKNOWN", ""))


def audit_compaction_flags(orch_root: Path) -> dict[str, Any]:
    """Inventory all compaction-quality flags and prerequisites against live orchestrator code."""
    features_py = orch_root / "src" / "features.py"
    spec_yaml = orch_root / "orchestration" / "runtime_flags.spec.yaml"
    runtime_json = orch_root / "orchestration" / "runtime_flags.json"
    stack_py = orch_root / "scripts" / "server" / "orchestrator_stack.py"

    registry = parse_feature_registry(features_py)
    validate_checked = parse_validate_checked_flags(features_py)
    prod_overrides = parse_prod_wave_overrides(stack_py)
    spec_flags = parse_runtime_flags_spec(spec_yaml)
    live_json_flags = parse_runtime_flags_json(runtime_json)

    records: list[dict[str, Any]] = []
    for group_name, names in (
        ("compaction_quality_set", COMPACTION_QUALITY_FLAG_SET),
        ("related_session_and_ab_flags", RELATED_SESSION_AND_COMPACTION_FLAGS),
    ):
        for name in names:
            entry = registry.get(name)
            if entry is None:
                raise KeyError(f"Expected flag {name!r} missing from {features_py}")
            prod_wave = prod_overrides.get(name)
            effective_prod = prod_wave if prod_wave is not None else entry.default_prod
            risk, summary = _flag_behavior_metadata(name)
            src_sites = _scan_call_sites(
                orch_root,
                ("src",),
                name,
                exclude_files=("src/features.py",),
            )
            test_sites = _scan_call_sites(orch_root, ("tests",), name)
            rec = FlagAuditRecord(
                name=name,
                group=group_name,
                default_test=entry.default_test,
                default_prod=entry.default_prod,
                env_var=entry.env_var,
                prefixed_env_var=f"ORCHESTRATOR_FEATURE_{entry.env_var}",
                legacy_env_var=f"ORCHESTRATOR_{entry.env_var}",
                description=entry.description,
                declared_dependencies=entry.dependencies,
                spec_yaml_posture=spec_flags.get(name),
                prod_wave_override=prod_wave,
                runtime_flags_json_override=live_json_flags.get(name),
                effective_prod_intent=effective_prod,
                prompt_mutation_risk=risk,
                behavior_summary=summary,
                source_call_sites=src_sites,
                test_call_sites=test_sites,
            )
            rec_dict = asdict(rec)
            rec_dict["features_py_line"] = entry.line_number
            rec_dict["enforced_in_features_validate"] = name in validate_checked
            rec_dict["source_call_site_count"] = len(src_sites)
            rec_dict["test_call_site_count"] = len(test_sites)
            records.append(rec_dict)

    monitor_sites = {
        sym: [asdict(m) for m in _scan_call_sites(orch_root, ("src", "tests"), sym)]
        for sym in _MONITOR_KEY_TERMS
    }

    # Check context_arm_ab confounder exclusion list from AST / source
    context_arm_ab_py = orch_root / "src" / "graph" / "context_arm_ab.py"
    context_arm_conflicts: list[str] = []
    if context_arm_ab_py.is_file():
        ab_src = context_arm_ab_py.read_text(encoding="utf-8")
        m = re.search(r"conflicts\s*=\s*\[name\s+for\s+name\s+in\s*\(([^)]+)\)", ab_src, re.S)
        if m:
            context_arm_conflicts = re.findall(r"['\"]([a-zA-Z0-9_]+)['\"]", m.group(1))

    session_summary_py = orch_root / "src" / "graph" / "session_summary.py"
    ss_lines = session_summary_py.read_text(encoding="utf-8").splitlines()
    gate_lines = {
        "context_arm_ab_early_return": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "context_arm_ab is True" in ln), None
        ),
        "session_log_empty_guard": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "not state.session_log_path or not state.session_log_records" in ln),
            None,
        ),
        "two_level_condensation_branch": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "_get_features().two_level_condensation" in ln),
            None,
        ),
        "segment_cache_dedup_branch": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "_get_features().segment_cache_dedup" in ln),
            None,
        ),
        "process_reward_telemetry_branch": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "_get_features().process_reward_telemetry" in ln),
            None,
        ),
        "compaction_shadow_gate": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "shadow = _get_features().compaction_shadow" in ln),
            None,
        ),
        "min_segments_gt_4_gate": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "len(state.consolidated_segments) > 4" in ln),
            None,
        ),
        "helpfulness_scoring_gate": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "_get_features().helpfulness_scoring or shadow" in ln),
            None,
        ),
        "monitor_construction_line": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "CompactionQualityMonitor()" in ln),
            None,
        ),
        "reference_miss_audit_line": next(
            (i + 1 for i, ln in enumerate(ss_lines) if "record_reference_miss()" in ln),
            None,
        ),
    }

    return {
        "orchestrator_root": str(orch_root),
        "orchestrator_head": _git_head(orch_root),
        "compaction_quality_flag_count": len(COMPACTION_QUALITY_FLAG_SET),
        "flags": records,
        "session_summary_gate_lines": gate_lines,
        "context_arm_ab_confounders": context_arm_conflicts,
        "monitor_and_shadow_symbol_sites": monitor_sites,
        "structural_findings": {
            "all_6_compaction_quality_flags_default_off_test_and_prod": all(
                not r["default_test"] and not r["default_prod"]
                for r in records
                if r["group"] == "compaction_quality_set"
            ),
            "none_in_production_feature_wave_overrides": all(
                r["prod_wave_override"] is None
                for r in records
                if r["group"] == "compaction_quality_set"
            ),
            "all_spec_yaml_baseline": all(
                r["spec_yaml_posture"] == "baseline"
                for r in records
                if r["group"] == "compaction_quality_set"
            ),
            "live_runtime_flags_json_disables_session_log": (
                live_json_flags.get("session_log", {}).get("value") is False
            ),
            "compaction_shadow_dependency_enforced_in_validate": (
                "compaction_shadow" in validate_checked
            ),
            "two_level_condensation_conflicts_with_toc_cmp4_context_arm_ab": (
                "two_level_condensation" in context_arm_conflicts
            ),
            "telemetry_export_sink_beyond_log_and_checkpoint_present": False,
        },
    }


def collect_retained_receipts(
    workspace_root: Path,
    research_root: Path,
) -> dict[str, Any]:
    """Collect verified hashes and facts from TOC-CMP-4 and CF-3c retained receipts."""
    toc_cmp4_path = (
        research_root
        / "data"
        / "c26-campaign-20261130"
        / "TOC-CMP-4-PREREGISTRATION.json"
    )
    toc_cmp4_summary: dict[str, Any] = {"present": toc_cmp4_path.is_file()}
    if toc_cmp4_path.is_file():
        raw = json.loads(toc_cmp4_path.read_text(encoding="utf-8"))
        toc_cmp4_summary.update(
            {
                "path": str(toc_cmp4_path),
                "sha256": _sha256_file(toc_cmp4_path),
                "schema": raw.get("schema"),
                "preregistered_design": raw.get("preregistered_design"),
            }
        )

    cf3c_docs = (
        ("cf3c_pilot", "docs/research/cf3c-pilot-results-20261118.md"),
        ("cf3c_active_and_task", "docs/research/cf3c-active-and-task-results-20261118.md"),
        ("cf3c_task_suite_r2", "docs/research/cf3c-task-suite-results-20261118.md"),
        ("cf3c_binding_qualification", "docs/research/cf3c-binding-qualification-20261119.md"),
    )
    cf3c_receipts: list[dict[str, Any]] = []
    for key, rel in cf3c_docs:
        p = workspace_root / rel
        entry: dict[str, Any] = {"id": key, "rel_path": rel, "present": p.is_file()}
        if p.is_file():
            entry["sha256"] = _sha256_file(p)
            first_line = p.read_text(encoding="utf-8").splitlines()[0]
            entry["title"] = first_line.lstrip("# ").strip()
        cf3c_receipts.append(entry)

    return {
        "toc_cmp4_preregistration": toc_cmp4_summary,
        "cf3c_retained_receipts": cf3c_receipts,
        "cf3c_evidence_scope_note": (
            "Retained CF-3c pilot (18/18 cells), active-evidence (18/18), task-level (18/18), "
            "task-suite r2 (24/24 with 0 A1/A2 activations), and binding qualification "
            "(cf3c-binding-20261119 FAIL on missing native recovery witness, 0 official cells) "
            "exercised observation-masking/history-retention arms (A0, A1-k4/8/12, A2, A3). "
            "Zero retained CF-3c runs exercised two_level_condensation, role_aware_compaction, "
            "helpfulness_scoring, compaction_shadow, or CompactionQualityMonitor in live traffic."
        ),
    }


def build_decision_options(flag_audit: dict[str, Any]) -> dict[str, Any]:
    """Construct the 4-option operator decision package (Options A-D for RTG-08 / TOC-CMP-14)."""
    gate_lines = flag_audit["session_summary_gate_lines"]
    findings = flag_audit["structural_findings"]

    options = [
        {
            "option_id": "A",
            "title": "Defer — hold all compaction-quality flags OFF (interim safe posture)",
            "flag_settings": {
                "two_level_condensation": False,
                "segment_cache_dedup": False,
                "helpfulness_scoring": False,
                "process_reward_telemetry": False,
                "role_aware_compaction": False,
                "compaction_shadow": False,
            },
            "runtime_behavior_change": False,
            "telemetry_yield": "none (CompactionQualityMonitor remains unconstructed in live runs)",
            "toc_cmp4_interaction": (
                "Fully compatible: keeps two_level_condensation=False so context_arm_ab "
                "confounder check never triggers during TOC-CMP-4 3-arm runs."
            ),
            "tradeoffs": {
                "pros": [
                    "Zero risk of silent prompt degradation or unbaselined summary-path switch.",
                    "Zero extra worker_general LLM calls from consolidate_segment.",
                    "Preserves clean isolation for TOC-CMP-4 confirmatory matrix.",
                ],
                "cons": [
                    "CF-3c live quality-monitor validation remains blocked.",
                    "Detector fix (921f71d1) and compaction_shadow (235188cd) yield no live telemetry.",
                ],
            },
            "rollback_guarantee": (
                "No-op; matches current code defaults (default_prod=False) and "
                "orchestration/runtime_flags.spec.yaml (baseline)."
            ),
        },
        {
            "option_id": "B",
            "title": "Flip destructive compaction flags ON live",
            "flag_settings": {
                "two_level_condensation": True,
                "role_aware_compaction": True,
                "helpfulness_scoring": True,
                "compaction_shadow": False,
                "session_log": True,
            },
            "runtime_behavior_change": True,
            "telemetry_yield": (
                "Constructs CompactionQualityMonitor only after len(consolidated_segments) > 4 "
                "and at least one segment is overwritten with a '[Compacted] {first_sentence}' stub."
            ),
            "toc_cmp4_interaction": (
                "INCOMPATIBLE while context_arm_ab is active: context_arm_ab raises ValueError "
                "if two_level_condensation=True."
            ),
            "tradeoffs": {
                "pros": [
                    "Exercises live compaction + CompactionQualityMonitor miss_rate counters.",
                ],
                "cons": [
                    f"NOT shadow: switches session-summary path at session_summary.py:{gate_lines['two_level_condensation_branch']} "
                    "from per-2-turn re-summarization to two-level consolidation.",
                    "Destructively overwrites rendered seg.consolidated with single-sentence stubs "
                    "outside free_zone_ratio without any pre-established quality baseline.",
                    "Conflates three behavioral changes (two_level_condensation, role_aware_compaction, "
                    "helpfulness_scoring) with one telemetry measurement.",
                    "Requires overriding live runtime_flags.json session_log=false -> true.",
                ],
            },
            "rollback_guarantee": (
                "Flags revert cleanly via POST /config or env + API reload, but already-checkpointed "
                "in-flight LangGraph TaskState rows retain '[Compacted]' stubs in consolidated_segments "
                "for the remainder of those sessions."
            ),
        },
        {
            "option_id": "C",
            "title": "Enable non-mutating compaction_shadow (landed in 235188cd) in controlled canary",
            "flag_settings": {
                "two_level_condensation": True,
                "compaction_shadow": True,
                "role_aware_compaction": False,
                "helpfulness_scoring": False,
                "session_log": True,
            },
            "runtime_behavior_change": True,
            "telemetry_yield": (
                "Populates TaskState.compaction_shadow_stubs (never rendered), initializes "
                "CompactionQualityMonitor on hypothetical compaction, and logs CF-3c reference "
                "misses against the would-be stub without mutating seg.consolidated."
            ),
            "toc_cmp4_interaction": (
                "Must NOT be co-enabled on TOC-CMP-4 context_arm_ab requests (two_level_condensation "
                "is in context_arm_ab confounder exclusions); schedule on non-AB canary traffic or "
                "after TOC-CMP-4."
            ),
            "tradeoffs": {
                "pros": [
                    "Code already landed on origin/main (235188cd) with 4 unit tests in test_session_summary.py.",
                    "Never mutates seg.consolidated; shadow overrides role_aware_compaction/helpfulness_scoring.",
                    "Eliminates destructive stubbing risk while validating CompactionQualityMonitor.",
                ],
                "cons": [
                    "Still requires two_level_condensation=True (changes session summary format to "
                    "[Session History — Two-Level] and invokes consolidate_segment worker calls) unless "
                    "shadow is re-hosted onto the legacy summary path.",
                    "Requires session_log=True (currently false in runtime_flags.json).",
                    "CompactionQualityMonitor currently only logs via log.info and persists in "
                    "TaskState / LangGraph checkpoints (no dedicated JSONL/Prometheus sink yet).",
                    "Features.validate() does not enforce compaction_shadow -> two_level_condensation.",
                ],
            },
            "rollback_guarantee": (
                "Instant, clean rollback via POST /config or env=0 + API reload. Because seg.consolidated "
                "is never overwritten, disabling compaction_shadow + two_level_condensation leaves zero "
                "corrupted prompt history even in resumed sessions."
            ),
        },
        {
            "option_id": "D",
            "title": "Offline replay over stored session logs and trajectory artifacts",
            "flag_settings": {
                "two_level_condensation": False,
                "segment_cache_dedup": False,
                "helpfulness_scoring": False,
                "process_reward_telemetry": False,
                "role_aware_compaction": False,
                "compaction_shadow": False,
            },
            "runtime_behavior_change": False,
            "telemetry_yield": (
                "Offline CompactionQualityMonitor miss-rate estimates on replayed multi-turn logs; "
                "does not verify live worker consolidate_segment or LangGraph checkpoint wiring."
            ),
            "toc_cmp4_interaction": (
                "Fully compatible: zero runtime flag changes."
            ),
            "tradeoffs": {
                "pros": [
                    "Zero production risk, deterministic, repeatable offline.",
                    "Can benchmark thresholds/profiles before any live canary.",
                ],
                "cons": [
                    "Blocked on stored multi-turn session-log/trajectory corpus availability "
                    "(trajectory_artifact is default False and runtime_flags.json has session_log=false).",
                    "Does not validate live orchestrator wiring (CF-3c live quality-monitor validation).",
                ],
            },
            "rollback_guarantee": "Read-only offline evaluation; zero runtime state changes.",
        },
    ]

    return {
        "recommended_interim": "OPTION_A_DEFER_HOLD_OFF",
        "recommended_target": "OPTION_C_COMPACTION_SHADOW_POST_STACK_AND_TOCCMP4",
        "rejected_option": "OPTION_B_LIVE_DESTRUCTIVE_COMPACTION",
        "recommendation_summary": (
            "Hold Option A (all 6 flags OFF) now and throughout TOC-CMP-4 context_arm_ab runs "
            "(since two_level_condensation is an explicit context_arm_ab confounder). At stack "
            "relaunch / post-TOC-CMP-4, execute Option C (compaction_shadow=True + "
            "two_level_condensation=True + session_log=True on scoped non-AB canary traffic), "
            "treating two_level_condensation itself as an explicit CF-3c A1-class behavior change "
            "and adding a durable CompactionQualityMonitor telemetry sink + Features.validate() "
            "dependency guard before reading live miss_rate. Reject Option B."
        ),
        "pre_enable_checklist_for_option_c": [
            "Keep all 6 compaction-quality flags False during TOC-CMP-4 context_arm_ab runs.",
            (
                "Resolve live runtime_flags.json session_log=false override "
                f"(detected={findings['live_runtime_flags_json_disables_session_log']}) on canary profile."
            ),
            "Add durable JSONL/metrics export for CompactionQualityMonitor (currently log.info + checkpoint dict only).",
            "Optionally enforce compaction_shadow -> two_level_condensation in Features.validate().",
            "Pin canary posture in orchestration/runtime_flags.spec.yaml with operator reason when enabled.",
        ],
        "options": options,
    }


def generate_decision_package(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Generate complete reproducible TOC-CMP-14 enable decision package."""
    flag_audit = audit_compaction_flags(orch_root)
    receipts = collect_retained_receipts(workspace_root, research_root)
    decision = build_decision_options(flag_audit)

    return {
        "schema": "epyc.toc_cmp14_enable_decision.v1",
        "task_id": "TOC-CMP-14",
        "handoff_row": "RTG-08",
        "handoff_anchor": "handoffs/active/context-and-token-economy.md:41",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "offline_code_and_receipt_audit",
        "live_inference_executed": False,
        "gpu_touched": False,
        "flag_inventory_and_wiring": flag_audit,
        "retained_receipts_and_toc_cmp4": receipts,
        "operator_decision_package": decision,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate TOC-CMP-14 compaction-quality enable decision package."
    )
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--stdout", action="store_true", help="Also print JSON to stdout")
    args = parser.parse_args(argv)

    package = generate_decision_package(
        orch_root=args.orch_root,
        research_root=args.research_root,
        workspace_root=args.workspace_root,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(package, indent=2, sort_keys=False) + "\n"
    args.out.write_text(rendered, encoding="utf-8")
    if args.stdout:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
