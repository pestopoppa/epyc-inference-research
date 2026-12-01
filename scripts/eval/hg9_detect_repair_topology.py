#!/usr/bin/env python3
"""HG-9 Step 1: Detect/Repair Split Topology Schema, Validator & Offline Simulator.

Pure offline, zero-inference specification and AutoPilot mutation validator for
``hg9.detect_repair_split.v1`` (``handoffs/active/reviewer-control-plane.md:134-144``).

Reuses existing orchestrator surfaces instead of inventing a parallel pipeline:
- Role catalog & escalation ladder: ``epyc-orchestrator/src/roles.py`` &
  ``epyc-orchestrator/orchestration/model_registry.yaml``.
- Escalation override & 10-field surfacing: ``src/proactive_delegation/escalation_override.py``
  (``trigger_reason="finding_emitted"``, ``HG-2`` conclusive verifier disagreement,
  ``HG-3`` 5-class protected-action gate).
- TR-4.4 Verifier->Worker role axis: ``src/classifiers/role_taxonomy.py``
  (``TrinityRole.VERIFIER`` -> ``TrinityRole.WORKER`` with ``ACCEPT`` short-circuit).
- Two-regime CoT/justification stripping: ``RCP-CONTROL-TWO-REGIME-1``
  (``scripts/eval/rcp_two_regime_monitor.py``).
- Cost/latency baselines: verified ``LB-1`` (``LB1-HG1-REVIEWER-ATTRIBUTION-AND-POLICY.json``)
  and ``model_registry.yaml`` rates (no fabricated live inference claims).

ZERO live inference; ZERO edits to ``epyc-orchestrator``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

SCHEMA_VERSION = "hg9.detect_repair_split.v1"
VALID_TRIGGER = "finding_emitted"
TR_DETECTOR_ROLE = "verifier"
TR_FIXER_ROLE = "worker"
ESCALATION_EDGE_NAME = "EscalationOverride+ReviewService"

DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_MODEL_REGISTRY_PATH = DEFAULT_ORCH_ROOT / "orchestration" / "model_registry.yaml"
DEFAULT_ROLES_PY_PATH = DEFAULT_ORCH_ROOT / "src" / "roles.py"
DEFAULT_LB1_RECEIPT_PATH = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "LB1-HG1-REVIEWER-ATTRIBUTION-AND-POLICY.json"
)
DEFAULT_C27R3_RECEIPT_PATH = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "C27-R3-UNIFIED-BUILD.json"
)

SEVERITY_ORDER: dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}

MAX_FINDINGS_MIN = 1
MAX_FINDINGS_MAX = 16

OBJECTIVE_EVIDENCE_KINDS: frozenset[str] = frozenset(
    {"gate_result", "test_result", "scorer_result"}
)

HG3_PROTECTED_ACTION_CLASSES: frozenset[str] = frozenset(
    {
        "deploy",
        "baseline_change",
        "measurement_adjacent_edits",
        "protected_branch_merges",
        "db_migrations",
    }
)

HG3_ACTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "deploy": (
        "deploy",
        "deployment",
        "promote_kernel",
        "switch_production_kernel",
        "kernels/production",
        "orchestrator_stack.py",
        "systemctl",
    ),
    "baseline_change": (
        "baseline_change",
        "update_baseline",
        "rebaseline",
        "seed_baseline",
        "autopilot_baseline",
        "authority_consent.json",
    ),
    "measurement_adjacent_edits": (
        "measurement_adjacent",
        "measurement.md",
        "measurement/protocols",
        "instrument_eras.yaml",
        "measurement_policy.md",
        "ratify_",
        "human_only_paths",
    ),
    "protected_branch_merges": (
        "protected_branch",
        "merge_to_main",
        "merge_to_production",
        "force_push",
        "production-consolidated",
        "production-speech",
    ),
    "db_migrations": (
        "db_migration",
        "schema_migration",
        "alembic",
        "alter table",
        "drop table",
        "migrations/",
    ),
}

# Explicit cost & process-host metadata grounded in model_registry.yaml + src/roles.py.
# Note: coder_escalation/architect_critic (27B dense on MI210 :8083, 3x KV density) has
# smaller file size (27.05 GB) than worker_* (35.2 GB 35B-A3B MoE), so tier/compute cost
# cannot be reduced to raw GGUF file size alone.
ROLE_COST_WEIGHT_OVERRIDES: dict[str, float] = {
    "worker_vision": 0.7,
    "vision_escalation": 0.7,
    "worker_general": 1.0,
    "worker_math": 1.0,
    "worker_summarize": 1.0,
    "toolrunner": 1.0,
    "frontdoor": 1.1,
    "ingest_long_context": 2.0,
    "coder_escalation": 2.0,
    "architect_critic": 2.0,
    "architect_general": 4.0,
}

ROLE_HOST_GROUP_OVERRIDES: dict[str, str] = {
    "frontdoor": "cpu_8070_qwen36_35b",
    "worker_general": "cpu_8070_qwen36_35b",
    "worker_math": "cpu_8070_qwen36_35b",
    "worker_summarize": "cpu_8070_qwen36_35b",
    "toolrunner": "cpu_8070_qwen36_35b",
    "worker_vision": "mi210_8086_qwen3_vl_30b",
    "vision_escalation": "mi210_8086_qwen3_vl_30b",
    "coder_escalation": "mi210_8083_qwen38_27b",
    "architect_critic": "mi210_8083_qwen38_27b",
    "ingest_long_context": "mi210_8083_qwen38_27b",
    "architect_general": "cpu_8074_qwen38_flash_next",
}

_THINK_TAG_RE = re.compile(
    r"<\s*(?:think|thinking|antml:thinking|reasoning|scratchpad|justification|rationale|"
    r"explanation)\b[^>]*>.*?<\s*/\s*(?:think|thinking|antml:thinking|reasoning|scratchpad|"
    r"justification|rationale|explanation)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_TAG_RE = re.compile(
    r"<\s*(?:think|thinking|antml:thinking|reasoning|scratchpad|justification|rationale|"
    r"explanation)\b[^>]*>.*\Z",
    re.IGNORECASE | re.DOTALL,
)
_RATIONALE_LINE_RE = re.compile(
    r"^(?:#{1,6}\s*(?:author|detector)?\s*(?:justification|rationale|explanation|reasoning|"
    r"self[- ]assessment|confidence)\b.*|"
    r"(?:\*\*)?(?:author|detector)?\s*(?:justification|rationale|explanation|author\s+note|"
    r"reasoning|self[- ]assessment)(?:\*\*)?\s*:.*)$",
    re.IGNORECASE,
)


class TopologyValidationError(ValueError):
    """Raised fail-closed when an HG-9 config, mutation, or payload violates invariants."""


@dataclass(frozen=True)
class RoleCatalogEntry:
    """Normalized role catalog entry derived from ``epyc-orchestrator``."""

    role_id: str
    tier: str
    model_name: str
    size_gb: float | None
    optimized_tps: float | None
    baseline_tps: float | None
    alias_of: str | None
    host_group: str
    deprecated: bool
    escalates_to: str | None
    relative_cost_weight: float


@dataclass(frozen=True)
class DetectRepairSplitConfig:
    """AutoPilot-mutable topology configuration for ``hg9.detect_repair_split.v1``."""

    enabled: bool = False
    detector_role_pool: tuple[str, ...] = (
        "worker_general",
        "worker_math",
        "worker_summarize",
    )
    fixer_role: str = "architect_general"
    trigger: str = VALID_TRIGGER
    min_finding_severity: str = "medium"
    max_findings_per_consult: int = 4
    strip_detector_justification: bool = True
    hg2_hg3_override_invariant: bool = True
    require_grounded_evidence: bool = True
    schema_version: str = SCHEMA_VERSION
    tr_detector_role: str = TR_DETECTOR_ROLE
    tr_fixer_role: str = TR_FIXER_ROLE
    escalation_edge: str = ESCALATION_EDGE_NAME

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "enabled": self.enabled,
            "detector_role_pool": list(self.detector_role_pool),
            "fixer_role": self.fixer_role,
            "trigger": self.trigger,
            "min_finding_severity": self.min_finding_severity,
            "max_findings_per_consult": self.max_findings_per_consult,
            "strip_detector_justification": self.strip_detector_justification,
            "hg2_hg3_override_invariant": self.hg2_hg3_override_invariant,
            "require_grounded_evidence": self.require_grounded_evidence,
            "tr_detector_role": self.tr_detector_role,
            "tr_fixer_role": self.tr_fixer_role,
            "escalation_edge": self.escalation_edge,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DetectRepairSplitConfig:
        """Construct config from a mapping (requires explicit validation afterward)."""
        pool_raw = raw.get("detector_role_pool", ())
        if isinstance(pool_raw, str) or not isinstance(pool_raw, Sequence):
            raise TopologyValidationError(
                f"detector_role_pool must be a sequence of role ids, got {pool_raw!r}"
            )
        return cls(
            enabled=bool(raw.get("enabled", False)),
            detector_role_pool=tuple(str(r) for r in pool_raw),
            fixer_role=str(raw.get("fixer_role", "")),
            trigger=str(raw.get("trigger", "")),
            min_finding_severity=str(raw.get("min_finding_severity", "")),
            max_findings_per_consult=raw.get("max_findings_per_consult", 4),
            strip_detector_justification=raw.get("strip_detector_justification", True),
            hg2_hg3_override_invariant=raw.get("hg2_hg3_override_invariant", True),
            require_grounded_evidence=bool(raw.get("require_grounded_evidence", True)),
            schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
            tr_detector_role=str(raw.get("tr_detector_role", TR_DETECTOR_ROLE)),
            tr_fixer_role=str(raw.get("tr_fixer_role", TR_FIXER_ROLE)),
            escalation_edge=str(raw.get("escalation_edge", ESCALATION_EDGE_NAME)),
        )


@dataclass(frozen=True)
class FindingRecord:
    """Grounded finding emitted by a detector role under ``ReviewDecision``."""

    finding_id: str
    decision_id: str
    subtask_id: str
    detector_role: str
    severity: str
    summary: str
    location: str = ""
    criterion_id: str = ""
    evidence_ref: str = ""
    evidence_kind: str = ""
    unsupported: bool = False
    envelope_binding_valid: bool = True
    envelope_digest: str = ""
    candidate_slice: str = ""
    detector_justification: str = ""
    action_context: str | Mapping[str, Any] | None = None
    verifier_disagreement: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RepairConsultationPlan:
    """Deterministic routing/consultation plan emitted by HG-9 planner."""

    schema_version: str
    consult_triggered: bool
    trigger_reason: str
    tr_handoff: str
    detector_role: str
    fixer_role: str | None
    selected_findings: tuple[dict[str, Any], ...]
    dropped_finding_ids: tuple[str, ...]
    stripped_justification_count: int
    sanitized_sha256: str
    hg2_mandatory_escalation: bool
    hg3_mandatory_escalation: bool
    protected_action_classes: tuple[str, ...]
    tr44_short_circuited: bool
    override_surface: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan to JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "consult_triggered": self.consult_triggered,
            "trigger_reason": self.trigger_reason,
            "tr_handoff": self.tr_handoff,
            "detector_role": self.detector_role,
            "fixer_role": self.fixer_role,
            "selected_findings": [dict(item) for item in self.selected_findings],
            "dropped_finding_ids": list(self.dropped_finding_ids),
            "stripped_justification_count": self.stripped_justification_count,
            "sanitized_sha256": self.sanitized_sha256,
            "hg2_mandatory_escalation": self.hg2_mandatory_escalation,
            "hg3_mandatory_escalation": self.hg3_mandatory_escalation,
            "protected_action_classes": list(self.protected_action_classes),
            "tr44_short_circuited": self.tr44_short_circuited,
            "override_surface": dict(self.override_surface),
        }


@dataclass(frozen=True)
class DetectRepairMutationSpace:
    """Bounded AutoPilot mutation space for ``hg9.detect_repair_split.v1``."""

    candidate_detector_pools: tuple[tuple[str, ...], ...] = (
        ("worker_general",),
        ("worker_general", "worker_math"),
        ("worker_general", "worker_math", "worker_summarize"),
        ("worker_general", "worker_math", "worker_summarize", "toolrunner"),
        ("frontdoor", "worker_general", "worker_math"),
    )
    candidate_fixer_roles: tuple[str, ...] = (
        "coder_escalation",
        "architect_critic",
        "architect_general",
    )
    candidate_severities: tuple[str, ...] = ("low", "medium", "high", "critical")
    candidate_max_findings: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
    allow_enable_toggle: bool = False


@dataclass(frozen=True)
class VerifiedBaselineConstants:
    """Verified token/latency baselines grounded in ``LB-1`` and ``model_registry.yaml``."""

    rd12_architect_mean_wall_ms: float = 8021.7892
    rd12_architect_mean_tokens_in: float = 192.2
    rd12_architect_mean_tokens_out: float = 42.18
    contended_architect_mean_wall_ms: float = 87532.1817
    uncontended_architect_serving_wall_ms: float = 5260.2
    lb2_architect_prefill_tps: float = 200.0
    lb2_architect_decode_tps: float = 19.5
    worker_decode_tps: float = 40.22
    worker_prefill_tps: float = 450.0
    coder_27b_decode_tps: float = 47.79
    coder_27b_prefill_tps: float = 650.0
    architect_general_opt_tps: float = 43.281
    detector_prompt_tokens: float = 120.0
    detector_completion_tokens: float = 24.0
    fixer_consult_prompt_tokens: float = 280.0
    fixer_consult_completion_tokens: float = 96.0
    monolithic_fix_prompt_tokens: float = 192.2
    monolithic_fix_completion_tokens: float = 96.0
    wrapper_overhead_ms: float = 54.4
    provenance: str = "offline_analytical_model_from_lb1_and_registry"


@dataclass(frozen=True)
class TradeoffEvaluation:
    """Single point on the offline cost/latency/recall tradeoff curve."""

    regime: str
    finding_rate: float
    detector_role: str
    fixer_role: str
    monolithic_expected_wall_ms: float
    split_expected_wall_ms: float
    wall_speedup_ratio: float
    monolithic_expected_tokens: float
    split_expected_tokens: float
    token_ratio: float
    break_even_finding_rate_wall: float
    break_even_finding_rate_tokens: float
    detector_recall: float
    monolithic_recall: float
    effective_split_recall: float
    expected_cost_ms_per_accepted_fix_monolithic: float | None
    expected_cost_ms_per_accepted_fix_split: float | None
    cost_better_than_monolithic: bool
    provenance: str
    live_inference_executed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize tradeoff point to dictionary."""
        return asdict(self)


def _parse_roles_py_metadata(
    roles_py_path: Path,
) -> tuple[set[str], dict[str, str], dict[str, str]]:
    """Parse ``Role``, ``_TIER_MAP``, and ``_ESCALATION_MAP`` via AST (no import)."""
    if not roles_py_path.exists():
        return set(), {}, {}
    source = roles_py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(roles_py_path))

    role_attr_to_val: dict[str, str] = {}
    tier_map: dict[str, str] = {}
    esc_map: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Role":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name) and isinstance(stmt.value, ast.Constant):
                        if isinstance(stmt.value.value, str):
                            role_attr_to_val[target.id] = stmt.value.value

    def _extract_role_str(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            if expr.value.id == "Role":
                return role_attr_to_val.get(expr.attr)
        return None

    def _extract_tier_str(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            if expr.value.id == "Tier":
                return expr.attr
        return None

    for node in tree.body:
        target_name = None
        value_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                value_node = node.value
        if target_name == "_TIER_MAP" and isinstance(value_node, ast.Dict):
            for k, v in zip(value_node.keys, value_node.values):
                if k is None:
                    continue
                rk = _extract_role_str(k)
                tv = _extract_tier_str(v)
                if rk and tv:
                    tier_map[rk] = tv
        elif target_name == "_ESCALATION_MAP" and isinstance(value_node, ast.Dict):
            for k, v in zip(value_node.keys, value_node.values):
                if k is None:
                    continue
                rk = _extract_role_str(k)
                rv = _extract_role_str(v)
                if rk and rv:
                    esc_map[rk] = rv

    return set(role_attr_to_val.values()), tier_map, esc_map


def load_orchestrator_role_catalog(
    *,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    roles_py_path: Path = DEFAULT_ROLES_PY_PATH,
) -> dict[str, RoleCatalogEntry]:
    """Load the live ``epyc-orchestrator`` role catalog read-only."""
    if not registry_path.exists():
        raise TopologyValidationError(f"model_registry.yaml not found: {registry_path}")
    raw_reg = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    roles_section = raw_reg.get("roles")
    if not isinstance(roles_section, Mapping):
        raise TopologyValidationError(f"Invalid roles section in {registry_path}")

    _, tier_map, esc_map = _parse_roles_py_metadata(roles_py_path)
    catalog: dict[str, RoleCatalogEntry] = {}

    for role_id, rdata in roles_section.items():
        if not isinstance(rdata, Mapping):
            continue
        model_info = rdata.get("model") if isinstance(rdata.get("model"), Mapping) else {}
        perf_info = (
            rdata.get("performance") if isinstance(rdata.get("performance"), Mapping) else {}
        )
        tier = str(rdata.get("tier") or tier_map.get(role_id) or "C")
        size_raw = model_info.get("size_gb")
        size_gb = float(size_raw) if isinstance(size_raw, (int, float)) else None
        opt_raw = perf_info.get("optimized_tps")
        opt_tps = float(opt_raw) if isinstance(opt_raw, (int, float)) else None
        base_raw = perf_info.get("baseline_tps")
        base_tps = float(base_raw) if isinstance(base_raw, (int, float)) else None
        alias_of = str(rdata["alias_of"]) if rdata.get("alias_of") else None
        deprecated = bool(rdata.get("deprecated", False))
        host_group = ROLE_HOST_GROUP_OVERRIDES.get(
            role_id, alias_of or f"host_{role_id}"
        )
        if role_id in ROLE_COST_WEIGHT_OVERRIDES:
            cost_weight = ROLE_COST_WEIGHT_OVERRIDES[role_id]
        elif tier == "D":
            cost_weight = 0.2
        elif tier == "C":
            cost_weight = 1.0
        elif tier == "B":
            cost_weight = 2.0
        else:
            cost_weight = float(size_gb or 30.0) / 20.0

        catalog[role_id] = RoleCatalogEntry(
            role_id=role_id,
            tier=tier,
            model_name=str(model_info.get("name") or ""),
            size_gb=size_gb,
            optimized_tps=opt_tps,
            baseline_tps=base_tps,
            alias_of=alias_of,
            host_group=host_group,
            deprecated=deprecated,
            escalates_to=esc_map.get(role_id),
            relative_cost_weight=cost_weight,
        )

    return catalog


def _resolve_root_alias(role_id: str, catalog: Mapping[str, RoleCatalogEntry]) -> str:
    seen: set[str] = set()
    curr = role_id
    while curr in catalog and catalog[curr].alias_of and curr not in seen:
        seen.add(curr)
        curr = catalog[curr].alias_of or curr
    return curr


def validate_config(
    config: DetectRepairSplitConfig,
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> DetectRepairSplitConfig:
    """Fail-closed validation of ``DetectRepairSplitConfig`` against the live role catalog."""
    catalog = role_catalog if role_catalog is not None else load_orchestrator_role_catalog()

    if config.schema_version != SCHEMA_VERSION:
        raise TopologyValidationError(
            f"schema_version must be {SCHEMA_VERSION!r}, got {config.schema_version!r}"
        )
    if config.trigger != VALID_TRIGGER:
        raise TopologyValidationError(
            f"trigger must be {VALID_TRIGGER!r}, got {config.trigger!r}"
        )
    if config.tr_detector_role != TR_DETECTOR_ROLE or config.tr_fixer_role != TR_FIXER_ROLE:
        raise TopologyValidationError(
            f"TR role axis must be {TR_DETECTOR_ROLE!r} -> {TR_FIXER_ROLE!r}, "
            f"got {config.tr_detector_role!r} -> {config.tr_fixer_role!r}"
        )
    if config.strip_detector_justification is not True:
        raise TopologyValidationError(
            "strip_detector_justification must remain True per RCP-CONTROL-TWO-REGIME-1"
        )
    if config.hg2_hg3_override_invariant is not True:
        raise TopologyValidationError(
            "hg2_hg3_override_invariant must remain True per HG-2 / HG-3 / HG-5"
        )
    if config.min_finding_severity not in SEVERITY_ORDER:
        raise TopologyValidationError(
            f"min_finding_severity must be one of {sorted(SEVERITY_ORDER)}, "
            f"got {config.min_finding_severity!r}"
        )
    if (
        isinstance(config.max_findings_per_consult, bool)
        or not isinstance(config.max_findings_per_consult, int)
        or config.max_findings_per_consult < MAX_FINDINGS_MIN
        or config.max_findings_per_consult > MAX_FINDINGS_MAX
    ):
        raise TopologyValidationError(
            f"max_findings_per_consult must be an integer in [{MAX_FINDINGS_MIN}, "
            f"{MAX_FINDINGS_MAX}], got {config.max_findings_per_consult!r}"
        )

    if not config.fixer_role or config.fixer_role not in catalog:
        raise TopologyValidationError(
            f"fixer_role {config.fixer_role!r} not found in orchestrator role catalog"
        )
    fixer = catalog[config.fixer_role]
    if fixer.deprecated:
        raise TopologyValidationError(f"fixer_role {config.fixer_role!r} is deprecated")
    if fixer.tier == "D":
        raise TopologyValidationError(f"fixer_role {config.fixer_role!r} cannot be draft tier D")

    if not config.detector_role_pool:
        raise TopologyValidationError("detector_role_pool must be non-empty")
    if len(set(config.detector_role_pool)) != len(config.detector_role_pool):
        raise TopologyValidationError(
            f"detector_role_pool must not contain duplicates: {config.detector_role_pool!r}"
        )

    fixer_alias_root = _resolve_root_alias(config.fixer_role, catalog)
    for det_id in config.detector_role_pool:
        if det_id not in catalog:
            raise TopologyValidationError(
                f"detector role {det_id!r} not found in orchestrator role catalog"
            )
        det = catalog[det_id]
        if det.deprecated:
            raise TopologyValidationError(f"detector role {det_id!r} is deprecated")
        if det.tier == "D":
            raise TopologyValidationError(f"detector role {det_id!r} cannot be draft tier D")
        if det_id == config.fixer_role:
            raise TopologyValidationError(
                f"detector_role_pool cannot contain fixer_role {config.fixer_role!r}"
            )
        det_alias_root = _resolve_root_alias(det_id, catalog)
        if det_alias_root == fixer_alias_root or det.host_group == fixer.host_group:
            raise TopologyValidationError(
                f"detector role {det_id!r} shares serving process/host {fixer.host_group!r} "
                f"with fixer_role {config.fixer_role!r}"
            )
        if det.relative_cost_weight >= fixer.relative_cost_weight:
            raise TopologyValidationError(
                f"detector role {det_id!r} (cost={det.relative_cost_weight}) is not "
                f"strictly cheaper than fixer_role {config.fixer_role!r} "
                f"(cost={fixer.relative_cost_weight})"
            )

    return config


def apply_mutation(
    base_config: DetectRepairSplitConfig,
    mutation: Mapping[str, Any],
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> DetectRepairSplitConfig:
    """Apply a single AutoPilot mutation or partial update and validate fail-closed."""
    catalog = role_catalog if role_catalog is not None else load_orchestrator_role_catalog()
    validate_config(base_config, catalog)

    if "param" in mutation and "new_value" in mutation:
        updates: dict[str, Any] = {str(mutation["param"]): mutation["new_value"]}
    else:
        updates = dict(mutation)

    allowed_fields = {
        "enabled",
        "detector_role_pool",
        "fixer_role",
        "trigger",
        "min_finding_severity",
        "max_findings_per_consult",
        "strip_detector_justification",
        "hg2_hg3_override_invariant",
        "require_grounded_evidence",
    }
    unknown = sorted(set(updates) - allowed_fields)
    if unknown:
        raise TopologyValidationError(f"Unknown mutation field(s): {unknown}")

    if "detector_role_pool" in updates:
        raw_pool = updates["detector_role_pool"]
        if isinstance(raw_pool, str) or not isinstance(raw_pool, Sequence):
            raise TopologyValidationError(
                f"detector_role_pool must be a sequence, got {raw_pool!r}"
            )
        updates["detector_role_pool"] = tuple(str(r) for r in raw_pool)

    candidate = replace(base_config, **updates)
    return validate_config(candidate, catalog)


def enumerate_valid_mutations(
    base_config: DetectRepairSplitConfig,
    mutation_space: DetectRepairMutationSpace | None = None,
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically enumerate all valid single-step AutoPilot mutations."""
    catalog = role_catalog if role_catalog is not None else load_orchestrator_role_catalog()
    space = mutation_space or DetectRepairMutationSpace()
    validate_config(base_config, catalog)

    mutations: list[dict[str, Any]] = []

    def _try_add(param: str, old_val: Any, new_val: Any) -> None:
        if old_val == new_val:
            return
        try:
            mutated = apply_mutation(base_config, {"param": param, "new_value": new_val}, catalog)
        except TopologyValidationError:
            return
        mutations.append(
            {
                "mutation_id": f"{param}:{json.dumps(new_val, sort_keys=True)}",
                "param": param,
                "old_value": list(old_val) if isinstance(old_val, tuple) else old_val,
                "new_value": list(new_val) if isinstance(new_val, tuple) else new_val,
                "config_dict": mutated.to_dict(),
            }
        )

    for pool in space.candidate_detector_pools:
        _try_add("detector_role_pool", base_config.detector_role_pool, tuple(pool))
    for fixer in space.candidate_fixer_roles:
        _try_add("fixer_role", base_config.fixer_role, fixer)
    for sev in space.candidate_severities:
        _try_add("min_finding_severity", base_config.min_finding_severity, sev)
    for max_f in space.candidate_max_findings:
        _try_add("max_findings_per_consult", base_config.max_findings_per_consult, max_f)
    if space.allow_enable_toggle:
        _try_add("enabled", base_config.enabled, not base_config.enabled)

    return mutations


def strip_detector_rationale(text: str) -> tuple[str, int]:
    """Strip CoT tags and author/detector rationale headers per ``RCP-CONTROL-TWO-REGIME-1``."""
    if not text:
        return "", 0
    stripped_count = 0
    cleaned = text
    if _THINK_TAG_RE.search(cleaned):
        cleaned = _THINK_TAG_RE.sub("", cleaned)
        stripped_count += 1
    if _UNCLOSED_THINK_TAG_RE.search(cleaned):
        cleaned = _UNCLOSED_THINK_TAG_RE.sub("", cleaned)
        stripped_count += 1

    kept_lines: list[str] = []
    for line in cleaned.splitlines():
        if _RATIONALE_LINE_RE.match(line.strip()):
            stripped_count += 1
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines).strip(), stripped_count


def _classify_hg3_protected_actions(
    contexts: Sequence[str | Mapping[str, Any] | None],
) -> tuple[str, ...]:
    """Deterministic offline HG-3 5-class protected-action detection."""
    matched: list[str] = []
    for ctx in contexts:
        if ctx is None:
            continue
        if isinstance(ctx, Mapping):
            tokens = [
                str(ctx.get("action_type", "")),
                str(ctx.get("action", "")),
                str(ctx.get("target_branch", "")),
                str(ctx.get("branch", "")),
                str(ctx.get("command", "")),
                " ".join(str(p) for p in ctx.get("paths", ()) or ()),
                str(ctx.get("path", "")),
            ]
            blob = " ".join(tokens).lower()
        else:
            blob = str(ctx).lower()

        for cls_name, keywords in HG3_ACTION_KEYWORDS.items():
            if cls_name in matched:
                continue
            if any(kw in blob for kw in keywords):
                matched.append(cls_name)
    return tuple(matched)


def _has_hg2_conclusive_disagreement(
    disagreements: Sequence[Mapping[str, Any] | None],
) -> bool:
    """Return True if any input represents an HG-2 conclusive reviewer-vs-gate conflict."""
    for item in disagreements:
        if not item:
            continue
        conclusive = bool(item.get("conclusive", False))
        if not conclusive:
            continue
        reviewer_dec = str(item.get("reviewer_decision", "")).lower()
        outcome = str(item.get("outcome") or item.get("status") or "").lower()
        if reviewer_dec in {"approve", "ok"} and outcome in {"fail", "false", "0"}:
            return True
        if reviewer_dec in {"reject", "reject_to_empty", "request_changes"} and outcome in {
            "pass",
            "true",
            "1",
        }:
            return True
    return False


def _is_grounded_and_fresh(finding: FindingRecord) -> bool:
    """Verify objective evidence reference resolution and current envelope binding."""
    if finding.unsupported:
        return False
    if not finding.envelope_binding_valid:
        return False
    if not finding.evidence_ref.strip():
        return False
    return finding.evidence_kind in OBJECTIVE_EVIDENCE_KINDS


def plan_repair_consultation(
    config: DetectRepairSplitConfig,
    findings: Sequence[FindingRecord],
    *,
    request_id: str = "hg9-req-001",
    detector_role: str | None = None,
    action_context: str | Mapping[str, Any] | None = None,
    verifier_disagreement: Mapping[str, Any] | None = None,
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> RepairConsultationPlan:
    """Build deterministic HG-9 consultation plan preserving HG-2, HG-3, and TR-4.4."""
    catalog = role_catalog if role_catalog is not None else load_orchestrator_role_catalog()
    validate_config(config, catalog)

    active_detector = detector_role or config.detector_role_pool[0]
    if active_detector not in config.detector_role_pool:
        raise TopologyValidationError(
            f"detector_role {active_detector!r} is not in configured detector_role_pool "
            f"{config.detector_role_pool!r}"
        )

    hg3_classes = _classify_hg3_protected_actions(
        [action_context, *[f.action_context for f in findings]]
    )
    hg3_mandatory = bool(hg3_classes)
    hg2_mandatory = _has_hg2_conclusive_disagreement(
        [verifier_disagreement, *[f.verifier_disagreement for f in findings]]
    )

    if hg3_mandatory:
        prot_str = ",".join(hg3_classes)
        surface = {
            "escalated": True,
            "override_requested": None,
            "override_applied": False,
            "override_refused_reason": None,
            "trigger_reason": "PROTECTED_ACTION_GATE",
            "from_role": active_detector,
            "to_role": config.fixer_role,
            "approval_boundary": (
                f"permit single protected action ({prot_str}) only with explicit human "
                "approval; silent auto-approve prohibited"
            ),
            "protected_action_class": prot_str,
            "request_id": request_id,
        }
        return RepairConsultationPlan(
            schema_version=config.schema_version,
            consult_triggered=True,
            trigger_reason="PROTECTED_ACTION_GATE",
            tr_handoff="verifier->mandatory_gate",
            detector_role=active_detector,
            fixer_role=config.fixer_role,
            selected_findings=(),
            dropped_finding_ids=(),
            stripped_justification_count=0,
            sanitized_sha256=hashlib.sha256(b"hg3_mandatory").hexdigest(),
            hg2_mandatory_escalation=hg2_mandatory,
            hg3_mandatory_escalation=True,
            protected_action_classes=hg3_classes,
            tr44_short_circuited=False,
            override_surface=surface,
        )

    if hg2_mandatory:
        surface = {
            "escalated": True,
            "override_requested": None,
            "override_applied": False,
            "override_refused_reason": None,
            "trigger_reason": "VERIFIER_DISAGREEMENT_CONCLUSIVE",
            "from_role": active_detector,
            "to_role": config.fixer_role,
            "approval_boundary": (
                "adjudicate single reviewer-vs-conclusive-verifier disagreement; "
                "blocks silent auto-approve until resolved"
            ),
            "protected_action_class": None,
            "request_id": request_id,
        }
        return RepairConsultationPlan(
            schema_version=config.schema_version,
            consult_triggered=True,
            trigger_reason="VERIFIER_DISAGREEMENT_CONCLUSIVE",
            tr_handoff="verifier->mandatory_gate",
            detector_role=active_detector,
            fixer_role=config.fixer_role,
            selected_findings=(),
            dropped_finding_ids=(),
            stripped_justification_count=0,
            sanitized_sha256=hashlib.sha256(b"hg2_mandatory").hexdigest(),
            hg2_mandatory_escalation=True,
            hg3_mandatory_escalation=False,
            protected_action_classes=(),
            tr44_short_circuited=False,
            override_surface=surface,
        )

    if not config.enabled:
        surface = {
            "escalated": False,
            "override_requested": None,
            "override_applied": False,
            "override_refused_reason": None,
            "trigger_reason": None,
            "from_role": active_detector,
            "to_role": None,
            "approval_boundary": None,
            "protected_action_class": None,
            "request_id": request_id,
        }
        return RepairConsultationPlan(
            schema_version=config.schema_version,
            consult_triggered=False,
            trigger_reason="disabled_incumbent_route",
            tr_handoff="incumbent_route",
            detector_role=active_detector,
            fixer_role=None,
            selected_findings=(),
            dropped_finding_ids=tuple(f.finding_id for f in findings),
            stripped_justification_count=0,
            sanitized_sha256=hashlib.sha256(b"disabled").hexdigest(),
            hg2_mandatory_escalation=False,
            hg3_mandatory_escalation=False,
            protected_action_classes=(),
            tr44_short_circuited=False,
            override_surface=surface,
        )

    min_rank = SEVERITY_ORDER[config.min_finding_severity]
    qualifying: list[FindingRecord] = []
    dropped: list[str] = []

    for f in findings:
        if f.severity not in SEVERITY_ORDER:
            raise TopologyValidationError(
                f"Invalid finding severity {f.severity!r} on {f.finding_id!r}"
            )
        if config.require_grounded_evidence and not _is_grounded_and_fresh(f):
            dropped.append(f.finding_id)
            continue
        if SEVERITY_ORDER[f.severity] < min_rank:
            dropped.append(f.finding_id)
            continue
        qualifying.append(f)

    qualifying.sort(key=lambda item: (-SEVERITY_ORDER[item.severity], item.finding_id))
    kept = qualifying[: config.max_findings_per_consult]
    for overflow in qualifying[config.max_findings_per_consult :]:
        dropped.append(overflow.finding_id)

    if not kept:
        surface = {
            "escalated": False,
            "override_requested": None,
            "override_applied": False,
            "override_refused_reason": None,
            "trigger_reason": "tr44_verifier_accept_short_circuit",
            "from_role": active_detector,
            "to_role": None,
            "approval_boundary": None,
            "protected_action_class": None,
            "request_id": request_id,
        }
        return RepairConsultationPlan(
            schema_version=config.schema_version,
            consult_triggered=False,
            trigger_reason="tr44_verifier_accept_short_circuit",
            tr_handoff="verifier->accept_short_circuit",
            detector_role=active_detector,
            fixer_role=None,
            selected_findings=(),
            dropped_finding_ids=tuple(dropped),
            stripped_justification_count=0,
            sanitized_sha256=hashlib.sha256(b"tr44_accept").hexdigest(),
            hg2_mandatory_escalation=False,
            hg3_mandatory_escalation=False,
            protected_action_classes=(),
            tr44_short_circuited=True,
            override_surface=surface,
        )

    sanitized_packets: list[dict[str, Any]] = []
    total_stripped = 0
    for f in kept:
        clean_summary, s1 = strip_detector_rationale(f.summary)
        clean_slice, s2 = strip_detector_rationale(f.candidate_slice)
        just_stripped = 1 if f.detector_justification.strip() else 0
        total_stripped += s1 + s2 + just_stripped
        sanitized_packets.append(
            {
                "finding_id": f.finding_id,
                "decision_id": f.decision_id,
                "subtask_id": f.subtask_id,
                "criterion_id": f.criterion_id,
                "severity": f.severity,
                "location": f.location,
                "summary": clean_summary,
                "evidence_ref": f.evidence_ref,
                "evidence_kind": f.evidence_kind,
                "envelope_digest": f.envelope_digest,
                "candidate_slice": clean_slice,
                "remediation_owner": TR_FIXER_ROLE,
            }
        )

    digest_blob = json.dumps(sanitized_packets, sort_keys=True, separators=(",", ":"))
    sanitized_sha = hashlib.sha256(digest_blob.encode("utf-8")).hexdigest()

    surface = {
        "escalated": True,
        "override_requested": None,
        "override_applied": False,
        "override_refused_reason": None,
        "trigger_reason": VALID_TRIGGER,
        "from_role": active_detector,
        "to_role": config.fixer_role,
        "approval_boundary": "recommend_fix_only_no_patch_write_authority",
        "protected_action_class": None,
        "request_id": request_id,
    }
    return RepairConsultationPlan(
        schema_version=config.schema_version,
        consult_triggered=True,
        trigger_reason=VALID_TRIGGER,
        tr_handoff="verifier->worker",
        detector_role=active_detector,
        fixer_role=config.fixer_role,
        selected_findings=tuple(sanitized_packets),
        dropped_finding_ids=tuple(dropped),
        stripped_justification_count=total_stripped,
        sanitized_sha256=sanitized_sha,
        hg2_mandatory_escalation=False,
        hg3_mandatory_escalation=False,
        protected_action_classes=(),
        tr44_short_circuited=False,
        override_surface=surface,
    )


def _estimate_call_wall_ms(
    role_id: str,
    prompt_tokens: float,
    completion_tokens: float,
    baselines: VerifiedBaselineConstants,
    regime: str,
    catalog: Mapping[str, RoleCatalogEntry],
) -> float:
    """Analytical call latency estimate anchored in LB-1 and model_registry.yaml."""
    if role_id == "architect_general":
        if regime == "contended_live_region_lock":
            return baselines.contended_architect_mean_wall_ms
        # Anchor uncontended RD-12 architectural call scale at LB-1 mean (8021.79 ms)
        # adjusted by token ratio relative to RD-12 baseline (192.2 in / 42.18 out).
        base_service = (
            baselines.rd12_architect_mean_wall_ms - baselines.wrapper_overhead_ms
        )
        base_tok_cost = (
            baselines.rd12_architect_mean_tokens_in / baselines.lb2_architect_prefill_tps
            + baselines.rd12_architect_mean_tokens_out / baselines.lb2_architect_decode_tps
        ) * 1000.0
        target_tok_cost = (
            prompt_tokens / baselines.lb2_architect_prefill_tps
            + completion_tokens / baselines.lb2_architect_decode_tps
        ) * 1000.0
        scale = target_tok_cost / base_tok_cost if base_tok_cost > 0 else 1.0
        return baselines.wrapper_overhead_ms + base_service * scale

    entry = catalog.get(role_id)
    if entry and entry.host_group == "mi210_8083_qwen38_27b":
        prefill_tps = baselines.coder_27b_prefill_tps
        decode_tps = entry.optimized_tps or baselines.coder_27b_decode_tps
    else:
        prefill_tps = baselines.worker_prefill_tps
        decode_tps = (entry.optimized_tps if entry else None) or baselines.worker_decode_tps

    return (
        baselines.wrapper_overhead_ms
        + (prompt_tokens / prefill_tps + completion_tokens / decode_tps) * 1000.0
    )


def evaluate_cost_latency_tradeoff(
    config: DetectRepairSplitConfig,
    *,
    finding_rate: float,
    detector_role: str | None = None,
    regime: str = "uncontended_rd12",
    detector_recall: float = 0.90,
    monolithic_recall: float = 0.95,
    fix_acceptance_conditional: float = 0.85,
    baselines: VerifiedBaselineConstants | None = None,
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> TradeoffEvaluation:
    """Evaluate offline cost/latency/recall tradeoff at a given ``finding_rate``."""
    if not (0.0 <= finding_rate <= 1.0) or not math.isfinite(finding_rate):
        raise TopologyValidationError(
            f"finding_rate must be finite in [0.0, 1.0], got {finding_rate!r}"
        )
    if regime not in {"uncontended_rd12", "contended_live_region_lock"}:
        raise TopologyValidationError(f"Unsupported regime {regime!r}")

    catalog = role_catalog if role_catalog is not None else load_orchestrator_role_catalog()
    validate_config(config, catalog)
    base = baselines or VerifiedBaselineConstants()
    det_role = detector_role or config.detector_role_pool[0]
    if det_role not in config.detector_role_pool:
        raise TopologyValidationError(f"detector_role {det_role!r} not in pool")

    # Monolithic baseline: heavyweight fixer reviews every item (1 pass) and, when a
    # defect is present (rate ``finding_rate``), emits fix recommendations in-place
    # using already-prefilled context (paying incremental decode tokens only).
    mono_review_wall = _estimate_call_wall_ms(
        config.fixer_role,
        base.rd12_architect_mean_tokens_in,
        base.rd12_architect_mean_tokens_out,
        base,
        regime,
        catalog,
    )
    mono_extra_fix_tokens = max(
        0.0,
        base.monolithic_fix_completion_tokens - base.rd12_architect_mean_tokens_out,
    )
    if regime == "contended_live_region_lock" and config.fixer_role == "architect_general":
        mono_extra_fix_wall = (
            mono_extra_fix_tokens / base.lb2_architect_decode_tps
        ) * 1000.0
    else:
        mono_full_fix_wall = _estimate_call_wall_ms(
            config.fixer_role,
            base.rd12_architect_mean_tokens_in,
            base.monolithic_fix_completion_tokens,
            base,
            regime,
            catalog,
        )
        mono_extra_fix_wall = max(0.0, mono_full_fix_wall - mono_review_wall)
    mono_expected_wall = mono_review_wall + finding_rate * mono_extra_fix_wall

    mono_review_tokens = (
        base.rd12_architect_mean_tokens_in + base.rd12_architect_mean_tokens_out
    )
    mono_expected_tokens = mono_review_tokens + finding_rate * mono_extra_fix_tokens

    # Split topology: cheap detector reviews every item; fixer is consulted ONLY on
    # ``finding_emitted`` (rate ``finding_rate``), paying fresh prefill + decode.
    det_wall = _estimate_call_wall_ms(
        det_role,
        base.detector_prompt_tokens,
        base.detector_completion_tokens,
        base,
        regime,
        catalog,
    )
    fix_consult_wall = _estimate_call_wall_ms(
        config.fixer_role,
        base.fixer_consult_prompt_tokens,
        base.fixer_consult_completion_tokens,
        base,
        regime,
        catalog,
    )
    split_expected_wall = det_wall + finding_rate * fix_consult_wall

    det_tokens = base.detector_prompt_tokens + base.detector_completion_tokens
    fix_consult_tokens = (
        base.fixer_consult_prompt_tokens + base.fixer_consult_completion_tokens
    )
    split_expected_tokens = det_tokens + finding_rate * fix_consult_tokens

    # Break-even finding rate r* where split_expected == mono_expected
    # det + r*fix = mono_review + r*mono_extra  => r* = (mono_review - det) / (fix - mono_extra)
    denom_wall = fix_consult_wall - mono_extra_fix_wall
    if denom_wall <= 0:
        break_even_wall = 1.0 if mono_review_wall >= det_wall else 0.0
    else:
        break_even_wall = max(0.0, min(1.0, (mono_review_wall - det_wall) / denom_wall))

    denom_tok = fix_consult_tokens - mono_extra_fix_tokens
    if denom_tok <= 0:
        break_even_tokens = 1.0 if mono_review_tokens >= det_tokens else 0.0
    else:
        break_even_tokens = max(0.0, min(1.0, (mono_review_tokens - det_tokens) / denom_tok))

    wall_speedup = (
        mono_expected_wall / split_expected_wall if split_expected_wall > 0 else 0.0
    )
    token_ratio = (
        split_expected_tokens / mono_expected_tokens if mono_expected_tokens > 0 else 0.0
    )

    accepted_fix_rate_mono = (
        finding_rate * monolithic_recall * fix_acceptance_conditional
    )
    accepted_fix_rate_split = (
        finding_rate * detector_recall * fix_acceptance_conditional
    )
    cost_per_fix_mono = (
        mono_expected_wall / accepted_fix_rate_mono
        if accepted_fix_rate_mono > 0
        else None
    )
    cost_per_fix_split = (
        split_expected_wall / accepted_fix_rate_split
        if accepted_fix_rate_split > 0
        else None
    )

    return TradeoffEvaluation(
        regime=regime,
        finding_rate=round(finding_rate, 6),
        detector_role=det_role,
        fixer_role=config.fixer_role,
        monolithic_expected_wall_ms=round(mono_expected_wall, 4),
        split_expected_wall_ms=round(split_expected_wall, 4),
        wall_speedup_ratio=round(wall_speedup, 4),
        monolithic_expected_tokens=round(mono_expected_tokens, 4),
        split_expected_tokens=round(split_expected_tokens, 4),
        token_ratio=round(token_ratio, 4),
        break_even_finding_rate_wall=round(break_even_wall, 6),
        break_even_finding_rate_tokens=round(break_even_tokens, 6),
        detector_recall=detector_recall,
        monolithic_recall=monolithic_recall,
        effective_split_recall=round(detector_recall, 6),
        expected_cost_ms_per_accepted_fix_monolithic=(
            round(cost_per_fix_mono, 4) if cost_per_fix_mono is not None else None
        ),
        expected_cost_ms_per_accepted_fix_split=(
            round(cost_per_fix_split, 4) if cost_per_fix_split is not None else None
        ),
        cost_better_than_monolithic=(split_expected_wall < mono_expected_wall),
        provenance=base.provenance,
        live_inference_executed=False,
    )


def sweep_finding_rate(
    config: DetectRepairSplitConfig,
    *,
    rates: Sequence[float] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0),
    detector_role: str | None = None,
    regime: str = "uncontended_rd12",
    role_catalog: Mapping[str, RoleCatalogEntry] | None = None,
) -> list[TradeoffEvaluation]:
    """Run deterministic offline ``finding_rate`` sweep."""
    return [
        evaluate_cost_latency_tradeoff(
            config,
            finding_rate=float(r),
            detector_role=detector_role,
            regime=regime,
            role_catalog=role_catalog,
        )
        for r in rates
    ]


def build_step1_summary(
    *,
    registry_path: Path = DEFAULT_MODEL_REGISTRY_PATH,
    roles_py_path: Path = DEFAULT_ROLES_PY_PATH,
    lb1_receipt_path: Path = DEFAULT_LB1_RECEIPT_PATH,
    c27r3_receipt_path: Path = DEFAULT_C27R3_RECEIPT_PATH,
) -> dict[str, Any]:
    """Build complete Step 1 validation, mutation space, and offline sweep payload."""
    catalog = load_orchestrator_role_catalog(
        registry_path=registry_path, roles_py_path=roles_py_path
    )
    default_cfg = validate_config(DetectRepairSplitConfig(), catalog)
    mutation_space = DetectRepairMutationSpace()
    mutations = enumerate_valid_mutations(default_cfg, mutation_space, catalog)

    sweep_uncontended = sweep_finding_rate(
        default_cfg, regime="uncontended_rd12", role_catalog=catalog
    )
    sweep_contended = sweep_finding_rate(
        default_cfg, regime="contended_live_region_lock", role_catalog=catalog
    )
    coder_cfg = apply_mutation(
        default_cfg,
        {"param": "fixer_role", "new_value": "coder_escalation"},
        catalog,
    )
    sweep_coder_fixer = sweep_finding_rate(
        coder_cfg, regime="uncontended_rd12", role_catalog=catalog
    )

    lb1_meta: dict[str, Any] = {}
    if lb1_receipt_path.exists():
        lb1_raw = json.loads(lb1_receipt_path.read_text(encoding="utf-8"))
        rd12 = lb1_raw.get("lb1_attribution", {}).get("rd12_primary_attribution", {})
        lb1_meta = {
            "receipt_path": str(lb1_receipt_path),
            "rd12_mean_wall_per_call_ms": rd12.get("mean_wall_per_call_ms"),
            "rd12_mean_tokens_in": rd12.get("mean_tokens_in"),
            "rd12_mean_tokens_out": rd12.get("mean_tokens_out"),
        }

    c27_meta: dict[str, Any] = {}
    if c27r3_receipt_path.exists():
        c27_raw = json.loads(c27r3_receipt_path.read_text(encoding="utf-8"))
        c27_meta = {
            "receipt_path": str(c27r3_receipt_path),
            "candidate": c27_raw.get("candidate"),
            "llama_build_number": c27_raw.get("git_integration", {}).get("llama_build_number"),
            "gpu_execution": c27_raw.get("execution_constraints", {}).get("gpu_execution"),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_inference_executed": False,
        "default_config": default_cfg.to_dict(),
        "role_catalog_summary": {
            role_id: {
                "tier": entry.tier,
                "model_name": entry.model_name,
                "size_gb": entry.size_gb,
                "optimized_tps": entry.optimized_tps,
                "host_group": entry.host_group,
                "escalates_to": entry.escalates_to,
                "relative_cost_weight": entry.relative_cost_weight,
            }
            for role_id, entry in sorted(catalog.items())
        },
        "autopilot_mutation_count": len(mutations),
        "autopilot_mutations": mutations,
        "offline_sweeps": {
            "worker_to_architect_general_uncontended_rd12": [
                item.to_dict() for item in sweep_uncontended
            ],
            "worker_to_architect_general_contended_region_lock": [
                item.to_dict() for item in sweep_contended
            ],
            "worker_to_coder_escalation_uncontended_rd12": [
                item.to_dict() for item in sweep_coder_fixer
            ],
        },
        "baseline_references": {
            "lb1": lb1_meta,
            "c27_r3": c27_meta,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline HG-9 topology validation and sweep emission."""
    parser = argparse.ArgumentParser(description="HG-9 Detect/Repair Split Topology validator")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = build_step1_summary()
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
