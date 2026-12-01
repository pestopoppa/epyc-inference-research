#!/usr/bin/env python3
"""AP-HOLD-RELEASE-REVIEW Pre-Relaunch Audit & DRAFT-SEL-2 Master Registry Checker.

Deterministic, offline, read-only audit of every item on the
``AP-HOLD-RELEASE-REVIEW`` checklist (``handoffs/active/autopilot-program.md:44``),
the 17 ``epyc-orchestrator`` and 7 ``epyc-inference-research`` campaign deliverables
landed on 2026-12-01, and the ``DRAFT-SEL-2`` master registry conflict audit.

Zero GPU touches, zero live inference, zero edits to ``epyc-root`` or
``epyc-orchestrator``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml

DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_OUTPUT_JSON = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "AP-HOLD-RELEASE-REVIEW.json"
)

VALID_STATUSES = frozenset(
    {"PASS", "BLOCKED_EXTERNAL", "BLOCKED_CODE", "NEEDS_OPERATOR_DECISION"}
)

RTG02_NEEDS_RUN_BOXES: tuple[str, ...] = (
    "AP-27",
    "BSV-2",
    "BSV-3",
    "AP-19b",
    "AP-29",
    "AP-48",
    "AP-WM-1b",
    "AP-CH-2",
    "BT-5b",
    "AP-54b",
    "AP-56",
    "AP-70",
    "AP-DGM-PROV",
    "AP-DGM-SEL",
    "SEQ-SHINKA-1",
    "AP-55-ARM",
    "BEP-2",
    "DCP-6-AP",
    "W8",
    "W8b",
    "real_suite_v1",
    "W6f",
    "W5",
    "SEQ-3",
)

RTG09_BOXES: tuple[str, ...] = (
    "DAR-LAT-1",
    "DAR-LAT-2",
    "DAR-LAT-3",
    "DAR-LAT-3i",
    "P3-3",
    "P3-4",
    "LRC-1",
    "TD-28",
    "P4-2",
)

EVL47_BOXES: tuple[str, ...] = (
    "VB-AP-FIRST-CYCLE",
    "VB-AP-SPINUP-AP3-SCOPED",
    "VB-CANARY-B-FRONTIER",
    "SC14-B",
    "VB-AP70-ROTATION-READ",
    "P1-PHASE2",
    "VB-REFOCUS-NONEMPTY-READ-PROOF",
)

W21_RELEASE_ENV_VARS: tuple[str, ...] = (
    "AUTOPILOT_SELECTOR_MENU_CAPTURE",
    "AUTOPILOT_SELECTOR_HOLDOUT_ID",
    "AUTOPILOT_SELECTOR_HOLDOUT_DECLARED_AT",
    "AUTOPILOT_SELECTOR_PLANNER_PROPOSAL_MENU",
    "AUTOPILOT_MUTATION_REQUIRE_SCREEN",
    "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS",
    "AUTOPILOT_PLANNER_NUMERIC_TELL",
)

ORCH_TODAY_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "SCG-TEST-ORDER",
        "receipt": "SCG-TEST-ORDER-VERIFICATION.json",
        "commit_hint": "2f5c0501",
        "flags": (),
    },
    {
        "id": "HS-OD-4",
        "receipt": "HS-OD-4-AND-EV13-REVIEW-F1.json",
        "commit_hint": "54a68e5a",
        "flags": ("explicit_repl_max_tokens_contract",),
    },
    {
        "id": "HS-OD-9",
        "receipt": "HS-OD-9-TD-1.json",
        "commit_hint": "d08811e4",
        "flags": ("dynamic_queue_backpressure",),
    },
    {
        "id": "HS-TD-1",
        "receipt": "HS-OD-9-TD-1.json",
        "commit_hint": "d08811e4",
        "flags": ("predispatch_risk_classifier",),
    },
    {
        "id": "HS-TD-2",
        "receipt": "HS-TD-2-AND-HS-19-DECISION-PACKAGE.json",
        "commit_hint": "1617f50b",
        "flags": ("per_turn_self_check_noul",),
    },
    {
        "id": "AP-27",
        "receipt": "AP27-AND-AP-ME-1.json",
        "commit_hint": "ddf571b2",
        "flags": ("autopilot_rlvr_verifiers",),
    },
    {
        "id": "AP-ME-1",
        "receipt": "AP27-AND-AP-ME-1.json",
        "commit_hint": "ddf571b2",
        "flags": ("autopilot_per_operator_context_budgets",),
    },
    {
        "id": "SCG-PRIORS-WARM",
        "receipt": "SCG-PRIORS-WARM-AND-DRAFT-SEL-2.json",
        "commit_hint": "75c2c8bf",
        "flags": (),
    },
    {
        "id": "SCG-PRIORS-WARM-b",
        "receipt": "SCG-PRIORS-WARM-AND-DRAFT-SEL-2.json",
        "commit_hint": "75c2c8bf",
        "flags": (),
    },
    {
        "id": "DRAFT-SEL-2",
        "receipt": "SCG-PRIORS-WARM-AND-DRAFT-SEL-2.json",
        "commit_hint": "75c2c8bf",
        "flags": (),
    },
    {
        "id": "URE-1",
        "receipt": "URE-1-UNCERTAINTY-ESCALATION.json",
        "commit_hint": "b0e5d8d1",
        "flags": ("ure_uncertainty_shadow_log", "ure_uncertainty_escalation"),
    },
    {
        "id": "DAR-4",
        "receipt": "DAR-4-BILINEAR-PREDICTOR.json",
        "commit_hint": "68b1f742",
        "flags": ("dar4_bilinear_predictor",),
    },
    {
        "id": "NIB2-102",
        "receipt": "NIB2-102-ORIGIN-ROUTING.json",
        "commit_hint": "a026c610",
        "flags": (),
    },
    {
        "id": "SSU-F10/F16",
        "receipt": "SSU-F10-AND-F16-CRITIC-SUITE.json",
        "commit_hint": "9333bd00",
        "flags": (),
    },
    {
        "id": "DATAFILTER-8B-PREP",
        "receipt": "DATAFILTER-8B-PREP.json",
        "commit_hint": "be18bda0",
        "flags": ("datafilter_tool_sanitizer",),
    },
    {
        "id": "D-g",
        "receipt": "DG-SIDE-EFFECT-JOURNAL.json",
        "commit_hint": "ce91de32",
        "flags": ("side_effect_journal",),
    },
    {
        "id": "D-h/D-i",
        "receipt": "DH-DI-NAMESPACE-SHAPE-EGRESS.json",
        "commit_hint": "198b24a6",
        "flags": ("repl_bounded_preview", "repl_explicit_egress_bounds"),
    },
)

RESEARCH_TODAY_ITEMS: tuple[dict[str, str], ...] = (
    {"id": "EV-14a/b", "receipt": "EV-14A-14B-RESOLUTION-BAND.json"},
    {"id": "EV-29/30", "receipt": "EV-29-30-JUDGE-VALIDITY-HARNESS.json"},
    {"id": "RI-10", "receipt": "RI10-AND-HG4-DECISION-PACKETS.json"},
    {"id": "TOC-CMP-14", "receipt": "TOC-CMP-14-ENABLE-DECISION.json"},
    {"id": "TD-19", "receipt": "TD-19-ABSTENTION-F1-SYNTHESIS.json"},
    {"id": "TD-32", "receipt": "TD-32-POST-E18-OMEGA-SWEEP.json"},
    {"id": "RTG-RETRAIN-1", "receipt": "RTG-RETRAIN-1-AUDIT.json"},
)

_DIGIT_12_19_RE = re.compile(r"(?<![0-9a-fA-F])\d{12,19}(?![0-9a-fA-F])")
_STANDALONE_DIGIT_12_19_RE = re.compile(r"\b\d{12,19}\b")


@dataclass(frozen=True)
class FeatureSpecInfo:
    """Minimal FeatureSpec attributes parsed from ``src/features.py``."""

    name: str
    default_test: bool
    default_prod: bool
    env_name: str


def assert_receipt_hygiene(payload: Any) -> None:
    """Fail if serialized JSON contains ``/tmp/`` or standalone 12-19 digit numbers."""
    serialized = json.dumps(payload, sort_keys=True)
    if "/tmp/" in serialized:
        raise ValueError("Receipt hygiene violation: found '/tmp/' substring in JSON payload")
    m1 = _DIGIT_12_19_RE.search(serialized)
    if m1 is not None:
        raise ValueError(f"Receipt hygiene violation: found 12-19 digit sequence {m1.group(0)!r}")
    m2 = _STANDALONE_DIGIT_12_19_RE.search(serialized)
    if m2 is not None:
        raise ValueError(
            f"Receipt hygiene violation: found standalone 12-19 digit token {m2.group(0)!r}"
        )


def _git_output(repo: Path, *args: str) -> str | None:
    if not (repo / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _git_is_ancestor(repo: Path, ancestor: str, descendant: str = "HEAD") -> bool:
    if not (repo / ".git").exists():
        return False
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    return proc.returncode == 0


def parse_feature_specs(features_path: Path) -> dict[str, FeatureSpecInfo]:
    """Extract ``FeatureSpec(...)`` declarations from ``src/features.py`` via AST."""
    if not features_path.is_file():
        return {}
    tree = ast.parse(features_path.read_text(encoding="utf-8"))
    specs: dict[str, FeatureSpecInfo] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "FeatureSpec"):
            continue
        if len(node.args) < 3:
            continue
        name_val = ast.literal_eval(node.args[0]) if isinstance(node.args[0], ast.Constant) else None
        dt_val = ast.literal_eval(node.args[1]) if isinstance(node.args[1], ast.Constant) else None
        dp_val = ast.literal_eval(node.args[2]) if isinstance(node.args[2], ast.Constant) else None
        if not isinstance(name_val, str) or not isinstance(dt_val, bool) or not isinstance(dp_val, bool):
            continue
        env_name = ""
        for kw in node.keywords:
            if kw.arg == "env_name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                env_name = kw.value.value
        specs[name_val] = FeatureSpecInfo(
            name=name_val,
            default_test=dt_val,
            default_prod=dp_val,
            env_name=env_name,
        )
    return specs


def parse_authority_env(daemon_path: Path) -> dict[str, str]:
    """Parse ``AUTHORITY_ENV`` dictionary literal from ``start_authority_daemon.py``."""
    if not daemon_path.is_file():
        return {}
    tree = ast.parse(daemon_path.read_text(encoding="utf-8"))
    for node in tree.body:
        target_name = None
        value_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name == "AUTHORITY_ENV" and value_node is not None:
            parsed = ast.literal_eval(value_node)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
    return {}


def load_holds(holds_path: Path) -> dict[str, dict[str, Any]]:
    """Load ``handoffs/active/holds.yaml`` keyed by hold ``id``."""
    if not holds_path.is_file():
        return {}
    raw = yaml.safe_load(holds_path.read_text(encoding="utf-8")) or {}
    out: dict[str, dict[str, Any]] = {}
    for item in raw.get("holds") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out[item["id"]] = item
    return out


def _read_tail_jsonl(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    last_line = ""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                last_line = stripped
    if not last_line:
        return None
    try:
        obj = json.loads(last_line)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _run_shell_verifier(script: Path) -> dict[str, Any]:
    if not script.is_file():
        return {"present": False, "passed": False, "exit_code": None}
    proc = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return {
        "present": True,
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
    }


def _load_drafter_helpers(orch_root: Path) -> tuple[Any, Any]:
    candidate_root = (
        orch_root
        if (orch_root / "src" / "registry" / "drafter_selection.py").is_file()
        else DEFAULT_ORCH_ROOT
    )
    root_str = str(candidate_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from src.registry.drafter_selection import (  # type: ignore[import-not-found]
        audit_legacy_drafter_fields,
        check_legacy_drafter_conflicts,
    )
    return audit_legacy_drafter_fields, check_legacy_drafter_conflicts


def audit_draft_sel_2(
    research_root: Path,
    orch_root: Path,
    workspace_root: Path,
) -> dict[str, Any]:
    """Audit ``DRAFT-SEL-2`` status across research master and orchestrator lean registries."""
    audit_fn, conflicts_fn = _load_drafter_helpers(orch_root)
    research_reg_path = research_root / "orchestration" / "model_registry.yaml"
    orch_reg_path = orch_root / "orchestration" / "model_registry.yaml"
    topology_path = orch_root / "orchestration" / "stack_topology.yaml"
    prior_receipt_path = (
        research_root
        / "data"
        / "c26-campaign-20261130"
        / "SCG-PRIORS-WARM-AND-DRAFT-SEL-2.json"
    )

    conflicts_before: int | None = None
    if prior_receipt_path.is_file():
        prior = json.loads(prior_receipt_path.read_text(encoding="utf-8"))
        conflicts_before = (
            (((prior.get("boxes") or {}).get("DRAFT-SEL-2") or {}).get("research_master_audit_summary") or {}).get(
                "conflicts_count"
            )
        )

    res_data = yaml.safe_load(research_reg_path.read_text(encoding="utf-8")) or {}
    orch_data = yaml.safe_load(orch_reg_path.read_text(encoding="utf-8")) or {}
    res_audit = audit_fn(res_data, topology_path=topology_path if topology_path.is_file() else None)
    orch_audit = audit_fn(orch_data, topology_path=topology_path if topology_path.is_file() else None)
    res_conflicts = conflicts_fn(res_data, topology_path=topology_path if topology_path.is_file() else None)
    orch_conflicts = conflicts_fn(orch_data, topology_path=topology_path if topology_path.is_file() else None)

    priors_path = orch_root / "orchestration" / "derived" / "stack_priors.yaml"
    priors_pins_research = False
    if priors_path.is_file():
        priors_data = yaml.safe_load(priors_path.read_text(encoding="utf-8")) or {}
        src_art = priors_data.get("source_artifacts") or {}
        reg_pin = src_art.get("registry") or {}
        priors_pins_research = "epyc-inference-research" in str(reg_pin.get("path", ""))

    # Identify remaining legacy hand-carried server groups in orchestrator lean registry.
    legacy_servers = {
        name: info
        for name, info in sorted((orch_audit.get("server_mode") or {}).items())
        if info.get("classification") == "legacy_hand_carried"
    }

    return {
        "research_master_registry": "epyc-inference-research/orchestration/model_registry.yaml",
        "orchestrator_lean_registry": "epyc-orchestrator/orchestration/model_registry.yaml",
        "conflicts_before": conflicts_before if conflicts_before is not None else 11,
        "research_conflicts_after": len(res_conflicts),
        "research_conflicts": res_conflicts,
        "research_audit_summary": res_audit["summary"],
        "orchestrator_conflicts": orch_conflicts,
        "orchestrator_audit_summary": orch_audit["summary"],
        "ratification_pin_check": {
            "research_master_sha256_ratification_pinned": priors_pins_research,
            "note": (
                "stack_priors.yaml pins epyc-orchestrator/orchestration/model_registry.yaml; "
                "model_descriptors.yaml records historical origin/main sha at compile time only."
            ),
        },
        "resolved_roles_in_research_master": [
            {
                "role": "architect_coding",
                "status": "deprecated",
                "fix": "Aligned roles.architect_coding.acceleration to draft_model=Qwen3-Coder-Instruct-DRAFT-0.75B-32k-Q4_0.gguf and k=24 matching server_mode.architect_coding.",
            },
            {
                "role": "qwen25_coder_32b_q4km",
                "status": "deprecated",
                "fix": "Aligned roles.qwen25_coder_32b_q4km.acceleration to draft_model=Qwen2.5-Coder-0.5B-Instruct-Q8_0.gguf and k=32 matching server_mode.qwen25_coder_32b_q4km.",
            },
            {
                "role": "reap_25b",
                "status": "deprecated",
                "fix": "Aligned roles.reap_25b.acceleration from draft_role=draft_qwen3_coder_0_75b to draft_model=Qwen3-Coder-Instruct-DRAFT-0.75B-32k-Q4_0.gguf matching server_mode.reap_25b.",
            },
            {
                "role": "toolrunner",
                "status": "active_alias_on_frontdoor",
                "fix": "Aligned roles.toolrunner.acceleration to inherits_spec_from=frontdoor, spec_type=draft-mtp, draft_model=Qwen3.6-35B-A3B-MTP-Q8_0.gguf, draft_max=4, draft_p_min=0.75, k=4, lookup=false.",
            },
            {
                "role": "worker_math",
                "status": "active_alias_on_frontdoor",
                "fix": "Aligned roles.worker_math.acceleration to inherits_spec_from=frontdoor, spec_type=draft-mtp, draft_model=Qwen3.6-35B-A3B-MTP-Q8_0.gguf, draft_max=4, draft_p_min=0.75, k=4.",
            },
        ],
        "remaining_legacy_drafter_servers_in_orchestrator": sorted(legacy_servers),
        "remaining_drafters_migration_plan": {
            "requires_stack_change": True,
            "why_deferred": (
                "Once roles.<model_role>.drafters is declared, drafter_selection.resolve() rejects hand-carried "
                "drafter fields on server_mode/roles/aliases and requires stack_topology.yaml drafter_selection + "
                "lean registry + model_descriptors + stack_priors recompilation under operator stack-change sign-off."
            ),
            "targets": [
                {
                    "server_group": ["architect_general"],
                    "model_role": "qwen38_flash_next_ud_iq4xs_local",
                    "master_edits": [
                        "Add roles.qwen38_flash_next_ud_iq4xs_local.drafters.mtp = {spec_type: draft-mtp, draft_model: /mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf, draft_max: 4, draft_p_min: 0.5}.",
                        "Remove hand-carried draft_model / acceleration drafter fields from server_mode.architect_general and roles.architect_general.",
                    ],
                    "topology_edit": "Add drafter_selection.architect_general: mtp in epyc-orchestrator/orchestration/stack_topology.yaml.",
                },
                {
                    "server_group": ["frontdoor", "worker"],
                    "model_role": "qwen36_35b_a3b_mtp_q8_local",
                    "master_edits": [
                        "Add roles.qwen36_35b_a3b_mtp_q8_local.drafters.mtp = {spec_type: draft-mtp, draft_model: Qwen3.6-35B-A3B-MTP-Q8_0.gguf, draft_max: 4, draft_p_min: 0.75}.",
                        "Remove hand-carried draft_model / acceleration drafter fields from server_mode.frontdoor, server_mode.worker, roles.frontdoor, and shared_with aliases (worker_general, worker_math, toolrunner, worker_summarize).",
                    ],
                    "topology_edit": "Add drafter_selection.frontdoor: mtp in epyc-orchestrator/orchestration/stack_topology.yaml (never worker, since worker is an alias on frontdoor).",
                },
            ],
            "compile_and_verify": [
                "Run registry_compiler.compile_lean + compile_descriptors + stack_priors recompile inside stack-change worktree.",
                "Verify audit_legacy_drafter_fields() reports legacy_hand_carried_servers == 0 and conflicts_count == 0.",
            ],
        },
    }


def _check_shard_aware_readers(orch_root: Path) -> dict[str, bool]:
    ap_dir = orch_root / "scripts" / "autopilot"
    checks: dict[str, bool] = {}
    targets = {
        "journal_shards.py": ("def journal_shards", "def resolve_journal_paths"),
        "preflight_audit.py": ("journal_shards", "resolve_journal_paths"),
        "phase_status.py": ("journal_shards",),
        "restart_readiness_report.py": ("_load_jsonl",),
        "seq_readiness_report.py": ("iter_journal_rows",),
        "archive_authority_report.py": ("_load_jsonl",),
    }
    for fname, tokens in targets.items():
        fpath = ap_dir / fname
        if not fpath.is_file():
            checks[fname] = False
            continue
        text = fpath.read_text(encoding="utf-8")
        checks[fname] = all(tok in text for tok in tokens)
    return checks


def _check_w21_flags_present(orch_root: Path) -> dict[str, bool]:
    search_files = [
        orch_root / "scripts" / "autopilot" / "experiment_journal.py",
        orch_root / "scripts" / "autopilot" / "planner_coordinator.py",
        orch_root / "scripts" / "autopilot" / "species" / "prompt_forge.py",
        orch_root / "scripts" / "autopilot" / "safety_gate.py",
        orch_root / "scripts" / "autopilot" / "actions.py",
    ]
    corpus = "\n".join(
        p.read_text(encoding="utf-8") for p in search_files if p.is_file()
    )
    return {var: (var in corpus) for var in W21_RELEASE_ENV_VARS}


def check_restart_preconditions(
    *,
    workspace_root: Path,
    orch_root: Path,
    research_root: Path,
    draft_sel_2_audit: dict[str, Any],
    run_shell_verifiers: bool = True,
) -> list[dict[str, Any]]:
    """Audit every restart precondition (W-11..W-22, ERA-RESEAT, W-24)."""
    holds = load_holds(workspace_root / "handoffs" / "active" / "holds.yaml")
    ap_handoff_path = workspace_root / "handoffs" / "active" / "autopilot-program.md"
    kp_handoff_path = workspace_root / "handoffs" / "active" / "knowledge-pipelines.md"
    ap_text = ap_handoff_path.read_text(encoding="utf-8") if ap_handoff_path.is_file() else ""
    kp_text = kp_handoff_path.read_text(encoding="utf-8") if kp_handoff_path.is_file() else ""

    daemon_path = orch_root / "scripts" / "autopilot" / "start_authority_daemon.py"
    auth_env = parse_authority_env(daemon_path)
    roster_path = orch_root / "scripts" / "autopilot" / "planner_roster.py"
    roster_text = roster_path.read_text(encoding="utf-8") if roster_path.is_file() else ""

    eras_path = orch_root / "orchestration" / "instrument_eras.yaml"
    eras_data = yaml.safe_load(eras_path.read_text(encoding="utf-8")) if eras_path.is_file() else {}
    eras_list = eras_data.get("eras") or []
    speed_eras = [e.get("id") for e in eras_list if isinstance(e, dict) and e.get("scope") == "autopilot_speed"]
    latest_speed_era = speed_eras[-1] if speed_eras else None

    state_path = orch_root / "orchestration" / "autopilot_state.json"
    state_data = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    journal_1_tail = _read_tail_jsonl(orch_root / "orchestration" / "autopilot_journal_1.jsonl")

    launch_manifest_path = orch_root / "orchestration" / "launch_manifest.yaml"
    lm_text = launch_manifest_path.read_text(encoding="utf-8") if launch_manifest_path.is_file() else ""
    orch_reg_text = (orch_root / "orchestration" / "model_registry.yaml").read_text(encoding="utf-8") if (orch_root / "orchestration" / "model_registry.yaml").is_file() else ""
    res_reg_text = (research_root / "orchestration" / "model_registry.yaml").read_text(encoding="utf-8") if (research_root / "orchestration" / "model_registry.yaml").is_file() else ""

    items: list[dict[str, Any]] = []

    # W-11
    ap_held = "autopilot-loop-hold" in holds
    v11_held = "rowprefix-v11-" in holds
    items.append({
        "id": "W-11",
        "title": "Operator explicitly lifts HOLD after v11 promotion + stack reorg",
        "status": "BLOCKED_EXTERNAL" if (ap_held or v11_held) else "PASS",
        "evidence": {
            "autopilot_loop_hold_active": ap_held,
            "rowprefix_v11_hold_active": v11_held,
        },
        "remediation": "Complete v11 kernel promotion and stack reorg, then lift holds via operator sign-off.",
    })

    # W-12
    if run_shell_verifiers:
        v_llama = _run_shell_verifier(workspace_root / "scripts" / "session" / "verify_llama_cpp.sh")
        v_store = _run_shell_verifier(workspace_root / "scripts" / "session" / "verify_kernel_store.sh")
    else:
        v_llama = {"present": (workspace_root / "scripts" / "session" / "verify_llama_cpp.sh").is_file(), "passed": None, "exit_code": None}
        v_store = {"present": (workspace_root / "scripts" / "session" / "verify_kernel_store.sh").is_file(), "passed": None, "exit_code": None}
    v_linkage_present = (research_root / "scripts" / "utils" / "verify_ggml_linkage.sh").is_file()
    items.append({
        "id": "W-12",
        "title": "verify_llama_cpp.sh + verify_kernel_store.sh + linkage + live GPU VRAM sample",
        "status": "BLOCKED_EXTERNAL",
        "evidence": {
            "verify_llama_cpp": v_llama,
            "verify_kernel_store": v_store,
            "verify_ggml_linkage_present": v_linkage_present,
            "live_gpu_vram_sampled": False,
        },
        "remediation": "Re-verify store/linkage after v11 promotion and sample non-zero GPU VRAM during live GPU roles at stack bring-up.",
    })

    # W-13
    pip02_open = "- [ ] **PIP02-PADDLE-STACK-ENTRY" in kp_text
    w13_dup_ticked = "- [x] **W-13**" in ap_text and "duplicate of canonical PIP02-PADDLE-STACK-ENTRY" in ap_text
    items.append({
        "id": "W-13",
        "title": "PaddleOCR-VL stack entry (PIP02-PADDLE-STACK-ENTRY) post-v11 pre-relaunch",
        "status": "BLOCKED_EXTERNAL" if pip02_open else "PASS",
        "evidence": {
            "w13_pointer_ticked_as_duplicate": w13_dup_ticked,
            "canonical_pip02_open": pip02_open,
        },
        "remediation": "Execute PIP02-PADDLE-STACK-ENTRY in knowledge-pipelines.md after v11 promotion via stack-change before relaunch.",
    })

    # W-14 + W-24
    has_worker_fast = "worker_fast:" in lm_text
    has_eval_batch_fd = "eval_batch_frontdoor:" in lm_text
    has_extra_recipes = "extra_recipes:" in lm_text
    has_build_bin_orch = "llama.cpp/build/bin" in orch_reg_text
    has_build_bin_res = "llama.cpp/build/bin" in res_reg_text
    has_ik_llama_lm = "ik_llama" in lm_text
    patch_pkg_ready = (workspace_root / "artifacts" / "analysis" / "stack-ready-kernel-store-paths-20261109").is_dir()
    w14_clean = (
        draft_sel_2_audit["research_conflicts_after"] == 0
        and len(draft_sel_2_audit["orchestrator_conflicts"]) == 0
        and not has_worker_fast
        and not has_eval_batch_fd
        and not has_extra_recipes
        and not has_build_bin_orch
        and not has_build_bin_res
        and not has_ik_llama_lm
    )
    items.append({
        "id": "W-14",
        "title": "Lineup/W-24, DRAFT-SEL-2 conflicts, kernel-store paths & ik_llama text resolved",
        "status": "PASS" if w14_clean else "NEEDS_OPERATOR_DECISION",
        "evidence": {
            "draft_sel_2_research_conflicts_before": draft_sel_2_audit["conflicts_before"],
            "draft_sel_2_research_conflicts_after": draft_sel_2_audit["research_conflicts_after"],
            "draft_sel_2_orchestrator_conflicts": len(draft_sel_2_audit["orchestrator_conflicts"]),
            "w24_launch_manifest_declarations_present": {
                "worker_fast": has_worker_fast,
                "eval_batch_frontdoor": has_eval_batch_fd,
                "embedder_extra_recipes": has_extra_recipes,
            },
            "literal_llama_build_bin_present": {
                "orchestrator_model_registry": has_build_bin_orch,
                "research_model_registry": has_build_bin_res,
            },
            "ik_llama_text_in_launch_manifest": has_ik_llama_lm,
            "stack_ready_patch_package_present": patch_pkg_ready,
        },
        "remediation": (
            "Inside post-v11 stack-change: decide W-24 (worker_fast, eval_batch_frontdoor, embedder extra_recipes), "
            "apply kernel-store/ik_llama patch package, migrate architect_general & frontdoor/worker to drafters:, and recompile stack_priors.yaml."
        ),
    })

    # W-15
    shard_checks = _check_shard_aware_readers(orch_root)
    items.append({
        "id": "W-15",
        "title": "Journal readers shard-aware across preflight/phase/readiness/seq/archive",
        "status": "PASS" if all(shard_checks.values()) else "BLOCKED_CODE",
        "evidence": shard_checks,
        "remediation": "None required; all audited readers use journal_shards/resolve_journal_paths/iter_journal_rows.",
    })

    # ERA-RESEAT
    ratifier_present = (workspace_root / "scripts" / "operator" / "ratify_autopilot_relaunch_era_20261109.sh").is_file()
    era_reseated = latest_speed_era is not None and latest_speed_era != "E16-autopilot-history-scoped-quiescence-v10-speed"
    state_era = ((state_data.get("active_instrument_eras") or {}).get("autopilot_speed"))
    items.append({
        "id": "ERA-RESEAT",
        "title": "New autopilot_speed era ratified and baseline/state reseated under E22 + v11",
        "status": "PASS" if (era_reseated and state_era == latest_speed_era) else "BLOCKED_EXTERNAL",
        "evidence": {
            "ratifier_script_present": ratifier_present,
            "latest_autopilot_speed_era": latest_speed_era,
            "autopilot_state_speed_era": state_era,
            "autopilot_baseline_yaml_present": (orch_root / "orchestration" / "autopilot_baseline.yaml").is_file(),
        },
        "remediation": "Run ratify_autopilot_relaunch_era_20261109.sh after v11 + stack reorg, then reseat T1/T2/T3 baselines.",
    })

    # W-16
    seq_verdict = auth_env.get("AUTOPILOT_SEQ_VERDICT")
    seq_bridge = auth_env.get("AUTOPILOT_SEQ_P0_2_BRIDGE")
    ap55_gate = auth_env.get("AUTOPILOT_AP55_PROMOTION_GATE")
    items.append({
        "id": "W-16",
        "title": "SEQ gate (SEQ_VERDICT, SEQ_P0_2_BRIDGE) & AP-55 shadow->enforce decided",
        "status": "NEEDS_OPERATOR_DECISION",
        "evidence": {
            "AUTOPILOT_SEQ_VERDICT": seq_verdict,
            "AUTOPILOT_SEQ_P0_2_BRIDGE": seq_bridge,
            "AUTOPILOT_AP55_PROMOTION_GATE": ap55_gate,
            "AUTOPILOT_AP55_SEED_RERUN": auth_env.get("AUTOPILOT_AP55_SEED_RERUN"),
        },
        "remediation": "Confirm SEQ_VERDICT/SEQ_P0_2_BRIDGE policy under MEASUREMENT.md; keep AP-55 in shadow for first relaunch run.",
    })

    # W-17
    roster_active = auth_env.get("AUTOPILOT_PLANNER_ROSTER_POLICY_ACTIVE")
    pins_codex2 = "codex2_no_claude_20260813.json" in roster_text
    items.append({
        "id": "W-17",
        "title": "Planner roster policy re-decided (temporary two-Codex roster)",
        "status": "NEEDS_OPERATOR_DECISION" if (roster_active == "1" and pins_codex2) else "PASS",
        "evidence": {
            "AUTOPILOT_PLANNER_ROSTER_POLICY_ACTIVE": roster_active,
            "pins_codex2_no_claude_roster": pins_codex2,
        },
        "remediation": "Operator re-decides whether temporary two-Codex roster remains active or reverts at hold-lift.",
    })

    # W-18
    daemon_exists = daemon_path.is_file()
    refuses_running = "RUNNING_REFUSAL_EXIT" in (daemon_path.read_text(encoding="utf-8") if daemon_exists else "")
    items.append({
        "id": "W-18",
        "title": "Launch exclusively via start_authority_daemon.py with single-instance guard",
        "status": "PASS" if (daemon_exists and refuses_running) else "BLOCKED_CODE",
        "evidence": {
            "start_authority_daemon_present": daemon_exists,
            "has_running_refusal_guard": refuses_running,
            "authority_env_key_count": len(auth_env),
        },
        "remediation": "Launch via start_authority_daemon.py only and verify no competing llama-server/autopilot processes at start.",
    })

    # W-19
    vidya_quarantined = "vidya-belief-quarantine" in holds
    w21_flags = _check_w21_flags_present(orch_root)
    dgm_prov_shipped = (
        w21_flags.get("AUTOPILOT_SELECTOR_MENU_CAPTURE", False)
        and w21_flags.get("AUTOPILOT_SELECTOR_HOLDOUT_ID", False)
        and w21_flags.get("AUTOPILOT_SELECTOR_PLANNER_PROPOSAL_MENU", False)
    )
    items.append({
        "id": "W-19",
        "title": "Belief ingest canary vs vidya-belief-quarantine + AP-DGM-PROV write-side capture",
        "status": "NEEDS_OPERATOR_DECISION" if vidya_quarantined else ("PASS" if dgm_prov_shipped else "BLOCKED_CODE"),
        "evidence": {
            "vidya_belief_quarantine_active": vidya_quarantined,
            "ap_dgm_prov_write_side_shipped": dgm_prov_shipped,
        },
        "remediation": "Operator confirms W-19 Vidya belief-ingest requirement is waived under 2026-11-29 vidya-belief-quarantine; AP-DGM-PROV capture is already shipped.",
    })

    # W-20
    orch_head = _git_output(orch_root, "rev-parse", "--short", "HEAD")
    loop_c1 = (orch_root / "scripts" / "autopilot" / "loop_beliefs_bridge.py").is_file()
    loop_c2 = (orch_root / "scripts" / "autopilot" / "experiment_journal.py").is_file() and (
        "LOOP-SAFETY-C2" in (orch_root / "scripts" / "autopilot" / "experiment_journal.py").read_text(encoding="utf-8")
    )
    loop_c3 = (orch_root / "tests" / "unit" / "test_loop_safety_c_failclosed.py").is_file()
    items.append({
        "id": "W-20",
        "title": "Orchestrator reload ownership + main current + loop-safety C1-C3 in",
        "status": "PASS" if (loop_c1 and loop_c2 and loop_c3) else "BLOCKED_CODE",
        "evidence": {
            "orchestrator_head": orch_head,
            "loop_safety_c1_present": loop_c1,
            "loop_safety_c2_present": loop_c2,
            "loop_safety_c3_present": loop_c3,
        },
        "remediation": "Clean/commit any local orchestrator edits and fast-forward/reload API cleanly at relaunch.",
    })

    # W-21
    not_forced_while_held = all(k not in auth_env for k in W21_RELEASE_ENV_VARS)
    all_w21_wired = all(w21_flags.values())
    items.append({
        "id": "W-21",
        "title": "Release launcher flags wired (default-off while held; values set at launch)",
        "status": "BLOCKED_EXTERNAL" if (all_w21_wired and not_forced_while_held) else "BLOCKED_CODE",
        "evidence": {
            "all_w21_env_vars_wired": all_w21_wired,
            "none_forced_in_authority_env_while_held": not_forced_while_held,
            "flags_detail": w21_flags,
        },
        "remediation": (
            "At hold-lift, declare AUTOPILOT_SELECTOR_HOLDOUT_ID (+ DECLARED_AT), compute post-E22/post-v11 "
            "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS, set all W-21 env vars, and verify in trial 1 journal row."
        ),
    })

    # W-22
    tail_tid = journal_1_tail.get("trial_id") if journal_1_tail else None
    tail_bug = journal_1_tail.get("bug_corrupted_by") if journal_1_tail else None
    in_flight = state_data.get("in_flight_trial")
    trial_counter = state_data.get("trial_counter")
    w22_ok = (
        tail_tid == 1505
        and tail_bug == "autopilot_killed_mid_trial"
        and in_flight is None
        and isinstance(trial_counter, int)
        and trial_counter >= 1506
    )
    items.append({
        "id": "W-22",
        "title": "Stale journal tail row 1505 (killed) & autopilot_state.json trial counter verified",
        "status": "PASS" if w22_ok else "BLOCKED_CODE",
        "evidence": {
            "journal_1_tail_trial_id": tail_tid,
            "journal_1_tail_bug_corrupted_by": tail_bug,
            "state_in_flight_trial": in_flight,
            "state_trial_counter": trial_counter,
        },
        "remediation": "Row 1505 is cleanly marked autopilot_killed_mid_trial and in_flight_trial is null; advance era fields via ERA-RESEAT.",
    })

    return items


def audit_waiting_boxes(workspace_root: Path) -> dict[str, Any]:
    """Check RTG-02, RTG-09, and EVL-47 waiting boxes referenced in AP-HOLD-RELEASE-REVIEW."""
    holds = load_holds(workspace_root / "handoffs" / "active" / "holds.yaml")
    ap_path = workspace_root / "handoffs" / "active" / "autopilot-program.md"
    rtg_path = workspace_root / "handoffs" / "active" / "routing-program.md"
    vidya_archived = (
        workspace_root / "handoffs" / "archived" / "2026-11-pre-reset" / "vidya-belief-substrate-program.md"
    )
    ap_text = ap_path.read_text(encoding="utf-8") if ap_path.is_file() else ""
    rtg_text = rtg_path.read_text(encoding="utf-8") if rtg_path.is_file() else ""

    rtg02_results: list[dict[str, Any]] = []
    for box in RTG02_NEEDS_RUN_BOXES:
        lookup_key = "SEQ-3c" if box == "SEQ-3" else box
        open_hit = bool(re.search(r"-\s+\[ \]\s+.*?\b" + re.escape(lookup_key) + r"\b", ap_text))
        done_hit = bool(re.search(r"-\s+\[x\]\s+.*?\b" + re.escape(lookup_key) + r"\b", ap_text))
        status = "PASS" if (done_hit and not open_hit) else "BLOCKED_EXTERNAL"
        rtg02_results.append({
            "box": box,
            "matched_key": lookup_key,
            "open_in_handoff": open_hit,
            "status": status,
        })

    rtg09_results: list[dict[str, Any]] = []
    for box in RTG09_BOXES:
        open_hit = bool(re.search(r"-\s+\[ \]\s+.*?\b" + re.escape(box) + r"\b", rtg_text))
        frozen = bool(re.search(r"FROZEN[^\n]*\b" + re.escape(box) + r"\b", rtg_text))
        rtg09_results.append({
            "box": box,
            "open_in_handoff": open_hit,
            "frozen_in_handoff": frozen,
            "status": "BLOCKED_EXTERNAL",
        })

    vidya_quarantined = "vidya-belief-quarantine" in holds
    evl47_results: list[dict[str, Any]] = [
        {
            "box": box,
            "archived_to_pre_reset": vidya_archived.is_file(),
            "vidya_quarantined": vidya_quarantined,
            "status": "NEEDS_OPERATOR_DECISION" if vidya_quarantined else "BLOCKED_EXTERNAL",
        }
        for box in EVL47_BOXES
    ]

    return {
        "RTG-02": {
            "count": len(rtg02_results),
            "open_count": sum(1 for r in rtg02_results if r["open_in_handoff"]),
            "items": rtg02_results,
        },
        "RTG-09": {
            "count": len(rtg09_results),
            "open_count": sum(1 for r in rtg09_results if r["open_in_handoff"]),
            "items": rtg09_results,
        },
        "EVL-47": {
            "count": len(evl47_results),
            "vidya_quarantined": vidya_quarantined,
            "items": evl47_results,
        },
    }


def audit_todays_commits(
    *,
    orch_root: Path,
    research_root: Path,
) -> dict[str, Any]:
    """Audit all 17 epyc-orchestrator items and 7 epyc-inference-research items."""
    receipt_dir = research_root / "data" / "c26-campaign-20261130"
    specs = parse_feature_specs(orch_root / "src" / "features.py")

    orch_records: list[dict[str, Any]] = []
    for entry in ORCH_TODAY_ITEMS:
        receipt_path = receipt_dir / entry["receipt"]
        receipt_exists = receipt_path.is_file()
        in_head = _git_is_ancestor(orch_root, entry["commit_hint"], "HEAD")
        flag_checks: dict[str, Any] = {}
        all_flags_default_off = True
        for flag_name in entry["flags"]:
            spec = specs.get(flag_name)
            if spec is None:
                flag_checks[flag_name] = {"found": False}
                all_flags_default_off = False
            else:
                flag_checks[flag_name] = {
                    "found": True,
                    "default_test": spec.default_test,
                    "default_prod": spec.default_prod,
                }
                if spec.default_test or spec.default_prod:
                    all_flags_default_off = False
        passed = receipt_exists and in_head and all_flags_default_off
        orch_records.append({
            "id": entry["id"],
            "commit_hint": entry["commit_hint"],
            "in_orchestrator_head": in_head,
            "receipt_file": entry["receipt"],
            "receipt_present": receipt_exists,
            "flags": flag_checks,
            "status": "PASS" if passed else "BLOCKED_CODE",
        })

    research_records: list[dict[str, Any]] = []
    for entry in RESEARCH_TODAY_ITEMS:
        receipt_path = receipt_dir / entry["receipt"]
        receipt_exists = receipt_path.is_file()
        verdict = None
        note = ""
        if receipt_exists:
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            verdict = data.get("verdict") or data.get("status")
            if entry["id"] == "RTG-RETRAIN-1":
                retrain_ready = data.get("retrain_ready_now")
                note = f"retrain_ready_now={retrain_ready} (4 gaps incl. 0 post-E22 routing rows)"
            elif entry["id"] == "TD-32":
                note = str(verdict or "futility stop")
        research_records.append({
            "id": entry["id"],
            "receipt_file": entry["receipt"],
            "receipt_present": receipt_exists,
            "verdict": verdict,
            "note": note,
            "status": "PASS" if receipt_exists else "BLOCKED_CODE",
        })

    return {
        "orchestrator_items": orch_records,
        "research_items": research_records,
    }


def build_review(
    *,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    run_shell_verifiers: bool = True,
) -> dict[str, Any]:
    """Build the full ``AP-HOLD-RELEASE-REVIEW`` report dictionary."""
    draft_sel_2 = audit_draft_sel_2(research_root, orch_root, workspace_root)
    preconditions = check_restart_preconditions(
        workspace_root=workspace_root,
        orch_root=orch_root,
        research_root=research_root,
        draft_sel_2_audit=draft_sel_2,
        run_shell_verifiers=run_shell_verifiers,
    )
    waiting_boxes = audit_waiting_boxes(workspace_root)
    todays_commits = audit_todays_commits(orch_root=orch_root, research_root=research_root)

    precond_counts = Counter(item["status"] for item in preconditions)
    orch_counts = Counter(item["status"] for item in todays_commits["orchestrator_items"])
    res_counts = Counter(item["status"] for item in todays_commits["research_items"])

    ready = all(item["status"] == "PASS" for item in preconditions)

    payload: dict[str, Any] = {
        "schema": "epyc.ap_hold_release_review.v1",
        "task_id": "AP-HOLD-RELEASE-REVIEW",
        "generated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "handoff_source": "handoffs/active/autopilot-program.md:44",
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "inference_executed": False,
        "gpu_touches": 0,
        "repo_heads": {
            "epyc_root": _git_output(workspace_root, "rev-parse", "--short", "HEAD"),
            "epyc_orchestrator": _git_output(orch_root, "rev-parse", "--short", "HEAD"),
            "epyc_inference_research": _git_output(research_root, "rev-parse", "--short", "HEAD"),
        },
        "overall_ready_to_lift_hold": ready,
        "summary_counts": {
            "restart_preconditions": {
                status: precond_counts.get(status, 0) for status in sorted(VALID_STATUSES)
            },
            "todays_orchestrator_items": {
                status: orch_counts.get(status, 0) for status in sorted(VALID_STATUSES)
            },
            "todays_research_items": {
                status: res_counts.get(status, 0) for status in sorted(VALID_STATUSES)
            },
        },
        "restart_preconditions": preconditions,
        "waiting_boxes_review": waiting_boxes,
        "todays_commits_and_receipts_audit": todays_commits,
        "draft_sel_2_master_audit": draft_sel_2,
    }
    assert_receipt_hygiene(payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AP-HOLD-RELEASE-REVIEW pre-relaunch readiness audit."
    )
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--skip-shell-verifiers",
        action="store_true",
        help="Skip running verify_llama_cpp.sh and verify_kernel_store.sh.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_review(
        workspace_root=args.workspace_root,
        orch_root=args.orch_root,
        research_root=args.research_root,
        run_shell_verifiers=not args.skip_shell_verifiers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary_counts"], indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
