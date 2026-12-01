#!/usr/bin/env python3
"""TB-3 Production Ceiling Inventory & Knee Audit (read-only).

Audits every orchestrator role's live reasoning/generation budget ceilings:
  - ``reasoning_budget_easy`` / ``reasoning_budget_hard`` and
    ``generation_max_tokens_easy`` / ``generation_max_tokens_hard`` defaults
    from ``epyc-orchestrator/src/config/models.py`` + ``src/config/__init__.py``
  - ``max_tokens_multiplier`` and ``generation_defaults.n_tokens`` from
    ``epyc-orchestrator/orchestration/model_registry.yaml``
  - ``thinking_budget`` / ``thinking_budget_tokens`` defaults and reserve caps
    from ``src/api/models/requests.py``, ``src/backends/repl_thinking_budget.py``,
    ``src/api/routes/chat_pipeline/routing_decision.py``, and ``src/features.py``

Cross-references every role against available TB-1 / CAP-04 pilot knees (when
supplied via ``--tb1-knees`` or present as valid TB-1 measurements), clearly
labeling unmeasured or invalid-prefix knees as ``AWAITING_TB1_KNEE``.

Zero live inference, zero writes to ``epyc-orchestrator`` or ``epyc-root``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import yaml

DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_CAP04_SUMMARY = Path("/mnt/raid0/llm/tmp/brf-cap04/job/out/summary.json")
DEFAULT_TB7_MINING = (
    DEFAULT_ORCH_ROOT
    / "orchestration"
    / "reports"
    / "reasoning_effort"
    / "tb7_budget_mining.json"
)

AWAITING_TB1_KNEE = "AWAITING_TB1_KNEE"
BELOW_KNEE_VERDICT = "BELOW_KNEE_SILENT_QUALITY_LOSS"
OK_ABOVE_KNEE_VERDICT = "OK_ABOVE_KNEE"


def _round6(val: float | None) -> float | None:
    if val is None:
        return None
    return round(float(val), 6)


def _literal_eval_or_none(node: ast.AST | None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def _parse_class_annotations_and_defaults(
    path: Path, class_name: str
) -> dict[str, dict[str, Any]]:
    """Extract class-attribute defaults and Pydantic Field bounds via AST."""
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    target_cls: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            target_cls = node
            break
    if target_cls is None:
        return {}

    fields: dict[str, dict[str, Any]] = {}
    for stmt in target_cls.body:
        name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            value_node = stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                value_node = stmt.value
        if not name or value_node is None:
            continue

        entry: dict[str, Any] = {}
        if isinstance(value_node, ast.Call):
            fn_name = ""
            if isinstance(value_node.func, ast.Name):
                fn_name = value_node.func.id
            elif isinstance(value_node.func, ast.Attribute):
                fn_name = value_node.func.attr
            if fn_name in {"Field", "PydanticField"}:
                for kw in value_node.keywords:
                    if kw.arg in {"default", "ge", "le", "gt", "lt"}:
                        entry[kw.arg] = _literal_eval_or_none(kw.value)
        else:
            entry["default"] = _literal_eval_or_none(value_node)

        if entry:
            fields[name] = entry
    return fields


def _parse_module_constants(path: Path, names: set[str]) -> dict[str, Any]:
    """Extract top-level literal constants from a Python module via AST."""
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id in names:
                    found[tgt.id] = _literal_eval_or_none(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id in names and stmt.value is not None:
                found[stmt.target.id] = _literal_eval_or_none(stmt.value)
    return found


def _parse_feature_defaults(path: Path, feature_names: set[str]) -> dict[str, bool | None]:
    """Extract default booleans from FeatureSpec(...) calls in src/features.py."""
    defaults: dict[str, bool | None] = {name: None for name in feature_names}
    if not path.is_file():
        return defaults
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if fn_name != "FeatureSpec" or len(node.args) < 2:
            continue
        spec_name = _literal_eval_or_none(node.args[0])
        spec_default = _literal_eval_or_none(node.args[1])
        if isinstance(spec_name, str) and spec_name in feature_names:
            defaults[spec_name] = bool(spec_default) if isinstance(spec_default, bool) else None
    return defaults


def extract_orchestrator_budget_defaults(orch_root: Path = DEFAULT_ORCH_ROOT) -> dict[str, Any]:
    """Read global reasoning/thinking budget defaults from epyc-orchestrator ASTs."""
    models_py = orch_root / "src" / "config" / "models.py"
    config_init_py = orch_root / "src" / "config" / "__init__.py"
    requests_py = orch_root / "src" / "api" / "models" / "requests.py"
    routing_decision_py = (
        orch_root / "src" / "api" / "routes" / "chat_pipeline" / "routing_decision.py"
    )
    repl_budget_py = orch_root / "src" / "backends" / "repl_thinking_budget.py"
    features_py = orch_root / "src" / "features.py"

    chat_cfg = _parse_class_annotations_and_defaults(models_py, "ChatPipelineConfig")
    chat_settings = _parse_class_annotations_and_defaults(
        config_init_py, "ChatPipelineSettings"
    ) or _parse_class_annotations_and_defaults(config_init_py, "ChatSettings")
    chat_request = _parse_class_annotations_and_defaults(requests_py, "ChatRequest")
    routing_consts = _parse_module_constants(
        routing_decision_py, {"DEFAULT_ROUTING_DECODE_RESERVE_TOKENS"}
    )
    repl_consts = _parse_module_constants(
        repl_budget_py, {"DEFAULT_ANSWER_FLOOR_TOKENS", "ANSWER_FLOOR_ENV"}
    )
    feat_defaults = _parse_feature_defaults(
        features_py, {"repl_thinking_budget", "thinking_budget_headroom"}
    )

    tb_req = chat_request.get("thinking_budget", {})
    return {
        "source_repo": str(orch_root),
        "reasoning_budget_easy": {
            "default": chat_cfg.get("reasoning_budget_easy", {}).get("default"),
            "env_var": "ORCHESTRATOR_CHAT_REASONING_BUDGET_EASY",
            "ge": chat_settings.get("reasoning_budget_easy", {}).get("ge"),
            "le": chat_settings.get("reasoning_budget_easy", {}).get("le"),
            "per_role_override_in_registry": False,
        },
        "reasoning_budget_hard": {
            "default": chat_cfg.get("reasoning_budget_hard", {}).get("default"),
            "env_var": "ORCHESTRATOR_CHAT_REASONING_BUDGET_HARD",
            "ge": chat_settings.get("reasoning_budget_hard", {}).get("ge"),
            "le": chat_settings.get("reasoning_budget_hard", {}).get("le"),
            "per_role_override_in_registry": False,
        },
        "generation_max_tokens_easy": {
            "default": chat_cfg.get("generation_max_tokens_easy", {}).get("default"),
            "env_var": "ORCHESTRATOR_CHAT_GENERATION_MAX_TOKENS_EASY",
            "ge": chat_settings.get("generation_max_tokens_easy", {}).get("ge"),
            "le": chat_settings.get("generation_max_tokens_easy", {}).get("le"),
        },
        "generation_max_tokens_hard": {
            "default": chat_cfg.get("generation_max_tokens_hard", {}).get("default"),
            "env_var": "ORCHESTRATOR_CHAT_GENERATION_MAX_TOKENS_HARD",
            "ge": chat_settings.get("generation_max_tokens_hard", {}).get("ge"),
            "le": chat_settings.get("generation_max_tokens_hard", {}).get("le"),
        },
        "try_cheap_first_max_tokens": chat_cfg.get("try_cheap_first_max_tokens", {}).get(
            "default"
        ),
        "thinking_budget_tokens": {
            "request_thinking_budget_default": tb_req.get("default", 0),
            "request_ge": tb_req.get("ge"),
            "request_le": tb_req.get("le"),
            "effective_wire_default": None,
            "omitted_on_wire_when_zero": True,
            "repl_thinking_budget_flag_default": feat_defaults.get("repl_thinking_budget"),
            "thinking_budget_headroom_flag_default": feat_defaults.get("thinking_budget_headroom"),
            "answer_floor_tokens_default": repl_consts.get("DEFAULT_ANSWER_FLOOR_TOKENS"),
        },
        "default_routing_decode_reserve_tokens": routing_consts.get(
            "DEFAULT_ROUTING_DECODE_RESERVE_TOKENS"
        ),
    }


def load_cap04_pilot_context(summary_path: Path | None) -> dict[str, Any]:
    """Load CAP-04 pilot summary metadata while enforcing nested-prefix invalidity."""
    if summary_path is None or not summary_path.is_file():
        return {"present": False, "nested_derivation_valid": None, "roles": {}}
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    nested_valid = bool(raw.get("nested_derivation_valid", False))
    tb_section = raw.get("TB", {})
    roles_out: dict[str, dict[str, Any]] = {}
    for role_name, role_data in tb_section.items():
        if not isinstance(role_data, dict):
            continue
        s32 = role_data.get("suite@32768", {})
        roles_out[role_name] = {
            "items": role_data.get("_items"),
            "nested_derivation_valid": nested_valid,
            "raw_pilot_knee_discarded": role_data.get("_knee"),
            "valid_32k_cell": {
                "n": s32.get("n"),
                "acc_overall": _round6(s32.get("acc_overall")),
                "acc_finished": _round6(s32.get("acc_finished")),
                "trunc_rate": _round6(s32.get("trunc_rate")),
                "n_truncated": s32.get("n_truncated"),
                "mean_tokens": _round6(s32.get("mean_tokens")),
            }
            if isinstance(s32, dict) and s32
            else None,
            "tb1_knee_admissible": False if not nested_valid else True,
            "note": (
                "CAP-04 nested-prefix check failed (0/4 fresh 8k prefix match); "
                "sub-32k cells invalid; only 32k cell is valid observation."
                if not nested_valid
                else "CAP-04 nested derivation marked valid."
            ),
        }
    return {
        "present": True,
        "path": str(summary_path),
        "at": raw.get("at"),
        "nested_derivation_valid": nested_valid,
        "nested_check": {
            "n": raw.get("_nested_check", {}).get("n"),
            "ok": raw.get("_nested_check", {}).get("ok"),
        },
        "roles": roles_out,
    }


def load_tb7_realized_demand(tb7_path: Path | None) -> dict[str, dict[str, Any]]:
    """Summarize TB-7 realized-demand lower bounds per route (NOT a TB-1 knee)."""
    if tb7_path is None or not tb7_path.is_file():
        return {}
    raw = json.loads(tb7_path.read_text(encoding="utf-8"))
    by_route: dict[str, list[dict[str, Any]]] = {}
    for row in raw.get("per_task_class_model_recommendations", []):
        if not isinstance(row, dict):
            continue
        route = str(row.get("route", "")).strip()
        if not route:
            continue
        by_route.setdefault(route, []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for route, rows in sorted(by_route.items()):
        max_rec = max(int(r.get("recommended_budget_tokens", 0)) for r in rows)
        top_classes = [
            str(r.get("task_class", ""))
            for r in rows
            if int(r.get("recommended_budget_tokens", 0)) == max_rec
        ]
        summary[route] = {
            "max_recommended_budget_tokens": max_rec,
            "task_classes_count": len(rows),
            "peak_demand_classes": sorted(top_classes),
            "caveat": "TB-7 realized-demand lower bound (pre-Qwen3.6/3.8 swap; not a TB-1 knee).",
        }
    return summary


def load_tb1_knees(knees_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load externally measured valid TB-1 knees keyed by role name."""
    if knees_path is None or not knees_path.is_file():
        return {}
    raw = json.loads(knees_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "roles" in raw and isinstance(raw["roles"], dict):
        raw = raw["roles"]
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid TB-1 knees payload in {knees_path}: expected JSON object")
    out: dict[str, dict[str, Any]] = {}
    for role, entry in raw.items():
        if isinstance(entry, int) and not isinstance(entry, bool):
            out[str(role)] = {"knee_tokens": entry, "valid": True}
        elif isinstance(entry, dict):
            out[str(role)] = dict(entry)
    return out


def _resolve_server_mode_entry(
    role_name: str, role_data: dict[str, Any], server_mode: dict[str, Any]
) -> tuple[str | None, dict[str, Any]]:
    """Resolve the server_mode entry (or alias host) for a role."""
    if role_name in server_mode and isinstance(server_mode[role_name], dict):
        sm = server_mode[role_name]
        alias = sm.get("alias_of")
        if alias and alias in server_mode and isinstance(server_mode[alias], dict):
            return str(alias), sm
        return role_name, sm

    # Check shared_with lists across server_mode hosts
    for host_name, sm in server_mode.items():
        if not isinstance(sm, dict):
            continue
        shared = sm.get("shared_with") or []
        if role_name in shared:
            return str(host_name), sm

    # Fallback: model.shared_gguf_with
    shared_with = role_data.get("model", {}).get("shared_gguf_with")
    if isinstance(shared_with, str) and shared_with in server_mode:
        return shared_with, server_mode[shared_with]

    return None, {}


def _evaluate_role_against_knee(
    *,
    role_name: str,
    tier: str | None,
    max_tokens_multiplier: int | None,
    generation_n_tokens: int | None,
    reasoning_budget_easy: int | None,
    reasoning_budget_hard: int | None,
    thinking_budget_tokens_default: int | None,
    default_decode_reserve: int | None,
    serving_n_ctx: int | None,
    knee_entry: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """Evaluate a role's ceilings against a measured TB-1 knee (or AWAITING_TB1_KNEE)."""
    notes: list[str] = []
    if max_tokens_multiplier is None and tier in {"A", "B", "C"}:
        notes.append("max_tokens_multiplier_unset_on_active_tier_role")
    if reasoning_budget_easy is None and reasoning_budget_hard is None:
        notes.append("reasoning_budget_easy_hard_unset_globally")

    if not knee_entry or not knee_entry.get("valid", True) or knee_entry.get("knee_tokens") is None:
        return AWAITING_TB1_KNEE, notes

    knee = int(knee_entry["knee_tokens"])
    below_reasons: list[str] = []

    for label, val in (
        ("reasoning_budget_easy", reasoning_budget_easy),
        ("reasoning_budget_hard", reasoning_budget_hard),
        ("thinking_budget_tokens_default", thinking_budget_tokens_default),
    ):
        if isinstance(val, int) and val > 0 and val < knee:
            below_reasons.append(f"{label}={val} < knee={knee}")

    if isinstance(generation_n_tokens, int) and generation_n_tokens > 0 and generation_n_tokens < knee:
        below_reasons.append(f"generation_defaults.n_tokens={generation_n_tokens} < knee={knee}")

    if isinstance(serving_n_ctx, int) and serving_n_ctx > 0 and serving_n_ctx < knee:
        below_reasons.append(f"serving_n_ctx={serving_n_ctx} < knee={knee}")

    # When caller omits max_tokens, routing reserves DEFAULT_ROUTING_DECODE_RESERVE_TOKENS (4096)
    if (
        isinstance(default_decode_reserve, int)
        and default_decode_reserve > 0
        and default_decode_reserve < knee
        and max_tokens_multiplier is None
    ):
        below_reasons.append(
            f"default_routing_decode_reserve={default_decode_reserve} < knee={knee} (and no max_tokens_multiplier)"
        )

    if below_reasons:
        notes.extend(below_reasons)
        return BELOW_KNEE_VERDICT, notes

    return OK_ABOVE_KNEE_VERDICT, notes


def build_tb3_inventory(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    registry_path: Path | None = None,
    tb1_knees_path: Path | None = None,
    cap04_summary_path: Path | None = DEFAULT_CAP04_SUMMARY,
    tb7_mining_path: Path | None = DEFAULT_TB7_MINING,
) -> dict[str, Any]:
    """Build the complete TB-3 production ceiling inventory across all roles."""
    reg_path = registry_path or (orch_root / "orchestration" / "model_registry.yaml")
    if not reg_path.is_file():
        raise FileNotFoundError(f"model_registry.yaml not found at {reg_path}")

    registry = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
    roles_dict = registry.get("roles") or {}
    server_mode_dict = registry.get("server_mode") or {}
    runtime_defaults = registry.get("runtime_defaults") or {}

    global_defaults = extract_orchestrator_budget_defaults(orch_root)
    cap04_context = load_cap04_pilot_context(cap04_summary_path)
    tb7_floors = load_tb7_realized_demand(tb7_mining_path)
    tb1_knees = load_tb1_knees(tb1_knees_path)

    easy_default = global_defaults["reasoning_budget_easy"]["default"]
    hard_default = global_defaults["reasoning_budget_hard"]["default"]
    tb_default = global_defaults["thinking_budget_tokens"]["effective_wire_default"]
    decode_reserve = global_defaults["default_routing_decode_reserve_tokens"]

    # Collect every entry in `roles:` plus any `server_mode:` role absent from `roles:` (e.g. `worker`).
    ordered_role_names: list[tuple[str, str]] = [(name, "roles") for name in roles_dict.keys()]
    for sm_name in server_mode_dict.keys():
        if sm_name not in roles_dict:
            ordered_role_names.append((sm_name, "server_mode_only"))

    inventory_roles: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()

    for role_name, source_section in ordered_role_names:
        role_data = (
            roles_dict.get(role_name)
            if source_section == "roles"
            else server_mode_dict.get(role_name)
        ) or {}
        model_data = role_data.get("model") if isinstance(role_data.get("model"), dict) else {}
        gen_data = (
            role_data.get("generation_defaults")
            if isinstance(role_data.get("generation_defaults"), dict)
            else {}
        )
        tier = role_data.get("tier")
        host_role, sm_entry = _resolve_server_mode_entry(role_name, role_data, server_mode_dict)

        host_sm = (
            server_mode_dict.get(host_role, {})
            if host_role and isinstance(server_mode_dict.get(host_role), dict)
            else sm_entry
        )
        serving_shape = (
            host_sm.get("serving_shape")
            if isinstance(host_sm.get("serving_shape"), dict)
            else {}
        )
        role_serving = (
            role_data.get("serving") if isinstance(role_data.get("serving"), dict) else {}
        )
        serving_n_ctx = serving_shape.get("n_ctx") or role_serving.get("n_ctx")
        ctk = (
            sm_entry.get("chat_template_kwargs")
            if isinstance(sm_entry.get("chat_template_kwargs"), dict)
            else host_sm.get("chat_template_kwargs")
            if isinstance(host_sm.get("chat_template_kwargs"), dict)
            else {}
        )

        max_tokens_multiplier = model_data.get("max_tokens_multiplier")
        if max_tokens_multiplier is None and isinstance(role_data.get("max_tokens_multiplier"), int):
            max_tokens_multiplier = role_data.get("max_tokens_multiplier")

        gen_n_tokens = gen_data.get("n_tokens")
        model_name = (
            model_data.get("name")
            if model_data
            else role_data.get("model") if isinstance(role_data.get("model"), str) else None
        )

        knee_entry = tb1_knees.get(role_name)
        verdict, gap_notes = _evaluate_role_against_knee(
            role_name=role_name,
            tier=tier,
            max_tokens_multiplier=max_tokens_multiplier,
            generation_n_tokens=gen_n_tokens,
            reasoning_budget_easy=easy_default,
            reasoning_budget_hard=hard_default,
            thinking_budget_tokens_default=tb_default,
            default_decode_reserve=decode_reserve,
            serving_n_ctx=serving_n_ctx,
            knee_entry=knee_entry,
        )

        cap04_role = cap04_context.get("roles", {}).get(role_name)
        if knee_entry and knee_entry.get("valid", True) and knee_entry.get("knee_tokens") is not None:
            tb1_knee_block: dict[str, Any] = {
                "status": "MEASURED",
                "knee_tokens": int(knee_entry["knee_tokens"]),
                "suite": knee_entry.get("suite"),
                "truncation_rate": _round6(knee_entry.get("truncation_rate")),
                "source": str(tb1_knees_path) if tb1_knees_path else "external",
            }
        else:
            tb1_knee_block = {
                "status": AWAITING_TB1_KNEE,
                "knee_tokens": None,
                "cap04_pilot_observation": cap04_role,
            }

        tier_key = str(tier or "unset")
        tier_counts[tier_key] += 1
        verdict_counts[verdict] += 1

        inventory_roles.append(
            {
                "role": role_name,
                "source_section": source_section,
                "tier": tier,
                "model_name": model_name,
                "architecture": model_data.get("architecture"),
                "quant": model_data.get("quant"),
                "ctx_max": model_data.get("ctx_max") or model_data.get("max_context"),
                "serving_host_role": host_role,
                "alias_of": role_data.get("alias_of") or sm_entry.get("alias_of"),
                "shared_with": sm_entry.get("shared_with") or [],
                "serving_n_ctx": serving_n_ctx,
                "max_tokens_multiplier": max_tokens_multiplier,
                "max_tokens_multiplier_is_explicit": max_tokens_multiplier is not None,
                "reasoning_budget_easy": easy_default,
                "reasoning_budget_hard": hard_default,
                "generation_max_tokens_easy": global_defaults["generation_max_tokens_easy"][
                    "default"
                ],
                "generation_max_tokens_hard": global_defaults["generation_max_tokens_hard"][
                    "default"
                ],
                "thinking_budget_tokens_default": tb_default,
                "thinking_budget_wire_omitted_by_default": True,
                "generation_defaults_n_tokens": gen_n_tokens,
                "disable_thinking": model_data.get("disable_thinking"),
                "reasoning_mode": model_data.get("reasoning"),
                "chat_template_enable_thinking": ctk.get("enable_thinking"),
                "chat_template_reasoning_effort": ctk.get("reasoning_effort"),
                "effective_routing_decode_reserve_tokens": decode_reserve,
                "tb1_knee": tb1_knee_block,
                "tb7_realized_demand_floor": tb7_floors.get(role_name),
                "ceiling_audit_verdict": verdict,
                "ceiling_gap_notes": gap_notes,
            }
        )

    roles_with_mult = [
        r["role"] for r in inventory_roles if r["max_tokens_multiplier"] is not None
    ]
    roles_without_mult = [
        r["role"] for r in inventory_roles if r["max_tokens_multiplier"] is None
    ]

    return {
        "schema": "epyc.tb3_budget_ceiling_inventory.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "registry_path": str(reg_path),
        "runtime_defaults": {
            "context_length": runtime_defaults.get("context_length"),
            "server_default_context_length": (
                runtime_defaults.get("server_defaults", {}).get("context_length")
            ),
            "context_limits": runtime_defaults.get("context_limits") or {},
        },
        "global_config_defaults": global_defaults,
        "cap04_pilot_context": cap04_context,
        "summary": {
            "total_roles_inventoried": len(inventory_roles),
            "roles_from_registry_roles": sum(
                1 for r in inventory_roles if r["source_section"] == "roles"
            ),
            "roles_from_server_mode_only": sum(
                1 for r in inventory_roles if r["source_section"] == "server_mode_only"
            ),
            "roles_by_tier": dict(sorted(tier_counts.items())),
            "roles_with_max_tokens_multiplier_count": len(roles_with_mult),
            "roles_with_max_tokens_multiplier": roles_with_mult,
            "roles_without_max_tokens_multiplier_count": len(roles_without_mult),
            "roles_without_max_tokens_multiplier": roles_without_mult,
            "verdicts": dict(sorted(verdict_counts.items())),
            "audit_ready_for_tb1_knees": True,
        },
        "roles": inventory_roles,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TB-3 read-only audit of production reasoning/generation budget ceilings."
    )
    parser.add_argument(
        "--orch-root",
        type=Path,
        default=DEFAULT_ORCH_ROOT,
        help="Path to epyc-orchestrator repository (read-only)",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Optional override path to model_registry.yaml",
    )
    parser.add_argument(
        "--tb1-knees",
        type=Path,
        default=None,
        help="Optional JSON file mapping role -> measured TB-1 knee",
    )
    parser.add_argument(
        "--cap04-summary",
        type=Path,
        default=DEFAULT_CAP04_SUMMARY,
        help="Optional CAP-04 pilot summary.json path",
    )
    parser.add_argument(
        "--tb7-mining",
        type=Path,
        default=DEFAULT_TB7_MINING,
        help="Optional TB-7 realized-demand mining JSON path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write inventory JSON to this path (prints summary to stdout if omitted)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = build_tb3_inventory(
        orch_root=args.orch_root,
        registry_path=args.registry,
        tb1_knees_path=args.tb1_knees,
        cap04_summary_path=args.cap04_summary,
        tb7_mining_path=args.tb7_mining,
    )
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(
            f"TB-3 inventory written to {args.output} "
            f"(roles={report['summary']['total_roles_inventoried']}, "
            f"verdicts={report['summary']['verdicts']})"
        )
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
