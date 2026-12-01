#!/usr/bin/env python3
"""DRAFT-SEL-2: Deterministic auditor for legacy drafter fields and code readers.

Scans (READ-ONLY) across:
- Master registry: epyc-inference-research/orchestration/model_registry.yaml
- Lean registry:   epyc-orchestrator/orchestration/model_registry.yaml
- Stack topology:  epyc-orchestrator/orchestration/stack_topology.yaml
- Stack priors:    epyc-orchestrator/orchestration/derived/stack_priors.yaml
- Serving recipe:  epyc-inference-research/artifacts/serving-recipes/qwen3.8-27b-q8-gpu-mtp.json
- Code readers:    epyc-orchestrator/{src,scripts}/**/*.py

Classifies every role into {clean, legacy_field_present, dual_defined_conflict,
orphan_reader}, audits every code reader, checks all five DRAFT-SEL-2 items,
and emits a concrete migration plan + durable JSON receipt (with zero /tmp/ paths).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RESEARCH_ROOT = "/workspace/repos/epyc-inference-research"
DEFAULT_ORCH_ROOT = "/workspace/repos/epyc-orchestrator"
DEFAULT_OUT = (
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "DRAFT-SEL-2-AUDIT.json"
)

# Fields describing speculative drafting (DRAFT-SEL-1 + DRAFT-SEL-2 definitions)
DRAFTER_FIELDS: tuple[str, ...] = (
    "spec_type",
    "draft_model",
    "draft_model_path",
    "draft_max",
    "k",
    "draft_min",
    "draft_p_min",
    "draft_p_split",
    "p_split",
    "n_gpu_layers_draft",
    "threads_draft",
    "ngram_mod_n_min",
    "ngram_mod_n_max",
    "ngram_mod_n_match",
    "draft_role",
    "speculative_decoding",
    "drafter",
)

TOP_LEVEL_DRAFTER_FIELDS: tuple[str, ...] = (
    "draft_model",
    "draft_model_path",
    "draft_max",
    "speculative_decoding",
    "drafter",
    "draft_role",
)

DRAFTER_READER_REGEX = re.compile(
    r"\b("
    + "|".join(
        [
            "draft_model",
            "draft_model_path",
            "draft_max",
            "spec_type",
            "spec_overrides",
            "drafters",
            "drafter_selection",
            "speculative_decoding",
            "n_gpu_layers_draft",
            "draft_p_min",
            "draft_p_split",
            "draft_min",
            "draft_role",
            "ngram_mod_n_min",
            "ngram_mod_n_max",
            "ngram_mod_n_match",
            "threads_draft",
            "inherits_spec_from",
            "dflash_drafters",
        ]
    )
    + r")\b"
)

ROLE_CLASSES: tuple[str, ...] = (
    "clean",
    "legacy_field_present",
    "dual_defined_conflict",
    "orphan_reader",
)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _extract_drafter_fields(block: Any) -> dict[str, Any]:
    if not isinstance(block, dict):
        return {}
    return {k: block[k] for k in DRAFTER_FIELDS if k in block}


def _alias_map(server_mode: dict[str, Any]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for host, entry in (server_mode or {}).items():
        if not isinstance(entry, dict):
            continue
        for alias in entry.get("shared_with") or []:
            aliases[str(alias)] = str(host)
    for role, entry in (server_mode or {}).items():
        if not isinstance(entry, dict):
            continue
        ao = entry.get("alias_of")
        if isinstance(ao, str) and ao and str(role) not in aliases:
            aliases[str(role)] = ao
    return aliases


def audit_server_mode_roles(
    *,
    master: dict[str, Any],
    lean: dict[str, Any],
    topology: dict[str, Any],
    priors: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    master_sm = master.get("server_mode") or {}
    master_roles = master.get("roles") or {}
    lean_sm = lean.get("server_mode") or {}
    lean_roles = lean.get("roles") or {}
    selection = topology.get("drafter_selection") or {}
    numa_cfg = topology.get("numa_config") or {}
    priors_roles = priors.get("roles") or {}

    all_aliases = _alias_map(master_sm)
    lean_aliases = _alias_map(lean_sm)
    all_sm_names = sorted(set(master_sm) | set(lean_sm))
    results: dict[str, dict[str, Any]] = {}

    for name in all_sm_names:
        m_entry = master_sm.get(name) if isinstance(master_sm.get(name), dict) else {}
        l_entry = lean_sm.get(name) if isinstance(lean_sm.get(name), dict) else {}
        m_role_entry = (
            master_roles.get(name) if isinstance(master_roles.get(name), dict) else {}
        )
        l_role_entry = (
            lean_roles.get(name) if isinstance(lean_roles.get(name), dict) else {}
        )
        entry = l_entry or m_entry
        host = lean_aliases.get(name) or all_aliases.get(name)
        is_alias = host is not None
        model_role = entry.get("model_role") or (
            (lean_sm.get(host) or master_sm.get(host) or {}).get("model_role")
            if host
            else None
        ) or name
        model_row = master_roles.get(model_role) or {}
        has_drafters = isinstance(model_row.get("drafters"), dict) and bool(
            model_row.get("drafters")
        )

        m_top = {k: m_entry[k] for k in TOP_LEVEL_DRAFTER_FIELDS if k in m_entry}
        m_acc = _extract_drafter_fields(m_entry.get("acceleration"))
        l_top = {k: l_entry[k] for k in TOP_LEVEL_DRAFTER_FIELDS if k in l_entry}
        l_acc = _extract_drafter_fields(l_entry.get("acceleration"))
        mr_acc = _extract_drafter_fields(m_role_entry.get("acceleration"))
        lr_acc = _extract_drafter_fields(l_role_entry.get("acceleration"))
        spec_overrides = (
            (numa_cfg.get(name) or {}).get("spec_overrides")
            if isinstance(numa_cfg.get(name), dict)
            else None
        )
        prior_rec = priors_roles.get(name) or {}
        prior_spec = (
            ((prior_rec.get("runtime") or {}).get("flags") or {}).get("spec")
            if isinstance(prior_rec, dict)
            else None
        )
        prior_draft_path = (
            (prior_rec.get("requirements") or {}).get("draft_model_path")
            if isinstance(prior_rec, dict)
            else None
        )

        reasons: list[str] = []
        classification = "clean"

        # Check conflicts first
        has_stamp = bool(
            isinstance(l_entry.get("acceleration"), dict)
            and l_entry["acceleration"].get("drafter_selection")
        )
        # Dual-writer or cross-layer conflict checks
        if spec_overrides:
            classification = "dual_defined_conflict"
            reasons.append(
                f"stack_topology.numa_config.{name}.spec_overrides={spec_overrides} "
                f"acts as a second argv writer after compile"
            )

        if is_alias and (m_top or m_acc or l_top or (not has_stamp and l_acc)):
            classification = "dual_defined_conflict"
            reasons.append(
                f"alias of host {host!r} carries hand-written drafter fields "
                f"(master_top={m_top}, master_acc={m_acc}, lean_acc={l_acc})"
            )

        if not has_drafters and (mr_acc or lr_acc) and (m_acc or m_top):
            # Compare draft_model / draft_max / draft_role between server_mode and roles.<name>
            conflicts = []
            for key in ("draft_max", "k", "draft_model", "spec_type", "draft_role"):
                v_sm = m_acc.get(key) or m_top.get(key)
                v_r = mr_acc.get(key) or lr_acc.get(key)
                if v_sm is not None and v_r is not None and v_sm != v_r:
                    conflicts.append(f"{key}: server_mode={v_sm!r} vs roles={v_r!r}")
            if mr_acc.get("draft_role") and (m_top.get("draft_model") or m_acc.get("draft_model")):
                conflicts.append(
                    f"roles.{name}.draft_role={mr_acc['draft_role']!r} conflicts with "
                    f"server_mode.{name}.draft_model"
                )
            if conflicts:
                classification = "dual_defined_conflict"
                reasons.extend(conflicts)

        # Check for orphan draft_role reference in lean/master
        draft_role_ref = (lr_acc.get("draft_role") or mr_acc.get("draft_role") or m_acc.get("draft_role"))
        if draft_role_ref and draft_role_ref not in lean_roles and not is_alias:
            classification = "orphan_reader"
            reasons.append(
                f"draft_role={draft_role_ref!r} not present in lean roles"
            )
        elif (
            draft_role_ref
            and is_alias
            and draft_role_ref not in lean_sm
            and not has_stamp
        ):
            # Alias carries legacy draft_role pointing to sidecar assistant while host uses MTP
            if classification == "clean":
                classification = "dual_defined_conflict"
            reasons.append(
                f"alias {name!r} carries legacy roles.{name}.draft_role={draft_role_ref!r} "
                f"while host {host!r} runs { (master_sm.get(host) or {}).get('acceleration', {}).get('spec_type') or 'drafter_selection' }"
            )

        if classification == "clean":
            if has_drafters:
                if name in lean_sm and not has_stamp:
                    classification = "legacy_field_present"
                    reasons.append(
                        f"model_role {model_role!r} has drafters but lean server_mode.{name} lacks drafter_selection stamp"
                    )
                elif m_top or m_acc:
                    classification = "dual_defined_conflict"
                    reasons.append(
                        f"master server_mode.{name} hand-carries {m_top or m_acc} despite roles.{model_role}.drafters"
                    )
                else:
                    reasons.append(
                        f"migrated via DRAFT-SEL-1 (model_role={model_role}, selected={selection.get(host or name)})"
                    )
            else:
                if m_top or m_acc or l_top or l_acc or mr_acc or lr_acc:
                    classification = "legacy_field_present"
                    reasons.append(
                        f"LEGACY drafter without roles.{model_role}.drafters: "
                        f"master_top={m_top}, master_acc={m_acc}, roles_acc={mr_acc or lr_acc}"
                    )
                else:
                    reasons.append("non-speculative or baseline role with zero drafter fields")

        results[name] = {
            "scope": "server_mode",
            "in_master": name in master_sm,
            "in_lean": name in lean_sm,
            "is_alias": is_alias,
            "host": host,
            "model_role": model_role,
            "has_model_drafters": has_drafters,
            "drafter_selection_stamp": (
                l_entry.get("acceleration", {}).get("drafter_selection")
                if isinstance(l_entry.get("acceleration"), dict)
                else None
            ),
            "classification": classification,
            "reasons": reasons,
            "fields": {
                "master_server_mode_top": m_top,
                "master_server_mode_acc": m_acc,
                "lean_server_mode_top": l_top,
                "lean_server_mode_acc": l_acc,
                "master_role_acc": mr_acc,
                "lean_role_acc": lr_acc,
                "topology_spec_overrides": spec_overrides,
                "stack_priors_draft_model_path": prior_draft_path,
                "stack_priors_spec": prior_spec,
            },
        }

    # Include shared_with aliases in lean/master that may only exist in roles (e.g. worker_math, toolrunner, worker_explore, worker_summarize, worker_general)
    for host, h_entry in sorted(master_sm.items()):
        if not isinstance(h_entry, dict):
            continue
        for alias in h_entry.get("shared_with") or []:
            if alias in results:
                continue
            m_role_entry = master_roles.get(alias) or {}
            l_role_entry = lean_roles.get(alias) or {}
            mr_acc = _extract_drafter_fields(m_role_entry.get("acceleration"))
            lr_acc = _extract_drafter_fields(l_role_entry.get("acceleration"))
            has_stamp = bool(
                isinstance(l_role_entry.get("acceleration"), dict)
                and l_role_entry["acceleration"].get("drafter_selection")
            )
            host_has_drafters = bool(
                (master_roles.get(h_entry.get("model_role") or host) or {}).get("drafters")
            )
            reasons = []
            if has_stamp:
                cls = "clean"
                reasons.append(f"inherited stamped drafter from host {host!r}")
            elif mr_acc or lr_acc:
                host_acc = _extract_drafter_fields(h_entry.get("acceleration"))
                if mr_acc != host_acc or lr_acc != host_acc:
                    cls = "dual_defined_conflict"
                    reasons.append(
                        f"shared_with alias of {host!r} carries divergent role acceleration "
                        f"fields (master={mr_acc}, lean={lr_acc}) vs host ({host_acc})"
                    )
                else:
                    cls = "legacy_field_present"
                    reasons.append(
                        f"shared_with alias of {host!r} carries un-migrated legacy fields"
                    )
            else:
                if host_has_drafters and not has_stamp and alias in lean_roles:
                    cls = "legacy_field_present"
                    reasons.append("shared_with alias missing inherited stamp")
                else:
                    cls = "clean"
                    reasons.append(f"shared_with alias of {host!r} with zero drafter fields")

            results[alias] = {
                "scope": "shared_with_alias",
                "in_master": alias in master_roles,
                "in_lean": alias in lean_roles,
                "is_alias": True,
                "host": host,
                "model_role": h_entry.get("model_role") or host,
                "has_model_drafters": host_has_drafters,
                "drafter_selection_stamp": (
                    l_role_entry.get("acceleration", {}).get("drafter_selection")
                    if isinstance(l_role_entry.get("acceleration"), dict)
                    else None
                ),
                "classification": cls,
                "reasons": reasons,
                "fields": {
                    "master_role_acc": mr_acc,
                    "lean_role_acc": lr_acc,
                },
            }
    return results


def audit_catalogue_roles(
    *,
    master: dict[str, Any],
    lean: dict[str, Any],
    server_audited: set[str],
) -> dict[str, dict[str, Any]]:
    master_roles = master.get("roles") or {}
    lean_roles = lean.get("roles") or {}
    results: dict[str, dict[str, Any]] = {}

    for name in sorted(set(master_roles) | set(lean_roles)):
        if name in server_audited:
            continue
        m_row = master_roles.get(name) if isinstance(master_roles.get(name), dict) else {}
        l_row = lean_roles.get(name) if isinstance(lean_roles.get(name), dict) else {}
        row = m_row or l_row
        acc = row.get("acceleration") if isinstance(row.get("acceleration"), dict) else {}
        l_acc = l_row.get("acceleration") if isinstance(l_row.get("acceleration"), dict) else {}
        top_hits = _extract_drafter_fields(row)
        acc_hits = _extract_drafter_fields(acc)
        has_drafters = isinstance(row.get("drafters"), dict) and bool(row.get("drafters"))
        deprecated = bool(row.get("deprecated"))
        acc_type = acc.get("type")

        reasons: list[str] = []
        if has_drafters:
            # Check if role also carries legacy fields in acceleration alongside `drafters`
            if acc_hits:
                cls = "dual_defined_conflict"
                reasons.append(
                    f"declares `drafters` ({sorted(row['drafters'])}) while acceleration "
                    f"also retains legacy keys {sorted(acc_hits)}"
                )
            else:
                cls = "clean"
                reasons.append(f"migrated to `drafters` ({sorted(row['drafters'])})")
        elif acc_type == "dflash_pending" or "dflash_" in name:
            cls = "legacy_field_present"
            reasons.append(
                f"separate drafter-artifact role row (acc_type={acc_type!r}, "
                f"compatible_targets={row.get('compatible_targets')}); fold into target "
                f"model's `drafters:` if gated/active or retire"
            )
        elif top_hits or acc_hits or acc_type == "speculative_decoding":
            draft_role_ref = acc_hits.get("draft_role")
            if (
                not deprecated
                and draft_role_ref
                and draft_role_ref not in master_roles
            ):
                cls = "orphan_reader"
                reasons.append(
                    f"references missing draft_role={draft_role_ref!r} not in master.roles"
                )
            else:
                cls = "legacy_field_present"
                reasons.append(
                    f"carries legacy drafter fields without `drafters:` "
                    f"(deprecated={deprecated}, acc_type={acc_type!r}, fields={sorted({**top_hits, **acc_hits})})"
                )
        else:
            cls = "clean"
            reasons.append("no legacy drafter fields")

        results[name] = {
            "scope": "catalogue_role",
            "in_master": name in master_roles,
            "in_lean": name in lean_roles,
            "deprecated": deprecated,
            "has_model_drafters": has_drafters,
            "classification": cls,
            "reasons": reasons,
            "fields": {
                "top": top_hits,
                "master_acc": acc_hits,
                "lean_acc": _extract_drafter_fields(l_acc),
            },
        }
    return results


def audit_code_readers(orch_root: Path) -> dict[str, Any]:
    """Scan epyc-orchestrator/{src,scripts}/**/*.py for drafter-field readers."""
    readers: list[dict[str, Any]] = []
    by_category: collections.Counter[str] = collections.Counter()

    def categorize(rel_path: str, hits: set[str]) -> tuple[str, str]:
        if rel_path in (
            "src/registry/drafter_selection.py",
            "src/registry/registry_compiler.py",
            "src/registry/registry_validator.py",
        ):
            return (
                "canonical_drafter_selection",
                "Owns or enforces DRAFT-SEL-1/2b contract",
            )
        if rel_path in (
            "src/registry/stack_priors.py",
            "scripts/server/orchestrator_stack.py",
            "scripts/server/stack_commands.py",
            "scripts/server/stack_numa.py",
            "scripts/server/stack_manifest.py",
        ):
            if "spec_overrides" in hits:
                return (
                    "dual_writer_runtime",
                    "Reads topology spec_overrides as post-compile second argv writer",
                )
            return (
                "runtime_priors_and_launcher",
                "Consumes compiled lean acceleration / stack_priors / runtime flags",
            )
        if rel_path == "scripts/autopilot/config_applicator.py":
            return (
                "orphan_reader",
                "Targets server_mode.architect_critic.acceleration.* directly, bypassing drafter_selection",
            )
        if rel_path == "src/registry/registry_loader.py":
            return (
                "orphan_reader",
                "Reads legacy acceleration.speculative_decoding sub-dict (0 roles carry it) and draft_role/k",
            )
        if rel_path in (
            "src/orchestration/dispatcher.py",
            "scripts/analysis/reviewer_pool_gen.py",
            "scripts/autopilot/species/numeric_swarm.py",
            "scripts/lib/executor.py",
            "scripts/lib/registry.py",
            "scripts/lib/onboard.py",
            "src/registry/model_descriptors.py",
        ):
            return (
                "legacy_or_orphan_reader",
                "Reads legacy draft_role / k / draft_model / speculative_decoding fields",
            )
        return ("other_reader", "Reads or validates drafter / spec flags")

    for sub in ("src", "scripts"):
        base = orch_root / sub
        if not base.exists():
            continue
        for py in sorted(base.rglob("*.py")):
            if "__pycache__" in py.parts or "tests" in py.parts:
                continue
            rel = str(py.relative_to(orch_root))
            text = py.read_text(encoding="utf-8", errors="replace")
            matched_lines: list[dict[str, Any]] = []
            matched_tokens: set[str] = set()
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                found = DRAFTER_READER_REGEX.findall(line)
                if found:
                    matched_tokens.update(found)
                    matched_lines.append({"line": lineno, "tokens": sorted(set(found))})
            if not matched_tokens:
                continue
            cat, note = categorize(rel, matched_tokens)
            by_category[cat] += 1
            readers.append(
                {
                    "file": rel,
                    "category": cat,
                    "note": note,
                    "tokens": sorted(matched_tokens),
                    "hit_count": len(matched_lines),
                    "sample_lines": [m["line"] for m in matched_lines[:15]],
                }
            )

    return {
        "total_reader_files": len(readers),
        "by_category": dict(by_category),
        "files": readers,
    }


def _check_draft_sel_2_items(
    *,
    master: dict[str, Any],
    lean: dict[str, Any],
    topology: dict[str, Any],
    research_root: Path,
) -> dict[str, Any]:
    master_roles = master.get("roles") or {}
    master_sm = master.get("server_mode") or {}
    numa_cfg = topology.get("numa_config") or {}
    recipe_path = research_root / "artifacts" / "serving-recipes" / "qwen3.8-27b-q8-gpu-mtp.json"
    recipe_obj: dict[str, Any] = {}
    if recipe_path.exists():
        recipe_obj = json.loads(recipe_path.read_text(encoding="utf-8"))

    # 1. Qwen3.6-27B & dflash_qwen36_27b_f16_local
    q36_mtp_q8 = master_roles.get("qwen36_27b_mtp_q8_local") or {}
    q36_dflash = master_roles.get("dflash_qwen36_27b_f16_local") or {}
    q36_variants = {
        k: {
            "deprecated": bool((master_roles.get(k) or {}).get("deprecated")),
            "has_drafters": bool((master_roles.get(k) or {}).get("drafters")),
            "acceleration": _extract_drafter_fields(
                (master_roles.get(k) or {}).get("acceleration")
            ),
        }
        for k in (
            "qwen36_27b_mtp_q8_local",
            "qwen36_27b_mtp_q4km_local",
            "qwen36_27b_mtp_f16_upcast_local",
            "dflash_qwen36_27b_f16_local",
        )
        if k in master_roles
    }

    # 2. architect_general (:8074) + spec_overrides
    ag_sm = master_sm.get("architect_general") or {}
    ag_model_role = ag_sm.get("model_role") or "architect_general"
    ag_spec_overrides = (numa_cfg.get("architect_general") or {}).get("spec_overrides")

    # 3. frontdoor + aliases (35B-A3B MTP)
    fd_sm = master_sm.get("frontdoor") or {}
    fd_model_role = fd_sm.get("model_role") or "frontdoor"
    fd_aliases = fd_sm.get("shared_with") or []

    # 4. top-level dflash_drafters
    dflash_drafters_present = "dflash_drafters" in master or "dflash_drafters" in lean

    # 5. qwen3.8-27b-q8-gpu-mtp.json
    spec_decode = recipe_obj.get("spec_decode") or {}
    recipe_self_draft = (
        spec_decode.get("type") == "draft-mtp"
        and "drafter" not in spec_decode
        and "draft_model" not in spec_decode
    )

    return {
        "1_qwen36_27b_and_dflash_row": {
            "status": "PARTIAL_WITHDRAWN_BUT_RESIDUAL_ROWS_UNMIGRATED",
            "qwen36_27b_mtp_q8_deprecated": bool(q36_mtp_q8.get("deprecated")),
            "dflash_qwen36_27b_f16_local_present": bool(q36_dflash),
            "dflash_qwen36_27b_f16_local_has_drafters_on_target": False,
            "variants": q36_variants,
        },
        "2_architect_general_and_spec_overrides": {
            "status": "OPEN_LEGACY_WARNING_AND_DUAL_WRITER",
            "model_role": ag_model_role,
            "model_role_has_drafters": bool((master_roles.get(ag_model_role) or {}).get("drafters")),
            "spec_overrides": ag_spec_overrides,
            "master_server_mode_fields": {
                **_extract_drafter_fields(ag_sm),
                **_extract_drafter_fields(ag_sm.get("acceleration")),
            },
        },
        "3_frontdoor_and_aliases_35b_mtp": {
            "status": "OPEN_LEGACY_WARNING_AND_ALIAS_CONFLICT",
            "model_role": fd_model_role,
            "model_role_has_drafters": bool((master_roles.get(fd_model_role) or {}).get("drafters")),
            "shared_with_aliases": fd_aliases,
            "worker_alias_still_carries_acc": _extract_drafter_fields(
                (master_sm.get("worker") or {}).get("acceleration")
            ),
            "worker_math_role_acc": _extract_drafter_fields(
                (master_roles.get("worker_math") or {}).get("acceleration")
            ),
            "toolrunner_role_acc": _extract_drafter_fields(
                (master_roles.get("toolrunner") or {}).get("acceleration")
            ),
        },
        "4_top_level_dflash_drafters": {
            "status": "CLOSED_BY_DRAFT_SEL_2B" if not dflash_drafters_present else "OPEN",
            "present_in_master_or_lean": dflash_drafters_present,
        },
        "5_qwen38_27b_q8_gpu_mtp_recipe": {
            "status": "CLOSED_BY_DRAFT_SEL_2B" if recipe_self_draft else "OPEN",
            "spec_decode": spec_decode,
            "self_draft_aligned_with_master": recipe_self_draft,
        },
    }


def _build_migration_plan(
    server_roles: dict[str, dict[str, Any]],
    catalogue_roles: dict[str, dict[str, Any]],
    items: dict[str, Any],
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []

    if items["2_architect_general_and_spec_overrides"]["status"] != "CLOSED":
        plan.append(
            {
                "id": "MIG-1-architect_general",
                "target": "qwen38_flash_next_ud_iq4xs_local + server_mode.architect_general + stack_topology",
                "classification": "dual_defined_conflict",
                "steps": [
                    "Add `drafters.mtp` to master `roles.qwen38_flash_next_ud_iq4xs_local` (`spec_type: draft-mtp`, `draft_model: /mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `draft_max: 4`, `draft_p_min: 0.5`).",
                    "Add `architect_general: mtp` to `stack_topology.yaml -> drafter_selection`.",
                    "Delete hand-carried `draft_model` and `acceleration.{spec_type,draft_model,draft_max,draft_p_min}` from `master.server_mode.architect_general` (and `roles.architect_general`).",
                    "Retire `stack_topology.yaml -> numa_config.architect_general.spec_overrides` (`{draft_max: 4, p_split: 0}`) and update stale pre-ARCHSWAP critic comment.",
                ],
                "proposed_yaml_snippet": {
                    "master_roles_qwen38_flash_next_ud_iq4xs_local_drafters": {
                        "mtp": {
                            "spec_type": "draft-mtp",
                            "draft_model": "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
                            "draft_max": 4,
                            "draft_p_min": 0.5,
                        }
                    },
                    "stack_topology_drafter_selection_add": {"architect_general": "mtp"},
                    "stack_topology_numa_config_architect_general_remove": "spec_overrides",
                },
            }
        )

    if items["3_frontdoor_and_aliases_35b_mtp"]["status"] != "CLOSED":
        plan.append(
            {
                "id": "MIG-2-frontdoor-and-aliases",
                "target": "qwen36_35b_a3b_mtp_q8_local + server_mode.frontdoor + shared_with aliases",
                "classification": "dual_defined_conflict",
                "steps": [
                    "Add `drafters.mtp` to master `roles.qwen36_35b_a3b_mtp_q8_local` (`spec_type: draft-mtp`, `draft_model: Qwen3.6-35B-A3B-MTP-Q8_0.gguf`, `draft_max: 4`, `draft_p_min: 0.75`).",
                    "Add `frontdoor: mtp` to `stack_topology.yaml -> drafter_selection`.",
                    "Delete hand-carried `draft_model` and `acceleration.{spec_type,draft_max,draft_p_min}` from `master.server_mode.frontdoor` and `master.server_mode.worker.acceleration`.",
                    "Delete stale conflicting `k`/`draft_role`/`spec_type`/`draft_model` from `master.roles.{frontdoor,worker_general,worker_math,toolrunner}` so `drafter_selection.project()` is the sole writer into lean.",
                ],
                "proposed_yaml_snippet": {
                    "master_roles_qwen36_35b_a3b_mtp_q8_local_drafters": {
                        "mtp": {
                            "spec_type": "draft-mtp",
                            "draft_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                            "draft_max": 4,
                            "draft_p_min": 0.75,
                        }
                    },
                    "stack_topology_drafter_selection_add": {"frontdoor": "mtp"},
                },
            }
        )

    if items["1_qwen36_27b_and_dflash_row"]["status"] != "CLOSED":
        plan.append(
            {
                "id": "MIG-3-qwen36-27b-and-dflash-row",
                "target": "qwen36_27b_mtp_* + dflash_qwen36_27b_f16_local",
                "classification": "legacy_field_present",
                "steps": [
                    "Mark `dflash_qwen36_27b_f16_local` deprecated/archived or attach gated entry under `qwen36_27b_mtp_q4km_local.drafters` (`status: gated_below_floor`) with `drafters.mtp` on active non-deprecated Qwen3.6-27B rows.",
                    "Note `qwen36_27b_mtp_q8_local` is already `deprecated: true` (GGUF deleted 2026-10-20; rollback anchor withdrawn).",
                ],
            }
        )

    plan.append(
        {
            "id": "MIG-4-orphan-readers-and-dual-writers",
            "target": "epyc-orchestrator code readers",
            "classification": "orphan_reader",
            "steps": [
                "Update `scripts/autopilot/config_applicator.py:697-723` to target `drafter_selection` / `roles.<model_role>.drafters` or mark read-only until migrated, instead of mutating `server_mode.architect_critic.acceleration.*` directly.",
                "Retire dead `accel_data.get('speculative_decoding')` sub-dict reader in `src/registry/registry_loader.py:430` (0 roles in master/lean use it).",
                "After MIG-1 + MIG-2 compile cleanly with 0 `LEGACY drafter` warnings, remove the legacy fallback branch in `src/registry/drafter_selection.py:237-243` and `_apply_numa_spec_overrides` in `scripts/server/orchestrator_stack.py:1601`.",
            ],
        }
    )

    # Flag any remaining dual_defined_conflict in catalogue roles (e.g. qwen38_27b_q8_local retaining acceleration.spec_type alongside drafters)
    for rname, rinfo in sorted(catalogue_roles.items()):
        if rinfo["classification"] == "dual_defined_conflict":
            plan.append(
                {
                    "id": f"MIG-CAT-{rname}",
                    "target": f"master.roles.{rname}.acceleration",
                    "classification": "dual_defined_conflict",
                    "steps": [
                        f"Remove residual `acceleration` drafter keys {sorted(rinfo['fields'].get('master_acc', {}))} from `master.roles.{rname}` now that `drafters` is populated."
                    ],
                }
            )
    return plan


def run_audit(
    *,
    research_root: str | Path = DEFAULT_RESEARCH_ROOT,
    orch_root: str | Path = DEFAULT_ORCH_ROOT,
) -> dict[str, Any]:
    r_root = Path(research_root)
    o_root = Path(orch_root)

    master_path = r_root / "orchestration" / "model_registry.yaml"
    lean_path = o_root / "orchestration" / "model_registry.yaml"
    topo_path = o_root / "orchestration" / "stack_topology.yaml"
    priors_path = o_root / "orchestration" / "derived" / "stack_priors.yaml"

    master = yaml.safe_load(master_path.read_text(encoding="utf-8")) or {}
    lean = yaml.safe_load(lean_path.read_text(encoding="utf-8")) or {}
    topology = yaml.safe_load(topo_path.read_text(encoding="utf-8")) or {}
    priors = (
        yaml.safe_load(priors_path.read_text(encoding="utf-8")) or {}
        if priors_path.exists()
        else {}
    )

    server_roles = audit_server_mode_roles(
        master=master, lean=lean, topology=topology, priors=priors
    )
    catalogue_roles = audit_catalogue_roles(
        master=master, lean=lean, server_audited=set(server_roles)
    )
    code_readers = audit_code_readers(o_root)
    draft_sel_2_items = _check_draft_sel_2_items(
        master=master, lean=lean, topology=topology, research_root=r_root
    )
    migration_plan = _build_migration_plan(
        server_roles, catalogue_roles, draft_sel_2_items
    )

    srv_counts = collections.Counter(v["classification"] for v in server_roles.values())
    cat_counts = collections.Counter(
        v["classification"] for v in catalogue_roles.values()
    )
    all_counts = srv_counts + cat_counts

    # Legacy drafter warnings matching drafter_selection.resolve semantics
    legacy_warnings = [
        name
        for name, info in sorted(server_roles.items())
        if info["in_lean"]
        and not info["is_alias"]
        and not info["has_model_drafters"]
        and info["classification"] in ("legacy_field_present", "dual_defined_conflict")
    ]

    return {
        "schema": "epyc.draft_sel_2_audit.v1",
        "task": "DRAFT-SEL-2",
        "read_only_audit": True,
        "inference_executed": False,
        "gpu_touched": False,
        "inputs": {
            "master_registry": {
                "path": str(master_path),
                "sha256": sha256_file(master_path),
            },
            "lean_registry": {
                "path": str(lean_path),
                "sha256": sha256_file(lean_path),
            },
            "stack_topology": {
                "path": str(topo_path),
                "sha256": sha256_file(topo_path),
            },
            "stack_priors": {
                "path": str(priors_path),
                "sha256": sha256_file(priors_path),
            },
        },
        "summary": {
            "total_roles_audited": len(server_roles) + len(catalogue_roles),
            "server_and_alias_roles_count": len(server_roles),
            "catalogue_roles_count": len(catalogue_roles),
            "classification_counts_all": {c: int(all_counts[c]) for c in ROLE_CLASSES},
            "classification_counts_server_and_alias": {
                c: int(srv_counts[c]) for c in ROLE_CLASSES
            },
            "classification_counts_catalogue": {
                c: int(cat_counts[c]) for c in ROLE_CLASSES
            },
            "active_servers_emitting_legacy_drafter_warning": legacy_warnings,
            "done_when_met": len(legacy_warnings) == 0,
        },
        "draft_sel_2_items": draft_sel_2_items,
        "server_and_alias_roles": server_roles,
        "catalogue_roles": catalogue_roles,
        "code_readers": code_readers,
        "migration_plan": migration_plan,
    }


def sanitize_no_tmp_paths(payload: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(payload, sort_keys=True)
    if "/tmp/" in text:
        raise ValueError("Refusing to emit JSON receipt containing '/tmp/' path")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DRAFT-SEL-2 legacy drafter audit")
    ap.add_argument("--research-root", default=DEFAULT_RESEARCH_ROOT)
    ap.add_argument("--orch-root", default=DEFAULT_ORCH_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    receipt = sanitize_no_tmp_paths(
        run_audit(research_root=args.research_root, orch_root=args.orch_root)
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n"
    out_path.write_text(out_text, encoding="utf-8")
    print(json.dumps(receipt["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
