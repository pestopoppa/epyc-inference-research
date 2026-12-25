"""Shared valid records for schema and champion tests."""

import hashlib

from .. import schemas as S


V8_COMMIT = "67a433bf45a8a091d83b4ea0b32ff0735fd51800"


V7_COMMIT = "6ad45fa3ff6718c07c000061dbc6e29c1771f6e3"


def _sha(tag: str) -> str:
    """A syntactically valid, distinct sha256 for fixtures."""
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _representation_contract(tag: str = "decode-kernels") -> dict:
    contract = {
        "vocabulary": {
            "regimes": ["decode", "prefill"],
            "surfaces": ["mul_mat"],
            "outcomes": ["throughput_gain", "non_inferiority"],
            "contradictions": ["counter_did_not_move", "heldout_regression"],
        },
        "vocabulary_source_receipts": [f"rcpt-vocabulary-{tag}"],
        "considered_alternatives": ["wide_tile", "dispatcher_only", "rewrite_backend"],
        "excluded_alternatives": [{
            "alternative_id": "rewrite_backend",
            "reason": "not a one-factor intervention",
            "source_receipt_id": f"rcpt-alternative-{tag}",
        }],
        "empirical_demand": {
            "receipt_id": f"rcpt-demand-{tag}",
            "weights_sha256": _sha(f"demand-{tag}"),
        },
        "abstraction_construction_cost": {
            "value": 3.0,
            "unit": "typed_facts",
            "receipt_id": f"rcpt-cost-{tag}",
        },
        "canonical_encoding": {
            "encoding_id": "ak-representation-json/v1",
            "schema_sha256": _sha("representation-schema-v1"),
        },
        "semantics_preserving_recoding_fixture_ids": [
            f"ak-recode-{tag}-renamed", f"ak-recode-{tag}-permuted",
        ],
    }
    contract["frame_sha256"] = S.representation_frame_sha256(contract)
    return contract


def _campaign() -> dict:
    return {
        "schema": S.SCHEMA_CAMPAIGN,
        "campaign_id": "ak-llama_gpu-decode-20260803",
        "backend": "llama_gpu",
        "source_tree": "llama.cpp",
        "production_anchor": {
            "repo": "/mnt/raid0/llm/llama.cpp",
            "branch": "production-consolidated-v8",
            "commit": V8_COMMIT,
        },
        "objective": {
            "rule": "per_phase_non_inferiority_plus_improvement",
            "phases": ["prefill", "decode"],
            "protocol_by_phase": {
                "prefill": "P-BENCH-PREFILL-1",
                "decode": "P-BENCH-1",
            },
            "recipe_class": "production_optimal",
            "phase_trade_exception": None,
            "target_regimes": [],
        },
        "scope": {
            "affected_ops": [],
            "affected_arch_classes": [],
            "derived_role_manifest_sha256": _sha("role-manifest"),
        },
        "policy_ref": {
            "search_protocol": "P-AK-SEARCH-1/v1",
            "release_protocol": "P-KERNEL-FREEZE-1/v1",
            "policy_bundle_sha256": _sha("policy-bundle"),
        },
        "budgets": {
            "max_wall_hours": 48.0,
            "max_gpu_hours": 12.0,
            "max_cpu_region_hours": 0.0,
            "max_candidates": 40,
            "max_controller_tokens": 4_000_000,
            "max_storage_gb": 60.0,
        },
        "readiness_reporting": {
            "reference_point_gain": 0.25,
            "reference_lcb_gain": 0.20,
        },
        "stop_policy": {
            "plateau_rounds": 6,
            "max_consecutive_integrity_failures": 2,
            "max_consecutive_build_failures": 3,
            "max_command_retries": 3,
        },
    }


def _provider_reference(**overrides) -> dict:
    value = {
        "schema": S.SCHEMA_PROVIDER_REFERENCE_V1,
        "kind": "llama_source",
        "source_mode": "source",
        "source_ref": "https://github.com/ggml-org/llama.cpp",
        "source_commit": V7_COMMIT,
        "artifact_sha256": _sha("provider-source"),
        "license_check": "MIT, verified",
        "isolation_root": "/mnt/raid0/llm/autokernel/providers/ak-test",
        "toolchain_manifest_sha256": _sha("provider-toolchain"),
        "linkage_manifest_sha256": _sha("provider-linkage"),
        "target_backend": "llama_gpu",
        "evidence_authority": "candidate_eligible",
    }
    value.update(overrides)
    return value


def _proposal() -> dict:
    return {
        "schema": S.SCHEMA_PROPOSAL,
        "proposal_id": "akp-20260803-0001",
        "campaign_id": "ak-llama_gpu-decode-20260803",
        "parent_candidate_id": None,
        "controller": {
            "provider": "local",
            "model_id": "architect-a4",
            "effort": "high",
            "prompt_bundle_sha256": _sha("prompt-bundle"),
            "sampling_params": {"temperature": 0.0, "seed": 42},
            "context_manifest_sha256": _sha("context-manifest"),
        },
        "realized_cost": {
            "controller_tokens": 18_500,
            "build_seconds": 412.0,
            "evaluator_wall_seconds": 900.0,
            "gpu_seconds": 240.0,
            "cpu_region_seconds": 0.0,
            "storage_gb": 1.5,
        },
        "hypothesis": "Selecting the wide-tile path for K>=4096 removes a launch stall.",
        "narrative": "planner prose that must never be retrieved as fact",
        "narrative_retrievable": False,
        "change_class": "dispatcher",
        "declared_symbol_deltas": {"added": [], "removed": [], "arity_changed": []},
        "campaign_kind": "source_change",
        "oracle_reference": {"oracle": None, "commit": None, "license_check": None},
        "provider_reference": _provider_reference(),
        "novelty_basis": {
            "prior_event_ids": [],
            "source_receipts": [],
            "do_not_repeat_matches": [],
        },
        "expected_information_gain": 0.4,
        "representation_contract": _representation_contract(),
        "external_numbers": [],
        "target": {"regimes": ["decode"], "ops": ["mul_mat"], "shapes": [], "models": []},
        "non_target": {"regimes": ["prefill"], "shapes": []},
        "mechanism_prediction": {
            "bottleneck_before": "memory_latency",
            "expected_counter_changes": {"L2CacheHit": "increase"},
            "expected_wall_share_ceiling": 0.35,
            "wall_share_receipt_id": "rcpt-wall-share-0007",
        },
        "change": {
            "predicted_affected_surface": ["mul_mat"],
            "files_and_symbols": ["ggml-cuda/mmq.cu:mul_mat_q"],
            "conceptual_change": "widen the tile selection predicate",
            "parameter_surface": {},
            "estimated_diff_size": 40,
        },
        "risks": {
            "correctness": [],
            "numerical": [],
            "state_or_rollback": [],
            "resource": [],
            "integrity": [],
        },
        "fallback": {
            "dispatch_guard": "GGML_AK_WIDE_TILE=0",
            "kill_switch": "env GGML_AK_WIDE_TILE=0",
        },
        "evaluation_plan": {
            "required_t0": ["symbol_preservation", "clean_snapshot_build"],
            "required_t1": ["t1a_target_operator_discriminator"],
            "conditional_t2": [],
            "profiler_questions": [],
        },
        "resource_request": {
            "lane": "gpu",
            "expected_minutes": 25,
            "expected_storage_gb": 2.0,
        },
        "stop_condition": "reject if the discriminator shows no path change",
        "critic_verdict": {"status": "pending", "reasons": []},
    }


def _candidate() -> dict:
    return {
        "schema": S.SCHEMA_CANDIDATE,
        "candidate_id": "akc-20260803-0001",
        "campaign_id": "ak-llama_gpu-decode-20260803",
        "proposal_id": "akp-20260803-0001",
        "parent_candidate_id": None,
        "worktree": {
            "path": "/mnt/raid0/llm/llama.cpp-ak-llama_gpu-decode-20260803",
            "branch": "ak/ak-llama_gpu-decode-20260803/akp-0001",
            "source_commit": V7_COMMIT,
            "clean": True,
        },
        "source_snapshot": {
            "snapshot_sha256": _sha("snapshot"),
            "patch_bundle_sha256": _sha("patch-bundle"),
        },
        "ancestry": {
            "production_base_commit": V8_COMMIT,
            "is_descendant_of_production_base": True,
            "proof": "git merge-base --is-ancestor 67a433bf.. HEAD -> 0",
        },
        "build": {
            "toolchain": "rocm-6.2",
            "compiler": "hipcc 6.2.0",
            "command": "cmake --build build -j 96",
            "build_dir": "/mnt/raid0/llm/tmp/ak-build/akc-20260803-0001",
            "log_path": "data/ak-llama_gpu-decode-20260803/build/akc-0001.log",
            "log_sha256": _sha("build-log"),
        },
        "artifacts": {
            "binary_sha256": _sha("candidate-binary"),
            "linkage_sha256": _sha("candidate-linkage"),
            "library_sha256s": {"libggml.so": _sha("libggml")},
        },
        "dispatch": {
            "feature_flags": ["GGML_AK_WIDE_TILE"],
            "dispatch_predicate": "K >= 4096",
        },
        "affected_surface": {
            "derived_sha256": _sha("derived-surface"),
            "traced_sha256": None,
            "reconciled": False,
        },
        "determinism": {"class": "bitwise_stable", "same_seed_repeat_runs": 3},
        "evaluator": {
            "id": "P-AK-SEARCH-1/v1",
            "bundle_sha256": _sha("evaluator-bundle"),
        },
        "receipts": {
            "host_receipt": "rcpt-host-20260803T101500Z",
            "resource_claim_receipt": "rcpt-gpu-claim-0042",
        },
        "storage": {"footprint_gb": 3.4, "durability_class": "hash_and_provenance_only"},
        "evaluation_event_ids": [],
        "derived_verdicts": {},
        "controller": {
            "provider": "local",
            "model_id": "architect-a4",
            "effort": "high",
            "prompt_bundle_sha256": _sha("prompt-bundle"),
        },
        "champion_status": "none",
        "status": "built",
        "supersession_reason": None,
        "created_at": "2026-08-03T10:15:00+00:00",
    }


def _event() -> dict:
    """A v2 evaluation event — a record of the generation already in journals.

    Kept as v2 ON PURPOSE. v2 is not retired and is not rewritten, so the corpus
    has to contain one; if this fixture were quietly moved to v3 nothing would be
    left proving that yesterday's shard still reads.
    """
    return {
        "schema": S.SCHEMA_EVALUATION_EVENT_V2,
        "event_id": "ake-20260803-0001",
        "campaign_id": "ak-llama_gpu-decode-20260803",
        "candidate_id": "akc-20260803-0001",
        "tier": "T1",
        "claim_grammar": {
            "category": "CANDIDATE",
            "protocol_id": "P-AK-SEARCH-1/v1",
            "metric": "decode_tokens_per_s",
            "metric_direction": "higher_better",
            "reps": 5,
            "attestation_ref": "rcpt-host-20260803T101500Z",
        },
        "evaluator": {
            "id": "P-AK-SEARCH-1/v1",
            "bundle_sha256": _sha("evaluator-bundle"),
        },
        "artifact": {
            "source_sha256": _sha("snapshot"),
            "binary_sha256": _sha("candidate-binary"),
            "linkage_sha256": _sha("candidate-linkage"),
        },
        "anchor": {
            "binary_sha256": _sha("anchor-binary"),
            "linkage_sha256": _sha("anchor-linkage"),
            "measurement_event_ids": ["ake-20260801-0009"],
        },
        "scope_manifest_sha256": _sha("scope-manifest"),
        "host_receipt": "rcpt-host-20260803T101500Z",
        "resource_claim_receipt": "rcpt-gpu-claim-0042",
        "co_residency": "single",
        "correctness": {"test_backend_ops": "pass"},
        "quality": {},
        "stability": {},
        "scope_denominator": {
            "machine_subset": "partial",
            "numa_nodes": [0],
            "devices": ["gfx90a:0"],
            "cores": 8,
        },
        "determinism": {"class": "bitwise_stable", "same_seed_repeat_runs": 3},
        "performance": {
            "raw_samples": [51.2, 51.4, 51.1],
            "paired_blocks": 3,
            "estimate": 51.23,
            "uncertainty": {"e_process_value": 12.4},
        },
        "mechanism": {},
        "integrity_flags": [],
        "status": "pass",
        "supersedes": [],
        "created_at": "2026-08-03T10:45:00+00:00",
    }


def _event_v3(**overrides) -> dict:
    """A v3 evaluation event with a fully named anchor (all THREE components)."""
    record = _event()
    record["schema"] = S.SCHEMA_EVALUATION_EVENT_V3
    record["anchor"] = {
        "source_commit": V8_COMMIT,
        "binary_sha256": _sha("anchor-binary"),
        "linkage_sha256": _sha("anchor-linkage"),
        "measurement_event_ids": ["ake-20260801-0009"],
    }
    record.update(overrides)
    return record


def _event_v4(**overrides) -> dict:
    record = _event_v3()
    record["schema"] = S.SCHEMA_EVALUATION_EVENT_V4
    record["change_class"] = "dispatcher"
    record["anchor_tier"] = "T2"
    record["transfer_ratio_to"] = [{
        "event_id": "ake-20260801-0099",
        "tier": "T2",
        "source_effect": 0.02,
        "target_effect": 0.025,
        "ratio": 0.8,
    }]
    record.update(overrides)
    return record


def _event_v5(**overrides) -> dict:
    record = _event_v4()
    record["schema"] = S.SCHEMA_EVALUATION_EVENT_V5
    record["backend"] = "llama_cpu"
    record["device_state"] = None
    record.update(overrides)
    return record


def _release_package() -> dict:
    return {
        "schema": S.SCHEMA_RELEASE_PACKAGE,
        "package_id": "akr-20260803-0001",
        "campaign_id": "ak-llama_gpu-decode-20260803",
        "source_tree": "llama.cpp",
        "sealed_candidate": {
            "candidate_id": "akc-20260803-0009",
            "seal_sha256": _sha("seal"),
            "binary_sha256": _sha("sealed-binary"),
            "linkage_sha256": _sha("sealed-linkage"),
            "build_receipt_sha256": _sha("build-receipt"),
        },
        "t3_verdict": {
            "verdict": "PASS",
            "bundle_sha256": _sha("t3-bundle"),
            "phase_results": {"identity_preflight": "PASS", "build_linkage": "PASS"},
        },
        "active_waivers": [],
        "release_plan": {"next_version": "production-consolidated-v9"},
        "transaction_plan": {"steps": ["archive incumbent", "create branch"]},
        "rollback_plan": {
            "incumbent_archive_path": "/mnt/raid0/llm/kernels/archive/v8",
            "incumbent_binary_sha256": _sha("incumbent-binary"),
        },
        "draft_era_registry_row": {"era_id": "E9-gpu-kernel", "status": "draft"},
        "draft_autopilot_rebaseline_note": "E9 rebaseline hold; operator ratification required",
        "linkage_verification": {"status": S.PASS, "receipt": "rcpt-linkage-0003"},
        "operator_command_sequence": [
            {
                "command": "scripts/freeze/freeze_v9.sh --dry-run",
                "validated": True,
                "validation_receipt": "rcpt-cmd-0001",
            }
        ],
        "change_classes": ["dispatcher"],
        "requires_human_code_review": False,
        "diff_complexity": {
            "diff_size": 40,
            "files_touched": 2,
            "touches_shared_core": False,
        },
        "created_at": "2026-08-03T12:00:00+00:00",
    }
