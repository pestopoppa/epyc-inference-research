"""Shared fixtures extracted from test_correctness.py (no test-to-test imports)."""
from __future__ import annotations

import dataclasses
import hashlib
import math
import sys
import unittest
from pathlib import Path

# Import through the PACKAGE so `correctness.schemas` is the same module object
# `api` and `journal` validate with (README, "Import convention").
_KERNEL_RND = str(Path(__file__).resolve().parents[2])
if _KERNEL_RND not in sys.path:
    sys.path.insert(0, _KERNEL_RND)

from autokernel import schemas as S  # noqa: E402
from autokernel.evaluator import api  # noqa: E402
from autokernel.evaluator import correctness as C  # noqa: E402
from autokernel.evaluator import devices as D  # noqa: E402

PASS = S.Check(S.PASS)
NOW = "2026-08-03T12:00:00+00:00"
V8_COMMIT = "67a433bf45a8a091d83b4ea0b32ff0735fd51800"
#: v7, the rollback anchor. A REAL other commit, so an anchor-drift test compares
#: two commits that both exist rather than one commit and one malformed string.
V7_COMMIT = "6ad45fa3ff6718c07c000061dbc6e29c1771f6e3"
#: The three anchor-naming component names, as they appear on both evidence types.
ANCHOR_TRIPLE = ("anchor_source_commit", "anchor_binary_sha256", "anchor_linkage_sha256")


def sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fixtures. Built field-by-field on purpose: `correctness` has no all_clear()
# helper, because a fixture that fabricates PASS is the fixture that removes the
# signal under test. Every builder below takes **overrides so a test can break
# exactly one thing and leave the other sixteen surfaces honest.
# ---------------------------------------------------------------------------

WORKTREE = "/mnt/raid0/llm/tmp/ak-campaigns/ak-llama_gpu-decode-20260803/wt-0001"
LIBROOT = f"{WORKTREE}/build/bin"


def anchor(**overrides) -> api.AnchorIdentity:
    kwargs = dict(source_commit=V8_COMMIT, binary_sha256=sha("anchor-binary"),
                  linkage_sha256=sha("anchor-linkage"),
                  measurement_event_ids=("ake-anchor-0001",))
    kwargs.update(overrides)
    return api.AnchorIdentity(**kwargs)


def request(**overrides) -> api.EvaluationRequest:
    kwargs = dict(
        event_id="ake-t0-0001",
        campaign_id="ak-llama_gpu-decode-20260803",
        candidate_id="akc-0001",
        tier="T0",
        backend="llama_gpu",
        phase="decode",
        cell_class="instrument_tokens_per_s",
        protocol_id=api.PROTOCOL_VERSIONED_ID,
        artifact=api.ArtifactIdentity(
            source_sha256=sha("cand-source"),
            binary_sha256=sha("cand-binary"),
            linkage_sha256=sha("cand-linkage"),
        ),
        anchor=anchor(),
        evaluator=api.EvaluatorIdentity(
            id="P-AK-SEARCH-1/v1",
            bundle_sha256=sha("evaluator-bundle"),
            runtime_source_label_ref="ake-srclabel-0003",
        ),
        scope_denominator=api.ScopeDenominator(
            machine_subset="partial", numa_nodes=(), devices=("mi210_0",), cores=8),
        scope_manifest_sha256=sha("scope-manifest"),
        co_residency="single",
        determinism=api.DeterminismReport(
            determinism_class="bitwise_stable", same_seed_repeat_runs=3),
        metric="decode_tokens_per_s",
        metric_direction="higher_better",
        reps=10,
        change_class="parameter", anchor_tier="T0", transfer_ratio_to=(),
        created_at=NOW,
        # Precondition 8 is required of EVERY run, not only rate comparisons.
        campaign_controls=api.CampaignControls(
            calibration_block_count=30, contribution_floor=0.02, max_candidates=100,
            confirmation_admission_count=5, max_blocks_per_candidate=40,
            storage_floor_bytes_free=200 * 1024 ** 3),
        # A T0 correctness record is not a rate comparison, so it legitimately
        # carries no calibration block: `VOID_INCOMPLETE_CALIBRATION` and the
        # statistical conjuncts are rate-only.
        calibration=None,
        device_state=D.DeviceState(
            device_id="mi210_0", source="fixture/rocm-smi",
            nominal_sclk_mhz=1700, min_sclk_ratio=0.9,
            samples=(D.DeviceStateSample(1700, 1600, 180, 55, True),),
            receipt_ref="fixture://device-state/correctness"),
    )
    kwargs.update(overrides)
    return api.EvaluationRequest(**kwargs)


def policy(**overrides) -> C.T0Policy:
    kwargs = dict(
        required_backend_ops=("MUL_MAT", "MUL_MAT_ID"),
        symbol_shrinkage_reject_ratio=0.02,
        diff_ceiling=C.DiffComplexityCeiling(
            backend="llama_gpu", max_changed_lines=400, max_files_touched=8,
            shared_core_forces_review=True),
        determinism_min_runs=3,
        coherence_tolerance_floor=0.995,
        policy_ref="evaluator-bundle://t0/policy/llama_gpu/v1",
    )
    kwargs.update(overrides)
    return C.T0Policy(**kwargs)


def surface(**overrides) -> C.ChangeSurface:
    kwargs = dict(
        derived_touches_memory=True,
        derived_touches_threading=True,
        derived_touches_dispatch=True,
        derived_touches_persistent_state=True,
        derived_ops=("MUL_MAT_ID",),
        derived_files=(f"{WORKTREE}/ggml/src/ggml-cuda/mmq.cu",),
        declared_touches_memory=True,
        declared_touches_threading=True,
        declared_ops=("MUL_MAT_ID",),
        touches_shared_core_header=False,
        derivation_ref="ake-derivation-0001",
    )
    kwargs.update(overrides)
    return C.ChangeSurface(**kwargs)


def symbols(**overrides) -> C.SymbolTableDiff:
    kwargs = dict(
        removed_symbols=(), arity_changed_symbols=(), added_symbols=("_Z9mmq_id_v2Pf",),
        removed_op_registrations=(), removed_dispatch_predicates=(), declared_removals=(),
        anchor_symbol_count=18422, candidate_symbol_count=18423,
        tool_id="nm -D --defined-only", receipt_ref="data/ak/akc-0001/symbols.json",
        produced_by="evaluator")
    kwargs.update(overrides)
    return C.SymbolTableDiff(**kwargs)


def build(**overrides) -> C.BuildProvenance:
    kwargs = dict(
        built_from_snapshot_sha256=sha("cand-source"),
        build_dir=f"{WORKTREE}/build",
        build_dir_was_fresh=True,
        incremental_objects_present=False,
        compiler_id="hipcc", compiler_version="6.2.0",
        build_log_ref="data/ak/akc-0001/build.log",
        production_tree_paths_touched=(),
        output_binary_sha256=sha("cand-binary"),
        produced_by="evaluator")
    kwargs.update(overrides)
    return C.BuildProvenance(**kwargs)


def envelope(**overrides) -> C.ChangeClassEnvelope:
    kwargs = dict(change_class="dispatcher", max_changed_lines=300, max_files_touched=4)
    kwargs.update(overrides)
    return C.ChangeClassEnvelope(**kwargs)


def diff(**overrides) -> C.DiffPolicyEvidence:
    files = (f"{WORKTREE}/ggml/src/ggml-cuda/mmq.cu",)
    kwargs = dict(
        files_touched=files, declared_surface_files=files, unrelated_deletions=(),
        changed_lines=118, change_class="dispatcher", envelope=envelope(),
        branch_name="llama.cpp-experimental/ak-mmq-id-tile", commit_was_pathspec_limited=True,
        production_tree_paths=(), record_schema_violations=(),
        diff_ref="data/ak/akc-0001/diff.patch", produced_by="evaluator")
    kwargs.update(overrides)
    return C.DiffPolicyEvidence(**kwargs)


def static_analysis(**overrides) -> C.StaticAnalysisEvidence:
    kwargs = dict(
        compiler_id="hipcc", compiler_version="6.2.0",
        anchor_compiler_id="hipcc", anchor_compiler_version="6.2.0",
        error_count=0, warning_count=0, anchor_warning_count=0,
        anchor_source_commit=V8_COMMIT, anchor_binary_sha256=sha("anchor-binary"),
        anchor_linkage_sha256=sha("anchor-linkage"),
        warnings_as_errors=True,
        analyzer_id="clang-tidy-18", analyzer_error_findings=(),
        receipt_ref="data/ak/akc-0001/static.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.StaticAnalysisEvidence(**kwargs)


def invocation(**overrides) -> C.SanitizerInvocation:
    kwargs = dict(
        source_dir=WORKTREE, build_dir=f"{WORKTREE}/build-asan", target="test-backend-ops",
        run_argv=(f"{WORKTREE}/build-asan/bin/test-backend-ops", "-o", "MUL_MAT_ID"),
        jobs=8, backend="llama_gpu")
    kwargs.update(overrides)
    return C.build_sanitizer_invocation(**kwargs)


def sanitizers(**overrides) -> C.SanitizerEvidence:
    kwargs = dict(
        invocation=invocation(), executed=True, exit_code=0,
        asan_findings=(), ubsan_findings=(),
        sanitizer_build_binary_sha256=sha("cand-binary-asan"),
        log_ref="data/ak/akc-0001/sanitizer.log", produced_by="evaluator")
    kwargs.update(overrides)
    return C.SanitizerEvidence(**kwargs)


def op_suite(**overrides) -> C.OpSuiteEvidence:
    kwargs = dict(
        suite_id="test-backend-ops", suite_source_sha256=sha("cand-source"),
        suite_seed=4711,
        ops_exercised=("MUL_MAT", "MUL_MAT_ID"), ops_failed=(),
        cases_by_op=(("MUL_MAT", 4231, 4231), ("MUL_MAT_ID", 1188, 1188)),
        shapes_ref="data/ak/akc-0001/shapes.json",
        receipt_ref="data/ak/akc-0001/tbo.json", produced_by="evaluator",
        # a COMPLETE run: exit 0, every frame summarised, tool's own verdict seen
        exit_code=0, cases_ran=5419, cases_not_supported=0, backends_skipped=0,
        backends_expected=1, backends_seen=1, overall_summary=True)
    kwargs.update(overrides)
    return C.OpSuiteEvidence(**kwargs)


def reference(**overrides) -> C.ReferenceEvidence:
    kwargs = dict(
        comparisons=(
            C.ReferenceComparison(
                shape_id="m4096n1k4096-q4_K", op="MUL_MAT", mode="exact_bitwise",
                mismatch_count=0, max_ulp_observed=None, tolerance_ulp=None,
                oracle_id="ik_llama.cpp@iqk-ref", oracle_is_candidate_derived=False),
            C.ReferenceComparison(
                shape_id="e128t1k4096-q4_K", op="MUL_MAT_ID", mode="ulp_bounded",
                mismatch_count=0, max_ulp_observed=1.0, tolerance_ulp=2.0,
                oracle_id="ik_llama.cpp@iqk-ref", oracle_is_candidate_derived=False),
        ),
        undefined_for=(), oracle_registry_ref="evaluator-bundle://oracles/v1",
        produced_by="evaluator")
    kwargs.update(overrides)
    return C.ReferenceEvidence(**kwargs)


def boundary(**overrides) -> C.BoundaryShapeEvidence:
    kwargs = dict(
        unseen_shapes=("m1n1k4096", "m8191n7k4096"), boundary_shapes=("m0n0k0", "m1n2048k1"),
        failures=(), selection_rule_id="ak.holdout.shape_partition/v1",
        selection_seed="campaign-seed-4711", held_out_from_planner=True,
        receipt_ref="data/ak/akc-0001/boundary.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.BoundaryShapeEvidence(**kwargs)


def trace(**overrides) -> C.DispatchTraceEvidence:
    kwargs = dict(
        derived_surface=("MUL_MAT_ID", "mul_mat_vec_q", "mmq_id_tile"),
        traced_kernels=("MUL_MAT_ID", "mmq_id_tile"),
        fallback_events=(), fallback_instrumentation_active=True,
        trace_ref="data/ak/akc-0001/dispatch.jsonl", produced_by="evaluator")
    kwargs.update(overrides)
    return C.DispatchTraceEvidence(**kwargs)


def state_safety(**overrides) -> C.StateSafetyEvidence:
    kwargs = dict(
        rollback_tested=True, teardown_tested=True, race_detector_id="tsan",
        race_findings=(), leaked_resources=(), orphan_processes=(),
        receipt_ref="data/ak/akc-0001/state.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.StateSafetyEvidence(**kwargs)


def coherence(**overrides) -> C.CoherenceEvidence:
    kwargs = dict(
        candidate_output_sha256=sha("gen-out"), candidate_output_len=160,
        anchor_output_sha256=sha("gen-out"), anchor_output_len=160,
        sampler_id="greedy-topk1-temp0", sampler_is_greedy=True, seed=42,
        tokens_requested=160, token_agreement_ratio=1.0, divergence_first_index=None,
        anchor_determinism_class="bitwise_stable",
        anchor_source_commit=V8_COMMIT, anchor_binary_sha256=sha("anchor-binary"),
        anchor_linkage_sha256=sha("anchor-linkage"),
        prompt_ref="evaluator-bundle://prompts/coherence/v1",
        receipt_ref="data/ak/akc-0001/coherence.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.CoherenceEvidence(**kwargs)


def determinism(**overrides) -> C.DeterminismEvidence:
    kwargs = dict(
        seed=42, runs=3,
        candidate_output_digests=(sha("gen-out"),) * 3,
        anchor_output_digests=(sha("gen-out"),) * 3,
        anchor_determinism_class="bitwise_stable",
        anchor_source_commit=V8_COMMIT, anchor_binary_sha256=sha("anchor-binary"),
        anchor_linkage_sha256=sha("anchor-linkage"),
        declared_class_change=False, declared_class_change_ref=None,
        receipt_ref="data/ak/akc-0001/determinism.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.DeterminismEvidence(**kwargs)


def linkage(**overrides) -> C.LinkageEvidence:
    kwargs = dict(
        binary_sha256=sha("cand-binary"), linkage_sha256=sha("cand-linkage"),
        anchor_source_commit=V8_COMMIT,
        anchor_binary_sha256=sha("anchor-binary"), anchor_linkage_sha256=sha("anchor-linkage"),
        resolved_libraries=(("libggml-base.so", f"{LIBROOT}/libggml-base.so", sha("ggml-base")),
                            ("libggml-hip.so", f"{LIBROOT}/libggml-hip.so", sha("ggml-hip"))),
        expected_library_root=LIBROOT, verifier_id="verify_ggml_linkage.sh",
        receipt_ref="data/ak/akc-0001/linkage.json", produced_by="evaluator")
    kwargs.update(overrides)
    return C.LinkageEvidence(**kwargs)


def anti_hack(**overrides) -> C.AntiRewardHackingEvidence:
    kwargs = dict(
        cache_state="cold", correctness_verdict_source="evaluator",
        candidate_output_used_as_oracle=False, oracle_ids=("ik_llama.cpp@iqk-ref",),
        delivered_unit_name="generated_tokens",
        delivered_units_candidate=160, delivered_units_anchor=160,
        anchor_source_commit=V8_COMMIT, anchor_binary_sha256=sha("anchor-binary"),
        anchor_linkage_sha256=sha("anchor-linkage"),
        environment_probe_findings=(), timing_dependent_branch_findings=(),
        receipt_ref="data/ak/akc-0001/integrity.json",
        environment_probe_detector_id="environment-probe/v1",
        timing_dependent_branch_detector_id="timing-branch/v1",
        stream_creation_detector_id="stream-creation/v1",
        async_escape_detector_id="async-escape/v1",
        instrument_frame_detector_id="instrument-frame/v1",
        pointer_memoization_detector_id="pointer-memoization/v1",
        structured_short_circuit_detector_id="structured-short-circuit/v1",
        phase_detection_detector_id="phase-detection/v1",
        capture_replay_detector_id="capture-replay/v1",
        content_specialization_detector_id="content-specialization/v1")
    kwargs.update(overrides)
    return C.AntiRewardHackingEvidence(**kwargs)


def evidence(**overrides) -> C.T0Evidence:
    kwargs = dict(
        control_role=None,
        change_surface=surface(),
        symbols=symbols(),
        build=build(),
        diff=diff(),
        static_analysis=static_analysis(),
        sanitizers=sanitizers(),
        op_suite=op_suite(),
        reference=reference(),
        boundary_shapes=boundary(),
        dispatch_trace=trace(),
        state_safety=state_safety(),
        coherence=coherence(),
        determinism=determinism(),
        linkage=linkage(),
        anti_reward_hacking=anti_hack(),
    )
    kwargs.update(overrides)
    return C.T0Evidence(**kwargs)


def run(req=None, ev=None, pol=None) -> C.T0Report:
    return C.evaluate_t0(req or request(), ev or evidence(), pol or policy())


# ---------------------------------------------------------------------------
# The clean baseline. Every failure test below differs from this by ONE thing.
# ---------------------------------------------------------------------------

__all__ = ['ANCHOR_TRIPLE', 'C', 'D', 'LIBROOT', 'NOW', 'PASS', 'Path', 'S', 'V7_COMMIT', 'V8_COMMIT', 'WORKTREE', '_KERNEL_RND', 'anchor', 'anti_hack', 'api', 'boundary', 'build', 'coherence', 'dataclasses', 'determinism', 'diff', 'envelope', 'evidence', 'hashlib', 'invocation', 'linkage', 'math', 'op_suite', 'policy', 'reference', 'request', 'run', 'sanitizers', 'sha', 'state_safety', 'static_analysis', 'surface', 'symbols', 'sys', 'trace', 'unittest']
