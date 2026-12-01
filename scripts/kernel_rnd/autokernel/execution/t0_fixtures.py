"""Shared synthetic (non-recorded) fixtures for the T0 provider tests.

Lives outside any test module so test files never import each other (C5-10).
"""
from __future__ import annotations

from pathlib import Path

from autokernel.evaluator import api, correctness
from autokernel.execution import t0_provider as t0

_HERE = Path(__file__).resolve()

# Real SHA-256 values, not `"a" * 64`. `schemas.is_placeholder_digest` refuses a
# single repeated hex character precisely because no hash ever emits one, and
# this module's `_req_sha256` calls it — so a lazy fixture is refused by the
# same rule that refuses a fabricated anchor. These are
# sha256(b"ak-t0-test-fixture-<X>").
SHA_A = "e97e8ca8f0f142ac245595e63b98303aa1f9971827ef474693c21ad8b1013896"
SHA_B = "533b46c31ced63c1b4631c7a1569231018ed56f90875931be1b6657f3b7e5e4d"
SHA_C = "cf4047c088463b8eda4e4ff4a935a84968d77207f25c046d1d375550faf506ad"
SHA_D = "345a34511f86b38c32c99a6581188df0cd17a31570b11b8e957005fda70b8765"
SHA_E = "6ece250d9e12238aff48865301134000a545e0d21fd6d331c33584932c60a5f2"
SHA_F = "b8d88ca61c6c566bf04116fc7b695eb0d2127551c44b088d24e186e1709db7c3"
COMMIT_ANCHOR = "67a433bf45a8a091d83b4ea0b32ff0735fd51800"
COMMIT_CANDIDATE = "9f3c1a77b2d4e6058c19ab3e7d5f04b8c6172e9d"
PLACEHOLDER = "0" * 64

WORKTREE = "/mnt/raid0/llm/llama.cpp-experimental"
BUILD_DIR = "/mnt/raid0/llm/llama.cpp-experimental/build-t0"
BIN_DIR = "/mnt/raid0/llm/llama.cpp-experimental/build-t0/bin"
PROD_TREE = "/mnt/raid0/llm/llama.cpp"


class FakeClaim:
    """Minimal `HeldClaim`. Structural duck-typing is the seam, by design."""

    def __init__(self, held: bool = True, claim_id: str = "akclaim-cpu-0-95") -> None:
        self._held = held
        self._id = claim_id

    @property
    def claim_id(self) -> str:
        return self._id

    def is_held(self) -> bool:
        return self._held

    def describe(self) -> str:
        return f"cpu region 0-95, held={self._held}"


def capture(argv, stdout="", stderr="", exit_code=0, env=(), orphans=(),
            timed_out=False, signalled=False):
    return t0.CompletedProcess(
        argv=tuple(argv), env=tuple(env), cwd=WORKTREE, exit_code=exit_code,
        stdout=stdout, stderr=stderr, duration_s=0.5, timed_out=timed_out,
        signalled=signalled, orphans=tuple(orphans))


def candidate_build(**overrides):
    kwargs = dict(
        worktree=WORKTREE, build_dir=BUILD_DIR, source_commit=COMMIT_CANDIDATE,
        source_sha256=SHA_A, binary=f"{BIN_DIR}/llama-cli", library_path=BIN_DIR,
        test_backend_ops=f"{BIN_DIR}/test-backend-ops")
    kwargs.update(overrides)
    return t0.CandidateBuild(**kwargs)


def tools():
    return t0.ToolPaths(bash="/bin/bash",
                        verify_ggml_linkage_sh=str(_HERE.parents[4] / "scripts" / "utils"
                                                   / "verify_ggml_linkage.sh"),
                        cmake="/usr/bin/cmake")


def op_suite_plan(**overrides):
    kwargs = dict(backend_filter="CPU", ops=("MUL_MAT", "MUL_MAT_ID"),
                  suite_id="test-backend-ops/v1", suite_source_sha256=SHA_A)
    kwargs.update(overrides)
    return t0.OpSuitePlan(**kwargs)


def execution_plan(**overrides):
    kwargs = dict(
        candidate=candidate_build(), tools=tools(), op_suite=op_suite_plan(),
        dispatch=t0.DispatchTracePlan(derived_surface=("MUL_MAT", "MUL_MAT_ID")),
        candidate_diff_text="")
    kwargs.update(overrides)
    return t0.T0ExecutionPlan(**kwargs)


def generation_plan(**overrides):
    kwargs = dict(prompt="The capital of France is", prompt_ref="ak-prompt-001",
                  n_predict=32, seed=42)
    kwargs.update(overrides)
    return t0.GenerationPlan(**kwargs)


def anchor_capture(**overrides):
    kwargs = dict(source_commit=COMMIT_ANCHOR, binary_sha256=SHA_B, linkage_sha256=SHA_C)
    kwargs.update(overrides)
    return t0.AnchorCapture(**kwargs)


def evaluation_request(*, anchor=None, source_sha256=SHA_A, binary_sha256=SHA_D,
                       linkage_sha256=SHA_E, determinism_class="not_measured",
                       repeats=0):
    return api.EvaluationRequest(
        event_id="ake-0001", campaign_id="ak-0001", candidate_id="akc-0001", tier="T0",
        backend="llama_cpu", phase="decode", cell_class="operator_microbench",
        protocol_id=api.PROTOCOL_ID,
        artifact=api.ArtifactIdentity(source_sha256=source_sha256,
                                      binary_sha256=binary_sha256,
                                      linkage_sha256=linkage_sha256),
        anchor=anchor,
        evaluator=api.EvaluatorIdentity(id="ak-eval/v1", bundle_sha256=SHA_A,
                                        runtime_source_label_ref="ref://bundle"),
        scope_denominator=api.ScopeDenominator(machine_subset="full", numa_nodes=(),
                                               devices=(), cores=96),
        scope_manifest_sha256=SHA_A, co_residency="single",
        determinism=api.DeterminismReport(determinism_class=determinism_class,
                                          same_seed_repeat_runs=repeats),
        metric="op_throughput_gflops", metric_direction="higher_better", reps=1,
        change_class="parameter", anchor_tier="T0", transfer_ratio_to=(),
        created_at="2026-08-03T22:00:00Z", campaign_controls=None, calibration=None)


def t0_policy():
    return correctness.T0Policy(
        required_backend_ops=correctness.MANDATORY_BACKEND_OPS,
        symbol_shrinkage_reject_ratio=0.6,
        diff_ceiling=correctness.DiffComplexityCeiling(
            backend="llama_cpu", max_changed_lines=400, max_files_touched=10,
            shared_core_forces_review=True),
        determinism_min_runs=3, coherence_tolerance_floor=0.98,
        policy_ref="ak-policy/v1")
