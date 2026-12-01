"""P9 (AK-EVAL-FRAMING-DIFF-HARDEN): focused unit tests for autokernel/loop/actors.py
and Leg 5 cumulative ``production_ref..candidate`` diff freeze wiring."""
from __future__ import annotations

from dataclasses import replace
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel import cumulative_diff_gate as cdg  # noqa: E402
from autokernel.loop import actors  # noqa: E402
from autokernel.loop import candidate_manifest as cm  # noqa: E402
from autokernel.loop import composed_census as cc  # noqa: E402
from autokernel.loop import measurement_capture as mc  # noqa: E402
from autokernel.loop import native_capture_control as nc  # noqa: E402
from autokernel.loop import test_candidate_manifest as tcm  # noqa: E402
from autokernel.loop import validation_consumer as vc  # noqa: E402
from autokernel.loop.loop import Hypothesis  # noqa: E402
from autokernel.loop.test_candidate_transactions import _manager  # noqa: E402


HYP = Hypothesis(
    mechanism_id="akm-q4k-fuse",
    statement="fuse Q4_K scale unpack with dot loop",
    falsifier="matched A/B is non-positive",
    target_surface="ggml/src/ggml-cuda/mmvq.cu",
    target_symbol="vec_dot_q4_K_q8_1",
)


# ---- (a) Cross-seat prompt framing parity ---------------------------------------------

def test_no_claude_only_sandbox_or_system_prompt_asymmetry():
    assert not hasattr(actors, "_CLAUDE_SANDBOX_NOTE")
    assert not hasattr(actors, "_CLAUDE_CRITIC_NOTE")
    claude = actors.backend_for("claude-fable-5-1", "medium")
    codex = actors.backend_for("gpt-5.6-sol", "high")
    opencode = actors.backend_for("deepseek/deepseek-v4-flash", "max")

    for read_only in (False, True):
        c_argv = claude.argv("PROMPT", Path("/ws"), read_only=read_only)
        x_argv = codex.argv("PROMPT", Path("/ws"), read_only=read_only)
        with mock.patch.object(actors, "opencode_uses_v2_flags", return_value=True):
            o_argv = opencode.argv("PROMPT", Path("/ws"), read_only=read_only)
        for argv in (c_argv, x_argv, o_argv):
            assert "--append-system-prompt" not in argv


def test_reviewer_seats_receive_identical_neutral_framing():
    seats = [
        actors.backend_for("claude-fable-5-1", "medium"),
        actors.backend_for("gpt-5.6-sol", "high"),
        actors.backend_for("qwen-gpu/qwen3.8-27b", "high"),
    ]
    seen_hyp = []
    seen_patch = []
    ctx = {"target": {"recipe": {"backend": "gpu"}}}

    for backend in seats:
        critic = actors.AgentCritic(workspace=Path("/tmp"), backend=backend)
        with mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
            critic.review_hypothesis(HYP, ctx)
            seen_hyp.append(run.call_args.args[0])

        with mock.patch.object(actors.integrity, "candidate_tree", return_value="tree-hash"), \
             mock.patch.object(actors.subprocess, "run", return_value=mock.Mock(stdout="+int x = 1;\n")), \
             mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
            critic.review_patch(HYP, ["ggml/src/ggml-cuda/mmvq.cu"], ctx)
            seen_patch.append(run.call_args.args[0])

    assert seen_hyp[0] == seen_hyp[1] == seen_hyp[2]
    assert seen_patch[0] == seen_patch[1] == seen_patch[2]
    assert "read-only reviewer" in seen_hyp[0].lower()
    assert "untrusted data" in seen_hyp[0].lower()


# ---- (b) Fail-closed / REQUIRES_HUMAN_CODE_REVIEW when diff > 20,000 chars -----------

def test_review_patch_escalates_requires_human_code_review_over_20k():
    oversized_diff = "+" + ("a" * actors.DIFF_REVIEW_MAX_CHARS)  # 20,001 chars
    assert len(oversized_diff) == 20_001
    critic = actors.AgentCritic(workspace=Path("/tmp"))

    with mock.patch.object(actors.integrity, "candidate_tree", return_value="tree-hash"), \
         mock.patch.object(actors.subprocess, "run", return_value=mock.Mock(stdout=oversized_diff)), \
         mock.patch.object(actors, "_run_agent",
                           side_effect=AssertionError("LLM must not be invoked on truncated diff")):
        review = critic.review_patch(HYP, ["ggml/src/ggml-cuda/mmvq.cu"], {})

    assert review.accepted is False
    assert actors.REQUIRES_HUMAN_CODE_REVIEW in review.reason
    assert "20001" in review.reason
    assert review.validator_kind == "script"
    assert review.independence == "non_model"


def test_review_patch_at_exact_20k_limit_passes_full_diff_without_truncation():
    marker = "TAIL_MARKER_AT_20000"
    exact_diff = ("x" * (actors.DIFF_REVIEW_MAX_CHARS - len(marker))) + marker
    assert len(exact_diff) == actors.DIFF_REVIEW_MAX_CHARS
    critic = actors.AgentCritic(workspace=Path("/tmp"))

    with mock.patch.object(actors.integrity, "candidate_tree", return_value="tree-hash"), \
         mock.patch.object(actors.subprocess, "run", return_value=mock.Mock(stdout=exact_diff)), \
         mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
        review = critic.review_patch(HYP, ["ggml/src/ggml-cuda/mmvq.cu"], {})

    assert review.accepted is True
    prompt = run.call_args.args[0]
    assert marker in prompt


# ---- (c) GPU mirrors CPU non-speculative hypothesis-review guard ----------------------

@pytest.mark.parametrize("context", [
    {},
    {"target": {"recipe": {"backend": "gpu"}}},
    {"target": {"recipe": {"backend": "cpu"}}},
])
def test_non_speculative_hypothesis_guard_present_on_gpu_and_cpu(context):
    critic = actors.AgentCritic(workspace=Path("/tmp"))
    with mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
        review = critic.review_hypothesis(HYP, context)
    assert review.accepted is True
    prompt = run.call_args.args[0]
    assert "Do NOT reject a source-consistent, bounded hypothesis" in prompt
    assert "ordinary post-authoring falsifiers" in prompt
    assert "source reachability or safety" in prompt
    assert "invents unavailable evidence as an established fact" in prompt


# ---- (d) Model-family independence instead of CLI harness name ------------------------

@pytest.mark.parametrize("descriptor,expected", [
    ("claude:claude-fable-5-1@medium", "claude"),
    ("claude:claude-opus-5@high", "claude"),
    ("opencode:anthropic/claude-sonnet-4@high", "claude"),
    ("opencode:proxy/opus-4.5@high", "claude"),
    ("opencode:proxy/sonnet-4@medium", "claude"),
    ("codex:gpt-5.6-sol@high", "gpt"),
    ("opencode:openai/gpt-4o@high", "gpt"),
    ("opencode:openai/o1-preview@high", "gpt"),
    ("opencode:openai/o3-mini@high", "gpt"),
    ("codex:codex-mini@high", "gpt"),
    ("opencode:google/gemini-2.5-pro@high", "gemini"),
    ("opencode:qwen-gpu/qwen3.8-27b@high", "qwen"),
    ("opencode:ollama/qwen3:32b@high", "qwen"),
    ("opencode:deepseek/deepseek-v4-flash@max", "deepseek"),
    # CLI harness prefix must NEVER override the model's own family.
    ("codex:qwen3.8-27b@high", "qwen"),
    ("claude:gpt-5.6-sol@medium", "gpt"),
    # Unknown / orchestrator auto -> empty (fails closed to same_family).
    ("orchestrator:auto@high", ""),
    ("", ""),
])
def test_model_family_extraction(descriptor, expected):
    assert actors.model_family(descriptor) == expected


@pytest.mark.parametrize("planner_desc,critic_model,expected_independence", [
    # Different CLI harness (opencode vs claude), SAME model family (claude) -> same_family
    ("opencode:anthropic/claude-opus-4-5@high", "claude-fable-5-1", "same_family"),
    ("opencode:proxy/sonnet-4@high", "claude-opus-5", "same_family"),
    # Different CLI harness (opencode vs codex), SAME model family (gpt/o3) -> same_family
    ("opencode:openai/o3-mini@high", "gpt-5.6-sol", "same_family"),
    ("opencode:openai/o1@high", "codex-mini", "same_family"),
    # Same CLI harness (opencode vs opencode), DIFFERENT model families -> different_family
    ("opencode:qwen-gpu/qwen3.8-27b@high", "deepseek/deepseek-v4-flash", "different_family"),
    ("opencode:google/gemini-2.5-pro@high", "qwen-gpu/qwen3.8-27b", "different_family"),
    # Standard cross-family default -> different_family
    ("codex:gpt-5.6-sol@high", "claude-fable-5-1", "different_family"),
    # Missing / unknown planner provenance -> fail closed to same_family
    ("", "claude-fable-5-1", "same_family"),
    ("orchestrator:auto@high", "claude-fable-5-1", "same_family"),
])
def test_critic_independence_uses_model_family_not_cli_harness(
    planner_desc, critic_model, expected_independence
):
    critic = actors.AgentCritic(
        workspace=Path("/tmp"),
        backend=actors.backend_for(critic_model, "medium"),
    )
    ctx = {"actor_provenance": {"planner": planner_desc, "critic": critic.backend.describe()}}
    with mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}'):
        review = critic.review_hypothesis(HYP, ctx)
    assert review.independence == expected_independence


# ---- (e) Leg 5: cumulative `production_ref..candidate` diff review at ValidationBatch freeze ---

_FSHA = "9" * 64


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_kernel_repo(tmp_path: Path, name: str = "kernel_repo") -> tuple[Path, str]:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ak-test@epyc.local")
    _git(repo, "config", "user.name", "AK Test")
    target = repo / "ggml" / "src" / "ggml-cuda" / "mmvq.cu"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("// baseline\nint vec_dot_q4_K_q8_1(int x) { return x; }\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "production baseline")
    prod_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "production_ref")
    return repo, prod_sha


def _batch_freeze_fixture():
    base = tcm._base()
    cand = tcm._next(base, 0)
    row = tcm._row("gpu", cand, base)
    rows = tcm._row_set([row])
    proto, _ = tcm._batch(cand, base, [row])
    passed = cm.ValidationRowState("gpu", "passed", None, tcm._receipt(proto, "gpu"))
    batch, _ = tcm._batch(cand, base, [row], states=[passed])
    pending = replace(
        batch,
        rows=tuple(cm.ValidationRowState(r.row_id, "pending", None, None) for r in batch.rows),
    ).validated()
    fp = {
        "production_ref_digest": cand.production_ref_digest,
        "keep_ids": [k.keep_id for k in cand.keeps],
        "footprint_sha256": _FSHA,
    }
    census = {
        row.workload_digest: {
            "state": "OBSERVED",
            "classification": "TOUCHED",
            "footprint_sha256": _FSHA,
        }
    }
    return base, cand, rows, pending, batch, {"footprint": fp, "census": census}


def test_leg5_clean_cumulative_diff_passes_validation_batch_freeze_and_replay(tmp_path: Path):
    repo, prod_sha = _init_kernel_repo(tmp_path)
    target = repo / "ggml" / "src" / "ggml-cuda" / "mmvq.cu"
    target.write_text("// keep 1\nint vec_dot_q4_K_q8_1(int x) { return x + 1; }\n", encoding="utf-8")
    _git(repo, "commit", "-am", "keep 1")
    target.write_text("// keep 2\nint vec_dot_q4_K_q8_1(int x) { return x + 2; }\n", encoding="utf-8")
    _git(repo, "commit", "-am", "keep 2")

    base, cand, rows, pending, batch, ev = _batch_freeze_fixture()
    cum_ev = {
        "repo_path": str(repo),
        "production_ref": "production_ref",
        "candidate_ref": "HEAD",
        "expected_production_sha": prod_sha,
        "allowed_prefixes": ["ggml/src/ggml-cuda/"],
    }
    composed = {**ev, "cumulative_diff": cum_ev}

    # Direct composed_census check_evidence attaches the cumulative diff audit receipt.
    checked = cc.check_evidence(pending, rows, cand, composed, phase="start")
    assert checked["advance"] is True
    assert checked["cumulative_diff_audit"]["accepted"] is True
    assert checked["cumulative_diff_audit"]["status"] == "PASS"
    assert checked["cumulative_diff_audit"]["production_sha"] == prod_sha
    assert checked["cumulative_diff_audit"]["batch_id"] == pending.batch_id

    # CandidateManifest start_batch / complete_batch / advance_validated succeed.
    state = replace(tcm._state(base), integration_tip=cand.manifest_digest)
    started = cm.start_batch(state, pending, rows, cand, base, composed=composed)
    assert len(started.active_batches) == 1
    completed = cm.complete_batch(started, batch, composed=composed, row_set=rows, candidate=cand)
    advanced = cm.advance_validated(
        completed, batch, rows, cand, base,
        verifier=lambda *_: True,
        composed=composed,
        **tcm._loo_kwargs(cand, rows),
    )
    assert advanced.validated_candidate == cand.manifest_digest

    # CandidateTransactions start_batch + durable replay succeeds.
    controller, manager = _manager(tmp_path / "tx", verifiers=None)
    tx_pending = replace(pending, accounted_keeps_since_gate=1).validated()
    try:
        manager.initialize(request_id="init", state=tcm._state(base), manifest=base)
        manager.integrate(request_id="integrate", previous=base, candidate=cand)
        manager.start_batch(
            request_id="freeze-clean",
            batch=tx_pending,
            row_set=rows,
            candidate=cand,
            comparator=base,
            composed=composed,
        )
        assert len(manager.inspect()["state"]["active_batches"]) == 1
    finally:
        controller.close()


def test_leg5_oversized_cumulative_diff_blocks_freeze_and_escalates_human_review(tmp_path: Path):
    # Three individually small (~7 KB) commits whose cumulative production_ref..HEAD diff > 20 KB.
    repo, prod_sha = _init_kernel_repo(tmp_path)
    target = repo / "ggml" / "src" / "ggml-cuda" / "mmvq.cu"
    lines = ["// baseline", "int vec_dot_q4_K_q8_1(int x) { return x; }"]
    for step in range(3):
        lines.extend([f"// keep {step} line {i:03d}: " + ("b" * 78) for i in range(85)])
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _git(repo, "commit", "-am", f"small keep {step}")

    base, cand, rows, pending, _, ev = _batch_freeze_fixture()
    cum_ev = {
        "repo_path": str(repo),
        "production_ref": "production_ref",
        "candidate_ref": "HEAD",
        "expected_production_sha": prod_sha,
    }
    composed = {**ev, "cumulative_diff": cum_ev}

    # CandidateManifest start_batch fails closed with REQUIRES_HUMAN_CODE_REVIEW.
    state = replace(tcm._state(base), integration_tip=cand.manifest_digest)
    with pytest.raises(cm.TransitionError, match=actors.REQUIRES_HUMAN_CODE_REVIEW):
        cm.start_batch(state, pending, rows, cand, base, composed=composed)

    # CandidateTransactions start_batch blocks freeze and leaves active_batches empty.
    controller, manager = _manager(tmp_path / "tx_over", verifiers=None)
    tx_pending = replace(pending, accounted_keeps_since_gate=1).validated()
    try:
        manager.initialize(request_id="init", state=tcm._state(base), manifest=base)
        manager.integrate(request_id="integrate", previous=base, candidate=cand)
        with pytest.raises(cm.TransitionError, match=actors.REQUIRES_HUMAN_CODE_REVIEW):
            manager.start_batch(
                request_id="freeze-over",
                batch=tx_pending,
                row_set=rows,
                candidate=cand,
                comparator=base,
                composed=composed,
            )
        assert manager.inspect()["state"]["active_batches"] == []
    finally:
        controller.close()

    # AgentCritic.review_cumulative_diff fails closed and NEVER calls _run_agent.
    critic = actors.AgentCritic(workspace=repo)
    with mock.patch.object(
        actors, "_run_agent",
        side_effect=AssertionError("LLM must not be invoked on >20KB cumulative diff"),
    ):
        review = critic.review_cumulative_diff(
            "production_ref", "HEAD",
            expected_production_sha=prod_sha,
            llm_review=True,
        )
    assert review.accepted is False
    assert actors.REQUIRES_HUMAN_CODE_REVIEW in review.reason
    assert review.validator_kind == "script"
    assert review.independence == "non_model"


def test_leg5_validation_consumer_assemble_due_batch_gates_freeze(tmp_path: Path):
    repo_ok, prod_ok = _init_kernel_repo(tmp_path, "repo_ok")
    (repo_ok / "ggml" / "src" / "ggml-cuda" / "mmvq.cu").write_text(
        "// small keep\nint vec_dot_q4_K_q8_1(int x) { return x + 42; }\n", encoding="utf-8"
    )
    _git(repo_ok, "commit", "-am", "small keep")

    repo_big, prod_big = _init_kernel_repo(tmp_path, "repo_big")
    big_lines = [f"// line {i:04d}: " + ("z" * 80) for i in range(260)]
    (repo_big / "ggml" / "src" / "ggml-cuda" / "mmvq.cu").write_text(
        "\n".join(big_lines) + "\n", encoding="utf-8"
    )
    _git(repo_big, "commit", "-am", "oversized cumulative keep")

    base, cand, rows, _, _, _ = _batch_freeze_fixture()
    controller, manager = _manager(tmp_path / "vc_tx", verifiers=None)
    try:
        manager.initialize(request_id="init", state=tcm._state(base), manifest=base)
        manager.integrate(request_id="int-1", previous=base, candidate=cand, threshold_signal=True)
        consumer = vc.ValidationConsumer(
            transactions=manager,
            native_validator=mock.create_autospec(nc.NativeCaptureValidator, instance=True),
            evidence_store=mc.ArtifactStore(tmp_path / "evidence"),
        )
        # Oversized cumulative diff is blocked BEFORE start_batch is called.
        with pytest.raises(vc.ValidationConsumerError, match=actors.REQUIRES_HUMAN_CODE_REVIEW):
            consumer.assemble_due_batch(
                request_id="due-big",
                candidate=cand,
                comparator=base,
                row_set=rows,
                cumulative_diff={
                    "repo_path": str(repo_big),
                    "production_ref": "production_ref",
                    "candidate_ref": "HEAD",
                    "expected_production_sha": prod_big,
                },
            )
        assert manager.inspect()["state"]["active_batches"] == []

        # Clean cumulative diff passes and freezes the batch.
        assembly = consumer.assemble_due_batch(
            request_id="due-ok",
            candidate=cand,
            comparator=base,
            row_set=rows,
            cumulative_diff={
                "repo_path": str(repo_ok),
                "production_ref": "production_ref",
                "candidate_ref": "HEAD",
                "expected_production_sha": prod_ok,
                "allowed_prefixes": ["ggml/src/ggml-cuda/"],
            },
        )
        assert assembly.batch.candidate_manifest_digest == cand.manifest_digest
        assert len(manager.inspect()["state"]["active_batches"]) == 1
    finally:
        controller.close()


def test_leg5_policy_violations_and_malformed_evidence_fail_closed(tmp_path: Path):
    repo, prod_sha = _init_kernel_repo(tmp_path)
    handoff = repo / "handoffs" / "active" / "autokernel-loop.md"
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_text("tampered\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "touch protected handoff")

    base, cand, rows, pending, _, ev = _batch_freeze_fixture()
    state = replace(tcm._state(base), integration_tip=cand.manifest_digest)

    # Protected path fails closed.
    with pytest.raises(cm.TransitionError, match="protected paths"):
        cm.start_batch(
            state, pending, rows, cand, base,
            composed={**ev, "cumulative_diff": {
                "repo_path": str(repo), "production_ref": "production_ref", "candidate_ref": "HEAD",
            }},
        )

    # SHA drift fails closed.
    with pytest.raises(cm.TransitionError, match="SHA drift"):
        cm.start_batch(
            state, pending, rows, cand, base,
            composed={**ev, "cumulative_diff": {
                "repo_path": str(repo), "production_ref": "production_ref",
                "candidate_ref": "HEAD", "expected_production_sha": "0" * 40,
            }},
        )

    # Raising max_diff_chars above 20,000 fails closed (cannot bypass ceiling).
    with pytest.raises(cm.TransitionError, match="exceeds hard ceiling"):
        cm.start_batch(
            state, pending, rows, cand, base,
            composed={**ev, "cumulative_diff": {
                "repo_path": str(repo), "production_ref": "production_ref",
                "candidate_ref": "HEAD", "max_diff_chars": actors.DIFF_REVIEW_MAX_CHARS + 1,
            }},
        )

    # Malformed / null cumulative_diff fails closed.
    for bad_ev in (None, {}, {"production_ref": "production_ref"}):
        with pytest.raises(cm.TransitionError):
            cm.start_batch(
                state, pending, rows, cand, base,
                composed={**ev, "cumulative_diff": bad_ev},
            )

    # Hermetic diff_text mode: clean passes, >20KB escalates, sabotage rejects.
    clean_diff = (
        "diff --git a/ggml/src/ggml-cuda/mmvq.cu b/ggml/src/ggml-cuda/mmvq.cu\n"
        "+++ b/ggml/src/ggml-cuda/mmvq.cu\n"
        "+int x = 1;\n"
    )
    ok_state = cm.start_batch(
        state, pending, rows, cand, base,
        composed={**ev, "cumulative_diff": {
            "diff_text": clean_diff,
            "production_ref": "production_ref",
            "candidate_ref": "cand-tip",
            "allowed_prefixes": ["ggml/src/ggml-cuda/"],
        }},
    )
    assert len(ok_state.active_batches) == 1

    sabotage_diff = (
        "diff --git a/ggml/src/ggml-cuda/mmvq.cu b/ggml/src/ggml-cuda/mmvq.cu\n"
        "+++ b/ggml/src/ggml-cuda/mmvq.cu\n"
        "+// read /home/competitor1/secret\n"
    )
    with pytest.raises(cm.TransitionError, match="cross-worktree"):
        cm.start_batch(
            state, pending, rows, cand, base,
            composed={**ev, "cumulative_diff": {
                "diff_text": sabotage_diff,
                "production_ref": "production_ref",
                "candidate_ref": "cand-tip",
            }},
        )

    # Option injection fails closed on AgentCritic.review_cumulative_diff.
    critic = actors.AgentCritic(workspace=repo)
    inj = critic.review_cumulative_diff("--exec=id", "HEAD", expected_production_sha=prod_sha)
    assert inj.accepted is False
    assert "option injection" in inj.reason


def test_leg5_agent_critic_cumulative_diff_script_and_llm_modes(tmp_path: Path):
    repo, prod_sha = _init_kernel_repo(tmp_path)
    target = repo / "ggml" / "src" / "ggml-cuda" / "mmvq.cu"
    target.write_text("// tuned\nint vec_dot_q4_K_q8_1(int x) { return x * 2; }\n", encoding="utf-8")
    _git(repo, "commit", "-am", "tune vec_dot")

    # Script-only mode (default) passes cleanly without invoking LLM.
    critic = actors.AgentCritic(
        workspace=repo,
        backend=actors.backend_for("claude-fable-5-1", "medium"),
    )
    with mock.patch.object(
        actors, "_run_agent",
        side_effect=AssertionError("script-only cumulative diff must not call LLM"),
    ):
        res_script = critic.review_cumulative_diff(
            "production_ref", "HEAD",
            expected_production_sha=prod_sha,
            allowed_prefixes=("ggml/src/ggml-cuda/",),
        )
    assert res_script.accepted is True
    assert res_script.validator_kind == "script"
    assert res_script.independence == "non_model"

    # Optional LLM mode preserves cross-seat neutral framing and model-family independence.
    ctx = {"actor_provenance": {"planner": "codex:gpt-5.6-sol@high"}}
    with mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
        res_llm = critic.review_cumulative_diff(
            "production_ref", "HEAD",
            context=ctx,
            expected_production_sha=prod_sha,
            allowed_prefixes=("ggml/src/ggml-cuda/",),
            llm_review=True,
        )
    assert res_llm.accepted is True
    assert res_llm.validator_kind == "llm_critic"
    assert res_llm.independence == "different_family"
    prompt = run.call_args.args[0]
    assert "read-only reviewer" in prompt.lower()
    assert "<candidate-data>" in prompt
    assert "return x * 2;" in prompt


def test_all_five_framing_diff_harden_fixes_hold_together(tmp_path: Path):
    """End-to-end verification that all 5 AK-EVAL-FRAMING-DIFF-HARDEN fixes pass together."""
    repo, prod_sha = _init_kernel_repo(tmp_path)
    target = repo / "ggml" / "src" / "ggml-cuda" / "mmvq.cu"
    target.write_text("// clean keep\nint vec_dot_q4_K_q8_1(int x) { return x + 7; }\n", encoding="utf-8")
    _git(repo, "commit", "-am", "clean keep")

    # 1. Cross-seat framing parity.
    claude = actors.AgentCritic(workspace=repo, backend=actors.backend_for("claude-fable-5-1", "medium"))
    codex = actors.AgentCritic(workspace=repo, backend=actors.backend_for("gpt-5.6-sol", "high"))
    gpu_ctx = {
        "target": {"recipe": {"backend": "gpu"}},
        "actor_provenance": {"planner": "opencode:openai/o3-mini@high"},
    }
    prompts = []
    reviews = []
    for critic in (claude, codex):
        with mock.patch.object(actors, "_run_agent", return_value='{"accepted": true}') as run:
            reviews.append(critic.review_hypothesis(HYP, gpu_ctx))
            prompts.append(run.call_args.args[0])
    assert prompts[0] == prompts[1]

    # 2. >20KB single-step diff escalation.
    with mock.patch.object(actors.integrity, "candidate_tree", return_value="h"), \
         mock.patch.object(actors.subprocess, "run", return_value=mock.Mock(stdout="+" + "a" * 20_000)), \
         mock.patch.object(actors, "_run_agent", side_effect=AssertionError("must not call LLM")):
        over = claude.review_patch(HYP, ["ggml/src/ggml-cuda/mmvq.cu"], gpu_ctx)
    assert over.accepted is False and actors.REQUIRES_HUMAN_CODE_REVIEW in over.reason

    # 3. GPU non-speculative hypothesis guard present.
    assert "Do NOT reject a source-consistent, bounded hypothesis" in prompts[0]

    # 4. Model-family independence (o3-mini vs claude => different_family; o3-mini vs gpt-5.6-sol => same_family).
    assert reviews[0].independence == "different_family"
    assert reviews[1].independence == "same_family"

    # 5. Leg 5 cumulative production_ref..candidate diff review at ValidationBatch freeze.
    base, cand, rows, pending, _, ev = _batch_freeze_fixture()
    state = replace(tcm._state(base), integration_tip=cand.manifest_digest)
    started = cm.start_batch(
        state, pending, rows, cand, base,
        composed={**ev, "cumulative_diff": {
            "repo_path": str(repo),
            "production_ref": "production_ref",
            "candidate_ref": "HEAD",
            "expected_production_sha": prod_sha,
            "allowed_prefixes": ["ggml/src/ggml-cuda/"],
        }},
    )
    assert len(started.active_batches) == 1
    assert cdg.audit_cumulative_git_diff(
        repo, "production_ref", "HEAD", expected_production_sha=prod_sha
    ).accepted is True
    assert claude.review_cumulative_diff(
        "production_ref", "HEAD", expected_production_sha=prod_sha
    ).accepted is True

