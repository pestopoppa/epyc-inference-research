"""P9 (AK-EVAL-FRAMING-DIFF-HARDEN): focused unit tests for autokernel/loop/actors.py."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel.loop import actors  # noqa: E402
from autokernel.loop.loop import Hypothesis  # noqa: E402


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
