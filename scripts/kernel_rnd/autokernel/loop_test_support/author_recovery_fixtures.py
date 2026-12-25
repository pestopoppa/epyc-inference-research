"""Shared author recovery fixtures."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autokernel.loop import actor_metrics, actors, bench, gates, integrity
from autokernel.loop import loop as loop_mod

TARGET = "ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp"


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


def _hypothesis() -> loop_mod.Hypothesis:
    return loop_mod.Hypothesis(
        mechanism_id="akm-q4k-x4t-avx512", statement="512-bit inner loop",
        falsifier="no clear of the decode floor",
        target_surface=f"{TARGET}: mul_mat_qX_K_q8_2_X4_T body (lines 795-876)",
        target_symbol="mul_mat_qX_K_q8_2_X4_T<DequantizerQ4K_AVX2, 1>")


def _comparison(effect=0.05):
    return bench.Comparison(
        surface="tg128", anchor_samples=[100.0], candidate_samples=[100.0 * (1 + effect)],
        effect=effect, estimator="median_over_median", pairs=5,
        noise_floor_pct=1.0, residency={"invocations": 10, "resident": 10})


class _Critic:
    def __init__(self):
        self.patch_reviews = []

    def review_hypothesis(self, hypothesis, context):
        return loop_mod.Review(True)

    def review_patch(self, hypothesis, paths, context):
        self.patch_reviews.append(tuple(paths))
        return loop_mod.Review(True)


class _Lane(unittest.TestCase):
    """A real git lane: one committed kernel file, HEAD detached at `base`."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.ws = root / "workers" / "lane0"
        (self.ws / Path(TARGET).parent).mkdir(parents=True)
        (self.ws / TARGET).write_text("int kernel() { return 0; }\n")
        (self.ws / "README").write_text("tree\n")
        _git(self.ws, "init", "-q")
        _git(self.ws, "add", "-A")
        _git(self.ws, "commit", "-q", "-m", "anchor")
        self.base = _git(self.ws, "rev-parse", "HEAD")
        _git(self.ws, "checkout", "-q", "--detach", self.base)

    def tearDown(self):
        self._tmp.cleanup()

    def edit(self, text="int kernel() { return 1; }\n", path=TARGET):
        target = self.ws / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def planner(self, reply: str = "", *, edit=None, capped=True) -> actors.AgentPlanner:
        """An AgentPlanner whose author call (optionally) edits the lane, then replies
        `reply` -- the run 10b shape when empty and `capped`."""
        planner = actors.AgentPlanner(workspace=self.ws)

        def call(*_args, **_kw):
            if edit is not None:
                edit()
            if capped and not reply.strip():
                return actors._Reply(reply, failure_class=actor_metrics.OUTPUT_CAPPED_EMPTY)
            return reply
        self._run_agent = mock.patch.object(actors, "_run_agent", side_effect=call)
        self._run_agent.start()
        self.addCleanup(self._run_agent.stop)
        return planner

    def iterate(self, planner, *, author_lane="default", critic=None, gate_calls=None,
                patch_rounds=loop_mod.PATCH_ROUNDS):
        gate_calls = gate_calls if gate_calls is not None else []

        def gate(hypothesis, paths):
            gate_calls.append(tuple(paths))
            return True, [gates.Verdict("compile", True)]

        hypothesis = _hypothesis()
        proposer = mock.Mock(wraps=planner)
        proposer.propose = mock.Mock(return_value=hypothesis)
        proposer.author = planner.author
        return loop_mod.iterate(
            planner=proposer, critic=critic or _Critic(), context={},
            measure=lambda h, p: _comparison(), gate=gate,
            commit=lambda h, p, c: "abc1234", hypothesis_rounds=1,
            patch_rounds=patch_rounds,
            record_abandoned=lambda _outcome: None,   # loop.iterate refuses a candidate with no recorder (c17d0d0b7)
            validate_candidate=lambda h, p: integrity.validate_candidate(self.ws, p).to_dict(),
            author_lane=((self.ws, self.base) if author_lane == "default" else author_lane))
