"""Shared patch disposition fixtures."""

from __future__ import annotations

from autokernel.loop import gates, loop

KQUANTS = "ggml/src/ggml-cpu/iqk/iqk_gemm_kquants.cpp"


SYMBOL = "mul_mat_qX_K_q8_2_X4_T"


def _hypothesis(mechanism="akm-q4k-x4-actscale-hoist"):
    return loop.Hypothesis(mechanism_id=mechanism, statement="hoist the scales",
                           falsifier="no effect above the floor",
                           target_surface=KQUANTS, target_symbol=SYMBOL)


class _Planner:
    def __init__(self, hypotheses):
        self.hypotheses = list(hypotheses)
        self.proposals = 0

    def propose(self, context):
        self.proposals += 1
        return self.hypotheses[min(self.proposals, len(self.hypotheses)) - 1]

    def author(self, hypothesis, context):
        return (KQUANTS,)


class _Critic:
    def __init__(self, hypothesis_verdicts=(), patch_verdicts=()):
        self.hypothesis_verdicts = list(hypothesis_verdicts)
        self.patch_verdicts = list(patch_verdicts)

    def review_hypothesis(self, hypothesis, context):
        return self.hypothesis_verdicts.pop(0) if self.hypothesis_verdicts \
            else loop.Review(True)

    def review_patch(self, hypothesis, paths, context):
        return self.patch_verdicts.pop(0) if self.patch_verdicts else loop.Review(True)


REFUSAL = "CPU IQK Q4_K/Q5_K dot route refused before build: hunk outside"


def _refusing_gate(hypothesis, paths):
    return False, [gates.Verdict("op_scope", False, REFUSAL)]
