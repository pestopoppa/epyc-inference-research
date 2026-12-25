"""Shared fixtures for loop tests."""

from __future__ import annotations

from pathlib import Path

from ..loop import bench, gates, loop, pipeline


def drive_single_lane(*, planner, critic, measure, gate, commit, iterations,
                      build_context=dict, record=None):
    """Drive `pipeline.run_pool` — THE production path — as a one-lane pool.

    This replaced the deleted `loop.run` test seam (R21-7): the properties these
    suites pin (fault containment, abort propagation, budget draw) belong to the
    path production actually runs, so the driver is the pool at `--workers 1` —
    which is exactly what `run.py --workers 1` builds — not a private sequential
    loop kept alive for the fakes. The champion head is pinned, so the staleness
    check never fires and one lane runs strictly in order.
    """
    worker = pipeline.Worker("lane0", Path("/w/lane0"), Path("/b/lane0"))
    return pipeline.run_pool(
        workers=[worker], make_planner=lambda w: planner,
        make_critic=lambda w: critic, build_context=build_context,
        make_gate=lambda w: gate, make_measure=lambda w: measure,
        commit=lambda w, h, p, c: commit(h, p, c),
        champion_head=lambda: "c0", reset_to_champion=lambda w: "c0",
        record=record or (lambda outcome: None), iterations=iterations)


def _hypothesis(mechanism="akm-q5-bit-deposit"):
    return loop.Hypothesis(
        mechanism_id=mechanism, statement="bit-deposit the qh scatter",
        falsifier="no VGPR reduction below 64",
        target_surface="ggml/src/ggml-cuda/vecdotq.cuh",
        target_symbol="vec_dot_q5_0_q8_1_impl")


def _comparison(effect, *, floor=1.0):
    return bench.Comparison(
        surface="tg128", anchor_samples=[100.0], candidate_samples=[100.0 * (1 + effect)],
        effect=effect, estimator="median_over_median", pairs=5,
        noise_floor_pct=floor, residency={"invocations": 10, "resident": 10})


class _Planner:
    """Records what it was told, so a lost reason is visible."""

    def __init__(self, hypotheses=None):
        self.hypotheses = list(hypotheses or [_hypothesis()])
        self.seen_hypothesis_rejections = []
        self.seen_patch_rejections = []
        self.proposals = 0
        self.authorings = 0

    def propose(self, context):
        self.seen_hypothesis_rejections.append(
            list(context.get("prior_hypothesis_rejections") or []))
        self.proposals += 1
        index = min(self.proposals - 1, len(self.hypotheses) - 1)
        return self.hypotheses[index]

    def author(self, hypothesis, context):
        self.seen_patch_rejections.append(
            list(context.get("prior_patch_rejections") or []))
        self.authorings += 1
        return ("ggml/src/ggml-cuda/vecdotq.cuh",)


class _Critic:
    def __init__(self, hypothesis_verdicts, patch_verdicts):
        self.hypothesis_verdicts = list(hypothesis_verdicts)
        self.patch_verdicts = list(patch_verdicts)

    def review_hypothesis(self, hypothesis, context):
        return (self.hypothesis_verdicts.pop(0) if self.hypothesis_verdicts
                else loop.Review(True))

    def review_patch(self, hypothesis, paths, context):
        return (self.patch_verdicts.pop(0) if self.patch_verdicts
                else loop.Review(True))


def _run(planner, critic, *, effect=0.05, gate_ok=True, floor=1.0):
    committed = {}

    def measure(hypothesis, paths):
        return _comparison(effect, floor=floor)

    def gate(hypothesis, paths):
        if gate_ok:
            return True, [gates.Verdict("compile", True)]
        return False, [gates.Verdict("compile", False, "build failed: undefined symbol")]

    def commit(hypothesis, paths, comparison):
        committed["head"] = "abc1234"
        return "abc1234"

    # CONTROL_ONLY: injected actors do not create filesystem artifacts.
    outcome = loop.iterate(planner=planner, critic=critic, context={},
                           measure=measure, gate=gate, commit=commit,
                           record_abandoned=lambda candidate: None)
    return outcome, committed
