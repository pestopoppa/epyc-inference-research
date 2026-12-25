"""Shared fixtures for pipeline tests."""

from __future__ import annotations

import threading
from pathlib import Path

from ..loop import bench, gates, loop, pipeline


def _sha(n: int) -> str:
    """A 40-char fake commit whose first 12 characters are unique to `n`.

    `Superseded` truncates both shas to 12, so ids that differ only after character 12
    would let the reason name two heads that read identically -- the message would be
    technically correct and operationally useless.
    """
    return f"{n:x}a{n:x}b{n:x}c".ljust(40, "d")[:40]


def _hypothesis(mechanism: str = "akm-q5-bit-deposit") -> loop.Hypothesis:
    return loop.Hypothesis(
        mechanism_id=mechanism, statement="bit-deposit the qh scatter",
        falsifier="no VGPR reduction below 64",
        target_surface="ggml/src/ggml-cuda/vecdotq.cuh",
        target_symbol="vec_dot_q5_0_q8_1_impl")


def _comparison(effect: float = 0.05, *, floor: float = 1.0) -> bench.Comparison:
    return bench.Comparison(
        surface="tg128", anchor_samples=[100.0],
        candidate_samples=[100.0 * (1 + effect)], effect=effect,
        estimator="median_over_median", pairs=5, noise_floor_pct=floor,
        residency={"invocations": 10, "resident": 10})


def _workers(count: int) -> list[pipeline.Worker]:
    return [pipeline.Worker(f"lane{index}",
                            Path(f"/nonexistent/ak-lane{index}"),
                            Path(f"/nonexistent/build-lane{index}"))
            for index in range(count)]


class _Champion:
    """The one piece of shared mutable state, faked: a ref that lanes advance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._n = 0
        self.advances = 0

    def head(self) -> str:
        with self._lock:
            return _sha(self._n)

    def advance(self) -> str:
        with self._lock:
            self._n += 1
            self.advances += 1
            return _sha(self._n)


class _Planner:
    def __init__(self, hypothesis: loop.Hypothesis | None = None) -> None:
        self.hypothesis = hypothesis or _hypothesis()

    def propose(self, context):
        return self.hypothesis

    def author(self, hypothesis, context):
        return ("ggml/src/ggml-cuda/vecdotq.cuh",)


class _Critic:
    def review_hypothesis(self, hypothesis, context):
        return loop.Review(True)

    def review_patch(self, hypothesis, paths, context):
        return loop.Review(True)


def _control_disposition(_worker, _candidate):
    # CONTROL_ONLY: these concurrency doubles produce no filesystem artifacts.
    pass


def _drive(*, workers, iterations, champion=None, planner=None, critic=None,
           gate=None, measure=None, commit=None, reset=None, record=None,
           on_step=None, tail=None):
    """Run the pool with harmless defaults. Every argument is an injection point."""
    champion = champion or _Champion()
    shared_planner = planner or _Planner()
    shared_critic = critic or _Critic()

    def default_gate(worker):
        return lambda hypothesis, paths: (True, [gates.Verdict("compile", True)])

    def default_measure(worker):
        return lambda hypothesis, paths: _comparison(0.02, floor=3.452)

    def default_commit(worker, hypothesis, paths, comparison):
        return champion.advance()

    def default_reset(worker):
        return champion.head()

    outcomes = pipeline.run_pool(
        workers=workers,
        make_planner=lambda worker: shared_planner,
        make_critic=lambda worker: shared_critic,
        build_context=dict,
        make_gate=gate or default_gate,
        make_measure=measure or default_measure,
        commit=commit or default_commit,
        champion_head=champion.head,
        reset_to_champion=reset or default_reset,
        record=record or (lambda outcome: None),
        record_abandoned=_control_disposition,
        iterations=iterations,
        on_step=on_step,
        tail=tail)
    return outcomes, champion
