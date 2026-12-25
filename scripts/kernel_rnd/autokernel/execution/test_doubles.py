"""Execution test doubles, kept out of the production modules (LOOP-91 C4-12).

`t0_provider.RecordedProcessRunner` and `microbench.RecordedSpawner` are
re-exported from their original modules (same object identity). The providers
are imported lazily inside methods to avoid a circular import.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from .microbench import SpawnResult
    from .t0_provider import CompletedProcess

__all__ = ["RecordedProcessRunner", "RecordedSpawner"]


def _t0():
    from . import t0_provider
    return t0_provider


def _mb():
    from . import microbench
    return microbench



class RecordedProcessRunner:
    """Replays captures recorded from real runs. RAISES on an argv it has never seen.

    Two uses, one shape. Invariant 11 makes *"deterministic replay before
    regeneration"* the normal path for re-scoring saved material, and the tests
    drive the whole provider from real recorded tool output without a host.

    It never synthesises. An unmatched argv is `CaptureUnavailable`, because a
    blank `CompletedProcess` reads to every parser here as "the tool ran and
    found nothing", which is a fabricated measurement.
    """

    def __init__(self, captures: Sequence["CompletedProcess"]) -> None:
        self._by_key: dict = {}
        self._calls: list = []
        for capture in captures:
            if not isinstance(capture, _t0().CompletedProcess):
                raise TypeError("captures must be CompletedProcess instances")
            self._by_key.setdefault(self._key(capture.argv), []).append(capture)

    @staticmethod
    def _key(argv: Sequence[str]) -> tuple:
        return tuple(str(token) for token in argv)

    @property
    def calls(self) -> tuple:
        """Every argv this runner was asked for, in order. The argv assertion seam."""
        return tuple(self._calls)

    def run(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: str,
            timeout_s: float) -> "CompletedProcess":
        key = self._key(argv)
        self._calls.append((key, tuple(sorted((str(k), str(v)) for k, v in env.items()))))
        queue = self._by_key.get(key)
        if not queue:
            raise _t0().CaptureUnavailable(
                f"no recorded capture for argv {list(key)}. This runner replays real "
                f"captures and never synthesises one: an empty stdout reads to every parser "
                f"as 'the tool ran and found nothing'. Recorded argvs are "
                f"{[list(k) for k in sorted(self._by_key)]}")
        return queue.pop(0) if len(queue) > 1 else queue[0]


class RecordedSpawner:
    """Replays recorded tool output instead of launching anything.

    Ships in the module rather than in the test file on purpose: it is how the
    whole pipeline — argv, env, pairing, parsing, reduction — is exercised on a
    contended host, and how the operator dry-runs a campaign before spending an
    hour of a claim on it.

    `responses` is keyed by `(arm, invocation_index)` or by `arm` alone. Every
    call records the argv and env it was handed, so a test can assert on what
    WOULD have been executed.
    """

    spawner_id = "recorded/v1"

    def __init__(self, responses: Mapping, *, default: Optional["SpawnResult"] = None) -> None:
        self._responses = dict(responses)
        self._default = default
        self.calls: list = []

    def run(self, argv: Sequence[str], env: Mapping, *, timeout_s: float,
            cwd: Optional[str] = None) -> "SpawnResult":
        mb = _mb()
        ARM_ANCHOR, ARM_CANDIDATE, SpawnFailure = mb.ARM_ANCHOR, mb.ARM_CANDIDATE, mb.SpawnFailure
        argv = tuple(str(t) for t in argv)
        index = len(self.calls)
        arm = ARM_ANCHOR if self._looks_like(argv, ARM_ANCHOR) else ARM_CANDIDATE
        self.calls.append({"argv": argv, "env": dict(env), "timeout_s": timeout_s,
                           "cwd": cwd, "index": index, "arm": arm})
        for key in ((arm, index), index, arm):
            if key in self._responses:
                return self._materialise(self._responses[key], argv)
        if self._default is not None:
            return self._materialise(self._default, argv)
        raise SpawnFailure(f"RecordedSpawner has no recorded response for {key!r} "
                           f"(call {index}, arm {arm})")

    @staticmethod
    def _looks_like(argv: Sequence[str], arm: str) -> bool:
        return any(f"/{arm}/" in token or token.endswith(f"/{arm}") for token in argv)

    @staticmethod
    def _materialise(response: Any, argv: Sequence[str]) -> "SpawnResult":
        SpawnResult = _mb().SpawnResult
        if isinstance(response, SpawnResult):
            return response
        if isinstance(response, str):
            return SpawnResult(argv=tuple(argv), returncode=0, stdout=response,
                               stderr_tail="", pid=None, duration_s=0.0)
        raise TypeError(f"recorded response must be a SpawnResult or stdout string, "
                        f"got {type(response).__name__}")
