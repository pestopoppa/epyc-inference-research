"""Ordered A-B-A replay over injectable CPU-only capture fixtures."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum


class Mode(StrEnum):
    COLD = "cold"
    RESIDENT = "resident"
    BATCH = "batch"


@dataclass(frozen=True)
class DeviceBaseline:
    device_id: str
    backend: str
    memory_bytes: int
    seed: int

    def __post_init__(self):
        if not self.device_id or not self.backend or self.memory_bytes <= 0:
            raise ValueError("device identity, backend and positive memory are required")


@dataclass(frozen=True)
class Job:
    label: str
    shape: tuple[int, ...]
    capture_bytes: int
    workspace_bytes: int
    seed: int | None = None

    def __post_init__(self):
        if not self.shape or any(size <= 0 for size in self.shape):
            raise ValueError("job shape must have positive dimensions")
        if self.capture_bytes <= 0 or self.workspace_bytes < 0:
            raise ValueError("invalid job memory requirement")


class JobFailed(RuntimeError):
    """Expected execution failure in a fixture."""


@dataclass(frozen=True)
class JobResult:
    label: str
    seed: int
    captured: bool
    output: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class Replay:
    baseline: DeviceBaseline
    mode: Mode
    results: tuple[JobResult, ...]

    @property
    def a_matches(self) -> bool:
        first, _, last = self.results
        return first.error is None and last.error is None and first.output == last.output


Fixture = Callable[[DeviceBaseline, Mode, Job, int, bool], str]


def replay_aba(
    baseline: DeviceBaseline,
    jobs: tuple[Job, Job, Job],
    execute: Fixture,
    *,
    run_seed: int | None = None,
    mode_seeds: Mapping[Mode, int] | None = None,
) -> tuple[Replay, ...]:
    """Use job > mode > run > device seed precedence, including explicit zero.

    Each mode starts empty. Cold always captures. Resident and batch reuse one
    compatible capture within the sequence. A failed job poisons its capture.
    """
    first, middle, last = jobs
    if first != last or first.label != "A" or middle.label != "B":
        raise ValueError("expected ordered A-B-A with identical A jobs")
    replays = []
    for mode in Mode:
        default_seed = baseline.seed if run_seed is None else run_seed
        if mode_seeds is not None:
            default_seed = mode_seeds.get(mode, default_seed)
        capture_key = None
        results = []
        for job in jobs:
            seed = default_seed if job.seed is None else job.seed
            key = (job.shape, job.capture_bytes)
            capture = mode is Mode.COLD or capture_key != key
            if job.capture_bytes + job.workspace_bytes > baseline.memory_bytes:
                results.append(JobResult(job.label, seed, False, error="memory_limit"))
                # Admission failed before touching the previous capture.
                continue
            try:
                output = execute(baseline, mode, job, seed, capture)
            except JobFailed as error:
                capture_key = None
                results.append(JobResult(job.label, seed, capture, error=str(error)))
            else:
                capture_key = key
                results.append(JobResult(job.label, seed, capture, output=output))
        replays.append(Replay(baseline, mode, tuple(results)))
    return tuple(replays)
