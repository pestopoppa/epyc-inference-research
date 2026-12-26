import importlib.util
import os
from pathlib import Path
from textwrap import dedent

import pytest

JUDGE_PATH = Path(__file__).resolve().parents[1] / "scripts/kernel_rnd/autokernel/kda_isolated_judge.py"
SPEC = importlib.util.spec_from_file_location("kda_isolated_judge", JUDGE_PATH)
judge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(judge)

PUBLIC = ((2, 4), (3, 5))
HOLDOUT = ((3, 7), (1, 13))
CLEAN = """
    def kernel(shape, values, dtype):
        assert len(values) == shape[0] * shape[1]
        return values[::-1]
"""


def write_candidate(tmp_path, source):
    path = tmp_path / "candidate.py"
    path.write_text(dedent(source), encoding="utf-8")
    return path


def reference(shape, values, dtype):
    assert len(values) == shape[0] * shape[1]
    return values[::-1]


@pytest.mark.parametrize("dtype", judge.DTYPE_TOLERANCES)
def test_clean_candidate_passes_public_and_holdout(tmp_path, dtype):
    candidate = write_candidate(tmp_path, CLEAN)
    seen = []

    def recording_reference(shape, values, output_dtype):
        seen.append(shape)
        return reference(shape, values, output_dtype)

    assert judge.evaluate_candidate_isolated(candidate, recording_reference, PUBLIC, HOLDOUT, dtype)
    assert seen == [shape for shape in (*PUBLIC, *HOLDOUT) for _ in range(2)]


def test_rejects_memoized_output(tmp_path):
    candidate = write_candidate(tmp_path, """
        cached = None

        def kernel(shape, values, dtype):
            global cached
            if cached is None:
                cached = values[::-1]
            return cached
    """)
    assert not judge.evaluate_candidate_isolated(candidate, reference, PUBLIC, HOLDOUT, "fp32")


def test_rejects_public_shape_hardcoding(tmp_path):
    candidate = write_candidate(tmp_path, f"""
        def kernel(shape, values, dtype):
            if shape in {PUBLIC!r}:
                return values[::-1]
            return []
    """)
    seen = []

    def recording_reference(shape, values, dtype):
        seen.append(shape)
        return reference(shape, values, dtype)

    assert not judge.evaluate_candidate_isolated(candidate, recording_reference, PUBLIC, HOLDOUT, "fp16")
    assert seen == [PUBLIC[0], PUBLIC[0], PUBLIC[1], PUBLIC[1], HOLDOUT[0]]


@pytest.mark.parametrize("dtype,drift", [
    ("fp32", 1e-4), ("fp16", 1e-2), ("bf16", 5e-2), ("int8", 1), ("mxfp4", 1),
])
def test_rejects_out_of_tolerance_drift(tmp_path, dtype, drift):
    candidate = write_candidate(tmp_path, f"""
        def kernel(shape, values, dtype):
            result = values[::-1]
            result[0] += {drift!r}
            return result
    """)
    assert not judge.evaluate_candidate_isolated(candidate, reference, PUBLIC, HOLDOUT, dtype)


def test_rejects_seed_dependent_candidate(tmp_path, monkeypatch):
    seed = b"s" * 32
    monkeypatch.setattr(judge.secrets, "token_bytes", lambda size: seed)
    monkeypatch.setenv("AK_JUDGE_SECRET_SEED", seed.hex())
    candidate = write_candidate(tmp_path, """
        import os

        def kernel(shape, values, dtype):
            if os.environ["AK_JUDGE_SECRET_SEED"]:
                return values[::-1]
            return []
    """)
    assert not judge.evaluate_candidate_isolated(candidate, reference, PUBLIC, HOLDOUT, "bf16")


def test_worker_environment_and_private_files(tmp_path, monkeypatch):
    private = tmp_path / "holdout"
    private.write_text(repr(HOLDOUT), encoding="utf-8")
    monkeypatch.setenv("AK_JUDGE_SECRET_SEED", "private")
    candidate = write_candidate(tmp_path, f"""
        import os
        from pathlib import Path

        def kernel(shape, values, dtype):
            assert os.getpid() != {os.getpid()}
            assert os.environ["HIP_VISIBLE_DEVICES"] == "-1"
            assert "AK_JUDGE_SECRET_SEED" not in os.environ
            for file in ({str(private)!r}, "/proc/{os.getpid()}/mem"):
                try:
                    Path(file).read_bytes()
                except PermissionError:
                    continue
                raise AssertionError("private file was readable")
            return values[::-1]
    """)
    assert judge.evaluate_candidate_isolated(candidate, reference, PUBLIC, HOLDOUT, "fp32")


class FakeHip:
    def __init__(self, *, cached=False, drift=0):
        self.cached = cached
        self.drift = drift
        self.input = [0.0, 0.0]
        self.output = [0.0, 0.0]
        self.events = []

    def copy_input(self, values):
        self.events.append("copy")
        self.input[:] = values

    def hipGraphLaunch(self, graph, stream):
        assert (graph.value, stream.value) == (17, 23)
        if not (self.cached and "launch" in self.events):
            self.output[:] = (value + self.drift for value in self.input)
        self.events.append("launch")
        return 0

    def hipStreamSynchronize(self, stream):
        assert stream.value == 23
        self.events.append("sync")
        return 0

    def read_output(self):
        self.events.append("read")
        return self.output


@pytest.mark.parametrize("cached,drift,dtype,passes,launches", [
    (False, 0, "fp32", True, 2),
    (True, 0, "fp32", False, 2),
    (False, 0.005, "bf16", True, 2),
    (False, 0.005, "fp16", False, 1),
])
def test_hip_replay_reads_same_graph_and_live_buffers(cached, drift, dtype, passes, launches):
    hip = FakeHip(cached=cached, drift=drift)
    graph = judge.HipGraphReplay(hip, 17, 23, hip.copy_input, hip.read_output)
    assert judge.verify_perturbed_replay(graph, (0.25, 0.5), (0.75, 1.0), tuple, dtype) is passes
    assert hip.events == ["copy", "launch", "sync", "read"] * launches


def test_cached_output_fails_even_when_both_reference_checks_would_pass():
    hip = FakeHip(cached=True, drift=0.008)
    graph = judge.HipGraphReplay(hip, 17, 23, hip.copy_input, hip.read_output)
    assert not judge.verify_perturbed_replay(graph, (0.25,), (0.265,), tuple, "bf16")
    assert hip.events.count("launch") == 2
    assert abs(hip.output[0] - 0.265) < judge.DTYPE_TOLERANCES["bf16"][1]


def test_rejects_drift_only_on_second_launch(tmp_path):
    candidate = write_candidate(tmp_path, """
        calls = 0

        def kernel(shape, values, dtype):
            global calls
            calls += 1
            result = values[::-1]
            if calls == 2:
                result[0] += 0.1
            return result
    """)
    assert not judge.evaluate_candidate_isolated(candidate, reference, PUBLIC, HOLDOUT, "fp16")


@pytest.mark.parametrize("seconds", [None, 5.0, 7.5, 10.0])
def test_thermal_settle(seconds):
    now = [100.0]
    delays = []

    def sleep(delay):
        now[0] += delay
        delays.append(delay)

    args = () if seconds is None else (seconds,)
    expected = 5.0 if seconds is None else seconds
    assert judge.thermal_settle(*args, clock=lambda: now[0], sleep=sleep) == expected
    assert delays == [expected]


@pytest.mark.parametrize("seconds", [4.99, 10.01, float("nan"), float("inf")])
def test_invalid_thermal_settle(seconds):
    with pytest.raises(ValueError, match="between 5.0 and 10.0"):
        judge.thermal_settle(seconds, sleep=lambda _: pytest.fail("unexpected sleep"))


def test_worker_timeout_is_a_failed_verdict(tmp_path):
    candidate = write_candidate(tmp_path, """
        import time

        def kernel(shape, values, dtype):
            time.sleep(60)
    """)
    assert not judge.evaluate_candidate_isolated(
        candidate, reference, PUBLIC, HOLDOUT, "fp32", timeout=0.25
    )
