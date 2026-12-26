"""KDA-style correctness gate with a CPU worker and a captured-graph replay contract.

Keep the reference, holdout manifest and seed in the trusted parent. A fresh worker
sees one concrete workload and its inputs over IPC. The CPU worker applies the
AutoKernel read allowlist and syscall filter before loading the submission.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import runpy
import secrets
import signal
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

Scalar = int | float
Shape = tuple[int, ...]
Reference = Callable[[Shape, Sequence[Scalar], str], Sequence[Scalar]]

# (rtol, atol). Quantized outputs are exact int8 values or unpacked MXFP4 nibbles.
DTYPE_TOLERANCES = {
    "fp32": (1e-5, 1e-6),
    "fp16": (2e-3, 2e-3),
    "bf16": (1e-2, 1e-2),
    "int8": (0.0, 0.0),
    "mxfp4": (0.0, 0.0),
}
_CODE_BOUNDS = {"int8": (-128, 127), "mxfp4": (0, 15)}
_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class ReplayGraph(Protocol):
    """Trusted adapter for a single already-captured executable graph."""

    def overwrite_input(self, values: Sequence[Scalar]) -> None:
        """Copy values into the captured input allocation, ordered before launch."""

    def replay(self) -> Sequence[Scalar]:
        """Launch the same graph, synchronize, and read the full output allocation."""


class HipGraphReplay:
    """Replay a judge-owned hipGraphExec_t via a caller-provided HIP runtime.

    The copy callbacks own dtype and layout. The input copy must complete before
    launch or enqueue on this same stream. The caller owns all HIP resources.
    """

    def __init__(
        self, runtime: ctypes.CDLL, graph_exec: int, stream: int,
        write_input: Callable[[Sequence[Scalar]], None],
        read_output: Callable[[], Sequence[Scalar]],
    ):
        self._runtime = runtime
        self._graph_exec = ctypes.c_void_p(graph_exec)
        self._stream = ctypes.c_void_p(stream)
        self.overwrite_input = write_input
        self._read_output = read_output

    def replay(self) -> Sequence[Scalar]:
        if self._runtime.hipGraphLaunch(self._graph_exec, self._stream) != 0:
            raise RuntimeError("hipGraphLaunch failed")
        if self._runtime.hipStreamSynchronize(self._stream) != 0:
            raise RuntimeError("hipStreamSynchronize failed")
        return self._read_output()


def thermal_settle(
    seconds: float = 5.0,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Wait before an MI210 trial and return elapsed seconds for the caller's receipt."""
    if not 5.0 <= seconds <= 10.0:
        raise ValueError("MI210 settle delay must be between 5.0 and 10.0 seconds")
    start = clock()
    sleep(seconds)
    return clock() - start


def _matches(
    actual: Sequence[Scalar], expected: Sequence[Scalar], dtype: str
) -> bool:
    if len(actual) != len(expected) or not actual:
        return False
    if dtype in _CODE_BOUNDS:
        low, high = _CODE_BOUNDS[dtype]
        return all(
            type(got) is int and type(want) is int and low <= got == want <= high
            for got, want in zip(actual, expected)
        )
    rtol, atol = DTYPE_TOLERANCES[dtype]
    return all(
        type(got) in (float, int)
        and type(want) in (float, int)
        and math.isfinite(got)
        and math.isfinite(want)
        and abs(got - want) <= atol + rtol * abs(want)
        for got, want in zip(actual, expected)
    )


def verify_perturbed_replay(
    graph: ReplayGraph,
    base_input: Sequence[Scalar],
    perturbed_input: Sequence[Scalar],
    reference: Callable[[Sequence[Scalar]], Sequence[Scalar]],
    dtype: str,
) -> bool:
    """Check X and X+delta using the same graph and input/output allocations.

    Provide a perturbation that changes the reference output beyond tolerance.
    The second launch is skipped if the base replay fails its reference check.
    """
    if dtype not in DTYPE_TOLERANCES:
        raise ValueError("unsupported judge dtype")
    base, perturbed = tuple(base_input), tuple(perturbed_input)
    if not base or len(base) != len(perturbed) or base == perturbed:
        return False

    expected_base = tuple(reference(base))
    graph.overwrite_input(base)
    before = tuple(graph.replay())
    if not _matches(before, expected_base, dtype):
        return False

    expected_perturbed = tuple(reference(perturbed))
    if _matches(expected_base, expected_perturbed, dtype):
        return False
    graph.overwrite_input(perturbed)
    after = tuple(graph.replay())
    return after != before and _matches(after, expected_perturbed, dtype)


def _inputs(shape: Shape, dtype: str) -> tuple[tuple[Scalar, ...], tuple[Scalar, ...]]:
    # Domain separate each workload with a fresh seed. Only the derived values
    # cross IPC, and the second half of the stream drives the perturbation.
    count = math.prod(shape)
    raw = hashlib.shake_256(secrets.token_bytes(32)).digest(2 * count)
    values, delta = raw[:count], raw[count:]
    if dtype == "int8":
        base = tuple((value % 64) - 32 for value in values)
        return base, tuple(value + 1 + step % 8 for value, step in zip(base, delta))
    if dtype == "mxfp4":
        base = tuple(value % 16 for value in values)
        return base, tuple((value + 1 + step % 15) % 16 for value, step in zip(base, delta))
    base = tuple((value - 128) / 128 for value in values)
    return base, tuple(value + (32 + step % 64) / 128 for value, step in zip(base, delta))


def _encode(payload: object) -> bytes:
    data = json.dumps(payload, allow_nan=False).encode("ascii")
    if len(data) > _MAX_MESSAGE_BYTES:
        raise ValueError("judge message too large")
    return len(data).to_bytes(4, "big") + data


def _receive(channel: socket.socket, timeout: float | None = None) -> object:
    deadline = None if timeout is None else time.monotonic() + timeout

    def read_exact(size: int) -> bytearray:
        data = bytearray()
        while len(data) < size:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("judge worker timed out")
                channel.settimeout(remaining)
            chunk = channel.recv(size - len(data))
            if not chunk:
                raise EOFError("judge worker closed its channel")
            data.extend(chunk)
        return data

    size = int.from_bytes(read_exact(4), "big")
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError("judge message too large")
    return json.loads(read_exact(size))


class _WorkerReplay:
    """CPU stand-in for a graph, with both launches in the same worker."""

    def __init__(self, channel: socket.socket, shape: Shape, dtype: str, timeout: float):
        self.channel = channel
        self.shape = shape
        self.dtype = dtype
        self.timeout = timeout
        self.values: Sequence[Scalar] = ()

    def overwrite_input(self, values: Sequence[Scalar]) -> None:
        self.values = values

    def replay(self) -> Sequence[Scalar]:
        self.channel.settimeout(self.timeout)
        self.channel.sendall(_encode([self.shape, self.dtype, self.values]))
        result = _receive(self.channel, self.timeout)
        if not isinstance(result, list):
            raise ValueError("judge worker reply must be a flat list")
        return result


@contextmanager
def _worker(candidate: Path) -> Iterator[socket.socket]:
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryDirectory(prefix="ak-kda-") as scratch:
        process = subprocess.Popen(
            [sys.executable, "-IB", str(Path(__file__).resolve()), str(child.fileno()),
             str(candidate)],
            cwd=scratch,
            env={"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
                 "CUDA_VISIBLE_DEVICES": "-1"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(child.fileno(),),
            start_new_session=True,
        )
        child.close()
        try:
            yield parent
        finally:
            # Also clean up descendants in the worker's process group on failure.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def evaluate_candidate_isolated(
    candidate: str | Path,
    reference: Reference,
    public_shapes: Sequence[Shape],
    holdout_shapes: Sequence[Shape],
    dtype: str,
    *,
    timeout: float = 5.0,
) -> bool:
    """Return one verdict for a Python file exporting kernel(shape, values, dtype).

    Each shape gets a fresh subprocess with two ordered calls on one input list.
    The flat output uses Python scalars. The dtype describes both the generated
    inputs and compared outputs. Use the graph verifier with a trusted HIP
    adapter for native device replay.
    """
    if dtype not in DTYPE_TOLERANCES:
        raise ValueError("unsupported judge dtype")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("worker timeout must be finite and positive")
    public = tuple(map(tuple, public_shapes))
    holdout = tuple(map(tuple, holdout_shapes))
    if (
        not public
        or not holdout
        or set(public).intersection(holdout)
        or any(not shape or any(type(dim) is not int or dim <= 0 for dim in shape)
               for shape in (*public, *holdout))
    ):
        raise ValueError("public and holdout shapes must be positive, nonempty and disjoint")

    candidate = Path(candidate).resolve()
    for shape in (*public, *holdout):
        base, perturbed = _inputs(shape, dtype)

        def expected(values: Sequence[Scalar]) -> Sequence[Scalar]:
            return reference(shape, values, dtype)

        try:
            with _worker(candidate) as channel:
                graph = _WorkerReplay(channel, shape, dtype, timeout)
                if not verify_perturbed_replay(graph, base, perturbed, expected, dtype):
                    return False
        except (OSError, EOFError, ValueError, OverflowError, RecursionError):
            return False
    return True


def _worker_main(fd: int, candidate: str) -> None:
    # -I excludes project paths. Load the trusted sibling before opening the
    # submission, then remove the extra import path.
    sys.path.insert(0, str(Path(__file__).resolve().with_name("execution")))
    from sandbox import install_landlock, install_seccomp

    sys.path.pop(0)
    runtime_paths = {
        sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")
    }
    install_landlock(
        os.getcwd(),
        restrict_reads=True,
        readable_roots=tuple(path for path in runtime_paths if Path(path).is_dir()),
        readable_files=(candidate,),
    )
    install_seccomp()

    # Write through the inherited descriptor. The sandbox blocks sendto and
    # sendmsg, which prohibit the worker from using this channel to pass FDs.
    with socket.socket(fileno=fd) as channel, os.fdopen(os.dup(fd), "wb") as replies:
        kernel = runpy.run_path(candidate)["kernel"]
        input_buffer: list[Scalar] = []
        for _ in range(2):
            shape, dtype, values = _receive(channel)
            input_buffer[:] = values
            replies.write(_encode(list(kernel(tuple(shape), input_buffer, dtype))))
            replies.flush()


if __name__ == "__main__":
    _worker_main(int(sys.argv[1]), sys.argv[2])
