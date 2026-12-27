"""Offline Q/K RMSNorm and 128-token speculative verification fixtures."""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass

import numpy as np

BATCHES = (1, 2, 4, 8, 16)
EPS = np.float32(1e-6)
TOKENS = 128
SERVER = "/mnt/raid0/llm/kernels/production/cpu/llama-server"
COOL_CPUS = frozenset(range(48, 96))


@dataclass(frozen=True)
class Shape:
    family: str
    q_heads: int
    k_heads: int
    width: int


# Representative head layouts, including narrow indexer and wide Q/K panels.
SHAPES = (
    Shape("Qwen4", 32, 8, 256),
    Shape("Qwen3.8", 32, 8, 128),
    Shape("DS41F", 64, 1, 64),
)


def activations(shape, kind, seed):
    """Return a stable token/head/channel bank and shared learned weights."""
    heads = {"Q": shape.q_heads, "K": shape.k_heads}[kind]
    rng = np.random.default_rng(seed * 2 + (kind == "K"))
    rows = rng.standard_normal((max(BATCHES), heads, shape.width), dtype=np.float32)
    rows *= np.exp2(rng.integers(-9, 4, shape.width)).astype(np.float32)
    weights = rng.uniform(0.75, 1.25, shape.width).astype(np.float32)
    return rows, weights


def rms_norm(rows, weights, *, perturb_reduction_order=False):
    """Model the ggml ZMM row path with explicit rounding and reduction order."""
    squares = np.square(rows, dtype=np.float32).astype(np.float64)
    if perturb_reduction_order:
        total = np.zeros(rows.shape[:-1], dtype=np.float64)
        for column in np.moveaxis(squares, -1, 0):
            total += column
    else:
        width = rows.shape[-1]
        blocks, remainder = divmod(width, 32)
        lanes = np.zeros((*rows.shape[:-1], 4, 8), dtype=np.float64)
        for start in range(0, blocks * 32, 32):
            lanes += squares[..., start:start + 32].reshape(lanes.shape)
        start = blocks * 32
        for offset in range(0, remainder // 8 * 8, 8):
            lanes[..., 0, :] += squares[..., start + offset:start + offset + 8]
        pair = (lanes[..., 0, :] + lanes[..., 1, :]) + (
            lanes[..., 2, :] + lanes[..., 3, :]
        )
        halves = pair[..., 4:] + pair[..., :4]
        quarters = halves[..., 2:] + halves[..., :2]
        total = quarters[..., 0] + quarters[..., 1]
        for column in np.moveaxis(squares[..., width - remainder % 8:], -1, 0):
            total += column
    mean = (total / rows.shape[-1]).astype(np.float32)
    scale = np.float32(1) / np.sqrt(mean + EPS)
    return (rows * scale[..., None]) * weights


def subprocess_norm(command, rows, weights):
    """Driver args are B, heads, width, epsilon; stdin is little-endian f32
    weights then rows, stdout is the equally shaped little-endian f32 result.
    The driver inherits the prep CPU mask and HIP visibility setting.
    """
    if os.sched_getaffinity(0) != {28, 29} or os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("CPU driver requires CPUs 28–29 and HIP_VISIBLE_DEVICES=-1")
    payload = weights.astype("<f4").tobytes() + rows.astype("<f4").tobytes()
    result = subprocess.run(
        [*command, *map(str, rows.shape), f"{EPS:.6f}"],
        input=payload, stdout=subprocess.PIPE, check=True, timeout=30,
    )
    if len(result.stdout) != rows.nbytes:
        raise ValueError("CPU driver returned the wrong number of bytes")
    return np.frombuffer(result.stdout, dtype="<f4").reshape(rows.shape)


def assert_bitwise(expected, actual, context):
    if expected.shape != actual.shape:
        raise AssertionError(f"{context}: incompatible float32 output")
    if expected.dtype != np.float32 or actual.dtype != np.float32:
        raise AssertionError(f"{context}: incompatible float32 output")
    left, right = expected.view(np.uint32), actual.view(np.uint32)
    if np.array_equal(left, right):
        return
    index = tuple(int(i) for i in np.argwhere(left != right)[0])

    def ordered(bits):
        value = int(bits)
        return (~value & 0xFFFFFFFF) if value & 0x80000000 else value | 0x80000000

    ulp = abs(ordered(left[index]) - ordered(right[index]))
    max_abs = np.max(np.abs(expected.astype(np.float64) - actual))
    raise AssertionError(
        f"{context}: index={index}, bits={left[index]:08x}/{right[index]:08x}, "
        f"ULP={ulp}, max_abs={max_abs:.6e}"
    )


def assert_batch_invariance(rows, weights, normalize=rms_norm, *, perturb_reduction_order=False):
    baseline = np.concatenate([normalize(row[None], weights) for row in rows])
    repeated = np.concatenate([normalize(row[None], weights) for row in rows])
    assert_bitwise(baseline, repeated, "B=1 A/A")
    rng = np.random.default_rng(501)
    for batch in BATCHES:
        for order in (np.arange(len(rows)), rng.permutation(len(rows))):
            for start in range(0, len(rows), batch):
                ids = order[start:start + batch]
                if perturb_reduction_order and batch > 1:
                    actual = rms_norm(rows[ids], weights, perturb_reduction_order=True)
                else:
                    actual = normalize(rows[ids], weights)
                assert_bitwise(baseline[ids], actual, f"B={batch}, token IDs={ids.tolist()}")


def reduction_canary():
    """FP64 grouping can move a mean across a float32 rounding midpoint."""
    rows = np.zeros((16, 1, 64), dtype=np.float32)
    # Large term, exact half-ULP term, and terms too small to add individually.
    scales = np.exp2(np.arange(-7, 9)).astype(np.float32)
    rows[:, 0, 0] = scales
    rows[:, 0, 1:63] = scales[:, None] * np.float32(2**-28)
    rows[:, 0, 63] = scales * np.float32(2**-12)
    return rows, np.ones(64, dtype=np.float32)


@dataclass(frozen=True)
class GreedyFixture:
    transitions: np.ndarray
    prompt_state: int
    draft_seed: int

    @classmethod
    def from_seed(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(rng.integers(0, 257, (TOKENS, 257)), int(rng.integers(257)), seed)


def greedy_tokens(fixture, batch, *, diverge_at=None):
    """Score proposed prefixes together and discard rows after a rejection."""
    if batch not in BATCHES:
        raise ValueError("unsupported verification batch")
    state = fixture.prompt_state
    tokens = []
    rng = np.random.default_rng(fixture.draft_seed)
    while len(tokens) < TOKENS:
        start = len(tokens)
        positions = np.arange(start, min(start + batch, TOKENS))
        proposed = []
        prefix_states = []
        draft_state = state
        for pos in positions:
            prefix_states.append(draft_state)
            guess = int(fixture.transitions[pos, draft_state])
            if batch > 1 and rng.integers(4) == 0:
                guess = (guess + 1) % 257
            proposed.append(guess)
            draft_state = guess
        winners = fixture.transitions[positions, prefix_states]
        for pos, guess, winner in zip(positions, proposed, winners, strict=True):
            state = int(winner)
            if batch > 1 and pos == diverge_at:
                state = (state + 1) % 257
            tokens.append(state)
            if state != guess:
                break
    return tuple(tokens)


def assert_greedy_parity(fixture, *, diverge_at=None):
    baseline = greedy_tokens(fixture, 1)
    if baseline != greedy_tokens(fixture, 1):
        raise AssertionError("B=1 greedy A/A mismatch")
    for batch in (4, 8, 16):
        actual = greedy_tokens(fixture, batch, diverge_at=diverge_at)
        for token, (expected, observed) in enumerate(zip(baseline, actual, strict=True), 1):
            if expected != observed:
                raise AssertionError(
                    f"B={batch}, token={token}: expected {expected}, observed {observed}"
                )


def live_plan(*, dry_run, threads, cpus, model, spec_type, draft_model=None):
    """Build launch manifests only. Static masks describe a future run."""
    if threads != 48 or frozenset(cpus) != COOL_CPUS:
        raise ValueError("REFUSED: live verifier requires Cool-48T on CPUs 48–95")
    if not dry_run:
        raise ValueError("REFUSED: live verifier is available in --dry-run only")
    if spec_type not in {"mtp", "dflash"} or (spec_type == "dflash" and not draft_model):
        raise ValueError("select mtp or supply a draft model for dflash")
    base = [
        "env", "HIP_VISIBLE_DEVICES=-1", "nice", "-n", "19", "taskset", "-c",
        "48-95", SERVER, "--threads", "48", "--threads-batch", "48",
        "--device", "none", "--n-gpu-layers", "0", "--host", "127.0.0.1",
        "--model", model,
    ]
    runs = []
    for batch in (1, 4, 8, 16):
        argv = [*base, "--spec-type", "none"]
        if batch > 1:
            argv = [
                *base, "--spec-type", f"draft-{spec_type}", "--spec-draft-n-max", str(batch - 1),
                "--spec-draft-device", "none", "--spec-draft-ngl", "0",
            ]
            if draft_model:
                argv += ["--model-draft", draft_model]
        runs.append({"verification_rows": batch, "argv": argv})
    return {"runs": runs, "request": {"n_predict": TOKENS, "temperature": 0.000000,
                                     "ignore_eos": True, "return_tokens": True}}


def parse_cpus(value):
    cpus = set()
    for part in value.split(","):
        first, separator, last = part.partition("-")
        start = int(first)
        stop = int(last) if separator else start
        if not 0 <= start <= stop <= 191:
            raise ValueError("invalid CPU range")
        cpus.update(range(start, stop + 1))
    return cpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--cpus", default="48-95")
    parser.add_argument("--model")
    parser.add_argument("--draft-model")
    parser.add_argument("--spec-type", choices=("mtp", "dflash"), default="mtp")
    parser.add_argument("--driver", nargs="+", help="optional offline CPU driver command")
    args = parser.parse_args()
    if args.live:
        try:
            plan = live_plan(
                dry_run=args.dry_run, threads=args.threads, cpus=parse_cpus(args.cpus),
                model=args.model or "<target.gguf>", spec_type=args.spec_type,
                draft_model=args.draft_model,
            )
        except ValueError as exc:
            parser.error(str(exc))
        # JSON numbers have no fixed width; retain six decimals for the request.
        print(json.dumps(plan, indent=2).replace('"temperature": 0.0', '"temperature": 0.000000'))
        return

    def normalize(rows, weights):
        return subprocess_norm(args.driver, rows, weights) if args.driver else rms_norm(rows, weights)

    for seed in (50, 2718):
        for shape in SHAPES:
            for kind in ("Q", "K"):
                assert_batch_invariance(*activations(shape, kind, seed), normalize)
        assert_greedy_parity(GreedyFixture.from_seed(seed))
    print("RMSNorm: 0 ULP, max_abs=0.000000; greedy: 0 divergences per 128-token trajectory")


if __name__ == "__main__":
    main()
