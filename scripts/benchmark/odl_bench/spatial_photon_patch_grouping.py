"""Offline CPU prototype for image-only, row-major vision self-attention.

The encoder supplies projected Q/K/V after positional encoding, one image or
rectangular attention window at a time. Every query stays in its original row.
Special tokens, padding and nonrectangular masks belong to the caller's dense path.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

Mode = Literal["dense", "spatial_photon"]
DenseAttention = Callable[["np.ndarray", "np.ndarray", "np.ndarray"], "np.ndarray"]
VisionAttention = Callable[..., "np.ndarray"]
PrepareImage = Callable[[bytes], Any]
EncodeImage = Callable[[Any, VisionAttention], Any]
DecodeImage = Callable[[Any, str], str]

MANIFEST_SCHEMA = "epyc.spatial-photon.24-image.v1"
CATEGORIES = ("ocr", "ui", "chart")
SPLITS = ("dev", "held_out")
FUJITSU_EPYC_REFERENCE_SPEEDUP = 9.7
DEFAULT_MIN_SPEEDUP = 1.2
FROZEN_RECEIPT = (Path(__file__).resolve().parents[3] / "data/2026-12-29"
                  / "vlm-spatial-photon-patch-grouping-1/offline_hook_receipt.json")


@dataclass(frozen=True)
class PatchGroupingConfig:
    mode: Mode = "dense"
    radius: int = 1
    cluster_stride: int = 4
    cluster_budget: int = 32
    relevance_ratio: float = 0.125

    def __post_init__(self) -> None:
        if self.mode not in ("dense", "spatial_photon"):
            raise ValueError(f"unknown attention mode: {self.mode}")
        if type(self.radius) is not int or self.radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        if any(type(n) is not int or n < 1 for n in (self.cluster_stride, self.cluster_budget)):
            raise ValueError("cluster stride and budget must be positive integers")
        if not 0 <= self.relevance_ratio <= 1:
            raise ValueError("relevance ratio must be in [0, 1]")


@dataclass(frozen=True)
class AttentionResult:
    output: np.ndarray
    score_pairs: int  # per head

    @property
    def effective_tokens(self) -> float:
        return self.score_pairs / self.output.shape[-2]


def _softmax(scores: np.ndarray) -> np.ndarray:
    import numpy as np

    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def dense_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Reference scaled dot-product attention for the standalone CPU prototype."""
    scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(q.shape[-1])
    return _softmax(scores) @ v


def group_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    grid: tuple[int, int],
    config: PatchGroupingConfig = PatchGroupingConfig(),
    *,
    dense: DenseAttention = dense_attention,
) -> AttentionResult:
    """Run dense or grouped attention on [heads, patches, features] or [patches, features].

    Queries use 2x2 tiles. Each tile attends to the union of its queries' exact
    Chebyshev neighborhoods, high-relevance far patches, and far tile summaries.
    Remote tiles are ranked by mean query/key similarity. Within each ranked tile,
    key norm ranks candidates and weights residual K/V representatives. Log-count
    bias preserves the softmax mass of groups with identical keys.
    """
    import numpy as np

    height, width = grid
    n = height * width
    if (
        any(type(size) is not int or size < 1 for size in grid)
        or q.ndim not in (2, 3)
        or q.shape != k.shape
        or q.shape[:-1] != v.shape[:-1]
        or q.shape[-2] != n
        or min(*q.shape, *v.shape) < 1
        or any(array.dtype.kind != "f" for array in (q, k, v))
    ):
        raise ValueError("expected floating Q/K/V matching a positive rectangular patch grid")

    if config.mode == "dense" or config.relevance_ratio == 1 or config.radius >= max(grid) - 1:
        return AttentionResult(dense(q, k, v), n * n)

    dtype = np.result_type(q.dtype, k.dtype, v.dtype, np.float32)
    query, key, value = (x if x.ndim == 3 else x[None] for x in (q, k, v))
    query, key, value = (x.astype(dtype, copy=False) for x in (query, key, value))
    positions = np.arange(n).reshape(grid)
    stride = config.cluster_stride
    while math.ceil(height / stride) * math.ceil(width / stride) > config.cluster_budget:
        stride *= 2

    tiles = [
        positions[y:y + stride, x:x + stride].ravel()
        for y in range(0, height, stride)
        for x in range(0, width, stride)
    ]
    salience = np.sqrt(np.einsum("hnd,hnd->n", key, key))
    weights = 1 + salience
    ranked_tiles = [tile[np.argsort(-salience[tile], kind="stable")] for tile in tiles]
    centroids = np.stack([key[:, tile].mean(axis=1) for tile in tiles], axis=1)
    output = np.empty_like(value)
    pairs = 0

    for y in range(0, height, 2):
        for x in range(0, width, 2):
            rows = positions[y:y + 2, x:x + 2].ravel()
            r = config.radius
            near = positions[max(0, y - r):y + 2 + r, max(0, x - r):x + 2 + r].ravel()
            selected = np.zeros(n, dtype=bool)
            selected[near] = True
            promotion_count = math.floor(config.relevance_ratio * (n - near.size))
            if promotion_count:
                relevance = np.einsum("hd,hcd->c", query[:, rows].mean(axis=1), centroids)
                candidates = np.concatenate([
                    ranked_tiles[i] for i in np.argsort(-relevance, kind="stable")
                ])
                selected[candidates[~selected[candidates]][:promotion_count]] = True

            residuals = [tile[~selected[tile]] for tile in tiles]
            residuals = [tile for tile in residuals if tile.size]
            # Singletons remain exact and retain their original ordering.
            for tile in residuals:
                if tile.size == 1:
                    selected[tile] = True
            groups = [tile for tile in residuals if tile.size > 1]
            packed_k = key[:, selected]
            packed_v = value[:, selected]
            bias = np.zeros(packed_k.shape[1] + len(groups), dtype=dtype)
            if groups:
                group_weights = [weights[tile] / weights[tile].sum() for tile in groups]
                summaries = [
                    np.stack([
                        np.einsum("hnd,n->hd", array[:, tile], w)
                        for tile, w in zip(groups, group_weights, strict=True)
                    ], axis=1)
                    for array in (key, value)
                ]
                bias[packed_k.shape[1]:] = np.log([tile.size for tile in groups])
                packed_k = np.concatenate((packed_k, summaries[0]), axis=1)
                packed_v = np.concatenate((packed_v, summaries[1]), axis=1)

            scores = np.einsum("hqd,hkd->hqk", query[:, rows], packed_k)
            scores = scores / math.sqrt(q.shape[-1]) + bias
            output[:, rows] = np.einsum("hqk,hkd->hqd", _softmax(scores), packed_v)
            pairs += rows.size * packed_k.shape[1]

    if pairs == n * n:
        return AttentionResult(dense(q, k, v), pairs)
    return AttentionResult(output.reshape(v.shape).astype(v.dtype, copy=False), pairs)


@dataclass(frozen=True)
class ImageCase:
    id: str
    category: str
    split: str
    source: str  # relative PNG path or synthetic-ui:<1..8>
    prompt: str
    answers: tuple[str, ...]


@dataclass(frozen=True)
class LockedImage:
    case: ImageCase
    sha256: str


@dataclass(frozen=True)
class FrozenManifest:
    schema: str
    images: tuple[LockedImage, ...]
    sha256: str  # locks split membership, prompts, answers, and image hashes

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> FrozenManifest:
        return cls(
            schema=payload["schema"],
            images=tuple(
                LockedImage(ImageCase(**{**row["case"], "answers": tuple(row["case"]["answers"])}),
                            row["sha256"])
                for row in payload["images"]
            ),
            sha256=payload["sha256"],
        )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_hash(images: tuple[LockedImage, ...]) -> str:
    body = {"schema": MANIFEST_SCHEMA, "images": [asdict(image) for image in images]}
    return _sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


def _check_cases(cases: tuple[ImageCase, ...]) -> None:
    if Counter((case.category, case.split) for case in cases) != {
        (category, split): 4 for category in CATEGORIES for split in SPLITS
    }:
        raise ValueError("expected exactly four images in each category/split cell (24 total)")
    if len({case.id for case in cases}) != 24 or len({case.source for case in cases}) != 24:
        raise ValueError("image IDs and sources must be unique")
    for case in cases:
        if not case.id.strip() or not case.prompt.strip() or not case.answers or any(
            not answer.strip() for answer in case.answers
        ):
            raise ValueError("image ID, prompt and all accepted answers must be nonempty")


# A deterministic pixel UI fixture with a navigation rail, four panels, and a
# seven-segment status code in each panel. PNG encoding needs no font or GUI stack.
UI_IDS = ("384", "172", "619", "250", "937", "528", "460", "741")
_DIGIT_SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")


def _synthetic_ui(index: int) -> bytes:
    import numpy as np

    width, height = ((512, 288), (384, 480), (640, 384), (480, 320))[index % 4]
    screen = np.full((height, width, 3), (229, 235, 244), dtype=np.uint8)
    screen[:28, :] = (26, 38, 61)
    screen[28:, :70] = (47, 66, 91)
    for y in range(48, height - 20, 32):
        screen[y:y + 10, 14:55] = (101, 125, 157)
    for panel in range(4):
        top = 42 + panel // 2 * ((height - 44) // 2)
        left = 82 + panel % 2 * ((width - 82) // 2)
        bottom = top + (height - 60) // 2
        right = left + (width - 110) // 2
        screen[top:bottom, left:right] = (248, 250, 254)
        color = ((29, 106, 170), (21, 112, 80), (140, 62, 150), (177, 80, 31))[panel]
        screen[top:top + 8, left:right] = color
        code = UI_IDS[index] if panel == index % 4 else f"{(index * 71 + panel * 131) % 1000:03d}"
        for offset, digit in enumerate(code):
            x = left + 18 + 24 * offset
            y = top + 22
            segments = (
                (0, 3, 0, 17), (2, 16, 14, 17), (17, 31, 14, 17),
                (30, 33, 0, 17), (17, 31, 0, 3), (2, 16, 0, 3), (15, 18, 0, 17),
            )
            for label, (a, b, c, d) in zip("abcdefg", segments, strict=True):
                if label in _DIGIT_SEGMENTS[int(digit)]:
                    screen[y + a:y + b, x + c:x + d] = color
        for line in range(3):
            screen[bottom - 26 + line * 6:bottom - 23 + line * 6, left + 12:right - 20 - line * 8] = (
                182, 198, 219,
            )

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    pixels = b"".join(b"\0" + row.tobytes() for row in screen)
    # One stored DEFLATE block per fixed-size slice keeps hashes independent of zlib heuristics.
    blocks = []
    for start in range(0, len(pixels), 65535):
        block = pixels[start:start + 65535]
        blocks.append(struct.pack("<BHH", start + len(block) == len(pixels), len(block), 65535 - len(block)) + block)
    compressed = b"\x78\x01" + b"".join(blocks) + struct.pack(">I", zlib.adler32(pixels))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


def _read_image(root: Path, case: ImageCase) -> bytes:
    if match := re.fullmatch(r"synthetic-ui:([1-8])", case.source):
        if case.category != "ui":
            raise ValueError("synthetic UI captures require the ui category")
        return _synthetic_ui(int(match[1]) - 1)

    path = (root / case.source).resolve()
    if Path(case.source).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"image path escapes the image root: {case.source}")
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"image is not a PNG: {case.source}")
    return data


def _validate_png(data: bytes, source: str) -> None:
    """Verify PNG chunk boundaries and CRCs before creating a new image lock."""
    cursor = 8
    has_pixels = False
    while cursor + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, cursor)
        end = cursor + 8 + length
        if end + 4 > len(data):
            break
        if zlib.crc32(data[cursor + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            break
        if cursor == 8 and (tag != b"IHDR" or length != 13):
            break
        has_pixels |= tag == b"IDAT" and length > 0
        cursor = end + 4
        if tag == b"IEND":
            if length == 0 and cursor == len(data) and has_pixels:
                return
            break
    raise ValueError(f"invalid PNG chunks: {source}")


def build_manifest(root: Path, cases: Iterable[ImageCase]) -> FrozenManifest:
    """Freeze a balanced, labeled set after reading every image."""
    ordered = tuple(sorted(cases, key=lambda case: case.id))
    _check_cases(ordered)
    locked = []
    for case in ordered:
        data = _read_image(root, case)
        _validate_png(data, case.source)
        locked.append(LockedImage(case, _sha256(data)))
    images = tuple(locked)
    if len({image.sha256 for image in images}) != 24:
        raise ValueError("duplicate image content")
    return FrozenManifest(MANIFEST_SCHEMA, images, _manifest_hash(images))


def load_frozen_manifest() -> FrozenManifest:
    """Load the preselected 24-image set with its original receipt locks."""
    data = json.loads(FROZEN_RECEIPT.read_text(encoding="utf-8"))
    return FrozenManifest.from_json(data["manifest"])


def validate_manifest(root: Path, manifest: FrozenManifest) -> dict[str, bytes]:
    """Fail closed before execution and return the exact bytes that were verified."""
    if manifest.schema != MANIFEST_SCHEMA or manifest.sha256 != _manifest_hash(manifest.images):
        raise ValueError("manifest schema or SHA-256 lock mismatch")
    _check_cases(tuple(image.case for image in manifest.images))
    if len({image.sha256 for image in manifest.images}) != 24:
        raise ValueError("duplicate image content")
    verified = {}
    for image in manifest.images:
        data = _read_image(root, image.case)
        if _sha256(data) != image.sha256:
            raise ValueError(f"image SHA-256 mismatch: {image.case.id}")
        verified[image.case.id] = data
    return verified


@dataclass(frozen=True)
class Observation:
    image_id: str
    encoder_ms: tuple[float, ...]
    answer: str


@dataclass(frozen=True)
class GroupMetrics:
    group: str
    dense_encoder_ms: float
    spatial_encoder_ms: float
    speedup: float
    dense_accuracy_pct: float
    spatial_accuracy_pct: float
    accuracy_drop_pp: float


@dataclass(frozen=True)
class Comparison:
    verdict: Literal["GO", "NO-GO"]
    groups: tuple[GroupMetrics, ...]
    dense: tuple[Observation, ...]
    spatial: tuple[Observation, ...]
    silent_regressions: tuple[str, ...]
    failures: tuple[str, ...]
    min_speedup: float
    fujitsu_epyc_reference_speedup: float
    held_out_fraction_of_reference: float
    recommend_gfx90a_wave64_port: bool


def _distance(actual: str, expected: str) -> int:
    previous = list(range(len(expected) + 1))
    for i, char in enumerate(actual, 1):
        current = [i]
        for j, target in enumerate(expected, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != target)))
        previous = current
    return previous[-1]


def _accuracy(case: ImageCase, answer: str) -> Fraction:
    # Strip outer whitespace only. Internal spacing, case and punctuation are scored exactly.
    actual = answer.strip()
    expected = tuple(target.strip() for target in case.answers)
    if case.category == "ocr":
        return max(Fraction(max(0, len(target) - _distance(actual, target)), len(target)) for target in expected)
    return Fraction(actual in expected)


def compare_benchmark(
    manifest: FrozenManifest,
    dense: Iterable[Observation],
    spatial: Iterable[Observation],
    *,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> Comparison:
    """Gate on held-out encoder speed, <=1 pp loss and zero per-image score regressions."""
    cases = tuple(image.case for image in manifest.images)
    _check_cases(cases)
    if manifest.schema != MANIFEST_SCHEMA or manifest.sha256 != _manifest_hash(manifest.images):
        raise ValueError("manifest schema or SHA-256 lock mismatch")
    if not math.isfinite(min_speedup) or min_speedup <= 1:
        raise ValueError("minimum speedup must be finite and greater than 1")

    def index(observations: Iterable[Observation]) -> dict[str, Observation]:
        rows = tuple(observations)
        by_id = {row.image_id: row for row in rows}
        if len(rows) != len(cases) or by_id.keys() != {case.id for case in cases}:
            raise ValueError("expected exactly one observation per manifest image and mode")
        if any(
            not isinstance(row.answer, str) or not row.encoder_ms
            or any(not math.isfinite(ms) or ms <= 0 for ms in row.encoder_ms)
            for row in rows
        ):
            raise ValueError("observations require a text answer and positive finite encoder times")
        return by_id

    baseline, candidate = index(dense), index(spatial)
    trial_counts = {len(row.encoder_ms) for arm in (baseline, candidate) for row in arm.values()}
    if len(trial_counts) != 1:
        raise ValueError("every image and mode must have the same number of timing trials")
    dense_quality = {case.id: _accuracy(case, baseline[case.id].answer) for case in cases}
    spatial_quality = {case.id: _accuracy(case, candidate[case.id].answer) for case in cases}
    regressions = tuple(case.id for case in cases if spatial_quality[case.id] < dense_quality[case.id])
    groups = []
    failures = []
    partitions = {"all": cases}
    partitions.update({split: tuple(case for case in cases if case.split == split) for split in SPLITS})
    partitions.update({
        f"{split}/{cat}": tuple(case for case in partitions[split] if case.category == cat)
        for split in SPLITS for cat in CATEGORIES
    })
    for name, members in partitions.items():
        dense_ms = sum(median(baseline[case.id].encoder_ms) for case in members)
        spatial_ms = sum(median(candidate[case.id].encoder_ms) for case in members)
        dense_pct = 100 * sum(dense_quality[case.id] for case in members) / len(members)
        spatial_pct = 100 * sum(spatial_quality[case.id] for case in members) / len(members)
        drop = dense_pct - spatial_pct
        groups.append(GroupMetrics(name, dense_ms, spatial_ms, dense_ms / spatial_ms,
                                   float(dense_pct), float(spatial_pct), float(drop)))
        if drop > 1:
            failures.append(f"{name} accuracy loss exceeds 1 percentage point")
    held_out_speedup = next(group.speedup for group in groups if group.group == "held_out")
    if held_out_speedup < min_speedup:
        failures.append("held-out encoder speedup is below the minimum")
    if regressions:
        failures.append("per-image accuracy regressions")
    go = not failures
    return Comparison(
        "GO" if go else "NO-GO", tuple(groups),
        tuple(baseline[case.id] for case in cases), tuple(candidate[case.id] for case in cases),
        regressions, tuple(failures), min_speedup, FUJITSU_EPYC_REFERENCE_SPEEDUP,
        held_out_speedup / FUJITSU_EPYC_REFERENCE_SPEEDUP, go,
    )


def run_benchmark(
    root: Path,
    manifest: FrozenManifest,
    prepare: PrepareImage,
    encode: EncodeImage,
    decode: DecodeImage,
    *,
    dense: VisionAttention,
    spatial: VisionAttention,
    repeats: int = 3,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> Comparison:
    """Run both arms on verified bytes with the same encoder and decoder callbacks.

    Encode must be synchronous and include the complete vision encoder. Image
    preparation and task decoding run outside the timed interval. Timing trials
    alternate arm order and the final measured encodings are scored.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    verified = validate_manifest(root, manifest)
    results: tuple[list[Observation], list[Observation]] = ([], [])

    def run_encoder(prepared: Any, hook: VisionAttention) -> tuple[Any, float]:
        used_hook = False

        def attention(*args: Any, **kwargs: Any) -> np.ndarray:
            nonlocal used_hook
            used_hook = True
            return hook(*args, **kwargs)

        started = time.perf_counter_ns()
        encoded = encode(prepared, attention)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        if not used_hook:
            raise ValueError("offline encoder did not call the supplied vision attention hook")
        return encoded, elapsed_ms

    hooks = (dense, spatial)
    for image_index, image in enumerate(manifest.images):
        case = image.case
        prepared = prepare(verified[case.id])
        encoded = [run_encoder(prepared, hook)[0] for hook in hooks]
        durations: tuple[list[float], list[float]] = ([], [])
        for trial in range(repeats):
            first = (image_index + trial) % 2
            for arm in (first, 1 - first):
                encoded[arm], elapsed_ms = run_encoder(prepared, hooks[arm])
                durations[arm].append(elapsed_ms)
        for arm, rows in enumerate(results):
            answer = decode(encoded[arm], case.prompt)
            rows.append(Observation(case.id, tuple(durations[arm]), answer))
    return compare_benchmark(manifest, *results, min_speedup=min_speedup)
