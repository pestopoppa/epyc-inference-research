"""Offline BF16 tuning candidates and matched eager/graph latency receipts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from statistics import median

SCHEMA = "epyc.akx.cu_tuning_tree.v1"
TIMING_SCHEMA = "epyc.akx.graph_vs_eager_timing.v1"
DEFAULT = "DEFAULT"


class TuningTreeDriftError(ValueError):
    """A tuning document violates the schema or its declared identity."""


@dataclass(frozen=True)
class TuningEntry:
    arch: str
    cu_count: int | None
    op_family: str
    m: int
    n: int
    k: int
    kernel_variant: str
    lowering: str
    precision: str = "bf16"
    weight_load: str = "LOAD_B_NK"
    register_transpose: bool = True
    num_stages: int = 1
    wavefront_size: int = 64
    lds_bytes: int = 0
    unaligned_tail_safe: bool = False
    schema: str = SCHEMA

    @property
    def shape_key(self) -> str:
        # v1 describes contiguous, bias-free BF16 GEMMs only.
        return f"m{self.m}_n{self.n}_k{self.k}"

    @property
    def key(self) -> tuple[str, int | None, str, str]:
        return self.arch, self.cu_count, self.op_family, self.shape_key


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


_ENTRY_KEYS = frozenset(field.name for field in fields(TuningEntry))
_TREE_KEYS = frozenset({"schema", "entries"})
SCHEMA_FINGERPRINT = _digest({
    "schema": SCHEMA, "entry_keys": sorted(_ENTRY_KEYS), "tree_keys": sorted(_TREE_KEYS),
})


def _check_document(document: Mapping, required: frozenset[str]) -> None:
    if not isinstance(document, Mapping):
        raise TuningTreeDriftError("expected a JSON object")
    missing = required - document.keys()
    unknown = document.keys() - required - {"sha256", "schema_fingerprint"}
    if missing or unknown:
        raise TuningTreeDriftError(f"missing keys {missing!r}; unknown keys {unknown!r}")
    if document["schema"] != SCHEMA:
        raise TuningTreeDriftError("unsupported schema version")
    if document.get("schema_fingerprint", SCHEMA_FINGERPRINT) != SCHEMA_FINGERPRINT:
        raise TuningTreeDriftError("schema fingerprint mismatch")
    if "sha256" in document:
        try:
            actual = _digest({key: value for key, value in document.items() if key != "sha256"})
        except (TypeError, ValueError) as exc:
            raise TuningTreeDriftError("invalid hashed payload") from exc
        if actual != document["sha256"]:
            raise TuningTreeDriftError("sha256 mismatch")


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _valid_arch(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"gfx[0-9a-f]+", value))


def validate_tuning_entry(
    entry: Mapping | TuningEntry,
    *,
    expected_path: tuple[str, int | None, str] | None = None,
    target_arch: str | None = None,
) -> TuningEntry:
    """Validate an entry and optionally bind it to a path or a fallback consumer."""
    document = asdict(entry) if isinstance(entry, TuningEntry) else entry
    _check_document(document, _ENTRY_KEYS)
    row = TuningEntry(**{key: document[key] for key in _ENTRY_KEYS})
    if not (_valid_arch(row.arch) or row.arch == DEFAULT):
        raise TuningTreeDriftError("invalid architecture")
    if row.cu_count is not None and (not _positive_int(row.cu_count) or row.arch == DEFAULT):
        raise TuningTreeDriftError("invalid CU tier")
    if expected_path is not None and row.key[:3] != expected_path:
        raise TuningTreeDriftError(f"directory/payload mismatch: {expected_path!r} vs {row.key[:3]!r}")
    if not isinstance(row.op_family, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", row.op_family):
        raise TuningTreeDriftError("invalid operation family")
    if not all(_positive_int(value) for value in (row.m, row.n, row.k, row.num_stages, row.wavefront_size)):
        raise TuningTreeDriftError("dimensions, stages and wavefront must be positive integers")
    if type(row.lds_bytes) is not int or row.lds_bytes < 0:
        raise TuningTreeDriftError("lds_bytes must be a nonnegative integer")
    if "gfx90a" in (row.arch, target_arch):
        if row.precision in ("fp8", "fp8_e4m3", "fp8_e5m2") or row.lowering == "fp8_mfma":
            raise TuningTreeDriftError("gfx90a does not support native FP8 MFMA lowering")
        if row.wavefront_size != 64 or row.lds_bytes > 65536:
            raise TuningTreeDriftError("gfx90a requires wave64 and at most 65536 LDS bytes")
    if row.precision != "bf16" or (row.kernel_variant, row.lowering) not in (
        ("smw", "scalar_fma"), ("smbm", "bf16_mfma_4x4x4"),
    ):
        raise TuningTreeDriftError("unsupported precision or kernel lowering")
    if row.weight_load != "LOAD_B_NK" or row.register_transpose is not True:
        raise TuningTreeDriftError("expected LOAD_B_NK with register transpose")
    if type(row.unaligned_tail_safe) is not bool or (row.n % 16 and not row.unaligned_tail_safe):
        raise TuningTreeDriftError("unaligned N requires tail-safe dispatch")
    return row


@dataclass(frozen=True)
class TuningSelection:
    entry: TuningEntry
    selection_tier: str


@dataclass(frozen=True)
class TuningTree:
    entries: tuple[TuningEntry, ...]

    def __post_init__(self) -> None:
        rows = tuple(validate_tuning_entry(entry) for entry in self.entries)
        if not rows:
            raise TuningTreeDriftError("tuning tree must contain at least one entry")
        if len({row.key for row in rows}) != len(rows):
            raise TuningTreeDriftError("duplicate tuning entry")
        object.__setattr__(self, "entries", tuple(sorted(rows, key=lambda row: (
            row.arch, row.cu_count or 0, row.op_family, row.shape_key,
        ))))

    @classmethod
    def from_dict(cls, registry: Mapping) -> TuningTree:
        return validate_tuning_tree(registry)

    @classmethod
    def load_directory(cls, root: str | Path) -> TuningTree:
        root = Path(root)
        rows = []
        for path in sorted(root.rglob("*.json")):
            parts = path.relative_to(root).parts
            if len(parts) != 3:
                raise TuningTreeDriftError(f"invalid tuning path: {path}")
            arch, tier, _ = parts
            match = re.fullmatch(r"([1-9][0-9]*)cu", tier)
            if tier != DEFAULT and not match:
                raise TuningTreeDriftError(f"invalid CU directory: {path}")
            expected = (arch, int(match[1]) if match else None, path.stem)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            except (OSError, ValueError) as exc:
                raise TuningTreeDriftError(f"{path}: {exc}") from exc
            rows.extend(validate_tuning_tree(payload, expected_path=expected).entries)
        if not rows:
            raise TuningTreeDriftError(f"no tuning entries under {root}")
        return cls(tuple(rows))

    def to_dict(self) -> dict:
        return _manifest(self.entries)

    def save_directory(self, root: str | Path) -> None:
        """Write a checksummed snapshot under a new or empty root."""
        root = Path(root)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise TuningTreeDriftError(f"snapshot root must be empty: {root}")
        groups: dict[tuple[str, int | None, str], list[TuningEntry]] = {}
        for row in self.entries:
            groups.setdefault(row.key[:3], []).append(row)
        for (arch, count, op), rows in groups.items():
            path = root / arch / (DEFAULT if count is None else f"{count}cu") / f"{op}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_manifest(rows), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def lookup(self, arch: str, cu_count: int, op_family: str, shape_key: str) -> TuningSelection:
        if not _valid_arch(arch) or not _positive_int(cu_count):
            raise ValueError("lookup requires a gfx architecture and positive CU count")
        tiers = {(row.arch, row.cu_count) for row in self.entries}
        exact = (arch, cu_count)
        candidates = [exact] if exact in tiers else [(arch, None), (DEFAULT, None)]
        for source_arch, count in candidates:
            for row in self.entries:
                if row.key == (source_arch, count, op_family, shape_key):
                    validate_tuning_entry(row, target_arch=arch)
                    tier = "exact_cu" if count is not None else "default_fallback"
                    return TuningSelection(row, tier)
        raise KeyError((arch, cu_count, op_family, shape_key))


def _unique_object(pairs: list[tuple]) -> dict:
    document = dict(pairs)
    if len(document) != len(pairs):
        raise TuningTreeDriftError("duplicate JSON key")
    return document


def _manifest(rows: Sequence[TuningEntry]) -> dict:
    document = {
        "schema": SCHEMA,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "entries": [asdict(row) for row in rows],
    }
    return {**document, "sha256": _digest(document)}


def validate_tuning_tree(
    registry: Mapping, *, expected_path: tuple[str, int | None, str] | None = None,
) -> TuningTree:
    _check_document(registry, _TREE_KEYS)
    if not isinstance(registry["entries"], list) or not registry["entries"]:
        raise TuningTreeDriftError("entries must be a nonempty JSON array")
    return TuningTree(tuple(
        validate_tuning_entry(row, expected_path=expected_path) for row in registry["entries"]
    ))


def _mi210_candidates() -> TuningTree:
    # Seed candidates for validation. K=2560 is shared by the intake shapes.
    rows = []
    for op, widths, batch_sizes in (
        ("lm_head", (248320, 124160), range(2, 17)),
        ("moe_gate", (513,), range(1, 65)),
    ):
        for n in widths:
            for m in batch_sizes:
                variant, lowering = ("smw", "scalar_fma") if m <= 5 else ("smbm", "bf16_mfma_4x4x4")
                row = TuningEntry("gfx90a", 104, op, m, n, 2560, variant, lowering, unaligned_tail_safe=n % 16 != 0)
                rows.extend((row, replace(row, cu_count=None, kernel_variant="smw", lowering="scalar_fma")))
    return TuningTree(tuple(rows))


MI210_TUNING_TREE = _mi210_candidates()


@dataclass(frozen=True)
class TimingSummary:
    eager_median_us: float
    graph_median_us: float
    speedup: float
    launch_overhead_delta_us: float
    verdict: str
    abba_blocks_us: tuple[tuple[float, float, float, float], ...]
    selection: TuningSelection
    schema: str = TIMING_SCHEMA

    def to_dict(self) -> dict:
        return asdict(self)


def compare_graph_vs_eager(
    abba_blocks_us: Sequence[Sequence[float]], *, selection: TuningSelection,
) -> TimingSummary:
    """Reduce blocks ordered eager, graph, graph, eager.

    The median within-block difference estimates launch overhead when both
    arms time the same work with identical synchronization boundaries.
    """
    blocks = []
    for block in abba_blocks_us:
        if len(block) != 4 or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in block
        ):
            raise ValueError("each ABBA block requires four finite positive latencies in us")
        blocks.append(tuple(float(value) for value in block))
    if not blocks:
        raise ValueError("at least one ABBA block is required")
    eager = median(value for a1, _, _, a2 in blocks for value in (a1, a2))
    graph = median(value for _, b1, b2, _ in blocks for value in (b1, b2))
    delta = median(a1 / 2 + a2 / 2 - b1 / 2 - b2 / 2 for a1, b1, b2, a2 in blocks)
    speedup = eager / graph
    if not all(math.isfinite(value) for value in (eager, graph, speedup, delta)):
        raise ValueError("ABBA summary exceeds the finite latency range")
    verdict = "tie"
    if delta > 0:
        verdict = "graph_faster"
    elif delta < 0:
        verdict = "eager_faster"
    return TimingSummary(eager, graph, speedup, delta, verdict, tuple(blocks), selection)
