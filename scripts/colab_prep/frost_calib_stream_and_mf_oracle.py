"""Offline FROST calibration prep and clean-room decoded-field arithmetic fixtures.

The pilot supplies ordered raw, fixed-width n-gram shards and layer captures as
JSONL records with expert, hidden, probability and (for margin mode) logit_gap.
Optional opaque context files preserve the state needed for the next layer.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import struct
import tempfile
import tracemalloc
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20
CHUNK = MIB
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "data/quant_frost_mf_oracle_calib_stream_20270101/colab_prep_manifest.json"
)


class MemoryBudgetExceeded(RuntimeError):
    """The process cannot safely continue within its host RAM budget."""


def peak_rss():
    """Linux high-water RSS in bytes."""
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    raise MemoryBudgetExceeded("could not read process RSS high-water mark")


def check_memory(cap, reserve=0):
    if peak_rss() + reserve >= cap:
        raise MemoryBudgetExceeded("host RAM cap reached or insufficient headroom")


@contextmanager
def memory_budget(gib=16.0):
    """Bound Linux process address space before work, and check RSS high-water."""
    if not math.isfinite(gib) or gib <= 0:
        raise ValueError("RAM budget must be positive and finite")
    cap = int(gib * GIB)
    check_memory(cap)
    with open("/proc/self/statm", encoding="ascii") as stats:
        virtual = int(stats.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    if virtual >= cap:
        raise MemoryBudgetExceeded("existing address space exceeds host RAM cap")
    previous = resource.getrlimit(resource.RLIMIT_AS)
    soft, hard = previous
    limit = min(value for value in (cap, soft, hard) if value != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    try:
        yield cap
        check_memory(cap)
    except MemoryError as exc:
        raise MemoryBudgetExceeded("allocation denied by host RAM cap") from exc
    finally:
        resource.setrlimit(resource.RLIMIT_AS, previous)


def digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def atomic_file(path, cap):
    """Publish a complete file and sync its directory on Linux."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            check_memory(cap)
            os.replace(temp, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value, cap):
    with atomic_file(path, cap) as target:
        target.write((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def gather_ngram_rows(shards, row_bytes, indices, destination, cap, chunk_bytes=CHUNK):
    """Write requested rows in ascending global-index order, retaining duplicates."""
    if not 0 < row_bytes <= chunk_bytes:
        raise ValueError("chunk must fit at least one row")
    check_memory(cap, 2 * chunk_bytes)
    rows = iter(indices)
    wanted = next(rows, None)
    if wanted is not None and wanted < 0:
        raise ValueError("negative n-gram row index")
    stride = chunk_bytes // row_bytes * row_bytes
    offset = 0
    with atomic_file(destination, cap) as out:
        for shard in shards:
            with open(shard, "rb") as source:
                size = os.fstat(source.fileno()).st_size
                if size % row_bytes:
                    raise ValueError(f"partial n-gram row in {shard}")
                while wanted is not None and (wanted - offset) * row_bytes < size:
                    start = ((wanted - offset) * row_bytes // stride) * stride
                    source.seek(start)
                    expected = min(stride, size - start)
                    chunk = source.read(expected)
                    if len(chunk) != expected:
                        raise ValueError(f"n-gram shard changed during read: {shard}")
                    end = offset + (start + len(chunk)) // row_bytes
                    while wanted is not None and wanted < end:
                        pos = (wanted - offset) * row_bytes - start
                        out.write(memoryview(chunk)[pos:pos + row_bytes])
                        previous = wanted
                        wanted = next(rows, None)
                        if wanted is not None and wanted < previous:
                            raise ValueError("n-gram indices must be sorted")
                    check_memory(cap)
                offset += size // row_bytes
        if wanted is not None:
            raise IndexError("n-gram row exceeds table")


def observation_weight(probability, logit_gap=None):
    if not 0 <= probability <= 1:
        raise ValueError("invalid router probability")
    if logit_gap is None:
        return probability ** 2
    if not math.isfinite(logit_gap) or logit_gap < 0:
        raise ValueError("invalid top-two logit gap")
    return probability ** 1.5 * (1 + 3 * 2 ** (-2 * abs(logit_gap - 1)))


def migrate_swiglu(up, down, diagonal, alpha):
    """Divide up rows, multiply down columns and rescale the down diagonal."""
    if len(up) != len(alpha) or len(diagonal) != len(alpha):
        raise ValueError("inconsistent hidden width")
    if any(not math.isfinite(a) or a <= 0 for a in alpha):
        raise ValueError("alpha must be positive and finite")
    return (
        [[v / a for v in row] for row, a in zip(up, alpha, strict=True)],
        [[v * a for v, a in zip(row, alpha, strict=True)] for row in down],
        [v / a ** 2 for v, a in zip(diagonal, alpha, strict=True)],
    )


def collect_layer(records, experts, width, mode, cap):
    """Collect weighted down-projection diagonals and derive migration alpha."""
    if experts <= 0 or width <= 0 or mode not in {"gptaq", "margin"}:
        raise ValueError("invalid calibration dimensions or mode")
    check_memory(cap, 256 * experts * (width + 1))
    moments = [[0.0] * width for _ in range(experts)]
    totals = [0.0] * experts
    squares = [0.0] * experts
    with open(records, "rb") as source:
        while line := source.readline(CHUNK + 1):
            if len(line) > CHUNK:
                raise ValueError("calibration record exceeds line bound")
            row = json.loads(line)
            expert, hidden = row["expert"], row["hidden"]
            if not 0 <= expert < experts or len(hidden) != width:
                raise ValueError("invalid expert capture shape")
            gap = row["logit_gap"] if mode == "margin" else None
            if mode == "margin" and gap is None:
                raise ValueError("margin mode requires top-two logit gaps")
            weight = observation_weight(row["probability"], gap)
            totals[expert] += weight
            squares[expert] += weight ** 2
            for index, value in enumerate(hidden):
                term = weight * float(value) ** 2
                if not math.isfinite(term):
                    raise ValueError("nonfinite activation moment")
                moments[expert][index] += term
            check_memory(cap)
    total = sum(totals)
    if not total:
        raise ValueError("layer has no positive-weight observations")
    pooled = [sum(column) / total for column in zip(*moments, strict=True)]
    for moment, weight, square in zip(moments, totals, squares, strict=True):
        effective = weight ** 2 / square if square else 0
        blend = effective / (effective + 64) * effective / (effective + 256)
        diagonal = [
            blend * (value / weight if weight else 0) + (1 - blend) * prior
            for value, prior in zip(moment, pooled, strict=True)
        ]
        mean = sum(diagonal) / width
        alpha = [min(4.0, max(0.25, (v / mean) ** 0.45)) for v in diagonal] if mean else [1.0] * width
        yield alpha, [v / a ** 2 for v, a in zip(diagonal, alpha, strict=True)]


def calibrate_layers(layers, directory, experts, width, mode, cap):
    """Publish JSON last, after checksummed binary stats and optional context."""
    directory.mkdir(parents=True, exist_ok=True)
    for layer, (records, context) in enumerate(layers):
        stem = f"layer-{layer:04d}"
        marker = directory / f"{stem}.json"
        stats = directory / f"{stem}.bin"
        saved_context = directory / f"{stem}.ctx"
        identity = {
            "schema": 1, "layer": layer, "experts": experts, "width": width, "mode": mode,
            "records_sha256": digest(records),
            "context_sha256": digest(context) if context is not None else None,
            "script_sha256": digest(__file__),
        }
        check_memory(cap)
        if marker.exists():
            receipt = json.loads(marker.read_text())
            if (
                receipt != dict(identity, stats_sha256=digest(stats))
                or (context is not None and digest(saved_context) != identity["context_sha256"])
            ):
                raise ValueError(f"checkpoint identity or checksum mismatch: {stem}")
            continue
        with atomic_file(stats, cap) as out:
            for alpha, diagonal in collect_layer(records, experts, width, mode, cap):
                out.write(struct.pack(f"<{width}d", *alpha))
                out.write(struct.pack(f"<{width}d", *diagonal))
        if context is not None:
            with atomic_file(saved_context, cap) as out, open(context, "rb") as source:
                shutil.copyfileobj(source, out, length=CHUNK)
                if digest(context) != identity["context_sha256"]:
                    raise ValueError("context changed during calibration")
        if digest(records) != identity["records_sha256"]:
            raise ValueError("records changed during calibration")
        write_json(marker, dict(identity, stats_sha256=digest(stats)), cap)


def decode_frost_group(codes, selector, scale_bits, banks):
    """Decode one group from unpacked fields, retaining the scale as an exact ratio."""
    if not 0 <= scale_bits <= 0xFFFF or len(codes) != 8:
        raise ValueError("invalid FROST group or scale")
    scale = struct.unpack("<e", struct.pack("<H", scale_bits & 0x7FFF))[0]
    if not math.isfinite(scale):
        raise ValueError("nonfinite FROST scale")
    bank = banks[scale_bits >> 15]
    if not 0 <= selector < len(bank):
        raise ValueError("invalid FROST selector")
    row = bank[selector]
    if any(not 0 <= code < len(row) for code in codes):
        raise ValueError("invalid FROST code")
    return tuple(row[code] for code in codes), Fraction(scale)


def exact_dot(blocks):
    """Accumulate signed int8 products in int32 blocks and apply exact scales."""
    total = Fraction()
    for weights, activations, scale in blocks:
        partial = 0
        for weight, activation in zip(weights, activations, strict=True):
            if (
                type(weight) is not int or type(activation) is not int
                or not -128 <= weight <= 127 or not -128 <= activation <= 127
            ):
                raise ValueError("dot operands must be signed int8 integers")
            partial += weight * activation
        if not -(1 << 31) <= partial < (1 << 31):
            raise OverflowError("int32 block sum overflow")
        if not isinstance(scale, (int, Fraction)):
            raise TypeError("scale must be exact")
        total += partial * scale
    return total


def mf_lattice(code, position_bits, ranges, sign_bit):
    """Decode a synthetic MF field using supplied (base, step) range descriptors."""
    if not 0 <= code < 2 * sign_bit:
        raise ValueError("invalid MF code")
    magnitude = code & (sign_bit - 1)
    segment = magnitude >> position_bits
    if segment >= len(ranges):
        raise ValueError("invalid MF range")
    base, step = ranges[segment]
    value = base + step * (magnitude & ((1 << position_bits) - 1))
    return -value if code & sign_bit else value


def bits_per_weight(byte_count, weight_count):
    if byte_count < 0 or weight_count <= 0:
        raise ValueError("invalid storage counts")
    return Fraction(8 * byte_count, weight_count)


def oracle_checks():
    banks = [[tuple(range(8))], [tuple(range(-8, 0))]]
    codes = tuple(range(8))
    positive, scale = decode_frost_group(codes, 0, 0x3800, banks)
    negative, negative_scale = decode_frost_group(codes, 0, 0xB800, banks)
    mf = [mf_lattice(code, 1, [(0, 1), (2, 3)], 4) for code in range(8)]
    large = 1 << 60
    up, down, diagonal = migrate_swiglu([[6]], [[5]], [16], [Fraction(2)])
    return {
        "swiglu_migration": up[0][0] * down[0][0] == 30 and diagonal == [4],
        "frost_exact_dot": exact_dot([(positive, codes, scale), (negative, codes, negative_scale)]) == 28,
        "frost_sign_bank": positive == codes and negative == tuple(range(-8, 0)),
        "mf_lattice": mf == [0, 1, 2, 5, 0, -1, -2, -5],
        "mf_integer_carry": exact_dot([
            (mf, mf, large), ([1], [1], 1), (mf, mf, -large),
        ]) == 1,
        "mf_final_ties_even_fixture": round(exact_dot([([3], [1], Fraction(1, 2))])) == 2,
        "frost_4_04_bpw": round(bits_per_weight(60 + 60 + 74, 3 * 128), 2) == Fraction("4.04"),
        # Synthetic 16-value blocks, with 8 B block scale codes, 6 B row
        # scale codes and 3 B tensor metadata/padding across 512 weights.
        "mf_4_27_bpw": round(bits_per_weight(256 + 8 + 6 + 3, 512), 2) == Fraction("4.27"),
    }


def run_gather(config, base, destination, cap):
    with (base / config["indices"]).open("rb") as source:
        def indices():
            while value := source.read(8):
                yield struct.unpack("<Q", value)[0]

        gather_ngram_rows(
            (base / name for name in config["shards"]), config["row_bytes"],
            indices(), destination, cap,
        )


def prepare_manifest(output, gib):
    tracemalloc.start()
    try:
        with memory_budget(gib) as cap, tempfile.TemporaryDirectory(dir=output.parent) as temp:
            work = Path(temp)
            table = work / "table"
            table.write_bytes(bytes(range(128)))
            gathered = work / "gathered"
            gather_ngram_rows([table], 4, [0, 8, 31], gathered, cap, chunk_bytes=16)
            if gathered.read_bytes() != bytes(range(4)) + bytes(range(32, 36)) + bytes(range(124, 128)):
                raise RuntimeError("n-gram dry-run mismatch")
            records = work / "captures.jsonl"
            records.write_text('{"expert":0,"hidden":[1,2],"probability":0.5,"logit_gap":1}\n')
            for mode in ("gptaq", "margin"):
                for _ in range(2):
                    calibrate_layers([(records, gathered)], work / mode, 1, 2, mode, cap)
            checks = oracle_checks()
            if not all(checks.values()):
                raise RuntimeError(f"oracle fixture failed: {checks}")
            check_memory(cap)
            write_json(output, {
                "schema": "quant.frost-mf.colab-prep.v1",
                "script": "scripts/colab_prep/frost_calib_stream_and_mf_oracle.py",
                "script_sha256": digest(__file__),
                "ram_cap_gib": gib,
                "measured_dry_run_rss_mib": peak_rss() / MIB,
                "measured_dry_run_tracemalloc_mib": tracemalloc.get_traced_memory()[1] / MIB,
                "exact_integer_oracle_parity_checks": checks,
                "dry_run_scope": "synthetic decoded fields, n-gram gather, layer checkpoint and resume",
                "provenance": "Independent Python from supplied deep-dives and MIT Tundra concepts. "
                "MF fixtures for personal non-commercial lab evaluation. Zero AGPL source bundled.",
                "pilot_inputs": "Local raw n-gram shards, sorted uint64 LE row indices, "
                "per-layer routed JSONL captures and optional context files",
                "checkpoint_layout": "Per expert: width float64 LE alpha values, then width migrated diagonal values",
                "pilot_commands": {
                    "gather": "gather gather.json gathered.bin",
                    "calibrate": "calibrate captures.json checkpoint_dir",
                },
                "pilot_config_keys": {
                    "gather": ["shards", "row_bytes", "indices"],
                    "calibrate": ["experts", "width", "mode", "layers"],
                    "layer": ["records", "context (optional)"],
                },
                "pilot_gpu_count": 1,
                "ready_for_s4_colab": True,
                "cu_used": 0.0,
            }, cap)
    finally:
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ram-cap-gib", type=float, default=16.0)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest", help="run bounded fixtures and publish receipt")
    manifest.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    gather = commands.add_parser("gather", help="gather sorted n-gram rows from raw shards")
    gather.add_argument("config", type=Path)
    gather.add_argument("output", type=Path)
    calibration = commands.add_parser("calibrate", help="stream or resume layer calibration")
    calibration.add_argument("config", type=Path)
    calibration.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "manifest":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prepare_manifest(args.output, args.ram_cap_gib)
        return
    with memory_budget(args.ram_cap_gib) as cap:
        config = json.loads(args.config.read_text())
        base = args.config.parent
        if args.command == "gather":
            run_gather(config, base, args.output, cap)
        else:
            layers = (
                (base / layer["records"], base / layer["context"] if "context" in layer else None)
                for layer in config["layers"]
            )
            calibrate_layers(layers, args.output, config["experts"], config["width"], config["mode"], cap)


if __name__ == "__main__":
    main()
