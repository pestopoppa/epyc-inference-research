"""Offline bounded integer replay and numerical gates for kernel rewrites."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import islice, product
from time import perf_counter

import numpy as np

_logger = logging.getLogger(__name__)
_FRACTION_BITS = {"bf16": 7, "fp16": 10}
WordTransform = Callable[[np.ndarray], np.ndarray]


def round_fp32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round to nearest even, preserving sign and quieting NaNs."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, (bits >> 16).astype(np.uint16) | 0x40, rounded)


def _decode_words(words: np.ndarray, format: str) -> np.ndarray:
    if format == "bf16":
        return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return words.view(np.float16).astype(np.float64)


def _ordered_words(words: np.ndarray) -> np.ndarray:
    """Map sign/magnitude encodings into monotone integer ranks, merging zeros."""
    sign = 1 << (words.dtype.itemsize * 8 - 1)
    magnitude = words & (sign - 1)
    return np.where(words & sign != 0, sign - magnitude, sign + magnitude)


def verify_exhaustive_16bit(
    format: str, reference: WordTransform, candidate: WordTransform, *,
    output_format: str | None = None,
) -> dict:
    """Compare raw uint16 outputs, including NaN payloads and signed zeros.

    Each transform receives all input words in ascending order. For a binary
    operation such as R7, a call covers one fixed value of the other operand.
    """
    started = perf_counter()
    fraction_bits = _FRACTION_BITS[format]
    output_format = format if output_format is None else output_format
    output_fraction_bits = _FRACTION_BITS[output_format]
    words = np.arange(65536, dtype=np.uint16)
    fraction_mask = (1 << fraction_bits) - 1
    fraction = words & fraction_mask
    exponent = words & (0x7FFF ^ fraction_mask)
    special = exponent == (0x7FFF ^ fraction_mask)
    zero = (words & 0x7FFF) == 0
    negative = words >= 0x8000
    inf = special & (fraction == 0)
    nan = special & (fraction != 0)
    quiet = (fraction & (1 << (fraction_bits - 1))) != 0
    categories = {
        "normal": (exponent != 0) & ~special,
        "subnormal": (exponent == 0) & ~zero,
        "+zero": zero & ~negative,
        "-zero": zero & negative,
        "+inf": inf & ~negative,
        "-inf": inf & negative,
        "qnan": nan & quiet,
        "snan": nan & ~quiet,
    }
    try:
        # Own both output arrays so callbacks cannot overwrite a prior result.
        expected = np.array(reference(words.copy()), copy=True)
        actual = np.array(candidate(words.copy()), copy=True)
        if any(out.shape != words.shape or out.dtype != np.uint16 for out in (expected, actual)):
            raise ValueError("transforms must return 65536 uint16 words")
    except Exception as error:
        _logger.debug("16-bit replay failed", exc_info=True)
        return {"verdict": "FAIL", "reason": str(error), "elapsed_seconds": perf_counter() - started}

    mismatch = expected != actual
    finite_limit = 0x7FFF ^ ((1 << output_fraction_bits) - 1)
    finite = ((expected & 0x7FFF) < finite_limit) & ((actual & 0x7FFF) < finite_limit)
    ulp = np.zeros(words.size, dtype=np.int32)
    absolute = np.zeros(words.size)
    ulp[finite] = np.abs(
        _ordered_words(expected[finite]).astype(np.int32)
        - _ordered_words(actual[finite]).astype(np.int32)
    )
    absolute[finite] = np.abs(
        _decode_words(expected[finite], output_format)
        - _decode_words(actual[finite], output_format)
    )

    def summarize(mask: np.ndarray) -> dict:
        indices = np.flatnonzero(mask & mismatch)
        first = None
        if indices.size:
            i = indices[0]
            first = {"input": int(words[i]), "reference": int(expected[i]), "candidate": int(actual[i])}
        return {
            "count": int(np.count_nonzero(mask)),
            "mismatches": int(indices.size),
            "nonfinite_mismatches": int(np.count_nonzero(mask & mismatch & ~finite)),
            "worst_ulp": int(ulp[mask & finite].max(initial=0)),
            "worst_abs_error": float(absolute[mask & finite].max(initial=0)),
            "first_counterexample": first,
        }

    return {
        "verdict": "FAIL" if mismatch.any() else "PASS",
        "format": format,
        "output_format": output_format,
        **summarize(np.ones(words.size, dtype=bool)),
        "categories": {name: summarize(mask) for name, mask in categories.items()},
        "elapsed_seconds": perf_counter() - started,
    }


@dataclass(frozen=True)
class KernelEquivalenceContract:
    """Machine-word semantics and loop preconditions.

    Buffer regions are (byte address, byte length) pairs. Loop bounds are
    inclusive for the admissible trip counts, which must be stride multiples.
    """

    bit_width: int
    signed: bool
    overflow: str
    alignment: int
    non_aliasing: bool
    loop_bounds: tuple[int, int]
    loop_multiple: int = 1


@dataclass(frozen=True)
class BitVectorRewriteLemma:
    """Two word expressions over named inputs and optional finite domains.

    Expressions are int literals, variable names, or (opcode, lhs, rhs) tuples.
    The verifier checks the local rewrite under the declared preconditions.
    """

    variables: tuple[str, ...]
    reference: tuple | str | int
    candidate: tuple | str | int
    domains: tuple[Iterable[int], ...] | None = None


def verify_integer_loop_contract(
    contract: KernelEquivalenceContract, lemma: BitVectorRewriteLemma, *,
    trip_count: int, regions: tuple[tuple[int, int], ...] = (),
    max_vectors: int = 65536,
) -> dict:
    """Replay explicit domains, small full domains, or word-boundary vectors.

    A boundary-only PASS reports that scope explicitly. Arithmetic is checked
    at every intermediate node, even when both expressions would fault.
    """
    checked = 0
    coverage = None
    counterexample = None
    try:
        width = contract.bit_width
        alignment = contract.alignment
        lower, upper = contract.loop_bounds
        multiple = contract.loop_multiple
        if (
            any(type(n) is not int for n in (width, alignment, lower, upper, multiple,
                                            trip_count, max_vectors))
            or type(contract.signed) is not bool
            or type(contract.non_aliasing) is not bool
            or not 1 <= width <= 64
            or contract.overflow not in ("no_overflow", "wrap")
            or alignment < 1 or alignment & (alignment - 1)
            or not 0 <= lower <= trip_count <= upper
            or multiple < 1 or trip_count % multiple
            or max_vectors < 1
        ):
            raise ValueError("invalid contract or loop bounds")
        end = 0
        for address, length in sorted(regions):
            if (
                type(address) is not int or type(length) is not int
                or address < 0 or length <= 0 or address % alignment
                or (contract.non_aliasing and address < end)
            ):
                raise ValueError("invalid alignment, extent, or non-aliasing")
            end = address + length

        modulus = 1 << width
        minimum = -(modulus // 2) if contract.signed else 0
        maximum = minimum + modulus - 1
        names = lemma.variables
        if not names or any(not isinstance(name, str) or not name for name in names) or (
            len(set(names)) != len(names)
        ):
            raise ValueError("invalid lemma variables")

        def word(value: int) -> int:
            if minimum <= value <= maximum:
                return value
            if contract.overflow == "wrap":
                return (value - minimum) % modulus + minimum
            raise OverflowError("signed overflow" if contract.signed else "unsigned overflow")

        def evaluate(expression, inputs: dict[str, int]) -> int:
            if type(expression) is int:
                if minimum <= expression <= maximum:
                    return expression
                raise ValueError("literal outside word range")
            if isinstance(expression, str):
                return inputs[expression]
            op, left, right = expression
            lhs = evaluate(left, inputs)
            rhs = evaluate(right, inputs)
            match op:
                case "add":
                    return word(lhs + rhs)
                case "sub":
                    return word(lhs - rhs)
                case "mul":
                    return word(lhs * rhs)
                case "and":
                    return lhs & rhs
                case "or":
                    return lhs | rhs
                case "xor":
                    return lhs ^ rhs
                case "shl" | "shr" | "lshr":
                    if not 0 <= rhs < width:
                        raise ValueError("shift count outside word width")
                    if op == "shl":
                        if contract.signed and contract.overflow == "no_overflow" and lhs < 0:
                            raise ValueError("negative signed left shift")
                        return word(lhs << rhs)
                    if op == "lshr" and rhs:
                        return (lhs % modulus) >> rhs
                    return lhs >> rhs
                case "div" | "rem":
                    if rhs == 0:
                        raise ZeroDivisionError("division by zero")
                    quotient = abs(lhs) // abs(rhs)
                    if (lhs < 0) != (rhs < 0):
                        quotient = -quotient
                    checked_quotient = word(quotient)
                    return checked_quotient if op == "div" else lhs - quotient * rhs
                case _:
                    raise ValueError(f"unsupported opcode {op!r}")

        if lemma.domains is not None:
            domains = tuple(tuple(islice(domain, max_vectors + 1)) for domain in lemma.domains)
            coverage = "explicit_domains"
            if len(domains) != len(names) or any(
                not domain or any(type(n) is not int or not minimum <= n <= maximum for n in domain)
                for domain in domains
            ):
                raise ValueError("invalid explicit domains")
        elif width <= 8:
            domains = (range(minimum, maximum + 1),) * len(names)
            coverage = "exhaustive"
        else:
            boundary = sorted({
                n for n in (minimum, minimum + 1, -1, 0, 1, width - 1, width, maximum - 1, maximum)
                if minimum <= n <= maximum
            })
            domains = (boundary,) * len(names)
            coverage = "boundary"

        if math.prod(map(len, domains)) > max_vectors:
            raise ValueError("vector budget exceeded")
        for vector in product(*domains):
            inputs = dict(zip(names, vector, strict=True))
            counterexample = {"inputs": inputs}
            checked += 1
            for side, expression in (("reference", lemma.reference), ("candidate", lemma.candidate)):
                counterexample["side"] = side
                counterexample[side] = evaluate(expression, inputs)
            del counterexample["side"]
            if counterexample["reference"] != counterexample["candidate"]:
                raise ValueError("rewrite mismatch")
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        return {"verdict": "FAIL", "coverage": coverage, "checked_vectors": checked,
                "reason": str(error), "counterexample": counterexample}
    return {"verdict": "PASS", "coverage": coverage, "checked_vectors": checked,
            "counterexample": None}


def _real_array(value) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError("expected a real numeric array")
    array = array.astype(np.float64)
    if not array.size or not np.isfinite(array).all():
        raise ValueError("expected nonempty finite values")
    return array


def _fp64_errors(value: np.ndarray, reference: np.ndarray) -> dict:
    absolute = np.abs(value - reference)
    peak = float(absolute.max())
    # Scale before squaring to avoid overflow and underflow in RMSE.
    rmse = peak * float(np.sqrt(np.mean((absolute / peak) ** 2))) if peak else 0.0
    # At an exact zero, report absolute error in the relative metric.
    relative = absolute / np.where(reference == 0, 1.0, np.abs(reference))
    lhs = _ordered_words(value.view(np.uint64))
    rhs = _ordered_words(reference.view(np.uint64))
    ulp = np.maximum(lhs, rhs) - np.minimum(lhs, rhs)
    return {"max_abs": peak, "rmse": rmse, "max_rel": float(relative.max()),
            "max_ulp": int(ulp.max())}


def evaluate_fp64_oracle_ceiling(
    reference_fn: Callable[..., np.ndarray], inputs: tuple,
    eager_baseline, candidate, *, tol: float = 0.0,
) -> dict:
    """Evaluate the supplied FP64 operation and gate all four error metrics.

    The reference callable receives finite float64 copies and must return FP64.
    Outputs must have identical shapes. ULP distances use FP64 encoding ranks.
    """
    try:
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            reference = np.asarray(reference_fn(*(_real_array(value) for value in inputs)))
            if reference.dtype != np.float64:
                raise ValueError("reference callable must return FP64")
            reference = _real_array(reference)
            eager = _real_array(eager_baseline)
            actual = _real_array(candidate)
            if eager.shape != reference.shape or actual.shape != reference.shape:
                raise ValueError("output shape mismatch")
            baseline_errors = _fp64_errors(eager, reference)
            candidate_errors = _fp64_errors(actual, reference)
            # Compare exact ratios of the reported metrics to avoid rounding
            # integer ULP counts or overflowing a floating-point ceiling.
            numerator, denominator = float(tol).as_integer_ratio()
            exceeded = []
            for key, baseline_error in baseline_errors.items():
                base_num, base_den = baseline_error.as_integer_ratio()
                cand_num, cand_den = candidate_errors[key].as_integer_ratio()
                if cand_num * base_den * denominator > base_num * cand_den * (numerator + denominator):
                    exceeded.append(key)
    except Exception as error:
        _logger.debug("FP64 oracle evaluation failed", exc_info=True)
        return {"verdict": "FAIL", "reason": str(error)}
    return {"verdict": "FAIL" if exceeded else "PASS", "tol": float(tol),
            "eager_baseline_errors": baseline_errors, "candidate_errors": candidate_errors,
            "exceeded_metrics": exceeded}


def emit_accumulator_precision_receipt(
    lengths: Iterable[int] = (3, 30, 300, 3000), *,
    accumulator_precision: str = "fp32",
) -> dict:
    """Replay a deterministic cancellation fixture for reductions and dots.

    Products are formed in FP32 before accumulation. Every addition is rounded
    to the declared accumulator format with round-to-nearest-even.
    """
    lengths = sorted(set(lengths))
    formats = ("fp32", "fp16", "bf16")
    if accumulator_precision not in formats or not lengths or any(
        type(length) is not int or length < 1 for length in lengths
    ):
        raise ValueError("expected a known accumulator precision and positive integer lengths")

    terms = np.resize(np.array([1.0, 2.0**-12, -1.0], dtype=np.float32), lengths[-1])
    rows = []
    for operation, values in (("reduction", terms), ("dot_product", terms * np.float32(0.5))):
        fp32 = np.cumsum(values, dtype=np.float32)
        fp16 = np.cumsum(values.astype(np.float16), dtype=np.float16)
        bf16 = np.empty_like(values)
        total = np.float32(0)
        for i, value in enumerate(values):
            bits = int((total + value).view(np.uint32))
            rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
            total = np.uint32(rounded).view(np.float32)
            bf16[i] = total
        for length in lengths:
            reference = float(np.sum(values[:length], dtype=np.float64))
            outputs = {name: float(path[length - 1])
                       for name, path in zip(formats, (fp32, fp16, bf16), strict=True)}
            errors = {name: abs(value - reference) for name, value in outputs.items()}
            rows.append({
                "operation": operation,
                "length": length,
                "fp64_reference": reference,
                "sum_abs_terms": float(np.sum(np.abs(values[:length]), dtype=np.float64)),
                "outputs": outputs,
                "absolute_error": errors,
                "drift_from_fp32": {name: outputs[name] - outputs["fp32"] for name in formats[1:]},
                "declared_path_within_fp32_ceiling": errors[accumulator_precision] <= errors["fp32"],
            })
    return {
        "schema": "epyc.ak_accumulator_precision_receipt.v1",
        "accumulator_provenance": {
            "declared_precision": accumulator_precision,
            "input_precision": "fp32",
            "product_precision": "fp32",
            "reference_precision": "fp64",
            "rounding": "nearest_even_per_add",
            "reduction_order": "sequential",
        },
        "rows": rows,
        "verdict": "PASS" if all(row["declared_path_within_fp32_ceiling"] for row in rows) else "FAIL",
    }
