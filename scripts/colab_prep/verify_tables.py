"""Verify JSON receipts or summary tables (a list of receipts or {"rows": [...]})."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .colab_packing_npo_metrics import SCHEMA_VERSION, TELEMETRY_KEY
else:
    from colab_packing_npo_metrics import SCHEMA_VERSION, TELEMETRY_KEY


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    _check(type(value) in (int, float) and math.isfinite(value), "expected a finite number")
    return value


def _close(actual, expected, message):
    _check(math.isclose(_number(actual), _number(expected), rel_tol=0, abs_tol=1e-12), message)


def _log_mass(value):
    if value is None:
        return 0.0
    _check(_number(value) <= 0, "positive log probability")
    return math.exp(value)


def _finite_tree(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item)
    elif type(value) in (int, float):
        _number(value)


def verify_receipt(receipt):
    """Raise on missing or inconsistent telemetry. Return True on success."""
    metrics = receipt[TELEMETRY_KEY]
    _finite_tree(receipt)
    _check(type(metrics["schema_version"]) is int and metrics["schema_version"] == SCHEMA_VERSION,
           "unsupported telemetry schema")
    packing = metrics["packing"]
    packed, padded = packing["packed_tokens"], packing["padded_tokens"]
    _check(type(packed) is int and type(padded) is int and packed > 0 and padded > 0,
           "expected positive integer token counts")
    ratio = packing["packed_vs_padded_ratio"]
    _close(ratio, padded / packed, "packing ratio mismatch")
    claimed = packing["claims_1_5x"]
    _check(type(claimed) is bool and (not claimed or 2 * padded >= 3 * packed),
           "packing efficiency claim below 1.5x")
    for flag in ("cross_boundary_attention_leakage", "cross_boundary_label_shift_leakage"):
        _check(packing[flag] is False, f"{flag} must be false")
    forgetting = metrics["forgetting"]
    for key in ("base_ppl", "post_ppl", "base_ppl_calibrated", "post_ppl_calibrated"):
        _check(_number(forgetting[key]) >= 1, f"{key} must be at least one")
    for key in ("base_temperature", "post_temperature"):
        _check(_number(forgetting[key]) > 0, f"{key} must be positive")
    _check(type(forgetting["temperature_calibrated"]) is bool, "missing calibration status")
    _close(forgetting["dPPL"], forgetting["post_ppl"] - forgetting["base_ppl"], "dPPL mismatch")
    _close(forgetting["dPPL*"], forgetting["post_ppl_calibrated"] - forgetting["base_ppl_calibrated"],
           "calibrated dPPL mismatch")
    _close(forgetting["sharpening_gap"], forgetting["dPPL"] - forgetting["dPPL*"], "sharpening gap mismatch")
    if not forgetting["temperature_calibrated"]:
        for model in ("base", "post"):
            _close(forgetting[f"{model}_temperature"], 1.0, "uncalibrated temperature mismatch")
            _close(forgetting[f"{model}_ppl_calibrated"], forgetting[f"{model}_ppl"],
                   "uncalibrated perplexity mismatch")
    trace = metrics["logprobs"]
    ids, values = trace["topk_token_ids"], trace["topk_logprobs"]
    _check(isinstance(ids, list) and isinstance(values, list) and len(ids) == len(values)
           and all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids),
           "invalid top-k trace")
    mass = math.fsum([*map(_log_mass, values), _log_mass(trace["tail_logprob"])])
    _close(mass, 1.0, "top-k and tail probability mass mismatch")
    return True


def verify_table(table):
    rows = table["rows"] if isinstance(table, dict) else table
    _check(isinstance(rows, list) and rows, "summary table must have rows")
    return all(verify_receipt(row) for row in rows)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        _check(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
            if isinstance(data, list) or isinstance(data, dict) and "rows" in data:
                verify_table(data)
            else:
                verify_receipt(data)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            print(f"FAIL {path} — {exc}")
            return 1
        print(f"PASS {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
