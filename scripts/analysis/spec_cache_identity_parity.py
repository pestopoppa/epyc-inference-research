#!/usr/bin/env python3
"""Synthetic, offline cache and PLE/MTP boundary regression corpus.

This is a deterministic contract model, not inference or evidence about a kernel.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[2] / "data/2026-12-16/SPEC-CACHE-IDENTITY-AND-PARITY-CORPUS-1.json"


def quantize(source, dim, batch, dtype):
    """Use a deterministic stand-in whose output depends on every input."""
    return (source, dim, batch, dtype, sum((i * 17 + len(source)) % 127 for i in range(dim)) % 65521)


def cache_trace(key_fields, requests):
    cache = {}
    mismatches = []
    names = ("source_id", "dim", "batch_len", "quant_dtype")
    for request in requests:
        fields = dict(zip(names, request, strict=True))
        key = tuple(fields[name] for name in key_fields)
        actual = cache.setdefault(key, quantize(*request))
        expected = quantize(*request)
        if actual != expected:
            mismatches.append({"request": fields, "cached": list(actual), "expected": list(expected)})
    return mismatches


def run_sequence(tokens, chunk, drift=None):
    """Token-ordered recurrent and KV model with a PLE-style signed clamp."""
    recurrent = 0
    kv = []
    logits = []
    for start in range(0, len(tokens), chunk):
        for position, token in enumerate(tokens[start:start + chunk], start):
            gate = max(abs(token), 1) * (1 if token >= 0 else -1)
            recurrent = (recurrent * 31 + token * 7 + gate + position) % 1000003
            if drift == "state" and position == 3:
                recurrent += 1
            kv.append((position, token, recurrent))
            logit = (recurrent * 13 + token) % 1000003
            if drift == "logit" and position == 3:
                logit += 1
            logits.append(logit)
    return {"logits": logits, "recurrent": recurrent, "kv": kv}


def differences(reference, candidate):
    return [field for field in ("logits", "recurrent", "kv") if reference[field] != candidate[field]]


def fresh_result(drift=None):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    if drift:
        command.extend(["--drift", drift])
    return json.loads(subprocess.check_output(command, text=True))


def corpus():
    requests = [("sx_norm", 1024, 1, "q8"), ("imma_sc", 1024, 1, "q8"),
                ("sx_norm", 2048, 1, "q8"), ("sx_norm", 2048, 2, "q8"),
                ("sx_norm", 2048, 2, "q4")]
    cases = []

    def record(name, observed, expected):
        cases.append({"name": name, "expected": expected, "observed": observed,
                      "verdict": "pass" if observed == expected else "fail"})

    for name, fields, expected in (
        ("batch_only_collision", ("batch_len",), True),
        ("source_only_collision", ("source_id",), True),
        ("joint_identity_clean", ("source_id", "dim", "batch_len", "quant_dtype"), False),
    ):
        record(name, bool(cache_trace(fields, requests)), expected)
    tokens = [0, -2, 4, 1, -3, 5, 2, 7, -1]
    baseline = run_sequence(tokens, 1)
    record("batch_one_vs_verify", differences(baseline, run_sequence(tokens, 4)), [])
    record("verify_logit_drift", differences(baseline, run_sequence(tokens, 4, "logit")), ["logits"])
    record("verify_state_drift", differences(baseline, run_sequence(tokens, 4, "state")), ["logits", "recurrent", "kv"])
    record("prefill_chunk_invariance", differences(run_sequence(tokens, 2), run_sequence(tokens, 8)), [])
    first, second = fresh_result(), fresh_result()
    record("fresh_process_long_context", differences(first, second), [])
    record("fresh_process_planted_drift", differences(first, fresh_result("logit")), ["logits"])
    return {"suite": "SPEC-CACHE-IDENTITY-AND-PARITY-CORPUS-1", "scope": "synthetic offline contract; not model or kernel inference", "numeric_policy": "exact integer equality", "cases": cases,
            "verdict": "pass" if cases and all(c["verdict"] == "pass" for c in cases) else "fail"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--drift", choices=["state", "logit"])
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_sequence([((i * 37) % 23) - 11 for i in range(4096)], 127, args.drift)))
        return
    result = corpus()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["verdict"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
