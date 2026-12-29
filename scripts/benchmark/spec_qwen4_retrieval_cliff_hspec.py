#!/usr/bin/env python3
"""Build a locked MI210 sweep plan or audit its recorded captures, entirely offline.

The capture adapter receives one request per ABBA slot. Qwen4 requests carry
native prompt IDs for raw completion (no template, added BOS, or retokenization).
Record the verifier's emitted path in decode order. Use accepted=null for an
emitted token without an evaluated draft proposal (e.g. a bonus token). Dense
captures use attributed resident KV bytes and per-step device KV-write counters
for the same decode interval, excluding prefill and non-KV writes.
"""

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

TASK = "SPEC-QWEN4-RETRIEVAL-CLIFF-AND-HSPEC-AUDIT-1"
CAPTURE_SCHEMA = "epyc.qwen4_cliff_hspec.capture.v1"
MANIFEST_SCHEMA = "epyc.qwen4_cliff_hspec.manifest.v1"
PRODUCTION_PORTS = frozenset({8000, 8070, 8074, 8083, 8090, 8099, 8100, 8102, 8197, 8198, 9000})
CONTEXTS = (8192, 16384, 32768, 65536)
CONCURRENCIES = (1, 4, 8)
DENSE_CONTEXT = 8192
BACKENDS = ("dflash2", "mtp")
LEGS = {
    "retrieval": (("dflash2", "mtp", "mtp", "dflash2"), "Qwen4-35B-A3B"),
    "dense": (("dflash2", "target_only", "target_only", "dflash2"), "Qwen3.8-27B Q8_0"),
}
BLOCKS = (1, 2, 3)
LAG_EDGES = (0, 1024, 4096, 16384, 32768, 65536)
LAG_LABELS = ("0-1K", "1K-4K", "4K-16K", "16K-32K", "32K-64K")
LAGS = (512, 2048, 2049, 3072, 6144, 12288, 24576, 49152)
WINDOW = 2048
CLIFF_THRESHOLD = 0.25
KV_RATIO_THRESHOLD = 1.10
WRITE_SHARE_THRESHOLD = 0.05

# These raw pieces were checked against both tokenizer-compat/tokenizer.json
# and the Qwen4-35B-A3B Q4_K_M GGUF vocabulary. Piece boundaries are intentional.
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
FIXTURES = {
    "codebase": {
        "header": (653, 25535, 15816, 198),  # " # Repository snapshot\n"
        "filler": (
            (653, 4536, 25, 5638, 6971, 198),  # " # module: storage.py\n"
            (727, 2706, 13786, 4702, 1590, 198, 257, 671, 6297, 652, 4702, 8, 198),
            (727, 3462, 13786, 4702, 11, 869, 1590, 198, 257, 9082, 7900, 60, 283, 869, 198),
            (727, 2708, 11198, 4406, 198, 257, 9082, 7191, 363, 198),
            (653, 17066, 1228, 198, 2138, 2706, 13786, 4702, 8, 606, 869, 198),
        ),
        "source": (198, 653, 6670, 20657, 4722, 10811, 25),  # Authoritative release marker
        "query": (198, 14122, 279, 25472, 314, 279, 62411, 4722, 10811, 6681, 13, 198, 38553, 25),
        "value": (76990, 49433, 24674, 435, 181549, 4677, 94892, 72730, 25659, 68905),
    },
    "retrieval": {
        "header": (653, 55853, 7189, 198),  # " # Retrieved records\n"
        "filler": (
            (13190, 25, 1785, 2552, 369, 45191, 13, 198),
            (13190, 25, 5638, 6672, 1542, 45071, 13, 198),
            (13190, 25, 9770, 57650, 513, 2420, 13, 198),
            (13190, 25, 21979, 4490, 7154, 1238, 264, 7383, 13, 198),
        ),
        "source": (198, 6670, 20657, 3150, 869, 25),  # Authoritative record value
        "query": (198, 14122, 279, 25472, 314, 279, 62411, 3150, 869, 6681, 13, 198, 4997, 25),
        "value": (65326, 39926, 54517, 14527, 52556, 50255, 70676, 166212, 33304),
    },
}


def validate_port(port):
    """Require an explicit experimental port before handing work to any adapter."""
    if type(port) is not int or port in PRODUCTION_PORTS or not 18300 <= port <= 18399:
        raise ValueError("port must be an experimental MI210 port (18300-18399)")
    return port


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def lag_bucket(lag):
    if lag is None:
        return "unmatched"
    _integer(lag, "lag")
    for upper, label in zip(LAG_EDGES[1:], LAG_LABELS, strict=True):
        if lag < upper:
            return label
    return "64K+"


def _digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _padding(filler, length):
    """Pack whole fixture lines and fill the remaining positions with newlines."""
    repeats, remainder = divmod(length, len(filler))
    cut = max((i + 1 for i in range(remainder) if filler[i] == 198), default=0)
    return filler * repeats + filler[:cut] + (198,) * (remainder - cut)


def build_prompt_suite():
    """Return exact native token sequences and the full manifest lock."""
    prompts = {}
    entries = []
    for context in CONTEXTS:
        for family, fixture in FIXTURES.items():
            value = fixture["value"]
            query = fixture["query"] + value[:3]
            filler = sum(fixture["filler"], ())
            for lag in LAGS:
                source_index = context - lag
                before = source_index - 3 - len(fixture["source"]) - len(fixture["header"])
                if before < 0:
                    continue
                after = lag - len(value[3:]) - len(query)
                prompt = (
                    fixture["header"] + _padding(filler, before) + fixture["source"] + value
                    + _padding(filler, after) + query
                )
                assert len(prompt) == context
                prompt_id = f"{family}-{context}-{lag}"
                entry = {
                    "id": prompt_id, "family": family, "context_tokens": context,
                    "lag_tokens": lag, "lag_bucket": lag_bucket(lag),
                    "source_token_index": source_index, "answer_token_index": context,
                    "answer_tokens": value[3:], "prompt_sha256": _digest(prompt),
                }
                entries.append(entry)
                prompts[prompt_id] = prompt
    body = {
        "schema": MANIFEST_SCHEMA, "tokenizer_sha256": TOKENIZER_SHA256,
        "context_tokens": CONTEXTS, "lag_edges": LAG_EDGES, "prompts": entries,
    }
    return {**body, "manifest_sha256": _digest(body)}, prompts


def manifest_summary(manifest):
    return {
        "manifest_sha": manifest["manifest_sha256"][:9],
        "tokenizer_sha": manifest["tokenizer_sha256"][:9],
        "context_tokens": list(CONTEXTS),
        "prompt_count": len(manifest["prompts"]),
        "prompts_by_context": dict(Counter(str(row["context_tokens"]) for row in manifest["prompts"])),
        "prompts_by_lag_bucket": dict(Counter(row["lag_bucket"] for row in manifest["prompts"])),
        "lag_bucket_shas": {
            label: _digest([row for row in manifest["prompts"] if row["lag_bucket"] == label])[:9]
            for label in LAG_LABELS
        },
    }


def _index_prefix(tokens):
    indexes = {}
    for size in (4, 3):
        indexes[size] = {tokens[end - size + 1:end + 1]: end
                         for end in range(size - 1, len(tokens))}
    return indexes


def _trace_distances(prefix, output, indexes):
    """Match the latest trailing 4-gram, falling back to a trailing 3-gram."""
    tail = prefix[-3:] + output
    offset = len(prefix) - len(prefix[-3:])
    generated = {4: {}, 3: {}}
    for end in range(len(prefix[-3:]), len(tail)):
        position = offset + end
        distance = None
        for size in (4, 3):
            if end + 1 < size:
                continue
            key = tail[end - size + 1:end + 1]
            latest = generated[size].get(key, indexes[size].get(key))
            if distance is None and latest is not None:
                distance = position - latest
            generated[size][key] = position
        yield distance


def retrieval_distances(prefix, output):
    prefix, output = tuple(prefix), tuple(output)
    return list(_trace_distances(prefix, output, _index_prefix(prefix)))


def _records(rows, key, expected, name):
    """Require complete, unique evidence for each requested cell."""
    found = {}
    for row in rows:
        identity = row.get(key)
        if identity not in expected or identity in found:
            raise ValueError(f"unexpected or duplicate {name}: {identity!r}")
        found[identity] = row
    if found.keys() != set(expected):
        raise ValueError(f"missing {name}: {set(expected) - found.keys()}")
    return found


def _trace_metrics(rows, manifest, prompts, indexes):
    entries = {entry["id"]: entry for entry in manifest["prompts"]}
    by_prompt = _records(rows, "prompt_id", entries, "prompt")
    counts = {}
    exact_answers = Counter()
    for prompt_id, row in by_prompt.items():
        entry = entries[prompt_id]
        context = entry["context_tokens"]
        trace = row.get("trace", [])
        if len(trace) != len(entry["answer_tokens"]):
            raise ValueError(f"{prompt_id}: trace must contain one event per requested output token")
        output = tuple(_integer(event.get("target_token_id"), "target_token_id") for event in trace)
        exact_answers[context] += output == entry["answer_tokens"]
        distances = _trace_distances(prompts[prompt_id], output, indexes[prompt_id])
        for distance, event in zip(distances, trace, strict=True):
            if "accepted" not in event or (event["accepted"] is not None
                                          and type(event["accepted"]) is not bool):
                raise ValueError("accepted must be true, false, or null")
            by_context = counts.setdefault(context, Counter())
            accepted = event["accepted"]
            if accepted is None:
                continue
            labels = [lag_bucket(distance)]
            if distance is not None:
                labels.append("short" if distance <= WINDOW else "long")
            for label in labels:
                by_context[label, "proposed"] += 1
                by_context[label, "accepted"] += accepted
    return counts, exact_answers


def _acceptance_metrics(repeats):
    total = Counter()
    contexts = {}
    for context in CONTEXTS:
        counts = repeats[0][0][context] + repeats[1][0][context]
        short, long = _rate(counts, "short"), _rate(counts, "long")
        if not short["proposed"] or not long["proposed"]:
            raise ValueError(f"{context}: missing short or long draft proposals")
        total.update(counts)
        contexts[context] = {
            "lag_buckets": {label: _rate(counts, label)
                            for label in (*LAG_LABELS, "64K+", "unmatched")},
            "exact_answers": sum(repeat[1][context] for repeat in repeats),
            "short": short, "long": long,
        }
    short, long = _rate(total, "short"), _rate(total, "long")
    # Give each context equal weight. Longer prompts have more feasible long lags.
    matched = {
        label: statistics.mean(Fraction(cell[label]["accepted"], cell[label]["proposed"])
                               for cell in contexts.values())
        for label in ("short", "long")
    }
    if not matched["short"]:
        raise ValueError("retrieval cliff requires positive short acceptance")
    return {
        "by_context": contexts, "short": short, "long": long,
        "context_balanced_rates": {label: float(rate) for label, rate in matched.items()},
        "relative_drop": float(1 - matched["long"] / matched["short"]),
    }


def _rate(counts, label):
    accepted, proposed = counts[label, "accepted"], counts[label, "proposed"]
    return {"accepted": accepted, "proposed": proposed,
            "rate": accepted / proposed if proposed else None}


def analyze_dense_concurrency(rows, *, speculative=True):
    """Use observed resident cache bytes and measured per-step device writes."""
    for row in rows:
        _integer(row.get("np"), "np", 1)
    profiles = _records(rows, "np", CONCURRENCIES, "dense concurrency")
    result = {}
    for np in CONCURRENCIES:
        row = profiles[np]
        context = _integer(row.get("cached_tokens_per_sequence"), "cached_tokens_per_sequence", 1)
        if context != DENSE_CONTEXT:
            raise ValueError(f"dense capture requires {DENSE_CONTEXT} cached tokens per sequence")
        tokens = context * np
        drafter = _integer(row.get("drafter_kv_storage_bytes"), "drafter_kv_storage_bytes")
        target = _integer(row.get("target_kv_storage_bytes"), "target_kv_storage_bytes", 1)
        steps = []
        for step in row.get("steps", []):
            d_write = _integer(step.get("drafter_write_bytes"), "drafter_write_bytes")
            t_write = _integer(step.get("target_write_bytes"), "target_write_bytes")
            steps.append({
                "drafter_write_bytes": d_write, "target_write_bytes": t_write,
                "drafter_kv_write_share": d_write / (d_write + t_write) if d_write + t_write else None,
            })
        total_d = sum(step["drafter_write_bytes"] for step in steps)
        total_t = sum(step["target_write_bytes"] for step in steps)
        if not total_t or (not speculative and (drafter or total_d)):
            raise ValueError("missing target KV writes or unexpected drafter KV in target-only capture")
        result[np] = {
            "resident_tokens": tokens,
            "drafter_kv_storage_bytes": drafter, "target_kv_storage_bytes": target,
            "drafter_kv_bytes_per_token": drafter / tokens,
            "target_kv_bytes_per_token": target / tokens,
            "drafter_to_target_kv_ratio": drafter / target,
            "combined_to_target_kv_ratio": (drafter + target) / target,
            "drafter_write_bytes": total_d, "target_write_bytes": total_t,
            "drafter_kv_write_share": total_d / (total_d + total_t), "steps": steps,
        }
    return result


def _summary(values):
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    margin = 4.302652729696142 * stdev / math.sqrt(3)  # two-sided 95% t, df=2
    bootstrap = sorted(statistics.mean(draw) for draw in itertools.product(values, repeat=3))
    quantiles = statistics.quantiles(bootstrap, n=40, method="inclusive")
    return {
        "mean": mean, "sample_stdev": stdev, "spread": max(values) - min(values),
        "t_ci95": [mean - margin, mean + margin],
        "bootstrap_ci95": [quantiles[0], quantiles[-1]],
    }


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def paired_summary(pairs):
    """Summarize exactly three matched blocks and their A-minus-B differences."""
    if len(pairs) != len(BLOCKS) or any(
        not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(map(_finite, pair))
        for pair in pairs
    ):
        raise ValueError("three complete finite paired blocks required")
    left, right = zip(*pairs, strict=True)
    return {
        "blocks": len(BLOCKS), "a": _summary(left), "b": _summary(right),
        "a_minus_b": _summary([a - b for a, b in pairs]),
    }


def evaluate_triggers(relative_drop, drafter_to_target_kv_ratio, drafter_kv_write_share):
    if not all(map(_finite, (relative_drop, drafter_to_target_kv_ratio, drafter_kv_write_share))):
        raise ValueError("trigger metrics must be finite")
    if relative_drop > 1 or drafter_to_target_kv_ratio < 0 or not 0 <= drafter_kv_write_share <= 1:
        raise ValueError("trigger metrics out of range")
    cliff = relative_drop >= CLIFF_THRESHOLD
    bloat = (drafter_to_target_kv_ratio >= KV_RATIO_THRESHOLD
             and drafter_kv_write_share >= WRITE_SHARE_THRESHOLD)
    return {
        "verdict": "TRIGGER" if cliff or bloat else "NO_TRIGGER",
        "dspine2_lite": "TRIGGER" if cliff else "NO_TRIGGER",
        "hspec_lite": "TRIGGER" if bloat else "NO_TRIGGER",
        "retrieval_relative_drop": relative_drop, "retrieval_drop_threshold": CLIFF_THRESHOLD,
        "drafter_to_target_kv_ratio_np8": drafter_to_target_kv_ratio,
        "drafter_to_target_kv_ratio_threshold": KV_RATIO_THRESHOLD,
        "drafter_kv_write_share_np8": drafter_kv_write_share,
        "drafter_kv_write_share_threshold": WRITE_SHARE_THRESHOLD,
        "diagnostic_only": True, "colab_cu_spent": 0.0,
    }


def build_sweep_plan(port, manifest):
    validate_port(port)
    requests = []
    for leg, (arms, model) in LEGS.items():
        for block in BLOCKS:
            for slot, arm in enumerate(arms, 1):
                requests.append({
                    "id": f"{leg}-{block}-{slot}", "leg": leg, "block": block, "slot": slot,
                    "arm": arm, "model": model, "port": port, "capture_schema": CAPTURE_SCHEMA,
                    "manifest_sha256": manifest["manifest_sha256"],
                    "kernel": "v14.2.1", "gs_mode": "off",
                    **({"prompt_ids": tuple(row["id"] for row in manifest["prompts"]),
                        "temperature": 0, "seed": 42, "cache_prompt": False}
                       if leg == "retrieval" else
                       {"np": CONCURRENCIES, "context_tokens_per_sequence": DENSE_CONTEXT,
                        "draft_model": "DFlash2-Q8_0" if arm == "dflash2" else None}),
                })
    return requests


def _capture_retrieval(capture, manifest, prompts, indexes):
    metrics = _trace_metrics(capture.get("prompts", []), manifest, prompts, indexes)
    rows = capture.get("drafter_vram", [])
    for row in rows:
        _integer(row.get("context_tokens"), "context_tokens", 1)
    by_context = _records(rows, "context_tokens", CONTEXTS, "VRAM context")
    vram = {ctx: _integer(by_context[ctx].get("drafter_vram_bytes"), "drafter_vram_bytes")
            for ctx in CONTEXTS}
    return metrics, vram


def _block_report(block, records, manifest, prompts, indexes):
    retrieval, dense = {}, {}
    for arm, slots in (("dflash2", (1, 4)), ("mtp", (2, 3))):
        repeats = [_capture_retrieval(records[f"retrieval-{block}-{slot}"], manifest, prompts, indexes)
                   for slot in slots]
        retrieval[arm] = _acceptance_metrics([repeat[0] for repeat in repeats])
        vram = {ctx: statistics.mean(repeat[1][ctx] for repeat in repeats) for ctx in CONTEXTS}
        retrieval[arm]["drafter_vram_bytes"] = vram
        retrieval[arm]["drafter_vram_growth_bytes"] = {ctx: vram[ctx] - vram[CONTEXTS[0]]
                                                      for ctx in CONTEXTS}
    for arm, slots in (("dflash2", (1, 4)), ("target_only", (2, 3))):
        dense[arm] = [analyze_dense_concurrency(records[f"dense-{block}-{slot}"].get("profiles", []),
                                               speculative=arm == "dflash2") for slot in slots]
    return {"block": block, "retrieval": retrieval, "dense": dense}


def _audit(requests, captures, manifest, prompts):
    by_id = _records(captures, "id", {request["id"] for request in requests}, "ABBA slot")
    for request in requests:
        row = by_id[request["id"]]
        for field in ("capture_schema", "arm", "port", "manifest_sha256"):
            if row.get(field) != request[field]:
                raise ValueError(f"{request['id']}: capture {field} mismatch")
        validate_port(row["port"])
    indexes = {prompt_id: _index_prefix(prefix) for prompt_id, prefix in prompts.items()}
    blocks = [_block_report(block, by_id, manifest, prompts, indexes) for block in BLOCKS]
    retrieval = paired_summary([
        tuple(block["retrieval"][arm]["relative_drop"] for arm in BACKENDS) for block in blocks
    ])
    vram_growth = {
        ctx: paired_summary([
            tuple(block["retrieval"][arm]["drafter_vram_growth_bytes"][ctx] for arm in BACKENDS)
            for block in blocks
        ])
        for ctx in CONTEXTS
    }
    dense = {
        np: {
            metric: paired_summary([
                tuple(statistics.mean(repeat[np][metric] for repeat in block["dense"][arm])
                      for arm in ("dflash2", "target_only"))
                for block in blocks
            ])
            for metric in ("drafter_kv_bytes_per_token", "target_kv_bytes_per_token",
                           "drafter_to_target_kv_ratio", "drafter_kv_write_share")
        }
        for np in CONCURRENCIES
    }
    return {
        "task": TASK, "manifest_sha256": manifest["manifest_sha256"], "blocks": blocks,
        "retrieval_paired_dflash2_vs_mtp": retrieval,
        "drafter_vram_growth_paired_dflash2_vs_mtp": vram_growth,
        "dense_paired_dflash2_vs_target_only": dense,
        "decision": evaluate_triggers(retrieval["a"]["mean"],
                                      dense[8]["drafter_to_target_kv_ratio"]["a"]["mean"],
                                      dense[8]["drafter_kv_write_share"]["a"]["mean"]),
    }


def run_sweep(port, capture, *, manifest_sha256):
    """Call a supplied capture adapter, or replay saved captures through that boundary.

    The adapter receives (request, prompt_inputs). The latter maps prompt IDs to
    (prompt_token_ids, n_predict) for retrieval slots and is empty for dense slots.
    The returned record echoes id, capture_schema, arm, port and manifest_sha256.
    Retrieval records supply prompts[{prompt_id, trace}], where each trace event
    has target_token_id and accepted, and drafter_vram[{context_tokens,
    drafter_vram_bytes}] for resident memory attributed to the drafter alone.
    MTP tree captures supply the selected verifier path. Dense records supply
    profiles at all three concurrency levels.
    """
    validate_port(port)
    manifest, prompts = build_prompt_suite()
    if manifest_sha256 != manifest["manifest_sha256"]:
        raise ValueError("full SHA-256 manifest lock does not match the generated prompt suite")
    requests = build_sweep_plan(port, manifest)
    inputs = {entry["id"]: (prompts[entry["id"]], len(entry["answer_tokens"]))
              for entry in manifest["prompts"]}
    captures = [
        capture(request.copy(), inputs.copy() if request["leg"] == "retrieval" else {})
        for request in requests
    ]
    return _audit(requests, captures, manifest, prompts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest_command = commands.add_parser("manifest", help="emit the full SHA-256 prompt manifest")
    manifest_command.add_argument("--include-tokens", action="store_true")
    for name in ("plan", "audit"):
        command = commands.add_parser(name)
        command.add_argument("--port", type=int, required=True)
        if name == "audit":
            command.add_argument("--manifest-sha256", required=True)
            command.add_argument("--capture", type=Path, required=True, help="JSON array of captures")
    args = parser.parse_args(argv)
    try:
        if args.command == "manifest":
            manifest, prompts = build_prompt_suite()
            result = {**manifest, "token_ids": prompts} if args.include_tokens else manifest
        elif args.command == "plan":
            validate_port(args.port)
            manifest, _ = build_prompt_suite()
            result = build_sweep_plan(args.port, manifest)
        else:
            validate_port(args.port)
            rows = json.loads(args.capture.read_text(encoding="utf-8"))
            records = _records(rows, "id", {f"{leg}-{block}-{slot}"
                                            for leg in LEGS for block in BLOCKS
                                            for slot in range(1, 5)}, "ABBA slot")
            result = run_sweep(args.port, lambda request, _: records[request["id"]],
                               manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
