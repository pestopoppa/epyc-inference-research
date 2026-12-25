"""Offline one-pass routed-weight oracle for DS41F-1214 AD-MXFP4.

Replay uses consecutive plain-decode rows from each sample, in disjoint
full-width windows. One weight read per (layer, expert) per step is assumed.
The model excludes dense/shared weights, routing, attention, state, compute,
PCIe and synchronization. NUMA charges bytes to their memory home node.
"""
import argparse
import json
import struct
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

WIDTHS = (1, 2, 4, 8)
LAYERS, EXPERTS, TOP_K = 40, 384, 6
HIDDEN, INTERMEDIATE = 5120, 2304
BLOCK_WEIGHTS, BLOCK_BYTES = 32, 17
EXPERT_BYTES = 3 * HIDDEN * INTERMEDIATE // BLOCK_WEIGHTS * BLOCK_BYTES
NODE_BPS = 115_000_000_000  # Equal-share scenario from ~460 GB/s socket.
SECOND_NS = 1_000_000_000
ROW = struct.Struct("<IIIHBB")
ROUTE = struct.Struct(f"<{LAYERS * TOP_K}h")
TRACE_MODEL = {
    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf": "DS41F-1017",
    "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf": "DS41F-1214",
}
DEFAULT_TRACES = Path(
    "/mnt/raid0/llm/epyc-inference-research/data/ds41-verify-20261204/traces"
)


def decimal(value):
    return round(float(value), 6)


def placement_row(weight_bytes, width, nodes):
    """Balanced streaming on the selected nodes, or concentration on one."""
    if nodes not in (1, 2, 4) or weight_bytes % nodes:
        raise ValueError("placement requires exactly divisible bytes and 1, 2 or 4 nodes")
    node_bytes = [0] * (4 - nodes) + [weight_bytes // nodes] * nodes
    return {
        "bytes_by_node": node_bytes,
        "floor_ms": decimal(Fraction(max(node_bytes) * 1000, NODE_BPS)),
        "ceiling_tok_s": decimal(Fraction(width * NODE_BPS, max(node_bytes))),
    }


def analytical_table():
    rows = []
    for width in WIDTHS:
        minimum = LAYERS * TOP_K
        maximum = LAYERS * min(EXPERTS, TOP_K * width)
        rows.append({
            "width": width,
            "cases": {
                case: {
                    "layer_expert_union": union,
                    "routed_bytes": union * EXPERT_BYTES,
                    "placements": {
                        str(nodes): placement_row(union * EXPERT_BYTES, width, nodes)
                        for nodes in (1, 2, 4)
                    },
                }
                for case, union in (("identical_routes", minimum), ("maximal_union", maximum))
            },
        })
    return rows


def read_trace(shard):
    """Read saved RT10 v1 payloads and verify their manifest digests."""
    manifest = json.loads((shard / "routing_trace.json").read_text())
    model = TRACE_MODEL.get(manifest["model"])
    expected = [(i, EXPERTS, TOP_K, "int16") for i in range(LAYERS)]
    layout = [
        (layer["layer"], layer["n_experts"], layer["top_k"], layer["id_dtype"])
        for layer in manifest["layers"]
    ]
    if (
        model is None or manifest["schema"] != "epyc.moe.routing_trace.v1"
        or manifest["arch"] != "deepseek41" or layout != expected
        or manifest["ids"]["dtype"] != "int16"
    ):
        raise ValueError("unsupported model or routing layout")
    rows = (shard / "routing_trace.rows.bin").read_bytes()
    ids = (shard / "routing_trace.ids.i16").read_bytes()
    hashes = [sha256(payload).hexdigest() for payload in (rows, ids)]
    if hashes != [manifest["rows_sha256"], manifest["ids"]["sha256"]]:
        raise ValueError("trace digest mismatch")
    if len(rows) % ROW.size or len(ids) != len(rows) // ROW.size * ROUTE.size:
        raise ValueError("inconsistent trace dimensions")

    samples = {}
    seen = set()
    for (sample, pos, _, block, phase, accepted), route in zip(
        ROW.iter_unpack(rows), ROUTE.iter_unpack(ids), strict=True
    ):
        if (sample, pos) in seen or phase not in (0, 1):
            raise ValueError("duplicate position or unknown phase")
        seen.add((sample, pos))
        if phase == 0:
            continue
        if block != 1 or accepted != 255:
            raise ValueError("replay requires plain decode")
        layers = tuple(frozenset(route[i:i + TOP_K]) for i in range(0, len(route), TOP_K))
        if any(len(layer) != TOP_K or min(layer) < 0 or max(layer) >= EXPERTS
               for layer in layers):
            raise ValueError("invalid expert IDs")
        samples.setdefault(sample, {})[pos] = layers
    if not samples:
        raise ValueError("trace contains no decode rows")
    routes = []
    for sample in samples.values():
        positions = sorted(sample)
        if positions[-1] - positions[0] + 1 != len(positions):
            raise ValueError("gap in decode positions")
        routes.append([sample[pos] for pos in positions])
    return model, {"rows_sha256": hashes[0], "ids_sha256": hashes[1]}, routes


def replay_table(samples):
    rows = []
    for width in WIDTHS:
        unions = []
        discarded = 0
        for sample in samples:
            discarded += len(sample) % width
            for start in range(0, len(sample) - width + 1, width):
                window = sample[start:start + width]
                unions.append(sum(len(set.union(set(), *layer))
                                  for layer in zip(*window, strict=True)))
        total_bytes = sum(unions) * EXPERT_BYTES
        tokens = width * len(unions)
        rows.append({
            "width": width,
            "steps": len(unions),
            "tokens": tokens,
            "discarded_tail_tokens": discarded,
            "total_routed_bytes": total_bytes,
            "mean_routed_bytes_per_step": decimal(Fraction(total_bytes, len(unions)))
            if unions else None,
            "min_layer_expert_union": min(unions, default=None),
            "max_layer_expert_union": max(unions, default=None),
            "total_bytes_by_node": {
                str(n): [0] * (4 - n) + [total_bytes // n] * n for n in (1, 2, 4)
            },
            "ceiling_tok_s": {
                str(n): decimal(Fraction(tokens * n * NODE_BPS, total_bytes))
                if unions else None for n in (1, 2, 4)
            },
        })
    return rows


def decode_p05(start_ns, end_ns, commits, *, truncated=False):
    """Count outer committed output tokens in full [start, end) one-second bins.

    Supply (timestamp_ns, token_count) events from one stream and an explicit
    observation interval after prefill. Keep empty bins, drop a partial last
    bin, and use the empirical nearest-rank p05. Flag truncated observations.
    """
    if any(type(value) is not int for value in (start_ns, end_ns)) or end_ns <= start_ns:
        raise ValueError("invalid observation interval")
    bins = [0] * ((end_ns - start_ns) // SECOND_NS)
    previous = start_ns
    dropped = 0
    for timestamp, tokens in commits:
        if (type(timestamp) is not int or type(tokens) is not int or tokens <= 0
                or not previous <= timestamp < end_ns):
            raise ValueError("invalid commit event")
        previous = timestamp
        index = (timestamp - start_ns) // SECOND_NS
        if index < len(bins):
            bins[index] += tokens
        else:
            dropped += tokens
    rank = (len(bins) + 19) // 20
    return {
        "window_tok_s": bins,
        "p05_tok_s": sorted(bins)[rank - 1] if bins else None,
        "partial_tail_ns": (end_ns - start_ns) % SECOND_NS,
        "partial_tail_tokens": dropped,
        "truncated": truncated,
    }


@dataclass(frozen=True)
class Trial:
    read_bytes: int
    correct: bool
    state_from: str | None = None


def check_controls(arms, *, byte_tolerance=0):
    """Screen paired held-out cases with measured CPU read bytes and exact hits.

    Require standalone superiority to both matched-read baselines. Compare
    same-prompt and permuted-state arms at matched reads. Flag a state shortcut
    when injection improves on standalone and outperforms the swapped state.
    Caller supplies predeclared byte tolerance, if any, and opaque case IDs.
    """
    names = {"standalone", "contiguous", "random", "same_state", "swapped_state"}
    if (set(arms) != names or type(byte_tolerance) is not int or byte_tolerance < 0):
        raise ValueError("invalid control design")
    cases = set(arms["standalone"])
    if len(cases) < 2 or any(set(arm) != cases for arm in arms.values()):
        raise ValueError("all arms must cover the same held-out cases")
    for arm in arms.values():
        for trial in arm.values():
            if (type(trial.read_bytes) is not int or trial.read_bytes <= 0
                    or type(trial.correct) is not bool):
                raise ValueError("each case requires measured bytes and a binary result")
    for name in ("standalone", "contiguous", "random"):
        if any(trial.state_from is not None for trial in arms[name].values()):
            raise ValueError("standalone and baselines must run without injected state")
    donors = [arms["swapped_state"][case].state_from for case in cases]
    if set(donors) != cases or any(
        arms["same_state"][case].state_from != case
        or arms["swapped_state"][case].state_from == case for case in cases
    ):
        raise ValueError("state donors must form a derangement of matched cases")

    mismatches = {
        control: sum(abs(arms[control][case].read_bytes - arms[target][case].read_bytes)
                     > byte_tolerance for case in cases)
        for control, target in (("contiguous", "standalone"), ("random", "standalone"),
                                ("swapped_state", "same_state"))
    }
    hits = {name: sum(trial.correct for trial in arm.values()) for name, arm in arms.items()}
    matched = not any(mismatches.values())
    shortcut = (hits["same_state"] > max(hits["standalone"], hits["swapped_state"])
                if matched else None)
    return {
        "cases_per_arm": len(cases),
        "hits": hits,
        "byte_mismatches": mismatches,
        "state_shortcut_detected": shortcut,
        "passes_screen": matched and not shortcut
        and hits["standalone"] > max(hits["random"], hits["contiguous"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES,
                        help="directory with code/ and prose/ RT10 shard directories")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name(
        "DS41F-NPS4-ORACLE-CEILING-RECEIPT.json"))
    args = parser.parse_args()
    traces = {}
    for domain in ("code", "prose"):
        for shard in sorted((args.traces / domain).glob("shard-*/routing_trace.json")):
            model, hashes, samples = read_trace(shard.parent)
            traces.setdefault(domain, []).append({
                "capture_model": model, "digests": hashes, "decode_samples": len(samples),
                "table": replay_table(samples),
            })
    receipt = {
        "schema": "ds41f.nps4.oracle_ceiling.v1",
        "target": "DeepSeek-V4.1-Flash-1214 AD-MXFP4",
        "model_evidence": "Tensor descriptors from all ten local AD-MXFP4 GGUF shards",
        "dimensions": {
            "routed_layers": LAYERS, "routed_experts": EXPERTS, "top_k": TOP_K,
            "hidden": HIDDEN, "expert_intermediate": INTERMEDIATE, "matrices_per_expert": 3,
            "mxfp4_block_weights": BLOCK_WEIGHTS, "mxfp4_block_bytes": BLOCK_BYTES,
            "bytes_per_layer_expert": EXPERT_BYTES,
        },
        "methodology": {
            "notes": ["intake-4501 w0b", "intake-4520 w1c"],
            "nps4": "Home-node bytes sum to routed payload; transfer floor is max(bytes_i/BW_i). "
                    "Placement scenarios assume balanced bytes on the active nodes.",
            "bandwidth": "115 GB/s per node is a scenario from the approximately 460 GB/s socket "
                         "figure in w0b. Historical 68.15 GB/s two-node NUMA-TP microbenchmark "
                         "has a different workload and is excluded from the ceiling.",
            "oracle": "W committed tokens for W verified rows, no bonus token. Union counts "
                      "each layer/expert once per step. Replay uses decode only, without "
                      "crossing sample boundaries. Rate is total tokens / total transfer floor.",
            "excluded_work": ["dense/shared weights", "cache/page effects", "routing", "attention",
                              "KV and state", "compute", "PCIe and synchronization"],
            "slow_tail": "Single endpoint stream, outer commit timestamps, fixed context/output "
                         "lengths, paired ABBA. Local convention: non-overlapping full 1-second "
                         "bins with zeros retained and nearest-rank p05. Track truncation, TTFT "
                         "and ITL separately; the notes leave detailed window conventions open.",
            "fusion_ablation": {
                "arms": ["baseline", "indexer_only", "bf16_fusion_only", "indexer_and_bf16_fusion"],
                "before_timing": "Require bit-identical full logits and fixed workload/placement",
                "collect": ["outer commit timestamps", "host indexer and routed compute",
                            "CPU waits for GPU", "GPU waits for CPU", "GPU compute and queue gaps",
                            "PCIe transfer bytes/duration", "synchronization and overlap"],
                "status": "unmeasured",
            },
            "surrogate_controls": "Held-out paired outcomes, standalone versus contiguous and "
                                  "random matched CPU-read baselines, same versus swapped state. "
                                  "For feature residual screens also retain zero predictor, swapped "
                                  "features and source R <= 0.50 gate; R definition unspecified.",
            "endpoint_and_surrogate_data": "No endpoint commit or paired surrogate data replayed",
        },
        "assumed_bandwidth_bytes_per_second_per_active_node": NODE_BPS,
        "analytical": analytical_table(),
        "routing_replays": traces,
    }
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
