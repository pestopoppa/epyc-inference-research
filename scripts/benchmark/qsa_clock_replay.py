#!/usr/bin/env python3
"""Replay per-layer QSA page selections with a pinned-set CLOCK cache.

Input JSON: {"steps": [{"layers": [[page_id, ...], ...]}, ...]}.
Each layer has its own cache; page IDs are ordered as selected. A step protects
all hits before admitting misses, as a streaming attention resolve must do.
"""
import argparse
import hashlib
import json
import struct
from collections import Counter, OrderedDict
from pathlib import Path

LAYERS = 10
TOKENS_PER_PAGE = 4
HEADS = 2
DIM = 256
# GGML q8_0 and q4_0 blocks contain 32 values in 34 and 18 bytes.
K_TOKEN = HEADS * DIM // 32 * 34
V_TOKEN = HEADS * DIM // 32 * 18
PAGE_BYTES = TOKENS_PER_PAGE * (K_TOKEN + V_TOKEN)


class ClockCache:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.slots = [None] * capacity
        self.bits = [False] * capacity
        self.locations = {}
        self.hand = 0

    def access_step(self, pages):
        pages = list(dict.fromkeys(pages))
        if len(pages) > len(self.slots):
            raise ValueError("selection exceeds cache capacity")
        protected = set(pages)
        for page in pages:
            if page in self.locations:
                self.bits[self.locations[page]] = True
        misses = 0
        for page in pages:
            if page in self.locations:
                continue
            misses += 1
            while True:
                old = self.slots[self.hand]
                if old is None:
                    break
                if old not in protected:
                    if not self.bits[self.hand]:
                        del self.locations[old]
                        break
                    self.bits[self.hand] = False
                self.hand = (self.hand + 1) % len(self.slots)
            self.slots[self.hand] = page
            self.locations[page] = self.hand
            self.bits[self.hand] = True
            self.hand = (self.hand + 1) % len(self.slots)
        return misses


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()

    def access_step(self, pages):
        pages = list(dict.fromkeys(pages))
        if len(pages) > self.capacity:
            raise ValueError("selection exceeds cache capacity")
        protected = set(pages)
        misses = 0
        for page in pages:
            if page in self.entries:
                self.entries.move_to_end(page)
        for page in pages:
            if page not in self.entries:
                misses += 1
                if len(self.entries) == self.capacity:
                    victim = next(key for key in self.entries if key not in protected)
                    del self.entries[victim]
                self.entries[page] = None
        return misses


def read_binary_trace(path, expected_sha256=None, expected_steps=63):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("trace SHA-256 mismatch")
    records = []
    offset = 0
    while offset < len(raw):
        if len(raw) - offset < 8:
            raise ValueError("truncated record header")
        layer, count = struct.unpack_from("<ii", raw, offset)
        offset += 8
        if count <= 0 or count > (len(raw) - offset) // 4:
            raise ValueError("invalid or truncated record")
        values = list(struct.unpack_from(f"<{count}i", raw, offset))
        offset += count * 4
        if any(value < 0 for value in values):
            raise ValueError("negative cell index")
        records.append((layer, values))
    if len(records) != expected_steps * LAYERS:
        raise ValueError("unexpected record count")
    layer_ids = [layer for layer, _ in records[:LAYERS]]
    if len(set(layer_ids)) != LAYERS:
        raise ValueError("expected 10 distinct layers")
    steps = []
    for i in range(0, len(records), LAYERS):
        chunk = records[i:i + LAYERS]
        if [layer for layer, _ in chunk] != layer_ids:
            raise ValueError("inconsistent layer order")
        steps.append({"layers": [values for _, values in chunk]})
    values = [value for _, indices in records for value in indices]
    unique = sorted(set(values))
    metadata = {"sha256": digest, "record_count": len(records),
                "layer_ids": layer_ids, "records_per_layer": expected_steps,
                "decode_steps": len(steps),
                "indices_per_record": dict(Counter(len(v) for _, v in records)),
                "min_index": min(unique), "max_index": max(unique),
                "unique_indices": len(unique),
                "index_mod_4_counts": dict(Counter(v % 4 for v in values)),
                "unique_spacing_counts": dict(Counter(b - a for a, b in zip(unique, unique[1:])).most_common(10))}
    return steps, metadata


def convert_steps(steps, divisor):
    return [{"layers": [[index // divisor for index in layer] for layer in step["layers"]]}
            for step in steps]


def latency_ms(nbytes, gbps=24.0, transfers=1, floor_us=20):
    if nbytes < 0 or gbps <= 0 or transfers < 0 or floor_us < 0:
        raise ValueError("invalid transfer parameters")
    return nbytes / (gbps * 1_000_000) + transfers * floor_us / 1000 if nbytes else 0.0


def replay(steps, capacity, policy="clock", item_bytes=PAGE_BYTES):
    cache_type = {"clock": ClockCache, "lru": LRUCache}[policy]
    caches = [cache_type(capacity) for _ in range(LAYERS)]
    out = []
    for step in steps:
        layers = step["layers"]
        if len(layers) != LAYERS:
            raise ValueError("expected exactly 10 layers")
        selected = sum(len(set(pages)) for pages in layers)
        misses = sum(cache.access_step(pages) for cache, pages in zip(caches, layers))
        size = misses * item_bytes
        out.append({"selected_pages": selected, "miss_pages": misses,
                    "miss_rate": misses / selected if selected else 0,
                    "h2d_bytes": size,
                    "latency_ms_24gbps_no_floor": latency_ms(size, 24, 0, 0),
                    "latency_ms_28_9gbps_no_floor": latency_ms(size, 28.9, 0, 0),
                    "latency_ms_24gbps_ten_transfers_20us": latency_ms(size, 24, 10, 20),
                    "latency_ms_28_9gbps_ten_transfers_20us": latency_ms(size, 28.9, 10, 20),
                    "latency_ms_28_9gbps_ten_transfers_50us": latency_ms(size, 28.9, 10, 50),
                    "latency_ms_24gbps_one_transfer_20us": latency_ms(size),
                    "latency_ms_24gbps_ten_transfers_50us": latency_ms(size, 24, 10, 50),
                    "latency_ms_28_9gbps_one_transfer_20us": latency_ms(size, 28.9)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    if args.trace.suffix == ".bin":
        steps, metadata = read_binary_trace(args.trace)
        views = {}
        for name, divisor, size in (("four_token_page", 4, PAGE_BYTES),
                                    ("one_token", 1, K_TOKEN + V_TOKEN)):
            converted = convert_steps(steps, divisor)
            results = {}
            for policy in ("clock", "lru"):
                for capacity in (1024, 2048, 4096):
                    try:
                        rows = replay(converted, capacity, policy, size)
                        results[f"{policy}_{capacity}"] = {
                            "cold_start": rows[0], "steady_state": rows[1:]}
                    except ValueError as exc:
                        results[f"{policy}_{capacity}"] = {"error": str(exc)}
            views[name] = results
        print(json.dumps({"trace": str(args.trace), "metadata": metadata,
                          "views": views}, indent=2))
    else:
        trace = json.loads(raw)
        print(json.dumps({"trace": str(args.trace), "sha256": hashlib.sha256(raw).hexdigest(),
                          "page_bytes": PAGE_BYTES,
                          "capacities": {str(c): replay(trace["steps"], c)
                                         for c in (1024, 2048, 4096)}}, indent=2))


if __name__ == "__main__":
    main()
