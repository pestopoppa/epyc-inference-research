#!/usr/bin/env python3
"""Replay per-layer QSA page selections with a pinned-set CLOCK cache.

Input JSON: {"steps": [{"layers": [[page_id, ...], ...]}, ...]}.
Each layer has its own cache; page IDs are ordered as selected. A step protects
all hits before admitting misses, as a streaming attention resolve must do.
"""
import argparse
import hashlib
import json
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


def latency_ms(nbytes, gbps=24.0, transfers=1, floor_us=20):
    if nbytes < 0 or gbps <= 0 or transfers < 0 or floor_us < 0:
        raise ValueError("invalid transfer parameters")
    return nbytes / (gbps * 1_000_000) + transfers * floor_us / 1000 if nbytes else 0.0


def replay(steps, capacity):
    caches = [ClockCache(capacity) for _ in range(LAYERS)]
    out = []
    for step in steps:
        layers = step["layers"]
        if len(layers) != LAYERS:
            raise ValueError("expected exactly 10 layers")
        selected = sum(len(set(pages)) for pages in layers)
        misses = sum(cache.access_step(pages) for cache, pages in zip(caches, layers))
        size = misses * PAGE_BYTES
        out.append({"selected_pages": selected, "miss_pages": misses,
                    "miss_rate": misses / selected if selected else 0,
                    "h2d_bytes": size,
                    "latency_ms_24gbps_one_transfer_20us": latency_ms(size),
                    "latency_ms_24gbps_ten_transfers_50us": latency_ms(size, 24, 10, 50),
                    "latency_ms_28_9gbps_one_transfer_20us": latency_ms(size, 28.9)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    trace = json.loads(raw)
    print(json.dumps({"trace": str(args.trace), "sha256": hashlib.sha256(raw).hexdigest(),
                      "page_bytes": PAGE_BYTES,
                      "capacities": {str(c): replay(trace["steps"], c)
                                     for c in (1024, 2048, 4096)}}, indent=2))


if __name__ == "__main__":
    main()
