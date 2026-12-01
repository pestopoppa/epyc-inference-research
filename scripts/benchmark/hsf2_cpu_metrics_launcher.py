#!/usr/bin/env python3
"""HSF-2 prep: CPU llama-server argv with --metrics + /metrics parser. Offline by default."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

SLOT_KV_GAUGES = (
    "llamacpp:kv_cache_usage_ratio",
    "llamacpp:kv_cache_tokens",
    "llamacpp:requests_processing",
    "llamacpp:requests_deferred",
)
_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)\s*$")

FIXTURE = """# HELP llamacpp:kv_cache_usage_ratio KV-cache usage.
# TYPE llamacpp:kv_cache_usage_ratio gauge
llamacpp:kv_cache_usage_ratio 0.25
# TYPE llamacpp:kv_cache_tokens gauge
llamacpp:kv_cache_tokens 512
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
# TYPE llamacpp:requests_deferred gauge
llamacpp:requests_deferred 0
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1000
"""


def build_argv(model, port=8080, threads=4, ctx=4096, parallel=2, binary="llama-server", extra=()):
    if not model:
        raise ValueError("model required")
    argv = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-t", str(threads),
            "-c", str(ctx), "-np", str(parallel), "--metrics"]
    return argv + list(extra)


def parse_metrics(text):
    """Parse Prometheus exposition; return {name: [(labels, value)]} and gauge types."""
    samples: dict[str, list] = {}
    types: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# TYPE"):
            parts = line.split()
            if len(parts) >= 4:
                types[parts[2]] = parts[3]
            continue
        if line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"bad exposition line: {line!r}")
        samples.setdefault(m.group(1), []).append((m.group(2) or "", float(m.group(3))))
    return samples, types


def slot_kv_gauges(text):
    samples, types = parse_metrics(text)
    out = {n: samples[n][0][1] for n in SLOT_KV_GAUGES if n in samples}
    missing = [n for n in SLOT_KV_GAUGES if n not in samples]
    return {"gauges": out, "missing": missing,
            "non_gauge": [n for n in out if types.get(n, "gauge") != "gauge"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/models/PLACEHOLDER.gguf")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--metrics-file", help="offline /metrics fixture (default: built-in)")
    a = ap.parse_args(argv)
    cmd = build_argv(a.model, a.port, a.threads)
    text = open(a.metrics_file).read() if a.metrics_file else FIXTURE
    parsed = slot_kv_gauges(text)
    if a.dry_run:
        ok = "--metrics" in cmd and not parsed["missing"] and not parsed["non_gauge"]
        print(json.dumps({"argv": cmd, "parsed": parsed, "ok": ok}))
        return 0 if ok else 1
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        print("REFUSED: live execution requires WINDOW_CONFIRMED=1", file=sys.stderr)
        return 2
    os.execvp(cmd[0], cmd)  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
