"""Offline header verification and opt-in MI210 clamp throughput measurements."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess

PRODUCTION = Path("/mnt/raid0/llm/kernels/production")
SOURCE = Path("/mnt/raid0/llm/tmp/s1_wt_amd_fp16_clamp")
LIVE_PORTS = {8070, 8083, 8198, 8102, 8099, 8000, 9000}
# Pin the reviewed standalone sources. Changes require a fresh source review.
HEADERS = {
    "fp16-clamp.h": "387b036c712692924a622c3d6e6a34d34e86268f5864dd92f96ffcdb5d2ae4c3",
    "amd-fp16-soa-mfma.cuh": "c86231dab0a88a945e17930d92f8972760d39a6a4aafa51d6ab754170e61d9b6",
    "amd-moe-group-offload.h": "44fb53928f5d2b81d1ac7d8b4d41b405ee1bd0b6c96ce786919e4839035ece7b",
}


def assert_experimental_path(path):
    if not os.fspath(path):
        raise ValueError("empty path")
    raw = Path(path).absolute()
    lexical = Path(os.path.abspath(raw))
    roots = (PRODUCTION, PRODUCTION.resolve())
    for candidate in (raw, lexical, *(parent.resolve() for parent in raw.parents), raw.resolve()):
        if any(candidate.is_relative_to(root) for root in roots):
            raise ValueError(f"production path forbidden: {raw}")
    return raw.resolve()


def assert_experimental_port(port):
    if type(port) is not int or port in LIVE_PORTS or not 18300 <= port <= 18399:
        raise ValueError("expected an experimental port in 18300..18399")
    return port


def child(root, relative):
    root = assert_experimental_path(root)
    target = assert_experimental_path(root / relative)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"missing or external file: {target}")
    return target


def audit_headers(source):
    hashes = {}
    for name, expected in HEADERS.items():
        path = child(source, Path("ggml/src/ggml-cuda") / name)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[name] != expected:
            raise ValueError(f"unreviewed header: {name}")
    return hashes


def clamp_fp16(x):
    return 65504.0 if x > 65504 else -65504.0 if x < -65504 else x


def split_k(completions):
    ordered = sorted(completions)
    total = 0.0
    for index, (split, value) in enumerate(ordered):
        if split != index:
            raise ValueError("missing or duplicate split")
        total = struct.unpack("f", struct.pack("f", total + value))[0]
    return total


def route(hits, threshold=4):
    if threshold < 1 or any(n < 0 for n in hits):
        raise ValueError("invalid expert counts")
    return ["gpu" if n >= threshold else "cpu" for n in hits]


def offline_preflight(source):
    hashes = audit_headers(source)
    if not all(
        struct.unpack("e", struct.pack("e", clamp_fp16(x)))[0] == math.copysign(65504, x)
        for x in (-1e6, -70000, 70000, 1e6)
    ):
        raise ValueError("half saturation failed")
    if split_k([(2, 3), (0, 2**25), (1, -(2**25))]) != 3 or route([3, 4]) != ["cpu", "gpu"]:
        raise ValueError("reference mismatch")
    return {"headers": hashes, "offline_preflight": "passed"}


def run_live(bin_dir, model, port, confirm):
    if confirm is not True:
        raise ValueError("--live requires --confirm-mi210-unlocked")
    assert_experimental_port(port)
    bench = child(bin_dir, "llama-bench")
    model = assert_experimental_path(model)
    if not model.is_file():
        raise ValueError("missing model")
    # llama-bench runs locally and opens no listening socket.
    cmd = [
        str(bench),
        "-m",
        str(model),
        "-ngl",
        "99",
        "-p",
        "512",
        "-n",
        "0",
        "-r",
        "3",
        "-o",
        "json",
    ]
    runs = []
    for arm in "ABBA":
        env = dict(
            os.environ,
            GGML_HIP_FP16_CLAMP=str(int(arm == "B")),
            GGML_HIP_AMD_SOA_FP16_MFMA="0",
            GGML_HIP_MOE_HIT_THRESH="4",
        )
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=3600, env=env
        )
        rows = json.loads(result.stdout)
        if not isinstance(rows, list) or len(rows) != 1:
            raise ValueError("expected one prompt benchmark")
        if (
            "MI210" not in rows[0].get("gpu_info", "").upper()
            or rows[0].get("n_gpu_layers", 0) <= 0
        ):
            raise ValueError("benchmark missing MI210 offload evidence")
        rate = float(rows[0]["avg_ts"])
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("invalid throughput")
        runs.append({"arm": arm, "tokens_per_second": rate, "bench": rows[0]})
    means = {
        a: statistics.mean(r["tokens_per_second"] for r in runs if r["arm"] == a) for a in "AB"
    }
    return {"runs": runs, "clamp_speed_ratio": means["B"] / means["A"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline-preflight", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--confirm-mi210-unlocked", action="store_true")
    parser.add_argument("--llama-src", default=SOURCE)
    parser.add_argument("--bin-dir")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.live and not (args.confirm_mi210_unlocked and args.bin_dir and args.model):
        parser.error("--live requires --confirm-mi210-unlocked, --bin-dir and --model")
    assert_experimental_port(args.port)
    for path in (args.bin_dir, args.model):
        if path is not None:
            assert_experimental_path(path)
    out = assert_experimental_path(args.out)
    if out.exists():
        raise FileExistsError(out)
    report = offline_preflight(args.llama_src)
    if args.live:
        report.update(run_live(args.bin_dir, args.model, args.port, args.confirm_mi210_unlocked))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
