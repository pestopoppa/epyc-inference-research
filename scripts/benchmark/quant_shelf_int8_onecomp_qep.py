#!/usr/bin/env python3
"""Build a P7 offline receipt, emit a deferred CPU plan, or score captured data."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import quant_loopchk as loopchk
else:
    import quant_loopchk as loopchk

TASK = "QUANT-SHELF-INT8-AND-ONECOMP-QEP-SCREEN-1"
DEFERRED = "READY_AWAITING_POST_AUTOPILOT_48T"
MODEL = "Qwen3-4B-Instruct-2507"
LLAMA = Path("/mnt/raid0/llm/llama.cpp-experimental")
CPU_BIN = Path("/mnt/raid0/llm/builds/v14.1-rc1-cpu/bin")
RATES = (2, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16)
EDGE_STATES = {0: -128, 1: -9, -1: 9, 0xFFFF: 9, 0x8000: -32, 0x7FFF: 41}
BUILD_FLAGS = (
    "-O3", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512vnni", "-shared", "-fPIC",
)
ARMS = ("reference", "baseline", "qep")
KLD_RATIO_MAX = 0.90
KLD_TOLERANCE = 1e-12


def decode_state(state: int) -> int:
    product = ((state & 0xFFFF) * 0x00DCD12D) % (1 << 32)
    return (sum(product.to_bytes(4, "little")) - 509) // 4


def decode_tile(packed: bytes, rate_x2: int) -> list[int]:
    """Decode a little-endian uint32 stream to the signed grid in W[n][k] order."""
    if rate_x2 not in RATES or len(packed) != 16 * rate_x2:
        raise ValueError("invalid Shelf tile size or rate_x2")
    words = struct.unpack(f"<{4 * rate_x2}I", packed)
    stream = int.from_bytes(struct.pack(f">{len(words)}I", *words), "big")
    ring_bits = len(packed) * 8
    stream |= (stream & 0xFFFF) << ring_bits
    return [
        decode_state(stream >> (ring_bits - (128 * (k // 8) + 8 * n + k % 8 + 1) * rate_x2 // 2))
        for n in range(16)
        for k in range(16)
    ]


def _check_exact(expected, actual, label: str) -> None:
    for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
        if want != got:
            raise ValueError(f"{label} index {index}: expected {want}, got {got}")


def verify_unpack() -> dict:
    cpu_flags = Path("/proc/cpuinfo").read_text().partition("flags")[2].splitlines()[0].split()
    if not {"avx512f", "avx512vl", "avx512bw", "avx512_vnni"} <= set(cpu_flags):
        raise RuntimeError("AVX-512 VNNI is required for the native P7 comparison")
    source = Path(__file__).with_name("shelf_exl3_int8_vnni.c")
    seed = 0x00DCD12D
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(prefix="p7-shelf-") as directory:
        library_path = Path(directory) / "shelf.so"
        subprocess.run(
            ["nice", "-n", "19", "taskset", "-c", "30", "gcc", *BUILD_FLAGS,
             str(source), "-o", str(library_path)],
            env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        states = [*range(1 << 16), *EDGE_STATES]
        state_array = (ctypes.c_uint16 * len(states))(*states)
        codes = (ctypes.c_int8 * len(states))()
        expected = [decode_state(state) for state in states]
        _check_exact(list(EDGE_STATES.values()), expected[-len(EDGE_STATES):], "known states")
        for variant in ("scalar", "vnni"):
            fn = getattr(library, f"shelf_mul24_states_{variant}")
            fn.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int8),
                           ctypes.c_size_t]
            fn.restype = None
            fn(state_array, codes, len(states))
            _check_exact(expected, list(codes), variant)

        decoders = [library.shelf_mul24_tile_scalar, library.shelf_mul24_tile_vnni]
        for fn in decoders:
            fn.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint,
                           ctypes.POINTER(ctypes.c_int8)]
            fn.restype = ctypes.c_int
            if fn(None, 3, None) != -1:
                raise ValueError(f"{fn.__name__} accepted an invalid rate")
        tile_out = (ctypes.c_int8 * 256)()
        counts = {}
        for rate in RATES:
            size = 16 * rate
            patterns = (0, -1, 0xFFFF, 0x8000, 0x7FFF, 0xAAAA, 0x5555)
            tiles = [(value & 0xFFFF).to_bytes(2, "little") * (size // 2) for value in patterns]
            tiles.extend(rng.randbytes(size) for _ in range(384))
            for index, packed in enumerate(tiles):
                words = (ctypes.c_uint32 * (4 * rate))(*struct.unpack(f"<{4 * rate}I", packed))
                expected_tile = decode_tile(packed, rate)
                for fn in decoders:
                    if fn(words, rate, tile_out):
                        raise ValueError(f"{fn.__name__} rejected rate_x2={rate}")
                    _check_exact(expected_tile, list(tile_out), f"{fn.__name__}/{rate}/{index}")
            counts[str(rate)] = len(tiles)
    return {
        "verdict": "BIT_EXACT", "compiler_flags": BUILD_FLAGS, "cpu_affinity": [30],
        "state_fixtures": len(states), "exhaustive_unsigned_states": 65536,
        "known_signed_and_edge_states": EDGE_STATES,
        "observed_grid_range": [min(expected), max(expected)],
        "tile_fixtures": sum(counts.values()), "fuzz_tiles": 384 * len(RATES),
        "edge_tiles": 7 * len(RATES), "tiles_by_rate_x2": counts, "seed": seed,
        "decoded_grid_codes_per_tile": 256, "compared": ["Python", "scalar C", "AVX-512 VNNI"],
    }


def shelf_audit() -> dict:
    """Retain the published, revision-pinned metadata inspected in the offline screen."""
    hf = "https://huggingface.co"
    repo = "kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8"
    source = "https://github.com/kusuriya-labs/shelf/blob/c1703f3faccdc88c3de31a3b357ada5a658805ae"
    main = "4d3523ecc7123f8c69ed1f8420aeb68cfd1d9bfd"
    body = "86c48744a00a46dd9d928aff36b736bb066cf3e4"
    draft = "51f4cc54ab53181bc21fd8c8c5902cc73bd6dd15"
    return {
        "verdict": "CONFIG_AND_PUBLISHED_TENSOR_LAYOUT_ALIGNED",
        "scope": "Published metadata only; tensor values, token-ID semantics and speculative parity unverified.",
        "sources": [
            f"{hf}/api/models/{repo}/refs", f"{hf}/{repo}/blob/{main}/README.md",
            f"{hf}/{repo}/blob/{body}/config.json",
            f"{hf}/{repo}/blob/{body}/model.safetensors.index.json",
            f"{hf}/{repo}/blob/{draft}/config.json",
            f"{hf}/{repo}/blob/{draft}/shelf_quantization.json",
            f"{source}/docs/developer/quantization.md",
            f"{source}/docs/developer/canonical_soa_payload.md",
            "epyc-root:research/deep-dives/intake-20261229-dec29/k1_xray_shelf_internals.md",
        ],
        "main": {"commit": main, "documentation_only": True, "license": "Apache-2.0"},
        "target": {
            "branch": "4bpw", "commit": body, "shape": {"hidden": 2048, "vocab": 248320},
            "layers": 40, "head_dim": 256, "kv_heads": 2, "safetensors_shards": 3,
            "indexed_tensors": 128755, "indexed_mul24_plane_quartets": 31923,
            "shared_head": ["lm_head.trellis", "lm_head.suh", "lm_head.svh", "lm_head.mul1"],
            "embeddings": "Int8W32", "mtp_bpw": 4,
            "ple_companion_branches": ["ple-ngram4", "ple-ngram6", "ple-ngram8"],
        },
        "trellis_layout": {
            "uniform": {"trellis": ["I16", ["K/16", "N/16", "8*rate_x2"]],
                        "suh": ["F16", ["K"]], "svh": ["F16", ["N"]],
                        "mul1": ["I32", "0x00DCD12D"]},
            "mixed_rate": "128-output row blocks with U8 rates and I64 32-bit word offsets",
            "tile": [16, 16], "stream_order": "little-endian uint32 words, MSB first, cyclic",
            "grid_step": 4 * 887 / 2**17, "runtime": "H128 on both axes with suh, svh and activation scales",
        },
        "drafter": {
            "branch": "dflash2-fp8", "commit": draft, "safetensors_bytes": 414299056,
            "hidden": 2048, "vocab": 248320, "layers": 5, "head_dim": 128, "kv_heads": 2,
            "block_size": 8, "mask_token_id": 248077, "sliding_window": 2048,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "projection": {"name": "fc.weight", "shape": [2048, 10240], "scale_shape": [16, 80]},
            "fp8": {"encoding": "E4M3", "linears": 36, "scale": "F32 per 128x128 block"},
            "bf16_tensors": 43,
            "selector": {"tables": 2, "shape": [248320, 256], "codes": "I8", "group": 32,
                         "scale_shape": [248320, 8], "scale": "F16"},
            "alignment": "Five full-attention-layer taps × 2048 match projector input; shared target "
                         "embeddings/head match hidden and vocabulary dimensions. Drafter KV is private.",
            "open_checks": ["mask token and tokenizer ID identity", "tap indexing and hidden-state replay",
                            "selector/position semantics and exact accept/rollback replay"],
        },
    }


def mfma_verdict() -> dict:
    shapes = [(16, 16, 16), (32, 32, 8)]
    return {
        "verdict": "FEASIBLE_WITH_REPACK", "scope": "Static CDNA2 operand and tile feasibility",
        "arch": "gfx90a", "wave_size": 64, "input": "signed INT8 x signed INT8", "output": "INT32",
        "instructions": [
            {"opcode": f"v_mfma_i32_{m}x{n}x{k}i8", "mnk": [m, n, k],
             "a_bytes_per_lane": m * k // 64, "b_bytes_per_lane": k * n // 64,
             "accumulators_per_lane": m * n // 64, "steps_per_h128": 128 // k,
             "two_stage_lds_operand_bytes_at_k128": 2 * (m + n) * 128}
            for m, n, k in shapes
        ],
        "recommendation": "Start with 16x16x16 for one Shelf weight tile. 32x32x8 combines two "
                          "N tiles at each K half and uses 16 accumulator registers per lane.",
        "repack": "Shelf assigns eight B bytes per wave32 lane. Repack by (n,k) into four consecutive "
                  "signed K bytes per wave64 lane; B lane = n + N*(k//4). Stage or shuffle before MFMA.",
        "bounds": {"lds_limit_bytes": 65536, "max_abs_i32_dot_per_h128": 128 * 128 * 128},
        "epilogue": "Apply the grid step and per-H128 activation scales before combining differently "
                    "scaled K groups, then output H128 and svh. Keep INT8 expansion tile-local.",
        "draft_scope": "FP8 projections need a separate arithmetic path on CDNA2; selector tables "
                       "have their own W32 FP16 scaling and layout.",
        "open_checks": ["tail utilization and wave64 lane fixtures", "LDS padding and bank conflicts",
                        "register pressure and measured occupancy", "scaled operator parity"],
        "gpu_executed": False, "hip_kernel_written": False,
        "source": "https://github.com/ROCm/amd_matrix_instruction_calculator/blob/main/matrix_calculator.py",
    }


def _readable(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)


def _gguf(path: Path) -> bool:
    if not _readable(path):
        return False
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24:
        return False
    magic, version, tensors, metadata = struct.unpack("<4sIQQ", header)
    return magic == b"GGUF" and version in (2, 3) and tensors > 0 and metadata > 0


def _gguf_imatrix(path: Path) -> bool:
    if not _gguf(path):
        return False
    with path.open("rb") as stream:
        header = stream.read(65536)
    type_entry = struct.pack("<Q", 12) + b"general.type" + struct.pack("<IQ", 8, 7) + b"imatrix"
    return type_entry in header and b"imatrix.chunk_count" in header


def _checkpoint_ready(model: Path) -> dict:
    try:
        config = json.loads((model / "config.json").read_text())
        index = json.loads((model / "model.safetensors.index.json").read_text())
        expected = defaultdict(set)
        for tensor, shard in index["weight_map"].items():
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"invalid shard name {shard}")
            expected[shard].add(tensor)
        complete = []
        for shard, tensors in sorted(expected.items()):
            path = model / shard
            with path.open("rb") as stream:
                size, = struct.unpack("<Q", stream.read(8))
                if not 0 < size <= 100_000_000:
                    raise ValueError(f"invalid safetensors header size: {shard}")
                header = json.loads(stream.read(size))
            header.pop("__metadata__", None)
            end = max(entry["data_offsets"][1] for entry in header.values())
            if header.keys() != tensors or 8 + size + end != path.stat().st_size:
                raise ValueError(f"safetensors index or data extent mismatch: {shard}")
            complete.append({"file": shard, "size_bytes": path.stat().st_size, "tensors": len(header)})
        ready = bool(complete) and config["model_type"] == "qwen3" and all(
            _readable(model / f) for f in ("tokenizer.json", "tokenizer_config.json")
        )
        return {"ready": ready, "path": str(model), "shards": complete, "vocab_size": config["vocab_size"]}
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        return {"ready": False, "path": str(model), "issue": str(error)}


def _asset(path: Path | None, ready: bool) -> dict:
    digest = None
    if ready and path is not None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path) if path is not None else None, "ready": ready, "sha256": digest}


def onecomp_plan(model_root: Path, work: Path, calibration: Path | None = None,
                 imatrix: Path | None = None) -> dict:
    model = model_root / MODEL
    q8 = model_root / f"{MODEL}-GGUF" / f"{MODEL}-Q8_0.gguf"
    text_ready = calibration is not None and _readable(calibration)
    if text_ready:
        with calibration.open(encoding="utf-8") as stream:
            text_ready = bool(stream.read(65536).strip())
    matrix_ready = imatrix is not None and _gguf_imatrix(imatrix)
    asset_dirs = (model_root, model, q8.parent, model_root.parent / "data")
    asset_candidates = sorted({
        str(path) for directory in asset_dirs if directory.is_dir() for path in directory.iterdir()
        if _readable(path) and any(name in path.name.lower() for name in ("imatrix", "calib"))
    })
    converter = LLAMA / "convert_hf_to_gguf.py"
    quantize = CPU_BIN / "llama-quantize"
    imatrix_tool = CPU_BIN / "llama-imatrix"
    checkpoint = _checkpoint_ready(model)
    matrix = str(imatrix if imatrix is not None else work / "matched-imatrix.gguf")
    corpus = str(calibration) if calibration is not None else "<local-calibration-text>"
    dequantized = work / "qep-dequantized-hf"
    baseline_f16, qep_f16 = (str(work / f"{arm}-f16.gguf") for arm in ("baseline", "qep"))
    # OneComp's built-in F16 exporter documents Llama and Qwen2. Use llama.cpp's
    # Qwen3 converter for both arms after saving the OneComp dequantized tensors.
    qep_code = (
        "import sys, torch\n"
        "from onecomp import CalibrationConfig, GPTQ, ModelConfig, Runner\n"
        "torch.set_num_threads(48)\n"
        "runner = Runner(model_config=ModelConfig(model_id=sys.argv[1], device='cpu', "
        "dtype='bfloat16'), quantizer=GPTQ(wbits=4, groupsize=128), qep=True, "
        "calibration_config=CalibrationConfig(calibration_dataset=sys.argv[2], "
        "strategy='concat_chunk', max_length=2048, num_calibration_samples=512))\n"
        "runner.run()\n"
        "runner.save_dequantized_model(sys.argv[3])\n"
    )
    commands = {
        "qep_gptq_dequantize": ["python3", "-c", qep_code, str(model), corpus, str(dequantized)],
        "baseline_f16": ["python3", str(converter), str(model), "--outtype", "f16", "--outfile", baseline_f16],
        "qep_f16": ["python3", str(converter), str(dequantized), "--outtype", "f16", "--outfile", qep_f16],
    }
    if imatrix is None:
        commands["generate_shared_imatrix"] = [
            str(imatrix_tool), "-m", baseline_f16, "-f", corpus, "-o", matrix, "-ngl", "0", "-t", "48",
        ]
    for arm, f16 in (("baseline", baseline_f16), ("qep", qep_f16)):
        commands[f"{arm}_q4_k_m"] = [
            str(quantize), "--imatrix", matrix, f16, str(work / f"{arm}-q4_k_m.gguf"), "Q4_K_M", "48",
        ]
    return {
        "status": DEFERRED, "mode": "dry_run", "launched": [], "live_threads": 48,
        "work_directory": str(work), "affinity": "Cool-48T on Nodes 2+3 after AutoPilot",
        "env": {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "OMP_NUM_THREADS": "48"},
        "onecomp_source": "https://github.com/FujitsuResearch/OneCompression/tree/"
                          "b2c4bcf46eda847280258b30c3dcf95189da7e7c",
        "readiness": {
            "checkpoint": checkpoint,
            "q8_reference": {"path": str(q8), "gguf_header_present": _gguf(q8)},
            "calibration": _asset(calibration, text_ready),
            "imatrix": _asset(imatrix, matrix_ready),
            "asset_discovery": {
                "searched_directories": [str(directory) for directory in asset_dirs],
                "named_candidates": asset_candidates,
                "binding": "Explicitly select calibration text and any existing GGUF imatrix; "
                           "header checks and hashes leave checkpoint/corpus provenance to the run manifest.",
            },
            "tool_paths": {str(tool): _readable(tool) for tool in (converter, quantize, imatrix_tool)},
            "current_python_packages": {
                name: importlib.util.find_spec(name) is not None
                for name in ("onecomp", "torch", "llama_cpp")
            },
            "live_dependencies": ["pinned OneComp and CPU PyTorch environment",
                                  "frozen calibration, qualification suite and loop prompt manifest",
                                  "fresh-process full-vocab capture harness and runtime repeat floor"],
        },
        "baseline_treatment": "Original BF16 HF weights → F16 GGUF → matched-imatrix Q4_K_M",
        "candidate_treatment": "QEP + GPTQ 4-bit g128 → dequantized HF → F16 GGUF → matched-imatrix Q4_K_M",
        "commands": commands,
        "evaluation": {
            "status": DEFERRED, "reference": str(q8), "estimand": "end-to-end",
            "instrument": "exact full-vocabulary teacher-forced logits on identical stored token IDs",
            "decision_scope": "Point-ratio and loop stability screen. Claim-grade P-KLD-1 remains deferred.",
            "freeze": ["tokenizer and chat template", "CPU build and batch/ubatch/context",
                       "F16 K/V", "48 threads", "no speculation", "held-out source clusters",
                       "generation cap, seed and temperature"],
            "kld_ratio_max": KLD_RATIO_MAX, "loop_collapse_flags_max": 0,
            "score_command": ["python3", str(Path(__file__)), "score", str(work / "logits.jsonl"),
                              *(str(work / f"{arm}-loop.jsonl") for arm in ARMS),
                              "--max-tokens", str(loopchk.DEFAULT_MAX_TOKENS)],
            "capture_contract": {
                "header": {"vocab_size": 151936, "tokenizer_sha256": "<shared tokenizer digest>"},
                "position": ["cluster", "context", "position", "token_id", *ARMS],
                "arm": ["tokenizer_sha256", "prefix_sha256", "logits"],
            },
        },
    }


def _distribution(logits: list, vocab_size: int) -> list[float]:
    if len(logits) != vocab_size or not all(math.isfinite(x) for x in logits):
        raise ValueError("each aligned arm must have finite, full-vocabulary logits")
    peak = max(logits)
    shifted = [x - peak for x in logits]
    if not all(map(math.isfinite, shifted)):
        raise ValueError("logit subtraction overflow")
    normalizer = math.log(math.fsum(map(math.exp, shifted)))
    return [x - normalizer for x in shifted]


def _ratio_interval(cluster_sums: dict, draws: int = 1000, seed: int = 20261229) -> dict:
    clusters = sorted(cluster_sums)
    pairs = [(math.fsum(cluster_sums[k][0]), math.fsum(cluster_sums[k][1]), len(cluster_sums[k][0]))
             for k in clusters]
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        baseline = math.fsum(pair[0] for pair in sample)
        if baseline > KLD_TOLERANCE * sum(pair[2] for pair in sample):
            ratios.append(math.fsum(pair[1] for pair in sample) / baseline)
    ratios.sort()
    bounds = None
    if len(ratios) == draws:
        bounds = [ratios[int(0.025 * draws)], ratios[math.ceil(0.975 * draws) - 1]]
    return {"95pct": bounds, "draws": draws, "seed": seed,
            "undefined_draws": draws - len(ratios), "meets_minimum_clusters": len(clusters) >= 20}


def score_kld(rows, vocab_size: int, tokenizer_sha256: str) -> dict:
    if vocab_size < 2:
        raise ValueError("declare the full vocabulary size")
    # Row records are streamed. Retain small per-position KLs for the paired bootstrap.
    seen = set()
    context_clusters = {}
    cluster_sums = defaultdict(lambda: ([], []))
    all_kls = {"baseline": [], "qep": []}
    for row in rows:
        key = (row["context"], row["position"])
        if key in seen or not row["cluster"] or not key[0] or type(key[1]) is not int or key[1] < 0:
            raise ValueError("missing, invalid or duplicate scored position")
        seen.add(key)
        if context_clusters.setdefault(key[0], row["cluster"]) != row["cluster"]:
            raise ValueError("context assigned to multiple source clusters")
        if type(row["token_id"]) is not int or not 0 <= row["token_id"] < vocab_size:
            raise ValueError("invalid teacher-forced token ID")
        ref_prefix = row["reference"]["prefix_sha256"]
        if len(ref_prefix) != 64 or len(tokenizer_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in ref_prefix + tokenizer_sha256
        ):
            raise ValueError("capture must carry SHA-256 prefix and tokenizer identities")
        distributions = {}
        for arm in ARMS:
            capture = row[arm]
            if capture["tokenizer_sha256"] != tokenizer_sha256 or capture["prefix_sha256"] != ref_prefix:
                raise ValueError(f"{arm}: tokenizer or teacher-forced prefix mismatch")
            distributions[arm] = _distribution(capture["logits"], vocab_size)
        ref = distributions["reference"]
        p = list(map(math.exp, ref))
        for index, arm in enumerate(("baseline", "qep")):
            kl = math.fsum(prob * (lp - lq) for prob, lp, lq in zip(p, ref, distributions[arm], strict=True))
            if not math.isfinite(kl) or kl < -KLD_TOLERANCE:
                raise ValueError(f"{arm}: invalid KL {kl} at {key}")
            cluster_sums[row["cluster"]][index].append(kl)
            all_kls[arm].append(kl)
    if not seen:
        raise ValueError("at least one aligned position is required")
    means = {arm: math.fsum(values) / len(seen) for arm, values in all_kls.items()}
    ratio = means["qep"] / means["baseline"] if means["baseline"] > KLD_TOLERANCE else None
    return {
        "protocol": "P-KLD-1", "scope": "exact full-vocabulary offline screen",
        "direction": "KL(Q8_0 || Q4_K_M)", "unit": "nats", "positions": len(seen),
        "source_clusters": len(cluster_sums), "vocab_size": vocab_size, "tokenizer_sha256": tokenizer_sha256,
        "negative_tolerance": KLD_TOLERANCE, "mean": means, "qep_to_baseline_ratio": ratio,
        "ratio_max": KLD_RATIO_MAX, "paired_source_cluster_ratio_bootstrap": _ratio_interval(cluster_sums),
    }


def score_gate(rows, vocab_size: int, tokenizer_sha256: str, generations: dict, max_tokens: int) -> dict:
    kld = score_kld(rows, vocab_size, tokenizer_sha256)
    loops = {}
    for arm in ARMS:
        for record in generations[arm]:
            if ("prompt_id" not in record or record.get("max_tokens") != max_tokens
                    or type(record.get("n_tokens")) is not int or not 0 < record["n_tokens"] <= max_tokens
                    or not loopchk.extract_response_text(record).strip()):
                raise ValueError(f"{arm}: require explicit prompt_id, matched cap, token count and text")
    for arm in ("baseline", "qep"):
        result = loopchk.evaluate_quant_loopchk(
            generations[arm], generations["reference"], max_tokens=max_tokens,
        )
        loops[arm] = {key: result[key] for key in ("verdict", "flags", "summary", "reference_summary")}
    ratio = kld["qep_to_baseline_ratio"]
    verdict = "NO_GO"
    if ratio is None or loops["qep"]["verdict"] == "REDECLARE_CAP":
        verdict = "INCONCLUSIVE"
    elif ratio <= KLD_RATIO_MAX and loops["qep"]["verdict"] == "PASS":
        verdict = "GO"
    return {"verdict": verdict, "kld": kld, "loopchk": {"protocol": "QUANT-LOOPCHK-1", **loops}}


def synthetic_scores() -> dict:
    tokenizer = "a" * 64
    reference, bad = loopchk.make_quant_loopchk_dry_fixture()
    cases = {"pass": (0.25, reference), "kld_regression": (1.1, reference), "loop_regression": (0.25, bad)}
    scores = {}
    for name, (magnitude, candidate) in cases.items():
        rows = [
            {"cluster": f"synthetic-{i}", "context": f"synthetic-{i}", "position": 0, "token_id": 1,
             **{arm: {"tokenizer_sha256": tokenizer, "prefix_sha256": "b" * 64, "logits": logits}
                for arm, logits in zip(ARMS, ([0, 0], [1, -1], [magnitude, -magnitude]), strict=True)}}
            for i in range(20)
        ]
        scores[name] = score_gate(
            rows, 2, tokenizer, dict(zip(ARMS, (reference, reference, candidate), strict=True)),
            loopchk.DEFAULT_MAX_TOKENS,
        )
    return {"synthetic": True, "cases": scores}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "offline"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model-root", type=Path, default=Path("/mnt/raid0/llm/models"))
        cmd.add_argument("--work-dir", type=Path, default=Path("/mnt/raid0/llm/tmp/p7-live"))
        cmd.add_argument("--calibration", type=Path, help="Local UTF-8 calibration text")
        cmd.add_argument("--imatrix", type=Path, help="Existing GGUF imatrix for this checkpoint")
        cmd.add_argument("--out", type=Path)
    cmd = sub.add_parser("score", help="Score aligned full-vocabulary JSONL and three loop captures")
    cmd.add_argument("logits", type=Path)
    for arm in ARMS:
        cmd.add_argument(arm, type=Path)
    cmd.add_argument("--max-tokens", required=True, type=int)
    cmd.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        try:
            with args.logits.open(encoding="utf-8") as stream:
                metadata = json.loads(stream.readline())
                rows = (json.loads(line) for line in stream if line.strip())
                result = score_gate(
                    rows, metadata["vocab_size"], metadata["tokenizer_sha256"],
                    {arm: loopchk.load_generation_records(getattr(args, arm)) for arm in ARMS}, args.max_tokens,
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    else:
        result = onecomp_plan(args.model_root, args.work_dir, args.calibration, args.imatrix)
        if args.command == "offline":
            result = {
                "schema": "epyc.p7.offline.v1", "task": TASK, "scope": "CPU-only offline",
                "gpu_count": 0, "cu_count": 0,
                "unpack": verify_unpack(), "shelf_metadata": shelf_audit(), "mfma": mfma_verdict(),
                "onecomp": result, "gate_dry_run": synthetic_scores(),
            }
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 2 if args.command == "score" and result["verdict"] != "GO" else 0


if __name__ == "__main__":
    sys.exit(main())
