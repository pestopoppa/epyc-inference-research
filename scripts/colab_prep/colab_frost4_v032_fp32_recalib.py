"""Paired FROST4 replay with a down-only FP32 K64 activation objective."""

import argparse
import hashlib
import json
import math
import os
import tarfile
import tempfile
import time
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import colab_frost_calibrate_qwen4_pilot as pilot
else:
    import colab_frost_calibrate_qwen4_pilot as pilot

p1 = pilot.p1
CAP = pilot.CAP
TASK = "COLAB-FROST4-V032-FP32-RECALIB-1"
K = 64
STORAGE = pilot.BLOCK
THRESHOLD = 0.02996
BASELINE_KLD = 0.02996013720663762
HELD_CORPUS = "210db5d6e744fc2e6ddf4ac58c36a45298bad39431ec1dac43015b01518e8bf0"
CODEBOOKS = "frost4_v032_downproj_codebooks.json"
GGUF = "frost4_v032_downproj_layer0.gguf"
ARTIFACTS = (CODEBOOKS, "receipt.json", "SHA256SUMS", GGUF)


def down_q8(hidden):
    """Match the tagged FP32 max-abs/127, reciprocal, and RN-even INT8 transform."""
    width = hidden.shape[-1]
    padded = F.pad(hidden.float(), (0, -width % K))
    values = padded.reshape(*hidden.shape[:-1], -1, K)
    peak = values.abs().amax(dim=-1, keepdim=True)
    scale = peak / torch.full_like(peak, 127.0)
    inverse = torch.where(scale > 0, scale.reciprocal(), 0.0)
    # A subnormal scale can overflow its reciprocal. Zero lanes still encode zero.
    normalized = torch.where(values == 0, 0.0, values * inverse)
    return normalized.round().clamp(-127, 127).to(torch.int8), scale


def swiglu_fp32(pair):
    gate, up = pair.float().chunk(2, dim=-1)
    return gate / (1.0 + torch.exp(-gate)) * up


def promotion_verdict(kld, matched_kld, peak_rss_lt_16_gib, resume_smoke):
    if not all(math.isfinite(value) and value >= 0 for value in (kld, matched_kld)):
        return "HOLD"
    if kld > THRESHOLD:
        return "DROP"
    if kld < THRESHOLD and kld < matched_kld and peak_rss_lt_16_gib is True and resume_smoke["passed"] is True:
        return "GO"
    return "HOLD"


def collect_objective(inputs, downs, experts, alpha, prior, transformed, guard):
    """Stream eight-lane Gram/correction statistics on fixed, paired captures."""
    count, width = alpha.shape
    device = alpha.device
    gram = torch.zeros((count, width // 8, 8, 8), device=device)
    cross = torch.zeros_like(gram)
    totals = np.zeros((count, 2), dtype=np.float64)
    with inputs.open() as xs, downs.open() as ys, p1.atomic_file(transformed, CAP) as out:
        paired = zip(xs, ys, strict=True)
        while batch := list(islice(paired, 256)):
            grouped = {}
            for x, y in batch:
                x, y = json.loads(x), json.loads(y)
                metadata = (y["expert"], y["probability"], y["logit_gap"])
                if (x["expert"], x["probability"], x["logit_gap"]) != metadata:
                    raise ValueError("unpaired routed calibration captures")
                grouped.setdefault(y["expert"], []).append((x["hidden"], y["hidden"], metadata[1:]))
            for expert, rows in grouped.items():
                states, reference, metadata = zip(*rows, strict=True)
                states = torch.tensor(states, device=device, dtype=experts.gate_up_proj.dtype)
                pair = F.linear(states, experts.gate_up_proj[expert])
                codes, scale = down_q8(swiglu_fp32(pair))
                decoded = (codes.float() * scale).flatten(-2)[:, :width]
                raw = torch.tensor(reference, device=device, dtype=torch.float32) / alpha[expert]
                rho = np.array([p1.observation_weight(*row) for row in metadata])
                weight = torch.as_tensor(rho, device=device, dtype=torch.float32)
                a = decoded.reshape(-1, width // 8, 8).transpose(0, 1)
                r = raw.reshape(-1, width // 8, 8).transpose(0, 1)
                weighted = (a * weight[None, :, None]).transpose(-2, -1)
                gram[expert].add_(weighted @ a)
                cross[expert].add_(weighted @ (r - a))
                totals[expert] += (rho.sum(), (rho ** 2).sum())
                for row, (probability, gap) in zip(decoded.cpu().tolist(), metadata, strict=True):
                    record = {"expert": expert, "hidden": row, "probability": probability, "logit_gap": gap}
                    out.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())
            guard()
    total, squares = torch.as_tensor(totals, device=device, dtype=torch.float32).unbind(dim=1)
    effective = total.square() / squares.clamp_min(1e-30)
    beta = effective / (effective + 64) * effective / (effective + 256)
    mix = (beta / total.clamp_min(1e-30))[:, None, None, None]
    gram *= mix
    cross *= mix
    fallback = prior.reshape(count, -1, 8)
    gram.diagonal(dim1=-2, dim2=-1).add_(
        (1 - beta[:, None, None]) * fallback + 0.02 * fallback.mean(dim=-1, keepdim=True) + 1e-10
    )
    gram = 0.5 * (gram + gram.transpose(-1, -2))
    correction = torch.linalg.solve(gram, cross)
    if not torch.isfinite(correction).all():
        raise ValueError("nonfinite K64 correction")
    return gram, correction


def corrected_blocks(matrix, offsets, alpha, correction):
    """Least-squares target for decoded activations with original BF16 outputs."""
    width = matrix.shape[-1]
    columns = offsets % width
    weights = matrix.reshape(-1)[offsets].float() * alpha[columns]
    groups = columns.reshape(-1, 8)[:, 0] // 8
    corrected = (correction[groups] @ weights.reshape(-1, 8, 1)).reshape_as(weights) + weights
    return corrected, groups


def encode_down(blocks, gram, books):
    """Choose FROST4 tables by paired output error in each eight-weight group."""
    _, scale = pilot.normalized(blocks)
    target = blocks.reshape(-1, 16, 8)
    values = target / scale[:, None, None]
    candidates = []
    for bank in books.float():
        codes, costs = [], []
        for row in bank:
            code = torch.bucketize(values, (row[1:] + row[:-1]) * 0.5)
            error = row[code] * scale[:, None, None] - target
            cost = (error * (gram @ error.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
            codes.append(code)
            costs.append(cost)
        select = costs[1] < costs[0]
        candidates.append((
            select, torch.where(select[..., None], codes[1], codes[0]), torch.minimum(*costs).sum(dim=-1)
        ))
    first, second = candidates
    bank = second[2] < first[2]
    selectors = torch.where(bank[:, None], second[0], first[0])
    codes = torch.where(bank[:, None, None], second[1], first[1]).flatten(1)
    return torch.cat((pilot.scale_bytes(scale, bank), pilot.pack_fields(selectors, 1),
                      pilot.pack_fields(codes, 4)), dim=1)


def pack_down(weight, path, alpha, gram, correction, guard):
    _count, height, width = weight.shape
    blocks = height * width // STORAGE
    if width % K or height * width % STORAGE:
        raise ValueError("unsupported down projection layout")
    lanes = torch.arange(STORAGE, device=weight.device)
    sample = torch.arange(0, blocks, max(1, blocks // 32), device=weight.device)[:32, None] * STORAGE + lanes
    books = pilot.fit_books(torch.cat([
        corrected_blocks(matrix, sample, alpha[i], correction[i])[0]
        for i, matrix in enumerate(weight)
    ]), 4)
    packed_bytes = 0
    with p1.atomic_file(path, CAP) as out:
        for i, matrix in enumerate(weight):
            for start in range(0, blocks, pilot.CHUNK_BLOCKS):
                offsets = torch.arange(start, min(start + pilot.CHUNK_BLOCKS, blocks), device=weight.device)
                values, groups = corrected_blocks(matrix, offsets[:, None] * STORAGE + lanes, alpha[i], correction[i])
                metric = gram[i][groups].reshape(-1, 16, 8, 8)
                packed = encode_down(values, metric, books)
                if i == 0 and start == 0:
                    pilot.verify_integer_oracle(packed[:2], pilot.decode_frost(packed[:2], books, 4), books, 4)
                data = packed.cpu().numpy()
                out.write(memoryview(data))
                packed_bytes += data.nbytes
                guard()
    return {"shape": list(weight.shape), "bits": 4, "bytes": packed_bytes, "codebooks": books.cpu().tolist(),
                "sha256": p1.digest(path), "file": path.name}


def fit_layer(experts, captures, index, directory, guard):
    """Build the unchanged pilot arm once, then calibrate only its down projection."""
    weights = pilot.expert_weights(experts)
    count, height, width = weights["down"].shape
    streams = {}
    for kind, dimension in (("in", height), ("down", width)):
        stats = directory / kind
        p1.calibrate_layers([(captures / f"{index}.{kind}", None)], stats, count, dimension, "margin", CAP)
        streams[kind] = np.fromfile(stats / "layer-0000.bin", dtype="<f8").reshape(count, 2, dimension)
    device = weights["down"].device
    stats = pilot.projection_stats(streams["in"], streams["down"], device)
    baseline = {
        name: pilot.quantize_projection(weight, directory / f"held-{name}.packed", "frost4", name, stats, guard)
        for name, weight in weights.items()
    }
    for name in ("gate", "up"):
        pilot.apply_projection(weights[name], directory / baseline[name]["file"], baseline[name], False, guard)
    alpha = stats[-1]
    transformed = directory / "down-k64.jsonl"
    gram, correction = collect_objective(
        captures / f"{index}.in", captures / f"{index}.down", experts, alpha, stats[2], transformed, guard,
    )
    candidate = pack_down(weights["down"], directory / "k64-down.packed", alpha, gram, correction, guard)
    return {
        "layer": index, "baseline": baseline, "down_proj": candidate,
        "down_capture_sha256": p1.digest(transformed),
        "objective_sha256": hashlib.sha256(gram.cpu().numpy().tobytes() + correction.cpu().numpy().tobytes()).hexdigest(),
    }


def layer_checkpoint(directory, identity, index):
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    record = json.loads(marker.read_text())
    if record["identity"] != identity or record["layer"] != index:
        raise ValueError(f"checkpoint identity differs at layer {index}")
    for item in (*record["baseline"].values(), record["down_proj"]):
        if p1.digest(directory / item["file"]) != item["sha256"]:
            raise ValueError(f"packed checkpoint checksum differs at layer {index}")
    if p1.digest(directory / "down-k64.jsonl") != record["down_capture_sha256"]:
        raise ValueError(f"K64 capture checksum differs at layer {index}")
    return record


def load_decoder(experts, path, item, guard):
    """Load signed lookup levels and FP32 group scales for bounded K64 replay."""
    count, height, width = item["shape"]
    device = experts.down_proj.device
    book = torch.tensor(item["codebooks"], dtype=torch.int8, device=device)
    scales = torch.empty((count, height, width // K), dtype=torch.float32, device=device)
    levels = torch.empty((count, height, width), dtype=torch.int8, device=device)
    block_bytes = 4 + STORAGE // 2
    with path.open("rb") as source:
        for expert in range(count):
            flat = levels[expert].view(-1)
            scale_flat = scales[expert].view(-1)
            for start in range(0, flat.numel(), pilot.CHUNK_BLOCKS * STORAGE):
                blocks = min(pilot.CHUNK_BLOCKS, (flat.numel() - start) // STORAGE)
                raw = bytearray(source.read(blocks * block_bytes))
                packed = torch.frombuffer(raw, dtype=torch.uint8).reshape(blocks, block_bytes).to(device)
                scale, bank = pilot.read_scale(packed)
                selectors = pilot.unpack_fields(packed[:, 2:4], 1)
                codes = pilot.unpack_fields(packed[:, 4:], 4).view(-1, 16, 8)
                flat[start:start + blocks * STORAGE].copy_(book[bank[:, None, None], selectors[..., None], codes].flatten())
                scale_flat[start // K:(start + blocks * STORAGE) // K].copy_(
                    scale.repeat_interleave(STORAGE // K)
                )
                guard()
        if source.read(1):
            raise ValueError("excess packed K64 tensor bytes")
    experts.down_proj = torch.nn.Parameter(levels, requires_grad=False)

    def decode(states, indices, probabilities):
        states = states.reshape(-1, states.shape[-1])
        output = torch.zeros_like(states)
        for expert in torch.unique(indices).tolist():
            token, slot = torch.where(indices == expert)
            hidden = swiglu_fp32(F.linear(states[token], experts.gate_up_proj[expert]))
            signed, scale = down_q8(hidden)
            # K64 integer products/sums are exactly representable in FP32.
            a = signed.float().transpose(0, 1)
            w = experts.down_proj[expert].view(height, -1, K).transpose(0, 1).float()
            partial = (a @ w.transpose(-1, -2)) * (scale.transpose(0, 1) * scales[expert].T[:, None, :])
            value = torch.zeros_like(partial[0])
            for group in partial:
                value.add_(group)
            output.index_add_(0, token, value.to(states.dtype) * probabilities[token, slot, None].to(states.dtype))
        return output

    experts.forward = decode


def capture_heldout(model, layers, heldout, work, device, guard):
    """Reuse the pilot reference and persist common teacher-forced expert inputs."""
    def capture_layer(index):
        prompt = 0

        def capture(_module, args):
            nonlocal prompt
            with p1.atomic_file(work / f"held-{prompt}-{index}.pt", CAP) as out:
                torch.save(tuple(tensor.detach().cpu() for tensor in args), out)
            prompt += 1

        return capture

    with ExitStack() as stack:
        for index, experts in enumerate(layers):
            stack.callback(experts.register_forward_pre_hook(capture_layer(index)).remove)
        return pilot.heldout_reference(model, layers, heldout, work, device, guard)


def fixed_input_mse(layers, reference, work, device, guard):
    total = 0.0
    elements = 0
    for prompt, path in enumerate(reference):
        for index, experts in enumerate(layers):
            args = torch.load(work / f"held-{prompt}-{index}.pt", weights_only=True, map_location=device)
            expected = torch.from_numpy(np.load(path / f"{index}.npy", allow_pickle=False)).to(device)
            actual = experts(*args).reshape(-1, expected.shape[-1])[:-1].float()
            total += (actual - expected).square().sum(dtype=torch.float64).item()
            elements += expected.numel()
            guard()
    return total / elements


def load_local_model(snapshot, guard):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if snapshot.name != pilot.REVISION:
        raise ValueError("snapshot path must identify the frozen Qwen4 revision")
    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config()
    if (cfg.model_type, cfg.hidden_act, cfg.num_hidden_layers) != ("qwen4_moe_text", "silu", 40):
        raise ValueError("unexpected frozen Qwen4 text configuration")
    if getattr(cfg, "quantization_config", None):
        raise ValueError("expected an unquantized BF16 snapshot")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="eager",
        )
    pilot.install_weights(model, pilot.TensorStore(snapshot), cfg.split_ngram_parts, "cuda:0")
    guard()
    return model.eval(), AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=True)


def dry_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(719)
        model = pilot.SyntheticModel()
        for experts in model.layers:
            experts.gate_up_proj = torch.nn.Parameter(torch.randn(2, 256, 16) / 4)
            experts.down_proj = torch.nn.Parameter(torch.randn(2, 16, 128) / 30)
    return model.to(torch.bfloat16).eval().requires_grad_(False)


def export_gguf(path, checkpoint, manifest_sha, guard):
    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    directory, record = checkpoint
    item = record["down_proj"]
    writer = GGUFWriter(path, "frost-pilot")
    writer.add_name("FROST4 v0.3.2 down projection fixture")
    writer.add_string("frost.codec", pilot.CODEC)
    writer.add_string("frost.block_layout", pilot.FORMAT)
    writer.add_string("frost.p1_manifest_sha256", manifest_sha)
    writer.add_uint32("frost.activation_block", K)
    writer.add_uint32("frost.block_weights", STORAGE)
    name = "blk.0.frost4.ffn_down_exps"
    writer.add_uint32(f"frost.tensor.{name}.bits", 4)
    writer.add_array(f"frost.tensor.{name}.weight_shape", item["shape"])
    writer.add_key_value(f"frost.tensor.{name}.codebooks", np.asarray(item["codebooks"]).flatten().tolist(),
                         GGUFValueType.ARRAY, sub_type=GGUFValueType.INT8)
    writer.add_tensor_info(name, (item["bytes"],), np.dtype("int8"), item["bytes"])
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        writer.write_tensor_data(np.memmap(directory / item["file"], dtype=np.int8, mode="r"))
    finally:
        writer.close()
    reader = GGUFReader(path)
    tensor, = reader.tensors
    if tensor.name != name or tensor.n_bytes != item["bytes"]:
        raise ValueError("GGUF down-projection descriptor differs")
    if hashlib.sha256(memoryview(tensor.data)).hexdigest() != item["sha256"]:
        raise ValueError("GGUF down-projection tensor checksum differs")
    guard()


def export_bundle(stage, output, archive, files):
    checksums = {name: p1.digest(stage / name) for name in files}
    sums = "".join(f"{sha}  {name}\n" for name, sha in checksums.items()).encode()
    with p1.atomic_file(stage / "SHA256SUMS", CAP) as target:
        target.write(sums)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".frost-tar-", dir=archive.parent) as temp:
        packed = Path(temp) / archive.name
        with tarfile.open(packed, "w:gz", compresslevel=1) as tar:
            for name in (*files, "SHA256SUMS"):
                tar.add(stage / name, arcname=name)
        with tarfile.open(packed, "r:gz") as tar:
            if tar.getnames() != [*files, "SHA256SUMS"]:
                raise ValueError("unexpected archive members")
            for name, checksum in checksums.items():
                with tar.extractfile(name) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                        raise ValueError(f"archive checksum mismatch: {name}")
            with tar.extractfile("SHA256SUMS") as source:
                if source.read() != sums:
                    raise ValueError("archive SHA256SUMS differs")
        p1.check_memory(CAP)
        (output / "SHA256SUMS").unlink(missing_ok=True)
        if GGUF not in files:
            (output / GGUF).unlink(missing_ok=True)
        for name in (*files, "SHA256SUMS"):
            os.replace(stage / name, output / name)
        os.replace(packed, archive)


@torch.inference_mode()
def run(args):
    started = time.monotonic()

    def guard():
        p1.check_memory(CAP)
        if time.monotonic() - started >= args.gpu_hours * 3600:
            raise TimeoutError("calibration time budget reached")

    manifest_sha = pilot.load_manifest(args.manifest)
    if args.mode == "dry":
        device, gpu = "cpu", None
        torch.set_num_threads(min(2, torch.get_num_threads()))
        model = dry_model()
        layers = list(model.layers)
        calibration, heldout = [(0, 1, 2, 3, 4, 5)], [(5, 6, 9, 8, 7)]
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("real mode requires BF16 CUDA")
        device, gpu = "cuda:0", torch.cuda.get_device_name(0)
        model, tokenizer = load_local_model(args.snapshot_dir, guard)
        layers = [layer.mlp.experts for layer in model.model.layers]
        calibration = pilot.prompts(args.calibration_jsonl, tokenizer, args.max_tokens)
        heldout = pilot.prompts(args.heldout_jsonl, tokenizer, args.max_tokens)
    if set(calibration) & set(heldout):
        raise ValueError("calibration and held-out token sequences overlap")
    torch.set_float32_matmul_precision("highest")
    corpus_sha = hashlib.sha256(json.dumps([calibration, heldout]).encode()).hexdigest()
    identity = {
        "task": TASK, "mode": args.mode, "model": pilot.MODEL,
        "model_commit_sha": pilot.REVISION if args.mode == "real" else None,
        "corpus_sha256": corpus_sha, "calibration_positions": min(args.calibration_positions, sum(map(len, calibration))),
        "manifest_sha256": manifest_sha, "pilot_sha256": p1.digest(pilot.__file__),
        "script_sha256": p1.digest(__file__), "torch_version": str(torch.__version__), "gpu": gpu,
    }

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frost-capture-") as temp, tempfile.TemporaryDirectory(
        prefix=".frost-export-", dir=args.out_dir,
    ) as stage_dir:
        work, stage = Path(temp), Path(stage_dir)
        directories = [args.checkpoint_dir / f"layer-{i:04d}" for i in range(len(layers))]
        records = [layer_checkpoint(path, identity, i) for i, path in enumerate(directories)]
        pending = [i for i, record in enumerate(records) if record is None]
        if pending:
            pilot.capture_layers(model, layers, pending, calibration, work, device, guard, args.calibration_positions)
        reference = capture_heldout(model, layers, heldout, work, device, guard)
        for i in pending:
            directory = directories[i]
            directory.mkdir(exist_ok=True)
            record = fit_layer(layers[i], work, i, directory, guard)
            records[i] = dict(record, identity=identity)
            p1.write_json(directory / "complete.json", records[i], CAP)
        checkpoints = list(zip(directories, records, strict=True))
        count, _, width = records[0]["down_proj"]["shape"]
        try:
            smoke = pilot.resume_smoke(
                [(path / "down-k64.jsonl", None) for path in directories[:20]],
                work / "smoke", (count, width), "margin", guard,
            )
        except RuntimeError as error:
            smoke = {"passed": False, "exact_checksum_parity": False, "layers": 20, "interrupted_after": 10,
                         "peak_rss_mib": p1.peak_rss() / p1.MIB, "error": str(error)}
        for experts, (path, record) in zip(layers, checkpoints, strict=True):
            pilot.apply_profile(pilot.expert_weights(experts), path, {"frost4": record["baseline"]}, "frost4", guard)
        matched_mse = fixed_input_mse(layers, reference, work, device, guard)
        matched = pilot.heldout_metrics(model, heldout, reference, device, guard)["heldout_logit_kld"]
        for experts, (path, record) in zip(layers, checkpoints, strict=True):
            item = record["down_proj"]
            load_decoder(experts, path / item["file"], item, guard)
        candidate_mse = fixed_input_mse(layers, reference, work, device, guard)
        candidate = pilot.heldout_metrics(model, heldout, reference, device, guard)["heldout_logit_kld"]
        files = [CODEBOOKS, "receipt.json"]
        if args.export_gguf_layers:
            export_gguf(stage / GGUF, checkpoints[0], manifest_sha, guard)
            files.append(GGUF)
        metadata = {
            "task": TASK, "activation_dtype": "float32", "activation_block_k": K, "storage_block_weights": STORAGE,
            "projection": "down_proj", "codec": pilot.CODEC,
            "layers": [
                {"layer": row["layer"], "down_proj": row["down_proj"],
                 "objective_sha256": row["objective_sha256"], "down_capture_sha256": row["down_capture_sha256"]}
                for row in records
            ],
        }
        p1.write_json(stage / CODEBOOKS, metadata, CAP)
        peak = p1.peak_rss()
        rss_passed = 0 < peak < CAP
        receipt = {
            **identity, "layers": len(layers), "recalibrated_projections": ["down_proj"],
            "activation_block_k": K, "activation_dtype": "float32", "storage_block_weights": STORAGE,
            "baseline_evidence": "EIR@edf5ed651",
            "baseline_heldout_logit_kld": BASELINE_KLD, "promotion_kld_threshold": THRESHOLD,
            "held_baseline_corpus_matches": corpus_sha == HELD_CORPUS,
            "matched_baseline_heldout_logit_kld": matched, "heldout_logit_kld": candidate,
            "heldout_logit_kld_delta_vs_matched": candidate - matched,
            "heldout_logit_kld_delta_vs_recorded_baseline": candidate - BASELINE_KLD,
            "heldout_logit_kld_delta_vs_threshold": candidate - THRESHOLD,
            "matched_baseline_fixed_input_routed_mse": matched_mse,
            "candidate_fixed_input_routed_mse": candidate_mse,
            "heldout_positions": sum(len(ids) - 1 for ids in heldout),
            "kld_scope": "paired full-model teacher-forced logits against one unquantized BF16 reference",
            "accumulator": "exact signed K64 integer sums, FP32 scales and ascending group accumulation",
            "gate_up_scope": "shared legacy pilot FROST4 packed weights",
            "wall_seconds_before_packaging": time.monotonic() - started,
            "peak_rss_bytes": peak, "peak_rss_mib": peak / p1.MIB, "peak_rss_lt_16_gib": rss_passed,
            "resume_smoke": smoke, "gguf_exported_layers": [0] if args.export_gguf_layers else [],
            "verdict": promotion_verdict(candidate, matched, rss_passed, smoke),
        }
        p1.write_json(stage / "receipt.json", receipt, CAP)
        export_bundle(stage, args.out_dir, args.out_tar, files)
    return receipt


def _default_manifest():
    local = Path(__file__).with_name("colab_prep_manifest.json")
    if local.is_file():
        return local
    return Path(__file__).resolve().parents[2] / "data/quant_frost_mf_oracle_calib_stream_20270101/colab_prep_manifest.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["dry", "real"])
    parser.add_argument("--manifest", type=Path, default=_default_manifest())
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--calibration-jsonl", type=Path)
    parser.add_argument("--heldout-jsonl", type=Path)
    parser.add_argument("--calibration-positions", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--gpu-hours", type=float, default=3.0)
    parser.add_argument("--export-gguf-layers", type=int, choices=[0, 1], default=0)
    args = parser.parse_args(argv)
    if args.mode == "real" and not all((args.snapshot_dir, args.calibration_jsonl, args.heldout_jsonl)):
        parser.error("real mode requires --snapshot-dir, --calibration-jsonl and --heldout-jsonl")
    if args.max_tokens < 2 or args.calibration_positions < 1 or not 0 < args.gpu_hours <= 4:
        parser.error("invalid token or time budget")
    args.checkpoint_dir = args.checkpoint_dir or args.out_dir.with_name(args.out_dir.name + "-checkpoints")
    args.out_tar = args.out_tar or args.out_dir.with_suffix(".tar.gz")
    if args.out_tar.resolve() in {(args.out_dir / name).resolve() for name in ARTIFACTS}:
        parser.error("--out-tar overlaps a bundle artifact")
    return args


def main():
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
