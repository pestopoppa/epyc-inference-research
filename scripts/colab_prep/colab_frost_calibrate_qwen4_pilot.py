"""Frozen Qwen4 FROST pilot with independent packed expert payloads in GGUF v3.

Real mode requires a BF16-capable CUDA GPU, Transformers with native Qwen4
support, the pinned Hub snapshot, and separate calibration/holdout JSONL files
(rows with "text" or "prompt_tokens"). PLE lookup reads BF16 rows from disk.
GGUF stores the pilot bitstreams as standard I8 tensors for stock reader support.
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import tarfile
import tempfile
import time
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import frost_calib_stream_and_mf_oracle as p1
else:
    import frost_calib_stream_and_mf_oracle as p1


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
CAP = 16 * p1.GIB
BLOCK = 128
CHUNK_BLOCKS = 8192
PROFILES = {
    "frost3.5": {"gate": 3, "up": 3, "down": 4},
    "frost4": {"gate": 4, "up": 4, "down": 4},
    "naive4": {"gate": 4, "up": 4, "down": 4},
}
CODEC = "epyc.frost.pilot.v1"
FORMAT = (
    "Per 128 weights: little-endian binary16 scale magnitude with bank in sign bit, "
    "16 one-bit row selectors (one per eight weights), then 128 codes. "
    "Codes and selectors are packed least-significant bits first. Tables contain signed int8 levels."
)


def load_manifest(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    checks = p1.oracle_checks()
    rss = manifest.get("measured_dry_run_rss_mib")
    cap = manifest.get("ram_cap_gib")
    if (
        manifest.get("schema") != "quant.frost-mf.colab-prep.v1"
        or manifest.get("script") != "scripts/colab_prep/frost_calib_stream_and_mf_oracle.py"
        or manifest.get("script_sha256") != p1.digest(p1.__file__)
        or manifest.get("ready_for_s4_colab") is not True
        or manifest.get("pilot_gpu_count") != 1
        or not isinstance(cap, (int, float))
        or not 0 < cap <= 16
        or not isinstance(rss, (int, float))
        or not 0 < rss < cap * 1024
        or manifest.get("checkpoint_layout") !=
        "Per expert: width float64 LE alpha values, then width migrated diagonal values"
        or not all(checks.values())
        or set(manifest.get("exact_integer_oracle_parity_checks", {})) != checks.keys()
        or any(value is not True for value in manifest["exact_integer_oracle_parity_checks"].values())
    ):
        raise ValueError("invalid or unverified S3 P1 calibration manifest")
    return hashlib.sha256(raw).hexdigest()


class TensorStore:
    """Bounded pread of safetensors payloads, with no shard-sized mmap residency."""

    def __init__(self, snapshot):
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        self.entries = {}
        for shard in sorted(set(index["weight_map"].values())):
            if Path(shard).name != shard:
                raise ValueError(f"invalid safetensors shard name: {shard}")
            path = snapshot / shard
            with path.open("rb") as source:
                size, = struct.unpack("<Q", source.read(8))
                if size > 100 * p1.MIB:
                    raise ValueError("safetensors header exceeds bound")
                header = json.loads(source.read(size))
            for name, info in header.items():
                if index["weight_map"].get(name) == shard:
                    start, end = info["data_offsets"]
                    self.entries[name] = (
                        path, size + 8 + start, end - start, tuple(info["shape"]), info["dtype"],
                    )
            p1.check_memory(CAP)
        if self.entries.keys() != index["weight_map"].keys():
            raise ValueError("safetensors index and shard headers disagree")

    @staticmethod
    def read_at(fd, size, offset):
        data = bytearray(os.pread(fd, size, offset))
        if len(data) != size:
            raise OSError("short safetensors read")
        return data

    def copy(self, name, target, *, bf16_only=False):
        path, offset, total, shape, dtype = self.entries[name]
        types = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}
        if (
            shape != tuple(target.shape) or dtype not in types
            or (bf16_only and dtype != "BF16")
            or total != target.numel() * types[dtype].itemsize
        ):
            raise ValueError(f"unsupported safetensors shape or dtype for {name}: {shape}, {dtype}")
        width = types[dtype].itemsize
        flat = target.view(-1)
        with path.open("rb", buffering=0) as source:
            for start in range(0, flat.numel(), (16 * p1.MIB) // width):
                stop = min(start + (16 * p1.MIB) // width, flat.numel())
                p1.check_memory(CAP, 32 * p1.MIB)
                payload = self.read_at(source.fileno(), (stop - start) * width, offset + start * width)
                flat[start:stop].copy_(torch.frombuffer(payload, dtype=types[dtype]))

    def ngram_lookup(self, names, shape):
        rows, width = shape
        stride = width * 2
        ends = [0]
        for name in names:
            _, _, size, dimensions, dtype = self.entries[name]
            if len(dimensions) != 2 or dimensions[1] != width or dtype != "BF16":
                raise ValueError(f"invalid BF16 PLE shard: {name}")
            if size != dimensions[0] * stride:
                raise ValueError(f"invalid PLE shard size: {name}")
            ends.append(ends[-1] + dimensions[0])
        if ends[-1] != rows:
            raise ValueError("incomplete PLE n-gram table")

        def lookup(ids):
            unique, inverse = torch.unique(ids.cpu().reshape(-1), sorted=True, return_inverse=True)
            indices = unique.tolist()
            if indices and (indices[0] < 0 or indices[-1] >= rows):
                raise IndexError("PLE n-gram row outside checkpoint")
            p1.check_memory(CAP, 4 * ids.numel() * stride)
            gathered = bytearray(len(indices) * stride)
            with ExitStack() as stack:
                sources = {}
                for i, index in enumerate(indices):
                    shard = bisect_right(ends, index) - 1
                    path, offset, *_ = self.entries[names[shard]]
                    if path not in sources:
                        sources[path] = stack.enter_context(path.open("rb", buffering=0))
                    row = self.read_at(sources[path].fileno(), stride, offset + (index - ends[shard]) * stride)
                    gathered[i * stride:(i + 1) * stride] = row
            if not indices:
                return torch.empty((*ids.shape, width), device=ids.device, dtype=torch.bfloat16)
            values = torch.frombuffer(gathered, dtype=torch.bfloat16).view(-1, width)
            return values[inverse].view(*ids.shape, width).to(ids.device)

        return lookup


def model_commit(config, api):
    commit = getattr(config, "_commit_hash", None) or api.model_info(MODEL, revision=REVISION).sha
    if commit != REVISION:
        raise ValueError(f"expected frozen Qwen4 commit {REVISION}, got {commit}")
    return commit


def checkpoint_names(name):
    yield name
    if name.startswith("model."):
        yield name.replace("model.", "model.language_model.", 1)


def install_weights(model, store, split_ngram_parts, device):
    entries = store.entries
    for name, param in list(model.named_parameters()):
        parent_name, field = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        candidates = tuple(checkpoint_names(name))
        if param.ndim == 3 and name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            candidates += tuple(checkpoint_names(name + ".weight"))
        source = next((key for key in candidates if key in entries), None)
        if name.endswith(".ngram_embedding.weight"):
            shards = [source] if source else []
            if not shards:
                for prefix in candidates:
                    pattern = re.compile(re.escape(prefix[:-len("weight")]) + r"shard_(\d+)\.weight")
                    numbered = {int(match[1]): key for key in entries if (match := pattern.fullmatch(key))}
                    if numbered:
                        numbers = sorted(numbered)
                        if len(numbers) != split_ngram_parts or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
                            raise ValueError("missing or noncontiguous PLE shards")
                        shards = [numbered[number] for number in numbers]
                        break
            parent.forward = store.ngram_lookup(shards, tuple(param.shape))
            continue
        target = torch.empty(param.shape, dtype=torch.bfloat16, device=device)
        if source:
            store.copy(source, target, bf16_only=".experts." in name)
        elif name == "lm_head.weight" and model.config.tie_word_embeddings:
            target = model.get_input_embeddings().weight
        elif param.ndim == 3 and name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            # Transformers exposes fused tensors even for separate checkpoint projections.
            for index in range(target.shape[0]):
                pieces = (("gate_proj", target[index].chunk(2)[0]), ("up_proj", target[index].chunk(2)[1]))
                if field == "down_proj":
                    pieces = (("down_proj", target[index]),)
                for projection, view in pieces:
                    keys = checkpoint_names(f"{parent_name}.{index}.{projection}.weight")
                    key = next((key for key in keys if key in entries), None)
                    if key is None:
                        raise ValueError(f"missing BF16 expert projection: {parent_name}.{index}.{projection}")
                    store.copy(key, view, bf16_only=True)
        else:
            raise ValueError(f"missing checkpoint parameter: {name}")
        setattr(parent, field, torch.nn.Parameter(target, requires_grad=False))
    for name, buffer in list(model.named_buffers()):
        parent_name, field = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        if buffer.is_meta:
            raise ValueError(f"uninitialized model buffer: {name}")
        target = buffer.to(device)
        source = next((key for key in checkpoint_names(name) if key in entries), None)
        if source:
            store.copy(source, target)
        setattr(parent, field, target)


def load_real_model(guard):
    from accelerate import init_empty_weights
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    commit = model_commit(cfg, HfApi())
    snapshot = Path(snapshot_download(
        MODEL, revision=commit, allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
    ))
    cfg = cfg.get_text_config()
    if cfg.model_type != "qwen4_moe_text" or cfg.hidden_act != "silu" or cfg.num_hidden_layers != 40:
        raise ValueError("unexpected frozen Qwen4 text configuration")
    if getattr(cfg, "quantization_config", None):
        raise ValueError("real calibration requires the unquantized BF16 snapshot")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="eager",
        )
    store = TensorStore(snapshot)
    install_weights(model, store, cfg.split_ngram_parts, "cuda:0")
    guard()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=commit, trust_remote_code=True)
    return model.eval(), tokenizer, commit


def expert_weights(experts):
    fused, down = experts.gate_up_proj, experts.down_proj
    if fused.ndim != 3 or down.ndim != 3:
        raise ValueError("expected stacked Qwen4 expert projections")
    count, width, hidden = down.shape[0], down.shape[2], down.shape[1]
    if fused.shape != (count, 2 * width, hidden):
        raise ValueError("inconsistent fused gate/up/down shapes")
    gate, up = fused.chunk(2, dim=1)
    return {"gate": gate, "up": up, "down": down}


def prompts(path, tokenizer, max_tokens):
    result = []
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            ids = row.get("prompt_tokens")
            if ids is None:
                ids = tokenizer(row["text"], add_special_tokens=True,
                                truncation=True, max_length=max_tokens).input_ids
            if not isinstance(ids, list):
                raise ValueError(f"expected a token list in {path}")
            ids = tuple(ids[:max_tokens])
            if len(ids) < 2 or any(type(token) is not int or not 0 <= token < len(tokenizer) for token in ids):
                raise ValueError(f"invalid prompt tokens in {path}")
            result.append(ids)
            p1.check_memory(CAP)
    if not result:
        raise ValueError(f"empty corpus: {path}")
    return result


def logits(model, tokens, device):
    result = model(input_ids=torch.tensor([tokens], device=device),
                   use_cache=False, output_router_logits=False).logits[0].float()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite held-out or calibration logits")
    return result


def capture_hook(experts, layer, directory, gaps, positions=None):
    """Stream routed projection inputs in the token order used by the LM head."""
    def capture(_module, args):
        states, indices, probabilities = args
        states = states.reshape(-1, states.shape[-1])
        if indices.shape != probabilities.shape or indices.shape[0] != len(states) or len(states) != len(gaps):
            raise ValueError(f"unexpected expert dispatch at layer {layer}")
        if positions is not None:
            states, indices = states[positions], indices[positions]
            probabilities = probabilities[positions]
            selected_gaps = gaps[positions]
        else:
            selected_gaps = gaps
        order = indices.flatten().argsort(stable=True)
        selected, counts = indices.flatten()[order].unique_consecutive(return_counts=True)
        order_by_expert = order.split(counts.tolist())
        with (directory / f"{layer}.in").open("a") as inputs, (directory / f"{layer}.down").open("a") as downs:
            for expert, slots in zip(selected.tolist(), order_by_expert, strict=True):
                if not 0 <= expert < experts.down_proj.shape[0]:
                    raise ValueError("invalid dispatched Qwen4 expert")
                tokens = slots // indices.shape[1]
                x = states[tokens]
                gate, up = F.linear(x, experts.gate_up_proj[expert]).chunk(2, dim=-1)
                hidden = F.silu(gate) * up
                probabilities_cpu = probabilities.flatten()[slots].detach().cpu().float().numpy()
                gaps_cpu = selected_gaps[tokens].detach().cpu().float().numpy()
                x_cpu = x.detach().cpu().float().numpy()
                hidden_cpu = hidden.detach().cpu().float().numpy()
                for xrow, hrow, probability, gap in zip(
                    x_cpu, hidden_cpu, probabilities_cpu, gaps_cpu, strict=True,
                ):
                    record = {"expert": expert, "probability": float(probability), "logit_gap": float(gap)}
                    inputs.write(json.dumps(dict(record, hidden=xrow.tolist()), separators=(",", ":")) + "\n")
                    downs.write(json.dumps(dict(record, hidden=hrow.tolist()), separators=(",", ":")) + "\n")
                p1.check_memory(CAP)
    return capture


def sampled_positions(corpus, budget):
    """Uniform deterministic token-position sample across the full corpus."""
    total = sum(map(len, corpus))
    count = min(total, budget)
    sample = iter(((2 * index + 1) * total) // (2 * count) for index in range(count))
    next_position = next(sample, total)
    offset = 0
    for tokens in corpus:
        selected = []
        end = offset + len(tokens)
        while next_position < end:
            selected.append(next_position - offset)
            next_position = next(sample, total)
        yield selected
        offset = end


def capture_layers(model, layers, pending, calibration, directory, device, guard, budget):
    for tokens, sample in zip(calibration, sampled_positions(calibration, budget), strict=True):
        if not sample:
            continue
        positions = torch.tensor(sample, device=device)
        values = logits(model, tokens, device)
        top = values.topk(2).values
        gaps = top[:, 0] - top[:, 1]
        del values
        with ExitStack() as stack:
            for index in pending:
                experts = layers[index]
                hook = experts.register_forward_pre_hook(capture_hook(experts, index, directory, gaps, positions))
                stack.callback(hook.remove)
            logits(model, tokens, device)
        guard()


def resume_smoke(captures, directory, dimensions, mode, guard):
    """Compare an uninterrupted initial 20 layers against a 10+10 restart."""
    if len(captures) != 20:
        raise ValueError("smoke requires twenty initial transformer layers")
    full, resumed = directory / "full", directory / "resumed"
    p1.calibrate_layers(captures, full, *dimensions, mode, CAP)
    p1.calibrate_layers(captures[:10], resumed, *dimensions, mode, CAP)
    prefix = {path.name: (p1.digest(path), path.stat().st_mtime_ns) for path in resumed.iterdir()}
    p1.calibrate_layers(captures, resumed, *dimensions, mode, CAP)
    if any((p1.digest(resumed / name), (resumed / name).stat().st_mtime_ns) != value
           for name, value in prefix.items()):
        raise RuntimeError("resume rewrote a completed layer")
    expected = {path.name: p1.digest(path) for path in full.iterdir()}
    actual = {path.name: p1.digest(path) for path in resumed.iterdir()}
    if expected != actual:
        raise RuntimeError("20/10 checkpoint resume diverged")
    guard()
    return {
        "passed": True, "exact_checksum_parity": True, "layers": 20, "interrupted_after": 10,
        "peak_rss_mib": p1.peak_rss() / p1.MIB,
        "stats_sha256": [actual[f"layer-{index:04d}.bin"] for index in range(20)],
    }


def pack_fields(values, bits):
    shifts = torch.arange(8, device=values.device, dtype=torch.int32)
    words = (values.reshape(*values.shape[:-1], -1, 8).int() << (shifts * bits)).sum(-1, dtype=torch.int32)
    return ((words[..., None] >> (shifts[:bits] * 8)) & 255).to(torch.uint8).flatten(-2)


def unpack_fields(data, bits):
    shifts = torch.arange(8, device=data.device, dtype=torch.int32)
    words = (data.reshape(*data.shape[:-1], -1, bits).int() << (shifts[:bits] * 8)).sum(-1, dtype=torch.int32)
    return ((words[..., None] >> (shifts * bits)) & ((1 << bits) - 1)).long().flatten(-2)


def scale_bytes(scale, bank):
    # Only the on-disk scale field uses binary16. The model stays BF16.
    raw = scale.to(torch.float16).view(torch.int16).int() | (bank.int() << 15)
    return torch.stack((raw & 255, (raw >> 8) & 255), dim=-1).to(torch.uint8)


def read_scale(data):
    raw = data[:, 0].int() | (data[:, 1].int() << 8)
    return (raw & 32767).to(torch.int16).view(torch.float16).float(), (raw >> 15).long()


def normalized(blocks):
    scale = (blocks.abs().amax(dim=1) / 127).clamp_min(2 ** -24).to(torch.float16).float()
    return blocks / scale[:, None], scale


def fit_books(sample, bits):
    """Fit signed int8 quantiles for two block classes and two group classes."""
    values, _ = normalized(sample)
    spread = values.square().mean(dim=1)
    group = values.view(-1, 16, 8)
    q = torch.linspace(0, 1, 1 << bits, device=sample.device)
    books = []
    for bank_mask in (spread <= spread.median(), spread > spread.median()):
        subset = group[bank_mask]
        if subset.numel() == 0:
            subset = group
        energy = subset.square().mean(dim=-1)
        rows = []
        for mask in (energy <= energy.median(), energy > energy.median()):
            examples = subset[mask]
            if examples.numel() == 0:
                examples = subset
            rows.append(torch.quantile(examples.flatten(), q).round().clamp(-127, 127).to(torch.int8))
        books.append(torch.stack(rows))
    return torch.stack(books)


def encode_frost(blocks, diagonal, books, bits):
    values, scale = normalized(blocks)
    values = values.view(-1, 16, 8)
    diagonal = diagonal.view_as(values)
    candidates = []
    for bank in books.float():
        codes, predictions, costs = [], [], []
        for row in bank:
            code = torch.bucketize(values, (row[1:] + row[:-1]) * 0.5)
            predicted = row[code]
            codes.append(code)
            predictions.append(predicted)
            costs.append(((predicted - values).square() * diagonal).sum(dim=-1))
        choose = costs[1] < costs[0]
        candidates.append((
            choose, torch.where(choose[..., None], codes[1], codes[0]),
            torch.where(choose[..., None], predictions[1], predictions[0]),
            torch.minimum(*costs).sum(dim=-1),
        ))
    a, b = candidates
    bank = b[3] < a[3]
    selectors = torch.where(bank[:, None], b[0], a[0])
    codes = torch.where(bank[:, None, None], b[1], a[1]).flatten(1)
    decoded = torch.where(bank[:, None, None], b[2], a[2]).flatten(1) * scale[:, None]
    packed = torch.cat((scale_bytes(scale, bank), pack_fields(selectors, 1), pack_fields(codes, bits)), dim=1)
    return packed, decoded, bank


def decode_frost(packed, books, bits):
    scale, bank = read_scale(packed)
    selectors = unpack_fields(packed[:, 2:4], 1)
    codes = unpack_fields(packed[:, 4:], bits).view(-1, 16, 8)
    return books[bank[:, None, None], selectors[..., None], codes].float().flatten(1) * scale[:, None]


def verify_integer_oracle(packed, decoded, books, bits):
    """Check actual packed samples against P1's sign-bank, lattice and integer dot oracle."""
    values = books.cpu().tolist()
    actual = decode_frost(packed, books, bits).cpu()
    if not torch.equal(actual, decoded.cpu()):
        raise RuntimeError("packed FROST reconstruction diverged")
    for row, reconstruction in zip(packed.cpu(), actual, strict=True):
        payload = bytes(row.tolist())
        scale_bits = int.from_bytes(payload[:2], "little")
        selectors = int.from_bytes(payload[2:4], "little")
        codes = int.from_bytes(payload[4:], "little")
        for group in range(16):
            unpacked = [(codes >> ((8 * group + j) * bits)) & ((1 << bits) - 1) for j in range(8)]
            levels, scale = p1.decode_frost_group(unpacked, (selectors >> group) & 1, scale_bits, values)
            if [float(level * scale) for level in levels] != reconstruction[group * 8:(group + 1) * 8].tolist():
                raise RuntimeError("P1 integer oracle reconstruction diverged")
            activations = [p1.mf_lattice(code, 1, [(0, 1), (2, 3)], 4) for code in range(8)]
            exact = p1.exact_dot([(levels, activations, scale)])
            observed = sum(weight * act for weight, act in zip(
                reconstruction[group * 8:(group + 1) * 8].tolist(), activations, strict=True,
            ))
            if float(exact) != observed:
                raise RuntimeError("P1 integer dot oracle diverged")


def encode_naive(blocks):
    scale = (blocks.abs().amax(dim=1) / 7).clamp_min(2 ** -24).to(torch.float16).float()
    codes = (blocks / scale[:, None]).round().clamp(-7, 7)
    packed = torch.cat((scale_bytes(scale, torch.zeros_like(scale)), pack_fields(codes + 8, 4)), dim=1)
    return packed, codes * scale[:, None]


def decode_naive(packed):
    scale, _ = read_scale(packed)
    return (unpack_fields(packed[:, 2:], 4).float() - 8) * scale[:, None]


def projection_stats(input_stats, down_stats, device):
    alpha = down_stats[:, 0, :]
    # Migrate unit rows/columns through P1 to get broadcast factors for real matrices.
    factors = []
    for row, migrated in zip(alpha, down_stats[:, 1, :], strict=True):
        original = (migrated * row ** 2).tolist()
        up, down, diagonal = p1.migrate_swiglu([[1.0]] * len(row), [[1.0] * len(row)], original, row.tolist())
        factors.append(([value[0] for value in up], down[0], diagonal))
    up, down, diagonal = torch.tensor(factors, device=device, dtype=torch.float32).unbind(dim=1)
    inputs = torch.as_tensor(input_stats[:, 1, :] * input_stats[:, 0, :] ** 2, device=device, dtype=torch.float32)
    original_down = torch.as_tensor(down_stats[:, 1, :] * alpha ** 2, device=device, dtype=torch.float32)
    return inputs, original_down, diagonal, up, down


def projection_values(matrix, offset, length, factor, axis, diagonal):
    columns = matrix.shape[1]
    positions = torch.arange(offset, offset + length, device=matrix.device)
    weights = matrix.reshape(-1)[offset:offset + length].float()
    column = positions % columns
    if factor is None:
        return weights, weights, diagonal[column], None
    scale = factor[positions // columns if axis == 0 else column]
    return weights, weights * scale, diagonal[column], scale


def quantize_projection(weight, output, profile, projection, stats, guard):
    bits = PROFILES[profile][projection]
    naive = profile == "naive4"
    block_size = 32 if naive else BLOCK
    count, height, width = weight.shape
    per_expert = height * width
    if not per_expert or per_expert % block_size:
        raise ValueError(f"{projection} expert matrix must contain whole quantization blocks")
    inputs, original_down, migrated_down, up, down = stats
    diagonal = (original_down if naive else migrated_down) if projection == "down" else inputs
    factor = None if naive else {"gate": None, "up": up, "down": down}[projection]
    axis = 0 if projection == "up" else 1
    book = None
    if not naive:
        sample = []
        for index in range(count):
            stride = max(1, per_expert // BLOCK // 32)
            offsets = torch.arange(0, per_expert // BLOCK, stride, device=weight.device)[:32, None] * BLOCK
            offsets = offsets + torch.arange(BLOCK, device=weight.device)
            values = weight[index].reshape(-1)[offsets].float()
            if factor is not None:
                values *= factor[index][offsets // width if axis == 0 else offsets % width]
            sample.append(values)
        book = fit_books(torch.cat(sample), bits)
    totals = torch.zeros(4, dtype=torch.float64, device=weight.device)
    verified = [False, False]
    stored = 0
    with p1.atomic_file(output, CAP) as dest:
        for index in range(count):
            for offset in range(0, per_expert, block_size * CHUNK_BLOCKS):
                length = min(block_size * CHUNK_BLOCKS, per_expert - offset)
                original, migrated, measure, scaling = projection_values(
                    weight[index], offset, length, None if factor is None else factor[index],
                    axis, diagonal[index],
                )
                blocks = migrated.view(-1, block_size)
                if naive:
                    packed, decoded = encode_naive(blocks)
                    bank_count = 0
                else:
                    packed, decoded, banks = encode_frost(blocks, measure.view_as(blocks), book, bits)
                    for bank in range(2):
                        if not verified[bank]:
                            found = (banks == bank).nonzero()[:1].flatten()
                            if found.numel():
                                verify_integer_oracle(packed[found], decoded[found], book, bits)
                                verified[bank] = True
                    bank_count = banks.sum()
                # Replay uses the decoded matrices after conversion to BF16.
                replay = decoded.reshape(-1).bfloat16().float()
                restored = replay if scaling is None else replay / scaling
                totals[0] += (restored - original).square().sum(dtype=torch.float64)
                totals[1] += ((replay - migrated).square() * measure).sum(dtype=torch.float64)
                totals[2] += measure.sum(dtype=torch.float64)
                totals[3] += bank_count
                data = packed.cpu().numpy()
                dest.write(memoryview(data))
                stored += data.nbytes
                guard()
    sse, weighted_sse, diagonal_sum, bank_one = totals.tolist()
    blocks = weight.numel() // block_size
    return {
        "shape": list(weight.shape), "bits": bits, "bytes": stored, "weights": weight.numel(),
        "sse": sse, "weighted_sse": weighted_sse, "diagonal_sum": diagonal_sum,
        "bank_block_counts": None if naive else [blocks - int(bank_one), int(bank_one)],
        "oracle_checked_banks": None if naive else verified,
        "codebooks": None if naive else book.cpu().tolist(),
        "sha256": p1.digest(output), "file": output.name,
    }


def apply_projection(weight, path, item, naive, guard):
    bits = item["bits"]
    block_size = 32 if naive else BLOCK
    block_bytes = 18 if naive else 4 + BLOCK * bits // 8
    book = None if naive else torch.tensor(item["codebooks"], dtype=torch.int8, device=weight.device)
    with path.open("rb") as source:
        for matrix in weight.unbind():
            flat = matrix.view(-1)
            for offset in range(0, flat.numel(), CHUNK_BLOCKS * block_size):
                count = min(CHUNK_BLOCKS, (flat.numel() - offset) // block_size)
                raw = bytearray(source.read(count * block_bytes))
                if len(raw) != count * block_bytes:
                    raise ValueError(f"short packed tensor: {path}")
                packed = torch.frombuffer(raw, dtype=torch.uint8).view(count, block_bytes).to(weight.device)
                values = decode_naive(packed) if naive else decode_frost(packed, book, bits)
                flat[offset:offset + count * block_size].copy_(values.flatten())
                guard()
        if source.read(1):
            raise ValueError(f"excess packed tensor bytes: {path}")


def apply_profile(weights, directory, rows, profile, guard):
    for projection, weight in weights.items():
        item = rows[profile][projection]
        if list(weight.shape) != item["shape"]:
            raise ValueError("packed checkpoint shape does not match model")
        apply_projection(weight, directory / item["file"], item, profile == "naive4", guard)


def heldout_reference(model, layers, heldout, directory, device, guard):
    paths = []
    for index, ids in enumerate(heldout):
        path = directory / f"holdout-{index:04d}"
        path.mkdir()

        def save(file, value):
            with p1.atomic_file(file, CAP) as dest:
                np.save(dest, value.detach().cpu().float().numpy(), allow_pickle=False)

        with ExitStack() as stack:
            for layer, experts in enumerate(layers):
                def save_output(_module, _args, output, layer=layer):
                    save(path / f"{layer}.npy", output.reshape(-1, output.shape[-1])[:-1])

                handle = experts.register_forward_hook(save_output)
                stack.callback(handle.remove)
            values = logits(model, ids, device)[:-1].log_softmax(dim=-1)
        save(path / "logits.npy", values)
        paths.append(path)
        guard()
    return paths


def heldout_metrics(model, heldout, reference, device, guard, routed=None):
    total, positions = 0.0, 0
    output_sse, output_count = 0.0, 0
    for ids, path in zip(heldout, reference, strict=True):
        with ExitStack() as stack:
            if routed is not None:
                layer, experts = routed

                def measure(_module, _args, output):
                    nonlocal output_sse, output_count
                    reference_output = torch.from_numpy(np.load(path / f"{layer}.npy", allow_pickle=False)).to(device)
                    actual = output.reshape(-1, output.shape[-1])[:-1].float()
                    if reference_output.shape != actual.shape:
                        raise ValueError("held-out expert outputs do not match reference shape")
                    output_sse += (reference_output - actual).square().sum(dtype=torch.float64).item()
                    output_count += actual.numel()

                handle = experts.register_forward_hook(measure)
                stack.callback(handle.remove)
            logq = logits(model, ids, device)[:-1].log_softmax(dim=-1)
        logp = torch.from_numpy(np.load(path / "logits.npy", allow_pickle=False)).to(device)
        if logp.shape != logq.shape:
            raise ValueError("held-out logits do not match BF16 reference shape")
        total += (logp.exp() * (logp - logq)).sum(dtype=torch.float64).item()
        positions += len(logp)
        guard()
    if routed is not None and not output_count:
        raise ValueError("held-out replay did not call the routed expert module")
    return {
        "heldout_logit_kld": max(0.0, total / positions),
        "heldout_routed_output_mse": output_sse / output_count if output_count else None,
        "heldout_routed_output_elements": output_count,
    }


def metric_summary(items, evaluation):
    weights = sum(item["weights"] for item in items)
    stored = sum(item["bytes"] for item in items)
    denominator = sum(item["diagonal_sum"] for item in items)
    return {
        "weights": weights, "packed_bytes": stored, "effective_bpw": float(p1.bits_per_weight(stored, weights)),
        "reconstruction_mse": sum(item["sse"] for item in items) / weights,
        "output_weighted_activation_mse": sum(item["weighted_sse"] for item in items) / denominator
        if denominator else None,
        **evaluation,
    }


def fit_layer(model, experts, layer, captures, directory, mode, evaluate, guard):
    weights = expert_weights(experts)
    count, hidden, width = weights["down"].shape
    streams = {}
    for kind, dimension in (("in", hidden), ("down", width)):
        stats_directory = directory / kind
        p1.calibrate_layers([(captures / f"{layer}.{kind}", None)], stats_directory, count, dimension, mode, CAP)
        streams[kind] = np.fromfile(stats_directory / "layer-0000.bin", dtype="<f8").reshape(count, 2, dimension)
        guard()
    stats = projection_stats(streams["in"], streams["down"], weights["gate"].device)
    rows = {}
    metrics = {}
    originals = {name: tensor.clone() for name, tensor in weights.items()}
    for profile in PROFILES:
        rows[profile] = {}
        for projection, tensor in weights.items():
            if profile == "frost4" and projection == "down":
                rows[profile][projection] = rows["frost3.5"][projection]
                continue
            name = f"{profile}.{projection}.packed"
            rows[profile][projection] = quantize_projection(tensor, directory / name, profile, projection, stats, guard)
        try:
            apply_profile(weights, directory, rows, profile, guard)
            evaluation = evaluate(model, routed=(layer, experts))
        finally:
            for name, tensor in weights.items():
                tensor.copy_(originals[name])
        metrics[profile] = metric_summary(list(rows[profile].values()), evaluation)
    artifacts = {}
    for kind in ("in", "down"):
        for suffix in ("json", "bin"):
            relative = f"{kind}/layer-0000.{suffix}"
            artifacts[relative] = p1.digest(directory / relative)
    for arm in rows.values():
        for item in arm.values():
            artifacts[item["file"]] = item["sha256"]
    return {"layer": layer, "profiles": rows, "metrics": metrics, "artifacts": artifacts}


def load_checkpoint(directory, identity, layer):
    path = directory / "complete.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("identity") != identity or record.get("layer") != layer:
        raise ValueError(f"checkpoint identity mismatch: {path}")
    if set(record["profiles"]) != PROFILES.keys() or set(record["metrics"]) != PROFILES.keys():
        raise ValueError(f"incomplete layer checkpoint: {path}")
    for profile, projections in record["profiles"].items():
        if projections.keys() != PROFILES[profile].keys():
            raise ValueError(f"incomplete projection checkpoint: {path}")
        for item in projections.values():
            if record["artifacts"].get(item["file"]) != item["sha256"]:
                raise ValueError(f"checkpoint tensor checksum mismatch: {path}")
    for name in ("in/layer-0000.bin", "down/layer-0000.bin"):
        if name not in record["artifacts"]:
            raise ValueError(f"missing P1 statistics: {path}")
    for name, checksum in record["artifacts"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or p1.digest(directory / relative) != checksum:
            raise ValueError(f"checkpoint artifact checksum mismatch: {directory / relative}")
    p1.check_memory(CAP)
    return record


def publish_layer(stage, directory, record, identity):
    for name in record["artifacts"]:
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage / name, dest)
    for folder in (directory / "in", directory / "down"):
        fd = os.open(folder, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    p1.write_json(directory / "complete.json", dict(record, identity=identity), CAP)


def write_gguf(path, checkpoints, manifest_sha, guard):
    from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter

    writer = GGUFWriter(path, "frost-pilot")
    writer.add_name("Qwen4 FROST routed expert pilot")
    writer.add_string("frost.codec", CODEC)
    writer.add_string("frost.block_layout", FORMAT)
    writer.add_string("frost.p1_manifest_sha256", manifest_sha)
    writer.add_uint32("frost.block_weights", BLOCK)
    tensors = []
    for directory, layer in checkpoints:
        for profile in ("frost3.5", "frost4"):
            for projection in PROFILES[profile]:
                item = layer["profiles"][profile][projection]
                name = f"blk.{layer['layer']}.{profile}.ffn_{projection}_exps"
                if profile == "frost4" and projection == "down":
                    writer.add_string(f"frost.tensor.{name}.alias", name.replace("frost4", "frost3.5"))
                    continue
                tensors.append((name, directory / item["file"], item))
                writer.add_tensor_info(name, (item["bytes"],), np.dtype("int8"), item["bytes"])
                writer.add_uint32(f"frost.tensor.{name}.bits", item["bits"])
                writer.add_array(f"frost.tensor.{name}.weight_shape", item["shape"])
                writer.add_key_value(
                    f"frost.tensor.{name}.codebooks", np.asarray(item["codebooks"]).flatten().tolist(),
                    GGUFValueType.ARRAY, sub_type=GGUFValueType.INT8,
                )
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for _, source, item in tensors:
            guard()
            data = np.memmap(source, dtype=np.int8, mode="r", shape=(item["bytes"],))
            writer.write_tensor_data(data)
            del data
    finally:
        writer.close()
    with path.open("rb") as source:
        os.fsync(source.fileno())

    reader = GGUFReader(path)
    if reader.get_field("GGUF.version").contents() != 3 or reader.get_field("frost.codec").contents() != CODEC:
        raise ValueError("GGUF readback header mismatch")
    if len(reader.tensors) != len(tensors):
        raise ValueError("GGUF readback tensor count mismatch")
    with path.open("rb") as source:
        for (name, _, item), tensor in zip(tensors, reader.tensors, strict=True):
            if (tensor.name, tensor.n_bytes, tensor.tensor_type) != (name, item["bytes"], GGMLQuantizationType.I8):
                raise ValueError(f"GGUF readback descriptor mismatch: {name}")
            key = f"frost.tensor.{name}.codebooks"
            if reader.get_field(key).contents() != np.asarray(item["codebooks"]).flatten().tolist():
                raise ValueError(f"GGUF readback codebook mismatch: {name}")
            source.seek(tensor.data_offset)
            checksum = hashlib.sha256()
            remaining = tensor.n_bytes
            while remaining:
                chunk = source.read(min(remaining, 4 * p1.MIB))
                if not chunk:
                    raise ValueError(f"truncated GGUF tensor: {name}")
                checksum.update(chunk)
                remaining -= len(chunk)
            if checksum.hexdigest() != item["sha256"]:
                raise ValueError(f"GGUF readback payload mismatch: {name}")
            guard()


def write_metadata(path, checkpoints, identity, guard):
    header = {
        "codec": CODEC, "block_layout": FORMAT, "identity": identity,
        "peak_rss_mib": p1.peak_rss() / p1.MIB,
        "bpw_scope": "packed expert payload including scales, selectors and code bits; shared down payload counted per profile",
    }
    with p1.atomic_file(path, CAP) as out:
        out.write((json.dumps(header, sort_keys=True)[:-1] + ', "layers": [\n').encode())
        for index, (directory, record) in enumerate(checkpoints):
            count, _, width = record["profiles"]["frost4"]["down"]["shape"]
            stats = np.fromfile(directory / "down/layer-0000.bin", dtype="<f8").reshape(count, 2, width)
            layer = {
                "layer": record["layer"], "swiglu_alpha": stats[:, 0, :].tolist(),
                "metrics": record["metrics"], "profiles": record["profiles"],
            }
            if index:
                out.write(b",\n")
            out.write(json.dumps(layer, sort_keys=True, allow_nan=False).encode())
            guard()
        out.write(b"\n]}\n")


def sums_and_tar(stage, out_tar, guard):
    files = ("frost_codebooks_metadata.json", "qwen4_frost_experts_shard.gguf", "receipt.json")
    checksums = {}
    for name in files:
        checksums[name] = p1.digest(stage / name)
        guard()
    with p1.atomic_file(stage / "SHA256SUMS", CAP) as out:
        out.write("".join(f"{sha}  {name}\n" for name, sha in checksums.items()).encode())
    if out_tar is not None:
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with p1.atomic_file(out_tar, CAP) as dest:
            with tarfile.open(fileobj=dest, mode="w:gz", compresslevel=1) as archive:
                for name in (*files, "SHA256SUMS"):
                    archive.add(stage / name, arcname=name)
                    guard()


class SyntheticExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(2, 32, 16) / 4)
        self.down_proj = torch.nn.Parameter(torch.randn(2, 16, 16) / 8)

    def forward(self, states, indices, probabilities):
        output = torch.zeros_like(states)
        for expert in range(self.down_proj.shape[0]):
            token, slot = torch.where(indices == expert)
            gate, up = F.linear(states[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * up, self.down_proj[expert])
            output.index_add_(0, token, y * probabilities[token, slot, None])
        return output


class SyntheticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(SyntheticExperts() for _ in range(20))
        self.embedding = torch.nn.Embedding(32, 16)
        self.head = torch.nn.Linear(16, 32)

    def forward(self, input_ids, **_):
        from types import SimpleNamespace

        x = self.embedding(input_ids[0])
        indices = torch.arange(2, device=x.device).expand(len(x), 2)
        for expert in self.layers:
            prob = torch.stack((x[:, 0], -x[:, 0]), dim=1).softmax(dim=-1)
            x = x + 0.1 * expert(x, indices, prob)
        return SimpleNamespace(logits=self.head(x)[None])


def verdict(aggregate, dry_run):
    if dry_run:
        return "HOLD"
    base = aggregate["naive4"]["heldout_logit_kld"]
    q35, q4 = (aggregate[profile]["heldout_logit_kld"] for profile in ("frost3.5", "frost4"))
    if q4 < base and q35 <= base:
        return "GO"
    if q4 > base and q35 > base:
        return "DROP"
    return "HOLD"


@torch.inference_mode()
def run(args):
    started = time.monotonic_ns()
    gpu_started = None

    def guard():
        p1.check_memory(CAP)
        if gpu_started is not None and time.monotonic_ns() - gpu_started >= args.gpu_hours * 3600e9:
            raise TimeoutError("GPU session time budget reached")

    guard()
    manifest_sha = load_manifest(args.manifest)
    if args.dry_run:
        device = "cpu"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(719)
            model = SyntheticModel().to(torch.bfloat16).eval().requires_grad_(False)
        layers, commit = list(model.layers), None
        calibration, heldout = [(0, 1, 2, 3, 4, 5)], [(5, 6, 9, 8, 7)]
        gpu_name = None
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("real mode requires a BF16-capable CUDA GPU")
        gpu_started = time.monotonic_ns()
        torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision("highest")
        device = "cuda:0"
        gpu_name = torch.cuda.get_device_name(0)
        model, tokenizer, commit = load_real_model(guard)
        layers = [layer.mlp.experts for layer in model.model.layers]
        calibration = prompts(args.calibration_jsonl, tokenizer, args.max_tokens)
        heldout = prompts(args.heldout_jsonl, tokenizer, args.max_tokens)
    if set(calibration) & set(heldout):
        raise ValueError("calibration and held-out token sequences overlap")
    identity = {
        "codec": CODEC, "model": MODEL, "model_commit_sha": commit, "p1_manifest_sha256": manifest_sha,
        "pilot_script_sha256": p1.digest(__file__), "mode": "dry-run" if args.dry_run else "real",
        "weighting": args.weighting, "torch_version": str(torch.__version__), "gpu": gpu_name,
        "calibration_positions": min(args.calibration_positions, sum(map(len, calibration))),
        "corpus_sha256": hashlib.sha256(json.dumps([calibration, heldout]).encode()).hexdigest(),
    }
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    identity_file = args.checkpoint_dir / "identity.json"
    if identity_file.exists():
        if json.loads(identity_file.read_text()) != identity:
            raise ValueError("checkpoint directory belongs to another pilot configuration")
    else:
        p1.write_json(identity_file, identity, CAP)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frost-capture-") as temp, tempfile.TemporaryDirectory(
        prefix=".frost-export-", dir=args.out_dir,
    ) as stage_dir:
        work, stage = Path(temp), Path(stage_dir)
        checkpoints = []
        for index in range(len(layers)):
            directory = args.checkpoint_dir / f"layer-{index:04d}"
            checkpoints.append((directory, load_checkpoint(directory, identity, index)))
        pending = {index for index, (_, record) in enumerate(checkpoints) if record is None}
        smoke_path = args.checkpoint_dir / "resume-smoke.json"
        if smoke_path.exists():
            smoke_record = json.loads(smoke_path.read_text())
            smoke = smoke_record["receipt"]
            if smoke_record["identity"] != identity or not (
                smoke["passed"] is True and smoke["exact_checksum_parity"] is True
                and smoke["layers"] == 20 and smoke["interrupted_after"] == 10
                and 0 < smoke["peak_rss_mib"] < CAP / p1.MIB
            ):
                raise ValueError("invalid or incompatible 20/10 resume smoke receipt")
        else:
            pending.update(range(20))
        if pending:
            capture_layers(model, layers, sorted(pending), calibration, work, device, guard, args.calibration_positions)
        if not smoke_path.exists():
            expert_count, _, width = expert_weights(layers[0])["down"].shape
            with tempfile.TemporaryDirectory(prefix=".smoke-", dir=args.checkpoint_dir) as smoke_dir:
                smoke = resume_smoke(
                    [(work / f"{index}.down", None) for index in range(20)],
                    Path(smoke_dir), (expert_count, width), args.weighting, guard,
                )
            p1.write_json(smoke_path, {"identity": identity, "receipt": smoke}, CAP)

        reference = heldout_reference(model, layers, heldout, work, device, guard)

        def evaluate(candidate, routed=None):
            return heldout_metrics(candidate, heldout, reference, device, guard, routed)

        for index, (directory, record) in enumerate(checkpoints):
            guard()
            if record is not None:
                continue
            directory.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".pending-", dir=directory) as pending_dir:
                scratch = Path(pending_dir)
                record = fit_layer(model, layers[index], index, work, scratch, args.weighting, evaluate, guard)
                publish_layer(scratch, directory, record, identity)
            checkpoints[index] = directory, record

        aggregate = {}
        for profile in PROFILES:
            items = []
            for experts, (directory, record) in zip(layers, checkpoints, strict=True):
                apply_profile(expert_weights(experts), directory, record["profiles"], profile, guard)
                items.extend(record["profiles"][profile].values())
            evaluation = evaluate(model)
            elements = sum(record["metrics"][profile]["heldout_routed_output_elements"] for _, record in checkpoints)
            evaluation["heldout_routed_output_elements"] = elements
            evaluation["heldout_routed_output_mse"] = sum(
                record["metrics"][profile]["heldout_routed_output_mse"]
                * record["metrics"][profile]["heldout_routed_output_elements"]
                for _, record in checkpoints
            ) / elements
            aggregate[profile] = metric_summary(items, evaluation)
        if gpu_started is not None:
            torch.cuda.synchronize()
        gguf_max_layers = getattr(args, "gguf_max_layers", None)
        gguf_layers = checkpoints[:gguf_max_layers] if gguf_max_layers else checkpoints
        write_gguf(stage / "qwen4_frost_experts_shard.gguf", gguf_layers, manifest_sha, guard)
        write_metadata(stage / "frost_codebooks_metadata.json", checkpoints, identity, guard)
        guard()
        ended = time.monotonic_ns()
        gpu_seconds = (ended - gpu_started) / 1e9 if gpu_started is not None else 0.0
        receipt = {
            **identity, "schema": "epyc.frost.colab-pilot.v1", "target_dtype": "bf16",
            "peak_rss_mib": p1.peak_rss() / p1.MIB, "peak_rss_lt_16_gib": True,
            "resume_smoke": smoke, "per_layer": [record["metrics"] for _, record in checkpoints],
            "aggregate": aggregate, "heldout_positions": sum(len(ids) - 1 for ids in heldout),
            "kld_scope": "BF16 logits vs single-layer perturbation per layer and joint perturbation in aggregate"
            if not args.dry_run else "synthetic reference logits vs single-layer and joint perturbations",
            "activation_error_scope": "diagonal-Hessian projection error normalized by summed input diagonals",
            "routed_output_error_scope": "router-weighted expert output error under single-layer perturbations",
            "baseline": "symmetric naive 4-bit per 32 weights with binary16 scale",
            "gguf_exported_layers": [record["layer"] for _, record in gguf_layers],
            "wall_seconds": (ended - started) / 1e9, "gpu_session_seconds": gpu_seconds,
            "timing_scope": "through GGUF readback and codebook metadata, before checksums and optional archive",
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if gpu_started is not None else 0,
            "cu_used": 0.0 if args.dry_run else args.cu_used,
            "cu_estimated": gpu_seconds * args.cu_per_hour / 3600 if args.cu_per_hour else None,
            "cu_per_hour": args.cu_per_hour, "verdict": verdict(aggregate, args.dry_run),
            "verdict_rule": "GO if FROST4 improves KLD and FROST3.5 matches or improves it; DROP if both regress; HOLD otherwise or on dry-run",
        }
        p1.write_json(stage / "receipt.json", receipt, CAP)
        sums_and_tar(stage, args.out_tar, p1_guard)
        p1_guard()
        (args.out_dir / "SHA256SUMS").unlink(missing_ok=True)
        for name in ("frost_codebooks_metadata.json", "qwen4_frost_experts_shard.gguf", "receipt.json", "SHA256SUMS"):
            os.replace(stage / name, args.out_dir / name)
        fd = os.open(args.out_dir, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return receipt


def p1_guard():
    p1.check_memory(CAP)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--mode", choices=["real", "dry-run"])
    parser.add_argument("--manifest", type=Path, default=p1.DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--calibration-jsonl", type=Path)
    parser.add_argument("--heldout-jsonl", type=Path)
    parser.add_argument("--weighting", choices=["margin", "gptaq"], default="margin")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--calibration-positions", type=int, default=512,
                        help="maximum uniformly sampled token positions written to routed calibration captures")
    parser.add_argument("--gpu-hours", type=float, default=4.0)
    parser.add_argument("--gguf-max-layers", type=int, default=None,
                        help="cap number of layers serialized into the GGUF shard (all layers still calibrated & evaluated)")
    parser.add_argument("--cu-used", type=float, help="provider-metered compute units for the run, if supplied")
    parser.add_argument("--cu-per-hour", type=float, help="provider rate for a separately labeled estimate")
    args = parser.parse_args(argv)
    args.dry_run |= args.mode == "dry-run"
    if not args.dry_run and not (args.calibration_jsonl and args.heldout_jsonl):
        parser.error("real mode requires --calibration-jsonl and --heldout-jsonl")
    if args.max_tokens < 2 or args.calibration_positions < 1 or not 0 < args.gpu_hours <= 4:
        parser.error("invalid token or GPU time budget")
    for value in (args.cu_used, args.cu_per_hour):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("CU inputs must be finite and nonnegative")
    if args.out_tar and args.out_tar.resolve() in {
        (args.out_dir / name).resolve() for name in
        ("frost_codebooks_metadata.json", "qwen4_frost_experts_shard.gguf", "receipt.json", "SHA256SUMS")
    }:
        parser.error("--out-tar overlaps a pilot artifact")
    return args


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
