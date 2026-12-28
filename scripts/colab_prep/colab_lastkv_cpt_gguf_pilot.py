#!/usr/bin/env python3
"""LastKV research screen. Offline: run this file with --dry-run.

Colab: install transformers==4.57.6, safetensors, pyarrow and its compatible
huggingface-hub<1 before allocating the GPU. Mount Drive and pass --work-dir
/content/drive/MyDrive/lastkv and --cu-per-hour with a conservative upper bound
from the allocation UI. Start with a fresh allocation or specify prior usage.
The watchdog bounds this process tree; end the Colab allocation to stop billing.
The runtime export is a GGUF schema and semantic simulator, not a C++ port.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import random
import signal
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

MODULE_STARTED = time.monotonic()

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = nn = F = None

UPSTREAM = "https://github.com/Zefan-Cai/LastKV.git"
UPSTREAM_COMMIT = "cbc0bf67448540050bbf48fada0d87b25bc0ad9c"
SKIPPED_SUBMODULES = ("lastkv_inference", "llm")
HF_REPO = "ZefanCai/LastKV-LLM-8B-Base"
HF_REVISIONS = {
    "8k-step-059904": "c3c68a80a523a1bcb75f15582139bac9745069bd",
    "256k-step-001209": "735c923431bfc6da880ea4fddc0049675d020e85",
}
SMALL_REPO = "HuggingFaceTB/SmolLM2-135M"
SMALL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA_REPO = "Salesforce/wikitext"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
ARMS = ("standard_causal", "lastkv_full_recurrence", "lastkv_detached_feedback")
SEEDS = (731, 997)
LIMIT_HOURS, LIMIT_CU = 4.0, 50.0
EVAL_CONTEXT = 32768
TOLERANCES = {"float32": 1e-3, "bfloat16": 1e-2}
DEFAULT_OUTPUT = Path("/content/lastkv_pilot_out.tar.gz")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextlib.contextmanager
def atomic_file(path):
    """The temporary file lives on the destination filesystem, including Drive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            # Drive's FUSE filesystem can reject directory fsync.
            if exc.errno not in (22, 38, 95):
                raise
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def clone_upstream(destination, run=subprocess.run):
    destination = Path(destination)
    if not destination.exists():
        run(["git", "clone", "--no-recurse-submodules", "--no-checkout", UPSTREAM, str(destination)], check=True)
    # Never initialize either legacy gitlink. The pinned checkout vendors llm/src.
    run(["git", "-c", "submodule.recurse=false", "-C", str(destination),
         "checkout", "--detach", UPSTREAM_COMMIT], check=True)
    return destination / "llm" / "src"


def recover_8b(destination, revision):
    from huggingface_hub import snapshot_download

    source = clone_upstream(destination)
    if not (source / "lastkv" / "llm" / "modeling.py").is_file():
        raise ValueError(f"Vendored implementation missing after skipping {SKIPPED_SUBMODULES}")
    snapshot = snapshot_download(HF_REPO, revision=HF_REVISIONS[revision],
                                 allow_patterns=["*.safetensors", "*.json", "tokenizer*"])
    return source, Path(snapshot)


def lastkv_8b_shapes():
    shapes = {"model.embed_tokens.weight": (128256, 4096), "model.norm.weight": (4096,),
              "lm_head.weight": (128256, 4096)}
    layer = {
        "input_layernorm.weight": (4096,), "post_attention_layernorm.weight": (4096,),
        "mlp.gate_proj.weight": (14336, 4096), "mlp.up_proj.weight": (14336, 4096),
        "mlp.down_proj.weight": (4096, 14336),
        "self_attn.q_proj.weight": (4096, 4096), "self_attn.o_proj.weight": (4096, 4096),
        "self_attn.k_proj.weight": (1024, 4096), "self_attn.v_proj.weight": (1024, 4096),
        "self_attn.prev_chunk_alphas": (8,), "self_attn.deep_v_scale": (8,),
        "self_attn.q_norm.weight": (128,), "self_attn.k_norm.weight": (128,),
    }
    for i in range(32):
        shapes.update({f"model.layers.{i}.{name}": shape for name, shape in layer.items()})
    return shapes


def verify_lastkv_8b_tensor_inventory(tensors, missing_keys=(), unexpected_keys=()):
    """Validate a tensor mapping or a safetensors header inventory."""
    expected = lastkv_8b_shapes()
    missing = sorted(set(expected).difference(tensors).union(missing_keys))
    unexpected = sorted(set(tensors).difference(expected).union(unexpected_keys))
    bad = sorted(name for name in expected.keys() & tensors.keys()
                 if tuple(getattr(tensors[name], "shape", tensors[name])) != expected[name])
    if len(tensors) != 419 or missing or unexpected or bad:
        raise ValueError(f"8B inventory: count={len(tensors)}, missing={missing}, "
                         f"unexpected={unexpected}, bad_shapes={bad}")
    return {"tensor_count": 419, "parameter_count": sum(map(math.prod, expected.values())),
            "missing_keys": [], "unexpected_keys": []}


def unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def verify_8b_snapshot(snapshot, source, revision):
    from safetensors import safe_open

    config = json.loads((snapshot / "config.json").read_text())
    context = 8192 if revision == "8k-step-059904" else 262144
    expected_config = {
        "model_type": "custom_recurrent_marin_akv254_reusekv", "chunk_size": 1024,
        "max_position_embeddings": context, "num_hidden_layers": 32, "hidden_size": 4096,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "use_qk_norm": True, "deep_kv_rescale": True, "deep_rescale_mode": "v", "v_gap": 95,
    }
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError("Unexpected configuration for the pinned 8B checkpoint")
    files = sorted(snapshot.glob("*.safetensors"))
    if len(files) != 4:
        raise ValueError("Expected exactly four safetensors shards")
    index = snapshot / "model.safetensors.index.json"
    weights = json.loads(index.read_text(), object_pairs_hook=unique_json)["weight_map"]
    inventory, placement = {}, {}
    for shard in files:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_slice(name)
                if name in inventory or tensor.get_dtype() != "BF16":
                    raise ValueError(f"Duplicate tensor or incorrect dtype: {name}")
                inventory[name], placement[name] = tensor.get_shape(), shard.name
    if placement != weights:
        raise ValueError("Safetensors shard placement differs from the published index")
    receipt = verify_lastkv_8b_tensor_inventory(inventory)
    sys.path.insert(0, str(source))
    try:
        from lastkv.llm import CustomRecurrentMarinAKV254ReuseKVForCausalLM

        model, loading = CustomRecurrentMarinAKV254ReuseKVForCausalLM.from_pretrained(
            snapshot, dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True,
        )
        verify_lastkv_8b_tensor_inventory(model.state_dict(), loading["missing_keys"],
                                         loading["unexpected_keys"])
        if any(tensor.is_meta for tensor in model.state_dict().values()):
            raise ValueError("Strict loader left unloaded tensors")
        del model
    finally:
        sys.path.pop(0)
    receipt.update(repo=HF_REPO, revision=HF_REVISIONS[revision], upstream_commit=UPSTREAM_COMMIT,
                   sha256={path.name: sha256(path) for path in [*files, index, *snapshot.glob("*.json")]})
    return receipt


def attention_sources(queries, keys, chunk_size):
    """Boolean masks in local-current, mixed-previous, shared-older order."""
    q = queries[:, None]
    k = keys[None, :]
    distance = q // chunk_size - k // chunk_size
    return (distance == 0) & (k <= q), distance == 1, distance >= 2


def numpy_reference_attention(q, local, source, gate, scale, start, chunk_size):
    """One-head eager oracle. Each KV pair uses [token, head_dim] layout."""
    import numpy as np

    alpha = 1 / (1 + np.exp(-gate))
    output = []
    for position, query in enumerate(q, start):
        keys, values = [], []
        for j in range(position + 1):
            k, v = local[0][j], local[1][j]
            distance = position // chunk_size - j // chunk_size
            if distance == 1:
                k = alpha * source[0][j] + (1 - alpha) * k
                v = alpha * source[1][j] * scale + (1 - alpha) * v
            if distance >= 2:
                k, v = source[0][j], source[1][j] * scale
            keys.append(k)
            values.append(v)
        score = np.asarray(keys) @ query / math.sqrt(query.size)
        probability = np.exp(score - score.max())
        output.append(probability @ np.asarray(values) / probability.sum())
    return np.asarray(output)


@dataclass(frozen=True)
class ModelConfig:
    vocab: int = 64
    width: int = 24
    layers: int = 3
    heads: int = 3
    kv_heads: int = 1
    intermediate: int = 40
    chunk: int = 8
    theta: float = 10000.0
    eps: float = 1e-5
    qk_norm: bool = True
    tied: bool = False

    def __post_init__(self):
        if (min(self.vocab, self.width, self.layers, self.heads, self.kv_heads,
                self.intermediate) <= 0 or self.chunk < 2 or self.width % (2 * self.heads)
                or self.heads % self.kv_heads or self.eps <= 0 or self.theta <= 0):
            raise ValueError("Invalid LastKV model geometry")

    @property
    def head_dim(self):
        return self.width // self.heads


def cat_pairs(pairs):
    if len(pairs) == 1:
        return pairs[0]
    return tuple(torch.cat(items, dim=-2) for items in zip(*pairs, strict=True))


def blend(local, source, gate, scale):
    alpha = gate.sigmoid().to(local[0].dtype)[None, :, None, None]
    return (alpha * source[0] + (1 - alpha) * local[0],
            alpha * (source[1] * scale[None, :, None, None]) + (1 - alpha) * local[1])


def attend(query, kv, mask=None, *, causal=False):
    key, value = kv
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=causal)


class GradientHistory:
    """Chunk lists keep autograd intact. Inference uses the bounded ring below."""

    def __init__(self, config, arm):
        self.config, self.arm = config, arm
        self.global_chunks = []
        self.local = [None] * config.layers
        self.current = [None] * config.layers

    def context(self, layer, q, kv, gate, scale, start):
        self.current[layer] = kv
        if not self.global_chunks:
            return attend(q, kv, causal=True)
        pieces = []
        if len(self.global_chunks) > 1:
            k, v = cat_pairs(self.global_chunks[:-1])
            pieces.append((k, v * scale[None, :, None, None]))
        pieces.extend((blend(self.local[layer], self.global_chunks[-1], gate, scale), kv))
        position = torch.arange(start, start + q.shape[-2], device=q.device)
        return attend(q, cat_pairs(pieces), torch.arange(start + q.shape[-2], device=q.device) <= position[:, None])

    def advance(self):
        source = self.current[-1]
        if self.arm == ARMS[2]:
            source = tuple(tensor.detach() for tensor in source)
        self.global_chunks.append(source)
        self.local, self.current = self.current, [None] * self.config.layers


class MaskedTape:
    """Full-width positional mask oracle with private per-layer tapes.

    Chunks still execute in dependency order because future final-layer K/V do
    not yet exist. Future columns are zero-filled and masked.
    """

    def __init__(self, config, length):
        self.config, self.length = config, length
        self.tapes = [[] for _ in range(config.layers)]

    def context(self, layer, q, kv, gate, scale, start):
        end = start + q.shape[-2]
        tape = self.tapes[layer]
        tape.append(kv)
        local = cat_pairs(tape)
        if start:
            source = cat_pairs(self.tapes[-1][:start // self.config.chunk])
            source = tuple(F.pad(x, (0, 0, 0, end - start)) for x in source)
        else:
            source = tuple(torch.zeros_like(x) for x in local)
        positions = torch.arange(start, end, device=q.device)
        current, previous, older = attention_sources(
            positions, torch.arange(self.length, device=q.device), self.config.chunk)
        previous_columns = previous[0, :end][None, None, :, None]
        older_columns = older[0, :end][None, None, :, None]
        mixed = blend(local, source, gate, scale)
        shared = source[0], source[1] * scale[None, :, None, None]
        effective = tuple(F.pad(torch.where(older_columns, deep, torch.where(previous_columns, mix, private)),
                                (0, 0, 0, self.length - end))
                          for deep, mix, private in zip(shared, mixed, local, strict=True))
        return attend(q, effective, current | previous | older)


class RuntimeCache:
    """llama.cpp contract simulator with immutable source and 2C ring slots."""

    def __init__(self, config, capacity, arm):
        self.config, self.capacity, self.arm = config, capacity, arm
        self.cursor = 0
        self.source = None
        self.rings = [None] * config.layers

    @staticmethod
    def allocate(kv, length):
        return tuple(x.new_empty((*x.shape[:-2], length, x.shape[-1])) for x in kv)

    def context(self, layer, q, kv, gate, scale, start):
        c = self.config.chunk
        end = start + q.shape[-2]
        if start != self.cursor or end > self.capacity or (end - 1) // c != start // c:
            raise ValueError("Invalid cache cursor, capacity or chunk span")
        standard = self.arm == ARMS[0]
        if self.rings[layer] is None:
            self.rings[layer] = self.allocate(kv, self.capacity if standard else 2 * c)
        slots = self.rings[layer]
        ring_size = slots[0].shape[-2]
        write_at = start % ring_size
        for slot, value in zip(slots, kv, strict=True):
            slot[..., write_at:write_at + end - start, :].copy_(value)
        if standard:
            effective = tuple(x[..., :end, :] for x in slots)
        else:
            boundary = start - start % c
            previous = max(0, boundary - c)
            pieces = []
            if previous:
                pieces.append((self.source[0][..., :previous, :],
                               self.source[1][..., :previous, :] * scale[None, :, None, None]))
            if boundary:
                offset = previous % ring_size
                local_k, local_v = (x[..., offset:offset + c, :] for x in slots)
                deep_k, deep_v = (x[..., previous:boundary, :] for x in self.source)
                ratio = gate.sigmoid().to(local_k.dtype).reshape(1, -1, 1, 1)
                deep_v = deep_v * scale.reshape(1, -1, 1, 1)
                pieces.append((ratio * deep_k + (1 - ratio) * local_k,
                               ratio * deep_v + (1 - ratio) * local_v))
            offset = boundary % ring_size
            pieces.append(tuple(x[..., offset:offset + end - boundary, :] for x in slots))
            effective = cat_pairs(pieces)
            if layer == self.config.layers - 1 and end % c == 0:
                if self.source is None:
                    self.source = self.allocate(kv, self.capacity // c * c)
                for target, slot in zip(self.source, slots, strict=True):
                    target[..., boundary:end, :].copy_(slot[..., offset:offset + c, :])
        mask = torch.arange(end, device=q.device) <= torch.arange(start, end, device=q.device)[:, None]
        return attend(q, effective, mask)

    def audited_bytes(self):
        storages = {}
        for pair in [self.source, *self.rings]:
            if pair is not None:
                for tensor in pair:
                    storage = tensor.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
        return sum(storages.values())


Module = nn.Module if nn is not None else object


class RMSNorm(Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden):
        values = hidden.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(hidden.dtype)


def rotary(value, cos, sin):
    left, right = value.chunk(2, dim=-1)
    return value * cos + torch.cat((-right, left), dim=-1) * sin


class Attention(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.width, config.width, bias=False)
        self.k_proj = nn.Linear(config.width, config.kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.width, config.kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.width, config.width, bias=False)
        self.prev_chunk_alphas = nn.Parameter(torch.zeros(config.kv_heads))
        self.deep_v_scale = nn.Parameter(torch.ones(config.kv_heads))
        self.q_norm = RMSNorm(config.head_dim, config.eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(config.head_dim, config.eps) if config.qk_norm else nn.Identity()

    def forward(self, x, cos, sin, history, layer, start):
        batch, length, _ = x.shape
        dim = self.config.head_dim
        q, k, v = (projection(x).view(batch, length, -1, dim).transpose(1, 2)
                   for projection in (self.q_proj, self.k_proj, self.v_proj))
        q, k = self.q_norm(rotary(q, cos, sin)), self.k_norm(rotary(k, cos, sin))
        if history is None:
            output = attend(q, (k, v), causal=True)
        else:
            output = history.context(layer, q, (k, v), self.prev_chunk_alphas, self.deep_v_scale, start)
        return self.o_proj(output.transpose(1, 2).reshape(batch, length, -1))


class DecoderLayer(Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.width, config.eps)
        self.post_attention_layernorm = RMSNorm(config.width, config.eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(config.width, config.intermediate, bias=False)
        self.mlp.up_proj = nn.Linear(config.width, config.intermediate, bias=False)
        self.mlp.down_proj = nn.Linear(config.intermediate, config.width, bias=False)

    def forward(self, x, cos, sin, history, layer, start):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, history, layer, start)
        norm = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(norm)) * self.mlp.up_proj(norm))


class PilotLM(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab, config.width)
        self.model.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.layers))
        self.model.norm = RMSNorm(config.width, config.eps)
        self.lm_head = nn.Linear(config.width, config.vocab, bias=False)
        if config.tied:
            self.lm_head.weight = self.model.embed_tokens.weight

    def block(self, ids, start, history):
        config = self.config
        x = self.model.embed_tokens(ids)
        inv = config.theta ** (-torch.arange(0, config.head_dim, 2, device=x.device).float() / config.head_dim)
        position = torch.arange(start, start + ids.shape[-1], device=x.device).float()
        frequencies = torch.outer(position, inv).repeat(1, 2)
        cos, sin = frequencies.cos().to(x.dtype), frequencies.sin().to(x.dtype)
        for i, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, history, i, start)
        return self.model.norm(x)

    def hidden(self, ids, arm, *, oracle=False):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        if arm == ARMS[0]:
            return self.block(ids, 0, None)
        history = MaskedTape(self.config, ids.shape[-1]) if oracle else GradientHistory(self.config, arm)
        blocks = []
        start = 0
        for part in ids.split(self.config.chunk, dim=-1):
            blocks.append(self.block(part, start, history))
            start += part.shape[-1]
            if not oracle:
                history.advance()
        return torch.cat(blocks, dim=1)

    def forward(self, ids, arm, *, oracle=False):
        return self.lm_head(self.hidden(ids, arm, oracle=oracle))


class LlamaCppReference:
    def __init__(self, model, metadata, capacity, *, baseline=False):
        self.model = model
        validate_gguf_metadata(metadata, model.config)
        arm = ARMS[0] if baseline else {
            "full_recurrence": ARMS[1], "detached_feedback": ARMS[2],
        }[metadata["lastkv.detachment_mode"]]
        self.cache = RuntimeCache(model.config, capacity, arm)

    def prefill(self, tokens, *, logits_from=None):
        """Return hidden states, or project only the requested suffix to logits."""
        cache = self.cache
        c = cache.config.chunk
        if not tokens.shape[-1] or cache.cursor + tokens.shape[-1] > cache.capacity:
            raise ValueError("Invalid prefill length")
        outputs, offset = [], 0
        while offset < tokens.shape[-1]:
            take = min(c - cache.cursor % c, tokens.shape[-1] - offset)
            hidden = self.model.block(tokens[:, offset:offset + take], cache.cursor, cache)
            if logits_from is None:
                outputs.append(hidden)
            elif offset + take > logits_from:
                outputs.append(self.model.lm_head(hidden[:, max(0, logits_from - offset):]))
            offset += take
            cache.cursor += take
        return torch.cat(outputs, dim=1) if outputs else None

    def decode(self, token):
        if token.shape[-1] != 1:
            raise ValueError("Decode expects exactly one token")
        return self.prefill(token, logits_from=0)

    def fork(self):
        newest = LlamaCppReference.__new__(LlamaCppReference)
        newest.model = self.model
        cache = self.cache
        newest.cache = RuntimeCache(cache.config, cache.capacity, cache.arm)
        newest.cache.cursor = cache.cursor
        newest.cache.source = None if cache.source is None else tuple(x.clone() for x in cache.source)
        newest.cache.rings = [None if pair is None else tuple(x.clone() for x in pair)
                              for pair in cache.rings]
        return newest


def gguf_metadata(config, arm):
    if arm not in ARMS[1:]:
        raise ValueError("Export requires a LastKV arm")
    return {
        "general.architecture": "lastkv",
        "lastkv.contract_version": 1,
        "lastkv.chunk_size": config.chunk,
        "lastkv.shared_layer_idx": config.layers - 1,
        "lastkv.local_ring_size": 2 * config.chunk,
        "lastkv.global_kv_sharing": True,
        "lastkv.detachment_mode": arm.removeprefix("lastkv_"),
        "lastkv.kv_layout": "raw_final_layer_completed_chunks_and_private_raw_rings",
        "lastkv.previous_chunk_blend": "sigmoid_per_kv_head",
        "lastkv.deep_rescale_mode": "v",
        "lastkv.qk_norm": "post_rope_rms" if config.qk_norm else "none",
        "lastkv.block_count": config.layers,
        "lastkv.context_length": EVAL_CONTEXT,
        "lastkv.embedding_length": config.width,
        "lastkv.feed_forward_length": config.intermediate,
        "lastkv.attention.head_count": config.heads,
        "lastkv.attention.head_count_kv": config.kv_heads,
        "lastkv.attention.layer_norm_rms_epsilon": config.eps,
        "lastkv.rope.dimension_count": config.head_dim,
        "lastkv.rope.freq_base": config.theta,
        "lastkv.rope.scaling.type": "none",
        "lastkv.vocab_size": config.vocab,
        "lastkv.tie_word_embeddings": config.tied,
    }


def validate_gguf_metadata(metadata, config):
    mode = metadata.get("lastkv.detachment_mode")
    if mode not in ("full_recurrence", "detached_feedback"):
        raise ValueError("Invalid LastKV detachment metadata")
    expected = gguf_metadata(config, "lastkv_" + mode)
    if metadata.keys() != expected.keys():
        raise ValueError("Missing or unexpected GGUF contract metadata")
    for key, value in expected.items():
        actual = metadata[key]
        if type(actual) is float and type(value) is float and math.isfinite(actual):
            # GGUF stores these scalars as FLOAT32.
            if struct.unpack("<f", struct.pack("<f", value))[0] == actual:
                continue
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Invalid GGUF metadata {key}")


def gguf_contract(model, arm):
    metadata = gguf_metadata(model.config, arm)
    names = {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
             for name, tensor in model.state_dict().items()}
    # Contract v1 preserves HF tensor names verbatim, including the gate and V scale.
    return {"metadata": metadata, "metadata_types": {
        name: {int: "UINT32", str: "STRING", bool: "BOOL", float: "FLOAT32"}[type(value)]
        for name, value in metadata.items()}, "tensors": names,
        "position_base": 0, "source_owner": "sequence",
        "prefill": "split_at_chunk_boundary", "decode": "append_one_token",
        "per_layer_parameters": ["self_attn.prev_chunk_alphas", "self_attn.deep_v_scale"],
        "physical_accounting": "unique_allocated_source_and_ring_storages",
        "parity_max_abs": TOLERANCES}


def boundary_positions(chunk):
    if chunk < 2:
        raise ValueError("Boundary verification requires chunk size >= 2")
    return [chunk - 1, chunk, chunk + 1, 2 * chunk - 1, 2 * chunk, 2 * chunk + 1]


def max_error(reference, actual):
    difference = (reference.float() - actual.float()).abs().max().item()
    if not math.isfinite(difference):
        raise ValueError("Nonfinite logits in parity check")
    return difference


def verify_boundary_parity(model, tokens, arm=ARMS[1]):
    chunk = model.config.chunk
    indices = boundary_positions(chunk)
    length = indices[-1] + 1
    if tokens.shape[-1] < length:
        raise ValueError("Boundary prompt is too short")
    with torch.inference_mode():
        tokens = tokens[:, :length]
        positions = torch.arange(length, device=tokens.device)
        masks = attention_sources(positions, positions, chunk)
        for i in indices:
            base = i // chunk * chunk
            expected = ((positions >= base) & (positions <= i),
                        (positions >= max(0, base - chunk)) & (positions < base),
                        positions < base - chunk)
            if not all(torch.equal(mask[i], row) for mask, row in zip(masks, expected, strict=True)):
                raise ValueError(f"Unexpected attention mask at {i}")
        reference = model(tokens, arm, oracle=True)
        runtime = LlamaCppReference(model, gguf_metadata(model.config, arm), length)
        # Match kernel shapes for the full-width oracle only where possible.
        stream = torch.cat([runtime.prefill(part, logits_from=0)
                            for part in tokens.split(max(1, chunk - 1), dim=-1)], dim=1)
        errors = [max_error(reference[:, i], stream[:, i]) for i in indices]
    dtype = str(model.lm_head.weight.dtype).removeprefix("torch.")
    if max(errors) > TOLERANCES[dtype]:
        raise ValueError(f"Boundary logit parity failed: {dict(zip(indices, errors, strict=True))}")
    return dict(zip(indices, errors, strict=True))


def verify_gguf_parity(model, prompts, arm=ARMS[1]):
    if len(prompts) != 24 or any(ids.shape[-1] < 2 for ids in prompts):
        raise ValueError("Expected 24 held-out prompts with at least two tokens each")
    metadata = gguf_metadata(model.config, arm)
    rows = []
    with torch.inference_mode():
        for i, ids in enumerate(prompts):
            expected = model(ids, arm)
            runtime = LlamaCppReference(model, metadata, ids.shape[-1])
            prefix = runtime.prefill(ids[:, :-1], logits_from=0)
            logits = torch.cat((prefix, runtime.decode(ids[:, -1:])), dim=1)
            rows.append({"prompt": i, "tokens": ids.shape[-1], "max_abs_diff": max_error(expected, logits)})
    dtype = str(model.lm_head.weight.dtype).removeprefix("torch.")
    maximum = max(row["max_abs_diff"] for row in rows)
    return {"dtype": dtype, "prompts": rows, "max_abs_diff": maximum,
            "limit": TOLERANCES[dtype], "passed": maximum <= TOLERANCES[dtype]}


def rng_snapshot(device):
    return {"python": random.getstate(), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, model, optimizer, scheduler, step, device, binding, progress):
    with atomic_file(path) as temporary:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": rng_snapshot(device),
                    "step": step, "data_cursor": step, "binding": binding,
                    "progress": progress}, temporary)


def load_checkpoint(path, model, optimizer, scheduler, device, binding):
    # Local, self-authored checkpoint. Python RNG state is part of the tuple.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["binding"] != binding or checkpoint["step"] != checkpoint["data_cursor"]:
        raise ValueError("Checkpoint binding or data cursor differs")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng(checkpoint["rng"], device)
    return checkpoint["step"], checkpoint["progress"]


def optimizer_pair(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=False)
    return optimizer, torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)


def seed_all(seed, device):
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def verify_checkpoint_resume(directory, device):
    """Interrupt a deterministic arm after step 10 and rebuild every object."""
    config = ModelConfig()
    path = Path(directory) / "step-10-smoke.pt"
    binding = {"fixture": asdict(config), "arm": ARMS[1], "seed": 241}
    previous_determinism = torch.are_deterministic_algorithms_enabled()

    class SimulatedInterruption(Exception):
        pass

    def initialize():
        model = PilotLM(config).to(device)
        return model, *optimizer_pair(model)

    def advance(model, optimizer, scheduler, start, end, losses, *, interrupt=False):
        for step in range(start, end):
            optimizer.zero_grad(set_to_none=True)
            data = torch.randint(config.vocab, (1, 21 + random.randrange(3)), device=device)
            logits = model(data[:, :-1], ARMS[1])
            loss = F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten())
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if interrupt and step == 9:
                save_checkpoint(path, model, optimizer, scheduler, step + 1, device, binding, losses)
                raise SimulatedInterruption

    try:
        # Force the deterministic SDPA path for the small checkpoint fixture.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        torch.use_deterministic_algorithms(True)
        with sdpa_kernel(SDPBackend.MATH):
            seed_all(binding["seed"], device)
            baseline, opt, scheduler = initialize()
            expected = []
            advance(baseline, opt, scheduler, 0, 20, expected)
            seed_all(binding["seed"], device)
            interrupted, opt, scheduler = initialize()
            try:
                advance(interrupted, opt, scheduler, 0, 20, [], interrupt=True)
            except SimulatedInterruption:
                del interrupted, opt, scheduler
            resumed, opt, scheduler = initialize()
            step, losses = load_checkpoint(path, resumed, opt, scheduler, device, binding)
            if step != 10:
                raise ValueError("Expected the durable step-10 checkpoint")
            advance(resumed, opt, scheduler, step, 20, losses)
            exact = losses == expected and all(torch.equal(value, resumed.state_dict()[key])
                                               for key, value in baseline.state_dict().items())
            if not exact:
                raise ValueError("Step-20 loss or weight differs after resume")
            return {"interrupted_step": step, "final_step": 20, "exact": True,
                    "losses": losses, "checkpoint_sha256": sha256(path)}
    finally:
        torch.use_deterministic_algorithms(previous_determinism)


def remaining_seconds(cu_per_hour, prior_hours=0.0, prior_cu=0.0):
    values = (cu_per_hour, prior_hours, prior_cu)
    if not all(map(math.isfinite, values)) or cu_per_hour <= 0 or min(prior_hours, prior_cu) < 0:
        raise ValueError("Budget needs a positive CU hourly upper bound and nonnegative prior usage")
    return max(0.0, 3600 * min(LIMIT_HOURS - prior_hours, (LIMIT_CU - prior_cu) / cu_per_hour))


class BudgetExpired(RuntimeError):
    pass


def guard(deadline):
    if time.monotonic() >= deadline:
        raise BudgetExpired("Wall-clock or compute-unit limit reached")


def pack_artifacts(output, receipt, artifacts=()):
    output = Path(output)
    names = [name for name, _ in artifacts]
    if len(set(names)) != len(names) or any(Path(name).name != name or name in {"receipt.json", "SHA256SUMS"}
                                            for name in names):
        raise ValueError("Artifact names must be distinct basenames")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_json(root / "receipt.json", receipt)
        files = [("receipt.json", root / "receipt.json"), *artifacts]
        checksums = root / "SHA256SUMS"
        checksums.write_text("".join(f"{sha256(path)}  {name}\n" for name, path in files))
        with atomic_file(output) as temporary:
            with tarfile.open(temporary, "w:gz") as archive:
                for name, path in [*files, ("SHA256SUMS", checksums)]:
                    archive.add(path, arcname=name, recursive=False)


def paired_interval(baseline, candidate, statistic, *, draws=1000):
    """Hierarchical paired bootstrap over seeds and shared held-out examples."""
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("Unmatched seed groups")
    pairs = []
    for seed, reference in baseline.items():
        treatment = candidate[seed]
        if len(reference) != len(treatment) or not reference:
            raise ValueError("Unmatched observations")
        pairs.append([b - a for a, b in zip(reference, treatment, strict=True)])
    rng = random.Random(50628)
    distribution = []
    for _ in range(draws):
        groups = rng.choices(pairs, k=len(pairs))
        distribution.append(statistic(statistics.mean(
            statistics.mean(rng.choices(group, k=len(group))) for group in groups)))
    distribution.sort()
    return {"estimate": statistic(statistics.mean(map(statistics.mean, pairs))),
            "lower": distribution[int(draws * 0.025)],
            "upper": distribution[min(draws - 1, int(draws * 0.975))]}


def promotion_screen(results, parity):
    if set(results) != set(ARMS):
        return "INCONCLUSIVE", {}
    baseline = results[ARMS[0]]
    if len(baseline) < 2 or any(results[arm].keys() != baseline.keys() for arm in ARMS):
        return "INCONCLUSIVE", {}
    criteria = {}
    for arm in ARMS[1:]:
        candidate = results[arm]
        if any(not entry["valid"] for entry in [*baseline.values(), *candidate.values()]):
            criteria[arm] = {"status": "INCONCLUSIVE", "reason": "Incomplete evaluation"}
            continue
        def values(group, key):
            return {seed: record[key] for seed, record in group.items()}

        quality = {
            "ppl_relative_change": paired_interval(values(baseline, "tail_nll"),
                                                    values(candidate, "tail_nll"), math.expm1),
        }
        no_signal = False
        for key in ("passkey_8192", "passkey_32768"):
            # Measure loss in accuracy, so lower is better for every bound.
            quality[key + "_accuracy_loss"] = paired_interval(values(candidate, key),
                                                               values(baseline, key), float)
            no_signal |= not any(itertools.chain.from_iterable(values(baseline, key).values()))
        quality_checks = [(item["lower"], item["upper"], 0.01) for item in quality.values()]
        saved = min(1 - candidate[seed]["kv_bytes"] / baseline[seed]["kv_bytes"] for seed in baseline)
        overhead = max(candidate[seed]["median_step_s"] / baseline[seed]["median_step_s"] - 1
                       for seed in baseline)
        checks = parity.get(arm, {})
        if (saved < 0.50 or overhead > 0.20 or any(low > limit for low, _, limit in quality_checks)
                or any(result["passed"] is False for result in checks.values())):
            status = "NO_GO"
        elif (no_signal or set(checks) != set(TOLERANCES)
              or any(high > limit for _, high, limit in quality_checks)):
            status = "INCONCLUSIVE"
        else:
            status = "GO_GGUF_CONTRACT"
        criteria[arm] = {"status": status, "quality": quality, "min_kv_reduction": saved,
                         "max_step_overhead": overhead, "baseline_retrieval_signal": not no_signal}
    statuses = {row["status"] for row in criteria.values()}
    verdict = ("GO_GGUF_CONTRACT" if "GO_GGUF_CONTRACT" in statuses
               else "INCONCLUSIVE" if "INCONCLUSIVE" in statuses else "NO_GO")
    return verdict, criteria


def load_small_model(chunk, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, info = AutoModelForCausalLM.from_pretrained(
        SMALL_REPO, revision=SMALL_REVISION, device_map=None, dtype=torch.float32,
        use_safetensors=True, output_loading_info=True,
    )
    if any(info.get(field) for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Small baseline checkpoint did not load strictly: {info}")
    cfg = base.config
    if cfg.model_type != "llama" or cfg.rope_scaling is not None or cfg.attention_bias or cfg.mlp_bias:
        raise ValueError("Small model differs from the supported Llama geometry")
    config = ModelConfig(cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers,
                         cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size,
                         chunk, float(cfg.rope_theta), cfg.rms_norm_eps, False, cfg.tie_word_embeddings)
    with torch.device("meta"):
        model = PilotLM(config)
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.prev_chunk_alphas = nn.Parameter(torch.zeros(config.kv_heads))
        attn.deep_v_scale = nn.Parameter(torch.ones(config.kv_heads))
    keys = model.load_state_dict(base.state_dict(), strict=False, assign=True)
    expected = {f"model.layers.{i}.self_attn.{name}" for i in range(config.layers)
                for name in ("prev_chunk_alphas", "deep_v_scale")}
    if set(keys.missing_keys) != expected or keys.unexpected_keys:
        raise ValueError(f"Baseline to pilot conversion mismatch: {keys}")
    if config.tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    probe = torch.arange(24, dtype=torch.long)[None]
    with torch.inference_mode():
        if not torch.allclose(base(probe).logits, model(probe, ARMS[0]), atol=2e-4, rtol=2e-5):
            raise ValueError("Pilot baseline numerically differs from the pretrained source")
    tokenizer = AutoTokenizer.from_pretrained(SMALL_REPO, revision=SMALL_REVISION)
    return model.to(device), tokenizer


def load_data(tokenizer, train_tokens, eval_count, deadline):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    def read(split, minimum):
        filename = {"train": "train-00000-of-00002.parquet",
                    "test": "test-00000-of-00001.parquet",
                    "validation": "validation-00000-of-00001.parquet"}[split]
        path = hf_hub_download(DATA_REPO, f"wikitext-103-raw-v1/{filename}",
                               repo_type="dataset", revision=DATA_REVISION)
        ids = []
        for batch in ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
            guard(deadline)
            rows = [text for text in batch.column(0).to_pylist() if text.strip()]
            for row in tokenizer(rows, add_special_tokens=False, verbose=False).input_ids:
                ids.extend(row)
                ids.append(tokenizer.eos_token_id)
            if len(ids) >= minimum:
                return ids[:minimum], sha256(path)
        raise ValueError(f"Insufficient tokens in dataset split {split}")

    # Independent, disjoint long evaluation windows from the frozen test split.
    train, train_sha = read("train", train_tokens)
    held, test_sha = read("test", 32769 * eval_count)
    parity, val_sha = read("validation", 24 * 520)
    windows = [held[i:i + 32769] for i in range(0, len(held), 32769)]
    return train, windows, parity, {"train": train_sha, "test": test_sha, "validation": val_sha}


def train_arm(model, arm, seed, train_ids, args, device, deadline, directory, binding):
    optimizer, scheduler = optimizer_pair(model)
    seed_all(seed, device)
    step, history = 0, []
    markers = sorted(directory.glob("step-*.json"), reverse=True)
    for marker in markers[:2]:
        pointer = json.loads(marker.read_text())
        path = marker.with_suffix(".pt")
        if path.is_file() and sha256(path) == pointer["sha256"]:
            step, history = load_checkpoint(path, model, optimizer, scheduler, device, binding)
            break
    if markers and not step:
        raise ValueError(f"No valid checkpoint generation in {directory}")
    last_save = time.monotonic()
    order = random.Random(seed).sample(range(args.steps), args.steps)
    model.train()
    for i in range(step, args.steps):
        guard(deadline)
        offset = order[i] * (args.train_length + 1)
        batch = torch.tensor(train_ids[offset:offset + args.train_length + 1], device=device)[None]
        torch.cuda.synchronize(device)
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch[:, :-1], arm)
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"Nonfinite loss in {arm} after {i} steps")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize(device)
        history.append({"step": i + 1, "loss": loss_value, "seconds": time.monotonic() - started,
                        "tokens": args.train_length, "grad_norm": grad_norm.item()})
        if i + 1 in (1, args.steps) or time.monotonic() - last_save >= 25 * 60:
            path = directory / f"step-{i + 1:08d}.pt"
            save_checkpoint(path, model, optimizer, scheduler, i + 1, device, binding, history)
            write_json(path.with_suffix(".json"), {"sha256": sha256(path)})
            for old in sorted(directory.glob("step-*.json"), reverse=True)[2:]:
                old.unlink()
                old.with_suffix(".pt").unlink(missing_ok=True)
            last_save = time.monotonic()
    return history


def passkey_fixture(window, length, trial, tokenizer):
    """Single-token answer with a natural-language key/query and matched filler."""
    rng = random.Random(90102 + trial)
    symbols = [str(n) for n in range(10, 100)] + [
        "alpha", "amber", "anchor", "atlas", "badge", "beacon", "birch", "bronze",
        "canyon", "cedar", "cobalt", "comet", "copper", "coral", "crimson", "crystal",
        "delta", "ember", "falcon", "forest", "glacier", "granite", "harbor", "ivory",
        "lantern", "laurel", "lotus", "marble", "meadow", "mercury", "nickel", "olive",
        "opal", "orchid", "pebble", "phoenix", "pine", "prism", "quartz", "raven",
        "river", "ruby", "silver", "slate", "spruce", "summit", "timber", "topaz",
        "tundra", "velvet", "violet", "walnut", "willow",
    ] + [str(n) for n in range(10)]
    single = [(s, ids[0]) for s in symbols
              for ids in [tokenizer.encode(" " + s, add_special_tokens=False)] if len(ids) == 1]
    if not single:
        single = [(s, ids[0]) for s in symbols
                  for ids in [tokenizer.encode(s, add_special_tokens=False)] if len(ids) == 1]
    key, label = rng.choice(single)
    statement = tokenizer.encode(f"\nRemember this secret passkey: {key}.\n", add_special_tokens=False)
    query = tokenizer.encode("\nWhat is the secret passkey? The secret passkey is", add_special_tokens=False)
    insert = (length - len(statement) - len(query)) * (trial % 4 + 1) // 6
    filler = length - len(statement) - len(query)
    return window[:insert] + statement + window[insert:filler] + query, label, insert


def runtime_for(model, arm, length):
    return LlamaCppReference(model, gguf_metadata(model.config, arm if arm != ARMS[0] else ARMS[1]),
                             length, baseline=arm == ARMS[0])


def evaluate_arm(model, arm, tokenizer, windows, deadline, history, record):
    device = model.lm_head.weight.device
    rows = record["examples"]
    model.eval()
    with torch.inference_mode():
        for i, window in enumerate(windows):
            guard(deadline)
            data = torch.tensor(window, device=device)[None]
            runtime = runtime_for(model, arm, 32768)
            logits = runtime.prefill(data[:, :-1], logits_from=32768 - 256)
            loss = F.cross_entropy(logits[0].float(), data[0, -256:], reduction="none")
            if not torch.isfinite(loss).all().item():
                raise ValueError("Nonfinite held-out tail loss")
            nll = loss.mean().item()
            kv_bytes = runtime.cache.audited_bytes()
            # Capture post-boundary tokens separately from the 32K tail.
            probe_end = 2 * model.config.chunk + 2
            probe = runtime_for(model, arm, probe_end)
            probe_logits = probe.prefill(data[:, :probe_end], logits_from=0)
            positions = boundary_positions(model.config.chunk)
            boundary_loss = F.cross_entropy(probe_logits[0, positions].float(),
                                            data[0, [pos + 1 for pos in positions]], reduction="none")
            del runtime, probe, probe_logits
            row = {"trial": i, "tail_nll": nll, "tail_perplexity": math.exp(nll), "kv_bytes": kv_bytes,
                   "boundary_nll": dict(zip(positions, boundary_loss.tolist(), strict=True))}
            for length in (8192, 32768):
                guard(deadline)
                prompt, target, offset = passkey_fixture(window, length, i, tokenizer)
                runtime = runtime_for(model, arm, length)
                data = torch.tensor(prompt, device=device)[None]
                prediction = runtime.prefill(data, logits_from=length - 1).argmax(-1).item()
                del runtime
                row[f"passkey_{length}"] = {"predicted": prediction, "expected": target,
                                            "offset": offset, "correct": int(prediction == target)}
            rows.append(row)
    record.update(valid=True, training=history, tail_nll=[row["tail_nll"] for row in rows],
                  tail_perplexity=math.exp(statistics.mean(row["tail_nll"] for row in rows)),
                  kv_bytes=max(row["kv_bytes"] for row in rows),
                  median_step_s=statistics.median(row["seconds"] for row in history[1:]))
    for length in (8192, 32768):
        key = f"passkey_{length}"
        record[key] = [row[key]["correct"] for row in rows]
        record[key + "_accuracy"] = statistics.mean(record[key])


def run_live(args, deadline):
    if torch is None or not torch.cuda.is_available():
        raise ValueError("Live pilot needs PyTorch and a Colab CUDA GPU")
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    if not any(name in gpu.upper() for name in ("G4", "A100", "H100", "RTX PRO 6000")):
        raise ValueError(f"Unsupported Colab accelerator: {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    work = args.work_dir
    artifacts = []
    receipt = {"status": "INCONCLUSIVE", "gpu": gpu, "resolution": {},
               "seeds": SEEDS, "arms": ARMS, "results": {arm: {} for arm in ARMS},
               "parity": {arm: {} for arm in ARMS[1:]}, "steps_per_arm_seed": args.steps,
               "training_tokens_per_arm_seed": args.steps * args.train_length,
               "expected_eval_examples_per_arm_seed": args.eval_examples,
               "baseline_pretrained_context": 8192, "eval_contexts": [8192, 32768],
               "cu_per_hour_upper_bound": args.cu_per_hour}
    started = time.monotonic()

    def persist():
        elapsed = time.monotonic() - started
        receipt["worker_seconds"] = elapsed
        receipt["worker_cu_upper_bound"] = elapsed * args.cu_per_hour / 3600
        receipt["session_gpu_hours_upper_bound"] = args.prior_gpu_hours + elapsed / 3600
        receipt["session_cu_upper_bound"] = args.prior_cu + elapsed * args.cu_per_hour / 3600
        write_json(args.run_dir / "progress.json", receipt)

    try:
        guard(deadline)
        receipt["checkpoint_roundtrip"] = verify_checkpoint_resume(work / "resume_smoke", device)
        persist()
        source, snapshot = recover_8b(work / "LastKV", args.revision)
        guard(deadline)
        receipt["upstream_8b"] = verify_8b_snapshot(snapshot, source, args.revision)
        persist()
        # Exercise post-RoPE Q/K normalization before starting the matched arms.
        seed_all(SEEDS[0], device)
        fixture = PilotLM(ModelConfig()).to(device).eval()
        receipt["boundary_parity_0_based"] = verify_boundary_parity(
            fixture, torch.randint(fixture.config.vocab, (1, 24), device=device))
        del fixture
        base, tokenizer = load_small_model(args.chunk_size, torch.device("cpu"))
        train, windows, validation, hashes = load_data(tokenizer, args.steps * (args.train_length + 1),
                                                      args.eval_examples, deadline)
        prompts = [torch.tensor(validation[i * 520:(i + 1) * 520][:(
            2 * args.chunk_size + 2 if i < 2 else 31 + i)], device=device)[None] for i in range(24)]
        receipt.update(pretrained={"repo": SMALL_REPO, "revision": SMALL_REVISION},
                       dataset={"repo": DATA_REPO, "revision": DATA_REVISION, "sha256": hashes},
                       config=asdict(base.config), parity_prompt_token_ids=[p[0].tolist() for p in prompts])
        guard(deadline)
        base.to(device).eval()
        receipt["pretrained_boundary_parity_0_based"] = verify_boundary_parity(base, prompts[0])
        base.to("cpu")
        persist()
        for seed in SEEDS:
            order = ARMS if seed == SEEDS[0] else ARMS[::-1]
            for arm in order:
                guard(deadline)
                record = {"valid": False, "examples": [], "status": "running"}
                receipt["results"][arm][seed] = record
                persist()
                model = PilotLM(base.config).to(device)
                model.load_state_dict(base.state_dict(), strict=True)
                binding = {"seed": seed, "arm": arm, "model": receipt["pretrained"], "data": hashes,
                           "config": receipt["config"], "steps": args.steps, "length": args.train_length}
                run_id = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:20]
                directory = work / "cpt" / run_id
                history = train_arm(model, arm, seed, train, args, device, deadline, directory, binding)
                if seed == SEEDS[0] and arm != ARMS[0]:
                    contract = gguf_contract(model, arm)
                    contract["checkpoint"] = {"step": args.steps, "seed": seed, "binding": binding,
                                              "sha256": sha256(directory / f"step-{args.steps:08d}.pt")}
                    path = args.run_dir / f"{arm}.json"
                    write_json(path, contract)
                    artifacts.append((path.name, path))
                    model.eval()
                    guard(deadline)
                    receipt["parity"][arm]["float32"] = verify_gguf_parity(model, prompts, arm)
                model.to(dtype=torch.bfloat16)
                if seed == SEEDS[0] and arm != ARMS[0]:
                    guard(deadline)
                    receipt["parity"][arm]["bfloat16"] = verify_gguf_parity(model, prompts, arm)
                evaluate_arm(model, arm, tokenizer, windows, deadline, history, record)
                record["status"] = "complete"
                del model
                persist()
        receipt["status"], receipt["resolution"] = promotion_screen(receipt["results"], receipt["parity"])
    except (BudgetExpired, RuntimeError, ValueError, OSError, ImportError) as exc:
        receipt["stop_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        for records in receipt["results"].values():
            for record in records.values():
                if record["status"] == "running":
                    record["status"] = "invalid"
        persist()
        pack_artifacts(args.output, receipt, artifacts)
        write_json(args.run_dir / "archive_complete.json", {"archive": str(args.output)})
    return 0 if "stop_reason" not in receipt else 2


def dry_run():
    config = ModelConfig()
    metadata = gguf_metadata(config, ARMS[1])
    validate_gguf_metadata(metadata, config)
    receipt = {"mode": "dry-run", "status": "INCONCLUSIVE", "metadata": metadata,
               "inventory_schema": verify_lastkv_8b_tensor_inventory(lastkv_8b_shapes())}
    if torch is None:
        receipt["skipped"] = "PyTorch unavailable; schema checks only"
        return receipt
    device = torch.device("cpu")
    seed_all(SEEDS[0], device)
    model = PilotLM(config).eval()
    prompts = [torch.randint(config.vocab, (1, 2 * config.chunk + 2 + i % 4)) for i in range(24)]
    receipt["boundary_parity_0_based"] = verify_boundary_parity(model, prompts[0])
    receipt["parity"] = {"float32": verify_gguf_parity(model, prompts),
                         "bfloat16": verify_gguf_parity(model.to(torch.bfloat16), prompts)}
    with tempfile.TemporaryDirectory() as directory:
        receipt["checkpoint_roundtrip"] = verify_checkpoint_resume(directory, device)
    return receipt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/lastkv_work"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", choices=HF_REVISIONS, default="8k-step-059904")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--train-length", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--eval-examples", type=int, default=4)
    parser.add_argument("--cu-per-hour", type=float)
    parser.add_argument("--prior-gpu-hours", type=float, default=0.0)
    parser.add_argument("--prior-cu", type=float, default=0.0)
    parser.add_argument("--worker-deadline", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.dry_run:
        if args.cu_per_hour is None:
            parser.error("--cu-per-hour is required for live runs")
        if not 2 <= args.chunk_size <= 256 or not 2 * args.chunk_size < args.train_length <= 8192:
            parser.error("Use a chunk size from 2 to 256 and a train length in (2C, 8192]")
        if args.steps < 2 or not 4 <= args.eval_examples <= 6:
            parser.error("Use at least two training steps and four to six test windows")
    return args


def main(argv=None):
    start = MODULE_STARTED if argv is None else time.monotonic()
    args = parse_args(argv)
    if args.dry_run:
        if torch is not None:
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        receipt = dry_run()
        print(json.dumps(receipt, sort_keys=True))
        if args.output:
            pack_artifacts(args.output, receipt)
        return int(any(not item["passed"] for item in receipt.get("parity", {}).values()))
    if args.output is None:
        args.output = DEFAULT_OUTPUT
    seconds = remaining_seconds(args.cu_per_hour, args.prior_gpu_hours, args.prior_cu)
    if seconds <= 15:
        raise SystemExit("Insufficient authorized GPU/CU budget to start the pilot")
    if args.worker_deadline is not None:
        if args.run_dir is None:
            raise SystemExit("Missing supervisor run directory")
        return run_live(args, min(start + seconds - 10, args.worker_deadline))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.work_dir))
    deadline = start + seconds
    command = [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv),
               "--worker-deadline", str(deadline - 10), "--run-dir", str(args.run_dir)]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    worker = subprocess.Popen(command, start_new_session=True, env=env)
    reason = None
    try:
        result = worker.wait(timeout=max(0, deadline - 5 - time.monotonic()))
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(worker.pid, signal.SIGKILL)
        worker.wait()
        reason = ("Supervisor reached the wall-clock or CU limit" if isinstance(exc, subprocess.TimeoutExpired)
                  else "Supervisor interrupted")
    if reason is None and not (args.run_dir / "archive_complete.json").is_file():
        reason = f"Worker exited with code {result} before completing its archive"
    if reason is not None:
        progress = args.run_dir / "progress.json"
        receipt = json.loads(progress.read_text()) if progress.is_file() else {}
        elapsed = time.monotonic() - start
        receipt.update(status="INCONCLUSIVE", stop_reason=reason,
                       session_gpu_hours_upper_bound=args.prior_gpu_hours + elapsed / 3600,
                       session_cu_upper_bound=args.prior_cu + elapsed * args.cu_per_hour / 3600)
        for records in receipt.get("results", {}).values():
            for record in records.values():
                if record.get("status") == "running":
                    record["status"] = "invalid"
        artifacts = [(path.name, path) for path in sorted(args.run_dir.glob("lastkv_*.json"))]
        pack_artifacts(args.output, receipt, artifacts)
        result = 2
    print(json.dumps({"exit_code": result, "archive": str(args.output), "run_dir": str(args.run_dir)}))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
