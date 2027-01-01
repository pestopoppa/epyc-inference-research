#!/usr/bin/env python3
"""Calibrate and screen frozen Qwen4 static mixed-precision KV masks on Colab."""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import re
import tarfile
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

MODEL_ID = "Qwen/Qwen4-35B-A3B"
GROUP = 32
RESIDUAL = 128
DOMAINS = ("pre_rope", "post_rope")
BUDGETS = (2.25, 2.50)
FULL_TYPES = {"full_attention", "indexed_attention", "qwen_sparse_attention"}
KINDS = ("math", "code", "long_context", "reasoning")


def detect_layers(layers, config):
    """Match the loaded decoder's KV modules to its ordered configuration."""
    types = list(config.layer_types)
    if len(types) != len(layers):
        raise ValueError("decoder and config layer counts differ")
    full = {}
    for idx, (layer, kind) in enumerate(zip(layers, types, strict=True)):
        if getattr(layer, "layer_type", kind) != kind:
            raise ValueError(f"layer {idx} disagrees with config")
        attn = getattr(layer, "self_attn", None)
        has_kv = all(hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
        if kind in FULL_TYPES and has_kv and getattr(layer, "linear_attn", None) is None:
            full[idx] = attn
        elif kind != "linear_attention" or has_kv or getattr(layer, "linear_attn", None) is None:
            raise ValueError(f"unsupported decoder layer {idx}: {kind}")
    if not full:
        raise ValueError("no full-attention KV-cache layers")
    return full, types


def affine_params(x, axis):
    # The packed metadata stores a minimum and a range shared by both precisions.
    lo, hi = x.amin(axis, keepdim=True), x.amax(axis, keepdim=True)
    return lo.bfloat16().float(), (hi - lo).bfloat16().float()


def affine(x, lo, span, levels):
    step = (span / levels).clamp_min(torch.finfo(torch.float32).tiny)
    return ((x - lo) / step).round().clamp(min=0).minimum(
        torch.as_tensor(levels, device=x.device)
    ) * step + lo


def key_quant(x, protected=None):
    """Quantize complete 32-token groups independently for each KV head/channel."""
    heads, tokens, dim = x.shape
    grouped = x.float().reshape(heads, tokens // GROUP, GROUP, dim)
    lo, span = affine_params(grouped, -2)
    levels = 3 if protected is None else 3 + 12 * protected[:, None, None, :].int()
    return affine(grouped, lo, span, levels).reshape_as(x), span.squeeze(-2)


def value_quant(x):
    """Quantize each token's values independently in channel groups."""
    dim = x.shape[-1]
    padded = F.pad(x.float(), (0, -dim % GROUP), mode="replicate")
    grouped = padded.unflatten(-1, (-1, GROUP))
    lo, span = affine_params(grouped, -1)
    return affine(grouped, lo, span, 3).flatten(-2)[..., :dim]


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def rotate(x, cos, sin):
    size = cos.shape[-1]
    part = x[..., :size]
    return torch.cat((part * cos + rotate_half(part) * sin, x[..., size:]), dim=-1)


def quantized_cache(key, value, raw, rope, domain, mask):
    """Simulate a single decode read, retaining at least 128 recent native tokens."""
    end = max(0, key.shape[-2] - RESIDUAL) // GROUP * GROUP
    if not end:
        return key, value
    source = raw if domain == "pre_rope" else key
    old, _ = key_quant(source[0, :, :end], mask)
    old = old[None].to(key.dtype)
    if domain == "pre_rope":
        cos, sin = rope
        old = rotate(old, cos[..., :end, :].unsqueeze(1), sin[..., :end, :].unsqueeze(1))
    vals = value_quant(value[0, :, :end])[None].to(value.dtype)
    return torch.cat((old, key[:, :, end:]), dim=2), torch.cat((vals, value[:, :, end:]), dim=2)


def ers_scores(query, base_key, upgrade, values, weight, *, gate=None, allowed=None,
               scaling=None, rope=None, chunk=16):
    """Squared projected softmax JVP for upgrading one (KV head, key channel).

    Q is [query head, rows, dim], K/V are [KV head, tokens, dim], and upgrade
    is the 4b-minus-2b delta in stored coordinates. A pre-RoPE channel upgrade
    changes two logit terms when that channel is in the rotary subspace.
    """
    query, base_key, upgrade, values, weight = (
        x.float() for x in (query, base_key, upgrade, values, weight)
    )
    heads, tokens, dim = base_key.shape
    rows = query.shape[-2]
    groups = query.shape[0] // heads
    scaling = dim ** -0.5 if scaling is None else scaling
    if allowed is None:
        allowed = torch.arange(tokens, device=query.device) <= torch.arange(
            tokens - rows, tokens, device=query.device
        )[:, None]
    allowed = allowed.expand(query.shape[0], rows, tokens)
    if gate is not None:
        gate = gate.float()
    scores = []
    for head in range(heads):
        start, stop = head * groups, (head + 1) * groups
        q, v = query[start:stop], values[head]
        p = ((q @ base_key[head].T) * scaling).masked_fill(
            ~allowed[start:stop], -torch.inf
        ).softmax(dim=-1).nan_to_num()
        out = p @ v
        projection = weight[:, start * dim:stop * dim]
        parts = []
        for first in range(0, dim, chunk):
            last = min(first + chunk, dim)
            q_channel = q[..., first:last]
            delta = upgrade[head, :, first:last].T
            if rope is None:
                coefficient = q_channel.unsqueeze(-1)
            else:
                cos, sin = rope
                rotary = cos.shape[-1]
                width = max(0, min(last, rotary) - first)
                coefficient = q_channel.unsqueeze(-1).expand(-1, -1, -1, tokens).clone()
                if width:
                    idx = torch.arange(first, first + width, device=query.device)
                    partner = (idx + rotary // 2) % rotary
                    sign = torch.where(idx < rotary // 2, 1, -1)
                    coefficient[..., :width, :] = (
                        q_channel[..., :width, None] * cos[:, idx].T
                        + q[..., partner, None] * (sin[:, partner].T * sign[:, None])
                    )
            dp = p.unsqueeze(-2) * coefficient * delta * scaling
            response = dp @ v - dp.sum(dim=-1, keepdim=True) * out.unsqueeze(-2)
            if gate is not None:
                response = response * gate[start:stop, :, None, :]
            response = response.permute(1, 2, 0, 3).flatten(-2)
            parts.append(F.linear(response, projection).square().sum(dim=(0, 2)))
        scores.append(torch.cat(parts))
    return torch.stack(scores)


def layer_statistics(q_pre, q_post, k_pre, k_post, values, cos, sin, weight, gate,
                     allowed, scaling, ers_tokens):
    count = k_pre.shape[-2] // GROUP * GROUP
    short = min(count, ers_tokens)
    stats = []
    for domain, q, k in zip(DOMAINS, (q_pre, q_post), (k_pre, k_post), strict=True):
        # MixKVQ-style mean query-weighted 2-bit scale sets the layer budget.
        # Compare dimensions in the corresponding stored coordinate basis.
        blocks = k[:, :count].float().unflatten(-2, (-1, GROUP))
        _, span = affine_params(blocks, -2)
        q_abs = q.float().abs().reshape(k.shape[0], -1, q.shape[-2], k.shape[-1])
        allocation = ((span.mean(dim=1) / 3) * q_abs.mean(dim=(1, 2))).mean()
        source = k[:, :short]
        low, _ = key_quant(source)
        high, _ = key_quant(source, torch.ones_like(source[:, 0], dtype=torch.bool))
        rope = (cos[:short].float(), sin[:short].float()) if domain == "pre_rope" else None
        base = rotate(low, *rope) if rope is not None else low
        # The short offline ranking probe quantizes complete groups throughout;
        # the online-style residual window applies only to held-out decode reads.
        score = ers_scores(q_post[:, :short], base, high - low, value_quant(values[:, :short]),
                           weight, gate=gate[:, :short] if gate is not None else None,
                           allowed=allowed[..., :short, :short] if allowed is not None else None,
                           scaling=scaling, rope=rope)
        stats.append((score.float().cpu().numpy(), float(allocation)))
    return np.stack([s for s, _ in stats]), np.asarray([a for _, a in stats], dtype=np.float64)


def allocate_channels(capacities, weights, bitwidth):
    """Apportion an exact global channel count, capped by each layer's width."""
    sizes = np.asarray(capacities, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (sizes <= 0).any() or weights.shape != sizes.shape or not np.isfinite(weights).all():
        raise ValueError("invalid allocation inputs")
    if (weights < 0).any() or not 2 <= bitwidth <= 4:
        raise ValueError("invalid allocation weights or bitwidth")
    total = int(math.floor(sizes.sum() * (bitwidth - 2) / 2 + 0.5))
    quota = np.zeros(len(sizes), dtype=np.float64)
    pending = np.ones(len(sizes), dtype=bool)
    remaining = total
    while remaining:
        active = weights[pending]
        if not active.any():
            active = sizes[pending]
        proposed = remaining * (active / active.sum())
        capped = proposed >= sizes[pending]
        if not capped.any():
            quota[pending] = proposed
            break
        indices = np.flatnonzero(pending)[capped]
        quota[indices] = sizes[indices]
        pending[indices] = False
        remaining -= int(sizes[indices].sum())
    counts = np.floor(quota).astype(np.int64)
    spare = total - int(counts.sum())
    eligible = np.flatnonzero(counts < sizes)
    order = np.argsort(-(quota - counts)[eligible], kind="stable")
    counts[eligible[order[:spare]]] += 1
    return counts


def make_variants(stats):
    variants = []
    for domain_idx, domain in enumerate(DOMAINS):
        scores = {idx: score[domain_idx] for idx, (score, _) in stats.items()}
        for budget in (2.0, *BUDGETS):
            methods = ("pure_2bit",) if budget == 2 else ("uniform", "cross_layer")
            for method in methods:
                sizes = [s.size for s in scores.values()]
                weights = ([a[domain_idx] for _, a in stats.values()]
                           if method == "cross_layer" else sizes)
                counts = allocate_channels(sizes, weights, budget)
                masks = {}
                for (idx, score), count in zip(scores.items(), counts, strict=True):
                    mask = np.zeros(score.size, dtype=bool)
                    mask[np.argsort(-score.ravel(), kind="stable")[:count]] = True
                    masks[idx] = mask.reshape(score.shape)
                variants.append({
                    "id": f"{domain}.{method}.{budget:.2f}", "domain": domain, "method": method,
                    "target_bits": budget, "actual_bits": 2 + 2 * counts.sum().item() / sum(sizes),
                    "counts": dict(zip(scores, counts.tolist(), strict=True)), "masks": masks,
                })
    return variants


def output_metrics(ref, got):
    x, y = ref.float().flatten(), got.float().flatten()
    cosine = 1.0 if not x.any() and not y.any() else float(F.cosine_similarity(x, y, dim=0))
    return float((x - y).square().mean()), min(1.0, max(-1.0, cosine))


def logit_kld(ref, got):
    log_p, log_q = ref.float().log_softmax(-1), got.float().log_softmax(-1)
    return float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().clamp_min(0))


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(mode="wb", prefix=path.name + ".", suffix=".tmp",
                                       dir=path.parent, delete=False)
    temp = Path(file.name)
    try:
        with file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda f: f.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))


class Checkpoints:
    def __init__(self, path, signature):
        self.path = path
        manifest = path / "calibration.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise ValueError(f"checkpoint configuration mismatch: {path}")
        else:
            write_json(manifest, signature)

    def file(self, sample, layer):
        return self.path / f"sample-{sample:05d}-layer-{layer:03d}.npz"

    def save(self, sample, layer, stats):
        scores, weights = stats
        if not np.isfinite(scores).all() or not np.isfinite(weights).all():
            raise ValueError(f"non-finite scores for sample {sample} layer {layer}")
        atomic_write(self.file(sample, layer), lambda f: np.savez(f, scores=scores, weights=weights))

    def load(self, sample, layer):
        with np.load(self.file(sample, layer), allow_pickle=False) as data:
            return data["scores"], data["weights"]

    def aggregate(self, count, layers):
        combined = {}
        for layer in layers:
            saved = [self.load(sample, layer) for sample in range(count)]
            combined[layer] = tuple(np.stack(items).mean(axis=0, dtype=np.float64)
                                    for items in zip(*saved, strict=True))
        return combined


def calibrate(backend, checkpoint, begin, end):
    for sample in range(begin, end):
        missing = {idx for idx in backend.layers if not checkpoint.file(sample, idx).is_file()}
        if missing:
            backend.calibrate(sample, missing, lambda idx, stat: checkpoint.save(sample, idx, stat))
        if any(not checkpoint.file(sample, idx).is_file() for idx in backend.layers):
            raise RuntimeError(f"calibration did not observe every KV layer on sample {sample}")


def resume_smoke(backend, source, path, signature, count=20):
    """Reload a half-finished run, repeat its tail, then verify scores and masks."""
    mid = count // 2
    with tempfile.TemporaryDirectory(prefix="resume-smoke-", dir=path) as temp:
        target = Path(temp)
        first = Checkpoints(target, signature)
        for sample in range(mid):
            for idx in backend.layers:
                first.save(sample, idx, source.load(sample, idx))
        resumed = Checkpoints(target, signature)
        calibrate(backend, resumed, 0, count)
        before, after = (book.aggregate(count, backend.layers) for book in (source, resumed))
        stats_match = all(np.allclose(x, y, rtol=1e-5, atol=1e-10)
                          for idx in backend.layers for x, y in zip(before[idx], after[idx], strict=True))
        masks_match = all(np.array_equal(a["masks"][idx], b["masks"][idx])
                          for a, b in zip(make_variants(before), make_variants(after), strict=True)
                          for idx in backend.layers)
        return {"pass": stats_match and masks_match, "samples": count, "split_at": mid,
                "statistics_match": stats_match, "masks_match": masks_match}


def resolve_revision(config, api):
    revision = getattr(config, "_commit_hash", None) or api.model_info(MODEL_ID).sha
    if not isinstance(revision, str) or re.fullmatch(r"[a-f0-9]{40}", revision) is None:
        raise RuntimeError("Hugging Face did not resolve an immutable model revision")
    return revision


def move_except(module, skip, prefix=""):
    """Match the trainer's explicit CPU PLE placement without offload hooks."""
    if prefix in skip:
        return
    if not any(name.startswith(prefix + "." if prefix else "") for name in skip):
        module.to("cuda:0")
        return
    for param in module.parameters(recurse=False):
        param.data = param.data.to("cuda:0")
    for name, buf in module.named_buffers(recurse=False):
        setattr(module, name, buf.to("cuda:0"))
    for name, child in module.named_children():
        move_except(child, skip, f"{prefix}.{name}" if prefix else name)


def load_real_model():
    from accelerate import init_empty_weights
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.version.cuda is None or not torch.cuda.is_bf16_supported():
        raise RuntimeError("real mode requires an NVIDIA CUDA GPU with native BF16 support")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 75 * 1024**3:
        raise RuntimeError(f"real mode requires an 80 GB-class GPU, found {gpu.name}")
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    revision = resolve_revision(cfg, HfApi())
    pinned = {"revision": revision, "trust_remote_code": True}
    cfg = AutoConfig.from_pretrained(MODEL_ID, **pinned)
    options = dict(trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    code = {"code_revision": revision} if "AutoModelForCausalLM" in (getattr(cfg, "auto_map", None) or {}) else {}
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(cfg, **options, **code)
    skip = {name for name, module in empty.named_modules()
            if name.endswith(".ngram_embedding") and
            sum(param.numel() * 2 for param in module.parameters()) > 8_000_000_000}
    active_bytes = 2 * sum(param.numel() for name, param in empty.named_parameters()
                           if not any(name.startswith(entry + ".") for entry in skip))
    del empty
    if not skip or active_bytes >= gpu.total_memory * 0.94:
        raise RuntimeError(f"cannot place BF16 active weights ({active_bytes / 1e9:.2f} GB) with CPU PLE")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, config=cfg, **options, **code,
        low_cpu_mem_usage=True, device_map="cpu",
    )
    move_except(model, skip)
    for name, param in model.named_parameters():
        device = "cpu" if any(name.startswith(entry + ".") for entry in skip) else "cuda"
        if param.device.type != device or (param.is_floating_point() and param.dtype != torch.bfloat16):
            raise RuntimeError(f"unexpected placement or dtype for {name}: {param.device}, {param.dtype}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **pinned)
    return model.eval().requires_grad_(False), tokenizer, revision, sorted(skip)


def prompt_parts(sample, seed, held_out, size):
    kind = KINDS[sample % len(KINDS)]
    tag = (seed + 37 * sample) % 100_003 + (100_003 if held_out else 0)
    if held_out:
        tasks = (
            f"Derive the remainder of 17^{tag + 11} modulo 101. Explain your modular reductions.",
            f"Implement and test a Python generator that merges {tag % 13 + 2} sorted iterators.",
            f"Find the archive row with record ID R{tag}-2 and give its depot and opening time.",
            f"Three auditors inspect ledger {tag}. Infer the order if Bo precedes Dai and Cy follows Dai.",
        )
    else:
        tasks = (
            f"Solve the recurrence a[n+2] = 3*a[n+1] - a[n], with a[0]={tag % 31}, a[1]=7.",
            f"Write a SQL query and two tests for the rolling median in table readings_{tag}.",
            f"Locate record R{tag}-2 in the archive and report its depot and opening time.",
            f"Schedule four maintenance jobs for plan {tag}, honoring A before D, B after A, and C before B.",
        )
    lines = []
    for row in range(max(4, size // 5)):
        a, b = (tag + 3 * row) % 997, (tag + 17 * row) % 997
        if kind == "math":
            line = f"Scratch calculation {row}: compare ({a} + 2*{b}) mod 37 and {b} mod 19."
        elif kind == "code":
            line = f"def fixture_{row}(xs):\n    return [x * {a} for x in xs if x % 7 != {b % 7}]"
        elif kind == "long_context":
            depot = ("Birch", "Redwood", "Juniper", "Cedar")[(a + b) % 4]
            line = f"Record R{tag}-{row}: depot {depot}, opens {7 + a % 10}:30. Manifest contains {b} boxes."
        else:
            line = f"Log {row}: operation {a} starts after check {b}. Approval requires both staff signatures."
        lines.append(line)
    section = "Audit notes" if held_out else "Working notes"
    return f"{section}\n" + "\n".join(lines), "\nQuestion: " + tasks[sample % len(KINDS)]


class KernelTap:
    """Intercept the exact paired rotary call and QSA-selected SDPA invocation."""

    def __init__(self, module, callback):
        self.module = module
        self.callback = callback
        self.original_rope = module.apply_rotary_pos_emb
        self.original_registry = module.ALL_ATTENTION_FUNCTIONS
        self.pair = None

    def rotary(self, q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        output = self.original_rope(q, k=k, cos=cos, sin=sin, unsqueeze_dim=unsqueeze_dim)
        if k is not None:
            self.pair = (q, k, cos, sin)
        return output

    def get_interface(self, *args, **kwargs):
        original = self.original_registry.get_interface(*args, **kwargs)

        def wrapped(attn, q, k, v, mask, **options):
            pair, self.pair = self.pair, None
            if pair is None:
                raise RuntimeError("Qwen4 attention did not supply paired rotary activations")
            k, v = self.callback(attn, q, k, v, mask, pair)
            return original(attn, q, k, v, mask, **options)

        return wrapped

    @contextmanager
    def installed(self):
        with (
            patch.object(self.module, "apply_rotary_pos_emb", self.rotary),
            patch.object(self.module, "ALL_ATTENTION_FUNCTIONS", self),
        ):
            yield


class RealBackend:
    def __init__(self, args, start):
        self.args = args
        self.start = start
        self.model, self.tokenizer, self.revision, self.cpu_ple = load_real_model()
        cfg = self.model.config.get_text_config()
        candidates = [m for m in self.model.modules()
                      if isinstance(getattr(m, "layers", None), torch.nn.ModuleList)
                      and hasattr(getattr(m, "config", None), "layer_types")]
        if len(candidates) != 1:
            raise RuntimeError("could not uniquely identify the Qwen4 text decoder")
        self.decoder = candidates[0]
        self.layers, self.types = detect_layers(self.decoder.layers, cfg)
        modules = {inspect.getmodule(type(attn)) for attn in self.layers.values()}
        if len(modules) != 1 or any(attn.layer_idx != idx for idx, attn in self.layers.items()):
            raise RuntimeError("unexpected Qwen4 attention module mapping")
        self.module = modules.pop()
        self.gpu = torch.cuda.get_device_properties(0).name
        self.gpu_forward_seconds = 0.0
        self.device = self.model.get_input_embeddings().weight.device
        self.forward_cache_arg = "cache" if "cache" in inspect.signature(
            self.model.forward
        ).parameters else "past_key_values"

    def tokens(self, sample, held_out):
        context, question = prompt_parts(sample, self.args.seed, held_out, self.args.seq_len)
        encode = self.tokenizer.encode
        tail = encode(question, add_special_tokens=False)
        prefix = encode(context, add_special_tokens=False)
        length = self.args.seq_len - len(tail)
        if length <= 0 or len(prefix) < length:
            raise ValueError("could not fit context and question at --seq-len")
        return torch.tensor([prefix[:length] + tail], device=self.device)

    def forward(self, tokens, *, use_cache=False, cache=None, decoder_only=False):
        if time.monotonic() - self.start >= self.args.max_gpu_hours * 3600:
            raise RuntimeError("GPU session time limit reached; calibration checkpoints retained")
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if decoder_only:
            result = self.decoder(input_ids=tokens, use_cache=use_cache)
        else:
            result = self.model(input_ids=tokens, use_cache=use_cache, logits_to_keep=1,
                                **{self.forward_cache_arg: cache})
        end.record()
        end.synchronize()
        self.gpu_forward_seconds += start.elapsed_time(end) / 1000
        return result

    @torch.inference_mode()
    def calibrate(self, sample, missing, save):
        gates = {}

        def gate_hook(idx, dim, num_q_heads):
            def capture(module, inputs, output):
                if output.shape[-1] == 2 * num_q_heads * dim:
                    packed = output[0, :self.args.ers_tokens].unflatten(-1, (-1, 2 * dim))
                    gates[idx] = packed[..., dim:].transpose(0, 1).sigmoid()
                else:
                    gates[idx] = None
            return capture

        def collect(attn, q, k, v, mask, pair):
            idx = attn.layer_idx
            if idx in missing:
                q_pre, k_pre, cos, sin = pair
                if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
                    raise RuntimeError("real attention did not run in BF16")
                if mask is None:
                    allowed = None
                elif mask.dtype == torch.bool:
                    allowed = mask[0]
                else:
                    allowed = mask[0] >= -1e4
                save(idx, layer_statistics(
                    q_pre[0], q[0], k_pre[0], k[0], v[0], cos[0], sin[0],
                    attn.o_proj.weight, gates.pop(idx, None), allowed, attn.scaling, self.args.ers_tokens,
                ))
            return k, v

        with ExitStack() as stack:
            num_q_heads = self.model.config.get_text_config().num_attention_heads
            for idx in missing:
                attn = self.layers[idx]
                handle = attn.q_proj.register_forward_hook(gate_hook(idx, attn.head_dim, num_q_heads))
                stack.callback(handle.remove)
            stack.enter_context(KernelTap(self.module, collect).installed())
            self.forward(self.tokens(sample, False), decoder_only=True)

    @torch.inference_mode()
    def evaluate(self, sample, variants):
        tokens = self.tokens(sample, True)
        raw_keys = {}

        def capture(attn, q, k, v, mask, pair):
            _, raw, cos, sin = pair
            raw_keys[attn.layer_idx] = (raw.contiguous(), (cos, sin))
            return k, v

        with KernelTap(self.module, capture).installed():
            prefill = self.forward(tokens[:, :-1], use_cache=True, decoder_only=True)
        cache = getattr(prefill, "cache", None)
        if cache is None:
            cache = prefill.past_key_values
        del prefill
        if raw_keys.keys() != self.layers.keys():
            raise RuntimeError("prefill did not visit every full-attention KV-cache layer")
        masks_by_id = {arm["id"]: {idx: torch.as_tensor(mask, device=self.device)
                                   for idx, mask in arm["masks"].items()} for arm in variants}

        def run(arm):
            outputs = {}
            hits = set()

            def replace(attn, q, k, v, mask, pair):
                idx = attn.layer_idx
                raw, rope = raw_keys[idx]
                if idx in hits or q.shape[-2] != 1 or k.shape[-2] != tokens.shape[-1]:
                    raise RuntimeError(f"unexpected cached attention shape or duplicate layer {idx}")
                if any(x.dtype != torch.bfloat16 or x.device.type != "cuda" for x in (q, k, v)):
                    raise RuntimeError(f"layer {idx} did not run BF16 attention on CUDA")
                hits.add(idx)
                return quantized_cache(k, v, raw, rope, arm["domain"], masks_by_id[arm["id"]][idx])

            def output_hook(idx):
                def capture_output(module, inputs, result):
                    outputs[idx] = result[0].detach()
                return capture_output

            with ExitStack() as stack:
                for idx, attn in self.layers.items():
                    stack.callback(attn.register_forward_hook(output_hook(idx)).remove)
                if arm is not None:
                    stack.enter_context(KernelTap(self.module, replace).installed())
                result = self.forward(tokens[:, -1:], use_cache=True, cache=copy.deepcopy(cache))
            if outputs.keys() != self.layers.keys() or (arm is not None and hits != self.layers.keys()):
                raise RuntimeError("decode did not observe every full-attention KV-cache layer")
            return outputs, result.logits

        ref, logits = run(None)
        return [compare_forward(ref, logits, *run(arm)) for arm in variants]


def compare_forward(ref, logits, outputs, quant_logits):
    metrics = {idx: output_metrics(ref[idx], outputs[idx]) for idx in ref}
    return {
        "attention_output_mse": float(np.mean([mse for mse, _ in metrics.values()])),
        "attention_output_cosine": float(np.mean([cos for _, cos in metrics.values()])),
        "next_token_logit_kld": logit_kld(logits, quant_logits),
        "per_layer": {idx: {"mse": mse, "cosine": cosine} for idx, (mse, cosine) in metrics.items()},
    }


class DryBackend:
    """Deterministic CPU fixtures running the same scoring and quantization code."""

    def __init__(self, args):
        self.args = args
        self.layers = {1: None, 4: None}
        self.types = ["linear_attention", "indexed_attention", "linear_attention",
                      "linear_attention", "full_attention"]
        self.revision = None
        self.cpu_ple = []
        self.gpu = None
        self.gpu_forward_seconds = 0.0

    def activations(self, sample, idx, held_out):
        seed = (self.args.seed + 1009 * sample + 31 * idx + (9_000_011 if held_out else 0))
        rng = torch.Generator().manual_seed(seed)
        size = self.args.seq_len
        q = torch.randn(4, size, 8, generator=rng)
        k = torch.randn(2, size, 8, generator=rng) * (0.25 if idx == 1 else 2.0)
        v = torch.randn(k.shape, generator=rng)
        weight = torch.randn(12, 32, generator=rng) / math.sqrt(32)
        angles = torch.arange(size)[:, None] * torch.tensor([0.6, 0.2, 0.6, 0.2])
        return q, k, v, angles.cos(), angles.sin(), weight

    def calibrate(self, sample, missing, save):
        for idx in sorted(missing):
            q, k, v, cos, sin, weight = self.activations(sample, idx, False)
            save(idx, layer_statistics(q, rotate(q, cos, sin), k, rotate(k, cos, sin),
                                       v, cos, sin, weight, None, None, 8 ** -0.5,
                                       self.args.ers_tokens))

    def evaluate(self, sample, variants):
        activations = {idx: self.activations(sample, idx, True) for idx in self.layers}
        decoder = torch.randn(31, 12, generator=torch.Generator().manual_seed(7))

        def run(arm):
            outputs = {}
            for idx, (q, raw, value, cos, sin, weight) in activations.items():
                key = rotate(raw, cos, sin)[None]
                value = value[None]
                if arm is not None:
                    key, value = quantized_cache(key, value, raw[None], (cos[None], sin[None]),
                                                 arm["domain"], torch.from_numpy(arm["masks"][idx]))
                query = rotate(q, cos, sin)[None, :, -1:]
                response = F.scaled_dot_product_attention(
                    query, key.repeat_interleave(2, 1), value.repeat_interleave(2, 1)
                )
                outputs[idx] = F.linear(response.flatten(), weight).tanh()
            logits = F.linear(torch.stack(list(outputs.values())).sum(0), decoder)
            return outputs, logits

        ref, logits = run(None)
        return [compare_forward(ref, logits, *run(arm)) for arm in variants]


def packed_layout(variant, layer_types, seq_len):
    layers = []
    end = max(0, seq_len - RESIDUAL) // GROUP * GROUP
    native_tokens = seq_len - end
    for cache_idx, (layer_idx, mask) in enumerate(variant["masks"].items()):
        kv_heads, dim = mask.shape
        heads = []
        offset = 0
        for head_idx, head in enumerate(mask):
            protected = np.flatnonzero(head).tolist()
            baseline = np.flatnonzero(~head).tolist()
            low_bytes, high_bytes = len(baseline) * 8, len(protected) * 16
            stride = low_bytes + high_bytes + 4 * dim
            heads.append({
                "head_index": head_idx, "protected_channel_indices": protected,
                "channel_order": baseline + protected,
                "group_offset_bytes": offset, "head_group_stride_bytes": stride,
                "key_2bit_offset_bytes": offset, "key_4bit_offset_bytes": offset + low_bytes,
                "key_metadata_offset_bytes": offset + low_bytes + high_bytes,
            })
            offset += stride
        value_codes = math.ceil(dim * 2 / 8)
        value_head_stride = value_codes + math.ceil(dim / GROUP) * 4
        value_stride = kv_heads * value_head_stride
        native_stride = kv_heads * dim * 2
        group_count = end // GROUP
        packed = group_count * offset + end * value_stride + native_tokens * native_stride * 2
        fp16 = seq_len * native_stride * 2
        q4_block = math.ceil(dim / 32) * 18
        q4 = seq_len * kv_heads * q4_block * 2
        layers.append({
            "layer_index": layer_idx, "cache_index": cache_idx, "layer_type": layer_types[layer_idx],
            "kv_heads": kv_heads, "head_dim": dim, "key_heads": heads,
            "key_group_stride_bytes": offset, "value_token_stride_bytes": value_stride,
            "value_head_stride_bytes": value_head_stride, "value_metadata_offset_bytes": value_codes,
            "native_key_token_stride_bytes": native_stride, "native_value_token_stride_bytes": native_stride,
            "memory_at_eval_length": {"packed_bytes": packed, "fp16_bytes": fp16, "q4_0_bytes": q4},
        })
    totals = {key: sum(row["memory_at_eval_length"][key] for row in layers)
              for key in ("packed_bytes", "fp16_bytes", "q4_0_bytes")}
    return {
        "schema": "oarskv-packed-layout-v1", "target": ["MI210", "EPYC", "llama.cpp"],
        "variant_id": variant["id"], "rope_winner": variant["domain"],
        "rotate_keys_on_read": variant["domain"] == "pre_rope", "online_scoring": False,
        "layer_index_map": {str(row["layer_index"]): row["cache_index"] for row in layers},
        "group_tokens": GROUP, "minimum_native_tail_tokens": RESIDUAL,
        "max_native_tail_tokens": RESIDUAL + GROUP - 1, "key_average_payload_bits": variant["actual_bits"],
        "encoding": {
            "byte_order": "little", "codes": "unsigned, least significant bits first",
            "key_layout": "group, KV head, 2-bit channel slab, 4-bit channel slab, metadata",
            "key_channel_strides_bytes": {"2bit": 8, "4bit": 16},
            "key_channel_order": "ascending unprotected channels then ascending protected channels",
            "value_layout": "token, KV head, 2-bit channel codes, metadata for each 32-channel group",
            "metadata": "BF16 minimum and BF16 range, 4 bytes per (channel, key group) or value group",
            "dequantization": "minimum + code * (range / (2**bits - 1)); zero range gives minimum",
            "tail_layout": "separate native BF16 token-major K and V arrays in original head/channel order",
        },
        "memory": {
            "scope": "full-attention K/V only; excludes QSA index, GDN state, allocator padding and static mask",
            "sequence_tokens": seq_len, "quantized_tokens": end, "native_tokens": native_tokens,
            "q4_0_comparator": "18 bytes per 32 values, row padded per head, all tokens",
            **totals,
            "reduction_vs_fp16": 1 - totals["packed_bytes"] / totals["fp16_bytes"],
            "reduction_vs_q4_0": 1 - totals["packed_bytes"] / totals["q4_0_bytes"],
        },
        "layers": layers,
    }


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def export(out_dir, out_tar, stats, variants, layout, receipt):
    arrays = {}
    for idx, (scores, weights) in stats.items():
        for domain_idx, domain in enumerate(DOMAINS):
            arrays[f"{domain}.layer_{idx}.ers"] = scores[domain_idx].astype(np.float32)
            arrays[f"{domain}.layer_{idx}.allocation_weight"] = np.asarray([weights[domain_idx]])
    for arm in variants:
        arrays[f"{arm['id']}.layer_indices"] = np.asarray(list(arm["counts"]), dtype=np.int32)
        arrays[f"{arm['id']}.protected_counts"] = np.asarray(list(arm["counts"].values()), dtype=np.int32)
        for idx, mask in arm["masks"].items():
            arrays[f"{arm['id']}.layer_{idx}.mask"] = mask
    try:
        from safetensors.numpy import save, load_file
    except ImportError:
        mask_path = out_dir / "oarskv_static_masks.npz"
        atomic_write(mask_path, lambda f: np.savez_compressed(f, **arrays))
        with np.load(mask_path, allow_pickle=False) as data:
            restored = dict(data)
    else:
        mask_path = out_dir / "oarskv_static_masks.safetensors"
        atomic_write(mask_path, lambda f: f.write(save(arrays)))
        restored = load_file(str(mask_path))
    if restored.keys() != arrays.keys() or any(
        not np.array_equal(arrays[key], restored[key]) for key in arrays
    ):
        raise RuntimeError("mask artifact failed read-back")
    layout_path, receipt_path = (out_dir / name for name in ("oarskv_packed_layout_spec.json", "receipt.json"))
    manifest = out_dir / "SHA256SUMS"
    paths = (mask_path, layout_path, receipt_path)
    if out_tar is not None and out_tar.resolve() in {p.resolve() for p in (*paths, manifest)}:
        raise ValueError("--out-tar must be distinct from exported files")
    receipt["mask_artifact"] = mask_path.name
    write_json(layout_path, layout)
    write_json(receipt_path, receipt)
    checksums = {path.name: digest(path) for path in paths}
    atomic_write(manifest, lambda f: f.write("".join(
        f"{checksum}  {name}\n" for name, checksum in sorted(checksums.items())
    ).encode()))
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if digest(out_dir / name) != checksum:
            raise RuntimeError(f"SHA-256 verification failed for {name}")
    if out_tar is not None:
        def archive(file):
            with tarfile.open(fileobj=file, mode="w:gz") as tar:
                for path in (*paths, manifest):
                    tar.add(path, arcname=path.name)
        atomic_write(out_tar, archive)


def evaluation_table(backend, variants, samples):
    measurements = [backend.evaluate(sample, variants) for sample in range(samples)]
    table = []
    for arm, rows in zip(variants, zip(*measurements, strict=True), strict=True):
        row = {key: value for key, value in arm.items() if key != "masks"}
        for name in ("attention_output_mse", "attention_output_cosine", "next_token_logit_kld"):
            row[name] = float(np.mean([result[name] for result in rows]))
        row["per_layer"] = {
            idx: {name: float(np.mean([result["per_layer"][idx][name] for result in rows]))
                  for name in ("mse", "cosine")}
            for idx in backend.layers
        }
        table.append(row)
    return table


def comparisons(table, synthetic):
    metric = "next_token_logit_kld"
    rows = {(r["domain"], r["method"], r["target_bits"]): r for r in table}
    cross = []
    rope = []
    for budget in (2.0, *BUDGETS):
        for method in (("pure_2bit",) if budget == 2 else ("uniform", "cross_layer")):
            pre, post = (rows[domain, method, budget][metric] for domain in DOMAINS)
            rope.append({"method": method, "target_bits": budget, "pre_rope_kld": pre,
                         "post_rope_kld": post, "winner": "pre_rope" if pre < post else "post_rope"})
        if budget > 2:
            for domain in DOMAINS:
                cross.append({"domain": domain, "target_bits": budget,
                              "uniform_kld": rows[domain, "uniform", budget][metric],
                              "cross_layer_kld": rows[domain, "cross_layer", budget][metric]})
    winner = min((r for r in table if r["method"] == "cross_layer"),
                 key=lambda r: (r[metric], r["target_bits"], r["domain"] != "post_rope"))
    domain, budget = winner["domain"], winner["target_bits"]
    baseline = rows[domain, "pure_2bit", 2.0][metric]
    uniform = rows[domain, "uniform", budget][metric]
    if synthetic:
        recommendation = ("HOLD", "Synthetic pipeline validation only")
    elif winner[metric] >= baseline:
        recommendation = ("DROP", "Selected mask did not improve on its 2-bit baseline")
    elif winner[metric] >= uniform:
        recommendation = ("HOLD", "Selected mask improved on 2-bit keys but did not beat equal-bit uniform allocation")
    else:
        recommendation = ("GO", "Selected mask beat 2-bit and equal-bit uniform allocation; proceed to hardware validation")
    return winner, rope, cross, recommendation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("real",), help="run frozen BF16 Qwen4 on CUDA")
    parser.add_argument("--dry-run", action="store_true", help="run deterministic CPU fixtures")
    parser.add_argument("--checkpoint-dir", type=Path, help="calibration directory on persistent Drive")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--num-calib-samples", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--eval-samples", type=int)
    parser.add_argument("--ers-tokens", type=int, default=128)
    parser.add_argument("--resume-smoke", action="store_true", help="mandatory in real mode; always run in dry mode")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--cu-per-hour", type=float, help="Colab meter rate for estimated CU")
    parser.add_argument("--cu-used", type=float, help="actual CU consumed, from the Colab meter")
    parser.add_argument("--max-gpu-hours", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.dry_run == (args.mode == "real"):
        parser.error("select exactly one of --dry-run or --mode real")
    if not args.dry_run and (not args.resume_smoke or args.checkpoint_dir is None):
        parser.error("real mode requires --resume-smoke and --checkpoint-dir")
    for option, dry, real in (("num_calib_samples", 20, 32), ("seq_len", 192, 2048), ("eval_samples", 4, 8)):
        if getattr(args, option) is None:
            setattr(args, option, dry if args.dry_run else real)
    if (args.num_calib_samples < 2 or args.eval_samples < 1 or args.seq_len < RESIDUAL + GROUP
            or not GROUP <= args.ers_tokens <= args.seq_len or args.ers_tokens % GROUP
            or args.seed < 0):
        parser.error("require >=2 calibration samples, >=1 eval sample, >=160 tokens, a nonnegative seed, "
                     "and --ers-tokens in 32-token multiples within --seq-len")
    for name in ("cu_per_hour", "cu_used", "max_gpu_hours"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not 0 < args.max_gpu_hours <= 2:
        parser.error("--max-gpu-hours must be in (0, 2]")
    start = time.monotonic()
    if args.dry_run:
        torch.set_num_threads(1)
    backend = DryBackend(args) if args.dry_run else RealBackend(args, start)
    checkpoint_dir = args.checkpoint_dir or (args.out_dir / "checkpoints")
    signature = {
        "schema": "oarskv-calibration-v1", "model_id": MODEL_ID, "revision": backend.revision,
        "mode": "dry_run" if args.dry_run else "real", "seed": args.seed, "seq_len": args.seq_len,
        "ers_tokens": args.ers_tokens, "layer_types": backend.types,
    }
    book = Checkpoints(checkpoint_dir, signature)
    calibrate(backend, book, 0, args.num_calib_samples)
    smoke_count = min(20, args.num_calib_samples)
    smoke = resume_smoke(backend, book, checkpoint_dir, signature, smoke_count)
    if not smoke["pass"]:
        raise RuntimeError(f"mandatory checkpoint-resume gate failed: {smoke}")
    stats = book.aggregate(args.num_calib_samples, backend.layers)
    variants = make_variants(stats)
    table = evaluation_table(backend, variants, args.eval_samples)
    winner, rope, cross, recommendation = comparisons(table, args.dry_run)
    chosen = next(arm for arm in variants if arm["id"] == winner["id"])
    layout = packed_layout(chosen, backend.types, args.seq_len)
    wall = time.monotonic() - start
    receipt = {
        **signature, "schema": "oarskv-static-mask-receipt-v1", "resolved_commit_sha": backend.revision,
        "target_weights_frozen": True, "weight_dtype": None if args.dry_run else "bfloat16",
        "cpu_ple_modules": backend.cpu_ple, "layer_types_breakdown": dict(Counter(backend.types)),
        "full_attention_layers": list(backend.layers), "num_calib_samples": args.num_calib_samples,
        "eval_samples": args.eval_samples, "prompt_categories": list(KINDS),
        "calibration_protocol": {
            "key_group_tokens": GROUP, "eval_minimum_native_tail_tokens": RESIDUAL,
            "ers": "projected softmax Jacobian response to individual 2-to-4-bit channel upgrades",
            "allocation": "layer mean of 2-bit channel scale times mean absolute grouped query",
        },
        "evaluation_protocol": "one held-out next-token decode per sequence from a shared native prefix cache",
        "kl_direction": "KL(native logits || quantized logits)", "comparison_table": table,
        "pre_vs_post_rope": rope, "uniform_vs_cross_layer": cross, "winner": winner["id"],
        "resume_smoke": smoke, "recommendation": recommendation[0], "recommendation_reason": recommendation[1],
        "metrics": {
            "gpu": backend.gpu, "wall_seconds": wall,
            "gpu_session_seconds": 0.0 if args.dry_run else wall,
            "cuda_forward_event_seconds": backend.gpu_forward_seconds,
            "gpu_peak_allocated_bytes": 0 if args.dry_run else torch.cuda.max_memory_allocated(0),
            "cu_per_hour": args.cu_per_hour, "cu_used_reported": 0.0 if args.dry_run else args.cu_used,
            "cu_used_estimated": (0.0 if args.dry_run else
                                  None if args.cu_per_hour is None else wall * args.cu_per_hour / 3600),
        },
    }
    export(args.out_dir, args.out_tar, stats, variants, layout, receipt)
    print(f"{receipt['recommendation']} | {winner['id']} | {args.out_dir / 'receipt.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
