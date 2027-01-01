"""Train and export the Qwen4 DFlash2 post-normalization BIFOCAL v2 residual."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tarfile
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

if __package__:
    from . import colab_bifocal_anchor_residual_df2 as v1
else:
    import colab_bifocal_anchor_residual_df2 as v1

TASK = "COLAB-BIFOCAL-RETRAIN-V2-1"
TARGET = "Qwen/Qwen4-35B-A3B"
DRAFTER = "RadixArk/Qwen4-35B-A3B-Dflash2"
NEAR_WINDOW, FAR_SLOTS, REFRESH_STRIDE = 2048, 496, 4
TARGET_LAYER, RES_NORM_EPS = 39, 1e-6
N_KV, GROUP, HEAD_DIM, HIDDEN, SCALE = 2, 8, 256, 2048, 0.0625
DTYPE = torch.bfloat16
WIDTHS = (8, 16)
TOP_K = 64
SMOKE_TRAIN, SMOKE_EVAL = 20, 10
EVAL_LENGTHS = (1536, 3072, 4096, 6144)
TENSOR_PREFIX = "bifocal.anchor."


class BifocalAnchorResidualV2(nn.Module):
    """Broadcast one normalized anchor residual through independent draft-slot gates."""

    near_window = NEAR_WINDOW
    far_slots = FAR_SLOTS
    refresh_stride = REFRESH_STRIDE
    target_layer = TARGET_LAYER
    res_norm_eps = RES_NORM_EPS

    def __init__(self, n_kv=N_KV, group=GROUP, head_dim=HEAD_DIM, hidden=HIDDEN, scale=SCALE):
        super().__init__()
        self.n_kv, self.group, self.d, self.hidden, self.scale = n_kv, group, head_dim, hidden, scale
        self.k_adapter = nn.Parameter(torch.eye(head_dim).repeat(n_kv, 1, 1))
        self.res_out = nn.Parameter(torch.empty(hidden, n_kv * group * head_dim))
        nn.init.normal_(self.res_out, std=0.02)
        self.alpha_gate = nn.Parameter(torch.zeros(hidden))
        self.slot_gate = nn.Parameter(torch.full((16,), 0.5))

    def projection(self, q, near_k, far_k, far_v):
        """Return the raw and RMS-normalized FP32 residual before either gate."""
        n, _, hq, d = q.shape
        cd = q.dtype
        fk = torch.einsum("ntkd,kde->ntke", far_k, self.k_adapter.to(cd))
        fk = fk.repeat_interleave(self.group, dim=2)
        nk = near_k.repeat_interleave(self.group, dim=2)
        fv = far_v.repeat_interleave(self.group, dim=2)
        sf = self.scale * torch.einsum("nbhd,nthd->nbht", q, fk).float()
        sn = self.scale * torch.einsum("nbhd,nthd->nbht", q, nk).float()
        lse = torch.logsumexp(torch.cat([sn, sf], dim=-1), dim=-1, keepdim=True)
        w = torch.exp(sf - lse).to(cd)
        o = torch.einsum("nbht,nthd->nbhd", w, fv).reshape(n, 1, hq * d)
        raw = o.float() @ self.res_out.float().T
        inv_rms = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + self.res_norm_eps)
        return raw, raw * inv_rms

    def gated(self, normed, width):
        slot_s = torch.tanh(self.slot_gate[:width].float())[None, :, None]
        return normed * torch.tanh(self.alpha_gate.float())[None, None, :] * slot_s

    def forward(self, q, near_k, far_k, far_v, width=16):
        if q.shape[1] != 1 or not 1 <= width <= self.slot_gate.numel():
            raise ValueError("expected one anchor query and width in [1, 16]")
        _, normed = self.projection(q, near_k, far_k, far_v)
        return self.gated(normed, width).to(q.dtype)


def pick_slots(q_recent, keys, near=NEAR_WINDOW, far=FAR_SLOTS):
    """V1 QSA mass with causal rows ending at the last committed refresh."""
    if len(keys) <= near:
        return keys.new_empty(0, dtype=torch.long)
    nkv, d = keys.shape[1:]
    grouped = q_recent.float().reshape(len(q_recent), nkv, -1, d)
    scores = SCALE * torch.einsum("ahgd,thd->ahgt", grouped, keys.float())
    pos = torch.arange(len(keys), device=keys.device)
    masked = scores.masked_fill(pos > pos[-len(q_recent):, None, None, None], -torch.inf)
    return v1.select_far_slots(masked.softmax(-1).sum((0, 1, 2)), near, far)


def slots_at(q, k, length):
    refresh = length - length % REFRESH_STRIDE
    return pick_slots(q[max(0, refresh - REFRESH_STRIDE):refresh], k[:refresh])


def metadata():
    return {
        "general.architecture": "bifocal",
        "general.name": "qwen4-35b-a3b-df2-bifocal-v2",
        "bifocal.version": 2,
        "bifocal.res_norm_eps": RES_NORM_EPS,
        "bifocal.near_window": NEAR_WINDOW,
        "bifocal.far_slots": FAR_SLOTS,
        "bifocal.refresh_stride": REFRESH_STRIDE,
        "bifocal.attention_scale": SCALE,
        "bifocal.n_kv_heads": N_KV,
        "bifocal.group": GROUP,
        "bifocal.head_dim": HEAD_DIM,
        "bifocal.target_layer": TARGET_LAYER,
    }


def export_gguf(path, model):
    import gguf

    tensors = {
        TENSOR_PREFIX + "k_adapter": model.k_adapter.detach().cpu().to(DTYPE).contiguous(),
        TENSOR_PREFIX + "res_out": model.res_out.detach().cpu().to(DTYPE).contiguous(),
        TENSOR_PREFIX + "alpha_gate": model.alpha_gate.detach().cpu().float().contiguous(),
        TENSOR_PREFIX + "slot_gate": model.slot_gate.detach().cpu().float().contiguous(),
    }
    shapes = [(256, 256, 2), (4096, 2048), (2048,), (16,)]
    if [tuple(reversed(t.shape)) for t in tensors.values()] != shapes:
        raise ValueError("GGUF export requires production dimensions")
    kvs = metadata()
    v1.write_gguf_v3(path, kvs, tensors)
    reader = gguf.GGUFReader(path)
    if reader.fields["GGUF.version"].contents() != 3 or len(reader.tensors) != len(tensors):
        raise ValueError("GGUF version or tensor count differs")
    for key, value in kvs.items():
        field = reader.fields[key]
        kind = {str: gguf.GGUFValueType.STRING, int: gguf.GGUFValueType.UINT32,
                float: gguf.GGUFValueType.FLOAT32}[type(value)]
        expected = float(torch.tensor(value, dtype=torch.float32)) if isinstance(value, float) else value
        if field.types != [kind] or field.contents() != expected:
            raise ValueError(f"GGUF metadata differs: {key}")
    for desc, (name, tensor), shape in zip(reader.tensors, tensors.items(), shapes, strict=True):
        bf16 = tensor.dtype == DTYPE
        kind = gguf.GGMLQuantizationType.BF16 if bf16 else gguf.GGMLQuantizationType.F32
        payload = tensor.view(torch.int16) if bf16 else tensor
        if (desc.name != name or tuple(desc.shape) != shape or desc.tensor_type != kind
                or desc.data.tobytes() != payload.numpy().tobytes()):
            raise ValueError(f"GGUF tensor readback differs: {name}")


@torch.no_grad()
def parity_case(model, generator, length, far, width):
    def sample(*shape):
        # BF16-representable input values, promoted to FP32 for the kernel reference.
        return torch.randn(shape, generator=generator).to(DTYPE).float()

    q_recent = sample(REFRESH_STRIDE, N_KV * GROUP, HEAD_DIM)
    q_anchor = q_recent[None, -1:]
    k_all = sample(1, length, N_KV, HEAD_DIM)
    v_all = sample(1, length, N_KV, HEAD_DIM)
    base_hidden = sample(1, width, HIDDEN)
    slots = pick_slots(q_recent, k_all[0], far=far)
    args = q_anchor, k_all[:, -NEAR_WINDOW:], k_all[:, slots], v_all[:, slots]
    raw, normed = model.projection(*args)
    delta = model(*args, width=width)
    model.alpha_gate.zero_()
    alpha0 = model(*args, width=width)
    model.alpha_gate.fill_(0.25)
    if torch.count_nonzero(alpha0) or not torch.equal(base_hidden + alpha0, base_hidden):
        raise RuntimeError("alpha=0 violates the identity invariant")
    return {
        "n_kv": N_KV, "group": GROUP, "d": HEAD_DIM, "hidden": HIDDEN, "T": length,
        "near": NEAR_WINDOW, "far": far, "B": width, "scale": SCALE, "refresh_stride": REFRESH_STRIDE,
        "res_norm_eps": RES_NORM_EPS,
        **{key: tensor.tolist() for key, tensor in {
            "q_recent": q_recent, "q_anchor": q_anchor, "k_all": k_all, "v_all": v_all,
            "base_hidden": base_hidden, "selected_slots": slots, "alpha0_delta": alpha0,
            "alpha025_raw": raw, "alpha025_normed": normed, "alpha025_delta": delta,
            "alpha025_hidden_out": base_hidden + delta,
        }.items()},
        "alpha0_all_zeros": True,
    }


@torch.no_grad()
def dump_sanity_parity(folder):
    folder.mkdir(parents=True, exist_ok=True)
    seed = 41
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = BifocalAnchorResidualV2()
    model.k_adapter.add_(torch.randn(model.k_adapter.shape, generator=generator) * 0.01)
    # Compute against the exact serialized BF16 weights.
    for tensor in (model.k_adapter, model.res_out):
        tensor.copy_(tensor.to(DTYPE))
    model.alpha_gate.fill_(0.25)
    path = folder / "bifocal_drafter_v2_sanity.gguf"
    export_gguf(path, model)
    record = parity_case(model, generator, 2112, 32, 8)
    record.update(seed=seed, dtype="float32", gguf=path.name, gguf_sha256=v1._sha(path),
                  production=parity_case(model, generator, 3072, FAR_SLOTS, 16))
    dump_json(folder / "sanity_parity_v2.json", record)


def dump_json(path, record):
    with path.open("w") as out:
        json.dump(record, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def atomic_save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            torch.save(record, out)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def top_teacher(logits):
    """Absolute teacher log probabilities for top tokens plus the exact residual bucket."""
    logits = logits.float()
    values, ids = logits.topk(TOP_K, dim=-1)
    z = logits.logsumexp(-1, keepdim=True)
    tail = logits.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True) - z
    return ids.int(), values - z, tail


def teacher_kl(logits, ids, logp, tail_logp):
    """KL on the retained token IDs and their complement, using the full student normalizer."""
    ids = ids.long()
    z = logits.logsumexp(-1, keepdim=True)
    student = logits.gather(-1, ids) - z
    complement = logits.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True) - z
    tail = torch.where(torch.isfinite(tail_logp), tail_logp, 0.0)
    complement = torch.where(torch.isfinite(tail_logp), complement, 0.0)
    return (logp.exp() * (logp - student)).sum(-1) + tail_logp.exp().squeeze(-1) * (
        tail - complement).squeeze(-1)


def full_kl(reference, logits):
    lp, lq = reference.float().log_softmax(-1), logits.float().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def anchor_lengths(length, windows):
    """Evenly cover the doc with disjoint 16-token teacher windows."""
    latest = (length - 16 - 2080) // 16
    if latest < 0:
        raise ValueError("document cannot fit an anchor at or after 2080")
    count = min(windows, latest + 1)
    return 2080 + 16 * torch.linspace(0, latest, count).round().long()


def token_hash(tokens):
    return hashlib.sha256(torch.as_tensor(tokens, dtype=torch.int64).cpu().numpy().tobytes()).hexdigest()


def corpus(tokenizer, n_train, eval_per_length, seed):
    """Pack real passages from split-specific streams, keeping held-out source rows disjoint."""
    from datasets import load_dataset

    specs = (
        ("Salesforce/wikitext", "wikitext-103-raw-v1", "validation", lambda row: row["text"]),
        ("openai/gsm8k", "main", "test", lambda row: row["question"] + "\n" + row["answer"]),
        ("code-search-net/code_search_net", "python", "test", lambda row: row["whole_func_string"]),
        ("wikimedia/wikipedia", "20231101.en", "train", lambda row: row["text"]),
    )
    rng = random.Random(seed)
    passages = set()
    documents = set()

    def stream(spec, held_out):
        name, config, eval_split, render = spec
        try:
            split = eval_split if held_out else "train"
            rows = load_dataset(name, config, split=split, streaming=True)
            for row in rows:
                text = render(row).strip()
                if not text:
                    continue
                key = hashlib.sha256(" ".join(text.split()).encode()).digest()
                # Wikipedia fallback has a single publisher split.
                if eval_split == "train" and (key[0] % 8 == 0) != held_out:
                    continue
                if key not in passages:
                    passages.add(key)
                    yield tokenizer.encode(text + "\n\n", add_special_tokens=False)
        except Exception as exc:
            print(f"[corpus] {name}/{config} unavailable on this split: {exc}", flush=True)

    def partition(lengths, held_out):
        sources = [(spec[0], stream(spec, held_out)) for spec in specs]
        docs = []
        for i, length in enumerate(lengths):
            # Rotate primary sources. The fourth source is a fallback when a primary stream fails.
            start = i % (len(sources) - 1)
            tokens, used = [], set()
            for offset in range(len(sources)):
                index = (start + offset) % (len(sources) - 1) if offset < len(sources) - 1 else len(sources) - 1
                name, rows = sources[index]
                while len(tokens) < length:
                    row = next(rows, None)
                    if row is None:
                        break
                    if row:
                        used.add(name)
                        tokens.extend(row)
                if len(tokens) >= length:
                    break
            if len(tokens) < length:
                raise RuntimeError(f"real corpus exhausted at document {i} (need {length} tokens)")
            tokens = torch.tensor(tokens[:length])
            digest = token_hash(tokens)
            if digest in documents:
                raise RuntimeError("duplicate tokenized documents across the real corpus")
            documents.add(digest)
            docs.append((tokens, sorted(used), digest))
        return docs

    held_out = partition([t + 16 for _ in range(eval_per_length) for t in EVAL_LENGTHS], True)
    training = partition([rng.randint(4096, 6144) for _ in range(n_train)], False)
    return training, held_out


class DocumentCapture(v1.RealCapture):
    """One BF16 teacher prefill with full layer-39 QSA and DF2 taps."""

    @torch.no_grad()
    def prefill(self, tokens, positions):
        record = {}
        device = self.target.get_input_embeddings().weight.device
        if device.type == "meta":
            device = torch.device(self.device)

        def read_qsa(module, args, kwargs):
            # Request every Q once, irrespective of how many draft windows the doc yields.
            record.update(v1.capture_qsa(module, args, kwargs, len(tokens), len(tokens)))

        handle = self.attn.register_forward_pre_hook(read_qsa, with_kwargs=True)
        self.taps.feats.clear()
        self.taps.enabled = True
        try:
            out = self.target(input_ids=tokens[None].to(device), use_cache=False,
                              logits_to_keep=positions.to(device))
        finally:
            handle.remove()
            self.taps.enabled = False
        record["features"] = torch.cat([
            self.taps.feats.pop(tap)[0].to(DTYPE) for tap in self.taps.ids
        ], dim=-1)
        if out.logits.shape[1] != positions.numel():
            raise RuntimeError("target did not honor indexed logits_to_keep")
        return record, out.logits[0]

    @torch.no_grad()
    def verify(self, prefix, draft):
        """Run the real target over the proposed block, including its bonus prediction."""
        device = self.target.get_input_embeddings().weight.device
        if device.type == "meta":
            device = torch.device(self.device)
        tokens = torch.cat((prefix, draft.cpu()))
        out = self.target(input_ids=tokens[None].to(device), use_cache=False,
                          logits_to_keep=len(draft) + 1)
        return out.logits[0].argmax(-1).cpu()


def load_real(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("--mode real requires a CUDA device with BF16 support")
    if __package__:
        from . import df2_colab_trainer as trainer
    else:
        import df2_colab_trainer as trainer
    trainer.df2_dir()
    from df2_model import DF2Config

    init = trainer.load_or_capture_warm_start(DRAFTER, args.cache_dir, block_size=17)
    try:
        config = DF2Config.from_hf(json.loads((init / "config.json").read_text()))
    except KeyError:
        profile = trainer.load_profile(trainer.profile_name_for(TARGET))
        config = trainer.config_for(profile, init, block_size=17)
    config.sliding_window = NEAR_WINDOW
    embed, head = trainer.load_frozen_embeddings(TARGET, config.vocab_size, config.hidden_size)
    core = trainer.build_drafter(config, init, embed, head).to(device="cuda", dtype=DTYPE)
    core.eval().requires_grad_(False)
    del embed, head
    target, tokenizer = trainer.load_target_model(TARGET, "cuda")
    target.eval().requires_grad_(False)
    capture_args = argparse.Namespace(target_layer=TARGET_LAYER, stride=REFRESH_STRIDE,
                                      near_window=NEAR_WINDOW, device="cuda", t_short=1536, t_long=6144)
    capture = DocumentCapture(trainer, target, tokenizer, TARGET, config, capture_args)
    if (capture.geometry != (N_KV, GROUP, HEAD_DIM, SCALE) or config.hidden_size != HIDDEN
            or capture.metadata["attention"] != "qsa"):
        raise ValueError(f"expected layer-{TARGET_LAYER} QSA and production geometry: {capture.metadata}")
    return capture, core


@torch.no_grad()
def base_blocks(core, record, tokens, lengths):
    device = core.lm_head.device
    ids = tokens.to(device)
    features = record["features"].to(device, DTYPE)
    anchors = lengths.to(device) - 1
    return {
        width: core(features, ids, anchors, width + 1)[:, 1:].contiguous()
        for width in WIDTHS
    }


@torch.no_grad()
def capture_shard(capture, core, tokens, lengths):
    positions = (lengths[:, None] - 1 + torch.arange(16)).flatten()
    record, logits = capture.prefill(tokens, positions)
    top = [top_teacher(part) for part in logits.split(32)]
    ids, lp, tail = (torch.cat(parts).cpu() for parts in zip(*top, strict=True))
    del logits, top
    device = core.lm_head.device
    q, k = record["q"].to(device), record["k"].to(device)
    return {
        "lengths": lengths,
        "base_hidden": {w: h.cpu() for w, h in base_blocks(core, record, tokens, lengths).items()},
        "q_anchor": record["q"][lengths - 1],
        "selected_slots": [slots_at(q, k, t).cpu() for t in lengths.tolist()],
        "k": record["k"], "v": record["v"],
        "teacher_ids": ids.reshape(-1, 16, TOP_K),
        "teacher_logp": lp.reshape(-1, 16, TOP_K),
        "teacher_tail_logp": tail.reshape(-1, 16, 1),
    }


@lru_cache(maxsize=4)
def read_shard(path):
    return torch.load(path, weights_only=True, mmap=True)


def training_store(capture, core, docs, args):
    folder = args.checkpoint_dir / "shards-v2"
    paths = []
    domain_counts = Counter()
    masses = []
    count = 0
    for i, (tokens, sources, digest) in enumerate(docs):
        lengths = anchor_lengths(len(tokens), args.windows_per_doc)
        path = folder / f"{digest}-{len(lengths)}.pt"
        if not path.exists():
            atomic_save(path, capture_shard(capture, core, tokens, lengths))
        shard = read_shard(path)
        paths.append(path)
        count += len(lengths) * 16
        masses.append(shard["teacher_logp"].exp().sum(-1).flatten())
        domain_counts.update(sources)
        if (i + 1) % 10 == 0 or i + 1 == len(docs):
            print(f"[capture] {i + 1}/{len(docs)} documents, {count} teacher tokens", flush=True)
    mass = torch.cat(masses)
    return paths, {"teacher_tokens": count, "top64_mass_mean": float(mass.mean()),
                   "top64_mass_min": float(mass.min()), "top64_fraction_over_0_995": float((mass > 0.995).float().mean()),
                   "train_sources": dict(domain_counts)}


def residual_rows(model, shard, rows, width, near=NEAR_WINDOW):
    """Gather each window from shared K/V. Batch rows with equal far counts."""
    device = model.alpha_gate.device
    buckets = {}
    pieces = {}
    for row in rows:
        slots = shard["selected_slots"][row]
        if len(slots):
            buckets.setdefault(len(slots), []).append(row)
        else:
            pieces[row] = torch.zeros(width, model.hidden, device=device, dtype=DTYPE)
    for indices in buckets.values():
        lengths = [int(shard["lengths"][row]) for row in indices]
        q = shard["q_anchor"][indices, None].to(device, DTYPE)
        nk = torch.stack([shard["k"][t - near:t] for t in lengths]).to(device, DTYPE)
        fk = torch.stack([shard["k"][shard["selected_slots"][row]] for row in indices]).to(device, DTYPE)
        fv = torch.stack([shard["v"][shard["selected_slots"][row]] for row in indices]).to(device, DTYPE)
        pieces.update(zip(indices, model(q, nk, fk, fv, width=width), strict=True))
    return torch.stack([pieces[row] for row in rows])


def step_loss(model, head, shard, rows, base_kl_weight, gate_l2_weight, near):
    # Compute the anchor branch once. The B=8 DF2 backbone has its own output_norm activations.
    delta = residual_rows(model, shard, rows, 16, near)
    parts = []
    for width in WIDTHS:
        hidden = shard["base_hidden"][width][rows].to(head.device)
        ids, lp, tail = (
            shard[key][rows, :width].to(head.device)
            for key in ("teacher_ids", "teacher_logp", "teacher_tail_logp")
        )
        with torch.no_grad():
            base = F.linear(hidden, head).float()
        logits = F.linear(hidden + delta[:, :width], head).float()
        parts.append(teacher_kl(logits, ids, lp, tail).mean() + base_kl_weight * full_kl(base, logits).mean())
    gate_l2 = model.alpha_gate.square().mean() + model.slot_gate.square().mean()
    return torch.stack(parts).mean() + gate_l2_weight * gate_l2


def optimizer_for(model, args):
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, foreach=False)


def fit(model, optimizer, head, get_sample, args, start, end, checkpoint=None, signature=None):
    for step in range(start, end):
        shard, rows, near = get_sample(step)
        optimizer.zero_grad(set_to_none=True)
        loss = step_loss(model, head, shard, rows, args.base_kl_weight, args.gate_l2_weight, near)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if checkpoint and ((step + 1) % args.checkpoint_every == 0 or step + 1 == end):
            save_checkpoint(checkpoint, model, optimizer, step + 1, signature)
        if checkpoint and (step % max(1, args.steps // 10) == 0 or step + 1 == end):
            print(f"[train] {step + 1}/{end} loss={loss.item():.6f}", flush=True)


def save_checkpoint(path, model, optimizer, step, signature):
    atomic_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "step": step, "signature": signature})


def restore_checkpoint(path, model, optimizer, signature):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["signature"] != signature:
        raise ValueError(f"{path}: checkpoint configuration or corpus differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def exact_tree(left, right):
    if isinstance(left, torch.Tensor):
        left, right = left.cpu().contiguous(), right.cpu().contiguous()
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(
            left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(exact_tree(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def resume_smoke(new_model, head, get_sample, smoke_evaluate, args):
    """Compare model bytes, optimizer bytes and ten held-out forwards after a 10+10 resume."""
    with tempfile.TemporaryDirectory(dir=args.checkpoint_dir) as folder:
        reference, interrupted = (Path(folder) / name for name in ("reference.pt", "interrupted.pt"))
        model = new_model()
        opt = optimizer_for(model, args)
        fit(model, opt, head, get_sample, args, 0, SMOKE_TRAIN)
        expected = smoke_evaluate(model)
        save_checkpoint(reference, model, opt, SMOKE_TRAIN, TASK)
        del model, opt

        model = new_model()
        opt = optimizer_for(model, args)
        fit(model, opt, head, get_sample, args, 0, SMOKE_TRAIN // 2)
        save_checkpoint(interrupted, model, opt, SMOKE_TRAIN // 2, TASK)
        del model, opt

        model = new_model()
        opt = optimizer_for(model, args)
        step = restore_checkpoint(interrupted, model, opt, TASK)
        fit(model, opt, head, get_sample, args, step, SMOKE_TRAIN)
        actual = smoke_evaluate(model)
        expected_state = torch.load(reference, weights_only=True, map_location="cpu")
        return (len(actual) == SMOKE_EVAL and all(torch.isfinite(x).all() for x in actual)
                and exact_tree(expected, actual) and exact_tree(expected_state["model"], model.state_dict())
                and exact_tree(expected_state["optimizer"], opt.state_dict()))


def sample_training(paths, args):
    def sample(step):
        g = torch.Generator().manual_seed(args.seed + 104729 * (step + 1))
        shard = read_shard(paths[int(torch.randint(len(paths), (), generator=g))])
        rows = torch.randperm(len(shard["lengths"]), generator=g)[:args.batch_size].tolist()
        return shard, rows, NEAR_WINDOW

    return sample


@torch.no_grad()
def evaluation_record(capture, core, tokens, length):
    """Use matched real context and continuation for the full-vocabulary distillation metric."""
    record, teacher = capture.prefill(tokens, torch.arange(length - 1, length + 15))
    anchor = torch.tensor([length])
    shard = {
        "lengths": anchor,
        "base_hidden": {w: h.cpu() for w, h in base_blocks(core, record, tokens, anchor).items()},
        "q_anchor": record["q"][anchor - 1],
        "selected_slots": [slots_at(record["q"], record["k"], length)],
        "k": record["k"], "v": record["v"],
    }
    return shard, teacher.cpu()


@torch.no_grad()
def compare(model, head, shard, near):
    delta = residual_rows(model, shard, [0], 16, near)
    base_hidden = shard["base_hidden"][16].to(head.device)
    base = F.linear(base_hidden, head).float()
    if not len(shard["selected_slots"][0]):
        return base, base, delta
    return base, F.linear(base_hidden + delta, head).float(), delta


@torch.no_grad()
def selector_picks(core, hidden, anchor_token):
    logits = F.linear(hidden, core.lm_head).float()
    selector = core.model.candidate_selector
    unary, candidates = logits.topk(core.config.selector_top_k, dim=-1)
    hid = selector.hidden_projection(hidden).float()
    previous = anchor_token.to(hidden.device).reshape(1)
    picks = []
    for slot in range(hidden.shape[1]):
        ids = candidates[:, slot]
        pred = selector.predecessor_codebook[previous].float()
        succ = selector.successor_codebook[ids].float()
        scores = unary[:, slot] + torch.einsum("ar,akr->ak", pred * hid[:, slot], succ)
        previous = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        picks.append(previous)
    return torch.cat(picks).cpu()


def rollout(prompt, width, budget, propose, verify, eos=()):
    """Re-anchor both at first rejection and after a fully accepted block."""
    prefix = prompt
    rounds = accepted = proposed = advanced = 0
    while advanced < budget:
        draft = propose(prefix, width)[:budget - advanced]
        teacher = verify(prefix, draft)
        if teacher.shape != (len(draft) + 1,):
            raise ValueError("verifier must return the block predictions and a bonus token")
        same = draft == teacher[:-1]
        misses = (~same).nonzero()
        length = int(misses[0, 0]) if len(misses) else len(draft)
        committed = torch.cat((draft[:length], teacher[length:length + 1]))[:budget - advanced]
        terminal = next((i + 1 for i, t in enumerate(committed.tolist()) if t in eos), 0)
        if terminal:
            committed = committed[:terminal]
        accepted += min(length, len(committed))
        proposed += len(draft)
        rounds += 1
        advanced += len(committed)
        prefix = torch.cat((prefix, committed))
        if terminal:
            break
    return {"accepted": accepted, "proposed": proposed, "rounds": rounds,
            "AL": 1 + accepted / rounds, "rate": accepted / proposed}


@torch.no_grad()
def real_rollouts(model, capture, core, prompt, args):
    cfg = capture.target.generation_config
    eos = cfg.eos_token_id
    eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)

    @lru_cache(maxsize=args.rollout_tokens)
    def state(suffix):
        prefix = torch.cat((prompt, prompt.new_tensor(suffix)))
        length = len(prefix)
        lengths = torch.tensor([length])
        record, _ = capture.prefill(prefix, lengths - 1)
        base = base_blocks(core, record, prefix, lengths)
        slots = slots_at(record["q"], record["k"], length)
        delta = residual_rows(model, {
            "lengths": lengths, "q_anchor": record["q"][-1:],
            "selected_slots": [slots], "k": record["k"], "v": record["v"],
        }, [0], 16)
        return base, delta, bool(len(slots))

    @lru_cache(maxsize=4 * args.rollout_tokens)
    def verify(suffix, proposal):
        prefix = torch.cat((prompt, prompt.new_tensor(suffix)))
        return capture.verify(prefix, prompt.new_tensor(proposal))

    def verify_block(prefix, draft):
        return verify(tuple(prefix[len(prompt):].tolist()), tuple(draft.tolist()))

    results = {}
    for width in WIDTHS:
        for name in ("base", "v2"):
            def propose(prefix, width):
                base, delta, has_far = state(tuple(prefix[len(prompt):].tolist()))
                hidden = base[width]
                if name == "v2" and has_far:
                    hidden = hidden + delta[:, :width]
                return selector_picks(core, hidden, prefix[-1])

            results[width, name] = rollout(prompt, width, args.rollout_tokens, propose, verify_block, eos)
    return results


def mean_metrics(rows):
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


@torch.no_grad()
def evaluate(model, head, examples, rollout_for):
    by_length = {}
    max_delta_l2 = 0.0
    for length, near, shard, teacher_cpu, prompt in examples:
        base, v2, delta = compare(model, head, shard, near)
        teacher = teacher_cpu.to(head.device)
        max_delta_l2 = max(max_delta_l2, float(delta.float().norm(dim=-1).max()))
        row = {"kld_base": float(full_kl(teacher, base).mean()),
               "kld_v2": float(full_kl(teacher, v2).mean()),
               "kld_base_to_v2": float(full_kl(base, v2).mean())}
        for (width, name), stat in rollout_for(model, shard, teacher_cpu, prompt).items():
            row.update({f"AL_B{width}_{name}": stat["AL"], f"rate_B{width}_{name}": stat["rate"]})
        by_length.setdefault(length, []).append(row)
    summaries = {length: mean_metrics(rows) for length, rows in by_length.items()}
    short = summaries[min(summaries)]
    long = mean_metrics([row for length, row in summaries.items() if length != min(summaries)])
    return {"by_length": summaries, "short_kld": short["kld_base_to_v2"],
            "long_al_b8_base": long["AL_B8_base"], "long_al_b8_v2": long["AL_B8_v2"],
            "long_kld_base": long["kld_base"], "long_kld_v2": long["kld_v2"],
            "max_delta_l2": max_delta_l2, "res_out_l2": float(model.res_out.norm()),
            "alpha_gate_abs_max": float(model.alpha_gate.abs().max()), "slot_gate_tanh": model.slot_gate.tanh().tolist()}


def verdict(metrics, smoke_pass):
    if not smoke_pass or metrics["short_kld"] != 0.0:
        return "DROP"
    if (metrics["long_al_b8_v2"] > metrics["long_al_b8_base"]
            and metrics["long_kld_v2"] < metrics["long_kld_base"]):
        return "GO"
    return "HOLD"


def dry_data(args):
    """Small CPU inputs with the full production parameter layout and synthetic teacher logits."""
    g = torch.Generator().manual_seed(args.seed + 321)
    near = 24
    vocab = 96
    head = (torch.randn(vocab, HIDDEN, generator=g) / math.sqrt(HIDDEN)).to(DTYPE)

    def make(lengths, far):
        def sample(*shape):
            return torch.randn(shape, generator=g).to(DTYPE)

        n = len(lengths)
        base = {w: sample(n, w, HIDDEN) for w in WIDTHS}
        slots = [torch.arange(min(far, max(0, t - near))) for t in lengths]
        k, v = (sample(max(lengths), N_KV, HEAD_DIM) for _ in range(2))
        teacher = F.linear(base[16], head).float() + sample(n, 16, vocab).float() * 0.1
        ids, lp, tail = top_teacher(teacher)
        return {
            "lengths": torch.tensor(lengths), "base_hidden": base,
            "q_anchor": sample(n, N_KV * GROUP, HEAD_DIM), "selected_slots": slots,
            "k": k, "v": v, "teacher_ids": ids, "teacher_logp": lp, "teacher_tail_logp": tail,
        }, teacher[0]

    training, _ = make([40, 56, 72, 88], 8)
    examples = []
    for i in range(SMOKE_EVAL):
        length = 20 if i % 2 == 0 else 56
        shard, teacher = make([length], 8)
        examples.append((length, near, shard, teacher, None))

    def sample(step):
        return training, [step % len(training["lengths"])], near

    @torch.no_grad()
    def dry_rollouts(model, shard, teacher, _prompt):
        result = {}
        truth = teacher.argmax(-1)
        for width in WIDTHS:
            base = shard["base_hidden"][width]
            delta = residual_rows(model, shard, [0], width, near)
            for name, hidden in (("base", base), ("v2", base + delta)):
                draft = F.linear(hidden, head)[0].argmax(-1)

                def propose(prefix, _width):
                    return draft.roll(-len(prefix))

                def verify(prefix, draft):
                    return truth[(len(prefix) + torch.arange(len(draft) + 1)) % len(truth)]

                result[width, name] = rollout(torch.empty(0, dtype=torch.long), width, 16, propose, verify)
        return result

    return head, sample, examples, dry_rollouts, {"teacher_tokens": 64}


@torch.no_grad()
def check_dry_invariants(model):
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 1, N_KV * GROUP, HEAD_DIM, generator=g)
    near = torch.randn(1, 8, N_KV, HEAD_DIM, generator=g)
    k, v = (torch.randn(1, 4, N_KV, HEAD_DIM, generator=g) for _ in range(2))
    if torch.count_nonzero(model(q, near, k, v)):
        raise RuntimeError("step-zero residual is nonzero")
    model.alpha_gate.fill_(0.25)
    first = model(q, near, k, v)
    model.slot_gate[3] = 0
    second = model(q, near, k, v)
    model.slot_gate.fill_(0.5)
    model.alpha_gate.zero_()
    bound = math.sqrt(HIDDEN) * math.tanh(0.25) * math.tanh(0.5)
    if (float(first.norm(dim=-1).max()) > bound + 1e-6
            or torch.count_nonzero(second[:, 3]) or not exact_tree(first[:, :3], second[:, :3])
            or not exact_tree(first[:, 4:], second[:, 4:])):
        raise RuntimeError("residual bound or slot independence failed")


def export_bundle(folder, archive, model, receipt):
    folder.mkdir(parents=True, exist_ok=True)
    artifact = folder / "bifocal_drafter_v2.gguf"
    export_gguf(artifact, model)
    receipt["gguf_sha256"] = v1._sha(artifact)
    manifest = folder / "receipt.json"
    dump_json(manifest, receipt)
    sums = folder / "SHA256SUMS"
    files = (artifact, manifest, sums)
    sums.write_text("".join(f"{v1._sha(p)}  {p.name}\n" for p in files[:-1]))
    if archive.resolve() in {p.resolve() for p in files}:
        raise ValueError("--out-tar must be separate from the individual exports")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.name)


def run(args):
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "real":
        capture, core = load_real(args)
        train_docs, heldout = corpus(capture.tokenizer, args.num_train_docs, args.num_eval_docs, args.seed)
        paths, stats = training_store(capture, core, train_docs, args)
        get_sample = sample_training(paths, args)
        examples = []
        for tokens, _, _ in heldout:
            length = len(tokens) - 16
            shard, teacher = evaluation_record(capture, core, tokens, length)
            examples.append((length, NEAR_WINDOW, shard, teacher, tokens[:length]))
        head = core.lm_head
        stats.update({
            "target_model": TARGET, "drafter_model": DRAFTER,
            "train_doc_sha256": [doc[2] for doc in train_docs],
            "eval_doc_sha256": [doc[2] for doc in heldout],
            "heldout_sources": dict(Counter(src for _, sources, _ in heldout for src in sources)),
        })

        def rollout_for(model, _shard, _teacher, prompt):
            return real_rollouts(model, capture, core, prompt, args)
    else:
        head, get_sample, examples, rollout_for, stats = dry_data(args)

    def new_model():
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            model = BifocalAnchorResidualV2()
        return model.to(head.device)

    @torch.no_grad()
    def smoke_evaluate(model):
        outputs = []
        for i in range(SMOKE_EVAL):
            _, near, shard, teacher, _ = examples[i % len(examples)]
            base, v2, delta = compare(model, head, shard, near)
            metrics = torch.stack((full_kl(teacher.to(head.device), v2).mean(), full_kl(base, v2).mean()))
            outputs.append(torch.cat((v2.cpu().flatten(), delta.float().cpu().flatten(), metrics.cpu())))
        return outputs

    model = new_model()
    if args.mode == "dry-run":
        check_dry_invariants(model)
    with torch.no_grad():
        for _, near, shard, _, _ in examples:
            base, v2, delta = compare(model, head, shard, near)
            if not exact_tree(base, v2) or torch.count_nonzero(delta):
                raise RuntimeError("step-zero logits differ from the frozen baseline")
    smoke_pass = resume_smoke(new_model, head, get_sample, smoke_evaluate, args)
    receipt = {"task": TASK, "mode": args.mode, "seed": args.seed, "requested_steps": args.steps,
               "step0_identity": True, "smoke_pass": smoke_pass, "smoke_train": SMOKE_TRAIN,
               "smoke_eval": SMOKE_EVAL, "base_kl_weight": args.base_kl_weight,
               "gate_l2_weight": args.gate_l2_weight, **stats}
    if not smoke_pass:
        receipt.update(verdict="DROP", steps=0, failure="20/10 resume smoke")
        export_bundle(args.out_dir, args.out_tar, model, receipt)
        raise RuntimeError("20/10 resume smoke failed")
    print("[smoke] 20 train / 10 held-out checks passed bit-exact resume", flush=True)

    opt = optimizer_for(model, args)
    checkpoint = args.checkpoint_dir / "ckpt-v2.pt"
    signature = {key: getattr(args, key) for key in ("mode", "seed", "batch_size", "lr", "base_kl_weight",
                                                     "gate_l2_weight", "windows_per_doc")}
    signature.update(task=TASK, train_docs=stats.get("train_doc_sha256"))
    start = restore_checkpoint(checkpoint, model, opt, signature) if checkpoint.exists() else 0
    if not 0 <= start <= args.steps:
        raise ValueError("checkpoint step exceeds the requested training length")
    fit(model, opt, head, get_sample, args, start, args.steps, checkpoint, signature)
    del opt
    with torch.no_grad():
        for tensor in (model.k_adapter, model.res_out):
            tensor.copy_(tensor.to(DTYPE))
    metrics = evaluate(model, head, examples, rollout_for)
    receipt.update(steps=args.steps, start_step=start, metrics=metrics,
                   verdict=verdict(metrics, smoke_pass) if args.mode == "real" else "HOLD",
                   acceptance={"AL": "1 + accepted / rounds", "rate": "accepted / proposed"})
    export_bundle(args.out_dir, args.out_tar, model, receipt)
    print(f"[export] {args.out_tar} verdict={receipt['verdict']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "real"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dump-sanity-parity", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--num-train-docs", type=int, default=160)
    parser.add_argument("--windows-per-doc", type=int, default=48)
    parser.add_argument("--num-eval-docs", type=int, default=3, help="held-out docs per evaluation context length")
    parser.add_argument("--rollout-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-kl-weight", type=float, default=0.05)
    parser.add_argument("--gate-l2-weight", type=float, default=1e-4)
    parser.add_argument("--resume-smoke", action="store_true", help="explicitly request the mandatory 20/10 check")
    parser.add_argument("--checkpoint-dir", type=Path, help="directory on local storage or mounted Drive")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/bifocal-df2-v2")
    parser.add_argument("--out-dir", type=Path, default=Path("bifocal_v2_out"))
    parser.add_argument("--out-tar", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "real" and args.dry_run:
        parser.error("--mode real and --dry-run are mutually exclusive")
    if args.mode is None and not args.dry_run and args.dump_sanity_parity:
        dump_sanity_parity(args.dump_sanity_parity)
        print(f"[parity] {args.dump_sanity_parity}")
        return 0
    args.mode = args.mode or "dry-run"
    args.steps = args.steps if args.steps is not None else (5000 if args.mode == "real" else 40)
    args.checkpoint_dir = args.checkpoint_dir or args.out_dir / "checkpoints"
    args.out_tar = args.out_tar or args.out_dir / "bifocal_drafter_v2.tar.gz"
    if min(args.steps, args.num_train_docs, args.windows_per_doc, args.num_eval_docs, args.rollout_tokens,
           args.batch_size, args.checkpoint_every) <= 0 or args.lr <= 0:
        parser.error("step, document, window, rollout and batch counts and learning rate must be positive")
    if min(args.base_kl_weight, args.gate_l2_weight) < 0:
        parser.error("regularization weights must be nonnegative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(args)
    if args.dump_sanity_parity:
        dump_sanity_parity(args.dump_sanity_parity)
        print(f"[parity] {args.dump_sanity_parity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
