# %% [markdown]
# # COLAB-PHOTON-KV-COMPRESSOR-27B-1
# Learn a rank-22 residual over Lux-style pooled KV chunks on the 16 full-attention layers of a frozen
# Qwen3.8-27B. Recurrent GDN layers are never touched.
# Default is a <= 2 G4-h pipeline smoke; the full run is HELD for Qwen4-27B (no-throwaway rule). Colab NVIDIA only.

# %%
import argparse
import hashlib
import inspect
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_selector_fit as sf  # noqa: E402  (safetensors writer and torch blob helpers)

MANIFEST = HERE / "manifests" / "colab_photon_kv_compressor_27b.manifest.json"
FULL_ATTN_LAYERS = tuple(range(3, 64, 4))
RESIDUAL_RANK = 22
CONTEXTS = (32768, 65536)
SMOKE_CEILING_G4H = 2.0
EOS_STOP_IDS = [248046, 248044]


# %%
def mode_budget_g4h(manifest: dict, mode: str, allow_legacy_27b_full: bool = False) -> float:
    """G4-h ceiling for the mode; a full run on anything but Qwen4-27B fails closed without the override."""
    if mode == "smoke":
        ceiling = manifest.get("smoke_ceiling_g4h")
        if type(ceiling) not in (int, float) or not 0 < ceiling <= SMOKE_CEILING_G4H:
            raise cc.GateError(f"smoke ceiling must be in (0, {SMOKE_CEILING_G4H}] G4-h, got {ceiling!r}")
        return ceiling
    if mode != "full":
        raise cc.GateError(f"unknown mode {mode!r}")
    model = manifest["target"]["model_id"]
    if "qwen4-27b" not in model.lower() and not allow_legacy_27b_full:
        raise cc.GateError(f"full run on {model} refused: {manifest['full_hold_reason']}; "
                           "pass --allow-legacy-27b to override")
    return manifest["budget_g4h"]["ceiling_g4h"]


# %%
def verify_full_attn_layer_scope(layers) -> tuple[int, ...]:
    """Exactly the 16 full-attention layers; anything recurrent, missing or repeated fails closed."""
    got = list(layers)
    foreign = [x for x in got if type(x) is not int or x not in FULL_ATTN_LAYERS]
    if foreign:
        raise cc.GateError(f"non-full-attention (recurrent) layers must stay untouched: {foreign}")
    if len(got) != len(FULL_ATTN_LAYERS) or len(set(got)) != len(got):
        raise cc.GateError(f"need all {len(FULL_ATTN_LAYERS)} full-attention layers once, got {got}")
    return tuple(sorted(got))


def lexical_scores(pieces: list[str]) -> list[float]:
    """The S2 screen's lexical landmark score (digits, identifiers, rare-in-prompt)."""
    count, out = Counter(pieces), []
    for piece in pieces:
        w, s = piece.strip(), 0.0
        if any(c.isdigit() for c in w):
            s = 3.0
        elif "_" in w or re.search(r"[a-z][A-Z]", w) or (w.isupper() and len(w) > 2):
            s = 2.0
        if re.search(r"\w", w):
            s += 1.0 / count[piece]
        out.append(s)
    return out


def chunk_members(positions: list[int], chunk_size: int, start: int) -> list[list[int]]:
    """Row indices grouped by fixed position windows [start + i*chunk, start + (i+1)*chunk)."""
    groups: dict[int, list[int]] = {}
    for row, pos in enumerate(positions):
        groups.setdefault((pos - start) // chunk_size, []).append(row)
    return [groups[g] for g in sorted(groups)]


# %%
def pool_kv_chunks(k, v, chunk_size: int = 10, use_rope_center_align: bool = False, positions=None,
                   start=None, n_rot: int = 64, freq_base: float = 1e7):
    """Mean-pool K and V rows [..., T, D] per chunk (numpy or torch).

    Returns (k_pooled, v_pooled, bias, last_pos): bias = log(members) is the per-cell attention bias and
    last_pos is the causal position of each pooled cell. RoPE centre alignment is off unless asked for.
    """
    if type(k).__module__.startswith("torch"):
        import torch as xp
        asarray = k.new_tensor
    else:
        import numpy as xp
        asarray = lambda x: xp.asarray(x, dtype=k.dtype)  # noqa: E731
    positions = list(range(k.shape[-2])) if positions is None else [int(p) for p in positions]
    if chunk_size < 1 or not positions or len(positions) != k.shape[-2] or k.shape != v.shape:
        raise cc.GateError("pool_kv_chunks: bad chunk size, positions or K/V shape")
    groups = chunk_members(positions, chunk_size, positions[0] if start is None else start)
    keys, values = [], []
    for rows in groups:
        kk = k[..., rows, :]
        if use_rope_center_align:   # IMRoPE text positions: pairs (i, i + n_rot/2)
            half = n_rot // 2
            if k.shape[-1] < n_rot:
                raise cc.GateError("head_dim smaller than n_rot")
            centre = sum(positions[r] for r in rows) / len(rows)
            angle = asarray([[(centre - positions[r]) * freq_base ** (-i / half) for i in range(half)]
                             for r in rows])
            c, s = xp.cos(angle), xp.sin(angle)
            a, b = kk[..., :half], kk[..., half:n_rot]
            parts = [a * c - b * s, a * s + b * c, kk[..., n_rot:]]
            kk = xp.concatenate(parts, -1)   # torch.concatenate aliases torch.cat
        keys.append(kk.mean(-2))
        values.append(v[..., rows, :].mean(-2))
    return (xp.stack(keys, -2), xp.stack(values, -2), asarray([math.log(len(r)) for r in groups]),
            [positions[r[-1]] for r in groups])


def split_context(lexical, key_norm, sink: int, local: int, frac: float) -> tuple[list[int], list[int]]:
    """(exact rows, pooled rows). Exact = sink + top landmarks of the middle + local window."""
    total = len(lexical)
    middle = list(range(sink, total - local))
    if not middle or len(key_norm) != total:
        raise cc.GateError(f"context of {total} tokens has no middle for sink={sink} local={local}")
    mean = sum(key_norm[i] for i in middle) / len(middle)
    std = math.sqrt(sum((key_norm[i] - mean) ** 2 for i in middle) / len(middle))
    score = {i: lexical[i] + (key_norm[i] - mean) / (std + 1e-9) for i in middle}
    marks = set(sorted(middle, key=lambda i: -score[i])[:round(frac * len(middle))])
    exact = [*range(sink), *sorted(marks), *range(total - local, total)]
    return exact, [i for i in middle if i not in marks]


# %%
def PhotonKVCompressor(head_dim: int = 256, rank: int = RESIDUAL_RANK, chunk_size: int = 10,
                       layers=FULL_ATTN_LAYERS, use_rope_center_align: bool = False, n_rot: int = 64,
                       freq_base: float = 1e7, seed: int = 0):
    """Build the lazy torch module: Lux pooled summary + a rank-r residual per full-attention layer.

    The residual is a low-rank concat-and-project over the chunk's slots. The up-projection starts at
    zero, so an untrained compressor equals plain pooling. No trunk weights are held.
    """
    import torch
    layers = verify_full_attn_layer_scope(layers)

    class _Compressor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.weights = torch.nn.ParameterDict()
            for il in layers:
                for kv in "kv":
                    self.weights[f"{il}_{kv}_down"] = torch.nn.Parameter(
                        torch.randn(rank, head_dim, generator=g) / math.sqrt(head_dim))
                    self.weights[f"{il}_{kv}_slot"] = torch.nn.Parameter(
                        torch.full((chunk_size, rank), 1.0 / chunk_size))
                    self.weights[f"{il}_{kv}_up"] = torch.nn.Parameter(torch.zeros(head_dim, rank))

        def forward(self, layer: int, k, v, positions, start: int):
            if layer not in layers:
                raise cc.GateError(f"layer {layer} is not a full-attention layer")
            kp, vp, bias, last = pool_kv_chunks(k, v, chunk_size, use_rope_center_align, positions, start,
                                                n_rot, freq_base)
            groups = chunk_members(positions, chunk_size, start)
            index = torch.zeros(len(groups), chunk_size, dtype=torch.long)
            mask = torch.zeros(len(groups), chunk_size)
            for c, rows in enumerate(groups):
                for r in rows:
                    slot = (positions[r] - start) % chunk_size
                    index[c, slot], mask[c, slot] = r, 1.0
            index, mask = index.to(k.device), mask.to(k.device)
            out = []
            for kv, raw, pooled in (("k", k, kp), ("v", v, vp)):
                down, slot, up = (self.weights[f"{layer}_{kv}_{n}"] for n in ("down", "slot", "up"))
                z = raw[..., index, :] @ down.T                       # [..., chunks, chunk, rank]
                z = (z * slot * mask[..., None]).sum(-2)
                out.append(pooled + z @ up.T)
            return out[0], out[1], bias, last

    return _Compressor()


def attend(q, k, v, bias, entry_pos, query_pos):
    """Causal attention of q [KV, G, NQ, D] over cells k/v [KV, N, D] with a per-cell bias [N]."""
    import torch
    z = torch.einsum("hgqd,hnd->hgqn", q, k) / math.sqrt(q.shape[-1]) + bias
    z = z.masked_fill(entry_pos[None, :] > query_pos[:, None], float("-inf"))
    return torch.einsum("hgqn,hnd->hgqd", z.softmax(-1), v)


def compressed_attention(model, layer: int, q, k, v, lexical, cfg: dict, *,
                         control_rung="C3", constant_bias=None):
    """(compressed output, full output, entry count) for one layer; q [heads, NQ, D], k/v [KV, T, D]."""
    import torch
    kv_heads, total, dim = k.shape
    if q.shape[0] % kv_heads or q.shape[1] > cfg["local"] or len(lexical) != total:
        raise cc.GateError("capture shapes disagree (heads, query count or lexical length)")
    q = q.reshape(kv_heads, q.shape[0] // kv_heads, q.shape[1], dim)
    exact, pooled = split_context(lexical, k.norm(dim=-1).mean(0).tolist(), cfg["sink"], cfg["local"],
                                  cfg["landmark_frac_of_middle"])
    if control_rung not in ("C0", "C1", "C2", "C3"):
        raise cc.GateError("unknown CalKV rung")
    if control_rung == "C3":
        kp, vp, bias, last = model(layer, k[:, pooled], v[:, pooled], pooled, cfg["sink"])
    else:
        kp, vp, bias, last = pool_kv_chunks(
            k[:, pooled], v[:, pooled], cfg["chunk_ratio"],
            use_rope_center_align=cfg.get("use_rope_center_align", False),
            positions=pooled, start=cfg["sink"], n_rot=cfg.get("n_rot", 64),
            freq_base=cfg.get("freq_base", 1e7))
    if control_rung == "C0":
        bias = torch.zeros_like(bias)
    keys, values = torch.cat([k[:, exact], kp], 1), torch.cat([v[:, exact], vp], 1)
    cell_bias = torch.cat([bias.new_zeros(len(exact)), bias])
    if control_rung == "C2":
        if constant_bias is None or constant_bias.shape != (kv_heads,):
            raise cc.GateError("C2 requires one calibrated scalar per KV head and layer")
        merged = torch.cat([bias.new_zeros(len(exact)), (bias > 0).to(bias.dtype)])
        cell_bias = cell_bias + constant_bias[:, None, None, None] * merged
    pos = torch.tensor(exact + last, device=k.device)
    query_pos = torch.arange(total - q.shape[2], total, device=k.device)
    with torch.no_grad():
        full = attend(q, k, v, k.new_zeros(total), torch.arange(total, device=k.device), query_pos)
    return attend(q, keys, values, cell_bias, pos, query_pos), full, len(exact) + len(last)


# %%
def logit_distillation_loss(student, teacher, temperature=1.0):
    """Full-vocabulary teacher-to-student KL with temperature-squared scaling."""
    import torch.nn.functional as F
    if not math.isfinite(temperature) or temperature <= 0 or student.shape != teacher.shape:
        raise cc.GateError("invalid distillation temperature or logits shape")
    return F.kl_div(F.log_softmax(student.float() / temperature, -1),
                    F.log_softmax(teacher.detach().float() / temperature, -1),
                    reduction="none", log_target=True).sum(-1).mean() * temperature**2


class PhotonTrainer:
    """cc.run_session adapter. One step = one (capture, layer) pair.

    A capture is a dict (or a torch.save file of one): q/k/v = {layer: tensor} from the frozen trunk
    (post-RoPE; q [24, NQ, 256] for the last NQ positions, k/v [4, T, 256]) and lexical [T].
    """

    def __init__(self, captures: list, manifest: dict, use_rope_center_align: bool = False, device: str = "cpu",
                 objective: str = "mse", temperature: float = 1.0, alpha: float = 1.0,
                 replay_logits=None, replay_id: str | None = None):
        import torch
        if not captures:
            raise cc.GateError("no captures")
        if (objective not in ("mse", "logit_distill", "hybrid") or not math.isfinite(temperature)
                or temperature <= 0 or not math.isfinite(alpha) or alpha < 0):
            raise cc.GateError("invalid objective, temperature or alpha")
        if objective != "mse" and (not callable(replay_logits) or not replay_id):
            raise cc.GateError("distillation requires a frozen-trunk replay provider and stable replay_id")
        self.objective = {"mode": objective, "temperature": temperature, "alpha": alpha, "replay_id": replay_id}
        self.replay_logits, self.metrics = replay_logits, {}
        self.layers = verify_full_attn_layer_scope(manifest["layers"])
        geo = manifest["geometry"]
        self.cfg = dict(manifest["compressor"], use_rope_center_align=use_rope_center_align,
                        n_rot=geo["n_rot"], freq_base=geo["freq_base"])
        self.kv_heads = geo["n_head_kv"]
        self.captures, self.device = captures, device
        self.model = PhotonKVCompressor(geo["head_dim"], self.cfg["residual_rank"], self.cfg["chunk_ratio"],
                                        self.layers, use_rope_center_align, geo["n_rot"], geo["freq_base"],
                                        self.cfg["seed"]).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"],
                                     weight_decay=self.cfg["weight_decay"])
        split = {k: self.cfg[k] for k in ("chunk_ratio", "sink", "local", "landmark_frac_of_middle", "seed")}
        split["captures"] = [self._digest(c) for c in captures]
        self.split_hash = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        self.data_cursor, self.layer_cursor, self.epoch, self.loaded = 0, 0, 0, (None, None)
        self.order = self._permutation(0)

    def _digest(self, capture) -> str:
        if not isinstance(capture, dict):
            return cc.sha256_file(Path(capture))
        h = hashlib.sha256()
        for key in ("q", "k", "v"):
            for il in self.layers:
                h.update(f"{key}{il}{tuple(capture[key][il].shape)}".encode())
                h.update(sf._tensor_bytes(capture[key][il]))
        h.update(sf._tensor_bytes(capture["lexical"]))
        return h.hexdigest()

    def _permutation(self, epoch: int) -> list[int]:
        import torch
        g = torch.Generator().manual_seed(self.cfg["seed"] + epoch)
        return torch.randperm(len(self.captures), generator=g).tolist()

    def _capture(self, i: int) -> dict:
        if self.loaded[0] != i:
            import torch
            c = self.captures[i]
            c = c if isinstance(c, dict) else torch.load(c, map_location="cpu", weights_only=True)
            for key in ("q", "k", "v"):
                verify_full_attn_layer_scope(c[key])
            self.loaded = (i, c)
        return self.loaded[1]

    def train_step(self):
        c, layer = self._capture(self.order[self.data_cursor]), self.layers[self.layer_cursor]
        q, k, v = (c[key][layer].to(self.device).float() for key in ("q", "k", "v"))
        got, full, _ = compressed_attention(self.model, layer, q, k, v, c["lexical"].tolist(), self.cfg)
        mse = ((got - full).square().sum(-1) / full.square().sum(-1).clamp(min=1e-12)).mean()
        kl = None
        if self.objective["mode"] != "mse":
            # Replay the frozen trunk downstream of this attention; teacher is full-KV logits.
            student, teacher = self.replay_logits(c, layer, got)
            if not student.requires_grad:
                raise cc.GateError("student replay must retain gradients to the compressor")
            kl = logit_distillation_loss(student, teacher, self.objective["temperature"])
        loss = mse if kl is None else self.objective["alpha"] * kl
        if kl is not None and self.objective["mode"] == "hybrid":
            loss = mse + loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        epoch = self.epoch
        self.layer_cursor += 1
        if self.layer_cursor == len(self.layers):
            self.layer_cursor, self.data_cursor = 0, self.data_cursor + 1
            if self.data_cursor == len(self.captures):
                self.data_cursor, self.epoch = 0, self.epoch + 1
                self.order = self._permutation(self.epoch)
        self.metrics = {"loss": loss.item(), "mse": mse.item(), "logit_kl": None if kl is None else kl.item()}
        return {"epoch": epoch, **self.metrics, "val_kl": None}

    def state_blobs(self):
        weights = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        cursor = {"data_cursor": self.data_cursor, "epoch": self.epoch, "order": self.order, "metrics": self.metrics}
        return {"model": sf._torch_blob(weights), "optimizer": sf._torch_blob(self.opt.state_dict()),
                "scheduler": b"-", "scaler": b"-", "data_cursor": json.dumps(cursor).encode(),
                "layer_cursor": str(self.layer_cursor).encode(), "chunk_split_hash": self.split_hash.encode()}

    def load_blobs(self, blobs):
        if blobs.get("chunk_split_hash") != self.split_hash.encode() or "layer_cursor" not in blobs:
            raise cc.GateError("checkpoint layer_cursor / chunk_split_hash missing or different")
        self.model.load_state_dict(sf._torch_unblob(blobs["model"]))
        self.opt.load_state_dict(sf._torch_unblob(blobs["optimizer"]))
        self.layer_cursor = int(blobs["layer_cursor"])
        for k, x in json.loads(blobs["data_cursor"]).items():
            setattr(self, k, x)


# %%
def actual_byte_accounting(manifest: dict, tensors: dict, *, n_kv: int = 32768,
                           kv_elem_bytes: float = 1.0625, scratch_bytes_per_layer: int = 0) -> dict:
    """Actual physical byte accounting: compressed KV + projection maps + per-block scales + scratch."""
    geo = manifest["geometry"]
    cmp_cfg = manifest["compressor"]
    n_layers = len(verify_full_attn_layer_scope(manifest["layers"]))
    n_kv_heads, head_dim = int(geo["n_head_kv"]), int(geo["head_dim"])
    sink, local = int(cmp_cfg["sink"]), int(cmp_cfg["local"])
    mid = max(0, n_kv - sink - local)
    n_eff = sink + local + math.ceil(mid / max(1, int(cmp_cfg["chunk_ratio"])))
    kv_bytes = int(round(n_layers * 2 * n_kv_heads * n_eff * head_dim * kv_elem_bytes))
    map_bytes = sum(len(raw) for _, raw in tensors.values())
    scale_bytes = n_layers * n_kv_heads * n_eff * 4  # F32 per-cell log-member bias / scale
    scratch_bytes = n_layers * max(0, int(scratch_bytes_per_layer))
    total = kv_bytes + map_bytes + scale_bytes + scratch_bytes
    full_kv = int(round(n_layers * 2 * n_kv_heads * n_kv * head_dim * kv_elem_bytes))
    return {"n_kv": n_kv, "n_eff": n_eff, "kv_bytes": kv_bytes, "map_bytes": map_bytes,
            "scale_bytes": scale_bytes, "scratch_bytes": scratch_bytes, "total_bytes": total,
            "full_kv_bytes": full_kv, "effective_ratio": full_kv / max(1, total)}


def export_compressor(out: Path, tensors: dict, manifest: dict, use_rope_center_align: bool = False) -> Path:
    """tensors: {name: (shape, F32 bytes)}. Writes weights, layout, SHA256SUMS and the receipt template."""
    layout = {"package": manifest["id"], "layers": list(verify_full_attn_layer_scope(manifest["layers"])),
              "recurrent_layers_untouched": True, "geometry": manifest["geometry"],
              "residual_rank": manifest["compressor"]["residual_rank"],
              "chunk_ratio": manifest["compressor"]["chunk_ratio"],
              "use_rope_center_align": use_rope_center_align,
              "split": {k: manifest["compressor"][k] for k in ("sink", "local", "landmark_frac_of_middle")},
              "cell": "mean(chunk) + up @ sum_slot(slot_w[s] * (down @ x[s])); bias=log(members); pos=last member",
              "post_prefill_per_cell_bias_ref": manifest["export"]["post_prefill_per_cell_bias_ref"],
              "actual_byte_accounting_32k": actual_byte_accounting(manifest, tensors, n_kv=32768),
              "calkv": calkv_summary(),
              "tensors": {n: list(shape) for n, (shape, _) in sorted(tensors.items())}}
    weights, layout_name = manifest["export"]["files"]
    files = {weights: sf.safetensors_bytes(tensors),
             layout_name: json.dumps(layout, indent=1, sort_keys=True).encode()}
    digests = {}
    for name, data in files.items():
        cc.write_atomic(out / name, data)
        digests[name] = hashlib.sha256(data).hexdigest()
        if cc.sha256_file(out / name) != digests[name]:
            raise cc.GateError(f"readback mismatch: {name}")
    cc.write_atomic(out / "SHA256SUMS", "".join(f"{d}  {n}\n" for n, d in digests.items()).encode())
    lv = manifest["local_validation"]
    receipt = {"package": manifest["id"], "sha256": digests, "calkv": calkv_summary(),
               "checklist": [{"check": c, "result": None} for c in lv["checklist"]],
               "receipts": [{f: None for f in lv["receipt_fields"]} | {"device": d, "context": n}
                            for d in lv["devices"] for n in lv["contexts"]]}
    path = out / "photon_kv.validation.json"
    cc.write_atomic(path, json.dumps(receipt, indent=1).encode())
    return path


def train_photon_compressor_with_checkpoints(
        captures: list, root: Path, manifest: dict, total_steps: int | None = None, device: str = "cpu",
        use_rope_center_align: bool = False, session_age_s: float = 0.0, mode: str = "smoke",
        allow_legacy_27b_full: bool = False, calkv_receipt: dict | None = None,
        objective: str = "mse", temperature: float = 1.0, alpha: float = 1.0,
        replay_logits=None, replay_id: str | None = None) -> dict:
    """Fit with Drive checkpoint/resume; export once the fit is COMPLETE."""
    budget = mode_budget_g4h(manifest, mode, allow_legacy_27b_full)
    if mode == "full":
        ladder = (calkv_receipt or {}).get("calkv", {})
        if evaluate_calkv_summary_gate(ladder)["decision"] != "GO":
            raise cc.GateError("full training requires a held-out C3 > C2 smoke receipt")
    if total_steps is None:
        total_steps = manifest["smoke_steps"] if mode == "smoke" else manifest["compressor"]["total_steps"]
    if mode == "smoke" and (manifest["smoke_steps"] != 20 or total_steps > 20):
        raise cc.GateError("smoke exceeds the 20-step ceiling")
    trainer = PhotonTrainer(captures, manifest, use_rope_center_align, device, objective, temperature, alpha,
                            replay_logits, replay_id)
    step = trainer.train_step

    def heartbeat_step():
        result = step()
        print("[heartbeat] training step complete", flush=True)
        return result

    trainer.train_step = heartbeat_step
    binding = {"target": manifest["target"]["model_id"], "chunk_split_hash": trainer.split_hash,
               "layers": list(trainer.layers), "geometry": manifest["geometry"],
               "config": {k: manifest["compressor"][k] for k in ("residual_rank", "lr", "weight_decay")},
               "use_rope_center_align": use_rope_center_align}
    if objective != "mse":
        binding["objective"] = trainer.objective
    status = cc.run_session(trainer, cc.CheckpointStore(root / "ckpt", binding),
                            total_steps, budget, session_age_s=session_age_s)
    export = None
    if status == "COMPLETE":
        tensors = {}
        for key, t in trainer.model.state_dict().items():
            il, kv, part = key.removeprefix("weights.").split("_")
            tensors[f"blk.{il}.kv_compressor.{kv}_{part}.weight"] = (list(t.shape), sf._tensor_bytes(t.float()))
        export = export_compressor(root / "export", tensors, manifest, use_rope_center_align)
    return {"status": status, "export": export, "trainer": trainer, "binding": binding}


# %%
def calkv_module():
    """Upload inf59_calkv_control_eval.py beside this script in a standalone Colab package."""
    import importlib
    sys.path.insert(0, str(HERE.parent / "benchmark"))
    return importlib.import_module("inf59_calkv_control_eval")


def evaluate_calkv_summary_gate(summary):
    """Recompute measurements and preserve the predeclared smoke margin/CI settings."""
    if not isinstance(summary, dict) or not isinstance(summary.get("gate"), dict):
        return {"decision": "INVALID_MISSING_RUNG", "reason": "missing CalKV summary"}
    stored = summary["gate"]
    if stored.get("decision") != "GO":
        return {"decision": "STOP_C2_NOT_BEATEN", "reason": "smoke gate did not pass"}
    options = {k: stored[k] for k in ("margin", "confidence", "bootstrap_samples", "seed") if k in stored}
    return calkv_module().evaluate_calkv_ladder_gate(summary.get("rungs", {}), **options)


def calkv_summary():
    """Dry-run/export schema. Missing frozen-logit replay can never authorize spend."""
    return {"rungs": {name: None for name in ("C0", "C1", "C2", "C3")},
            "gate": {"decision": "INVALID_MISSING_RUNG", "reason": "held-out full-vocab replay required"},
            "required": True, "full_training_spend_approved": False,
            "constant_control_note": "~94% gain retention is a paper observation, not a local guarantee",
            "metrics": ["full_kld", "key_kld", "non_key_kld", "per_token_kld"],
            "selection": {"threshold": 0.1, "top_p": None, "direction": "KL(full||short)"}}


def evaluate_calkv_harness(trainer, calibration, heldout, replay_logits, *,
                           calibration_steps=100, threshold=0.1, top_p=None, margin=0.0,
                           deadline=None):
    """Joint full-vocab C2 KL calibration and disjoint, matched C0/C1/C2/C3 replay.

    Notebook callers supply records {id, full_logits, short_window_logits} and a
    differentiable frozen-trunk replay_logits(record, attention_fn). attention_fn
    accepts (layer, q, k, v, lexical) and returns compressed attention output.
    Replay must use identical full-vocabulary/causal token positions for every
    arm, disable dropout, freeze trunk weights, and preserve autograd to C2.
    This callback is required because Q/K/V captures alone cannot recover model
    output logits. CLI smoke without it records INVALID, never synthetic GO.
    Calibration/evaluation wall time is included in the smoke budget below.
    """
    import torch
    ev = calkv_module()
    cal_ids, test_ids = [r["id"] for r in calibration], [r["id"] for r in heldout]
    if (not cal_ids or not test_ids or len(set(cal_ids)) != len(cal_ids)
            or len(set(test_ids)) != len(test_ids) or set(cal_ids) & set(test_ids)):
        raise cc.GateError("disjoint nonempty calibration and held-out request IDs required")
    layers = trainer.layers

    def replay(record, rung, constants=None):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("CalKV evaluation reached smoke/session ceiling")
        def attention(layer, q, k, v, lexical):
            return compressed_attention(
                trainer.model, layer, q, k, v, lexical, trainer.cfg, control_rung=rung,
                constant_bias=None if constants is None else constants[layers.index(layer)])[0]
        logits = replay_logits(record, attention)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("CalKV replay reached smoke/session ceiling")
        return logits

    def loss(constants):
        return torch.cat([ev.token_kld(r["full_logits"], replay(r, "C2", constants)).flatten()
                          for r in calibration]).mean()

    constants = ev.calibrate_constant_bias(loss, (len(layers), trainer.kv_heads),
                                           steps=calibration_steps, device=trainer.device)
    logits = {name: [] for name in ev.RUNGS}
    full, short, ids, units = [], [], [], []
    with torch.no_grad():
        for r in heldout:
            teacher = r["full_logits"]
            full.append(teacher.reshape(-1, teacher.shape[-1]))
            short.append(r["short_window_logits"].reshape_as(full[-1]))
            ids.extend(f"{r['id']}:{i}" for i in range(len(full[-1])))
            units.extend([r["id"]] * len(full[-1]))
            for name in ev.RUNGS:
                logits[name].append(replay(r, name, constants).reshape_as(full[-1]))
    summary = ev.evaluate_logits_ladder(
        torch.cat(full), torch.cat(short), {n: torch.cat(v) for n, v in logits.items()},
        threshold=threshold, top_p=top_p, token_ids=ids, unit_ids=units, margin=margin)
    summary.update({"constant_bias": constants.cpu().tolist(), "calibration_ids": cal_ids,
                    "heldout_ids": test_ids, "required": True,
                    "full_training_spend_approved": False})  # local hardware gate still required
    return summary


# %%
def run_smoke(captures: list, root: Path, manifest: dict, *, calkv_evaluation=None, **kwargs) -> dict:
    """Stop at step 10, reload from Drive with a fresh trainer, finish step 20, record the burn."""
    start = time.monotonic()
    prior_receipt = root / "smoke_receipt.json"
    prior_eval_hours = (json.loads(prior_receipt.read_text()).get("calkv_eval_gpu_hours", 0.)
                        if prior_receipt.exists() else 0.)
    for steps in (manifest["smoke_interrupt_at"], manifest["smoke_steps"]):
        result = train_photon_compressor_with_checkpoints(captures, root, manifest, total_steps=steps,
                                                          mode="smoke", **kwargs)
        if result["status"] != "COMPLETE":
            break
    progress, _ = cc.CheckpointStore(root / "ckpt", result["binding"]).load()
    receipt = {"package": manifest["id"], "mode": "smoke", "status": result["status"],
               "step": progress["step"], "interrupt_at": manifest["smoke_interrupt_at"],
               "gpu_hours": progress["gpu_hours"] + prior_eval_hours, "wall_s": time.monotonic() - start,
               "ceiling_g4h": mode_budget_g4h(manifest, "smoke"),
               "compute_units_burned": None, "cpp_cache_rewrite_plumbing": None}   # operator fills
    eval_start = time.monotonic()
    receipt["calkv"] = calkv_summary()
    if result["status"] == "COMPLETE" and calkv_evaluation:
        remaining_s = max(0, (receipt["ceiling_g4h"] - receipt["gpu_hours"]) * 3600)
        session_remaining_s = max(0, cc.SESSION_STOP_H * 3600
                                  - kwargs.get("session_age_s", 0) - (eval_start - start))
        try:
            receipt["calkv"] = evaluate_calkv_harness(
                result["trainer"], **calkv_evaluation,
                deadline=eval_start + min(remaining_s, session_remaining_s))
        except (TimeoutError, ValueError, cc.GateError) as exc:
            receipt["calkv"]["gate"]["reason"] = str(exc)
    eval_hours = (time.monotonic() - eval_start) / 3600
    receipt["calkv_eval_gpu_hours"] = prior_eval_hours + eval_hours
    receipt["gpu_hours"] += eval_hours
    receipt["wall_s"] = time.monotonic() - start
    result["calkv"] = receipt["calkv"]
    cc.write_atomic(root / "smoke_receipt.json", json.dumps(receipt, indent=1).encode())
    return result


# %%
def evaluate_photon_kv_gate(receipt: dict) -> dict:
    """GO only if every (device, context) row clears every threshold and beats its budget-matched control."""
    def num(row, key):
        v = row.get(key)
        return float(v) if type(v) in (int, float) and math.isfinite(v) else float("nan")

    failed = []
    ladder = receipt.get("calkv") or {}
    if evaluate_calkv_summary_gate(ladder)["decision"] != "GO":
        failed.append("calkv:C2_NOT_BEATEN")
    rows = receipt.get("receipts") or []
    for device in ("MI210", "ZEN5"):
        for context in CONTEXTS:
            tag = f"{device}@{context}"
            match = [r for r in rows if r.get("device") == device and r.get("context") == context]
            if len(match) != 1:
                failed.append(f"{tag}:receipt")
                continue
            r = match[0]
            checks = {"kld_mean": 0 <= num(r, "kld_mean") <= 0.02,
                      "kld_full_vocab": r.get("kld_full_vocab") is True,
                      "retrieval_60_drop_pp": num(r, "retrieval_60_drop_pp") <= 2.0,
                      "decode_ratio": num(r, "decode_ratio") >= 1.05,
                      "abba_cycles": num(r, "abba_cycles") >= 3,
                      "compression_ratio": num(r, "compression_ratio") > 1.0}
            ctl = r.get("budget_matched_control")
            if not isinstance(ctl, dict):
                checks["budget_matched_control"] = False
            else:
                # NaN comparisons are False, so any missing number fails
                checks["entry_budget"] = 0 < num(r, "compressed_entries") <= num(ctl, "entries")
                for key, field, strict in (("kld_mean", "budget_matched_control_kld_delta", True),
                                           ("retrieval_60_drop_pp", "budget_matched_control_retrieval_delta",
                                            False)):
                    delta = num(r, key) - num(ctl, key)   # negative = compressor better
                    won = delta < 0 if strict else delta <= 0
                    checks[field] = won and abs(num(r, field) - delta) <= 1e-9
            failed += [f"{tag}:{k}" for k, ok in checks.items() if not ok]
    return {"decision": "DROP" if failed else "GO", "failed": failed}


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures-dir", help="directory of per-prompt *.pt captures (see PhotonTrainer)")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=list(FULL_ATTN_LAYERS))
    ap.add_argument("--use-rope-center-align", action="store_true",
                    default=inspect.signature(pool_kv_chunks).parameters["use_rope_center_align"].default)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--smoke", action="store_true", help="explicitly authorize the capped smoke run")
    ap.add_argument("--allow-legacy-27b", "--allow-legacy-27b-full", dest="allow_legacy_27b_full",
                    action="store_true")
    ap.add_argument("--objective", choices=("mse", "logit_distill", "hybrid"), default="mse")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--distill-replay-module", help="provider exposing replay_logits(capture, layer, attention)")
    ap.add_argument("--calkv-replay-module", help="notebook replay provider with evaluation_inputs()")
    ap.add_argument("--calkv-receipt", type=Path, help="completed smoke receipt required before full fit")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    m = json.loads(MANIFEST.read_text())
    if args.mode == "smoke" and not args.smoke:
        raise cc.GateError("smoke requires explicit --smoke")
    if args.mode == "full" and args.smoke:
        raise cc.GateError("--smoke cannot authorize a full run")
    mode_budget_g4h(m, args.mode, args.allow_legacy_27b_full)   # refuse before touching the GPU
    calkv_receipt = None
    if args.mode == "full":
        if args.calkv_receipt is None:
            raise cc.GateError("full training requires a smoke C3 > C2 receipt")
        calkv_receipt = json.loads(args.calkv_receipt.read_text())
        ladder = calkv_receipt.get("calkv", {})
        if evaluate_calkv_summary_gate(ladder)["decision"] != "GO":
            raise cc.GateError("full training refused: C2 not beaten on held-out key tokens")
    gpu = cc.require_colab()
    m["layers"] = list(verify_full_attn_layer_scope(args.layers))
    captures = sorted(Path(args.captures_dir).glob("*.pt")) if args.captures_dir else []
    if not captures:
        raise cc.GateError("--captures-dir with at least one *.pt capture is required")
    kwargs = {"device": "cuda", "use_rope_center_align": args.use_rope_center_align,
              "session_age_s": cc.vm_uptime_s()}
    if args.objective != "mse":
        if not args.distill_replay_module:
            raise cc.GateError("distillation requires --distill-replay-module")
        import importlib
        provider = importlib.import_module(args.distill_replay_module)
        kwargs.update(objective=args.objective, temperature=args.temperature, alpha=args.alpha,
                      replay_logits=provider.replay_logits, replay_id=args.distill_replay_module)
    drive = Path("/content/drive/MyDrive")
    default_root = (drive / "colab_runs" if drive.is_dir() and drive.parent.is_mount() else Path("/content/work")) / "photon-kv-27b"
    root = Path(args.drive_root or default_root) / args.mode    # smoke checkpoints never seed a full run
    if args.mode == "smoke":
        evaluation = None
        if args.calkv_replay_module:
            import importlib
            evaluation = importlib.import_module(args.calkv_replay_module).evaluation_inputs()
        result = run_smoke(captures, root, m, calkv_evaluation=evaluation, **kwargs)
    else:
        result = train_photon_compressor_with_checkpoints(
            captures, root, m, mode="full", allow_legacy_27b_full=args.allow_legacy_27b_full,
            calkv_receipt=calkv_receipt, **kwargs)
    print(result["status"], result["export"], gpu, flush=True)
    if args.mode == "smoke":
        decision = result["calkv"]["gate"]["decision"]
        print("CalKV control ladder:", decision)
        if decision != "GO":
            return 2
    return 0


# %%
# In Colab: mount Drive, then call main(["--captures-dir", ...]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
