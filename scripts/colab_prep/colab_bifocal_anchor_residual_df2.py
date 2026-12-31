"""COLAB-BIFOCAL-ANCHOR-RESIDUAL-DF2-1: BIFOCAL grouped-query anchor residuals for Qwen4-35B-A3B DFlash2.

Near ring (2,048-token sliding window, frozen base path) + up to 496 far slots chosen from target QSA-layer
K/V by summed target attention mass, refreshed every s=4 committed tokens. Trainable: per-KV-head identity-init
anchor adapters on far keys and a ZERO-initialised residual output projection, so step 0 == frozen base exactly.
Target/drafter base weights stay frozen; bfloat16 only (float16 overflows on >65504 sink activations).
Real mode uses --target-model with a compatible --drafter-hf or --drafter-gguf. With no separate drafter,
the target also supplies the frozen causal baseline. --capture-dir writes QSA captures for --shards-dir replay.
The GGUF export contains the residual weights to apply to the frozen drafter.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import random
import hashlib
import json
import math
import struct
import sys
import tarfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

TASK = "COLAB-BIFOCAL-ANCHOR-RESIDUAL-DF2-1"
NEAR_WINDOW = 2048
FAR_SLOTS = 496
REFRESH_STRIDE = 4
DTYPE = torch.bfloat16
SMOKE_TRAIN, SMOKE_EVAL = 20, 10
GGUF_MAGIC, GGUF_VERSION = b"GGUF", 3
TAR_MAX_BYTES = 100 * 1024 * 1024


def require_bf16(dtype) -> torch.dtype:
    if dtype != torch.bfloat16:
        raise ValueError(f"only torch.bfloat16 is allowed on Qwen4 (got {dtype}); float16 overflows on >65504 sinks")
    return dtype


# ----------------------------------------------------------------------------- far-slot selection
def attention_mass(queries: torch.Tensor, keys: torch.Tensor, scale: float, spread: int = 0) -> torch.Tensor:
    """Summed softmax mass of recent committed queries [Q,d] over target keys [T,d] -> [T] (optionally dilated)."""
    p = torch.softmax(scale * (queries.float() @ keys.float().T), dim=-1).sum(0)
    if spread > 0:  # neighbours of a hit are attended too (copy spans); max-pool looking back `spread` positions
        p = F.max_pool1d(F.pad(p[None, None], (spread, 0)), spread + 1, stride=1)[0, 0]
    return p


def select_far_slots(mass: torch.Tensor, near_window: int = NEAR_WINDOW, far_slots: int = FAR_SLOTS) -> torch.Tensor:
    """Top-`far_slots` positions by mass among those OUTSIDE the near ring (pos < T-near_window). Sorted, unique."""
    T = mass.shape[0]
    far_end = max(0, T - near_window)
    k = min(far_slots, far_end)
    if k <= 0:
        return mass.new_empty(0, dtype=torch.long)
    top = torch.topk(mass[:far_end].float(), k).indices
    return torch.sort(top).values


class FarSlotSelector:
    """Stateful selector: re-selects only every `stride` committed positions, otherwise reuses cached slots."""

    def __init__(self, near_window=NEAR_WINDOW, far_slots=FAR_SLOTS, stride=REFRESH_STRIDE):
        self.near_window, self.far_slots, self.stride = near_window, far_slots, stride
        self.cache: torch.Tensor | None = None
        self.refreshes = 0

    def update(self, step: int, mass_fn) -> torch.Tensor:
        if self.cache is None or step % self.stride == 0:
            self.cache = select_far_slots(mass_fn(), self.near_window, self.far_slots)
            self.refreshes += 1
        return self.cache


# ----------------------------------------------------------------------------- model
class BifocalAnchorResidual(nn.Module):
    """Grouped-query far branch. Trainable: k_adapter [Hkv,d,d] (identity init), res_out (zero init)."""

    def __init__(self, n_kv: int, group: int, head_dim: int, hidden: int, scale: float = 16.0):
        super().__init__()
        self.n_kv, self.group, self.d, self.hidden, self.scale = n_kv, group, head_dim, hidden, scale
        self.k_adapter = nn.Parameter(torch.eye(head_dim).repeat(n_kv, 1, 1))
        self.res_out = nn.Parameter(torch.zeros(hidden, n_kv * group * head_dim))

    def forward(self, q, near_k, far_k, far_v):
        """q [N,B,Hq,d]; near_k [N,Tn,Hkv,d]; far_k/far_v [N,Tf,Hkv,d] -> residual hidden [N,B,hidden]."""
        N, B, Hq, d = q.shape
        cd = q.dtype
        fk = torch.einsum("ntkd,kde->ntke", far_k, self.k_adapter.to(cd))
        fk = fk.repeat_interleave(self.group, dim=2)
        nk = near_k.repeat_interleave(self.group, dim=2)
        fv = far_v.repeat_interleave(self.group, dim=2)
        sf = self.scale * torch.einsum("nbhd,nthd->nbht", q, fk).float()
        sn = self.scale * torch.einsum("nbhd,nthd->nbht", q, nk).float()
        lse = torch.logsumexp(torch.cat([sn, sf], -1), -1, keepdim=True)  # joint softmax over near+far
        w = torch.exp(sf - lse).to(cd)
        o = torch.einsum("nbht,nthd->nbhd", w, fv).reshape(N, B, Hq * d)
        return o @ self.res_out.to(cd).T


class SyntheticBifocalDrafter(nn.Module):
    """Frozen base: near-ring attention -> frozen o_proj -> tied head. Optional residual branch on top."""

    def __init__(self, vocab=2048, n_kv=2, group=2, head_dim=16, seed=0, scale=16.0):
        super().__init__()
        self.vocab, self.n_kv, self.group, self.d, self.scale = vocab, n_kv, group, head_dim, scale
        g = torch.Generator().manual_seed(seed)
        e = torch.randn(vocab, n_kv, head_dim, generator=g)
        e = e / e.norm(dim=-1, keepdim=True)
        self.register_buffer("E", e.to(DTYPE))                      # frozen target K/V embedding table
        self.hidden = n_kv * head_dim
        self.register_buffer("head_w", e.reshape(vocab, -1).to(DTYPE) * 20.0)
        self.requires_grad_(False)

    def kv(self, toks):
        """Target QSA-layer K/V for a token sequence [N,T]: k_i = E[tok_i], v_i = E[tok_{i+1}] (0 at the end)."""
        k = self.E[toks]
        v = torch.cat([k[:, 1:], torch.zeros_like(k[:, :1])], 1)
        return k, v

    def queries(self, qtok):  # [N,B] -> [N,B,Hq,d]
        return self.E[qtok].repeat_interleave(self.group, dim=2)

    def base_hidden(self, q, near_k, near_v):
        nk, nv = near_k.repeat_interleave(self.group, 2), near_v.repeat_interleave(self.group, 2)
        s = self.scale * torch.einsum("nbhd,nthd->nbht", q, nk).float()
        o = torch.einsum("nbht,nthd->nbhd", torch.softmax(s, -1).to(q.dtype), nv)
        N, B = o.shape[:2]
        return o.reshape(N, B, self.n_kv, self.group, self.d).mean(3).reshape(N, B, -1)  # frozen o_proj (group mean)

    def logits(self, h):
        return (h @ self.head_w.T).float()


def forward_logits(drafter, residual, batch, near_window=NEAR_WINDOW, far_slots=FAR_SLOTS, stride=REFRESH_STRIDE):
    """batch: ctx [N,T] tokens, qtok [N,B]. Returns (logits [N,B,V], n_far_used)."""
    if isinstance(drafter, RealBifocalDrafter):
        return drafter.forward_batch(residual, batch, near_window, far_slots, stride)
    ctx, qtok = batch["ctx"], batch["qtok"]
    k, v = drafter.kv(ctx)
    T = ctx.shape[1]
    q = drafter.queries(qtok)
    h = drafter.base_hidden(q, k[:, max(0, T - near_window):], v[:, max(0, T - near_window):])
    nfar = 0
    if residual is not None and T > near_window:
        fk, fv = [], []
        for n in range(ctx.shape[0]):
            sel_ = FarSlotSelector(near_window, far_slots, stride)
            last = ctx[n, -4:]
            idx = sel_.update(0, lambda: attention_mass(drafter.E[last].reshape(4, -1),
                                                         k[n].reshape(T, -1), drafter.scale, spread=qtok.shape[1]))
            idx = torch.cat([idx, idx.new_full((far_slots - len(idx),), -1)])  # pad to far_slots
            fk.append(torch.where((idx >= 0)[:, None, None], k[n][idx.clamp(min=0)], torch.zeros_like(k[n][:1])))
            fv.append(torch.where((idx >= 0)[:, None, None], v[n][idx.clamp(min=0)], torch.zeros_like(v[n][:1])))
        fk, fv = torch.stack(fk), torch.stack(fv)
        nfar = fk.shape[1]
        h = h + residual(q, k[:, T - near_window:], fk, fv)
    return drafter.logits(h), nfar


# ----------------------------------------------------------------------------- data / loss / eval
def make_batch(step: int, seed: int, n: int, T: int, B: int, vocab: int, long: bool, p_lo: int = 8):
    """Deterministic function of (seed, step). Unique-token context; the answer span sits at a far lag if `long`."""
    assert vocab >= T + B + 4, "vocab must exceed context length (unique-token contexts)"
    g = torch.Generator().manual_seed(seed * 1_000_003 + step * 2 + int(long))
    ctx, qtok, tgt, amask = [], [], [], []
    for _ in range(n):
        base = torch.randperm(vocab, generator=g)[:T + B + 4]
        p = int(torch.randint(p_lo, max(p_lo + 1, T - B - 8 if not long else T - NEAR_WINDOW - B - 8), (1,), generator=g))
        if not long:
            p = int(torch.randint(max(p_lo, T - 1024), T - B - 8, (1,), generator=g)) if T > 1100 else p
        c = base[:T].clone()
        c[T - 4:] = base[p - 4:p]                        # tail = prefix of the span
        ctx.append(c)
        qtok.append(torch.cat([c[-1:], base[p:p + B - 1]]))   # teacher-forced previous tokens
        tgt.append(base[p:p + B])
        al = int(torch.randint(B // 2, B + 1, (1,), generator=g))
        amask.append(torch.arange(B) < al)               # assistant tokens only; the rest is template/user text
    return {"ctx": torch.stack(ctx), "qtok": torch.stack(qtok), "tgt": torch.stack(tgt),
            "mask": torch.stack(amask), "long": long}


def masked_ce(logits, tgt, mask):
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
    n = int(mask.sum())
    return (ce * mask).sum() / max(n, 1), n


def accept_stats(logits, tgt, mask, B, choices=None):
    """AL = 1 + accepted prefix length (masked slots count as accepted); acceptance rate over reached valid slots."""
    B = min(B, tgt.shape[1])
    lg, t, m = logits[:, :B], tgt[:, :B], mask[:, :B]
    predicted = lg.argmax(-1) if choices is None else choices[:, :B]
    run = torch.cumprod(((predicted == t) | ~m).long(), 1)
    reached = torch.cat([torch.ones_like(run[:, :1]), run[:, :-1]], 1)
    rate = float((run * m).sum() / (reached * m).sum().clamp(min=1))
    return float(1 + (run * m).sum(1).float().mean()), rate


def full_vocab_kld(base_logits, new_logits, mask) -> float:
    lp, lq = torch.log_softmax(base_logits, -1), torch.log_softmax(new_logits, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return float((kl * mask).sum() / mask.sum().clamp(min=1))


def batch_for(drafter, cfg, step, long, evaluation=False):
    T = cfg["T_long"] if long else cfg["T_short"]
    n = cfg["eval_n"] if evaluation else cfg["batch"]
    if isinstance(drafter, RealBifocalDrafter):
        return drafter.make_batch(step, cfg["seed"], n, T, long, evaluation)
    return make_batch(step, cfg["seed"], n, T, cfg["B"], drafter.vocab, long)


@torch.no_grad()
def evaluate(drafter, residual, cfg, steps: int, seed_off: int = 10_000) -> dict:
    native_blocks = isinstance(drafter, RealBifocalDrafter) and drafter.df2 is not None
    out = {}
    for name, long in (("short", False), ("long", True)):
        acc = {"kld": [], "identity": []}
        for s in range(steps):
            b = batch_for(drafter, cfg, seed_off + s, long, evaluation=True)
            window = cfg["near"], cfg["far"], cfg["stride"]
            if native_blocks:
                blocks = {width: (drafter.decode_block(None, b, width, *window),
                                  drafter.decode_block(residual, b, width, *window))
                          for width in (8, 16)}
            else:
                base, _ = forward_logits(drafter, None, b, *window)
                new, _ = forward_logits(drafter, residual, b, *window)
                blocks = dict.fromkeys((8, 16), ((base, None), (new, None)))
            base, new = (entry[0] for entry in blocks[16])
            acc["kld"].append(full_vocab_kld(base, new, b["mask"]))
            if "teacher" in b:
                acc.setdefault("teacher_kld", []).append(full_vocab_kld(b["teacher"].float(), new, b["mask"]))
            for width, (baseline, adapted) in blocks.items():
                acc["identity"].append(torch.equal(baseline[0], adapted[0])
                                       and (not native_blocks or torch.equal(baseline[1], adapted[1])))
                for prefix, (logits, choices) in (("base_", baseline), ("", adapted)):
                    al, rate = accept_stats(logits, b["tgt"], b["mask"], width, choices)
                    acc.setdefault(f"{prefix}AL_B{width}", []).append(al)
                    acc.setdefault(f"{prefix}rate_B{width}", []).append(rate)
        identity = all(acc.pop("identity"))
        out[name] = {k: sum(v) / len(v) for k, v in acc.items()}
        out[name].update(T=cfg["T_long"] if long else cfg["T_short"], identity=identity)
    return out


# ----------------------------------------------------------------------------- training / checkpoint
def trainable_params(residual):
    return [residual.k_adapter, residual.res_out]


def freeze_all_but_residual(drafter, residual):
    for p in drafter.parameters():
        p.requires_grad_(False)
    for p in residual.parameters():
        p.requires_grad_(True)
    assert sum(p.requires_grad for p in drafter.parameters()) == 0


def make_opt(residual, lr):
    return torch.optim.AdamW(trainable_params(residual), lr=lr, weight_decay=0.0)


def save_ckpt(path: Path, residual, opt, step: int, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"residual": residual.state_dict(), "opt": opt.state_dict(), "step": step, "meta": meta}, tmp)
    tmp.replace(path)


def load_ckpt(path: Path, residual, opt, meta=None) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    residual.load_state_dict(ck["residual"])
    opt.load_state_dict(ck["opt"])
    if meta is not None:
        meta.update(ck.get("meta", {}))
    return int(ck["step"])


def train(drafter, residual, cfg, steps, opt=None, start_step=0, drive_dir: Path | None = None,
          ckpt_every=0, log=print, stop_at=None, ckpt_meta=None) -> list:
    freeze_all_but_residual(drafter, residual)
    opt = opt or make_opt(residual, cfg["lr"])
    hist, t0 = [], time.monotonic()
    for step in range(start_step, steps):
        if stop_at is not None and step >= stop_at:
            break
        bl = batch_for(drafter, cfg, step, True)
        bs = batch_for(drafter, cfg, step, False)
        lg, nfar = forward_logits(drafter, residual, bl, cfg["near"], cfg["far"], cfg["stride"])
        ll, nl = masked_ce(lg, bl["tgt"], bl["mask"])
        sl, _ = forward_logits(drafter, residual, bs, cfg["near"], cfg["far"], cfg["stride"])
        ls, _ = masked_ce(sl, bs["tgt"], bs["mask"])
        teacher = bl.get("teacher")
        if teacher is None:
            student, mask = sl, bs["mask"]
            teacher, _ = forward_logits(drafter, None, bs, cfg["near"], cfg["far"], cfg["stride"])
        else:
            student, mask = lg, bl["mask"]
        kl = F.kl_div(student.log_softmax(-1), teacher.float().log_softmax(-1),
                      log_target=True, reduction="none").sum(-1)
        kl = (kl * mask).sum() / mask.sum().clamp(min=1)
        if not nfar:
            raise ValueError("the training batch contains no far slots")
        loss = ll + ls + cfg["kl_w"] * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params(residual), 1.0)
        opt.step()
        el = time.monotonic() - t0
        rec = {"step": step, "loss": float(loss.detach()), "assistant_tokens": nl + int(bs["mask"].sum()),
               "wall_s": round(el, 4), "cu_est": round(el / 3600 * cfg["cu_per_hour"], 6)}
        hist.append(rec)
        if log and (step % max(1, steps // 10) == 0 or step == steps - 1):
            log(f"[train] {json.dumps(rec)}")
        if drive_dir and ckpt_every and (step + 1) % ckpt_every == 0:
            save_ckpt(Path(drive_dir) / "ckpt.pt", residual, opt, step + 1, ckpt_meta or {"seed": cfg["seed"]})
    return hist


# ----------------------------------------------------------------------------- GGUF v3 export
def _gs(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf_v3(path: Path, kvs: dict, tensors: dict, align: int = 32) -> None:
    """Minimal GGUF v3 writer. kvs: str->str|int|float; tensors: name->torch tensor (stored as F32 or BF16)."""
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs) + 1))
    kvs = dict(kvs, **{"general.alignment": align})
    head[16:24] = struct.pack("<Q", len(kvs))
    for k, v in kvs.items():
        head += _gs(k)
        if isinstance(v, str):
            head += struct.pack("<I", 8) + _gs(v)
        elif isinstance(v, bool) or isinstance(v, int):
            head += struct.pack("<II", 4, v)
        else:
            head += struct.pack("<If", 6, v)
    blobs, off = [], 0
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            gt, raw = 30, t.view(torch.int16).numpy().tobytes()
        else:
            gt, raw = 0, t.float().numpy().tobytes()
        head += _gs(name) + struct.pack("<I", t.dim()) + b"".join(struct.pack("<Q", d) for d in reversed(t.shape))
        head += struct.pack("<IQ", gt, off)
        pad = (-len(raw)) % align
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    head += b"\0" * ((-len(head)) % align)
    path.write_bytes(bytes(head) + b"".join(blobs))


def read_gguf_header(path: Path) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    return {"magic": magic.decode("latin1"), "version": ver, "n_tensors": nt, "n_kv": nkv}


def read_builtin_gguf_tensors(path: Path, header: dict) -> dict:
    """Read the scalar metadata and tensor layout used by the local GGUF writer."""
    with path.open("rb") as f:
        def unpack(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(unpack("Q")[0]).decode()

        f.seek(24)
        align = 32
        for _ in range(header["n_kv"]):
            key = string()
            kind, = unpack("I")
            value = string() if kind == 8 else unpack({4: "I", 6: "f"}[kind])[0]
            if key == "general.alignment":
                align = value
        desc = {}
        for _ in range(header["n_tensors"]):
            name = string()
            rank, = unpack("I")
            shape = tuple(reversed(unpack("Q" * rank)))
            kind, offset = unpack("IQ")
            desc[name] = shape, kind, offset
        data_start = f.tell() + (-f.tell()) % align
        tensors = {}
        for name, (shape, kind, offset) in desc.items():
            f.seek(data_start + offset)
            tensors[name] = shape, kind, f.read(math.prod(shape) * {0: 4, 30: 2}[kind])
    return tensors


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def export_all(out_dir: Path, residual, receipt: dict, out_tar: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {"bifocal.anchor.k_adapter": residual.k_adapter.detach().to(DTYPE),
               "bifocal.anchor.res_out": residual.res_out.detach().to(DTYPE)}
    kvs = {"general.architecture": "dflash2-bifocal-anchor", "general.name": TASK,
           "bifocal.near_window": receipt.get("near_window", NEAR_WINDOW),
           "bifocal.far_slots": receipt.get("far_slots", FAR_SLOTS),
           "bifocal.refresh_stride": receipt.get("refresh_stride", REFRESH_STRIDE),
           "bifocal.attention_scale": residual.scale,
           "bifocal.n_kv_heads": residual.n_kv, "bifocal.group": residual.group, "bifocal.head_dim": residual.d}
    if "target_layer" in receipt:
        kvs["bifocal.target_layer"] = receipt["target_layer"]
    g = out_dir / "bifocal_drafter.gguf"
    write_gguf_v3(g, kvs, tensors)
    hdr = read_gguf_header(g)
    assert hdr == {"magic": "GGUF", "version": 3, "n_tensors": len(tensors), "n_kv": len(kvs) + 1}, hdr
    try:
        from gguf import GGUFReader
    except ImportError:
        reader = "builtin"
        parsed = read_builtin_gguf_tensors(g, hdr)
    else:
        reader = "gguf.GGUFReader"
        parsed = {t.name: (tuple(reversed(t.shape)), int(t.tensor_type), t.data.tobytes())
                  for t in GGUFReader(str(g)).tensors}
    expected = {name: (tuple(t.shape), 30, t.cpu().contiguous().view(torch.int16).numpy().tobytes())
                for name, t in tensors.items()}
    if parsed != expected:
        raise ValueError("GGUF tensor names, shapes, types or payloads failed round-trip")
    receipt = dict(receipt, gguf_header=hdr, gguf_reader=reader)
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1))
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out_dir / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.name}\n" for p in files))
    if out_tar:
        with tarfile.open(out_tar, "w:gz") as t:
            for p in sorted(out_dir.iterdir()):
                t.add(p, arcname=p.name)
        assert Path(out_tar).stat().st_size <= TAR_MAX_BYTES
    return verify_sha256sums(out_dir)


def verify_sha256sums(out_dir: Path) -> dict:
    res = {}
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert _sha(out_dir / name) == digest, f"SHA256 mismatch {name}"
        res[name] = digest
    return res


# ----------------------------------------------------------------------------- orchestration
def default_cfg(args) -> dict:
    return {"seed": args.seed, "lr": args.lr, "batch": args.batch, "eval_n": args.eval_n, "B": 16,
            "T_short": args.t_short, "T_long": args.t_long, "near": args.near_window, "far": args.far_slots,
            "stride": args.stride, "kl_w": args.kl_weight, "cu_per_hour": args.cu_per_hour}


def run(args, log=print) -> dict:
    require_bf16(DTYPE)
    torch.manual_seed(args.seed)
    cfg = default_cfg(args)
    steps, eval_steps = (SMOKE_TRAIN, SMOKE_EVAL) if args.smoke else (args.steps, args.eval_steps)
    if min(steps, eval_steps, cfg["batch"], cfg["eval_n"]) <= 0:
        raise ValueError("training/evaluation steps and batch sizes must be positive")
    drafter, residual = build_models(args)
    drive = Path(args.drive_dir) if args.drive_dir else None
    meta = {"seed": cfg["seed"]}
    opt, start = make_opt(residual, cfg["lr"]), 0
    if drive and (drive / "ckpt.pt").exists():
        start = load_ckpt(drive / "ckpt.pt", residual, opt, meta)
        if log:
            log(f"[resume] step {start}")
    if start > steps:
        raise ValueError(f"checkpoint step {start} exceeds requested {steps} steps")
    t0 = time.monotonic()
    pre = evaluate(drafter, residual, cfg, eval_steps)
    identity = all(pre[bucket]["identity"] for bucket in ("short", "long"))
    if start == 0:
        if not identity:
            raise RuntimeError("step-0 logits differ from the frozen baseline")
        meta["step0_identity"] = identity
    hist = train(drafter, residual, cfg, steps, opt, start, drive, args.ckpt_every, log, ckpt_meta=meta)
    post = evaluate(drafter, residual, cfg, eval_steps)
    wall = time.monotonic() - t0
    receipt = {"task": TASK, "mode": args.mode, "dtype": "bfloat16", "smoke": bool(args.smoke), "steps": steps,
               "eval_steps": eval_steps, "seed": args.seed, "near_window": cfg["near"], "far_slots": cfg["far"],
               "refresh_stride": cfg["stride"], "pre": pre, "post": post,
               "step0_identity": meta.get("step0_identity"), "start_step": start,
               "assistant_tokens_total": sum(h["assistant_tokens"] for h in hist),
               "wall_s": round(wall, 3), "cu_est": round(wall / 3600 * cfg["cu_per_hour"], 6),
               "cu_per_hour_assumed": cfg["cu_per_hour"], "target_weights_frozen": True}
    if isinstance(drafter, RealBifocalDrafter):
        receipt.update(drafter.data.metadata, drafter_model=drafter.spec,
                       acceptance="greedy verifier prefix on held-out assistant tokens")
    if args.smoke:
        metrics = (v for result in (pre, post) for bucket in result.values() for v in bucket.values())
        assert (len(hist) == steps - start and all(math.isfinite(h["loss"]) for h in hist)
                and all(math.isfinite(v) for v in metrics)), "smoke gate failed"
        receipt["smoke_gate"] = f"{SMOKE_TRAIN}/{SMOKE_EVAL} passed"
    if drive:
        save_ckpt(drive / "ckpt.pt", residual, opt, steps, meta)
    receipt["sha256"] = export_all(Path(args.out_dir), residual, receipt, Path(args.out_tar) if args.out_tar else None)
    return receipt


def build_models(args):
    if args.mode == "synthetic":
        d = SyntheticBifocalDrafter(vocab=args.vocab, seed=args.seed)
        return d, BifocalAnchorResidual(d.n_kv, d.group, d.d, d.hidden, d.scale)
    return build_real(args)


SHARD_FORMAT = "bifocal-qsa-v1"
BLOCK = 16


def retrieval_prompt(tokenizer, length, long, sample_seed, near_window=NEAR_WINDOW):
    """Put the same lookup record before or after irrelevant prose, inside a chat prompt."""
    rng = random.Random(sample_seed)
    label = f"R{rng.randrange(100_000, 999_999)}"
    answer = " ".join(rng.choices(
        ("amber", "birch", "cedar", "delta", "elm", "fern", "gold", "hazel", "iris", "jade"), k=BLOCK))
    needle = f"\nArchive record {label}. Copy phrase: {answer}.\n"
    marker = "[ARCHIVE_RECORDS]"
    user = (f"Find record {label} in the archive below.\n{marker}\n"
            f"What is the copy phrase of {label}? Reply with the phrase only.")
    chat = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    before, after = chat.split(marker)
    encode = lambda x: tokenizer.encode(x, add_special_tokens=False)  # noqa: E731
    prefix, suffix, entry = encode(before), encode(after), encode(needle)
    filler = encode("".join(
        f"\nArchive record D{i}: The {rng.choice(('museum', 'library', 'garden', 'theater'))} "
        f"opens on {rng.choice(('Monday', 'Tuesday', 'Friday'))}. Visitors can request a brochure "
        "or join a guided tour after lunch. The front desk keeps a copy of the public schedule.\n"
        for i in range(256)
    ))
    count = length - len(prefix) - len(entry) - len(suffix)
    if not 0 <= count <= len(filler):
        raise ValueError(f"cannot construct a retrieval prompt of exactly {length} tokens")
    if long and length - len(prefix) - len(entry) <= near_window:
        raise ValueError("increase --t-long to place the entire lookup record outside the near window")
    middle = entry + filler[:count] if long else filler[:count] + entry
    return prefix + middle + suffix, encode(answer)[:BLOCK]


def attention_geometry(attn):
    dim = attn.head_dim
    n_kv = attn.k_proj.out_features // dim
    group = attn.config.num_attention_heads // n_kv
    return n_kv, group, dim, float(attn.scaling)


def capture_qsa(attn, args, kwargs, length, stride):
    """Read the Qwen attention input. Qwen4 packs a sigmoid output gate alongside each Q head."""
    inputs = inspect.signature(attn.forward).bind_partial(*args, **kwargs).arguments
    hidden = inputs["hidden_states"][:, :length]
    start = max(0, length - 2 * stride + 1)
    n_kv, group, dim, _ = attention_geometry(attn)
    q = attn.q_proj(hidden[:, start:]).view(1, length - start, n_kv * group, -1)[..., :dim]
    k = attn.k_proj(hidden).view(1, length, n_kv, dim)
    v = attn.v_proj(hidden).view_as(k)
    q, k = attn.q_norm(q).transpose(1, 2), attn.k_norm(k).transpose(1, 2)
    cos, sin = inputs["position_embeddings"]
    rotary = inspect.getmodule(type(attn)).apply_rotary_pos_emb
    if "k" in inspect.signature(rotary).parameters:
        # Qwen3 rotates the pair together, so align Q and K during the call.
        q, _ = rotary(q, k[:, :, start:], cos[..., start:length, :], sin[..., start:length, :])
        _, k = rotary(k, k, cos[..., :length, :], sin[..., :length, :])
    else:
        q = rotary(q, cos=cos[..., start:length, :], sin=sin[..., start:length, :])
        k = rotary(k, cos=cos[..., :length, :], sin=sin[..., :length, :])
    return {"q": q[0].transpose(0, 1).cpu(), "k": k[0].transpose(0, 1).cpu(), "v": v[0].cpu()}


class RealCapture:
    def __init__(self, adapter, target, tokenizer, spec, df2, args):
        self.target, self.tokenizer, self.stride = target, tokenizer, args.stride
        self.window, self.device = args.near_window, args.device
        layers = adapter.find_layers(target)
        candidates = [i for i, layer in enumerate(layers)
                      if hasattr(getattr(layer, "self_attn", None), "q_proj")
                      and getattr(layer, "layer_type", "") != "sliding_attention"]
        indexed = [i for i in candidates if getattr(layers[i].self_attn, "indexer", None) is not None]
        if not candidates or (args.target_layer is not None and args.target_layer not in (indexed or candidates)):
            raise ValueError("--target-layer must name a full attention/QSA layer")
        layer = args.target_layer if args.target_layer is not None else (indexed or candidates)[-1]
        self.attn = layers[layer].self_attn
        self.geometry = attention_geometry(self.attn)
        self.metadata = {"format": SHARD_FORMAT, "target_model": spec, "target_layer": layer,
                         "attention": "qsa" if indexed else "full_attention",
                         "geometry": list(self.geometry), "stride": self.stride,
                         "t_short": args.t_short, "t_long": args.t_long,
                         "taps": list(df2.target_layer_ids) if df2 else []}
        self.taps = None
        if df2 is not None:
            cfg = getattr(target.config, "text_config", target.config)
            self.taps = adapter._TapCapture(target, df2.target_layer_ids, "attn_mix",
                                            getattr(cfg, "hc_count", 1), df2.target_hidden_size,
                                            include_final=False)

    @torch.no_grad()
    def get(self, step, seed, row, length, long, evaluation):
        sample_seed = seed * 1_000_003 + step * 131 + row * 2 + int(evaluation)
        prompt, answer = retrieval_prompt(self.tokenizer, length, long, sample_seed, self.window)
        device = self.target.get_input_embeddings().weight.device
        if device.type == "meta":
            device = torch.device(self.device)
        ids = torch.tensor([prompt], device=device)
        if evaluation:
            generated = self.target.generate(ids, attention_mask=torch.ones_like(ids),
                                             max_new_tokens=BLOCK, do_sample=False)
            answer = generated[0, length:].tolist()
        n = len(answer)
        if not 0 < n <= BLOCK:
            raise ValueError("expected one to sixteen assistant tokens")
        # Padding is outside the teacher inputs and contributes neither to CE nor to prefix acceptance.
        targets = torch.tensor(answer + [0] * (BLOCK - n))
        tokens = torch.cat((ids[0].cpu(), targets))
        record = {"tokens": tokens, "mask": torch.arange(BLOCK) < n}

        def read_qsa(module, args, kwargs):
            record.update(capture_qsa(module, args, kwargs, length, self.stride))

        handle = self.attn.register_forward_pre_hook(read_qsa, with_kwargs=True)
        if self.taps is not None:
            self.taps.feats.clear()
            self.taps.enabled = True
        try:
            teacher_ids = tokens[:length + n - 1].to(device)[None]
            out = self.target(input_ids=teacher_ids, use_cache=False, logits_to_keep=n)
        finally:
            handle.remove()
            if self.taps is not None:
                self.taps.enabled = False
        logits = out.logits[0, -n:].cpu().to(DTYPE)
        record["teacher"] = F.pad(logits, (0, 0, 0, BLOCK - n))
        if self.taps is not None:
            record["features"] = torch.cat(
                [self.taps.feats.pop(t)[0, :length].to(DTYPE) for t in self.taps.ids], dim=-1)
        return record


class RealShards:
    """Replay BIFOCAL captures written by --capture-dir, split by train/val and short/long."""

    def __init__(self, root, metadata):
        self.metadata = metadata
        self.files = {}
        for evaluation in (False, True):
            short, long = (self.folder(root, evaluation, bucket) for bucket in (False, True))
            names = sorted({p.name for p in short.glob("*.pt")} & {p.name for p in long.glob("*.pt")})
            if not names:
                raise ValueError(f"{root}: need paired .pt captures under {short.parent.name}/short and /long")
            self.files[evaluation, False] = [short / name for name in names]
            self.files[evaluation, True] = [long / name for name in names]

    @staticmethod
    def folder(root, evaluation, long):
        return root / ("val" if evaluation else "train") / ("long" if long else "short")

    def get(self, step, seed, row, length, long, evaluation):
        files = self.files[evaluation, long]
        return torch.load(files[(step + row) % len(files)], map_location="cpu", weights_only=True)


class RealBifocalDrafter(nn.Module):
    def __init__(self, core, head, data, spec, df2, args):
        super().__init__()
        self.core = core.eval().requires_grad_(False)
        self.register_buffer("head", head.detach().to(device=args.device, dtype=DTYPE), persistent=False)
        self.data, self.spec, self.df2 = data, spec, df2
        self.window, self.vocab = args.near_window, head.shape[0]
        self.capture_dir = Path(args.capture_dir) if args.capture_dir else None
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            manifest = self.capture_dir / "manifest.json"
            if manifest.exists() and json.loads(manifest.read_text()) != data.metadata:
                raise ValueError(f"{manifest}: capture configuration differs")
            manifest.write_text(json.dumps(data.metadata, indent=2))

    def capture(self, step, seed, row, length, long, evaluation):
        if self.capture_dir is None:
            return self.data.get(step, seed, row, length, long, evaluation)
        folder = RealShards.folder(self.capture_dir, evaluation, long)
        path = folder / f"{seed}-{step:08d}-{row:04d}.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        record = self.data.get(step, seed, row, length, long, evaluation)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(path)
        return record

    @torch.no_grad()
    def make_batch(self, step, seed, n, length, long, evaluation):
        device = self.head.device
        records, targets, masks, teachers, anchors = [], [], [], [], []
        n_kv, group, dim, _ = self.data.metadata["geometry"]
        for row in range(n):
            data = self.capture(step, seed, row, length, long, evaluation)
            tokens, mask, teacher = (data[key] for key in ("tokens", "mask", "teacher"))
            if (tokens.shape != (length + BLOCK,) or mask.shape != (BLOCK,)
                    or mask.dtype != torch.bool or not mask.any() or (mask[1:] & ~mask[:-1]).any()
                    or teacher.shape != (BLOCK, self.vocab)
                    or int(tokens.min()) < 0 or int(tokens.max()) >= self.vocab):
                raise ValueError("capture tokens, assistant mask or teacher vocabulary disagree with the run")
            q, k, v = (data[key].to(device, DTYPE) for key in ("q", "k", "v"))
            q_rows = min(length, 2 * self.data.metadata["stride"] - 1)
            if q.shape != (q_rows, n_kv * group, dim) or k.shape != (length, n_kv, dim) or v.shape != k.shape:
                raise ValueError("capture QSA K/V or grouped-query geometry disagrees with the run")
            hidden = {BLOCK: self.hidden(data, tokens, length, int(mask.sum()), BLOCK)}
            if evaluation and self.df2 is not None:
                hidden[8] = self.hidden(data, tokens, length, int(mask.sum()), 8)
            records.append((hidden, q, k, v))
            anchors.append(tokens[length - 1].to(device))
            targets.append(tokens[length:].to(device))
            masks.append(mask.to(device))
            teachers.append(teacher.to(device))
        return {"records": records, "tgt": torch.stack(targets), "mask": torch.stack(masks),
                "teacher": torch.stack(teachers), "anchors": torch.stack(anchors)}

    def hidden(self, record, tokens, length, n, width):
        if self.df2 is not None:
            features = record["features"].to(self.head.device, DTYPE)
            if features.shape != (length, self.df2.fc_in_dim):
                raise ValueError("capture tap features disagree with DF2 geometry")
            return self.core(features, tokens[:length].to(self.head.device),
                             torch.tensor([length - 1], device=self.head.device), width + 1)[:, 1:]
        # Predict assistant slots conditioned on the same verified prefix used for teacher logits.
        start = max(0, length - 1 - self.window)
        device = self.core.get_input_embeddings().weight.device
        if device.type == "meta":
            device = self.head.device
        ids = tokens[start:length + n - 1].to(device)[None]
        positions = torch.arange(start, length + n - 1, device=device)[None]
        captured = []
        handle = self.core.get_output_embeddings().register_forward_pre_hook(
            lambda _module, args: captured.append(args[0][:, -n:]))
        try:
            self.core(input_ids=ids, position_ids=positions, use_cache=False, logits_to_keep=n)
        finally:
            handle.remove()
        return F.pad(captured[0].to(self.head.device, DTYPE), (0, 0, 0, BLOCK - n))

    def forward_batch(self, residual, batch, near, far, stride):
        hidden, used = self.block_hidden(residual, batch, BLOCK, near, far, stride)
        return F.linear(hidden, self.head).float(), used

    def decode_block(self, residual, batch, width, near, far, stride):
        hidden, _ = self.block_hidden(residual, batch, width, near, far, stride)
        logits = F.linear(hidden, self.head).float()
        selector = self.core.model.candidate_selector
        hid = selector.hidden_projection(hidden).float()
        unary, candidates = logits.topk(self.df2.selector_top_k, dim=-1)
        previous = batch["anchors"]
        picks = []
        for j in range(width):
            ids = candidates[:, j]
            pred = selector.predecessor_codebook[previous].float()
            successors = selector.successor_codebook[ids].float()
            scores = unary[:, j] + torch.einsum("ar,akr->ak", pred * hid[:, j], successors)
            previous = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            picks.append(previous)
        return logits, torch.stack(picks, dim=1)

    def block_hidden(self, residual, batch, width, near, far, stride):
        hidden, used = [], 0
        for base_by_width, q, k, v in batch["records"]:
            base = base_by_width[width]
            length = len(k)
            if residual is not None and far and length > near:
                # The last refresh is indexed by the number of committed tokens. Only queries
                # available at that refresh participate in selection, with a causal mask per query.
                refresh = length - length % stride
                end = len(q) - (length - refresh)
                recent = q[max(0, end - stride):end]
                grouped = recent.float().reshape(-1, residual.n_kv, residual.group, residual.d)
                scores = residual.scale * torch.einsum("ahgd,thd->ahgt", grouped, k[:refresh].float())
                pos = torch.arange(refresh, device=k.device)
                query_pos = pos[-len(recent):]
                mass = scores.masked_fill(pos > query_pos[:, None, None, None], -torch.inf)
                idx = select_far_slots(mass.softmax(-1).sum((0, 1, 2)), near, far)
                if idx.numel():
                    base = base + residual(q[-1:][None], k[None, -near:], k[idx][None], v[idx][None])
                    used = max(used, idx.numel())
            hidden.append(base)
        return torch.cat(hidden), used


def build_real(args):
    """Use a native DF2 checkpoint or a frozen HF causal drafter and Qwen target."""
    if not (args.target_model or args.shards_dir):
        raise SystemExit("--mode real requires --target-model or --shards-dir")
    if args.shards_dir and args.capture_dir:
        raise SystemExit("use --capture-dir when capturing from --target-model")
    if not 0 < args.t_short < NEAR_WINDOW < args.t_long <= 4096:
        raise ValueError("real mode requires 0 < --t-short < 2048 < --t-long <= 4096")
    if (not 0 < args.stride <= args.t_short or args.far_slots <= 0
            or not args.t_short <= args.near_window < args.t_long - args.t_long % args.stride):
        raise ValueError("real mode needs a near window between the paired lengths and positive slots/stride")
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("real mode requires CUDA BF16 support on GPU")
    trainer_dir = str(Path(args.trainer_dir or Path(__file__).parent).resolve())
    if trainer_dir not in sys.path:
        sys.path.insert(0, trainer_dir)
    adapter = importlib.import_module("df2_colab_trainer")
    root = Path(args.shards_dir) if args.shards_dir else None
    if root and not (root / "manifest.json").is_file():
        raise ValueError(f"{root}: missing BIFOCAL manifest.json, use --capture-dir to write QSA captures")
    metadata = json.loads((root / "manifest.json").read_text()) if root else None
    if metadata is not None:
        if (metadata.get("format") != SHARD_FORMAT or metadata["stride"] != args.stride
                or (metadata["t_short"], metadata["t_long"]) != (args.t_short, args.t_long)
                or (args.target_layer is not None and args.target_layer != metadata["target_layer"])):
            raise ValueError("BIFOCAL shard format, lengths, QSA layer or refresh stride disagree with the run")
    target_spec = args.target_model or metadata["target_model"]
    spec = args.drafter_gguf or args.drafter_hf or target_spec
    init, df2 = None, None
    if args.drafter_gguf or args.drafter_hf:
        if args.drafter_gguf and "::" in spec:
            from huggingface_hub import hf_hub_download
            repo, filename = spec.split("::", 1)
            source = hf_hub_download(repo, filename)
        else:
            source = spec
        if args.drafter_gguf and (source.endswith(".gguf") and not Path(source).is_file()):
            raise ValueError(f"drafter GGUF does not exist: {source}")
        # A source-keyed cache avoids mixing downloaded weights from different checkpoints.
        cache = Path(args.cache_dir) / hashlib.sha256(source.encode()).hexdigest()[:16]
        if args.drafter_gguf:
            init = adapter.load_or_capture_warm_start(source, cache, block_size=BLOCK + 1)
        else:
            source_dir = Path(source)
            if not source_dir.is_dir():
                from huggingface_hub import snapshot_download
                source_dir = Path(snapshot_download(source, allow_patterns=["*.json", "*.safetensors"]))
            config = json.loads((source_dir / "config.json").read_text())
            if "dflash_config" in config:
                init = adapter.load_or_capture_warm_start(str(source_dir), cache, block_size=BLOCK + 1)
            elif spec != target_spec:
                spec = str(source_dir)
        if init is not None:
            adapter.df2_dir()
            from df2_model import DF2Config
            try:
                df2 = DF2Config.from_hf(json.loads((init / "config.json").read_text()))
            except KeyError as exc:
                try:
                    profile = adapter.profile_name_for((metadata or {}).get("target_model", target_spec))
                except adapter.cc.GateError:
                    raise ValueError(f"{init}: missing DF2 geometry field {exc}") from exc
                df2 = adapter.config_for(adapter.load_profile(profile), init, block_size=BLOCK + 1)
            df2.sliding_window = args.near_window
            if metadata is not None and metadata["taps"] != list(df2.target_layer_ids):
                raise ValueError("BIFOCAL shard taps disagree with the DF2 checkpoint")

    if df2 is not None:
        # Load the DF2 core before the target, so auto-placement sees its GPU allocation.
        emb, out = adapter.load_frozen_embeddings(target_spec, df2.vocab_size, df2.hidden_size)
        core = adapter.build_drafter(df2, init, emb, out).to(device=device, dtype=DTYPE)
        del emb, out
        head = core.lm_head
    target, tokenizer = (None, None) if root else adapter.load_target_model(target_spec, args.device)
    if target is not None:
        target.eval().requires_grad_(False)
    if df2 is None:
        if spec == target_spec and target is not None:
            core = target
        else:
            core, draft_tokenizer = adapter.load_target_model(spec, args.device)
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(target_spec, trust_remote_code=True)
            if draft_tokenizer.get_vocab() != tokenizer.get_vocab():
                raise ValueError("HF target and drafter must share token IDs")
        head = core.get_output_embeddings().weight
        if head.is_meta:
            _, head = adapter._hf_partial_embeddings(spec)
    data = RealShards(root, metadata) if root else RealCapture(adapter, target, tokenizer, target_spec, df2, args)
    n_kv, group, dim, scale = data.metadata["geometry"]
    drafter = RealBifocalDrafter(core, head, data, args.drafter_hf or args.drafter_gguf or spec, df2, args)
    residual = BifocalAnchorResidual(n_kv, group, dim, head.shape[1], scale).to(device)
    return drafter, residual


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--smoke", action="store_true", help="mandatory 20 train + 10 eval steps")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--eval-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--t-short", type=int, default=1536)
    ap.add_argument("--t-long", type=int, default=4096)
    ap.add_argument("--near-window", type=int, default=NEAR_WINDOW)
    ap.add_argument("--far-slots", type=int, default=FAR_SLOTS)
    ap.add_argument("--stride", type=int, default=REFRESH_STRIDE)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--cu-per-hour", type=float, default=1.0, help="assumed CU burn rate; verify on the Colab runtime")
    ap.add_argument("--drive-dir")
    ap.add_argument("--ckpt-every", type=int, default=10)
    draft = ap.add_mutually_exclusive_group()
    draft.add_argument("--drafter-gguf", help="local file, Hub BF16 GGUF repo, or repo::filename")
    draft.add_argument("--drafter-hf", help="local or Hub DF2 checkpoint or compatible HF causal LM")
    ap.add_argument("--target-model", help="Qwen HF repo or local model; reused when no drafter is given")
    ap.add_argument("--target-layer", type=int, help="override the default last QSA/full-attention layer")
    ap.add_argument("--shards-dir", help="replay BIFOCAL train/val captures from this directory")
    ap.add_argument("--capture-dir", help="cache online target captures for later replay")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "bifocal-df2"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trainer-dir")
    ap.add_argument("--out-dir", default="bifocal_out")
    ap.add_argument("--out-tar")
    args = ap.parse_args(argv)
    r = run(args)
    print("[summary] " + json.dumps({"long_AL_B16": [r["pre"]["long"]["AL_B16"], r["post"]["long"]["AL_B16"]],
                                      "short_AL_B16": [r["pre"]["short"]["AL_B16"], r["post"]["short"]["AL_B16"]],
                                      "cu_est": r["cu_est"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
