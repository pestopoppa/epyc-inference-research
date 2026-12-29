#!/usr/bin/env python3
"""COLAB-TORCHSPEC-V2-DF2-REPLAY-PILOT-1 (cap <= 3 G4-h / <= 38 CU).

Capture-once immutable hidden-state replay + TorchSpec-v2 anchor sampling for a
2-layer DFlash2-style parallel block drafter (block_size=8, fc_norm=True).

Import time: stdlib + numpy only.  torch / transformers / datasets are imported
lazily inside GPU/train functions so unit tests and ``--dry-run`` run anywhere.

Anchor semantics (TorchSpec v2 ``anchors.py``):
  * ``adjacent``: i eligible iff loss_mask[i]==1 and loss_mask[i+1]==1.
  * ``window``  : i eligible iff any loss_mask in [i+1, min(L, i+block_size)).
  * ``random_wrapped_buggy`` reproduces intake-5043 (wrap-around ranks emitted
    unsorted); ``random_fixed`` wraps, gathers, then sorts ascending while
    keeping keep_mask association.

MAL definition (teacher-forced on the cached sequence): draft token j is
accepted iff it equals the target greedy token g_j = argmax lm_head(final[i+j-1]),
all earlier draft tokens were accepted *and* equal the cached data token (so the
cached context is exactly the speculative context).  MAL = 1 + mean accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import struct
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

TASK_ID = "COLAB-TORCHSPEC-V2-DF2-REPLAY-PILOT-1"
RESULT_JSON = f"{TASK_ID}.json"
SCHEMA_VERSION = 1
EPOCH_SCHEDULE_VERSION = "epoch_schedule/v1"
ARMS = ("dense", "strided", "fixed_epoch0")
SCHEDULES = ("dense", "strided", "random_fixed", "random_wrapped_buggy")
MAX_SEQ_LEN = 512


# --------------------------------------------------------------------------
# anchors.py (TorchSpec v2 exact operations)
# --------------------------------------------------------------------------
def eligible_anchor_positions(loss_mask, rule: str = "adjacent", block_size: int = 8) -> np.ndarray:
    """Return ascending int64 positions eligible as draft anchors."""
    m = (np.asarray(loss_mask).reshape(-1) != 0).astype(np.int64)
    n = m.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if rule == "adjacent":
        ok = np.zeros(n, dtype=bool)
        ok[:-1] = (m[:-1] == 1) & (m[1:] == 1)
    elif rule == "window":
        csum = np.concatenate([[0], np.cumsum(m)])
        idx = np.arange(n)
        lo = np.minimum(idx + 1, n)
        hi = np.minimum(n, idx + block_size)
        ok = (csum[np.maximum(hi, lo)] - csum[lo]) > 0
    else:
        raise ValueError(f"unknown anchor rule {rule!r}")
    return np.nonzero(ok)[0].astype(np.int64)


def _wrapped_ranks(n: int, k: int, phase: int) -> np.ndarray:
    stride = max(1, n // k)
    return (phase + np.arange(k) * stride) % n


def sample_anchors(eligible, cap: int, schedule: str = "dense", epoch: int = 0, seed: int = 0, phase=None):
    """Pick <= cap anchors. Returns (anchors[cap] int64, keep_mask[cap] bool)."""
    elig = np.asarray(eligible, dtype=np.int64).reshape(-1)
    anchors = np.zeros(cap, dtype=np.int64)
    keep = np.zeros(cap, dtype=bool)
    n = elig.shape[0]
    if n == 0 or cap <= 0:
        return anchors, keep
    k = min(cap, n)
    if schedule == "dense":
        start = (epoch * k) % (n - k + 1) if n > k else 0
        ranks = start + np.arange(k)
    elif schedule == "strided":
        stride = max(1, n // k)
        span = (k - 1) * stride + 1
        slack = n - span
        ph = epoch % stride
        off = (slack // 2 + ph) % (slack + 1)
        ranks = off + np.arange(k) * stride
    elif schedule in ("random_wrapped_buggy", "random_fixed"):
        if phase is None:
            phase = int(np.random.RandomState((seed * 1_000_003 + epoch) % (2**32)).randint(0, n))
        ranks = _wrapped_ranks(n, k, int(phase))
        if schedule == "random_fixed":
            ranks = np.sort(ranks)  # sort ranks == sort gathered anchors (elig ascending)
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    anchors[:k] = elig[ranks]
    keep[:k] = True
    return anchors, keep


def trim_anchor_budget(anchors, keep_mask, bucket_size: int = 8):
    """Trim trailing empty slots, keeping a bucket-aligned prefix covering all valid slots."""
    anchors = np.asarray(anchors)
    keep = np.asarray(keep_mask, dtype=bool)
    cap = anchors.shape[0]
    nz = np.nonzero(keep)[0]
    extent = int(nz[-1]) + 1 if nz.size else 0
    new_len = min(cap, max(bucket_size, math.ceil(extent / bucket_size) * bucket_size))
    return anchors[:new_len].copy(), keep[:new_len].copy()


# --------------------------------------------------------------------------
# Template token-ID / loss-mask parity verifier
# --------------------------------------------------------------------------
def _render(tok, msgs, gen=False) -> str:
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)


def _path_full(tok, msgs):
    """Path A: full render -> one tokenization; mask from char spans via offsets."""
    full = _render(tok, msgs)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            start = len(_render(tok, msgs[:i], gen=True)) if i else len(_render(tok, [], gen=True))
            spans.append((start, len(_render(tok, msgs[: i + 1]))))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    mask = []
    for s, _e in enc["offset_mapping"]:
        mask.append(int(any(a <= s < b for a, b in spans)))
    return ids, mask


def _path_prefix_diff(tok, msgs):
    """Path B: per-turn prefix-diff segments tokenized independently."""
    ids, mask, prev = [], [], ""
    violations = 0
    for i, m in enumerate(msgs):
        cur = _render(tok, msgs[: i + 1])
        if not cur.startswith(prev):
            violations += 1
            seg_all = cur
        else:
            seg_all = cur[len(prev) :]
        if m["role"] == "assistant":
            gp = _render(tok, msgs[:i], gen=True) if i else _render(tok, [], gen=True)
            head = gp[len(prev) :] if gp.startswith(prev) else ""
            body = seg_all.removeprefix(head)
            h = tok(head, add_special_tokens=False)["input_ids"] if head else []
            b = tok(body, add_special_tokens=False)["input_ids"] if body else []
            ids += list(h) + list(b)
            mask += [0] * len(h) + [1] * len(b)
        else:
            t = tok(seg_all, add_special_tokens=False)["input_ids"] if seg_all else []
            ids += list(t)
            mask += [0] * len(t)
        prev = cur
    return ids, mask, violations


def build_ids_and_mask(conversation, tokenizer):
    """Canonical (ids, loss_mask) for training: the full-render path."""
    return _path_full(tokenizer, conversation)


def verify_template_mask_parity(conversations, tokenizer, strict: bool = False) -> dict:
    """Compare Path A (full render) vs Path B (turn prefix-diff). 0 mismatches expected."""
    tok_mm = mask_mm = viol = 0
    per_conv = []
    for conv in conversations:
        ia, ma = _path_full(tokenizer, conv)
        ib, mb, v = _path_prefix_diff(tokenizer, conv)
        n = max(len(ia), len(ib))
        tm = sum(1 for j in range(n) if j >= len(ia) or j >= len(ib) or ia[j] != ib[j])
        mm = sum(1 for j in range(n) if j >= len(ma) or j >= len(mb) or ma[j] != mb[j])
        tok_mm += tm
        mask_mm += mm
        viol += v
        per_conv.append({"len_a": len(ia), "len_b": len(ib), "token_mismatch": tm, "mask_mismatch": mm})
    out = {
        "n_conversations": len(conversations),
        "token_mismatches": tok_mm,
        "mask_mismatches": mask_mm,
        "prefix_violations": viol,
        "ok": tok_mm == 0 and mask_mm == 0 and viol == 0,
        "per_conversation": per_conv,
    }
    if strict and not out["ok"]:
        raise AssertionError(f"template parity failed: {tok_mm} token / {mask_mm} mask mismatches")
    return out


class ToyTokenizer:
    """Char-level ChatML-like tokenizer for offline tests/--dry-run.

    ``merge_boundary=True`` merges "\\n<" into one token, emulating a BPE merge that
    straddles turn boundaries (the failure mode the verifier must detect).
    """

    MERGED = 0x110000

    def __init__(self, merge_boundary: bool = False):
        self.merge_boundary = merge_boundary

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = []
        for m in msgs:
            c = m.get("content") or ""
            for tc in m.get("tool_calls") or []:
                c += "<tool_call>" + json.dumps(tc, ensure_ascii=False, sort_keys=True) + "</tool_call>"
            out.append(f"<|im_start|>{m['role']}\n{c}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offs, i = [], [], 0
        while i < len(text):
            if self.merge_boundary and text[i] == "\n" and i + 1 < len(text) and text[i + 1] == "<":
                ids.append(self.MERGED)
                offs.append((i, i + 2))
                i += 2
            else:
                ids.append(ord(text[i]))
                offs.append((i, i + 1))
                i += 1
        d = {"input_ids": ids}
        if return_offsets_mapping:
            d["offset_mapping"] = offs
        return d


def parity_probe_conversations():
    return [
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ],
        [
            {"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "w", "arguments": {"c": "Paris"}}}]},
            {"role": "tool", "content": "18C"},
            {"role": "assistant", "content": "It is 18C."},
        ],
        [{"role": "user", "content": "你好 😀 ñ"}, {"role": "assistant", "content": "Привет — ¡hola! 🌍"}],
    ]


# --------------------------------------------------------------------------
# Checksums + capture-once immutable ReplayStore
# --------------------------------------------------------------------------
def _make_crc32c_table():
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t.append(c)
    return t


_CRC32C_TABLE = _make_crc32c_table()


def _crc32c_py(b, crc: int = 0) -> int:
    """Pure-Python table-driven CRC32C (Castagnoli, reflected poly 0x82F63B78)."""
    c = crc ^ 0xFFFFFFFF
    tb = _CRC32C_TABLE
    for x in bytes(b):
        c = tb[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _pick_checksum():
    """Always true CRC32C: google_crc32c, then crc32c, then pure Python."""
    try:
        import google_crc32c as _g  # type: ignore

        return "crc32c", lambda b: _g.value(bytes(b)) & 0xFFFFFFFF
    except ImportError:
        pass
    try:
        import crc32c as _c  # type: ignore

        return "crc32c", lambda b: _c.crc32c(bytes(b)) & 0xFFFFFFFF
    except ImportError:
        return "crc32c", _crc32c_py


_CRC_FUNCS = {}


def checksum_fn(algo: str):
    if algo == "crc32-zlib":  # legacy read-only support
        return lambda b: zlib.crc32(b) & 0xFFFFFFFF
    name, fn = _pick_checksum()
    if algo != name:
        raise RuntimeError(f"unknown shard checksum algo {algo!r}")
    return fn


_MAGIC = b"TSRPLY01"


class ReplayCorruptionError(RuntimeError):
    pass


class ReplayStore:
    """Immutable framed shards: MAGIC | u32 hdr_len | json hdr | payload arrays.

    Each array carries an independent checksum in the header; the header itself is
    checksummed in a trailing u32. Written once (atomic rename, read-only mode).
    """

    def __init__(self, root, meta=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.algo, self._crc = _pick_checksum()
        self.meta = {
            "zero_resampling": True,
            "epoch_schedule": EPOCH_SCHEDULE_VERSION,
            "checksum_algo": self.algo,
            **(meta or {}),
        }
        self.timings = {"capture_P": None, "capture_target_fwd": None, "epochs": {}}

    def shard_path(self, name) -> Path:
        return self.root / f"shard_{name}.bin"

    def write_shard(self, name, arrays: dict, extra=None) -> Path:
        path = self.shard_path(name)
        if path.exists():
            raise FileExistsError(f"{path} already captured (store is immutable)")
        entries, blobs, off = [], [], 0
        for k, a in arrays.items():
            a = np.ascontiguousarray(a)
            raw = a.tobytes()
            entries.append({"name": k, "dtype": a.dtype.str, "shape": list(a.shape), "offset": off, "nbytes": len(raw), "crc": self._crc(raw)})
            blobs.append(raw)
            off += len(raw)
        hdr = json.dumps({"meta": self.meta, "extra": extra or {}, "algo": self.algo, "arrays": entries}, sort_keys=True).encode()
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(_MAGIC + struct.pack("<I", len(hdr)) + hdr + struct.pack("<I", self._crc(hdr)))
            f.writelines(blobs)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o444)
        return path

    def read_shard(self, name):
        data = self.shard_path(name).read_bytes()
        if data[:8] != _MAGIC:
            raise ReplayCorruptionError("bad magic")
        (hl,) = struct.unpack("<I", data[8:12])
        hdr = data[12 : 12 + hl]
        (hcrc,) = struct.unpack("<I", data[12 + hl : 16 + hl])
        body = 16 + hl
        try:
            h = json.loads(hdr)
            crc = checksum_fn(h["algo"])
        except (ValueError, KeyError) as e:
            raise ReplayCorruptionError(f"bad header: {e}") from e
        if crc(hdr) != hcrc:
            raise ReplayCorruptionError("header checksum mismatch")
        out = {}
        for e in h["arrays"]:
            raw = data[body + e["offset"] : body + e["offset"] + e["nbytes"]]
            if len(raw) != e["nbytes"] or crc(raw) != e["crc"]:
                raise ReplayCorruptionError(f"array {e['name']} checksum mismatch in {name}")
            out[e["name"]] = np.frombuffer(raw, dtype=np.dtype(e["dtype"])).reshape(e["shape"])
        return out, h["extra"], h["meta"]

    # ---- timing ----
    def record_capture(self, total_s, target_fwd_s):
        self.timings["capture_P"] = float(total_s)
        self.timings["capture_target_fwd"] = float(target_fwd_s)

    def record_epoch(self, epoch, seconds):
        self.timings["epochs"][int(epoch)] = float(seconds)

    def speedups(self) -> dict:
        """P = capture; R_e = replay epoch e (1-indexed); S = online epoch = target_fwd + R_1."""
        t = self.timings
        P, ep = t["capture_P"], t["epochs"]
        r1, r2 = ep.get(1), ep.get(2)
        out = {"P": P, "R_1": r1, "R_2": r2, "R_3": ep.get(3), "S": None, "capture_once_epoch2_speedup": None, "online_over_replay_epoch2": None}
        if P is None or r1 is None:
            return out
        S = t["capture_target_fwd"] + r1
        out["S"] = S
        if r2:
            out["capture_once_epoch2_speedup"] = (P + r1) / r2
            out["online_over_replay_epoch2"] = S / r2
        return out


# --------------------------------------------------------------------------
# MAL
# --------------------------------------------------------------------------
def compute_mal(draft_ids, target_greedy, data_ids, valid) -> dict:
    """All inputs [A, B]. See module docstring for acceptance semantics."""
    d, g, x = (np.asarray(a) for a in (draft_ids, target_greedy, data_ids))
    v = np.asarray(valid, dtype=bool)
    if d.size == 0:
        return {"mal": None, "n_anchors": 0, "acc_at": []}
    ok = v & (d == g)
    cont = ok & (d == x)
    pre = np.ones_like(cont)
    pre[:, 1:] = np.cumprod(cont[:, :-1], axis=1).astype(bool)
    acc = ok & pre
    return {"mal": float(1.0 + acc.sum(axis=1).mean()), "n_anchors": int(d.shape[0]), "acc_at": [float(c) for c in acc.mean(axis=0)]}


# --------------------------------------------------------------------------
# Torch-side: drafter, trainer, resume smoke (lazy torch)
# --------------------------------------------------------------------------
def make_drafter(torch, hidden, block_size=8, n_layers=2, n_heads=8, n_taps=5, fc_norm=True, ffn_mult=2):
    nn = torch.nn

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w

    class Drafter(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_size = block_size
            self.fc = nn.Linear(n_taps * hidden, hidden, bias=False)
            self.fc_norm = RMSNorm(hidden) if fc_norm else nn.Identity()
            self.pos = nn.Parameter(torch.randn(block_size, hidden) * 0.02)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(hidden, n_heads, ffn_mult * hidden, dropout=0.0, batch_first=True, norm_first=True)
                for _ in range(n_layers)
            )
            self.out_norm = RMSNorm(hidden)

        def forward(self, taps, tok_emb):
            """taps [N, n_taps, H], tok_emb [N, H] -> hidden [N, B, H]."""
            c = self.fc_norm(self.fc(taps.flatten(1)))
            x = c[:, None, :] + tok_emb[:, None, :] + self.pos[None]
            for layer in self.layers:
                x = layer(x)
            return self.out_norm(x)

    return Drafter()


def _to_float_tensor(torch, arr):
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype == torch.int16:  # bf16 bit pattern
        t = t.view(torch.bfloat16)
    return t.float()


def tensor_state_sha256(torch, model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().float().numpy().tobytes())
    return h.hexdigest()


class InMemoryData:
    """Minimal data provider (tests / smoke): seqs = list of dict(input_ids, loss_mask, hidden[T,5,H], final[T,H])."""

    def __init__(self, seqs):
        self.seqs = seqs
        self.n = len(seqs)

    def get(self, i):
        return self.seqs[i]


class StoreData:
    """Replay data read (and checksum-verified) from a ReplayStore on every access."""

    def __init__(self, store, n, prefix):
        self.store, self.n, self.prefix = store, n, prefix

    def get(self, i):
        arrs, _, _ = self.store.read_shard(f"{self.prefix}{i:05d}")
        return arrs


class DrafterTrainer:
    """Deterministic trainer over replayed hidden states; fully checkpointable."""

    def __init__(self, torch, model, embed, head, data, arm, cfg, device="cpu"):
        self.torch, self.model, self.embed, self.head = torch, model, embed, head
        self.data, self.arm, self.cfg, self.device = data, arm, cfg, device
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
        total = cfg["epochs"] * self.steps_per_epoch
        warm = max(1, int(0.05 * total))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
        )
        self.step, self.losses, self.supervised, self.epoch_seconds = 0, [], 0, {}

    @property
    def steps_per_epoch(self):
        return math.ceil(self.data.n / self.cfg["batch_size"])

    @property
    def epoch(self):
        return self.step // self.steps_per_epoch

    @property
    def cursor(self):
        return self.step % self.steps_per_epoch

    def _schedule_epoch(self, epoch):
        return ("strided", 0) if self.arm == "fixed_epoch0" else (self.arm, epoch)

    def _batch(self, step):
        torch, cfg = self.torch, self.cfg
        ep, cur = step // self.steps_per_epoch, step % self.steps_per_epoch
        order = np.random.RandomState(cfg["seed"] + ep).permutation(self.data.n)
        idxs = order[cur * cfg["batch_size"] : (cur + 1) * cfg["batch_size"]]
        sched, sep = self._schedule_epoch(ep)
        B = cfg["block_size"]
        items = []
        for i in idxs:
            s = self.data.get(int(i))
            lm = np.asarray(s["loss_mask"])
            elig = eligible_anchor_positions(lm, "adjacent", B)
            a, k = sample_anchors(elig, cfg["anchor_cap"], sched, sep, cfg["seed"] + int(i))
            a, k = trim_anchor_budget(a, k, 8)
            items.append((s, a, k, lm))
        A = max(len(it[1]) for it in items)
        taps, tok, tgt, val = [], [], [], []
        for s, a, k, lm in items:
            ids = np.asarray(s["input_ids"]).astype(np.int64)
            L = len(ids)
            ap = np.zeros(A, dtype=np.int64)
            kp = np.zeros(A, dtype=bool)
            ap[: len(a)], kp[: len(k)] = a, k
            pos = ap[:, None] + 1 + np.arange(B)[None]
            inb = pos < L
            posc = np.minimum(pos, L - 1)
            v = kp[:, None] & inb & (lm[posc] != 0)
            hid = _to_float_tensor(torch, s["hidden"])
            taps.append(hid[torch.from_numpy(ap)])
            tok.append(torch.from_numpy(ids[ap]))
            tgt.append(torch.from_numpy(ids[posc]))
            val.append(torch.from_numpy(v))
        dev = self.device
        return (torch.cat(taps).to(dev), torch.cat(tok).to(dev), torch.cat(tgt).to(dev), torch.cat(val).to(dev))

    def _loss(self, taps, tok, tgt, val):
        torch = self.torch
        with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16, enabled=bool(self.cfg.get("bf16"))):
            h = self.model(taps, self.embed[tok].float())
        hf = h.reshape(-1, h.shape[-1])
        tf_ = tgt.reshape(-1)
        parts = []
        for j in range(0, hf.shape[0], 512):  # <=512 positions: avoid GiB-scale FP32 vocab spikes
            hc = hf[j : j + 512]
            lg = (hc.float() @ self.head.float().t()) if not self.cfg.get("bf16") else (hc @ self.head.to(hc.dtype).t()).float()
            parts.append(torch.nn.functional.cross_entropy(lg, tf_[j : j + 512], reduction="none"))
        ce = torch.cat(parts).reshape(tgt.shape)
        n = val.sum().clamp(min=1)
        return (ce * val).sum() / n, int(val.sum())

    def run(self, until_step, deadline=None):
        torch = self.torch
        self.model.train()
        t0, ep0 = time.perf_counter(), self.epoch
        while self.step < until_step:
            if deadline is not None and time.time() > deadline:
                return False
            taps, tok, tgt, val = self._batch(self.step)
            loss, nv = self._loss(taps, tok, tgt, val)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.sched.step()
            self.losses.append(float(loss.item()))
            self.supervised += nv
            self.step += 1
            if self.step % self.steps_per_epoch == 0 or self.step == until_step:
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                e = (self.step - 1) // self.steps_per_epoch + 1
                self.epoch_seconds[e] = self.epoch_seconds.get(e, 0.0) + time.perf_counter() - t0
                t0 = time.perf_counter()
        del ep0
        return True

    # ---- checkpoint ----
    def save_checkpoint(self, path):
        torch = self.torch
        state = {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "losses": list(self.losses),
            "supervised": self.supervised,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def load_checkpoint(self, path):
        torch = self.torch
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.step, self.losses, self.supervised = st["step"], list(st["losses"]), st["supervised"]
        r = st["rng"]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch_cpu"])
        if r["torch_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["torch_cuda"])


def set_deterministic(torch, seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resume_smoke(torch, make_trainer, workdir, total=20, cut=10, seed=0) -> dict:
    """Continuous 1..total vs 1..cut + atomic ckpt + fresh reload + cut+1..total."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(torch, seed)
    a = make_trainer(seed)
    a.run(total)
    set_deterministic(torch, seed)
    b = make_trainer(seed)
    b.run(cut)
    ck = workdir / "resume_ckpt.pt"
    b.save_checkpoint(ck)
    del b
    c = make_trainer(seed + 999)  # different init: proves the state really restores
    c.load_checkpoint(ck)
    c.run(total)
    diff = max(
        float((p - q).abs().max())
        for p, q in zip(a.model.state_dict().values(), c.model.state_dict().values())
    )
    tol = 1e-5
    lm = max(abs(x - y) for x, y in zip(a.losses, c.losses)) if a.losses else 0.0
    if len(a.losses) != len(c.losses) or diff > 1e-5 or lm > 1e-4:
        raise RuntimeError(f"resume check FAILED: max_abs_weight_diff={diff} (<=1e-5) max_abs_loss_diff={lm} (<=1e-4)")
    return {
        "steps": total,
        "cut": cut,
        "max_abs_weight_diff": diff,
        "tolerance": tol,
        "loss_trajectory_exact": a.losses == c.losses,
        "max_abs_loss_diff": lm,
        "sha256_continuous": tensor_state_sha256(torch, a.model),
        "sha256_resumed": tensor_state_sha256(torch, c.model),
        "final_loss_continuous": a.losses[-1],
        "final_loss_resumed": c.losses[-1],
        "loss_tolerance": 1e-4,
        "pass": diff <= 1e-5 and lm <= 1e-4,
    }


def evaluate_arm(torch, model, embed, head, data, cfg, device="cpu", chunk=128) -> dict:
    """Held-out MAL, acc@1..B and CE against the real target head."""
    B = cfg["block_size"]
    model.eval()
    D, G, X, V = [], [], [], []
    ce_sum, ce_n = 0.0, 0
    with torch.no_grad():
        for i in range(data.n):
            s = data.get(i)
            ids = np.asarray(s["input_ids"]).astype(np.int64)
            lm = np.asarray(s["loss_mask"])
            L = len(ids)
            if "target_greedy" in s:
                tgt_arg = np.asarray(s["target_greedy"]).astype(np.int64)
            else:
                fin = _to_float_tensor(torch, s["final"]).to(device)
                tgt_arg = torch.cat([(fin[j : j + 512] @ head.float().t()).argmax(-1) for j in range(0, L, 512)]).cpu().numpy()
            hid = _to_float_tensor(torch, s["hidden"]).to(device)
            elig = eligible_anchor_positions(lm, "adjacent", B)
            for j in range(0, len(elig), chunk):
                a = elig[j : j + chunk]
                at = torch.from_numpy(a).to(device)
                h = model(hid[at], embed[torch.from_numpy(ids[a]).to(device)].float())
                hf = h.float().reshape(-1, h.shape[-1])
                lgs = [hf[q : q + 512] @ head.float().t() for q in range(0, hf.shape[0], 512)]
                d = torch.cat([x.argmax(-1) for x in lgs]).cpu().numpy().reshape(h.shape[:-1])
                pos = a[:, None] + 1 + np.arange(B)[None]
                inb = pos < L
                pc = np.minimum(pos, L - 1)
                v = inb & (lm[pc] != 0)
                gpos = np.minimum(a[:, None] + np.arange(B)[None], L - 1)
                D.append(d)
                G.append(tgt_arg[gpos])
                X.append(ids[pc])
                V.append(v)
                tflat = torch.from_numpy(ids[pc]).to(device).reshape(-1)
                ce = torch.cat([torch.nn.functional.cross_entropy(x, tflat[q * 512 : q * 512 + x.shape[0]], reduction="none") for q, x in enumerate(lgs)]).cpu().numpy().reshape(v.shape)
                del lgs
                ce_sum += float((ce * v).sum())
                ce_n += int(v.sum())
    r = compute_mal(np.concatenate(D), np.concatenate(G), np.concatenate(X), np.concatenate(V))
    r["ce"] = ce_sum / max(1, ce_n)
    r["n_supervised_positions"] = ce_n
    return r


# --------------------------------------------------------------------------
# GPU pipeline
# --------------------------------------------------------------------------
def _tar_atomic(out_tar, files: dict):
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(files.items()))
    files = {**files, "SHA256SUMS": sums.encode()}
    fd, tmp = tempfile.mkstemp(dir=str(out_tar.parent), suffix=".tmp")
    os.close(fd)
    with tarfile.open(tmp, "w:gz") as tf:
        for n, b in sorted(files.items()):
            ti = tarfile.TarInfo(n)
            ti.size, ti.mtime = len(b), int(time.time())
            tf.addfile(ti, io.BytesIO(b))
    os.replace(tmp, out_tar)


def pick_taps(n_layers: int, n_taps: int = 5):
    """Uniform hidden_states indices (1..n_layers-1 interior), excluding embeddings/final."""
    return [round(n_layers * (k + 1) / (n_taps + 1)) for k in range(n_taps)]


def synthetic_conversations(n: int, seed: int = 0):
    rng = random.Random(seed)
    topics = ["rivers", "chess", "sorting", "bread", "orbits", "poetry", "tides", "compilers"]
    out = []
    for i in range(n):
        t = rng.choice(topics)
        out.append([
            {"role": "user", "content": f"Question {i}: tell me something about {t}."},
            {"role": "assistant", "content": f"Here is fact {rng.randint(0, 999)} about {t}: it is widely studied and has many interesting properties."},
            {"role": "user", "content": f"Can you elaborate on {t} with example {rng.randint(0, 99)}?"},
            {"role": "assistant", "content": f"Certainly. An example regarding {t} is number {rng.randint(0, 999)}, which illustrates the core idea clearly."},
        ])
    return out


def load_conversations(load_dataset, need: int, seed: int):
    """ultrachat_200k -> gsm8k -> deterministic synthetic; always returns exactly `need`."""
    convs = []
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True).shuffle(seed=seed, buffer_size=2000)
        for ex in ds:
            msgs = ex["messages"][:4]
            if msgs and msgs[-1]["role"] == "assistant":
                convs.append(msgs)
            if len(convs) >= need:
                return convs[:need], "ultrachat_200k"
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ultrachat failed: {e!r}", file=sys.stderr)
    convs = []
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for ex in ds:
            convs.append([{"role": "user", "content": ex["question"]}, {"role": "assistant", "content": ex["answer"]}])
            if len(convs) >= need:
                return convs[:need], "openai/gsm8k"
    except Exception as e:  # noqa: BLE001
        print(f"[warn] gsm8k failed: {e!r}", file=sys.stderr)
    return synthetic_conversations(need, seed), "synthetic"


def run_pilot(args) -> dict:
    t_start = time.time()
    deadline = t_start + args.max_runtime_sec
    try:  # best-effort: hardware-accelerated CRC32C
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "google-crc32c"], check=False, timeout=120)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] crc32c install skipped: {e!r}", file=sys.stderr)
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_deterministic(torch, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    parity = verify_template_mask_parity(parity_probe_conversations(), tok)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(dev).eval()
    nl, H = model.config.num_hidden_layers, model.config.hidden_size
    taps_idx = pick_taps(nl)
    embed = model.get_input_embeddings().weight.detach()
    head = model.get_output_embeddings().weight.detach()

    need = args.n_train + args.n_val
    convs, dataset_used = load_conversations(load_dataset, need, args.seed)

    store_dir = Path(tempfile.mkdtemp(prefix="replay_store_"))
    store = ReplayStore(store_dir, {"model_id": args.model_id, "taps": taps_idx, "n_layers": nl, "hidden": H, "seed": args.seed})
    t_cap, t_fwd = time.perf_counter(), 0.0
    kept = {"t": 0, "v": 0}
    for ci, conv in enumerate(convs):
        ids, mask = build_ids_and_mask(conv, tok)
        ids, mask = ids[:MAX_SEQ_LEN], mask[:MAX_SEQ_LEN]
        is_val = ci >= args.n_train
        key = f"v{kept['v']:05d}" if is_val else f"t{kept['t']:05d}"
        with torch.no_grad():
            torch.cuda.synchronize() if dev == "cuda" else None
            f0 = time.perf_counter()
            out = model(torch.tensor([ids], device=dev), output_hidden_states=True)
            hs = out.hidden_states
            hid = torch.stack([hs[i][0] for i in taps_idx], dim=1)
            fin = hs[-1][0]
            torch.cuda.synchronize() if dev == "cuda" else None
            t_fwd += time.perf_counter() - f0
        shard = {
            "input_ids": np.asarray(ids, dtype=np.int32),
            "loss_mask": np.asarray(mask, dtype=np.int8),
            "hidden": hid.cpu().view(torch.int16).numpy(),
            "final": fin.cpu().view(torch.int16).numpy(),
        }
        if is_val:  # immutable target greedy argmax: MAL eval never reloads the target
            with torch.no_grad():
                shard["target_greedy"] = torch.cat([(fin[j : j + 512].float() @ head.float().t()).argmax(-1) for j in range(0, fin.shape[0], 512)]).cpu().numpy().astype(np.int32)
        store.write_shard(key, shard)
        kept["v" if is_val else "t"] += 1
    store.record_capture(time.perf_counter() - t_cap, t_fwd)
    # free the 4B backbone; keep only frozen embed_tokens + lm_head
    embed, head = embed.clone(), head.clone()
    del model, out, hs, hid, fin
    if dev == "cuda":
        torch.cuda.empty_cache()
    train_data = StoreData(store, kept["t"], "t")
    val_data = StoreData(store, kept["v"], "v")
    cfg = {"lr": 3e-4, "epochs": args.epochs, "batch_size": 4, "seed": args.seed, "block_size": args.block_size, "anchor_cap": args.anchor_cap, "bf16": dev == "cuda"}
    n_heads = 8 if H % 8 == 0 else 4

    def mk(init_seed, data=train_data, arm="dense"):
        torch.manual_seed(init_seed)
        m = make_drafter(torch, H, args.block_size, 2, n_heads, 5, True).to(dev)
        return DrafterTrainer(torch, m, embed, head, data, arm, cfg, dev)

    arms, truncated = {}, False
    for arm in ARMS:
        tr = mk(args.seed, arm=arm)
        ok = tr.run(args.epochs * tr.steps_per_epoch, deadline)
        res = evaluate_arm(torch, tr.model, embed, head, val_data, cfg, dev) if ok else {"mal": None}
        arms[arm] = {**res, "steps": tr.step, "supervised_positions_trained": tr.supervised, "final_train_loss": tr.losses[-1] if tr.losses else None, "epoch_seconds": tr.epoch_seconds, "complete": ok}
        if arm == "dense":
            for e, s in tr.epoch_seconds.items():
                store.record_epoch(e, s)
        truncated |= not ok
        del tr
    smoke = resume_smoke(torch, lambda s: mk(s, arm="dense"), store_dir / "smoke", 20, 10, args.seed)
    return {
        "task": TASK_ID,
        "schema": SCHEMA_VERSION,
        "model_id": args.model_id,
        "config": {**cfg, "n_train": kept["t"], "n_val": kept["v"], "dataset": dataset_used, "taps": taps_idx, "device": dev, "fc_norm": True, "drafter_layers": 2},
        "template_parity": parity,
        "store_meta": store.meta,
        "timing": store.timings,
        "speedups": store.speedups(),
        "arms": arms,
        "resume_smoke": smoke,
        "truncated": truncated,
        "runtime_sec": time.time() - t_start,
        "budget": {"cap_g4_hours": 3, "cap_cu": 38},
    }


def dry_run() -> dict:
    """Stdlib+numpy-only self-check; no GPU, no network, no torch import."""
    parity = verify_template_mask_parity(parity_probe_conversations(), ToyTokenizer(), strict=True)
    bad = verify_template_mask_parity(parity_probe_conversations(), ToyTokenizer(merge_boundary=True))
    lm = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 0])
    adj = eligible_anchor_positions(lm, "adjacent", 8)
    win = eligible_anchor_positions(lm, "window", 4)
    buggy, _kb = sample_anchors(np.arange(8), 4, "random_wrapped_buggy", phase=7)
    fixed, kf = sample_anchors(np.arange(8), 4, "random_fixed", phase=7)
    with tempfile.TemporaryDirectory() as td:
        st = ReplayStore(td)
        st.write_shard("x", {"a": np.arange(10, dtype=np.int32)})
        rt = bool((st.read_shard("x")[0]["a"] == np.arange(10)).all())
    return {
        "task": TASK_ID,
        "dry_run": True,
        "torch_imported": "torch" in sys.modules,
        "parity_ok": parity["ok"],
        "parity_detects_boundary_merge": not bad["ok"],
        "adjacent": adj.tolist(),
        "window": win.tolist(),
        "buggy_ranks": buggy.tolist(),
        "fixed_ranks": fixed.tolist(),
        "keep_fixed": kf.tolist(),
        "replay_roundtrip": rt,
        "checksum_algo": _pick_checksum()[0],
        "arms": list(ARMS),
    }


def build_parser():
    p = argparse.ArgumentParser(description=TASK_ID)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-tar", default="/content/torchspec_v2_df2_replay_out.tar.gz")
    p.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--block-size", type=int, default=8)
    p.add_argument("--anchor-cap", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-runtime-sec", type=int, default=3600)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(dry_run(), indent=2, sort_keys=True))
        return 0
    result = run_pilot(args)
    _tar_atomic(args.out_tar, {RESULT_JSON: json.dumps(result, indent=2, sort_keys=True, default=str).encode()})
    print(json.dumps({"out_tar": args.out_tar, "arms": {k: v.get("mal") for k, v in result["arms"].items()}, "resume_pass": result["resume_smoke"]["pass"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
