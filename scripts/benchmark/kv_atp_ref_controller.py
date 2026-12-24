"""CPU reference for Adaptive Top-p (ATP) KV eviction + sibling baselines.

Offline, numpy-only. Specs: intake-4512 (ATP), intake-4538 (Value-Norm / VATP),
intake-4539 (Ada-KV). All methods consume the identical ``Trace``.

Trace layout: attn [L, H, Q, T] post-softmax probe attention (Q probe queries
taken from the *context* tail, never from the user question), values [L, H, T, D].
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "kv-atp-ref-receipt/v1"
METHODS = ("atp", "value_norm", "adakv_topb", "uniform")


class LeakageError(AssertionError):
    """Raised when compression could observe the query."""


@dataclass(frozen=True)
class Trace:
    attn: np.ndarray
    values: np.ndarray
    context_ids: np.ndarray

    @property
    def dims(self):
        L, H, _, T = self.attn.shape
        return L, H, T

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.attn, self.values, self.context_ids):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def synth_trace(L=8, H=4, Q=8, T=256, D=16, seed=0, peaked=False) -> Trace:
    r = np.random.default_rng(seed)
    if peaked:  # few hot tokens, shared across layers/heads/queries -> high C and S
        logits = r.standard_normal((L, H, Q, T)) * 0.3
        hot = r.choice(T // 2, size=max(T // 20, 2), replace=False)
        logits[..., hot] += 6.0
        e = np.exp(logits - logits.max(-1, keepdims=True))
        attn = e / e.sum(-1, keepdims=True)
        values = r.standard_normal((L, H, T, D)) * r.uniform(0.5, 1.5, (L, H, T, 1))
        return Trace(attn, values, r.integers(0, 32000, T))
    logits = r.standard_normal((L, H, Q, T)) * 1.5
    hot = r.choice(T, size=T // 16, replace=False)
    logits[..., hot] += 3.0
    logits[..., :4] += 4.0
    e = np.exp(logits - logits.max(-1, keepdims=True))
    attn = e / e.sum(-1, keepdims=True)
    values = r.standard_normal((L, H, T, D)) * r.uniform(0.2, 2.0, (L, H, T, 1))
    return Trace(attn, values, r.integers(0, 32000, T))


def _mask_from_idx(T, idx):
    m = np.zeros(T, bool)
    m[np.asarray(idx, int)] = True
    return m


def _protected(T, window, sink=0):
    m = np.zeros(T, bool)
    if window:
        m[max(T - window, 0):] = True
    if sink:
        m[:sink] = True
    return m


# ------------------------------------------------------------------ ATP
@dataclass
class ATPConfig:
    cap: float = 0.5
    gamma: float = 0.7
    window: int = 128
    floor: float = 0.10
    bypass_layers: int = 2
    smooth: int = 7
    n_kv_heads: int | None = None


def _avgpool(x, k):
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def _above_uniform(p):
    return p > 1.0 / len(p)


def atp_layer_stats(attn_l, n_prunable):
    """Summed probe distribution over (heads, queries), prefix-restricted, renormalized."""
    p = attn_l[..., :n_prunable].sum(axis=(0, 1))
    return p / max(p.sum(), 1e-30)


def atp_token_score(trace, li, n_pre, smooth, n_kv_heads=None):
    """Path B: max-over-probes attention * value L1, max within GQA group, mean over groups,
    avg-pooled, normalized over the prunable prefix."""
    a = trace.attn[li][..., :n_pre]
    H = a.shape[0]
    g = n_kv_heads or H
    s = a.max(axis=1) * np.abs(trace.values[li][:, :n_pre]).sum(-1)  # [H, n_pre]
    s = s.reshape(g, H // g, n_pre).max(axis=1).mean(axis=0)
    s = _avgpool(s, smooth)
    return s / max(s.sum(), 1e-30)


def log_norm_entropy(p):
    n = len(p)
    if n <= 1:
        return 0.0
    q = p[p > 0]
    return float(-(q * np.log(q)).sum() / np.log(n))


def jaccard(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def atp_select(trace: Trace, cfg: ATPConfig):
    """Returns keep [L,T] bool (shared across heads) and per-layer info."""
    L, _, T = trace.dims
    cap_tok = int(np.floor(cfg.cap * T))
    fallback = cfg.window >= cap_tok
    window = min(cfg.window, cap_tok) if fallback else cfg.window
    n_pre = T - window
    keep = np.zeros((L, T), bool)
    info = []
    prev_set = None
    for li in range(L):
        prot = _protected(T, window)
        budget = cap_tok - window  # prunable slots under hard cap
        d = {"layer": li, "tau": None, "S": None, "C": None, "fallback_window_clamp": fallback}
        if n_pre <= 0 or budget <= 0:
            keep[li] = prot
            info.append(d)
            continue
        p = atp_layer_stats(trace.attn[li], n_pre)
        cur = _above_uniform(p)
        score = atp_token_score(trace, li, n_pre, cfg.smooth, cfg.n_kv_heads)
        if li < cfg.bypass_layers:
            k = budget
        else:
            C = 1.0 - log_norm_entropy(p)
            S = jaccard(cur, prev_set) if prev_set is not None else 0.0
            tau = 1.0 - cfg.gamma * S * C
            order = np.argsort(-score, kind="stable")
            k = int(np.searchsorted(np.cumsum(score[order]), tau) + 1)
            floor_frac = cfg.floor if cfg.cap > 0.1 else min(cfg.floor, 0.05)
            k = min(max(k, int(np.ceil(floor_frac * n_pre))), budget)
            d.update(tau=float(tau), S=S, C=float(C))
        order = np.argsort(-score, kind="stable")
        keep[li] = prot | _mask_from_idx(T, order[:k]) if k else prot
        prev_set = cur
        info.append(d)
    return keep, info


# ---------------------------------------------------------------- baselines
def _head_scores(trace, li, vnorm):
    s = trace.attn[li].max(axis=1)  # [H,T] max over probes
    if vnorm:
        s = s * np.abs(trace.values[li]).sum(-1)
    return s


def _topk_mask(score, k, prot):
    H, T = score.shape
    out = np.tile(prot, (H, 1))
    for h in range(H):
        free = k - int(prot.sum())
        if free > 0:
            sc = np.where(prot, -np.inf, score[h])
            out[h, np.argsort(-sc, kind="stable")[:free]] = True
    return out


def uniform_select(trace, budget_per_layer, window=32, sink=4, vnorm=False):
    """Per-head Top-k with equal k per head. budget_per_layer: int or [L] totals over heads."""
    L, H, T = trace.dims
    b = np.broadcast_to(np.asarray(budget_per_layer), (L,))
    prot = _protected(T, window, sink)
    return np.stack([_topk_mask(_head_scores(trace, li, vnorm), int(b[li]) // H, prot)
                     for li in range(L)])


def value_norm_select(trace, cap=0.5, window=32, sink=4):
    L, H, T = trace.dims
    k = int(cap * T) * H
    return uniform_select(trace, np.full(L, k), window, sink, vnorm=True)


def adakv_select(trace, budget_per_layer, window=32, sink=4, alpha=0.0):
    """Layer-wide global Top-B over concatenated (head,pos) scores (Ada-KV Alg.1)."""
    L, H, T = trace.dims
    b = np.broadcast_to(np.asarray(budget_per_layer), (L,))
    prot = _protected(T, window, sink)
    out = np.zeros((L, H, T), bool)
    for li in range(L):
        s = _head_scores(trace, li, False)
        m = np.tile(prot, (H, 1))
        free = int(b[li]) - int(m.sum())
        if free > 0:
            s = np.where(m, -np.inf, s)
            k0 = int(alpha * free / H)
            for h in range(H):  # uniform safeguard
                m[h, np.argsort(-s[h], kind="stable")[:k0]] = True
            s = np.where(m, -np.inf, s)
            rest = free - k0 * H
            flat = np.argsort(-s.ravel(), kind="stable")[:rest]
            m.ravel()[flat] = True
        out[li] = m
    return out


# -------------------------------------------------------------- protocol
class BlindContextProtocol:
    """compress(context) strictly before present_query(query); no query in compressor input."""

    def __init__(self):
        self.events: list[str] = []
        self._query = None
        self._ctx_digest = None

    def compress(self, trace: Trace, fn):
        if self._query is not None:
            raise LeakageError("compress() called after query presentation")
        self._ctx_digest = trace.digest()
        out = fn(trace)  # fn only receives the context-only trace
        self.events.append("compress")
        return out

    def present_query(self, query_ids):
        if "compress" not in self.events:
            raise LeakageError("query presented before compression")
        self._query = np.asarray(query_ids)
        self.events.append("query")

    def assert_blind(self, trace: Trace):
        if self.events[:2] != ["compress", "query"]:
            raise LeakageError(f"bad event order {self.events}")
        if trace.digest() != self._ctx_digest:
            raise LeakageError("trace mutated after compression")
        q = self._query
        c = trace.context_ids
        if len(q) and any(np.array_equal(c[i:i + len(q)], q) for i in range(len(c) - len(q) + 1)):
            raise LeakageError("query tokens appear inside compressor-visible context")
        return True


# ---------------------------------------------------------------- receipt
def _acct(keep, nominal_per_layer_entries, T, H):
    k = np.asarray(keep)
    if k.ndim == 2:
        k = np.broadcast_to(k[:, None, :], (k.shape[0], H, T))
    ret = k.sum(axis=(1, 2))
    nom = np.broadcast_to(np.asarray(nominal_per_layer_entries), ret.shape)
    full = H * T
    return {
        "nominal_cap_entries": int(nom.sum()),
        "effective_retained_entries": int(ret.sum()),
        "full_entries": int(full * len(ret)),
        "nominal_ratio": float(nom.sum() / (full * len(ret))),
        "effective_ratio": float(ret.sum() / (full * len(ret))),
        "per_layer_retained": [int(x) for x in ret],
        "max_layer_over_cap": int(max(0, (ret - nom).max())),
    }


def build_receipt(trace: Trace, cap=0.5, atp_cfg: ATPConfig | None = None, window=32):
    L, H, T = trace.dims
    proto = BlindContextProtocol()
    cfg = atp_cfg or ATPConfig(cap=cap, window=min(window, int(cap * T) // 2))
    nominal = np.full(L, int(cap * T) * H)
    atp_keep, info = proto.compress(trace, lambda t: atp_select(t, cfg))
    proto.present_query(np.array([-1, -2, -3]))
    proto.assert_blind(trace)
    atp_ret = np.broadcast_to(atp_keep[:, None, :], (L, H, T)).sum(axis=(1, 2))
    iso = {
        "atp": atp_keep,
        "value_norm": value_norm_select(trace, cap, window),
        "adakv_topb": adakv_select(trace, nominal, window),
        "uniform": uniform_select(trace, nominal, window),
    }
    # matched-retention: every sibling gets ATP's per-layer effective retained budget
    matched = {
        "value_norm": uniform_select(trace, atp_ret, window, vnorm=True),
        "adakv_topb": adakv_select(trace, atp_ret, window),
        "uniform": uniform_select(trace, atp_ret, window),
    }
    nominal_by = {m: nominal for m in METHODS}
    receipt = {
        "schema": SCHEMA_VERSION,
        "trace_sha256": trace.digest(),
        "dims": {"L": L, "H": H, "T": T},
        "cap": cap,
        "protocol": {"blind_context": True, "events": proto.events, "query_leakage": 0},
        "iso_cap": {m: _acct(iso[m], nominal_by[m], T, H) for m in METHODS},
        "matched_retention": {
            "reference": "atp",
            "per_layer_target": [int(x) for x in atp_ret],
            **{m: _acct(matched[m], atp_ret, T, H) for m in matched},
            "atp": _acct(atp_keep, atp_ret, T, H),
        },
        "atp_layers": info,
    }
    validate_receipt(receipt)
    return receipt


def validate_receipt(r):
    for k in ("schema", "trace_sha256", "dims", "cap", "protocol", "iso_cap",
              "matched_retention", "atp_layers"):
        if k not in r:
            raise ValueError(f"missing {k}")
    if r["protocol"].get("query_leakage") != 0 or not r["protocol"].get("blind_context"):
        raise ValueError("protocol violation")
    need = {"nominal_cap_entries", "effective_retained_entries", "full_entries",
            "nominal_ratio", "effective_ratio", "per_layer_retained", "max_layer_over_cap"}
    for m in METHODS:
        if not need <= set(r["iso_cap"][m]):
            raise ValueError(f"iso_cap.{m} incomplete")
    for m in ("atp", "value_norm", "adakv_topb", "uniform"):
        if not need <= set(r["matched_retention"][m]):
            raise ValueError(f"matched_retention.{m} incomplete")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/kv-atp-ref-20261224/atp_ref_receipt.json")
    ap.add_argument("--cap", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rec = build_receipt(synth_trace(seed=a.seed, peaked=True), cap=a.cap)
    s = json.dumps(rec, indent=1)
    assert len(s) < 100_000
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(s)
    print(f"wrote {a.out} ({len(s)} bytes)")


if __name__ == "__main__":
    main()
