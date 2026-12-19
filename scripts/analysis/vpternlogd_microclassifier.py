#!/usr/bin/env python3
"""ROUTE-VPTERNLOGD-MICROCLASSIFIER-PROTO-1: clean-room LOP3 net -> Zen 5 AVX-512 vpternlogd.

Offline prototype only (never touches live routing).  Contents:

* Clean-room Python reference of a discrete 3-input logic-gate ("lop3") network.
  ``export_imm8`` uses the vpternlogd/LOP3 convention: bit ``m = 4a + 2b + c`` is
  set iff ``theta[m] > 0`` (strict).  Both known ``layers.py`` static defects are
  fixed in :func:`build_network` (see the function docstring).
* Greedy truth-table selection + coordinate descent training on thermometer bits.
* C codegen with ``_mm512_ternarylogic_epi32`` and a gcc shared-lib compiler,
  with objdump/size verification of ``vpternlogd`` presence and ``.text`` bytes.
* Exhaustive 2^12 parity proof, frozen-telemetry parity, latency benchmark and
  Stop/GO evaluation.  Receipts are JSON + Markdown.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TASK_ID = "ROUTE-VPTERNLOGD-MICROCLASSIFIER-PROTO-1"
DEFAULT_TELEMETRY = (
    "/mnt/raid0/llm/views/epyc-orchestrator-main/data/trace/uncertainty_shadow.jsonl"
)
DEFAULT_BUILD_DIR = "/mnt/raid0/llm/tmp/s2-dec19-vpternlogd"
L1I_BUDGET_BYTES = 32768
P95_GATE_US = 5.0
GCC_FLAGS = [
    "-O3",
    "-march=znver5",
    "-mavx512f",
    "-mavx512vl",
    "-mavx512bw",
    "-mavx512dq",
    "-shared",
    "-fPIC",
]
IDENTITY_IMM = {"a": 0xF0, "b": 0xCC, "c": 0xAA}
PII_RUN = re.compile(r"\d{12,19}")


# --------------------------------------------------------------------------- #
# Truth-table export
# --------------------------------------------------------------------------- #
def export_imm8(theta) -> int:
    """Export 8 logits to a vpternlogd immediate; bit m set iff theta[m] > 0.

    ``m = 4*a + 2*b + c`` with a -> dest/src1, b -> src2, c -> src3.  Strict
    comparison: 0.0 (and NaN) map to a cleared bit.
    """
    vals = list(theta)
    if len(vals) != 8:
        raise ValueError("theta must have exactly 8 entries")
    imm = 0
    for m in range(8):
        if bool(vals[m] > 0):
            imm |= 1 << m
    return imm


def theta_from_imm(imm: int) -> np.ndarray:
    """Inverse of :func:`export_imm8` (+1.0 / -1.0 logits)."""
    if not 0 <= int(imm) <= 255:
        raise ValueError("imm8 out of range")
    return np.array([1.0 if (int(imm) >> m) & 1 else -1.0 for m in range(8)])


def layer_imm8(theta: np.ndarray) -> np.ndarray:
    return np.array([export_imm8(t) for t in theta], dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Network structure
# --------------------------------------------------------------------------- #
@dataclass
class Layer:
    wa: np.ndarray
    wb: np.ndarray
    wc: np.ndarray
    theta: np.ndarray  # (n_gates, 8)

    @property
    def n_gates(self) -> int:
        return int(self.theta.shape[0])

    def table(self) -> np.ndarray:
        return (self.theta > 0).astype(np.uint8)


@dataclass
class Network:
    n_inputs: int
    num_classes: int
    votes_per_class: int
    branches: list  # list[list[Layer]]
    gather: np.ndarray | None = None  # indirect mode: flat gather -> raw input idx
    k_eff: int | None = None

    @property
    def out_per_branch(self) -> int:
        return self.num_classes * self.votes_per_class

    @property
    def n_out(self) -> int:
        return len(self.branches) * self.out_per_branch


def _pos_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _random_layer(rng, n_prev: int, n_gates: int, offset: int = 0) -> Layer:
    if n_prev < 3:
        raise ValueError("need >= 3 distinct source wires per gate")
    w = np.stack([rng.choice(n_prev, 3, replace=False) for _ in range(n_gates)]) + offset
    theta = rng.choice([-1.0, 1.0], size=(n_gates, 8))
    return Layer(w[:, 0].astype(np.int32), w[:, 1].astype(np.int32), w[:, 2].astype(np.int32), theta)


def build_network(
    n_inputs,
    num_branches,
    depth,
    width,
    num_classes,
    votes_per_class,
    mode="direct",
    k_in=None,
    active_pool=None,
    seed=0,
) -> Network:
    """Build a random-wired gate network.

    Defect 1 fix (direct depth-1): a depth-1 network *is* the output layer, so it
    allocates exactly ``num_classes * votes_per_class`` gates, regardless of
    ``width`` (the legacy code allocated ``width`` wires but declared C*V outputs).

    Defect 2 fix (indirect clipped inputs): ``k_in`` is clipped to
    ``k_eff = min(k_in, len(active_pool))`` and every flattened branch offset is
    ``b * k_eff`` (the legacy code strode by the unclipped ``k_in``).
    """
    n_inputs = _pos_int("n_inputs", n_inputs)
    num_branches = _pos_int("num_branches", num_branches)
    depth = _pos_int("depth", depth)
    width = _pos_int("width", width)
    num_classes = _pos_int("num_classes", num_classes)
    votes_per_class = _pos_int("votes_per_class", votes_per_class)
    if mode not in ("direct", "indirect"):
        raise ValueError(f"unknown mode {mode!r}")
    rng = np.random.default_rng(seed)
    cv = num_classes * votes_per_class
    gather = None
    k_eff = None
    if mode == "indirect":
        if active_pool is None:
            raise ValueError("indirect mode requires active_pool")
        pool = [int(i) for i in active_pool]
        if not pool or any(i < 0 or i >= n_inputs for i in pool):
            raise ValueError("active_pool contains invalid wire indices")
        if len(set(pool)) != len(pool):
            raise ValueError("active_pool must hold distinct wires")
        k_in = _pos_int("k_in", k_in)
        k_eff = min(k_in, len(pool))
        if k_eff < 3:
            raise ValueError("effective k_in must be >= 3 for 3-input gates")
        gather = np.concatenate(
            [np.asarray(pool)[rng.choice(len(pool), k_eff, replace=False)] for _ in range(num_branches)]
        ).astype(np.int32)
        n_first, first_stride = k_eff, k_eff
    else:
        if n_inputs < 3:
            raise ValueError("need >= 3 inputs")
        n_first, first_stride = n_inputs, 0
    widths = [width] * (depth - 1) + [cv]
    branches = []
    for b in range(num_branches):
        layers = []
        n_prev = n_first
        for li, w in enumerate(widths):
            offset = b * first_stride if (li == 0 and mode == "indirect") else 0
            layers.append(_random_layer(rng, n_prev, w, offset))
            n_prev = w
        branches.append(layers)
    net = Network(n_inputs, num_classes, votes_per_class, branches, gather, k_eff)
    validate_network(net)
    return net


def validate_network(net: Network) -> None:
    """Raise ValueError on any invalid wire index, duplicate wire or output-count mismatch."""
    cv = net.out_per_branch
    n_sig0 = net.n_inputs if net.gather is None else len(net.gather)
    if net.gather is not None:
        if net.k_eff is None or len(net.gather) != len(net.branches) * net.k_eff:
            raise ValueError("gather length != branches * k_eff")
        if net.gather.min() < 0 or net.gather.max() >= net.n_inputs:
            raise ValueError("gather index out of range")
    for b, layers in enumerate(net.branches):
        if not layers:
            raise ValueError("empty branch")
        if layers[-1].n_gates != cv:
            raise ValueError("final layer width != num_classes * votes_per_class")
        n_prev = n_sig0
        for li, layer in enumerate(layers):
            if layer.theta.shape != (layer.n_gates, 8):
                raise ValueError("theta shape")
            lo, hi = 0, n_prev
            if li == 0 and net.gather is not None:
                lo, hi = b * net.k_eff, (b + 1) * net.k_eff
            for w in (layer.wa, layer.wb, layer.wc):
                if w.min() < lo or w.max() >= hi:
                    raise ValueError("wire index outside its source range")
            if np.any(layer.wa == layer.wb) or np.any(layer.wa == layer.wc) or np.any(layer.wb == layer.wc):
                raise ValueError("gate wires must be distinct")
            n_prev = layer.n_gates


def eval_layer(sig: np.ndarray, layer: Layer) -> np.ndarray:
    idx = (
        (sig[layer.wa].astype(np.intp) << 2)
        | (sig[layer.wb].astype(np.intp) << 1)
        | sig[layer.wc].astype(np.intp)
    )
    return np.take_along_axis(layer.table(), idx, axis=1)


def forward_bits(net: Network, bits: np.ndarray) -> np.ndarray:
    """bits: (n_inputs, N) uint8 -> (n_branches * C*V, N) uint8 output bits."""
    sig0 = bits if net.gather is None else bits[net.gather]
    outs = []
    for layers in net.branches:
        sig = sig0
        for layer in layers:
            sig = eval_layer(sig, layer)
        outs.append(sig)
    return np.concatenate(outs, axis=0)


def votes_from_out(net: Network, out: np.ndarray) -> np.ndarray:
    """(n_out, N) -> integer votes (N, C)."""
    c, v = net.num_classes, net.votes_per_class
    r = out.reshape(len(net.branches), c, v, -1).astype(np.int32)
    return r.sum(axis=(0, 2)).T


def decide(votes: np.ndarray):
    """Strict-greater argmax (ties keep earlier class) and top1-top2 vote margin."""
    pred = np.argmax(votes, axis=1)  # numpy argmax returns first max
    top1 = votes[np.arange(len(votes)), pred]
    masked = votes.copy()
    masked[np.arange(len(votes)), pred] = np.iinfo(np.int32).min
    return pred.astype(np.int32), (top1 - masked.max(axis=1)).astype(np.int32)


def apply_margin_fallback(pred, margin, fallback_pred, margin_threshold):
    """Use incumbent prediction whenever margin < margin_threshold."""
    use_net = margin >= margin_threshold
    return np.where(use_net, pred, fallback_pred), use_net


def calibrate_margin_threshold(pred, margin, fallback_pred, y):
    """Pick the smallest threshold maximizing hybrid accuracy on calibration data."""
    best_thr, best_acc = 0, -1.0
    for thr in range(0, int(margin.max()) + 2):
        hyb, _ = apply_margin_fallback(pred, margin, fallback_pred, thr)
        acc = float(np.mean(hyb == y))
        if acc > best_acc + 1e-12:
            best_thr, best_acc = thr, acc
    return best_thr, best_acc


# --------------------------------------------------------------------------- #
# Exhaustive test networks (k = 12 inputs)
# --------------------------------------------------------------------------- #
def _set_imm(layer: Layer, imms) -> None:
    layer.theta = np.stack([theta_from_imm(i) for i in imms])


def build_exhaustive_networks(k: int = 12, seed: int = 7) -> dict:
    """Three k-input networks whose gates enumerate all 256 immediates."""
    out = {}
    # multi-layer direct: two layers each enumerate imm 0..255, then a vote layer
    net = build_network(k, 2, 3, 256, 4, 2, "direct", seed=seed)
    for b, layers in enumerate(net.branches):
        _set_imm(layers[0], [(i + 85 * b) % 256 for i in range(256)])
        _set_imm(layers[1], [255 - ((i * 7 + b) % 256) for i in range(256)])
    out["multilayer_direct"] = net
    # depth-1 direct with a deliberately mismatched width (Defect 1 path)
    net = build_network(k, 1, 1, 9, 16, 16, "direct", seed=seed + 1)
    _set_imm(net.branches[0][0], list(range(256)))
    out["depth1_direct_width_mismatch"] = net
    # indirect with k_in clipped by the pool (Defect 2 path)
    net = build_network(k, 2, 2, 256, 4, 2, "indirect", k_in=20, active_pool=list(range(k)), seed=seed + 2)
    for b, layers in enumerate(net.branches):
        _set_imm(layers[0], [(i + 37 * b) % 256 for i in range(256)])
    out["indirect_clipped"] = net
    return out


# --------------------------------------------------------------------------- #
# Bit encoder (raw float features -> bits) shared by Python ref and C kernel
# --------------------------------------------------------------------------- #
@dataclass
class BitEncoder:
    n_features: int
    feat: np.ndarray  # int32 (NB,)
    kind: np.ndarray  # uint8 (NB,)  0: x > thr, 1: x == thr
    thr: np.ndarray  # float32 (NB,)

    @property
    def n_bits(self) -> int:
        return len(self.feat)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """x: (N, F) float32 -> (NB, N) uint8."""
        x = np.asarray(x, dtype=np.float32)
        cols = x[:, self.feat].T  # (NB, N)
        gt = cols > self.thr[:, None]
        eq = cols == self.thr[:, None]
        return np.where(self.kind[:, None] == 1, eq, gt).astype(np.uint8)


def fit_encoder(x_train: np.ndarray, cat_cols=(0,), max_thr: int = 8, min_cat: int = 20) -> BitEncoder:
    x_train = np.asarray(x_train, dtype=np.float32)
    feat, kind, thr = [], [], []
    for f in range(x_train.shape[1]):
        col = x_train[:, f]
        u, counts = np.unique(col, return_counts=True)
        if f in cat_cols:
            for v, cnt in zip(u, counts):
                if cnt >= min_cat:
                    feat.append(f), kind.append(1), thr.append(v)
            continue
        if len(u) < 2:
            continue
        cuts = u[:-1]
        if len(cuts) > max_thr:
            cuts = cuts[np.unique(np.linspace(0, len(cuts) - 1, max_thr).astype(int))]
        for v in cuts:
            feat.append(f), kind.append(0), thr.append(v)
    return BitEncoder(
        x_train.shape[1],
        np.array(feat, dtype=np.int32),
        np.array(kind, dtype=np.uint8),
        np.array(thr, dtype=np.float32),
    )


# --------------------------------------------------------------------------- #
# Training: greedy truth-table selection + coordinate descent
# --------------------------------------------------------------------------- #
def _select_gate(sig, w_target, w_total, rng, n_cand):
    best = None
    n_prev = sig.shape[0]
    for _ in range(n_cand):
        w = rng.choice(n_prev, 3, replace=False)
        idx = (sig[w[0]].astype(np.intp) << 2) | (sig[w[1]].astype(np.intp) << 1) | sig[w[2]]
        n = np.bincount(idx, weights=w_total, minlength=8)
        n1 = np.bincount(idx, weights=w_target, minlength=8)
        prior = n1.sum() / max(n.sum(), 1e-12)
        bits = n1 > prior * n  # strict, empty pattern -> 0
        safe = np.maximum(n, 1e-12)
        score = float(np.sum((n1**2 + (n - n1) ** 2) / safe))
        if best is None or score > best[0]:
            best = (score, w, bits)
    _, w, bits = best
    return w, np.where(bits, 1.0, -1.0)


def _loss(votes, cnt, temp):
    z = votes / temp
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-(cnt * (z - lse)).sum() / cnt.sum())


def train_network(bits_u, cnt, num_classes=4, votes_per_class=4, branches=12, widths=(48, 24),
                  n_cand=24, sweeps=2, temp=4.0, seed=0) -> Network:
    """Train on unique bit rows ``bits_u`` (NB, U) with class-count matrix ``cnt`` (U, C)."""
    rng = np.random.default_rng(seed)
    nb = bits_u.shape[0]
    w_total = cnt.sum(axis=1)
    all_widths = list(widths) + [num_classes * votes_per_class]
    net_branches = []
    for _ in range(branches):
        layers, sig = [], bits_u
        for li, w in enumerate(all_widths):
            wa, wb, wc, th = [], [], [], []
            for g in range(w):
                tgt = (g // votes_per_class) if li == len(all_widths) - 1 else g % num_classes
                ww, t = _select_gate(sig, cnt[:, tgt], w_total, rng, n_cand)
                wa.append(ww[0]), wb.append(ww[1]), wc.append(ww[2]), th.append(t)
            layer = Layer(np.array(wa, np.int32), np.array(wb, np.int32), np.array(wc, np.int32), np.array(th))
            layers.append(layer)
            sig = eval_layer(sig, layer)
        net_branches.append(layers)
    net = Network(nb, num_classes, votes_per_class, net_branches)
    validate_network(net)

    def branch_votes(layers):
        sig = bits_u
        for layer in layers:
            sig = eval_layer(sig, layer)
        r = sig.reshape(num_classes, votes_per_class, -1).sum(axis=1).T
        return r.astype(np.float64)

    bv = [branch_votes(layers) for layers in net_branches]
    total = sum(bv)
    cur = _loss(total, cnt, temp)
    for _sweep in range(sweeps):
        for bi, layers in enumerate(net_branches):
            for li in range(len(layers)):
                sig_in = bits_u
                for lj in range(li):
                    sig_in = eval_layer(sig_in, layers[lj])
                layer = layers[li]
                for g in range(layer.n_gates):
                    idx = (
                        (sig_in[layer.wa[g]].astype(np.intp) << 2)
                        | (sig_in[layer.wb[g]].astype(np.intp) << 1)
                        | sig_in[layer.wc[g]]
                    )
                    hit = np.bincount(idx, minlength=8) > 0
                    for m in np.nonzero(hit)[0]:
                        layer.theta[g, m] = -layer.theta[g, m]
                        nbv = branch_votes(layers)
                        new = _loss(total - bv[bi] + nbv, cnt, temp)
                        if new < cur - 1e-12:
                            cur, total, bv[bi] = new, total - bv[bi] + nbv, nbv
                        else:
                            layer.theta[g, m] = -layer.theta[g, m]
    validate_network(net)
    return net


# --------------------------------------------------------------------------- #
# C codegen + compile + binary inspection
# --------------------------------------------------------------------------- #
def _arr(name, ctype, values):
    return f"static const {ctype} {name}[{max(len(values), 1)}] = {{{', '.join(str(v) for v in values) or '0'}}};"


def generate_c_source(net: Network, encoder: BitEncoder | None = None) -> str:
    """Emit straight-line C using _mm512_ternarylogic_epi32 (immediates are constants)."""
    validate_network(net)
    nin, nout, cv = net.n_inputs, net.n_out, net.out_per_branch
    lines = [
        "#include <immintrin.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "#include <time.h>",
        f"#define NIN {nin}",
        f"#define NOUT {nout}",
        f"#define NBR {len(net.branches)}",
        f"#define NC {net.num_classes}",
        f"#define NV {net.votes_per_class}",
        "#define LD(p, i) _mm512_loadu_si512((const void*)((p) + 16 * (i)))",
        "static inline void net_planes(const uint32_t* in, uint32_t* out) {",
    ]
    for b, layers in enumerate(net.branches):
        prev = None
        for li, layer in enumerate(layers):
            imm = layer_imm8(layer.theta)
            cur = []
            for g in range(layer.n_gates):
                ops = []
                for w in (layer.wa[g], layer.wb[g], layer.wc[g]):
                    if li == 0:
                        raw = int(net.gather[w]) if net.gather is not None else int(w)
                        ops.append(f"LD(in, {raw})")
                    else:
                        ops.append(f"{prev[int(w)]}")
                var = f"t{b}_{li}_{g}"
                lines.append(
                    f"  __m512i {var} = _mm512_ternarylogic_epi32({ops[0]}, {ops[1]}, {ops[2]}, 0x{int(imm[g]):02X});"
                )
                cur.append(var)
            prev = cur
        for g, var in enumerate(prev):
            lines.append(f"  _mm512_storeu_si512((void*)(out + 16 * {b * cv + g}), {var});")
    lines.append("}")
    lines.append(
        "void run_planes(const uint32_t* in, uint32_t* out, int nblk) {"
        " for (int i = 0; i < nblk; i++) net_planes(in + (size_t)i * NIN * 16, out + (size_t)i * NOUT * 16); }"
    )
    if encoder is not None:
        lines += _route_c(net, encoder)
    return "\n".join(lines) + "\n"


def _route_c(net: Network, enc: BitEncoder) -> list:
    nb = enc.n_bits
    assert nb == net.n_inputs
    cnt_bits = max(1, int(len(net.branches) * net.votes_per_class).bit_length())
    out = [
        f"#define NF {enc.n_features}",
        f"#define CNTB {cnt_bits}",
        _arr("FEAT", "uint16_t", [int(v) for v in enc.feat]),
        _arr("KIND", "uint8_t", [int(v) for v in enc.kind]),
        "static const float THR[NIN] = {"
        + ", ".join(f"{float(v)!r}f" for v in enc.thr)
        + "};",
        """
static inline void decide_votes(const int32_t* v, int32_t* pred, int32_t* margin) {
  int p = 0;
  for (int c = 1; c < NC; c++) if (v[c] > v[p]) p = c;
  int second = -1;
  for (int c = 0; c < NC; c++) if (c != p && v[c] > second) second = v[c];
  *pred = p; *margin = v[p] - second;
}
static inline void route_one_impl(const float* x, int32_t* res) {
  uint32_t buf[NIN * 16] __attribute__((aligned(64)));
  uint32_t ob[NOUT * 16] __attribute__((aligned(64)));
  memset(buf, 0, sizeof(buf));
  for (int j = 0; j < NIN; j++) {
    float xv = x[FEAT[j]];
    buf[16 * j] = KIND[j] ? (xv == THR[j]) : (xv > THR[j]);
  }
  net_planes(buf, ob);
  int32_t v[NC];
  for (int c = 0; c < NC; c++) v[c] = 0;
  for (int b = 0; b < NBR; b++)
    for (int c = 0; c < NC; c++)
      for (int i = 0; i < NV; i++) v[c] += (int32_t)(ob[16 * (b * NC * NV + c * NV + i)] & 1u);
  for (int c = 0; c < NC; c++) res[c] = v[c];
  decide_votes(v, &res[NC], &res[NC + 1]);
}
void route_one(const float* x, int32_t* res) { route_one_impl(x, res); }
/* res: [votes(NC), pred, margin] ; ns: per-iteration C-side nanoseconds */
void bench_one(const float* x, int iters, int nrows, uint64_t* ns) {
  int32_t res[NC + 2];
  volatile int32_t sink = 0;
  for (int it = 0; it < iters; it++) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    route_one_impl(x + (size_t)(it % nrows) * NF, res);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sink += res[NC];
    ns[it] = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ull + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
  }
}
/* xcol: feature-major, row stride `stride` floats; n <= stride, handled in 512-sample blocks. */
void route_batch(const float* xcol, int stride, int n, int32_t* votes, int32_t* pred, int32_t* margin) {
  for (int base = 0; base < n; base += 512) {
    uint32_t buf[NIN * 16] __attribute__((aligned(64)));
    uint32_t ob[NOUT * 16] __attribute__((aligned(64)));
    for (int j = 0; j < NIN; j++) {
      const float* p = xcol + (size_t)FEAT[j] * stride + base;
      __m512 t = _mm512_set1_ps(THR[j]);
      uint16_t* dst = (uint16_t*)(buf + 16 * j);
      if (KIND[j]) for (int k = 0; k < 32; k++) dst[k] = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + 16 * k), t, _CMP_EQ_OQ);
      else         for (int k = 0; k < 32; k++) dst[k] = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + 16 * k), t, _CMP_GT_OQ);
    }
    net_planes(buf, ob);
    __m512i cnt[NC][CNTB];
    for (int c = 0; c < NC; c++) for (int i = 0; i < CNTB; i++) cnt[c][i] = _mm512_setzero_si512();
    for (int b = 0; b < NBR; b++)
      for (int c = 0; c < NC; c++)
        for (int i = 0; i < NV; i++) {
          __m512i carry = LD(ob, b * NC * NV + c * NV + i);
          for (int l = 0; l < CNTB; l++) {
            __m512i t0 = cnt[c][l];
            cnt[c][l] = _mm512_xor_si512(t0, carry);
            carry = _mm512_and_si512(t0, carry);
          }
        }
    uint32_t cb[NC][CNTB][16] __attribute__((aligned(64)));
    for (int c = 0; c < NC; c++) for (int l = 0; l < CNTB; l++) _mm512_storeu_si512((void*)cb[c][l], cnt[c][l]);
    int lim = n - base < 512 ? n - base : 512;
    for (int s = 0; s < lim; s++) {
      int32_t v[NC];
      for (int c = 0; c < NC; c++) {
        int32_t a = 0;
        for (int l = 0; l < CNTB; l++) a |= (int32_t)((cb[c][l][s >> 5] >> (s & 31)) & 1u) << l;
        v[c] = a;
        votes[(size_t)(base + s) * NC + c] = a;
      }
      decide_votes(v, &pred[base + s], &margin[base + s]);
    }
  }
}
""",
    ]
    return out


def inspect_binary(so_path: Path) -> dict:
    dis = subprocess.run(["objdump", "-d", str(so_path)], capture_output=True, text=True, check=True).stdout
    vcount = len(re.findall(r"\bvpternlogd\b", dis))
    sz = subprocess.run(["size", "-A", str(so_path)], capture_output=True, text=True, check=True).stdout
    text_bytes = 0
    for line in sz.splitlines():
        parts = line.split()
        if parts and parts[0] == ".text":
            text_bytes = int(parts[1])
    return {
        "vpternlogd_insn_count": vcount,
        "text_bytes": text_bytes,
        "text_within_l1i_budget": text_bytes <= L1I_BUDGET_BYTES,
        "so_bytes": so_path.stat().st_size,
    }


class CompiledKernel:
    """A compiled .so plus ctypes bindings."""

    def __init__(self, net: Network, so_path: Path, c_path: Path, encoder: BitEncoder | None, inspect: dict):
        self.net, self.so_path, self.c_path, self.encoder, self.inspect = net, so_path, c_path, encoder, inspect
        self.lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        self.lib.run_planes.argtypes = [vp, vp, ctypes.c_int]
        self.lib.run_planes.restype = None
        if encoder is not None:
            self.lib.route_one.argtypes = [vp, vp]
            self.lib.route_one.restype = None
            self.lib.bench_one.argtypes = [vp, ctypes.c_int, ctypes.c_int, vp]
            self.lib.bench_one.restype = None
            self.lib.route_batch.argtypes = [vp, ctypes.c_int, ctypes.c_int, vp, vp, vp]
            self.lib.route_batch.restype = None

    def run_planes(self, bits: np.ndarray) -> np.ndarray:
        """bits (n_inputs, N) uint8 -> out bits (n_out, N) uint8 using the compiled kernel."""
        nin, n = bits.shape
        nblk = -(-n // 512)
        padded = np.zeros((nin, nblk * 512), dtype=np.uint8)
        padded[:, :n] = bits
        packed = np.packbits(padded, axis=1, bitorder="little").view(np.uint32)  # (nin, nblk*16)
        inp = np.ascontiguousarray(packed.reshape(nin, nblk, 16).transpose(1, 0, 2))
        out = np.zeros((nblk, self.net.n_out, 16), dtype=np.uint32)
        self.lib.run_planes(inp.ctypes.data, out.ctypes.data, nblk)
        flat = np.ascontiguousarray(out.transpose(1, 0, 2).reshape(self.net.n_out, nblk * 16))
        return np.unpackbits(flat.view(np.uint8), axis=1, bitorder="little")[:, :n]

    def route_one(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        res = np.zeros(self.net.num_classes + 2, dtype=np.int32)
        self.lib.route_one(x.ctypes.data, res.ctypes.data)
        return res

    def route_batch(self, x: np.ndarray):
        """x (N, F) float32 -> votes (N, C), pred (N,), margin (N,)."""
        n = len(x)
        stride = -(-n // 512) * 512
        xcol = np.zeros((x.shape[1], stride), dtype=np.float32)
        xcol[:, :n] = x.T
        votes = np.zeros((stride, self.net.num_classes), dtype=np.int32)
        pred = np.zeros(stride, dtype=np.int32)
        margin = np.zeros(stride, dtype=np.int32)
        self.lib.route_batch(xcol.ctypes.data, stride, n, votes.ctypes.data, pred.ctypes.data, margin.ctypes.data)
        return votes[:n], pred[:n], margin[:n]


def compile_avx512_kernel(net: Network, name: str, build_dir=DEFAULT_BUILD_DIR,
                          encoder: BitEncoder | None = None) -> CompiledKernel:
    """Generate C, compile with gcc -O3 -march=znver5 (+AVX-512 flags), inspect, and load."""
    build = Path(build_dir)
    build.mkdir(parents=True, exist_ok=True)
    c_path, so_path = build / f"{name}.c", build / f"{name}.so"
    c_path.write_text(generate_c_source(net, encoder))
    subprocess.run(["gcc", *GCC_FLAGS, str(c_path), "-o", str(so_path)], check=True, capture_output=True, text=True)
    return CompiledKernel(net, so_path, c_path, encoder, inspect_binary(so_path))


def exhaustive_parity(net: Network, kernel: CompiledKernel, k: int = 12) -> dict:
    """Compare every output bit of Python ref vs compiled kernel over all 2^k inputs."""
    assert net.n_inputs == k
    n = 1 << k
    s = np.arange(n)
    bits = np.stack([(s >> i) & 1 for i in range(k)]).astype(np.uint8)
    ref = forward_bits(net, bits)
    got = kernel.run_planes(bits)
    mism_bits = int(np.sum(ref != got))
    mism_samples = int(np.sum(np.any(ref != got, axis=0)))
    imms = set()
    for layers in net.branches:
        for layer in layers:
            imms |= {int(v) for v in layer_imm8(layer.theta)}
    return {
        "inputs": n,
        "output_bits_compared": int(ref.size),
        "mismatched_samples": mism_samples,
        "mismatched_output_bits": mism_bits,
        "parity_pct": round(100.0 * (n - mism_samples) / n, 6),
        "distinct_imm8_used": len(imms),
        "vpternlogd_insn_count": kernel.inspect["vpternlogd_insn_count"],
        "text_bytes": kernel.inspect["text_bytes"],
    }


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
DECISION_SOURCES = ["learned", "rules", "decision_model_pre_routing", "forced", "explicit",
                    "long_context_guard", "bounded_direct_tool"]
CLASS_NAMES = ["frontdoor", "none", "coder_escalation", "other"]
FEATURE_NAMES = ["decision_source_idx", "n_alternatives", "q_robust_confidence", "uncertainty_score",
                 "flat_q", "q_top2_margin", "low_q_confidence", "selection_margin", "source_prior",
                 "q_top1", "q_gap12", "sel_top1", "has_q"]
N_FEATURES = len(FEATURE_NAMES)


def row_features(row: dict, out: np.ndarray | None = None) -> np.ndarray:
    if out is None:
        out = np.zeros(N_FEATURES, dtype=np.float32)
    comp = row.get("uncertainty_components") or {}
    q = row.get("q_topk") or []
    sel = row.get("selection_score_topk") or []
    ds = row.get("decision_source")
    out[0] = DECISION_SOURCES.index(ds) if ds in DECISION_SOURCES else -1
    out[1] = row.get("n_alternatives") or 0
    out[2] = row.get("q_robust_confidence") or 0.0
    out[3] = row.get("uncertainty_score") or 0.0
    out[4] = comp.get("flat_q", 0.0)
    out[5] = comp.get("q_top2_margin", 0.0)
    out[6] = comp.get("low_q_confidence", 0.0)
    out[7] = comp.get("selection_margin", 0.0)
    out[8] = comp.get("source_prior", 0.0)
    out[9] = q[0] if q else 0.0
    out[10] = (q[0] - q[1]) if len(q) > 1 else 0.0
    out[11] = sel[0] if sel else 0.0
    out[12] = 1.0 if q else 0.0
    return out


def row_label(row: dict) -> int:
    a = row.get("chosen_action")
    if a is None:
        return 1
    if a.startswith("frontdoor"):
        return 0
    if a == "coder_escalation":
        return 2
    return 3


def load_telemetry(path: str):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    x = np.stack([row_features(r) for r in rows])
    y = np.array([row_label(r) for r in rows], dtype=np.int32)
    return rows, x, y, sha


def split_indices(n: int, train=0.7, calib=0.1):
    """Deterministic temporal split (file order == time order): train | calibration | held-out."""
    a, b = int(n * train), int(n * (train + calib))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


class LogisticIncumbent:
    """L2 multinomial logistic regression on standardized numerics + decision_source one-hot."""

    def __init__(self, l2=1e-2):
        self.l2 = l2

    def _design(self, x):
        num = (x[:, 1:] - self.mu) / self.sd
        oh = (x[:, [0]] == np.arange(len(DECISION_SOURCES))[None, :]).astype(np.float64)
        return np.hstack([num, oh, np.ones((len(x), 1))])

    def fit(self, x, y, n_classes):
        from scipy.optimize import minimize

        self.mu = x[:, 1:].mean(axis=0)
        self.sd = x[:, 1:].std(axis=0) + 1e-6
        d = self._design(x)
        onehot = np.eye(n_classes)[y]

        def f(wflat):
            w = wflat.reshape(d.shape[1], n_classes)
            z = d @ w
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean() + 0.5 * self.l2 * np.sum(w[:-1] ** 2)
            g = d.T @ (p - onehot) / len(y)
            g[:-1] += self.l2 * w[:-1]
            return loss, g.ravel()

        res = minimize(f, np.zeros(d.shape[1] * n_classes), jac=True, method="L-BFGS-B",
                       options={"maxiter": 300})
        self.w = res.x.reshape(d.shape[1], n_classes)
        return self

    def predict(self, x):
        return np.argmax(self._design(x) @ self.w, axis=1).astype(np.int32)


class RuleIncumbent:
    """Rule baseline: majority class per decision_source (from the train split)."""

    def fit(self, x, y, n_classes):
        self.table = {}
        self.default = int(np.bincount(y, minlength=n_classes).argmax())
        for k in np.unique(x[:, 0]):
            self.table[float(k)] = int(np.bincount(y[x[:, 0] == k], minlength=n_classes).argmax())
        return self

    def predict(self, x):
        return np.array([self.table.get(float(v), self.default) for v in x[:, 0]], dtype=np.int32)


# --------------------------------------------------------------------------- #
# Benchmark helpers
# --------------------------------------------------------------------------- #
def _pct(a_ns, scale=1000.0):
    a = np.asarray(a_ns, dtype=np.float64) / scale
    return {"p50_us": round(float(np.percentile(a, 50)), 6), "p95_us": round(float(np.percentile(a, 95)), 6),
            "p99_us": round(float(np.percentile(a, 99)), 6), "n": int(len(a))}


def bench_single(kernel: CompiledKernel, x: np.ndarray, rows, iters: int, lr: LogisticIncumbent) -> dict:
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows = len(x)
    res = np.zeros(kernel.net.num_classes + 2, dtype=np.int32)
    fn, base, rptr, stride = kernel.lib.route_one, x.ctypes.data, res.ctypes.data, 4 * x.shape[1]
    for i in range(2000):  # warm-up
        fn(base + stride * (i % nrows), rptr)
    t = np.empty(iters, dtype=np.int64)
    pc = time.perf_counter_ns
    for i in range(iters):
        t0 = pc()
        fn(base + stride * (i % nrows), rptr)
        t[i] = pc() - t0
    ctypes_only = _pct(t)
    # C-side clock_gettime timing (no ctypes overhead)
    ns = np.zeros(iters, dtype=np.uint64)
    kernel.lib.bench_one(base, iters, nrows, ns.ctypes.data)
    c_side = _pct(ns)
    # python dict -> float features + kernel call (end-to-end from a parsed row)
    buf = np.zeros(N_FEATURES, dtype=np.float32)
    bptr = buf.ctypes.data
    e = np.empty(iters, dtype=np.int64)
    for i in range(iters):
        r = rows[i % len(rows)]
        t0 = pc()
        row_features(r, buf)
        fn(bptr, rptr)
        e[i] = pc() - t0
    e2e = _pct(e)
    # extraction only
    ex = np.empty(iters, dtype=np.int64)
    for i in range(iters):
        r = rows[i % len(rows)]
        t0 = pc()
        row_features(r, buf)
        ex[i] = pc() - t0
    # incumbent logistic single-sample (numpy)
    li = np.empty(iters, dtype=np.int64)
    for i in range(iters):
        r = x[i % nrows][None, :]
        t0 = pc()
        lr.predict(r)
        li[i] = pc() - t0
    return {"kernel_ctypes_incl_bit_packing": ctypes_only, "kernel_c_side_clock": c_side,
            "python_dict_extraction_plus_kernel": e2e, "python_dict_extraction_only": _pct(ex),
            "incumbent_logistic_numpy_single": _pct(li)}


def bench_batch(kernel: CompiledKernel, x: np.ndarray, batch: int, iters: int) -> dict:
    n = len(x)
    stride = -(-batch // 512) * 512
    idx = np.arange(batch) % n
    xcol = np.zeros((x.shape[1], stride), dtype=np.float32)
    xcol[:, :batch] = x[idx].T
    votes = np.zeros((stride, kernel.net.num_classes), dtype=np.int32)
    pred = np.zeros(stride, dtype=np.int32)
    margin = np.zeros(stride, dtype=np.int32)
    fn = kernel.lib.route_batch
    a = (xcol.ctypes.data, stride, batch, votes.ctypes.data, pred.ctypes.data, margin.ctypes.data)
    for _ in range(200):
        fn(*a)
    t = np.empty(iters, dtype=np.int64)
    pc = time.perf_counter_ns
    for i in range(iters):
        t0 = pc()
        fn(*a)
        t[i] = pc() - t0
    out = _pct(t)
    out["per_sample_p50_us"] = round(out["p50_us"] / batch, 6)
    out["per_sample_p95_us"] = round(out["p95_us"] / batch, 6)
    out["batch"] = batch
    return out


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def evaluate_gate(exhaustive_pct, heldout_mismatches, text_bytes, vpternlogd_count, p95_us, acc, inc_acc) -> dict:
    checks = {
        "exhaustive_parity_pct_eq_100": exhaustive_pct == 100.0 and heldout_mismatches == 0,
        "text_le_32KiB_and_vpternlogd_present": text_bytes <= L1I_BUDGET_BYTES and vpternlogd_count > 0,
        "p95_us_with_packing_lt_5": p95_us < P95_GATE_US,
        "heldout_accuracy_ge_incumbent": acc >= inc_acc,
    }
    return {"checks": checks, "verdict": "GO_SHADOW" if all(checks.values()) else "STOP"}


def safe_hex(h: str) -> str:
    """Group a hex digest in 16-char blocks when it would contain a 12+ digit run."""
    return h if not PII_RUN.search(h) else "-".join(h[i:i + 16] for i in range(0, len(h), 16))


def assert_no_pii_runs(text: str) -> None:
    m = PII_RUN.search(text)
    if m:
        raise ValueError("12-19 consecutive digit run found in output")


def _round(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return round(float(o), 6)
    return o


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def run_experiment(args) -> dict:
    t_start = time.time()
    rows, x, y, sha = load_telemetry(args.telemetry)
    n = len(y)
    tr, ca, te = split_indices(n)
    assert not (set(tr) & set(ca) or set(tr) & set(te) or set(ca) & set(te))
    ncls = len(CLASS_NAMES)
    # incumbents (trained on train only)
    lr = LogisticIncumbent().fit(x[tr], y[tr], ncls)
    rule = RuleIncumbent().fit(x[tr], y[tr], ncls)
    inc = {"logistic_l2": lr, "rule_decision_source_majority": rule}
    inc_acc = {k: {"calibration": float(np.mean(m.predict(x[ca]) == y[ca])),
                   "heldout": float(np.mean(m.predict(x[te]) == y[te]))} for k, m in inc.items()}
    inc_name = max(inc_acc, key=lambda k: (inc_acc[k]["calibration"], k == "logistic_l2"))
    incumbent = inc[inc_name]
    # encoder + training (train rows only)
    enc = fit_encoder(x[tr])
    bits_tr = enc.encode(x[tr])
    keys, inv = np.unique(bits_tr.T, axis=0, return_inverse=True)
    cnt = np.zeros((len(keys), ncls))
    np.add.at(cnt, (inv.ravel(), y[tr]), 1.0)
    t0 = time.time()
    net = train_network(keys.T.astype(np.uint8), cnt, ncls, args.votes, args.branches,
                        (args.w1, args.w2), sweeps=args.sweeps, seed=args.seed)
    train_s = time.time() - t0

    def ref_predict(idx):
        v = votes_from_out(net, forward_bits(net, enc.encode(x[idx])))
        p, m = decide(v)
        return v, p, m

    v_ca, p_ca, m_ca = ref_predict(ca)
    thr, calib_hybrid = calibrate_margin_threshold(p_ca, m_ca, incumbent.predict(x[ca]), y[ca])
    v_te, p_te, m_te = ref_predict(te)
    inc_te = incumbent.predict(x[te])
    hyb_te, used_net = apply_margin_fallback(p_te, m_te, inc_te, thr)
    acc_raw = float(np.mean(p_te == y[te]))
    acc_hyb = float(np.mean(hyb_te == y[te]))
    inc_te_acc = float(np.mean(inc_te == y[te]))
    cov = float(np.mean(used_net))
    overlap = len({tuple(r) for r in bits_tr.T.tolist()} & {tuple(r) for r in enc.encode(x[te]).T.tolist()})
    uniq_te = len({tuple(r) for r in enc.encode(x[te]).T.tolist()})

    # compile classifier kernel + inspect
    kern = compile_avx512_kernel(net, "route_microclassifier", args.build_dir, enc)
    # exhaustive parity (k = 12)
    exh = {}
    for name, enet in build_exhaustive_networks(12).items():
        ek = compile_avx512_kernel(enet, f"exhaustive_{name}", args.build_dir)
        exh[name] = exhaustive_parity(enet, ek, 12)
    exh_pct = min(v["parity_pct"] for v in exh.values())
    covered = set()
    for enet in build_exhaustive_networks(12).values():
        for layers in enet.branches:
            for layer in layers:
                covered |= {int(v) for v in layer_imm8(layer.theta)}

    # held-out parity: python ref vs compiled (batch path and single-sample path)
    kv, kp, km = kern.route_batch(x[te])
    mism_batch = int(np.sum(np.any(kv != v_te, axis=1) | (kp != p_te) | (km != m_te)))
    mism_one = 0
    for i, xi in enumerate(x[te]):
        r = kern.route_one(xi)
        if (r[: ncls] != v_te[i]).any() or r[ncls] != p_te[i] or r[ncls + 1] != m_te[i]:
            mism_one += 1
    heldout_mism = mism_batch + mism_one

    # latency (pinned to a single core)
    prev_aff = None
    pinned = None
    try:
        prev_aff = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {args.bench_core})
        pinned = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    single = bench_single(kern, x[te], [rows[i] for i in te], args.iters, lr)
    b512 = bench_batch(kern, x[te], 512, max(args.iters // 2, 10000))
    b1024 = bench_batch(kern, x[te], 1024, max(args.iters // 2, 10000))
    if prev_aff is not None:
        os.sched_setaffinity(0, prev_aff)
    p95 = single["kernel_ctypes_incl_bit_packing"]["p95_us"]

    gate = evaluate_gate(exh_pct, heldout_mism, kern.inspect["text_bytes"],
                         kern.inspect["vpternlogd_insn_count"], p95, acc_hyb, inc_te_acc)
    n_gates = sum(layer.n_gates for layers in net.branches for layer in layers)
    receipt = {
        "task_id": TASK_ID,
        "verdict": gate["verdict"],
        "gate_checks": gate["checks"],
        "note_speech_gate": ("SPEECH-MACOS-SCREEN-SIDECAR-GATE-1 has no real Mac dataset on disk; "
                             "this prototype was screened on real frozen orchestrator uncertainty_shadow telemetry."),
        "dataset": {
            "path": args.telemetry, "sha256": safe_hex(sha), "rows": n,
            "split": "deterministic temporal 70/10/20 (file order); zero index overlap",
            "train_rows": int(len(tr)), "calibration_rows": int(len(ca)), "heldout_rows": int(len(te)),
            "classes": CLASS_NAMES,
            "heldout_class_counts": np.bincount(y[te], minlength=ncls).tolist(),
            "features": FEATURE_NAMES, "input_bits": enc.n_bits,
            "unique_heldout_bit_vectors": uniq_te, "heldout_bit_vectors_also_in_train": overlap,
            "label_note": "chosen_action: frontdoor*, None(no model action), coder_escalation, other; "
                          "decision_source is a shared feature, so many rows are rule-determined.",
            "dataset_alternative_rejected": "tests/fixtures/typed_decisions/jev_ood_calibration/val.jsonl "
                                            "(900 text rows, no numeric routing features)",
        },
        "incumbents": {"accuracies": _round(inc_acc), "selected_by_calibration": inc_name,
                       "heldout_accuracy": round(inc_te_acc, 6)},
        "microclassifier": {
            "branches": args.branches, "widths": [args.w1, args.w2, 4 * args.votes],
            "votes_per_class": args.votes, "gates": n_gates, "train_seconds": round(train_s, 3),
            "margin_threshold": int(thr), "calibration_hybrid_accuracy": round(calib_hybrid, 6),
            "heldout_accuracy_raw": round(acc_raw, 6), "heldout_accuracy_with_fallback": round(acc_hyb, 6),
            "net_coverage_heldout": round(cov, 6), "fallback_rate_heldout": round(1 - cov, 6),
            "accuracy_delta_vs_incumbent_pp": round(100 * (acc_hyb - inc_te_acc), 6),
            "raw_accuracy_delta_vs_incumbent_pp": round(100 * (acc_raw - inc_te_acc), 6),
        },
        "binary": {**kern.inspect, "gcc_flags": GCC_FLAGS, "l1i_budget_bytes": L1I_BUDGET_BYTES,
                   "source": str(kern.c_path), "so_not_committed": True},
        "exhaustive_parity": {"k": 12, "per_network": exh, "exhaustive_parity_pct": exh_pct,
                              "distinct_imm8_covered_over_all_nets": len(covered)},
        "heldout_parity": {"samples": int(len(te)), "batch_path_mismatches": mism_batch,
                           "single_path_mismatches": mism_one, "parity_pct": round(
                               100.0 * (1 - heldout_mism / max(2 * len(te), 1)), 6)},
        "latency": {"pinned_cpus": pinned, "iters": args.iters, "single_sample": single,
                    "batch_512": b512, "batch_1024": b1024,
                    "p95_us_with_packing": p95,
                    "p95_definition": "ctypes call, raw float32 feature vector -> in-kernel bit packing -> "
                                      "vpternlogd net -> votes/argmax/margin (excludes Python dict parsing, "
                                      "reported separately)"},
        "layers_py_defects": {"defect1_direct_depth1_output_count": "fixed",
                              "defect2_indirect_clipped_k_in_stride": "fixed"},
        "wall_seconds": round(time.time() - t_start, 3),
    }
    return _round(receipt)


def render_md(r: dict) -> str:
    m, b, lat = r["microclassifier"], r["binary"], r["latency"]
    ss = lat["single_sample"]
    chk = "\n".join(f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in r["gate_checks"].items())
    exh = "\n".join(f"| {k} | {v['inputs']} | {v['mismatched_samples']} | {v['parity_pct']} | {v['distinct_imm8_used']} |"
                    for k, v in r["exhaustive_parity"]["per_network"].items())
    return f"""# {TASK_ID}

**Verdict: {r['verdict']}**

{r['note_speech_gate']}

## Gate checks
{chk}

## Dataset
- File: `{r['dataset']['path']}`
- SHA-256: `{r['dataset']['sha256']}`
- Rows: {r['dataset']['rows']} (train {r['dataset']['train_rows']} / calibration {r['dataset']['calibration_rows']} / held-out {r['dataset']['heldout_rows']}), {r['dataset']['split']}
- Classes: {', '.join(r['dataset']['classes'])}; input bits: {r['dataset']['input_bits']}
- Held-out bit-vectors also present in train: {r['dataset']['heldout_bit_vectors_also_in_train']} of {r['dataset']['unique_heldout_bit_vectors']} unique
- {r['dataset']['label_note']}

## Accuracy (same held-out split)
- Incumbent ({r['incumbents']['selected_by_calibration']}): {r['incumbents']['heldout_accuracy']}
- Micro-classifier raw: {m['heldout_accuracy_raw']}; with margin fallback (threshold {m['margin_threshold']}): {m['heldout_accuracy_with_fallback']}
- Net coverage {m['net_coverage_heldout']}, fallback rate {m['fallback_rate_heldout']}; delta vs incumbent {m['accuracy_delta_vs_incumbent_pp']} pp (raw {m['raw_accuracy_delta_vs_incumbent_pp']} pp)

## Binary (Zen 5, gcc -O3 -march=znver5)
- vpternlogd instructions: {b['vpternlogd_insn_count']}; .text bytes: {b['text_bytes']} (cap {b['l1i_budget_bytes']}); gates: {m['gates']}

## Exhaustive parity (2^12 inputs)
| network | inputs | mismatched samples | parity % | distinct imm8 |
|---|---|---|---|---|
{exh}

Held-out parity: batch mismatches {r['heldout_parity']['batch_path_mismatches']}, single mismatches {r['heldout_parity']['single_path_mismatches']} over {r['heldout_parity']['samples']} samples.

## Latency (pinned CPUs {lat['pinned_cpus']}, {lat['iters']} iters)
| path | p50 us | p95 us | p99 us |
|---|---|---|---|
| batch=1 ctypes incl. bit packing (gate) | {ss['kernel_ctypes_incl_bit_packing']['p50_us']} | {ss['kernel_ctypes_incl_bit_packing']['p95_us']} | {ss['kernel_ctypes_incl_bit_packing']['p99_us']} |
| batch=1 C-side clock | {ss['kernel_c_side_clock']['p50_us']} | {ss['kernel_c_side_clock']['p95_us']} | {ss['kernel_c_side_clock']['p99_us']} |
| batch=1 + Python dict extraction | {ss['python_dict_extraction_plus_kernel']['p50_us']} | {ss['python_dict_extraction_plus_kernel']['p95_us']} | {ss['python_dict_extraction_plus_kernel']['p99_us']} |
| incumbent logistic (numpy, single) | {ss['incumbent_logistic_numpy_single']['p50_us']} | {ss['incumbent_logistic_numpy_single']['p95_us']} | {ss['incumbent_logistic_numpy_single']['p99_us']} |
| batch=512 (per call) | {lat['batch_512']['p50_us']} | {lat['batch_512']['p95_us']} | {lat['batch_512']['p99_us']} |
| batch=1024 (per call) | {lat['batch_1024']['p50_us']} | {lat['batch_1024']['p95_us']} | {lat['batch_1024']['p99_us']} |

Per-sample p50: batch512 {lat['batch_512']['per_sample_p50_us']} us, batch1024 {lat['batch_1024']['per_sample_p50_us']} us.
{lat['p95_definition']}.

Both layers.py static defects (depth-1 direct output count, indirect clipped-input stride) are fixed and covered by tests. Offline only; live routing untouched; compiled .so files live outside the repo.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry", default=DEFAULT_TELEMETRY)
    ap.add_argument("--build-dir", default=DEFAULT_BUILD_DIR)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-md", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--branches", type=int, default=12)
    ap.add_argument("--votes", type=int, default=4)
    ap.add_argument("--w1", type=int, default=48)
    ap.add_argument("--w2", type=int, default=24)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench-core", type=int, default=26)
    args = ap.parse_args(argv)
    receipt = run_experiment(args)
    js = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    md = render_md(receipt)
    assert_no_pii_runs(js)
    assert_no_pii_runs(md)
    Path(args.output_json).write_text(js)
    Path(args.output_md).write_text(md)
    print(json.dumps({"verdict": receipt["verdict"], "checks": receipt["gate_checks"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
