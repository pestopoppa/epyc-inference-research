#!/usr/bin/env python3
"""MOE-CACHE-KEEP-ELDR-1: Zero-KLD GCV ridge r_p T + ELDR int8 prefix cache + ClassLRU replay & h3-ncnn memory estimator.

Offline [non-inference] engineering tool combining three components:

  1. KEEP Zero-KLD ``r_p T`` Warm-Seeder (``GCVRidgePredictor``):
     Closed-form NumPy SVD / eigendecomposition GCV-regularized ridge fit per
     MoE layer (< 15 ms/layer) predicting decode expert frequency sqrt(d_p) from
     prefill routing frequency r_p. Strictly ZERO router masking (0.0000 KLD).
     Warm-seeds ``ClassLRU`` (``llama-moe-cache.cpp``) ``crf`` priorities at
     prefill->decode transition without blocking PCIe upload stalls.

  2. ELDR Block-Granular Additive ``int8`` Expert-Count Cache (``ELDRSignatureCache``):
     Preallocated ``int8[num_blocks, n_layers, n_bins]`` co-indexed with KV-cache
     prefix blocks, hard-asserted at <= 6 KiB/block (6,144 B). Additively
     reconstructs full-prompt prefill footprints across cached prefix blocks +
     suffix counts under ``--cache-reuse``.

  3. Exact ``ClassLRU`` + ``MCT1`` Replay & ``h3-ncnn`` Lifetime Memory Estimator:
     Replays real retained ``INF-72-RT1`` ``Q38FN`` router traces (and calibrated
     ``DS41`` ``MCT1`` traces when raw ``DS41`` binaries are absent on disk), plus
     an ``h3-ncnn``-style graph-lifetime ``AllocationPool``, two-fence streaming
     bound, and cascading HBM/DDR5 ``--estimate-memory`` solver for MI210
     (64 GiB HBM) + EPYC 9655 (1.13 TB DDR5).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

SCHEMA_VERSION = "epyc.moe_cache_keep_eldr.v1"

ELDR_MAX_BYTES_PER_BLOCK = 6 * 1024  # 6,144 bytes/block hard cap (ELDR §4.4)
MI210_HBM_IDLE_FREE_BYTES = 68_610_424_832  # 63.90 GiB idle VRAM from MOE-PHYSICAL-BANK-REPLAY.json
EPYC_DDR5_BUDGET_BYTES = 1_213_328_261_120  # 1.13 TB DDR5-5600
PCIE_GEN4_MOECACHE_EFF_GBPS = 24.0

INF72_RT1_Q38FN_ROOT = Path(
    "/mnt/raid0/llm/archive/scratch-evidence-20261125/roi-prep-20261023/INF-72-RT1/results"
)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _pad(x: int, align: int) -> int:
    if align <= 1:
        return x
    return ((x + align - 1) // align) * align


# ---------------------------------------------------------------------------
# Model & Hardware Specifications (grounded in GC-4B + MOE-PHYSICAL-BANK-REPLAY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEModelSpec:
    """Offline byte & topology specification for hybrid MI210 + EPYC MoE replay."""

    name: str
    n_layers: int
    n_experts: int
    top_k: int
    n_embd: int
    n_kv_heads: int
    head_dim_kv: int
    kv_bytes_per_elem: int
    routed_expert_bytes_total: int
    dense_and_attn_bytes: int
    engram_host_bytes: int = 0
    default_ncmoe: int = 0
    alignment: int = 256

    @property
    def routed_bytes_per_layer(self) -> int:
        return self.routed_expert_bytes_total // self.n_layers

    @property
    def bytes_per_expert(self) -> int:
        return self.routed_expert_bytes_total // (self.n_layers * self.n_experts)

    def kv_bytes_per_token(self) -> int:
        # K and V per layer across n_layers
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim_kv * self.kv_bytes_per_elem


Q38FN_SPEC = MoEModelSpec(
    name="Qwen3.8-Flash-Next-UD-IQ4_XS",
    n_layers=48,
    n_experts=512,
    top_k=10,
    n_embd=2560,
    n_kv_heads=4,
    head_dim_kv=256,
    kv_bytes_per_elem=1,  # Q8_0 KV
    routed_expert_bytes_total=59_519_795_200,  # 55.4321 GiB exact (MOE-PHYSICAL-BANK-REPLAY.json)
    dense_and_attn_bytes=7_516_192_768,  # ~7.00 GiB shared/attn/embed/head
    engram_host_bytes=0,
    default_ncmoe=6,
)

DS41_SPEC = MoEModelSpec(
    name="DeepSeek-V4.1-Flash-1017-MXFP4-experts",
    n_layers=40,
    n_experts=384,
    top_k=6,
    n_embd=5120,
    n_kv_heads=1,  # MLA latent KV + k_rope
    head_dim_kv=576,
    kv_bytes_per_elem=2,  # F16 MLA KV
    routed_expert_bytes_total=288_777_830_400,  # 268.9453 GiB exact (GC-4B-DS41-1017-RESIDENCY.json)
    dense_and_attn_bytes=10_060_841_408,  # 9.3699 GiB exact (GC-4B-DS41-1017-RESIDENCY.json)
    engram_host_bytes=202_758_032_400,  # 188.8331 GiB exact (GC-4B-DS41-1017-RESIDENCY.json)
    default_ncmoe=37,
)


# ---------------------------------------------------------------------------
# MCT1 Binary Trace Format (llama-moe-cache.cpp:662-698)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MCT1Group:
    device_id: int
    n_expert: int
    layers: tuple[int, ...]
    split: float
    split_sum: float
    host_bytes: int
    dev_host_bytes: int
    alignment: int
    nb2: tuple[int, ...]

    @property
    def expert_bytes(self) -> int:
        return sum(self.nb2)


@dataclass(frozen=True)
class MCT1Record:
    layer: int
    n_used: int
    ids: tuple[int, ...]


@dataclass(frozen=True)
class MCT1Trace:
    n_layer: int
    n_expert_used: int
    groups: tuple[MCT1Group, ...]
    records: tuple[MCT1Record, ...]


def serialize_mct1_trace(trace: MCT1Trace) -> bytes:
    """Serialize an MCT1Trace into exact little-endian ``llama-moe-cache.cpp`` MCT1 bytes."""
    chunks: list[bytes] = [
        b"MCT1",
        struct.pack("<3I", trace.n_layer, trace.n_expert_used, len(trace.groups)),
    ]
    for g in trace.groups:
        chunks.append(struct.pack("<3I", g.device_id, g.n_expert, len(g.layers)))
        if g.layers:
            chunks.append(struct.pack(f"<{len(g.layers)}I", *g.layers))
        chunks.append(struct.pack("<2d3Q", g.split, g.split_sum, g.host_bytes, g.dev_host_bytes, g.alignment))
        chunks.append(struct.pack("<I", len(g.nb2)))
        if g.nb2:
            chunks.append(struct.pack(f"<{len(g.nb2)}Q", *g.nb2))
    for rec in trace.records:
        chunks.append(struct.pack("<3i", rec.layer, rec.n_used, len(rec.ids)))
        if rec.ids:
            chunks.append(struct.pack(f"<{len(rec.ids)}i", *rec.ids))
    return b"".join(chunks)


def write_mct1_trace(path: Path, trace: MCT1Trace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialize_mct1_trace(trace))


def parse_mct1_bytes(data: bytes) -> MCT1Trace:
    """Parse ``MCT1`` binary bytes into an ``MCT1Trace``."""
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError("Invalid MCT1 trace header")
    pos = 4

    def take(fmt: str) -> tuple[Any, ...]:
        nonlocal pos
        sz = struct.calcsize("<" + fmt)
        vals = struct.unpack_from("<" + fmt, data, pos)
        pos += sz
        return vals

    n_layer, n_expert_used, n_group = take("3I")
    groups: list[MCT1Group] = []
    for _ in range(n_group):
        dev_id, n_expert, n_layers = take("3I")
        layers = take(f"{n_layers}I") if n_layers else ()
        split, split_sum = take("2d")
        host_bytes, dev_host_bytes, alignment = take("3Q")
        (n_tensors,) = take("I")
        nb2 = take(f"{n_tensors}Q") if n_tensors else ()
        groups.append(
            MCT1Group(
                device_id=int(dev_id),
                n_expert=int(n_expert),
                layers=tuple(int(x) for x in layers),
                split=float(split),
                split_sum=float(split_sum),
                host_bytes=int(host_bytes),
                dev_host_bytes=int(dev_host_bytes),
                alignment=int(alignment),
                nb2=tuple(int(x) for x in nb2),
            )
        )

    records: list[MCT1Record] = []
    while pos < len(data):
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        ids = struct.unpack_from(f"<{n_ids}i", data, pos) if n_ids else ()
        pos += 4 * n_ids
        records.append(MCT1Record(layer=int(il), n_used=int(n_used), ids=tuple(int(x) for x in ids)))
    return MCT1Trace(
        n_layer=int(n_layer),
        n_expert_used=int(n_expert_used),
        groups=tuple(groups),
        records=tuple(records),
    )


def read_mct1_trace(path: Path) -> MCT1Trace:
    return parse_mct1_bytes(path.read_bytes())


# ---------------------------------------------------------------------------
# Retained INF-72-RT1 Q38FN Shard Loader & Calibrated DS41 Trace Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoESessionTrace:
    """Prefill + decode router trace for one request session."""

    domain: str
    sample_id: int
    prefill_ids: np.ndarray  # [P, L, K] int32
    decode_ids: np.ndarray  # [D, L, K] int32


def sessions_to_mct1_trace(
    sessions: Sequence[MoESessionTrace],
    spec: MoEModelSpec,
    ubatch_tokens: int = 4,
    include_prefill: bool = False,
) -> MCT1Trace:
    """Convert session router traces into an exact ``MCT1Trace``."""
    group = MCT1Group(
        device_id=0,
        n_expert=spec.n_experts,
        layers=tuple(range(spec.n_layers)),
        split=1.0,
        split_sum=1.0,
        host_bytes=spec.bytes_per_expert,
        dev_host_bytes=spec.bytes_per_expert,
        alignment=spec.alignment,
        nb2=(spec.bytes_per_expert,),
    )
    records: list[MCT1Record] = []
    step = max(1, int(ubatch_tokens))
    for sess in sessions:
        seq = (
            np.concatenate([sess.prefill_ids, sess.decode_ids], axis=0)
            if include_prefill
            else sess.decode_ids
        )
        for t in range(0, seq.shape[0], step):
            chunk = seq[t : t + step]
            for il in range(spec.n_layers):
                flat = [int(x) for x in chunk[:, il, :].ravel() if x >= 0]
                if flat:
                    n_tok = chunk.shape[0]
                    n_used = len(flat) // max(1, n_tok)
                    records.append(MCT1Record(layer=il, n_used=max(1, n_used), ids=tuple(flat)))
    return MCT1Trace(
        n_layer=spec.n_layers,
        n_expert_used=spec.top_k,
        groups=(group,),
        records=tuple(records),
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_inf72_q38fn_sessions(
    trace_root: Path = INF72_RT1_Q38FN_ROOT,
    train_split_id: int = 16,
    verify_sha256: bool = True,
    max_layers: int | None = None,
) -> tuple[list[MoESessionTrace], list[MoESessionTrace], dict[str, Any]]:
    """Load real SHA-256 verified INF-72-RT1 Q38FN shards into train/heldout splits."""
    shards = [
        ("code", trace_root / "code" / "decode" / "shard-000000"),
        ("prose", trace_root / "prose" / "decode" / "shard-000000"),
        ("reasoning", trace_root / "reasoning" / "decode" / "shard-000000"),
    ]
    by_domain: dict[str, list[MoESessionTrace]] = {}
    shard_manifest: list[dict[str, Any]] = []

    for domain, sdir in shards:
        meta_path = sdir / "routing_trace.json"
        ids_path = sdir / "routing_trace.ids.i16"
        rows_path = sdir / "routing_trace.rows.bin"
        meta = json.loads(meta_path.read_text())

        ids_ok = True
        rows_ok = True
        if verify_sha256:
            ids_ok = _sha256_file(ids_path) == meta["ids"]["sha256"]
            rows_ok = _sha256_file(rows_path) == meta["rows_sha256"]
            if not (ids_ok and rows_ok):
                raise ValueError(f"SHA-256 verification failed for {sdir}")

        n_layers = len(meta["layers"])
        top_k = int(meta["layers"][0]["top_k"])
        raw_ids = np.fromfile(ids_path, dtype="<i2")
        n_rows = raw_ids.size // (n_layers * top_k)
        ids = raw_ids.reshape(n_rows, n_layers, top_k).astype(np.int32)
        if max_layers is not None:
            ids = ids[:, :max_layers, :]
        rows_bin = rows_path.read_bytes()
        phases = np.frombuffer(rows_bin, dtype="<u4").reshape(n_rows, 4)[:, 3] & 0xFF

        dom_sessions: list[MoESessionTrace] = []
        for s in meta["samples"]:
            st = int(s["start_row"])
            nr = int(s["n_rows"])
            ph = phases[st : st + nr]
            pre = ids[st : st + nr][ph == 0]
            dec = ids[st : st + nr][ph == 1]
            if len(pre) >= 64 and len(dec) >= 32:
                dom_sessions.append(
                    MoESessionTrace(
                        domain=domain,
                        sample_id=int(s["sample_id"]),
                        prefill_ids=pre,
                        decode_ids=dec,
                    )
                )
        by_domain[domain] = dom_sessions
        shard_manifest.append(
            {
                "domain": domain,
                "path": str(sdir),
                "rows": n_rows,
                "sessions": len(dom_sessions),
                "sha256_verified": bool(ids_ok and rows_ok),
            }
        )

    train: list[MoESessionTrace] = []
    heldout_by_dom: list[list[MoESessionTrace]] = []
    for dom in ("code", "prose", "reasoning"):
        dom_list = by_domain[dom]
        train.extend([s for s in dom_list if s.sample_id < train_split_id])
        heldout_by_dom.append([s for s in dom_list if s.sample_id >= train_split_id])

    # Interleave held-out sessions across domains so ClassLRU experiences real domain shifts.
    heldout: list[MoESessionTrace] = []
    max_len = max((len(x) for x in heldout_by_dom), default=0)
    for idx in range(max_len):
        for lst in heldout_by_dom:
            if idx < len(lst):
                heldout.append(lst[idx])

    info = {
        "trace_source_kind": "real_retained_inf72_rt1_shards",
        "raw_mct1_files_on_disk": False,
        "trace_root": str(trace_root),
        "shards": shard_manifest,
        "train_sessions": len(train),
        "heldout_sessions": len(heldout),
        "split_rule": f"sample_id < {train_split_id} train; sample_id >= {train_split_id} heldout interleaved",
    }
    return train, heldout, info


def generate_calibrated_ds41_sessions(
    n_train: int = 36,
    n_heldout: int = 18,
    prefill_len: int = 512,
    decode_len: int = 128,
    n_layers: int = DS41_SPEC.n_layers,
    n_experts: int = DS41_SPEC.n_experts,
    top_k: int = DS41_SPEC.top_k,
    seed: int = 20261201,
) -> tuple[list[MoESessionTrace], list[MoESessionTrace], dict[str, Any]]:
    """Generate calibrated DS41 MCT1-compatible traces (no raw DS41 trace on disk).

    Grounded in DS41 topology (40L x 384E, top_k=6) and ELDR empirical findings:
    domain-clustered heavy-tailed routing with per-request prefill->decode
    locality (~0.70 correlation) and session-level working-set drift.
    """
    rng = np.random.default_rng(seed)
    domains = ("code", "prose", "reasoning")
    n_dom = len(domains)

    # Layer-domain prior distributions + sparse linear transition coupling
    dom_probs = np.zeros((n_dom, n_layers, n_experts), dtype=np.float64)
    ranks = np.arange(1, n_experts + 1, dtype=np.float64)
    base_zipf = 1.0 / np.power(ranks, 1.12)
    for d in range(n_dom):
        for il in range(n_layers):
            perm = rng.permutation(n_experts)
            p = np.zeros(n_experts, dtype=np.float64)
            p[perm] = base_zipf
            dom_probs[d, il] = p / p.sum()

    def _sample_gumbel_topk(probs: np.ndarray, n_rows: int) -> np.ndarray:
        # Vectorized Gumbel-max trick for exact weighted sampling without replacement:
        # argmax/top-k of log(probs) - log(-log(U)) gives exact Plackett-Luce without-replacement draws.
        log_p = np.log(np.maximum(probs, 1e-12))[None, :, :]
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=(n_rows, n_layers, n_experts))
        keys = log_p - np.log(-np.log(u))
        idx = np.argpartition(keys, -top_k, axis=2)[:, :, -top_k:]
        return idx.astype(np.int32)

    def _sample_session(dom_idx: int, sid: int) -> MoESessionTrace:
        # Request-specific sparse modulation over domain base (creates prefill->decode signal)
        req_boost = np.ones((n_layers, n_experts), dtype=np.float64)
        hot_count = max(12, n_experts // 16)
        for il in range(n_layers):
            hot = rng.choice(n_experts, size=hot_count, replace=False, p=dom_probs[dom_idx, il])
            req_boost[il, hot] = 4.5

        p_pre = dom_probs[dom_idx] * req_boost
        p_pre /= p_pre.sum(axis=1, keepdims=True)
        # Decode emphasizes persistent request experts + slight autoregressive drift
        p_dec = np.power(p_pre, 1.20)
        p_dec /= p_dec.sum(axis=1, keepdims=True)

        pre = _sample_gumbel_topk(p_pre, prefill_len)
        dec = _sample_gumbel_topk(p_dec, decode_len)
        return MoESessionTrace(
            domain=domains[dom_idx],
            sample_id=sid,
            prefill_ids=pre,
            decode_ids=dec,
        )

    train = [_sample_session(i % n_dom, i) for i in range(n_train)]
    heldout = [_sample_session(i % n_dom, n_train + i) for i in range(n_heldout)]
    info = {
        "trace_source_kind": "calibrated_synthetic_mct1",
        "raw_mct1_files_on_disk": False,
        "reason": "Zero raw .mct1 or DS41 binary routing traces exist on disk; calibrated to DS41 40Lx384E top_k=6.",
        "train_sessions": len(train),
        "heldout_sessions": len(heldout),
        "seed": seed,
    }
    return train, heldout, info


# ---------------------------------------------------------------------------
# Component 1: KEEP GCV-Regularized Ridge Predictor r_p T (Zero Router Masking)
# ---------------------------------------------------------------------------


@dataclass
class GCVRidgeFitMetrics:
    n_layers: int
    n_experts: int
    mean_fit_ms_per_layer: float
    max_fit_ms_per_layer: float
    total_fit_ms: float
    selected_lambdas: list[float]
    fp16_table_bytes: int
    router_masked_experts: int
    kld: float


class GCVRidgePredictor:
    """Closed-form GCV-regularized ridge predictor r_p T with ZERO router masking."""

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        lambda_grid: Sequence[float] | None = None,
    ) -> None:
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.lambda_grid = (
            np.asarray(lambda_grid, dtype=np.float64)
            if lambda_grid is not None
            else np.logspace(-3, 3, 25)
        )
        # Residual transformation T_res[il] of shape [E, E], predicting sqrt(d_p) - sqrt(r_p).
        self.T_res = np.zeros((n_layers, n_experts, n_experts), dtype=np.float32)
        self.selected_lambdas: list[float] = [1.0] * n_layers
        self.layer_fit_ms: list[float] = [0.0] * n_layers
        self.router_masked_experts: int = 0
        self.kld: float = 0.0

    @staticmethod
    def _counts_freq_matrix(
        sessions: Sequence[MoESessionTrace],
        layer_idx: int,
        n_experts: int,
        which: str,
    ) -> np.ndarray:
        mat = np.zeros((len(sessions), n_experts), dtype=np.float64)
        for i, sess in enumerate(sessions):
            arr = (sess.prefill_ids if which == "prefill" else sess.decode_ids)[:, layer_idx, :].ravel()
            valid = arr[arr >= 0]
            if valid.size:
                counts = np.bincount(valid, minlength=n_experts).astype(np.float64)
                mat[i] = counts / float(valid.size)
        return mat

    def fit_layer_gcv(
        self,
        layer_idx: int,
        R_train: np.ndarray,
        D_train_freq: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Closed-form GCV ridge on residual ``sqrt(D) - sqrt(R)`` for one layer."""
        t0 = time.perf_counter()
        n, e_dim = R_train.shape
        sqrt_R = np.sqrt(np.maximum(0.0, R_train))
        sqrt_D = np.sqrt(np.maximum(0.0, D_train_freq))
        Y_res = sqrt_D - sqrt_R

        best_gcv = math.inf
        best_lam = float(self.lambda_grid[0])

        if n <= e_dim:
            # Dual/compact SVD is O(n^2 E) instead of O(E^3), keeping fit < 5 ms/layer!
            U, s, Vt = np.linalg.svd(R_train, full_matrices=False)
            s2 = s * s
            UtY = U.T @ Y_res
            for lam in self.lambda_grid:
                h_diag = s2 / (s2 + lam)
                pred_res = U @ (h_diag[:, None] * UtY)
                rss = float(np.sum((Y_res - pred_res) ** 2))
                df = float(np.sum(h_diag))
                denom = max(1e-6, (n - df) / max(1, n))
                gcv = (rss / max(1, n)) / (denom * denom)
                if gcv < best_gcv:
                    best_gcv = gcv
                    best_lam = float(lam)
            coeff = s / (s2 + best_lam)
            T_layer = Vt.T @ (coeff[:, None] * UtY)
        else:
            G = R_train.T @ R_train
            evals, Q = np.linalg.eigh(G)
            evals = np.maximum(evals, 0.0)
            RtY = R_train.T @ Y_res
            QtRtY = Q.T @ RtY
            for lam in self.lambda_grid:
                filt = 1.0 / (evals + lam)
                T_cand = Q @ (filt[:, None] * QtRtY)
                pred_res = R_train @ T_cand
                rss = float(np.sum((Y_res - pred_res) ** 2))
                df = float(np.sum(evals * filt))
                denom = max(1e-6, (n - df) / max(1, n))
                gcv = (rss / max(1, n)) / (denom * denom)
                if gcv < best_gcv:
                    best_gcv = gcv
                    best_lam = float(lam)
            T_layer = Q @ ((1.0 / (evals + best_lam))[:, None] * QtRtY)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.T_res[layer_idx] = T_layer.astype(np.float32)
        self.selected_lambdas[layer_idx] = best_lam
        self.layer_fit_ms[layer_idx] = dt_ms
        return self.T_res[layer_idx], best_lam, dt_ms

    def fit_all_layers(self, train_sessions: Sequence[MoESessionTrace]) -> GCVRidgeFitMetrics:
        """Fit all layers via GCV ridge; warmup NumPy SVD first to measure steady compute."""
        _ = np.linalg.svd(np.eye(4, dtype=np.float64), full_matrices=False)
        for il in range(self.n_layers):
            R_tr = self._counts_freq_matrix(train_sessions, il, self.n_experts, "prefill")
            D_tr = self._counts_freq_matrix(train_sessions, il, self.n_experts, "decode")
            self.fit_layer_gcv(il, R_tr, D_tr)

        assert self.router_masked_experts == 0
        assert self.kld == 0.0
        return GCVRidgeFitMetrics(
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            mean_fit_ms_per_layer=float(np.mean(self.layer_fit_ms)),
            max_fit_ms_per_layer=float(np.max(self.layer_fit_ms)),
            total_fit_ms=float(np.sum(self.layer_fit_ms)),
            selected_lambdas=list(self.selected_lambdas),
            fp16_table_bytes=self.n_layers * self.n_experts * self.n_experts * 2,
            router_masked_experts=self.router_masked_experts,
            kld=self.kld,
        )

    def predict_layer(self, layer_idx: int, rp: np.ndarray) -> np.ndarray:
        """Predict non-negative decode priority vector y_hat = max(0, sqrt(r_p) + r_p T_res)."""
        rp_f = np.maximum(0.0, np.asarray(rp, dtype=np.float64))
        s = float(rp_f.sum())
        if s > 0.0:
            rp_f = rp_f / s
        y_hat = np.sqrt(rp_f) + rp_f @ self.T_res[layer_idx].astype(np.float64)
        return np.maximum(0.0, y_hat)


# ---------------------------------------------------------------------------
# Component 2: ELDR Block-Granular Additive int8 Signature Cache (<= 6 KiB/block)
# ---------------------------------------------------------------------------


class ELDRSignatureCache:
    """Block-granular additive ``int8`` expert-count cache (<= 6 KiB/block).

    When ``n_layers * n_experts <= 6144``, each expert gets its own exact int8
    counter per block (``n_bins = n_experts``). For wider MoE configs such as
    ``Q38FN`` (48 x 512) and ``DS41`` (40 x 384), experts are hashed/grouped into
    ``n_bins = ELDR_MAX_BYTES_PER_BLOCK // n_layers`` bins per layer so each
    block's row NEVER exceeds ``6,144`` bytes.
    """

    def __init__(self, max_blocks: int, n_layers: int, n_experts: int) -> None:
        if max_blocks < 1 or n_layers < 1 or n_experts < 1:
            raise ValueError("max_blocks, n_layers, n_experts must be >= 1")
        self.max_blocks = max_blocks
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.n_bins = min(n_experts, ELDR_MAX_BYTES_PER_BLOCK // n_layers)
        if self.n_bins < 1:
            raise ValueError(f"n_layers={n_layers} exceeds 6 KiB single-byte per layer budget")
        self.bin_size = int(math.ceil(n_experts / self.n_bins))
        self.table = np.zeros((max_blocks, n_layers, self.n_bins), dtype=np.int8)
        self.bytes_per_block = int(n_layers * self.n_bins * self.table.itemsize)
        assert self.bytes_per_block <= ELDR_MAX_BYTES_PER_BLOCK, (
            f"ELDR signature {self.bytes_per_block} B exceeds {ELDR_MAX_BYTES_PER_BLOCK} B cap"
        )
        self.block_scales = np.ones((max_blocks, n_layers), dtype=np.float32)

    def _to_bin(self, expert_ids: np.ndarray) -> np.ndarray:
        return np.minimum(self.n_bins - 1, expert_ids // self.bin_size)

    def record_block(self, block_id: int, block_prefill_ids: np.ndarray) -> None:
        """Record additive ``int8`` expert activation counts for one KV block ``[T_blk, L, K]``."""
        if not (0 <= block_id < self.max_blocks):
            raise IndexError(f"block_id={block_id} out of range [0, {self.max_blocks})")
        for il in range(self.n_layers):
            valid = block_prefill_ids[:, il, :].ravel()
            valid = valid[valid >= 0]
            if valid.size == 0:
                self.table[block_id, il].fill(0)
                self.block_scales[block_id, il] = 1.0
                continue
            bins = self._to_bin(valid)
            counts = np.bincount(bins, minlength=self.n_bins).astype(np.float64)
            mx = float(counts.max())
            scale = max(1.0, mx / 127.0)
            q = np.clip(np.round(counts / scale), 0, 127).astype(np.int8)
            self.table[block_id, il] = q
            self.block_scales[block_id, il] = np.float32(scale)

    def reconstruct_rp(
        self,
        prefix_block_ids: Sequence[int],
        suffix_ids: np.ndarray,
        layer_idx: int,
        idf_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Additively sum cached prefix block ``int8`` rows + fresh suffix counts."""
        bin_counts = np.zeros(self.n_bins, dtype=np.float64)
        for bid in prefix_block_ids:
            bin_counts += (
                self.table[bid, layer_idx].astype(np.float64)
                * float(self.block_scales[bid, layer_idx])
            )

        # Expand prefix bin counts back to E experts proportionally (uniform within bin)
        expert_counts = np.zeros(self.n_experts, dtype=np.float64)
        if bin_counts.sum() > 0.0:
            if self.n_bins == self.n_experts:
                expert_counts += bin_counts
            else:
                for b in range(self.n_bins):
                    if bin_counts[b] <= 0.0:
                        continue
                    lo = b * self.bin_size
                    hi = min(self.n_experts, (b + 1) * self.bin_size)
                    if hi > lo:
                        expert_counts[lo:hi] += bin_counts[b] / float(hi - lo)

        # Add exact fresh suffix counts
        if suffix_ids.size > 0:
            valid = suffix_ids[:, layer_idx, :].ravel()
            valid = valid[valid >= 0]
            if valid.size:
                expert_counts += np.bincount(valid, minlength=self.n_experts).astype(np.float64)

        if idf_weights is not None:
            expert_counts *= idf_weights

        s = float(expert_counts.sum())
        if s > 0.0:
            expert_counts /= s
        return expert_counts


# ---------------------------------------------------------------------------
# Component 3: Exact ClassLRU Simulator (mirrors llama-moe-cache.cpp / moe-cache-tune.py)
# ---------------------------------------------------------------------------


class ExactClassLRU:
    """Exact ``moe_cache_lru`` simulator with float32 CRF & 8 frequency classes."""

    N_CLASS = 8
    CRF_HALF_LIFE = 128.0

    def __init__(self, layers: Sequence[int], n_expert: int, n_slots: int) -> None:
        self.layers = list(layers)
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.slot_map: dict[int, list[int]] = {il: [n_slots] * n_expert for il in self.layers}
        self.key_of: list[int] = [-1] * n_slots
        self.prev: list[int] = [s - 1 for s in range(n_slots)]
        self.next: list[int] = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head: list[int] = [0] + [-1] * (self.N_CLASS - 1) if n_slots > 0 else [-1] * self.N_CLASS
        self.tail: list[int] = [n_slots - 1] + [-1] * (self.N_CLASS - 1) if n_slots > 0 else [-1] * self.N_CLASS
        self.list_of: list[int] = [0] * n_slots
        self.n_filled = 0
        self.crf: dict[int, float] = {}
        self.last_use: dict[int, int] = {}
        self.clock: dict[int, int] = {il: 0 for il in self.layers}
        self.seen: list[int] = [0] * n_expert
        self.seen_gen = 0

    def move(self, s: int, c: int) -> None:
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        prev, nxt, head, tail = self.prev, self.next, self.head, self.tail
        if prev[s] >= 0:
            nxt[prev[s]] = nxt[s]
        else:
            head[frm] = nxt[s]
        if nxt[s] >= 0:
            prev[nxt[s]] = prev[s]
        else:
            tail[frm] = prev[s]
        prev[s] = tail[c]
        nxt[s] = -1
        if tail[c] >= 0:
            nxt[tail[c]] = s
        else:
            head[c] = s
        tail[c] = s
        self.list_of[s] = c

    def class_of(self, key: int) -> int:
        val = max(1.0, self.crf[key])
        return min(self.N_CLASS - 1, max(0, int(_f32(math.log2(val)))))

    def decayed_crf(self, il: int, key: int) -> float:
        crf = self.crf.get(key, 0.0)
        if crf == 0.0:
            return 0.0
        x = _f32(_f32(-(self.clock[il] - self.last_use[key])) / self.CRF_HALF_LIFE)
        return _f32(crf * _f32(2.0 ** x))

    def use(self, il: int, key: int) -> None:
        self.crf[key] = _f32(self.decayed_crf(il, key) + 1.0)
        self.last_use[key] = self.clock[il]

    def is_selected(self, il: int, key: int) -> bool:
        return (
            key >= 0
            and (key // self.n_expert) == il
            and self.seen[key % self.n_expert] == self.seen_gen
        )

    def victim(self, il: int) -> int:
        res = -1
        res_score = -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0 and self.is_selected(il, self.key_of[s]):
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s
            age = self.clock[key // self.n_expert] - self.last_use[key]
            score = math.ldexp(float(age), -c)
            if score > res_score:
                res = s
                res_score = score
        if res < 0:
            raise RuntimeError("no MoE cache victim")
        return res

    def warm_seed_crf(self, il: int, predicted_scores: np.ndarray, alpha: float = 16.0) -> None:
        """Warm-seed ``crf`` priority scores from prefill ``r_p T`` (zero PCIe stall)."""
        s_arr = np.maximum(0.0, np.asarray(predicted_scores, dtype=np.float64))
        mx = float(s_arr.max()) if s_arr.size else 1.0
        if mx > 0.0:
            s_arr = s_arr / mx
        clk = self.clock[il]
        for e in range(self.n_expert):
            val = _f32(alpha * float(s_arr[e]))
            if val <= 0.05:
                continue
            key = il * self.n_expert + e
            prev = self.decayed_crf(il, key)
            if val > prev:
                self.crf[key] = val
                self.last_use[key] = clk
                slot = self.slot_map[il][e]
                if slot < self.n_slots:
                    self.move(slot, self.class_of(key))

    def plan(
        self,
        il: int,
        ids: Sequence[int],
        n_used: int,
        n_zero: int,
        n_cpu: int | Callable[[int], int],
    ) -> tuple[int, int, int, int]:
        """Run one ``moe_cache_lru::plan`` call; return ``(hits, pcie_uploads, cpu_execs, uniq_count)``."""
        self.seen_gen += 1
        seen = self.seen
        gen = self.seen_gen
        uniq: list[int] = []
        for e in ids:
            if seen[e] != gen:
                seen[e] = gen
                uniq.append(e)
        if len(uniq) > self.n_slots:
            raise RuntimeError(f"layer {il}: {len(uniq)} experts exceed {self.n_slots} slots")

        slots = self.slot_map[il]
        n_slots = self.n_slots
        n_tokens = max(1, len(ids) // max(1, n_used))
        misses: list[int] = []
        hits = 0
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            if slots[e] < n_slots:
                self.move(slots[e], self.class_of(key))
                hits += 1
            else:
                misses.append(e)

        n_c_target = n_cpu(len(misses)) if callable(n_cpu) else int(n_cpu)
        n_c = min(max(0, n_c_target), len(misses))
        n_cpu_done = 0
        if n_c > 0:
            misses.sort(key=lambda e: (self.crf[il * self.n_expert + e], e))
            token_zero = [0] * n_tokens
            n_keep = n_c
            i = 0
            while i < n_keep:
                e = misses[i]
                toks = [
                    it
                    for it in range(n_tokens)
                    if e in ids[it * n_used : (it + 1) * n_used]
                ]
                used = 0
                for it in toks:
                    used |= token_zero[it]
                z = ((~used) & (used + 1)).bit_length() - 1
                if z >= n_zero:
                    n_keep -= 1
                    misses[i], misses[n_keep] = misses[n_keep], misses[i]
                    continue
                for it in toks:
                    token_zero[it] |= 1 << z
                i += 1
            n_cpu_done = n_keep

        n_uploads = len(misses) - n_cpu_done
        for e in misses[n_cpu_done:]:
            s = self.victim(il)
            if self.key_of[s] >= 0:
                old_key = self.key_of[s]
                self.slot_map[old_key // self.n_expert][old_key % self.n_expert] = n_slots
            else:
                self.n_filled += 1
            key = il * self.n_expert + e
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))

        self.clock[il] += n_tokens
        return hits, n_uploads, n_cpu_done, len(uniq)


@dataclass(frozen=True)
class ClassLRUReplayStats:
    policy: str
    hbm_budget_frac: float
    cpu_share: float
    cache_reuse_prefix_frac: float
    n_slots: int
    total_expert_requests: int
    hbm_hits: int
    pcie_uploads: int
    cpu_offload_execs: int
    hbm_hit_rate: float
    pcie_miss_rate: float
    pcie_gib_transferred: float
    router_masked_experts: int
    kld: float


def replay_class_lru_comparison(
    spec: MoEModelSpec,
    heldout_sessions: Sequence[MoESessionTrace],
    predictor: GCVRidgePredictor,
    idf_weights: np.ndarray,
    hbm_budget_frac: float = 0.15,
    cpu_share: float = 0.0,
    ubatch_tokens: int = 4,
    cache_reuse_prefix_frac: float = 0.0,
    block_tokens: int = 64,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Compare Cold ClassLRU vs r_p T Warm-Seeded ClassLRU vs r_p T + ELDR on held-out traces."""
    n_layers = predictor.n_layers
    n_experts = spec.n_experts
    n_slots = max(spec.top_k * max(1, ubatch_tokens), int(round(hbm_budget_frac * n_layers * n_experts)))
    eff_alpha = (16.0 if cpu_share <= 0.0 else max(2.0, 16.0 * (1.0 - cpu_share))) if alpha is None else alpha

    # Pre-populate ELDR prefix block cache (when cache_reuse_prefix_frac > 0)
    eldr_cache: ELDRSignatureCache | None = None
    session_blocks: list[list[int]] = []
    if cache_reuse_prefix_frac > 0.0:
        max_blocks = sum(
            max(1, int(s.prefill_ids.shape[0] * cache_reuse_prefix_frac) // block_tokens)
            for s in heldout_sessions
        )
        eldr_cache = ELDRSignatureCache(max_blocks=max_blocks, n_layers=n_layers, n_experts=n_experts)
        bid = 0
        for s in heldout_sessions:
            cached_toks = int(s.prefill_ids.shape[0] * cache_reuse_prefix_frac)
            bids: list[int] = []
            for start in range(0, cached_toks - block_tokens + 1, block_tokens):
                eldr_cache.record_block(bid, s.prefill_ids[start : start + block_tokens])
                bids.append(bid)
                bid += 1
            session_blocks.append(bids)

    policies = (
        ("cold_class_lru", "none"),
        ("rp_T_warm_seeded_class_lru", "rp_T_only"),
    )
    if cache_reuse_prefix_frac > 0.0:
        policies = policies + (("rp_T_plus_eldr_cache_reuse", "rp_T_plus_eldr"),)

    results: list[ClassLRUReplayStats] = []
    for pol_name, seed_mode in policies:
        lru = ExactClassLRU(list(range(n_layers)), n_experts, n_slots)
        tot_req = tot_hits = tot_up = tot_cpu = 0

        for s_idx, sess in enumerate(heldout_sessions):
            cached_toks = int(sess.prefill_ids.shape[0] * cache_reuse_prefix_frac)
            if seed_mode != "none":
                suffix_pre = sess.prefill_ids[cached_toks:]
                for il in range(n_layers):
                    if seed_mode == "rp_T_plus_eldr" and eldr_cache is not None:
                        rp = eldr_cache.reconstruct_rp(
                            session_blocks[s_idx], suffix_pre, il, idf_weights=idf_weights[il]
                        )
                    else:
                        valid = suffix_pre[:, il, :].ravel()
                        valid = valid[valid >= 0]
                        rp = np.bincount(valid, minlength=n_experts).astype(np.float64)
                        if rp.sum() > 0:
                            rp = (rp * idf_weights[il])
                            rp /= rp.sum()
                    y_hat = predictor.predict_layer(il, rp)
                    lru.warm_seed_crf(il, y_hat, alpha=eff_alpha)

            # Convert decode stream into MCT1 records for replay parity
            sess_mct1 = sessions_to_mct1_trace([sess], MoEModelSpec(
                name=spec.name,
                n_layers=n_layers,
                n_experts=n_experts,
                top_k=spec.top_k,
                n_embd=spec.n_embd,
                n_kv_heads=spec.n_kv_heads,
                head_dim_kv=spec.head_dim_kv,
                kv_bytes_per_elem=spec.kv_bytes_per_elem,
                routed_expert_bytes_total=(spec.routed_expert_bytes_total // spec.n_layers) * n_layers,
                dense_and_attn_bytes=spec.dense_and_attn_bytes,
            ), ubatch_tokens=ubatch_tokens)
            for rec in sess_mct1.records:
                n_zero = min(rec.n_used, 64) if cpu_share > 0.0 else 0
                h, up, cp, uq = lru.plan(
                    rec.layer,
                    rec.ids,
                    rec.n_used,
                    n_zero,
                    lambda m: int(round(cpu_share * m)),
                )
                tot_hits += h
                tot_up += up
                tot_cpu += cp
                tot_req += uq

        pcie_gib = (tot_up * spec.bytes_per_expert) / float(1 << 30)
        results.append(
            ClassLRUReplayStats(
                policy=pol_name,
                hbm_budget_frac=hbm_budget_frac,
                cpu_share=cpu_share,
                cache_reuse_prefix_frac=cache_reuse_prefix_frac,
                n_slots=n_slots,
                total_expert_requests=tot_req,
                hbm_hits=tot_hits,
                pcie_uploads=tot_up,
                cpu_offload_execs=tot_cpu,
                hbm_hit_rate=round(tot_hits / max(1, tot_req), 6),
                pcie_miss_rate=round(tot_up / max(1, tot_req), 6),
                pcie_gib_transferred=round(pcie_gib, 4),
                router_masked_experts=0,
                kld=0.0,
            )
        )

    cold = results[0]
    warm = results[1]
    summary: dict[str, Any] = {
        "hbm_budget_frac": hbm_budget_frac,
        "cpu_share": cpu_share,
        "cache_reuse_prefix_frac": cache_reuse_prefix_frac,
        "eldr_bytes_per_block": eldr_cache.bytes_per_block if eldr_cache is not None else None,
        "policies": [asdict(r) for r in results],
        "delta_rp_T_vs_cold": {
            "hbm_hit_rate_pp": round((warm.hbm_hit_rate - cold.hbm_hit_rate) * 100.0, 3),
            "pcie_uploads_saved": cold.pcie_uploads - warm.pcie_uploads,
            "pcie_uploads_reduction_pct": round(
                ((cold.pcie_uploads - warm.pcie_uploads) / max(1, cold.pcie_uploads)) * 100.0, 2
            ),
            "pcie_gib_saved": round(cold.pcie_gib_transferred - warm.pcie_gib_transferred, 4),
        },
    }
    if len(results) >= 3:
        eldr = results[2]
        summary["delta_eldr_vs_suffix_only"] = {
            "hbm_hit_rate_pp": round((eldr.hbm_hit_rate - warm.hbm_hit_rate) * 100.0, 3),
            "pcie_uploads_saved": warm.pcie_uploads - eldr.pcie_uploads,
            "pcie_gib_saved": round(warm.pcie_gib_transferred - eldr.pcie_gib_transferred, 4),
        }
    return summary


# ---------------------------------------------------------------------------
# Component 4: h3-ncnn Style Graph-Lifetime HBM/DDR5 Memory Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorLifetime:
    """Symbolic graph tensor interval [first_op, last_op] in execution order."""

    name: str
    first_op: int
    last_op: int
    size_bytes: int
    stage: str = "graph"


class AllocationPool:
    """First-fit interval allocator mirroring ``h3-ncnn`` ``AllocationPool``."""

    def __init__(self, alignment: int = 256) -> None:
        self.alignment = alignment

    def plan(self, lifetimes: Sequence[TensorLifetime]) -> tuple[int, int, dict[str, int]]:
        """Return ``(pool_peak_bytes, naive_sum_bytes, offsets_by_name)``."""
        if not lifetimes:
            return 0, 0, {}
        ordered = sorted(lifetimes, key=lambda t: (t.first_op, t.last_op, -t.size_bytes))
        active: list[tuple[int, int, int]] = []  # (last_op, offset, end_offset)
        pool_peak = 0
        naive_sum = sum(t.size_bytes for t in lifetimes)
        offsets: dict[str, int] = {}

        for tensor in ordered:
            # Release tensors whose lifetime strictly ended before tensor.first_op
            active = [blk for blk in active if blk[0] >= tensor.first_op]
            occupied = sorted((blk[1], blk[2]) for blk in active)

            sz = _pad(tensor.size_bytes, self.alignment)
            cand_off = 0
            for start, end in occupied:
                if cand_off + sz <= start:
                    break
                if cand_off < end:
                    cand_off = _pad(end, self.alignment)

            offsets[tensor.name] = cand_off
            active.append((tensor.last_op, cand_off, cand_off + sz))
            pool_peak = max(pool_peak, cand_off + sz)

        return pool_peak, naive_sum, offsets


def two_fence_streaming_pool_bytes(
    layer_stream_bytes: Sequence[int],
    alignment: int = 256,
) -> int:
    """Compute ``h3-ncnn`` two-fence upper bound on device streaming staging buffers.

    Enumerates both ``fence_before`` (prefetch layer i+1 while layer i runs)
    and ``fence_between`` (single staging slot per layer) transfer schedules.
    """
    if not layer_stream_bytes:
        return 0
    # fence_before overlaps active layer i with prefetched layer i+1
    before_peak = max(
        _pad(layer_stream_bytes[i], alignment)
        + (_pad(layer_stream_bytes[i + 1], alignment) if i + 1 < len(layer_stream_bytes) else 0)
        for i in range(len(layer_stream_bytes))
    )
    # fence_between holds one active layer staging buffer at a time
    between_peak = max(_pad(b, alignment) for b in layer_stream_bytes)
    return max(before_peak, between_peak)


def _build_layer_graph_lifetimes(
    spec: MoEModelSpec,
    batch_size: int,
    ctx_len: int,
) -> list[TensorLifetime]:
    """Construct per-layer op execution lifetimes (attn QKV, FA scratch, MoE gate/up/down)."""
    lifetimes: list[TensorLifetime] = []
    hidden = batch_size * spec.n_embd * 2  # FP16 activation residual
    qkv = batch_size * spec.n_embd * 3 * 2
    attn_scores = batch_size * spec.n_kv_heads * 8 * ctx_len * 4  # FP32 scores scratch
    moe_act = batch_size * spec.top_k * spec.n_embd * 4  # FP32 intermediate dispatch
    routed_buf = batch_size * spec.top_k * spec.n_embd * 2

    op = 0
    lifetimes.append(TensorLifetime("residual_stream", 0, spec.n_layers * 5 + 1, hidden, "embed"))
    for il in range(spec.n_layers):
        # Op 0: attention norm + QKV proj
        lifetimes.append(TensorLifetime(f"L{il}.qkv_proj", op, op + 1, qkv, "attention"))
        # Op 1: FA / MLA attention scratch
        lifetimes.append(TensorLifetime(f"L{il}.attn_scratch", op + 1, op + 2, attn_scores, "attention"))
        # Op 2: MoE router + dispatch buffer
        lifetimes.append(TensorLifetime(f"L{il}.moe_dispatch", op + 2, op + 4, moe_act, "moe"))
        # Op 3: MoE up/gate/down output buffer
        lifetimes.append(TensorLifetime(f"L{il}.moe_out", op + 3, op + 4, routed_buf, "moe"))
        op += 5
    return lifetimes


def estimate_hybrid_memory_budget(
    spec: MoEModelSpec,
    hbm_budget_bytes: int = MI210_HBM_IDLE_FREE_BYTES,
    ddr5_budget_bytes: int = EPYC_DDR5_BUDGET_BYTES,
    ncmoe: int | None = None,
    ctx_len: int = 32768,
    batch_size: int = 1,
    moe_cache_gib: float = 0.0,
) -> dict[str, Any]:
    """Run ``h3-ncnn``-style graph-lifetime HBM/DDR5 placement & budget estimate."""
    lifetimes = _build_layer_graph_lifetimes(spec, batch_size=batch_size, ctx_len=ctx_len)
    pool = AllocationPool(alignment=spec.alignment)
    workspace_peak_bytes, naive_workspace_sum, _ = pool.plan(lifetimes)

    kv_cache_bytes = _pad(ctx_len * spec.kv_bytes_per_token(), spec.alignment)
    moe_cache_bytes = int(round(moe_cache_gib * (1 << 30)))
    layer_bytes = spec.routed_bytes_per_layer
    active_tok_stream = spec.top_k * spec.bytes_per_expert * max(1, batch_size)

    def _evaluate(n_cpu_layers: int) -> dict[str, Any]:
        n_cpu = max(0, min(spec.n_layers, n_cpu_layers))
        n_gpu = spec.n_layers - n_cpu
        resident_moe_hbm = n_gpu * layer_bytes
        host_moe_ddr5 = n_cpu * layer_bytes
        # Streaming pool bound only applies when layers are CPU-offloaded or cached via PCIe.
        paged_layers = [active_tok_stream] * (n_cpu if (n_cpu > 0 and moe_cache_bytes == 0) else 0)
        stream_pool = two_fence_streaming_pool_bytes(paged_layers, alignment=spec.alignment)
        total_hbm = (
            spec.dense_and_attn_bytes
            + resident_moe_hbm
            + kv_cache_bytes
            + workspace_peak_bytes
            + stream_pool
            + moe_cache_bytes
        )
        total_ddr5 = host_moe_ddr5 + spec.engram_host_bytes
        return {
            "ncmoe": n_cpu,
            "gpu_resident_moe_layers": n_gpu,
            "cpu_offloaded_moe_layers": n_cpu,
            "dense_and_attn_hbm_bytes": spec.dense_and_attn_bytes,
            "resident_moe_hbm_bytes": resident_moe_hbm,
            "kv_cache_hbm_bytes": kv_cache_bytes,
            "graph_workspace_peak_hbm_bytes": workspace_peak_bytes,
            "naive_workspace_sum_hbm_bytes": naive_workspace_sum,
            "workspace_aliasing_saving_pct": round(
                (1.0 - workspace_peak_bytes / max(1, naive_workspace_sum)) * 100.0, 2
            ),
            "two_fence_streaming_pool_hbm_bytes": stream_pool,
            "moe_cache_pool_hbm_bytes": moe_cache_bytes,
            "total_hbm_bytes": total_hbm,
            "total_hbm_gib": round(total_hbm / float(1 << 30), 3),
            "hbm_budget_gib": round(hbm_budget_bytes / float(1 << 30), 3),
            "hbm_headroom_gib": round((hbm_budget_bytes - total_hbm) / float(1 << 30), 3),
            "fits_hbm": total_hbm <= hbm_budget_bytes,
            "host_ddr5_moe_bytes": host_moe_ddr5,
            "host_ddr5_engram_bytes": spec.engram_host_bytes,
            "total_ddr5_bytes": total_ddr5,
            "total_ddr5_gib": round(total_ddr5 / float(1 << 30), 3),
            "ddr5_budget_gib": round(ddr5_budget_bytes / float(1 << 30), 3),
            "fits_ddr5": total_ddr5 <= ddr5_budget_bytes,
        }

    # Cascading placement: try fully_resident (ncmoe=0), then find smallest ncmoe fitting HBM!
    cascaded_ncmoe = spec.n_layers
    for cand_nc in range(0, spec.n_layers + 1):
        ev = _evaluate(cand_nc)
        if ev["fits_hbm"] and ev["fits_ddr5"]:
            cascaded_ncmoe = cand_nc
            break

    target_nc = cascaded_ncmoe if ncmoe is None else ncmoe
    evaluated = _evaluate(target_nc)
    evaluated["model"] = spec.name
    evaluated["ctx_len"] = ctx_len
    evaluated["batch_size"] = batch_size
    evaluated["recommended_cascaded_ncmoe"] = cascaded_ncmoe
    evaluated["fully_resident_hbm_gib"] = _evaluate(0)["total_hbm_gib"]
    return evaluated


# ---------------------------------------------------------------------------
# Component 5: MOE-CACHE-RANKSERVE-1 (token-load-weighted savings-per-byte residency)
# ---------------------------------------------------------------------------

RANKSERVE_GATE_THRESHOLD_PCT = 5.0
RANKSERVE_DEFAULT_HBM_MIB = 6144


@dataclass(frozen=True)
class RankServeHardwareModel:
    """Per-expert-call latency model: Zen 5 E22 DDR5-5600 CPU vs MI210 HBM2e + PCIe Gen4 H2D."""

    cpu_bw_gb_s: float = 360.0  # measured-class Zen 5 E22 DDR5-5600 expert exec bandwidth
    cpu_exec_us_per_mb: float | None = None  # explicit calibration (us per 1e6 bytes) overrides cpu_bw
    cpu_batch_exponent: float = 0.8  # CPU time ~ tokens**exp (sublinear batch factor)
    cpu_launch_us: float = 2.0
    pcie_bw_gb_s: float = 24.0
    pcie_overhead_us: float = 12.0
    gpu_bw_gb_s: float = 1200.0
    gpu_launch_us: float = 3.0
    gpu_token_slope: float = 0.02  # GPU per-extra-token compute growth over weight-read time

    @property
    def cpu_us_per_mb(self) -> float:
        if self.cpu_exec_us_per_mb is not None:
            return float(self.cpu_exec_us_per_mb)
        return 1000.0 / self.cpu_bw_gb_s

    def gpu_resident_time_us(self, expert_bytes: int, tokens: float) -> float:
        t = max(1.0, float(tokens))
        read = expert_bytes / (self.gpu_bw_gb_s * 1e3)
        return self.gpu_launch_us + read * (1.0 + self.gpu_token_slope * (t - 1.0))

    def cpu_exec_time_us(self, expert_bytes: int, tokens: float) -> float:
        t = max(1.0, float(tokens))
        return self.cpu_launch_us + (expert_bytes / 1e6) * self.cpu_us_per_mb * (t ** self.cpu_batch_exponent)

    def pcie_fetch_and_gpu_time_us(self, expert_bytes: int, tokens: float) -> float:
        fetch = self.pcie_overhead_us + expert_bytes / (self.pcie_bw_gb_s * 1e3)
        return fetch + self.gpu_resident_time_us(expert_bytes, tokens)

    def miss_path_time_us(self, expert_bytes: int, tokens: float) -> tuple[str, float]:
        cpu = self.cpu_exec_time_us(expert_bytes, tokens)
        gpu = self.pcie_fetch_and_gpu_time_us(expert_bytes, tokens)
        return ("cpu_exec", cpu) if cpu <= gpu else ("temp_gpu_fetch", gpu)

    def residency_savings_us(self, expert_bytes: int, tokens: float) -> float:
        miss = min(self.cpu_exec_time_us(expert_bytes, tokens), self.pcie_fetch_and_gpu_time_us(expert_bytes, tokens))
        return max(0.0, miss - self.gpu_resident_time_us(expert_bytes, tokens))


def rankserve_savings_per_byte(
    ema_load: float, ema_tokens: float, expert_bytes: int, hw: RankServeHardwareModel
) -> float:
    """``ema_load * residency_savings_us(bytes, ema_tokens) / max(1, bytes)``."""
    return float(ema_load) * hw.residency_savings_us(expert_bytes, ema_tokens) / max(1, expert_bytes)


class RankServeCache:
    """RankServe residency: online EMA load/token history, savings-per-byte admission, admission-free temp GPU exec."""

    def __init__(
        self,
        capacity_slots: int,
        expert_bytes: int,
        hw: RankServeHardwareModel | None = None,
        admission_margin: float = 1.25,
        ema_half_life: float = 2048.0,
        sample_size: int = 64,
        seed: int = 0,
    ) -> None:
        self.capacity = max(0, int(capacity_slots))
        self.expert_bytes = int(expert_bytes)
        self.hw = hw or RankServeHardwareModel()
        self.admission_margin = admission_margin
        self.ema_half_life = ema_half_life
        self.sample_size = max(1, sample_size)
        self._rng = random.Random(seed)
        self.step = 0
        self._hist: dict[tuple[int, int], list[float]] = {}  # key -> [load, token_sum, last_step]
        self._keys: list[tuple[int, int]] = []
        self._pos: dict[tuple[int, int], int] = {}
        self.hits = self.temp_gpu_fetches = self.cpu_exec_misses = 0
        self.admissions = self.evictions = 0
        self.pcie_bytes = 0
        self.time_us = 0.0

    def resident(self, il: int, e: int) -> bool:
        return (il, e) in self._pos

    def _decay(self, h: list[float]) -> float:
        return 2.0 ** (-(self.step - h[2]) / self.ema_half_life)

    def observe(self, il: int, e: int, tokens: float) -> None:
        h = self._hist.setdefault((il, e), [0.0, 0.0, float(self.step)])
        d = self._decay(h)
        h[0] = h[0] * d + 1.0
        h[1] = h[1] * d + float(tokens)
        h[2] = float(self.step)

    def score(self, il: int, e: int) -> float:
        h = self._hist.get((il, e))
        if h is None or h[0] <= 0.0:
            return 0.0
        d = self._decay(h)
        load = h[0] * d
        return rankserve_savings_per_byte(load, h[1] / h[0], self.expert_bytes, self.hw)

    def _min_resident(self) -> tuple[tuple[int, int], float]:
        keys = self._keys
        cand = keys if len(keys) <= self.sample_size else [keys[self._rng.randrange(len(keys))] for _ in range(self.sample_size)]
        best = min(cand, key=lambda k: (self.score(*k), k))
        return best, self.score(*best)

    def _admit(self, key: tuple[int, int]) -> None:
        self._pos[key] = len(self._keys)
        self._keys.append(key)
        self.admissions += 1

    def _evict(self, key: tuple[int, int]) -> None:
        i = self._pos.pop(key)
        last = self._keys.pop()
        if last != key:
            self._keys[i] = last
            self._pos[last] = i
        self.evictions += 1

    def access(self, il: int, e: int, tokens: float) -> tuple[str, float]:
        """Serve one expert call; returns ``(outcome, latency_us)``."""
        key = (il, e)
        self.observe(il, e, tokens)
        b = self.expert_bytes
        if key in self._pos:
            lat = self.hw.gpu_resident_time_us(b, tokens)
            self.hits += 1
            self.time_us += lat
            return "hit", lat
        path, lat = self.hw.miss_path_time_us(b, tokens)
        admit = False
        if self.capacity > 0:
            if len(self._keys) < self.capacity:
                admit = True
            else:
                vk, vs = self._min_resident()
                if self.score(il, e) > vs * self.admission_margin:
                    self._evict(vk)
                    admit = True
        if admit:
            self._admit(key)
            self.pcie_bytes += b  # fetch (critical-path for temp path, background for cpu path)
        if path == "cpu_exec":
            self.cpu_exec_misses += 1
        elif not admit:
            self.temp_gpu_fetches += 1  # admission-free staged execution, no eviction
            self.pcie_bytes += b
        self.time_us += lat
        outcome = path + ("+admit" if admit else "")
        return outcome, lat

    def process_record(self, il: int, ids: Sequence[int]) -> int:
        counts = Counter(int(x) for x in ids)
        for e, c in counts.items():
            self.access(il, e, c)
        self.step += 1
        return len(counts)


def rankserve_gate_verdict(gain_pct: float, threshold_pct: float = RANKSERVE_GATE_THRESHOLD_PCT) -> str:
    return "GO" if gain_pct >= threshold_pct else "STOP_ON_FUTILITY"


def _speedup_pct(base_ms: float, new_ms: float) -> float:
    return round((base_ms - new_ms) / base_ms * 100.0, 3) if base_ms > 0 else 0.0


def replay_rankserve_comparison(
    spec: MoEModelSpec,
    heldout_sessions: Sequence[MoESessionTrace],
    predictor: GCVRidgePredictor,
    idf_weights: np.ndarray,
    hbm_budget_mib: float = RANKSERVE_DEFAULT_HBM_MIB,
    ubatch_tokens: int = 4,
    hardware: RankServeHardwareModel | None = None,
    admission_margin: float = 1.25,
    gate_threshold_pct: float = RANKSERVE_GATE_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Equal-HBM-budget replay: ClassLRU vs KEEP-warm vs RankServe (zero router masking, KLD delta 0)."""
    hw = hardware or RankServeHardwareModel()
    n_layers = predictor.n_layers
    n_experts = spec.n_experts
    eb = spec.bytes_per_expert
    # Budget is nominal for the full model; scale by simulated layer fraction when layers are truncated.
    eff_bytes = hbm_budget_mib * (1 << 20) * n_layers / spec.n_layers
    n_slots = min(n_layers * n_experts, max(spec.top_k * max(1, ubatch_tokens), int(eff_bytes // max(1, eb))))
    sub_spec = MoEModelSpec(
        name=spec.name, n_layers=n_layers, n_experts=n_experts, top_k=spec.top_k, n_embd=spec.n_embd,
        n_kv_heads=spec.n_kv_heads, head_dim_kv=spec.head_dim_kv, kv_bytes_per_elem=spec.kv_bytes_per_elem,
        routed_expert_bytes_total=(spec.routed_expert_bytes_total // spec.n_layers) * n_layers,
        dense_and_attn_bytes=spec.dense_and_attn_bytes,
    )
    n_tokens = sum(int(s.decode_ids.shape[0]) for s in heldout_sessions)
    stats: dict[str, dict[str, Any]] = {}
    n_act = 0

    for pol in ("class_lru", "keep_warm", "rankserve"):
        lru = ExactClassLRU(list(range(n_layers)), n_experts, n_slots) if pol != "rankserve" else None
        rs = RankServeCache(n_slots, eb, hw, admission_margin=admission_margin) if pol == "rankserve" else None
        hits = acts = 0
        pcie_b = 0
        time_us = 0.0
        for sess in heldout_sessions:
            if pol == "keep_warm" and lru is not None:
                for il in range(n_layers):
                    valid = sess.prefill_ids[:, il, :].ravel()
                    valid = valid[valid >= 0]
                    rp = np.bincount(valid, minlength=n_experts).astype(np.float64)
                    if rp.sum() > 0:
                        rp = rp * idf_weights[il]
                        rp /= rp.sum()
                    lru.warm_seed_crf(il, predictor.predict_layer(il, rp), alpha=16.0)
            for rec in sessions_to_mct1_trace([sess], sub_spec, ubatch_tokens=ubatch_tokens).records:
                counts = Counter(rec.ids)
                acts += len(counts)
                if rs is not None:
                    rs.process_record(rec.layer, rec.ids)
                    continue
                assert lru is not None
                slots = lru.slot_map[rec.layer]
                for e, c in counts.items():
                    if slots[e] < n_slots:
                        hits += 1
                        time_us += hw.gpu_resident_time_us(eb, c)
                    else:
                        pcie_b += eb
                        time_us += hw.pcie_fetch_and_gpu_time_us(eb, c)
                lru.plan(rec.layer, rec.ids, rec.n_used, 0, 0)
        if rs is not None:
            hits, pcie_b, time_us = rs.hits, rs.pcie_bytes, rs.time_us
        n_act = acts
        stats[pol] = {
            "hit_rate": round(hits / max(1, acts), 6),
            "hbm_hits": hits,
            "pcie_bytes": int(pcie_b),
            "temp_gpu_fetches": rs.temp_gpu_fetches if rs else 0,
            "cpu_exec_misses": rs.cpu_exec_misses if rs else 0,
            "projected_tpot_ms": round(time_us / max(1, n_tokens) / 1000.0, 6),
        }

    cl, kw, rk = (stats[k]["projected_tpot_ms"] for k in ("class_lru", "keep_warm", "rankserve"))
    for pol, st in stats.items():
        t = st["projected_tpot_ms"]
        st["tpot_speedup_vs_class_lru_pct"] = _speedup_pct(cl, t)
        st["tpot_speedup_vs_keep_warm_pct"] = _speedup_pct(kw, t)
    best_name = "class_lru" if cl <= kw else "keep_warm"
    gain = _speedup_pct(min(cl, kw), rk)
    return {
        "n_sessions": len(heldout_sessions),
        "n_tokens": n_tokens,
        "n_expert_activations": n_act,
        "hbm_budget_mib": hbm_budget_mib,
        "effective_hbm_slots": n_slots,
        "kld_delta": 0.0,
        "router_masked_experts": 0,
        "hardware_model": asdict(hw),
        "policies": stats,
        "gate": {
            "threshold_pct": gate_threshold_pct,
            "best_baseline": best_name,
            "projected_tpot_gain_pct": gain,
            "verdict": rankserve_gate_verdict(gain, gate_threshold_pct),
        },
        "gate_verdict": rankserve_gate_verdict(gain, gate_threshold_pct),
    }


def build_c24_cpushare_collapse_diagnosis_spec() -> dict[str, Any]:
    """Design spec for the bounded C24-MOE-CACHE-CPUSHARE-SMOKE diagnostic."""
    return {
        "task_id": "C24-MOE-CACHE-CPUSHARE-SMOKE",
        "observed": {"static_cpu_share": 0.5, "tpot_delta_pct": -86.6},
        "hypotheses": [
            {"id": "H1_sync_barrier", "claim": "Static split forces a PCIe/CPU synchronization barrier on every split layer; GPU waits for the slower CPU half."},
            {"id": "H2_cold_thrash", "claim": "Offloading the coldest 50% of misses to CPU leaves cold experts thrashing split layers while hot misses still pay PCIe uploads."},
            {"id": "H3_single_token_cpu", "claim": "Single-token CPU decode contends for memory bandwidth/threads with the host feeding PCIe."},
            {"id": "H4_static_vs_dynamic", "claim": "A static share ignores token load; RankServe picks cpu_exec vs temp_gpu_fetch per miss from the latency crossover."},
        ],
        "bounded_checks": {
            "cpu_share_sweep": [0.0, 0.1, 0.25, 0.5],
            "counters": ["barrier_time_us", "pcie_bytes", "cpu_exec_misses", "tpot_ms"],
            "max_runtime_min": 30,
            "resource": "MI210 + EPYC E22, single region claim, no production registry edits",
        },
        "decision_rule": "Collapse attributed to the barrier if barrier_time_us grows monotonically with cpu_share and explains >=50% of TPOT loss; otherwise cold-expert thrash (pcie_bytes up) or CPU contention.",
        "rankserve_contrast": "Dynamic per-miss path selection; no forced barrier on hits; admission-free temp GPU execution avoids evicting hot residents.",
    }


def _build_rankserve_evaluation(
    q38_held: Sequence[MoESessionTrace], q38_pred: GCVRidgePredictor, q38_idf: np.ndarray, q38_info: dict[str, Any],
    ds_held: Sequence[MoESessionTrace], ds_pred: GCVRidgePredictor, ds_idf: np.ndarray, ds_info: dict[str, Any],
    hbm_budget_mib: float = RANKSERVE_DEFAULT_HBM_MIB,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "task_id": "MOE-CACHE-RANKSERVE-1",
        "hbm_budget_mib": hbm_budget_mib,
        "models": {
            "q38fn": {"trace_provenance": q38_info,
                      "replay": replay_rankserve_comparison(Q38FN_SPEC, q38_held, q38_pred, q38_idf, hbm_budget_mib)},
            "ds41": {"trace_provenance": ds_info,
                     "replay": replay_rankserve_comparison(DS41_SPEC, ds_held, ds_pred, ds_idf, hbm_budget_mib)},
        },
        "c24_cpushare_collapse_diagnosis": build_c24_cpushare_collapse_diagnosis_spec(),
    }


def run_rankserve_offline_evaluation(
    q38fn_root: Path = INF72_RT1_Q38FN_ROOT,
    verify_sha256: bool = True,
    max_layers_q38fn: int | None = None,
    hbm_budget_mib: float = RANKSERVE_DEFAULT_HBM_MIB,
) -> dict[str, Any]:
    q_tr, q_he, q_info = load_inf72_q38fn_sessions(q38fn_root, 16, verify_sha256, max_layers_q38fn)
    q_l = q_tr[0].prefill_ids.shape[1]
    q_pred = GCVRidgePredictor(q_l, Q38FN_SPEC.n_experts)
    q_pred.fit_all_layers(q_tr)
    q_idf = _compute_idf_weights(q_tr, q_l, Q38FN_SPEC.n_experts)
    d_tr, d_he, d_info = generate_calibrated_ds41_sessions()
    d_pred = GCVRidgePredictor(DS41_SPEC.n_layers, DS41_SPEC.n_experts)
    d_pred.fit_all_layers(d_tr)
    d_idf = _compute_idf_weights(d_tr, DS41_SPEC.n_layers, DS41_SPEC.n_experts)
    return _build_rankserve_evaluation(q_he, q_pred, q_idf, q_info, d_he, d_pred, d_idf, d_info, hbm_budget_mib)


# ---------------------------------------------------------------------------
# Component 6: DS41-VERIFY-3-HYBRID-STATIC-PARITY-1 (static/slow-epoch hot-expert
# HBM residency + exact CPU cold execution, concurrent critical-path scorer)
# ---------------------------------------------------------------------------

HYBRID_STATIC_TASK_ID = "DS41-VERIFY-3-HYBRID-STATIC-PARITY-1"
HYBRID_STATIC_PROMOTION_SPEEDUP = 1.05  # stop rule: <1.05x vs whole-layer -ncmoe => retain whole-layer
HYBRID_RESIDUAL_HBM_GIB = (4.0, 8.0, 16.0, 24.0)  # residual MI210 HBM after DSpark/KV/attention

ExpertKey = tuple[int, int]  # (layer, expert)


@dataclass(frozen=True)
class HybridCriticalPathModel:
    """Concurrent CPU || (GPU + copy) per-layer-step latency model.

    Defaults reproduce the P4 anchors for an 18.8 MB DS41 MXFP4 expert: PCIe Gen4
    copy ``~783 us`` vs EPYC DDR5-5600 exact CPU execution ``~37.6 us`` (35-39 us
    band) => ``~21``-use break-even, so on-demand decode paging is closed.
    """

    ddr5_bw_gb_s: float = 500.0  # effective per-expert DDR5 stream bandwidth (NPS4, 485.9-539.3 GB/s)
    pcie_bw_gb_s: float = 24.0  # MI210 PCIe Gen4 effective H2D
    gpu_hbm_bw_gb_s: float = 1200.0  # MI210 HBM2e effective resident-expert read
    cpu_launch_us: float = 0.0
    gpu_launch_us: float = 0.0
    pcie_overhead_us: float = 0.0
    cpu_token_exponent: float = 0.2  # sublinear weight-once CPU scaling: t(m) = t(1) * m**exp
    gpu_token_slope: float = 0.02
    ddr5_contention_factor: float = 1.0  # DDR5 GB/s lost per GB/s of concurrent PCIe DMA from host DDR5
    min_ddr5_fraction: float = 0.05
    activation_bytes_per_token: int = 0  # hidden-state PCIe round trip when a layer step is split CPU+GPU

    def effective_ddr5_bw_gb_s(self, concurrent_pcie_gb_s: float = 0.0) -> float:
        lost = self.ddr5_contention_factor * max(0.0, float(concurrent_pcie_gb_s))
        return max(self.ddr5_bw_gb_s * self.min_ddr5_fraction, self.ddr5_bw_gb_s - lost)

    def cpu_expert_us(self, expert_bytes: int, tokens: float = 1.0, concurrent_pcie_gb_s: float = 0.0) -> float:
        t = max(1.0, float(tokens))
        bw = self.effective_ddr5_bw_gb_s(concurrent_pcie_gb_s)
        return self.cpu_launch_us + expert_bytes / (bw * 1e3) * (t ** self.cpu_token_exponent)

    def gpu_expert_us(self, expert_bytes: int, tokens: float = 1.0) -> float:
        t = max(1.0, float(tokens))
        return self.gpu_launch_us + expert_bytes / (self.gpu_hbm_bw_gb_s * 1e3) * (1.0 + self.gpu_token_slope * (t - 1.0))

    def pcie_copy_us(self, n_bytes: int) -> float:
        return self.pcie_overhead_us + n_bytes / (self.pcie_bw_gb_s * 1e3) if n_bytes > 0 else 0.0

    def activation_us(self, n_tokens: int) -> float:
        b = self.activation_bytes_per_token * max(0, int(n_tokens))
        return b / (self.pcie_bw_gb_s * 1e3) if b > 0 else 0.0

    def pcie_vs_ddr5_ratio(self, expert_bytes: int) -> float:
        return self.pcie_copy_us(expert_bytes) / self.cpu_expert_us(expert_bytes, 1.0)

    def break_even_uses(self, expert_bytes: int) -> int:
        """Uses needed for one PCIe copy to amortize vs exact CPU execution (P4 definition: copy / CPU-use)."""
        return int(math.ceil(self.pcie_copy_us(expert_bytes) / self.cpu_expert_us(expert_bytes, 1.0)))

    def net_break_even_uses(self, expert_bytes: int) -> float:
        """Stricter: copy / (CPU - GPU) per-use saving; ``inf`` if GPU never wins."""
        gain = self.cpu_expert_us(expert_bytes, 1.0) - self.gpu_expert_us(expert_bytes, 1.0)
        return math.inf if gain <= 0 else self.pcie_copy_us(expert_bytes) / gain

    def sublinear_cpu_scaling(self, expert_bytes: int, tokens: Sequence[int] = (1, 2, 3, 4, 5, 6, 8)) -> list[dict[str, float]]:
        """Apex Fig. 3c-style check: per-token CPU efficiency ``m * t(1) / t(m)`` (>1 => sublinear)."""
        t1 = self.cpu_expert_us(expert_bytes, 1.0)
        return [
            {"tokens": int(m), "cpu_us": round(self.cpu_expert_us(expert_bytes, m), 4),
             "linear_us": round(m * t1, 4), "efficiency": round(m * t1 / self.cpu_expert_us(expert_bytes, m), 4)}
            for m in tokens
        ]


def group_micro_batch(ids: Sequence[int], reread_guard: bool = True) -> list[tuple[int, int]]:
    """``CoX-MoE`` micro-batch re-read guard.

    Guarded: each expert shared by several tokens of one micro-batch is read once
    (``(expert, n_tokens)`` weight-once group). Unguarded: every token occurrence
    re-reads the expert weights (``(expert, 1)`` repeated) -- the double-counting /
    thrash pattern intake-3396 warns against.
    """
    if reread_guard:
        return sorted(Counter(int(x) for x in ids if int(x) >= 0).items())
    return [(int(x), 1) for x in ids if int(x) >= 0]


def _layer_bytes_fn(expert_bytes: int | Sequence[int]) -> Callable[[int], int]:
    if isinstance(expert_bytes, (int, np.integer)):
        b = int(expert_bytes)
        return lambda _il: b
    arr = [int(x) for x in expert_bytes]
    return lambda il: arr[il]


def whole_layer_placement(
    n_layers: int, n_experts: int, expert_bytes: int | Sequence[int], budget_bytes: float
) -> set[ExpertKey]:
    """Whole-layer ``-ncmoe`` baseline: GPU keeps the LAST layers' full expert banks within budget."""
    bfn = _layer_bytes_fn(expert_bytes)
    used = 0
    resident: set[ExpertKey] = set()
    for il in range(n_layers - 1, -1, -1):
        layer_b = bfn(il) * n_experts
        if used + layer_b > budget_bytes:
            break
        used += layer_b
        resident.update((il, e) for e in range(n_experts))
    return resident


class HybridStaticPlacementScorer:
    """Critical-path ``sum_steps max(CPU, GPU + copy + act)`` scorer over MCT1 layer steps.

    Cold (non-resident) experts run exactly on CPU (no on-demand PCIe paging); resident
    experts run from HBM. Maintains per-step CPU/GPU totals so ``MoEpic`` local exchange
    can update/rollback incrementally.
    """

    def __init__(
        self,
        records: Sequence[MCT1Record],
        expert_bytes: int | Sequence[int],
        hw: HybridCriticalPathModel | None = None,
        reread_guard: bool = True,
    ) -> None:
        self.hw = hw or HybridCriticalPathModel()
        self.bytes_of = _layer_bytes_fn(expert_bytes)
        self.reread_guard = reread_guard
        self.steps: list[list[tuple[ExpertKey, int]]] = []
        self.step_tokens: list[int] = []
        self.key_steps: dict[ExpertKey, list[int]] = {}
        self.reread_bytes_avoided = 0
        for rec in records:
            groups = group_micro_batch(rec.ids, reread_guard)
            si = len(self.steps)
            self.steps.append([((rec.layer, e), c) for e, c in groups])
            self.step_tokens.append(max(1, len(rec.ids) // max(1, rec.n_used)))
            b = self.bytes_of(rec.layer)
            for e, c in groups:
                lst = self.key_steps.setdefault((rec.layer, e), [])
                if not lst or lst[-1] != si:
                    lst.append(si)
                if reread_guard:
                    self.reread_bytes_avoided += (c - 1) * b
        self._cpu: list[float] = []
        self._gpu: list[float] = []
        self._step_us: list[float] = []
        self.resident: set[ExpertKey] = set()
        self.total_us = 0.0

    # -- per-expert costs ------------------------------------------------
    def _cpu_cost(self, key: ExpertKey, c: int) -> float:
        return self.hw.cpu_expert_us(self.bytes_of(key[0]), c)

    def _gpu_cost(self, key: ExpertKey, c: int) -> float:
        return self.hw.gpu_expert_us(self.bytes_of(key[0]), c)

    def _combine(self, si: int, cpu: float, gpu: float) -> float:
        act = self.hw.activation_us(self.step_tokens[si]) if (cpu > 0.0 and gpu > 0.0) else 0.0
        return max(cpu, gpu + act)

    def first_order_scores(self) -> dict[ExpertKey, float]:
        """Per-HBM-byte savings ``sum_uses (cpu_us - gpu_us) / bytes`` (ignores max/activation coupling)."""
        out: dict[ExpertKey, float] = {}
        for step in self.steps:
            for key, c in step:
                out[key] = out.get(key, 0.0) + (self._cpu_cost(key, c) - self._gpu_cost(key, c))
        return {k: v / max(1, self.bytes_of(k[0])) for k, v in out.items()}

    def greedy_placement(self, budget_bytes: float, scores: dict[ExpertKey, float] | None = None) -> set[ExpertKey]:
        sc = scores if scores is not None else self.first_order_scores()
        used = 0
        res: set[ExpertKey] = set()
        for k in sorted(sc, key=lambda k: (-sc[k], k)):
            b = self.bytes_of(k[0])
            if sc[k] <= 0.0 or used + b > budget_bytes:
                continue
            res.add(k)
            used += b
        return res

    def placement_bytes(self, resident: set[ExpertKey]) -> int:
        return sum(self.bytes_of(k[0]) for k in resident)

    # -- evaluation --------------------------------------------------------
    def set_placement(self, resident: set[ExpertKey]) -> float:
        self.resident = set(resident)
        self._cpu, self._gpu, self._step_us = [], [], []
        for si, step in enumerate(self.steps):
            cpu = gpu = 0.0
            for key, c in step:
                if key in self.resident:
                    gpu += self._gpu_cost(key, c)
                else:
                    cpu += self._cpu_cost(key, c)
            self._cpu.append(cpu)
            self._gpu.append(gpu)
            self._step_us.append(self._combine(si, cpu, gpu))
        self.total_us = float(sum(self._step_us))
        return self.total_us

    def hit_rates(self, resident: set[ExpertKey] | None = None) -> dict[str, float]:
        """RT-7 hit rates: count-weighted (per access) and byte-weighted (per weight byte read)."""
        res = self.resident if resident is None else resident
        acc = hit = 0
        acc_b = hit_b = 0
        for step in self.steps:
            for key, _c in step:
                b = self.bytes_of(key[0])
                acc += 1
                acc_b += b
                if key in res:
                    hit += 1
                    hit_b += b
        return {
            "count_weighted_hit_rate": round(hit / max(1, acc), 6),
            "byte_weighted_hit_rate": round(hit_b / max(1, acc_b), 6),
            "accesses": acc,
            "bytes_read": acc_b,
            "hbm_hit_bytes": hit_b,
        }

    def _apply_toggle(self, key: ExpertKey, to_gpu: bool, touched: dict[int, tuple[float, float, float]]) -> None:
        for si in self.key_steps.get(key, ()):
            if si not in touched:
                touched[si] = (self._cpu[si], self._gpu[si], self._step_us[si])
            for k, c in self.steps[si]:
                if k != key:
                    continue
                cc, gc = self._cpu_cost(k, c), self._gpu_cost(k, c)
                if to_gpu:
                    self._cpu[si] -= cc
                    self._gpu[si] += gc
                else:
                    self._gpu[si] -= gc
                    self._cpu[si] += cc
            self._cpu[si] = max(0.0, self._cpu[si])
            self._gpu[si] = max(0.0, self._gpu[si])

    def try_exchange(self, out_key: ExpertKey | None, in_key: ExpertKey | None, eps_us: float = 1e-9) -> tuple[bool, float]:
        """Apply swap, keep iff critical path strictly improves by > eps; else exact rollback."""
        touched: dict[int, tuple[float, float, float]] = {}
        if out_key is not None:
            self._apply_toggle(out_key, False, touched)
        if in_key is not None:
            self._apply_toggle(in_key, True, touched)
        delta = 0.0
        for si, (_c, _g, old) in touched.items():
            new = self._combine(si, self._cpu[si], self._gpu[si])
            self._step_us[si] = new
            delta += new - old
        if delta < -eps_us:
            if out_key is not None:
                self.resident.discard(out_key)
            if in_key is not None:
                self.resident.add(in_key)
            self.total_us += delta
            return True, delta
        for si, (c, g, s) in touched.items():  # rollback
            self._cpu[si], self._gpu[si], self._step_us[si] = c, g, s
        return False, delta

    def moepic_local_exchange(
        self, budget_bytes: float, max_rounds: int = 256, frontier: int = 32, eps_us: float = 1e-9
    ) -> dict[str, Any]:
        """``MoEpic`` 1-swap local exchange on the current placement with rollback on worse critical path."""
        scores = self.first_order_scores()
        start = self.total_us
        accepted = rolled_back = 0
        for _ in range(max(0, max_rounds)):
            improved = False
            res_sorted = sorted(self.resident, key=lambda k: (scores.get(k, 0.0), k))[:frontier]
            cand = sorted((k for k in scores if k not in self.resident), key=lambda k: (-scores[k], k))[:frontier]
            used = self.placement_bytes(self.resident)
            for ck in cand:
                cb = self.bytes_of(ck[0])
                outs: list[ExpertKey | None] = [None] if used + cb <= budget_bytes else []
                outs += [r for r in res_sorted if used - self.bytes_of(r[0]) + cb <= budget_bytes]
                for rk in outs:
                    ok, _d = self.try_exchange(rk, ck, eps_us)
                    if ok:
                        accepted += 1
                        improved = True
                        break
                    rolled_back += 1
                if improved:
                    break
            if not improved:
                break
        assert self.placement_bytes(self.resident) <= budget_bytes
        return {
            "accepted_swaps": accepted,
            "rolled_back_swaps": rolled_back,
            "start_us": round(start, 4),
            "final_us": round(self.total_us, 4),
            "improvement_us": round(start - self.total_us, 4),
        }


def replay_on_demand_pcie_lru(
    records: Sequence[MCT1Record],
    expert_bytes: int | Sequence[int],
    budget_bytes: float,
    hw: HybridCriticalPathModel | None = None,
    reread_guard: bool = True,
) -> dict[str, Any]:
    """Closed arm: dynamic LRU HBM cache paging misses over PCIe at decode time (GPU + copy path).

    With ``reread_guard`` the experts of the current micro-batch are pinned so they cannot be
    evicted (and re-copied) by sibling tokens of the same step.
    """
    from collections import OrderedDict

    hw = hw or HybridCriticalPathModel()
    bfn = _layer_bytes_fn(expert_bytes)
    lru: OrderedDict[ExpertKey, int] = OrderedDict()
    used = 0
    total = 0.0
    hits = acc = 0
    hit_b = acc_b = pcie_b = 0
    for rec in records:
        groups = group_micro_batch(rec.ids, reread_guard)
        pinned = {(rec.layer, e) for e, _ in groups} if reread_guard else set()
        gpu = copy_b = 0.0
        for e, c in groups:
            key = (rec.layer, e)
            b = bfn(rec.layer)
            acc += 1
            acc_b += b
            if key in lru:
                lru.move_to_end(key)
                hits += 1
                hit_b += b
            else:
                copy_b += b
                if b <= budget_bytes:
                    while used + b > budget_bytes and lru:
                        victim = next((k for k in lru if k not in pinned), None)
                        if victim is None:
                            break
                        used -= lru.pop(victim)
                    if used + b <= budget_bytes:
                        lru[key] = b
                        used += b
            gpu += hw.gpu_expert_us(b, c)
        pcie_b += int(copy_b)
        total += gpu + hw.pcie_copy_us(int(copy_b))
    return {
        "total_us": round(total, 4),
        "count_weighted_hit_rate": round(hits / max(1, acc), 6),
        "byte_weighted_hit_rate": round(hit_b / max(1, acc_b), 6),
        "pcie_bytes": pcie_b,
    }


def replay_slow_epoch_placement(
    records: Sequence[MCT1Record],
    expert_bytes: int | Sequence[int],
    budget_bytes: float,
    initial: set[ExpertKey],
    hw: HybridCriticalPathModel | None = None,
    epoch_steps: int = 4096,
    reread_guard: bool = True,
) -> dict[str, Any]:
    """Slow-epoch re-placement: refit hot set from the previous epoch; migrate in background.

    Departing experts drop to CPU at the epoch boundary; arrivals become resident only once
    their PCIe copy completes. While migration DMA runs, CPU DDR5 bandwidth is reduced by the
    concurrent contention term.
    """
    hw = hw or HybridCriticalPathModel()
    bfn = _layer_bytes_fn(expert_bytes)
    active = set(initial)
    pending: set[ExpertKey] = set()
    remaining_b = 0.0
    total = 0.0
    migrated = 0
    n = len(records)
    for start in range(0, n, max(1, epoch_steps)):
        if start > 0:
            prev = HybridStaticPlacementScorer(records[max(0, start - epoch_steps):start], expert_bytes, hw, reread_guard)
            target = prev.greedy_placement(budget_bytes)
            active = (active | pending) & target
            pending = target - active
            remaining_b = float(sum(bfn(k[0]) for k in pending))
            migrated += int(remaining_b)
        for rec in records[start:start + epoch_steps]:
            contend = hw.pcie_bw_gb_s if remaining_b > 0 else 0.0
            cpu = gpu = 0.0
            for e, c in group_micro_batch(rec.ids, reread_guard):
                key = (rec.layer, e)
                b = bfn(rec.layer)
                if key in active:
                    gpu += hw.gpu_expert_us(b, c)
                else:
                    cpu += hw.cpu_expert_us(b, c, contend)
            n_tok = max(1, len(rec.ids) // max(1, rec.n_used))
            act = hw.activation_us(n_tok) if (cpu > 0 and gpu > 0) else 0.0
            step = max(cpu, gpu + act)
            total += step
            if remaining_b > 0:
                remaining_b -= step * hw.pcie_bw_gb_s * 1e3
                if remaining_b <= 0:
                    active |= pending
                    pending = set()
                    remaining_b = 0.0
    return {"total_us": round(total, 4), "migrated_bytes": migrated, "epoch_steps": epoch_steps}


def hybrid_static_verdict(best_static_speedup: float, threshold: float = HYBRID_STATIC_PROMOTION_SPEEDUP) -> str:
    return "PROMOTE_STATIC_HOT_HBM" if best_static_speedup >= threshold else "RETAIN_WHOLE_LAYER_NCMOE"


def _hybrid_arm_recorder(
    held: HybridStaticPlacementScorer, arms: dict[str, dict[str, Any]]
) -> Callable[..., None]:
    def _arm(name: str, res: set[ExpertKey], extra: dict[str, Any] | None = None) -> None:
        us = held.set_placement(res)
        arms[name] = {"total_us": round(us, 4), "hbm_bytes": held.placement_bytes(res),
                      **held.hit_rates(res), **(extra or {})}
    return _arm


def replay_hybrid_static_comparison(
    spec: MoEModelSpec,
    train_sessions: Sequence[MoESessionTrace],
    heldout_sessions: Sequence[MoESessionTrace],
    residual_hbm_gib: Sequence[float] = HYBRID_RESIDUAL_HBM_GIB,
    hw: HybridCriticalPathModel | None = None,
    ubatch_tokens: int = 4,
    reread_guard: bool = True,
    moepic_rounds: int = 64,
    epoch_steps: int = 4096,
) -> dict[str, Any]:
    """Equal-HBM static-vs-whole-layer critical-path rankings on held-out traces.

    Placement is fit on ``train_sessions`` only; all arms are scored on held-out records.
    """
    hw = hw or HybridCriticalPathModel(activation_bytes_per_token=2 * 2 * spec.n_embd)
    n_layers = int(heldout_sessions[0].decode_ids.shape[1])
    sub = MoEModelSpec(
        name=spec.name, n_layers=n_layers, n_experts=spec.n_experts, top_k=spec.top_k, n_embd=spec.n_embd,
        n_kv_heads=spec.n_kv_heads, head_dim_kv=spec.head_dim_kv, kv_bytes_per_elem=spec.kv_bytes_per_elem,
        routed_expert_bytes_total=spec.bytes_per_expert * spec.n_experts * n_layers,
        dense_and_attn_bytes=spec.dense_and_attn_bytes,
    )
    eb = spec.bytes_per_expert
    train_recs = sessions_to_mct1_trace(train_sessions, sub, ubatch_tokens).records
    held_recs = sessions_to_mct1_trace(heldout_sessions, sub, ubatch_tokens).records
    n_tokens = sum(int(s.decode_ids.shape[0]) for s in heldout_sessions)
    fit = HybridStaticPlacementScorer(train_recs, eb, hw, reread_guard)
    held = HybridStaticPlacementScorer(held_recs, eb, hw, reread_guard)
    all_cpu_us = held.set_placement(set())
    budgets: list[dict[str, Any]] = []
    best_speedup = 0.0
    for gib in residual_hbm_gib:
        budget = gib * (1 << 30) * n_layers / spec.n_layers  # scale nominal budget to simulated layers
        arms: dict[str, dict[str, Any]] = {}
        _arm = _hybrid_arm_recorder(held, arms)
        arms["all_cpu"] = {"total_us": round(all_cpu_us, 4), "hbm_bytes": 0, **held.hit_rates(set())}
        _arm("whole_layer_ncmoe", whole_layer_placement(n_layers, spec.n_experts, eb, budget))
        greedy = fit.greedy_placement(budget)
        _arm("static_hot_greedy", greedy)
        fit.set_placement(greedy)
        ex = fit.moepic_local_exchange(budget, max_rounds=moepic_rounds)
        _arm("static_hot_moepic", set(fit.resident), {"moepic": ex})
        sl = replay_slow_epoch_placement(held_recs, eb, budget, greedy, hw, epoch_steps, reread_guard)
        arms["slow_epoch_hot"] = {"total_us": sl["total_us"], "hbm_bytes": held.placement_bytes(greedy),
                                  "migrated_bytes": sl["migrated_bytes"]}
        od = replay_on_demand_pcie_lru(held_recs, eb, budget, hw, reread_guard)
        arms["on_demand_pcie_lru_closed"] = {"hbm_bytes": int(budget), **od}
        base = arms["whole_layer_ncmoe"]["total_us"]
        for a in arms.values():
            a["projected_tpot_ms"] = round(a["total_us"] / max(1, n_tokens) / 1000.0, 6)
            a["speedup_vs_whole_layer"] = round(base / a["total_us"], 6) if a["total_us"] > 0 else 0.0
            assert a["hbm_bytes"] <= budget + 1  # equal-HBM accounting
        static_best = max(arms[k]["speedup_vs_whole_layer"] for k in ("static_hot_greedy", "static_hot_moepic", "slow_epoch_hot"))
        best_speedup = max(best_speedup, static_best)
        budgets.append({
            "residual_hbm_gib": gib,
            "effective_budget_bytes": int(budget),
            "ranking": sorted(arms, key=lambda k: arms[k]["total_us"]),
            "arms": arms,
            "best_static_speedup_vs_whole_layer": static_best,
        })
    return {
        "task_id": HYBRID_STATIC_TASK_ID,
        "model": spec.name,
        "n_layers_simulated": n_layers,
        "n_heldout_tokens": n_tokens,
        "expert_bytes": eb,
        "reread_guard": reread_guard,
        "reread_bytes_avoided_heldout": held.reread_bytes_avoided,
        "hardware_model": asdict(hw),
        "pcie_break_even": {
            "pcie_copy_us": round(hw.pcie_copy_us(eb), 3),
            "cpu_ddr5_us": round(hw.cpu_expert_us(eb, 1), 3),
            "pcie_vs_ddr5_ratio": round(hw.pcie_vs_ddr5_ratio(eb), 3),
            "break_even_uses": hw.break_even_uses(eb),
            "net_break_even_uses": round(hw.net_break_even_uses(eb), 3),
        },
        "sublinear_cpu_scaling": hw.sublinear_cpu_scaling(eb),
        "budgets": budgets,
        "gate": {"threshold_speedup": HYBRID_STATIC_PROMOTION_SPEEDUP, "best_static_speedup": best_speedup,
                 "verdict": hybrid_static_verdict(best_speedup)},
    }


def run_hybrid_static_offline_evaluation(
    residual_hbm_gib: Sequence[float] = HYBRID_RESIDUAL_HBM_GIB,
    reread_guard: bool = True,
    **gen_kwargs: Any,
) -> dict[str, Any]:
    tr, he, info = generate_calibrated_ds41_sessions(**gen_kwargs)
    return {
        "schema": SCHEMA_VERSION,
        "task_id": HYBRID_STATIC_TASK_ID,
        "trace_provenance": info,
        "replay": replay_hybrid_static_comparison(DS41_SPEC, tr, he, residual_hbm_gib, reread_guard=reread_guard),
    }


# ---------------------------------------------------------------------------
# End-to-End Offline Evaluation & CLI
# ---------------------------------------------------------------------------


def _compute_idf_weights(train_sessions: Sequence[MoESessionTrace], n_layers: int, n_experts: int) -> np.ndarray:
    """Compute ELDR ``log(N / (1 + df))`` IDF weights per layer from training prefill traces."""
    n_docs = max(1, len(train_sessions))
    idf = np.ones((n_layers, n_experts), dtype=np.float64)
    for il in range(n_layers):
        df = np.zeros(n_experts, dtype=np.float64)
        for s in train_sessions:
            valid = s.prefill_ids[:, il, :].ravel()
            valid = valid[valid >= 0]
            if valid.size:
                df[np.unique(valid)] += 1.0
        idf[il] = np.log((n_docs + 1.0) / (1.0 + df)) + 1.0
    return idf


def run_full_offline_evaluation(
    q38fn_root: Path = INF72_RT1_Q38FN_ROOT,
    verify_sha256: bool = True,
    max_layers_q38fn: int | None = None,
) -> dict[str, Any]:
    """Run full offline KEEP r_p T + ELDR + ClassLRU replay & h3-ncnn memory budget estimate."""
    # 1. Q38FN on real retained INF-72-RT1 shards
    q38_train, q38_held, q38_info = load_inf72_q38fn_sessions(
        trace_root=q38fn_root,
        train_split_id=16,
        verify_sha256=verify_sha256,
        max_layers=max_layers_q38fn,
    )
    q38_layers = q38_train[0].prefill_ids.shape[1]
    q38_pred = GCVRidgePredictor(n_layers=q38_layers, n_experts=Q38FN_SPEC.n_experts)
    q38_fit = q38_pred.fit_all_layers(q38_train)
    q38_idf = _compute_idf_weights(q38_train, q38_layers, Q38FN_SPEC.n_experts)

    q38_replays = [
        replay_class_lru_comparison(
            Q38FN_SPEC,
            q38_held,
            q38_pred,
            q38_idf,
            hbm_budget_frac=0.15,
            cpu_share=0.0,
            ubatch_tokens=4,
            cache_reuse_prefix_frac=0.0,
        ),
        replay_class_lru_comparison(
            Q38FN_SPEC,
            q38_held,
            q38_pred,
            q38_idf,
            hbm_budget_frac=0.15,
            cpu_share=0.50,
            ubatch_tokens=4,
            cache_reuse_prefix_frac=0.0,
        ),
        replay_class_lru_comparison(
            Q38FN_SPEC,
            q38_held,
            q38_pred,
            q38_idf,
            hbm_budget_frac=0.25,
            cpu_share=0.0,
            ubatch_tokens=4,
            cache_reuse_prefix_frac=0.9375,
            block_tokens=32,
        ),
    ]

    # 2. DS41 calibrated synthetic MCT1 traces (honestly documented as synthetic!)
    ds_train, ds_held, ds_info = generate_calibrated_ds41_sessions()
    ds_pred = GCVRidgePredictor(n_layers=DS41_SPEC.n_layers, n_experts=DS41_SPEC.n_experts)
    ds_fit = ds_pred.fit_all_layers(ds_train)
    ds_idf = _compute_idf_weights(ds_train, DS41_SPEC.n_layers, DS41_SPEC.n_experts)

    ds_replays = [
        replay_class_lru_comparison(
            DS41_SPEC,
            ds_held,
            ds_pred,
            ds_idf,
            hbm_budget_frac=0.15,
            cpu_share=0.0,
            ubatch_tokens=4,
            cache_reuse_prefix_frac=0.0,
        ),
        replay_class_lru_comparison(
            DS41_SPEC,
            ds_held,
            ds_pred,
            ds_idf,
            hbm_budget_frac=0.15,
            cpu_share=0.50,
            ubatch_tokens=4,
            cache_reuse_prefix_frac=0.9375,
            block_tokens=32,
        ),
    ]

    # 3. h3-ncnn style --estimate-memory hybrid HBM/DDR5 checks
    mem_estimates = {
        "ds41_ncmoe_37_ctx32k": estimate_hybrid_memory_budget(
            DS41_SPEC, ncmoe=37, ctx_len=32768, batch_size=1
        ),
        "ds41_auto_cascade_ctx32k": estimate_hybrid_memory_budget(
            DS41_SPEC, ncmoe=None, ctx_len=32768, batch_size=1
        ),
        "q38fn_ncmoe_6_ctx32k": estimate_hybrid_memory_budget(
            Q38FN_SPEC, ncmoe=6, ctx_len=32768, batch_size=1
        ),
        "q38fn_auto_cascade_ctx32k": estimate_hybrid_memory_budget(
            Q38FN_SPEC, ncmoe=None, ctx_len=32768, batch_size=1
        ),
    }

    return {
        "schema": SCHEMA_VERSION,
        "task_id": "MOE-CACHE-KEEP-ELDR-1",
        "invariants": {
            "router_masked_experts": 0,
            "kld": 0.0,
            "eldr_max_bytes_per_block": ELDR_MAX_BYTES_PER_BLOCK,
            "q38fn_eldr_bytes_per_block": int(q38_layers * min(Q38FN_SPEC.n_experts, ELDR_MAX_BYTES_PER_BLOCK // q38_layers)),
            "ds41_eldr_bytes_per_block": int(DS41_SPEC.n_layers * min(DS41_SPEC.n_experts, ELDR_MAX_BYTES_PER_BLOCK // DS41_SPEC.n_layers)),
            "fit_latency_sla_ms_per_layer": 15.0,
            "q38fn_mean_fit_ms_per_layer": round(q38_fit.mean_fit_ms_per_layer, 3),
            "ds41_mean_fit_ms_per_layer": round(ds_fit.mean_fit_ms_per_layer, 3),
        },
        "models": {
            "q38fn": {
                "trace_provenance": q38_info,
                "gcv_ridge_fit": {
                    "n_layers": q38_fit.n_layers,
                    "n_experts": q38_fit.n_experts,
                    "mean_fit_ms_per_layer": round(q38_fit.mean_fit_ms_per_layer, 3),
                    "max_fit_ms_per_layer": round(q38_fit.max_fit_ms_per_layer, 3),
                    "total_fit_ms": round(q38_fit.total_fit_ms, 2),
                    "fp16_table_mib": round(q38_fit.fp16_table_bytes / float(1 << 20), 2),
                    "router_masked_experts": q38_fit.router_masked_experts,
                    "kld": q38_fit.kld,
                },
                "class_lru_replays": q38_replays,
            },
            "ds41": {
                "trace_provenance": ds_info,
                "gcv_ridge_fit": {
                    "n_layers": ds_fit.n_layers,
                    "n_experts": ds_fit.n_experts,
                    "mean_fit_ms_per_layer": round(ds_fit.mean_fit_ms_per_layer, 3),
                    "max_fit_ms_per_layer": round(ds_fit.max_fit_ms_per_layer, 3),
                    "total_fit_ms": round(ds_fit.total_fit_ms, 2),
                    "fp16_table_mib": round(ds_fit.fp16_table_bytes / float(1 << 20), 2),
                    "router_masked_experts": ds_fit.router_masked_experts,
                    "kld": ds_fit.kld,
                },
                "class_lru_replays": ds_replays,
            },
        },
        "estimate_memory": mem_estimates,
        "rankserve_evaluation": _build_rankserve_evaluation(
            q38_held, q38_pred, q38_idf, q38_info, ds_held, ds_pred, ds_idf, ds_info
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MOE-CACHE-KEEP-ELDR-1 offline simulator & memory estimator")
    parser.add_argument("--estimate-memory", action="store_true", help="Print h3-ncnn style HBM/DDR5 memory estimate only")
    parser.add_argument("--model", choices=("ds41", "q38fn", "all"), default="all")
    parser.add_argument("--ncmoe", type=int, default=None, help="Explicit -ncmoe CPU offload layer count")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--hbm-gib", type=float, default=MI210_HBM_IDLE_FREE_BYTES / float(1 << 30))
    parser.add_argument("--ddr5-gib", type=float, default=EPYC_DDR5_BUDGET_BYTES / float(1 << 30))
    parser.add_argument("--out", type=Path, default=None, help="Write JSON output to file")
    parser.add_argument("--rankserve-output", type=Path, default=None,
                        help="Run only the MOE-CACHE-RANKSERVE-1 replay and write its JSON here")
    parser.add_argument("--hbm-budget-mib", type=float, default=RANKSERVE_DEFAULT_HBM_MIB)
    parser.add_argument("--hybrid-static-output", type=Path, default=None,
                        help="Run only the DS41-VERIFY-3-HYBRID-STATIC-PARITY-1 critical-path replay and write JSON here")
    parser.add_argument("--residual-hbm-gib", type=float, nargs="+", default=list(HYBRID_RESIDUAL_HBM_GIB))
    parser.add_argument("--no-reread-guard", action="store_true", help="Disable CoX-MoE micro-batch re-read guard")
    args = parser.parse_args(argv)

    if args.hybrid_static_output is not None:
        out_obj = run_hybrid_static_offline_evaluation(args.residual_hbm_gib, reread_guard=not args.no_reread_guard)
        args.hybrid_static_output.parent.mkdir(parents=True, exist_ok=True)
        args.hybrid_static_output.write_text(json.dumps(out_obj, indent=2) + "\n")
        print(f"wrote {args.hybrid_static_output}")
        return 0

    if args.rankserve_output is not None:
        out_obj = run_rankserve_offline_evaluation(hbm_budget_mib=args.hbm_budget_mib)
        args.rankserve_output.parent.mkdir(parents=True, exist_ok=True)
        args.rankserve_output.write_text(json.dumps(out_obj, indent=2) + "\n")
        print(f"wrote {args.rankserve_output}")
        return 0

    if args.estimate_memory:
        hbm_b = int(round(args.hbm_gib * (1 << 30)))
        ddr_b = int(round(args.ddr5_gib * (1 << 30)))
        specs = [DS41_SPEC, Q38FN_SPEC] if args.model == "all" else [DS41_SPEC if args.model == "ds41" else Q38FN_SPEC]
        out_obj = {
            "schema": SCHEMA_VERSION,
            "mode": "estimate_memory",
            "estimates": [
                estimate_hybrid_memory_budget(
                    s,
                    hbm_budget_bytes=hbm_b,
                    ddr5_budget_bytes=ddr_b,
                    ncmoe=args.ncmoe if args.ncmoe is not None else s.default_ncmoe,
                    ctx_len=args.ctx,
                )
                for s in specs
            ],
        }
    else:
        out_obj = run_full_offline_evaluation()

    text = json.dumps(out_obj, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
