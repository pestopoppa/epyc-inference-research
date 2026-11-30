#!/usr/bin/env python3
"""SpecZip 16x PCA-RWF hidden-state compression/decompression codec (arXiv:2611.35534v1).

Pure NumPy / PyTorch CPU-testable implementation with:
  - FP64-moment PCA + reverse water-filling (RWF) integer bit allocation (0..8 bits/direction)
  - Fixed-length bit-width-grouped bit-packing (zero DEFLATE/zlib CPU bottleneck)
  - Attention-sink outlier escape (exact BF16 storage for extreme tokens)
  - Exact fc.bias=False centering resolution (`basis_mode='mean_in_subspace'`, proving
    ||(I - P_S) mu|| == 0 so W_folded = (W @ B) @ B.T matches projected serving with zero bias)
  - Direct-on-code first-layer forward (W @ x_hat = (W @ B) @ (bar_c + y_hat))
  - Exact SpecZip Eq. (1) reconstruction error logging (NMSE = E_perp + E_q, cosine similarity)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from df2_dump_format import bf16_to_f32, f32_to_bf16


VALID_BASIS_MODES = ("mean_in_subspace", "uncentered", "centered")


@dataclass
class SpecZipConfig:
    target_ratio: float = 16.0
    basis_mode: str = "mean_in_subspace"
    min_bits: int = 0
    max_bits: int = 8
    clip_sigma: float = 3.0
    escape_frac: float = 0.0012
    n_sink_coords: int = 8

    def validate(self) -> None:
        if self.target_ratio < 1.0:
            raise ValueError(f"target_ratio must be >= 1.0, got {self.target_ratio}")
        if self.basis_mode not in VALID_BASIS_MODES:
            raise ValueError(f"basis_mode {self.basis_mode!r} not in {VALID_BASIS_MODES}")
        if not (0 <= self.min_bits <= self.max_bits <= 8):
            raise ValueError(f"invalid bit bounds [{self.min_bits}, {self.max_bits}]")
        if self.clip_sigma <= 0.0:
            raise ValueError(f"clip_sigma must be > 0, got {self.clip_sigma}")
        if not (0.0 <= self.escape_frac < 0.5):
            raise ValueError(f"escape_frac must be in [0, 0.5), got {self.escape_frac}")
        if self.n_sink_coords < 1:
            raise ValueError(f"n_sink_coords must be >= 1, got {self.n_sink_coords}")


@dataclass
class SpecZipMetrics:
    n_tokens: int
    total_dims: int
    coded_dims: int
    coded_frac: float
    code_bytes_per_token: int
    avg_bits_per_coded_dim: float
    raw_bf16_bytes: int
    compressed_bytes: int
    compression_ratio: float
    escape_count: int
    escape_frac: float
    nmse: float
    e_perp: float
    e_q: float
    nmse_non_escaped: float
    e_perp_non_escaped: float
    e_q_non_escaped: float
    cosine_sim_mean: float
    cosine_sim_p05: float
    rmse: float
    max_abs_err: float
    residual_mean_norm: float
    basis_mode: str
    bit_histogram: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


@dataclass
class SpecZipEncoded:
    n_tokens: int
    total_dims: int
    code_bytes_per_token: int
    packed_codes: np.ndarray       # uint8 [N, code_bytes_per_token]
    escape_mask: np.ndarray        # uint8 [ceil(N/8)] bit-packed little-endian
    escaped_indices: np.ndarray    # int32 [E]
    escaped_bf16: np.ndarray       # uint16 [E, D]
    metrics: SpecZipMetrics | None = None

    @property
    def compressed_bytes(self) -> int:
        return int(
            self.packed_codes.nbytes
            + self.escape_mask.nbytes
            + self.escaped_indices.nbytes
            + self.escaped_bf16.nbytes
        )

    @property
    def raw_bf16_bytes(self) -> int:
        return int(self.n_tokens * self.total_dims * 2)

    @property
    def compression_ratio(self) -> float:
        return float(self.raw_bf16_bytes) / max(1, self.compressed_bytes)

    def escape_bool_mask(self) -> np.ndarray:
        if self.n_tokens == 0:
            return np.zeros(0, dtype=bool)
        return np.unpackbits(self.escape_mask, bitorder="little", count=self.n_tokens).astype(bool)

    def slice_rows(self, start: int, end: int) -> "SpecZipEncoded":
        """Slice contiguous token rows [start:end) without decompressing."""
        n = max(0, end - start)
        sub_codes = np.ascontiguousarray(self.packed_codes[start:end])
        full_esc = self.escape_bool_mask()[start:end]
        sub_mask = np.packbits(full_esc.astype(np.uint8), bitorder="little")
        if self.escaped_indices.size:
            sel = (self.escaped_indices >= start) & (self.escaped_indices < end)
            sub_idx = (self.escaped_indices[sel] - start).astype(np.int32)
            sub_bf16 = np.ascontiguousarray(self.escaped_bf16[sel])
        else:
            sub_idx = np.zeros(0, dtype=np.int32)
            sub_bf16 = np.zeros((0, self.total_dims), dtype=np.uint16)
        return SpecZipEncoded(
            n_tokens=n,
            total_dims=self.total_dims,
            code_bytes_per_token=self.code_bytes_per_token,
            packed_codes=sub_codes,
            escape_mask=sub_mask,
            escaped_indices=sub_idx,
            escaped_bf16=sub_bf16,
            metrics=None,
        )


def _to_numpy_f64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D [N, D] array, got shape {arr.shape}")
    return arr


def _to_numpy_f32(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D [N, D] array, got shape {arr.shape}")
    return arr


def _pca_f64(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact fp64 PCA directions [D, r] and second-moment eigenvalues [r], sorted descending."""
    N, D = X.shape
    if N >= D:
        cov = (X.T @ X) / float(N)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        return eigvecs[:, order], np.maximum(eigvals[order], 0.0)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    eigvals = (s * s) / float(N)
    return vt.T, np.maximum(eigvals, 0.0)


def _rwf_allocate_bits(
    variances: np.ndarray,
    bit_budget: int,
    min_bits: int,
    max_bits: int,
    pinned_idx: int | None = None,
) -> np.ndarray:
    """Reverse water-filling integer bit allocation (Cover & Thomas 2006) in [min_bits, max_bits]."""
    r = len(variances)
    lows = np.full(r, min_bits, dtype=np.int32)
    if pinned_idx is not None and 0 <= pinned_idx < r:
        lows[pinned_idx] = max(lows[pinned_idx], 1)
    highs = np.full(r, max_bits, dtype=np.int32)

    min_total = int(lows.sum())
    max_total = int(highs.sum())
    target = int(min(max(bit_budget, min_total), max_total))
    if target == min_total:
        return lows
    if target == max_total:
        return highs

    lam = np.maximum(variances.astype(np.float64), 1e-30)
    log2_lam = np.log2(lam)
    lo_t = float(log2_lam.min() - 2.0 * max_bits - 4.0)
    hi_t = float(log2_lam.max() + 4.0)

    for _ in range(80):
        mid = 0.5 * (lo_t + hi_t)
        b = np.clip(0.5 * (log2_lam - mid), lows, highs)
        if float(b.sum()) > target:
            lo_t = mid
        else:
            hi_t = mid

    b_cont = np.clip(0.5 * (log2_lam - 0.5 * (lo_t + hi_t)), lows, highs)
    bits = np.clip(np.rint(b_cont).astype(np.int32), lows, highs)

    # Exact integer budget reconciliation via marginal squared-error gain (lambda * 4^-b).
    diff = target - int(bits.sum())
    if diff > 0:
        for _ in range(diff):
            can = bits < highs
            gains = np.where(can, lam * np.power(4.0, -bits.astype(np.float64)), -1.0)
            idx = int(np.argmax(gains))
            bits[idx] += 1
    elif diff < 0:
        for _ in range(-diff):
            can = bits > lows
            costs = np.where(can, lam * np.power(4.0, -(bits.astype(np.float64) - 1.0)), np.inf)
            idx = int(np.argmin(costs))
            bits[idx] -= 1

    return bits


class SpecZipCodec:
    """PCA-RWF 16x hidden-state codec with direct-on-code training and zero-bias serving fold."""

    FORMAT = "speczip-pcarwf-v1"

    def __init__(
        self,
        cfg: SpecZipConfig,
        total_dims: int,
        mu: np.ndarray,                 # float32 [D]
        basis: np.ndarray,              # float32 [D, K] orthonormal retained columns
        bits: np.ndarray,               # uint8 [K] in 1..8 (sorted descending by bits)
        sigmas: np.ndarray,             # float32 [K] std of centered coords along basis
        bar_c: np.ndarray,              # float32 [K] = basis.T @ mu
        mu_residual: np.ndarray,        # float32 [D] = (I - P_S) @ mu (zero for mean_in_subspace/uncentered)
        sink_coords: np.ndarray,        # int32 [n_sink]
        escape_threshold: float,
        code_bytes_per_token: int,
        bit_histogram: dict[str, int],
    ):
        self.cfg = cfg
        self.total_dims = int(total_dims)
        self.mu = np.ascontiguousarray(mu, dtype=np.float32)
        self.basis = np.ascontiguousarray(basis, dtype=np.float32)
        self.bits = np.ascontiguousarray(bits, dtype=np.uint8)
        self.sigmas = np.ascontiguousarray(sigmas, dtype=np.float32)
        self.bar_c = np.ascontiguousarray(bar_c, dtype=np.float32)
        self.mu_residual = np.ascontiguousarray(mu_residual, dtype=np.float32)
        self.sink_coords = np.ascontiguousarray(sink_coords, dtype=np.int32)
        self.escape_threshold = float(escape_threshold)
        self.code_bytes_per_token = int(code_bytes_per_token)
        self.bit_histogram = dict(bit_histogram)

        self.coded_dims = int(self.basis.shape[1])
        self.total_code_bits = int(self.bits.astype(np.int64).sum())
        if math.ceil(self.total_code_bits / 8) > self.code_bytes_per_token:
            raise ValueError(
                f"total_code_bits={self.total_code_bits} exceeds code_bytes_per_token={self.code_bytes_per_token}"
            )

        # Precompute contiguous slices per bit-width for vectorized pack/unpack.
        self._groups: list[tuple[int, int, int]] = []
        pos = 0
        while pos < self.coded_dims:
            b = int(self.bits[pos])
            end = pos + 1
            while end < self.coded_dims and int(self.bits[end]) == b:
                end += 1
            self._groups.append((b, pos, end))
            pos = end

        # Precompute uniform mid-rise quantizer step sizes on [-clip_sigma * sigma, +clip_sigma * sigma].
        levels = (1 << self.bits.astype(np.int32)).astype(np.float32)
        self._half_range = (self.cfg.clip_sigma * self.sigmas).astype(np.float32)
        self._step = (2.0 * self._half_range / levels).astype(np.float32)
        self._max_q = (levels - 1.0).astype(np.int32)
        self._torch_cache: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def residual_mean_norm(self) -> float:
        return float(np.linalg.norm(self.mu_residual.astype(np.float64)))

    @classmethod
    def fit(cls, X: Any, cfg: SpecZipConfig | None = None) -> "SpecZipCodec":
        cfg = cfg or SpecZipConfig()
        cfg.validate()
        X64 = _to_numpy_f64(X)
        N, D = X64.shape
        if N < 2:
            raise ValueError(f"SpecZipCodec.fit requires N >= 2 calibration rows, got {N}")

        # 1. Attention-sink outlier coordinates & escape threshold.
        k_sink = min(cfg.n_sink_coords, D)
        col_max = np.max(np.abs(X64), axis=0)
        sink_coords = np.argsort(col_max)[::-1][:k_sink].astype(np.int32)
        sink_norms = np.linalg.norm(X64[:, sink_coords], axis=1)
        if cfg.escape_frac > 0.0:
            escape_threshold = float(np.quantile(sink_norms, 1.0 - cfg.escape_frac))
            non_esc = sink_norms <= escape_threshold
            X_pca = X64[non_esc] if int(non_esc.sum()) >= max(2, int(0.9 * N)) else X64
        else:
            escape_threshold = float("inf")
            X_pca = X64

        # 2. Basis construction resolving fc.bias=False centering seam.
        pinned_idx: int | None = None
        if cfg.basis_mode == "uncentered":
            mu = np.zeros(D, dtype=np.float64)
            V_all, lam_all = _pca_f64(X_pca)
        elif cfg.basis_mode == "centered":
            mu = X_pca.mean(axis=0)
            V_all, lam_all = _pca_f64(X_pca - mu)
        elif cfg.basis_mode == "mean_in_subspace":
            mu = X_pca.mean(axis=0)
            mu_norm = float(np.linalg.norm(mu))
            if mu_norm > 1e-12:
                u0 = mu / mu_norm
                Xc = X_pca - mu
                y0 = Xc @ u0
                var0 = float(np.mean(y0 * y0))
                X_perp = Xc - np.outer(y0, u0)
                V_p, lam_p = _pca_f64(X_perp)
                # Re-orthogonalize V_p strictly against u0 and drop the deflated null component.
                V_p = V_p - np.outer(u0, u0 @ V_p)
                norms = np.linalg.norm(V_p, axis=0)
                good = norms > 0.5
                V_p = V_p[:, good] / norms[good][None, :]
                lam_p = lam_p[good]
                # Truncate to at most D - 1 orthogonal directions so [u0, V_p] <= D.
                max_perp = max(0, D - 1)
                V_p = V_p[:, :max_perp]
                lam_p = lam_p[:max_perp]
                V_all = np.concatenate([u0[:, None], V_p], axis=1)
                lam_all = np.concatenate([np.array([var0], dtype=np.float64), lam_p])
                pinned_idx = 0
            else:
                mu = np.zeros(D, dtype=np.float64)
                V_all, lam_all = _pca_f64(X_pca)
        else:
            raise ValueError(f"unknown basis_mode {cfg.basis_mode!r}")

        # 3. Byte-aligned bit budget for >= target_ratio (including escape mask + BF16 escape reserve).
        raw_bytes_per_tok = 2.0 * float(D)
        target_bytes_per_tok = raw_bytes_per_tok / float(cfg.target_ratio)
        cal_esc_frac = float(np.mean(sink_norms > escape_threshold)) if cfg.escape_frac > 0.0 else 0.0
        eff_esc_frac = max(cfg.escape_frac, cal_esc_frac)
        esc_reserve = (1.0 / 8.0) + max(0.0, eff_esc_frac) * (2.0 * float(D) + 4.0)
        code_bytes_per_token = max(1, int(math.floor(target_bytes_per_tok - esc_reserve)))
        bit_budget = code_bytes_per_token * 8

        bits_all = _rwf_allocate_bits(
            lam_all,
            bit_budget=bit_budget,
            min_bits=cfg.min_bits,
            max_bits=cfg.max_bits,
            pinned_idx=pinned_idx,
        )

        hist = {str(b): int((bits_all == b).sum()) for b in range(0, 9)}
        # Include uncomputed trailing dimensions (when N_pca < D) in bit-0 count.
        if len(bits_all) < D:
            hist["0"] += D - len(bits_all)

        keep = np.flatnonzero(bits_all > 0)
        # Sort retained directions by (bits descending, variance descending) for grouped bit-packing.
        order = sorted(keep.tolist(), key=lambda i: (-int(bits_all[i]), -float(lam_all[i]), i))
        keep_ord = np.asarray(order, dtype=np.int64)

        basis64 = V_all[:, keep_ord]
        bits_kept = bits_all[keep_ord].astype(np.uint8)
        sigmas64 = np.sqrt(np.maximum(lam_all[keep_ord], 1e-12))
        bar_c64 = basis64.T @ mu
        mu_residual64 = mu - basis64 @ bar_c64

        return cls(
            cfg=cfg,
            total_dims=D,
            mu=mu.astype(np.float32),
            basis=basis64.astype(np.float32),
            bits=bits_kept,
            sigmas=sigmas64.astype(np.float32),
            bar_c=bar_c64.astype(np.float32),
            mu_residual=mu_residual64.astype(np.float32),
            sink_coords=sink_coords,
            escape_threshold=escape_threshold,
            code_bytes_per_token=code_bytes_per_token,
            bit_histogram=hist,
        )

    def _pack_quantized(self, q_codes: np.ndarray) -> np.ndarray:
        """Vectorized fixed-length bit-packing of uint8 [N, K] -> uint8 [N, code_bytes_per_token]."""
        N = q_codes.shape[0]
        if N == 0:
            return np.zeros((0, self.code_bytes_per_token), dtype=np.uint8)
        planes = []
        for b, s, e in self._groups:
            shifts = np.arange(b, dtype=np.uint8)
            bits_b = ((q_codes[:, s:e, None] >> shifts[None, None, :]) & 1).reshape(N, (e - s) * b)
            planes.append(bits_b)
        bitstream = np.concatenate(planes, axis=1) if len(planes) > 1 else planes[0]
        packed = np.packbits(bitstream, axis=1, bitorder="little")
        if packed.shape[1] < self.code_bytes_per_token:
            pad = np.zeros((N, self.code_bytes_per_token - packed.shape[1]), dtype=np.uint8)
            packed = np.concatenate([packed, pad], axis=1)
        return np.ascontiguousarray(packed[:, : self.code_bytes_per_token], dtype=np.uint8)

    def _unpack_quantized(self, packed: np.ndarray) -> np.ndarray:
        """Vectorized fixed-length bit-unpacking of uint8 [N, code_bytes_per_token] -> uint8 [N, K]."""
        N = packed.shape[0]
        if N == 0:
            return np.zeros((0, self.coded_dims), dtype=np.uint8)
        bitstream = np.unpackbits(packed, axis=1, count=self.total_code_bits, bitorder="little")
        q_codes = np.empty((N, self.coded_dims), dtype=np.uint8)
        bit_off = 0
        for b, s, e in self._groups:
            m = e - s
            nbits = m * b
            weights = (1 << np.arange(b, dtype=np.uint16))
            chunk = bitstream[:, bit_off : bit_off + nbits].reshape(N, m, b).astype(np.uint16)
            q_codes[:, s:e] = (chunk * weights[None, None, :]).sum(axis=-1).astype(np.uint8)
            bit_off += nbits
        return q_codes

    def encode(self, X: Any, compute_metrics: bool = True) -> SpecZipEncoded:
        X32 = _to_numpy_f32(X)
        N, D = X32.shape
        if D != self.total_dims:
            raise ValueError(f"input dim {D} != codec total_dims {self.total_dims}")

        if N == 0:
            enc = SpecZipEncoded(
                n_tokens=0,
                total_dims=D,
                code_bytes_per_token=self.code_bytes_per_token,
                packed_codes=np.zeros((0, self.code_bytes_per_token), dtype=np.uint8),
                escape_mask=np.zeros(0, dtype=np.uint8),
                escaped_indices=np.zeros(0, dtype=np.int32),
                escaped_bf16=np.zeros((0, D), dtype=np.uint16),
                metrics=None,
            )
            return enc

        sink_norms = np.linalg.norm(X32[:, self.sink_coords].astype(np.float64), axis=1)
        esc_bool = sink_norms > self.escape_threshold
        esc_idx = np.flatnonzero(esc_bool).astype(np.int32)
        esc_bf16 = f32_to_bf16(X32[esc_idx]) if esc_idx.size else np.zeros((0, D), dtype=np.uint16)
        esc_mask = np.packbits(esc_bool.astype(np.uint8), bitorder="little")

        # Centered coordinates y = (x - mu) @ B, quantized uniformly on [-clip_sigma*sigma, +clip_sigma*sigma].
        y = (X32 - self.mu[None, :]) @ self.basis
        y_clipped = np.clip(y, -self._half_range[None, :], self._half_range[None, :])
        q = np.floor((y_clipped + self._half_range[None, :]) / self._step[None, :]).astype(np.int32)
        q = np.clip(q, 0, self._max_q[None, :]).astype(np.uint8)
        packed = self._pack_quantized(q)

        enc = SpecZipEncoded(
            n_tokens=N,
            total_dims=D,
            code_bytes_per_token=self.code_bytes_per_token,
            packed_codes=packed,
            escape_mask=esc_mask,
            escaped_indices=esc_idx,
            escaped_bf16=esc_bf16,
            metrics=None,
        )
        if compute_metrics:
            enc.metrics = self.compute_metrics(X32, enc)
        return enc

    def unpack_coeffs(self, enc: SpecZipEncoded) -> np.ndarray:
        """Unpack fixed-length codes into dequantized centered PCA coordinates y_hat [N, K] (float32)."""
        q = self._unpack_quantized(enc.packed_codes)
        if q.shape[0] == 0:
            return np.zeros((0, self.coded_dims), dtype=np.float32)
        return (-self._half_range[None, :] + (q.astype(np.float32) + 0.5) * self._step[None, :]).astype(np.float32)

    def decode(self, enc: SpecZipEncoded) -> np.ndarray:
        """Reconstruct hidden states x_hat [N, D] (float32), restoring escaped sink rows verbatim BF16."""
        y_hat = self.unpack_coeffs(enc)
        x_hat = self.mu[None, :] + y_hat @ self.basis.T
        if enc.escaped_indices.size:
            x_hat[enc.escaped_indices] = bf16_to_f32(enc.escaped_bf16)
        return x_hat.astype(np.float32)

    def compute_metrics(self, X: Any, enc: SpecZipEncoded) -> SpecZipMetrics:
        """Exact SpecZip Eq. (1) reconstruction error breakdown: NMSE = E_perp + E_q + cosine similarity."""
        X64 = _to_numpy_f64(X)
        N, D = X64.shape
        y_hat = self.unpack_coeffs(enc).astype(np.float64)
        B64 = self.basis.astype(np.float64)
        mu64 = self.mu.astype(np.float64)
        X_hat_code = mu64[None, :] + y_hat @ B64.T
        X_hat = X_hat_code.copy()
        esc_bool = enc.escape_bool_mask()
        if enc.escaped_indices.size:
            X_hat[enc.escaped_indices] = bf16_to_f32(enc.escaped_bf16).astype(np.float64)

        diff = X64 - X_hat
        x_sq = float(np.sum(X64 * X64))
        denom = max(x_sq, 1e-30)

        # Decompose X - X_hat on all tokens and strictly on non-escaped tokens (where NMSE == E_perp + E_q).
        Xc = X64 - mu64[None, :]
        proj_c = (Xc @ B64) @ B64.T
        perp = Xc - proj_c

        e_perp_all = float(np.sum(perp[~esc_bool] ** 2)) / denom if np.any(~esc_bool) else 0.0
        diff_para = (diff @ B64) @ B64.T
        e_q_all = float(np.sum(diff_para ** 2)) / denom
        nmse_all = float(np.sum(diff * diff)) / denom

        non_esc = ~esc_bool
        if np.any(non_esc):
            X_ne = X64[non_esc]
            denom_ne = max(float(np.sum(X_ne * X_ne)), 1e-30)
            diff_ne = X_ne - X_hat_code[non_esc]
            perp_ne = perp[non_esc]
            para_ne = ((X_ne - mu64[None, :]) @ B64 - y_hat[non_esc])
            nmse_ne = float(np.sum(diff_ne * diff_ne)) / denom_ne
            e_perp_ne = float(np.sum(perp_ne * perp_ne)) / denom_ne
            e_q_ne = float(np.sum(para_ne * para_ne)) / denom_ne
        else:
            nmse_ne = e_perp_ne = e_q_ne = 0.0

        dot = np.sum(X64 * X_hat, axis=1)
        nx = np.linalg.norm(X64, axis=1)
        nxh = np.linalg.norm(X_hat, axis=1)
        cos = dot / np.maximum(nx * nxh, 1e-30)

        return SpecZipMetrics(
            n_tokens=N,
            total_dims=D,
            coded_dims=self.coded_dims,
            coded_frac=float(self.coded_dims) / float(D),
            code_bytes_per_token=self.code_bytes_per_token,
            avg_bits_per_coded_dim=float(self.total_code_bits) / max(1, self.coded_dims),
            raw_bf16_bytes=enc.raw_bf16_bytes,
            compressed_bytes=enc.compressed_bytes,
            compression_ratio=enc.compression_ratio,
            escape_count=int(enc.escaped_indices.size),
            escape_frac=float(enc.escaped_indices.size) / max(1, N),
            nmse=nmse_all,
            e_perp=e_perp_all,
            e_q=e_q_all,
            nmse_non_escaped=nmse_ne,
            e_perp_non_escaped=e_perp_ne,
            e_q_non_escaped=e_q_ne,
            cosine_sim_mean=float(np.mean(cos)),
            cosine_sim_p05=float(np.quantile(cos, 0.05)),
            rmse=float(np.sqrt(np.mean(diff * diff))),
            max_abs_err=float(np.max(np.abs(diff))),
            residual_mean_norm=self.residual_mean_norm,
            basis_mode=self.cfg.basis_mode,
            bit_histogram=dict(self.bit_histogram),
        )

    def evaluate(self, X: Any) -> SpecZipMetrics:
        enc = self.encode(X, compute_metrics=True)
        assert enc.metrics is not None
        return enc.metrics

    # ---- PyTorch direct-on-code training & serving projection fold ------------------------------------
    def _torch_tensors(self, device, dtype):
        import torch

        key = (str(device), str(dtype))
        cached = self._torch_cache.get(key)
        if cached is None:
            cached = {
                "basis": torch.from_numpy(self.basis).to(device=device, dtype=dtype),
                "bar_c": torch.from_numpy(self.bar_c).to(device=device, dtype=dtype),
                "mu_residual": torch.from_numpy(self.mu_residual).to(device=device, dtype=dtype),
                "mu": torch.from_numpy(self.mu).to(device=device, dtype=dtype),
            }
            self._torch_cache[key] = cached
        return cached

    def unpack_coeffs_torch(self, enc: SpecZipEncoded, device=None, dtype=None):
        """Return (y_hat [N, K], esc_indices [E], esc_f32 [E, D]) as PyTorch tensors."""
        import torch

        dt = dtype or torch.float32
        y_hat = torch.from_numpy(self.unpack_coeffs(enc)).to(device=device, dtype=dt)
        esc_idx = torch.from_numpy(enc.escaped_indices.astype(np.int64)).to(device=device)
        if enc.escaped_indices.size:
            esc_f32 = torch.from_numpy(bf16_to_f32(enc.escaped_bf16)).to(device=device, dtype=dt)
        else:
            esc_f32 = torch.empty((0, self.total_dims), device=device, dtype=dt)
        return y_hat, esc_idx, esc_f32

    def decode_torch(self, enc: SpecZipEncoded, device=None, dtype=None):
        import torch

        dt = dtype or torch.float32
        return torch.from_numpy(self.decode(enc)).to(device=device, dtype=dt)

    def direct_fc_torch(
        self,
        y_hat,
        fc_weight,
        esc_indices=None,
        esc_feats=None,
    ):
        """Direct-on-code first-layer GEMM without materializing full [N, D] hidden states:
           x_hat @ W.T = (y_hat + bar_c) @ (W @ B).T + (mu_residual @ W.T).
        For basis_mode='mean_in_subspace' or 'uncentered', mu_residual == 0 identically (fc.bias=False exact)."""
        t = self._torch_tensors(fc_weight.device, fc_weight.dtype)
        y = y_hat.to(device=fc_weight.device, dtype=fc_weight.dtype)
        wb = fc_weight @ t["basis"]                                   # [H, K]
        out = (y + t["bar_c"][None, :]) @ wb.T                        # [N, H]
        if self.cfg.basis_mode == "centered" and self.residual_mean_norm > 1e-7:
            out = out + (t["mu_residual"] @ fc_weight.T)[None, :]
        if esc_indices is not None and esc_indices.numel() > 0:
            assert esc_feats is not None
            out = out.clone()
            out[esc_indices] = esc_feats.to(device=fc_weight.device, dtype=fc_weight.dtype) @ fc_weight.T
        return out

    def fold_fc_weight(self, fc_weight):
        """Fold SpecZip retained subspace projector P_S = B B^T into first-layer weight W <- (W B) B^T.
        Returns (W_folded [H, D], residual_bias [H]) where residual_bias == 0 for mean_in_subspace/uncentered."""
        import torch

        orig_dtype = fc_weight.dtype
        wf = fc_weight.detach().float()
        B = torch.from_numpy(self.basis).to(device=wf.device, dtype=torch.float32)
        mu_res = torch.from_numpy(self.mu_residual).to(device=wf.device, dtype=torch.float32)
        w_folded = ((wf @ B) @ B.T).to(orig_dtype)
        res_bias = (wf @ mu_res).to(orig_dtype)
        return w_folded, res_bias

    # ---- Serialization (pure NumPy .npz + JSON, zero pickle) ------------------------------------------
    def save(self, prefix_or_dir: str) -> tuple[str, str]:
        if os.path.isdir(prefix_or_dir) or prefix_or_dir.endswith(os.sep):
            os.makedirs(prefix_or_dir, exist_ok=True)
            npz_path = os.path.join(prefix_or_dir, "codec.npz")
            meta_path = os.path.join(prefix_or_dir, "codec_meta.json")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(prefix_or_dir)), exist_ok=True)
            npz_path = f"{prefix_or_dir}.npz"
            meta_path = f"{prefix_or_dir}.meta.json"
        np.savez(
            npz_path,
            mu=self.mu,
            basis=self.basis,
            bits=self.bits,
            sigmas=self.sigmas,
            bar_c=self.bar_c,
            mu_residual=self.mu_residual,
            sink_coords=self.sink_coords,
        )
        meta = {
            "format": self.FORMAT,
            "total_dims": self.total_dims,
            "coded_dims": self.coded_dims,
            "code_bytes_per_token": self.code_bytes_per_token,
            "escape_threshold": None if math.isinf(self.escape_threshold) else self.escape_threshold,
            "residual_mean_norm": self.residual_mean_norm,
            "bit_histogram": self.bit_histogram,
            "config": dataclasses.asdict(self.cfg),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
        return npz_path, meta_path

    @classmethod
    def load(cls, prefix_or_dir: str) -> "SpecZipCodec":
        if os.path.isdir(prefix_or_dir):
            npz_path = os.path.join(prefix_or_dir, "codec.npz")
            meta_path = os.path.join(prefix_or_dir, "codec_meta.json")
        else:
            npz_path = f"{prefix_or_dir}.npz"
            meta_path = f"{prefix_or_dir}.meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported codec format {meta.get('format')!r} != {cls.FORMAT}")
        cfg = SpecZipConfig(**meta["config"])
        arr = np.load(npz_path, allow_pickle=False)
        esc_thr = float("inf") if meta["escape_threshold"] is None else float(meta["escape_threshold"])
        return cls(
            cfg=cfg,
            total_dims=int(meta["total_dims"]),
            mu=arr["mu"],
            basis=arr["basis"],
            bits=arr["bits"],
            sigmas=arr["sigmas"],
            bar_c=arr["bar_c"],
            mu_residual=arr["mu_residual"],
            sink_coords=arr["sink_coords"],
            escape_threshold=esc_thr,
            code_bytes_per_token=int(meta["code_bytes_per_token"]),
            bit_histogram=meta["bit_histogram"],
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SpecZip 16x PCA-RWF codec utility (CPU-only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_eval = sub.add_parser("bench-synthetic", help="Fit/encode/decode synthetic low-rank states and print JSON metrics.")
    p_eval.add_argument("--n-tokens", type=int, default=1024)
    p_eval.add_argument("--dim", type=int, default=512)
    p_eval.add_argument("--rank", type=int, default=64)
    p_eval.add_argument("--ratio", type=float, default=16.0)
    p_eval.add_argument("--basis-mode", choices=VALID_BASIS_MODES, default="mean_in_subspace")
    p_eval.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.cmd == "bench-synthetic":
        rng = np.random.default_rng(a.seed)
        U = rng.standard_normal((a.n_tokens, a.rank))
        V = rng.standard_normal((a.rank, a.dim)) / math.sqrt(a.rank)
        decay = np.geomspace(1.0, 0.08, a.rank)
        mu = rng.standard_normal(a.dim) * 0.5
        X = (mu[None, :] + (U * decay[None, :]) @ V + 0.02 * rng.standard_normal((a.n_tokens, a.dim))).astype(np.float32)
        codec = SpecZipCodec.fit(X, SpecZipConfig(target_ratio=a.ratio, basis_mode=a.basis_mode))
        m = codec.evaluate(X)
        print(m.to_json())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
