#!/usr/bin/env python3
"""LSA-CPU LSAMAP1 inspector and map builder for CPU production models.

Builds, validates, and inspects ``LSAMAP1\\0`` binary projection maps consumed by
``llama_lsa_cpu`` (``src/llama-lsa-cpu.cpp``) using Python stdlib + NumPy only.

Supports:
  1. ``inspect_lsamap(path)``: parses and verifies the 108-byte ``LSAMAP1\\0``
     header, model/map identities, geometry, finite BF16 buffers, and payload
     SHA-256.
  2. ``build_orthogonal_lsamap(...)``: deterministic Haar-orthonormal QR
     projection maps for CPU production models (``35b_a3b``, ``q38fn_125b``,
     or custom geometry) with ``W_Q == W_K``.
  3. ``build_pca_lsamap_from_kv_dump(...)``: PCA subspace projection maps
     computed directly from ``llama-kvq-dump`` ``(H, D, T)`` ``.npy`` dumps
     over the RoPE-free ``[rope_dim : head_dim]`` coordinates.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any, Sequence

import numpy as np

LSAMAP_MAGIC = b"LSAMAP1\x00"
LSAMAP_VERSION = 1
LSAMAP_INDEX_DIM = 64
LSAMAP_HEADER_STRUCT = struct.Struct("<8s9I32s32s")
LSAMAP_HEADER_SIZE = LSAMAP_HEADER_STRUCT.size  # 108 bytes
LSAMAP_MAX_FILE_BYTES = 512 * 1024 * 1024
LSAMAP_MAX_HEAD_DIM = 1024
LSAMAP_MAX_LAYERS = 1024
LSAMAP_MAX_LAYER_ID = 4095
LSAMAP_MAX_IDENTITY_BYTES = 4096

_LAYER_KIND_RE = re.compile(
    r"(?:^|[/\\_-])(?:layer|lyr|il|l)[_-]?(\d+)(?:[/\\_-].*?)?[_-]([qk])\.npy$",
    re.IGNORECASE,
)
_LAYER_DIR_KIND_RE = re.compile(
    r"(?:^|[/\\])(?:layer|lyr|il)[_-]?(\d+)[/\\].*?[_-]([qk])\.npy$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelGeometryPreset:
    """Geometry preset for a CPU production model's global attention layers."""

    name: str
    model_id: str
    q_heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int
    idx_dim: int
    layers: tuple[int, ...]


PRESETS: dict[str, ModelGeometryPreset] = {
    "35b_a3b": ModelGeometryPreset(
        name="35b_a3b",
        model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        rope_dim=64,
        idx_dim=LSAMAP_INDEX_DIM,
        layers=(3, 7, 11, 15, 19, 23, 27, 31, 35, 39),
    ),
    "q38fn_125b": ModelGeometryPreset(
        name="q38fn_125b",
        model_id="Qwen3.8-Flash-Next-UD-IQ4_XS",
        q_heads=24,
        kv_heads=2,
        head_dim=256,
        rope_dim=64,
        idx_dim=LSAMAP_INDEX_DIM,
        layers=(3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47),
    ),
}


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert finite FP32 array to IEEE-754 round-to-nearest-even BF16 uint16."""
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Non-finite FP32 value cannot be encoded as BF16")
    u32 = arr_f32.view(np.uint32)
    bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
        np.uint16
    )
    decoded = bf16_u16_to_f32(bf16)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("FP32 value overflowed to non-finite during BF16 conversion")
    return bf16


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert uint16 BF16 array to FP32."""
    u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _validate_geometry(
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
    idx_dim: int,
    layers: Sequence[int],
    model_id: str,
    map_id: str,
) -> tuple[bytes, bytes, list[int]]:
    if idx_dim != LSAMAP_INDEX_DIM:
        raise ValueError(f"Unsupported idx_dim={idx_dim}; LSAMAP1 requires {LSAMAP_INDEX_DIM}")
    if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads != 0:
        raise ValueError(f"Invalid head geometry q_heads={q_heads}, kv_heads={kv_heads}")
    if head_dim <= 0 or head_dim > LSAMAP_MAX_HEAD_DIM or not (0 <= rope_dim < head_dim):
        raise ValueError(f"Invalid dim geometry head_dim={head_dim}, rope_dim={rope_dim}")

    layer_list = [int(layer) for layer in layers]
    if not layer_list or len(layer_list) > LSAMAP_MAX_LAYERS:
        raise ValueError(f"Invalid layer count {len(layer_list)}")
    seen: set[int] = set()
    for layer in layer_list:
        if layer < 0 or layer > LSAMAP_MAX_LAYER_ID:
            raise ValueError(f"Layer id {layer} outside [0, {LSAMAP_MAX_LAYER_ID}]")
        if layer in seen:
            raise ValueError(f"Duplicate layer id {layer}")
        seen.add(layer)

    if "\x00" in model_id or "\x00" in map_id:
        raise ValueError("Identity strings must not contain embedded NUL bytes")
    model_bytes = model_id.encode("utf-8")
    map_bytes = map_id.encode("utf-8")
    if len(model_bytes) > LSAMAP_MAX_IDENTITY_BYTES or len(map_bytes) > LSAMAP_MAX_IDENTITY_BYTES:
        raise ValueError("Identity string exceeds 4096 UTF-8 bytes")
    return model_bytes, map_bytes, sorted(layer_list)


def _normalize_sha256_bytes(source_sha256: str | bytes | None, fallback_seed_data: bytes) -> bytes:
    if source_sha256 is None:
        return hashlib.sha256(fallback_seed_data).digest()
    if isinstance(source_sha256, bytes):
        if len(source_sha256) != 32:
            raise ValueError(f"source_sha256 bytes must have length 32, got {len(source_sha256)}")
        return source_sha256
    cleaned = source_sha256.strip().lower()
    if len(cleaned) != 64:
        raise ValueError(f"source_sha256 hex must have length 64, got {len(cleaned)}")
    return bytes.fromhex(cleaned)


def write_lsamap(
    *,
    out_path: str | Path,
    model_id: str,
    map_id: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
    idx_dim: int,
    layer_weights: dict[int, tuple[np.ndarray, np.ndarray]],
    source_sha256: str | bytes | None = None,
) -> dict[str, Any]:
    """Serialize and SHA-256-seal an ``LSAMAP1\\0`` file, then verify via ``inspect_lsamap``."""
    model_bytes, map_bytes, sorted_layers = _validate_geometry(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layers=list(layer_weights.keys()),
        model_id=model_id,
        map_id=map_id,
    )
    rows = kv_heads * (head_dim - rope_dim)

    payload_parts: list[bytes] = [model_bytes, map_bytes]
    for layer in sorted_layers:
        wq, wk = layer_weights[layer]
        wq_arr = np.asarray(wq, dtype=np.float32)
        wk_arr = np.asarray(wk, dtype=np.float32)
        if wq_arr.shape != (rows, idx_dim) or wk_arr.shape != (rows, idx_dim):
            raise ValueError(
                f"Layer {layer} weight shape mismatch: expected ({rows}, {idx_dim}), "
                f"got Q={wq_arr.shape}, K={wk_arr.shape}"
            )
        wq_bf16 = f32_to_bf16_u16(wq_arr).astype("<u2", copy=False)
        wk_bf16 = f32_to_bf16_u16(wk_arr).astype("<u2", copy=False)
        payload_parts.append(struct.pack("<I", layer))
        payload_parts.append(wq_bf16.tobytes(order="C"))
        payload_parts.append(wk_bf16.tobytes(order="C"))

    payload = b"".join(payload_parts)
    payload_digest = hashlib.sha256(payload).digest()
    source_digest = _normalize_sha256_bytes(source_sha256, payload_digest)

    header = LSAMAP_HEADER_STRUCT.pack(
        LSAMAP_MAGIC,
        LSAMAP_VERSION,
        q_heads,
        kv_heads,
        head_dim,
        rope_dim,
        idx_dim,
        len(sorted_layers),
        len(model_bytes),
        len(map_bytes),
        source_digest,
        payload_digest,
    )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp")
    tmp_path.write_bytes(header + payload)
    tmp_path.replace(dest)
    return inspect_lsamap(dest)


def _parse_lsamap_bytes(path: Path) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
    if not path.is_file():
        raise FileNotFoundError(f"LSAMAP file not found: {path}")
    data = path.read_bytes()
    file_bytes = len(data)
    if file_bytes < LSAMAP_HEADER_SIZE or file_bytes > LSAMAP_MAX_FILE_BYTES:
        raise ValueError(f"Map size {file_bytes} outside [{LSAMAP_HEADER_SIZE}, {LSAMAP_MAX_FILE_BYTES}]")

    (
        magic,
        version,
        q_heads,
        kv_heads,
        head_dim,
        rope_dim,
        idx_dim,
        n_layers,
        mlen,
        ilen,
        source_sha_bytes,
        payload_sha_bytes,
    ) = LSAMAP_HEADER_STRUCT.unpack_from(data, 0)

    if magic != LSAMAP_MAGIC:
        raise ValueError(f"Malformed LSAMAP magic: {magic!r}")
    if (
        version != LSAMAP_VERSION
        or idx_dim != LSAMAP_INDEX_DIM
        or q_heads == 0
        or kv_heads == 0
        or q_heads % kv_heads != 0
        or rope_dim >= head_dim
        or head_dim > LSAMAP_MAX_HEAD_DIM
        or n_layers == 0
        or n_layers > LSAMAP_MAX_LAYERS
        or mlen > LSAMAP_MAX_IDENTITY_BYTES
        or ilen > LSAMAP_MAX_IDENTITY_BYTES
    ):
        raise ValueError(
            f"Unsupported LSAMAP geometry: version={version}, q={q_heads}, kv={kv_heads}, "
            f"d={head_dim}, rope={rope_dim}, idx={idx_dim}, nl={n_layers}, mlen={mlen}, ilen={ilen}"
        )

    payload = data[LSAMAP_HEADER_SIZE:]
    expected_payload_sha = payload_sha_bytes.hex()
    computed_payload_sha = hashlib.sha256(payload).hexdigest()
    if computed_payload_sha != expected_payload_sha:
        raise ValueError(
            f"LSAMAP payload SHA-256 mismatch: header={expected_payload_sha}, computed={computed_payload_sha}"
        )

    rows = kv_heads * (head_dim - rope_dim)
    layer_bytes = 4 + rows * idx_dim * 2 * 2
    expected_payload_size = mlen + ilen + n_layers * layer_bytes
    if len(payload) != expected_payload_size:
        raise ValueError(
            f"LSAMAP payload size mismatch: expected={expected_payload_size}, actual={len(payload)}"
        )

    offset = 0
    model_id = payload[offset : offset + mlen].decode("utf-8")
    offset += mlen
    map_id = payload[offset : offset + ilen].decode("utf-8")
    offset += ilen
    if "\x00" in model_id or "\x00" in map_id:
        raise ValueError("Identity strings contain embedded NUL byte")

    layers: list[int] = []
    weights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    wq_equals_wk = True
    max_ortho_err = 0.0
    eye = np.eye(idx_dim, dtype=np.float64)
    buf_elems = rows * idx_dim

    for _ in range(n_layers):
        (layer_id,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        if layer_id > LSAMAP_MAX_LAYER_ID or layer_id in weights:
            raise ValueError(f"Duplicate or malformed layer id: {layer_id}")

        q_raw = np.frombuffer(payload, dtype="<u2", count=buf_elems, offset=offset)
        offset += buf_elems * 2
        k_raw = np.frombuffer(payload, dtype="<u2", count=buf_elems, offset=offset)
        offset += buf_elems * 2

        wq = bf16_u16_to_f32(q_raw).reshape((rows, idx_dim))
        wk = bf16_u16_to_f32(k_raw).reshape((rows, idx_dim))
        if not np.all(np.isfinite(wq)) or not np.all(np.isfinite(wk)):
            raise ValueError(f"Non-finite BF16 weight value in layer {layer_id}")

        if not np.array_equal(q_raw, k_raw):
            wq_equals_wk = False

        for mat in (wq, wk):
            gram = mat.astype(np.float64).T @ mat.astype(np.float64)
            err = float(np.max(np.abs(gram - eye)))
            if err > max_ortho_err:
                max_ortho_err = err

        layers.append(int(layer_id))
        weights[int(layer_id)] = (wq, wk)

    if offset != len(payload):
        raise ValueError(f"Trailing bytes in payload: parsed={offset}, total={len(payload)}")

    info: dict[str, Any] = {
        "path": str(path),
        "magic": LSAMAP_MAGIC.decode("ascii").rstrip("\x00"),
        "version": int(version),
        "model_id": model_id,
        "map_id": map_id,
        "q_heads": int(q_heads),
        "kv_heads": int(kv_heads),
        "head_dim": int(head_dim),
        "rope_dim": int(rope_dim),
        "idx_dim": int(idx_dim),
        "rows": int(rows),
        "n_layers": int(n_layers),
        "layers": layers,
        "source_sha256": source_sha_bytes.hex(),
        "payload_sha256": expected_payload_sha,
        "computed_payload_sha256": computed_payload_sha,
        "sha256_valid": True,
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "file_bytes": file_bytes,
        "wq_equals_wk": wq_equals_wk,
        "max_orthonormal_err": round(max_ortho_err, 6),
    }
    return info, weights


def inspect_lsamap(path: str | Path) -> dict[str, Any]:
    """Parse and verify an ``LSAMAP1\\0`` binary file, returning header/payload metadata."""
    info, _ = _parse_lsamap_bytes(Path(path))
    return info


def load_lsamap_weights(path: str | Path) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Parse, verify, and return ``(metadata, {layer: (wq, wk)})`` from an ``LSAMAP1\\0`` file."""
    return _parse_lsamap_bytes(Path(path))


def _canonicalize_column_signs(mat: np.ndarray) -> np.ndarray:
    """Flip column signs so each column's largest-magnitude entry is non-negative."""
    if mat.size == 0:
        return mat
    idx = np.argmax(np.abs(mat), axis=0)
    vals = mat[idx, np.arange(mat.shape[1])]
    signs = np.where(vals >= 0.0, 1.0, -1.0)
    return mat * signs[None, :]


def build_orthogonal_lsamap(
    model_id: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
    idx_dim: int,
    layers: Sequence[int],
    out_path: str | Path,
    seed: int = 42,
    *,
    map_id: str | None = None,
    source_sha256: str | bytes | None = None,
) -> dict[str, Any]:
    """Build a deterministic Haar-orthonormal ``LSAMAP1\\0`` map (``W_Q == W_K``)."""
    rows = kv_heads * (head_dim - rope_dim)
    if rows < idx_dim:
        raise ValueError(f"Cannot build {rows}x{idx_dim} orthonormal matrix when rows < idx_dim")

    resolved_map_id = map_id or f"ortho-qr-seed{seed}"
    _, _, sorted_layers = _validate_geometry(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layers=layers,
        model_id=model_id,
        map_id=resolved_map_id,
    )

    layer_weights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for layer in sorted_layers:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(layer)]))
        gauss = rng.standard_normal((rows, idx_dim), dtype=np.float64)
        q_mat, r_mat = np.linalg.qr(gauss, mode="reduced")
        diag_signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
        ortho = _canonicalize_column_signs(q_mat * diag_signs[None, :]).astype(np.float32)
        layer_weights[layer] = (ortho, ortho)

    prov_blob = json.dumps(
        {
            "method": "orthogonal-qr",
            "seed": int(seed),
            "model_id": model_id,
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_dim": rope_dim,
            "idx_dim": idx_dim,
            "layers": sorted_layers,
        },
        sort_keys=True,
    ).encode("utf-8")

    return write_lsamap(
        out_path=out_path,
        model_id=model_id,
        map_id=resolved_map_id,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layer_weights=layer_weights,
        source_sha256=source_sha256 or hashlib.sha256(prov_blob).digest(),
    )


def _discover_dump_files(
    dump_dir: Path,
    target_layers: set[int],
) -> dict[int, dict[str, list[Path]]]:
    """Discover per-layer ``K`` / ``Q`` ``.npy`` files from ``metadata.jsonl`` or filenames."""
    if not dump_dir.is_dir():
        raise FileNotFoundError(f"Dump directory not found: {dump_dir}")

    by_layer: dict[int, dict[str, list[Path]]] = defaultdict(lambda: {"K": [], "Q": []})
    seen_paths: set[Path] = set()

    jsonl_path = dump_dir / "metadata.jsonl"
    if jsonl_path.is_file():
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            layer = row.get("layer")
            kind = str(row.get("kind") or row.get("role") or "").upper()
            fname = row.get("file")
            if layer is None or kind not in {"K", "Q"} or not isinstance(fname, str):
                continue
            layer_int = int(layer)
            if layer_int not in target_layers:
                continue
            fpath = (dump_dir / fname).resolve()
            if fpath.is_file() and fpath not in seen_paths:
                seen_paths.add(fpath)
                by_layer[layer_int][kind].append(fpath)

    for npy_path in sorted(dump_dir.rglob("*.npy")):
        resolved = npy_path.resolve()
        if resolved in seen_paths:
            continue
        rel = npy_path.relative_to(dump_dir).as_posix()
        match = _LAYER_KIND_RE.search(rel) or _LAYER_DIR_KIND_RE.search(rel)
        if match is None:
            continue
        layer_int = int(match.group(1))
        kind = match.group(2).upper()
        if layer_int not in target_layers or kind not in {"K", "Q"}:
            continue
        seen_paths.add(resolved)
        by_layer[layer_int][kind].append(resolved)

    for layer_int in by_layer:
        by_layer[layer_int]["K"].sort()
        by_layer[layer_int]["Q"].sort()
    return by_layer


def _extract_rope_free_samples(
    arr: np.ndarray,
    *,
    kind: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
) -> np.ndarray:
    """Convert ``(H, D, T)`` dump tensor to ``(T, kv_heads * (head_dim - rope_dim))`` float64."""
    arr_f64 = np.asarray(arr, dtype=np.float64)
    if arr_f64.ndim != 3:
        raise ValueError(f"Expected 3D (H, D, T) {kind} array, got shape {arr_f64.shape}")
    if not np.all(np.isfinite(arr_f64)):
        raise ValueError(f"Non-finite values in {kind} dump tensor")

    expected_h = kv_heads if kind == "K" else q_heads
    if arr_f64.shape[0] != expected_h or arr_f64.shape[1] != head_dim or arr_f64.shape[2] < 1:
        raise ValueError(
            f"Unexpected {kind} tensor shape {arr_f64.shape}; expected ({expected_h}, {head_dim}, T>=1)"
        )

    width = head_dim - rope_dim
    n_tok = arr_f64.shape[2]
    suffix = arr_f64[:, rope_dim:, :]  # (H, W, T)
    if kind == "Q":
        group_size = q_heads // kv_heads
        suffix = suffix.reshape((kv_heads, group_size, width, n_tok)).sum(axis=1)
    return np.transpose(suffix, (2, 0, 1)).reshape((n_tok, kv_heads * width))


def _fit_pca_basis(
    k_paths: list[Path],
    q_paths: list[Path],
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
    idx_dim: int,
) -> np.ndarray:
    """Fit top-``idx_dim`` orthonormal PCA directions over RoPE-free ``K``/``Q`` dumps."""
    rows = kv_heads * (head_dim - rope_dim)

    def _cov_for_paths(paths: list[Path], kind: str) -> np.ndarray | None:
        if not paths:
            return None
        samples: list[np.ndarray] = []
        total_tok = 0
        sum_vec = np.zeros(rows, dtype=np.float64)
        for p in paths:
            arr = np.load(p, allow_pickle=False)
            x = _extract_rope_free_samples(
                arr,
                kind=kind,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                rope_dim=rope_dim,
            )
            samples.append(x)
            total_tok += x.shape[0]
            sum_vec += x.sum(axis=0)
        mean_vec = sum_vec / float(total_tok)
        cov = np.zeros((rows, rows), dtype=np.float64)
        for x in samples:
            xc = x - mean_vec[None, :]
            cov += xc.T @ xc
        cov /= float(max(total_tok, 1))
        return 0.5 * (cov + cov.T)

    cov_k = _cov_for_paths(k_paths, "K")
    cov_q = _cov_for_paths(q_paths, "Q")

    if cov_k is not None and cov_q is not None:
        tr_k = float(np.trace(cov_k))
        tr_q = float(np.trace(cov_q))
        nk = cov_k / tr_k if tr_k > 1e-12 else cov_k
        nq = cov_q / tr_q if tr_q > 1e-12 else cov_q
        cov = 0.5 * (nk + nq)
    elif cov_k is not None:
        cov = cov_k
    elif cov_q is not None:
        cov = cov_q
    else:
        raise ValueError("No K or Q dump files found for layer")

    _, eigvecs = np.linalg.eigh(cov)
    basis = eigvecs[:, -idx_dim:][:, ::-1]
    return _canonicalize_column_signs(basis).astype(np.float32)


def build_pca_lsamap_from_kv_dump(
    dump_dir: str | Path,
    model_id: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int,
    idx_dim: int,
    layers: Sequence[int],
    out_path: str | Path,
    *,
    map_id: str = "pca-kvq-dump",
    source_sha256: str | bytes | None = None,
) -> dict[str, Any]:
    """Build a PCA ``LSAMAP1\\0`` map from ``llama-kvq-dump`` ``(H, D, T)`` ``.npy`` dumps."""
    rows = kv_heads * (head_dim - rope_dim)
    if rows < idx_dim:
        raise ValueError(f"Cannot build {rows}x{idx_dim} PCA map when rows < idx_dim")

    _, _, sorted_layers = _validate_geometry(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layers=layers,
        model_id=model_id,
        map_id=map_id,
    )

    dump_root = Path(dump_dir)
    discovered = _discover_dump_files(dump_root, set(sorted_layers))
    missing = [layer for layer in sorted_layers if not discovered[layer]["K"] and not discovered[layer]["Q"]]
    if missing:
        raise ValueError(f"Missing K/Q .npy dump files in {dump_root} for layers: {missing}")

    layer_weights: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    prov_hasher = hashlib.sha256()
    for layer in sorted_layers:
        k_paths = discovered[layer]["K"]
        q_paths = discovered[layer]["Q"]
        for p in [*k_paths, *q_paths]:
            prov_hasher.update(p.relative_to(dump_root.resolve()).as_posix().encode("utf-8"))
            prov_hasher.update(hashlib.sha256(p.read_bytes()).digest())
        basis = _fit_pca_basis(
            k_paths,
            q_paths,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            idx_dim=idx_dim,
        )
        layer_weights[layer] = (basis, basis)

    return write_lsamap(
        out_path=out_path,
        model_id=model_id,
        map_id=map_id,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layer_weights=layer_weights,
        source_sha256=source_sha256 or prov_hasher.digest(),
    )


def _parse_layers_arg(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _resolve_geometry(args: argparse.Namespace) -> tuple[str, int, int, int, int, int, list[int]]:
    if args.preset is not None:
        preset = PRESETS[args.preset]
        model_id = args.model_id or preset.model_id
        q_heads = args.q_heads if args.q_heads is not None else preset.q_heads
        kv_heads = args.kv_heads if args.kv_heads is not None else preset.kv_heads
        head_dim = args.head_dim if args.head_dim is not None else preset.head_dim
        rope_dim = args.rope_dim if args.rope_dim is not None else preset.rope_dim
        idx_dim = args.idx_dim if args.idx_dim is not None else preset.idx_dim
        layers = _parse_layers_arg(args.layers) if args.layers else list(preset.layers)
        return model_id, q_heads, kv_heads, head_dim, rope_dim, idx_dim, layers

    missing = [
        flag
        for flag, val in (
            ("--model-id", args.model_id),
            ("--q-heads", args.q_heads),
            ("--kv-heads", args.kv_heads),
            ("--head-dim", args.head_dim),
            ("--rope-dim", args.rope_dim),
            ("--layers", args.layers),
        )
        if val is None
    ]
    if missing:
        raise SystemExit(f"Provide --preset or all explicit geometry flags; missing: {', '.join(missing)}")

    idx_dim = args.idx_dim if args.idx_dim is not None else LSAMAP_INDEX_DIM
    return (
        args.model_id,
        int(args.q_heads),
        int(args.kv_heads),
        int(args.head_dim),
        int(args.rope_dim),
        int(idx_dim),
        _parse_layers_arg(args.layers),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and build LSAMAP1\\0 projection maps for llama_lsa_cpu.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", metavar="PATH", help="Inspect and verify an existing .lsamap file.")
    mode.add_argument(
        "--build-ortho",
        action="store_true",
        help="Build a deterministic Haar-orthonormal LSAMAP1\\0 file.",
    )
    mode.add_argument(
        "--build-pca",
        action="store_true",
        help="Build a PCA LSAMAP1\\0 file from llama-kvq-dump (H, D, T) .npy dumps.",
    )

    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        help="CPU production model geometry preset (35b_a3b or q38fn_125b).",
    )
    parser.add_argument("--dump-dir", metavar="DIR", help="Directory containing llama-kvq-dump .npy files.")
    parser.add_argument("--out", metavar="PATH", help="Output .lsamap path.")
    parser.add_argument("--model-id", help="Model identity UTF-8 string.")
    parser.add_argument("--map-id", help="Map provenance identity UTF-8 string.")
    parser.add_argument("--q-heads", type=int, help="Query head count.")
    parser.add_argument("--kv-heads", type=int, help="KV head count.")
    parser.add_argument("--head-dim", type=int, help="Physical head dimension.")
    parser.add_argument("--rope-dim", type=int, help="Rotary prefix dimension.")
    parser.add_argument("--idx-dim", type=int, default=None, help="Index dimension (must be 64).")
    parser.add_argument("--layers", help="Comma-separated global attention layer indices.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed for --build-ortho (default: 42).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.inspect:
        info = inspect_lsamap(args.inspect)
        print(json.dumps(info, indent=2))
        return 0

    if not args.out:
        parser.error("--out is required for --build-ortho and --build-pca")

    model_id, q_heads, kv_heads, head_dim, rope_dim, idx_dim, layers = _resolve_geometry(args)

    if args.build_ortho:
        info = build_orthogonal_lsamap(
            model_id=model_id,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            idx_dim=idx_dim,
            layers=layers,
            out_path=args.out,
            seed=args.seed,
            map_id=args.map_id,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.build_pca:
        if not args.dump_dir:
            parser.error("--dump-dir is required for --build-pca")
        info = build_pca_lsamap_from_kv_dump(
            dump_dir=args.dump_dir,
            model_id=model_id,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            idx_dim=idx_dim,
            layers=layers,
            out_path=args.out,
            map_id=args.map_id or "pca-kvq-dump",
        )
        print(json.dumps(info, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
