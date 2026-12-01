#!/usr/bin/env python3
"""Offline NumPy Q4_0 Attention-KL Simulator & M5 Monitor (KVQ-KMEAN-SIM-1).

Implements the offline simulation and verdict scorer for **KVQ-KMEAN-SIM-1**
(`handoffs/active/quantization-and-low-bit.md`, lines 342-345) and Monitor **M5**:

1. Auto-discovers post-RoPE ``(Q, K)`` tensors per full-attention layer across prompts
   from ``--dump-dir`` (supporting both ``.npy``/``.npz`` and ``.f32``+``.json`` pairs).
2. Reuses the exact ``ggml_quantize_q4_0_ref`` / ``dequantize_row_q4_0`` primitives
   (``ggml/src/ggml-quants.c:113-148,459-477``) via ``scripts.kernel_rnd.gvfattn_q4kv_oracle``
   and exact orthonormal Walsh-Hadamard (``fwht_blocks``) via
   ``scripts.benchmark.quant_rot_probe``.
3. Evaluates all predeclared arms against the F16 KV attention reference:
   - ``plain_q4_0``: standard 32-element block Q4_0 on ``K``.
   - ``static_mean_removal_q4_0``: subtract per-channel static mean ``mu_c`` before Q4_0,
     add ``mu_c`` back (equivalently folded into ``Q @ mu`` shift) for attention logits,
     reporting both zero-leakage held-out (leave-one-prompt-out + 50/50 split) and
     in-sample metrics.
   - ``first4_exact_q4_0``: keep first 4 sink tokens (``t < 4``) in F16 and quantize
     ``t >= 4`` to Q4_0.
   - ``keys_selective_rot_q4_0``: orthogonal FWHT rotation on ``K`` (and matching
     inverse/orthogonal transform on ``Q``) before Q4_0 quantization.
   - ``mean_removal_plus_first4_exact_q4_0``: combined diagnostic arm.
4. Emits a hygiene-clean JSON verdict with exact predeclared thresholds:
   - ``implement_static_mean_subtraction``:
     ``mean_energy_share > 0.30`` OR ``kl_reduction_vs_plain >= 0.20``
   - ``keep_selective_rotation``:
     ``rot_kl_reduction_vs_plain >= 0.30``
   - ``m5_first_full_attn_layer_override_triggered``:
     ``first_full_attn_layer_kl >= 2.0 * median_layer_kl`` (Monitor ``M5``)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark.quant_rot_probe import fwht_blocks, hadamard_matrix  # noqa: E402
from scripts.kernel_rnd.gvfattn_q4kv_oracle import (  # noqa: E402
    QK4_0,
    dequantize_row_q4_0,
    quantize_row_q4_0_ref,
)

SCHEMA_VERSION = "epyc.kvq_kmean_sim.v1"
TASK_ID = "KVQ-KMEAN-SIM-1"

MEAN_ENERGY_SHARE_THRESHOLD = 0.30
STATIC_MEAN_KL_REDUCTION_THRESHOLD = 0.20
ROT_KL_REDUCTION_THRESHOLD = 0.30
M5_FIRST_LAYER_RATIO_THRESHOLD = 2.0
FIRST_K_EXACT_TOKENS = 4

ARM_ORDER: tuple[str, ...] = (
    "plain_q4_0",
    "static_mean_removal_q4_0",
    "first4_exact_q4_0",
    "keys_selective_rot_q4_0",
    "mean_removal_plus_first4_exact_q4_0",
)

_LONG_DIGITS_RE = re.compile(r"\b[0-9]{12,19}\b")
_LAYER_RE = re.compile(r"(?:^|[/_.-])(?:layer|lyr|il|l)[_-]?(\d+)(?=$|[/_.-])", re.IGNORECASE)
_PROMPT_RE = re.compile(
    r"(?:^|[/_.-])(?:prompt|prm|seq|s|p)[_-]?(\d+)(?=$|[/_.-])", re.IGNORECASE
)
_ROLE_TOKEN_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class PromptKQ:
    """Normalized post-RoPE ``(Q, K)`` tensors for one prompt in one layer."""

    layer_id: int
    prompt_id: int
    q: np.ndarray  # float32, shape (T, n_head_q, head_dim)
    k: np.ndarray  # float32, shape (T, n_head_kv, head_dim)


def q4_0_quantize_dequantize(x: np.ndarray) -> np.ndarray:
    """Quantize float tensor along last axis with exact ``ggml_quantize_q4_0_ref`` and dequantize."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected >= 1D array, got shape {arr.shape}")
    if arr.shape[-1] % QK4_0 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by QK4_0={QK4_0}")
    raw = quantize_row_q4_0_ref(arr)
    return dequantize_row_q4_0(raw)


def default_rot_block_size(head_dim: int) -> int:
    """Largest power-of-2 block size dividing ``head_dim`` (matches ``attn_rot_hadamard[n]``)."""
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")
    return head_dim & -head_dim


def round_floats(obj: Any, decimals: int = 6) -> Any:
    """Recursively round finite floats to ``decimals`` places and reject NaN/Inf."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered in JSON output: {val!r}")
        rounded = round(val, decimals)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): round_floats(v, decimals=decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, decimals=decimals) for v in obj]
    return obj


def assert_json_hygiene(raw: str) -> None:
    """Enforce zero standalone ``/tmp/`` paths and zero 12-19 digit numeric tokens."""
    if "/tmp/" in raw:
        raise ValueError("JSON hygiene violation: found '/tmp/' in serialized output")
    m = _LONG_DIGITS_RE.search(raw)
    if m is not None:
        raise ValueError(f"JSON hygiene violation: found 12-19 digit token {m.group(0)!r}")


def serialize_clean_json(payload: dict[str, Any], decimals: int = 6) -> str:
    """Round floats, serialize with ``allow_nan=False``, and verify hygiene invariants."""
    rounded = round_floats(payload, decimals=decimals)
    raw = json.dumps(rounded, indent=2, allow_nan=False) + "\n"
    assert_json_hygiene(raw)
    return raw


def _parse_role_from_name(stem: str) -> str | None:
    tokens = [tok for tok in _ROLE_TOKEN_RE.split(stem.lower()) if tok]
    for tok in reversed(tokens):
        if tok in {"q", "query", "qrope", "k", "key", "krope"}:
            return "Q" if tok.startswith("q") else "K"
    if stem.lower().endswith("_q") or stem.lower().startswith("q_"):
        return "Q"
    if stem.lower().endswith("_k") or stem.lower().startswith("k_"):
        return "K"
    return None


def _parse_int_from_meta(meta: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in meta and meta[key] is not None:
            return int(meta[key])
    return None


def _shape_from_meta(meta: dict[str, Any], role: str) -> tuple[int, ...] | None:
    role_lower = role.lower()
    for key in (f"{role_lower}_shape", "shape"):
        if key in meta and isinstance(meta[key], list):
            return tuple(int(v) for v in meta[key])
    for key in (f"{role_lower}_ne", "ne"):
        if key in meta and isinstance(meta[key], list):
            ne = [int(v) for v in meta[key] if int(v) > 0]
            if ne:
                return tuple(reversed(ne))
    n_tok = _parse_int_from_meta(meta, ("n_tokens", "n_tok", "seq_len", "tokens"))
    head_dim = _parse_int_from_meta(meta, ("head_dim", "n_embd_head", "n_embd_head_k", "d_head"))
    n_head = (
        _parse_int_from_meta(meta, ("n_head", "n_head_q", "n_heads"))
        if role == "Q"
        else _parse_int_from_meta(meta, ("n_head_kv", "n_kv_heads", "n_head"))
    )
    if n_tok is not None and n_head is not None and head_dim is not None:
        return (n_tok, n_head, head_dim)
    return None


def _normalize_kq_tensor(arr: np.ndarray, meta: dict[str, Any], role: str) -> np.ndarray:
    """Normalize loaded array to canonical ``(T, n_heads, head_dim)`` float32."""
    out = np.asarray(arr, dtype=np.float32)
    while out.ndim == 4 and out.shape[0] == 1:
        out = out[0]
    while out.ndim == 4 and out.shape[-1] == 1:
        out = out[..., 0]

    head_dim = _parse_int_from_meta(meta, ("head_dim", "n_embd_head", "n_embd_head_k", "d_head"))
    n_heads = (
        _parse_int_from_meta(meta, ("n_head", "n_head_q", "n_heads"))
        if role == "Q"
        else _parse_int_from_meta(meta, ("n_head_kv", "n_kv_heads"))
    )
    n_tokens = _parse_int_from_meta(meta, ("n_tokens", "n_tok", "seq_len", "tokens"))
    layout = str(meta.get("layout", "")).upper().replace(" ", "")

    if out.ndim == 2:
        t_len, flat_dim = out.shape
        if head_dim is not None and flat_dim % head_dim == 0:
            out = out.reshape((t_len, flat_dim // head_dim, head_dim))
        elif n_heads is not None and flat_dim % n_heads == 0:
            out = out.reshape((t_len, n_heads, flat_dim // n_heads))
        else:
            raise ValueError(
                f"Cannot infer 3D (T, H, D) shape from 2D {role} tensor with shape {out.shape}"
            )
    elif out.ndim == 3:
        if layout in {"H,D,T", "N_HEAD,HEAD_DIM,N_TOKENS", "HEAD,DIM,TOKEN"}:
            out = np.transpose(out, (2, 0, 1))
        elif layout in {"H,T,D", "N_HEAD,N_TOKENS,HEAD_DIM", "HEAD,TOKEN,DIM"}:
            out = np.transpose(out, (1, 0, 2))
        elif (
            meta.get("_from_kvq_dump_jsonl")
            and out.shape[1] % QK4_0 == 0
            and (out.shape[2] % QK4_0 != 0 or out.shape[1] in {64, 128, 256, 512})
        ):
            # llama-kvq-dump.cpp writes C-order (n_head, head_dim, n_tokens)
            out = np.transpose(out, (2, 0, 1))
        elif (
            head_dim is not None
            and out.shape[1] == head_dim
            and out.shape[2] != head_dim
        ):
            out = np.transpose(out, (2, 0, 1))
        elif (
            n_heads is not None
            and out.shape[0] == n_heads
            and out.shape[1] != n_heads
            and (n_tokens is None or out.shape[1] == n_tokens)
        ):
            out = np.transpose(out, (1, 0, 2))
        elif out.shape[-1] % QK4_0 != 0 and out.shape[1] % QK4_0 == 0:
            # Fallback for (n_head, head_dim, n_tokens) dumps without explicit layout
            out = np.transpose(out, (2, 0, 1))
    else:
        raise ValueError(f"Expected 2D/3D/4D(batch=1) {role} tensor, got shape {out.shape}")

    if out.shape[-1] % QK4_0 != 0:
        raise ValueError(
            f"{role} head_dim={out.shape[-1]} must be divisible by QK4_0={QK4_0}"
        )
    return np.ascontiguousarray(out, dtype=np.float32)


def _find_companion_json(path: Path, role: str) -> Path | None:
    direct = path.with_suffix(".json")
    if direct.is_file():
        return direct
    stem = path.stem
    suffix = f"_{role}"
    for candidate_suffix in (suffix, suffix.lower()):
        if stem.endswith(candidate_suffix):
            pair_json = path.with_name(stem[: -len(candidate_suffix)] + ".json")
            if pair_json.is_file():
                return pair_json
    return None


def _load_global_meta(dump_path: Path) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for name in ("meta.json", "dump_meta.json", "manifest.json"):
        p = dump_path / name
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged.update(data)
                break
    jsonl_path = dump_path / "metadata.jsonl"
    if jsonl_path.is_file():
        files_meta = dict(merged.get("files", {})) if isinstance(merged.get("files"), dict) else {}
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fname = row.get("file")
            if isinstance(fname, str) and fname:
                entry = dict(row)
                if "kind" in row and "role" not in entry:
                    entry["role"] = row["kind"]
                if "prompt_idx" in row and "prompt_id" not in entry:
                    entry["prompt_id"] = row["prompt_idx"]
                # llama-kvq-dump.cpp writes C-order (n_head, head_dim, n_tokens)
                if isinstance(row.get("shape"), list) and len(row["shape"]) == 3 and "layout" not in entry:
                    entry["layout"] = "H,D,T"
                    entry["_from_kvq_dump_jsonl"] = True
                files_meta[fname] = entry
        merged["files"] = files_meta
    return merged


def discover_and_load_dump(
    dump_dir: str | Path,
    *,
    min_tokens: int = 1,
) -> dict[int, list[PromptKQ]]:
    """Auto-discover per-layer ``(Q, K)`` tensors across prompts in ``dump_dir``.

    Supports ``.npy``, ``.npz``, and ``.f32``/``.bin``/``.raw`` + ``.json`` metadata pairs.
    """
    root = Path(dump_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dump directory does not exist: {root}")

    global_meta = _load_global_meta(root)
    global_files_meta = global_meta.get("files", {}) if isinstance(global_meta.get("files"), dict) else {}

    buckets: dict[tuple[int, int], dict[str, tuple[np.ndarray, dict[str, Any]]]] = {}
    tensor_paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".npy", ".npz", ".f32", ".bin", ".raw"}
    )
    if not tensor_paths:
        raise ValueError(f"No .npy/.npz/.f32 dump files found under {root}")

    for path in tensor_paths:
        rel = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()

        if suffix == ".npz":
            file_meta = dict(global_meta)
            comp = _find_companion_json(path, "")
            if comp is not None:
                file_meta.update(json.loads(comp.read_text(encoding="utf-8")))
            layer_match = _LAYER_RE.search(rel)
            prompt_match = _PROMPT_RE.search(rel)
            layer_id = _parse_int_from_meta(file_meta, ("layer_id", "layer", "il"))
            if layer_id is None and layer_match is not None:
                layer_id = int(layer_match.group(1))
            if layer_id is None:
                raise ValueError(f"Cannot infer layer_id for {rel}")
            prompt_id = _parse_int_from_meta(file_meta, ("prompt_id", "prompt", "seq_id"))
            if prompt_id is None:
                prompt_id = int(prompt_match.group(1)) if prompt_match is not None else 0

            with np.load(path, allow_pickle=False) as npz:
                keys = {k.lower(): k for k in npz.files}
                q_key = keys.get("q") or keys.get("query")
                k_key = keys.get("k") or keys.get("key")
                if q_key is None or k_key is None:
                    raise ValueError(f"NPZ {rel} must contain both Q and K arrays, found {npz.files}")
                q_arr = _normalize_kq_tensor(npz[q_key], file_meta, "Q")
                k_arr = _normalize_kq_tensor(npz[k_key], file_meta, "K")
            entry = buckets.setdefault((layer_id, prompt_id), {})
            entry["Q"] = (q_arr, file_meta)
            entry["K"] = (k_arr, file_meta)
            continue

        file_meta = dict(global_meta)
        if rel in global_files_meta and isinstance(global_files_meta[rel], dict):
            file_meta.update(global_files_meta[rel])

        inferred_role = _parse_role_from_name(path.stem)
        comp = _find_companion_json(path, inferred_role or "")
        if comp is not None:
            file_meta.update(json.loads(comp.read_text(encoding="utf-8")))

        role_raw = file_meta.get("role") or file_meta.get("tensor") or inferred_role
        if role_raw is None:
            raise ValueError(f"Cannot infer Q/K role from filename or JSON metadata: {rel}")
        role = "Q" if str(role_raw).strip().upper().startswith("Q") else "K"

        layer_id = _parse_int_from_meta(file_meta, ("layer_id", "layer", "il"))
        if layer_id is None:
            m_layer = _LAYER_RE.search(rel)
            if m_layer is None:
                raise ValueError(f"Cannot infer layer_id from filename or JSON metadata: {rel}")
            layer_id = int(m_layer.group(1))

        prompt_id = _parse_int_from_meta(file_meta, ("prompt_id", "prompt", "seq_id"))
        if prompt_id is None:
            m_prompt = _PROMPT_RE.search(rel)
            prompt_id = int(m_prompt.group(1)) if m_prompt is not None else 0

        if suffix == ".npy":
            raw_arr = np.load(path, allow_pickle=False)
        else:
            shape = _shape_from_meta(file_meta, role)
            if shape is None:
                raise ValueError(
                    f"Raw float dump {rel} requires companion .json with shape/ne or n_tokens/n_head/head_dim"
                )
            dtype_str = str(file_meta.get("dtype", "float32")).lower()
            np_dtype = np.float16 if dtype_str in {"f16", "fp16", "float16"} else np.float32
            raw_arr = np.fromfile(path, dtype=np_dtype).reshape(shape)

        # Support packed 4D (n_prompts, T, H, D) files if prompt_id was omitted and axis 0 > 1
        if (
            raw_arr.ndim == 4
            and raw_arr.shape[0] > 1
            and _parse_int_from_meta(file_meta, ("prompt_id", "prompt", "seq_id")) is None
            and _PROMPT_RE.search(rel) is None
        ):
            for p_idx in range(raw_arr.shape[0]):
                norm = _normalize_kq_tensor(raw_arr[p_idx], file_meta, role)
                buckets.setdefault((layer_id, p_idx), {})[role] = (norm, file_meta)
        else:
            norm = _normalize_kq_tensor(raw_arr, file_meta, role)
            buckets.setdefault((layer_id, prompt_id), {})[role] = (norm, file_meta)

    by_layer: dict[int, list[PromptKQ]] = {}
    for (layer_id, prompt_id) in sorted(buckets.keys()):
        pair = buckets[(layer_id, prompt_id)]
        if "Q" not in pair or "K" not in pair:
            missing = "K" if "Q" in pair else "Q"
            raise ValueError(
                f"Incomplete dump for layer={layer_id} prompt={prompt_id}: missing {missing}"
            )
        q_arr, _ = pair["Q"]
        k_arr, _ = pair["K"]
        if q_arr.shape[0] != k_arr.shape[0] or q_arr.shape[2] != k_arr.shape[2]:
            raise ValueError(
                f"Shape mismatch for layer={layer_id} prompt={prompt_id}: "
                f"Q={q_arr.shape} vs K={k_arr.shape}"
            )
        if q_arr.shape[1] % k_arr.shape[1] != 0:
            raise ValueError(
                f"GQA divisibility failed for layer={layer_id} prompt={prompt_id}: "
                f"n_head_q={q_arr.shape[1]} not divisible by n_head_kv={k_arr.shape[1]}"
            )
        if q_arr.shape[0] < min_tokens:
            continue
        by_layer.setdefault(layer_id, []).append(
            PromptKQ(layer_id=layer_id, prompt_id=prompt_id, q=q_arr, k=k_arr)
        )
    if not by_layer:
        raise ValueError(f"No Q/K prompt pairs with n_tokens >= {min_tokens} found under {root}")
    return by_layer


def compute_mean_energy_share(k_list: list[np.ndarray]) -> dict[str, Any]:
    """Compute ``||mu||^2 / E[||k||^2]`` per KV head and across all tokens in a layer."""
    if not k_list:
        raise ValueError("k_list cannot be empty")
    k_all = np.concatenate([np.asarray(k, dtype=np.float64) for k in k_list], axis=0)
    mu = np.mean(k_all, axis=0)  # (H_kv, D)
    mu_energy_per_head = np.sum(mu * mu, axis=-1)
    total_energy_per_head = np.mean(np.sum(k_all * k_all, axis=-1), axis=0)

    total_sum = float(np.sum(total_energy_per_head))
    layer_share = float(np.sum(mu_energy_per_head) / total_sum) if total_sum > 0.0 else 0.0
    per_head_shares = np.where(
        total_energy_per_head > 0.0,
        mu_energy_per_head / np.maximum(total_energy_per_head, 1e-30),
        0.0,
    )
    return {
        "mean_energy_share": layer_share,
        "per_head_min": float(np.min(per_head_shares)),
        "per_head_mean": float(np.mean(per_head_shares)),
        "per_head_max": float(np.max(per_head_shares)),
        "mu_l2_sq": float(np.sum(mu_energy_per_head)),
        "expected_k_l2_sq": total_sum,
        "n_tokens_total": int(k_all.shape[0]),
    }


def compute_causal_gqa_kl(
    q_ref: np.ndarray,
    k_ref: np.ndarray,
    k_arm: np.ndarray,
    *,
    q_arm: np.ndarray | None = None,
    query_chunk_size: int = 128,
) -> float:
    """Compute causal-masked GQA ``KL(softmax(Q K_ref^T / sqrt(d)) || softmax(Q_arm K_arm^T / sqrt(d)))``."""
    qr = np.asarray(q_ref, dtype=np.float32)
    qa = qr if q_arm is None else np.asarray(q_arm, dtype=np.float32)
    kr = np.asarray(k_ref, dtype=np.float32)
    ka = np.asarray(k_arm, dtype=np.float32)

    if qr.shape != qa.shape or kr.shape != ka.shape:
        raise ValueError(f"Mismatched Q/K shapes: {qr.shape}/{qa.shape}, {kr.shape}/{ka.shape}")
    t_len, n_head_q, head_dim = qr.shape
    t_k, n_head_kv, d_k = kr.shape
    if t_len != t_k or head_dim != d_k or n_head_q % n_head_kv != 0:
        raise ValueError(f"Incompatible Q={qr.shape} and K={kr.shape}")

    gqa = n_head_q // n_head_kv
    scale = 1.0 / math.sqrt(float(head_dim))

    qr_g = np.transpose(qr, (1, 0, 2)).reshape(n_head_kv, gqa, t_len, head_dim)
    qa_g = np.transpose(qa, (1, 0, 2)).reshape(n_head_kv, gqa, t_len, head_dim)
    kr_h = np.transpose(kr, (1, 0, 2))
    ka_h = np.transpose(ka, (1, 0, 2))

    key_idx = np.arange(t_len, dtype=np.int32)
    kl_sum = 0.0
    total_dists = 0

    for h_kv in range(n_head_kv):
        kr_t = kr_h[h_kv].T  # (D, T)
        ka_t = ka_h[h_kv].T
        for start in range(0, t_len, query_chunk_size):
            end = min(t_len, start + query_chunk_size)
            q_idx = np.arange(start, end, dtype=np.int32)
            mask = key_idx[None, :] <= q_idx[:, None]  # (chunk, T)

            logits_r = np.matmul(qr_g[h_kv, :, start:end, :], kr_t).astype(np.float64) * scale
            logits_a = np.matmul(qa_g[h_kv, :, start:end, :], ka_t).astype(np.float64) * scale

            masked_r = np.where(mask[None, :, :], logits_r, -np.inf)
            masked_a = np.where(mask[None, :, :], logits_a, -np.inf)

            max_r = np.max(masked_r, axis=-1, keepdims=True)
            shift_r = masked_r - max_r
            log_p = shift_r - np.log(np.sum(np.exp(shift_r), axis=-1, keepdims=True))

            max_a = np.max(masked_a, axis=-1, keepdims=True)
            shift_a = masked_a - max_a
            log_q = shift_a - np.log(np.sum(np.exp(shift_a), axis=-1, keepdims=True))

            p = np.exp(log_p)
            safe_log_p = np.where(mask[None, :, :], log_p, 0.0)
            safe_log_q = np.where(mask[None, :, :], log_q, 0.0)
            terms = np.where(mask[None, :, :] & (p > 0.0), p * (safe_log_p - safe_log_q), 0.0)
            kl_pos = np.maximum(np.sum(terms, axis=-1), 0.0)
            kl_sum += float(np.sum(kl_pos))
            total_dists += gqa * (end - start)

    return kl_sum / float(total_dists) if total_dists > 0 else 0.0


def _summarize_kl_series(kls: list[float], weights: list[int]) -> dict[str, Any]:
    if not kls:
        return {
            "mean_kl": None,
            "median_kl": None,
            "p95_kl": None,
            "max_kl": None,
            "n_prompts": 0,
        }
    arr = np.asarray(kls, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    weighted_mean = float(np.sum(arr * w) / w_sum) if w_sum > 0.0 else float(np.mean(arr))
    return {
        "mean_kl": weighted_mean,
        "median_kl": float(np.median(arr)),
        "p95_kl": float(np.percentile(arr, 95)),
        "max_kl": float(np.max(arr)),
        "n_prompts": len(kls),
    }


def _verify_q_mu_shift_equivalence(q: np.ndarray, k: np.ndarray, mu: np.ndarray) -> float:
    """Verify ``Q @ (q4_0(K - mu) + mu)^T`` matches ``Q @ q4_0(K - mu)^T + Q @ mu^T``."""
    k_centered_q4 = q4_0_quantize_dequantize(k - mu[None, :, :])
    k_reconstructed = k_centered_q4 + mu[None, :, :]

    t_len, n_head_q, head_dim = q.shape
    n_head_kv = k.shape[1]
    gqa = n_head_q // n_head_kv
    scale = 1.0 / math.sqrt(float(head_dim))

    q_g = np.transpose(q, (1, 0, 2)).reshape(n_head_kv, gqa, t_len, head_dim).astype(np.float64)
    k_rec_h = np.transpose(k_reconstructed, (1, 0, 2)).astype(np.float64)
    k_cent_h = np.transpose(k_centered_q4, (1, 0, 2)).astype(np.float64)
    mu_d = mu.astype(np.float64)

    max_diff = 0.0
    for h_kv in range(n_head_kv):
        logits_direct = np.matmul(q_g[h_kv], k_rec_h[h_kv].T) * scale
        q_dot_mu = np.matmul(q_g[h_kv], mu_d[h_kv])[:, :, None]  # (gqa, T, 1)
        logits_folded = (np.matmul(q_g[h_kv], k_cent_h[h_kv].T) + q_dot_mu) * scale
        diff = float(np.max(np.abs(logits_direct - logits_folded)))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def simulate_layer(
    layer_id: int,
    prompts: list[PromptKQ],
    *,
    rot_block_size: int | None = None,
) -> dict[str, Any]:
    """Run all predeclared KVQ-KMEAN-SIM-1 arms on one full-attention layer."""
    if not prompts:
        raise ValueError(f"Layer {layer_id} has no prompts")

    head_dim = int(prompts[0].q.shape[2])
    n_head_q = int(prompts[0].q.shape[1])
    n_head_kv = int(prompts[0].k.shape[1])
    eff_rot_block = default_rot_block_size(head_dim) if rot_block_size is None else rot_block_size
    if head_dim % eff_rot_block != 0:
        raise ValueError(f"head_dim={head_dim} not divisible by rot_block_size={eff_rot_block}")

    k_list = [p.k for p in prompts]
    mean_energy = compute_mean_energy_share(k_list)

    n_prompts = len(prompts)
    k_sums = [np.sum(p.k.astype(np.float64), axis=0) for p in prompts]
    t_counts = [int(p.k.shape[0]) for p in prompts]
    total_tokens = sum(t_counts)
    total_k_sum = sum(k_sums[1:], k_sums[0].copy())
    mu_in_sample = (total_k_sum / float(total_tokens)).astype(np.float32)

    half_split_idx = n_prompts // 2
    if n_prompts >= 2:
        cal_tokens = sum(t_counts[:half_split_idx])
        cal_sum = sum(k_sums[1:half_split_idx], k_sums[0].copy())
        mu_first_half = (cal_sum / float(cal_tokens)).astype(np.float32)
    else:
        mu_first_half = mu_in_sample

    arm_kls: dict[str, list[float]] = {arm: [] for arm in ARM_ORDER}
    static_insample_kls: list[float] = []
    static_half_kls: list[float] = []
    static_half_weights: list[int] = []

    q_mu_fold_max_logit_diff = 0.0

    for idx, p in enumerate(prompts):
        q_f32 = p.q.astype(np.float32)
        k_f32 = p.k.astype(np.float32)
        k_f16 = k_f32.astype(np.float16).astype(np.float32)
        t_len = t_counts[idx]

        # 1. plain_q4_0
        k_plain = q4_0_quantize_dequantize(k_f32)
        arm_kls["plain_q4_0"].append(compute_causal_gqa_kl(q_f32, k_f16, k_plain))

        # 2. static_mean_removal_q4_0 (held-out LOO when n_prompts >= 2, plus in-sample & 50/50 split)
        if n_prompts >= 2 and total_tokens > t_len:
            mu_eval = ((total_k_sum - k_sums[idx]) / float(total_tokens - t_len)).astype(np.float32)
        else:
            mu_eval = mu_in_sample

        if idx == 0:
            q_mu_fold_max_logit_diff = _verify_q_mu_shift_equivalence(q_f32, k_f32, mu_eval)

        k_static_eval = q4_0_quantize_dequantize(k_f32 - mu_eval[None, :, :]) + mu_eval[None, :, :]
        arm_kls["static_mean_removal_q4_0"].append(
            compute_causal_gqa_kl(q_f32, k_f16, k_static_eval)
        )

        k_static_ins = (
            q4_0_quantize_dequantize(k_f32 - mu_in_sample[None, :, :]) + mu_in_sample[None, :, :]
        )
        static_insample_kls.append(compute_causal_gqa_kl(q_f32, k_f16, k_static_ins))

        if n_prompts >= 2 and idx >= half_split_idx:
            k_static_half = (
                q4_0_quantize_dequantize(k_f32 - mu_first_half[None, :, :])
                + mu_first_half[None, :, :]
            )
            static_half_kls.append(compute_causal_gqa_kl(q_f32, k_f16, k_static_half))
            static_half_weights.append(t_len)

        # 3. first4_exact_q4_0
        n_exact = min(FIRST_K_EXACT_TOKENS, t_len)
        k_first4 = k_plain.copy()
        k_first4[:n_exact] = k_f16[:n_exact]
        arm_kls["first4_exact_q4_0"].append(compute_causal_gqa_kl(q_f32, k_f16, k_first4))

        # 4. keys_selective_rot_q4_0 (FWHT on K and matching FWHT on Q)
        k_rot = fwht_blocks(k_f32, block_size=eff_rot_block).astype(np.float32)
        k_rot_q4 = q4_0_quantize_dequantize(k_rot)
        q_rot = fwht_blocks(q_f32, block_size=eff_rot_block).astype(np.float32)
        arm_kls["keys_selective_rot_q4_0"].append(
            compute_causal_gqa_kl(q_f32, k_f16, k_rot_q4, q_arm=q_rot)
        )

        # 5. Diagnostic: mean_removal + first4_exact
        k_comb = k_static_eval.copy()
        k_comb[:n_exact] = k_f16[:n_exact]
        arm_kls["mean_removal_plus_first4_exact_q4_0"].append(
            compute_causal_gqa_kl(q_f32, k_f16, k_comb)
        )

    arms_summary = {arm: _summarize_kl_series(arm_kls[arm], t_counts) for arm in ARM_ORDER}
    plain_mean = float(arms_summary["plain_q4_0"]["mean_kl"])
    for arm in ARM_ORDER:
        arm_mean = float(arms_summary[arm]["mean_kl"])
        arms_summary[arm]["kl_reduction_vs_plain"] = (
            (plain_mean - arm_mean) / plain_mean if plain_mean > 0.0 else 0.0
        )

    static_ins_summary = _summarize_kl_series(static_insample_kls, t_counts)
    static_half_summary = _summarize_kl_series(static_half_kls, static_half_weights)
    static_ins_mean = float(static_ins_summary["mean_kl"])
    static_ins_summary["kl_reduction_vs_plain"] = (
        (plain_mean - static_ins_mean) / plain_mean if plain_mean > 0.0 else 0.0
    )
    if static_half_summary["mean_kl"] is not None:
        half_plain = float(
            _summarize_kl_series(
                arm_kls["plain_q4_0"][half_split_idx:], t_counts[half_split_idx:]
            )["mean_kl"]
        )
        half_mean = float(static_half_summary["mean_kl"])
        static_half_summary["kl_reduction_vs_plain"] = (
            (half_plain - half_mean) / half_plain if half_plain > 0.0 else 0.0
        )
    else:
        static_half_summary["kl_reduction_vs_plain"] = None

    return {
        "layer_id": int(layer_id),
        "n_prompts": n_prompts,
        "n_head_q": n_head_q,
        "n_head_kv": n_head_kv,
        "gqa_ratio": n_head_q // n_head_kv,
        "head_dim": head_dim,
        "rot_block_size": eff_rot_block,
        "mean_energy": mean_energy,
        "arms": arms_summary,
        "static_mean_removal_details": {
            "held_out_mode": "leave_one_prompt_out" if n_prompts >= 2 else "in_sample_single_prompt",
            "held_out_available": n_prompts >= 2,
            "held_out_loo": arms_summary["static_mean_removal_q4_0"],
            "held_out_half_split": static_half_summary,
            "in_sample": static_ins_summary,
            "q_mu_fold_max_logit_diff": q_mu_fold_max_logit_diff,
        },
    }


def evaluate_simulation(
    by_layer: dict[int, list[PromptKQ]],
    *,
    source_mode: str,
    rot_block_size: int | None = None,
    first_full_attn_layer: int | None = None,
) -> dict[str, Any]:
    """Run full-layer simulation and compute exact predeclared ``KVQ-KMEAN-SIM-1`` + ``M5`` verdicts."""
    if not by_layer:
        raise ValueError("No layers provided for simulation")

    layer_ids = sorted(by_layer.keys())
    first_layer_id = min(layer_ids) if first_full_attn_layer is None else int(first_full_attn_layer)
    if first_layer_id not in by_layer:
        raise ValueError(
            f"first_full_attn_layer={first_layer_id} not present in discovered layers {layer_ids}"
        )

    per_layer = [
        simulate_layer(lid, by_layer[lid], rot_block_size=rot_block_size) for lid in layer_ids
    ]
    by_lid = {entry["layer_id"]: entry for entry in per_layer}

    energy_shares = [float(entry["mean_energy"]["mean_energy_share"]) for entry in per_layer]
    mean_energy_dist = {
        "mean": float(np.mean(energy_shares)),
        "median": float(statistics.median(energy_shares)),
        "min": float(np.min(energy_shares)),
        "max": float(np.max(energy_shares)),
        "layers_above_30pct": [
            int(entry["layer_id"])
            for entry in per_layer
            if float(entry["mean_energy"]["mean_energy_share"]) > MEAN_ENERGY_SHARE_THRESHOLD
        ],
    }

    arm_aggregates: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        layer_kls = [float(entry["arms"][arm]["mean_kl"]) for entry in per_layer]
        arm_aggregates[arm] = {
            "mean_kl": float(np.mean(layer_kls)),
            "median_kl": float(statistics.median(layer_kls)),
            "min_kl": float(np.min(layer_kls)),
            "max_kl": float(np.max(layer_kls)),
            "first_full_attn_layer_kl": float(by_lid[first_layer_id]["arms"][arm]["mean_kl"]),
        }

    plain_agg_kl = arm_aggregates["plain_q4_0"]["mean_kl"]
    for arm in ARM_ORDER:
        kl_val = arm_aggregates[arm]["mean_kl"]
        arm_aggregates[arm]["kl_reduction_vs_plain"] = (
            (plain_agg_kl - kl_val) / plain_agg_kl if plain_agg_kl > 0.0 else 0.0
        )

    # Also summarize in-sample static mean removal for leak-check comparison
    ins_kls = [
        float(entry["static_mean_removal_details"]["in_sample"]["mean_kl"]) for entry in per_layer
    ]
    ins_mean_kl = float(np.mean(ins_kls))
    static_insample_reduction = (
        (plain_agg_kl - ins_mean_kl) / plain_agg_kl if plain_agg_kl > 0.0 else 0.0
    )

    static_kl_reduction = float(arm_aggregates["static_mean_removal_q4_0"]["kl_reduction_vs_plain"])
    rot_kl_reduction = float(arm_aggregates["keys_selective_rot_q4_0"]["kl_reduction_vs_plain"])

    m5_by_arm: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        first_kl = arm_aggregates[arm]["first_full_attn_layer_kl"]
        med_kl = arm_aggregates[arm]["median_kl"]
        if med_kl > 0.0:
            ratio: float | None = first_kl / med_kl
            triggered = bool(ratio >= M5_FIRST_LAYER_RATIO_THRESHOLD)
        else:
            ratio = 1.0 if first_kl == 0.0 else None
            triggered = bool(first_kl > 0.0)
        m5_by_arm[arm] = {
            "first_full_attn_layer_id": first_layer_id,
            "first_full_attn_layer_kl": first_kl,
            "median_layer_kl": med_kl,
            "ratio_first_to_median": ratio,
            "triggered": triggered,
        }

    m5_primary = m5_by_arm["plain_q4_0"]
    implement_static_mean_subtraction = bool(
        mean_energy_dist["mean"] > MEAN_ENERGY_SHARE_THRESHOLD
        or static_kl_reduction >= STATIC_MEAN_KL_REDUCTION_THRESHOLD
    )
    keep_selective_rotation = bool(rot_kl_reduction >= ROT_KL_REDUCTION_THRESHOLD)
    m5_triggered = bool(m5_primary["triggered"])

    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_mode": source_mode,
        "quant_formula": "ggml_quantize_q4_0_ref (d=max_signed/-8.0, fp16 scale, 32-elem blocks, codes -8..7)",
        "layer_ids": layer_ids,
        "n_layers": len(layer_ids),
        "first_full_attn_layer_id": first_layer_id,
        "thresholds": {
            "mean_energy_share_gt": MEAN_ENERGY_SHARE_THRESHOLD,
            "static_mean_kl_reduction_ge": STATIC_MEAN_KL_REDUCTION_THRESHOLD,
            "rot_kl_reduction_ge": ROT_KL_REDUCTION_THRESHOLD,
            "m5_first_layer_to_median_ge": M5_FIRST_LAYER_RATIO_THRESHOLD,
        },
        "mean_energy_share_distribution": mean_energy_dist,
        "aggregate_arms": arm_aggregates,
        "static_mean_removal_leakage_comparison": {
            "held_out_mean_kl": arm_aggregates["static_mean_removal_q4_0"]["mean_kl"],
            "held_out_kl_reduction_vs_plain": static_kl_reduction,
            "in_sample_mean_kl": ins_mean_kl,
            "in_sample_kl_reduction_vs_plain": static_insample_reduction,
        },
        "m5_monitor": {
            "primary_arm": "plain_q4_0",
            **m5_primary,
            "by_arm": m5_by_arm,
        },
        "verdicts": {
            "implement_static_mean_subtraction": implement_static_mean_subtraction,
            "keep_selective_rotation": keep_selective_rotation,
            "m5_first_full_attn_layer_override_triggered": m5_triggered,
        },
        "per_layer": per_layer,
    }


def generate_synthetic_kq_dataset(
    *,
    seed: int = 20261201,
    layer_ids: tuple[int, ...] = (3, 7, 11, 15),
    n_prompts: int = 16,
    seq_len: int = 48,
    n_head_q: int = 8,
    n_head_kv: int = 2,
    head_dim: int = 128,
    mean_offset_std: float = 1.6,
    layer3_outlier_scale: float = 3.0,
    token_noise_std: float = 0.85,
) -> dict[int, list[PromptKQ]]:
    """Generate deterministic synthetic post-RoPE ``(Q, K)`` tensors for validation and smoke runs."""
    rng = np.random.default_rng(seed)
    by_layer: dict[int, list[PromptKQ]] = {}
    first_layer = min(layer_ids)

    for layer_id in layer_ids:
        # Static per-channel DC offset per KV head (plants >40% mean energy when mean_offset_std >= 1.2)
        mu = rng.normal(0.0, mean_offset_std, size=(n_head_kv, head_dim)).astype(np.float32)
        if layer_id == first_layer and layer3_outlier_scale > 1.0:
            # Plant large per-channel outliers on first full-attention layer to trigger M5
            mu[:, :4] *= layer3_outlier_scale

        prompts: list[PromptKQ] = []
        for p_id in range(n_prompts):
            q = rng.normal(0.0, 0.9, size=(seq_len, n_head_q, head_dim)).astype(np.float32)
            k_var = rng.normal(0.0, token_noise_std, size=(seq_len, n_head_kv, head_dim)).astype(
                np.float32
            )
            if layer_id == first_layer and layer3_outlier_scale > 1.0:
                # Sharper query concentration & stronger key variance on layer 3
                q[:, :, :4] *= 1.5
                k_var[:, :, :4] *= layer3_outlier_scale
            k = (mu[None, :, :] + k_var).astype(np.float32)
            prompts.append(PromptKQ(layer_id=layer_id, prompt_id=p_id, q=q, k=k))
        by_layer[layer_id] = prompts

    return by_layer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline NumPy Q4_0 Attention-KL Simulator & M5 Monitor (KVQ-KMEAN-SIM-1)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dump-dir",
        type=Path,
        help="Directory containing dumped post-RoPE Q/K tensors (.npy/.npz or .f32+.json).",
    )
    src.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run deterministic synthetic validation mode with planted mean energy and layer-3 outlier.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (also prints JSON to stdout if omitted or with --print).",
    )
    parser.add_argument(
        "--rot-block-size",
        type=int,
        default=None,
        help="Optional Hadamard block size override (default: largest power-of-2 dividing head_dim).",
    )
    parser.add_argument(
        "--first-full-attn-layer",
        type=int,
        default=None,
        help="Optional explicit layer ID for Monitor M5 (default: min discovered layer ID).",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=1,
        help="Minimum sequence length T per prompt pair to include (use e.g. 32 to skip 1-4 token decode stubs).",
    )
    parser.add_argument(
        "--verify-fwht-orthogonality",
        action="store_true",
        help="Run built-in FWHT orthogonality check and include max error in output.",
    )
    return parser.parse_args(argv)


def verify_fwht_orthogonality(head_dim: int = 128, seed: int = 20261201) -> dict[str, float]:
    """Verify ``Q R^T (K R^T)^T == Q K^T`` and ``H_b @ H_b^T == I``."""
    rng = np.random.default_rng(seed)
    blk = default_rot_block_size(head_dim)
    q = rng.normal(size=(16, head_dim))
    k = rng.normal(size=(16, head_dim))
    q_rot = fwht_blocks(q, block_size=blk)
    k_rot = fwht_blocks(k, block_size=blk)
    dot_err = float(np.max(np.abs((q @ k.T) - (q_rot @ k_rot.T))))
    h = hadamard_matrix(min(blk, 128))
    eye_err = float(np.max(np.abs((h @ h.T) - np.eye(h.shape[0]))))
    return {"max_dot_product_error": dot_err, "max_hadamard_orthogonality_error": eye_err}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        by_layer = generate_synthetic_kq_dataset()
        source_mode = "synthetic_smoke"
    else:
        by_layer = discover_and_load_dump(args.dump_dir, min_tokens=max(1, int(args.min_tokens)))
        source_mode = "dump_dir"

    result = evaluate_simulation(
        by_layer,
        source_mode=source_mode,
        rot_block_size=args.rot_block_size,
        first_full_attn_layer=args.first_full_attn_layer,
    )
    if args.verify_fwht_orthogonality or args.synthetic_smoke:
        sample_head_dim = next(iter(by_layer.values()))[0].q.shape[2]
        result["fwht_orthogonality_check"] = verify_fwht_orthogonality(head_dim=sample_head_dim)

    raw_json = serialize_clean_json(result, decimals=6)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(raw_json, encoding="utf-8")
    else:
        sys.stdout.write(raw_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
