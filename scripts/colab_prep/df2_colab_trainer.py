#!/usr/bin/env python3
"""Shipped DFlash2 trainer adapter + capture utilities for the Colab packages (BLOCK16 sweep, selector fit, FT1).

Wraps scripts/speculative/dflash2_ft/{df2_model,train_df2,df2_dump_format,model_profile,gguf_to_hf,
verify_drafter_gguf}.py behind the colab_common.run_session adapter contract:

  train_step()  -> {"epoch", "loss", "val_kl", "B", "accept_len_proxy"}   (one optimizer boundary)
  state_blobs() -> bytes for model / optimizer / scheduler / scaler / data_cursor  (cc.STATE_KEYS minus "rng")
  load_blobs()  -> exact restore (weights, optimizer, scheduler, scaler, data order/cursor, data + curriculum RNG)
  evaluate()    -> the metrics dict colab_df2_block16_sweep.decide() gates on
  export_gguf() -> HF dir (train_df2.save_hf) + self-contained GGUF v3 (explicit dflash.block_size, 81 tensors)

Top level is stdlib-only on purpose: validate_colab_package.py and the stdlib tests import the Colab scripts
without torch, and those scripts import this module lazily. torch / numpy / gguf / transformers are imported
inside functions.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

DATA_MANIFEST_FORMAT = "df2-data-manifest-v1"
PROFILE_FOR_TARGET = {"qwen4-35b-a3b": "qwen4_35b_a3b", "qwen3.8-27b": "qwen38_27b",
                      "qwen3.8-flash-next": "qwen38_flash_next", "qwen4-27b": "qwen4_27b"}
DEFAULT_CURRICULUM = ({"until_frac": 0.15, "sizes": [8, 16], "probs": [0.5, 0.5]},
                      {"until_frac": 1.0, "sizes": [8, 16], "probs": [0.2, 0.8]})
TRAIN_DEFAULTS = {   # train_block16.yaml, adapted for fp32 master weights + bf16 autocast on Colab
    "lr": 3.0e-5, "warmup_steps": 200, "cosine": True, "betas": [0.9, 0.95], "weight_decay": 0.01,
    "grad_clip": 1.0, "anchors_per_record": 64, "max_rows": 4096, "grad_accum": 4, "loss_gamma": 7.0,
    "gamma_scales_with_block": True, "selector_weight": 0.1, "seed": 20261118, "val_fraction": 0.1,
    "val_every": 0, "eval_records": 32, "eval_anchors": 64, "speczip_direct": False,
}
HC_MIX_ATTRS = ("hc_attn_mix", "attn_mix", "attn_hc_mix", "hc_attn_pre", "attn_hc_pre")
LAYER_PATHS = ("model.layers", "model.language_model.layers", "language_model.model.layers",
               "model.model.layers", "transformer.h", "layers")
NORM_PATHS = ("model.norm", "model.language_model.norm", "language_model.model.norm", "model.model.norm",
              "model.hyper_connection_mixer", "model.language_model.hyper_connection_mixer",
              "language_model.model.hyper_connection_mixer", "hyper_connection_mixer",
              "transformer.ln_f", "norm")
# gguf-py GGUFValueType / GGMLQuantizationType codes (also used by the no-gguf fallback writer)
U32, I32, F32V, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
GGML_F32, GGML_Q8_0, GGML_BF16 = 0, 8, 30


# %% ------------------------------------------------------------------------------------------ paths / profiles
def df2_dir() -> Path:
    """Locate scripts/speculative/dflash2_ft (repo layout) or a copy uploaded next to colab_prep on Drive."""
    cands = [os.environ.get("DF2_FT_DIR"), HERE.parent / "speculative" / "dflash2_ft", HERE / "dflash2_ft",
             HERE.parent / "dflash2_ft"]
    for c in cands:
        if c and (Path(c) / "df2_model.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return Path(c)
    raise cc.GateError(f"dflash2_ft sources not found (set DF2_FT_DIR); looked in {[str(c) for c in cands if c]}")


def profile_name_for(target_id: str) -> str:
    low = target_id.lower()
    for key, name in PROFILE_FOR_TARGET.items():
        if key in low:
            return name
    raise cc.GateError(f"no model_profile.yaml entry for target {target_id!r}")


def load_profile(name: str, overrides: list[str] | None = None):
    root = df2_dir()
    from model_profile import load_model_profile
    return load_model_profile(str(root / "model_profile.yaml"), name, overrides=overrides)


def _attr_path(obj, path: str):
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _torch_blob(obj) -> bytes:
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _torch_unblob(data: bytes):
    import torch
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _rng_to_json(state) -> list:
    return [state[0], list(state[1]), state[2]]


def _rng_from_json(state) -> tuple:
    return (state[0], tuple(state[1]), state[2])


def _is_spec(spec) -> bool:
    return isinstance(spec, str) and ":" in spec and not os.path.exists(spec) and "/" not in spec.split(":")[0]


# %% ------------------------------------------------------------------------------------------ warm start / frozen
def _rewrite_block_size(src: Path, out_dir: Path, block_size: int) -> Path:
    cfg = json.loads((src / "config.json").read_text())
    if (int(cfg.get("dflash_config", {}).get("block_size", -1)) == block_size
            and int(cfg.get("block_size", -1)) == block_size):
        return src
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["block_size"] = block_size
    cfg.setdefault("dflash_config", {})["block_size"] = block_size
    cc.write_atomic(out_dir / "config.json", json.dumps(cfg, indent=1).encode())
    for f in src.iterdir():
        if f.name != "config.json" and f.suffix in (".safetensors", ".json") and not (out_dir / f.name).exists():
            (out_dir / f.name).symlink_to(f.resolve())
    return out_dir


def load_or_capture_warm_start(drafter_spec: str, out_dir, *, block_size: int = 16) -> Path:
    """HF drafter dir for warm-start: local HF dir, local DFlash2 GGUF (gguf_to_hf), or an HF Hub snapshot."""
    if not drafter_spec:
        raise cc.GateError("warm-start drafter spec is empty")
    out_dir = Path(out_dir)
    src = Path(drafter_spec)
    if src.is_dir() and (src / "config.json").exists():
        return _rewrite_block_size(src, out_dir, block_size)
    if src.is_file() and src.suffix == ".gguf":
        marker = out_dir / "warm_start.json"
        want = {"source": str(src.resolve()), "size": src.stat().st_size, "block_size": block_size}
        if not (marker.exists() and json.loads(marker.read_text()) == want and (out_dir / "model.safetensors").exists()):
            df2_dir()
            import gguf_to_hf
            if gguf_to_hf.main([str(src), str(out_dir), "--block-size", str(block_size)]) != 0:
                raise cc.GateError(f"gguf_to_hf failed on {src}")
            cc.write_atomic(marker, json.dumps(want).encode())
        return out_dir
    if src.exists():
        raise cc.GateError(f"unsupported warm-start source {src} (need an HF dir or a .gguf)")
    from huggingface_hub import snapshot_download   # HF Hub repo id, e.g. RadixArk/Qwen4-35B-A3B-Dflash2
    snap = Path(snapshot_download(repo_id=drafter_spec, local_dir=str(out_dir / "snapshot"),
                                  allow_patterns=["*.json", "*.safetensors", "*BF16*.gguf", "*bf16*.gguf"]))
    if (snap / "config.json").exists() and list(snap.glob("*.safetensors")):
        return _rewrite_block_size(snap, out_dir / "hf", block_size)
    ggufs = sorted(snap.rglob("*.gguf"))
    if ggufs:
        return load_or_capture_warm_start(str(ggufs[0]), out_dir / "hf", block_size=block_size)
    raise cc.GateError(f"{drafter_spec}: snapshot has neither config.json+safetensors nor a GGUF")


def _gguf_split_files(path: Path) -> list[Path]:
    import re
    m = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not m:
        return [path]
    return [path.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)]


def _hf_partial_embeddings(spec: str):
    """token embedding + lm_head only, from a local HF dir or the Hub (downloads only the shards holding them)."""
    from safetensors import safe_open
    local = Path(spec)
    if local.is_dir():
        fetch = lambda name: str(local / name)  # noqa: E731
    else:
        from huggingface_hub import hf_hub_download
        fetch = lambda name: hf_hub_download(spec, name)  # noqa: E731
    try:
        weight_map = json.loads(Path(fetch("model.safetensors.index.json")).read_text())["weight_map"]
    except Exception:  # noqa: BLE001 -- single-file checkpoint
        weight_map = None
    if weight_map is None:
        with safe_open(fetch("model.safetensors"), "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    cfg = json.loads(Path(fetch("config.json")).read_text())
    emb = sorted((k for k in weight_map if k.endswith("embed_tokens.weight")), key=len)
    head = sorted((k for k in weight_map if k.endswith("lm_head.weight")), key=len)
    if not emb:
        raise cc.GateError(f"{spec}: no embed_tokens.weight in the checkpoint")
    tied = not head and (cfg.get("tie_word_embeddings") or cfg.get("text_config", {}).get("tie_word_embeddings"))
    if not head and not tied:
        raise cc.GateError(f"{spec}: no lm_head.weight and embeddings are not tied")
    out = []
    for key in (emb[0], (emb if tied else head)[0]):
        with safe_open(fetch(weight_map[key]), "pt") as f:
            out.append(f.get_tensor(key))
    return out[0], out[1]


def load_frozen_embeddings(source, vocab_size: int, hidden_size: int):
    """Frozen target token_embd / lm_head [V, H]: 'synthetic[:seed]', target GGUF (split ok), a loaded torch
    target module, {'tok_embd','lm_head'} dict, or an HF dir / Hub repo (partial safetensors read)."""
    import torch
    if _is_spec(source):                       # module:factory target (same spec as --target-model)
        source = load_target_model(source, "cpu")[0]
    if isinstance(source, dict):
        e, o = source["tok_embd"], source["lm_head"]
    elif hasattr(source, "get_input_embeddings"):
        e = source.get_input_embeddings().weight
        out_emb = source.get_output_embeddings() if hasattr(source, "get_output_embeddings") else None
        o = out_emb.weight if out_emb is not None else e
    elif isinstance(source, str) and source.startswith("synthetic"):
        seed = int(source.split(":", 1)[1]) if ":" in source else 0
        g = torch.Generator().manual_seed(seed)
        e = torch.randn(vocab_size, hidden_size, generator=g) * 0.02
        o = torch.randn(vocab_size, hidden_size, generator=g) * 0.02
    elif isinstance(source, str) and source.endswith(".gguf"):
        import gguf
        df2_dir()
        from gguf_to_hf import tensor_f32
        by = {}
        for p in _gguf_split_files(Path(source)):
            for t in gguf.GGUFReader(str(p)).tensors:
                by[t.name] = t
        e = torch.from_numpy(tensor_f32(by["token_embd.weight"]).copy())
        o = torch.from_numpy(tensor_f32(by.get("output.weight", by["token_embd.weight"])).copy())
    elif isinstance(source, str):
        e, o = _hf_partial_embeddings(source)
    else:
        raise cc.GateError(f"unsupported frozen embedding source {type(source).__name__}")
    e, o = e.detach().float().cpu(), o.detach().float().cpu()
    if tuple(e.shape) != (vocab_size, hidden_size) or tuple(o.shape) != (vocab_size, hidden_size):
        raise cc.GateError(f"frozen embeddings {tuple(e.shape)}/{tuple(o.shape)} != ({vocab_size}, {hidden_size})")
    return e, o


def _normalize_state_dict(sd: dict, model_keys: set) -> dict:
    out = {}
    for k, v in sd.items():
        if k in model_keys:
            out[k] = v
        elif "model." + k in model_keys:
            out["model." + k] = v
        elif k.startswith("model.") and k[6:] in model_keys:
            out[k[6:]] = v
        else:
            out[k] = v
    return out


def build_drafter(df2_config, init_dir, tok_embd, lm_head, *, random_init_seed: int = 0):
    """DF2Drafter from an HF dir (strict load of every tensor) or a deterministic random init."""
    import torch
    df2_dir()
    from df2_model import DF2Drafter
    model = DF2Drafter(df2_config, tok_embd, lm_head)
    if init_dir is not None:
        from safetensors.torch import load_file
        files = sorted(Path(init_dir).glob("*.safetensors"))
        if not files:
            raise cc.GateError(f"{init_dir}: no safetensors")
        sd = {}
        for f in files:
            sd.update(load_file(str(f)))
        keys = set(model.state_dict())
        sd = _normalize_state_dict(sd, keys)
        missing, unexpected = sorted(keys - set(sd)), sorted(set(sd) - keys)
        if missing or unexpected:
            raise cc.GateError(f"warm-start mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
        bad = [k for k, v in model.state_dict().items() if tuple(sd[k].shape) != tuple(v.shape)]
        if bad:
            raise cc.GateError(f"warm-start shape mismatch: {bad[:8]}")
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    else:
        g = torch.Generator().manual_seed(int(random_init_seed))
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.dim() >= 2 and "base_kernel" not in n:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
                elif "base_kernel" in n:
                    p.zero_()
                    p.view(2, -1, p.shape[-1])[:, 0] = 1.0     # identity tap 0 (train_df2.build_model)
    return model


def config_for(profile, init_dir=None, synthetic_config: dict | None = None, block_size: int = 16):
    """DF2Config: synthetic override (CPU tests) > profile geometry, cross-checked against the init config.json."""
    df2_dir()
    from df2_model import DF2Config
    if synthetic_config:
        c = DF2Config(**synthetic_config)
    else:
        c = profile.to_df2_config()
        if init_dir is not None and (Path(init_dir) / "config.json").exists():
            hf = json.loads((Path(init_dir) / "config.json").read_text())
            d = hf.get("dflash_config", {})
            seen = {"hidden_size": hf.get("hidden_size"), "num_hidden_layers": hf.get("num_hidden_layers"),
                    "num_attention_heads": hf.get("num_attention_heads"),
                    "num_key_value_heads": hf.get("num_key_value_heads"), "vocab_size": hf.get("vocab_size"),
                    "target_layer_ids": d.get("target_layer_ids"), "selector_rank": d.get("selector_rank"),
                    "selector_top_k": d.get("selector_top_k"), "mask_token_id": d.get("mask_token_id")}
            bad = {k: (v, getattr(c, k)) for k, v in seen.items() if v is not None and v != getattr(c, k)}
            if bad:
                raise cc.GateError(f"init config.json disagrees with profile {profile.profile_id}: {bad}")
    c.block_size = int(block_size)
    return c


def build_draftport_config(base, *, target_hidden_size: int, donor_model: str = "", target_model: str = "",
                           fc_bias: bool = True):
    """Experimental DraftPort geometry: donor-width drafter fed by target-width taps, affine fc (with bias).
    `base` is a native DF2Config (donor geometry); native profile checks in config_for stay untouched."""
    import dataclasses
    if int(target_hidden_size) <= 0:
        raise cc.GateError(f"target_hidden_size must be positive, got {target_hidden_size}")
    return dataclasses.replace(base, target_hidden_size=int(target_hidden_size), fc_bias=bool(fc_bias),
                               draftport_donor_model=str(donor_model), draftport_target_model=str(target_model))


def build_draftport_drafter(base_config, tok_embd, lm_head, *, target_hidden_size: int, donor_model: str = "",
                            target_model: str = "", random_init_seed: int = 0):
    """Random-init DraftPort drafter (fc [donor_hidden, n_taps*target_hidden] + fc.bias [donor_hidden])."""
    c = build_draftport_config(base_config, target_hidden_size=target_hidden_size, donor_model=donor_model,
                               target_model=target_model)
    return build_drafter(c, None, tok_embd, lm_head, random_init_seed=random_init_seed)


# %% ------------------------------------------------------------------------------------------ DraftPort fit
def proportional_layer_map(source_layers, source_num_layers: int, target_num_layers: int) -> list[int]:
    """Map source tap layers proportionally onto a target of different depth; clamped, strictly monotone when
    the target is deep enough (collisions are pushed forward, then back, inside [0, target_num_layers-1])."""
    if source_num_layers <= 0 or target_num_layers <= 0:
        raise ValueError("layer counts must be positive")
    hi = target_num_layers - 1
    out: list[int] = []
    for lyr in source_layers:
        m = int(round(float(lyr) * target_num_layers / source_num_layers))
        m = min(max(m, 0), hi)
        if out and m <= out[-1]:
            m = min(out[-1] + 1, hi)
        out.append(m)
    for i in range(len(out) - 2, -1, -1):      # tail clamp collisions: push earlier layers back
        if out[i] >= out[i + 1]:
            out[i] = max(out[i + 1] - 1, 0)
    return out


class DraftPortRidgeAccumulator:
    """Streaming float64 sufficient statistics for the centered affine ridge fit (intake-4508 Eq. 6-8):
    (C_xx + alpha*n*I) W = C_xy via Cholesky; b = mean_y - mean_x @ W. Never forms an inverse."""

    def __init__(self, in_dim: int, out_dim: int):
        import numpy as np
        self.in_dim, self.out_dim, self.n = int(in_dim), int(out_dim), 0
        self.sum_x = np.zeros(in_dim)
        self.sum_y = np.zeros(out_dim)
        self.xtx = np.zeros((in_dim, in_dim))
        self.xty = np.zeros((in_dim, out_dim))
        self.yty_trace = 0.0

    def update(self, X, Y) -> None:
        import numpy as np
        X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
        if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[1] != self.in_dim \
                or Y.shape[1] != self.out_dim:
            raise ValueError(f"bad shapes X{X.shape} Y{Y.shape} for ({self.in_dim},{self.out_dim})")
        self.n += X.shape[0]
        self.sum_x += X.sum(0)
        self.sum_y += Y.sum(0)
        self.xtx += X.T @ X
        self.xty += X.T @ Y
        self.yty_trace += float((Y * Y).sum())

    def _centered(self):
        n = self.n
        mx, my = self.sum_x / n, self.sum_y / n
        return mx, my, self.xtx - n * np_outer(mx, mx), self.xty - n * np_outer(mx, my)

    def solve(self, alpha: float) -> dict:
        import numpy as np
        if self.n < 1:
            raise ValueError("no samples accumulated")
        n = self.n
        mx, my, cxx, cxy = self._centered()
        A = cxx + float(alpha) * n * np.eye(self.in_dim)
        Lc = np.linalg.cholesky(A)
        W = _chol_solve(Lc, cxy)                        # [in, out]
        b = my - mx @ W
        # linear-system Cholesky residual + fit residual on accumulated data from sufficient statistics
        cxy_norm = float(np.linalg.norm(cxy))
        sys_res = float(np.linalg.norm(A @ W - cxy) / cxy_norm) if cxy_norm > 0 else 0.0
        syy = self.yty_trace - n * float(my @ my)       # centered total sum of squares
        sse = syy - 2.0 * float((W * cxy).sum()) + float(((W.T @ cxx) * W.T).sum())
        sse = max(sse, 0.0)
        return {"weight": W.T.copy(), "bias": b, "alpha": float(alpha),
                "residual_rel": float(np.sqrt(sse / syy)) if syy > 0 else 0.0,
                "system_residual_rel": sys_res,
                "bias_l2": float(np.linalg.norm(b)), "n_tokens": n, "in_dim": self.in_dim, "out_dim": self.out_dim}


def np_outer(a, b):
    import numpy as np
    return np.outer(a, b)


def _chol_solve(Lc, B):
    """Solve (L L^T) X = B by two triangular solves (no inverse)."""
    import numpy as np
    try:
        from scipy.linalg import solve_triangular
        Y = solve_triangular(Lc, B, lower=True)
        return solve_triangular(Lc.T, Y, lower=False)
    except ImportError:
        n = Lc.shape[0]
        Y = np.zeros_like(B)
        for i in range(n):
            Y[i] = (B[i] - Lc[i, :i] @ Y[:i]) / Lc[i, i]
        Xo = np.zeros_like(B)
        for i in range(n - 1, -1, -1):
            Xo[i] = (Y[i] - Lc[i + 1:, i] @ Xo[i + 1:]) / Lc[i, i]
        return Xo


def select_draftport_ridge_alpha(acc_train, X_val, Y_val,
                                 alphas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)) -> dict:
    """Held-out alpha sweep: val_mse / val_r2 / val_cos_mean per alpha; best = lowest val_mse."""
    import numpy as np
    Xv, Yv = np.asarray(X_val, dtype=np.float64), np.asarray(Y_val, dtype=np.float64)
    sweep, best = [], None
    for a in alphas:
        fit = acc_train.solve(a)
        P = Xv @ fit["weight"].T + fit["bias"]
        err = P - Yv
        mse = float((err ** 2).mean())
        sst = float(((Yv - Yv.mean(0)) ** 2).sum())
        r2 = 1.0 - float((err ** 2).sum()) / sst if sst > 0 else 0.0
        den = np.linalg.norm(P, axis=1) * np.linalg.norm(Yv, axis=1)
        cos = float(np.mean(np.where(den > 0, (P * Yv).sum(1) / np.where(den > 0, den, 1.0), 0.0)))
        row = {"alpha": float(a), "val_mse": mse, "val_r2": r2, "val_cos_mean": cos}
        sweep.append(row)
        if best is None or mse < best[0]["val_mse"]:
            best = (row, fit)
    return {"best_alpha": best[0]["alpha"], "best": best[0], "sweep": sweep,
            "weight": best[1]["weight"], "bias": best[1]["bias"], "fit": best[1]}


def validate_target_regenerated_calibration(rows, target_model_id: str, require_disjoint_splits: bool = True) -> dict:
    """SpecForge hygiene (intake-4545): every row regenerated by the target; fit/val/eval prompt ids disjoint."""
    splits: dict[str, set] = {}
    temps: dict = {}
    for i, r in enumerate(rows):
        if r.get("regenerated_by") != target_model_id:
            raise ValueError(f"row {i} ({r.get('prompt_id')!r}): off-policy regenerated_by="
                             f"{r.get('regenerated_by')!r} != {target_model_id!r}")
        if r.get("temperature") is None:
            raise ValueError(f"row {i} ({r.get('prompt_id')!r}): missing temperature provenance")
        splits.setdefault(str(r.get("split", "fit")), set()).add(r.get("prompt_id"))
        temps[r["temperature"]] = temps.get(r["temperature"], 0) + 1
    if require_disjoint_splits:
        names = sorted(splits)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ov = splits[a] & splits[b]
                if ov:
                    raise ValueError(f"prompt-id overlap between splits {a}/{b}: {sorted(ov, key=str)[:5]}")
    return {"n_rows": len(rows), "target_model_id": target_model_id, "temperatures": dict(temps),
            "splits": {k: len(v) for k, v in splits.items()}, "disjoint": True}


# %% ------------------------------------------------------------------------------------------ data
def read_data_manifest(path) -> dict:
    """data_manifest.json -> {"train": [shard dirs], "val": [shard dirs], ...}; a bare shard root also works."""
    p = Path(path)
    if p.is_dir():
        shards = sorted(str(d) for d in p.glob("shard-*") if d.is_dir())
        return {"format": DATA_MANIFEST_FORMAT, "train": shards, "val": []}
    m = json.loads(p.read_text())
    if m.get("format") != DATA_MANIFEST_FORMAT:
        raise cc.GateError(f"{p}: format {m.get('format')!r} != {DATA_MANIFEST_FORMAT!r}")
    base = p.parent
    m["train"] = [str((base / s).resolve()) for s in m.get("shards", [])]
    m["val"] = [str((base / s).resolve()) for s in m.get("val_shards", [])]
    return m


class _Records:
    """Opened shards; (shard, record) addressing; df2-feat-v1 and df2-speczip-v1."""

    def __init__(self, train_dirs: list[str], val_dirs: list[str], val_fraction: float):
        df2_dir()
        from df2_dump_format import Shard, check
        if not train_dirs:
            raise cc.GateError("data manifest lists no training shards")
        for d in train_dirs + val_dirs:
            errs = check(d)
            if errs:
                raise cc.GateError(f"shard {d} fails df2_dump_format.check: {errs[:4]}")
        self.shards = [Shard(d) for d in train_dirs + val_dirs]
        n_train = len(train_dirs)
        train = [(si, ri) for si in range(n_train) for ri in range(len(self.shards[si].records))]
        val = [(si, ri) for si in range(n_train, len(self.shards)) for ri in range(len(self.shards[si].records))]
        if not val and len(train) >= 2:
            k = max(1, int(round(len(train) * val_fraction)))
            train, val = train[:-k], train[-k:]
        self.train, self.val = train, val or train[-1:]
        self.taps = self.shards[0].taps
        self.n_embd = self.shards[0].n_embd

    def get(self, si: int, ri: int, speczip_direct: bool = False) -> dict:
        sh = self.shards[si]
        if speczip_direct and sh.is_speczip:
            r = sh.record_speczip(ri)
            r["codec"] = sh.codec
            return r
        return sh.record(ri)


# %% ------------------------------------------------------------------------------------------ trainer adapter
class DF2ColabTrainer:
    """colab_common.run_session adapter around DF2Drafter.loss with exact, serializable resume state."""

    def __init__(self, manifest: dict, *, phase: int = 1, profile_name: str | None = None,
                 profile_overrides: list[str] | None = None, init_dir=None, data_manifest=None,
                 frozen=None, synthetic_config: dict | None = None, device: str | None = None,
                 total_steps: int | None = None, block_size: int = 16, curriculum=DEFAULT_CURRICULUM,
                 objective: str | None = None, loss_weighting: str | None = None, train: dict | None = None,
                 resume_smoke_steps: int = 20, drive_root=None, random_init_seed: int = 0,
                 deterministic: bool = True, amp: str = "bf16", tokenizer_from=None, reference_gguf=None,
                 eval_e0: bool = True):
        import torch
        self.manifest = manifest
        self.phase = int(phase)
        target_id = manifest.get("target", {}).get("model_id", "Qwen/Qwen4-35B-A3B")
        self.profile_name = profile_name or manifest.get("target", {}).get("profile") or profile_name_for(target_id)
        if "27b" in target_id.lower() and self.profile_name == "qwen4_35b_a3b":
            self.profile_name = profile_name_for(target_id)
        self.profile = load_profile(self.profile_name, profile_overrides)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp) if self.device.type == "cuda" else None
        self.tr = dict(TRAIN_DEFAULTS) | dict(train or {})
        self.tr.setdefault("objective", objective or self.profile.dpace.get("objective", "ce"))
        if objective:
            self.tr["objective"] = objective
        self.tr.setdefault("loss_weighting", loss_weighting or self.profile.dpace.get("loss_weighting", "fixed"))
        if loss_weighting:
            self.tr["loss_weighting"] = loss_weighting
        for k in ("dpace_alpha", "dpace_norm", "selector_weighting"):
            self.tr.setdefault(k, self.profile.dpace.get(k, {"dpace_alpha": 0.5, "dpace_norm": "valid_tokens",
                                                               "selector_weighting": "fixed"}[k]))
        ph = manifest.get(f"phase{self.phase}", {})
        self.total_steps = int(total_steps or ph.get("steps") or ph.get("total_steps") or 1000)
        self.full_steps = int(manifest.get("phase2", {}).get("total_steps", self.total_steps))
        self.tr["warmup_steps"] = min(int(self.tr["warmup_steps"]), max(1, self.total_steps // 20))
        self.block_size, self.curriculum = int(block_size), [dict(s) for s in (curriculum or ())]
        self.resume_smoke_steps = int(resume_smoke_steps)
        self.drive_root = Path(drive_root) if drive_root else None
        self.tokenizer_from, self.reference_gguf, self.eval_e0 = tokenizer_from, reference_gguf, eval_e0
        self.synthetic = bool(synthetic_config or profile_overrides)

        # warm start: explicit dir/GGUF/hub id, 'synthetic' (random init), default = manifest drafter on the Hub
        spec = init_dir if init_dir is not None else manifest.get("target", {}).get("drafter")
        if spec in (None, "", "synthetic", "random"):
            self.init_dir = None
        else:
            cache = (self.drive_root or Path(tempfile.gettempdir())) / "init-hf"
            self.init_dir = load_or_capture_warm_start(str(spec), cache, block_size=self.block_size)
        self.config = config_for(self.profile, self.init_dir, synthetic_config, self.block_size)
        if data_manifest is None:
            raise cc.GateError("DF2ColabTrainer needs data_manifest (or capture_target_features_to_shard first)")
        dm = read_data_manifest(data_manifest)
        self.data = _Records(dm["train"], dm["val"], float(self.tr["val_fraction"]))
        want_taps = [t + 1 for t in self.config.target_layer_ids]
        if self.data.taps != want_taps or self.data.n_embd != self.config.target_hidden_size:
            raise cc.GateError(f"shard taps/n_embd {self.data.taps}/{self.data.n_embd} != drafter "
                               f"{want_taps}/{self.config.target_hidden_size}")
        if frozen is None:
            tg = self.profile.target.get("target_gguf")
            frozen = tg if tg and Path(tg).exists() else manifest.get("target", {}).get("model_id")
        fdtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        emb, out = load_frozen_embeddings(frozen, self.config.vocab_size, self.config.hidden_size)
        self.tok_embd, self.lm_head = emb.to(self.device, fdtype), out.to(self.device, fdtype)
        self.random_init_seed = int(random_init_seed)
        self._init_sd = None
        self._build_training_state()

    # ---- state construction ------------------------------------------------------------------------
    def _build_training_state(self):
        import torch
        if self._init_sd is None:
            m = build_drafter(self.config, self.init_dir, self.tok_embd, self.lm_head,
                              random_init_seed=self.random_init_seed)
            self._init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            self.model = m.to(self.device)
        else:
            from df2_model import DF2Drafter
            self.model = DF2Drafter(copy.deepcopy(self.config), self.tok_embd, self.lm_head)
            self.model.load_state_dict(self._init_sd, strict=True)
            self.model.to(self.device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        tr = self.tr
        self.opt = torch.optim.AdamW(self.params, lr=float(tr["lr"]), betas=tuple(tr["betas"]),
                                     weight_decay=float(tr["weight_decay"]))
        total, warm, cosine = self.total_steps, int(tr["warmup_steps"]), bool(tr["cosine"])

        def lr_lambda(s):
            ramp = min(1.0, (s + 1) / max(1, warm))
            return ramp * (0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))) if cosine else 1.0)

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype is torch.float16)
        seed = int(tr["seed"])
        self.data_rng, self.curriculum_rng = random.Random(seed), random.Random(seed + 1)
        self.step = self.epoch = self.cursor_idx = 0
        self.record_order = [list(x) for x in self.data.train]
        self.data_rng.shuffle(self.record_order)
        self.running = {"losses": [], "finite": True, "step_s": [], "peak_vram_frac": 0.0, "e0": None,
                        "last_val": None}
        self._loss_log = []

    def _spawn(self) -> "DF2ColabTrainer":
        """Fresh trainer sharing data/frozen tensors/init weights (used by the in-run resume smoke)."""
        t = copy.copy(self)
        t._build_training_state()
        return t

    # ---- data ---------------------------------------------------------------------------------------
    def _next_record(self):
        import numpy as np
        import torch
        tries = 0
        while True:
            if self.cursor_idx >= len(self.record_order):
                self.epoch += 1
                self.cursor_idx = 0
                self.data_rng.shuffle(self.record_order)
            si, ri = self.record_order[self.cursor_idx]
            self.cursor_idx += 1
            r = self.data.get(si, ri, bool(self.tr["speczip_direct"]))
            n = len(r["tokens"])
            s0 = max(0, n - int(self.tr["max_rows"]))
            ls = max(r["loss_start"] - s0, 0)
            cand = list(range(max(ls, 1), n - s0 - 1))
            tries += 1
            if not cand:
                if tries > 2 * len(self.record_order) + 2:
                    raise cc.GateError("no record has a trainable completion region")
                continue
            anchors = sorted(self.data_rng.sample(cand, min(int(self.tr["anchors_per_record"]), len(cand))))
            out = {"tokens": torch.from_numpy(np.asarray(r["tokens"][s0:]).astype(np.int64)),
                   "anchors": torch.tensor(anchors, dtype=torch.long),
                   "final": torch.from_numpy(np.ascontiguousarray(r["final"][s0:])) if "final" in r else None}
            if "encoded" in r:
                out["speczip"] = {"codec": r["codec"], "encoded": r["encoded"].slice_rows(s0, n)}
                out["feats"] = None
            else:
                out["feats"] = torch.from_numpy(np.ascontiguousarray(r["feats"][s0:]))
            return out

    def _block_for_step(self) -> int:
        frac = self.step / max(1, self.total_steps)
        for stage in self.curriculum:
            if frac < float(stage["until_frac"]):
                return int(self.curriculum_rng.choices(stage["sizes"], weights=stage["probs"], k=1)[0])
        return self.block_size

    def _loss(self, rec, B: int):
        import torch
        tr, dev = self.tr, self.device
        gamma = float(tr["loss_gamma"]) * (B / self.block_size if tr["gamma_scales_with_block"] else 1.0)
        sz = None
        if rec.get("speczip") is not None:
            codec = rec["speczip"]["codec"]
            y_hat, esc_idx, esc_f = codec.unpack_coeffs_torch(rec["speczip"]["encoded"], device=dev,
                                                              dtype=torch.float32)
            sz = {"codec": codec, "y_hat": y_hat, "esc_indices": esc_idx, "esc_feats": esc_f}
        ctx = (torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None
               else torch.autocast("cpu", enabled=False))
        with ctx:
            return self.model.loss(
                None if rec["feats"] is None else rec["feats"].to(dev, torch.float32), rec["tokens"].to(dev),
                rec["anchors"].to(dev), B, gamma=gamma,
                final=None if rec["final"] is None else rec["final"].to(dev, torch.float32),
                objective=tr["objective"], selector_weight=float(tr["selector_weight"]),
                loss_weighting=tr["loss_weighting"], dpace_alpha=float(tr["dpace_alpha"]),
                dpace_norm=tr["dpace_norm"], selector_weighting=tr["selector_weighting"], speczip_inputs=sz)

    # ---- adapter contract ---------------------------------------------------------------------------
    def train_step(self) -> dict:
        import torch
        if self.step == 0 and self.eval_e0 and self.running["e0"] is None:
            self.running["e0"] = self._acceptance(max_records=4)     # E0: untrained B16 extrapolation vs B8
        t0 = time.perf_counter()
        self.model.train()
        B = self._block_for_step()
        accum = int(self.tr["grad_accum"])
        self.opt.zero_grad(set_to_none=True)
        total, alp = 0.0, 0.0
        for _ in range(accum):
            rec = self._next_record()
            loss, st = self._loss(rec, B)
            self.scaler.scale(loss / accum).backward()
            total += float(loss.detach()) / accum
            alp += st["accept_len_proxy"] / accum
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.params, float(self.tr["grad_clip"]))
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self.step += 1
        finite = math.isfinite(total) and math.isfinite(float(gn))
        self.running["finite"] = bool(self.running["finite"] and finite)
        self.running["losses"] = (self.running["losses"] + [total])[-64:]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.running["step_s"] = (self.running["step_s"] + [time.perf_counter() - t0])[-256:]
        self.running["peak_vram_frac"] = max(self.running["peak_vram_frac"], self._mem_frac())
        self._loss_log.append(total)
        val = None
        if int(self.tr["val_every"]) > 0 and self.step % int(self.tr["val_every"]) == 0:
            val = self.validation_loss()
            self.running["last_val"] = val
        return {"epoch": self.epoch, "loss": total, "val_kl": val, "B": B, "accept_len_proxy": alp}

    def _mem_frac(self) -> float:
        import torch
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            return float(torch.cuda.max_memory_reserved(self.device)) / total
        try:   # CPU (tests): host peak RSS / MemTotal
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            mem = next(int(ln.split()[1]) * 1024 for ln in Path("/proc/meminfo").read_text().splitlines()
                       if ln.startswith("MemTotal"))
            return rss / mem
        except (OSError, StopIteration, ImportError):
            return 0.0

    def state_blobs(self) -> dict:
        cursor = {"step": self.step, "epoch": self.epoch, "cursor_idx": self.cursor_idx,
                  "record_order": self.record_order, "data_rng": _rng_to_json(self.data_rng.getstate()),
                  "curriculum_rng": _rng_to_json(self.curriculum_rng.getstate()), "running": self.running,
                  "profile": self.profile_name, "block_size": self.block_size, "total_steps": self.total_steps}
        return {"model": _torch_blob(self.model.state_dict()), "optimizer": _torch_blob(self.opt.state_dict()),
                "scheduler": _torch_blob(self.sched.state_dict()), "scaler": _torch_blob(self.scaler.state_dict()),
                "data_cursor": json.dumps(cursor, sort_keys=True).encode()}

    def load_blobs(self, blobs: dict) -> None:
        cur = json.loads(blobs["data_cursor"])
        if (cur["profile"], cur["block_size"], cur["total_steps"]) != (self.profile_name, self.block_size,
                                                                        self.total_steps):
            raise cc.GateError("checkpoint profile/block_size/total_steps differ from this run")
        if sorted(map(tuple, cur["record_order"])) != sorted(map(tuple, self.data.train)):
            raise cc.GateError("checkpoint data order does not match these shards")
        self.model.load_state_dict(_torch_unblob(blobs["model"]), strict=True)
        self.opt.load_state_dict(_torch_unblob(blobs["optimizer"]))
        self.sched.load_state_dict(_torch_unblob(blobs["scheduler"]))
        self.scaler.load_state_dict(_torch_unblob(blobs["scaler"]))
        self.step, self.epoch, self.cursor_idx = cur["step"], cur["epoch"], cur["cursor_idx"]
        self.record_order = [list(x) for x in cur["record_order"]]
        self.data_rng.setstate(_rng_from_json(cur["data_rng"]))
        self.curriculum_rng.setstate(_rng_from_json(cur["curriculum_rng"]))
        self.running = cur["running"]

    # ---- evaluation ---------------------------------------------------------------------------------
    def _eval_records(self, max_records: int):
        import numpy as np
        import torch
        for si, ri in self.data.val[:max_records]:
            r = self.data.get(si, ri)
            toks = torch.from_numpy(np.asarray(r["tokens"]).astype(np.int64))
            feats = torch.from_numpy(np.ascontiguousarray(r["feats"]))
            final = torch.from_numpy(np.ascontiguousarray(r["final"])) if "final" in r else None
            yield toks, feats, final, int(r["loss_start"])

    @staticmethod
    def _even(cands: list[int], k: int) -> list[int]:
        if len(cands) <= k:
            return cands
        return sorted({cands[int(i * (len(cands) - 1) / max(1, k - 1))] for i in range(k)})

    def _acceptance(self, max_records: int | None = None) -> dict:
        """Greedy (selector-chain) drafts vs the recorded target continuation, B=16 vs B=8 on the same anchors."""
        import torch
        dev = self.device
        was_training = self.model.training
        self.model.eval()
        hits = {8: [0] * 15, 16: [0] * 15}
        acc = {8: [], 16: []}
        n_rounds = 0
        for toks, feats, _, ls in self._eval_records(max_records or int(self.tr["eval_records"])):
            n = len(toks)
            cands = list(range(max(ls - 1, 1), n - 15))     # full 16-block of ground truth for both arms
            anchors = self._even(cands, int(self.tr["eval_anchors"]))
            if not anchors:
                continue
            a = torch.tensor(anchors, dtype=torch.long, device=dev)
            for B in (8, 16):
                _, picks = self.model.greedy_draft(feats.to(dev, torch.float32), toks.to(dev), a, B)
                truth = toks.to(dev)[a[:, None] + torch.arange(1, B, device=dev)[None]]
                run = torch.cumprod((picks == truth).long(), 1)            # prefix-accepted indicator per slot
                for j in range(B - 1):
                    hits[B][j] += int(run[:, j].sum())
                acc[B] += run.sum(1).tolist()
            n_rounds += len(anchors)
        if was_training:
            self.model.train()
        if not n_rounds:
            return {"n_rounds": 0}
        slots8 = [hits[8][j] / n_rounds for j in range(7)]
        slots16 = [hits[16][j] / n_rounds for j in range(7)]
        apr8 = sum(x + 1 for x in acc[8]) / n_rounds     # tokens emitted per verify round (accepted + bonus)
        apr16 = sum(x + 1 for x in acc[16]) / n_rounds
        return {"n_rounds": n_rounds, "slots_1_7_acceptance_b8": slots8, "slots_1_7_acceptance_b16": slots16,
                "slots_1_7_acceptance_drop": max(a - b for a, b in zip(slots8, slots16)),
                "accepted_per_round_b8": apr8, "accepted_per_round_b16": apr16,
                "accepted_per_round_ratio_b16_over_b8": apr16 / apr8}

    def validation_loss(self, max_records: int | None = None) -> float | None:
        import torch
        was_training = self.model.training
        self.model.eval()
        losses = []
        with torch.no_grad():
            for toks, feats, final, ls in self._eval_records(max_records or int(self.tr["eval_records"])):
                cands = list(range(max(ls, 1), len(toks) - 1))
                anchors = self._even(cands, int(self.tr["eval_anchors"]))
                if not anchors:
                    continue
                rec = {"tokens": toks, "feats": feats, "final": final,
                       "anchors": torch.tensor(anchors, dtype=torch.long)}
                loss, _ = self._loss(rec, self.block_size)
                losses.append(float(loss))
        if was_training:
            self.model.train()
        return sum(losses) / len(losses) if losses else None

    def resume_smoke(self, steps: int | None = None) -> dict:
        """Manifest smoke: N-step run vs interrupt at N/2 + resume through cc.CheckpointStore/run_session;
        later losses and final weights must be bit-identical. Runs on spawned copies of the current state."""
        import torch
        steps = int(steps or self.resume_smoke_steps)
        if steps < 2:
            return {"pass": False, "reason": "resume smoke disabled"}
        snap, rng = self.state_blobs(), cc.capture_rng()

        def fresh():
            t = self._spawn()
            t.load_blobs(snap)
            t.eval_e0, t.tr = False, dict(t.tr, val_every=0)
            return t

        half = steps // 2
        with tempfile.TemporaryDirectory() as d:
            a = fresh()
            cc.run_session(a, cc.CheckpointStore(Path(d) / "a", {"smoke": "a"}), steps, 1e9)
            b = fresh()
            store = cc.CheckpointStore(Path(d) / "b", {"smoke": "b"})
            cc.run_session(b, store, half, 1e9)
            c = fresh()
            cc.run_session(c, store, steps, 1e9)
        cc.restore_rng(rng)
        sa, sc = a.model.state_dict(), c.model.state_dict()
        weights_equal = all(torch.equal(sa[k], sc[k]) for k in sa)
        losses_equal = a._loss_log[half:] == c._loss_log
        cursor_equal = (a.step, a.epoch, a.cursor_idx, a.record_order) == (c.step, c.epoch, c.cursor_idx,
                                                                          c.record_order)
        return {"pass": bool(weights_equal and losses_equal and cursor_equal), "steps": steps, "interrupt_at": half,
                "weights_equal": weights_equal, "losses_equal": losses_equal, "cursor_equal": cursor_equal,
                "losses_uninterrupted": a._loss_log[half:], "losses_resumed": c._loss_log}

    def evaluate(self) -> dict:
        """Phase-1 metrics for colab_df2_block16_sweep.decide(); anything missing makes the gate DROP."""
        val_loss = self.validation_loss()
        accept = self._acceptance()
        smoke = self.resume_smoke() if self.resume_smoke_steps >= 2 else {"pass": False, "reason": "disabled"}
        step_s = self.running["step_s"][1:] or self.running["step_s"]
        mean_s = sum(step_s) / len(step_s) if step_s else None
        finite = bool(self.running["finite"] and val_loss is not None and math.isfinite(val_loss)
                      and all(math.isfinite(x) for x in self.running["losses"]))
        out = {"finite_loss": finite, "resume_smoke_pass": smoke["pass"],
               "peak_vram_frac": max(self.running["peak_vram_frac"], self._mem_frac()),
               "projected_full_g4h": (mean_s * self.full_steps / 3600 * 1.05) if mean_s else None,
               "mean_step_s": mean_s, "val_loss": val_loss, "steps": self.step, "device": str(self.device),
               "profile": self.profile_name, "e0": self.running["e0"], "resume_smoke": smoke,
               "tap_source": self.profile.target.get("tap_source"),
               "warm_start": str(self.init_dir) if self.init_dir else "random"}
        out.update({k: v for k, v in accept.items()})
        return {k: v for k, v in out.items() if v is not None}

    # ---- export -------------------------------------------------------------------------------------
    def export_gguf(self, path, *, block_size: int | None = None, quant: str | None = None,
                    tokenizer_from=None, converter: str | None = None, reference=None) -> str:
        """HF checkpoint (train_df2.save_hf, dflash_config.block_size) + self-contained GGUF v3 (or run
        convert_hf_to_gguf.py when `converter` is given), then fail-closed verification."""
        df2_dir()
        import train_df2
        bs = int(block_size or self.block_size)
        path = Path(path)
        hf_dir = path.with_name(path.stem + "-hf")
        hf_dir.mkdir(parents=True, exist_ok=True)
        old = self.model.config.block_size
        self.model.config.block_size = bs
        try:
            init_cfg = Path(self.init_dir or hf_dir / "__none__") / "config.json"
            keep = init_cfg.exists() and "dflash_config" in json.loads(init_cfg.read_text())
            train_df2.save_hf(self.model, {"model": {"init_dir": str(init_cfg.parent if keep else hf_dir / "__none__")}},
                              str(hf_dir))
        finally:
            self.model.config.block_size = old
        hf_cfg = hf_dir / "config.json"
        if hf_cfg.exists():
            cfg_obj = json.loads(hf_cfg.read_text())
            cfg_obj["block_size"] = bs
            cfg_obj.setdefault("dflash_config", {})["block_size"] = bs
            cc.write_atomic(hf_cfg, json.dumps(cfg_obj, indent=1).encode())
        quant = (quant or self.manifest.get("export", {}).get("quant") or "BF16").upper()
        if converter:
            subprocess.run([sys.executable, converter, str(hf_dir), "--outfile", str(path),
                            "--outtype", quant.lower()], check=True)
            info = {"writer": "convert_hf_to_gguf.py"}
        else:
            info = write_drafter_gguf(self.model, path, profile=self.profile, block_size=bs, quant=quant,
                                      tokenizer_from=tokenizer_from or self.tokenizer_from or self._tokenizer_src(reference),
                                      init_dir=self.init_dir)
        ref = reference or self.reference_gguf
        if ref is None and not self.synthetic:
            ref = self._tokenizer_src(reference)
        info |= verify_exported_gguf(path, bs, n_layers=self.config.num_hidden_layers, reference=ref,
                                     require_tokenizer=ref is not None,
                                     draftport=bool(getattr(self.config, "fc_bias", False)))
        info["hf_dir"] = str(hf_dir)
        cc.write_atomic(Path(f"{path}.export.json"), json.dumps(info, indent=1, default=str).encode())
        return str(path)

    def _tokenizer_src(self, reference=None):
        """First existing GGUF usable as tokenizer.* source: reference arg, reference_gguf, profile reference
        (non-synthetic only), warm_start source, then any *.gguf in init_dir (or its parent when warm_start
        points to a missing path)."""
        cands = [reference, self.reference_gguf]
        if not getattr(self, "synthetic", False):
            cands.append(self.profile.drafter.get("reference_gguf"))
        idir = Path(self.init_dir) if self.init_dir else None
        dirs = []
        if idir is not None:
            ws = idir / "warm_start.json"
            if ws.exists():
                src = json.loads(ws.read_text()).get("source")
                cands.append(src)
                if not (src and Path(src).exists()):
                    dirs.append(idir.parent)
            dirs.insert(0, idir)
        for c in cands:
            if c and Path(c).is_file() and str(c).endswith(".gguf"):
                return c
        for d in dirs:
            if d.is_dir():
                g = sorted(d.glob("*.gguf"))
                if g:
                    return str(g[0])
        return None


# %% ------------------------------------------------------------------------------------------ GGUF writer
def _gguf_kvs(model, profile, block_size: int, file_type: int, init_dir=None) -> list[tuple]:
    c = model.config
    t = profile.target if profile is not None else {}
    ctx = None
    if init_dir and (Path(init_dir) / "config.json").exists():
        ctx = json.loads((Path(init_dir) / "config.json").read_text()).get("max_position_embeddings")
    ctx = int(ctx or t.get("context_length") or 1048576)
    name = f"{(profile.base_model.split('/')[-1] if profile is not None else 'DF2')}-DFlash2-B{block_size}"
    kv = [("general.architecture", STR, "dflash"), ("general.name", STR, name),
          ("general.file_type", U32, file_type), ("general.quantization_version", U32, 2),
          ("dflash.block_count", U32, c.num_hidden_layers), ("dflash.context_length", U32, ctx),
          ("dflash.embedding_length", U32, c.hidden_size), ("dflash.feed_forward_length", U32, c.intermediate_size),
          ("dflash.attention.head_count", U32, c.num_attention_heads),
          ("dflash.attention.head_count_kv", U32, c.num_key_value_heads),
          ("dflash.attention.key_length", U32, c.head_dim), ("dflash.attention.value_length", U32, c.head_dim),
          ("dflash.rope.dimension_count", U32, c.head_dim), ("dflash.rope.freq_base", F32V, float(c.rope_theta)),
          ("dflash.attention.layer_norm_rms_epsilon", F32V, float(c.rms_norm_eps)),
          ("dflash.attention.causal", BOOL, True), ("dflash.block_size", U32, int(block_size)),
          ("dflash.conv_kernel_size", U32, c.conv_kernel_size), ("dflash.conv_group_size", U32, c.conv_group_size),
          ("dflash.selector_rank", U32, c.selector_rank), ("dflash.selector_top_k", U32, c.selector_top_k),
          ("dflash.target_layers", ARR, [int(x) + 1 for x in c.target_layer_ids], I32)]
    if getattr(c, "fc_bias", False):
        kv += [("dflash.draftport.enabled", BOOL, True), ("dflash.draftport.fc_bias", BOOL, True),
               ("dflash.draftport.target_hidden_size", U32, int(c.target_hidden_size or c.hidden_size)),
               ("dflash.draftport.donor_hidden_size", U32, int(c.hidden_size)),
               ("dflash.draftport.fc_in_dim", U32, int(c.fc_in_dim)),
               ("dflash.draftport.donor_model", STR, str(c.draftport_donor_model)),
               ("dflash.draftport.target_model", STR, str(c.draftport_target_model))]
    if t.get("target_feature"):
        kv.append(("dflash.target_feature", STR, str(t["target_feature"])))
    if c.sliding_window:
        kv += [("dflash.attention.sliding_window", U32, int(c.sliding_window)),
               ("dflash.attention.sliding_window_pattern", ARR, [True] * c.num_hidden_layers, BOOL)]
    kv.append(("tokenizer.ggml.mask_token_id", U32, int(c.mask_token_id)))
    pad = c.pad_token_id if c.pad_token_id is not None else t.get("pad_token_id")
    if pad is not None:
        kv.append(("tokenizer.ggml.padding_token_id", U32, int(pad)))
    if t.get("eos_token_id") is not None:
        kv.append(("tokenizer.ggml.eos_token_id", U32, int(t["eos_token_id"])))
    return kv


def _tokenizer_kvs(src) -> list[tuple]:
    """Copy tokenizer.* (vocab, merges, ids, chat template) from a reference DFlash2/target GGUF."""
    if not src or not Path(src).exists():
        return []
    import gguf
    r = gguf.GGUFReader(str(src))
    out = []
    for k, f in r.fields.items():
        if not k.startswith("tokenizer.") or k in ("tokenizer.ggml.mask_token_id",):
            continue
        types = [int(x) for x in f.types]
        val = f.contents()
        if types[0] == ARR:
            out.append((k, ARR, list(val), types[1]))
        else:
            out.append((k, types[0], val))
    return out


def _bf16(a):
    df2_dir()
    from df2_dump_format import f32_to_bf16
    return f32_to_bf16(a)


def drafter_gguf_tensors(model, quant: str = "BF16") -> list[tuple]:
    """(gguf_name, numpy data, ggml type) for every DF2Drafter tensor: exact inverse of gguf_to_hf.{GLOBAL,PER_LAYER}.
    Norms and conv base kernels stay F32 (as convert_hf_to_gguf.py writes them); matrices BF16 or Q8_0."""
    import re
    import numpy as np
    df2_dir()
    import gguf_to_hf
    inv_g = {v: k for k, v in gguf_to_hf.GLOBAL.items()}
    inv_l = {v: k for k, v in gguf_to_hf.PER_LAYER.items()}
    out = []
    for hf, t in model.state_dict().items():
        if hf == "model.fc.bias" and getattr(model.config, "fc_bias", False):
            name = "fc.bias"            # DraftPort experimental contract only; native stays fail-closed
        elif hf in inv_g:
            name = inv_g[hf]
        else:
            m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", hf)
            if not m or m.group(2) not in inv_l:
                raise cc.GateError(f"no GGUF name for {hf}")
            name = f"blk.{m.group(1)}.{inv_l[m.group(2)]}"
        if name != "fc.bias" and gguf_to_hf.hf_name(name) != hf:
            raise cc.GateError(f"name map is not invertible for {hf} <-> {name}")
        a = t.detach().float().cpu().contiguous().numpy()
        if a.ndim == 1 or name.endswith("_conv_base"):
            out.append((name, np.ascontiguousarray(a, dtype=np.float32), GGML_F32))
        elif quant == "Q8_0" and a.shape[-1] % 32 == 0:
            out.append((name, a, GGML_Q8_0))
        else:
            out.append((name, a, GGML_BF16))
    return out


def _write_gguf_fallback(path: Path, kvs: list[tuple], tensors: list[tuple]) -> None:
    """Minimal GGUF v3 writer (stdlib + numpy) for runtimes without gguf-py: F32 and BF16 tensors only."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(t, v) -> bytes:
        if t == STR:
            return s(v)
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", U32: "I", I32: "i", F32V: "f", BOOL: "?", 10: "Q", 11: "q", 12: "d"}
        return struct.pack("<" + fmt[t], v)

    align = 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        key, t, v = kv[0], kv[1], kv[2]
        head += s(key) + struct.pack("<I", t)
        if t == ARR:
            sub = kv[3]
            head += struct.pack("<IQ", sub, len(v)) + b"".join(val(sub, x) for x in v)
        else:
            head += val(t, v)
    blobs, offset = [], 0
    for name, a, gt in tensors:
        data = (a.astype("<f4") if gt == GGML_F32 else _bf16(a)).tobytes()
        head += s(name) + struct.pack("<I", a.ndim) + b"".join(struct.pack("<Q", d) for d in reversed(a.shape))
        head += struct.pack("<IQ", gt, offset)
        blobs.append(data)
        offset += len(data) + (-len(data) % align)
    head += b"\0" * (-len(head) % align)
    body = b"".join(d + b"\0" * (-len(d) % align) for d in blobs)
    cc.write_atomic(path, head + body)


def write_drafter_gguf(model, path, *, profile=None, block_size: int = 16, quant: str = "BF16",
                       tokenizer_from=None, init_dir=None, require_tokenizer: bool = False) -> dict:
    """Self-contained DFlash2 GGUF v3: dflash.* metadata (explicit block_size uint32), tokenizer (if a source GGUF
    is given), all 6 + 15 x n_layer drafter tensors. gguf.GGUFWriter when importable, else a stdlib fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gguf
    except ImportError:
        gguf = None
    if gguf is None and quant == "Q8_0":
        quant = "BF16"     # fallback writer has no Q8_0 quantizer
    tensors = drafter_gguf_tensors(model, quant)
    file_type = 7 if quant == "Q8_0" else 32
    kvs = _gguf_kvs(model, profile, block_size, file_type, init_dir)
    tok = _tokenizer_kvs(tokenizer_from) if gguf is not None else []
    have = {k[0] for k in kvs}
    kvs += [k for k in tok if k[0] not in have]
    has_tok_model = any(k[0] == "tokenizer.ggml.model" for k in kvs)
    if require_tokenizer and not has_tok_model:
        raise cc.GateError(f"{path}: no tokenizer.ggml.model embedded (tokenizer_from={tokenizer_from!r}); "
                           "llama-server would fail with 'key not found: tokenizer.ggml.model'")
    tmp = path.with_name(path.name + ".tmp")
    if gguf is None:
        _write_gguf_fallback(tmp, kvs, tensors)
        writer_name = "fallback"
    else:
        w = gguf.GGUFWriter(str(tmp), arch="dflash")
        for kv in kvs:
            if kv[0] == "general.architecture":
                continue
            sub = gguf.GGUFValueType(kv[3]) if kv[1] == ARR else None
            w.add_key_value(kv[0], kv[2], gguf.GGUFValueType(kv[1]), sub_type=sub)
        for name, a, gt in tensors:
            if gt == GGML_F32:
                w.add_tensor(name, a)
            else:
                qt = gguf.GGMLQuantizationType(gt)
                w.add_tensor(name, gguf.quants.quantize(a.astype("float32"), qt), raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        writer_name = "gguf.GGUFWriter"
    os.replace(tmp, path)
    return {"writer": writer_name, "quant": quant, "n_tensors": len(tensors), "block_size": block_size,
            "tokenizer_from": str(tokenizer_from) if tok else None, "tokenizer_embedded": bool(tok),
            "tokenizer_kv_count": sum(k[0].startswith("tokenizer.") for k in kvs),
            "has_tokenizer_model": has_tok_model}


def _read_tensor_names(path) -> list[str]:
    """Tensor names from a GGUF v2/v3 header without gguf-py."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def num(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def skip(t):
            if t == STR:
                f.seek(num("Q"), 1)
            elif t == ARR:
                sub, n = num("I"), num("Q")
                for _ in range(n):
                    skip(sub)
            else:
                f.seek(sizes[t], 1)

        if f.read(4) != b"GGUF":
            raise cc.GateError(f"not a GGUF: {path}")
        num("I")
        n_t, n_kv = num("Q"), num("Q")
        for _ in range(n_kv):
            f.seek(num("Q"), 1)
            skip(num("I"))
        names = []
        for _ in range(n_t):
            names.append(f.read(num("Q")).decode())
            nd = num("I")
            f.seek(8 * nd + 4 + 8, 1)
        return names


def _read_kv_keys(path) -> set[str]:
    """KV keys of a GGUF v2/v3 file via stdlib header scan."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    keys = set()
    with open(path, "rb") as f:
        def num(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def skip(t):
            if t == STR:
                f.seek(num("Q"), 1)
            elif t == ARR:
                sub, n = num("I"), num("Q")
                for _ in range(n):
                    skip(sub)
            else:
                f.seek(sizes[t], 1)

        if f.read(4) != b"GGUF":
            raise cc.GateError(f"not a GGUF: {path}")
        num("I")
        num("Q")
        n_kv = num("Q")
        for _ in range(n_kv):
            keys.add(f.read(num("Q")).decode())
            skip(num("I"))
    return keys


def verify_exported_gguf(path, block_size: int, *, n_layers: int, reference=None,
                         require_tokenizer: bool = False, draftport: bool = False) -> dict:
    """cc.read_gguf_metadata + cc.require_block16 + verify_drafter_gguf.check + 6+15L tensor-set check."""
    meta = cc.read_gguf_metadata(path)
    if meta.get("general.architecture") != "dflash":
        raise cc.GateError(f"{path}: architecture {meta.get('general.architecture')!r}")
    if block_size == 16:
        cc.require_block16(meta)
    elif meta.get("dflash.block_size") != block_size:
        raise cc.GateError(f"{path}: dflash.block_size {meta.get('dflash.block_size')} != {block_size}")
    has_tok = "tokenizer.ggml.model" in _read_kv_keys(path)
    ref_has_tok = bool(reference and Path(reference).exists() and "tokenizer.ggml.model" in _read_kv_keys(reference))
    if (require_tokenizer or ref_has_tok) and not has_tok:
        raise cc.GateError(f"{path}: missing tokenizer.ggml.model (require_tokenizer={require_tokenizer}, "
                           f"reference_has_it={ref_has_tok})")
    df2_dir()
    import gguf_to_hf
    want = set(gguf_to_hf.GLOBAL) | {f"blk.{i}.{n}" for i in range(n_layers) for n in gguf_to_hf.PER_LAYER}
    if draftport:
        want = want | {"fc.bias"}   # experimental affine-encoder contract; native callers stay strict
    names = _read_tensor_names(path)
    if set(names) != want or len(names) != len(want):
        raise cc.GateError(f"{path}: tensor set differs: +{sorted(set(names) - want)[:4]} -{sorted(want - set(names))[:4]}")
    errs = None
    try:
        if draftport:
            raise ImportError("native verify_drafter_gguf does not know the DraftPort contract")
        import gguf  # noqa: F401
        import verify_drafter_gguf
        errs = verify_drafter_gguf.check(str(path), block_size, str(reference) if reference else None)
    except ImportError:
        pass
    if errs:
        raise cc.GateError(f"verify_drafter_gguf failed: {errs}")
    return {"verified": True, "n_tensors": len(names), "verify_drafter_gguf": errs is not None, "has_tokenizer_model": has_tok,
            "reference": str(reference) if reference else None, "metadata_block_size": meta["dflash.block_size"]}


# %% ------------------------------------------------------------------------------------------ factories
def make_block16_trainer(manifest: dict, phase: int = 1, **kwargs) -> DF2ColabTrainer:
    """COLAB-DF2-BLOCK16-SWEEP-1 adapter: B8:B16 curriculum, block_size 16 export."""
    kwargs.setdefault("block_size", int(manifest.get("export", {}).get("require_block_size", 16)))
    kwargs.setdefault("curriculum", manifest.get("phase2", {}).get("curriculum_stages") or DEFAULT_CURRICULUM)
    return DF2ColabTrainer(manifest, phase=phase, **kwargs)


def make_ft1_trainer(manifest: dict, arm: str = "H", drafter: str = "dflash2_attn_mix", **kwargs) -> DF2ColabTrainer:
    """COLAB-DF2-FT1-REALIGN-PILOT-1 adapter: arm H = hard-label CE, K-seed<n> = KL to the dumped final hidden."""
    if drafter != "dflash2_attn_mix":
        raise cc.GateError(f"FT1 drafter {drafter!r} has no DFlash2 trainer adapter")
    m = copy.deepcopy(manifest)
    m.setdefault("target", {}).setdefault("drafter", m.get("drafters", {}).get(drafter, {}).get("model_id"))
    seed = int(arm.split("seed")[-1]) if "seed" in arm else 0
    train = dict(kwargs.pop("train", {}) or {})
    train.setdefault("seed", TRAIN_DEFAULTS["seed"] + seed)
    kwargs.setdefault("objective", "ce" if arm == "H" else "kl")
    kwargs.setdefault("block_size", 8)
    kwargs.setdefault("curriculum", ())
    kwargs.setdefault("phase", 1)
    return DF2ColabTrainer(m, train=train, **kwargs)


# %% ------------------------------------------------------------------------------------------ capture (target side)
def find_layers(model):
    import torch.nn as nn
    for p in LAYER_PATHS:
        layers = _attr_path(model, p)
        if isinstance(layers, nn.ModuleList):
            return layers
    raise cc.GateError("cannot locate the target's decoder layer list")


def _find_mixer(layer):
    for name in HC_MIX_ATTRS:
        mix = getattr(layer, name, None)
        if mix is not None:
            return mix
    for full, mod in layer.named_modules():
        for name in HC_MIX_ATTRS:
            if full.endswith(name):
                return mod
    for full, p in layer.named_parameters():
        for name in HC_MIX_ATTRS:
            if full.endswith(name) or full.endswith(name + ".weight"):
                return p
    return None


def reduce_streams(x, layer, tap_source: str, hc_streams: int, hidden_size: int | None = None):
    """HC hidden [B,T,S,H] (or [B,T,S*H]) -> [B,T,H]. attn_mix = the consuming layer's attention-input stream
    mix (fails closed when the layer exposes none); mean = stream average. Single-stream input passes through."""
    import torch
    if x.dim() == 3 and hc_streams > 1 and hidden_size and x.shape[-1] == hc_streams * hidden_size:
        x = x.view(*x.shape[:2], hc_streams, hidden_size)
    if x.dim() != 4:
        return x, "single_stream"
    if tap_source == "mean":
        return x.mean(-2), "mean"
    if tap_source != "attn_mix":
        raise cc.GateError(f"tap_source {tap_source!r} cannot reduce {x.shape[-2]} HC streams")
    mix = _find_mixer(layer) if layer is not None else None
    if mix is None:
        raise cc.GateError("tap_source=attn_mix but the tapped layer exposes no HC attention mix "
                           f"(looked for {HC_MIX_ATTRS}); pass tap_fn= or tap_source='mean' explicitly")
    if callable(mix) and not isinstance(mix, torch.Tensor):
        y = mix(x)
    elif mix.dim() == 1:
        y = torch.einsum("btsh,s->bth", x, mix.to(x.dtype))
    elif mix.dim() == 2 and mix.shape == x.shape[-2:]:
        y = (x * mix.to(x.dtype)).sum(-2)
    else:
        raise cc.GateError(f"unsupported attn_mix weight shape {tuple(mix.shape)}")
    return y, "attn_mix"


def _logits(out):
    if hasattr(out, "logits"):
        return out.logits
    return out[0] if isinstance(out, (tuple, list)) else out


def _greedy_generate(model, prompt: list[int], max_new_tokens: int, eos: int | None, device) -> list[int]:
    import torch
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    if hasattr(model, "generate") and hasattr(model, "config") and hasattr(model.config, "to_dict"):
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             attention_mask=torch.ones_like(ids))
        gen = out[0, len(prompt):].tolist()
    else:
        gen = []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(_logits(model(input_ids=ids))[0, -1].float().argmax())
                gen.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], 1)
                if eos is not None and nxt == eos:
                    break
    if eos is not None and eos in gen:
        gen = gen[:gen.index(eos) + 1]
    return gen


class _TapCapture:
    """Forward hooks yielding the layer-INPUT features at GGUF taps (HF target_layer_ids + 1), HC-reduced."""

    def __init__(self, model, target_layer_ids, tap_source, hc_streams, hidden_size=None, tap_fn=None,
                 include_final=True):
        self.layers = find_layers(model)
        self.ids = [int(t) for t in target_layer_ids]
        self.tap_source, self.hc, self.hidden, self.tap_fn = tap_source, int(hc_streams), hidden_size, tap_fn
        self.feats, self.final, self.used, self.handles, self.enabled = {}, None, set(), [], False
        for tid in self.ids:
            if tid + 1 < len(self.layers):
                layer = self.layers[tid + 1]
                hc_mod = getattr(layer, "attn_hyper_connection", None) \
                    if tap_fn is None and tap_source == "attn_mix" else None
                if hc_mod is not None:
                    self.handles.append(hc_mod.register_forward_hook(self._post_mixed(tid)))
                else:
                    self.handles.append(layer.register_forward_pre_hook(self._pre(tid, layer), with_kwargs=True))
            else:
                self.handles.append(self.layers[tid].register_forward_hook(self._post(tid)))
        norm = next((n for n in (_attr_path(model, p) for p in NORM_PATHS) if n is not None), None)
        if include_final and norm is None:
            raise cc.GateError("include_final=True but the target's final norm was not found")
        if include_final:
            self.handles.append(norm.register_forward_hook(self._final))

    def _store(self, tid, x, layer):
        if self.tap_fn is not None:
            y, used = self.tap_fn(tid, layer, x), "tap_fn"
        else:
            y, used = reduce_streams(x, layer, self.tap_source, self.hc, self.hidden)
        self.used.add(used)
        self.feats[tid] = y.detach().float().cpu()

    def _post_mixed(self, tid):
        def hook(mod, args, out):
            if not self.enabled:
                return
            y = out[0] if isinstance(out, (tuple, list)) else out
            self.used.add("attn_mix")
            self.feats[tid] = y.detach().float().cpu()
        return hook

    def _pre(self, tid, layer):
        def hook(mod, args, kwargs):
            if not self.enabled:
                return
            x = args[0] if args else kwargs.get("hidden_states")
            self._store(tid, x, layer)
        return hook

    def _post(self, tid):
        def hook(mod, args, out):
            if not self.enabled:
                return
            self._store(tid, out[0] if isinstance(out, (tuple, list)) else out, None)
        return hook

    def _final(self, mod, args, out):
        if not self.enabled:
            return
        x = out[0] if isinstance(out, (tuple, list)) else out
        if x.dim() == 4:
            x = x.mean(-2)
        self.final = x.detach().float().cpu()

    def run(self, model, ids):
        import torch
        self.feats, self.final, self.enabled = {}, None, True
        try:
            with torch.no_grad():
                out = model(input_ids=ids)
        finally:
            self.enabled = False
        missing = [t for t in self.ids if t not in self.feats]
        if missing:
            raise cc.GateError(f"taps {missing} did not fire")
        return torch.cat([self.feats[t][0] for t in self.ids], -1), (None if self.final is None else self.final[0]), out

    def close(self):
        for h in self.handles:
            h.remove()


def _prompt_list(prompt_token_ids) -> list[dict]:
    out = []
    for i, p in enumerate(prompt_token_ids):
        if isinstance(p, dict):
            out.append({"id": str(p.get("id", i)), "prompt_tokens": [int(x) for x in p["prompt_tokens"]],
                        "completion_tokens": p.get("completion_tokens")})
        else:
            out.append({"id": str(i), "prompt_tokens": [int(x) for x in p], "completion_tokens": None})
    return out


def capture_target_features_to_shard(model, prompt_token_ids, target_layer_ids, out_shard_dir, *,
                                     tap_source: str = "attn_mix", hc_streams: int = 4, max_new_tokens: int = 32,
                                     include_final: bool = True, device: str = "cpu", eos_token_id=None,
                                     hidden_size: int | None = None, tap_fn=None, model_name: str = "target") -> dict:
    """Greedy-generate (or replay given completion_tokens), capture tap features with forward hooks, and write a
    sealed df2-feat-v1 shard that passes df2_dump_format.check, plus <parent>/data_manifest.json."""
    import numpy as np
    import torch
    df2_dir()
    from df2_dump_format import ShardWriter, check, seal
    out_shard_dir = Path(out_shard_dir)
    model.eval()
    cap = _TapCapture(model, target_layer_ids, tap_source, hc_streams, hidden_size, tap_fn, include_final)
    writer = None
    try:
        plist = _prompt_list(prompt_token_ids)
        for pi, p in enumerate(plist, 1):
            t0 = time.monotonic()
            comp = p["completion_tokens"]
            if comp is None:
                comp = _greedy_generate(model, p["prompt_tokens"], max_new_tokens, eos_token_id, device)
            if not comp:
                print(f"[capture {pi}/{len(plist)}] id={p['id']} EMPTY", flush=True)
                continue
            toks = p["prompt_tokens"] + [int(x) for x in comp]
            feats, final, _ = cap.run(model, torch.tensor([toks], dtype=torch.long, device=device))
            n_embd = feats.shape[-1] // len(cap.ids)
            if writer is None:
                writer = ShardWriter(str(out_shard_dir), n_embd=n_embd, taps=[t + 1 for t in cap.ids],
                                     has_final=include_final and final is not None, prefix_window=0,
                                     model=model_name)
            writer.add(p["id"], np.asarray(toks), feats.cpu().numpy(), len(p["prompt_tokens"]),
                       None if final is None else final.cpu().numpy())
            if pi <= 3 or pi % 4 == 0 or pi == len(plist):
                dt = time.monotonic() - t0
                print(f"[capture {pi}/{len(plist)}] id={p['id']} p={len(p['prompt_tokens'])} c={len(comp)} "
                      f"dt={dt:.1f}s ({len(comp) / max(dt, 1e-3):.1f} tok/s)", flush=True)
    finally:
        cap.close()
    if writer is None:
        raise cc.GateError("no prompt produced a completion; nothing captured")
    writer.close()
    mpath = out_shard_dir / "manifest.json"
    man = json.loads(mpath.read_text())
    man |= {"tap_source": sorted(cap.used), "target_layer_ids": cap.ids}
    mpath.write_text(json.dumps(man))
    seal(str(out_shard_dir))
    errs = check(str(out_shard_dir))
    if errs:
        raise cc.GateError(f"captured shard fails check: {errs}")
    dm_path = out_shard_dir.parent / "data_manifest.json"
    dm = json.loads(dm_path.read_text()) if dm_path.exists() else {
        "format": DATA_MANIFEST_FORMAT, "shards": [], "val_shards": [], "shard_sha256": {}}
    if out_shard_dir.name not in dm["shards"]:
        dm["shards"].append(out_shard_dir.name)
    dm["shard_sha256"][out_shard_dir.name] = cc.sha256_file(mpath)
    dm |= {"taps": [t + 1 for t in cap.ids], "n_embd": man["n_embd"], "tap_source": sorted(cap.used),
           "requested_tap_source": tap_source, "model": model_name}
    cc.write_atomic(dm_path, json.dumps(dm, indent=1, sort_keys=True).encode())
    return {"shard_dir": str(out_shard_dir), "data_manifest": str(dm_path), "n_records": man["n_records"],
            "n_tokens": man["n_tokens"], "tap_source_used": sorted(cap.used)}


def capture_selector_lattice_and_parity(target_model, drafter, prompt_token_ids, target_layer_ids, out_lattice_pt,
                                        out_parity_jsonl, *, block_size: int = 8, top_k: int = 16,
                                        tap_source: str = "attn_mix", device: str = "cpu", hc_streams: int = 4,
                                        max_new_tokens: int = 32, max_anchors_per_prompt: int = 32,
                                        eos_token_id=None, hidden_size: int | None = None, tap_fn=None) -> dict:
    """Run the real target + DF2Drafter: selector lattice (drafter h[:,1:], top-k candidates/unary logits, anchor
    token, teacher labels, valid) and server-parity records whose live accepted count comes from a real target
    verify forward over [context, draft]. Returns the drafter geometry for verify_candidate_lattice_preflight."""
    import torch
    c = drafter.config
    if c.selector_top_k != top_k:
        raise cc.GateError(f"drafter selector_top_k {c.selector_top_k} != {top_k}")
    target_model.eval()
    drafter.eval()
    cap = _TapCapture(target_model, target_layer_ids, tap_source, hc_streams, hidden_size, tap_fn, False)
    lat = {k: [] for k in ("hidden", "cand", "unary", "anchor_token", "labels", "valid")}
    records = []
    dt = next(drafter.parameters()).dtype
    try:
        plist = _prompt_list(prompt_token_ids)
        completions_path = Path(out_parity_jsonl).parent / "completions.jsonl"
        for pi, p in enumerate(plist, 1):
            t0 = time.monotonic()
            comp = p["completion_tokens"]
            generated = comp is None
            if generated:
                comp = _greedy_generate(target_model, p["prompt_tokens"], max_new_tokens, eos_token_id, device)
            t1 = time.monotonic()
            toks_l = p["prompt_tokens"] + [int(x) for x in comp]
            n, ls = len(toks_l), len(p["prompt_tokens"])
            toks = torch.tensor(toks_l, dtype=torch.long, device=device)
            feats, _, _ = cap.run(target_model, toks[None])
            cands = list(range(max(ls - 1, 1), n - 1))
            anchors = DF2ColabTrainer._even(cands, max_anchors_per_prompt)
            if not anchors:
                continue
            a = torch.tensor(anchors, dtype=torch.long, device=device)
            with torch.no_grad():
                h = drafter(feats.to(device, dt), toks, a, block_size)
                lg = drafter.logits(h[:, 1:]).float()
                unary, cand = lg.topk(top_k, -1)
                _, picks = drafter.greedy_draft(feats.to(device, dt), toks, a, block_size)
            j = torch.arange(1, block_size, device=device)
            idx = a[:, None] + j[None]
            valid = idx < n
            lat["hidden"].append(h[:, 1:].float().cpu())
            lat["cand"].append(cand.cpu())
            lat["unary"].append(unary.cpu())
            lat["anchor_token"].append(toks[a].cpu())
            lat["labels"].append(torch.where(valid, toks[idx.clamp(max=n - 1)], torch.zeros_like(idx)).cpu())
            lat["valid"].append(valid.cpu())
            for row, anc in enumerate(anchors):           # live verify: target argmax over [ctx, draft]
                draft = picks[row].tolist()
                ver = torch.tensor([toks_l[:anc + 1] + draft], dtype=torch.long, device=device)
                with torch.no_grad():
                    if hasattr(target_model, "config") and hasattr(target_model.config, "to_dict"):
                        lg_v = _logits(target_model(input_ids=ver, use_cache=False, logits_to_keep=len(draft) + 1))
                        tgt = lg_v[0, :len(draft)].float().argmax(-1).tolist()
                    else:
                        tgt = _logits(target_model(input_ids=ver))[0, anc:anc + len(draft)].float().argmax(-1).tolist()
                live = 0
                while live < len(draft) and draft[live] == tgt[live]:
                    live += 1
                records.append({"step": len(records), "prompt_id": p["id"], "anchor": anc, "block_size": block_size,
                                "draft_tokens": draft, "target_tokens": tgt, "live_accepted_count": live})
            completions_path.parent.mkdir(parents=True, exist_ok=True)
            with open(completions_path, "a") as fh:
                fh.write(json.dumps({"id": p["id"], "prompt_tokens": list(p["prompt_tokens"]),
                                     "completion_tokens": [int(x) for x in comp]}) + "\n")
            if pi <= 3 or pi % 4 == 0 or pi == len(plist):
                print(f"[sel-capture {pi}/{len(plist)}] id={p['id']} gen={generated} c={len(comp)} "
                      f"anc={len(anchors)} gen_s={t1 - t0:.1f}s ver_s={time.monotonic() - t1:.1f}s", flush=True)
    finally:
        cap.close()
    if not records:
        raise cc.GateError("no anchors captured for the selector lattice")
    lattice = {k: torch.cat(v, 0) for k, v in lat.items()}
    lattice["cand"] = lattice["cand"].long()
    out_lattice_pt, out_parity_jsonl = Path(out_lattice_pt), Path(out_parity_jsonl)
    out_lattice_pt.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(lattice, buf)
    cc.write_atomic(out_lattice_pt, buf.getvalue())
    cc.write_atomic(out_parity_jsonl, "".join(json.dumps(r) + "\n" for r in records).encode())
    replay_mm = sum(1 for r in records if next((i for i, (x, y) in enumerate(zip(r["draft_tokens"], r["target_tokens"]))
                                                if x != y), len(r["draft_tokens"])) != r["live_accepted_count"])
    return {"selector_top_k": c.selector_top_k, "selector_rank": c.selector_rank, "vocab_size": c.vocab_size,
            "hidden_size": c.hidden_size, "has_candidate_selector": True,
            "tensor_names": list(drafter.state_dict().keys()), "block_size": block_size,
            "n_lattice": int(lattice["labels"].shape[0]), "n_parity": len(records), "parity_mismatches": replay_mm,
            "tap_source_used": sorted(cap.used), "lattice": str(out_lattice_pt), "parity": str(out_parity_jsonl),
            "lattice_sha256": hashlib.sha256(out_lattice_pt.read_bytes()).hexdigest()}


def _move_module_except(module, device: str, skip_prefixes: set[str], prefix: str = ""):
    if prefix in skip_prefixes:
        return
    if (prefix and not any(s.startswith(prefix + ".") for s in skip_prefixes)) or (not prefix and not skip_prefixes):
        module.to(device)
        return
    for name, param in list(module._parameters.items()):
        if param is not None and (f"{prefix}.{name}" if prefix else name) not in skip_prefixes:
            param.data = param.data.to(device)
    for name, buf in list(module._buffers.items()):
        if buf is not None and (f"{prefix}.{name}" if prefix else name) not in skip_prefixes:
            module._buffers[name] = buf.to(device)
    for name, child in module.named_children():
        _move_module_except(child, device, skip_prefixes, f"{prefix}.{name}" if prefix else name)


# %% ------------------------------------------------------------------------------------------ Colab glue
def load_target_model(spec: str, device: str = "cuda"):
    """(model, tokenizer|None): 'module:factory' (returns a module or (module, tokenizer)) or an HF id/dir."""
    import torch
    if _is_spec(spec):
        import importlib
        mod, fn = spec.split(":", 1)
        got = getattr(importlib.import_module(mod), fn)()
        model, tok = got if isinstance(got, tuple) else (got, None)
        return model.to(device).eval(), tok
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec, trust_remote_code=True)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        try:
            from accelerate import init_empty_weights
            cfg = AutoConfig.from_pretrained(spec, trust_remote_code=True)
            with init_empty_weights():
                empty = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.bfloat16)
            ngram_mods = {
                n for n, m in empty.named_modules()
                if n.endswith(".ngram_embedding") and sum(p.numel() for p in m.parameters()) * 2 > 8_000_000_000
            }
            non_ngram_bytes = sum(
                p.numel() for n, p in empty.named_parameters()
                if not any(n == nm or n.startswith(nm + ".") for nm in ngram_mods)
            ) * 2
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            del empty
            if ngram_mods and non_ngram_bytes < vram_bytes * 0.88:
                print(f"[load_target_model] loading to CPU then placing {non_ngram_bytes/1e9:.1f} GB on cuda:0; keeping {sorted(ngram_mods)} on CPU (native explicit-device lookup, no accelerate offload hook)", flush=True)
                t0 = time.monotonic()
                model = AutoModelForCausalLM.from_pretrained(spec, dtype=torch.bfloat16, trust_remote_code=True,
                                                             low_cpu_mem_usage=True, device_map="cpu")
                print(f"[load_target_model] CPU load done in {time.monotonic()-t0:.1f}s; moving active weights to cuda:0...", flush=True)
                t1 = time.monotonic()
                _move_module_except(model, "cuda:0", ngram_mods)
                torch.cuda.synchronize()
                print(f"[load_target_model] GPU placement done in {time.monotonic()-t1:.1f}s; allocated={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
                return model.eval(), tok
        except Exception as exc:
            print(f"[load_target_model] custom ngram-CPU placement skipped ({exc}); falling back to device_map=auto", flush=True)
    model = AutoModelForCausalLM.from_pretrained(spec, dtype=torch.bfloat16, trust_remote_code=True,
                                                 low_cpu_mem_usage=True,
                                                 device_map="auto" if str(device).startswith("cuda") else None)
    return model.eval(), tok


def read_prompts(path, tokenizer=None) -> list[dict]:
    """JSONL rows: {"id", "prompt_tokens"[, "completion_tokens"]} | {"id", "prompt": str} | {"id", "messages": [...]}."""
    rows = []
    for i, ln in enumerate(Path(path).read_text().splitlines()):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "prompt_tokens" not in r:
            if tokenizer is None:
                raise cc.GateError(f"prompt row {i} has text but no tokenizer is available")
            if "messages" in r:
                r["prompt_tokens"] = tokenizer.apply_chat_template(r["messages"], add_generation_prompt=True)
            else:
                r["prompt_tokens"] = tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]
        rows.append({"id": str(r.get("id", i)), "prompt_tokens": list(r["prompt_tokens"]),
                     "completion_tokens": r.get("completion_tokens")})
    if not rows:
        raise cc.GateError(f"{path}: no prompts")
    return rows


def capture_from_prompts(target_spec: str, prompts_path, out_root, profile_name: str, *, device: str = "cuda",
                         max_new_tokens: int = 256, val_fraction: float = 0.1, tap_fn=None,
                         profile_overrides: list[str] | None = None) -> dict:
    """1-click data capture for BLOCK16: target model -> train/val df2-feat-v1 shards -> data_manifest.json."""
    prof = load_profile(profile_name, profile_overrides)
    model, tok = load_target_model(target_spec, device)
    prompts = read_prompts(prompts_path, tok)
    k = max(1, int(round(len(prompts) * val_fraction))) if len(prompts) > 1 else 0
    out_root = Path(out_root)
    kw = dict(tap_source=prof.tap_source, hc_streams=int(prof.target.get("hc_streams", 1)),
              max_new_tokens=max_new_tokens, device=device, eos_token_id=prof.target.get("eos_token_id"),
              hidden_size=int(prof.target["hidden_size"]), tap_fn=tap_fn, model_name=target_spec)
    taps = prof.target["target_layer_ids"]
    info = capture_target_features_to_shard(model, prompts[:len(prompts) - k], taps, out_root / "shard-00000", **kw)
    if k:
        val = capture_target_features_to_shard(model, prompts[len(prompts) - k:], taps, out_root / "val-00000", **kw)
        dm = json.loads(Path(info["data_manifest"]).read_text())
        dm["shards"] = [s for s in dm["shards"] if s != "val-00000"]
        dm["val_shards"] = ["val-00000"]
        dm["shard_sha256"]["val-00000"] = cc.sha256_file(Path(val["shard_dir"]) / "manifest.json")
        cc.write_atomic(Path(info["data_manifest"]), json.dumps(dm, indent=1, sort_keys=True).encode())
    return info | {"model": model, "tokenizer": tok}


def load_drafter(init_dir, frozen, *, profile_name: str, block_size: int = 8, device: str = "cpu",
                 synthetic_config: dict | None = None, profile_overrides: list[str] | None = None):
    """DF2Drafter for capture: HF dir weights + the target's frozen embeddings, geometry checked vs the profile."""
    prof = load_profile(profile_name, profile_overrides)
    c = config_for(prof, init_dir, synthetic_config, block_size)
    emb, out = load_frozen_embeddings(frozen, c.vocab_size, c.hidden_size)
    return build_drafter(c, init_dir, emb, out).to(device)
