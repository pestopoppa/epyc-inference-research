#!/usr/bin/env python3
"""Declarative model_profile.yaml loader and validator for zero-rewrite Qwen3.8 / Qwen4-27B portability.

Isolates all target-model and drafter geometry (layer taps, HC streams, mask/pad tokens, dimensions,
SpecZip codec settings, and D-PACE loss settings) from training and codec code.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import yaml


VALID_BASIS_MODES = ("mean_in_subspace", "uncentered", "centered")
VALID_LOSS_WEIGHTINGS = ("fixed", "dpace", "dpace_cum", "dpace_cont")
VALID_DPACE_NORMS = ("valid_tokens", "anchors", "sum_w")
VALID_SELECTOR_WEIGHTINGS = ("fixed", "match")
VALID_TAP_SOURCES = ("residual", "mean", "attn_mix")       # how HC streams are reduced before tap capture
TAP_SOURCE_TO_TARGET_FEATURE = {"residual": None, "mean": "hc_mean", "attn_mix": "hc_mixed"}


def _apply_dotted_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw_val = item.split("=", 1)
        cur = out
        parts = key.split(".")
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = yaml.safe_load(raw_val)
    return out


@dataclass
class ModelProfile:
    profile_id: str
    base_model: str
    arch_family: str
    target: dict[str, Any] = field(default_factory=dict)
    drafter: dict[str, Any] = field(default_factory=dict)
    speczip: dict[str, Any] = field(default_factory=dict)
    dpace: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        t, d, sz, dp = self.target, self.drafter, self.speczip, self.dpace
        for req in ("num_layers", "hidden_size", "vocab_size", "target_layer_ids", "mask_token_id"):
            if req not in t:
                raise ValueError(f"profile {self.profile_id!r}: target.{req} missing")
        for req in (
            "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "block_size", "conv_kernel_size", "conv_group_size",
            "selector_rank", "selector_top_k",
        ):
            if req not in d:
                raise ValueError(f"profile {self.profile_id!r}: drafter.{req} missing")

        vocab = int(t["vocab_size"])
        mask_id = int(t["mask_token_id"])
        pad_id = t.get("pad_token_id")
        if not (0 <= mask_id < vocab):
            raise ValueError(f"mask_token_id {mask_id} outside [0, {vocab})")
        if pad_id is not None and not (0 <= int(pad_id) < vocab):
            raise ValueError(f"pad_token_id {pad_id} outside [0, {vocab})")
        if int(t.get("hc_streams", 1)) < 1:
            raise ValueError(f"hc_streams must be >= 1, got {t.get('hc_streams')}")
        tap_source = t.get("tap_source")
        if tap_source is not None:
            if tap_source not in VALID_TAP_SOURCES:
                raise ValueError(f"target.tap_source {tap_source!r} not in {VALID_TAP_SOURCES}")
            if tap_source != "residual" and int(t.get("hc_streams", 1)) < 2:
                raise ValueError(f"target.tap_source {tap_source!r} needs hc_streams >= 2")
            want = TAP_SOURCE_TO_TARGET_FEATURE[tap_source]
            if t.get("target_feature") is not None and want is not None and t["target_feature"] != want:
                raise ValueError(f"target.target_feature {t['target_feature']!r} != {want!r} for tap_source {tap_source!r}")

        taps = [int(x) for x in t["target_layer_ids"]]
        num_layers = int(t["num_layers"])
        if not taps or any(not (0 <= tid < num_layers) for tid in taps):
            raise ValueError(f"target_layer_ids {taps} invalid for num_layers={num_layers}")
        if len(set(taps)) != len(taps):
            raise ValueError(f"duplicate target_layer_ids: {taps}")

        h = int(d["hidden_size"])
        gs = int(d["conv_group_size"])
        if h <= 0 or gs <= 0 or h % gs != 0:
            raise ValueError(f"drafter.hidden_size ({h}) must be divisible by conv_group_size ({gs})")
        nh = int(d["num_attention_heads"])
        nkv = int(d["num_key_value_heads"])
        if nh <= 0 or nkv <= 0 or nh % nkv != 0:
            raise ValueError(f"num_attention_heads ({nh}) must be divisible by num_key_value_heads ({nkv})")
        if int(d["block_size"]) < 2:
            raise ValueError(f"drafter.block_size must be >= 2, got {d['block_size']}")

        fc_bias = bool(d.get("fc_bias", False))
        basis_mode = sz.get("basis_mode", "mean_in_subspace")
        if basis_mode not in VALID_BASIS_MODES:
            raise ValueError(f"speczip.basis_mode {basis_mode!r} not in {VALID_BASIS_MODES}")
        if not fc_bias and basis_mode == "centered" and sz.get("fold_fc_on_export", True):
            raise ValueError(
                "fc_bias=False cannot use centered basis_mode with fold_fc_on_export=True "
                "without residual mean bias; use basis_mode='mean_in_subspace' or 'uncentered'"
            )
        if float(sz.get("target_ratio", 16.0)) < 1.0:
            raise ValueError(f"speczip.target_ratio must be >= 1.0, got {sz.get('target_ratio')}")

        lw = dp.get("loss_weighting", "fixed")
        if lw not in VALID_LOSS_WEIGHTINGS:
            raise ValueError(f"dpace.loss_weighting {lw!r} not in {VALID_LOSS_WEIGHTINGS}")
        alpha = float(dp.get("dpace_alpha", 0.5))
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"dpace.dpace_alpha must be in [0, 1], got {alpha}")
        norm = dp.get("dpace_norm", "valid_tokens")
        if norm not in VALID_DPACE_NORMS:
            raise ValueError(f"dpace.dpace_norm {norm!r} not in {VALID_DPACE_NORMS}")
        sw = dp.get("selector_weighting", "fixed")
        if sw not in VALID_SELECTOR_WEIGHTINGS:
            raise ValueError(f"dpace.selector_weighting {sw!r} not in {VALID_SELECTOR_WEIGHTINGS}")

    @property
    def concat_feat_dim(self) -> int:
        return len(self.target["target_layer_ids"]) * int(self.target["hidden_size"])

    @property
    def tap_source(self) -> str:
        """HC stream reduction at the taps: explicit target.tap_source, else mean for HC targets."""
        return str(self.target.get("tap_source") or ("mean" if int(self.target.get("hc_streams", 1)) > 1 else "residual"))

    def tap_layer_input_ids(self) -> list[int]:
        """GGUF / llama.cpp layer-input tap indices (= HF 0-based completed layer IDs + 1)."""
        return [int(tid) + 1 for tid in self.target["target_layer_ids"]]

    def to_df2_config(self):
        from df2_model import DF2Config

        t, d = self.target, self.drafter
        return DF2Config(
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d["num_key_value_heads"]),
            head_dim=int(d["head_dim"]),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1e7)),
            sliding_window=int(d.get("sliding_window") or 0),
            target_hidden_size=int(t["hidden_size"]),
            target_layer_ids=[int(x) for x in t["target_layer_ids"]],
            block_size=int(d["block_size"]),
            mask_token_id=int(t["mask_token_id"]),
            pad_token_id=None if t.get("pad_token_id") is None else int(t["pad_token_id"]),
            conv_kernel_size=int(d["conv_kernel_size"]),
            conv_group_size=int(d["conv_group_size"]),
            selector_rank=int(d["selector_rank"]),
            selector_top_k=int(d["selector_top_k"]),
            vocab_size=int(t["vocab_size"]),
        )

    def to_speczip_config(self):
        from speczip_codec import SpecZipConfig

        sz = self.speczip
        return SpecZipConfig(
            target_ratio=float(sz.get("target_ratio", 16.0)),
            basis_mode=str(sz.get("basis_mode", "mean_in_subspace")),
            min_bits=int(sz.get("min_bits", 0)),
            max_bits=int(sz.get("max_bits", 8)),
            clip_sigma=float(sz.get("clip_sigma", 3.0)),
            escape_frac=float(sz.get("escape_frac", 0.0012)),
            n_sink_coords=int(sz.get("n_sink_coords", 8)),
        )

    def apply_to_train_cfg(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Populate train_df2.py config defaults from this profile without clobbering explicit user keys."""
        out = copy.deepcopy(cfg)
        m = out.setdefault("model", {})
        fz = out.setdefault("frozen", {})
        tr = out.setdefault("train", {})
        sz = out.setdefault("speczip", {})

        if not m.get("init_dir") and not m.get("synthetic_config"):
            df2_cfg = self.to_df2_config()
            m["synthetic_config"] = df2_cfg.__dict__.copy()
        if m.get("pad_token_id") is None and self.target.get("pad_token_id") is not None:
            m["pad_token_id"] = int(self.target["pad_token_id"])
        if not fz.get("synthetic") and not fz.get("target_gguf") and self.target.get("target_gguf"):
            fz["target_gguf"] = self.target["target_gguf"]

        tr.setdefault("block_size", int(self.drafter["block_size"]))
        tr.setdefault("loss_weighting", self.dpace.get("loss_weighting", "fixed"))
        tr.setdefault("dpace_alpha", float(self.dpace.get("dpace_alpha", 0.5)))
        tr.setdefault("dpace_norm", self.dpace.get("dpace_norm", "valid_tokens"))
        tr.setdefault("selector_weighting", self.dpace.get("selector_weighting", "fixed"))
        tr.setdefault("objective", self.dpace.get("objective", "ce"))

        for k, v in self.speczip.items():
            sz.setdefault(k, v)
        out["profile_id"] = self.profile_id
        out["arch_family"] = self.arch_family
        return out


def resolve_profile_dict(raw: dict[str, Any], profile_name: str | None = None) -> dict[str, Any]:
    if "profiles" in raw:
        profiles = raw["profiles"]
        name = profile_name or raw.get("default_profile")
        if not name or name not in profiles:
            raise KeyError(f"profile {name!r} not found; available: {sorted(profiles)}")
        return copy.deepcopy(profiles[name])
    if profile_name and raw.get("profile_id") != profile_name:
        raise KeyError(f"standalone profile_id {raw.get('profile_id')!r} != requested {profile_name!r}")
    return copy.deepcopy(raw)


def load_model_profile(
    path: str,
    profile_name: str | None = None,
    overrides: list[str] | None = None,
) -> ModelProfile:
    with open(path) as f:
        raw = yaml.safe_load(f)
    selected = resolve_profile_dict(raw, profile_name=profile_name)
    selected = _apply_dotted_overrides(selected, overrides)
    prof = ModelProfile(
        profile_id=str(selected["profile_id"]),
        base_model=str(selected["base_model"]),
        arch_family=str(selected["arch_family"]),
        target=dict(selected.get("target", {})),
        drafter=dict(selected.get("drafter", {})),
        speczip=dict(selected.get("speczip", {})),
        dpace=dict(selected.get("dpace", {})),
        gates=dict(selected.get("gates", {})),
    )
    prof.validate()
    return prof
