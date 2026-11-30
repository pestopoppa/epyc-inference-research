#!/usr/bin/env python3
"""Offline-feature DFlash2 trainer (reference implementation and fallback for NeMo Automodel train_dflash2).

Reads df2-feat-v1 or SpecZip 16x df2-speczip-v1 shards (df2_dump_format.py), warm-starts the drafter from an HF dir
(gguf_to_hf.py output or the z-lab bf16 repo), trains with the block-size curriculum and fixed or D-PACE/D-PAKL loss
from the YAML config (optionally parameterized by model_profile.yaml for zero-rewrite Qwen4-27B portability), and
writes an HF dir (model.safetensors + config.json with dflash_config.block_size = train.block_size) that
export_gguf.sh converts with convert_hf_to_gguf.py.

  train_df2.py --config train_block16.yaml [--profile model_profile.yaml --profile-name qwen38_27b]
               [--loss-weighting fixed|dpace|dpace_cum|dpace_cont] [--dpace-alpha 0.5]
               [--dpace-norm valid_tokens|anchors|sum_w] [--selector-weighting fixed|match]
               [--speczip-direct] [--fold-speczip-on-save]
               [--override key=value ...] [--max-steps N] [--device cpu]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from df2_dump_format import Shard  # noqa: E402
from df2_model import DF2Config, DF2Drafter  # noqa: E402
from model_profile import load_model_profile  # noqa: E402


def load_cfg(
    path: str,
    overrides: list[str],
    profile_path: str | None = None,
    profile_name: str | None = None,
) -> dict:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f)
    prof_file = profile_path or cfg.get("profile")
    prof_sel = profile_name or cfg.get("profile_name")
    if prof_file:
        if not os.path.isabs(prof_file) and not os.path.exists(prof_file):
            cand = os.path.join(os.path.dirname(os.path.abspath(path)), prof_file)
            if os.path.exists(cand):
                prof_file = cand
        prof = load_model_profile(prof_file, profile_name=prof_sel)
        cfg = prof.apply_to_train_cfg(cfg)
    for o in overrides:
        k, v = o.split("=", 1)
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    return cfg


def load_frozen(cfg: dict, c: DF2Config, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Target token_embd and output, frozen. Source: the target GGUF (dequantized) or synthetic for the smoke."""
    fz = cfg["frozen"]
    if fz.get("synthetic"):
        g = torch.Generator().manual_seed(int(fz.get("seed", 0)))
        e = torch.randn(c.vocab_size, c.hidden_size, generator=g) * 0.02
        o = torch.randn(c.vocab_size, c.hidden_size, generator=g) * 0.02
        return e.to(dtype), o.to(dtype)
    import gguf
    from gguf_to_hf import tensor_f32
    r = gguf.GGUFReader(fz["target_gguf"])
    by = {t.name: t for t in r.tensors}
    e = torch.from_numpy(tensor_f32(by["token_embd.weight"]).copy())
    o = torch.from_numpy(tensor_f32(by.get("output.weight", by["token_embd.weight"])).copy())
    return e.to(dtype), o.to(dtype)


def build_model(cfg: dict, device, dtype) -> DF2Drafter:
    m = cfg["model"]
    if m.get("synthetic_config"):
        c = DF2Config(**m["synthetic_config"])
    else:
        c = DF2Config.from_hf(json.load(open(os.path.join(m["init_dir"], "config.json"))))
    if m.get("pad_token_id") is not None and c.pad_token_id is None:
        c.pad_token_id = int(m["pad_token_id"])
    c.block_size = int(cfg["train"]["block_size"])
    emb, out = load_frozen(cfg, c, dtype)
    model = DF2Drafter(c, emb, out)
    if m.get("init_dir") and os.path.exists(os.path.join(m["init_dir"], "model.safetensors")):
        from safetensors.torch import load_file
        sd = load_file(os.path.join(m["init_dir"], "model.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or missing:
            raise SystemExit(f"warm-start mismatch: missing={missing} unexpected={unexpected}")
    elif m.get("random_init_seed") is not None:
        torch.manual_seed(int(m["random_init_seed"]))
        for n, p in model.named_parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, std=0.02)
            elif "base_kernel" in n:
                torch.nn.init.zeros_(p)
                with torch.no_grad():
                    p.view(2, -1, p.shape[-1])[:, 0] = 1.0   # identity tap 0 so the conv starts as a pass-through
    return model.to(device=device, dtype=dtype)


def block_size_for_step(cfg: dict, step: int, total: int) -> int:
    cur = cfg["train"].get("block_curriculum") or []
    frac = step / max(1, total)
    for stage in cur:
        if frac < float(stage["until_frac"]):
            sizes, probs = stage["sizes"], stage["probs"]
            return int(random.choices(sizes, weights=probs, k=1)[0])
    return int(cfg["train"]["block_size"])


def iter_batches(shard_dirs: list[str], anchors_per_record: int, max_rows: int, seed: int):
    """Yield (feats, tokens, final|None, anchor_rows) per record; anchors sampled from the completion region.
    Supports both df2-feat-v1 and df2-speczip-v1 shards transparently (decodes per record when compressed)."""
    rng = random.Random(seed)
    shards = [Shard(d) for d in shard_dirs]
    order = [(si, ri) for si, s in enumerate(shards) for ri in range(len(s.records))]
    while True:
        rng.shuffle(order)
        for si, ri in order:
            r = shards[si].record(ri)
            n = len(r["tokens"])
            s0 = max(0, n - max_rows)
            ls = max(r["loss_start"] - s0, 0)
            cand = list(range(max(ls, 1), n - s0 - 1))     # row indices in the CROPPED record
            if not cand:
                continue
            anchors = sorted(rng.sample(cand, min(anchors_per_record, len(cand))))
            yield (torch.from_numpy(r["feats"][s0:]), torch.from_numpy(r["tokens"][s0:].astype(np.int64)),
                   torch.from_numpy(r["final"][s0:]) if "final" in r else None, torch.tensor(anchors))


def iter_batches_speczip(shard_dirs: list[str], anchors_per_record: int, max_rows: int, seed: int):
    """Yield (feats|None, tokens, final|None, anchor_rows, speczip_pkg|None) per record.
    For df2-speczip-v1 shards, yields packed SpecZipEncoded + codec so DF2Drafter runs direct-on-code."""
    rng = random.Random(seed)
    shards = [Shard(d) for d in shard_dirs]
    order = [(si, ri) for si, s in enumerate(shards) for ri in range(len(s.records))]
    while True:
        rng.shuffle(order)
        for si, ri in order:
            sh = shards[si]
            if sh.is_speczip:
                r = sh.record_speczip(ri)
                n = len(r["tokens"])
                s0 = max(0, n - max_rows)
                ls = max(r["loss_start"] - s0, 0)
                cand = list(range(max(ls, 1), n - s0 - 1))
                if not cand:
                    continue
                anchors = sorted(rng.sample(cand, min(anchors_per_record, len(cand))))
                enc = r["encoded"].slice_rows(s0, n)
                yield (
                    None,
                    torch.from_numpy(r["tokens"][s0:].astype(np.int64)),
                    torch.from_numpy(r["final"][s0:]) if "final" in r else None,
                    torch.tensor(anchors),
                    {"codec": sh.codec, "encoded": enc},
                )
            else:
                r = sh.record(ri)
                n = len(r["tokens"])
                s0 = max(0, n - max_rows)
                ls = max(r["loss_start"] - s0, 0)
                cand = list(range(max(ls, 1), n - s0 - 1))
                if not cand:
                    continue
                anchors = sorted(rng.sample(cand, min(anchors_per_record, len(cand))))
                yield (
                    torch.from_numpy(r["feats"][s0:]),
                    torch.from_numpy(r["tokens"][s0:].astype(np.int64)),
                    torch.from_numpy(r["final"][s0:]) if "final" in r else None,
                    torch.tensor(anchors),
                    None,
                )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default=None, help="Optional model_profile.yaml path for Qwen3.8/Qwen4 portability")
    ap.add_argument("--profile-name", default=None, help="Profile key inside model_profile.yaml (e.g. qwen4_27b)")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--loss-weighting", choices=("fixed", "dpace", "dpace_cum", "dpace_cont"), default=None)
    ap.add_argument("--dpace-alpha", type=float, default=None)
    ap.add_argument("--dpace-norm", choices=("valid_tokens", "anchors", "sum_w"), default=None)
    ap.add_argument("--selector-weighting", choices=("fixed", "match"), default=None)
    ap.add_argument("--speczip-direct", action="store_true", help="Train directly on unpacked SpecZip PCA codes")
    ap.add_argument("--fold-speczip-on-save", action="store_true", help="Fold W <- (W B) B^T into fc.weight on export")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config, a.override, profile_path=a.profile, profile_name=a.profile_name)
    tr = cfg["train"]
    if a.loss_weighting is not None:
        tr["loss_weighting"] = a.loss_weighting
    if a.dpace_alpha is not None:
        tr["dpace_alpha"] = a.dpace_alpha
    if a.dpace_norm is not None:
        tr["dpace_norm"] = a.dpace_norm
    if a.selector_weighting is not None:
        tr["selector_weighting"] = a.selector_weighting

    loss_weighting = str(tr.get("loss_weighting", "fixed"))
    dpace_alpha = float(tr.get("dpace_alpha", 0.5))
    dpace_norm = str(tr.get("dpace_norm", "valid_tokens"))
    selector_weighting = str(tr.get("selector_weighting", "fixed"))
    sz_cfg = cfg.get("speczip") or {}
    speczip_direct = bool(a.speczip_direct or sz_cfg.get("direct_on_code", False))
    fold_on_save = bool(a.fold_speczip_on_save or sz_cfg.get("fold_fc_on_export", False))

    device = torch.device(a.device or tr.get("device", "cuda"))
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[tr.get("dtype", "bf16")]
    random.seed(tr["seed"]); torch.manual_seed(tr["seed"])

    model = build_model(cfg, device, dtype)
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tr["lr"]), betas=tuple(tr.get("betas", [0.9, 0.95])),
                            weight_decay=float(tr.get("weight_decay", 0.0)))
    steps = int(a.max_steps or tr["steps"])
    total = int(tr.get("total_steps") or steps)      # global schedule length across rolling shards
    warm = int(tr.get("warmup_steps", 0))
    start = 0
    res = tr.get("resume_from")                      # rolling shards: previous run's output dir
    if res:
        st0 = json.load(open(os.path.join(res, "state.json")))
        opt.load_state_dict(torch.load(os.path.join(res, "optimizer.pt"), map_location=device))
        start = int(st0["global_step"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + start + 1) / max(1, warm)) *
                                              (0.5 * (1 + math.cos(math.pi * min(1.0, (s + start) / max(1, total))))
                                               if tr.get("cosine", True) else 1.0))
    shard_dirs = sorted(glob.glob(os.path.join(cfg["data"]["root"], cfg["data"].get("glob", "shard-*"))))
    if not shard_dirs:
        raise SystemExit(f"no shards under {cfg['data']['root']}")
    if speczip_direct:
        it = iter_batches_speczip(shard_dirs, int(tr["anchors_per_record"]), int(tr["max_rows"]), int(tr["seed"]))
    else:
        it = iter_batches(shard_dirs, int(tr["anchors_per_record"]), int(tr["max_rows"]), int(tr["seed"]))
    active_codec = None
    for sd in shard_dirs:
        sh = Shard(sd)
        if sh.is_speczip:
            active_codec = sh.codec
            break

    out_dir = cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    accum = int(tr.get("grad_accum", 1))
    model.train()
    t0 = time.time()
    for step in range(steps):
        B = block_size_for_step(cfg, start + step, total)
        opt.zero_grad(set_to_none=True)
        stats_acc = {}
        for _ in range(accum):
            if speczip_direct:
                feats, toks, final, anchors, sz_pkg = next(it)
            else:
                feats, toks, final, anchors = next(it)
                sz_pkg = None
            gamma = float(tr["loss_gamma"]) * (B / int(tr["block_size"]) if tr.get("gamma_scales_with_block") else 1.0)
            sz_inputs = None
            if sz_pkg is not None:
                codec = sz_pkg["codec"]
                y_hat, esc_idx, esc_f32 = codec.unpack_coeffs_torch(sz_pkg["encoded"], device=device, dtype=dtype)
                sz_inputs = {"codec": codec, "y_hat": y_hat, "esc_indices": esc_idx, "esc_feats": esc_f32}
            loss, st = model.loss(
                None if feats is None else feats.to(device, dtype),
                toks.to(device),
                anchors.to(device),
                B,
                gamma=gamma,
                final=None if final is None else final.to(device, dtype),
                objective=tr["objective"],
                selector_weight=float(tr["selector_weight"]),
                loss_weighting=loss_weighting,
                dpace_alpha=dpace_alpha,
                dpace_norm=dpace_norm,
                selector_weighting=selector_weighting,
                speczip_inputs=sz_inputs,
            )
            (loss / accum).backward()
            for k, v in st.items():
                stats_acc[k] = stats_acc.get(k, 0.0) + v / accum
        gn = torch.nn.utils.clip_grad_norm_(params, float(tr.get("grad_clip", 1.0)))
        opt.step(); sched.step()
        rec = {"step": start + step, "B": B, "loss": float(loss), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
               "loss_weighting": loss_weighting, "dpace_norm": dpace_norm,
               "elapsed_s": round(time.time() - t0, 2), **stats_acc}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if not math.isfinite(rec["loss"]) or not math.isfinite(rec["grad_norm"]):
            raise SystemExit(f"non-finite at step {step}: {rec}")
        if step % int(tr.get("log_every", 50)) == 0 or step == steps - 1:
            print(json.dumps(rec), flush=True)
    log.close()

    folded_info = {}
    if fold_on_save and active_codec is not None:
        res_bias = model.fold_speczip_fc(active_codec)
        folded_info = {
            "speczip_folded": True,
            "speczip_basis_mode": active_codec.cfg.basis_mode,
            "speczip_residual_bias_max_abs": float(res_bias.abs().max()),
        }

    save_hf(model, cfg, out_dir)
    torch.save(opt.state_dict(), os.path.join(out_dir, "optimizer.pt"))
    state = {"global_step": start + steps, "shards": shard_dirs, "loss_weighting": loss_weighting,
             "dpace_norm": dpace_norm, **folded_info}
    with open(os.path.join(out_dir, "state.json"), "w") as fs:
        json.dump(state, fs)
    return 0


def save_hf(model: DF2Drafter, cfg: dict, out_dir: str) -> None:
    from safetensors.torch import save_file
    c = model.config
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()
          if k not in ("tok_embd", "lm_head")}
    save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    init_cfg = os.path.join(cfg["model"].get("init_dir") or "", "config.json")
    hf = json.load(open(init_cfg)) if os.path.exists(init_cfg) else {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": c.hidden_size,
        "intermediate_size": c.intermediate_size, "num_hidden_layers": c.num_hidden_layers,
        "num_attention_heads": c.num_attention_heads, "num_key_value_heads": c.num_key_value_heads,
        "head_dim": c.head_dim, "rms_norm_eps": c.rms_norm_eps, "rope_theta": c.rope_theta,
        "vocab_size": c.vocab_size, "target_hidden_size": c.target_hidden_size, "has_embed_tokens": False,
        "dflash_config": {}}
    hf["dflash_config"].update(block_size=c.block_size, mask_token_id=c.mask_token_id,
                               target_layer_ids=c.target_layer_ids, conv_kernel_size=c.conv_kernel_size,
                               conv_group_size=c.conv_group_size, selector_rank=c.selector_rank,
                               selector_top_k=c.selector_top_k)
    with open(os.path.join(out_dir, "config.json"), "w") as fc:
        json.dump(hf, fc, indent=1)


if __name__ == "__main__":
    sys.exit(main())
