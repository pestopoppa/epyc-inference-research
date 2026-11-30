#!/usr/bin/env python3
"""CPU-only smoke test for the DF2 block-16 pipeline: dump format -> trainer step(s) -> D-PACE -> SpecZip 16x ->
model_profile.yaml (Qwen4-27B portable) -> 6 left-padding invariance checks -> HF save -> (optional) GGUF export
round-trip. Tiny synthetic model; no GPU, no network, no installs, no servers.

  <venv>/bin/python smoke_test.py --work <scratch dir> [--roundtrip]

Needs torch, numpy, safetensors, pyyaml (present in /mnt/raid0/llm/venvs/llama-gguf-convert). --roundtrip also
needs gguf + transformers and a `git archive` of the C14 converter (made under --work from the read-only
experimental repo) and the target tokenizer dir; it does NOT need NeMo Automodel.
Exit 0 only if every check passes; prints one JSON line per check.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import df2_dump_format as fmt  # noqa: E402
from df2_model import DF2Config, DF2Drafter  # noqa: E402
from model_profile import load_model_profile  # noqa: E402
from speczip_codec import SpecZipCodec, SpecZipConfig  # noqa: E402
import test_dflash2_prep as prep_tests  # noqa: E402

TINY = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, rms_norm_eps=1e-6, rope_theta=1e7, sliding_window=32, target_hidden_size=64,  # = hidden: drafter shares the target lm_head
            target_layer_ids=[1, 3, 5], block_size=16, mask_token_id=511, conv_kernel_size=2, conv_group_size=16,
            selector_rank=8, selector_top_k=4, vocab_size=512)
RESULTS = []


def ok(name, cond, **kw):
    RESULTS.append(bool(cond))
    print(json.dumps({"check": name, "pass": bool(cond), **kw}), flush=True)


def make_dump(root: str, n_records=6, seed=0) -> str:
    rng = np.random.default_rng(seed)
    d = os.path.join(root, "dump", "shard-0000")
    taps = [t + 1 for t in TINY["target_layer_ids"]]
    w = fmt.ShardWriter(d, TINY["target_hidden_size"], taps, has_final=True, prefix_window=24)
    for i in range(n_records):
        n_prefix, n_comp = int(rng.integers(8, 24)), int(rng.integers(20, 40))
        n = n_prefix + n_comp
        toks = rng.integers(0, 500, n)
        feats = rng.standard_normal((n, len(taps) * TINY["target_hidden_size"])).astype(np.float32)
        final = rng.standard_normal((n, TINY["target_hidden_size"])).astype(np.float32)
        w.add(f"req{i}", toks, feats, n_prefix, final)
    w.close()
    return d


def check_conv_against_ggml_loop():
    """build_dflash2_conv re-derived with explicit loops (ggml ne order) vs the vectorised DF2Conv."""
    from df2_model import DF2Conv
    c = DF2Config(**TINY)
    torch.manual_seed(1)
    conv = DF2Conv(c)
    torch.nn.init.normal_(conv.base_kernel, std=0.5)
    A, B, H = 2, 5, c.hidden_size
    x = torch.randn(A, B, H)
    co = conv.coeffs(torch.randn(A, B, H))
    got = conv.conv(x, co, 1)
    ref = torch.zeros_like(x)
    G, K = H // c.conv_group_size, c.conv_kernel_size
    for a in range(A):
        for b in range(B):
            for tap in range(K):
                if b - tap < 0:
                    continue
                for ch in range(H):
                    wgt = co[a, b, 1, tap, ch // c.conv_group_size] + conv.base_kernel[1, tap, ch]
                    ref[a, b, ch] += wgt * x[a, b - tap, ch]
    ok("conv_matches_ggml_loop", torch.allclose(got, ref, atol=1e-5), max_abs=float((got - ref).abs().max()), groups=G)


def check_block_agnostic():
    c = DF2Config(**TINY)
    torch.manual_seed(0)
    m = DF2Drafter(c, torch.randn(c.vocab_size, c.hidden_size) * 0.02, torch.randn(c.vocab_size, c.hidden_size) * 0.02)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    n_params = sum(p.numel() for p in m.parameters())
    N = 40
    feats = torch.randn(N, len(c.target_layer_ids) * c.target_hidden_size)
    toks = torch.randint(0, 500, (N,))
    anchors = torch.tensor([10, 20])
    h8 = m(feats, toks, anchors, 8)
    h16 = m(feats, toks, anchors, 16)
    ok("block_size_agnostic_shapes", h8.shape == (2, 8, c.hidden_size) and h16.shape == (2, 16, c.hidden_size),
       n_params_same_for_8_and_16=n_params)
    # slot 0..7 outputs change when 8 more MASK rows join the non-causal block: the reason for the curriculum
    ok("noncausal_coupling_visible", not torch.allclose(h8, h16[:, :8], atol=1e-6),
       mean_abs_diff=float((h8 - h16[:, :8]).abs().mean()))
    # context mask: a block never sees context rows at or after its anchor, nor beyond the sliding window
    mask = DF2Drafter.build_mask(N, anchors, 4, c.sliding_window)
    ok("mask_causal_context", (not mask[0, 10:N].any()) and bool(mask[0, :10].all()) and (not mask[4, :20 - 32 if 20 - 32 > 0 else 0].any()))


def check_dpace(work: str, smoke_cfg_path: str):
    """D-PACE two-stage masking, valid_tokens batch-size scaling invariance, detachment, D-PAKL, and CLI flag."""
    torch.manual_seed(7)
    q = torch.rand(5, 15, dtype=torch.float64).clamp(0.02, 0.99)
    valid = torch.ones(5, 15, dtype=torch.bool)
    valid[0, 10:] = False
    valid[1, 3] = False
    valid[2, 12:] = False
    valid[4, :] = False
    max_diff = 0.0
    zero_masked = True
    for mode in ("dpace", "dpace_cum", "dpace_cont"):
        got = DF2Drafter._dpace_weights(q.float(), valid, 0.5, mode)
        want = prep_tests._reference_naive_dpace(q, valid, 0.5, mode).float()
        max_diff = max(max_diff, float((got - want).abs().max()))
        zero_masked = zero_masked and float(got[~valid].abs().max()) == 0.0
    ok("dpace_matches_reference_two_stage_mask", max_diff < 1e-6 and zero_masked, max_abs=max_diff)

    m = prep_tests._make_tiny_model(seed=11, pad_token_id=None, block_size=16)
    torch.manual_seed(12)
    N = 48
    D = len(TINY["target_layer_ids"]) * TINY["target_hidden_size"]
    feats = torch.randn(N, D)
    toks = torch.randint(0, 480, (N,))
    final = torch.randn(N, TINY["hidden_size"])
    a1 = torch.tensor([10, 18, 26], dtype=torch.long)
    a2 = torch.cat([a1, a1], dim=0)
    a4 = torch.cat([a2, a2], dim=0)

    m.zero_grad(set_to_none=True)
    l1, st1 = m.loss(feats, toks, a1, B=16, gamma=7.0, loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens")
    l1.backward()
    g1 = m.model.fc.weight.grad.clone()

    m.zero_grad(set_to_none=True)
    l2, _ = m.loss(feats, toks, a2, B=16, gamma=7.0, loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens")
    l2.backward()
    g2 = m.model.fc.weight.grad.clone()

    m.zero_grad(set_to_none=True)
    l4, _ = m.loss(feats, toks, a4, B=16, gamma=7.0, loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens")
    l4.backward()
    g4 = m.model.fc.weight.grad.clone()

    _, st_anch = m.loss(feats, toks, a1, B=16, gamma=7.0, loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="anchors")

    lg = torch.randn(2, 15, 512, requires_grad=True)
    lab = torch.randint(0, 500, (2, 15))
    vm = torch.ones(2, 15, dtype=torch.bool)
    ce = F.cross_entropy(lg.reshape(-1, 512), lab.reshape(-1), reduction="none").view(2, 15)
    with torch.no_grad():
        W_det = DF2Drafter._dpace_weights(torch.exp(-ce), vm, 0.5, "dpace")
    (g_got,) = torch.autograd.grad((ce * W_det).sum() / vm.float().sum(), lg, retain_graph=True)
    (g_ref,) = torch.autograd.grad((ce * W_det.clone().detach()).sum() / vm.float().sum(), lg)

    q_eh = torch.cat([torch.full((1, 15), 0.95), torch.full((1, 15), 0.05)], dim=0)
    W_eh = DF2Drafter._dpace_weights(q_eh, torch.ones(2, 15, dtype=torch.bool), 0.5, "dpace")
    prop_ratio = float(W_eh[0].sum() / W_eh[1].sum())

    ok(
        "dpace_valid_tokens_batch_invariance_and_detachment",
        torch.allclose(l1, l2, atol=2e-5)
        and torch.allclose(l1, l4, atol=2e-5)
        and torch.allclose(g1, g2, atol=2e-5)
        and torch.allclose(g1, g4, atol=2e-5)
        and torch.allclose(g_got, g_ref, atol=1e-7)
        and prop_ratio > 10.0
        and (st_anch["main"] / max(st1["main"], 1e-6)) > 10.0,
        loss_1x=float(l1),
        loss_4x=float(l4),
        anchors_over_valid_tokens_scale=round(st_anch["main"] / max(st1["main"], 1e-6), 2),
        easy_hard_weight_ratio=round(prop_ratio, 2),
    )

    # D-PAKL finite backward + train_df2 CLI flag smoke.
    m.zero_grad(set_to_none=True)
    lkl, st_kl = m.loss(
        feats, toks, a1, B=16, gamma=7.0, final=final,
        objective="kl", loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens",
    )
    lkl.backward()
    import train_df2
    rc_dp = train_df2.main([
        "--config", smoke_cfg_path,
        "--loss-weighting", "dpace",
        "--dpace-alpha", "0.5",
        "--dpace-norm", "valid_tokens",
        "--override", f"output.dir={os.path.join(work, 'train-dpace')}",
        "--max-steps", "1",
    ])
    ok(
        "dpace_dpakl_and_cli_step",
        bool(torch.isfinite(lkl))
        and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        and rc_dp == 0,
        dpakl_main=st_kl["main"],
        w_mean=st_kl["w_mean"],
    )

    # Fixed weighting bit-exactness check vs manual formula.
    with torch.no_grad():
        lf, stf = m.loss(feats, toks, a1, B=16, gamma=7.0, loss_weighting="fixed")
        h = m.forward(feats, toks, a1, B=16)
        j = torch.arange(1, 16)
        lab_idx = a1[:, None] + j[None]
        v = lab_idx < N
        w = torch.exp(-(j - 1).float() / 7.0)
        Wf = (w[None] * v).float()
        ce_f = F.cross_entropy(m.logits(h[:, 1:]).float().reshape(-1, 512), toks[lab_idx.clamp(max=N - 1)].reshape(-1), reduction="none").view_as(Wf)
        want_main = float((ce_f * Wf).sum() / Wf.sum().clamp(min=1e-6))
    ok("dpace_fixed_weighting_bit_exact", abs(stf["main"] - want_main) < 1e-6, diff=abs(stf["main"] - want_main))


def check_speczip(work: str):
    """SpecZip 16x PCA-RWF compression ratio, cosine roundtrip, fc.bias=False centering, fold & shard train."""
    X = prep_tests._make_low_rank_hidden(n_tokens=1024, dim=512, rank=80, seed=42, n_outliers=2)
    codec = SpecZipCodec.fit(X, SpecZipConfig(target_ratio=16.0, basis_mode="mean_in_subspace", escape_frac=0.002))
    enc = codec.encode(X, compute_metrics=True)
    m = enc.metrics
    assert m is not None
    sz_dir = os.path.join(work, "codec-save")
    codec.save(sz_dir)
    reloaded = SpecZipCodec.load(sz_dir)
    dec_exact = bool(np.array_equal(codec.decode(enc), reloaded.decode(enc)))
    decomp_err = abs(m.nmse_non_escaped - (m.e_perp_non_escaped + m.e_q_non_escaped))
    ok(
        "speczip_16x_ratio_cosine_and_error_decomp",
        m.compression_ratio >= 16.0 and m.cosine_sim_mean >= 0.99 and decomp_err < 1e-6 and m.escape_count >= 2 and dec_exact,
        compression_ratio=round(m.compression_ratio, 3),
        cosine_sim_mean=round(m.cosine_sim_mean, 6),
        nmse=round(m.nmse, 6),
        e_perp=round(m.e_perp, 6),
        e_q=round(m.e_q, 6),
        decomp_err=decomp_err,
    )

    D = len(TINY["target_layer_ids"]) * TINY["target_hidden_size"]
    X_tiny = prep_tests._make_low_rank_hidden(n_tokens=512, dim=D, rank=40, seed=9, n_outliers=1)
    c_mis = SpecZipCodec.fit(X_tiny, SpecZipConfig(target_ratio=16.0, basis_mode="mean_in_subspace", escape_frac=0.002))
    c_ctr = SpecZipCodec.fit(X_tiny, SpecZipConfig(target_ratio=16.0, basis_mode="centered", escape_frac=0.002))
    ok(
        "speczip_fc_bias_false_centering_resolved",
        c_mis.residual_mean_norm < 1e-5 and c_ctr.residual_mean_norm > 1.0,
        mean_in_subspace_res_norm=c_mis.residual_mean_norm,
        centered_res_norm=round(c_ctr.residual_mean_norm, 4),
    )

    model = prep_tests._make_tiny_model(seed=5, pad_token_id=None, block_size=8)
    enc_t = c_mis.encode(X_tiny[:40], compute_metrics=True)
    x_hat_t = c_mis.decode_torch(enc_t)
    y_hat, esc_idx, esc_f32 = c_mis.unpack_coeffs_torch(enc_t)
    toks = torch.randint(0, 480, (40,))
    anchors = torch.tensor([10, 22], dtype=torch.long)
    with torch.no_grad():
        h_dec = model.forward(x_hat_t, toks, anchors, B=8)
        h_dir = model.forward_from_speczip(c_mis, y_hat, toks, anchors, B=8, esc_indices=esc_idx, esc_feats=esc_f32)
    dir_diff = float((h_dir - h_dec).abs().max())

    W = model.model.fc.weight.detach().float()
    w_folded, res_bias = c_mis.fold_fc_weight(W)
    X_t = torch.from_numpy(X_tiny[:40])
    mu_t = torch.from_numpy(c_mis.mu)
    B_t = torch.from_numpy(c_mis.basis)
    x_proj = mu_t[None, :] + ((X_t - mu_t[None, :]) @ B_t) @ B_t.T
    fold_diff = float((X_t @ w_folded.T - x_proj @ W.T).abs().max())
    ok(
        "speczip_direct_code_and_fold_equivalence",
        dir_diff < 1e-4 and fold_diff < 1e-4 and float(res_bias.abs().max()) < 1e-5,
        direct_code_max_abs=dir_diff,
        fold_max_abs=fold_diff,
        residual_bias_max_abs=float(res_bias.abs().max()),
    )

    # Full df2-speczip-v1 shard lifecycle + train_df2 --speczip-direct --fold-speczip-on-save.
    import yaml
    import train_df2
    sz_root = os.path.join(work, "sz-dump")
    sz_shard = os.path.join(sz_root, "shard-0000")
    taps = [t + 1 for t in TINY["target_layer_ids"]]
    sw = fmt.SpecZipShardWriter(sz_shard, TINY["target_hidden_size"], taps, c_mis, has_final=True, prefix_window=16)
    rng = np.random.default_rng(1)
    for i in range(8):
        off = i * 64
        sw.add(f"sz{i}", rng.integers(0, 480, 64), X_tiny[off : off + 64], 16, rng.standard_normal((64, TINY["hidden_size"])).astype(np.float32))
    sz_m = sw.close()
    e_unsealed = fmt.check(sz_shard)
    fmt.seal(sz_shard)
    e_sealed = fmt.check(sz_shard)
    cfg_p = os.path.join(work, "sz-train.yaml")
    out_sz = os.path.join(work, "sz-train-out")
    with open(cfg_p, "w") as f:
        yaml.safe_dump({
            "model": {"init_dir": None, "synthetic_config": TINY, "random_init_seed": 3},
            "frozen": {"synthetic": True, "seed": 2},
            "data": {"root": sz_root, "glob": "shard-*"},
            "train": {
                "device": "cpu", "dtype": "f32", "seed": 1, "block_size": 8,
                "loss_gamma": 7.0, "objective": "ce", "selector_weight": 0.1,
                "lr": 1e-3, "warmup_steps": 1, "cosine": False, "betas": [0.9, 0.95],
                "weight_decay": 0.0, "grad_clip": 1.0, "anchors_per_record": 4,
                "max_rows": 64, "grad_accum": 1, "steps": 2, "log_every": 1,
            },
            "output": {"dir": out_sz},
        }, f)
    rc_sz = train_df2.main([
        "--config", cfg_p, "--loss-weighting", "dpace", "--dpace-norm", "valid_tokens",
        "--speczip-direct", "--fold-speczip-on-save",
    ])
    with open(os.path.join(out_sz, "state.json")) as fs:
        st_sz = json.load(fs)
    ok(
        "speczip_shard_roundtrip_and_train_step",
        sz_m["compression_ratio"] >= 16.0
        and not e_unsealed and not e_sealed
        and rc_sz == 0
        and st_sz.get("speczip_folded") is True
        and st_sz.get("speczip_residual_bias_max_abs", 1.0) < 1e-5,
        shard_ratio=round(sz_m["compression_ratio"], 3),
        shard_cosine=round(sz_m["cosine_sim_mean"], 6),
    )


def check_model_profile():
    prof_path = os.path.join(HERE, "model_profile.yaml")
    p38 = load_model_profile(prof_path, "qwen38_27b")
    pfn = load_model_profile(prof_path, "qwen38_flash_next")
    p4 = load_model_profile(prof_path, "qwen4_27b")
    rejected_bad = False
    try:
        load_model_profile(prof_path, "qwen4_27b", overrides=["speczip.basis_mode=centered"])
    except ValueError:
        rejected_bad = True
    p4_tiny = load_model_profile(
        prof_path, "qwen4_27b",
        overrides=[
            "target.num_layers=8", "target.hidden_size=64", "target.vocab_size=512",
            "target.target_layer_ids=[1, 3, 5]", "target.mask_token_id=511", "target.pad_token_id=510",
            "drafter.hidden_size=64", "drafter.intermediate_size=128", "drafter.num_hidden_layers=2",
            "drafter.num_attention_heads=4", "drafter.num_key_value_heads=2", "drafter.head_dim=16",
            "drafter.selector_rank=8", "drafter.selector_top_k=4",
        ],
    )
    import train_df2
    cfg = p4_tiny.apply_to_train_cfg({"model": {"random_init_seed": 7}, "frozen": {"synthetic": True, "seed": 3}, "train": {"block_size": 16}})
    m4 = train_df2.build_model(cfg, torch.device("cpu"), torch.float32)
    ok(
        "model_profile_qwen4_zero_rewrite",
        p38.tap_layer_input_ids() == [6, 20, 34, 48, 62]
        and pfn.tap_layer_input_ids() == [6, 16, 26, 36, 46]
        and pfn.target["hc_streams"] == 4
        and p4.arch_family == "qwen4"
        and rejected_bad
        and m4.config.pad_token_id == 510
        and cfg["train"]["dpace_norm"] == "valid_tokens",
        profiles=[p38.profile_id, pfn.profile_id, p4.profile_id],
    )


def check_left_padding_invariance():
    """Run all 6 left-padding invariance tests (ported from microsoft/llm-looping tests/test_padding.py)."""
    suite_cls = prep_tests.TestLeftPaddingInvariance
    test_methods = [
        ("left_pad_1_initializer_forwards_pad_and_profile", "test_1_initializer_forwards_padding_and_dpace_config"),
        ("left_pad_2_logits_ignore_padding_and_batch_neighbors", "test_2_logits_ignore_left_padding_and_batch_neighbors"),
        ("left_pad_3_loss_and_gradients_ignore_padding", "test_3_loss_and_gradients_ignore_left_padding"),
        ("left_pad_4_completion_targets_exclude_prefix_and_pad", "test_4_completion_targets_and_loss_mask_exclude_prefix_and_pad"),
        ("left_pad_5_full_sequence_and_padded_anchors_ignore_padding", "test_5_full_sequence_and_padded_anchors_never_predict_from_padding"),
        ("left_pad_6_greedy_draft_ignores_leading_padding", "test_6_greedy_draft_ignores_leading_padding"),
    ]
    for check_name, method_name in test_methods:
        tc = suite_cls(method_name)
        passed = True
        err = ""
        try:
            tc.setUp()
            getattr(tc, method_name)()
        except Exception as exc:  # noqa: BLE001
            passed = False
            err = f"{type(exc).__name__}: {exc}"
        ok(check_name, passed, **({"error": err} if err else {}))


def run_train(work: str, steps: int) -> tuple[str, str]:
    import yaml
    out = os.path.join(work, "train-out")
    cfg = {"model": {"init_dir": None, "synthetic_config": TINY, "random_init_seed": 7},
           "frozen": {"synthetic": True, "seed": 3},
           "data": {"root": os.path.join(work, "dump"), "glob": "shard-*"},
           "train": {"device": "cpu", "dtype": "f32", "seed": 1, "block_size": 16,
                     "block_curriculum": [{"until_frac": 0.5, "sizes": [8, 16], "probs": [0.5, 0.5]}],
                     "loss_gamma": 7.0, "gamma_scales_with_block": True, "objective": "ce", "selector_weight": 0.1,
                     "lr": 1e-3, "warmup_steps": 1, "cosine": True, "betas": [0.9, 0.95], "weight_decay": 0.0,
                     "grad_clip": 1.0, "anchors_per_record": 6, "max_rows": 48, "grad_accum": 2, "steps": steps,
                     "log_every": 1},
           "output": {"dir": out}}
    p = os.path.join(work, "smoke.yaml")
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f)
    import train_df2
    rc = train_df2.main(["--config", p])
    with open(os.path.join(out, "train_log.jsonl")) as fl:
        log = [json.loads(l) for l in fl]
    ok("train_steps_finite", rc == 0 and len(log) == steps and all(np.isfinite(r["loss"]) for r in log),
       first=log[0], last=log[-1])
    ok("curriculum_used_both_sizes", {r["B"] for r in log} >= {8, 16} or steps < 4, sizes=sorted({r["B"] for r in log}))
    with open(os.path.join(out, "config.json")) as fc:
        hf = json.load(fc)
    ok("saved_hf_block16", hf["dflash_config"]["block_size"] == 16 and os.path.getsize(os.path.join(out, "model.safetensors")) > 0)
    # KL arm wiring on the same dump (final.bf16 present)
    rc2 = train_df2.main(["--config", p, "--override", "train.objective=kl", "--override", f"output.dir={out}-kl",
                          "--max-steps", "1"])
    ok("kl_arm_one_step", rc2 == 0)
    # rolling-shard resume: warm-start weights + optimizer state + global step from the previous run
    rc3 = train_df2.main(["--config", p, "--override", f"model.init_dir={out}", "--override", f"train.resume_from={out}",
                          "--override", f"train.total_steps={steps + 2}", "--override", f"output.dir={out}-resume",
                          "--max-steps", "2"])
    with open(os.path.join(out + "-resume", "state.json")) as fs:
        st = json.load(fs)
    ok("rolling_resume", rc3 == 0 and st["global_step"] == steps + 2, global_step=st["global_step"])
    return out, p


def roundtrip(work: str, hf_out: str) -> None:
    """HF (trained, block 16) -> C14 convert_hf_to_gguf.py -> GGUF -> gguf_to_hf -> tensors equal; verify_drafter_gguf."""
    conv = os.path.join(work, "c14-convert")
    if not os.path.exists(os.path.join(conv, "convert_hf_to_gguf.py")):
        os.makedirs(conv, exist_ok=True)
        a = subprocess.run(["git", "-C", "/mnt/raid0/llm/llama.cpp-experimental", "archive", "eee3da838",
                            "convert_hf_to_gguf.py", "conversion", "gguf-py"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", conv], input=a.stdout, check=True)
    tgt_src = "/mnt/raid0/llm/models/turboderp/Qwen3.8-27B-exl3-4.00bpw"
    tgt = os.path.join(work, "fake-target")
    os.makedirs(tgt, exist_ok=True)
    for f in os.listdir(tgt_src):
        if f.endswith((".json", ".txt", ".jinja", ".model")) and f != "config.json":
            shutil.copy(os.path.join(tgt_src, f), tgt)
    tc = json.load(open(os.path.join(tgt_src, "config.json")))
    tc["hidden_size"] = TINY["target_hidden_size"]
    if "text_config" in tc:
        tc["text_config"]["hidden_size"] = TINY["target_hidden_size"]
    json.dump(tc, open(os.path.join(tgt, "config.json"), "w"))
    hf = json.load(open(os.path.join(hf_out, "config.json")))
    hf.update(architectures=["DFlash2DraftModel"], model_type="qwen3", max_position_embeddings=4096,
              use_sliding_window=True, sliding_window=TINY["sliding_window"],
              layer_types=["sliding_attention"] * TINY["num_hidden_layers"], tie_word_embeddings=False)
    # the converter writes the TARGET tokenizer and asserts vocab_size covers it; the tiny codebooks stay 512 rows
    hf["vocab_size"] = (tc.get("text_config") or tc).get("vocab_size", 248320)
    json.dump(hf, open(os.path.join(hf_out, "config.json"), "w"))
    g1 = os.path.join(work, "rt-1.gguf")
    env = dict(os.environ, PYTHONPATH=os.path.join(conv, "gguf-py"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    r = subprocess.run([sys.executable, os.path.join(conv, "convert_hf_to_gguf.py"), hf_out, "--target-model-dir", tgt,
                        "--outtype", "f32", "--outfile", g1], capture_output=True, text=True, env=env)
    ok("c14_converter_accepts_block16", r.returncode == 0, tail=r.stderr[-600:] if r.returncode else "")
    if r.returncode:
        return
    sys.path.insert(0, os.path.join(conv, "gguf-py"))
    import gguf_to_hf
    import verify_drafter_gguf
    hf2 = os.path.join(work, "rt-hf")
    gguf_to_hf.main([g1, hf2])
    from safetensors.torch import load_file
    a, b = load_file(os.path.join(hf_out, "model.safetensors")), load_file(os.path.join(hf2, "model.safetensors"))
    same = set(a) == set(b) and all(torch.equal(a[k].float(), b[k].float()) for k in a)
    ok("hf_gguf_hf_roundtrip_exact", same, n_tensors=len(a), missing=sorted(set(a) ^ set(b))[:6])
    c2 = json.load(open(os.path.join(hf2, "config.json")))
    ok("roundtrip_config", c2["dflash_config"]["block_size"] == 16 and
       c2["dflash_config"]["target_layer_ids"] == TINY["target_layer_ids"], dflash_config=c2["dflash_config"])
    errs = verify_drafter_gguf.check(g1, 16, None)
    ok("verify_drafter_gguf_block16", not errs, errors=errs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--roundtrip", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.work):
        shutil.rmtree(a.work)
    os.makedirs(a.work)
    torch.set_num_threads(4)
    d = make_dump(a.work)
    ok("dump_check_unsealed", fmt.check(d) == [])
    fmt.seal(d)
    ok("dump_check_sealed", fmt.check(d) == [])
    s = fmt.Shard(d)
    r0 = s.record(0)
    ok("dump_record_shapes", r0["feats"].shape[1] == 3 * TINY["target_hidden_size"] and r0["final"].shape[1] == TINY["hidden_size"])
    x = np.array([1.0, -2.5, 3.14159, 1e-8, 65504.0, 1e30], np.float32)
    ok("bf16_roundtrip_rel_err", np.allclose(fmt.bf16_to_f32(fmt.f32_to_bf16(x)), x, rtol=8e-3))
    with open(os.path.join(d, "tokens.i32"), "r+b") as f:
        f.write(b"\xff\xff\xff\xff")
    ok("dump_tamper_detected", any("sha256" in e for e in fmt.check(d)))
    fmt.seal(d)
    check_conv_against_ggml_loop()
    check_block_agnostic()
    out, smoke_cfg_path = run_train(a.work, a.steps)
    check_dpace(a.work, smoke_cfg_path)
    check_speczip(a.work)
    check_model_profile()
    check_left_padding_invariance()
    if a.roundtrip:
        roundtrip(a.work, out)
    print(json.dumps({"smoke": "PASS" if all(RESULTS) else "FAIL", "checks": len(RESULTS), "failed": RESULTS.count(False)}))
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
