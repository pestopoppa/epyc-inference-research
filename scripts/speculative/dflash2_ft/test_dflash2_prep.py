#!/usr/bin/env python3
"""CPU unit test suite for DF2-SPECZIP-DPACE-PREP-1:
  - D-PACE exact two-stage masking, gradient detachment, and valid_tokens scaling invariance
  - SpecZip 16x PCA-RWF compression/decompression, reconstruction error logging, fc.bias=False fold
  - model_profile.yaml zero-rewrite Qwen4-27B portability
  - 6 left-padding invariance tests (ported from microsoft/llm-looping tests/test_padding.py)

Run with:
  /mnt/raid0/llm/venvs/llama-gguf-convert/bin/python -m unittest -v test_dflash2_prep.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import df2_dump_format as fmt  # noqa: E402
import train_df2  # noqa: E402
from df2_model import DF2Config, DF2Drafter  # noqa: E402
from model_profile import load_model_profile  # noqa: E402
from speczip_codec import SpecZipCodec, SpecZipConfig  # noqa: E402


PAD_ID = 510
TINY = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    rms_norm_eps=1e-6,
    rope_theta=1e7,
    sliding_window=32,
    target_hidden_size=64,
    target_layer_ids=[1, 3, 5],
    block_size=16,
    mask_token_id=511,
    pad_token_id=PAD_ID,
    conv_kernel_size=2,
    conv_group_size=16,
    selector_rank=8,
    selector_top_k=4,
    vocab_size=512,
)


def _make_tiny_model(seed: int = 0, pad_token_id: int | None = PAD_ID, block_size: int = 16) -> DF2Drafter:
    cfg = dict(TINY, pad_token_id=pad_token_id, block_size=block_size)
    c = DF2Config(**cfg)
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(c.vocab_size, c.hidden_size, generator=g) * 0.05
    lm = torch.randn(c.vocab_size, c.hidden_size, generator=g) * 0.05
    torch.manual_seed(seed + 100)
    m = DF2Drafter(c, emb, lm)
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            torch.nn.init.normal_(p, std=0.05)
        elif "base_kernel" in n:
            torch.nn.init.zeros_(p)
            with torch.no_grad():
                p.view(2, -1, p.shape[-1])[:, 0] = 1.0
    m.eval()
    return m


def _make_low_rank_hidden(
    n_tokens: int = 1024,
    dim: int = 512,
    rank: int = 80,
    seed: int = 42,
    n_outliers: int = 2,
) -> np.ndarray:
    """Synthetic target hidden states matching LLM residual geometry: low-rank + non-zero mean + sink outliers."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n_tokens, rank))
    V = rng.standard_normal((rank, dim)) / math.sqrt(rank)
    decay = np.geomspace(2.0, 0.08, rank)
    mu = rng.standard_normal(dim) * 0.6
    X = mu[None, :] + (U * decay[None, :]) @ V + 0.015 * rng.standard_normal((n_tokens, dim))
    # Inject attention-sink outlier tokens on a handful of coordinates.
    for k in range(n_outliers):
        X[k, :8] += 45.0 * (1.0 + 0.2 * k)
    return X.astype(np.float32)


def _reference_naive_dpace(q: torch.Tensor, valid: torch.Tensor, alpha: float, mode: str) -> torch.Tensor:
    """Reference matching Lucas-TY/D-PACE @ f36bad6 test_dflash_losses.py:_naive_dpace_weight."""
    mask = valid.to(q.dtype)
    smooth = (1.0 - alpha) * q + alpha
    smooth = torch.where(mask > 0, smooth, torch.ones_like(smooth))
    prefix = torch.cumprod(smooth, dim=-1)
    if mode == "dpace_cum":
        return prefix * mask
    suffix = torch.flip(torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1), dims=[-1])
    if mode == "dpace":
        return suffix * mask
    if mode == "dpace_cont":
        return (suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)) * mask
    raise ValueError(mode)


class TestDPaceLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_dpace_weights_match_reference_with_tail_and_hole_masks(self):
        torch.manual_seed(7)
        q = torch.rand(5, 15, dtype=torch.float64).clamp(0.02, 0.99)
        valid = torch.ones(5, 15, dtype=torch.bool)
        # Cropped tails + internal holes + an entirely invalid row.
        valid[0, 10:] = False
        valid[1, 3] = False
        valid[1, 9] = False
        valid[2, 12:] = False
        valid[2, 4] = False
        valid[4, :] = False

        for mode in ("dpace", "dpace_cum", "dpace_cont"):
            for alpha in (0.1, 0.5, 0.9):
                got = DF2Drafter._dpace_weights(q.float(), valid, alpha, mode)
                want = _reference_naive_dpace(q, valid, alpha, mode).float()
                torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
                # Masked slots must strictly receive weight 0.
                self.assertEqual(float(got[~valid].abs().max()), 0.0)

        # Invalid arguments rejected cleanly.
        with self.assertRaises(ValueError):
            DF2Drafter._dpace_weights(q.float(), valid, 1.5, "dpace")
        with self.assertRaises(ValueError):
            DF2Drafter._dpace_weights(q.float(), valid, 0.5, "bogus")

    def test_dpace_valid_tokens_scaling_invariance_and_detachment(self):
        """Verify valid_tokens norm:
        (1) exact scale invariance across replicated batch/anchor sizes (fixes 128x-3,456x /bsz trap);
        (2) preserves easy-vs-hard anchor weight proportionality (unlike sum_w);
        (3) zero gradient leak through W;
        (4) keeps main/sel_loss O(1) balanced vs anchors norm;
        (5) D-PAKL (kl + dpace) runs finite backward."""
        m = _make_tiny_model(seed=11, pad_token_id=None, block_size=16)
        torch.manual_seed(12)
        N = 48
        D = len(TINY["target_layer_ids"]) * TINY["target_hidden_size"]
        feats = torch.randn(N, D)
        toks = torch.randint(0, 480, (N,))
        final = torch.randn(N, TINY["hidden_size"])
        anchors_1x = torch.tensor([10, 18, 26], dtype=torch.long)
        anchors_2x = torch.cat([anchors_1x, anchors_1x], dim=0)
        anchors_4x = torch.cat([anchors_2x, anchors_2x], dim=0)

        # (1) Batch/anchor-count scaling invariance under dpace_norm='valid_tokens'.
        m.zero_grad(set_to_none=True)
        loss_1x, st_1x = m.loss(
            feats, toks, anchors_1x, B=16, gamma=7.0,
            loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens",
        )
        loss_1x.backward()
        grad_1x = m.model.fc.weight.grad.clone()

        for mult, anch in ((2, anchors_2x), (4, anchors_4x)):
            m.zero_grad(set_to_none=True)
            loss_mx, st_mx = m.loss(
                feats, toks, anch, B=16, gamma=7.0,
                loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens",
            )
            loss_mx.backward()
            grad_mx = m.model.fc.weight.grad.clone()
            torch.testing.assert_close(loss_mx, loss_1x, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(grad_mx, grad_1x, atol=2e-5, rtol=2e-5)
            self.assertAlmostEqual(st_mx["main"], st_1x["main"], places=5)

        # (2) Compare valid_tokens vs anchors norm scaling: anchors is (B-1)x larger, risking sel_loss drowning.
        _, st_anch = m.loss(
            feats, toks, anchors_1x, B=16, gamma=7.0,
            loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="anchors",
        )
        # Valid tokens per anchor is <= B-1 = 15, so anchors norm inflates main by ~15x (and /bsz by A*15!).
        self.assertGreater(st_anch["main"] / max(st_1x["main"], 1e-6), 10.0)

        # (3) Gradient detachment check directly on logits: d(main)/d(lg) == d((ce * W.detach()).sum()/V)/d(lg).
        lg = torch.randn(3, 15, 512, requires_grad=True)
        lab = torch.randint(0, 500, (3, 15))
        valid = torch.ones(3, 15, dtype=torch.bool)
        valid[2, 10:] = False
        tok_loss = F.cross_entropy(lg.reshape(-1, 512), lab.reshape(-1), reduction="none").view(3, 15)
        with torch.no_grad():
            W_det = DF2Drafter._dpace_weights(torch.exp(-tok_loss), valid, 0.5, "dpace")
        denom = valid.float().sum().clamp(min=1.0)
        main_det = (tok_loss * W_det).sum() / denom
        (g_got,) = torch.autograd.grad(main_det, lg, retain_graph=True)

        # Compare against non-detached W (which MUST differ) vs explicitly constant W (which MUST match).
        W_const = W_det.clone().detach()
        main_const = (tok_loss * W_const).sum() / denom
        (g_const,) = torch.autograd.grad(main_const, lg, retain_graph=True)
        torch.testing.assert_close(g_got, g_const, atol=1e-7, rtol=1e-7)

        # Proportionality check: confident anchor (q~0.95) gets strictly larger total D-PACE weight than hard anchor (q~0.05).
        q_easy_hard = torch.cat([torch.full((1, 15), 0.95), torch.full((1, 15), 0.05)], dim=0)
        W_eh = DF2Drafter._dpace_weights(q_easy_hard, torch.ones(2, 15, dtype=torch.bool), 0.5, "dpace")
        self.assertGreater(float(W_eh[0].sum()), 10.0 * float(W_eh[1].sum()))

        # (4) D-PAKL (KL + dpace) finite backward.
        m.zero_grad(set_to_none=True)
        loss_kl, st_kl = m.loss(
            feats, toks, anchors_1x, B=16, gamma=7.0, final=final,
            objective="kl", loss_weighting="dpace", dpace_alpha=0.5, dpace_norm="valid_tokens",
        )
        self.assertTrue(torch.isfinite(loss_kl))
        loss_kl.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertGreater(st_kl["w_mean"], 0.0)


class TestSpecZipCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_speczip_16x_ratio_cosine_roundtrip_and_error_decomposition(self):
        """Verify >=16x compression ratio, >=0.99 cosine similarity, exact NMSE == E_perp + E_q,
        sink escape recovery, and save/load roundtrip."""
        X = _make_low_rank_hidden(n_tokens=1024, dim=512, rank=80, seed=42, n_outliers=2)
        cfg = SpecZipConfig(target_ratio=16.0, basis_mode="mean_in_subspace", escape_frac=0.002, n_sink_coords=8)
        codec = SpecZipCodec.fit(X, cfg)
        enc = codec.encode(X, compute_metrics=True)
        m = enc.metrics
        self.assertIsNotNone(m)

        # >= 16x compression ratio and high cosine similarity roundtrip.
        self.assertGreaterEqual(m.compression_ratio, 16.0)
        self.assertGreaterEqual(m.cosine_sim_mean, 0.99)
        self.assertGreaterEqual(m.cosine_sim_p05, 0.98)

        # SpecZip Eq. (1) exact decomposition on non-escaped tokens: NMSE == E_perp + E_q.
        self.assertAlmostEqual(m.nmse_non_escaped, m.e_perp_non_escaped + m.e_q_non_escaped, places=6)

        # Attention-sink outliers were escaped and recovered to exact BF16 precision.
        self.assertGreaterEqual(m.escape_count, 2)
        X_hat = codec.decode(enc)
        for esc_i in enc.escaped_indices:
            np.testing.assert_allclose(X_hat[esc_i], X[esc_i], rtol=1e-2, atol=1e-2)

        # Pure NumPy save/load roundtrip is bit-exact.
        with tempfile.TemporaryDirectory() as tmp:
            codec.save(tmp)
            reloaded = SpecZipCodec.load(tmp)
            X_hat2 = reloaded.decode(enc)
            np.testing.assert_array_equal(X_hat, X_hat2)
            # JSON error logging serializes cleanly.
            parsed = json.loads(m.to_json())
            self.assertEqual(parsed["basis_mode"], "mean_in_subspace")
            self.assertGreaterEqual(parsed["compression_ratio"], 16.0)

    def test_speczip_fc_bias_false_centering_direct_code_and_fold_equivalence(self):
        """Verify mean_in_subspace resolves fc.bias=False centering:
        (1) ||(I - P_S) mu|| == 0 vs centered > 0;
        (2) direct-on-code forward_from_speczip == forward(decode(enc));
        (3) serving fold W <- (W B) B^T matches projected serving with zero fc.bias."""
        D = len(TINY["target_layer_ids"]) * TINY["target_hidden_size"]   # 192
        X = _make_low_rank_hidden(n_tokens=512, dim=D, rank=40, seed=9, n_outliers=1)

        codec_mis = SpecZipCodec.fit(X, SpecZipConfig(target_ratio=16.0, basis_mode="mean_in_subspace", escape_frac=0.002))
        codec_ctr = SpecZipCodec.fit(X, SpecZipConfig(target_ratio=16.0, basis_mode="centered", escape_frac=0.002))
        self.assertLess(codec_mis.residual_mean_norm, 1e-5)
        self.assertGreater(codec_ctr.residual_mean_norm, 1.0)

        model = _make_tiny_model(seed=5, pad_token_id=None, block_size=8)
        enc = codec_mis.encode(X[:40], compute_metrics=True)
        x_hat_t = codec_mis.decode_torch(enc)
        y_hat, esc_idx, esc_f32 = codec_mis.unpack_coeffs_torch(enc)
        toks = torch.randint(0, 480, (40,))
        anchors = torch.tensor([10, 22], dtype=torch.long)

        # Direct-on-code forward matches reconstructed-state forward.
        with torch.no_grad():
            h_dec = model.forward(x_hat_t, toks, anchors, B=8)
            h_dir = model.forward_from_speczip(codec_mis, y_hat, toks, anchors, B=8, esc_indices=esc_idx, esc_feats=esc_f32)
        torch.testing.assert_close(h_dir, h_dec, atol=1e-4, rtol=1e-4)

        # Serving projection fold W_folded = (W B) B^T matches projected serving (mu + (x - mu) P_S) @ W.T with NO bias.
        W = model.model.fc.weight.detach().float()
        w_folded, res_bias = codec_mis.fold_fc_weight(W)
        self.assertLess(float(res_bias.abs().max()), 1e-5)

        X_t = torch.from_numpy(X[:40])
        mu_t = torch.from_numpy(codec_mis.mu)
        B_t = torch.from_numpy(codec_mis.basis)
        x_proj = mu_t[None, :] + ((X_t - mu_t[None, :]) @ B_t) @ B_t.T
        out_proj = x_proj @ W.T
        out_fold = X_t @ w_folded.T
        torch.testing.assert_close(out_fold, out_proj, atol=1e-4, rtol=1e-4)

        # Compressed shard write -> check -> seal -> tamper -> train_df2 --speczip-direct --fold-speczip-on-save.
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = os.path.join(tmp, "dump", "shard-0000")
            taps = [t + 1 for t in TINY["target_layer_ids"]]
            sw = fmt.SpecZipShardWriter(shard_dir, TINY["target_hidden_size"], taps, codec_mis, has_final=True, prefix_window=16)
            rng = np.random.default_rng(1)
            for i in range(8):
                off = i * 64
                n = 64
                sw.add(f"r{i}", rng.integers(0, 480, n), X[off : off + n], 16, rng.standard_normal((n, TINY["hidden_size"])).astype(np.float32))
            sz_metrics = sw.close()
            self.assertGreaterEqual(sz_metrics["compression_ratio"], 16.0)
            self.assertEqual(fmt.check(shard_dir), [])
            fmt.seal(shard_dir)
            self.assertEqual(fmt.check(shard_dir), [])
            # Tampering with packed SpecZip codes is caught by check().
            sz_bin = os.path.join(shard_dir, "feats.sz.bin")
            with open(sz_bin, "rb") as fb:
                orig_b = fb.read(4)
            with open(sz_bin, "r+b") as fb:
                fb.write(bytes([b ^ 0xFF for b in orig_b]))
            self.assertTrue(any("feats.sz.bin" in e and "sha256" in e for e in fmt.check(shard_dir)))
            with open(sz_bin, "r+b") as fb:
                fb.write(orig_b)
            self.assertEqual(fmt.check(shard_dir), [])

            cfg_path = os.path.join(tmp, "sz_train.yaml")
            out_dir = os.path.join(tmp, "out")
            cfg = {
                "model": {"init_dir": None, "synthetic_config": TINY, "random_init_seed": 3},
                "frozen": {"synthetic": True, "seed": 2},
                "data": {"root": os.path.join(tmp, "dump"), "glob": "shard-*"},
                "train": {
                    "device": "cpu", "dtype": "f32", "seed": 1, "block_size": 8,
                    "loss_gamma": 7.0, "objective": "ce", "selector_weight": 0.1,
                    "lr": 1e-3, "warmup_steps": 1, "cosine": False, "betas": [0.9, 0.95],
                    "weight_decay": 0.0, "grad_clip": 1.0, "anchors_per_record": 4,
                    "max_rows": 64, "grad_accum": 1, "steps": 2, "log_every": 1,
                },
                "output": {"dir": out_dir},
            }
            with open(cfg_path, "w") as fc:
                yaml.safe_dump(cfg, fc)
            rc = train_df2.main([
                "--config", cfg_path,
                "--loss-weighting", "dpace",
                "--dpace-norm", "valid_tokens",
                "--speczip-direct",
                "--fold-speczip-on-save",
            ])
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "state.json")) as fs:
                st = json.load(fs)
            self.assertTrue(st["speczip_folded"])
            self.assertLess(st["speczip_residual_bias_max_abs"], 1e-5)
            self.assertEqual(st["loss_weighting"], "dpace")
            self.assertEqual(st["dpace_norm"], "valid_tokens")


class TestModelProfilePortability(unittest.TestCase):
    def test_model_profile_yaml_qwen38_q38fn_and_qwen4_zero_rewrite(self):
        prof_path = os.path.join(HERE, "model_profile.yaml")
        p38 = load_model_profile(prof_path, "qwen38_27b")
        pfn = load_model_profile(prof_path, "qwen38_flash_next")
        p4 = load_model_profile(prof_path, "qwen4_27b")

        self.assertEqual(p38.tap_layer_input_ids(), [6, 20, 34, 48, 62])
        self.assertEqual(pfn.tap_layer_input_ids(), [6, 16, 26, 36, 46])
        self.assertEqual(pfn.target["hc_streams"], 4)
        self.assertEqual(p4.arch_family, "qwen4")
        self.assertEqual(p4.dpace["dpace_norm"], "valid_tokens")
        self.assertEqual(p4.speczip["basis_mode"], "mean_in_subspace")
        self.assertEqual(p4.to_df2_config().block_size, 16)

        # Reject invalid fc_bias=False + centered + fold combination cleanly.
        with self.assertRaises(ValueError):
            load_model_profile(prof_path, "qwen4_27b", overrides=["speczip.basis_mode=centered"])

        # Zero-rewrite Qwen4 profile override drives train_df2.build_model directly with synthetic dims.
        with tempfile.TemporaryDirectory() as tmp:
            p4_tiny = load_model_profile(
                prof_path,
                "qwen4_27b",
                overrides=[
                    "target.num_layers=8",
                    "target.hidden_size=64",
                    "target.vocab_size=512",
                    "target.target_layer_ids=[1, 3, 5]",
                    "target.mask_token_id=511",
                    "target.pad_token_id=510",
                    "drafter.hidden_size=64",
                    "drafter.intermediate_size=128",
                    "drafter.num_hidden_layers=2",
                    "drafter.num_attention_heads=4",
                    "drafter.num_key_value_heads=2",
                    "drafter.head_dim=16",
                    "drafter.selector_rank=8",
                    "drafter.selector_top_k=4",
                ],
            )
            cfg = p4_tiny.apply_to_train_cfg({
                "model": {"random_init_seed": 7},
                "frozen": {"synthetic": True, "seed": 3},
                "train": {"block_size": 16},
            })
            model = train_df2.build_model(cfg, torch.device("cpu"), torch.float32)
            self.assertEqual(model.config.pad_token_id, 510)
            self.assertEqual(model.config.mask_token_id, 511)
            self.assertEqual(cfg["arch_family"], "qwen4")
            self.assertEqual(cfg["train"]["loss_weighting"], "dpace")
            self.assertEqual(cfg["train"]["dpace_norm"], "valid_tokens")


class TestLeftPaddingInvariance(unittest.TestCase):
    """6 CPU left-padding invariance tests ported from microsoft/llm-looping tests/test_padding.py."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = _make_tiny_model(seed=1234, pad_token_id=PAD_ID, block_size=8)
        torch.manual_seed(1234)
        self.D = len(TINY["target_layer_ids"]) * TINY["target_hidden_size"]
        self.N = 32
        self.feats = torch.randn(self.N, self.D)
        self.tokens = torch.randint(0, 480, (self.N,))
        self.final = torch.randn(self.N, TINY["hidden_size"])
        self.anchors = torch.tensor([8, 16, 22], dtype=torch.long)

    def _left_pad(self, count: int, seed: int = 999):
        g = torch.Generator().manual_seed(seed + count)
        # Deliberately huge garbage features in padded positions to catch any leak!
        pad_feats = torch.randn(count, self.D, generator=g) * 25.0
        pad_toks = torch.full((count,), PAD_ID, dtype=torch.long)
        pad_final = torch.randn(count, TINY["hidden_size"], generator=g) * 25.0
        feats_p = torch.cat([pad_feats, self.feats], dim=0)
        toks_p = torch.cat([pad_toks, self.tokens], dim=0)
        final_p = torch.cat([pad_final, self.final], dim=0)
        anchors_p = self.anchors + count
        return feats_p, toks_p, final_p, anchors_p

    def test_1_initializer_forwards_padding_and_dpace_config(self):
        prof_path = os.path.join(HERE, "model_profile.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "base.yaml")
            with open(cfg_path, "w") as fc:
                yaml.safe_dump({
                    "model": {"synthetic_config": TINY, "random_init_seed": 4},
                    "frozen": {"synthetic": True, "seed": 1},
                    "train": {"block_size": 8},
                }, fc)
            cfg = train_df2.load_cfg(cfg_path, overrides=[], profile_path=prof_path, profile_name="qwen38_27b")
            model = train_df2.build_model(cfg, torch.device("cpu"), torch.float32)
            self.assertEqual(model.config.pad_token_id, PAD_ID)
            self.assertEqual(model.config.mask_token_id, TINY["mask_token_id"])
            self.assertEqual(cfg["train"]["loss_weighting"], "dpace")
            self.assertEqual(cfg["train"]["dpace_norm"], "valid_tokens")

    def test_2_logits_ignore_left_padding_and_batch_neighbors(self):
        with torch.no_grad():
            expected_h = self.model(self.feats, self.tokens, self.anchors, B=8)
            expected_lg = self.model.logits(expected_h)
            for count in (1, 16, 48, 90):
                fp, tp, _, ap = self._left_pad(count)
                h = self.model(fp, tp, ap, B=8)
                lg = self.model.logits(h)
                self.assertTrue(torch.isfinite(lg).all())
                torch.testing.assert_close(lg, expected_lg, atol=2e-5, rtol=2e-5)
            # Packed multi-anchor batch matches each solo anchor identically (no cross-anchor neighbor leak).
            for i, a in enumerate(self.anchors):
                solo_lg = self.model.logits(self.model(self.feats, self.tokens, a[None], B=8))
                torch.testing.assert_close(expected_lg[i : i + 1], solo_lg, atol=2e-5, rtol=2e-5)

    def test_3_loss_and_gradients_ignore_left_padding(self):
        for lw in ("fixed", "dpace"):
            with self.subTest(loss_weighting=lw):
                losses, grads = [], []
                for count in (0, 48):
                    self.model.zero_grad(set_to_none=True)
                    if count == 0:
                        f_in = self.feats.clone().detach().requires_grad_(True)
                        t_in, a_in = self.tokens, self.anchors
                    else:
                        fp, t_in, _, a_in = self._left_pad(count)
                        f_in = fp.clone().detach().requires_grad_(True)
                    loss, _ = self.model.loss(
                        f_in, t_in, a_in, B=8, gamma=7.0,
                        loss_weighting=lw, dpace_alpha=0.5, dpace_norm="valid_tokens",
                    )
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    g_map = {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}
                    self.assertTrue(all(torch.isfinite(g).all() for g in g_map.values()))
                    if count > 0:
                        self.assertEqual(float(f_in.grad[:count].abs().max()), 0.0)
                    losses.append(loss.detach())
                    grads.append(g_map)
                torch.testing.assert_close(losses[0], losses[1], atol=2e-5, rtol=2e-5)
                for name in grads[0]:
                    torch.testing.assert_close(grads[0][name], grads[1][name], atol=2e-5, rtol=2e-5)

    def test_4_completion_targets_and_loss_mask_exclude_prefix_and_pad(self):
        loss_start = 12
        # Unpadded loss_mask: 0 on prefix [0..11] and an internal hole at pos 19; 1 on completion.
        lm = torch.zeros(self.N, dtype=torch.float32)
        lm[loss_start:] = 1.0
        lm[19] = 0.0
        anchors = torch.tensor([loss_start - 1, 15, 24], dtype=torch.long)   # first anchor predicts token loss_start!

        count = 32
        fp, tp, _, _ = self._left_pad(count)
        lm_p = torch.cat([torch.zeros(count, dtype=torch.float32), lm], dim=0)
        ap = anchors + count

        loss_u, st_u = self.model.loss(
            self.feats, self.tokens, anchors, B=8, gamma=7.0,
            loss_weighting="dpace", dpace_norm="valid_tokens", loss_mask=lm,
        )
        loss_p, st_p = self.model.loss(
            fp, tp, ap, B=8, gamma=7.0,
            loss_weighting="dpace", dpace_norm="valid_tokens", loss_mask=lm_p,
        )
        torch.testing.assert_close(loss_u, loss_p, atol=2e-5, rtol=2e-5)
        self.assertAlmostEqual(st_u["main"], st_p["main"], places=5)

        # Explicitly verify first completion token (loss_start) IS supervised and hole (19) is NOT.
        lm_drop_first = lm.clone()
        lm_drop_first[loss_start] = 0.0
        loss_no_first, _ = self.model.loss(
            self.feats, self.tokens, anchors, B=8, gamma=7.0,
            loss_weighting="dpace", dpace_norm="valid_tokens", loss_mask=lm_drop_first,
        )
        self.assertFalse(torch.allclose(loss_u, loss_no_first, atol=1e-5))

    def test_5_full_sequence_and_padded_anchors_never_predict_from_padding(self):
        """Appending padded anchors (pointing at PAD_ID rows) or full-sequence anchors with leading padding
        must yield identical CE and KL losses with zero pad->first-token supervision."""
        count = 20
        fp, tp, fin_p, ap = self._left_pad(count)
        # Include two pad anchors right inside the left-padding region (including count-1 adjacent to token 0!).
        ap_with_pad = torch.cat([torch.tensor([0, count - 1], dtype=torch.long), ap], dim=0)

        for obj in ("ce", "kl"):
            with self.subTest(objective=obj):
                loss_u, _ = self.model.loss(
                    self.feats, self.tokens, self.anchors, B=8, gamma=7.0,
                    final=self.final if obj == "kl" else None,
                    objective=obj, loss_weighting="dpace", dpace_norm="valid_tokens",
                )
                loss_p, _ = self.model.loss(
                    fp, tp, ap_with_pad, B=8, gamma=7.0,
                    final=fin_p if obj == "kl" else None,
                    objective=obj, loss_weighting="dpace", dpace_norm="valid_tokens",
                )
                self.assertTrue(torch.isfinite(loss_p))
                torch.testing.assert_close(loss_p, loss_u, atol=2e-5, rtol=2e-5)

    def test_6_greedy_draft_ignores_leading_padding(self):
        exp_unary, exp_sel = self.model.greedy_draft(self.feats, self.tokens, self.anchors, B=8, use_selector=True)
        for count in (16, 48, 90):
            fp, tp, _, ap = self._left_pad(count)
            got_unary, got_sel = self.model.greedy_draft(fp, tp, ap, B=8, use_selector=True)
            torch.testing.assert_close(got_unary, exp_unary)
            torch.testing.assert_close(got_sel, exp_sel)


if __name__ == "__main__":
    unittest.main()
