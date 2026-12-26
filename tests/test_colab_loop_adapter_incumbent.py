"""Loop-adapter contracts exercised with the standard library only."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_loop_adapter_incumbent.py"
SPEC = importlib.util.spec_from_file_location("loop_adapter", SCRIPT)
loop = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loop)


class LoopAdapterTests(unittest.TestCase):
    def test_config_contract(self):
        loop.validate_loop_adapter_config(loop.CONFIG)
        for override in (
            {"frozen_backbone": False}, {"max_adapter_mb": 300.01},
            {"budget_cap_g4_hours": 10.01}, {"budget_cap_g4_hours": math.nan},
            {"rho": 0.1}, {"rho": 0.4}, {"growth_schedule": (4, 2)},
            {"depth_weighting": "linear"}, {"gamma": 1.0}, {"invariance_probes": (1, 2)},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                loop.validate_loop_adapter_config({**loop.CONFIG, **override})

    def test_boundary_operator(self):
        normalized = loop.boundary_operator_bo_stdlib([1, 5], [4, -2])
        rms = math.sqrt(12.5 + 1e-6)
        for actual, expected in zip(normalized, [3 / rms, 4 / rms]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(loop.boundary_operator_bo_stdlib([0], [0]), [0])
        with self.assertRaises(ValueError):
            loop.boundary_operator_bo_stdlib([1], [1, 2])

    def test_scalar_delta_gate(self):
        self.assertEqual(loop.scalar_delta_update_stdlib([1, 3], [4, -4], 0), [3, 1])
        self.assertAlmostEqual(loop.scalar_delta_update_stdlib([1], [4], math.log(3))[0], 4)
        self.assertEqual(loop.scalar_delta_update_stdlib([1], [4], -1000), [1])
        self.assertEqual(loop.scalar_delta_update_stdlib([1], [4], 1000), [5])

    def test_exponential_weights(self):
        self.assertEqual(loop.exponential_depth_weights(1), [1])
        for depth in (2, 4, 8):
            weights = loop.exponential_depth_weights(depth)
            self.assertAlmostEqual(sum(weights), 1.0)
            for a, b in zip(weights, weights[1:]):
                self.assertGreater(b, a)
                self.assertAlmostEqual(b / a, 1.5)
        with self.assertRaises(ValueError):
            loop.exponential_depth_weights(0)

    def test_smooth_trajectory(self):
        result = loop.probe_trajectory_smoothness_and_vq_collapse([[i, 2 * i] for i in range(9)])
        self.assertTrue(result["trajectory_smooth"])
        self.assertFalse(result["vq_collapse"])
        self.assertEqual(result["unique_bucket_ratio"], 1.0)
        self.assertAlmostEqual(result["effective_rank"], 1.0)
        for cosine in result["step_cosine_similarities"]:
            self.assertAlmostEqual(cosine, 1.0)
        self.assertTrue(all(ratio == 1.0 for ratio in result["step_norm_ratios"]))

    def test_quantization_collapse_and_explosion(self):
        collapsed = loop.probe_trajectory_smoothness_and_vq_collapse([[i / 1000] for i in range(9)])
        self.assertTrue(collapsed["vq_collapse"])
        self.assertEqual(collapsed["unique_bucket_ratio"], 1 / 9)
        stuck = loop.probe_trajectory_smoothness_and_vq_collapse([[0, 0]] * 4)
        self.assertEqual(stuck["effective_rank"], 0)
        self.assertTrue(stuck["vq_collapse"])
        jumped = loop.probe_trajectory_smoothness_and_vq_collapse([[0], [1], [8]])
        self.assertTrue(jumped["step_norm_explosion"])
        self.assertTrue(jumped["vq_collapse"])
        self.assertFalse(jumped["trajectory_smooth"])
        reversal = loop.probe_trajectory_smoothness_and_vq_collapse([[0], [1], [0]])
        self.assertFalse(reversal["trajectory_smooth"])

    def test_invariance_and_compute_proxy(self):
        gold = list(range(100))
        r = [-1] * 4 + gold[4:]
        double = [-1] * 3 + gold[3:]
        result = loop.check_r_2r_4r_answer_invariance(r, double, gold, gold)
        self.assertEqual(result["accuracy_r"], 0.96)
        self.assertEqual(result["accuracy_2r"], 0.97)
        self.assertEqual(result["agreement_r_2r"], 0.99)
        self.assertEqual(result["agreement_2r_4r"], 0.97)
        self.assertEqual(result["answer_invariance"], 0.96)
        self.assertEqual(result["gpu_loop_3_compute_ratio"], 0.5)
        self.assertTrue(result["gpu_loop_3_pass"])
        self.assertFalse(loop.check_r_2r_4r_answer_invariance(r, r, gold, gold)["gpu_loop_3_pass"])
        missing = loop.check_r_2r_4r_answer_invariance([None], [None], [None], [1])
        self.assertEqual(missing["answer_invariance"], 0)
        self.assertFalse(missing["gpu_loop_3_pass"])
        with self.assertRaises(ValueError):
            loop.check_r_2r_4r_answer_invariance([], [], [], [])

    def test_transfer_gate(self):
        metrics = loop.check_r_2r_4r_answer_invariance([1], [1], [1], [1])
        receipt = {
            **metrics, "adapter_mb": 300, "g4_hours": 10, "vq_collapse": False,
            "base_accuracy": 1, "answer_invariance": 0.90, "backbone_verified": True,
        }
        self.assertEqual(loop.evaluate_loop_adapter_gate(receipt), loop.GO)
        self.assertEqual(loop.evaluate_loop_adapter_gate({}), loop.STOP)
        for override in (
            {"adapter_mb": 300.01}, {"g4_hours": 10.01}, {"vq_collapse": True},
            {"answer_invariance": 0.89}, {"accuracy_4r": 0.99}, {"accuracy_r": 0.99},
            {"gpu_loop_3_pass": False}, {"gpu_loop_3_compute_ratio": 0.61},
            {"gpu_loop_3_compute_ratio": None}, {"backbone_verified": False},
            {"accuracy_r": 0.96, "base_accuracy": 0.95},
        ):
            with self.subTest(override=override):
                self.assertEqual(loop.evaluate_loop_adapter_gate({**receipt, **override}), loop.STOP)

    def test_plan_and_dry_run_without_site_packages(self):
        for mode in ("plan", "dry-run"):
            completed = subprocess.run(
                [sys.executable, "-S", str(SCRIPT), "--" + mode],
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["mode"], mode)
            self.assertEqual(plan["job"], "COLAB-LOOP-ADAPTER-INCUMBENT-1")
            self.assertEqual(plan["backbone"], "Qwen/Qwen3-1.7B")
            self.assertEqual(plan["config"]["growth_schedule"], [2, 4])
            self.assertEqual(plan["eval_depths"], [0, 1, 2, 4, 8])
            self.assertEqual(plan["wall_cap_seconds"], 3600)

    def test_failed_gpu_run_packs_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output.tar.gz"
            with (
                patch.object(loop, "ARCHIVE", path),
                patch.object(loop, "_run_gpu", side_effect=RuntimeError("test GPU error")),
            ):
                self.assertEqual(loop._colab_run(), 1)
            with tarfile.open(path) as archive:
                self.assertEqual(archive.getnames(), [loop.RECEIPT])
                receipt = json.load(archive.extractfile(loop.RECEIPT))
            self.assertEqual(receipt["decision"], loop.STOP)
            self.assertIn("test GPU error", receipt["error"])


if __name__ == "__main__":
    unittest.main()
