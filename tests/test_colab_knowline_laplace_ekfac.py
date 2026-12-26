"""Standard-library tests for the standalone KnowLine calibration job."""
import importlib.util
import json
import math
import random
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
          / "colab_knowline_laplace_ekfac.py")
SPEC = importlib.util.spec_from_file_location("knowline_laplace", SCRIPT)
laplace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(laplace)


class KnowLineLaplaceTests(unittest.TestCase):
    def test_validate_config(self):
        config = {"curvature_mode": "kfac_lowrank", "budget_cap_g4_hours": 2 / 3,
                  "latency_gate_ms": 31.5, "incumbent_ece": 0.1050}
        laplace.validate_laplace_config(config)
        laplace.validate_laplace_config({**config, "curvature_mode": "ekfac"})
        with self.assertRaisesRegex(ValueError, "diagonal_fisher"):
            laplace.validate_laplace_config({**config, "curvature_mode": "diagonal_fisher"})
        for key, invalid in (("budget_cap_g4_hours", 1.01), ("latency_gate_ms", 31.6),
                             ("incumbent_ece", 0.106)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                laplace.validate_laplace_config({**config, key: invalid})

    def test_metrics_and_confidence_one(self):
        metrics = laplace.compute_ece_and_nll([[1, 0], [0.8, 0.2], [0.1, 0.9]], [0, 1, 1])
        self.assertAlmostEqual(metrics["ece"], 0.9 / 3)
        self.assertAlmostEqual(metrics["nll"], -math.log(0.2 * 0.9) / 3)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)

    def test_mc_averages_softmax_probabilities(self):
        mu = [4, 0]
        covariance = [[9, 3], [3, 5]]
        samples = 4096
        rng = random.Random(42)
        naive_logits = [0.0, 0.0]
        explicit_softmax_average = 0.0
        for _ in range(samples):
            x, y = rng.gauss(0, 1), rng.gauss(0, 1)
            draw = [4 + 3 * x, x + 2 * y]
            naive_logits = [total + value for total, value in zip(naive_logits, draw)]
            explicit_softmax_average += laplace.softmax(draw)[0] / samples
        naive = laplace.softmax([v / samples for v in naive_logits])
        result = laplace.mc_softmax_probit_predict(mu, covariance, n_samples=samples)
        self.assertAlmostEqual(result["mc"][0], explicit_softmax_average)
        self.assertLess(result["mc"][0], naive[0] - 0.08)
        self.assertAlmostEqual(sum(result["mc"]), 1.0)

    def test_probit_monotonic_and_zero_variance(self):
        mu = [3, 0, -1]
        previous = 1.0
        for var in (0, 1, 9):
            result = laplace.mc_softmax_probit_predict(
                mu, [[var, 0, 0], [0, var, 0], [0, 0, var]])
            self.assertLess(result["probit"][0], previous)
            self.assertGreater(result["probit"][0], result["probit"][1])
            self.assertGreater(result["probit"][1], result["probit"][2])
            previous = result["probit"][0]
            if var == 0:
                for value, expected in zip(result["mc"], laplace.softmax(mu)):
                    self.assertAlmostEqual(value, expected)
        common = laplace.mc_softmax_probit_predict([2, 0], [[4, 4], [4, 4]])
        self.assertAlmostEqual(common["mc"][0], laplace.softmax([2, 0])[0])
        with self.assertRaises(ValueError):
            laplace.mc_softmax_probit_predict([2, 0], [[1, 2], [2, 1]])

    def test_influence_uses_ekfac_moments_and_damping(self):
        grads = [[-float(i), 0.0] for i in range(1, 17)] + [[2, 0], [5, 0]]
        result = laplace.ekfac_influence_scores(grads, [1, 0], [4, 1], damping=0.3)
        moment = sum(row[0] ** 2 for row in grads) / len(grads)
        self.assertEqual(result["top_16"], list(reversed(range(16))))
        self.assertEqual(result["sign_check"]["n"], 16)
        self.assertEqual(result["sign_check"]["agreement"], 1.0)
        self.assertEqual(list(result["spearman"].values()), [1.0] * 3)
        for key, damping in (("lambda/3", 0.1), ("lambda", 0.3), ("3*lambda", 0.9)):
            self.assertAlmostEqual(result["scores_by_damping"][key][15], 16 / (moment + damping))

    def test_head_improves_ece_and_teacher_kl(self):
        features, logits, teachers, labels = [], [], [], []
        for feature, correct in ((-1, 6), (1, 16)):
            for index in range(20):
                features.append([feature])
                logits.append([6, 0])
                # Keep the MAP choice while giving the two cohorts distinct temperatures.
                teachers.append([0.55, 0.45] if feature < 0 else [0.8, 0.2])
                labels.append(int(index >= correct + (5 if feature < 0 else 0)))
        original = [laplace.softmax(row) for row in logits]
        head = laplace.fit_forward_only_temp_head(features, logits, teachers)
        pred = [laplace.forward_only_predict(head, row, values)
                for row, values in zip(features, logits)]

        def kl(probs):
            return sum(q * math.log(q / p) for target, row in zip(teachers, probs)
                       for q, p in zip(target, row))

        self.assertLess(kl(pred), kl(original) * 0.1)
        self.assertLess(laplace.compute_ece_and_nll(pred, labels)["ece"], 0.02)
        self.assertLess(laplace.compute_ece_and_nll(pred, labels)["ece"],
                        laplace.compute_ece_and_nll(original, labels)["ece"])
        self.assertLess(pred[0][0], pred[-1][0])

    def test_gate_thresholds(self):
        route = {"forward_only": {"ece": 0.09, "accuracy": 0.79},
                 "folded_t_1_50": {"ece": 0.1, "accuracy": 0.8}}
        receipt = {"final_holdout": {"pre_routing/route_tier": route},
                   "latency": {"estimated_serving_p50_ms": 31.5}}
        self.assertTrue(laplace.evaluate_knowline_gate(receipt)["passed"])
        for section, field, value, check in (
            (route["forward_only"], "ece", 0.1, "matched_ece"),
            (route["forward_only"], "accuracy", 0.789, "accuracy"),
            (receipt["latency"], "estimated_serving_p50_ms", 31.51, "latency"),
        ):
            with self.subTest(check=check):
                original = section[field]
                section[field] = value
                result = laplace.evaluate_knowline_gate(receipt)
                self.assertFalse(result["passed"])
                self.assertFalse(result["checks"][check])
                section[field] = original
        route["folded_t_1_50"]["ece"] = 0.2
        route["forward_only"]["ece"] = 0.1050
        self.assertFalse(laplace.evaluate_knowline_gate(receipt)["checks"]["historical_ece"])

    def test_cluster_split_and_stratification(self):
        rows = [{"task_id": f"task{i}{suffix}", "edge": "post_specialist",
                 "labels": {"decision": "finalize" if i % 2 else "reinvestigate"}}
                for i in range(12) for suffix in ("", ":coder_escalation", ":architect_general")]
        cal, final = laplace._validation_folds(rows)
        self.assertEqual((len(cal), len(final)), (18, 18))
        self.assertTrue({laplace._cluster(x) for x in cal}.isdisjoint(map(laplace._cluster, final)))
        sampled = laplace._stratified_sample(rows, 10)
        self.assertEqual(len(sampled), 10)
        self.assertEqual(sum(row["labels"]["decision"] == "finalize" for row in sampled), 5)

    def test_bundle_default_runs_and_packs_failure_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle.tar.gz"
            archive = Path(directory) / "out.tar.gz"
            bundle.touch()
            with (patch.object(laplace, "BUNDLE", bundle),
                  patch.object(laplace, "OUTPUT", archive),
                  patch.object(laplace, "_run_experiment", side_effect=RuntimeError("test failure")),
                  self.assertRaisesRegex(RuntimeError, "test failure")):
                laplace.main([])
            with tarfile.open(archive, "r:gz") as packed:
                self.assertEqual(packed.getnames(), ["KNOWLINE-LAPLACE-EKFAC-1.json"])
                with packed.extractfile("KNOWLINE-LAPLACE-EKFAC-1.json") as receipt_file:
                    receipt = json.load(receipt_file)
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(receipt["error"], "RuntimeError: test failure")
            self.assertEqual(sorted(Path(directory).iterdir()), [bundle, archive])

    def test_plan_cli(self):
        for mode in ("--plan", "--dry-run"):
            completed = subprocess.run([sys.executable, "-S", str(SCRIPT), mode],
                                       check=True, capture_output=True, text=True)
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["job"], "COLAB-KNOWLINE-LAPLACE-EKFAC-1")
            self.assertEqual(plan["curvature_mode"], "kfac_lowrank")
            self.assertEqual(plan["influence_mode"], "ekfac")
            self.assertEqual(plan["option_token_ids"], {"A": 32, "B": 33, "C": 34, "D": 35})
            self.assertEqual(plan["wall_cap_seconds"], 2400)
            self.assertEqual(plan["control"], "refitted_scalar")


if __name__ == "__main__":
    unittest.main()
