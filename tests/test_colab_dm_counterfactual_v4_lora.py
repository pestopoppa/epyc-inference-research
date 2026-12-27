"""CPU checks for the v4 Colab trainer and discrete JEPA guardrails."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_dm_counterfactual_v4_lora as v4  # noqa: E402
from jepa_aux_sft_mixin import JepaAuxConfig, evaluate_jepa_guardrails  # noqa: E402


class V4Tests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_split(self, split, **override):
        rows = []
        for edge, questions in v4.QUESTIONS.items():
            row = {
                "task_id": f"{split}-{edge}",
                "metadata": {"question_id": f"{split}-question-{edge}"},
                "edge": edge,
                "split": split,
                "features": {"request": "Classify this request."},
                "labels": {qid: options[0] for qid, _, options, _ in questions},
            }
            if edge == v4.EDGES[0]:
                row.update(override)
            rows.append(row)
        path = self.root / f"custom_bundle_{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_dataset_discovery_and_hashes(self):
        paths = [self.write_split(split) for split in v4.SPLITS]
        data, hashes = v4.read_dataset(self.root)
        self.assertEqual(set(data), set(v4.EDGES))
        self.assertEqual(set(data[v4.EDGES[0]]), set(v4.SPLITS))
        expected = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(hashes, expected)
        (self.root / "summary.json").write_text(json.dumps({"sha256": expected}))
        self.assertIn("summary.json", v4.read_dataset(self.root)[1])
        paths[2].write_text(paths[2].read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            v4.read_dataset(self.root)

    def test_dataset_accepts_summary_file_mapping(self):
        names = {"train": "fit.jsonl", "val": "holdout.jsonl"}
        for split, filename in names.items():
            self.write_split(split).rename(self.root / filename)
        (self.root / "summary.json").write_text(json.dumps({"files": names}))
        data, hashes = v4.read_dataset(self.root)
        self.assertEqual(set(data[v4.EDGES[0]]), {"train", "val"})
        self.assertEqual(set(hashes), {"fit.jsonl", "holdout.jsonl", "summary.json"})

    def test_dataset_rejects_task_and_question_leakage(self):
        self.write_split("train")
        edge = v4.EDGES[0]
        self.write_split("val", task_id=f"train-{edge}")
        with self.assertRaisesRegex(ValueError, "task_id overlap"):
            v4.read_dataset(self.root)
        self.write_split("val")
        self.write_split("test", metadata={"question_id": f"train-question-{edge}"})
        with self.assertRaisesRegex(ValueError, "question_id overlap"):
            v4.read_dataset(self.root)

    def test_dataset_validates_native_labels(self):
        self.write_split("train")
        self.write_split("val", labels={"route_tier": "invalid"})
        with self.assertRaisesRegex(ValueError, "invalid label"):
            v4.read_dataset(self.root)

    def test_winner_ranking_and_deltas(self):
        def summary(nll, auroc, accuracy, **extra):
            metrics = {"nll": nll, "auroc": auroc, "accuracy": accuracy}
            return {"edges": dict.fromkeys(v4.EDGES, metrics), "aggregate": metrics, **extra}

        jepa = summary(0.2, 0.8, 0.7, jepa_guardrails_passed=True)
        plain = summary(0.3, 0.9, 0.8)
        baseline = summary(0.4, 0.6, 0.5)
        arms = {v4.PLAIN_ARM: plain, v4.JEPA_ARM: jepa}
        result = v4.select_dm_v4_winner(arms, baseline)
        self.assertEqual(result["ranking"], [v4.JEPA_ARM, v4.PLAIN_ARM])
        deltas = result["deltas_vs_v3"][v4.JEPA_ARM]
        self.assertEqual(set(deltas["edges"]), set(v4.EDGES))
        for delta in [deltas["aggregate"], *deltas["edges"].values()]:
            for key, expected in (("nll", -0.2), ("auroc", 0.2), ("accuracy", 0.2)):
                self.assertAlmostEqual(delta[key], expected)

        for plain_scores, winner in (
            ((0.2, 0.9, 0.6), v4.PLAIN_ARM),
            ((0.2, 0.8, 0.8), v4.PLAIN_ARM),
            ((0.2, 0.8, 0.7), v4.JEPA_ARM),
            ((0.2, None, 0.8), v4.JEPA_ARM),
        ):
            arms[v4.PLAIN_ARM] = summary(*plain_scores)
            with self.subTest(plain_scores=plain_scores):
                self.assertEqual(v4.select_dm_v4_winner(arms)["winner"], winner)
        jepa["jepa_guardrails_passed"] = False
        result = v4.select_dm_v4_winner(arms)
        self.assertEqual(result["winner"], v4.PLAIN_ARM)
        self.assertIn(v4.JEPA_ARM, result["rejected"])
        self.assertIsNone(v4.select_dm_v4_winner({v4.JEPA_ARM: jepa})["winner"])

    def test_gpu_rates(self):
        for gpu, expected in {
            "G4": 5.9, "NVIDIA RTX PRO 6000 Blackwell": 5.9, "A100-SXM4-40GB": 6.6,
            "A100-SXM4-80GB": 11.1, "NVIDIA H100": 11.5, "NVIDIA L4": 1.75, "unknown": 6.6,
        }.items():
            with self.subTest(gpu=gpu):
                self.assertEqual(v4.estimate_gpu_cu_per_hour(gpu), expected)

    def test_dry_run_without_cuda_or_site_packages(self):
        self.write_split("train")
        self.write_split("val")
        output = self.root / "out"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "COLAB_RELEASE_TAG": ""}
        subprocess.run(
            [sys.executable, "-S", str(PREP / "colab_dm_counterfactual_v4_lora.py"),
             "--dataset-dir", str(self.root), "--out-dir", str(output),
             "--drive-ckpt-dir", str(self.root / "ckpt"), "--dry-run", "--single-arm"],
            check=True, env=env,
        )
        plan = json.loads((output / "dm_lora_plan.json").read_text())
        self.assertEqual(set(plan["adapters"]), {v4.JEPA_ARM})
        self.assertEqual(plan["adapters"][v4.JEPA_ARM]["config"]["r"], 16)
        self.assertEqual(plan["holdout_splits"], ["val"])
        self.assertTrue(plan["jepa_aux"]["discrete_answer_labels"])
        self.assertEqual((plan["seed"], plan["epochs"], plan["batch_size"], plan["grad_accum"]),
                         (42, 3, 8, 1))
        self.assertFalse((self.root / "ckpt").exists())

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "sklearn")),
        "calibration requires NumPy, SciPy and scikit-learn",
    )
    def test_test_metrics_use_frozen_validation_temperature(self):
        import numpy as np

        scores = np.array([[8, 0], [0, 8], [5, 0], [0, 5]], dtype=float)
        gold = [0, 0, 1, 1]
        batches = [(scores, gold)]
        validation = {"temperature": 2.0, "temperature_fitted": True}
        result = v4.score_test_calibration(batches, validation)
        reference = v4.calibration_metrics([(scores / 2.0, gold)])["uncalibrated"]
        self.assertEqual(result["temperature"], 2.0)
        for key in ("nll", "auroc", "accuracy", "ece_15bin"):
            self.assertAlmostEqual(result["calibrated"][key], reference[key])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "spectral checks require NumPy")
    def test_discrete_answer_guardrails(self):
        import numpy as np

        rng = np.random.default_rng(42)
        basis = rng.normal(size=(6, 96))
        codes = np.vstack([np.eye(6), -np.ones(6), np.ones(6)])
        answers = (codes @ basis)[np.arange(200) % 8]
        views = {"context": rng.normal(size=(200, 96)), "answer": answers,
                 "predictor": rng.normal(size=(200, 96))}
        cfg = JepaAuxConfig(discrete_answer_labels=True)
        receipt = evaluate_jepa_guardrails(views, 20, 21, cfg)
        self.assertTrue(receipt["passed"], receipt["reasons"])
        answer = receipt["views"]["answer"]
        self.assertGreater(answer["effective_rank"], 4)
        self.assertLess(answer["effective_rank_ratio"], 0.10)
        default = evaluate_jepa_guardrails(views, 20, 20, JepaAuxConfig())
        self.assertTrue(default["views"]["answer"]["collapsed"])
        for name in ("context", "predictor", "answer"):
            bad = {**views, name: np.ones((200, 96))}
            self.assertFalse(evaluate_jepa_guardrails(bad, 20, 20, cfg)["passed"])
        self.assertFalse(evaluate_jepa_guardrails(views, 20, 21.01, cfg)["passed"])


if __name__ == "__main__":
    unittest.main()
