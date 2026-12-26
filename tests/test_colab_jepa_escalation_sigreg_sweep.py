"""Standard-library tests for the standalone Colab runner."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
          / "colab_jepa_escalation_sigreg_sweep.py")
SPEC = importlib.util.spec_from_file_location("sigreg_sweep", SCRIPT)
sweep = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sweep
SPEC.loader.exec_module(sweep)


def sweep_row(strength, **overrides):
    return {
        "lambda": strength,
        "auroc": 0.80,
        "recall_at_1": 0.60,
        "auroc_delta": 0.05,
        "auroc_ci95_low": 0.01,
        "erank_ratio": 0.11,
        "collapsed": False,
        "shuffled_goal_degrades": True,
        **overrides,
    }


class SigregSweepTests(unittest.TestCase):
    def test_validate_config(self):
        sweep.validate_sweep_config(sweep.DEFAULT_CONFIG)
        for override in (
            {"budget_cap_cu": 0.251},
            {"lambdas": sweep.LAMBDAS[:-1]},
            {"min_auroc_gain": 0.049},
            {"min_erank_ratio": 0.109},
            {"production_8000_mutation": True},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                sweep.validate_sweep_config({**sweep.DEFAULT_CONFIG, **override})

    def test_unified_prefers_auroc_then_recall(self):
        verdict = sweep.select_pareto_verdict([
            sweep_row(0.0, recall_at_1=0.90),
            sweep_row(1e-4, auroc=0.81, recall_at_1=0.55),
            sweep_row(3e-4, auroc=0.81, recall_at_1=0.62),
        ])
        self.assertEqual(verdict["decision"], "UNIFIED_PARETO_CHECKPOINT")
        self.assertEqual(verdict["best_lambda"], 3e-4)

    def test_dual_head_when_each_candidate_fails_a_gate(self):
        verdict = sweep.select_pareto_verdict([
            sweep_row(0.0, auroc=0.99, erank_ratio=0.109),
            sweep_row(1e-4, auroc=0.98, auroc_ci95_low=0.0),
            sweep_row(3e-4, collapsed=True),
            sweep_row(1e-3, shuffled_goal_degrades=False),
            sweep_row(3e-3, auroc_delta=0.049),
        ])
        self.assertEqual(verdict["decision"], "DUAL_HEAD_SEPARATION")
        self.assertIsNone(verdict["best_lambda"])

    def test_plan_from_standalone_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            upload = Path(directory) / "_s4_remote_job.py"
            shutil.copyfile(SCRIPT, upload)
            for mode in ("plan", "dry-run"):
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        [sys.executable, "-S", str(upload), f"--{mode}"],
                        cwd=directory, capture_output=True, text=True, check=True, timeout=10,
                    )
                    plan = json.loads(result.stdout)
                    self.assertEqual(plan["mode"], mode)
                    self.assertEqual(tuple(plan["lambdas"]), sweep.LAMBDAS)
                    self.assertEqual(plan["frozen_split"], "EIR@f75528a86")
                    self.assertEqual(plan["bootstrap_resamples"], 1000)
                    self.assertEqual(plan["wall_cap_seconds"], 600)
                    self.assertEqual(plan["budget_cap_cu"], 0.25)

    def test_failed_worker_replaces_output_with_receipt_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "result.tar.gz"
            output.write_text("stale output")
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT), "--colab-run",
                 "--bundle", str(root / "absent.tar.gz"), "--output", str(output)],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            with tarfile.open(output, "r:gz") as archive:
                self.assertEqual(archive.getnames(), [sweep.RECEIPT])
                with archive.extractfile(sweep.RECEIPT) as stream:
                    receipt = json.load(stream)
            self.assertEqual(receipt["decision"], "RUN_FAILED")
            self.assertIn("worker exited", receipt["error"])
            self.assertEqual(list(root.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
