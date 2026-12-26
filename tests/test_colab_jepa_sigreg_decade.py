"""Standard-library coverage for the decade SIGReg preset."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
          / "colab_jepa_escalation_sigreg_sweep.py")
SPEC = importlib.util.spec_from_file_location("sigreg_decade", SCRIPT)
sweep = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sweep
SPEC.loader.exec_module(sweep)


def row(**overrides):
    return {
        "lambda": 0.1, "auroc": 0.8, "recall_at_1": 0.6,
        "auroc_delta": 0.07, "auroc_ci95_low": 0.001,
        "erank_ratio": 0.11, "collapsed": False,
        "shuffled_goal_degrades": True, **overrides,
    }


class DecadeTests(unittest.TestCase):
    def test_decade_config(self):
        sweep.validate_sweep_config(sweep.DECADE_CONFIG, sweep.DECADE_LAMBDAS, 0.07)
        self.assertEqual(sweep.DECADE_LAMBDAS, (0.03, 0.06, 0.1, 0.2, 0.3))
        self.assertGreaterEqual(sweep.DECADE_CONFIG["min_auroc_gain"], 0.07)
        self.assertGreaterEqual(sweep.DECADE_CONFIG["min_erank_ratio"], 0.11)
        self.assertLessEqual(sweep.DECADE_CONFIG["budget_cap_cu"], 0.25)
        self.assertFalse(sweep.DECADE_CONFIG["production_8000_mutation"])

    def test_decade_pareto_gates(self):
        for candidate in (row(auroc_delta=0.069), row(erank_ratio=0.109),
                          row(shuffled_goal_degrades=False)):
            verdict = sweep.select_pareto_verdict(
                [candidate], min_auroc_gain=0.07, min_erank_ratio=0.11)
            self.assertEqual(verdict["decision"], "DUAL_HEAD_SEPARATION")
        verdict = sweep.select_pareto_verdict(
            [row()], min_auroc_gain=0.07, min_erank_ratio=0.11)
        self.assertEqual(verdict["decision"], "UNIFIED_PARETO_CHECKPOINT")

    def test_standalone_cli_preset_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            upload = Path(directory) / "runner.py"
            shutil.copyfile(SCRIPT, upload)
            for args, env in ((["--preset", "decade", "--plan"], {}),
                              (["--preset", "decade", "--dry-run"], {}),
                              (["--plan"], {"COLAB_SWEEP_PRESET": "decade"})):
                result = subprocess.run(
                    [sys.executable, "-S", str(upload), *args], cwd=directory,
                    env={**os.environ, **env}, capture_output=True, text=True,
                    check=True, timeout=10)
                plan = json.loads(result.stdout)
                self.assertEqual(plan["pilot"], sweep.DECADE_PILOT)
                self.assertEqual(tuple(plan["lambdas"]), sweep.DECADE_LAMBDAS)
                self.assertEqual(plan["receipt"], sweep.DECADE_RECEIPT)

    def test_failed_decade_worker_receipt_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "result.tar.gz"
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT), "--colab-run", "--preset", "decade",
                 "--bundle", str(root / "absent.tar.gz"), "--output", str(output)],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            with tarfile.open(output, "r:gz") as archive:
                names = archive.getnames()
                self.assertEqual(names, [sweep.DECADE_RECEIPT])
                with archive.extractfile(sweep.DECADE_RECEIPT) as stream:
                    receipt = json.load(stream)
            self.assertEqual(receipt["decision"], "RUN_FAILED")
            self.assertFalse((root / sweep.DECADE_CHECKPOINT).exists())
            self.assertNotIn(sweep.DECADE_CHECKPOINT, names)


if __name__ == "__main__":
    unittest.main()
