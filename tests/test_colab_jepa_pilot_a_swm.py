"""Standard-library-only tests, including when invoked directly with /usr/bin/python3."""

import copy
import importlib.util
import io
import json
import random
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_jepa_pilot_a_swm.py"
SPEC = importlib.util.spec_from_file_location("colab_jepa_pilot_a_swm", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pilot
SPEC.loader.exec_module(pilot)


class PilotTests(unittest.TestCase):
    def test_overlap_excludes_exactly_two_percent(self):
        train = " ".join(f"Token{i}" for i in range(13))
        exact = train.lower() + " " + " ".join(f"new{i}" for i in range(49))
        below = exact + " extra"
        kept, report = pilot.filter_13token_overlap([train], [train.upper(), exact, below, "clean"])
        self.assertEqual(kept, [2, 3])
        self.assertEqual(report, {"kept": 2, "dropped": 2, "max_kept_overlap": 1 / 51})

    def test_recall_and_auroc_ties(self):
        self.assertEqual(pilot.compute_auroc([0, 1, 0, 1], [0, 0.5, 0.5, 1]), 0.875)
        similarities = [[3, 0, 1], [1, 2, 3], [0, 1, 2]]
        self.assertAlmostEqual(pilot.compute_recall_at_k(similarities), 2 / 3)
        self.assertEqual(pilot.compute_recall_at_k(similarities, k=2), 1.0)

    def test_effective_rank(self):
        rng = random.Random(127)
        isotropic = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(128)]
        result = pilot.compute_effective_rank_and_collapse(isotropic)
        self.assertFalse(result["collapsed"])
        self.assertGreater(result["erank_ratio"], 0.85)
        constant = pilot.compute_effective_rank_and_collapse([[3.5] * 8] * 24)
        self.assertTrue(constant["collapsed"])
        self.assertEqual(constant["effective_rank"], 0.0)
        self.assertEqual(constant["min_std"], 0.0)
        correlated = pilot.compute_effective_rank_and_collapse([[i] * 16 for i in range(24)])
        self.assertAlmostEqual(correlated["effective_rank"], 1.0)
        self.assertTrue(correlated["collapsed"])

    def test_sigreg_gaussian_geometry(self):
        rng = random.Random(113)
        gaussian = [rng.gauss(0, 1) for _ in range(2048)]
        normal = pilot.sigreg_epps_pulley_penalty_stdlib(gaussian)
        collapsed = pilot.sigreg_epps_pulley_penalty_stdlib([0] * len(gaussian))
        self.assertGreater(normal, 0)
        self.assertLess(normal, collapsed / 50)

    def test_paired_bootstrap_and_promotion(self):
        labels = [0, 1] * 25
        baseline = [0.5] * len(labels)
        gain = pilot.paired_bootstrap_delta(labels, baseline, labels, pilot.compute_auroc)
        self.assertEqual(gain["delta_mean"], 0.5)
        self.assertEqual(gain["ci95_low"], 0.5)
        self.assertTrue(gain["clears_3pp_floor"])
        flat = pilot.paired_bootstrap_delta(labels, baseline, baseline, pilot.compute_auroc)
        self.assertFalse(flat["clears_3pp_floor"])
        receipt = {
            "g4_hours": 6.0,
            "overlap_report": {"max_kept_overlap": 0.019},
            "teacher_sha_before": "frozen",
            "teacher_sha_after": "frozen",
            "effective_rank": {"collapsed": False},
            "bootstrap_vs_frozen_baseline": {"escalation_auroc": gain},
            "shuffled_goal_degrades": True,
        }
        self.assertEqual(pilot.evaluate_jepa_pilot_a_gate(receipt), "GO_PROMOTE")
        receipt["bootstrap_vs_frozen_baseline"] = {
            "escalation_auroc": flat, "recall_at_1": {"delta_mean": 0.03, "ci95_low": 0.01}
        }
        self.assertEqual(pilot.evaluate_jepa_pilot_a_gate(receipt), "GO_PROMOTE")
        for key, value in {
            "g4_hours": 6.0001,
            "teacher_sha_after": "changed",
            "effective_rank": {"collapsed": True},
            "overlap_report": {"max_kept_overlap": 0.02},
            "bootstrap_vs_frozen_baseline": {"escalation_auroc": flat,
                                            "recall_at_1": {"delta_mean": 0.04, "ci95_low": 0}},
            "shuffled_goal_degrades": False,
        }.items():
            with self.subTest(key=key):
                failing = copy.deepcopy(receipt)
                failing[key] = value
                self.assertEqual(pilot.evaluate_jepa_pilot_a_gate(failing), "STOP_NO_PROMOTE")

    def test_native_bundle_pairs_and_filters_transitions(self):
        def row(request, decision, answer):
            return {"edge": "post_frontdoor", "features": {"request": request,
                    "candidate_answer": answer}, "labels": {"decision": decision}}

        shared = " ".join(f"train-{i}" for i in range(13))
        native = row("Clean question", "escalate", "Observed candidate answer")
        groups = ([row(shared, "accept", "Training answer")],
                  [row(shared.upper(), "accept", "Different answer"), native], [native])
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle.tar.gz"
            with tarfile.open(bundle, "w:gz") as archive:
                for name, rows in zip(pilot.INPUTS, groups):
                    data = "\n".join(map(json.dumps, rows)).encode()
                    member = tarfile.TarInfo(f"data/{name}")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            train, heldout, report = pilot._read_splits(bundle)
        self.assertEqual(len(train), 1)
        self.assertEqual((report["kept"], report["dropped"], report["duplicates_removed"]), (1, 1, 1))
        self.assertEqual(heldout[0].escalation, 1)
        self.assertEqual(heldout[0].skill, "post_frontdoor")
        self.assertEqual(heldout[0].goal, "Observed candidate answer")
        self.assertNotIn(heldout[0].goal, heldout[0].prior)

    def test_worker_failure_packs_stop_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.tar.gz"
            run = subprocess.run(
                ["/usr/bin/python3", "-S", str(SCRIPT), "--colab-run",
                 "--bundle", str(Path(directory) / "missing.tar.gz"), "--output", str(output)],
                capture_output=True, timeout=15,
            )
            self.assertEqual(run.returncode, 1)
            with tarfile.open(output, "r:gz") as archive:
                self.assertEqual(archive.getnames(), [pilot.RECEIPT])
                with archive.extractfile(pilot.RECEIPT) as stream:
                    receipt = json.load(stream)
            self.assertEqual(receipt["decision"], "STOP_NO_PROMOTE")
            self.assertIn("error", receipt)

    def test_plan_and_dry_run_on_bare_python(self):
        for mode in ("plan", "dry-run"):
            result = subprocess.run(
                ["/usr/bin/python3", "-S", str(SCRIPT), f"--{mode}"],
                capture_output=True, check=True, text=True,
            )
            plan = json.loads(result.stdout)
            self.assertEqual(plan["mode"], mode)
            self.assertEqual(plan["pilot"], "COLAB-JEPA-PILOT-A-SWM-ENCODER-1")
            self.assertEqual(set(plan["arms"]), set(pilot.ARMS))
            self.assertEqual(plan["wall_cap_seconds"], 3600)
            self.assertEqual(plan["g4_hours_cap"], 6)
            self.assertEqual(plan["output"], "/content/w7_t3_jepa_a_out.tar.gz")


if __name__ == "__main__":
    unittest.main()
