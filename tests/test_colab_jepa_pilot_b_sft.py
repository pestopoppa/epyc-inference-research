"""Pilot B tests runnable directly with /usr/bin/python3."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_jepa_pilot_b_sft.py"
SPEC = importlib.util.spec_from_file_location("colab_jepa_pilot_b_sft", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class PilotBTests(unittest.TestCase):
    def test_requires_untouched_base(self):
        config = copy.deepcopy(pilot.CONFIG)
        pilot.validate_pilot_b_config(config)
        del config["arms"]["untouched_base"]
        with self.assertRaisesRegex(ValueError, "untouched_base"):
            pilot.validate_pilot_b_config(config)

    def test_budget_and_matching_validation(self):
        for key, value in (("budget_cap_g4_hours", 8.001), ("overlap_13token", 0.02),
                           ("ema_decay", 0.9), ("jepa_lambda", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.validate_pilot_b_config(dict(pilot.CONFIG, **{key: value}))
        for key in ("seed", "step_budget"):
            config = copy.deepcopy(pilot.CONFIG)
            config["arms"]["plain_sft"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.validate_pilot_b_config(config)

    def test_cosine_math(self):
        for target, expected in (([1, 0], 0), ([0, 1], 1), ([-1, 0], 2)):
            with self.subTest(target=target):
                self.assertAlmostEqual(pilot.cosine_jepa_loss_stdlib([[1, 0]], [target]), expected)
        self.assertAlmostEqual(pilot.cosine_jepa_loss_stdlib([[1, 0]] * 2, [[1, 0], [0, 1]]), 0.5)
        with self.assertRaises(ValueError):
            pilot.cosine_jepa_loss_stdlib([[1, 0]], [[1]])

    def test_spectral_rank(self):
        constant = pilot.spectral_rank_diagnostics_stdlib([[5, 6]] * 4)
        line = pilot.spectral_rank_diagnostics_stdlib([[1, 1], [2, 2], [3, 3]])
        spread = pilot.spectral_rank_diagnostics_stdlib([[1, 0], [-1, 0], [0, 1], [0, -1]])
        wide = pilot.spectral_rank_diagnostics_stdlib([[1, 0, 1, 0], [0, 1, 0, 1], [-1, -1, -1, -1]])
        self.assertTrue(constant["collapsed"])
        self.assertEqual(constant["effective_rank"], 0)
        self.assertTrue(line["collapsed"])
        self.assertAlmostEqual(line["top_singular_ratio"], 1)
        self.assertFalse(spread["collapsed"])
        self.assertAlmostEqual(spread["effective_rank"], 2)
        self.assertAlmostEqual(spread["top_singular_ratio"], 0.5)
        self.assertFalse(wide["collapsed"])

    def test_bootstrap_and_gate(self):
        base, sft, jepa = ([1] * n + [0] * (180 - n) for n in (72, 90, 108))
        result = pilot.paired_bootstrap_3arm(base, sft, jepa)
        self.assertEqual(result, pilot.paired_bootstrap_3arm(base, sft, jepa))
        self.assertAlmostEqual(result["jepa_minus_base"]["delta"], 0.20)
        self.assertAlmostEqual(result["jepa_minus_sft"]["delta"], 0.10)
        self.assertGreater(result["jepa_minus_sft"]["ci_low"], 0)
        self.assertTrue(result["clears_3pp_both"])
        weak = [1] * 95 + [0] * 85
        self.assertFalse(pilot.paired_bootstrap_3arm(base, sft, weak)["clears_3pp_both"])

        spectral = {view: {"collapsed": False} for view in ("context", "answer")}
        receipt = {
            "g4_hours": 8, "overlap_13token": 0.019,
            "arms": {
                "untouched_base": {"ppl": 10, "correct": base},
                "plain_sft": {"ppl": 9, "correct": sft},
                "jepa_aux_sft": {"ppl": 9.18, "correct": jepa, "spectral": spectral},
            },
        }
        self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(receipt), "GO_PROMOTE")
        collapsed = dict(spectral, predictor={"collapsed": True})
        for field, value in (("ppl", 9.19), ("correct", weak), ("spectral", collapsed)):
            changed = copy.deepcopy(receipt)
            changed["arms"]["jepa_aux_sft"][field] = value
            with self.subTest(field=field):
                self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(changed), "STOP_NO_PROMOTE")
        for key, value in (("overlap_13token", 0.02), ("g4_hours", 8.01)):
            self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(dict(receipt, **{key: value})),
                             "STOP_NO_PROMOTE")
        del receipt["arms"]["untouched_base"]
        self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(receipt), "STOP_NO_PROMOTE")

    def test_overlap_and_code_qa(self):
        tokens = list(range(13))
        self.assertEqual(pilot._overlap_13token([tokens], [tokens, tokens]), 1)
        self.assertEqual(pilot._overlap_13token([tokens[:7], tokens[7:]], [tokens]), 0)
        item = pilot._mbpp_item({
            "task_id": 1, "text": "Add the numbers.", "test_list": ["assert add(1, 2) == 3"],
        })
        self.assertIn("add(1, 2)", item[2])
        self.assertEqual(pilot._correct("mbpp", "3", item[4]), 1)
        self.assertEqual(pilot._correct("mbpp", "1 + 2", item[4]), 0)

    def test_plan_cli(self):
        plan = json.loads(subprocess.check_output([sys.executable, "-S", str(SCRIPT), "--plan"]))
        self.assertEqual(plan["pilot"], "COLAB-JEPA-PILOT-B-AUX-SFT-1")
        self.assertEqual(plan["backbone"], "Qwen/Qwen3-1.7B")
        self.assertEqual(set(plan["config"]["arms"]), set(pilot.ARMS))
        self.assertEqual(plan["config"]["arms"]["plain_sft"]["step_budget"], 300)
        self.assertEqual(plan["eval_items"], {"gsm8k": 120, "mbpp_code_qa": 60})
        self.assertEqual(plan["wall_seconds"], 3600)

    def test_archive_only_includes_promoted_adapter(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            output = directory / "pilot.tar.gz"
            adapter = directory / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
            for decision in (pilot.GO, pilot.STOP):
                receipt = {"decision": decision}
                pilot._write_receipt(directory, receipt)
                pilot._pack(directory, output, receipt)
                with tarfile.open(output) as archive:
                    self.assertIn(pilot.RECEIPT, archive.getnames())
                    self.assertEqual("adapter/adapter_model.safetensors" in archive.getnames(),
                                     decision == pilot.GO)


if __name__ == "__main__":
    unittest.main()
