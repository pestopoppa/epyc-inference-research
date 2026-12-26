"""Powered Pilot B tests using only the standard library."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_jepa_pilot_b_sft.py"
SPEC = importlib.util.spec_from_file_location("colab_jepa_pilot_b_sft", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class PoweredPilotBTests(unittest.TestCase):
    def test_config_and_standalone_plan(self):
        for args, env_preset in (
            (["--preset", "n600", "--plan"], "pilot"),
            (["--preset", "n600", "--dry-run"], "pilot"),
            (["--plan"], "n600"),
        ):
            with self.subTest(args=args, env_preset=env_preset):
                plan = json.loads(subprocess.check_output(
                    [sys.executable, "-S", str(SCRIPT), *args],
                    env=dict(os.environ, COLAB_PILOT_B_PRESET=env_preset),
                ))
                self.assertEqual(plan["pilot"], "COLAB-JEPA-PILOT-B-POWERED-N600-1")
                self.assertEqual(plan["receipt"], "JEPA-PILOT-B-POWERED-N600-1.json")
                self.assertEqual(plan["archive"], "/content/w7b_t2_jepa_b_n600_out.tar.gz")
                self.assertEqual(plan["eval_items"], {"gsm8k": 360, "mbpp_code_qa": 240})
                self.assertEqual(plan["eval_count"], 600)
                self.assertEqual(plan["eval_batch_size"], 32)
                self.assertLessEqual(plan["wall_seconds"], 1500)
                self.assertEqual(plan["budget_cap_cu"], 1.0)
                self.assertEqual(plan["bootstrap_resamples"], 1000)
                self.assertEqual(plan["wikitext2_ppl_tokens"], 65_000)
                self.assertEqual((plan["lora"]["rank"], plan["lora"]["alpha"]), (16, 32))
                self.assertEqual(plan["config"]["arms"], {
                    "untouched_base": {},
                    "plain_sft": {"step_budget": 300, "seed": 42},
                    "jepa_aux_sft": {"step_budget": 300, "seed": 42},
                })
                self.assertEqual(plan["config"]["jepa_lambda"], 0.25)
                self.assertEqual(plan["config"]["ema_decay"], 0.996)
                pilot.validate_pilot_b_config(dict(plan["config"], overlap_13token=0))
                with self.assertRaises(ValueError):
                    pilot.validate_pilot_b_config(dict(plan["config"], overlap_13token=0.001))

    def test_sampling_and_dynamic_dataset_accuracy(self):
        gsm_row = {"question": "Add 1 and 2.", "answer": "#### 3"}
        gsm = {"train": [gsm_row] * 650, "test": [gsm_row] * 400}

        def mbpp_rows(ids):
            return [
                {"text": "Add the numbers.", "task_id": i, "test_list": ["assert add(1, 2) == 3"]}
                for i in ids
            ]

        mbpp = {
            "train": mbpp_rows(range(10)),
            "test": mbpp_rows(range(100, 330)),
            "validation": mbpp_rows(range(400, 430)),
        }
        mbpp["test"].append({"test_list": ["assert add(1, 2)"]})

        def load_dataset(name, _variant):
            return gsm if name == "openai/gsm8k" else mbpp

        train, held_out = pilot._load_preset_items(load_dataset, True)
        self.assertEqual(len(train), 610)
        self.assertEqual([item[1] for item in train if item[0] == "mbpp"], list(range(10)))
        self.assertEqual(
            [item[1] for item in held_out if item[0] == "gsm8k"],
            random.Random(42).sample(range(400), 360),
        )
        self.assertEqual(
            [item[1] for item in held_out if item[0] == "mbpp"],
            random.Random(42).sample([*range(100, 330), *range(400, 430)], 240),
        )
        indices = pilot._dataset_indices(held_out)
        self.assertEqual({name: len(items) for name, items in indices.items()},
                         {"gsm8k": 360, "mbpp_code_qa": 240})
        scores = [1] * 90 + [0] * 270 + [1] * 180 + [0] * 60
        self.assertEqual(pilot._accuracy_by_dataset(scores, indices),
                         {"gsm8k": 0.25, "mbpp_code_qa": 0.75})

    def test_gate_thresholds_and_independent_violations(self):
        spectral = {view: {"collapsed": False} for view in ("context", "answer")}
        receipt = {
            "pilot": pilot.N600_PILOT, "g4_hours": 0.2, "overlap_13token": 0.0,
            "arms": {
                "untouched_base": {"ppl": 11, "correct": [1] * 282 + [0] * 318},
                "plain_sft": {"ppl": 10, "correct": [1] * 282 + [0] * 318},
                "jepa_aux_sft": {
                    "ppl": 10.2, "correct": [1] * 300 + [0] * 300,
                    "spectral": dict(spectral, predictor={"collapsed": False}),
                },
            },
        }
        self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(receipt), pilot.GO)
        self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(
            dict(receipt, overlap_13token=0.00001)
        ), pilot.STOP)

        short = copy.deepcopy(receipt)
        for arm, correct in zip(pilot.ARMS, (50, 60, 90), strict=True):
            short["arms"][arm]["correct"] = [1] * correct + [0] * (180 - correct)
        self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(short), pilot.STOP)

        jepa = receipt["arms"]["jepa_aux_sft"]
        for field, value in (
            ("ppl", 10.20001),
            ("spectral", dict(spectral, predictor={"collapsed": True})),
        ):
            changed = copy.deepcopy(receipt)
            changed["arms"]["jepa_aux_sft"][field] = value
            with self.subTest(field=field):
                self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(changed), pilot.STOP)

        weak = [1] * 283 + [0] * 317
        crossing = [0] * 159 + [1] * 282 + [0] * 159
        contrast = pilot.paired_bootstrap_3arm(crossing, crossing, jepa["correct"])["jepa_minus_base"]
        self.assertEqual(contrast["delta"], 0.03)
        self.assertLess(contrast["ci_low"], 0.0)
        for arm in pilot.ARMS[:2]:
            for label, scores in (("subthreshold gain", weak), ("CI crossing zero", crossing)):
                with self.subTest(arm=arm, violation=label):
                    changed = copy.deepcopy(receipt)
                    changed["arms"][arm]["correct"] = scores
                    self.assertEqual(pilot.evaluate_jepa_pilot_b_gate(changed), pilot.STOP)


if __name__ == "__main__":
    unittest.main()
