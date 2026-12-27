"""Offline regression tests, runnable with pytest or directly via python3 -S."""

import contextlib
import hashlib
import io
import importlib.util
import json
import random
import subprocess
import tarfile
import tempfile
from pathlib import Path
from unittest import TestCase, main, mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/colab_prep/openfrontier_10k"
RUNNER = SCRIPTS / "colab_openfrontier_gemini_repilot.py"


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier = load_script(SCRIPTS / "sympy_math_verifier.py")
repilot = load_script(RUNNER)


class MathVerifierTests(TestCase):
    def test_discussion_cases(self):
        self.assertEqual(len(verifier.DISCUSSION_4_TABLE_1_CASES), 5)
        for label, a, b in verifier.DISCUSSION_4_TABLE_1_CASES:
            with self.subTest(label=label):
                self.assertTrue(verifier.math_answers_equivalent(a, b)["equivalent"])

    def test_normalization(self):
        cases = [
            (r"Earlier \boxed{5}, finally $\boxed{{\dfrac{\mathbf{1}}{2}}}$.", r"\frac{1}{2}"),
            (r"\boxed{\frac{\boxed{1}}{2}}", r"\frac{{1}}{2}"),
            (r"g(0) = \left(\mathrm{2}\right) \cdot 3, where g is fixed.", "(2)*3"),
            (r"x = 42\,\text{units}.", "42"),
            (r"\boxed{3746.7 \text{(rounded to 1 decimal place)}}", "3746.7"),
            ("x = 42 units", "42"),
            (r"\sqrt2\quad+\,\frac12\;-\!\tfrac13", r"\sqrt{2}+\frac{1}{2}-\frac{1}{3}"),
            (r"x^{3}", "x^3"),
            (r"35^\circ", "35"),
            (r"35^{\circ}", "35"),
            ("35°", "35"),
            ("0 (the trivial group)", "0"),
            (r"3746.7 (\approx 3747)", "3746.7"),
            ("96 (1h 36)", "96"),
            ("(3,-1)", "(3,-1)"),
            ("f(x)", "f(x)"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(verifier.normalize_math_answer(raw), expected)

    def test_inequality_and_parse_failure(self):
        for a, b in [("42", "43"), ("2", "1"), ("1/2", "1/3"), ("x+1", "x+2"),
                     ("1000", "1001"), ("x=2", "y=2"), ("x=1,y=2", "2"),
                     ("x=2", "x"), ("x=2", "x=3"), ("(3,-1)", "(3,1)"), ("", ""),
                     ("not math", "also not math"), ("__import__('os')", "1"),
                     (r"\frac{1}{", "1")]:
            with self.subTest(a=a, b=b):
                self.assertFalse(verifier.math_answers_equivalent(a, b)["equivalent"])

    def test_chain_compares_result_segments(self):
        for chain, standalone in [
            (r"E[X_{100}] = (101/100)^{100} = 1.01^{100} \approx 2.705", "1.01^{100}"),
            (r"\operatorname{tg}\alpha\operatorname{tg}\beta = -\frac{1}{p}", r"-\frac{1}{p}"),
            (r"\sqrt{2} \approx 1.414", "1.414"),
        ]:
            with self.subTest(chain=chain):
                self.assertTrue(verifier.math_answers_equivalent(chain, standalone)["equivalent"])
                self.assertTrue(verifier.math_answers_equivalent(standalone, chain)["equivalent"])

    def test_bare_python_numeric_fallback(self):
        fraction = r"\frac{1}{2}"
        code = (
            "import runpy; "
            f"v = runpy.run_path({str(SCRIPTS / 'sympy_math_verifier.py')!r}); "
            "compare = v['math_answers_equivalent']; "
            "assert compare('3746.7', '3747')['method'] == 'python_numeric'; "
            "assert compare('3746.7', '3747')['equivalent']; "
            "assert not compare('3746.7', '3747', rel_tol=1e-5)['equivalent']; "
            f"assert compare({fraction!r}, '.5')['equivalent']"
        )
        subprocess.run(["python3", "-E", "-S", "-c", code], check=True)

    def test_symbolic_when_installed(self):
        if importlib.util.find_spec("sympy") is None:
            self.skipTest("SymPy is optional")
        for a, b in [(r"\sqrt{8}", r"2\sqrt{2}"), (r"\sin(\pi/2)", "1"),
                     (r"e^{0}", "1"), (r"\infty", "infinity"), ("x+x", "2*x")]:
            with self.subTest(a=a, b=b):
                result = verifier.math_answers_equivalent(a, b)
                self.assertTrue(result["equivalent"])
                self.assertEqual(result["method"], "sympy_symbolic")

    def test_audit_and_filters(self):
        win = {"id": "win", "ground_truth": "3747", "status": "numeric_mismatch",
               "chosen": {"answer": "3746.7", "model": "same"},
               "rejected": {"answer": "3800", "model": "same"}}
        flip = {**win, "id": "flip", "chosen": win["rejected"], "rejected": win["chosen"]}
        unresolved = {**win, "id": "unknown", "chosen": {"answer": "cannot parse"}}
        either = {"id": "tie", "answer": "2", "chosen": "2", "rejected": "2.0"}
        scalar = {"id": "scalar", "answer": "3746.7", "ground_truth": "3747",
                  "reason": "numeric_mismatch", "reward": 0}
        group = {"id": "group", "ground_truth": "3747",
                 "rollouts": [{"answer": "3746.7", "advantage": -1, "model": "same"},
                              {"answer": "3800", "advantage": 1, "model": "same"}]}
        stable = {**group, "id": "stable", "rollouts": [
            {"answer": "3746.7", "advantage": 1}, {"answer": "3800", "advantage": -1},
        ]}
        unsafe = {**group, "id": "unsafe", "rollouts": [
            {"answer": "cannot parse", "reason": "math_mismatch"}, {"answer": "3800"},
        ]}
        self.assertEqual(verifier.filter_preference_rows_for_dpo(
            [win, flip, unresolved, either]), [win])
        self.assertEqual(verifier.filter_rollout_groups_for_grpo([group, stable, unsafe]), [stable])
        audit = verifier.audit_math_mismatch_rows([win, flip, unresolved, scalar, group, unsafe])
        self.assertEqual(audit["row_count"], 6)
        self.assertEqual(audit["flips"], 3)
        self.assertEqual(audit["advantage_flips"], 1)
        self.assertEqual(audit["unresolved"], 2)
        self.assertEqual(audit["same_model_pairs"], ["win", "flip", "group"])


class RepilotTests(TestCase):
    def test_provenance(self):
        row = next(repilot._synthetic_rows())
        rows = [row, {**row, "model": "anthropic/claude-opus-4"},
                {**row, "model": "google/gemini-4-neon"},
                {**row, "model": repilot.SOURCE_MODEL + " "}, {"reasoning": "Reasoning"},
                {**row, "reasoning": "  "}, {**row, "reasoning": None},
                {**row, "reasoning_summary": "Summarized"}]
        self.assertEqual(repilot.filter_gemini_unsummarized(rows), [row])
        self.assertEqual(repilot.filter_gemini_unsummarized(rows, min_think_chars=30), [])

    def test_real_seeded_split_and_decontamination(self):
        shared = [f"shared_{token}" for token in range(13)]

        def make_row(index, tokens):
            return {"id": index, "prompt": " ".join(tokens)}

        # One shared shingle out of 50 is excluded at the exact 2% boundary.
        original = make_row(0, shared + [f"a_{index}" for index in range(49)])
        at_boundary = make_row(1, shared + [f"b_{index}" for index in range(49)])
        below_boundary = make_row(2, shared + [f"c_{index}" for index in range(50)])
        # Give the sealed row 51 shingles so the third row's overlap is <2%.
        original["prompt"] += " a_extra"
        fillers = [make_row(index, [f"prompt_{index}"]) for index in range(3, 525)]
        rows = [original, at_boundary, below_boundary, *fillers,
                {"id": "duplicate", "prompt": " PROMPT_3  "}]
        # Control ordering for the threshold case, then exercise the real hash ordering.
        with mock.patch.object(repilot, "_digest", side_effect=lambda pair: (
                600 if pair[1]["id"] in (1, 2, "duplicate") else pair[1]["id"]
        )):
            train, holdout = repilot.sealed_split(rows)
            self.assertIn(original, holdout)
            self.assertNotIn(at_boundary, train)
            self.assertIn(below_boundary, train)
        train, holdout = repilot.sealed_split(rows)
        random.Random(7).shuffle(rows)
        self.assertEqual(repilot.sealed_split(rows), (train, holdout))
        self.assertEqual(len(holdout), 500)
        self.assertTrue({row["id"] for row in train}.isdisjoint(row["id"] for row in holdout))
        self.assertTrue({repilot._prompt_tokens(row) for row in train}.isdisjoint(
            repilot._prompt_tokens(row) for row in holdout))
        with self.assertRaises(ValueError):
            repilot.sealed_split(rows[:499])

    def test_gate_fail_closed_and_preserves_receipt(self):
        budgets = {str(budget): {"think_integrity_rate": 0.90, "unended_count": 50,
                                 "evaluated_count": 64} for budget in repilot.BUDGETS}
        good = {"thinking_budgets": budgets, "eval_sample_count": 64,
                "holdout_ppl": 10.2, "base_ppl": 10, "mean_kld_vs_base": 0.15,
                "non_gemini_train_rows": 0, "elapsed_cu": 60}
        self.assertEqual(repilot.evaluate_openfrontier_repilot_gate(good), "GO_PROMOTE")
        for key, value in [
            ("thinking_budgets", {**budgets, "2048": {
                **budgets["2048"], "think_integrity_rate": 0.899,
            }}),
            ("thinking_budgets", {**budgets, "8192": {
                **budgets["8192"], "evaluated_count": 63,
            }}),
            ("eval_sample_count", 500),
            ("thinking_budgets", {}), ("holdout_ppl", 10.21), ("mean_kld_vs_base", 0.151),
            ("mean_kld_vs_base", float("nan")), ("non_gemini_train_rows", 1),
            ("elapsed_cu", 60.01), ("elapsed_cu", True), ("base_ppl", None),
        ]:
            with self.subTest(key=key, value=value):
                self.assertEqual(repilot.evaluate_openfrontier_repilot_gate(
                    {**good, key: value}), "STOP_NO_PROMOTE")
        self.assertEqual(repilot.evaluate_openfrontier_repilot_gate({}), "STOP_NO_PROMOTE")
        self.assertEqual(good["thinking_budgets"]["2048"]["unended_count"], 50)

    def test_generation_integrity_requires_answer_eos_and_budget(self):
        class Tokenizer:
            eos_token_id = 9
            all_special_ids = [1, 2, 8, 9]
            pieces = {1: "<think>", 2: "</think>", 3: " work", 4: " answer", 8: "<pad>"}

            def convert_tokens_to_ids(self, tag):
                return {"<think>": 1, "</think>": 2}[tag]

            def decode(self, ids, **kwargs):
                return "".join(self.pieces[token] for token in ids)

        tokenizer = Tokenizer()
        records = [repilot._generated_record(tokenizer, ids, 1) for ids in (
            [1, 3, 2, 4, 9], [1, 3, 2, 4], [1, 3, 2, 9],
            [1, 3, 3, 2, 4, 9], [1, 3, 9], [1, 3, 2, 8, 4, 9],
        )]
        self.assertEqual(records, [(True, True, 1), (False, False, 1), (False, True, 1),
                                   (False, True, 2), (False, False, 1), (False, True, 1)])
        metrics = repilot._thinking_metrics(records)
        self.assertEqual(metrics["think_integrity_rate"], 1 / 6)
        self.assertEqual(metrics["unended_count"], 2)
        self.assertEqual(metrics["mean_think_tokens"], 7 / 6)

    def test_archive_contains_adapter_only_on_promotion(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}")
            destination = root / "bundle.tar.gz"
            for decision in ("STOP_NO_PROMOTE", "GO_PROMOTE"):
                receipt = {"decision": decision, "thinking_budgets": {"2048": {"unended_count": 3}}}
                repilot._archive(receipt, adapter, destination)
                with tarfile.open(destination) as archive:
                    self.assertEqual(json.load(archive.extractfile(repilot.RECEIPT)), receipt)
                    self.assertEqual("adapter/adapter_config.json" in archive.getnames(),
                                     decision == "GO_PROMOTE")

    def test_headless_colab_output_and_defaults(self):
        with tempfile.TemporaryDirectory() as workspace:
            content = Path(workspace) / "content"
            content.mkdir()
            with (mock.patch.object(repilot, "CONTENT", content),
                  mock.patch.object(repilot, "_run_colab") as run,
                  mock.patch.object(repilot, "_archive")):
                repilot.main([])
                args, receipt, *_ = run.call_args.args
                self.assertEqual(args.output_dir, content / "openfrontier_gemini_repilot")
                self.assertEqual(receipt["eval_sample_count"], 64)
                self.assertEqual(receipt["cu_per_hour_budget_rate"], 6.6)

                drive = content / "drive/MyDrive"
                drive.mkdir(parents=True)
                repilot.main(["--colab-run"])
                self.assertEqual(run.call_args.args[0].output_dir,
                                 drive / "openfrontier_gemini_repilot")

                output = content / "custom"
                repilot.main(["--colab-run", "--output-dir", str(output),
                              "--eval-sample-count", "500", "--cu-per-hour", "5.9"])
                args, receipt, *_ = run.call_args.args
                self.assertEqual(args.output_dir, output)
                self.assertEqual(receipt["eval_sample_count"], 500)
                self.assertEqual(receipt["cu_per_hour_budget_rate"], 5.9)

                for flags in (["--eval-sample-count", "501"], ["--eval-sample-count", "0"],
                              ["--cu-per-hour", "1.4"],
                              ["--output-dir", str(content.parent / "outside")]):
                    with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as error:
                            repilot.main(["--colab-run", *flags])
                        self.assertEqual(error.exception.code, 2)

    def test_bare_python_cli(self):
        with tempfile.TemporaryDirectory() as workspace:
            output = Path(workspace) / "output"
            command = ["python3", "-S", str(RUNNER), "--output-dir", str(output)]
            plan = json.loads(subprocess.check_output([*command, "--plan"]))
            self.assertFalse(output.exists())
            self.assertEqual(plan["requested_thinking_budgets"], [2048, 4096, 8192])
            self.assertEqual(plan["wikitext2_tokens"], 16384)
            self.assertEqual(plan["max_steps"], 300)
            self.assertEqual(plan["jepa_aux_lambda"], 0)
            receipt = json.loads(subprocess.check_output(
                [*command, "--dry-run", "--eval-sample-count", "7"],
            ))
            self.assertEqual(receipt["eval_sample_count"], 7)
            self.assertEqual(receipt["decision"], "STOP_NO_PROMOTE")
            self.assertEqual(receipt["elapsed_cu"], 0)
            self.assertEqual(receipt["non_gemini_train_rows"], 0)
            seal = (output / "holdout_manifest.json").read_bytes()
            self.assertEqual(len(json.loads(seal)["row_sha256"]), 500)
            self.assertEqual(hashlib.sha256(seal).hexdigest(), receipt["holdout_sha256"])
            self.assertEqual(json.loads((output / repilot.RECEIPT).read_bytes()), receipt)


if __name__ == "__main__":
    main()
