"""CPU-only reference tests. Also runnable with python3 -m unittest discovery."""
import copy
from fractions import Fraction
import importlib.util
import inspect
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COLAB = ROOT / "scripts" / "colab_prep"
sys.path.insert(0, str(COLAB))
import colab_packing_npo_metrics as metrics  # noqa: E402
import verify_tables  # noqa: E402


def attention_objective(tokens, attention, active, targets, weights=None):
    """Scalar causal sum model with analytical backward into every input activation."""
    losses = [Fraction(0)] * len(tokens)
    gradients = [Fraction(0)] * len(tokens)
    for row, (keep, target) in enumerate(zip(active, targets)):
        if keep:
            parents = [i for i, allowed in enumerate(attention[row]) if allowed]
            residual = sum(tokens[i] for i in parents) - target
            weight = weights[row] if weights is not None else 1
            losses[row] = weight * residual ** 2
            for i in parents:
                gradients[i] += 2 * weight * residual
    return losses, gradients


def physical_mask(pack):
    restore = pack["restore_indices"]
    logical = metrics.build_block_diagonal_causal_mask(pack["logical_cu_seqlens"], len(restore))
    width = len(pack["input_ids"])
    mask = [[False] * width for _ in range(width)]
    for i, row in enumerate(logical):
        for j, allowed in enumerate(row):
            mask[restore[i]][restore[j]] = allowed
    return mask


def pack_objective(pack):
    tokens = pack["input_ids"]
    return attention_objective(tokens, physical_mask(pack), pack["label_shift_mask"], tokens[1:] + [0])


def telemetry():
    return dict(
        packing_stats=dict(packed_tokens=100, padded_tokens=160, packed_vs_padded_ratio=1.6,
                           claims_1_5x=True, cross_boundary_attention_leakage=False,
                           cross_boundary_label_shift_leakage=False),
        forgetting_metrics=metrics.compute_npo_forgetting_metrics([0.5], [0.6]),
        logprob_summary=metrics.log_topk_tail_logprobs_fp64([1, 2, 3]),
    )


class PackingTests(unittest.TestCase):
    def test_exact_attention_and_shift_boundaries(self):
        pack = metrics.pack_flat_sequences([[7, 8, 9], [], [4, 5]], alignment=4, tail_pad_to=12)
        self.assertEqual(list(pack["logical_cu_seqlens"]), [0, 3, 3, 5])
        self.assertEqual(list(pack["physical_cu_seqlens"]), [0, 4, 4, 8])
        self.assertEqual(pack["logical_cu_seqlens"].itemsize, 4)
        self.assertEqual(pack["physical_cu_seqlens"].itemsize, 4)
        self.assertEqual(pack["restore_indices"], [0, 1, 2, 4, 5])
        self.assertEqual(pack["sample_ids"], [0, 0, 0, -1, 2, 2] + [-1] * 6)
        self.assertEqual(pack["position_ids"], [0, 1, 2, 0, 0, 1] + [0] * 6)
        self.assertEqual(pack["label_shift_mask"], [True, True, False, False, True] + [False] * 7)
        expected = [{0}, {0, 1}, {0, 1, 2}, set(), {4}, {4, 5}] + [set()] * 6
        self.assertEqual([{j for j, keep in enumerate(row) if keep} for row in physical_mask(pack)], expected)
        with self.assertRaises(ValueError):
            metrics.pack_flat_sequences([[1, 2]], alignment=4, tail_pad_to=2)

    def test_padded_flat_and_aligned_loss_gradient_parity(self):
        rows = [[1, 4, 9], [2, 5], [3, 2, 9, 0, 5]]
        width = max(map(len, rows))
        padded_losses, padded_grads, padded_masks = [], [], []
        for row in rows:
            tokens = row + [0] * (width - len(row))
            mask = [[j <= i < len(row) for j in range(width)] for i in range(width)]
            active = [i + 1 < len(row) for i in range(width)]
            losses, grads = attention_objective(tokens, mask, active, tokens[1:] + [0])
            padded_losses.append(losses)
            padded_masks.append(active)
            padded_grads.extend(grads[:len(row)])
        baseline = metrics.compute_token_mean_loss(padded_losses, padded_masks)
        denominator = sum(len(row) - 1 for row in rows)
        for alignment in (1, 4, 8):
            pack = metrics.pack_flat_sequences(rows, alignment=alignment, tail_pad_to=32)
            losses, grads = pack_objective(pack)
            self.assertEqual(metrics.compute_token_mean_loss([losses], [pack["label_shift_mask"]]), baseline)
            self.assertEqual([Fraction(grads[i], denominator) for i in pack["restore_indices"]],
                             [Fraction(g, denominator) for g in padded_grads])
            self.assertTrue(all(g == 0 for g, valid in zip(grads, pack["valid_mask"]) if not valid))
        counts = [2, 5]
        part_a = metrics.compute_token_mean_loss(padded_losses[:1], padded_masks[:1], counts)
        part_b = metrics.compute_token_mean_loss(padded_losses[1:], padded_masks[1:], counts)
        self.assertAlmostEqual(part_a + part_b, baseline, places=14)
        self.assertNotEqual(
            (metrics.compute_token_mean_loss(padded_losses[:1], padded_masks[:1]) +
             metrics.compute_token_mean_loss(padded_losses[1:], padded_masks[1:])) / 2, baseline)

    def test_prefix_tree_forward_and_summed_gradient(self):
        prefix, suffixes = [1, 4, 2, 3], [[7, 8], [5], [9, 6], []]
        tree = metrics.pack_grpo_prefix_tree(prefix, suffixes)
        tokens, attention = tree["input_ids"], tree["ancestor_mask"]
        tree_loss, tree_grads = attention_objective(tokens, attention, [True] * len(tokens),
                                                   [1] * len(tokens), tree["multiplicity_weights"])
        flat_loss, flat_grads = 0, [Fraction(0)] * len(tokens)
        for branch, restore in zip(suffixes, tree["branch_restore_indices"]):
            full = prefix + branch
            mask = metrics.build_block_diagonal_causal_mask([0, len(full)], len(full))
            self.assertEqual([tree["position_ids"][i] for i in restore], list(range(len(full))))
            for i, physical in enumerate(restore):
                self.assertEqual({j for j, keep in enumerate(attention[physical]) if keep},
                                 set(restore[:i + 1]))
            loss, grad = attention_objective(full, mask, [True] * len(full), [1] * len(full))
            flat_loss += sum(loss)
            for i, value in zip(restore, grad):
                flat_grads[i] += value
        self.assertEqual(sum(tree_loss), flat_loss)
        self.assertEqual(tree_grads, flat_grads)
        self.assertEqual(tree["recommended_layout"], "tree")
        self.assertEqual(metrics.pack_grpo_prefix_tree([1], [[2] * 10, [3] * 10])["recommended_layout"], "flat")

    def test_kk_and_token_efficiency(self):
        for lengths in ([1200, 320, 4096, 640], [64] * 40 + [256] * 16 + [2048, 4096, 8192]):
            cap = max(lengths)
            batches = metrics.karmarkar_karp_dynamic_batch(lengths, cap, alignment=32)
            physical = [
                metrics.pack_flat_sequences([[0] * lengths[i] for i in batch], 32)["physical_cu_seqlens"][-1]
                for batch in batches
            ]
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(lengths))))
            self.assertLessEqual(max(physical), cap)
            self.assertGreaterEqual(len(lengths) * max(lengths) / sum(physical), 1.5)
        self.assertEqual(len(metrics.karmarkar_karp_dynamic_batch([6, 6, 6], 10)), 3)
        for lengths in ([11], [9]):
            with self.assertRaises(ValueError):
                metrics.karmarkar_karp_dynamic_batch(lengths, 10, alignment=4)
        self.assertEqual(metrics.karmarkar_karp_dynamic_batch([], 10), [])

    def test_training_supervision(self):
        examples = [([9, 1, 2], [-100, 1, 2]), ([7, 4], [7, 4]), ([5], [5])]
        seen = {}
        for layout, supervision in metrics.iter_packed_supervision(examples, 8, alignment=4):
            for sample, predictors, targets in supervision:
                self.assertTrue(all(layout["label_shift_mask"][i] for i in predictors))
                self.assertEqual([layout["input_ids"][i + 1] for i in predictors], targets)
                seen[sample] = targets
        self.assertEqual(seen, {0: [1, 2], 1: [4], 2: []})


class TelemetryTests(unittest.TestCase):
    def test_fp64_topk_and_tail(self):
        rng = random.Random(42)
        logits = [rng.uniform(-90, 15) + 1e5 for _ in range(500)] + [100015.0] * 2
        trace = metrics.log_topk_tail_logprobs_fp64(logits)
        ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
        self.assertEqual(trace["topk_token_ids"], ranked[:128])
        total = math.fsum(math.exp(x) for x in [*trace["topk_logprobs"], trace["tail_logprob"]])
        self.assertLess(abs(total - 1), 1e-12)
        self.assertAlmostEqual(math.exp(trace["tail_logprob"]),
                               math.fsum(math.exp(logits[i] - max(logits)) for i in ranked[128:]) /
                               math.fsum(math.exp(x - max(logits)) for x in logits), places=14)
        self.assertEqual(metrics.log_topk_tail_logprobs_fp64([2])["tail_logprob"], -math.inf)
        self.assertEqual(metrics.log_topk_tail_logprobs_fp64([2], k=0)["tail_logprob"], 0)

    def test_temperature_recovers_pure_sharpening(self):
        targets = [0, 0, 0, 0, 1]
        log_odds = math.log(4)
        base, post = [[log_odds, 0]] * 5, [[3 * log_odds, 0]] * 5

        def nlls(rows):
            return [-metrics.log_topk_tail_logprobs_fp64(row)["topk_logprobs"][target]
                    for row, target in zip(rows, targets)]

        result = metrics.compute_npo_forgetting_metrics(nlls(base), nlls(post), (base, targets), (post, targets))
        self.assertAlmostEqual(result["base_temperature"], 1.0, places=12)
        self.assertAlmostEqual(result["post_temperature"], 3.0, places=12)
        self.assertGreater(result["dPPL"], 0)
        self.assertAlmostEqual(result["dPPL*"], 0, places=12)
        self.assertAlmostEqual(result["sharpening_gap"], result["dPPL"], places=12)

    def test_verifier_passes_and_fails_closed(self):
        receipt = metrics.attach_colab_training_metrics({"run": "cpu"}, **telemetry())
        self.assertTrue(verify_tables.verify_receipt(receipt))
        key = metrics.TELEMETRY_KEY
        self.assertIsNone(receipt[key]["logprobs"]["tail_logprob"])
        corruptions = [
            ("forgetting", "sharpening_gap", 1.0),
            ("forgetting", "dPPL", math.nan),
            ("logprobs", "tail_logprob", -2.0),
            ("packing", "packed_vs_padded_ratio", 2),
            ("packing", "cross_boundary_attention_leakage", True),
            ("packing", "cross_boundary_label_shift_leakage", 0),
        ]
        for section, field, value in corruptions:
            bad = copy.deepcopy(receipt)
            bad[key][section][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_tables.verify_table({"rows": [receipt, bad]})
        low_ratio = copy.deepcopy(receipt)
        low_ratio[key]["packing"].update(padded_tokens=140, packed_vs_padded_ratio=1.4)
        with self.assertRaises(ValueError):
            verify_tables.verify_receipt(low_ratio)
        with self.assertRaises(KeyError):
            verify_tables.verify_receipt({})
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "table.json"
            command = [sys.executable, "-B", str(COLAB / "verify_tables.py"), str(table)]
            table.write_text(json.dumps({"rows": [receipt]}, allow_nan=False))
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            table.write_text(json.dumps({"rows": [receipt, {}]}))
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_trainers_import_by_path_without_ml_packages(self):
        for filename, entry in (("colab_dm_transition_lora", "train"),
                                ("distill_dwc_cdopd_trainer", "train_arm_lora")):
            spec = importlib.util.spec_from_file_location(f"smoke_{filename}", COLAB / f"{filename}.py")
            trainer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(trainer)
            params = inspect.signature(getattr(trainer, entry)).parameters
            self.assertIsNone(params["packed_forward"].default)
            self.assertIsNone(params["training_metrics"].default)
            self.assertIs(trainer.packing_metrics.iter_packed_supervision, metrics.iter_packed_supervision)
            self.assertTrue(verify_tables.verify_receipt(
                trainer.packing_metrics.attach_colab_training_metrics({}, **telemetry())))


if __name__ == "__main__":
    unittest.main()
