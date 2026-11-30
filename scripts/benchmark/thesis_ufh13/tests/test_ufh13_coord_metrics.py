"""Unit tests for UFH13-COORD-METRICS-1: Organizing Intelligence coordination metrics,
fail-closed emit_results.py-style contamination guards, Prop. 6 pre-ARCHSWAP manifest
annotation, and strict parity with the frozen OP-66 UFH-13 decision rule.

Zero live inference. All fixtures are synthetic multi-arm ``records.jsonl`` datasets.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from scripts.benchmark.thesis_ufh13 import (  # noqa: E402
    coordination,
    guards,
    records,
    run_thesis,
    score,
)
from scripts.benchmark.thesis_ufh13.suite import Item  # noqa: E402


def synthetic_items(n_mmlu: int = 20, n_gpqa: int = 20) -> list[Item]:
    items = [Item(f"mmlu_pro_law_{i:05d}", "mmlu_pro", f"q{i}", "A") for i in range(n_mmlu)]
    items += [Item(f"gpqa_Genetics_{i:04d}", "gpqa", f"g{i}", "B") for i in range(n_gpqa)]
    return items


def make_receipt(
    *,
    arm: str,
    consultant_s: float,
    request_s: float,
    fired: bool = False,
    steps: list[dict] | None = None,
) -> dict:
    return {
        "enabled": arm == "A2",
        "disabled_reason": {"A0": "role_override", "A1": "x_escalation_off"}.get(arm),
        "fired": fired,
        "from_role": "architect_general" if arm == "A0" else "frontdoor",
        "final_answer_role": "architect_general" if fired or arm == "A0" else "frontdoor",
        "consultant_device_seconds": consultant_s,
        "request_device_seconds": request_s,
        "consultant_ports": [8083],
        "steps": steps or [],
    }


def make_multi_arm_records(
    items: list[Item],
    correct: dict[str, list[int]],
    consultant_cost: dict[str, list[float]],
    *,
    frontdoor_cost: dict[str, list[float]] | None = None,
    fired_map: dict[str, list[bool]] | None = None,
    run_id: str = "synth-run-1",
    finish_reason: str = "stop",
    extra_arm_fields: dict[str, dict] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for arm, corr_vec in correct.items():
        for i, item in enumerate(items):
            ok = corr_vec[i]
            answer = f"ANSWER: {item.expected}" if ok else "ANSWER: J"
            c_ds = consultant_cost[arm][i]
            fd_ds = (
                frontdoor_cost[arm][i]
                if frontdoor_cost and arm in frontdoor_cost
                else (0.0 if arm == "A0" else 1.0)
            )
            fired = (
                fired_map[arm][i]
                if fired_map and arm in fired_map
                else (arm != "A0" and c_ds > 0.0)
            )
            if arm in ("A0", "A1", "A2"):
                if arm == "A0":
                    rec = make_receipt(arm=arm, consultant_s=0.0, request_s=c_ds)
                else:
                    steps = (
                        [{"trigger": "quality_escalation", "to_role": "architect_general"}]
                        if fired
                        else []
                    )
                    rec = make_receipt(
                        arm=arm,
                        consultant_s=c_ds,
                        request_s=c_ds + fd_ds,
                        fired=fired,
                        steps=steps,
                    )
                cost_fields = records.summarize_receipts(arm, [rec])
            else:
                cost_fields = {
                    "escalation_fired": fired,
                    "escalation_to_roles": ["architect_general"] if fired else [],
                    "consultant_device_seconds": c_ds,
                    "request_device_seconds": c_ds + fd_ds,
                    "non_consultant_device_seconds": fd_ds,
                    "cost_problems": [],
                }
            row = {
                "schema": records.RECORD_SCHEMA,
                "run_id": run_id,
                "pilot": False,
                "arm": arm,
                "item_id": item.item_id,
                "suite": item.suite,
                "expected": item.expected,
                "status": "ok",
                "answer_text": answer,
                "finish_reason": finish_reason,
                **cost_fields,
            }
            if extra_arm_fields and arm in extra_arm_fields:
                row.update(extra_arm_fields[arm])
            rows.append(row)
    return rows


class _StubTransport:
    name = "v1"

    def describe(self) -> dict:
        return {"transport": "v1", "endpoint": "http://127.0.0.1:8000/v1/chat/completions"}


def write_synthetic_run_dir(
    run_dir: Path,
    items: list[Item],
    rows: list[dict],
    *,
    run_id: str = "synth-run-1",
    include_prop6_in_manifest: bool = True,
    fanout_arms: list[str] | None = None,
    q_store_post_archswap: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        run_id=run_id,
        seed=42,
        orchestrator_commit="deadbeef",
        preregistration=None,
        q_store_post_archswap=q_store_post_archswap,
        q_store_newest_date=None,
    )
    manifest = run_thesis.build_manifest(
        args,
        pilot=False,
        arms=["A0", "A1", "A2"],
        items=items,
        transport=_StubTransport(),
    )
    if not include_prop6_in_manifest:
        manifest.pop("confounds", None)
    if fanout_arms:
        manifest["fanout_arms"] = list(fanout_arms)
    (run_dir / records.MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    rec_path = run_dir / records.RECORDS_NAME
    for row in rows:
        records.append_record(rec_path, row)
    return rec_path


class CoordinationMetricsTests(unittest.TestCase):
    def test_delta_l_mosaic_and_eta_coord_with_complementary_arms(self):
        items = synthetic_items(20, 20)
        n = len(items)
        # mmlu_pro [0..19]: A0 right on [0..14] (15/20), A1 right on [0..4] + [15..17] (8/20, 3 A0-misses)
        # gpqa     [20..39]: A0 right on [20..34] (15/20), A1 right on [20..24] + [35] (6/20, 1 A0-miss)
        # Pooled: A0=30/40 (0.75), A1=14/40 (0.35), Oracle=34/40 (0.85), Delta_L_mosaic=0.10.
        # A2 gets 32/40 (0.80): keeps all A1 wins + recovers 18 of 20 A0-only wins.
        a0 = [1] * 15 + [0] * 5 + [1] * 15 + [0] * 5
        a1 = [1] * 5 + [0] * 10 + [1] * 3 + [0] * 2 + [1] * 5 + [0] * 10 + [1] * 1 + [0] * 4
        a2 = [1] * 14 + [0] * 1 + [1] * 3 + [0] * 2 + [1] * 14 + [0] * 1 + [1] * 1 + [0] * 4
        correct = {"A0": a0, "A1": a1, "A2": a2}
        cost = {
            "A0": [10.0] * n,
            "A1": [0.0] * n,
            "A2": [10.0 if (a2[i] and not a1[i]) else 0.0 for i in range(n)],
        }
        rows = make_multi_arm_records(items, correct, cost)
        res = score.score(items, rows, resamples=500)
        cm = res["coordination_metrics"]

        self.assertEqual(cm["schema"], coordination.COORD_METRICS_SCHEMA)
        self.assertFalse(cm["gating"])

        dl = cm["Delta_L_mosaic"]
        self.assertAlmostEqual(dl["oracle_accuracy"], 34 / 40)
        self.assertAlmostEqual(dl["best_solo_accuracy"], 30 / 40)
        self.assertEqual(dl["best_solo_arm"], "A0")
        self.assertAlmostEqual(dl["Delta_L_mosaic"], 4 / 40)
        self.assertEqual(dl["a0_only_correct"], 20)
        self.assertEqual(dl["a1_only_correct"], 4)
        self.assertEqual(dl["both_correct"], 10)
        self.assertEqual(dl["neither_correct"], 6)
        self.assertAlmostEqual(dl["by_suite"]["mmlu_pro"]["Delta_L_mosaic"], 3 / 20)
        self.assertAlmostEqual(dl["by_suite"]["gpqa"]["Delta_L_mosaic"], 1 / 20)

        eta = cm["eta_coord"]
        self.assertEqual(eta["baseline_arm"], "A1")
        self.assertAlmostEqual(eta["eta_coord"], (32 - 14) / (34 - 14))  # 18/20 = 0.90
        self.assertAlmostEqual(eta["coordination_gap"], 2 / 40)
        self.assertAlmostEqual(eta["A2_minus_best_solo"], 2 / 40)
        self.assertAlmostEqual(
            eta["A2_minus_best_solo"],
            dl["Delta_L_mosaic"] - eta["coordination_gap"],
        )
        self.assertAlmostEqual(eta["mosaic_realization_over_best_solo"], 0.50)

    def test_delta_l_mosaic_zero_when_a0_dominates_and_eta_equals_G(self):
        items = synthetic_items(20, 20)
        n = len(items)
        a0 = [1] * 30 + [0] * 10
        a1 = [1] * 10 + [0] * 30
        a2 = [1] * 26 + [0] * 14
        rows = make_multi_arm_records(
            items,
            {"A0": a0, "A1": a1, "A2": a2},
            {"A0": [8.0] * n, "A1": [0.0] * n, "A2": [4.0] * n},
        )
        res = score.score(items, rows, resamples=300)
        cm = res["coordination_metrics"]
        self.assertAlmostEqual(cm["Delta_L_mosaic"]["Delta_L_mosaic"], 0.0)
        self.assertAlmostEqual(cm["eta_coord"]["eta_coord"], res["G"])
        self.assertIsNone(cm["eta_coord"]["mosaic_realization_over_best_solo"])

    def test_eta_coord_none_when_oracle_has_no_headroom_over_frontdoor(self):
        items = synthetic_items(10, 10)
        n = len(items)
        same = [1] * 12 + [0] * 8
        rows = make_multi_arm_records(
            items,
            {"A0": same, "A1": same, "A2": same},
            {"A0": [5.0] * n, "A1": [0.0] * n, "A2": [1.0] * n},
        )
        res = score.score(items, rows, resamples=200)
        self.assertIsNone(res["coordination_metrics"]["eta_coord"]["eta_coord"])

    def test_a_lambda_concave_vs_convex_curvature_and_cost_weight(self):
        items = synthetic_items(40, 40)
        n = len(items)
        a0 = [1] * 60 + [0] * 20
        a1 = [1] * 20 + [0] * 60
        # Good selective router: A2 fixes 36 items at 10s consultant each, 1s frontdoor each.
        a2_good = [1] * 56 + [0] * 24
        cost_good = {
            "A0": [10.0] * n,
            "A1": [0.0] * n,
            "A2": [10.0 if (a2_good[i] and not a1[i]) else 0.0 for i in range(n)],
        }
        res_good = score.score(
            items,
            make_multi_arm_records(items, {"A0": a0, "A1": a1, "A2": a2_good}, cost_good),
            resamples=200,
        )
        al = res_good["coordination_metrics"]["a_lambda"]
        self.assertAlmostEqual(al["by_arm"]["A0"]["lambda"], 1.0)
        self.assertAlmostEqual(al["by_arm"]["A1"]["lambda"], 0.0)
        self.assertAlmostEqual(al["by_arm"]["A2"]["lambda"], 360.0 / 440.0)
        self.assertAlmostEqual(al["by_arm"]["A0"]["a"], 60 / 800.0)
        self.assertAlmostEqual(al["by_arm"]["A1"]["a"], 20 / 80.0)
        self.assertAlmostEqual(al["by_arm"]["A2"]["a"], 56 / 440.0)
        self.assertEqual(al["curvature"], "concave")
        self.assertTrue(al["mixed_beats_chord"])
        self.assertGreater(al["concavity_excess"], 0.0)

        # Price sensitivity c = 4.0 (consultant costs 4x frontdoor per device-second).
        res_weighted = score.score(
            items,
            make_multi_arm_records(items, {"A0": a0, "A1": a1, "A2": a2_good}, cost_good),
            resamples=200,
            consultant_cost_weight=4.0,
        )
        al_w = res_weighted["coordination_metrics"]["a_lambda"]
        self.assertEqual(al_w["consultant_cost_weight"], 4.0)
        self.assertAlmostEqual(al_w["by_arm"]["A2"]["weighted_device_seconds"], 80.0 + 4.0 * 360.0)
        self.assertAlmostEqual(al_w["by_arm"]["A2"]["a"], 56.0 / (80.0 + 4.0 * 360.0))

        # Bad wasteful router -> strictly convex (segregated solo dominates interior mix).
        a2_bad = [1] * 21 + [0] * 59
        cost_bad = {"A0": [10.0] * n, "A1": [0.0] * n, "A2": [9.0] * n}
        res_bad = score.score(
            items,
            make_multi_arm_records(items, {"A0": a0, "A1": a1, "A2": a2_bad}, cost_bad),
            resamples=200,
        )
        al_bad = res_bad["coordination_metrics"]["a_lambda"]
        self.assertEqual(al_bad["curvature"], "convex")
        self.assertFalse(al_bad["mixed_beats_chord"])
        self.assertLess(al_bad["concavity_excess"], 0.0)

    def test_delta_y_star_positive_good_router_and_negative_ri18_regression(self):
        items = synthetic_items(50, 50)
        n = len(items)
        # Good router: A0=80/100, A1=30/100, A2=75/100 (TP_catch=45, FP_reject=0, consultant=450s vs A0=1000s).
        a0 = [1] * 80 + [0] * 20
        a1 = [1] * 30 + [0] * 70
        a2 = [1] * 75 + [0] * 25
        cost_good = {
            "A0": [10.0] * n,
            "A1": [0.0] * n,
            "A2": [10.0 if (a2[i] and not a1[i]) else 0.0 for i in range(n)],
        }
        res_good = score.score(
            items,
            make_multi_arm_records(items, {"A0": a0, "A1": a1, "A2": a2}, cost_good),
            resamples=200,
        )
        dy = res_good["coordination_metrics"]["Delta_y_star"]
        self.assertEqual(dy["TP_catch"], 45)
        self.assertEqual(dy["FP_reject"], 0)
        self.assertAlmostEqual(dy["net_yield_per_100"], 45.0)
        # Default shadow price w = (0.80 - 0.30) / 10.0 = 0.05; mean_review = 4.5s -> 0.45 - 0.225 = +0.225
        self.assertAlmostEqual(dy["dev_sec_cost_weight"], 0.05)
        self.assertAlmostEqual(dy["Delta_y_star"], 0.225)
        self.assertTrue(dy["positive_coordination_yield"])

        # RI-18 style negative coordinator: A1=60/100, A2 catches 5 wrongs and breaks 43 rights
        # (net -38/100, matching RI-18's -38.3/100!) PLUS extra worker_general rewrite frontdoor cost.
        a1_ri = [1] * 60 + [0] * 40
        a2_ri = [0] * 43 + [1] * 17 + [1] * 5 + [0] * 35  # 17 kept + 5 fixed = 22/100; 43 broken
        res_ri = score.score(
            items,
            make_multi_arm_records(
                items,
                {"A0": a0, "A1": a1_ri, "A2": a2_ri},
                {"A0": [10.0] * n, "A1": [0.0] * n, "A2": [2.0] * n},
                frontdoor_cost={"A0": [0.0] * n, "A1": [1.0] * n, "A2": [2.5] * n},
            ),
            resamples=200,
        )
        dy_ri = res_ri["coordination_metrics"]["Delta_y_star"]
        self.assertEqual(dy_ri["TP_catch"], 5)
        self.assertEqual(dy_ri["FP_reject"], 43)
        self.assertAlmostEqual(dy_ri["net_yield_per_100"], -38.0)
        # Extra review dev-sec includes BOTH 2.0s consultant + 1.5s extra rewrite = 3.5s/item.
        self.assertAlmostEqual(dy_ri["review_dev_sec_per_item"], 3.5)
        self.assertEqual(dy_ri["review_dev_sec_basis"], "incremental_total_device_seconds")
        self.assertLess(dy_ri["Delta_y_star"], -0.38)
        self.assertFalse(dy_ri["positive_coordination_yield"])

        # Explicit weight override
        res_explicit = score.score(
            items,
            make_multi_arm_records(items, {"A0": a0, "A1": a1, "A2": a2}, cost_good),
            resamples=200,
            v_defect=2.0,
            c_rework=3.0,
            dev_sec_cost_weight=0.1,
        )
        dy_exp = res_explicit["coordination_metrics"]["Delta_y_star"]
        self.assertEqual(dy_exp["dev_sec_cost_weight_source"], "explicit")
        self.assertAlmostEqual(dy_exp["Delta_y_star"], 0.45 * 2.0 - 0.0 * 3.0 - 0.1 * 4.5)

    def test_unmeasured_cost_fails_closed_to_none_on_a_lambda_and_delta_y_star(self):
        items = synthetic_items(10, 10)
        n = len(items)
        rows = make_multi_arm_records(
            items,
            {"A0": [1] * 15 + [0] * 5, "A1": [1] * 5 + [0] * 15, "A2": [1] * 12 + [0] * 8},
            {"A0": [5.0] * n, "A1": [0.0] * n, "A2": [1.0] * n},
        )
        for row in rows:
            if row["arm"] == "A2":
                row["consultant_device_seconds"] = None
                break
        res = score.score(items, rows, resamples=200)
        cm = res["coordination_metrics"]
        self.assertIsNone(cm["a_lambda"]["by_arm"]["A2"]["a"])
        self.assertIsNone(cm["a_lambda"]["curvature"])
        self.assertIsNone(cm["Delta_y_star"]["Delta_y_star"])

    def test_gamma_hat_multi_arm_fanout_ols_and_ord_band(self):
        items = synthetic_items(50, 50)
        n = len(items)
        # Construct exact sublinear power-law fanout Q(m) ~= 0.25 * m^0.58 over m in {1, 2, 4, 8}:
        # m=1 -> 25/100 (0.25), m=2 -> 37/100 (0.37), m=4 -> 56/100 (0.56), m=8 -> 84/100 (0.84)
        correct = {
            "A0": [1] * 80 + [0] * 20,
            "A1": [1] * 25 + [0] * 75,
            "A2": [1] * 60 + [0] * 40,
            "A2_m1": [1] * 25 + [0] * 75,
            "A2_m2": [1] * 37 + [0] * 63,
            "A2_m4": [1] * 56 + [0] * 44,
            "A2_m8": [1] * 84 + [0] * 16,
        }
        cost = {arm: [5.0 if arm != "A1" else 0.0] * n for arm in correct}
        extra = {
            "A2_m1": {"fanout_m": 1},
            "A2_m2": {"fanout_m": 2},
            "A2_m4": {"fanout_m": 4},
            "A2_m8": {"fanout_m": 8},
        }
        rows = make_multi_arm_records(items, correct, cost, extra_arm_fields=extra)
        fanout = ["A2_m1", "A2_m2", "A2_m4", "A2_m8"]

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_synthetic_run_dir(run_dir, items, rows, fanout_arms=fanout)
            res = score.score_run(run_dir, items, resamples=300)

        gh = res["coordination_metrics"]["gamma_hat"]
        self.assertEqual(gh["basis"], "explicit_fanout_arms_ols")
        self.assertEqual(len(gh["points"]), 4)
        self.assertAlmostEqual(gh["gamma_hat"], 0.58, places=2)
        self.assertGreater(gh["r_squared"], 0.999)
        self.assertEqual(gh["regime"], "sublinear")
        self.assertEqual(gh["vs_ord_2026_band"], "within_ord_band")

    def test_gamma_hat_standard_3arm_effective_team_size_and_fit_regimes(self):
        items = synthetic_items(20, 20)
        n = len(items)
        # A1 = 10/40 (0.25, m=1.0), A2 = 15/40 (0.375) with 100% escalation (m=2.0)
        # Exact gamma_hat = log(1.5) / log(2) = 0.58496 (within Ord [0.48, 0.68])
        rows = make_multi_arm_records(
            items,
            {"A0": [1] * 30 + [0] * 10, "A1": [1] * 10 + [0] * 30, "A2": [1] * 15 + [0] * 25},
            {"A0": [5.0] * n, "A1": [0.0] * n, "A2": [2.0] * n},
        )
        res = score.score(items, rows, resamples=200)
        gh = res["coordination_metrics"]["gamma_hat"]
        self.assertEqual(gh["basis"], "a1_to_a2_effective_team_size")
        self.assertAlmostEqual(gh["gamma_hat"], math.log(1.5) / math.log(2.0), places=6)
        self.assertEqual(gh["regime"], "sublinear")
        self.assertEqual(gh["vs_ord_2026_band"], "within_ord_band")

        # Direct regime checks for fit_gamma_hat
        self.assertEqual(
            coordination.fit_gamma_hat([(1, 0.5), (2, 0.4), (4, 0.32)])["regime"],
            "destructive",
        )
        self.assertEqual(
            coordination.fit_gamma_hat([(1, 0.2), (2, 0.2 * 2**0.3), (4, 0.2 * 4**0.3)])[
                "vs_ord_2026_band"
            ],
            "below_ord_band",
        )
        self.assertEqual(
            coordination.fit_gamma_hat([(1, 0.1), (2, 0.1 * 2**0.85), (4, 0.1 * 4**0.85)])[
                "vs_ord_2026_band"
            ],
            "above_ord_band_subcritical",
        )
        sup = coordination.fit_gamma_hat([(1, 0.1), (2, 0.1 * 2**1.3), (4, 0.1 * 4**1.3)])
        self.assertEqual(sup["regime"], "supercooperative")
        self.assertEqual(sup["vs_ord_2026_band"], "supercritical")
        self.assertAlmostEqual(sup["gamma_hat"], 1.3, places=6)

        # Underdetermined inputs return None cleanly
        self.assertIsNone(coordination.fit_gamma_hat([(1, 0.5)])["gamma_hat"])
        self.assertIsNone(coordination.fit_gamma_hat([(1, 0.5), (1, 0.6)])["gamma_hat"])
        self.assertIsNone(coordination.fit_gamma_hat([(1, 0.0), (2, 0.5)])["gamma_hat"])


class ContaminationGuardTests(unittest.TestCase):
    def _clean_fixture(self, n_each: int = 10):
        items = synthetic_items(n_each, n_each)
        n = len(items)
        correct = {
            "A0": [1] * (n - 4) + [0] * 4,
            "A1": [1] * 6 + [0] * (n - 6),
            "A2": [1] * (n - 6) + [0] * 6,
        }
        cost = {
            "A0": [10.0] * n,
            "A1": [0.0] * n,
            "A2": [10.0 if (correct["A2"][i] and not correct["A1"][i]) else 0.0 for i in range(n)],
        }
        return items, make_multi_arm_records(items, correct, cost)

    def test_clean_run_dir_passes_guard_and_records_uniform_census(self):
        items, rows = self._clean_fixture(10)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_synthetic_run_dir(run_dir, items, rows)
            res = score.score_run(run_dir, items, resamples=200)
            cg = res["contamination_guard"]
            self.assertEqual(cg["status"], "clean")
            self.assertEqual(cg["violations"], [])
            self.assertEqual(cg["warnings"], [])
            self.assertTrue(cg["arms_task_counts_match"])
            self.assertEqual(cg["torn_jsonl_lines"], 0)
            for arm in ("A0", "A1", "A2"):
                self.assertEqual(cg["per_arm"][arm]["sample_counts_unfiltered"], {"1": len(items)})
                self.assertEqual(cg["per_arm"][arm]["truncated_rows"], 0)
                self.assertEqual(cg["per_arm"][arm]["duplicate_item_rows"], 0)

    def test_fail_closed_on_missing_arm_even_with_allow_incomplete(self):
        items, rows = self._clean_fixture(10)
        no_a2 = [r for r in rows if r["arm"] != "A2"]
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, no_a2, resamples=100)
        self.assertIsInstance(ctx.exception, score.IncompleteRun)
        self.assertIn("missing_arms:A2", ctx.exception.violations)
        # Entire missing arm cannot be waived by allow_incomplete.
        with self.assertRaises(guards.ContaminationError):
            score.score(items, no_a2, resamples=100, allow_incomplete=True)

    def test_fail_closed_on_mismatched_task_counts_and_waiver(self):
        items, rows = self._clean_fixture(10)
        dropped = 0
        trimmed = []
        for r in rows:
            if r["arm"] == "A1" and dropped < 3:
                dropped += 1
                continue
            trimmed.append(r)
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, trimmed, resamples=100)
        self.assertTrue(any(v.startswith("mismatched_task_counts:") for v in ctx.exception.violations))
        self.assertIn("missing_records:3", ctx.exception.violations)

        partial = score.score(items, trimmed, resamples=100, allow_incomplete=True)
        self.assertEqual(partial["missing_records"], 3)
        self.assertEqual(partial["contamination_guard"]["status"], "incomplete_allowed")
        self.assertTrue(
            any(
                w.startswith("mismatched_task_counts:")
                for w in partial["contamination_guard"]["warnings"]
            )
        )

    def test_fail_closed_on_avg4_duplicate_sample_census_contamination(self):
        items, rows = self._clean_fixture(10)
        contaminated = list(rows)
        # Reproduce emit_results.py avg@4 contamination: append samples 1, 2, 3 for 4 items in A2.
        a2_rows = [r for r in rows if r["arm"] == "A2"][:4]
        for base_row in a2_rows:
            for sample_idx in (1, 2, 3):
                dup = dict(base_row)
                dup["sample"] = sample_idx
                contaminated.append(dup)
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, contaminated, resamples=100)
        self.assertTrue(any(v.startswith("sample_census_excess:A2") for v in ctx.exception.violations))
        self.assertTrue(
            any(v.startswith("sample_index_contamination:A2") for v in ctx.exception.violations)
        )
        census_a2 = ctx.exception.census["per_arm"]["A2"]
        self.assertEqual(census_a2["sample_counts_unfiltered"], {"1": len(items) - 4, "4": 4})
        self.assertEqual(census_a2["duplicate_item_rows"], 12)

    def test_fail_closed_when_duplicate_hides_missing_item_at_same_row_count(self):
        items, rows = self._clean_fixture(10)
        a1_rows = [r for r in rows if r["arm"] == "A1"]
        other_rows = [r for r in rows if r["arm"] != "A1"]
        # Replace item 1 with a duplicate of item 0 -> naive len(a1_rows) == len(items)!
        sneaky = other_rows + [a1_rows[0], dict(a1_rows[0])] + a1_rows[2:]
        self.assertEqual(len(sneaky), len(rows))
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, sneaky, resamples=100)
        self.assertTrue(any(v.startswith("sample_census_excess:A1") for v in ctx.exception.violations))
        # Even with allow_incomplete=True, the duplicate fails closed.
        with self.assertRaises(guards.ContaminationError):
            score.score(items, sneaky, resamples=100, allow_incomplete=True)

    def test_fail_closed_on_unexpected_items_unexpected_arms_and_placeholders(self):
        items, rows = self._clean_fixture(10)

        # Foreign item ID
        foreign = list(rows) + [{**rows[0], "item_id": "foreign_suite_99999"}]
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, foreign, resamples=100)
        self.assertIn("unexpected_item_ids:A0:1", ctx.exception.violations)

        # Unexpected arm
        stray_arm = list(rows) + [{**rows[0], "arm": "A3"}]
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, stray_arm, resamples=100)
        self.assertIn("unexpected_arms:A3", ctx.exception.violations)

        # emit_robustness.py placeholder row
        placeholder_rows = [dict(r) for r in rows]
        placeholder_rows[0]["placeholder"] = True
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, placeholder_rows, resamples=100)
        self.assertIn("placeholder_rows:A0:1", ctx.exception.violations)

    def test_fail_closed_on_generation_length_truncation_and_waiver(self):
        items, rows = self._clean_fixture(10)
        for marker in (
            {"finish_reason": "length"},
            {"finish_reason": None, "finish": "length"},
            {"truncated": True},
        ):
            trunc_rows = [dict(r) for r in rows]
            for r in trunc_rows:
                if r["arm"] == "A2":
                    r.update(marker)
                    break
            with self.assertRaises(guards.ContaminationError) as ctx:
                score.score(items, trunc_rows, resamples=100)
            self.assertTrue(
                any(v.startswith("length_truncation:A2=1/") for v in ctx.exception.violations),
                marker,
            )

            allowed = score.score(items, trunc_rows, resamples=100, allow_truncation=True)
            cg = allowed["contamination_guard"]
            self.assertEqual(cg["status"], "truncation_allowed")
            self.assertEqual(cg["per_arm"]["A2"]["truncated_rows"], 1)
            self.assertAlmostEqual(cg["max_truncation_rate"], 1 / len(items))
            self.assertAlmostEqual(cg["truncation_rate_gap"], 1 / len(items))

    def test_fail_closed_on_torn_jsonl_file_while_read_records_stays_resumable(self):
        items, rows = self._clean_fixture(10)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            rec_path = write_synthetic_run_dir(run_dir, items, rows)
            with open(rec_path, "a") as handle:
                handle.write('{"schema": "ufh13-thesis-record/v1", "arm": "A2", "truncated_json')

            # Resumable reader still ignores torn final write.
            self.assertEqual(len(records.read_records(rec_path)), len(rows))

            # Scorer fails closed on truncated JSONL file.
            with self.assertRaises(guards.ContaminationError) as ctx:
                score.score_run(run_dir, items, resamples=100)
            self.assertIn("torn_jsonl_lines:1", ctx.exception.violations)
            self.assertEqual(ctx.exception.census["torn_jsonl_lines"], 1)

    def test_fail_closed_on_schema_mismatch_pilot_leak_mixed_run_id_and_manifest_drift(self):
        items, rows = self._clean_fixture(10)

        # Foreign schema line in records.jsonl
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            rec_path = write_synthetic_run_dir(run_dir, items, rows)
            with open(rec_path, "a") as handle:
                handle.write(json.dumps({"schema": "other-schema/v1", "arm": "A0"}) + "\n")
            with self.assertRaises(guards.ContaminationError) as ctx:
                score.score_run(run_dir, items, resamples=100)
            self.assertIn("schema_mismatch_lines:1", ctx.exception.violations)

        # Pilot row leaked into scored records
        with_pilot = list(rows) + [{**rows[0], "pilot": True}]
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, with_pilot, resamples=100)
        self.assertIn("pilot_rows_in_scored_run:1", ctx.exception.violations)

        # Mixed run_id across rows
        mixed = [dict(r) for r in rows]
        mixed[-1]["run_id"] = "other-run-99"
        with self.assertRaises(guards.ContaminationError) as ctx:
            score.score(items, mixed, resamples=100)
        self.assertTrue(any(v.startswith("mixed_run_ids:") for v in ctx.exception.violations))

        # Manifest item-list drift
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_synthetic_run_dir(run_dir, items, rows)
            m_path = run_dir / records.MANIFEST_NAME
            m_data = json.loads(m_path.read_text())
            m_data["items"] = m_data["items"][:-1]
            m_path.write_text(json.dumps(m_data))
            with self.assertRaises(guards.ContaminationError) as ctx:
                score.score_run(run_dir, items, resamples=100)
            self.assertTrue(
                any(v.startswith("manifest_items_mismatch:") for v in ctx.exception.violations)
            )


class Prop6ManifestAndOP66ParityTests(unittest.TestCase):
    def test_build_manifest_and_open_run_record_prop6_pre_archswap_confound(self):
        items = synthetic_items(5, 5)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            args = argparse.Namespace(
                run_id="r-prop6",
                seed=42,
                orchestrator_commit="abc123",
                preregistration=None,
            )
            manifest = run_thesis.build_manifest(
                args, pilot=False, arms=["A0", "A1", "A2"], items=items, transport=_StubTransport()
            )
            run_thesis.open_run(run_dir, manifest)
            saved = json.loads((run_dir / records.MANIFEST_NAME).read_text())

        self.assertIn("confounds", saved)
        self.assertEqual(len(saved["confounds"]), 1)
        c = saved["confounds"][0]
        self.assertEqual(c["id"], "prop6_pre_archswap_q_store")
        self.assertEqual(c["proposition"], "Proposition 6")
        self.assertEqual(c["applies_to_arm"], "A2")
        self.assertEqual(c["q_store_newest_date"], "2026-09-24")
        self.assertEqual(c["archswap_date"], "2026-09-28")
        self.assertEqual(c["status"], "declared_confound")
        self.assertIn("arXiv:2611.05417v1", c["paper"])
        self.assertIn("reorganization", c["note"])
        self.assertTrue(c["non_gating"])

        # Explicit post-ARCHSWAP flag clears the confound cleanly.
        args_retrained = argparse.Namespace(
            run_id="r-retrained",
            seed=42,
            orchestrator_commit="abc123",
            preregistration=None,
            q_store_post_archswap=True,
            q_store_newest_date="2026-12-05",
        )
        m_retrained = run_thesis.build_manifest(
            args_retrained,
            pilot=False,
            arms=["A0", "A1", "A2"],
            items=items,
            transport=_StubTransport(),
        )
        c2 = m_retrained["confounds"][0]
        self.assertEqual(c2["status"], "cleared_post_archswap_retrain")
        self.assertEqual(c2["q_store_newest_date"], "2026-12-05")

    def test_score_run_emits_prop6_confound_and_tracks_manifest_presence(self):
        items = synthetic_items(10, 10)
        n = len(items)
        rows = make_multi_arm_records(
            items,
            {"A0": [1] * 16 + [0] * 4, "A1": [1] * 6 + [0] * 14, "A2": [1] * 14 + [0] * 6},
            {"A0": [10.0] * n, "A1": [0.0] * n, "A2": [4.0] * n},
        )
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "with_manifest_prop6"
            write_synthetic_run_dir(d1, items, rows, include_prop6_in_manifest=True)
            res1 = score.score_run(d1, items, resamples=200)
            written1 = json.loads((d1 / "score.json").read_text())
            self.assertTrue(written1["confounds"]["manifest_declared_prop6_confound"])
            self.assertEqual(
                written1["confounds"]["entries"][0]["id"], "prop6_pre_archswap_q_store"
            )
            self.assertEqual(res1["confounds"], written1["confounds"])

            d2 = Path(tmp) / "legacy_manifest_without_prop6"
            write_synthetic_run_dir(d2, items, rows, include_prop6_in_manifest=False)
            res2 = score.score_run(d2, items, resamples=200)
            self.assertFalse(res2["confounds"]["manifest_declared_prop6_confound"])
            self.assertEqual(res2["confounds"]["entries"][0]["id"], "prop6_pre_archswap_q_store")

    def test_frozen_op66_decision_rule_strictly_invariant_to_coord_metric_params(self):
        items = synthetic_items(40, 40)
        n = len(items)
        order = list(range(n))
        random.Random(3).shuffle(order)

        def perm(vec: list[int]) -> list[int]:
            return [vec[j] for j in order]

        scenarios = [
            # SUPPORTED
            (
                "SUPPORTED",
                {"A0": perm([1] * 60 + [0] * 20), "A1": perm([1] * 20 + [0] * 60),
                 "A2": perm([1] * 56 + [0] * 24)},
                None,
            ),
            # REFUTED (A2 inferior to A1)
            (
                "REFUTED",
                {"A0": [1] * 60 + [0] * 20, "A1": [1] * 40 + [0] * 40, "A2": [1] * 30 + [0] * 50},
                {"A0": [5.0] * n, "A1": [0.0] * n, "A2": [1.0] * n},
            ),
            # REFUTED (no better than random)
            (
                "REFUTED",
                {"A0": [1] * 60 + [0] * 20, "A1": [1] * 20 + [0] * 60, "A2": [1] * 21 + [0] * 59},
                {"A0": [10.0] * n, "A1": [0.0] * n, "A2": [9.0] * n},
            ),
            # NO GAP
            (
                "NO GAP",
                {"A0": [1, 0] * 40, "A1": [1, 0] * 40, "A2": [1, 0] * 40},
                {"A0": [5.0] * n, "A1": [0.0] * n, "A2": [1.0] * n},
            ),
        ]

        op66_keys = (
            "schema",
            "n_items",
            "n_by_suite",
            "pooled_quantum",
            "accuracy",
            "accuracy_by_suite",
            "consultant_device_seconds",
            "G",
            "d",
            "G_ci95",
            "d_ci95",
            "gap_A0_minus_A1",
            "gap_ci95",
            "A2_minus_A1",
            "bootstrap",
            "rule",
            "verdict",
            "reasons",
            "statuses",
            "cost_problems",
            "missing_records",
        )

        for expected_verdict, corr, explicit_cost in scenarios:
            cost = explicit_cost or {
                "A0": [10.0] * n,
                "A1": [0.0] * n,
                "A2": [10.0 if (corr["A2"][i] and not corr["A1"][i]) else 0.0 for i in range(n)],
            }
            rows = make_multi_arm_records(items, corr, cost)
            base = score.score(items, rows, resamples=500, boot_seed=20260927)
            alt = score.score(
                items,
                rows,
                resamples=500,
                boot_seed=20260927,
                consultant_cost_weight=7.5,
                v_defect=10.0,
                c_rework=50.0,
                dev_sec_cost_weight=2.0,
                fanout_points=[(1, 0.2), (2, 0.3), (4, 0.45)],
            )
            self.assertEqual(base["verdict"], expected_verdict)
            for key in op66_keys:
                self.assertEqual(base[key], alt[key], f"OP-66 key {key!r} drifted!")

    def test_cli_score_subcommand_emits_coord_summary_and_clean_guard(self):
        items = synthetic_items(10, 10)
        n = len(items)
        rows = make_multi_arm_records(
            items,
            {"A0": [1] * 16 + [0] * 4, "A1": [1] * 6 + [0] * 14, "A2": [1] * 14 + [0] * 6},
            {"A0": [10.0] * n, "A1": [0.0] * n, "A2": [4.0] * n},
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_synthetic_run_dir(run_dir, items, rows)
            buf = io.StringIO()
            with mock.patch.object(run_thesis, "load_suite", return_value=items):
                with redirect_stdout(buf):
                    rc = run_thesis.main(
                        ["score", "--out", str(run_dir), "--resamples", "200"]
                    )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["contamination_guard_status"], "clean")
            summary = payload["coordination_metrics_summary"]
            for metric_key in (
                "Delta_L_mosaic",
                "eta_coord",
                "a_lambda_A2",
                "a_lambda_curvature",
                "Delta_y_star",
                "gamma_hat",
            ):
                self.assertIn(metric_key, summary)


if __name__ == "__main__":
    unittest.main()
