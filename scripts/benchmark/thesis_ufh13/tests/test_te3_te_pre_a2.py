"""Offline unit tests for UFH-13 TE-3 and TE-pre-A2 manifest freeze and tap aggregator.

Zero live inference. Covers:
1. Manifest schema validation (`ufh13-run-manifest/v1`).
2. Declared A2 escalation trigger (`x_escalation=auto` Q-value + review-gate post-RI-23)
   and registered consultant-answers variant (without modifying frozen OP-66 rule).
3. Declared pre-ARCHSWAP Q-value confound (`q_store_newest_date == "2026-09-24"`).
4. ``--transport v1`` deviation note recording superseded OpenCode driver.
5. Consultant device-seconds tap aggregator over `v1_escalation` and `timings` events,
   rotated files, torn JSONL lines, cross-checks, and unmeasured-cost fail-closed `None`.
6. Deterministic manifest freeze + suite SHA sidecar + ``FROZEN-AT-LAUNCH.sha256``
   integrity verification (including tamper detection and ``sha256sum -c`` parity).
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from scripts.benchmark.thesis_ufh13 import (  # noqa: E402
    manifest as ufh_manifest,
    run_thesis,
    score,
    suite,
    tap_aggregator,
    transports,
)
from scripts.benchmark.thesis_ufh13.suite import Item  # noqa: E402


def _synthetic_items() -> list[Item]:
    return [
        Item(f"mmlu_pro_law_{i:05d}", "mmlu_pro", f"q{i}", "A") for i in range(4)
    ] + [Item(f"gpqa_Genetics_{i:04d}", "gpqa", f"g{i}", "B") for i in range(4)]


def _build_args(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "run_id": "ufh13-te3-test",
        "seed": 42,
        "orchestrator_commit": "907040b27c9b98f34f907aba3131b8095d572278",
        "preregistration": None,
        "q_store_post_archswap": False,
        "q_store_newest_date": None,
        "a2_variant": "baseline",
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class ManifestAndTEPreA2Tests(unittest.TestCase):
    def test_manifest_schema_a2_trigger_prop6_confound_and_v1_deviation(self):
        items = _synthetic_items()
        v1 = transports.V1Transport("http://127.0.0.1:8000", timeout_s=3600.0)
        m = run_thesis.build_manifest(
            _build_args(),
            pilot=False,
            arms=["A0", "A1", "A2"],
            items=items,
            transport=v1,
        )
        ufh_manifest.validate_manifest_schema(m)

        self.assertEqual(m["manifest_schema"], ufh_manifest.MANIFEST_SCHEMA)
        self.assertEqual(m["suite_sha256"], suite.SUITE_SHA256)

        # TE-pre-A2 (1): A2 escalation trigger explicitly named + consultant-answers variant
        a2 = m["a2_escalation_trigger"]
        self.assertEqual(a2["arm"], "A2")
        self.assertEqual(a2["configured_body_keys"], {"x_escalation": "architect_general"})
        self.assertIn("x_escalation=auto", a2["trigger_name"])
        self.assertIn("post-RI-23", a2["trigger_name"])
        auto_base = a2["x_escalation_auto_baseline"]
        self.assertIn("x_escalation=auto", auto_base["trigger_spec"])
        self.assertIn("Q-value", auto_base["trigger_spec"])
        self.assertIn("review-gate", auto_base["trigger_spec"])
        self.assertIn("RI-18c", auto_base["ri18c_removal_note"])
        variants = a2["registered_consultant_answers_variants"]
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0]["arm_label"], "A2_consultant_answers")
        self.assertEqual(variants[0]["status"], "registered_optional_variant_not_active_on_baseline_A2")
        self.assertFalse(variants[0]["modifies_frozen_op66_rule"])

        # TE-pre-A2 (2): Pre-ARCHSWAP Q-value confound (store newest 2026-09-24)
        self.assertEqual(len(m["confounds"]), 1)
        confound = m["confounds"][0]
        self.assertEqual(confound["id"], "prop6_pre_archswap_q_store")
        self.assertEqual(confound["status"], "declared_confound")
        self.assertEqual(confound["q_store_newest_date"], "2026-09-24")
        self.assertEqual(confound["archswap_date"], "2026-09-28")

        # TE-3a (a): --transport v1 and superseded OpenCode-driver deviation
        dev = m["transport_deviation"]
        self.assertEqual(dev["chosen_transport"], "v1")
        self.assertTrue(dev["deviation_from_prose"])
        self.assertIn("opencode", dev["superseded_driver"].lower())
        self.assertIn("--transport v1", dev["te3a_decision"])

        # Frozen OP-66 rule untouched
        rule = m["decision_rule_freeze"]
        self.assertEqual(rule["X"], score.DEFAULT_X)
        self.assertEqual(rule["Y"], score.DEFAULT_Y)
        self.assertFalse(rule["frozen_rule_modified"])
        self.assertEqual(suite.SUITE_SHA256, "1532906b4a754673937027e73e2023d8eee7ed5d08f084c207a60ac81460adb1")

    def test_consultant_answers_variant_registration_does_not_alter_op66(self):
        items = _synthetic_items()
        v1 = transports.V1Transport("http://127.0.0.1:8000")
        m = run_thesis.build_manifest(
            _build_args(a2_variant="consultant_answers"),
            pilot=False,
            arms=["A0", "A1", "A2"],
            items=items,
            transport=v1,
        )
        ufh_manifest.validate_manifest_schema(m)
        a2 = m["a2_escalation_trigger"]
        self.assertEqual(a2["selected_variant"], "consultant_answers")
        self.assertEqual(a2["registered_consultant_answers_variants"][0]["status"], "active")
        self.assertFalse(a2["registered_consultant_answers_variants"][0]["modifies_frozen_op66_rule"])
        self.assertFalse(m["decision_rule_freeze"]["frozen_rule_modified"])

    def test_opencode_transport_records_no_prose_deviation(self):
        items = _synthetic_items()
        with tempfile.TemporaryDirectory() as tmp:
            oc = transports.OpenCodeTransport(
                epyc_root=Path(tmp),
                workdir=Path(tmp),
                tap_events=Path(tmp) / "events.jsonl",
            )
            m = run_thesis.build_manifest(
                _build_args(),
                pilot=False,
                arms=["A0", "A1", "A2"],
                items=items,
                transport=oc,
            )
        ufh_manifest.validate_manifest_schema(m)
        self.assertEqual(m["transport_deviation"]["chosen_transport"], "opencode")
        self.assertFalse(m["transport_deviation"]["deviation_from_prose"])

    def test_validate_manifest_schema_fails_closed_on_violations(self):
        items = _synthetic_items()
        v1 = transports.V1Transport("http://127.0.0.1:8000")
        base = run_thesis.build_manifest(
            _build_args(),
            pilot=False,
            arms=["A0", "A1", "A2"],
            items=items,
            transport=v1,
        )

        no_a2_trigger = dict(base)
        no_a2_trigger.pop("a2_escalation_trigger")
        with self.assertRaises(ufh_manifest.ManifestError):
            ufh_manifest.validate_manifest_schema(no_a2_trigger)

        bad_rule = json.loads(json.dumps(base))
        bad_rule["decision_rule_freeze"]["X"] = 0.50
        with self.assertRaises(ufh_manifest.ManifestError):
            ufh_manifest.validate_manifest_schema(bad_rule)

        no_confound = json.loads(json.dumps(base))
        no_confound["confounds"] = []
        with self.assertRaises(ufh_manifest.ManifestError):
            ufh_manifest.validate_manifest_schema(no_confound)

        bad_dev = json.loads(json.dumps(base))
        bad_dev["transport_deviation"]["deviation_from_prose"] = False
        with self.assertRaises(ufh_manifest.ManifestError):
            ufh_manifest.validate_manifest_schema(bad_dev)


class TapAggregatorTests(unittest.TestCase):
    def test_aggregates_v1_escalation_and_timings_across_rotated_files_and_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = Path(tmp) / "inference_tap_events.jsonl"
            rotated = Path(tmp) / "inference_tap_events.jsonl.1"

            sid_a0 = transports.session_id_for("r1", "A0", "mmlu_pro_law_00001")
            sid_a1 = transports.session_id_for("r1", "A1", "mmlu_pro_law_00001")
            sid_a2 = transports.session_id_for("r1", "A2", "mmlu_pro_law_00001")
            sid_other = transports.session_id_for("other", "A0", "mmlu_pro_law_00002")

            rotated_events = [
                # A0 timings + v1_escalation receipt (whole request is consultant)
                {
                    "event": "timings",
                    "ts_epoch": 100.1,
                    "role": "architect_general",
                    "prompt_ms": 1200.0,
                    "gen_ms": 6800.0,
                    "request_keys": {"x_session_id": sid_a0},
                },
                {
                    "event": "v1_escalation",
                    "ts_epoch": 100.2,
                    "from_role": "architect_general",
                    "requested": "off",
                    "enabled": False,
                    "disabled_reason": "role_override",
                    "fired": False,
                    "consultant_device_seconds": 0.0,
                    "request_device_seconds": 8.0,
                    "request_keys": {"x_session_id": sid_a0},
                    "steps": [],
                },
                # Foreign run event should be excluded by run_id filter
                {
                    "event": "v1_escalation",
                    "ts_epoch": 101.0,
                    "from_role": "architect_general",
                    "request_device_seconds": 99.0,
                    "request_keys": {"x_session_id": sid_other},
                },
            ]
            active_events = [
                # A1: frontdoor timings + receipt with 0 consultant seconds
                {
                    "event": "timings",
                    "ts_epoch": 102.0,
                    "role": "frontdoor",
                    "prompt_ms": 500.0,
                    "gen_ms": 1500.0,
                    "request_keys": {"x_session_id": sid_a1},
                },
                {
                    "event": "v1_escalation",
                    "ts_epoch": 102.1,
                    "from_role": "frontdoor",
                    "requested": "off",
                    "enabled": False,
                    "disabled_reason": "x_escalation_off",
                    "fired": False,
                    "consultant_device_seconds": 0.0,
                    "request_device_seconds": 2.0,
                    "request_keys": {"x_session_id": sid_a1},
                    "steps": [],
                },
                # A2: frontdoor call (1.5s) + consultant escalation call (4.25s)
                {
                    "event": "timings",
                    "ts_epoch": 103.0,
                    "role": "frontdoor",
                    "prompt_ms": 300.0,
                    "gen_ms": 1200.0,
                    "request_keys": {"x_session_id": sid_a2},
                },
                {
                    "event": "timings",
                    "ts_epoch": 103.5,
                    "role": "architect_general",
                    "prompt_ms": 1000.0,
                    "gen_ms": 3250.0,
                    "request_keys": {"x_session_id": sid_a2},
                },
                {
                    "event": "v1_escalation",
                    "ts_epoch": 103.6,
                    "from_role": "frontdoor",
                    "requested": "architect_general",
                    "enabled": True,
                    "fired": True,
                    "consultant_device_seconds": 4.25,
                    "request_device_seconds": 5.75,
                    "request_keys": {"x_session_id": sid_a2},
                    "steps": [
                        {
                            "trigger": "quality_escalation",
                            "to_role": "architect_general",
                            "consultant": True,
                            "prompt_ms": 1000.0,
                            "gen_ms": 3250.0,
                            "device_seconds": 4.25,
                        }
                    ],
                },
            ]
            rotated.write_text("".join(json.dumps(e) + "\n" for e in rotated_events))
            tap.write_text("".join(json.dumps(e) + "\n" for e in active_events) + "{torn_line")

            agg = tap_aggregator.aggregate_tap_consultant_seconds(tap, run_id="r1")

        self.assertEqual(agg["schema"], tap_aggregator.TAP_AGGREGATOR_SCHEMA)
        self.assertEqual(agg["sessions_total"], 3)
        self.assertEqual(agg["measured_sessions"], 3)
        self.assertEqual(agg["unmeasured_sessions"], 0)
        self.assertAlmostEqual(agg["total_consultant_device_seconds"], 12.25)
        self.assertAlmostEqual(agg["total_request_device_seconds"], 15.75)

        self.assertAlmostEqual(agg["by_arm"]["A0"]["consultant_device_seconds"], 8.0)
        self.assertAlmostEqual(agg["by_arm"]["A1"]["consultant_device_seconds"], 0.0)
        self.assertAlmostEqual(agg["by_arm"]["A1"]["non_consultant_device_seconds"], 2.0)
        self.assertAlmostEqual(agg["by_arm"]["A2"]["consultant_device_seconds"], 4.25)
        self.assertAlmostEqual(agg["by_arm"]["A2"]["non_consultant_device_seconds"], 1.5)

        self.assertEqual(agg["by_session"][sid_a2]["cross_check_diff_s"], 0.0)
        self.assertEqual(agg["timings_summary"]["consultant_calls"], 2)
        self.assertAlmostEqual(agg["timings_summary"]["consultant_device_seconds"], 12.25)
        self.assertEqual(agg["timings_summary"]["frontdoor_calls"], 2)
        self.assertAlmostEqual(agg["timings_summary"]["frontdoor_device_seconds"], 3.5)
        self.assertEqual(agg["audit"]["torn_lines"], 1)
        self.assertEqual(agg["audit"]["problems"], [])

    def test_tap_aggregator_timings_only_fallback_missing_cost_and_mismatch_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = Path(tmp) / "events.jsonl"
            sid_timings = transports.session_id_for("r2", "A2", "gpqa_Genetics_0001")
            sid_missing = transports.session_id_for("r2", "A2", "gpqa_Genetics_0002")
            sid_mismatch = transports.session_id_for("r2", "A2", "gpqa_Genetics_0003")

            rows = [
                # Timings-only session (no v1_escalation receipt yet)
                {
                    "event": "timings",
                    "ts_epoch": 200.0,
                    "role": "architect_general",
                    "prompt_ms": 500.0,
                    "gen_ms": 1500.0,
                    "request_keys": {"x_session_id": sid_timings},
                },
                # Missing consultant_device_seconds in receipt -> must remain None
                {
                    "event": "v1_escalation",
                    "ts_epoch": 201.0,
                    "from_role": "frontdoor",
                    "requested": "architect_general",
                    "enabled": True,
                    "fired": True,
                    "request_device_seconds": 3.0,
                    "request_keys": {"x_session_id": sid_missing},
                },
                # Cross-check mismatch between timings and receipt
                {
                    "event": "timings",
                    "ts_epoch": 202.0,
                    "role": "architect_general",
                    "prompt_ms": 1000.0,
                    "gen_ms": 1000.0,
                    "request_keys": {"x_session_id": sid_mismatch},
                },
                {
                    "event": "v1_escalation",
                    "ts_epoch": 202.1,
                    "from_role": "frontdoor",
                    "requested": "architect_general",
                    "enabled": True,
                    "fired": True,
                    "consultant_device_seconds": 5.0,
                    "request_device_seconds": 6.0,
                    "request_keys": {"x_session_id": sid_mismatch},
                },
            ]
            tap.write_text("".join(json.dumps(r) + "\n" for r in rows))

            agg_t = tap_aggregator.aggregate_tap_consultant_seconds(tap, session_ids=[sid_timings])
            self.assertAlmostEqual(agg_t["total_consultant_device_seconds"], 2.0)
            self.assertEqual(agg_t["by_session"][sid_timings]["source"], "timings")

            agg_all = tap_aggregator.aggregate_tap_consultant_seconds(tap, run_id="r2")
            self.assertIsNone(agg_all["total_consultant_device_seconds"])
            self.assertEqual(agg_all["unmeasured_sessions"], 1)
            self.assertIsNone(agg_all["by_session"][sid_missing]["consultant_device_seconds"])
            self.assertIn("consultant_device_seconds_missing", agg_all["by_session"][sid_missing]["problems"])
            self.assertIn("cross_check_mismatch", agg_all["by_session"][sid_mismatch]["problems"])
            self.assertTrue(
                any(p.startswith("cross_check_mismatch:") for p in agg_all["audit"]["problems"])
            )


class FrozenManifestIntegrityTests(unittest.TestCase):
    def test_freeze_manifest_deterministic_and_tamper_detection(self):
        items = suite.load_suite()
        v1 = transports.V1Transport("http://127.0.0.1:8000", timeout_s=3600.0)
        manifest = run_thesis.build_manifest(
            _build_args(run_id="ufh13-det-freeze"),
            pilot=False,
            arms=["A0", "A1", "A2"],
            items=items,
            transport=v1,
        )

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            d1, d2 = Path(tmp1), Path(tmp2)
            s1 = ufh_manifest.freeze_manifest(d1, manifest, frozen_at="2026-12-01T11:40:00+00:00")
            s2 = ufh_manifest.freeze_manifest(d2, manifest, frozen_at="2026-12-01T11:40:00+00:00")

            for fname in (
                run_thesis.MANIFEST_NAME,
                ufh_manifest.SUITE_SIDECAR_NAME,
                ufh_manifest.FROZEN_AT_LAUNCH_NAME,
            ):
                self.assertEqual((d1 / fname).read_bytes(), (d2 / fname).read_bytes(), fname)
            self.assertEqual(s1["manifest_sha256"], s2["manifest_sha256"])
            self.assertEqual(s1["frozen_at_launch_sha256"], s2["frozen_at_launch_sha256"])

            verified = ufh_manifest.verify_frozen_manifest(d1)
            self.assertEqual(verified["status"], "verified")
            self.assertEqual(verified["suite_sha256"], suite.SUITE_SHA256)

            if shutil.which("sha256sum"):
                proc = subprocess.run(
                    ["sha256sum", "-c", "--strict", ufh_manifest.FROZEN_AT_LAUNCH_NAME],
                    cwd=d1,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                sidecar_proc = subprocess.run(
                    ["sha256sum", "-c", "--strict", ufh_manifest.SUITE_SIDECAR_NAME],
                    cwd=d1,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(sidecar_proc.returncode, 0, sidecar_proc.stdout + sidecar_proc.stderr)

            # Tamper run_manifest.json -> fail closed
            m_path = d1 / run_thesis.MANIFEST_NAME
            m_path.write_text(m_path.read_text() + " ")
            with self.assertRaises(ufh_manifest.ManifestIntegrityError):
                ufh_manifest.verify_frozen_manifest(d1)

            # Restore and tamper FROZEN-AT-LAUNCH.sha256 -> fail closed
            ufh_manifest.freeze_manifest(d1, manifest, frozen_at="2026-12-01T11:40:00+00:00")
            f_path = d1 / ufh_manifest.FROZEN_AT_LAUNCH_NAME
            f_path.write_text("deadbeef\n")
            with self.assertRaises(ufh_manifest.ManifestIntegrityError):
                ufh_manifest.verify_frozen_manifest(d1)

    def test_cli_freeze_manifest_and_verify_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "frozen"
            buf_freeze = io.StringIO()
            with redirect_stdout(buf_freeze):
                rc1 = run_thesis.main(
                    [
                        "freeze-manifest",
                        "--out",
                        str(out),
                        "--run-id",
                        "ufh13-cli-freeze",
                        "--orchestrator-commit",
                        "907040b27c9b98f34f907aba3131b8095d572278",
                        "--frozen-at",
                        "2026-12-01T11:40:00+00:00",
                    ]
                )
            self.assertEqual(rc1, 0)
            freeze_summary = json.loads(buf_freeze.getvalue())
            self.assertEqual(len(freeze_summary["manifest_sha256"]), 64)
            self.assertEqual(len(freeze_summary["frozen_at_launch_sha256"]), 64)

            buf_verify = io.StringIO()
            with redirect_stdout(buf_verify):
                rc2 = run_thesis.main(["verify-manifest", "--out", str(out)])
            self.assertEqual(rc2, 0)
            verify_summary = json.loads(buf_verify.getvalue())
            self.assertEqual(verify_summary["status"], "verified")
            self.assertEqual(verify_summary["suite_sha256"], suite.SUITE_SHA256)

    def test_durable_c26_frozen_manifest_integrity_if_present(self):
        durable_dir = (
            Path(__file__).resolve().parents[4]
            / "data/c26-campaign-20261130/thesis_ufh13_manifest"
        )
        if not (durable_dir / ufh_manifest.FROZEN_AT_LAUNCH_NAME).is_file():
            self.skipTest("durable frozen manifest not yet materialized")
        res = ufh_manifest.verify_frozen_manifest(durable_dir)
        self.assertEqual(res["status"], "verified")
        self.assertEqual(res["suite_sha256"], suite.SUITE_SHA256)


if __name__ == "__main__":
    unittest.main()
