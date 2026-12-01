"""Offline unit tests for KEEPER-GRANT-CAP and AKPL-P1/P5/P6 verifier slice.

Zero inference, zero live server calls, zero network calls.
Covers every invariant, positive/negative control, fail-closed edge case,
contract validation, and JSON hygiene audit.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import churn_akpl_offline_verifier as v  # noqa: E402


# ---------------------------------------------------------------------------
# (a) KEEPER-GRANT-CAP tests
# ---------------------------------------------------------------------------


def test_keeper_grant_cap_window_and_book_helpers() -> None:
    assert v.cap_non_resumable_window(52 * 3600, resumable=False) == (v.NON_RESUMABLE_MAX_GRANT_S, True)
    assert v.cap_non_resumable_window(14400, resumable=False) == (14400, False)
    assert v.cap_non_resumable_window(52 * 3600, resumable=True) == (52 * 3600, False)
    assert v.cap_non_resumable_window(52 * 3600, resumable=False, max_grant_s=0) == (52 * 3600, False)
    assert v.cap_non_resumable_window(20000, resumable=False, max_grant_s=14400) == (14400, True)

    assert v.compute_book_s(10000, min_window_s=1200, window_s=12000) == 7500
    assert v.compute_book_s(1000, min_window_s=1200, window_s=12000) == 1200
    assert v.compute_book_s(20000, min_window_s=1200, window_s=12000) == 12000

    with pytest.raises(v.VerifierError):
        v.cap_non_resumable_window(-1, resumable=False)
    with pytest.raises(v.VerifierError):
        v.cap_non_resumable_window(float("nan"), resumable=False)
    with pytest.raises(v.VerifierError):
        v.compute_book_s(1000, min_window_s=5000, window_s=3000)


def test_keeper_grant_cap_unmeasured_warnings_and_publish_keeper_modes() -> None:
    # Unmeasured > 3600s warns; <= 3600s non-autokernel does not warn; autokernel warns below 3600s.
    assert v.estimate_unmeasured_warning({"owner": "codex", "estimate_s": 7200}) is not None
    assert v.estimate_unmeasured_warning({"owner": "codex", "estimate_s": 1800}) is None
    assert v.estimate_unmeasured_warning({"owner": "autokernel", "estimate_s": 1800}) is not None

    # Measured estimate_basis and gate-plan exemption emit no warning.
    assert (
        v.estimate_unmeasured_warning(
            {"owner": "codex", "estimate_s": 21600, "estimate_basis": {"smoke_measure": "smoke.json", "units": 10}}
        )
        is None
    )
    assert (
        v.estimate_unmeasured_warning(
            {
                "owner": "autokernel",
                "estimate_s": 7200,
                "generator": {"profile": "gate"},
                "estimate_basis": {"provisional": True, "units": 10},
            }
        )
        is None
    )
    # Provisional non-gate basis still warns.
    assert (
        v.estimate_unmeasured_warning(
            {"owner": "codex", "estimate_s": 7200, "estimate_basis": {"provisional": True}}
        )
        is not None
    )

    # Publish refuses non-resumable 52h estimate; keeper caps pre-existing 52h window to 12h.
    refused = v.evaluate_keeper_grant_cap({"id": "row-52h", "estimate_s": 52 * 3600, "resumable": False}, mode="publish")
    assert refused["admitted"] is False
    assert refused["decision"] == "REFUSED"
    assert refused["reason_code"] == "NON_RESUMABLE_ESTIMATE_EXCEEDS_MAX_GRANT_S"
    assert refused["unmeasured_warning"] is True

    keeper_capped = v.evaluate_keeper_grant_cap(
        {"id": "legacy-52h", "estimate_s": 52 * 3600, "window_s": 52 * 3600, "resumable": False},
        mode="keeper",
    )
    assert keeper_capped["admitted"] is True
    assert keeper_capped["decision"] == "CAPPED_AND_ADMITTED"
    assert keeper_capped["capped_window_s"] == v.NON_RESUMABLE_MAX_GRANT_S
    assert keeper_capped["book_s"] == v.NON_RESUMABLE_MAX_GRANT_S
    assert any(w.startswith("grant-cap:") for w in keeper_capped["warnings"])
    assert any(w.startswith("estimate-unmeasured:") for w in keeper_capped["warnings"])

    # Margin-padded 40000s (1.2 * 40000 + 300 = 48300s) is capped to 43200s at publish.
    margin_cap = v.evaluate_keeper_grant_cap({"id": "row-margin", "estimate_s": 40000, "resumable": False}, mode="publish")
    assert margin_cap["admitted"] is True
    assert margin_cap["raw_window_s"] == 48300
    assert margin_cap["capped_window_s"] == 43200
    assert margin_cap["was_capped"] is True

    # Fail-closed on invalid spec inputs.
    with pytest.raises(v.VerifierError):
        v.evaluate_keeper_grant_cap({"id": "bad", "estimate_s": 0})
    with pytest.raises(v.VerifierError):
        v.evaluate_keeper_grant_cap({"id": "bad", "estimate_s": True})
    with pytest.raises(v.VerifierError):
        v.evaluate_keeper_grant_cap({"id": "bad", "estimate_s": 3600}, mode="invalid")


# ---------------------------------------------------------------------------
# (b) AKPL-P1 gate evaluator + verdict filer tests
# ---------------------------------------------------------------------------


def test_akpl_p1_gate_evaluator_all_outcomes_and_fail_closed(tmp_path: Path) -> None:
    defaults = v.load_akpl_p1_defaults(WORKTREE_ROOT)
    floor_model = str(defaults["bench_floors"].get("floor_model") or "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M")
    kw = dict(
        kld_policy=defaults["kld_policy"],
        bench_floors=defaults["bench_floors"],
        ppl_contract=defaults["ppl_contract"],
        futility_cfg=defaults["futility_cfg"],
        backend="gpu",
    )

    # PASS
    ok = v.evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "KEEP",
            "kld": {
                "q38_27b": {"mean_kld": 0.001, "dppl_pct": 0.1, "agreement": 0.995},
                "q38fn": {"same_top1_pct": 95.0, "dppl_pct": 0.1},
            },
            "speed": {"surface": "tg128", "model": floor_model, "pairs": 5, "effect_pct": 3.5},
        },
        **kw,
    )
    assert ok["verdict"] == "PASS"
    assert ok["filed_verdict"] == "pass"
    assert ok["llm_turns"] == 0

    # FAIL on KLD breach, Q38FN top-1, PPL contract, serving cell_min, and TBO
    fail_kld = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "KEEP", "kld": {"q38_27b": {"mean_kld": 0.0031, "agreement": 0.99}}},
        **kw,
    )
    assert fail_kld["verdict"] == "FAIL" and fail_kld["gate_id"] == "kld.27b.max"

    fail_top1 = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "KEEP", "kld": {"q38fn": {"same_top1_pct": 92.5}}},
        **kw,
    )
    assert fail_top1["verdict"] == "FAIL" and fail_top1["gate_id"] == "top1.q38fn.min"

    fail_ppl = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "KEEP", "kld": {"q38_27b": {"mean_kld": 0.001, "agreement": 0.975}}},
        **kw,
    )
    assert fail_ppl["verdict"] == "FAIL" and fail_ppl["gate_id"] == "ppl.contract.floor_098"

    fail_cell = v.evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "PASS",
            "rule": {"cell_min": 0.98, "geomean_min": 0.99},
            "decode": {"geomean": 1.01, "cells": {"c1": {"ratio": 1.02}, "c2": {"ratio": 0.97}}},
        },
        **kw,
    )
    assert fail_cell["verdict"] == "FAIL" and fail_cell["gate_id"] == "serving.speed_floor"

    fail_tbo = v.evaluate_akpl_p1_result({"complete": True, "verdict": "FAIL_CORRECTNESS_TBO"}, **kw)
    assert fail_tbo["verdict"] == "FAIL"

    # NOISE inside speed floor
    noise = v.evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "KEEP",
            "kld": {"q38_27b": {"mean_kld": 0.001, "agreement": 0.995}},
            "speed": {"surface": "tg128", "model": floor_model, "pairs": 5, "effect_pct": 1.2},
        },
        **kw,
    )
    assert noise["verdict"] == "NOISE"

    # FUTILITY harness beats polar=FAIL; DIAGNOSTIC ONLY blocks false PASS; resumable rc=75
    fut_harness = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "FUTILITY_WITNESS", "polar": "FAIL"},
        **kw,
    )
    assert fut_harness["verdict"] == "FUTILITY"
    assert fut_harness["gate_id"] == "declared.harness_failure"

    diag = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "PASS"},
        manifest={"decision_rule": "DIAGNOSTIC ONLY (no keep decision)"},
        **kw,
    )
    assert diag["verdict"] == "FUTILITY" and diag["gate_id"] == "declared.diagnostic_only"

    resumable_end = v.evaluate_akpl_p1_result(
        {"complete": False},
        ended={"rc": "75", "reason": "hard-end"},
        manifest={"resumable": True},
        **kw,
    )
    assert resumable_end["verdict"] == "FUTILITY"
    assert resumable_end["gate_id"] == "run_end.resumable_window_end"

    # Fail-closed NaN metric and invalid threshold
    nan_res = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "KEEP", "kld": {"q38_27b": {"mean_kld": float("nan")}}},
        **kw,
    )
    assert nan_res["verdict"] == "FAIL" and nan_res["gate_id"] == "fail_closed.non_finite_metric"

    bad_cfg = v.evaluate_akpl_p1_result(
        {"complete": True, "verdict": "KEEP"},
        kld_policy={"backends": {"gpu": [{"model": "q38_27b", "decisive": True, "max_mean_kld": float("inf")}]}},
        bench_floors=defaults["bench_floors"],
        ppl_contract=defaults["ppl_contract"],
        futility_cfg=defaults["futility_cfg"],
    )
    assert bad_cfg["verdict"] == "FAIL" and bad_cfg["gate_id"] == "fail_closed.invalid_threshold"

    # file_akpl_p1_verdict atomic write & round-trip
    res_path = tmp_path / "RESULT.json"
    out_path = tmp_path / "verdict.json"
    res_path.write_text(
        json.dumps({"complete": True, "verdict": "KEEP", "kld": {"q38_27b": {"mean_kld": 0.001, "agreement": 0.99}}}),
        encoding="utf-8",
    )
    filed = v.file_akpl_p1_verdict(res_path, out_path, **kw)
    assert filed["verdict"] == "PASS"
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8"))["gate_id"] == "all_gates_pass"


# ---------------------------------------------------------------------------
# (c) AKPL-P5 hand-back verifier + AK-FAILRULE-1 classifier tests
# ---------------------------------------------------------------------------


def test_akpl_p5_handback_verifier_and_failure_classifier(tmp_path: Path) -> None:
    durable_rel = "scripts/kernel_rnd/autokernel/loop/graph_kld_policy.json"
    durable_abs = WORKTREE_ROOT / durable_rel
    good_sha = v.sha256_file(durable_abs)

    # Positive hand-back verification (Vidya-quarantined default: no belief tag needed)
    stamp_ok = v.verify_akpl_p5_handback(
        {
            "artifacts": [{"path": durable_rel, "sha256": good_sha}],
            "claims": [{"type": "tests", "passed": 10, "failed": 0, "errors": 0}],
        },
        repo=WORKTREE_ROOT,
        base_dir=WORKTREE_ROOT,
    )
    assert stamp_ok["stamp"] == "VERIFIED"
    assert stamp_ok["llm_turns"] == 0

    # Negative controls: empty, mismatched SHA-256, /tmp path, frozen production kernel
    stamp_empty = v.verify_akpl_p5_handback({}, repo=WORKTREE_ROOT, base_dir=WORKTREE_ROOT)
    assert stamp_empty["stamp"] == "UNVERIFIED"
    assert "HB-CLAIMS-PRESENT" in stamp_empty["failing_rule_ids"]

    stamp_bad_sha = v.verify_akpl_p5_handback(
        {"artifacts": [{"path": durable_rel, "sha256": "0" * 64}]},
        repo=WORKTREE_ROOT,
        base_dir=WORKTREE_ROOT,
    )
    assert stamp_bad_sha["stamp"] == "UNVERIFIED"
    assert "HB-ARTIFACT-SHA256" in stamp_bad_sha["failing_rule_ids"]

    tmp_prefix = "/" + "tmp" + "/ephemeral_receipt.json"
    stamp_tmp = v.verify_akpl_p5_handback(
        {"claims": [{"type": "file_exists", "path": tmp_prefix, "durable": True}]},
        repo=WORKTREE_ROOT,
        base_dir=tmp_path,
    )
    assert stamp_tmp["stamp"] == "UNVERIFIED"
    assert "HB-NO-TMP-CITATIONS" in stamp_tmp["failing_rule_ids"]

    stamp_prod = v.verify_akpl_p5_handback(
        {"touched_paths": ["/mnt/raid0/llm/llama.cpp/ggml/src/ggml.c"], "branch": "production-consolidated-v10"},
        repo=WORKTREE_ROOT,
        base_dir=tmp_path,
    )
    assert stamp_prod["stamp"] == "UNVERIFIED"
    assert "HB-PROD-TREE-UNTOUCHED" in stamp_prod["failing_rule_ids"]

    # Classifier & routing controls
    fallback_calls = 0

    def _fb(_payload: dict) -> dict:
        nonlocal fallback_calls
        fallback_calls += 1
        return {"side": "candidate", "klass": "noise", "rule_id": "cheap_model", "fallback_model": "mock-1.5b"}

    cls_harness = v.classify_akpl_p5_failure(
        {"id": "row-h1", "reason": "admission refused: no grant"},
        fallback=_fb,
    )
    assert cls_harness["side"] == "harness"
    assert cls_harness["routing"]["route_target"] == "pipeline_inbox"
    assert cls_harness["routing"]["consumes_main_thread_turn"] is False
    assert fallback_calls == 0

    cls_retry = v.classify_akpl_p5_failure(
        {"id": "row-h2", "reason": "rc=137 timeout"},
        attempt_count=0,
        max_auto_retries=2,
        fallback=_fb,
    )
    assert cls_retry["side"] == "harness"
    assert cls_retry["routing"]["route_target"] == "retry_queue"
    assert cls_retry["routing"]["consumes_main_thread_turn"] is False

    # Server crash log overrides connection-reset drop to candidate correctness_gate
    row_dir = tmp_path / "row_crash"
    (row_dir / "out" / "logs").mkdir(parents=True)
    (row_dir / "out" / "logs" / "llama-server.log").write_text("GGML_ASSERT(a->ne[0] == b->ne[0]) failed\n")
    cls_crash = v.classify_akpl_p5_failure(
        {"id": "row-c1", "launcher_out_tail": ["ConnectionResetError: Remote end closed connection"]},
        row_dir=str(row_dir),
        fallback=_fb,
    )
    assert cls_crash["side"] == "candidate"
    assert cls_crash["klass"] == "correctness_gate"
    assert cls_crash["routing"]["route_target"] == "owner_session"
    assert fallback_calls == 0

    # Fallback fires ONLY when deterministic confidence is UNCLASSIFIED
    cls_fb = v.classify_akpl_p5_failure({"id": "row-u1", "verdict": "UNKNOWN_EXOTIC_TOKEN"}, fallback=_fb)
    assert cls_fb["used_fallback"] is True
    assert cls_fb["confidence"] == "FALLBACK"
    assert fallback_calls == 1


# ---------------------------------------------------------------------------
# (d) AKPL-P6 decision-needed detector tests
# ---------------------------------------------------------------------------


def test_akpl_p6_decision_detector_packages_and_exclusions(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    hdir = ws / "handoffs" / "active"
    hdir.mkdir(parents=True)
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "akpl_p1_d9_pending.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")

    (hdir / "churn-pipeline.md").write_text(
        "**Owner**: pipeline-mgmt\n"
        "- [x] **DONE-GATE** already finished\n"
        "- [ ] **OPEN-PREREQ** still open\n"
        "- [ ] **BLOCKED-UNKNOWN** waiting · gate: DOES-NOT-EXIST\n"
        "- [ ] **BLOCKED-OPEN** waiting · gate: OPEN-PREREQ\n"
        "- [ ] **CAP-D9-BOX** Needs D9-ack for keeper cap limit.\n",
        encoding="utf-8",
    )
    (hdir / "v11-promotion-checklist.md").write_text(
        "**Owner**: operator\n"
        "- [ ] **V11-RATIFY** operator signs promotion package for production kernel promotion.\n",
        encoding="utf-8",
    )
    (hdir / "holds.yaml").write_text(
        "holds:\n"
        "  - id: hold-ak-launch\n"
        "    scope: loop-launch\n"
        "    launch_only: true\n"
        "    reason: bounded maintenance hold\n"
        "    boxes: [OPEN-PREREQ]\n",
        encoding="utf-8",
    )

    rep = v.detect_akpl_p6_decisions(ws, d9_patches_dir=patches_dir, include_rowflow_caps=False)
    assert rep["read_only"] is True
    assert rep["never_sends"] is True
    assert rep["promotion_signing_excluded"] is True
    assert rep["llm_turns"] == 0
    assert rep["excluded_promotion_count"] == 1
    assert rep["contract_audit"]["all_packages_valid"] is True
    assert rep["counts_by_trigger_class"]["unresolved_gate"] == 2
    assert rep["counts_by_trigger_class"]["active_hold"] == 1
    assert rep["counts_by_trigger_class"]["cap_or_d9_boundary"] == 2

    # Traceability check: 100% traced vs untraced question detection
    first_id = rep["events"][0]["event_id"]
    traced_ok = v.audit_akpl_p6_question_traceability(
        [{"event_id": first_id, "question": "resolve"}],
        rep["events"],
    )
    assert traced_ok["done_when_met"] is True
    traced_bad = v.audit_akpl_p6_question_traceability(
        [{"question": "untraced manual question"}],
        rep["events"],
    )
    assert traced_bad["done_when_met"] is False
    assert traced_bad["untraced_questions"] == 1

    # Fail-closed when holds.yaml is missing
    (hdir / "holds.yaml").unlink()
    rep_no_holds = v.detect_akpl_p6_decisions(ws, include_rowflow_caps=False)
    assert any(e["subkind"] == "holds_unavailable" for e in rep_no_holds["events"])


# ---------------------------------------------------------------------------
# CLI --self-test & JSON hygiene tests
# ---------------------------------------------------------------------------


def test_cli_self_test_and_json_hygiene(tmp_path: Path) -> None:
    out_json = tmp_path / "churn_akpl_selftest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKTREE_ROOT / "scripts" / "benchmark" / "churn_akpl_offline_verifier.py"),
            "--self-test",
            "--out",
            str(out_json),
            "--research-root",
            str(WORKTREE_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["verifier_version"] == v.SCHEMA_VERSION
    assert data["pushed"] is False
    assert data["live_llama_server_launched"] is False
    assert data["gpu_or_cpu_inference_executed"] is False
    assert data["synthetic_checks"]["all_synthetic_checks_passed"] is True
    assert data["hygiene"]["hygiene_passed"] is True

    # Negative hygiene controls (construct long digits dynamically so source stays PII-clean)
    long_digits = "123456" + "789012"
    bad_tmp = "/" + "tmp" + "/leak.json"
    bad_belief = "[" + "belief: clm_1]"
    hyg = v.audit_json_hygiene(
        {
            "pushed": True,
            "path": bad_tmp,
            "id_num": long_digits,
            "tag": bad_belief,
            "val": round(math.pi, 7),
        },
        max_decimals=6,
    )
    assert hyg["hygiene_passed"] is False
    assert hyg["tmp_path_count"] == 1
    assert hyg["long_digit_token_count"] == 1
    assert hyg["belief_tag_count"] == 1
    assert hyg["excess_decimal_count"] == 1
    assert hyg["pushed_is_false_or_absent"] is False
