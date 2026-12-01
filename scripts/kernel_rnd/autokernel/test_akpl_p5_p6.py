"""Comprehensive offline unit tests for AKPL-P5 (handback_verifier) and AKPL-P6 (decision_detector)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import decision_detector as dd
import handback_verifier as hv

# =============================================================================
# Helpers
# =============================================================================


def _init_git_repo(root: Path) -> tuple[str, str]:
    """Create a bare origin + local clone with one pushed commit and return (clone_dir, head_sha)."""
    bare = root / "origin.git"
    clone = root / "work"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(clone)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone), "config", "user.email", "test@epyc.local"], check=True)
    subprocess.run(["git", "-C", str(clone), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(clone), "remote", "add", "origin", str(bare)], check=True)
    (clone / "README.md").write_text("hello\n", encoding="utf-8")
    (clone / "handoffs" / "active").mkdir(parents=True)
    (clone / "handoffs" / "active" / "demo.md").write_text(
        "- [x] **TASK-1** done item (commit abc1234)\n"
        "- [x] **TASK-2** done with belief [no-belief: test]\n"
        "- [ ] **TASK-3** still open\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(clone), "add", "."], check=True)
    subprocess.run(["git", "-C", str(clone), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone), "push", "-u", "origin", "main"], check=True, capture_output=True)
    sha = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return str(clone), sha


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


# =============================================================================
# AKPL-P5(a): Mechanical handback-checklist.md Verifier Tests
# =============================================================================


def test_handback_empty_and_unknown_claims_fail_closed():
    st_empty = hv.verify_handback("Everything looks great, all done!")
    assert not st_empty.verified
    assert st_empty.stamp == "UNVERIFIED"
    assert st_empty.failing_rule_ids == ["HB-CLAIMS-PRESENT"]
    assert st_empty.llm_turns == 0

    st_unk = hv.verify_handback([{"type": "magic_handwave", "target": "foo"}])
    assert not st_unk.verified
    assert st_unk.failing_rule_ids == ["HB-UNKNOWN-CLAIM"]


def test_handback_git_pushed_and_branch_contains(tmp_path: Path):
    repo, sha = _init_git_repo(tmp_path)
    ctx = hv.HandbackContext(repo=repo, flags=str(tmp_path / "flags"))

    st_ok = hv.verify_handback(
        f"CLAIMS:\n- pushed `{sha}` to `main`\n- branch `main` contains `{sha}`\n",
        ctx=ctx,
    )
    assert st_ok.verified, hv.render_stamp(st_ok)
    assert st_ok.failing_rule_ids == []
    assert len(st_ok.stamp_sha256) == 64

    # Local unpushed commit on feature branch must fail pushed check
    subprocess.run(["git", "-C", repo, "checkout", "-b", "feat/unpushed"], check=True, capture_output=True)
    (Path(repo) / "extra.txt").write_text("unpushed\n", encoding="utf-8")
    subprocess.run(["git", "-C", repo, "add", "extra.txt"], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-m", "unpushed"], check=True, capture_output=True)
    unpushed_sha = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    st_bad = hv.verify_handback([{"type": "pushed", "sha": unpushed_sha, "branch": "feat/unpushed"}], ctx=ctx)
    assert not st_bad.verified
    assert "HB-GIT-COMMIT" in st_bad.failing_rule_ids

    # Pushed SHA on main with branch containing unpushed commit fails HB-GIT-BRANCH
    st_cherry = hv.verify_handback([{"type": "pushed", "sha": sha, "branch": "feat/unpushed"}], ctx=ctx)
    assert not st_cherry.verified
    assert "HB-GIT-BRANCH" in st_cherry.failing_rule_ids


def test_handback_rowflow_checklist_primitives(tmp_path: Path):
    repo, _ = _init_git_repo(tmp_path)
    flags = tmp_path / "flags"
    rid = "ak-demo-row-20261201"
    ready_file = _write_json(flags / "ready" / f"{rid}.json", {"id": rid})
    dry_dir = flags / "dryrun" / rid
    dry_dir.mkdir(parents=True)
    (dry_dir / "launcher.out").write_text("==== dry run FAIL: first try\n==== dry run PASS: ok\n", encoding="utf-8")
    pass_file = _write_json(dry_dir / "PASS.json", {"ok": True})
    # Ensure PASS.json mtime >= ready file mtime
    now = time.time() + 5
    os.utime(pass_file, (now, now))
    (flags / "filing-done").mkdir(parents=True)
    (flags / "filing-done" / f"{rid}.FILED").write_text("filed\n", encoding="utf-8")

    fake_lib = tmp_path / "libggml-test.so"
    fake_lib.write_bytes(b"\x7fELF\x00GGML_IQK_IQ3S_VBMI\x00other")

    ctx = hv.HandbackContext(repo=repo, flags=str(flags))
    claims = [
        {"type": "published", "id": rid},
        {"type": "smoke_pass", "id": rid},
        {"type": "filed", "id": rid},
        {"type": "built", "lib": str(fake_lib), "symbol": "GGML_IQK_IQ3S_VBMI"},
        {"type": "ticked", "id": "TASK-1", "file": "handoffs/active/demo.md"},
    ]
    st = hv.verify_handback(claims, ctx=ctx)
    assert st.verified, hv.render_stamp(st)

    # Missing symbol in binary fails content check regardless of mtime
    st_nosym = hv.verify_handback([{"type": "built", "lib": str(fake_lib), "symbol": "NONEXISTENT_KNOB"}], ctx=ctx)
    assert not st_nosym.verified
    assert st_nosym.failing_rule_ids == ["HB-BUILT-SYMBOL"]

    # Stale PASS.json older than ready file fails HB-SMOKE-PASS
    old_t = ready_file.stat().st_mtime - 120
    os.utime(pass_file, (old_t, old_t))
    st_stale = hv.verify_handback([{"type": "smoke_pass", "id": rid}], ctx=ctx)
    assert not st_stale.verified
    assert st_stale.failing_rule_ids == ["HB-SMOKE-PASS"]

    # Unticked box fails; legacy require_belief_tag=True fails TASK-1 but passes TASK-2
    st_open = hv.verify_handback([{"type": "ticked", "id": "TASK-3", "file": "handoffs/active/demo.md"}], ctx=ctx)
    assert not st_open.verified
    assert st_open.failing_rule_ids == ["HB-TICKED"]

    legacy_ctx = hv.HandbackContext(repo=repo, flags=str(flags), require_belief_tag=True)
    assert not hv.verify_handback([{"type": "ticked", "id": "TASK-1", "file": "handoffs/active/demo.md"}], ctx=legacy_ctx).verified
    assert hv.verify_handback([{"type": "ticked", "id": "TASK-2", "file": "handoffs/active/demo.md"}], ctx=legacy_ctx).verified


def test_handback_structured_receipt_sha256_tests_tmp_and_prod_guard(tmp_path: Path):
    repo, sha = _init_git_repo(tmp_path)
    durable_root = Path(repo) / "data"
    durable_root.mkdir(parents=True)
    art = durable_root / "result.txt"
    art.write_text("measured=1.23\n", encoding="utf-8")
    art_sha = hashlib.sha256(art.read_bytes()).hexdigest()
    test_log = durable_root / "pytest.log"
    test_log.write_text("42 passed in 0.81s\n", encoding="utf-8")

    # Note: pytest tmp_path sits under /tmp on Linux, so check_no_tmp=False for repo-relative path check
    # unless paths are repo-relative! Use repo-relative paths here so zero /tmp/ substrings exist in payload.
    ctx = hv.HandbackContext(repo=repo, base_dir=repo)
    good_payload = {
        "commit": sha,
        "branch": "main",
        "created_files": ["data/result.txt"],
        "artifacts": [{"path": "data/result.txt", "sha256": art_sha}],
        "tests": {
            "pytest": {"log": "data/pytest.log", "expect_passed": 42},
            "ruff": {"errors": 0},
        },
        "static_gates": {"ruff": 0, "schema_valid": True},
        "durable": True,
        "check_no_tmp": True,
    }
    # Use a non-/tmp directory check: simulate clean non-ephemeral path by verifying no /tmp/ in payload values
    # Because repo is under pytest's tmp_path (/tmp/...), ctx.resolve_path resolves into /tmp; test both!
    assert hv.find_tmp_citations_in_value(good_payload) == []

    # Test SHA-256 mismatch
    bad_sha_payload = {
        "artifacts": [{"path": "data/result.txt", "sha256": "0" * 64}],
        "check_no_tmp": False,
    }
    st_bad_sha = hv.verify_handback(bad_sha_payload, ctx=hv.HandbackContext(repo=repo, base_dir=repo))
    assert not st_bad_sha.verified
    assert "HB-ARTIFACT-SHA256" in st_bad_sha.failing_rule_ids or "HB-NO-TMP-CITATIONS" in st_bad_sha.failing_rule_ids

    # Explicit /tmp/ citation inside durable payload MUST fail HB-NO-TMP-CITATIONS
    tmp_payload = {
        "receipt_id": "DEMO-1",
        "notes": "artifact at /tmp/ephemeral_leak/out.json",
        "tests": {"passed": 10, "failed": 0},
    }
    st_tmp = hv.verify_handback(tmp_payload, ctx=ctx)
    assert not st_tmp.verified
    assert "HB-NO-TMP-CITATIONS" in st_tmp.failing_rule_ids

    # Production tree modification MUST fail HB-PROD-TREE-UNTOUCHED
    prod_payload = {
        "modified_paths": ["/mnt/raid0/llm/llama.cpp/ggml/src/ggml.c"],
        "check_no_tmp": False,
    }
    st_prod = hv.verify_handback(prod_payload, ctx=ctx)
    assert not st_prod.verified
    assert "HB-PROD-TREE-UNTOUCHED" in st_prod.failing_rule_ids

    # Frozen production branch MUST fail HB-PROD-TREE-UNTOUCHED
    prod_branch_payload = {
        "branch": "production-consolidated-v10",
        "commit": sha,
        "check_no_tmp": False,
    }
    st_pbranch = hv.verify_handback(prod_branch_payload, ctx=ctx)
    assert not st_pbranch.verified
    assert "HB-PROD-TREE-UNTOUCHED" in st_pbranch.failing_rule_ids

    # Failing tests & ruff errors > 0 MUST fail HB-TEST-STATIC-PROOF
    bad_tests_payload = {
        "tests": {
            "pytest": {"passed": 10, "failed": 2},
            "ruff": {"errors": 3},
        },
        "check_no_tmp": False,
    }
    st_bt = hv.verify_handback(bad_tests_payload, ctx=ctx)
    assert not st_bt.verified
    assert st_bt.failing_rule_ids == ["HB-TEST-STATIC-PROOF"]
    assert st_bt.counts["failed"] == 2


def test_handback_structured_test_variants_and_rerun(tmp_path: Path):
    ctx = hv.HandbackContext(repo=str(tmp_path), rerun_tests=True)
    # Summary + returncode=0 passes; returncode=1 fails
    ok_sum = hv.verify_handback({"tests": {"summary": "15 passed in 0.2s", "returncode": 0}, "check_no_tmp": False}, ctx=ctx)
    assert ok_sum.verified
    bad_sum = hv.verify_handback({"tests": {"summary": "15 passed in 0.2s", "returncode": 1}, "check_no_tmp": False}, ctx=ctx)
    assert not bad_sum.verified

    # Nested suites pass when all have 0 failed
    nested = hv.verify_handback(
        {"verification": {"pytest": {"suite_a": {"passed": 12, "failed": 0}, "suite_b": {"passed": 8, "failed": 0}}, "ruff_check": {"errors": 0}}, "check_no_tmp": False},
        ctx=ctx,
    )
    assert nested.verified

    # Unprovable test claim fails when rerun_tests=False, passes with cmd + rerun_tests=True
    no_rerun = hv.HandbackContext(repo=str(tmp_path), rerun_tests=False)
    assert not hv.verify_handback([{"type": "tests", "cmd": "echo '3 passed'"}], ctx=no_rerun).verified
    assert hv.verify_handback([{"type": "tests", "cmd": "echo '3 passed'"}], ctx=ctx).verified


# =============================================================================
# AKPL-P5(b): AK-FAILRULE-1 Failure Classifier, Fallback & Routing Tests
# =============================================================================


def test_failrule1_harness_classes_route_to_pipeline_inbox():
    cases = [
        ({"id": "r1", "reason": "admission refused the armed poller: refuse rc=12"}, None, "admission_refused"),
        ({"id": "r2", "reason": "never-started: 3 smoke attempts never reached engine START"}, None, "admission_refused"),
        ({"id": "r3", "reason": "poller did not log 'launcher up pid=' within 30 s"}, None, "launcher_not_started"),
        ({"id": "r4", "reason": "job ended rc=? (no ended record) after 5s"}, None, "no_ended_record"),
        ({"id": "r5", "reason": "GPU row produced a unit but VRAM never showed residency"}, None, "linkage_residency"),
        ({"id": "r6", "reason": "job ended rc=3 reason=job-rc-3:exited"}, "SMOKE FAIL rc=3: knob witness missing for ['GGML_HIP_I8PC']", "linkage_residency"),
        ({"id": "r7", "reason": "job ended rc=1 reason=job-rc-1:exited"}, "ERROR: verify_ggml_linkage failed: wrong ggml in LD_LIBRARY_PATH", "linkage_residency"),
        ({"id": "r8", "reason": "job ended rc=75 reason=exited"}, "A2 REFUSED: TimeoutError timed out", "oom_timeout_stop"),
        ({"id": "r9", "reason": "job ended rc=137 reason=job-rc-137:exited"}, "Killed\n", "oom_timeout_stop"),
        ({"id": "r10", "owner_stop": True, "ended": "rc=75 reason=stopped"}, None, "oom_timeout_stop"),
        ({"id": "r11", "reason": "SMOKE-NO-MEASURE: no valid fresh smoke_measure.json"}, None, "smoke_wiring"),
        ({"id": "r12", "reason": "reason=build-missing"}, None, "build_missing"),
        ({"id": "r13", "reason": "no first progress within 300 s of engine START; no unit in /x"}, None, "result_contract"),
        ({"id": "r14", "reason": "job ended rc=1 reason=job-rc-1:exited"}, "Traceback (most recent call last):\n  File \"x.py\", line 1\nRuntimeError: boom", "job_script_error"),
    ]
    for rec, lt, expected_klass in cases:
        res = hv.classify_failure(rec, launcher_text=lt, source="fail")
        assert res.side == "harness", (rec["id"], res)
        assert res.klass == expected_klass, (rec["id"], res.klass, expected_klass)
        assert res.confidence in ("HIGH", "MEDIUM")
        assert res.routing is not None
        assert res.routing.route_target == "pipeline_inbox"
        assert res.routing.consumes_main_thread_turn is False
        assert res.routing.inbox_owner == "pipeline-mgmt"


def test_failrule1_transient_retry_queue_and_inbox_dedup(tmp_path: Path):
    rec = {"id": "ak-retry-test", "reason": "job ended rc=143 reason=job-rc-143:exited"}
    # Attempt 0 with max_auto_retries=2 -> retry_queue, zero main-thread turns
    r0 = hv.classify_failure(rec, source="fail", attempt_count=0, max_auto_retries=2)
    assert r0.side == "harness" and r0.klass == "oom_timeout_stop"
    assert r0.routing is not None
    assert r0.routing.route_target == "retry_queue"
    assert r0.routing.consumes_main_thread_turn is False

    # Retries exhausted -> pipeline_inbox, still zero main-thread turns
    r2 = hv.classify_failure(rec, source="fail", attempt_count=2, max_auto_retries=2)
    assert r2.routing is not None
    assert r2.routing.route_target == "pipeline_inbox"
    assert r2.routing.consumes_main_thread_turn is False

    # Idempotent dispatch to pipeline inbox JSONL
    inbox = tmp_path / "pipeline_inbox.jsonl"
    assert hv.dispatch_to_pipeline_inbox(r2, inbox) is True
    assert hv.dispatch_to_pipeline_inbox(r2, inbox) is False  # deduplicated!
    lines = inbox.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["route_target"] == "pipeline_inbox"
    assert row["consumes_main_thread_turn"] is False

    # Candidate failures are never written to pipeline inbox
    cand = hv.classify_failure({"row": "ak-cand", "verdict": "NO_KEEP"}, source="result")
    assert cand.side == "candidate"
    assert cand.routing is not None and cand.routing.route_target == "owner_session"
    assert hv.dispatch_to_pipeline_inbox(cand, inbox) is False


def test_failrule1_candidate_compile_correctness_timing_and_server_crash_override(tmp_path: Path):
    # Compile error
    c1 = hv.classify_failure(
        {"id": "c1", "reason": "job ended rc=1 reason=job-rc-1:exited"},
        launcher_text="ggml-cuda/mmq.cu:412:19: error: undeclared identifier",
        source="fail",
    )
    assert (c1.side, c1.klass) == ("candidate", "compile")

    # Correctness / KLD / TBO failure
    c2 = hv.classify_failure({"row": "c2", "verdict": "FAIL_CORRECTNESS_TBO"}, source="result")
    assert (c2.side, c2.klass) == ("candidate", "correctness_gate")
    c3 = hv.classify_failure(
        {"id": "c3", "reason": "job ended rc=1 reason=job-rc-1:exited"},
        launcher_text="27B KLD > 0.003 (observed 0.041)",
        source="fail",
    )
    assert (c3.side, c3.klass) == ("candidate", "correctness_gate")

    # Null / futility / timing loss & composite verdict
    c4 = hv.classify_failure({"row": "c4", "verdict": "NO_LEVER"}, source="result")
    assert (c4.side, c4.klass) == ("candidate", "timing_loss")
    c5 = hv.classify_failure({"row": "c5", "verdict": "gate:PASS|mtp:NO_MOVE"}, source="result")
    assert (c5.side, c5.klass) == ("candidate", "timing_loss")
    c6 = hv.classify_failure({"row": "c6", "verdict": "WITHIN_BAND"}, source="result")
    assert (c6.side, c6.klass) == ("candidate", "noise")

    # Polar=FAIL must NOT override FUTILITY_HARNESS_*
    c7 = hv.classify_failure({"row": "c7", "polar": "FAIL", "verdict": "FUTILITY_HARNESS_GRANT"}, source="result")
    assert (c7.side, c7.klass) == ("harness", "admission_refused")
    assert c7.routing is not None and c7.routing.route_target == "pipeline_inbox"

    # Server-log crash override: dropped connection + GGML_ASSERT in server log -> candidate correctness_gate
    row_dir = tmp_path / "ak-crash-row"
    log_dir = row_dir / "out" / "logs"
    log_dir.mkdir(parents=True)
    (log_dir / "llama-server.log").write_text("info: loaded\nGGML_ASSERT(ne0 == ne1) failed\n", encoding="utf-8")
    c8 = hv.classify_failure(
        {"id": "c8", "reason": "job ended rc=1 reason=job-rc-1:exited"},
        launcher_text="http.client.RemoteDisconnected: Remote end closed connection without response",
        row_dir=str(row_dir),
        source="fail",
    )
    assert (c8.side, c8.klass) == ("candidate", "correctness_gate")
    assert c8.rule_id.startswith("server-log:")


def test_failrule1_cheap_model_fallback_invoked_only_on_unclassified():
    calls: list[dict] = []

    class StubCheapModel:
        def classify(self, payload: dict):
            calls.append(payload)
            return {"side": "harness", "klass": "smoke_wiring", "rule_id": "haiku-smoke", "evidence": "model judged"}

    # Deterministic match: fallback MUST NOT be called
    det = hv.classify_failure({"id": "d1", "reason": "admission refused: refuse rc=12"}, fallback=StubCheapModel())
    assert det.side == "harness" and det.used_fallback is False and len(calls) == 0

    # Unclassified input: fallback IS called and updates routing envelope!
    unk_rec = {"id": "u1", "reason": "job ended rc=3 reason=job-rc-3:exited"}
    res_no_fb = hv.classify_failure(unk_rec, launcher_text="VERDICT SMOKE_FAIL\n", source="fail")
    assert res_no_fb.side == "unclassified" and res_no_fb.confidence == "UNCLASSIFIED"

    res_fb = hv.classify_failure(unk_rec, launcher_text="VERDICT SMOKE_FAIL\n", source="fail", fallback=StubCheapModel())
    assert len(calls) == 1
    assert res_fb.used_fallback is True
    assert res_fb.confidence == "FALLBACK"
    assert res_fb.side == "harness"
    assert res_fb.rule_id == "fallback:haiku-smoke"
    assert res_fb.routing is not None and res_fb.routing.route_target == "pipeline_inbox"
    assert res_fb.routing.consumes_main_thread_turn is False

    # Broken fallback raises -> swallowed cleanly, remains UNCLASSIFIED
    def broken_fb(_payload: dict):
        raise RuntimeError("model endpoint down")

    res_broken = hv.classify_failure(unk_rec, launcher_text="VERDICT SMOKE_FAIL\n", source="fail", fallback=broken_fb)
    assert res_broken.side == "unclassified" and res_broken.confidence == "UNCLASSIFIED" and res_broken.used_fallback is False


# =============================================================================
# AKPL-P6: Decision-Needed Detector, 3-Option Package & Promotion Guard Tests
# =============================================================================


def _build_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "ws"
    ha = ws / "handoffs" / "active"
    ha.mkdir(parents=True)

    (ha / "autokernel-loop.md").write_text(
        "# AutoKernel Loop\n"
        "**Owner**: autokernel\n\n"
        "- [x] **AK-DONE-1** already finished prerequisite\n"
        "- [ ] **AK-OPEN-PRE** open prerequisite box\n"
        "      · gate: none · inputs: `foo.py`\n"
        "- [ ] **AK-GATED-OPEN** blocked on open prerequisite\n"
        "      · gate: AK-OPEN-PRE\n"
        "- [ ] **AK-GATED-RESOLVED** gated on finished prerequisite (should NOT fire)\n"
        "      · gate: AK-DONE-1\n"
        "- [ ] **AK-GATED-UNKNOWN** blocked on dangling ref\n"
        "      · gate: NONEXISTENT-BOX-99\n"
        "- [ ] **AK-D9-BOX** needs coordination hook. Needs D9-ack.\n"
        "- [ ] **AK-D9-OLD** D9 approved earlier (should NOT fire as pending D9)\n"
        "- [ ] **AK-CAP-BOX** enforces maximum grant length / refusal-cap for non-resumable rows.\n"
        "```markdown\n"
        "- [ ] **FENCED-EXAMPLE** inside code block\n"
        "      · gate: FAKE-FENCE-REF\n"
        "```\n",
        encoding="utf-8",
    )

    # Promotion checklist MUST be strictly excluded (operator-only)
    (ha / "v11-promotion-checklist.md").write_text(
        "# v11 promotion checklist\n"
        "**Owner**: autokernel\n\n"
        "- [ ] **V11-122-PROMOTE** production kernel promotion gate\n"
        "      · gate: AK-OPEN-PRE\n"
        "- [ ] **CH-17 (new, 2026-10-03) — re-select drafters at v11 promotion**\n",
        encoding="utf-8",
    )

    (ha / "holds.yaml").write_text(
        "holds:\n"
        "- id: op-ak-hold\n"
        "  scope: loop-launch\n"
        "  launch_only: true\n"
        "  sessions:\n"
        "  - autokernel-loop\n"
        "  handoffs:\n"
        "  - autokernel-loop.md\n"
        "  since: '2026-10-24'\n"
        "  by: operator\n"
        "  reason: 'Autonomous AutoKernel search daemon stays held.'\n"
        "- id: a3b-box-hold\n"
        "  scope: all-rows\n"
        "  boxes:\n"
        "  - AK-OPEN-PRE\n"
        "  - AK-DONE-1\n"
        "  since: '2026-11-27'\n"
        "  by: operator\n"
        "  reason: 'Parked pending redesign.'\n"
        "- id: rowprefix-v11-\n"
        "  scope: all-rows\n"
        "  row_prefixes:\n"
        "  - v11-\n"
        "  since: '2026-11-18'\n"
        "  by: operator\n"
        "  reason: 'Production kernel promotion gate; lifts upon signed v11 promotion package.'\n",
        encoding="utf-8",
    )

    # Staged D9-pending patch
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "demo_d9_pending.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    # Rowflow refusal-cap (2/3) + row-parked (3/3) + promotion row (excluded)
    flags = tmp_path / "flags"
    for rid, n_fails in (("ak-cap-row-20261201", 2), ("ak-parked-row-20261201", 3), ("v11-promote-row-20261201", 3)):
        _write_json(flags / "ready" / f"{rid}.json", {"id": rid, "owner": "autokernel"})
        for idx in range(1, n_fails + 1):
            _write_json(
                flags / "dryrun" / rid / f"FAIL-{idx}.json",
                {"kind": "launch", "reason": f"admission refused #{idx}"},
            )
    return ws, patches, flags


def test_decision_detector_all_trigger_classes_and_promotion_exclusion(tmp_path: Path):
    ws, patches, flags = _build_synthetic_workspace(tmp_path)
    rep = dd.detect_decisions(ws, d9_patches_dir=patches, flags_dir=flags, include_rowflow_caps=True)

    assert rep.read_only is True
    assert rep.never_sends is True
    assert rep.promotion_signing_excluded is True
    assert rep.llm_turns == 0

    subjects = {(e.trigger_class, e.subkind, e.subject) for e in rep.events}

    # Unresolved gates: open & unknown caught; resolved & fenced & gate:none NOT flagged
    assert ("unresolved_gate", "gate_open", "AK-GATED-OPEN") in subjects
    assert ("unresolved_gate", "gate_unknown", "AK-GATED-UNKNOWN") in subjects
    assert not any(e.subject == "AK-GATED-RESOLVED" for e in rep.events)
    assert not any(e.subject == "FENCED-EXAMPLE" for e in rep.events)
    assert not any(e.subject == "AK-OPEN-PRE" and e.trigger_class == "unresolved_gate" for e in rep.events)

    # Active holds: non-promotion holds emitted; rowprefix-v11- excluded!
    assert ("active_hold", "hold_loop_launch", "op-ak-hold") in subjects
    assert ("active_hold", "hold_all_rows_or_boxes", "a3b-box-hold") in subjects
    assert not any(e.subject == "rowprefix-v11-" for e in rep.events)

    # Verify closed_target_boxes detected on a3b-box-hold
    box_hold_ev = next(e for e in rep.events if e.subject == "a3b-box-hold")
    assert box_hold_ev.facts["affected_open_boxes"] == 1
    assert box_hold_ev.facts["closed_target_boxes"] == ["AK-DONE-1"]

    # Cap / D9 boundaries: pending D9 box, D9 patch, cap box, refusal_cap, row_parked; already-approved D9 NOT flagged
    assert ("cap_or_d9_boundary", "d9_ack_pending", "AK-D9-BOX") in subjects
    assert ("cap_or_d9_boundary", "d9_patch_pending", "demo_d9_pending") in subjects
    assert ("cap_or_d9_boundary", "cap_limit_boundary", "AK-CAP-BOX") in subjects
    assert ("cap_or_d9_boundary", "refusal_cap", "ak-cap-row") in subjects
    assert ("cap_or_d9_boundary", "row_parked", "ak-parked-row") in subjects
    assert not any(e.subject == "AK-D9-OLD" for e in rep.events)

    # Promotion ratification exclusion guard verified explicitly
    excluded_subjects = {x.subject for x in rep.excluded_promotion_items}
    assert "V11-122-PROMOTE" in excluded_subjects
    assert "CH-17" in excluded_subjects
    assert "rowprefix-v11-" in excluded_subjects
    assert "v11-promote-row-20261201" in excluded_subjects
    assert not any(e.subject in excluded_subjects for e in rep.events)


def test_decision_package_schema_traceability_and_read_only(tmp_path: Path):
    ws, patches, flags = _build_synthetic_workspace(tmp_path)

    def _snapshot(root: Path) -> list[tuple[str, float]]:
        return sorted(
            (str(p.relative_to(root)), p.stat().st_mtime)
            for p in root.rglob("*")
            if p.is_file()
        )

    before = _snapshot(tmp_path)
    rep1 = dd.detect_decisions(ws, d9_patches_dir=patches, flags_dir=flags, include_rowflow_caps=True)
    rep2 = dd.detect_decisions(ws, d9_patches_dir=patches, flags_dir=flags, include_rowflow_caps=True)
    after = _snapshot(tmp_path)
    assert before == after  # 100% read-only!

    # Deterministic evt_<sha12> IDs
    ids1 = [e.event_id for e in rep1.events]
    ids2 = [e.event_id for e in rep2.events]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1)
    assert all(re.match(r"^evt_[0-9a-f]{12}$", eid) for eid in ids1)

    # Every event has valid 3-option package matching OPERATING_CONSTRAINTS.md
    for ev in rep1.events:
        assert ev.evidence, ev.subject
        pkg = ev.package
        assert pkg.multi_select is False
        assert pkg.recommended_option == "A"
        assert pkg.context and pkg.question and pkg.default_if_no_choice and pkg.recommendation_rationale
        assert len(pkg.options) == 3
        assert [o.key for o in pkg.options] == ["A", "B", "C"]
        assert pkg.options[0].recommended is True and pkg.options[0].label.endswith("(Recommended)")
        assert all(not o.recommended and "(Recommended)" not in o.label for o in pkg.options[1:])
        for opt in pkg.options:
            assert opt.summary and opt.tradeoffs and opt.reversibility and opt.blast_radius
        auq = pkg.ask_user_question_payload
        assert auq["event_id"] == ev.event_id
        assert auq["multiSelect"] is False
        assert len(auq["options"]) == 3
        assert ev.event_id in auq["question"]
        json.dumps(ev.to_dict())

    # AskUserQuestion traceability audit
    traced_qs = [e.package.ask_user_question_payload for e in rep1.events]
    audit_ok = dd.audit_ask_user_questions(traced_qs, rep1.events)
    assert audit_ok["done_when_met"] is True
    assert audit_ok["traceability_rate"] == 1.0

    audit_bad = dd.audit_ask_user_questions(traced_qs + [{"question": "Ad-hoc untraced question?"}], rep1.events)
    assert audit_bad["done_when_met"] is False
    assert audit_bad["untraced_questions"] == 1

    # Markdown render contains event IDs and options
    md = dd.render_markdown(rep1)
    assert "# AKPL-P6 Decision-Needed Report" in md
    assert "(Recommended)" in md
    assert rep1.events[0].event_id in md


def test_decision_detector_holds_yaml_missing_fails_closed(tmp_path: Path):
    ws = tmp_path / "ws_no_holds"
    (ws / "handoffs" / "active").mkdir(parents=True)
    (ws / "handoffs" / "active" / "demo.md").write_text("- [ ] **BOX-1** open\n", encoding="utf-8")
    rep = dd.detect_decisions(ws)
    assert rep.counts_by_trigger_class["active_hold"] == 1
    assert rep.events[0].subject == "HOLDS-UNAVAILABLE"
    assert rep.events[0].subkind == "holds_unavailable"


def test_handback_symlink_to_tmp_and_live_dirty_prod_repo(tmp_path: Path):
    # Symlink resolving into /tmp must be caught by is_ephemeral_path(follow_symlinks=True)
    target = tmp_path / "real_scratch.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    link = tmp_path / "link_to_scratch.json"
    link.symlink_to(target)
    assert hv.is_ephemeral_path(str(link), follow_symlinks=True) is True

    # Live dirty production git tree check
    prod_repo, _ = _init_git_repo(tmp_path / "prod")
    (Path(prod_repo) / "README.md").write_text("dirty edit\n", encoding="utf-8")
    dirty_ctx = hv.HandbackContext(
        repo=prod_repo,
        production_paths=(prod_repo,),
        check_live_prod_git=True,
    )
    st_dirty = hv.verify_handback({"production_tree_untouched": True, "check_no_tmp": False}, ctx=dirty_ctx)
    assert not st_dirty.verified
    assert st_dirty.failing_rule_ids == ["HB-PROD-TREE-UNTOUCHED"]

    # Clean production git tree check passes
    subprocess.run(["git", "-C", prod_repo, "checkout", "--", "README.md"], check=True)
    st_clean = hv.verify_handback({"production_tree_untouched": True, "check_no_tmp": False}, ctx=dirty_ctx)
    assert st_clean.verified


def test_handback_extra_repos_and_non_string_paths_dict(tmp_path: Path):
    repo_a, _ = _init_git_repo(tmp_path / "repo_a")
    (Path(repo_a) / "unique_a.txt").write_text("only in repo_a\n", encoding="utf-8")
    subprocess.run(["git", "-C", repo_a, "add", "unique_a.txt"], check=True)
    subprocess.run(["git", "-C", repo_a, "commit", "-m", "unique commit in a"], check=True, capture_output=True)
    sha_a = subprocess.run(
        ["git", "-C", repo_a, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    repo_b, _ = _init_git_repo(tmp_path / "repo_b")
    # Without extra_repos, sha_a MUST fail in repo_b
    st_fail = hv.verify_handback({"commit": sha_a, "check_no_tmp": False}, ctx=hv.HandbackContext(repo=repo_b))
    assert not st_fail.verified and st_fail.failing_rule_ids == ["HB-GIT-COMMIT"]
    # With extra_repos=(repo_a,), sha_a MUST pass
    ctx = hv.HandbackContext(repo=repo_b, extra_repos=(repo_a,))
    st = hv.verify_handback(
        {
            "commit": sha_a,
            "paths": [{"path": "dense_mul_mat", "calls": 481}],  # profiler dict, not file path
            "check_no_tmp": False,
        },
        ctx=ctx,
    )
    assert st.verified, hv.render_stamp(st)


def test_handback_real_durable_module_sha256_verified():
    """Verify HB-ARTIFACT-SHA256 + HB-NO-TMP-CITATIONS + HB-PROD-TREE-UNTOUCHED on real durable module."""
    research_root = Path(__file__).resolve().parents[3]
    mod_rel = "scripts/kernel_rnd/autokernel/handback_verifier.py"
    mod_abs = research_root / mod_rel
    digest = hashlib.sha256(mod_abs.read_bytes()).hexdigest()
    ctx = hv.HandbackContext(repo=str(research_root), base_dir=str(research_root))

    st_ok = hv.verify_handback(
        {
            "receipt_id": "SELF-CHECK",
            "created_files": [mod_rel],
            "artifacts": [{"path": mod_rel, "sha256": digest}],
            "tests": {"passed": 20, "failed": 0},
            "static_gates": {"ruff": 0},
        },
        ctx=ctx,
    )
    assert st_ok.verified, hv.render_stamp(st_ok)

    st_bad = hv.verify_handback(
        {"artifacts": [{"path": mod_rel, "sha256": "a" * 64}]},
        ctx=ctx,
    )
    assert not st_bad.verified
    assert "HB-ARTIFACT-SHA256" in st_bad.failing_rule_ids


def test_failrule1_experiments_db_and_smoke_terminal_and_text():
    rows = [
        ({"attempt_id": "1", "status": "kept", "reason": ""}, "ok", "keep"),
        ({"attempt_id": "2", "status": "rejected", "sub": "compile error"}, "candidate", "compile"),
        ({"attempt_id": "3", "status": "rejected", "sub": "correctness:test-backend-ops"}, "candidate", "correctness_gate"),
        ({"attempt_id": "4", "status": "rejected", "sub": "oracle_unavailable"}, "harness", "job_script_error"),
        ({"attempt_id": "5", "status": "rejected", "sub": "noise:instrument_drift"}, "harness", "instrument_noise"),
        ({"attempt_id": "6", "status": "rejected", "sub": "decisive_regression"}, "candidate", "timing_loss"),
        ({"attempt_id": "7", "status": "rejected", "sub": "noise:effect_within_floor"}, "candidate", "noise"),
        ({"attempt_id": "8", "status": "rejected", "sub": "critic:hypothesis_unsound"}, "candidate", "candidate_other"),
    ]
    for row, exp_side, exp_klass in rows:
        res = hv.classify_failure(row, source="experiment_row")
        assert (res.side, res.klass) == (exp_side, exp_klass), (row["attempt_id"], res)

    # Smoke terminal verdicts
    t_stop = hv.classify_failure({"id": "s1", "smoke_terminal": {"verdict": "FUTILITY_HARNESS_STOPPED", "reason": "stopped"}}, source="fail")
    assert (t_stop.side, t_stop.klass) == ("harness", "oom_timeout_stop")
    t_pass = hv.classify_failure({"id": "s2", "smoke_result": {"result_path": "out/RESULT.json", "verdict": "PASS_CORRECTNESS"}}, source="fail")
    assert (t_pass.side, t_pass.klass) == ("ok", "pass")
    t_corr = hv.classify_failure({"id": "s3", "smoke_result": {"result_path": "out/RESULT.json", "verdict": "FAIL_CORRECTNESS"}}, source="fail")
    assert (t_corr.side, t_corr.klass) == ("candidate", "correctness_gate")

    # Raw text classification
    raw_res = hv.classify_failure("ninja: build stopped: subcommand failed.", source="text")
    assert (raw_res.side, raw_res.klass) == ("candidate", "compile")


def test_decision_detector_index_row_gate_owner_filter_and_ephemeral_sanitization(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws2"
    ha = ws / "handoffs" / "active"
    ha.mkdir(parents=True)
    (ha / "routing-and-optimization-index.md").write_text(
        "| ID | Track | Handoff |\n|---|---|---|\n| RTG-99 | demo | [demo-open.md](demo-open.md) |\n| RTG-98 | done | [demo-done.md](demo-done.md) |\n",
        encoding="utf-8",
    )
    (ha / "demo-open.md").write_text("**Owner**: pipeline-mgmt\n- [ ] **OPEN-1** still open\n", encoding="utf-8")
    (ha / "demo-done.md").write_text("**Owner**: pipeline-mgmt\n- [x] **DONE-1** closed\n", encoding="utf-8")
    (ha / "consumer.md").write_text(
        "**Owner**: autokernel\n"
        "- [ ] **CONS-OPEN** blocked on open index row; scratch /mnt/raid0/llm/tmp/leak/run\n"
        "      · gate: RTG-99\n"
        "- [ ] **CONS-CLOSED** blocked on closed index row (should resolve)\n"
        "      · gate: RTG-98\n",
        encoding="utf-8",
    )
    (ha / "holds.yaml").write_text(
        "holds:\n"
        "- id: demo-hold\n"
        "  scope: loop-launch\n"
        "  launch_only: true\n"
        "  sessions:\n"
        "  - autokernel-loop\n"
        "  since: '2026-12-01'\n"
        "  by: operator\n"
        "  reason: 'Hold note citing /tmp/scratch/foo'\n",
        encoding="utf-8",
    )

    # Exercise stdlib YAML fallback path explicitly
    monkeypatch.setattr(dd, "_yaml", None)
    rep = dd.detect_decisions(ws, owner_filter="autokernel")
    subjects = [e.subject for e in rep.events]
    assert "CONS-OPEN" in subjects
    assert "CONS-CLOSED" not in subjects
    assert "demo-hold" not in subjects  # owner is pipeline-mgmt for 'demo-hold'

    rep_all = dd.detect_decisions(ws)
    serialized = json.dumps(rep_all.to_dict())
    assert "/tmp/" not in serialized


def test_cli_entrypoints_offline(tmp_path: Path, capsys):
    # handback_verifier CLI classify
    rec_file = _write_json(tmp_path / "FAIL-1.json", {"id": "cli-1", "reason": "admission refused: refuse rc=12"})
    inbox = tmp_path / "inbox.jsonl"
    rc = hv.main(["classify", str(rec_file), "--source", "fail", "--inbox-jsonl", str(inbox)])
    assert rc == 1  # harness side returns exit 1
    out = json.loads(capsys.readouterr().out)
    assert out["side"] == "harness" and out["routing"]["route_target"] == "pipeline_inbox"
    assert inbox.is_file() and len(inbox.read_text().splitlines()) == 1

    # decision_detector CLI --json
    ws, patches, _ = _build_synthetic_workspace(tmp_path / "cli_ws")
    rc2 = dd.main(["--workspace", str(ws), "--d9-patches-dir", str(patches), "--json"])
    assert rc2 == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["promotion_signing_excluded"] is True
    assert rep_out["counts_by_trigger_class"]["unresolved_gate"] == 2

