#!/usr/bin/env python3
"""Unit tests for AKPL-P3: akpl_p3_tail_split.py (offline, zero inference, D9-safe, op-ak-hold compliant)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
import pytest

from . import akpl_p3_tail_split as p3
from . import row_chain_scaffolder as rcs
from .history_replay import akpl_p0_estimate_from_history as akpl_p0
from .history_replay import akpl_p1_gate_evaluator as akpl_p1


def _make_candidate(
    idx: int = 1,
    *,
    base_tip: str = "16ba80e29e7f9c2298c3d1125436f425940a94ea",
    commit: str | None = None,
    surface: str = "mi210_gpu",
    test_targets: tuple[str, ...] = ("test-akpl-p3-unit",),
    candidate_id: str | None = None,
    hypothesis_id: str | None = None,
) -> rcs.CandidateRecord:
    cid = candidate_id or f"p3-cand-{idx:02d}"
    csha = commit or hashlib.sha256(f"{cid}:{base_tip}:commit".encode("utf-8")).hexdigest()[:40]
    psha = hashlib.sha256(f"{cid}:{base_tip}:patch".encode("utf-8")).hexdigest()
    return rcs.CandidateRecord(
        candidate_id=cid,
        base_champion_commit=base_tip,
        candidate_commit=csha,
        patch_sha256=psha,
        target_surface=surface,
        model="Qwen3.8-27B Q8_0",
        recipe={"serving_path": "27b-q8_0|mi210", "pairs": 5},
        target_tree="/mnt/raid0/llm/llama.cpp-experimental",
        target_branch="llama.cpp-experimental",
        hypothesis_id=hypothesis_id or f"HYP-P3-{idx:02d}",
        predicted_effect="+4.0% MI210 decode",
        features=(
            rcs.FeatureCommit(
                feature_id=f"P3-FEAT-{idx:02d}",
                commit_sha=csha,
                test_targets=test_targets,
                subject=f"feature {cid}",
            ),
        ),
    )


def _pass_verdict(row_id: str = "p3-row-timing-20261201") -> dict:
    return akpl_p1.evaluate_result(
        {
            "complete": True,
            "verdict": "PASS",
            "polar": "PASS",
            "stage": "timing",
            "backend": "gpu",
            "at": "2026-12-01T08:00:00Z",
            "speed": {
                "model": akpl_p1.default_bench_floors()["floor_model"],
                "surface": "tg128",
                "pairs": 5,
                "effect_pct": 5.1,
            },
        },
        kld_policy=akpl_p1.load_kld_policy(),
        bench_floors=akpl_p1.default_bench_floors(),
        ppl_contract=akpl_p1.default_ppl_contract(),
        futility_cfg=akpl_p1.default_futility_cfg(),
        ended={"rc": "0", "reason": "complete"},
        row=row_id,
        backend="gpu",
    )


def _init_git_repo(repo_path: Path, ref: str = "ak/champion/llama-cpp-test") -> str:
    subprocess.run(["git", "init", "-q", str(repo_path)], check=True)
    for rel, txt in (
        ("ggml/src/ggml-hip/a.cu", "line0\nline1\nline2\n"),
        ("ggml/src/ggml-hip/b.cu", "b0\n"),
        ("src/llama-vocab.cpp", "v0\n"),
    ):
        fp = repo_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(txt, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_path), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo_path),
            "-c",
            "user.email=test@epyc.local",
            "-c",
            "user.name=Test",
            "commit",
            "-qm",
            "initial base",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo_path), "branch", ref], check=True)
    return subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().lower()


def _commit_on_base(repo_path: Path, base_sha: str, rel_path: str, content: str, msg: str) -> str:
    """Create a commit directly on ``base_sha`` using a detached worktree."""
    wt = repo_path.parent / f"wt-{abs(hash((base_sha, rel_path, msg))) % 100000}"
    if not wt.exists():
        subprocess.run(
            ["git", "-C", str(repo_path), "worktree", "add", "-q", "--detach", str(wt), base_sha],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(wt), "checkout", "-q", "--detach", base_sha], check=True)
    (wt / rel_path).write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(wt), "add", rel_path], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(wt),
            "-c",
            "user.email=test@epyc.local",
            "-c",
            "user.name=Test",
            "commit",
            "-qm",
            msg,
        ],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().lower()


# ---------------------------------------------------------------------------
# 1. Multi-Lane CandidateRecord Emission -> AKPL-P2 4-Stage DAG Integration
# ---------------------------------------------------------------------------


def test_multilane_parallel_emission_to_akpl_p2_dag(tmp_path: Path) -> None:
    cands = [_make_candidate(i) for i in range(1, 7)]
    res = p3.run_tail_split_lanes(
        cands,
        out_dir=tmp_path / "handoff-w4",
        workers=4,
        estimate_table=p3.DEFAULT_ESTIMATE_TABLE_PATH,
    )

    assert res["schema"] == p3.LANE_HANDOFF_SCHEMA
    assert res["execution_mode"] == "parallel_tail_split"
    assert res["workers_requested"] == 4
    assert res["op_ak_hold_respected"] is True
    assert res["publish_approved"] is False
    assert res["auto_published"] is False
    assert res["candidates_emitted"] == 6
    assert res["total_rows_scaffolded"] == 24
    assert res["total_lane_lock_wait_s"] == 0.0
    assert Path(res["handoff_manifest_path"]).is_file()

    # Every candidate's AKPL-P2 manifest verifies cleanly and refuses unapproved publish
    for em in res["emissions"]:
        assert em["manifest_verified"] is True
        assert em["publish_approved"] is False
        assert em["stage_count"] == 4
        assert em["lock_wait_s"] == 0.0
        ver = rcs.verify_publish_manifest(em["manifest_path"])
        assert ver["ok"] is True
        assert ver["dag"]["is_acyclic"] is True
        assert ver["dag"]["dangling_deps"] == []
        with pytest.raises(rcs.PublishApprovalRequiredError):
            rcs.execute_publish_manifest(em["manifest_path"], publish_approved=True, owner_id="autokernel")

    # Keeper packing isolates CPU builds onto q0, q2, q3 away from MI210 q1 host threads
    packing = res["keeper_packing"]
    assert packing["total_rows"] == 24
    assert packing["gpu_q1_isolated_from_builds"] is True
    assert set(packing["build_quarters_used"]) == {"q0", "q2", "q3"}
    ranks = [r["priority_rank"] for r in packing["rows"]]
    assert ranks == sorted(ranks)
    assert ranks[0] == p3.STAGE_PRIORITY_RANKS["fold_check"]
    assert ranks[-1] == p3.STAGE_PRIORITY_RANKS["build"]


def test_op_ak_hold_and_fail_closed_guards(tmp_path: Path) -> None:
    cand = _make_candidate(1)
    with pytest.raises(p3.LiveLoopHoldError):
        p3.run_tail_split_lanes([cand], out_dir=tmp_path / "live", workers=4, allow_live_loop=True)
    with pytest.raises(rcs.PublishApprovalRequiredError):
        p3.run_tail_split_lanes([cand], out_dir=tmp_path / "pub", workers=4, publish_approved=True)
    with pytest.raises(ValueError, match="workers"):
        p3.run_tail_split_lanes([cand], out_dir=tmp_path / "badw", workers=0)

    # Frozen production branch/tree refused in ChampionCasStore
    store = p3.ChampionCasStore(tmp_path / "cas.json")
    with pytest.raises(rcs.FrozenProductionTargetError):
        store.init_state("16ba80e29e7f9c2298c3d1125436f425940a94ea", champion_ref="production-consolidated-v10")
    with pytest.raises(rcs.FrozenProductionTargetError):
        store.init_state("16ba80e29e7f9c2298c3d1125436f425940a94ea", target_tree="/mnt/raid0/llm/llama.cpp")
    with pytest.raises(rcs.FrozenProductionTargetError):
        p3.ChampionCasStore(tmp_path / "cas2.json", git_repo="/mnt/raid0/llm/llama.cpp")


# ---------------------------------------------------------------------------
# 2. advance_champion_cas: Success, Stale Conflict, Guards, Concurrent Race
# ---------------------------------------------------------------------------


def test_cas_advance_success_and_stale_tip_conflict_rejection(tmp_path: Path) -> None:
    base_tip = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    state_path = tmp_path / "champion_state.json"
    store = p3.ChampionCasStore(state_path)
    init = store.init_state(base_tip)
    assert init["champion_tip"] == base_tip
    assert init["epoch"] == 0

    c1 = _make_candidate(1, base_tip=base_tip)
    c2 = _make_candidate(2, base_tip=base_tip)
    verdict = _pass_verdict()
    assert verdict["verdict"] == "PASS"
    assert verdict["llm_turns"] == 0

    # First lane advances cleanly
    r1 = p3.advance_champion_cas(state_path, base_tip, c1, verdict, built_commit=c1.candidate_commit)
    assert r1.advanced is True
    assert r1.status == "ADVANCED"
    assert r1.cas_conflict is False
    assert r1.needs_rebase is False
    assert r1.expected_tip == base_tip
    assert r1.new_tip == c1.candidate_commit
    assert r1.epoch == 1

    # Second lane racing on stale base_tip is cleanly rejected without mutating state
    r2 = p3.advance_champion_cas(state_path, base_tip, c2, verdict, built_commit=c2.candidate_commit)
    assert r2.advanced is False
    assert r2.status == "STALE_BASE"
    assert r2.cas_conflict is True
    assert r2.needs_rebase is True
    assert r2.expected_tip == base_tip
    assert r2.actual_tip == c1.candidate_commit
    assert r2.new_tip == c1.candidate_commit
    assert r2.epoch == 1

    # Duplicate promotion of c1 is rejected cleanly (zero double-promotion)
    r_dup = p3.advance_champion_cas(state_path, base_tip, c1, verdict, built_commit=c1.candidate_commit)
    assert r_dup.advanced is False
    assert r_dup.status == "ALREADY_LANDED"
    assert r_dup.epoch == 1

    state_after = store.read_state()
    assert state_after["champion_tip"] == c1.candidate_commit
    assert state_after["epoch"] == 1
    assert len(state_after["history"]) == 1


def test_cas_rejects_non_pass_verdict_base_mismatch_and_unbuilt_commit(tmp_path: Path) -> None:
    base_tip = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    state_path = tmp_path / "champion_state.json"
    p3.ChampionCasStore(state_path).init_state(base_tip)
    c1 = _make_candidate(1, base_tip=base_tip)

    # FAIL / NOISE / FUTILITY verdicts refused
    for bad_verdict in (
        "FAIL",
        {"schema": akpl_p1.SCHEMA, "verdict": "FAIL", "gate_id": "kld.27b.max", "llm_turns": 0},
        {"verdict": "NOISE", "gate_id": "bench.speed_floor"},
        {"verdict": "FUTILITY", "gate_id": "futility.stop"},
    ):
        res = p3.advance_champion_cas(state_path, base_tip, c1, bad_verdict)
        assert res.advanced is False
        assert res.status == "REJECTED_VERDICT"

    # Base mismatch refused (no keep lands on a base it was not built from)
    other_tip = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    res_mm = p3.advance_champion_cas(state_path, other_tip, c1, "PASS")
    assert res_mm.advanced is False
    assert res_mm.status == "REJECTED_BASE_MISMATCH"
    assert res_mm.cas_conflict is True

    # Built commit mismatch refused
    res_unbuilt = p3.advance_champion_cas(
        state_path,
        base_tip,
        c1,
        "PASS",
        built_commit="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )
    assert res_unbuilt.advanced is False
    assert res_unbuilt.status == "REJECTED_UNBUILT_COMMIT"
    assert p3.ChampionCasStore(state_path).read_state()["epoch"] == 0


def test_cas_concurrent_multithread_race_zero_double_promotions(tmp_path: Path) -> None:
    # Wave 1: 7 threads race simultaneously at a barrier on base_tip
    proof_w7 = p3.run_concurrent_cas_contention_proof(workers=7)
    assert proof_w7["zero_double_promotions_verified"] is True
    assert proof_w7["winners_count"] == 1
    assert proof_w7["stale_rejections_count"] == 6
    assert proof_w7["double_promotions"] == 0
    assert proof_w7["final_epoch"] == 1
    assert proof_w7["history_length"] == 1

    # Wave 2: Direct multi-wave race on one shared store (5 threads wave 1 -> 5 threads wave 2)
    base0 = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    store = p3.ChampionCasStore(tmp_path / "race.json")
    store.init_state(base0)

    def _run_wave(expected: str, n: int, prefix: str) -> tuple[list[p3.CasResult], str]:
        bar = threading.Barrier(n)
        out: list[p3.CasResult | None] = [None] * n

        def _worker(k: int) -> None:
            cand = _make_candidate(k + 1, base_tip=expected, candidate_id=f"{prefix}-w{k}")
            bar.wait(timeout=10.0)
            out[k] = store.advance_champion_cas(expected, cand, "PASS", built_commit=cand.candidate_commit)

        threads = [threading.Thread(target=_worker, args=(k,)) for k in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
        res = [x for x in out if x is not None]
        assert len(res) == n
        winners = [x for x in res if x.advanced]
        assert len(winners) == 1
        assert sum(1 for x in res if x.status == "STALE_BASE" and x.cas_conflict) == n - 1
        return res, winners[0].new_tip

    _, tip1 = _run_wave(base0, 5, "wave1")
    _, tip2 = _run_wave(tip1, 5, "wave2")
    st = store.read_state()
    assert st["epoch"] == 2
    assert st["champion_tip"] == tip2
    assert len(st["history"]) == 2
    assert st["history"][0]["previous_tip"] == base0
    assert st["history"][1]["previous_tip"] == tip1


def test_cas_real_git_repo_update_ref_atomic(tmp_path: Path) -> None:
    ref = "ak/champion/llama-cpp-test"
    repo = tmp_path / "exp-repo"
    b0 = _init_git_repo(repo, ref=ref)
    c1_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/a.cu", "line0\nline1-c1\nline2\n", "cand c1")
    c2_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/b.cu", "b1\n", "cand c2")

    state_path = tmp_path / "git_cas.json"
    store = p3.ChampionCasStore(state_path, git_repo=repo)
    store.init_state(b0, champion_ref=ref, target_tree=str(repo))

    cand1 = _make_candidate(1, base_tip=b0, commit=c1_sha)
    cand2 = _make_candidate(2, base_tip=b0, commit=c2_sha)

    r1 = store.advance_champion_cas(b0, cand1, _pass_verdict(), built_commit=c1_sha)
    assert r1.advanced is True
    assert subprocess.run(
        ["git", "-C", str(repo), "rev-parse", ref], capture_output=True, text=True, check=True
    ).stdout.strip().lower() == c1_sha

    r2 = store.advance_champion_cas(b0, cand2, _pass_verdict(), built_commit=c2_sha)
    assert r2.advanced is False
    assert r2.status == "STALE_BASE"
    assert r2.actual_tip == c1_sha


# ---------------------------------------------------------------------------
# 3. Stale-Lane Rebase-and-Recheck: Clean, Conflict-Abort, DS41-C116 Gate
# ---------------------------------------------------------------------------


def test_stale_lane_clean_rebase_oracle_only_and_retime_no_redraw(tmp_path: Path) -> None:
    b0 = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    b1 = "2222222222222222222222222222222222222222"
    rb_sha = "3333333333333333333333333333333333333333"
    cand = _make_candidate(7, base_tip=b0, test_targets=("test-ink2-kernel",))

    # Case A: Champion only touched non-measured vocab file -> oracle-only recheck (skips timing, no redraw!)
    res_orth = p3.rebase_and_recheck_stale_lane(
        cand,
        b1,
        out_dir=tmp_path / "rb-orth",
        rebase_fn=lambda c, nt: p3.RebaseAttempt(
            clean=True,
            rebased_commit=rb_sha,
            touched_paths=("ggml/src/ggml-hip/ink2.cu",),
            champion_moved_paths=("src/llama-vocab.cpp",),
            preserved_test_targets=("test-ink2-kernel",),
        ),
        prior_stage_rows={"build": "akc-p3-cand-07-build-20261201"},
        prior_timing_evidence=["data/prior-timing-RESULT.json"],
    )
    assert res_orth["status"] == "REBASED_RECHECK"
    assert res_orth["rebased"] is True
    assert res_orth["redraw_required"] is False
    assert res_orth["hypothesis_preserved"] is True
    assert res_orth["hypothesis_id"] == cand.hypothesis_id
    assert res_orth["ds41_c116_passed"] is True
    assert res_orth["retime_required"] is False
    assert res_orth["stages"] == ["build", "oracle", "fold_check"]
    assert res_orth["skipped_stages"] == ["timing"]
    assert res_orth["publish_approved"] is False
    assert res_orth["manifest_verified"] is True
    ver_a = rcs.verify_publish_manifest(res_orth["manifest_path"])
    assert ver_a["ok"] is True
    assert [r["stage"] for r in res_orth["emitted_chain"]["rows"]] == ["build", "oracle", "fold_check"]
    assert res_orth["emitted_chain"]["rows"][0]["supersedes"] == "akc-p3-cand-07-build-20261201"

    # Case B: Both candidate and champion touched measured GPU kernel paths -> full 4-stage re-verify (still no redraw!)
    res_meas = p3.rebase_and_recheck_stale_lane(
        cand,
        b1,
        out_dir=tmp_path / "rb-meas",
        rebase_fn=lambda c, nt: p3.RebaseAttempt(
            clean=True,
            rebased_commit=rb_sha,
            touched_paths=("ggml/src/ggml-hip/ink2.cu",),
            champion_moved_paths=("ggml/src/ggml-hip/mmvq.cu",),
            preserved_test_targets=("test-ink2-kernel",),
        ),
    )
    assert res_meas["status"] == "REBASED_RECHECK"
    assert res_meas["redraw_required"] is False
    assert res_meas["retime_required"] is True
    assert res_meas["stages"] == ["build", "oracle", "timing", "fold_check"]
    assert res_meas["skipped_stages"] == []
    assert res_meas["manifest_verified"] is True
    assert rcs.verify_publish_manifest(res_meas["manifest_path"])["ok"] is True


def test_stale_lane_real_git_private_index_rebase_and_conflict_abort(tmp_path: Path) -> None:
    ref = "ak/champion/llama-cpp-rb"
    repo = tmp_path / "rb-repo"
    b0 = _init_git_repo(repo, ref=ref)

    # Champion advances on non-measured file src/llama-vocab.cpp AND measured file a.cu (two tests)
    tip_vocab = _commit_on_base(repo, b0, "src/llama-vocab.cpp", "v1-champ\n", "champ vocab")
    cand_clean_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/b.cu", "b1-cand\n", "cand b")
    cand_clean = _make_candidate(10, base_tip=b0, commit=cand_clean_sha)

    res_clean = p3.rebase_and_recheck_stale_lane(
        cand_clean,
        tip_vocab,
        out_dir=tmp_path / "rb-git-clean",
        git_repo=repo,
    )
    assert res_clean["status"] == "REBASED_RECHECK"
    assert res_clean["redraw_required"] is False
    assert res_clean["retime_required"] is False
    assert res_clean["stages"] == ["build", "oracle", "fold_check"]
    # Verify real git parent of rebased commit is tip_vocab, and working tree stayed completely clean!
    rebased_parent = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", f"{res_clean['rebased_commit']}^"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().lower()
    assert rebased_parent == tip_vocab
    assert subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout.strip() == ""

    # Real merge conflict on the same line of ggml/src/ggml-hip/a.cu -> CONFLICT_ABORT fallback
    tip_conflict = _commit_on_base(repo, b0, "ggml/src/ggml-hip/a.cu", "line0\nCHAMPION_EDIT\nline2\n", "champ a")
    cand_conf_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/a.cu", "line0\nCANDIDATE_EDIT\nline2\n", "cand a")
    cand_conf = _make_candidate(11, base_tip=b0, commit=cand_conf_sha)

    res_conf = p3.rebase_and_recheck_stale_lane(
        cand_conf,
        tip_conflict,
        out_dir=tmp_path / "rb-git-conflict",
        git_repo=repo,
    )
    assert res_conf["status"] == "CONFLICT_ABORT"
    assert res_conf["rebased"] is False
    assert res_conf["redraw_required"] is True
    assert res_conf["emitted_chain"] is None
    assert "ggml/src/ggml-hip/a.cu" in res_conf["conflict_files"]


def test_stale_lane_rebase_rejects_missing_ds41_c116_test(tmp_path: Path) -> None:
    b0 = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    b1 = "4444444444444444444444444444444444444444"
    rb_sha = "5555555555555555555555555555555555555555"
    cand = _make_candidate(12, base_tip=b0, test_targets=("test-ds41-mandatory",))

    # Rebase drops mandatory test target -> REJECTED_DS41_C116
    res = p3.rebase_and_recheck_stale_lane(
        cand,
        b1,
        out_dir=tmp_path / "rb-ds41-drop",
        rebase_fn=lambda c, nt: p3.RebaseAttempt(
            clean=True,
            rebased_commit=rb_sha,
            touched_paths=("ggml/src/ggml-hip/a.cu",),
            champion_moved_paths=("src/llama-vocab.cpp",),
            preserved_test_targets=("test-some-other-unrelated-test",),
        ),
    )
    assert res["status"] == "REJECTED_DS41_C116"
    assert res["rebased"] is False
    assert res["ds41_c116_passed"] is False
    assert res["emitted_chain"] is None
    assert "P3-FEAT-12:test-ds41-mandatory" in res["missing_tests"]

    # Strict mode raises FeatureGateError directly
    with pytest.raises(rcs.FeatureGateError, match="DS41-C116"):
        p3.rebase_and_recheck_stale_lane(
            cand,
            b1,
            out_dir=tmp_path / "rb-ds41-strict",
            rebase_fn=lambda c, nt: p3.RebaseAttempt(
                clean=True,
                rebased_commit=rb_sha,
                preserved_features=(
                    rcs.FeatureCommit(feature_id="P3-FEAT-12", commit_sha=rb_sha, test_targets=("TBD",)),
                ),
            ),
            strict_ds41=True,
        )


# ---------------------------------------------------------------------------
# 4. Quiet Timing Row Exclusive Lock vs Concurrent Non-Exclusive Build/Oracle
# ---------------------------------------------------------------------------


def test_quiet_timing_mutex_exclusive_while_build_and_oracle_run_concurrently(tmp_path: Path) -> None:
    # Verify region token disjointness between CPU build quarters and MI210 quiet timing
    gpu_timing_regions = rcs.SURFACE_SPECS["mi210_gpu"].regions
    for q in p3.CLEAN_BUILD_QUARTERS:
        assert p3.regions_conflict(q, gpu_timing_regions) is False
    assert p3.regions_conflict("mi210_0,0-47", "q2,q3") is False  # dual-half packing: half-gpu || half-cpu
    assert p3.regions_conflict("mi210_0,0-47", gpu_timing_regions) is True

    mtx = p3.QuietTimingMutex(tmp_path / "locks", surface="mi210_gpu")
    timing_active = 0
    timing_max = 0
    non_excl_active = 0
    non_excl_max = 0
    overlap_with_timing_observed = False
    obs_lock = threading.Lock()
    timing_recorders: list[akpl_p0.TailTimingRecorder] = []
    start_bar = threading.Barrier(7)

    def _timing_worker(k: int) -> None:
        nonlocal timing_active, timing_max
        rec = akpl_p0.TailTimingRecorder(lane=f"timing-{k}", iteration_id=f"t-{k}")
        start_bar.wait(timeout=10.0)
        with mtx.acquire(
            candidate_id=f"cand-t-{k}",
            row_id=f"row-t-{k}",
            timeout_s=10.0,
            timing_recorder=rec,
        ) as lease:
            # Verify region-lock compatible metadata file was written while held
            lock_doc = json.loads(Path(lease.lock_files[0]).read_text(encoding="utf-8"))
            assert lock_doc["schema"] == p3.QUIET_TIMING_LOCK_SCHEMA
            assert lock_doc["lock_mode"] == "exclusive_quiet_timing"
            assert lock_doc["candidate_id"] == f"cand-t-{k}"
            with obs_lock:
                timing_active += 1
                timing_max = max(timing_max, timing_active)
            time.sleep(0.04)
            with obs_lock:
                timing_active -= 1
        with obs_lock:
            timing_recorders.append(rec)

    def _non_exclusive_worker(stage: str, k: int) -> None:
        nonlocal non_excl_active, non_excl_max, overlap_with_timing_observed
        policy = p3.assert_non_exclusive_stage(stage)
        assert policy["exclusive"] is False
        assert policy["requires_quiet_timing_mutex"] is False
        start_bar.wait(timeout=10.0)
        with obs_lock:
            non_excl_active += 1
            non_excl_max = max(non_excl_max, non_excl_active)
        for _ in range(8):
            with obs_lock:
                if timing_active == 1:
                    overlap_with_timing_observed = True
            time.sleep(0.01)
        with obs_lock:
            non_excl_active -= 1

    threads = [threading.Thread(target=_timing_worker, args=(i,)) for i in range(3)]
    threads += [threading.Thread(target=_non_exclusive_worker, args=("build", i)) for i in range(2)]
    threads += [threading.Thread(target=_non_exclusive_worker, args=("oracle", i)) for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)

    stats = mtx.stats
    assert timing_max == 1
    assert stats["max_concurrent_holders"] == 1
    assert stats["acquisitions"] == 3
    assert stats["active_holders"] == 0
    assert stats["total_wait_s"] > 0.0
    assert non_excl_max >= 2
    assert overlap_with_timing_observed is True
    assert any(r.to_dict()["lock_wait_s"] > 0.0 for r in timing_recorders)


def test_quiet_timing_mutex_timeout(tmp_path: Path) -> None:
    mtx = p3.QuietTimingMutex(tmp_path / "locks", surface="mi210_gpu")
    held_evt = threading.Event()
    release_evt = threading.Event()

    def _holder() -> None:
        with mtx.acquire(candidate_id="holder", row_id="row-holder", timeout_s=5.0):
            held_evt.set()
            release_evt.wait(timeout=5.0)

    th = threading.Thread(target=_holder)
    th.start()
    assert held_evt.wait(timeout=5.0)
    try:
        with pytest.raises(p3.QuietTimingLockTimeout):
            with mtx.acquire(candidate_id="waiter", row_id="row-waiter", timeout_s=0.05):
                pass
    finally:
        release_evt.set()
        th.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 5. --workers 1 Legacy Sequential Path Parity
# ---------------------------------------------------------------------------


def test_workers_1_legacy_sequential_path_parity(tmp_path: Path) -> None:
    cands = [_make_candidate(i) for i in range(1, 5)]

    res_w1 = p3.run_tail_split_lanes(cands, out_dir=tmp_path / "w1", workers=1)
    res_legacy_flag = p3.run_tail_split_lanes(cands, out_dir=tmp_path / "w4-legacy", workers=4, legacy_tail=True)
    res_w4 = p3.run_tail_split_lanes(cands, out_dir=tmp_path / "w4-par", workers=4)

    assert res_w1["execution_mode"] == "legacy_sequential"
    assert res_w1["max_observed_lane_concurrency"] == 1
    assert all(e["lane"] == "lane-0" for e in res_w1["emissions"])
    assert [e["candidate_id"] for e in res_w1["emissions"]] == [c.candidate_id for c in cands]

    assert res_legacy_flag["execution_mode"] == "legacy_sequential"
    assert res_legacy_flag["max_observed_lane_concurrency"] == 1
    assert [e["candidate_id"] for e in res_legacy_flag["emissions"]] == [c.candidate_id for c in cands]

    # Parallel emission produces identical scaffolded row IDs & estimates (zero state divergence!)
    w1_rows = [(r["row_id"], r["estimate_s"], r["stage"]) for r in res_w1["keeper_packing"]["rows"]]
    lf_rows = [(r["row_id"], r["estimate_s"], r["stage"]) for r in res_legacy_flag["keeper_packing"]["rows"]]
    w4_rows = [(r["row_id"], r["estimate_s"], r["stage"]) for r in res_w4["keeper_packing"]["rows"]]
    assert w1_rows == lf_rows == w4_rows


# ---------------------------------------------------------------------------
# 6. Deterministic W=1 / W=4 / W=7 Tail-Split Simulation Metrics & CLI
# ---------------------------------------------------------------------------


def test_deterministic_w1_w4_w7_simulation_replay_and_lock_wait_collapse() -> None:
    sim1 = p3.simulate_tail_split_replay(workers_list=(1, 4, 7), surface="mi210_gpu")
    sim2 = p3.simulate_tail_split_replay(workers_list=(1, 4, 7), surface="mi210_gpu")

    assert sim1["schema"] == p3.SIMULATION_REPORT_SCHEMA
    assert sim1["inference_executed"] is False
    assert sim1["op_ak_hold_respected"] is True

    # Deterministic discrete-event replay across repeated invocations
    assert sim1["runs"] == sim2["runs"]

    # W=1 exact legacy sequential parity
    r1 = sim1["runs"]["W=1"]
    assert r1["akpl_p3_tail_split"]["legacy_w1_parity_exact"] is True
    assert r1["akpl_p3_tail_split"]["makespan_s"] == r1["monolithic"]["makespan_s"]
    assert r1["akpl_p3_tail_split"]["worker_lane_lock_wait_share"] == 0.0
    assert r1["akpl_p3_tail_split"]["cas_stale_conflicts"] == 0

    # W=4 and W=7 lock-wait collapse, >=2 concurrent builds overlapping GPU timing, zero double promotions
    for wk in ("W=4", "W=7"):
        rw = sim1["runs"][wk]
        cmp = rw["comparison"]
        p3_run = rw["akpl_p3_tail_split"]
        assert cmp["akpl_p3_worker_lane_lock_wait_share"] == 0.0
        assert cmp["worker_lane_lock_wait_collapse_pct"] == 100.0
        assert cmp["akpl_p3_exclusive_slot_wait_share"] < cmp["monolithic_lock_wait_share"]
        assert cmp["akpl_p3_exclusive_slot_wait_share"] < p3.AKPL_P0_MI210_W7_LOCK_WAIT_SHARE
        assert cmp["speedup_vs_monolithic_x"] > 2.0
        assert cmp["device_busy_above_run11_15_8pct"] is True
        assert cmp["zero_double_promotions"] is True
        assert cmp["zero_keeps_on_unbuilt_base"] is True
        assert p3_run["max_concurrent_builds"] >= 2
        assert p3_run["max_concurrent_quiet_timing"] == 1
        assert p3_run["max_concurrent_cas"] == 1
        assert p3_run["parallel_witness_2builds_1timing"] is not None
        assert len(p3_run["parallel_witness_2builds_1timing"]["concurrent_builds"]) >= 2
        assert p3_run["cas_stale_conflicts"] > 0
        assert p3_run["rebases_clean_recheck"] > 0
        assert p3_run["rebases_conflict_abort"] >= 1
        assert p3_run["double_promotions"] == 0

    assert sim1["live_concurrent_cas_proof"]["W=4"]["zero_double_promotions_verified"] is True
    assert sim1["live_concurrent_cas_proof"]["W=7"]["zero_double_promotions_verified"] is True


def test_cli_handoff_cas_rebase_and_simulate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = "ak/champion/llama-cpp-cli"
    repo = tmp_path / "cli-repo"
    b0 = _init_git_repo(repo, ref=ref)
    c1_sha = _commit_on_base(repo, b0, "src/llama-vocab.cpp", "v1\n", "cli c1")
    c2_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/b.cu", "b1\n", "cli c2")
    cand1 = _make_candidate(1, base_tip=b0, commit=c1_sha)
    cand2 = _make_candidate(2, base_tip=b0, commit=c2_sha)

    cands_file = tmp_path / "cands.json"
    cands_file.write_text(json.dumps([cand1.to_dict(), cand2.to_dict()]), encoding="utf-8")

    # 1. handoff --workers 1
    rc = p3.main(["handoff", "--candidates", str(cands_file), "--out-dir", str(tmp_path / "ho1"), "--workers", "1"])
    assert rc == 0
    ho1 = json.loads(capsys.readouterr().out)
    assert ho1["execution_mode"] == "legacy_sequential"
    assert ho1["candidates_emitted"] == 2

    # 2. cas-advance (succeeds for c1, returns rc=1 STALE_BASE for c2)
    state_file = tmp_path / "cli_cas.json"
    p3.ChampionCasStore(state_file, git_repo=repo).init_state(b0, champion_ref=ref, target_tree=str(repo))
    c1_file = tmp_path / "c1.json"
    c2_file = tmp_path / "c2.json"
    c1_file.write_text(json.dumps(cand1.to_dict()), encoding="utf-8")
    c2_file.write_text(json.dumps(cand2.to_dict()), encoding="utf-8")

    rc_c1 = p3.main([
        "cas-advance", "--state", str(state_file), "--expected-tip", b0,
        "--candidate", str(c1_file), "--verdict", "PASS", "--git-repo", str(repo),
    ])
    assert rc_c1 == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ADVANCED"

    rc_c2 = p3.main([
        "cas-advance", "--state", str(state_file), "--expected-tip", b0,
        "--candidate", str(c2_file), "--verdict", "PASS", "--git-repo", str(repo),
    ])
    assert rc_c2 == 1
    assert json.loads(capsys.readouterr().out)["status"] == "STALE_BASE"

    # 3. rebase-recheck on stale c2 onto c1_sha
    rc_rb = p3.main([
        "rebase-recheck", "--candidate", str(c2_file), "--new-tip", c1_sha,
        "--out-dir", str(tmp_path / "cli-rb"), "--git-repo", str(repo),
    ])
    assert rc_rb == 0
    rb_out = json.loads(capsys.readouterr().out)
    assert rb_out["status"] == "REBASED_RECHECK"
    assert rb_out["stages"] == ["build", "oracle", "fold_check"]

    # 4. simulate CLI
    rc_sim = p3.main(["simulate", "--workers", "1,4", "--surface", "mi210_gpu"])
    assert rc_sim == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert set(sim_out["runs"].keys()) == {"W=1", "W=4"}


def test_end_to_end_cas_conflict_rebase_and_second_cas_advance_on_git(tmp_path: Path) -> None:
    ref = "ak/champion/llama-cpp-e2e"
    repo = tmp_path / "e2e-repo"
    b0 = _init_git_repo(repo, ref=ref)
    c1_sha = _commit_on_base(repo, b0, "src/llama-vocab.cpp", "v1-landed\n", "keep 1 vocab")
    c2_sha = _commit_on_base(repo, b0, "ggml/src/ggml-hip/b.cu", "b1-stale\n", "keep 2 kernel")

    store = p3.ChampionCasStore(tmp_path / "e2e_cas.json", git_repo=repo)
    store.init_state(b0, champion_ref=ref, target_tree=str(repo))

    cand1 = _make_candidate(1, base_tip=b0, commit=c1_sha)
    cand2 = _make_candidate(2, base_tip=b0, commit=c2_sha)

    # 1. Lane 1 wins CAS: b0 -> c1_sha
    r1 = store.advance_champion_cas(b0, cand1, _pass_verdict(), built_commit=c1_sha)
    assert r1.advanced is True and r1.epoch == 1

    # 2. Lane 2 hits STALE_BASE on b0
    r2_stale = store.advance_champion_cas(b0, cand2, _pass_verdict(), built_commit=c2_sha)
    assert r2_stale.advanced is False
    assert r2_stale.status == "STALE_BASE"
    assert r2_stale.actual_tip == c1_sha

    # 3. Stale lane rebases onto c1_sha without redraw -> oracle-only incremental chain
    rb = p3.rebase_and_recheck_stale_lane(
        cand2,
        r2_stale.actual_tip,
        out_dir=tmp_path / "e2e-rebase",
        git_repo=repo,
    )
    assert rb["status"] == "REBASED_RECHECK"
    assert rb["redraw_required"] is False
    assert rb["stages"] == ["build", "oracle", "fold_check"]

    # 4. Rebased candidate now advances CAS cleanly: c1_sha -> rebased_commit (epoch 2)
    rb_cand = rcs.CandidateRecord.from_dict(rb["rebased_candidate"])
    r2_landed = store.advance_champion_cas(
        c1_sha,
        rb_cand,
        _pass_verdict(),
        built_commit=rb_cand.candidate_commit,
    )
    assert r2_landed.advanced is True
    assert r2_landed.epoch == 2
    hist = subprocess.run(
        ["git", "-C", str(repo), "rev-list", "--first-parent", "--reverse", ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()
    assert hist == [b0, c1_sha, rb_cand.candidate_commit]


def test_rebase_and_exclusivity_fail_closed_edges(tmp_path: Path) -> None:
    b0 = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    b1 = "6666666666666666666666666666666666666666"
    cand = _make_candidate(20, base_tip=b0)

    # Exclusive stages refused by assert_non_exclusive_stage
    with pytest.raises(p3.TailSplitError, match="EXCLUSIVE"):
        p3.assert_non_exclusive_stage("timing")
    with pytest.raises(p3.TailSplitError, match="EXCLUSIVE"):
        p3.assert_non_exclusive_stage("cas")
    with pytest.raises(p3.TailSplitError, match="unknown stage"):
        p3.assert_non_exclusive_stage("invalid_stage")

    # acquire_quiet_timing_slot convenience helper works cleanly
    with p3.acquire_quiet_timing_slot(
        tmp_path / "slot-locks",
        surface="cpu_48t",
        candidate_id=cand.candidate_id,
        row_id="row-cpu48t-timing",
    ) as lease:
        assert lease.tokens == ("q2", "q3")
        assert lease.to_dict()["lock_mode"] == "exclusive_quiet_timing"

    # Rebase refuses publish_approved=True and non-stale new_tip == base_tip
    with pytest.raises(rcs.PublishApprovalRequiredError):
        p3.rebase_and_recheck_stale_lane(cand, b1, out_dir=tmp_path / "rb-pub", publish_approved=True)
    with pytest.raises(p3.RebaseError, match="NOT stale"):
        p3.rebase_and_recheck_stale_lane(cand, b0, out_dir=tmp_path / "rb-notstale")


def test_cpu_48t_surface_simulation_replay() -> None:
    sim = p3.simulate_tail_split_replay(workers_list=(1, 4, 7), surface="cpu_48t")
    assert sim["p0_inputs"]["stages"]["build"]["source"] == "estimate_table:family:ak-asm-h10-build"
    assert sim["p0_inputs"]["stages"]["oracle"]["source"] == "estimate_table:family:ak-rsreplay-gate-q38fn-cpu"
    assert sim["p0_inputs"]["stages"]["timing"]["source"] == "estimate_table:family:ak-q38fn-draftwin-c22-cpu"
    assert sim["runs"]["W=1"]["akpl_p3_tail_split"]["legacy_w1_parity_exact"] is True
    for wk in ("W=4", "W=7"):
        cmp = sim["runs"][wk]["comparison"]
        assert cmp["akpl_p3_worker_lane_lock_wait_share"] == 0.0
        assert cmp["akpl_p3_exclusive_slot_wait_share"] < cmp["monolithic_lock_wait_share"]
        assert cmp["speedup_vs_monolithic_x"] > 1.9
        assert cmp["zero_double_promotions"] is True


def test_rebase_rejects_v6r4b_bundled_duplicate_feature_commits(tmp_path: Path) -> None:
    b0 = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    b1 = "7777777777777777777777777777777777777777"
    rb_sha = "8888888888888888888888888888888888888888"
    c1_sha = "1111111111111111111111111111111111111111"
    c2_sha = "2222222222222222222222222222222222222222"
    cand = rcs.CandidateRecord(
        candidate_id="p3-multifeat-01",
        base_champion_commit=b0,
        candidate_commit=c2_sha,
        patch_sha256="a" * 64,
        target_surface="mi210_gpu",
        model="Qwen3.8-27B Q8_0",
        recipe={"serving_path": "27b-q8_0|mi210", "pairs": 5},
        features=(
            rcs.FeatureCommit(feature_id="F1", commit_sha=c1_sha, test_targets=("test-f1",)),
            rcs.FeatureCommit(feature_id="F2", commit_sha=c2_sha, test_targets=("test-f2",)),
        ),
    )
    res = p3.rebase_and_recheck_stale_lane(
        cand,
        b1,
        out_dir=tmp_path / "rb-bundled",
        rebase_fn=lambda c, nt: p3.RebaseAttempt(
            clean=True,
            rebased_commit=rb_sha,
            preserved_features=(
                rcs.FeatureCommit(feature_id="F1", commit_sha=rb_sha, test_targets=("test-f1",)),
                rcs.FeatureCommit(feature_id="F2", commit_sha=rb_sha, test_targets=("test-f2",)),
            ),
        ),
    )
    assert res["status"] == "REJECTED_DS41_C116"
    assert res["ds41_c116_passed"] is False
    assert "V6R-4b" in res["ds41_c116_reason"]
    assert res["emitted_chain"] is None

