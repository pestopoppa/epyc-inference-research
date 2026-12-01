#!/usr/bin/env python3
"""Unit tests for MEM-HARNESS-CANDIDATE-REPLAY (beam_candidate_replay.py).

Offline, zero-inference tests verifying:
1. Content-addressed harness identity (construction vs query fingerprints) and
   session-memory snapshot archive SHA-256 verification.
2. Verified unchanged-memory reuse from construction-equivalent ancestors and
   fail-closed ArchiveHashError on tampered, missing, or unverified archives.
3. Explicit disjoint BEAM partition validation and leakage rejection (split ID
   overlap, held-out search/smoke access, and cross-split content-hash collisions).
4. Deterministic smoke gate (role check, isolation, budget, determinism, truncation
   isolation, rejection before formal held-out evaluation).
5. Ratified P-MEMEVAL-1 abstention exclusion (discriminating_core_5 headline,
   separate abstention/instruction/preference/event_ordering columns, unjudged
   never coerced to 0.0, sensitivity bounds over all scheduled cases).
6. Visible post-hoc intersection filtering + full scheduled-case accounting +
   three-tier comparison (incumbent vs smoke-gated vs fully evaluated).
7. Cross-judge mixing refusal and banned self-judging enforcement.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

import beam_candidate_replay as bcr
import beam_memory_retrievers as bmr
import beam_scoring as bs


def _make_partition() -> bcr.BeamPartition:
    return bcr.BeamPartition(
        partition_id="test-beam-4conv-v1",
        dataset_split="100K",
        dataset_sha256="a" * 64,
        smoke_conversations=("1",),
        search_conversations=("1", "2"),
        held_out_conversations=("3", "4"),
    )


def _make_judge_pin(**over) -> bcr.M12JudgePin:
    kw = {
        "judge_model": "gemma-4-26B-A4B-it-ORIG-Q8_0",
        "reader_model": "qwen36_35b_a3b_mtp_q8_local",
        "judge_prompt_version": bs.JUDGE_PROMPT_VERSION,
        "judge_prompt_sha256": "b" * 64,
        "question_in_judge_prompt": True,
    }
    kw.update(over)
    return bcr.M12JudgePin(**kw)


def _make_harness(
    name: str,
    *,
    arm: str = "trace",
    top_k: int | None = 10,
    backend: str = bmr.TRACE_RETRIEVER,
    chunking: str | None = bmr.CHUNKING,
    ingest_roles: tuple[str, ...] = ("user", "assistant"),
    construction_config: dict | None = None,
    query_config: dict | None = None,
    parent_harness_id: str | None = None,
) -> bcr.HarnessIdentity:
    return bcr.build_harness_identity(
        harness_name=name,
        arm=arm,
        dataset_sha256="a" * 64,
        ingest_roles=ingest_roles,
        ingest_filter="all_flattened",
        chunking=chunking,
        backend=backend,
        construction_config=construction_config or {"source": bmr.TRACE_SOURCE},
        construction_code_hashes={"beam_memory_retrievers": "c" * 64},
        retrieval_top_k=top_k,
        query_config=query_config or {},
        reader_prompt_template_sha256="d" * 64,
        reader_model="qwen36_35b_a3b_mtp_q8_local",
        inference_params={"temperature": 0.0, "max_tokens": 2048},
        parent_harness_id=parent_harness_id,
    )


def _make_judged_payload(
    conv_ids: tuple[str, ...],
    *,
    score_by_ability: dict[str, float] | None = None,
    unjudged_qids: set[str] | None = None,
    judge_model: str = "gemma-4-26B-A4B-it-ORIG-Q8_0",
    judge_prompt_version: str = bs.JUDGE_PROMPT_VERSION,
    question_in_judge_prompt: bool = True,
    model_role: str = "qwen36_35b_a3b_mtp_q8_local",
) -> dict:
    scores = score_by_ability or {}
    unjudged_set = unjudged_qids or set()
    records = []
    unjudged = []
    for cid in conv_ids:
        for ab in bs.BEAM_ABILITIES:
            for q_idx in (0, 1):
                qid = f"beam_100K_{cid}_{ab}_{q_idx}"
                if qid in unjudged_set:
                    unjudged.append(
                        {
                            "question_id": qid,
                            "reason": "unparseable_verdict",
                            "detail": "judge output carries no JSON object",
                        }
                    )
                else:
                    verdict = scores.get(ab, 0.5)
                    records.append(
                        {
                            "question_id": qid,
                            "ability": ab,
                            "nugget_verdicts": [verdict],
                            "judge_prompt_version": judge_prompt_version,
                        }
                    )
    return {
        "schema": "epyc.beam_judged_run.v1",
        "run_id": "fixture-run",
        "model_role": model_role,
        "split": "100K",
        "judge_model": judge_model,
        "judge_prompt_version": judge_prompt_version,
        "question_in_judge_prompt": question_in_judge_prompt,
        "records": records,
        "unjudged": unjudged,
    }


def _all_qids(conv_ids: tuple[str, ...]) -> list[str]:
    return sorted(
        f"beam_100K_{cid}_{ab}_{q_idx}"
        for cid in conv_ids
        for ab in bs.BEAM_ABILITIES
        for q_idx in (0, 1)
    )


def _build_snapshots_for_convs(
    store: bcr.SessionMemoryArchiveStore,
    harness: bcr.HarnessIdentity,
    conv_ids: tuple[str, ...],
    *,
    ancestors: dict[str, bcr.SessionMemorySnapshot] | None = None,
    tokens_per_conv: int = 120,
    calls_per_conv: int = 2,
) -> dict[str, bcr.SessionMemorySnapshot]:
    snaps: dict[str, bcr.SessionMemorySnapshot] = {}
    for cid in conv_ids:
        src_sha = bcr.canonical_sha256({"cid": cid, "content": f"conv-{cid}"})
        snap, _ = store.build_or_reuse(
            harness=harness,
            conversation_id=cid,
            source_messages_sha256=src_sha,
            builder=lambda c=cid: (
                [f"User: conv {c} sprint March 29\n\nAssistant: noted {c}"],
                tokens_per_conv,
                calls_per_conv,
            ),
            ancestor_snapshot=(ancestors or {}).get(cid),
            allow_reuse=True,
        )
        snaps[cid] = snap
    return snaps


# ── 1. content-addressed harness & archive verification + reuse ──────────────


def test_harness_identity_separates_construction_and_query_fingerprints():
    h1 = _make_harness("trace-k10", top_k=10)
    h2 = _make_harness("trace-k6", top_k=6, parent_harness_id=h1.harness_id)
    h3 = _make_harness("trace-k10-altbuild", top_k=10, construction_config={"source": "v2"})

    assert h1.construction_fingerprint == h2.construction_fingerprint
    assert h1.query_fingerprint != h2.query_fingerprint
    assert h1.harness_id != h2.harness_id

    assert h1.construction_fingerprint != h3.construction_fingerprint
    assert h1.query_fingerprint == h3.query_fingerprint
    assert h1.harness_id != h3.harness_id


def test_session_memory_archive_reuse_and_tamper_rejection(tmp_path: Path):
    store = bcr.SessionMemoryArchiveStore(root_dir=tmp_path / "archives")
    h_anc = _make_harness("trace-k10", top_k=10)
    h_reuse = _make_harness("trace-k6", top_k=6, parent_harness_id=h_anc.harness_id)
    h_changed = _make_harness(
        "trace-v2-build", top_k=10, construction_config={"source": "changed"}
    )

    anc_snaps = _build_snapshots_for_convs(store, h_anc, ("1", "2"))
    assert all(s.reused_from_harness_id is None for s in anc_snaps.values())
    assert all(s.build_tokens == 120 and s.build_calls == 2 for s in anc_snaps.values())

    # Query-only variant reuses 2/2 verified archives with 0 incremental tokens/calls.
    reused_snaps = _build_snapshots_for_convs(
        store, h_reuse, ("1", "2"), ancestors=anc_snaps
    )
    summary = bcr.summarize_construction_and_reuse(reused_snaps, store=store)
    assert summary["unchanged_memory_reuse_rate"] == 1.0
    assert summary["reused_conversations"] == 2
    assert summary["rebuilt_conversations"] == 0
    assert summary["incremental_build_tokens"] == 0
    assert summary["cold_build_tokens"] == 240
    assert summary["saved_build_tokens"] == 240
    assert summary["incremental_build_calls"] == 0
    assert summary["saved_build_calls"] == 4
    assert summary["archive_hashes_all_verified"] is True

    # Construction-changed variant does NOT reuse and rebuilds cleanly.
    rebuilt_snaps = _build_snapshots_for_convs(
        store, h_changed, ("1", "2"), ancestors=anc_snaps
    )
    rebuilt_summary = bcr.summarize_construction_and_reuse(rebuilt_snaps, store=store)
    assert rebuilt_summary["unchanged_memory_reuse_rate"] == 0.0
    assert rebuilt_summary["rebuilt_conversations"] == 2
    assert rebuilt_summary["incremental_build_tokens"] == 240

    # Tampering with an on-disk archive fails closed with ArchiveHashError.
    tamper_path = Path(anc_snaps["1"].archive_path)
    tamper_path.write_bytes(tamper_path.read_bytes() + b" ")
    with pytest.raises(bcr.ArchiveHashError, match="tampered/corrupt"):
        store.verify_snapshot(anc_snaps["1"])
    with pytest.raises(bcr.ArchiveHashError, match="tampered/corrupt"):
        store.build_or_reuse(
            harness=h_reuse,
            conversation_id="1",
            source_messages_sha256=anc_snaps["1"].source_messages_sha256,
            builder=lambda: (["x"], 0, 0),
            ancestor_snapshot=anc_snaps["1"],
            allow_reuse=True,
        )


def test_select_reusable_ancestor_skips_infra_error_and_rejects_corrupt(tmp_path: Path):
    store = bcr.SessionMemoryArchiveStore(root_dir=tmp_path / "archives")
    h1 = _make_harness("trace-k10", top_k=10)
    h2 = _make_harness("trace-k6", top_k=6)
    src_sha = bcr.canonical_sha256({"cid": "1", "content": "c1"})
    good, _ = store.build_or_reuse(
        harness=h1,
        conversation_id="1",
        source_messages_sha256=src_sha,
        builder=lambda: (["chunk-a"], 10, 1),
    )
    broken_infra = dataclasses.replace(good, infra_error="timeout")
    chosen = bcr.select_reusable_ancestor(
        harness=h2,
        conversation_id="1",
        source_messages_sha256=src_sha,
        ancestor_snapshots=[good, broken_infra],
        store=store,
    )
    assert chosen == good

    bad_hash = dataclasses.replace(good, archive_sha256="f" * 64)
    with pytest.raises(bcr.ArchiveHashError):
        bcr.select_reusable_ancestor(
            harness=h2,
            conversation_id="1",
            source_messages_sha256=src_sha,
            ancestor_snapshots=[bad_hash],
            store=store,
        )


# ── 2. explicit disjoint partition & leakage checks ──────────────────────────


def test_partition_rejects_overlap_and_smoke_leakage():
    with pytest.raises(bcr.LeakageError, match="overlap"):
        bcr.BeamPartition(
            partition_id="bad-overlap",
            dataset_split="100K",
            dataset_sha256="a" * 64,
            smoke_conversations=("1",),
            search_conversations=("1", "2"),
            held_out_conversations=("2", "3"),
        )
    with pytest.raises(bcr.LeakageError, match="subset of search"):
        bcr.BeamPartition(
            partition_id="bad-smoke",
            dataset_split="100K",
            dataset_sha256="a" * 64,
            smoke_conversations=("3",),
            search_conversations=("1", "2"),
            held_out_conversations=("3", "4"),
        )


def test_leakage_checker_catches_id_question_and_content_hash_leaks():
    part = _make_partition()
    # Held-out conversation accessed in search.
    with pytest.raises(bcr.LeakageError, match="search_convs"):
        bcr.check_partition_leakage(part, search_accessed_conversations=["1", "3"])

    # Held-out question accessed in search.
    with pytest.raises(bcr.LeakageError, match="search_qids"):
        bcr.check_partition_leakage(
            part, search_accessed_questions=["beam_100K_4_multi_session_reasoning_0"]
        )

    # Renamed conversation across splits carrying identical transcript content hash!
    dup_hash = "e" * 64
    with pytest.raises(bcr.LeakageError, match="content_collisions=1"):
        bcr.check_partition_leakage(
            part,
            conversation_content_hashes={"1": dup_hash, "2": "2" * 64, "3": dup_hash, "4": "4" * 64},
        )

    # Non-strict mode returns structured rejection report without raising.
    rep = bcr.check_partition_leakage(
        part,
        conversation_content_hashes={"1": dup_hash, "3": dup_hash},
        search_accessed_conversations=["3"],
        strict=False,
    )
    assert rep["passed"] is False
    assert rep["leaked_search_conversations"] == ["3"]
    assert len(rep["cross_split_content_hash_collisions"]) == 1


# ── 3. smoke gate (construction + retrieval) ─────────────────────────────────


def test_smoke_gate_passes_clean_and_rejects_defects():
    part = _make_partition()
    store = bcr.SessionMemoryArchiveStore()
    chunks = {
        "1": [
            "User: my sprint ends March 29\n\nAssistant: noted sprint deadline",
            "User: budget tracker uses Flask\n\nAssistant: Flask works well",
        ],
        "2": ["User: unrelated conv 2\n\nAssistant: ok"],
    }
    src_hashes = {cid: bcr.canonical_sha256(ch) for cid, ch in chunks.items()}
    smoke_qs = [
        {"id": "beam_100K_1_information_extraction_0", "conversation_id": "1", "question": "When does sprint end?"},
        {"id": "beam_100K_1_knowledge_update_0", "conversation_id": "1", "question": "Which framework does budget tracker use?"},
    ]

    h_ok = _make_harness("rag-smoke-ok", arm="rag", backend=bmr.BM25_RETRIEVER, top_k=2)
    res_ok, snaps_ok = bcr.run_smoke_gate(
        harness=h_ok,
        partition=part,
        chunks_by_conversation=chunks,
        ingest_roles_by_conversation={"1": ["user", "assistant"]},
        source_hashes_by_conversation=src_hashes,
        smoke_questions=smoke_qs,
        store=store,
        memory_builder=lambda _c, ch: (list(ch), 0, 0),
        retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
        retrieval_top_k=2,
    )
    assert res_ok.passed is True
    assert res_ok.disposition == "SMOKE_PASS"
    assert res_ok.cross_conversation_leaks == 0
    assert res_ok.budget_violations == 0
    assert res_ok.nondeterministic_queries == 0
    assert "1" in snaps_ok

    # Truncated smoke uses a distinct effective source hash so it never collides with full.
    res_trunc, snaps_trunc = bcr.run_smoke_gate(
        harness=h_ok,
        partition=part,
        chunks_by_conversation=chunks,
        ingest_roles_by_conversation={"1": ["user", "assistant"]},
        source_hashes_by_conversation=src_hashes,
        smoke_questions=smoke_qs,
        store=store,
        memory_builder=lambda _c, ch: (list(ch), 0, 0),
        retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
        retrieval_top_k=2,
        max_chunks_per_conversation=1,
        min_nonempty_retrieval_rate=0.5,
    )
    assert snaps_trunc["1"].source_messages_sha256 != snaps_ok["1"].source_messages_sha256
    assert snaps_trunc["1"].archive_sha256 != snaps_ok["1"].archive_sha256

    # User-only ingest defect fails smoke gate cleanly.
    res_roles, _ = bcr.run_smoke_gate(
        harness=h_ok,
        partition=part,
        chunks_by_conversation=chunks,
        ingest_roles_by_conversation={"1": ["user"]},
        source_hashes_by_conversation=src_hashes,
        smoke_questions=smoke_qs,
        store=store,
        memory_builder=lambda _c, ch: (list(ch), 0, 0),
        retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
        retrieval_top_k=2,
    )
    assert res_roles.passed is False
    assert res_roles.disposition == "REJECTED_AT_SMOKE_GATE"
    assert any("missing required ingest roles" in r for r in res_roles.failure_reasons)

    # Cross-conversation leak & budget overflow fail smoke gate.
    def leaky_retriever(_q, *, conversation_id, top_k):
        return ["FOREIGN CHUNK FROM CONV 2", chunks["1"][0], chunks["1"][1]]

    res_leak, _ = bcr.run_smoke_gate(
        harness=h_ok,
        partition=part,
        chunks_by_conversation=chunks,
        ingest_roles_by_conversation={"1": ["user", "assistant"]},
        source_hashes_by_conversation=src_hashes,
        smoke_questions=smoke_qs,
        store=store,
        memory_builder=lambda _c, ch: (list(ch), 0, 0),
        retriever_factory=lambda _u: leaky_retriever,
        retrieval_top_k=2,
    )
    assert res_leak.passed is False
    assert res_leak.cross_conversation_leaks == 2
    assert res_leak.budget_violations == 2

    # Smoke gate refuses held-out questions with LeakageError.
    with pytest.raises(bcr.LeakageError, match="held-out conversation"):
        bcr.run_smoke_gate(
            harness=h_ok,
            partition=part,
            chunks_by_conversation=chunks,
            ingest_roles_by_conversation={"1": ["user", "assistant"]},
            source_hashes_by_conversation=src_hashes,
            smoke_questions=[{"id": "beam_100K_3_abstention_0", "conversation_id": "3", "question": "x"}],
            store=store,
            memory_builder=lambda _c, ch: (list(ch), 0, 0),
            retriever_factory=lambda u: bmr.BM25PairChunkRetriever(u),
            retrieval_top_k=2,
        )


# ── 4. ratified abstention handling & unjudged non-coercion ──────────────────


def test_ratified_fold_excludes_abstention_and_bounds_unjudged():
    qids = _all_qids(("3", "4"))
    # Give abstention 1.0 and discriminating core5 0.5; macro10 > core5, headline == 0.5.
    scores = {ab: 0.5 for ab in bs.BEAM_ABILITIES}
    scores["abstention"] = 1.0
    scores["instruction_following"] = 1.0
    scores["preference_following"] = 1.0
    unjudged_q = "beam_100K_3_event_ordering_0"
    payload = _make_judged_payload(("3", "4"), score_by_ability=scores, unjudged_qids={unjudged_q})

    folded = bcr.fold_beam_ratified(
        payload["records"],
        scheduled_question_ids=qids,
        unjudged=payload["unjudged"],
    )
    assert folded["abstention_excluded_from_headline"] is True
    assert folded["unjudged_coerced_to_zero"] is False
    assert folded["headline_basis"] == "discriminating_core_5"
    assert folded["headline"] == 0.5
    assert folded["separate_abilities"]["abstention"]["score"] == 1.0
    assert folded["folds"]["beam_macro_10_secondary"]["score"] > folded["headline"]

    # event_ordering has 3/4 judged at 0.5 => judged mean 0.5, bounds [1.5/4=0.375, 2.5/4=0.625].
    eo = folded["separate_abilities"]["event_ordering"]
    assert eo["scheduled_questions"] == 4
    assert eo["judged_questions"] == 3
    assert eo["unjudged_questions"] == 1
    assert eo["complete"] is False
    assert eo["score"] == 0.5
    assert eo["lower_bound_all_scheduled"] == 0.375
    assert eo["upper_bound_all_scheduled"] == 0.625

    # Including abstention in headline raises AbstentionPolicyError.
    with pytest.raises(bcr.AbstentionPolicyError):
        bcr.fold_beam_ratified(
            payload["records"],
            scheduled_question_ids=qids,
            headline_basis="bad",
            custom_headline_abilities=("abstention", "summarization"),
        )


# ── 5. full 3-tier comparison, post-hoc intersection, judge & hash guards ────


def test_compare_candidates_incumbent_smoke_gated_and_fully_evaluated(tmp_path: Path):
    part = _make_partition()
    judge_pin = _make_judge_pin()
    store = bcr.SessionMemoryArchiveStore(root_dir=tmp_path / "store")
    heldout_convs = part.held_out_conversations
    heldout_qids = _all_qids(heldout_convs)

    h_inc = _make_harness("incumbent-rag", arm="rag", backend=bmr.BM25_RETRIEVER, top_k=10)
    h_cand_parent = _make_harness("cand-trace-k10", arm="trace", backend=bmr.TRACE_RETRIEVER, top_k=10)
    h_cand_eval = _make_harness(
        "cand-trace-k6-reuse",
        arm="trace",
        backend=bmr.TRACE_RETRIEVER,
        top_k=6,
        parent_harness_id=h_cand_parent.harness_id,
    )
    h_smoke_rej = _make_harness(
        "cand-smoke-gated", arm="rag", ingest_roles=("user",), backend=bmr.BM25_RETRIEVER
    )

    snaps_inc = _build_snapshots_for_convs(store, h_inc, heldout_convs, tokens_per_conv=0, calls_per_conv=0)
    snaps_parent = _build_snapshots_for_convs(store, h_cand_parent, heldout_convs, tokens_per_conv=500, calls_per_conv=5)
    snaps_eval = _build_snapshots_for_convs(store, h_cand_eval, heldout_convs, ancestors=snaps_parent)
    snaps_smoke = _build_snapshots_for_convs(store, h_smoke_rej, part.smoke_conversations, tokens_per_conv=50, calls_per_conv=1)

    smoke_fail = bcr.SmokeGateResult(
        harness_id=h_smoke_rej.harness_id,
        harness_name=h_smoke_rej.harness_name,
        passed=False,
        disposition="REJECTED_AT_SMOKE_GATE",
        failure_reasons=("conversation 1: missing required ingest roles ['assistant']",),
        smoke_conversations=part.smoke_conversations,
        smoke_questions_tested=2,
        infra_errors=0,
        cross_conversation_leaks=0,
        budget_violations=0,
        nondeterministic_queries=0,
        nonempty_retrieval_rate=1.0,
        query_wall_ms=1.2,
        mean_prompt_chars=1000.0,
        approx_mean_query_tokens=250.0,
        construction_summary=bcr.summarize_construction_and_reuse(snaps_smoke, store=store),
        smoke_sha256="1" * 64,
    )

    inc_scores = {ab: 0.5 for ab in bs.BEAM_ABILITIES}
    inc_scores["abstention"] = 1.0  # high abstention should NOT boost incumbent headline
    cand_scores = {ab: 0.5 for ab in bs.BEAM_ABILITIES}
    cand_scores["information_extraction"] = 1.0
    cand_scores["temporal_reasoning"] = 1.0
    cand_scores["abstention"] = 0.5  # lower abstention reported separately

    # Inject one unjudged question in incumbent and a different one in candidate.
    unjudged_inc = {"beam_100K_3_event_ordering_0"}
    unjudged_cand = {"beam_100K_4_summarization_1"}

    inc_payload = _make_judged_payload(heldout_convs, score_by_ability=inc_scores, unjudged_qids=unjudged_inc)
    cand_payload = _make_judged_payload(heldout_convs, score_by_ability=cand_scores, unjudged_qids=unjudged_cand)

    inc_pstats = {
        q: {"prompt_chars": 4000, "prompt_tokens": 1000, "completion_tokens": 100, "finish_reason": "stop"}
        for q in heldout_qids
    }
    cand_pstats = {
        q: {"prompt_chars": 2400, "prompt_tokens": 600, "completion_tokens": 90, "finish_reason": "stop"}
        for q in heldout_qids
    }

    inc_art = bcr.CandidateReplayArtifact(
        candidate_id="incumbent",
        stage="incumbent",
        harness=h_inc,
        snapshots=snaps_inc,
        judged_payload=inc_payload,
        prompt_stats_by_qid=inc_pstats,
        search_accessed_conversations=part.search_conversations,
        smoke_accessed_conversations=part.smoke_conversations,
    )
    smoke_art = bcr.CandidateReplayArtifact(
        candidate_id="smoke-gated",
        stage="smoke_gated",
        harness=h_smoke_rej,
        snapshots=snaps_smoke,
        smoke_result=smoke_fail,
        search_accessed_conversations=part.smoke_conversations,
        smoke_accessed_conversations=part.smoke_conversations,
    )
    eval_art = bcr.CandidateReplayArtifact(
        candidate_id="cand-evaluated",
        stage="fully_evaluated",
        harness=h_cand_eval,
        snapshots=snaps_eval,
        judged_payload=cand_payload,
        prompt_stats_by_qid=cand_pstats,
        search_accessed_conversations=part.search_conversations,
        smoke_accessed_conversations=part.smoke_conversations,
    )

    rep = bcr.compare_candidates(
        incumbent=inc_art,
        candidates=[smoke_art, eval_art],
        partition=part,
        split_name="held_out_locked",
        judge_pin=judge_pin,
        scheduled_question_ids=heldout_qids,
        archive_store=store,
        strict_reject=True,
    )

    # Scheduled count = 40; 2 distinct unjudged questions filtered visibly -> 38 common.
    inter = rep["post_hoc_intersection"]
    assert inter["scheduled_count"] == 40
    assert inter["common_count"] == 38
    assert inter["filtered_out_count"] == 2
    assert {c["question_id"] for c in inter["filtered_out_cases"]} == (unjudged_inc | unjudged_cand)

    # Smoke-gated candidate has no formal held-out score and records smoke rejection.
    assert rep["candidates"]["smoke-gated"]["status"] == "REJECTED_AT_SMOKE_GATE"
    assert rep["candidates"]["smoke-gated"]["scheduled_all_score"] is None

    # Evaluated candidate improves discriminating_core_5 (+0.20), reuses 100% memory,
    # reduces query prompt chars by 40% (ratio 0.6), and surfaces abstention delta (-0.5) separately.
    delta = rep["paired_vs_incumbent"]["cand-evaluated"]
    assert delta["headline_delta"] == pytest.approx(0.2, abs=1e-6)
    assert delta["separate_ability_deltas"]["abstention"] == pytest.approx(-0.5, abs=1e-6)
    assert delta["unchanged_memory_reuse_rate"] == 1.0
    assert delta["prompt_chars_ratio_vs_incumbent"] == pytest.approx(0.6, abs=1e-6)
    assert rep["candidates"]["cand-evaluated"]["scheduled_all_score"]["query_tokens"]["token_accounting_basis"] == "exact_server_prompt_tokens"

    # Cross-judge mixing fails closed.
    bad_judge_art = dataclasses.replace(
        eval_art,
        candidate_id="bad-judge",
        judged_payload={**cand_payload, "judge_model": "different-judge"},
    )
    with pytest.raises(bcr.JudgeMismatchError, match="cross-judge mixing refused"):
        bcr.compare_candidates(
            incumbent=inc_art,
            candidates=[bad_judge_art],
            partition=part,
            split_name="held_out_locked",
            judge_pin=judge_pin,
            scheduled_question_ids=heldout_qids,
            archive_store=store,
        )

    # Self-judging fails closed.
    with pytest.raises(bcr.JudgeMismatchError, match="self-judging is banned"):
        _make_judge_pin(judge_model="qwen36_35b_a3b_mtp_q8_local.gguf")

    # Failed smoke candidate cannot masquerade as fully_evaluated.
    sneaky_art = dataclasses.replace(eval_art, candidate_id="sneaky", smoke_result=smoke_fail)
    with pytest.raises(bcr.ReplayError, match="failing smoke gate"):
        bcr.compare_candidates(
            incumbent=inc_art,
            candidates=[sneaky_art],
            partition=part,
            split_name="held_out_locked",
            judge_pin=judge_pin,
            scheduled_question_ids=heldout_qids,
            archive_store=store,
        )

    # Non-strict mode records rejected unverified archive and leaked candidate explicitly.
    leaked_art = dataclasses.replace(
        eval_art, candidate_id="leaked-cand", search_accessed_conversations=("1", "3")
    )
    bad_hash_art = dataclasses.replace(
        eval_art,
        candidate_id="bad-hash-cand",
        expected_archive_hashes={"3": "0" * 64},
    )
    rep_ns = bcr.compare_candidates(
        incumbent=inc_art,
        candidates=[leaked_art, bad_hash_art],
        partition=part,
        split_name="held_out_locked",
        judge_pin=judge_pin,
        scheduled_question_ids=heldout_qids,
        archive_store=store,
        strict_reject=False,
    )
    reasons = {r["candidate_id"]: r["reason"] for r in rep_ns["rejected_candidates"]}
    assert reasons == {
        "leaked-cand": "REJECTED_LEAKED_CASE",
        "bad-hash-cand": "REJECTED_UNVERIFIED_ARCHIVE_HASH",
    }


def test_dataset_pin_verifies_and_rejects_mismatch(tmp_path: Path):
    f = tmp_path / "100K-00000-of-00001.parquet"
    f.write_bytes(b"real-parquet-fixture-bytes")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    pin = bcr.M12DatasetPin(split="100K", path=str(f), expected_sha256=sha)
    out = pin.verify()
    assert out["verified"] is True and out["sha256"] == sha

    bad_pin = bcr.M12DatasetPin(split="100K", path=str(f), expected_sha256="0" * 64)
    with pytest.raises(bcr.ArchiveHashError, match="dataset digest mismatch"):
        bad_pin.verify()


def test_extract_conversation_id_handles_underscored_abilities_and_cids():
    assert bcr.extract_conversation_id("beam_100K_12_multi_session_reasoning_1") == "12"
    assert bcr.extract_conversation_id("beam_100K_conv_alpha_event_ordering_0") == "conv_alpha"
    with pytest.raises(bcr.ReplayError):
        bcr.extract_conversation_id("not_a_beam_id")


def test_canonical_json_rejects_nonfinite_floats():
    with pytest.raises(bcr.ReplayError, match="non-finite"):
        bcr.canonical_json({"x": float("nan")})
    assert bcr.canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_query_token_accounting_distinguishes_exact_vs_char_estimate():
    stats = {
        "q1": {"prompt_chars": 400, "prompt_tokens": None, "completion_tokens": 50, "finish_reason": "stop"},
        "q2": {"prompt_chars": 800, "prompt_tokens": None, "completion_tokens": 70, "finish_reason": "length"},
    }
    res = bcr.summarize_query_tokens(stats, ["q1", "q2"])
    assert res["token_accounting_basis"] == "char_estimate_prompt_tokens_null"
    assert res["prompt_tokens_exact_total"] is None
    assert res["prompt_chars_mean"] == 600.0
    assert res["approx_query_tokens_chars_div_4_mean"] == 150.0
    assert res["completion_tokens_mean"] == 60.0
    assert res["truncated_rows"] == 1


def test_empty_or_missing_conversation_snapshots_fail_closed():
    store = bcr.SessionMemoryArchiveStore()
    with pytest.raises(bcr.ArchiveHashError, match="no session-memory snapshots"):
        bcr.summarize_construction_and_reuse({}, store=store)

    h = _make_harness("trace-k10")
    snaps = _build_snapshots_for_convs(store, h, ("1", "2", "3", "4"), tokens_per_conv=50, calls_per_conv=1)
    scoped = bcr.summarize_construction_and_reuse(
        snaps, store=store, required_conversations=("3", "4")
    )
    assert scoped["conversations_total"] == 2
    assert scoped["cold_build_tokens"] == 100
    assert scoped["cold_build_calls"] == 2
    with pytest.raises(bcr.ArchiveHashError, match="missing verified session-memory snapshots"):
        bcr.summarize_construction_and_reuse(
            {"1": snaps["1"]}, store=store, required_conversations=("1", "2")
        )


def test_nondeterministic_retriever_fails_smoke_gate():
    part = _make_partition()
    store = bcr.SessionMemoryArchiveStore()
    chunks = {"1": ["User: alpha\n\nAssistant: beta", "User: gamma\n\nAssistant: delta"]}
    src_hashes = {"1": bcr.canonical_sha256(chunks["1"])}
    smoke_qs = [{"id": "beam_100K_1_information_extraction_0", "conversation_id": "1", "question": "alpha"}]
    calls = {"n": 0}

    def flaky(_q, *, conversation_id, top_k):
        calls["n"] += 1
        return [chunks["1"][0]] if calls["n"] % 2 == 1 else [chunks["1"][1]]

    h = _make_harness("flaky-rag", arm="rag", backend=bmr.BM25_RETRIEVER, top_k=1)
    res, _ = bcr.run_smoke_gate(
        harness=h,
        partition=part,
        chunks_by_conversation=chunks,
        ingest_roles_by_conversation={"1": ["user", "assistant"]},
        source_hashes_by_conversation=src_hashes,
        smoke_questions=smoke_qs,
        store=store,
        memory_builder=lambda _c, ch: (list(ch), 0, 0),
        retriever_factory=lambda _u: flaky,
        retrieval_top_k=1,
    )
    assert res.passed is False
    assert res.nondeterministic_queries == 1


def test_compare_candidates_rejects_cross_split_scheduled_qids_and_preserves_unexecuted_reuse():
    part = _make_partition()
    judge_pin = _make_judge_pin()
    store = bcr.SessionMemoryArchiveStore()
    heldout_convs = part.held_out_conversations
    heldout_qids = _all_qids(heldout_convs)

    h_inc = _make_harness("incumbent", arm="trace", top_k=10)
    h_reuse = _make_harness("reuse-unexec", arm="trace", top_k=6, parent_harness_id=h_inc.harness_id)
    snaps_inc = _build_snapshots_for_convs(store, h_inc, heldout_convs, tokens_per_conv=200, calls_per_conv=2)
    snaps_reuse = _build_snapshots_for_convs(store, h_reuse, heldout_convs, ancestors=snaps_inc)

    inc_art = bcr.CandidateReplayArtifact(
        candidate_id="incumbent",
        stage="incumbent",
        harness=h_inc,
        snapshots=snaps_inc,
        judged_payload=_make_judged_payload(heldout_convs),
        prompt_stats_by_qid={q: {"prompt_chars": 2000} for q in heldout_qids},
        search_accessed_conversations=part.search_conversations,
        smoke_accessed_conversations=part.smoke_conversations,
    )
    reuse_unexec = bcr.CandidateReplayArtifact(
        candidate_id="reuse-unexecuted",
        stage="fully_evaluated",
        harness=h_reuse,
        snapshots=snaps_reuse,
        judged_payload=None,
        prompt_stats_by_qid={q: {"prompt_chars": 1200} for q in heldout_qids},
        search_accessed_conversations=part.search_conversations,
        smoke_accessed_conversations=part.smoke_conversations,
    )

    # Cross-split scheduled_question_ids raises LeakageError.
    with pytest.raises(bcr.LeakageError, match="outside split"):
        bcr.compare_candidates(
            incumbent=inc_art,
            candidates=[reuse_unexec],
            partition=part,
            split_name="held_out_locked",
            judge_pin=judge_pin,
            scheduled_question_ids=heldout_qids + ["beam_100K_1_abstention_0"],
            archive_store=store,
        )

    rep = bcr.compare_candidates(
        incumbent=inc_art,
        candidates=[reuse_unexec],
        partition=part,
        split_name="held_out_locked",
        judge_pin=judge_pin,
        scheduled_question_ids=heldout_qids,
        archive_store=store,
    )
    # Round-trip JSON serializability check.
    roundtripped = json.loads(json.dumps(rep))
    assert roundtripped["candidates"]["reuse-unexecuted"]["status"] == "UNEXECUTED_INFERENCE_GATED"
    assert roundtripped["candidates"]["reuse-unexecuted"]["scheduled_all_score"] is None
    assert roundtripped["paired_vs_incumbent"]["reuse-unexecuted"]["unchanged_memory_reuse_rate"] == 1.0
    assert roundtripped["paired_vs_incumbent"]["reuse-unexecuted"]["prompt_chars_ratio_vs_incumbent"] == pytest.approx(0.6)
    assert roundtripped["post_hoc_intersection"]["compared_evaluated_candidates"] == ["incumbent"]


def test_event_ordering_tau_norm_preserved_and_reported_separately():
    qids = _all_qids(("3",))
    payload = _make_judged_payload(("3",), score_by_ability={ab: 0.5 for ab in bs.BEAM_ABILITIES})
    for rec in payload["records"]:
        if rec["ability"] == "event_ordering":
            rec["tau_norm"] = 0.8
    folded = bcr.fold_beam_ratified(payload["records"], scheduled_question_ids=qids)
    assert folded["event_ordering_basis"] == "tau_norm"
    assert folded["separate_abilities"]["event_ordering"]["score"] == pytest.approx(0.8)
    assert folded["headline"] == pytest.approx(0.5)

