#!/usr/bin/env python3
"""Unit tests for MEM-RAW-EPISODE-ARM (CPU parser & incidence-postings retrieval)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import beam_candidate_replay as bcr  # noqa: E402
import beam_memory_retrievers as bmr  # noqa: E402
import beam_scoring as bs  # noqa: E402
import mem_raw_episode_arm as mra  # noqa: E402


# ── synthetic multi-session BEAM-shaped conversation fixture ─────────────────


def _build_synthetic_conversation(conv_id: str = "101") -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Build a deterministic 3-session conversation covering updates, aliases, and temporal events."""
    chat = [
        [
            {
                "id": 0,
                "role": "user",
                "time_anchor": "March-15-2024",
                "content": (
                    "I am starting a new budget tracker using Flask 2.3.1 and SQLite 3.39. "
                    "My final deployment deadline is March 15, 2024 and sprint 1 ends on March 29."
                ),
            },
            {
                "id": 1,
                "role": "assistant",
                "time_anchor": None,
                "content": (
                    "Great plan. Set up Flask routes and your database schema first.\n"
                    "```python\nclass BudgetDatabase:\n    pass\n```"
                ),
            },
            {
                "id": 2,
                "role": "user",
                "time_anchor": None,
                "content": (
                    "For the db layer I defined APICallTracker with an initial dashboard latency of 640ms "
                    "and an initial daily call quota of 500 calls per day."
                ),
            },
            {
                "id": 3,
                "role": "assistant",
                "time_anchor": None,
                "content": "Tracking 640ms latency and 500 calls per day is a good baseline.",
            },
            {
                "id": 4,
                "role": "user",
                "time_anchor": None,
                "content": "Let us add filler notes about gardening herbs, oregano, basil, and watering schedules.",
            },
            {
                "id": 5,
                "role": "assistant",
                "time_anchor": None,
                "content": "Basil prefers sunny windowsills and moderate soil moisture.",
            },
        ],
        [
            {
                "id": 6,
                "role": "user",
                "time_anchor": "April-05-2024",
                "content": (
                    "Quick update on the UI wireframe: I finished the Figma v107.4 layout on April 5, 2024 "
                    "and optimized the dashboard latency down to 250ms."
                ),
            },
            {
                "id": 7,
                "role": "assistant",
                "time_anchor": None,
                "content": "Nice improvement bringing the dashboard latency down to 250ms.",
            },
            {
                "id": 8,
                "role": "user",
                "time_anchor": None,
                "content": "I have never integrated Flask-Login into this application before.",
            },
            {
                "id": 9,
                "role": "assistant",
                "time_anchor": None,
                "content": "Understood, we can add Flask-Login later when ready.",
            },
        ],
        [
            {
                "id": 10,
                "role": "user",
                "time_anchor": "April-25-2024",
                "content": (
                    "Before launch I added Flask-Login v0.6.2 for user authentication and raised the "
                    "daily call quota to 1,200 calls per day."
                ),
            },
            {
                "id": 11,
                "role": "assistant",
                "time_anchor": None,
                "content": "Your auth integration with Flask-Login and 1,200 calls per day quota are noted.",
            },
            {
                "id": 12,
                "role": "user",
                "time_anchor": None,
                "content": "Recent unrelated wrap-up chat about weekend hiking trails and boots.",
            },
            {
                "id": 13,
                "role": "assistant",
                "time_anchor": None,
                "content": "Enjoy your hike and break in the boots beforehand.",
            },
        ],
    ]

    probing: dict[str, list[dict[str, Any]]] = {
        "abstention": [
            {
                "question": "What color did I paint my bicycle frame?",
                "rubric": ["Based on the provided chat, there is no information"],
                "difficulty": "medium",
            }
        ],
        "contradiction_resolution": [
            {
                "question": "Have I integrated Flask-Login for user auth in this project?",
                "source_chat_ids": {"first_statement": [8], "second_statement": [10]},
                "rubric": ["contradictory information"],
                "difficulty": "clear",
            }
        ],
        "event_ordering": [
            {
                "question": "Can you list the order in which I set up Flask, finished the UI wireframe, and added Flask-Login?",
                "source_chat_ids": [0, 6, 10],
                "rubric": ["Flask setup", "UI wireframe", "Flask-Login"],
                "difficulty": "medium",
            }
        ],
        "information_extraction": [
            {
                "question": "When does my first sprint end?",
                "source_chat_ids": [0],
                "rubric": ["March 29"],
                "difficulty": "easy",
            }
        ],
        "instruction_following": [
            {
                "question": "Show me how my database APICallTracker class works.",
                "source_chat_ids": [2],
                "rubric": ["APICallTracker"],
                "difficulty": "medium",
            }
        ],
        "knowledge_update": [
            {
                "question": "What is the current dashboard latency?",
                "source_chat_ids": {"original_info": [2], "updated_info": [6]},
                "rubric": ["250ms"],
                "difficulty": "medium",
            }
        ],
        "multi_session_reasoning": [
            {
                "question": "How did my daily call quota change across sessions?",
                "source_chat_ids": [2, 10],
                "rubric": ["500 to 1,200"],
                "difficulty": "medium",
            }
        ],
        "preference_following": [
            {
                "question": "Which Flask authentication library did I choose?",
                "source_chat_ids": [10],
                "rubric": ["Flask-Login"],
                "difficulty": "easy",
            }
        ],
        "summarization": [
            {
                "question": "Summarize my budget tracker project progress from March 15, 2024 to April 25, 2024.",
                "source_chat_ids": [0, 6, 10],
                "rubric": ["Flask", "Figma", "Flask-Login"],
                "difficulty": "hard",
            }
        ],
        "temporal_reasoning": [
            {
                "question": "How many days passed between my final deployment deadline on March 15, 2024 and finishing the UI wireframe on April 5, 2024?",
                "source_chat_ids": {"first_event": [0], "second_event": [6]},
                "rubric": ["21 days"],
                "difficulty": "easy",
            }
        ],
    }
    assert set(probing.keys()) == set(bs.BEAM_ABILITIES)
    return chat, probing


# ── tests: raw episode segmentation & gold evidence ──────────────────────────


def test_raw_episodes_byte_identical_to_pair_chunks() -> None:
    chat, probing = _build_synthetic_conversation("101")
    flat = [m for sess in chat for m in sess]
    ref_chunks = bmr.pair_chunks(flat)

    episodes, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    assert len(episodes) == len(ref_chunks) == 7
    for idx, ep in enumerate(episodes):
        assert ep.text == ref_chunks[idx]
        assert ep.episode_id == f"beam:101:s{ep.session_index}:ep{idx:04d}"
        assert ep.token_count == mra.estimate_tokens(ep.text)
        for turn in ep.turns:
            rendered = ep.text[turn.rendered_start : turn.rendered_end]
            assert turn.content in rendered
            assert msg_to_ep[turn.message_id].episode_id == ep.episode_id
            assert msg_to_role[turn.message_id] == turn.role

    # Session time anchors inherit cleanly into non-anchored follow-up turns.
    assert episodes[0].time_anchor == "March-15-2024"
    assert episodes[1].time_anchor == "March-15-2024"
    assert episodes[3].time_anchor == "April-05-2024"
    assert episodes[5].time_anchor == "April-25-2024"

    # Gold evidence maps all abilities cleanly and excludes abstention from evaluable set.
    golds = mra.extract_gold_evidence_for_conversation(
        split="100K",
        conversation_id="101",
        probing_raw=probing,
        msg_id_to_episode=msg_to_ep,
        msg_id_to_role=msg_to_role,
    )
    assert len(golds) == 10
    by_ab = {g.ability: g for g in golds}
    assert by_ab["abstention"].is_abstention is True
    assert by_ab["abstention"].is_evaluable is False
    assert by_ab["knowledge_update"].structured_groups == {
        "original_info": (episodes[1].episode_id,),
        "updated_info": (episodes[3].episode_id,),
    }
    assert by_ab["event_ordering"].structured_groups == {
        "stage_0": (episodes[0].episode_id,),
        "stage_1": (episodes[3].episode_id,),
        "stage_2": (episodes[5].episode_id,),
    }


def test_gold_evidence_rejects_unknown_source_chat_id() -> None:
    chat, probing = _build_synthetic_conversation("101")
    _, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    probing["information_extraction"][0]["source_chat_ids"] = [9999]
    with pytest.raises(ValueError, match="unknown message IDs"):
        mra.extract_gold_evidence_for_conversation(
            split="100K",
            conversation_id="101",
            probing_raw=probing,
            msg_id_to_episode=msg_to_ep,
            msg_id_to_role=msg_to_role,
        )


# ── tests: CPU parser, aliases, turn_id/span provenance & determinism ────────


def test_parser_normalization_and_canonical_aliases() -> None:
    assert mra.normalize_mention("The Transactions") == "transaction"
    assert mra.normalize_mention("analytics") == "analytics"
    assert mra.normalize_mention("CSS") == "css"

    # Dates normalize across hyphenated vs natural vs ISO formats.
    a1 = set(mra.canonical_aliases_for("March-15-2024", mra.normalize_mention("March-15-2024")))
    a2 = set(mra.canonical_aliases_for("March 15, 2024", mra.normalize_mention("March 15, 2024")))
    a3 = set(mra.canonical_aliases_for("2024-03-15", mra.normalize_mention("2024-03-15")))
    assert "date:2024-03-15" in (a1 & a2 & a3)
    assert "date:03-15" in (a1 & a2 & a3)

    # Version stripping, ordinals, CamelCase, and abbreviations.
    assert "flask" in mra.canonical_aliases_for("Flask 2.3.1", "flask 2.3.1")
    assert "sprint 1" in mra.canonical_aliases_for("first sprint", "first sprint")
    assert "first sprint" in mra.canonical_aliases_for("sprint 1", "sprint 1")
    assert "api call tracker" in mra.canonical_aliases_for("APICallTracker", "apicalltracker")
    assert "database" in mra.canonical_aliases_for("db", "db")
    assert "authentication" in mra.canonical_aliases_for("auth", "auth")


def test_parser_occurrence_turn_id_and_exact_char_spans() -> None:
    """Directly verifies intake-3024 defect fix: every MentionOccurrence has valid turn_id & span."""
    chat, _ = _build_synthetic_conversation("101")
    episodes, _, _ = mra.build_raw_episodes_from_chat("101", chat)
    parser = mra.DeterministicCPUMentionParser()

    for ep in episodes:
        occs = parser.extract_episode_mentions(ep)
        assert occs, f"expected mentions from episode {ep.episode_id}"
        valid_turn_ids = set(ep.message_ids)
        for occ in occs:
            assert occ.episode_id == ep.episode_id
            assert occ.turn_id in valid_turn_ids
            start, end = occ.char_span
            assert 0 <= start < end <= len(ep.text)
            assert ep.text[start:end] == occ.surface


def test_query_parser_separates_first_mention_vs_dep_subject_and_dual_clause() -> None:
    parser = mra.DeterministicCPUMentionParser()
    pq = parser.parse_query(
        "How many days passed between finishing the transaction management features "
        "and the final deployment deadline?"
    )
    assert pq.first_mention_subject == "day passed" or pq.first_mention_subject == "day"
    assert pq.is_dual_clause is True
    assert pq.is_temporal_query is True
    assert len(pq.clause_groups) == 2
    assert pq.subject_disagrees_with_first_mention is True
    assert "transaction management" in pq.dep_subject_anchors or "transaction" in pq.dep_subject_anchors


def test_incidence_index_reverse_backfill_is_deterministic() -> None:
    chat, _ = _build_synthetic_conversation("101")
    episodes, _, _ = mra.build_raw_episodes_from_chat("101", chat)
    parser = mra.DeterministicCPUMentionParser()

    idx1 = mra.ConversationIncidenceIndex(episodes, parser)
    idx2 = mra.ConversationIncidenceIndex(episodes, parser)
    assert idx1.mention_vocab == idx2.mention_vocab
    assert idx1.postings == idx2.postings
    assert idx1.gated_adj == idx2.gated_adj
    assert idx1.raw_cooccur_adj == idx2.raw_cooccur_adj
    assert idx1.stage_wall_ms["total_index_build_wall_ms"] > 0.0


# ── tests: matched token cap, all arms, alias recovery, and provenance ───────


def test_all_required_arms_respect_token_cap_and_verbatim_provenance() -> None:
    chat, probing = _build_synthetic_conversation("101")
    episodes, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    golds = mra.extract_gold_evidence_for_conversation(
        split="100K",
        conversation_id="101",
        probing_raw=probing,
        msg_id_to_episode=msg_to_ep,
        msg_id_to_role=msg_to_role,
    )
    parser = mra.DeterministicCPUMentionParser()
    token_cap = 260  # Tight cap forcing genuine retrieval selection (7 eps ~ 520 tok total).

    arms: list[mra.RetrievalArm] = [
        mra.LexicalBM25Arm(),
        mra.RawFullContextArm(),
        mra.ExactMentionPostingsArm(parser),
        mra.FirstMentionHeuristicArm(parser),
        mra.DepAliasGatedEdgesArm(parser),
        mra.HybridLexicalIncidenceArm(mra.LexicalBM25Arm(), mra.DepAliasGatedEdgesArm(parser)),
    ]

    reports: dict[str, dict[str, Any]] = {}
    for arm in arms:
        rep = mra.evaluate_arm_on_split(
            arm=arm,
            split_name="synthetic",
            conversation_ids=["101"],
            episodes_by_conv={"101": episodes},
            gold_by_conv={"101": golds},
            token_cap=token_cap,
        )
        reports[arm.arm_id] = rep
        audit = rep["provenance_and_contract_audit"]
        assert audit["budget_violations"] == 0
        assert audit["cross_conversation_leaks"] == 0
        assert audit["valid_episode_id_rate"] == 1.0
        assert audit["verbatim_text_match_rate"] == 1.0
        assert audit["nondeterministic_queries"] == 0
        assert rep["temporal_and_order_errors"]["chronological_emission_violations"] == 0
        assert rep["cost_and_wall_time"]["max_context_tokens"] <= token_cap
        assert rep["cost_and_wall_time"]["query_wall_ms_total"] > 0.0

    # Raw full context truncated to newest suffix should miss early episodes as outside_recency_window.
    raw_causes = reports["raw_full_context"]["missed_evidence_breakdown"]["by_cause"]
    assert raw_causes.get("outside_recency_window", 0) > 0
    assert reports["raw_full_context"]["cost_and_wall_time"]["uncapped_full_context_mean_tokens"] > token_cap

    # Retrieval arms should strongly outperform recency-truncated raw_full_context.
    assert (
        reports["dep_alias_gated_edges"]["recall"]["all_gold_recall"]
        > reports["raw_full_context"]["recall"]["all_gold_recall"]
    )
    assert (
        reports["hybrid_lexical_incidence"]["recall"]["all_gold_recall"]
        > reports["raw_full_context"]["recall"]["all_gold_recall"]
    )


def test_dep_alias_gated_recovers_alias_shifted_evidence_missed_by_exact() -> None:
    """When query uses 'first sprint' while episode says 'sprint 1' (no shared exact token),
    dep_alias_gated_edges recovers the episode via verified ordinal alias equivalence."""
    chat = [
        [
            {
                "id": 0,
                "role": "user",
                "time_anchor": "March-15-2024",
                "content": "Milestone note: sprint 1 concludes on March 29 for auth rollout.",
            },
            {
                "id": 1,
                "role": "assistant",
                "time_anchor": None,
                "content": "Recorded milestone completion for March 29.",
            },
            {
                "id": 2,
                "role": "user",
                "time_anchor": None,
                "content": "Let us discuss hiking boots and trail maps for the weekend.",
            },
            {
                "id": 3,
                "role": "assistant",
                "time_anchor": None,
                "content": "Trail maps and sturdy boots are recommended.",
            },
        ]
    ]
    episodes, _, _ = mra.build_raw_episodes_from_chat("202", chat)
    parser = mra.DeterministicCPUMentionParser()

    exact = mra.ExactMentionPostingsArm(parser)
    dep = mra.DepAliasGatedEdgesArm(parser)
    exact.build_conversation("202", episodes)
    dep.build_conversation("202", episodes)

    # Query uses 'authentication' (alias of 'auth') + 'first sprint' (alias of 'sprint 1').
    q = "When does the first sprint for authentication conclude?"
    res_exact = exact.retrieve(
        conversation_id="202", question_id="q1", question_text=q, token_cap=500
    )
    res_dep = dep.retrieve(
        conversation_id="202", question_id="q1", question_text=q, token_cap=500
    )
    assert [h.episode_index for h in res_dep.hits] == [0]
    assert any("=alias=>" in edge for edge in res_dep.hits[0].bridge_edges)
    # Exact arm gets zero exact match on 'first sprint' / 'authentication' (only 'conclude' if stemmed,
    # here 'concludes' != 'conclude' and neither 'first sprint' nor 'authentication' is verbatim).
    assert res_dep.all_episode_scores[0] > res_exact.all_episode_scores.get(0, 0.0)


def test_first_mention_short_query_bridge_override_flag() -> None:
    chat, _ = _build_synthetic_conversation("101")
    episodes, _, _ = mra.build_raw_episodes_from_chat("101", chat)
    parser = mra.DeterministicCPUMentionParser()
    fm = mra.FirstMentionHeuristicArm(parser)
    fm.build_conversation("101", episodes)

    res_short = fm.retrieve(
        conversation_id="101", question_id="q_short", question_text="Flask?", token_cap=1000
    )
    assert res_short.diagnostics["short_query_bridge_override"] is True

    res_long = fm.retrieve(
        conversation_id="101",
        question_id="q_long",
        question_text="What is the dashboard latency and daily call quota for Flask?",
        token_cap=1000,
    )
    assert res_long.diagnostics["short_query_bridge_override"] is False


# ── tests: temporal/order failures & missed evidence classification ──────────


def test_temporal_and_order_error_classifiers() -> None:
    chat, probing = _build_synthetic_conversation("101")
    episodes, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    golds = {
        g.ability: g
        for g in mra.extract_gold_evidence_for_conversation(
            split="100K",
            conversation_id="101",
            probing_raw=probing,
            msg_id_to_episode=msg_to_ep,
            msg_id_to_role=msg_to_role,
        )
    }

    # 1. Stale-only knowledge_update: retrieved episode 1 (original_info), missed episode 3 (updated_info).
    res_stale = mra.pack_episodes_under_token_cap(
        arm_id="test",
        conversation_id="101",
        question_id=golds["knowledge_update"].question_id,
        episodes=episodes,
        ranked_indices=[1],
        scores_by_index={1: 2.0},
        token_cap=500,
        query_wall_ms=0.1,
    )
    t_stale = mra._evaluate_temporal_and_contradiction(golds["knowledge_update"], res_stale)
    assert t_stale["knowledge_update_state"] == "stale_only_failure"
    assert t_stale["temporal_order_failed"] is True
    assert t_stale["temporal_failure_reason"] == "knowledge_update_stale_only"

    # 2. Both retrieved, but stale outranked updated in pre-sort relevance ranking.
    res_both_stale_top = mra.pack_episodes_under_token_cap(
        arm_id="test",
        conversation_id="101",
        question_id=golds["knowledge_update"].question_id,
        episodes=episodes,
        ranked_indices=[1, 3],
        scores_by_index={1: 3.0, 3: 1.5},
        token_cap=500,
        query_wall_ms=0.1,
    )
    t_both = mra._evaluate_temporal_and_contradiction(
        golds["knowledge_update"], res_both_stale_top
    )
    assert t_both["knowledge_update_state"] == "both_retrieved"
    assert t_both["temporal_order_failed"] is False
    assert t_both["knowledge_update_rank_stale_above_updated"] is True

    # 3. Event ordering: retrieved all 3 events, relevance ranking inverted [5, 0, 3],
    #    emitted chronologically [0, 3, 5] -> 0 chronological violation, rank_inversion=True!
    res_eo = mra.pack_episodes_under_token_cap(
        arm_id="test",
        conversation_id="101",
        question_id=golds["event_ordering"].question_id,
        episodes=episodes,
        ranked_indices=[5, 0, 3],
        scores_by_index={5: 4.0, 0: 2.0, 3: 1.0},
        token_cap=500,
        query_wall_ms=0.1,
        chronological_output=True,
    )
    assert [h.episode_index for h in res_eo.hits] == [0, 3, 5]
    t_eo = mra._evaluate_temporal_and_contradiction(golds["event_ordering"], res_eo)
    assert t_eo["event_ordering_state"] == "complete_sequence_chronological"
    assert t_eo["temporal_order_failed"] is False
    assert t_eo["event_ordering_rank_inversion"] is True
    assert t_eo["chronological_emission_violation"] is False

    # 4. Contradiction resolution one-sided only.
    res_cr = mra.pack_episodes_under_token_cap(
        arm_id="test",
        conversation_id="101",
        question_id=golds["contradiction_resolution"].question_id,
        episodes=episodes,
        ranked_indices=[4],
        scores_by_index={4: 2.0},
        token_cap=500,
        query_wall_ms=0.1,
    )
    t_cr = mra._evaluate_temporal_and_contradiction(golds["contradiction_resolution"], res_cr)
    assert t_cr["contradiction_state"] == "one_sided_only"


# ── tests: fail-closed promotion gate ────────────────────────────────────────


def _fake_arm_report(
    arm_id: str,
    *,
    all_gold: float,
    core5: float,
    temp_fail: float,
    mean_tok: float = 11000.0,
    max_tok: int = 11900,
    q_p95: float = 4.0,
    b_per_conv: float = 1000.0,
    budget_violations: int = 0,
    nondet: int = 0,
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "recall": {
            "all_gold_recall": all_gold,
            "discriminating_core_5_all_gold_recall": core5,
        },
        "temporal_and_order_errors": {
            "temporal_order_failure_rate": temp_fail,
        },
        "cost_and_wall_time": {
            "mean_context_tokens": mean_tok,
            "max_context_tokens": max_tok,
            "query_wall_ms_p95": q_p95,
            "build_wall_ms_per_conversation": b_per_conv,
        },
        "provenance_and_contract_audit": {
            "cross_conversation_leaks": 0,
            "budget_violations": budget_violations,
            "verbatim_text_match_rate": 1.0,
            "nondeterministic_queries": nondet,
        },
    }


def test_promotion_gate_promotes_only_when_recall_improves_within_cost_ceiling() -> None:
    held_out = {
        "lexical_bm25": _fake_arm_report("lexical_bm25", all_gold=0.42, core5=0.48, temp_fail=0.45),
        "incumbent_trace_fts5": _fake_arm_report(
            "incumbent_trace_fts5", all_gold=0.40, core5=0.46, temp_fail=0.47
        ),
        "good_candidate": _fake_arm_report(
            "good_candidate", all_gold=0.47, core5=0.51, temp_fail=0.40
        ),
        "too_slow_candidate": _fake_arm_report(
            "too_slow_candidate", all_gold=0.55, core5=0.55, temp_fail=0.30, q_p95=120.0
        ),
        "temporal_regressed": _fake_arm_report(
            "temporal_regressed", all_gold=0.46, core5=0.50, temp_fail=0.52
        ),
        "below_mwe_candidate": _fake_arm_report(
            "below_mwe_candidate", all_gold=0.425, core5=0.48, temp_fail=0.45
        ),
        "over_budget_candidate": _fake_arm_report(
            "over_budget_candidate",
            all_gold=0.50,
            core5=0.52,
            temp_fail=0.35,
            max_tok=13000,
            budget_violations=1,
        ),
    }

    dec = mra.evaluate_promotion_dispositions(
        held_out_arms=held_out,
        partition_leakage_passed=True,
        token_cap=12000,
    )
    assert dec["overall_disposition"] == "PROMOTE"
    assert dec["recommended_arm"] == "good_candidate"
    assert dec["per_arm"]["good_candidate"]["disposition"] == "PROMOTE"
    assert dec["per_arm"]["too_slow_candidate"]["disposition"] == "DO_NOT_PROMOTE"
    assert dec["per_arm"]["temporal_regressed"]["disposition"] == "DO_NOT_PROMOTE"
    assert dec["per_arm"]["below_mwe_candidate"]["disposition"] == "DO_NOT_PROMOTE"
    assert dec["per_arm"]["over_budget_candidate"]["disposition"] == "DO_NOT_PROMOTE"

    # Leakage failure blocks EVERY candidate fail-closed.
    dec_leaked = mra.evaluate_promotion_dispositions(
        held_out_arms=held_out,
        partition_leakage_passed=False,
        token_cap=12000,
    )
    assert dec_leaked["overall_disposition"] == "DO_NOT_PROMOTE"
    assert dec_leaked["per_arm"]["good_candidate"]["disposition"] == "DO_NOT_PROMOTE"


def test_json_hygiene_helper_blocks_large_ints_and_tmp_paths() -> None:
    """Verify our artifact hygiene constraints: no int >= 10^11 and no '/tmp/' citations."""
    chat, probing = _build_synthetic_conversation("101")
    episodes, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    golds = mra.extract_gold_evidence_for_conversation(
        split="100K",
        conversation_id="101",
        probing_raw=probing,
        msg_id_to_episode=msg_to_ep,
        msg_id_to_role=msg_to_role,
    )
    parser = mra.DeterministicCPUMentionParser()
    rep = mra.evaluate_arm_on_split(
        arm=mra.DepAliasGatedEdgesArm(parser),
        split_name="synthetic",
        conversation_ids=["101"],
        episodes_by_conv={"101": episodes},
        gold_by_conv={"101": golds},
        token_cap=500,
    )
    blob = json.dumps(rep)
    assert "/tmp/" not in blob

    def _check_ints(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            assert abs(obj) < 10**11, f"raw integer literal >= 10^11 found: {obj}"
        elif isinstance(obj, list):
            for x in obj:
                _check_ints(x)
        elif isinstance(obj, dict):
            for v in obj.values():
                _check_ints(v)

    _check_ints(rep)


def test_partition_leakage_rejection_reused_from_replay() -> None:
    """Confirm disjoint partition contract raises LeakageError on search/held-out overlap."""
    with pytest.raises(bcr.LeakageError):
        bcr.BeamPartition(
            partition_id="bad-overlap",
            dataset_split="100K",
            dataset_sha256="a" * 64,
            smoke_conversations=("1",),
            search_conversations=("1", "11"),
            held_out_conversations=("11", "12"),
        )


def test_trace_incumbent_arm_on_synthetic_when_orchestrator_present() -> None:
    orch_root = Path("/mnt/raid0/llm/epyc-orchestrator")
    if not (orch_root / "src" / "trace" / "navigation.py").is_file():
        pytest.skip("epyc-orchestrator trace surface not staged")
    chat, probing = _build_synthetic_conversation("101")
    episodes, msg_to_ep, msg_to_role = mra.build_raw_episodes_from_chat("101", chat)
    golds = mra.extract_gold_evidence_for_conversation(
        split="100K",
        conversation_id="101",
        probing_raw=probing,
        msg_id_to_episode=msg_to_ep,
        msg_id_to_role=msg_to_role,
    )
    arm = mra.IncumbentTraceFTS5Arm(orchestrator_root=orch_root)
    rep = mra.evaluate_arm_on_split(
        arm=arm,
        split_name="synthetic",
        conversation_ids=["101"],
        episodes_by_conv={"101": episodes},
        gold_by_conv={"101": golds},
        token_cap=300,
    )
    assert rep["provenance_and_contract_audit"]["budget_violations"] == 0
    assert rep["provenance_and_contract_audit"]["verbatim_text_match_rate"] == 1.0
    assert rep["provenance_and_contract_audit"]["nondeterministic_queries"] == 0
    assert "/tmp/" not in json.dumps(rep)


def test_persisted_beam_100k_artifact_integrity() -> None:
    artifact = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "c26-campaign-20261130"
        / "MEM-RAW-EPISODE-ARM.json"
    )
    if not artifact.is_file():
        pytest.skip("MEM-RAW-EPISODE-ARM.json not generated yet")
    raw = artifact.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    data = json.loads(raw)
    assert data["schema"] == mra.SCHEMA_VERSION
    assert data["gpu_or_cpu_inference_executed"] is False
    assert data["pins"]["dataset"]["verified"] is True
    assert data["pins"]["partition_leakage_audit"]["passed"] is True

    token_cap = int(data["pins"]["token_cap"])
    for split_name in ("search", "held_out_locked"):
        arms = data["splits"][split_name]["arms"]
        for req_arm in mra.REQUIRED_ARMS:
            assert req_arm in arms
        for arm_rep in arms.values():
            audit = arm_rep["provenance_and_contract_audit"]
            assert audit["budget_violations"] == 0
            assert audit["cross_conversation_leaks"] == 0
            assert audit["verbatim_text_match_rate"] == 1.0
            assert audit["valid_episode_id_rate"] == 1.0
            assert audit["nondeterministic_queries"] == 0
            assert arm_rep["cost_and_wall_time"]["max_context_tokens"] <= token_cap
            assert arm_rep["temporal_and_order_errors"]["chronological_emission_violations"] == 0

    # Zero raw integer literals >= 10^11 anywhere in durable JSON.
    def _check_ints(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            assert abs(obj) < 10**11
        elif isinstance(obj, list):
            for x in obj:
                _check_ints(x)
        elif isinstance(obj, dict):
            for v in obj.values():
                _check_ints(v)

    _check_ints(data)
    assert data["promotion_decision"]["evaluated_on_split"] == "held_out_locked"
    assert data["promotion_decision"]["overall_disposition"] in ("PROMOTE", "DO_NOT_PROMOTE")

