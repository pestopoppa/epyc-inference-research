#!/usr/bin/env python3
"""MEM-RAW-EPISODE-ARM (EVL-10): CPU parser & incidence-postings raw-episode retrieval arm.

Offline, zero-inference retrieval benchmark implementing and auditing P15
(``MEM-RAW-EPISODE-ARM``, ``handoffs/active/memory-program.md:199-201``), grounded in
MGMem (``intake-3018.md``) and its public-release code audit (``intake-3024.md``):

* **Identical conversations, raw turns, parser version, and token cap**: ingests the
  exact BEAM 100K ``pair_chunk`` raw episodes (both ``user`` and ``assistant`` turns)
  under a pinned deterministic ``PARSER_VERSION`` and strict per-query context
  ``token_cap``. Every arm returns immutable original ``episode_id``s and verbatim raw
  episode text verified by SHA-256.
* **Disjoint search vs held-out split (zero leakage)**: reuses the locked BEAM 100K
  partition from ``MEM-HARNESS-CANDIDATE-REPLAY.json`` (search conversations ``1..10``,
  smoke ``1..2``, locked held-out ``11..20``), verifies zero ID and zero content-hash
  overlap, builds strictly per-conversation isolated indexes, and gates promotion
  EXCLUSIVELY on ``held_out_locked``.
* **Seven matched-budget retrieval arms**:
  1. ``lexical_bm25`` — incumbent Okapi BM25 baseline (``k1=1.5, b=0.75``).
  2. ``incumbent_trace_fts5`` — incumbent production orchestrator trace FTS5 surface.
  3. ``raw_full_context`` — raw/full-context recency-window control under the exact same
     ``token_cap`` (with uncapped full-context cost reported alongside).
  4. ``exact_mention_postings`` — deterministic CPU parser + inverted incidence postings
     over exact normalized mentions (with deterministic reverse lexical backfill).
  5. ``first_mention_heuristic`` — released MGMem heuristic (``intake-3024``): first
     extracted query mention as subject, whole-pool cosine similarity before ego
     prioritization, and short-query bridging override.
  6. ``dep_alias_gated_edges`` — paper §3.4 dependency/alias-gated multi-hop incidence
     graph with syntactic subject/dual-clause anchor extraction, verified alias
     equivalence classes, hub-degree gating, and Stage-2 unresolved/multi-hop bridging.
  7. ``hybrid_lexical_incidence`` — parameter-free RRF fusion (``k=60``) of
     ``lexical_bm25`` and ``dep_alias_gated_edges`` at the matched ``token_cap``.
* **Full diagnostics & external timing**: records per-question raw ``episode_ids``
  provenance, ``all_gold_recall``, ``any_gold_recall``, ``discriminating_core_5``
  recall (ratified P-MEMEVAL-1), ``temporal_order_failure_rate`` (stale-overwrite,
  missing temporal anchors, incomplete event sequences, rank-order inversions),
  ``missed_evidence_breakdown``, externally measured ``build_wall_ms`` and
  ``query_wall_ms`` (``time.perf_counter``), subject-drift audit between
  ``first_mention_heuristic`` and ``dep_alias_gated_edges``, and explicit promotion
  disposition (``PROMOTE`` vs ``DO_NOT_PROMOTE``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import beam_candidate_replay as bcr  # noqa: E402
import beam_memory_retrievers as bmr  # noqa: E402
import beam_scoring as bs  # noqa: E402
import long_context_adapters as lca  # noqa: E402

SCHEMA_VERSION = "epyc.mem_raw_episode_arm.v1"
PARSER_VERSION = "epyc-cpu-mention-parser-v1.0.0"

DEFAULT_BEAM_100K_SHA256 = "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace"
DEFAULT_BEAM_PROVENANCE_SHA256 = (
    "111792d43e699baabdb0e82ca415e30709d388c1817144440142e31142c448b0"
)
DEFAULT_BEAM_PROVENANCE_REV = "3205395e897e7318c7b094ef4e6047b9b82dbb03"

# Matched context budget (~10-11 median pair_chunks = ~12K tokens at ceil(chars/4),
# strictly inside legacy incumbent-rag-bm25-k10's ~14,619-token mean).
DEFAULT_TOKEN_CAP = 12000

# Pre-declared promotion thresholds & cost ceilings (evaluated strictly on held_out_locked).
DEFAULT_PROMOTION_POLICY: dict[str, Any] = {
    "min_held_out_all_gold_recall_gain": 0.01,  # +1.0 pp over best incumbent
    "max_core5_recall_regression": 0.0,  # no regression on P-MEMEVAL-1 discriminating_core_5
    "max_temporal_failure_regression": 0.0,  # no regression on temporal_order_failure_rate
    "max_mean_context_token_ratio_vs_incumbent": 1.05,  # matched token budget ceiling
    "max_query_p95_wall_ms": 50.0,  # interactive CPU post-compaction lookup latency ceiling
    "max_build_wall_ms_per_conversation": 5000.0,  # amortized offline CPU build ceiling
}

# Canonical arm ordering for tables and reports.
REQUIRED_ARMS: tuple[str, ...] = (
    "lexical_bm25",
    "raw_full_context",
    "exact_mention_postings",
    "first_mention_heuristic",
    "dep_alias_gated_edges",
    "hybrid_lexical_incidence",
)
ALL_ARM_IDS: tuple[str, ...] = (
    "lexical_bm25",
    "incumbent_trace_fts5",
    "raw_full_context",
    "exact_mention_postings",
    "first_mention_heuristic",
    "dep_alias_gated_edges",
    "hybrid_lexical_incidence",
)
INCUMBENT_ARM_IDS: tuple[str, ...] = ("lexical_bm25", "incumbent_trace_fts5")

TEMPORAL_UPDATE_ABILITIES: tuple[str, ...] = (
    "knowledge_update",
    "temporal_reasoning",
    "event_ordering",
)

# ── deterministic token estimator & text utilities ───────────────────────────


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimator (``ceil(chars / 4)``), matching M-12 replay."""
    n = len(text or "")
    return (n + 3) // 4 if n > 0 else 0


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _process_rss_peak_mib() -> float:
    """Read true process peak RSS (``VmHWM``) from ``/proc/self/status`` when available.

    Avoids the Linux ``fork()/execve()`` quirk where ``ru_maxrss`` inherits a parent
    process's high-water mark in containerized harnesses.
    """
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _round_opt(val: float | None, digits: int = 6) -> float | None:
    return round(float(val), digits) if val is not None else None


# ── raw episode & gold-evidence data structures ──────────────────────────────


@dataclass(frozen=True)
class RawTurn:
    """Single raw dialogue turn with exact offset inside its parent verbatim episode."""

    message_id: int
    role: str
    time_anchor: str | None
    content: str
    rendered_start: int
    rendered_end: int


@dataclass(frozen=True)
class RawEpisode:
    """Immutable verbatim raw episode unit (byte-identical to BEAM ``pair_chunk``)."""

    episode_id: str
    conversation_id: str
    episode_index: int
    session_index: int
    message_ids: tuple[int, ...]
    roles: tuple[str, ...]
    time_anchor: str | None
    text: str
    text_sha256: str
    char_count: int
    token_count: int
    turns: tuple[RawTurn, ...]


@dataclass(frozen=True)
class GoldEvidence:
    """Ground-truth episode provenance parsed from BEAM ``probing_questions``."""

    question_id: str
    conversation_id: str
    ability: str
    question_index: int
    question_text: str
    difficulty: str
    gold_message_ids: tuple[int, ...]
    gold_episode_ids: tuple[str, ...]
    gold_episode_indices: tuple[int, ...]
    gold_session_indices: tuple[int, ...]
    gold_roles: tuple[str, ...]
    structured_groups: dict[str, tuple[str, ...]]
    is_abstention: bool
    is_evaluable: bool


@dataclass(frozen=True)
class MentionOccurrence:
    """Mention occurrence with exact raw episode ID, turn ID, and verbatim char span."""

    mention_norm: str
    surface: str
    episode_id: str
    episode_index: int
    turn_id: int
    role: str
    char_span: tuple[int, int]
    source_class: str


@dataclass(frozen=True)
class QueryMention:
    """Parsed query mention with surface offsets, source class, and canonical aliases."""

    surface: str
    norm: str
    char_span: tuple[int, int]
    source_class: str
    aliases: tuple[str, ...]
    is_generic_frame: bool = False


@dataclass(frozen=True)
class ParsedQuery:
    """Structured deterministic CPU query parse separating released vs dep/alias subjects."""

    raw_question: str
    mentions: tuple[QueryMention, ...]
    first_mention_subject: str | None
    dep_subject_anchors: tuple[str, ...]
    clause_groups: tuple[tuple[str, ...], ...]
    is_dual_clause: bool
    first_person_user_focus: bool
    is_temporal_query: bool
    is_ordering_query: bool
    is_update_or_contradiction_probe: bool
    subject_disagrees_with_first_mention: bool


@dataclass(frozen=True)
class RetrievedEpisodeHit:
    """One returned verbatim raw episode with full provenance and ranking metadata."""

    episode_id: str
    episode_index: int
    session_index: int
    message_ids: tuple[int, ...]
    time_anchor: str | None
    text: str
    text_sha256: str
    token_count: int
    score: float
    retrieval_rank: int
    matched_mentions: tuple[str, ...] = ()
    bridge_edges: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    """Output of one retrieval arm on one query under a pinned ``token_cap``."""

    arm_id: str
    conversation_id: str
    question_id: str
    token_cap: int
    hits: tuple[RetrievedEpisodeHit, ...]
    all_episode_scores: dict[int, float]
    ranked_episode_indices: tuple[int, ...]
    context_chars: int
    context_tokens: int
    query_wall_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ── BEAM raw-episode segmentation & gold-evidence extraction ─────────────────


def build_raw_episodes_from_chat(
    conversation_id: str, chat: Any
) -> tuple[list[RawEpisode], dict[int, RawEpisode], dict[int, str]]:
    """Build deterministic verbatim ``RawEpisode`` list matching ``bmr.pair_chunks``.

    Preserves BEAM session boundaries (from nested ``chat`` batches), raw message IDs,
    inherited session ``time_anchor``s, exact turn offsets, and byte-identical text to
    ``beam_memory_retrievers.pair_chunks``.
    """
    cid = str(conversation_id)
    # Walk nested chat preserving session index while flattening identically to
    # long_context_adapters._beam_flatten_chat.
    flat_with_session: list[tuple[int, dict[str, Any]]] = []
    if hasattr(chat, "tolist"):
        chat = chat.tolist()
    if isinstance(chat, (list, tuple)) and chat and isinstance(chat[0], (list, tuple, dict)):
        if isinstance(chat[0], dict) and "role" in chat[0] and "content" in chat[0]:
            for msg in chat:
                flat_with_session.append((0, dict(msg)))
        else:
            for sess_idx, batch in enumerate(chat):
                batch_msgs = lca._beam_flatten_chat(batch)
                for msg in batch_msgs:
                    flat_with_session.append((sess_idx, dict(msg)))
    else:
        for msg in lca._beam_flatten_chat(chat):
            flat_with_session.append((0, dict(msg)))

    if not flat_with_session:
        raise ValueError(f"conversation {cid}: empty chat")

    # Propagate each session's time anchor forward across its turns if not overridden.
    session_anchor: dict[int, str | None] = {}
    for sess_idx, msg in flat_with_session:
        anchor = msg.get("time_anchor")
        if anchor and sess_idx not in session_anchor:
            session_anchor[sess_idx] = str(anchor)

    # Group into pair_chunks identically to beam_memory_retrievers.pair_chunks.
    raw_groups: list[list[tuple[int, dict[str, Any], int]]] = []
    for fallback_idx, (sess_idx, msg) in enumerate(flat_with_session):
        is_user = str(msg.get("role", "")).strip().lower() == "user"
        if is_user or not raw_groups:
            raw_groups.append([])
        msg_id = int(msg["id"]) if msg.get("id") is not None else fallback_idx
        raw_groups[-1].append((sess_idx, msg, msg_id))

    # Cross-check byte identity against beam_memory_retrievers.pair_chunks.
    flat_msgs_only = [m for _, m in flat_with_session]
    reference_chunks = bmr.pair_chunks(flat_msgs_only)
    if len(reference_chunks) != len(raw_groups):
        raise AssertionError(
            f"conversation {cid}: raw episode count {len(raw_groups)} != "
            f"pair_chunks count {len(reference_chunks)}"
        )

    episodes: list[RawEpisode] = []
    msg_id_to_episode: dict[int, RawEpisode] = {}
    msg_id_to_role: dict[int, str] = {}

    for ep_idx, grp in enumerate(raw_groups):
        sess_idx = grp[0][0]
        ep_anchor: str | None = None
        rendered_parts: list[str] = []
        turns: list[RawTurn] = []
        cursor = 0
        for turn_pos, (turn_sess, msg, msg_id) in enumerate(grp):
            if turn_pos > 0:
                cursor += 2  # "\n\n" join separator
            rendered = bmr.render_message(msg)
            start_off = cursor
            end_off = cursor + len(rendered)
            cursor = end_off
            rendered_parts.append(rendered)
            role = str(msg.get("role", "")).strip().lower()
            t_anchor = str(msg["time_anchor"]) if msg.get("time_anchor") else session_anchor.get(
                turn_sess
            )
            if ep_anchor is None and t_anchor is not None:
                ep_anchor = t_anchor
            turns.append(
                RawTurn(
                    message_id=msg_id,
                    role=role,
                    time_anchor=t_anchor,
                    content=str(msg.get("content", "")),
                    rendered_start=start_off,
                    rendered_end=end_off,
                )
            )
            msg_id_to_role[msg_id] = role

        verbatim_text = "\n\n".join(rendered_parts)
        if verbatim_text != reference_chunks[ep_idx]:
            raise AssertionError(
                f"conversation {cid} ep {ep_idx}: verbatim text drifted from bmr.pair_chunks"
            )
        ep = RawEpisode(
            episode_id=f"beam:{cid}:s{sess_idx}:ep{ep_idx:04d}",
            conversation_id=cid,
            episode_index=ep_idx,
            session_index=sess_idx,
            message_ids=tuple(t.message_id for t in turns),
            roles=tuple(t.role for t in turns),
            time_anchor=ep_anchor,
            text=verbatim_text,
            text_sha256=_sha256_text(verbatim_text),
            char_count=len(verbatim_text),
            token_count=estimate_tokens(verbatim_text),
            turns=tuple(turns),
        )
        episodes.append(ep)
        for mid in ep.message_ids:
            msg_id_to_episode[mid] = ep

    return episodes, msg_id_to_episode, msg_id_to_role


def _flatten_chat_ids(val: Any) -> list[int]:
    out: list[int] = []
    if isinstance(val, int) and not isinstance(val, bool):
        out.append(val)
    elif isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            out.append(int(s))
    elif isinstance(val, (list, tuple)):
        for item in val:
            out.extend(_flatten_chat_ids(item))
    elif isinstance(val, dict):
        for key in sorted(val.keys()):
            out.extend(_flatten_chat_ids(val[key]))
    return out


def extract_gold_evidence_for_conversation(
    *,
    split: str,
    conversation_id: str,
    probing_raw: Any,
    msg_id_to_episode: Mapping[int, RawEpisode],
    msg_id_to_role: Mapping[int, str],
) -> list[GoldEvidence]:
    """Parse BEAM probing questions into deterministic episode-level gold evidence."""
    cid = str(conversation_id)
    probing = lca._beam_parse_probing_questions(probing_raw, cid)
    items: list[GoldEvidence] = []

    for ability in bs.BEAM_ABILITIES:
        for q_idx, q in enumerate(probing[ability]):
            qid = f"beam_{split}_{cid}_{ability}_{q_idx}"
            qtext = str(q["question"]).strip()
            difficulty = str(q.get("difficulty", "")).strip().lower()
            sci = q.get("source_chat_ids")
            is_abst = ability == bcr.ABSTENTION_ABILITY

            raw_ids = _flatten_chat_ids(sci)
            unique_msg_ids = tuple(sorted(set(raw_ids)))
            unknown_ids = [mid for mid in unique_msg_ids if mid not in msg_id_to_episode]
            if unknown_ids:
                raise ValueError(
                    f"{qid}: source_chat_ids reference unknown message IDs {unknown_ids}"
                )

            gold_eps = sorted(
                {msg_id_to_episode[mid] for mid in unique_msg_ids},
                key=lambda e: e.episode_index,
            )
            gold_ep_ids = tuple(e.episode_id for e in gold_eps)
            gold_ep_indices = tuple(e.episode_index for e in gold_eps)
            gold_sessions = tuple(sorted({e.session_index for e in gold_eps}))
            gold_roles = tuple(sorted({msg_id_to_role[mid] for mid in unique_msg_ids}))

            structured_groups: dict[str, tuple[str, ...]] = {}
            if isinstance(sci, dict):
                for group_key in sorted(sci.keys()):
                    g_ids = _flatten_chat_ids(sci[group_key])
                    g_eps = sorted(
                        {msg_id_to_episode[mid] for mid in g_ids if mid in msg_id_to_episode},
                        key=lambda e: e.episode_index,
                    )
                    structured_groups[str(group_key)] = tuple(e.episode_id for e in g_eps)
            elif ability == "event_ordering" and isinstance(sci, list):
                # Preserve distinct chronological event stages in order.
                seen_stages: list[tuple[str, ...]] = []
                for elem in sci:
                    stage_ids = _flatten_chat_ids(elem)
                    stage_eps = tuple(
                        e.episode_id
                        for e in sorted(
                            {
                                msg_id_to_episode[mid]
                                for mid in stage_ids
                                if mid in msg_id_to_episode
                            },
                            key=lambda e: e.episode_index,
                        )
                    )
                    if stage_eps and (not seen_stages or seen_stages[-1] != stage_eps):
                        seen_stages.append(stage_eps)
                for st_i, st_eps in enumerate(seen_stages):
                    structured_groups[f"stage_{st_i}"] = st_eps

            items.append(
                GoldEvidence(
                    question_id=qid,
                    conversation_id=cid,
                    ability=ability,
                    question_index=q_idx,
                    question_text=qtext,
                    difficulty=difficulty,
                    gold_message_ids=unique_msg_ids,
                    gold_episode_ids=gold_ep_ids,
                    gold_episode_indices=gold_ep_indices,
                    gold_session_indices=gold_sessions,
                    gold_roles=gold_roles,
                    structured_groups=structured_groups,
                    is_abstention=is_abst,
                    is_evaluable=(not is_abst) and bool(gold_ep_ids),
                )
            )
    return items


# ── deterministic CPU mention parser & alias canonicalizer ───────────────────


_STOPWORDS: frozenset[str] = frozenset(
    """
    a about above across after again against all almost alone along already also although always
    am among an and another any anybody anyone anything anywhere are around as ask asked asking
    at away back be became because become becomes been before began behind being below beside
    between beyond both but by called can cannot could currently did different do does doing
    done down during each earlier early either else enough especially etc even ever every
    everything example far few find first five follow following for four from further get gets
    getting give given go going good got great had has have having he help her here hers herself
    him himself his how however i if in include included including indeed into is it its itself
    just keep know known last later least let like likely list little look looking made make
    makes making many may maybe me might more most mostly much must my myself name need needed
    never new next no none nor not nothing now of off often oh ok okay on once one only onto or
    other others otherwise our ours ourselves out over own part per perhaps please possible put
    question quite rather really right said same say saying says see seem seemed seems seen set
    several shall she should show shown since six small so some somebody someone something
    sometimes somewhere soon still such sure take taken tell than that the their theirs them
    themselves then there therefore these they thing things think this those though three through
    throughout thus to today together too took toward towards try trying two under until up upon
    us use used using usually very want wanted wanting was way we well were what whatever when
    where whether which while who whom whose why will with within without work worked working
    would yes yet you your yours yourself
    """.split()
)

# Generic conversational / framing words that should not serve as the SOLE dependency
# subject anchor when specific domain mentions exist in the query.
_GENERIC_QUERY_FRAME_WORDS: frozenset[str] = frozenset(
    {
        "order",
        "aspect",
        "aspects",
        "conversation",
        "conversations",
        "chat",
        "chats",
        "discussion",
        "discussions",
        "message",
        "messages",
        "session",
        "sessions",
        "mention",
        "mentions",
        "item",
        "items",
        "detail",
        "details",
        "information",
        "info",
        "summary",
        "overview",
        "progress",
        "progression",
        "project",
        "projects",
        "application",
        "app",
        "system",
        "feature",
        "features",
        "concern",
        "concerns",
        "change",
        "changes",
        "update",
        "updates",
        "step",
        "steps",
        "thing",
        "things",
        "part",
        "parts",
        "point",
        "points",
        "time",
        "date",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "number",
        "total",
        "count",
        "amount",
        "percentage",
        "rate",
        "value",
        "type",
        "types",
        "kind",
        "kinds",
        "example",
        "examples",
        "way",
        "ways",
        "approach",
        "issue",
        "issues",
        "problem",
        "problems",
        "question",
        "answer",
        "response",
        "request",
        "requests",
        "user",
        "assistant",
        "before",
        "after",
        "throughout",
        "across",
        "different",
        "various",
        "main",
        "key",
        "specific",
        "overall",
        "entire",
        "whole",
        "basic",
        "current",
        "latest",
        "updated",
        "original",
        "initial",
        "final",
        "comprehensive",
        "brought",
        "bring",
        "mentioned",
        "mentioning",
        "talked",
        "discussed",
        "planned",
        "planning",
        "working",
        "worked",
        "completed",
        "finished",
        "started",
        "using",
        "used",
        "adding",
        "added",
        "implementing",
        "implemented",
        "handling",
        "handled",
        "building",
        "built",
        "creating",
        "created",
        "trying",
        "wanting",
        "wanted",
        "walk",
    }
)

# Code-block boilerplate keywords skipped when extracting code identifiers.
_CODE_BOILERPLATE: frozenset[str] = frozenset(
    """
    and as assert async await break case catch class const continue def default delete do elif
    else enum except export extends false finally float fn for from func function global if
    import in instanceof int interface is lambda let local match mut namespace new nil none
    nonlocal not null or package pass private protected pub public raise return self static
    str string struct super switch this throw true try type typedef typeof undefined var void
    while with yield print console log err error data item value result index key name id div
    span body html head style script link meta input button form label table tr td th ul li ol
    p h1 h2 h3 h4 a img br hr px em rem auto none block flex grid color width height margin
    padding border background font text align center left right top bottom display position
    """.split()
)

# Plural-keep technical / irregular words that must NOT be stripped of trailing 's'.
_SINGULAR_KEEP: frozenset[str] = frozenset(
    {
        "css",
        "js",
        "ts",
        "ms",
        "fps",
        "tls",
        "https",
        "http",
        "devops",
        "analytics",
        "metrics",
        "settings",
        "details",
        "stats",
        "series",
        "news",
        "bias",
        "focus",
        "status",
        "canvas",
        "cors",
        "redis",
        "axios",
        "pandas",
        "keras",
        "nextjs",
        "reactjs",
        "nodejs",
        "express",
        "postgres",
        "linux",
        "windows",
        "macos",
        "ios",
        "aws",
        "gcs",
        "dns",
        "xss",
        "csrf",
        "sass",
        "less",
        "scss",
        "class",
        "pass",
        "process",
        "access",
        "address",
        "progress",
        "success",
        "business",
        "analysis",
        "basis",
        "axis",
        "thesis",
        "celsius",
        "fahrenheit",
        "radius",
        "versus",
        "bonus",
        "plus",
        "minus",
        "thus",
        "always",
        "sometimes",
        "perhaps",
        "across",
        "previous",
        "various",
        "asynchronous",
        "synchronous",
        "continuous",
        "obvious",
        "curious",
        "serious",
    }
)

# General English/software abbreviation & synonym alias table (symmetric equivalence).
_ALIAS_EQUIVALENCE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("db", "database"),
    ("auth", "authentication"),
    ("authz", "authorization"),
    ("ui", "user interface"),
    ("ux", "user experience"),
    ("config", "configuration"),
    ("repo", "repository"),
    ("perf", "performance"),
    ("env", "environment"),
    ("doc", "documentation"),
    ("js", "javascript"),
    ("ts", "typescript"),
    ("py", "python"),
    ("css", "stylesheet"),
    ("err", "error"),
    ("msg", "message"),
    ("req", "request"),
    ("res", "response"),
    ("fn", "function"),
    ("lib", "library"),
    ("pkg", "package"),
    ("app", "application"),
    ("dev", "development"),
    ("prod", "production"),
    ("sec", "security"),
    ("avg", "average"),
    ("max", "maximum"),
    ("min", "minimum"),
    ("temp", "temperature"),
    ("pct", "percentage"),
    ("spec", "specification"),
    ("crud", "create read update delete"),
    ("seo", "search engine optimization"),
    ("a11y", "accessibility"),
    ("k8s", "kubernetes"),
    ("ml", "machine learning"),
    ("llm", "large language model"),
    ("ci", "continuous integration"),
    ("cd", "continuous deployment"),
    ("first", "1", "1st"),
    ("second", "2", "2nd"),
    ("third", "3", "3rd"),
    ("fourth", "4", "4th"),
    ("fifth", "5", "5th"),
)

_TOKEN_ALIAS_MAP: dict[str, tuple[str, ...]] = {}
for _grp in _ALIAS_EQUIVALENCE_GROUPS:
    for _term in _grp:
        _TOKEN_ALIAS_MAP[_term] = tuple(sorted(set(_grp) - {_term}))

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

# Precompiled regexes for deterministic CPU extraction.
_FENCED_CODE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{2,80})`")
_DATE_MONTH_FIRST_RE = re.compile(
    r"\b("
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
    r")[\s\-]+(\d{1,2})(?:(?:st|nd|rd|th))?(?:(?:,\s*|\s+|\-)(\d{4}))?\b",
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_QUANTITY_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|ms|s|sec|seconds?|min|minutes?|hrs?|hours?|days?|"
    r"weeks?|months?|years?|gb|mb|kb|tb|calls?|commits?|cards?|columns?|rows?|users?|"
    r"requests?|tokens?|px|em|rem|usd|\$)\b",
    re.IGNORECASE,
)
_PROPER_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9_.\-/+]*)(?:\s+(?:[A-Z][A-Za-z0-9_.\-/+]*|v?\d+(?:\.\d+)+|API|UI|UX|SQL|HTML\d*|CSS\d*|ES\d+|CRUD|HTTP|REST|JSON|JWT|OAuth|CLI|SDK|ORM|DOM|SEO)){0,3}\b"
)
_VERSION_SUFFIX_RE = re.compile(r"\s+v?\d+(?:\.\d+)*(?:-[a-z0-9]+)?$", re.IGNORECASE)
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b(?:[a-z]+(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./+\-]*")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LEADING_DET_RE = re.compile(
    r"^(?:the|a|an|my|our|your|this|that|these|those|some|any)\s+", re.IGNORECASE
)
_MILESTONE_RE = re.compile(
    r"\b(?:(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|initial|final|next)\s+"
    r"(?:sprint|phase|milestone|release|launch|deadline|deployment|review|stage|batch|version)"
    r"|sprint\s+\d+|phase\s+\d+|batch\s+\d+|milestone\s+\d+|two-week\s+sprints?)\b",
    re.IGNORECASE,
)

# Clause & dependency question patterns (paper §3.4 deterministic CPU rules).
_BETWEEN_AND_RE = re.compile(
    r"\bbetween\s+(.{4,140}?)\s+and\s+(.{4,140}?)(?:\?|$|,|\.\s)", re.IGNORECASE
)
_FROM_TO_RE = re.compile(
    r"\bfrom\s+(.{4,100}?)\s+(?:to|till|until)\s+(.{4,100}?)(?:\?|$|,|\.\s)", re.IGNORECASE
)
_OF_HEAD_RE = re.compile(
    r"\b(?:what|which)\s+(?:is|was|are|were)\s+(?:the\s+)?([^?.,]{3,70}?)\s+"
    r"(?:of|for|in|on)\s+(?:the\s+|my\s+)?([^?.,]{3,70}?)(?:\?|$)",
    re.IGNORECASE,
)
_WHEN_NSUBJ_RE = re.compile(
    r"\bwhen\s+(?:does|did|do|will|is|was)\s+(?:the\s+|my\s+)?([^?.,]{3,80}?)(?:\?|$)",
    re.IGNORECASE,
)
_HOW_MANY_RE = re.compile(
    r"\bhow\s+(?:many|much|long)\s+([^?.,]{2,60}?)\s+(?:did|do|does|have|are|were|is|was|will)\s+([^?.,]{3,100}?)(?:\?|$)",
    re.IGNORECASE,
)
_ORDER_TOPIC_RE = re.compile(
    r"\border\s+in\s+which\s+(?:i|we|you)\s+(?:brought\s+up|mentioned|discussed|added|worked\s+on|implemented|covered)\s+(.{4,140}?)(?:throughout|across|\?|$)",
    re.IGNORECASE,
)
_HAVE_I_RE = re.compile(
    r"\bhave\s+i\s+(?:ever\s+)?(?:worked\s+with|used|implemented|integrated|obtained|tested|fixed|added|built|created|tried|written|configured|deployed|mentioned|had)\s+(.{3,100}?)(?:\?|$)",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|mine)\b", re.IGNORECASE)
_TEMPORAL_CUE_RE = re.compile(
    r"\b(?:when|how\s+many\s+(?:days|weeks|months|hours|years)|between|before|after|"
    r"deadline|date|schedule|timeline|sprint|passed|duration|interval|until|till)\b",
    re.IGNORECASE,
)
_ORDERING_CUE_RE = re.compile(
    r"\b(?:order\s+in\s+which|chronological|sequence|walk\s+me\s+through\s+the\s+order|"
    r"in\s+order|earliest|latest|first.*then)\b",
    re.IGNORECASE,
)
_UPDATE_CONTRADICTION_CUE_RE = re.compile(
    r"\b(?:have\s+i\s+(?:ever\s+)?|current|currently|updated|latest|now|new\s+deadline|"
    r"average|quota|coverage|how\s+many\s+commits|how\s+many\s+.*total)\b",
    re.IGNORECASE,
)


def lemmatize_token(token: str) -> str:
    """Deterministic light English singularizer/lemmatizer for technical nouns."""
    t = token.lower().strip()
    if len(t) <= 3 or t in _SINGULAR_KEEP or not t.isalpha():
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("ches", "shes", "xes", "zes", "sses")) and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is", "os", "as")):
        return t[:-1]
    return t


def normalize_mention(surface: str) -> str:
    """Canonical lowercase normalized form for a mention surface."""
    s = unicodedata.normalize("NFKC", surface or "")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    s = s.strip(" \t\r\n.,;:!?\"'()[]{}")
    s = _LEADING_DET_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s).lower()
    if not s:
        return ""
    # Lemmatize pure alphabetic words inside multi-word phrases while preserving codes/dates.
    parts = s.split(" ")
    norm_parts = [lemmatize_token(p) if p.isalpha() else p for p in parts]
    out = " ".join(norm_parts).strip(" .,;:!?\"'()[]{}")
    if len(out) < 2:
        return ""
    if out in _STOPWORDS:
        return ""
    return out


def _canonical_date_aliases(surface: str) -> list[str]:
    aliases: list[str] = []
    m = _DATE_ISO_RE.search(surface)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            aliases.append(f"date:{yr:04d}-{mo:02d}-{dy:02d}")
            aliases.append(f"date:{mo:02d}-{dy:02d}")
    m2 = _DATE_MONTH_FIRST_RE.search(surface)
    if m2:
        mo_key = m2.group(1).lower()
        mo = _MONTH_MAP.get(mo_key) or _MONTH_MAP.get(mo_key[:3])
        dy = int(m2.group(2))
        yr_s = m2.group(3)
        if mo and 1 <= dy <= 31:
            aliases.append(f"date:{mo:02d}-{dy:02d}")
            if yr_s:
                aliases.append(f"date:{int(yr_s):04d}-{mo:02d}-{dy:02d}")
    return aliases


def canonical_aliases_for(surface: str, norm: str) -> tuple[str, ...]:
    """Generate deterministic verified alias equivalence keys for a mention."""
    aliases: set[str] = set()
    if not norm:
        return ()

    # 1. Canonical date aliases ("March-15-2024" <-> "March 15, 2024" <-> "2024-03-15").
    for da in _canonical_date_aliases(surface):
        aliases.add(da)

    # 2. Version-stripped base entity ("flask 2.3.1" -> "flask", "openweather api v2.5" -> "openweather api").
    stripped = _VERSION_SUFFIX_RE.sub("", norm).strip()
    if stripped and stripped != norm and len(stripped) >= 2 and stripped not in _STOPWORDS:
        aliases.add(stripped)

    # 3. Hyphen / slash / underscore / CamelCase splitting ("flask-login" <-> "flask login",
    #    "APICallTracker" <-> "api call tracker", "UI/UX" -> "ui", "ux", "ui ux").
    if any(ch in surface for ch in ("-", "/", "_")) or re.search(r"[a-z][A-Z]", surface):
        camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", surface)
        camel_split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel_split)
        split_tokens = [
            lemmatize_token(tok)
            for tok in _ALNUM_TOKEN_RE.findall(camel_split.lower())
            if tok not in {"a", "an", "the", "of", "to", "in", "for", "and", "or", "by", "on"}
            and len(tok) >= 2
        ]
        if split_tokens:
            joined = " ".join(split_tokens)
            if joined != norm:
                aliases.add(joined)
            if "/" in surface:
                for tok in split_tokens:
                    if tok not in _GENERIC_QUERY_FRAME_WORDS:
                        aliases.add(tok)

    # 4. Ordinal reordering ("first sprint" <-> "sprint 1", "sprint 2" <-> "second sprint").
    words = norm.split(" ")
    if len(words) == 2:
        w0, w1 = words
        if w0 in ("first", "second", "third", "fourth", "fifth", "1st", "2nd", "3rd", "4th", "5th"):
            for alt in _TOKEN_ALIAS_MAP.get(w0, ()):
                if alt.isdigit():
                    aliases.add(f"{w1} {alt}")
                    aliases.add(f"{alt} {w1}")
        elif w1.isdigit() and w1 in _TOKEN_ALIAS_MAP:
            for alt in _TOKEN_ALIAS_MAP[w1]:
                if alt.isalpha():
                    aliases.add(f"{alt} {w0}")

    # 5. Domain-general single-token abbreviation/synonym aliases.
    if len(words) == 1 and words[0] in _TOKEN_ALIAS_MAP:
        for alt in _TOKEN_ALIAS_MAP[words[0]]:
            aliases.add(alt)
    elif len(words) == 2:
        for pos in (0, 1):
            w = words[pos]
            if w in _TOKEN_ALIAS_MAP:
                for alt in _TOKEN_ALIAS_MAP[w]:
                    replaced = list(words)
                    replaced[pos] = alt
                    aliases.add(" ".join(replaced))

    aliases.discard(norm)
    return tuple(sorted(aliases))


class DeterministicCPUMentionParser:
    """Offline, zero-LLM deterministic CPU parser for raw episodes and queries.

    Addresses both MGMem release findings from ``intake-3024.md``:
    - Preserves exact ``turn_id`` and verbatim ``char_span`` on every ``MentionOccurrence``.
    - Eliminates reverse-backfill set-iteration hash nondeterminism by sorting backfill
      vocabulary deterministically by ``(-len(norm), norm)``.
    - Explicitly separates released ``first_mention_subject`` from paper-style
      dependency/alias-gated ``dep_subject_anchors`` and dual temporal clause groups.
    """

    parser_version: str = PARSER_VERSION

    def __init__(self) -> None:
        self._config_sha256 = bcr.canonical_sha256(
            {
                "parser_version": self.parser_version,
                "stopwords_sha256": _sha256_text(" ".join(sorted(_STOPWORDS))),
                "generic_frame_sha256": _sha256_text(" ".join(sorted(_GENERIC_QUERY_FRAME_WORDS))),
                "alias_groups": [list(g) for g in _ALIAS_EQUIVALENCE_GROUPS],
            }
        )

    @property
    def config_sha256(self) -> str:
        return self._config_sha256

    def _split_prose_and_code(self, text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Split a turn string into disjoint prose spans and fenced-code spans."""
        prose: list[tuple[int, int]] = []
        code: list[tuple[int, int]] = []
        cursor = 0
        for m in _FENCED_CODE_RE.finditer(text):
            if m.start() > cursor:
                prose.append((cursor, m.start()))
            code.append((m.start(), m.end()))
            cursor = m.end()
        if cursor < len(text):
            prose.append((cursor, len(text)))
        return prose, code

    def _extract_from_prose_segment(
        self,
        segment: str,
        base_offset: int,
        *,
        include_single_tokens: bool = True,
    ) -> list[tuple[str, str, tuple[int, int], str]]:
        """Extract ``(mention_norm, surface, (start, end), source_class)`` from prose."""
        found: list[tuple[str, str, tuple[int, int], str]] = []
        seen_span_norm: set[tuple[int, int, str]] = set()

        def _add(surface: str, rel_start: int, rel_end: int, source_class: str) -> None:
            norm = normalize_mention(surface)
            if not norm:
                return
            span = (base_offset + rel_start, base_offset + rel_end)
            key = (span[0], span[1], norm)
            if key in seen_span_norm:
                return
            seen_span_norm.add(key)
            found.append((norm, surface, span, source_class))

        # 1. Temporal dates & milestones.
        for m in _DATE_MONTH_FIRST_RE.finditer(segment):
            _add(m.group(0), m.start(), m.end(), "temporal_anchor")
        for m in _DATE_ISO_RE.finditer(segment):
            _add(m.group(0), m.start(), m.end(), "temporal_anchor")
        for m in _MILESTONE_RE.finditer(segment):
            _add(m.group(0), m.start(), m.end(), "temporal_anchor")

        # 2. Numeric quantities & metrics.
        for m in _QUANTITY_RE.finditer(segment):
            _add(m.group(0), m.start(), m.end(), "quantity_metric")

        # 3. Inline backticked code identifiers.
        for m in _INLINE_CODE_RE.finditer(segment):
            inner = m.group(1).strip()
            if inner and inner.lower() not in _CODE_BOILERPLATE:
                _add(inner, m.start(1), m.end(1), "code_identifier")

        # 4. Proper entities / technical product + version names.
        for m in _PROPER_ENTITY_RE.finditer(segment):
            surf = m.group(0).strip(" .,;:!?\"'()[]{}")
            if not surf:
                continue
            # Avoid extracting sentence-initial single stopwords ("Can", "How", "The", "I").
            low = surf.lower()
            if " " not in low and (low in _STOPWORDS or len(low) <= 1):
                continue
            _add(surf, m.start(), m.start() + len(surf), "proper_entity")

        # 5. CamelCase / snake_case identifiers in prose.
        for m in _CAMEL_OR_SNAKE_RE.finditer(segment):
            if m.group(0).lower() not in _CODE_BOILERPLATE:
                _add(m.group(0), m.start(), m.end(), "code_identifier")

        # 6. Contiguous content noun-phrase bigrams/trigrams + discriminative single nouns.
        word_matches = list(_WORD_SPAN_RE.finditer(segment))
        content_run: list[tuple[str, str, int, int]] = []

        def _flush_run() -> None:
            n = len(content_run)
            if n == 0:
                return
            for i in range(n):
                if include_single_tokens:
                    tok_norm, tok_surf, s0, e0 = content_run[i]
                    if len(tok_norm) >= 2 and tok_norm not in _STOPWORDS:
                        _add(tok_surf, s0, e0, "noun_phrase")
                if i + 1 < n:
                    s0 = content_run[i][2]
                    e1 = content_run[i + 1][3]
                    _add(segment[s0:e1], s0, e1, "noun_phrase")
                if i + 2 < n:
                    s0 = content_run[i][2]
                    e2 = content_run[i + 2][3]
                    _add(segment[s0:e2], s0, e2, "noun_phrase")
            content_run.clear()

        for idx, wm in enumerate(word_matches):
            raw_tok = wm.group(0)
            low_tok = raw_tok.lower().strip(".-_/")
            # Break NP run on sentence punctuation or large whitespace gaps.
            if content_run:
                gap = segment[content_run[-1][3] : wm.start()]
                if any(ch in gap for ch in (".", ",", ";", ":", "!", "?", "\n", "(", ")")):
                    _flush_run()
            if (
                not low_tok
                or low_tok in _STOPWORDS
                or (low_tok.isdigit() and len(low_tok) < 4)
                or len(low_tok) < 2
            ):
                _flush_run()
                continue
            tok_norm = lemmatize_token(low_tok) if low_tok.isalpha() else low_tok
            if tok_norm in _STOPWORDS:
                _flush_run()
                continue
            content_run.append((tok_norm, raw_tok, wm.start(), wm.end()))
            if len(content_run) >= 6:
                _flush_run()
        _flush_run()

        found.sort(key=lambda x: (x[2][0], -(x[2][1] - x[2][0]), x[0], x[3]))
        return found

    def _extract_from_code_segment(
        self, segment: str, base_offset: int
    ) -> list[tuple[str, str, tuple[int, int], str]]:
        """Extract ONLY discriminative symbols/identifiers from fenced code blocks."""
        found: list[tuple[str, str, tuple[int, int], str]] = []
        seen: set[tuple[int, str]] = set()
        for m in _CAMEL_OR_SNAKE_RE.finditer(segment):
            surf = m.group(0)
            low = surf.lower()
            if low in _CODE_BOILERPLATE or len(low) < 4:
                continue
            norm = normalize_mention(surf)
            if not norm or norm in _CODE_BOILERPLATE:
                continue
            span = (base_offset + m.start(), base_offset + m.end())
            if (span[0], norm) in seen:
                continue
            seen.add((span[0], norm))
            found.append((norm, surf, span, "code_identifier"))
            if len(found) >= 32:
                break
        return found

    def extract_episode_mentions(self, episode: RawEpisode) -> list[MentionOccurrence]:
        """Extract deterministic mentions with exact ``turn_id`` and verbatim ``char_span``."""
        occurrences: list[MentionOccurrence] = []
        for turn in episode.turns:
            # Find content start inside rendered turn substring so spans index into episode.text.
            rendered_slice = episode.text[turn.rendered_start : turn.rendered_end]
            # First extract explicit time_anchor prefix if present.
            if turn.time_anchor:
                anchor_pos = rendered_slice.find(turn.time_anchor)
                if anchor_pos >= 0:
                    norm_a = normalize_mention(turn.time_anchor)
                    if norm_a:
                        occurrences.append(
                            MentionOccurrence(
                                mention_norm=norm_a,
                                surface=turn.time_anchor,
                                episode_id=episode.episode_id,
                                episode_index=episode.episode_index,
                                turn_id=turn.message_id,
                                role=turn.role,
                                char_span=(
                                    turn.rendered_start + anchor_pos,
                                    turn.rendered_start + anchor_pos + len(turn.time_anchor),
                                ),
                                source_class="temporal_anchor",
                            )
                        )
            content_offset_in_rendered = rendered_slice.find(turn.content)
            content_base = (
                turn.rendered_start + content_offset_in_rendered
                if content_offset_in_rendered >= 0
                else turn.rendered_start
            )
            prose_spans, code_spans = self._split_prose_and_code(turn.content)
            for p_start, p_end in prose_spans:
                seg = turn.content[p_start:p_end]
                for norm, surf, span, scls in self._extract_from_prose_segment(
                    seg, content_base + p_start, include_single_tokens=True
                ):
                    occurrences.append(
                        MentionOccurrence(
                            mention_norm=norm,
                            surface=surf,
                            episode_id=episode.episode_id,
                            episode_index=episode.episode_index,
                            turn_id=turn.message_id,
                            role=turn.role,
                            char_span=span,
                            source_class=scls,
                        )
                    )
            for c_start, c_end in code_spans:
                seg = turn.content[c_start:c_end]
                for norm, surf, span, scls in self._extract_from_code_segment(
                    seg, content_base + c_start
                ):
                    occurrences.append(
                        MentionOccurrence(
                            mention_norm=norm,
                            surface=surf,
                            episode_id=episode.episode_id,
                            episode_index=episode.episode_index,
                            turn_id=turn.message_id,
                            role=turn.role,
                            char_span=span,
                            source_class=scls,
                        )
                    )
        occurrences.sort(
            key=lambda o: (o.char_span[0], -(o.char_span[1] - o.char_span[0]), o.mention_norm)
        )
        return occurrences

    def _extract_mentions_from_fragment(self, fragment: str, base_offset: int) -> list[QueryMention]:
        raw = self._extract_from_prose_segment(fragment, base_offset, include_single_tokens=True)
        # Keep deterministic order by start offset, preferring longer spans when tied.
        dedup: list[QueryMention] = []
        seen_norms: set[str] = set()
        for norm, surf, span, scls in raw:
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            is_generic = norm in _GENERIC_QUERY_FRAME_WORDS or all(
                w in _GENERIC_QUERY_FRAME_WORDS for w in norm.split(" ")
            )
            dedup.append(
                QueryMention(
                    surface=surf,
                    norm=norm,
                    char_span=span,
                    source_class=scls,
                    aliases=canonical_aliases_for(surf, norm),
                    is_generic_frame=is_generic,
                )
            )
        return dedup

    def parse_query(self, question: str) -> ParsedQuery:
        """Deterministically parse a query into released first-mention vs dep/alias anchors."""
        q = str(question or "").strip()
        mentions = self._extract_mentions_from_fragment(q, 0)

        # Released MGMem heuristic (intake-3024: src/mgmem/query_parser.py:L60-L76):
        # literally takes the first extracted mention as the query subject.
        first_mention_subj = mentions[0].norm if mentions else None

        # Paper §3.4 dependency / clause anchor extraction.
        clause_groups_raw: list[tuple[str, ...]] = []
        dep_anchors: list[str] = []

        def _non_generic_norms(frag: str, offset: int) -> list[str]:
            frag_m = self._extract_mentions_from_fragment(frag, offset)
            specific = [m.norm for m in frag_m if not m.is_generic_frame]
            return specific if specific else [m.norm for m in frag_m]

        # 1. Dual temporal / comparison clauses ("between <A> and <B>", "from <A> to <B>").
        is_dual_clause = False
        m_between = _BETWEEN_AND_RE.search(q) or _FROM_TO_RE.search(q)
        if m_between:
            grp_a = _non_generic_norms(m_between.group(1), m_between.start(1))
            grp_b = _non_generic_norms(m_between.group(2), m_between.start(2))
            if grp_a and grp_b:
                is_dual_clause = True
            if grp_a:
                clause_groups_raw.append(tuple(grp_a))
                dep_anchors.extend(grp_a[:3])
            if grp_b:
                clause_groups_raw.append(tuple(grp_b))
                dep_anchors.extend(grp_b[:3])

        # 2. Genitive / of-headed WH frames ("What is the <HEAD> of <OWNER>?").
        m_of = _OF_HEAD_RE.search(q)
        if m_of and not m_between:
            head_norms = _non_generic_norms(m_of.group(1), m_of.start(1))
            owner_norms = _non_generic_norms(m_of.group(2), m_of.start(2))
            if owner_norms:
                dep_anchors.extend(owner_norms[:3])
                clause_groups_raw.append(tuple(owner_norms))
            if head_norms:
                dep_anchors.extend(head_norms[:3])
                clause_groups_raw.append(tuple(head_norms))

        # 3. "When does/did <NSUBJ> ...?"
        m_when = _WHEN_NSUBJ_RE.search(q)
        if m_when and not dep_anchors:
            ns = _non_generic_norms(m_when.group(1), m_when.start(1))
            if ns:
                dep_anchors.extend(ns[:3])
                clause_groups_raw.append(tuple(ns))

        # 4. "How many <COUNT> did I ... <POBJ>?"
        m_hm = _HOW_MANY_RE.search(q)
        if m_hm and not m_between:
            cnt = _non_generic_norms(m_hm.group(1), m_hm.start(1))
            rest = _non_generic_norms(m_hm.group(2), m_hm.start(2))
            if rest:
                dep_anchors.extend(rest[:3])
                clause_groups_raw.append(tuple(rest))
            if cnt:
                dep_anchors.extend(cnt[:2])
                clause_groups_raw.append(tuple(cnt))

        # 5. Ordering topic ("order in which I brought up ... <TOPIC>").
        m_ord = _ORDER_TOPIC_RE.search(q)
        if m_ord:
            topic = _non_generic_norms(m_ord.group(1), m_ord.start(1))
            if topic:
                dep_anchors.extend(topic[:4])
                clause_groups_raw.append(tuple(topic))

        # 6. Contradiction / experience probe ("Have I worked with <OBJ>?").
        m_have = _HAVE_I_RE.search(q)
        if m_have:
            obj = _non_generic_norms(m_have.group(1), m_have.start(1))
            if obj:
                dep_anchors.extend(obj[:3])
                clause_groups_raw.append(tuple(obj))

        # Fallback / supplement: prioritize proper entities, temporal anchors, code IDs, and
        # multi-word non-generic noun phrases over generic single framing words.
        ranked_specific = sorted(
            (m for m in mentions if not m.is_generic_frame),
            key=lambda m: (
                0
                if m.source_class in ("proper_entity", "code_identifier", "temporal_anchor")
                else (1 if " " in m.norm else 2),
                -len(m.norm),
                m.char_span[0],
                m.norm,
            ),
        )
        for m in ranked_specific:
            if m.norm not in dep_anchors:
                dep_anchors.append(m.norm)
        if not dep_anchors and mentions:
            dep_anchors.append(mentions[0].norm)

        # Deduplicate dep_anchors preserving priority order.
        dedup_anchors: list[str] = []
        seen_a: set[str] = set()
        for a in dep_anchors:
            if a not in seen_a:
                seen_a.add(a)
                dedup_anchors.append(a)

        # Deduplicate clause groups.
        dedup_clauses: list[tuple[str, ...]] = []
        seen_cl: set[tuple[str, ...]] = set()
        for grp in clause_groups_raw:
            if grp and grp not in seen_cl:
                seen_cl.add(grp)
                dedup_clauses.append(grp)
        if not dedup_clauses and dedup_anchors:
            dedup_clauses.append(tuple(dedup_anchors[:5]))

        primary_dep = dedup_anchors[0] if dedup_anchors else None
        disagrees = (
            first_mention_subj is not None
            and primary_dep is not None
            and first_mention_subj != primary_dep
        )
        return ParsedQuery(
            raw_question=q,
            mentions=tuple(mentions),
            first_mention_subject=first_mention_subj,
            dep_subject_anchors=tuple(dedup_anchors[:8]),
            clause_groups=tuple(dedup_clauses),
            is_dual_clause=is_dual_clause,
            first_person_user_focus=bool(_FIRST_PERSON_RE.search(q)),
            is_temporal_query=bool(_TEMPORAL_CUE_RE.search(q)),
            is_ordering_query=bool(_ORDERING_CUE_RE.search(q)),
            is_update_or_contradiction_probe=bool(_UPDATE_CONTRADICTION_CUE_RE.search(q)),
            subject_disagrees_with_first_mention=disagrees,
        )


# ── incidence postings & mention co-occurrence graph index ───────────────────


def _char_word_features(text: str) -> Counter[str]:
    """Deterministic char-3gram + word-token feature bag for offline mention similarity."""
    feats: Counter[str] = Counter()
    norm = (text or "").lower().strip()
    if not norm:
        return feats
    for tok in _ALNUM_TOKEN_RE.findall(norm):
        lem = lemmatize_token(tok) if tok.isalpha() else tok
        feats[f"w:{lem}"] += 2
        padded = f"^{lem}$"
        if len(padded) >= 3:
            for i in range(len(padded) - 2):
                feats[f"c:{padded[i : i + 3]}"] += 1
    return feats


class ConversationIncidenceIndex:
    """Per-conversation inverted incidence postings + co-occurrence/alias graph.

    Strictly isolated to a single conversation (zero cross-conversation state).
    Tracks explicit per-stage build wall times via ``time.perf_counter``.
    """

    def __init__(
        self,
        episodes: Sequence[RawEpisode],
        parser: DeterministicCPUMentionParser,
        *,
        enable_reverse_backfill: bool = True,
        build_graph: bool = True,
        build_vectors: bool = True,
        max_cooccur_nodes_per_episode: int = 36,
        hub_df_fraction_cap: float = 0.35,
    ) -> None:
        self.conversation_id = episodes[0].conversation_id if episodes else ""
        self.episodes: tuple[RawEpisode, ...] = tuple(episodes)
        self.parser = parser
        self.n_episodes = len(self.episodes)
        self.stage_wall_ms: dict[str, float] = {}

        # Stage 1: Parse & extract mentions turn-by-turn.
        t_parse0 = time.perf_counter()
        postings: dict[str, list[MentionOccurrence]] = defaultdict(list)
        ep_mention_counts: list[dict[str, float]] = [defaultdict(float) for _ in range(self.n_episodes)]
        ep_mention_user_counts: list[dict[str, int]] = [defaultdict(int) for _ in range(self.n_episodes)]
        ep_mention_set: list[set[str]] = [set() for _ in range(self.n_episodes)]
        mention_surfaces: dict[str, str] = {}
        backfill_candidates: set[str] = set()

        for ep in self.episodes:
            occs = parser.extract_episode_mentions(ep)
            ep_idx = ep.episode_index
            for occ in occs:
                postings[occ.mention_norm].append(occ)
                ep_mention_set[ep_idx].add(occ.mention_norm)
                role_w = (
                    1.0
                    if occ.role == "user"
                    else (0.4 if occ.source_class == "code_identifier" else 0.65)
                )
                ep_mention_counts[ep_idx][occ.mention_norm] += role_w
                if occ.role == "user":
                    ep_mention_user_counts[ep_idx][occ.mention_norm] += 1
                if occ.mention_norm not in mention_surfaces:
                    mention_surfaces[occ.mention_norm] = occ.surface
                if occ.source_class in ("proper_entity", "temporal_anchor") and (
                    " " in occ.mention_norm or len(occ.mention_norm) >= 5
                ):
                    backfill_candidates.add(occ.mention_norm)
        self.stage_wall_ms["parse_extract_wall_ms"] = round(
            (time.perf_counter() - t_parse0) * 1000.0, 4
        )

        # Stage 2: Deterministic reverse lexical backfill (fixing intake-3024 hash-order bug).
        t_bf0 = time.perf_counter()
        backfill_added = 0
        if enable_reverse_backfill and backfill_candidates:
            # Strict deterministic ordering: (-len(norm), norm) — never set iteration order!
            sorted_vocab = sorted(backfill_candidates, key=lambda s: (-len(s), s))
            # Cap candidate backfill patterns to high-specificity terms (len >= 5, non-generic)
            # and batch compile regexes for fast deterministic CPU scan.
            filtered_vocab = [
                v
                for v in sorted_vocab
                if len(v) >= 5 and v not in _GENERIC_QUERY_FRAME_WORDS
            ][:256]
            if filtered_vocab:
                batch_patterns: list[re.Pattern[str]] = []
                batch_size = 64
                for start in range(0, len(filtered_vocab), batch_size):
                    chunk = filtered_vocab[start : start + batch_size]
                    pat = re.compile(
                        r"\b(?:" + "|".join(re.escape(term) for term in chunk) + r")\b",
                        re.IGNORECASE,
                    )
                    batch_patterns.append(pat)

                for ep in self.episodes:
                    ep_idx = ep.episode_index
                    existing = ep_mention_set[ep_idx]
                    for turn in ep.turns:
                        rendered_slice = ep.text[turn.rendered_start : turn.rendered_end]
                        c_off = rendered_slice.find(turn.content)
                        c_base = turn.rendered_start + c_off if c_off >= 0 else turn.rendered_start
                        prose_spans, _ = parser._split_prose_and_code(turn.content)
                        for p_start, p_end in prose_spans:
                            seg = turn.content[p_start:p_end]
                            for pat in batch_patterns:
                                for m in pat.finditer(seg):
                                    norm = normalize_mention(m.group(0))
                                    if not norm or norm in existing:
                                        continue
                                    occ = MentionOccurrence(
                                        mention_norm=norm,
                                        surface=m.group(0),
                                        episode_id=ep.episode_id,
                                        episode_index=ep_idx,
                                        turn_id=turn.message_id,
                                        role=turn.role,
                                        char_span=(
                                            c_base + p_start + m.start(),
                                            c_base + p_start + m.end(),
                                        ),
                                        source_class="reverse_backfill",
                                    )
                                    postings[norm].append(occ)
                                    existing.add(norm)
                                    ep_mention_counts[ep_idx][norm] += (
                                        0.9 if turn.role == "user" else 0.55
                                    )
                                    if turn.role == "user":
                                        ep_mention_user_counts[ep_idx][norm] += 1
                                    backfill_added += 1
        self.backfill_occurrences_added = backfill_added
        self.stage_wall_ms["backfill_wall_ms"] = round((time.perf_counter() - t_bf0) * 1000.0, 4)

        # Stage 3: Postings finalization, IDF tables, alias index, co-occurrence graphs,
        # and deterministic L2-normalized TF-IDF mention matrix for offline CPU bridging.
        t_gv0 = time.perf_counter()
        self.postings: dict[str, tuple[MentionOccurrence, ...]] = {
            k: tuple(sorted(v, key=lambda o: (o.episode_index, o.char_span[0], o.turn_id)))
            for k, v in sorted(postings.items())
        }
        self.mention_vocab: tuple[str, ...] = tuple(self.postings.keys())
        self.mention_to_idx: dict[str, int] = {m: i for i, m in enumerate(self.mention_vocab)}
        self.ep_mention_counts: tuple[dict[str, float], ...] = tuple(
            dict(d) for d in ep_mention_counts
        )
        self.ep_mention_user_counts: tuple[dict[str, int], ...] = tuple(
            dict(d) for d in ep_mention_user_counts
        )

        # Episode postings & IDF (both standard BM25 IDF and MGMem sqrt-IDF).
        self.mention_episodes: dict[str, tuple[int, ...]] = {}
        self.mention_df: dict[str, int] = {}
        self.mention_sqrt_idf: dict[str, float] = {}
        for m, occs in self.postings.items():
            eps = tuple(sorted({o.episode_index for o in occs}))
            self.mention_episodes[m] = eps
            df = len(eps)
            self.mention_df[m] = df
            raw_idf = math.log((self.n_episodes + 1.0) / (df + 0.5)) + 0.25
            self.mention_sqrt_idf[m] = math.sqrt(max(0.05, raw_idf))

        # Canonical alias postings: alias -> sorted list of indexed mention_norms.
        alias_to_mentions: dict[str, set[str]] = defaultdict(set)
        self.mention_aliases: dict[str, tuple[str, ...]] = {}
        for m in self.mention_vocab:
            surf = mention_surfaces.get(m, m)
            al = canonical_aliases_for(surf, m)
            self.mention_aliases[m] = al
            alias_to_mentions[m].add(m)
            for a in al:
                alias_to_mentions[a].add(m)
        self.alias_postings: dict[str, tuple[str, ...]] = {
            a: tuple(sorted(ms)) for a, ms in sorted(alias_to_mentions.items())
        }

        # Build raw co-occurrence adjacency (for released first_mention_heuristic)
        # and hub/alias-gated co-occurrence adjacency (for dep_alias_gated_edges).
        self.raw_cooccur_adj: dict[str, tuple[tuple[str, int], ...]] = {}
        self.gated_adj: dict[str, tuple[tuple[str, float], ...]] = {}
        if build_graph:
            raw_cooccur: dict[str, Counter[str]] = defaultdict(Counter)
            max_hub_df = max(2, int(math.ceil(hub_df_fraction_cap * self.n_episodes)))
            for ep_idx in range(self.n_episodes):
                # Deterministically select top-K highest-IDF mentions in this episode.
                ep_ms = sorted(
                    ep_mention_set[ep_idx],
                    key=lambda m: (-self.mention_sqrt_idf[m], m),
                )[:max_cooccur_nodes_per_episode]
                k = len(ep_ms)
                for i in range(k):
                    u = ep_ms[i]
                    for j in range(i + 1, k):
                        v = ep_ms[j]
                        raw_cooccur[u][v] += 1
                        raw_cooccur[v][u] += 1

            self.raw_cooccur_adj = {
                u: tuple(sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0])))
                for u, nbrs in raw_cooccur.items()
            }

            gated_edges: dict[str, dict[str, float]] = defaultdict(dict)
            for u, nbrs in raw_cooccur.items():
                df_u = self.mention_df[u]
                if df_u > max_hub_df:
                    continue
                for v, cnt in nbrs.items():
                    df_v = self.mention_df[v]
                    if df_v > max_hub_df:
                        continue
                    pmi_like = (
                        cnt
                        * math.sqrt(self.mention_sqrt_idf[u] * self.mention_sqrt_idf[v])
                        / math.sqrt(float(df_u * df_v))
                    )
                    if pmi_like >= 0.15:
                        gated_edges[u][v] = round(min(1.0, pmi_like), 6)

            # Inject verified alias-equivalence edges (high conductance across sessions).
            for _alias, members in self.alias_postings.items():
                if len(members) < 2 or len(members) > 12:
                    continue
                for i in range(len(members)):
                    u = members[i]
                    for j in range(i + 1, len(members)):
                        v = members[j]
                        prev = gated_edges[u].get(v, 0.0)
                        gated_edges[u][v] = max(prev, 0.85)
                        gated_edges[v][u] = max(gated_edges[v].get(u, 0.0), 0.85)

            self.gated_adj = {
                u: tuple(sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0])))
                for u, nbrs in gated_edges.items()
            }

        # Offline deterministic TF-IDF mention matrix (char-3gram + word features, L2-normalized)
        # for MGMem's dense-bridge cosine similarity (sim_floor=0.45) on CPU.
        from scipy import sparse

        self._feat_vocab: dict[str, int] = {}
        self._feat_idf = np.zeros(0, dtype=np.float32)
        self._mention_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        if build_vectors and self.mention_vocab:
            feat_df: Counter[str] = Counter()
            mention_feats: list[Counter[str]] = []
            for m in self.mention_vocab:
                f = _char_word_features(m)
                mention_feats.append(f)
                feat_df.update(f.keys())
            self._feat_vocab = {
                feat: idx for idx, feat in enumerate(sorted(feat_df.keys()))
            }
            n_m = len(self.mention_vocab)
            n_f = len(self._feat_vocab)
            self._feat_idf = np.zeros(n_f, dtype=np.float32)
            for feat, idx in self._feat_vocab.items():
                self._feat_idf[idx] = float(math.log((n_m + 1.0) / (feat_df[feat] + 1.0)) + 1.0)

            rows_i: list[int] = []
            cols_j: list[int] = []
            vals_v: list[float] = []
            for row_idx, f in enumerate(mention_feats):
                if not f:
                    continue
                sq_sum = 0.0
                local_entries: list[tuple[int, float]] = []
                for feat, cnt in f.items():
                    col = self._feat_vocab[feat]
                    w = (1.0 + math.log(cnt)) * float(self._feat_idf[col])
                    local_entries.append((col, w))
                    sq_sum += w * w
                inv_norm = 1.0 / math.sqrt(sq_sum) if sq_sum > 0 else 0.0
                for col, w in local_entries:
                    rows_i.append(row_idx)
                    cols_j.append(col)
                    vals_v.append(w * inv_norm)

            self._mention_matrix = sparse.csr_matrix(
                (
                    np.asarray(vals_v, dtype=np.float32),
                    (np.asarray(rows_i, dtype=np.int32), np.asarray(cols_j, dtype=np.int32)),
                ),
                shape=(n_m, n_f),
                dtype=np.float32,
            )
        self.stage_wall_ms["graph_vector_wall_ms"] = round(
            (time.perf_counter() - t_gv0) * 1000.0, 4
        )
        self.stage_wall_ms["total_index_build_wall_ms"] = round(
            self.stage_wall_ms["parse_extract_wall_ms"]
            + self.stage_wall_ms["backfill_wall_ms"]
            + self.stage_wall_ms["graph_vector_wall_ms"],
            4,
        )

    def whole_pool_similarities(self, query_mention: str) -> np.ndarray:
        """Compute cosine similarities between ``query_mention`` and ALL indexed mentions."""
        n_m = len(self.mention_vocab)
        if n_m == 0 or not self._feat_vocab:
            return np.zeros(n_m, dtype=np.float32)
        feats = _char_word_features(query_mention)
        cols: list[int] = []
        vals: list[float] = []
        sq_sum = 0.0
        for feat, cnt in feats.items():
            col = self._feat_vocab.get(feat)
            if col is None:
                continue
            w = (1.0 + math.log(cnt)) * float(self._feat_idf[col])
            cols.append(col)
            vals.append(w)
            sq_sum += w * w
        if sq_sum <= 0.0:
            return np.zeros(n_m, dtype=np.float32)
        from scipy import sparse

        inv_norm = 1.0 / math.sqrt(sq_sum)
        q_vec = sparse.csr_matrix(
            (
                np.asarray([v * inv_norm for v in vals], dtype=np.float32),
                (np.zeros(len(cols), dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(1, len(self._feat_vocab)),
            dtype=np.float32,
        )
        sims = (self._mention_matrix @ q_vec.T).toarray().ravel()
        return sims


# ── strict matched-budget packer & verbatim provenance verifier ──────────────


def pack_episodes_under_token_cap(
    *,
    arm_id: str,
    conversation_id: str,
    question_id: str,
    episodes: Sequence[RawEpisode],
    ranked_indices: Sequence[int],
    scores_by_index: Mapping[int, float],
    token_cap: int,
    query_wall_ms: float,
    matched_mentions_by_ep: Mapping[int, Sequence[str]] | None = None,
    bridge_edges_by_ep: Mapping[int, Sequence[str]] | None = None,
    chronological_output: bool = True,
    diagnostics: Mapping[str, Any] | None = None,
) -> RetrievalResult:
    """Pack whole verbatim raw episodes under ``token_cap`` and verify provenance."""
    if token_cap <= 0:
        raise ValueError(f"token_cap must be > 0, got {token_cap}")

    selected: list[tuple[int, int]] = []  # (episode_index, retrieval_rank_0based)
    used_tokens = 0
    seen: set[int] = set()
    for rank_i, ep_idx in enumerate(ranked_indices):
        if ep_idx in seen:
            continue
        seen.add(ep_idx)
        ep = episodes[ep_idx]
        if used_tokens + ep.token_count <= token_cap:
            selected.append((ep_idx, rank_i))
            used_tokens += ep.token_count

    if chronological_output:
        selected.sort(key=lambda pair: pair[0])

    hits: list[RetrievedEpisodeHit] = []
    total_chars = 0
    for ep_idx, r_rank in selected:
        ep = episodes[ep_idx]
        # Strict verbatim provenance invariant: exact episode text & digest match.
        if _sha256_text(ep.text) != ep.text_sha256:
            raise AssertionError(f"{arm_id} {question_id}: verbatim SHA-256 drift on {ep.episode_id}")
        if ep.conversation_id != str(conversation_id):
            raise AssertionError(
                f"{arm_id} {question_id}: cross-conversation leak {ep.episode_id} into {conversation_id}"
            )
        total_chars += ep.char_count
        hits.append(
            RetrievedEpisodeHit(
                episode_id=ep.episode_id,
                episode_index=ep.episode_index,
                session_index=ep.session_index,
                message_ids=ep.message_ids,
                time_anchor=ep.time_anchor,
                text=ep.text,
                text_sha256=ep.text_sha256,
                token_count=ep.token_count,
                score=round(float(scores_by_index.get(ep_idx, 0.0)), 6),
                retrieval_rank=r_rank,
                matched_mentions=tuple(sorted(set((matched_mentions_by_ep or {}).get(ep_idx, ())))),
                bridge_edges=tuple(sorted(set((bridge_edges_by_ep or {}).get(ep_idx, ())))),
            )
        )

    if used_tokens > token_cap:
        raise AssertionError(f"{arm_id} {question_id}: token_cap violated ({used_tokens} > {token_cap})")

    return RetrievalResult(
        arm_id=arm_id,
        conversation_id=str(conversation_id),
        question_id=question_id,
        token_cap=token_cap,
        hits=tuple(hits),
        all_episode_scores={int(k): float(v) for k, v in scores_by_index.items()},
        ranked_episode_indices=tuple(ranked_indices),
        context_chars=total_chars,
        context_tokens=used_tokens,
        query_wall_ms=round(query_wall_ms, 4),
        diagnostics=dict(diagnostics or {}),
    )


# ── retrieval arm implementations ────────────────────────────────────────────


class RetrievalArm:
    """Base protocol for matched-budget raw-episode retrieval arms."""

    arm_id: str = "base"

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        raise NotImplementedError

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        raise NotImplementedError


class LexicalBM25Arm(RetrievalArm):
    """Incumbent lexical baseline: Okapi BM25 (k1=1.5, b=0.75) over identical raw episodes."""

    arm_id = "lexical_bm25"

    def __init__(self) -> None:
        self._episodes: dict[str, tuple[RawEpisode, ...]] = {}
        self._bm25: dict[str, bmr.BM25PairChunkRetriever] = {}

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        eps = tuple(episodes)
        self._episodes[cid] = eps
        self._bm25[cid] = bmr.BM25PairChunkRetriever({cid: [e.text for e in eps]})
        return {"episodes_indexed": len(eps)}

    def rank_scores(self, conversation_id: str, question_text: str) -> tuple[list[int], dict[int, float]]:
        cid = str(conversation_id)
        scores_list = self._bm25[cid].scores(question_text, cid)
        scores_map = {i: float(s) for i, s in enumerate(scores_list) if s > 0.0}
        ranked = sorted(scores_map.keys(), key=lambda i: (-scores_map[i], i))
        return ranked, scores_map

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        ranked, scores_map = self.rank_scores(conversation_id, question_text)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=conversation_id,
            question_id=question_id,
            episodes=self._episodes[str(conversation_id)],
            ranked_indices=ranked,
            scores_by_index=scores_map,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
        )


class IncumbentTraceFTS5Arm(RetrievalArm):
    """Incumbent production memory surface: orchestrator SQLite+FTS5 bm25 relevance."""

    arm_id = "incumbent_trace_fts5"

    def __init__(self, orchestrator_root: Path | str | None = None) -> None:
        self._orchestrator_root = orchestrator_root
        self._episodes: dict[str, tuple[RawEpisode, ...]] = {}
        self._retrievers: dict[str, bmr.TracePairChunkRetriever] = {}

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        eps = tuple(episodes)
        self._episodes[cid] = eps
        self._retrievers[cid] = bmr.TracePairChunkRetriever(
            {cid: [e.text for e in eps]},
            store_id=f"mem-raw-ep-{cid}",
            orchestrator_root=self._orchestrator_root,
        )
        return {"episodes_indexed": len(eps)}

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        from tulving_trace_retriever import fts_query

        cid = str(conversation_id)
        eps = self._episodes[cid]
        tr = self._retrievers[cid]
        t0 = time.perf_counter()
        query = fts_query(question_text)
        ranked: list[int] = []
        scores_map: dict[int, float] = {}
        if query:
            rows = tr._navigation.search_records(
                query,
                db_path=tr.db_path,
                limit=len(eps),
                order="relevance",
                source=bmr.TRACE_SOURCE,
                session_id=cid,
            )
            for rank_i, row in enumerate(rows):
                ep_idx = int(row["source_line"])
                if ep_idx not in scores_map:
                    ranked.append(ep_idx)
                    scores_map[ep_idx] = 1.0 / float(rank_i + 1)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=eps,
            ranked_indices=ranked,
            scores_by_index=scores_map,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
        )


class RawFullContextArm(RetrievalArm):
    """Raw/full-context control under the exact same ``token_cap`` (recency suffix).

    Matches ``epyc-orchestrator/src/graph/compaction.py:_cap_index_input`` newest-tail
    windowing while preserving whole verbatim raw episodes in chronological order.
    Also records uncapped full-conversation tokens in diagnostics.
    """

    arm_id = "raw_full_context"

    def __init__(self) -> None:
        self._episodes: dict[str, tuple[RawEpisode, ...]] = {}

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        eps = tuple(episodes)
        self._episodes[cid] = eps
        return {
            "episodes_indexed": len(eps),
            "uncapped_full_context_tokens": sum(e.token_count for e in eps),
        }

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        cid = str(conversation_id)
        eps = self._episodes[cid]
        t0 = time.perf_counter()
        # Walk backwards from newest raw episode to pack the newest contiguous window.
        selected_indices: list[int] = []
        used = 0
        for ep_idx in range(len(eps) - 1, -1, -1):
            tok = eps[ep_idx].token_count
            if used + tok <= token_cap:
                selected_indices.append(ep_idx)
                used += tok
            else:
                # Contiguous recency suffix stops at first episode that overflows cap.
                break
        scores_map = {
            ep_idx: float(ep_idx + 1) / float(max(1, len(eps))) for ep_idx in selected_indices
        }
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=eps,
            ranked_indices=selected_indices,
            scores_by_index=scores_map,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
            chronological_output=True,
            diagnostics={
                "uncapped_full_context_tokens": sum(e.token_count for e in eps),
                "truncation_mode": "newest_contiguous_raw_episodes",
            },
        )


class ExactMentionPostingsArm(RetrievalArm):
    """Deterministic CPU parser + exact normalized mention incidence postings (no bridging)."""

    arm_id = "exact_mention_postings"

    def __init__(
        self,
        parser: DeterministicCPUMentionParser,
        shared_indexes: dict[str, ConversationIncidenceIndex] | None = None,
    ) -> None:
        self.parser = parser
        self._shared_indexes = shared_indexes if shared_indexes is not None else {}

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        if cid not in self._shared_indexes:
            self._shared_indexes[cid] = ConversationIncidenceIndex(
                episodes,
                self.parser,
                build_graph=False,
                build_vectors=False,
            )
        idx = self._shared_indexes[cid]
        return {
            "episodes_indexed": idx.n_episodes,
            "unique_mentions": len(idx.mention_vocab),
            "backfill_occurrences_added": idx.backfill_occurrences_added,
            **idx.stage_wall_ms,
        }

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        cid = str(conversation_id)
        idx = self._shared_indexes[cid]
        t0 = time.perf_counter()
        parsed = self.parser.parse_query(question_text)
        ep_scores: dict[int, float] = defaultdict(float)
        ep_matches: dict[int, list[str]] = defaultdict(list)

        for qm in parsed.mentions:
            m = qm.norm
            if m not in idx.mention_episodes:
                continue
            sq_idf = idx.mention_sqrt_idf[m]
            phrase_bonus = 1.35 if " " in m else 1.0
            class_bonus = (
                1.25 if qm.source_class in ("proper_entity", "temporal_anchor", "code_identifier") else 1.0
            )
            for ep_idx in idx.mention_episodes[m]:
                tf_w = idx.ep_mention_counts[ep_idx].get(m, 1.0)
                ep_scores[ep_idx] += sq_idf * phrase_bonus * class_bonus * (1.0 + math.log1p(tf_w))
                ep_matches[ep_idx].append(m)

        ranked = sorted(ep_scores.keys(), key=lambda i: (-ep_scores[i], i))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=idx.episodes,
            ranked_indices=ranked,
            scores_by_index=ep_scores,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
            matched_mentions_by_ep=ep_matches,
            diagnostics={
                "query_mentions_count": len(parsed.mentions),
                "exact_hits_count": sum(1 for m in parsed.mentions if m.norm in idx.mention_episodes),
            },
        )


class FirstMentionHeuristicArm(RetrievalArm):
    """Released MGMem heuristic (``intake-3024``): first extracted mention as subject.

    Replicates the three tracked public-release behaviors (``67c53a2``):
    1. First extracted mention in query is taken as the subject (no dependency parse).
    2. Whole-pool cosine similarity is computed over ALL conversation mentions BEFORE
       applying subject-local ego priority (top-3 ego candidates, top-5 bridges, 0.45 floor).
    3. Short queries (``<= 2`` mentions) bridge exact hits unconditionally.
    """

    arm_id = "first_mention_heuristic"

    def __init__(
        self,
        parser: DeterministicCPUMentionParser,
        shared_indexes: dict[str, ConversationIncidenceIndex] | None = None,
        *,
        sim_floor: float = 0.45,
        max_ego_candidates: int = 3,
        top_bridge_nodes: int = 5,
    ) -> None:
        self.parser = parser
        self._shared_indexes = shared_indexes if shared_indexes is not None else {}
        self.sim_floor = sim_floor
        self.max_ego_candidates = max_ego_candidates
        self.top_bridge_nodes = top_bridge_nodes

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        if cid not in self._shared_indexes:
            self._shared_indexes[cid] = ConversationIncidenceIndex(
                episodes,
                self.parser,
                build_graph=True,
                build_vectors=True,
            )
        idx = self._shared_indexes[cid]
        return {
            "episodes_indexed": idx.n_episodes,
            "unique_mentions": len(idx.mention_vocab),
            **idx.stage_wall_ms,
        }

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        cid = str(conversation_id)
        idx = self._shared_indexes[cid]
        t0 = time.perf_counter()
        parsed = self.parser.parse_query(question_text)

        ep_scores: dict[int, float] = defaultdict(float)
        ep_matches: dict[int, list[str]] = defaultdict(list)
        ep_bridges: dict[int, list[str]] = defaultdict(list)

        # Stage 1: Exact hits.
        resolved: set[str] = set()
        for qm in parsed.mentions:
            m = qm.norm
            if m in idx.mention_episodes:
                resolved.add(m)
                sq_idf = idx.mention_sqrt_idf[m]
                phrase_bonus = 1.3 if " " in m else 1.0
                for ep_idx in idx.mention_episodes[m]:
                    tf_w = idx.ep_mention_counts[ep_idx].get(m, 1.0)
                    ep_scores[ep_idx] += sq_idf * phrase_bonus * (1.0 + math.log1p(tf_w))
                    ep_matches[ep_idx].append(m)

        # Stage 2 (released MGMem heuristic): first extracted mention as subject.
        subj = parsed.first_mention_subject
        ego_pool: set[str] = set()
        if subj and subj in idx.raw_cooccur_adj:
            for nbr, _cnt in idx.raw_cooccur_adj[subj]:
                ego_pool.add(nbr)

        # Released behavior: bridge unresolved mentions AND bridge exact hits on short queries (<=2).
        short_query = len(parsed.mentions) <= 2
        to_bridge = [
            qm.norm for qm in parsed.mentions if short_query or (qm.norm not in resolved)
        ]

        bridges_fired = 0
        for qm_norm in to_bridge:
            sims = idx.whole_pool_similarities(qm_norm)
            if sims.size == 0:
                continue
            cand_indices = np.flatnonzero(sims >= self.sim_floor)
            if cand_indices.size == 0:
                continue
            # Sort deterministically by (-sim, mention_norm).
            scored_cands = sorted(
                ((float(sims[i]), idx.mention_vocab[int(i)]) for i in cand_indices),
                key=lambda pair: (-pair[0], pair[1]),
            )
            ego_chosen: list[tuple[float, str, bool]] = []
            global_chosen: list[tuple[float, str, bool]] = []
            for sim_val, m_cand in scored_cands:
                if m_cand == qm_norm:
                    continue
                if m_cand in ego_pool and len(ego_chosen) < self.max_ego_candidates:
                    ego_chosen.append((sim_val, m_cand, True))
                elif len(global_chosen) < self.top_bridge_nodes:
                    global_chosen.append((sim_val, m_cand, False))
                if (
                    len(ego_chosen) >= self.max_ego_candidates
                    and len(global_chosen) >= self.top_bridge_nodes
                ):
                    break

            selected_bridges = (ego_chosen + global_chosen)[: self.top_bridge_nodes]
            for sim_val, m_cand, is_ego in selected_bridges:
                bridges_fired += 1
                bridge_w = 0.65 if is_ego else 0.45
                sq_idf = idx.mention_sqrt_idf[m_cand]
                edge_tag = f"{qm_norm}->{'ego:' if is_ego else 'global:'}{m_cand}"
                for ep_idx in idx.mention_episodes[m_cand]:
                    tf_w = idx.ep_mention_counts[ep_idx].get(m_cand, 1.0)
                    ep_scores[ep_idx] += bridge_w * sim_val * sq_idf * (1.0 + 0.5 * math.log1p(tf_w))
                    ep_bridges[ep_idx].append(edge_tag)

        ranked = sorted(ep_scores.keys(), key=lambda i: (-ep_scores[i], i))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=idx.episodes,
            ranked_indices=ranked,
            scores_by_index=ep_scores,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
            matched_mentions_by_ep=ep_matches,
            bridge_edges_by_ep=ep_bridges,
            diagnostics={
                "first_mention_subject": subj,
                "dep_primary_subject": (
                    parsed.dep_subject_anchors[0] if parsed.dep_subject_anchors else None
                ),
                "subject_disagrees_with_dep": parsed.subject_disagrees_with_first_mention,
                "short_query_bridge_override": short_query,
                "bridges_fired": bridges_fired,
            },
        )


class DepAliasGatedEdgesArm(RetrievalArm):
    """Paper §3.4 dependency/alias-gated multi-hop incidence graph retrieval arm.

    Key differences from ``first_mention_heuristic``:
    1. Syntactic dependency/clause subject anchor extraction (excludes generic framing
       words when domain mentions exist; preserves dual clauses for temporal/comparison).
    2. Verified canonical alias equivalence lookup (dates, ordinals, version-stripped
       entities, CamelCase/snake_case splits, domain-general abbreviations).
    3. Hub-degree & PMI-gated co-occurrence graph + high-conductance alias edges for
       bounded 2-hop cross-session linking.
    4. Stage-2 bridging fires ONLY for unresolved mentions or under-covered anchors,
       prioritizing dependency-anchor gated ego neighbors + clause-coverage diversity.
    """

    arm_id = "dep_alias_gated_edges"

    def __init__(
        self,
        parser: DeterministicCPUMentionParser,
        shared_indexes: dict[str, ConversationIncidenceIndex] | None = None,
        *,
        sim_floor: float = 0.42,
        max_ego_candidates: int = 3,
        top_bridge_nodes: int = 5,
    ) -> None:
        self.parser = parser
        self._shared_indexes = shared_indexes if shared_indexes is not None else {}
        self.sim_floor = sim_floor
        self.max_ego_candidates = max_ego_candidates
        self.top_bridge_nodes = top_bridge_nodes

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        if cid not in self._shared_indexes:
            self._shared_indexes[cid] = ConversationIncidenceIndex(
                episodes,
                self.parser,
                build_graph=True,
                build_vectors=True,
            )
        idx = self._shared_indexes[cid]
        return {
            "episodes_indexed": idx.n_episodes,
            "unique_mentions": len(idx.mention_vocab),
            "gated_graph_nodes": len(idx.gated_adj),
            "gated_graph_edges": sum(len(v) for v in idx.gated_adj.values()) // 2,
            **idx.stage_wall_ms,
        }

    def rank_scores(
        self, conversation_id: str, question_text: str
    ) -> tuple[
        list[int],
        dict[int, float],
        dict[int, list[str]],
        dict[int, list[str]],
        dict[str, Any],
    ]:
        cid = str(conversation_id)
        idx = self._shared_indexes[cid]
        parsed = self.parser.parse_query(question_text)

        ep_scores: dict[int, float] = defaultdict(float)
        ep_matches: dict[int, list[str]] = defaultdict(list)
        ep_bridges: dict[int, list[str]] = defaultdict(list)
        clause_ep_scores: list[dict[int, float]] = [
            defaultdict(float) for _ in range(len(parsed.clause_groups))
        ]
        mention_to_clauses: dict[str, list[int]] = defaultdict(list)
        for cl_i, cl_grp in enumerate(parsed.clause_groups):
            for cm in cl_grp:
                mention_to_clauses[cm].append(cl_i)

        dep_anchor_set = set(parsed.dep_subject_anchors)
        user_boost = 1.15 if parsed.first_person_user_focus else 1.0

        # Stage 1: Exact normalized mention + verified canonical alias postings.
        resolved: set[str] = set()
        seed_indexed_anchors: list[str] = []
        alias_hits = 0

        for qm in parsed.mentions:
            m = qm.norm
            is_anchor = m in dep_anchor_set
            frame_scale = 0.65 if (qm.is_generic_frame and dep_anchor_set) else 1.0
            anchor_scale = 1.25 if is_anchor else 1.0
            phrase_scale = 1.35 if " " in m else 1.0
            class_scale = (
                1.25
                if qm.source_class in ("proper_entity", "temporal_anchor", "code_identifier")
                else 1.0
            )
            base_mult = frame_scale * anchor_scale * phrase_scale * class_scale

            # 1a. Exact posting hit.
            if m in idx.mention_episodes:
                resolved.add(m)
                if is_anchor:
                    seed_indexed_anchors.append(m)
                sq_idf = idx.mention_sqrt_idf[m]
                for ep_idx in idx.mention_episodes[m]:
                    tf_w = idx.ep_mention_counts[ep_idx].get(m, 1.0)
                    u_mul = user_boost if idx.ep_mention_user_counts[ep_idx].get(m, 0) > 0 else 1.0
                    delta = base_mult * u_mul * sq_idf * (1.0 + math.log1p(tf_w))
                    ep_scores[ep_idx] += delta
                    ep_matches[ep_idx].append(m)
                    for cl_i in mention_to_clauses.get(m, ()):
                        clause_ep_scores[cl_i][ep_idx] += delta

            # 1b. Verified canonical alias postings hit (dates, ordinals, version-stripped, splits).
            alias_targets: set[str] = set()
            for al in qm.aliases:
                for target in idx.alias_postings.get(al, ()):
                    if target != m:
                        alias_targets.add(target)
            # Rank alias targets by IDF descending and bound expansion to prevent hub fanout.
            top_alias_targets = sorted(
                alias_targets, key=lambda t: (-idx.mention_sqrt_idf[t], t)
            )[:6]
            for target in top_alias_targets:
                alias_hits += 1
                resolved.add(m)
                if is_anchor and m not in idx.mention_episodes:
                    seed_indexed_anchors.append(target)
                sq_idf = idx.mention_sqrt_idf[target]
                alias_w = 0.85 if m not in idx.mention_episodes else 0.45
                for ep_idx in idx.mention_episodes[target]:
                    tf_w = idx.ep_mention_counts[ep_idx].get(target, 1.0)
                    u_mul = (
                        user_boost if idx.ep_mention_user_counts[ep_idx].get(target, 0) > 0 else 1.0
                    )
                    delta = alias_w * base_mult * u_mul * sq_idf * (1.0 + math.log1p(tf_w))
                    ep_scores[ep_idx] += delta
                    ep_bridges[ep_idx].append(f"{m}=alias=>{target}")
                    for cl_i in mention_to_clauses.get(m, ()):
                        clause_ep_scores[cl_i][ep_idx] += delta

        # Build dependency-anchor gated ego neighborhood (1-hop gated + alias edges).
        dep_ego_weights: dict[str, float] = {}
        for anchor in sorted(set(seed_indexed_anchors)):
            for nbr, edge_w in idx.gated_adj.get(anchor, ()):
                if nbr not in dep_ego_weights or edge_w > dep_ego_weights[nbr]:
                    dep_ego_weights[nbr] = edge_w

        # Stage 2 (paper §3.4 faithful): bridge ONLY unresolved non-generic mentions.
        unresolved = [
            qm for qm in parsed.mentions if qm.norm not in resolved and not qm.is_generic_frame
        ]
        bridges_fired = 0
        for qm in unresolved:
            sims = idx.whole_pool_similarities(qm.norm)
            if sims.size == 0:
                continue
            cand_indices = np.flatnonzero(sims >= self.sim_floor)
            if cand_indices.size == 0:
                continue
            scored_cands = sorted(
                ((float(sims[i]), idx.mention_vocab[int(i)]) for i in cand_indices),
                key=lambda pair: (-pair[0], pair[1]),
            )
            ego_chosen: list[tuple[float, str, float]] = []
            global_chosen: list[tuple[float, str, float]] = []
            for sim_val, m_cand in scored_cands:
                if m_cand == qm.norm:
                    continue
                if m_cand in dep_ego_weights and len(ego_chosen) < self.max_ego_candidates:
                    ego_chosen.append((sim_val, m_cand, dep_ego_weights[m_cand]))
                elif len(global_chosen) < self.top_bridge_nodes:
                    global_chosen.append((sim_val, m_cand, 0.0))
                if (
                    len(ego_chosen) >= self.max_ego_candidates
                    and len(global_chosen) >= self.top_bridge_nodes
                ):
                    break

            for sim_val, m_cand, ego_w in (ego_chosen + global_chosen)[: self.top_bridge_nodes]:
                bridges_fired += 1
                is_ego = ego_w > 0.0
                bridge_w = (0.75 * (0.6 + 0.4 * ego_w)) if is_ego else 0.45
                sq_idf = idx.mention_sqrt_idf[m_cand]
                tag = f"{qm.norm}->{'dep_ego:' if is_ego else 'global:'}{m_cand}"
                for ep_idx in idx.mention_episodes[m_cand]:
                    tf_w = idx.ep_mention_counts[ep_idx].get(m_cand, 1.0)
                    delta = bridge_w * sim_val * sq_idf * (1.0 + 0.5 * math.log1p(tf_w))
                    ep_scores[ep_idx] += delta
                    ep_bridges[ep_idx].append(tag)
                    for cl_i in mention_to_clauses.get(qm.norm, ()):
                        clause_ep_scores[cl_i][ep_idx] += delta

        # Stage 3: Bounded gated 2-hop propagation ONLY when coverage is sparse or query
        # has unresolved mentions, strictly limited to top-3 highest-IDF anchors and
        # high-conductance gated/alias edges (prevents hub/noise dilution).
        hop2_edges_used = 0
        if len(ep_scores) < 8 or unresolved:
            top_anchors = sorted(
                set(seed_indexed_anchors),
                key=lambda a: (-idx.mention_sqrt_idf.get(a, 0.0), a),
            )[:3]
            for anchor in top_anchors:
                if idx.mention_df.get(anchor, 0) > max(3, int(0.20 * idx.n_episodes)):
                    continue
                for nbr, edge_w in idx.gated_adj.get(anchor, ())[:3]:
                    if edge_w < 0.45 or nbr in resolved:
                        continue
                    hop2_edges_used += 1
                    sq_idf = idx.mention_sqrt_idf[nbr]
                    for ep_idx in idx.mention_episodes[nbr]:
                        ep_scores[ep_idx] += 0.15 * edge_w * sq_idf
                        ep_bridges[ep_idx].append(f"{anchor}=hop2=>{nbr}")

        # Stage 4: Dual-clause coverage lift ONLY for genuine dual-event/comparison queries
        # ("between <event1> and <event2>" or "from <event1> to <event2>").
        if parsed.is_dual_clause and len(clause_ep_scores) >= 2:
            nonempty_clauses = [c for c in clause_ep_scores[:2] if c]
            if len(nonempty_clauses) == 2:
                max_overall = max(ep_scores.values()) if ep_scores else 1.0
                for cl_map in nonempty_clauses:
                    cl_top = sorted(cl_map.keys(), key=lambda i: (-cl_map[i], i))[:2]
                    for rank_pos, ep_idx in enumerate(cl_top):
                        ep_scores[ep_idx] += (0.15 / (rank_pos + 1)) * max_overall

        ranked = sorted(ep_scores.keys(), key=lambda i: (-ep_scores[i], i))
        diag = {
            "dep_subject_anchors": list(parsed.dep_subject_anchors),
            "first_mention_subject": parsed.first_mention_subject,
            "subject_disagrees_with_first_mention": parsed.subject_disagrees_with_first_mention,
            "clause_groups_count": len(parsed.clause_groups),
            "alias_hits": alias_hits,
            "bridges_fired": bridges_fired,
            "hop2_edges_used": hop2_edges_used,
        }
        return ranked, dict(ep_scores), ep_matches, ep_bridges, diag

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        cid = str(conversation_id)
        idx = self._shared_indexes[cid]
        t0 = time.perf_counter()
        ranked, scores_map, ep_matches, ep_bridges, diag = self.rank_scores(cid, question_text)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=idx.episodes,
            ranked_indices=ranked,
            scores_by_index=scores_map,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
            matched_mentions_by_ep=ep_matches,
            bridge_edges_by_ep=ep_bridges,
            diagnostics=diag,
        )


class HybridLexicalIncidenceArm(RetrievalArm):
    """Parameter-free RRF (``k=60``) fusion of ``lexical_bm25`` and ``dep_alias_gated_edges``."""

    arm_id = "hybrid_lexical_incidence"

    def __init__(
        self,
        lexical_arm: LexicalBM25Arm,
        incidence_arm: DepAliasGatedEdgesArm,
        *,
        rrf_k: int = 60,
        weight_lexical: float = 0.5,
        weight_incidence: float = 0.5,
    ) -> None:
        self.lexical_arm = lexical_arm
        self.incidence_arm = incidence_arm
        self.rrf_k = int(rrf_k)
        self.weight_lexical = float(weight_lexical)
        self.weight_incidence = float(weight_incidence)
        self._episodes: dict[str, tuple[RawEpisode, ...]] = {}

    def build_conversation(self, conversation_id: str, episodes: Sequence[RawEpisode]) -> dict[str, Any]:
        cid = str(conversation_id)
        self._episodes[cid] = tuple(episodes)
        lex_meta = self.lexical_arm.build_conversation(cid, episodes)
        inc_meta = self.incidence_arm.build_conversation(cid, episodes)
        return {
            "episodes_indexed": len(episodes),
            "lexical_build": lex_meta,
            "incidence_build": inc_meta,
        }

    def retrieve(
        self,
        *,
        conversation_id: str,
        question_id: str,
        question_text: str,
        token_cap: int,
    ) -> RetrievalResult:
        cid = str(conversation_id)
        eps = self._episodes[cid]
        t0 = time.perf_counter()
        lex_ranked, lex_scores = self.lexical_arm.rank_scores(cid, question_text)
        inc_ranked, inc_scores, ep_matches, ep_bridges, inc_diag = self.incidence_arm.rank_scores(
            cid, question_text
        )

        lex_rank_map = {ep_idx: r for r, ep_idx in enumerate(lex_ranked)}
        inc_rank_map = {ep_idx: r for r, ep_idx in enumerate(inc_ranked)}
        cand_eps = sorted(set(lex_rank_map) | set(inc_rank_map))
        fused_scores: dict[int, float] = {}
        for ep_idx in cand_eps:
            s = 0.0
            if ep_idx in lex_rank_map:
                s += self.weight_lexical / float(self.rrf_k + lex_rank_map[ep_idx] + 1)
            if ep_idx in inc_rank_map:
                s += self.weight_incidence / float(self.rrf_k + inc_rank_map[ep_idx] + 1)
            fused_scores[ep_idx] = s

        ranked = sorted(
            cand_eps,
            key=lambda i: (
                -fused_scores[i],
                -lex_scores.get(i, 0.0),
                -inc_scores.get(i, 0.0),
                i,
            ),
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pack_episodes_under_token_cap(
            arm_id=self.arm_id,
            conversation_id=cid,
            question_id=question_id,
            episodes=eps,
            ranked_indices=ranked,
            scores_by_index=fused_scores,
            token_cap=token_cap,
            query_wall_ms=wall_ms,
            matched_mentions_by_ep=ep_matches,
            bridge_edges_by_ep=ep_bridges,
            diagnostics={
                "rrf_k": self.rrf_k,
                "weight_lexical": self.weight_lexical,
                "weight_incidence": self.weight_incidence,
                "lexical_candidates": len(lex_ranked),
                "incidence_candidates": len(inc_ranked),
                "subject_disagrees_with_first_mention": inc_diag.get(
                    "subject_disagrees_with_first_mention"
                ),
            },
        )


# ── evaluation: recall, temporal/order failures, missed-evidence breakdown ───


def _tercile_bucket(ep_idx: int, total_eps: int) -> str:
    if total_eps <= 0:
        return "early_third"
    frac = ep_idx / float(max(1, total_eps))
    if frac < (1.0 / 3.0):
        return "early_third"
    if frac < (2.0 / 3.0):
        return "middle_third"
    return "late_third"


def _evaluate_temporal_and_contradiction(
    gold: GoldEvidence, result: RetrievalResult
) -> dict[str, Any]:
    """Classify temporal, ordering, update, and contradiction retrieval errors."""
    retrieved_ids = {h.episode_id for h in result.hits}
    retrieved_list = [h.episode_id for h in result.hits]
    ep_id_to_rank = {h.episode_id: h.retrieval_rank for h in result.hits}
    ep_id_to_index = {h.episode_id: h.episode_index for h in result.hits}

    chron_violation = any(
        result.hits[i].episode_index > result.hits[i + 1].episode_index
        for i in range(len(result.hits) - 1)
    )

    out: dict[str, Any] = {
        "is_temporal_update_ability": gold.ability in TEMPORAL_UPDATE_ABILITIES,
        "temporal_order_failed": False,
        "temporal_failure_reason": None,
        "chronological_emission_violation": chron_violation,
        "knowledge_update_state": None,
        "knowledge_update_rank_stale_above_updated": None,
        "temporal_reasoning_state": None,
        "event_ordering_state": None,
        "event_ordering_rank_inversion": None,
        "contradiction_state": None,
    }

    if not gold.is_evaluable:
        return out

    if gold.ability == "knowledge_update":
        orig = set(gold.structured_groups.get("original_info", ()))
        upd = set(gold.structured_groups.get("updated_info", ()))
        got_orig = bool(orig & retrieved_ids)
        got_upd = bool(upd & retrieved_ids)
        if got_upd and got_orig:
            out["knowledge_update_state"] = "both_retrieved"
            min_orig_rank = min(ep_id_to_rank[e] for e in (orig & retrieved_ids))
            min_upd_rank = min(ep_id_to_rank[e] for e in (upd & retrieved_ids))
            out["knowledge_update_rank_stale_above_updated"] = min_orig_rank < min_upd_rank
        elif got_upd and not got_orig:
            out["knowledge_update_state"] = "updated_only_ok"
            out["knowledge_update_rank_stale_above_updated"] = False
        elif got_orig and not got_upd:
            out["knowledge_update_state"] = "stale_only_failure"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "knowledge_update_stale_only"
            out["knowledge_update_rank_stale_above_updated"] = True
        else:
            out["knowledge_update_state"] = "neither_retrieved"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "knowledge_update_missing_both"
            out["knowledge_update_rank_stale_above_updated"] = False

    elif gold.ability == "temporal_reasoning":
        e1 = set(gold.structured_groups.get("first_event", ()))
        e2 = set(gold.structured_groups.get("second_event", ()))
        got_e1 = bool(e1 & retrieved_ids)
        got_e2 = bool(e2 & retrieved_ids)
        if got_e1 and got_e2:
            out["temporal_reasoning_state"] = "both_anchors_retrieved"
        elif got_e1 and not got_e2:
            out["temporal_reasoning_state"] = "missing_second_event"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "temporal_missing_second_event"
        elif got_e2 and not got_e1:
            out["temporal_reasoning_state"] = "missing_first_event"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "temporal_missing_first_event"
        else:
            out["temporal_reasoning_state"] = "missing_both_events"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "temporal_missing_both_events"

    elif gold.ability == "event_ordering":
        gold_set = set(gold.gold_episode_ids)
        hits_in_gold = [eid for eid in retrieved_list if eid in gold_set]
        all_found = gold_set <= retrieved_ids
        if all_found and not chron_violation:
            out["event_ordering_state"] = "complete_sequence_chronological"
        elif all_found and chron_violation:
            out["event_ordering_state"] = "chronological_order_violated"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "event_ordering_chronological_violation"
        elif hits_in_gold:
            out["event_ordering_state"] = "incomplete_sequence"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "event_ordering_incomplete_sequence"
        else:
            out["event_ordering_state"] = "zero_events_retrieved"
            out["temporal_order_failed"] = True
            out["temporal_failure_reason"] = "event_ordering_zero_events"

        # Pre-sort relevance-rank inversion diagnostic over retrieved gold events.
        if len(hits_in_gold) >= 2:
            by_rank = sorted(hits_in_gold, key=lambda eid: ep_id_to_rank[eid])
            chron_indices_in_rank_order = [ep_id_to_index[eid] for eid in by_rank]
            inverted = any(
                chron_indices_in_rank_order[i] > chron_indices_in_rank_order[i + 1]
                for i in range(len(chron_indices_in_rank_order) - 1)
            )
            out["event_ordering_rank_inversion"] = inverted

    elif gold.ability == "contradiction_resolution":
        s1 = set(gold.structured_groups.get("first_statement", ()))
        s2 = set(gold.structured_groups.get("second_statement", ()))
        got_s1 = bool(s1 & retrieved_ids)
        got_s2 = bool(s2 & retrieved_ids)
        if got_s1 and got_s2:
            out["contradiction_state"] = "both_statements_retrieved"
        elif got_s1 or got_s2:
            out["contradiction_state"] = "one_sided_only"
        else:
            out["contradiction_state"] = "neither_statement_retrieved"

    if chron_violation and gold.ability in TEMPORAL_UPDATE_ABILITIES:
        out["temporal_order_failed"] = True
        out["temporal_failure_reason"] = out["temporal_failure_reason"] or "chronological_violation"

    return out


def evaluate_arm_on_split(
    *,
    arm: RetrievalArm,
    split_name: str,
    conversation_ids: Sequence[str],
    episodes_by_conv: Mapping[str, Sequence[RawEpisode]],
    gold_by_conv: Mapping[str, Sequence[GoldEvidence]],
    token_cap: int,
    verify_determinism_sample: int = 40,
) -> dict[str, Any]:
    """Build per-conversation indexes and evaluate one arm across a pinned split."""
    conv_list = [str(c) for c in conversation_ids]

    # 1. Externally timed per-conversation build.
    build_per_conv_ms: dict[str, float] = {}
    build_meta_by_conv: dict[str, dict[str, Any]] = {}
    t_build_total0 = time.perf_counter()
    for cid in conv_list:
        t_c0 = time.perf_counter()
        meta = arm.build_conversation(cid, episodes_by_conv[cid])
        c_ms = (time.perf_counter() - t_c0) * 1000.0
        build_per_conv_ms[cid] = round(c_ms, 4)
        build_meta_by_conv[cid] = dict(meta)
    total_build_wall_ms = (time.perf_counter() - t_build_total0) * 1000.0

    # Aggregate stage timings if the arm exposes them.
    stage_totals: dict[str, float] = defaultdict(float)
    for meta in build_meta_by_conv.values():
        for k in (
            "parse_extract_wall_ms",
            "backfill_wall_ms",
            "graph_vector_wall_ms",
            "total_index_build_wall_ms",
        ):
            if k in meta and isinstance(meta[k], (int, float)):
                stage_totals[k] += float(meta[k])

    # 2. Externally timed query execution across all scheduled questions.
    all_questions: list[GoldEvidence] = []
    for cid in conv_list:
        all_questions.extend(gold_by_conv[cid])

    results: list[tuple[GoldEvidence, RetrievalResult]] = []
    external_query_ms: list[float] = []
    t_q_total0 = time.perf_counter()
    for gold in all_questions:
        t_q0 = time.perf_counter()
        res = arm.retrieve(
            conversation_id=gold.conversation_id,
            question_id=gold.question_id,
            question_text=gold.question_text,
            token_cap=token_cap,
        )
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        external_query_ms.append(q_ms)
        results.append((gold, res))
    total_query_wall_ms = (time.perf_counter() - t_q_total0) * 1000.0

    # 3. Determinism verification on deterministic sample of queries.
    nondeterministic_queries = 0
    step = max(1, len(all_questions) // max(1, verify_determinism_sample))
    for idx_q in range(0, len(all_questions), step):
        gold, first_res = results[idx_q]
        second_res = arm.retrieve(
            conversation_id=gold.conversation_id,
            question_id=gold.question_id,
            question_text=gold.question_text,
            token_cap=token_cap,
        )
        first_ids = tuple(h.episode_id for h in first_res.hits)
        second_ids = tuple(h.episode_id for h in second_res.hits)
        first_shas = tuple(h.text_sha256 for h in first_res.hits)
        second_shas = tuple(h.text_sha256 for h in second_res.hits)
        if first_ids != second_ids or first_shas != second_shas:
            nondeterministic_queries += 1

    # 4. Compute full denominator accounting, recall, temporal failures, and missed breakdown.
    total_q = len(results)
    abst_q = sum(1 for g, _ in results if g.is_abstention)
    empty_non_abst_q = sum(1 for g, _ in results if (not g.is_abstention) and (not g.is_evaluable))
    eval_pairs = [(g, r) for g, r in results if g.is_evaluable]
    n_eval = len(eval_pairs)

    all_gold_hits = 0
    any_gold_hits = 0
    frac_recalls: list[float] = []

    by_ability_eval: dict[str, list[dict[str, Any]]] = defaultdict(list)
    temporal_total = 0
    temporal_failures = 0
    chron_violations = 0
    ku_states: Counter[str] = Counter()
    ku_rank_stale_above = 0
    ku_rank_both_count = 0
    tr_states: Counter[str] = Counter()
    eo_states: Counter[str] = Counter()
    eo_rank_inversions = 0
    eo_rank_checkable = 0
    cr_states: Counter[str] = Counter()

    missed_cause_counts: Counter[str] = Counter()
    missed_tercile_counts: Counter[str] = Counter()
    missed_spread_counts: Counter[str] = Counter()
    missed_role_counts: Counter[str] = Counter()
    missed_by_ability: Counter[str] = Counter()
    total_gold_ep_instances = 0
    retrieved_gold_ep_instances = 0
    missed_gold_ep_instances = 0

    verbatim_ok = 0
    valid_id_ok = 0
    total_returned_eps = 0
    cross_conv_leaks = 0
    budget_violations = 0

    context_chars_list: list[int] = []
    context_tokens_list: list[int] = []
    episodes_returned_list: list[int] = []
    uncapped_tokens_list: list[int] = []
    subject_disagree_count = 0
    subject_checked_count = 0

    per_question_records: list[dict[str, Any]] = []

    for gold, res in results:
        eps_conv = episodes_by_conv[gold.conversation_id]
        ep_by_id = {e.episode_id: e for e in eps_conv}
        context_chars_list.append(res.context_chars)
        context_tokens_list.append(res.context_tokens)
        episodes_returned_list.append(len(res.hits))
        if res.context_tokens > token_cap:
            budget_violations += 1
        if "uncapped_full_context_tokens" in res.diagnostics:
            uncapped_tokens_list.append(int(res.diagnostics["uncapped_full_context_tokens"]))
        if "subject_disagrees_with_first_mention" in res.diagnostics:
            subject_checked_count += 1
            if res.diagnostics["subject_disagrees_with_first_mention"]:
                subject_disagree_count += 1
        elif "subject_disagrees_with_dep" in res.diagnostics:
            subject_checked_count += 1
            if res.diagnostics["subject_disagrees_with_dep"]:
                subject_disagree_count += 1

        for hit in res.hits:
            total_returned_eps += 1
            src_ep = ep_by_id.get(hit.episode_id)
            if src_ep is not None:
                valid_id_ok += 1
                if hit.text == src_ep.text and hit.text_sha256 == src_ep.text_sha256:
                    verbatim_ok += 1
            else:
                cross_conv_leaks += 1

        retrieved_ep_ids = [h.episode_id for h in res.hits]
        retrieved_ep_set = set(retrieved_ep_ids)
        retrieved_msg_ids = sorted({mid for h in res.hits for mid in h.message_ids})

        temp_info = _evaluate_temporal_and_contradiction(gold, res)
        if temp_info["chronological_emission_violation"]:
            chron_violations += 1

        missed_ids: list[str] = []
        all_hit: bool | None = None
        any_hit: bool | None = None
        ep_recall: float | None = None

        if gold.is_evaluable:
            gold_set = set(gold.gold_episode_ids)
            hit_gold = gold_set & retrieved_ep_set
            missed_ids = [eid for eid in gold.gold_episode_ids if eid not in retrieved_ep_set]
            all_hit = len(hit_gold) == len(gold_set)
            any_hit = len(hit_gold) > 0
            ep_recall = len(hit_gold) / float(len(gold_set))

            if all_hit:
                all_gold_hits += 1
            if any_hit:
                any_gold_hits += 1
            frac_recalls.append(ep_recall)

            total_gold_ep_instances += len(gold_set)
            retrieved_gold_ep_instances += len(hit_gold)
            missed_gold_ep_instances += len(missed_ids)

            by_ability_eval[gold.ability].append(
                {
                    "all_gold_hit": all_hit,
                    "any_gold_hit": any_hit,
                    "ep_recall": ep_recall,
                    "temporal_failed": temp_info["temporal_order_failed"],
                }
            )

            if temp_info["is_temporal_update_ability"]:
                temporal_total += 1
                if temp_info["temporal_order_failed"]:
                    temporal_failures += 1
            if temp_info["knowledge_update_state"] is not None:
                ku_states[temp_info["knowledge_update_state"]] += 1
                if temp_info["knowledge_update_state"] == "both_retrieved":
                    ku_rank_both_count += 1
                    if temp_info["knowledge_update_rank_stale_above_updated"]:
                        ku_rank_stale_above += 1
            if temp_info["temporal_reasoning_state"] is not None:
                tr_states[temp_info["temporal_reasoning_state"]] += 1
            if temp_info["event_ordering_state"] is not None:
                eo_states[temp_info["event_ordering_state"]] += 1
                if temp_info["event_ordering_rank_inversion"] is not None:
                    eo_rank_checkable += 1
                    if temp_info["event_ordering_rank_inversion"]:
                        eo_rank_inversions += 1
            if temp_info["contradiction_state"] is not None:
                cr_states[temp_info["contradiction_state"]] += 1

            # Classify every missed gold episode.
            spread_label = (
                "single_episode_gold"
                if len(gold.gold_episode_ids) == 1
                else (
                    "multi_episode_cross_session"
                    if len(gold.gold_session_indices) >= 2
                    else "multi_episode_same_session"
                )
            )
            role_label = (
                "assistant_involved_gold"
                if "assistant" in gold.gold_roles
                else "user_only_gold"
            )
            for m_eid in missed_ids:
                m_ep = ep_by_id[m_eid]
                missed_by_ability[gold.ability] += 1
                missed_tercile_counts[_tercile_bucket(m_ep.episode_index, len(eps_conv))] += 1
                missed_spread_counts[spread_label] += 1
                missed_role_counts[role_label] += 1
                if m_ep.token_count > token_cap:
                    missed_cause_counts["exceeded_single_episode_cap"] += 1
                elif arm.arm_id == "raw_full_context":
                    missed_cause_counts["outside_recency_window"] += 1
                elif res.all_episode_scores.get(m_ep.episode_index, 0.0) <= 0.0:
                    missed_cause_counts["zero_score_unmatched"] += 1
                else:
                    missed_cause_counts["ranked_below_token_cap"] += 1

        per_question_records.append(
            {
                "question_id": gold.question_id,
                "conversation_id": gold.conversation_id,
                "ability": gold.ability,
                "is_evaluable": gold.is_evaluable,
                "gold_episode_ids": list(gold.gold_episode_ids),
                "retrieved_episode_ids": retrieved_ep_ids,
                "retrieved_message_ids_count": len(retrieved_msg_ids),
                "context_tokens": res.context_tokens,
                "context_chars": res.context_chars,
                "all_gold_hit": all_hit,
                "any_gold_hit": any_hit,
                "gold_episode_recall": _round_opt(ep_recall, 4),
                "missed_episode_ids": missed_ids,
                "temporal_order_failed": (
                    temp_info["temporal_order_failed"]
                    if temp_info["is_temporal_update_ability"]
                    else None
                ),
                "temporal_failure_reason": temp_info["temporal_failure_reason"],
            }
        )

    # Per-ability summary + P-MEMEVAL-1 ratified core macro folds.
    per_ability_summary: dict[str, dict[str, Any]] = {}
    for ab in bs.BEAM_ABILITIES:
        rows_ab = by_ability_eval.get(ab, [])
        sched_ab = sum(1 for g, _ in results if g.ability == ab)
        if not rows_ab:
            per_ability_summary[ab] = {
                "scheduled_questions": sched_ab,
                "evaluable_questions": 0,
                "all_gold_recall": None,
                "any_gold_recall": None,
                "mean_gold_episode_recall": None,
            }
            continue
        per_ability_summary[ab] = {
            "scheduled_questions": sched_ab,
            "evaluable_questions": len(rows_ab),
            "all_gold_recall": round(sum(1 for r in rows_ab if r["all_gold_hit"]) / len(rows_ab), 6),
            "any_gold_recall": round(sum(1 for r in rows_ab if r["any_gold_hit"]) / len(rows_ab), 6),
            "mean_gold_episode_recall": round(
                sum(float(r["ep_recall"]) for r in rows_ab) / len(rows_ab), 6
            ),
            **(
                {
                    "temporal_order_failure_rate": round(
                        sum(1 for r in rows_ab if r["temporal_failed"]) / len(rows_ab), 6
                    )
                }
                if ab in TEMPORAL_UPDATE_ABILITIES
                else {}
            ),
        }

    def _macro_all_gold(abilities: Sequence[str]) -> float | None:
        vals = [
            per_ability_summary[a]["all_gold_recall"]
            for a in abilities
            if per_ability_summary.get(a, {}).get("all_gold_recall") is not None
        ]
        return round(sum(vals) / len(vals), 6) if vals else None

    ku_total = sum(ku_states.values())
    tr_total = sum(tr_states.values())
    eo_total = sum(eo_states.values())
    cr_total = sum(cr_states.values())

    mean_ctx_chars = sum(context_chars_list) / float(total_q) if total_q else 0.0
    mean_ctx_tokens = sum(context_tokens_list) / float(total_q) if total_q else 0.0
    max_ctx_tokens = max(context_tokens_list) if context_tokens_list else 0

    return {
        "arm_id": arm.arm_id,
        "split_name": split_name,
        "token_cap": token_cap,
        "denominators": {
            "conversations": len(conv_list),
            "total_questions": total_q,
            "abstention_questions_excluded": abst_q,
            "empty_source_chat_ids_non_abstention": empty_non_abst_q,
            "gold_evaluable_questions": n_eval,
            "temporal_update_questions": temporal_total,
            "total_gold_episode_instances": total_gold_ep_instances,
        },
        "recall": {
            "all_gold_recall": round(all_gold_hits / float(n_eval), 6) if n_eval else None,
            "all_gold_hits": all_gold_hits,
            "any_gold_recall": round(any_gold_hits / float(n_eval), 6) if n_eval else None,
            "any_gold_hits": any_gold_hits,
            "mean_gold_episode_recall": (
                round(sum(frac_recalls) / float(len(frac_recalls)), 6) if frac_recalls else None
            ),
            "discriminating_core_5_all_gold_recall": _macro_all_gold(bcr.DISCRIMINATING_CORE_5),
            "discriminating_core_6_all_gold_recall": _macro_all_gold(bcr.DISCRIMINATING_CORE_6),
            "non_abstention_9_all_gold_recall": _macro_all_gold(bcr.NON_ABSTENTION_9),
        },
        "temporal_and_order_errors": {
            "temporal_order_failure_rate": (
                round(temporal_failures / float(temporal_total), 6) if temporal_total else None
            ),
            "temporal_order_failures": temporal_failures,
            "temporal_order_total": temporal_total,
            "chronological_emission_violations": chron_violations,
            "knowledge_update": {
                "total": ku_total,
                "states": dict(sorted(ku_states.items())),
                "stale_only_failure_rate": (
                    round(ku_states.get("stale_only_failure", 0) / float(ku_total), 6)
                    if ku_total
                    else None
                ),
                "missing_updated_info_rate": (
                    round(
                        (
                            ku_states.get("stale_only_failure", 0)
                            + ku_states.get("neither_retrieved", 0)
                        )
                        / float(ku_total),
                        6,
                    )
                    if ku_total
                    else None
                ),
                "rank_stale_above_updated_when_both_rate": (
                    round(ku_rank_stale_above / float(ku_rank_both_count), 6)
                    if ku_rank_both_count
                    else None
                ),
            },
            "temporal_reasoning": {
                "total": tr_total,
                "states": dict(sorted(tr_states.items())),
                "missing_anchor_rate": (
                    round(
                        (tr_total - tr_states.get("both_anchors_retrieved", 0)) / float(tr_total),
                        6,
                    )
                    if tr_total
                    else None
                ),
            },
            "event_ordering": {
                "total": eo_total,
                "states": dict(sorted(eo_states.items())),
                "incomplete_sequence_rate": (
                    round(
                        (eo_total - eo_states.get("complete_sequence_chronological", 0))
                        / float(eo_total),
                        6,
                    )
                    if eo_total
                    else None
                ),
                "pre_sort_rank_inversion_rate": (
                    round(eo_rank_inversions / float(eo_rank_checkable), 6)
                    if eo_rank_checkable
                    else None
                ),
                "pre_sort_rank_checkable_count": eo_rank_checkable,
            },
            "contradiction_resolution": {
                "total": cr_total,
                "states": dict(sorted(cr_states.items())),
                "one_sided_failure_rate": (
                    round(cr_states.get("one_sided_only", 0) / float(cr_total), 6)
                    if cr_total
                    else None
                ),
            },
        },
        "missed_evidence_breakdown": {
            "total_gold_episode_instances": total_gold_ep_instances,
            "retrieved_gold_episode_instances": retrieved_gold_ep_instances,
            "missed_gold_episode_instances": missed_gold_ep_instances,
            "gold_episode_miss_rate": (
                round(missed_gold_ep_instances / float(total_gold_ep_instances), 6)
                if total_gold_ep_instances
                else None
            ),
            "by_cause": dict(sorted(missed_cause_counts.items())),
            "by_temporal_tercile": dict(sorted(missed_tercile_counts.items())),
            "by_gold_spread": dict(sorted(missed_spread_counts.items())),
            "by_turn_role": dict(sorted(missed_role_counts.items())),
            "by_ability": dict(sorted(missed_by_ability.items())),
        },
        "per_ability": per_ability_summary,
        "cost_and_wall_time": {
            "build_wall_ms_total": round(total_build_wall_ms, 4),
            "build_wall_ms_per_conversation": (
                round(total_build_wall_ms / float(len(conv_list)), 4) if conv_list else 0.0
            ),
            "build_wall_ms_by_conversation": build_per_conv_ms,
            "build_stage_wall_ms_totals": {k: round(v, 4) for k, v in sorted(stage_totals.items())},
            "query_wall_ms_total": round(total_query_wall_ms, 4),
            "query_wall_ms_mean": (
                round(sum(external_query_ms) / float(len(external_query_ms)), 4)
                if external_query_ms
                else 0.0
            ),
            "query_wall_ms_p50": round(_percentile(external_query_ms, 0.50), 4),
            "query_wall_ms_p95": round(_percentile(external_query_ms, 0.95), 4),
            "query_wall_ms_max": round(max(external_query_ms), 4) if external_query_ms else 0.0,
            "mean_context_chars": round(mean_ctx_chars, 2),
            "max_context_chars": max(context_chars_list) if context_chars_list else 0,
            "mean_context_tokens": round(mean_ctx_tokens, 2),
            "p95_context_tokens": round(_percentile(context_tokens_list, 0.95), 2),
            "max_context_tokens": max_ctx_tokens,
            "token_cap_utilization_rate": round(mean_ctx_tokens / float(token_cap), 6),
            "mean_episodes_returned": (
                round(sum(episodes_returned_list) / float(total_q), 4) if total_q else 0.0
            ),
            **(
                {
                    "uncapped_full_context_mean_tokens": round(
                        sum(uncapped_tokens_list) / float(len(uncapped_tokens_list)), 2
                    ),
                    "uncapped_vs_cap_cost_ratio": round(
                        (sum(uncapped_tokens_list) / float(len(uncapped_tokens_list)))
                        / float(token_cap),
                        4,
                    ),
                }
                if uncapped_tokens_list
                else {}
            ),
        },
        "provenance_and_contract_audit": {
            "total_returned_episodes": total_returned_eps,
            "valid_episode_id_rate": (
                round(valid_id_ok / float(total_returned_eps), 6) if total_returned_eps else 1.0
            ),
            "verbatim_text_match_rate": (
                round(verbatim_ok / float(total_returned_eps), 6) if total_returned_eps else 1.0
            ),
            "cross_conversation_leaks": cross_conv_leaks,
            "budget_violations": budget_violations,
            "nondeterministic_queries": nondeterministic_queries,
            "subject_drift_vs_first_mention": (
                {
                    "checked_queries": subject_checked_count,
                    "disagree_queries": subject_disagree_count,
                    "disagree_rate": round(
                        subject_disagree_count / float(subject_checked_count), 6
                    ),
                }
                if subject_checked_count
                else None
            ),
        },
        "per_question_provenance": per_question_records,
    }


# ── promotion decision gate (held-out locked ONLY) ───────────────────────────


def evaluate_promotion_dispositions(
    *,
    held_out_arms: Mapping[str, Mapping[str, Any]],
    partition_leakage_passed: bool,
    token_cap: int,
    policy: Mapping[str, Any] = DEFAULT_PROMOTION_POLICY,
) -> dict[str, Any]:
    """Compute explicit ``PROMOTE`` vs ``DO_NOT_PROMOTE`` dispositions strictly on held-out.

    Promotes a candidate arm ONLY if:
    1. Partition leakage audit passed AND zero contract/budget/provenance/determinism defects.
    2. Held-out ``all_gold_recall`` improves over the best incumbent by at least
       ``min_held_out_all_gold_recall_gain`` AND neither ``discriminating_core_5`` recall
       nor ``temporal_order_failure_rate`` regresses beyond pre-declared bounds.
    3. All cost ceilings (matched token cap, token ratio vs incumbent, query p95 ms,
       build ms/conversation) are satisfied.
    """
    present_incumbents = [a for a in INCUMBENT_ARM_IDS if a in held_out_arms]
    if not present_incumbents:
        raise ValueError("at least one incumbent arm (lexical_bm25) is required for promotion check")

    # Determine best incumbent reference by held-out all_gold_recall (deterministic tie-break).
    best_inc_id = max(
        present_incumbents,
        key=lambda a: (float(held_out_arms[a]["recall"]["all_gold_recall"] or 0.0), a),
    )
    best_inc = held_out_arms[best_inc_id]
    inc_all_gold = float(best_inc["recall"]["all_gold_recall"] or 0.0)
    inc_core5 = float(best_inc["recall"]["discriminating_core_5_all_gold_recall"] or 0.0)
    inc_temp_fail = float(
        best_inc["temporal_and_order_errors"]["temporal_order_failure_rate"] or 0.0
    )
    inc_mean_tokens = float(best_inc["cost_and_wall_time"]["mean_context_tokens"] or 1.0)

    min_gain = float(policy["min_held_out_all_gold_recall_gain"])
    max_core5_reg = float(policy["max_core5_recall_regression"])
    max_temp_reg = float(policy["max_temporal_failure_regression"])
    max_tok_ratio = float(policy["max_mean_context_token_ratio_vs_incumbent"])
    max_q_p95 = float(policy["max_query_p95_wall_ms"])
    max_b_conv = float(policy["max_build_wall_ms_per_conversation"])

    per_arm: dict[str, dict[str, Any]] = {}
    promoted_arms: list[str] = []

    for arm_id, rep in held_out_arms.items():
        if arm_id in INCUMBENT_ARM_IDS:
            per_arm[arm_id] = {
                "arm_id": arm_id,
                "role": "incumbent_baseline",
                "disposition": "INCUMBENT_REFERENCE",
                "is_best_incumbent": arm_id == best_inc_id,
                "held_out_all_gold_recall": rep["recall"]["all_gold_recall"],
                "held_out_core5_all_gold_recall": rep["recall"][
                    "discriminating_core_5_all_gold_recall"
                ],
                "held_out_temporal_order_failure_rate": rep["temporal_and_order_errors"][
                    "temporal_order_failure_rate"
                ],
            }
            continue

        all_gold = float(rep["recall"]["all_gold_recall"] or 0.0)
        core5 = float(rep["recall"]["discriminating_core_5_all_gold_recall"] or 0.0)
        temp_fail = float(
            rep["temporal_and_order_errors"]["temporal_order_failure_rate"] or 0.0
        )
        cost = rep["cost_and_wall_time"]
        audit = rep["provenance_and_contract_audit"]

        delta_all_gold = round(all_gold - inc_all_gold, 6)
        delta_core5 = round(core5 - inc_core5, 6)
        delta_temp_fail = round(temp_fail - inc_temp_fail, 6)
        tok_ratio = round(float(cost["mean_context_tokens"]) / max(1.0, inc_mean_tokens), 6)

        failed_gates: list[str] = []
        if not partition_leakage_passed:
            failed_gates.append("partition_leakage_audit_failed")
        if audit["cross_conversation_leaks"] > 0:
            failed_gates.append(f"cross_conversation_leaks={audit['cross_conversation_leaks']}")
        if audit["budget_violations"] > 0 or int(cost["max_context_tokens"]) > token_cap:
            failed_gates.append(f"token_cap_violated(max={cost['max_context_tokens']}>{token_cap})")
        if float(audit["verbatim_text_match_rate"]) < 1.0:
            failed_gates.append(f"verbatim_text_match_rate={audit['verbatim_text_match_rate']}")
        if int(audit["nondeterministic_queries"]) > 0:
            failed_gates.append(f"nondeterministic_queries={audit['nondeterministic_queries']}")
        if delta_all_gold < min_gain:
            failed_gates.append(
                f"held_out_all_gold_recall_gain({delta_all_gold:+.4f}<{min_gain:+.4f})"
            )
        if delta_core5 < -max_core5_reg:
            failed_gates.append(
                f"held_out_core5_regression({delta_core5:+.4f}<-{max_core5_reg:.4f})"
            )
        if delta_temp_fail > max_temp_reg:
            failed_gates.append(
                f"held_out_temporal_failure_regression({delta_temp_fail:+.4f}>+{max_temp_reg:.4f})"
            )
        if tok_ratio > max_tok_ratio:
            failed_gates.append(f"mean_token_ratio({tok_ratio:.3f}>{max_tok_ratio:.3f})")
        if float(cost["query_wall_ms_p95"]) > max_q_p95:
            failed_gates.append(f"query_p95_ms({cost['query_wall_ms_p95']:.2f}>{max_q_p95:.2f})")
        if float(cost["build_wall_ms_per_conversation"]) > max_b_conv:
            failed_gates.append(
                f"build_ms_per_conv({cost['build_wall_ms_per_conversation']:.2f}>{max_b_conv:.2f})"
            )

        disposition = "PROMOTE" if not failed_gates else "DO_NOT_PROMOTE"
        if disposition == "PROMOTE":
            promoted_arms.append(arm_id)

        per_arm[arm_id] = {
            "arm_id": arm_id,
            "role": "control" if arm_id == "raw_full_context" else "candidate",
            "disposition": disposition,
            "failed_gates": failed_gates,
            "deltas_vs_best_incumbent": {
                "best_incumbent_arm": best_inc_id,
                "all_gold_recall_delta": delta_all_gold,
                "discriminating_core_5_delta": delta_core5,
                "temporal_order_failure_rate_delta": delta_temp_fail,
                "mean_context_tokens_ratio": tok_ratio,
                "query_wall_ms_p95": cost["query_wall_ms_p95"],
                "build_wall_ms_per_conversation": cost["build_wall_ms_per_conversation"],
            },
        }

    # Select winning promoted arm if any (highest held-out all_gold_recall, then lowest temporal failure).
    winner: str | None = None
    if promoted_arms:
        winner = max(
            promoted_arms,
            key=lambda a: (
                float(held_out_arms[a]["recall"]["all_gold_recall"] or 0.0),
                -float(
                    held_out_arms[a]["temporal_and_order_errors"]["temporal_order_failure_rate"]
                    or 0.0
                ),
                -float(held_out_arms[a]["cost_and_wall_time"]["query_wall_ms_p95"]),
                a,
            ),
        )

    return {
        "evaluated_on_split": "held_out_locked",
        "best_incumbent_arm": best_inc_id,
        "best_incumbent_metrics": {
            "all_gold_recall": inc_all_gold,
            "discriminating_core_5_all_gold_recall": inc_core5,
            "temporal_order_failure_rate": inc_temp_fail,
            "mean_context_tokens": inc_mean_tokens,
        },
        "policy": dict(policy),
        "overall_disposition": "PROMOTE" if winner is not None else "DO_NOT_PROMOTE",
        "recommended_arm": winner,
        "promoted_arms": promoted_arms,
        "per_arm": per_arm,
    }


# ── end-to-end BEAM 100K offline runner ──────────────────────────────────────


def run_beam_raw_episode_benchmark(
    *,
    beam_data_dir: Path = Path("/mnt/raid0/llm/data/eval/beam"),
    research_repo: Path = Path("/workspace/repos/epyc-inference-research"),
    orchestrator_root: Path | None = Path("/mnt/raid0/llm/epyc-orchestrator"),
    token_cap: int = DEFAULT_TOKEN_CAP,
    include_trace_incumbent: bool = True,
    verify_dataset_pin: bool = True,
    promotion_policy: Mapping[str, Any] = DEFAULT_PROMOTION_POLICY,
) -> dict[str, Any]:
    """Run the complete offline MEM-RAW-EPISODE-ARM benchmark on pinned BEAM 100K."""
    import pyarrow.parquet as pq

    parquet_path = beam_data_dir / "data" / "100K-00000-of-00001.parquet"
    prov_path = beam_data_dir / "PROVENANCE.txt"

    if verify_dataset_pin:
        dataset_pin = bcr.M12DatasetPin(
            split="100K",
            path=str(parquet_path),
            expected_sha256=DEFAULT_BEAM_100K_SHA256,
            provenance_revision=DEFAULT_BEAM_PROVENANCE_REV,
            provenance_path=str(prov_path) if prov_path.is_file() else None,
            provenance_sha256=DEFAULT_BEAM_PROVENANCE_SHA256 if prov_path.is_file() else None,
        )
        verified_dataset = dataset_pin.verify()
    else:
        verified_dataset = {
            "split": "100K",
            "path": str(parquet_path),
            "sha256": bcr.sha256_file(parquet_path),
            "verified": True,
        }

    partition = bcr.BeamPartition(
        partition_id="beam-100k-disjoint-10search-10heldout-v1",
        dataset_split="100K",
        dataset_sha256=str(verified_dataset["sha256"]),
        smoke_conversations=bcr.DEFAULT_BEAM_100K_SMOKE_CONVS,
        search_conversations=bcr.DEFAULT_BEAM_100K_SEARCH_CONVS,
        held_out_conversations=bcr.DEFAULT_BEAM_100K_HELDOUT_CONVS,
        partition_kind="intra_split_disjoint_conversations",
        locked=True,
    )

    # Load identical raw BEAM 100K conversations & segment into identical verbatim episodes.
    t_seg0 = time.perf_counter()
    rows = pq.read_table(parquet_path).to_pylist()
    episodes_by_conv: dict[str, list[RawEpisode]] = {}
    gold_by_conv: dict[str, list[GoldEvidence]] = {}
    conv_content_hashes: dict[str, str] = {}

    for row in rows:
        cid = str(row["conversation_id"])
        episodes, msg_to_ep, msg_to_role = build_raw_episodes_from_chat(cid, row["chat"])
        episodes_by_conv[cid] = episodes
        gold_by_conv[cid] = extract_gold_evidence_for_conversation(
            split="100K",
            conversation_id=cid,
            probing_raw=row["probing_questions"],
            msg_id_to_episode=msg_to_ep,
            msg_id_to_role=msg_to_role,
        )
        conv_content_hashes[cid] = bcr.canonical_sha256([e.text_sha256 for e in episodes])
    segmentation_wall_ms = (time.perf_counter() - t_seg0) * 1000.0

    leakage_audit = bcr.check_partition_leakage(
        partition,
        conversation_content_hashes=conv_content_hashes,
        search_accessed_conversations=partition.search_conversations,
        smoke_accessed_conversations=partition.smoke_conversations,
        strict=True,
    )

    parser = DeterministicCPUMentionParser()

    def _evaluate_split(split_name: str, conv_ids: Sequence[str]) -> dict[str, Any]:
        # Strictly fresh per-split arm instances & isolated per-conversation indexes
        # so search and held-out NEVER share any mutable state.
        lex_arm = LexicalBM25Arm()
        raw_arm = RawFullContextArm()
        exact_arm = ExactMentionPostingsArm(parser)
        first_arm = FirstMentionHeuristicArm(parser)
        dep_arm = DepAliasGatedEdgesArm(parser)
        # Hybrid arm uses its own fresh lexical + dep instances so its externally measured
        # build_wall_ms reflects full cold build cost (no hidden pre-warmed cache!).
        hybrid_arm = HybridLexicalIncidenceArm(
            LexicalBM25Arm(), DepAliasGatedEdgesArm(parser)
        )

        arm_list: list[RetrievalArm] = [lex_arm]
        if include_trace_incumbent:
            arm_list.append(IncumbentTraceFTS5Arm(orchestrator_root=orchestrator_root))
        arm_list.extend([raw_arm, exact_arm, first_arm, dep_arm, hybrid_arm])

        arm_reports: dict[str, dict[str, Any]] = {}
        for arm in arm_list:
            arm_reports[arm.arm_id] = evaluate_arm_on_split(
                arm=arm,
                split_name=split_name,
                conversation_ids=conv_ids,
                episodes_by_conv=episodes_by_conv,
                gold_by_conv=gold_by_conv,
                token_cap=token_cap,
            )

        # Direct paired comparison: first_mention_heuristic vs dep_alias_gated_edges
        # (testing intake-3024's headline public-release drift question!).
        fm_rep = arm_reports["first_mention_heuristic"]
        dep_rep = arm_reports["dep_alias_gated_edges"]
        fm_by_q = {r["question_id"]: r for r in fm_rep["per_question_provenance"]}
        dep_by_q = {r["question_id"]: r for r in dep_rep["per_question_provenance"]}
        dep_only_wins = sorted(
            qid
            for qid, dr in dep_by_q.items()
            if dr["is_evaluable"] and dr["all_gold_hit"] and not fm_by_q[qid]["all_gold_hit"]
        )
        fm_only_wins = sorted(
            qid
            for qid, fr in fm_by_q.items()
            if fr["is_evaluable"] and fr["all_gold_hit"] and not dep_by_q[qid]["all_gold_hit"]
        )
        first_vs_dep_audit = {
            "subject_drift": dep_rep["provenance_and_contract_audit"]["subject_drift_vs_first_mention"],
            "all_gold_recall_delta_dep_minus_first": round(
                float(dep_rep["recall"]["all_gold_recall"] or 0.0)
                - float(fm_rep["recall"]["all_gold_recall"] or 0.0),
                6,
            ),
            "temporal_failure_delta_dep_minus_first": round(
                float(dep_rep["temporal_and_order_errors"]["temporal_order_failure_rate"] or 0.0)
                - float(fm_rep["temporal_and_order_errors"]["temporal_order_failure_rate"] or 0.0),
                6,
            ),
            "dep_wins_over_first_count": len(dep_only_wins),
            "first_wins_over_dep_count": len(fm_only_wins),
            "dep_wins_question_ids": dep_only_wins,
            "first_wins_question_ids": fm_only_wins,
        }

        return {
            "split_name": split_name,
            "conversations": list(conv_ids),
            "arms": arm_reports,
            "first_mention_vs_dep_alias_audit": first_vs_dep_audit,
        }

    search_split = _evaluate_split("search", partition.search_conversations)
    held_out_split = _evaluate_split("held_out_locked", partition.held_out_conversations)

    promotion = evaluate_promotion_dispositions(
        held_out_arms=held_out_split["arms"],
        partition_leakage_passed=bool(leakage_audit["passed"]),
        token_cap=token_cap,
        policy=promotion_policy,
    )

    # Compact comparison summary table for quick reading (held_out_locked + search).
    def _summary_row(arm_rep: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "arm_id": arm_rep["arm_id"],
            "all_gold_recall": arm_rep["recall"]["all_gold_recall"],
            "core5_all_gold_recall": arm_rep["recall"]["discriminating_core_5_all_gold_recall"],
            "any_gold_recall": arm_rep["recall"]["any_gold_recall"],
            "mean_gold_episode_recall": arm_rep["recall"]["mean_gold_episode_recall"],
            "temporal_order_failure_rate": arm_rep["temporal_and_order_errors"][
                "temporal_order_failure_rate"
            ],
            "ku_stale_only_rate": arm_rep["temporal_and_order_errors"]["knowledge_update"][
                "stale_only_failure_rate"
            ],
            "build_wall_ms_total": arm_rep["cost_and_wall_time"]["build_wall_ms_total"],
            "query_wall_ms_mean": arm_rep["cost_and_wall_time"]["query_wall_ms_mean"],
            "query_wall_ms_p95": arm_rep["cost_and_wall_time"]["query_wall_ms_p95"],
            "mean_context_tokens": arm_rep["cost_and_wall_time"]["mean_context_tokens"],
            "max_context_tokens": arm_rep["cost_and_wall_time"]["max_context_tokens"],
            "budget_violations": arm_rep["provenance_and_contract_audit"]["budget_violations"],
            "verbatim_match_rate": arm_rep["provenance_and_contract_audit"][
                "verbatim_text_match_rate"
            ],
            "nondeterministic_queries": arm_rep["provenance_and_contract_audit"][
                "nondeterministic_queries"
            ],
        }

    rss_peak_mib = _process_rss_peak_mib()

    this_script = Path(__file__).resolve()
    replay_json_path = (
        research_repo / "data" / "c26-campaign-20261130" / "MEM-HARNESS-CANDIDATE-REPLAY.json"
    )

    return {
        "schema": SCHEMA_VERSION,
        "task_id": "MEM-RAW-EPISODE-ARM",
        "handoff_row": "EVL-10",
        "handoff_anchor": "handoffs/active/memory-program.md:199-201",
        "mode": "non_inference_cpu_parser_and_incidence_postings_eval",
        "gpu_or_cpu_inference_executed": False,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "intake_grounding": [
            "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md#P15",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3018.md",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3024.md",
            "data/c26-campaign-20261130/MEM-HARNESS-CANDIDATE-REPLAY.json",
        ],
        "pins": {
            "dataset": verified_dataset,
            "partition": partition.to_dict(),
            "partition_leakage_audit": leakage_audit,
            "parser_version": parser.parser_version,
            "parser_config_sha256": parser.config_sha256,
            "token_cap": int(token_cap),
            "token_estimator": "ceil_chars_div_4",
            "episode_chunking": bmr.CHUNKING,
            "sources": {
                "mem_raw_episode_arm": {
                    "path": str(this_script),
                    "sha256": bcr.sha256_file(this_script),
                },
                "beam_memory_retrievers": {
                    "path": str(Path(bmr.__file__).resolve()),
                    "sha256": bcr.sha256_file(Path(bmr.__file__).resolve()),
                },
                "beam_candidate_replay": {
                    "path": str(Path(bcr.__file__).resolve()),
                    "sha256": bcr.sha256_file(Path(bcr.__file__).resolve()),
                },
                **(
                    {
                        "mem_harness_candidate_replay_json": {
                            "path": str(replay_json_path),
                            "sha256": bcr.sha256_file(replay_json_path),
                        }
                    }
                    if replay_json_path.is_file()
                    else {}
                ),
            },
            "shared_segmentation_wall_ms_all_20_convs": round(segmentation_wall_ms, 4),
            "rss_peak_mib": rss_peak_mib,
        },
        "comparison_summary": {
            "held_out_locked": [
                _summary_row(held_out_split["arms"][aid])
                for aid in held_out_split["arms"]
            ],
            "search": [
                _summary_row(search_split["arms"][aid])
                for aid in search_split["arms"]
            ],
        },
        "promotion_decision": promotion,
        "splits": {
            "search": search_split,
            "held_out_locked": held_out_split,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--beam-data-dir",
        type=Path,
        default=Path("/mnt/raid0/llm/data/eval/beam"),
    )
    parser.add_argument(
        "--research-repo",
        type=Path,
        default=Path("/workspace/repos/epyc-inference-research"),
    )
    parser.add_argument(
        "--orchestrator-root",
        type=Path,
        default=Path("/mnt/raid0/llm/epyc-orchestrator"),
    )
    parser.add_argument("--token-cap", type=int, default=DEFAULT_TOKEN_CAP)
    parser.add_argument("--no-trace-incumbent", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_beam_raw_episode_benchmark(
        beam_data_dir=args.beam_data_dir,
        research_repo=args.research_repo,
        orchestrator_root=args.orchestrator_root,
        token_cap=args.token_cap,
        include_trace_incumbent=not args.no_trace_incumbent,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
        tmp.write_text(rendered, encoding="utf-8")
        tmp.replace(args.out_json)
    else:
        print(rendered, end="")
    return 0


__all__ = [
    "ALL_ARM_IDS",
    "ConversationIncidenceIndex",
    "DEFAULT_PROMOTION_POLICY",
    "DEFAULT_TOKEN_CAP",
    "DepAliasGatedEdgesArm",
    "DeterministicCPUMentionParser",
    "ExactMentionPostingsArm",
    "FirstMentionHeuristicArm",
    "GoldEvidence",
    "HybridLexicalIncidenceArm",
    "INCUMBENT_ARM_IDS",
    "IncumbentTraceFTS5Arm",
    "LexicalBM25Arm",
    "MentionOccurrence",
    "PARSER_VERSION",
    "ParsedQuery",
    "QueryMention",
    "REQUIRED_ARMS",
    "RawEpisode",
    "RawFullContextArm",
    "RawTurn",
    "RetrievalArm",
    "RetrievalResult",
    "RetrievedEpisodeHit",
    "SCHEMA_VERSION",
    "TEMPORAL_UPDATE_ABILITIES",
    "build_raw_episodes_from_chat",
    "canonical_aliases_for",
    "estimate_tokens",
    "evaluate_arm_on_split",
    "evaluate_promotion_dispositions",
    "extract_gold_evidence_for_conversation",
    "lemmatize_token",
    "normalize_mention",
    "pack_episodes_under_token_cap",
    "run_beam_raw_episode_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
