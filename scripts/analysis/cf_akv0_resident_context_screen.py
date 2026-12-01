#!/usr/bin/env python3
"""CF-AKV-0: Zero-inference resident-context tool-result share screen.

Offline, read-only analyzer for ``CF-AKV-0`` (``handoffs/active/context-and-token-economy.md:87``):
measures per multi-turn agent-loop episode:
  1. The share of resident context held by stale tool responses (``age >= stale_age`` turns,
     default ``2``, i.e. older than the last two turns),
  2. Cumulative token-turns spent re-reading stale tool results, and
  3. The share of decode steps whose resident context exceeds 48K tokens (``49152``).

Strict cohort separation:
  * ``orchestrator_native``: orchestrator serving records, trajectory artifacts, BEP traces,
    eval summaries, inference tap, and progress/audit logs. Never fabricated when
    ``repl_tool_result`` / ``tool_output`` text is absent (``INSUFFICIENT_ORCHESTRATOR_DATA``).
  * ``auxiliary_agent_transcripts``: multi-turn Claude Code and Codex transcripts on disk,
    analyzed separately as auxiliary agent-harness evidence and never conflated with
    orchestrator-native gate readiness.

Zero inference, zero GPU touches, zero raw PII/user prompt output.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import glob
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable

CHARS_PER_TOKEN = 4
DEFAULT_STALE_AGE = 2
DEFAULT_CONTEXT_THRESHOLD_TOKENS = 49152  # 48 * 1024
DEFAULT_MIN_LONG_LOOP_TURNS = 8
DEFAULT_MIN_LONG_LOOP_FINAL_TOKENS = 16384  # 16 * 1024 (TOC-MP-2 budget C)
CF_AKV0_STALE_SHARE_THRESHOLD = 0.40
CF_AKV0_GE48K_DECODE_SHARE_THRESHOLD = 0.20

BLOCK_KINDS: tuple[str, ...] = (
    "system_prefix",
    "user_prompt",
    "assistant_reasoning",
    "tool_call",
    "fresh_tool_result",
    "stale_tool_result",
)

DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_TAP_PATH = Path("/mnt/raid0/llm/tmp/inference_tap_events.jsonl")
DEFAULT_DRYRUN_TRAJ_ROOT = Path("/mnt/raid0/llm/tmp/compute-flags/dryrun")
DEFAULT_CC_GLOB = str(Path.home() / ".claude" / "projects" / "*" / "*.jsonl")
DEFAULT_CODEX_GLOB = str(Path.home() / ".codex" / "sessions" / "**" / "*.jsonl")

_LONG_DIGITS_RX = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_BELIEF_TAG_RX = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)


def r6(value: float | None) -> float | None:
    """Round floats to at most 6 decimals for durable receipt hygiene."""
    if value is None:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(float(value), 6)


def est_tokens_chars_div4(chars: int) -> int:
    """Estimate tokens using ceiling chars/4 proxy."""
    if chars <= 0:
        return 0
    return (int(chars) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def sanitize_logical_path(path: str | Path) -> str:
    """Replace raw tmp/home/repo prefixes with logical artifact names."""
    s = str(path)
    home = str(Path.home())
    if home and s.startswith(home):
        s = "<home>" + s[len(home) :]
    s = s.replace("/mnt/raid0/llm/tmp/", "<raid0_llm_tmp>/")
    s = s.replace("/mnt/raid0/llm/tmp", "<raid0_llm_tmp>")
    s = s.replace("/tmp/", "<tmp>/")
    s = s.replace("/mnt/raid0/llm/archive/", "<raid0_llm_archive>/")
    s = s.replace("/workspace/repos/", "")
    s = s.replace("/workspace/", "epyc-root/")
    return s


def check_hygiene(obj: Any) -> list[str]:
    """Return any hygiene violations (/tmp/ paths, 12-19 digit tokens, [belief:] tags, float precision)."""
    text = json.dumps(obj, ensure_ascii=False)
    violations: list[str] = []
    if "/tmp/" in text:
        violations.append("standalone_/tmp/_path_present")
    if _LONG_DIGITS_RX.findall(text):
        violations.append("long_12_to_19_digit_token_present")
    if _BELIEF_TAG_RX.search(text):
        violations.append("belief_tag_present")

    def _walk_floats(node: Any) -> None:
        if isinstance(node, float):
            if math.isnan(node) or math.isinf(node):
                violations.append("non_finite_float_present")
            elif round(node, 6) != node:
                violations.append("float_exceeds_6_decimals")
        elif isinstance(node, dict):
            for v in node.values():
                _walk_floats(v)
        elif isinstance(node, list):
            for v in node:
                _walk_floats(v)

    _walk_floats(obj)
    return sorted(set(violations))


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    """Linear-interpolation quantile over a non-empty sorted list."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _flat_text_len(content: Any) -> int:
    """Return total character length of string or block-list message content."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for item in content:
            if isinstance(item, str):
                total += len(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    total += len(txt)
                elif isinstance(item.get("thinking"), str):
                    total += len(item["thinking"])
                elif isinstance(item.get("content"), (str, list)):
                    total += _flat_text_len(item["content"])
        return total
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return len(content["text"])
        return len(json.dumps(content, ensure_ascii=False))
    return 0


def _json_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False))


@dataclass
class TurnRecord:
    """Character and optional server-token counts for one assistant loop turn."""

    turn_idx: int
    user_prompt_chars: int = 0
    assistant_reasoning_chars: int = 0
    tool_call_chars: int = 0
    tool_result_chars: int = 0
    reported_prompt_tokens: int | None = None
    reported_output_tokens: int | None = None


@dataclass
class Episode:
    """One contiguous uncompacted multi-turn agent-loop segment."""

    episode_id: str
    cohort: str  # "orchestrator_native" | "auxiliary_agent_transcripts"
    source_kind: str  # "orchestrator_trajectory" | "claude_code" | "codex" | "normalized_json"
    source_path_logical: str
    system_prefix_chars: int = 0
    turns: list[TurnRecord] = field(default_factory=list)
    has_tool_result_attribution: bool = True
    gap_reason: str = ""


@dataclass
class EpisodeMetrics:
    """Computed resident-context metrics for one episode."""

    episode_id: str
    cohort: str
    source_kind: str
    turns: int
    is_long_loop: bool
    has_reported_prompt_tokens: bool
    stale_age_threshold: int
    final_observed_resident_tokens: int
    final_reported_prompt_tokens: int | None
    final_effective_resident_tokens: int
    final_blocks_est_tokens: dict[str, int]
    stale_tool_result_share: float
    usage_calibrated_stale_share: float
    total_resident_token_turns: int
    effective_resident_token_turns: int
    stale_tool_token_turns: int
    block_token_turns: dict[str, int]
    token_turns_stale_share: float
    usage_calibrated_token_turns_stale_share: float
    decode_steps: int
    decode_steps_ge_threshold: int
    decode_output_tokens: int
    decode_output_tokens_ge_threshold: int


def analyze_episode(
    ep: Episode,
    *,
    stale_age: int = DEFAULT_STALE_AGE,
    context_threshold: int = DEFAULT_CONTEXT_THRESHOLD_TOKENS,
    min_turns: int = DEFAULT_MIN_LONG_LOOP_TURNS,
    min_final_tokens: int = DEFAULT_MIN_LONG_LOOP_FINAL_TOKENS,
) -> EpisodeMetrics:
    """Compute per-episode resident context share, token-turn waste, and >48K decode share.

    At decode step ``t`` (0-indexed), prior turns ``i < t`` contribute resident history.
    A tool result from turn ``i`` has age ``(t - 1) - i`` at decode step ``t``:
      * ``age < stale_age`` (default ``age <= 1``) -> ``fresh_tool_result``
      * ``age >= stale_age`` (default ``age >= 2``) -> ``stale_tool_result``
    """
    if stale_age < 1:
        raise ValueError(f"stale_age must be >= 1, got {stale_age}")
    if not ep.turns:
        zero_blocks = {k: 0 for k in BLOCK_KINDS}
        return EpisodeMetrics(
            episode_id=ep.episode_id,
            cohort=ep.cohort,
            source_kind=ep.source_kind,
            turns=0,
            is_long_loop=False,
            has_reported_prompt_tokens=False,
            stale_age_threshold=stale_age,
            final_observed_resident_tokens=0,
            final_reported_prompt_tokens=None,
            final_effective_resident_tokens=0,
            final_blocks_est_tokens=dict(zero_blocks),
            stale_tool_result_share=0.0,
            usage_calibrated_stale_share=0.0,
            total_resident_token_turns=0,
            effective_resident_token_turns=0,
            stale_tool_token_turns=0,
            block_token_turns=dict(zero_blocks),
            token_turns_stale_share=0.0,
            usage_calibrated_token_turns_stale_share=0.0,
            decode_steps=0,
            decode_steps_ge_threshold=0,
            decode_output_tokens=0,
            decode_output_tokens_ge_threshold=0,
        )

    sys_tok = est_tokens_chars_div4(ep.system_prefix_chars)
    cum_user = 0
    cum_asst = 0
    cum_call = 0
    cum_tr = 0
    tr_hist: list[int] = []

    block_tt = {k: 0 for k in BLOCK_KINDS}
    tot_tt = 0
    eff_tt = 0
    stale_tt = 0
    dec_steps = 0
    dec_ge_thresh = 0
    dec_out_toks = 0
    dec_out_ge_thresh = 0
    any_reported = False

    final_blocks: dict[str, int] = {}
    final_obs = 0
    final_rep: int | None = None
    final_eff = 0

    n_turns = len(ep.turns)
    for t, trn in enumerate(ep.turns):
        cum_user += est_tokens_chars_div4(trn.user_prompt_chars)
        fresh = sum(tr_hist[-stale_age:]) if tr_hist else 0
        stale = cum_tr - fresh

        step_blocks = {
            "system_prefix": sys_tok,
            "user_prompt": cum_user,
            "assistant_reasoning": cum_asst,
            "tool_call": cum_call,
            "fresh_tool_result": fresh,
            "stale_tool_result": stale,
        }
        obs_t = sys_tok + cum_user + cum_asst + cum_call + fresh + stale
        rep_t = trn.reported_prompt_tokens
        if rep_t is not None:
            any_reported = True
            eff_t = int(rep_t)
        else:
            eff_t = obs_t

        for k in BLOCK_KINDS:
            block_tt[k] += step_blocks[k]
        tot_tt += obs_t
        eff_tt += eff_t
        stale_tt += stale

        dec_steps += 1
        out_tok = (
            int(trn.reported_output_tokens)
            if trn.reported_output_tokens is not None
            else est_tokens_chars_div4(trn.assistant_reasoning_chars + trn.tool_call_chars)
        )
        dec_out_toks += out_tok
        if eff_t >= context_threshold:
            dec_ge_thresh += 1
            dec_out_ge_thresh += out_tok

        if t == n_turns - 1:
            final_blocks = step_blocks
            final_obs = obs_t
            final_rep = rep_t
            final_eff = eff_t

        cum_asst += est_tokens_chars_div4(trn.assistant_reasoning_chars)
        cum_call += est_tokens_chars_div4(trn.tool_call_chars)
        tr_tok = est_tokens_chars_div4(trn.tool_result_chars)
        tr_hist.append(tr_tok)
        cum_tr += tr_tok

    final_stale = final_blocks["stale_tool_result"]
    obs_share = (final_stale / final_obs) if final_obs > 0 else 0.0
    eff_share = min(1.0, final_stale / final_eff) if final_eff > 0 else 0.0
    tt_obs_share = (stale_tt / tot_tt) if tot_tt > 0 else 0.0
    tt_eff_share = min(1.0, stale_tt / eff_tt) if eff_tt > 0 else 0.0
    is_long = (n_turns >= min_turns) and (final_eff > min_final_tokens)

    return EpisodeMetrics(
        episode_id=ep.episode_id,
        cohort=ep.cohort,
        source_kind=ep.source_kind,
        turns=n_turns,
        is_long_loop=is_long,
        has_reported_prompt_tokens=any_reported,
        stale_age_threshold=stale_age,
        final_observed_resident_tokens=final_obs,
        final_reported_prompt_tokens=final_rep,
        final_effective_resident_tokens=final_eff,
        final_blocks_est_tokens=final_blocks,
        stale_tool_result_share=obs_share,
        usage_calibrated_stale_share=eff_share,
        total_resident_token_turns=tot_tt,
        effective_resident_token_turns=eff_tt,
        stale_tool_token_turns=stale_tt,
        block_token_turns=block_tt,
        token_turns_stale_share=tt_obs_share,
        usage_calibrated_token_turns_stale_share=tt_eff_share,
        decode_steps=dec_steps,
        decode_steps_ge_threshold=dec_ge_thresh,
        decode_output_tokens=dec_out_toks,
        decode_output_tokens_ge_threshold=dec_out_ge_thresh,
    )


def _summarize_slice(
    items: list[EpisodeMetrics],
    *,
    context_threshold: int,
) -> dict[str, Any]:
    if not items:
        return {
            "episode_count": 0,
            "total_turns": 0,
            "episodes_with_reported_prompt_tokens": 0,
            "token_unit": "est_tokens_chars_div4",
            "stale_tool_result_share": {
                "observed_blocks": {
                    "median": None,
                    "p75": None,
                    "p90": None,
                    "max": None,
                    "mean": None,
                    "token_weighted_aggregate": None,
                },
                "usage_calibrated": {
                    "median": None,
                    "p75": None,
                    "p90": None,
                    "max": None,
                    "mean": None,
                    "token_weighted_aggregate": None,
                },
            },
            "cumulative_token_turns": {
                "total_resident_token_turns": 0,
                "effective_resident_token_turns": 0,
                "stale_tool_token_turns": 0,
                "stale_tool_token_turns_share": None,
                "usage_calibrated_token_turns_stale_share": None,
                "block_shares_observed": {k: None for k in BLOCK_KINDS},
            },
            "final_resident_block_shares_observed": {k: None for k in BLOCK_KINDS},
            "decode_steps_above_threshold": {
                "threshold_tokens": context_threshold,
                "decode_steps_total": 0,
                "decode_steps_ge_threshold": 0,
                "decode_steps_ge_threshold_share": None,
                "decode_output_tokens_total": 0,
                "decode_output_tokens_ge_threshold": 0,
                "decode_output_tokens_ge_threshold_share": None,
            },
        }

    obs_shares = sorted(m.stale_tool_result_share for m in items)
    eff_shares = sorted(m.usage_calibrated_stale_share for m in items)

    sum_final_obs = sum(m.final_observed_resident_tokens for m in items)
    sum_final_eff = sum(m.final_effective_resident_tokens for m in items)
    sum_final_stale = sum(m.final_blocks_est_tokens["stale_tool_result"] for m in items)
    final_block_totals = {
        k: sum(m.final_blocks_est_tokens[k] for m in items) for k in BLOCK_KINDS
    }

    sum_tot_tt = sum(m.total_resident_token_turns for m in items)
    sum_eff_tt = sum(m.effective_resident_token_turns for m in items)
    sum_stale_tt = sum(m.stale_tool_token_turns for m in items)
    tt_block_totals = {k: sum(m.block_token_turns[k] for m in items) for k in BLOCK_KINDS}

    dec_total = sum(m.decode_steps for m in items)
    dec_ge = sum(m.decode_steps_ge_threshold for m in items)
    out_total = sum(m.decode_output_tokens for m in items)
    out_ge = sum(m.decode_output_tokens_ge_threshold for m in items)

    return {
        "episode_count": len(items),
        "total_turns": sum(m.turns for m in items),
        "episodes_with_reported_prompt_tokens": sum(
            1 for m in items if m.has_reported_prompt_tokens
        ),
        "token_unit": "est_tokens_chars_div4",
        "stale_tool_result_share": {
            "observed_blocks": {
                "median": r6(_quantile(obs_shares, 0.50)),
                "p75": r6(_quantile(obs_shares, 0.75)),
                "p90": r6(_quantile(obs_shares, 0.90)),
                "max": r6(obs_shares[-1]),
                "mean": r6(sum(obs_shares) / len(obs_shares)),
                "token_weighted_aggregate": r6(
                    sum_final_stale / sum_final_obs if sum_final_obs > 0 else None
                ),
            },
            "usage_calibrated": {
                "median": r6(_quantile(eff_shares, 0.50)),
                "p75": r6(_quantile(eff_shares, 0.75)),
                "p90": r6(_quantile(eff_shares, 0.90)),
                "max": r6(eff_shares[-1]),
                "mean": r6(sum(eff_shares) / len(eff_shares)),
                "token_weighted_aggregate": r6(
                    min(1.0, sum_final_stale / sum_final_eff) if sum_final_eff > 0 else None
                ),
            },
        },
        "cumulative_token_turns": {
            "total_resident_token_turns": sum_tot_tt,
            "effective_resident_token_turns": sum_eff_tt,
            "stale_tool_token_turns": sum_stale_tt,
            "stale_tool_token_turns_share": r6(
                sum_stale_tt / sum_tot_tt if sum_tot_tt > 0 else None
            ),
            "usage_calibrated_token_turns_stale_share": r6(
                min(1.0, sum_stale_tt / sum_eff_tt) if sum_eff_tt > 0 else None
            ),
            "block_shares_observed": {
                k: r6(tt_block_totals[k] / sum_tot_tt if sum_tot_tt > 0 else None)
                for k in BLOCK_KINDS
            },
        },
        "final_resident_block_shares_observed": {
            k: r6(final_block_totals[k] / sum_final_obs if sum_final_obs > 0 else None)
            for k in BLOCK_KINDS
        },
        "decode_steps_above_threshold": {
            "threshold_tokens": context_threshold,
            "decode_steps_total": dec_total,
            "decode_steps_ge_threshold": dec_ge,
            "decode_steps_ge_threshold_share": r6(
                dec_ge / dec_total if dec_total > 0 else None
            ),
            "decode_output_tokens_total": out_total,
            "decode_output_tokens_ge_threshold": out_ge,
            "decode_output_tokens_ge_threshold_share": r6(
                out_ge / out_total if out_total > 0 else None
            ),
        },
    }


def summarize_metrics(
    metrics: list[EpisodeMetrics],
    *,
    context_threshold: int = DEFAULT_CONTEXT_THRESHOLD_TOKENS,
) -> dict[str, Any]:
    """Summarize all episodes and eligible long loops for a cohort or source kind."""
    long_loops = [m for m in metrics if m.is_long_loop]
    return {
        "all_episodes": _summarize_slice(metrics, context_threshold=context_threshold),
        "long_loops": _summarize_slice(long_loops, context_threshold=context_threshold),
    }


# ---------------------------------------------------------------------------
# Transcript Parsers (Read-Only)
# ---------------------------------------------------------------------------


def parse_claude_code_lines(
    lines: Iterable[str | bytes],
    *,
    source_path: str,
    episode_prefix: str = "cc",
) -> tuple[list[Episode], dict[str, Any]]:
    """Parse one Claude Code JSONL transcript into uncompacted Episodes."""
    episodes: list[Episode] = []
    turns: list[TurnRecord] = []
    cur_turn: TurnRecord | None = None
    cur_mid: str | None = None
    pending_user_chars = 0
    sys_chars = 0
    seg_idx = 0
    bad_lines = 0
    records = 0

    def _flush() -> None:
        nonlocal seg_idx, turns, cur_turn, cur_mid, pending_user_chars, sys_chars
        if turns:
            seg_idx += 1
            episodes.append(
                Episode(
                    episode_id=f"{episode_prefix}_seg{seg_idx:03d}",
                    cohort="auxiliary_agent_transcripts",
                    source_kind="claude_code",
                    source_path_logical=sanitize_logical_path(source_path),
                    system_prefix_chars=sys_chars,
                    turns=turns,
                    has_tool_result_attribution=True,
                )
            )
        turns = []
        cur_turn = None
        cur_mid = None
        pending_user_chars = 0
        sys_chars = 0

    for raw in lines:
        s = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else raw
        s = s.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
        except ValueError:
            bad_lines += 1
            continue
        if not isinstance(d, dict):
            continue
        records += 1
        rec_type = d.get("type")
        if (rec_type == "system" and d.get("subtype") == "compact_boundary") or d.get(
            "isCompactSummary"
        ):
            _flush()
            if d.get("isCompactSummary"):
                msg = d.get("message")
                if isinstance(msg, dict):
                    sys_chars += _flat_text_len(msg.get("content"))
            continue

        msg = d.get("message")
        if rec_type not in ("user", "assistant") or not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if rec_type == "assistant":
            mid = str(msg.get("id") or d.get("uuid") or len(turns))
            if mid != cur_mid:
                cur_turn = TurnRecord(
                    turn_idx=len(turns),
                    user_prompt_chars=pending_user_chars,
                )
                turns.append(cur_turn)
                cur_mid = mid
                pending_user_chars = 0
            assert cur_turn is not None
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    bt = block.get("type")
                    if bt == "text":
                        cur_turn.assistant_reasoning_chars += len(block.get("text") or "")
                    elif bt == "thinking":
                        cur_turn.assistant_reasoning_chars += len(block.get("thinking") or "")
                    elif bt == "tool_use":
                        name = str(block.get("name") or "")
                        cur_turn.tool_call_chars += len(name) + _json_len(block.get("input"))
            elif isinstance(content, str):
                cur_turn.assistant_reasoning_chars += len(content)

            usage = msg.get("usage")
            if isinstance(usage, dict):
                ctx_toks = (
                    int(usage.get("input_tokens") or 0)
                    + int(usage.get("cache_creation_input_tokens") or 0)
                    + int(usage.get("cache_read_input_tokens") or 0)
                )
                out_toks = usage.get("output_tokens")
                cur_turn.reported_prompt_tokens = ctx_toks
                if out_toks is not None:
                    cur_turn.reported_output_tokens = int(out_toks)
        else:  # user
            if isinstance(content, str):
                pending_user_chars += len(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    bt = block.get("type")
                    if bt == "tool_result":
                        ch = _flat_text_len(block.get("content"))
                        if cur_turn is not None:
                            cur_turn.tool_result_chars += ch
                        else:
                            pending_user_chars += ch
                    elif bt == "text":
                        pending_user_chars += len(block.get("text") or "")

    _flush()
    return episodes, {"records": records, "bad_lines": bad_lines, "episodes": len(episodes)}


def parse_codex_lines(
    lines: Iterable[str | bytes],
    *,
    source_path: str,
    episode_prefix: str = "codex",
) -> tuple[list[Episode], dict[str, Any]]:
    """Parse one Codex rollout JSONL transcript into uncompacted Episodes."""
    episodes: list[Episode] = []
    turns: list[TurnRecord] = []
    cur_turn: TurnRecord | None = None
    saw_output = False
    pending_user_chars = 0
    sys_chars = 0
    seg_idx = 0
    bad_lines = 0
    records = 0

    def _flush() -> None:
        nonlocal seg_idx, turns, cur_turn, saw_output, pending_user_chars, sys_chars
        if turns:
            seg_idx += 1
            episodes.append(
                Episode(
                    episode_id=f"{episode_prefix}_seg{seg_idx:03d}",
                    cohort="auxiliary_agent_transcripts",
                    source_kind="codex",
                    source_path_logical=sanitize_logical_path(source_path),
                    system_prefix_chars=sys_chars,
                    turns=turns,
                    has_tool_result_attribution=True,
                )
            )
        turns = []
        cur_turn = None
        saw_output = False
        pending_user_chars = 0
        sys_chars = 0

    for raw in lines:
        s = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else raw
        s = s.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
        except ValueError:
            bad_lines += 1
            continue
        if not isinstance(d, dict):
            continue
        records += 1
        rec_type = d.get("type")
        payload = d.get("payload")

        if rec_type == "compacted":
            _flush()
            if isinstance(payload, dict):
                msg = payload.get("message")
                if isinstance(msg, str):
                    sys_chars += len(msg)
                rh = payload.get("replacement_history")
                if isinstance(rh, list):
                    for item in rh:
                        if not isinstance(item, dict):
                            continue
                        it = item.get("type")
                        if it == "additional_tools":
                            sys_chars += _json_len(item.get("tools"))
                        elif it == "message":
                            sys_chars += _flat_text_len(item.get("content"))
            continue

        if rec_type == "event_msg" and isinstance(payload, dict):
            if payload.get("type") == "token_count":
                info = payload.get("info")
                ltu = info.get("last_token_usage") if isinstance(info, dict) else None
                if isinstance(ltu, dict) and cur_turn is not None:
                    inp = ltu.get("input_tokens")
                    out = ltu.get("output_tokens")
                    if inp is not None:
                        cur_turn.reported_prompt_tokens = int(inp)
                    if out is not None:
                        cur_turn.reported_output_tokens = int(out)
            continue

        if rec_type != "response_item" or not isinstance(payload, dict):
            continue

        pt = payload.get("type")
        role = payload.get("role")
        if pt == "additional_tools":
            sys_chars += _json_len(payload.get("tools"))
        elif pt == "message" and role in ("developer", "system"):
            sys_chars += _flat_text_len(payload.get("content"))
        elif pt == "message" and role == "user":
            pending_user_chars += _flat_text_len(payload.get("content"))
            saw_output = True
        elif pt in ("reasoning", "custom_tool_call", "function_call", "agent_message") or (
            pt == "message" and role == "assistant"
        ):
            if cur_turn is None or saw_output:
                cur_turn = TurnRecord(
                    turn_idx=len(turns),
                    user_prompt_chars=pending_user_chars,
                )
                turns.append(cur_turn)
                pending_user_chars = 0
                saw_output = False
            if pt == "reasoning":
                cur_turn.assistant_reasoning_chars += _json_len(payload.get("summary"))
            elif pt == "message":
                cur_turn.assistant_reasoning_chars += _flat_text_len(payload.get("content"))
            elif pt == "agent_message":
                cur_turn.assistant_reasoning_chars += _flat_text_len(payload.get("message"))
            else:
                name = str(payload.get("name") or "")
                arg_val = payload.get("input")
                if arg_val is None:
                    arg_val = payload.get("arguments")
                cur_turn.tool_call_chars += len(name) + _json_len(arg_val)
        elif pt in ("custom_tool_call_output", "function_call_output"):
            ch = _json_len(payload.get("output"))
            if cur_turn is not None:
                cur_turn.tool_result_chars += ch
            else:
                pending_user_chars += ch
            saw_output = True

    _flush()
    return episodes, {"records": records, "bad_lines": bad_lines, "episodes": len(episodes)}


def parse_orchestrator_trajectory_lines(
    lines: Iterable[str | bytes],
    *,
    source_path: str,
    episode_id: str = "orch_traj",
) -> tuple[list[Episode], dict[str, Any]]:
    """Parse an ``epyc.orchestrator.trajectory_event.v1`` JSONL file.

    Returns an Episode ONLY when per-turn tool calls/outputs (``repl_tool_use`` and
    ``repl_tool_result`` from ``toc_supersede_repl_log``) are actually present; otherwise
    records honest observability inventory with ``has_tool_result_attribution=False``.
    """
    turn_events: dict[int, dict[str, Any]] = {}
    tool_uses: dict[int, dict[str, int]] = {}
    tool_results: dict[int, int] = {}
    bad_lines = 0
    records = 0
    max_prompt_tokens = 0
    max_prompt_chars = 0
    tool_output_chars_total = 0

    for raw in lines:
        s = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else raw
        s = s.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
        except ValueError:
            bad_lines += 1
            continue
        if not isinstance(d, dict):
            continue
        records += 1
        ev = d.get("event")
        if ev == "turn":
            t_num = int(d.get("turn", len(turn_events)))
            turn_events[t_num] = d
            pt = d.get("prompt_tokens")
            if isinstance(pt, (int, float)):
                max_prompt_tokens = max(max_prompt_tokens, int(pt))
            pc = d.get("prompt_chars")
            if isinstance(pc, (int, float)):
                max_prompt_chars = max(max_prompt_chars, int(pc))
            toc = d.get("tool_output_chars")
            if isinstance(toc, (int, float)):
                tool_output_chars_total += int(toc)
        elif ev == "repl_tool_use":
            t_num = int(d.get("turn", 0))
            bucket = tool_uses.setdefault(t_num, {"asst": 0, "call": 0})
            content = (d.get("message") or {}).get("content")
            if isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text":
                        bucket["asst"] += len(b.get("text") or "")
                    elif bt == "tool_use":
                        bucket["call"] += len(str(b.get("name") or "")) + _json_len(
                            b.get("input")
                        )
        elif ev == "repl_tool_result":
            t_num = int(d.get("turn", 0))
            content = (d.get("message") or {}).get("content")
            ch = 0
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        ch += _flat_text_len(b.get("content"))
            tool_results[t_num] = tool_results.get(t_num, 0) + ch

    has_repl_tool_logs = bool(tool_uses or tool_results)
    all_turn_nums = sorted(set(turn_events) | set(tool_uses) | set(tool_results))
    meta = {
        "records": records,
        "bad_lines": bad_lines,
        "turns": len(all_turn_nums),
        "max_prompt_tokens": max_prompt_tokens,
        "max_prompt_chars": max_prompt_chars,
        "tool_output_chars_total": tool_output_chars_total,
        "has_repl_tool_logs": has_repl_tool_logs,
    }
    if not has_repl_tool_logs or not all_turn_nums:
        return [], meta

    turns: list[TurnRecord] = []
    sys_prefix_chars = 0
    for idx, t_num in enumerate(all_turn_nums):
        te = turn_events.get(t_num, {})
        tu = tool_uses.get(t_num, {})
        tr_ch = tool_results.get(t_num, 0)
        if idx == 0 and isinstance(te.get("prompt_chars"), (int, float)):
            sys_prefix_chars = int(te["prompt_chars"])
        pt = te.get("prompt_tokens")
        ct = te.get("completion_tokens")
        turns.append(
            TurnRecord(
                turn_idx=idx,
                user_prompt_chars=0,
                assistant_reasoning_chars=tu.get("asst", 0),
                tool_call_chars=tu.get("call", 0),
                tool_result_chars=tr_ch,
                reported_prompt_tokens=int(pt) if isinstance(pt, (int, float)) else None,
                reported_output_tokens=int(ct) if isinstance(ct, (int, float)) else None,
            )
        )

    ep = Episode(
        episode_id=episode_id,
        cohort="orchestrator_native",
        source_kind="orchestrator_trajectory",
        source_path_logical=sanitize_logical_path(source_path),
        system_prefix_chars=sys_prefix_chars,
        turns=turns,
        has_tool_result_attribution=True,
    )
    return [ep], meta


def parse_normalized_episode_dict(
    data: dict[str, Any],
    *,
    source_path: str,
    episode_id: str,
    cohort: str = "orchestrator_native",
) -> Episode:
    """Parse a normalized ``{base, turns: [...]}`` trajectory dict (for tests/replays)."""
    base_chars = len(str(data.get("base") or ""))
    turns_raw = data.get("turns") or []
    turns: list[TurnRecord] = []
    for idx, trn in enumerate(turns_raw):
        if not isinstance(trn, dict):
            continue
        user_ch = len(str(trn.get("user") or ""))
        asst_ch = len(str(trn.get("assistant") or ""))
        call_ch = sum(_json_len(c) for c in (trn.get("tool_calls") or []))
        res_ch = 0
        for r in trn.get("tool_results") or []:
            if isinstance(r, dict):
                res_ch += len(str(r.get("text") or ""))
            elif isinstance(r, str):
                res_ch += len(r)
        pt = trn.get("prompt_tokens")
        ot = trn.get("output_tokens")
        turns.append(
            TurnRecord(
                turn_idx=idx,
                user_prompt_chars=user_ch,
                assistant_reasoning_chars=asst_ch,
                tool_call_chars=call_ch,
                tool_result_chars=res_ch,
                reported_prompt_tokens=int(pt) if pt is not None else None,
                reported_output_tokens=int(ot) if ot is not None else None,
            )
        )
    return Episode(
        episode_id=episode_id,
        cohort=str(data.get("cohort") or cohort),
        source_kind="normalized_json",
        source_path_logical=sanitize_logical_path(source_path),
        system_prefix_chars=base_chars,
        turns=turns,
        has_tool_result_attribution=any(t.tool_result_chars > 0 for t in turns),
    )


# ---------------------------------------------------------------------------
# Orchestrator-Native Inventory Audit (Read-Only)
# ---------------------------------------------------------------------------


def _audit_serving_calls_file(
    path: Path, *, context_threshold: int
) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False, "path": sanitize_logical_path(path)}
    total = 0
    bad_lines = 0
    with_ptok = 0
    max_ptok = 0
    max_pchars = 0
    decode_steps = 0
    decode_ge_thresh = 0
    roles: dict[str, int] = {}
    with path.open("rb") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(d, dict):
                continue
            total += 1
            role = str(d.get("role") or "unknown")
            roles[role] = roles.get(role, 0) + 1
            req = d.get("request")
            if isinstance(req, dict):
                pc = req.get("prompt_chars")
                if isinstance(pc, (int, float)):
                    max_pchars = max(max_pchars, int(pc))
            res = d.get("result")
            if isinstance(res, dict):
                pt = res.get("prompt_tokens")
                gt = res.get("tokens_generated")
                if isinstance(pt, (int, float)):
                    with_ptok += 1
                    pt_i = int(pt)
                    max_ptok = max(max_ptok, pt_i)
                    if isinstance(gt, (int, float)) and int(gt) > 0:
                        decode_steps += 1
                        if pt_i >= context_threshold:
                            decode_ge_thresh += 1
    return {
        "present": True,
        "path": sanitize_logical_path(path),
        "records": total,
        "bad_lines": bad_lines,
        "roles": dict(sorted(roles.items())),
        "records_with_prompt_tokens": with_ptok,
        "max_prompt_tokens": max_ptok,
        "max_prompt_chars": max_pchars,
        "decode_steps_with_tokens": decode_steps,
        "decode_steps_ge_threshold": decode_ge_thresh,
        "decode_steps_ge_threshold_share": r6(
            decode_ge_thresh / decode_steps if decode_steps > 0 else None
        ),
        "has_per_turn_tool_result_attribution": False,
        "gap_reason": "aggregate HTTP call ledger only; no per-turn surviving tool-response tokens",
    }


def _audit_trajectory_files(
    paths: list[Path],
    *,
    label: str,
    context_threshold: int,
    min_turns: int,
    min_final_tokens: int,
) -> tuple[list[Episode], dict[str, Any]]:
    episodes: list[Episode] = []
    files_count = len(paths)
    files_with_repl_tool_text = 0
    files_without_repl_tool_text = 0
    bad_files = 0
    bad_lines = 0
    turns_total = 0
    max_turns = 0
    max_prompt_tokens = 0
    max_prompt_chars = 0
    ge_min_turns_files = 0
    ge_16k_files = 0
    ge_48k_files = 0

    for idx, fp in enumerate(sorted(paths)):
        try:
            with fp.open("rb") as fh:
                eps, meta = parse_orchestrator_trajectory_lines(
                    fh, source_path=str(fp), episode_id=f"{label}_{idx:04d}"
                )
        except OSError:
            bad_files += 1
            continue
        if meta["bad_lines"] > 0:
            bad_files += 1
            bad_lines += meta["bad_lines"]
        turns_total += meta["turns"]
        max_turns = max(max_turns, meta["turns"])
        max_prompt_tokens = max(max_prompt_tokens, meta["max_prompt_tokens"])
        max_prompt_chars = max(max_prompt_chars, meta["max_prompt_chars"])
        if meta["turns"] >= min_turns:
            ge_min_turns_files += 1
        eff_max_tok = max(
            meta["max_prompt_tokens"], est_tokens_chars_div4(meta["max_prompt_chars"])
        )
        if eff_max_tok > min_final_tokens:
            ge_16k_files += 1
        if eff_max_tok >= context_threshold:
            ge_48k_files += 1
        if eps:
            files_with_repl_tool_text += 1
            episodes.extend(eps)
        else:
            files_without_repl_tool_text += 1

    info = {
        "files_discovered": files_count,
        "files_with_repl_tool_text": files_with_repl_tool_text,
        "files_without_repl_tool_text": files_without_repl_tool_text,
        "files_with_bad_lines": bad_files,
        "bad_lines": bad_lines,
        "turns_total": turns_total,
        "max_turns_per_file": max_turns,
        "max_prompt_tokens": max_prompt_tokens,
        "max_prompt_chars": max_prompt_chars,
        "files_ge_min_turns": ge_min_turns_files,
        "files_gt_16k_tokens": ge_16k_files,
        "files_ge_48k_tokens": ge_48k_files,
    }
    return episodes, info


def audit_orchestrator_sources(
    *,
    orch_root: Path,
    research_root: Path,
    workspace_root: Path,
    tap_path: Path,
    dryrun_traj_root: Path,
    live_traj_dir: Path | None,
    context_threshold: int,
    min_turns: int,
    min_final_tokens: int,
) -> tuple[list[Episode], dict[str, Any]]:
    """Inventory all discoverable orchestrator-native logs/traces read-only."""
    episodes: list[Episode] = []

    serving = {
        "public": _audit_serving_calls_file(
            orch_root / "logs" / "serving_calls" / "serving_calls.jsonl",
            context_threshold=context_threshold,
        ),
        "private": _audit_serving_calls_file(
            orch_root / "logs" / "serving_calls" / "serving_calls.private.jsonl",
            context_threshold=context_threshold,
        ),
    }

    # Live vs dryrun trajectory_artifact files
    live_paths: list[Path] = []
    if live_traj_dir is not None and live_traj_dir.is_dir():
        live_paths = sorted(live_traj_dir.rglob("*.trajectory.jsonl"))
    live_eps, live_info = _audit_trajectory_files(
        live_paths,
        label="orch_live",
        context_threshold=context_threshold,
        min_turns=min_turns,
        min_final_tokens=min_final_tokens,
    )
    episodes.extend(live_eps)

    dryrun_paths: list[Path] = []
    if dryrun_traj_root.is_dir():
        dryrun_paths = [
            p
            for p in sorted(dryrun_traj_root.rglob("*.trajectory.jsonl"))
            if "pytest" not in str(p)
        ]
    dryrun_eps, dryrun_info = _audit_trajectory_files(
        dryrun_paths,
        label="orch_dryrun",
        context_threshold=context_threshold,
        min_turns=min_turns,
        min_final_tokens=min_final_tokens,
    )
    # Keep dryrun separate from live production episodes in inventory; only parseable live eps gate
    dryrun_info["scope_note"] = (
        "Dryrun trajectory artifacts only; none emit repl_tool_use/repl_tool_result text."
    )

    # BEP sandbox traces
    bep_root = orch_root / "data" / "bep_sandbox"
    bep_files = sorted(bep_root.glob("**/traces/*.jsonl")) if bep_root.is_dir() else []
    bep_turns = 0
    for fp in bep_files:
        with fp.open("rb") as fh:
            for raw in fh:
                if raw.strip():
                    bep_turns += 1
    bep_info = {
        "files": len(bep_files),
        "turns": bep_turns,
        "has_per_turn_tool_result_attribution": False,
        "gap_reason": "BEP traces omit tool-output text and full prompt (CF-AB-3/2026-11-01 audit).",
    }

    # Eval summary JSONLs
    eval_dir = research_root / "benchmarks" / "results" / "eval"
    eval_files = (
        [
            p
            for p in sorted(eval_dir.glob("**/*.jsonl"))
            if p.name != "seen_questions.jsonl"
        ]
        if eval_dir.is_dir()
        else []
    )
    eval_role_results = 0
    eval_with_ptok = 0
    eval_ge_thresh = 0
    eval_turns_ge_min = 0
    for fp in eval_files:
        with fp.open("rb") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except ValueError:
                    continue
                rr = d.get("role_results") if isinstance(d, dict) else None
                if not isinstance(rr, dict):
                    continue
                for val in rr.values():
                    if not isinstance(val, dict):
                        continue
                    eval_role_results += 1
                    pt = val.get("prompt_tokens")
                    if isinstance(pt, (int, float)):
                        eval_with_ptok += 1
                        if int(pt) >= context_threshold:
                            eval_ge_thresh += 1
                    trns = val.get("turns")
                    if isinstance(trns, (int, float)) and int(trns) >= min_turns:
                        eval_turns_ge_min += 1
    eval_info = {
        "files": len(eval_files),
        "role_results": eval_role_results,
        "with_prompt_tokens": eval_with_ptok,
        "prompt_tokens_ge_threshold": eval_ge_thresh,
        "turns_ge_min_turns": eval_turns_ge_min,
        "has_per_turn_tool_result_attribution": False,
        "gap_reason": "Eval summaries store per-question totals only, not per-turn tool-result ages.",
    }

    # Inference tap
    if tap_path.is_file():
        tap_events = 0
        tap_prompt_len_rows = 0
        tap_ge_thresh_est = 0
        tap_truncated = 0
        tap_ge_thresh_tasks: set[str] = set()
        char_thresh = context_threshold * CHARS_PER_TOKEN
        with tap_path.open("rb") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                tap_events += 1
                plen = d.get("prompt_len")
                if isinstance(plen, (int, float)):
                    tap_prompt_len_rows += 1
                    if int(plen) >= char_thresh:
                        tap_ge_thresh_est += 1
                        if d.get("task_id"):
                            tap_ge_thresh_tasks.add(str(d["task_id"]))
                if d.get("prompt_truncated") is True:
                    tap_truncated += 1
        tap_info: dict[str, Any] = {
            "present": True,
            "path": sanitize_logical_path(tap_path),
            "events": tap_events,
            "rows_with_prompt_len": tap_prompt_len_rows,
            "prompt_len_ge_threshold_chars_est": tap_ge_thresh_est,
            "unique_tasks_ge_threshold_chars_est": len(tap_ge_thresh_tasks),
            "prompt_truncated_rows": tap_truncated,
            "has_per_turn_tool_result_attribution": False,
            "gap_reason": "Raw HTTP prompt capture without REPL turn-age block attribution.",
        }
    else:
        tap_info = {"present": False, "path": sanitize_logical_path(tap_path)}

    # Progress logs & tool_call_audit & planner_archive
    orch_prog = sorted((orch_root / "logs" / "progress").glob("*.jsonl")) if (orch_root / "logs" / "progress").is_dir() else []
    root_prog = sorted((workspace_root / "logs" / "progress").glob("*.jsonl")) if (workspace_root / "logs" / "progress").is_dir() else []
    tool_audit = orch_root / "logs" / "tool_call_audit.jsonl"
    planner_arch = orch_root / "logs" / "planner_archive.jsonl"
    aux_logs_info = {
        "orchestrator_progress_files": len(orch_prog),
        "workspace_progress_files": len(root_prog),
        "tool_call_audit_present": tool_audit.is_file(),
        "planner_archive_present": planner_arch.is_file(),
        "has_per_turn_tool_result_attribution": False,
        "gap_reason": "Lifecycle/routing/standalone-tool logs without multi-turn resident context.",
    }

    inventory = {
        "serving_calls": serving,
        "trajectory_artifact_live": {
            "path": sanitize_logical_path(live_traj_dir) if live_traj_dir else None,
            **live_info,
        },
        "trajectory_artifact_dryrun": {
            "path": sanitize_logical_path(dryrun_traj_root),
            **dryrun_info,
            "observable_episodes_found": len(dryrun_eps),
        },
        "bep_sandbox": bep_info,
        "eval_summaries": eval_info,
        "inference_tap": tap_info,
        "progress_and_audit_logs": aux_logs_info,
    }
    return episodes, inventory


# ---------------------------------------------------------------------------
# Gate Evaluation & Reporting
# ---------------------------------------------------------------------------


def _evaluate_cohort_threshold(
    summary: dict[str, Any],
    *,
    stale_threshold: float = CF_AKV0_STALE_SHARE_THRESHOLD,
    ge48k_threshold: float = CF_AKV0_GE48K_DECODE_SHARE_THRESHOLD,
) -> dict[str, Any]:
    long_loops = summary["long_loops"]
    n_long = int(long_loops["episode_count"])
    if n_long == 0:
        return {
            "long_loop_count": 0,
            "stale_share_observed_median": None,
            "stale_share_usage_calibrated_median": None,
            "decode_steps_ge_threshold_share": None,
            "meets_stale_threshold_observed": None,
            "meets_stale_threshold_usage_calibrated": None,
            "meets_ge48k_threshold": None,
            "would_trigger_probe_observed": False,
            "would_trigger_probe_usage_calibrated": False,
            "signal": "INSUFFICIENT_DATA",
        }
    obs_med = long_loops["stale_tool_result_share"]["observed_blocks"]["median"]
    eff_med = long_loops["stale_tool_result_share"]["usage_calibrated"]["median"]
    dec_ge48_share = long_loops["decode_steps_above_threshold"][
        "decode_steps_ge_threshold_share"
    ]
    meets_obs = obs_med is not None and obs_med >= stale_threshold
    meets_eff = eff_med is not None and eff_med >= stale_threshold
    meets_48k = dec_ge48_share is not None and dec_ge48_share >= ge48k_threshold
    go_obs = bool(meets_obs and meets_48k)
    go_eff = bool(meets_eff and meets_48k)
    return {
        "long_loop_count": n_long,
        "stale_share_observed_median": obs_med,
        "stale_share_usage_calibrated_median": eff_med,
        "decode_steps_ge_threshold_share": dec_ge48_share,
        "meets_stale_threshold_observed": meets_obs,
        "meets_stale_threshold_usage_calibrated": meets_eff,
        "meets_ge48k_threshold": meets_48k,
        "would_trigger_probe_observed": go_obs,
        "would_trigger_probe_usage_calibrated": go_eff,
        "signal": "GO" if go_eff else "DROP",
    }


def evaluate_cf_akv0_gate(
    *,
    orchestrator_summary: dict[str, Any],
    auxiliary_by_kind: dict[str, dict[str, Any]],
    auxiliary_pooled_summary: dict[str, Any],
    stale_threshold: float = CF_AKV0_STALE_SHARE_THRESHOLD,
    ge48k_threshold: float = CF_AKV0_GE48K_DECODE_SHARE_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate CF-AKV-0 gate strictly on orchestrator_native, with auxiliary reported separately."""
    orch_eval = _evaluate_cohort_threshold(
        orchestrator_summary,
        stale_threshold=stale_threshold,
        ge48k_threshold=ge48k_threshold,
    )
    if orch_eval["long_loop_count"] == 0:
        orch_status = "INSUFFICIENT_ORCHESTRATOR_DATA"
        orch_reason = (
            "Zero eligible orchestrator REPL long loops with per-turn tool-result "
            "attribution exist on disk (live trajectory_artifact with toc_supersede_repl_log "
            "has zero emitted trajectories; dryrun trajectories have max_turns<=5 and zero "
            "repl_tool_use/repl_tool_result events; serving_calls/eval/bep lack per-turn "
            "tool-response block breakdown)."
        )
    else:
        orch_status = "GO" if orch_eval["would_trigger_probe_usage_calibrated"] else "DROP"
        orch_reason = (
            f"Evaluated {orch_eval['long_loop_count']} eligible orchestrator long loops "
            f"(median_stale_share_usage_calibrated={orch_eval['stale_share_usage_calibrated_median']}, "
            f"decode_ge_48k_share={orch_eval['decode_steps_ge_threshold_share']})."
        )

    aux_eval_by_kind = {
        k: _evaluate_cohort_threshold(
            v, stale_threshold=stale_threshold, ge48k_threshold=ge48k_threshold
        )
        for k, v in sorted(auxiliary_by_kind.items())
    }
    aux_pooled_eval = _evaluate_cohort_threshold(
        auxiliary_pooled_summary,
        stale_threshold=stale_threshold,
        ge48k_threshold=ge48k_threshold,
    )

    return {
        "thresholds": {
            "stale_tool_result_median_min": r6(stale_threshold),
            "decode_steps_above_48k_min": r6(ge48k_threshold),
        },
        "orchestrator_gate": {
            "status": orch_status,
            "reason": orch_reason,
            **orch_eval,
        },
        "auxiliary_agent_readout": {
            "conflated_with_orchestrator": False,
            "note": (
                "Auxiliary Claude Code and Codex agent-loop transcripts are non-orchestrator "
                "developer harnesses reported solely as external behavioral context."
            ),
            "pooled": aux_pooled_eval,
            "by_source_kind": aux_eval_by_kind,
        },
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render concise Markdown summary of the CF-AKV-0 screen."""
    gate = report["gate_readout"]
    og = gate["orchestrator_gate"]
    lines = [
        "# CF-AKV-0 Resident-Context Tool-Result Share Screen",
        "",
        f"- **Orchestrator Gate Status:** `{og['status']}`",
        f"- **Reason:** {og['reason']}",
        f"- **Parameters:** `stale_age >= {report['parameters']['stale_age']}`, "
        f"`context_threshold >= {report['parameters']['context_threshold_tokens']}`, "
        f"`long_loop >= {report['parameters']['min_long_loop_turns']} turns & > {report['parameters']['min_long_loop_final_tokens']} tok`",
        "",
        "## Orchestrator-Native Inventory",
    ]
    inv = report["orchestrator_inventory"]
    pub = inv["serving_calls"]["public"]
    priv = inv["serving_calls"]["private"]
    lines.append(
        f"- `serving_calls.jsonl`: {pub.get('records', 0)} calls, "
        f"max_prompt_tokens={pub.get('max_prompt_tokens')}, "
        f"decode>=48K={pub.get('decode_steps_ge_threshold', 0)}/{pub.get('decode_steps_with_tokens', 0)}"
    )
    lines.append(
        f"- `serving_calls.private.jsonl`: {priv.get('records', 0)} calls, "
        f"max_prompt_tokens={priv.get('max_prompt_tokens')}, "
        f"decode>=48K={priv.get('decode_steps_ge_threshold', 0)}/{priv.get('decode_steps_with_tokens', 0)}"
    )
    dry = inv["trajectory_artifact_dryrun"]
    lines.append(
        f"- `trajectory_artifact` (dryrun): {dry['files_discovered']} files, "
        f"files_with_repl_tool_text={dry['files_with_repl_tool_text']}, "
        f"max_turns={dry['max_turns_per_file']}, max_prompt_tokens={dry['max_prompt_tokens']}"
    )
    ev = inv["eval_summaries"]
    lines.append(
        f"- `eval_summaries`: {ev['files']} files, {ev['role_results']} role_results, "
        f"turns>={report['parameters']['min_long_loop_turns']}: {ev['turns_ge_min_turns']}, "
        f"prompt>=48K: {ev['prompt_tokens_ge_threshold']}"
    )
    bep = inv["bep_sandbox"]
    lines.append(f"- `bep_sandbox`: {bep['files']} files, {bep['turns']} turns (no tool output text)")

    lines.extend(["", "## Auxiliary Agent-Loop Transcripts (Separate Cohort)"])
    for kind, readout in sorted(gate["auxiliary_agent_readout"]["by_source_kind"].items()):
        lines.append(
            f"- **{kind}**: long_loops={readout['long_loop_count']}, "
            f"median_stale_share(obs)={readout['stale_share_observed_median']}, "
            f"median_stale_share(usage_cal)={readout['stale_share_usage_calibrated_median']}, "
            f"decode>=48K={readout['decode_steps_ge_threshold_share']}, "
            f"signal=`{readout['signal']}`"
        )
    pooled = gate["auxiliary_agent_readout"]["pooled"]
    lines.append(
        f"- **pooled auxiliary**: long_loops={pooled['long_loop_count']}, "
        f"median_stale_share(obs)={pooled['stale_share_observed_median']}, "
        f"median_stale_share(usage_cal)={pooled['stale_share_usage_calibrated_median']}, "
        f"decode>=48K={pooled['decode_steps_ge_threshold_share']}, "
        f"signal=`{pooled['signal']}`"
    )
    return "\n".join(lines) + "\n"


def run_screen(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    tap_path: Path = DEFAULT_TAP_PATH,
    dryrun_traj_root: Path = DEFAULT_DRYRUN_TRAJ_ROOT,
    live_traj_dir: Path | None = None,
    cc_glob: str | None = DEFAULT_CC_GLOB,
    codex_glob: str | None = DEFAULT_CODEX_GLOB,
    normalized_glob: str | None = None,
    stale_age: int = DEFAULT_STALE_AGE,
    context_threshold: int = DEFAULT_CONTEXT_THRESHOLD_TOKENS,
    min_turns: int = DEFAULT_MIN_LONG_LOOP_TURNS,
    min_final_tokens: int = DEFAULT_MIN_LONG_LOOP_FINAL_TOKENS,
    include_episodes: bool = False,
) -> dict[str, Any]:
    """Run the full read-only CF-AKV-0 screen across orchestrator and auxiliary sources."""
    orch_episodes, orch_inventory = audit_orchestrator_sources(
        orch_root=orch_root,
        research_root=research_root,
        workspace_root=workspace_root,
        tap_path=tap_path,
        dryrun_traj_root=dryrun_traj_root,
        live_traj_dir=live_traj_dir,
        context_threshold=context_threshold,
        min_turns=min_turns,
        min_final_tokens=min_final_tokens,
    )

    aux_episodes: list[Episode] = []
    aux_scan_stats: dict[str, dict[str, int]] = {}

    if cc_glob:
        cc_files = sorted(glob.glob(cc_glob))
        cc_bad = 0
        cc_records = 0
        cc_eps_count = 0
        for idx, fp in enumerate(cc_files):
            with open(fp, "rb") as fh:
                eps, meta = parse_claude_code_lines(
                    fh, source_path=fp, episode_prefix=f"cc_{idx:04d}"
                )
            aux_episodes.extend(eps)
            cc_bad += meta["bad_lines"]
            cc_records += meta["records"]
            cc_eps_count += meta["episodes"]
        aux_scan_stats["claude_code"] = {
            "files": len(cc_files),
            "records": cc_records,
            "bad_lines": cc_bad,
            "episodes": cc_eps_count,
        }

    if codex_glob:
        codex_files = sorted(glob.glob(codex_glob, recursive=True))
        cx_bad = 0
        cx_records = 0
        cx_eps_count = 0
        for idx, fp in enumerate(codex_files):
            with open(fp, "rb") as fh:
                eps, meta = parse_codex_lines(
                    fh, source_path=fp, episode_prefix=f"codex_{idx:04d}"
                )
            aux_episodes.extend(eps)
            cx_bad += meta["bad_lines"]
            cx_records += meta["records"]
            cx_eps_count += meta["episodes"]
        aux_scan_stats["codex"] = {
            "files": len(codex_files),
            "records": cx_records,
            "bad_lines": cx_bad,
            "episodes": cx_eps_count,
        }

    if normalized_glob:
        norm_files = sorted(glob.glob(normalized_glob, recursive=True))
        for idx, fp in enumerate(norm_files):
            raw_obj = json.loads(Path(fp).read_text(encoding="utf-8"))
            ep = parse_normalized_episode_dict(
                raw_obj,
                source_path=fp,
                episode_id=f"norm_{idx:04d}",
            )
            if ep.cohort == "orchestrator_native":
                orch_episodes.append(ep)
            else:
                aux_episodes.append(ep)

    orch_metrics = [
        analyze_episode(
            ep,
            stale_age=stale_age,
            context_threshold=context_threshold,
            min_turns=min_turns,
            min_final_tokens=min_final_tokens,
        )
        for ep in orch_episodes
    ]
    aux_metrics = [
        analyze_episode(
            ep,
            stale_age=stale_age,
            context_threshold=context_threshold,
            min_turns=min_turns,
            min_final_tokens=min_final_tokens,
        )
        for ep in aux_episodes
    ]

    orch_summary = summarize_metrics(orch_metrics, context_threshold=context_threshold)
    aux_kinds = sorted({m.source_kind for m in aux_metrics})
    aux_by_kind = {
        kind: summarize_metrics(
            [m for m in aux_metrics if m.source_kind == kind],
            context_threshold=context_threshold,
        )
        for kind in aux_kinds
    }
    aux_pooled = summarize_metrics(aux_metrics, context_threshold=context_threshold)

    gate_readout = evaluate_cf_akv0_gate(
        orchestrator_summary=orch_summary,
        auxiliary_by_kind=aux_by_kind,
        auxiliary_pooled_summary=aux_pooled,
    )

    payload: dict[str, Any] = {
        "schema": "epyc.cf_akv0_resident_context_screen.v1",
        "task_id": "CF-AKV-0",
        "handoff": "handoffs/active/context-and-token-economy.md:87",
        "claim_refs": ["intake-2590#record", "intake-2596#record"],
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_inference": True,
        "gpu_touches": 0,
        "parameters": {
            "stale_age": stale_age,
            "context_threshold_tokens": context_threshold,
            "min_long_loop_turns": min_turns,
            "min_long_loop_final_tokens": min_final_tokens,
            "chars_per_token_proxy": CHARS_PER_TOKEN,
            "block_kinds": list(BLOCK_KINDS),
        },
        "gate_readout": gate_readout,
        "orchestrator_inventory": orch_inventory,
        "cohorts": {
            "orchestrator_native": orch_summary,
            "auxiliary_agent_transcripts": {
                "scan_stats": aux_scan_stats,
                "pooled": aux_pooled,
                "by_source_kind": aux_by_kind,
            },
        },
    }
    if include_episodes:
        payload["episodes"] = [
            {
                **asdict(m),
                "stale_tool_result_share": r6(m.stale_tool_result_share),
                "usage_calibrated_stale_share": r6(m.usage_calibrated_stale_share),
                "token_turns_stale_share": r6(m.token_turns_stale_share),
                "usage_calibrated_token_turns_stale_share": r6(
                    m.usage_calibrated_token_turns_stale_share
                ),
            }
            for m in (orch_metrics + aux_metrics)
        ]

    violations = check_hygiene(payload)
    if violations:
        raise ValueError(f"Output failed hygiene check: {violations}")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stale-age", type=int, default=DEFAULT_STALE_AGE)
    ap.add_argument(
        "--context-threshold", type=int, default=DEFAULT_CONTEXT_THRESHOLD_TOKENS
    )
    ap.add_argument("--min-turns", type=int, default=DEFAULT_MIN_LONG_LOOP_TURNS)
    ap.add_argument(
        "--min-final-tokens", type=int, default=DEFAULT_MIN_LONG_LOOP_FINAL_TOKENS
    )
    ap.add_argument("--orchestrator-root", type=Path, default=DEFAULT_ORCH_ROOT)
    ap.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    ap.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    ap.add_argument("--tap-path", type=Path, default=DEFAULT_TAP_PATH)
    ap.add_argument(
        "--dryrun-trajectory-root", type=Path, default=DEFAULT_DRYRUN_TRAJ_ROOT
    )
    ap.add_argument("--live-trajectory-dir", type=Path, default=None)
    ap.add_argument("--cc-glob", default=DEFAULT_CC_GLOB)
    ap.add_argument("--no-cc", action="store_true")
    ap.add_argument("--codex-glob", default=DEFAULT_CODEX_GLOB)
    ap.add_argument("--no-codex", action="store_true")
    ap.add_argument("--normalized-glob", default=None)
    ap.add_argument("--include-episodes", action="store_true")
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--output-md", type=Path, default=None)
    ap.add_argument(
        "--format", choices=("json", "markdown", "both"), default="json"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_screen(
        orch_root=args.orchestrator_root,
        research_root=args.research_root,
        workspace_root=args.workspace_root,
        tap_path=args.tap_path,
        dryrun_traj_root=args.dryrun_trajectory_root,
        live_traj_dir=args.live_trajectory_dir,
        cc_glob=None if args.no_cc else args.cc_glob,
        codex_glob=None if args.no_codex else args.codex_glob,
        normalized_glob=args.normalized_glob,
        stale_age=args.stale_age,
        context_threshold=args.context_threshold,
        min_turns=args.min_turns,
        min_final_tokens=args.min_final_tokens,
        include_episodes=args.include_episodes,
    )
    json_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    md_text = render_markdown_summary(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json_text, encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    if args.format == "json":
        sys.stdout.write(json_text)
    elif args.format == "markdown":
        sys.stdout.write(md_text)
    else:
        sys.stdout.write(json_text)
        sys.stdout.write("\n")
        sys.stdout.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
