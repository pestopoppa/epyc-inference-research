#!/usr/bin/env python3
"""AK-lineage-S3: offline parent->child semantic-delta vs raw planner-context token audit.

Read-only (`mode=ro`, scalar columns only), zero inference, deterministic.

Scans every campaign `experiments.db` under `/mnt/raid0/llm/autokernel/` (or caller-supplied
stores), reconstructs multi-step parent->child proposal lineages, and measures exact token
counts (using exact Qwen3-4B BPE via `HFJsonBpeBackend` when `tokenizer.json` is available,
with clearly labelled `char_div_4` / regex-word secondary counters or fallback) across
rolling planner rounds (`window=40`, `limit=12`) for:

1. ``raw_full_proposal_context`` — full proposal records (`statement`, `falsifier`,
   `refusal_reason`, status, target, mechanism, same-epoch effect) per recalled prior row
   (DeltaEvolve `intake-1442` full-snapshot baseline) plus `Always shown` pinned rows.
2. ``live_render_context`` — AutoKernel's live ``actor_render.render_context`` output
   over the identical ``prior_experiments`` window (which already drops `statement` and
   `falsifier` on non-superseded rows, while printing full unclipped `refusal_reason` and
   full `superseded` blocks).
3. ``delta_rendered_context`` — parent->child semantic-delta rendering (`FROM/TO`,
   `OLD/NEW/HYPOTHESIS`, qualitative `OUTCOME` per DeltaEvolve Eq. 7) preserving all
   structured governance fields (`attempt_id`, `parent_ref`, `mechanism_id`,
   `target_surface`, `target_symbol`, `status`, `epoch`, `edit_label`) and `Always shown`
   pinned safety rows.

Verdict contract:
- Checks lossless structured field recovery (100% round-trip parse of every rendered
  proposal's structured fields) and technical identifier/parameter recall.
- Emits ``ADOPT_DELTA_RENDERING`` iff material token reduction >= 15.0% holds against
  BOTH the raw full-proposal baseline AND AutoKernel's live ``actor_render.render_context``
  with 100% lossless structured fields; otherwise emits ``DECLINE_WITH_NUMBER`` with the
  exact measured deltas against both baselines.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys
from typing import Any, Callable, Mapping, Sequence

_KERNEL_RND = Path(__file__).resolve().parents[2]
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel.loop import actor_render  # noqa: E402
from autokernel.loop import lineage_edit_diagnostics as led  # noqa: E402

SCHEMA = "epyc.autokernel.lineage_s3_delta_tokens.v1"
DEFAULT_STORES_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_TOKENIZER_JSON = Path(
    "/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507/tokenizer.json"
)
DEFAULT_WINDOW = 40
DEFAULT_LIMIT = 12
ADOPT_THRESHOLD_PCT = 15.0

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_TECH_TOKEN_RE = re.compile(
    r"\b(?:[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+|"
    r"[A-Z][A-Z0-9_]{2,}|"
    r"0x[0-9a-fA-F]+|"
    r"\d+(?:\.\d+)?%?)\b"
)
_DELTA_HEADER_RE = re.compile(
    r"^- \[(?P<aid>[^\]]+)\] FROM: (?P<parent>\S+) -> TO: `(?P<mech>[^`]*)` "
    r"\(`(?P<surface>[^`]*)`::`(?P<symbol>[^`]*)`\) "
    r"\[edit:(?P<edit>[^;]+); status:(?P<status>[^;]+); epoch:(?P<epoch>same|stale)\]$"
)
_WORD_SURROGATE_RE = re.compile(r"[^\W\d]+|\d{1,3}|[^\w\s]+|\n", re.UNICODE)

QUALITATIVE_OUTCOMES: tuple[str, ...] = (
    "Improved",
    "Degraded",
    "Neutral (inside noise floor)",
    "Improved (unqualified)",
    "Degraded (unqualified)",
    "Neutral (unqualified)",
    "Rejected (hypothesis)",
    "Rejected (patch)",
    "Gate-blocked",
    "Refused (formation)",
    "Superseded (unmeasured)",
    "Authoring-failed",
    "Abstained/No-eval",
)


# ---------------------------------------------------------------------------
# Tokenizer abstraction (exact HFJsonBpeBackend primary, explicit fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenCounter:
    name: str
    exact: bool
    source_path: str | None
    source_sha256: str | None
    vocab_size: int | None
    count_fn: Callable[[str], int]

    def count(self, text: str) -> int:
        if not text:
            return 0
        return int(self.count_fn(text))

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "exact_bpe": self.exact,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "vocab_size": self.vocab_size,
        }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _char4_count(text: str) -> int:
    return (len(text) + 3) // 4


def _regex_word_count(text: str) -> int:
    return len(_WORD_SURROGATE_RE.findall(text))


def build_token_counter(
    tokenizer_json: Path | None = DEFAULT_TOKENIZER_JSON,
    *,
    allow_fallback: bool = True,
) -> TokenCounter:
    """Build exact Qwen3-4B BPE token counter, or declared char/4 fallback."""
    if tokenizer_json is not None and Path(tokenizer_json).is_file():
        tok_path = Path(tokenizer_json)
        ntc_path = Path(__file__).resolve().parents[3] / "benchmark" / "nariq_trace_corpus.py"
        if ntc_path.is_file():
            spec = importlib.util.spec_from_file_location("_ak_s3_ntc", ntc_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                backend = mod.HFJsonBpeBackend(tok_path)
                cache: dict[str, int] = {}

                def _count_bpe(text: str) -> int:
                    hit = cache.get(text)
                    if hit is not None:
                        return hit
                    val = len(backend.encode(text))
                    if len(cache) < 32_768:
                        cache[text] = val
                    return val

                return TokenCounter(
                    name="hf-json-bpe:Qwen3-4B-Instruct-2507",
                    exact=True,
                    source_path=str(tok_path),
                    source_sha256=_file_sha256(tok_path),
                    vocab_size=len(backend.vocab),
                    count_fn=_count_bpe,
                )
    if not allow_fallback:
        raise FileNotFoundError(
            f"exact tokenizer.json not available at {tokenizer_json}"
        )
    return TokenCounter(
        name="fallback:char4-ceil",
        exact=False,
        source_path=None,
        source_sha256=None,
        vocab_size=None,
        count_fn=_char4_count,
    )


# ---------------------------------------------------------------------------
# Data model & read-only SQLite store loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProposalRow:
    attempt_id: str
    recorded_at: str
    campaign_id: str
    epoch_sha256: str
    mechanism_id: str
    target_surface: str
    target_symbol: str
    statement: str
    falsifier: str
    status: str
    effect_fraction: float | None
    refusal_reason: str
    spawn_parent: str | None
    branch_id: str | None
    depth: int | None

    def as_prior_dict(self, *, current_epoch: str) -> dict[str, Any]:
        same_epoch = bool(self.epoch_sha256 and self.epoch_sha256 == current_epoch)
        return {
            "attempt_id": self.attempt_id,
            "recorded_at": self.recorded_at,
            "campaign_id": self.campaign_id,
            "epoch_sha256": self.epoch_sha256,
            "mechanism_id": self.mechanism_id,
            "target_surface": self.target_surface,
            "target_symbol": self.target_symbol,
            "statement": self.statement,
            "falsifier": self.falsifier or None,
            "status": self.status,
            "effect_fraction": self.effect_fraction if same_epoch else None,
            "refusal_reason": self.refusal_reason or None,
            "same_epoch": same_epoch,
            "stale_epoch": not same_epoch,
            "comparable_measurement": same_epoch,
        }


@dataclass(frozen=True)
class LineageNode:
    row: ProposalRow
    parent_ref: str
    parent_attempt_id: str | None
    edge_type: str  # same_mechanism_retry | same_symbol_refinement | champion_continuation | anchor_root
    edit_label: str
    qualitative_outcome: str
    old_summary: str
    new_delta: str
    hypothesis_delta: str
    outcome_note: str
    novel_tech_tokens: tuple[str, ...]


def discover_stores(stores_root: Path = DEFAULT_STORES_ROOT) -> list[Path]:
    """Return all `experiments.db` paths under `stores_root` in sorted order."""
    return sorted(p for p in Path(stores_root).rglob("experiments.db") if p.is_file())


def load_proposals(db_path: Path) -> tuple[int, list[ProposalRow]]:
    """Read scalar columns from an `experiments.db` strictly read-only (`mode=ro`)."""
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "experiments" not in tables:
            return 0, []
        cols = {r[1] for r in con.execute("PRAGMA table_info(experiments)")}
        total_rows = int(con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
        if "statement" not in cols:
            return total_rows, []
        has_sp = "spawn_parent" in cols
        has_br = "branch_id" in cols
        has_depth = "depth" in cols
        query = (
            "SELECT attempt_id, recorded_at, campaign_id, epoch_sha256, mechanism_id, "
            "target_surface, target_symbol, statement, falsifier, status, "
            "effect_fraction, refusal_reason, "
            f"{'spawn_parent' if has_sp else 'NULL'}, "
            f"{'branch_id' if has_br else 'NULL'}, "
            f"{'depth' if has_depth else 'NULL'} "
            "FROM experiments "
            "WHERE statement IS NOT NULL AND TRIM(statement) != '' "
            "ORDER BY recorded_at, rowid"
        )
        raw_rows = con.execute(query).fetchall()
    finally:
        con.close()

    proposals: list[ProposalRow] = []
    for item in raw_rows:
        eff = item[10]
        if isinstance(eff, (int, float)) and not isinstance(eff, bool) and eff == eff:
            eff_val: float | None = float(eff)
        else:
            eff_val = None
        depth = item[14]
        depth_val = int(depth) if isinstance(depth, int) and not isinstance(depth, bool) else None
        proposals.append(
            ProposalRow(
                attempt_id=str(item[0] or ""),
                recorded_at=str(item[1] or ""),
                campaign_id=str(item[2] or ""),
                epoch_sha256=str(item[3] or ""),
                mechanism_id=str(item[4] or "(unnamed)"),
                target_surface=str(item[5] or ""),
                target_symbol=str(item[6] or ""),
                statement=str(item[7] or "").strip(),
                falsifier=str(item[8] or "").strip(),
                status=str(item[9] or "unknown"),
                effect_fraction=eff_val,
                refusal_reason=str(item[11] or "").strip(),
                spawn_parent=str(item[12]) if item[12] else None,
                branch_id=str(item[13]) if item[13] else None,
                depth=depth_val,
            )
        )
    return total_rows, proposals


# ---------------------------------------------------------------------------
# Qualitative outcome & semantic-delta construction (DeltaEvolve Eq. 7)
# ---------------------------------------------------------------------------


def qualitative_outcome(status: str, effect_fraction: float | None) -> str:
    """Map recorded status (+ sign when unqualified) to DeltaEvolve qualitative outcome."""
    st = (status or "").strip().lower()
    if st in ("kept", "keep_candidate"):
        return "Improved"
    if st == "regression":
        return "Degraded"
    if st == "measured_null":
        return "Neutral (inside noise floor)"
    if st == "runtime_observed":
        if effect_fraction is not None and effect_fraction > 0:
            return "Improved (unqualified)"
        if effect_fraction is not None and effect_fraction < 0:
            return "Degraded (unqualified)"
        return "Neutral (unqualified)"
    if st == "hypothesis_rejected":
        return "Rejected (hypothesis)"
    if st == "patch_rejected":
        return "Rejected (patch)"
    if st in ("gate_refused", "integrity_refused", "scope_blocked", "runtime_refused"):
        return "Gate-blocked"
    if st in ("refused_at_formation", "refused_duplicate"):
        return "Refused (formation)"
    if st == "superseded":
        return "Superseded (unmeasured)"
    if st in ("authoring_failed", "authoring_harness_failure", "patch_rounds_exhausted", "resume_rejected"):
        return "Authoring-failed"
    return "Abstained/No-eval"


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _clauses(text: str) -> list[str]:
    clean = _normalize_ws(text)
    if not clean:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    return parts or [clean]


def _short_clause(text: str, max_chars: int = 180) -> str:
    parts = _clauses(text)
    if not parts:
        return "none"
    head = parts[0]
    if len(head) <= max_chars:
        return head
    return head[: max_chars - 3].rstrip() + "..."


def _clause_key(clause: str) -> str:
    return re.sub(r"[^a-z0-9_]+", " ", clause.lower()).strip()


def _tech_tokens(text: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for tok in _TECH_TOKEN_RE.findall(text):
        seen.setdefault(tok, None)
    return tuple(seen.keys())


def _novel_statement_delta(
    parent_stmt: str | None,
    child_stmt: str,
    *,
    parent_ref: str,
    max_chars: int = 240,
) -> tuple[str, tuple[str, ...]]:
    """Extract novel child clauses relative to parent statement, preserving tech tokens."""
    child_norm = _normalize_ws(child_stmt)
    if parent_stmt is not None and _normalize_ws(parent_stmt) == child_norm:
        return f"unchanged proposal (retry of {parent_ref})", ()

    child_clauses = _clauses(child_norm)
    parent_keys = {_clause_key(c) for c in _clauses(parent_stmt or "")} if parent_stmt else set()
    parent_tech = set(_tech_tokens(parent_stmt or "")) if parent_stmt else set()

    novel = [c for c in child_clauses if _clause_key(c) not in parent_keys]
    if not novel:
        novel = child_clauses[:1]

    # Build concise delta while retaining novel technical identifiers/numbers.
    joined = novel[0]
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    novel_tech = tuple(
        tok for tok in _tech_tokens(" ".join(novel)) if tok not in parent_tech
    )
    missing_tech = [tok for tok in novel_tech if tok not in joined]
    if missing_tech:
        extra = ", ".join(missing_tech[:8])
        joined = f"{joined} [params: {extra}]"
    return joined, novel_tech


def _compact_hypothesis(
    parent_falsifier: str | None,
    child_falsifier: str,
    child_stmt: str,
    *,
    parent_ref: str,
    max_chars: int = 160,
) -> str:
    """Concise falsifiable delta claim; deduplicates repeated boilerplate falsifiers."""
    cf = _normalize_ws(child_falsifier)
    pf = _normalize_ws(parent_falsifier or "")
    if cf and pf and cf == pf:
        return f"same falsifier as {parent_ref}"
    if cf:
        # Drop boilerplate prefix if child repeats parent's leading sentence.
        c_parts = _clauses(cf)
        p_keys = {_clause_key(c) for c in _clauses(pf)} if pf else set()
        novel = [c for c in c_parts if _clause_key(c) not in p_keys]
        pick = novel[0] if novel else c_parts[0]
        return pick if len(pick) <= max_chars else pick[: max_chars - 3].rstrip() + "..."
    return _short_clause(child_stmt, max_chars=max_chars)


def _compact_outcome_note(
    status: str,
    refusal_reason: str,
    parent_refusal: str | None,
    *,
    parent_ref: str,
    max_chars: int = 140,
) -> str:
    """Distill raw refusal prose to its lead diagnostic sentence (deduped vs parent)."""
    rr = _normalize_ws(refusal_reason)
    if not rr:
        return status
    pr = _normalize_ws(parent_refusal or "")
    if pr and rr == pr:
        return f"same refusal as {parent_ref}"
    return _short_clause(rr, max_chars=max_chars)


def build_lineage(proposals: Sequence[ProposalRow]) -> list[LineageNode]:
    """Reconstruct deterministic parent->child semantic-delta nodes in chronological order."""
    nodes: list[LineageNode] = []
    last_by_mech: dict[tuple[str, str], ProposalRow] = {}
    last_by_sym: dict[tuple[str, str, str], ProposalRow] = {}
    last_kept: dict[str, ProposalRow] = {}

    for row in proposals:
        camp = row.campaign_id or "_store"
        mech_key = (camp, row.mechanism_id)
        sym_key = (camp, row.target_surface, row.target_symbol)

        parent: ProposalRow | None = None
        if row.mechanism_id and row.mechanism_id != "(unnamed)" and mech_key in last_by_mech:
            parent = last_by_mech[mech_key]
            edge_type = "same_mechanism_retry"
        elif row.target_symbol and sym_key in last_by_sym:
            parent = last_by_sym[sym_key]
            edge_type = "same_symbol_refinement"
        elif camp in last_kept:
            parent = last_kept[camp]
            edge_type = "champion_continuation"
        else:
            edge_type = "anchor_root"

        if parent is not None:
            parent_ref = parent.attempt_id[:10]
            parent_aid: str | None = parent.attempt_id
            old_summary = (
                f"{parent.mechanism_id} ({qualitative_outcome(parent.status, parent.effect_fraction)}): "
                f"{_short_clause(parent.statement, max_chars=110)}"
            )
            new_delta, novel_tech = _novel_statement_delta(
                parent.statement, row.statement, parent_ref=parent_ref
            )
            hyp_delta = _compact_hypothesis(
                parent.falsifier, row.falsifier, row.statement, parent_ref=parent_ref
            )
            outcome_note = _compact_outcome_note(
                row.status, row.refusal_reason, parent.refusal_reason, parent_ref=parent_ref
            )
        else:
            anchor_id = (row.spawn_parent or row.epoch_sha256 or "root")[:10]
            parent_ref = f"anchor:{anchor_id}"
            parent_aid = None
            old_summary = f"anchor baseline ({anchor_id})"
            new_delta, novel_tech = _novel_statement_delta(
                None, row.statement, parent_ref=parent_ref
            )
            hyp_delta = _compact_hypothesis(
                None, row.falsifier, row.statement, parent_ref=parent_ref
            )
            outcome_note = _compact_outcome_note(
                row.status, row.refusal_reason, None, parent_ref=parent_ref
            )

        nodes.append(
            LineageNode(
                row=row,
                parent_ref=parent_ref,
                parent_attempt_id=parent_aid,
                edge_type=edge_type,
                edit_label=led.classify(row.statement),
                qualitative_outcome=qualitative_outcome(row.status, row.effect_fraction),
                old_summary=old_summary,
                new_delta=new_delta,
                hypothesis_delta=hyp_delta,
                outcome_note=outcome_note,
                novel_tech_tokens=novel_tech,
            )
        )

        if row.mechanism_id and row.mechanism_id != "(unnamed)":
            last_by_mech[mech_key] = row
        if row.target_symbol:
            last_by_sym[sym_key] = row
        if row.status in ("kept", "keep_candidate"):
            last_kept[camp] = row

    return nodes


# ---------------------------------------------------------------------------
# Rendering arms: raw full proposal vs live actor_render vs semantic delta
# ---------------------------------------------------------------------------


def _pinned_rows(prior_dicts: Sequence[Mapping[str, Any]], limit: int) -> list[Mapping[str, Any]]:
    """Mirror `actor_render.render_context`'s Always-shown pinned selection."""
    newest_ids = {id(row) for row in list(prior_dicts)[:limit]}
    pinned_kept: list[Mapping[str, Any]] = []
    seen_kept: set[Any] = set()
    for row in prior_dicts:
        if id(row) in newest_ids or not row.get("same_epoch"):
            continue
        if row.get("status") not in ("kept", "keep_candidate"):
            continue
        key = row.get("attempt_id") or id(row)
        if key in seen_kept:
            continue
        seen_kept.add(key)
        pinned_kept.append(row)

    pinned_abs: list[Mapping[str, Any]] = []
    seen_fams: set[str] = set()
    for row in prior_dicts:
        if id(row) in newest_ids or not row.get("same_epoch"):
            continue
        if row.get("status") not in ("abstained", "measured_null"):
            continue
        family = (
            actor_render._mechanism_family(row)
            or str(row.get("mechanism_id") or "")
            or "(unlabeled)"
        )
        if family in seen_fams:
            continue
        seen_fams.add(family)
        pinned_abs.append(row)

    cap = max(limit * 4, 40)
    return (pinned_kept + pinned_abs)[:cap]


def render_raw_full_proposal_context(
    prior_nodes: Sequence[LineageNode],
    prior_dicts: Sequence[Mapping[str, Any]],
    *,
    current_epoch: str,
    limit: int = DEFAULT_LIMIT,
) -> str:
    """Baseline A: raw full-proposal history (statement + falsifier + refusal per row)."""
    lines: list[str] = ["## Prior proposals (raw full history)"]
    for node in list(prior_nodes)[:limit]:
        r = node.row
        same_epoch = bool(r.epoch_sha256 and r.epoch_sha256 == current_epoch)
        eff = (
            f"{r.effect_fraction * 100:+.3f}%"
            if (same_epoch and r.effect_fraction is not None)
            else "n/a"
        )
        epoch_tag = "same" if same_epoch else "stale"
        lines.append(
            f"- [{r.attempt_id[:10]}] `{r.mechanism_id}` "
            f"(`{r.target_surface}`::`{r.target_symbol}`) "
            f"status={r.status} effect={eff} epoch={epoch_tag}"
        )
        lines.append(f"  statement: {r.statement}")
        if r.falsifier:
            lines.append(f"  falsifier: {r.falsifier}")
        if r.refusal_reason:
            lines.append(f"  refusal: {r.refusal_reason}")

    pinned = _pinned_rows(prior_dicts, limit)
    if pinned:
        lines.append("")
        lines.append("### Always shown")
        for row in pinned:
            reason = (row.get("refusal_reason") or row.get("statement") or "")[:160]
            lines.append(
                f"- {row.get('status')} `{row.get('mechanism_id')}` "
                f"({row.get('target_surface')}::{row.get('target_symbol')}) — {reason}"
            )
    return "\n".join(lines)


_PROPOSAL_SECTION_PREFIXES: tuple[str, ...] = (
    "## Formed but never measured",
    "## Already tried",
)


def split_live_actor_sections(live_rendered: str) -> tuple[str, str]:
    """Split `actor_render.render_context` into `(governance_sections, proposal_sections)`.

    Ensures strictly apples-to-apples comparison: governance blocks (`ALREADY IMPLEMENTED`,
    `DIMINISHING-RETURNS`, `Family-level diminishing returns`, `Characterised`, profile
    headers) are never dropped when swapping proposal rendering to semantic deltas.
    """
    gov_lines: list[str] = []
    prop_lines: list[str] = []
    in_proposal = False
    for line in live_rendered.splitlines():
        if line.startswith("## "):
            in_proposal = any(line.startswith(p) for p in _PROPOSAL_SECTION_PREFIXES)
        if in_proposal:
            prop_lines.append(line)
        else:
            gov_lines.append(line)
    return "\n".join(gov_lines).strip(), "\n".join(prop_lines).strip()


def render_live_actor_context(
    prior_dicts: Sequence[Mapping[str, Any]],
    *,
    limit: int = DEFAULT_LIMIT,
) -> str:
    """Baseline B: AutoKernel's live `actor_render.render_context` over `prior_experiments`."""
    return actor_render.render_context({"prior_experiments": list(prior_dicts)}, limit=limit)


def render_semantic_delta_context(
    prior_nodes: Sequence[LineageNode],
    prior_dicts: Sequence[Mapping[str, Any]],
    *,
    current_epoch: str,
    limit: int = DEFAULT_LIMIT,
) -> str:
    """Treatment: parent->child semantic deltas (FROM/TO, OLD/NEW/HYPOTHESIS, qualitative OUTCOME)."""
    lines: list[str] = ["## Prior proposals (parent->child semantic deltas)"]
    for node in list(prior_nodes)[:limit]:
        r = node.row
        epoch_tag = "same" if (r.epoch_sha256 and r.epoch_sha256 == current_epoch) else "stale"
        lines.append(
            f"- [{r.attempt_id[:10]}] FROM: {node.parent_ref} -> TO: `{r.mechanism_id}` "
            f"(`{r.target_surface}`::`{r.target_symbol}`) "
            f"[edit:{node.edit_label}; status:{r.status}; epoch:{epoch_tag}]"
        )
        lines.append(f"  OLD: {node.old_summary}")
        lines.append(f"  NEW: {node.new_delta}")
        lines.append(f"  HYPOTHESIS: {node.hypothesis_delta}")
        lines.append(f"  OUTCOME: {node.qualitative_outcome} — {node.outcome_note}")

    pinned = _pinned_rows(prior_dicts, limit)
    if pinned:
        lines.append("")
        lines.append("### Always shown")
        for row in pinned:
            q_out = qualitative_outcome(str(row.get("status") or ""), row.get("effect_fraction"))
            lines.append(
                f"- {row.get('status')} `{row.get('mechanism_id')}` "
                f"(`{row.get('target_surface')}`::`{row.get('target_symbol')}`) [{q_out}]"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lossless round-trip verification
# ---------------------------------------------------------------------------


def parse_delta_entries(rendered: str) -> list[dict[str, str]]:
    """Parse rendered semantic-delta blocks back into structured dictionaries."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in rendered.splitlines():
        if line.startswith("### Always shown"):
            break
        m = _DELTA_HEADER_RE.match(line)
        if m:
            if current is not None:
                entries.append(current)
            current = dict(m.groupdict())
            continue
        if current is not None:
            for field in ("OLD", "NEW", "HYPOTHESIS", "OUTCOME"):
                prefix = f"  {field}: "
                if line.startswith(prefix):
                    current[field] = line[len(prefix) :].strip()
                    break
    if current is not None:
        entries.append(current)
    return entries


def verify_lossless_round(
    rendered: str,
    expected_nodes: Sequence[LineageNode],
    *,
    current_epoch: str,
) -> dict[str, Any]:
    """Verify 100% structured field recovery + novel tech-token retention for one round."""
    parsed = parse_delta_entries(rendered)
    expected = list(expected_nodes)
    count_match = len(parsed) == len(expected)
    field_mismatches = 0
    missing_markers = 0
    invalid_qualitative = 0
    tech_total = 0
    tech_retained = 0

    for got, node in zip(parsed, expected):
        r = node.row
        exp_epoch = "same" if (r.epoch_sha256 and r.epoch_sha256 == current_epoch) else "stale"
        ok_fields = (
            got.get("aid") == r.attempt_id[:10]
            and got.get("parent") == node.parent_ref
            and got.get("mech") == r.mechanism_id
            and got.get("surface") == r.target_surface
            and got.get("symbol") == r.target_symbol
            and got.get("edit") == node.edit_label
            and got.get("status") == r.status
            and got.get("epoch") == exp_epoch
        )
        if not ok_fields:
            field_mismatches += 1
        if any(not got.get(k) for k in ("OLD", "NEW", "HYPOTHESIS", "OUTCOME")):
            missing_markers += 1
        out_str = got.get("OUTCOME", "")
        if not out_str.startswith(node.qualitative_outcome):
            invalid_qualitative += 1
        body = f"{got.get('NEW', '')} {got.get('HYPOTHESIS', '')}"
        for tok in node.novel_tech_tokens:
            tech_total += 1
            if tok in body:
                tech_retained += 1

    if not count_match:
        field_mismatches += abs(len(parsed) - len(expected))

    lossless_fields = (
        count_match
        and field_mismatches == 0
        and missing_markers == 0
        and invalid_qualitative == 0
    )
    return {
        "entries_expected": len(expected),
        "entries_parsed": len(parsed),
        "lossless_fields": lossless_fields,
        "field_mismatches": field_mismatches,
        "missing_markers": missing_markers,
        "invalid_qualitative": invalid_qualitative,
        "novel_tech_tokens_total": tech_total,
        "novel_tech_tokens_retained": tech_retained,
    }


# ---------------------------------------------------------------------------
# Per-store and cross-store offline evaluation
# ---------------------------------------------------------------------------


def _reduction_pct(baseline: int, treatment: int) -> float:
    if baseline <= 0:
        return 0.0
    return round(((baseline - treatment) / baseline) * 100.0, 2)


def _summarize_series(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"total": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0}
    return {
        "total": int(sum(values)),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": int(min(values)),
        "max": int(max(values)),
    }


def evaluate_store(
    db_path: Path,
    counter: TokenCounter,
    *,
    stores_root: Path | None = None,
    window: int = DEFAULT_WINDOW,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Measure raw vs live-render vs semantic-delta token counts over one real store."""
    resolved = Path(db_path).resolve()
    rel = (
        str(resolved.relative_to(Path(stores_root).resolve()))
        if stores_root is not None and resolved.is_relative_to(Path(stores_root).resolve())
        else resolved.name
    )
    total_rows, proposals = load_proposals(resolved)
    if len(proposals) < 2:
        return {
            "store": rel,
            "sha256": _file_sha256(resolved),
            "eligible": False,
            "exclusion_reason": f"fewer than 2 statement rows (total_rows={total_rows}, statement_rows={len(proposals)})",
            "total_rows": total_rows,
            "statement_rows": len(proposals),
            "rounds_evaluated": 0,
        }

    nodes = build_lineage(proposals)
    edge_counts: dict[str, int] = {}
    for n in nodes:
        edge_counts[n.edge_type] = edge_counts.get(n.edge_type, 0) + 1

    raw_full_toks: list[int] = []
    live_prop_toks: list[int] = []
    live_full_toks: list[int] = []
    delta_prop_toks: list[int] = []
    delta_full_toks: list[int] = []
    raw_full_char4: list[int] = []
    live_prop_char4: list[int] = []
    delta_prop_char4: list[int] = []

    lossless_rounds = 0
    total_entries_checked = 0
    total_field_mismatches = 0
    total_missing_markers = 0
    total_invalid_qual = 0
    total_tech = 0
    total_tech_retained = 0

    for idx in range(1, len(nodes)):
        current_epoch = nodes[idx].row.epoch_sha256
        start = max(0, idx - window)
        prior_nodes = list(reversed(nodes[start:idx]))
        prior_dicts = [n.row.as_prior_dict(current_epoch=current_epoch) for n in prior_nodes]

        raw_full = render_raw_full_proposal_context(
            prior_nodes, prior_dicts, current_epoch=current_epoch, limit=limit
        )
        live_full = render_live_actor_context(prior_dicts, limit=limit)
        gov_sections, live_prop = split_live_actor_sections(live_full)
        delta_prop = render_semantic_delta_context(
            prior_nodes, prior_dicts, current_epoch=current_epoch, limit=limit
        )
        delta_full = f"{gov_sections}\n\n{delta_prop}" if gov_sections else delta_prop

        raw_full_toks.append(counter.count(raw_full))
        live_prop_toks.append(counter.count(live_prop))
        live_full_toks.append(counter.count(live_full))
        delta_prop_toks.append(counter.count(delta_prop))
        delta_full_toks.append(counter.count(delta_full))

        raw_full_char4.append(_char4_count(raw_full))
        live_prop_char4.append(_char4_count(live_prop))
        delta_prop_char4.append(_char4_count(delta_prop))

        chk = verify_lossless_round(
            delta_prop, prior_nodes[:limit], current_epoch=current_epoch
        )
        if chk["lossless_fields"]:
            lossless_rounds += 1
        total_entries_checked += chk["entries_expected"]
        total_field_mismatches += chk["field_mismatches"]
        total_missing_markers += chk["missing_markers"]
        total_invalid_qual += chk["invalid_qualitative"]
        total_tech += chk["novel_tech_tokens_total"]
        total_tech_retained += chk["novel_tech_tokens_retained"]

    rounds = len(delta_prop_toks)
    rf_tot = sum(raw_full_toks)
    lp_tot = sum(live_prop_toks)
    lf_tot = sum(live_full_toks)
    dp_tot = sum(delta_prop_toks)
    df_tot = sum(delta_full_toks)

    return {
        "store": rel,
        "sha256": _file_sha256(resolved),
        "eligible": True,
        "total_rows": total_rows,
        "statement_rows": len(proposals),
        "rounds_evaluated": rounds,
        "lineage_edges": dict(sorted(edge_counts.items())),
        "non_root_parent_fraction": round(
            (len(nodes) - edge_counts.get("anchor_root", 0)) / len(nodes), 4
        ),
        "tokens": {
            "raw_full_proposal": _summarize_series(raw_full_toks),
            "live_proposal_sections": _summarize_series(live_prop_toks),
            "semantic_delta": _summarize_series(delta_prop_toks),
            "live_full_planner_context": _summarize_series(live_full_toks),
            "delta_full_planner_context": _summarize_series(delta_full_toks),
            "delta_vs_raw_full_tokens": dp_tot - rf_tot,
            "reduction_vs_raw_full_pct": _reduction_pct(rf_tot, dp_tot),
            "delta_vs_live_proposal_tokens": dp_tot - lp_tot,
            "reduction_vs_live_proposal_pct": _reduction_pct(lp_tot, dp_tot),
            "delta_vs_live_full_context_tokens": df_tot - lf_tot,
            "reduction_vs_live_full_context_pct": _reduction_pct(lf_tot, df_tot),
        },
        "char4_crosscheck": {
            "raw_full_total": sum(raw_full_char4),
            "live_proposal_total": sum(live_prop_char4),
            "semantic_delta_total": sum(delta_prop_char4),
            "reduction_vs_raw_full_pct": _reduction_pct(sum(raw_full_char4), sum(delta_prop_char4)),
            "reduction_vs_live_proposal_pct": _reduction_pct(sum(live_prop_char4), sum(delta_prop_char4)),
        },
        "lossless_check": {
            "all_rounds_field_lossless": lossless_rounds == rounds,
            "lossless_rounds": lossless_rounds,
            "rounds_checked": rounds,
            "entries_checked": total_entries_checked,
            "field_mismatches": total_field_mismatches,
            "missing_markers": total_missing_markers,
            "invalid_qualitative": total_invalid_qual,
            "novel_tech_tokens_total": total_tech,
            "novel_tech_tokens_retained": total_tech_retained,
            "novel_tech_token_recall": (
                round(total_tech_retained / total_tech, 4) if total_tech else 1.0
            ),
        },
    }


def run_audit(
    store_paths: Sequence[Path],
    counter: TokenCounter,
    *,
    stores_root: Path | None = None,
    window: int = DEFAULT_WINDOW,
    limit: int = DEFAULT_LIMIT,
    adopt_threshold_pct: float = ADOPT_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Run offline AK-lineage-S3 token delta measurement across all supplied stores."""
    per_store = [
        evaluate_store(p, counter, stores_root=stores_root, window=window, limit=limit)
        for p in store_paths
    ]
    eligible = [s for s in per_store if s["eligible"]]
    excluded = [s for s in per_store if not s["eligible"]]

    rounds_total = sum(s["rounds_evaluated"] for s in eligible)
    rf_total = sum(s["tokens"]["raw_full_proposal"]["total"] for s in eligible)
    lp_total = sum(s["tokens"]["live_proposal_sections"]["total"] for s in eligible)
    lf_total = sum(s["tokens"]["live_full_planner_context"]["total"] for s in eligible)
    dp_total = sum(s["tokens"]["semantic_delta"]["total"] for s in eligible)
    df_total = sum(s["tokens"]["delta_full_planner_context"]["total"] for s in eligible)

    rf_red_pct = _reduction_pct(rf_total, dp_total)
    lp_red_pct = _reduction_pct(lp_total, dp_total)
    lf_red_pct = _reduction_pct(lf_total, df_total)

    all_field_lossless = bool(eligible) and all(
        s["lossless_check"]["all_rounds_field_lossless"] for s in eligible
    )
    entries_total = sum(s["lossless_check"]["entries_checked"] for s in eligible)
    tech_total = sum(s["lossless_check"]["novel_tech_tokens_total"] for s in eligible)
    tech_retained = sum(s["lossless_check"]["novel_tech_tokens_retained"] for s in eligible)
    tech_recall = round(tech_retained / tech_total, 4) if tech_total else 1.0

    # Verdict: strictly apples-to-apples against raw full proposals AND live actor_render proposal sections.
    adopts_vs_raw_full = rf_red_pct >= adopt_threshold_pct
    adopts_vs_live_proposal = lp_red_pct >= adopt_threshold_pct
    if all_field_lossless and adopts_vs_raw_full and adopts_vs_live_proposal:
        verdict = "ADOPT_DELTA_RENDERING"
        verdict_reason = (
            f"Apples-to-apples semantic-delta rendering reduces proposal-history tokens by "
            f"{rf_red_pct:.2f}% vs raw full proposals ({rf_total} -> {dp_total}) and "
            f"{lp_red_pct:.2f}% vs live actor_render proposal sections ({lp_total} -> {dp_total}) "
            f"({lf_red_pct:.2f}% end-to-end with identical governance blocks retained: "
            f"{lf_total} -> {df_total}), clearing the {adopt_threshold_pct:.1f}% bar with "
            f"100% lossless structured fields ({entries_total} entries, tech-token recall "
            f"{tech_recall * 100:.2f}%)."
        )
    else:
        verdict = "DECLINE_WITH_NUMBER"
        verdict_reason = (
            f"Apples-to-apples semantic-delta change is {rf_red_pct:+.2f}% vs raw full proposals "
            f"({rf_total} -> {dp_total}), {lp_red_pct:+.2f}% vs live actor_render proposal sections "
            f"({lp_total} -> {dp_total}), and {lf_red_pct:+.2f}% end-to-end with identical governance "
            f"blocks retained ({lf_total} -> {df_total}); "
            f"live_proposal_threshold_met={adopts_vs_live_proposal}, "
            f"raw_full_threshold_met={adopts_vs_raw_full}, all_field_lossless={all_field_lossless}. "
            f"AutoKernel's live actor_render already omits proposal statements/falsifiers on "
            f"non-superseded rows, so full FROM/TO+OLD/NEW/HYPOTHESIS blocks do not clear "
            f"{adopt_threshold_pct:.1f}% net savings over live proposal sections across all stores."
        )

    # Secondary rollup over major campaign stores (>= 10 statement rows)
    major = [s for s in eligible if s["statement_rows"] >= 10]
    maj_rf = sum(s["tokens"]["raw_full_proposal"]["total"] for s in major)
    maj_lp = sum(s["tokens"]["live_proposal_sections"]["total"] for s in major)
    maj_lf = sum(s["tokens"]["live_full_planner_context"]["total"] for s in major)
    maj_dp = sum(s["tokens"]["semantic_delta"]["total"] for s in major)
    maj_df = sum(s["tokens"]["delta_full_planner_context"]["total"] for s in major)

    return {
        "schema": SCHEMA,
        "task_id": "AK-lineage-S3",
        "handoff_anchor": "handoffs/active/autokernel-loop.md:180-183",
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inference_executed": False,
        "config": {
            "window": window,
            "limit": limit,
            "adopt_threshold_pct": adopt_threshold_pct,
            "stores_root": str(stores_root) if stores_root is not None else None,
        },
        "tokenizer": counter.metadata(),
        "aggregate": {
            "stores_scanned": len(per_store),
            "eligible_stores": len(eligible),
            "excluded_stores": len(excluded),
            "rounds_evaluated": rounds_total,
            "entries_checked": entries_total,
            "raw_full_proposal_total_tokens": rf_total,
            "live_proposal_sections_total_tokens": lp_total,
            "semantic_delta_total_tokens": dp_total,
            "live_full_planner_context_total_tokens": lf_total,
            "delta_full_planner_context_total_tokens": df_total,
            "mean_tokens_per_round_raw_full": round(rf_total / rounds_total, 2) if rounds_total else 0.0,
            "mean_tokens_per_round_live_proposal": round(lp_total / rounds_total, 2) if rounds_total else 0.0,
            "mean_tokens_per_round_semantic_delta": round(dp_total / rounds_total, 2) if rounds_total else 0.0,
            "mean_tokens_per_round_live_full_context": round(lf_total / rounds_total, 2) if rounds_total else 0.0,
            "mean_tokens_per_round_delta_full_context": round(df_total / rounds_total, 2) if rounds_total else 0.0,
            "delta_vs_raw_full_tokens": dp_total - rf_total,
            "reduction_vs_raw_full_pct": rf_red_pct,
            "delta_vs_live_proposal_tokens": dp_total - lp_total,
            "reduction_vs_live_proposal_pct": lp_red_pct,
            "delta_vs_live_full_context_tokens": df_total - lf_total,
            "reduction_vs_live_full_context_pct": lf_red_pct,
            "all_rounds_field_lossless": all_field_lossless,
            "novel_tech_tokens_total": tech_total,
            "novel_tech_tokens_retained": tech_retained,
            "novel_tech_token_recall": tech_recall,
        },
        "major_campaigns_ge10_rollup": {
            "store_count": len(major),
            "rounds_evaluated": sum(s["rounds_evaluated"] for s in major),
            "raw_full_proposal_total_tokens": maj_rf,
            "live_proposal_sections_total_tokens": maj_lp,
            "semantic_delta_total_tokens": maj_dp,
            "live_full_planner_context_total_tokens": maj_lf,
            "delta_full_planner_context_total_tokens": maj_df,
            "reduction_vs_raw_full_pct": _reduction_pct(maj_rf, maj_dp),
            "reduction_vs_live_proposal_pct": _reduction_pct(maj_lp, maj_dp),
            "reduction_vs_live_full_context_pct": _reduction_pct(maj_lf, maj_df),
        },
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "stores_eligible": eligible,
        "stores_excluded": excluded,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stores-root",
        type=Path,
        default=DEFAULT_STORES_ROOT,
        help="Root directory scanned recursively for experiments.db stores (read-only).",
    )
    parser.add_argument(
        "--store",
        action="append",
        type=Path,
        default=None,
        help="Explicit experiments.db path(s) (overrides recursive discovery).",
    )
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=DEFAULT_TOKENIZER_JSON,
        help="Path to HF tokenizer.json for exact BPE counting.",
    )
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt path.")
    args = parser.parse_args(argv)

    counter = build_token_counter(args.tokenizer_json)
    stores = list(args.store) if args.store else discover_stores(args.stores_root)
    report = run_audit(
        stores,
        counter,
        stores_root=args.stores_root if not args.store else None,
        window=args.window,
        limit=args.limit,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
