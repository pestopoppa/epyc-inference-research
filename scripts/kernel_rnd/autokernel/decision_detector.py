#!/usr/bin/env python3
"""AKPL-P6: Decision-needed detector with deterministic 3-option decision packages.

Design: ``docs/design/autokernel-parallel-loop.md`` §4 (P6),
``docs/design/autokernel-parallel-loop-p6.md``, and
``agents/shared/OPERATING_CONSTRAINTS.md`` → *Operator Decision Requests*.

Scans active handoffs (``handoffs/active/*.md``), ``handoffs/active/holds.yaml``,
staged D9-pending coordination patches, and optional rowflow cap/parked state
**read-only** to detect every genuine unresolved ``gate:``, ``hold``, or ``cap``/D9
blocker — **explicitly excluding production kernel promotion ratification signing**,
which remains strictly operator-only ("Promotion remains outside scope: the pipeline
ends at a ratify package the operator signs").

Emits typed ``DecisionDetectorEvent`` records carrying:
  - Deterministic traceability ID ``evt_<sha12>`` for ``AskUserQuestion`` auditing.
  - Trigger class in ``unresolved_gate | active_hold | cap_or_d9_boundary``.
  - Concrete file:line or artifact evidence (never prose alone).
  - Deterministic **3-option decision package** (Option A / Option B / Option C)
    with explicit tradeoffs, reversibility, blast radius, default-if-no-choice,
    and Option A marked ``(Recommended)`` per ``OPERATING_CONSTRAINTS.md``.

Zero GPU or CPU inference; pure offline Python; 100% read-only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import yaml as _yaml
except ImportError:  # pragma: no cover - stdlib fallback available
    _yaml = None

DETECTOR_EVENT_SCHEMA = "epyc.akpl.decision_event.v1"
DETECTOR_REPORT_SCHEMA = "epyc.akpl.decision_report.v1"

TRIGGER_CLASSES: tuple[str, ...] = (
    "unresolved_gate",
    "active_hold",
    "cap_or_d9_boundary",
)

MAX_REFUSAL_FAILS = 3
ARM_FAIL_KINDS = frozenset({"arm", "launch"})

# Regexes for live markdown handoff parsing
_FENCE_RX = re.compile(r"^\s*(```+|~~~+)")
_CHECKBOX_RX = re.compile(r"^(\s*)[-*]\s+\[([ xX])\]\s+(.*)$")
_BOLD_ID_RX = re.compile(r"^\*\*([A-Za-z0-9][A-Za-z0-9_.\-/]{1,60})(?:\s+[—–\-]\s+[^*]*|\s*[:—–]\s*[^*]*|\s+\([^)]*\)[^*]*)?\*\*")
_PLAIN_ID_RX = re.compile(r"^([A-Z][A-Z0-9_.\-]{2,48})(?:\s+[—–\-]|\s*[:—–]|\s+\[|\s*$)")
_EPHEMERAL_SANITIZE_RX = re.compile(r"/mnt/raid0/llm/" + r"tmp/|/var/tmp/|/dev/shm/|/tmp/")
_HEADING_RX = re.compile(r"^#{1,6}\s")
_INDEX_ROW_RX = re.compile(r"^\|\s*([A-Z]{2,5}-\d+)\s*\|")
_GATE_FIELD_RX = re.compile(r"(?:^|·)\s*gate\s*:\s*([^·\n]+)", re.I)
_GATE_INLINE_RX = re.compile(r"\bgate\s*:\s*([^·\n;)]+)", re.I)
_GATE_NONE_TOKENS = frozenset({"none", "n/a", "na", "-", "null", "false", "clear", "cleared"})
_HOLD_ID_LINE_RX = re.compile(r"^\s*-\s+id:\s*['\"]?([^'\"\s#]+)['\"]?\s*$")
_STEM_RX = re.compile(r"(-r\d+[a-z0-9]*)?(-\d{8})?(-r\d+[a-z0-9]*)?$")

# Promotion-ratification exclusion patterns (operator-only boundary)
_PROMO_FILE_RX = re.compile(r"(?:^|/)v1[1-9]-promotion-checklist\.md$", re.I)
_PROMO_ID_RX = re.compile(r"^(?:V1[1-9]-|rowprefix-v1[1-9]-|RATIFY-V1[1-9]|PROMOTE-V1[1-9])", re.I)
_PROMO_TEXT_RX = re.compile(
    r"production\s+kernel\s+promotion|signed\s+v1[1-9]\s+promotion\s+package|"
    r"promotion\s+ratification|ratify_v1[1-9]|v1[1-9]\s+production\s+promotion|"
    r"operator\s+signs\s+(?:the\s+)?promotion|production-consolidated-v1[0-9]\s+freeze",
    re.I,
)

# Operational D9 / cap / non-promotion operator-decision patterns
_D9_PENDING_RX = re.compile(
    r"\bneeds?\s+d9[- ]?ack\b|\bpending\s+(?:explicit\s+)?(?:operator\s+)?d9[- ]?ack\b|"
    r"\bd9[- ]?pending\b|\brequires?\s+d9[- ]?ack\b|\bawaits?\s+d9[- ]?ack\b",
    re.I,
)
_D9_ALREADY_APPROVED_RX = re.compile(
    r"\bd9\s+(?:approved|acknowledged|ratified)\b",
    re.I,
)
_CAP_BOUNDARY_RX = re.compile(
    r"\b(?:refusal[- ]cap|grant[- ]cap|keeper\s+cap|maximum\s+grant\s+length|"
    r"\d+m\s+token\s+ceiling|token\s+ceiling|wall\s+cap|budget\s+cap|"
    r"raid-metadata\s+cap|circuit\s+breaker\s+on\s+repeat\s+failures|"
    r"max_fails\s*(?:=|>=|parking)|unnamed\s+max_fails)\b",
    re.I,
)
_OP_DECISION_RX = re.compile(
    r"\[operator-decision\]|\bOPERATOR\s+DECISION\b",
)


# =============================================================================
# Typed Data Models
# =============================================================================

@dataclass
class EvidenceRef:
    path: str
    line: int | None = None
    record: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path}
        if self.line is not None:
            out["line"] = self.line
        if self.record:
            out["record"] = self.record
        if self.note:
            out["note"] = self.note
        return out


@dataclass
class DecisionOption:
    key: str             # "A" | "B" | "C"
    label: str
    recommended: bool
    summary: str
    tradeoffs: str
    reversibility: str
    blast_radius: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionPackage:
    context: str
    question: str
    header: str
    multi_select: bool
    recommended_option: str
    recommendation_rationale: str
    default_if_no_choice: str
    options: list[DecisionOption]
    ask_user_question_payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": self.context,
            "question": self.question,
            "header": self.header,
            "multi_select": self.multi_select,
            "recommended_option": self.recommended_option,
            "recommendation_rationale": self.recommendation_rationale,
            "default_if_no_choice": self.default_if_no_choice,
            "options": [o.to_dict() for o in self.options],
            "ask_user_question_payload": dict(self.ask_user_question_payload),
        }


@dataclass
class DecisionDetectorEvent:
    schema: str
    event_id: str        # evt_<sha12>
    trigger_class: str   # unresolved_gate | active_hold | cap_or_d9_boundary
    subkind: str
    subject: str
    owner: str
    summary: str
    evidence: list[EvidenceRef]
    facts: dict[str, Any]
    package: DecisionPackage
    promotion_out_of_scope: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "event_id": self.event_id,
            "trigger_class": self.trigger_class,
            "subkind": self.subkind,
            "subject": self.subject,
            "owner": self.owner,
            "summary": self.summary,
            "evidence": [e.to_dict() for e in self.evidence],
            "facts": dict(self.facts),
            "package": self.package.to_dict(),
            "promotion_out_of_scope": self.promotion_out_of_scope,
        }


@dataclass
class ExcludedPromotionItem:
    item_kind: str
    subject: str
    source: str
    exclusion_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionScanReport:
    schema: str
    as_of: str
    read_only: bool
    never_sends: bool
    promotion_signing_excluded: bool
    counts_by_trigger_class: dict[str, int]
    counts_by_subkind: dict[str, int]
    total_events: int
    excluded_promotion_count: int
    excluded_promotion_items: list[ExcludedPromotionItem]
    events: list[DecisionDetectorEvent]
    scanned_handoff_files: int = 0
    scanned_open_boxes: int = 0
    scanned_holds: int = 0
    llm_turns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "as_of": self.as_of,
            "read_only": self.read_only,
            "never_sends": self.never_sends,
            "promotion_signing_excluded": self.promotion_signing_excluded,
            "counts_by_trigger_class": dict(self.counts_by_trigger_class),
            "counts_by_subkind": dict(self.counts_by_subkind),
            "total_events": self.total_events,
            "excluded_promotion_count": self.excluded_promotion_count,
            "excluded_promotion_items": [x.to_dict() for x in self.excluded_promotion_items],
            "events": [e.to_dict() for e in self.events],
            "scanned_handoff_files": self.scanned_handoff_files,
            "scanned_open_boxes": self.scanned_open_boxes,
            "scanned_holds": self.scanned_holds,
            "llm_turns": self.llm_turns,
        }


# =============================================================================
# Core Helpers & Promotion Out-of-Scope Guard
# =============================================================================

def make_event_id(trigger_class: str, subkind: str, subject: str) -> str:
    """Stable deterministic traceability ID ``evt_<sha12>`` for AskUserQuestion auditing."""
    digest = hashlib.sha256(f"{trigger_class}|{subkind}|{subject}".encode("utf-8")).hexdigest()[:12]
    return f"evt_{digest}"


def is_promotion_ratification_scope(
    *,
    subject: str = "",
    file_path: str = "",
    text: str = "",
    row_prefixes: Iterable[str] = (),
) -> tuple[bool, str]:
    """Return ``(True, reason)`` iff an item belongs to operator-only kernel promotion signing.

    Per ``autokernel-parallel-loop.md §4 (P6)``:
    "Promotion remains outside scope: the pipeline ends at a ratify package the operator signs."
    """
    if file_path and _PROMO_FILE_RX.search(file_path.replace("\\", "/")):
        return True, f"promotion checklist file ({os.path.basename(file_path)}) is operator-only"
    if subject and _PROMO_ID_RX.match(subject.strip()):
        return True, f"subject {subject!r} is a production kernel promotion gate/item"
    for pfx in row_prefixes:
        if re.match(r"^v1[1-9]-", str(pfx), re.I):
            return True, f"row_prefix {pfx!r} gates production kernel promotion signing"
    if text and _PROMO_TEXT_RX.search(text):
        return True, "text pertains to operator-signed production kernel promotion ratification"
    return False, ""


def _sanitize_ephemeral(text: str) -> str:
    return _EPHEMERAL_SANITIZE_RX.sub("<scratch>/", text)


def _row_stem(row_id: str) -> str:
    return _STEM_RX.sub("", row_id or "") or row_id


def _extract_box_id(body: str, rel_file: str, line_no: int) -> str:
    m = _BOLD_ID_RX.match(body.strip())
    if m:
        return m.group(1).strip()
    m2 = _PLAIN_ID_RX.match(body.strip())
    if m2:
        return m2.group(1).strip()
    h = hashlib.sha256(f"{rel_file}:{line_no}:{body[:80]}".encode("utf-8")).hexdigest()[:8]
    return f"{Path(rel_file).stem}#{h}"


def _parse_gate_refs(block_text: str) -> list[str]:
    """Extract declared ``· gate:`` dependency tokens cleanly without bleeding into adjacent ``·`` fields."""
    refs: list[str] = []
    for m in _GATE_FIELD_RX.finditer(block_text):
        raw = m.group(1).strip()
        if not raw:
            continue
        # Drop trailing parenthetical notes or belief tags
        raw = re.sub(r"\[(?:no-)?belief:[^\]]*\]", "", raw).strip()
        low = raw.lower().strip("` .,;")
        if not low or low in _GATE_NONE_TOKENS:
            continue
        for part in re.split(r"[,;]+", raw):
            tok = part.strip("` \t\r\n.")
            if not tok or tok.lower() in _GATE_NONE_TOKENS:
                continue
            refs.append(tok)
    return refs


def _infer_handoff_owner(lines: list[str], rel_file: str) -> str:
    for line in lines[:35]:
        m = re.match(r"^\*\*Owner\*\*\s*:\s*(.+)$", line.strip(), re.I)
        if m:
            cleaned = re.sub(r"[`*]", "", m.group(1)).split("(")[0].split("·")[0].strip()
            if cleaned:
                return cleaned[:48]
    stem = Path(rel_file).stem
    if "autokernel" in stem or "kernel" in stem or "rocm" in stem:
        return "autokernel"
    if "churn" in stem or "coordination" in stem:
        return "pipeline-mgmt"
    return stem


def _parse_holds_yaml(holds_path: Path) -> tuple[list[dict[str, Any]] | None, dict[str, int]]:
    """Read ``handoffs/active/holds.yaml`` read-only; fail closed (``None``) if missing/unreadable."""
    if not holds_path.is_file():
        return None, {}
    try:
        raw_text = holds_path.read_text(encoding="utf-8")
    except OSError:
        return None, {}

    line_map: dict[str, int] = {}
    for idx, line in enumerate(raw_text.splitlines(), 1):
        m = _HOLD_ID_LINE_RX.match(line)
        if m:
            line_map[m.group(1)] = idx

    if _yaml is not None:
        try:
            doc = _yaml.safe_load(raw_text)
        except Exception:  # noqa: BLE001
            return None, line_map
        if not isinstance(doc, Mapping) or not isinstance(doc.get("holds"), list):
            return None, line_map
        holds = [dict(h) for h in doc["holds"] if isinstance(h, Mapping) and h.get("id")]
        return holds, line_map

    # Pure-stdlib minimal flat-YAML fallback for holds.yaml
    holds_out: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    cur_list_key: str | None = None
    in_holds = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "holds:":
            in_holds = True
            continue
        if not in_holds:
            continue
        if re.match(r"^-\s+id:\s*", stripped):
            if cur:
                holds_out.append(cur)
            val = stripped.split(":", 1)[1].strip().strip("'\"")
            cur = {"id": val}
            cur_list_key = None
        elif cur is not None:
            if stripped.startswith("- ") and cur_list_key:
                cur.setdefault(cur_list_key, []).append(stripped[2:].strip().strip("'\""))
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if not v:
                    cur[k] = []
                    cur_list_key = k
                else:
                    cur_list_key = None
                    if v.lower() == "true":
                        cur[k] = True
                    elif v.lower() == "false":
                        cur[k] = False
                    else:
                        cur[k] = v
    if cur:
        holds_out.append(cur)
    return (holds_out if in_holds else None), line_map


# =============================================================================
# 3-Option Decision Package Builder (OPERATING_CONSTRAINTS.md contract)
# =============================================================================

def _build_option(
    key: str,
    title: str,
    *,
    recommended: bool,
    summary: str,
    tradeoffs: str,
    reversibility: str,
    blast_radius: str,
) -> DecisionOption:
    suffix = " (Recommended)" if recommended else ""
    label = f"Option {key}: {title}{suffix}"
    return DecisionOption(
        key=key,
        label=label,
        recommended=recommended,
        summary=summary,
        tradeoffs=tradeoffs,
        reversibility=reversibility,
        blast_radius=blast_radius,
    )


def build_decision_package(
    *,
    event_id: str,
    trigger_class: str,
    subkind: str,
    subject: str,
    owner: str,
    summary: str,
    facts: Mapping[str, Any],
) -> DecisionPackage:
    """Build a deterministic 3-option decision package conforming to OPERATING_CONSTRAINTS.md."""
    if trigger_class == "unresolved_gate" and subkind == "gate_unknown":
        unk = list(facts.get("unknown_refs") or [])
        preview = ", ".join(str(x)[:60] for x in unk[:3])
        context = (
            f"Open box `{subject}` declares {len(unk)} unresolved `gate:` reference(s) ({preview}) "
            "that match no active/closed box ID or index row. A dangling gate permanently blocks dispatch."
        )
        question = f"[{event_id}] Box `{subject}` has {len(unk)} unknown gate ref(s). How should {owner} resolve it?"
        header = "Unresolved gate"
        default_no_choice = f"Box `{subject}` remains blocked and fails handoff lint until its gate ref is repaired."
        rec_why = "Repairing the reference preserves intended ordering without stalling the backlog."
        options = [
            _build_option(
                "A", "Repair gate ref to canonical ID", recommended=True,
                summary="Rewrite `· gate:` to point at the intended existing box ID or row ID (or `none` if prose).",
                tradeoffs="Costs one handoff edit; restores accurate dependency ordering and clears lint.",
                reversibility="Trivial (single-line markdown edit).",
                blast_radius=f"Single box (`{subject}`).",
            ),
            _build_option(
                "B", "Drop gate and unblock immediately", recommended=False,
                summary="Replace `· gate:` with `· gate: none` so the box becomes immediately dispatchable.",
                tradeoffs="Zero delay, but loses prerequisite ordering if an upstream artifact is actually required.",
                reversibility="High (gate can be re-added before dispatch).",
                blast_radius=f"Single box (`{subject}`) plus any downstream work assuming prerequisite ran.",
            ),
            _build_option(
                "C", "Park box under explicit hold", recommended=False,
                summary="Keep the box out of dispatch and add a documented hold entry until prerequisite clarity returns.",
                tradeoffs="Zero risk of premature execution, but leaves the item stalled in backlog.",
                reversibility="High (remove hold entry when ready).",
                blast_radius=f"Single box (`{subject}`).",
            ),
        ]
    elif trigger_class == "unresolved_gate":  # gate_open
        open_refs = list(facts.get("open_refs") or [])
        preview = ", ".join(str(x)[:60] for x in open_refs[:3])
        context = (
            f"Open box `{subject}` is blocked by {len(open_refs)} open prerequisite gate(s): {preview}. "
            "Confirm whether sequencing should wait, prioritize the blocker, or relax the gate."
        )
        question = f"[{event_id}] Box `{subject}` is gated on open prerequisite(s) [{preview}]. What should {owner} do?"
        header = "Open gate"
        default_no_choice = f"Box `{subject}` stays queued behind [{preview}] while independent work proceeds."
        rec_why = "Preserving a valid prerequisite avoids wasted compute or invalid measurements."
        options = [
            _build_option(
                "A", "Keep waiting on prerequisite", recommended=True,
                summary="Maintain the `gate:` dependency and keep dispatching independent work elsewhere.",
                tradeoffs="Zero wasted effort; delays `{subject}` until prerequisite closes.",
                reversibility="Trivial (no state change).",
                blast_radius=f"Single box (`{subject}`); independent tasks unaffected.",
            ),
            _build_option(
                "B", "Expedite gating prerequisite", recommended=False,
                summary=f"Promote [{preview}] to the top of the owner's ready queue to unblock `{subject}` sooner.",
                tradeoffs="Accelerates `{subject}`, but displaces other queued work in the same lane.",
                reversibility="High (priority order can be restored anytime).",
                blast_radius="Owning lane scheduling order.",
            ),
            _build_option(
                "C", "Decouple and drop gate", recommended=False,
                summary="Remove the `gate:` dependency if `{subject}` can proceed independently (e.g., offline prep).",
                tradeoffs="Unblocks `{subject}` immediately; risks rework if prerequisite changes assumptions.",
                reversibility="Moderate (requires reconciling any diverged work).",
                blast_radius=f"Box `{subject}` and downstream dependents.",
            ),
        ]
    elif trigger_class == "active_hold":
        hid = str(facts.get("hold_id") or subject)
        scope = str(facts.get("scope") or "unknown")
        reason = str(facts.get("reason") or "unspecified")[:180]
        n_boxes = int(facts.get("affected_open_boxes") or 0)
        launch_only = bool(facts.get("launch_only", False))
        context = (
            f"Active hold `{hid}` (scope={scope}, launch_only={launch_only}) covers {n_boxes} open box(es). "
            f"Recorded reason: {reason}."
        )
        question = f"[{event_id}] Active hold `{hid}` ({scope}) affects {n_boxes} box(es)/sessions. What should {owner} do?"
        header = "Active hold"
        default_no_choice = f"Hold `{hid}` remains active unchanged; covered loops/boxes stay excluded from dispatch."
        rec_why = "Operator holds remain fail-closed until their recorded condition is explicitly resolved."
        options = [
            _build_option(
                "A", "Keep hold in force", recommended=True,
                summary=f"Leave `{hid}` unchanged in `holds.yaml` while the recorded constraint still applies.",
                tradeoffs="Preserves safety and resource isolation; held scope remains paused.",
                reversibility="Trivial (no state change).",
                blast_radius=f"Scoped to `{hid}` targets only.",
            ),
            _build_option(
                "B", "Narrow hold scope", recommended=False,
                summary=f"Restrict `{hid}` to `launch_only: true` or specific boxes so independent boxes can proceed.",
                tradeoffs="Unblocks safe adjacent boxes; requires operator review of the narrowed target list.",
                reversibility="High (edit `holds.yaml`).",
                blast_radius=f"Boxes currently covered by `{hid}` ({n_boxes} open).",
            ),
            _build_option(
                "C", "Lift hold via operator release", recommended=False,
                summary=f"Draft and sign an operator release for `{hid}` so all covered targets become dispatchable.",
                tradeoffs="Full resumption immediately; invalid if underlying guard condition has not cleared.",
                reversibility="Moderate (can re-add hold, but dispatched work may start).",
                blast_radius=f"All sessions/boxes governed by `{hid}`.",
            ),
        ]
    elif subkind in ("d9_ack_pending", "d9_patch_pending"):
        patch_hint = str(facts.get("patch_file") or "")
        extra = f" Staged patch: `{patch_hint}`." if patch_hint else ""
        context = (
            f"`{subject}` crosses the D9 coordination boundary (`scripts/coordination/**`) and requires explicit "
            f"operator `D9-ack` before live coordination scripts may be modified.{extra}"
        )
        question = f"[{event_id}] `{subject}` awaits operator D9-ack for coordination wiring. How should {owner} proceed?"
        header = "D9 boundary"
        default_no_choice = f"`scripts/coordination/**` remains clean; `{subject}` stays open with its patch staged."
        rec_why = "Preserves D9 governance while letting the operator review a single minimal, pre-tested diff."
        options = [
            _build_option(
                "A", "Grant D9-ack and apply staged patch", recommended=True,
                summary="Approve the scoped `scripts/coordination/**` edit, run coordination pytest suite, and close the box.",
                tradeoffs="Completes live wiring cleanly; requires one operator D9 acknowledgement.",
                reversibility="High (`git revert` single atomic commit).",
                blast_radius="Scoped coordination hook files in the staged patch only.",
            ),
            _build_option(
                "B", "Keep patch staged and defer live apply", recommended=False,
                summary="Retain the offline module + staged `.patch` artifact while keeping live coordination frozen.",
                tradeoffs="Zero risk to live coordination; live pipeline continues without the new hook.",
                reversibility="Trivial (no live change).",
                blast_radius="None on live pipeline; box stays partially open.",
            ),
            _build_option(
                "C", "Drop coordination wiring and keep standalone", recommended=False,
                summary="Use the research-repo module strictly as an offline/CLI tool and retire the D9 patch.",
                tradeoffs="Eliminates D9 scope permanently; requires manual invocation instead of automatic wiring.",
                reversibility="Moderate (patch would need re-staging if reversed later).",
                blast_radius="Operational automation only; zero risk to existing coordination scripts.",
            ),
        ]
    elif subkind in ("refusal_cap", "row_parked"):
        fails = int(facts.get("lineage_fails") or MAX_REFUSAL_FAILS)
        row_id = str(facts.get("row_id") or subject)
        context = (
            f"Row `{row_id}` (lineage `{subject}`) reached {fails}/{MAX_REFUSAL_FAILS} arming/launch failures "
            f"({subkind.replace('_', ' ')}). Continuing without fixing the root cause burns retries or stays parked."
        )
        question = f"[{event_id}] Row `{row_id}` hit {fails}/{MAX_REFUSAL_FAILS} refusal cap. What should {owner} do?"
        header = "Refusal cap"
        default_no_choice = f"Lineage `{subject}` remains parked/at-cap and consumes no further compute."
        rec_why = "Addressing the underlying failure cause before republishing prevents repeat cap exhaustion."
        options = [
            _build_option(
                "A", "Fix root cause and republish -rN", recommended=True,
                summary="Inspect `launcher.out` / FAIL record, repair launcher or spec, and publish successor with `supersedes`.",
                tradeoffs="Costs one prep turn; resets lineage failure counter with a changed launcher SHA.",
                reversibility="High (successor can be withdrawn cleanly).",
                blast_radius=f"Single row lineage (`{subject}`).",
            ),
            _build_option(
                "B", "Unpark and retry once as-is", recommended=False,
                summary="Override the park/cap once without modifying the launcher (valid only for transient infra faults).",
                tradeoffs="Fastest if cause was transient; wastes another slot and re-parks if deterministic.",
                reversibility="High (re-parks automatically on next failure).",
                blast_radius=f"Single row lineage (`{subject}`) + 1 dry-run slot.",
            ),
            _build_option(
                "C", "Withdraw lineage and file NO-GO", recommended=False,
                summary="Withdraw the row permanently and close out why the measurement is not proceeding.",
                tradeoffs="Frees queue immediately with zero compute; leaves the original measurement unanswered.",
                reversibility="Moderate (requires publishing a fresh lineage).",
                blast_radius=f"Single row lineage (`{subject}`).",
            ),
        ]
    else:  # cap_limit_boundary or operator_decision_non_promotion
        context = (
            f"Open box `{subject}` hits an operational cap or policy decision boundary ({subkind.replace('_', ' ')}): "
            f"{summary[:180]}"
        )
        question = f"[{event_id}] Operational cap/decision needed on `{subject}`. How should {owner} proceed?"
        header = "Cap / Policy"
        default_no_choice = f"Box `{subject}` remains open under current conservative cap/policy defaults."
        rec_why = "Codifying an explicit bounded policy prevents silent over-allocation while unblocking execution."
        options = [
            _build_option(
                "A", "Adopt bounded policy default and implement", recommended=True,
                summary="Approve the conservative bounded cap/policy described in the box and land with regression tests.",
                tradeoffs="Unblocks the box with bounded risk; may require retuning if workload shape shifts.",
                reversibility="High (configurable threshold/flag).",
                blast_radius=f"Scoped to `{subject}` subsystem.",
            ),
            _build_option(
                "B", "Run read-only sensitivity audit first", recommended=False,
                summary="Replay historical logs to quantify cap hit-rate before setting the exact numeric threshold.",
                tradeoffs="Higher confidence in threshold choice; adds one offline analysis turn.",
                reversibility="Trivial (read-only analysis).",
                blast_radius="None (offline replay only).",
            ),
            _build_option(
                "C", "Defer and keep existing limit unchanged", recommended=False,
                summary="Leave current cap behavior untouched and park `{subject}` until a concrete recurrence justifies it.",
                tradeoffs="Zero engineering cost today; leaves the documented edge case unguarded.",
                reversibility="High (can reopen anytime).",
                blast_radius="Current operational baseline unchanged.",
            ),
        ]

    auq_payload = {
        "event_id": event_id,
        "header": header[:12],
        "question": question,
        "multiSelect": False,
        "options": [
            {
                "label": opt.label,
                "description": (
                    f"{opt.summary} Tradeoffs: {opt.tradeoffs} "
                    f"Reversibility: {opt.reversibility} Blast radius: {opt.blast_radius}"
                ),
            }
            for opt in options
        ],
    }

    return DecisionPackage(
        context=context,
        question=question,
        header=header[:12],
        multi_select=False,
        recommended_option=options[0].key,
        recommendation_rationale=rec_why,
        default_if_no_choice=default_no_choice,
        options=options,
        ask_user_question_payload=auq_payload,
    )


# =============================================================================
# Live Read-Only Scanners
# =============================================================================

@dataclass
class _ParsedBox:
    box_id: str
    rel_file: str
    line: int
    owner: str
    is_open: bool
    first_line: str
    full_text: str
    gate_refs: list[str]
    is_rollup: bool


def _scan_active_handoffs(handoffs_dir: Path, workspace_root: Path) -> tuple[list[_ParsedBox], set[str], set[str], int]:
    """Parse live ``handoffs/active/*.md`` files directly (fence-aware, zero stale line numbers)."""
    boxes: list[_ParsedBox] = []
    open_ids: set[str] = set()
    closed_ids: set[str] = set()
    index_rows: dict[str, str | None] = {}
    handoff_file_open: dict[str, bool] = {}

    md_files = sorted(handoffs_dir.glob("*.md"))
    content_files = [p for p in md_files if not p.name.endswith("-index.md") and p.name != "CURRENT-CAMPAIGN.md"]
    index_files = [p for p in md_files if p.name.endswith("-index.md") and p.name != "master-handoff-index.md"]

    # Collect row IDs from domain indices (e.g., INF-83 -> v11-promotion-checklist.md)
    for idx_file in index_files:
        for line in idx_file.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _INDEX_ROW_RX.match(line)
            if not m:
                continue
            row_id = m.group(1)
            linked = re.search(r"\(([\w.\-]+\.md)", line)
            index_rows[row_id] = linked.group(1) if linked else None

    for path in content_files:
        try:
            rel = str(path.relative_to(workspace_root)).replace("\\", "/")
        except ValueError:
            rel = path.name
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        owner = _infer_handoff_owner(lines, rel)
        fence: str | None = None
        i = 0
        file_has_open = False

        while i < len(lines):
            line = lines[i]
            fm = _FENCE_RX.match(line)
            if fm:
                mark = fm.group(1)[0]
                fence = mark if fence is None else (None if fence == mark else fence)
                i += 1
                continue
            if fence is not None:
                i += 1
                continue

            cm = _CHECKBOX_RX.match(line)
            if not cm:
                i += 1
                continue

            indent = len(cm.group(1))
            is_open = cm.group(2) == " "
            body = cm.group(3)
            box_id = _extract_box_id(body, rel, i + 1)
            block_lines = [line]
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    break
                if _FENCE_RX.match(nxt) or _HEADING_RX.match(nxt) or _CHECKBOX_RX.match(nxt):
                    break
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent > indent or nxt.lstrip().startswith("·"):
                    block_lines.append(nxt)
                    j += 1
                else:
                    break

            full_text = "\n".join(block_lines)
            gate_refs = _parse_gate_refs(full_text)
            is_rollup = "[roll-up]" in body.lower() or "· roll-up:" in full_text.lower()

            if is_open:
                open_ids.add(box_id)
                file_has_open = True
            else:
                closed_ids.add(box_id)

            boxes.append(
                _ParsedBox(
                    box_id=box_id,
                    rel_file=rel,
                    line=i + 1,
                    owner=owner,
                    is_open=is_open,
                    first_line=line.strip(),
                    full_text=full_text,
                    gate_refs=gate_refs,
                    is_rollup=is_rollup,
                )
            )
            i = j

        handoff_file_open[path.name] = file_has_open

    # Register index rows in open_ids / closed_ids
    for row_id, target_md in index_rows.items():
        if target_md and handoff_file_open.get(target_md, False):
            open_ids.add(row_id)
        else:
            closed_ids.add(row_id)

    return boxes, open_ids, closed_ids, len(content_files)


def _scan_rowflow_caps(
    flags_dir: Path,
    excluded_promo: list[ExcludedPromotionItem],
) -> list[DecisionDetectorEvent]:
    """Optionally scan live rowflow ``ready/*.json`` + ``dryrun/*/FAIL-*.json`` for refusal caps / parked rows."""
    events: list[DecisionDetectorEvent] = []
    ready_dir = flags_dir / "ready"
    if not ready_dir.is_dir():
        return events

    seen_lineages: set[str] = set()
    for mf in sorted(ready_dir.glob("*.json")):
        try:
            spec = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(spec, Mapping):
            continue
        rid = str(spec.get("id") or mf.stem)
        # Skip ended or already-filed rows
        if (flags_dir / "grants" / f"{rid}.ended").is_file():
            continue
        if (flags_dir / "filing-done" / f"{rid}.FILED").is_file():
            continue
        is_promo, promo_why = is_promotion_ratification_scope(subject=rid, text=str(spec.get("handoff_task") or ""))
        if is_promo:
            excluded_promo.append(ExcludedPromotionItem("row", rid, f"ready/{rid}.json", promo_why))
            continue

        dry_dir = flags_dir / "dryrun" / rid
        if not dry_dir.is_dir():
            continue
        arm_fails: list[dict[str, Any]] = []
        for fp in sorted(dry_dir.glob("FAIL-*.json")):
            try:
                rec = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            if isinstance(rec, Mapping) and str(rec.get("kind") or "") in ARM_FAIL_KINDS:
                arm_fails.append(dict(rec))
        n_fails = len(arm_fails)
        if n_fails < MAX_REFUSAL_FAILS - 1:
            continue
        lin = _row_stem(rid)
        if lin in seen_lineages:
            continue
        seen_lineages.add(lin)
        owner = str(spec.get("owner") or "autokernel")
        subkind = "row_parked" if n_fails >= MAX_REFUSAL_FAILS else "refusal_cap"
        ev_id = make_event_id("cap_or_d9_boundary", subkind, lin)
        summary = (
            f"row `{rid}` (lineage `{lin}`) reached {n_fails}/{MAX_REFUSAL_FAILS} arm/launch failures ({subkind})"
        )
        last_reason = _sanitize_ephemeral(str(arm_fails[-1].get("reason") or ""))[:160]
        facts = {
            "row_id": rid,
            "lineage": lin,
            "lineage_fails": n_fails,
            "max_fails": MAX_REFUSAL_FAILS,
            "last_reason": last_reason,
        }
        pkg = build_decision_package(
            event_id=ev_id,
            trigger_class="cap_or_d9_boundary",
            subkind=subkind,
            subject=lin,
            owner=owner,
            summary=summary,
            facts=facts,
        )
        events.append(
            DecisionDetectorEvent(
                schema=DETECTOR_EVENT_SCHEMA,
                event_id=ev_id,
                trigger_class="cap_or_d9_boundary",
                subkind=subkind,
                subject=lin,
                owner=owner,
                summary=summary,
                evidence=[
                    EvidenceRef(
                        path=f"compute-flags:dryrun/{rid}",
                        record=f"{n_fails}_arm_launch_fails",
                        note=last_reason[:120],
                    )
                ],
                facts=facts,
                package=pkg,
            )
        )
    return events


def detect_decisions(
    workspace_root: str | Path = "/workspace",
    *,
    holds_path: str | Path | None = None,
    d9_patches_dir: str | Path | None = None,
    flags_dir: str | Path | None = None,
    owner_filter: str | None = None,
    include_rowflow_caps: bool = False,
) -> DecisionScanReport:
    """Scan active handoffs, ``holds.yaml``, and D9/cap boundaries read-only.

    Returns a ``DecisionScanReport`` containing typed ``DecisionDetectorEvent`` objects
    with deterministic 3-option decision packages and ``evt_<sha12>`` traceability IDs,
    explicitly excluding operator-only production kernel promotion signing.
    """
    root = Path(workspace_root)
    handoffs_dir = root / "handoffs" / "active"
    hpath = Path(holds_path) if holds_path is not None else (handoffs_dir / "holds.yaml")

    events: list[DecisionDetectorEvent] = []
    excluded_promo: list[ExcludedPromotionItem] = []

    # 1. Scan active handoff markdown files
    boxes: list[_ParsedBox] = []
    open_ids: set[str] = set()
    closed_ids: set[str] = set()
    n_files = 0
    if handoffs_dir.is_dir():
        boxes, open_ids, closed_ids, n_files = _scan_active_handoffs(handoffs_dir, root)

    open_boxes = [b for b in boxes if b.is_open]
    for box in open_boxes:
        is_promo, promo_why = is_promotion_ratification_scope(
            subject=box.box_id,
            file_path=box.rel_file,
            text=box.full_text,
        )
        if is_promo:
            excluded_promo.append(
                ExcludedPromotionItem("handoff_box", box.box_id, f"{box.rel_file}:{box.line}", promo_why)
            )
            continue

        # 1a. Unresolved `gate:` refs
        if box.gate_refs:
            open_refs = [r for r in box.gate_refs if r in open_ids]
            unknown_refs = [r for r in box.gate_refs if r not in open_ids and r not in closed_ids]
            if unknown_refs:
                subkind = "gate_unknown"
                ev_id = make_event_id("unresolved_gate", subkind, box.box_id)
                summary = f"box `{box.box_id}` has {len(unknown_refs)} unknown gate ref(s): {unknown_refs[:3]}"
                facts = {"box_id": box.box_id, "gate_refs": box.gate_refs, "unknown_refs": unknown_refs, "open_refs": open_refs}
                pkg = build_decision_package(
                    event_id=ev_id, trigger_class="unresolved_gate", subkind=subkind,
                    subject=box.box_id, owner=box.owner, summary=summary, facts=facts,
                )
                events.append(
                    DecisionDetectorEvent(
                        schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                        trigger_class="unresolved_gate", subkind=subkind,
                        subject=box.box_id, owner=box.owner, summary=summary,
                        evidence=[EvidenceRef(path=box.rel_file, line=box.line, note=_sanitize_ephemeral(box.first_line)[:140])],
                        facts=facts, package=pkg,
                    )
                )
            elif open_refs:
                subkind = "gate_open"
                ev_id = make_event_id("unresolved_gate", subkind, box.box_id)
                summary = f"box `{box.box_id}` blocked by open gate(s): {open_refs[:3]}"
                facts = {"box_id": box.box_id, "gate_refs": box.gate_refs, "open_refs": open_refs}
                pkg = build_decision_package(
                    event_id=ev_id, trigger_class="unresolved_gate", subkind=subkind,
                    subject=box.box_id, owner=box.owner, summary=summary, facts=facts,
                )
                events.append(
                    DecisionDetectorEvent(
                        schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                        trigger_class="unresolved_gate", subkind=subkind,
                        subject=box.box_id, owner=box.owner, summary=summary,
                        evidence=[EvidenceRef(path=box.rel_file, line=box.line, note=_sanitize_ephemeral(box.first_line)[:140])],
                        facts=facts, package=pkg,
                    )
                )

        # 1b. Pending D9-ack / cap / non-promotion operator decision boundaries
        has_d9 = bool(_D9_PENDING_RX.search(box.full_text)) and not bool(_D9_ALREADY_APPROVED_RX.search(box.full_text))
        has_cap = bool(_CAP_BOUNDARY_RX.search(box.full_text))
        has_op_dec = bool(_OP_DECISION_RX.search(box.full_text))
        if has_d9 or has_cap or has_op_dec:
            subkind = "d9_ack_pending" if has_d9 else ("cap_limit_boundary" if has_cap else "operator_decision_non_promotion")
            ev_id = make_event_id("cap_or_d9_boundary", subkind, box.box_id)
            clean_first = _sanitize_ephemeral(box.first_line)
            summary = f"box `{box.box_id}` ({subkind.replace('_', ' ')}): {clean_first[:120]}"
            facts = {
                "box_id": box.box_id,
                "has_d9_pending": has_d9,
                "has_cap_boundary": has_cap,
                "has_operator_decision": has_op_dec,
            }
            pkg = build_decision_package(
                event_id=ev_id, trigger_class="cap_or_d9_boundary", subkind=subkind,
                subject=box.box_id, owner=box.owner, summary=summary, facts=facts,
            )
            events.append(
                DecisionDetectorEvent(
                    schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                    trigger_class="cap_or_d9_boundary", subkind=subkind,
                    subject=box.box_id, owner=box.owner, summary=summary,
                    evidence=[EvidenceRef(path=box.rel_file, line=box.line, note=clean_first[:140])],
                    facts=facts, package=pkg,
                )
            )

    # 2. Scan holds.yaml (fail closed if missing/unreadable)
    holds, hold_lines = _parse_holds_yaml(hpath)
    n_holds = 0
    if holds is None:
        ev_id = make_event_id("active_hold", "holds_unavailable", "HOLDS-UNAVAILABLE")
        summary = "holds.yaml is missing or unreadable (fail-closed sentinel active)"
        facts = {"hold_id": "HOLDS-UNAVAILABLE", "scope": "all-rows", "launch_only": False, "affected_open_boxes": len(open_boxes), "reason": "holds.yaml missing or unparseable"}
        pkg = build_decision_package(
            event_id=ev_id, trigger_class="active_hold", subkind="holds_unavailable",
            subject="HOLDS-UNAVAILABLE", owner="pipeline-mgmt", summary=summary, facts=facts,
        )
        events.append(
            DecisionDetectorEvent(
                schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                trigger_class="active_hold", subkind="holds_unavailable",
                subject="HOLDS-UNAVAILABLE", owner="pipeline-mgmt", summary=summary,
                evidence=[EvidenceRef(path="handoffs/active/holds.yaml", note="missing or unreadable")],
                facts=facts, package=pkg,
            )
        )
    else:
        n_holds = len(holds)
        for h in holds:
            hid = str(h["id"])
            reason = str(h.get("reason") or "")
            prefixes = list(h.get("row_prefixes") or [])
            is_promo, promo_why = is_promotion_ratification_scope(
                subject=hid, text=reason, row_prefixes=prefixes,
            )
            if is_promo:
                excluded_promo.append(
                    ExcludedPromotionItem(
                        "hold", hid, f"handoffs/active/holds.yaml:{hold_lines.get(hid) or '?'}", promo_why
                    )
                )
                continue

            scope = str(h.get("scope") or "loop-launch")
            launch_only = h.get("launch_only") is True
            target_boxes = {str(x) for x in (h.get("boxes") or [])}
            target_handoffs = {os.path.basename(str(x)) for x in (h.get("handoffs") or [])}
            matched_boxes = [
                b for b in open_boxes
                if (b.box_id in target_boxes) or (not launch_only and os.path.basename(b.rel_file) in target_handoffs)
            ]
            closed_targets = sorted(tb for tb in target_boxes if tb in closed_ids and tb not in open_ids)
            subkind = "hold_loop_launch" if launch_only else "hold_all_rows_or_boxes"
            owner = "autokernel" if ("ak" in hid or "a3b" in hid) else ("autopilot" if "autopilot" in hid else "pipeline-mgmt")
            ev_id = make_event_id("active_hold", subkind, hid)
            summary = f"active hold `{hid}` ({scope}, launch_only={launch_only}) covering {len(matched_boxes)} open box(es)"
            facts = {
                "hold_id": hid,
                "scope": scope,
                "launch_only": launch_only,
                "since": str(h.get("since") or ""),
                "by": str(h.get("by") or ""),
                "reason": _sanitize_ephemeral(reason)[:200],
                "sessions": list(h.get("sessions") or [])[:10],
                "handoffs": sorted(target_handoffs),
                "boxes": sorted(target_boxes),
                "closed_target_boxes": closed_targets,
                "affected_open_boxes": len(matched_boxes),
            }
            evid = [EvidenceRef(path="handoffs/active/holds.yaml", line=hold_lines.get(hid), record=hid, note=_sanitize_ephemeral(reason)[:140])]
            evid.extend(EvidenceRef(path=b.rel_file, line=b.line, record=b.box_id) for b in matched_boxes[:5])
            pkg = build_decision_package(
                event_id=ev_id, trigger_class="active_hold", subkind=subkind,
                subject=hid, owner=owner, summary=summary, facts=facts,
            )
            events.append(
                DecisionDetectorEvent(
                    schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                    trigger_class="active_hold", subkind=subkind,
                    subject=hid, owner=owner, summary=summary,
                    evidence=evid, facts=facts, package=pkg,
                )
            )

    # 3. Scan staged D9-pending coordination patches (optional dir)
    if d9_patches_dir is not None and Path(d9_patches_dir).is_dir():
        pdir = Path(d9_patches_dir)
        for patch_file in sorted(pdir.glob("*d9*pending*.patch")):
            sha = hashlib.sha256(patch_file.read_bytes()).hexdigest()
            subj = patch_file.stem
            ev_id = make_event_id("cap_or_d9_boundary", "d9_patch_pending", subj)
            rel_patch = f"{pdir.name}/{patch_file.name}"
            summary = f"staged coordination patch `{patch_file.name}` awaits operator D9-ack"
            facts = {"patch_file": rel_patch, "patch_sha256": sha, "bytes": patch_file.stat().st_size}
            pkg = build_decision_package(
                event_id=ev_id, trigger_class="cap_or_d9_boundary", subkind="d9_patch_pending",
                subject=subj, owner="pipeline-mgmt", summary=summary, facts=facts,
            )
            events.append(
                DecisionDetectorEvent(
                    schema=DETECTOR_EVENT_SCHEMA, event_id=ev_id,
                    trigger_class="cap_or_d9_boundary", subkind="d9_patch_pending",
                    subject=subj, owner="pipeline-mgmt", summary=summary,
                    evidence=[EvidenceRef(path=rel_patch, record=f"sha256:{sha[:12]}", note="staged D9-pending patch")],
                    facts=facts, package=pkg,
                )
            )

    # 4. Optional live rowflow refusal-cap / row-parked scan
    if include_rowflow_caps and flags_dir is not None and Path(flags_dir).is_dir():
        events.extend(_scan_rowflow_caps(Path(flags_dir), excluded_promo))

    # Optional owner filter
    if owner_filter:
        of = owner_filter.strip().lower()
        events = [e for e in events if of in e.owner.lower()]

    # Deterministic ordering
    class_order = {c: i for i, c in enumerate(TRIGGER_CLASSES)}
    events.sort(key=lambda e: (class_order.get(e.trigger_class, 99), e.subkind, e.subject))
    excluded_promo.sort(key=lambda x: (x.item_kind, x.subject))

    by_class = {c: sum(1 for e in events if e.trigger_class == c) for c in TRIGGER_CLASSES}
    by_subkind = dict(sorted(collections.Counter(e.subkind for e in events).items()))

    return DecisionScanReport(
        schema=DETECTOR_REPORT_SCHEMA,
        as_of=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        read_only=True,
        never_sends=True,
        promotion_signing_excluded=True,
        counts_by_trigger_class=by_class,
        counts_by_subkind=by_subkind,
        total_events=len(events),
        excluded_promotion_count=len(excluded_promo),
        excluded_promotion_items=excluded_promo,
        events=events,
        scanned_handoff_files=n_files,
        scanned_open_boxes=len(open_boxes),
        scanned_holds=n_holds,
        llm_turns=0,
    )


def audit_ask_user_questions(
    questions: Iterable[Mapping[str, Any]],
    events: Iterable[DecisionDetectorEvent | Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit whether every AskUserQuestion in a period traces to a detector ``evt_<sha12>`` ID."""
    known_ids: set[str] = set()
    for ev in events:
        if isinstance(ev, DecisionDetectorEvent):
            known_ids.add(ev.event_id)
        elif isinstance(ev, Mapping) and ev.get("event_id"):
            known_ids.add(str(ev["event_id"]))

    evt_rx = re.compile(r"\bevt_[0-9a-f]{12}\b")
    total = 0
    traced = 0
    untraced: list[dict[str, Any]] = []
    for q in questions:
        total += 1
        explicit = str(q.get("event_id") or "")
        qtext = str(q.get("question") or "")
        found_id = explicit if explicit in known_ids else None
        if found_id is None:
            m = evt_rx.search(qtext)
            if m and m.group(0) in known_ids:
                found_id = m.group(0)
        if found_id is not None:
            traced += 1
        else:
            untraced.append({"question": qtext[:120], "event_id": explicit or None})

    return {
        "total_questions": total,
        "traced_questions": traced,
        "untraced_questions": len(untraced),
        "traceability_rate": round(traced / total, 4) if total else 1.0,
        "done_when_met": (total == traced),
        "untraced_sample": untraced[:10],
    }


def render_markdown(report: DecisionScanReport) -> str:
    lines = [
        f"# AKPL-P6 Decision-Needed Report ({report.as_of})",
        "",
        f"Total events: **{report.total_events}** "
        f"(unresolved_gate={report.counts_by_trigger_class.get('unresolved_gate', 0)}, "
        f"active_hold={report.counts_by_trigger_class.get('active_hold', 0)}, "
        f"cap_or_d9_boundary={report.counts_by_trigger_class.get('cap_or_d9_boundary', 0)}). "
        f"Excluded promotion-signing items: **{report.excluded_promotion_count}** (operator-only).",
        "",
    ]
    for idx, ev in enumerate(report.events, 1):
        p = ev.package
        lines.extend([
            f"## {idx}. [{ev.trigger_class}/{ev.subkind}] {ev.subject} (`{ev.event_id}`)",
            "",
            p.context,
            "",
            "Evidence:",
        ])
        for ref in ev.evidence:
            loc = f"{ref.path}:{ref.line}" if ref.line else ref.path
            rec = f" [{ref.record}]" if ref.record else ""
            note = f" — {ref.note}" if ref.note else ""
            lines.append(f"- `{loc}`{rec}{note}")
        lines.extend(["", f"**Question:** {p.question}", ""])
        for opt in p.options:
            lines.append(
                f"- **{opt.label}**: {opt.summary} "
                f"*(Tradeoffs: {opt.tradeoffs} | Reversibility: {opt.reversibility} | Blast radius: {opt.blast_radius})*"
            )
        lines.extend(["", f"**Default if no choice:** {p.default_if_no_choice}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AKPL-P6 read-only decision-needed detector")
    ap.add_argument("--workspace", default="/workspace")
    ap.add_argument("--holds", default=None)
    ap.add_argument("--d9-patches-dir", default=None)
    ap.add_argument("--flags", default=None)
    ap.add_argument("--include-rowflow-caps", action="store_true")
    ap.add_argument("--owner", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rep = detect_decisions(
        args.workspace,
        holds_path=args.holds,
        d9_patches_dir=args.d9_patches_dir,
        flags_dir=args.flags,
        owner_filter=args.owner,
        include_rowflow_caps=args.include_rowflow_caps,
    )
    print(json.dumps(rep.to_dict(), indent=2, sort_keys=True) if args.json else render_markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
