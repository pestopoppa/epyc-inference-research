"""Variable-mode actor context: the bundle is a DIRECTORY, the prompt is its INDEX.

The planner/author prompt used to inline the whole rendered context bundle
(`actors.render_context`): DS41 run 7 sent 95.7k chars, run 8 75.9k after the seat's
diet. opencode's conversation is append-only, so every byte of it sat in every step:
the plain seat opened at 39,451 tokens and peaked at 93,490 on a 98,304-token slot
(run 8), and every arm of the DS41-C20c seat A/B compacted. This is the RLM pattern
adapted to opencode: the prompt carries a compact index (task, reply schema, a table
of contents with sizes, a resolved target card and the few sections the planner
always needs), and the rest of the bundle lives in a per-call directory OUTSIDE the
conversation, where the model pulls only what it needs with its native tools.

MEASURED (static, Qwen3.8-27B vocab via `llama-tokenize --no-escape`): the real run-8
planner prompt is 75,978 chars / 26,293 tokens inline and 15,864 / 5,510 as an index;
run 7's pre-diet prompt (95.7k was its argv-quoted size) is 92,757 / 32,917 -> 16,138 /
5,629. The rest of run 8's 39,451 first-step tokens (~13.2k) is opencode's own system
prompt, tool schemas and the lane's AGENTS.md, which no prompt change can remove.

WHY FILES AND NOT MCP TOOLS. The plain seat (the campaign default) runs bare
`opencode run --auto` with no `OPENCODE_CONFIG`: the global config has no `mcp` block,
so no MCP server exists in that seat. Its native tools do: the DS41 plain transcripts
show `bash`, `read` (1-indexed `offset`/`limit`), `grep` and `glob`, and `read`/`grep`
of paths OUTSIDE `--dir` work, because opencode's `external_directory` default is
`ask` and `--auto` approves every non-denied ask (run 8 read
`/mnt/raid0/llm/llama.cpp-experimental-deepseek41-20260923/...` and `/tmp/...` from a
lane at `.../workers/lane0`). The bounded seat has the same native tools (its
`tool_output` cap applies to them), so one file tree serves both seats.

LOSSLESS BY CONSTRUCTION. Nothing is re-rendered: the bundle is the exact
`render_context` text, cut at its own section headers. The section files concatenate
back to that text byte for byte, and each JSON block the inline prompt carries is also
exploded into a small tree of pretty-printed files (one per key / list item, split
only when large) that implodes back to the identical object. Variable mode therefore
changes WHERE the planner reads the bundle, never WHAT it may read -- the property the
A/B against inline mode needs.

WHAT STAYS INLINE (`INLINE_SECTIONS`), from the DS41 run-7/8 prompts and replies:

* `program` -- only the target-specific directives run.py PREPENDS to program.md
  (scope "half", author source only, the CPU override of the GPU text below). They
  change what a legal proposal is; program.md itself (`program_strategy`, ~19k chars,
  mostly GPU strategy the CPU directive overrides) goes to a file.
* `profile` -- the hotspot table and ranked families. The one complete run-7
  hypothesis took its `target_symbol` verbatim from that table
  (`mul_mat_qX_K_q8_2_X4_T<...DequantizerQ4K_AVX2, 1>`), the critic rejects a
  mechanism "unsupported by the profile", and the ranked-family text is the
  instruction to start with the highest-share mechanism. ~6k chars.
* the directive blocks -- superseded ("consider these FIRST"), the two
  diminishing-returns escapes ("mandatory for this turn"), characterised ("do NOT
  re-measure"), already tried, and the rejection feedback ("answer these"). Each is an
  instruction for THIS turn and each is small (run 8: 32 chars in total).
* a TARGET CARD (new, variable mode only): model, threads, speculation, env, topology
  and build dir resolved from the target JSON. Run 8's first tool call went straight to
  the build tree the target names; the other ~22k chars of that JSON (digests,
  provenance, a repeated full-transfer target) are reference material.

To files, with a SUMMARY inline (`SUMMARY_SECTIONS`): `node_profile` -- the per-op
wall shares from the instrumented sibling build. `render_context` did not print it at
all before 2026-09-24 although the CPU directive says "Read node_profile"; it now renders
in both modes (~3.9k chars on the run-8 observation), and here its head (instrument
caveat + mechanism-family share table) stays in the index while the per-op, weight-path,
host-phase and engram tables are a file named as required reading.

To files: the target JSON, program.md, shared history (12-21k chars, "suggestions
only"), serving observations ("recall") and the operator inbox. The inbox is named as
required reading in the index: run 7's hypothesis cited two of its figures, so the
planner does use it -- the A/B shows whether it reads it when not force-fed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
import uuid
from typing import Any, Iterable, Mapping, Sequence

from . import figure_lint
from .actor_context_json import (  # noqa: F401  (re-exported)
    MAX_SPLIT_DEPTH, SPLIT_MIN_CHARS, TOC_MAX_CHILDREN, _dump, _get, _is_dir, _json_toc, _k,
    _names, _resolve, explode, implode)

#: Sibling of the lane worktree (never inside it: a file there would ride into the
#: authored diff and into the author's `git status` ground-truth check).
BUNDLE_DIR = "actor-context"
#: INF-78 OAB-7: the bundle travels to the ORCHESTRATOR as `ChatRequest.context_bundle`
#: and its REPL holds it as the variable `context` (`orchestrator_bundle`). Only the
#: `orchestrator` backend kind honours it; every other kind stays inline.
ORCH_MODE = "orchestrator-variable"
MODES = ("inline", "variable", ORCH_MODE)
#: `seat.arm` suffix on the VB-AK-SEAT call record for a variable-mode call.
ARM_SUFFIX = "+ctx-variable"
#: ... and for an orchestrator-variable call.
ORCH_ARM_SUFFIX = "+ctx-orch-variable"
#: The orchestrator's payload schema (epyc-orchestrator src/repl_environment/context_bundle.py).
ORCH_BUNDLE_SCHEMA = "epyc.orchestrator.context_bundle.v1"

#: (key, header prefixes) in the order `actors.render_context` emits them. The split
#: only honours a header whose order is after the last one matched, and stops matching
#: inside the inbox (always last), so operator prose that happens to contain a header
#: cannot re-open an earlier section. A mis-split is a mislabel, never a loss: the cut
#: points only partition the text.
SECTION_HEADERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("target", ("## Selected target (original launch, model, requests and build)",)),
    ("program", ("## Standing constraints and settled questions (read this first)",)),
    ("superseded", ("## Formed but never measured — consider these FIRST",)),
    ("profile", ("## CPU profile for the selected experimental target",
                 "## Where the device time actually goes (rocprofv3, current champion)")),
    ("node_profile", ("## Node profile — per-op wall SHARES on an instrumented sibling "
                      "of the same anchor",)),
    ("long_context", ("## Long-context regime — the target is ALSO judged at depth",)),
    ("exhausted_families", ("## DIMINISHING-RETURNS ESCAPE — mandatory for this turn",)),
    ("stagnant_families", ("## Family-level diminishing returns — abstraction escape required",)),
    ("characterised", ("## Characterised — do NOT re-measure these",)),
    ("already_tried", ("## Already tried",)),
    ("shared_history", ("## Shared historical mechanisms — transfer NOT established",)),
    ("serving_observations", ("## Original serving observations — recall, not qualified gains",)),
    ("hypothesis_rejections", ("## Your hypothesis was rejected — answer these, do not re-derive",)),
    ("patch_rejections", ("## Your patch was rejected — answer these, do not re-derive",)),
    ("inbox", ("## Operator suggestions (async; use if relevant)",)),
)
#: Sections whose body carries one ```json block the inline prompt shows.
JSON_SECTIONS = frozenset({"target", "shared_history", "serving_observations"})
#: Kept verbatim in the prompt (see the module docstring for the evidence).
INLINE_SECTIONS = frozenset({"preamble", "program", "superseded", "profile", "long_context",
                             "exhausted_families", "stagnant_families", "characterised",
                             "already_tried", "hypothesis_rejections", "patch_rejections"})
#: File sections whose HEAD (everything before its second `### ` sub-heading) is also
#: shown in the index, followed by a pointer to the full file. `node_profile` renders at
#: ~3.9k chars on the run-8 observation (a quarter of the ~16k index): its head -- the
#: instrument caveat and the mechanism-family wall-share table, ~1.2k -- is what orients
#: a proposal (dense vs expert matmul), while the per-op / weight-path / host-phase /
#: engram tables and the limitations are reference the planner pulls when it needs them.
#: A section with fewer than two sub-headings (an absent profile: status + reason) is
#: its own summary, shown whole.
SUMMARY_SECTIONS = frozenset({"node_profile"})
#: Required reading named in the index for a file section, beyond the heading heuristic.
REQUIRED_SECTIONS = {
    "node_profile": "node_profile -- the CPU directive says to read it: per-op, weight-path, "
                    "host-phase and engram SHARES for this anchor",
}
#: Sub-headings listed per file-only markdown section (file:line jump table).
TOC_MAX_HEADINGS = 40
#: Per-attempt digest catalog (`AK-ATTEMPT-DIGEST-1`, intake-2874 context folding):
#: full attempt records live under `ATTEMPTS_DIR` in the per-call bundle directory.
ATTEMPTS_DIR = "attempts"
DIGEST_NOTE_MAX_CHARS = 55
_STALE_MAGNITUDE_FIELDS = frozenset({"effect_fraction", "exact_effect", "target_effect"})
_FAILED_ATTEMPT_STATUSES = frozenset({
    "abstained", "authoring_failed", "authoring_harness_failure", "authoring_refused",
    "bench_failed", "hypothesis_retired", "lane_error", "patch_rounds_exhausted",
    "refused_at_formation", "runtime_refused", "scope_blocked", "screened_out",
})

_JSON_BLOCK = re.compile(r"```json\n(.*)\n```", re.S)
_HEADING = re.compile(r"^(#{1,4}) (.+)$")


@dataclass
class Section:
    key: str
    text: str

    @property
    def inline(self) -> bool:
        return self.key in INLINE_SECTIONS

    @property
    def summarized(self) -> bool:
        return self.key in SUMMARY_SECTIONS


def section_summary(section: Section) -> str:
    """The head of a `SUMMARY_SECTIONS` section: its text up to the second `### `
    line (outside code fences), or the whole section when it has fewer than two."""
    starts = []
    offset = 0
    fence = False
    for line in section.text.splitlines(keepends=True):
        if line.startswith("```"):
            fence = not fence
        elif not fence and line.startswith("### "):
            starts.append(offset)
        offset += len(line)
    return section.text if len(starts) < 2 else section.text[:starts[1]]


def split_sections(text: str) -> list[Section]:
    """Cut the rendered context at its own section headers. `''.join` of the texts
    is the input, always; `program` is further cut at program.md's first H1."""
    cuts: list[tuple[int, str]] = []
    order = {key: i for i, (key, _) in enumerate(SECTION_HEADERS)}
    last = -1
    offset = 0
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\n")
        if last < order["inbox"]:
            for key, prefixes in SECTION_HEADERS:
                if order[key] > last and bare in prefixes:
                    cuts.append((offset, key))
                    last = order[key]
                    break
        offset += len(line)
    sections: list[Section] = []
    if not cuts or cuts[0][0] > 0:
        sections.append(Section("preamble", text[:cuts[0][0] if cuts else len(text)]))
    for i, (start, key) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
        body = text[start:end]
        if key == "program":
            sections.extend(_split_program(body))
        else:
            sections.append(Section(key, body))
    return [s for s in sections if s.text]


def _split_program(body: str) -> list[Section]:
    """The run.py directives before program.md's first `# ` line stay `program`; the
    strategy document itself becomes `program_strategy`."""
    match = re.search(r"(?m)^# ", body)
    if match is None:
        return [Section("program", body)]
    return [Section("program", body[:match.start()]),
            Section("program_strategy", body[match.start():])]


def json_payload(section: Section) -> Any:
    """The JSON object a JSON section shows inline (None when it carries none)."""
    match = _JSON_BLOCK.search(section.text)
    return json.loads(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
#: (label, path) of the target facts every proposal needs, resolved through pointers.
CARD_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("scope", ("scope",)),
    ("common CPU scope", ("common_cpu_scope", "scope")),
    ("backend", ("recipe", "backend")),
    ("model", ("recipe", "template", "model")),
    ("threads", ("recipe", "template", "threads")),
    ("ctx / batch / ubatch", ()),
    ("speculation", ("recipe", "template", "spec_decode")),
    ("env", ("recipe", "template", "env")),
    ("topology", ("recipe", "topology_prefix")),
    ("build dir (anchor binary)", ("recipe", "build_dir")),
    ("build recipe", ("build_recipe", "name")),
    ("frozen requests", ("requests",)),
    ("hotspot status", ("hotspot_status",)),
    ("long-context target depth (tokens)", ("long_context", "depth_tokens")),
)


#: OAB-11: the card's build-dir label when the seat runs the lane guard. The plain
#: planner read the anchor's SOURCE because the only tree the prompt named was the
#: anchor build's; under the guard the card names the lane first as THE source tree.
GUARDED_BUILD_LABEL = "build dir (anchor BINARY: read-only, binaries only; never read source there)"


def _unsourced_block(sections: list[Section]) -> list[str]:
    """AK-TOOL-UNSOURCED-LINT: name every ratio/percent figure whose SECTION cites no
    resolvable raw path. Flag, never mutate: sections are shown verbatim."""
    rows = []
    for sec in sections:
        _text, flagged = figure_lint.mark_text(sec.text, section_level=True)
        if flagged:
            rows.append(f"- `{sec.key}`: " + ", ".join(flagged[:6])
                        + (f" (+{len(flagged) - 6} more)" if len(flagged) > 6 else ""))
    if not rows:
        return []
    return [f"{figure_lint.UNSOURCED_MARK} figures below have no resolvable raw RESULT path "
            "anywhere in their section; treat them as unverified priors:", *rows, ""]


def target_card(target: Any, *, lane: Path | str | None = None) -> list[str]:
    """The resolved facts every proposal needs. With `lane` (the lane guard), the first
    row names the lane as THE source tree and the build dir is labelled a binary."""
    if not isinstance(target, dict):
        return []
    lines = [f"- source tree (THE tree to read and cite; your working directory): {lane}"
             ] if lane is not None else []
    for label, path in CARD_FIELDS:
        if lane is not None and path == ("recipe", "build_dir"):
            label = GUARDED_BUILD_LABEL
        if not path:
            dims = [_get(target, "recipe", "template", key) for key in ("ctx", "batch", "ubatch")]
            value = None if all(d is None for d in dims) else " / ".join(str(d) for d in dims)
        else:
            value = _get(target, *path)
        if value is None:
            continue
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            shown = " ".join(value)
        elif isinstance(value, (dict, list)):
            shown = json.dumps(value, sort_keys=True)
        else:
            shown = str(value)
        lines.append(f"- {label}: {shown}")
    return lines


def _headings(text: str) -> list[tuple[int, str]]:
    out = []
    fence = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            fence = not fence
        match = None if fence else _HEADING.match(line.lstrip("- ") if line.startswith("- #")
                                                   else line)
        if match:
            out.append((n, line.lstrip("- ").strip()))
    return out


_MUST_READ = re.compile(r"settled|not this loop|do not|standing rules|dead", re.I)
#: program.md's distilled-learnings sections ("## Learnings <date> (...)") are the loop's
#: durable journal. In variable mode `program_strategy` is a file, and no Learnings heading
#: matches `_MUST_READ`, so they would sit in the jump table but never in "Read these before
#: you propose". Scoped to that one section: other sections' headings are unchanged.
_LEARNINGS_HEADING = re.compile(r"^#+\s+Learnings\b")


def _must_read(section_key: str, heading: str) -> bool:
    if section_key == "inbox":
        return False
    return bool(_MUST_READ.search(heading)
                or (section_key == "program_strategy" and _LEARNINGS_HEADING.match(heading)))


def _attempt_is_stale(row: Mapping[str, Any]) -> bool:
    return (bool(row.get("stale_epoch")) or (row.get("same_epoch") is False)
            or bool(row.get("magnitude_redacted")))


def _attempt_record_for_file(row: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one attempt dict without touching redacted cross-epoch magnitude fields."""
    stale = _attempt_is_stale(row)
    out: dict[str, Any] = {}
    for key in row:
        out[key] = None if (stale and key in _STALE_MAGNITUDE_FIELDS) else row[key]
    if stale:
        out.setdefault("magnitude_redacted", True)
    return out


def _dedupe_attempts(attempts: Iterable[Mapping[str, Any]] | None) -> list[Mapping[str, Any]]:
    if not attempts:
        return []
    out: list[Mapping[str, Any]] = []
    seen: set[tuple[str, Any]] = set()
    for row in attempts:
        if not isinstance(row, Mapping):
            continue
        aid = row.get("attempt_id")
        key = ("id", str(aid)) if aid else ("obj", id(row))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _attempt_rel_path(index_1based: int, total: int) -> str:
    width = max(3, len(str(max(1, total))))
    return f"{ATTEMPTS_DIR}/{index_1based:0{width}d}.json"


def _attempt_digest_entry(row: Mapping[str, Any], target_ref: str, *,
                          mode: str = "variable") -> str:
    """Format one 2-3 sentence digest for an attempt plus its per-call record path."""
    mech = str(row.get("mechanism_id") or "").strip() or "(unlabeled)"
    status = str(row.get("status") or "").strip() or "unknown"
    if _attempt_is_stale(row):
        outcome = "stale-epoch"
    else:
        eff = row.get("effect_fraction")
        outcome = (f"{eff * 100:+.2f}%" if isinstance(eff, (int, float))
                   and not isinstance(eff, bool) else "unmeasured")
    surf = str(row.get("target_surface") or "").strip()
    sym = str(row.get("target_symbol") or "").strip()
    surf_short = surf.rsplit("/", 1)[-1] if surf else ""
    loc = f"{surf_short}::{sym}" if (surf_short and sym) else (surf_short or sym)
    s1 = f"- Tried {mech}" + (f" ({loc})" if loc else "") + f": {status}, {outcome}."

    raw_note = (
        (row.get("refusal_reason") if status in _FAILED_ATTEMPT_STATUSES else None)
        or row.get("statement")
        or row.get("falsifier")
        or row.get("refusal_reason")
        or ""
    )
    note = re.sub(r"\s+", " ", str(raw_note)).strip()
    if len(note) > DIGEST_NOTE_MAX_CHARS:
        note = note[:DIGEST_NOTE_MAX_CHARS - 3].rstrip() + "..."
    if note:
        if not note.endswith((".", "!", "?")):
            note += "."
        s2 = f" {note}"
    else:
        s2 = ""
    s3 = f" Record: {target_ref}." if mode == "orchestrator" else f" File: {target_ref}."
    return s1 + s2 + s3


def _write_attempt_files(directory: Path,
                         attempt_list: list[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], str]]:
    """Write one full JSON record per past attempt under `directory/attempts/`."""
    if not attempt_list:
        return []
    (directory / ATTEMPTS_DIR).mkdir()
    total = len(attempt_list)
    entries: list[tuple[Mapping[str, Any], str]] = []
    for idx, row in enumerate(attempt_list, 1):
        rel = _attempt_rel_path(idx, total)
        record = _attempt_record_for_file(row)
        (directory / rel).write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        entries.append((row, rel))
    return entries


def _attempt_catalog_block(attempt_entries: Sequence[tuple[Mapping[str, Any], str]], *,
                           mode: str = "variable") -> list[str]:
    if not attempt_entries:
        return []
    header = (f"Attempt digest catalog ({len(attempt_entries)} attempts; full records in "
              "`context.json('attempts')`):" if mode == "orchestrator" else
              f"Attempt digest catalog ({len(attempt_entries)} attempts; full records in "
              f"`{ATTEMPTS_DIR}/`):")
    lines = [header]
    for row, ref in attempt_entries:
        lines.append(_attempt_digest_entry(row, ref, mode=mode))
    lines.append("")
    return lines


@dataclass
class Bundle:
    """One materialized call: where it lives, the index prompt text, its files."""
    directory: Path
    sections: list[Section]
    index: str
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    inline_chars: int = 0
    folded_sections: frozenset[str] = field(default_factory=frozenset)

    def seal(self, prompt: str) -> None:
        """Bind the bundle to the exact prompt sent (`manifest.json`): the call
        record's `prompt.sha256` joins to it, and `inline_equivalent_prompt_chars`
        is what inline mode would have sent for the same call."""
        manifest = {
            "schema": "epyc.autokernel.actor_context_bundle.v1",
            "mode": "variable",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prompt": {"sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                       "chars": len(prompt)},
            "inline_equivalent_prompt_chars": len(prompt) - len(self.index) + self.inline_chars,
            "context_chars": self.inline_chars,
            "index_chars": len(self.index),
            "sections": [{"key": s.key, "chars": len(s.text),
                          "inline": s.inline and s.key not in self.folded_sections}
                         for s in self.sections],
            "files": self.files,
        }
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def materialize(context_text: str, parent: Path, *, role: str, scope,
                lane: Path | None = None,
                attempts: Iterable[Mapping[str, Any]] | None = None) -> Bundle:
    """Write one call's bundle under `parent/` and return its index prompt text.
    `lane` (lane guard on) makes the target card name it as THE source tree.

    The bundle directory is SCRATCH, allocated from `scope` (a `scratch.Scope`, the
    actor call's): it is marked, journalled, and released when the call ends. Its
    evidence -- the manifest's prompt digest and per-file digests -- rides on the call
    record, so nothing reads the directory after the call."""
    parent = Path(parent)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    name = f"{stamp}-{role}-{uuid.uuid4().hex[:8]}"
    directory = scope.dir(BUNDLE_DIR, name, at=parent / name)
    sections = split_sections(context_text)
    (directory / "sections").mkdir()
    files: dict[str, dict[str, Any]] = {}
    rows = []
    payloads: dict[str, Any] = {}
    for n, section in enumerate(sections, 1):
        rel = f"sections/{n:02d}-{section.key}.md"
        (directory / rel).write_text(section.text, encoding="utf-8")
        rows.append((section, rel))
        if section.key in JSON_SECTIONS:
            payload = json_payload(section)
            if payload is not None:
                payloads[section.key] = payload
                explode(payload, directory / "json" / section.key)
    attempt_list = _dedupe_attempts(attempts)
    attempt_entries = _write_attempt_files(directory, attempt_list)
    folded = frozenset({"already_tried"}) if attempt_entries else frozenset()
    from .scratch import MARKER
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.name != MARKER):
        data = path.read_bytes()
        files[str(path.relative_to(directory))] = {
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    index = _index_text(directory, rows, payloads, lane=lane,
                        attempt_entries=attempt_entries, folded=folded)
    (directory / "INDEX.md").write_text(index, encoding="utf-8")
    return Bundle(directory=directory, sections=sections, index=index, files=files,
                  inline_chars=len(context_text), folded_sections=folded)


def _index_text(directory: Path, rows: list[tuple[Section, str]],
                payloads: dict[str, Any], *, lane: Path | None = None,
                attempt_entries: Sequence[tuple[Mapping[str, Any], str]] = (),
                folded: frozenset[str] = frozenset()) -> str:
    total = sum(len(s.text) for s, _ in rows)
    on_disk = sum(len(s.text) for s, _ in rows if not s.inline or s.key in folded)
    out = [
        "## Context bundle — VARIABLE mode: most of it is on disk, not in this prompt",
        f"Bundle directory: `{directory}`",
        f"The full planning context is {total:,} chars. The sections marked INLINE "
        f"below are reproduced in full at the end of this index; the other {on_disk:,} "
        "chars are files in that directory. Read only what you need with your file "
        "tools: `read` (1-indexed `offset`/`limit`), `grep` with a `path`, `glob`. The "
        "files are exactly what an inline prompt would have shown -- nothing added, "
        "nothing dropped -- and they stay on disk for this whole call: after a context "
        f"compaction, re-read `{directory}/INDEX.md` instead of working from memory. "
        "`sections/` holds each section verbatim; `json/<section>/` holds the same JSON "
        "split per key (a directory's `_index.json` lists its children in order).",
        "",
    ]
    must: list[str] = []
    for section, rel in rows:
        if section.inline and section.key not in folded:
            continue
        if section.key == "inbox":
            must.append(f"- `{rel}` — operator suggestions for this campaign (read it all)")
        if section.key in REQUIRED_SECTIONS:
            must.append(f"- `{rel}` — {REQUIRED_SECTIONS[section.key]}")
        for line, heading in _headings(section.text):
            if _must_read(section.key, heading):
                must.append(f"- `{rel}` L{line}: {heading}")
    if must:
        out.append("Read these before you propose. The critic reviews your proposal "
                   "against the FULL bundle and rejects one that contradicts it:")
        out.extend(must)
        out.append("")
    out.append("| # | section | file | chars | lines | in prompt |")
    out.append("|---|---|---|---|---|---|")
    for n, (section, rel) in enumerate(rows, 1):
        extra = ""
        if section.key in payloads:
            extra = (f" (+ `json/{section.key}/`)" if _is_dir(payloads[section.key], 0)
                     else f" (+ `json/{section.key}.json`)")
        placement = ("file + digest catalog" if section.key in folded else
                     "INLINE" if section.inline else
                     "file + summary" if section.summarized else "file")
        out.append(f"| {n} | {section.key} | `{rel}`{extra} | {len(section.text):,} | "
                   f"{section.text.count(chr(10))} | {placement} |")
    out.append("")
    headed = [(section, rel) for section, rel in rows
              if not section.inline and section.key not in payloads]
    if headed:
        out.append("Headings in the file-only markdown sections (file → line):")
        for section, rel in headed:
            heads = _headings(section.text)
            shown = heads[:TOC_MAX_HEADINGS]
            out.append(f"- `{rel}`: " + "; ".join(f"L{n} {h}" for n, h in shown)
                       + (f"; (+{len(heads) - len(shown)} more)" if len(heads) > len(shown)
                          else ""))
        out.append("")
    if payloads:
        out.append("JSON keys with sizes (chars, as pretty-printed):")
        for key, payload in payloads.items():
            out.extend(_json_toc(payload, key))
        out.append("")
    card = target_card(payloads.get("target"), lane=lane)
    if card:
        out.append("Target card (resolved from the target section; full JSON in `json/target/`):")
        out.extend(card)
        out.append("")
    out.extend(_unsourced_block([sec for sec, _rel in rows]))
    out.extend(_attempt_catalog_block(attempt_entries, mode="variable"))
    out.append("=== INLINE sections (verbatim) ===")
    out.append("")
    index = "\n".join(out)
    parts = []
    for section, rel in rows:
        if section.inline and section.key not in folded:
            parts.append(section.text)
        elif section.summarized:
            head = section_summary(section)
            if head == section.text:
                parts.append(section.text)
            else:
                parts.append(head.rstrip("\n") + "\n"
                             f"(summary -- the rest of this section, "
                             f"{len(section.text) - len(head):,} chars, is "
                             f"`{directory}/{rel}`)\n\n")
    return index + "".join(parts).rstrip("\n")


# ---------------------------------------------------------------------------
# INF-78 OAB-7: the bundle as the orchestrator REPL's `context` variable
# ---------------------------------------------------------------------------
#: One line per section for the orchestrator's section table ("about" column).
SECTION_ABOUT = {
    "preamble": "the task line",
    "target": "target JSON: launch, model, requests, build (card below)",
    "program": "run.py scope directives for this target",
    "program_strategy": "program.md strategy (GPU text; the CPU directive overrides it)",
    "superseded": "formed but never measured: consider FIRST",
    "profile": "CPU/GPU profile: hotspot table and ranked families",
    "node_profile": "per-op wall SHARES (summary in prompt; required reading)",
    "exhausted_families": "diminishing-returns escape: mandatory this turn",
    "stagnant_families": "family-level diminishing returns: escape required",
    "characterised": "characterised: do NOT re-measure",
    "already_tried": "already tried",
    "shared_history": "shared historical mechanisms (suggestions only)",
    "serving_observations": "original serving observations (recall)",
    "hypothesis_rejections": "your hypothesis was rejected: answer these",
    "patch_rejections": "your patch was rejected: answer these",
    "inbox": "operator suggestions (required reading)",
}


@dataclass
class OrchestratorBundle:
    """One orchestrator-variable call: the payload the CLI ships as
    `ChatRequest.context_bundle`, and the index text that replaces the context block
    in the prompt. Nothing is written to disk here -- the backend writes the payload
    beside the lane (`actor_orchestrator`), because the orchestrator, not the model,
    reads it."""
    sections: list[Section]
    payload: dict[str, Any]
    index: str
    inline_chars: int = 0
    folded_sections: frozenset[str] = field(default_factory=frozenset)

    def seal(self, prompt: str, *, role: str | None = None) -> None:
        """Bind the payload to the exact prompt sent (its `manifest`, echoed by digest
        in the orchestrator's `context_pulls`)."""
        self.payload["manifest"] = {
            "schema": "epyc.autokernel.actor_context_bundle.v1",
            "mode": ORCH_MODE,
            "role": role,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prompt": {"sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                       "chars": len(prompt)},
            "inline_equivalent_prompt_chars": len(prompt) - len(self.index) + self.inline_chars,
            "context_chars": self.inline_chars,
            "index_chars": len(self.index),
            "sections": [{"key": s.key, "chars": len(s.text),
                          "inline": s.inline and s.key not in self.folded_sections}
                         for s in self.sections],
        }


def orchestrator_bundle(context_text: str, *, role: str,
                        lane: Path | str | None = None,
                        attempts: Iterable[Mapping[str, Any]] | None = None) -> OrchestratorBundle:
    """Split `render_context`'s text into the orchestrator payload (every section,
    verbatim, in order: the section texts concatenate back to `context_text`) and the
    index the prompt carries instead (required reading, JSON keys, target card, and the
    same evidence-chosen INLINE set as file-variable mode)."""
    sections = split_sections(context_text)
    attempt_list = _dedupe_attempts(attempts)
    folded = frozenset({"already_tried"}) if attempt_list else frozenset()
    payloads: dict[str, Any] = {}
    entries = []
    for section in sections:
        payload = json_payload(section) if section.key in JSON_SECTIONS else None
        if payload is not None:
            payloads[section.key] = payload
        about = SECTION_ABOUT.get(section.key, "")
        entries.append({"name": section.key, "text": section.text,
                        "kind": "json" if payload is not None else "text",
                        "inline": section.inline and section.key not in folded,
                        "description": about})
    attempt_entries: list[tuple[Mapping[str, Any], str]] = []
    if attempt_list:
        attempts_payload = [_attempt_record_for_file(r) for r in attempt_list]
        entries.append({
            "name": "attempts",
            "text": ("```json\n"
                     + json.dumps(attempts_payload, indent=2, sort_keys=True, default=str)
                     + "\n```\n"),
            "kind": "json",
            "inline": False,
            "description": "full records for every past attempt",
        })
        attempt_entries = [(row, f"context.json('attempts')[{i}]")
                           for i, row in enumerate(attempt_list)]
    index = _orch_index_text(sections, payloads, lane=lane,
                             attempt_entries=attempt_entries, folded=folded)
    return OrchestratorBundle(sections=sections,
                              payload={"schema": ORCH_BUNDLE_SCHEMA, "sections": entries},
                              index=index, inline_chars=len(context_text),
                              folded_sections=folded)


def _orch_index_text(sections: list[Section], payloads: dict[str, Any], *,
                     lane: Path | str | None = None,
                     attempt_entries: Sequence[tuple[Mapping[str, Any], str]] = (),
                     folded: frozenset[str] = frozenset()) -> str:
    total = sum(len(s.text) for s in sections)
    held = sum(len(s.text) for s in sections if not s.inline or s.key in folded)
    out = [
        "## Context bundle -- ORCHESTRATOR mode: it is the REPL variable `context`",
        f"The full planning context is {total:,} chars in {len(sections)} sections. The "
        "sections marked INLINE are reproduced in full at the end of this index; the other "
        f"{held:,} chars are in `context` and NOT in this prompt. Pull what you need -- "
        "context.get('<section>'), context.grep('<regex>', section='<section>'), "
        "context.json('target.recipe') -- into variables, and print only the slice you "
        "use: pulls cost nothing, printed text is capped per turn. The sections are exactly "
        "what an inline prompt would have shown, nothing added, nothing dropped. The "
        "orchestrator's section table (sizes) follows this prompt.",
        "",
    ]
    must: list[str] = []
    for section in sections:
        if section.inline and section.key not in folded:
            continue
        if section.key == "inbox":
            must.append("- `inbox` -- operator suggestions for this campaign (read it all)")
        if section.key in REQUIRED_SECTIONS:
            must.append(f"- `{section.key}` -- {REQUIRED_SECTIONS[section.key]}")
        for line, heading in _headings(section.text):
            if _must_read(section.key, heading):
                must.append(f"- `{section.key}` line {line}: {heading}")
    if must:
        out.append("Read these before you propose (line numbers are within "
                   "context.get('<section>')). The critic reviews your proposal against the "
                   "FULL bundle and rejects one that contradicts it:")
        out.extend(must)
        out.append("")
    if payloads:
        out.append("JSON keys with sizes (chars, as pretty-printed); reach one with "
                   "context.json('<section>.<key>'):")
        for key, payload in payloads.items():
            out.extend(_json_toc(payload, key))
        out.append("")
    card = target_card(payloads.get("target"), lane=lane)
    if card:
        out.append("Target card (resolved from the target section; the full JSON is "
                   "context['target']):")
        out.extend(card)
        out.append("")
    out.extend(_unsourced_block(sections))
    out.extend(_attempt_catalog_block(attempt_entries, mode="orchestrator"))
    out.append("=== INLINE sections (verbatim) ===")
    out.append("")
    index = "\n".join(out)
    parts = []
    for section in sections:
        if section.inline and section.key not in folded:
            parts.append(section.text)
        elif section.summarized:
            head = section_summary(section)
            if head == section.text:
                parts.append(section.text)
            else:
                parts.append(head.rstrip("\n") + "\n"
                             f"(summary -- the rest of this section, "
                             f"{len(section.text) - len(head):,} chars, is "
                             f"context.get(\"{section.key}\"))\n\n")
    return index + "".join(parts).rstrip("\n")


__all__ = ["ARM_SUFFIX", "ATTEMPTS_DIR", "BUNDLE_DIR", "Bundle", "DIGEST_NOTE_MAX_CHARS",
           "GUARDED_BUILD_LABEL", "INLINE_SECTIONS", "JSON_SECTIONS", "MODES",
           "REQUIRED_SECTIONS", "SECTION_HEADERS", "SUMMARY_SECTIONS", "Section", "explode",
           "implode", "json_payload", "materialize", "section_summary", "split_sections",
           "target_card", "ORCH_ARM_SUFFIX", "ORCH_BUNDLE_SCHEMA", "ORCH_MODE",
           "OrchestratorBundle", "orchestrator_bundle"]
