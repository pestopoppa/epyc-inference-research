#!/usr/bin/env python3
"""Frozen-cohort paired Dense-vs-LSA quality & KLD evaluation harness (LSA-QUALITY-32K-REHAB).

Implements the canonical evaluation harness for `LSA-QUALITY-32K-REHAB`
(`handoffs/active/long-context-program.md:33-39`), gating `LSA-CPU-SPARSE-REHAB`
and `LSA-QUALITY-128K`.

Key properties:
  * Loads the canonical frozen 32K cohort manifest when supplied, or builds a
    deterministic built-in 32K multi-task cohort (RULER/needle, key-value
    retrieval, multi-document QA, summarization-citation) with a SHA-256
    manifest digest.
  * Evaluates paired Dense (baseline) vs LSA (candidate) outputs over identical
    prompts and seeds:
      - Task accuracy (`dense_acc`, `lsa_acc`, `acc_delta`, `acc_delta_pts`)
      - Exact two-sided McNemar test (`b`, `c`, `p_two_sided`)
      - 95% Wilson CI (per-arm) and 95% paired bootstrap CI (delta)
      - Per-token forward KLD(Dense || LSA) and symmetric KLD from full or
        top-K logprob distributions (`mean_kld`, `p95_kld`, `p99_kld`, `max_kld`)
  * Records `top1_agreement_rate`, `greedy_identical_rate`, and
    `first_divergence_pos` strictly as NON-GATING diagnostics (`gating=False`),
    preventing the greedy token-56 false-drop bug.
  * Emits canonical `KEEP-QUALITY` / `DROP-QUALITY` / `INCONCLUSIVE` verdicts
    (plus futility-only `CONTINUE` / `DROP-QUALITY` at 50% interim checkpoints).
  * Supports `--dry-run`, `--replay-json`, and live paired HTTP endpoints
    (`--live-dense-url` / `--live-lsa-url`) with incremental JSONL checkpoints.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Sequence
import urllib.request

SCHEMA_VERSION = "lsa-quality-32k-rehab.v1"
CANONICAL_32K_MANIFEST_PATH = (
    Path("/mnt/raid0")
    / "llm"
    / "tmp"
    / "rope-ctx-assessment"
    / "lsa-screen-20261103"
    / "root"
    / "artifacts"
    / "lsa-screen-20261103"
    / "manifest.json"
)
CANONICAL_32K_MANIFEST_SHA256 = (
    "e5fdb0ff8c64b7891c1ce6c861f099bff613962e1cb7fd24b5f3b66f2d9660dc"
)

NOMINAL_CONTEXT_TOKENS = 32768
BUILTIN_TASK_TYPES = (
    "ruler_needle",
    "kv_retrieval",
    "multidoc_qa",
    "summarization_citation",
)

# Canonical thresholds from handoffs/active/long-context-program.md:36-37
DEFAULT_MIN_ACC_DELTA_PTS = -1.0
DEFAULT_MAX_MEAN_KLD = 0.01
DEFAULT_MAX_P99_KLD = 0.05
DEFAULT_INTERIM_FUTILITY_DROP_PTS = -3.0
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_BOOTSTRAP_SEED = 12345
WILSON_Z_95 = 1.959963984540054

_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_-]")


@dataclass(frozen=True)
class GateThresholds:
    """Decision thresholds for LSA-QUALITY-32K-REHAB."""

    min_acc_delta_pts: float = DEFAULT_MIN_ACC_DELTA_PTS
    max_mean_kld: float = DEFAULT_MAX_MEAN_KLD
    max_p99_kld: float | None = DEFAULT_MAX_P99_KLD
    interim_futility_drop_pts: float = DEFAULT_INTERIM_FUTILITY_DROP_PTS
    min_coverage: float = 1.0
    min_pairs: int = 1
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED


@dataclass(frozen=True)
class CohortItem:
    """Single prompt/eval item in the frozen 32K quality cohort."""

    item_id: str
    split: str
    task_type: str
    expected: str
    prompt: str | None = None
    token_ids_path: Path | None = None
    token_ids_sha256: str | None = None
    prompt_n: int = NOMINAL_CONTEXT_TOKENS
    max_output_tokens: int = 256
    exact_sentinel: bool = False
    scoring_mode: str = "contains_normalized"
    expected_citations: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_prompt_payload(self) -> str | list[int]:
        """Return text prompt or verified decompressed token IDs."""
        if self.token_ids_path is not None:
            raw_bytes = self.token_ids_path.read_bytes()
            if self.token_ids_path.suffix == ".gz":
                raw_bytes = gzip.decompress(raw_bytes)
            if self.token_ids_sha256 is not None:
                actual = hashlib.sha256(raw_bytes).hexdigest()
                if actual != self.token_ids_sha256:
                    raise ValueError(
                        f"token_ids_sha256 mismatch for {self.item_id}: "
                        f"{actual} != {self.token_ids_sha256}"
                    )
            ids = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(ids, list) or len(ids) != self.prompt_n:
                raise ValueError(
                    f"token payload shape mismatch for {self.item_id}: "
                    f"len={len(ids) if isinstance(ids, list) else type(ids).__name__}, "
                    f"expected={self.prompt_n}"
                )
            return [int(x) for x in ids]
        if self.prompt is not None:
            return self.prompt
        raise ValueError(f"cohort item {self.item_id} has neither prompt nor token_ids_path")


@dataclass(frozen=True)
class CohortBundle:
    """Frozen 32K quality cohort plus manifest digest metadata."""

    source: str
    nominal_tokens: int
    manifest_sha256: str
    cohort_sha256: str | None
    items: tuple[CohortItem, ...]


@dataclass(frozen=True)
class PairedItemResult:
    """Scored paired Dense-vs-LSA output for one cohort item."""

    item_id: str
    split: str
    task_type: str
    seed: int
    expected: str
    dense_text: str
    lsa_text: str
    dense_correct: bool
    lsa_correct: bool
    dense_tokens: tuple[int | str, ...] = ()
    lsa_tokens: tuple[int | str, ...] = ()
    forward_klds: tuple[float, ...] = ()
    symmetric_klds: tuple[float, ...] = ()
    top1_matches: tuple[bool, ...] = ()
    first_divergence_pos: int | None = None
    dense_valid: bool = True
    lsa_valid: bool = True
    invalid_reason: str | None = None
    dense_latency_ms: float | None = None
    lsa_latency_ms: float | None = None


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize object deterministically for SHA-256 hashing."""
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    """Return hex SHA-256 of canonical JSON representation."""
    return sha256_bytes(canonical_json_bytes(obj))


# ---------------------------------------------------------------------------
# Deterministic Built-in 32K Multi-Task Cohort & External Manifest Loader
# ---------------------------------------------------------------------------

_FILLER_TOPICS = (
    "telemetry bus synchronization",
    "memory controller refresh schedule",
    "NUMA node affinity verification",
    "flash attention tile alignment",
    "cache line prefetch calibration",
    "checksum verification pipeline",
    "interrupt coalescing threshold",
    "ring buffer watermark tracking",
    "page table walk latency audit",
    "PCIe lane equalization status",
)


def _filler_block(rng: random.Random, block_idx: int, approx_tokens: int = 24) -> str:
    """Generate deterministic neutral filler prose of ~approx_tokens whitespace tokens."""
    topic = _FILLER_TOPICS[block_idx % len(_FILLER_TOPICS)]
    tag = f"LOG-{block_idx:05d}-{rng.randrange(1000, 9999)}"
    val = rng.randrange(100, 999)
    return (
        f"[{tag}] Background diagnostics confirm {topic} passed nominal bounds "
        f"with residual drift {val} microunits across control plane channels."
    )


def _assemble_32k_prompt(
    rng: random.Random,
    *,
    header: str,
    inserts: list[tuple[float, str]],
    footer: str,
    target_tokens: int,
) -> str:
    """Assemble deterministic ~target_tokens prompt with evidence spliced at depth fractions."""
    # Each filler block has ~19 whitespace words (~24 BPE tokens). Target ~0.78 words/token.
    target_words = max(64, int(round(target_tokens * 0.78)))
    insert_words = sum(len(text.split()) for _, text in inserts) + len(header.split()) + len(footer.split())
    filler_words_needed = max(0, target_words - insert_words)
    n_blocks = max(len(inserts) + 1, (filler_words_needed + 18) // 19)

    blocks = [_filler_block(rng, i) for i in range(n_blocks)]
    # Splice inserts in reverse index order so earlier offsets stay intact.
    indexed_inserts = sorted(
        (max(0, min(n_blocks, int(round(frac * n_blocks)))), text)
        for frac, text in inserts
    )
    for pos, text in reversed(indexed_inserts):
        blocks.insert(pos, text)

    return f"{header}\n\n" + "\n".join(blocks) + f"\n\n{footer}"


def build_builtin_32k_cohort(
    *,
    items_per_task: int = 4,
    nominal_tokens: int = NOMINAL_CONTEXT_TOKENS,
    seed: int = 20261201,
) -> CohortBundle:
    """Build deterministic 32K multi-task cohort with SHA-256 manifest digest.

    Covers four task families equally split between `dev` and `heldout`:
      1. `ruler_needle`
      2. `kv_retrieval`
      3. `multidoc_qa`
      4. `summarization_citation`
    """
    if items_per_task < 2:
        raise ValueError("items_per_task must be >= 2 so dev and heldout are both populated")
    rng = random.Random(seed)
    depths = [0.12, 0.37, 0.63, 0.88]
    items: list[CohortItem] = []
    manifest_rows: list[dict[str, Any]] = []

    for task_type in BUILTIN_TASK_TYPES:
        for idx in range(items_per_task):
            split = "dev" if idx < (items_per_task + 1) // 2 else "heldout"
            item_id = f"{split}-{task_type}-{idx:02d}"
            depth = depths[idx % len(depths)]

            if task_type == "ruler_needle":
                needle_code = f"NEEDLE-{rng.randrange(0x1000, 0xFFFF):04X}-{idx:02d}"
                evidence = (
                    f"IMPORTANT RECORD: The secret passkey for station-{idx:02d} is {needle_code}. "
                    f"Verify passkey {needle_code} verbatim."
                )
                prompt = _assemble_32k_prompt(
                    rng,
                    header="You are reading a long diagnostic log. Find the exact station passkey.",
                    inserts=[(depth, evidence)],
                    footer=(
                        f"Question: What is the exact passkey for station-{idx:02d}? "
                        "Reply with only the passkey."
                    ),
                    target_tokens=nominal_tokens,
                )
                expected = needle_code
                scoring_mode = "contains_normalized"
                citations: tuple[str, ...] = ()
                exact_sentinel = True

            elif task_type == "kv_retrieval":
                target_key = f"KEY_{rng.randrange(0x100000, 0xFFFFFF):06X}"
                target_val = f"VAL_{rng.randrange(0x100000, 0xFFFFFF):06X}"
                inserts = []
                n_pairs = 24
                target_slot = idx % n_pairs
                for j in range(n_pairs):
                    frac = (j + 0.5) / n_pairs
                    if j == target_slot:
                        inserts.append((frac, f"KV_ENTRY {target_key} = {target_val}"))
                    else:
                        dk = f"KEY_{rng.randrange(0x100000, 0xFFFFFF):06X}"
                        dv = f"VAL_{rng.randrange(0x100000, 0xFFFFFF):06X}"
                        inserts.append((frac, f"KV_ENTRY {dk} = {dv}"))
                prompt = _assemble_32k_prompt(
                    rng,
                    header="Extract the exact value assigned to the requested key from the KV stream.",
                    inserts=inserts,
                    footer=f"Question: Return the exact value for {target_key}.",
                    target_tokens=nominal_tokens,
                )
                expected = target_val
                scoring_mode = "contains_normalized"
                citations = ()
                exact_sentinel = True

            elif task_type == "multidoc_qa":
                alias = f"ALIAS-{rng.randrange(100, 999)}"
                sector = f"SECTOR-{rng.randrange(10, 99)}"
                codeword = f"ALPHA-{rng.randrange(1000, 9999)}"
                d1 = max(0.05, min(0.45, depth * 0.5))
                d2 = max(0.55, min(0.95, 0.5 + depth * 0.5))
                doc_a = f"[DOC-A] Project {alias} is deployed exclusively in {sector}."
                doc_b = f"[DOC-B] Facilities in {sector} use failover token {codeword}."
                prompt = _assemble_32k_prompt(
                    rng,
                    header="Synthesize facts across multiple separated documents.",
                    inserts=[(d1, doc_a), (d2, doc_b)],
                    footer=(
                        f"Question: Based on DOC-A and DOC-B, what failover token is used by "
                        f"Project {alias}?"
                    ),
                    target_tokens=nominal_tokens,
                )
                expected = codeword
                scoring_mode = "contains_normalized"
                citations = ()
                exact_sentinel = False

            else:  # summarization_citation
                cit_a = f"[CIT-{1000 + idx * 2}]"
                cit_b = f"[CIT-{1001 + idx * 2}]"
                cause = f"LSA-buffer-drift-{idx:02d}"
                fix = f"hist-bin-clamp-{idx:02d}"
                sec_a = (
                    f"{cit_a} Root cause analysis confirmed {cause} triggered tail mismatch "
                    "beyond context position 16384."
                )
                sec_b = (
                    f"{cit_b} Mitigation {fix} restored stability while preserving "
                    "task accuracy across all 32K cohorts."
                )
                prompt = _assemble_32k_prompt(
                    rng,
                    header="Summarize the root cause and mitigation with exact bracketed citations.",
                    inserts=[(0.25, sec_a), (0.75, sec_b)],
                    footer=(
                        f"Question: State the root cause ({cause}) and mitigation ({fix}) "
                        "and include both exact citation tags."
                    ),
                    target_tokens=nominal_tokens,
                )
                expected = f"{cause} {cit_a}; {fix} {cit_b}"
                scoring_mode = "citation_match"
                citations = (cause, fix, cit_a, cit_b)
                exact_sentinel = False

            prompt_sha = sha256_bytes(prompt.encode("utf-8"))
            meta = {
                "depth_fraction": round(depth, 4),
                "prompt_sha256": prompt_sha,
                "approx_word_count": len(prompt.split()),
            }
            item = CohortItem(
                item_id=item_id,
                split=split,
                task_type=task_type,
                expected=expected,
                prompt=prompt,
                prompt_n=nominal_tokens,
                max_output_tokens=256,
                exact_sentinel=exact_sentinel,
                scoring_mode=scoring_mode,
                expected_citations=citations,
                metadata=meta,
            )
            items.append(item)
            manifest_rows.append(
                {
                    "id": item_id,
                    "split": split,
                    "task_type": task_type,
                    "nominal": nominal_tokens,
                    "expected": expected,
                    "exact_sentinel": exact_sentinel,
                    "scoring_mode": scoring_mode,
                    "expected_citations": list(citations),
                    "prompt_sha256": prompt_sha,
                }
            )

    manifest_sha = sha256_obj(
        {
            "schema": SCHEMA_VERSION,
            "seed": seed,
            "nominal": nominal_tokens,
            "rows": manifest_rows,
        }
    )
    return CohortBundle(
        source="builtin-32k-multitask",
        nominal_tokens=nominal_tokens,
        manifest_sha256=manifest_sha,
        cohort_sha256=manifest_sha,
        items=tuple(items),
    )


def load_cohort_manifest(
    manifest_path: Path,
    *,
    nominal_tokens: int = NOMINAL_CONTEXT_TOKENS,
    expected_manifest_sha256: str | None = None,
    verify_token_digests: bool = False,
) -> CohortBundle:
    """Load an external frozen 32K cohort manifest (canonical JSON or generic JSON/JSONL)."""
    raw_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(raw_bytes)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(
            f"cohort manifest SHA-256 mismatch: {manifest_sha} != {expected_manifest_sha256}"
        )

    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError(f"empty cohort manifest: {manifest_path}")

    cohort_sha256: str | None = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [json.loads(line) for line in text.splitlines() if line.strip()]

    if isinstance(parsed, dict):
        cohort_sha256 = parsed.get("cohort_sha256")
        raw_rows = parsed.get("rows") or parsed.get("items")
        if not isinstance(raw_rows, list):
            raise ValueError(f"cohort manifest missing rows/items list: {manifest_path}")
    elif isinstance(parsed, list):
        raw_rows = parsed
    else:
        raise ValueError(f"unsupported cohort manifest JSON shape: {manifest_path}")

    base_dir = manifest_path.parent
    items: list[CohortItem] = []
    for row in raw_rows:
        row_nominal = row.get("nominal")
        if row_nominal is not None and int(row_nominal) != nominal_tokens:
            continue
        item_id = str(row.get("id") or row.get("item_id"))
        split = str(row.get("split") or "dev")
        task_type = str(row.get("task_type") or row.get("group") or "unknown")
        expected = str(row.get("expected") or "")
        exact_sentinel = bool(row.get("exact_sentinel", False))
        scoring_mode = str(
            row.get("scoring_mode")
            or ("strict_exact" if exact_sentinel else "contains_normalized")
        )
        citations = tuple(str(c) for c in (row.get("expected_citations") or ()))
        token_rel = row.get("token_ids")
        token_path = (base_dir / token_rel) if token_rel else None
        token_sha = row.get("token_ids_sha256")
        prompt_n = int(row.get("prompt_n") or row_nominal or nominal_tokens)
        max_out = int(row.get("max_output_tokens") or 256)
        item = CohortItem(
            item_id=item_id,
            split=split,
            task_type=task_type,
            expected=expected,
            prompt=row.get("prompt"),
            token_ids_path=token_path,
            token_ids_sha256=token_sha,
            prompt_n=prompt_n,
            max_output_tokens=max_out,
            exact_sentinel=exact_sentinel,
            scoring_mode=scoring_mode,
            expected_citations=citations,
            metadata={
                k: v
                for k, v in row.items()
                if k
                not in {
                    "id",
                    "item_id",
                    "split",
                    "task_type",
                    "group",
                    "expected",
                    "prompt",
                    "token_ids",
                    "token_ids_sha256",
                    "prompt_n",
                    "max_output_tokens",
                    "exact_sentinel",
                    "scoring_mode",
                    "expected_citations",
                }
            },
        )
        if verify_token_digests and item.token_ids_path is not None:
            item.resolve_prompt_payload()
        items.append(item)

    if not items:
        raise ValueError(
            f"no cohort items matched nominal={nominal_tokens} in {manifest_path}"
        )

    return CohortBundle(
        source=str(manifest_path),
        nominal_tokens=nominal_tokens,
        manifest_sha256=manifest_sha,
        cohort_sha256=cohort_sha256,
        items=tuple(items),
    )


# ---------------------------------------------------------------------------
# Response & Task Accuracy Scoring
# ---------------------------------------------------------------------------


def garbage_reason(text: str | None) -> str:
    """Detect empty or NaN-logit bang-run / single-char-run outputs."""
    if text is None or not text.strip():
        return "empty"
    stripped = text.strip()
    if stripped.count("!") >= max(4, int(0.5 * len(stripped))):
        return "bang-run"
    if len(set(stripped)) <= 2 and len(stripped) >= 8:
        return "single-char-run"
    return ""


def _contains_token_bounded(haystack: str, needle: str) -> bool:
    """Match needle in haystack with alphanumeric boundaries when needle starts/ends with word chars."""
    if not needle:
        return False
    escaped = re.escape(needle)
    prefix = r"(?<![A-Za-z0-9_-])" if _WORD_CHAR_RE.match(needle[0]) else ""
    suffix = r"(?![A-Za-z0-9_-])" if _WORD_CHAR_RE.match(needle[-1]) else ""
    return re.search(prefix + escaped + suffix, haystack) is not None


def score_task_response(
    response_text: str,
    expected: str,
    *,
    scoring_mode: str = "contains_normalized",
    expected_citations: Sequence[str] = (),
) -> tuple[bool, str | None]:
    """Score a model response deterministically. Returns `(correct, invalid_reason)`."""
    bad = garbage_reason(response_text)
    if bad:
        return False, bad
    if "<think>" in response_text.lower() and "</think>" not in response_text.lower():
        return False, "unclosed_think"

    cleaned = response_text.strip()
    target = expected.strip()

    if scoring_mode == "strict_exact":
        return cleaned == target, None

    if scoring_mode == "citation_match":
        markers = list(expected_citations) if expected_citations else [target]
        ok = all(_contains_token_bounded(cleaned, m) for m in markers)
        return ok, None

    # Default: contains_normalized (exact match OR boundary-safe normalized match)
    if cleaned == target:
        return True, None
    norm_resp = " ".join(cleaned.split())
    norm_exp = " ".join(target.split())
    if norm_resp == norm_exp:
        return True, None
    return _contains_token_bounded(norm_resp, norm_exp), None


# ---------------------------------------------------------------------------
# Per-Token KLD & Distribution Math (Full + Top-K Logprobs)
# ---------------------------------------------------------------------------


def _log_softmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    finite = [v for v in values if v != -math.inf]
    if not finite:
        raise ValueError("all logprobs are -inf")
    m = max(finite)
    if not math.isfinite(m):
        raise ValueError(f"non-finite logprob encountered: {m}")
    exps = [0.0 if v == -math.inf else math.exp(v - m) for v in values]
    total = math.fsum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("degenerate log_softmax normalizer")
    log_z = m + math.log(total)
    return [v - log_z for v in values]


def _normalize_if_over_one(dist: dict[str, float]) -> dict[str, float]:
    total = math.fsum(dist.values())
    if total > 1.0:
        return {k: v / total for k, v in dist.items()}
    return dist


def extract_step_distribution(
    step_entry: Any,
    *,
    prefer_text: bool = False,
) -> dict[str, float]:
    """Normalize a single token's probability/logprob entry into `{token_key: prob}`.

    Supports:
      * llama.cpp `completion_probabilities` dict (`top_logprobs` / `top_probs` / `probs`)
      * Dict with explicit `logprobs` or `probs` sub-dict
      * Flat `{token: logprob_or_prob}` dict
      * Sequence of full-vocabulary logprobs (`list[float]`)
    """
    if isinstance(step_entry, (list, tuple)):
        if not step_entry:
            raise ValueError("empty logprob vector")
        vals = [float(x) for x in step_entry]
        for v in vals:
            if math.isnan(v) or v == math.inf:
                raise ValueError(f"non-finite logprob: {v}")
        log_probs = _log_softmax(vals)
        return {str(i): math.exp(lp) for i, lp in enumerate(log_probs)}

    if not isinstance(step_entry, dict):
        raise ValueError(f"unsupported step_entry type: {type(step_entry).__name__}")

    if isinstance(step_entry.get("probs"), dict):
        return _parse_flat_mapping(step_entry["probs"], is_logprob=False)
    if isinstance(step_entry.get("logprobs"), dict):
        return _parse_flat_mapping(step_entry["logprobs"], is_logprob=True)

    top_list = (
        step_entry.get("top_probs")
        or step_entry.get("top_logprobs")
        or step_entry.get("probs")
    )
    if isinstance(top_list, list):
        if not top_list:
            raise ValueError("empty top_logprobs list")
        dist: dict[str, float] = {}
        for idx, item in enumerate(top_list):
            if not isinstance(item, dict):
                raise ValueError(f"top_logprobs item is not dict: {item!r}")
            if not prefer_text and item.get("id") is not None:
                key = f"id:{item['id']}"
            elif item.get("token") is not None:
                key = f"tok:{item['token']}"
            elif item.get("id") is not None:
                key = f"id:{item['id']}"
            else:
                key = f"idx:{idx}"

            if "prob" in item and item["prob"] is not None:
                p = float(item["prob"])
                if not math.isfinite(p) or p < 0.0:
                    raise ValueError(f"invalid prob value: {p}")
            elif "logprob" in item and item["logprob"] is not None:
                lp = float(item["logprob"])
                if math.isnan(lp) or lp == math.inf:
                    raise ValueError(f"non-finite logprob: {lp}")
                p = 0.0 if lp == -math.inf else math.exp(lp)
            else:
                raise ValueError(f"missing prob/logprob in {item!r}")
            dist[key] = dist.get(key, 0.0) + p
        if not dist or math.fsum(dist.values()) <= 0.0:
            raise ValueError("zero total probability in top_logprobs")
        return _normalize_if_over_one(dist)

    return _parse_flat_mapping(step_entry, is_logprob=None)


def _parse_flat_mapping(
    mapping: dict[Any, Any],
    *,
    is_logprob: bool | None,
) -> dict[str, float]:
    if not mapping:
        raise ValueError("empty distribution mapping")
    raw: dict[str, float] = {}
    for k, v in mapping.items():
        fv = float(v)
        if math.isnan(fv) or fv == math.inf:
            raise ValueError(f"non-finite value for {k!r}: {fv}")
        raw[str(k)] = fv

    vals = list(raw.values())
    if is_logprob is None:
        if any(v < 0.0 for v in vals):
            is_logprob = True
        elif math.fsum(vals) <= 1.0 + 1e-6:
            is_logprob = False
        else:
            is_logprob = True

    if not is_logprob:
        if any(v < 0.0 for v in vals):
            raise ValueError("negative probability encountered")
        total = math.fsum(vals)
        if total <= 0.0:
            raise ValueError("zero total probability")
        return _normalize_if_over_one(raw)

    # Logprobs: normalize only if unnormalized logits (> 0 or exp sum > 1 + 1e-6),
    # preserving truncated top-K tail mass when sum(exp(lp)) <= 1.0.
    exps = {k: (0.0 if v == -math.inf else math.exp(v)) for k, v in raw.items()}
    total_exp = math.fsum(exps.values())
    if any(v > 0.0 for v in vals) or total_exp > 1.0 + 1e-6:
        keys = list(raw.keys())
        lps = _log_softmax([raw[k] for k in keys])
        return {k: math.exp(lp) for k, lp in zip(keys, lps)}
    if total_exp <= 0.0:
        raise ValueError("zero total probability from logprobs")
    return _normalize_if_over_one(exps)


def _fill_topk_tail(
    dist: dict[str, float], union_keys: set[str], eps: float
) -> tuple[dict[str, float], float]:
    """Impute missing union-set mass from truncated top-K tail (repo convention)."""
    clean = _normalize_if_over_one(dist)
    listed = math.fsum(clean.values())
    tail = max(0.0, 1.0 - listed)
    missing = [k for k in union_keys if k not in clean]
    if missing and tail > 1e-12:
        positives = [v for v in clean.values() if v > 0.0]
        kth = min(positives) if positives else 0.0
        per = min(kth, tail / len(missing))
    else:
        per = 0.0
    filled = {k: clean.get(k, per) for k in union_keys}
    rest = max(0.0, 1.0 - math.fsum(filled.values()))
    if rest < eps:
        rest = 0.0
    return filled, rest


def token_kld_nats(
    p_dist: dict[str, float],
    q_dist: dict[str, float],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute forward KL(P || Q) in nats over full or truncated top-K distributions."""
    if not p_dist or not q_dist:
        raise ValueError("empty distribution passed to token_kld_nats")
    union = set(p_dist) | set(q_dist)
    pv, pr = _fill_topk_tail(p_dist, union, eps)
    qv, qr = _fill_topk_tail(q_dist, union, eps)

    kl = 0.0
    for k in union:
        p = pv[k]
        if p > 0.0:
            q = max(qv[k], eps)
            kl += p * math.log(p / q)
    if pr > 0.0:
        kl += pr * math.log(pr / max(qr, eps))
    return max(0.0, kl)


def compute_step_kld(
    p_dist: dict[str, float],
    q_dist: dict[str, float],
    *,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Return `(forward_kld, symmetric_kld)` in nats.

    `forward_kld = KL(P || Q)`, `symmetric_kld = 0.5 * (KL(P || Q) + KL(Q || P))`.
    """
    fwd = token_kld_nats(p_dist, q_dist, eps=eps)
    rev = token_kld_nats(q_dist, p_dist, eps=eps)
    return fwd, 0.5 * (fwd + rev)


def _argmax_key(dist: dict[str, float]) -> str:
    return max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0]


def align_and_score_distributions(
    dense_steps: Sequence[Any],
    lsa_steps: Sequence[Any],
    *,
    dense_tokens: Sequence[int | str] = (),
    lsa_tokens: Sequence[int | str] = (),
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Align per-token distributions and return KLD metrics + non-gating diagnostics."""
    n_steps = min(len(dense_steps), len(lsa_steps))
    forward_klds: list[float] = []
    symmetric_klds: list[float] = []
    top1_matches: list[bool] = []

    if n_steps > 0:
        for i in range(n_steps):
            p_dist = extract_step_distribution(dense_steps[i])
            q_dist = extract_step_distribution(lsa_steps[i])
            fwd, sym = compute_step_kld(p_dist, q_dist, eps=eps)
            forward_klds.append(fwd)
            symmetric_klds.append(sym)
            top1_matches.append(_argmax_key(p_dist) == _argmax_key(q_dist))

    # First divergence position: check explicit greedy tokens if provided, else top-1 argmax.
    first_div: int | None = None
    if dense_tokens and lsa_tokens:
        n_tok = min(len(dense_tokens), len(lsa_tokens))
        first_div = next(
            (i for i in range(n_tok) if dense_tokens[i] != lsa_tokens[i]),
            None if len(dense_tokens) == len(lsa_tokens) else n_tok,
        )
    elif top1_matches:
        first_div = next((i for i, eq in enumerate(top1_matches) if not eq), None)

    return {
        "forward_klds": forward_klds,
        "symmetric_klds": symmetric_klds,
        "top1_matches": top1_matches,
        "first_divergence_pos": first_div,
    }


# ---------------------------------------------------------------------------
# Statistical Summaries (McNemar, Wilson CI, Paired Bootstrap CI, Quantiles)
# ---------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b, c).

    Overflow-safe for arbitrarily large `n = b + c`.
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = math.ldexp(sum(math.comb(n, i) for i in range(0, k + 1)), -n)
    else:
        log2_n = n * math.log(2.0)
        lgamma_n1 = math.lgamma(n + 1)
        tail = math.fsum(
            math.exp(lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n)
            for i in range(0, k + 1)
        )
    return min(1.0, 2.0 * tail)


def wilson_ci(successes: int, total: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(
    pairs: Sequence[tuple[float, float]],
    *,
    iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Paired bootstrap over `(candidate, baseline)` pairs -> `(mean_delta, lo95, hi95)`."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    deltas_obs = [cand - base for cand, base in pairs]
    obs = math.fsum(deltas_obs) / n
    if n == 1:
        return obs, obs, obs
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(iters):
        total = 0.0
        for _ in range(n):
            total += deltas_obs[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    lo_idx = max(0, min(iters - 1, int(0.025 * iters)))
    hi_idx = max(0, min(iters - 1, int(0.975 * iters)))
    return obs, boot[lo_idx], boot[hi_idx]


def linear_quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile matching `numpy.quantile(..., method='linear')`."""
    if not values:
        raise ValueError("cannot compute quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {q}")
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def _kld_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "n_tokens": 0,
            "mean": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "n_tokens": len(values),
        "mean": math.fsum(values) / len(values),
        "p95": linear_quantile(values, 0.95),
        "p99": linear_quantile(values, 0.99),
        "max": max(values),
    }


# ---------------------------------------------------------------------------
# Verdict Engine (Canonical LSA-QUALITY-32K-REHAB Rules)
# ---------------------------------------------------------------------------


def _same_prefix(values: Sequence[float], first_div: int | None) -> Sequence[float]:
    """Tokens conditioned on an identical generated prefix (`i <= first_div`).

    Free-running arms diverge at `first_div`; every later position compares
    distributions over different prefixes and must not gate.
    """
    return values if first_div is None else values[: first_div + 1]


def evaluate_paired_results(
    results: Sequence[PairedItemResult],
    *,
    cohort_size: int | None = None,
    thresholds: GateThresholds = GateThresholds(),
    interim_50pct: bool = False,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute paired accuracy, KLD, diagnostics, and canonical KEEP/DROP/INCONCLUSIVE verdict."""
    n_total = len(results)
    expected_n = cohort_size if cohort_size is not None else n_total
    valid = [r for r in results if r.dense_valid and r.lsa_valid]
    invalid = [r for r in results if not (r.dense_valid and r.lsa_valid)]
    n_valid = len(valid)
    coverage = (n_valid / expected_n) if expected_n > 0 else 0.0

    # Aggregate accuracy + McNemar
    dense_hits = sum(1 for r in valid if r.dense_correct)
    lsa_hits = sum(1 for r in valid if r.lsa_correct)
    dense_acc = (dense_hits / n_valid) if n_valid > 0 else 0.0
    lsa_acc = (lsa_hits / n_valid) if n_valid > 0 else 0.0

    a_both_ok = sum(1 for r in valid if r.dense_correct and r.lsa_correct)
    b_lsa_only = sum(1 for r in valid if (not r.dense_correct) and r.lsa_correct)
    c_dense_only = sum(1 for r in valid if r.dense_correct and (not r.lsa_correct))
    d_both_bad = sum(1 for r in valid if (not r.dense_correct) and (not r.lsa_correct))
    mcnemar_p = mcnemar_exact(b_lsa_only, c_dense_only)

    acc_pairs = [(1.0 if r.lsa_correct else 0.0, 1.0 if r.dense_correct else 0.0) for r in valid]
    acc_delta, boot_lo, boot_hi = paired_bootstrap_ci(
        acc_pairs, iters=thresholds.bootstrap_iters, seed=thresholds.bootstrap_seed
    )
    acc_delta_pts = 100.0 * acc_delta
    dense_w_lo, dense_w_hi = wilson_ci(dense_hits, n_valid)
    lsa_w_lo, lsa_w_hi = wilson_ci(lsa_hits, n_valid)

    # Aggregate per-token KLD + non-gating diagnostics
    all_fwd: list[float] = []
    all_sym: list[float] = []
    all_top1: list[bool] = []
    raw_fwd: list[float] = []
    raw_sym: list[float] = []
    div_positions: list[int] = []
    greedy_identical_items = 0
    greedy_checked_items = 0

    for r in valid:
        all_fwd.extend(_same_prefix(r.forward_klds, r.first_divergence_pos))
        all_sym.extend(_same_prefix(r.symmetric_klds, r.first_divergence_pos))
        raw_fwd.extend(r.forward_klds)
        raw_sym.extend(r.symmetric_klds)
        all_top1.extend(r.top1_matches)
        if r.first_divergence_pos is not None:
            div_positions.append(r.first_divergence_pos)
            greedy_checked_items += 1
        elif r.dense_tokens or r.top1_matches:
            greedy_checked_items += 1
            greedy_identical_items += 1

    fwd_summary = _kld_summary(all_fwd)
    sym_summary = _kld_summary(all_sym)
    raw_fwd_summary = _kld_summary(raw_fwd)
    raw_sym_summary = _kld_summary(raw_sym)

    top1_agreement_rate = (
        sum(1 for m in all_top1 if m) / len(all_top1) if all_top1 else None
    )
    earliest_div = min(div_positions) if div_positions else None
    greedy_identical_rate = (
        greedy_identical_items / greedy_checked_items if greedy_checked_items > 0 else None
    )

    # Per-task and per-split breakdowns
    by_task: dict[str, dict[str, Any]] = {}
    task_groups: dict[str, list[PairedItemResult]] = defaultdict(list)
    split_groups: dict[str, list[PairedItemResult]] = defaultdict(list)
    for r in valid:
        task_groups[r.task_type].append(r)
        split_groups[r.split].append(r)

    for label, bucket, target in (
        ("by_task_type", task_groups, by_task),
    ):
        for name, grp in sorted(bucket.items()):
            da = sum(1 for x in grp if x.dense_correct) / len(grp)
            la = sum(1 for x in grp if x.lsa_correct) / len(grp)
            gfwd = [v for x in grp for v in _same_prefix(x.forward_klds, x.first_divergence_pos)]
            target[name] = {
                "n": len(grp),
                "dense_acc": da,
                "lsa_acc": la,
                "acc_delta_pts": 100.0 * (la - da),
                "mean_kld": (math.fsum(gfwd) / len(gfwd)) if gfwd else None,
            }

    by_split: dict[str, dict[str, Any]] = {}
    for name, grp in sorted(split_groups.items()):
        da = sum(1 for x in grp if x.dense_correct) / len(grp)
        la = sum(1 for x in grp if x.lsa_correct) / len(grp)
        gfwd = [v for x in grp for v in _same_prefix(x.forward_klds, x.first_divergence_pos)]
        by_split[name] = {
            "n": len(grp),
            "dense_acc": da,
            "lsa_acc": la,
            "acc_delta_pts": 100.0 * (la - da),
            "mean_kld": (math.fsum(gfwd) / len(gfwd)) if gfwd else None,
        }

    # Verdict logic
    inconclusive_reasons: list[str] = []
    if n_valid == 0:
        inconclusive_reasons.append("zero_valid_pairs")
    if invalid:
        inconclusive_reasons.append(f"invalid_pairs={len(invalid)}")
    if n_valid < thresholds.min_pairs:
        inconclusive_reasons.append(f"n_valid({n_valid}) < min_pairs({thresholds.min_pairs})")
    if not interim_50pct and coverage < thresholds.min_coverage:
        inconclusive_reasons.append(
            f"coverage({coverage:.4f}) < min_coverage({thresholds.min_coverage:.4f})"
        )
    if interim_50pct and expected_n > 0 and n_valid < math.ceil(0.5 * expected_n):
        inconclusive_reasons.append(
            f"interim_coverage({n_valid}/{expected_n}) < 50%"
        )

    mean_kld = fwd_summary["mean"]
    p95_kld = fwd_summary["p95"]
    p99_kld = fwd_summary["p99"]
    max_kld = fwd_summary["max"]

    if not interim_50pct and (
        mean_kld is None or not math.isfinite(mean_kld) or p99_kld is None or not math.isfinite(p99_kld)
    ):
        inconclusive_reasons.append("missing_or_nonfinite_kld")

    drop_reasons: list[str] = []
    if inconclusive_reasons:
        verdict = "INCONCLUSIVE"
    elif interim_50pct:
        if acc_delta_pts < thresholds.interim_futility_drop_pts:
            verdict = "DROP-QUALITY"
            drop_reasons.append(
                f"interim_50pct_acc_delta_pts({acc_delta_pts:.3f}) < {thresholds.interim_futility_drop_pts:.3f}"
            )
        else:
            verdict = "CONTINUE"
    else:
        assert mean_kld is not None and p99_kld is not None
        if acc_delta_pts < thresholds.min_acc_delta_pts:
            drop_reasons.append(
                f"acc_delta_pts({acc_delta_pts:.3f}) < {thresholds.min_acc_delta_pts:.3f}"
            )
        if mean_kld > thresholds.max_mean_kld:
            drop_reasons.append(
                f"mean_kld({mean_kld:.6f}) > {thresholds.max_mean_kld:.6f}"
            )
        if thresholds.max_p99_kld is not None and p99_kld > thresholds.max_p99_kld:
            drop_reasons.append(
                f"p99_kld({p99_kld:.6f}) > {thresholds.max_p99_kld:.6f}"
            )
        verdict = "DROP-QUALITY" if drop_reasons else "KEEP-QUALITY"

    return {
        "schema": SCHEMA_VERSION,
        "manifest_sha256": manifest_sha256,
        "verdict": verdict,
        "interim_50pct": interim_50pct,
        "gate_reasons": inconclusive_reasons if inconclusive_reasons else drop_reasons,
        "counts": {
            "cohort_size": expected_n,
            "paired_total": n_total,
            "valid_pairs": n_valid,
            "invalid_pairs": len(invalid),
            "coverage": coverage,
        },
        "accuracy": {
            "dense_acc": dense_acc,
            "lsa_acc": lsa_acc,
            "acc_delta": acc_delta,
            "acc_delta_pts": acc_delta_pts,
            "dense_acc_ci95_wilson": [dense_w_lo, dense_w_hi],
            "lsa_acc_ci95_wilson": [lsa_w_lo, lsa_w_hi],
            "acc_delta_ci95_bootstrap": [boot_lo, boot_hi],
        },
        "mcnemar": {
            "b": b_lsa_only,
            "c": c_dense_only,
            "b_lsa_only": b_lsa_only,
            "c_dense_only": c_dense_only,
            "both_correct": a_both_ok,
            "both_wrong": d_both_bad,
            "discordant_total": b_lsa_only + c_dense_only,
            "p_two_sided": mcnemar_p,
        },
        "kld": {
            "n_tokens": fwd_summary["n_tokens"],
            "mean_kld": mean_kld,
            "p95_kld": p95_kld,
            "p99_kld": p99_kld,
            "max_kld": max_kld,
            "mean_sym_kld": sym_summary["mean"],
            "p95_sym_kld": sym_summary["p95"],
            "p99_sym_kld": sym_summary["p99"],
            "max_sym_kld": sym_summary["max"],
        },
        "diagnostics": {
            "gating": False,
            "top1_agreement_rate": top1_agreement_rate,
            "first_divergence_pos": earliest_div,
            "greedy_identical_rate": greedy_identical_rate,
            "divergent_items": len(div_positions),
            "per_item_first_divergence_pos": {
                r.item_id: r.first_divergence_pos
                for r in valid
                if r.first_divergence_pos is not None
            },
            "free_running_post_divergence_kld": {
                "gating": False,
                "n_same_prefix_tokens": len(all_fwd),
                "n_post_divergence_tokens": len(raw_fwd) - len(all_fwd),
                "raw_all_token_mean_kld": raw_fwd_summary["mean"],
                "raw_all_token_p95_kld": raw_fwd_summary["p95"],
                "raw_all_token_p99_kld": raw_fwd_summary["p99"],
                "raw_all_token_max_kld": raw_fwd_summary["max"],
                "raw_all_token_mean_sym_kld": raw_sym_summary["mean"],
            },
            "note": (
                "Non-gating diagnostics only; greedy token divergence "
                "(e.g. token-56) never causes DROP-QUALITY."
            ),
        },
        "thresholds": {
            "min_acc_delta_pts": thresholds.min_acc_delta_pts,
            "max_mean_kld": thresholds.max_mean_kld,
            "max_p99_kld": thresholds.max_p99_kld,
            "interim_futility_drop_pts": thresholds.interim_futility_drop_pts,
        },
        "by_task_type": by_task,
        "by_split": by_split,
        "invalid_items": [
            {"item_id": r.item_id, "reason": r.invalid_reason} for r in invalid
        ],
    }


# ---------------------------------------------------------------------------
# Replay Loader, HTTP Paired Runner, & Incremental JSONL Checkpointing
# ---------------------------------------------------------------------------


def _pair_from_dict(
    raw: dict[str, Any],
    item_meta: dict[str, CohortItem] | None = None,
) -> PairedItemResult:
    item_id = str(raw.get("item_id") or raw.get("id"))
    meta = item_meta.get(item_id) if item_meta else None
    split = str(raw.get("split") or (meta.split if meta else "dev"))
    task_type = str(raw.get("task_type") or raw.get("group") or (meta.task_type if meta else "unknown"))
    expected = str(raw.get("expected") if raw.get("expected") is not None else (meta.expected if meta else ""))
    seed = int(raw.get("seed", 42))

    # Support nested {"dense": {...}, "lsa": {...}} OR flat fields
    dense_obj = raw.get("dense") or raw.get("baseline") or {}
    lsa_obj = raw.get("lsa") or raw.get("candidate") or {}

    dense_text = str(dense_obj.get("content", dense_obj.get("text", raw.get("dense_text", ""))))
    lsa_text = str(lsa_obj.get("content", lsa_obj.get("text", raw.get("lsa_text", ""))))

    scoring_mode = str(raw.get("scoring_mode") or (meta.scoring_mode if meta else "contains_normalized"))
    citations = tuple(raw.get("expected_citations") or (meta.expected_citations if meta else ()))

    if "dense_correct" in raw:
        d_ok, d_bad = bool(raw["dense_correct"]), raw.get("dense_invalid_reason")
    elif "correct" in dense_obj:
        d_ok, d_bad = bool(dense_obj["correct"]), dense_obj.get("invalid_reason")
    else:
        d_ok, d_bad = score_task_response(
            dense_text, expected, scoring_mode=scoring_mode, expected_citations=citations
        )

    if "lsa_correct" in raw:
        l_ok, l_bad = bool(raw["lsa_correct"]), raw.get("lsa_invalid_reason")
    elif "correct" in lsa_obj:
        l_ok, l_bad = bool(lsa_obj["correct"]), lsa_obj.get("invalid_reason")
    else:
        l_ok, l_bad = score_task_response(
            lsa_text, expected, scoring_mode=scoring_mode, expected_citations=citations
        )

    dense_tokens = tuple(dense_obj.get("tokens") or raw.get("dense_tokens") or ())
    lsa_tokens = tuple(lsa_obj.get("tokens") or raw.get("lsa_tokens") or ())

    dense_steps = (
        dense_obj.get("completion_probabilities")
        or dense_obj.get("logprobs")
        or raw.get("dense_logprobs")
        or ()
    )
    lsa_steps = (
        lsa_obj.get("completion_probabilities")
        or lsa_obj.get("logprobs")
        or raw.get("lsa_logprobs")
        or ()
    )

    kld_invalid: str | None = None
    if "forward_klds" in raw and "symmetric_klds" in raw:
        fwd = tuple(float(x) for x in raw["forward_klds"])
        sym = tuple(float(x) for x in raw["symmetric_klds"])
        top1 = tuple(bool(x) for x in raw.get("top1_matches", ()))
        first_div = raw.get("first_divergence_pos")
        if first_div is None and dense_tokens and lsa_tokens:
            first_div = next(
                (i for i, (a, b) in enumerate(zip(dense_tokens, lsa_tokens)) if a != b),
                None,
            )
    elif dense_steps and lsa_steps:
        try:
            aligned = align_and_score_distributions(
                dense_steps,
                lsa_steps,
                dense_tokens=dense_tokens,
                lsa_tokens=lsa_tokens,
            )
            fwd = tuple(aligned["forward_klds"])
            sym = tuple(aligned["symmetric_klds"])
            top1 = tuple(aligned["top1_matches"])
            first_div = aligned["first_divergence_pos"]
        except ValueError as exc:
            fwd = ()
            sym = ()
            top1 = ()
            first_div = None
            kld_invalid = f"kld_error: {exc}"
    else:
        fwd = ()
        sym = ()
        top1 = ()
        first_div = raw.get("first_divergence_pos")
        if first_div is None and dense_tokens and lsa_tokens:
            first_div = next(
                (i for i, (a, b) in enumerate(zip(dense_tokens, lsa_tokens)) if a != b),
                None,
            )

    invalid_parts = [p for p in (d_bad, l_bad, kld_invalid, raw.get("invalid_reason")) if p]
    dense_valid = bool(raw.get("dense_valid", d_bad is None))
    lsa_valid = bool(raw.get("lsa_valid", l_bad is None)) and (kld_invalid is None)

    return PairedItemResult(
        item_id=item_id,
        split=split,
        task_type=task_type,
        seed=seed,
        expected=expected,
        dense_text=dense_text,
        lsa_text=lsa_text,
        dense_correct=d_ok,
        lsa_correct=l_ok,
        dense_tokens=dense_tokens,
        lsa_tokens=lsa_tokens,
        forward_klds=fwd,
        symmetric_klds=sym,
        top1_matches=top1,
        first_divergence_pos=first_div,
        dense_valid=dense_valid,
        lsa_valid=lsa_valid,
        invalid_reason="; ".join(invalid_parts) if invalid_parts else None,
        dense_latency_ms=raw.get("dense_latency_ms"),
        lsa_latency_ms=raw.get("lsa_latency_ms"),
    )


def load_replay_records(
    replay_path: Path,
    *,
    cohort: CohortBundle | None = None,
) -> list[PairedItemResult]:
    """Load saved paired outputs from JSON or JSONL for offline scoring."""
    text = replay_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty replay file: {replay_path}")
    item_meta = {it.item_id: it for it in cohort.items} if cohort else None

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        if isinstance(parsed, dict):
            rows = parsed.get("pairs") or parsed.get("records") or parsed.get("items")
            if not isinstance(rows, list):
                raise ValueError(f"replay JSON object missing pairs/records/items: {replay_path}")
            return [_pair_from_dict(r, item_meta) for r in rows]
        if isinstance(parsed, list):
            return [_pair_from_dict(r, item_meta) for r in parsed]
        raise ValueError(f"unsupported replay JSON type: {type(parsed).__name__}")

    lines = [row for row in lines if row.get("record_type") != "checkpoint_header"]

    # JSONL: either paired records or per-arm records keyed by (item_id, arm)
    if lines and "arm" in lines[0] and "dense" not in lines[0] and "dense_text" not in lines[0]:
        grouped: dict[str, dict[str, Any]] = defaultdict(dict)
        for row in lines:
            iid = str(row.get("item_id") or row.get("id"))
            arm = str(row["arm"]).lower()
            norm_arm = "dense" if arm in {"dense", "baseline"} else "lsa"
            grouped[iid][norm_arm] = row
            grouped[iid]["item_id"] = iid
            for k in ("split", "task_type", "group", "expected", "seed", "scoring_mode"):
                if k in row and k not in grouped[iid]:
                    grouped[iid][k] = row[k]
        return [_pair_from_dict(v, item_meta) for v in grouped.values()]

    return [_pair_from_dict(r, item_meta) for r in lines]


def _serialize_pair(pair: PairedItemResult) -> dict[str, Any]:
    return {
        "record_type": "paired_result",
        "item_id": pair.item_id,
        "split": pair.split,
        "task_type": pair.task_type,
        "seed": pair.seed,
        "expected": pair.expected,
        "dense_text": pair.dense_text,
        "lsa_text": pair.lsa_text,
        "dense_correct": pair.dense_correct,
        "lsa_correct": pair.lsa_correct,
        "dense_tokens": list(pair.dense_tokens),
        "lsa_tokens": list(pair.lsa_tokens),
        "forward_klds": list(pair.forward_klds),
        "symmetric_klds": list(pair.symmetric_klds),
        "top1_matches": list(pair.top1_matches),
        "first_divergence_pos": pair.first_divergence_pos,
        "dense_valid": pair.dense_valid,
        "lsa_valid": pair.lsa_valid,
        "invalid_reason": pair.invalid_reason,
        "dense_latency_ms": pair.dense_latency_ms,
        "lsa_latency_ms": pair.lsa_latency_ms,
    }


def _load_checkpoint_jsonl(
    checkpoint_path: Path,
    *,
    manifest_sha256: str,
    item_meta: dict[str, CohortItem],
) -> dict[str, PairedItemResult]:
    """Load completed pairs from incremental JSONL checkpoint, verifying manifest identity."""
    completed: dict[str, PairedItemResult] = {}
    if not checkpoint_path.exists():
        return completed
    for lineno, line in enumerate(checkpoint_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("record_type") == "checkpoint_header":
            recorded_sha = rec.get("manifest_sha256")
            if recorded_sha and recorded_sha != manifest_sha256:
                raise ValueError(
                    f"checkpoint manifest SHA-256 mismatch at line {lineno}: "
                    f"{recorded_sha} != {manifest_sha256}"
                )
            continue
        pair = _pair_from_dict(rec, item_meta)
        completed[pair.item_id] = pair
    return completed


def _default_http_post(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/completion"):
        endpoint = f"{endpoint}/completion"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_paired_http(
    cohort: CohortBundle,
    *,
    dense_url: str,
    lsa_url: str,
    seed: int = 42,
    n_probs: int = 20,
    timeout_s: float = 600.0,
    checkpoint_path: Path | None = None,
    max_items: int | None = None,
    http_post: Callable[[str, dict[str, Any], float], dict[str, Any]] = _default_http_post,
) -> list[PairedItemResult]:
    """Run paired Dense-vs-LSA HTTP evaluation with optional incremental JSONL resume."""
    item_meta = {it.item_id: it for it in cohort.items}
    completed: dict[str, PairedItemResult] = {}
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        completed = _load_checkpoint_jsonl(
            checkpoint_path,
            manifest_sha256=cohort.manifest_sha256,
            item_meta=item_meta,
        )
        if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
            header = {
                "record_type": "checkpoint_header",
                "schema": SCHEMA_VERSION,
                "manifest_sha256": cohort.manifest_sha256,
                "seed": seed,
            }
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(header, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    results: list[PairedItemResult] = []
    processed_new = 0
    for item in cohort.items:
        if item.item_id in completed:
            results.append(completed[item.item_id])
            continue
        if max_items is not None and processed_new >= max_items:
            break

        prompt_payload = item.resolve_prompt_payload()
        req_body = {
            "prompt": prompt_payload,
            "n_predict": item.max_output_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": seed,
            "n_probs": n_probs,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": False,
        }

        t0 = time.monotonic()
        dense_resp = http_post(dense_url, req_body, timeout_s)
        dense_ms = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        lsa_resp = http_post(lsa_url, req_body, timeout_s)
        lsa_ms = (time.monotonic() - t1) * 1000.0

        pair = _pair_from_dict(
            {
                "item_id": item.item_id,
                "split": item.split,
                "task_type": item.task_type,
                "seed": seed,
                "expected": item.expected,
                "scoring_mode": item.scoring_mode,
                "expected_citations": list(item.expected_citations),
                "dense": dense_resp,
                "lsa": lsa_resp,
                "dense_latency_ms": round(dense_ms, 3),
                "lsa_latency_ms": round(lsa_ms, 3),
            },
            item_meta=item_meta,
        )
        results.append(pair)
        processed_new += 1

        if checkpoint_path is not None:
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_serialize_pair(pair), sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    return results


def run_synthetic_dry_run(
    cohort: CohortBundle,
    *,
    seed: int = 42,
) -> list[PairedItemResult]:
    """Produce deterministic paired dry-run results (zero inference, full math path)."""
    results: list[PairedItemResult] = []
    for idx, item in enumerate(cohort.items):
        # Simulate identical task accuracy, with a deliberate non-gating greedy
        # divergence at position 56 on item 0 and low mean KLD ~ 0.0019.
        dense_text = item.expected
        lsa_text = item.expected
        n_steps = 64
        dense_steps = []
        lsa_steps = []
        dense_tokens = []
        lsa_tokens = []
        for pos in range(n_steps):
            if idx == 0 and pos == 56:
                # Slight top-2 swap around 50/50 tie -> token-56 flip with ~0.002 KLD
                p_main, p_alt = 0.515, 0.485
                q_main, q_alt = 0.485, 0.515
                dense_tokens.append(100)
                lsa_tokens.append(101)
            else:
                p_main, p_alt = 0.96, 0.04
                q_main, q_alt = 0.955, 0.045
                dense_tokens.append(100)
                lsa_tokens.append(100)
            dense_steps.append(
                {
                    "top_logprobs": [
                        {"id": 100, "token": "A", "logprob": math.log(p_main)},
                        {"id": 101, "token": "B", "logprob": math.log(p_alt)},
                    ]
                }
            )
            lsa_steps.append(
                {
                    "top_logprobs": [
                        {"id": 100, "token": "A", "logprob": math.log(q_main)},
                        {"id": 101, "token": "B", "logprob": math.log(q_alt)},
                    ]
                }
            )
        results.append(
            _pair_from_dict(
                {
                    "item_id": item.item_id,
                    "split": item.split,
                    "task_type": item.task_type,
                    "seed": seed,
                    "expected": item.expected,
                    "scoring_mode": item.scoring_mode,
                    "expected_citations": list(item.expected_citations),
                    "dense": {
                        "content": dense_text,
                        "tokens": dense_tokens,
                        "completion_probabilities": dense_steps,
                    },
                    "lsa": {
                        "content": lsa_text,
                        "tokens": lsa_tokens,
                        "completion_probabilities": lsa_steps,
                    },
                },
                item_meta={it.item_id: it for it in cohort.items},
            )
        )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="LSA-QUALITY-32K-REHAB paired Dense-vs-LSA accuracy & KLD harness."
    )
    ap.add_argument(
        "--cohort-manifest",
        type=Path,
        default=None,
        help="Optional external frozen 32K cohort manifest (JSON or JSONL). Uses built-in 32K cohort when omitted.",
    )
    ap.add_argument(
        "--expected-manifest-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 digest for external cohort manifest.",
    )
    ap.add_argument(
        "--builtin-items-per-task",
        type=int,
        default=4,
        help="Items per task family in built-in cohort (default: 4 -> 16 total).",
    )
    ap.add_argument(
        "--builtin-nominal-tokens",
        type=int,
        default=NOMINAL_CONTEXT_TOKENS,
        help=f"Target context length for built-in cohort (default: {NOMINAL_CONTEXT_TOKENS}).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic paired dry-run without live servers.")
    ap.add_argument("--replay-json", type=Path, default=None, help="Score saved paired JSON/JSONL outputs offline.")
    ap.add_argument("--live-dense-url", type=str, default=None, help="Base URL for Dense baseline llama-server.")
    ap.add_argument("--live-lsa-url", type=str, default=None, help="Base URL for LSA candidate llama-server.")
    ap.add_argument("--checkpoint-jsonl", type=Path, default=None, help="Incremental JSONL checkpoint path for live mode.")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap on new live items per invocation.")
    ap.add_argument("--seed", type=int, default=42, help="Sampling seed for live paired queries.")
    ap.add_argument("--n-probs", type=int, default=20, help="Top-K probabilities to request per token.")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="Per-request HTTP timeout in seconds.")
    ap.add_argument("--interim-50pct", action="store_true", help="Evaluate futility-only 50%% interim checkpoint.")
    ap.add_argument("--allow-partial", action="store_true", help="Allow partial cohort coverage without failing to INCONCLUSIVE.")
    ap.add_argument("--min-acc-delta-pts", type=float, default=DEFAULT_MIN_ACC_DELTA_PTS)
    ap.add_argument("--max-mean-kld", type=float, default=DEFAULT_MAX_MEAN_KLD)
    ap.add_argument("--max-p99-kld", type=float, default=DEFAULT_MAX_P99_KLD)
    ap.add_argument("--interim-futility-drop-pts", type=float, default=DEFAULT_INTERIM_FUTILITY_DROP_PTS)
    ap.add_argument("--output", type=Path, default=None, help="Optional path to write verdict JSON.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    modes_selected = sum(
        [
            bool(args.dry_run),
            args.replay_json is not None,
            bool(args.live_dense_url or args.live_lsa_url),
        ]
    )
    if modes_selected != 1:
        print(
            "ERROR: specify exactly one of --dry-run, --replay-json, or (--live-dense-url + --live-lsa-url)",
            file=sys.stderr,
        )
        return 2

    if (args.live_dense_url is None) != (args.live_lsa_url is None):
        print(
            "ERROR: both --live-dense-url and --live-lsa-url are required for live mode",
            file=sys.stderr,
        )
        return 2

    if args.cohort_manifest is not None:
        cohort = load_cohort_manifest(
            args.cohort_manifest,
            nominal_tokens=args.builtin_nominal_tokens,
            expected_manifest_sha256=args.expected_manifest_sha256,
        )
    else:
        cohort = build_builtin_32k_cohort(
            items_per_task=args.builtin_items_per_task,
            nominal_tokens=args.builtin_nominal_tokens,
        )

    thresholds = GateThresholds(
        min_acc_delta_pts=args.min_acc_delta_pts,
        max_mean_kld=args.max_mean_kld,
        max_p99_kld=args.max_p99_kld,
        interim_futility_drop_pts=args.interim_futility_drop_pts,
        min_coverage=0.0 if args.allow_partial else 1.0,
    )

    if args.dry_run:
        paired = run_synthetic_dry_run(cohort, seed=args.seed)
        cohort_size = len(cohort.items)
    elif args.replay_json is not None:
        paired = load_replay_records(args.replay_json, cohort=cohort)
        cohort_size = len(cohort.items) if args.cohort_manifest is not None else len(paired)
    else:
        paired = run_paired_http(
            cohort,
            dense_url=args.live_dense_url,
            lsa_url=args.live_lsa_url,
            seed=args.seed,
            n_probs=args.n_probs,
            timeout_s=args.timeout_s,
            checkpoint_path=args.checkpoint_jsonl,
            max_items=args.max_items,
        )
        cohort_size = len(cohort.items)

    report = evaluate_paired_results(
        paired,
        cohort_size=cohort_size,
        thresholds=thresholds,
        interim_50pct=args.interim_50pct,
        manifest_sha256=cohort.manifest_sha256,
    )
    report["cohort_source"] = cohort.source
    report["mode"] = (
        "dry-run"
        if args.dry_run
        else ("replay-json" if args.replay_json is not None else "live-http")
    )

    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")

    verdict = report["verdict"]
    if verdict in ("KEEP-QUALITY", "CONTINUE"):
        return 0
    if verdict == "DROP-QUALITY":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
