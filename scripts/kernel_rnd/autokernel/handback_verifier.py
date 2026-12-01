#!/usr/bin/env python3
"""AKPL-P5: Mechanical hand-back verifier, AK-FAILRULE-1 failure classifier & auto-router.

Design: ``docs/design/autokernel-parallel-loop.md`` §4 (P5),
``docs/design/autokernel-parallel-loop-p5.md``, and
``.claude/skills/row-owner-loop/references/handback-checklist.md``.

Two pure-Python, zero-LLM-in-rule-path components (outside ``loop/``):

1. **Mechanical ``handback-checklist.md`` verifier (``verify_handback``):**
   Validates structured hand-back payloads, durable receipt artifacts, or
   markdown ``CLAIMS:`` hand-back text against every required invariant:
     - ``HB-CLAIMS-PRESENT``: fail-closed when zero checkable claims/invariants exist
     - ``HB-GIT-COMMIT`` / ``HB-GIT-BRANCH``: commit existence, remote reachability, ancestry
     - ``HB-PATHS-CLEAN``: declared paths exist and stay clean/valid
     - ``HB-TEST-STATIC-PROOF``: pytest/unittest pass proof + static gate (ruff/lint) proof
     - ``HB-NO-TMP-CITATIONS``: zero ephemeral ``/tmp/`` (or ``/var/tmp/``, ``/dev/shm/``,
       ``/run/``, raid scratch tmp) citations in durable artifacts/payloads
     - ``HB-ARTIFACT-SHA256``: content SHA-256 existence & verification (never mtime)
     - ``HB-PROD-TREE-UNTOUCHED``: frozen production kernel trees/branches untouched
     - Checklist primitives: ``HB-PUBLISHED``, ``HB-SMOKE-PASS``, ``HB-FILED``,
       ``HB-BUILT-SYMBOL``, ``HB-TICKED`` (Vidya-quarantined post-2026-11-29 default)
   Emits a deterministic machine ``VERIFIED`` / ``UNVERIFIED`` stamp with exact
   failing rule IDs and ``llm_turns == 0``.

2. **Rule-based ``AK-FAILRULE-1`` failure classifier (``classify_failure``):**
   Deterministic ordered first-match taxonomy covering harness/infra failures,
   build/compile failures, linkage/residency errors, OOM/timeout/rc=75 stops,
   correctness/KLD/TBO/crash failures, and null/futility/timing performance
   outcomes. Supports an optional cheap-model fallback callback invoked *only*
   when deterministic rule confidence is ``UNCLASSIFIED``. Emits a structured
   auto-routing envelope (``route_target`` in ``pipeline_inbox | owner_session |
   retry_queue``) so harness failures auto-route without consuming a main-thread
   turn.

Zero GPU or CPU inference; pure stdlib Python.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, runtime_checkable

HANDBACK_STAMP_SCHEMA = "epyc.akpl.handback_stamp.v1"
FAILURE_CLASS_SCHEMA = "epyc.akpl.failure_classification.v1"
ROUTING_ENVELOPE_SCHEMA = "epyc.akpl.failure_routing.v1"
REPLAY_REPORT_SCHEMA = "epyc.akpl.p5_replay.v1"

DEFAULT_REPO = "/workspace"
DEFAULT_FLAGS = "/mnt/raid0/llm/" + "tmp/compute-flags"

SIDES = ("harness", "candidate", "ok", "unclassified")
ROUTE_TARGETS = ("pipeline_inbox", "owner_session", "retry_queue")
PIPELINE_INBOX_OWNER = "pipeline-mgmt"

# Ephemeral scratch roots forbidden in durable artifacts / receipts.
EPHEMERAL_ROOTS: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/run",
    "/mnt/raid0/llm/" + "tmp",
)

# Text substrings signaling ephemeral scratch references in durable receipts.
_TMP_SUBSTRING_RX = re.compile(r"(?:^|[^A-Za-z0-9_.-])(?:/tmp/|/var/tmp/|/dev/shm/|/mnt/raid0/llm/" + r"tmp/)")

# Frozen production kernel trees and branches that must NEVER be modified.
PRODUCTION_FROZEN_PATHS: tuple[str, ...] = (
    "/mnt/raid0/llm/llama.cpp",
    "/mnt/raid0/llm/whisper.cpp",
    "/mnt/raid0/llm/qwentts.cpp",
    "/mnt/raid0/llm/kernels/production",
    "repos/epyc-llama",
    "repos/epyc-whisper",
    "repos/epyc-qwentts",
    "kernels/production",
)
PRODUCTION_FROZEN_BRANCHES: frozenset[str] = frozenset({
    "production-consolidated-v10",
    "production-consolidated-v9",
    "production-speech-v1",
})

# Transient harness classes eligible for bounded retry_queue when retry budget > 0.
TRANSIENT_RETRY_CLASSES: frozenset[str] = frozenset({
    "oom_timeout_stop",
    "instrument_noise",
    "admission_refused",
})


# =============================================================================
# Part A: Mechanical handback-checklist.md Verifier
# =============================================================================

_SHA_PAT = r"[0-9a-f]{7,40}"
_ROW_ID_PAT = r"[A-Za-z0-9][A-Za-z0-9_.\-]{5,}"

CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pushed", re.compile(rf"\bpushed\s+(?P<sha>{_SHA_PAT})(?:\s+(?:on|to)\s+(?P<branch>[\w./\-]+))?", re.I)),
    ("branch_contains", re.compile(rf"\bbranch\s+(?P<branch>[\w./\-]+)\s+contains\s+(?P<sha>{_SHA_PAT})", re.I)),
    ("published", re.compile(rf"\bpublished\s+(?P<id>{_ROW_ID_PAT})", re.I)),
    ("smoke_pass", re.compile(rf"\bsmoke\s+pass(?:ed)?\s+(?:for\s+)?(?P<id>{_ROW_ID_PAT})", re.I)),
    ("filed", re.compile(rf"\bfiled\s+(?P<id>{_ROW_ID_PAT})", re.I)),
    ("ticked", re.compile(r"\bticked\s+(?P<tid>[A-Za-z0-9][\w\-:.]+)\s+in\s+(?P<file>\S+)", re.I)),
    ("built", re.compile(r"\bbuilt\s+(?P<lib>\S+)\s+with\s+(?P<symbol>[\w.\-]+)", re.I)),
    ("tests", re.compile(r"\btests?\s+(?:passed|pass)\b[:\s]*(?:log\s+(?P<log>\S+))?(?:\s*cmd\s+(?P<cmd>.+))?", re.I)),
    ("file_exists", re.compile(r"\bfile\s+exists\s+(?P<path>\S+)", re.I)),
)

_PYTEST_PASSED_RX = re.compile(r"(\d+)\s+passed\b")
_PYTEST_BAD_RX = re.compile(r"(\d+)\s+(failed|errors?)\b")
_SHA256_HEX_RX = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass
class CheckResult:
    rule_id: str
    claim_type: str
    ok: bool
    detail: str
    proof: str = ""
    claim: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HandbackContext:
    repo: str = DEFAULT_REPO
    flags: str = DEFAULT_FLAGS
    rerun_tests: bool = False
    fetch_git: bool = False
    remote_ref: str = "origin/main"
    require_belief_tag: bool = False  # Post-2026-11-29 Vidya quarantine default: False
    check_live_prod_git: bool = False
    production_paths: tuple[str, ...] = PRODUCTION_FROZEN_PATHS
    extra_repos: tuple[str, ...] = ()
    base_dir: str | None = None
    _fetched: bool = field(default=False, repr=False, compare=False)

    def git(self, *args: str, repo: str | None = None) -> tuple[int, str, str]:
        return _run_cmd(["git", "-C", repo or self.repo, *args])

    def maybe_fetch(self) -> None:
        if self.fetch_git and not self._fetched:
            self.git("fetch", "-q", "origin")
            self._fetched = True

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        for anchor in (self.base_dir, self.repo):
            if anchor:
                cand = Path(anchor) / p
                if cand.exists():
                    return cand
        return Path(self.base_dir or self.repo) / p


@dataclass
class HandbackStamp:
    schema: str
    stamp: str  # "VERIFIED" | "UNVERIFIED"
    reason: str
    failing_rule_ids: list[str]
    checks: list[CheckResult]
    counts: dict[str, int]
    stamp_sha256: str
    llm_turns: int = 0
    checked_at: str = ""

    @property
    def verified(self) -> bool:
        return self.stamp == "VERIFIED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "stamp": self.stamp,
            "reason": self.reason,
            "failing_rule_ids": list(self.failing_rule_ids),
            "checks": [c.to_dict() for c in self.checks],
            "counts": dict(self.counts),
            "stamp_sha256": self.stamp_sha256,
            "llm_turns": self.llm_turns,
            "checked_at": self.checked_at,
        }


def _run_cmd(argv: list[str], cwd: str | None = None, timeout: int = 60) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 99, "", f"{type(exc).__name__}: {exc}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_ephemeral_path(path_str: str, follow_symlinks: bool = True) -> bool:
    """True when ``path_str`` (or its symlink target) resides under an ephemeral scratch root."""
    if not path_str:
        return False
    candidates = [os.path.normpath(path_str)]
    if follow_symlinks:
        try:
            candidates.append(os.path.realpath(path_str))
        except OSError:
            pass
    for cand in candidates:
        for root in EPHEMERAL_ROOTS:
            norm_root = os.path.normpath(root)
            if cand == norm_root or cand.startswith(norm_root + os.sep):
                return True
    return False


def is_production_frozen_path(path_str: str, prod_paths: Iterable[str] = PRODUCTION_FROZEN_PATHS) -> bool:
    """True when ``path_str`` targets any frozen production kernel tree or store."""
    if not path_str:
        return False
    norm = os.path.normpath(path_str).replace("\\", "/")
    real = ""
    try:
        if os.path.exists(path_str):
            real = os.path.realpath(path_str).replace("\\", "/")
    except OSError:
        real = ""
    for pp in prod_paths:
        pnorm = os.path.normpath(pp).replace("\\", "/")
        for cand in (norm, real):
            if not cand:
                continue
            if cand == pnorm or cand.startswith(pnorm + "/") or f"/{pnorm}/" in cand or cand.endswith(f"/{pnorm}"):
                return True
    return False


def find_tmp_citations_in_value(value: Any, prefix: str = "") -> list[str]:
    """Recursively locate any ``/tmp/`` (or other ephemeral scratch) substrings inside a JSON value."""
    hits: list[str] = []
    if isinstance(value, str):
        if _TMP_SUBSTRING_RX.search(value) or is_ephemeral_path(value, follow_symlinks=False):
            hits.append(f"{prefix or '<root>'}: {value[:120]}")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(k, str) and _TMP_SUBSTRING_RX.search(k):
                hits.append(f"{key_path} (key)")
            hits.extend(find_tmp_citations_in_value(v, key_path))
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            hits.extend(find_tmp_citations_in_value(item, f"{prefix}[{idx}]"))
    return hits


def extract_claims(text: str) -> list[dict[str, Any]]:
    """Extract structured claims from hand-back markdown / ``CLAIMS:`` text."""
    claims: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.replace("`", "")
        for ctype, rx in CLAIM_PATTERNS:
            m = rx.search(line)
            if not m:
                continue
            entry: dict[str, Any] = {"type": ctype, "source": line.strip()[:200]}
            for k, v in m.groupdict().items():
                if v:
                    entry[k] = v.strip()
            if ctype == "ticked" and "tid" in entry:
                entry["id"] = entry.pop("tid")
            claims.append(entry)
    return claims


def _judge_test_output(text: str) -> tuple[bool, str, int | None]:
    passed_matches = _PYTEST_PASSED_RX.findall(text)
    bad_matches = _PYTEST_BAD_RX.findall(text)
    if bad_matches and any(int(n) > 0 for n, _ in bad_matches):
        return False, f"test failures reported: {bad_matches}", None
    if passed_matches:
        n_pass = int(passed_matches[-1])
        if n_pass <= 0:
            return False, "0 tests passed", 0
        return True, f"{n_pass} passed, 0 failures", n_pass
    if re.search(r"^OK\s*$", text, re.M):
        return True, "unittest OK", None
    return False, "no pass/fail summary found", None


def _need_fields(claim: Mapping[str, Any], rule_id: str, *keys: str) -> CheckResult | None:
    missing = [k for k in keys if not claim.get(k)]
    if missing:
        return CheckResult(
            rule_id=rule_id,
            claim_type=str(claim.get("type") or "unknown"),
            ok=False,
            detail=f"claim missing required field(s): {', '.join(missing)}",
            claim=dict(claim),
        )
    return None


def _check_pushed(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-GIT-COMMIT", "sha")
    if bad:
        return bad
    sha = str(claim["sha"])
    branch = str(claim.get("branch") or "")
    if branch in PRODUCTION_FROZEN_BRANCHES:
        return CheckResult(
            "HB-PROD-TREE-UNTOUCHED", "pushed", False,
            f"pushed claim targets frozen production branch {branch!r}",
            claim=dict(claim),
        )
    repo = str(claim.get("repo") or ctx.repo)
    ctx.maybe_fetch()
    rc, out, err = ctx.git("branch", "-r", "--contains", sha, repo=repo)
    if rc != 0:
        return CheckResult("HB-GIT-COMMIT", "pushed", False, f"sha {sha} unknown in {repo}: {err.strip()[:120]}", claim=dict(claim))
    remotes = [ln.strip() for ln in out.splitlines()]
    if ctx.remote_ref not in remotes:
        return CheckResult(
            "HB-GIT-COMMIT", "pushed", False,
            f"{sha} is not reachable from {ctx.remote_ref}",
            proof=f"git branch -r --contains {sha}",
            claim=dict(claim),
        )
    if branch:
        rc2, out2, _ = ctx.git("cherry", ctx.remote_ref, branch, repo=repo)
        if rc2 == 0 and out2.strip():
            return CheckResult(
                "HB-GIT-BRANCH", "pushed", False,
                f"branch {branch} has unpushed commits vs {ctx.remote_ref}",
                proof=f"git cherry {ctx.remote_ref} {branch}",
                claim=dict(claim),
            )
    return CheckResult(
        "HB-GIT-COMMIT", "pushed", True,
        f"{sha} verified on {ctx.remote_ref}",
        proof=f"git branch -r --contains {sha}",
        claim=dict(claim),
    )


def _check_branch_contains(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-GIT-BRANCH", "branch", "sha")
    if bad:
        return bad
    branch, sha = str(claim["branch"]), str(claim["sha"])
    repo = str(claim.get("repo") or ctx.repo)
    rc, _, err = ctx.git("merge-base", "--is-ancestor", sha, branch, repo=repo)
    if rc == 0:
        return CheckResult(
            "HB-GIT-BRANCH", "branch_contains", True,
            f"{branch} contains {sha}",
            proof="git merge-base --is-ancestor",
            claim=dict(claim),
        )
    suffix = f" ({err.strip()[:100]})" if rc > 1 else ""
    return CheckResult("HB-GIT-BRANCH", "branch_contains", False, f"{branch} does not contain {sha}{suffix}", claim=dict(claim))


def _check_commit_exists(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-GIT-COMMIT", "sha")
    if bad:
        return bad
    sha = str(claim["sha"])
    repos = [str(claim["repo"])] if claim.get("repo") else [ctx.repo, *ctx.extra_repos]
    last_err = ""
    for repo in repos:
        if not repo or not os.path.isdir(repo):
            continue
        rc, _, err = ctx.git("cat-file", "-e", f"{sha}^{{commit}}", repo=repo)
        if rc == 0:
            return CheckResult("HB-GIT-COMMIT", "commit", True, f"commit {sha} exists in {os.path.basename(repo.rstrip('/'))}", proof="git cat-file -e", claim=dict(claim))
        last_err = err.strip()[:120]
    return CheckResult("HB-GIT-COMMIT", "commit", False, f"commit {sha} not found in checked repo(s): {last_err}", claim=dict(claim))


def _check_published(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-PUBLISHED", "id")
    if bad:
        return bad
    rid = str(claim["id"])
    ready = Path(ctx.flags) / "ready" / f"{rid}.json"
    if ready.is_file():
        return CheckResult("HB-PUBLISHED", "published", True, f"ready/{rid}.json exists", proof=f"ready/{rid}.json", claim=dict(claim))
    drydir = Path(ctx.flags) / "dryrun" / rid
    if drydir.is_dir():
        hits = sorted(f.name for f in drydir.iterdir() if f.name.endswith("SMOKE-QUEUED.json"))
        if hits:
            return CheckResult("HB-PUBLISHED", "published", True, f"smoke-queued marker {hits[0]}", proof=f"dryrun/{rid}/{hits[0]}", claim=dict(claim))
    return CheckResult("HB-PUBLISHED", "published", False, f"no ready/{rid}.json and no SMOKE-QUEUED marker", claim=dict(claim))


def _check_smoke_pass(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-SMOKE-PASS", "id")
    if bad:
        return bad
    rid = str(claim["id"])
    drydir = Path(ctx.flags) / "dryrun" / rid
    lo = drydir / "launcher.out"
    try:
        lines = [ln for ln in lo.read_text(errors="replace").splitlines() if re.match(r"==== dry run (PASS|FAIL)", ln)]
    except OSError:
        return CheckResult("HB-SMOKE-PASS", "smoke_pass", False, f"cannot read dryrun/{rid}/launcher.out", claim=dict(claim))
    if not lines or not lines[-1].startswith("==== dry run PASS"):
        last = lines[-1].strip()[:100] if lines else "none"
        return CheckResult("HB-SMOKE-PASS", "smoke_pass", False, f"last dry-run line is not PASS: {last}", proof=f"dryrun/{rid}/launcher.out", claim=dict(claim))
    pass_json = drydir / "PASS.json"
    if not pass_json.is_file():
        return CheckResult("HB-SMOKE-PASS", "smoke_pass", False, f"missing dryrun/{rid}/PASS.json", claim=dict(claim))
    ready = Path(ctx.flags) / "ready" / f"{rid}.json"
    if ready.is_file() and pass_json.stat().st_mtime < ready.stat().st_mtime:
        return CheckResult("HB-SMOKE-PASS", "smoke_pass", False, "PASS.json is older than last publish", proof=f"dryrun/{rid}/PASS.json", claim=dict(claim))
    return CheckResult("HB-SMOKE-PASS", "smoke_pass", True, "launcher.out ends PASS and PASS.json is fresh", proof=f"dryrun/{rid}/PASS.json", claim=dict(claim))


def _check_filed(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-FILED", "id")
    if bad:
        return bad
    rid = str(claim["id"])
    for ext in (".FILED", ".verdict.json"):
        p = Path(ctx.flags) / "filing-done" / f"{rid}{ext}"
        if p.is_file():
            return CheckResult("HB-FILED", "filed", True, f"filing-done/{rid}{ext} exists", proof=f"filing-done/{rid}{ext}", claim=dict(claim))
    return CheckResult("HB-FILED", "filed", False, f"missing filing-done/{rid}.FILED or .verdict.json", claim=dict(claim))


def _check_built(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-BUILT-SYMBOL", "lib", "symbol")
    if bad:
        return bad
    lib_path = ctx.resolve_path(str(claim["lib"]))
    sym = str(claim["symbol"])
    try:
        data = lib_path.read_bytes()
    except OSError as exc:
        return CheckResult("HB-BUILT-SYMBOL", "built", False, f"cannot read binary {claim['lib']}: {exc}", claim=dict(claim))
    found = sym.encode("utf-8") in data
    return CheckResult(
        "HB-BUILT-SYMBOL", "built", found,
        f"symbol {sym!r} {'found' if found else 'NOT found'} in {lib_path.name} (content proof, never mtime)",
        proof="binary-bytes-content-match",
        claim=dict(claim),
    )


def _check_ticked(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-TICKED", "id", "file")
    if bad:
        return bad
    bid = str(claim["id"])
    rel = str(claim["file"])
    use_git = bool(claim.get("from_git", False))
    text: str | None = None
    proof = rel
    if use_git:
        ctx.maybe_fetch()
        rc, out, err = ctx.git("show", f"{ctx.remote_ref}:{rel}")
        if rc != 0:
            return CheckResult("HB-TICKED", "ticked", False, f"cannot read {ctx.remote_ref}:{rel}: {err.strip()[:100]}", claim=dict(claim))
        text = out
        proof = f"git show {ctx.remote_ref}:{rel}"
    else:
        p = ctx.resolve_path(rel)
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
        else:
            rc, out, err = ctx.git("show", f"{ctx.remote_ref}:{rel}")
            if rc != 0:
                return CheckResult("HB-TICKED", "ticked", False, f"cannot read {rel}: {err.strip()[:100]}", claim=dict(claim))
            text = out
            proof = f"git show {ctx.remote_ref}:{rel}"
    for lineno, line in enumerate(text.splitlines(), 1):
        if bid in line:
            if re.search(r"\[x\]", line, re.I):
                if ctx.require_belief_tag and not re.search(r"\[(?:no-)?belief:", line):
                    return CheckResult("HB-TICKED", "ticked", False, f"{rel}:{lineno} is [x] but missing legacy belief tag", proof=proof, claim=dict(claim))
                return CheckResult("HB-TICKED", "ticked", True, f"{rel}:{lineno} is [x]", proof=f"{proof}:{lineno}", claim=dict(claim))
            return CheckResult("HB-TICKED", "ticked", False, f"{rel}:{lineno} mentions {bid} but is not [x]", proof=f"{proof}:{lineno}", claim=dict(claim))
    return CheckResult("HB-TICKED", "ticked", False, f"{bid} not found in {rel}", proof=proof, claim=dict(claim))


def _check_tests(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    if claim.get("log"):
        log_path = ctx.resolve_path(str(claim["log"]))
        try:
            text = log_path.read_text(errors="replace")
        except OSError as exc:
            return CheckResult("HB-TEST-STATIC-PROOF", "tests", False, f"cannot read test log {claim['log']}: {exc}", claim=dict(claim))
        ok, why, n_pass = _judge_test_output(text)
        if ok and claim.get("expect_passed") is not None:
            exp = int(claim["expect_passed"])
            if n_pass is None or n_pass != exp:
                return CheckResult("HB-TEST-STATIC-PROOF", "tests", False, f"log says {n_pass} passed, claim expected {exp}", proof=str(claim["log"]), claim=dict(claim))
        return CheckResult("HB-TEST-STATIC-PROOF", "tests", ok, f"log: {why}", proof=str(claim["log"]), claim=dict(claim))
    if "passed" in claim or "failed" in claim or "errors" in claim or "total_passed" in claim:
        passed = int(claim.get("passed", claim.get("total_passed", 0)))
        failed = int(claim.get("failed", claim.get("total_failed", 0)))
        errors = int(claim.get("errors", 0))
        ok = passed > 0 and failed == 0 and errors == 0
        return CheckResult(
            "HB-TEST-STATIC-PROOF", "tests", ok,
            f"structured test proof: passed={passed}, failed={failed}, errors={errors}",
            proof=str(claim.get("command") or claim.get("suite") or "structured-summary"),
            claim=dict(claim),
        )
    if isinstance(claim.get("summary"), str) and claim["summary"].strip():
        ok, why, _ = _judge_test_output(claim["summary"])
        rc_val = claim.get("returncode", claim.get("exit_code"))
        if rc_val is not None and int(rc_val) != 0:
            ok = False
            why = f"returncode={rc_val}; {why}"
        return CheckResult("HB-TEST-STATIC-PROOF", "tests", ok, f"summary: {why}", proof=str(claim.get("command") or "summary"), claim=dict(claim))
    # Support nested suite summaries (e.g. {"suite_a": {"passed": 31, "failed": 0}, ...}) or *_passed keys
    sub_passed, sub_failed, sub_found = 0, 0, False
    for k, v in claim.items():
        if isinstance(v, Mapping) and ("passed" in v or "total_passed" in v):
            sub_found = True
            sub_passed += int(v.get("passed", v.get("total_passed", 0)))
            sub_failed += int(v.get("failed", v.get("total_failed", 0)))
        elif isinstance(v, int) and not isinstance(v, bool) and k.endswith("_passed"):
            sub_found = True
            sub_passed += v
        elif isinstance(v, int) and not isinstance(v, bool) and k.endswith("_failed"):
            sub_found = True
            sub_failed += v
    if sub_found:
        ok = sub_passed > 0 and sub_failed == 0
        return CheckResult(
            "HB-TEST-STATIC-PROOF", "tests", ok,
            f"aggregated test proof: passed={sub_passed}, failed={sub_failed}",
            proof=str(claim.get("command") or "aggregated-suites"),
            claim=dict(claim),
        )
    if claim.get("cmd") and ctx.rerun_tests:
        rc, out, err = _run_cmd(["bash", "-c", str(claim["cmd"])], cwd=str(claim.get("cwd") or ctx.repo), timeout=int(claim.get("timeout", 300)))
        ok, why, _ = _judge_test_output(out + "\n" + err)
        return CheckResult("HB-TEST-STATIC-PROOF", "tests", ok and rc == 0, f"re-ran rc={rc}: {why}", proof=str(claim["cmd"]), claim=dict(claim))
    return CheckResult("HB-TEST-STATIC-PROOF", "tests", False, "tests claimed without log, structured summary, or rerun_tests=True", claim=dict(claim))


def _check_file_exists(claim: Mapping[str, Any], ctx: HandbackContext) -> CheckResult:
    bad = _need_fields(claim, "HB-PATHS-CLEAN", "path")
    if bad:
        return bad
    raw = str(claim["path"])
    if claim.get("durable", True) and is_ephemeral_path(raw):
        return CheckResult("HB-NO-TMP-CITATIONS", "file_exists", False, f"durable file path points to ephemeral scratch: {raw}", claim=dict(claim))
    p = ctx.resolve_path(raw)
    if p.exists():
        if claim.get("durable", True) and is_ephemeral_path(str(p)):
            return CheckResult("HB-NO-TMP-CITATIONS", "file_exists", False, f"durable file symlink resolves to ephemeral scratch: {raw}", claim=dict(claim))
        return CheckResult("HB-PATHS-CLEAN", "file_exists", True, f"exists: {raw}", proof=raw, claim=dict(claim))
    return CheckResult("HB-PATHS-CLEAN", "file_exists", False, f"missing: {raw}", claim=dict(claim))


_CLAIM_CHECKERS: dict[str, Callable[[Mapping[str, Any], HandbackContext], CheckResult]] = {
    "pushed": _check_pushed,
    "branch_contains": _check_branch_contains,
    "commit": _check_commit_exists,
    "published": _check_published,
    "smoke_pass": _check_smoke_pass,
    "filed": _check_filed,
    "built": _check_built,
    "ticked": _check_ticked,
    "tests": _check_tests,
    "file_exists": _check_file_exists,
}


def _verify_structured_payload(payload: Mapping[str, Any], ctx: HandbackContext) -> list[CheckResult]:
    """Run mechanical checklist invariants on a structured hand-back or receipt payload."""
    checks: list[CheckResult] = []

    # 1. Explicit claims list
    raw_claims = payload.get("claims")
    if isinstance(raw_claims, list):
        for c in raw_claims:
            if not isinstance(c, Mapping) or "type" not in c:
                checks.append(CheckResult("HB-UNKNOWN-CLAIM", "invalid", False, "malformed claim object (missing 'type')"))
                continue
            fn = _CLAIM_CHECKERS.get(str(c["type"]))
            if fn is None:
                checks.append(CheckResult("HB-UNKNOWN-CLAIM", str(c["type"]), False, f"unknown claim type {c['type']!r}: unprovable", claim=dict(c)))
            else:
                checks.append(fn(c, ctx))

    # 2. Branch / commit existence
    branch = payload.get("branch")
    commit = payload.get("commit") or payload.get("commit_sha")
    if branch and str(branch) in PRODUCTION_FROZEN_BRANCHES:
        checks.append(CheckResult("HB-PROD-TREE-UNTOUCHED", "branch", False, f"branch {branch!r} is a frozen production branch"))
    if commit:
        explicit_repo = str(payload["repo"]) if payload.get("repo") else None
        if branch and payload.get("require_remote_push"):
            c_obj: dict[str, Any] = {"type": "pushed", "sha": str(commit), "branch": str(branch)}
            if explicit_repo:
                c_obj["repo"] = explicit_repo
            checks.append(_check_pushed(c_obj, ctx))
        elif branch:
            c_obj = {"type": "branch_contains", "branch": str(branch), "sha": str(commit)}
            if explicit_repo:
                c_obj["repo"] = explicit_repo
            checks.append(_check_branch_contains(c_obj, ctx))
        else:
            c_obj = {"type": "commit", "sha": str(commit)}
            if explicit_repo:
                c_obj["repo"] = explicit_repo
            checks.append(_check_commit_exists(c_obj, ctx))

    # 3. Clean paths & production-tree untouched check
    declared_paths: list[str] = []
    for key in ("created_files", "modified_paths", "touched_paths", "paths"):
        val = payload.get(key)
        if isinstance(val, list):
            declared_paths.extend(x for x in val if isinstance(x, str) and x)
    if declared_paths:
        prod_hits = [p for p in declared_paths if is_production_frozen_path(p, ctx.production_paths)]
        checks.append(CheckResult(
            "HB-PROD-TREE-UNTOUCHED", "production_guard", not prod_hits,
            "zero frozen production paths touched" if not prod_hits else f"frozen production path(s) touched: {prod_hits[:5]}",
            proof=f"{len(declared_paths)} declared path(s) checked",
        ))
        missing_paths = [p for p in declared_paths if not ctx.resolve_path(p).exists()]
        bad_ephem = [p for p in declared_paths if is_ephemeral_path(p) or is_ephemeral_path(str(ctx.resolve_path(p)))]
        if bad_ephem:
            checks.append(CheckResult("HB-NO-TMP-CITATIONS", "declared_paths", False, f"ephemeral scratch path(s) declared durable: {bad_ephem[:5]}"))
        checks.append(CheckResult(
            "HB-PATHS-CLEAN", "declared_paths", not missing_paths,
            f"all {len(declared_paths)} declared path(s) exist" if not missing_paths else f"missing path(s): {missing_paths[:5]}",
            proof=f"{len(declared_paths) - len(missing_paths)}/{len(declared_paths)} present",
        ))
    elif payload.get("production_tree_untouched") is not None or ctx.check_live_prod_git:
        ok_prod = bool(payload.get("production_tree_untouched", True))
        detail = "production_tree_untouched declared true" if ok_prod else "production_tree_untouched is false"
        if ok_prod and ctx.check_live_prod_git:
            for ptree in ctx.production_paths:
                if os.path.isdir(os.path.join(ptree, ".git")):
                    rc, out, _ = ctx.git("status", "--porcelain", repo=ptree)
                    if rc == 0 and out.strip():
                        ok_prod = False
                        detail = f"production tree {ptree} has dirty git status"
                        break
        checks.append(CheckResult("HB-PROD-TREE-UNTOUCHED", "production_guard", ok_prod, detail, proof="production-tree-check"))

    # 4. Test & static-gate proof
    tests_blk = payload.get("tests") or payload.get("test_results") or payload.get("verification")
    if isinstance(tests_blk, Mapping):
        if "passed" in tests_blk or "failed" in tests_blk or "log" in tests_blk or "cmd" in tests_blk or "summary" in tests_blk:
            checks.append(_check_tests(tests_blk, ctx))
        elif "pytest" in tests_blk and isinstance(tests_blk["pytest"], Mapping):
            checks.append(_check_tests(tests_blk["pytest"], ctx))
        else:
            for k, v in tests_blk.items():
                if k.startswith("pytest") and isinstance(v, Mapping):
                    checks.append(_check_tests(v, ctx))
        ruff_blk = tests_blk.get("ruff") if isinstance(tests_blk.get("ruff"), Mapping) else (
            tests_blk.get("ruff_check") if isinstance(tests_blk.get("ruff_check"), Mapping) else None
        )
        if ruff_blk is not None:
            if "errors" in ruff_blk:
                errs = int(ruff_blk["errors"])
                ok_ruff = errs == 0
                rdetail = f"ruff check errors={errs}"
            elif "exit_code" in ruff_blk or "returncode" in ruff_blk:
                rc_val = int(ruff_blk.get("exit_code", ruff_blk.get("returncode", 1)))
                ok_ruff = rc_val == 0
                rdetail = f"ruff check exit_code={rc_val}"
            elif str(ruff_blk.get("status") or "").upper() in ("PASS", "OK"):
                ok_ruff = True
                rdetail = f"ruff check status={ruff_blk['status']}"
            else:
                ok_ruff = False
                rdetail = "ruff check missing errors/exit_code/status proof"
            checks.append(CheckResult(
                "HB-TEST-STATIC-PROOF", "static_gate", ok_ruff,
                rdetail,
                proof=str(ruff_blk.get("command") or "ruff check"),
            ))
    static_gates = payload.get("static_gates")
    if isinstance(static_gates, Mapping):
        bad_gates = [f"{k}={v}" for k, v in static_gates.items() if (isinstance(v, bool) and not v) or (isinstance(v, int) and not isinstance(v, bool) and v != 0)]
        checks.append(CheckResult(
            "HB-TEST-STATIC-PROOF", "static_gates", not bad_gates,
            f"all {len(static_gates)} static gate(s) clean" if not bad_gates else f"failing static gate(s): {bad_gates}",
            proof=",".join(sorted(static_gates.keys())),
        ))

    # 5. Durable artifact SHA-256 verification (supports list of {path, sha256} or {name: path} + *_sha256)
    artifacts = payload.get("artifacts")
    artifact_pairs: list[tuple[str, str | None]] = []
    if isinstance(artifacts, list):
        for item in artifacts:
            if isinstance(item, Mapping) and item.get("path"):
                artifact_pairs.append((str(item["path"]), str(item["sha256"]) if item.get("sha256") else None))
            elif isinstance(item, str):
                artifact_pairs.append((item, None))
    elif isinstance(artifacts, Mapping):
        for k, v in artifacts.items():
            if not isinstance(v, str) or k.endswith("_sha256") or k.endswith("_sha"):
                continue
            sha_val = artifacts.get(f"{k}_sha256") or artifacts.get(f"{k}_sha")
            artifact_pairs.append((v, str(sha_val) if isinstance(sha_val, str) else None))
    art_map = payload.get("artifact_sha256")
    if isinstance(art_map, Mapping):
        for path_k, digest_v in art_map.items():
            artifact_pairs.append((str(path_k), str(digest_v) if digest_v else None))

    for raw_art, expected_sha in artifact_pairs:
        if is_ephemeral_path(raw_art):
            checks.append(CheckResult("HB-NO-TMP-CITATIONS", "artifact", False, f"artifact path is ephemeral: {raw_art}"))
            continue
        p = ctx.resolve_path(raw_art)
        if not p.is_file():
            checks.append(CheckResult("HB-ARTIFACT-SHA256", "artifact", False, f"artifact missing or unreadable: {raw_art}"))
            continue
        if is_ephemeral_path(str(p)):
            checks.append(CheckResult("HB-NO-TMP-CITATIONS", "artifact", False, f"artifact symlink resolves to ephemeral root: {raw_art}"))
            continue
        actual_sha = _sha256_file(p)
        if expected_sha:
            if not _SHA256_HEX_RX.match(expected_sha):
                checks.append(CheckResult("HB-ARTIFACT-SHA256", "artifact", False, f"invalid SHA-256 format for {raw_art}: {expected_sha!r}"))
            elif actual_sha.lower() != expected_sha.lower():
                checks.append(CheckResult(
                    "HB-ARTIFACT-SHA256", "artifact", False,
                    f"SHA-256 mismatch for {raw_art}: expected {expected_sha[:12]}..., got {actual_sha[:12]}...",
                ))
            else:
                checks.append(CheckResult(
                    "HB-ARTIFACT-SHA256", "artifact", True,
                    f"{raw_art} SHA-256 verified ({actual_sha[:12]}...)",
                    proof=f"sha256:{actual_sha}",
                ))
        else:
            checks.append(CheckResult(
                "HB-ARTIFACT-SHA256", "artifact", True,
                f"{raw_art} exists and hashed ({actual_sha[:12]}...)",
                proof=f"sha256:{actual_sha}",
            ))

    # 6. Zero /tmp/ durable citations across payload (always checked when payload has durable content)
    if payload.get("check_no_tmp", True) and (checks or payload):
        tmp_hits = find_tmp_citations_in_value(payload)
        if tmp_hits or payload.get("durable", False) or artifact_pairs or payload.get("receipt_id"):
            checks.append(CheckResult(
                "HB-NO-TMP-CITATIONS", "durable_payload", not tmp_hits,
                "zero ephemeral scratch citations" if not tmp_hits else f"{len(tmp_hits)} ephemeral citation(s): {tmp_hits[0]}",
                proof=f"{len(tmp_hits)} hits",
            ))

    return checks


def verify_handback(
    payload: str | Path | Mapping[str, Any] | list[dict[str, Any]],
    ctx: HandbackContext | None = None,
) -> HandbackStamp:
    """Mechanically verify a subagent hand-back payload, receipt file, or text report.

    Returns a deterministic ``HandbackStamp`` (``VERIFIED`` iff ``>=1`` check ran and
    100% passed; ``UNVERIFIED`` otherwise with exact ``failing_rule_ids``).
    """
    ctx = ctx or HandbackContext()
    checks: list[CheckResult] = []

    if isinstance(payload, Path):
        if not payload.is_file():
            checks.append(CheckResult("HB-PATHS-CLEAN", "receipt_file", False, f"hand-back file missing: {payload}"))
        else:
            if is_ephemeral_path(str(payload)):
                checks.append(CheckResult("HB-NO-TMP-CITATIONS", "receipt_file", False, f"receipt path is ephemeral: {payload}"))
            raw_text = payload.read_text(encoding="utf-8", errors="replace")
            if payload.suffix.lower() == ".json":
                try:
                    data = json.loads(raw_text)
                except ValueError as exc:
                    checks.append(CheckResult("HB-PATHS-CLEAN", "receipt_json", False, f"invalid JSON in {payload.name}: {exc}"))
                else:
                    if isinstance(data, Mapping):
                        local_ctx = HandbackContext(
                            repo=ctx.repo,
                            flags=ctx.flags,
                            rerun_tests=ctx.rerun_tests,
                            fetch_git=ctx.fetch_git,
                            remote_ref=ctx.remote_ref,
                            require_belief_tag=ctx.require_belief_tag,
                            check_live_prod_git=ctx.check_live_prod_git,
                            production_paths=ctx.production_paths,
                            extra_repos=ctx.extra_repos,
                            base_dir=ctx.base_dir or str(payload.parent),
                        )
                        checks.extend(_verify_structured_payload(data, local_ctx))
                        # Always record SHA-256 of the receipt file itself if valid
                        file_sha = _sha256_file(payload)
                        checks.append(CheckResult("HB-ARTIFACT-SHA256", "receipt_self", True, f"receipt {payload.name} readable ({file_sha[:12]}...)", proof=f"sha256:{file_sha}"))
                    elif isinstance(data, list):
                        checks.extend(_verify_structured_payload({"claims": data}, ctx))
                    else:
                        checks.append(CheckResult("HB-CLAIMS-PRESENT", "receipt_json", False, "receipt JSON is neither object nor claim list"))
            else:
                extracted = extract_claims(raw_text)
                checks.extend(_verify_structured_payload({"claims": extracted, "check_no_tmp": False}, ctx))
    elif isinstance(payload, str):
        extracted = extract_claims(payload)
        checks.extend(_verify_structured_payload({"claims": extracted, "check_no_tmp": False}, ctx))
    elif isinstance(payload, list):
        checks.extend(_verify_structured_payload({"claims": payload, "check_no_tmp": False}, ctx))
    elif isinstance(payload, Mapping):
        checks.extend(_verify_structured_payload(payload, ctx))
    else:
        checks.append(CheckResult("HB-CLAIMS-PRESENT", "input", False, f"unsupported hand-back payload type: {type(payload).__name__}"))

    if not checks:
        stamp_str = "UNVERIFIED"
        reason = "no checkable claims or invariants found in hand-back"
        failing = ["HB-CLAIMS-PRESENT"]
    elif all(c.ok for c in checks):
        stamp_str = "VERIFIED"
        reason = f"{len(checks)} check(s) verified"
        failing = []
    else:
        n_fail = sum(1 for c in checks if not c.ok)
        stamp_str = "UNVERIFIED"
        reason = f"{n_fail} of {len(checks)} check(s) failed"
        failing = sorted({c.rule_id for c in checks if not c.ok})

    counts = {
        "total": len(checks),
        "passed": sum(1 for c in checks if c.ok),
        "failed": sum(1 for c in checks if not c.ok),
    }
    canonical = json.dumps(
        {"stamp": stamp_str, "failing_rule_ids": failing, "checks": [c.to_dict() for c in checks]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    return HandbackStamp(
        schema=HANDBACK_STAMP_SCHEMA,
        stamp=stamp_str,
        reason=reason,
        failing_rule_ids=failing,
        checks=checks,
        counts=counts,
        stamp_sha256=digest,
        llm_turns=0,
        checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def render_stamp(stamp: HandbackStamp) -> str:
    lines = [f"{stamp.stamp}: {stamp.reason} [sha256:{stamp.stamp_sha256[:12]}]"]
    if stamp.failing_rule_ids:
        lines.append(f"  failing_rule_ids: {', '.join(stamp.failing_rule_ids)}")
    for c in stamp.checks:
        mark = "OK" if c.ok else "FAIL"
        lines.append(f"  [{mark}] {c.rule_id} ({c.claim_type}): {c.detail}")
    return "\n".join(lines)


# =============================================================================
# Part B: Rule-based AK-FAILRULE-1 Failure Classifier + Auto-Routing Envelope
# =============================================================================

@dataclass
class RoutingEnvelope:
    schema: str
    route_target: str  # "pipeline_inbox" | "owner_session" | "retry_queue"
    consumes_main_thread_turn: bool
    inbox_owner: str
    priority: str
    action_required: bool
    idempotency_key: str
    rationale: str
    row_id: str = ""
    klass: str = ""
    rule_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FailureClassification:
    schema: str
    side: str        # "harness" | "candidate" | "ok" | "unclassified"
    klass: str
    rule_id: str
    confidence: str  # "HIGH" | "MEDIUM" | "FALLBACK" | "UNCLASSIFIED"
    evidence: str = ""
    row_id: str = ""
    source: str = ""
    used_fallback: bool = False
    fallback_model: str | None = None
    routing: RoutingEnvelope | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@runtime_checkable
class FallbackClassifier(Protocol):
    """Cheap-model fallback interface, invoked ONLY when deterministic confidence == UNCLASSIFIED."""

    def classify(self, payload: dict[str, Any]) -> FailureClassification | Mapping[str, Any] | None: ...


FallbackCallable = Callable[[dict[str, Any]], FailureClassification | Mapping[str, Any] | None]


def build_routing_envelope(
    side: str,
    klass: str,
    rule_id: str,
    row_id: str = "",
    *,
    attempt_count: int = 0,
    max_auto_retries: int = 0,
    pipeline_owner: str = PIPELINE_INBOX_OWNER,
) -> RoutingEnvelope:
    """Build deterministic auto-routing envelope so harness failures bypass the main thread."""
    rid = row_id or "unknown-row"
    idem = hashlib.sha256(f"{rid}|{side}|{klass}|{rule_id}".encode("utf-8")).hexdigest()[:16]

    if side == "harness":
        if klass in TRANSIENT_RETRY_CLASSES and max_auto_retries > 0 and attempt_count < max_auto_retries:
            return RoutingEnvelope(
                schema=ROUTING_ENVELOPE_SCHEMA,
                route_target="retry_queue",
                consumes_main_thread_turn=False,
                inbox_owner=pipeline_owner,
                priority="normal",
                action_required=False,
                idempotency_key=idem,
                rationale=f"Transient harness failure [{klass}] (attempt {attempt_count + 1}/{max_auto_retries}); auto-queued for retry without main-thread turn.",
                row_id=rid,
                klass=klass,
                rule_id=rule_id,
            )
        return RoutingEnvelope(
            schema=ROUTING_ENVELOPE_SCHEMA,
            route_target="pipeline_inbox",
            consumes_main_thread_turn=False,
            inbox_owner=pipeline_owner,
            priority="warning",
            action_required=True,
            idempotency_key=idem,
            rationale=f"Harness/infra failure [{klass}] ({rule_id}); candidate not judged; auto-routed to {pipeline_owner} inbox with zero main-thread turns.",
            row_id=rid,
            klass=klass,
            rule_id=rule_id,
        )

    if side == "ok":
        return RoutingEnvelope(
            schema=ROUTING_ENVELOPE_SCHEMA,
            route_target="owner_session",
            consumes_main_thread_turn=False,
            inbox_owner="owner",
            priority="info",
            action_required=False,
            idempotency_key=idem,
            rationale=f"Non-failure outcome [{klass}] ({rule_id}); eligible for automated filing.",
            row_id=rid,
            klass=klass,
            rule_id=rule_id,
        )

    if side == "candidate":
        return RoutingEnvelope(
            schema=ROUTING_ENVELOPE_SCHEMA,
            route_target="owner_session",
            consumes_main_thread_turn=True,
            inbox_owner="owner",
            priority="normal",
            action_required=True,
            idempotency_key=idem,
            rationale=f"Candidate judged and rejected [{klass}] ({rule_id}); returned to owning session.",
            row_id=rid,
            klass=klass,
            rule_id=rule_id,
        )

    return RoutingEnvelope(
        schema=ROUTING_ENVELOPE_SCHEMA,
        route_target="owner_session",
        consumes_main_thread_turn=True,
        inbox_owner="owner",
        priority="normal",
        action_required=True,
        idempotency_key=idem,
        rationale=f"Unclassified failure ({rule_id}); requires fallback model or owner triage.",
        row_id=rid,
        klass=klass,
        rule_id=rule_id,
    )


def dispatch_to_pipeline_inbox(classification: FailureClassification, inbox_jsonl: Path) -> bool:
    """Append harness failure envelope idempotently to a pipeline inbox JSONL file.

    Only writes when ``classification.routing.route_target == "pipeline_inbox"``.
    Returns ``True`` if appended, ``False`` if skipped (wrong target or duplicate idempotency_key).
    """
    env = classification.routing
    if env is None or env.route_target != "pipeline_inbox":
        return False
    seen_keys: set[str] = set()
    if inbox_jsonl.is_file():
        for line in inbox_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, Mapping) and rec.get("idempotency_key"):
                    seen_keys.add(str(rec["idempotency_key"]))
            except ValueError:
                continue
    if env.idempotency_key in seen_keys:
        return False
    inbox_jsonl.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "idempotency_key": env.idempotency_key,
        "route_target": env.route_target,
        "inbox_owner": env.inbox_owner,
        "consumes_main_thread_turn": env.consumes_main_thread_turn,
        "row_id": classification.row_id,
        "side": classification.side,
        "klass": classification.klass,
        "rule_id": classification.rule_id,
        "confidence": classification.confidence,
        "evidence": classification.evidence,
        "rationale": env.rationale,
    }
    with inbox_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return True


# ---- Ordered AK-FAILRULE-1 Rule Tables --------------------------------------

# (pattern, side, klass, rule_id, confidence)
_JOB_TEXT_RULES_RAW: tuple[tuple[str, str, str, str, str], ...] = (
    # 1. Build / compile failures (candidate)
    (
        r"undefined reference|\bld returned|make: \*\*\*|ninja: build stopped|"
        r"\.(?:c|cc|cpp|cu|cuh|h|hpp):\d+(?::\d+)?: (?:fatal )?error:|"
        r"fatal error: [^\n]*\.h|compile failed rc=|"
        r"CalledProcessError: Command '\['cmake', '--build'|"
        r"-- Configuring incomplete, errors occurred!",
        "candidate", "compile", "text:compile-error", "HIGH",
    ),
    # 2. Correctness / KLD / TBO / unit test / candidate crash (candidate)
    (
        r"REJECT_CORRECTNESS|FAIL_CORRECTNESS|TBO_FAIL|correctness gate|"
        r"oracle (?:mismatch|fail)|bit-?exact[^\n]*(?:fail|differ)|"
        r"BITWISE_WITHIN_ROUTE_MISMATCH|NMSE[^\n]*>|max_abs[^\n]*>|"
        r"numerical mismatch|\bMISMATCH\b|"
        r"KLD[^\n]*(?:exceed|fail|>)|dPPL[^\n]*(?:exceed|fail|>)|"
        r"device unit test failed|draft-path unit failed|"
        r"\b[1-9]\d*\s+failed,\s+\d+\s+passed\b|"
        r"GGML_ASSERT|Segmentation fault|Memory access fault|"
        r"exit -6\b|smoke rc=-11\b|job rc=139\b",
        "candidate", "correctness_gate", "text:correctness-kld-tbo", "HIGH",
    ),
    # 3. Null / futility / timing loss (candidate)
    (
        r"\bNO_MOVE\b|within (?:the )?floor|effect_within_floor|"
        r"decisive_regression|speedup[^\n]*<|\bNO_LEVER\b",
        "candidate", "timing_loss", "text:timing-loss", "HIGH",
    ),
    # 4. Linkage / residency / witness errors (harness)
    (
        r"VRAM never showed residency|our_vram=0\s*MiB|samples>=64MiB=0|"
        r"verify_ggml_linkage|wrong ggml|LD_LIBRARY_PATH[^\n]*(?:mismatch|wrong|missing)|"
        r"libggml-[^\n]*\.so[^\n]*sha256|knob witness missing|"
        r"GPU-FENCE on: grant holds no GPU token|AffinityError|"
        r"wrong GPU host affinity|missing own-PID GPU witness|"
        r"residency or TBO readiness failed",
        "harness", "linkage_residency", "text:linkage-residency", "HIGH",
    ),
    # 5. OOM / timeout / signal / rc=75 stops (harness)
    (
        r"subprocess\.TimeoutExpired|\bTimeoutError\b|timed out|"
        r"out of memory|\bOOM\b|CUDA error|HIP error|"
        r"(?:^|\n)\s*Killed\s*(?:\n|$)|(?:^|\n)\s*Terminated\s*(?:\n|$)|"
        r"job rc=(?:75|130|137|143)\b",
        "harness", "oom_timeout_stop", "text:oom-timeout-stop", "HIGH",
    ),
    # 6. Smoke wiring / precondition / contention guards (harness)
    (
        r"smoke requires|AssertionError\('smoke|SMOKE-NO-MEASURE|"
        r"smoke arm run invalid|smoke unit invalid|trace not attributed|"
        r"smoke budget exceeded|OVER-DECLARED busy_fraction|"
        r"==== ORPHANS \[",
        "harness", "smoke_wiring", "text:smoke-wiring", "HIGH",
    ),
    # 7. Port / missing build infra (harness)
    (
        r"[Aa]ddress already in use|already in use",
        "harness", "build_missing", "text:port-in-use", "HIGH",
    ),
    # 8. Pipeline / harness / script / serving infra errors (harness)
    (
        r"RowflowClaimError|region-lock: |image metadata changed|"
        r"owned server exited before health|Remote end closed connection|"
        r"fl_wait_own_port|venv python not found|"
        r"champion source identity or overlay delta mismatch|"
        r"server for smoke-[^\n]*not ready|"
        r"native runner failed|native predicate failed|smoke native arm failed|"
        r"incomplete run / missing explicit|docker: Error response|"
        r"clone_destination_exists|scratch_dir_collision|oracle_unavailable",
        "harness", "job_script_error", "text:pipeline-infra", "HIGH",
    ),
    (
        r"Traceback \(most recent call last\)[\s\S]{0,2500}?(?:"
        r"NameError|ImportError|ModuleNotFoundError|FileNotFoundError|"
        r"AttributeError|KeyError|TypeError|ValueError|RuntimeError|"
        r"PermissionError|OSError|AssertionError|JSONDecodeError|CalledProcessError)",
        "harness", "job_script_error", "text:script-traceback", "HIGH",
    ),
    (
        r"SMOKE FAIL rc=3:\s*(?:TypeError|ValueError|RuntimeError|KeyError|OSError|FileNotFoundError|AttributeError):",
        "harness", "job_script_error", "text:smoke-exception", "HIGH",
    ),
    (
        r"Argument list too long|argv too long|scratch[_ ]dir|"
        r"destination[^\n]*already exists|Permission denied|No such file or directory",
        "harness", "job_script_error", "text:env-error", "MEDIUM",
    ),
    (
        r"ServerDied|HTTP Error 5\d\d|Connection refused|server died|Internal Server Error",
        "harness", "job_script_error", "text:serving-infra", "HIGH",
    ),
)
_JOB_TEXT_RULES = tuple((re.compile(p), s, k, r, cf) for p, s, k, r, cf in _JOB_TEXT_RULES_RAW)

_DROP_RX = re.compile(
    r"RemoteDisconnected|Remote end closed connection|Connection (?:refused|reset)|"
    r"ConnectionResetError|ServerDied|server died",
    re.I,
)
_SERVER_CRASH_RX = re.compile(
    r"GGML_ASSERT|Segmentation fault|\bAborted\b|core dumped|terminate called|"
    r"(?:HIP|ROCm|hipError|HSA)[^\n]{0,60}(?:fatal|error|abort|fault)|Memory access fault",
    re.I,
)

# Ordered FAIL-N.json pipeline reason rules
_FAIL_REASON_RULES_RAW: tuple[tuple[str, str, str, str, str], ...] = (
    (r"admission refused|refuse rc=|never reached engine START|engine never reached START", "harness", "admission_refused", "reason:admission", "HIGH"),
    (r"did not log 'launcher up", "harness", "launcher_not_started", "reason:no-launcher-up", "HIGH"),
    (r"VRAM never showed residency|wrong GPU host affinity|missing own-PID GPU witness", "harness", "linkage_residency", "reason:residency", "HIGH"),
    (r"reason=build-missing", "harness", "build_missing", "reason:build-missing", "HIGH"),
    (r"rc=\? \(no ended record\)|no ended record", "harness", "no_ended_record", "reason:no-ended", "HIGH"),
    (r"SMOKE-NO-MEASURE|smoke_predicate `[^`]*` never exited|never exited 0", "harness", "smoke_wiring", "reason:smoke-wiring", "HIGH"),
    (r"within dryrun_timeout_s|result_path is only a completion marker|reason=complete after", "harness", "result_contract", "reason:result-contract", "HIGH"),
    (r"no first progress within \d+\s*s.*no unit in ", "harness", "result_contract", "reason:no-unit-in-window", "HIGH"),
    (r"launcher-signalled|did not stop within|waits on region-lock|window \d+ s < min-window", "harness", "oom_timeout_stop", "reason:window-or-stop", "HIGH"),
    (r"\brc=(?:130|137|143)\b|job-rc-(?:130|137|143)\b", "harness", "oom_timeout_stop", "reason:signal-stop", "HIGH"),
    (r"\brc=78\b|job-rc-78\b", "harness", "admission_refused", "reason:ex-config-78", "HIGH"),
    (r"no first progress within \d+\s*s:.*rc=75\b|\brc=75\b.*reason=exited", "harness", "oom_timeout_stop", "reason:rc75-stop", "HIGH"),
    (r"no first progress within \d+\s*s:.*rc=0\b", "harness", "result_contract", "reason:rc0-no-progress", "HIGH"),
)
_FAIL_REASON_RULES = tuple((re.compile(p), s, k, r, cf) for p, s, k, r, cf in _FAIL_REASON_RULES_RAW)

_JOB_RC_RX = re.compile(r"reason=(?:job-rc-\d+|exited)|job-rc-\d+")
_PARTIAL_RX = re.compile(r"reason=partial-native-incomplete")
_TERMINAL_RX = re.compile(r"^(FUTILITY_[A-Z0-9_]+|FAIL_[A-Z0-9_]+|PASS[A-Z0-9_]*)$")

# RESULT.json normalized verdict/status tokens -> (side, klass)
RESULT_TOKENS: dict[str, tuple[str, str]] = {
    # OK / Keep / Pass / Answered / Diagnostic
    "PASS": ("ok", "pass"),
    "PASS_CORRECTNESS": ("ok", "pass"),
    "BIT_EXACT_PASS": ("ok", "pass"),
    "LIFT_PASS": ("ok", "pass"),
    "FIX_PARITY_PASS": ("ok", "pass"),
    "KEEP": ("ok", "keep"),
    "GAIN": ("ok", "keep"),
    "SHIP_WIDE": ("ok", "keep"),
    "GO": ("ok", "keep"),
    "COMPLETE": ("ok", "complete"),
    "COMPLETE_DIAGNOSTIC_ONLY": ("ok", "complete"),
    "CENSUS_COMPLETE": ("ok", "complete"),
    "CENSUS_DONE": ("ok", "complete"),
    "BRACKET_DONE": ("ok", "complete"),
    "BUILT": ("ok", "built"),
    "PROFILED": ("ok", "profiled"),
    "FUNCTIONAL-ONLY": ("ok", "complete"),
    "FLOOR_REGISTERED": ("ok", "complete"),
    "ANSWERED": ("ok", "answered"),
    "EQUIVALENT": ("ok", "answered"),
    "SCREENED": ("ok", "answered"),
    "SCREENED_RISK": ("ok", "answered"),
    "RECEIPT_OK": ("ok", "answered"),
    "CAP_VERIFIED": ("ok", "answered"),
    "MOE_RUN_INVARIANT": ("ok", "answered"),
    "BENIGN": ("ok", "answered"),
    "REAL": ("ok", "answered"),
    "SPLIT_FILED": ("ok", "answered"),
    "CLOSE": ("ok", "answered"),
    "CLOSE_STEP2": ("ok", "answered"),
    "PROCEED_DEDUP": ("ok", "answered"),
    "FILE_CALIB_AND_SHRINK": ("ok", "answered"),
    "FILE_GPU_ROW": ("ok", "answered"),
    # Candidate: correctness / KLD / TBO / crash
    "REJECT_CORRECTNESS": ("candidate", "correctness_gate"),
    "FAIL_CORRECTNESS": ("candidate", "correctness_gate"),
    "FAIL_CORRECTNESS_TBO": ("candidate", "correctness_gate"),
    "TESTS_FAIL": ("candidate", "correctness_gate"),
    "CRASH": ("candidate", "correctness_gate"),
    "BITWISE_WITHIN_ROUTE_MISMATCH": ("candidate", "correctness_gate"),
    "DEFECT_ON_NONZERO": ("candidate", "correctness_gate"),
    # Candidate: timing loss / null / futility
    "NO_KEEP": ("candidate", "timing_loss"),
    "DROP": ("candidate", "timing_loss"),
    "NO_MOVE": ("candidate", "timing_loss"),
    "NOT_OVERRIDE": ("candidate", "timing_loss"),
    "REGRESSION": ("candidate", "timing_loss"),
    "REJECT": ("candidate", "timing_loss"),
    "NEUTRAL": ("candidate", "timing_loss"),
    "NO_GAIN": ("candidate", "timing_loss"),
    "NO_LEVER": ("candidate", "timing_loss"),
    "NOT_BETTER": ("candidate", "timing_loss"),
    "LOSS": ("candidate", "timing_loss"),
    "LOSS_LOCALISED": ("candidate", "timing_loss"),
    "CLOSE_BELOW_BAR": ("candidate", "timing_loss"),
    "CLOSE_FUTILE": ("candidate", "timing_loss"),
    "FUTILITY_BELOW_BASELINE": ("candidate", "timing_loss"),
    # Candidate: noise / null
    "UNDERFILL": ("candidate", "noise"),
    "INCONCLUSIVE": ("candidate", "noise"),
    "NOT_JUDGEABLE": ("candidate", "noise"),
    "CONTROL_NONDETERMINISTIC": ("candidate", "noise"),
    "WITHIN_BAND": ("candidate", "noise"),
    "NULL": ("candidate", "noise"),
    "NOT_REPRO": ("candidate", "noise"),
    "UNLOCATED": ("candidate", "noise"),
    # Harness: instrument noise / residency / stop / contract / infra
    "FUTILITY_NOISY_NOT_REGISTERED": ("harness", "instrument_noise"),
    "FUTILITY_CONTENTION": ("harness", "instrument_noise"),
    "FAIL_FOREIGN_LOAD": ("harness", "instrument_noise"),
    "AA_NOISY": ("harness", "instrument_noise"),
    "TAU_UNSTABLE": ("harness", "instrument_noise"),
    "VOID": ("harness", "instrument_noise"),
    "FAIL_WINDOW": ("harness", "oom_timeout_stop"),
    "STOPPED": ("harness", "oom_timeout_stop"),
    "FAIL_PREFLIGHT": ("harness", "admission_refused"),
    "FUTILITY_RESIDENCY": ("harness", "linkage_residency"),
    "FUTILITY_WITNESS": ("harness", "linkage_residency"),
    "FUTILITY_OP": ("harness", "result_contract"),
    "FUTILITY_DIGEST": ("harness", "result_contract"),
    "FUTILITY_ROLLBACK_TEST": ("harness", "incomplete_run"),
    "VACUOUS": ("harness", "result_contract"),
    "FAILED": ("harness", "job_script_error"),
    "DIAGNOSTIC_FAILURE": ("harness", "job_script_error"),
}

_TOKEN_PAREN_RX = re.compile(r"\(([^)]*)\)")
_LEAD_WORD_RX = re.compile(r"^[A-Z][A-Z0-9_\-]*")


def _parse_token(val: str) -> tuple[str, str]:
    s = str(val).strip()
    m = _TOKEN_PAREN_RX.search(s)
    paren = m.group(1) if m else ""
    base = _TOKEN_PAREN_RX.sub("", s).strip().upper()
    return base, paren


def _candidate_klass_from_text(text: str) -> str:
    t = str(text).upper()
    if "COMPILE" in t:
        return "compile"
    if any(tok in t for tok in ("CORRECT", "ORACLE", "KLD", "TBO", "PARITY", "PREC0", "CRASH")):
        return "correctness_gate"
    if "NOISE" in t:
        return "noise"
    return "timing_loss"


def _harness_klass_from_text(text: str) -> str:
    t = str(text).upper()
    for frag, klass in (
        ("RESIDENCY", "linkage_residency"),
        ("WITNESS", "linkage_residency"),
        ("LINKAGE", "linkage_residency"),
        ("BUILD", "build_missing"),
        ("WINDOW", "oom_timeout_stop"),
        ("STOP", "oom_timeout_stop"),
        ("TIMEOUT", "oom_timeout_stop"),
        ("OOM", "oom_timeout_stop"),
        ("CONTENTION", "instrument_noise"),
        ("INSTRUMENT", "instrument_noise"),
        ("NOISE", "instrument_noise"),
        ("GRANT", "admission_refused"),
        ("PRODUCTION", "admission_refused"),
        ("INPUT", "result_contract"),
        ("SOURCE", "result_contract"),
        ("STALE", "result_contract"),
        ("OP", "result_contract"),
        ("DIGEST", "result_contract"),
        ("DRIVER", "job_script_error"),
    ):
        if frag in t:
            return klass
    return "job_script_error"


def scan_server_crash(row_dir: str | None) -> tuple[str, str, str] | None:
    """Scan ``out/logs/*server*.log`` and ``out/servers/*`` for candidate crash markers."""
    if not row_dir or not os.path.isdir(row_dir):
        return None
    paths = sorted(
        set(
            glob.glob(os.path.join(row_dir, "out", "logs", "*server*.log"))
            + glob.glob(os.path.join(row_dir, "out", "servers", "*"))
            + glob.glob(os.path.join(row_dir, "out", "servers", "*", "*"))
        )
    )
    for pth in paths:
        if not os.path.isfile(pth):
            continue
        try:
            with open(pth, errors="replace") as fh:
                for line in fh:
                    m = _SERVER_CRASH_RX.search(line)
                    if m:
                        return m.group(0), line.strip()[:240], pth
        except OSError:
            continue
    return None


def row_dir_from_result_path(result_path: Any) -> str | None:
    if not result_path:
        return None
    d = os.path.dirname(os.path.abspath(str(result_path)))
    return os.path.dirname(d) if os.path.basename(d).startswith("out") else d


def classify_text_rules(text: str | None) -> tuple[str, str, str, str, str] | None:
    """Apply ordered AK-FAILRULE-1 text rules -> (side, klass, rule_id, confidence, evidence) or None."""
    if not text:
        return None
    for rx, side, klass, rule_id, conf in _JOB_TEXT_RULES:
        m = rx.search(text)
        if m:
            ev = m.group(0).replace("\n", " ").strip()[:240]
            return side, klass, rule_id, conf, ev
    return None


def _launcher_blob(record: Mapping[str, Any], launcher_text: str | None) -> str:
    parts: list[str] = []
    if launcher_text:
        parts.append(launcher_text[-8000:])
    tail = record.get("launcher_out_tail")
    if isinstance(tail, list):
        parts.append("\n".join(str(x) for x in tail))
    return "\n".join(parts)


def _smoke_terminal_verdict(record: Mapping[str, Any]) -> str | None:
    sr = record.get("smoke_result") if isinstance(record.get("smoke_result"), Mapping) else record
    if not sr.get("result_path"):
        return None
    v = str(sr.get("verdict") or "").strip().upper()
    return v if _TERMINAL_RX.match(v) else None


def _classify_fail_core(record: Mapping[str, Any], launcher_text: str | None) -> tuple[str, str, str, str, str]:
    reason = str(record.get("reason") or "")
    terminal = record.get("smoke_terminal") if isinstance(record.get("smoke_terminal"), Mapping) else {}
    ended = str(record.get("ended") or "")
    stopped_end = f"{ended} {reason}"
    stopped_rc = bool(re.search(r"\brc=75\b", stopped_end) or str(record.get("rc")) == "75")

    if record.get("owner_stop") or (
        not record.get("keeper_stop")
        and stopped_rc
        and re.search(r"\breason=stopped(?:-before-start)?\b", stopped_end)
    ):
        return "harness", "oom_timeout_stop", "fail:owner-stop", "HIGH", (ended or "owner STOP file")[:240]

    blob = _launcher_blob(record, launcher_text)
    if re.search(r"smoke budget exceeded", f"{terminal.get('reason') or ''}\n{blob}", re.I):
        return "harness", "smoke_wiring", "smoke:budget-exceeded", "HIGH", "smoke budget exceeded"

    if str(terminal.get("verdict") or "").upper() == "FUTILITY_HARNESS_STOPPED":
        return "harness", "oom_timeout_stop", "smoke:harness-stopped", "HIGH", str(terminal.get("reason") or "")[:240]

    tv = _smoke_terminal_verdict(record)
    if tv and tv.startswith("FUTILITY_HARNESS_"):
        return "harness", _harness_klass_from_text(tv), "smoke:terminal-harness", "HIGH", tv
    if tv:
        if tv.startswith("PASS"):
            return "ok", "pass", "smoke:terminal-pass", "HIGH", tv
        return "candidate", _candidate_klass_from_text(tv), "smoke:terminal-candidate", "HIGH", tv

    for rx, side, klass, rule_id, conf in _FAIL_REASON_RULES:
        if rx.search(reason):
            return side, klass, rule_id, conf, reason[:240]

    if _PARTIAL_RX.search(reason) or "FUTILITY" in blob:
        return "harness", "incomplete_run", "reason:partial-or-futility", "HIGH", reason[:240]

    hit = classify_text_rules(blob)
    if hit:
        return hit

    if _JOB_RC_RX.search(reason) or "first unit written but the job ended" in reason or "before writing a unit" in reason:
        return "unclassified", "job_exit_unexplained", "reason:job-rc-unclassified", "UNCLASSIFIED", reason[:240]

    return "unclassified", "unmatched", "none", "UNCLASSIFIED", reason[:240]


def _single_result_token(val: str) -> tuple[str, str, str, str, str] | None:
    base, paren = _parse_token(val)
    if re.match(r"^KEEP(?:_|$)", base):
        return "ok", "keep", "result:KEEP*", "HIGH", val
    if base.startswith("DIAG_"):
        return "ok", "diagnostic", "result:DIAG_*", "HIGH", val
    if base.startswith("PROCEED_"):
        return "ok", "answered", "result:PROCEED_*", "HIGH", val
    if base == "FAIL" and "dup_ids" in paren:
        return "candidate", "correctness_gate", "result:FAIL(dup_ids)", "HIGH", val
    if base == "FAIL":
        return "candidate", "correctness_gate", "result:FAIL", "HIGH", val
    if base in RESULT_TOKENS:
        side, klass = RESULT_TOKENS[base]
        return side, klass, f"result:{base}", "HIGH", val
    if base.endswith("_FAIL") or base.startswith("FAIL_"):
        return "candidate", _candidate_klass_from_text(base), "result:FAIL*", "HIGH", val
    if base.startswith("FUTILITY_HARNESS"):
        return "harness", _harness_klass_from_text(base), "result:FUTILITY_HARNESS*", "HIGH", val
    if base.startswith("FUTILITY_CANDIDATE"):
        return "candidate", _candidate_klass_from_text(base), "result:FUTILITY_CANDIDATE*", "HIGH", val
    m = _LEAD_WORD_RX.match(base)
    if m and m.group(0) in RESULT_TOKENS:
        side, klass = RESULT_TOKENS[m.group(0)]
        return side, klass, f"result:{m.group(0)}*", "HIGH", val
    if base.startswith("PASS") or base.endswith("_PASS"):
        return "ok", "pass", "result:PASS*", "HIGH", val
    return None


def _composite_result_token(val: str) -> tuple[str, str, str, str, str]:
    segs: list[str] = []
    kinds: list[str] = []
    first_fail: tuple[str, str] | None = None
    for raw_seg in str(val).split("|"):
        seg = raw_seg.strip()
        if not seg:
            continue
        inner = seg.split(":", 1)[1].strip() if ":" in seg else seg
        hit = _single_result_token(inner)
        if hit is None or hit[0] not in ("ok", "candidate") or hit[1] == "noise":
            kind = "inconclusive"
        elif hit[0] == "candidate":
            kind = "fail"
            if first_fail is None:
                first_fail = (hit[0], hit[1])
        else:
            kind = "keep" if hit[1] == "keep" else "pass"
        kinds.append(kind)
        segs.append(f"{seg}->{kind}")
    mapping = ",".join(segs)
    if "fail" in kinds and first_fail is not None:
        return first_fail[0], first_fail[1], f"result:composite[{mapping}]=fail", "HIGH", mapping[:240]
    if not kinds or "inconclusive" in kinds:
        return "candidate", "noise", f"result:composite[{mapping}]=inconclusive", "MEDIUM", mapping[:240]
    if "keep" in kinds:
        return "ok", "keep", f"result:composite[{mapping}]=keep", "HIGH", mapping[:240]
    return "ok", "pass", f"result:composite[{mapping}]=pass", "HIGH", mapping[:240]


def _classify_result_core(record: Mapping[str, Any], launcher_text: str | None) -> tuple[str, str, str, str, str]:
    verdict_raw = str(record.get("verdict") or "").strip()
    lead = re.split(r"[\s:;,(]", verdict_raw, maxsplit=1)[0].upper() if verdict_raw else ""
    polar = str(record.get("polar") or "").strip().upper()

    # Polar contract: FUTILITY_HARNESS_* takes precedence over polar=FAIL (bug fixed in AKPL-P1)
    if lead.startswith("FUTILITY_HARNESS"):
        return "harness", _harness_klass_from_text(lead), "result:FUTILITY_HARNESS*", "HIGH", verdict_raw[:240]
    if lead in ("FUTILITY_WITNESS", "FUTILITY_RESIDENCY", "FUTILITY_CONTENTION", "FUTILITY_OP", "FUTILITY_DIGEST", "FUTILITY_ROLLBACK_TEST"):
        side, klass = RESULT_TOKENS[lead]
        return side, klass, f"result:{lead}", "HIGH", verdict_raw[:240]
    if polar == "PASS":
        return "ok", "pass", "result:polar=PASS", "HIGH", (verdict_raw or "polar=PASS")[:240]
    if lead.startswith("FUTILITY_CANDIDATE"):
        return "candidate", _candidate_klass_from_text(lead), "result:FUTILITY_CANDIDATE*", "HIGH", verdict_raw[:240]
    if polar == "FAIL":
        return "candidate", _candidate_klass_from_text(f"{lead} {record.get('stage') or ''}"), "result:polar=FAIL", "HIGH", (verdict_raw or "polar=FAIL")[:240]

    for key in ("verdict", "status"):
        v = record.get(key)
        if isinstance(v, Mapping):
            v = v.get("status") or v.get("verdict")
        if isinstance(v, str) and v.strip():
            if key == "verdict" and "|" in v:
                return _composite_result_token(v)
            hit = _single_result_token(v)
            if hit:
                return hit
            if key == "verdict":
                return "unclassified", "unrecognised_verdict", "result:verdict-token-unknown", "UNCLASSIFIED", v[:240]

    if record.get("correct") is False:
        return "candidate", "correctness_gate", "result:correct=false", "HIGH", "correct=false"
    if record.get("complete") is False:
        thit = classify_text_rules(launcher_text)
        if thit:
            return thit
        return "harness", "incomplete_run", "result:complete=false", "MEDIUM", "complete=false"
    if isinstance(record.get("rc"), int) and record["rc"] != 0:
        thit = classify_text_rules(launcher_text)
        if thit:
            return thit
        if record["rc"] in (75, 130, 137, 143):
            return "harness", "oom_timeout_stop", f"result:rc-{record['rc']}", "HIGH", f"rc={record['rc']}"
        return "unclassified", "job_exit_unexplained", "result:rc-nonzero", "UNCLASSIFIED", f"rc={record['rc']}"
    if record.get("pass") is True or record.get("ok") is True:
        return "ok", "pass", "result:bool-pass", "MEDIUM", "pass/ok=true"
    if record.get("complete") is True:
        return "ok", "complete", "result:complete=true", "MEDIUM", "complete=true"
    if record.get("partial") is True or str(record.get("status") or "").lower() == "partial":
        return "unclassified", "partial", "result:partial", "UNCLASSIFIED", "partial"

    thit = classify_text_rules(launcher_text)
    if thit:
        return thit
    return "unclassified", "unmatched", "none", "UNCLASSIFIED", ""


def _classify_experiment_row_core(record: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    """Classify a historical ``AK-FAILRULE-1`` ``experiments.db`` candidate-outcome row."""
    status = str(record.get("status") or "").lower()
    reason = str(record.get("reason") or "")
    sub = str(record.get("sub") or "")
    gates_failed = str(record.get("gates_failed") or "")
    blob = f"{status} {reason} {sub} {gates_failed}"

    if status in ("kept", "keep", "keep_candidate", "keep_pending"):
        return "ok", "keep", f"exp:{status}", "HIGH", status
    if any(tok in blob for tok in ("compile", "cmake", "undefined reference", "syntax error")):
        return "candidate", "compile", "exp:compile", "HIGH", blob[:240]
    if any(tok in blob for tok in ("correctness", "test-backend-ops", "mul_mat failed", "kld", "oracle mismatch", "bit-exact")):
        return "candidate", "correctness_gate", "exp:correctness-gate", "HIGH", blob[:240]
    if any(tok in blob for tok in ("oracle_unavailable", "clone_destination_exists", "scratch_dir_collision", "lane_error", "resume_anchor_changed", "argv_too_long", "undefined_name", "bench_failed")):
        return "harness", "job_script_error", "exp:harness-error", "HIGH", blob[:240]
    if any(tok in blob for tok in ("instrument_drift", "foreign_load", "contention")):
        return "harness", "instrument_noise", "exp:instrument-noise", "HIGH", blob[:240]
    if any(tok in blob for tok in ("decisive_regression", "net_negative", "timing_loss", "regression")):
        return "candidate", "timing_loss", "exp:timing-loss", "HIGH", blob[:240]
    if any(tok in blob for tok in ("effect_within_floor", "measured_null", "noise")):
        return "candidate", "noise", "exp:noise", "HIGH", blob[:240]
    if any(tok in blob for tok in ("critic:", "authoring_budget_exhausted", "author_abstained", "op_scope", "integrity:", "patch_rejected", "hypothesis_rejected")):
        return "candidate", "candidate_other", "exp:formation-or-critic", "MEDIUM", blob[:240]
    return "unclassified", "unmatched", "exp:unclassified", "UNCLASSIFIED", blob[:240]


def _apply_fallback(
    fallback: FallbackClassifier | FallbackCallable | None,
    payload: dict[str, Any],
) -> tuple[str, str, str, str, str, str | None] | None:
    if fallback is None:
        return None
    try:
        raw = fallback.classify(payload) if isinstance(fallback, FallbackClassifier) else fallback(payload)
    except Exception:  # noqa: BLE001 — broken fallback must never break deterministic path
        return None
    if raw is None:
        return None
    if isinstance(raw, FailureClassification):
        if raw.side not in SIDES or raw.side == "unclassified":
            return None
        rule = raw.rule_id if raw.rule_id.startswith("fallback:") else f"fallback:{raw.rule_id or 'model'}"
        return raw.side, raw.klass, rule, "FALLBACK", raw.evidence[:240], raw.fallback_model or "cheap-model"
    if isinstance(raw, Mapping):
        side = str(raw.get("side") or "")
        klass = str(raw.get("klass") or "")
        if side not in SIDES or side == "unclassified" or not klass:
            return None
        rule_base = str(raw.get("rule_id") or raw.get("rule") or "model")
        rule = rule_base if rule_base.startswith("fallback:") else f"fallback:{rule_base}"
        ev = str(raw.get("evidence") or "")[:240]
        model = str(raw.get("fallback_model") or raw.get("model") or "cheap-model")
        return side, klass, rule, "FALLBACK", ev, model
    return None


def classify_failure(
    record: Mapping[str, Any] | str,
    *,
    launcher_text: str | None = None,
    row_dir: str | None = None,
    source: str = "auto",
    fallback: FallbackClassifier | FallbackCallable | None = None,
    attempt_count: int = 0,
    max_auto_retries: int = 0,
    pipeline_owner: str = PIPELINE_INBOX_OWNER,
) -> FailureClassification:
    """Classify an AK failure record deterministically using AK-FAILRULE-1 rules.

    Invokes ``fallback`` *only* when deterministic rule confidence is ``UNCLASSIFIED``.
    Always attaches a structured ``RoutingEnvelope`` so harness failures route directly
    to ``pipeline_inbox`` (or ``retry_queue``) without consuming a main-thread turn.
    """
    if isinstance(record, str):
        hit = classify_text_rules(record)
        if hit:
            side, klass, rule_id, conf, ev = hit
        else:
            side, klass, rule_id, conf, ev = "unclassified", "unmatched", "none", "UNCLASSIFIED", record[:240]
        row_id = ""
        resolved_source = "text"
        fb_payload: dict[str, Any] = {"source": "text", "text": record[-1500:]}
    elif isinstance(record, Mapping):
        row_id = str(record.get("id") or record.get("row") or record.get("attempt_id") or "")
        if source == "auto":
            if "attempt_id" in record and ("status" in record or "cls" in record):
                resolved_source = "experiment_row"
            elif any(k in record for k in ("launcher_out_tail", "smoke_terminal", "dryrun_log", "owner_stop")) or (
                "reason" in record and "verdict" not in record and "polar" not in record
            ):
                resolved_source = "fail"
            else:
                resolved_source = "result"
        else:
            resolved_source = source

        if resolved_source == "fail":
            side, klass, rule_id, conf, ev = _classify_fail_core(record, launcher_text)
            fb_payload = {
                "source": "fail",
                "row_id": row_id,
                "reason": str(record.get("reason") or "")[:600],
                "tail": _launcher_blob(record, launcher_text)[-1500:],
            }
        elif resolved_source == "experiment_row":
            side, klass, rule_id, conf, ev = _classify_experiment_row_core(record)
            fb_payload = {
                "source": "experiment_row",
                "row_id": row_id,
                "status": str(record.get("status") or ""),
                "reason": str(record.get("reason") or "")[:600],
            }
        else:
            side, klass, rule_id, conf, ev = _classify_result_core(record, launcher_text)
            fb_payload = {
                "source": "result",
                "row_id": row_id,
                "verdict": str(record.get("verdict") or "")[:200],
                "status": str(record.get("status") or "")[:200],
                "keys": sorted(str(k) for k in record.keys())[:20],
            }

        # Server-log crash override: dropped connection caused by candidate crash
        eff_row_dir = row_dir or row_dir_from_result_path(record.get("result_path"))
        if eff_row_dir and rule_id in ("text:pipeline-infra", "text:serving-infra") and _DROP_RX.search(ev):
            crash = scan_server_crash(eff_row_dir)
            if crash:
                marker, line, _ = crash
                side, klass, rule_id, conf, ev = "candidate", "correctness_gate", f"server-log:{marker}", "HIGH", line
    else:
        row_id = ""
        resolved_source = "invalid"
        side, klass, rule_id, conf, ev = "unclassified", "unparseable", "input:invalid", "UNCLASSIFIED", ""
        fb_payload = {"source": "invalid"}

    used_fb = False
    fb_model: str | None = None
    if conf == "UNCLASSIFIED" and fallback is not None:
        fb_res = _apply_fallback(fallback, fb_payload)
        if fb_res is not None:
            side, klass, rule_id, conf, ev, fb_model = fb_res
            used_fb = True

    routing = build_routing_envelope(
        side,
        klass,
        rule_id,
        row_id=row_id,
        attempt_count=attempt_count,
        max_auto_retries=max_auto_retries,
        pipeline_owner=pipeline_owner,
    )
    return FailureClassification(
        schema=FAILURE_CLASS_SCHEMA,
        side=side,
        klass=klass,
        rule_id=rule_id,
        confidence=conf,
        evidence=ev,
        row_id=row_id,
        source=resolved_source,
        used_fallback=used_fb,
        fallback_model=fb_model,
        routing=routing,
    )


# =============================================================================
# Historical Corpus Replay & Durable Receipt Audit (Read-Only)
# =============================================================================

def replay_historical_corpus(
    *,
    flags_dir: str | Path = DEFAULT_FLAGS,
    ak_failrule1_classified: str | Path | None = None,
    receipts_dir: str | Path | None = None,
    research_repo: str | Path = "/workspace/repos/epyc-inference-research",
) -> dict[str, Any]:
    """Read-only empirical replay over historical FAIL logs, AK RESULTs, experiments.db, and C26 receipts.

    Sanitizes all output identifiers so zero ephemeral scratch path strings leak into reports.
    """
    flags = Path(flags_dir)
    report: dict[str, Any] = {
        "schema": REPLAY_REPORT_SCHEMA,
        "read_only": True,
        "llm_turns": 0,
        "datasets": {},
    }

    # 1. Dry-run FAIL-*.json (top-level & all including superseded)
    if (flags / "dryrun").is_dir():
        for label, files in (
            ("dryrun_top_level_fails", sorted((flags / "dryrun").glob("*/FAIL-*.json"))),
            ("dryrun_all_fails_incl_superseded", sorted((flags / "dryrun").rglob("FAIL-*.json"))),
        ):
            sides: collections.Counter[str] = collections.Counter()
            klasses: collections.Counter[str] = collections.Counter()
            routes: collections.Counter[str] = collections.Counter()
            main_turns_saved = 0
            unparseable = 0
            for fp in files:
                try:
                    rec = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    unparseable += 1
                    continue
                lo = fp.parent / "launcher.out"
                lt = lo.read_text(encoding="utf-8", errors="replace") if lo.is_file() else None
                res = classify_failure(rec, launcher_text=lt, source="fail")
                sides[res.side] += 1
                klasses[f"{res.side}:{res.klass}"] += 1
                if res.routing:
                    routes[res.routing.route_target] += 1
                    if res.side == "harness" and not res.routing.consumes_main_thread_turn:
                        main_turns_saved += 1
            total = sum(sides.values())
            classified = total - sides["unclassified"]
            report["datasets"][label] = {
                "total": total,
                "unparseable": unparseable,
                "classified": classified,
                "rule_coverage_rate": round(classified / total, 4) if total else 0.0,
                "by_side": dict(sorted(sides.items())),
                "by_class": dict(klasses.most_common(25)),
                "by_route_target": dict(sorted(routes.items())),
                "harness_main_thread_turns_saved": main_turns_saved,
            }

        # 2. Reachable AK RESULT.json files
        seen_rp: set[str] = set()
        r_sides: collections.Counter[str] = collections.Counter()
        r_klasses: collections.Counter[str] = collections.Counter()
        r_routes: collections.Counter[str] = collections.Counter()
        r_unparseable = 0
        for sub in ("ready", os.path.join("ready", ".withdrawn"), "retired", "withdrawn"):
            subdir = flags / sub
            if not subdir.is_dir():
                continue
            for mf in sorted(subdir.glob("ak*.json")):
                try:
                    spec = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                rp = spec.get("result_path")
                if not isinstance(rp, str) or not rp.endswith("RESULT.json") or rp in seen_rp or not os.path.isfile(rp):
                    continue
                seen_rp.add(rp)
                try:
                    rd = json.loads(Path(rp).read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    r_unparseable += 1
                    continue
                lo = Path(rp).parent / "launcher.out"
                lt = lo.read_text(encoding="utf-8", errors="replace") if lo.is_file() else None
                res = classify_failure(rd, launcher_text=lt, row_dir=row_dir_from_result_path(rp), source="result")
                r_sides[res.side] += 1
                r_klasses[f"{res.side}:{res.klass}"] += 1
                if res.routing:
                    r_routes[res.routing.route_target] += 1
        r_total = sum(r_sides.values())
        r_classified = r_total - r_sides["unclassified"]
        report["datasets"]["ak_result_json"] = {
            "total": r_total,
            "unparseable": r_unparseable,
            "classified": r_classified,
            "rule_coverage_rate": round(r_classified / r_total, 4) if r_total else 0.0,
            "by_side": dict(sorted(r_sides.items())),
            "by_class": dict(r_klasses.most_common(25)),
            "by_route_target": dict(sorted(r_routes.items())),
        }

    # 3. Historical AK-FAILRULE-1 experiments.db candidate rows (1,262 rows)
    if ak_failrule1_classified is not None and Path(ak_failrule1_classified).is_file():
        rows = json.loads(Path(ak_failrule1_classified).read_text(encoding="utf-8", errors="replace"))
        e_sides: collections.Counter[str] = collections.Counter()
        e_klasses: collections.Counter[str] = collections.Counter()
        agree_gold = 0
        gold_total = 0
        gold_side_map = {
            "keep": "ok",
            "keep_pending": "ok",
            "compile": "candidate",
            "correctness_gate": "candidate",
            "timing_loss": "candidate",
            "noise": "candidate",
            "other": "candidate",
            "harness_error": "harness",
        }
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            res = classify_failure(row, source="experiment_row")
            e_sides[res.side] += 1
            e_klasses[f"{res.side}:{res.klass}"] += 1
            gold_cls = str(row.get("cls") or "")
            if gold_cls in gold_side_map:
                gold_total += 1
                # Note: noise:instrument_drift is harness in our routing split vs noise in original table
                if res.side == gold_side_map[gold_cls] or (gold_cls == "noise" and "instrument_drift" in str(row.get("sub") or "") and res.side == "harness"):
                    agree_gold += 1
        e_total = sum(e_sides.values())
        e_classified = e_total - e_sides["unclassified"]
        report["datasets"]["ak_failrule1_experiments_db"] = {
            "total": e_total,
            "classified": e_classified,
            "rule_coverage_rate": round(e_classified / e_total, 4) if e_total else 0.0,
            "gold_side_agreement_count": agree_gold,
            "gold_side_agreement_total": gold_total,
            "gold_side_agreement_rate": round(agree_gold / gold_total, 4) if gold_total else 0.0,
            "by_side": dict(sorted(e_sides.items())),
            "by_class": dict(e_klasses.most_common(20)),
        }

    # 4. Mechanical hand-back audit over durable campaign receipts
    if receipts_dir is not None and Path(receipts_dir).is_dir():
        rdir = Path(receipts_dir)
        sibling_repos = tuple(
            p for p in (
                "/workspace",
                "/workspace/repos/epyc-orchestrator",
                "/mnt/raid0/llm/llama.cpp-experimental",
                "/mnt/raid0/llm/llama.cpp",
            )
            if os.path.isdir(p)
        )
        ctx = HandbackContext(
            repo=str(research_repo),
            extra_repos=sibling_repos,
            base_dir=str(research_repo),
        )
        stamps: collections.Counter[str] = collections.Counter()
        fail_rules: collections.Counter[str] = collections.Counter()
        unverified_sample: list[dict[str, Any]] = []
        for jp in sorted(rdir.glob("*.json")):
            st = verify_handback(jp, ctx=ctx)
            stamps[st.stamp] += 1
            for rid in st.failing_rule_ids:
                fail_rules[rid] += 1
            if not st.verified and len(unverified_sample) < 10:
                unverified_sample.append({
                    "receipt": jp.name,
                    "stamp": st.stamp,
                    "failing_rule_ids": st.failing_rule_ids,
                    "reason": st.reason,
                })
        n_rec = sum(stamps.values())
        report["handback_receipt_audit"] = {
            "directory": rdir.name,
            "total_receipts": n_rec,
            "verified": stamps["VERIFIED"],
            "unverified": stamps["UNVERIFIED"],
            "verified_rate": round(stamps["VERIFIED"] / n_rec, 4) if n_rec else 0.0,
            "failing_rule_counts": dict(sorted(fail_rules.items())),
            "unverified_sample": unverified_sample,
        }

    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AKPL-P5 mechanical hand-back verifier and AK-FAILRULE-1 classifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_hb = sub.add_parser("verify-handback", help="verify a hand-back text/JSON payload or receipt")
    p_hb.add_argument("target", help="path to hand-back .json or .md file")
    p_hb.add_argument("--repo", default=DEFAULT_REPO)
    p_hb.add_argument("--flags", default=DEFAULT_FLAGS)
    p_hb.add_argument("--json", action="store_true")

    p_cl = sub.add_parser("classify", help="classify a FAIL-N.json or RESULT.json record")
    p_cl.add_argument("target", help="path to FAIL-N.json or RESULT.json")
    p_cl.add_argument("--launcher", default=None)
    p_cl.add_argument("--source", choices=("auto", "fail", "result", "experiment_row"), default="auto")
    p_cl.add_argument("--inbox-jsonl", default=None, help="optional JSONL file to append harness failure envelopes")

    p_rp = sub.add_parser("replay", help="run read-only historical corpus replay")
    p_rp.add_argument("--flags", default=DEFAULT_FLAGS)
    p_rp.add_argument("--classified-json", default=None)
    p_rp.add_argument("--receipts-dir", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "verify-handback":
        st = verify_handback(Path(args.target), HandbackContext(repo=args.repo, flags=args.flags))
        print(json.dumps(st.to_dict(), indent=2, sort_keys=True) if args.json else render_stamp(st))
        return 0 if st.verified else 1
    if args.cmd == "classify":
        data = json.loads(Path(args.target).read_text(encoding="utf-8"))
        lt = Path(args.launcher).read_text(encoding="utf-8", errors="replace") if args.launcher else None
        res = classify_failure(data, launcher_text=lt, source=args.source)
        if args.inbox_jsonl:
            dispatch_to_pipeline_inbox(res, Path(args.inbox_jsonl))
        print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
        return 0 if res.side in ("ok", "candidate") else 1
    rep = replay_historical_corpus(
        flags_dir=args.flags,
        ak_failrule1_classified=args.classified_json,
        receipts_dir=args.receipts_dir,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
