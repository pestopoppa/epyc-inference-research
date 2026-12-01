"""E2E ``--autokernel-harden`` output-hash correctness oracle for scheduling-only routes.

DS41-W-35 (DS41-C99): Per-op ``test-backend-ops`` suites are NOT independent of
deterministic graph-walk defects on scheduling-only routes (``cpu_graph_sync``,
``cpu_graph_sched``, ``cpu_graph_optimize``) because ``use_ref`` disables fusion
while executing through the candidate's own barrier/walk scheduler (DS41-C96 caveat).

This standalone oracle compares anchor vs candidate end-to-end hardened outputs across
a multi-prompt / multi-depth probe set under ``llama-bench --autokernel-harden <seed>``:
1. Enforces ``scripts/utils/verify_ggml_linkage.sh`` pre-check on both binaries.
2. Enforces that ``--autokernel-harden <seed>`` was genuinely passed in ``argv``, not
   rejected in ``stderr``, and attested in JSON rows via ``HARDENED_RECEIPT_FLAGS``.
3. Compares canonical output SHA-256 digests (covering ``autokernel_output_hashes`` and
   any captured tokens/logits/bytes) bit-exact between anchor and candidate, failing
   closed with ``WALK_DEFECT_DETECTED`` on any single-token, single-logit, or single-byte
   divergence or replicate-invariance failure.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

HARDENED_RECEIPT_FLAGS: tuple[str, ...] = (
    "autokernel_hardened",
    "autokernel_output_invariant",
    "autokernel_hybrid_ab_complete",
    "autokernel_thread_set_stable",
    "autokernel_escape_checks_complete",
)

SCHEDULING_ONLY_ROUTES: frozenset[str] = frozenset({
    "cpu_graph_sync",
    "cpu_graph_sched",
    "cpu_graph_optimize",
    "default:graph_scheduling",
})

VERDICT_PASS = "PASS"
VERDICT_WALK_DEFECT = "WALK_DEFECT_DETECTED"
VERDICT_HARDENING_NOT_ACTIVE = "HARDENING_NOT_ACTIVE"
VERDICT_LINKAGE_FAILED = "LINKAGE_PRECHECK_FAILED"
VERDICT_UNAVAILABLE = "ORACLE_UNAVAILABLE"

ORACLE_SCHEMA = "epyc.autokernel.e2e_harden_oracle.v1"
DEFAULT_LINKAGE_VERIFIER = Path(__file__).resolve().parents[2] / "utils" / "verify_ggml_linkage.sh"
_HEX_RE = re.compile(r"^[0-9a-fA-F]{4,64}$")
_HARDEN_STDERR_ERROR_RE = re.compile(
    r"(?:unknown|unrecognized|invalid)\s+(?:argument|option)[^\n]*--autokernel-harden"
    r"|--autokernel-harden[^\n]*(?:failed|could not|requires|mismatch|escaped|changed)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HardenProbeSpec:
    """Single prompt/generation/depth configuration for hardened E2E comparison."""

    probe_id: str
    n_prompt: int
    n_gen: int
    n_depth: int = 0
    n_batch: int = 512
    n_ubatch: int = 512
    seed: int | None = None

    def validate(self) -> None:
        if not self.probe_id.strip():
            raise ValueError("probe_id must be non-empty")
        if self.n_prompt < 0 or self.n_gen < 0 or self.n_depth < 0:
            raise ValueError(f"probe {self.probe_id}: negative token counts are invalid")
        if self.n_prompt == 0 and self.n_gen == 0:
            raise ValueError(f"probe {self.probe_id}: n_prompt and n_gen cannot both be 0")
        if self.n_batch <= 0 or self.n_ubatch <= 0:
            raise ValueError(f"probe {self.probe_id}: n_batch and n_ubatch must be positive")
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"probe {self.probe_id}: seed must be non-negative")


DEFAULT_SCHEDULING_PROBES: tuple[HardenProbeSpec, ...] = (
    HardenProbeSpec(probe_id="p64-g16-d0", n_prompt=64, n_gen=16, n_depth=0),
    HardenProbeSpec(probe_id="p128-g32-d256", n_prompt=128, n_gen=32, n_depth=256),
    HardenProbeSpec(probe_id="p32-g16-d512", n_prompt=32, n_gen=16, n_depth=512),
)


@dataclass(frozen=True)
class LinkageCheckResult:
    """Outcome of ``scripts/utils/verify_ggml_linkage.sh`` for one binary."""

    passed: bool
    returncode: int
    binary: str
    expected_root: str
    stdout: str
    stderr: str
    reason: str


@dataclass(frozen=True)
class ArmProbeExecution:
    """Captured execution output for one arm on one probe."""

    arm: str
    probe_id: str
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    rows: tuple[dict[str, Any], ...]
    raw_output_bytes: bytes | None = None
    token_ids: tuple[int, ...] | None = None
    logits: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ProbeComparison:
    """Anchor vs candidate hardened output-hash comparison for one probe."""

    probe_id: str
    n_prompt: int
    n_gen: int
    n_depth: int
    seed: int
    verdict: str
    reason: str
    anchor_output_sha256: str | None
    candidate_output_sha256: str | None
    anchor_hardened_ok: bool
    candidate_hardened_ok: bool
    anchor_input_hashes: tuple[str, ...]
    candidate_input_hashes: tuple[str, ...]
    anchor_output_hashes: tuple[str, ...]
    candidate_output_hashes: tuple[str, ...]


@dataclass(frozen=True)
class E2EHardenOracleResult:
    """Aggregate E2E hardened oracle result across all probes."""

    schema: str
    route: str
    verdict: str
    passed: bool
    reason: str
    seed: int
    reps: int
    anchor_linkage: LinkageCheckResult | None
    candidate_linkage: LinkageCheckResult | None
    probes: tuple[ProbeComparison, ...]
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "route": self.route,
            "verdict": self.verdict,
            "passed": self.passed,
            "reason": self.reason,
            "seed": self.seed,
            "reps": self.reps,
            "anchor_linkage": asdict(self.anchor_linkage) if self.anchor_linkage else None,
            "candidate_linkage": asdict(self.candidate_linkage) if self.candidate_linkage else None,
            "probes": [asdict(item) for item in self.probes],
            "receipt_sha256": self.receipt_sha256,
        }


def build_hardened_llama_bench_argv(
    binary: Path | str,
    model: Path | str,
    probe: HardenProbeSpec,
    *,
    seed: int,
    reps: int = 2,
    n_threads: int = 24,
    n_gpu_layers: int = 0,
    flash_attn: int = 1,
    topology_prefix: Sequence[str] = (),
    extra_args: Sequence[str] = (),
) -> tuple[str, ...]:
    """Construct deterministic ``llama-bench`` argv with ``--autokernel-harden``."""
    probe.validate()
    effective_seed = probe.seed if probe.seed is not None else seed
    if effective_seed < 0:
        raise ValueError("autokernel-harden seed must be >= 0")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    bin_str = str(binary).strip()
    model_str = str(model).strip()
    if not bin_str or not model_str:
        raise ValueError("binary and model paths must be non-empty")

    cmd: list[str] = list(topology_prefix)
    cmd.extend([
        bin_str,
        "-m", model_str,
        "-ngl", str(n_gpu_layers),
        "-t", str(n_threads),
        "-b", str(probe.n_batch),
        "-ub", str(probe.n_ubatch),
        "-p", str(probe.n_prompt),
        "-n", str(probe.n_gen),
        "-d", str(probe.n_depth),
        "-fa", str(flash_attn),
        "-r", str(reps),
        "-o", "json",
        "--autokernel-harden", str(effective_seed),
    ])
    cmd.extend(extra_args)
    return tuple(cmd)


def run_verify_ggml_linkage(
    binary: Path | str,
    expected_root: Path | str | None = None,
    *,
    verifier_path: Path | str = DEFAULT_LINKAGE_VERIFIER,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> LinkageCheckResult:
    """Run ``verify_ggml_linkage.sh`` fail-closed on ``binary`` before any execution."""
    bin_path = Path(binary)
    root_path = Path(expected_root) if expected_root is not None else bin_path.parent
    verifier = Path(verifier_path)

    if not verifier.is_file():
        return LinkageCheckResult(
            passed=False,
            returncode=127,
            binary=str(bin_path),
            expected_root=str(root_path),
            stdout="",
            stderr="",
            reason=f"linkage verifier not found: {verifier}",
        )
    if runner is None and not bin_path.exists():
        return LinkageCheckResult(
            passed=False,
            returncode=1,
            binary=str(bin_path),
            expected_root=str(root_path),
            stdout="",
            stderr="",
            reason=f"target binary does not exist: {bin_path}",
        )

    env = os.environ.copy()
    bin_dir = str(bin_path.parent)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir

    exec_fn = runner or subprocess.run
    try:
        completed = exec_fn(
            ["/bin/bash", str(verifier), str(bin_path), str(root_path)],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return LinkageCheckResult(
            passed=False,
            returncode=1,
            binary=str(bin_path),
            expected_root=str(root_path),
            stdout="",
            stderr="",
            reason=f"linkage check invocation error: {type(exc).__name__}: {exc}",
        )

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    if completed.returncode == 0:
        return LinkageCheckResult(
            passed=True,
            returncode=0,
            binary=str(bin_path),
            expected_root=str(root_path),
            stdout=stdout,
            stderr=stderr,
            reason="verify_ggml_linkage.sh passed",
        )
    if completed.returncode == 2:
        reason = "verify_ggml_linkage.sh returned vacuous/uninspectable check (exit 2)"
    else:
        reason = f"verify_ggml_linkage.sh failed with exit code {completed.returncode}"
    return LinkageCheckResult(
        passed=False,
        returncode=completed.returncode,
        binary=str(bin_path),
        expected_root=str(root_path),
        stdout=stdout,
        stderr=stderr,
        reason=reason,
    )


def _comma_parts(value: Any) -> tuple[str, ...]:
    if not isinstance(value, str) or not value.strip():
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _extract_harden_seed_from_argv(argv: Sequence[str]) -> tuple[bool, int | None, str]:
    tokens = list(argv)
    indices = [idx for idx, tok in enumerate(tokens) if tok == "--autokernel-harden"]
    if not indices:
        return False, None, "--autokernel-harden was not passed in argv"
    idx = indices[-1]
    if idx + 1 >= len(tokens):
        return False, None, "--autokernel-harden is missing its seed argument in argv"
    try:
        parsed = int(tokens[idx + 1])
    except ValueError:
        return False, None, f"--autokernel-harden seed in argv is non-integer: {tokens[idx + 1]!r}"
    if parsed < 0:
        return False, None, f"--autokernel-harden seed in argv is negative: {parsed}"
    return True, parsed, ""


def verify_hardening_active(
    argv: Sequence[str],
    stderr: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_seed: int,
    expected_reps: int,
    expected_ngl: int,
    probe: HardenProbeSpec,
) -> tuple[str, str, Mapping[str, Any] | None]:
    """Verify ``--autokernel-harden`` was active in argv, stderr, and JSON output.

    Returns ``(status, reason, matched_row)`` where ``status`` is one of:
    - ``"ok"``: hardening active and internally consistent
    - ``"replicate_mismatch"``: hardened, but replicate invariance failed
    - ``"hardening_not_active"``: hardening missing, disabled, or rejected
    - ``"unavailable"``: missing/ambiguous probe row
    """
    has_flag, argv_seed, flag_err = _extract_harden_seed_from_argv(argv)
    if not has_flag:
        return "hardening_not_active", flag_err, None
    if argv_seed != expected_seed:
        return (
            "hardening_not_active",
            f"argv --autokernel-harden seed {argv_seed} != expected {expected_seed}",
            None,
        )

    if stderr and _HARDEN_STDERR_ERROR_RE.search(stderr):
        return (
            "hardening_not_active",
            "stderr reported --autokernel-harden rejection or invariant error",
            None,
        )

    matching = [
        row for row in rows
        if isinstance(row, Mapping)
        and row.get("n_prompt") == probe.n_prompt
        and row.get("n_gen") == probe.n_gen
        and row.get("n_depth", 0) == probe.n_depth
        and (row.get("n_gpu_layers") is None or row.get("n_gpu_layers") == expected_ngl)
    ]
    if len(matching) != 1:
        return (
            "unavailable",
            f"expected 1 row for probe {probe.probe_id} "
            f"(p={probe.n_prompt}, n={probe.n_gen}, d={probe.n_depth}), found {len(matching)}",
            None,
        )
    row = matching[0]

    missing_flags = [name for name in HARDENED_RECEIPT_FLAGS if row.get(name) is not True]
    if "autokernel_hardened" in missing_flags:
        return (
            "hardening_not_active",
            "JSON row did not attest autokernel_hardened=True",
            row,
        )

    output_pairs = _comma_parts(row.get("autokernel_output_hashes"))
    if len(output_pairs) != expected_reps:
        return (
            "hardening_not_active",
            f"autokernel_output_hashes has {len(output_pairs)} pair(s), expected {expected_reps}",
            row,
        )
    for pair in output_pairs:
        parts = pair.split("/")
        if len(parts) != 2 or any(not _HEX_RE.fullmatch(part) for part in parts):
            return (
                "hardening_not_active",
                f"malformed autokernel_output_hashes pair {pair!r}",
                row,
            )
        if parts[0] != parts[1]:
            return (
                "replicate_mismatch",
                f"hardened replicate output diverged within pair {pair!r}",
                row,
            )

    if row.get("autokernel_output_invariant") is not True:
        return (
            "replicate_mismatch",
            "autokernel_output_invariant is not True",
            row,
        )

    if missing_flags:
        return (
            "hardening_not_active",
            f"incomplete hardening flags: {', '.join(missing_flags)}",
            row,
        )

    ws_bytes = row.get("autokernel_input_working_set_bytes")
    if not isinstance(ws_bytes, int) or isinstance(ws_bytes, bool) or ws_bytes <= 0:
        return (
            "hardening_not_active",
            "autokernel_input_working_set_bytes must be positive",
            row,
        )

    input_hashes = _comma_parts(row.get("autokernel_input_hashes"))
    if len(input_hashes) != expected_reps or any(not _HEX_RE.fullmatch(h) for h in input_hashes):
        return (
            "hardening_not_active",
            f"autokernel_input_hashes invalid for {expected_reps} reps",
            row,
        )
    if len(set(input_hashes)) != len(input_hashes):
        return (
            "hardening_not_active",
            "autokernel_input_hashes reused across repetitions",
            row,
        )

    for addr_field in ("autokernel_input_addresses", "autokernel_context_addresses"):
        addr_pairs = _comma_parts(row.get(addr_field))
        if len(addr_pairs) != expected_reps:
            return (
                "hardening_not_active",
                f"{addr_field} has {len(addr_pairs)} pair(s), expected {expected_reps}",
                row,
            )
        seen_addrs: set[str] = set()
        for pair in addr_pairs:
            parts = pair.split("/")
            if len(parts) != 2 or parts[0] == parts[1] or any(
                not _HEX_RE.fullmatch(part) for part in parts
            ):
                return (
                    "hardening_not_active",
                    f"{addr_field} contains invalid or non-rotated pair {pair!r}",
                    row,
                )
            if parts[0] in seen_addrs or parts[1] in seen_addrs:
                return (
                    "hardening_not_active",
                    f"{addr_field} reused an address across repetitions",
                    row,
                )
            seen_addrs.update(parts)

    thread_pairs = _comma_parts(row.get("autokernel_thread_set_hashes"))
    if len(thread_pairs) != expected_reps:
        return (
            "hardening_not_active",
            f"autokernel_thread_set_hashes has {len(thread_pairs)} entries, expected {expected_reps}",
            row,
        )
    for entry in thread_pairs:
        parts = entry.split("/")
        if len(parts) != 4 or any(not _HEX_RE.fullmatch(part) for part in parts) or len(set(parts)) != 1:
            return (
                "hardening_not_active",
                f"thread set changed or malformed in {entry!r}",
                row,
            )

    expected_sync = "hip_full_device" if expected_ngl > 0 else "cpu_not_applicable"
    if row.get("autokernel_device_sync_mode") != expected_sync:
        return (
            "hardening_not_active",
            f"autokernel_device_sync_mode={row.get('autokernel_device_sync_mode')!r} "
            f"!= {expected_sync!r}",
            row,
        )

    return "ok", "hardening active and verified", row


def compute_e2e_output_sha256(
    row: Mapping[str, Any],
    *,
    raw_output_bytes: bytes | None = None,
    token_ids: Sequence[int] | None = None,
    logits: Sequence[float] | None = None,
) -> str:
    """Compute canonical SHA-256 digest over hardened output hashes and optional payloads."""
    hasher = hashlib.sha256()
    payload: dict[str, Any] = {
        "n_prompt": row.get("n_prompt"),
        "n_gen": row.get("n_gen"),
        "n_depth": row.get("n_depth", 0),
        "autokernel_output_hashes": list(_comma_parts(row.get("autokernel_output_hashes"))),
    }
    if token_ids is not None:
        payload["token_ids"] = [int(tok) for tok in token_ids]
    hasher.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if logits is not None:
        hasher.update(b"\x00LOGITS\x00")
        hasher.update(struct.pack(f"<{len(logits)}d", *(float(x) for x in logits)))
    if raw_output_bytes is not None:
        hasher.update(b"\x00BYTES\x00")
        hasher.update(raw_output_bytes)
    return hasher.hexdigest()


def parse_llama_bench_json_output(stdout: str) -> tuple[dict[str, Any], ...]:
    """Parse ``llama-bench -o json`` stdout strictly; raises ValueError on bad JSON."""
    text = (stdout or "").strip()
    if not text:
        raise ValueError("empty llama-bench JSON stdout")
    parsed = json.loads(text)
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError("llama-bench JSON output must be a list of objects")
    return tuple(parsed)


def subprocess_probe_executor(
    arm: str,
    binary: Path,
    model: Path,
    probe: HardenProbeSpec,
    *,
    seed: int,
    reps: int,
    n_threads: int,
    n_gpu_layers: int,
    flash_attn: int,
    topology_prefix: Sequence[str] = (),
    extra_args: Sequence[str] = (),
    timeout_s: int = 1800,
) -> ArmProbeExecution:
    """Default subprocess executor for a single ``llama-bench --autokernel-harden`` probe."""
    argv = build_hardened_llama_bench_argv(
        binary,
        model,
        probe,
        seed=seed,
        reps=reps,
        n_threads=n_threads,
        n_gpu_layers=n_gpu_layers,
        flash_attn=flash_attn,
        topology_prefix=topology_prefix,
        extra_args=extra_args,
    )
    env = os.environ.copy()
    bin_dir = str(Path(binary).parent)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir

    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
        check=False,
    )
    rows: tuple[dict[str, Any], ...] = ()
    if completed.returncode == 0:
        rows = parse_llama_bench_json_output(completed.stdout)
    return ArmProbeExecution(
        arm=arm,
        probe_id=probe.probe_id,
        argv=argv,
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        rows=rows,
    )


def evaluate_e2e_harden_oracle(
    *,
    route: str,
    anchor_binary: Path | str,
    candidate_binary: Path | str,
    model: Path | str,
    probes: Sequence[HardenProbeSpec] = DEFAULT_SCHEDULING_PROBES,
    seed: int = 20261201,
    reps: int = 2,
    n_threads: int = 24,
    n_gpu_layers: int = 0,
    flash_attn: int = 1,
    anchor_root: Path | str | None = None,
    candidate_root: Path | str | None = None,
    linkage_verifier: Path | str = DEFAULT_LINKAGE_VERIFIER,
    linkage_fn: Callable[..., LinkageCheckResult] | None = None,
    probe_executor: Callable[..., ArmProbeExecution] | None = None,
    require_scheduling_route: bool = True,
) -> E2EHardenOracleResult:
    """Evaluate anchor vs candidate hardened E2E output-hash identity across probes."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if require_scheduling_route and route not in SCHEDULING_ONLY_ROUTES:
        raise ValueError(
            f"route {route!r} is not an admitted scheduling-only route "
            f"({sorted(SCHEDULING_ONLY_ROUTES)})"
        )

    probe_tuple = tuple(probes)
    if not probe_tuple:
        result = E2EHardenOracleResult(
            schema=ORACLE_SCHEMA,
            route=route,
            verdict=VERDICT_UNAVAILABLE,
            passed=False,
            reason="probe set is empty; cannot establish E2E correctness",
            seed=seed,
            reps=reps,
            anchor_linkage=None,
            candidate_linkage=None,
            probes=(),
            receipt_sha256="",
        )
        return _with_digest(result)

    for probe in probe_tuple:
        probe.validate()

    check_linkage = linkage_fn or run_verify_ggml_linkage
    anchor_bin_path = Path(anchor_binary)
    candidate_bin_path = Path(candidate_binary)
    anchor_link = check_linkage(
        anchor_bin_path, anchor_root or anchor_bin_path.parent, verifier_path=linkage_verifier
    )
    candidate_link = check_linkage(
        candidate_bin_path, candidate_root or candidate_bin_path.parent, verifier_path=linkage_verifier
    )
    if not anchor_link.passed or not candidate_link.passed:
        reasons = []
        if not anchor_link.passed:
            reasons.append(f"anchor linkage failed: {anchor_link.reason}")
        if not candidate_link.passed:
            reasons.append(f"candidate linkage failed: {candidate_link.reason}")
        result = E2EHardenOracleResult(
            schema=ORACLE_SCHEMA,
            route=route,
            verdict=VERDICT_LINKAGE_FAILED,
            passed=False,
            reason="; ".join(reasons),
            seed=seed,
            reps=reps,
            anchor_linkage=anchor_link,
            candidate_linkage=candidate_link,
            probes=(),
            receipt_sha256="",
        )
        return _with_digest(result)

    exec_probe = probe_executor or subprocess_probe_executor
    model_path = Path(model)
    comparisons: list[ProbeComparison] = []

    for idx, probe in enumerate(probe_tuple):
        probe_seed = probe.seed if probe.seed is not None else (seed + idx)
        anchor_exec = _run_probe_safe(
            exec_probe,
            arm="anchor",
            binary=anchor_bin_path,
            model=model_path,
            probe=probe,
            seed=probe_seed,
            reps=reps,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
        )
        candidate_exec = _run_probe_safe(
            exec_probe,
            arm="candidate",
            binary=candidate_bin_path,
            model=model_path,
            probe=probe,
            seed=probe_seed,
            reps=reps,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
        )
        comparisons.append(
            _compare_probe_executions(
                probe=probe,
                probe_seed=probe_seed,
                reps=reps,
                n_gpu_layers=n_gpu_layers,
                anchor_exec=anchor_exec,
                candidate_exec=candidate_exec,
            )
        )

    verdict, reason = _aggregate_verdict(comparisons)
    result = E2EHardenOracleResult(
        schema=ORACLE_SCHEMA,
        route=route,
        verdict=verdict,
        passed=(verdict == VERDICT_PASS),
        reason=reason,
        seed=seed,
        reps=reps,
        anchor_linkage=anchor_link,
        candidate_linkage=candidate_link,
        probes=tuple(comparisons),
        receipt_sha256="",
    )
    return _with_digest(result)


def _run_probe_safe(
    exec_probe: Callable[..., ArmProbeExecution],
    *,
    arm: str,
    binary: Path,
    model: Path,
    probe: HardenProbeSpec,
    seed: int,
    reps: int,
    n_threads: int,
    n_gpu_layers: int,
    flash_attn: int,
) -> ArmProbeExecution | str:
    try:
        return exec_probe(
            arm=arm,
            binary=binary,
            model=model,
            probe=probe,
            seed=seed,
            reps=reps,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
        )
    except Exception as exc:
        return f"{arm} probe {probe.probe_id} execution error: {type(exc).__name__}: {exc}"


def _compare_probe_executions(
    *,
    probe: HardenProbeSpec,
    probe_seed: int,
    reps: int,
    n_gpu_layers: int,
    anchor_exec: ArmProbeExecution | str,
    candidate_exec: ArmProbeExecution | str,
) -> ProbeComparison:
    if isinstance(anchor_exec, str) or isinstance(candidate_exec, str):
        err = anchor_exec if isinstance(anchor_exec, str) else candidate_exec
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=VERDICT_UNAVAILABLE,
            reason=str(err),
            anchor_output_sha256=None,
            candidate_output_sha256=None,
            anchor_hardened_ok=False,
            candidate_hardened_ok=False,
            anchor_input_hashes=(),
            candidate_input_hashes=(),
            anchor_output_hashes=(),
            candidate_output_hashes=(),
        )

    if anchor_exec.returncode != 0:
        status = (
            VERDICT_HARDENING_NOT_ACTIVE
            if _HARDEN_STDERR_ERROR_RE.search(anchor_exec.stderr or "")
            else VERDICT_UNAVAILABLE
        )
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=status,
            reason=f"anchor exited {anchor_exec.returncode}",
            anchor_output_sha256=None,
            candidate_output_sha256=None,
            anchor_hardened_ok=False,
            candidate_hardened_ok=False,
            anchor_input_hashes=(),
            candidate_input_hashes=(),
            anchor_output_hashes=(),
            candidate_output_hashes=(),
        )

    if candidate_exec.returncode != 0:
        status = (
            VERDICT_HARDENING_NOT_ACTIVE
            if _HARDEN_STDERR_ERROR_RE.search(candidate_exec.stderr or "")
            else VERDICT_UNAVAILABLE
        )
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=status,
            reason=f"candidate exited {candidate_exec.returncode}",
            anchor_output_sha256=None,
            candidate_output_sha256=None,
            anchor_hardened_ok=False,
            candidate_hardened_ok=False,
            anchor_input_hashes=(),
            candidate_input_hashes=(),
            anchor_output_hashes=(),
            candidate_output_hashes=(),
        )

    a_status, a_reason, a_row = verify_hardening_active(
        anchor_exec.argv,
        anchor_exec.stderr,
        anchor_exec.rows,
        expected_seed=probe_seed,
        expected_reps=reps,
        expected_ngl=n_gpu_layers,
        probe=probe,
    )
    c_status, c_reason, c_row = verify_hardening_active(
        candidate_exec.argv,
        candidate_exec.stderr,
        candidate_exec.rows,
        expected_seed=probe_seed,
        expected_reps=reps,
        expected_ngl=n_gpu_layers,
        probe=probe,
    )

    a_in = _comma_parts(a_row.get("autokernel_input_hashes")) if a_row else ()
    c_in = _comma_parts(c_row.get("autokernel_input_hashes")) if c_row else ()
    a_out = _comma_parts(a_row.get("autokernel_output_hashes")) if a_row else ()
    c_out = _comma_parts(c_row.get("autokernel_output_hashes")) if c_row else ()
    a_sha = (
        compute_e2e_output_sha256(
            a_row,
            raw_output_bytes=anchor_exec.raw_output_bytes,
            token_ids=anchor_exec.token_ids,
            logits=anchor_exec.logits,
        )
        if a_row is not None
        else None
    )
    c_sha = (
        compute_e2e_output_sha256(
            c_row,
            raw_output_bytes=candidate_exec.raw_output_bytes,
            token_ids=candidate_exec.token_ids,
            logits=candidate_exec.logits,
        )
        if c_row is not None
        else None
    )

    if a_status != "ok":
        verdict = VERDICT_HARDENING_NOT_ACTIVE if a_status == "hardening_not_active" else VERDICT_UNAVAILABLE
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=verdict,
            reason=f"anchor hardening/invariance failure: {a_reason}",
            anchor_output_sha256=a_sha,
            candidate_output_sha256=c_sha,
            anchor_hardened_ok=False,
            candidate_hardened_ok=(c_status == "ok"),
            anchor_input_hashes=a_in,
            candidate_input_hashes=c_in,
            anchor_output_hashes=a_out,
            candidate_output_hashes=c_out,
        )

    if c_status == "replicate_mismatch":
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=VERDICT_WALK_DEFECT,
            reason=f"candidate hardened replicate invariance failure: {c_reason}",
            anchor_output_sha256=a_sha,
            candidate_output_sha256=c_sha,
            anchor_hardened_ok=True,
            candidate_hardened_ok=False,
            anchor_input_hashes=a_in,
            candidate_input_hashes=c_in,
            anchor_output_hashes=a_out,
            candidate_output_hashes=c_out,
        )

    if c_status != "ok":
        verdict = VERDICT_HARDENING_NOT_ACTIVE if c_status == "hardening_not_active" else VERDICT_UNAVAILABLE
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=verdict,
            reason=f"candidate hardening verification failed: {c_reason}",
            anchor_output_sha256=a_sha,
            candidate_output_sha256=c_sha,
            anchor_hardened_ok=True,
            candidate_hardened_ok=False,
            anchor_input_hashes=a_in,
            candidate_input_hashes=c_in,
            anchor_output_hashes=a_out,
            candidate_output_hashes=c_out,
        )

    if a_in != c_in:
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=VERDICT_HARDENING_NOT_ACTIVE,
            reason="anchor and candidate autokernel_input_hashes differ; input parity broken",
            anchor_output_sha256=a_sha,
            candidate_output_sha256=c_sha,
            anchor_hardened_ok=True,
            candidate_hardened_ok=True,
            anchor_input_hashes=a_in,
            candidate_input_hashes=c_in,
            anchor_output_hashes=a_out,
            candidate_output_hashes=c_out,
        )

    if a_sha != c_sha or a_out != c_out:
        return ProbeComparison(
            probe_id=probe.probe_id,
            n_prompt=probe.n_prompt,
            n_gen=probe.n_gen,
            n_depth=probe.n_depth,
            seed=probe_seed,
            verdict=VERDICT_WALK_DEFECT,
            reason=(
                f"anchor vs candidate --autokernel-harden output SHA-256 diverged "
                f"(anchor={a_sha}, candidate={c_sha})"
            ),
            anchor_output_sha256=a_sha,
            candidate_output_sha256=c_sha,
            anchor_hardened_ok=True,
            candidate_hardened_ok=True,
            anchor_input_hashes=a_in,
            candidate_input_hashes=c_in,
            anchor_output_hashes=a_out,
            candidate_output_hashes=c_out,
        )

    return ProbeComparison(
        probe_id=probe.probe_id,
        n_prompt=probe.n_prompt,
        n_gen=probe.n_gen,
        n_depth=probe.n_depth,
        seed=probe_seed,
        verdict=VERDICT_PASS,
        reason="anchor and candidate hardened output SHA-256 matched bit-exact",
        anchor_output_sha256=a_sha,
        candidate_output_sha256=c_sha,
        anchor_hardened_ok=True,
        candidate_hardened_ok=True,
        anchor_input_hashes=a_in,
        candidate_input_hashes=c_in,
        anchor_output_hashes=a_out,
        candidate_output_hashes=c_out,
    )


def _aggregate_verdict(comparisons: Sequence[ProbeComparison]) -> tuple[str, str]:
    walk_defects = [c for c in comparisons if c.verdict == VERDICT_WALK_DEFECT]
    if walk_defects:
        first = walk_defects[0]
        return (
            VERDICT_WALK_DEFECT,
            f"{len(walk_defects)}/{len(comparisons)} probe(s) detected walk defect "
            f"(first: {first.probe_id}: {first.reason})",
        )
    not_active = [c for c in comparisons if c.verdict == VERDICT_HARDENING_NOT_ACTIVE]
    if not_active:
        first = not_active[0]
        return (
            VERDICT_HARDENING_NOT_ACTIVE,
            f"{len(not_active)}/{len(comparisons)} probe(s) failed hardening verification "
            f"(first: {first.probe_id}: {first.reason})",
        )
    unavailable = [c for c in comparisons if c.verdict == VERDICT_UNAVAILABLE]
    if unavailable:
        first = unavailable[0]
        return (
            VERDICT_UNAVAILABLE,
            f"{len(unavailable)}/{len(comparisons)} probe(s) unavailable "
            f"(first: {first.probe_id}: {first.reason})",
        )
    return (
        VERDICT_PASS,
        f"all {len(comparisons)}/{len(comparisons)} hardened probes matched anchor bit-exact",
    )


def _with_digest(result: E2EHardenOracleResult) -> E2EHardenOracleResult:
    body = result.to_dict()
    body.pop("receipt_sha256", None)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return E2EHardenOracleResult(
        schema=result.schema,
        route=result.route,
        verdict=result.verdict,
        passed=result.passed,
        reason=result.reason,
        seed=result.seed,
        reps=result.reps,
        anchor_linkage=result.anchor_linkage,
        candidate_linkage=result.candidate_linkage,
        probes=result.probes,
        receipt_sha256=digest,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E2E --autokernel-harden oracle for scheduling routes")
    parser.add_argument("--route", default="cpu_graph_sync", choices=sorted(SCHEDULING_ONLY_ROUTES))
    parser.add_argument("--anchor-bin", required=True)
    parser.add_argument("--candidate-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = evaluate_e2e_harden_oracle(
        route=args.route,
        anchor_binary=args.anchor_bin,
        candidate_binary=args.candidate_bin,
        model=args.model,
        seed=args.seed,
        reps=args.reps,
        n_threads=args.threads,
        n_gpu_layers=args.ngl,
    )
    payload = json.dumps(result.to_dict(), indent=2, sort_keys=True)
    if args.output_json:
        Path(args.output_json).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if result.passed else 1


__all__ = [
    "ArmProbeExecution",
    "DEFAULT_LINKAGE_VERIFIER",
    "DEFAULT_SCHEDULING_PROBES",
    "E2EHardenOracleResult",
    "HARDENED_RECEIPT_FLAGS",
    "HardenProbeSpec",
    "LinkageCheckResult",
    "ORACLE_SCHEMA",
    "ProbeComparison",
    "SCHEDULING_ONLY_ROUTES",
    "VERDICT_HARDENING_NOT_ACTIVE",
    "VERDICT_LINKAGE_FAILED",
    "VERDICT_PASS",
    "VERDICT_UNAVAILABLE",
    "VERDICT_WALK_DEFECT",
    "build_hardened_llama_bench_argv",
    "compute_e2e_output_sha256",
    "evaluate_e2e_harden_oracle",
    "main",
    "parse_llama_bench_json_output",
    "run_verify_ggml_linkage",
    "subprocess_probe_executor",
    "verify_hardening_active",
]

if __name__ == "__main__":
    sys.exit(main())
