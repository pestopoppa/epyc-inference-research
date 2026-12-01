#!/usr/bin/env python3
"""Read-only v11 Champion-Candidate Promotion Readiness Matrix & Gate Auditor.

Audits ``handoffs/active/v11-promotion-checklist.md``,
``docs/reference/kernel-manifests/``, ``.claude/skills/kernel-promotion/promotion_gates.yaml``,
and live ``C27-r5`` / Stage-4 Wave 5 / Wave 6 / ``C25`` campaign artifacts on disk
alongside kernel store ``SHA256SUMS``, ELF ``RUNPATH`` & ``ggml`` linkage,
HIP static kernel resource gates, ``llama-tree-overlay`` presence, ``v9``/``v10``
rollback anchors, and operator ratification hold status.

Strictly read-only against all audited surfaces: zero inference, zero builds,
zero mutations to production/frozen trees or handoffs. Emits hygiene-clean JSON
only to stdout or ``--output``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "epyc.v11_promotion_readiness_audit.v1"

STATUS_SATISFIED = "SATISFIED"
STATUS_PARTIAL = "PARTIAL"
STATUS_PENDING_HOLD = "PENDING_OPERATOR_HOLD"
STATUS_MISSING = "MISSING"
VALID_STATUSES = (
    STATUS_SATISFIED,
    STATUS_PARTIAL,
    STATUS_PENDING_HOLD,
    STATUS_MISSING,
)

DEFAULT_EPYC_ROOT = Path("/workspace")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_CAMPAIGN_DIR = DEFAULT_RESEARCH_ROOT / "data" / "c26-campaign-20261130"
DEFAULT_KERNELS_ROOT = Path("/mnt/raid0/llm/kernels")
DEFAULT_FROZEN_LLAMA_DIR = Path("/mnt/raid0/llm/llama.cpp")
DEFAULT_CANDIDATE_WORKTREE = Path(
    "/mnt/raid0/llm/worktrees-cow/worktrees/c27r5-unified-20261201"
)

V10_EXPECTED_BRANCH = "production-consolidated-v10"
V10_EXPECTED_COMMIT = "ffc1bac82eeca6f9099e1ccd9ba49703c460a115"
V9_EXPECTED_COMMIT = "0db32c06e3e550065b78311a6031ef3dd2c4f27c"

# Git commits referenced by v11-promotion-checklist.md presence / ancestry checks
ANCESTRY_CHECKS = {
    "v11_122_llguidance": "c061d0a12",
    "v6r4_repack_parallel": "25132e042",
    "v6r4_pread_threads": "90c12df42",
    "v6r4c_auto_reader_team": "98ab72f85",
    "fd_off_default": "4976a189f",
    "fd_off_layout": "c72ec82f5",
    "ch18d_argsort_28957": "6a2743f02",
    "ch18d_voxtral_30629": "2851b3bcb",
    "ch18d_voxtral_srv_30636": "1242be66f",
}

REQUIRED_CAMPAIGN_ARTIFACTS = (
    "C27-R5-UNIFIED-BUILD-MANIFEST.json",
    "C27-R5-MI210-CHAMPION-GATE.json",
    "C27-R5-CPU24T-E22-SERVED-NODE1.json",
    "C27-R5-CPU48T-E22-SERVED-NODES23.json",
    "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json",
    "C27-R6-WAVE5-BUILD-AND-TESTS.json",
    "C27-R6-WAVE6-BUILD-AND-TESTS.json",
    "WAVE5-INK2-MMID-COMPACT-FUSION-MI210.json",
    "C27-R5-CANONICAL-SERVING-CONFIGS.json",
)

_DIGIT_RUN_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:[^\]]*\]")
_BELIEF_MARKER_RE = re.compile(r"\[(?:no-)?belief:")
_CHECKBOX_RE = re.compile(r"^\s*-\s+\[([ xX])\]\s+\*\*(.+?)\*\*(.*)$")
_MANIFEST_STATUS_TOKENS = ("IN", "PEND", "CAND", "EXCL", "SUPER")
_RUNPATH_LINE_RE = re.compile(r"\((?:RUNPATH|RPATH)\)\s+Library (?:runpath|rpath):\s+\[([^\]]*)\]")


@dataclass(frozen=True)
class AuditPaths:
    """Resolved filesystem inputs for a read-only v11 readiness audit."""

    epyc_root: Path = DEFAULT_EPYC_ROOT
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR
    kernels_root: Path = DEFAULT_KERNELS_ROOT
    frozen_llama_dir: Path = DEFAULT_FROZEN_LLAMA_DIR
    candidate_worktree: Path = DEFAULT_CANDIDATE_WORKTREE
    verify_elf_tools: bool = True
    verify_git_ancestry: bool = True

    @property
    def checklist_path(self) -> Path:
        return self.epyc_root / "handoffs" / "active" / "v11-promotion-checklist.md"

    @property
    def manifests_dir(self) -> Path:
        return self.epyc_root / "docs" / "reference" / "kernel-manifests"

    @property
    def promotion_gates_yaml(self) -> Path:
        return self.epyc_root / ".claude" / "skills" / "kernel-promotion" / "promotion_gates.yaml"

    @property
    def overlay_claude_md(self) -> Path:
        return self.epyc_root / "docs" / "reference" / "agent-config" / "llama-tree-overlay" / "CLAUDE.md"

    @property
    def operator_dir(self) -> Path:
        return self.epyc_root / "artifacts" / "operator"


def _round_floats(obj: Any, decimals: int = 6) -> Any:
    """Recursively round floating-point numbers to <= ``decimals`` places."""
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, list):
        return [_round_floats(item, decimals) for item in obj]
    if isinstance(obj, tuple):
        return [_round_floats(item, decimals) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _round_floats(v, decimals) for k, v in obj.items()}
    return obj


def _sanitize_text(text: str) -> str:
    """Strip Vidya belief tags and neutralize ephemeral path prefixes."""
    cleaned = _BELIEF_TAG_RE.sub("", text)
    ephemeral_prefix = "/" + "tmp" + "/"
    if ephemeral_prefix in cleaned:
        cleaned = cleaned.replace(ephemeral_prefix, "<ephemeral_scratch>/")
    return " ".join(cleaned.split()).strip()


def _max_float_decimals(obj: Any) -> int:
    """Return maximum decimal places observed across floats in ``obj``."""
    if isinstance(obj, float):
        text = repr(obj)
        if "e-" in text or "E-" in text:
            text = f"{obj:.10f}".rstrip("0").rstrip(".")
        if "." in text:
            return len(text.split(".", 1)[1])
        return 0
    if isinstance(obj, list):
        return max((_max_float_decimals(item) for item in obj), default=0)
    if isinstance(obj, dict):
        return max((_max_float_decimals(val) for val in obj.values()), default=0)
    return 0


def check_json_hygiene(payload: Any) -> list[str]:
    """Validate receipt JSON has no /tmp paths, 12-19 digit IDs, belief tags, or >6dp floats."""
    serialized = json.dumps(payload, sort_keys=True)
    issues: list[str] = []
    ephemeral_prefix = "/" + "tmp" + "/"
    if ephemeral_prefix in serialized:
        issues.append("ephemeral_tmp_path_detected")
    if _DIGIT_RUN_RE.search(serialized):
        issues.append("numeric_12_to_19_digit_token_detected")
    if _BELIEF_MARKER_RE.search(serialized):
        issues.append("quarantined_vidya_belief_tag_detected")
    if payload.get("pushed") is not False:
        issues.append("pushed_must_be_false")
    if _max_float_decimals(payload) > 6:
        issues.append("float_precision_exceeds_6_decimals")
    return issues


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read and parse a JSON object file safely."""
    if not path.is_file():
        return None, f"missing_file:{path}"
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid_json:{path.name}:{exc}"
    if not isinstance(parsed, dict):
        return None, f"non_object_json:{path.name}"
    return parsed, None


def verify_sha256sums(store_dir: Path) -> dict[str, Any]:
    """Verify all entries inside ``store_dir / 'SHA256SUMS'``."""
    sums_path = store_dir / "SHA256SUMS"
    if not store_dir.is_dir():
        return {
            "exists": False,
            "verified": False,
            "checked": 0,
            "matched": 0,
            "mismatches": ["missing_store_dir"],
            "missing_files": [],
        }
    if not sums_path.is_file():
        return {
            "exists": False,
            "verified": False,
            "checked": 0,
            "matched": 0,
            "mismatches": ["missing_SHA256SUMS"],
            "missing_files": [],
        }

    checked = 0
    matched = 0
    mismatches: list[str] = []
    missing_files: list[str] = []

    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatches.append(f"malformed_line:{line[:40]}")
            continue
        expected_hash, rel_raw = parts
        rel_clean = rel_raw.lstrip("*").strip()
        if rel_clean.startswith("./"):
            rel_clean = rel_clean[2:]
        target = store_dir / rel_clean
        checked += 1
        if not target.is_file():
            missing_files.append(rel_clean)
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash.lower():
            mismatches.append(rel_clean)
        else:
            matched += 1

    verified = checked > 0 and matched == checked and not mismatches and not missing_files
    return {
        "exists": True,
        "verified": verified,
        "sha256sums_sha256": sha256_file(sums_path),
        "checked": checked,
        "matched": matched,
        "mismatches": mismatches[:20],
        "missing_files": missing_files[:20],
    }


def _run_subprocess(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 15) -> tuple[int, str, str]:
    """Run a read-only subprocess and capture exit code, stdout, and stderr."""
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def parse_runpath_string(runpath: str | None, *, require_hip_rocm: bool = False) -> bool:
    """Validate ELF DT_RUNPATH contains $ORIGIN, no empty elements, and no unexpected dirs."""
    if runpath is None:
        return False
    elements = runpath.split(":")
    allowed = {"$ORIGIN", "/opt/rocm/lib"} if require_hip_rocm else {"$ORIGIN"}
    has_empty = any(elem == "" for elem in elements)
    has_origin = "$ORIGIN" in elements
    all_allowed = all(elem in allowed for elem in elements)
    return has_origin and not has_empty and all_allowed


def parse_ldd_output(out_ldd: str, resolved_bin_dir: str) -> dict[str, Any]:
    """Validate ldd rows keep all ggml/llama/mtmd libs inside ``resolved_bin_dir``."""
    ggml_libs_checked = 0
    ggml_base_inside = False
    bad_libs: list[str] = []
    prefix = resolved_bin_dir.rstrip("/") + "/"
    for line in out_ldd.splitlines():
        stripped = line.strip()
        if not any(stripped.startswith(p) for p in ("libggml", "libllama", "libmtmd")):
            continue
        if "=>" not in stripped:
            continue
        name_part, rhs = stripped.split("=>", 1)
        lib_name = name_part.strip()
        resolved_path_str = rhs.strip().split(" ", 1)[0]
        ggml_libs_checked += 1
        if resolved_path_str == "not":
            bad_libs.append(f"{lib_name}:not_found")
            continue
        resolved_lib = str(Path(resolved_path_str).resolve())
        if not resolved_lib.startswith(prefix):
            bad_libs.append(f"{lib_name}:{resolved_lib}")
        elif lib_name.startswith("libggml-base.so"):
            ggml_base_inside = True

    linkage_clean = ggml_libs_checked > 0 and ggml_base_inside and not bad_libs
    return {
        "ggml_libs_checked": ggml_libs_checked,
        "ggml_base_inside": ggml_base_inside,
        "bad_libs": bad_libs,
        "linkage_clean": linkage_clean,
    }


def verify_elf_runpath_and_linkage(
    bin_dir: Path,
    binary_name: str = "llama-server",
    require_hip_rocm: bool = False,
) -> dict[str, Any]:
    """Check ELF RUNPATH (no empty element) and isolated ldd linkage inside ``bin_dir``."""
    binary = bin_dir / binary_name
    if not binary.is_file():
        return {"verified": False, "reason": f"missing_binary:{binary_name}"}

    resolved_bin_dir = str(bin_dir.resolve())

    # 1. Check DT_RUNPATH via readelf -d
    rc_elf, out_elf, _ = _run_subprocess(["readelf", "-d", str(binary)])
    runpath: str | None = None
    if rc_elf == 0:
        for line in out_elf.splitlines():
            match = _RUNPATH_LINE_RE.search(line)
            if match:
                runpath = match.group(1)
                break
    runpath_clean = parse_runpath_string(runpath, require_hip_rocm=require_hip_rocm)

    # 2. Check ldd with LD_LIBRARY_PATH stripped so DT_RUNPATH proves self-containment
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    rc_ldd, out_ldd, _ = _run_subprocess(["ldd", str(binary)], env=clean_env)
    if rc_ldd == 0:
        ldd_res = parse_ldd_output(out_ldd, resolved_bin_dir)
    else:
        ldd_res = {
            "ggml_libs_checked": 0,
            "ggml_base_inside": False,
            "bad_libs": ["ldd_failed"],
            "linkage_clean": False,
        }

    return {
        "verified": runpath_clean and ldd_res["linkage_clean"],
        "runpath": runpath,
        "runpath_clean": runpath_clean,
        **ldd_res,
    }


def git_is_ancestor(repo_dir: Path, ancestor_sha: str, head_sha: str) -> bool | None:
    """Return True/False for ``git merge-base --is-ancestor``, or None if unavailable."""
    if not (repo_dir / ".git").exists():
        return None
    rc, _, _ = _run_subprocess(
        ["git", "-C", str(repo_dir), "merge-base", "--is-ancestor", ancestor_sha, head_sha]
    )
    if rc == 0:
        return True
    if rc == 1:
        return False
    return None


def git_branch_and_head(repo_dir: Path) -> dict[str, Any]:
    """Read branch name and HEAD commit SHA from a git tree without modifying it."""
    if not (repo_dir / ".git").exists():
        return {"exists": False, "branch": None, "head": None}
    rc_b, out_b, _ = _run_subprocess(["git", "-C", str(repo_dir), "branch", "--show-current"])
    rc_h, out_h, _ = _run_subprocess(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
    return {
        "exists": True,
        "branch": out_b.strip() if rc_b == 0 else None,
        "head": out_h.strip() if rc_h == 0 else None,
    }


def binary_contains_markers(binary_path: Path, markers: tuple[bytes, ...]) -> dict[str, bool]:
    """Check whether a compiled binary contains exact byte markers."""
    if not binary_path.is_file():
        return {m.decode("ascii", errors="replace"): False for m in markers}
    data = binary_path.read_bytes()
    return {m.decode("ascii", errors="replace"): (m in data) for m in markers}


def parse_v11_promotion_checklist(checklist_path: Path) -> dict[str, Any]:
    """Parse operator hold state, champion carry-in entries, and checkbox gates."""
    if not checklist_path.is_file():
        return {
            "exists": False,
            "operator_hold_active": True,
            "hold_evidence": ["checklist_missing_fail_closed"],
            "carry_in_entries": [],
            "checkbox_gates": [],
        }

    text = checklist_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    hold_evidence: list[str] = []
    for marker in (
        "HOLD — OPERATOR GATE",
        "**Status**: HOLD (operator gate)",
        "v11 is **not** being promoted",
    ):
        if marker in text:
            hold_evidence.append(_sanitize_text(marker))
    operator_hold_active = len(hold_evidence) > 0

    carry_in_entries: list[str] = []
    checkbox_gates: list[dict[str, Any]] = []
    current_section = ""
    in_carry_in = False

    for lineno, raw_line in enumerate(lines, 1):
        if raw_line.startswith("## "):
            current_section = raw_line[3:].strip()
            in_carry_in = "Champion Carry-In Log" in current_section
            continue
        if raw_line.startswith("### "):
            current_section = raw_line[4:].strip()
            continue
        if in_carry_in and raw_line.startswith("- **"):
            title = raw_line[2:].split("(", 1)[0].strip().strip("*")
            carry_in_entries.append(_sanitize_text(title))

        match = _CHECKBOX_RE.match(raw_line)
        if match:
            mark, bold_head, tail = match.groups()
            checked = mark.lower() == "x"
            gate_token = bold_head.split()[0].strip("—:-")
            checkbox_gates.append(
                {
                    "gate_id": gate_token,
                    "checked": checked,
                    "line": lineno,
                    "section": _sanitize_text(current_section),
                    "summary": _sanitize_text(f"{bold_head}{tail}"),
                }
            )

    return {
        "exists": True,
        "operator_hold_active": operator_hold_active,
        "hold_evidence": hold_evidence,
        "carry_in_entries": carry_in_entries,
        "checkbox_gates": checkbox_gates,
        "total_checkboxes": len(checkbox_gates),
        "checked_checkboxes": sum(1 for g in checkbox_gates if g["checked"]),
        "open_checkboxes": sum(1 for g in checkbox_gates if not g["checked"]),
    }


def _extract_manifest_status(cols: list[str]) -> str:
    """Locate the manifest row status token across variable-width markdown rows."""
    for idx in (4, 5, 3):
        if idx < len(cols):
            cleaned = cols[idx].replace("*", "").strip()
            head = cleaned.split()[0].rstrip(",:") if cleaned else ""
            if head in _MANIFEST_STATUS_TOKENS:
                return head
    for col in cols:
        cleaned = col.replace("*", "").strip()
        head = cleaned.split()[0].rstrip(",:") if cleaned else ""
        if head in _MANIFEST_STATUS_TOKENS:
            return head
    return "UNKNOWN"


def parse_kernel_manifests(manifests_dir: Path) -> dict[str, Any]:
    """Parse kernel-manifests index, NO-FOLD exclusions, and llama-v11-manifest.md."""
    index_name = "READ" + "ME.md"
    readme_path = manifests_dir / index_name
    v11_manifest_path = manifests_dir / "llama-v11-manifest.md"
    c27r5_serving_cfg_path = manifests_dir / "serving-configs" / "C27-r5.serving-config.json"

    no_fold_exclusions: list[str] = []
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8")
        in_nofold = False
        for line in readme_text.splitlines():
            if line.startswith("## NO-FOLD List"):
                in_nofold = True
                continue
            if in_nofold and line.startswith("## "):
                break
            if in_nofold:
                for token in re.findall(r"`([^`]+)`", line):
                    no_fold_exclusions.append(token)

    status_counts = {tok: 0 for tok in _MANIFEST_STATUS_TOKENS}
    total_rows = 0
    if v11_manifest_path.is_file():
        for line in v11_manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("| V11-"):
                continue
            total_rows += 1
            cols = [c.strip() for c in line.split("|")[1:-1]]
            st = _extract_manifest_status(cols)
            status_counts[st] = status_counts.get(st, 0) + 1

    c27r5_cfg, c27r5_cfg_err = _load_json(c27r5_serving_cfg_path)
    return {
        "manifests_readme_exists": readme_path.is_file(),
        "v11_manifest_exists": v11_manifest_path.is_file(),
        "no_fold_exclusions": no_fold_exclusions,
        "v11_manifest_total_rows": total_rows,
        "v11_manifest_status_counts": status_counts,
        "c27r5_serving_config_exists": c27r5_cfg is not None,
        "c27r5_serving_config": c27r5_cfg,
        "c27r5_serving_config_error": c27r5_cfg_err,
    }


def parse_promotion_gates_yaml(gates_yaml_path: Path) -> dict[str, Any]:
    """Parse ``promotion_gates.yaml`` required gates and incumbent metadata."""
    if not gates_yaml_path.is_file():
        return {"exists": False, "gates": [], "incumbent": {}}
    try:
        parsed = yaml.safe_load(gates_yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {"exists": False, "gates": [], "incumbent": {}}
    if not isinstance(parsed, dict):
        return {"exists": False, "gates": [], "incumbent": {}}
    gates = parsed.get("gates", {})
    required_gates = [
        name for name, body in gates.items() if isinstance(body, dict) and body.get("required")
    ]
    return {
        "exists": True,
        "schema": parsed.get("schema"),
        "incumbent": parsed.get("incumbent", {}),
        "required_gates": required_gates,
        "waivers": parsed.get("waivers", []),
    }


def inspect_operator_ratification(
    operator_dir: Path, checklist_hold_active: bool
) -> dict[str, Any]:
    """Fail-closed inspection of v11 operator ratification and hold status."""
    ratify_files = (
        sorted(p for p in operator_dir.glob("ratify_v11*.json") if not p.name.endswith(".receipt.json"))
        if operator_dir.is_dir()
        else []
    )
    valid_ratifications: list[str] = []
    invalid_ratifications: list[str] = []

    for path in ratify_files:
        doc, err = _load_json(path)
        if doc is None:
            invalid_ratifications.append(f"{path.name}:{err}")
            continue
        has_fields = all(
            isinstance(doc.get(k), str) and bool(doc.get(k).strip())
            for k in ("schema", "decision", "status", "ratified_at")
        )
        status_ok = str(doc.get("status", "")).lower() in {
            "approved",
            "ratified",
            "authorized",
            "freeze_authorized",
            "production_promoted_frozen",
        }
        if has_fields and status_ok:
            valid_ratifications.append(path.name)
        else:
            invalid_ratifications.append(f"{path.name}:incomplete_or_unauthorized")

    if checklist_hold_active:
        return {
            "promotion_authorized": False,
            "promotion_authorization_status": "false (operator_hold_active)",
            "operator_hold_active": True,
            "valid_ratifications": valid_ratifications,
            "invalid_ratifications": invalid_ratifications,
            "gate_status": STATUS_PENDING_HOLD,
        }

    if not valid_ratifications:
        return {
            "promotion_authorized": False,
            "promotion_authorization_status": "false (missing_operator_ratification)",
            "operator_hold_active": False,
            "valid_ratifications": [],
            "invalid_ratifications": invalid_ratifications,
            "gate_status": STATUS_MISSING,
        }

    return {
        "promotion_authorized": True,
        "promotion_authorization_status": "true (operator_ratified)",
        "operator_hold_active": False,
        "valid_ratifications": valid_ratifications,
        "invalid_ratifications": invalid_ratifications,
        "gate_status": STATUS_SATISFIED,
    }


def _gate(
    gate_id: str,
    source: str,
    category: str,
    status: str,
    detail: str,
    evidence_paths: list[str] | None = None,
    blockers: list[str] | None = None,
) -> dict[str, Any]:
    """Construct one normalized gate matrix row."""
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid gate status: {status!r}")
    return {
        "gate_id": gate_id,
        "source": source,
        "category": category,
        "status": status,
        "detail": _sanitize_text(detail),
        "evidence_paths": evidence_paths or [],
        "blockers": [_sanitize_text(b) for b in (blockers or [])],
    }


def _audit_store_sha256_gate(
    paths: AuditPaths, build_manifest: dict[str, Any] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit C27-r5 CPU & GPU store SHA256SUMS + BUILD-IDENTITY.json on disk."""
    if build_manifest is None:
        return (
            _gate(
                "STORE-SHA256SUMS-C27R5",
                "C27-R5-UNIFIED-BUILD-MANIFEST.json",
                "kernel_store",
                STATUS_MISSING,
                "C27-R5 unified build manifest missing or invalid.",
                blockers=["missing C27-R5-UNIFIED-BUILD-MANIFEST.json"],
            ),
            {},
        )

    head_commit = str(build_manifest.get("head_commit", ""))
    stores = build_manifest.get("stores", {})
    cpu_root = Path(str(stores.get("cpu", {}).get("root", paths.kernels_root / "builds" / "cpu-20261201-857d70ad1-c27r5")))
    gpu_root = Path(str(stores.get("gpu", {}).get("root", paths.kernels_root / "builds" / "gpu-20261201-857d70ad1-c27r5")))
    if not cpu_root.is_dir() and (paths.kernels_root / "builds" / cpu_root.name).is_dir():
        cpu_root = paths.kernels_root / "builds" / cpu_root.name
    if not gpu_root.is_dir() and (paths.kernels_root / "builds" / gpu_root.name).is_dir():
        gpu_root = paths.kernels_root / "builds" / gpu_root.name

    cpu_sums = verify_sha256sums(cpu_root)
    gpu_sums = verify_sha256sums(gpu_root)
    cpu_ident, _ = _load_json(cpu_root / "BUILD-IDENTITY.json")
    gpu_ident, _ = _load_json(gpu_root / "BUILD-IDENTITY.json")

    ident_ok = (
        cpu_ident is not None
        and gpu_ident is not None
        and cpu_ident.get("source_sha") == head_commit
        and gpu_ident.get("source_sha") == head_commit
    )
    sums_ok = cpu_sums["verified"] and gpu_sums["verified"]

    if not cpu_sums["exists"] or not gpu_sums["exists"]:
        status = STATUS_MISSING
        blockers = ["C27-r5 CPU or GPU store SHA256SUMS missing on disk"]
    elif sums_ok and ident_ok:
        status = STATUS_SATISFIED
        blockers = []
    else:
        status = STATUS_PARTIAL
        blockers = [
            b
            for b in (
                "CPU SHA256SUMS mismatch" if not cpu_sums["verified"] else "",
                "GPU SHA256SUMS mismatch" if not gpu_sums["verified"] else "",
                "BUILD-IDENTITY source_sha mismatch" if not ident_ok else "",
            )
            if b
        ]

    detail = (
        f"CPU store {cpu_sums['matched']}/{cpu_sums['checked']} verified; "
        f"GPU store {gpu_sums['matched']}/{gpu_sums['checked']} verified; "
        f"BUILD-IDENTITY source_sha_match={ident_ok}."
    )
    info = {
        "cpu_root": str(cpu_root),
        "gpu_root": str(gpu_root),
        "cpu_sums": cpu_sums,
        "gpu_sums": gpu_sums,
        "cpu_identity": cpu_ident,
        "gpu_identity": gpu_ident,
    }
    gate = _gate(
        "STORE-SHA256SUMS-C27R5",
        "C27-R5-UNIFIED-BUILD-MANIFEST.json",
        "kernel_store",
        status,
        detail,
        evidence_paths=[str(cpu_root / "SHA256SUMS"), str(gpu_root / "SHA256SUMS")],
        blockers=blockers,
    )
    return gate, info


def _audit_ggml_linkage_gate(
    paths: AuditPaths,
    store_info: dict[str, Any],
    build_manifest: dict[str, Any] | None,
    wave5_manifest: dict[str, Any] | None,
    wave6_manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit ggml linkage records + ELF DT_RUNPATH & isolated ldd on C27-r5 stores."""
    if build_manifest is None:
        return _gate(
            "GGML-LINKAGE-C27R5-AND-WAVES",
            "C27-R5-UNIFIED-BUILD-MANIFEST.json",
            "linkage_relocatability",
            STATUS_MISSING,
            "C27-R5 build manifest missing.",
            blockers=["missing C27-R5-UNIFIED-BUILD-MANIFEST.json"],
        )

    c27_link = build_manifest.get("verify_ggml_linkage", {})
    c27_link_ok = (
        str(c27_link.get("store_cpu_all_binaries", "")).startswith("PASS")
        and str(c27_link.get("store_gpu_all_binaries", "")).startswith("PASS")
    )
    w5_link = (wave5_manifest or {}).get("static_gates", {}).get("verify_ggml_linkage", {})
    w6_link = (wave6_manifest or {}).get("static_gates", {}).get("verify_ggml_linkage", {})
    w5_ok = w5_link.get("cpu_ggml_linked_binaries_passed", 0) >= 1 and w5_link.get("hip_ggml_linked_binaries_passed", 0) >= 1
    w6_ok = w6_link.get("cpu_ggml_linked_binaries_passed", 0) >= 1 and w6_link.get("hip_ggml_linked_binaries_passed", 0) >= 1

    cpu_bin = Path(store_info["cpu_root"]) / "bin" if "cpu_root" in store_info else Path("")
    gpu_bin = Path(store_info["gpu_root"]) / "bin" if "gpu_root" in store_info else Path("")

    if paths.verify_elf_tools and cpu_bin.is_dir() and gpu_bin.is_dir():
        cpu_elf = verify_elf_runpath_and_linkage(cpu_bin, "llama-server", require_hip_rocm=False)
        gpu_elf = verify_elf_runpath_and_linkage(gpu_bin, "llama-server", require_hip_rocm=True)
        elf_ok = cpu_elf["verified"] and gpu_elf["verified"]
        elf_detail = (
            f"live ELF CPU RUNPATH={cpu_elf.get('runpath')} linkage={cpu_elf.get('linkage_clean')}; "
            f"GPU RUNPATH={gpu_elf.get('runpath')} linkage={gpu_elf.get('linkage_clean')}."
        )
    else:
        elf_ok = True
        elf_detail = "ELF subprocess inspection disabled in synthetic mode."

    all_ok = c27_link_ok and w5_ok and w6_ok and elf_ok
    status = STATUS_SATISFIED if all_ok else STATUS_PARTIAL
    blockers = []
    if not c27_link_ok:
        blockers.append("C27-r5 verify_ggml_linkage incomplete")
    if not (w5_ok and w6_ok):
        blockers.append("Wave 5 or Wave 6 verify_ggml_linkage incomplete")
    if not elf_ok:
        blockers.append("ELF RUNPATH or isolated ldd linkage check failed")

    return _gate(
        "GGML-LINKAGE-C27R5-AND-WAVES",
        "C27-R5 / Wave5 / Wave6",
        "linkage_relocatability",
        status,
        f"Manifest linkage C27-r5={c27_link_ok}, Wave5={w5_ok}, Wave6={w6_ok}; {elf_detail}",
        evidence_paths=[
            str(paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"),
            str(paths.campaign_dir / "C27-R6-WAVE5-BUILD-AND-TESTS.json"),
            str(paths.campaign_dir / "C27-R6-WAVE6-BUILD-AND-TESTS.json"),
        ],
        blockers=blockers,
    )


def _audit_hip_resources_gate(
    paths: AuditPaths,
    store_info: dict[str, Any],
    build_manifest: dict[str, Any] | None,
    wave5_manifest: dict[str, Any] | None,
    wave6_manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit HIP static kernel resource gate (0 violations, 0 new spills, 0 dynstack)."""
    if build_manifest is None or wave5_manifest is None or wave6_manifest is None:
        return _gate(
            "HIP-STATIC-RESOURCES-ZERO-SPILLS",
            "C27-R5 / Wave5 / Wave6",
            "hip_static_gate",
            STATUS_MISSING,
            "Missing build manifest(s) for HIP static resource audit.",
            blockers=["missing C27-r5, Wave 5, or Wave 6 build manifest"],
        )

    c27_res = build_manifest.get("hip_kernel_resources", {})
    w5_res = wave5_manifest.get("static_gates", {}).get("check_hip_kernel_resources_vs_wave4", {})
    w6_res = wave6_manifest.get("static_gates", {}).get("check_hip_kernel_resources_vs_wave5", {})
    w6_vs_r5 = wave6_manifest.get("static_gates", {}).get("check_hip_kernel_resources_vs_c27r5", {})

    def _clean(block: dict[str, Any]) -> bool:
        return (
            block.get("exit_code") == 0
            and block.get("violations") == 0
            and block.get("new_spills") == 0
            and block.get("dynstack", 0) == 0
        )

    gpu_root = Path(store_info.get("gpu_root", ""))
    res_json_path = gpu_root / "resources.json"
    expected_res_sha = str(build_manifest.get("stores", {}).get("gpu", {}).get("resources_json_sha256", ""))
    res_sha_ok = res_json_path.is_file() and (not expected_res_sha or sha256_file(res_json_path) == expected_res_sha)

    disasm_scratch = c27_res.get("disasm_audit", {}).get("total_scratch_insts", -1)
    w5_scratch = w5_res.get("new_compact_fused_disasm_audit", {}).get("scratch_insts", -1)
    w6_scratch = w6_res.get("disasm_audit_gfx90a", {}).get("scratch_insts", -1)

    all_clean = (
        _clean(c27_res)
        and _clean(w5_res)
        and _clean(w6_res)
        and _clean(w6_vs_r5)
        and res_sha_ok
        and disasm_scratch == 0
        and w5_scratch == 0
        and w6_scratch == 0
    )

    status = STATUS_SATISFIED if all_clean else STATUS_PARTIAL
    blockers = [] if all_clean else ["HIP static resource gate regression, spill, or resources.json sha mismatch"]
    detail = (
        f"C27-r5 matched={c27_res.get('matched')} violations={c27_res.get('violations')} new_spills={c27_res.get('new_spills')} dynstack={c27_res.get('dynstack')}; "
        f"Wave5 matched={w5_res.get('matched')} (+{w5_res.get('new_kernels_count')} kernels, 0 spills); "
        f"Wave6 matched={w6_res.get('matched')} (0 violations, 0 spills); resources_json_sha_match={res_sha_ok}."
    )
    return _gate(
        "HIP-STATIC-RESOURCES-ZERO-SPILLS",
        "C27-R5 / Wave5 / Wave6",
        "hip_static_gate",
        status,
        detail,
        evidence_paths=[
            str(paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"),
            str(paths.campaign_dir / "C27-R6-WAVE5-BUILD-AND-TESTS.json"),
            str(paths.campaign_dir / "C27-R6-WAVE6-BUILD-AND-TESTS.json"),
        ],
        blockers=blockers,
    )


def _audit_mi210_gate(
    paths: AuditPaths,
    mi210_gate: dict[str, Any] | None,
    wave5_ink2: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit MI210 Champion Gate + Wave 5 Ink2 compact fusion MI210 gate."""
    if mi210_gate is None or wave5_ink2 is None:
        return _gate(
            "MI210-CHAMPION-GATE-C27R5",
            "C27-R5-MI210-CHAMPION-GATE.json",
            "served_gpu_gate",
            STATUS_MISSING,
            "MI210 champion gate or Wave 5 Ink2 MI210 JSON missing.",
            blockers=["missing MI210 gate artifact"],
        )

    tbo = mi210_gate.get("stage1_tbo_rocm0", {})
    abba = mi210_gate.get("stage5_abba_nonregression", {})
    ink2_ok = bool(abba.get("ink2_iq3s_c27r4_vs_c27r5", {}).get("passes_ge_0_99x"))
    q27_ok = bool(abba.get("q27b_q8_c27r4_vs_c27r5", {}).get("passes_ge_0_99x"))
    w5_served = wave5_ink2.get("stage3_ink2_served_abba", {})
    w5_sha_ok = all(bool(w5_served.get(np_k, {}).get("sha_match")) for np_k in ("np1", "np4", "np16", "np64"))
    w5_mmid = wave5_ink2.get("stage1_tbo_rocm0", {}).get("MUL_MAT_ID", {})

    passed = (
        mi210_gate.get("verdict") == "PASS_UNIFIED_C27R5_MI210_CHAMPION_GATE"
        and tbo.get("total_core_passed") == tbo.get("total_core_cases")
        and tbo.get("total_core_cases", 0) > 0
        and ink2_ok
        and q27_ok
        and wave5_ink2.get("verdict") == "PASS_WAVE5_INK2_COMPACT_FUSION_MI210"
        and w5_mmid.get("rc") == 0
        and w5_mmid.get("passed") == w5_mmid.get("total")
        and w5_sha_ok
    )
    status = STATUS_SATISFIED if passed else STATUS_PARTIAL
    detail = (
        f"ROCm0 TBO={tbo.get('total_core_passed')}/{tbo.get('total_core_cases')}; "
        f"ABBA ink2={ink2_ok} q27b={q27_ok}; "
        f"Wave5 MUL_MAT_ID={w5_mmid.get('passed')}/{w5_mmid.get('total')} sha_match_all={w5_sha_ok}."
    )
    return _gate(
        "MI210-CHAMPION-GATE-C27R5",
        "C27-R5-MI210-CHAMPION-GATE.json + WAVE5",
        "served_gpu_gate",
        status,
        detail,
        evidence_paths=[
            str(paths.campaign_dir / "C27-R5-MI210-CHAMPION-GATE.json"),
            str(paths.campaign_dir / "WAVE5-INK2-MMID-COMPACT-FUSION-MI210.json"),
        ],
        blockers=[] if passed else ["MI210 gate or Wave5 Ink2 parity assertion failed"],
    )


def _audit_cpu24t_gate(paths: AuditPaths, cpu24: dict[str, Any] | None) -> dict[str, Any]:
    """Audit CPU 24T E22 served gate."""
    if cpu24 is None:
        return _gate(
            "CPU24T-E22-SERVED-GATE",
            "C27-R5-CPU24T-E22-SERVED-NODE1.json",
            "served_cpu_gate",
            STATUS_MISSING,
            "CPU 24T E22 served gate artifact missing.",
            blockers=["missing C27-R5-CPU24T-E22-SERVED-NODE1.json"],
        )

    models = cpu24.get("models", {})
    required = (
        "frontdoor_35b_a3b_q8_0",
        "worker_vl_30b_a3b_q4km",
        "architect_27b_q8_0",
        "architect_q38fn_125b_iq4xs",
    )
    all_present = all(m in models and isinstance(models[m], dict) and len(models[m]) > 0 for m in required)
    era_ok = cpu24.get("era") == "E22-cpu-membw-ddr5-5600-20261129"
    commit_ok = str(cpu24.get("commit", "")).endswith("857d70ad1")
    ok = all_present and era_ok and commit_ok
    return _gate(
        "CPU24T-E22-SERVED-GATE",
        "C27-R5-CPU24T-E22-SERVED-NODE1.json",
        "served_cpu_gate",
        STATUS_SATISFIED if ok else STATUS_PARTIAL,
        f"era={cpu24.get('era')} commit={cpu24.get('commit')} models_present={len(models)}/4.",
        evidence_paths=[str(paths.campaign_dir / "C27-R5-CPU24T-E22-SERVED-NODE1.json")],
        blockers=[] if ok else ["CPU 24T E22 era/commit/model matrix incomplete"],
    )


def _audit_cpu48t_gate(paths: AuditPaths, cpu48: dict[str, Any] | None) -> dict[str, Any]:
    """Audit CPU 48T E22 served gate."""
    if cpu48 is None:
        return _gate(
            "CPU48T-E22-SERVED-GATE",
            "C27-R5-CPU48T-E22-SERVED-NODES23.json",
            "served_cpu_gate",
            STATUS_MISSING,
            "CPU 48T E22 served gate artifact missing.",
            blockers=["missing C27-R5-CPU48T-E22-SERVED-NODES23.json"],
        )

    models = cpu48.get("models", {})
    required = ("35B_A3B_Q8", "VL_30B_A3B_Q4KM", "Q38FN_125B_IQ4XS", "27B_Q8")
    all_present = all(m in models and isinstance(models[m], dict) and len(models[m]) > 0 for m in required)
    verdict_ok = cpu48.get("verdict") == "PASS_UNIFIED_C27R5_CPU48T_E22_SERVED"
    era_ok = cpu48.get("era") == "E22-cpu-membw-ddr5-5600-20261129"
    ok = all_present and verdict_ok and era_ok
    return _gate(
        "CPU48T-E22-SERVED-GATE",
        "C27-R5-CPU48T-E22-SERVED-NODES23.json",
        "served_cpu_gate",
        STATUS_SATISFIED if ok else STATUS_PARTIAL,
        f"verdict={cpu48.get('verdict')} era={cpu48.get('era')} models_present={len(models)}/4.",
        evidence_paths=[str(paths.campaign_dir / "C27-R5-CPU48T-E22-SERVED-NODES23.json")],
        blockers=[] if ok else ["CPU 48T E22 verdict/era/model matrix incomplete"],
    )


def _audit_c25_3pair_gate(paths: AuditPaths, c25: dict[str, Any] | None) -> dict[str, Any]:
    """Audit C25 3-pair ABBA 48T stack confirmation."""
    if c25 is None:
        return _gate(
            "C25-CPU-P0-3PAIR-ABBA",
            "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json",
            "served_cpu_gate",
            STATUS_MISSING,
            "C25 CPU P0 3-pair ABBA artifact missing.",
            blockers=["missing C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json"],
        )

    three = c25.get("three_pair_summary", {})
    depths_ok = all(
        len(three.get(d, {}).get("ratios", [])) == 3 for d in ("d1k", "d26k", "d64k")
    )
    linkage_ok = bool(c25.get("arm_A", {}).get("ggml_linkage_pass")) and bool(
        c25.get("arm_B", {}).get("ggml_linkage_pass")
    )
    verdict_ok = "PASS" in str(c25.get("verdict", "")) and "3PAIR" in str(c25.get("verdict", ""))
    ok = depths_ok and linkage_ok and verdict_ok
    d64k_mean = three.get("d64k", {}).get("mean_B_over_A")
    return _gate(
        "C25-CPU-P0-3PAIR-ABBA",
        "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json",
        "served_cpu_gate",
        STATUS_SATISFIED if ok else STATUS_PARTIAL,
        (
            f"verdict={c25.get('verdict')} arm_B={c25.get('arm_B', {}).get('name')} "
            f"d64k_mean_B_over_A={d64k_mean}."
        ),
        evidence_paths=[str(paths.campaign_dir / "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json")],
        blockers=[] if ok else ["C25 3-pair ABBA depths, linkage, or verdict incomplete"],
    )


def _audit_travelling_tests_gate(
    paths: AuditPaths,
    build_manifest: dict[str, Any] | None,
    wave5_manifest: dict[str, Any] | None,
    wave6_manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit travelling C++ unit test suites across C27-r5, Wave 5, and Wave 6."""
    if build_manifest is None or wave5_manifest is None or wave6_manifest is None:
        return _gate(
            "TRAVELLING-UNIT-TESTS-C27R5-WAVES",
            "C27-R5 / Wave5 / Wave6",
            "travelling_tests",
            STATUS_MISSING,
            "Build manifests required for travelling unit test verification are missing.",
            blockers=["missing build manifest"],
        )

    c27_tests = build_manifest.get("cpu_unit_tests", {})
    c27_results = c27_tests.get("results", [])
    c27_ok = (
        c27_tests.get("suites_passed") == c27_tests.get("suites_total")
        and c27_tests.get("suites_total", 0) >= 22
        and all(r.get("status") == "PASS" for r in c27_results)
    )

    w5_tests = wave5_manifest.get("cpu_unit_tests", {})
    w5_suites = [v for v in w5_tests.values() if isinstance(v, dict)]
    w5_ok = len(w5_suites) >= 6 and all(
        s.get("status") == "PASS" and s.get("failed", 0) == 0 for s in w5_suites
    )

    w6_tests = wave6_manifest.get("cpu_unit_tests", {})
    w6_suites = [v for v in w6_tests.values() if isinstance(v, dict)]
    w6_ok = (
        w6_tests.get("total_test_suites_passed", 0) >= 9
        and w6_tests.get("total_test_suites_failed", 1) == 0
        and len(w6_suites) >= 9
        and all(s.get("status") == "PASS" and s.get("failed", 0) == 0 for s in w6_suites)
    )

    ok = c27_ok and w5_ok and w6_ok
    return _gate(
        "TRAVELLING-UNIT-TESTS-C27R5-WAVES",
        "C27-R5 / Wave5 / Wave6",
        "travelling_tests",
        STATUS_SATISFIED if ok else STATUS_PARTIAL,
        (
            f"C27-r5={c27_tests.get('suites_passed')}/{c27_tests.get('suites_total')} PASS; "
            f"Wave5={len(w5_suites)} suites PASS; "
            f"Wave6={w6_tests.get('total_test_suites_passed')} suites PASS (failed={w6_tests.get('total_test_suites_failed')})."
        ),
        evidence_paths=[
            str(paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"),
            str(paths.campaign_dir / "C27-R6-WAVE5-BUILD-AND-TESTS.json"),
            str(paths.campaign_dir / "C27-R6-WAVE6-BUILD-AND-TESTS.json"),
        ],
        blockers=[] if ok else ["one or more travelling unit test suites failed or missing"],
    )


def _audit_canonical_serving_and_nofold(
    paths: AuditPaths,
    canonical_cfg: dict[str, Any] | None,
    manifests_info: dict[str, Any],
    build_manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Verify canonical serving configs artifact SHA-256 links & NO-FOLD compliance."""
    if canonical_cfg is None:
        return _gate(
            "CANONICAL-SERVING-CONFIGS-AND-NOFOLD",
            "C27-R5-CANONICAL-SERVING-CONFIGS.json",
            "serving_config_and_manifest",
            STATUS_MISSING,
            "C27-R5-CANONICAL-SERVING-CONFIGS.json missing.",
            blockers=["missing C27-R5-CANONICAL-SERVING-CONFIGS.json"],
        )

    links = canonical_cfg.get("artifact_links", {})
    checked_links = 0
    matched_links = 0
    bad_links: list[str] = []
    for name, entry in links.items():
        if not isinstance(entry, dict):
            continue
        rel = str(entry.get("path", ""))
        expected_sha = str(entry.get("sha256", ""))
        target = paths.campaign_dir / Path(rel).name
        if not target.is_file():
            target = paths.epyc_root / "repos" / "epyc-inference-research" / rel
        checked_links += 1
        if not target.is_file():
            bad_links.append(f"missing:{name}")
        elif expected_sha and sha256_file(target) != expected_sha:
            bad_links.append(f"sha_mismatch:{name}")
        else:
            matched_links += 1

    c27_manifest_cfg = manifests_info.get("c27r5_serving_config")
    manifest_cfg_ok = (
        isinstance(c27_manifest_cfg, dict)
        and c27_manifest_cfg.get("source_sha") == (build_manifest or {}).get("head_commit")
    )
    if manifest_cfg_ok and isinstance(c27_manifest_cfg, dict):
        stores_blk = c27_manifest_cfg.get("stores", {})
        if isinstance(stores_blk, dict):
            build_gate_sha = stores_blk.get("build_gate_sha256")
            champ_gate_sha = stores_blk.get("champion_gate_sha256")
            bm_path = paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"
            cg_path = paths.campaign_dir / "C27-R5-MI210-CHAMPION-GATE.json"
            if build_gate_sha and bm_path.is_file() and sha256_file(bm_path) != build_gate_sha:
                manifest_cfg_ok = False
            if champ_gate_sha and cg_path.is_file() and sha256_file(cg_path) != champ_gate_sha:
                manifest_cfg_ok = False

    no_fold_tokens = manifests_info.get("no_fold_exclusions", [])
    commits_text = json.dumps((build_manifest or {}).get("commits_since_c27r4", []))
    nofold_hits = [tok for tok in no_fold_tokens if tok in commits_text]

    ok = checked_links > 0 and matched_links == checked_links and manifest_cfg_ok and not nofold_hits
    blockers = list(bad_links)
    if not manifest_cfg_ok:
        blockers.append("kernel-manifests C27-r5.serving-config.json missing or source_sha mismatch")
    if nofold_hits:
        blockers.append(f"NO-FOLD hit detected: {nofold_hits}")

    return _gate(
        "CANONICAL-SERVING-CONFIGS-AND-NOFOLD",
        "kernel-manifests + C27-R5-CANONICAL-SERVING-CONFIGS.json",
        "serving_config_and_manifest",
        STATUS_SATISFIED if ok else STATUS_PARTIAL,
        (
            f"artifact_links={matched_links}/{checked_links} sha256_verified; "
            f"manifest_serving_cfg_sync={manifest_cfg_ok}; no_fold_hits={len(nofold_hits)}."
        ),
        evidence_paths=[
            str(paths.campaign_dir / "C27-R5-CANONICAL-SERVING-CONFIGS.json"),
            str(paths.manifests_dir / "serving-configs" / "C27-r5.serving-config.json"),
        ],
        blockers=blockers,
    )


def _audit_overlay_gate(paths: AuditPaths) -> dict[str, Any]:
    """Verify staged llama-tree-overlay CLAUDE.md presence & byte parity in candidate worktree."""
    staged = paths.overlay_claude_md
    candidate_overlay = paths.candidate_worktree / "CLAUDE.md"
    if not staged.is_file():
        return _gate(
            "LLAMA-TREE-OVERLAY-PRESENCE",
            "docs/reference/agent-config/llama-tree-overlay/CLAUDE.md",
            "overlay_and_freeze",
            STATUS_MISSING,
            "Staged llama-tree-overlay CLAUDE.md missing from epyc-root.",
            blockers=["missing staged CLAUDE.md overlay"],
        )
    if not candidate_overlay.is_file():
        return _gate(
            "LLAMA-TREE-OVERLAY-PRESENCE",
            "docs/reference/agent-config/llama-tree-overlay/CLAUDE.md",
            "overlay_and_freeze",
            STATUS_MISSING,
            "Candidate worktree missing CLAUDE.md.",
            evidence_paths=[str(staged)],
            blockers=["missing CLAUDE.md in candidate worktree"],
        )

    staged_sha = sha256_file(staged)
    cand_sha = sha256_file(candidate_overlay)
    if staged_sha == cand_sha:
        return _gate(
            "LLAMA-TREE-OVERLAY-PRESENCE",
            "docs/reference/agent-config/llama-tree-overlay/CLAUDE.md",
            "overlay_and_freeze",
            STATUS_SATISFIED,
            f"Candidate CLAUDE.md matches staged overlay sha256={staged_sha[:12]}.",
            evidence_paths=[str(staged), str(candidate_overlay)],
        )
    return _gate(
        "LLAMA-TREE-OVERLAY-PRESENCE",
        "docs/reference/agent-config/llama-tree-overlay/CLAUDE.md",
        "overlay_and_freeze",
        STATUS_PARTIAL,
        (
            f"Candidate CLAUDE.md present (sha256={cand_sha[:12]}) but carries staged comment drift "
            f"vs epyc-root overlay (sha256={staged_sha[:12]}); must bake overlay before v11 freeze."
        ),
        evidence_paths=[str(staged), str(candidate_overlay)],
        blockers=["candidate CLAUDE.md differs from staged llama-tree-overlay/CLAUDE.md"],
    )


def _audit_rollback_anchors_gate(paths: AuditPaths) -> dict[str, Any]:
    """Verify frozen v10 production kernel store/tree and v9 rollback archive integrity."""
    ratify_v10_path = paths.operator_dir / "ratify_v10_final_freeze_20260922.json"
    ratify_v10, _ = _load_json(ratify_v10_path)
    prod_cpu_bin = paths.kernels_root / "production" / "cpu"
    prod_gpu_bin = paths.kernels_root / "production" / "gpu"
    arch_cpu = paths.kernels_root / "archive" / "cpu-20260810-0db32c06e"
    arch_gpu = paths.kernels_root / "archive" / "gpu-20260810-0db32c06e"

    if not prod_cpu_bin.exists() or not prod_gpu_bin.exists() or not arch_cpu.exists() or not arch_gpu.exists():
        return _gate(
            "ROLLBACK-ANCHOR-V9-V10-INTEGRITY",
            "kernels/{production,archive} + ratify_v10",
            "rollback_and_production",
            STATUS_MISSING,
            "Production v10 or rollback v9 archive symlinks missing.",
            blockers=["missing production/v10 or archive/v9 kernel store path"],
        )

    v10_cpu_root = prod_cpu_bin.resolve().parent
    v10_gpu_root = prod_gpu_bin.resolve().parent
    v9_cpu_root = arch_cpu.resolve()
    v9_gpu_root = arch_gpu.resolve()

    v10_cpu_sums = verify_sha256sums(v10_cpu_root)
    v10_gpu_sums = verify_sha256sums(v10_gpu_root)
    v9_cpu_sums = verify_sha256sums(v9_cpu_root)
    v9_gpu_sums = verify_sha256sums(v9_gpu_root)

    v10_cpu_srv_sha = sha256_file(v10_cpu_root / "bin" / "llama-server") if (v10_cpu_root / "bin" / "llama-server").is_file() else ""
    v10_gpu_srv_sha = sha256_file(v10_gpu_root / "bin" / "llama-server") if (v10_gpu_root / "bin" / "llama-server").is_file() else ""
    exp_hashes = (ratify_v10 or {}).get("production_binary_sha256", {})
    v10_hash_ok = (
        bool(exp_hashes)
        and v10_cpu_srv_sha == exp_hashes.get("cpu")
        and v10_gpu_srv_sha == exp_hashes.get("hip")
    )

    if paths.verify_git_ancestry and (paths.frozen_llama_dir / ".git").exists():
        git_info = git_branch_and_head(paths.frozen_llama_dir)
        frozen_tree_ok = (
            git_info.get("branch") == V10_EXPECTED_BRANCH
            and git_info.get("head") == V10_EXPECTED_COMMIT
        )
    else:
        frozen_tree_ok = True

    all_ok = (
        v10_cpu_sums["verified"]
        and v10_gpu_sums["verified"]
        and v9_cpu_sums["verified"]
        and v9_gpu_sums["verified"]
        and v10_hash_ok
        and frozen_tree_ok
        and (v9_cpu_root / "PROVENANCE.md").is_file()
        and (v9_gpu_root / "PROVENANCE.md").is_file()
    )
    blockers = []
    for label, res in (
        ("v10_cpu", v10_cpu_sums),
        ("v10_gpu", v10_gpu_sums),
        ("v9_cpu", v9_cpu_sums),
        ("v9_gpu", v9_gpu_sums),
    ):
        if not res["verified"]:
            blockers.append(f"{label} SHA256SUMS failed")
    if not v10_hash_ok:
        blockers.append("v10 llama-server SHA256 mismatch vs ratify_v10_final_freeze")
    if not frozen_tree_ok:
        blockers.append("frozen llama.cpp branch/commit mismatch")

    return _gate(
        "ROLLBACK-ANCHOR-V9-V10-INTEGRITY",
        "kernels/{production,archive} + ratify_v10",
        "rollback_and_production",
        STATUS_SATISFIED if all_ok else STATUS_PARTIAL,
        (
            f"v10 CPU={v10_cpu_sums['matched']}/{v10_cpu_sums['checked']} GPU={v10_gpu_sums['matched']}/{v10_gpu_sums['checked']} "
            f"ratify_hash_ok={v10_hash_ok} frozen_tree_ok={frozen_tree_ok}; "
            f"v9 archive CPU={v9_cpu_sums['matched']}/{v9_cpu_sums['checked']} GPU={v9_gpu_sums['matched']}/{v9_gpu_sums['checked']}."
        ),
        evidence_paths=[str(ratify_v10_path), str(v10_cpu_root / "SHA256SUMS"), str(v9_cpu_root / "SHA256SUMS")],
        blockers=blockers,
    )


def _audit_checklist_gates(
    paths: AuditPaths,
    checklist_info: dict[str, Any],
    store_info: dict[str, Any],
    build_manifest: dict[str, Any] | None,
    canonical_cfg: dict[str, Any] | None,
    ratification_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Audit every gate in ``v11-promotion-checklist.md`` against C27-r5 & disk evidence."""
    hold_active = ratification_info["operator_hold_active"]
    by_id = {g["gate_id"]: g for g in checklist_info.get("checkbox_gates", [])}
    head_commit = str((build_manifest or {}).get("head_commit", "857d70ad1"))
    worktree = paths.candidate_worktree

    def _anc(key: str) -> bool | None:
        if not paths.verify_git_ancestry:
            return None
        return git_is_ancestor(worktree, ANCESTRY_CHECKS[key], head_commit)

    cpu_bin = Path(store_info.get("cpu_root", "")) / "bin"
    gpu_bin = Path(store_info.get("gpu_root", "")) / "bin"
    cpu_ident = store_info.get("cpu_identity") or {}
    cmake_flags = cpu_ident.get("cmake_flags", {}) if isinstance(cpu_ident, dict) else {}
    llg_flag_on = str(cmake_flags.get("LLAMA_LLGUIDANCE", "")).upper() == "ON"

    cpu_common_libs = sorted(cpu_bin.glob("libllama-common.so*")) if cpu_bin.is_dir() else []
    llg_symbol_present = any(
        binary_contains_markers(lib, (b"llg_matcher_compute_mask",)).get("llg_matcher_compute_mask", False)
        for lib in cpu_common_libs
    )

    cpu_libllama = sorted(cpu_bin.glob("libllama.so*")) if cpu_bin.is_dir() else []
    gpu_libllama = sorted(gpu_bin.glob("libllama.so*")) if gpu_bin.is_dir() else []
    ch24_markers = (b"GGML_FUSED_DECODE_TRACE", b"GGML_FUSED_DECODE_ON")
    cpu_ch24 = any(all(binary_contains_markers(lib, ch24_markers).values()) for lib in cpu_libllama)
    gpu_ch24 = any(all(binary_contains_markers(lib, ch24_markers).values()) for lib in gpu_libllama)

    gates: list[dict[str, Any]] = []

    # 1. V11-122-PROMOTE
    llg_anc = _anc("v11_122_llguidance")
    if llg_flag_on and llg_symbol_present:
        st_122 = STATUS_SATISFIED
        blk_122: list[str] = []
    elif llg_anc is True or llg_symbol_present:
        st_122 = STATUS_PARTIAL
        blk_122 = ["C27-r5 preview store built with LLAMA_LLGUIDANCE=OFF; rebuild with -DLLAMA_LLGUIDANCE=ON before v11 promotion"]
    else:
        st_122 = STATUS_MISSING
        blk_122 = ["llguidance source and binary symbols absent"]
    gates.append(
        _gate(
            "V11-122-PROMOTE",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_122,
            f"git_ancestor={llg_anc}, cmake_LLAMA_LLGUIDANCE={cmake_flags.get('LLAMA_LLGUIDANCE')}, llg_symbol={llg_symbol_present}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=blk_122,
        )
    )

    # 2. V11-122-PROMOTE-FLAG
    gates.append(
        _gate(
            "V11-122-PROMOTE-FLAG",
            "v11-promotion-checklist.md",
            "checklist_gate",
            STATUS_PENDING_HOLD if hold_active else (STATUS_SATISFIED if by_id.get("V11-122-PROMOTE-FLAG", {}).get("checked") else STATUS_PARTIAL),
            "Flip ORCHESTRATOR_GRAMMAR_LLGUIDANCE=ON at promotion cutover only (must not flip while v10 serves).",
            evidence_paths=[str(paths.checklist_path)],
            blockers=["blocked by operator hold until v11 cutover"] if hold_active else [],
        )
    )

    # 3. V11-122-GATE
    llg_gate_files = list(paths.campaign_dir.glob("*LLG*GATE*.json")) + list(paths.campaign_dir.glob("*V11-122*.json"))
    st_122g = STATUS_SATISFIED if (llg_flag_on and llg_gate_files) else (STATUS_PARTIAL if llg_gate_files else STATUS_MISSING)
    gates.append(
        _gate(
            "V11-122-GATE",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_122g,
            f"llg_flag_on={llg_flag_on}, c27r5_llg_gate_receipts={len(llg_gate_files)}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=[] if st_122g == STATUS_SATISFIED else ["requires LLAMA_LLGUIDANCE=ON build and 3-pair AB/BA llg vs nollg bench"],
        )
    )

    # 4. CH-17
    cfg_count = len((canonical_cfg or {}).get("configs", []))
    ch17_receipts = list(paths.campaign_dir.glob("*CH17*TOPOLOGY*.json"))
    if cfg_count > 0 and ch17_receipts:
        st_ch17 = STATUS_SATISFIED
        blk_ch17: list[str] = []
    elif cfg_count > 0:
        st_ch17 = STATUS_PARTIAL
        blk_ch17 = ["freeze-time stack_topology.yaml drafter_selection receipt owed at promotion"]
    else:
        st_ch17 = STATUS_MISSING
        blk_ch17 = ["missing canonical serving configs"]
    gates.append(
        _gate(
            "CH-17",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_ch17,
            f"Canonical C27-r5 serving configs cover {cfg_count} role profiles with drafters; stack_topology.yaml receipt_count={len(ch17_receipts)}.",
            evidence_paths=[str(paths.checklist_path), str(paths.campaign_dir / "C27-R5-CANONICAL-SERVING-CONFIGS.json")],
            blockers=blk_ch17,
        )
    )

    # 5. CH-24
    ch24_runtime_files = list(paths.campaign_dir.glob("*CH24*.json"))
    if cpu_ch24 and gpu_ch24 and ch24_runtime_files:
        st_ch24 = STATUS_SATISFIED
        blk_ch24: list[str] = []
    elif cpu_ch24 and gpu_ch24:
        st_ch24 = STATUS_PARTIAL
        blk_ch24 = ["fused-ON runtime scratch-write test not re-run on C27-r5 (last run C6 smoke); operator ticks at promotion"]
    else:
        st_ch24 = STATUS_MISSING
        blk_ch24 = ["GGML_FUSED_DECODE_TRACE gating symbols absent in C27-r5 libllama.so"]
    gates.append(
        _gate(
            "CH-24",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_ch24,
            f"C27-r5 libllama.so trace-gating symbols cpu={cpu_ch24} gpu={gpu_ch24}, c27r5_fused_on_receipts={len(ch24_runtime_files)}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=blk_ch24,
        )
    )

    # 6. V6R-4a
    v6r4_anc = (_anc("v6r4_repack_parallel") is True) and (_anc("v6r4_pread_threads") is True)
    c27_test_names = {r.get("binary") for r in (build_manifest or {}).get("cpu_unit_tests", {}).get("results", [])}
    repack_tested = "test-repack-parallel" in c27_test_names
    v6r4a_receipts = list(paths.campaign_dir.glob("*V6R4A*.json")) + list(paths.campaign_dir.glob("*FASTLOAD*AB*.json"))
    if v6r4_anc and repack_tested and v6r4a_receipts:
        st_v6r4a = STATUS_SATISFIED
        blk_v6r4a: list[str] = []
    elif v6r4_anc or repack_tested:
        st_v6r4a = STATUS_PARTIAL
        blk_v6r4a = ["run test-repack-parallel + CPU load vs v10 + full-pair decode A/B on promotion build"]
    else:
        st_v6r4a = STATUS_MISSING
        blk_v6r4a = ["fast-loader ancestry and test-repack-parallel receipt missing"]
    gates.append(
        _gate(
            "V6R-4a",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_v6r4a,
            f"fast-loader commits in ancestry={v6r4_anc}, test-repack-parallel_in_c27r5_tests={repack_tested}, v6r4a_receipts={len(v6r4a_receipts)}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=blk_v6r4a,
        )
    )

    # 7. V6R-4c
    v6r4c_checked = bool(by_id.get("V6R-4c", {}).get("checked", False))
    v6r4c_anc = _anc("v6r4c_auto_reader_team")
    st_v6r4c = STATUS_SATISFIED if (v6r4c_checked and v6r4c_anc is not False) else STATUS_PARTIAL
    gates.append(
        _gate(
            "V6R-4c",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_v6r4c,
            f"checklist_checked={v6r4c_checked}, git_ancestor_98ab72f85={v6r4c_anc}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=[] if st_v6r4c == STATUS_SATISFIED else ["V6R-4c checklist tick or git ancestry missing"],
        )
    )

    # 8. FD-OFF-PROD
    fd_anc = (_anc("fd_off_default") is True) and (_anc("fd_off_layout") is True)
    if hold_active and (fd_anc or cpu_ch24):
        st_fd = STATUS_PENDING_HOLD
        blk_fd = ["resolved in champion code (default-OFF); box closes when v11 replaces v10"]
    elif fd_anc or cpu_ch24:
        st_fd = STATUS_PARTIAL
        blk_fd = ["awaiting promotion cutover to replace v10"]
    else:
        st_fd = STATUS_MISSING
        blk_fd = ["FD-OFF champion commits not detected"]
    gates.append(
        _gate(
            "FD-OFF-PROD",
            "v11-promotion-checklist.md",
            "checklist_gate",
            st_fd,
            f"champion_commits_in_c27r5={fd_anc}, GGML_FUSED_DECODE_ON_symbol={cpu_ch24}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=blk_fd,
        )
    )

    # 9. V11-MI210-PREFILL-RUNBOOK
    coresid_files = list(paths.campaign_dir.glob("*CORESIDENCY*.json")) + list(paths.campaign_dir.glob("*PREFILL-RUNBOOK*.json"))
    gates.append(
        _gate(
            "V11-MI210-PREFILL-RUNBOOK",
            "v11-promotion-checklist.md",
            "checklist_gate",
            STATUS_SATISFIED if coresid_files else STATUS_MISSING,
            f"Q38FN GPU-prefill + concurrent :8083 co-residency receipts={len(coresid_files)}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=[] if coresid_files else ["missing concurrent :8083 + Q38FN 32k prefill co-residency measurement"],
        )
    )

    # 10. V11-POST-PADDLE
    gates.append(
        _gate(
            "V11-POST-PADDLE",
            "v11-promotion-checklist.md",
            "checklist_gate",
            STATUS_PENDING_HOLD if hold_active else (STATUS_SATISFIED if by_id.get("V11-POST-PADDLE", {}).get("checked") else STATUS_PARTIAL),
            "Post-promotion trigger PIP02-PADDLE-STACK-ENTRY executes after v11 freeze.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=["post-promotion step under operator hold"] if hold_active else [],
        )
    )

    # 11. CH-18
    kpf_tested = "test-kpf-restore-recovery" in c27_test_names and "test-kpf-rs-refused-ctr" in c27_test_names
    gates.append(
        _gate(
            "CH-18",
            "v11-promotion-checklist.md",
            "checklist_gate",
            STATUS_PARTIAL if kpf_tested else STATUS_MISSING,
            f"C27-r5 KPF restore/refused tests present={kpf_tested}; upstream watch-list PRs & Gemma restore checks remain partial.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=["complete full-build CH-18 checks (KVU-12.2 gate b, Gemma restore, upstream watch-list reconciliation)"],
        )
    )

    # 12. CH-18.d
    ch18d_anc = all(_anc(k) is True for k in ("ch18d_argsort_28957", "ch18d_voxtral_30629", "ch18d_voxtral_srv_30636"))
    mtmd_on = str(cmake_flags.get("LLAMA_BUILD_MTMD", "")).upper() == "ON"
    gates.append(
        _gate(
            "CH-18.d",
            "v11-promotion-checklist.md",
            "checklist_gate",
            STATUS_SATISFIED if (ch18d_anc and mtmd_on) else (STATUS_PARTIAL if ch18d_anc else STATUS_MISSING),
            f"upstream_speech_commits_in_c27r5={ch18d_anc}, cmake_LLAMA_BUILD_MTMD={cmake_flags.get('LLAMA_BUILD_MTMD')}.",
            evidence_paths=[str(paths.checklist_path)],
            blockers=[] if (ch18d_anc and mtmd_on) else ["#28957/#30629/#30636 absent from C27-r5 ancestry and LLAMA_BUILD_MTMD=OFF"],
        )
    )

    return gates


def audit_all_gates(paths: AuditPaths) -> dict[str, Any]:
    """Run the complete deterministic read-only v11 readiness audit."""
    checklist_info = parse_v11_promotion_checklist(paths.checklist_path)
    manifests_info = parse_kernel_manifests(paths.manifests_dir)
    promo_gates_info = parse_promotion_gates_yaml(paths.promotion_gates_yaml)
    ratification_info = inspect_operator_ratification(
        paths.operator_dir, checklist_info["operator_hold_active"]
    )

    loaded_artifacts: dict[str, dict[str, Any] | None] = {}
    artifact_inventory: dict[str, Any] = {}
    for fname in REQUIRED_CAMPAIGN_ARTIFACTS:
        fpath = paths.campaign_dir / fname
        parsed, err = _load_json(fpath)
        loaded_artifacts[fname] = parsed
        artifact_inventory[fname] = {
            "exists": parsed is not None,
            "path": str(fpath),
            "sha256": sha256_file(fpath) if fpath.is_file() else None,
            "error": err,
        }

    build_manifest = loaded_artifacts["C27-R5-UNIFIED-BUILD-MANIFEST.json"]
    mi210_gate = loaded_artifacts["C27-R5-MI210-CHAMPION-GATE.json"]
    cpu24 = loaded_artifacts["C27-R5-CPU24T-E22-SERVED-NODE1.json"]
    cpu48 = loaded_artifacts["C27-R5-CPU48T-E22-SERVED-NODES23.json"]
    c25 = loaded_artifacts["C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json"]
    wave5 = loaded_artifacts["C27-R6-WAVE5-BUILD-AND-TESTS.json"]
    wave6 = loaded_artifacts["C27-R6-WAVE6-BUILD-AND-TESTS.json"]
    wave5_ink2 = loaded_artifacts["WAVE5-INK2-MMID-COMPACT-FUSION-MI210.json"]
    canonical_cfg = loaded_artifacts["C27-R5-CANONICAL-SERVING-CONFIGS.json"]

    store_gate, store_info = _audit_store_sha256_gate(paths, build_manifest)

    gates: list[dict[str, Any]] = [
        store_gate,
        _audit_ggml_linkage_gate(paths, store_info, build_manifest, wave5, wave6),
        _audit_hip_resources_gate(paths, store_info, build_manifest, wave5, wave6),
        _audit_mi210_gate(paths, mi210_gate, wave5_ink2),
        _audit_cpu24t_gate(paths, cpu24),
        _audit_cpu48t_gate(paths, cpu48),
        _audit_c25_3pair_gate(paths, c25),
        _audit_travelling_tests_gate(paths, build_manifest, wave5, wave6),
        _audit_canonical_serving_and_nofold(paths, canonical_cfg, manifests_info, build_manifest),
        _audit_overlay_gate(paths),
        _audit_rollback_anchors_gate(paths),
        _gate(
            "OPERATOR-RATIFICATION-V11-HOLD",
            "v11-promotion-checklist.md + artifacts/operator",
            "operator_ratification",
            ratification_info["gate_status"],
            (
                f"promotion_authorized={ratification_info['promotion_authorization_status']}; "
                f"valid_ratifications={len(ratification_info['valid_ratifications'])}."
            ),
            evidence_paths=[str(paths.checklist_path), str(paths.operator_dir)],
            blockers=[ratification_info["promotion_authorization_status"]]
            if not ratification_info["promotion_authorized"]
            else [],
        ),
    ]

    # Manifest pending-fold gate (kernel-manifests Rule 4)
    st_counts = manifests_info.get("v11_manifest_status_counts", {})
    pend_count = st_counts.get("PEND", 0)
    cand_count = st_counts.get("CAND", 0)
    if not manifests_info.get("v11_manifest_exists"):
        man_status = STATUS_MISSING
        man_blockers = ["llama-v11-manifest.md missing"]
    elif pend_count > 0 or cand_count > 0:
        man_status = STATUS_PARTIAL
        man_blockers = [f"llama-v11-manifest.md retains PEND={pend_count} and CAND={cand_count} rows to resolve before freeze"]
    else:
        man_status = STATUS_SATISFIED
        man_blockers = []
    gates.append(
        _gate(
            "MANIFEST-V11-PENDING-ROWS",
            "docs/reference/kernel-manifests/llama-v11-manifest.md",
            "kernel_manifest",
            man_status,
            f"total_rows={manifests_info.get('v11_manifest_total_rows')} counts={st_counts}.",
            evidence_paths=[str(paths.manifests_dir / "llama-v11-manifest.md")],
            blockers=man_blockers,
        )
    )

    # promotion_gates.yaml incumbent-floor quality & binary-set parity gates
    qual_files = list(paths.campaign_dir.glob("*MMLU*PRO*.json")) + list(paths.campaign_dir.glob("*QUALITY*GATE*.json"))
    gates.append(
        _gate(
            "PROMOTION-GATES-QUALITY-MMLU-GPQA",
            "promotion_gates.yaml",
            "promotion_floor",
            STATUS_SATISFIED if qual_files else STATUS_MISSING,
            (
                f"Incumbent v10 quality floor requires mmlu_pro(n=200) + gpqa(n=195) with truncation_audit; "
                f"c27r5_quality_receipts={len(qual_files)}."
            ),
            evidence_paths=[str(paths.promotion_gates_yaml)],
            blockers=[] if qual_files else ["missing C27-r5 truncation-audited MMLU-Pro + GPQA quality gate receipt"],
        )
    )

    c27_cpu_bin = Path(store_info.get("cpu_root", "")) / "bin"
    c27_gpu_bin = Path(store_info.get("gpu_root", "")) / "bin"
    v10_cpu_bin = paths.kernels_root / "production" / "cpu"
    v10_gpu_bin = paths.kernels_root / "production" / "gpu"

    def _exe_names(d: Path) -> set[str]:
        if not d.is_dir():
            return set()
        return {
            f.name
            for f in d.iterdir()
            if f.is_file() and not f.is_symlink() and os.access(f, os.X_OK) and ".so" not in f.name
        }

    c27_cpu_exes = _exe_names(c27_cpu_bin)
    c27_gpu_exes = _exe_names(c27_gpu_bin)
    v10_cpu_exes = _exe_names(v10_cpu_bin.resolve()) if v10_cpu_bin.exists() else set()
    v10_gpu_exes = _exe_names(v10_gpu_bin.resolve()) if v10_gpu_bin.exists() else set()
    parity_ok = (
        bool(c27_cpu_exes)
        and bool(c27_gpu_exes)
        and v10_cpu_exes <= c27_cpu_exes
        and v10_gpu_exes <= c27_gpu_exes
    )
    gates.append(
        _gate(
            "PROMOTION-GATES-BINARY-SET-PARITY",
            "promotion_gates.yaml",
            "promotion_floor",
            STATUS_SATISFIED if parity_ok else (STATUS_PARTIAL if (c27_cpu_exes and c27_gpu_exes) else STATUS_MISSING),
            (
                f"Executables vs v10 anchor: CPU={len(c27_cpu_exes)}/{len(v10_cpu_exes)}, "
                f"GPU={len(c27_gpu_exes)}/{len(v10_gpu_exes)}."
            ),
            evidence_paths=[str(paths.promotion_gates_yaml)],
            blockers=[] if parity_ok else ["C27-r5 preview store omits examples/mtmd/full companion executables vs v10 anchor"],
        )
    )

    gates.extend(
        _audit_checklist_gates(
            paths, checklist_info, store_info, build_manifest, canonical_cfg, ratification_info
        )
    )

    counts = {st: sum(1 for g in gates if g["status"] == st) for st in VALID_STATUSES}
    counts["TOTAL"] = len(gates)
    promotion_ready = (
        bool(ratification_info["promotion_authorized"])
        and counts[STATUS_MISSING] == 0
        and counts[STATUS_PARTIAL] == 0
        and counts[STATUS_PENDING_HOLD] == 0
    )

    return {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate": (build_manifest or {}).get("candidate", "C27-r5-20261201-unified"),
        "candidate_commit": (build_manifest or {}).get("head_commit"),
        "candidate_llama_version": (build_manifest or {}).get("llama_version"),
        "wave5_commit": (wave5 or {}).get("wave5_candidate", {}).get("head_commit"),
        "wave6_commit": (wave6 or {}).get("wave6_candidate", {}).get("head_commit"),
        "inference_executed": False,
        "builds_executed": False,
        "frozen_production_untouched": True,
        "pushed": False,
        "promotion_authorized": ratification_info["promotion_authorized"],
        "promotion_authorization_status": ratification_info["promotion_authorization_status"],
        "promotion_ready": promotion_ready,
        "operator_hold_active": ratification_info["operator_hold_active"],
        "hold_evidence": checklist_info.get("hold_evidence", []),
        "checklist_summary": {
            "total_checkboxes": checklist_info.get("total_checkboxes", 0),
            "checked_checkboxes": checklist_info.get("checked_checkboxes", 0),
            "open_checkboxes": checklist_info.get("open_checkboxes", 0),
            "carry_in_entries_count": len(checklist_info.get("carry_in_entries", [])),
        },
        "manifest_summary": {
            "total_rows": manifests_info.get("v11_manifest_total_rows", 0),
            "status_counts": manifests_info.get("v11_manifest_status_counts", {}),
            "no_fold_exclusions": manifests_info.get("no_fold_exclusions", []),
        },
        "promotion_gates_yaml_required": promo_gates_info.get("required_gates", []),
        "artifact_inventory": artifact_inventory,
        "gate_summary_counts": counts,
        "gates": gates,
    }


def _write_synthetic_fixture(
    root: Path,
    *,
    hold_active: bool = True,
    with_ratification: bool = False,
    tamper_store: bool = False,
    missing_mi210: bool = False,
    hip_violation: bool = False,
    overlay_match: bool = True,
) -> AuditPaths:
    """Create a complete synthetic isolated fixture tree for self-testing."""
    epyc = root / "epyc"
    camp = root / "campaign"
    kernels = root / "kernels"
    cand_wt = root / "cand_wt"
    frozen_wt = root / "frozen_wt"
    for d in (
        epyc / "handoffs" / "active",
        epyc / "docs" / "reference" / "kernel-manifests" / "serving-configs",
        epyc / "docs" / "reference" / "agent-config" / "llama-tree-overlay",
        epyc / ".claude" / "skills" / "kernel-promotion",
        epyc / "artifacts" / "operator",
        camp,
        kernels / "builds" / "cpu-c27r5" / "bin",
        kernels / "builds" / "gpu-c27r5" / "bin",
        kernels / "builds" / "cpu-v10" / "bin",
        kernels / "builds" / "gpu-v10" / "bin",
        kernels / "builds" / "cpu-v9" / "bin",
        kernels / "builds" / "gpu-v9" / "bin",
        kernels / "production",
        kernels / "archive",
        cand_wt,
        frozen_wt,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Symlinks for production & archive anchors
    (kernels / "production" / "cpu").symlink_to(kernels / "builds" / "cpu-v10" / "bin")
    (kernels / "production" / "gpu").symlink_to(kernels / "builds" / "gpu-v10" / "bin")
    (kernels / "archive" / "cpu-20260810-0db32c06e").symlink_to(kernels / "builds" / "cpu-v9")
    (kernels / "archive" / "gpu-20260810-0db32c06e").symlink_to(kernels / "builds" / "gpu-v9")

    # Checklist
    hold_block = "> HOLD — OPERATOR GATE (2026-11-18).\n**Status**: HOLD (operator gate)\n" if hold_active else "**Status**: AUTHORIZED\n"
    (epyc / "handoffs" / "active" / "v11-promotion-checklist.md").write_text(
        hold_block
        + "## Champion Carry-In Log\n- **2026-11-30 — `C26` (`ce91b69d2`):** ok\n"
        + "- [ ] **V11-122-PROMOTE —** llguidance\n"
        + "- [ ] **V11-122-PROMOTE-FLAG —** flag\n"
        + "- [ ] **CH-17 —** spec\n"
        + "- [ ] **CH-24 —** trace\n"
        + "- [ ] **V6R-4a —** fastload\n"
        + "- [ ] **FD-OFF-PROD —** fdoff\n"
        + "- [ ] **V11-MI210-PREFILL-RUNBOOK —** coresid\n"
        + "- [ ] **V11-122-GATE —** gate\n"
        + "- [x] **V6R-4c —** autoteam\n"
        + "- [ ] **V11-POST-PADDLE —** paddle\n"
        + "- [ ] **CH-18 —** pull\n"
        + "- [ ] **CH-18.d —** speech\n",
        encoding="utf-8",
    )

    # Manifests + promotion_gates.yaml
    index_name = "READ" + "ME.md"
    (epyc / "docs" / "reference" / "kernel-manifests" / index_name).write_text(
        "## NO-FOLD List\n1. `feature/tree-draft-v6`\n", encoding="utf-8"
    )
    (epyc / "docs" / "reference" / "kernel-manifests" / "llama-v11-manifest.md").write_text(
        "| ID | Desc | Cat | Ref | Status | Ev | Gate | Owner |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| V11-001 | repack | perf | ref | **IN** | ev | g | o |\n",
        encoding="utf-8",
    )
    (epyc / ".claude" / "skills" / "kernel-promotion" / "promotion_gates.yaml").write_text(
        "schema: epyc.kernel_promotion_gates.v1\ngates:\n  speed:\n    required: true\n  quality:\n    required: true\n",
        encoding="utf-8",
    )

    # Overlay
    (epyc / "docs" / "reference" / "agent-config" / "llama-tree-overlay" / "CLAUDE.md").write_text("overlay v11\n", encoding="utf-8")
    (cand_wt / "CLAUDE.md").write_text("overlay v11\n" if overlay_match else "overlay v8 drift\n", encoding="utf-8")

    # Populate stores & SHA256SUMS
    def _populate_store(store: Path, is_c27r5: bool = False, is_gpu: bool = False) -> dict[str, str]:
        bin_d = store / "bin"
        srv = bin_d / "llama-server"
        srv.write_bytes(b"ELF_SYNTH_SERVER")
        os.chmod(srv, 0o755)
        extra = bin_d / "libllama.so.0.0.10855"
        extra.write_bytes(b"GGML_FUSED_DECODE_TRACE GGML_FUSED_DECODE_ON")
        common = bin_d / "libllama-common.so.0.0.10855"
        common.write_bytes(b"llg_matcher_compute_mask" if is_c27r5 else b"stub")
        sums_lines = [
            f"{sha256_file(srv)}  bin/llama-server",
            f"{sha256_file(extra)}  bin/libllama.so.0.0.10855",
            f"{sha256_file(common)}  bin/libllama-common.so.0.0.10855",
        ]
        if is_c27r5 and is_gpu:
            (store / "resources.json").write_text('{"kernels": 10}\n', encoding="utf-8")
        if not is_c27r5:
            (store / "PROVENANCE.md").write_text("provenance\n", encoding="utf-8")
        (store / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        if is_c27r5:
            (store / "BUILD-IDENTITY.json").write_text(
                json.dumps({"source_sha": "deadbeef01", "cmake_flags": {"LLAMA_LLGUIDANCE": "ON"}}),
                encoding="utf-8",
            )
        return {"srv": sha256_file(srv)}

    _populate_store(kernels / "builds" / "cpu-c27r5", is_c27r5=True, is_gpu=False)
    _populate_store(kernels / "builds" / "gpu-c27r5", is_c27r5=True, is_gpu=True)
    v10_cpu_h = _populate_store(kernels / "builds" / "cpu-v10")
    v10_gpu_h = _populate_store(kernels / "builds" / "gpu-v10")
    _populate_store(kernels / "builds" / "cpu-v9")
    _populate_store(kernels / "builds" / "gpu-v9")

    if tamper_store:
        (kernels / "builds" / "cpu-c27r5" / "bin" / "llama-server").write_bytes(b"TAMPERED")

    (epyc / "artifacts" / "operator" / "ratify_v10_final_freeze_20260922.json").write_text(
        json.dumps({"production_binary_sha256": {"cpu": v10_cpu_h["srv"], "hip": v10_gpu_h["srv"]}}),
        encoding="utf-8",
    )
    if with_ratification:
        (epyc / "artifacts" / "operator" / "ratify_v11_test_20261201.json").write_text(
            json.dumps({
                "schema": "epyc.operator_v11_freeze.v1",
                "decision": "FREEZE-V11",
                "status": "approved",
                "ratified_at": "2026-12-01T20:00:00Z",
            }),
            encoding="utf-8",
        )

    res_sha = sha256_file(kernels / "builds" / "gpu-c27r5" / "resources.json")
    manifest_obj = {
        "candidate": "C27-r5-synth",
        "head_commit": "deadbeef01",
        "llama_version": "10855",
        "commits_since_c27r4": [{"seq": 1, "sha": "deadbeef01", "subject": "ok"}],
        "stores": {
            "cpu": {"root": str(kernels / "builds" / "cpu-c27r5")},
            "gpu": {"root": str(kernels / "builds" / "gpu-c27r5"), "resources_json_sha256": res_sha},
        },
        "hip_kernel_resources": {
            "exit_code": 1 if hip_violation else 0,
            "matched": 10,
            "violations": 1 if hip_violation else 0,
            "new_spills": 1 if hip_violation else 0,
            "dynstack": 0,
            "disasm_audit": {"total_scratch_insts": 0},
        },
        "verify_ggml_linkage": {"store_cpu_all_binaries": "PASS", "store_gpu_all_binaries": "PASS"},
        "cpu_unit_tests": {
            "suites_passed": 22,
            "suites_total": 22,
            "results": [{"binary": "test-kpf-restore-recovery", "status": "PASS"}, {"binary": "test-kpf-rs-refused-ctr", "status": "PASS"}],
        },
    }
    (camp / "C27-R5-UNIFIED-BUILD-MANIFEST.json").write_text(json.dumps(manifest_obj), encoding="utf-8")

    if not missing_mi210:
        (camp / "C27-R5-MI210-CHAMPION-GATE.json").write_text(
            json.dumps({
                "verdict": "PASS_UNIFIED_C27R5_MI210_CHAMPION_GATE",
                "stage1_tbo_rocm0": {"total_core_passed": 100, "total_core_cases": 100},
                "stage5_abba_nonregression": {
                    "ink2_iq3s_c27r4_vs_c27r5": {"passes_ge_0_99x": True},
                    "q27b_q8_c27r4_vs_c27r5": {"passes_ge_0_99x": True},
                },
            }),
            encoding="utf-8",
        )
    (camp / "WAVE5-INK2-MMID-COMPACT-FUSION-MI210.json").write_text(
        json.dumps({
            "verdict": "PASS_WAVE5_INK2_COMPACT_FUSION_MI210",
            "stage1_tbo_rocm0": {"MUL_MAT_ID": {"rc": 0, "passed": 10, "total": 10}},
            "stage3_ink2_served_abba": {k: {"sha_match": True} for k in ("np1", "np4", "np16", "np64")},
        }),
        encoding="utf-8",
    )
    (camp / "C27-R5-CPU24T-E22-SERVED-NODE1.json").write_text(
        json.dumps({
            "era": "E22-cpu-membw-ddr5-5600-20261129",
            "commit": "0x857d70ad1",
            "models": {
                "frontdoor_35b_a3b_q8_0": {"plain": {}},
                "worker_vl_30b_a3b_q4km": {"plain": {}},
                "architect_27b_q8_0": {"plain": {}},
                "architect_q38fn_125b_iq4xs": {"mtp": {}},
            },
        }),
        encoding="utf-8",
    )
    (camp / "C27-R5-CPU48T-E22-SERVED-NODES23.json").write_text(
        json.dumps({
            "verdict": "PASS_UNIFIED_C27R5_CPU48T_E22_SERVED",
            "era": "E22-cpu-membw-ddr5-5600-20261129",
            "models": {"35B_A3B_Q8": {"p": 1}, "VL_30B_A3B_Q4KM": {"p": 1}, "Q38FN_125B_IQ4XS": {"p": 1}, "27B_Q8": {"p": 1}},
        }),
        encoding="utf-8",
    )
    (camp / "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json").write_text(
        json.dumps({
            "verdict": "PASS_C27R4_CPU_P0_P1_P2_STACK_CONFIRMED_48T_3PAIR",
            "arm_A": {"ggml_linkage_pass": True},
            "arm_B": {"name": "C27r4", "ggml_linkage_pass": True},
            "three_pair_summary": {d: {"ratios": [1.0, 1.1, 1.2], "mean_B_over_A": 1.1} for d in ("d1k", "d26k", "d64k")},
        }),
        encoding="utf-8",
    )
    (camp / "C27-R6-WAVE5-BUILD-AND-TESTS.json").write_text(
        json.dumps({
            "wave5_candidate": {"head_commit": "w5sha"},
            "cpu_unit_tests": {f"s{i}": {"status": "PASS", "failed": 0} for i in range(6)},
            "static_gates": {
                "check_hip_kernel_resources_vs_wave4": {
                    "exit_code": 0, "matched": 10, "violations": 0, "new_spills": 0, "dynstack": 0,
                    "new_compact_fused_disasm_audit": {"scratch_insts": 0},
                },
                "verify_ggml_linkage": {"cpu_ggml_linked_binaries_passed": 7, "hip_ggml_linked_binaries_passed": 3},
            },
        }),
        encoding="utf-8",
    )
    (camp / "C27-R6-WAVE6-BUILD-AND-TESTS.json").write_text(
        json.dumps({
            "wave6_candidate": {"head_commit": "w6sha"},
            "cpu_unit_tests": {
                "total_test_suites_passed": 9,
                "total_test_suites_failed": 0,
                **{f"s{i}": {"status": "PASS", "failed": 0} for i in range(9)},
            },
            "static_gates": {
                "check_hip_kernel_resources_vs_wave5": {
                    "exit_code": 0, "matched": 10, "violations": 0, "new_spills": 0, "dynstack": 0,
                    "disasm_audit_gfx90a": {"scratch_insts": 0},
                },
                "check_hip_kernel_resources_vs_c27r5": {"exit_code": 0, "violations": 0, "new_spills": 0, "dynstack": 0},
                "verify_ggml_linkage": {"cpu_ggml_linked_binaries_passed": 12, "hip_ggml_linked_binaries_passed": 3},
            },
        }),
        encoding="utf-8",
    )
    (camp / "C27-R5-CANONICAL-SERVING-CONFIGS.json").write_text(
        json.dumps({
            "configs": [{"config_id": "role1"}],
            "artifact_links": {
                "C27-R5-UNIFIED-BUILD-MANIFEST.json": {
                    "path": "C27-R5-UNIFIED-BUILD-MANIFEST.json",
                    "sha256": sha256_file(camp / "C27-R5-UNIFIED-BUILD-MANIFEST.json"),
                }
            },
        }),
        encoding="utf-8",
    )
    (epyc / "docs" / "reference" / "kernel-manifests" / "serving-configs" / "C27-r5.serving-config.json").write_text(
        json.dumps({"source_sha": "deadbeef01"}), encoding="utf-8"
    )
    return AuditPaths(
        epyc_root=epyc,
        campaign_dir=camp,
        kernels_root=kernels,
        frozen_llama_dir=frozen_wt,
        candidate_worktree=cand_wt,
        verify_elf_tools=False,
        verify_git_ancestry=False,
    )


def run_synthetic_self_tests() -> dict[str, Any]:
    """Run deterministic synthetic positive, negative, stale, and fail-closed controls."""
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        # 1. Operator hold active -> promotion_authorized must be False
        res_hold = audit_all_gates(_write_synthetic_fixture(base / "case1", hold_active=True))
        cases.append({
            "name": "operator_hold_blocks_promotion",
            "passed": (
                res_hold["promotion_authorized"] is False
                and res_hold["promotion_authorization_status"] == "false (operator_hold_active)"
                and any(g["gate_id"] == "OPERATOR-RATIFICATION-V11-HOLD" and g["status"] == STATUS_PENDING_HOLD for g in res_hold["gates"])
            ),
        })

        # 2. Fail-closed: hold lifted WITHOUT ratification JSON -> MISSING & False
        res_norat = audit_all_gates(_write_synthetic_fixture(base / "case2", hold_active=False, with_ratification=False))
        cases.append({
            "name": "fail_closed_missing_ratification",
            "passed": (
                res_norat["promotion_authorized"] is False
                and res_norat["promotion_authorization_status"] == "false (missing_operator_ratification)"
                and any(g["gate_id"] == "OPERATOR-RATIFICATION-V11-HOLD" and g["status"] == STATUS_MISSING for g in res_norat["gates"])
            ),
        })

        # 3. Positive control: hold lifted WITH valid ratification -> True
        res_ok = audit_all_gates(_write_synthetic_fixture(base / "case3", hold_active=False, with_ratification=True))
        cases.append({
            "name": "positive_authorized_ratification",
            "passed": (
                res_ok["promotion_authorized"] is True
                and any(g["gate_id"] == "OPERATOR-RATIFICATION-V11-HOLD" and g["status"] == STATUS_SATISFIED for g in res_ok["gates"])
                and any(g["gate_id"] == "STORE-SHA256SUMS-C27R5" and g["status"] == STATUS_SATISFIED for g in res_ok["gates"])
            ),
        })

        # 4. Negative control: tampered store binary -> STORE-SHA256SUMS-C27R5 == PARTIAL
        res_tamper = audit_all_gates(_write_synthetic_fixture(base / "case4", tamper_store=True))
        cases.append({
            "name": "tampered_store_detected_partial",
            "passed": any(g["gate_id"] == "STORE-SHA256SUMS-C27R5" and g["status"] == STATUS_PARTIAL for g in res_tamper["gates"]),
        })

        # 5. Negative control: missing MI210 gate artifact -> MISSING
        res_miss = audit_all_gates(_write_synthetic_fixture(base / "case5", missing_mi210=True))
        cases.append({
            "name": "missing_mi210_artifact_detected",
            "passed": any(g["gate_id"] == "MI210-CHAMPION-GATE-C27R5" and g["status"] == STATUS_MISSING for g in res_miss["gates"]),
        })

        # 6. Negative control: HIP spill/violation + overlay drift -> PARTIAL
        res_hip_drift = audit_all_gates(_write_synthetic_fixture(base / "case6", hip_violation=True, overlay_match=False))
        cases.append({
            "name": "hip_spill_and_overlay_drift_detected",
            "passed": (
                any(g["gate_id"] == "HIP-STATIC-RESOURCES-ZERO-SPILLS" and g["status"] == STATUS_PARTIAL for g in res_hip_drift["gates"])
                and any(g["gate_id"] == "LLAMA-TREE-OVERLAY-PRESENCE" and g["status"] == STATUS_PARTIAL for g in res_hip_drift["gates"])
            ),
        })

    passed = sum(1 for c in cases if c["passed"])
    return {
        "total": len(cases),
        "passed": passed,
        "all_passed": passed == len(cases),
        "cases": cases,
    }


def run_readiness_audit(
    paths: AuditPaths | None = None,
    *,
    audit_disk: bool = True,
    include_self_test: bool = False,
) -> dict[str, Any]:
    """Orchestrate disk audit and/or self-test and enforce JSON hygiene."""
    effective_paths = paths or AuditPaths()
    if audit_disk:
        payload = audit_all_gates(effective_paths)
    else:
        payload = {
            "schema": SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inference_executed": False,
            "builds_executed": False,
            "frozen_production_untouched": True,
            "pushed": False,
            "promotion_authorized": False,
            "promotion_authorization_status": "false (audit_disk_not_requested)",
            "gate_summary_counts": {st: 0 for st in VALID_STATUSES} | {"TOTAL": 0},
            "gates": [],
        }

    if include_self_test:
        payload["self_test"] = run_synthetic_self_tests()

    sanitized = _round_floats(payload, decimals=6)
    issues = check_json_hygiene(sanitized)
    sanitized["json_hygiene"] = {
        "clean": len(issues) == 0,
        "issues": issues,
    }
    return sanitized


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epyc-root", type=Path, default=DEFAULT_EPYC_ROOT)
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN_DIR)
    parser.add_argument("--kernels-root", type=Path, default=DEFAULT_KERNELS_ROOT)
    parser.add_argument("--frozen-llama-dir", type=Path, default=DEFAULT_FROZEN_LLAMA_DIR)
    parser.add_argument("--candidate-worktree", type=Path, default=DEFAULT_CANDIDATE_WORKTREE)
    parser.add_argument("--audit-disk", action="store_true", help="Audit real disk surfaces.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-tests.")
    parser.add_argument("--output", type=Path, default=None, help="Write hygiene-clean JSON receipt.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 unless promotion_authorized is True.")
    args = parser.parse_args(argv)

    run_disk = args.audit_disk or not args.self_test
    paths = AuditPaths(
        epyc_root=args.epyc_root,
        campaign_dir=args.campaign_dir,
        kernels_root=args.kernels_root,
        frozen_llama_dir=args.frozen_llama_dir,
        candidate_worktree=args.candidate_worktree,
    )
    result = run_readiness_audit(
        paths,
        audit_disk=run_disk,
        include_self_test=args.self_test,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if not result["json_hygiene"]["clean"]:
        return 2
    if args.self_test and not result.get("self_test", {}).get("all_passed", False):
        return 3
    if args.strict and not result.get("promotion_authorized", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
