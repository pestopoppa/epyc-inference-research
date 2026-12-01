"""UFH-13 manifest schema, TE-pre-A2 escalation trigger/confound specs, and launch freeze.

Implements the offline manifest-building, validation, suite SHA sidecar, and
``FROZEN-AT-LAUNCH.sha256`` integrity verification required by ``TE-3`` and
``TE-pre-A2`` without altering the frozen OP-66 decision rule or 395-item suite SHA.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from .arms import CONSULTANT_ROLE
from .coordination import PRE_ARCHSWAP_Q_STORE_DATE, PROP6_PRE_ARCHSWAP_CONFOUND
from .pilot_pool import POOL_PATH, POOL_SHA256
from .records import MANIFEST_NAME
from .suite import EXPECTED_COUNTS, SUITE_PATH, SUITE_SHA256, file_sha256

MANIFEST_SCHEMA = "ufh13-run-manifest/v1"
SUITE_SIDECAR_NAME = "suite_questions.sha256"
FROZEN_AT_LAUNCH_NAME = "FROZEN-AT-LAUNCH.sha256"
FROZEN_AT_LAUNCH_SCHEMA = "ufh13-frozen-at-launch/v1"

_SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


class ManifestError(ValueError):
    """Raised when a UFH-13 manifest violates schema or TE-pre-A2/TE-3 invariants."""


class ManifestIntegrityError(RuntimeError):
    """Raised when ``FROZEN-AT-LAUNCH.sha256`` or sidecar verification fails."""


def a2_escalation_trigger_spec(*, a2_variant: str = "baseline") -> dict[str, Any]:
    """Return the explicit TE-pre-A2 escalation trigger and variant registration block."""
    if a2_variant not in ("baseline", "consultant_answers"):
        raise ManifestError(
            f"unknown a2_variant {a2_variant!r}; expected 'baseline' or 'consultant_answers'"
        )
    variant_status = (
        "active"
        if a2_variant == "consultant_answers"
        else "registered_optional_variant_not_active_on_baseline_A2"
    )
    return {
        "arm": "A2",
        "selected_variant": a2_variant,
        "trigger_name": (
            "x_escalation=auto Q-value + review-gate trigger post-RI-23 "
            "(pinned target architect_general; post-RI-18c active direct-stage "
            "trigger: quality_escalation)"
        ),
        "configured_body_keys": {"x_escalation": CONSULTANT_ROLE},
        "target_role": CONSULTANT_ROLE,
        "x_escalation_auto_baseline": {
            "trigger_spec": "x_escalation=auto Q-value + review-gate trigger post-RI-23",
            "q_value_and_quality_trigger": (
                "episodic-memory Q-value routing + direct-stage quality_escalation "
                "(generation_monitor + _detect_output_quality_issue)"
            ),
            "review_gate_post_ri23": (
                "RI-23 (orch e0787feb, flag thinking_roles_chat_lane at a504ba28) "
                "enabled templated, thinking-off 27B architect_critic review-gate "
                "verdict with skip_suffix."
            ),
            "ri18c_removal_note": (
                "RI-18c subsequently removed review_gate / review_gate_revision / "
                "worker_general rewrite from all five call sites (including "
                "v1_escalation) after RI-18 DROP verdict (-38.3/100 net); post-RI-18c "
                "direct-stage escalation relies on quality_escalation unless a "
                "registered consultant-answers variant is selected."
            ),
            "target_pin_note": (
                "Baseline A2 sends x_escalation=architect_general rather than "
                "x_escalation=auto so escalations target Flash-Next (:8074) instead "
                "of coder_escalation (:8083, 27B)."
            ),
        },
        "registered_consultant_answers_variants": [
            {
                "registration_id": "ufh13-a2-consultant-answers-v1",
                "arm_label": "A2_consultant_answers",
                "status": variant_status,
                "escalation_trigger": (
                    "quality_escalation_or_force_architect_general_consultant_answers"
                ),
                "answer_owner": CONSULTANT_ROLE,
                "replaces_worker_general_rewrite": True,
                "modifies_frozen_op66_rule": False,
                "op66_registration_note": (
                    "Registered as a separate optional variant per TE-pre-A2; frozen "
                    "OP-66 decision rule (X=0.75, Y=0.50, 10,000-resample stratified "
                    "paired bootstrap) is never edited."
                ),
            }
        ],
        "te_pre_a2_confound_ref": PROP6_PRE_ARCHSWAP_CONFOUND["id"],
        "te_pre_a2_status": "satisfied_in_manifest",
    }


def transport_deviation_note(transport_describe: Mapping[str, Any]) -> dict[str, Any]:
    """Record TE-3a (a) ``--transport v1`` and the superseded OpenCode-driver deviation."""
    chosen = str(transport_describe.get("transport") or "")
    if chosen == "v1":
        return {
            "chosen_transport": "v1",
            "deviation_from_prose": True,
            "superseded_driver": (
                "opencode headless per-item driver "
                "(scripts/harness/hs4_p04_acceptance.py stdin pattern)"
            ),
            "te3a_decision": (
                "TE-3a (a) (2026-09-27): --transport v1 drives /v1/chat/completions "
                "directly with pinned temperature=0, seed=42, max_tokens=16384; "
                "OpenCode's epyc plugin forwards only x_* keys and cannot pin "
                "seed/temperature per request."
            ),
            "metric_consequence": (
                "Wall (Metric 3) runs from /v1 request start to final answer rather "
                "than OpenCode run start; OpenCode system prompt is absent from all "
                "arms equally (constant across A0/A1/A2)."
            ),
        }
    return {
        "chosen_transport": chosen or "unknown",
        "deviation_from_prose": False,
        "superseded_driver": None,
        "te3a_decision": "Uses OpenCode headless transport directly.",
        "metric_consequence": "OpenCode system prompt present across all arms.",
    }


def decision_rule_freeze_spec() -> dict[str, Any]:
    """Frozen OP-66 decision rule attestation (read-only; never mutated)."""
    return {
        "registration": "OP-66 (2026-09-27, frozen)",
        "X": 0.75,
        "Y": 0.50,
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": 20260927,
        "stratified_by": ["gpqa", "mmlu_pro"],
        "expected_counts": dict(EXPECTED_COUNTS),
        "quality_quantum_definition": (
            "1/n_suite per MEASUREMENT.md:136 (0.005 on MMLU-Pro n=200, "
            "1/195 ~= 0.005128 on GPQA n=195); pooled quantum = 1/395"
        ),
        "frozen_rule_modified": False,
    }


def collect_freeze_provenance(
    *,
    model_registry_path: Path | None = None,
    episodic_db_path: Path | None = None,
    pilot_pool_path: Path = POOL_PATH,
) -> dict[str, Any]:
    """Collect optional read-only freeze-time provenance digests (no network/inference)."""
    provenance: dict[str, Any] = {
        "pilot_pool_path": str(pilot_pool_path.resolve()) if pilot_pool_path.exists() else None,
        "pilot_pool_sha256": (
            file_sha256(pilot_pool_path) if pilot_pool_path.is_file() else POOL_SHA256
        ),
    }
    if model_registry_path is not None and model_registry_path.is_file():
        provenance["model_registry_path"] = str(model_registry_path.resolve())
        provenance["model_registry_sha256"] = file_sha256(model_registry_path)
    if episodic_db_path is not None and episodic_db_path.is_file():
        stat = episodic_db_path.stat()
        provenance["episodic_db_path"] = str(episodic_db_path.resolve())
        provenance["episodic_db_sha256"] = file_sha256(episodic_db_path)
        provenance["episodic_db_size_bytes"] = stat.st_size
    return provenance


def validate_manifest_schema(
    manifest: Mapping[str, Any],
    *,
    allow_cleared_prop6: bool = True,
    require_frozen_suite_sha: bool = True,
) -> None:
    """Validate TE-3 and TE-pre-A2 requirements on a UFH-13 manifest."""
    required = (
        "manifest_schema",
        "runner",
        "run_id",
        "pilot",
        "arms",
        "generation",
        "enable_thinking",
        "seed",
        "items",
        "suite_path",
        "suite_sha256",
        "scorer_path",
        "scorer_sha256",
        "orchestrator_commit",
        "transport",
        "transport_deviation",
        "decision_rule_freeze",
        "confounds",
    )
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ManifestError(f"manifest missing required keys: {missing}")

    if manifest["manifest_schema"] != MANIFEST_SCHEMA:
        raise ManifestError(
            f"manifest_schema {manifest['manifest_schema']!r} != {MANIFEST_SCHEMA!r}"
        )

    if require_frozen_suite_sha and manifest["suite_sha256"] != SUITE_SHA256:
        raise ManifestError(
            f"suite_sha256 {manifest['suite_sha256']!r} != frozen {SUITE_SHA256!r}"
        )

    rule = manifest["decision_rule_freeze"]
    if not isinstance(rule, Mapping):
        raise ManifestError("decision_rule_freeze must be a mapping")
    if rule.get("X") != 0.75 or rule.get("Y") != 0.50 or rule.get("frozen_rule_modified") is not False:
        raise ManifestError("decision_rule_freeze violates frozen OP-66 rule invariants")

    transport = manifest["transport"]
    deviation = manifest["transport_deviation"]
    if not isinstance(transport, Mapping) or not isinstance(deviation, Mapping):
        raise ManifestError("transport and transport_deviation must be mappings")
    if deviation.get("chosen_transport") != transport.get("transport"):
        raise ManifestError("transport_deviation.chosen_transport mismatches transport.transport")
    if transport.get("transport") == "v1" and deviation.get("deviation_from_prose") is not True:
        raise ManifestError("v1 transport must record deviation_from_prose=True")

    confounds = manifest["confounds"]
    if not isinstance(confounds, list) or not confounds:
        raise ManifestError("confounds must be a non-empty list")
    prop6 = next(
        (
            c
            for c in confounds
            if isinstance(c, Mapping) and c.get("id") == PROP6_PRE_ARCHSWAP_CONFOUND["id"]
        ),
        None,
    )
    if prop6 is None:
        raise ManifestError("confounds missing prop6_pre_archswap_q_store entry")
    valid_statuses = (
        {"declared_confound", "cleared_post_archswap_retrain"}
        if allow_cleared_prop6
        else {"declared_confound"}
    )
    if prop6.get("status") not in valid_statuses:
        raise ManifestError(f"invalid prop6 confound status: {prop6.get('status')!r}")
    if prop6.get("status") == "declared_confound" and (
        prop6.get("q_store_newest_date") != PRE_ARCHSWAP_Q_STORE_DATE
    ):
        raise ManifestError(
            f"declared pre-ARCHSWAP confound must record {PRE_ARCHSWAP_Q_STORE_DATE}"
        )

    arms = manifest["arms"]
    if isinstance(arms, Mapping) and "A2" in arms:
        a2_trig = manifest.get("a2_escalation_trigger")
        if not isinstance(a2_trig, Mapping):
            raise ManifestError("A2 arm requires manifest['a2_escalation_trigger']")
        if not a2_trig.get("trigger_name"):
            raise ManifestError("a2_escalation_trigger missing trigger_name")
        auto_base = a2_trig.get("x_escalation_auto_baseline")
        if not isinstance(auto_base, Mapping) or "x_escalation=auto" not in str(
            auto_base.get("trigger_spec") or ""
        ):
            raise ManifestError("a2_escalation_trigger missing x_escalation=auto baseline spec")
        variants = a2_trig.get("registered_consultant_answers_variants")
        if not isinstance(variants, list) or not variants:
            raise ManifestError("a2_escalation_trigger must document registered variants")
        for variant in variants:
            if not isinstance(variant, Mapping) or variant.get("modifies_frozen_op66_rule") is not False:
                raise ManifestError("registered A2 variant must not modify frozen OP-66 rule")


def write_suite_sidecar(
    sidecar_path: Path,
    *,
    suite_path: Path = SUITE_PATH,
    expected_sha256: str = SUITE_SHA256,
) -> str:
    """Write ``suite_questions.sha256`` after verifying ``suite_path`` matches ``expected_sha256``."""
    resolved = suite_path.resolve()
    actual = file_sha256(resolved)
    if actual != expected_sha256:
        raise ManifestIntegrityError(
            f"{resolved}: sha256 {actual} != expected {expected_sha256}"
        )
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(f"{actual}  {resolved}\n", encoding="utf-8")
    return actual


def freeze_manifest(
    out_dir: Path,
    manifest: Mapping[str, Any],
    *,
    suite_path: Path = SUITE_PATH,
    scorer_path: Path | None = None,
    pilot_pool_path: Path | None = POOL_PATH,
    frozen_at: str | None = None,
    allow_cleared_prop6: bool = True,
) -> dict[str, Any]:
    """Write deterministic ``run_manifest.json``, suite SHA sidecar, and ``FROZEN-AT-LAUNCH.sha256``."""
    validate_manifest_schema(manifest, allow_cleared_prop6=allow_cleared_prop6)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_payload = dict(manifest)
    if frozen_at is not None:
        manifest_payload["frozen_at"] = frozen_at
    manifest_payload["suite_sidecar_name"] = SUITE_SIDECAR_NAME

    manifest_path = out_dir / MANIFEST_NAME
    sidecar_path = out_dir / SUITE_SIDECAR_NAME
    frozen_path = out_dir / FROZEN_AT_LAUNCH_NAME

    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    suite_sha = write_suite_sidecar(
        sidecar_path,
        suite_path=suite_path,
        expected_sha256=str(manifest_payload["suite_sha256"]),
    )

    entries: list[tuple[str, str]] = [
        (file_sha256(manifest_path), MANIFEST_NAME),
        (file_sha256(sidecar_path), SUITE_SIDECAR_NAME),
        (suite_sha, str(suite_path.resolve())),
    ]
    resolved_scorer = (
        scorer_path.resolve()
        if scorer_path is not None
        else Path(str(manifest_payload["scorer_path"])).resolve()
    )
    if resolved_scorer.is_file():
        scorer_sha = file_sha256(resolved_scorer)
        if scorer_sha != manifest_payload["scorer_sha256"]:
            raise ManifestIntegrityError(
                f"{resolved_scorer}: sha256 {scorer_sha} != manifest {manifest_payload['scorer_sha256']}"
            )
        entries.append((scorer_sha, str(resolved_scorer)))
    if pilot_pool_path is not None and pilot_pool_path.is_file():
        resolved_pool = pilot_pool_path.resolve()
        entries.append((file_sha256(resolved_pool), str(resolved_pool)))

    lines = [f"{digest}  {target}" for digest, target in entries]
    footer = f"# schema={FROZEN_AT_LAUNCH_SCHEMA} run_id={manifest_payload['run_id']}"
    if frozen_at is not None:
        footer += f" frozen_at={frozen_at}"
    lines.append(footer)
    frozen_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "freeze_dir": str(out_dir.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "suite_sidecar_path": str(sidecar_path.resolve()),
        "suite_sidecar_sha256": file_sha256(sidecar_path),
        "frozen_at_launch_path": str(frozen_path.resolve()),
        "frozen_at_launch_sha256": file_sha256(frozen_path),
        "verified_entries": len(entries),
    }


def _parse_sha256_file(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise ManifestIntegrityError(f"missing checksum file: {path}")
    entries: list[tuple[str, str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SHA256_LINE_RE.match(raw.rstrip("\n"))
        if not match:
            raise ManifestIntegrityError(f"{path}:{lineno}: malformed sha256 line: {raw!r}")
        entries.append((match.group(1), match.group(2)))
    if not entries:
        raise ManifestIntegrityError(f"{path}: contains no checksum entries")
    return entries


def verify_frozen_manifest(
    freeze_dir: Path,
    *,
    allow_cleared_prop6: bool = True,
    require_frozen_suite_sha: bool = True,
) -> dict[str, Any]:
    """Verify ``FROZEN-AT-LAUNCH.sha256``, suite sidecar, and ``run_manifest.json``."""
    frozen_path = freeze_dir / FROZEN_AT_LAUNCH_NAME
    manifest_path = freeze_dir / MANIFEST_NAME
    sidecar_path = freeze_dir / SUITE_SIDECAR_NAME

    entries = _parse_sha256_file(frozen_path)
    targets_seen: set[str] = set()
    verified: list[dict[str, str]] = []
    for expected_sha, raw_target in entries:
        target_path = Path(raw_target)
        resolved = target_path if target_path.is_absolute() else (freeze_dir / target_path)
        if not resolved.is_file():
            raise ManifestIntegrityError(f"frozen artifact missing: {resolved}")
        actual_sha = file_sha256(resolved)
        if actual_sha != expected_sha:
            raise ManifestIntegrityError(
                f"checksum mismatch for {raw_target}: actual {actual_sha} != frozen {expected_sha}"
            )
        targets_seen.add(raw_target)
        verified.append({"target": raw_target, "sha256": actual_sha})

    for required_local in (MANIFEST_NAME, SUITE_SIDECAR_NAME):
        if required_local not in targets_seen:
            raise ManifestIntegrityError(
                f"{frozen_path} missing required entry {required_local!r}"
            )

    sidecar_entries = _parse_sha256_file(sidecar_path)
    if len(sidecar_entries) != 1:
        raise ManifestIntegrityError(f"{sidecar_path}: expected 1 entry, got {len(sidecar_entries)}")
    sidecar_sha, sidecar_target = sidecar_entries[0]
    if require_frozen_suite_sha and sidecar_sha != SUITE_SHA256:
        raise ManifestIntegrityError(
            f"{sidecar_path}: sha256 {sidecar_sha} != frozen {SUITE_SHA256}"
        )
    sidecar_target_path = Path(sidecar_target)
    if not sidecar_target_path.is_file():
        raise ManifestIntegrityError(f"suite sidecar target missing: {sidecar_target_path}")
    actual_suite_sha = file_sha256(sidecar_target_path)
    if actual_suite_sha != sidecar_sha:
        raise ManifestIntegrityError(
            f"suite sidecar target drifted: {actual_suite_sha} != {sidecar_sha}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_schema(
        manifest,
        allow_cleared_prop6=allow_cleared_prop6,
        require_frozen_suite_sha=require_frozen_suite_sha,
    )
    if manifest["suite_sha256"] != sidecar_sha:
        raise ManifestIntegrityError(
            f"manifest suite_sha256 {manifest['suite_sha256']} != sidecar {sidecar_sha}"
        )

    return {
        "status": "verified",
        "freeze_dir": str(freeze_dir.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "suite_sidecar_sha256": file_sha256(sidecar_path),
        "frozen_at_launch_sha256": file_sha256(frozen_path),
        "suite_sha256": sidecar_sha,
        "verified_entries": verified,
        "run_id": manifest["run_id"],
    }
