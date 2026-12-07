"""Durable runbook receipts, intervention handling, and fold prechecks."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

COVERED_CAP_S = 5 * 3600
NOVEL_PHASE4_CAP_S = 12 * 3600
REGRESSION_TRIAGE_CAP_S = 45 * 60


def _append(run_dir, filename, row):
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.pop("row_sha256", None)
    encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    row["row_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    with (root / filename).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return row


def _state(run_dir):
    path = Path(run_dir) / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _save_state(run_dir, state):
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "state.json.tmp"
    tmp.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, root / "state.json")


def check_stop_latch(run_dir):
    root = Path(run_dir)
    if not any((root / name).exists() for name in ("StopLatch", "STOP_LATCH", "STOP")):
        return False
    _append(root, "phase_receipts.jsonl", {"event": "OPERATOR_INTERVENTION", "reason": "StopLatch"})
    state = _state(root)
    state["status"] = "OPERATOR_INTERVENTION"
    _save_state(root, state)
    return True


def detect_and_ingest_manual_patch(run_dir, current_tree_sha, changed_paths, profiled_hotspots=None):
    root = Path(run_dir)
    state = _state(root)
    previous = state.get("last_receipt_tree_sha")
    receipts = root / "phase_receipts.jsonl"
    if previous is None and receipts.exists():
        for line in receipts.read_text().splitlines():
            previous = json.loads(line).get("tree_sha", previous)
    if previous is None:
        raise ValueError("last receipt tree SHA is required")
    if previous == current_tree_sha:
        return []
    paths = list(changed_paths)
    # Missing hotspot evidence cannot justify skipping a reprofile.
    hotspots = None if profiled_hotspots is None else set(profiled_hotspots)
    reprofile = hotspots is None or bool(set(paths) & hotspots)
    gates = (["P1"] if reprofile else []) + ["G2", "G3", "G4a"]
    _append(root, "phase_receipts.jsonl", {"event": "OPERATOR_INTERVENTION",
            "reason": "MANUAL_PATCH", "previous_tree_sha": previous,
            "tree_sha": current_tree_sha, "changed_paths": paths,
            "reprofile_required": reprofile, "rerun_gates": gates})
    state.update(last_receipt_tree_sha=current_tree_sha, rerun_gates=gates,
                 status="OPERATOR_INTERVENTION")
    _save_state(root, state)
    return gates


def record_attempt(run_dir, attempt_dict):
    row = dict(attempt_dict)
    effect = row.get("target_effect_pct")
    if isinstance(effect, bool) or not isinstance(effect, (int, float)) or not math.isfinite(effect):
        raise ValueError("target_effect_pct must be finite")
    for key in ("target_effect_basis", "lever_class"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if row["lever_class"] in ("G7", "C5"):
        depths = row.get("required_depths", [])
        if not isinstance(depths, (list, tuple, set)) or not {"d128k", "max_fit_depth"}.intersection(depths):
            raise ValueError("G7/C5 requires d128k or max_fit_depth")
    return _append(run_dir, "attempt_ledger.jsonl", row)


def evaluate_regression_ladder(target_gain_pct, min_cell_ratio, triage_attempted=False,
                               narrow_guard_applied=False):
    if min_cell_ratio >= 0.995:
        return "KEEP_PASS"
    if target_gain_pct >= 3.0 and not triage_attempted:
        return "ESCALATE_STEP1_TRIAGE_45M"
    if not narrow_guard_applied:
        return "ESCALATE_STEP2_NARROW_DISPATCH"
    return "DROP_PARETO_FLOOR"


def log_decision_telemetry(run_dir, phase, agent_tier, decision_kind, inputs_sha, outcome,
                           wall_s, deterministic_candidate=False):
    return _append(run_dir, "decision_telemetry.jsonl", locals() | {"run_dir": str(run_dir)})


def _bin_dir(root):
    return root / "bin" if (root / "bin").is_dir() else root


def _executables(directory):
    """Runbook P3: find -maxdepth 1 -type f -perm -u+x ! -name '*.so*'."""
    if not directory.is_dir():
        return set()
    return {p.name for p in directory.iterdir()
            if not p.is_symlink() and p.is_file() and p.stat().st_mode & 0o100 and ".so" not in p.name}


def _relocatable(directory, names):
    """Runbook P1 on llama-server, else the first ELF executable."""
    ordered = ["llama-server"] if "llama-server" in names else sorted(names)
    for name in ordered:
        try:
            with (directory / name).open("rb") as stream:
                if stream.read(4) != b"\x7fELF":
                    continue
            out = subprocess.run(["readelf", "-d", str(directory / name)], capture_output=True,
                                 text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return False
        paths = re.findall(r"\((?:RUNPATH|RPATH)\)[^\[]*\[([^\]]*)\]", out)
        elements = [e for path in paths for e in path.split(":")]
        return "$ORIGIN" in elements and set(elements) <= {"$ORIGIN", "/opt/rocm/lib"}
    return False


def precheck_champion_fold(build_dir, incumbent_dir=None):
    """Runbook P1-P4. P2/P3 fail closed without an incumbent; added binaries are allowed."""
    root = Path(build_dir).resolve()
    allowed = Path("/mnt/raid0/llm/kernels/builds")
    p4 = root != allowed and root.is_relative_to(allowed)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        required = set(manifest.get("required_targets", []))
        manifest_ok = True
    except (ValueError, OSError, AttributeError, TypeError):
        required, manifest_ok = set(), False
    binary_dir = _bin_dir(root)
    binaries = _executables(binary_dir)
    incumbent = _executables(_bin_dir(Path(incumbent_dir).resolve())) if incumbent_dir else set()
    missing = incumbent - binaries
    parity = bool(incumbent) and not missing
    checks = {"P1": _relocatable(binary_dir, binaries), "P2": parity and manifest_ok and required <= binaries,
              "P3": parity, "P4": p4}
    return {"schema": "epyc.runbook.champion_fold_precheck.v1", "checks": checks,
            "passed": all(checks.values()),
            "binary_set_diff": sorted(missing) if incumbent else None,
            "binaries_added": sorted(binaries - incumbent) if incumbent else None}


class PhaseRunner:
    """Resume phase progress and enforce cumulative wall-time envelopes."""

    CAPS = {"covered": COVERED_CAP_S, "novel_phase4": NOVEL_PHASE4_CAP_S,
            "regression_triage": REGRESSION_TRIAGE_CAP_S}

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.state = _state(run_dir)
        self.state.setdefault("completed_phases", [])
        self.state.setdefault("budget_used_s", {})
        _save_state(run_dir, self.state)

    def record_phase(self, phase, tree_sha, wall_s, budget="covered", outcome="PASS"):
        if check_stop_latch(self.run_dir):
            raise RuntimeError("StopLatch requires operator intervention")
        self.state = _state(self.run_dir)
        if phase not in range(6) or budget not in self.CAPS:
            raise ValueError("invalid phase or budget")
        if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)) or not math.isfinite(wall_s) or wall_s < 0:
            raise ValueError("invalid wall time")
        used = self.state.setdefault("budget_used_s", {}).get(budget, 0) + wall_s
        if used > self.CAPS[budget]:
            raise ValueError("budget exceeded")
        completed = self.state.setdefault("completed_phases", [])
        if phase and any(p not in completed for p in range(phase)):
            raise ValueError("earlier phases are incomplete")
        row = _append(self.run_dir, "phase_receipts.jsonl", {"phase": phase, "tree_sha": tree_sha,
                      "wall_s": wall_s, "budget": budget, "outcome": outcome})
        self.state["budget_used_s"][budget] = used
        self.state["last_receipt_tree_sha"] = tree_sha
        if outcome == "PASS" and phase not in completed:
            completed.append(phase)
        _save_state(self.run_dir, self.state)
        return row


def _csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv=None):
    """CLI. Exit 0: ok; 2: stop latched or precheck failed (also usage errors); 1: rejected."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, run_dir=True):
        p = sub.add_parser(name)
        if run_dir:
            p.add_argument("--run-dir", required=True)
        return p

    command("check-stop")
    p = command("record-phase")
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--tree-sha", required=True)
    p.add_argument("--wall-s", type=float, required=True)
    p.add_argument("--budget", choices=list(PhaseRunner.CAPS), default="covered")
    p.add_argument("--outcome", choices=["PASS", "FAIL"], default="PASS")
    command("record-attempt").add_argument("--json", type=Path, required=True)
    p = command("ingest-manual")
    p.add_argument("--tree-sha", required=True)
    p.add_argument("--changed-paths", type=_csv, required=True)
    p.add_argument("--hotspots", type=_csv)
    p = command("precheck-fold", run_dir=False)
    p.add_argument("--build-dir", required=True)
    p.add_argument("--incumbent-dir")
    p = command("log-telemetry")
    p.add_argument("--phase", type=int, required=True)
    for flag in ("--agent-tier", "--decision-kind", "--inputs-sha", "--outcome"):
        p.add_argument(flag, required=True)
    p.add_argument("--wall-s", type=float, required=True)
    p.add_argument("--deterministic", action="store_true")
    a = parser.parse_args(argv)

    code = 0
    try:
        if a.command == "check-stop":
            result = {"stopped": check_stop_latch(a.run_dir)}
            code = 2 if result["stopped"] else 0
        elif a.command == "record-phase":
            result = PhaseRunner(a.run_dir).record_phase(a.phase, a.tree_sha, a.wall_s, a.budget, a.outcome)
        elif a.command == "record-attempt":
            result = record_attempt(a.run_dir, json.loads(a.json.read_text()))
        elif a.command == "ingest-manual":
            result = {"rerun_gates": detect_and_ingest_manual_patch(
                a.run_dir, a.tree_sha, a.changed_paths, a.hotspots)}
        elif a.command == "precheck-fold":
            result = precheck_champion_fold(a.build_dir, a.incumbent_dir)
            code = 0 if result["passed"] else 2
        else:
            result = log_decision_telemetry(a.run_dir, a.phase, a.agent_tier, a.decision_kind,
                                            a.inputs_sha, a.outcome, a.wall_s, a.deterministic)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
