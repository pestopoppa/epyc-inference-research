"""Adjudicate a Wave-33 bulk stack from offline and measurement evidence."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path

from . import ddmin_bisect, gap_budget, lint_lever_sprawl, phase_runner, self_hash
from .bulk_planner import SCHEMA as MANIFEST_SCHEMA

SCHEMA = "epyc.runbook.bulk_wave_receipt.v1"
OFFLINE_GATES = (
    "branch_capabilities", "sprawl_lint", "spill_gate", "gfx90a_hazard",
    "wave64_preflight", "hip_contracts", "poisoned_boundary_oracle",
)
VOID = "VOID_INVALID_MEASUREMENT"


def _gate_result(value):
    if isinstance(value, dict):
        return {**value, "ok": value.get("ok") is True}
    return {"ok": value is True, "status": "MISSING_EVIDENCE" if value is None else (
        "PASS" if value is True else "FAIL")}


def _sprawl_check(repo_dir, baseline_json, diff):
    try:
        registered = lint_lever_sprawl.registered_envs(repo_dir / "ggml/src/ggml-lever-registry.def")
        violations, warnings = lint_lever_sprawl.lint_whole_tree(repo_dir, registered, baseline_json)
        if diff:
            violations.extend(lint_lever_sprawl.lint_diff(diff, registered))
        return {"ok": not violations, "violations": sorted(violations), "warnings": sorted(warnings)}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def _candidate_levers(candidate):
    return candidate.get("levers", [candidate.get("lever", candidate["id"])])


def run_offline_gate_pack(manifest: dict, gate_results: dict | None = None,
                          repo_dir: Path | None = None, baseline_json: Path | None = None) -> dict:
    """Combine wave-wide and lane/candidate evidence. Missing required gates fail closed."""
    evidence = dict(gate_results or {})
    if repo_dir is not None:
        root = Path(repo_dir)
        if "branch_capabilities" not in evidence:
            evidence["branch_capabilities"] = phase_runner.check_branch_capabilities(root)
        if "sprawl_lint" not in evidence:
            evidence["sprawl_lint"] = _sprawl_check(root, baseline_json, manifest.get("diff"))
    checks = {name: _gate_result(evidence.get(name)) for name in OFFLINE_GATES}
    selected = manifest.get("selected_wave", [])
    lane_checks = {}
    for candidate in selected:
        candidate_id = candidate["id"]
        lane = candidate.get("lane", "X")
        local = (
            evidence.get("lanes", {}).get(lane, {}),
            evidence.get("candidates", {}).get(candidate_id, {}),
            candidate.get("gate_results", {}),
        )
        lane_checks[candidate_id] = {}
        for name in OFFLINE_GATES:
            results = ([checks[name]] if name in evidence else [])
            results.extend(_gate_result(source[name]) for source in local if name in source)
            lane_checks[candidate_id][name] = {
                "ok": bool(results) and all(result["ok"] for result in results),
                "evidence": results,
            }

    failures = {}
    for candidate in selected:
        candidate_id = candidate["id"]
        failed = [name for name, result in lane_checks[candidate_id].items() if not result["ok"]]
        if failed:
            lane = candidate.get("lane", "X")
            failures.setdefault(lane, {})[candidate_id] = failed

    admitted = []
    rejected = []
    for lane, failed in failures.items():
        rejected.append({"lane": lane, "failed_candidates": failed,
                         "failed_gates": [name for name in OFFLINE_GATES
                                          if any(name in gates for gates in failed.values())]})
    for candidate in selected:
        if candidate.get("lane", "X") in failures:
            continue
        admitted.extend(_candidate_levers(candidate))
    admitted = list(dict.fromkeys(admitted))
    return {"ok": bool(admitted), "stage": 1, "admitted_levers": admitted,
            "rejected_lanes": rejected, "gate_checks": checks, "candidate_gate_checks": lane_checks}


def _lever_specs(all_lever_specs, names):
    if all_lever_specs is None:
        return [ddmin_bisect.LeverSpec(name, "") for name in names]
    return [ddmin_bisect.LeverSpec(**spec) if isinstance(spec, dict) else spec
            for spec in all_lever_specs]


def _override(specs, active):
    override = ddmin_bisect.format_lever_override(specs, active)
    disabled = set(override.removeprefix("disable=").split(","))
    return override, [lever for lever in active if lever not in disabled]


def _graph_check(observation):
    graph = observation.get("graph_reuse", observation)
    if not isinstance(graph, dict) or not all(key in graph for key in ("base_reuses", "cand_reuses")):
        return False
    baseline, candidate = graph["base_reuses"], graph["cand_reuses"]
    saved = graph.get("work_saved_pct", observation.get("work_saved_pct", 0.0))
    return all(gap_budget._is_number(value) for value in (baseline, candidate, saved)) and min(
        baseline, candidate) >= 0 and gap_budget.check_graph_reuse(
            baseline, candidate, work_saved_pct=saved)["ok"]


def run_batched_witness_kld_screen(admitted_levers: list[str], lever_observations: dict[str, dict],
                                   all_lever_specs=None) -> dict:
    """Read graph reuse counts from each observation or its graph_reuse mapping."""
    specs = _lever_specs(all_lever_specs, admitted_levers)
    dropped = {}
    for lever in admitted_levers:
        observation = lever_observations.get(lever, {})
        witness = observation.get("witness", {lever: observation})
        unengaged, _ = ddmin_bisect.check_witness([lever], witness)
        fallback = observation.get("fallback_share_pct")
        checks = {
            "witness_unengaged": not unengaged,
            "fallback_share_pct": gap_budget._is_number(fallback) and 0 <= fallback <= 1.0,
            "graph_reuse": _graph_check(observation),
            "kld_failed": observation.get("kld_passed") is True,
            "untargeted_canary_failed": (not observation.get("dispatch_ladder_edit")
                                         or observation.get("untargeted_canary_passed") is True),
            "vram_over_budget": observation.get("vram_within_budget") is True,
        }
        reasons = [reason for reason, passed in checks.items() if not passed]
        if reasons:
            dropped[lever] = reasons
    active = [lever for lever in admitted_levers if lever not in dropped]
    _, active_specs = _override(specs, active)
    _, conflict_pairs = ddmin_bisect.check_witness(
        [spec for spec in specs if spec.id in active_specs], {})
    conflicts = {lever for pair in conflict_pairs for lever in pair}
    for lever in active:
        if lever in conflicts:
            dropped[lever] = ["lever_conflict"]
    override, survivors = _override(specs, [lever for lever in active if lever not in conflicts])
    for lever in active:
        if lever not in survivors and lever not in dropped:
            dropped[lever] = ["disabled_dependency"]
    return {"stage": 2, "surviving_levers": survivors,
            "dropped_stage2": [{"lever": lever, "reasons": dropped[lever]}
                               for lever in admitted_levers if lever in dropped],
            "override_spec": override, "rebuilds": 0}


def _thermal_checks(abba):
    device = abba.get("device", abba.get("substrate"))
    hbm = "hbm_temp_c" in abba
    dimm = "peak_dimm_c" in abba or "dimm_temp_c" in abba
    checks = {}
    if hbm or device in ("gpu", "hip", "mi210", "hybrid", "both") or (not dimm and device != "cpu"):
        temp = abba.get("hbm_temp_c")
        checks["gpu"] = gap_budget.check_gpu_thermal(temp)
        if not gap_budget._is_number(temp):
            checks["gpu"]["hbm_temp_c"] = None
    if dimm or device in ("cpu", "hybrid", "both"):
        temp = abba.get("peak_dimm_c", abba.get("dimm_temp_c"))
        valid = gap_budget._is_number(temp)
        checks["cpu"] = {"ok": valid and temp < gap_budget.DIMM_LIMIT_C,
                         "peak_dimm_c": temp if valid else None}
    return checks


def _trial_callback(callback, specs, trials):
    """Support the existing subset callback plus an optional override_spec keyword."""
    try:
        inspect.signature(callback).bind([], override_spec="")
    except (TypeError, ValueError):
        takes_override = False
    else:
        takes_override = True

    def trial(subset):
        override, active = _override(specs, subset)
        trials.append({"active_levers": active, "override_spec": override})
        if takes_override:
            return callback(active, override_spec=override)
        return callback(active)

    return trial


def run_compound_stack_adjudication(surviving_levers: list[str], all_lever_specs,
                                    abba_result: dict, test_fn=None, measure_fn=None,
                                    run_loo_min_levers: int = 4, min_ratio: float = 0.995) -> dict:
    """Adjudicate ABBA and run subset trials. test_fn returns True for failure.

    Trial callbacks receive active lever IDs and may accept an override_spec keyword.
    """
    specs = _lever_specs(all_lever_specs, surviving_levers)
    override, active = _override(specs, surviving_levers)
    thermal = _thermal_checks(abba_result)
    noisy = abba_result.get("noisy_incumbent_passed") is True
    result = {"stage": 3, "thermal_checks": thermal, "noisy_incumbent_passed": noisy,
              "rebuilds": 0, "trials": [], "override_spec": override,
              "clean_surviving_levers": active, "culprit_subset": []}
    invalid = [f"{device}_thermal" for device, check in thermal.items() if not check["ok"]]
    if not noisy:
        invalid.append("noisy_incumbent")
    ratios = abba_result.get("ratios", abba_result.get("cell_ratios", []))
    if isinstance(ratios, dict):
        ratios = list(ratios.values())
    gain, target = abba_result.get("net_gain_pct"), abba_result.get("target_effect_pct")
    if (not ratios or not all(gap_budget._is_number(ratio) for ratio in ratios)
            or not gap_budget._is_number(gain) or not gap_budget._is_number(target)):
        invalid.append("missing_or_invalid_abba")
    if invalid:
        return {**result, "status": VOID, "invalid_reasons": invalid}
    result["net_gain_pct"] = gain

    if min(ratios) < min_ratio or gain < target:
        result["status"] = "FAIL"
        if test_fn is not None and active:
            trial = _trial_callback(test_fn, specs, result["trials"])
            if not trial(active):
                return {**result, "localization_status": "FAILURE_NOT_REPRODUCED"}

            def fails(subset):
                return subset == active or trial(subset)

            culprit, _, _ = ddmin_bisect.ddmin_localize(active, fails, specs)
            result["culprit_subset"] = culprit
            if culprit:
                keep = [lever for lever in active if lever not in culprit]
                result["override_spec"], result["clean_surviving_levers"] = _override(specs, keep)
        return result

    result["status"] = "PASS"
    if len(active) >= run_loo_min_levers and measure_fn is not None:
        trial = _trial_callback(measure_fn, specs, result["trials"])
        baseline = abba_result.get("baseline_score", 100.0)
        regime = abba_result.get("target_regime")
        target_baseline = baseline[regime] if isinstance(baseline, dict) else baseline
        stacked = abba_result.get("stacked_score", target_baseline * (1 + gain / 100))
        # Wave-33 requests LOO even for stacks above the helper's prediction trigger.
        marginal, _, _ = ddmin_bisect.loo_performance_screen(
            active, regime, trial, baseline, stacked, math.inf)
        stacked_target = stacked[regime] if isinstance(stacked, dict) else stacked
        rounding_pct = math.ulp(stacked_target) / target_baseline * 100
        free_riders = [lever for lever in active if marginal[lever] <= rounding_pct]
        keep = [lever for lever in active if lever not in free_riders]
        result["override_spec"], result["clean_surviving_levers"] = _override(specs, keep)
        result["loo"] = {"marginal_pct": marginal, "pruned_levers": free_riders}
    return result


def run_bulk_wave(manifest: dict, gate_results=None, lever_observations=None, all_lever_specs=None,
                  abba_result=None, repo_dir: Path | None = None, baseline_json: Path | None = None,
                  test_fn=None, measure_fn=None, dry_run: bool = False) -> dict:
    """Drive a wave using explicit inputs or the manifest's evidence mapping.

    Evidence keys are gate_results, lever_observations, all_lever_specs and abba_result.
    Dry runs evaluate recorded evidence without invoking measurement callbacks.
    """
    manifest_hash = self_hash(manifest)["self_sha256"]
    if "self_sha256" in manifest and manifest["self_sha256"] != manifest_hash:
        raise ValueError("bulk wave manifest hash mismatch")
    if "schema" in manifest and manifest["schema"] != MANIFEST_SCHEMA:
        raise ValueError("unsupported bulk wave manifest schema")

    evidence = manifest.get("evidence", {})
    gates = gate_results if gate_results is not None else evidence.get("gate_results")
    stage1 = run_offline_gate_pack(manifest, gates, repo_dir, baseline_json)
    receipt = {"schema": SCHEMA, "manifest_sha256": manifest_hash, "dry_run": dry_run,
               "stage1": stage1, "stage2": None, "stage3": None, "stage4": None,
               "next_action": "BLOCKED_OFFLINE"}
    if not stage1["ok"]:
        return self_hash(receipt)

    observations = (lever_observations if lever_observations is not None
                    else evidence.get("lever_observations", {}))
    specs = all_lever_specs if all_lever_specs is not None else evidence.get("all_lever_specs")
    if specs is None:
        names = [name for candidate in manifest["selected_wave"] for name in _candidate_levers(candidate)]
        specs = _lever_specs(None, dict.fromkeys(names))
    stage2 = run_batched_witness_kld_screen(stage1["admitted_levers"], observations, specs)
    receipt["stage2"] = stage2
    action, reason = "REPROFILE_AND_RERANK", "no_surviving_levers"
    if stage2["surviving_levers"]:
        abba = abba_result if abba_result is not None else evidence.get("abba_result", {})
        stage3 = run_compound_stack_adjudication(
            stage2["surviving_levers"], specs, abba,
            test_fn=None if dry_run else test_fn, measure_fn=None if dry_run else measure_fn)
        receipt["stage3"] = stage3
        if stage3["status"] == VOID:
            action, reason = "VOID_RERUN_THERMAL", "invalid_measurement"
        elif stage3["status"] == "FAIL":
            reason = "compound_abba_failed"
        elif not stage3["clean_surviving_levers"]:
            reason = "no_levers_after_loo"
        elif stage3["net_gain_pct"] >= 15.0:
            reason = "bulk_gain_at_least_15_pct"
        elif manifest.get("active_rung") == "B0":
            reason = "baseline_repair"
        else:
            action, reason = "READY_FOR_ATTEST_FOLD", "compound_abba_passed"
    receipt["stage4"] = {"stage": 4, "reason": reason, "reprofile_required": action == "REPROFILE_AND_RERANK"}
    receipt["next_action"] = action
    return self_hash(receipt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="replay only the manifest's evidence")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        receipt = run_bulk_wave(json.loads(args.manifest.read_text()), repo_dir=args.repo,
                                baseline_json=args.baseline_json, dry_run=args.dry_run)
        result = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        if args.out:
            args.out.write_text(result)
        else:
            print(result, end="")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
