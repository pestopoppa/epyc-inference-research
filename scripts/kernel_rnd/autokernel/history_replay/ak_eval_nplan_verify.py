#!/usr/bin/env python3
"""AK-EVAL-NPLAN: offline verification of pre-registered pair counts from stored calibration rows.

Zero live LLM/GPU/CPU inference. Audits and verifies ``autokernel.loop.sample_size``
and its wiring in ``run._planned_bench_pairs``, ``bench.compare``, and
``serving._matched_plan`` / ``serving.comparison_instrument_matches`` across:

  1. All 9 real calibrated bench surfaces (2 built-in ``bench.MEASURED_FLOOR_PCT``
     tables + all 7 store-written ``loop-memory/calibration/*.json`` A/A tables),
     verifying that ``plan_pairs`` picks the exact smallest ``n in [n_min, n_max]``
     whose ``run.noise_floor_pct(surface, n, model, store=...)`` is strictly below
     the hypothesis's declared ``expected_outcome.min_effect_fraction`` (``n_min``
     when none, ``n_max`` cap when target is below floor at ``n_max``).
  2. Uncalibrated surface refusal in both ``sample_size.plan_pairs`` (raises
     ``sample_size.Uncalibrated``) and ``run._planned_bench_pairs`` (returns
     ``pairs_basis`` with ``refused`` reason, never fabricates a floor, leaves
     ``futility=None``).
  3. Matched-plan predeclaration validation via ``serving._matched_plan`` and
     ``serving.comparison_instrument_matches`` for every distinct planned ``n``
     chosen by the real calibration sweep — both ``fixed_pairs`` and composed
     with ``AK-EVAL-FUT`` (``fixed_pairs+futility_only.v1``) — plus rejection of
     post-declaration ``N`` mutation.
  4. Post-pair-1 ``N`` immutability on ``bench.compare``: verifies ``noise_floor_pct``
     is consulted strictly before pair 1 (zero calls during measurement), ``pairs``
     and ``pairs_basis["pairs"]`` never move on near-bar, winning, or
     futility-stopped candidates, and retained rows pass
     ``comparison_validation.validate_comparison``.

Writes ``/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-EVAL-NPLAN.json``
with zero raw integer literals >= 10^11 and zero ephemeral ``/tmp/`` paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Sequence
from unittest import mock

from ..loop import bench, comparison_validation, futility, run as ak_run, run_args, sample_size, serving
from ..loop import loop as ak_loop

SCHEMA = "epyc.autokernel.eval_nplan_verify.v1"
TASK_ID = "AK-EVAL-NPLAN"
HANDOFF_ANCHOR = "handoffs/active/autokernel-loop.md:60-65"

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
RESEARCH_REPO = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = RESEARCH_REPO / "data/c26-campaign-20261130/AK-EVAL-NPLAN.json"

TARGET_EFFECTS_PCT: tuple[float | None, ...] = (None, 3.0, 2.0, 1.5, 1.0, 0.5)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def assert_json_clean(payload: Any) -> None:
    """Enforce zero raw integer literals >= 10^11 and zero ephemeral /tmp/ paths."""
    raw = json.dumps(payload, sort_keys=True, allow_nan=False)
    if re.search(r"(?<![a-zA-Z0-9_/-])/tmp/", raw):
        raise ValueError("ephemeral /tmp/ path detected in durable JSON payload")

    def walk(obj: Any, trail: str) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, int):
            if abs(obj) >= 10**11:
                raise ValueError(f"integer literal >= 10^11 at {trail}: {obj}")
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{trail}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{trail}[{idx}]")

    walk(payload, "$")
    for match in re.finditer(r'(?<!["\w.-])(-?\d+)(?!["\w.])', raw):
        if abs(int(match.group(1))) >= 10**11:
            raise ValueError(f"raw integer literal >= 10^11 in JSON: {match.group(0)}")


def _hypothesis(fraction: Any) -> ak_loop.Hypothesis:
    expected = None if fraction is None else {"direction": "improve", "min_effect_fraction": fraction}
    return ak_loop.Hypothesis("nplan-check", "statement", "falsifier", "tg128", "ggml/src/x.c", expected_outcome=expected)


def discover_real_calibrated_surfaces(
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
) -> list[dict[str, Any]]:
    """Collect built-in and store-written real bench calibration tables."""
    entries: list[dict[str, Any]] = []
    builtin_model = f"/mnt/raid0/llm/models/{bench.MEASURED_FLOOR_MODEL_STEM}.gguf"
    for surface in sorted(bench.MEASURED_FLOOR_PCT):
        entries.append(
            {
                "surface": surface,
                "model_stem": bench.MEASURED_FLOOR_MODEL_STEM,
                "model_path": builtin_model,
                "store": None,
                "source": "builtin:bench.MEASURED_FLOOR_PCT",
                "calibration_sha256": None,
            }
        )

    store = ak_root / "loop-memory"
    cal_dir = store / "calibration"
    if cal_dir.is_dir():
        for path in sorted(cal_dir.glob("*.json")):
            body = json.loads(path.read_text(encoding="utf-8"))
            surf = str(body.get("surface") or "")
            model_str = str(body.get("model") or "")
            if not surf or not model_str:
                continue
            rows = bench.floor_rows(surf, model_str, store)
            if rows is None:
                continue
            entries.append(
                {
                    "surface": surf,
                    "model_stem": Path(model_str).stem,
                    "model_path": model_str,
                    "store": store,
                    "source": f"store:loop-memory/calibration/{path.name}",
                    "calibration_sha256": sha256_file(path),
                }
            )
    return entries


def verify_real_calibration_sweep(
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    effects_pct: Sequence[float | None] = TARGET_EFFECTS_PCT,
) -> tuple[list[dict[str, Any]], set[int], bool]:
    """Run ``sample_size.plan_pairs`` over every real calibrated surface and verify minimality."""
    surfaces = discover_real_calibrated_surfaces(ak_root)
    matrix: list[dict[str, Any]] = []
    distinct_ns: set[int] = set()
    all_minimal = True

    for entry in surfaces:
        surf = entry["surface"]
        model = entry["model_path"]
        store = entry["store"]

        def floor_fn(n: int, s: str = surf, m: str = model, st: Path | None = store) -> float | None:
            return ak_run.noise_floor_pct(s, n, m, store=st)

        raw_rows = bench.floor_rows(surf, model, store) or {}
        floors_at = {str(n): round(float(floor_fn(n)), 4) for n in (1, 5, 9, 16, 20)}
        plans: list[dict[str, Any]] = []
        for target_pct in effects_pct:
            hyp = _hypothesis(None if target_pct is None else target_pct / 100.0)
            extracted = sample_size.target_effect_pct(hyp)
            basis = sample_size.plan_pairs(floor_fn, extracted)
            chosen_n = basis["pairs"]
            distinct_ns.add(chosen_n)

            # Independently verify minimality in [N_MIN, N_MAX].
            if target_pct is None:
                minimal_ok = chosen_n == sample_size.N_MIN and basis["rule"] == "n_min_no_declared_effect"
            else:
                expected_n = next(
                    (n for n in range(sample_size.N_MIN, sample_size.N_MAX + 1) if floor_fn(n) < target_pct),
                    None,
                )
                if expected_n is None:
                    minimal_ok = (
                        chosen_n == sample_size.N_MAX
                        and basis["rule"] == "n_max_cap_target_below_floor"
                    )
                else:
                    minimal_ok = (
                        chosen_n == expected_n
                        and basis["rule"] == "smallest_n_floor_below_target"
                        and basis["floor_pct"] < target_pct
                        and all(floor_fn(k) >= target_pct for k in range(sample_size.N_MIN, chosen_n))
                    )
            minimal_ok = minimal_ok and basis["fixed_before_measurement"] is True and basis["schema"] == sample_size.SCHEMA
            all_minimal = all_minimal and minimal_ok
            plans.append(
                {
                    "target_effect_pct": target_pct,
                    "pairs": chosen_n,
                    "floor_pct": round(float(basis["floor_pct"]), 4),
                    "rule": basis["rule"],
                    "minimal_verified": minimal_ok,
                }
            )

        matrix.append(
            {
                "surface": surf,
                "model_stem": entry["model_stem"],
                "source": entry["source"],
                "calibration_sha256": entry["calibration_sha256"],
                "stored_floor_rows": {str(k): v for k, v in sorted(raw_rows.items())},
                "scaled_floors_pct": floors_at,
                "plans": plans,
            }
        )

    return matrix, distinct_ns, all_minimal


def verify_matched_plan_predeclaration(planned_ns: Sequence[int]) -> dict[str, Any]:
    """Verify ``serving._matched_plan`` + ``comparison_instrument_matches`` for every planned N."""
    per_n: list[dict[str, Any]] = []
    all_ok = True
    for n in sorted(set(planned_ns)):
        fixed_plan = serving._matched_plan(n)
        fixed_row = {
            "schema": "epyc.autokernel.serving_ab.v2",
            "pairs": n,
            "measurement_plan": fixed_plan,
        }
        fixed_valid = (
            serving.comparison_instrument_matches(fixed_row, instrument=serving.MATCHED_INSTRUMENT, pairs=n)
            and fixed_plan["stopping"] == "fixed_pairs"
            and len(fixed_plan["orders"]) == n
        )

        # Compose AK-EVAL-NPLAN + AK-EVAL-FUT on the same predeclared matched plan.
        fut_rule = futility.Rule(sigma_pair_pct=1.2, bar_pct=1.5, z=futility.Z_SERVING)
        fut_plan = serving._matched_plan(n, futility=fut_rule.plan())
        fut_row = {
            "schema": "epyc.autokernel.serving_ab.v2",
            "pairs": n,
            "measurement_plan": fut_plan,
            "pairs_basis": {
                "schema": sample_size.SCHEMA,
                "pairs": n,
                "fixed_before_measurement": True,
            },
        }
        fut_valid = (
            serving.comparison_instrument_matches(fut_row, instrument=serving.MATCHED_INSTRUMENT, pairs=n)
            and fut_plan["stopping"] == futility.STOPPING
            and len(fut_plan["orders"]) == n
        )

        # Post-declaration extension (e.g. trying to extend N to N+4 after measuring) must be rejected.
        extended_n = min(64, n + 4)
        mutated_rejected = not serving.comparison_instrument_matches(
            {**fixed_row, "pairs": extended_n},
            instrument=serving.MATCHED_INSTRUMENT,
            pairs=extended_n,
        )
        ok = fixed_valid and fut_valid and mutated_rejected
        all_ok = all_ok and ok
        per_n.append(
            {
                "pairs": n,
                "fixed_plan_valid": fixed_valid,
                "futility_composed_plan_valid": fut_valid,
                "post_declaration_extension_rejected": mutated_rejected,
            }
        )
    return {"all_passed": all_ok, "checked_ns": sorted(set(planned_ns)), "per_n": per_n}


def verify_uncalibrated_refusal_and_n_immutability(
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
) -> dict[str, bool]:
    """Verify uncalibrated refusal, edge inputs, and zero N mutation after pair 1."""
    # 1. sample_size.plan_pairs refuses uncalibrated surface.
    direct_refuses = False
    try:
        sample_size.plan_pairs(lambda _n: None, 2.0)
    except sample_size.Uncalibrated:
        direct_refuses = True

    # 2. run._planned_bench_pairs refuses uncalibrated surface and never enables futility.
    uncal_args = SimpleNamespace(
        plan_pairs="on",
        plan_pairs_max=20,
        pairs=5,
        surface="tg128",
        model=Path("/nonexistent/uncalibrated-model.gguf"),
        store=None,
        bench_kv_type=None,
        futility_looks="on",
        futility_z=None,
        futility_min_pairs=2,
    )
    u_pairs, u_bar, u_basis = ak_run._planned_bench_pairs(uncal_args, _hypothesis(0.015), None)
    run_uncal_refuses = (
        u_pairs == 5
        and u_bar is None
        and isinstance(u_basis, dict)
        and u_basis.get("schema") == sample_size.SCHEMA
        and "refused" in u_basis
        and ak_run._futility_rule(uncal_args, u_bar, on_bench=True) is None
    )

    # 3. target_effect_pct edge/hygiene checks (including NaN/inf).
    edge_hygiene = (
        sample_size.target_effect_pct(_hypothesis(None)) is None
        and sample_size.target_effect_pct(_hypothesis(0)) is None
        and sample_size.target_effect_pct(_hypothesis(-0.02)) is None
        and sample_size.target_effect_pct(_hypothesis(True)) is None
        and sample_size.target_effect_pct(_hypothesis("0.02")) is None
        and sample_size.target_effect_pct(_hypothesis(float("nan"))) is None
        and sample_size.target_effect_pct(_hypothesis(float("inf"))) is None
        and sample_size.target_effect_pct(_hypothesis(float("-inf"))) is None
        and sample_size.target_effect_pct(_hypothesis(0.015)) == 1.5
    )

    # 4. Real calibration rows + bench.compare + AK-EVAL-FUT: N fixed before pair 1 and NEVER moves.
    store = ak_root / "loop-memory"
    model_path = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
    has_store_cal = bench.floor_rows("tg128", model_path, store) is not None
    if has_store_cal:
        cal_args = SimpleNamespace(
            plan_pairs="on",
            plan_pairs_max=20,
            pairs=5,
            surface="tg128",
            model=model_path,
            store=store,
            bench_kv_type=None,
            futility_looks="on",
            futility_z=None,
            futility_min_pairs=2,
        )
        target_frac = 0.015  # 1.5% -> selects n=9 (floor=1.36%) on real tg128 27B Q8_0
        expected_n = 9
    else:
        cal_args = SimpleNamespace(
            plan_pairs="on",
            plan_pairs_max=20,
            pairs=5,
            surface="pp512",
            model=Path(f"/mnt/raid0/llm/models/{bench.MEASURED_FLOOR_MODEL_STEM}.gguf"),
            store=None,
            bench_kv_type=None,
            futility_looks="on",
            futility_z=None,
            futility_min_pairs=2,
        )
        target_frac = 0.005  # 0.5% -> selects n=19 (floor=0.499%) on built-in pp512 1.5B
        expected_n = 19

    floor_calls: list[int] = []
    real_noise_floor = ak_run.noise_floor_pct

    def tracked_floor(surface, n, model, store=None, *, kv_type=None):
        floor_calls.append(n)
        return real_noise_floor(surface, n, model, store=store, kv_type=kv_type)

    with mock.patch.object(ak_run, "noise_floor_pct", side_effect=tracked_floor):
        planned_pairs, planned_bar, basis = ak_run._planned_bench_pairs(
            cal_args, _hypothesis(target_frac), real_noise_floor(cal_args.surface, 5, cal_args.model, store=cal_args.store)
        )
    calls_before_measure = len(floor_calls)
    fut_rule = ak_run._futility_rule(cal_args, planned_bar, on_bench=True)

    def _run_bench_scenario(cand_series: Sequence[float], rule: futility.Rule | None) -> bench.Comparison:
        idx = {"c": 0}

        def fake_run_once(binary, model, **_):
            if str(binary) == "/anchor":
                val = 100.0
            else:
                val = cand_series[idx["c"] % len(cand_series)]
                idx["c"] += 1
            return val, {"resident": True, "peak_vram_bytes": 1 << 31, "peak_kfd_processes": 1}

        with mock.patch.object(ak_run, "noise_floor_pct", side_effect=tracked_floor), mock.patch.object(
            bench, "run_once", side_effect=fake_run_once
        ):
            return bench.compare(
                bench.Arm("a", Path("/anchor")),
                bench.Arm("c", Path("/cand")),
                cal_args.model,
                pp=0,
                tg=128,
                pairs=planned_pairs,
                noise_floor_pct=planned_bar,
                warmup_pairs=0,
                surface=cal_args.surface,
                futility=rule,
                pairs_basis=basis,
            )

    # Near-bar scenario (+1.1% vs 1.36% bar): must run exact planned_pairs, never extend N.
    near_bar = _run_bench_scenario([101.1] * expected_n, fut_rule)
    near_bar_row = near_bar.to_dict()
    comparison_validation.validate_comparison(near_bar_row, require_provenance=False)

    # Winner scenario (+3.0%): runs all planned_pairs, decisive=True.
    winner = _run_bench_scenario([103.0] * expected_n, fut_rule)
    winner_row = winner.to_dict()
    comparison_validation.validate_comparison(winner_row, require_provenance=False)

    # Losing scenario (-5.0%): futility stops at k=2, declared pairs stays frozen at planned_pairs.
    loser = _run_bench_scenario([95.0] * expected_n, fut_rule)
    loser_row = loser.to_dict()
    comparison_validation.validate_comparison(loser_row, require_provenance=False)

    zero_floor_calls_during_measure = len(floor_calls) == calls_before_measure
    near_bar_n_fixed = (
        planned_pairs == expected_n
        and len(near_bar.anchor_samples) == expected_n
        and near_bar_row["pairs"] == expected_n
        and near_bar_row["pairs_basis"]["pairs"] == expected_n
        and near_bar_row["pairs_basis"]["fixed_before_measurement"] is True
        and near_bar.stop_reason is None
    )
    winner_n_fixed = (
        len(winner.anchor_samples) == expected_n
        and winner_row["pairs"] == expected_n
        and winner_row["pairs_basis"]["pairs"] == expected_n
        and winner.decisive is True
        and winner.stop_reason is None
    )
    loser_futility_preserves_declared_n = (
        loser.stop_reason == "futility"
        and loser.decisive is False
        and len(loser.anchor_samples) == 2
        and loser_row["pairs"] == expected_n
        and loser_row["pairs_run"] == 2
        and loser_row["pairs_basis"]["pairs"] == expected_n
        and loser_row["stopping"] == futility.STOPPING
        and loser_row["futility"]["bar_pct"] == planned_bar
    )

    # 5. --plan-pairs off preserves legacy --pairs unchanged.
    off_args = SimpleNamespace(**{**vars(cal_args), "plan_pairs": "off"})
    plan_off_noop = ak_run._planned_bench_pairs(off_args, _hypothesis(target_frac), 1.601) == (5, 1.601, None)

    parser = run_args.build_parser([], description="check", run_module=ak_run)
    cli_flags_present = (
        parser.get_default("plan_pairs") == "off" and parser.get_default("plan_pairs_max") == 20
    )

    return {
        "sample_size_refuses_uncalibrated": direct_refuses,
        "run_planned_bench_pairs_refuses_uncalibrated": run_uncal_refuses,
        "target_effect_pct_handles_edge_and_nonfinite": edge_hygiene,
        "zero_floor_recomputations_after_pair_1": zero_floor_calls_during_measure,
        "near_bar_candidate_never_extends_n": near_bar_n_fixed,
        "winner_runs_exact_planned_n": winner_n_fixed,
        "futility_stop_preserves_predeclared_n_and_uses_planned_bar": loser_futility_preserves_declared_n,
        "plan_pairs_off_preserves_cli_pairs": plan_off_noop,
        "cli_flags_registered": cli_flags_present,
    }


def run_verification(*, ak_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> dict[str, Any]:
    matrix, distinct_ns, all_minimal = verify_real_calibration_sweep(ak_root)
    matched = verify_matched_plan_predeclaration(sorted(distinct_ns))
    contracts = verify_uncalibrated_refusal_and_n_immutability(ak_root)

    done_when = {
        "n_chosen_per_surface_and_effect_from_real_calibrations": (
            len(matrix) >= 2 and len(distinct_ns) >= 3 and all_minimal
        ),
        "matched_plan_validates_as_predeclared": matched["all_passed"],
        "uncalibrated_surface_refuses": (
            contracts["sample_size_refuses_uncalibrated"]
            and contracts["run_planned_bench_pairs_refuses_uncalibrated"]
        ),
        "no_n_changes_after_first_pair": (
            contracts["zero_floor_recomputations_after_pair_1"]
            and contracts["near_bar_candidate_never_extends_n"]
            and contracts["winner_runs_exact_planned_n"]
            and contracts["futility_stop_preserves_predeclared_n_and_uses_planned_bar"]
        ),
        "all_contract_checks_pass": all(contracts.values()),
    }

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_anchor": HANDOFF_ANCHOR,
        "depends_on": "AK-EVAL-FUT",
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "DONE" if all(done_when.values()) else "FAILED",
        "inference_executed": False,
        "implementation": {
            "schema": sample_size.SCHEMA,
            "n_min_default": sample_size.N_MIN,
            "n_max_default": sample_size.N_MAX,
            "existing_loop_commit": "87d6205443",
            "hardening_patch": (
                "loop/sample_size.py:26 tightened target_effect_pct to reject non-finite "
                "(NaN/+inf) min_effect_fraction (0 net code lines)."
            ),
            "serving_scope_note": (
                "Dynamic pair planning is wired into run._planned_bench_pairs (bench.compare); "
                "serving keeps sealed per-N matched floor files on disk, while serving._matched_plan "
                "and comparison_instrument_matches validate any predeclared planned N in [1..64] "
                "both with fixed_pairs and with AK-EVAL-FUT."
            ),
            "loop_files_sha256": {
                "loop/sample_size.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/sample_size.py"
                ),
                "loop/bench.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/bench.py"
                ),
                "loop/serving.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/serving.py"
                ),
            },
        },
        "real_calibration_surface_count": len(matrix),
        "distinct_planned_ns": sorted(distinct_ns),
        "real_calibration_matrix": matrix,
        "matched_plan_validation": matched,
        "contract_checks": contracts,
        "done_when_checks": done_when,
    }
    assert_json_clean(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AK-EVAL-NPLAN offline calibration & contract verifier")
    parser.add_argument("--ak-root", type=Path, default=DEFAULT_AUTOKERNEL_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    payload = run_verification(ak_root=args.ak_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} (status={payload['status']})")
    print(
        f"  surfaces={payload['real_calibration_surface_count']}, "
        f"distinct_ns={payload['distinct_planned_ns']}, "
        f"done_when={payload['done_when_checks']}"
    )
    return 0 if payload["status"] == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
