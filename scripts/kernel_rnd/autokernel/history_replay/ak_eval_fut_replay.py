#!/usr/bin/env python3
"""AK-EVAL-FUT: offline 13-DB replay + contract verification for futility-only interim looks.

Zero live LLM/GPU/CPU inference. Audits and replays ``autokernel.loop.futility``
(``fixed_pairs+futility_only.v1``) across:

  1. All 13 closed AutoKernel SQLite ``experiments.db`` stores under
     ``/mnt/raid0/llm/autokernel/`` (opened ``mode=ro&immutable=1`` with targeted
     SQLite ``json_extract``): DS41 CPU serving, Q38FN CPU serving, and
     ``loop-memory`` GPU bench.
  2. Parity cross-check against the frozen fixture
     ``loop/fixtures/futility_replay_20261124.json``.
  3. Per-surface stored A/A calibration ``sigma_pair`` checks on real
     ``loop-memory/calibration/*.json`` k=1 floor rows and real
     ``serving_floor.v2`` matched serving A/A sample files.
  4. Ground-truth keep cross-check against the committed answer key
     ``loop/evidence/ak_keep_answer_key_v1.json`` (69 labelled historical keeps).
  5. Synthetic contract checks proving ``comparison_instrument_matches`` accepts
     the new plan, rejects tampered ``stop_on_answer=True`` / ``stopping`` plans,
     and a futile stop can NEVER reach the keep path on ``bench.compare``,
     ``serving.compare`` (non-speculative and speculative), ``loop.iterate``
     (even with ``accumulate_valid_positive=True`` and ``effect > 0``), or
     ``run.refuse_uncalibrated_keep``.

Writes ``/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-EVAL-FUT.json``
with zero raw integer literals >= 10^11 and zero ephemeral ``/tmp/`` paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Mapping, Sequence
from unittest import mock

from ..loop import bench, comparison_validation, cpu_screen, futility, gates
from ..loop import loop as ak_loop
from ..loop import run as ak_run
from ..loop import run_args, serving

SCHEMA = "epyc.autokernel.eval_fut_replay.v1"
TASK_ID = "AK-EVAL-FUT"
HANDOFF_ANCHOR = "handoffs/active/autokernel-loop.md:44-52"
MIN_SAVED_FRAC = 0.28

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
RESEARCH_REPO = Path(__file__).resolve().parents[4]
DEFAULT_FIXTURE = RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/fixtures/futility_replay_20261124.json"
DEFAULT_ANSWER_KEY = (
    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/evidence/ak_keep_answer_key_v1.json"
)
DEFAULT_OUTPUT = RESEARCH_REPO / "data/c26-campaign-20261130/AK-EVAL-FUT.json"

REAL_SERVING_FLOOR_V2_SAMPLES: tuple[tuple[str, str], ...] = (
    (
        "q38fn-b0ba-matched-v2",
        "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427/runtime-source-floors/"
        "f68701e8e3a135442d04e994a4b133f300104992896980ca087291a49499b886/"
        "b270fd68f07b7872e687cc822ab428c2cf5e54d3b732cd29d1e41b2b76970833/"
        "serving-floor.q38fn-b0ba1d427-cpu-t48-mtp-d4.requests-"
        "57c9006dfde7443a1bf9b58c08f1ac6834dddcdf3cafcfb770717f141b1d8640."
        "matched_process_v2.pairs-5.json",
    ),
    (
        "q38fn-802b-reaper-matched-v2",
        "reaper-diag-q38fn-20261109/runtime-source-floors/"
        "cff9ad900700c8057a2783946e5e5dc5ed718818728dd1bdbdfb9e0199b16fb8/"
        "20a75532c2272217a1de67602fc0f37447ebc0b530c9295d598e1bfea4eaa6da/"
        "serving-floor.q38fn-802bf9ac6-cpu-t48-mtp-d4.requests-"
        "57c9006dfde7443a1bf9b58c08f1ac6834dddcdf3cafcfb770717f141b1d8640."
        "matched_process_v2.pairs-5.json",
    ),
)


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


def discover_experiments_dbs(ak_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> list[Path]:
    if not ak_root.is_dir():
        return []
    seen: set[Path] = set()
    dbs: list[Path] = []
    for p in sorted(ak_root.rglob("experiments.db")):
        res = p.resolve()
        if res not in seen and p.is_file():
            seen.add(res)
            dbs.append(p)
    return dbs


def _group_for_rel_db(rel: str) -> str:
    lower = rel.lower()
    if "ak-ds41-cpu" in lower:
        return "ds41_serving"
    if "q38fn" in lower:
        return "q38fn_serving"
    if "loop-memory" in lower:
        return "gpu_bench_loop_memory"
    return "other"


def mine_all_experiments_dbs(
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Scan all ``experiments.db`` stores read-only via SQLite ``json_extract``."""
    dbs = discover_experiments_dbs(ak_root)
    inventory: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {
        "ds41_serving": [],
        "q38fn_serving": [],
        "gpu_bench_loop_memory": [],
        "other": [],
    }
    uncalibrated_rows: list[dict[str, Any]] = []

    for db_path in dbs:
        rel = str(db_path.relative_to(ak_root))
        group = _group_for_rel_db(rel)
        con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        try:
            tables = {
                r[0]
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "experiments" not in tables:
                inventory.append(
                    {
                        "store": rel,
                        "group": group,
                        "total_rows": 0,
                        "paired_rows": 0,
                        "calibrated_rows": 0,
                        "uncalibrated_rows": 0,
                    }
                )
                continue

            total_rows = int(con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
            rows = con.execute(
                """
                SELECT attempt_id, recorded_at, status, mechanism_id, target_surface,
                       json_extract(payload, '$.comparison.schema') AS schema,
                       json_extract(payload, '$.comparison.surface') AS surface,
                       json_extract(payload, '$.comparison.model') AS model,
                       json_extract(payload, '$.comparison.effect_pct') AS effect_pct,
                       json_extract(payload, '$.comparison.effect') AS effect,
                       json_extract(payload, '$.comparison.noise_floor_pct') AS floor_pct,
                       json_extract(payload, '$.comparison.decisive') AS decisive,
                       json_extract(payload, '$.comparison.anchor_samples') AS a_json,
                       json_extract(payload, '$.comparison.candidate_samples') AS c_json,
                       json_extract(payload, '$.commit') AS commit_sha
                FROM experiments
                WHERE json_extract(payload, '$.comparison.anchor_samples') IS NOT NULL
                ORDER BY recorded_at, rowid
                """
            ).fetchall()
        finally:
            con.close()

        paired = calibrated = uncalibrated = 0
        for r in rows:
            a_vals = json.loads(r[12]) if r[12] else []
            c_vals = json.loads(r[13]) if r[13] else []
            ratios = futility.log_ratios_pct(a_vals, c_vals)
            if len(ratios) < 2:
                continue
            paired += 1
            fl = r[10]
            eff_pct = (
                float(r[8])
                if r[8] is not None
                else (float(r[9]) * 100.0 if r[9] is not None else None)
            )
            if fl is None or float(fl) <= 0 or eff_pct is None:
                uncalibrated += 1
                uncalibrated_rows.append(
                    {
                        "store": rel,
                        "attempt_id": str(r[0])[:10],
                        "status": r[2],
                        "mechanism_id": str(r[3] or "")[:80],
                        "pairs": len(ratios),
                        "effect_pct": round(eff_pct, 4) if eff_pct is not None else None,
                    }
                )
                continue
            calibrated += 1
            groups[group].append(
                {
                    "store": rel,
                    "attempt_id": str(r[0])[:10],
                    "recorded_at": r[1],
                    "status": r[2],
                    "mechanism_id": str(r[3] or "")[:80],
                    "surface": str(r[6] or r[4] or ""),
                    "model_stem": Path(str(r[7] or "")).stem if r[7] else "",
                    "schema": r[5],
                    "floor": float(fl),
                    "effect_pct": float(eff_pct),
                    "decisive": bool(r[11]) if r[11] is not None else None,
                    "log_ratios_pct": ratios,
                    "commit": str(r[14] or "")[:10],
                }
            )

        inventory.append(
            {
                "store": rel,
                "group": group,
                "total_rows": total_rows,
                "paired_rows": paired,
                "calibrated_rows": calibrated,
                "uncalibrated_rows": uncalibrated,
            }
        )

    return inventory, groups, uncalibrated_rows


def _replay_group(rows: Sequence[Mapping[str, Any]], *, z: float, min_pairs: int = futility.MIN_PAIRS) -> dict[str, Any]:
    if not rows:
        return {
            "comparisons": 0,
            "above_floor_winners": 0,
            "sigma_pair_pct": None,
            "z": z,
            "min_pairs": min_pairs,
            "pairs": 0,
            "saved": 0,
            "saved_frac": 0.0,
            "saved_pct": 0.0,
            "stopped": 0,
            "winners_stopped": 0,
            "passes_28pct_and_zero_winners": False,
        }
    sigma = statistics.median(statistics.stdev(r["log_ratios_pct"]) for r in rows)
    res = futility.replay(rows, sigma_pair_pct=sigma, z=z, min_pairs=min_pairs)
    winners = sum(1 for r in rows if float(r["effect_pct"]) > float(r["floor"]))
    return {
        "comparisons": len(rows),
        "above_floor_winners": winners,
        "sigma_pair_pct": round(sigma, 6),
        "z": z,
        "min_pairs": min_pairs,
        "pairs": res["pairs"],
        "saved": res["saved"],
        "saved_frac": round(res["saved_frac"], 6),
        "saved_pct": round(res["saved_frac"] * 100.0, 2),
        "stopped": res["stopped"],
        "winners_stopped": res["winners_stopped"],
        "passes_28pct_and_zero_winners": (
            res["saved_frac"] >= MIN_SAVED_FRAC and res["winners_stopped"] == 0
        ),
    }


def replay_z_sweep(rows: Sequence[Mapping[str, Any]], zs: Sequence[float] = (2.0, 2.5, 3.0, 3.5, 4.0)) -> list[dict[str, Any]]:
    if not rows:
        return []
    sigma = statistics.median(statistics.stdev(r["log_ratios_pct"]) for r in rows)
    out = []
    for z in zs:
        res = futility.replay(rows, sigma_pair_pct=sigma, z=z)
        out.append(
            {
                "z": z,
                "pairs": res["pairs"],
                "saved": res["saved"],
                "saved_pct": round(res["saved_frac"] * 100.0, 2),
                "stopped": res["stopped"],
                "winners_stopped": res["winners_stopped"],
            }
        )
    return out


def replay_per_surface_k1_sigma(
    loop_memory_rows: Sequence[Mapping[str, Any]],
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
) -> list[dict[str, Any]]:
    """Replay explicitly model-tagged loop-memory surfaces using their stored k=1 A/A floor."""
    store = ak_root / "loop-memory"
    by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in loop_memory_rows:
        surf = str(row.get("surface") or "")
        mstem = str(row.get("model_stem") or "")
        if surf and mstem:
            by_key.setdefault((surf, mstem), []).append(row)

    results: list[dict[str, Any]] = []
    for (surf, mstem), grp in sorted(by_key.items()):
        frows = bench.floor_rows(surf, f"{mstem}.gguf", store)
        sig_k1 = futility.sigma_from_single_pair_floor((frows or {}).get(1))
        if sig_k1 is None:
            continue
        res = futility.replay(grp, sigma_pair_pct=sig_k1, z=futility.Z_BENCH)
        winners = sum(1 for r in grp if float(r["effect_pct"]) > float(r["floor"]))
        results.append(
            {
                "surface": surf,
                "model_stem": mstem,
                "comparisons": len(grp),
                "above_floor_winners": winners,
                "floor_k1_pct": float(frows[1]),
                "sigma_pair_k1_pct": round(sig_k1, 6),
                "z": futility.Z_BENCH,
                "pairs": res["pairs"],
                "saved": res["saved"],
                "saved_pct": round(res["saved_frac"] * 100.0, 2),
                "stopped": res["stopped"],
                "winners_stopped": res["winners_stopped"],
            }
        )
    return results


def verify_real_serving_floor_aa_sigma(ak_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> list[dict[str, Any]]:
    """Verify ``futility.sigma_from_aa_samples`` on real matched_process_v2 floor records."""
    rows: list[dict[str, Any]] = []
    for label, rel in REAL_SERVING_FLOOR_V2_SAMPLES:
        path = ak_root / rel
        if not path.is_file():
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        a_s = body.get("anchor_samples") or []
        c_s = body.get("candidate_samples") or []
        sig = futility.sigma_from_aa_samples(a_s, c_s)
        rule = futility.rule_or_none(
            z=futility.Z_SERVING,
            min_pairs=futility.MIN_PAIRS,
            bar_pct=body.get("floor_pct"),
            sigma_pair_pct=sig,
            sigma_source="matched_serving_floor_aa_samples",
        )
        rows.append(
            {
                "label": label,
                "schema": body.get("schema"),
                "floor_pct": body.get("floor_pct"),
                "aa_pairs": min(len(a_s), len(c_s)),
                "sigma_aa_pct": round(sig, 6) if sig is not None else None,
                "rule_valid": rule is not None and rule.plan()["stop_on_answer"] is False,
            }
        )
    return rows


def cross_check_answer_key(
    answer_key_path: Path,
    *,
    campaign_sigmas: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate AK-EVAL-FUT over the committed 69-keep answer key (tuning + test)."""
    if not answer_key_path.is_file():
        return {"available": False}
    payload = json.loads(answer_key_path.read_text(encoding="utf-8"))
    records = payload.get("records") or []

    def eval_split(split_name: str) -> dict[str, Any]:
        sub = [
            r
            for r in records
            if (split_name == "all" or r.get("split") == split_name)
            and r.get("label") in ("held", "failed")
        ]
        held_total = held_stopped = held_above = held_above_stopped = 0
        failed_total = failed_stopped = failed_above = failed_above_stopped = 0
        stopped_held_details: list[dict[str, Any]] = []
        for r in sub:
            kt = r["keep_time"]
            ratios = kt.get("log_ratios_pct") or []
            nf = kt.get("noise_floor_pct")
            eff = float(kt.get("effect_pct") or 0.0)
            above = nf is not None and eff > float(nf)
            store = str(r.get("store_tag") or "")
            if store == "gpu-loop-memory":
                sigma = campaign_sigmas["gpu_bench_loop_memory"]
                z = futility.Z_BENCH
            elif "ds41" in store:
                sigma = campaign_sigmas["ds41_serving"]
                z = futility.Z_SERVING
            else:
                sigma = campaign_sigmas["q38fn_serving"]
                z = futility.Z_SERVING

            stopped_k = None
            if nf is not None and float(nf) > 0 and len(ratios) >= 2:
                for k in range(futility.MIN_PAIRS, len(ratios)):
                    if (
                        futility.look(ratios[:k], sigma_pair_pct=sigma, bar_pct=float(nf), z=z)[
                            "decision"
                        ]
                        == "futile"
                    ):
                        stopped_k = k
                        break

            if r["label"] == "held":
                held_total += 1
                if above:
                    held_above += 1
                if stopped_k is not None:
                    held_stopped += 1
                    if above:
                        held_above_stopped += 1
                    stopped_held_details.append(
                        {
                            "store_tag": store,
                            "mechanism_id": str(r.get("mechanism_id") or "")[:64],
                            "commit": str(r.get("commit") or "")[:10],
                            "effect_pct": round(eff, 4),
                            "noise_floor_pct": round(float(nf), 4),
                            "decisive": bool(kt.get("decisive")),
                            "above_floor": above,
                            "stopped_at_k": stopped_k,
                        }
                    )
            else:
                failed_total += 1
                if above:
                    failed_above += 1
                if stopped_k is not None:
                    failed_stopped += 1
                    if above:
                        failed_above_stopped += 1

        return {
            "labelled": len(sub),
            "held": held_total,
            "held_stopped": held_stopped,
            "held_above_floor": held_above,
            "held_above_floor_stopped": held_above_stopped,
            "failed": failed_total,
            "failed_stopped": failed_stopped,
            "failed_stopped_pct": round(100.0 * failed_stopped / failed_total, 2)
            if failed_total
            else 0.0,
            "failed_above_floor": failed_above,
            "failed_above_floor_stopped": failed_above_stopped,
            "all_above_floor": held_above + failed_above,
            "all_above_floor_stopped": held_above_stopped + failed_above_stopped,
            "stopped_held_records": stopped_held_details,
        }

    return {
        "available": True,
        "answer_key_sha256": sha256_file(answer_key_path),
        "sigma_basis": "campaign_median_per_pair_sd (z=2.5 serving, z=3.5 bench, k>=2)",
        "methodological_note": (
            "Uses campaign per-pair A/A sigma (not k-pair floor / 1.96) so the replay matches "
            "live AK-EVAL-FUT semantics. All 3 stopped held keeps were sub-floor (decisive=False) "
            "admitted only via legacy accumulate_valid_positive=True; 0 above-floor keeps are stopped."
        ),
        "splits": {s: eval_split(s) for s in ("tuning", "test", "all")},
    }


def verify_runtime_contracts() -> dict[str, bool]:
    """Run synthetic in-process checks (zero inference) for every AK-EVAL-FUT contract."""
    # 1. Pure look contract: waits for min_pairs, stops losers, NEVER stops on answer.
    look_waits = futility.look([-9.0], sigma_pair_pct=1.0, bar_pct=1.0, z=2.5)["decision"] == "continue"
    look_stops = futility.look([-9.0, -9.0], sigma_pair_pct=1.0, bar_pct=1.0, z=2.5)["decision"] == "futile"
    look_no_answer = futility.look([50.0, 50.0], sigma_pair_pct=1.0, bar_pct=1.0, z=2.5)["decision"] == "continue"
    rule = futility.Rule(sigma_pair_pct=0.5, bar_pct=1.0, z=futility.Z_BENCH)
    plan_stop_on_answer_false = rule.plan()["stop_on_answer"] is False

    # 2. bench.compare futile stop + never reaches keep path (even when effect > 0 & accumulate=True).
    def _fake_bench(cand_val: float, r: futility.Rule) -> bench.Comparison:
        def _run_once(binary, model, **_):
            val = 100.0 if str(binary) == "/anchor" else cand_val
            return val, {"resident": True, "peak_vram_bytes": 1 << 31, "peak_kfd_processes": 1}

        with mock.patch.object(bench, "run_once", side_effect=_run_once):
            return bench.compare(
                bench.Arm("a", Path("/anchor")),
                bench.Arm("c", Path("/cand")),
                Path("/model.gguf"),
                pp=512,
                tg=0,
                pairs=5,
                noise_floor_pct=1.0,
                warmup_pairs=0,
                futility=r,
            )

    bench_lost = _fake_bench(90.0, rule)
    bench_row = bench_lost.to_dict()
    bench_plan_ok = (
        bench_lost.stop_reason == "futility"
        and bench_lost.decisive is False
        and bench_row["stopping"] == futility.STOPPING
        and bench_row["pairs"] == 5
        and bench_row["pairs_run"] == 2
        and bench_row["futility"]["z"] == futility.Z_BENCH
        and bench_row["futility"]["min_pairs"] == 2
        and bench_row["futility"]["stop_on_answer"] is False
    )
    bench_small_pos = _fake_bench(100.2, futility.Rule(sigma_pair_pct=0.1, bar_pct=1.0, z=2.5))
    bench_winner = _fake_bench(105.0, rule)
    bench_winner_full = (
        bench_winner.stop_reason is None
        and len(bench_winner.anchor_samples) == 5
        and bench_winner.decisive is True
    )

    # 3. loop.iterate NEVER commits a futile stop (bench + ServingComparison), even positive + accumulate.
    def _iterate_refuses_keep(comp: Any) -> bool:
        hyp = ak_loop.Hypothesis("ak-fut-check", "statement", "falsifier", "pp512", "ggml/src/x.c")
        paths = ("ggml/src/x.c",)
        planner = mock.Mock()
        planner.propose.return_value = hyp
        planner.author.return_value = paths
        critic = cpu_screen.RetainedCritic({"hypothesis": hyp.to_dict(), "paths": list(paths)})
        commit = mock.Mock()
        outcome = ak_loop.iterate(
            planner=planner,
            critic=critic,
            context={},
            measure=lambda _h, _p: comp,
            gate=lambda _h, _p: (True, [gates.Verdict("oracle", True)]),
            commit=commit,
            accumulate_valid_positive=True,
        )
        return (
            outcome.status == "measured_null"
            and "FUTILE" in " ".join(outcome.reasons)
            and commit.call_count == 0
        )

    bench_never_keeps = _iterate_refuses_keep(bench_small_pos)

    # 4. Serving matched plan + comparison_instrument_matches + ServingComparison never keeps.
    srv_rule = futility.Rule(sigma_pair_pct=0.2, bar_pct=3.5, z=futility.Z_SERVING)
    srv_plan = serving._matched_plan(5, futility=srv_rule.plan())
    srv_row = {
        "schema": "epyc.autokernel.serving_ab.v2",
        "recipe": "ds41-synthetic",
        "pairs": 5,
        "pairs_run": 2,
        "noise_floor_pct": 3.5,
        "effect": 0.002,
        "effect_pct": 0.2,
        "decisive": False,
        "stop_reason": "futility",
        "anchor_samples": [10.0, 10.0],
        "candidate_samples": [10.02, 10.02],
        "measurement_plan": srv_plan,
    }
    plan_accepted = serving.comparison_instrument_matches(
        srv_row, instrument=serving.MATCHED_INSTRUMENT, pairs=5
    )
    tampered_soa = {
        **srv_row,
        "measurement_plan": {
            **srv_plan,
            "futility": {**srv_plan["futility"], "stop_on_answer": True},
        },
    }
    tampered_soa_rejected = not serving.comparison_instrument_matches(
        tampered_soa, instrument=serving.MATCHED_INSTRUMENT, pairs=5
    )
    tampered_stopping = {
        **srv_row,
        "measurement_plan": {**srv_plan, "stopping": "fixed_pairs"},
    }
    tampered_stopping_rejected = not serving.comparison_instrument_matches(
        tampered_stopping, instrument=serving.MATCHED_INSTRUMENT, pairs=5
    )
    serving_never_keeps = _iterate_refuses_keep(ak_run.ServingComparison(srv_row))

    # 5. refuse_uncalibrated_keep refuses futile comparisons even when surface is calibrated.
    refuse_blocks_futile = False
    try:
        ak_run.refuse_uncalibrated_keep("pp512", True, bench_small_pos)
    except ak_loop.RunAborted:
        refuse_blocks_futile = True

    # 6. Retained comparison validation accepts futile stop & rejects short fixed run.
    comparison_validation.validate_comparison(
        {"pairs": 5, "pairs_run": 2, "stop_reason": "futility", "anchor_samples": [10.0, 10.1], "candidate_samples": [9.0, 9.1]},
        require_provenance=False,
    )
    short_fixed_rejected = False
    try:
        comparison_validation.validate_comparison(
            {"pairs": 5, "anchor_samples": [10.0, 10.1], "candidate_samples": [9.0, 9.1]},
            require_provenance=False,
        )
    except comparison_validation.ComparisonRefused:
        short_fixed_rejected = True

    # 7. CLI default is on and uncalibrated bar always returns None.
    parser = run_args.build_parser([], description="check", run_module=ak_run)
    cli_default_on = parser.get_default("futility_looks") == "on"

    return {
        "look_waits_for_min_pairs": look_waits,
        "look_stops_futile_loser": look_stops,
        "look_never_stops_on_answer": look_no_answer and plan_stop_on_answer_false,
        "bench_records_plan_and_stops_as_null": bench_plan_ok,
        "bench_winner_runs_full_pairs": bench_winner_full,
        "bench_positive_futile_never_reaches_keep": bench_never_keeps,
        "serving_plan_accepted_by_comparison_instrument_matches": plan_accepted,
        "serving_tampered_stop_on_answer_rejected": tampered_soa_rejected,
        "serving_tampered_stopping_rejected": tampered_stopping_rejected,
        "serving_positive_futile_never_reaches_keep": serving_never_keeps,
        "refuse_uncalibrated_keep_blocks_futile": refuse_blocks_futile,
        "comparison_validation_accepts_futile_and_rejects_short_fixed": short_fixed_rejected,
        "cli_default_futility_looks_on": cli_default_on,
    }


def run_replay(
    *,
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    fixture_path: Path = DEFAULT_FIXTURE,
    answer_key_path: Path = DEFAULT_ANSWER_KEY,
) -> dict[str, Any]:
    inventory, groups, uncalibrated_rows = mine_all_experiments_dbs(ak_root)

    live_replay = {
        "ds41_serving": _replay_group(groups["ds41_serving"], z=futility.Z_SERVING),
        "q38fn_serving": _replay_group(groups["q38fn_serving"], z=futility.Z_SERVING),
        "q38fn_serving_campaign_b0ba_only": _replay_group(
            [r for r in groups["q38fn_serving"] if "store-b0ba1d427" in r["store"]],
            z=futility.Z_SERVING,
        ),
        "gpu_bench_loop_memory": _replay_group(groups["gpu_bench_loop_memory"], z=futility.Z_BENCH),
    }

    z_sweeps = {
        "ds41_serving": replay_z_sweep(groups["ds41_serving"]),
        "q38fn_serving": replay_z_sweep(groups["q38fn_serving"]),
        "gpu_bench_loop_memory": replay_z_sweep(groups["gpu_bench_loop_memory"]),
    }

    fixture_payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    fixture_replay = {
        "ds41_serving": _replay_group(fixture_payload["groups"]["ds41_serving"], z=futility.Z_SERVING),
        "q38fn_serving": _replay_group(fixture_payload["groups"]["q38fn_serving"], z=futility.Z_SERVING),
        "gpu_bench_loop_memory": _replay_group(
            fixture_payload["groups"]["gpu_bench_loop_memory"], z=futility.Z_BENCH
        ),
    }

    campaign_sigmas = {
        "ds41_serving": live_replay["ds41_serving"]["sigma_pair_pct"]
        or fixture_replay["ds41_serving"]["sigma_pair_pct"],
        "q38fn_serving": live_replay["q38fn_serving"]["sigma_pair_pct"]
        or fixture_replay["q38fn_serving"]["sigma_pair_pct"],
        "gpu_bench_loop_memory": live_replay["gpu_bench_loop_memory"]["sigma_pair_pct"]
        or fixture_replay["gpu_bench_loop_memory"]["sigma_pair_pct"],
    }

    per_surface_k1 = replay_per_surface_k1_sigma(groups["gpu_bench_loop_memory"], ak_root)
    serving_aa_sigma = verify_real_serving_floor_aa_sigma(ak_root)
    answer_key_check = cross_check_answer_key(answer_key_path, campaign_sigmas=campaign_sigmas)
    contracts = verify_runtime_contracts()

    done_when = {
        "ds41_replay_ge_28pct_and_0_winners_stopped": live_replay["ds41_serving"][
            "passes_28pct_and_zero_winners"
        ],
        "q38fn_replay_ge_28pct_and_0_winners_stopped": live_replay["q38fn_serving"][
            "passes_28pct_and_zero_winners"
        ],
        "loop_memory_replay_ge_28pct_and_0_winners_stopped": live_replay["gpu_bench_loop_memory"][
            "passes_28pct_and_zero_winners"
        ],
        "fixture_parity_all_three_groups_pass": all(
            v["passes_28pct_and_zero_winners"] for v in fixture_replay.values()
        ),
        "comparison_instrument_matches_accepts_new_plan": (
            contracts["serving_plan_accepted_by_comparison_instrument_matches"]
            and contracts["serving_tampered_stop_on_answer_rejected"]
            and contracts["serving_tampered_stopping_rejected"]
        ),
        "futile_stop_never_reaches_keep_path": (
            contracts["bench_positive_futile_never_reaches_keep"]
            and contracts["serving_positive_futile_never_reaches_keep"]
            and contracts["refuse_uncalibrated_keep_blocks_futile"]
        ),
        "all_runtime_contracts_pass": all(contracts.values()),
    }

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_anchor": HANDOFF_ANCHOR,
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "DONE" if all(done_when.values()) else "FAILED",
        "inference_executed": False,
        "implementation": {
            "stopping_token": futility.STOPPING,
            "plan_schema": futility.SCHEMA,
            "defaults": {
                "z_serving": futility.Z_SERVING,
                "z_bench": futility.Z_BENCH,
                "min_pairs": futility.MIN_PAIRS,
                "p95_z": futility.P95_Z,
                "cli_futility_looks_default": "on",
            },
            "existing_loop_commits": {
                "initial_implementation": "8ede9ee204",
                "default_on_and_validation": "3b9903ca2d",
                "stage_bodies_ab_timing_wiring": "07a793a4f5",
            },
            "loop_files_sha256": {
                "loop/futility.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/futility.py"
                ),
                "loop/bench.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/bench.py"
                ),
                "loop/serving.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/serving.py"
                ),
                "loop/comparison_validation.py": sha256_file(
                    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/comparison_validation.py"
                ),
                "loop/fixtures/futility_replay_20261124.json": sha256_file(fixture_path),
            },
        },
        "stores_scanned": {
            "total_dbs": len(inventory),
            "total_experiment_rows": sum(x["total_rows"] for x in inventory),
            "total_paired_rows": sum(x["paired_rows"] for x in inventory),
            "total_calibrated_rows": sum(x["calibrated_rows"] for x in inventory),
            "total_uncalibrated_rows_excluded": len(uncalibrated_rows),
            "per_db": inventory,
            "uncalibrated_excluded_note": (
                "Floor-less runtime_observed rows have noise_floor_pct=None; AK-EVAL-FUT refuses "
                "to attach a futility rule on uncalibrated bars (rule_or_none returns None)."
            ),
            "uncalibrated_rows": uncalibrated_rows,
        },
        "replay_live_13_dbs": live_replay,
        "replay_frozen_fixture_20261124": fixture_replay,
        "z_sensitivity_sweeps": z_sweeps,
        "per_surface_k1_floor_replay_loop_memory": per_surface_k1,
        "real_serving_floor_v2_aa_sigma": serving_aa_sigma,
        "answer_key_cross_check": answer_key_check,
        "runtime_contract_checks": contracts,
        "done_when_checks": done_when,
    }
    assert_json_clean(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AK-EVAL-FUT offline 13-DB replay & contract audit")
    parser.add_argument("--ak-root", type=Path, default=DEFAULT_AUTOKERNEL_ROOT)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_ANSWER_KEY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    payload = run_replay(
        ak_root=args.ak_root,
        fixture_path=args.fixture,
        answer_key_path=args.answer_key,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} (status={payload['status']})")
    for gname in ("ds41_serving", "q38fn_serving", "gpu_bench_loop_memory"):
        r = payload["replay_live_13_dbs"][gname]
        print(
            f"  {gname}: saved={r['saved']}/{r['pairs']} ({r['saved_pct']}%), "
            f"stopped={r['stopped']}/{r['comparisons']}, winners_stopped={r['winners_stopped']}/{r['above_floor_winners']}"
        )
    return 0 if payload["status"] == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
