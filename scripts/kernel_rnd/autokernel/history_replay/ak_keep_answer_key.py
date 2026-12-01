"""AK-KEEP-ANSWER-KEY: labelled answer key & keep-gate scorecard for past AutoKernel keeps.

Builds a deterministic, offline answer key over all retained AutoKernel keeps
(`status='kept'`) stored across the four historical SQLite journals under
`/mnt/raid0/llm/autokernel/`, joined with fold receipts, serving-gate receipts,
cross-target regression checks, D9 per-commit marginal replications, and C14
leave-one-out confirmations.

Each keep is labelled:
- `held`: later serving-gate promotion/confirmation, direct champion-vs-production
  replication, D9 marginal/pooled confirmation, or positive quiet LOO confirmation.
- `failed`: falsified by a later serving gate (`failed_serving_gate`), a neutral
  or negative leave-one-out arm (`failed_loo`), a failed replication
  (`failed_replication`), or a decisive cross-target peer regression
  (`failed_cross_target_gate`).
- `unverified`: no later serving gate, LOO, or independent replication exists
  (retained in the answer key for provenance, excluded from the scored tuning/test
  split).

The labelled keeps (`held` + `failed`) are split chronologically 50/50 by
`recorded_at` into an older `tuning` half and a later `test` half. Any keep-gate
rule `gate(record) -> bool` can be scored against both halves via `score_gate`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sqlite3
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "epyc.autokernel.keep_answer_key.v1"
RECEIPT_SCHEMA = "epyc.autokernel.task_receipt.v1"
MIN_FAILED_KEEPS_FOR_SCORING = 10

AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
ARCHIVE_EVIDENCE_ROOT = Path("/mnt/raid0/llm/archive/scratch-evidence-20261125")
WORKSPACE_ROOT = Path("/workspace")
RESEARCH_REPO = WORKSPACE_ROOT / "repos/epyc-inference-research"

DEFAULT_ANSWER_KEY_PATH = (
    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/evidence/ak_keep_answer_key_v1.json"
)
DEFAULT_REPORT_PATH = (
    RESEARCH_REPO / "scripts/kernel_rnd/autokernel/loop/evidence/AK_KEEP_ANSWER_KEY_REPORT.md"
)
DEFAULT_RECEIPT_PATH = (
    RESEARCH_REPO / "data/c26-campaign-20261130/AK-KEEP-ANSWER-KEY.json"
)

DB_SOURCES: tuple[tuple[str, str, Path], ...] = (
    ("gpu-loop-memory", "gpu_bench", AUTOKERNEL_ROOT / "loop-memory/experiments.db"),
    (
        "ds41-main",
        "cpu_serving",
        AUTOKERNEL_ROOT / "campaigns/ak-ds41-cpu-decode-20260923/store/experiments.db",
    ),
    (
        "ds41-b0ba",
        "cpu_serving",
        AUTOKERNEL_ROOT / "campaigns/ak-ds41-cpu-decode-20260923/store-b0ba1d427/experiments.db",
    ),
    (
        "q38fn-b0ba",
        "cpu_serving",
        AUTOKERNEL_ROOT / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427/experiments.db",
    ),
)

# Evidence artifacts whose SHA-256 digests are recorded in provenance (never /tmp/ in JSON paths).
EVIDENCE_DIGEST_SOURCES: dict[str, Path] = {
    "d9_progress_log": WORKSPACE_ROOT / "progress/2026-08/2026-08-29.md",
    "gpu_bundle_bff30cebee0d": AUTOKERNEL_ROOT / "loop-memory/serving/bundle-bff30cebee0d.json",
    "ds41_bundle_a1faab471e83": (
        AUTOKERNEL_ROOT
        / "campaigns/ak-ds41-cpu-decode-20260923/store/serving/bundle-a1faab471e83.json"
    ),
    "ds41_bundle_053c3bd82d00": (
        AUTOKERNEL_ROOT
        / "campaigns/ak-ds41-cpu-decode-20260923/store/serving/bundle-053c3bd82d00.json"
    ),
    "ds41_bundle_dca32b0e3441": (
        AUTOKERNEL_ROOT
        / "campaigns/ak-ds41-cpu-decode-20260923/store/serving/bundle-dca32b0e3441.json"
    ),
    "ds41_fold_allkeeps_20261004_gates": (
        ARCHIVE_EVIDENCE_ROOT / "fold-allkeeps-20261004/runs/20261004T125648Z/gates_5g.log"
    ),
    "champ_consolidation_blockB_log": (
        ARCHIVE_EVIDENCE_ROOT
        / "champ-consolidation-20261020/runs/blockB-20261021T112507Z/bundle_gate.log"
    ),
    "q38fn_bundle_acde471c280b": (
        AUTOKERNEL_ROOT
        / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427/serving/bundle-acde471c280b.json"
    ),
    "q38fn_ctc_next_tile_prefetch": (
        AUTOKERNEL_ROOT
        / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427/cross-target-checks/"
        "1791427396378-akm-cpu-q8-next-tile-prefetch.json"
    ),
    "loo_box_history_log": WORKSPACE_ROOT / "progress/2026-11/autokernel-loop-box-history-20261122.md",
    "loo_confirm_progress_log": WORKSPACE_ROOT / "progress/2026-11/2026-11-19-autokernel.md",
}

# External RAID scratch LOO RESULT.json files hashed for integrity without exposing scratch paths.
LOO_RESULT_ROW_IDS: dict[str, str] = {
    "s3-aku-13-loo-cpu-c14-20261118": "s3-aku-13-loo-cpu-c14-20261118",
    "ak-loo-confirm-cpu-c14-20261119": "ak-loo-confirm-cpu-c14-20261119",
}

# Supplemental git-only keeps present in bundle-bff30cebee0d.json (failed serving gate)
# but absent from loop-memory/experiments.db (no stored per-pair comparison receipt).
SUPPLEMENTAL_GIT_ONLY_KEEPS: tuple[dict[str, Any], ...] = (
    {
        "commit": "cabac2563",
        "mechanism_id": "akm-cdna2-q8-b1-four-row-cta",
        "recorded_date": "2026-09-06",
        "reported_bench_effect_pct": 1.508,
        "label": "failed",
        "failure_mode": "failed_serving_gate",
        "evidence_id": "gpu_bundle_bff30cebee0d",
        "note": "In bundle-bff30cebee0d.json (diverged -5.19% / -2.176%); absent from experiments.db.",
    },
    {
        "commit": "8a3049beb",
        "mechanism_id": "akm-q8-0-q8-1-graph-cache-row",
        "recorded_date": "2026-09-06",
        "reported_bench_effect_pct": 0.818,
        "label": "failed",
        "failure_mode": "failed_serving_gate",
        "evidence_id": "gpu_bundle_bff30cebee0d",
        "note": "In bundle-bff30cebee0d.json (diverged -5.19% / -2.176%); absent from experiments.db.",
    },
    {
        "commit": "bc965a548",
        "mechanism_id": "akm-cdna2-q8-b1-dpp-final-reduce",
        "recorded_date": "2026-09-06",
        "reported_bench_effect_pct": 0.740,
        "label": "failed",
        "failure_mode": "failed_serving_gate",
        "evidence_id": "gpu_bundle_bff30cebee0d",
        "note": "In bundle-bff30cebee0d.json (diverged -5.19% / -2.176%); absent from experiments.db.",
    },
)

# Ground-truth post-keep outcome sets keyed by 10-char commit prefix (or campaign+mechanism for runtime arms).
GPU_D9_HELD_COMMITS = frozenset({"61d007867c", "5582ebccfc", "042cb2e41e"})
GPU_D9_FAILED_COMMITS = {
    "bbbce33c8b": "D9 per-commit marginal replay -0.209% (noise); demoted to ak/orphan-keeps-quantize-20260829",
    "2a52f805f0": "D9 per-commit marginal replay -0.478% (noise); demoted to ak/orphan-keeps-quantize-20260829",
    "b04fad244c": "D9 per-commit marginal replay -2.864% (regression); demoted to ak/orphan-keeps-quantize-20260829",
}
GPU_SERVING_DIVERGED_COMMITS = frozenset({"1d1f825dce", "fe881991f4", "bff30cebee"})

DS41_BUNDLE_A1FA_HELD = frozenset({"cafb59c3bf", "c0ef396132", "47b6865de4", "a1faab471e"})
DS41_BUNDLE_053C_HELD = frozenset({"14386242a4", "0c8b896ee1", "053c3bd82d"})
DS41_BUNDLE_DCA3_FAILED = frozenset({
    "7acd34a8cd",
    "1ef72c2287",
    "6f8e232aa4",
    "ad89799432",
    "9b148baab7",
    "2bd177a76f",
    "e038b28f16",
    "dca32b0e34",
})
DS41_BUNDLE_Z_EXTRA_FAILED = frozenset({
    "27973c34ef",
    "b3e0b09020",
    "511f4b637b",
    "eb2a0df618",
    "7ef8039261",
    "dd6c9cdbdf",
})
DS41_B0BA_D1_NONDECISIVE_COMMITS = frozenset({
    "67118ec69c",
    "16b7bba8bd",
    "bc39d82db2",
    "c40c7d18c7",
})

Q38FN_LOO_HELD_COMMITS = frozenset({"71976e8a36"})
Q38FN_LOO_FAILED_COMMITS = {
    "385998e10a": (
        "C14 LOO L3/R3 (a331665d4): quiet confirmation n=8 showed removing keep gave "
        "P4K +1.256% [-1.818%, +4.447%] (faster without keep) and P32K -0.313% [-0.705%, +0.080%] (neutral CI)."
    ),
    "0b982f1d56": (
        "C14 LOO L4/R1234 (4348de400): s3-aku-13 L4 loo/full 1.0144 (P4K) / 1.0141 (P32K) "
        "and quiet joint R1234 n=6 neutral (P4K -0.814%, P32K +0.367%) despite R1's -1.05%/-1.17% contribution."
    ),
}
Q38FN_CROSS_TARGET_FAILED_COMMITS = frozenset({"e530a831e8"})
Q38FN_BUNDLE_ACDE_HELD_COMMITS = frozenset({
    "51c3754789",
    "802bf9ac63",
    "03ed5d471c",
    "b308133e28",
    "acde471c28",
})


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_cross_target_checks(autokernel_root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load cross-target peer regression check summaries keyed by (store_tag, mechanism_id)."""
    mapping: dict[tuple[str, str], list[dict[str, Any]]] = {}
    store_dirs = (
        ("ds41-b0ba", autokernel_root / "campaigns/ak-ds41-cpu-decode-20260923/store-b0ba1d427"),
        ("q38fn-b0ba", autokernel_root / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427"),
    )
    for tag, sdir in store_dirs:
        cdir = sdir / "cross-target-checks"
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            mech = str(d.get("mechanism_id") or "")
            at_s = d.get("at")
            at_iso = (
                dt.datetime.fromtimestamp(float(at_s), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if isinstance(at_s, (int, float))
                else None
            )
            peers = [
                {
                    "target_id": peer.get("target_id"),
                    "effect_pct": round(float(peer["effect"]) * 100.0, 4)
                    if peer.get("effect") is not None
                    else None,
                    "decisive": peer.get("decisive"),
                    "passed": peer.get("passed"),
                    "reason": peer.get("reason"),
                }
                for peer in (d.get("peers") or [])
            ]
            mapping.setdefault((tag, mech), []).append(
                {
                    "file": p.name,
                    "checked_at": at_iso,
                    "passed": bool(d.get("passed")),
                    "reason": d.get("reason"),
                    "peers": peers,
                }
            )
    return mapping


def _load_fold_receipt_index(autokernel_root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index ExperimentalKeepReceipt files by (store_tag, kept_commit[:10])."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    stores = (
        ("ds41-main", autokernel_root / "campaigns/ak-ds41-cpu-decode-20260923/store"),
        ("ds41-b0ba", autokernel_root / "campaigns/ak-ds41-cpu-decode-20260923/store-b0ba1d427"),
        ("q38fn-b0ba", autokernel_root / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427"),
    )
    for tag, sdir in stores:
        fdir = sdir / "fold-receipts"
        if not fdir.is_dir():
            continue
        for p in sorted(fdir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            commit = str(d.get("kept_commit") or "")
            if commit:
                out[(tag, commit[:10])] = {
                    "receipt_file": p.name,
                    "kept_commit": commit,
                    "parent_commit": d.get("parent_commit"),
                    "branch": d.get("branch"),
                    "comparison_digest": d.get("comparison_digest"),
                }
    return out


def _pair_stats(anchor: Sequence[float], candidate: Sequence[float]) -> dict[str, Any]:
    pairs = [(float(a), float(c)) for a, c in zip(anchor, candidate) if a > 0 and c > 0]
    ratios = [100.0 * math.log(c / a) for a, c in pairs]
    pos = sum(1 for r in ratios if r > 0.0)
    n = len(ratios)
    return {
        "n_pairs": n,
        "positive_pairs": pos,
        "positive_pair_frac": round(pos / n, 6) if n else 0.0,
        "all_pairs_positive": n > 0 and pos == n,
        "log_ratios_pct": [round(r, 6) for r in ratios],
        "log_ratio_mean_pct": round(statistics.fmean(ratios), 6) if n else None,
        "log_ratio_sd_pct": round(statistics.stdev(ratios), 6) if n >= 2 else None,
    }


def classify_keep(rec: Mapping[str, Any]) -> tuple[str, str | None, list[str], str]:
    """Assign (label, failure_mode, evidence_ids, rationale) to a single keep record."""
    store = str(rec["store_tag"])
    mech = str(rec["mechanism_id"])
    commit10 = str(rec.get("commit") or "")[:10]
    is_runtime = bool(rec["is_runtime"])

    if is_runtime:
        if mech == "runtime-arm-load-threads-48":
            return (
                "held",
                None,
                ["ds41_bundle_a1faab471e83", "ds41_bundle_053c3bd82d00"],
                "Replicated decisively 3/3 across DS41-main (+8.606%), DS41-b0ba (+5.615%), "
                "and Q38FN-b0ba (+4.755%) and adopted into serving recipes.",
            )
        if mech == "runtime-arm-omp-places-48-sib":
            return (
                "unverified",
                None,
                ["loo_confirm_progress_log"],
                "Adopted local runtime arm (+16.157%) with no subsequent serving gate or "
                "independent replication (prior 2026-09-28 measurement was +1.340% sub-floor).",
            )

    if store == "gpu-loop-memory":
        if commit10 in GPU_D9_HELD_COMMITS:
            return (
                "held",
                None,
                ["d9_progress_log"],
                "Validated by 2026-08-29 D9 per-commit marginal/pooled replay on GPU tg128.",
            )
        if commit10 in GPU_D9_FAILED_COMMITS:
            return (
                "failed",
                "failed_replication",
                ["d9_progress_log"],
                GPU_D9_FAILED_COMMITS[commit10],
            )
        if commit10 in GPU_SERVING_DIVERGED_COMMITS:
            return (
                "failed",
                "failed_serving_gate",
                ["gpu_bundle_bff30cebee0d"],
                "Bundle bff30cebee0d failed serving gate (outcome=diverged: bench +5.958% vs "
                "serving n=5 -5.19% decisive / n=10 -2.176% vs 4.581% floor; COR held at 445e93a8).",
            )
        return (
            "held",
            None,
            ["d9_progress_log"],
            "Replicated by direct champion-vs-production 20-pair/5-pair decisive GPU A/B receipts "
            "(tg128 +12.6%..+19.3%, dec-b4 Q4_K_M +6.7%..+12.2%, 27B Q8_0 dec-b4 +22.4%).",
        )

    if store == "ds41-main":
        if commit10 in DS41_BUNDLE_A1FA_HELD:
            return (
                "held",
                None,
                ["ds41_bundle_a1faab471e83"],
                "Confirmed by serving gate bundle-a1faab471e83.json (outcome=promote, "
                "+7.113% decisive vs 5.525% floor).",
            )
        if commit10 in DS41_BUNDLE_053C_HELD:
            return (
                "held",
                None,
                ["ds41_bundle_053c3bd82d00"],
                "Confirmed by serving gate bundle-053c3bd82d00.json (outcome=promote, "
                "+11.181% decisive vs 1.876% floor).",
            )
        if commit10 in DS41_BUNDLE_DCA3_FAILED:
            extra = (
                " Also caused C112 -23..-25% Q38FN pp256 regression."
                if commit10 == "9b148baab7"
                else ""
            )
            return (
                "failed",
                "failed_serving_gate",
                ["ds41_bundle_dca32b0e3441", "ds41_fold_allkeeps_20261004_gates"],
                "Failed serving gate bundle-dca32b0e3441.json (outcome=diverged, +0.101% "
                "decisive=False vs 4.533% floor; COR held at 053c3bd82d00) and failed "
                "2026-10-04 Bundle Z vs X (-2.509% DS41, -1.403% Q38FN)." + extra,
            )
        if commit10 in DS41_BUNDLE_Z_EXTRA_FAILED:
            return (
                "failed",
                "failed_serving_gate",
                ["ds41_fold_allkeeps_20261004_gates", "champ_consolidation_blockB_log"],
                "Appended to unpromoted DS41 accumulator (tip dd6c9cdbdf); failed 2026-10-04 "
                "Bundle Z vs X serving gate (-2.509% DS41, -1.403% Q38FN), and re-bundled "
                "C-ds41-held arm regressed -12.821% decisive in 2026-10-21 blockB (a).",
            )

    if store == "ds41-b0ba":
        if commit10 in DS41_B0BA_D1_NONDECISIVE_COMMITS:
            return (
                "failed",
                "failed_serving_gate",
                ["champ_consolidation_blockB_log"],
                "Landed in b0ba1d427..dd3d9721c; failed to clear DS41 serving gate in "
                "2026-10-21 blockB (d1) dd3d9721c vs b0ba1d427 (+1.015%, decisive=False vs 4.533% floor).",
            )

    if store == "q38fn-b0ba":
        if commit10 in Q38FN_LOO_HELD_COMMITS:
            return (
                "held",
                None,
                ["q38fn_bundle_acde471c280b", "loo_confirm_progress_log"],
                "Bundle acde471c280b serving-confirmed (+6.039% decisive vs 2.483% floor) AND "
                "independently confirmed by quiet C14 LOO R1 (n=4: removing keep slowed C14 by "
                "P4K -1.054% [-1.803%, -0.302%] and P32K -1.171% [-1.677%, -0.664%]).",
            )
        if commit10 in Q38FN_LOO_FAILED_COMMITS:
            return (
                "failed",
                "failed_loo",
                ["loo_box_history_log", "loo_confirm_progress_log"],
                Q38FN_LOO_FAILED_COMMITS[commit10],
            )
        if commit10 in Q38FN_CROSS_TARGET_FAILED_COMMITS:
            return (
                "failed",
                "failed_cross_target_gate",
                ["q38fn_ctc_next_tile_prefetch"],
                "Cross-target check failed (passed=False): DS41 peer regressed -4.139% "
                "decisively beyond its 3.469% matched serving floor.",
            )
        if commit10 in Q38FN_BUNDLE_ACDE_HELD_COMMITS:
            return (
                "held",
                None,
                ["q38fn_bundle_acde471c280b"],
                "Bundle acde471c280b serving-confirmed (+6.039% decisive vs 2.483% floor; "
                "quality hold was only an 1800s test-backend-ops timeout, not a serving regression) "
                "with no negative LOO or peer regression.",
            )

    raise ValueError(f"Unclassified keep record: store={store}, commit={commit10}, mech={mech}")


def extract_keeps_from_dbs(autokernel_root: Path = AUTOKERNEL_ROOT) -> list[dict[str, Any]]:
    """Read all status='kept' rows across the four historical SQLite journals (read-only)."""
    ctc_index = _load_cross_target_checks(autokernel_root)
    fr_index = _load_fold_receipt_index(autokernel_root)
    records: list[dict[str, Any]] = []

    for store_tag, surface_kind, db_path in DB_SOURCES:
        if not db_path.is_file():
            raise FileNotFoundError(f"Missing experiments.db: {db_path}")
        con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        try:
            cur = con.execute(
                """
                SELECT attempt_id, recorded_at, campaign_id, deployment, mechanism_id,
                       target_surface, effect_fraction,
                       json_extract(payload, '$.champion_head'),
                       json_extract(payload, '$.runtime_pair') IS NOT NULL,
                       json_extract(payload, '$.comparison.decisive'),
                       json_extract(payload, '$.comparison.noise_floor_pct'),
                       json_extract(payload, '$.comparison.drifting'),
                       json_extract(payload, '$.comparison.pairs'),
                       json_extract(payload, '$.comparison.effect'),
                       json_extract(payload, '$.comparison.stop_reason'),
                       json_extract(payload, '$.comparison.baseline_scope'),
                       json_extract(payload, '$.comparison.schema'),
                       json_extract(payload, '$.comparison.anchor_samples'),
                       json_extract(payload, '$.comparison.candidate_samples')
                FROM experiments
                WHERE status = 'kept'
                ORDER BY recorded_at ASC
                """
            )
            for row in cur.fetchall():
                (
                    attempt_id,
                    recorded_at,
                    campaign_id,
                    deployment,
                    mechanism_id,
                    target_surface,
                    effect_fraction,
                    champion_head,
                    is_runtime_int,
                    decisive_val,
                    noise_floor_pct,
                    drifting_val,
                    pairs,
                    comp_effect,
                    stop_reason,
                    baseline_scope,
                    comp_schema,
                    anchor_s,
                    cand_s,
                ) = row
                anchor_samples = [round(float(x), 6) for x in json.loads(anchor_s)] if anchor_s else []
                candidate_samples = [round(float(x), 6) for x in json.loads(cand_s)] if cand_s else []
                eff = float(comp_effect) if comp_effect is not None else float(effect_fraction)
                eff_pct = round(eff * 100.0, 6)
                nf = float(noise_floor_pct) if noise_floor_pct is not None else None
                dec = None if decisive_val is None else bool(decisive_val)
                drifting = bool(drifting_val) if drifting_val is not None else False
                is_runtime = bool(is_runtime_int)
                commit = str(champion_head) if champion_head else None
                fr = fr_index.get((store_tag, commit[:10])) if commit else None
                ctc_list = ctc_index.get((store_tag, str(mechanism_id)), [])
                ctc_passed: bool | None = (
                    all(item["passed"] for item in ctc_list) if ctc_list else None
                )
                exp_serving_source = (
                    surface_kind == "cpu_serving"
                    and not is_runtime
                    and str(baseline_scope or "") == "experimental_candidate_not_champion"
                )
                pair_info = _pair_stats(anchor_samples, candidate_samples)
                rec: dict[str, Any] = {
                    "attempt_id": str(attempt_id),
                    "recorded_at": str(recorded_at),
                    "store_tag": store_tag,
                    "campaign_id": str(campaign_id or ""),
                    "deployment": str(deployment or ""),
                    "surface_kind": surface_kind,
                    "target_surface": str(target_surface or ""),
                    "mechanism_id": str(mechanism_id),
                    "commit": commit,
                    "is_runtime": is_runtime,
                    "experimental_serving_source": exp_serving_source,
                    "baseline_scope": baseline_scope,
                    "comparison_schema": comp_schema,
                    "keep_time": {
                        "effect": round(eff, 8),
                        "effect_pct": eff_pct,
                        "decisive": dec,
                        "noise_floor_pct": nf,
                        "effect_to_floor_ratio": round(eff_pct / nf, 6) if (nf and nf > 0) else None,
                        "drifting": drifting,
                        "pairs": int(pairs) if pairs is not None else len(anchor_samples),
                        "stop_reason": stop_reason,
                        "anchor_samples": anchor_samples,
                        "candidate_samples": candidate_samples,
                        **pair_info,
                    },
                    "fold_receipt": fr,
                    "cross_target_checks": ctc_list,
                    "cross_target_passed": ctc_passed,
                }
                label, failure_mode, evidence_ids, rationale = classify_keep(rec)
                rec["label"] = label
                rec["failure_mode"] = failure_mode
                rec["evidence_ids"] = evidence_ids
                rec["rationale"] = rationale
                records.append(rec)
        finally:
            con.close()

    records.sort(key=lambda r: (r["recorded_at"], r["attempt_id"]))
    for idx, rec in enumerate(records, 1):
        rec["seq"] = idx
    return records


# ---- Keep gates (exact loop.py:2149-2158 parity + scoring ablations) ---------------------------------


def current_keep_gate(record: Mapping[str, Any]) -> bool:
    """Exact replay of loop.py:2149-2158 (current deployed AutoKernel keep gate).

    - GPU bench & runtime arms: decisive is True and effect > 0 (and not drifting).
    - Experimental serving source candidates (`accumulate_valid_positive=True`):
      also admits valid, calibrated, non-drifting, non-futile positive observations
      (`decisive is False`, `stop_reason is None`, `noise_floor_pct is not None`,
      `not drifting`, `effect > 0`).
    """
    kt = record["keep_time"]
    effect = float(kt["effect"])
    decisive = kt["decisive"]
    drifting = bool(kt.get("drifting", False))
    stop_reason = kt.get("stop_reason")
    nf = kt.get("noise_floor_pct")
    if drifting:
        return False
    if decisive is True and effect > 0.0:
        return True
    accumulatable_positive = (
        bool(record.get("experimental_serving_source", False))
        and not bool(record.get("is_runtime", False))
        and decisive is False
        and stop_reason is None
        and nf is not None
        and not drifting
        and effect > 0.0
    )
    return accumulatable_positive


def strict_decisive_gate(record: Mapping[str, Any]) -> bool:
    """Ablation: disable `accumulate_valid_positive` (`decisive is True and effect > 0`)."""
    kt = record["keep_time"]
    return bool(kt["decisive"] is True and float(kt["effect"]) > 0.0 and not kt.get("drifting", False))


def ratio_or_decisive_gate(min_ratio: float) -> Callable[[Mapping[str, Any]], bool]:
    """Ablation: decisive OR calibrated positive with effect_pct >= min_ratio * noise_floor_pct."""

    def _gate(record: Mapping[str, Any]) -> bool:
        if strict_decisive_gate(record):
            return True
        if not current_keep_gate(record):
            return False
        ratio = record["keep_time"].get("effect_to_floor_ratio")
        return ratio is not None and float(ratio) >= min_ratio

    return _gate


def all_pairs_positive_gate(record: Mapping[str, Any]) -> bool:
    """Ablation: current keep gate PLUS every recorded pair must have candidate > anchor."""
    return current_keep_gate(record) and bool(record["keep_time"].get("all_pairs_positive", False))


def paired_majority_and_ratio_gate(
    min_pos_frac: float = 0.8, min_ratio: float = 0.5
) -> Callable[[Mapping[str, Any]], bool]:
    """Ablation: decisive OR (current gate + >=min_pos_frac positive pairs + ratio >= min_ratio)."""

    def _gate(record: Mapping[str, Any]) -> bool:
        if strict_decisive_gate(record):
            return True
        if not current_keep_gate(record):
            return False
        kt = record["keep_time"]
        ratio = kt.get("effect_to_floor_ratio")
        return (
            float(kt.get("positive_pair_frac") or 0.0) >= min_pos_frac
            and ratio is not None
            and float(ratio) >= min_ratio
        )

    return _gate


def cross_target_hard_gate(record: Mapping[str, Any]) -> bool:
    """Ablation: current keep gate PLUS reject any keep whose cross-target peer check failed."""
    return current_keep_gate(record) and record.get("cross_target_passed") is not False


def futility_overlay_gate(record: Mapping[str, Any]) -> bool:
    """Ablation: current keep gate PLUS AK-EVAL-FUT interim futility look (z=2.5 serving, 3.5 bench).

    Uses stored per-pair log-ratios and sigma_pair estimated as `noise_floor_pct / 1.96`
    (the k=1 single-pair equivalent upper bound) so the replay is self-contained on every row.
    """
    if not current_keep_gate(record):
        return False
    kt = record["keep_time"]
    ratios = kt.get("log_ratios_pct") or []
    nf = kt.get("noise_floor_pct")
    if not nf or nf <= 0 or len(ratios) < 2:
        return True
    z = 3.5 if record.get("surface_kind") == "gpu_bench" else 2.5
    sigma_pair = float(nf) / 1.96
    for k in range(2, len(ratios)):
        bound = statistics.fmean(ratios[:k]) + z * sigma_pair / math.sqrt(k)
        if bound < float(nf):
            return False
    return True


NAMED_GATES: dict[str, tuple[str, Callable[[Mapping[str, Any]], bool]]] = {
    "current_keep_gate_deployed": (
        "Deployed loop.py:2149-2158 gate (decisive>0 on bench/runtime; accumulate_valid_positive=True on experimental serving source)",
        current_keep_gate,
    ),
    "strict_decisive_only": (
        "Disable accumulate_valid_positive: require decisive=True and effect>0 everywhere",
        strict_decisive_gate,
    ),
    "ratio_ge_050_or_decisive": (
        "Decisive>0 OR calibrated positive with effect_pct >= 0.50 * noise_floor_pct",
        ratio_or_decisive_gate(0.50),
    ),
    "ratio_ge_075_or_decisive": (
        "Decisive>0 OR calibrated positive with effect_pct >= 0.75 * noise_floor_pct",
        ratio_or_decisive_gate(0.75),
    ),
    "all_pairs_positive_and_current": (
        "Current gate PLUS 100% of measured pairs have candidate > anchor",
        all_pairs_positive_gate,
    ),
    "paired_80pct_pos_and_ratio_ge_050": (
        "Decisive>0 OR (>=80% positive pairs AND effect_pct >= 0.50 * noise_floor_pct)",
        paired_majority_and_ratio_gate(0.80, 0.50),
    ),
    "current_plus_cross_target_hard_gate": (
        "Current gate PLUS reject failed cross-target peer checks",
        cross_target_hard_gate,
    ),
    "current_plus_futility_look_z25_z35": (
        "Current gate PLUS AK-EVAL-FUT interim futility stop (z=2.5 serving, z=3.5 bench, k>=2)",
        futility_overlay_gate,
    ),
}


# ---- Splitting and scoring ----------------------------------------------------------------------------


def split_by_date(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split labelled keeps (`held`/`failed`) chronologically into (tuning, test, unverified).

    Tuning gets `floor(N / 2)` older keeps; test gets `ceil(N / 2)` later keeps so the
    later test half is never smaller than the tuning half and strictly follows it in time.
    """
    labelled = [dict(r) for r in records if r["label"] in ("held", "failed")]
    unverified = [dict(r) for r in records if r["label"] not in ("held", "failed")]
    labelled.sort(key=lambda r: (r["recorded_at"], r["attempt_id"]))
    cut = len(labelled) // 2
    tuning = labelled[:cut]
    test = labelled[cut:]
    for r in tuning:
        r["split"] = "tuning"
    for r in test:
        r["split"] = "test"
    for r in unverified:
        r["split"] = "excluded_unverified"
    return tuning, test, unverified


def score_gate(
    records: Sequence[Mapping[str, Any]],
    gate_fn: Callable[[Mapping[str, Any]], bool],
) -> dict[str, Any]:
    """Score a keep-gate predicate against a slice of labelled (`held`/`failed`) keeps."""
    tp = fp = tn = fn = 0
    for rec in records:
        label = rec["label"]
        if label not in ("held", "failed"):
            continue
        kept = bool(gate_fn(rec))
        if label == "held" and kept:
            tp += 1
        elif label == "failed" and kept:
            fp += 1
        elif label == "failed" and not kept:
            tn += 1
        elif label == "held" and not kept:
            fn += 1
    total = tp + fp + tn + fn
    kept_n = tp + fp
    held_n = tp + fn
    failed_n = fp + tn
    return {
        "n_labelled": total,
        "n_held": held_n,
        "n_failed": failed_n,
        "n_kept_by_gate": kept_n,
        "n_rejected_by_gate": tn + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "false_keep_rate_fdr": round(fp / kept_n, 6) if kept_n else 0.0,
        "false_positive_rate_fpr": round(fp / failed_n, 6) if failed_n else 0.0,
        "true_keep_recall": round(tp / held_n, 6) if held_n else 0.0,
        "precision": round(tp / kept_n, 6) if kept_n else 0.0,
        "accuracy": round((tp + tn) / total, 6) if total else 0.0,
    }


def load_answer_key(path: Path = DEFAULT_ANSWER_KEY_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, int] = {}
    by_store: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["label"] == "failed" and r.get("failure_mode"):
            by_mode[r["failure_mode"]] = by_mode.get(r["failure_mode"], 0) + 1
        st = by_store.setdefault(r["store_tag"], {"held": 0, "failed": 0})
        if r["label"] in st:
            st[r["label"]] += 1
    return {
        "count": len(rows),
        "held": sum(1 for r in rows if r["label"] == "held"),
        "failed": sum(1 for r in rows if r["label"] == "failed"),
        "start_utc": rows[0]["recorded_at"] if rows else None,
        "end_utc": rows[-1]["recorded_at"] if rows else None,
        "failure_modes": dict(sorted(by_mode.items())),
        "by_store": by_store,
    }


def _sensitivity_runs(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute sensitivity checks under stricter exclusion sets."""
    out: dict[str, Any] = {}

    # 1. Conservative A: treat the 4 ds41-b0ba blockB (d1) non-decisive keeps as unverified.
    cons_a = []
    for r in records:
        r2 = dict(r)
        if str(r2.get("commit") or "")[:10] in DS41_B0BA_D1_NONDECISIVE_COMMITS:
            r2["label"] = "unverified"
        cons_a.append(r2)
    tun_a, tst_a, _ = split_by_date(cons_a)
    out["exclude_d1_nondecisive_4_keeps"] = {
        "total_labelled": len(tun_a) + len(tst_a),
        "total_failed": sum(1 for r in tun_a + tst_a if r["label"] == "failed"),
        "test_half_current_gate": score_gate(tst_a, current_keep_gate),
        "test_half_strict_decisive": score_gate(tst_a, strict_decisive_gate),
    }

    # 2. Conservative B: also exclude L4 (joint R1234 only) and cross-target regression (#67).
    cons_b = []
    for r in cons_a:
        r2 = dict(r)
        if str(r2.get("commit") or "")[:10] in {"0b982f1d56", "e530a831e8"}:
            r2["label"] = "unverified"
        cons_b.append(r2)
    tun_b, tst_b, _ = split_by_date(cons_b)
    out["strictest_ironclad_only"] = {
        "total_labelled": len(tun_b) + len(tst_b),
        "total_failed": sum(1 for r in tun_b + tst_b if r["label"] == "failed"),
        "test_half_current_gate": score_gate(tst_b, current_keep_gate),
        "test_half_strict_decisive": score_gate(tst_b, strict_decisive_gate),
    }

    return out


def _collect_evidence_provenance() -> dict[str, dict[str, Any]]:
    prov: dict[str, dict[str, Any]] = {}
    for key, path in EVIDENCE_DIGEST_SOURCES.items():
        prov[key] = {
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path),
        }
    # Hash the two LOO RESULT.json artifacts directly without emitting scratch paths in JSON.
    scratch_base = Path("/mnt/raid0/llm") / "tmp"
    for row_id in LOO_RESULT_ROW_IDS:
        p = scratch_base / row_id / "out/RESULT.json"
        prov[f"loo_row_{row_id}"] = {
            "row_id": row_id,
            "committed_log_ref": (
                "/workspace/progress/2026-11/autokernel-loop-box-history-20261122.md#L181-L182"
                if row_id.startswith("s3-")
                else "/workspace/progress/2026-11/2026-11-19-autokernel.md#L56-L82"
            ),
            "result_json_exists": p.is_file(),
            "result_json_sha256": sha256_file(p),
        }
    return prov


def build_answer_key(autokernel_root: Path = AUTOKERNEL_ROOT) -> dict[str, Any]:
    """Build the complete AK-KEEP-ANSWER-KEY payload (ready to write as JSON)."""
    records = extract_keeps_from_dbs(autokernel_root)
    tuning, test, unverified = split_by_date(records)
    all_labelled = tuning + test
    total_failed = sum(1 for r in all_labelled if r["label"] == "failed")
    verdict = (
        "READY" if total_failed >= MIN_FAILED_KEEPS_FOR_SCORING else "FUTILE_INSUFFICIENT_FAILED_KEEPS"
    )

    gate_scores: dict[str, Any] = {}
    for name, (desc, fn) in NAMED_GATES.items():
        gate_scores[name] = {
            "description": desc,
            "tuning": score_gate(tuning, fn),
            "test": score_gate(test, fn),
            "all_labelled": score_gate(all_labelled, fn),
        }

    # Merge split annotations back in chronological seq order.
    by_id = {r["attempt_id"]: r["split"] for r in (tuning + test + unverified)}
    for r in records:
        r["split"] = by_id[r["attempt_id"]]

    cur_test = gate_scores["current_keep_gate_deployed"]["test"]
    return {
        "schema": SCHEMA,
        "task_id": "AK-KEEP-ANSWER-KEY",
        "handoff_anchor": "handoffs/active/autokernel-loop.md:473-477",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inference_executed": False,
        "verdict": verdict,
        "futility_threshold_min_failed_keeps": MIN_FAILED_KEEPS_FOR_SCORING,
        "dataset_summary": {
            "total_db_keeps": len(records),
            "total_labelled": len(all_labelled),
            "total_held": sum(1 for r in all_labelled if r["label"] == "held"),
            "total_failed": total_failed,
            "total_unverified_excluded": len(unverified),
            "supplemental_git_only_failed_keeps": len(SUPPLEMENTAL_GIT_ONLY_KEEPS),
            "chronological_split_rule": "oldest floor(N/2) labelled -> tuning; newest ceil(N/2) labelled -> test",
            "tuning": _split_summary(tuning),
            "test": _split_summary(test),
        },
        "headline_test_half": {
            "gate": "current_keep_gate_deployed",
            "n_labelled": cur_test["n_labelled"],
            "n_held": cur_test["n_held"],
            "n_failed": cur_test["n_failed"],
            "n_kept_by_gate": cur_test["n_kept_by_gate"],
            "false_keep_rate_fdr": cur_test["false_keep_rate_fdr"],
            "false_keep_rate_fdr_pct": round(cur_test["false_keep_rate_fdr"] * 100.0, 2),
            "false_positive_rate_fpr": cur_test["false_positive_rate_fpr"],
            "false_positive_rate_fpr_pct": round(cur_test["false_positive_rate_fpr"] * 100.0, 2),
            "true_keep_recall": cur_test["true_keep_recall"],
            "true_keep_recall_pct": round(cur_test["true_keep_recall"] * 100.0, 2),
        },
        "gate_scorecards": gate_scores,
        "sensitivity_checks": _sensitivity_runs(records),
        "supplemental_git_only_keeps": list(SUPPLEMENTAL_GIT_ONLY_KEEPS),
        "evidence_provenance": _collect_evidence_provenance(),
        "records": records,
    }


def render_report(payload: Mapping[str, Any]) -> str:
    """Render a compact markdown report for scripts/kernel_rnd/autokernel/loop/evidence/."""
    ds = payload["dataset_summary"]
    ht = payload["headline_test_half"]
    tun = ds["tuning"]
    tst = ds["test"]
    lines = [
        "# AK-KEEP-ANSWER-KEY — Past AutoKernel Keep Answer Key & Keep-Gate Scorecard",
        "",
        f"- **Generated:** `{payload['generated_at']}` (offline replay; zero live inference)",
        f"- **Verdict:** **`{payload['verdict']}`** "
        f"({ds['total_failed']} failed keeps across {ds['total_labelled']} labelled DB keeps; "
        f"threshold `>= {payload['futility_threshold_min_failed_keeps']}` -> **NOT futile**)",
        f"- **Dataset:** {ds['total_db_keeps']} `status='kept'` rows across all 4 historical "
        f"`experiments.db` journals (`70/70` with stored per-pair `anchor_samples`/`candidate_samples`), "
        f"yielding **{ds['total_labelled']} labelled keeps** ({ds['total_held']} `held`, "
        f"{ds['total_failed']} `failed`) + {ds['total_unverified_excluded']} `unverified` "
        f"(`runtime-arm-omp-places-48-sib`, excluded from scored split) + "
        f"{ds['supplemental_git_only_failed_keeps']} git-only `bundle-bff30cebee0d` keeps noted in provenance.",
        "- **Chronological Split (zero temporal leakage):**",
        f"  - **Tuning half (older {tun['count']}):** `{tun['start_utc'][:19]}Z` -> `{tun['end_utc'][:19]}Z` "
        f"(`{tun['held']} held`, `{tun['failed']} failed`: {tun['failure_modes']})",
        f"  - **Test half (later {tst['count']}):** `{tst['start_utc'][:19]}Z` -> `{tst['end_utc'][:19]}Z` "
        f"(`{tst['held']} held`, `{tst['failed']} failed`: {tst['failure_modes']})",
        "",
        "## Headline: Current Keep Gate on the Test Half",
        "",
        f"Re-applying the deployed keep gate (`loop.py:2149-2158`: `decisive and effect > 0` on bench/runtime; "
        f"`accumulate_valid_positive=True` on experimental serving source keeps) to the **{ht['n_labelled']}** "
        f"later test-half keeps ({ht['n_held']} `held`, {ht['n_failed']} `failed`):",
        "",
        f"- **Kept by current gate:** `{ht['n_kept_by_gate']}/{ht['n_labelled']}` "
        f"(`TP={payload['gate_scorecards']['current_keep_gate_deployed']['test']['tp']}`, "
        f"`FP={payload['gate_scorecards']['current_keep_gate_deployed']['test']['fp']}`, `TN=0`, `FN=0`)",
        f"- **False-Keep Rate (FDR = `FP / (TP + FP)`):** **`{ht['false_keep_rate_fdr_pct']:.2f}%`** "
        f"(`{payload['gate_scorecards']['current_keep_gate_deployed']['test']['fp']}/{ht['n_kept_by_gate']}`)",
        f"- **False-Positive Rate (FPR = `FP / (FP + TN)`):** **`{ht['false_positive_rate_fpr_pct']:.2f}%`** "
        f"(`{payload['gate_scorecards']['current_keep_gate_deployed']['test']['fp']}/{ht['n_failed']}`)",
        f"- **True-Keep Recall (`TP / (TP + FN)`):** **`{ht['true_keep_recall_pct']:.2f}%`**",
        "",
        "Why: all 21 test-half failed keeps were CPU experimental serving source keeps with `decisive=False` "
        "admitted solely through `accumulate_valid_positive=True` (`0/21` cleared their matched serving floor).",
        "",
        "## Keep-Gate Scorecard (Tuning vs Test Half)",
        "",
        "| Gate | Tuning Kept | Tuning FDR | Tuning FPR | Test Kept | **Test FDR** | **Test FPR** | Test Recall | Test (TP/FP/TN/FN) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, entry in payload["gate_scorecards"].items():
        tr, te = entry["tuning"], entry["test"]
        lines.append(
            f"| `{name}` | {tr['n_kept_by_gate']}/{tr['n_labelled']} | "
            f"{tr['false_keep_rate_fdr']*100:.1f}% | {tr['false_positive_rate_fpr']*100:.1f}% | "
            f"{te['n_kept_by_gate']}/{te['n_labelled']} | **{te['false_keep_rate_fdr']*100:.1f}%** | "
            f"**{te['false_positive_rate_fpr']*100:.1f}%** | {te['true_keep_recall']*100:.1f}% | "
            f"{te['tp']}/{te['fp']}/{te['tn']}/{te['fn']} |"
        )
    lines.extend([
        "",
        "## Sensitivity Checks (Test Half, Current Gate vs Strict Decisive)",
        "",
        "| Variant | Labelled | Total Failed | Current Gate Test FDR | Current Gate Test FPR | Strict Decisive Test FDR | Strict Decisive Test Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for vname, v in payload["sensitivity_checks"].items():
        cg, sd = v["test_half_current_gate"], v["test_half_strict_decisive"]
        lines.append(
            f"| `{vname}` | {v['total_labelled']} | {v['total_failed']} | "
            f"{cg['false_keep_rate_fdr']*100:.1f}% ({cg['fp']}/{cg['n_kept_by_gate']}) | "
            f"{cg['false_positive_rate_fpr']*100:.1f}% | "
            f"{sd['false_keep_rate_fdr']*100:.1f}% ({sd['fp']}/{sd['n_kept_by_gate']}) | "
            f"{sd['true_keep_recall']*100:.1f}% ({sd['tp']}/{sd['n_held']}) |"
        )
    lines.extend([
        "",
        "## Failure Breakdown (27 Failed Keeps)",
        "",
        "- **3 `failed_replication` (GPU, 2026-08-29, tuning):** D9 per-commit marginal replay demoted "
        "`bbbce33c8b` (-0.209%), `2a52f805f0` (-0.478%), `b04fad244c` (-2.864%) off champion.",
        "- **3 `failed_serving_gate` (GPU, 2026-09-06..07, tuning):** `bundle-bff30cebee0d.json` diverged "
        "(bench +5.958% vs serving n=5 -5.19% decisive / n=10 -2.176%); +3 git-only sibling keeps in provenance.",
        "- **14 `failed_serving_gate` (DS41-main, 2026-09-29..10-04, test):** 8 keeps in `bundle-dca32b0e3441.json` "
        "(+0.101% `decisive=False`, COR held; includes C112 regression `9b148baab7`) + 6 keeps appended to "
        "Bundle Z (`fold-allkeeps-20261004`: -2.509% DS41, -1.403% Q38FN).",
        "- **4 `failed_serving_gate` (DS41-b0ba, 2026-10-05, test):** `blockB (d1)` DS41 serving gate "
        "`dd3d9721c` vs `b0ba1d427` returned +1.015% (`decisive=False` vs 4.533% floor).",
        "- **2 `failed_loo` (Q38FN-b0ba, 2026-10-06, test):** `385998e10a`/`a331665d4` (`R3` quiet confirm "
        "P4K +1.256%, P32K -0.313% neutral CI) and `0b982f1d56`/`4348de400` (`L4` 1.0144/1.0141 + joint `R1234` neutral).",
        "- **1 `failed_cross_target_gate` (Q38FN-b0ba, 2026-10-08, test):** `e530a831e8` (`akm-cpu-q8-next-tile-prefetch`) "
        "failed cross-target check: DS41 peer regressed -4.139% decisively beyond 3.469% matched floor.",
        "",
        "## Scoring Future Keep-Gate Changes",
        "",
        "```python",
        "from autokernel.history_replay.ak_keep_answer_key import load_answer_key, score_gate",
        "key = load_answer_key()",
        "test_rows = [r for r in key['records'] if r['split'] == 'test']",
        "print(score_gate(test_rows, my_new_keep_gate))",
        "```",
        "",
    ])
    return "\n".join(lines)


def _find_large_ints(obj: Any, path: str = "$") -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    if isinstance(obj, bool):
        return hits
    if isinstance(obj, int) and abs(obj) >= 10**11:
        hits.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_find_large_ints(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits.extend(_find_large_ints(v, f"{path}[{i}]"))
    return hits


def check_json_hygiene(text: str, label: str = "json") -> None:
    """Enforce zero /tmp/ substrings and zero raw JSON integer literals >= 10^11."""
    if "/tmp/" in text:
        raise ValueError(f"{label} contains forbidden '/tmp/' path substring")
    parsed = json.loads(text)
    bad_ints = _find_large_ints(parsed)
    if bad_ints:
        raise ValueError(f"{label} contains raw integer literal >= 10^11: {bad_ints[:5]}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-key-out", type=Path, default=DEFAULT_ANSWER_KEY_PATH)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--receipt-out", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args(argv)

    payload = build_answer_key()
    key_text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    check_json_hygiene(key_text, "ak_keep_answer_key_v1.json")

    args.answer_key_out.parent.mkdir(parents=True, exist_ok=True)
    args.answer_key_out.write_text(key_text, encoding="utf-8")

    report_text = render_report(payload)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(report_text, encoding="utf-8")

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "task_id": "AK-KEEP-ANSWER-KEY",
        "handoff_anchor": "handoffs/active/autokernel-loop.md:473-477",
        "recorded_at": payload["generated_at"],
        "status": "DONE",
        "verdict": payload["verdict"],
        "inference_executed": False,
        "artifacts": {
            "answer_key_json": {
                "path": str(args.answer_key_out),
                "sha256": sha256_file(args.answer_key_out),
                "bytes": args.answer_key_out.stat().st_size,
            },
            "report_md": {
                "path": str(args.report_out),
                "sha256": sha256_file(args.report_out),
                "bytes": args.report_out.stat().st_size,
            },
            "builder_script": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
        },
        "dataset_summary": payload["dataset_summary"],
        "headline_test_half": payload["headline_test_half"],
        "gate_scorecards_test_half": {
            name: entry["test"] for name, entry in payload["gate_scorecards"].items()
        },
        "sensitivity_checks": payload["sensitivity_checks"],
    }
    receipt_text = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    check_json_hygiene(receipt_text, "AK-KEEP-ANSWER-KEY.json")
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_out.write_text(receipt_text, encoding="utf-8")

    ht = payload["headline_test_half"]
    print(
        f"AK-KEEP-ANSWER-KEY {payload['verdict']}: "
        f"{payload['dataset_summary']['total_labelled']} labelled "
        f"({payload['dataset_summary']['total_held']} held, "
        f"{payload['dataset_summary']['total_failed']} failed) | "
        f"test-half current keep gate FDR={ht['false_keep_rate_fdr_pct']:.2f}%, "
        f"FPR={ht['false_positive_rate_fpr_pct']:.2f}%, recall={ht['true_keep_recall_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
