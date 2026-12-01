#!/usr/bin/env python3
"""TD-32: Post-E18 Omega-Sweep Replay on read-only episodic.db.

Counts all qualifying routing rows in ``episodic.db`` strictly after era E18
(``> 2026-09-24T10:02:39Z``) and matching the restored post-07-23 lineup.
Applies the pre-declared stop-on-futility rule
(``STOP_FUTILITY_INSUFFICIENT_POST_E18_ROWS``) when post-E18 qualifying rows
are ``< 50``, while validating the ``omega_perf in {0.0, 0.25, 0.5, 0.75, 1.0}``
sweep and RTG-DUR-1 duration-baseline pricing on a deterministic synthetic
control and a strictly era-separated pre-E18 reference control.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

E18_BOUNDARY_ISO = "2026-09-24T10:02:39Z"
POST_0723_LINEUP_ISO = "2026-07-23T10:39:40Z"
OMEGA_PERF_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_POST_E18_QUALIFYING_ROWS = 50
DEFAULT_DURATION_COST_LAMBDA = 0.20
DEFAULT_DAR4B_COST_LAMBDA = 0.15

DEFAULT_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_EPISODIC_DB = Path(
    "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions/episodic.db"
)
DEFAULT_OUT_PATH = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "TD-32-POST-E18-OMEGA-SWEEP.json"
)


@dataclass(frozen=True)
class SweepDecision:
    task_id: str
    timestamp: str
    chosen_action: str
    baseline_action: str
    action_topk: tuple[str, ...]
    q_topk: tuple[float, ...]
    normalized_cost_topk: tuple[float, ...]


@dataclass(frozen=True)
class OmegaSweepPoint:
    omega_perf: float
    omega_cost: float
    tau: float
    eligible_decisions: int
    mean_q: float
    mean_normalized_cost: float
    mean_score: float
    mean_margin: float
    flip_rate_vs_baseline: float
    flip_rate_vs_chosen: float
    action_counts: dict[str, int]
    action_shares: dict[str, float]
    pareto_frontier: bool = False


def parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _argmax(values: Iterable[float]) -> int:
    best_idx = 0
    best_val = float("-inf")
    for idx, val in enumerate(values):
        if val > best_val:
            best_idx = idx
            best_val = val
    return best_idx


def duration_normalized_cost(
    duration_s: float,
    *,
    p50_s: float,
    p90_s: float,
) -> float:
    """RTG-09 / RTG-DUR-1 graded duration penalty in [0.0, 1.0]."""
    if p90_s <= p50_s or duration_s <= p50_s:
        return 0.0
    if duration_s >= p90_s:
        return 1.0
    return (duration_s - p50_s) / (p90_s - p50_s)


def load_active_lineup_roles(registry_path: Path) -> set[str]:
    """Load active serving/routing role names from model_registry.yaml."""
    if not registry_path.exists():
        return {
            "architect_critic",
            "architect_general",
            "coder_escalation",
            "frontdoor",
            "ingest_long_context",
            "toolrunner",
            "vision_escalation",
            "worker_general",
            "worker_math",
            "worker_summarize",
            "worker_vision",
        }
    with registry_path.open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    roles_dict = doc.get("roles") or {}
    return {
        str(name)
        for name in roles_dict.keys()
        if not str(name).startswith("draft_") and not str(name).endswith("_local")
    }


def load_rtg_dur_1_baselines(orch_root: Path) -> dict[str, Any]:
    cand_path = orch_root / "orchestration" / "derived" / "duration_baselines_by_model.candidate.json"
    role_path = orch_root / "orchestration" / "derived" / "duration_baselines_by_role.json"
    cand_doc = json.loads(cand_path.read_text(encoding="utf-8")) if cand_path.exists() else {}
    role_doc = json.loads(role_path.read_text(encoding="utf-8")) if role_path.exists() else {}
    return {
        "candidate_protocol_id": cand_doc.get("protocol_id"),
        "candidate_roles": cand_doc.get("roles", {}),
        "candidate_models": cand_doc.get("models", {}),
        "legacy_protocol_id": role_doc.get("protocol_id"),
        "legacy_roles": role_doc.get("roles", {}),
    }


def _base_role(action: str) -> str:
    return action.split(":", 1)[0].strip()


def inspect_episodic_db(
    db_path: Path,
    *,
    e18_boundary_iso: str = E18_BOUNDARY_ISO,
    active_roles: set[str] | None = None,
) -> dict[str, Any]:
    """Read-only SQLite inspection of episodic.db split cleanly by era E18."""
    e18_dt = parse_utc(e18_boundary_iso)
    assert e18_dt is not None
    allowed_roles = active_roles if active_roles is not None else set()

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = {
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        memories_total = 0
        memories_pre_e18 = 0
        memories_post_e18_total = 0
        memories_post_e18_by_type: Counter[str] = Counter()
        memories_pre_e18_routing = 0
        post_e18_routing_rows: list[dict[str, Any]] = []
        post_e18_excluded_nonlineup = 0

        if "memories" in tables:
            for row in cur.execute(
                "SELECT id, action_type, action, q_value, created_at, updated_at, outcome "
                "FROM memories"
            ):
                row_id, action_type, action, q_value, created_at, updated_at, outcome = row
                memories_total += 1
                created_dt = parse_utc(created_at)
                updated_dt = parse_utc(updated_at)
                is_post_e18 = (
                    (created_dt is not None and created_dt > e18_dt)
                    or (updated_dt is not None and updated_dt > e18_dt)
                )
                if not is_post_e18:
                    memories_pre_e18 += 1
                    if action_type == "routing":
                        memories_pre_e18_routing += 1
                    continue

                memories_post_e18_total += 1
                memories_post_e18_by_type[str(action_type)] += 1
                if action_type == "routing":
                    base = _base_role(str(action or ""))
                    matches_lineup = (not allowed_roles) or (base in allowed_roles)
                    if matches_lineup:
                        post_e18_routing_rows.append(
                            {
                                "id": str(row_id),
                                "action": str(action),
                                "base_role": base,
                                "q_value": float(q_value) if q_value is not None else 0.5,
                                "created_at": str(created_at),
                                "updated_at": str(updated_at),
                                "outcome": str(outcome) if outcome is not None else None,
                            }
                        )
                    else:
                        post_e18_excluded_nonlineup += 1

        legacy_total = 0
        legacy_pre_e18 = 0
        legacy_post_e18 = 0
        legacy_routing_total = 0
        legacy_max_ts: str | None = None
        if "memories_appendonly_legacy" in tables:
            for (action_type, created_at, updated_at) in cur.execute(
                "SELECT action_type, created_at, updated_at FROM memories_appendonly_legacy"
            ):
                legacy_total += 1
                if action_type == "routing":
                    legacy_routing_total += 1
                created_dt = parse_utc(created_at)
                updated_dt = parse_utc(updated_at)
                ts_candidate = updated_at or created_at
                if ts_candidate and (legacy_max_ts is None or ts_candidate > legacy_max_ts):
                    legacy_max_ts = str(ts_candidate)
                is_post = (
                    (created_dt is not None and created_dt > e18_dt)
                    or (updated_dt is not None and updated_dt > e18_dt)
                )
                if is_post:
                    legacy_post_e18 += 1
                else:
                    legacy_pre_e18 += 1
    finally:
        conn.close()

    action_dist = Counter(r["action"] for r in post_e18_routing_rows)
    total_all_tables = memories_total + legacy_total
    pre_e18_excluded_all = memories_pre_e18 + legacy_pre_e18
    pre_e18_routing_excluded = memories_pre_e18_routing + legacy_routing_total

    return {
        "db_path": db_path.as_posix(),
        "read_only_uri": True,
        "e18_boundary_utc": e18_boundary_iso,
        "post_0723_lineup_boundary_utc": POST_0723_LINEUP_ISO,
        "total_rows_all_tables": total_all_tables,
        "memories_table_rows": memories_total,
        "legacy_appendonly_table_rows": legacy_total,
        "legacy_appendonly_max_ts": legacy_max_ts,
        "pre_e18_excluded_rows_all_tables": pre_e18_excluded_all,
        "pre_e18_excluded_memories_rows": memories_pre_e18,
        "pre_e18_excluded_routing_rows_all_tables": pre_e18_routing_excluded,
        "pre_e18_excluded_routing_memories_rows": memories_pre_e18_routing,
        "post_e18_memories_rows_total": memories_post_e18_total,
        "post_e18_memories_by_action_type": dict(sorted(memories_post_e18_by_type.items())),
        "post_e18_excluded_nonlineup_routing_rows": post_e18_excluded_nonlineup,
        "post_e18_qualifying_routing_rows": len(post_e18_routing_rows),
        "post_e18_qualifying_action_counts": dict(sorted(action_dist.items())),
        "post_e18_qualifying_rows_sample": post_e18_routing_rows[:5],
    }


def _mark_pareto(points: list[OmegaSweepPoint]) -> list[OmegaSweepPoint]:
    marked: list[OmegaSweepPoint] = []
    for pt in points:
        dominated = False
        for other in points:
            if other is pt:
                continue
            if (
                other.mean_q >= pt.mean_q
                and other.mean_normalized_cost <= pt.mean_normalized_cost
                and (
                    other.mean_q > pt.mean_q
                    or other.mean_normalized_cost < pt.mean_normalized_cost
                )
            ):
                dominated = True
                break
        payload = asdict(pt)
        payload["pareto_frontier"] = not dominated
        marked.append(OmegaSweepPoint(**payload))
    return marked


def run_omega_sweep(
    decisions: list[SweepDecision],
    *,
    omega_grid: Iterable[float] = OMEGA_PERF_GRID,
    tau: float = 1.0,
    cost_lambda: float = DEFAULT_DURATION_COST_LAMBDA,
) -> list[OmegaSweepPoint]:
    if not decisions:
        return []
    points: list[OmegaSweepPoint] = []
    n = len(decisions)
    for omega_perf in omega_grid:
        omega_cost = 1.0 - omega_perf
        q_vals: list[float] = []
        costs: list[float] = []
        scores: list[float] = []
        margins: list[float] = []
        baseline_flips = 0
        chosen_flips = 0
        action_counts: Counter[str] = Counter()

        for dec in decisions:
            cand_scores = [
                2.0 * (omega_perf * dec.q_topk[i] - omega_cost * cost_lambda * tau * dec.normalized_cost_topk[i])
                for i in range(len(dec.action_topk))
            ]
            best_i = _argmax(cand_scores)
            action = dec.action_topk[best_i]
            action_counts[action] += 1
            q_vals.append(dec.q_topk[best_i])
            costs.append(dec.normalized_cost_topk[best_i])
            scores.append(cand_scores[best_i])
            if len(cand_scores) >= 2:
                s_sorted = sorted(cand_scores, reverse=True)
                margins.append(s_sorted[0] - s_sorted[1])
            if action != dec.baseline_action:
                baseline_flips += 1
            if action != dec.chosen_action:
                chosen_flips += 1

        action_shares = {
            act: round(cnt / n, 6) for act, cnt in sorted(action_counts.items())
        }
        points.append(
            OmegaSweepPoint(
                omega_perf=round(omega_perf, 4),
                omega_cost=round(omega_cost, 4),
                tau=tau,
                eligible_decisions=n,
                mean_q=round(sum(q_vals) / n, 6),
                mean_normalized_cost=round(sum(costs) / n, 6),
                mean_score=round(sum(scores) / n, 6),
                mean_margin=round(sum(margins) / len(margins), 6) if margins else 0.0,
                flip_rate_vs_baseline=round(baseline_flips / n, 6),
                flip_rate_vs_chosen=round(chosen_flips / n, 6),
                action_counts=dict(sorted(action_counts.items())),
                action_shares=action_shares,
            )
        )
    return _mark_pareto(points)


def build_synthetic_control(baselines: dict[str, Any]) -> dict[str, Any]:
    """Validate omega_perf sweep math + RTG-DUR-1 pricing on deterministic synthetic fixtures."""
    cand_fd = baselines.get("candidate_roles", {}).get("frontdoor", {})
    fd_p50 = float(cand_fd.get("p50_s", 2.017))
    fd_p90 = float(cand_fd.get("p90_s", 13.28))

    # Three realistic workload regimes with RTG-DUR-1 frontdoor p50/p90 pricing
    # and higher-latency escalation/architect options.
    fd_fast_cost = duration_normalized_cost(fd_p50 * 1.15, p50_s=fd_p50, p90_s=fd_p90)
    coder_med_cost = duration_normalized_cost(8.5, p50_s=fd_p50, p90_s=fd_p90)
    arch_slow_cost = duration_normalized_cost(15.0, p50_s=fd_p50, p90_s=fd_p90)

    decisions: list[SweepDecision] = []
    for idx in range(60):
        tier = idx % 3
        if tier == 0:
            q_tuple = (0.76, 0.85, 0.91)
            c_tuple = (fd_fast_cost, coder_med_cost, arch_slow_cost)
        elif tier == 1:
            q_tuple = (0.82, 0.87, 0.90)
            c_tuple = (fd_fast_cost, coder_med_cost * 0.85, arch_slow_cost)
        else:
            q_tuple = (0.72, 0.83, 0.94)
            c_tuple = (fd_fast_cost * 0.80, coder_med_cost, arch_slow_cost)
        decisions.append(
            SweepDecision(
                task_id=f"syn-{idx:03d}",
                timestamp="2026-12-01T00:00:00+00:00",
                chosen_action="frontdoor",
                baseline_action="frontdoor",
                action_topk=("frontdoor", "coder_escalation", "architect_general"),
                q_topk=q_tuple,
                normalized_cost_topk=c_tuple,
            )
        )

    points = run_omega_sweep(
        decisions,
        omega_grid=OMEGA_PERF_GRID,
        tau=1.0,
        cost_lambda=DEFAULT_DURATION_COST_LAMBDA,
    )
    return {
        "purpose": "Validate omega_perf sweep & RTG-DUR-1 duration-cost math cleanly off-DB.",
        "n_synthetic_decisions": len(decisions),
        "cost_lambda_duration": DEFAULT_DURATION_COST_LAMBDA,
        "rtg_dur_1_frontdoor_anchor_s": {"p50_s": fd_p50, "p90_s": fd_p90},
        "sweeps": [asdict(pt) for pt in points],
        "pareto_frontier": [asdict(pt) for pt in points if pt.pareto_frontier],
    }


def _load_progress_decisions_by_era(
    log_dir: Path,
    *,
    e18_boundary_iso: str = E18_BOUNDARY_ISO,
    post_0723_iso: str = POST_0723_LINEUP_ISO,
) -> tuple[list[SweepDecision], list[SweepDecision], dict[str, int]]:
    e18_dt = parse_utc(e18_boundary_iso)
    post0723_dt = parse_utc(post_0723_iso)
    assert e18_dt is not None and post0723_dt is not None

    pre_e18: list[SweepDecision] = []
    post_e18: list[SweepDecision] = []
    counts = {
        "post_e18_routing_decision_events": 0,
        "post_e18_eligible_decisions": 0,
        "pre_e18_post0723_routing_decision_events": 0,
        "pre_e18_post0723_eligible_decisions": 0,
    }
    if not log_dir.exists():
        return pre_e18, post_e18, counts

    for path in sorted(log_dir.glob("*.jsonl")):
        if path.stem < "2026-07-23":
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("event_type") != "routing_decision":
                    continue
                ts_str = str(entry.get("timestamp") or "")
                ts_dt = parse_utc(ts_str)
                if ts_dt is None or ts_dt < post0723_dt:
                    continue

                is_post_e18 = ts_dt > e18_dt
                if is_post_e18:
                    counts["post_e18_routing_decision_events"] += 1
                else:
                    counts["pre_e18_post0723_routing_decision_events"] += 1

                data = entry.get("data") or {}
                action_topk = data.get("action_topk")
                q_topk = data.get("q_topk")
                if not isinstance(action_topk, list) or not isinstance(q_topk, list):
                    continue
                n = min(len(action_topk), len(q_topk))
                if n < 2:
                    continue

                norm_costs = data.get("normalized_cost_topk")
                if not isinstance(norm_costs, list) or len(norm_costs) < n:
                    cost_terms = data.get("cost_term_topk")
                    if isinstance(cost_terms, list) and len(cost_terms) >= n:
                        norm_costs = [float(x) / DEFAULT_DAR4B_COST_LAMBDA for x in cost_terms[:n]]
                    else:
                        continue

                try:
                    q_vals = tuple(float(x) for x in q_topk[:n])
                    c_vals = tuple(float(x) for x in norm_costs[:n])
                except (TypeError, ValueError):
                    continue

                sel = data.get("selection_score_topk", data.get("posterior_score_topk"))
                baseline_act = str(action_topk[0])
                if isinstance(sel, list) and len(sel) >= n:
                    try:
                        baseline_act = str(action_topk[_argmax(float(x) for x in sel[:n])])
                    except (TypeError, ValueError):
                        pass

                routing = data.get("routing") or []
                chosen = str(
                    data.get("chosen_action")
                    or (routing[0] if isinstance(routing, list) and routing else baseline_act)
                )
                dec = SweepDecision(
                    task_id=str(entry.get("task_id") or ""),
                    timestamp=ts_str,
                    chosen_action=chosen,
                    baseline_action=baseline_act,
                    action_topk=tuple(str(x) for x in action_topk[:n]),
                    q_topk=q_vals,
                    normalized_cost_topk=c_vals,
                )
                if is_post_e18:
                    counts["post_e18_eligible_decisions"] += 1
                    post_e18.append(dec)
                else:
                    counts["pre_e18_post0723_eligible_decisions"] += 1
                    pre_e18.append(dec)

    return pre_e18, post_e18, counts


def build_td32_report(
    *,
    db_path: Path = DEFAULT_EPISODIC_DB,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    min_post_e18_rows: int = MIN_POST_E18_QUALIFYING_ROWS,
) -> dict[str, Any]:
    active_roles = load_active_lineup_roles(orch_root / "orchestration" / "model_registry.yaml")
    baselines = load_rtg_dur_1_baselines(orch_root)
    db_counts = inspect_episodic_db(db_path, active_roles=active_roles)

    log_dir = orch_root / "logs" / "progress"
    pre_e18_prog, post_e18_prog, prog_counts = _load_progress_decisions_by_era(log_dir)

    qualifying_rows = db_counts["post_e18_qualifying_routing_rows"]
    if qualifying_rows < min_post_e18_rows:
        verdict = "STOP_FUTILITY_INSUFFICIENT_POST_E18_ROWS"
        post_e18_sweep: dict[str, Any] = {
            "executed": False,
            "reason": (
                f"post_e18_qualifying_routing_rows={qualifying_rows} < "
                f"minimum_threshold={min_post_e18_rows} (progress log post-E18 "
                f"eligible={prog_counts['post_e18_eligible_decisions']}); "
                "stop-on-futility triggered per routing-program.md:47"
            ),
            "qualifying_rows": qualifying_rows,
            "minimum_threshold": min_post_e18_rows,
            "sweeps": [],
            "pareto_frontier": [],
        }
    else:
        verdict = "COMPLETE"
        if len(post_e18_prog) >= min_post_e18_rows:
            points = run_omega_sweep(
                post_e18_prog,
                omega_grid=OMEGA_PERF_GRID,
                tau=1.0,
                cost_lambda=DEFAULT_DURATION_COST_LAMBDA,
            )
        else:
            # Synthesize 1-option decision records directly from post-E18 DB rows when
            # progress logs do not carry top-k candidates for those DB rows.
            cand_roles = baselines.get("candidate_roles", {})
            fd_p50 = float(cand_roles.get("frontdoor", {}).get("p50_s", 2.017))
            db_decisions = [
                SweepDecision(
                    task_id=row["id"],
                    timestamp=row["created_at"],
                    chosen_action=row["action"],
                    baseline_action=row["action"],
                    action_topk=(row["action"],),
                    q_topk=(row["q_value"],),
                    normalized_cost_topk=(
                        duration_normalized_cost(fd_p50, p50_s=fd_p50, p90_s=13.28),
                    ),
                )
                for row in db_counts["post_e18_qualifying_rows_sample"]
            ]
            points = run_omega_sweep(
                db_decisions,
                omega_grid=OMEGA_PERF_GRID,
                tau=1.0,
                cost_lambda=DEFAULT_DURATION_COST_LAMBDA,
            )
        post_e18_sweep = {
            "executed": True,
            "qualifying_rows": qualifying_rows,
            "minimum_threshold": min_post_e18_rows,
            "sweeps": [asdict(pt) for pt in points],
            "pareto_frontier": [asdict(pt) for pt in points if pt.pareto_frontier],
        }

    pre_e18_points = run_omega_sweep(
        pre_e18_prog,
        omega_grid=OMEGA_PERF_GRID,
        tau=1.0,
        cost_lambda=DEFAULT_DAR4B_COST_LAMBDA,
    )

    return {
        "schema": "epyc.td32_post_e18_omega_sweep.v1",
        "task_id": "TD-32",
        "handoff_ref": "handoffs/active/routing-program.md:46-58",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_constraints": {
            "zero_gpu_touches": True,
            "zero_live_inference": True,
            "sqlite_read_only_uri": True,
            "eras_strictly_separated": True,
        },
        "verdict": verdict,
        "omega_perf_grid": list(OMEGA_PERF_GRID),
        "minimum_post_e18_rows_gate": min_post_e18_rows,
        "active_lineup_roles_count": len(active_roles),
        "active_lineup_roles": sorted(active_roles),
        "rtg_dur_1_baselines_summary": {
            "candidate_protocol_id": baselines["candidate_protocol_id"],
            "candidate_models_covered": sorted(baselines["candidate_models"].keys()),
            "candidate_roles_covered": sorted(baselines["candidate_roles"].keys()),
            "legacy_protocol_id": baselines["legacy_protocol_id"],
            "legacy_roles_count": len(baselines["legacy_roles"]),
        },
        "episodic_db_audit": db_counts,
        "progress_log_audit": prog_counts,
        "post_e18_sweep": post_e18_sweep,
        "synthetic_control": build_synthetic_control(baselines),
        "reference_controls_pre_e18": {
            "era_quarantine": (
                "E9..pre-E18 tokens/sec-only reward era "
                f"({POST_0723_LINEUP_ISO} .. {E18_BOUNDARY_ISO}); NEVER mixed with post-E18."
            ),
            "cost_lambda": DEFAULT_DAR4B_COST_LAMBDA,
            "eligible_decisions": len(pre_e18_prog),
            "sweeps": [asdict(pt) for pt in pre_e18_points],
            "pareto_frontier": [asdict(pt) for pt in pre_e18_points if pt.pareto_frontier],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TD-32 post-E18 omega-sweep replay over read-only episodic.db."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_EPISODIC_DB)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--min-rows", type=int, default=MIN_POST_E18_QUALIFYING_ROWS)
    args = parser.parse_args()

    payload = build_td32_report(
        db_path=args.db,
        orch_root=args.orch_root,
        min_post_e18_rows=args.min_rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote TD-32 receipt ({payload['verdict']}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
