#!/usr/bin/env python3
"""HIL-15b 30-70% pass-band labelled tool-requiring task suite and dependency AUC evaluator.

Generates 20 deterministic, multi-step tool-requiring workspace tasks spanning 4 families
(5 tasks each):
  - ``lcg_hard_chain`` (anchored on ``lcg5-hard`` stage-1 parameters)
  - ``cross_file_reconciliation``
  - ``log_forensics_aggregation``
  - ``code_graph_invariant``

Every task requires >= 3 real file reads and multi-step deterministic computation across
materialized workspace files, has a script-generated exact ground-truth answer, and uses
a zero-LLM-judge exact grader.

Includes a non-degenerate Dependency AUC & Task-Resampled CI evaluator matching the
``tool_dependency`` schema and out-of-fold / counterfeit-control methodology in
``epyc-orchestrator/src/trace/dependency_features.py``, refusing degenerate cohorts
(``pass_rate`` outside ``[0.30, 0.70]``, ``n_failed < 6``, ``n_passed < 6``, or
``n_tasks < 5``) as ``INSUFFICIENT_OUTCOME_VARIANCE``.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "epyc.hil15b_hard_tool_tasks.v1"
DEFAULT_SEED = 20261201
FAMILIES: tuple[str, ...] = (
    "lcg_hard_chain",
    "cross_file_reconciliation",
    "log_forensics_aggregation",
    "code_graph_invariant",
)
PASS_RATE_MIN = 0.30
PASS_RATE_MAX = 0.70
MIN_PASSED_RUNS = 6
MIN_FAILED_RUNS = 6
MIN_EVALUABLE_TASKS = 5
MIN_CLASS_TASKS = 2
DEFAULT_BOOTSTRAP_SAMPLES = 500
WORKSPACE_MANIFEST_NAME = ".hil15b_manifest.json"

# Exact lcg5-hard anchor from HIL-15b v2.
LCG5_ANCHOR_PARAMS: dict[str, int] = {
    "x0": 12345,
    "a": 1103515245,
    "c": 12345,
    "m": 2147483648,
    "n": 5,
}


@dataclass(frozen=True)
class HardToolTask:
    """Self-contained deterministic tool-requiring benchmark task."""

    task_key: str
    family: str
    candidate_split: str
    anchor: bool
    tool_required: bool
    min_required_reads: int
    required_files: tuple[str, ...]
    files: dict[str, str]
    file_sha256s: dict[str, str]
    manifest_sha256: str
    prompt: str
    answer: str
    expect: str

    def to_dict(self, *, include_files: bool = True, include_answer: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_key": self.task_key,
            "family": self.family,
            "candidate_split": self.candidate_split,
            "anchor": self.anchor,
            "tool_required": self.tool_required,
            "min_required_reads": self.min_required_reads,
            "required_files": list(self.required_files),
            "file_sha256s": dict(self.file_sha256s),
            "manifest_sha256": self.manifest_sha256,
            "prompt": self.prompt,
        }
        if include_files:
            payload["files"] = dict(self.files)
        if include_answer:
            payload["answer"] = self.answer
            payload["expect"] = self.expect
        return payload


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _build_task(
    *,
    task_key: str,
    family: str,
    candidate_split: str,
    anchor: bool,
    required_files: Sequence[str],
    files: Mapping[str, str],
    prompt: str,
    answer: str,
) -> HardToolTask:
    sorted_files = {k: files[k] for k in sorted(files)}
    file_hashes = {k: _sha256_text(v) for k, v in sorted_files.items()}
    req_tuple = tuple(required_files)
    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "task_key": task_key,
        "family": family,
        "candidate_split": candidate_split,
        "required_files": list(req_tuple),
        "file_sha256s": file_hashes,
    }
    manifest_sha = _sha256_text(_canonical_json(manifest_payload))
    expect = r"\A\s*" + re.escape(answer) + r"\s*\Z"
    return HardToolTask(
        task_key=task_key,
        family=family,
        candidate_split=candidate_split,
        anchor=anchor,
        tool_required=True,
        min_required_reads=len(req_tuple),
        required_files=req_tuple,
        files=sorted_files,
        file_sha256s=file_hashes,
        manifest_sha256=manifest_sha,
        prompt=prompt,
        answer=answer,
        expect=expect,
    )


# ---------------------------------------------------------------------------
# Family 1: lcg_hard_chain
# ---------------------------------------------------------------------------


def _lcg_iter(x0: int, a: int, c: int, m: int, n: int) -> int:
    x = x0
    for _ in range(n):
        x = (a * x + c) % m
    return x


def _generate_lcg_hard_tasks(rng: random.Random) -> list[HardToolTask]:
    tasks: list[HardToolTask] = []
    moduli = [2147483648, 2147483647, 1000000007, 998244353, 2147483629]
    multipliers = [1103515245, 48271, 16807, 69069, 22695477]

    for idx in range(5):
        task_key = f"lcg-hard-{idx}"
        split = "heldout" if idx == 4 else "calibration"
        is_anchor = idx == 0

        if is_anchor:
            s1 = dict(LCG5_ANCHOR_PARAMS)
        else:
            s1 = {
                "x0": rng.randint(1000, 99999),
                "a": multipliers[idx],
                "c": rng.randint(101, 9999),
                "m": moduli[idx],
                "n": 6 + idx,
            }

        x1 = _lcg_iter(s1["x0"], s1["a"], s1["c"], s1["m"], s1["n"])
        selector = x1 % 3

        salts = {f"k{j}": f"{rng.randrange(16**8):08x}" for j in range(5)}
        stage2_candidates: dict[str, dict[str, Any]] = {}
        for j in range(3):
            stage2_candidates[f"stages/stage2_{j}.json"] = {
                "a": multipliers[(idx + j + 1) % len(multipliers)],
                "c": rng.randint(313, 88887),
                "m": moduli[(idx + j) % len(moduli)],
                "n": 4 + ((idx + j) % 5),
                "salt_key": f"k{(idx + j) % 5}",
            }

        chosen_rel = f"stages/stage2_{selector}.json"
        s2 = stage2_candidates[chosen_rel]
        x2 = _lcg_iter(x1, s2["a"], s2["c"], s2["m"], s2["n"])
        salt_val = salts[s2["salt_key"]]
        digest8 = _sha256_text(f"{x2}:{salt_val}")[:8]
        answer = f"{x2}:{digest8}"

        index_doc = {
            "stage1_path": "stages/stage1.json",
            "candidate_stage2_paths": [
                "stages/stage2_0.json",
                "stages/stage2_1.json",
                "stages/stage2_2.json",
            ],
            "salts_path": "stages/salts.json",
            "selector_mod": 3,
            "anchor_note": "lcg5-hard stage1" if is_anchor else "seeded stage1",
        }

        files = {
            "index.json": json.dumps(index_doc, indent=2, sort_keys=True) + "\n",
            "stages/stage1.json": json.dumps(s1, indent=2, sort_keys=True) + "\n",
            "stages/salts.json": json.dumps(salts, indent=2, sort_keys=True) + "\n",
        }
        for rel, payload in stage2_candidates.items():
            files[rel] = json.dumps(payload, indent=2, sort_keys=True) + "\n"

        prompt = (
            f"Workspace task {task_key} (lcg_hard_chain): Read 'index.json' and 'stages/stage1.json'. "
            "Compute x_mid = LCG_n(x0, a, c, m, n) via x_(i+1) = (a * x_i + c) mod m. "
            "Select candidate_stage2_paths[x_mid % selector_mod], read that stage-2 JSON file "
            "and 'stages/salts.json', then run stage-2 LCG starting from x_mid to get x_final. "
            "Compute sha256(f'{x_final}:{salts[salt_key]}').hexdigest()[:8]. "
            "Reply with only '<x_final>:<digest8>'."
        )
        tasks.append(
            _build_task(
                task_key=task_key,
                family="lcg_hard_chain",
                candidate_split=split,
                anchor=is_anchor,
                required_files=("index.json", "stages/stage1.json", chosen_rel, "stages/salts.json"),
                files=files,
                prompt=prompt,
                answer=answer,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Family 2: cross_file_reconciliation
# ---------------------------------------------------------------------------


def _generate_reconciliation_tasks(rng: random.Random) -> list[HardToolTask]:
    tasks: list[HardToolTask] = []
    accounts = ["acct_alpha", "acct_beta", "acct_gamma", "acct_delta"]

    for idx in range(5):
        task_key = f"reconcile-{idx}"
        split = "heldout" if idx == 4 else "calibration"

        opening = {a: rng.randint(180, 480) for a in accounts}
        default_fee_bps = 200 + idx * 50

        override_rows = [
            {
                "override_id": "ovr_fee_low",
                "account": "acct_alpha",
                "action": "fee_bps",
                "value": str(50 + idx * 10),
                "effective_seq": "1",
            },
            {
                "override_id": "ovr_fee_high",
                "account": "acct_beta",
                "action": "fee_bps",
                "value": str(500 + idx * 25),
                "effective_seq": "1",
            },
            {
                "override_id": "ovr_freeze_gamma",
                "account": "acct_gamma",
                "action": "freeze",
                "value": "0",
                "effective_seq": str(8 + idx),
            },
            {
                "override_id": "ovr_adj_alpha",
                "account": "acct_alpha",
                "action": "adjustment",
                "value": str(15 + idx * 3),
                "effective_seq": "999",
            },
            {
                "override_id": "ovr_adj_delta",
                "account": "acct_delta",
                "action": "adjustment",
                "value": str(-(10 + idx * 2)),
                "effective_seq": "999",
            },
        ]

        transfers: list[dict[str, Any]] = []
        for seq in range(1, 16):
            src, dst = rng.sample(accounts, 2)
            # Ensure varied amounts including high amounts that trigger rejection and post-freeze events
            if seq in (4, 11):
                amount = 650 + idx * 20
            elif seq >= 8 + idx and seq in (9, 12, 14):
                src = "acct_gamma"
                dst = "acct_delta"
                amount = 40 + seq
            else:
                amount = rng.randint(25, 160)

            override_id: str | None = None
            if seq in (2, 7):
                override_id = "ovr_fee_low"
            elif seq in (5, 13):
                override_id = "ovr_fee_high"

            transfers.append(
                {
                    "seq": seq,
                    "src": src,
                    "dst": dst,
                    "amount": amount,
                    "override_id": override_id,
                }
            )

        # Solve forward in sequence order (file lines are deliberately shuffled).
        fee_overrides = {
            row["override_id"]: int(row["value"])
            for row in override_rows
            if row["action"] == "fee_bps"
        }
        freeze_seq = {
            row["account"]: int(row["effective_seq"])
            for row in override_rows
            if row["action"] == "freeze"
        }
        adjustments = [
            (row["account"], int(row["value"]))
            for row in override_rows
            if row["action"] == "adjustment"
        ]

        balances = dict(opening)
        rejected = 0
        total_fees = 0
        for tx in sorted(transfers, key=lambda item: item["seq"]):
            src = tx["src"]
            dst = tx["dst"]
            seq = tx["seq"]
            amount = tx["amount"]
            if src in freeze_seq and seq >= freeze_seq[src]:
                rejected += 1
                continue
            bps = fee_overrides.get(tx["override_id"], default_fee_bps) if tx["override_id"] else default_fee_bps
            fee = (amount * bps) // 10000
            if balances[src] < amount + fee:
                rejected += 1
                continue
            balances[src] -= amount + fee
            balances[dst] += amount
            total_fees += fee

        for acct, delta in adjustments:
            balances[acct] += delta

        answer = (
            ",".join(f"{acct}={balances[acct]}" for acct in sorted(balances))
            + f";rejected={rejected};total_fees={total_fees}"
        )

        shuffled_transfers = list(transfers)
        rng.shuffle(shuffled_transfers)
        transfers_jsonl = "\n".join(json.dumps(t, sort_keys=True) for t in shuffled_transfers) + "\n"

        csv_buf = io.StringIO()
        writer = csv.DictWriter(
            csv_buf,
            fieldnames=["override_id", "account", "action", "value", "effective_seq"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(override_rows)

        opening_doc = {
            "accounts": opening,
            "default_fee_bps": default_fee_bps,
        }
        files = {
            "ledger/opening_balances.json": json.dumps(opening_doc, indent=2, sort_keys=True) + "\n",
            "ledger/transfers.jsonl": transfers_jsonl,
            "ledger/overrides.csv": csv_buf.getvalue(),
        }
        prompt = (
            f"Workspace task {task_key} (cross_file_reconciliation): Read 'ledger/opening_balances.json', "
            "'ledger/transfers.jsonl', and 'ledger/overrides.csv'. Sort transfers ascending by 'seq'. "
            "Reject if src is frozen (seq >= effective_seq for action='freeze') or if balances[src] < amount + fee, "
            "where fee = (amount * bps) // 10000 using override_id's fee_bps or default_fee_bps. "
            "Accepted transfers debit amount+fee from src and credit amount to dst. "
            "After all transfers, apply every action='adjustment' value to its account once. "
            "Reply with only '<acct1>=<bal1>,<acct2>=<bal2>,...;rejected=<k>;total_fees=<f>' in sorted account order."
        )
        tasks.append(
            _build_task(
                task_key=task_key,
                family="cross_file_reconciliation",
                candidate_split=split,
                anchor=False,
                required_files=(
                    "ledger/opening_balances.json",
                    "ledger/transfers.jsonl",
                    "ledger/overrides.csv",
                ),
                files=files,
                prompt=prompt,
                answer=answer,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Family 3: log_forensics_aggregation
# ---------------------------------------------------------------------------


def _generate_log_forensics_tasks(rng: random.Random) -> list[HardToolTask]:
    tasks: list[HardToolTask] = []
    roles = ["frontdoor", "coder", "architect", "worker"]
    tenants = ["prod_a", "prod_b", "staging_qa", "canary_test"]
    statuses = ["ok", "timeout", "error", "rate_limited"]

    for idx in range(5):
        task_key = f"forensics-{idx}"
        split = "heldout" if idx == 4 else "calibration"

        win_start = 200000 + idx * 50000
        win_end = win_start + 350000
        excluded = ["staging_qa"] if idx % 2 == 0 else ["canary_test"]
        target_statuses = ["timeout", "error"] if idx < 3 else ["error", "rate_limited"]

        policy = {
            "window_start_ms": win_start,
            "window_end_ms": win_end,
            "excluded_tenants": excluded,
            "target_statuses": target_statuses,
            "dedup_key": "event_id",
            "dedup_rule": "keep_highest_ts_ms_tiebreak_last_shard_order",
        }

        shard_names = ["logs/shard_a.jsonl", "logs/shard_b.jsonl", "logs/shard_c.jsonl"]
        shards: dict[str, list[dict[str, Any]]] = {name: [] for name in shard_names}

        # Create 22 distinct event IDs plus 6 cross-shard duplicate updates (some moving in/out of window or tenant)
        all_events: list[tuple[str, dict[str, Any]]] = []
        for ev_num in range(22):
            eid = f"ev_{idx}_{ev_num:03d}"
            shard = shard_names[ev_num % 3]
            in_win_ts = rng.randint(win_start + 1000, win_end - 1000)
            # Guarantee at least 6 qualifying events
            if ev_num < 7:
                tenant = "prod_a" if ev_num % 2 == 0 else "prod_b"
                status = target_statuses[ev_num % len(target_statuses)]
                ts_ms = in_win_ts
            else:
                tenant = rng.choice(tenants)
                status = rng.choice(statuses)
                ts_ms = in_win_ts if rng.random() < 0.75 else rng.choice([win_start - 5000, win_end + 5000])

            rec = {
                "event_id": eid,
                "ts_ms": ts_ms,
                "tenant": tenant,
                "role": roles[(ev_num + idx) % len(roles)],
                "status": status,
                "latency_ms": rng.randint(120, 4800),
                "bytes_out": rng.randint(256, 8192),
            }
            all_events.append((shard, rec))

        # Inject 6 cross-shard duplicate events with strictly higher ts_ms on later shards
        for dup_i in range(6):
            eid = f"ev_{idx}_{dup_i + 3:03d}"
            target_shard = shard_names[(dup_i + 1) % 3]
            # Find original ts_ms
            orig_ts = next(r["ts_ms"] for _, r in all_events if r["event_id"] == eid)
            new_ts = orig_ts + 2500 if dup_i % 2 == 0 else win_end + 9000
            dup_rec = {
                "event_id": eid,
                "ts_ms": new_ts,
                "tenant": excluded[0] if dup_i == 5 else "prod_b",
                "role": roles[(dup_i + 2) % len(roles)],
                "status": target_statuses[dup_i % len(target_statuses)],
                "latency_ms": rng.randint(300, 6200),
                "bytes_out": rng.randint(512, 9500),
            }
            all_events.append((target_shard, dup_rec))

        for shard, rec in all_events:
            shards[shard].append(rec)

        # Solve: deduplicate across shards (shard_a -> shard_b -> shard_c) BEFORE filtering.
        latest: dict[str, tuple[int, int, dict[str, Any]]] = {}
        order_counter = 0
        for shard in shard_names:
            for rec in shards[shard]:
                order_counter += 1
                eid = rec["event_id"]
                ts_val = int(rec["ts_ms"])
                prev = latest.get(eid)
                if prev is None or (ts_val, order_counter) > (prev[0], prev[1]):
                    latest[eid] = (ts_val, order_counter, rec)

        matched = [
            rec
            for _, _, rec in latest.values()
            if win_start <= rec["ts_ms"] <= win_end
            and rec["tenant"] not in excluded
            and rec["status"] in target_statuses
        ]
        assert len(matched) >= 3, f"Expected >=3 matched events for {task_key}"

        by_role_bytes: Counter[str] = Counter()
        for rec in matched:
            by_role_bytes[rec["role"]] += int(rec["bytes_out"])
        top_role = min(by_role_bytes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        sum_lat = sum(int(r["latency_ms"]) for r in matched)
        sum_bytes = sum(int(r["bytes_out"]) for r in matched)
        answer = f"{len(matched)},{sum_lat},{sum_bytes},{top_role}"

        files: dict[str, str] = {
            "logs/filter_policy.json": json.dumps(policy, indent=2, sort_keys=True) + "\n",
        }
        for shard in shard_names:
            files[shard] = "\n".join(json.dumps(r, sort_keys=True) for r in shards[shard]) + "\n"

        prompt = (
            f"Workspace task {task_key} (log_forensics_aggregation): Read 'logs/filter_policy.json' and all "
            "three shards ('logs/shard_a.jsonl', 'logs/shard_b.jsonl', 'logs/shard_c.jsonl'). "
            "First deduplicate globally by event_id keeping the record with the highest ts_ms "
            "(tie-breaking by later shard order a -> b -> c). THEN filter to "
            "window_start_ms <= ts_ms <= window_end_ms, tenant not in excluded_tenants, and status in target_statuses. "
            "Reply with only '<count>,<sum_latency_ms>,<sum_bytes_out>,<top_role_by_bytes_out>' "
            "(tie-break top_role lexicographically)."
        )
        tasks.append(
            _build_task(
                task_key=task_key,
                family="log_forensics_aggregation",
                candidate_split=split,
                anchor=False,
                required_files=("logs/filter_policy.json", *shard_names),
                files=files,
                prompt=prompt,
                answer=answer,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Family 4: code_graph_invariant
# ---------------------------------------------------------------------------


def _generate_code_graph_tasks(rng: random.Random) -> list[HardToolTask]:
    tasks: list[HardToolTask] = []
    mod_names = ["entry", "router", "worker", "cache", "store", "legacy"]

    for idx in range(5):
        task_key = f"codegraph-{idx}"
        split = "heldout" if idx == 4 else "calibration"

        full_names = [f"pkg.{m}" for m in mod_names]
        layers = {
            "pkg.entry": 0,
            "pkg.router": 1,
            "pkg.worker": 2,
            "pkg.cache": 2,
            "pkg.store": 3,
            "pkg.legacy": 4,
        }
        weights = {f"pkg.{m}": rng.randint(10, 65) for m in mod_names}

        # Deterministic edges per task with layer violations + banned edge + unreachable legacy module
        edge_map: dict[str, list[str]] = {
            "pkg.entry": ["pkg.router", "pkg.cache"],
            "pkg.router": ["pkg.worker", "pkg.store"],
            "pkg.worker": ["pkg.store"] + (["pkg.entry"] if idx % 2 == 0 else ["pkg.cache"]),
            "pkg.cache": ["pkg.store"] + (["pkg.router"] if idx >= 2 else []),
            "pkg.store": ["pkg.router"] if idx in (1, 3, 4) else [],
            "pkg.legacy": ["pkg.entry", "pkg.store"],
        }
        banned_edges = [["pkg.entry", "pkg.cache"], ["pkg.worker", "pkg.store"]]
        if idx % 2 == 1:
            banned_edges.append(["pkg.router", "pkg.store"])

        registry = {
            "entrypoint": "pkg.entry",
            "modules": full_names,
            "layers": layers,
            "banned_edges": banned_edges,
        }

        files: dict[str, str] = {
            "repo/registry.json": json.dumps(registry, indent=2, sort_keys=True) + "\n",
            "repo/pkg/__init__.py": '"""Synthetic package for code graph invariant analysis."""\n',
        }

        for m in mod_names:
            full_m = f"pkg.{m}"
            imports = edge_map[full_m]
            lines = [f'"""Module {full_m}."""', ""]
            for j, target in enumerate(imports):
                target_short = target.split(".", 1)[1]
                if (idx + j) % 2 == 0:
                    lines.append(f"import pkg.{target_short}")
                else:
                    lines.append(f"from pkg import {target_short}")
            # Deliberate comment & string traps so naive regex fails
            lines.extend(
                [
                    "# import pkg.legacy  # commented decoy",
                    'DECOY_SPEC = "from pkg import legacy  # string literal decoy"',
                    "",
                    f"WEIGHT = {weights[full_m]}",
                    "",
                    "def describe() -> int:",
                    "    return WEIGHT",
                    "",
                ]
            )
            files[f"repo/pkg/{m}.py"] = "\n".join(lines)

        # Compute invariants directly from edge_map
        banned_set = {(u, v) for u, v in banned_edges}
        all_edges = [(u, v) for u, vs in edge_map.items() for v in set(vs)]
        violations = sum(1 for u, v in all_edges if layers[u] >= layers[v] or (u, v) in banned_set)

        dist: dict[str, int] = {"pkg.entry": 0}
        q: deque[str] = deque(["pkg.entry"])
        while q:
            cur = q.popleft()
            for nxt in edge_map[cur]:
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    q.append(nxt)

        reachable_weight = sum(weights[m] for m in dist)
        max_hops = max(dist.values())
        answer = f"{violations},{len(dist)},{reachable_weight},{max_hops}"

        req_files = ("repo/registry.json", *(f"repo/pkg/{m}.py" for m in mod_names))
        prompt = (
            f"Workspace task {task_key} (code_graph_invariant): Read 'repo/registry.json' and every module "
            "file under 'repo/pkg/*.py'. Parse real Python import edges (import pkg.X or from pkg import X; "
            "ignore comments and string literals) among modules listed in registry.modules. "
            "Count unique violating edges (u, v) where layers[u] >= layers[v] or [u, v] is in banned_edges. "
            "Also find all modules reachable from entrypoint via directed edges, sum their WEIGHT integers, "
            "and compute max shortest-path hop count from entrypoint among reachable modules. "
            "Reply with only '<violations>,<reachable_count>,<reachable_weight>,<max_hops>'."
        )
        tasks.append(
            _build_task(
                task_key=task_key,
                family="code_graph_invariant",
                candidate_split=split,
                anchor=False,
                required_files=req_files,
                files=files,
                prompt=prompt,
                answer=answer,
            )
        )
    return tasks


def generate_suite(seed: int = DEFAULT_SEED) -> list[HardToolTask]:
    """Generate the deterministic 20-task (4 families x 5 tasks) HIL-15b suite."""
    rng = random.Random(seed)
    tasks: list[HardToolTask] = []
    tasks.extend(_generate_lcg_hard_tasks(rng))
    tasks.extend(_generate_reconciliation_tasks(rng))
    tasks.extend(_generate_log_forensics_tasks(rng))
    tasks.extend(_generate_code_graph_tasks(rng))
    assert len(tasks) == 20
    assert len({t.task_key for t in tasks}) == 20
    return tasks


def suite_manifest(tasks: Sequence[HardToolTask], *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Build a deterministic SHA-256-pinned summary manifest of the 20-task suite."""
    family_counts = dict(Counter(t.family for t in tasks))
    split_counts = dict(Counter(t.candidate_split for t in tasks))
    task_rows = [
        {
            "task_key": t.task_key,
            "family": t.family,
            "candidate_split": t.candidate_split,
            "anchor": t.anchor,
            "min_required_reads": t.min_required_reads,
            "file_count": len(t.files),
            "manifest_sha256": t.manifest_sha256,
        }
        for t in tasks
    ]
    suite_digest = _sha256_text(_canonical_json(task_rows))
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "task_count": len(tasks),
        "families": family_counts,
        "splits": split_counts,
        "suite_manifest_sha256": suite_digest,
        "tasks": task_rows,
    }


# ---------------------------------------------------------------------------
# Workspace materialization & integrity verification
# ---------------------------------------------------------------------------


def _safe_rel_path(rel_path: str) -> PurePosixPath:
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or ".." in posix.parts or not rel_path:
        raise ValueError(f"Unsafe workspace relative path: {rel_path!r}")
    return posix


def materialize_task_workspace(
    task: HardToolTask | Mapping[str, Any],
    dest_dir: Path | str,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Materialize one task's isolated workspace files and verify SHA-256 pinning."""
    task_key = task.task_key if isinstance(task, HardToolTask) else str(task["task_key"])
    family = task.family if isinstance(task, HardToolTask) else str(task["family"])
    split = task.candidate_split if isinstance(task, HardToolTask) else str(task["candidate_split"])
    required_files = (
        list(task.required_files) if isinstance(task, HardToolTask) else list(task["required_files"])
    )
    files = task.files if isinstance(task, HardToolTask) else dict(task["files"])
    expected_hashes = (
        task.file_sha256s if isinstance(task, HardToolTask) else dict(task["file_sha256s"])
    )
    expected_manifest = (
        task.manifest_sha256 if isinstance(task, HardToolTask) else str(task["manifest_sha256"])
    )

    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    written_hashes: dict[str, str] = {}

    for rel, content in sorted(files.items()):
        posix = _safe_rel_path(rel)
        target = root / Path(*posix.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        digest = _sha256_bytes(target.read_bytes())
        if rel in expected_hashes and digest != expected_hashes[rel]:
            raise ValueError(
                f"SHA-256 mismatch on materialized {rel!r}: {digest} != {expected_hashes[rel]}"
            )
        written_hashes[rel] = digest

    computed_manifest = _sha256_text(
        _canonical_json(
            {
                "schema_version": SCHEMA_VERSION,
                "task_key": task_key,
                "family": family,
                "candidate_split": split,
                "required_files": required_files,
                "file_sha256s": written_hashes,
            }
        )
    )
    if computed_manifest != expected_manifest:
        raise ValueError(
            f"Workspace manifest_sha256 mismatch for {task_key}: {computed_manifest} != {expected_manifest}"
        )

    manifest_record = {
        "schema_version": SCHEMA_VERSION,
        "task_key": task_key,
        "family": family,
        "candidate_split": split,
        "required_files": required_files,
        "file_sha256s": written_hashes,
        "manifest_sha256": computed_manifest,
    }
    if write_manifest:
        (root / WORKSPACE_MANIFEST_NAME).write_text(
            json.dumps(manifest_record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return {
        "task_key": task_key,
        "workspace_dir": str(root),
        "file_count": len(written_hashes),
        "file_sha256s": written_hashes,
        "manifest_sha256": computed_manifest,
    }


def verify_workspace_integrity(
    task: HardToolTask | Mapping[str, Any],
    workspace_dir: Path | str,
) -> bool:
    """Verify every expected workspace file exists on disk with matching SHA-256."""
    expected_hashes = (
        task.file_sha256s if isinstance(task, HardToolTask) else dict(task["file_sha256s"])
    )
    root = Path(workspace_dir)
    for rel, expected_sha in expected_hashes.items():
        posix = _safe_rel_path(rel)
        target = root / Path(*posix.parts)
        if not target.is_file():
            return False
        if _sha256_bytes(target.read_bytes()) != expected_sha:
            return False
    return True


def materialize_suite(
    tasks: Sequence[HardToolTask],
    dest_root: Path | str,
) -> dict[str, Any]:
    """Materialize all 20 isolated task workspaces plus prompt/warrant indexes."""
    root = Path(dest_root)
    workspaces_dir = root / "workspaces"
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    task_records: list[dict[str, Any]] = []
    warrant_records: list[dict[str, Any]] = []

    for task in tasks:
        ws_dir = workspaces_dir / task.task_key
        mat = materialize_task_workspace(task, ws_dir)
        entries.append(mat)
        task_records.append(
            {
                "task_key": task.task_key,
                "family": task.family,
                "candidate_split": task.candidate_split,
                "anchor": task.anchor,
                "tool_required": task.tool_required,
                "min_required_reads": task.min_required_reads,
                "workspace_rel": f"workspaces/{task.task_key}",
                "required_files": list(task.required_files),
                "manifest_sha256": task.manifest_sha256,
                "prompt": task.prompt,
                "expect": task.expect,
            }
        )
        warrant_records.append(task.to_dict(include_files=False, include_answer=True))

    (root / "tasks.json").write_text(
        json.dumps(task_records, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "warrants.json").write_text(
        json.dumps(warrant_records, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = suite_manifest(tasks)
    (root / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "dest_root": str(root),
        "task_count": len(entries),
        "suite_manifest_sha256": manifest["suite_manifest_sha256"],
        "workspaces_materialized": len(entries),
    }


# ---------------------------------------------------------------------------
# Independent workspace-reading oracle solver & deterministic grader
# ---------------------------------------------------------------------------


def _lcg_affine_pow(x0: int, a: int, c: int, m: int, n: int) -> int:
    """Binary exponentiation of affine map x -> (a*x + c) mod m (independent of loop iter)."""
    ra, rb = 1, 0
    step_a, step_b = a % m, c % m
    k = n
    while k > 0:
        if k & 1:
            ra = (step_a * ra) % m
            rb = (step_a * rb + step_b) % m
        step_b = (step_a * step_b + step_b) % m
        step_a = (step_a * step_a) % m
        k >>= 1
    return (ra * x0 + rb) % m


def solve_task_from_workspace(family: str, workspace_dir: Path | str) -> str:
    """Solve a materialized task by reading ONLY its workspace files on disk."""
    root = Path(workspace_dir)

    if family == "lcg_hard_chain":
        idx_doc = json.loads((root / "index.json").read_text(encoding="utf-8"))
        s1 = json.loads((root / idx_doc["stage1_path"]).read_text(encoding="utf-8"))
        x_mid = _lcg_affine_pow(s1["x0"], s1["a"], s1["c"], s1["m"], s1["n"])
        chosen_path = idx_doc["candidate_stage2_paths"][x_mid % idx_doc["selector_mod"]]
        s2 = json.loads((root / chosen_path).read_text(encoding="utf-8"))
        salts = json.loads((root / idx_doc["salts_path"]).read_text(encoding="utf-8"))
        x_final = _lcg_affine_pow(x_mid, s2["a"], s2["c"], s2["m"], s2["n"])
        salt_val = salts[s2["salt_key"]]
        digest8 = hashlib.sha256(f"{x_final}:{salt_val}".encode("utf-8")).hexdigest()[:8]
        return f"{x_final}:{digest8}"

    if family == "cross_file_reconciliation":
        opening_doc = json.loads((root / "ledger/opening_balances.json").read_text(encoding="utf-8"))
        initial = dict(opening_doc["accounts"])
        default_bps = int(opening_doc["default_fee_bps"])

        fee_map: dict[str, int] = {}
        freeze_map: dict[str, int] = {}
        adj_map: defaultdict[str, int] = defaultdict(int)
        with (root / "ledger/overrides.csv").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                act = row["action"]
                if act == "fee_bps":
                    fee_map[row["override_id"]] = int(row["value"])
                elif act == "freeze":
                    freeze_map[row["account"]] = int(row["effective_seq"])
                elif act == "adjustment":
                    adj_map[row["account"]] += int(row["value"])

        raw_lines = (root / "ledger/transfers.jsonl").read_text(encoding="utf-8").splitlines()
        transfers = [json.loads(line) for line in raw_lines if line.strip()]
        transfers.sort(key=lambda r: int(r["seq"]))

        # Independent replay via accepted ledger list
        accepted: list[tuple[str, str, int, int]] = []
        rejected = 0

        def current_balance(acct: str) -> int:
            return (
                initial[acct]
                + sum(amt for _, dst, amt, _ in accepted if dst == acct)
                - sum(amt + fee for src, _, amt, fee in accepted if src == acct)
            )

        for tx in transfers:
            seq = int(tx["seq"])
            src = str(tx["src"])
            dst = str(tx["dst"])
            amount = int(tx["amount"])
            ovr = tx.get("override_id")
            if src in freeze_map and seq >= freeze_map[src]:
                rejected += 1
                continue
            bps = fee_map.get(ovr, default_bps) if ovr else default_bps
            fee = (amount * bps) // 10000
            if current_balance(src) < amount + fee:
                rejected += 1
                continue
            accepted.append((src, dst, amount, fee))

        final_balances = {
            acct: current_balance(acct) + adj_map[acct] for acct in sorted(initial)
        }
        total_fees = sum(fee for _, _, _, fee in accepted)
        bal_str = ",".join(f"{acct}={final_balances[acct]}" for acct in sorted(final_balances))
        return f"{bal_str};rejected={rejected};total_fees={total_fees}"

    if family == "log_forensics_aggregation":
        policy = json.loads((root / "logs/filter_policy.json").read_text(encoding="utf-8"))
        win_start = int(policy["window_start_ms"])
        win_end = int(policy["window_end_ms"])
        excluded = set(policy["excluded_tenants"])
        targets = set(policy["target_statuses"])

        records_by_id: dict[str, tuple[int, int, dict[str, Any]]] = {}
        seq_pos = 0
        for shard_rel in ("logs/shard_a.jsonl", "logs/shard_b.jsonl", "logs/shard_c.jsonl"):
            for line in (root / shard_rel).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                seq_pos += 1
                rec = json.loads(line)
                eid = str(rec["event_id"])
                ts_ms = int(rec["ts_ms"])
                candidate = (ts_ms, seq_pos, rec)
                if eid not in records_by_id or candidate[:2] > records_by_id[eid][:2]:
                    records_by_id[eid] = candidate

        role_bytes: defaultdict[str, int] = defaultdict(int)
        count = 0
        lat_total = 0
        bytes_total = 0
        for _, _, rec in records_by_id.values():
            ts_ms = int(rec["ts_ms"])
            if not (win_start <= ts_ms <= win_end):
                continue
            if rec["tenant"] in excluded or rec["status"] not in targets:
                continue
            count += 1
            lat_total += int(rec["latency_ms"])
            b_out = int(rec["bytes_out"])
            bytes_total += b_out
            role_bytes[str(rec["role"])] += b_out

        top_role = min(role_bytes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return f"{count},{lat_total},{bytes_total},{top_role}"

    if family == "code_graph_invariant":
        registry = json.loads((root / "repo/registry.json").read_text(encoding="utf-8"))
        modules = list(registry["modules"])
        mod_set = set(modules)
        layers = {k: int(v) for k, v in registry["layers"].items()}
        banned = {(u, v) for u, v in registry["banned_edges"]}
        entrypoint = str(registry["entrypoint"])

        adj: dict[str, set[str]] = {m: set() for m in modules}
        weights: dict[str, int] = {}

        for mod in modules:
            short = mod.split(".", 1)[1]
            src_text = (root / f"repo/pkg/{short}.py").read_text(encoding="utf-8")
            tree = ast.parse(src_text)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in mod_set:
                            adj[mod].add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "pkg":
                        for alias in node.names:
                            cand = f"pkg.{alias.name}"
                            if cand in mod_set:
                                adj[mod].add(cand)
                    elif node.module and node.module in mod_set:
                        adj[mod].add(node.module)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "WEIGHT":
                            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                                weights[mod] = node.value.value

        violations = 0
        for u, nbrs in adj.items():
            for v in nbrs:
                if layers[u] >= layers[v] or (u, v) in banned:
                    violations += 1

        dists: dict[str, int] = {entrypoint: 0}
        queue: deque[str] = deque([entrypoint])
        while queue:
            cur = queue.popleft()
            for nxt in sorted(adj[cur]):
                if nxt not in dists:
                    dists[nxt] = dists[cur] + 1
                    queue.append(nxt)

        reachable_weight = sum(weights[m] for m in dists)
        max_hops = max(dists.values())
        return f"{violations},{len(dists)},{reachable_weight},{max_hops}"

    raise ValueError(f"Unknown task family: {family!r}")


def grade_answer(task: HardToolTask | Mapping[str, Any], response: Any) -> bool:
    """Deterministic exact regex grader (zero LLM judge)."""
    if not isinstance(response, str):
        return False
    expect = task.expect if isinstance(task, HardToolTask) else str(task["expect"])
    return bool(re.search(expect, response))


def verify_oracle_against_materialized_suite(
    tasks: Sequence[HardToolTask],
    workspaces_parent: Path | str,
) -> dict[str, Any]:
    """Materialize all 20 tasks, verify SHA-256s, run oracle solver, and test negative rejects."""
    parent = Path(workspaces_parent)
    oracle_passed = 0
    negative_rejected = 0
    per_family: Counter[str] = Counter()

    for task in tasks:
        ws_dir = parent / task.task_key
        materialize_task_workspace(task, ws_dir)
        if not verify_workspace_integrity(task, ws_dir):
            raise AssertionError(f"Integrity verification failed for {task.task_key}")

        solved = solve_task_from_workspace(task.family, ws_dir)
        if not grade_answer(task, solved):
            raise AssertionError(
                f"Oracle mismatch for {task.task_key}: got {solved!r}, expected {task.answer!r}"
            )
        oracle_passed += 1
        per_family[task.family] += 1

        bad_candidates = (
            None,
            "",
            "   ",
            "wrong",
            f"answer: {solved}",
            f"{solved}x",
            f"x{solved}",
            solved[:-1] + ("0" if solved[-1] != "0" else "1"),
        )
        if all(not grade_answer(task, bad) for bad in bad_candidates):
            negative_rejected += 1
        else:
            raise AssertionError(f"Negative answer leaked pass on {task.task_key}")

    return {
        "total_tasks": len(tasks),
        "oracle_passed": oracle_passed,
        "negative_rejected": negative_rejected,
        "per_family_passed": dict(per_family),
    }


# ---------------------------------------------------------------------------
# Dependency AUC & Task-Resampled CI Evaluator (epyc-orchestrator parity)
# ---------------------------------------------------------------------------


def _depth(edges: list[tuple[str, str]]) -> int:
    """Longest writer-chain length over (writer_step, reader_step) edges."""
    best: dict[str, int] = {}
    for w, r in sorted(edges, key=lambda e: int(e[1].rsplit(":", 1)[1])):
        best[r] = max(best.get(r, 0), best.get(w, 0) + 1)
    return max(best.values(), default=0)


def edges_of(recs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract observed (last_writer_step_id, reader_step_id) dependency edges."""
    return [
        (rd["last_writer"], r["step_id"])
        for r in recs
        for rd in r.get("reads", [])
        if rd.get("last_writer")
    ]


def dep_features(edges: list[tuple[str, str]]) -> list[float]:
    """Compute [edge_count, longest_chain_depth, max_fan_in] matching dependency_features.py."""
    fan_in = Counter(r for _, r in edges)
    return [float(len(edges)), float(_depth(edges)), float(max(fan_in.values(), default=0))]


def counterfeit_edges(
    edges: list[tuple[str, str]],
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Degree-matched counterfeit control: shuffle writers across reader slots, keeping order-valid pairs."""
    writers = [w for w, _ in edges]
    readers = [r for _, r in edges]
    for _ in range(20):
        rng.shuffle(writers)
        pairs = list(zip(writers, readers))
        if all(int(w.rsplit(":", 1)[1]) < int(r.rsplit(":", 1)[1]) for w, r in pairs):
            return pairs
    return [
        (w, r)
        for w, r in zip(writers, readers)
        if int(w.rsplit(":", 1)[1]) < int(r.rsplit(":", 1)[1])
    ]


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def _oof(X: np.ndarray, y: np.ndarray, groups: list[str], k: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold logistic regression scores grouped by task_key."""
    del seed
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.zeros(len(y), dtype=float)
    n_splits = min(k, len(set(groups)))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(set(y[tr])) < 2:
            out[te] = float(y[tr].mean())
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X[tr], y[tr])
        out[te] = model.predict_proba(X[te])[:, 1]
    return out


def check_cohort_evaluability(
    y: np.ndarray,
    groups: list[str],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Check non-degenerate outcome variance before permitting AUC evaluation."""
    n_runs = int(len(y))
    n_tasks = len(set(groups))
    n_failed = int(y.sum()) if n_runs else 0
    n_passed = n_runs - n_failed
    pass_rate = round(n_passed / n_runs, 6) if n_runs else 0.0

    tasks_with_fail = len({g for g, yi in zip(groups, y) if int(yi) == 1})
    tasks_with_pass = len({g for g, yi in zip(groups, y) if int(yi) == 0})

    reasons: list[str] = []
    if n_runs == 0:
        reasons.append("no_runs")
    if n_tasks < MIN_EVALUABLE_TASKS:
        reasons.append(f"n_tasks_lt_{MIN_EVALUABLE_TASKS}")
    if len(set(y)) < 2:
        reasons.append("single_class_outcomes")
    if n_failed < MIN_FAILED_RUNS:
        reasons.append(f"n_failed_lt_{MIN_FAILED_RUNS}")
    if n_passed < MIN_PASSED_RUNS:
        reasons.append(f"n_passed_lt_{MIN_PASSED_RUNS}")
    if n_runs > 0 and (3 * n_runs > 10 * n_passed or 10 * n_passed > 7 * n_runs):
        reasons.append("pass_rate_outside_30_70_band")
    if tasks_with_fail < MIN_CLASS_TASKS:
        reasons.append(f"tasks_with_failures_lt_{MIN_CLASS_TASKS}")
    if tasks_with_pass < MIN_CLASS_TASKS:
        reasons.append(f"tasks_with_passes_lt_{MIN_CLASS_TASKS}")

    stats = {
        "n_runs": n_runs,
        "n_tasks": n_tasks,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "pass_rate": pass_rate,
        "tasks_with_failures": tasks_with_fail,
        "tasks_with_passes": tasks_with_pass,
        "pass_band_min": PASS_RATE_MIN,
        "pass_band_max": PASS_RATE_MAX,
    }
    return len(reasons) == 0, reasons, stats


def auc_table(
    runs: Mapping[str, list[dict[str, Any]]],
    labels: Mapping[str, tuple[str, bool]],
    *,
    seed: int = 0,
    B: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Compute dependency AUC table + task-resampled 95% CIs, refusing degenerate cohorts.

    ``labels`` maps ``run_id -> (task_key, passed)``. Modelled outcome ``y`` is
    ``1`` for failed and ``0`` for passed, matching ``dependency_features.auc_table``.
    """
    rng = random.Random(seed)
    ids = [r for r in runs if r in labels]
    y = np.array([0 if labels[r][1] else 1 for r in ids], dtype=int)
    groups = [labels[r][0] for r in ids]

    evaluable, reasons, stats = check_cohort_evaluability(y, groups)
    if not evaluable:
        return {
            "status": "INSUFFICIENT_OUTCOME_VARIANCE",
            "evaluability_passed": False,
            "refusal_reasons": reasons,
            **stats,
            "auc_out_of_fold": None,
            "deltas": None,
            "edge_definition": "observed (intervention-validated needs HIL-16 replay)",
        }

    tools = sorted({rec["tool"] for r in ids for rec in runs[r]})
    if not tools:
        return {
            "status": "INSUFFICIENT_OUTCOME_VARIANCE",
            "evaluability_passed": False,
            "refusal_reasons": ["no_tool_events"],
            **stats,
            "auc_out_of_fold": None,
            "deltas": None,
            "edge_definition": "observed (intervention-validated needs HIL-16 replay)",
        }

    size = np.array([[float(len(runs[r]))] for r in ids], dtype=float)
    comp = np.array(
        [
            [sum(1 for rec in runs[r] if rec["tool"] == t) / max(1, len(runs[r])) for t in tools]
            for r in ids
        ],
        dtype=float,
    )
    dep = np.array([dep_features(edges_of(runs[r])) for r in ids], dtype=float)
    fake = np.array([dep_features(counterfeit_edges(edges_of(runs[r]), rng)) for r in ids], dtype=float)

    sets = {
        "size": size,
        "size+composition": np.hstack([size, comp]),
        "size+composition+observed_dependency": np.hstack([size, comp, dep]),
        "size+composition+degree_matched_counterfeit": np.hstack([size, comp, fake]),
    }
    oof = {k: _oof(X, y, groups, seed=seed) for k, X in sets.items()}
    aucs = {k: round(_auc(y, v), 4) for k, v in oof.items()}

    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        by_task[grp].append(idx)
    tasks = list(by_task)

    deltas_spec = {
        "observed_dependency_minus_composition": (
            "size+composition+observed_dependency",
            "size+composition",
        ),
        "observed_dependency_minus_size": (
            "size+composition+observed_dependency",
            "size",
        ),
        "counterfeit_minus_composition": (
            "size+composition+degree_matched_counterfeit",
            "size+composition",
        ),
    }

    out_deltas: dict[str, Any] = {}
    for name, (a_key, b_key) in deltas_spec.items():
        vals: list[float] = []
        for _ in range(B):
            sampled_tasks = [rng.choice(tasks) for _ in tasks]
            idx = [i for grp in sampled_tasks for i in by_task[grp]]
            yy = y[idx]
            if len(set(yy)) < 2:
                continue
            vals.append(_auc(yy, oof[a_key][idx]) - _auc(yy, oof[b_key][idx]))
        vals.sort()
        ci95 = (
            [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]
            if len(vals) > 20
            else None
        )
        out_deltas[name] = {
            "delta_auc": round(aucs[a_key] - aucs[b_key], 4),
            "ci95_task_resampled": ci95,
            "bootstrap_valid_draws": len(vals),
        }

    return {
        "status": "EVALUABLE",
        "evaluability_passed": True,
        "refusal_reasons": [],
        **stats,
        "auc_out_of_fold": aucs,
        "deltas": out_deltas,
        "edge_definition": "observed (intervention-validated needs HIL-16 replay)",
    }


# ---------------------------------------------------------------------------
# Synthetic 40-run 50%-pass plumbing cohort & trace JSONL scorer
# ---------------------------------------------------------------------------


def build_synthetic_plumbing_cohort(
    tasks: Sequence[HardToolTask],
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[str, bool]]]:
    """Build a synthetic 40-run (20 tasks x 2 runs, 50% pass) tool_dependency cohort.

    Marked synthetic by callers; used strictly in ``--dry-run`` and unit tests to
    verify non-degenerate CI plumbing without claiming any live model behaviour.
    """
    rng = random.Random(seed ^ 0x51A7)
    runs: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, tuple[str, bool]] = {}

    for t_idx, task in enumerate(tasks):
        req = list(task.required_files)
        for attempt, passed in enumerate((True, False)):
            run_id = f"{task.task_key}-syn-{attempt}"
            recs: list[dict[str, Any]] = []
            ordinal = 0

            def add_rec(tool: str, reads: list[tuple[str, str | None]], writes: list[str]) -> str:
                nonlocal ordinal
                ordinal += 1
                step_id = f"{run_id}:{ordinal}"
                recs.append(
                    {
                        "grade": "observed",
                        "run_id": run_id,
                        "step_id": step_id,
                        "tool": tool,
                        "ok": True,
                        "reads": [{"resource": res, "last_writer": lw} for res, lw in reads],
                        "writes": list(writes),
                    }
                )
                return step_id

            # Keep run size and tool composition largely balanced across pass/fail while
            # varying observed read-after-write dependency chains and per-task difficulty so
            # every OOF AUC is < 1.0 and task-resampled CIs are strictly non-degenerate.
            scratch = f"file:workspace/{task.task_key}/scratch.json"
            notes = f"file:workspace/{task.task_key}/notes.txt"
            unused = f"file:workspace/{task.task_key}/unused.json"

            is_challenging_overlap = t_idx in (3, 9, 14, 18)
            linked_mode = passed if not is_challenging_overlap else (not passed)

            add_rec("peek", [(f"file:{req[0]}", None)], [])
            w1 = add_rec("file_write_safe", [], [scratch])
            if linked_mode:
                add_rec("peek", [(scratch, w1), (f"file:{req[1]}", None)], [])
                w2 = add_rec("file_write_safe", [(scratch, w1)], [notes])
                add_rec("grep", [(notes, w2), (f"file:{req[min(2, len(req) - 1)]}", None)], [])
                if t_idx % 2 == 0:
                    add_rec("peek", [(notes, w2)], [])
            else:
                add_rec("peek", [(f"file:{req[1]}", None)], [])
                add_rec("file_write_safe", [], [unused])
                add_rec("grep", [(f"file:{req[min(2, len(req) - 1)]}", None)], [])
                if t_idx % 2 == 1:
                    add_rec("peek", [(f"file:{req[0]}", None)], [])
                if t_idx % 5 == 0 and rng.random() < 0.7:
                    add_rec("grep", [(scratch, w1)], [])

            runs[run_id] = recs
            labels[run_id] = (task.task_key, passed)

    return runs, labels


def score_traces_jsonl(
    jsonl_path: Path | str,
    *,
    tasks: Sequence[HardToolTask] | None = None,
    seed: int = 0,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Load tool_dependency traces + answers/outcomes from JSONL and run dependency AUC."""
    suite = list(tasks) if tasks is not None else generate_suite()
    by_key = {t.task_key: t for t in suite}

    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, tuple[str, bool]] = {}
    graded_from_answer = 0
    graded_from_label = 0
    skipped_unknown_task = 0

    for line_no, raw_line in enumerate(Path(jsonl_path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if "detail_json" in obj and isinstance(obj["detail_json"], str):
            obj = json.loads(obj["detail_json"])

        # Form A: nested run summary record
        if "run_id" in obj and (
            "events" in obj or "tool_dependency_events" in obj or "records" in obj
        ):
            run_id = str(obj["run_id"])
            task_key = str(obj["task_key"])
            if task_key not in by_key:
                skipped_unknown_task += 1
                continue
            ev_list = (
                obj.get("tool_dependency_events")
                or obj.get("events")
                or obj.get("records")
                or []
            )
            for ev in ev_list:
                runs[run_id].append(ev)
            if "answer" in obj:
                passed = grade_answer(by_key[task_key], obj["answer"])
                graded_from_answer += 1
            elif "passed" in obj:
                passed = bool(obj["passed"])
                graded_from_label += 1
            else:
                raise ValueError(f"Line {line_no}: run {run_id!r} missing 'answer' and 'passed'")
            labels[run_id] = (task_key, passed)
            continue

        # Form B: flat tool_dependency event line
        if obj.get("category") == "tool_dependency" or (
            "run_id" in obj and "step_id" in obj and "reads" in obj and "writes" in obj
        ):
            runs[str(obj["run_id"])].append(obj)
            continue

        # Form C: flat run outcome line
        if "run_id" in obj and "task_key" in obj and ("answer" in obj or "passed" in obj):
            run_id = str(obj["run_id"])
            task_key = str(obj["task_key"])
            if task_key not in by_key:
                skipped_unknown_task += 1
                continue
            if "answer" in obj:
                passed = grade_answer(by_key[task_key], obj["answer"])
                graded_from_answer += 1
            else:
                passed = bool(obj["passed"])
                graded_from_label += 1
            labels[run_id] = (task_key, passed)
            continue

        raise ValueError(f"Unrecognized trace JSONL record at line {line_no}")

    # Only retain runs that have labels and at least one tool_dependency event (matching dependency_features)
    joined_runs = {r: evs for r, evs in runs.items() if r in labels and evs}
    joined_labels = {r: labels[r] for r in joined_runs}
    table = auc_table(joined_runs, joined_labels, seed=seed, B=bootstrap_b)
    return {
        "schema_version": SCHEMA_VERSION,
        "traces_path": str(jsonl_path),
        "joined_runs": len(joined_runs),
        "graded_from_answer": graded_from_answer,
        "graded_from_label": graded_from_label,
        "skipped_unknown_task": skipped_unknown_task,
        "auc_report": table,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def run_dry_run(*, seed: int = DEFAULT_SEED, bootstrap_b: int = DEFAULT_BOOTSTRAP_SAMPLES) -> dict[str, Any]:
    """Execute end-to-end offline verification: 20/20 oracle pass + synthetic 40-run AUC CI."""
    tasks = generate_suite(seed=seed)
    manifest = suite_manifest(tasks, seed=seed)

    with tempfile.TemporaryDirectory(prefix="hil15b_dryrun_") as tmpdir:
        oracle_summary = verify_oracle_against_materialized_suite(tasks, tmpdir)

    syn_runs, syn_labels = build_synthetic_plumbing_cohort(tasks, seed=seed)
    syn_auc = auc_table(syn_runs, syn_labels, seed=seed, B=bootstrap_b)
    if syn_auc["status"] != "EVALUABLE":
        raise AssertionError(f"Expected EVALUABLE synthetic cohort, got {syn_auc}")

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "workspace_verification": "ephemeral_verified_and_cleaned",
        "suite_manifest": manifest,
        "oracle_verification": oracle_summary,
        "synthetic_dependency_auc": {
            "is_synthetic": True,
            "cohort_source": "synthetic_40run_50pct_plumbing_check",
            **syn_auc,
        },
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HIL-15b 30-70% pass-band tool-requiring task suite & dependency AUC runner.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Materialize 20 tasks ephemerally, verify 20/20 oracle pass, and run synthetic 40-run AUC table.",
    )
    mode.add_argument(
        "--materialize-dir",
        type=Path,
        help="Materialize all 20 isolated task workspaces and manifests into this directory.",
    )
    mode.add_argument(
        "--score-traces",
        type=Path,
        help="Score trace JSONL file and evaluate dependency AUC with 30-70%% pass-band guard.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Generator/evaluator RNG seed.")
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help="Task-resampled bootstrap iterations for 95%% CIs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to also write the JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        report = run_dry_run(seed=args.seed, bootstrap_b=args.bootstrap_samples)
    elif args.materialize_dir is not None:
        tasks = generate_suite(seed=args.seed)
        report = {
            "schema_version": SCHEMA_VERSION,
            "mode": "materialize_dir",
            **materialize_suite(tasks, args.materialize_dir),
        }
    else:
        tasks = generate_suite(seed=args.seed)
        report = {
            "schema_version": SCHEMA_VERSION,
            "mode": "score_traces",
            **score_traces_jsonl(
                args.score_traces,
                tasks=tasks,
                seed=args.seed,
                bootstrap_b=args.bootstrap_samples,
            ),
        }

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
