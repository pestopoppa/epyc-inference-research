"""Unit and CLI tests for HIL-18 / HIL-18b Spectrum Attribution & Role-Ablation Shapley Credit."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import hil18_spectrum_shapley_attribution as mod  # noqa: E402

_LONG_DIGIT_TOKEN_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)
_STANDALONE_TMP_RE = re.compile(r"(?<![A-Za-z0-9_])/tmp/")


def _assert_json_hygiene(raw_text: str, *, allow_tmp_path: bool = False) -> Any:
    parsed = json.loads(raw_text)
    if not allow_tmp_path:
        assert not _STANDALONE_TMP_RE.search(raw_text), f"Found /tmp/ in JSON: {raw_text}"
    assert not _LONG_DIGIT_TOKEN_RE.search(raw_text), f"Found 12-19 digit token in JSON: {raw_text}"
    assert not _BELIEF_TAG_RE.search(raw_text), f"Found belief tag in JSON: {raw_text}"

    def _walk_floats(obj: Any) -> None:
        if isinstance(obj, float):
            text = f"{obj:.10f}".rstrip("0").rstrip(".")
            if "." in text:
                assert len(text.split(".")[1]) <= 6, f"Float exceeds 6 decimals: {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_floats(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_floats(v)

    _walk_floats(parsed)
    return parsed


# ---------------------------------------------------------------------------
# 1. Exact SBFL Formulas (Ochiai, Tarantula, DStar)
# ---------------------------------------------------------------------------


def test_sbfl_exact_formulas_and_edge_cases() -> None:
    # ef=4, nf=2, ep=1, np=5 -> total_fail=6, total_pass=6
    assert mod.ochiai_score(4, 2, 1) == pytest.approx(4.0 / math.sqrt(6.0 * 5.0), rel=1e-12)
    fail_ratio = 4.0 / 6.0
    pass_ratio = 1.0 / 6.0
    assert mod.tarantula_score(4, 2, 1, 5) == pytest.approx(fail_ratio / (fail_ratio + pass_ratio), rel=1e-12)
    assert mod.dstar_score(4, 2, 1) == pytest.approx(16.0 / 3.0, rel=1e-12)

    # Zero ef -> all zero
    assert mod.ochiai_score(0, 5, 3) == 0.0
    assert mod.tarantula_score(0, 5, 3, 2) == 0.0
    assert mod.dstar_score(0, 5, 3) == 0.0

    # Perfect fault predictor (ef=5, nf=0, ep=0, np=4): finite DStar strictly > (5^2 / 1)
    assert mod.ochiai_score(5, 0, 0) == pytest.approx(1.0)
    assert mod.tarantula_score(5, 0, 0, 4) == pytest.approx(1.0)
    perfect_dstar = mod.dstar_score(5, 0, 0)
    assert math.isfinite(perfect_dstar)
    assert perfect_dstar > mod.dstar_score(5, 1, 0)

    # Vectorized parity check against scalar functions
    ef = np.array([[4, 0, 5]])
    nf = np.array([[2, 5, 0]])
    ep = np.array([[1, 3, 0]])
    np_arr = np.array([[5, 2, 4]])
    v_och, v_tar, v_dst = mod._vectorized_sbfl_scores(ef, nf, ep, np_arr)
    for col in range(3):
        assert v_och[0, col] == pytest.approx(mod.ochiai_score(int(ef[0, col]), int(nf[0, col]), int(ep[0, col])))
        assert v_tar[0, col] == pytest.approx(
            mod.tarantula_score(int(ef[0, col]), int(nf[0, col]), int(ep[0, col]), int(np_arr[0, col]))
        )
        assert v_dst[0, col] == pytest.approx(mod.dstar_score(int(ef[0, col]), int(nf[0, col]), int(ep[0, col])))


# ---------------------------------------------------------------------------
# 2. Across-run Spectrum Ranking, Deterministic Tie-Breaking & Bootstrap CIs
# ---------------------------------------------------------------------------


def test_compute_spectrum_ranking_groups_tie_breaks_and_bootstrap_ci() -> None:
    traces = [
        {
            "run_id": "f1",
            "task_key": "t1",
            "outcome": "fail",
            "steps": [
                {"role": "coder_escalation", "step_type": "tool_call"},
                {"role": "frontdoor", "step_type": "compaction"},
                {"role": "frontdoor", "step_type": "reasoning"},
            ],
        },
        {
            "run_id": "f2",
            "task_key": "t1",
            "outcome": "fail",
            "steps": [
                {"role": "coder_escalation", "step_type": "tool_call"},
                {"role": "architect_critic", "step_type": "verification"},
                {"role": "frontdoor", "step_type": "reasoning"},
            ],
        },
        {
            "run_id": "f3",
            "task_key": "t2",
            "passed": False,
            "steps": [
                {"role": "coder_escalation", "step_type": "tool_call"},
                {"role": "frontdoor", "step_type": "delegation"},
            ],
        },
        {
            "run_id": "p1",
            "task_key": "t1",
            "outcome": "pass",
            "steps": [
                {"role": "frontdoor", "step_type": "reasoning"},
                {"role": "worker_general", "kind": "final"},  # maps to synthesis
            ],
        },
        {
            "run_id": "p2",
            "task_key": "t2",
            "outcome": "pass",
            "steps": [
                {"role": "frontdoor", "step_type": "reasoning"},
                {"role": "architect_critic", "step_type": "verification"},
            ],
        },
        {
            "run_id": "u1",
            "task_key": "t2",
            "outcome": "unknown",
            "steps": [
                {"role": "worker_general", "step_type": "compaction"},
            ],
        },
    ]

    res = mod.compute_spectrum_ranking(traces, metric="ochiai", n_bootstrap=200, seed=77)
    res_rev = mod.compute_spectrum_ranking(list(reversed(traces)), metric="ochiai", n_bootstrap=200, seed=77)

    assert res["status"] == mod.STATUS_OK
    assert res["n_runs"] == 5
    assert res["n_fail"] == 3
    assert res["n_pass"] == 2
    assert res["n_excluded_unknown"] == 1
    assert res["n_tasks"] == 2

    top = res["rankings"][0]
    assert (top["role"], top["step_type"]) == ("coder_escalation", "tool_call")
    assert top["ef"] == 3 and top["nf"] == 0 and top["ep"] == 0 and top["np"] == 2
    assert top["ochiai"] == pytest.approx(1.0)
    assert top["tarantula"] == pytest.approx(1.0)
    assert top["dstar_zero_denom"] is True

    # Deterministic tie-breaking: identical scores regardless of trace ordering
    assert [(r["role"], r["step_type"]) for r in res["rankings"]] == [
        (r["role"], r["step_type"]) for r in res_rev["rankings"]
    ]
    # Note: worker_general/synthesis only appeared in pass run p1
    synth = next(r for r in res["rankings"] if r["step_type"] == "synthesis")
    assert synth["role"] == "worker_general"
    assert synth["ochiai"] == 0.0 and synth["tarantula"] == 0.0 and synth["dstar"] == 0.0

    # Check CI invariants on mixed element (frontdoor, reasoning): ef=2, nf=1, ep=2, np=0
    fr = next(r for r in res["rankings"] if (r["role"], r["step_type"]) == ("frontdoor", "reasoning"))
    assert 0.0 <= fr["ochiai_ci95"][0] <= fr["ochiai"] <= fr["ochiai_ci95"][1] <= 1.0
    assert 0.0 <= fr["tarantula_ci95"][0] <= fr["tarantula_ci95"][1] <= 1.0
    assert 0.0 <= fr["dstar_ci95"][0] <= fr["dstar_ci95"][1]

    # Deterministic tie-breaking when two elements have identical counts
    tied_traces = [
        {"run_id": "f1", "outcome": "fail", "steps": [{"role": "b_role", "step_type": "reasoning"}, {"role": "a_role", "step_type": "tool_call"}]},
        {"run_id": "p1", "outcome": "pass", "steps": [{"role": "worker_general", "step_type": "synthesis"}]},
    ]
    tied_res = mod.compute_spectrum_ranking(tied_traces, n_bootstrap=0)
    tied_pairs = [(r["role"], r["step_type"]) for r in tied_res["rankings"][:2]]
    assert tied_pairs == [("a_role", "tool_call"), ("b_role", "reasoning")]


# ---------------------------------------------------------------------------
# 3. Exact Shapley Values & Axioms (Efficiency, Symmetry, Null-Player)
# ---------------------------------------------------------------------------


def test_exact_shapley_analytical_efficiency_symmetry_and_null_player() -> None:
    # 4-role game:
    # - A and B are symmetric complementary roles: v(S) includes +0.2 each + 0.3 synergy if both A and B present
    # - C adds flat +0.15
    # - D is an exact NULL PLAYER for pass_rate (+0.0 in every coalition) and zero token cost
    roles = ["role_a", "role_b", "role_c", "role_d_null"]

    def game(subset: frozenset[str]) -> dict[str, float]:
        pass_rate = 0.10
        tokens = 100.0
        if "role_a" in subset:
            pass_rate += 0.20
            tokens += 400.0
        if "role_b" in subset:
            pass_rate += 0.20
            tokens += 400.0
        if "role_a" in subset and "role_b" in subset:
            pass_rate += 0.30
            tokens -= 50.0  # synergy saves 50 tokens
        if "role_c" in subset:
            pass_rate += 0.15
            tokens += 250.0
        # role_d_null adds 0 pass_rate and 0 tokens everywhere
        return {"pass_rate": pass_rate, "tokens": tokens}

    coalitions = {
        ",".join(sorted(combo)): game(frozenset(combo))
        for k in range(len(roles) + 1)
        for combo in itertools.combinations(roles, k)
    }

    res = mod.compute_role_shapley_credit(roles, coalitions, mode="exact")
    assert res["status"] == mod.STATUS_OK
    assert res["mode"] == "exact"

    by_role = res["by_role"]
    # Analytical Shapley values:
    # phi_a = phi_b = 0.20 + 0.5 * 0.30 = 0.35
    # phi_c = 0.15
    # phi_d = 0.0
    assert by_role["role_a"]["phi_pass"] == pytest.approx(0.35, abs=1e-12)
    assert by_role["role_b"]["phi_pass"] == pytest.approx(0.35, abs=1e-12)
    assert by_role["role_c"]["phi_pass"] == pytest.approx(0.15, abs=1e-12)
    assert by_role["role_d_null"]["phi_pass"] == pytest.approx(0.0, abs=1e-12)

    # Token Shapley values:
    # phi_tok_a = phi_tok_b = 400 - 0.5 * 50 = 375
    # phi_tok_c = 250, phi_tok_d = 0
    assert by_role["role_a"]["phi_tokens"] == pytest.approx(375.0, abs=1e-12)
    assert by_role["role_b"]["phi_tokens"] == pytest.approx(375.0, abs=1e-12)
    assert by_role["role_c"]["phi_tokens"] == pytest.approx(250.0, abs=1e-12)
    assert by_role["role_d_null"]["phi_tokens"] == pytest.approx(0.0, abs=1e-12)

    # Cost-adjusted efficiency: phi_pass / max(1, phi_tok)
    assert by_role["role_a"]["cost_adjusted_efficiency"] == pytest.approx(0.35 / 375.0, abs=1e-12)
    assert by_role["role_d_null"]["cost_adjusted_efficiency"] == pytest.approx(0.0, abs=1e-12)

    ax = res["axioms"]
    assert ax["efficiency_pass_ok"] is True
    assert ax["efficiency_pass_error"] <= 1e-9
    assert ax["efficiency_tokens_ok"] is True
    assert ax["efficiency_tokens_error"] <= 1e-9
    assert ax["symmetry_pass_ok"] is True
    assert ["role_a", "role_b"] in ax["symmetric_pairs_pass"]
    assert ax["null_player_pass_ok"] is True
    assert ax["null_players_pass"] == ["role_d_null"]
    assert ax["symmetry_tokens_ok"] is True
    assert ax["null_player_tokens_ok"] is True


def test_cost_adjusted_efficiency_clamps_nonpositive_phi_tokens_to_one() -> None:
    roles = ["pruner"]
    coalitions = [
        {"roles": [], "pass_rate": 0.20, "tokens": 500.0},
        {"roles": ["pruner"], "pass_rate": 0.45, "tokens": 300.0},
    ]
    res = mod.compute_role_shapley_credit(roles, coalitions, mode="exact")
    row = res["by_role"]["pruner"]
    assert row["phi_pass"] == pytest.approx(0.25)
    assert row["phi_tokens"] == pytest.approx(-200.0)
    # max(1.0, -200.0) == 1.0
    assert row["cost_adjusted_efficiency"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 4. Fail-Closed Refusal on Incomplete Coalition Table
# ---------------------------------------------------------------------------


def test_incomplete_coalition_table_fails_closed() -> None:
    roles = ["frontdoor", "coder_escalation", "architect_critic"]
    # Omit ("frontdoor", "architect_critic") -> 7 of 8 coalitions present
    coalitions = [
        {"roles": [], "pass_rate": 0.05, "tokens": 100},
        {"roles": ["frontdoor"], "pass_rate": 0.25, "tokens": 500},
        {"roles": ["coder_escalation"], "pass_rate": 0.30, "tokens": 600},
        {"roles": ["architect_critic"], "pass_rate": 0.15, "tokens": 450},
        {"roles": ["frontdoor", "coder_escalation"], "pass_rate": 0.55, "tokens": 1100},
        {"roles": ["coder_escalation", "architect_critic"], "pass_rate": 0.45, "tokens": 1000},
        {"roles": ["frontdoor", "coder_escalation", "architect_critic"], "pass_rate": 0.70, "tokens": 1500},
    ]

    refusal = mod.compute_role_shapley_credit(roles, coalitions, mode="exact")
    assert refusal["status"] == mod.STATUS_INCOMPLETE_COALITION_TABLE
    assert refusal["expected_coalitions"] == 8
    assert refusal["observed_coalitions"] == 7
    assert refusal["missing_count"] == 1
    assert refusal["missing_coalitions"] == [["architect_critic", "frontdoor"]]
    assert refusal["roles"] == []
    assert refusal["axioms"] is None

    # Null pass_rate also triggers fail-closed refusal
    coalitions_with_null = list(coalitions) + [
        {"roles": ["frontdoor", "architect_critic"], "pass_rate": None, "tokens": 900}
    ]
    refusal_null = mod.compute_role_shapley_credit(roles, coalitions_with_null, mode="exact")
    assert refusal_null["status"] == mod.STATUS_INCOMPLETE_COALITION_TABLE

    with pytest.raises(mod.IncompleteCoalitionTableError, match="INCOMPLETE_COALITION_TABLE"):
        mod.compute_role_shapley_credit(roles, coalitions, mode="exact", raise_on_incomplete=True)


# ---------------------------------------------------------------------------
# 5. Seeded Monte-Carlo Shapley Convergence & |R| > 8 Auto Dispatch
# ---------------------------------------------------------------------------


def test_monte_carlo_shapley_convergence_and_nine_role_auto_mode() -> None:
    # Compare Monte-Carlo against Exact on a 6-role non-linear coalition game
    roles_6 = ["r0", "r1", "r2", "r3", "r4", "r5_null"]
    weights = {"r0": 0.12, "r1": 0.24, "r2": 0.08, "r3": 0.16, "r4": 0.05, "r5_null": 0.0}

    def game_6(sub: frozenset[str]) -> dict[str, float]:
        v = 0.04 + sum(weights[r] for r in sub)
        if "r0" in sub and "r1" in sub:
            v += 0.14
        if "r1" in sub and "r3" in sub and "r4" in sub:
            v += 0.09
        t = 150.0 + 300.0 * len([r for r in sub if r != "r5_null"])
        return {"pass_rate": v, "tokens": t}

    table_6 = {
        frozenset(c): game_6(frozenset(c))
        for k in range(len(roles_6) + 1)
        for c in itertools.combinations(roles_6, k)
    }

    exact = mod.compute_role_shapley_credit(roles_6, table_6, mode="exact")
    mc_a = mod.compute_role_shapley_credit(roles_6, table_6, mode="monte_carlo", mc_samples=4000, seed=1234)
    mc_b = mod.compute_role_shapley_credit(roles_6, table_6, mode="monte_carlo", mc_samples=4000, seed=1234)

    assert mc_a["mode"] == "monte_carlo"
    assert mc_a["axioms"]["efficiency_pass_ok"] is True
    assert mc_a["axioms"]["efficiency_pass_error"] <= 1e-9
    assert mc_a["by_role"]["r5_null"]["phi_pass"] == pytest.approx(0.0, abs=1e-12)

    for r in roles_6:
        assert mc_a["by_role"][r]["phi_pass"] == pytest.approx(mc_b["by_role"][r]["phi_pass"], abs=1e-12)
        assert mc_a["by_role"][r]["phi_pass"] == pytest.approx(exact["by_role"][r]["phi_pass"], abs=0.015)

    # |R| = 9 > 8 auto-selects monte_carlo and satisfies exact efficiency + null player
    roles_9 = [f"role_{i}" for i in range(8)] + ["role_null"]

    def game_9(sub: frozenset[str]) -> tuple[float, float]:
        active = sorted(r for r in sub if r != "role_null")
        v = 0.05 + 0.04 * len(active) + (0.12 if ("role_0" in sub and "role_1" in sub) else 0.0)
        c = 100.0 + 200.0 * len(active)
        return (v, c)

    auto_9 = mod.compute_role_shapley_credit(roles_9, coalition_fn=game_9, mode="auto", mc_samples=1500, seed=99)
    assert auto_9["status"] == mod.STATUS_OK
    assert auto_9["mode"] == "monte_carlo"
    assert auto_9["axioms"]["efficiency_pass_ok"] is True
    assert auto_9["axioms"]["efficiency_tokens_ok"] is True
    assert auto_9["by_role"]["role_null"]["phi_pass"] == pytest.approx(0.0, abs=1e-12)
    assert auto_9["by_role"]["role_null"]["phi_tokens"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. CLI & Report Hygiene Tests
# ---------------------------------------------------------------------------


def test_cli_dry_run_emits_hygienic_json_and_markdown(tmp_path: Path) -> None:
    out_json = tmp_path / "hil18_dry_run.json"
    out_md = tmp_path / "hil18_dry_run.md"

    env = dict(os.environ, PYTHONPATH=str(WORKTREE_ROOT))
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKTREE_ROOT / "scripts/benchmark/hil18_spectrum_shapley_attribution.py"),
            "--dry-run",
            "--bootstrap-samples",
            "120",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )

    payload = _assert_json_hygiene(proc.stdout)
    assert payload["schema_version"] == mod.SCHEMA_VERSION
    assert payload["mode"] == "dry_run"
    assert payload["spectrum"]["status"] == mod.STATUS_OK
    assert payload["spectrum"]["n_runs"] == 48
    assert set(payload["spectrum"]["observed_step_types"]) == set(mod.CANONICAL_STEP_TYPES)
    assert set(payload["spectrum"]["observed_roles"]) == set(mod.CANONICAL_ROLES)
    assert payload["shapley"]["status"] == mod.STATUS_OK
    assert payload["shapley"]["axioms"]["efficiency_pass_ok"] is True

    file_payload = _assert_json_hygiene(out_json.read_text(encoding="utf-8"))
    assert file_payload == payload

    md_text = out_md.read_text(encoding="utf-8")
    assert "# HIL-18 Spectrum Across-Run Attribution" in md_text
    assert "## Across-Run Spectrum Fault Localization" in md_text
    assert "## Role-Ablation Shapley Credit" in md_text
    assert "coder_escalation" in md_text


def test_cli_traces_jsonl_and_coalitions_json_plus_incomplete_refusal(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    coalitions_path = tmp_path / "coalitions.json"
    incomplete_path = tmp_path / "incomplete_coalitions.json"

    traces_rows = [
        {"run_id": "r1", "task_key": "t1", "outcome": "fail", "steps": [{"role": "coder_escalation", "step_type": "tool_call"}]},
        {"run_id": "r2", "task_key": "t1", "outcome": "fail", "steps": [{"role": "coder_escalation", "step_type": "tool_call"}]},
        {"run_id": "r3", "task_key": "t1", "outcome": "pass", "steps": [{"role": "frontdoor", "step_type": "synthesis"}]},
    ]
    traces_path.write_text("\n".join(json.dumps(r) for r in traces_rows) + "\n", encoding="utf-8")

    coalitions_doc = {
        "roles": ["frontdoor", "coder_escalation"],
        "coalitions": {
            "": {"pass_rate": 0.1, "tokens": 200},
            "frontdoor": {"pass_rate": 0.4, "tokens": 700},
            "coder_escalation": {"pass_rate": 0.5, "tokens": 900},
            "coder_escalation,frontdoor": {"pass_rate": 0.85, "tokens": 1500},
        },
    }
    coalitions_path.write_text(json.dumps(coalitions_doc), encoding="utf-8")

    env = dict(os.environ, PYTHONPATH=str(WORKTREE_ROOT))
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKTREE_ROOT / "scripts/benchmark/hil18_spectrum_shapley_attribution.py"),
            "--traces-jsonl",
            str(traces_path),
            "--coalitions-json",
            str(coalitions_path),
            "--bootstrap-samples",
            "50",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    res = _assert_json_hygiene(proc.stdout, allow_tmp_path=True)
    assert res["spectrum"]["rankings"][0]["role"] == "coder_escalation"
    assert res["shapley"]["axioms"]["efficiency_pass_ok"] is True

    # Incomplete coalitions JSON fails closed with exit code 2
    incomplete_doc = {
        "roles": ["frontdoor", "coder_escalation"],
        "coalitions": {
            "": {"pass_rate": 0.1, "tokens": 200},
            "frontdoor": {"pass_rate": 0.4, "tokens": 700},
            "coder_escalation,frontdoor": {"pass_rate": 0.85, "tokens": 1500},
        },
    }
    incomplete_path.write_text(json.dumps(incomplete_doc), encoding="utf-8")
    proc_fail = subprocess.run(
        [
            sys.executable,
            str(WORKTREE_ROOT / "scripts/benchmark/hil18_spectrum_shapley_attribution.py"),
            "--coalitions-json",
            str(incomplete_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_fail.returncode == 2
    refusal = _assert_json_hygiene(proc_fail.stdout, allow_tmp_path=True)
    assert refusal["shapley"]["status"] == mod.STATUS_INCOMPLETE_COALITION_TABLE
    assert refusal["shapley"]["missing_coalitions"] == [["coder_escalation"]]
