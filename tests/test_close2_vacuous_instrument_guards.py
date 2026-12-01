"""Unit and mutation tests for CLOSE-2 vacuous-instrument structural guards.

Tests all three guards from `scripts/utils/vacuous_instrument_guards.py` plus the
wiring into `scripts/utils/foreign_load.py` and `scripts/kernel_rnd/fold_gate/fold_gate.py`:
  (a) Contention screen either samples DRAM bandwidth or is labeled CPU-occupancy-only
      (cannot emit generic UNCONTENDED/PASS from CPU-only sampling).
  (b) Process death check reads /proc/<pid> existence (handling zombie/gone cleanly),
      never ps -p.
  (c) Every FOLD/gate parser asserts ok_count > 0 (<2 usable arms -> AA_GATE=INVALID;
      empty permutation side -> PERM=INVALID) and routes all stats through a single
      screened() helper refusing any arm rejected by its own screen.

Mutation tests explicitly swap each guard for its historical vacuous defect form and
verify that the contract assertions fail (killing every mutant).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.kernel_rnd.fold_gate import fold_gate  # noqa: E402
from scripts.utils import foreign_load as fl  # noqa: E402
from scripts.utils import vacuous_instrument_guards as vig  # noqa: E402


# ---------------------------------------------------------------------------
# Guard (a): Contention screen DRAM BW vs CPU-occupancy-only
# ---------------------------------------------------------------------------


def test_guard_a_cpu_only_screen_cannot_emit_generic_uncontended_pass() -> None:
    res = vig.evaluate_contention_screen([0.0, 0.5, 1.2], dram_bandwidth_sampled=False)
    assert res.screen_scope == vig.CPU_ONLY_SCREEN_LABEL
    assert res.verdict == vig.CPU_ONLY_SCREEN_LABEL
    assert res.dram_bandwidth_sampled is False
    assert res.generic_uncontended_pass is False
    # Validator accepts the explicit CPU-occupancy-only record.
    vig.validate_contention_verdict(res.__dict__)


def test_guard_a_cpu_only_contended_and_empty_fail_closed() -> None:
    contended = vig.evaluate_contention_screen([1.0, 3218.0], dram_bandwidth_sampled=False)
    assert contended.verdict == "CONTENDED"
    assert contended.screen_scope == vig.CPU_ONLY_SCREEN_LABEL
    assert contended.generic_uncontended_pass is False

    empty = vig.evaluate_contention_screen([], dram_bandwidth_sampled=False)
    assert empty.verdict == "INVALID"
    assert empty.generic_uncontended_pass is False


def test_guard_a_dram_bw_sampled_allows_uncontended_only_with_real_samples() -> None:
    # Declaring dram_bandwidth_sampled=True with no DRAM samples is INVALID, never UNCONTENDED.
    vacuous_dram = vig.evaluate_contention_screen(
        [0.1, 0.2], dram_bandwidth_sampled=True, dram_bw_samples_gbps=[]
    )
    assert vacuous_dram.verdict == "INVALID"
    assert vacuous_dram.generic_uncontended_pass is False

    # Contention via DRAM bandwidth alone must flag CONTENDED even when CPU load is 0%.
    dram_contended = vig.evaluate_contention_screen(
        [0.0, 0.0],
        dram_bandwidth_sampled=True,
        dram_bw_samples_gbps=[210.0, 420.0],
        dram_bw_threshold_gbps=150.0,
    )
    assert dram_contended.verdict == "CONTENDED"
    assert dram_contended.generic_uncontended_pass is False

    # Both CPU and DRAM sampled and within bounds -> UNCONTENDED pass.
    clean = vig.evaluate_contention_screen(
        [0.0, 0.4],
        dram_bandwidth_sampled=True,
        dram_bw_samples_gbps=[12.0, 18.0],
        cpu_threshold_pct=10.0,
        dram_bw_threshold_gbps=150.0,
    )
    assert clean.verdict == "UNCONTENDED"
    assert clean.screen_scope == vig.DRAM_BW_SCREEN_LABEL
    assert clean.generic_uncontended_pass is True
    vig.validate_contention_verdict(clean.__dict__)


def test_guard_a_validate_rejects_unlabeled_or_mislabeled_cpu_only_pass() -> None:
    with pytest.raises(vig.VacuousInstrumentError, match="dram_bandwidth_sampled=True"):
        vig.validate_contention_verdict(
            {
                "verdict": "UNCONTENDED",
                "screen_scope": vig.CPU_ONLY_SCREEN_LABEL,
                "dram_bandwidth_sampled": False,
                "dram_samples": 0,
            }
        )
    with pytest.raises(vig.VacuousInstrumentError, match="screen_scope='CPU-occupancy-only'"):
        vig.validate_contention_verdict(
            {
                "verdict": "QUIET",
                "screen_scope": "unlabeled",
                "dram_bandwidth_sampled": False,
                "dram_samples": 0,
            }
        )


def test_guard_a_foreign_load_module_labels_cpu_occupancy_only(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    p10 = proc_dir / "10"
    p10.mkdir(parents=True)
    fields = ["0"] * 40
    fields[11] = str(fl.HZ)
    (p10 / "stat").write_text("10 (worker) R " + " ".join(fields) + "\n")
    (p10 / "status").write_text("Name:\tworker\nCpus_allowed_list:\t0-3\n")
    rec, _ = fl.sample_once({10: (0, "worker", 0, "")}, 1.0, {0, 1, 2, 3}, set(), proc=str(proc_dir))
    assert rec["screen_scope"] == vig.CPU_ONLY_SCREEN_LABEL
    assert rec["dram_bandwidth_sampled"] is False


# ---------------------------------------------------------------------------
# Guard (b): Process death check via /proc/<pid> (never ps -p)
# ---------------------------------------------------------------------------


def _make_fake_proc_pid(proc_root: Path, pid: int, state: str, comm: str = "llama-server") -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "stat").write_text(f"{pid} ({comm}) {state} 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0\n")


def test_guard_b_proc_pid_handles_live_gone_zombie_and_comm_parens(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    proc_root.mkdir()

    # Live process (including comm with spaces & parentheses).
    _make_fake_proc_pid(proc_root, 101, "S", comm="worker (v2)")
    live = vig.inspect_proc_pid(101, proc_root=proc_root)
    assert live.proc_exists is True
    assert live.state == "S"
    assert live.is_alive is True
    assert live.is_dead is False
    assert live.is_zombie is False

    # Gone process (no /proc/<pid> directory).
    gone = vig.inspect_proc_pid(202, proc_root=proc_root)
    assert gone.proc_exists is False
    assert gone.state == "gone"
    assert gone.is_alive is False
    assert gone.is_dead is True
    assert gone.is_zombie is False

    # Zombie process ('Z'): terminated, not alive; configurable for reap-strict callers.
    _make_fake_proc_pid(proc_root, 303, "Z")
    zombie_dead = vig.inspect_proc_pid(303, proc_root=proc_root, treat_zombie_as_dead=True)
    assert zombie_dead.proc_exists is True
    assert zombie_dead.state == "Z"
    assert zombie_dead.is_zombie is True
    assert zombie_dead.is_alive is False
    assert zombie_dead.is_dead is True

    zombie_unreaped = vig.inspect_proc_pid(303, proc_root=proc_root, treat_zombie_as_dead=False)
    assert zombie_unreaped.is_dead is False
    assert zombie_unreaped.is_alive is False


def test_guard_b_proc_pid_vanish_race_and_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc_root = tmp_path / "proc"
    pdir = proc_root / "404"
    pdir.mkdir(parents=True)
    stat_file = pdir / "stat"
    stat_file.write_text("404 (x) S 1\n")

    orig_read_text = Path.read_text

    def raise_eperm(self: Path, *args, **kwargs):
        if self == stat_file:
            raise PermissionError("restricted proc")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", raise_eperm)
    restricted = vig.inspect_proc_pid(404, proc_root=proc_root)
    assert restricted.proc_exists is True
    assert restricted.is_alive is True
    assert restricted.is_dead is False
    assert restricted.state == "unreadable"

    # Race vanish: directory exists when checked, stat raises FileNotFoundError.
    def raise_fnf(self: Path, *args, **kwargs):
        if self == stat_file:
            raise FileNotFoundError("vanished")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", raise_fnf)
    vanished = vig.inspect_proc_pid(404, proc_root=proc_root)
    assert vanished.proc_exists is False
    assert vanished.is_dead is True
    assert vanished.state == "gone"


def test_guard_b_real_proc_live_and_terminated_subprocess() -> None:
    # Current process must be alive in /proc.
    assert vig.is_process_alive(os.getpid()) is True
    assert vig.is_process_dead(os.getpid()) is False

    # Spawn a short child, observe alive, terminate & wait, observe /proc/<pid> gone.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert vig.is_process_alive(proc.pid) is True
        assert vig.is_process_dead(proc.pid) is False
    finally:
        proc.kill()
        proc.wait(timeout=5)
    assert vig.is_process_dead(proc.pid) is True
    assert vig.is_process_alive(proc.pid) is False


def test_guard_b_rejects_ps_p_death_check_and_source_has_none() -> None:
    with pytest.raises(vig.VacuousInstrumentError, match="ps -p"):
        vig.assert_no_ps_p_death_check('if ps -p "$pid" >/dev/null 2>&1; then echo alive; fi')

    # Comments explaining why ps -p is banned must not false-positive.
    vig.assert_no_ps_p_death_check("# Never use ps -p here\ntest ! -d /proc/123\n")

    # Module code itself must not invoke subprocess/ps at all.
    import ast

    tree = ast.parse(Path(vig.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "subprocess" not in imported
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"system", "popen"}:
            raise AssertionError(f"forbidden shell invocation .{node.attr} in guard module")


# ---------------------------------------------------------------------------
# Guard (c): FOLD ok_count > 0, AA_GATE=INVALID, PERM=INVALID, screened()
# ---------------------------------------------------------------------------


def test_guard_c_fold_parser_refuses_pass_on_zero_cases() -> None:
    with pytest.raises(vig.VacuousInstrumentError, match="vacuous ok_count=0"):
        vig.assert_nonzero_ok_count(0, expected_min_ok=1, context="FOLD-2")

    empty_fold = vig.parse_fold_verdict([], expected_min_ok=1)
    assert empty_fold.verdict == "INVALID"
    assert empty_fold.ok_count == 0

    below_min = vig.parse_fold_verdict([{"status": "OK"}], expected_min_ok=3)
    assert below_min.verdict == "INVALID"
    assert below_min.ok_count == 1

    failing = vig.parse_fold_verdict([{"status": "OK"}, {"status": "FAIL"}], expected_min_ok=1)
    assert failing.verdict == "FAIL"

    passing = vig.parse_fold_verdict(
        [{"status": "OK"}, {"status": "EXPLAINED-PATH"}], expected_min_ok=2
    )
    assert passing.verdict == "PASS"
    assert passing.ok_count == 2


def test_guard_c_fold_gate_empty_dirs_cannot_pass(tmp_path: Path) -> None:
    base = tmp_path / "base" / "bin"
    new = tmp_path / "new" / "bin"
    base.mkdir(parents=True)
    new.mkdir(parents=True)
    lines: list[str] = []
    ns = argparse.Namespace(
        base_image=str(base),
        new_image=str(new),
        src_repo=None,
        base_commit=None,
        cand_commit=None,
        expected_changed=[],
        ui_path=["tools/ui"],
    )
    assert fold_gate.run(ns, out=lines.append) is False
    assert any("INVALID" in line for line in lines)


def test_guard_c_screened_drops_rejected_arm_and_inf70_replay() -> None:
    # INF-70 incident (d): Q2 was dropped by the screen (4.8% outlier); computing over
    # all 6 produced 4.8% / STOP, whereas computing strictly over the 5 kept arms
    # produces 1.051% / PASS.
    arms = [
        {"arm_id": "Q1", "value": 0.41, "screen_passed": True},
        {"arm_id": "Q2", "value": 4.80, "screen_passed": False, "drop_reasons": ["foreign_load_burst"]},
        {"arm_id": "Q3", "value": 0.52, "screen_passed": True},
        {"arm_id": "Q4", "value": 0.68, "screen_passed": True},
        {"arm_id": "Q5", "value": 0.91, "screen_passed": True},
        {"arm_id": "Q6", "value": 1.08625, "screen_passed": True},
    ]
    cohort, res = vig.gate_run_all(arms, p95_threshold_pct=2.0)
    assert cohort.dropped_ids == ("Q2",)
    assert [a.arm_id for a in cohort.kept] == ["Q1", "Q3", "Q4", "Q5", "Q6"]
    assert res.verdict == "AA_GATE=PASS"
    assert res.usable_arms == 5
    assert res.dropped_arms == 1
    assert res.pair_p95_pct == pytest.approx(1.051, abs=1e-3)


def test_guard_c_aa_gate_less_than_two_usable_arms_is_invalid() -> None:
    only_one = vig.screened(
        [
            {"arm_id": "Q1", "value": 0.2, "screen_passed": True},
            {"arm_id": "Q2", "value": 0.3, "screen_passed": False, "drop_reasons": ["contended"]},
        ]
    )
    res_one = vig.compute_aa_gate(only_one)
    assert res_one.verdict == "AA_GATE=INVALID"
    assert res_one.status == "INVALID"

    only_dropped = vig.screened(
        [
            {"arm_id": "Q1", "value": 0.2, "dropped": True},
            {"arm_id": "Q2", "value": 0.3, "dropped": True},
        ]
    )
    res_zero = vig.compute_aa_gate(only_dropped)
    assert res_zero.verdict == "AA_GATE=INVALID"
    assert res_zero.usable_arms == 0


def test_guard_c_permutation_empty_side_is_invalid_and_routes_through_screened() -> None:
    # Side B becomes empty after screening -> PERM=INVALID.
    cohort = vig.screened(
        [
            {"arm_id": "A1", "side": "A", "value": 10.0, "screen_passed": True},
            {"arm_id": "A2", "side": "A", "value": 10.2, "screen_passed": True},
            {"arm_id": "B1", "side": "B", "value": 12.0, "screen_passed": False},
        ]
    )
    res = vig.compute_permutation_gate(cohort)
    assert res.verdict == "PERM=INVALID"
    assert res.status == "INVALID"
    assert res.n_a == 2
    assert res.n_b == 0

    # Valid balanced arms with strong separation -> PERM=PASS or deterministic p-value.
    cohort_ok = vig.screened(
        [
            {"arm_id": "A1", "side": "A", "value": 10.0},
            {"arm_id": "A2", "side": "A", "value": 10.1},
            {"arm_id": "A3", "side": "A", "value": 10.2},
            {"arm_id": "B1", "side": "B", "value": 15.0},
            {"arm_id": "B2", "side": "B", "value": 15.1},
            {"arm_id": "B3", "side": "B", "value": 15.2},
        ]
    )
    perm_ok = vig.compute_permutation_gate(cohort_ok, alpha=0.10)
    assert perm_ok.verdict == "PERM=PASS"
    assert perm_ok.p_value == pytest.approx(0.10, abs=1e-6)


def test_guard_c_refuses_bypassing_screened_or_forged_rejected_arm() -> None:
    raw = [
        {"arm_id": "Q1", "value": 0.4},
        {"arm_id": "Q2", "value": 4.8, "screen_passed": False},
    ]
    with pytest.raises(vig.VacuousInstrumentError, match="route through screened"):
        vig.compute_aa_gate(raw)  # type: ignore[arg-type]
    with pytest.raises(vig.VacuousInstrumentError, match="route through screened"):
        vig.compute_permutation_gate(raw)  # type: ignore[arg-type]

    # Direct instantiation of ScreenedArms without screened() token is also refused.
    rejected_arm = vig.ArmRecord(arm_id="Q2", value=4.8, screen_passed=False)
    with pytest.raises(vig.VacuousInstrumentError, match="via screened"):
        vig.ScreenedArms(kept=(rejected_arm,), dropped=(), dropped_ids=())


# ---------------------------------------------------------------------------
# Mutation tests: swap each guard for its vacuous form and confirm contracts fail
# ---------------------------------------------------------------------------


def _assert_contract_fails(contract_fn) -> None:
    with pytest.raises((AssertionError, vig.VacuousInstrumentError)):
        contract_fn()


def test_mutations_kill_every_vacuous_instrument_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mutant 1 (Guard a): CPU-only screen falsely returns generic "UNCONTENDED".
    def mutant_cpu_only_passes(*args, **kwargs):
        return vig.ContentionScreenResult(
            verdict="UNCONTENDED",
            screen_scope=vig.CPU_ONLY_SCREEN_LABEL,
            dram_bandwidth_sampled=False,
            cpu_samples=3,
            dram_samples=0,
            max_foreign_cpu_pct=0.5,
            max_dram_bw_gbps=None,
            generic_uncontended_pass=True,
            reason="mutant",
        )

    def contract_a() -> None:
        r = vig.evaluate_contention_screen([0.1, 0.2, 0.5], dram_bandwidth_sampled=False)
        assert r.verdict == vig.CPU_ONLY_SCREEN_LABEL
        assert r.generic_uncontended_pass is False
        vig.validate_contention_verdict(r.__dict__)

    contract_a()
    with monkeypatch.context() as m:
        m.setattr(vig, "evaluate_contention_screen", mutant_cpu_only_passes)
        _assert_contract_fails(contract_a)

    # Mutant 2 (Guard b): ps -p false negative reports a live /proc/<pid> dead.
    proc_root = tmp_path / "proc_mut"
    _make_fake_proc_pid(proc_root, 777, "R")

    def contract_b() -> None:
        assert vig.is_process_dead(777, proc_root=proc_root) is False

    contract_b()
    with monkeypatch.context() as m:
        m.setattr(vig, "is_process_dead", lambda pid, **kw: True)
        _assert_contract_fails(contract_b)

    # Mutant 3 (Guard c1): FOLD parser returns PASS when ok_count == 0.
    def contract_c1() -> None:
        assert vig.parse_fold_verdict([], expected_min_ok=1).verdict == "INVALID"

    contract_c1()
    with monkeypatch.context() as m:
        m.setattr(
            vig,
            "parse_fold_verdict",
            lambda recs, **kw: vig.FoldVerdict("PASS", 0, 0, 0, 0, "mutant"),
        )
        _assert_contract_fails(contract_c1)

    # Mutant 4 (Guard c2): AA gate returns PASS when < 2 usable arms remain.
    def contract_c2() -> None:
        c = vig.screened([{"arm_id": "Q1", "value": 0.2}])
        assert vig.compute_aa_gate(c).verdict == "AA_GATE=INVALID"

    contract_c2()
    with monkeypatch.context() as m:
        m.setattr(
            vig,
            "compute_aa_gate",
            lambda c, **kw: vig.AAGateResult("AA_GATE=PASS", "PASS", 1, 0, (), 0.2, "mutant"),
        )
        _assert_contract_fails(contract_c2)

    # Mutant 5 (Guard c3): Permutation gate returns PASS when one side is empty.
    def contract_c3() -> None:
        c = vig.screened([{"arm_id": "A1", "side": "A", "value": 1.0}])
        assert vig.compute_permutation_gate(c).verdict == "PERM=INVALID"

    contract_c3()
    with monkeypatch.context() as m:
        m.setattr(
            vig,
            "compute_permutation_gate",
            lambda c, **kw: vig.PermGateResult("PERM=PASS", "PASS", 1, 0, (), 0.0, 0.0, "mutant"),
        )
        _assert_contract_fails(contract_c3)

    # Mutant 6 (Guard c4): screened() fails to exclude a screen-rejected arm (Q2=4.8%).
    def mutant_unscreened(arms, **kwargs):
        kept = tuple(vig.ArmRecord.from_obj(a) for a in arms)
        return vig.ScreenedArms(kept=kept, dropped=(), dropped_ids=(), _token=vig._SCREENED_TOKEN)

    def contract_c4() -> None:
        _, aa = vig.gate_run_all(
            [
                {"arm_id": "Q1", "value": 0.41, "screen_passed": True},
                {"arm_id": "Q2", "value": 4.80, "screen_passed": False},
                {"arm_id": "Q3", "value": 0.52, "screen_passed": True},
            ]
        )
        assert aa.verdict == "AA_GATE=PASS"
        assert aa.dropped_ids == ("Q2",)

    contract_c4()
    with monkeypatch.context() as m:
        m.setattr(vig, "screened", mutant_unscreened)
        _assert_contract_fails(contract_c4)
