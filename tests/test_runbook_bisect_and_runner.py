import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from scripts.kernel_rnd.runbook import ddmin_bisect as bisect
from scripts.kernel_rnd.runbook import lint_lever_sprawl as lint
from scripts.kernel_rnd.runbook import phase_runner as runner


def test_ddmin_one_and_two_faults():
    levers = [f"L{i}" for i in range(16)]
    subset, count, cache = bisect.ddmin_localize(levers, lambda xs: "L3" in xs)
    assert subset == ["L3"] and count <= 12 and count == len(cache)
    subset, count, cache = bisect.ddmin_localize(levers, lambda xs: {"L3", "L11"} <= set(xs))
    assert set(subset) == {"L3", "L11"} and count == len(cache)


def test_witness_and_dependency_closure():
    a = bisect.LeverSpec("A", "cpu", conflicts_with=("B",))
    b = bisect.LeverSpec("B", "cpu", depends_on=("A",))
    assert bisect.check_witness([a, b], {"levers": {"A": {"fired_count": 0}, "B": {"fired_count": 1}}}) == (["A"], [("A", "B")])
    assert bisect.format_lever_override([a, b], ["B"]) == "disable=A,B"


def test_loo():
    marginal, culprits, residual = bisect.loo_performance_screen(
        ["A", "B"], "decode", lambda xs: 104 if xs == ["A"] else 100,
        100, 102, 8)
    assert marginal == {"A": 2, "B": -2} and culprits == ["B"]
    assert residual["schema"] == "reflexion.v1"
    assert residual["interaction_residual_pct"] == pytest.approx(-6)


def test_intervention_preserves_receipts(tmp_path):
    receipt = tmp_path / "phase_receipts.jsonl"
    receipt.write_text('{"phase": 0, "tree_sha": "old"}\n{"phase": 1, "tree_sha": "old"}\n')
    (tmp_path / "StopLatch").touch()
    assert runner.check_stop_latch(tmp_path)
    assert runner.detect_and_ingest_manual_patch(tmp_path, "new", ["other.cc"], ["hot.cc"]) == ["G2", "G3", "G4a"]
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert [row.get("phase") for row in rows[:2]] == [0, 1]
    assert rows[-1]["reason"] == "MANUAL_PATCH" and rows[-1]["row_sha256"]
    assert runner.detect_and_ingest_manual_patch(tmp_path, "next", ["hot.cc"], ["hot.cc"])[0] == "P1"


def test_attempt_guard(tmp_path):
    for row in ({}, {"target_effect_pct": float("nan"), "target_effect_basis": "x", "lever_class": "G1"},
                {"target_effect_pct": 1, "target_effect_basis": "x", "lever_class": "G7"}):
        with pytest.raises(ValueError):
            runner.record_attempt(tmp_path, row)
    row = runner.record_attempt(tmp_path, {"target_effect_pct": 1, "target_effect_basis": "profile", "lever_class": "C5", "required_depths": ["d128k"]})
    assert row["row_sha256"]


def test_ladder_and_fold():
    assert runner.evaluate_regression_ladder(4, 1) == "KEEP_PASS"
    assert runner.evaluate_regression_ladder(4, .99) == "ESCALATE_STEP1_TRIAGE_45M"
    assert runner.evaluate_regression_ladder(4, .99, True) == "ESCALATE_STEP2_NARROW_DISPATCH"
    assert runner.evaluate_regression_ladder(4, .99, True, True) == "DROP_PARETO_FLOOR"
    assert not runner.precheck_champion_fold("/mnt/raid0/llm/tmp/build")["checks"]["P4"]


def test_lint(tmp_path):
    registry = tmp_path / "registry.def"
    registry.write_text('GGML_LEVER(G1, "g1", "GGML_REGISTERED", 1, "MI210", "", "", "d")\n')
    registered = lint.registered_envs(registry)
    diff = '''+++ b/ggml/src/ggml-cuda/a.cu
 getenv("GGML_OLD_LEGACY")
+getenv("GGML_REGISTERED");
+getenv("GGML_HIP_W99_ADHOC");
'''
    assert lint.lint_diff(diff, registered) == [("ggml/src/ggml-cuda/a.cu", "GGML_HIP_W99_ADHOC")]


def test_lint_parses_eight_arg_registry(tmp_path):
    text = '''// GGML_LEVER(ENUM_ID, KEY_STR, LEGACY_ENV, DEFAULT_ON, SUBSTRATE, DEPENDS_CSV, CONFLICTS_CSV, DESC)
GGML_LEVER(GGML_LEVER_A, "a", "", 1, "MI210", "", "", "Desc (parens) // GGML_NOT_AN_ENV")
GGML_LEVER(GGML_LEVER_B, "b", "GGML_HIP_B", 0, "EPYC", "a", "", "B")
'''
    registry = tmp_path / "registry.def"
    registry.write_text(text)
    assert [e[1] for e in lint.registry_entries(text)] == ["a", "b"]
    assert lint.registered_envs(registry) == {"GGML_HIP_B"}
    with pytest.raises(ValueError):
        lint.registry_entries('GGML_LEVER(G1, "GGML_SHORT")')


def test_phase_runner_cli(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0 and "precheck-fold" in capsys.readouterr().out
    assert runner.main(["check-stop", "--run-dir", str(tmp_path)]) == 0
    (tmp_path / "STOP").touch()
    assert runner.main(["check-stop", "--run-dir", str(tmp_path)]) == 2
    assert runner.main(["precheck-fold", "--build-dir", str(tmp_path)]) == 2
    assert '"P4": false' in capsys.readouterr().out


def test_lint_meta_envs(tmp_path):
    registry = tmp_path / "registry.def"
    registry.write_text("")
    diff = tmp_path / "a.diff"
    argv = ["lint", "--registry", str(registry), "--diff", str(diff)]
    ok = '+++ b/a.cpp\n+getenv("GGML_LEVER_OVERRIDE");\n+getenv("GGML_LEVER_WITNESS");\n'
    for text, code in ((ok, 0), (ok + '+getenv("GGML_HIP_W99_ADHOC");\n', 2)):
        diff.write_text(text)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", argv)
            assert lint.main() == code


def test_fold_bin_layout_ignores_versioned_so(tmp_path, monkeypatch):
    def build(name, version, tools):
        directory = tmp_path / name / "bin"
        directory.mkdir(parents=True)
        for item in (*tools, f"libllama.so.0.0.{version}"):
            (directory / item).write_bytes(b"\x7fELF")
            (directory / item).chmod(0o755)
        return directory.parent

    old = build("old", 10896, ["llama-server", "llama-bench"])
    new = build("new", 10897, ["llama-server", "llama-bench", "llama-extra"])
    runpath = ["$ORIGIN:/opt/rocm/lib"]
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw: runner.subprocess.CompletedProcess(
        cmd, 0, f" 0x1d (RUNPATH) Library runpath: [{runpath[0]}]\n"))
    for incumbent in (old, old / "bin"):
        result = runner.precheck_champion_fold(new, incumbent)
        assert result["checks"] == {"P1": True, "P2": True, "P3": True, "P4": False}
        assert result["binary_set_diff"] == [] and result["binaries_added"] == ["llama-extra"]
    assert runner.precheck_champion_fold(old, new)["binary_set_diff"] == ["llama-extra"]
    for bad in ("/mnt/x/bin:/opt/rocm/lib", "$ORIGIN:", ""):
        runpath[0] = bad
        assert not runner.precheck_champion_fold(new, old)["checks"]["P1"]
