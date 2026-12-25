"""Focused regression tests for DS41-W-19 (dry-run COR check) and DS41-W-17 (--node-profile default)."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import (
    accumulate,
    champion,
    node_profile,
    run,
    run_args,
    serial_roster,
    serial_run as sr,
)
from ..loop_test_support.floor_registry_fixtures import BRANCH, commit, git
from ..loop_test_support.glm_frozen_requests_fixtures import (
    _canonical_launch,
    _manifest as _prompts,
    _request,
)
from ..loop_test_support.legacy_targets_fixtures import _resolved
from ..loop_test_support.serial_roster_fixtures import _inputs as _roster_inputs


def _dry_run_env(tmp_path, monkeypatch, *, bundle_cor: str | None = None, use_tip_cor: bool = False):
    """Build a minimal hermetic git repo + store with a persisted accumulator bundle."""
    repo = tmp_path / "llama"
    repo.mkdir()
    git(repo, "init", "-q", "-b", BRANCH)
    old_commit = commit(repo, {"ggml/src/k.c": "int a = 1;"}, "cor-baseline")
    tip_commit = commit(repo, {"ggml/src/k.c": "int a = 2;"}, "anchor-tip")

    resolved, launch = _resolved(backend="cpu", seed=True)
    resolved_path = tmp_path / "resolved.json"
    launch_path = tmp_path / "launch.json"
    prompts_path = tmp_path / "prompts.json"
    resolved_path.write_text(json.dumps(resolved.to_dict()))
    launch_path.write_text(json.dumps(launch.to_dict()))
    prompts_path.write_text(json.dumps(_prompts(_request()).to_dict()))

    store = tmp_path / "store"
    store.mkdir()
    cor = tip_commit if use_tip_cor else (bundle_cor or old_commit)
    bundle = accumulate.Bundle(champion_of_record=cor, tip=tip_commit)
    bundle.save(store)

    def forbidden(*_args, **_kwargs):
        pytest.fail("dry-run reached execution or actor invocation")

    for mod, names in (
        (run.claim, ("hold", "hold_cpu")),
        (run.pool, ("provision", "drive")),
        (run.gates, ("compiles", "op_correctness")),
        (run.actors, ("AgentPlanner", "AgentCritic")),
    ):
        for name in names:
            monkeypatch.setattr(mod, name, forbidden)

    monkeypatch.setattr(run.champion, "verify_startup", lambda **_kwargs: tip_commit)
    monkeypatch.setattr(run, "_git", lambda *_args: tip_commit)
    monkeypatch.setattr(
        run.workload_contract,
        "read_census",
        lambda _m: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"),
    )
    monkeypatch.setattr(
        run.workload_contract,
        "read_split_census",
        lambda _m: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"),
    )
    monkeypatch.setattr(run, "noise_floor_pct", lambda *_a, **_kw: None)
    real_backend_for = run.actors.backend_for
    monkeypatch.setattr(
        run.actors,
        "backend_for",
        lambda *a: replace(real_backend_for(*a), binary="/nonexistent/fixture-cli"),
    )

    argv = [
        "--worktree", str(repo),
        "--anchor-build", launch.build_dir,
        "--store", str(store),
        "--resolved-campaign", str(resolved_path),
        "--target-id", "selected",
        "--cpu-serving-launch", str(launch_path),
        "--frozen-prompts", str(prompts_path),
        "--experimental-branch", "ak/experimental/dry-cor-check",
        "--allow-untested-actor-seats", "synthetic dry-run fixture",
        "--no-node-profile",
        "--dry-run",
    ]
    return SimpleNamespace(
        repo=repo,
        store=store,
        old_commit=old_commit,
        tip_commit=tip_commit,
        argv=argv,
    )


def test_dry_run_cor_mismatch_exits_nonzero_with_shared_refusal_and_remedies(
        tmp_path, monkeypatch, capsys):
    """DS41-W-19: stored COR != resolved anchor fails --dry-run with live refusal + both remedies."""
    env = _dry_run_env(tmp_path, monkeypatch, use_tip_cor=False)

    rc = run._main(env.argv)
    out = capsys.readouterr().out

    assert rc != 0
    expected_refusal = run._cor_mismatch_refusal(env.old_commit, env.tip_commit)
    assert f"DRY RUN REFUSED: {expected_refusal}" in out
    assert env.old_commit[:12] in out and env.tip_commit[:12] in out
    assert "differs from current anchor" in out
    assert "DS41-C13" in out and "fresh-store" in out and "--new-store" in out
    assert "rebind the anchor" in out
    assert "original --cor-build" in out and "--resume-run" in out


def test_dry_run_matching_cor_passes_cleanly_without_override(
        tmp_path, monkeypatch, capsys):
    """DS41-W-19: stored COR == resolved anchor passes --dry-run with rc=0 and no override."""
    env = _dry_run_env(tmp_path, monkeypatch, use_tip_cor=True)

    rc = run._main(env.argv)
    out = capsys.readouterr().out

    assert rc == 0
    assert f"champion of record {env.tip_commit[:12]} = current anchor" in out
    assert "DRY RUN REFUSED" not in out
    assert "DRY RUN — wiring proven, nothing spent." in out


def test_dry_run_accumulator_and_resume_raises_exact_cor_mismatch_refusal(tmp_path):
    """Direct _dry_run_accumulator_and_resume raises the shared COR-mismatch refusal text."""
    repo = tmp_path / "llama"
    repo.mkdir()
    git(repo, "init", "-q", "-b", BRANCH)
    old_commit = commit(repo, {"a.c": "1"}, "cor")
    tip_commit = commit(repo, {"a.c": "2"}, "tip")
    store = tmp_path / "store"
    store.mkdir()
    accumulate.Bundle(champion_of_record=old_commit, tip=tip_commit).save(store)

    args = SimpleNamespace(
        store=store,
        worktree=repo,
        cor_build=None,
        anchor_build=tmp_path / "tip-build",
        allow_unverified_anchor=False,
        new_anchor_epoch=False,
        resume="off",
    )
    with pytest.raises(champion.StartupRefused) as exc_info:
        run._dry_run_accumulator_and_resume(
            args,
            anchor_commit=tip_commit,
            experimental=True,
            epoch="e",
            measurement_epoch="me",
            actor_config={},
        )
    assert str(exc_info.value) == run._cor_mismatch_refusal(old_commit, tip_commit)


def test_node_profile_defaults_true_and_no_node_profile_opts_out(tmp_path):
    """DS41-W-17: --node-profile defaults ON (True) and --no-node-profile opts out cleanly."""
    base = ["--worktree", str(tmp_path / "w"), "--anchor-build", str(tmp_path / "b"),
            "--store", str(tmp_path / "s")]
    parser = run_args.build_parser(base, description=run.__doc__, run_module=run)
    assert parser.parse_args(base).node_profile is True
    assert parser.parse_args([*base, "--node-profile"]).node_profile is True
    assert parser.parse_args([*base, "--no-node-profile"]).node_profile is False

    planner_parser = run_args.build_parser(
        ["--planner-only"], description=run.__doc__, run_module=run
    )
    planner_base = ["--planner-only", "--worktree", str(tmp_path / "w"),
                    "--store", str(tmp_path / "s")]
    assert planner_parser.parse_args(planner_base).node_profile is True
    assert planner_parser.parse_args([*planner_base, "--no-node-profile"]).node_profile is False

    # serial_roster common-args switch whitelist admits --no-node-profile alongside --node-profile.
    _resolved_cfg, _owners, roster_argv = _roster_inputs(tmp_path, backends=("cpu",))
    common = tmp_path / "common.json"
    common.write_text(json.dumps(["--no-node-profile"]))
    targets, _skipped, _cpus = serial_roster.build_targets(
        Path(sr.option(roster_argv, "--resolved-campaign")),
        Path(sr.option(roster_argv, "--owned-targets")),
        target_root=Path(sr.option(roster_argv, "--state-dir")) / "targets",
        common_path=common,
    )
    assert "--no-node-profile" in targets[0]


def test_node_reprofile_runs_by_default_and_skips_with_no_node_profile(tmp_path, monkeypatch):
    """DS41-W-17: parsed default triggers _node_reprofile; --no-node-profile disables it."""
    base = ["--worktree", str(tmp_path / "w"), "--anchor-build", str(tmp_path / "b"),
            "--store", str(tmp_path / "s")]
    parser = run_args.build_parser(base, description=run.__doc__, run_module=run)
    _, launch = _canonical_launch(18311)
    manifest = _prompts(_request())

    monkeypatch.setattr(node_profile, "refuse_instrumented_measurement", lambda _arm: None)
    monkeypatch.setattr(node_profile, "cached_observation", lambda **_kw: None)

    obs_off: dict = {}
    compile_calls = []
    args_off = parser.parse_args([*base, "--no-node-profile"])
    run._node_reprofile(
        launch,
        node_profile_observation=obs_off,
        args=args_off,
        screen_state=None,
        current_anchor_commit=["a" * 40],
        manifest=lambda: manifest,
        anchor_build=[tmp_path / "b"],
        publish=lambda *_a, **_kw: None,
        latest=lambda: None,
        local_compiles=lambda *a, **kw: compile_calls.append((a, kw)),
        build_jobs=4,
        build_cpu_list="0-3",
        cpu_measurement_window=lambda: None,
        selected_identity=None,
        resolved_campaign=None,
        uncovered_gap_state=[None],
        direct_launch=lambda: launch,
    )
    assert compile_calls == []
    assert obs_off == {
        "status": "not_collected",
        "reason": "instrumented sibling profiling disabled",
    }

    obs_on: dict = {}
    args_on = parser.parse_args(base)

    def fail_compile(*_a, **_kw):
        compile_calls.append(True)
        return SimpleNamespace(passed=False, gate="build", reason="fixture stop")

    run._node_reprofile(
        launch,
        node_profile_observation=obs_on,
        args=args_on,
        screen_state=None,
        current_anchor_commit=["a" * 40],
        manifest=lambda: manifest,
        anchor_build=[tmp_path / "b"],
        publish=lambda *_a, **_kw: None,
        latest=lambda: None,
        local_compiles=fail_compile,
        build_jobs=4,
        build_cpu_list="0-3",
        cpu_measurement_window=lambda: None,
        selected_identity=None,
        resolved_campaign=None,
        uncovered_gap_state=[None],
        direct_launch=lambda: launch,
    )
    assert compile_calls == [True]
    assert obs_on["status"] == "absent"
    assert "instrumented sibling build refused at build: fixture stop" in obs_on["reason"]
