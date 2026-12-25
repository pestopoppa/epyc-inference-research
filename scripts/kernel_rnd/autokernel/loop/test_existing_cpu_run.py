"""Five iterations through the installed legacy lifecycle; observations are synthetic."""
from unittest import mock

import pytest

from . import gates, run
from ..loop_test_support import promotion_targets_fixtures as promotion_fixture
from ..loop_test_support.existing_cpu_run_fixtures import (
    _PUBLIC_RUN_MAIN,
    run_five_iteration_cpu_fixture,
)

@pytest.mark.parametrize("dry_run", [True, False])
def test_existing_main_cpu_five_iterations_preserves_canonical_champion(dry_run):
    run_five_iteration_cpu_fixture(dry_run)


def test_explicit_cpu_bundle_uses_surface_scoped_files():
    run_five_iteration_cpu_fixture(
        dry_run=False, runtime_declaration=False, bundle_surface="cpu")


def test_gpu_actor_program_and_epoch_inputs_remain_legacy_exact(tmp_path):
    program = tmp_path / "program.md"
    program_text = "# GPU planning fixture\nKeep established launch settings.\n"
    program.write_text(program_text, encoding="utf-8")
    fixture = promotion_fixture.AnchorKeepFixture()
    fixture.setUp()
    try:
        original_epoch = run.archive.epoch_for
        original_main = run._main if run.main is _PUBLIC_RUN_MAIN else run.main

        def run_with_synthetic_actors(argv):
            return original_main(argv + ["--allow-untested-actor-seats", "synthetic fixture actors"])

        with mock.patch.object(run.loop, "PROGRAM", program), \
                mock.patch.object(run.archive, "epoch_for", wraps=original_epoch) as epoch, \
                mock.patch.object(run, "main", side_effect=run_with_synthetic_actors):
            rc, _calls, planners, _scratch, log = fixture._run_one_keep()
        assert rc == 0, log
        assert "baseline_scope" not in run.status.read(fixture.store)
        epoch.assert_called_once_with(
            anchor_commit=fixture.tip, build_recipe=run.build_recipe.HOUSE_GPU_RECIPE.to_dict())
        assert planners[0].contexts[0]["program"] == program_text
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("gate,reason", [
    ("reference_comparison", "scalar mismatch"),
    ("oracle_unavailable", "probe could not run"),
])
def test_cpu_gdn_reference_refusal_prevents_candidate_timing(gate, reason):
    run_five_iteration_cpu_fixture(
        False, reference_verdict=gates.Verdict(gate, False, reason))


def test_unknown_cpu_source_route_refuses_before_compile_or_timing():
    run_five_iteration_cpu_fixture(
        False, route_verdict=gates.Verdict("op_scope", False, "unresolved source route"))
