from __future__ import annotations

import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / "loop_test_support"
RETIRED = {
    "test_actor_author_thinking",
    "test_actor_preparation",
    "test_campaign_control",
    "test_candidate_manifest",
    "test_candidate_transactions",
    "test_cpu_screen",
    "test_driver_execution",
    "test_existing_cpu_run",
    "test_experiment_plan",
    "test_feed_runtime",
    "test_floor_registry",
    "test_glm_frozen_requests",
    "test_legacy_cpu_serving",
    "test_lifecycle_observation",
    "test_loop",
    "test_native_parent_evidence",
    "test_native_retention_catalog",
    "test_pipeline",
    "test_planned_serving",
    "test_profile_preparation_runtime",
    "test_promotion_targets",
    "test_resolved_recipe",
    "test_resume",
    "test_retention_consumer",
    "test_runtime_admission",
    "test_runtime_calibration",
    "test_runtime_treatment",
    "test_scheduling",
    "test_scoped_evidence",
    "test_serial_roster",
    "test_serial_run",
    "test_serving_preparation",
    "test_standalone_inputs",
    "test_standalone_runtime",
    "test_startup_factory",
    "test_unified_driver",
    "test_unified_planner",
    "test_unified_worker",
    "test_validation_consumer",
    "test_worker_lifecycle",
}


def _imported(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                yield from node.module.split(".")
            for alias in node.names:
                yield from alias.name.split(".")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Also catch module paths passed as strings to importlib.
            if all(part.isidentifier() for part in node.value.lstrip(".").split(".")):
                yield from node.value.split(".")
            elif node.value.endswith(".py") and Path(node.value).stem.isidentifier():
                # File-based loaders may name the test by its source path.
                yield Path(node.value).stem
            elif "import " in node.value:
                # Subprocess test programs may carry imports inside string literals.
                try:
                    yield from _imported(node.value)
                except SyntaxError:
                    pass


def test_support_package_never_imports_test_modules():
    bad = sorted({(str(p.relative_to(SUPPORT)), n) for p in SUPPORT.rglob("*.py")
                  for n in _imported(p.read_text()) if n.startswith("test_")})
    assert not bad


def test_no_loop_test_imports_a_retired_hub():
    bad = sorted({(p.name, n) for p in HERE.glob("test_*.py") if p != Path(__file__).resolve()
                  for n in _imported(p.read_text()) if n in RETIRED})
    assert not bad
