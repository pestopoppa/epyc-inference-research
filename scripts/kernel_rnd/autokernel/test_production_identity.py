"""Shared production pins preserve each consumer's identity and import boundary."""
import ast
from pathlib import Path
import re

from . import production_identity as identity
from . import production_pins
from .controller import champion_seed, discovery_deployment, discovery_deployment_factory
from .evaluator import c3_epyc_suite
from .loop import production


def test_consumers_share_production_identity():
    deployment = discovery_deployment_factory.deployment
    assert deployment is discovery_deployment
    assert deployment.FROZEN_PRODUCTION_HEAD == identity.FROZEN_PRODUCTION_HEAD
    assert deployment.FROZEN_PRODUCTION_BRANCH == identity.FROZEN_PRODUCTION_BRANCH
    assert deployment.FROZEN_PRODUCTION_PATH is identity.FROZEN_PRODUCTION_PATH
    assert production.FROZEN_TREE is identity.FROZEN_PRODUCTION_PATH
    assert champion_seed.BACKEND_BUILD_DIRS is identity.BACKEND_BUILD_DIRS
    assert discovery_deployment_factory.BACKEND_BUILD_DIRS is identity.BACKEND_BUILD_DIRS
    assert c3_epyc_suite.PRODUCTION_BRANCH == identity.PRODUCTION_BRANCH == production_pins.PRODUCTION_BRANCH
    assert c3_epyc_suite.PRODUCTION_COMMIT == identity.PRODUCTION_COMMIT == production_pins.PRODUCTION_COMMIT
    assert identity.FROZEN_PRODUCTION_HEAD != discovery_deployment_factory._INSTRUMENT_COMMIT


def test_frozen_production_head_has_one_source_declaration():
    source = Path(identity.__file__)
    head = identity.FROZEN_PRODUCTION_HEAD
    assert re.fullmatch(r"[a-f0-9]{40}", head)
    sites = [
        path for path in sorted(source.parent.rglob("*.py"))
        if not path.name.startswith("test_") and head in path.read_text(encoding="utf-8")
    ]
    assert sites == [source]


def test_identity_imports_cannot_reach_consumers():
    for module, allowed in (
        (identity, {(0, "pathlib"), (0, "typing"), (1, "production_pins")}),
        (production_pins, {(0, "os")}),
    ):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert {(0, alias.name) for alias in node.names} <= allowed
            elif isinstance(node, ast.ImportFrom):
                assert (node.level, node.module) in allowed
