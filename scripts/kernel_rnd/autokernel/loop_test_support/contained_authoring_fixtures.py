"""Shared contained authoring fixtures."""

from __future__ import annotations

import pytest

from . import source_preparation_fixtures as _source_preparation


def _reserve(owner, instance, selected, fixture, **changes):
    assignment, _manifest, proposal = _source_preparation.source_inputs(fixture, selected)
    inputs = dict(selected_actor_work=selected, preparation_result=_source_preparation.advice(selected),
                  resolved_campaign=instance.resolved, assignment=assignment,
                  legacy_proposal=proposal)
    inputs.update(changes)
    return owner.reserve(**inputs)


@pytest.fixture
def actor_state(tmp_path, tiny_source):  # noqa: F811
    instance, controller, outcome = _source_preparation.selected_actor(tmp_path, revision=tiny_source.base)
    try:
        yield instance, instance.materialize_actor(outcome), tiny_source
    finally:
        controller.close()
