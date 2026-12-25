"""Exercise the audit implementations and their production entry points."""

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from .. import schemas
from . import audits, control_runner, microbench, t0_provider, worktree


@pytest.mark.parametrize(
    "module, audit, options, violation, finding",
    [
        (
            t0_provider, audits.audit_process_discipline, {},
            "import pty\n", "line 1: imports 'pty'",
        ),
        (
            microbench, audits.audit_no_name_pattern_process_paths, {},
            "import signal\n", "imports 'signal': it can signal a pid this module never launched",
        ),
        (
            worktree, audits.audit_no_name_pattern_process_ops,
            {"denylist": worktree._NAME_PATTERN_BINARIES},
            "def run():\n    return _run_owned(['pkill'])\n",
            "NAME_PATTERN_BINARY_IN_ARGV: string literal 'pkill' at line 2",
        ),
        (
            control_runner, audits.audit_single_evaluation_path, {},
            "class ExecutedControlRunner:\n"
            "    def run(self):\n"
            "        self.pipeline.evaluate()\n"
            "        self.pipeline.dispatch()\n",
            "ExecutedControlRunner calls 'dispatch' on line 4: that is a second route "
            "to a verdict, and a control that runs down a different code path "
            "proves nothing about the path that matters",
        ),
    ],
)
def test_source_audit(module, audit, options, violation, finding):
    wrapper = getattr(module, audit.__name__)
    path = Path(module.__file__)
    clean = audit(path, **options)
    assert clean.outcome == schemas.PASS, clean.reasons
    assert wrapper() == clean
    assert audit(violation, **options) == schemas.Check(schemas.FAIL, (finding,))
    assert audit.__name__ in module.__all__

    with patch.object(audits, audit.__name__, return_value=clean) as delegate:
        assert wrapper() is clean
        delegate.assert_called_once_with(path, **options)
        delegate.reset_mock()
        explicit_options = {"denylist": ()} if options else {}
        assert wrapper("", **explicit_options) is clean
        delegate.assert_called_once_with("", **explicit_options)


def test_submission_audit():
    @dataclass
    class MarkedSubmission:
        is_control: bool

    audit = audits.audit_submission_carries_no_control_marker
    wrapper = control_runner.audit_submission_carries_no_control_marker
    submission_type = control_runner.CandidateSubmission
    clean = audit(submission_type)
    assert clean.outcome == schemas.PASS, clean.reasons
    assert wrapper() == clean
    assert audit(MarkedSubmission) == schemas.Check(schemas.FAIL, (
        "'MarkedSubmission' carries ['is_control']; the pipeline must not be able to "
        "tell a control from a candidate, and must not be handed an effect estimate "
        "it is supposed to compute",
    ))
    assert audit.__name__ in control_runner.__all__

    with patch.object(audits, audit.__name__, return_value=clean) as delegate:
        assert wrapper() is clean
        delegate.assert_called_once_with(submission_type)
        delegate.reset_mock()
        assert wrapper(MarkedSubmission) is clean
        delegate.assert_called_once_with(MarkedSubmission)
