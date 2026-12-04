import importlib.util
import json
from pathlib import Path
import math

import pytest

spec = importlib.util.spec_from_file_location(
    'p5_audit', Path(__file__).resolve().parents[1] / 'scripts/benchmark/p5_qwen4_dflash2_specfit_audit.py'
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_layout_diff():
    layout = audit.layout_audit()
    assert layout['config']['hidden_size'] == 2048
    assert layout['config']['proposal_count'] == 7
    assert len(layout['config']['target_layers']) == 5
    assert 'blocked' in layout['layout_diff'][-1]['compatibility']
    assert 'UNVERIFIED' in layout['overall_compatibility']


def test_decision_boundary():
    assert audit.decision(None).startswith('DEFER')
    assert audit.decision(4.353999).startswith('GO')
    assert audit.decision(4.354).startswith('NO-GO')
    for invalid in (0, math.nan, math.inf):
        with pytest.raises(ValueError):
            audit.decision(invalid)


def test_renewal_regret_and_calibration():
    train, test = audit.make_trace('calibration'), audit.make_trace('heldout')
    depth = audit.static_depth(train)
    static = audit.evaluate(test, [depth] * len(test))
    adaptive = audit.evaluate(test, [audit.adaptive_depth(r) for r in test])
    assert static['regret'] >= -1e-12
    assert adaptive['regret'] >= -1e-12
    assert adaptive['regret'] < static['regret']
    assert audit.rate(test, [depth] * len(test)) == pytest.approx(static['renewal_rate'])


def test_json_schema_and_reproducibility(tmp_path):
    data = audit.report()
    assert set(data) == {'schema_version', 'audit', 'decision', 'simulation'}
    assert data['schema_version'] == 1
    assert data['decision']['p3_builtin_mtp_al'] is None
    assert data['simulation']['extra_per_step_syncs'] == 0
    assert 'AdaEDL' in data['simulation']['erratum']
    assert json.loads(audit.OUTPUT.read_text()) == data
    path = tmp_path / 'audit.json'
    path.write_text(json.dumps(data, allow_nan=False))
    assert json.loads(path.read_text()) == audit.report()
