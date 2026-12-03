"""End-to-end tests for the standalone replay CLIs."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ROW = np.dtype([('sample_id', '<u4'), ('pos', '<u4'), ('step', '<u4'),
                ('spec_block', '<u2'), ('phase', 'u1'), ('acc', 'u1')])


def make_trace(path, skew):
    path.mkdir()
    rng = np.random.default_rng(42 if skew else 43)
    n, layers, experts, top = 180, 3, 64, 4
    weights = 1 / np.arange(1, experts + 1) if skew else np.ones(experts)
    weights = weights / weights.sum()
    ids = np.empty((n, layers, top), dtype='<i2')
    for i in range(n):
        for layer in range(layers):
            ids[i, layer] = rng.choice(experts, top, replace=False, p=weights)
    rows = np.zeros(n, dtype=ROW)
    rows['pos'] = rows['step'] = np.arange(n)
    rows['phase'][90:] = 1
    rows['spec_block'] = 1
    rows['acc'] = 255
    rows.tofile(path / 'routing_trace.rows.bin')
    ids.tofile(path / 'routing_trace.ids.i16')
    (path / 'manifest.json').write_text(json.dumps({'layers': [
        {'layer': i, 'top_k': top, 'n_experts': experts} for i in range(layers)]}))


def run(script, args):
    env = dict(os.environ, HIP_VISIBLE_DEVICES='-1')
    subprocess.run([sys.executable, str(ROOT / 'scripts/benchmark' / script), *map(str, args)],
                   check=True, env=env)


@pytest.mark.parametrize('skew', [True, False])
def test_replays(tmp_path, skew):
    trace = tmp_path / 'trace'
    make_trace(trace, skew)
    placement = tmp_path / 'placement.json'
    run('placement_replay.py', [trace, '--ref-experts', 128, '--bins', '4,12', '--decode-T',
                                '1,3', '--prefill-chunk', 32, '--replicas-per-layer', 2,
                                '--expert-bytes', 100, '--json-out', placement])
    data = json.loads(placement.read_text())
    assert data['ref_experts'] == 128
    for result in data['results'].values():
        for item in result.values():
            arms = item['arms']
            assert arms['eplb_global']['replication_copied_bytes'] == 600
            floor, oracle, null = [arms[n]['per_step_max_over_mean'] for n in
                                   ('lplb_lp_floor', 'oracle_exact', 'null_model')]
            assert floor <= oracle + 1e-12
            assert oracle <= null + 1e-12
    residency = tmp_path / 'residency.json'
    run('residency_curve.py', ['--train-trace', trace, '--eval-trace', trace,
                               '--ref-experts', 128, '--k-list', '39,53,63',
                               '--window-steps', 30, '--json-out', residency])
    data = json.loads(residency.read_text())
    assert data['h']['39'] <= data['h']['53'] <= data['h']['63']
    assert data['decision'] in ('OPEN_CAFE7', 'CLOSE_CAFE7', 'BORDERLINE')
    assert len(data['stationarity_jaccard']['53']['pairs']) == 5
    run('residency_curve.py', ['--train-trace', trace, '--ref-experts', 128,
                               '--json-out', residency])
    data = json.loads(residency.read_text())
    assert data['train_rows'] == data['eval_rows'] == 90
