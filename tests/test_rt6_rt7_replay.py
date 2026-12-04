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


# --- HiNa-MoE zero-copy local-page-affinity arm (DS41-VERIFY-2 P3) ------------------------------
# NPS4 model: 4 nodes x 12 threads. Each active expert's rows are split across all threads with the
# iqk u0/u1 rule. "local_first" homes every 4 KiB page on the node whose thread touches its first
# byte (first-touch / mbind of the existing mmap pages: zero copy, no 269 GiB repack). "interleave"
# homes page p on node p % 4. Remote bytes = bytes read by a node other than the page's home.
PAGE, NODES, TPN = 4096, 4, 12


def _slices(ne01, row_bytes, nth=NODES * TPN):
    for ith in range(nth):
        r0, r1 = ne01 * ith // nth, ne01 * (ith + 1) // nth
        if r1 > r0:
            yield ith // TPN, r0 * row_bytes, r1 * row_bytes


def _page_homes(ne01, row_bytes, policy):
    n_pages = -(-ne01 * row_bytes // PAGE)
    if policy == 'interleave':
        return np.arange(n_pages) % NODES
    homes = np.full(n_pages, -1)
    for node, b0, b1 in _slices(ne01, row_bytes):
        for p in range(b0 // PAGE, -(-b1 // PAGE)):
            if homes[p] < 0:
                homes[p] = node
    return homes


def _remote_bytes(ne01, row_bytes, homes):
    remote = 0
    for node, b0, b1 in _slices(ne01, row_bytes):
        for p in range(b0 // PAGE, -(-b1 // PAGE)):
            lo, hi = max(b0, p * PAGE), min(b1, (p + 1) * PAGE)
            remote += (hi - lo) * (homes[p] != node)
    return remote


def hina_moe_arm(trace, ne01=2048, row_bytes=3808):
    """Remote-traffic metrics for one MXFP4 expert matrix (ne01 rows, 7168/32*17 B/row)."""
    meta = json.loads((trace / 'manifest.json').read_text())['layers']
    ids = np.fromfile(trace / 'routing_trace.ids.i16', dtype='<i2').reshape(
        -1, len(meta), meta[0]['top_k'])
    active = sum(len(np.unique(ids[i, layer])) for i in range(ids.shape[0])
                 for layer in range(len(meta)))
    expert_bytes = ne01 * row_bytes
    out = {}
    for policy in ('local_first', 'interleave'):
        rb = _remote_bytes(ne01, row_bytes, _page_homes(ne01, row_bytes, policy))
        out[policy] = {'remote_fraction': rb / expert_bytes,
                       'remote_bytes_total': rb * active,
                       'repack_bytes': 0}
    out['streamed_bytes_total'] = expert_bytes * active
    return out


@pytest.mark.parametrize('skew', [True, False])
def test_hina_moe_zero_copy_local_affinity(tmp_path, skew):
    trace = tmp_path / 'trace'
    make_trace(trace, skew)
    arm = hina_moe_arm(trace)
    local, inter = arm['local_first'], arm['interleave']
    assert local['repack_bytes'] == inter['repack_bytes'] == 0  # zero copy, no 269 GiB repack
    # interleave sends ~3/4 of every expert stream across the fabric under NPS4
    assert abs(inter['remote_fraction'] - 0.75) < 0.02
    # local-first leaves only page-straddle bytes at the 47 thread-slice boundaries remote
    assert local['remote_fraction'] < 0.05
    assert local['remote_bytes_total'] <= (NODES * TPN - 1) * PAGE * arm['streamed_bytes_total'] // (
        2048 * 3808)
    assert local['remote_bytes_total'] * 10 < inter['remote_bytes_total']


def test_hina_moe_page_aligned_rows_fully_local():
    # 4 KiB-aligned row slices (row_bytes = PAGE, ne01 divisible by 48) -> zero remote under local_first
    homes = _page_homes(48 * 8, PAGE, 'local_first')
    assert _remote_bytes(48 * 8, PAGE, homes) == 0
    assert _remote_bytes(48 * 8, PAGE, _page_homes(48 * 8, PAGE, 'interleave')) == 48 * 8 * PAGE * 3 // 4
