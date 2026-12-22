import importlib.util
import json
import math
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import birch_farfield_lod_arm as arm


def test_precomputed_screen_head_is_bit_exact():
    rng = np.random.default_rng(42)
    k, v = rng.normal(size=(2, 512, 16))
    args = Namespace(sink=4, local=32, target_fraction=0.1, node_share=0.5, beta=1.0)
    tree = arm.precompute_kv_tree(k, v, args, 16)
    for q in rng.normal(size=(4, 16)):
        assert arm.screen_head(q, k, v, args, 16, precomputed=tree) == arm.screen_head(q, k, v, args, 16)
        exact, _, groups, _, nodes = tree
        uncached = arm.evaluate_arm(q, k, v, groups, [0], 'hp', exact)
        cached = arm.evaluate_arm(q, k, v, groups, [0], 'hp', exact, nodes=nodes)
        for actual, expected in zip(cached, uncached):
            np.testing.assert_array_equal(actual, expected)


def test_p2_matches_treecode_reference():
    root = Path('/mnt/raid0/llm/tmp/dive-20261214/repos/treecode-attention/src')
    sys.path.insert(0, str(root))
    try:
        spec = importlib.util.spec_from_file_location('birch_ref', root / 'birch_treecode.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rng = np.random.default_rng(42)
        for scale in (0.0, 0.1, 2.0, 100.0):
            k = rng.normal(size=(20, 6))
            v = rng.normal(size=(20, 6))
            node = arm.moments(k, v)
            ref = type('Node', (), {'n': node['n'], 'mu': node['mu'], 'S0': node['S0'],
                                     'U_k': node['U'], 'lam': node['lam'], 'W_v': node['W']})()
            q = rng.normal(size=6) * scale
            actual = arm.p2(node, q)
            expected = module.BirchTreecodeIndex._eval_p2(ref, q, 0.0)
            np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12)
            np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=1e-12)
    finally:
        sys.path.remove(str(root))


def test_attention_and_budget_gate():
    p, out = arm.exact_attention(np.ones(3), np.eye(3), np.eye(3))
    assert arm.metrics(p, p, out, out)['kl'] == 0
    b = arm.byte_budget(32768, 256, 3000, 10, 5, 4)
    assert b['exact_bytes'] == 3000 * 1024
    assert b['summary_bytes'] == 15 * 1028
    assert b['quadrupole_bytes'] == 5 * (2 * 4 * 256 + 4) * 2
    assert b['in_target']
    assert arm.evaluate_gate(0.5, 0.1, 100, 102, 100)['verdict'] == 'GO'
    assert arm.evaluate_gate(0.5, 0.1, 100, 103, 100)['verdict'] == 'DROP'
    assert arm.evaluate_gate(0.4, 0.1, 100, 100, 100)['verdict'] == 'DROP'
    with pytest.raises(ValueError):
        arm.byte_budget(32768, 256, 1, p2_nodes=1, rank=5)
    assert math.isfinite(b['fraction'])


def test_missing_cli(tmp_path):
    out = tmp_path / 'receipt.json'
    result = subprocess.run([sys.executable, str(Path(arm.__file__)), '--dump-dir', str(tmp_path / 'missing'), '--out', str(out)], check=True, capture_output=True, text=True)
    receipt = json.loads(out.read_text())
    assert result.stdout.strip() == receipt['verdict'] == 'BLOCKED_MISSING_KV_DUMPS'
    assert len(receipt['missing_paths']) == 98
    assert 'photon_capture' in receipt['recapture_command']


def test_open_all_and_cluster_summaries():
    rng = np.random.default_rng(16)
    k = np.vstack([rng.normal(loc=x, scale=0.1, size=(8, 4)) for x in (-1, 0, 1)])
    v = np.vstack([np.full((8, 4), x) for x in (-1, 0, 1)])
    q = np.ones(4)
    groups = [np.arange(i, i + 8) for i in (0, 8, 16)]
    p, out = arm.exact_attention(q, k, v)
    for mode in ('drop', 'p0', 'hp', 'lux'):
        pa, oa = arm.evaluate_arm(q, k, v, groups, range(3), mode)
        assert arm.metrics(p, pa, out, oa)['kl'] < 1e-6
    drop = arm.evaluate_arm(q, k, v, groups, [1], 'drop')
    for mode in ('p0', 'hp'):
        approx = arm.evaluate_arm(q, k, v, groups, [1], mode)
        assert arm.metrics(p, *[approx[0], out, approx[1]])['kl'] < arm.metrics(p, drop[0], out, drop[1])['kl']


def test_e2e_synthetic_capture_cli(tmp_path):
    rng = np.random.default_rng(7)
    t, nq, hq, hkv, d, layers = 512, 4, 4, 2, 16, (3, 7)
    for case in ('p0', 'p1'):
        root = tmp_path / 'dumps' / f'dump_32k_{case}'
        root.mkdir(parents=True)
        (root / 'meta.json').write_text(json.dumps({'T': t, 'NQ': nq, 'n_head_q': hq, 'n_head_kv': hkv,
                                                    'head_dim': d, 'dtype': 'f16', 'layers': list(layers)}))
        for layer in layers:
            for kind, n, h in (('q', nq, hq), ('k', t, hkv), ('v', t, hkv)):
                rng.normal(size=(n, h, d)).astype('<f2').tofile(root / f'{kind}_{layer}.bin')
    out = tmp_path / 'r.json'
    res = subprocess.run([sys.executable, str(Path(arm.__file__)), '--dump-dir', str(tmp_path / 'dumps'),
                          '--out', str(out), '--layers', '3,7', '--local', '32', '--max-queries', '2'],
                         check=True, capture_output=True, text=True)
    r = json.loads(out.read_text())
    assert res.stdout.strip() == r['verdict'] in ('GO', 'DROP')
    assert len(r['per_layer']) == 2
    assert set(r['mean']) == {'hard_prune', 'lux', 'birch_drop', 'birch_p0', 'birch_hp'}
    for a, m in r['mean'].items():
        assert m['kl'] >= 0 and 0 < m['byte_ratio'] <= 0.12 and math.isfinite(m['rel_l2'])
    assert 'kl_reduction_vs_hard_prune' in r['mean']['birch_hp']
    assert 'extra_byte_overhead' in r['mean']['birch_hp']


def test_workers_2_matches_workers_1_bit_exact(tmp_path):
    rng = np.random.default_rng(11)
    t, nq, hq, hkv, d, layers = 512, 4, 4, 2, 16, (3, 7)
    for case in ('p0', 'p1'):
        root = tmp_path / 'dumps' / f'dump_32k_{case}'
        root.mkdir(parents=True)
        (root / 'meta.json').write_text(json.dumps({'T': t, 'NQ': nq, 'n_head_q': hq, 'n_head_kv': hkv,
                                                    'head_dim': d, 'dtype': 'f16', 'layers': list(layers)}))
        for layer in layers:
            for kind, n, h in (('q', nq, hq), ('k', t, hkv), ('v', t, hkv)):
                rng.normal(size=(n, h, d)).astype('<f2').tofile(root / f'{kind}_{layer}.bin')
    outs = {}
    for w in (1, 2):
        out = tmp_path / f'r{w}.json'
        arm.main(['--dump-dir', str(tmp_path / 'dumps'), '--out', str(out), '--layers', '3,7',
                  '--local', '32', '--max-queries', '2', '--workers', str(w)])
        r = json.loads(out.read_text())
        r['config'].pop('workers')
        r['config'].pop('out')
        outs[w] = r
    assert outs[1] == outs[2]
