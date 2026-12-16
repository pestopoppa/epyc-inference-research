import base64
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('corpus', ROOT / 'scripts/analysis/hip_pr_bench_corpus.py')
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)
MANIFEST = ROOT / 'data/2026-12-16/AMD-UP-HIP-PR-BENCH-CORPUS-1.json'


def test_frozen_manifest_and_real_git():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest['fingerprint']['gpu_arch'] == 'gfx90a'
    assert 'declined' in manifest['runner']
    assert manifest['accounting']['total'] >= 5
    assert manifest['accounting']['extraction_failures'] == 0
    assert manifest['accounting']['validation_failures'] == 0
    assert manifest['accounting']['execution_not_run'] == len(manifest['tasks'])
    for task in manifest['tasks']:
        patch = base64.b64decode(task['gold_diff_base64'])
        assert corpus.digest(patch) == task['diff_sha256']
        assert corpus.git(corpus.REPO, 'rev-parse', task['commit_sha'] + '^').decode().strip() == task['parent_sha']
        assert corpus.git(corpus.REPO, 'diff', '--binary', '--full-index', task['parent_sha'], task['commit_sha'], '--') == patch
        assert task['pr_number'] and task['touched_files']
        assert task['validation']['parity'] == 'not_run'


def test_paired_validation():
    task = json.loads(MANIFEST.read_text())['tasks'][0]
    gold = base64.b64decode(task['gold_diff_base64'])
    result = corpus.validate_pair(corpus.REPO, task, gold)
    assert (result['diff'], result['syntax'], result['parity']) == ('pass', 'pass', 'not_run')
    bad = corpus.validate_pair(corpus.REPO, task, b'broken')
    assert bad['diff'] == 'fail' and bad['syntax'] == 'fail' and bad['errors']
    corrupted = dict(task, diff_sha256='0' * 64)
    assert corpus.validate_pair(corpus.REPO, corrupted, gold)['errors']


def test_isolation_guards():
    rows = [{'input_id': 'a', 'output_id': 'x', 'output_cached': False},
            {'input_id': 'b', 'output_id': 'y', 'output_cached': False}]
    assert not corpus.isolation_guard(rows, 'cold', [True, True])
    assert not corpus.isolation_guard(rows, 'warm', [False, False])
    assert corpus.isolation_guard(rows, 'cold', [True, False])
    assert corpus.isolation_guard(rows, 'warm', [True, False])
    assert corpus.isolation_guard([rows[0], rows[0]], 'warm', [])
    assert corpus.isolation_guard([rows[0], dict(rows[1], output_cached=True)], 'warm', [])


def test_failure_and_regression_retention():
    manifest = corpus.mine(corpus.REPO, {'invalid-ref-xyz': 'missing', '8e821c729': 'prefix'})
    assert len(manifest['tasks']) == 2
    assert manifest['tasks'][0]['error']
    assert manifest['accounting']['extraction_failures'] == 1
    assert manifest['accounting']['regression_unknown'] == 2
    manifest['tasks'][1]['validation']['regression'] = True
    assert corpus.account(manifest['tasks'])['regressions'] == 1
