import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path('scripts/benchmark/ak_offline_backup_census.py')
spec = importlib.util.spec_from_file_location('backup_census', SCRIPT)
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)


@pytest.fixture(scope='module')
def report():
    return census.census()


def test_manifest_integrity(report):
    paths = [x['path'] for x in report['manifest']]
    assert len(paths) == len(set(paths)) >= 20
    for entry in report['manifest']:
        text = census.read(entry['path'], entry['git_commit'], entry['sha256'])
        assert hashlib.sha256(text.encode()).hexdigest() == entry['sha256']
        assert entry['timestamp']
    entry = report['manifest'][0]
    with pytest.raises(ValueError, match='hash mismatch'):
        census.read(entry['path'], entry['git_commit'], '0' * 64)


def test_outcomes(report):
    rows = report['outcomes']
    assert sum(x['outcome'] != 'unseen_missing' for x in rows) >= 50
    assert len({(x['source'], x['candidate']) for x in rows}) == len(rows)
    assert set(report['failure_breakdown']) == set(census.MODES)
    assert sum(report['failure_breakdown'].values()) == len(rows)


def test_chronological_holdout(report):
    train = [x for x in report['manifest'] if x['split'] == 'train']
    holdout = [x for x in report['manifest'] if x['split'] == 'holdout']
    assert train and holdout
    assert {x['path'] for x in train}.isdisjoint(x['path'] for x in holdout)
    assert max(x['timestamp'][:10] for x in train) < min(x['timestamp'][:10] for x in holdout)


def test_unseen_is_explicit(report):
    outcomes = {x['candidate']: x['outcome'] for x in report['outcomes']}
    assert outcomes['33S-v2'] == 'unseen_missing'
    rescue = report['backup_rescue']
    assert rescue['unseen_missing'] > 0
    assert rescue['bisected'] + rescue['unseen_missing'] == len(rescue['composites'])
    assert rescue['lower_bound'] <= rescue['upper_bound'] <= 1


def test_false_prune_counts(report):
    result = report['false_prune']
    assert result['denominator'] == len(result['pairs'])
    assert result['numerator'] == sum(x['flipped_to_keep'] for x in result['pairs'])
    assert result['denominator'] == (result['same_implementation']['denominator']
                                     + result['revised_implementation']['denominator'])


def test_threshold(report):
    assert census.verdict(None) == 'DROP'
    assert census.verdict(0.0999, measured=0.5) == 'DROP'
    assert census.verdict(0.5) == 'DROP'
    assert census.verdict(0.5, measured=0.0999) == 'DROP'
    assert census.verdict(0.10, measured=0.10) == 'GO'
    savings = report['slot_savings']
    assert savings['upper_bound'] == savings['followup_slots'] / savings['total_slots']
    assert report['verdict'] == census.verdict(savings['upper_bound'], savings['measured'])


def test_receipt_reproducibility(report):
    assert json.loads(census.OUTPUT.read_text()) == report
