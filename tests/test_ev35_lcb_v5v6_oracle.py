import base64
import json
import pickle
import zlib

import pytest

from scripts.benchmark.ev35_lcb_v5v6_oracle import decode_cases, oracle_controls, selected_row


def cases(kind='stdin'):
    return [{'input': '1', 'output': '1', 'testtype': kind}]


def row():
    return {'difficulty': 'hard', 'contest_date': '2024-04-01T00:00:00',
            'question_id': 'a', 'question_title': 'A', 'starter_code': '',
            'public_test_cases': json.dumps(cases()),
            'private_test_cases': base64.b64encode(zlib.compress(
                pickle.dumps(json.dumps(cases()), protocol=4))).decode()}


def test_filter():
    r = row()
    assert selected_row(r) == ('stdin', 1, 1)
    assert selected_row({**r, 'contest_date': '2024-03-31'}) is None
    assert selected_row({**r, 'difficulty': 'medium'}) is None


def test_decode():
    r = row()
    assert decode_cases(r['public_test_cases']) == cases()
    assert decode_cases(r['private_test_cases'], private=True) == cases()
    assert decode_cases(json.dumps(cases()), private=True) == cases()
    functional = {**r, 'starter_code': 'class Solution: pass',
                  'metadata': json.dumps({'func_name': 'f'}),
                  'public_test_cases': json.dumps(cases('functional')),
                  'private_test_cases': json.dumps(cases('functional'))}
    assert selected_row(functional) == ('functional', 1, 1)


@pytest.mark.parametrize('change', [
    {'question_id': ''}, {'contest_date': 'bad'}, {'starter_code': None},
    {'public_test_cases': 'bad'}, {'private_test_cases': 'bad'},
    {'private_test_cases': '[]'},
    {'public_test_cases': json.dumps([{'input': 'x', 'output': 'y'}])},
])
def test_malformed(change):
    with pytest.raises(ValueError):
        selected_row({**row(), **change})


def test_reject_executable_pickle():
    payload = base64.b64encode(zlib.compress(pickle.dumps([1], protocol=4))).decode()
    with pytest.raises(ValueError):
        decode_cases(payload, private=True)


def test_controls():
    result = oracle_controls()
    assert result['stdin_positive'] and result['functional_positive']
    assert result['stdin_negative_rejected'] and result['functional_negative_rejected']
    assert result['false_positive_rate'] == 0
