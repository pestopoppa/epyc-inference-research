import json
from pathlib import Path

import pytest

import run_keepgate_v2 as gate

HERE = Path(__file__).parent
BUDGET = Path('/mnt/raid0/llm/epyc-inference-research/scripts/kernel_rnd/autokernel/directory_code_budget.json')


def rows_of(fault):
    log = HERE / 'selftest' / f'{fault}.log'
    if not log.exists():
        pytest.skip('run selftest.sh first')
    return gate.parse(log.read_text(errors='replace'))


def test_clean_selftest_passes():
    assert gate.judge('none', rows_of('none'), 0) == []


@pytest.mark.parametrize('fault', list(gate.FAULT_TARGETS))
def test_every_seeded_fault_is_caught(fault):
    assert gate.judge(fault, rows_of(fault), 1) == []


def test_eps_has_no_miss():
    breakdown = gate.eps_breakdown(rows_of('eps'))
    assert breakdown.get('neither', 0) == 0
    assert sum(breakdown.values()) == gate.CASES


def test_gate_rejects_defects():
    rows = rows_of('none')
    assert gate.judge('none', rows[:-1], 0)
    assert gate.judge('none', rows, 0, skipped=True)
    assert gate.judge('none', rows, 0, timeout=True)
    assert gate.judge('none', [dict(rows[0], passed=False)] + rows[1:], 0)
    unarmed = [dict(r, guarded=False, poisoned=False) for r in rows]
    assert {'unarmed guard', 'unarmed poison'} <= set(gate.judge('none', unarmed, 0))
    assert gate.judge('zeros', rows, 1)


def test_class_table_is_complete():
    assert {c for c, _, _ in gate.CLASS_TABLE.values()} == {'INT-EXACT', 'FMA-CHAIN', 'FTZ-MULADD', 'TRANSCENDENTAL'}
    assert sum(cover == 'no gate case' for _, cover, _ in gate.CLASS_TABLE.values()) == 9
    for row in rows_of('none'):
        op = 'MUL_MAT[BF16]' if row['op'] == 'MUL_MAT' else row['op']
        if row['probe'] != 'offset_2g':
            assert row['numeric_class'] == gate.CLASS_TABLE[op][0], row


def test_landing_path_is_outside_budgeted_directories():
    if not BUDGET.exists():
        pytest.skip('EIR checkout not present')
    for scope in json.loads(BUDGET.read_text())['ceilings']:
        assert not 'keepgate_k14_v2.py'.startswith(scope.split()[0])
        assert scope.split()[0].endswith('/')


def test_full_gate_requires_p8_runner(tmp_path):
    with pytest.raises(SystemExit):
        gate.main(['--binary', __file__, '--receipt', str(tmp_path / 'r.json')])
