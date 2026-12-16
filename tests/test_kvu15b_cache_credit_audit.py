import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analysis.kvu15b_cache_credit_audit import audit  # noqa: E402


def record(i, cached, **extra):
    return {'record_id': str(i), 'server': {'port': 8070}, 'role': 'worker',
            'ts_start': f'2026-12-16T00:00:{i:02d}+00:00',
            'kv_admission': {'cache_credited': True, 'cache_credited_tokens': 100,
                             'cache_credit_source': 'fp_history'},
            'timings': {'cache_n': cached}, **extra}


def test_audit_dedup_windows_and_debug(tmp_path):
    rows = [record(1, 100), record(2, 0), record(3, 80), record(4, 100),
            record(5, 0, slots_debug=True)]
    first = tmp_path / 'a.jsonl'
    second = tmp_path / 'b.jsonl'
    first.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    second.write_text(json.dumps(rows[0]) + '\n')
    result = audit([first, second])
    s = result['by_port']['8070']
    assert result['counts']['duplicates'] == 1
    assert result['counts']['slots_debug_excluded'] == 1
    assert (s['credited_calls'], s['miss_count'], s['miss_rate']) == (4, 2, .5)
    assert s['exact_zero_cache_misses'] == 1
    assert s['shortfall_tokens_median'] == 60
    assert [w['miss_rate'] for w in s['windows']] == [.5, .5]
    assert result['by_role']['worker']['miss_count'] == 2


def test_fallback_missing_counter_and_odd_window(tmp_path):
    rows = [record(1, 100), record(2, 0), record(3, 20)]
    rows[0].pop('record_id')
    rows[0]['record_sha256'] = 'sha'
    rows[2]['timings'] = {}
    rows[2]['result'] = {'cached_prompt_tokens': None}
    path = tmp_path / 'calls'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows + [rows[0]]))
    result = audit([path])
    s = result['by_port']['8070']
    assert result['counts']['duplicates'] == 1
    assert s['uncomparable_credited_calls'] == 1
    assert s['miss_rate'] == .5
    assert s['middle_call_omitted'] == 1
    assert [w['credited_calls'] for w in s['windows']] == [1, 1]


def test_cli(tmp_path):
    path = tmp_path / 'calls'
    path.write_text(json.dumps(record(1, 0)) + '\n')
    out, md = tmp_path / 'out.json', tmp_path / 'out.md'
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/kvu15b_cache_credit_audit.py'
    subprocess.run([sys.executable, str(script), str(path), '--json', str(out), '--markdown', str(md)], check=True)
    assert json.loads(out.read_text())['by_port']['8070']['miss_count'] == 1
    assert 'KVU-15b' in md.read_text()
