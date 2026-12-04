import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super145_parity as p  # noqa: E402

FIVE = ['ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4']


def run(capsys, *argv):
    assert p.main(['--dry-run', *argv]) == 0
    return json.loads(capsys.readouterr().out)


def test_defaults(capsys):
    r = run(capsys)
    assert r['chain'] == 33 and r['port'] == 18498 and r['kv_type'] == 'q8_0'
    assert r['n_predict'] == 32 and list(r['models']) == FIVE and not r['include_w51']


def test_flags_on_and_baseline_off(capsys):
    r = run(capsys)
    on = r['models']['ds41f']['arms'][p.ARM]['env']
    off = r['models']['ds41f']['arms']['baseline']['env']
    for k in p.SUPER140_FLAGS:
        assert on[k] == ('4' if k == p.GRAPH_CACHE else '1') and off[k] == '0'
    assert all(on[k] == '0' for k in p.W51_FLAGS)
    assert on['OMP_NUM_THREADS'] == '48' and on['HIP_VISIBLE_DEVICES'] == '-1'
    cmd = r['models']['ds41f']['arms'][p.ARM]['command']
    assert cmd[cmd.index('-t') + 1] == '48' and cmd[cmd.index('-ctk') + 1] == 'q8_0'


def test_include_w51(capsys):
    r = run(capsys, '--include-w51')
    on = r['models']['qwen38_27b']['arms'][p.ARM]['env']
    off = r['models']['qwen38_27b']['arms']['baseline']['env']
    assert all(on[k] == '1' and off[k] == '0' for k in p.W51_FLAGS)


@pytest.mark.parametrize('argv', [['--port', '18399'], ['--port', '18500'], ['--n-predict', '0'],
                                  ['--max-logprob-diff', 'nan'], ['--models', 'ds41f', 'ds41f']])
def test_rejects(argv):
    with pytest.raises(SystemExit):
        p.main(['--dry-run', *argv])


def test_out_file(tmp_path, capsys):
    out = tmp_path / 'r.json'
    assert p.main(['--dry-run', '--models', 'ds41f', '--out', str(out)]) == 0
    assert json.loads(out.read_text())['models'].keys() == {'ds41f'}


def test_matches_super140_all(capsys):
    on = run(capsys)['models']['ds41f']['arms'][p.ARM]['env']
    ref = p.s140.make_env({}, 'super140_all')
    assert all(on[k] == ref[k] for k in p.s140.ENV_KEYS)
    assert len(p.W51_FLAGS) == 8 and 'LLAMA_BPE_WORD_CACHE' in p.W51_FLAGS
