import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    'opt_ab', Path(__file__).resolve().parents[1] / 'scripts/ds41_opt15_opt16_ab.py'
)
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)


def rows(suite):
    return [{'n_prompt': n, 'n_gen': 0, 'avg_ts': 10.0} for n in suite['prompts']] + [
        {'n_prompt': 0, 'n_gen': suite['generation'], 'avg_ts': 5.0}]


def test_defaults_dry_run(capsys):
    assert ab.main(['--dry-run']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['binary'] == ab.BINARY
    assert receipt['trials'] == 2
    assert set(receipt['suites']) == set(ab.SUITES)


def test_cli_selection_and_output(tmp_path):
    out = tmp_path / 'receipt.json'
    assert ab.main(['--dry-run', '--suites', 'opt16_qwen38', '--trials', '3',
                    '--binary', 'bench', '--qwen38-model', 'model', '--out', str(out)]) == 0
    data = json.loads(out.read_text())
    assert list(data['suites']) == ['opt16_qwen38']
    assert data['suites']['opt16_qwen38']['model'] == 'model'
    assert data['trials'] == 3


@pytest.mark.parametrize('args', [['--trials', '0'], ['--suites', 'bad'],
                                  ['--suites', 'opt15_ds41f', 'opt15_ds41f']])
def test_bad_cli(args):
    with pytest.raises(SystemExit) as exc:
        ab.main(args)
    assert exc.value.code == 2


def test_environment_cleans_and_sets_flags():
    suite = ab.SUITES['opt15_ds41f']
    env = ab.make_env({'GGML_CPU_GDN_CONV_T4': '1', 'OMP_NUM_THREADS': '9', 'OTHER': 'x'},
                      suite, 'arm1_engram_fwht')
    assert env['OTHER'] == 'x'
    assert 'GGML_CPU_GDN_CONV_T4' not in env
    assert env['GGML_IQK_MXFP4_PRIV_QUANT'] == '1'
    assert env['GGML_CPU_ENGRAM_AVX512'] == env['GGML_CPU_FWHT_AVX512'] == '1'
    assert env['HIP_VISIBLE_DEVICES'] == '-1' and env['OMP_NUM_THREADS'] == '48'


def test_qwen_arms():
    suite = ab.SUITES['opt16_qwen38']
    for arm, value in [('arm0_off', '0'), ('arm1_gdn_t4', '1')]:
        env = ab.make_env({}, suite, arm)
        assert env['GGML_CPU_GDN_CONV_L2_FUSE'] == '1'
        assert env['GGML_CPU_GDN_CONV_T4'] == value


@pytest.mark.parametrize('name,prompt,gen', [('opt15_ds41f', '512,2048', '128'),
                                             ('opt16_qwen38', '4,512,2048', '64')])
def test_command(name, prompt, gen):
    cmd = ab.bench_cmd('bench', 'model', ab.SUITES[name], 2)
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', 'bench']
    assert cmd[cmd.index('-p') + 1] == prompt
    assert cmd[cmd.index('-n') + 1] == gen
    assert cmd[cmd.index('-fa') + 1] == '1'


@pytest.mark.parametrize('name', list(ab.SUITES))
def test_parse(name):
    suite = ab.SUITES[name]
    result = ab.parse_bench(json.dumps(rows(suite)), suite)
    assert result[f"tg{suite['generation']}"] == 5
    assert all(result[f'pp{n}'] == 10 for n in suite['prompts'])


def test_parse_rejects_missing_duplicate_and_bad_values():
    suite = ab.SUITES['opt15_ds41f']
    good = rows(suite)
    for bad in [good[:-1], good + good[:1], [{**r, 'avg_ts': 0} for r in good], {}]:
        with pytest.raises(ValueError):
            ab.parse_bench(json.dumps(bad), suite)


def test_compare():
    assert ab.compare({'pp4': 8}, {'pp4': 10}) == {
        'pp4': {'speedup': 1.25, 'delta_pct': 25.0}}
    with pytest.raises(ValueError):
        ab.compare({'pp4': 0}, {'pp4': 1})
    with pytest.raises(ValueError):
        ab.compare({'pp4': 1}, {'pp512': 1})


def test_execution_and_receipt(tmp_path, monkeypatch, capsys):
    binary = tmp_path / 'bench'
    model = tmp_path / 'model'
    binary.touch()
    model.touch()
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows(ab.SUITES['opt16_qwen38'])), stderr='')

    monkeypatch.setattr(ab.subprocess, 'run', run)
    assert ab.main(['--binary', str(binary), '--qwen38-model', str(model),
                    '--suites', 'opt16_qwen38']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['suites']['opt16_qwen38']['comparison']['pp4']['speedup'] == 1
    assert len(calls) == 2
    assert calls[1][1]['env']['GGML_CPU_GDN_CONV_T4'] == '1'


def test_subprocess_failure(tmp_path, monkeypatch, capsys):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=7, stdout='', stderr='failed'))
    assert ab.main(['--binary', str(binary), '--ds41-model', str(binary),
                    '--suites', 'opt15_ds41f']) == 1
    assert 'rc=7' in capsys.readouterr().err


def test_missing_file():
    with pytest.raises(SystemExit):
        ab.main(['--binary', '/missing/bench'])
