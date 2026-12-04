"""Mock-only tests for Super-155..230 harness hardening (never launches llama-server/bench)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import cpu_v12_super_server_safe as safe  # noqa: E402
import ds41_super_flagship_parity as flagship  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'cpu_v12_{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VERSIONS = (155, 165, 210, 225, 230)
AB = {v: _load(f'super{v}_ab') for v in VERSIONS}
PAR = {v: _load(f'super{v}_parity') for v in VERSIONS}
ab, parity = AB[230], PAR[230]
S230 = '''LLAMA_KV_POS_GATHER_HOST_DIRECT LLAMA_W64_NGRAM_FAST GGML_CPU_W66_FA_OPT LLAMA_SERVER_FAST_SSE_DELTA
LLAMA_SERVER_W65_CONTROL_SCAN_SIMD LLAMA_W65_SCHEMA_ASCII_SCAN GGML_CPU_W65_SET_ROWS_F16_DIRECT
MTMD_CPU_AUDIO_FFT_MEL_FAST MTMD_CPU_IMAGE_RESIZE_NORM_FAST LLAMA_W69_JINJA_FAST GGML_CPU_W69_TRI_RUNS
GGML_CPU_W69_NVFP4_QUANT_SIMD GGML_IQK_Q23K_R4_ZMM GGML_IQK_IQ45K_R4_ZMM GGML_BACKEND_SCHED_CPU_FAST
LLAMA_CPU_SCHED_OUTPUT_FAST GGML_IQK_LEGACY_R_DECODE_ZMM LLAMA_W69_PEG_INCREMENTAL_PARSE GGML_IQK_IQ4KSR4_ZMM
GGML_CPU_W69_IQ4_INDEX_SIMD GGML_IQK_IQ23K_R4_ZMM GGML_IQK_IQ1_R4_ZMM GGML_IQK_KT_ZMM'''.split()


def assert_safe(cmd):
    for opt in ('-np', '--kv-unified', '--fit'):
        assert cmd.count(opt) == 1, (opt, cmd)
    assert cmd[cmd.index('-np') + 1] == '1' and cmd[cmd.index('--fit') + 1] == 'off'
    assert '--parallel' not in cmd and '--no-kv-unified' not in cmd


# --- shared safety helper -------------------------------------------------
def test_harden_replaces_conflicting_options():
    cmd = safe.harden_server_cmd(['srv', '-np', '4', '--no-kv-unified', '--fit', 'on', '--parallel', '2', '-c', '8'])
    assert_safe(cmd)
    assert cmd[:3] == ['srv', '-c', '8']


def test_bench_skip_reason():
    assert safe.bench_skip_reason('ds41f', 0) is None
    assert 'GGML_ASSERT' in safe.bench_skip_reason('ds41f', 8192)['reason']
    assert safe.bench_skip_reason('qwen38_27b', 8192) is None


@pytest.mark.parametrize('v', VERSIONS)
def test_every_server_command_is_safe(v):
    assert_safe(AB[v].spec_cmd(12, 'q8_0', 3, AB[v].DEFAULT_PORT))
    assert_safe(PAR[v].command(AB[v].SERVER, '/m.gguf', PAR[v].DEFAULT_PORT, 'f16'))


# --- super230 definitions -------------------------------------------------
def test_super230_constants_and_arms():
    assert ab.DEFAULT_PORT == 18495 and parity.DEFAULT_PORT == 18497
    assert ab.S230_FLAGS == tuple(S230) and len(set(S230)) == 23
    assert ab.ARMS == ('baseline_off', 'super230_all', 'super225_core')
    assert set(AB[225].NEW_FLAGS) <= set(ab.NEW_FLAGS) and set(S230) <= set(ab.NEW_FLAGS)
    on = lambda env: {k for k in ab.NEW_FLAGS if env[k] != '0'}  # noqa: E731
    assert on(ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), 'baseline_off')) == set()
    assert on(ab.make_env({}, 'super225_core')) == set(AB[225].NEW_FLAGS)
    assert on(ab.make_env({}, 'super230_all')) == set(ab.NEW_FLAGS)
    assert on(parity.make_env({}, True)) == set(ab.NEW_FLAGS)
    assert on(parity.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), False)) == set()
    with pytest.raises(ValueError):
        ab.make_env({}, 'super225_all')


@pytest.mark.parametrize('v', VERSIONS)
def test_dry_run_skips_ds41f_depth(v, tmp_path):
    out = tmp_path / 'r.json'
    assert AB[v].main(['--dry-run', '--spec-check', '--trials', '1', '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert len(r['cases']) == 20 and r['failed_cases'] == []
    skipped = {k for k, c in r['cases'].items() if 'skipped' in c}
    assert skipped == {'ds41f:f16:8192', 'ds41f:q8_0:8192'}
    assert r['cases']['ds41f:f16:0']['arms'] and r['cases']['qwen38_27b:f16:8192']['arms']
    for case in r['spec_check']['cases'].values():
        for item in case['arms'].values():
            assert_safe(item['command'])


# --- mocked live loop: one failure must not abort the suite ---------------
def _patch_live(monkeypatch, mod, fail_key):
    calls = []

    def fake_run(cmd, env=None, **kw):
        model = cmd[cmd.index('-m') + 1]
        depth = cmd[cmd.index('-d') + 1] if '-d' in cmd else '0'
        calls.append((model, depth))
        if (model, depth) == fail_key:
            return SimpleNamespace(returncode=134, stdout='', stderr='GGML_ASSERT boom')
        return SimpleNamespace(returncode=0, stdout='ok', stderr='')

    monkeypatch.setattr(mod.subprocess, 'run', fake_run)
    monkeypatch.setattr(mod, 'check_binary', lambda p: None)
    monkeypatch.setattr(mod, 'parse_bench', lambda out, suite, depth: {'tg': 1.0})
    monkeypatch.setattr(mod, 'compare', lambda a, b: {'ok': True})
    monkeypatch.setattr(mod.Path, 'is_file', lambda self: True)
    monkeypatch.setattr(subprocess, 'Popen', None)  # any real server launch would explode
    return calls


@pytest.mark.parametrize('v', VERSIONS)
def test_live_mock_continues_after_failure(v, monkeypatch, tmp_path):
    mod = AB[v]
    qwen = mod.MODELS['qwen38_27b'][0]
    calls = _patch_live(monkeypatch, mod, (qwen, '0'))
    out = tmp_path / 'r.json'
    rc = mod.main(['--trials', '1', '--kv-types', 'q8_0', '--out', str(out)])
    r = json.loads(out.read_text())
    assert rc == 4 and r['failed_cases'] == ['qwen38_27b:q8_0:0']
    assert 'GGML_ASSERT' in r['cases']['qwen38_27b:q8_0:0']['arms']['baseline_off']['error']
    assert (mod.MODELS['ds41f'][0], '8192') not in calls
    assert 'skipped' in r['cases']['ds41f:q8_0:8192']
    assert r['cases']['ds41f:q8_0:0']['comparison']
    assert all(r['cases'][f'{m}:q8_0:{d}']['comparison']
               for m in mod.MODELS if m not in ('ds41f', 'qwen38_27b') for d in (0, 8192))


def test_live_mock_all_pass(monkeypatch, tmp_path):
    _patch_live(monkeypatch, ab, None)
    assert ab.main(['--trials', '1', '--out', str(tmp_path / 'r.json')]) == 0


# --- logprob parsing against current llama-server /completion schema ------
def _resp(steps):
    return {'tokens': [7] * len(steps), 'content': 'x', 'completion_probabilities': steps}


@pytest.mark.parametrize('step', [
    {'id': 7, 'token': 'a', 'logprob': -0.1, 'top_logprobs': [{'id': 7, 'token': 'a', 'logprob': -0.1}]},
    {'id': 7, 'token': 'a', 'prob': 0.9, 'top_probs': [{'id': 7, 'token': 'a', 'prob': 0.9}]},
    {'probs': [{'id': 7, 'prob': 0.9}]},
    {'id': 7, 'logprob': -0.1},
    {'id': 7, 'logprob': -0.1, 'top_logprobs': []},
])
def test_extract_schemas(step):
    out = flagship.extract(_resp([step, step]))
    assert out['top1_ids'] == [7, 7] and all(x < 0 for x in out['top1_logprobs'])


@pytest.mark.parametrize('step', [{}, {'top_logprobs': []}, {'id': 'x', 'logprob': -1}, 3])
def test_extract_rejects(step):
    with pytest.raises(ValueError):
        flagship.extract(_resp([step]))


@pytest.mark.parametrize('v', VERSIONS)
def test_parity_mock_run(v, monkeypatch, capsys):
    mod = PAR[v]
    seen = []
    resp = _resp([{'id': 7, 'logprob': -0.2, 'top_logprobs': [{'id': 7, 'logprob': -0.2}]}] * 3)

    def fake_run_arm(cmd, env, port, prompts, n_predict):
        assert_safe(cmd)
        seen.append(cmd)
        return [flagship.extract(resp) for _ in prompts]

    monkeypatch.setattr(mod, 'run_arm', fake_run_arm)
    monkeypatch.setattr(mod, 'check_binary', lambda p: None)
    monkeypatch.setattr(mod.Path, 'is_file', lambda self: True)
    assert mod.main(['--models', 'ds41f', 'qwen38_27b']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['comparison']['verdict'] == 'PASS' and len(seen) == 4


def test_checkpoint_survives_later_exception(monkeypatch, tmp_path):
    _patch_live(monkeypatch, ab, None)
    calls = iter([SimpleNamespace(returncode=0, stdout='ok', stderr='')] * 3)

    def run(*args, **kwargs):
        try:
            return next(calls)
        except StopIteration:
            raise RuntimeError('later failure')

    monkeypatch.setattr(ab.subprocess, 'run', run)
    out = tmp_path / 'receipt.json'
    assert ab.main(['--models', 'qwen38_27b', '--kv-types', 'f16', '--depths', '0', '1',
                    '--nodes', '1,2,3', '--out', str(out)]) == 1
    receipt = json.loads(out.read_text())
    assert list(receipt['cases']) == ['qwen38_27b:f16:0']
    assert receipt['nodes'] == '1,2,3'
    assert '--interleave=1,2,3' in receipt['cases']['qwen38_27b:f16:0']['arms']['baseline_off']['command']


def test_spec_start_failure_is_recorded(monkeypatch, tmp_path):
    _patch_live(monkeypatch, ab, None)
    monkeypatch.setattr(ab.subprocess, 'Popen', lambda *a, **k: (_ for _ in ()).throw(OSError('startup failed')))
    out = tmp_path / 'receipt.json'
    assert ab.main(['--models', 'ds41f', '--depths', '0', '--kv-types', 'f16', '--spec-check',
                    '--out', str(out)]) == 4
    receipt = json.loads(out.read_text())
    assert receipt['cases']['ds41f:f16:0']['comparison']
    assert all('startup failed' in item['error'] for case in receipt['spec_check']['cases'].values()
               for item in case['arms'].values())
