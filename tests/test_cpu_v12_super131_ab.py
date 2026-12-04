import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super131_ab as h  # noqa: E402


def test_defaults():
    args = h.parse_args([])
    assert args.port == 18492 and 18400 <= args.port <= 18499
    assert args.models == ['ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4']
    assert args.depths == [0, 8192] and args.threads_draft == 12 and not args.include_w4448


@pytest.mark.parametrize('port', ['18399', '18500', '18488x'])
def test_port_band(port):
    with pytest.raises(SystemExit):
        h.parse_args(['--port', port])


def test_delta_ablation_arm():
    full, core = h.make_env({}, 'super131_all'), h.make_env({}, 'super113_core')
    diff = {k for k in h.ENV_KEYS if full[k] != core[k]}
    assert diff == set(h.DELTA_FLAGS)
    assert full[h.GRAPH_CACHE] == '4' and core[h.GRAPH_CACHE] == '0'
    for k in ('GGML_CPU_MAMBA2_SCAN_SHARD', 'LLAMA_SERVER_BATCH_STREAM_TOKENS',
              'GGML_CPU_OPT_BACK_AVX512', 'LLAMA_KV_KSHIFT_FAST', 'GGML_CPU_RMS_ROPE_FUSE'):
        assert full[k] == '1'
    assert all(full[k] == '0' for k in h.W4448_FLAGS)
    assert all(full[k] == '1' for k in h.CORE_FLAGS)
    assert full['HIP_VISIBLE_DEVICES'] == '-1'


def test_w4448_and_baseline():
    on = h.make_env({}, 'super131_all', include_w4448=True)
    assert all(on[k] == '1' for k in h.W4448_FLAGS)
    base = h.make_env({}, 'baseline_off', include_w4448=True)
    assert all(base[k] == '0' for k in h.NEW_FLAGS)
    with pytest.raises(ValueError):
        h.make_env({}, 'bad')


@pytest.mark.parametrize('arm', ['super121_only', 'super131_only'])
def test_wave_arms(arm):
    env = h.make_env({}, arm)
    assert all(env[k] in ('1', '4') for k in h.WAVE[arm])


@pytest.mark.parametrize('dmax', [2, 3, 4])
def test_spec_cmd(dmax):
    cmd = h.spec_cmd(12, 'f16', dmax)
    assert cmd[cmd.index('-td') + 1] == '12' and cmd[cmd.index('--port') + 1] == '18492'
    assert cmd[cmd.index('--spec-draft-n-max') + 1] == str(dmax)


def test_dry_run(capsys, monkeypatch):
    monkeypatch.setattr(h, 'check_binary', lambda p: None)
    assert h.main(['--dry-run', '--spec-check', '--td', '12', '--include-w4448']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['chain'] == 30 and r['port'] == 18492 and r['include_w4448']
    assert len(r['cases']) == 5 * 2 * 2
    assert set(r['spec_check']['cases']) == {f'{k}:{d}' for k in ('f16', 'q8_0') for d in (2, 3, 4)}
