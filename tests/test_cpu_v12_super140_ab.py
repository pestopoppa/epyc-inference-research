import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super140_ab as h  # noqa: E402


def test_defaults():
    args = h.parse_args([])
    assert args.port == 18496 and 18400 <= args.port <= 18499
    assert args.models == ['ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4']
    assert args.depths == [0, 8192] and args.threads_draft == 12


@pytest.mark.parametrize('port', ['18399', '18500', '18496x'])
def test_port_band(port):
    with pytest.raises(SystemExit):
        h.parse_args(['--port', port])


def test_s140_flags():
    assert len(h.S140_FLAGS) == 13 and len(set(h.S140_FLAGS)) == 13
    assert not set(h.S140_FLAGS) & set(h.S131_CORE)


def test_delta_ablation_arm():
    full, core = h.make_env({}, 'super140_all'), h.make_env({}, 'super131_core')
    assert {k for k in h.ENV_KEYS if full[k] != core[k]} == set(h.S140_FLAGS)
    assert all(full[k] == '1' for k in h.S140_FLAGS)
    assert all(core[k] == '0' for k in h.S140_FLAGS)
    assert full[h.GRAPH_CACHE] == core[h.GRAPH_CACHE] == '4'
    assert all(full[k] in ('1', '4') for k in h.S131_CORE)
    assert full['HIP_VISIBLE_DEVICES'] == '-1'


def test_super140_delta_arm_and_baseline():
    d = h.make_env({}, 'super140_delta')
    assert all(d[k] == '1' for k in h.S140_FLAGS)
    assert all(d[k] == '0' for k in h.S131_CORE)
    base = h.make_env({}, 'baseline_off')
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
    assert cmd[cmd.index('-td') + 1] == '12' and cmd[cmd.index('--port') + 1] == '18496'
    assert cmd[cmd.index('--spec-draft-n-max') + 1] == str(dmax)


def test_dry_run(capsys, monkeypatch):
    monkeypatch.setattr(h, 'check_binary', lambda p: None)
    assert h.main(['--dry-run', '--spec-check', '--td', '12']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['chain'] == 32 and r['port'] == 18496 and r['harness'] == 'super140_ab'
    assert len(r['cases']) == 5 * 2 * 2
    assert 'super140_delta' in r['cases']['ds41f:f16:0']['arms']
    assert set(r['spec_check']['cases']) == {f'{k}:{d}' for k in ('f16', 'q8_0') for d in (2, 3, 4)}
