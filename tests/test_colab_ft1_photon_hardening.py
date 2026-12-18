import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/colab_prep'))
import colab_df2_ft1_qwen4_realign as ft  # noqa: E402
import colab_photon_kv_compressor_27b as photon  # noqa: E402


def test_runtime_metadata():
    for module in (ft, photon):
        runtime = json.loads(module.MANIFEST.read_text())['runtime']
        assert runtime['eos_stop_ids'] == module.EOS_STOP_IDS == [248046, 248044]
        assert runtime['transformers'] == 'transformers>=5.27.1'
        assert runtime['qwen4_moe_ngram_offload']['device'] == 'cpu'


def test_ft1_trace_gate_and_adapter(tmp_path, monkeypatch, capsys):
    trace = tmp_path / 'trace.json'
    trace.write_text('{}')
    data = tmp_path / 'data.json'
    data.write_text('{}')
    args = ['--data-manifest', str(data), '--total-steps', '1', '--trace-manifest', str(trace),
            '--trace-manifest-sha256', '0' * 64, '--drive-root', str(tmp_path / 'run')]
    monkeypatch.setattr(ft.cc, 'require_colab', lambda: 'gpu')
    with pytest.raises(ft.cc.GateError, match='SHA-256 mismatch'):
        ft.main(args)
    args[-3] = hashlib.sha256(trace.read_bytes()).hexdigest()
    class Adapter:
        def train_step(self):
            return {'loss': 0, 'epoch': 0}
    def load(spec, **kwargs):
        assert spec == ft.DEFAULT_TRAINER
        assert kwargs['data_manifest'] == str(data) and kwargs['total_steps'] == 1
        return Adapter()
    monkeypatch.setattr(ft.cc, 'load_adapter', load)
    def run(adapter, *args, **kwargs):
        adapter.train_step()
        return 'BUDGET_STOP'
    monkeypatch.setattr(ft.cc, 'run_session', run)
    assert ft.main(args) == 0
    assert '[heartbeat]' in capsys.readouterr().out


def test_photon_explicit_modes():
    with pytest.raises(photon.cc.GateError, match='--smoke'):
        photon.main([])
    with pytest.raises(photon.cc.GateError, match='full run'):
        photon.main(['--mode', 'full'])
    assert photon.parse_args(['--allow-legacy-27b']).allow_legacy_27b_full
    with pytest.raises(photon.cc.GateError, match='cannot authorize'):
        photon.main(['--mode', 'full', '--smoke'])
