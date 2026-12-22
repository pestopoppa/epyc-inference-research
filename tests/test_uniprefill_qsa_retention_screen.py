import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/analysis/uniprefill_qsa_retention_screen.py'
SPEC = importlib.util.spec_from_file_location('retention', SCRIPT)
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


def test_readiness_rejects_ids_and_freezes_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, 'TRACE_DIR', tmp_path)
    (tmp_path / 'trace_topk.bin').write_bytes(b'ids')
    assert screen.inspect_qsa_dump_readiness()['status'] == screen.BLOCKED
    np.savez(tmp_path / 'scores.npz', task_id='QSA-GVR-TOPK-1', request_id='r', layer_idx=3, scores=np.zeros((2, 4)))
    result = screen.inspect_qsa_dump_readiness()
    assert len(result['score_dump_manifest']) == 1
    assert result['ids_only_files']
    assert len(result['score_dump_manifest'][0]['sha256'].replace(':', '')) == 64


@pytest.mark.parametrize('p,expected', [(0.98, 16), (0.99, 16)])
def test_retention_math(p, expected):
    values = np.zeros((130, 1024), dtype=np.float32)
    values[:2, 128:] = -100
    result = screen.compute_layer_block_retention(values, p)
    assert result['n_q_actual'] == 128
    assert sum(result['retained_blocks']) == expected
    assert result['retained_blocks'][:2] == [True, True]
    concentrated = np.full((2, 1024), -20, dtype=np.float32)
    concentrated[:, 128:192] = 10
    result = screen.compute_layer_block_retention(concentrated, p)
    assert result['n_q_actual'] == 2
    assert result['retained_token_fraction'] == 3 / 16


def test_missing_invalid_ledger():
    scores = np.zeros((3, 256), dtype=np.float32)
    scores[0, 0] = np.nan
    result = screen.run_retention_screen([{'request_id': 'a', 'layers': {3: scores}}, {'request_id': 'b', 'layers': {}}], (3, 7))
    assert result['n_requests_invalid_or_missing'] == 2
    assert result['summaries']['0.98']['n_total_layer_requests'] == 4
    assert result['gate']['verdict'] == 'BLOCKED_INVALID_OR_MISSING_DATA'
    assert result['layer_results'][0]['thresholds']['0.98']['n_q_invalid'] == 1


def test_gate_and_bound():
    assert screen.decide_uniprefill_gate({'0.98': 0.69, '0.99': 0.7})['verdict'] == 'DROP'
    assert screen.decide_uniprefill_gate({'0.98': 0.69, '0.99': 0.69})['verdict'] == 'BOUND_REPORTED_FOR_GATED_IMPL'
    bound = screen.compute_hybrid_flops_bound(0.5, 3, 40)
    assert bound['skippable_flops_fraction_upper_bound'] == pytest.approx(0.5 * 36 / 40 * 0.75)
    assert bound['hybrid_reference_ttft_128k_speedup'] == 1.68
    assert bound['dense_llama_claim_rejected'] == 2.1
    assert screen.compute_hybrid_flops_bound(0.5, 39)['skippable_flops_fraction_upper_bound'] == 0


def test_artifacts(tmp_path):
    out = tmp_path / 'result.json'
    md = tmp_path / 'result.md'
    subprocess.run([sys.executable, str(SCRIPT), '--dump-dir', str(tmp_path / 'absent'), '--output-json', str(out), '--output-md', str(md)], check=True)
    data = json.loads(out.read_text())
    assert data['real_model_screen']['status'] == screen.BLOCKED
    assert data['colab_g4h_spent'] == 0
    synthetic = data['synthetic_harness_validation']
    assert synthetic['sparse_concentrated']['gate']['verdict'] == 'BOUND_REPORTED_FOR_GATED_IMPL'
    assert synthetic['diffuse_high_retention']['gate']['verdict'] == 'DROP'
    for path in (SCRIPT, Path(__file__), out, md):
        assert not re.search(r'\d{12,19}', path.read_text())


def test_cap_a_layout(tmp_path):
    (tmp_path / 'uniprefill').mkdir()
    for layer in screen.LAYERS:
        np.savez(tmp_path / 'uniprefill' / f'layer_{layer}_32k.npz', scores=np.zeros((128, 1024), dtype=np.float32),
                 task_id='QSA-GVR-TOPK-1', request_id='cap_a_32k', layer_idx=layer)
    out = screen.run_cap_a_screen(tmp_path, ('32k',))['32k']
    assert out['gate']['verdict'] == 'DROP'
    assert out['n_requests_valid'] == 1
    assert 'block_mass' not in out['layer_results'][0]['thresholds']['0.98']
