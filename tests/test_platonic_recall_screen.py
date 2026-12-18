import json
import re
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import platonic_recall_screen as screen


def test_dataset_and_prompts():
    data = screen.build_frozen_disjoint_dataset()
    assert screen.validate_disjoint_splits(data)
    assert len(data['cal']) == len(data['eval']) == 200
    fact = data['eval'][0]
    assert len(screen.format_chat_prompt(fact)) == 1
    assert len(screen.format_chat_prompt(fact, data['eval'][1:4])) == 7
    with pytest.raises(ValueError):
        screen.format_chat_prompt(fact, data['cal'][:3])
    data['eval'][0]['subject'] = data['cal'][0]['subject']
    with pytest.raises(ValueError):
        screen.validate_disjoint_splits(data)


def test_fit_and_controls():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(200, 8)).astype(np.float32)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    b = a @ q.astype(np.float32).T + 2
    fit = screen.fit_procrustes_rotation(a, b, correct=np.ones(200, bool))
    assert fit['R'].dtype == np.float32
    np.testing.assert_allclose(fit['R'].T @ fit['R'], np.eye(8), atol=1e-5)
    np.testing.assert_allclose(screen.apply_procrustes_patch(a, fit), b, atol=1e-5)
    assert screen.fit_procrustes_rotation(a, b, rank=4)['R'].shape == (8, 8)
    assert screen.fit_procrustes_rotation(a, b, scale='norm_ratio')['scale'] > 0


def good_outputs():
    base = np.array([0] * 100 + [1] * 100)
    return {name: (np.ones(200) if name in ('chat_3shot', 'full_rotation') else base.copy()) for name in screen.CONTROLS}


def test_statistics_and_gates():
    out = good_outputs()
    result = screen.evaluate_screen_controls(out, rare=np.ones(200, bool), unique=np.ones(200, bool), full_answer=out, identity_max_abs_diff=0)
    assert result['passed'] and set(result['controls']) == set(screen.CONTROLS)
    assert result['controls']['full_rotation']['rescues'] == 100
    assert result['controls']['full_rotation']['corruptions'] == 0
    assert result['controls']['full_rotation']['full_answer_first_token_agreement'] == 1
    assert screen.exact_mcnemar_test([0, 0, 1], [1, 1, 1])['p_value'] == 0.5
    assert screen.paired_bootstrap_ci([0, 0], [1, 1]) == (1, 1)
    assert screen.paired_bootstrap_ci([0, 1], [1, 1]) == screen.paired_bootstrap_ci([0, 1], [1, 1])
    assert 'identity_mismatch' in screen.evaluate_screen_controls(out, identity_max_abs_diff=1e-6)['stop_reasons']
    out['chat_3shot'] = out['chat_0shot']
    out['full_rotation'] = out['chat_0shot']
    reasons = screen.evaluate_screen_controls(out, identity_max_abs_diff=0)['stop_reasons']
    assert 'no_positive_icl_headroom' in reasons and 'held_out_non_improvement' in reasons
    out['identity'] = out['identity'].astype(float)
    out['identity'][0] = np.nan
    assert not screen.evaluate_screen_controls(out, identity_max_abs_diff=0)['passed']


def test_cost_and_preflight():
    assert screen.estimate_llamacpp_matrix_patch_cost()['adapter_add_1d_audited']
    assert screen.estimate_llamacpp_matrix_patch_cost()['matrix_f32_mib'] == 64
    for lb, live in [(0, True), (-1, True), (1, False), (float('nan'), True)]:
        assert screen.estimate_llamacpp_matrix_patch_cost(live_full_rotation_lower_ci_pp=lb, real_model_activations=live)['status'] == 'NOT_COSTED_GATE_NOT_MET'
    assert screen.estimate_llamacpp_matrix_patch_cost(live_full_rotation_lower_ci_pp=1, real_model_activations=True)['status'] == 'ELIGIBLE_FOR_COSTING'
    assert screen.build_eligibility_preflight()['colab_g4h_spent'] == 0


def test_reference():
    result = screen.run_isolated_reference_parity()
    assert result['earlier_token_max_abs_diff'] == result['hook_max_abs_diff'] == result['identity_logit_max_abs_diff'] == 0
    assert result['orthogonality_max_abs_diff'] < 1e-5
    assert result['full_rotation_ci'][0] > 0
    assert result['full_hits'] > max(result['shuffled_hits'], result['mean_shift_hits'])
    assert result['micro_fit_under_one_second']


def test_artifacts_and_pii():
    files = [Path(screen.__file__), Path(__file__), Path('data/s2-dec18-intake-20261218/COLAB-PLATONIC-RECALL-SCREEN-1.json'), Path('data/s2-dec18-intake-20261218/COLAB-PLATONIC-RECALL-ELIGIBILITY-PREFLIGHT.md')]
    for path in files:
        assert not re.search(r'\d{12,19}', path.read_text())
    data = json.loads(files[2].read_text())
    assert data['preflight']['colab_g4h_spent'] == 0
    assert data['preflight']['live_model_screen_status'] == screen.LIVE_STATUS
