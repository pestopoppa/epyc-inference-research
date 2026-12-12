"""Deterministic offline tests; no model, GPU, or filesystem payload access."""
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    'lamq_audit', Path(__file__).resolve().parents[1]
    / 'scripts/benchmark/lamq_qwen4_expert_alloc_audit.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.mark.parametrize('size', [8, 17, 256])
def test_octiles_cover_each_expert_once(size):
    groups = audit.octiles(np.arange(size))
    assert len(groups) == 8
    assert sorted(itertools.chain.from_iterable(groups)) == list(range(size))
    assert max(map(len, groups)) - min(map(len, groups)) <= 1
    assert groups[0][0] == size - 1


def test_ties_and_cold_experts_keep_original_ids():
    assert audit.octiles(np.ones(256)) == [list(range(i, i + 32)) for i in range(0, 256, 32)]
    groups = audit.octiles([0] * 255 + [1])
    assert groups[0][0] == 255
    assert len(set(itertools.chain.from_iterable(groups))) == 256


@pytest.mark.parametrize('values', [[1] * 7, [-1] * 8, [float('nan')] * 8])
def test_bad_frequencies_rejected(values):
    with pytest.raises(ValueError):
        audit.octiles(values)


def test_stacked_expert_axis_survives():
    data = np.arange(4 * 64 * 128)
    gguf_shape = (128, 64, 4)
    weights = data.reshape(audit.numpy_shape(gguf_shape))
    assert weights.shape == (4, 64, 128)
    assert weights[3, 0, 0] == 3 * 64 * 128
    with pytest.raises(ValueError):
        data.reshape((gguf_shape[1], gguf_shape[0]))


def test_octile_mixed_types_cannot_collapse_to_one_ggml_type():
    groups = audit.octiles(np.arange(256))
    choices = ['Q6_K'] + ['Q4_K'] * 7
    types = audit.expert_types(groups, choices, 256)
    assert types[255] == 'Q6_K'
    assert types[0] == 'Q4_K'
    with pytest.raises(ValueError, match='one type'):
        audit.whole_tensor_type(types)
    assert audit.whole_tensor_type(['IQ4_XS'] * 256) == 'IQ4_XS'


def test_exact_allocation_matches_exhaustive_with_nonmonotonic_losses():
    costs = {'a': 2, 'b': 3, 'c': 5}
    losses = {'a': 0.6, 'b': 0.8, 'c': 0.1}
    masses = [0.1, 0.3, 0.6]
    score, choices = audit.exact_allocate(masses, 10, costs, losses)
    feasible = [(sum(m * losses[c] for m, c in zip(masses, cs)), cs)
                for cs in itertools.product(costs, repeat=3) if sum(costs[c] for c in cs) == 10]
    assert (score, choices) == min(feasible)
    assert sum(costs[c] for c in choices) == 10
    with pytest.raises(ValueError, match='exactly'):
        audit.exact_allocate(masses, 7, {'a': 2, 'c': 4})


def test_wave64_bank_mapping_and_broadcast():
    # 32 banks per half-wave: one different dword per bank per phase.
    assert audit.bank_rounds(list(range(0, 128, 2))) == 2
    # Distinct halfwords of a single dword can broadcast.
    assert audit.bank_rounds([0, 1] * 32) == 2
    # Distinct dwords separated by 32 banks, all in bank zero.
    assert audit.bank_rounds([i * 64 for i in range(64)]) == 64
    assert audit.bank_rounds([0] * 64, broadcast=False) == 64
    # Whole-wave simultaneous model has one ideal round, phased model has two.
    assert audit.bank_rounds([0] * 64, phase_lanes=64) == 1


def test_independent_expert_dp_is_exact_and_preserves_every_id():
    p = audit.capped_zipf(16, 8, 1)
    score, choices = audit.exact_expert_allocate(p, 'Q4_K')
    assert len(choices) == 16
    assert sum(audit.BLOCK_BYTES[c] for c in choices) == 16 * audit.BLOCK_BYTES['Q4_K']
    expected, _ = audit.exact_allocate(p, 16 * audit.BLOCK_BYTES['Q4_K'])
    assert score == pytest.approx(expected)
    assert score < 2 ** (-2 * audit.BLOCK_BYTES['Q4_K'] / 32)


def test_conflict_expectation_agrees_with_independent_seeded_simulation():
    mean_phase = audit.expected_max_bank_load()
    assert 3.4 < mean_phase < 3.7
    rng = np.random.default_rng(42)
    values = rng.integers(0, 4096, size=(5000, 64))
    simulated = np.mean([audit.bank_rounds(v, broadcast=False) for v in values])
    assert abs(simulated - 2 * mean_phase) < 0.08
    broadcast = np.mean([audit.bank_rounds(v) for v in values])
    assert broadcast <= simulated
    assert audit.expected_max_bank_load(1, 32) == pytest.approx(1)


@pytest.mark.parametrize('alpha', [0, 0.5, 1, 1.5, 3])
def test_synthetic_sensitivity_obeys_distinct_top8_capacity(alpha):
    p = audit.capped_zipf(256, 8, alpha)
    assert p.sum() == pytest.approx(1)
    assert p.max() <= 1 / 8 + 1e-14
    assert len(audit.octiles(p)) == 8
