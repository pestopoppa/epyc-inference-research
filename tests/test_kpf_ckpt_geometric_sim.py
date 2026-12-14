import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "kpf_ckpt_geometric_sim",
    Path(__file__).resolve().parents[1] / "scripts/analysis/kpf_ckpt_geometric_sim.py",
)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
POLICIES, lcp, simulate, workloads = sim.POLICIES, sim.lcp, sim.simulate, sim.workloads


def test_lcp():
    assert lcp((1, 2, 3), (1, 2, 4)) == 2


def test_exact_hit_and_divergence():
    first = (1, 2)
    requests = [first, (1, 2, 3), (1, 2, 3), (1, 2, 4)]
    for policy in POLICIES:
        assert simulate(requests, first, 4, policy) == 4


def test_firstuser_pin_prevents_full_recompute():
    requests = [(1, 2), (1, 2, 3), (1, 2, 3, 4), (1, 2, 5)]
    assert simulate(requests, (1, 2), 2, "lru") == 7
    assert simulate(requests, (1, 2), 2, "lru_firstuser") == 5


def test_empty_and_zero_capacity():
    import pytest

    assert simulate([], (1,), 2, "lru") == 0
    with pytest.raises(ValueError):
        simulate([], (1,), 0, "lru")


def test_stress_is_deterministic_and_has_branches():
    first, cases = workloads()
    seq = cases["synthetic_agentic_stress"]
    assert all(x[:len(first)] == first for x in seq)
    assert any(lcp(a, b) < min(len(a), len(b)) for a, b in zip(seq, seq[1:]))
    assert workloads() == (first, cases)
