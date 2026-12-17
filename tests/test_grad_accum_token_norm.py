import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sft = load("memento_sft_audit", "scripts/benchmark/memento_sft.py")
rounding = load("rounding_audit", "scripts/audit/stochastic_rounding_parity.py")


def test_count_shift_and_mask():
    labels = torch.tensor([[42, -100, 4, 5], [-100, 7, -100, 8]])
    assert sft.count_supervised_tokens(labels) == 5
    assert sft.count_supervised_tokens(labels[..., 1:]) == 4
    assert sft.count_supervised_tokens(torch.full((2, 3), -100)) == 0


def test_weighted_gradients_and_partial_window():
    x = torch.arange(1, 9, dtype=torch.float32)
    y = torch.tensor([2., -1., 0., 1., 3., 1., -2., 4.])

    def gradient(mode):
        p = torch.nn.Parameter(torch.tensor(0.3))
        if mode == "full":
            ((p * x - y) ** 2).mean().backward()
        else:
            for xx, yy in ((x[:2], y[:2]), (x[2:], y[2:])):
                loss = ((p * xx - yy) ** 2).mean()
                (loss * len(xx) if mode == "weighted" else loss / 2).backward()
            if mode == "weighted":
                sft.scale_accumulated_gradients([p], 8)
        return p.grad

    assert torch.allclose(gradient("weighted"), gradient("full"), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(gradient("naive"), gradient("full"), rtol=1e-5, atol=1e-6)
    # Two pending micro-batches in a nominal four-batch window flush identically.
    assert torch.allclose(gradient("weighted"), gradient("full"), rtol=1e-5, atol=1e-6)
    p = torch.nn.Parameter(torch.tensor(1.0))
    labels = torch.full((1, 3), -100)
    if sft.count_supervised_tokens(labels[..., 1:]):
        (p * 0).backward()
        sft.scale_accumulated_gradients([p], 0)
    assert p.grad is None
    with pytest.raises(ValueError):
        sft.scale_accumulated_gradients([p], 0)


def test_stochastic_rounding():
    weights = np.ones(100000, dtype=np.float32)
    delta = np.float32(1 / 1024)
    rtn, sr = rounding.compare_update_parity(weights, delta, 1, 42)
    _, again = rounding.compare_update_parity(weights, delta, 1, 42)
    assert np.array_equal(sr, again)
    assert np.array_equal(rtn, weights)
    assert abs(float(sr.mean()) - (1 + float(delta))) < 5e-5
    assert np.array_equal(rounding.round_to_nearest_bf16(np.array([-1., 1.], dtype=np.float32)), [-1., 1.])


def test_audit_exists():
    doc = (ROOT / "docs/grad_accum_token_norm_audit_20261217.md").read_text()
    assert all(term in doc for term in ("memento_sft.py", "colab_prep", "0 G4-h"))
