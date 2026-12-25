import json
import struct
from fractions import Fraction

import numpy as np
import pytest

from scripts.benchmark.df2_survival_real_receipt import OUT, evaluate, select
from scripts.benchmark.solospec_litetree_fixture import HEAD_DIR, fixture, gate, sample_root


@pytest.fixture(scope="module")
def probe():
    return fixture()


def test_gguf_checkpoint_tensor_payloads_match(probe):
    _, _, _, config, weights = probe
    assert (config["depth"], config["K"], config["d_h"]) == (31, 20, 5120)
    with (HEAD_DIR / "litetree/head.safetensors").open("rb") as handle:
        header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        offset = handle.tell()
        assert weights.keys() == header.keys() - {"__metadata__"}
        for name, weight in weights.items():
            entry = header[name]
            start, end = entry["data_offsets"]
            handle.seek(offset + start)
            assert entry["shape"] == list(weight.shape)
            assert entry["dtype"] == "F32"
            assert handle.read(end - start) == weight.tobytes()


def test_learned_none_probability(probe):
    probabilities, _, _, config, _ = probe
    depth, k = config["depth"], config["K"]
    assert probabilities.shape == (depth, k + 1, k + 1)
    assert np.isfinite(probabilities).all()
    assert (probabilities > 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=2e-7)
    np.testing.assert_allclose(
        probabilities[[0, 1, 30], [20, 0, 20], -1],
        [0.07022693, 0.14122984, 0.05089044], atol=2e-6, rtol=0,
    )
    np.testing.assert_allclose(
        probabilities[0, 20, :3], [0.08781873, 0.02826625, 0.07770092], atol=2e-6, rtol=0,
    )


def test_deterministic_probe_and_seeded_draws(probe):
    probabilities, ids, _, _, _ = probe
    repeat, repeat_ids, *_ = fixture()
    np.testing.assert_array_equal(probabilities, repeat)
    np.testing.assert_array_equal(ids, repeat_ids)
    expected = [1320, 1320, 3844, 248044, None, 2923, 1320, 1320, 93, 3895, None, 248063]
    assert [sample_root(probabilities, ids, seed) for seed in range(len(expected))] == expected
    assert [sample_root(repeat, repeat_ids, seed) for seed in range(len(expected))] == expected


def test_checkpoint_candidates_obey_stop_and_control_boundaries(probe):
    probabilities, ids, special, _, _ = probe
    eos = {special["<|endoftext|>"], special["<|im_end|>"]}
    control = {special["<|fim_pad|>"]}
    assert sample_root(probabilities, ids, 4) is None
    ordinary = sample_root(probabilities, ids, 0)
    for terminal, reason in [(t, "eos") for t in eos] + [(t, "control") for t in control]:
        assert terminal in ids[0]
        verified = [ordinary, terminal, ordinary]
        assert gate(verified, eos, control, 3) == ([ordinary], reason)
        assert gate(verified, eos, control, 1) == ([ordinary], "limit")
        assert gate(verified[1:], eos, control, 2) == ([], reason)
    assert gate([], eos, control, 3) == ([], "limit")


def test_sunk_cost_mapping_and_heldout_receipt():
    survival = [0.8, 0.7]
    assert select(survival, {1: 1, 2: 2}, 0.2, include_zero=True) == 0
    assert select(survival, {1: 1, 2: 2}, 2, include_zero=True) == 2
    assert select(survival, {1: 1, 2: 2}, 0.2) == select(survival, {1: 1.2, 2: 2.2}, 0)
    receipt = json.loads(OUT.with_suffix(".json").read_text())
    replay = evaluate(receipt["mtp_rows"])
    assert all(f["held_out"] not in f["trained_on"] for f in replay["folds"])
    assert [f["depth"] for f in replay["folds"]] == [3, 3, 3, 3]
    assert Fraction(replay["policy"]["tok_cycle_fraction"]) == Fraction(2048, 766)
    assert replay["delta_tok_cycle"][5]["fraction"] == "-4040/6511"
    assert replay["fixed"][7] is None
