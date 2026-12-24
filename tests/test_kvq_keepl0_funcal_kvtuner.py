import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import kvq_kvtuner_pareto as sim, kvq_startup_kld_guard as guard  # noqa: E402


def test_block_scales_and_half_rounding():
    x = np.zeros((2, 64), np.float32)
    x[0, :3] = [127, -0.5, 0.5]
    x[0, 32] = 0.001
    out = sim.codecs(x)
    np.testing.assert_array_equal(out["q8_0"][0, :3], [127, -1, 1])
    assert out["q8_0"][0, 32] == pytest.approx(0.001, abs=4e-6)
    assert not out["q8_0"][1].any()
    np.testing.assert_array_equal(out["f16"], x.astype(np.float16))


def test_matched_controls():
    rng = np.random.default_rng(42)
    k = rng.normal(size=(11, 3, 32)) + 2
    err = sim.codecs(k)["q4_0"] - k
    arms = dict(sim.directions(k, err, rng))
    assert np.allclose((arms["remove_parallel"] * k.mean(0)).sum(-1), 0)
    a, b = arms["remove_parallel"], arms["remove_random"]
    np.testing.assert_allclose(sim.norm(a), sim.norm(b))
    np.testing.assert_allclose(sim.norm(err - a), sim.norm(err - b))
    assert not np.allclose(a, b)
    for d in (0.1, 0.25, 0.5):
        for kind in ("round", "random"):
            np.testing.assert_allclose(sim.norm(arms[f"{kind}_{d}"]), d * sim.norm(sim.center(k)))


@pytest.mark.parametrize("ids", [(0, 1), (3, 7)])
def test_restore(ids):
    layers = sim.generate_synthetic_kq_dataset(layer_ids=ids, n_prompts=2, seq_len=10, head_dim=32)
    result = sim.sweep(layers, 77)
    assert result == sim.sweep(layers, 77)
    for typ, report in result["restore"].items():
        rows = report["by_gain"]
        assert rows[0]["gain"] >= rows[1]["gain"]
        assert set(report["reconstruction_order"]) == set(ids)
        for row in rows:
            i = row["layer"]
            expected = sum(
                np.mean([sim.replay(p, 77)["f16" if j == i else typ] for p in ps])
                for j, ps in layers.items()
            )
            assert row["restored_sum_kl"] == pytest.approx(expected)
            assert len(row["arms_kl"]) == 8
    points = result["kvtuner"]["frontier"]
    assert points[0]["bytes_per_token"] == 2 * 2 * 2 * 18
    assert points[-1]["bytes_per_token"] == 2 * 2 * 2 * 64


def test_cluster_frontier():
    def options(loss):
        return [(10, loss, "low"), (12, loss + 1, "dominated"), (20, 0.0, "high")]

    result = sim.search({3: options(1.0), 7: options(1.0), 11: options(5.0)})
    assert result["clusters"] == [[3, 7], [11]]
    assert [(p["bytes_per_token"], p["sum_output_nmse"]) for p in result["frontier"]] == [
        (30, 7.0),
        (40, 2.0),
        (60, 0.0),
    ]


def test_dump_cli(tmp_path, monkeypatch, capsys):
    meta = []
    for kind, h in [("Q", 4), ("K", 2)]:
        tensor = np.ones((h, 32, 7), np.float32)
        file = f"{kind}.f32"
        tensor.tofile(tmp_path / file)
        meta.append(json.dumps(dict(file=file, shape=tensor.shape, kind=kind, il=7, prompt_idx=2)))
    (tmp_path / "metadata.jsonl").write_text("\n".join(meta))
    monkeypatch.setenv("LLAMA_DUMP_POST_ROPE_KQ_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["replay"])
    sim.main()
    run = json.loads(capsys.readouterr().out)["runs"][str(tmp_path)]
    assert run["coverage"]["7"]["tokens"] == 7
    assert run["restore"]["q4_0"]["baseline_sum_kl"] == 0


@pytest.mark.parametrize("typ", ["q4_0", "Q4_1", "q5_0", "q5_1", "q5_x"])
def test_bias_gate(typ):
    assert guard.requires_kld([guard.BIAS], typ)
    assert not guard.requires_kld(["blk.1.attn_k.bias", guard.BIAS + ".weight"], typ)


def test_guard_gguf(tmp_path, capsys):
    path = tmp_path / "tiny.gguf"
    name = guard.BIAS.encode()
    header = (
        struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name))
        + name
        + struct.pack("<IQIQ", 1, 1, 0, 0)
    )
    path.write_bytes(header + bytes(-len(header) % 32 + 4))
    for typ, expected in [("q4_0", 1), ("f16", 0), ("q8_0", 0)]:
        assert guard.main(["-m", str(path), "-ctk", typ, "-ctv", "q4_0"]) == expected
        assert json.loads(capsys.readouterr().out)["requires_f16_kv_kld"] == bool(expected)
