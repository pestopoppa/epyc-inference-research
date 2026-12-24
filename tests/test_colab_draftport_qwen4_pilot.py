"""Unit tests for run_draftport_qwen4_pilot.py (CPU only; no torch/GPU). numpy required."""
import json
import os
import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_draftport_qwen4_pilot as R

HERE = Path(__file__).resolve().parent


def _bridge():
    for d in (os.environ.get("EIR_DIR", ""), "/content/epyc-inference-research", "/tmp/eir_test"):
        f = Path(d) / "scripts/colab_prep/draftport_bridge.py"
        if d and f.exists():
            sys.path.insert(0, str(f.parent))
            import draftport_bridge
            return draftport_bridge
    pytest.skip("draftport_bridge.py not available (set EIR_DIR)")


class FT:  # fake tensor with .shape
    def __init__(self, *shape):
        self.shape = shape


HF_CFG = {"aux_hidden_state_layer_ids": [1, 9, 17, 25, 33], "block_size": 9, "conv_group_size": 16, "conv_kernel_size": 2,
          "draft_vocab_size": 151936, "mask_token_id": 151669, "selector_rank": 256, "selector_top_k": 16,
          "transformer_layer_config": {"hidden_size": 2560, "intermediate_size": 9728, "num_hidden_layers": 5,
                                       "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
                                       "rms_norm_eps": 1e-6, "sliding_window": 2048,
                                       "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}}}


# ------------------------------------------------------------------ donor key remap
def _model_keys():
    ks = {"model." + k for k in R.expected_donor_keys() if k not in R.BUFFER_KEYS}
    return ks | {"model.fc.bias"}


def _donor_sd():
    sd = {k: FT(2) for k in R.expected_donor_keys()}
    sd["fc.weight"] = FT(2560, 12800)
    return sd


def test_expected_key_count_is_83():
    assert len(R.expected_donor_keys()) == 8 + 15 * 5


def test_remap_every_key_exactly_once():
    out, bufs = R.remap_donor_state_dict(_donor_sd(), _model_keys())
    assert set(bufs) == {"tok_embd", "lm_head"}
    assert set(out) == _model_keys() - {"model.fc.weight", "model.fc.bias"}   # fc refit per arm
    assert "model.hidden_norm.weight" in out and "model.candidate_selector.predecessor_codebook" in out
    assert "model.layers.4.mlp_conv.kernel_projection.weight" in out


@pytest.mark.parametrize("mutate", ["extra", "missing", "no_buffer", "no_fc"])
def test_remap_fails_closed(mutate):
    sd = _donor_sd()
    if mutate == "extra":
        sd["layers.0.rogue.weight"] = FT(1)
    elif mutate == "missing":
        del sd["norm.weight"]
    elif mutate == "no_buffer":
        del sd["lm_head.weight"]
    else:
        del sd["fc.weight"]
    with pytest.raises(R.PilotError):
        R.remap_donor_state_dict(sd, _model_keys())


def test_remap_shape_mismatch_fails():
    shapes = {k: (2,) for k in _model_keys()}
    shapes["model.norm.weight"] = (3,)
    shapes["model.fc.weight"] = (2560, 10240)
    with pytest.raises(R.PilotError):
        R.remap_donor_state_dict(_donor_sd(), _model_keys(), shapes)


def test_donor_config_and_taps():
    kw = R.donor_df2_kwargs(HF_CFG)
    assert kw["target_layer_ids"] == [1, 10, 19, 28, 37] and kw["target_hidden_size"] == 2048
    assert len(kw["target_layer_ids"]) * kw["target_hidden_size"] == 10240 and kw["rope_theta"] == 1e6
    assert kw["fc_bias"] and kw["mask_token_id"] == 151669 and kw["block_size"] == 9
    bad = json.loads(json.dumps(HF_CFG))
    bad["aux_hidden_state_layer_ids"] = [2, 9, 17, 25, 33]
    with pytest.raises(R.PilotError):
        R.donor_df2_kwargs(bad)


# ------------------------------------------------------------------ ridge arms
def _data(n=600, d=12, o=5, seed=0, offset=4.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) + 2.0
    W = rng.standard_normal((o, d))
    b = np.full(o, offset)
    Y = X @ W.T + b + 0.01 * rng.standard_normal((n, o))
    return X, Y, W, b


def test_affine_recovers_bias_and_beats_bias_free_on_offset_data():
    X, Y, W, b = _data()
    acc = R.RidgeAcc(12, 5)
    acc.update(X[:400], Y[:400])
    Wa, ba = acc.solve(1e-6, True)
    Wn, bn = acc.solve(1e-6, False)
    assert np.allclose(Wa, W, atol=0.05) and np.allclose(ba, b, atol=0.2)
    assert not bn.any()
    ma, mn = R.val_metrics(Wa, ba, X[400:], Y[400:]), R.val_metrics(Wn, bn, X[400:], Y[400:])
    assert ma["val_mse"] < 0.01 * mn["val_mse"] or ma["val_mse"] < mn["val_mse"] / 10


def test_affine_equals_bias_free_on_centered_zero_offset():
    X, Y, _, _ = _data(offset=0.0)
    X, Y = X - X.mean(0), Y - Y.mean(0)
    acc = R.RidgeAcc(12, 5)
    acc.update(X, Y)
    assert np.allclose(acc.solve(1e-4, True)[0], acc.solve(1e-4, False)[0], atol=1e-8)


def test_streaming_chunks_match_one_shot():
    X, Y, _, _ = _data()
    a1, a2 = R.RidgeAcc(12, 5), R.RidgeAcc(12, 5)
    a1.update(X, Y)
    for i in range(0, 600, 97):
        a2.update(X[i:i + 97], Y[i:i + 97])
    assert np.allclose(a1.solve(1e-3)[0], a2.solve(1e-3)[0], atol=1e-9)


def test_matches_trainer_accumulator_if_available():
    for d in (os.environ.get("EIR_DIR", ""), "/content/epyc-inference-research"):
        if d and (Path(d) / "scripts/colab_prep/df2_colab_trainer.py").exists():
            break
    else:
        pytest.skip("trainer not available")
    sys.path[:0] = [f"{d}/scripts/colab_prep", f"{d}/scripts/speculative/dflash2_ft"]
    import df2_colab_trainer as T
    X, Y, _, _ = _data()
    acc = T.DraftPortRidgeAccumulator(12, 5)
    acc.update(X, Y)
    mine = R.RidgeAcc(12, 5)
    mine.update(X, Y)
    ref = acc.solve(1e-3)
    W, b = mine.solve(1e-3, True)
    assert np.allclose(W, ref["weight"]) and np.allclose(b, ref["bias"])


def test_fit_all_arms_controls():
    X, Y, _, _ = _data(n=900)
    out = R.fit_all_arms(X[:600], Y[:600], X[600:], Y[600:], chunk=128)
    arms, log = out["arms"], out["log"]
    assert set(arms) == set(R.ARMS)
    Wa, ba = arms["draftport_affine"]
    assert np.linalg.norm(ba) > 1.0 and not arms["draftport_bias_free"][1].any() and not arms["random_proj"][1].any()
    assert np.isclose(np.linalg.norm(arms["random_proj"][0]), np.linalg.norm(Wa))
    assert not np.allclose(arms["random_proj"][0], Wa)
    v = {a: R.val_metrics(*arms[a], X[600:], Y[600:])["val_mse"] for a in R.ARMS}
    assert v["draftport_affine"] < v["draftport_bias_free"] < v["shuffled_pair"] or v["draftport_affine"] < v["shuffled_pair"]
    assert v["draftport_affine"] < v["random_proj"] / 10 and log["affine"]["alpha"] in R.ALPHAS
    # shuffled fit is deterministic (seed 42) and different from affine
    again = R.fit_all_arms(X[:600], Y[:600], X[600:], Y[600:], chunk=128)["arms"]["shuffled_pair"][0]
    assert np.allclose(again, arms["shuffled_pair"][0]) and not np.allclose(again, Wa)


# ------------------------------------------------------------------ bootstrap + verdict
def test_bootstrap_deterministic_and_covers_true_delta():
    rng = np.random.default_rng(1)
    b = rng.uniform(1.0, 2.0, 40)
    a = b + 0.5 + 0.05 * rng.standard_normal(40)
    r1, r2 = R.paired_bootstrap(a, b), R.paired_bootstrap(a, b)
    assert r1 == r2 and r1["n_boot"] == 5000
    assert r1["ci_low"] < r1["delta"] < r1["ci_high"] and r1["ci_low"] > 0.4 and abs(r1["delta"] - 0.5) < 0.05
    with pytest.raises(ValueError):
        R.paired_bootstrap([1.0], [1.0, 2.0])


def test_per_prompt_acceptance_includes_bonus_and_skips_zero_rounds():
    rows = [{"target_tokens": 9, "rounds": 3}, {"target_tokens": 0, "rounds": 0}, {"target_tokens": 4, "rounds": 4}]
    assert R.per_prompt_acceptance(rows) == [3.0, 1.0]


@pytest.mark.parametrize(("delta", "lo", "bf", "want"), [
    (0.30, 0.05, 0, "PILOT_GO"), (0.25, 0.01, 0, "PILOT_GO"), (0.2499, 0.05, 0, "PILOT_NO_GO"),
    (0.50, 0.0, 0, "PILOT_NO_GO"), (0.50, -0.1, 0, "PILOT_NO_GO"), (0.50, 0.1, 1, "PILOT_NO_GO")])
def test_verdict_gate(delta, lo, bf, want):
    assert R.verdict({"delta": delta, "ci_low": lo}, bf) == want


# ------------------------------------------------------------------ wall clock + checkpoints
def test_wall_clock_cap_validation_and_enforcement():
    for bad in (0, -1, 2.0001, 3):
        with pytest.raises(R.PilotError):
            R.WallClock(bad)
    t = [0.0]
    wc = R.WallClock(2.0, clock=lambda: t[0])
    t[0] = 2.0 * 3600 - 1
    wc.check()
    t[0] = 2.0 * 3600
    with pytest.raises(R.PilotError):
        wc.check("x")
    assert R.WallClock(1.75).limit == 1.75 * 3600 and R.MAX_CU == 30.0


def test_checkpoint_skip_resume_and_atomic(tmp_path):
    t = [0.0]
    wc = R.WallClock(1.0, clock=lambda: t[0])
    calls = []

    def fn(ctx):
        calls.append(1)
        return {"x": 7}

    ctx = {}
    r, skipped = R.run_phase(tmp_path, "phase_a", fn, wc, ctx)
    assert not skipped and r["x"] == 7 and (tmp_path / "phase_a.json").exists()
    assert not list(tmp_path.glob("*.tmp"))
    _, skipped2 = R.run_phase(tmp_path, "phase_a", fn, wc, ctx)
    assert skipped2 and len(calls) == 1 and ctx["phase_a"]["x"] == 7
    (tmp_path / "phase_a.json").write_text("{trunc")            # corrupt -> rerun
    _, skipped3 = R.run_phase(tmp_path, "phase_a", fn, wc, ctx)
    assert not skipped3 and len(calls) == 2
    t[0] = 3601.0                                               # cap hit -> new phase refuses, done phase still skips
    with pytest.raises(R.PilotError):
        R.run_phase(tmp_path, "phase_b", fn, wc, ctx)
    assert R.run_phase(tmp_path, "phase_a", fn, wc, ctx)[1] is True


def test_main_rejects_over_cap(tmp_path):
    with pytest.raises(R.PilotError):
        R.main(["--out", str(tmp_path), "--max-wall-hours", "2.5", "--prompts", str(HERE / "draftport_prompts.json")])


# ------------------------------------------------------------------ prompts
def test_prompt_splits_disjoint_and_sized():
    f = HERE / "draftport_prompts.json"
    if not f.exists():
        pytest.skip("prompts file absent")
    rows = R.load_prompts(f)
    assert {s: sum(r["split"] == s for r in rows) for s in R.SPLIT_SIZES} == R.SPLIT_SIZES


def test_prompt_overlap_rejected():
    rows = [{"prompt_id": f"p{i}", "split": s, "prompt": "q"} for s, n in R.SPLIT_SIZES.items() for i in range(n)
            for s in [s]]
    rows = [{"prompt_id": f"{r['split']}{i}", **{k: r[k] for k in ("split", "prompt")}} for i, r in enumerate(rows)]
    R.validate_prompt_rows(rows)
    rows[-1]["prompt_id"] = rows[0]["prompt_id"]
    with pytest.raises(R.PilotError):
        R.validate_prompt_rows(rows)


# ------------------------------------------------------------------ bridge-dependent
@pytest.mark.parametrize("greedy", [True, False])
def test_fast_verify_matches_bridge_verifier(greedy):
    B = _bridge()
    rs = np.random.default_rng(3)
    for seed in range(60):
        probs = rs.dirichlet(np.ones(40) * 0.3, size=5)
        prop = [int(np.argmax(probs[j])) if rs.random() < 0.6 else int(rs.integers(40)) for j in range(4)]
        ref = B.verify_cross_tokenizer_block(prop, probs.tolist(), greedy=greedy, rng=random.Random(seed))
        got = R.fast_verify(prop, probs, greedy, random.Random(seed))
        assert got == ref


def test_aligned_pairs_logs_match_rates():
    B = _bridge()
    tgt = [{"spans": [(0, 2), (2, 4), (4, 7)], "X": np.arange(9, dtype=np.float16).reshape(3, 3)}]
    src = [{"spans": [(0, 4), (4, 7)], "Y": np.array([[1.0, 2], [3, 4]])}]
    X, Y, m = R.aligned_pairs(tgt, src, B)
    assert X.shape == (2, 3) and Y.shape == (2, 2) and m["src_match_rate"] == 1.0 and abs(m["tgt_match_rate"] - 2 / 3) < 1e-9
    assert X[0].tolist() == [3.0, 4.0, 5.0]
