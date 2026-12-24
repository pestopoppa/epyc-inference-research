"""COLAB-DRAFTPORT-CONTRACT-AND-BRIDGE-1: affine-encoder contract, ridge fit, calibration hygiene, bridge (0 CU)."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "scripts" / "colab_prep"
DF2 = ROOT / "scripts" / "speculative" / "dflash2_ft"
for p in (PREP, DF2):
    sys.path.insert(0, str(p))

import draftport_bridge as br  # noqa: E402

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("yaml")
import df2_colab_trainer as dct  # noqa: E402
from df2_model import DF2Config, DF2Drafter  # noqa: E402

V, H, TH = 64, 32, 48


def _cfg(**kw):
    base = dict(hidden_size=H, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, target_hidden_size=H, target_layer_ids=[0, 1, 2],
                selector_rank=8, selector_top_k=4, vocab_size=V, mask_token_id=60, pad_token_id=61,
                sliding_window=0, block_size=4)
    return DF2Config(**(base | kw))


def _tables():
    g = torch.Generator().manual_seed(0)
    return torch.randn(V, H, generator=g), torch.randn(V, H, generator=g)


# ------------------------------------------------------------------ df2_model contract
def test_native_defaults_unchanged():
    m = DF2Drafter(_cfg(), *_tables())
    assert m.model.fc.bias is None and m.model.fc.weight.shape == (H, 3 * H)
    assert "model.fc.bias" not in m.state_dict()


def test_fc_bias_unequal_width_forward_parity():
    c = _cfg(fc_bias=True, target_hidden_size=TH, draftport_donor_model="d", draftport_target_model="t")
    m = DF2Drafter(c, *_tables())
    assert m.model.fc.weight.shape == (H, 3 * TH) and c.fc_in_dim == 3 * TH
    with torch.no_grad():
        m.model.fc.bias.copy_(torch.randn(H) + 1.0)
    feats = torch.randn(10, 3 * TH)
    tokens = torch.randint(0, 50, (10,))
    out = m(feats, tokens, torch.tensor([2, 5]), 4)
    assert out.shape == (2, 4, H)
    g = m.model.hidden_norm(feats @ m.model.fc.weight.T + m.model.fc.bias)
    with torch.no_grad():
        m.model.fc.bias.zero_()
    g0 = m.model.hidden_norm(m.model.fc(feats))
    assert not torch.allclose(g, g0)                     # bias is actually used ahead of the RMSNorm
    assert torch.allclose(m.model.hidden_norm(m.model.fc(feats)), g0)


def _mk_draftport(tmp_path, bias=True):
    c = dct.build_draftport_config(_cfg(), target_hidden_size=TH, donor_model="donor", target_model="tgt",
                                   fc_bias=bias)
    m = dct.build_drafter(c, None, *_tables(), random_init_seed=3)
    if bias:
        with torch.no_grad():
            m.model.fc.bias.copy_(torch.linspace(-1, 2, H))
    return m


def test_gguf_export_roundtrip_fc_bias(tmp_path, monkeypatch):
    m = _mk_draftport(tmp_path)
    monkeypatch.setitem(sys.modules, "gguf", None)       # stdlib fallback writer
    names = {n: (a, t) for n, a, t in dct.drafter_gguf_tensors(m)}
    assert names["fc.bias"][0].shape == (H,) and names["fc.weight"][0].shape == (H, 3 * TH)
    assert np.array_equal(names["fc.bias"][0], m.model.fc.bias.detach().numpy())   # exact (F32)
    path = tmp_path / "dp.gguf"
    info = dct.write_drafter_gguf(m, path, block_size=4)
    assert info["writer"] == "fallback"
    got = dct.verify_exported_gguf(path, 4, n_layers=2, draftport=True)
    assert got["n_tensors"] == 6 + 15 * 2 + 1
    with pytest.raises(dct.cc.GateError):                 # native verifier stays strict
        dct.verify_exported_gguf(path, 4, n_layers=2)
    kv = dct.cc.read_gguf_metadata(path)
    assert kv["dflash.draftport.enabled"] is True and kv["dflash.draftport.fc_bias"] is True
    assert kv["dflash.draftport.target_hidden_size"] == TH and kv["dflash.draftport.donor_hidden_size"] == H
    assert kv["dflash.draftport.fc_in_dim"] == 3 * TH
    assert kv["dflash.draftport.donor_model"] == "donor" and kv["dflash.draftport.target_model"] == "tgt"


def test_native_fail_closed_no_bias_and_unknown_tensor(tmp_path, monkeypatch):
    c = _cfg()
    m = DF2Drafter(c, *_tables())
    assert "fc.bias" not in {n for n, _, _ in dct.drafter_gguf_tensors(m)}
    m.model.fc.bias = torch.nn.Parameter(torch.zeros(H))   # rogue bias while contract is off
    with pytest.raises(dct.cc.GateError):
        dct.drafter_gguf_tensors(m)
    monkeypatch.setitem(sys.modules, "gguf", None)
    m2 = DF2Drafter(c, *_tables())
    p = tmp_path / "n.gguf"
    dct.write_drafter_gguf(m2, p, block_size=4)
    assert "dflash.draftport.enabled" not in dct.cc.read_gguf_metadata(p)
    with pytest.raises(dct.cc.GateError):
        dct.verify_exported_gguf(p, 4, n_layers=2, draftport=True)   # fc.bias required when contract on


# ------------------------------------------------------------------ ridge
def _data(n=600, din=12, dout=5, noise=0.01, seed=0):
    r = np.random.default_rng(seed)
    W = r.normal(size=(din, dout))
    b = r.normal(size=dout) * 3
    X = r.normal(size=(n, din)) + 2.0
    return X, X @ W + b + noise * r.normal(size=(n, dout)), W, b


def test_ridge_streaming_matches_batch_and_bias():
    X, Y, W, b = _data()
    a1 = dct.DraftPortRidgeAccumulator(12, 5)
    for i in range(0, 600, 77):
        a1.update(X[i:i + 77], Y[i:i + 77])
    a2 = dct.DraftPortRidgeAccumulator(12, 5)
    a2.update(X, Y)
    s1, s2 = a1.solve(1e-6), a2.solve(1e-6)
    assert np.abs(s1["weight"] - s2["weight"]).max() < 1e-10 and np.abs(s1["bias"] - s2["bias"]).max() < 1e-10
    assert s1["n_tokens"] == 600 and s1["weight"].shape == (5, 12)
    assert np.abs(s1["weight"].T - W).max() < 0.05 and np.abs(s1["bias"] - b).max() < 0.2
    assert s1["residual_rel"] < 0.05 and s1["bias_l2"] > 1.0
    # explicit centered normal equations
    n, mx, my = 600, X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    Wref = np.linalg.solve(Xc.T @ Xc + 1e-6 * n * np.eye(12), Xc.T @ Yc)
    assert np.abs(s1["weight"].T - Wref).max() < 1e-8
    assert np.abs(s1["bias"] - (my - mx @ Wref)).max() < 1e-8


def test_ridge_alpha_selection_and_shuffled_pairs():
    X, Y, _, _ = _data(noise=0.5, din=40, n=300)
    acc = dct.DraftPortRidgeAccumulator(40, 5)
    acc.update(X[:240], Y[:240])
    sel = dct.select_draftport_ridge_alpha(acc, X[240:], Y[240:])
    assert len(sel["sweep"]) == 7 and all({"val_mse", "val_r2", "val_cos_mean"} <= set(r) for r in sel["sweep"])
    assert sel["best_alpha"] == min(sel["sweep"], key=lambda r: r["val_mse"])["alpha"]
    assert sel["weight"].shape == (5, 40) and sel["bias"].shape == (5,)
    shuf = dct.DraftPortRidgeAccumulator(40, 5)
    perm = np.random.default_rng(1).permutation(240)
    shuf.update(X[:240], Y[:240][perm])
    bad = dct.select_draftport_ridge_alpha(shuf, X[240:], Y[240:])
    assert bad["best"]["val_r2"] < sel["best"]["val_r2"] - 0.5


def test_proportional_layer_map():
    m = dct.proportional_layer_map([5, 19, 33, 47, 61], 64, 40)
    assert m == sorted(set(m)) and all(0 <= x <= 39 for x in m) and m[0] == 3
    assert dct.proportional_layer_map([5, 19, 33, 47, 61], 64, 64) == [5, 19, 33, 47, 61]
    t = dct.proportional_layer_map([0, 1, 2], 3, 2)
    assert all(0 <= x <= 1 for x in t) and t == sorted(t)


# ------------------------------------------------------------------ calibration hygiene
def _row(i, split, by="T", temp=0.7):
    return {"prompt_id": f"p{i}", "split": split, "regenerated_by": by, "temperature": temp}


def test_calibration_hygiene():
    rows = [_row(0, "fit"), _row(1, "val"), _row(2, "eval")]
    rep = dct.validate_target_regenerated_calibration(rows, "T")
    assert rep["disjoint"] and rep["temperatures"] == {0.7: 3}
    with pytest.raises(ValueError, match="off-policy"):
        dct.validate_target_regenerated_calibration(rows + [_row(3, "fit", by="dataset")], "T")
    with pytest.raises(ValueError, match="overlap"):
        dct.validate_target_regenerated_calibration(rows + [_row(0, "eval")], "T")
    dct.validate_target_regenerated_calibration(rows + [_row(0, "eval")], "T", require_disjoint_splits=False)


# ------------------------------------------------------------------ bridge
def test_char_end_alignment():
    src = [(0, 2), (2, 5), (5, 6)]            # "ab" "cde" "f"
    tgt = [(0, 1), (1, 5), (5, 6)]            # "a" "bcde" "f"
    a = br.align_tokens_by_char_end(src, tgt)
    assert a["pairs"] == [(1, 1), (2, 2)] and a["unmatched_src"] == [0] and a["unmatched_tgt"] == [0]
    assert a["src_match_rate"] == pytest.approx(2 / 3) and a["tgt_match_rate"] == pytest.approx(2 / 3)
    assert br.align_tokens_by_char_end([(0, 0)], [(0, 0)])["pairs"] == []


def test_chat_messages_template_means():
    sm = [{"template_spans": [(0, 1), (1, 2), (2, 3)], "spans": [(3, 5), (5, 7)]}]
    tm = [{"template_spans": [(0, 2)], "spans": [(3, 4), (4, 7)]}]
    feats = [[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [0, 0], [0, 0]]
    r = br.align_chat_messages_with_template_means(sm, tm, feats)
    assert (2, 0) in r["pairs"] and (4, 2) in r["pairs"] and (3, 1) not in r["pairs"]
    assert r["template_mean_features"] == {0: [3.0, 2.0], 1: [3.0, 2.0]}
    with pytest.raises(ValueError):
        br.align_chat_messages_with_template_means(sm, [], None)


def test_residual_and_exact_marginal():
    rng = random.Random(5)
    for _ in range(50):
        p = [rng.random() ** 3 for _ in range(9)]
        s = sum(p)
        p = [x / s for x in p]
        t = rng.randrange(9)
        q = br.residual_distribution(p, t)
        assert q[t] == 0 and abs(sum(q) - 1) < 1e-12
        mg = br.exact_step_marginal_probs(p, t)
        assert max(abs(a - b) for a, b in zip(mg, p)) < 1e-12
    onehot = [0.0, 1.0, 0.0]
    assert br.exact_step_marginal_probs(onehot, 1) == onehot


def test_verifier_greedy_and_stochastic():
    P = [[0.1, 0.7, 0.2], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]
    r = br.verify_cross_tokenizer_block([1, 0], P, greedy=True)
    assert r["tokens"] == [1, 0, 2] and r["n_accepted"] == 2 and r["bonus"]
    r = br.verify_cross_tokenizer_block([1, 2], P, greedy=True)
    assert r["tokens"] == [1, 0] and r["rejected_at"] == 1
    # stochastic: first-token empirical distribution equals p exactly in expectation
    rng, cnt = random.Random(0), [0, 0, 0]
    for _ in range(20000):
        cnt[br.verify_cross_tokenizer_block([2], P[:1], rng=rng)["tokens"][0]] += 1
    assert all(abs(cnt[i] / 20000 - P[0][i]) < 0.02 for i in range(3))
    sure = br.verify_cross_tokenizer_block([1], [[0.0, 1.0, 0.0]], rng=random.Random(1))
    assert sure["tokens"] == [1] and sure["n_accepted"] == 1 and not sure["bonus"]


def test_compact_caches_independent_rollback():
    src = lambda s: [ord(c) for c in s]                      # noqa: E731  char-level
    tgt = lambda s: [len(w) for w in s.split(" ")]           # noqa: E731  word-level
    feats = [(0, 0, "a"), (3, 1, "b"), (6, 2, "c")]
    r = br.compact_cross_tokenizer_caches("ab cd ef", src, tgt, 8, 3, feats)
    assert r["src_cache_len"] == 7 and r["tgt_cache_len"] == 2
    assert r["anchor_src"] == ord("f") and r["anchor_tgt"] == 2
    assert r["paired_features"] == [(0, 0, "a"), (3, 1, "b")] and r["tgt_prefill"] == 0
    r2 = br.compact_cross_tokenizer_caches("ab cd ef", src, tgt, 2, 1, feats)
    assert r2["src_cache_len"] == 2 and r2["src_prefill"] == 5 and r2["tgt_cache_len"] == 1


def test_offline_packaging_dryrun():
    import importlib
    import subprocess
    out = subprocess.run([sys.executable, "-I", "-c",
                          f"import sys; sys.path.insert(0, {str(PREP)!r}); import draftport_bridge as b; "
                          "assert 'torch' not in sys.modules and 'numpy' not in sys.modules; print('ok')"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr
    importlib.reload(br)
