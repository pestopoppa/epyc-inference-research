"""Tests for COLAB-OCD-AND-AP-LORA-PILOT-1 (numpy always; torch parity when torch is importable)."""
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    import torch
except Exception:  # torch optional
    torch = None

_P = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep" / "colab_ocd_ap_lora_pilot.py"
_spec = importlib.util.spec_from_file_location("colab_ocd_ap_lora_pilot", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules["colab_ocd_ap_lora_pilot"] = m
_spec.loader.exec_module(m)

needs_torch = pytest.mark.skipif(torch is None, reason="torch not available")


def _data(n=400, d=40, o=24, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d)) + 1.5
    Y = X @ r.normal(size=(d, o)) + r.normal(size=o) + 0.05 * r.normal(size=(n, o))
    return X, Y


def test_accumulated_ridge_matches_closed_form():
    X, Y = _data()
    acc = m.RidgeAccumulator(40, 24)
    acc.add_chunked(X, Y, chunk=37)
    lam = 0.7
    W0, b0 = acc.solve(lam, "zero_intercept")
    ref = np.linalg.solve(X.T @ X + lam * np.eye(40), X.T @ Y)
    assert np.allclose(W0, ref, atol=1e-9) and not b0.any()
    W, b = acc.solve(lam, "affine")
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    refc = np.linalg.solve(Xc.T @ Xc + lam * np.eye(40), Xc.T @ Yc)
    assert np.allclose(W, refc, atol=1e-9)
    assert np.allclose(b, Y.mean(0) - X.mean(0) @ refc, atol=1e-9)
    Ww, bw = acc.solve(lam, "weight_only")
    assert np.allclose(Ww, refc) and not bw.any()


def test_chunk_order_invariance():
    X, Y = _data()
    a, b = m.RidgeAccumulator(40, 24), m.RidgeAccumulator(40, 24)
    a.add_chunked(X, Y, 16)
    b.add_chunked(X[::-1], Y[::-1], 101)
    assert np.allclose(a.S, b.S) and np.allclose(a.T, b.T) and a.n == b.n


def test_docfree_mixing_share_and_masking_separation():
    X, Y = _data(500)
    Xf, Yf = _data(120, seed=3)
    mask, free = m.RidgeAccumulator(40, 24), m.RidgeAccumulator(40, 24)
    mask.add(X, Y)
    free.add(Xf, Yf)
    S0, n0, nf = mask.S.copy(), mask.n, free.n
    mixed = m.combine_ocd_stats(mask, free, 0.10)
    assert abs(m.effective_free_share(mask, free, mixed) - 0.10) < 1e-12
    assert np.array_equal(mask.S, S0) and mask.n == n0 and free.n == nf  # inputs untouched
    Wm, _ = mask.solve(1.0)
    Wref, _ = (lambda a: (a.solve(1.0)))(_acc(X, Y))
    assert np.allclose(Wm, Wref)  # masking-only arm independent of free pass
    Wx, _ = mixed.solve(1.0)
    assert not np.allclose(Wx, Wm)
    with pytest.raises(ValueError):
        m.combine_ocd_stats(mask, free, 1.0)


def _acc(X, Y):
    a = m.RidgeAccumulator(X.shape[1], Y.shape[1])
    a.add(X, Y)
    return a


def test_affine_intercept_folding_parity():
    r = np.random.default_rng(1)
    d, o, rk = 30, 20, 6
    B, A, b = r.normal(size=(o, rk)), r.normal(size=(rk, d)), r.normal(size=o)
    x = r.normal(size=(50, d))
    explicit = x @ (B @ A).T + b
    Ba, Aa = m.fold_intercept_rank_augmented(B, A, b)
    assert Ba.shape == (o, rk + 1) and Aa.shape == (rk + 1, d + 1)
    xa = np.concatenate([x, np.ones((50, 1))], 1)
    assert np.allclose(xa @ (Ba @ Aa).T, explicit, atol=1e-10)
    # constant channel fold: exact when x[:, idx] == c
    x2 = x.copy()
    x2[:, 3] = 2.0
    f = m.fold_intercept_const_channel(B @ A, b, 3, 2.0)
    assert np.allclose(x2 @ f.T, x2 @ (B @ A).T + b, atol=1e-10)
    # mean fold: exact at the mean, small sd residual otherwise
    mu = r.normal(size=d) + 3
    g = m.fold_intercept_mean(B @ A, b, mu)
    assert np.allclose(g @ mu, (B @ A) @ mu + b, atol=1e-10)


def test_mean_fold_residual_matches_stats():
    X, Y = _data()
    acc = _acc(X, Y)
    mu = acc.mean_x()
    u = mu / (mu @ mu)
    assert abs(m.intercept_fold_rel_sd(acc) - (X @ u).std()) < 1e-9


def test_lora_rank_monotone_error():
    r = np.random.default_rng(2)
    W = r.normal(size=(300, 280))
    errs = [m.lora_recon_error(W, k) for k in m.RANKS]
    assert errs[0] > errs[1] > errs[2] > 0
    B, A = m.lora_from_weight(W, 64)
    assert B.shape == (280, 64) and A.shape == (64, 300)
    Wl = r.normal(size=(300, 280)) @ np.eye(280)
    assert m.lora_recon_error(Wl, 10 ** 6) < 1e-10  # rank clipped -> exact


@needs_torch
def test_torch_parity_and_folding():
    X, Y = _data()
    na, ta = m.RidgeAccumulator(40, 24), m.RidgeAccumulator(40, 24, backend="torch")
    na.add_chunked(X, Y, 50)
    ta.add_chunked(torch.tensor(X), torch.tensor(Y), 50)
    for mode in ("affine", "weight_only", "zero_intercept"):
        Wn, bn = na.solve(0.5, mode)
        Wt, bt = ta.solve(0.5, mode)
        assert np.allclose(Wn, Wt.numpy(), atol=1e-9) and np.allclose(bn, bt.numpy(), atol=1e-9)
    Wt, bt = ta.solve(0.5)
    B, A = m.lora_from_weight(Wt, 16)
    Wn, _ = na.solve(0.5)
    Bn, An = m.lora_from_weight(Wn, 16)
    assert np.allclose((B @ A).numpy(), Bn @ An, atol=1e-8)
    Ba, Aa = m.fold_intercept_rank_augmented(B, A, bt)
    x = torch.randn(7, 40, dtype=torch.float64)
    xa = torch.cat([x, torch.ones(7, 1, dtype=torch.float64)], 1)
    assert torch.allclose(xa @ (Ba @ Aa).T, x @ (B @ A).T + bt, atol=1e-10)
    mix = m.combine_ocd_stats(ta, ta, 0.1)
    assert abs(m.effective_free_share(ta, ta, mix) - 0.1) < 1e-12


def test_suite_prompt_and_split_integrity():
    facts = m.build_facts(7)
    prompt = m.build_system_prompt(facts)
    lo, hi = m.PROMPT_TOKEN_RANGE
    assert lo <= m.est_tokens(prompt) <= hi
    qs = m.build_query_suite(facts, 1234)
    assert qs == m.build_query_suite(facts, 1234)  # deterministic
    rep = m.suite_split_report(qs)
    assert rep["total"] >= 300 and rep["covered"] > 0 and rep["confusion"] > 0 and rep["uncovered"] > 0
    assert len(rep["covered_sections"]) >= 6 and rep["confusion_cross_section"] and rep["unique_ids"]
    vals = m.all_rule_values(facts)
    assert len(vals) == len(facts)
    for q in qs:
        if q["kind"] == "covered":
            assert q["answer"] in vals and q["answer"] in prompt
        elif q["kind"] == "confusion":
            assert q["answer"] == "UNDEFINED" and q["distractors"] and q["entity_section"] != q["section"]
        else:
            assert q["answer"] not in vals
    cal = m.build_query_suite(facts, 1234, split="cal")
    assert not {q["prompt"] for q in cal if q["kind"] == "covered"} & {q["prompt"] for q in qs if q["kind"] == "covered"}


def test_scoring_and_decide():
    facts = m.build_facts(7)
    qs = m.build_query_suite(facts, 1234)
    vals = m.all_rule_values(facts)
    perfect = [q["answer"] for q in qs]
    agg = m.aggregate_arm(qs, perfect, vals)
    assert agg["covered_acc"] == agg["confusion_acc"] == agg["uncovered_acc"] == 100.0 and agg["bleed_count"] == 0
    bad = [(q["distractors"][0] if q["kind"] == "confusion" else q["answer"]) for q in qs]
    assert m.aggregate_arm(qs, bad, vals)["confusion_rate"] == 100.0
    t = {"covered_acc": 95.0, "confusion_rate": 2.0}
    z = {"uncovered_acc": 90.0}
    good = {"kl_mean": 0.05, "covered_acc": 94.0, "confusion_rate": 3.0, "uncovered_acc": 90.0, "bleed_count": 0}
    assert m.decide({"a": good}, t, z)["verdict"] == m.VERDICT_GO
    for k, v in (("kl_mean", 0.2), ("covered_acc", 90.0), ("bleed_count", 1), ("uncovered_acc", 80.0)):
        assert m.decide({"a": {**good, k: v}}, t, z)["verdict"] == m.VERDICT_STOP


def test_break_even():
    r = {c: m.break_even(3500, 600.0, 3000.0, 40.0, 32, c) for c in (1, 4, 16)}
    assert r[1]["prefill_tokens_saved_per_query"] == 3500
    assert r[1]["break_even_queries"] >= r[4]["break_even_queries"] >= r[16]["break_even_queries"] > 0
    assert m.break_even(3500, 600.0, 3000.0, 40.0, 32, 1, cache_hit_rate=1.0)["break_even_queries"] is None
    man = m.local_ab_manifest("x", 3500, ["a/b_r64.gguf"], list(r.values()))
    assert man["concurrency"] == [1, 4, 16] and {h["name"] for h in man["hosts"]} == {"mi210", "cool-48t"}


def test_budget_guard_enforced():
    t = [0.0]
    g = m.BudgetGuard(clock=lambda: t[0])
    assert g.limit_s() <= 3600 * 0.9 + 1e-6
    g.check("ok")
    t[0] = g.limit_s() - 10
    g.check("ok-near")
    with pytest.raises(m.BudgetExceeded):
        g.check("lookahead", expected_next_s=20)
    t[0] = g.limit_s() + 1
    with pytest.raises(m.BudgetExceeded):
        g.check("over")
    assert g.cu_used() <= m.HARD_MAX_CU
    with pytest.raises(ValueError):
        m.BudgetGuard(max_g4_hours=1.5)
    with pytest.raises(ValueError):
        m.BudgetGuard(max_cu=20.0)
    g2 = m.BudgetGuard(max_cu=2.0, cu_per_hour=15.0, clock=lambda: t[0])
    assert g2.limit_s() < 2.0 / 15.0 * 3600.0


def test_cli_rejects_over_cap(capsys):
    assert m.main(["--dry-run", "--max-cu", "16", "--out-dir", "/tmp/_ocd_never"]) == 2


def test_dry_run_end_to_end(tmp_path):
    out, tar = tmp_path / "out", tmp_path / "ocd_ap_lora_out.tar.gz"
    assert m.main(["--dry-run", "--out-dir", str(out), "--tar-path", str(tar)]) == 0
    rc = json.loads((out / "receipt.json").read_text())
    assert rc["verdict"] in (m.VERDICT_GO, m.VERDICT_STOP) and rc["schema"] == m.SCHEMA
    assert rc["live_evidence"] is False and rc["promotable"] is False
    assert {c["concurrency"] for c in rc["break_even"]} == {1, 4, 16}
    assert rc["suite"]["total"] >= 300
    assert all(f"ocd_mix_r{r}" in rc["arms"] for r in m.RANKS)
    assert rc["budget"]["cu_used"] <= m.HARD_MAX_CU
    sums = (out / "SHA256SUMS").read_text()
    assert "heldout_queries.json" in sums and "local_ab_manifest.json" in sums
    assert tar.exists() and not tar.with_name(tar.name + ".tmp").exists()
    with tarfile.open(tar) as tf:
        names = tf.getnames()
    assert any(n.endswith("receipt.json") for n in names) and any(n.endswith("SHA256SUMS") for n in names)
    outer = json.loads((tmp_path / "out.receipt.json").read_text())
    assert outer["tar_sha256"] == m.sha256_file(tar) and outer["verdict"] == rc["verdict"]
    for rel, h in rc["sha256sums"].items():
        assert m.sha256_file(out / rel) == h


def test_budget_abort_writes_receipt(tmp_path, monkeypatch):
    def boom(args, guard, out_dir):
        raise m.BudgetExceeded("simulated")
    monkeypatch.setattr(m, "run_dry", boom)
    out = tmp_path / "o"
    assert m.main(["--dry-run", "--out-dir", str(out), "--tar-path", str(tmp_path / "t.tar.gz")]) == 0
    rc = json.loads((out / "receipt.json").read_text())
    assert rc["verdict"] == m.VERDICT_STOP and "simulated" in rc["aborted"]
