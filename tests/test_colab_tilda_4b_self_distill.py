"""Offline tests for colab_tilda_4b_self_distill (runs from staging dir or EIR tests/)."""
import importlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parents[1] / "scripts" / "colab_prep" if len(HERE.parents) > 1 else HERE):
    if (d / "colab_tilda_4b_self_distill.py").exists():
        sys.path.insert(0, str(d))
        SCRIPT = d / "colab_tilda_4b_self_distill.py"
        break
m = importlib.import_module("colab_tilda_4b_self_distill")


def test_dry_run_stdlib_only():
    r = subprocess.run([sys.executable, str(SCRIPT), "--dry-run"], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    assert j["dry_run"] and j["disjoint"] and j["torch_imported"] is False
    assert j["split_sizes"] == {"heldout": 150, "selection": 32, "train": 96}


def test_splits_disjoint_and_fail_closed():
    items = m.offline_items() + m.offline_items()[:50]  # duplicates are collapsed
    s = m.build_disjoint_splits(items, 96, 32, 150)
    assert [len(s[k]) for k in ("train", "selection", "heldout")] == [96, 32, 150]
    m.assert_disjoint(s)
    bad = {"train": s["train"], "selection": s["selection"] + s["train"][:1], "heldout": s["heldout"]}
    with pytest.raises(AssertionError):
        m.assert_disjoint(bad)
    with pytest.raises(AssertionError):
        m.assert_disjoint({"train": s["train"] + s["train"][:1], "selection": [], "heldout": []})
    with pytest.raises(ValueError):
        m.build_disjoint_splits(m.offline_items(20), 96, 32, 150)
    # whitespace/case variants are the same question
    assert m.question_hash("A  b") == m.question_hash(" a B")
    # heldout locked regardless of n_train
    assert m.build_disjoint_splits(m.offline_items(), 10, 5, 150)["heldout"] == s["heldout"]


def test_verifier():
    assert m.verify_answer("so \\boxed{1,234.0}", "1234")[0]
    assert m.verify_answer("work\n#### 42", "42")[0]
    ok, d = m.verify_answer("<think>maybe \\boxed{7}</think> The answer is 18.", "18")
    assert ok and d["source"] == "last_number"
    assert not m.verify_answer("<think>\\boxed{18}</think> I give up", "18")[0]
    ok, d = m.verify_answer("<think>still thinking \\boxed{18}", "18", truncated=True)
    assert not ok and d["truncated"] and d["invalid"]
    ok, d = m.verify_answer("long reasoning 5 6 7", "7", truncated=True)
    assert not ok and d["invalid"]
    assert m.extract_final_answer("no digits here")["invalid"]
    assert m.extract_final_answer("\\boxed{\\frac{1}{2}}")["answer"] == "2"  # last numeric token in box


torch = pytest.importorskip("torch")


def _lp(n, v, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(n, v, generator=g, dtype=torch.float64), -1)


def test_mixture_arithmetic_not_geometric():
    lt, lr = _lp(6, 40, 1), _lp(6, 40, 2)
    lam = 0.3
    got = m.tilda_mixture_logprobs(lt.float(), lr.float(), lam).double()
    naive = torch.log(lam * lt.exp() + (1 - lam) * lr.exp())
    geo = torch.log_softmax(lam * lt + (1 - lam) * lr, -1)
    assert torch.allclose(got, naive, atol=1e-5)
    assert not torch.allclose(got, geo, atol=1e-3)
    assert torch.allclose(got.exp().sum(-1), torch.ones(6, dtype=torch.float64), atol=1e-5)
    assert m.tilda_mixture_logprobs(lt, lr, 1.0) is lt
    assert m.tilda_mixture_logprobs(lt, lr, 0.0) is lr


def test_jsd_chunked_exact():
    lg = torch.randn(23, 50, dtype=torch.float64)
    tg = _lp(23, 50, 3)
    mask = torch.ones(23)
    mask[::4] = 0
    p, q = torch.log_softmax(lg, -1), tg
    M = 0.5 * (p.exp() + q.exp())
    ref = 0.5 * (p.exp() * (p - M.log())).sum(-1) + 0.5 * (q.exp() * (q - M.log())).sum(-1)
    ref = (ref * mask.double()).sum() / mask.sum()
    got = m.jsd_divergence_chunked(lg.float(), tg.float(), mask, chunk_tokens=7)
    assert abs(float(got) - float(ref)) < 1e-5
    same = m.jsd_divergence_chunked(lg, torch.log_softmax(lg, -1), mask, chunk_tokens=5)
    assert abs(float(same)) < 1e-6
    lg.requires_grad_(True)
    m.jsd_divergence_chunked(lg.float(), tg.float(), mask, 8).backward()
    assert torch.isfinite(lg.grad).all()


def test_grpo_all_wrong_zero_grad():
    s = torch.randn(4, 9, requires_grad=True)
    ref = s.detach().clone()
    loss = m.grpo_loss(s, s.detach(), ref, torch.zeros(4), torch.ones(4, 9))
    loss.backward()
    assert torch.isfinite(loss) and float(s.grad.abs().max()) == 0.0
    s2 = torch.randn(4, 9, requires_grad=True)
    l2 = m.grpo_loss(s2, s2.detach(), s2.detach(), torch.tensor([1., 0, 0, 0]), torch.ones(4, 9))
    l2.backward()
    assert torch.isfinite(l2) and float(s2.grad.abs().sum()) > 0


def test_stats_and_verdict():
    assert m.pass_at_k(4, 0, 4) == 0.0 and m.pass_at_k(4, 1, 4) == 1.0
    assert abs(m.pass_at_k(4, 1, 1) - 0.25) < 1e-12
    a = np.ones(150)
    b = np.zeros(150)
    ci = m.paired_bootstrap_ci(a, b)
    assert ci["delta"] == 1.0 and ci["ci_lo"] == 1.0
    rng = np.random.RandomState(0)
    x = rng.rand(150)
    ci2 = m.paired_bootstrap_ci(x + 0.05, x)
    assert ci2["ci_lo"] <= 0.05 <= ci2["ci_hi"] and ci2["n_boot"] == 2000
    h = m.length_histogram([1, 2, 3, 4, 100], [0, 0, 0, 0, 1])
    assert h["min"] == 1 and h["max"] == 100 and h["p50"] == 3 and h["truncation_rate"] == 0.2
    assert m.go_drop_verdict(0.035, 0.01, 0.80, 0.805)["verdict"] == "GO"
    assert m.go_drop_verdict(0.025, 0.01, 0.8, 0.8)["verdict"] == "DROP"
    assert m.go_drop_verdict(0.04, -0.001, 0.8, 0.8)["verdict"] == "DROP"
    assert m.go_drop_verdict(0.04, 0.01, 0.78, 0.8)["verdict"] == "DROP"
    best = m.choose_lambda_star({0.25: {"acc": .5, "mean_len": 900, "truncation_rate": .1},
                                 0.5: {"acc": .5, "mean_len": 700, "truncation_rate": .2},
                                 0.75: {"acc": .4, "mean_len": 100, "truncation_rate": 0}})
    assert best == 0.5


def test_pack_atomic(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    (w / "a.txt").write_text("x")
    out = m.pack_outputs(w, {"status": "partial"}, str(tmp_path / "o.tar.gz"))
    with tarfile.open(out) as tf:
        names = tf.getnames()
    assert "SHA256SUMS" in names and f"{m.PILOT_ID}.json" in names


def test_chunked_lm_head_matches_dense():
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 40, bias=False)
    hs = torch.randn(19, 8, requires_grad=True)
    ht, hr = torch.randn(19, 8), torch.randn(19, 8)
    ids = torch.randint(0, 40, (19,))
    for lam in (0.0, 0.5, 1.0):
        lt = torch.log_softmax(head(ht), -1)
        lr = torch.log_softmax(head(hr), -1)
        tgt = m.tilda_mixture_logprobs(lt, lr, lam)
        ref = m.jsd_divergence_chunked(head(hs), tgt, torch.ones(19), 128) * 19
        got = m.tilda_chunked_loss(head, hs, ht, hr, lam, chunk_tokens=5)
        assert abs(float(got) - float(ref)) < 1e-4
    got.backward()
    assert torch.isfinite(hs.grad).all()
    dense = torch.log_softmax(head(hs), -1).gather(-1, ids[:, None])[:, 0]
    ch = m.chosen_logprobs_chunked(head, hs, ids, chunk_tokens=6)
    assert torch.allclose(dense, ch, atol=1e-5)
    ch.sum().backward()


def test_eval_defaults():
    a = m.build_parser().parse_args([])
    assert a.max_new_tokens == 768 and m.CHUNK_TOKENS == 128


def test_cli_defaults_batched():
    a = m.build_parser().parse_args([])
    assert a.steps == 8 and a.batch_items == 8 and a.max_runtime_sec == 11400


def _fake_torch(gb):
    class P:
        total_memory = gb * 2**30

    class C:
        @staticmethod
        def get_device_properties(i):
            return P

    class T:
        cuda = C
    return T


def test_pick_batches():
    assert m.pick_train_batch(_fake_torch(80), 8) == 8
    assert m.pick_train_batch(_fake_torch(40), 8) == 4
    assert m.pick_train_batch(_fake_torch(40), 2) == 2
    assert m.pick_eval_batch(_fake_torch(80)) == 24
    assert m.pick_eval_batch(_fake_torch(24)) == 8


class _DL:
    def check(self):
        pass


def test_evaluate_oom_halves_batch():
    calls = []

    class Ctx:
        torch = torch
        deadline = _DL()

        def generate(self, qs, n, max_new, seed):
            calls.append(len(qs))
            if len(qs) > 2:
                raise torch.cuda.OutOfMemoryError("oom")
            return [{"ids": [1], "finished": True, "text": "\\boxed{1}"} for _ in qs for _ in range(n)]
    items = [{"question": f"q{i}", "answer": "1"} for i in range(5)]
    ev = m.evaluate(Ctx(), items, 2, 8, 0, batch_items=8)
    assert calls[:3] == [5, 2, 2] or calls[0] == 5 and 2 in calls
    assert ev["avg_at_k"] == 1.0


def test_train_arm_batched_step(monkeypatch):
    gen_calls = []

    class Model:
        def __init__(self):
            self.w = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return [self.w]

        def disable_adapter(self):
            import contextlib
            return contextlib.nullcontext()

    class Ctx:
        pass
    ctx = Ctx()
    ctx.torch = torch
    ctx.deadline = _DL()
    ctx.model = Model()

    def gen(qs, n, max_new, seed):
        gen_calls.append((list(qs), n, seed))
        return [{"ids": [1, 2], "finished": True, "text": "\\boxed{1}"} for _ in qs for _ in range(n)]
    ctx.generate = gen
    ctx.prompt_ids = lambda q, hint=None: None

    def hidden(p, ids, grad):
        return ctx.model.w * torch.ones(2, 3), ids
    ctx.hidden_on = hidden
    ctx.lm_head = None
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None, raising=False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0, raising=False)
    monkeypatch.setattr(m, "tilda_chunked_loss", lambda *a, **k: (ctx.model.w * 2).sum())
    items = [{"question": f"q{i}", "answer": "1"} for i in range(6)]
    lg = m.train_arm(ctx, "TILDA", 0.5, 1, items, 2, 3, 8, batch_items=4)
    assert len(gen_calls) == 2 and all(len(c[0]) == 4 and c[1] == 3 for c in gen_calls)
    assert lg["groups"] == 8 and len(lg["losses"]) == 2 and lg["all_wrong"] == 0


def test_pack_outputs_excludes_pt(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "adapter.pt").write_bytes(b"x" * 1000)
    (work / "small.json").write_text("{}")
    out = tmp_path / "o.tar.gz"
    m.pack_outputs(work, {"status": "ok"}, str(out))
    with tarfile.open(out) as tf:
        names = tf.getnames()
    assert f"{m.PILOT_ID}.json" in names and "small.json" in names
    assert not any(n.endswith(".pt") for n in names)


def test_resume_flags_parse():
    a = m.build_parser().parse_args(["--skip-parity", "--fixed-lambda", "0.5"])
    assert a.skip_parity is True and a.fixed_lambda == 0.5
    b = m.build_parser().parse_args([])
    assert b.skip_parity is False and b.fixed_lambda is None
