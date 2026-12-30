import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "colab_prep"))
import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import colab_memsp_qwen3_4b_replicate as m


def test_size_cost_no_refund_on_shrink():
    edits = [{"op": "delete", "id": "m0"}, {"op": "delete", "id": "m1"}]
    assert m.edits_tokens_added(edits) == 0
    assert m.size_cost(0, 10, 0.01) == 0.0


def test_size_cost_free_fill_and_charge():
    assert m.size_cost(8, 10, 0.1) == 0.0
    assert m.size_cost(30, 10, 0.1) == pytest.approx(2.0)


def test_writer_reward_invalid_over_budget():
    r, inv = m.writer_reward(0.9, 50, 120, 100, 10, 0.01)
    assert inv and r == m.INVALID_PENALTY == -0.5


def test_writer_reward_valid_subtracts_cost():
    r, inv = m.writer_reward(0.5, 30, 30, 100, 10, 0.01)
    assert not inv and r == pytest.approx(0.5 - 0.2)


def test_apply_edits_over_budget_and_malformed():
    b = m.new_bank()
    nb, ok, why = m.apply_edits(b, m.parse_edits('[{"op":"add","text":"a b c d"}]'), 3)
    assert not ok and why == "over_budget" and nb == b
    assert m.parse_edits("garbage") is None
    assert m.apply_edits(b, None, 10)[2] == "malformed"
    nb, ok, _ = m.apply_edits(b, m.parse_edits('[{"op":"add","text":"a b"}]'), 3)
    assert ok and m.bank_tokens(nb) == 2


def test_dq_all_equal_is_zero():
    assert m.debiased_discrimination([0.5] * 4, 4) == 0.0
    assert m.debiased_discrimination([1.0] * 4, 4) == 0.0


def test_dq_half_one_half_zero_is_one():
    assert m.debiased_discrimination([1, 1, 0, 0], 4) == pytest.approx(1.0)


def test_dq_binomial_noise_subtracted():
    p = [0.6, 0.4, 0.5, 0.5]
    pbar = 0.5
    vb = sum((x - pbar) ** 2 for x in p) / 4
    noise = sum(x * (1 - x) / 3 for x in p) / 4 * 3 / 4
    assert noise > 0
    assert m.debiased_discrimination(p, 4) == pytest.approx(min(1, max(0, 4 * max(0, vb - noise))))
    assert m.debiased_discrimination(p, 4) < 4 * vb  # noise reduced it


def test_proposer_reward_alpha():
    assert m.proposer_reward(0.0) == pytest.approx(0.2)
    assert m.proposer_reward(1.0) == pytest.approx(1.0)


TURNS = {"D1:1": "A: Bob owns a dog named Rex.", "D1:2": "A: That dog has a brown coat."}


def good(**kw):
    d = {"question": "What coat does Bob's dog have?", "answer": "brown", "evidence": ["D1:1", "D1:2"], "type": "multi_hop"}
    d.update(kw)
    return json.dumps(d)


def blind(q, texts):
    return "brown" if all(w in " ".join(texts) for w in ("brown", "Rex")) else "unknown"


def test_gates_accept_valid_multihop():
    ok, why, item = m.run_gates(good(), TURNS, set(), blind)
    assert ok and why == "ok" and item["answer"] == "brown"


def test_gates_reject_malformed_empty_duplicate():
    seen = set()
    assert m.run_gates("nope", TURNS, seen, blind)[1] == "format"
    assert m.run_gates(good(question=""), TURNS, seen, blind)[1] == "non_empty"
    assert m.run_gates(good(), TURNS, seen, blind)[0]
    assert m.run_gates(good(), TURNS, seen, blind)[1] == "dedup"


def test_gates_type_contract_and_blind_reader_and_leak():
    assert m.run_gates(good(type="single_hop"), TURNS, set(), blind)[1] == "type_contract"
    assert m.run_gates(good(), TURNS, set(), lambda q, t: "brown")[1] == "multihop_blind"
    assert m.run_gates(good(question="Is brown the coat?"), TURNS, set(), blind)[1] == "unique"


def test_tam_m_capping():
    r = [1.5, 0.5, 1.0]
    assert m.ratio_effective(r, 1.0, "TAM")[0] == [0.0, 0.5, 1.0]
    assert m.ratio_effective(r, -1.0, "TAM")[0] == [1.5, 0.0, 1.0]
    assert m.ratio_effective(r, 1.0, "M")[0] == [0.0, 0.0, 1.0]
    assert m.ratio_effective(r, 1.0, "cap-all")[0] == [1.2, 0.8, 1.0]
    assert m.ratio_effective(r, 1.0, "delete")[0] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        m.ratio_effective(r, 1.0, "bogus")


def test_k3_nonnegative_and_zero_at_equal():
    lp = [-1.0, -2.0, -0.3, -5.0]
    ref = [-1.5, -1.0, -0.3, -4.0]
    assert all(x >= 0 for x in m.k3_kl(lp, ref))
    assert m.k3_kl(lp, lp) == [0.0] * 4


def test_sampler_digest_deterministic():
    a = {"x": 1, "y": [1, 2]}
    assert m.sampler_digest(a) == m.sampler_digest({"y": [1, 2], "x": 1})
    assert m.sampler_digest(a) != m.sampler_digest({"x": 2, "y": [1, 2]})
    assert len(m.sampler_digest(a)) == 64


def test_token_f1_and_em():
    assert m.token_f1("The brown coat", "brown coat") == 1.0
    assert m.token_f1("red", "brown") == 0.0
    assert m.token_f1("brown dog", "brown coat") == pytest.approx(0.5)
    assert m.exact_match("Brown!", "brown") == 1.0
    assert not math.isnan(m.token_f1("", ""))


def test_train_test_disjoint_and_split_sizes():
    convs = m.make_synthetic_locomo()
    tr, te = m.split_train_test(convs)
    assert len(tr) == 4 and len(te) == 6 and sum(len(c["qa"]) for c in convs) == 60
    with pytest.raises(AssertionError):
        m.assert_disjoint(tr, tr)


def test_bm25_prefers_relevant():
    out = m.bm25_search("dog Rex", ["cats are nice", "Rex the dog barks", "weather"], 2)
    assert out[0] == "Rex the dog barks"


def test_go_drop():
    assert m.go_drop(3.0, 0.1, 0.1) == "GO"
    assert m.go_drop(2.9, 0.1, 0.0) == "DROP"
    assert m.go_drop(5.0, -0.1, 0.0) == "DROP"
    assert m.go_drop(5.0, 1.0, 0.11) == "DROP"


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    out, tar = tmp_path / "o", tmp_path / "c.tar.gz"
    assert m.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar)]) == 0
    stdout = capsys.readouterr().out
    assert any(ln.startswith("[summary] ") and json.loads(ln[10:]) for ln in stdout.splitlines())
    for ln in (out / "SHA256SUMS").read_text().splitlines():
        h, name = ln.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    rec = json.loads((out / "eval_receipt.json").read_text())
    steps = json.loads((out / "step_metrics.json").read_text())
    assert rec["n_test_questions"] == 36 or rec["n_test_questions"] > 0
    assert rec["verdict"] in ("GO", "DROP") and rec["train_test_disjoint"]
    assert len(steps) == 5 and all(s["sampler_digest"] == rec["sampler_digest"] for s in steps)
    assert rec["K"] == 4 and rec["n"] == 4 and rec["ratio_mode"] == "TAM"
    assert rec["memsp"]["macro_f1"] > rec["base"]["macro_f1"]
    with tarfile.open(tar) as tf:
        assert sorted(tf.getnames()) == ["SHA256SUMS", "eval_receipt.json", "step_metrics.json"]
    assert (out / "adapter").is_dir()


def test_evaluate_batches_active_sessions_with_independent_banks(capsys):
    class Policy:
        def __init__(self):
            self.calls = []

        def write_batch(self, requests, *, deterministic):
            assert deterministic
            self.calls.append([(conv["id"], sess["id"], list(bank["entries"].values()), budget)
                               for conv, sess, bank, budget in requests])
            return [(json.dumps([{"op": "add", "text": f"{conv['id']} {sess['id']}"}]), "writer")
                    for conv, sess, _, _ in requests]

        def solve(self, question, entries, tag):
            return " ".join(entries), "solver"

    convs = [
        {"id": "a", "sessions": [{"id": 1}, {"id": 2}],
         "qa": [{"question": "a", "answer": "a 1 a 2", "category": 1}]},
        {"id": "b", "sessions": [{"id": 1}],
         "qa": [{"question": "b", "answer": "b 1", "category": 2}]},
    ]
    policy = Policy()
    result = m.evaluate(policy, convs, {"budget_tokens": 10, "retrieval_k": 2}, "test")
    assert policy.calls == [[("a", 1, [], 10), ("b", 1, [], 10)], [("a", 2, ["a 1"], 20)]]
    assert [row["em"] for row in result["rows"]] == [1, 1]
    assert "(convs=2 qa=2)" in capsys.readouterr().out


def test_self_play_batches_solver_samples_and_previous_bank(monkeypatch):
    item = {"question": "What color?", "answer": "blue", "evidence": ["D1:1"]}
    monkeypatch.setattr(m, "run_gates", lambda *args: (True, "ok", item))

    class Policy:
        def propose(self, conv, sess, history):
            return [("proposal", "proposer")]

        def write_batch(self, requests, *, deterministic):
            assert not deterministic
            assert len(requests) == 2 and requests[0] == requests[1]
            return [(json.dumps([{"op": "add", "text": color}]), "writer") for color in ("blue", "red")]

        def solve_batch(self, requests, *, do_sample, temp, batch_size):
            assert do_sample and temp == 0.7 and batch_size == 16
            assert requests == [(item["question"], entries) for entries in (["blue"], ["red"], []) for _ in range(2)]
            self.solve_calls += 1
            return [(entries[0] if entries else "unknown", f"prompt {i}")
                    for i, (_, entries) in enumerate(requests)]

        def solve(self, question, entries, tag):
            pytest.fail("unexpected scalar solver call")

        def score_samples(self, samples, step):
            self.samples = samples

        def train_step(self, samples, cfg):
            return {"loss": 0, "clip_frac": 0, "kl_k3": 0, "samples": len(samples)}

    policy = Policy()
    policy.solve_calls = 0
    cfg = {"K": 2, "n": 2, "retrieval_k": 1, "budget_tokens": 10, "beta": 0.4,
           "alpha": 0.2, "size_lambda": 0.01, "max_train_samples": 20,
           "ratio_mode": "TAM", "sampler_digest": "test"}
    convs = [{"id": "a", "sessions": [{"id": 1, "turns": []}]}]
    metrics = m.self_play_step(policy, convs, 0, cfg, set())
    assert policy.solve_calls == 1
    assert [(s["prompt"], s["text"], s["raw"], s["grp"]) for s in policy.samples if s["role"] == "solver"] == [
        ("prompt 0", "blue", 1, "sol0"), ("prompt 1", "blue", 1, "sol0"),
        ("prompt 2", "red", 0, "sol1"), ("prompt 3", "red", 0, "sol1"),
    ]
    assert [s["raw"] for s in policy.samples if s["role"] == "writer"] == [1, 0]
    assert metrics["solver_f1"] == 0.5
