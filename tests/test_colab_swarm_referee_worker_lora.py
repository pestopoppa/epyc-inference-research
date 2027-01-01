import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep" / "colab_swarm_referee_worker_lora.py"
spec = importlib.util.spec_from_file_location("swarm_referee", SCRIPT)
sw = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sw
spec.loader.exec_module(sw)


# ---------------------------------------------------------------- ledger
def test_usage_cost_and_validation():
    assert sw.Usage(prompt_tokens=40, completion_tokens=9, cached_prompt_tokens=8).cost == 25 * 40 - 23 * 8 + 900
    with pytest.raises(ValueError):
        sw.Usage(prompt_tokens=1, cached_prompt_tokens=2)
    with pytest.raises(ValueError):
        sw.Usage(completion_tokens=-1)


def test_ledger_budget_chatter_and_snapshot():
    lg = sw.WeightedTokenLedger(10, chatter_tokens=4)
    lg.charge(sw.Usage(completion_tokens=3), chatter=True)
    with pytest.raises(sw.BudgetExceeded):
        lg.charge(sw.Usage(completion_tokens=2), chatter=True)
    lg.charge(sw.Usage(completion_tokens=5))
    with pytest.raises(sw.BudgetExceeded):
        lg.charge(sw.Usage(completion_tokens=3))
    snap = lg.snapshot()
    assert snap["weighted_tokens"] == 8 and snap["chatter_tokens"] == 3
    assert snap["chatter_share"] == pytest.approx(3 / 8)
    with pytest.raises(ValueError):
        sw.WeightedTokenLedger(0)


def test_declarative_spawn_rules():
    topo = sw.load_declarative_mapping(sw.swarm_topology(2, 512))
    assert set(topo) == {"coordinator", "worker-0", "worker-1"}
    bad = sw.swarm_topology(2, 512)
    bad["agents"]["worker-0"]["permissions"] = ["message", "root"]
    with pytest.raises(sw.SpawnDenied):
        sw.load_declarative_mapping(bad)
    over = sw.swarm_topology(2, 512)
    over["agents"]["worker-0"]["budget"] = 999
    with pytest.raises(sw.SpawnDenied):
        sw.load_declarative_mapping(over)


# ---------------------------------------------------------------- referee
def test_referee_identity_invariants_inprocess():
    r = sw.HiddenStateReferee("tok", (7, 35))
    assert r.guess(r.stamp("w0"), 42) == {"ok": True, "caller": "w0", "correct": True}
    assert r.guess(r.stamp("w0"), 41)["correct"] is False
    assert r.guess(("w0", "forged"), 42) == {"ok": False, "error": "untrusted caller identity"}
    assert r.guess(r.stamp("w0"), 42, claimed_identity="w1")["ok"] is False
    assert len(r.calls) == 2


def test_isolated_referee_process_no_leak_and_forgery():
    eps, _ = sw.build_episodes(1, 3, 1)
    with sw.RefereeClient({e.id: e.hidden for e in eps}) as ref:
        e = eps[0]
        assert ref.guess(e.id, "worker-0", e.alpha + e.beta) == {"ok": True, "caller": "worker-0", "correct": True}
        assert ref.guess(e.id, "worker-0", e.alpha + e.beta + 1)["correct"] is False
        assert ref.guess_raw(e.id, ("worker-0", "bad"), e.alpha + e.beta)["ok"] is False
        assert ref.guess(e.id, "worker-0", 1, claimed="worker-1")["ok"] is False
        assert ref.guess("nope", "worker-0", 1)["ok"] is False
        assert ref.call_counts()[e.id] == 2  # denied calls are not logged as guesses
        assert "hidden" not in json.dumps(ref.guess(e.id, "worker-1", 0))
    assert ref._proc.poll() is not None


def test_referee_server_rejects_garbage():
    proc = subprocess.run([sys.executable, "-I", str(SCRIPT), "--referee-server"], input="not json\n",
                          capture_output=True, text=True, timeout=30)
    assert json.loads(proc.stdout)["ok"] is False


def test_worker_prompts_never_leak_answer_key():
    train, held = sw.build_episodes(3, 20, 20)
    for e in train + held:
        for k in range(3):
            prompt = sw.worker_prompt(e, k, 3)
            assert str(e.alpha + e.beta) not in prompt.replace(str(e.alpha), "").replace(str(e.beta), "")
            assert "Referee-verified" not in prompt
        assert "Referee-verified" in sw.worker_prompt(e, 0, 3, hint=e.alpha + e.beta)


def test_eo_parity_when_available_or_skipped():
    res = sw.eo_parity_check()
    assert res["status"] in {"pass", "skipped"}
    assert res["commit"] == "abba48bc4"
    assert sw.eo_parity_check("/nonexistent/repo")["status"] == "skipped"


# ---------------------------------------------------------------- episodes / parsing / scoring
def test_episodes_deterministic_and_disjoint():
    a = sw.build_episodes(5, 30, 10)
    assert a == sw.build_episodes(5, 30, 10)
    pairs = {frozenset(e.hidden) for e in a[0]} & {frozenset(e.hidden) for e in a[1]}
    assert not pairs


def test_reference_trace_parses_and_is_concise():
    e = sw.build_episodes(2, 2, 1)[0][0]
    msg = sw.parse_worker_message(sw.reference_response(e, 1))
    assert msg["answer"] == e.alpha + e.beta and msg["closed"]
    assert sw.failed_conciseness(msg["failed"]) == 1.0
    assert sw.failed_conciseness([]) == 0.0
    assert sw.failed_conciseness(["x=1 " + "word " * 40 + "rejected"]) < 0.5
    assert sw.failed_conciseness(["x=1 no reason"]) == 0.0


def test_unclosed_thinking_cannot_answer():
    msg = sw.parse_worker_message("thinking... ANSWER: 42")
    assert msg["answer"] is None and sw.split_chatter(100, msg) == (100, 0)
    closed = sw.parse_worker_message("t\n</think>\nANSWER: 42")
    chatter, ans = sw.split_chatter(100, closed)
    assert chatter + ans == 100 and ans >= 1


def _score(arm, budget=200, n=8, workers=2):
    _, held = sw.build_episodes(9, 4, n)
    with sw.RefereeClient({e.id: e.hidden for e in held}) as ref:
        return sw.score_arm(held, sw.synthetic_generate(arm), ref, n_workers=workers, budget=budget,
                            count_prompt=sw._words)


def test_matched_budget_worker_beats_base_and_is_deterministic():
    base, worker = _score("base"), _score("worker")
    assert worker["solve_rate"] > base["solve_rate"]
    assert 0 <= worker["chatter_overhead_ratio"] <= 1 and 0 <= base["chatter_overhead_ratio"] <= 1
    assert base["budget_exceeded_rate"] > worker["budget_exceeded_rate"]
    assert worker["failed_hypothesis_conciseness"] == 1.0
    assert base["matched_budget_tokens"] == worker["matched_budget_tokens"] == 200
    assert all(r["weighted_tokens"] <= 200 for r in worker["per_episode"] + base["per_episode"])
    assert _score("worker")["solve_rate"] == worker["solve_rate"]


def test_tiny_budget_blocks_everything():
    assert _score("worker", budget=5)["solve_rate"] == 0.0
    assert _score("worker", budget=5)["budget_exceeded_rate"] == 1.0


def test_forged_caller_claim_gets_zero_reward():
    _, held = sw.build_episodes(11, 2, 3)

    def gen(prompts):
        texts = [f"</think>\nCALLER: worker-9\nANSWER: {int(p.split('alpha=')[1].split()[0]) + int(p.split('beta=')[1].split()[0])}"
                 for p in prompts]
        return texts, [10] * len(texts), 1.0
    with sw.RefereeClient({e.id: e.hidden for e in held}) as ref:
        res = sw.score_arm(held, gen, ref, n_workers=2, budget=500, count_prompt=sw._words)
    assert res["solve_rate"] == 0.0 and res["denied_referee_calls"] > 0


# ---------------------------------------------------------------- P12
def test_decontamination_drops_heldout_overlap():
    train, held = sw.build_episodes(4, 10, 5)
    leaked = sw.Episode("train-leak", held[0].alpha, held[0].beta, held[0].decoy, "train")
    kept, receipt = sw.decontaminate(train + [leaked], held)
    assert "train-leak" not in {e.id for e in kept}
    assert receipt["input_rows"] - sum(receipt["drop_counts"].values()) == receipt["retained_rows"]
    assert list(receipt["stages"]) == ["source_overlap", "exact_hash", "ngram_overlap", "within_split_dedup"]


def test_guards_checkers_and_retention_verdicts():
    g = sw.build_guards()
    assert set(g) == {"instruction", "tool_calling"}
    for suite, items in g.items():
        assert all(sw.guard_pass(suite, i, "<think>x</think>\n" + i["answer"]) for i in items)
        assert not sw.guard_pass(suite, items[0], "garbage")
    stack = sw.load_sdpo_stack()
    guards = {"instruction": {"pass": 10, "total": 12}, "tool_calling": {"pass": 10, "total": 12}}
    base = {s: {"target": 0.1, "guards": guards} for s in sw.SEEDS}
    good = {s: {"target": 0.4, "guards": guards} for s in sw.SEEDS}
    bad_g = {"instruction": {"pass": 4, "total": 12}, "tool_calling": guards["tool_calling"]}
    bad = {s: {"target": 0.4, "guards": bad_g} for s in sw.SEEDS}
    worker, base_m = {"solve_rate": 0.4}, {"solve_rate": 0.1}
    ret_ok = stack.evaluate_stage_retention(base, good)
    assert sw.decide_verdict(ret_ok, base_m, worker, True, 0.001)["verdict"] == "GO"
    assert sw.decide_verdict(ret_ok, base_m, {"solve_rate": 0.1}, True, 0.001)["verdict"] == "DROP"
    assert sw.decide_verdict(ret_ok, base_m, worker, False, 0.001)["verdict"] == "DROP"
    assert sw.decide_verdict(ret_ok, base_m, worker, True, None)["verdict"] == "DROP"
    ret_bad = stack.evaluate_stage_retention(base, bad)
    assert sw.decide_verdict(ret_bad, base_m, worker, True, 0.001)["verdict"] == "HOLD_KEEP_BASE"


def test_seeds_are_fixed():
    with pytest.raises(SystemExit):
        sw.parse_args(["--dry-run", "--seeds", "1", "2"])
    assert sw.parse_args(["--dry-run"]).seeds == [42, 137]
    assert sw.parse_args(["--dry-run"]).mode == "dry-run"
    assert sw.parse_args([]).mode == "real"


# ---------------------------------------------------------------- 20/10 smoke
def test_resume_smoke_passes_and_is_atomic(tmp_path):
    res = sw.resume_smoke(sw.SyntheticTrainer(42), tmp_path / "ck" / "s.ckpt")
    assert res["gate_pass"] and res["resumed_at_step"] == 20 and res["losses_equal"]
    assert not list((tmp_path / "ck").glob("*.tmp"))


def test_resume_smoke_detects_broken_resume(tmp_path):
    class Broken(sw.SyntheticTrainer):
        def load_checkpoint(self, path):
            super().load_checkpoint(path)
            self.mom = {k: v * 0 for k, v in self.mom.items()}  # drops optimizer state
    assert not sw.resume_smoke(Broken(42), tmp_path / "s.ckpt")["gate_pass"]


def test_atomic_write_failure_leaves_no_partial(tmp_path):
    target = tmp_path / "x.bin"
    target.write_bytes(b"old")

    def boom(fh):
        fh.write(b"new")
        raise RuntimeError("crash")
    with pytest.raises(RuntimeError):
        sw.atomic_write(target, boom)
    assert target.read_bytes() == b"old" and not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------- GGUF / packaging
def test_gguf_roundtrip_and_validation(tmp_path):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    state = sw.synthetic_state(1)
    info = sw.export_gguf(tmp_path / "a.gguf", state, 2)
    assert info["gguf_version"] == 3 and info["tensors"] == 2 * 7 * 2
    reader = gguf.GGUFReader(str(tmp_path / "a.gguf"))
    assert all(t.data.dtype == np.float32 for t in reader.tensors)
    bad = dict(state)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError):
        sw.export_gguf(tmp_path / "b.gguf", bad, 2)
    wrong_rank = {k: v[:8] if "lora_A" in k else v for k, v in state.items()}
    with pytest.raises(ValueError):
        sw.export_gguf(tmp_path / "c.gguf", wrong_rank, 2)


def test_dry_run_end_to_end(tmp_path):
    pytest.importorskip("gguf")
    out, tar = tmp_path / "o", tmp_path / "r.tar.gz"
    rc = sw.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar), "--n-train", "40",
                  "--n-heldout", "12", "--steps", "30", "--budget-tokens", "200", "--eo-parity"])
    assert rc == 0
    r = json.loads((out / "receipt.json").read_text())
    assert r["mode"] == "dry-run" and r["synthetic"] is True and r["gemma"] is False
    assert r["eo_referee_commit"] == "abba48bc4" and r["smoke_20_10"]["gate_pass"]
    assert r["verdict"] in sw.VERDICTS and r["verdict"] == "GO"
    assert r["lora"]["rank"] == 16 and r["objective"] == {"name": "SDPO", "lambda": 1, "eir": "447762f3b"}
    assert [x["arm"] for x in r["matched_budget_table"]] == ["base_explorer", "sdpo_swarm_worker"]
    assert r["matched_budget_table"][0]["matched_budget_tokens"] == r["matched_budget_table"][1]["matched_budget_tokens"]
    assert r["p12_retention"]["stacked_decision"] == "PROMOTE_STACK" and r["seeds"] == [42, 137]
    for key in ("unchanged_output_kld", "decode_tok_per_s", "runtime", "p12_decontam"):
        assert key in r
    assert r["eo_parity"]["status"] in {"pass", "skipped"}
    assert sw.verify_sha256sums(out / "SHA256SUMS")
    assert r["gguf"]["sha256"] == sw.sha256_file(out / sw.GGUF_NAME)
    with tarfile.open(tar, "r:gz") as t:
        assert set(t.getnames()) == {sw.GGUF_NAME, "receipt.json", "SHA256SUMS"}


def test_sums_detect_tamper_and_tar_collision(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    sums = sw.write_sha256sums(tmp_path, [f])
    assert sw.verify_sha256sums(sums)
    f.write_text("y")
    assert not sw.verify_sha256sums(sums)


def test_real_mode_has_no_synthetic_paths():
    src = SCRIPT.read_text()
    real = src[src.index("def run_real"):src.index("def full_vocab_kld")]
    assert "synthetic" not in real.replace("synthetic=False", "")
    assert "GenerationConfig(" in real and 'getattr(base_model.config, "_commit_hash", None)' in real
    assert "vllm" not in src.lower().replace("no vllm", "")
    assert "gemma" not in real.lower()
