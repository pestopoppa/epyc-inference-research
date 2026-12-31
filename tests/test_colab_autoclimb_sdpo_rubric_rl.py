"""Tests for COLAB-AUTOCLIMB-SDPO-RUBRIC-RL-1 (CPU only, no network/GPU)."""
import json
import sys
import time
from pathlib import Path

import pytest

from scripts.colab_prep import colab_autoclimb_sdpo_rubric_rl as m

TASK = m.offline_tasks(8)[0]  # f0(x) -> x + k


def _args(tmp_path, *extra):
    return m.build_parser().parse_args(["--dry-run", "--out-dir", str(tmp_path / "out"), *extra])


def test_reward_tiers_syntax_lt_partial_lt_full():
    syn = m.score_code(TASK["reference"] + "def (:\n", TASK)
    wrong = m.score_code(TASK["wrong"], TASK)
    edge = m.score_code(TASK["edge_bug"], TASK)
    full = m.score_code(TASK["reference"], TASK)
    assert syn["reward"] == 0.0 and not syn["syntax"]
    assert syn["reward"] < wrong["reward"] < edge["reward"] < full["reward"]
    assert edge["public_frac"] == 1.0 and edge["hidden_frac"] < 1.0 and not edge["full_pass"]
    assert full["full_pass"] and full["reward"] >= m.FULL_PASS_BONUS


def test_hygiene_rubric_penalizes_format():
    good = m.score_code(TASK["reference"], TASK)
    bad = m.score_code(TASK["reference"].replace("    ", "\t") + "print(1)  \n", TASK)
    assert bad["full_pass"] and bad["hygiene"] < good["hygiene"] and bad["reward"] < good["reward"]


def test_stage_weights_sum_to_one_and_shift_to_hidden():
    for w in m.STAGE_WEIGHTS:
        assert sum(w.values()) == pytest.approx(1.0)
    assert m.stage_weights(2)["hidden"] > m.stage_weights(0)["hidden"]
    assert m.stage_weights(99) == m.STAGE_WEIGHTS[-1]


def test_curriculum_progression():
    items = m.offline_tasks(24)
    assert max(t["difficulty"] for t in m.curriculum_pool(items, 0)) == 1
    assert max(t["difficulty"] for t in m.curriculum_pool(items, 2)) == 3
    assert m.advance_stage(0, [1, 1], window=4) == 0
    assert m.advance_stage(0, [0.7] * 4) == 1
    assert m.advance_stage(2, [1.0] * 8) == 2


def test_sandbox_timeout_and_isolation(tmp_path):
    t0 = time.time()
    r = m.run_sandboxed("while True:\n    pass\n", ["assert True"], [], timeout=1.0)
    assert r["timed_out"] and not r["exec_ok"] and time.time() - t0 < 6
    sc = m.score_code("while True:\n    pass\n", TASK, timeout=1.0)
    assert sc["timed_out"] and sc["reward"] < m.score_code(TASK["wrong"], TASK)["reward"]
    # exception at import does not crash the scorer; cwd is a throwaway dir
    r2 = m.run_sandboxed("raise RuntimeError('x')\n", ["assert True"], [])
    assert not r2["exec_ok"] and not r2["timed_out"]
    r3 = m.run_sandboxed("import os\nopen('leak.txt','w').write('x')\n", ["assert True"], [])
    assert r3["exec_ok"] and not Path("leak.txt").exists()


def test_train_eval_disjoint_and_fail_closed():
    tasks = m.offline_tasks(240)
    sp = m.build_disjoint_splits(tasks, 20, 8, 10)
    hs = {k: {m.task_hash(t) for t in v} for k, v in sp.items()}
    assert not (hs["train"] & hs["heldout"]) and not (hs["train"] & hs["selection"])
    assert [len(sp[k]) for k in ("train", "selection", "heldout")] == [20, 8, 10]
    # heldout locked independent of train size
    sp2 = m.build_disjoint_splits(tasks, 50, 8, 10)
    assert [t["task_id"] for t in sp2["heldout"]] == [t["task_id"] for t in sp["heldout"]]
    with pytest.raises(AssertionError):
        m.assert_disjoint({"a": sp["train"], "b": sp["train"][:1]})
    with pytest.raises(ValueError):
        m.build_disjoint_splits(tasks[:5], 20, 8, 10)


def test_offline_reference_and_bugs_behave_as_declared():
    for t in m.offline_tasks(16):
        assert m.score_code(t["reference"], t)["full_pass"], t["task_id"]
        e = m.score_code(t["edge_bug"], t)
        assert e["public_frac"] == 1.0 and not e["full_pass"], t["task_id"]
        assert m.score_code(t["wrong"], t)["public_frac"] < 1.0, t["task_id"]


def test_kl_estimators():
    k1, k3 = m.kl_k1_k3([-1.0, -2.0], [-1.0, -2.0])
    assert k1 == 0.0 and k3 == pytest.approx(0.0)
    k1, k3 = m.kl_k1_k3([-0.5, -0.5], [-1.0, -1.0])
    assert k1 == pytest.approx(0.5) and k3 > 0
    assert m.kl_k1_k3([], []) == (0.0, 0.0)


def test_sdpo_tam_stability_telemetry_dry_training():
    items = m.build_disjoint_splits(m.offline_tasks(240), 20, 8, 10)["train"]
    tele, ts = m.Telemetry(cu_per_hour=2.0), {"next_step": 0, "stage": 0, "recent": []}
    m.train_loop(m.DryTrainer(4), items, 4, tele, ts)
    assert ts["next_step"] == 4 and len(tele.steps) == 4
    assert tele.tam["groups"] == 16 and tele.tam["rollouts"] == 64
    assert all(s["reward_var"] >= 0 and s["k3"] > 0 for s in tele.steps)
    assert tele.cu_burn == pytest.approx(4.0 / 3600 * 2.0)
    assert sum(e["n"] for e in tele.ledger if e["kind"] == "zero_variance_group") == tele.tam["zero_variance_group"]
    g = m.stability_gates(tele)
    assert g["passed"], g
    tele.steps[0]["k3"] = 9.0
    assert not m.stability_gates(tele)["k3_within_limit"]
    tele.steps[0]["k3"] = float("nan")
    assert not m.stability_gates(tele)["finite"]
    assert not m.stability_gates(m.Telemetry())["passed"]


def test_zero_variance_group_is_discarded_and_ledgered():
    class Flat:
        def rollouts(self, batch, g, step):
            return [[{"text": "```python\n" + t["reference"] + "```", "finished": True} for _ in range(g)] for t in batch]

        def update(self, *a):
            return {"k1": 0.0, "k3": 0.0, "loss": 0.0, "step_sec": 1.0}
    tele, ts = m.Telemetry(), {"next_step": 0, "stage": 0, "recent": []}
    m.train_loop(Flat(), m.offline_tasks(6), 1, tele, ts, batch_items=2, group_size=3)
    assert tele.tam["zero_variance_group"] == 2 and len(tele.ledger) == 2
    assert tele.steps[0]["reward_var"] == 0.0 and not m.stability_gates(tele)["reward_variance_alive"]


def test_cu_cap_halts_training():
    items = m.offline_tasks(10)
    tele, ts = m.Telemetry(), {"next_step": 0, "stage": 0, "recent": []}
    m.train_loop(m.DryTrainer(10), items, 10, tele, ts, cu_cap_sec=2.0)
    assert ts["next_step"] == 2 and ts["halted"] == "cu_cap"


def test_smoke_gate_20_10(tmp_path):
    r = m.run(_args(tmp_path, "--smoke", "--n-boot", "100"))
    assert r["split_sizes"]["train"] == 20 and r["split_sizes"]["heldout"] == 10
    assert r["smoke_gate"] == {"train": 20, "eval": 10, "gate": "20/10", "passed": True}
    assert r["complete"] and m.verify_sums(Path(r["out_dir"]))
    bad = dict(r, split_sizes={"train": 19, "heldout": 10, "selection": 8})
    assert not m.smoke_gate(bad)["passed"]
    assert m.main(["--dry-run", "--smoke", "--n-boot", "50", "--out-dir", str(tmp_path / "o2")]) == 0


def test_drive_checkpoint_resume_matches_uninterrupted(tmp_path):
    common = ["--n-train", "20", "--n-select", "8", "--n-heldout", "6", "--steps", "6", "--n-boot", "50"]
    full = m.run(_args(tmp_path / "a", *common))
    drive = tmp_path / "drive"
    part = m.run(_args(tmp_path / "b", *common, "--drive-dir", str(drive), "--stop-at", "3"))
    assert part["train_steps_done"] == 3 and not part["complete"]
    assert (drive / "state.json").exists()
    res = m.run(_args(tmp_path / "c", *common, "--drive-dir", str(drive)))
    assert res["complete"] and res["train_steps_done"] == 6
    assert [s["reward_mean"] for s in res["telemetry"]["steps"]] == [s["reward_mean"] for s in full["telemetry"]["steps"]]
    assert res["succ"] == full["succ"]


def test_stale_or_foreign_state_ignored(tmp_path):
    m.save_state(tmp_path, {"x": 1})
    assert m.load_state(tmp_path)["x"] == 1
    assert m.load_state(tmp_path, max_age_sec=-1) is None
    st = json.loads((tmp_path / "state.json").read_text())
    st["task"] = "other"
    (tmp_path / "state.json").write_text(json.dumps(st))
    assert m.load_state(tmp_path) is None and m.load_state(None) is None


def test_only_arms_and_merge_results(tmp_path):
    common = ["--n-train", "20", "--n-select", "8", "--n-heldout", "6", "--steps", "2", "--n-boot", "50"]
    a = m.run(_args(tmp_path / "a", *common, "--only-arms", "base"))
    assert set(a["succ"]) == {"base"} and a["train_steps_done"] == 0 and "paired" not in a["eval"]
    assert not (Path(a["out_dir"]) / "autoclimb_sdpo_lora.gguf").exists()
    merged = tmp_path / "merge.json"
    merged.write_text(json.dumps({"succ": a["succ"]}))
    b = m.run(_args(tmp_path / "b", *common, "--only-arms", "autoclimb_sdpo", "--merge-results", str(merged)))
    assert set(b["succ"]) == {"base", "autoclimb_sdpo"} and b["succ"]["base"] == a["succ"]["base"]
    assert "paired" in b["eval"] and b["complete"]
    with pytest.raises(SystemExit):
        m.build_parser().parse_args(["--only-arms", "nope"])


def test_pass_stats_and_mcnemar():
    assert m.pass_at_k(8, 0, 1) == 0.0 and m.pass_at_k(8, 8, 1) == 1.0
    assert m.pass_at_k(8, 2, 1) == pytest.approx(0.25)
    assert m.pass_at_k(8, 1, 8) == 1.0
    succ = {"base": [[1, 0, 0, 0, 0, 0, 0, 0], [0] * 8, [1] * 8, [0] * 8],
            "autoclimb_sdpo": [[1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1], [1] * 8, [1] * 8]}
    e = m.eval_metrics(succ, 8, 200)
    b, t = e["arms"]["base"], e["arms"]["autoclimb_sdpo"]
    assert b["pass@1"] == pytest.approx((1 / 8 + 0 + 1 + 0) / 4)
    assert b["pass@8"] == pytest.approx(0.5) and t["pass@8"] == pytest.approx(1.0)
    p = e["paired"]
    assert p["pass@1_delta"]["delta"] > 0 and p["pass@1_delta"]["ci_lo"] <= p["pass@1_delta"]["ci_hi"]
    assert p["pass@8_delta"]["delta"] == pytest.approx(0.5)
    assert p["mcnemar_sample0"]["b"] == 0 and p["mcnemar_sample0"]["c"] == 1
    assert m.mcnemar_exact(0, 0)["p_exact"] == 1.0
    assert m.mcnemar_exact(0, 10)["p_exact"] == pytest.approx(2 / 1024)
    assert m.mcnemar_exact(5, 5)["p_exact"] == 1.0


def test_dry_policy_autoclimb_beats_base():
    held = m.build_disjoint_splits(m.offline_tasks(240), 20, 8, 20)["heldout"]
    e = m.eval_metrics({a: m.eval_arm_dry(a, held) for a in m.ARMS}, 8, 100)
    assert e["arms"]["autoclimb_sdpo"]["pass@1"] > e["arms"]["base"]["pass@1"]


def test_gguf_lora_roundtrip_and_corruption(tmp_path):
    t = m.synthetic_lora_tensors()
    p = tmp_path / "x.gguf"
    digest = m.write_gguf_lora(p, t)
    assert p.read_bytes()[:4] == b"GGUF" and digest == m.sha256_file(p)
    info = m.verify_gguf_lora(p)
    assert info["version"] == 3 and info["n_tensors"] == len(t) == 16 and info["r"] == 16
    assert info["meta"]["adapter.lora.alpha"] == 32.0 and info["meta"]["general.type"] == "adapter"
    assert all(n.endswith((".lora_a", ".lora_b")) for n in info["tensor_names"])
    raw = p.read_bytes()
    for blob, exc in ((b"XXXX" + raw[4:], "magic"), (raw[:4] + b"\x02\x00\x00\x00" + raw[8:], "version"),
                      (raw[:-64], "bad tensor")):
        p.write_bytes(blob)
        with pytest.raises(ValueError, match=exc):
            m.verify_gguf_lora(p)


def test_export_sha256sums_and_tar(tmp_path):
    import tarfile
    r = m.run(_args(tmp_path, "--smoke", "--n-boot", "50", "--out-tar", str(tmp_path / "o.tar.gz")))
    out = Path(r["out_dir"])
    assert {p.name for p in out.iterdir()} >= {"eval_receipt.json", "SHA256SUMS", "autoclimb_sdpo_lora.gguf"}
    lines = (out / "SHA256SUMS").read_text().splitlines()
    assert any(x.endswith("  autoclimb_sdpo_lora.gguf") for x in lines)
    assert m.verify_sums(out)
    rec = json.loads((out / "eval_receipt.json").read_text())
    assert rec["gguf_lora"]["sha256"] == m.sha256_file(out / "autoclimb_sdpo_lora.gguf")
    assert rec["lora"] == {"r": 16, "alpha": 32, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"], "uniform": True}
    assert rec["cu_burn_exact"] == rec["telemetry"]["cu_burn"]
    with tarfile.open(r["tar"]) as tf:
        assert {"SHA256SUMS", "eval_receipt.json", "autoclimb_sdpo_lora.gguf"} <= set(tf.getnames())
    (out / "autoclimb_sdpo_lora.gguf").write_bytes(b"corrupt")
    assert not m.verify_sums(out)


def test_dry_run_imports_no_heavy_deps(tmp_path):
    m.run(_args(tmp_path, "--smoke", "--n-boot", "50"))
    assert not any(x in sys.modules for x in ("torch", "vllm", "peft", "datasets"))


def test_tam_ratio_gradients_and_ledger():
    torch = pytest.importorskip("torch")
    rows = [torch.tensor([-1.0, -1.0, -2.0], requires_grad=True),
            torch.tensor([-4.0, -3.0], requires_grad=True)]
    records = [([-3.0, -2.0, -2.0], [1.0, 3.0, 1.0]),
               ([-3.0, -2.0], [1.0, 3.0])]
    identities = [("adapter", "positive", [1], [2, 3, 4]),
                  ("adapter", "negative", [1], [2, 3])]
    digests = [m.sampler_digest(*identity, *record)
               for identity, record in zip(identities, records, strict=True)]
    rewards = torch.tensor([1.0, 0.0])
    loss, ledger = m.stability_grpo_loss(rows, rewards, records, identities, digests, beta=0)
    gradients = torch.autograd.grad(loss, rows)
    scale = (0.5 / (0.5 + 1e-6)) / 5
    assert gradients[0].tolist() == pytest.approx([-2 * scale, 0, -scale])
    assert gradients[1].tolist() == pytest.approx([0, torch.exp(torch.tensor(-1.0)).item() * scale])
    assert ledger["out_of_window"] == 4
    assert ledger["deleted_tokens"] == 2
    assert ledger["capped_tokens"] == 1
    assert ledger["positive_deleted_tokens"] == 1
    for kl, expected in (("k1", -1.0), ("k3", torch.expm1(torch.tensor(1.0)).item())):
        regularized, _ = m.stability_grpo_loss(rows, rewards, records, identities, digests, kl=kl, beta=0.1)
        assert torch.autograd.grad(regularized, rows)[0][1].item() == pytest.approx(0.1 * expected / 5)
    with pytest.raises(ValueError, match="provenance mismatch"):
        m.stability_grpo_loss(rows, rewards, records, identities, digests[::-1])


def test_real_orchestration_without_drive(tmp_path, monkeypatch):
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    safetensors = pytest.importorskip("safetensors.numpy")

    def save_adapter(path):
        adapter = Path(path)
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}")
        safetensors.save_file({
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((16, 32), np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones((32, 16), np.float32),
        }, str(adapter / "adapter_model.safetensors"))

    def train(trainer, items, steps, tele, state, *args, **kwargs):
        state["next_step"] = steps
        tele.record_step(0, 0, [[0.0, 1.0]], 0.0, 0.0, 1.0, 1.0, 0.5)

    def evaluate(args, held, adapters, n):
        assert n == 64
        assert adapters == {"base": None, "autoclimb_sdpo": Path(args.out_dir) / "adapter"}
        assert (adapters["autoclimb_sdpo"] / "adapter_model.safetensors").is_file()
        yield "base", [[1] + [0] * (n - 1) for _ in held]
        yield "autoclimb_sdpo", [[0] * n for _ in held]

    monkeypatch.setattr(m, "load_mbpp_tasks", m.offline_tasks)
    monkeypatch.setattr(m, "TorchTrainer", lambda *_: SimpleNamespace(
        model=SimpleNamespace(save_pretrained=save_adapter),
        torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)),
    ))
    monkeypatch.setattr(m, "train_loop", train)
    monkeypatch.setattr(m, "eval_arms_vllm", evaluate)
    args = m.build_parser().parse_args(["--smoke", "--n-boot", "10", "--out-dir", str(tmp_path)])
    receipt = m.run(args)
    assert receipt["stability"]["passed"]
    assert not receipt["coverage"]["passed"]
    assert receipt["coverage"]["delta"][64] == -1.0
    assert receipt["gguf_lora"]["n_tensors"] == 2
    assert m.verify_sums(tmp_path)


def test_real_update_with_cpu_tensors(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    trainer = m.TorchTrainer.__new__(m.TorchTrainer)
    learner = torch.nn.Parameter(torch.tensor([2.0, -2.0]))
    head = torch.nn.Identity()
    trainer.torch = torch
    trainer.args = m.build_parser().parse_args([])
    trainer.model = SimpleNamespace(base_model=SimpleNamespace(model=SimpleNamespace(lm_head=head)),
                                    disable_adapter=nullcontext)
    trainer.params = [learner]
    trainer.opt = torch.optim.SGD(trainer.params, lr=0.1)
    prompt = torch.tensor([[10]])
    trainer.tok = lambda *args, **kwargs: SimpleNamespace(input_ids=prompt)
    monkeypatch.setattr(trainer, "_chat", lambda task, hint: task["text"])
    monkeypatch.setattr(trainer, "_hidden", lambda prompt, ids, grad: (
        (learner if grad else torch.zeros_like(learner)).unsqueeze(0), torch.tensor(ids)
    ))
    rolls = []
    for token in range(2):
        identity = ("adapter", str(token))
        record = m.sampler_statistics(head, torch.zeros((1, 2)), torch.tensor([token]))
        rolls.append({"ids": [token], "prompt": prompt, "identity": identity, "sampler": record,
                      "digest": m.sampler_digest(*identity, [10], [token], *record)})
    initial = learner.detach().clone()
    result = trainer.update([TASK], [rolls], [[1.0, 0.0]], [[1, 1]], 0)
    assert result["sampler_ledger"]["deleted_tokens"] == 1
    assert result["k3"] > 0
    assert torch.isfinite(learner).all()
    assert not torch.equal(learner, initial)
