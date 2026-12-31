"""Tests for COLAB-RSIGALAXY-HARNESS-DISTILL-LORA-1 (CPU, offline, deterministic)."""
import hashlib
import importlib.util
import json
import struct
import sys
import tarfile
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep" / "colab_rsigalaxy_harness_distill_lora.py"
_spec = importlib.util.spec_from_file_location("colab_rsigalaxy_harness_distill_lora", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m
_spec.loader.exec_module(m)
sdpo = m.sdpo


def _run(tmp_path, *extra, name="o"):
    out = tmp_path / name
    return m.run(m.parse_args(["--dry-run", "--out-dir", str(out), *extra])), out


# ---- EviMap multi-trial filter
def test_jeffreys_and_classification():
    assert m.jeffreys(1, 1) == pytest.approx(0.75)
    assert m.classify_trace([1, 1, 1, 1]) == "stable_pass"
    assert m.classify_trace([1, 1]) == "stable_pass"
    assert m.classify_trace([0, 0]) == "stable_fail"
    assert m.classify_trace([1, 0, 1, 1]) == "unstable"
    assert m.classify_trace([1]) == "unstable"  # single trial never stable


def test_flaky_single_pass_rejected_and_counted():
    ev = m.evimap_filter(m.builtin_traces())
    assert ev["rejected_flaky_single_pass"] == 6  # k=1 (n=4) and n=1 win, x3 categories
    assert all(sum(t["trials"]) == len(t["trials"]) >= 2 for t in ev["accepted"])
    assert not any(e["accepted"] for e in ev["entries"] if e["rejected_flaky_single_pass"])
    assert ev["groups"] == {"stable_pass": 24, "unstable": 9, "stable_fail": 3}


def test_manifest_sha_stable_and_tamper_detected():
    a = m.build_manifest(m.builtin_traces(), m.builtin_heldout())["manifest"]
    b = m.build_manifest(m.builtin_traces(), m.builtin_heldout())["manifest"]
    assert a["manifest_sha256"] == b["manifest_sha256"] and m.verify_manifest(a)
    a["rejected_flaky_single_pass"] = 0
    assert not m.verify_manifest(a)


# ---- P12 decontamination + disjointness
def test_four_stage_decontam_drops_each_stage():
    mf = m.build_manifest(m.builtin_traces(), m.builtin_heldout())["manifest"]
    d = mf["decontam"]["drop_counts"]
    assert d["source_overlap"] == 1 and d["ngram_overlap"] == 1 and d["within_split_dedup"] == 1
    assert "contam-source" not in mf["selected_ids"] and "contam-ngram" not in mf["selected_ids"]
    assert "dup-of-first" not in mf["selected_ids"]
    assert set(mf["selected_by_category"]) == set(m.CATEGORIES)


def test_heldout_disjoint_enforced():
    ho = m.builtin_heldout()
    bad = dict(m.builtin_traces()[0], task_id=ho[0]["task_id"])
    with pytest.raises(m.GateError, match="disjoint"):
        m.assert_disjoint([bad], ho)
    assert not {h["task_id"] for h in ho} & {t["task_id"] for t in m.builtin_traces()}


# ---- LoRA / model constraints
def test_uniform_r16_enforced_and_qwen_only():
    spec = sdpo.build_lora_spec(28)
    assert spec["r"] == 16
    spec["layer_ranks"][3] = 8
    with pytest.raises(sdpo.SpecError):
        sdpo.validate_lora_spec(spec)
    assert m.validate_model("Qwen/Qwen3-4B") == 36 and m.validate_model("Qwen/Qwen3-1.7B") == 28
    for bad in ("google/gemma-3-4b", "Qwen/Qwen3-32B", "meta/llama"):
        with pytest.raises(m.GateError):
            m.validate_model(bad)
    with pytest.raises(m.GateError):
        m.validate_budget(9.0)


def test_assistant_only_token_budget():
    sel = m.build_manifest(m.builtin_traces(), m.builtin_heldout())["selected"]
    ex = [{"prompt_ids": t["prompt"].split(), "response_ids": t["response"].split()} for t in sel]
    r = sdpo.token_budget_report(ex, 10)
    assert r["supervised_tokens"] == sum(len(e["response_ids"]) for e in ex) and not r["within_budget"]


# ---- OPSD G1-G6
def _ev(**o):
    e = {"teacher_context": "external", "hard_tier": {"len_ratio": .9, "acc_delta": 0.0}, "guard_drift": 0.0,
         "seeds": [{"seed": s, "heldout": True, "len_ratio": .9, "acc_delta": 0.0, "guard_drift": 0.0} for s in (42, 137)]}
    e.update(o)
    return e


def test_opsd_gates_pass_fail_nogo():
    assert set(m.eval_opsd_gates(_ev()).values()) == {"PASS"}
    assert m.eval_opsd_gates(_ev(teacher_context="own_rollout"))["G1"] == "FAIL"
    assert m.eval_opsd_gates(_ev(hard_tier={"len_ratio": .5, "acc_delta": -.1}))["G2"] == "FAIL"
    assert m.eval_opsd_gates(_ev(guard_drift=.05))["G4"] == "FAIL"
    assert m.eval_opsd_gates(_ev(seeds=[{"seed": 1, "heldout": True}]))["G5"] == "FAIL"
    assert m.eval_opsd_gates({})["G1"] == "NO_GO"
    leak = _ev(seeds=[{"seed": 42, "heldout": False}, {"seed": 137, "heldout": True}])
    assert m.eval_opsd_gates(leak)["G5"] == "NO_GO"
    s = _ev()
    s["seeds"][1]["acc_delta"] = -.5
    assert m.eval_opsd_gates(s)["G6"] == "FAIL"


# ---- smoke gate
def test_smoke_20_10_gate(tmp_path):
    r, out = _run(tmp_path, "--smoke")
    assert r["smoke"]["passed"] and r["smoke"]["steps"] == 20 and r["smoke"]["eval_tasks"] == 10
    assert len((out / "train_log.jsonl").read_text().splitlines()) == 20
    row = json.loads((out / "train_log.jsonl").read_text().splitlines()[0])
    assert {"step", "loss", "grad_norm", "cu"} <= set(row)
    bad = {"step": 19, "log": [{"loss": 1.0, "grad_norm": 1.0}] * 19}
    assert not m.smoke_gate(bad, 10)["passed"]


# ---- Drive checkpoint/resume
def test_checkpoint_resume_matches_uninterrupted(tmp_path):
    cfg = m.train_config(m.DEFAULT_MODEL, 30, 42, "ab" * 32)
    full = m.run_training(cfg)
    d = tmp_path / "drive"
    part = m.run_training(cfg, d, stop_after=15, ckpt_every=5)
    assert not part["complete"] and (d / "ckpt.json").exists()
    res = m.run_training(cfg, d, ckpt_every=5)
    assert res["resumed_from"] == 15 and res["complete"]
    assert res["params"] == full["params"]
    assert [r["loss"] for r in res["log"]] == [r["loss"] for r in full["log"]]
    with pytest.raises(m.GateError, match="mismatch"):
        m.run_training(dict(cfg, seed=7), d)


def test_resume_via_cli(tmp_path):
    d = tmp_path / "d"
    r1, _ = _run(tmp_path, "--smoke", "--drive-dir", str(d), "--stop-after", "5", name="a")
    assert r1["complete"] is False and r1["step"] == 5
    r2, _ = _run(tmp_path, "--smoke", "--drive-dir", str(d), name="b")
    assert r2["training"]["resumed_from"] == 5 and r2["smoke"]["passed"]


# ---- paired metrics
def test_paired_stats_and_retention(tmp_path):
    r, _ = _run(tmp_path)
    ev = r["eval"]
    assert ev["distilled"]["success"] > ev["static_harness"]["success"]
    assert ev["distilled"]["format_compliance"] > ev["static_harness"]["format_compliance"]
    lo, hi = ev["bootstrap_ci95"]
    assert lo <= ev["delta_success"] <= hi and lo > 0
    assert ev["mcnemar"]["base_only"] == 0 and ev["mcnemar"]["p_value"] < 0.05
    assert ev["n_pairs"] == 24 * 2
    assert r["retention"]["stacked_decision"] == "PROMOTE_STACK" and r["retention"]["seeds"] == [42, 137]
    assert r["decision"] == "CANDIDATE_ONLY" and r["production_routing_modified"] is False
    assert r["opsd_go"] and r["rejected_flaky_single_pass"] == 6


def test_mcnemar_and_bootstrap_math():
    assert m.mcnemar_exact_p(0, 0) == 1.0
    assert m.mcnemar_exact_p(0, 5) == pytest.approx(2 / 32)
    assert m.mcnemar_exact_p(3, 3) == 1.0
    assert m.paired_bootstrap_ci([1] * 10) == [1.0, 1.0]


def test_retention_hold_on_guard_regression():
    seeds = sdpo.FIXED_SEEDS
    g = {"instruction": {"pass": 40, "total": 40}, "tool_calling": {"pass": 40, "total": 40}}
    worse = {"instruction": {"pass": 30, "total": 40}, "tool_calling": {"pass": 40, "total": 40}}
    ev = {"static_harness": {"success": .4}, "distilled": {"success": .8}}
    r = m.full_retention(ev, {s: g for s in seeds}, {s: worse for s in seeds})
    assert r["stacked_decision"] == "HOLD_KEEP_BASE"


# ---- GGUF + SHA256SUMS
def test_gguf_export_sums_tar(tmp_path):
    tar = tmp_path / "o.tar"
    r, out = _run(tmp_path, "--smoke", "--out-tar", str(tar))
    g = out / m.GGUF_NAME
    raw = g.read_bytes()
    assert raw[:4] == b"GGUF" and struct.unpack_from("<I", raw, 4)[0] == 3
    rb = m.read_gguf_lora(g)
    assert rb["kv"]["general.type"] == "adapter" and rb["kv"]["adapter.lora.alpha"] == 32.0
    assert len(rb["tensors"]) == 28 * 7 * 2 and r["gguf"]["verified"]
    assert r["gguf"]["sha256"] == hashlib.sha256(raw).hexdigest()
    for line in (out / m.SUMS_NAME).read_text().splitlines():
        sha, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
    assert {ln.split("  ")[1] for ln in (out / m.SUMS_NAME).read_text().splitlines()} == {
        m.GGUF_NAME, m.MANIFEST_NAME, m.RECEIPT_NAME}
    assert set(tarfile.open(tar).getnames()) == {m.GGUF_NAME, m.MANIFEST_NAME, m.RECEIPT_NAME, m.SUMS_NAME}
    assert m.verify_manifest(json.loads((out / m.MANIFEST_NAME).read_text()))
    g.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(m.GateError, match="sha256"):
        m.verify_gguf(g, r["gguf"]["sha256"], 28)


def test_dry_run_deterministic(tmp_path):
    a, oa = _run(tmp_path, "--smoke", name="a")
    b, ob = _run(tmp_path, "--smoke", name="b")
    assert a["gguf"]["sha256"] == b["gguf"]["sha256"]
    assert (oa / m.MANIFEST_NAME).read_bytes() == (ob / m.MANIFEST_NAME).read_bytes()


def test_traces_jsonl_loader(tmp_path):
    p = tmp_path / "t.jsonl"
    rows = [{"id": f"x{i}", "prompt": f"custom prompt number {i} alpha beta", "response": "<tool_call>{}</tool_call>",
             "trials": [1, 1] if i else [1]} for i in range(3)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    ev = m.evimap_filter(m.load_traces(str(p)))
    assert ev["rejected_flaky_single_pass"] == 1 and len(ev["accepted"]) == 2


def test_live_scoring_checks_actions_order_and_verification():
    task = m.live_heldout()[-1]
    expected = task["response"]
    assert m.score_response(task, expected) == (1, 1)
    assert m.score_response(task, expected.replace("readback ok", "write ok")) == (1, 0)
    first, second, verification = expected.split(" ", 2)
    assert m.score_response(task, f"{second} {first} {verification}") == (1, 0)
    assert m.score_response(task, expected.replace('"step":0', '"step":9,"step":0')) == (0, 0)
    assert m.score_response(task, "Here is the result: " + expected) == (0, 0)


def test_live_receipt_uses_paired_responses_and_never_uses_surrogates(tmp_path, monkeypatch):
    from contextlib import contextmanager

    class Model:
        base = False

        @contextmanager
        def disable_adapter(self):
            self.base = True
            try:
                yield
            finally:
                self.base = False

    model = Model()
    metrics = [{"step": 1, "loss": 3.25, "grad_norm": 0.75, "cu": 0.02}]

    def train(cfg, selected, log_path, **kwargs):
        assert cfg["steps"] == 1 and selected
        log_path.write_text(json.dumps(metrics[0]) + "\n")
        return {"complete": True, "step": 1, "log": metrics, "resumed_from": None, "cu": 0.02}, model, None, {}

    def generate(active_model, tok, tasks, seed, *, sample):
        assert sample == (seed == 137)
        return [
            task["response"] if (task["id"].startswith("ho-") != active_model.base or (
                seed == 42 and not task["id"].startswith("ho-")
            )) else "invalid response"
            for task in tasks
        ]

    def forbidden(*args, **kwargs):
        pytest.fail("live execution called a dry-run surrogate")

    for name in ("run_training", "paired_eval", "retention_report", "lora_tensors"):
        monkeypatch.setattr(m, name, forbidden)
    monkeypatch.setattr(m, "train_real", train)
    monkeypatch.setattr(m, "generate_responses", generate)
    monkeypatch.setattr(m, "full_vocab_kld", lambda model, tok, tasks: {"mean_kl": 0.125})
    # Exercise packaging with small fixture tensors supplied through the live export entry point.
    monkeypatch.setattr(m, "real_lora_tensors", lambda model: [
        (f"fixture.{i}", [16, 1], bytes(64)) for i in range(28 * len(sdpo.TARGET_MODULES) * 2)
    ])
    tar = tmp_path / "live.tar"
    receipt = m.run(m.parse_args(["--steps", "1", "--out-dir", str(tmp_path), "--out-tar", str(tar)]))
    assert receipt["training"]["first_loss"] == receipt["training"]["final_loss"] == 3.25
    assert receipt["training"]["step_metrics"] == metrics
    assert receipt["eval"]["mcnemar"]["distilled_only"] == 48
    assert receipt["eval"]["bootstrap_ci95"] == [1, 1]
    assert receipt["retention"]["A_per_seed"] == [1, 1]
    assert receipt["retention"]["guards"]["instruction@137"]["base_pass"] == 40
    assert receipt["retention"]["guards"]["tool_calling@137"]["stacked_pass"] == 0
    assert receipt["retention"]["stacked_decision"] == receipt["decision"] == "HOLD_KEEP_BASE"
    assert receipt["full_vocab_kld"]["mean_kl"] == 0.125
    assert receipt["gguf"]["verified"]
    with tarfile.open(tar) as bundle:
        assert m.SUMS_NAME in bundle.getnames()
        assert json.load(bundle.extractfile(m.RECEIPT_NAME))["training"]["step_metrics"] == metrics


def test_full_vocab_kld_uses_identical_reference_context_and_includes_tail():
    import math
    from contextlib import contextmanager
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")

    class Model:
        device = "cpu"
        base = False

        @contextmanager
        def disable_adapter(self):
            self.base = True
            try:
                yield
            finally:
                self.base = False

        def __call__(self, *, input_ids, use_cache, logits_to_keep):
            assert input_ids.tolist() == [[4, 5, 1]]
            assert not use_cache and logits_to_keep == 2
            probs = [0.8, 0.15, 0.05] if self.base else [0.8, 0.05, 0.15]
            logits = torch.tensor(probs).log().repeat(1, logits_to_keep, 1)
            return SimpleNamespace(logits=logits)

    tok = SimpleNamespace(
        eos_token_id=2,
        apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
        encode=lambda text, **kwargs: {"prompt": [4, 5], "answer": [1]}[text],
    )
    result = m.full_vocab_kld(Model(), tok, [{"text": "prompt", "response": "answer"}])
    assert result["vocab_size"] == 3 and result["n_tokens"] == 2
    assert result["mean_kl"] == pytest.approx(0.1 * math.log(3))
