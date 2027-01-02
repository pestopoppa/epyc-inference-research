"""Tests for the MOBIUS DM-LoRA v7 trainer / calibrator / Pareto simulator (CPU only)."""

import importlib.util
import json
import sys
import tarfile
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_mobius_flash_dmlora_v7.py"
spec = importlib.util.spec_from_file_location("colab_v7", PATH)
v7 = importlib.util.module_from_spec(spec)
sys.modules["colab_v7"] = v7
spec.loader.exec_module(v7)


def test_pinned_contract():
    assert v7.MODEL_ID == "vllm-sr/mobius-1-flash"
    assert v7.REVISION == "975affaee21d6f93d6e87b07006d71fb7def7691"
    assert (v7.RANK, v7.ALPHA, v7.PROJECTION_COUNT, v7.TENSOR_COUNT) == (16, 32, 248, 496)
    assert len(v7.TARGETS) == 12 and list(v7.TARGETS) == sorted(v7.TARGETS)


def test_heads_and_question_formatting():
    q = v7.QUESTIONS
    assert len(v7.HEADS) == 17
    assert list(q["pre_routing_cap_cost"]) == [
        "cap_worker_fast", "cap_frontdoor", "cap_coder_escalation", "cap_architect_general",
        "cost_worker_fast", "cost_frontdoor", "cost_coder_escalation", "cost_architect_general",
        "fast_worker_gate", "route_tier"]
    assert list(q["post_frontdoor"]) == [
        "verdict_correct", "post_frontdoor", "rescue_coder_escalation", "rescue_architect_general"]
    assert list(q["post_specialist"]) == ["verdict_correct", "post_specialist", "rescue_architect_general"]
    assert list(q["pre_routing_cap_cost"]["cost_frontdoor"]["criteria"].values()) == [
        "<=128 tokens", "129-512 tokens", "513-1536 tokens", ">1536 tokens"]
    assert tuple(q["pre_routing_cap_cost"]["route_tier"]["criteria"]) == (
        "simple_worker", "hard_code_math", "architect_consult", "uncertain")
    assert tuple(q["post_frontdoor"]["post_frontdoor"]["criteria"]) == ("accept", "escalate")
    assert tuple(q["post_specialist"]["post_specialist"]["criteria"]) == ("accept", "reinvestigate")
    for qs in q.values():
        for question in qs.values():
            assert question["type"] == "choice" and question["instructions"]
    assert v7.DEFAULT_SAFETY_WEIGHTS["pre_routing_cap_cost.cap_worker_fast:no"] == 1.35


def _row(edge="pre_routing_cap_cost", labels=None, **features):
    feats = {"prompt": "hi", "answer": "a", "executing_role": "coder_escalation", **features}
    return {"edge": edge, "features": feats, "labels": labels or {}, "metadata": {"question_id": "q"}}


def test_missing_head_masking():
    row = _row(labels={"cap_frontdoor": "yes", "cost_frontdoor": None})
    _state, questions, heads, labels = v7.row_prompt(row)
    assert heads == ("pre_routing_cap_cost.cap_frontdoor",) and labels == (0,) and len(questions) == 1
    backend = v7.TinyBackend(1)
    empty = v7.encode_row(backend.prompt, _row(labels={}))
    assert empty.labels == () and empty.questions == ()
    assert float(v7.row_loss(backend, empty)) == 0.0
    assert v7.predict(backend, [empty], None) == {}
    full = v7.encode_row(backend.prompt, row)
    assert v7.predict(backend, [full], None).keys() == {"pre_routing_cap_cost.cap_frontdoor"}


def test_bad_label_and_oracle_leak_rejected():
    with pytest.raises(ValueError, match="not in"):
        v7.row_prompt(_row(labels={"cap_frontdoor": "maybe"}))
    with pytest.raises(ValueError, match="oracle"):
        v7.row_prompt(_row("post_specialist", {"post_specialist": "accept"}, oracle_role="architect_general"))


def test_safety_weights_train_only():
    backend = v7.TinyBackend(1)
    row = _row("post_specialist", {"post_specialist": "reinvestigate", "verdict_correct": "no"})
    assert v7.encode_row(backend.prompt, row, weighted=True).label_weights == (1.0, 1.5)
    assert v7.encode_row(backend.prompt, row).label_weights == ()
    worker = _row(labels={"cap_worker_fast": "no"})
    assert v7.encode_row(backend.prompt, worker, weighted=True).label_weights == (1.35,)


def _overconfident(n=600, seed=0, scale=4.0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    signal = np.where(labels == 0, 1.0, -1.0) + rng.normal(0, 1.5, n)
    return np.stack([signal * scale / 2, -signal * scale / 2], axis=1), labels


def test_temperature_and_platt_reduce_ece_and_are_monotone():
    cl, cy = _overconfident(seed=1)
    vl, vy = _overconfident(seed=2)
    t = v7.fit_temperature(cl, cy)
    assert v7.TEMP_BOUNDS[0] <= t <= v7.TEMP_BOUNDS[1] and t > 1.5
    a, b = v7.fit_platt(cl, cy)
    assert a > 0
    raw = v7.metrics_from_probs(v7.softmax(vl), vy)
    temp = v7.metrics_from_probs(v7.softmax(vl, t), vy)
    platt = v7.metrics_from_probs(v7.platt_probs(vl, a, b), vy)
    assert temp["ece15"] < raw["ece15"] and platt["ece15"] < raw["ece15"]
    assert temp["nll"] < raw["nll"] and platt["nll"] < raw["nll"]
    z = np.linspace(-5, 5, 50)
    p = v7.platt_probs(np.stack([z, -z], 1), a, b)[:, 0]
    assert np.all(np.diff(p) > 0)
    assert v7.fit_platt(cl[:2], cy[:2]) == (1.0, 0.0)  # degenerate -> identity


def test_calibration_is_fit_on_calib_only():
    cl, cy = _overconfident(seed=3)
    head = "post_frontdoor.verdict_correct"
    calib = {head: [v7.Prediction(x, int(y)) for x, y in zip(cl, cy, strict=True)]}
    t, platt = v7.fit_calibration(calib)
    assert t[head] == v7.fit_temperature(cl, cy) and head in platt
    multi = {"pre_routing_cap_cost.route_tier": [v7.Prediction(np.zeros(4), i % 4) for i in range(8)]}
    t2, p2 = v7.fit_calibration(multi)
    assert p2 == {} and "pre_routing_cap_cost.route_tier" in t2


def _paired(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        tier = f"T{i % 4 + 1}"
        models = {r: {"pass": bool(rng.random() < 0.3 + 0.2 * k), "tokens_generated": int(rng.integers(30, 800)),
                      "latency_ms": float(rng.uniform(500, 9000))} for k, r in enumerate(v7.ROLES)}
        rows.append({"question_id": f"q{i}", "tier": tier, "prompt_chars": int(rng.integers(100, 4000)),
                     "models": models})
    return rows


def _probs(rows, perfect=True):
    cost = {r: [0.25] * 4 for r in v7.ROLES}
    pp = [{r: (0.99 if row["models"][r]["pass"] else 0.01) if perfect else 0.5 for r in v7.ROLES}
          for row in rows]
    return pp, [cost] * len(rows)


def test_predicted_latency_exact_formula_and_regimes():
    hw = v7.HW_CONSERVATIVE
    got = v7.predicted_latency(hw, "coder_escalation", 4000, 190.0)
    assert got == pytest.approx(0.5 + 1000 / 1008.0 + 190 / 95.0)
    stop = v7.predicted_latency(v7.HW_STOPHARM, "coder_escalation", 4000, 190.0)
    assert stop == pytest.approx(0.5 + 1000 / 1008.0 + 190 / 145.0)
    assert v7.HW_STOPHARM["architect_general"] == hw["architect_general"]
    assert hw["worker_fast"] == {"decode_tps": 358.0, "prefill_tps": 4000.0, "overhead_s": 0.15}
    medians = {r: {"short": 100.0, "med": 300.0, "long": 1000.0, "xlong": 2000.0} for r in v7.ROLES}
    assert v7.expected_tokens([0.5, 0.5, 0, 0], medians["frontdoor"]) == 200.0
    assert v7.bucket_for_tokens(128) == "short" and v7.bucket_for_tokens(129) == "med"
    assert v7.bucket_for_tokens(1536) == "long" and v7.bucket_for_tokens(1537) == "xlong"


@pytest.mark.parametrize("regime", ["conservative_95tps", "stopharm_145tps"])
def test_pareto_simulator_ordering_and_dominance(regime):
    hw = v7.HARDWARE[regime]
    rows = _paired(60)
    pp, cp = _probs(rows)
    medians = {r: dict(v7.DEFAULT_BUCKET_MEDIANS) for r in v7.ROLES}
    out = v7.simulate_pareto(rows, pp, cp, medians, hw)
    overall = out["overall"]
    assert len(overall["v7_curve"]) == len(v7.LAMBDAS) and set(out["per_tier"]) == {"T1", "T2", "T3", "T4"}
    solo_acc = [s["acc"] for s in overall["solo"].values()]
    best_v7 = max(p["acc"] for p in overall["v7_curve"])
    assert overall["oracle"]["acc"] >= best_v7 >= min(solo_acc)
    assert overall["oracle"]["acc"] >= max(solo_acc)
    assert overall["v7_curve"][0]["acc"] == overall["oracle"]["acc"]  # lambda=0 with perfect probs
    # realised latency uses actual tokens with the exact formula
    row = rows[0]
    solo = v7._summ([row], lambda _i, _r: "frontdoor", hw)
    assert solo["latency_s"] == pytest.approx(v7.predicted_latency(
        hw, "frontdoor", row["prompt_chars"], row["models"]["frontdoor"]["tokens_generated"]))
    assert solo["wall_latency_s"] == pytest.approx(row["models"]["frontdoor"]["latency_ms"] / 1000)
    # highest lambda prefers the fastest model
    assert overall["v7_curve"][-1]["route_share"]["worker_fast"] > 0.5
    assert isinstance(out["exists_dominating_point_vs_solo_qwen4"], bool)
    for tier in out["per_tier"].values():
        assert "exists_dominating_point_vs_solo_qwen4" in tier


def test_dominating_point_detected():
    rows = []
    for i in range(10):  # qwen fails, worker passes fast -> routing to worker dominates solo qwen
        rows.append({"question_id": f"q{i}", "tier": "T1", "prompt_chars": 400, "models": {
            "worker_fast": {"pass": True, "tokens_generated": 50, "latency_ms": 500},
            "frontdoor": {"pass": i < 3, "tokens_generated": 400, "latency_ms": 3000},
            "coder_escalation": {"pass": True, "tokens_generated": 400, "latency_ms": 6000},
            "architect_general": {"pass": True, "tokens_generated": 400, "latency_ms": 20000}}})
    pp, cp = _probs(rows)
    medians = {r: dict(v7.DEFAULT_BUCKET_MEDIANS) for r in v7.ROLES}
    out = v7.simulate_pareto(rows, pp, cp, medians, v7.HW_CONSERVATIVE,
                             legacy_roles=["frontdoor"] * len(rows))
    assert out["exists_dominating_point_vs_solo_qwen4"] is True
    assert out["overall"]["legacy_route_tier"]["acc"] == out["overall"]["solo"]["frontdoor"]["acc"]


def test_cost_bucket_medians_from_calib():
    rows = [{"labels": {"cost_frontdoor": "med"}, "metadata": {"tokens_generated": {"frontdoor": n}}}
            for n in (200, 300, 400)]
    medians = v7.compute_cost_bucket_medians(rows)
    assert medians["frontdoor"]["med"] == 300.0
    assert medians["frontdoor"]["short"] == v7.DEFAULT_BUCKET_MEDIANS["short"]


def test_resume_smoke_bit_exact_cpu():
    args = type("A", (), {"seed": 5, "lr": 5e-3, "smoke_grad_accum": 2})()
    splits = v7.make_synthetic_splits(5, {"train": 12, "calib": 6, "val": 6, "hardneg_val": 2, "val_paired_4way": 4})
    backend = v7.TinyBackend(5)
    rows = [e for e in (v7.encode_row(backend.prompt, r, True) for r in splits["train"]) if e.labels]
    out = v7.resume_smoke(backend, rows, args)
    assert out["exact_hash_match"] and out["max_abs_diff"] == 0.0 and out["passed"]
    assert out["max_abs_diff_tensor"].startswith("text.layers.") and out["sdpa_backend"] == "MATH"
    assert v7.sdpa_math_context(False) is not None and torch.is_grad_enabled()


def test_dataset_leakage_detected():
    splits = v7.make_synthetic_splits(3)
    v7.verify_no_leakage(splits)
    splits["val"][0]["metadata"]["question_id"] = splits["train"][0]["metadata"]["question_id"]
    with pytest.raises(ValueError, match="overlap"):
        v7.verify_no_leakage(splits)


def test_end_to_end_dry_run(tmp_path):
    tar_path = tmp_path / "out" / "bundle.tar.gz"
    receipt = v7.main(["--mode", "dry-run", "--out-tar", str(tar_path)])
    assert receipt["resume_smoke"]["exact_hash_match"] is True
    assert receipt["resume_smoke"]["max_abs_diff"] == 0.0 and receipt["seconds"] < 30
    assert receipt["verdict_checks"]["frozen_core"] and receipt["masked_question_slots_train"] > 0
    assert len(receipt["heads"]) == 17 and receipt["hardneg_val"]
    out_dir = tmp_path / "out" / "bundle_files"
    assert v7.validate_adapter_dir(out_dir)
    cal = json.loads((out_dir / "mobius_dm_v7_calibration.json").read_text())
    assert cal["fit_split"] == "calib" and cal["eval_split"] == "val"
    assert all(0.25 <= t <= 4.0 for t in cal["temperatures"].values())
    assert {"route_tier", "fast_worker_gate", "post_frontdoor", "post_specialist"} <= set(cal["temperatures"])
    assert set(cal["cost_bucket_medians"]) == set(v7.ROLES) and cal["platt"]
    adapted = receipt["metrics_val"]["adapted"]["per_head"]
    head = next(iter(adapted))
    assert {"raw", "temperature"} <= set(adapted[head]) and "ece15" in adapted[head]["raw"]
    assert "platt" in adapted["post_frontdoor.verdict_correct"]
    assert receipt["metrics_val"]["base"]["per_head"]
    pareto = json.loads((out_dir / "pareto_frontier.json").read_text())
    assert set(pareto["regimes"]) == {"conservative_95tps", "stopharm_145tps"}
    for reg in pareto["regimes"].values():
        assert len(reg["overall"]["v7_curve"]) == 16 and "legacy_route_tier" in reg["overall"]
    with tarfile.open(tar_path) as tf:
        names = set(tf.getnames())
    assert {"adapter_model.safetensors", "adapter_config.json", "SHA256SUMS", "receipt.json",
            "pareto_frontier.json", "mobius_dm_v7_calibration.json"} <= names
    sums = dict(reversed(line.split()) for line in (out_dir / "SHA256SUMS").read_text().splitlines())
    assert all(v7.sha256_file(out_dir / name) == digest for name, digest in sums.items())


def test_real_dataset_integration():
    if not (PATH.parents[2] / "dataset_v7" / "train.jsonl").is_file():
        pytest.skip("local dataset_v7 not materialized in repo checkout")
    builder_spec = importlib.util.spec_from_file_location("corpus_v7", PATH.with_name("build_mobius_dm_v7_corpus.py"))
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)

    directory = PATH.parents[2] / "dataset_v7"
    splits, digests, summary = v7.load_splits(directory)
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 2116, "calib": 601, "val": 667, "val_paired_4way": 106, "hardneg_val": 80,
    }
    assert len(digests) == 7 and summary["t4_holdout_overlap"] == 0
    holdout = builder.load_holdout()
    assert len(holdout) == 60
    torch.set_num_threads(1)
    backend = v7.TinyBackend()
    encoded = {}
    for split in ("train", "calib", "val", "hardneg_val"):
        encoded[split] = []
        observed = set()
        for row in splits[split]:
            assert {v7.row_id(row), row["task_id"].split(":")[0]}.isdisjoint(holdout)
            enc = v7.encode_row(backend.prompt, row, weighted=split == "train")
            assert enc.labels and len(enc.heads) == len(enc.labels) == len(enc.questions)
            for head, label in zip(enc.heads, enc.labels, strict=True):
                assert 0 <= label < len(v7.head_options(head))
                observed.add(head)
            encoded[split].append(enc)
        assert observed == ({"post_specialist.post_specialist"} if split == "hardneg_val" else set(v7.HEADS))
    pairs = defaultdict(list)
    for enc in encoded["hardneg_val"]:
        pairs[enc.pair_id].extend(enc.labels)
    assert len(pairs) == 40 and all(sorted(labels) == [0, 1] for labels in pairs.values())

    paired = splits["val_paired_4way"]
    assert {v7.row_id(row) for row in paired}.isdisjoint(holdout)
    states = {v7.row_id(row): json.loads(v7.row_prompt(row)[0]) for row in splits["val"]
              if row["edge"] == "pre_routing_cap_cost"}
    assert all(row["features"] == states[v7.row_id(row)] for row in paired)
    for row in paired:
        assert all(row["models"][r]["tokens_generated"] == row["outcomes"][r]["tokens"] for r in v7.ROLES)

    medians = v7.dataset_cost_medians(summary, splits["calib"])
    assert medians == summary["cost_bucket_medians"]
    temps, platt = v7.fit_calibration(v7.predict(backend, encoded["calib"], v7.ADAPTER))
    assert set(temps) == set(v7.HEADS)
    assert set(platt) == {head for head in v7.HEADS if v7.is_binary(head)}
    report = v7.evaluate_variants(v7.predict(backend, encoded["val"], v7.ADAPTER), temps, platt)
    json.dumps({"temperatures": temps, "platt": platt, "validation": report}, allow_nan=False)
    paired_logits = v7.infer_all(backend, [v7.encode_paired(backend.prompt, r) for r in paired], v7.ADAPTER)
    pp, cp, legacy = v7.routing_inputs(paired_logits, temps, platt)
    for hw in v7.HARDWARE.values():
        pareto = v7.simulate_pareto(paired, pp, cp, medians, hw, legacy_roles=legacy)
        assert len(pareto["overall"]["v7_curve"]) == len(v7.LAMBDAS)
        assert all(point["n"] == 106 for point in pareto["overall"]["v7_curve"])
        json.dumps(pareto, allow_nan=False)


def test_checkpointed_mobius_layers_resume_cpu(monkeypatch):
    if not (PATH.parents[2] / "hf_ref" / "mobius_network.py").is_file():
        pytest.skip("local hf_ref not materialized in repo checkout")
    net_path = PATH.parents[2] / "hf_ref" / "mobius_network.py"
    net_spec = importlib.util.spec_from_file_location("mobius_network_smoke", net_path)
    net = importlib.util.module_from_spec(net_spec)
    monkeypatch.setitem(sys.modules, net_spec.name, net)
    net_spec.loader.exec_module(net)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    conf = SimpleNamespace(
        vocab_size=256, hidden_size=16, intermediate_size=24, rms_norm_eps=1e-6,
        layer_types=["linear_attention", "full_attention"], head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, linear_num_value_heads=2,
        linear_num_key_heads=1, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        rope_parameters={"rope_theta": 10000, "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 1]},
    )
    model = torch.nn.Module()
    model.network = net.in_fp32(net.Network(conf, {"blocks": [[0, 2]], "steps": [0.5, 0.5]}).bfloat16())
    model.register_buffer("readout", torch.randn(4, conf.hidden_size))
    with torch.no_grad():
        for param in model.network.parameters():
            param.uniform_(-0.15, 0.15)
    v7.patch_inverse(net, torch.device("cpu"))
    factors = v7.attach_lora(model, net.Linear, 16, 32)
    for layer in model.network.layers:
        layer.forward = partial(v7.checkpoint_layer, layer.forward)
    backend = SimpleNamespace(
        factors=factors, device_kind="cpu", reset_lora=partial(v7.reset_lora, factors),
        logits=partial(v7.decision_logits, model),
    )
    rows = [
        v7.Encoded(tuple(range(12)), (((12, 13, 14), 2),), ("pre_routing_cap_cost.cap_frontdoor",), (0,)),
        v7.Encoded(tuple(range(8)), (((8, 9), 2), ((10, 11, 12, 13), 4)),
                   ("pre_routing_cap_cost.cap_frontdoor", "pre_routing_cap_cost.cost_frontdoor"), (1, 2)),
        v7.Encoded((), (), ()),
    ]
    args = SimpleNamespace(seed=5, lr=2e-4, smoke_grad_accum=3)
    result = v7.resume_smoke(backend, rows, args)
    assert result["exact_hash_match"] and result["steps"] == 20 and result["resume_at"] == 10
