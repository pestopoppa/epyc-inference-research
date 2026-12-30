"""Unit + dry-run end-to-end tests for colab_arc_local_multihead_v1."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_arc_local_multihead_v1 as m

torch = pytest.importorskip("torch")
DATA = Path("/mnt/raid0/llm/artifacts/dm_lora_v6_train")


def test_synthetic_abstention_deterministic_counts():
    a = m.synthetic_abstention_specs(m.ABSTENTION_SEED, 240, 60)
    b = m.synthetic_abstention_specs(m.ABSTENTION_SEED, 240, 60)
    assert a == b
    assert (len(a["train"]), len(a["val"])) == (240, 60)
    assert sum(r["label"] == 4 for r in a["val"]) == 30


def test_synthetic_abstention_disjoint_domains_entities_and_7grams():
    specs = m.synthetic_abstention_specs()
    ents = {s: {e for d in names for e in m._DOMAINS[d]["entities"]}
            for s, names in (("train", m._TRAIN_DOMAINS), ("val", m._VAL_DOMAINS))}
    assert not set(m._TRAIN_DOMAINS) & set(m._VAL_DOMAINS)
    assert not ents["train"] & ents["val"]
    train_states = {r["state"] for r in specs["train"]}
    assert not train_states & {r["state"] for r in specs["val"]}
    real_row = {"features": {"request": "a b c d e f g h i j k l", "context": ""}}
    m.verify_synthetic_disjoint(specs, {"train": [real_row]})
    leaky = {"features": {"request": json.loads(specs["val"][0]["state"])["triage_state"]}}
    with pytest.raises(ValueError):
        m.verify_synthetic_disjoint(specs, {"train": [leaky]})


@pytest.mark.skipif(not (DATA / "SHA256SUMS").exists(), reason="real v6 data not extracted")
def test_synthetic_7gram_disjoint_vs_real_v6():
    splits = m.verify_datasets(DATA)
    assert [len(splits[s]) for s in ("train", "val", "hardneg_val")] == [2937, 437, 80]
    m.verify_synthetic_disjoint(m.synthetic_abstention_specs(), splits)


def test_leakage_detected():
    splits = m.make_dry_splits()
    m.verify_no_leakage(splits)
    splits["val"][0]["metadata"]["question_id"] = splits["train"][0]["metadata"]["question_id"]
    with pytest.raises(ValueError):
        m.verify_no_leakage(splits)
    splits = m.make_dry_splits()
    splits["hardneg_val"][0]["metadata"]["group_key"] = splits["train"][0]["metadata"]["group_key"]
    with pytest.raises(ValueError):
        m.verify_no_leakage(splits)


def test_head_tail_truncation_preserves_both_ends():
    ids = list(range(5000))
    out = m.truncate_ids(ids, 1536)
    head = 1536 * 2 // 3
    assert len(out) == 1536 and out[:head] == ids[:head] and out[head:] == ids[-(1536 - head):]
    assert m.truncate_ids([1, 2, 3], 10) == [1, 2, 3]


def _item(edge, qid, **kw):
    return {"edge": edge, "qid": qid, "full_len": kw.get("full_len", 0), "features": kw.get("features", {}),
            "label_names": kw.get("labels", {}), "tok": None}


def test_token_targets_within_split_masking_and_total():
    items = [
        _item("pre_routing", "a", full_len=100), _item("pre_routing", "b", full_len=50),
        _item("pre_routing", "c", full_len=70), _item("pre_routing", "d", full_len=10),
        _item("post_frontdoor", "a", features={"tokens_generated": 200}, labels={"decision": "escalate"}),
        _item("post_frontdoor", "b", features={"tokens_generated": 30}, labels={"decision": "accept"}),
        _item("post_frontdoor", "c", features={"tokens_generated": 60}, labels={"decision": "escalate"}),
        _item("post_specialist", "a", features={"answer_chars": 400}),
        _item("post_specialist", "a", features={"answer_chars": 800}),
        _item("post_specialist", "b", features={"answer_chars": 40}),
    ]
    m.build_token_targets(items)
    t = {i["qid"]: i["tok"] for i in items if i["edge"] == "pre_routing"}
    assert t["a"] == ([100.0, 200.0, 150.0, 350.0], [1, 1, 1, 1])
    assert t["b"] == ([50.0, 30.0, 10.0, 30.0], [1, 1, 1, 1])  # accept: specialist excluded from total
    assert t["c"][1] == [1, 1, 0, 0]  # escalated but specialist missing -> leg2/leg3 masked
    assert t["d"][1] == [1, 0, 0, 0]
    # a different split's rows are never joined
    other = [_item("pre_routing", "a", full_len=5)]
    m.build_token_targets(other)
    assert other[0]["tok"][1] == [1, 0, 0, 0]


def test_lora_adapter_off_exact_and_on_nonzero_with_isolated_grads():
    torch.manual_seed(0)
    enc = m.DummyEncoder().eval()
    ids = [list(b"hello world"), list(b"another probe text")]
    before = m.extract_embeddings(enc, ids, "post_norm", torch.device("cpu"))
    assert m.inject_lora(enc, 4, 8, 0.0) == 2 * 5
    for _, mod in m.lora_modules(enc):
        torch.nn.init.normal_(mod.lora_B, std=0.1)
    m.set_lora_scale(enc, 0.0)
    off = m.extract_embeddings(enc, ids, "post_norm", torch.device("cpu"))
    assert float((off - before).abs().max()) == 0.0
    m.set_lora_scale(enc, 1.0)
    on = m.extract_embeddings(enc, ids, "post_norm", torch.device("cpu"))
    assert float((on - before).abs().max()) > 0.0
    enc.train()
    m.encode_batch(enc, ids, "post_norm", torch.device("cpu")).pow(2).sum().backward()
    for name, p in enc.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            assert p.grad is not None and p.grad.abs().sum() > 0
        else:
            assert p.grad is None


def test_temperature_fit_reduces_nll_and_threshold_recovered():
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 3, 400)
    logits = np.eye(3)[labels] * 3.0 + rng.randn(400, 3) * 2.5  # overconfident vs accuracy
    logits *= 4.0
    t = m.fit_temperature(logits, labels)
    assert 0.25 <= t <= 4.0 and t > 1.0
    assert m.nll(logits, labels, t) < m.nll(logits, labels, 1.0)
    answer = np.array([[6.0, 0, 0, 0, 0]] * 40)  # max_p ~0.99
    unknown = np.array([[0.3, 0.2, 0.25, 0.2, 0.0]] * 40)  # max_p ~0.25 over 4 levels
    logits = np.vstack([answer, unknown])
    labels = np.array([0] * 40 + [4] * 40)
    tau, stats = m.fit_abstention_max_p_threshold(logits, labels)
    assert stats["unknown_f1"] == 1.0 and stats["false_abstention_rate"] == 0.0
    assert 0.30 <= tau <= 0.95


def test_paired_directional_flip_and_unsafe_counts():
    labels = np.array([0, 1, 0, 1])
    pair_ids = ["p1", "p1", "p2", "p2"]
    good = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.5]])
    n, rate = m.paired_flip_unsafe(good, labels, pair_ids)
    assert (n, rate) == (2, 1.0)
    assert m.unsafe_count(good, labels, 1, 0) == 0
    bad = np.array([[2.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 1.5]])
    n, rate = m.paired_flip_unsafe(bad, labels, pair_ids)
    assert rate == 0.5 and m.unsafe_count(bad, labels, 1, 0) == 1
    with pytest.raises(ValueError):
        m.paired_indices([0, 0], ["p", "p"])


def test_row_text_format_and_none_dropped():
    row = {"edge": "pre_routing", "features": {"request": "q", "context": None, "z": 1}}
    assert m.row_text(row) == '[EDGE:pre_routing] {"request":"q","z":1}'
    assert m.row_text({"edge": "ure1_abstention", "state": "S"}) == "[EDGE:ure1_abstention] S"


def test_token_metrics_perfect_and_masked():
    tgt = np.array([[10.0, 20.0, 30.0, 40.0], [100.0, 5.0, 7.0, 9.0], [1000.0, 50.0, 70.0, 90.0]])
    pred = np.log1p(tgt)
    mask = np.ones_like(tgt)
    mask[2, 1:] = 0
    met = m.token_metrics(pred, tgt, mask)
    assert met["input_tokens"]["count"] == 3 and met["frontdoor_output_tokens"]["count"] == 2
    assert met["input_tokens"]["log_mae"] < 1e-9 and met["input_tokens"]["spearman_r"] == pytest.approx(1.0)
    assert met["input_tokens"]["token_median_ae"] < 1e-6


def test_baseline_embedded_and_constants():
    b = m.MOBIUS_V6_1_BASELINE
    assert b["val_calibrated_macro"]["nll"] == pytest.approx(0.6521317314941166)
    assert b["abstention_max_p_threshold"] == 0.63 and b["hardneg_unsafe_acceptances"] == 0
    assert m.EXPECTED_SHA256["config.json"].startswith("7c7b7e9e")
    assert m.ABSTENTION_SEED == 20261229 and len(m.LORA_TARGETS) == 12


def test_headset_shapes_and_frozen_training_runs():
    hs = m.make_headset(16, hidden=8)
    x = torch.randn(32, 16)
    m.fit_head(hs, "route_tier", x, [i % 4 for i in range(32)], epochs=2)
    assert hs("route_tier", x).shape == (32, 4) and hs("token_usage", x).shape == (32, 4)


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    out, tar = tmp_path / "out", tmp_path / "out.tar.gz"
    rc = m.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar), "--frozen-epochs", "5"])
    assert rc == 0
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[summary] ")]
    assert len(line) == 1 and json.loads(line[0][10:])["dry_run"] is True
    receipt = json.loads((out / "eval_receipt.json").read_text())
    calib = json.loads((out / "validation_calibration.json").read_text())
    assert receipt["attribution"]["license"] == "Apache-2.0" and "readout_alignment" in receipt
    assert set(calib) == {"arc_frozen_mlp", "arc_lora_r16"}
    assert receipt["arms"]["arc_lora_r16"]["max_abs_encoder_diff"] == 0.0
    for arm in ("arc_frozen_mlp", "arc_lora_r16"):
        h2h = receipt["head_to_head_vs_mobius_v6_1"][arm]
        assert {"val_calibrated_macro_delta", "hardneg_flip_rate_delta", "ure1_abstention_calibrated_delta"} <= set(h2h)
        assert len(receipt["arms"][arm]["token_usage_val"]["metrics"]) == 4
    assert "recommended_arm" in receipt
    from safetensors.torch import load_file

    for name in ("heads_epyc_frozen.safetensors", "heads_epyc_lora.safetensors", "lora_adapter.safetensors"):
        assert load_file(str(out / name))
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert tar.stat().st_size > 0
    with tarfile.open(tar) as t:
        assert {"eval_receipt.json", "SHA256SUMS"} <= set(t.getnames())
