"""CPU checks for the BIFOCAL v3 causal training, rollout and S1 export contracts."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import gguf
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_bifocal_anchor_residual_df2_v3 as v3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward_matches_contract_and_first_gradient(dtype):
    torch.manual_seed(7)
    model = v3.BifocalAnchorResidualV3(2, 2, 8, 24)
    assert list(dict(model.named_parameters())) == ["k_adapter", "res_out", "alpha_gate", "slot_gate"]
    assert torch.equal(model.k_adapter, torch.eye(8).repeat(2, 1, 1))
    assert 0.015 < model.res_out.std() < 0.025
    assert model.slot_gate[0] == 0.0 and torch.equal(model.slot_gate[1:], torch.full((15,), 0.5))
    q, near, fk, fv = (torch.randn(shape).to(dtype) for shape in (
        (2, 1, 4, 8), (2, 19, 2, 8), (2, 4, 2, 8), (2, 4, 2, 8)
    ))
    base = torch.randn(2, 16, 24).to(dtype)
    delta = model(q, near, fk, fv)
    assert delta.dtype == torch.float32 and delta.shape == base.shape and not delta.count_nonzero()
    assert v3.exact_tree(base, (base + delta).to(dtype))
    delta.float().sum().backward()
    assert torch.count_nonzero(model.alpha_gate.grad)
    assert all(not p.grad.count_nonzero() for p in (model.k_adapter, model.res_out, model.slot_gate))

    with torch.no_grad():
        model.k_adapter.add_(torch.randn_like(model.k_adapter) * 0.1)
        model.alpha_gate.copy_(torch.linspace(-1, 1, 24))
        model.slot_gate.copy_(torch.linspace(-1, 1, 16))
        model.freeze_slot0()
        adapted = torch.einsum("ntkd,kde->ntke", fk.float(), model.k_adapter)
        scores = v3.SCALE * torch.einsum(
            "nbhd,nthd->nbht", q.float(), torch.cat([near.float(), adapted], 1).repeat_interleave(2, 2)
        )
        far_weights = torch.exp(scores[..., -4:] - scores.logsumexp(-1, keepdim=True))
        context = torch.einsum("nbht,nthd->nbhd", far_weights, fv.float().repeat_interleave(2, 2))
        raw = context.reshape(2, 1, 32).float() @ model.res_out.float().T
        normed = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6)
        want = normed * model.alpha_gate.tanh()[None, None, :] * model.slot_gate.tanh()[None, :, None]
        actual = model(q, near, fk, fv)
        assert v3.exact_tree(want, actual)
        assert torch.equal(model(q, near, fk, fv, 8), actual[:, :8])
        assert torch.equal(model(q, near, fk[:, :0], fv[:, :0]), torch.zeros_like(actual))
        assert torch.all(normed.norm(dim=-1) <= math.sqrt(24))
        model.slot_gate[3] = 0.0
        changed = model(q, near, fk, fv)
        assert not changed[:, 3].count_nonzero() and actual[:, 3].count_nonzero()
        assert torch.equal(actual[:, :3], changed[:, :3]) and torch.equal(actual[:, 4:], changed[:, 4:])
    with pytest.raises(ValueError, match="width"):
        model(q, near, fk, fv, 17)
    with pytest.raises(ValueError, match="one anchor"):
        model(q.repeat(1, 2, 1, 1), near, fk, fv)


def test_refresh_causality_and_disjoint_windows():
    g = torch.Generator().manual_seed(7)
    q = torch.randn(3075, 4, 8, generator=g)
    k = torch.randn(3075, 2, 8, generator=g)
    first = v3.slots_at(q, k, 3072)
    assert first.shape == (496,)
    assert first[-1] < 3072 - 2048 and torch.all(first.diff() > 0)
    torch.testing.assert_close(v3.slots_at(q, k, 3075), first, rtol=0, atol=0)
    assert not len(v3.slots_at(q, k, 1536))
    for length, count in [(2560, 30), (4096, 48), (6144, 48)]:
        starts = v3.anchor_lengths(length, 48)
        assert len(starts) == count and starts[0] == 2080 and starts[-1] <= length - 16
        assert torch.all(starts.diff() >= 16)


def test_top64_teacher_probabilities_and_tail_kld():
    torch.manual_seed(10)
    teacher = torch.randn(3, 80)
    student = torch.randn_like(teacher).requires_grad_()
    ids, lp, tail_logp = v3.top_teacher(teacher)
    assert ids.dtype == torch.int32 and lp.dtype == torch.float32 and lp.shape == (3, 64)
    assert torch.equal(ids.long(), teacher.topk(64).indices)
    torch.testing.assert_close(lp, teacher.log_softmax(-1).gather(-1, ids.long()))
    a = torch.cat((lp.exp(), tail_logp.exp()), -1)
    probs = student.softmax(-1).gather(-1, ids.long())
    b = torch.cat((probs, 1 - probs.sum(-1, keepdim=True)), -1)
    expected = (a * (a.log() - b.log())).sum(-1)
    got = v3.teacher_kl(student, ids, lp, tail_logp)
    torch.testing.assert_close(got, expected, atol=5e-7, rtol=1e-6)
    got.sum().backward()
    assert torch.isfinite(student.grad).all()
    ids, lp, tail = v3.top_teacher(teacher[:, :64])
    torch.testing.assert_close(v3.teacher_kl(student[:, :64], ids, lp, tail),
                               v3.full_kl(teacher[:, :64], student[:, :64]))


def test_corpus_disjoint_and_falls_back(monkeypatch):
    calls = []

    def load(name, config, *, split, streaming):
        assert streaming and "/" in name
        calls.append((name, config, split))
        if name == "code-search-net/code_search_net":
            raise OSError("down")
        for index in range(500):
            word = (name, split, index)
            yield {"text": repr(word), "question": repr(word), "answer": "work"}

    class Tokenizer:
        def __init__(self):
            self.vocab = {}

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [self.vocab.setdefault(text, len(self.vocab) + 1)] * 400

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    training, held_out = v3.corpus(Tokenizer(), 6, 1, 1)
    assert [len(tokens) for tokens, _, _ in held_out] == [t + 16 for t in v3.EVAL_LENGTHS]
    assert all(4096 <= len(tokens) <= 6144 for tokens, _, _ in training)
    assert set(torch.cat([row[0] for row in training]).tolist()).isdisjoint(
        torch.cat([row[0] for row in held_out]).tolist()
    )
    assert {src for _, sources, _ in training for src in sources} == {"Salesforce/wikitext", "openai/gsm8k"}
    assert ("Salesforce/wikitext", "wikitext-103-raw-v1", "validation") in calls
    assert ("openai/gsm8k", "main", "test") in calls


def test_each_prefill_uses_only_its_prefix_and_aligns_teacher_and_drafter():
    class Capture:
        def __init__(self):
            self.prefixes = []

        def prefill(self, tokens, positions):
            assert positions == 1
            self.prefixes.append(len(tokens))
            q = torch.zeros(len(tokens), 4, 8, dtype=v3.DTYPE)
            k = torch.full((len(tokens), 2, 8), len(tokens), dtype=v3.DTYPE)
            return {"q": q, "k": k, "v": k.clone(), "features": k[:, 0]}, None

        def target_logits(self, tokens, positions):
            assert len(tokens) == int(positions[-1]) + 1
            logits = torch.full((len(positions), 80), -15.0)
            logits.scatter_(1, (positions % 80)[:, None], 15.0)
            return logits

    class Core(nn.Module):
        lm_head = torch.zeros(80, 8)

        def forward(self, features, tokens, anchors, block):
            # live view: H[0:T] + zero placeholder row T, ids[0:T+1] whose last entry is the anchor t_T
            assert torch.equal(tokens[anchors], anchors) and len(tokens) == len(features) == int(anchors) + 1
            assert not features[-1].count_nonzero()
            return features[anchors, None].expand(-1, block, -1) + block

    cap = Capture()
    shard = v3.capture_shard(cap, Core(), torch.arange(4096), v3.anchor_lengths(4096, 48))
    assert cap.prefixes == shard["lengths"].tolist()
    assert all(near.shape == (2048, 2, 8) and (near == t.to(v3.DTYPE)).all()
               for near, t in zip(shard["near_k"], shard["lengths"], strict=True))
    q = shard["q_anchor"]
    assert q.shape == (48, 4, 8) and q.dtype == v3.DTYPE
    assert shard["base_hidden"][8].shape == (48, 8, 8)
    assert shard["base_hidden"][16].shape == (48, 16, 8)
    assert torch.all(shard["base_hidden"][8] == 8) and torch.all(shard["base_hidden"][16] == 16)
    assert torch.equal(shard["teacher_ids"][:, :, 0], (shard["lengths"][:, None] - 1 + torch.arange(16)) % 80)
    assert len(shard["selected_slots"][0]) == 32 and len(shard["selected_slots"][-1]) == 496


def test_document_capture_reuses_qsa_hook_and_live_verification(monkeypatch):
    attention = nn.Identity()
    seen = []

    class Target(nn.Module):
        embedding = nn.Embedding(80, 4)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, *, input_ids, use_cache, logits_to_keep):
            assert not use_cache
            h = self.embedding(input_ids)
            attention(h)
            if cap.taps.enabled:
                cap.taps.feats[0] = h
            pos = logits_to_keep if torch.is_tensor(logits_to_keep) else slice(-logits_to_keep, None)
            return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids[:, pos] + 1, 80).float())

    def hook(module, args, kwargs, length, stride):
        assert module is attention and args[0].shape[1] == length == stride
        seen.append(length)
        return {"q": args[0][0], "k": args[0][0], "v": args[0][0]}

    monkeypatch.setattr(v3, "capture_qsa", hook)
    cap = v3.DocumentCapture.__new__(v3.DocumentCapture)
    cap.attn, cap.target, cap.device, cap.stride = attention, Target(), "cpu", 10
    cap.taps = SimpleNamespace(feats={}, ids=[0], enabled=False)
    record, logits = cap.prefill(torch.arange(10), torch.tensor([3, 5]))
    assert seen == [10] and not cap.taps.enabled and not cap.taps.feats
    assert record["features"].shape == (10, 4) and record["features"].dtype == v3.DTYPE
    assert logits.argmax(-1).tolist() == [4, 6]
    assert cap.verify(torch.arange(3), torch.tensor([11, 12])).tolist() == [3, 12, 13]
    assert seen == [10]


def test_real_rollout_samples_anchor_and_recaptures_only_verified_prefix(monkeypatch):
    seen = []
    proposed = []

    class Capture:
        target = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None))

        def prefill(self, tokens, positions):
            assert positions == 1
            seen.append(tokens.tolist())
            n = len(tokens)
            q = torch.ones(63, 4, 8, dtype=v3.DTYPE)
            kv = torch.ones(n, 2, 8, dtype=v3.DTYPE)
            return {"q": q, "q_start": n - len(q), "k": kv, "v": kv,
                    "features": torch.ones(n, 4)}, torch.eye(80)[5:6]

        def verify(self, prefix, draft):
            return prefix[-1].expand(len(draft) + 1) + 2

    class Core(nn.Module):
        lm_head = torch.zeros(80, 4, dtype=v3.DTYPE)

        def forward(self, features, tokens, anchors, block):
            assert not features[-1].count_nonzero() and anchors.item() == len(tokens) - 1
            return features.new_zeros(1, block, 4)

    def pick(core, hidden, anchor):
        proposed.append((hidden.shape[1], anchor.item(), bool(hidden.count_nonzero())))
        return torch.arange(1, hidden.shape[1] + 1) + anchor

    monkeypatch.setattr(v3, "selector_picks", pick)
    model = v3.BifocalAnchorResidualV3(2, 2, 8, 4)
    with torch.no_grad():
        model.alpha_gate.fill_(0.25)
    prompt = torch.zeros(2079, dtype=torch.long)
    result = v3.real_rollouts(model, Capture(), Core(), prompt, SimpleNamespace(rollout_tokens=3))
    assert set(result) == {(8, "base"), (8, "v3"), (16, "base"), (16, "v3")}
    assert seen == [prompt.tolist(), [*prompt.tolist(), 5], [*prompt.tolist(), 5, 7]]
    for width in (8, 16):
        assert (width - 1, 5, False) in proposed
        assert (width - 1, 7, True) in proposed


def test_far_selection_breaks_equal_mass_ties_by_position():
    q, k = torch.zeros(32, 4, 8), torch.zeros(3072, 2, 8)
    assert v3.pick_slots(q, k).tolist() == list(range(496))


@pytest.mark.parametrize("width", [8, 16])
def test_speculative_rollout_reanchors_and_only_commits_verified_tokens(width):
    visited = []

    def propose(prefix, size):
        assert size == width
        visited.append(prefix.tolist())
        draft = torch.arange(int(prefix[-1]) + 1, int(prefix[-1]) + 1 + size)
        if len(visited) == 1:
            draft[1] = 23
        return draft

    def verify(prefix, draft):
        # Causal greedy verifier must disagree after the first rejection's wrong token.
        return torch.cat((prefix[-1:], draft)) + 1

    stat = v3.rollout(torch.tensor([0]), width, 2 + width + 1, propose, verify)
    assert visited == [[0], [0, 1, 2]]
    assert stat == {"accepted": width + 1, "proposed": 2 * width, "rounds": 2,
                    "AL": 1 + (width + 1) / 2, "rate": (width + 1) / (2 * width)}
    stop = v3.rollout(torch.tensor([0]), width, 32, propose, verify, eos={2})
    assert stop["accepted"] == 2 and stop["rounds"] == 1


def test_strict_verdict():
    metrics = {"short_kld": 0.0, "long_al_b8_v3": 2, "long_al_b8_base": 1, "long_kld_v3": 0.4, "long_kld_base": 0.5}
    assert v3.verdict(metrics, True) == "GO"
    assert v3.verdict(metrics, False) == "DROP"
    assert v3.verdict(dict(metrics, short_kld=1e-12), True) == "DROP"
    assert v3.verdict(dict(metrics, long_al_b8_v3=1), True) == "HOLD"
    assert v3.verdict(dict(metrics, long_kld_v3=0.5), True) == "HOLD"


def test_atomic_checkpoint_and_configuration(tmp_path):
    model = v3.BifocalAnchorResidualV3(2, 2, 8, 24)
    args = SimpleNamespace(lr=0.01)
    opt = v3.optimizer_for(model, args)
    opt.zero_grad()
    model.alpha_gate.sum().backward()
    opt.step()
    path = tmp_path / "nested" / "checkpoint.pt"
    v3.save_checkpoint(path, model, opt, 10, {"seed": 1})
    fresh = v3.BifocalAnchorResidualV3(2, 2, 8, 24)
    new_opt = v3.optimizer_for(fresh, args)
    assert v3.restore_checkpoint(path, fresh, new_opt, {"seed": 1}) == 10
    assert v3.exact_tree(model.state_dict(), fresh.state_dict())
    assert v3.exact_tree(opt.state_dict(), new_opt.state_dict())
    with pytest.raises(ValueError, match="configuration or corpus"):
        v3.restore_checkpoint(path, fresh, new_opt, {"seed": 2})
    assert list(path.parent.iterdir()) == [path]


def test_dry_run_resume_smoke_and_archive(tmp_path):
    out = tmp_path / "out"
    checkpoint = tmp_path / "drive"
    tar = tmp_path / "archive.tar.gz"
    cli = ["--dry-run", "--resume-smoke", "--out-dir", str(out), "--out-tar",
           str(tar), "--checkpoint-dir", str(checkpoint)]
    assert v3.main(cli + ["--steps", "2"]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["smoke_pass"] and receipt["step0_identity"] and receipt["metrics"]["short_kld"] == 0.0
    assert (receipt["smoke_train"], receipt["smoke_eval"], receipt["steps"]) == (20, 10, 2)
    assert receipt["verdict"] == "HOLD" and receipt["causal_contract"] == "v3_pre_verify_q_tm1_slot1"
    assert (checkpoint / "ckpt-v3.pt").is_file()
    artifact = out / "bifocal_drafter_v3.gguf"
    reader = gguf.GGUFReader(artifact)
    assert reader.fields["GGUF.version"].contents() == 3
    assert reader.fields["bifocal.version"].types == [gguf.GGUFValueType.UINT32]
    assert reader.fields["bifocal.res_norm_eps"].types == [gguf.GGUFValueType.FLOAT32]
    assert [tuple(t.shape) for t in reader.tensors] == [(256, 256, 2), (4096, 2048), (2048,), (16,)]
    assert [t.tensor_type.name for t in reader.tensors] == ["BF16", "BF16", "F32", "F32"]
    with tarfile.open(tar, "r:gz") as archive:
        assert set(archive.getnames()) == {"SHA256SUMS", "receipt.json", artifact.name}
        for row in archive.extractfile("SHA256SUMS").read().decode().splitlines():
            digest, name = row.split()
            assert digest == hashlib.sha256(archive.extractfile(name).read()).hexdigest()
    assert receipt["gguf_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()


def test_sanity_json_matches_serialized_weights_and_both_geometries(tmp_path):
    assert v3.main(["--dump-sanity-parity", str(tmp_path)]) == 0
    record = json.loads((tmp_path / "sanity_parity_v3.json").read_text())
    gguf_path = tmp_path / "bifocal_drafter_v3_sanity.gguf"
    assert record["gguf_sha256"] == hashlib.sha256(gguf_path.read_bytes()).hexdigest()
    reader = gguf.GGUFReader(gguf_path)
    assert all(t.name.startswith(v3.TENSOR_PREFIX) for t in reader.tensors)

    model = v3.BifocalAnchorResidualV3()
    with torch.no_grad():
        for param, desc in zip(model.parameters(), reader.tensors, strict=True):
            stored = torch.from_numpy(desc.data.copy())
            if desc.tensor_type.name == "BF16":
                stored = stored.view(torch.bfloat16)
            param.copy_(stored.reshape(param.shape))
        assert torch.all(model.alpha_gate == 0.25) and model.slot_gate[0] == 0 and torch.all(model.slot_gate[1:] == 0.5)
        for case, dims in ((record, (2112, 32, 8)), (record["production"], (3072, 496, 16))):
            assert (case["T"], case["far"], case["B"]) == dims
            assert case["alpha0_all_zeros"] and not torch.tensor(case["alpha0_delta"]).count_nonzero()
            q_recent, q_anchor, k, v, base = (torch.tensor(case[key]) for key in (
                "q_recent", "q_anchor", "k_all", "v_all", "base_hidden"
            ))
            slots = v3.pick_slots(q_recent, k[0], far=case["far"])
            assert slots.tolist() == case["selected_slots"]
            args = q_anchor, k[:, -case["near"]:], k[:, slots], v[:, slots]
            raw, normed = model.projection(*args)
            delta = model(*args, width=case["B"])
            for key, tensor in (("raw", raw), ("normed", normed), ("delta", delta), ("hidden_out", base + delta)):
                assert v3.exact_tree(tensor, torch.tensor(case["alpha025_" + key]))


def _production_model(alpha=0.3):
    torch.manual_seed(3)
    model = v3.BifocalAnchorResidualV3()
    with torch.no_grad():
        model.alpha_gate.fill_(alpha)
    return model


def _residual(model, inputs, width=16):
    if not len(inputs["selected_slots"]):
        return torch.zeros(1, width, model.hidden)
    args = (inputs["q_anchor"][None, None], inputs["near_k"][None], inputs["far_k"][None], inputs["far_v"][None])
    return model(*args, width=width)


def test_strict_causality_invariance_at_and_after_T():
    g = torch.Generator().manual_seed(11)
    n, t = 2400, 2100  # refresh = 2080 -> far indices 0..31
    q, k, v, h = (torch.randn(n, *shape, generator=g) for shape in ((16, 256), (2, 256), (2, 256), (8,)))
    model = _production_model()
    with torch.no_grad():
        ref = v3.causal_inputs(q, k, v, t)
        ref_delta = _residual(model, ref)
        assert len(ref["selected_slots"]) == 32 and ref["near_k"].shape[0] == v3.NEAR_WINDOW and ref_delta.count_nonzero()
        assert ref["recent_q"].shape[0] == 32 and ref["selected_slots"].max() < t - t % 32 - v3.NEAR_WINDOW
        q2, k2, v2_, h2 = (x.clone() for x in (q, k, v, h))
        for x in (q2, k2, v2_, h2):
            x[t:] = torch.randn_like(x[t:]) * 100  # index T and beyond: must never be read
        got = v3.causal_inputs(q2, k2, v2_, t)
        for key, value in ref.items():
            assert (got[key].float() - value.float()).abs().max() == 0.0, key
        assert (_residual(model, got) - ref_delta).abs().max() == 0.0
    assert torch.equal(h[:t], h2[:t])


def test_capture_and_base_blocks_never_read_position_T_or_later():
    t = 2112
    n = t + 16

    class Capture:
        def target_logits(self, tokens, positions):
            return torch.zeros(len(positions), 80)

        def prefill(self, tokens, positions):
            assert len(tokens) == t
            e = tokens.float()[:, None]
            q = (e.cumsum(0) % 7)[:, :, None].expand(-1, 4, 8).to(v3.DTYPE).contiguous()
            k = (e.cumsum(0) % 5)[:, :, None].expand(-1, 2, 8).to(v3.DTYPE).contiguous()
            return {"q": q, "k": k, "v": k.clone(), "features": e.cumsum(0).expand(-1, 4).to(v3.DTYPE)}, None

    class Core(nn.Module):
        lm_head = torch.zeros(80, 4)

        def forward(self, features, tokens, anchors, block):
            assert len(features) == len(tokens) == int(anchors) + 1 and not features[-1].count_nonzero()
            return tokens[anchors].float().expand(1, block, 4).to(v3.DTYPE)

    ids = torch.arange(n) % 70
    lengths = torch.tensor([t])
    shard = v3.capture_shard(Capture(), Core(), ids, lengths)
    future = ids.clone()
    future[t + 1:] = (future[t + 1:] + 13) % 70  # everything after the anchor t_T may change
    other = v3.capture_shard(Capture(), Core(), future, lengths)
    for key in ("q_anchor",):
        assert torch.equal(shard[key], other[key])
    assert torch.equal(shard["base_hidden"][16], other["base_hidden"][16])
    assert torch.equal(shard["selected_slots"][0], other["selected_slots"][0])
    assert torch.equal(shard["q_anchor"][0], Capture().prefill(ids[:t], torch.tensor([0]))[0]["q"][t - 1])
    # the anchor token t_T itself is the drafter's row-0 input and does change the block
    moved = ids.clone()
    moved[t] = (moved[t] + 1) % 70
    assert not torch.equal(v3.capture_shard(Capture(), Core(), moved, lengths)["base_hidden"][16], shard["base_hidden"][16])


@pytest.mark.parametrize(("t", "far_count"), [(2048, 0), (2079, 0), (2080, 32)])
def test_refresh_boundary(t, far_count):
    g = torch.Generator().manual_seed(5)
    q, k, v = (torch.randn(t + 40, *shape, generator=g) for shape in ((16, 256), (2, 256), (2, 256)))
    model = _production_model()
    with torch.no_grad():
        inputs = v3.causal_inputs(q, k, v, t)
        delta = _residual(model, inputs)
    assert len(inputs["selected_slots"]) == far_count
    if far_count == 0:
        assert (delta == 0.0).all() and not delta.count_nonzero()
    else:
        assert inputs["selected_slots"].tolist() == list(range(32)) and delta.count_nonzero()
        assert delta[:, 0].count_nonzero() == 0 and delta[:, 1:].count_nonzero()
    # the same boundary through the training gather
    shard = {"lengths": torch.tensor([t]), "q_anchor": q[t - 1:t].to(v3.DTYPE), "selected_slots": [inputs["selected_slots"]],
             "k": k, "v": v}
    with torch.no_grad():
        rows = v3.residual_rows(model, shard, [0], 16)
    assert bool(rows.count_nonzero()) == bool(far_count)


def test_slot_gate_zero_is_frozen_and_rows_match_scatter_kernel():
    torch.manual_seed(1)
    model = v3.BifocalAnchorResidualV3(2, 2, 8, 24)
    with torch.no_grad():
        model.alpha_gate.copy_(torch.linspace(0.1, 0.9, 24))
    q, near, fk, fv = (torch.randn(shape) for shape in ((1, 1, 4, 8), (1, 19, 2, 8), (1, 4, 2, 8), (1, 4, 2, 8)))
    weights = (torch.arange(16.0) + 1)[None, :, None]
    with torch.no_grad():
        model.slot_gate[2] = 0.3
    before = model.slot_gate.detach().clone()
    opt = v3.optimizer_for(model, SimpleNamespace(lr=0.05))
    for _ in range(3):
        opt.zero_grad()
        (model(q, near, fk, fv) * weights).sum().backward()
        assert model.slot_gate.grad[0] == 0.0
        opt.step()
        model.freeze_slot0()
        assert model.slot_gate[0] == 0.0
    assert model.slot_gate[1] != model.slot_gate[2] and (model.slot_gate[1:] != before[1:]).all()
    with torch.no_grad():
        raw, _ = model.projection(q, near, fk, fv)
        inv_rms = torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + 1e-6)
        out = model(q, near, fk, fv, width=16)
        for j in range(16):
            want = raw[0, 0] * inv_rms[0, 0] * model.alpha_gate.tanh() * model.slot_gate[min(j, 15)].tanh()
            assert (out[0, j] - want).abs().max() < 1e-6
        assert not out[0, 0].count_nonzero()


def test_training_loss_trains_rows_1_to_B_minus_1_only():
    torch.manual_seed(2)
    model = v3.BifocalAnchorResidualV3(2, 2, 8, 24)
    with torch.no_grad():
        model.alpha_gate.fill_(0.4)
    head = torch.randn(80, 24)
    q, k, v = torch.randn(1, 4, 8), torch.randn(60, 2, 8), torch.randn(60, 2, 8)
    ids, lp, tail = v3.top_teacher(torch.randn(1, 16, 80))
    shard = {"lengths": torch.tensor([50]), "q_anchor": q, "selected_slots": [torch.arange(10)], "k": k, "v": v,
             "base_hidden": {8: torch.randn(1, 8, 24), 16: torch.randn(1, 16, 24)},
             "teacher_ids": ids, "teacher_logp": lp, "teacher_tail_logp": tail}
    v3.step_loss(model, head, shard, [0], 0.05, 0.0, 24).backward()
    assert model.slot_gate.grad[0] == 0.0  # row 0 never reaches the loss
    assert model.slot_gate.grad[1:].abs().min() > 0  # B=16 trains every slot 1..15


def test_gguf_export_roundtrip_contract(tmp_path):
    model = v3.BifocalAnchorResidualV3()
    with torch.no_grad():
        model.alpha_gate.fill_(0.1)
        model.slot_gate[1:] = torch.linspace(0.2, 0.9, 15)
    path = tmp_path / "bifocal_drafter_v3.gguf"
    v3.export_gguf(path, model)
    reader = gguf.GGUFReader(path)
    assert reader.fields["bifocal.version"].contents() == 2
    assert reader.fields["bifocal.version"].types == [gguf.GGUFValueType.UINT32]
    assert reader.fields["bifocal.res_norm_eps"].types == [gguf.GGUFValueType.FLOAT32]
    assert reader.fields["bifocal.causal_contract"].contents() == "v3_pre_verify_q_tm1_slot1"
    assert reader.fields["bifocal.refresh_stride"].contents() == 32
    assert [t.name for t in reader.tensors] == [
        "bifocal.k_adapter", "bifocal.res_out", "bifocal.alpha_gate", "bifocal.slot_gate"]
    assert [tuple(t.shape) for t in reader.tensors] == [(256, 256, 2), (4096, 2048), (2048,), (16,)]
    assert [t.tensor_type.name for t in reader.tensors] == ["BF16", "BF16", "F32", "F32"]
    gate = torch.from_numpy(reader.tensors[3].data.copy())
    assert gate[0] == 0.0 and torch.equal(gate, model.slot_gate.detach())
    with torch.no_grad():
        model.slot_gate[0] = 0.25
    with pytest.raises(ValueError, match=r"slot_gate\[0\]"):
        v3.export_gguf(tmp_path / "bad.gguf", model)
