"""CPU checks for the BIFOCAL v2 training, rollout and S1 export contracts."""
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
import colab_bifocal_anchor_residual_df2_v2 as v2  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward_matches_contract_and_first_gradient(dtype):
    torch.manual_seed(7)
    model = v2.BifocalAnchorResidualV2(2, 2, 8, 24)
    assert list(dict(model.named_parameters())) == ["k_adapter", "res_out", "alpha_gate", "slot_gate"]
    assert torch.equal(model.k_adapter, torch.eye(8).repeat(2, 1, 1))
    assert 0.015 < model.res_out.std() < 0.025
    assert torch.equal(model.slot_gate, torch.full((16,), 0.5))
    q, near, fk, fv = (torch.randn(shape).to(dtype) for shape in (
        (2, 1, 4, 8), (2, 19, 2, 8), (2, 4, 2, 8), (2, 4, 2, 8)
    ))
    base = torch.randn(2, 16, 24).to(dtype)
    delta = model(q, near, fk, fv)
    assert delta.dtype == dtype and delta.shape == base.shape and not delta.count_nonzero()
    assert v2.exact_tree(base, base + delta)
    delta.float().sum().backward()
    assert torch.count_nonzero(model.alpha_gate.grad)
    assert all(not p.grad.count_nonzero() for p in (model.k_adapter, model.res_out, model.slot_gate))

    with torch.no_grad():
        model.k_adapter.add_(torch.randn_like(model.k_adapter) * 0.1)
        model.alpha_gate.copy_(torch.linspace(-1, 1, 24))
        model.slot_gate.copy_(torch.linspace(-1, 1, 16))
        adapted = torch.einsum("ntkd,kde->ntke", fk, model.k_adapter.to(dtype))
        scores = v2.SCALE * torch.einsum(
            "nbhd,nthd->nbht", q, torch.cat([near, adapted], 1).repeat_interleave(2, 2)
        ).float()
        far_weights = torch.exp(scores[..., -4:] - scores.logsumexp(-1, keepdim=True)).to(dtype)
        context = torch.einsum("nbht,nthd->nbhd", far_weights, fv.repeat_interleave(2, 2))
        raw = context.reshape(2, 1, 32).float() @ model.res_out.float().T
        normed = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6)
        want = normed * model.alpha_gate.tanh()[None, None, :] * model.slot_gate.tanh()[None, :, None]
        actual = model(q, near, fk, fv)
        assert v2.exact_tree(want.to(dtype), actual)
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
    first = v2.slots_at(q, k, 3072)
    assert first.shape == (496,)
    assert first[-1] < 3072 - 2048 and torch.all(first.diff() > 0)
    torch.testing.assert_close(v2.slots_at(q, k, 3075), first, rtol=0, atol=0)
    assert not len(v2.slots_at(q, k, 1536))
    for length, count in [(2560, 30), (4096, 48), (6144, 48)]:
        starts = v2.anchor_lengths(length, 48)
        assert len(starts) == count and starts[0] == 2080 and starts[-1] <= length - 16
        assert torch.all(starts.diff() >= 16)


def test_top64_teacher_probabilities_and_tail_kld():
    torch.manual_seed(10)
    teacher = torch.randn(3, 80)
    student = torch.randn_like(teacher).requires_grad_()
    ids, lp, tail_logp = v2.top_teacher(teacher)
    assert ids.dtype == torch.int32 and lp.dtype == torch.float32 and lp.shape == (3, 64)
    assert torch.equal(ids.long(), teacher.topk(64).indices)
    torch.testing.assert_close(lp, teacher.log_softmax(-1).gather(-1, ids.long()))
    a = torch.cat((lp.exp(), tail_logp.exp()), -1)
    probs = student.softmax(-1).gather(-1, ids.long())
    b = torch.cat((probs, 1 - probs.sum(-1, keepdim=True)), -1)
    expected = (a * (a.log() - b.log())).sum(-1)
    got = v2.teacher_kl(student, ids, lp, tail_logp)
    torch.testing.assert_close(got, expected, atol=5e-7, rtol=1e-6)
    got.sum().backward()
    assert torch.isfinite(student.grad).all()
    ids, lp, tail = v2.top_teacher(teacher[:, :64])
    torch.testing.assert_close(v2.teacher_kl(student[:, :64], ids, lp, tail),
                               v2.full_kl(teacher[:, :64], student[:, :64]))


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
        vocab = {}

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [self.vocab.setdefault(text, len(self.vocab) + 1)] * 400

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    training, held_out = v2.corpus(Tokenizer(), 6, 1, 1)
    assert [len(tokens) for tokens, _, _ in held_out] == [t + 16 for t in v2.EVAL_LENGTHS]
    assert all(4096 <= len(tokens) <= 6144 for tokens, _, _ in training)
    assert set(torch.cat([row[0] for row in training]).tolist()).isdisjoint(
        torch.cat([row[0] for row in held_out]).tolist()
    )
    assert {src for _, sources, _ in training for src in sources} == {"Salesforce/wikitext", "openai/gsm8k"}
    assert ("Salesforce/wikitext", "wikitext-103-raw-v1", "validation") in calls
    assert ("openai/gsm8k", "main", "test") in calls


def test_one_prefill_shares_kv_and_aligns_teacher_and_drafter():
    class Capture:
        calls = 0

        def prefill(self, tokens, positions):
            self.calls += 1
            q = torch.zeros(len(tokens), 4, 8, dtype=v2.DTYPE)
            k = torch.zeros(len(tokens), 2, 8, dtype=v2.DTYPE)
            logits = torch.full((len(positions), 80), -15.0)
            logits.scatter_(1, (positions % 80)[:, None], 15.0)
            return {"q": q, "k": k, "v": k.clone(), "features": k[:, 0]}, logits

    class Core(nn.Module):
        lm_head = torch.zeros(80, 8)

        def forward(self, features, tokens, anchors, block):
            assert torch.equal(tokens[anchors], anchors)
            return features[anchors, None].expand(-1, block, -1) + block

    cap = Capture()
    shard = v2.capture_shard(cap, Core(), torch.arange(4096), v2.anchor_lengths(4096, 48))
    assert cap.calls == 1
    assert shard["k"].shape == shard["v"].shape == (4096, 2, 8)
    q = shard["q_anchor"]
    assert q.shape == (48, 4, 8) and q.dtype == v2.DTYPE
    assert shard["base_hidden"][8].shape == (48, 8, 8)
    assert shard["base_hidden"][16].shape == (48, 16, 8)
    assert torch.all(shard["base_hidden"][8] == 9) and torch.all(shard["base_hidden"][16] == 17)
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

    monkeypatch.setattr(v2.v1, "capture_qsa", hook)
    cap = v2.DocumentCapture.__new__(v2.DocumentCapture)
    cap.attn, cap.target, cap.device = attention, Target(), "cpu"
    cap.taps = SimpleNamespace(feats={}, ids=[0], enabled=False)
    record, logits = cap.prefill(torch.arange(10), torch.tensor([3, 5]))
    assert seen == [10] and not cap.taps.enabled and not cap.taps.feats
    assert record["features"].shape == (10, 4) and record["features"].dtype == v2.DTYPE
    assert logits.argmax(-1).tolist() == [4, 6]
    assert cap.verify(torch.arange(3), torch.tensor([11, 12])).tolist() == [3, 12, 13]
    assert seen == [10]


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

    stat = v2.rollout(torch.tensor([0]), width, 2 + width + 1, propose, verify)
    assert visited == [[0], [0, 1, 2]]
    assert stat == {"accepted": width + 1, "proposed": 2 * width, "rounds": 2,
                    "AL": 1 + (width + 1) / 2, "rate": (width + 1) / (2 * width)}
    stop = v2.rollout(torch.tensor([0]), width, 32, propose, verify, eos={2})
    assert stop["accepted"] == 2 and stop["rounds"] == 1


def test_strict_verdict():
    metrics = dict(short_kld=0.0, long_al_b8_v2=2, long_al_b8_base=1, long_kld_v2=0.4, long_kld_base=0.5)
    assert v2.verdict(metrics, True) == "GO"
    assert v2.verdict(metrics, False) == "DROP"
    assert v2.verdict(dict(metrics, short_kld=1e-12), True) == "DROP"
    assert v2.verdict(dict(metrics, long_al_b8_v2=1), True) == "HOLD"
    assert v2.verdict(dict(metrics, long_kld_v2=0.5), True) == "HOLD"


def test_atomic_checkpoint_and_configuration(tmp_path):
    model = v2.BifocalAnchorResidualV2(2, 2, 8, 24)
    args = SimpleNamespace(lr=0.01)
    opt = v2.optimizer_for(model, args)
    opt.zero_grad()
    model.alpha_gate.sum().backward()
    opt.step()
    path = tmp_path / "nested" / "checkpoint.pt"
    v2.save_checkpoint(path, model, opt, 10, {"seed": 1})
    fresh = v2.BifocalAnchorResidualV2(2, 2, 8, 24)
    new_opt = v2.optimizer_for(fresh, args)
    assert v2.restore_checkpoint(path, fresh, new_opt, {"seed": 1}) == 10
    assert v2.exact_tree(model.state_dict(), fresh.state_dict())
    assert v2.exact_tree(opt.state_dict(), new_opt.state_dict())
    with pytest.raises(ValueError, match="configuration or corpus"):
        v2.restore_checkpoint(path, fresh, new_opt, {"seed": 2})
    assert list(path.parent.iterdir()) == [path]


def test_dry_run_resume_smoke_and_archive(tmp_path):
    out = tmp_path / "out"
    checkpoint = tmp_path / "drive"
    tar = tmp_path / "archive.tar.gz"
    cli = ["--dry-run", "--resume-smoke", "--out-dir", str(out), "--out-tar",
           str(tar), "--checkpoint-dir", str(checkpoint)]
    assert v2.main(cli + ["--steps", "2"]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["smoke_pass"] and receipt["step0_identity"] and receipt["metrics"]["short_kld"] == 0.0
    assert (receipt["smoke_train"], receipt["smoke_eval"], receipt["steps"]) == (20, 10, 2)
    assert receipt["verdict"] == "HOLD"
    assert (checkpoint / "ckpt-v2.pt").is_file()
    artifact = out / "bifocal_drafter_v2.gguf"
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
    assert v2.main(["--dump-sanity-parity", str(tmp_path)]) == 0
    record = json.loads((tmp_path / "sanity_parity_v2.json").read_text())
    gguf_path = tmp_path / "bifocal_drafter_v2_sanity.gguf"
    assert record["gguf_sha256"] == hashlib.sha256(gguf_path.read_bytes()).hexdigest()
    reader = gguf.GGUFReader(gguf_path)
    assert all(t.name.startswith(v2.TENSOR_PREFIX) for t in reader.tensors)

    model = v2.BifocalAnchorResidualV2()
    with torch.no_grad():
        for param, desc in zip(model.parameters(), reader.tensors, strict=True):
            stored = torch.from_numpy(desc.data.copy())
            if desc.tensor_type.name == "BF16":
                stored = stored.view(torch.bfloat16)
            param.copy_(stored.reshape(param.shape))
        assert torch.all(model.alpha_gate == 0.25) and torch.all(model.slot_gate == 0.5)
        for case, dims in ((record, (2112, 32, 8)), (record["production"], (3072, 496, 16))):
            assert (case["T"], case["far"], case["B"]) == dims
            assert case["alpha0_all_zeros"] and not torch.tensor(case["alpha0_delta"]).count_nonzero()
            q_recent, q_anchor, k, v, base = (torch.tensor(case[key]) for key in (
                "q_recent", "q_anchor", "k_all", "v_all", "base_hidden"
            ))
            slots = v2.pick_slots(q_recent, k[0], far=case["far"])
            assert slots.tolist() == case["selected_slots"]
            args = q_anchor, k[:, -case["near"]:], k[:, slots], v[:, slots]
            raw, normed = model.projection(*args)
            delta = model(*args, width=case["B"])
            for key, tensor in (("raw", raw), ("normed", normed), ("delta", delta), ("hidden_out", base + delta)):
                assert v2.exact_tree(tensor, torch.tensor(case["alpha025_" + key]))
