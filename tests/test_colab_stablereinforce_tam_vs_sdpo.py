"""Objective, paired evaluation, checkpoint and export tests for the S4 pilot."""

import copy
import importlib.util
import itertools
import json
import math
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
          / "colab_stablereinforce_tam_vs_sdpo.py")
spec = importlib.util.spec_from_file_location("stablereinforce_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_lam1_jsd_with_detached_teacher_differs_from_tam(torch):
    student = torch.tensor([[.8, .2], [.4, .6]]).log().requires_grad_()
    teacher = torch.tensor([[.4, .6], [.4, .6]]).log().requires_grad_()
    jsd = pilot.sdpo_jsd(student, teacher)
    expected = .5 * (.8 * math.log(.8 / .6) + .2 * math.log(.2 / .4)
                     + .4 * math.log(.4 / .6) + .6 * math.log(.6 / .4))
    assert jsd.tolist() == pytest.approx([expected, 0.], abs=1e-7)
    jsd.sum().backward()
    assert teacher.grad is None
    assert student.grad[0, 0] > 0
    assert student.grad[1].tolist() == pytest.approx([0., 0.], abs=1e-7)

    old = torch.tensor([.2, .6]).log()
    current = old.clone().requires_grad_()
    pg, *_ = pilot.tam_terms(current, old, torch.ones_like(old), 1.)
    pg.sum().backward()
    assert current.grad.tolist() == [-1., -1.]


@pytest.mark.parametrize(("advantage", "rescued", "deleted", "capped", "gradient"), [
    (1., [True, False, True, False], [False, True, False, False],
     [True, False, False, False], [-2., 0., -.25, -1.]),
    (-1., [False, True, False, False], [True, False, True, False],
     [False, True, False, False], [0., 2., 0., 1.]),
])
def test_tam_entropy_sign_m_ratio_cap_and_ledger(torch, advantage, rescued, deleted, capped, gradient):
    old = torch.tensor([.1, .2, .1, .1]).log()
    entropy = torch.tensor([1., 2., 1., 1.])
    current = (old + torch.tensor([4., 4., .25, 1.]).log()).requires_grad_()
    pg, window, rescued_mask, deleted_mask, capped_mask = pilot.tam_terms(
        current, old, entropy, advantage)
    assert window.tolist() == [True, True, True, False]
    assert rescued_mask.tolist() == rescued
    assert deleted_mask.tolist() == deleted
    assert capped_mask.tolist() == capped
    pg.sum().backward()
    assert current.grad.tolist() == pytest.approx(gradient)

    _, _, _, ledger = pilot.token_metrics(current, old, entropy, advantage, True)
    assert ledger["out_of_window"] == ledger["deleted_tokens"] + ledger["rescued_tokens"] == 3
    assert ledger["deleted_tokens"] == sum(deleted)
    assert ledger["capped_tokens"] == sum(capped)
    assert ledger["positive_deleted_tokens"] == (sum(deleted) if advantage > 0 else 0)
    stats = pilot.train_step_metrics([0, 1], 2., 3., .4, .8, ledger, [{"digest": "rollout"}])
    assert stats["reward_mean"] == stats["reward_std"] == .5
    assert stats["sampler_kl_k1"] == .1
    assert stats["sampler_kl_k3"] == .2
    assert stats["tam_discard_rate"] == sum(deleted) / 4
    _, _, _, unmasked = pilot.token_metrics(current, old, entropy, advantage, False)
    assert unmasked["deleted_tokens"] == unmasked["capped_tokens"] == 0


def test_fully_deleted_success_still_receives_kl_gradient(torch):
    current = torch.tensor([math.log(.8)], requires_grad=True)
    old = torch.tensor([math.log(.2)], requires_grad=True)
    pg, k1, k3, ledger = pilot.token_metrics(current, old, torch.tensor([2.]), 1., True)
    assert ledger["positive_trajectories_with_deletions"] == 1
    assert ledger["positive_trajectories_fully_deleted"] == 1
    assert k1.item() == pytest.approx(-math.log(4))
    assert k3.item() == pytest.approx(3 - math.log(4))
    (pg + .01 * k1).sum().backward(retain_graph=True)
    assert current.grad.tolist() == pytest.approx([-.01])
    current.grad = None
    (pg + .01 * k3).sum().backward()
    assert current.grad.tolist() == pytest.approx([.03])
    assert old.grad is None


def test_sampler_provenance_covers_prompt_tokens_reward_and_sampler():
    row = pilot.rollout_record("frozen", "s:0", [10], [20, 21], [-2., -3.], [1., 1.], 1)
    pilot.verify_rollout(row)
    for field in ("prompt", "tokens", "logprobs", "entropy", "reward", "checkpoint", "sequence_id"):
        tampered = copy.deepcopy(row)
        value = row[field]
        tampered[field] = [*value[1:], value[0] + 1] if isinstance(value, list) else str(value) + "x"
        with pytest.raises(ValueError, match="provenance"):
            pilot.verify_rollout(tampered)
    with pytest.raises(ValueError, match="incomplete"):
        pilot.rollout_record("frozen", "s:1", [10], [20], [], [1.], 0)


def test_pass_at_k_and_exact_mcnemar():
    successes = {0, 3}
    draws = list(itertools.combinations(range(10), 8))
    assert pilot.pass_at_k(10, 2, 8) == pytest.approx(
        sum(bool(successes.intersection(draw)) for draw in draws) / len(draws))
    for k in (1, 8, 64):
        assert pilot.pass_at_k(64, 0, k) == 0.
        assert pilot.pass_at_k(64, 64, k) == 1.
        assert pilot.pass_at_k(64, 1, k) == k / 64
    with pytest.raises(ValueError):
        pilot.pass_at_k(63, 1, 64)
    assert pilot.mcnemar_exact(0, 0) == pilot.mcnemar_exact(5, 5) == 1.
    assert pilot.mcnemar_exact(0, 5) == pilot.mcnemar_exact(5, 0) == .0625
    assert pilot.mcnemar_exact(1, 5) == .21875
    ci = pilot.paired_bootstrap_ci([.5, 1., .25], [0., .5, -.25])
    assert ci == dict(delta=.5, ci_lo=.5, ci_hi=.5, n_boot=2000)


def run_dry(directory, *args):
    return pilot.main(["--dry-run", "--smoke", "--n-heldout", "10",
                       "--drive-dir", str(directory), *map(str, args)])


def receipt(directory):
    return pilot.read_json(directory / "eval_receipt.json")


def test_only_arms_cpu_merge_has_exact_statistical_parity(tmp_path, monkeypatch):
    def no_live(*args, **kwargs):
        pytest.fail("merge/dry-run entered live data or evaluation")

    monkeypatch.setattr(pilot, "load_gsm8k_items", no_live)
    monkeypatch.setattr(pilot, "eval_vllm", no_live)
    full, merged = tmp_path / "whole", tmp_path / "merged"
    assert run_dry(full) == 0
    paths = []
    for arm in pilot.ARMS:
        shard = tmp_path / arm
        assert run_dry(shard, "--only-arms", arm) == 0
        path = shard / "per_item_counts.json"
        assert set(pilot.read_json(path)["counts"]) == {arm}
        paths.append(path)
    assert pilot.main(["--out-dir", str(merged), "--merge-counts", *map(str, reversed(paths))]) == 0
    partial, joined = pilot.read_json(full / "per_item_counts.json"), pilot.read_json(
        merged / "per_item_counts.json")
    for key in ("counts", "training", "smoke", "artifacts"):
        assert partial[key] == joined[key]
    for key in ("per_arm", "comparisons", "tail_audit", "gguf"):
        assert receipt(full)[key] == receipt(merged)[key]
    assert len(receipt(merged)["tail_audit"]["bins"]) == 5
    assert receipt(merged)["status"] == "complete"
    assert pilot.verify_sums(merged)


def test_dry_run_cli_never_imports_gpu_stack(tmp_path):
    command = [sys.executable, "-c",
               "import runpy, sys; script = sys.argv.pop(1); "
               "sys.modules.update({m: None for m in ['torch','vllm','datasets','transformers']}); "
               "sys.argv[0] = script; runpy.run_path(script, run_name='__main__')",
               str(SCRIPT), "--dry-run", "--n-heldout", "5", "--out-dir", str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["status"] == "complete"


def test_merge_refuses_mismatches_and_conflicts(tmp_path):
    run_dry(tmp_path, "--only-arms", "base")
    saved = pilot.read_json(tmp_path / "per_item_counts.json")
    incoming = copy.deepcopy(saved)
    incoming["protocol"]["seed"] = 99
    with pytest.raises(ValueError, match="incompatible.*protocol"):
        pilot.merge_stores(saved, incoming)
    incoming = copy.deepcopy(saved)
    key = incoming["item_ids"][0]
    incoming["counts"]["base"][key] = {"correct": 63, "first": False}
    with pytest.raises(ValueError, match="conflicting draws"):
        pilot.merge_stores(saved, incoming)
    incoming["counts"]["base"][key]["correct"] = 64
    with pytest.raises(ValueError, match="invalid draws"):
        pilot.merge_stores(saved, incoming)


def test_drive_resume_keeps_incremental_counts_and_artifacts(tmp_path, monkeypatch):
    drive, out, resumed = (tmp_path / name for name in ("drive", "out", "fresh-output"))
    original = pilot.Session.check

    def stop_after_two_items(session):
        rows = session.store["counts"].get("sdpo_lam1", {})
        if len(rows) == 2:
            raise pilot.TimeLimit
        return original(session)

    with monkeypatch.context() as patch:
        patch.setattr(pilot.Session, "check", stop_after_two_items)
        assert run_dry(drive, "--only-arms", "sdpo_lam1", "--out-dir", out) == 0
    assert receipt(out)["status"] == "partial_time_limit"
    partial = pilot.read_json(drive / "per_item_counts.json")
    assert len(partial["counts"]["sdpo_lam1"]) == 2
    assert (drive / "sdpo_lam1.gguf").exists()
    for path in out.iterdir():
        path.unlink()
    assert run_dry(drive, "--only-arms", "sdpo_lam1", "--out-dir", resumed) == 0
    final = pilot.read_json(resumed / "per_item_counts.json")
    assert len(final["counts"]["sdpo_lam1"]) == 10
    for key, row in partial["counts"]["sdpo_lam1"].items():
        assert final["counts"]["sdpo_lam1"][key] == row
    assert final["artifacts"] == partial["artifacts"]
    assert pilot.verify_sums(resumed)


def test_checkpoint_atomic_on_write_failure(tmp_path):
    path = tmp_path / "per_item_counts.json"
    pilot.save_json(path, {"committed": 1})
    with pytest.raises(RuntimeError):
        with pilot.atomic_file(path) as stream:
            stream.write(b'{"broken":')
            raise RuntimeError("interrupted")
    assert pilot.read_json(path) == {"committed": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_20_10_disk_resume_and_smoke_failure(tmp_path):
    advances = []

    def advance(state):
        advances.append(state["step"])
        state["step"] += 1
        state["momentum"] += 1. / state["step"]
        state["weight"] -= state["momentum"]

    def save(name, value):
        pilot.save_json(tmp_path / name, value)

    def load(name="resume"):
        return pilot.read_json(tmp_path / name)

    def initial():
        return dict(step=0, momentum=0., weight=0.)

    def stop_on_resume():
        if len(advances) == 22:
            raise pilot.TimeLimit

    with pytest.raises(pilot.TimeLimit):
        pilot.run_smoke(advance, initial, save, load, stop_on_resume)
    assert load("midpoint")["step"] == 10
    assert load()["step"] == 12
    result = pilot.run_smoke(advance, initial, save, load, lambda: None, checkpoint=True)
    assert (result["passed"], result["steps"], result["split"]) == (True, 20, 10)
    assert advances == list(range(20)) + list(range(10, 20))

    def tampered(name="resume"):
        state = load(name)
        state["momentum"] += 1.
        return state

    with pytest.raises(RuntimeError, match="20/10 smoke failed"):
        pilot.run_smoke(advance, initial, save, tampered, lambda: None)


def test_live_requires_smoke_and_drive(tmp_path, capsys):
    for arguments in ([], ["--smoke"], ["--drive-dir", str(tmp_path)]):
        with pytest.raises(SystemExit) as exc:
            pilot.main(arguments)
        assert exc.value.code == 2
        assert "live runs require --smoke and --drive-dir" in capsys.readouterr().err


def test_gguf_header_descriptors_hashes_and_tar(tmp_path):
    archive = tmp_path / "results.tar.gz"
    run_dry(tmp_path, "--out-tar", archive)
    report = receipt(tmp_path)
    for arm in pilot.ARMS[1:]:
        path = tmp_path / f"{arm}.gguf"
        assert path.read_bytes()[:8] == struct.pack("<4sI", b"GGUF", 3)
        manifest = pilot.gguf_manifest(path)
        assert len(manifest) == report["gguf"][arm]["tensors"] == 8
        assert manifest["blk.0.attn_q.weight.lora_a"][0] == (2, 16)
        assert manifest["blk.0.attn_q.weight.lora_b"][0] == (16, 2)
        assert pilot.sha256_file(path) == report["gguf"][arm]["sha256"]
    assert pilot.verify_sums(tmp_path)
    with tarfile.open(archive, "r:gz") as tar:
        assert set(tar.getnames()) == {"SHA256SUMS", "eval_receipt.json", "per_item_counts.json",
                                       "sdpo_lam1.gguf", "stablereinforce_tam.gguf"}
    broken = tmp_path / "sdpo_lam1.gguf"
    broken.write_bytes(broken.read_bytes()[:-1])
    assert not pilot.verify_sums(tmp_path)
    with pytest.raises(ValueError, match="tensor bounds"):
        pilot.gguf_manifest(broken)


def test_verifier_and_vllm_hardware_settings():
    assert pilot.verify_answer(r"<think>99</think> Result: \boxed{1,234.0}", "1234")[0]
    assert not pilot.verify_answer(r"<think>\boxed{1234}", "1234", truncated=True)[0]
    for major in (8, 9):
        assert pilot.eval_settings(major) == {"enforce_eager": False, "max_num_seqs": 512}
    assert pilot.eval_settings(10) == {"enforce_eager": True, "max_num_seqs": 512}


def test_factual_popularity_quintiles_and_margin_beta():
    factual = [dict(question=f"{dataset} {i}", answer="answer", wrong_answer="wrong",
                    dataset=dataset, popularity=i, baseline_known=True)
               for dataset in ("PopQA", "EntityQuestions") for i in range(10)]
    store = pilot.new_store({"tail_items": factual, "seed": 42}, ["math"])
    store["counts"] = {
        arm: {"math": {"correct": 0, "first": False}, **{
            pilot.question_hash(item["question"]): {
                "correct": 1 + index, "first": False, "margin": index * slope}
            for index, item in enumerate(factual)}}
        for arm, slope in zip(pilot.ARMS, (1., 2., .5), strict=True)}
    audit = pilot.summarize_counts(store)["tail_audit"]
    for bins in audit["datasets"].values():
        assert [row["bin"] for row in bins] == list(range(1, 6))
        assert bins[0]["arms"]["sdpo_lam1"]["beta"] == 2.
        assert bins[0]["arms"]["stablereinforce_tam"]["delta_pass_at_16"] == 0.


def test_exact_billed_cu_is_deduplicated_and_unknown_is_reported(tmp_path):
    store = pilot.new_store({"seed": 42, "tail_items": []}, ["item"])
    store["spend"] = {"one": {"wall_seconds": 30., "cu": "12.10"},
                      "two": {"wall_seconds": 2., "cu": None}}
    pilot.package(tmp_path, store, "partial")
    assert receipt(tmp_path)["spend"]["reported_cu"] == "12.10"
    assert receipt(tmp_path)["spend"]["billed_cu"] is None
    pilot.merge_stores(store, copy.deepcopy(store))
    args = SimpleNamespace(session_id="two", dry_run=False, max_runtime_sec=3600,
                           cu_used=pilot.parse_cu("0.12"))
    pilot.Session(args, store, tmp_path / "per_item_counts.json", 0)
    pilot.package(tmp_path, store, "partial")
    assert receipt(tmp_path)["spend"]["billed_cu"] == "12.22"
    assert receipt(tmp_path)["spend"]["wall_seconds"] == 32.


def test_sampler_records_probabilities_from_exact_generation_scores(torch):
    scores = [torch.tensor([[0., -math.inf], [math.log(3), 0.]]),
              torch.tensor([[0., 0.], [0., math.log(3)]])]
    logprobs, entropies = pilot.sampled_logprobs_and_entropy(scores, torch.tensor([[0, 1], [1, 1]]))
    assert logprobs[0] == pytest.approx([0., math.log(.5)])
    assert logprobs[1] == pytest.approx([math.log(.25), math.log(.75)])
    assert entropies[0] == pytest.approx([0., math.log(2)])
    assert entropies[1] == pytest.approx([-.75 * math.log(.75) - .25 * math.log(.25)] * 2)


def test_merge_refuses_different_replay_even_with_matching_seed(tmp_path):
    run_dry(tmp_path)
    store = pilot.read_json(tmp_path / "per_item_counts.json")
    other = copy.deepcopy(store)
    del store["training"]["sdpo_lam1"]
    del other["training"]["stablereinforce_tam"]
    other["training"]["sdpo_lam1"][0]["rollout_digests"][0] = "different_sample"
    with pytest.raises(ValueError, match="identical frozen sampler rollouts"):
        pilot.merge_stores(store, other)


def test_peft_safetensors_export_matches_independent_gguf_reader(tmp_path, torch):
    safetensors = pytest.importorskip("safetensors.torch")
    gguf = pytest.importorskip("gguf")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    entries = {}
    for module in pilot.TARGETS:
        prefix = f"base_model.model.model.layers.0.self_attn.{module}.lora_"
        entries[prefix + "A.weight"] = torch.arange(16 * 3).reshape(16, 3).float()
        entries[prefix + "B.weight"] = -torch.arange(16 * 5).reshape(5, 16).float()
    safetensors.save_file(entries, adapter / "adapter_model.safetensors")
    out = tmp_path / "export.gguf"
    info = pilot.export_peft_gguf(adapter, out, layers=1)
    reader = gguf.GGUFReader(out)
    by_name = {tensor.name: tensor for tensor in reader.tensors}
    assert info["tensors"] == len(by_name) == 8
    for module, ggml in pilot.TARGETS.items():
        for suffix in "AB":
            expected = entries[f"base_model.model.model.layers.0.self_attn.{module}.lora_{suffix}.weight"]
            tensor = by_name[f"blk.0.{ggml}.weight.lora_{suffix.lower()}"]
            assert tuple(tensor.shape) == tuple(reversed(expected.shape))
            assert tensor.data.tolist() == expected.tolist()


def test_vllm_resumes_pending_batches_with_matched_seeds(tmp_path, monkeypatch):
    calls = []

    class LLM:
        def __init__(self, **options):
            assert options["max_num_seqs"] == 512
            assert options["enforce_eager"] is False
            assert options["enable_lora"] is True

        def get_tokenizer(self):
            return SimpleNamespace(
                apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
                encode=lambda prompt, **kwargs: list(prompt.encode()))

        def generate(self, prompts, params, *, lora_request, use_tqdm):
            assert not use_tqdm
            arm = lora_request[0] if lora_request else "base"
            calls.append((arm, tuple(p.seed for p in params)))
            for prompt in prompts:
                assert bytes(prompt["prompt_token_ids"]).decode().endswith(pilot.PROMPT_SUFFIX)
            return [SimpleNamespace(outputs=[
                SimpleNamespace(index=i, text=r"\boxed{1}" if i == 0 else r"\boxed{2}",
                                finish_reason="stop") for i in reversed(range(p.n))])
                for p in params]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(get_device_capability=lambda index: (8, 0))))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.lora.request",
                        SimpleNamespace(LoRARequest=lambda *args: args))
    items = [{"question": f"Prompt {i}", "answer": "1"} for i in range(5)]
    state = pilot.new_store({"revision": "pinned", "seed": 42, "tail_items": []},
                            [pilot.question_hash(item["question"]) for item in items])
    args = SimpleNamespace(model=pilot.MODEL, eval_batch_items=2, seed=42, max_new_tokens=64)
    checkpoint = tmp_path / "per_item_counts.json"

    def stop_after_first_batch():
        if calls:
            raise pilot.TimeLimit

    session = SimpleNamespace(store=state, check=stop_after_first_batch,
                              save=lambda: pilot.save_json(checkpoint, state))
    with pytest.raises(pilot.TimeLimit):
        pilot.eval_vllm(args, state["protocol"], ["base"], {}, items, session)
    assert calls == [("base", (42, 43))]
    state = session.store = pilot.read_json(checkpoint)
    assert len(state["counts"]["base"]) == 2
    session.check = lambda: None
    pilot.eval_vllm(args, state["protocol"], ["base", "sdpo_lam1"], {"sdpo_lam1": tmp_path},
                   items, session)
    assert calls == [("base", (42, 43)), ("base", (44, 45)), ("base", (46,)),
                     ("sdpo_lam1", (42, 43)), ("sdpo_lam1", (44, 45)), ("sdpo_lam1", (46,))]
    assert state["counts"]["base"] == state["counts"]["sdpo_lam1"]
