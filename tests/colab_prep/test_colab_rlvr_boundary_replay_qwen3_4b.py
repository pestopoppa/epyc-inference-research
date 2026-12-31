import importlib.util
import json
import math
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parent
SCRIPT = (HERE / "colab_rlvr_boundary_replay_qwen3_4b.py") if (HERE / "colab_rlvr_boundary_replay_qwen3_4b.py").exists() else (HERE.parents[1] / "scripts" / "colab_prep" / "colab_rlvr_boundary_replay_qwen3_4b.py")
spec = importlib.util.spec_from_file_location("rb", SCRIPT)
rb = importlib.util.module_from_spec(spec)
sys.modules["rb"] = rb
spec.loader.exec_module(rb)

REF = Path("/mnt/raid0/llm/tmp/s4_tilda_4b_stage/colab_tilda_4b_self_distill.py")


def test_pass_at_k_edges():
    assert rb.pass_at_k(64, 0, 64) == 0.0
    assert rb.pass_at_k(64, 64, 1) == 1.0
    assert rb.pass_at_k(64, 1, 64) == 1.0
    assert math.isclose(rb.pass_at_k(64, 1, 4), 4 / 64)


def test_pass_at_1_is_rate():
    for c in (0, 1, 17, 64):
        assert math.isclose(rb.pass_at_k(64, c, 1), c / 64)


def test_pass_monotonic_in_k():
    v = [rb.pass_at_k(64, 5, k) for k in rb.KS]
    assert v == sorted(v) and v[-1] > v[0]


def test_pass_exact_value():
    assert math.isclose(rb.pass_at_k(10, 3, 2), 1 - math.comb(7, 2) / math.comb(10, 2))


def test_histogram_bins():
    h = rb.solve_hist([0, 1, 4, 5, 16, 17, 32, 33, 63, 64])
    assert h == {"0": 1, "1-4": 2, "5-16": 2, "17-32": 2, "33-63": 2, "64": 1}


def test_inversion_detected():
    base = [2] * 10 + [8] * 10
    arm = [0] * 10 + [64] * 10  # sharpened on easy items, loses base-only items
    m = rb.compute_boundary_metrics(base, arm, n_boot=200)
    assert m["pass"]["4"]["diff"]["delta"] > 0 and m["pass"]["64"]["diff"]["delta"] < 0
    assert m["verdict"] == "INVERTED_AT_K64"
    assert m["boundary"]["base_only"] == 10 and m["boundary"]["net_delta"] == -10


def test_expansion_detected():
    base = [0] * 20 + [40] * 10
    arm = [3] * 20 + [40] * 10
    m = rb.compute_boundary_metrics(base, arm, n_boot=200)
    assert m["verdict"] == "EXPANDED_AT_K64"
    assert m["boundary"]["arm_only"] == 20 and m["boundary"]["both_solved"] == 10
    assert m["boundary"]["mcnemar"]["p_exact"] < 1e-4


def test_sharpened_only():
    base = [5] * 10 + [0] * 10
    arm = [30] * 10 + [0] * 10
    m = rb.compute_boundary_metrics(base, arm, n_boot=200)
    assert m["verdict"] == "SHARPENED_ONLY"
    assert m["boundary"]["neither_solved"] == 10


def test_bootstrap_deterministic_and_covers():
    a = np.linspace(0.2, 0.9, 50)
    b = a - 0.1
    r1 = rb.paired_bootstrap_ci(a, b, 500, 3)
    r2 = rb.paired_bootstrap_ci(a, b, 500, 3)
    assert r1 == r2
    assert r1["ci_lo"] - 1e-9 <= 0.1 <= r1["ci_hi"] + 1e-9 and math.isclose(r1["delta"], 0.1)


def test_mcnemar_symmetric_and_empty():
    assert rb.mcnemar_exact(0, 0)["p_exact"] == 1.0
    assert rb.mcnemar_exact(3, 3)["p_exact"] == 1.0
    assert math.isclose(rb.mcnemar_exact(0, 5)["p_exact"], 2 / 32)


def test_verifier_parity_with_tilda():
    spec2 = importlib.util.spec_from_file_location("tilda", REF)
    t = importlib.util.module_from_spec(spec2)
    sys.modules["tilda"] = t
    spec2.loader.exec_module(t)
    cases = [("<think>9</think> \\boxed{1,234.0}", "1234", False), ("#### 42", "42", False),
             ("<think>unfinished 5", "5", True), ("answer is 7 then 8", "8", False),
             ("\\boxed{\\text{$}12}", "12", False)]
    for txt, gold, tr in cases:
        assert rb.verify_answer(txt, gold, tr)[0] == t.verify_answer(txt, gold, tr)[0]
    assert rb.PROMPT_SUFFIX == t.PROMPT_SUFFIX
    items = t.offline_items()
    a = rb.build_disjoint_splits(items, 96, 32, 150)["heldout"]
    b = t.build_disjoint_splits(items, 96, 32, 150)["heldout"]
    assert a == b and len(a) == 150


def test_count_correct():
    items = [{"question": "q", "answer": "5"}]
    assert rb.count_correct(items, [[("\\boxed{5}", False), ("\\boxed{6}", False), ("5", True)]]) == [1]


def test_pooled_two_seeds():
    c = rb.synthetic_counts(30)
    rec = rb.build_receipt(c, [42, 137], n_boot=100)
    assert set(rec["pooled"]) == {"grpo", "sdpo"} and len(rec["per_seed"]) == 4
    assert rec["pooled"]["grpo"]["n_seeds"] == 2


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    out, tar = tmp_path / "o", tmp_path / "x.tar.gz"
    assert rb.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar)]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("[summary]"))
    s = json.loads(line[len("[summary] "):])
    assert s["sums_ok"] and s["torch_imported"] is False
    rec = json.loads((out / "eval_receipt.json").read_text())
    assert rec["verdicts"] and json.loads((out / "per_item_counts.json").read_text())["n"] == 64
    assert rb.verify_sums(out)
    with tarfile.open(tar) as tf:
        names = tf.getnames()
    assert {"eval_receipt.json", "per_item_counts.json", "SHA256SUMS"} <= set(names)
    assert not any(n.endswith(".pt") for n in names)


@pytest.fixture(scope="module")
def split_dry_run_outputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("split_replay")

    def run(label, seeds, *extra):
        out = root / label
        assert rb.main(["--dry-run", "--seeds", seeds, "--out-dir", str(out),
                        "--out-tar", str(root / f"{label}.tar.gz"), *extra]) == 0
        return out

    full = run("full", "42,137")
    first = run("first", "42")
    first_counts = first / "per_item_counts.json"
    merged = run("merged", "137", "--merge-counts", str(first_counts))
    return full, first, merged


def test_split_dry_run_counts_match_two_seed_run(split_dry_run_outputs):
    full, first, merged = split_dry_run_outputs
    counts_file = "per_item_counts.json"
    first_counts = json.loads((first / counts_file).read_text())["counts"]
    assert set(first_counts) == {"base", "grpo_s42", "sdpo_s42"}
    assert (merged / counts_file).read_bytes() == (full / counts_file).read_bytes()


def test_split_dry_run_receipt_matches_two_seed_run(split_dry_run_outputs):
    full, _, merged = split_dry_run_outputs
    receipt_file = "eval_receipt.json"
    receipt = json.loads((merged / receipt_file).read_text())
    assert {alg: metrics["seeds"] for alg, metrics in receipt["pooled"].items()} == {
        "grpo": [42, 137], "sdpo": [42, 137],
    }
    assert (merged / receipt_file).read_bytes() == (full / receipt_file).read_bytes()


def test_per_arm_dry_runs_match_two_seed_run(tmp_path):
    counts_file = "per_item_counts.json"
    receipt_file = "eval_receipt.json"

    def run(label, *extra):
        out = tmp_path / label
        assert rb.main(["--dry-run", "--out-dir", str(out), "--out-tar",
                        str(tmp_path / f"{label}.tar.gz"), *extra]) == 0
        return out

    full = run("full", "--seeds", "42,137")
    out = run("base", "--only-arms", "base")
    completed = {"base"}
    assert set(rb.load_merge_counts(out / counts_file)) == completed
    assert json.loads((out / receipt_file).read_text())["per_seed"] == {}

    for arm in ("grpo_s42", "sdpo_s42", "grpo_s137", "sdpo_s137"):
        selection = arm if arm == "grpo_s42" else f"base,{arm}"
        out = run(arm, "--only-arms", selection, "--merge-counts", str(out / counts_file))
        completed.add(arm)
        assert set(rb.load_merge_counts(out / counts_file)) == completed
        assert set(json.loads((out / receipt_file).read_text())["per_seed"]) == completed - {"base"}

    for filename in (counts_file, receipt_file):
        assert (out / filename).read_bytes() == (full / filename).read_bytes()


def test_dry_run_adapter_without_base(tmp_path):
    assert rb.main(["--dry-run", "--only-arms", "grpo_s42", "--out-dir", str(tmp_path),
                    "--out-tar", ""]) == 0
    receipt = json.loads((tmp_path / "eval_receipt.json").read_text())
    assert receipt["completed"] == ["grpo_s42"]
    assert receipt["per_seed"] == receipt["pooled"] == receipt["verdicts"] == {}


@pytest.mark.parametrize(("major", "with_adapter"), [(8, False), (9, True), (10, True)])
def test_vllm_checkpoints_before_next_arm(tmp_path, monkeypatch, major, with_adapter):
    contributions = {"base": [1]}
    adapter = tmp_path / "grpo_s42"
    adapter.mkdir()
    out = tmp_path / "out"
    archive = out / "checkpoint.tar.gz"
    options = {}

    def generate(prompts, params, lora_request):
        if lora_request is not None:
            raise SystemExit("interrupted during second arm")
        return [SimpleNamespace(outputs=[])]

    def llm(**kwargs):
        options.update(kwargs)
        return SimpleNamespace(generate=generate)

    stubs = {
        "torch": SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda index: (major, 0))),
        "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda model: None)),
        "vllm": SimpleNamespace(LLM=llm, SamplingParams=dict),
        "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *args: args),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(rb, "load_gsm8k_items", rb.offline_items)
    monkeypatch.setattr(rb, "chat_prompts", lambda tok, items: ["prompt"])
    monkeypatch.setattr(rb, "count_correct", lambda items, rolls, log: contributions["base"])
    args = ["--only-arms", "base,grpo_s42" if with_adapter else "base",
            "--adapters-dir", str(tmp_path), "--out-dir", str(out), "--out-tar", str(archive)]
    if with_adapter:
        with pytest.raises(SystemExit, match="interrupted during second arm"):
            rb.main(args)
    else:
        assert rb.main(args) == 0

    assert options["enforce_eager"] is (major >= 10)
    assert options["enable_lora"] is with_adapter
    assert options["max_num_seqs"] == 512
    assert rb.load_merge_counts(out / "per_item_counts.json") == contributions
    with tarfile.open(archive) as tf:
        assert json.load(tf.extractfile("per_item_counts.json"))["counts"] == contributions
        assert archive.name not in tf.getnames()


def test_replay_trains_only_requested_missing_arm(tmp_path, monkeypatch):
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"base": [1], "sdpo_s42": [2]}))
    monkeypatch.setattr(rb, "load_gsm8k_items", rb.offline_items)
    monkeypatch.setattr(rb, "ensure_vllm", lambda: True)

    def train(args, splits, seeds, work, deadline, ckpts, missing):
        assert seeds == [42]
        assert missing == {"grpo_s42"}
        ckpts["grpo_s42"] = tmp_path / "adapter"

    def replay(args, items, ckpts, deadline, counts, logs, checkpoint):
        assert ckpts == {"grpo_s42": tmp_path / "adapter"}
        counts["grpo_s42"] = [3]
        checkpoint()

    monkeypatch.setattr(rb, "retrain_adapters", train)
    monkeypatch.setattr(rb, "gen_vllm", replay)
    out = tmp_path / "out"
    assert rb.main(["--only-arms", "base,grpo_s42,sdpo_s42", "--merge-counts", str(prior),
                    "--out-dir", str(out), "--out-tar", "", "--n-boot", "10"]) == 0
    assert rb.load_merge_counts(out / "per_item_counts.json") == {
        "base": [1], "sdpo_s42": [2], "grpo_s42": [3],
    }
