import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

_P = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_stopharm_predictor_qwen.py"
_spec = importlib.util.spec_from_file_location("colab_stopharm_predictor_qwen", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m
_spec.loader.exec_module(m)


@pytest.fixture(scope="module")
def synth():
    recs, prompts = m.synth_records(60, 16, 1)
    return recs, prompts


def test_causal_invariance(synth):
    recs, _ = synth
    res = m.causal_leak_test(recs, n_check=3)
    assert res["pass"] and res["max_abs_change"] == 0.0 and res["checks"] > 0


def test_features_shape(synth):
    r = synth[0][0]
    assert r["feats"].shape == (len(r["ckpts"]), 16 + m.N_SCALARS)


def test_loss_balanced_and_trajectory():
    z1 = torch.zeros(10, requires_grad=True)
    z2 = torch.zeros(2, requires_grad=True)
    y1 = torch.zeros(10)
    y2 = torch.tensor([1.0, 0.0])
    loss, bce, traj = m.stopharm_loss([z1, z2], [y1, y2])
    # request-balanced: mean of per-request BCE (each ln2), not pooled
    assert abs(float(bce) - np.log(2)) < 1e-6
    # harmful logit 0 => softmin 0 => softplus(0)=ln2
    assert abs(float(traj) - np.log(2)) < 1e-6
    loss.backward()
    assert z2.grad[0] < 0  # pushes harmful logit up
    l0, _, t0 = m.stopharm_loss([z1], [y1])
    assert float(t0) == 0.0


def test_resume_smoke_parity(synth, tmp_path):
    recs, _ = synth
    f = np.concatenate([r["feats"] for r in recs])
    res = m.resume_smoke(recs, f.mean(0), f.std(0) + 1e-6, 0, tmp_path)
    assert res["pass"] and res["max_abs_diff"] == 0.0 and res["final_step"] == 30
    assert not list(tmp_path.glob("*.tmp"))


def test_clopper_pearson_known():
    assert abs(m.clopper_pearson_upper(0, 59, 0.05) - (1 - 0.05 ** (1 / 59))) < 1e-6
    assert m.clopper_pearson_upper(3, 10, 0.05) > m.clopper_pearson_upper(2, 10, 0.05)
    assert m.clopper_pearson_upper(10, 10) == 1.0


def test_certification_envelope_monotone(synth):
    recs, _ = synth
    rng = np.random.RandomState(0)
    scores = [rng.rand(len(r["ckpts"])) for r in recs]
    cert = m.certify(recs, scores)
    ks = [r["k_env"] for r in cert["table"]]
    ucb = [r["ucb"] for r in cert["table"]]
    assert ks == sorted(ks) and ucb == sorted(ucb)
    for a, c in cert["alphas"].items():
        if c["certified"]:
            assert c["calib_ucb"] <= float(a)


def test_disjoint_splits():
    s = m.split_requests(list(range(100)), 3)
    m.assert_disjoint(s)
    assert sum(len(v) for v in s.values()) == 100
    with pytest.raises(AssertionError):
        m.assert_disjoint({"a": [1, 2], "b": [2, 3]})
    with pytest.raises(AssertionError):
        m.assert_prompt_disjoint({"a": [1], "b": [2]}, {1: "same", 2: "same"})


def test_export_sha_and_tar(synth, tmp_path):
    model = m.StopHarmProbe(22)
    out = tmp_path / "o"
    tar = tmp_path / "x.tar.gz"
    m.export_artifacts(out, model, np.zeros(22, np.float32), np.ones(22, np.float32),
                       {"a": 1}, {"b": 2}, tar)
    assert m.verify_sums(out)
    with tarfile.open(tar, "r:gz") as tf:
        names = tf.getnames()
    assert "SHA256SUMS" in names and "receipt.json" in names


def test_dry_run_cli(tmp_path):
    out, tar, ck = tmp_path / "out", tmp_path / "a.tar.gz", tmp_path / "ck"
    rc = m.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar),
                 "--checkpoint-dir", str(ck), "--steps", "60", "--n-problems", "300"])
    assert rc == 0
    rec = json.loads((out / "receipt.json").read_text())
    assert rec["resume_smoke_20_10"]["pass"]
    assert rec["verdict"] in {"GO", "HOLD", "DROP"}
    assert rec["probe_params"] < 2_000_000
    assert (out / "stopharm_threshold_manifest.json").exists()
    assert m.verify_sums(out) and tar.exists()
    assert (ck / "train_state.pt").exists()


# ------------------------------------------------------------------ multi-model support
def test_cli_new_flags_defaults_and_overrides():
    a = m.build_parser().parse_args(["--out-dir", "x"])
    assert (a.model_id, a.task_id, a.gen_backend) == (
        "Qwen/Qwen3-4B-Thinking-2507", "COLAB-STOPHARM-PREDICTOR-QWEN-1", "auto")
    a = m.build_parser().parse_args(["--out-dir", "x", "--model-id", "Qwen/Qwen3.8-27B",
                                     "--task-id", "T", "--gen-backend", "pytorch", "--skip-vision"])
    assert (a.model_id, a.task_id, a.gen_backend, a.skip_vision) == ("Qwen/Qwen3.8-27B", "T", "pytorch", True)
    with pytest.raises(SystemExit):
        m.build_parser().parse_args(["--out-dir", "x", "--gen-backend", "bogus"])


def test_model_id_task_id_in_receipt_and_schema(tmp_path):
    out = tmp_path / "o"
    rc = m.main(["--dry-run", "--out-dir", str(out), "--steps", "40", "--n-problems", "300",
                 "--model-id", "Qwen/Qwen3.8-27B", "--task-id", "TASK-X"])
    assert rc == 0
    rec = json.loads((out / "receipt.json").read_text())
    man = json.loads((out / "stopharm_threshold_manifest.json").read_text())
    assert rec["task"] == "TASK-X" and rec["model_id"] == "Qwen/Qwen3.8-27B"
    assert man["model_id"] == "Qwen/Qwen3.8-27B"
    assert set(man["tensor_schema"]) == {"feat_mean", "feat_std", *(f"net.{i}.{k}" for i in (0, 2, 4)
                                                                    for k in ("weight", "bias"))}


def test_tensor_schema_and_safetensors_keys(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    model = m.StopHarmProbe(22)
    m.export_artifacts(tmp_path, model, np.zeros(22, np.float32), np.ones(22, np.float32), {}, {}, None)
    man = json.loads((tmp_path / "stopharm_threshold_manifest.json").read_text())
    sd = st.load_file(str(tmp_path / "stopharm_predictor.safetensors"))
    assert all(v.dtype == torch.float32 for v in sd.values())
    assert man["tensor_schema"]["net.0.weight"] == {"shape": [128, 22], "dtype": "float32"}
    assert man["tensor_schema"]["net.4.bias"]["shape"] == [1]
    assert {k: list(v.shape) for k, v in sd.items()} == {k: v["shape"] for k, v in man["tensor_schema"].items()}


def test_text_config_multimodal():
    class Text:
        num_hidden_layers, hidden_size = 64, 5120

    class VLM:  # no top-level num_hidden_layers
        def get_text_config(self):
            return Text()

    assert m.text_config(VLM()).num_hidden_layers == 64
    assert m.default_layer(VLM()) == 42
    plain = Text()
    assert m.text_config(plain) is plain


class _Blk(torch.nn.Module):
    def __init__(self, d, tup):
        super().__init__()
        self.l, self.tup = torch.nn.Linear(d, d), tup

    def forward(self, x):
        y = torch.tanh(self.l(x)) + x
        return (y, None) if self.tup else y


class _Toy(torch.nn.Module):
    def __init__(self, n=6, d=8, tup=False):
        super().__init__()
        self.emb = torch.nn.Embedding(20, d)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Blk(d, tup) for _ in range(n)])
        self.visual = torch.nn.Module()
        self.visual.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(n)])
        self.head = torch.nn.Linear(d, 20)

    def forward(self, ids, output_hidden_states=False):
        x = self.emb(ids)
        hs = [x]
        for b in self.model.layers:
            x = b(x)
            x = x[0] if isinstance(x, tuple) else x
            hs.append(x)
        out = type("O", (), {})()
        out.logits = self.head(x)
        out.hidden_states = tuple(hs) if output_hidden_states else None
        return out


@pytest.mark.parametrize("tup", [False, True])
def test_single_layer_hook_matches_hidden_states(tup):
    torch.manual_seed(0)
    model = _Toy(tup=tup).eval()
    layers = m.find_decoder_layers(model, 6)
    assert layers is model.model.layers  # vision tower with same length is skipped
    ids = torch.randint(0, 20, (1, 11))
    full = model(ids, output_hidden_states=True)
    for layer in (1, 3, 5):
        h, out = m.forward_layer_hidden(model, layers, layer, ids)
        assert torch.equal(h, full.hidden_states[layer][0])
        assert torch.equal(out.logits, full.logits)
    with pytest.raises(ValueError):
        m.forward_layer_hidden(model, layers, 0, ids)


def test_move_except_keeps_ple_on_cpu(monkeypatch):
    calls = []

    class Rec(torch.nn.Module):
        def to(self, dev, *a, **k):
            calls.append(("module", dev))
            return self

    root = torch.nn.Module()
    root.body = Rec()
    root.embed = torch.nn.Module()
    root.embed.ngram_embedding = Rec()
    root.embed.norm = Rec()
    moved = []

    class P:  # parameter stand-in
        def __init__(self):
            self.data = self

        def to(self, dev):
            moved.append(dev)
            return self

    monkeypatch.setattr(torch.nn.Module, "parameters", lambda self, recurse=True: [])
    m.move_except(root, {"embed.ngram_embedding"})
    kinds = [c for c in calls]
    assert len(kinds) == 2 and all(d == "cuda:0" for _, d in kinds)  # body + norm; PLE untouched
    assert m.ple_skip_set(root) == set()  # tiny module is below the 8 GB threshold


def test_ple_skip_set_threshold():
    root = torch.nn.Module()
    root.a = torch.nn.Module()
    root.a.ngram_embedding = torch.nn.Embedding(10, 4)
    assert m.ple_skip_set(root) == set()
    assert m.ple_skip_set(root, min_bytes=10) == {"a.ngram_embedding"}


class _Tok:
    unk_token_id = 0

    def __init__(self, rejects_thinking=False, tid=-1):
        self.rej, self.tid = rejects_thinking, tid

    def apply_chat_template(self, msg, **kw):
        if self.rej and "enable_thinking" in kw:
            raise TypeError("unexpected kw")
        return {"input_ids": [1, 2, 3]}

    def convert_tokens_to_ids(self, t):
        return self.tid

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [7, 8]}


def test_chat_ids_and_think_end_fallbacks():
    assert m.chat_ids(_Tok(), "q") == [1, 2, 3]
    assert m.chat_ids(_Tok(rejects_thinking=True), "q") == [1, 2, 3]
    assert m.think_end_seq(_Tok(tid=-1)) == [7, 8]
    assert m.think_end_seq(_Tok(tid=151668)) == [151668]
    assert m.find_subseq([5, 7, 8, 9], [7, 8]) == 1 and m.find_subseq([5], [7, 8]) == -1


def test_choose_backend_explicit_and_qwen4():
    a = m.build_parser().parse_args(["--out-dir", "x", "--gen-backend", "vllm"])
    assert m.choose_backend(a, "Qwen/Qwen4-35B-A3B") == "vllm"
    a = m.build_parser().parse_args(["--out-dir", "x", "--gen-backend", "pytorch"])
    assert m.choose_backend(a, "Qwen/Qwen3-4B-Thinking-2507") == "pytorch"
    a = m.build_parser().parse_args(["--out-dir", "x"])
    assert m.choose_backend(a, "Qwen/Qwen4-35B-A3B") == "pytorch"


# ----------------------------------------------------------------------------- hard_math
def test_last_boxed_balanced_and_unclosed():
    assert m.last_boxed(r"so \boxed{1} then \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert m.last_boxed(r"\boxed{2\sqrt{3}}") == r"2\sqrt{3}"
    assert m.last_boxed(r"Final Answer: \boxed{\frac{1}{2") == r"\frac{1}{2"
    assert m.last_boxed("no box") is None


def test_math_equal_positive_negative():
    assert m.math_equal("0.5", r"\frac{1}{2}")
    assert m.math_equal(r"\dfrac{1}{2}", "1/2")
    assert m.math_equal(r"\left( 2\sqrt{3} \right)", r"(2\sqrt{3})")
    assert m.math_equal(r"10\text{ cm}", "10cm")
    assert m.math_equal("3.", "3")
    assert not m.math_equal(r"\frac{1}{3}", "0.5")
    assert not m.math_equal(r"2\sqrt{3}", r"3\sqrt{2}")
    assert not m.math_equal(None, "1") and not m.math_equal("", "")


def test_extract_math_answer_fallbacks():
    assert m.extract_math_answer(r"Final Answer: \boxed{7}") == "7"
    assert m.extract_math_answer("Final Answer: x=5\nblah") == "x=5"
    assert m.extract_math_answer("we get 3 then 12") == "12"
    assert m.grade("hard_math", r" \boxed{\tfrac12}", r"\frac{1}{2}")
    assert m.grade("gsm8k", r"\boxed{1,200}", "1200")


def _fake_loader(n_per=12):
    def load(name, cfg=None, split=None):
        assert split == "train"
        if name != "EleutherAI/hendrycks_math":
            raise OSError("offline")
        rows = []
        for i in range(n_per):
            lvl = "Level 5" if i % 2 else "Level 2"
            rows.append({"problem": f"{cfg} problem {i % 9}", "level": lvl, "solution": rf"so \boxed{{{i}}}"})
        return rows
    return load


def test_load_hard_math_deterministic_dedup_and_levels():
    a, ia = m.load_hard_math(20, 3, load_fn=_fake_loader())
    b, _ = m.load_hard_math(20, 3, load_fn=_fake_loader())
    assert a == b and len(a) == 20 and ia["name"] == "EleutherAI/hendrycks_math"
    assert len({m.prompt_hash(q) for _, q, _ in a}) == len(a)
    assert set(ia["levels"]) == {5}


def test_load_hard_math_fallback_chain_and_failure():
    def load(name, cfg=None, split=None):
        if name == "DigitalLearningGmbH/MATH-lighteval":
            return [{"problem": f"p{i}", "level": "Level 4", "solution": rf"\boxed{{{i}}}"} for i in range(5)]
        raise ConnectionError("no net")
    probs, info = m.load_hard_math(5, 0, load_fn=load)
    assert info["name"] == "DigitalLearningGmbH/MATH-lighteval" and "EleutherAI/hendrycks_math" in info["errors"]
    assert len(probs) == 5
    with pytest.raises(RuntimeError):
        m.load_hard_math(5, 0, load_fn=lambda *a, **k: (_ for _ in ()).throw(OSError("x")))


def test_dataset_flag_default_and_prompt():
    assert m.build_parser().parse_args(["--out-dir", "x"]).dataset == "gsm8k"
    assert m.build_parser().parse_args(["--out-dir", "x", "--dataset", "hard_math"]).dataset == "hard_math"
    assert "boxed" in m.HARD_MATH_INSTR and m.CLOSE_SUFFIX.endswith("Final Answer:")


def test_run_manifest_dataset_and_feat_dim(tmp_path):
    args = m.build_parser().parse_args(["--dry-run", "--out-dir", str(tmp_path), "--n-problems", "120",
                                        "--steps", "20", "--dataset", "hard_math"])
    rec = m.run(args)
    man = json.loads((tmp_path / "stopharm_threshold_manifest.json").read_text())
    assert man["feat_dim"] == 32 and man["input_dim"] == 32 + m.N_SCALARS
    assert man["dataset"]["dataset"] == "hard_math" and rec["dataset"]["mean_ckpts_per_problem"] > 0
    h = man["dataset"]["split_hashes"]
    assert set(h) == {"train", "calib", "test"} and len(set(h.values())) == 3
