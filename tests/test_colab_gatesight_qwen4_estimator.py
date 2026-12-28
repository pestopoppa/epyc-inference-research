"""CPU checks for the estimator's math, artifact contract and replay boundaries."""

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
if _SCRIPTS_DIR.is_dir() and str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_gatesight_qwen4_estimator as est  # noqa: E402


class WordTokenizer:
    """Whitespace round-trip for leakage and bounded-document tests."""

    def __init__(self):
        self.words = {}
        self.ids = {}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        tokens = []
        for word in text.split():
            if word not in self.ids:
                number = len(self.ids)
                self.words[number] = word
                self.ids[word] = number
            tokens.append(self.ids[word])
        return tokens

    def decode(self, tokens):
        return " ".join(self.words[token] for token in tokens)


def test_dry_run_imports_without_optional_dependencies():
    script = Path(est.__file__)
    snippet = """
import importlib.abc
import runpy
import sys

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'scipy', 'datasets'}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockOptional())
path = sys.argv.pop(1)
runpy.run_path(path, run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", snippet, str(script), "--dry-run"],
        check=True,
        text=True,
        capture_output=True,
    )
    plan = json.loads(result.stdout)
    assert plan["dry_run"] is True
    assert plan["n_docs"] == 500
    assert plan["max_rollout_docs"] == 0
    assert plan["epochs"] == 16
    assert plan["max_runtime_sec"] == 1950
    assert plan["tokens_per_doc"] == 1024
    assert plan["arms"] == ["full", *est.ARMS]
    assert plan["indexer_budget"] == 2048
    assert plan["archive"] == "/content/gatesight_qwen4_out.tar.gz"
    assert plan["full_layers"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert plan["gguf_to_hf_head_perm"] == [x for i in range(16) for x in (i, i + 16)]
    assert plan["hf_head_order"] is True


def test_fixture_hash_and_kind_counts(tmp_path):
    if not est.DEFAULT_FIXTURE.exists():
        pytest.skip("fixture sidecar is absent")
    items = est.load_fixture(est.DEFAULT_FIXTURE)
    assert len(items) == 60
    assert {
        kind: sum(item["kind"] == kind for item in items) for kind in est.KINDS
    } == dict.fromkeys(est.KINDS, 20)
    altered = tmp_path / "fixture.json"
    altered.write_bytes(est.DEFAULT_FIXTURE.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="SHA256"):
        est.load_fixture(altered)


def test_windows_check_crosses_prefix_future_boundary():
    tokenizer = WordTokenizer()
    prefix = "Start of note today with other detail aside zero one two three four five"
    future = "six seven eight nine ten eleven twelve"
    blocked = est.word_windows(
        "ZERO one, two three four five six seven eight nine ten eleven"
    )
    assert not est.word_windows(prefix) & blocked
    assert not est.word_windows(future) & blocked
    doc = est.Document(
        "subset",
        "source",
        est.tokenize(tokenizer, prefix),
        est.tokenize(tokenizer, future),
    )
    assert est.overlaps_fixture(tokenizer, doc, blocked)


def test_dataset_outages_fill_all_four_subsets(monkeypatch):
    attempted = []

    def unavailable(*args, **kwargs):
        attempted.append((args, kwargs))
        raise OSError("offline")

    monkeypatch.setitem(
        sys.modules, "datasets", SimpleNamespace(load_dataset=unavailable)
    )
    tokenizer = WordTokenizer()
    fixture = [
        {
            "prefix": "An unrelated prefix containing more than twelve words to establish a test here."
        }
    ]
    docs = est.collect_docs(tokenizer, fixture, 240, lambda _message: None)
    assert len(attempted) == 5
    assert len(docs) == len({tuple(doc.prefix) for doc in docs}) == 240
    assert all(
        sum(doc.subset == subset for doc in docs) == 60 for subset in est.SUBSETS
    )
    assert all(doc.source == "authored_fallback" for doc in docs)
    assert all(
        768 <= len(doc.prefix) <= 1024 and 16 <= len(doc.future) <= 128 for doc in docs
    )
    blocked = est.fixture_windows(fixture)
    assert all(
        not est.word_windows(tokenizer.decode(doc.prefix + doc.future)) & blocked
        for doc in docs
    )


def test_wikitext_packing_is_nonoverlapping():
    tokenizer = WordTokenizer()
    words = [f"word{i}" for i in range(2304)]
    paragraphs = [
        {"text": " ".join(words[start : start + 144])}
        for start in range(0, len(words), 144)
    ]
    rows = est.dataset_rows(lambda *args, **kwargs: paragraphs, "wikitext_prose")
    docs = list(est.packed_docs(tokenizer, "wikitext_prose", rows, set()))
    assert [(len(doc.prefix), len(doc.future)) for doc in docs] == [(1024, 128)] * 2
    assert [
        word
        for doc in docs
        for word in tokenizer.decode(doc.prefix + doc.future).split()
    ] == words


@pytest.mark.parametrize("subset", ["squad_qa", "gsm8k_math", "heldout_technical"])
def test_structured_packing_keeps_final_target_in_future(subset):
    tokenizer = WordTokenizer()
    examples = []
    for idx in range(5):
        body = f"algorithm passage{idx} " + " ".join([f"detail{idx}"] * 224)
        answer = " ".join([f"answer{idx}"] * 24)
        examples.append(
            {
                "context": body,
                "question": body if subset == "gsm8k_math" else f"query{idx}",
                "answers": {"text": [answer]},
                "answer": answer,
            }
        )
    rows = est.dataset_rows(lambda *args, **kwargs: examples, subset)
    [doc] = est.packed_docs(tokenizer, subset, rows, set())
    prefix, future = (
        tokenizer.decode(doc.prefix).split(),
        tokenizer.decode(doc.future).split(),
    )
    assert len(prefix) == 1024
    assert 16 <= len(future) <= 128
    assert "passage1" in prefix and "passage4" in prefix
    assert "answer3" in prefix and "answer4" in future and "answer4" not in prefix
    assert ("query4" in future) == (subset != "gsm8k_math")


def test_features_and_labels():
    feats = np.zeros((30, 2, 32, 3), dtype=np.float16)
    feats[..., 0] = 2
    feats[..., 1] = -np.arange(30)[:, None, None]
    feats[..., 2] = -3
    x0 = est.feature_matrix(feats, 0)
    x1 = est.feature_matrix(feats, 1)
    x9 = est.feature_matrix(feats, 9)
    assert x0.shape == (2, 288)
    assert x1.shape == x9.shape == (2, 576)
    np.testing.assert_array_equal(x0[0, 1::96], [0, -1, -2])
    np.testing.assert_array_equal(x9[0, 1::96], [-24, -25, -26, -27, -28, -29])
    assert (x1[:, 0::3] == 1).all() and (x1[:, 2::3] == 0).all()
    raw = np.array([[[0, 2, 1], [0, 0, 0]], [[2, 1, 0], [1, 2, 4]]], dtype=np.float32)
    expected = [[[0, 1, 0.5], [0, 0, 0]], [[1, 0.5, 0], [0.25, 0.5, 1]]]
    np.testing.assert_array_equal(est.normalize_labels(raw), expected)


def test_kernel_arguments_preserve_hf_order():
    assert est.kernel_arguments(("q", "k", "v", "g", "beta"), {}) == ("v", "g", "beta")
    assert est.kernel_arguments(("q", "k", "v"), {"g": "g", "beta": "beta"}) == (
        "v",
        "g",
        "beta",
    )
    assert est.kernel_arguments((), {"value": "v", "g": "g", "beta": "beta"}) == (
        "v",
        "g",
        "beta",
    )


def test_gates_keep_and_scoring():
    mean = np.tile(np.r_[np.full(8, 0.25), np.full(8, 0.75)], (10, 1))
    table = est.gate_table(mean * 17, 17, 2)
    assert table["scores"]["mean"] == mean.tolist()
    assert table["kv_gate_means"] == [[0.25, 0.75]] * 10
    assert table["layer_weights"] == [0.5] * 10
    assert (table["tokens"], table["documents"]) == (17, 2)
    scores = np.zeros((10, 40, 2))
    scores[:, :, 1] = 1
    arms = est.score_arms(scores, table, scores, scores[:, :, 0], 5)
    assert (
        tuple(arms)
        == (
            "gatesight_gate",
            "gatesight_flat",
            "gatesight_max",
            "gatesight_block4_gate",
            "gatesight_block4_max",
            "knorm",
            "ea_deployed",
            "random",
        )
        == est.ARMS
    )
    np.testing.assert_array_equal(arms["gatesight_gate"], 0.75)
    np.testing.assert_array_equal(arms["gatesight_max"], 1)
    np.testing.assert_array_equal(arms["gatesight_block4_gate"], 0.75)
    np.testing.assert_array_equal(arms["gatesight_block4_max"], 1)
    np.testing.assert_array_equal(arms["gatesight_flat"], 0.5)
    np.testing.assert_array_equal(
        arms["random"], np.random.default_rng(20261233).random(40)
    )
    keep = est.keep_positions(np.arange(40, dtype=float), 0.5)
    np.testing.assert_array_equal(keep, np.r_[0:8, 28:40])
    np.testing.assert_array_equal(
        est.keep_positions(np.zeros(40), 0.8), np.r_[0:24, 32:40]
    )
    np.testing.assert_array_equal(est.keep_positions(np.zeros(10), 0.5), np.arange(10))


@pytest.mark.parametrize(
    ("agg", "expected"), [("mean", [1.5, 5.5, 8.5]), ("max", [3, 7, 9])]
)
def test_block_pool_scores(agg, expected):
    scores = np.arange(10)
    pooled = est.block_pool_scores(scores, agg=agg)
    np.testing.assert_array_equal(pooled, np.repeat(expected, [4, 4, 2]))
    np.testing.assert_array_equal(est.block_pool_scores(pooled, agg=agg), pooled)


@pytest.mark.parametrize("keep", est.KEEPS)
def test_block_retention_never_splits_blocks(keep):
    n = 55
    scores = est.block_pool_scores(np.arange(n))
    positions = est.keep_positions(scores, keep, block_size=4)
    retained = np.isin(np.arange(n), positions)
    assert retained[:8].all() and retained[-8:].all()
    assert 0 <= round(keep * n) - len(positions) < 4
    assert all(
        (block == block[0]).all() for block in np.split(retained, np.arange(4, n, 4))
    )


def test_best_gatesight_can_pass_when_gate_fails():
    summaries = {
        f"{arm}@{keep:.1f}": {"strict_correct": 56}
        for arm in est.GATESIGHT_ARMS
        for keep in est.KEEPS
    }
    summaries["full"] = {"strict_correct": 59}
    summaries["gatesight_max@0.8"]["strict_correct"] = 60
    assert est.gatesight_verdicts(summaries)["verdict"] == "DROP"
    for keep in est.KEEPS:
        summaries[f"gatesight_block4_max@{keep:.1f}"]["strict_correct"] = 57
    assert est.gatesight_verdicts(summaries) == {
        "verdict": "GO",
        "verdict_gatesight_gate": "DROP",
        "verdict_best_gatesight": "GO",
        "best_gatesight_arm": "gatesight_block4_max",
    }


def test_dual_scoring_and_verdict():
    assert est.niah_score("  123  ", "123")["strict"]
    assert est.niah_score("Result: ＡB\u200b C.", "ab c")["lenient"]
    assert not est.niah_score("key_12 and 123", "12")["lenient"]
    assert not est.niah_score("12", "\u200b")["decidable"]
    assert est.niah_score("answer (red)", ["blue", "red"])["lenient"]
    assert est.verdict(60, 57, 57) == "GO"
    assert est.verdict(60, 60, 56) == "DROP"
    assert est.verdict(56, 53, 54) == "DROP"
    assert est.verdict(56, 52, 56) == "DROP"


def test_validation_rank_metrics():
    truth = np.arange(40, dtype=np.float32)
    metrics = est.head_validation(truth, truth)
    assert metrics["rho"] == pytest.approx(1.0)
    for frac in ("0.10", "0.20"):
        assert metrics[f"overlap@{frac}"] == metrics[f"cov@{frac}"] == 1
    assert est.head_validation(truth, np.zeros(40))["rho"] is None


def test_scorer_npz_and_atomic_package(tmp_path):
    arrays = {}
    for fi in range(10):
        width = 288 if fi == 0 else 576
        for kv in range(2):
            shapes = {
                "mu": (width,),
                "sd": (width,),
                "W1": (64, width),
                "b1": (64,),
                "W2": (1, 64),
                "b2": (1,),
            }
            for key, shape in shapes.items():
                arrays[f"free3__full__L{fi}__kv{kv}__{key}"] = np.ones(
                    shape, dtype=np.float32
                )
    npz = tmp_path / est.NPZ_NAME
    est.save_scorers(npz, arrays, est.model_metadata())
    with np.load(npz, allow_pickle=False) as store:
        assert len(store.files) == 121
        assert json.loads(store["meta_json"].item())["hf_head_order"] is True
        for key, value in arrays.items():
            np.testing.assert_array_equal(store[key], value)
    result, gates, sums = (
        tmp_path / name
        for name in (f"{est.EXPERIMENT}.json", est.GATE_NAME, "SHA256SUMS")
    )
    result.write_text("{}\n")
    gates.write_text("{}\n")
    files = [result, npz, gates]
    sums.write_text(
        "".join(f"{est.sha256_file(path)}  {path.name}\n" for path in files)
    )
    archive = tmp_path / "run.tar.gz"
    est.pack_atomic(archive, [*files, sums])
    with tarfile.open(archive, "r:gz") as packed:
        assert packed.getnames() == [path.name for path in [*files, sums]]
        for path in [*files, sums]:
            assert packed.extractfile(path.name).read() == path.read_bytes()
    before = archive.read_bytes()
    with pytest.raises(RuntimeError, match="regular file"):
        est.pack_atomic(archive, [result, tmp_path / "missing"])
    assert archive.read_bytes() == before
    assert not list(tmp_path.glob(".run.tar.gz.*"))


def test_joint_loo_matches_direct_masking():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(7)
    values = torch.randn(2, 9, 4, generator=rng)
    weights = torch.randn(7, 24, generator=rng)
    logits = torch.randn(2, 3, 4, 9, generator=rng)
    logits[0, 1, 2, 3] = 40  # softmax rounds to one here in FP32
    logits[1, 2, 2, 1] = 9
    for row in range(4):
        logits[:, :, row, 6 + row :] = -torch.inf
    metric = est.output_metrics(weights, n_kv=2, groups=3, head_dim=4)
    assert metric.shape == (2, 3, 3, 4, 4)
    observed, probabilities, output = est.loo_joint(logits, values, metric, 5)
    assert (probabilities.sum(-1) - 1).abs().max() < 1e-4
    expected = torch.empty_like(observed)
    for kv in range(2):
        for row in range(4):
            for col in range(5):
                masked = logits[kv, :, row].clone()
                masked[:, col] = -torch.inf
                without = masked.softmax(-1) @ values[kv]
                projected = (
                    weights[:, kv * 12 : (kv + 1) * 12]
                    @ (output[kv, :, row] - without).flatten()
                )
                expected[kv, row, col] = projected.norm()
    torch.testing.assert_close(observed, expected, rtol=2e-4, atol=2e-5)


def test_cache_restore_and_indexer_mask():
    torch = pytest.importorskip("torch")
    original_keys = torch.arange(5)
    layer = SimpleNamespace(
        keys=original_keys,
        values=original_keys + 1,
        compressed_states={"indexer": torch.arange(4)},
        compression_tails={"indexer": torch.ones(3)},
        conv_states={0: torch.ones(1), 2: torch.ones(2)},
        recurrent_states={0: torch.zeros(3)},
        cumulative_length_linear=torch.tensor(5),
        has_previous_state={0: True, 2: True},
    )
    snapshot = est.PrefixSnapshot(SimpleNamespace(layers=[layer]))
    for _ in range(2):
        layer.keys = torch.cat((layer.keys, torch.tensor([5])))
        layer.compressed_states["indexer"].zero_()
        layer.compression_tails["indexer"].zero_()
        layer.recurrent_states[0].add_(1)
        layer.conv_states[2].zero_()
        layer.cumulative_length_linear.add_(1)
        snapshot.restore()
        assert layer.keys is original_keys
        assert layer.compressed_states["indexer"].tolist() == [0, 1, 2, 3]
        assert layer.compression_tails["indexer"].tolist() == [1, 1, 1]
        assert layer.recurrent_states[0].tolist() == [0, 0, 0]
        assert layer.conv_states[2].tolist() == [1, 1]
        assert layer.cumulative_length_linear.item() == 5

    pipeline = object.__new__(est.QwenPipeline)
    pipeline.torch = torch
    pipeline.allowed_prefix = torch.tensor([True, False, True, False])
    pipeline.indexer_hits, pipeline.mask_hits = set(), set()
    pipeline.attention_index = 3

    def fake_indexer(hidden_states, position_embeddings, attention_mask, cache=None):
        assert attention_mask.tolist() == [[0, 1, 1, 2, 2, 3, 4]]
        return torch.tensor([[[0, 2, 4, -1], [0, 2, 4, 5]]])

    indexer = pipeline.wrap_indexer(fake_indexer, 3)
    selection = indexer(None, None, torch.arange(7)[None, :])
    assert selection.tolist() == [[[0, 2, 4, -1], [0, 2, 4, 5]]]
    assert pipeline.indexer_hits == {3}
    pipeline.native_mask = lambda *_args: torch.ones(1, 1, 2, 6, dtype=torch.bool)
    mask = pipeline.mask_attention(None, selection, torch.zeros(1, 16, 2, 256), 6)
    assert pipeline.mask_hits == {3}
    assert torch.isneginf(mask[..., [1, 3]]).all()
    assert (mask[..., [0, 2, 4, 5]] == 0).all()


def test_teacher_kl_top20_and_full_vocab():
    torch = pytest.importorskip("torch")
    full = torch.arange(25, dtype=torch.float32).repeat(2, 1) / 8
    arm = full.clone()
    arm[:, 0] += 5  # outside reference top 20
    assert est.teacher_kl(full, full) == {"top20_kl": 0.0, "full_vocab_kl": 0.0}
    result = est.teacher_kl(full, arm)
    assert result["top20_kl"] == 0.0
    assert result["full_vocab_kl"] > 0.0


def test_architecture_fails_closed_for_wrong_kv_count():
    layers = []
    for li in range(40):
        if li in est.LINEAR_LAYERS:
            layer = SimpleNamespace(
                layer_type="linear_attention",
                linear_attn=SimpleNamespace(
                    layer_idx=li,
                    num_k_heads=16,
                    num_v_heads=32,
                    head_k_dim=128,
                    head_v_dim=128,
                ),
            )
        else:
            layer = SimpleNamespace(
                layer_type="indexed_attention",
                self_attn=SimpleNamespace(
                    layer_idx=li,
                    config=SimpleNamespace(
                        num_attention_heads=16, num_key_value_heads=2, hidden_size=2048
                    ),
                    num_key_value_groups=8,
                    head_dim=256,
                    indexer=SimpleNamespace(token_budget=2048),
                    q_proj=SimpleNamespace(out_features=8192),
                    k_proj=SimpleNamespace(out_features=512),
                    v_proj=SimpleNamespace(out_features=512),
                    o_proj=SimpleNamespace(in_features=4096, out_features=2048),
                ),
            )
        layers.append(layer)
    est.architecture(layers)
    layers[39].self_attn.config.num_key_value_heads = 4
    with pytest.raises(RuntimeError, match="QSA architecture at layer 39"):
        est.architecture(layers)


@pytest.mark.parametrize(("width", "rotary_dim"), [(4, None), (256, 64)])
def test_expected_attention_v14(width, rotary_dim):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    key = rng.normal(size=(2, 14, width)).astype(np.float32)
    value = rng.normal(size=key.shape).astype(np.float32)
    theta = 100.0
    sink = 8
    rotary_width = width if rotary_dim is None else rotary_dim
    half = rotary_width // 2
    frequency = theta ** (-np.arange(half, dtype=np.float64) / half)
    alpha = np.arange(14, dtype=np.float64)[:, None] * frequency
    unrotated = (key[..., :half] + 1j * key[..., half:rotary_width]) * np.exp(
        -1j * alpha
    )
    predicted_angle = np.arange(14, 142)[:, None] * frequency
    rotated = unrotated[:, sink:].mean(axis=1) * np.exp(1j * predicted_angle).mean(
        axis=0
    )
    nope = key[:, sink:, rotary_width:]
    restored = np.concatenate((rotated.real, rotated.imag, nope.mean(axis=1)), axis=1)
    body = np.concatenate(
        (unrotated[:, sink:].real, unrotated[:, sink:].imag, nope), axis=2
    )
    covariance = np.stack([np.cov(head, rowvar=False, bias=True) for head in body])
    score = np.einsum("hnd,hd->hn", key, restored) / width**0.5
    score += np.einsum("hnd,hde,hne->hn", key, covariance, key) * (0.5 / width)
    full = score.sum(axis=0) * np.sqrt((value**2).sum(axis=(0, 2)) + 1e-8)
    full[:sink] = full[sink:].max() + 1
    per_head = score * np.sqrt((value**2).sum(axis=-1) + 1e-8)
    per_head[:, :sink] = per_head[:, sink:].max(axis=1, keepdims=True) + 1
    observed_heads, deployed = est.expected_attention(
        torch.from_numpy(key), torch.from_numpy(value), theta, rotary_dim=rotary_dim
    )
    np.testing.assert_allclose(deployed.numpy(), full, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(observed_heads.numpy(), per_head.T, rtol=2e-6, atol=2e-7)


def test_prefix_snapshot_restores_mixed_cache_fields():
    torch = pytest.importorskip("torch")
    layer = SimpleNamespace(
        conv_states=torch.tensor([1]),
        recurrent_states=[torch.tensor([2]), None],
        compressed_states={"indexer": torch.tensor([3]), "enabled": True},
        compression_tails=(torch.tensor([4]), False),
        cumulative_length_linear=5,
        has_previous_state=True,
        conv_kernel_size=None,
    )
    snapshot = est.PrefixSnapshot(SimpleNamespace(layers=[layer]))
    for _ in range(2):
        layer.conv_states.zero_()
        layer.recurrent_states[0].zero_()
        layer.recurrent_states.append(False)
        layer.compressed_states["indexer"].zero_()
        del layer.compressed_states["enabled"]
        layer.compression_tails[0].zero_()
        layer.cumulative_length_linear = 99
        layer.has_previous_state = False
        layer.conv_kernel_size = 8
        snapshot.restore()
        assert layer.conv_states.tolist() == [1]
        assert len(layer.recurrent_states) == 2
        assert layer.recurrent_states[0].tolist() == [2]
        assert layer.recurrent_states[1] is None
        assert layer.compressed_states["indexer"].tolist() == [3]
        assert layer.compressed_states["enabled"] is True
        assert isinstance(layer.compression_tails, tuple)
        assert layer.compression_tails[0].tolist() == [4]
        assert layer.compression_tails[1] is False
        assert layer.cumulative_length_linear == 5
        assert layer.has_previous_state is True
        assert layer.conv_kernel_size is None
