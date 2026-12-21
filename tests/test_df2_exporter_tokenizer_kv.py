"""Tokenizer-KV handling of the DFlash2 GGUF exporter (scripts/colab_prep/df2_colab_trainer.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts" / "colab_prep", ROOT / "scripts" / "speculative" / "dflash2_ft"):
    sys.path.insert(0, str(p))

pytest.importorskip("numpy")
import colab_common as cc  # noqa: E402
import df2_colab_trainer as T  # noqa: E402


def _gguf(path, *, tok=True, extra=()):
    kvs = [("general.architecture", T.STR, "dflash"), ("dflash.block_size", T.U32, 8)]
    if tok:
        kvs += [("tokenizer.ggml.model", T.STR, "gpt2"), ("tokenizer.ggml.mask_token_id", T.U32, 7),
                ("tokenizer.ggml.bos_token_id", T.U32, 1)]
    T._write_gguf_fallback(Path(path), kvs + list(extra), [])
    return str(path)


def test_tokenizer_kvs_copies_all_but_mask(tmp_path):
    pytest.importorskip("gguf")
    kv = {k[0] for k in T._tokenizer_kvs(_gguf(tmp_path / "ref.gguf"))}
    assert kv == {"tokenizer.ggml.model", "tokenizer.ggml.bos_token_id"}
    assert T._tokenizer_kvs(None) == []


def test_verify_detects_missing_tokenizer(tmp_path):
    ref = _gguf(tmp_path / "ref.gguf")
    bare = _gguf(tmp_path / "bare.gguf", tok=False)
    assert T._read_kv_keys(ref) >= {"tokenizer.ggml.model"}
    with pytest.raises(cc.GateError, match="tokenizer.ggml.model"):
        T.verify_exported_gguf(bare, 8, n_layers=1, reference=ref)
    with pytest.raises(cc.GateError, match="tokenizer.ggml.model"):
        T.verify_exported_gguf(bare, 8, n_layers=1, require_tokenizer=True)


def _fake(init_dir=None, ref=None):
    return SimpleNamespace(init_dir=init_dir, reference_gguf=ref, profile=SimpleNamespace(drafter={}))


def test_tokenizer_src_candidates(tmp_path):
    ref = _gguf(tmp_path / "ref.gguf")
    src = T.DF2ColabTrainer._tokenizer_src
    assert src(_fake(ref=ref)) == ref
    assert src(_fake(), reference=ref) == ref
    d = tmp_path / "init"
    d.mkdir()
    g = _gguf(d / "base.gguf")
    assert src(_fake(init_dir=d)) == g
    (d / "base.gguf").unlink()
    (d / "warm_start.json").write_text('{"source": "/nonexistent/x.gguf"}')
    assert src(_fake(init_dir=d)) == str(tmp_path / "ref.gguf")  # parent-dir fallback (sorted first)
