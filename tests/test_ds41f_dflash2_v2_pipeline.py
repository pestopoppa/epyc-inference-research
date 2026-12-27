"""Synthetic Stage-1A -> Stage-1B -> Stage-2 roundtrip for the DS41F DFlash2 v2 pipeline."""
import json
import random
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts/benchmark", "scripts/colab_prep", "scripts/colab_prep/ds41f_dflash2"):
    sys.path.insert(0, str(ROOT / sub))

import harvest_onpolicy_ds41f_1214 as h  # noqa: E402
import run_colab_ds41f_dflash2_drafter as m  # noqa: E402
import torchspec_replay_contract as trc  # noqa: E402
import ds41f_dflash2_stage1_tap_dump as sb  # noqa: E402
import remote_ds41f_dflash2 as remote  # noqa: E402

BOS, EOS, USR, AST = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"
WRAP = "## Learned Routing Skills\n- route a\n- route b\n\n---\n"


def _rows(n=14):
    rows = []
    for i in range(n):
        words = " ".join(f"w{i}x{j}" for j in range(12))
        rows.append({"id": f"q{i}", "prompt": f"Question {i}: {words}?",
                     "response": " ".join(f"r{i}y{j}" for j in range(40))})
    rows.append({**rows[0], "id": "dup_wrapped", "prompt": WRAP + rows[0]["prompt"]})
    rows.append({**rows[1], "id": "dup_repeat"})
    rows.append({"id": "t4_hold_1", "prompt": "Held out T4 prompt zzz unique", "response": "held " * 40})
    return rows


@pytest.fixture
def selection(tmp_path):
    jl, ho = tmp_path / "rows.jsonl", tmp_path / "summary.json"
    jl.write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    ho.write_text(json.dumps({"t4_holdout_qids": ["t4_hold_1"]}))
    return sb.load_rows(jl, ho)


def test_native_template_dedup_and_holdout(selection):
    rows = selection
    assert len(rows) == 14                      # 2 dups collapsed, holdout dropped
    ids = {r["id"] for r in rows}
    assert not ids & {"dup_wrapped", "dup_repeat", "t4_hold_1"}
    assert len({r["family_id"] for r in rows}) == len(rows)
    assert {r["split"] for r in rows} == {"train", "val"}
    for r in rows:
        assert r["text"].startswith(BOS) and USR in r["text"] and AST in r["text"]
        assert r["text"].endswith(EOS)
        assert "User:" not in r["text"] and "Assistant:" not in r["text"]
    wrapped = h.canonical_prompt_family_id(WRAP + "Question 0: abc")
    assert wrapped == h.canonical_prompt_family_id("Question 0: abc")


def test_pack_preserves_full_response():
    for prompt_len, resp_len, cap in [(1300, 200, 1152), (3000, 500, 2048), (100, 50, 2048)]:
        p, a = list(range(prompt_len)), list(range(10_000, 10_000 + resp_len))
        out = sb.pack_turn_preserving_response(p, a, cap)
        assert out is not None
        p2, a2 = out
        assert a2 == a                         # 0 response truncations
        assert len(p2) + len(a2) <= cap
        assert p2[:16] == p[:16] and p2[-1] == p[-1]   # BOS head + Assistant boundary kept
    assert sb.pack_turn_preserving_response([1] * 10, [2] * 31) is None


def _write_shard(root, name, ids, c, start):
    T = len(ids)
    tgt = ids[1:] + [-1]
    tap = b"".join(struct.pack("<H", 0x3C00 | ((i * 7) & 0x3FF)) for i in range(T * c.n_taps * c.n_embd))
    m.st_write(root / "shards" / name, {
        "input_ids": ("I32", (1, T), struct.pack(f"<{T}i", *ids)),
        "target_ids": ("I32", (1, T), struct.pack(f"<{T}i", *tgt)),
        "loss_mask": ("U8", (1, T), bytes([1] * (T - 1) + [0])),
        "tap_hidden_states": ("BF16", (1, T, c.n_taps, c.n_embd), tap)})


def _build_dump(tmp_path, rows, fc_norm, c):
    root = tmp_path / f"dump_{int(fc_norm)}"
    m.make_synthetic_dump(root, c, n_shards=1, n_seq=1)   # frozen head + tokenizer bundle
    (root / "shards").mkdir(exist_ok=True)
    contract, inc = sb.build_tap_contract(fc_norm, c.n_embd, c.tap_layers)
    rng, entries, seqs = random.Random(3), [], {"train": [], "val": []}
    for i, r in enumerate(rows):
        resp = [rng.randrange(1, 240) for _ in range(20)]
        prompt = [1] + [rng.randrange(1, 240) for _ in range(30)]
        p, a = sb.pack_turn_preserving_response(prompt, resp, 64, 8, 4)
        ids = p + a
        _write_shard(root, f"s{i:03d}.safetensors", ids, c, len(p))
        e = sb.apply_v2_shard_contract(root / "shards" / f"s{i:03d}.safetensors", len(p), tap_contract=contract,
                                       split=r["split"], family_id=r["family_id"], block_size=c.block_size)
        entries.append(e)
        seqs[r["split"]].append(ids)
    entries.sort(key=lambda e: e["split"] == "val")
    man = json.loads((root / "manifest.json").read_text())
    man.update({"schema": m.TAPDUMP_V2, "synthetic": False, "shards": entries, "tap_contract": {
        "tap_layers": list(contract.tap_layers), "target_hidden_size": contract.target_hidden_size,
        "fc_norm": contract.fc_norm, "aux_hidden_stream": contract.aux_hidden_stream,
        "concatenated_width": contract.concatenated_width, "incremental_proj": inc}})
    (root / "manifest.json").write_text(json.dumps(man))
    return root, entries, seqs


def _args(out, **kw):
    a = m.parser().parse_args(["--steps", "1", "--warmup", "1", "--anchors", "2", "--log-every", "1",
                               "--eval-every", "1", "--save-every", "1", "--out-dir", str(out)])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_shard_contract_assistant_only(selection, tmp_path):
    c = m.tiny_cfg()
    root, entries, seqs = _build_dump(tmp_path, selection[:4], False, c)
    for e in entries:
        assert type(e["crc32c"]) is int and e["packed_loss_mask"][0] == e["assistant_start_idx"]
        assert e["assistant_tokens"] == e["seq_len"] - 1 - e["assistant_start_idx"]
        mask = np.frombuffer(m.st_read(root / e["file"])["loss_mask"][2], dtype=np.uint8)
        assert not mask[:e["assistant_start_idx"]].any() and mask[-1] == 0   # 0 prompt-only anchors
        assert mask.sum() == e["assistant_tokens"]
    with pytest.raises(ValueError):                       # prompt-only shard cannot be built
        sb.apply_v2_shard_contract(root / entries[0]["file"], entries[0]["seq_len"] - 1,
                                   tap_contract=None, split="train", family_id="f", block_size=c.block_size)
    assert m.valid_anchor_positions([1] * 3 + [0] * 40, 4, strict_assistant_only=True)
    assert m.valid_anchor_positions([0] * 40, 4, strict_assistant_only=True) == []


@pytest.mark.parametrize("fc_norm", [False, True])
def test_stage1b_to_stage2_roundtrip(selection, tmp_path, fc_norm):
    pytest.importorskip("torch")
    c = m.tiny_cfg()
    root, entries, seqs = _build_dump(tmp_path, selection, fc_norm, c)
    assert m.validate_dump(root, c, defer_crc_shards=True) == []
    assert not sb.check_token_window_leakage(seqs["train"], seqs["val"], 7)
    out = tmp_path / "out"
    out.mkdir()
    r = m.train(_args(out, fc_norm=fc_norm), c, root, out)
    ct = r["contract"]
    assert ct["schema"] == m.TAPDUMP_V2 and ct["strict_assistant_only"] and ct["zero_window_leak_verified"]
    assert ct["crc32c_verified_shards"] == len(entries)
    assert ct["tap_contract"]["fc_norm"] is fc_norm and ct["tap_contract"]["incremental_proj"] is (not fc_norm)
    gg = m.export_gguf(out / "d.gguf", c, r["weights"], root, "q8_0")
    assert m.verify_ds41f_dflash_gguf(gg, c) == []
    with pytest.raises(ValueError, match="fc_norm"):      # trainer/manifest fc_norm disagreement
        m.train(_args(out, fc_norm=not fc_norm), c, root, out)


def _mutated(tmp_path, selection, fn):
    c = m.tiny_cfg()
    root, entries, _ = _build_dump(tmp_path, sorted(selection, key=lambda r: r["split"] != "val")[:5] + [r for r in selection if r["split"] == "train"][:3], False, c)
    fn(root, entries)
    man = json.loads((root / "manifest.json").read_text())
    man["shards"] = entries
    (root / "manifest.json").write_text(json.dumps(man))
    out = tmp_path / "o"
    out.mkdir()
    return lambda: m.train(_args(out), c, root, out)


def test_tamper_and_leak_rejection(selection, tmp_path):
    pytest.importorskip("torch")
    def flip(root, entries):
        p = root / entries[0]["file"]
        b = bytearray(p.read_bytes())
        b[-1] ^= 1
        p.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="CRC32C"):
        _mutated(tmp_path / "a", selection, flip)()

    def bad_mask(root, entries):
        e = entries[0]
        e["packed_loss_mask"] = [e["assistant_start_idx"], e["assistant_tokens"] - 1, 2]
    with pytest.raises(ValueError, match="packed_loss_mask"):
        _mutated(tmp_path / "b", selection, bad_mask)()

    def family_leak(root, entries):
        tr = next(e for e in entries if e["split"] == "train")
        va = next(e for e in entries if e["split"] == "val")
        va["family_id"] = tr["family_id"]
    with pytest.raises(ValueError, match="family_id leakage"):
        _mutated(tmp_path / "c", selection, family_leak)()

    shared = [5, 6, 7, 8, 9, 10, 11]
    with pytest.raises(ValueError, match="leakage"):
        m.verify_zero_window_leakage([{"ids": [[1] + shared + [2]]}], [{"ids": [[3] + shared + [4]]}])
    assert sb.check_token_window_leakage([[1] + shared], [[2] + shared], 7)


def test_v2_rejects_missing_crc_and_prompt_only(selection, tmp_path):
    pytest.importorskip("torch")
    def drop_crc(root, entries):
        entries[0].pop("crc32c")
    with pytest.raises(ValueError, match="crc32c"):
        _mutated(tmp_path / "a", selection, drop_crc)()

    def prompt_only(root, entries):
        e = entries[0]
        p = root / e["file"]
        raw = bytearray(p.read_bytes())
        (hl,) = struct.unpack("<Q", raw[:8])
        a, b = json.loads(raw[8:8 + hl])["loss_mask"]["data_offsets"]
        raw[8 + hl + a:8 + hl + b] = bytes([1] * (b - a))   # supervise prompt too
        p.write_bytes(bytes(raw))
        e["crc32c"] = trc.crc32c(bytes(raw))
        e.pop("sha256")
    with pytest.raises(ValueError, match="non-assistant|packed_loss_mask"):
        _mutated(tmp_path / "b", selection, prompt_only)()


def test_remote_stage_dir_bundles_replay_contract(tmp_path):
    stage = tmp_path / "stage"
    assert remote.main(["--stage-dir", str(stage)]) == 0
    names = {p.name for p in stage.iterdir()}
    assert {"torchspec_replay_contract.py", "run_colab_ds41f_dflash2_drafter.py",
            "remote_ds41f_dflash2.py"} <= names


def test_shared_preamble_split_and_supervised_window_leak(tmp_path):
    pre = "## Learned Routing Skills\n" + " ".join(f"skill{i}" for i in range(50)) + "\n\n---\n"
    rows = [{"id": f"s{i}", "prompt": pre + f"Question {i}: " + " ".join(f"u{i}z{j}" for j in range(10)),
             "response": " ".join(f"a{i}b{j}" for j in range(20))} for i in range(20)]
    out = h.assign_family_splits(rows, val_fraction=0.10, seed=42, leak_window=7)
    assert sum(r["split"] == "val" for r in out) == 2 and sum(r["split"] == "train" for r in out) == 18
    shared = [101, 102, 103, 104, 105, 106, 107, 108]
    ok_tr = [{"ids": [shared + [1, 2, 3, 4, 5, 6, 7, 8]], "msk": [[0] * 8 + [1] * 8]}]
    ok_va = [{"ids": [shared + [11, 12, 13, 14, 15, 16, 17, 18]], "msk": [[0] * 8 + [1] * 8]}]
    m.verify_zero_window_leakage(ok_tr, ok_va)
    bad_va = [{"ids": [[9] + shared[:1] + [21, 22] + [1, 2, 3, 4, 5, 6, 7, 8]], "msk": [[0] * 4 + [1] * 8]}]
    with pytest.raises(ValueError):
        m.verify_zero_window_leakage(ok_tr, bad_va)
    assert not sb.check_token_window_leakage([shared + [1]], [shared + [2]], 7, [[0] * 8 + [1]], [[0] * 8 + [1]])
