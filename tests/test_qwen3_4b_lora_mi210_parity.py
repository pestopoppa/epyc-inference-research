import os
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import qwen3_4b_lora_mi210_parity as m  # noqa: E402


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors, version=3):
    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv))
    for k, (t, v) in kv.items():
        out += _s(k) + struct.pack("<I", t)
        if t == 8:
            out += _s(v)
        elif t == 6:
            out += struct.pack("<f", v)
        elif t == 4:
            out += struct.pack("<I", v)
        elif t == 7:
            out += struct.pack("<?", v)
        elif t == 9:
            out += struct.pack("<IQ", 4, len(v)) + b"".join(struct.pack("<I", i) for i in v)
    off = 0
    for n, d in tensors.items():
        out += _s(n) + struct.pack("<I", len(d)) + b"".join(struct.pack("<Q", x) for x in d)
        out += struct.pack("<IQ", 0, off)
        off += 32
    Path(path).write_bytes(out + b"\0" * 64)


BASE_T = {"blk.0.attn_q.weight": [8, 6], "blk.0.attn_k.weight": [8, 4]}
LKV = {"general.architecture": (8, "qwen3"), "adapter.type": (8, "lora"), "adapter.lora.alpha": (6, 32.0)}


def lora_t(rank=2, bdim=None, orphan=False):
    t = {}
    for n, d in BASE_T.items():
        t[n + ".lora_a"] = [d[0], rank]
        t[n + ".lora_b"] = [rank, d[1]]
    if bdim:
        t["blk.0.attn_k.weight.lora_b"] = [rank, bdim]
    if orphan:
        t["blk.9.attn_q.weight.lora_a"] = [8, rank]
    return t


@pytest.fixture
def infos(tmp_path):
    write_gguf(tmp_path / "base.gguf", {"general.architecture": (8, "qwen3"), "x": (9, [1, 2])}, BASE_T)
    return m.parse_gguf(tmp_path / "base.gguf"), tmp_path


def lora(tmp, t, kv=LKV, name="l.gguf"):
    write_gguf(tmp / name, kv, t)
    return m.parse_gguf(tmp / name)


def test_parser(infos):
    b, _ = infos
    assert b["version"] == 3 and b["kv"]["x"] == [1, 2]
    assert b["tensors"]["blk.0.attn_q.weight"]["dims"] == [8, 6]


def test_valid(infos):
    b, tmp = infos
    r = m.validate_lora_against_base(b, lora(tmp, lora_t()), expected_pairs=2)
    assert r["ok"], r


@pytest.mark.parametrize("kw,frag", [({"rank": 2, "bdim": 5}, "dims[1]"), ({"orphan": True}, "orphan")])
def test_invalid_tensors(infos, kw, frag):
    b, tmp = infos
    r = m.validate_lora_against_base(b, lora(tmp, lora_t(**kw)), expected_pairs=2)
    assert not r["ok"] and any(frag in e for e in r["errors"])


def test_rank_mismatch(infos):
    b, tmp = infos
    t = lora_t()
    t["blk.0.attn_q.weight.lora_b"] = [3, 6]
    r = m.validate_lora_against_base(b, lora(tmp, t), expected_pairs=2)
    assert any("rank" in e for e in r["errors"])


def test_bad_kv_and_count(infos):
    b, tmp = infos
    kv = {**LKV, "adapter.lora.alpha": (6, 0.0)}
    assert not m.validate_lora_against_base(b, lora(tmp, lora_t(), kv), expected_pairs=2)["ok"]
    assert not m.validate_lora_against_base(b, lora(tmp, lora_t()))["ok"]  # 144 expected


def test_sha256sums(tmp_path):
    f = tmp_path / "a.gguf"
    f.write_bytes(b"abc")
    assert m.check_sha256sums(f)["match"] is None
    (tmp_path / "SHA256SUMS").write_text(f"{m.sha256_file(f)}  ./a.gguf\n")
    assert m.check_sha256sums(f)["match"] is True
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  ./a.gguf\n")
    assert m.check_sha256sums(f)["match"] is False


def test_guards(tmp_path):
    with pytest.raises(m.GuardError):
        m.guard_path(m.PROD_KERNELS + "/x.so")
    link = tmp_path / "ln"
    os.symlink(m.PROD_KERNELS, link)
    with pytest.raises(m.GuardError):
        m.guard_path(link / "x")
    m.guard_path(tmp_path / "ok")
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18400, 18299):
        with pytest.raises(m.GuardError):
            m.guard_port(p)
    m.guard_port(18300)
    m.guard_port(18399)
    with pytest.raises(m.GuardError):
        m.guard_live(False, 18300)
    m.guard_live(True, 18300)
    assert m.main(["--live", "--port", "18300"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "8070"]) == 2


def _rec(shift, z=0.0):
    b = {"tokens": "a", "logprobs": [-1.0, -2.0], "tps": 10.0}
    return {"base": b, "lora": {**b, "logprobs": [-1.0 - shift, -2.0], "tps": 9.0},
            "scale0": {**b, "logprobs": [-1.0 - z, -2.0]}}


def test_live_metrics():
    r = m.evaluate_live_metrics([_rec(0.5) for _ in range(16)])
    assert r["ADAPTER_SHIFT"] > 0 and r["scale0_drift"] == 0.0 and r["ok"]
    assert not m.evaluate_live_metrics([_rec(0.0)])["ok"]
    assert not m.evaluate_live_metrics([_rec(0.5, z=0.1)])["ok"]


def test_real_s4_loras():
    if not (os.path.exists(m.BASE) and all(os.path.exists(p) for p in m.LORAS)):
        pytest.skip("real models absent")
    b = m.parse_gguf(m.BASE)
    for p in m.LORAS:
        r = m.validate_lora_against_base(b, m.parse_gguf(p))
        assert r["ok"], (p, r["errors"][:3])
        assert r["n_pairs"] == 144
