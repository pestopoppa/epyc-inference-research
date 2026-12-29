"""Tests for KV-BLOOD offline half (clean-room)."""
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/kv_blood_shared_prefix_hybrid_ckpt.py"
_spec = importlib.util.spec_from_file_location("kvb", _P)
kvb = importlib.util.module_from_spec(_spec)
sys.modules["kvb"] = kvb
_spec.loader.exec_module(kvb)

ID = kvb.Identity(kvb.sha256_hex(b"m"), kvb.sha256_hex(b"t"), 3, "<sys>head</sys>")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return kvb.build_lib(tmp_path_factory.mktemp("so"))


@pytest.fixture()
def blob():
    return kvb.serialize_checkpoint(ID, kvb.make_demo_tensors(), 100)


def _code(fn):
    with pytest.raises(kvb.CheckpointError) as e:
        fn()
    return e.value.code


def test_roundtrip(blob):
    h, ts = kvb.parse_checkpoint(blob, ID)
    assert h["n_tokens"] == 100 and {t.group for t in ts} == set(kvb.REQUIRED_GROUPS)
    orig = {t.name: t.array for t in kvb.make_demo_tensors()}
    assert all(np.array_equal(t.array, orig[t.name]) for t in ts)


@pytest.mark.parametrize("cut", [0, 10, 40, 200, 1000, -1, -33])
def test_truncation_rejected(blob, cut):
    b = blob[:cut]
    assert _code(lambda: kvb.parse_checkpoint(b, ID)) in ("TRUNCATED", "BAD_HEADER", "SHA256_MISMATCH")


def test_trailing_bytes_rejected(blob):
    assert _code(lambda: kvb.parse_checkpoint(blob + b"x", ID)) == "TRAILING_BYTES"


def test_payload_flip_sha(blob):
    b = bytearray(blob)
    b[len(b) - 100] ^= 1
    assert _code(lambda: kvb.parse_checkpoint(bytes(b), ID)) == "SHA256_MISMATCH"


def test_crc_corruption_with_valid_sha(blob):
    """Attacker fixes outer SHA but tensor CRC still catches the flip."""
    b = bytearray(blob[:-32])
    b[len(b) - 5] ^= 0xFF
    b = bytes(b)
    import hashlib
    b += hashlib.sha256(b).digest()
    assert _code(lambda: kvb.parse_checkpoint(b, ID)) == "CRC_MISMATCH"


def test_abi_mismatch(blob):
    other = kvb.Identity(ID.model_sha256, ID.tokenizer_sha256, 4, ID.shared_head_prompt)
    assert _code(lambda: kvb.parse_checkpoint(blob, other)) == "ABI_MISMATCH"


def test_model_tokenizer_prompt_mismatch(blob):
    m = kvb.Identity(kvb.sha256_hex(b"x"), ID.tokenizer_sha256, 3, ID.shared_head_prompt)
    t = kvb.Identity(ID.model_sha256, kvb.sha256_hex(b"x"), 3, ID.shared_head_prompt)
    p = kvb.Identity(ID.model_sha256, ID.tokenizer_sha256, 3, "other")
    assert _code(lambda: kvb.parse_checkpoint(blob, m)) == "MODEL_MISMATCH"
    assert _code(lambda: kvb.parse_checkpoint(blob, t)) == "TOKENIZER_MISMATCH"
    assert _code(lambda: kvb.parse_checkpoint(blob, p)) == "PROMPT_IDENTITY_MISMATCH"


def test_bad_magic(blob):
    assert _code(lambda: kvb.parse_checkpoint(b"XXXXXXXX" + blob[8:], ID)) == "BAD_MAGIC_OR_VERSION"


@pytest.mark.parametrize("grp", kvb.REQUIRED_GROUPS)
def test_incomplete_unit_refused(grp):
    ts = [t for t in kvb.make_demo_tensors() if t.group != grp]
    assert _code(lambda: kvb.serialize_checkpoint(ID, ts, 1)) == "INCOMPLETE_HYBRID_UNIT"


def test_commit_and_validate(tmp_path):
    mp = kvb.commit_recovery_unit(tmp_path, ID, kvb.make_demo_tensors(), 7)
    h, ts = kvb.validate_restart_manifest(mp, ID)
    assert h["n_tokens"] == 7 and len(ts) == 16
    assert not list(tmp_path.glob("*.tmp"))
    assert (mp.stat().st_mode & 0o777) == 0o600


def test_manifest_truncated_checkpoint(tmp_path):
    mp = kvb.commit_recovery_unit(tmp_path, ID, kvb.make_demo_tensors(), 7)
    ck = next(tmp_path.glob("*.kvbh"))
    ck.write_bytes(ck.read_bytes()[:-50])
    assert _code(lambda: kvb.validate_restart_manifest(mp, ID)) == "TRUNCATED"


def test_manifest_digest_and_binding(tmp_path):
    mp = kvb.commit_recovery_unit(tmp_path, ID, kvb.make_demo_tensors(), 7)
    ck = next(tmp_path.glob("*.kvbh"))
    b = bytearray(ck.read_bytes())
    b[60] ^= 1
    ck.write_bytes(bytes(b))
    assert _code(lambda: kvb.validate_restart_manifest(mp, ID)) == "SHA256_MISMATCH"
    mp2 = kvb.commit_recovery_unit(tmp_path / ".." / tmp_path.name, ID, kvb.make_demo_tensors(), 7)
    other = kvb.Identity(ID.model_sha256, ID.tokenizer_sha256, 3, "diff")
    assert _code(lambda: kvb.validate_restart_manifest(mp2, other)) == "IDENTITY_BINDING_MISMATCH"


def test_manifest_missing_and_path_escape(tmp_path):
    assert _code(lambda: kvb.validate_restart_manifest(tmp_path / "nope.json", ID)) == "MANIFEST_UNREADABLE"
    mp = tmp_path / "restart-manifest.json"
    mp.write_text(json.dumps({"checkpoint": "../x"}))
    assert _code(lambda: kvb.validate_restart_manifest(mp, ID)) in ("BAD_MANIFEST_PATH", "MANIFEST_UNREADABLE")


def test_atomic_write_failure_leaves_no_temp(tmp_path, monkeypatch):
    def boom(*a):
        raise OSError("rename fail")
    monkeypatch.setattr(kvb.os, "replace", boom)
    with pytest.raises(OSError):
        kvb.atomic_write(tmp_path / "f", b"abc")
    assert list(tmp_path.iterdir()) == []


def test_header_constants():
    assert struct.calcsize("<8sHHIQ") == 24 and zlib.crc32(b"") == 0


@pytest.mark.parametrize("nq,Lp,tails", [(1, 5, [0]), (8, 1000, [0] * 8), (8, 300, list(range(8))),
                                         (3, 1, [50, 0, 7])])
def test_attention_vs_f64(lib, nq, Lp, tails):
    rng = np.random.default_rng(nq + Lp)
    Q, Kp, Vp, Kt, Vt = kvb.make_case(rng, nq, 64, Lp, tails)
    got = kvb.grouped_attn(lib, Q, Kp, Vp, Kt, Vt, tails, 0.125)
    ref = kvb.ref_attn_f64(Q, Kp, Vp, Kt, Vt, tails, 0.125)
    assert np.abs(got - ref).max() <= 1e-5


def test_large_scores_stable(lib):
    rng = np.random.default_rng(1)
    Q, Kp, Vp, Kt, Vt = kvb.make_case(rng, 4, 64, 200, [10] * 4)
    Q *= 30.0
    got = kvb.grouped_attn(lib, Q, Kp, Vp, Kt, Vt, [10] * 4, 1.0)
    ref = kvb.ref_attn_f64(Q, Kp, Vp, Kt, Vt, [10] * 4, 1.0)
    assert np.isfinite(got).all() and np.abs(got - ref).max() <= 1e-4


def test_merge_not_average(lib):
    """Merged result must differ from averaging normalised partials."""
    rng = np.random.default_rng(2)
    Q, Kp, Vp, Kt, Vt = kvb.make_case(rng, 1, 64, 50, [5])
    full = kvb.grouped_attn(lib, Q, Kp, Vp, Kt, Vt, [5], 0.125)
    pre = kvb.grouped_attn(lib, Q, Kp, Vp, Kt, Vt, [0], 0.125)
    assert np.abs(full - pre).max() > 1e-4


def test_arg_validation(lib):
    rng = np.random.default_rng(3)
    Q, Kp, Vp, Kt, Vt = kvb.make_case(rng, 9, 64, 5, [1] * 9)
    with pytest.raises(RuntimeError):
        kvb.grouped_attn(lib, Q, Kp, Vp, Kt, Vt, [1] * 9, 0.1)


def test_greedy_parity(lib):
    r = kvb.parity_run(lib, trials=40)
    assert r["max_abs_err"] <= 1e-5 and r["greedy_match"] == r["greedy_total"]
    assert r["min_logit_margin"] > 1e-6


def test_prefix_read_model():
    m = kvb.prefix_read_model(16, 8, 1000, [10] * 16)
    assert m["solo_bytes"] == 16160 and m["grouped_bytes"] == 2160


def test_http_attribution_breakdown(lib):
    r = kvb.http_attribution(lib, n_req=12, Lp=256)
    assert r["median_engine_us"] > 0 and r["median_total_us"] >= r["median_engine_us"]
    assert "deferred" in r and "Nodes 2+3" in r["deferred"]


def test_receipt_schema_and_size():
    p = Path(__file__).resolve().parents[1] / "data/c26-campaign-20261130/KV-BLOOD-SHARED-PREFIX-AND-HYBRID-CKPT-SPEC-1-OFFLINE.json"
    if not p.exists():
        pytest.skip("receipt not generated")
    d = json.loads(p.read_text())
    assert p.stat().st_size < 200_000 and d["avx512_parity"]["pass"] and "MITNC" in d["firewall"]


@pytest.mark.parametrize("group,dim,prefix", [(1, 64, 2048), (2, 128, 2048),
                                             (4, 64, 4096), (8, 128, 8192)])
def test_multihead_openmp_parity(lib, group, dim, prefix):
    rng = np.random.default_rng(29)
    tails = list(range(group))
    case = [np.stack(parts) for parts in zip(
        *(kvb.make_case(rng, group, dim, prefix, tails) for _ in range(4))
    )]
    parallel = kvb.prepare_multihead(lib, *case, tails, threads=2)
    serial = kvb.prepare_multihead(lib, *case, tails, threads=1)
    parity = kvb.multihead_parity(parallel, *case, tails)
    assert parity["pass"] and parity["greedy_total"] == 4 * group
    np.testing.assert_array_equal(parallel(), serial())


def test_cool48t_dry_run(monkeypatch, tmp_path):
    def unexpected_build(*args):
        pytest.fail("dry run attempted to build the engine")

    monkeypatch.setattr(kvb, "build_lib", unexpected_build)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    out = tmp_path / "plan.json"
    assert kvb.main(["--mode", "cool48t", "--dry-run", "--threads", "2",
                     "--groups", "1,2,4,8", "--prefix-len", "8192",
                     "--n-heads", "32", "--requests", "12", "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["dry_run"] and record["mode"] == "cool48t"
    assert record["groups"] == [1, 2, 4, 8] and record["threads"] == 2
    assert (record["prefix_len"], record["n_heads"], record["requests"]) == (8192, 32, 12)
    assert record["core_pin"] == sorted(kvb.os.sched_getaffinity(0))
    assert record["omp_num_threads_env"] == "7"
