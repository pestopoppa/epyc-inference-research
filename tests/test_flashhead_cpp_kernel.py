"""Verify the C++ FlashHead two-stage kernel (pure-Python reference, no numpy needed)."""

import hashlib
import json
import operator
import random
import shutil
import struct
import subprocess
from array import array
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd" / "flashhead" / "flashhead_verify.cpp"
REAL = Path("/mnt/raid0/llm/tmp/colab_results/flashhead_qwen4_cluster_fit")


def write_npy(path, descr, shape, data_bytes):
    hdr = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({', '.join(map(str, shape))},), }}"
    hdr = hdr.encode()
    pad = (64 - (10 + len(hdr) + 1) % 64) % 64
    hdr += b" " * pad + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + data_bytes)


def read_npy(path):
    b = path.read_bytes()
    hlen = struct.unpack("<H", b[8:10])[0]
    return b[10 + hlen :]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("g++ missing")
    out = tmp_path_factory.mktemp("fh") / "flashhead_verify"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", str(SRC), "-o", str(out)],
        check=True,
    )
    return out


def run(exe, *args):
    r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)
    return r.returncode, json.loads(r.stdout) if r.stdout.strip() else None


def ref_topk(cen, scales, nc, dim, h, p):
    sc = []
    for c in range(nc):
        d = sum(map(operator.mul, cen[c * dim : (c + 1) * dim], h))
        sc.append(f32(scales[c] * float(d)))
    order = sorted(range(nc), key=lambda c: (-sc[c], c))
    return order[:p]


def make_index(d, nc, cs, dim, rng, perm=None):
    cen = [rng.randint(-127, 127) for _ in range(nc * dim)]
    scales = [rng.choice([0.5, 0.25, 0.125, 1.0]) for _ in range(nc)]
    toks = perm if perm is not None else rng.sample(range(nc * cs), nc * cs)
    write_npy(d / "centroids_int8.npy", "|i1", (nc, dim), array("b", cen).tobytes())
    write_npy(d / "centroid_scales_f32.npy", "<f4", (nc,), array("f", scales).tobytes())
    write_npy(d / "cluster_index_i32.npy", "<i4", (nc, cs), array("i", toks).tobytes())
    return cen, scales, toks


def test_synthetic_end_to_end_parity(exe, tmp_path):
    rng = random.Random(7)
    nc, cs, dim, p, q = 60, 4, 24, 9, 5
    cen, scales, toks = make_index(tmp_path, nc, cs, dim, rng)
    lm = [rng.randint(-16, 16) / 4 for _ in range(nc * cs * dim)]
    hid = [[float(rng.randint(-8, 8)) for _ in range(dim)] for _ in range(q)]
    write_npy(tmp_path / "lm.npy", "<f4", (nc * cs, dim), array("f", lm).tobytes())
    write_npy(tmp_path / "h.npy", "<f4", (q, dim), array("f", [x for r in hid for x in r]).tobytes())
    rc, out = run(exe, "full", tmp_path, tmp_path / "h.npy", tmp_path / "lm.npy", p)
    assert rc == 0 and out["permutation_ok"] and out["parity_ok"]
    for i, h in enumerate(hid):
        top = ref_topk(cen, scales, nc, dim, h, p)
        assert out["stage1_top_clusters"][i] == top
        cand = [t for c in top for t in toks[c * cs : (c + 1) * cs]]
        logit = {t: sum(map(operator.mul, lm[t * dim : (t + 1) * dim], h)) for t in cand}
        best = min(cand, key=lambda t: (-logit[t], t))
        assert out["stage2_results"][i]["best_token"] == best
        assert abs(out["stage2_results"][i]["best_logit"] - logit[best]) < 1e-4


def test_permutation_validator_rejects_bad_ids(exe, tmp_path):
    rng = random.Random(3)
    nc, cs, dim = 8, 4, 8
    good = rng.sample(range(nc * cs), nc * cs)
    for name, toks, ok in [
        ("good", good, True),
        ("dup", [*good[:-1], good[0]], False),
        ("oor", [*good[:-1], nc * cs], False),
        ("neg", [*good[:-1], -1], False),
    ]:
        d = tmp_path / name
        d.mkdir()
        make_index(d, nc, cs, dim, rng, perm=toks)
        rc, out = run(exe, "validate", d)
        assert out["permutation_ok"] is ok, name


@pytest.mark.skipif(not (REAL / "SHA256SUMS").exists(), reason="real Qwen4 artifacts absent")
def test_real_qwen4_artifacts(exe, tmp_path):
    for line in (REAL / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((REAL / name).read_bytes()).hexdigest() == digest, name
    rc, out = run(exe, "validate", REAL)
    assert rc == 0 and out["permutation_ok"] is True
    nc, cs, dim = out["n_clusters"], out["cluster_size"], out["dim"]
    assert (nc, cs, dim, nc * cs) == (7760, 32, 2048, 248320)
    cen = array("b", read_npy(REAL / "centroids_int8.npy")).tolist()
    scales = array("f", read_npy(REAL / "centroid_scales_f32.npy")).tolist()
    rng = random.Random(1234)
    hid = [[float(rng.randint(-8, 8)) for _ in range(dim)] for _ in range(4)]
    write_npy(tmp_path / "h.npy", "<f4", (4, dim), array("f", [x for r in hid for x in r]).tobytes())
    rc, out = run(exe, "stage1", REAL, tmp_path / "h.npy", 512)
    assert rc == 0 and out["parity_ok"]
    for i, h in enumerate(hid):
        assert out["stage1_top_clusters"][i] == ref_topk(cen, scales, nc, dim, h, 512)
