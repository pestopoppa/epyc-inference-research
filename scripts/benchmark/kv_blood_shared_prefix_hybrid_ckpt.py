#!/usr/bin/env python3
"""Offline half of KV-BLOOD-SHARED-PREFIX-AND-HYBRID-CKPT-SPEC-1 (clean-room).

Parts: (1) hybrid recovery-unit checkpoint format + atomic restart manifest,
(2) ctypes harness for the AVX-512 grouped attention library vs float64,
(3) deterministic loopback mock-server HTTP-vs-engine attribution replay.
Original work; no third-party assembly/code/tests are used.
"""
from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import os
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

MAGIC = b"KVBHCKP1"
FORMAT_VERSION = 1
REQUIRED_GROUPS = ("gdn_conv", "gdn_recurrent", "qsa_indexer", "ple_ring")
_DTYPES = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "i8": np.int8}
_HDR = struct.Struct("<8sHHIQ")  # magic, version, reserved, abi, header_len
_DIGEST_LEN = 32


class CheckpointError(Exception):
    """Fail-closed rejection of a checkpoint or manifest."""

    def __init__(self, code: str, msg: str = ""):
        super().__init__(f"{code}: {msg}" if msg else code)
        self.code = code


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class Identity:
    model_sha256: str
    tokenizer_sha256: str
    abi_id: int
    shared_head_prompt: str  # rendered shared-head prompt text

    @property
    def prompt_sha256(self) -> str:
        return sha256_hex(self.shared_head_prompt.encode())

    def binding(self) -> str:
        blob = "|".join((self.model_sha256, self.tokenizer_sha256, str(self.abi_id), self.prompt_sha256))
        return sha256_hex(blob.encode())


@dataclass
class TensorRec:
    name: str
    group: str
    layer: int
    array: np.ndarray


def _dtype_name(a: np.ndarray) -> str:
    for k, v in _DTYPES.items():
        if a.dtype == v:
            return k
    raise CheckpointError("BAD_DTYPE", str(a.dtype))


def serialize_checkpoint(ident: Identity, tensors: list[TensorRec], n_tokens: int) -> bytes:
    groups = {t.group for t in tensors}
    missing = [g for g in REQUIRED_GROUPS if g not in groups]
    if missing:
        raise CheckpointError("INCOMPLETE_HYBRID_UNIT", ",".join(missing))
    recs, payload, off = [], bytearray(), 0
    for t in tensors:
        raw = np.ascontiguousarray(t.array).tobytes()
        recs.append({"name": t.name, "group": t.group, "layer": t.layer, "dtype": _dtype_name(t.array),
                     "shape": list(t.array.shape), "offset": off, "nbytes": len(raw),
                     "crc32": zlib.crc32(raw)})
        payload += raw
        off += len(raw)
    header = {"n_tokens": n_tokens, "model_sha256": ident.model_sha256,
              "tokenizer_sha256": ident.tokenizer_sha256, "abi_id": ident.abi_id,
              "prompt_sha256": ident.prompt_sha256, "binding": ident.binding(),
              "payload_len": len(payload), "tensors": recs}
    hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body = _HDR.pack(MAGIC, FORMAT_VERSION, 0, ident.abi_id, len(hb)) + hb + bytes(payload)
    return body + hashlib.sha256(body).digest()


def parse_checkpoint(blob: bytes, expect: Identity) -> tuple[dict, list[TensorRec]]:
    """Validate and decode; every defect raises CheckpointError (fail closed)."""
    if len(blob) < _HDR.size + _DIGEST_LEN:
        raise CheckpointError("TRUNCATED", "shorter than fixed header")
    magic, ver, _res, abi, hlen = _HDR.unpack_from(blob)
    if magic != MAGIC or ver != FORMAT_VERSION:
        raise CheckpointError("BAD_MAGIC_OR_VERSION")
    if abi != expect.abi_id:
        raise CheckpointError("ABI_MISMATCH", f"{abi}!={expect.abi_id}")
    if _HDR.size + hlen + _DIGEST_LEN > len(blob):
        raise CheckpointError("TRUNCATED", "header exceeds file")
    try:
        header = json.loads(blob[_HDR.size:_HDR.size + hlen])
        plen = int(header["payload_len"])
    except (ValueError, KeyError, TypeError) as e:
        raise CheckpointError("BAD_HEADER", str(e)) from e
    if _HDR.size + hlen + plen + _DIGEST_LEN != len(blob):
        raise CheckpointError("TRUNCATED" if _HDR.size + hlen + plen + _DIGEST_LEN > len(blob) else "TRAILING_BYTES")
    if hashlib.sha256(blob[:-_DIGEST_LEN]).digest() != blob[-_DIGEST_LEN:]:
        raise CheckpointError("SHA256_MISMATCH")
    if header.get("abi_id") != expect.abi_id:
        raise CheckpointError("ABI_MISMATCH", "header abi")
    if header.get("model_sha256") != expect.model_sha256:
        raise CheckpointError("MODEL_MISMATCH")
    if header.get("tokenizer_sha256") != expect.tokenizer_sha256:
        raise CheckpointError("TOKENIZER_MISMATCH")
    if header.get("prompt_sha256") != expect.prompt_sha256 or header.get("binding") != expect.binding():
        raise CheckpointError("PROMPT_IDENTITY_MISMATCH")
    base = _HDR.size + hlen
    out, groups = [], set()
    for r in header["tensors"]:
        if r["offset"] < 0 or r["offset"] + r["nbytes"] > plen:
            raise CheckpointError("TENSOR_RANGE", r["name"])
        raw = blob[base + r["offset"]: base + r["offset"] + r["nbytes"]]
        if zlib.crc32(raw) != r["crc32"]:
            raise CheckpointError("CRC_MISMATCH", r["name"])
        arr = np.frombuffer(raw, dtype=_DTYPES[r["dtype"]]).reshape(r["shape"]).copy()
        out.append(TensorRec(r["name"], r["group"], r["layer"], arr))
        groups.add(r["group"])
    missing = [g for g in REQUIRED_GROUPS if g not in groups]
    if missing:
        raise CheckpointError("INCOMPLETE_HYBRID_UNIT", ",".join(missing))
    return header, out


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """temp file in same dir + fsync + rename + dir fsync; mode 0600."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def commit_recovery_unit(dirpath: Path, ident: Identity, tensors: list[TensorRec], n_tokens: int) -> Path:
    """Checkpoint first, manifest last: manifest presence implies a durable unit."""
    blob = serialize_checkpoint(ident, tensors, n_tokens)
    ck = dirpath / f"unit-{sha256_hex(blob)[:16]}.kvbh"
    atomic_write(ck, blob)
    manifest = {"format": FORMAT_VERSION, "checkpoint": ck.name, "checkpoint_sha256": sha256_hex(blob),
                "checkpoint_bytes": len(blob), "binding": ident.binding(), "abi_id": ident.abi_id,
                "n_tokens": n_tokens}
    mp = dirpath / "restart-manifest.json"
    atomic_write(mp, json.dumps(manifest, sort_keys=True, indent=1).encode())
    return mp


def validate_restart_manifest(mp: Path, expect: Identity) -> tuple[dict, list[TensorRec]]:
    try:
        m = json.loads(mp.read_bytes())
        ck = mp.parent / m["checkpoint"]
        if os.sep in m["checkpoint"] or m["checkpoint"].startswith("."):
            raise CheckpointError("BAD_MANIFEST_PATH")
        blob = ck.read_bytes()
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CheckpointError("MANIFEST_UNREADABLE", str(e)) from e
    if len(blob) != m.get("checkpoint_bytes"):
        raise CheckpointError("TRUNCATED", "manifest size disagrees")
    if sha256_hex(blob) != m.get("checkpoint_sha256"):
        raise CheckpointError("SHA256_MISMATCH", "manifest digest")
    if m.get("binding") != expect.binding():
        raise CheckpointError("IDENTITY_BINDING_MISMATCH")
    return parse_checkpoint(blob, expect)


def make_demo_tensors(seed: int = 7, n_layers: int = 4) -> list[TensorRec]:
    r = np.random.default_rng(seed)
    t: list[TensorRec] = []
    for L in range(n_layers):
        t.append(TensorRec(f"gdn_conv.{L}", "gdn_conv", L, r.standard_normal((3, 64)).astype(np.float32)))
        t.append(TensorRec(f"gdn_rec.{L}", "gdn_recurrent", L, r.standard_normal((8, 16, 16)).astype(np.float32)))
        t.append(TensorRec(f"qsa_idx.{L}", "qsa_indexer", L, r.standard_normal((32, 16)).astype(np.float16)))
        t.append(TensorRec(f"ple_ring.{L}", "ple_ring", L, r.integers(-9, 9, (4, 32)).astype(np.int32)))
    return t


# ---------------------------------------------------------------- AVX-512 harness
SRC = Path(__file__).with_name("kv_blood_grouped_attn_avx512.c")
GCC_FLAGS = ["-O3", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mfma", "-shared", "-fPIC"]


def build_lib(outdir: Path) -> ctypes.CDLL:
    so = outdir / "kvb_attn.so"
    subprocess.run(["gcc", *GCC_FLAGS, "-o", str(so), str(SRC), "-lm"], check=True)
    lib = ctypes.CDLL(str(so))
    P = ctypes.c_void_p
    lib.kvb_grouped_attn.argtypes = [ctypes.c_int, ctypes.c_int, P, P, P, ctypes.c_long, P, P, P, P,
                                     ctypes.c_float, P]
    lib.kvb_grouped_attn.restype = ctypes.c_int
    return lib


def grouped_attn(lib, Q, Kp, Vp, Kt, Vt, tail_len, scale):
    nq, D = Q.shape
    offs = np.concatenate([[0], np.cumsum(tail_len)[:-1]]).astype(np.int64)
    tl = np.asarray(tail_len, dtype=np.int64)
    out = np.zeros((nq, D), np.float32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    rc = lib.kvb_grouped_attn(nq, D, p(Q), p(Kp), p(Vp), Kp.shape[0], p(Kt), p(Vt), p(offs), p(tl),
                              ctypes.c_float(scale), p(out))
    if rc:
        raise RuntimeError(f"kvb_grouped_attn rc={rc}")
    return out


def ref_attn_f64(Q, Kp, Vp, Kt, Vt, tail_len, scale):
    out = np.zeros(Q.shape, np.float64)
    off = 0
    for q in range(Q.shape[0]):
        K = np.concatenate([Kp, Kt[off:off + tail_len[q]]]).astype(np.float64)
        V = np.concatenate([Vp, Vt[off:off + tail_len[q]]]).astype(np.float64)
        s = K @ Q[q].astype(np.float64) * scale
        w = np.exp(s - s.max())
        out[q] = (w / w.sum()) @ V
        off += tail_len[q]
    return out


def make_case(rng, nq, D, Lp, tails):
    return (rng.standard_normal((nq, D)).astype(np.float32),
            rng.standard_normal((Lp, D)).astype(np.float32), rng.standard_normal((Lp, D)).astype(np.float32),
            rng.standard_normal((max(1, sum(tails)), D)).astype(np.float32),
            rng.standard_normal((max(1, sum(tails)), D)).astype(np.float32))


def parity_run(lib, trials=120, vocab=512, D=64, seed=11) -> dict:
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((vocab, D)).astype(np.float64)
    worst, match, total, min_margin = 0.0, 0, 0, 1e9
    for tr in range(trials):
        nq = int(rng.integers(1, 9))
        Lp = int(rng.integers(1, 700))
        tails = [int(x) for x in rng.integers(0, 40, nq)]
        if tr % 7 == 0:
            tails[0] = 0
        Q, Kp, Vp, Kt, Vt = make_case(rng, nq, D, Lp, tails)
        sc = 1.0 / np.sqrt(D)
        got = grouped_attn(lib, Q, Kp, Vp, Kt, Vt, tails, sc)
        ref = ref_attn_f64(Q, Kp, Vp, Kt, Vt, tails, sc)
        worst = max(worst, float(np.abs(got - ref).max()))
        lr, lg = ref @ W.T, got.astype(np.float64) @ W.T
        for q in range(nq):
            srt = np.sort(lr[q])
            min_margin = min(min_margin, float(srt[-1] - srt[-2]))
            total += 1
            match += int(np.argmax(lr[q]) == np.argmax(lg[q]))
    return {"trials": trials, "max_abs_err": worst, "greedy_match": match, "greedy_total": total,
            "min_logit_margin": min_margin}


def prefix_read_model(agents: int, group: int, prefix_bytes: int, tail_bytes: list[int]) -> dict:
    grouped = -(-agents // group) * prefix_bytes + sum(tail_bytes)
    solo = agents * prefix_bytes + sum(tail_bytes)
    return {"solo_bytes": solo, "grouped_bytes": grouped, "ratio": solo / grouped}


# ---------------------------------------------------------------- HTTP attribution replay
def _make_handler(lib, state):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True  # avoid 40 ms delayed-ACK artefact on loopback

        def log_message(self, *a):
            pass

        def do_POST(self):  # noqa: N802
            n = int(self.headers["Content-Length"])
            t0 = time.perf_counter_ns()
            req = json.loads(self.rfile.read(n))
            t1 = time.perf_counter_ns()
            c = state["case"]
            out = grouped_attn(lib, c["Q"], c["Kp"], c["Vp"], c["Kt"], c["Vt"], c["tails"], c["scale"])
            t2 = time.perf_counter_ns()
            body = json.dumps({"id": req["id"], "out": out.tolist()}).encode()
            t3 = time.perf_counter_ns()
            state["srv"].append((t1 - t0, t2 - t1, t3 - t2))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return H


def http_attribution(lib, n_req=60, nq=8, D=64, Lp=2048, seed=5) -> dict:
    rng = np.random.default_rng(seed)
    tails = [16] * nq
    Q, Kp, Vp, Kt, Vt = make_case(rng, nq, D, Lp, tails)
    case = {"Q": Q, "Kp": Kp, "Vp": Vp, "Kt": Kt, "Vt": Vt, "tails": tails, "scale": 1.0 / np.sqrt(D)}
    state = {"case": case, "srv": []}
    srv = HTTPServer(("127.0.0.1", 0), _make_handler(lib, state))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_port)
    conn.connect()
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    totals, cli_ser = [], []
    payload_q = Q.tolist()
    for i in range(n_req + 5):
        a = time.perf_counter_ns()
        body = json.dumps({"id": i, "q": payload_q}).encode()
        b = time.perf_counter_ns()
        conn.request("POST", "/attn", body, {"Content-Type": "application/json"})
        resp = json.loads(conn.getresponse().read())
        c = time.perf_counter_ns()
        assert resp["id"] == i
        if i >= 5:
            totals.append(c - a)
            cli_ser.append(b - a)
    conn.close()
    srv.shutdown()
    srv.server_close()
    srv_rows = state["srv"][5:]
    med = lambda xs: statistics.median(xs) / 1e3  # noqa: E731  (microseconds)
    engine = med([r[1] for r in srv_rows])
    ser = med([r[0] + r[2] for r in srv_rows]) + med(cli_ser)
    total = med(totals)
    return {"n_requests": n_req, "sessions": nq, "prefix_len": Lp, "head_dim": D,
            "median_total_us": total, "median_engine_us": engine, "median_json_ser_us": ser,
            "median_transport_other_us": max(0.0, total - engine - ser),
            "engine_fraction": engine / total, "http_overhead_ratio": total / engine,
            "core_pin": "cores 28-29 (taskset)",
            "deferred": "Cool-48T Nodes 2+3 timing deferred post-AutoPilot; no claim on those nodes"}


def run_all(out: Path | None = None) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="kvb_"))
    try:
        lib = build_lib(tmp)
        par = parity_run(lib)
        http = http_attribution(lib)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ident = Identity(sha256_hex(b"model"), sha256_hex(b"tok"), 3, "<sys>shared head</sys>")
    d = Path(tempfile.mkdtemp(prefix="kvb_ck_"))
    try:
        mp = commit_recovery_unit(d, ident, make_demo_tensors(), 3106)
        hdr, ts = validate_restart_manifest(mp, ident)
        ck_ok = {"tensors": len(ts), "groups": sorted({t.group for t in ts}), "n_tokens": hdr["n_tokens"]}
    finally:
        shutil.rmtree(d, ignore_errors=True)
    rec = {
        "task": "KV-BLOOD-SHARED-PREFIX-AND-HYBRID-CKPT-SPEC-1", "part": "offline",
        "avx512_parity": {**par, "gate_max_abs_err": 1e-5,
                          "pass": par["max_abs_err"] <= 1e-5 and par["greedy_match"] == par["greedy_total"]},
        "prefix_read_model_16agents_G8": prefix_read_model(16, 8, 3072 * 2 * 64 * 4, [128 * 2 * 64 * 4] * 16),
        "http_attribution": http, "checkpoint_roundtrip": ck_ok,
        "fail_closed_codes": ["TRUNCATED", "CRC_MISMATCH", "SHA256_MISMATCH", "ABI_MISMATCH", "MODEL_MISMATCH",
                              "TOKENIZER_MISMATCH", "PROMPT_IDENTITY_MISMATCH", "INCOMPLETE_HYBRID_UNIT"],
        "firewall": "STRICT D1 MITNC-1.0: clean-room; no alesha-pro/llm.asm code, headers, tests or layouts used or fetched",
        "scope_notes": "CPU float32 offline only; no GPU, no live endpoints; Cool-48T Nodes 2+3 timing deferred post-AutoPilot",
    }
    if out:
        out.write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


if __name__ == "__main__":
    import sys
    run_all(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
