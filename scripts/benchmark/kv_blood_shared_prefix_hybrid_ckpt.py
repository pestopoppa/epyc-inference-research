#!/usr/bin/env python3
"""Offline half of KV-BLOOD-SHARED-PREFIX-AND-HYBRID-CKPT-SPEC-1 (clean-room).

Parts: (1) hybrid recovery-unit checkpoint format + atomic restart manifest,
(2) ctypes harness for the AVX-512 grouped attention library vs float64,
(3) deterministic loopback mock-server HTTP-vs-engine attribution replay.
Original work; no third-party assembly/code/tests are used.
"""
from __future__ import annotations

import argparse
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
GCC_FLAGS = ["-O3", "-fopenmp", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mfma", "-shared", "-fPIC"]


def build_lib(outdir: Path) -> ctypes.CDLL:
    so = outdir / "kvb_attn.so"
    subprocess.run(["gcc", *GCC_FLAGS, "-o", str(so), str(SRC), "-lm"], check=True)
    lib = ctypes.CDLL(str(so))
    P = ctypes.c_void_p
    lib.kvb_grouped_attn.argtypes = [ctypes.c_int, ctypes.c_int, P, P, P, ctypes.c_long, P, P, P, P,
                                     ctypes.c_float, P]
    lib.kvb_grouped_attn.restype = ctypes.c_int
    lib.kvb_grouped_attn_multihead.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        P, P, P, ctypes.c_long, P, P, ctypes.c_long, P, P, ctypes.c_float, P,
    ]
    lib.kvb_grouped_attn_multihead.restype = ctypes.c_int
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
        s = np.einsum("td,d->t", K, Q[q], dtype=np.float64) * scale
        w = np.exp(s - s.max())
        out[q] = np.einsum("t,td->d", w / w.sum(), V)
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
def affinity_provenance():
    return {"core_pin": sorted(os.sched_getaffinity(0)),
            "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS")}


def _make_handler(prepare, samples):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *a):
            pass

        def do_POST(self):  # noqa: N802
            n = int(self.headers["Content-Length"])
            payload = self.rfile.read(n)
            t1 = time.perf_counter_ns()
            req = json.loads(payload)
            compute = prepare(np.asarray(req["q"], dtype=np.float32))
            t2 = time.perf_counter_ns()
            out = compute()
            t3 = time.perf_counter_ns()
            body = json.dumps({"id": req["id"], "out": out.tolist()}).encode()
            t4 = time.perf_counter_ns()
            samples.append((t3 - t2, t2 - t1 + t4 - t3))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return H


def _loopback(prepare, Q, n_req, sessions, expected=None):
    totals, client_json, samples = [], [], []
    with HTTPServer(("127.0.0.1", 0), _make_handler(prepare, samples)) as srv:
        th = threading.Thread(target=srv.serve_forever)
        th.start()
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=60)
        try:
            conn.connect()
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            payload_q = Q.tolist()
            for i in range(n_req + 5):
                a = time.perf_counter_ns()
                body = json.dumps({"id": i, "q": payload_q}).encode()
                b = time.perf_counter_ns()
                conn.request("POST", "/attn", body, {"Content-Type": "application/json"})
                response = conn.getresponse()
                raw = response.read()
                c = time.perf_counter_ns()
                resp = json.loads(raw)
                d = time.perf_counter_ns()
                if response.status != 200 or resp["id"] != i:
                    raise RuntimeError("unexpected loopback response")
                if expected is not None and not np.array_equal(resp["out"], expected):
                    raise RuntimeError("loopback output differs from direct engine output")
                if i >= 5:
                    totals.append(d - a)
                    client_json.append(b - a + d - c)
        finally:
            conn.close()
            srv.shutdown()
            th.join()
    engine_ns, server_json_ns = zip(*samples[5:])
    json_ns = [srv + cli for srv, cli in zip(server_json_ns, client_json)]
    engine = statistics.median(engine_ns) / 1e3
    total = statistics.median(totals) / 1e3
    return {"n_requests": n_req, "sessions": sessions,
            "median_total_us": total, "median_engine_us": engine,
            "median_json_ser_us": statistics.median(json_ns) / 1e3,
            "median_transport_other_us": statistics.median(
                t - e - j for t, e, j in zip(totals, engine_ns, json_ns)
            ) / 1e3,
            "engine_fraction": engine / total, "http_overhead_ratio": total / engine,
            "http_requests_per_second": n_req * 1e9 / sum(totals),
            "http_sessions_per_second": n_req * sessions * 1e9 / sum(totals)}


def http_attribution(lib, n_req=60, nq=8, D=64, Lp=2048, seed=5) -> dict:
    rng = np.random.default_rng(seed)
    tails = [16] * nq
    Q, Kp, Vp, Kt, Vt = make_case(rng, nq, D, Lp, tails)

    def prepare(query):
        return lambda: grouped_attn(lib, query, Kp, Vp, Kt, Vt, tails, 1.0 / np.sqrt(D))

    return {**_loopback(prepare, Q, n_req, nq), **affinity_provenance(),
            "prefix_len": Lp, "head_dim": D,
            "deferred": "Cool-48T Nodes 2+3 timing deferred post-AutoPilot; no claim on those nodes"}


def prepare_multihead(lib, Q, Kp, Vp, Kt, Vt, tails, threads):
    n_heads, group, dim = Q.shape
    if len(tails) != group:
        raise ValueError("one tail length is required per session")
    lengths = np.asarray(tails, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    out = np.empty_like(Q)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    args = (n_heads, group, dim, threads, p(Q), p(Kp), p(Vp), Kp.shape[1],
            p(Kt), p(Vt), Kt.shape[1], p(offsets), p(lengths), dim ** -0.5, p(out))
    kernel = lib.kvb_grouped_attn_multihead

    def compute():
        rc = kernel(*args)
        if rc:
            raise RuntimeError(f"kvb_grouped_attn_multihead rc={rc}")
        return out

    return compute


def multihead_parity(compute, Q, Kp, Vp, Kt, Vt, tails):
    got = compute()
    ref = np.stack([ref_attn_f64(*head, tails, Q.shape[-1] ** -0.5)
                    for head in zip(Q, Kp, Vp, Kt, Vt)])
    weights = np.random.default_rng(11).standard_normal((512, Q.shape[-1]))
    ref_tokens = np.einsum("hgd,vd->hgv", ref, weights).argmax(axis=-1)
    got_tokens = np.einsum("hgd,vd->hgv", got, weights, dtype=np.float64).argmax(axis=-1)
    error = float(np.abs(got - ref).max())
    match = int(np.count_nonzero(got_tokens == ref_tokens))
    return {"max_abs_err": error, "greedy_match": match, "greedy_total": ref_tokens.size,
            "pass": error <= 1e-5 and match == ref_tokens.size}


def k10temp():
    readings = {}
    for name in sorted(Path("/sys/class/hwmon").glob("hwmon*/name")):
        try:
            if name.read_text().strip() != "k10temp":
                continue
        except OSError:
            continue
        for sensor in sorted(name.parent.glob("temp*_input")):
            try:
                readings[str(sensor)] = int(sensor.read_text()) / 1000
            except (OSError, ValueError):
                continue
    return {"available": bool(readings), "celsius": readings}


def cool48t_sweep(args):
    record = {"task": "KV-BLOOD-SHARED-PREFIX-AND-HYBRID-CKPT-SPEC-1",
              "mode": args.mode, "dry_run": args.dry_run, "threads": args.threads,
              "groups": args.groups, "prefix_len": args.prefix_len, "n_heads": args.n_heads,
              "requests": args.requests, "head_dim": 64, **affinity_provenance()}
    if args.dry_run:
        return record
    record["k10temp_before"] = k10temp()
    record["sweep"] = []
    rng = np.random.default_rng(5)
    dim = record["head_dim"]
    largest = max(args.groups)
    # Reuse the same prefix and leading sessions across the sweep.
    Q, Kp, Vp, Kt, Vt = [
        np.stack(parts) for parts in zip(*(
            make_case(rng, largest, dim, args.prefix_len, [16] * largest)
            for _ in range(args.n_heads)
        ))
    ]
    with tempfile.TemporaryDirectory(prefix="kvb_") as tmp:
        lib = build_lib(Path(tmp))
        for group in args.groups:
            query = np.ascontiguousarray(Q[:, :group])
            tails = [16] * group

            def prepare(q):
                return prepare_multihead(lib, q, Kp, Vp, Kt, Vt, tails, args.threads)

            compute = prepare(query)
            parity = multihead_parity(compute, query, Kp, Vp, Kt, Vt, tails)
            row = {"group": group, "parity": parity}
            record["sweep"].append(row)
            if not parity["pass"]:
                continue
            expected = compute().copy()
            for _ in range(5):
                compute()
            start = time.perf_counter_ns()
            for _ in range(args.requests):
                compute()
            elapsed = time.perf_counter_ns() - start
            rate = args.requests * 1e9 / elapsed
            row.update(engine_requests_per_second=rate, engine_sessions_per_second=rate * group,
                       http_attribution=_loopback(prepare, query, args.requests, group, expected))
    record["k10temp_after"] = k10temp()
    record["max_abs_err"] = max(row["parity"]["max_abs_err"] for row in record["sweep"])
    record["pass"] = all(row["parity"]["pass"] for row in record["sweep"])
    return record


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_out", nargs="?", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("offline", "cool48t"), default="offline")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--groups", default="1,2,4,8")
    parser.add_argument("--prefix-len", type=int, default=2048)
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.out and args.legacy_out:
        parser.error("provide a single output path")
    out = args.out or args.legacy_out
    if args.mode == "offline":
        if args.dry_run:
            parser.error("--dry-run requires --mode cool48t")
        run_all(out)
        return 0
    try:
        args.groups = [int(g) for g in args.groups.split(",")]
    except ValueError:
        parser.error("--groups must be a comma-separated subset of 1,2,4,8")
    if set(args.groups) - {1, 2, 4, 8} or len(set(args.groups)) != len(args.groups):
        parser.error("--groups must contain distinct values from 1,2,4,8")
    if args.threads is None:
        args.threads = len(os.sched_getaffinity(0))
    if min(args.threads, args.prefix_len, args.n_heads, args.requests) < 1:
        parser.error("--threads, --prefix-len, --n-heads and --requests must be positive")
    record = cool48t_sweep(args)
    payload = json.dumps(record, indent=1, sort_keys=True)
    if out:
        out.write_text(payload + "\n")
    else:
        print(payload)
    return 0 if record.get("pass", args.dry_run) else 1


if __name__ == "__main__":
    raise SystemExit(main())
