#!/usr/bin/env python3
"""df2-feat-v1 and df2-speczip-v1: the on-disk contract between df2_feature_dump (C++) and the DFlash2 trainer.

Layout per shard directory (all little-endian, row-major):
  Common:
    tokens.i32         int32 [N]
    final.bf16         bf16  [N, n_embd]            optional, post-norm final hidden (KL arm teacher)
    records.jsonl      {rec, id, tok_off, n_tok, loss_start, n_prompt, n_completion, mode, sampler}
    manifest.json      {format, n_embd, taps, has_final, n_tokens, n_records, prefix_window, feat_dtype, model[, sha256]}

  df2-feat-v1 (uncompressed BF16):
    feats.bf16         bf16  [N, n_taps * n_embd]   taps = layer-INPUT ids (HF target_layer_ids + 1)

  df2-speczip-v1 (SpecZip 16x PCA-RWF compressed):
    feats.sz.bin       uint8 [N, code_bytes_per_token]  fixed-length packed PCA-RWF codes
    feats.sz.esc_mask  uint8 [ceil(N / 8)]              bit-packed escape mask (little-endian)
    feats.sz.esc_idx.i32 int32 [E]                      global row indices of escaped sink tokens
    feats.sz.esc.bf16  uint16 [E, n_taps * n_embd]      exact BF16 rows for escaped tokens
    codec.npz, codec_meta.json                          fitted SpecZipCodec parameters

Record r covers rows [tok_off, tok_off + n_tok). Rows [tok_off, tok_off + loss_start) are the context
window prefix (features only, no loss); rows from loss_start on are the completion (anchors + labels).

CLI:
  prep-requests <in.jsonl> <out.tsv>   JSONL {"id", "prompt_tokens": [...], ["completion_tokens": [...]]} -> dump input
  seal <shard_dir>                     add sha256 of every array to manifest.json
  check <shard_dir>                    validate sizes, offsets and sha256 (exit 1 on any defect)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np

FORMAT = "df2-feat-v1"
FORMAT_SPECZIP = "df2-speczip-v1"
ARRAYS = ("tokens.i32", "feats.bf16", "final.bf16")
SPECZIP_FILES = (
    "tokens.i32",
    "feats.sz.bin",
    "feats.sz.esc_mask",
    "feats.sz.esc_idx.i32",
    "feats.sz.esc.bf16",
    "codec.npz",
    "codec_meta.json",
    "final.bf16",
)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even, identical to f32_to_bf16() in df2_feature_dump.cpp."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = 0x7FC0
    return r


class Shard:
    def __init__(self, d: str):
        self.dir = d
        with open(os.path.join(d, "manifest.json")) as fm:
            self.manifest = json.load(fm)
        fmt = self.manifest.get("format")
        if fmt not in (FORMAT, FORMAT_SPECZIP):
            raise ValueError(f"{d}: format {fmt!r} not in ({FORMAT!r}, {FORMAT_SPECZIP!r})")
        self.format = fmt
        self.is_speczip = (fmt == FORMAT_SPECZIP)
        self.n_embd = int(self.manifest["n_embd"])
        self.taps = list(self.manifest["taps"])
        n = int(self.manifest["n_tokens"])
        w = len(self.taps) * self.n_embd
        self.tokens = (
            np.memmap(os.path.join(d, "tokens.i32"), dtype=np.int32, mode="r", shape=(n,))
            if n else np.zeros(0, np.int32)
        )
        self.feats = None
        self.codec = None
        self.sz_codes = None
        self.sz_esc_mask = None
        self.sz_esc_idx = None
        self.sz_esc_bf16 = None
        if self.is_speczip:
            from speczip_codec import SpecZipCodec

            self.codec = SpecZipCodec.load(d)
            cb = int(self.manifest["code_bytes_per_token"])
            n_esc = int(self.manifest.get("n_escaped", 0))
            n_mask = math.ceil(n / 8)
            self.sz_codes = (
                np.memmap(os.path.join(d, "feats.sz.bin"), dtype=np.uint8, mode="r", shape=(n, cb))
                if n else np.zeros((0, cb), np.uint8)
            )
            self.sz_esc_mask = (
                np.memmap(os.path.join(d, "feats.sz.esc_mask"), dtype=np.uint8, mode="r", shape=(n_mask,))
                if n_mask else np.zeros(0, np.uint8)
            )
            self.sz_esc_idx = (
                np.memmap(os.path.join(d, "feats.sz.esc_idx.i32"), dtype=np.int32, mode="r", shape=(n_esc,))
                if n_esc else np.zeros(0, np.int32)
            )
            self.sz_esc_bf16 = (
                np.memmap(os.path.join(d, "feats.sz.esc.bf16"), dtype=np.uint16, mode="r", shape=(n_esc, w))
                if n_esc else np.zeros((0, w), np.uint16)
            )
        else:
            self.feats = (
                np.memmap(os.path.join(d, "feats.bf16"), dtype=np.uint16, mode="r", shape=(n, w))
                if n else np.zeros((0, w), np.uint16)
            )
        self.final = None
        if self.manifest.get("has_final") and n:
            self.final = np.memmap(os.path.join(d, "final.bf16"), dtype=np.uint16, mode="r", shape=(n, self.n_embd))
        with open(os.path.join(d, "records.jsonl")) as fr:
            self.records = [json.loads(l) for l in fr if l.strip()]

    def _slice_speczip_encoded(self, s: int, e: int):
        from speczip_codec import SpecZipEncoded

        assert self.is_speczip and self.codec is not None
        n_sub = max(0, e - s)
        codes = np.ascontiguousarray(self.sz_codes[s:e])
        esc_idx_all = np.asarray(self.sz_esc_idx)
        if esc_idx_all.size:
            lo = int(np.searchsorted(esc_idx_all, s, side="left"))
            hi = int(np.searchsorted(esc_idx_all, e, side="left"))
            sub_idx = (esc_idx_all[lo:hi] - s).astype(np.int32)
            sub_bf16 = np.ascontiguousarray(self.sz_esc_bf16[lo:hi])
        else:
            sub_idx = np.zeros(0, dtype=np.int32)
            sub_bf16 = np.zeros((0, self.codec.total_dims), dtype=np.uint16)
        esc_bool = np.zeros(n_sub, dtype=np.uint8)
        if sub_idx.size:
            esc_bool[sub_idx] = 1
        esc_mask = np.packbits(esc_bool, bitorder="little")
        return SpecZipEncoded(
            n_tokens=n_sub,
            total_dims=self.codec.total_dims,
            code_bytes_per_token=self.codec.code_bytes_per_token,
            packed_codes=codes,
            escape_mask=esc_mask,
            escaped_indices=sub_idx,
            escaped_bf16=sub_bf16,
            metrics=None,
        )

    def record_speczip(self, i: int) -> dict:
        """Return a record with packed SpecZipEncoded features (zero full-[N, D] materialization)."""
        if not self.is_speczip:
            raise TypeError(f"{self.dir}: shard format is {self.format!r}, not {FORMAT_SPECZIP!r}")
        r = self.records[i]
        s, e = r["tok_off"], r["tok_off"] + r["n_tok"]
        out = {
            "tokens": np.asarray(self.tokens[s:e]),
            "encoded": self._slice_speczip_encoded(s, e),
            "loss_start": r["loss_start"],
            "id": r["id"],
        }
        if self.final is not None:
            out["final"] = bf16_to_f32(np.asarray(self.final[s:e]))
        return out

    def record(self, i: int) -> dict:
        r = self.records[i]
        s, e = r["tok_off"], r["tok_off"] + r["n_tok"]
        if self.is_speczip:
            assert self.codec is not None
            enc = self._slice_speczip_encoded(s, e)
            feats = self.codec.decode(enc)
        else:
            feats = bf16_to_f32(np.asarray(self.feats[s:e]))
        out = {"tokens": np.asarray(self.tokens[s:e]), "feats": feats, "loss_start": r["loss_start"], "id": r["id"]}
        if self.final is not None:
            out["final"] = bf16_to_f32(np.asarray(self.final[s:e]))
        return out


class ShardWriter:
    """Pure-Python writer with the same layout as the C++ tool (used by the smoke test and for re-sharding)."""

    def __init__(self, d: str, n_embd: int, taps: list[int], has_final: bool, prefix_window: int, model: str = "synthetic"):
        os.makedirs(d, exist_ok=True)
        self.d, self.n_embd, self.taps, self.has_final = d, n_embd, list(taps), has_final
        self.prefix_window, self.model = prefix_window, model
        self.ft = open(os.path.join(d, "tokens.i32"), "wb")
        self.ff = open(os.path.join(d, "feats.bf16"), "wb")
        self.fh = open(os.path.join(d, "final.bf16"), "wb") if has_final else None
        self.fr = open(os.path.join(d, "records.jsonl"), "w")
        self.n_tok = self.n_rec = 0

    def add(self, rid: str, tokens: np.ndarray, feats: np.ndarray, loss_start: int, final: np.ndarray | None = None):
        n = len(tokens)
        assert feats.shape == (n, len(self.taps) * self.n_embd), feats.shape
        np.asarray(tokens, dtype=np.int32).tofile(self.ft)
        f32_to_bf16(feats).tofile(self.ff)
        if self.has_final:
            assert final is not None and final.shape == (n, self.n_embd)
            f32_to_bf16(final).tofile(self.fh)
        self.fr.write(json.dumps({"rec": self.n_rec, "id": rid, "tok_off": self.n_tok, "n_tok": n, "loss_start": loss_start,
                                  "n_prompt": loss_start, "n_completion": n - loss_start, "mode": "synthetic", "sampler": {}}) + "\n")
        self.n_tok += n
        self.n_rec += 1

    def close(self):
        for f in (self.ft, self.ff, self.fh, self.fr):
            if f:
                f.close()
        json.dump({"format": FORMAT, "n_embd": self.n_embd, "taps": self.taps, "has_final": self.has_final,
                   "n_tokens": self.n_tok, "n_records": self.n_rec, "prefix_window": self.prefix_window,
                   "feat_dtype": "bf16", "model": self.model}, open(os.path.join(self.d, "manifest.json"), "w"))


class SpecZipShardWriter:
    """Writer for df2-speczip-v1 compressed hidden-state shards with exact reconstruction-error logging."""

    def __init__(
        self,
        d: str,
        n_embd: int,
        taps: list[int],
        codec,
        has_final: bool,
        prefix_window: int,
        model: str = "synthetic",
    ):
        os.makedirs(d, exist_ok=True)
        expected_dim = len(taps) * n_embd
        if codec.total_dims != expected_dim:
            raise ValueError(f"codec total_dims={codec.total_dims} != len(taps)*n_embd={expected_dim}")
        self.d, self.n_embd, self.taps, self.has_final = d, n_embd, list(taps), has_final
        self.codec, self.prefix_window, self.model = codec, prefix_window, model
        self.codec.save(d)
        self.ft = open(os.path.join(d, "tokens.i32"), "wb")
        self.fc = open(os.path.join(d, "feats.sz.bin"), "wb")
        self.fe_idx = open(os.path.join(d, "feats.sz.esc_idx.i32"), "wb")
        self.fe_bf16 = open(os.path.join(d, "feats.sz.esc.bf16"), "wb")
        self.fh = open(os.path.join(d, "final.bf16"), "wb") if has_final else None
        self.fr = open(os.path.join(d, "records.jsonl"), "w")
        self.n_tok = self.n_rec = self.n_esc = 0
        self._esc_bits: list[np.ndarray] = []
        self._err_sq_sum = 0.0
        self._x_sq_sum = 0.0
        self._cos_sum = 0.0
        self._max_abs_err = 0.0

    def add(self, rid: str, tokens: np.ndarray, feats: np.ndarray, loss_start: int, final: np.ndarray | None = None):
        n = len(tokens)
        assert feats.shape == (n, len(self.taps) * self.n_embd), feats.shape
        np.asarray(tokens, dtype=np.int32).tofile(self.ft)
        enc = self.codec.encode(feats, compute_metrics=True)
        enc.packed_codes.tofile(self.fc)
        self._esc_bits.append(enc.escape_bool_mask().astype(np.uint8))
        if enc.escaped_indices.size:
            (enc.escaped_indices.astype(np.int32) + self.n_tok).tofile(self.fe_idx)
            enc.escaped_bf16.tofile(self.fe_bf16)
            self.n_esc += int(enc.escaped_indices.size)
        if enc.metrics is not None and n > 0:
            x_sq = float(np.sum(np.asarray(feats, dtype=np.float64) ** 2))
            self._x_sq_sum += x_sq
            self._err_sq_sum += enc.metrics.nmse * x_sq
            self._cos_sum += enc.metrics.cosine_sim_mean * n
            self._max_abs_err = max(self._max_abs_err, enc.metrics.max_abs_err)
        if self.has_final:
            assert final is not None and final.shape == (n, self.n_embd)
            f32_to_bf16(final).tofile(self.fh)
        self.fr.write(json.dumps({
            "rec": self.n_rec, "id": rid, "tok_off": self.n_tok, "n_tok": n, "loss_start": loss_start,
            "n_prompt": loss_start, "n_completion": n - loss_start, "mode": "speczip", "sampler": {},
        }) + "\n")
        self.n_tok += n
        self.n_rec += 1

    def close(self) -> dict:
        for f in (self.ft, self.fc, self.fe_idx, self.fe_bf16, self.fh, self.fr):
            if f:
                f.close()
        all_esc = np.concatenate(self._esc_bits) if self._esc_bits else np.zeros(0, dtype=np.uint8)
        esc_mask = np.packbits(all_esc, bitorder="little")
        esc_mask.tofile(os.path.join(self.d, "feats.sz.esc_mask"))

        w = len(self.taps) * self.n_embd
        raw_bytes = self.n_tok * w * 2
        comp_bytes = (
            self.n_tok * self.codec.code_bytes_per_token
            + len(esc_mask)
            + self.n_esc * (w * 2 + 4)
        )
        metrics = {
            "raw_bf16_bytes": raw_bytes,
            "compressed_bytes": comp_bytes,
            "compression_ratio": float(raw_bytes) / max(1, comp_bytes),
            "nmse": self._err_sq_sum / max(self._x_sq_sum, 1e-30),
            "cosine_sim_mean": self._cos_sum / max(1, self.n_tok),
            "max_abs_err": self._max_abs_err,
            "escape_count": self.n_esc,
            "escape_frac": float(self.n_esc) / max(1, self.n_tok),
            "coded_dims": self.codec.coded_dims,
            "basis_mode": self.codec.cfg.basis_mode,
            "residual_mean_norm": self.codec.residual_mean_norm,
        }
        manifest = {
            "format": FORMAT_SPECZIP,
            "n_embd": self.n_embd,
            "taps": self.taps,
            "has_final": self.has_final,
            "n_tokens": self.n_tok,
            "n_records": self.n_rec,
            "n_escaped": self.n_esc,
            "code_bytes_per_token": self.codec.code_bytes_per_token,
            "prefix_window": self.prefix_window,
            "feat_dtype": self.codec.FORMAT,
            "model": self.model,
            "speczip_metrics": metrics,
        }
        with open(os.path.join(self.d, "manifest.json"), "w") as fm:
            json.dump(manifest, fm, indent=1)
        return metrics


def compress_shard_to_speczip(src_dir: str, dst_dir: str, codec=None, cfg=None) -> tuple[object, dict]:
    """Convert a df2-feat-v1 shard into a df2-speczip-v1 shard (fits codec on src_dir if codec is None)."""
    from speczip_codec import SpecZipCodec, SpecZipConfig

    src = Shard(src_dir)
    if src.is_speczip:
        raise ValueError(f"{src_dir} is already {FORMAT_SPECZIP}")
    if codec is None:
        all_feats = bf16_to_f32(np.asarray(src.feats))
        codec = SpecZipCodec.fit(all_feats, cfg or SpecZipConfig())
    writer = SpecZipShardWriter(
        dst_dir,
        n_embd=src.n_embd,
        taps=src.taps,
        codec=codec,
        has_final=bool(src.manifest.get("has_final")),
        prefix_window=int(src.manifest.get("prefix_window", 0)),
        model=str(src.manifest.get("model", "synthetic")),
    )
    for i in range(len(src.records)):
        rec = src.record(i)
        writer.add(rec["id"], rec["tokens"], rec["feats"], rec["loss_start"], rec.get("final"))
    metrics = writer.close()
    return codec, metrics


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def seal(d: str) -> None:
    mp = os.path.join(d, "manifest.json")
    with open(mp) as f:
        m = json.load(f)
    names = SPECZIP_FILES if m.get("format") == FORMAT_SPECZIP else ARRAYS
    m["sha256"] = {a: _sha(os.path.join(d, a)) for a in names + ("records.jsonl",) if os.path.exists(os.path.join(d, a))}
    with open(mp, "w") as f:
        json.dump(m, f, indent=1)


def check(d: str) -> list[str]:
    errs = []
    try:
        s = Shard(d)
    except Exception as e:  # noqa: BLE001
        return [f"open: {e}"]
    m, n = s.manifest, int(s.manifest["n_tokens"])
    w = len(s.taps) * s.n_embd
    if s.is_speczip:
        cb = int(m["code_bytes_per_token"])
        n_esc = int(m.get("n_escaped", 0))
        sizes = {
            "tokens.i32": n * 4,
            "feats.sz.bin": n * cb,
            "feats.sz.esc_mask": math.ceil(n / 8),
            "feats.sz.esc_idx.i32": n_esc * 4,
            "feats.sz.esc.bf16": n_esc * w * 2,
        }
        if s.codec is None or s.codec.total_dims != w:
            errs.append(f"codec total_dims mismatch: {None if s.codec is None else s.codec.total_dims} != {w}")
    else:
        sizes = {"tokens.i32": n * 4, "feats.bf16": n * w * 2}
    if m.get("has_final"):
        sizes["final.bf16"] = n * s.n_embd * 2
    for a, want in sizes.items():
        p = os.path.join(d, a)
        if not os.path.exists(p):
            errs.append(f"{a}: missing")
            continue
        got = os.path.getsize(p)
        if got != want:
            errs.append(f"{a}: {got} B != {want} B")
    off = 0
    for r in s.records:
        if r["tok_off"] != off:
            errs.append(f"record {r['rec']}: tok_off {r['tok_off']} != {off}")
        if not 0 <= r["loss_start"] < r["n_tok"]:
            errs.append(f"record {r['rec']}: loss_start {r['loss_start']} outside [0, {r['n_tok']})")
        off = r["tok_off"] + r["n_tok"]
    if off != n:
        errs.append(f"records cover {off} rows, manifest says {n}")
    if len(s.records) != int(m["n_records"]):
        errs.append("n_records mismatch")
    for a, h in (m.get("sha256") or {}).items():
        if _sha(os.path.join(d, a)) != h:
            errs.append(f"{a}: sha256 mismatch")
    return errs


def prep_requests(src: str, dst: str) -> int:
    n = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r["id"]).replace("\t", " ").replace('"', "'")
            cols = [rid, ",".join(map(str, r["prompt_tokens"]))]
            if r.get("completion_tokens"):
                cols.append(",".join(map(str, r["completion_tokens"])))
            fo.write("\t".join(cols) + "\n")
            n += 1
    return n


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "seal":
        seal(argv[1]); return 0
    if len(argv) >= 2 and argv[0] == "check":
        e = check(argv[1]); print("\n".join(e) or "ok"); return 1 if e else 0
    if len(argv) >= 3 and argv[0] == "prep-requests":
        print(prep_requests(argv[1], argv[2]), "requests"); return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
