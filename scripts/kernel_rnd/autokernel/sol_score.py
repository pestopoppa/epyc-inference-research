#!/usr/bin/env python3
"""AKX-SOLSCORE-1: descriptive, bounded gap-closed column for keep-gate reports.

    S = 1 / (1 + (Tk - Tsol) / (Tb - Tsol))        0 < S <= 1, S = 1/2 at the baseline, 1 at SOL

* ``Tb``   per-token time of the champion ANCHOR arm (1 / anchor tok/s).
* ``Tk``   per-token time of the keep candidate (1 / candidate tok/s).
* ``Tsol`` speed-of-light per-token time: weight bytes read per token (from GGUF per-tensor
           bytes; routed-expert tensors count only ``n_expert_used / n_expert`` of their
           bytes; ``token_embd`` counts one row) over a MEASURED achievable bandwidth.

DESCRIPTIVE ONLY. The column never enters a promotion number, a keep decision or a gate; it is
computed from receipts already recorded. Weights-only bytes make Tsol a lower bound on the
true floor (no KV/activation traffic) and, for speculative serving, the per-token Tsol ignores
accepted-draft amortisation, so ``Tk < Tsol`` is possible: that is reported as ``BOUND-AUDIT``
(the bound, the bandwidth or the byte count is wrong - never a "better than SOL" claim) and S
is withheld. The Tb <= Tsol case (baseline already at/below the bound) is ``BOUND-AUDIT`` too.

Usage::

    sol_score.py retro [--campaigns /mnt/raid0/llm/autokernel/campaigns] [--census CENSUS.json]
                       [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import struct
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA = "epyc.autokernel.sol_score.v1"
OK, BOUND_AUDIT, INDETERMINATE = "OK", "BOUND-AUDIT", "INDETERMINATE"
DEFAULT_CENSUS = Path(__file__).resolve().parent / "loop" / "census" / "mi210_bandwidth_census.json"

# Post-2026-11-29 E22 DDR5-5600 + MI210 measured achievable bandwidths (GB/s).
E22_BANDWIDTHS_GBPS: dict[str, float] = {
    "gpu": 1200.0,
    "cpu-24t": 124.8,
    "cpu-48t": 248.8,
    "cpu-96t": 539.3,
    "cpu-96t-interleave": 485.9,
}

# ggml type id -> (elements per block, bytes per block)
GGML_BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),
    39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18),
}


class GgufError(ValueError):
    pass


# ------------------------------------------------------------------ GGUF header reader
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
           11: "<q", 12: "<d"}


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def take(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise GgufError("truncated GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 24:
            raise GgufError("implausible string length")
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _SCALAR:
            fmt = _SCALAR[vtype]
            return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype, n = self.u32(), self.u64()
            if n > 1 << 28:
                raise GgufError("implausible array length")
            if etype in _SCALAR:  # skip scalar arrays in one read
                self.take(struct.calcsize(_SCALAR[etype]) * n)
                return None
            return [self.value(etype) for _ in range(n)] if etype == 8 else None
        raise GgufError(f"unknown GGUF value type {vtype}")


def read_gguf_header(path: str | Path) -> dict[str, Any]:
    """``{"metadata": {...scalar/str...}, "tensors": [(name, dims, ggml_type)]}``; header only."""
    with open(path, "rb") as fh:
        r = _Reader(fh)
        if r.take(4) != b"GGUF":
            raise GgufError("not a GGUF file")
        version = r.u32()
        if version not in (2, 3):
            raise GgufError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = r.u64(), r.u64()
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            val = r.value(r.u32())
            if val is not None:
                meta[key] = val
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = tuple(r.u64() for _ in range(nd))
            ttype = r.u32()
            r.u64()  # data offset
            tensors.append((name, dims, ttype))
    return {"metadata": meta, "tensors": tensors}


def read_gguf_header_sharded(path: str | Path) -> dict[str, Any]:
    """Like ``read_gguf_header`` but merges ``-0000K-of-0000N.gguf`` shards (metadata from the
    first shard that has any, tensors from all)."""
    import re
    path = Path(path)
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return read_gguf_header(path)
    total = int(m.group(3))
    merged: dict[str, Any] = {"metadata": {}, "tensors": []}
    for i in range(1, total + 1):
        shard = path.with_name(f"{m.group(1)}-{i:05d}-of-{total:05d}.gguf")
        h = read_gguf_header(shard)
        for k, v in h["metadata"].items():
            merged["metadata"].setdefault(k, v)
        merged["tensors"].extend(h["tensors"])
    return merged


def tensor_bytes(dims: Sequence[int], ggml_type: int) -> int:
    if ggml_type not in GGML_BLOCK:
        raise GgufError(f"unknown ggml type {ggml_type}")
    elems, size = GGML_BLOCK[ggml_type]
    n = math.prod(dims) if dims else 1
    if n % elems:
        raise GgufError("tensor element count not a multiple of the block size")
    return n // elems * size


def _meta_suffix(meta: Mapping[str, Any], *suffixes: str) -> int | None:
    vals = [v for k, v in meta.items() if k.endswith(suffixes) and isinstance(v, int)]
    return vals[0] if len(set(vals)) == 1 else None


def active_bytes_per_token(header: Mapping[str, Any]) -> dict[str, Any]:
    """Weight bytes read per decoded token. Routed-expert tensors (``*_exps``) are scaled by
    ``expert_used_count / expert_count``; lookup tables (``token_embd``, ``engram_embd``) count one row per token (a lower bound); everything else full."""
    meta = header["metadata"]
    n_exp = _meta_suffix(meta, ".expert_count", ".n_routed_experts", ".num_local_experts")
    n_used = _meta_suffix(meta, ".expert_used_count", ".num_experts_per_tok", ".n_expert_used")
    total = active = 0.0
    moe_scaled = 0
    for name, dims, ttype in header["tensors"]:
        b = tensor_bytes(dims, ttype)
        total += b
        if "_exps" in name and n_exp and n_used and len(dims) >= 3 and dims[-1] == n_exp:
            active += b * n_used / n_exp
            moe_scaled += 1
        elif ("embd" in name.split(".")[0] or "embd" in name or "engram" in name) \
                and len(dims) >= 2 and name.endswith(".weight") and "norm" not in name:
            active += b / dims[-1]
        else:
            active += b
    return {"total_bytes": int(total), "active_bytes": active, "expert_count": n_exp,
            "expert_used_count": n_used, "moe_tensors_scaled": moe_scaled}


# ------------------------------------------------------------------------------ S column
def tsol_seconds(active_bytes: float, bandwidth_gbps: float) -> float:
    if not (active_bytes > 0 and bandwidth_gbps > 0):
        raise ValueError("active_bytes and bandwidth_gbps must be positive")
    return active_bytes / (bandwidth_gbps * 1e9)


def gap_closed(tk: float, tb: float, tsol: float) -> dict[str, Any]:
    """Descriptive S for one (Tk, Tb, Tsol); never raises on physical nonsense, it audits."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (tk, tb, tsol)):
        return {"status": INDETERMINATE, "S": None, "reason": "non-positive or non-finite time"}
    if tb <= tsol:
        return {"status": BOUND_AUDIT, "S": None,
                "reason": "baseline anchor at or below the speed-of-light bound (Tb <= Tsol)"}
    if tk < tsol:
        return {"status": BOUND_AUDIT, "S": None,
                "reason": "candidate faster than the bound (Tk < Tsol): bound, bandwidth or bytes wrong"}
    return {"status": OK, "S": 1.0 / (1.0 + (tk - tsol) / (tb - tsol)), "reason": None}


def residency_tag(*, ngl: int | None, device_none: bool, vram_bytes: int | None,
                  resident_floor_bytes: int = 1 << 30) -> str:
    """Per-graph residency tag: GPU-RESIDENT, CPU-RESIDENT, HYBRID or UNKNOWN."""
    if ngl is None:
        return "UNKNOWN"
    if device_none or ngl == 0:
        return "HYBRID" if (vram_bytes or 0) > resident_floor_bytes else "CPU-RESIDENT"
    return "GPU-RESIDENT" if (vram_bytes or 0) > resident_floor_bytes else "HYBRID"


def with_sol_column(report_row: Mapping[str, Any], *, tsol: float | None, residency: str,
                    ) -> dict[str, Any]:
    """Add the descriptive column to a keep-gate report row carrying ``anchor_tok_s`` and
    ``candidate_tok_s``. The input row is not modified and no existing field is overwritten."""
    row = dict(report_row)
    a, c = row.get("anchor_tok_s"), row.get("candidate_tok_s")
    if tsol is None or not (a and c):
        res = {"status": INDETERMINATE, "S": None, "reason": "missing tok/s or Tsol"}
    else:
        res = gap_closed(1.0 / c, 1.0 / a, tsol)
    row["sol_gap_closed"] = {"schema": SCHEMA, "authority": "descriptive_only",
                             "promotion_input": False, "residency": residency,
                             "tsol_s": tsol, **res}
    return row


# ------------------------------------------------------------------------ retro ledger
def rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return None if sxx == 0 or syy == 0 else sxy / math.sqrt(sxx * syy)


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Exact Kendall's tau-b rank correlation with tie correction (n >= 3)."""
    n = len(x)
    if n != len(y) or n < 3:
        return None
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return None if denom == 0 else (concordant - discordant) / denom


def compute_rank_correlations(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Spearman rho and Kendall tau-b of S against effect_pct and percent-vs-floor."""
    scored = [r for r in rows if r["sol_gap_closed"]["status"] == OK]
    out: dict[str, Any] = {"n_scored": len(scored)}
    if len(scored) >= 3:
        s_vals = [r["sol_gap_closed"]["S"] for r in scored]
        eff_vals = [r["effect_pct"] for r in scored]
        out["spearman_S_vs_effect_pct"] = spearman(s_vals, eff_vals)
        out["kendall_S_vs_effect_pct"] = kendall_tau_b(s_vals, eff_vals)
        nf = [
            (r["sol_gap_closed"]["S"], r["effect_pct"] / r["noise_floor_pct"])
            for r in scored
            if r.get("noise_floor_pct") and r["noise_floor_pct"] > 0
        ]
        out["n_with_floor"] = len(nf)
        if len(nf) >= 3:
            sx, py = zip(*nf)
            out["spearman_S_vs_effect_over_noise_floor"] = spearman(sx, py)
            out["kendall_S_vs_effect_over_noise_floor"] = kendall_tau_b(sx, py)
    return out


def load_bandwidths(census_path: str | Path = DEFAULT_CENSUS) -> dict[str, float]:
    """Measured achievable GB/s from the (read-only) bandwidth census."""
    c = json.loads(Path(census_path).read_text())
    cpu = c["cpu"]["ceiling_gbps"]
    out = {
        "gpu": float(c["ceiling_gbps"]),
        "cpu-48t": float(cpu["half-48t"]),
        "cpu-24t": float(cpu["quarter-24t"]),
    }
    if "target_gbps" in c:
        out["gpu-target"] = float(c["target_gbps"])
    if "full-host" in cpu:
        out["cpu-96t"] = float(cpu["full-host"])
    return out


def _flag(argv: Sequence[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def kept_rows(db_path: str | Path) -> Iterable[dict[str, Any]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        for attempt_id, eff, payload in con.execute(
                "select attempt_id, effect_fraction, payload from experiments where status='kept'"):
            yield {"attempt_id": attempt_id, "effect_fraction": eff, "payload": json.loads(payload)}
    finally:
        con.close()


def _median_samples(samples: Any) -> float | None:
    if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)) and samples:
        nums = [float(v) for v in samples if isinstance(v, (int, float)) and math.isfinite(v)]
        if nums:
            return statistics.median(nums)
    return None


def _resolve_active_bytes(model: str | None, header_cache: dict[str, Any],
                          proxy_models: Mapping[str, str] | None = None,
                          source_tag: str = "anchor_gguf") -> tuple[dict[str, Any], str]:
    if not model:
        raise GgufError("missing model path")
    source = model
    tag = source_tag
    if proxy_models and model in proxy_models and not Path(model).exists():
        source = proxy_models[model]
        tag = f"proxy_gguf:{source}"
    if source not in header_cache:
        header_cache[source] = active_bytes_per_token(read_gguf_header_sharded(source))
    return header_cache[source], tag


def score_kept_row(row: Mapping[str, Any], bw: Mapping[str, float],
                   header_cache: dict[str, Any],
                   proxy_models: Mapping[str, str] | None = None,
                   model_resolver: Callable[[Mapping[str, Any]], tuple[str | None, str]] | None = None,
                   ) -> dict[str, Any]:
    p = row["payload"]
    cmp = p.get("comparison") or {}
    arm = ((p.get("research_scope") or {}).get("recipe") or {}).get("original_serving_arms", {}).get("anchor", {})
    argv = arm.get("argv") or []
    model, backend = _flag(argv, "-m"), arm.get("backend")
    threads = int(_flag(argv, "-t") or 0)
    ngl = _flag(argv, "-ngl")
    res_block = cmp.get("residency") or {}
    vram = res_block.get("median_vram_bytes")
    if vram is None:
        vram = res_block.get("peak_vram_bytes")
    is_gpu_telemetry = bool(res_block.get("peak_kfd_processes") or res_block.get("sclk_max_mhz"))
    if backend is None and is_gpu_telemetry:
        backend = "hip"
    anchor_tok_s = cmp.get("anchor_tok_s")
    if anchor_tok_s is None:
        anchor_tok_s = _median_samples(cmp.get("anchor_samples"))
    candidate_tok_s = cmp.get("candidate_tok_s")
    if candidate_tok_s is None:
        candidate_tok_s = _median_samples(cmp.get("candidate_samples"))
    residency = residency_tag(
        ngl=None if ngl is None else int(ngl),
        device_none=_flag(argv, "--device") == "none",
        vram_bytes=vram,
    )
    if residency == "UNKNOWN" and is_gpu_telemetry and (vram or 0) > (1 << 30):
        residency = "GPU-RESIDENT"
    bytes_source_tag = "anchor_gguf"
    if not model and model_resolver is not None:
        model, bytes_source_tag = model_resolver(row)
    out: dict[str, Any] = {
        "attempt_id": row["attempt_id"],
        "mechanism_id": p.get("mechanism_id"),
        "surface": cmp.get("surface") or p.get("target_surface"),
        "backend": backend,
        "model": model,
        "effect_pct": (row["effect_fraction"] or 0) * 100.0,
        "noise_floor_pct": cmp.get("noise_floor_pct"),
        "anchor_tok_s": anchor_tok_s,
        "candidate_tok_s": candidate_tok_s,
        "residency": residency,
    }
    try:
        hb, tag = _resolve_active_bytes(model, header_cache, proxy_models, bytes_source_tag)
        out["bytes_source"] = tag
        if backend and backend != "cpu":
            key = "gpu"
        elif threads >= 96 and "cpu-96t" in bw:
            key = "cpu-96t"
        elif threads >= 48:
            key = "cpu-48t"
        else:
            key = "cpu-24t"
        tsol = tsol_seconds(hb["active_bytes"], bw[key])
        out.update(active_bytes=hb["active_bytes"], bandwidth_gbps=bw[key], bandwidth_key=key)
    except (OSError, GgufError, KeyError, TypeError, ValueError) as exc:
        tsol = None
        out["tsol_error"] = f"{type(exc).__name__}: {exc}"
    return with_sol_column(out, tsol=tsol, residency=out["residency"])


def score_external_keep_row(entry: Mapping[str, Any], bw: Mapping[str, float],
                            header_cache: dict[str, Any],
                            proxy_models: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Score a verified campaign keep receipt (e.g. C25/C26 CPU or GPU keep) with the
    exact same GGUF active-byte Tsol and descriptive-only S column."""
    anchor_tok_s = entry.get("anchor_tok_s")
    candidate_tok_s = entry.get("candidate_tok_s")
    eff_pct = entry.get("effect_pct")
    if eff_pct is None and anchor_tok_s and candidate_tok_s:
        eff_pct = (candidate_tok_s / anchor_tok_s - 1.0) * 100.0
    out: dict[str, Any] = {
        "attempt_id": entry["attempt_id"],
        "campaign": entry.get("campaign", "external"),
        "era": entry.get("era"),
        "mechanism_id": entry.get("mechanism_id"),
        "surface": entry.get("surface"),
        "backend": entry.get("backend"),
        "model": entry.get("model"),
        "effect_pct": eff_pct,
        "noise_floor_pct": entry.get("noise_floor_pct"),
        "anchor_tok_s": anchor_tok_s,
        "candidate_tok_s": candidate_tok_s,
        "residency": entry.get("residency", "UNKNOWN"),
        "receipt_ref": entry.get("receipt_ref"),
        "commit": entry.get("commit"),
        "speculative_decode": bool(entry.get("speculative_decode", False)),
    }
    try:
        hb, tag = _resolve_active_bytes(
            entry.get("model"), header_cache, proxy_models,
            entry.get("bytes_source", "anchor_gguf"),
        )
        out["bytes_source"] = tag
        bw_key = entry.get("bandwidth_key")
        bw_gbps = entry.get("bandwidth_gbps")
        if bw_gbps is None:
            bw_gbps = bw[bw_key]
        tsol = tsol_seconds(hb["active_bytes"], float(bw_gbps))
        out.update(active_bytes=hb["active_bytes"], bandwidth_gbps=float(bw_gbps),
                   bandwidth_key=bw_key)
    except (OSError, GgufError, KeyError, TypeError, ValueError) as exc:
        tsol = None
        out["tsol_error"] = f"{type(exc).__name__}: {exc}"
    return with_sol_column(out, tsol=tsol, residency=out["residency"])


def retro(campaigns: str | Path = "/mnt/raid0/llm/autokernel/campaigns",
          census: str | Path = DEFAULT_CENSUS,
          proxy_models: Mapping[str, str] | None = None,
          *,
          extra_stores: Sequence[tuple[str, str | Path]] = (),
          extra_rows: Sequence[Mapping[str, Any]] = (),
          bw_overrides: Mapping[str, float] | None = None,
          model_resolver: Callable[[Mapping[str, Any]], tuple[str | None, str]] | None = None,
          ) -> dict[str, Any]:
    bw = load_bandwidths(census)
    if bw_overrides:
        bw = {**bw, **bw_overrides}
    cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    devices: dict[str, int] = {}
    seen_dbs: set[Path] = set()
    db_list: list[tuple[str, Path]] = []
    for db in sorted(Path(campaigns).glob("*/store/experiments.db")):
        db_list.append((db.parent.parent.name, db))
        seen_dbs.add(db.resolve())
    for label, raw_db in extra_stores:
        p = Path(raw_db)
        if p.exists() and p.resolve() not in seen_dbs:
            db_list.append((label, p))
            seen_dbs.add(p.resolve())
    for label, db in db_list:
        try:
            for r in kept_rows(db):
                s = score_kept_row(r, bw, cache, proxy_models, model_resolver=model_resolver)
                s["campaign"] = label
                rows.append(s)
        except sqlite3.Error:
            continue
    for entry in extra_rows:
        rows.append(score_external_keep_row(entry, bw, cache, proxy_models))
    by_dev_rows: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        dev = "gpu" if r.get("backend") and r["backend"] != "cpu" else "cpu"
        devices[dev] = devices.get(dev, 0) + 1
        by_dev_rows.setdefault(dev, []).append(r)
    scored = [r for r in rows if r["sol_gap_closed"]["status"] == OK]
    overall_corr = compute_rank_correlations(rows)
    corr = {k: v for k, v in overall_corr.items() if k not in ("n_scored", "n_with_floor")}
    by_device_corr = {
        dev: compute_rank_correlations(drows) for dev, drows in sorted(by_dev_rows.items())
    }
    by_device_status = {
        dev: {k: sum(r["sol_gap_closed"]["status"] == k for r in drows)
              for k in (OK, BOUND_AUDIT, INDETERMINATE)}
        for dev, drows in sorted(by_dev_rows.items())
    }
    return {
        "schema": SCHEMA,
        "authority": "descriptive_only",
        "promotion_input": False,
        "keep_rows": len(rows),
        "by_device": devices,
        "by_device_status": by_device_status,
        "status_counts": {k: sum(r["sol_gap_closed"]["status"] == k for r in rows)
                          for k in (OK, BOUND_AUDIT, INDETERMINATE)},
        "n_scored": len(scored),
        "rank_correlation": corr,
        "by_device_rank_correlation": by_device_corr,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retro")
    r.add_argument("--campaigns", default="/mnt/raid0/llm/autokernel/campaigns")
    r.add_argument("--census", default=str(DEFAULT_CENSUS))
    r.add_argument("--json", type=Path)
    r.add_argument("--proxy-model", action="append", default=[], metavar="OLD=NEW",
                   help="use NEW GGUF bytes when the anchor GGUF OLD no longer exists (tagged)")
    a = ap.parse_args(argv)
    doc = retro(a.campaigns, a.census, dict(x.split("=", 1) for x in a.proxy_model))
    if a.json:
        a.json.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
