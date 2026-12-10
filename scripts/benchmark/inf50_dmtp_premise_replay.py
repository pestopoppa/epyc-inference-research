#!/usr/bin/env python3
"""INF50-DMTP-27B-AND-Q38FN-REPLAY-1: offline DMTP-vs-DFlash2 premise audit (CPU, numpy, no target model).

What it does: tensor-level provenance/diff of the released DMTP drafters, converter-compatibility and
window/license gates, and the T1 residual conditioner's spectrum and forward residual.
What it does NOT do: acceptance replay. That needs target taps, target verification and native MTP.

Weights are read by HTTP range request and kept in RAM only. Downloaded files are parsed as data;
no downloaded code is imported or executed.

  nice -n 19 taskset -c 20-23 env HIP_VISIBLE_DEVICES=-1 .venv/bin/python3 \\
      scripts/benchmark/inf50_dmtp_premise_replay.py --cache-dir <dir> --out <receipt.json>
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from pathlib import Path

import numpy as np

REPOS = {
    "dmtp27": ("Piggy12/Qwen3.8-27B-DMTP", "08b5b46dd6371caec248b784c269ea7786492ead", "model.safetensors"),
    "z27": ("z-lab/Qwen3.8-27B-DFlash2", "50307d4c4cde6860d4eee73e2547cd786fe8e8a4", "model.safetensors"),
    "q38fn": ("Piggy12/Qwen3.8-next-120b-dmtp", "99cf86c63a1fc9a7881f45f3c384737c53fb8574",
              "model-00001-of-00001.safetensors"),
    "q4": ("Piggy12/Qwen4-35B-A3B-dmtp", "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe", "model.safetensors"),
}
MODELS = Path("/mnt/raid0/llm/models")
STOCK_GGUF = MODELS / "Qwen3.8-27B-DFlash2-Q8_0.gguf"
TARGET27_GGUF = MODELS / "Qwen3.8-27B-Q8_0.gguf"
Q4_DFLASH_GGUF = MODELS / "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
Q4_TARGET_GGUF = MODELS / "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
Q4_HIDDEN = Path("/mnt/raid0/llm/tmp/qwen4_flashhead_screen_20261208/mtp_hc_head.f32")
LLAMA_CONVERTER = Path("/mnt/raid0/llm/llama.cpp/conversion/qwen.py")
CONDITIONER = "mtp_prefix_conditioner."
LOWRANK_ARCH = "DFlash2T1LowRankResidualDraftModel"
SEED = 20261210


# ---------------------------------------------------------------- tensor mapping
_TOP = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
_LAYER = {
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def hf_to_gguf(name: str) -> str | None:
    """Stock DFlash2 HF name -> GGUF name; None when the stock layout has no mapping."""
    if name in _TOP:
        return _TOP[name]
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if m and m.group(2) in _LAYER:
        return f"blk.{m.group(1)}.{_LAYER[m.group(2)]}"
    return None


def diff_headers(stock: dict, cand: dict) -> dict:
    common = sorted(set(stock) & set(cand))
    return {
        "stock_count": len(stock),
        "cand_count": len(cand),
        "matching": sum(stock[n]["shape"] == cand[n]["shape"] and stock[n]["dtype"] == cand[n]["dtype"]
                        for n in common),
        "shape_or_dtype_mismatch": [n for n in common if (stock[n]["shape"], stock[n]["dtype"])
                                    != (cand[n]["shape"], cand[n]["dtype"])],
        "only_stock": sorted(set(stock) - set(cand)),
        "only_cand": sorted(set(cand) - set(stock)),
    }


def converter_audit(header: dict, config: dict, converter_source: str) -> dict:
    """Would the champion converter accept this DMTP export, and what SWA would it write?"""
    arch = config["architectures"][0]
    registered = [a for block in re.findall(r"ModelBase\.register\(([^)]*)\)", converter_source)
                  for a in re.findall(r'"([^"]+)"', block)]
    emits_swa = bool(config.get("use_sliding_window") and config.get("sliding_window")
                     and config.get("layer_types"))
    return {
        "arch": arch,
        "arch_registered": arch in registered,
        "unmapped_tensors": sorted(n for n in header if hf_to_gguf(n) is None),
        "stock_converter_emits_swa": emits_swa,
        "loads_unmodified": arch in registered and all(hf_to_gguf(n) for n in header),
    }


def validate_lowrank_export(header: dict, config: dict) -> dict:
    """Static contract for DFlash2T1LowRankResidualDraftModel: config fields and conditioner shapes."""
    cfg, h = config["dflash_config"], config["hidden_size"]
    rank = cfg.get("mtp_prefix_rank")
    errors = []
    want = {
        "mtp_t1_residual_type": "low_rank_linear", "mtp_prefix_activation": "none",
        "mtp_prefix_injection": "add_to_t1_input_embedding", "mtp_t1_input_slot": 1,
        "input_layout": ["A", "T1"] + ["MASK"] * 6, "known_prefix_tokens": 2, "block_size": 8,
        "mtp_hidden_index_relative_to_T1": -2, "swa_window_size": 2048,
        "draft_layer_context_windows": [2048] * config["num_hidden_layers"],
        "dflash_proposal_token_count": 6, "mtp_proposal_token_count": 1,
    }
    if config["architectures"] != [LOWRANK_ARCH]:
        errors.append(f"architecture {config['architectures']}")
    errors += [f"{k}={cfg.get(k)!r} != {v!r}" for k, v in want.items() if cfg.get(k) != v]
    for part, shape in (("down", [rank, h]), ("up", [h, rank])):
        got = header.get(f"{CONDITIONER}{part}.weight", {}).get("shape")
        if got != shape:
            errors.append(f"{part}.weight shape {got} != {shape}")
    # Required by sglang-dmtp@b67bb9c normalize_residual_config, a different branch from the card's.
    reference_main_gaps = [k for k in ("block_attention",) if k not in cfg]
    return {"valid": not errors, "errors": errors, "rank": rank,
            "reference_main_missing_fields": reference_main_gaps}


def hidden_norm_encoding(config: dict, stock: np.ndarray, cand: np.ndarray) -> dict:
    """Zero-centered gamma exports store w-1: same name and shape as stock, silently wrong if copied as is."""
    flagged = bool(config.get("hidden_norm_zero_centered_gamma")
                   or config["dflash_config"].get("hidden_norm_zero_centered_gamma"))
    raw = float(np.linalg.norm(cand - stock) / np.linalg.norm(stock))
    plus1 = float(np.linalg.norm(cand + 1 - stock) / np.linalg.norm(stock))
    return {"config_zero_centered": flagged, "rel_l2_as_stored": raw, "rel_l2_after_plus_one": plus1,
            "converter_must_add_one": flagged and plus1 < raw}


# ---------------------------------------------------------------- conditioner math
def rms_normalize(h: np.ndarray, eps: float = 1e-6, weight: np.ndarray | None = None) -> np.ndarray:
    h = np.asarray(h, np.float32)
    out = h / np.sqrt(np.mean(np.square(h), axis=-1, keepdims=True) + eps)
    return out if weight is None else out * weight


def residual(h: np.ndarray, down: np.ndarray, up: np.ndarray, eps: float = 1e-6,
             norm_weight: np.ndarray | None = None) -> np.ndarray:
    """delta = W_up W_down RMS(h); weights in torch Linear layout [out, in]."""
    return (rms_normalize(h, eps, norm_weight) @ down.T) @ up.T


def apply_conditioner(blocks: np.ndarray, h: np.ndarray, down: np.ndarray, up: np.ndarray,
                      eps: float = 1e-6) -> np.ndarray:
    """blocks [B,8,H] = [A,T1,MASK*6]; only slot 1 changes."""
    if blocks.ndim != 3 or blocks.shape[1] != 8 or h.shape != blocks[:, 1].shape:
        raise ValueError("expected blocks [B,8,H] and hidden [B,H]")
    out = np.array(blocks, np.float32, copy=True)
    out[:, 1] += residual(h, down, up, eps)
    return out


def singular_spectrum(down: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Singular values of up@down without forming the H x H product."""
    r_up = np.linalg.qr(np.asarray(up, np.float64), mode="r")
    r_down = np.linalg.qr(np.asarray(down, np.float64).T, mode="r")
    return np.linalg.svd(r_up @ r_down.T, compute_uv=False)


def spectrum_summary(s: np.ndarray) -> dict:
    energy = np.cumsum(s**2) / np.sum(s**2)
    return {
        "rank": int(len(s)), "sigma_max": float(s[0]), "sigma_median": float(np.median(s)),
        "sigma_min": float(s[-1]), "fro": float(np.linalg.norm(s)),
        "stable_rank": float(np.sum(s**2) / s[0] ** 2),
        "k90": int(np.searchsorted(energy, 0.90) + 1), "k99": int(np.searchsorted(energy, 0.99) + 1),
    }


def residual_stats(h: np.ndarray, emb: np.ndarray, down, up, eps, norm_weight=None) -> dict:
    d = residual(h, down, up, eps, norm_weight)
    n = np.linalg.norm(d, axis=-1)
    e = np.linalg.norm(emb, axis=-1)
    ratio = n / e[: len(n)]
    return {"n": int(len(n)), "delta_norm_median": float(np.median(n)), "delta_norm_p95": float(np.quantile(n, .95)),
            "embedding_norm_median": float(np.median(e)), "delta_over_embedding_median": float(np.median(ratio)),
            "delta_over_embedding_p95": float(np.quantile(ratio, .95))}


# ---------------------------------------------------------------- gates and verdict
def window_license_gate(config: dict, stock_config: dict, stock_swa: int | None, tags: list[str],
                        card: str, files: list[str]) -> dict:
    cfg = config["dflash_config"]
    tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    declared = bool(tag or re.search(r"(?im)^#+\s*license", card)
                    or any(f.upper().startswith("LICENSE") for f in files))
    top, runtime = config.get("sliding_window"), cfg.get("swa_window_size")
    return {
        "hf_sliding_window": top, "hf_use_sliding_window": config.get("use_sliding_window"),
        "runtime_swa_window_size": runtime, "stock_hf_sliding_window": stock_config.get("sliding_window"),
        "stock_gguf_sliding_window": stock_swa,
        "window_conflict": top != runtime,
        "required_gguf_sliding_window": runtime,
        "license_declared": declared, "license_tag": tag,
        "license_gate": "PASS" if declared else "BLOCK_UNSTATED",
    }


LAYOUT_DEPENDENCY = {
    "affects": ["COLAB-DF2-BLOCK16-SWEEP-1", "COLAB-SELECTOR-FIT-1"],
    "layout": "dual anchor [A,T1,MASK*(K-2)]; T1 from native MTP; drafter proposes and selector scores T2..K only",
    "consequence": "A selector fit or block-16 sweep on the single-anchor [A,MASK*(K-1)] layout does not carry over; "
                   "fix the layout first. The released drafters are block_size 8.",
}


def verdicts(gate27: dict, audit27: dict, acceptance_run: bool) -> dict:
    blockers27 = []
    if gate27["license_gate"] != "PASS":
        blockers27.append("HF repo states no license: owner clarification required")
    if not acceptance_run:
        blockers27.append("no acceptance replay: DMTP vs native MTP and DFlash2 is unmeasured locally")
    work27 = ([] if audit27["loads_unmodified"] else
              ["converter arch + down/up mapping", "add 1.0 to hidden_norm (zero-centered export)", "write SWA 2048 explicitly", "graph add on T1 row",
               "MTP-first driver [A,T1,MASK*6], hidden from the step that predicted T1", "selector slots T2..T7"])
    return {
        "qwen38_27b_dmtp_minimal_port": {"gate": "HOLD" if blockers27 else "GO", "blockers": blockers27,
                                         "port_work": work27},
        "qwen4_35b_dmtp_graph_port": {
            "gate": "HOLD",
            "blockers": ["new graph: gated-residual HC, attention output gate, MRoPE, post_next_hc_mix taps",
                         "no acceptance replay against gufo DFlash2 and native MTP",
                         "reopen after the 27B premise passes or a Qwen4 shared-prefix replay exists"]},
        "preferred_first": "qwen38_27b (cheaper port), once license is clarified",
    }


# ---------------------------------------------------------------- IO
def _range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read(end - start + 1)
        if r.status != 206 or len(data) != end - start:
            raise OSError(f"range request failed: status {r.status}, {len(data)} bytes")
    return data


class Remote:
    def __init__(self, key: str, cache: Path):
        repo, rev, fname = REPOS[key]
        self.repo, self.rev = repo, rev
        self.url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        path = cache / f"{key}.header.json"
        if not path.exists():
            n = struct.unpack("<Q", _range(self.url, 0, 8))[0]
            hdr = json.loads(_range(self.url, 8, 8 + n))
            hdr.pop("__metadata__", None)
            path.write_text(json.dumps({"header_len": n, "tensors": hdr}))
        meta = json.loads(path.read_text())
        self.base, self.tensors = 8 + meta["header_len"], meta["tensors"]

    def read(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        if t["dtype"] != "BF16":
            raise ValueError(f"{name}: unexpected dtype {t['dtype']}")
        a, b = t["data_offsets"]
        u = np.frombuffer(_range(self.url, self.base + a, self.base + b), "<u2")
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])

    def text(self, fname: str) -> str:
        url = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{fname}"
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read(2_000_000).decode()

    def api(self) -> dict:
        url = f"https://huggingface.co/api/models/{self.repo}/revision/{self.rev}?blobs=true"
        with urllib.request.urlopen(url, timeout=120) as r:
            return json.loads(r.read(2_000_000))


def _l2(a: np.ndarray) -> float:
    return float(np.linalg.norm(a.ravel().astype(np.float64)))


def weight_delta(z: Remote, d: Remote, gguf_path: Path, cache: Path) -> dict:
    """Exact BF16 delta stock->DMTP, plus stock BF16 vs local Q8_0 GGUF (provenance)."""
    import gguf

    done_path = cache / "delta27.json"
    done = json.loads(done_path.read_text()) if done_path.exists() else {}
    local = {t.name: t for t in gguf.GGUFReader(str(gguf_path)).tensors}
    for name in sorted(z.tensors):
        if name in done:
            continue
        a, b = z.read(name), d.read(name)
        t = local[hf_to_gguf(name)]
        q = gguf.quants.dequantize(t.data, t.tensor_type) if t.tensor_type.name != "BF16" else None
        q = np.asarray(q, np.float32).ravel()
        na, nb = _l2(a), _l2(b)
        done[name] = {
            "stock_norm": na, "delta_norm": _l2(b - a), "rel": _l2(b - a) / na,
            "cos": float(np.dot(a.ravel().astype(np.float64), b.ravel()) / (na * nb)),
            "identical": bool(np.array_equal(a, b)), "gguf_vs_stock_rel": _l2(q - a.ravel()) / na,
        }
        done_path.write_text(json.dumps(done))
        print(f"delta {name}: rel={done[name]['rel']:.4g} gguf={done[name]['gguf_vs_stock_rel']:.4g}", flush=True)
    return done


def summarize_delta(per: dict) -> dict:
    vals = list(per.values())
    num = sum(v["delta_norm"] ** 2 for v in vals) ** 0.5
    den = sum(v["stock_norm"] ** 2 for v in vals) ** 0.5
    top = sorted(per, key=lambda n: -per[n]["rel"])
    return {
        "tensors": len(per), "identical": sum(v["identical"] for v in vals),
        "global_delta_l2": num, "global_rel_l2": num / den,
        "rel_median": float(np.median([v["rel"] for v in vals])), "cos_min": min(v["cos"] for v in vals),
        "gguf_vs_stock_rel_max": max(v["gguf_vs_stock_rel"] for v in vals),
        "per_tensor": {n: [float(f"{per[n]['rel']:.4g}"), float(f"{per[n]['cos']:.7g}")] for n in top},
        "per_tensor_columns": ["rel_l2", "cosine"],
    }


def embedding_rows(path: Path, ids: np.ndarray) -> np.ndarray:
    import gguf

    shards = sorted(path.parent.glob(re.sub(r"\d{5}-of-", "*-of-", path.name)))
    t = next((t for p in shards for t in gguf.GGUFReader(str(p)).tensors if t.name == "token_embd.weight"), None)
    if t is None:
        raise ValueError(f"{path}: no token_embd.weight in {len(shards)} shard(s)")
    rows = t.data[ids]
    if t.tensor_type.name in ("F32", "F16"):
        return np.asarray(rows, np.float32)
    return np.asarray(gguf.quants.dequantize(rows, t.tensor_type), np.float32)


def gguf_meta(path: Path) -> dict:
    import gguf

    r = gguf.GGUFReader(str(path))
    out = {k: f.contents() for k, f in r.fields.items() if k.startswith("dflash.") or k == "general.license"}
    out["tensor_count"] = len(r.tensors)
    return out


def run(cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    rem = {k: Remote(k, cache) for k in REPOS}
    configs = {k: json.loads(r.text("config.json")) for k, r in rem.items()}
    apis = {k: r.api() for k, r in rem.items()}
    cards = {k: r.text("README.md") for k, r in rem.items()}
    d, z, cfg = rem["dmtp27"], rem["z27"], configs["dmtp27"]
    rng = np.random.default_rng(SEED)

    provenance = {}
    for k, r in rem.items():
        files = {s["rfilename"]: s for s in apis[k]["siblings"]}
        st = files[REPOS[k][2]]
        tags = apis[k]["tags"]
        provenance[k] = {
            "repo": r.repo, "revision": r.rev, "bytes": st["size"], "sha256_hf_lfs": st.get("lfs", {}).get("sha256"),
            "license": next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None),
            "tensors": len(r.tensors), "arch": configs[k]["architectures"][0],
        }

    stock_gguf = gguf_meta(STOCK_GGUF)
    gate = window_license_gate(cfg, configs["z27"], stock_gguf.get("dflash.attention.sliding_window"),
                               apis["dmtp27"]["tags"], cards["dmtp27"],
                               [s["rfilename"] for s in apis["dmtp27"]["siblings"]])
    audit = converter_audit(d.tensors, cfg, LLAMA_CONVERTER.read_text())
    contract = validate_lowrank_export(d.tensors, cfg)
    tap_parity = [i + 1 for i in cfg["dflash_config"]["target_layer_ids"]] == list(stock_gguf["dflash.target_layers"])
    delta = summarize_delta(weight_delta(z, d, STOCK_GGUF, cache))

    hn = hidden_norm_encoding(cfg, z.read("hidden_norm.weight"), d.read("hidden_norm.weight"))
    if hn["converter_must_add_one"]:
        sq = delta["global_delta_l2"] ** 2
        raw = json.loads((cache / "delta27.json").read_text())
        stock_sq = sum(v["stock_norm"] ** 2 for v in raw.values())
        norm = raw["hidden_norm.weight"]["stock_norm"]
        sq += norm**2 * (hn["rel_l2_after_plus_one"] ** 2 - hn["rel_l2_as_stored"] ** 2)
        delta["global_rel_l2_hidden_norm_decoded"] = float((sq / stock_sq) ** 0.5)

    # 27B conditioner. No captured 27B (5120-wide) MTP hidden exists, so both direction sets are stand-ins.
    down, up = d.read(CONDITIONER + "down.weight"), d.read(CONDITIONER + "up.weight")
    eps, h = cfg["dflash_config"]["mtp_prefix_eps"], cfg["hidden_size"]
    spec = spectrum_summary(singular_spectrum(down, up))
    emb = embedding_rows(TARGET27_GGUF, rng.choice(200_000, 512, replace=False))
    proxy = embedding_rows(TARGET27_GGUF, rng.choice(200_000, 512, replace=False))
    cond27 = {
        "spectrum": spec, "down_fro": _l2(down), "up_fro": _l2(up),
        "residual_bound_sigma_max_sqrt_h": spec["sigma_max"] * h**0.5,
        "synthetic_isotropic_hidden": residual_stats(rng.standard_normal((512, h), np.float32), emb, down, up, eps),
        "proxy_27b_token_embedding_directions_NOT_hidden_states": residual_stats(proxy, emb, down, up, eps),
        "embedding_source": "Qwen3.8-27B-Q8_0 token_embd, 512 random rows",
    }

    # Qwen4 conditioner on real captured hidden states.
    q4 = rem["q4"]
    qn, qd, qu = (q4.read(CONDITIONER + n + ".weight") for n in ("norm", "down_proj", "proj"))
    qh = configs["q4"]["hidden_size"]
    raw = np.memmap(Q4_HIDDEN, np.float32, "r").reshape(-1, qh)
    qemb = embedding_rows(Q4_TARGET_GGUF, rng.choice(200_000, len(raw), replace=True))
    cond4 = {
        "spectrum": spectrum_summary(singular_spectrum(qd, qu)),
        "captured_qwen4_mtp_head_input_hidden": residual_stats(
            np.asarray(raw), qemb, qd, qu, configs["q4"]["dflash_config"]["mtp_t1_residual_eps"], qn),
        "caveat": "real llama.cpp MTP hidden dump (2026-12-08); its step alignment to T1 was not checked; "
                  "embedding rows are random, not the actual T1",
    }

    q4c = configs["q4"]
    gufo = gguf_meta(Q4_DFLASH_GGUF)
    qdc = q4c["dflash_config"]
    qwen4_delta = {
        "dmtp": {"ffn": q4c["intermediate_size"], "head_dim": q4c["head_dim"], "taps_hf": qdc["target_layer_ids"],
                 "feature": qdc["feature_source"], "hc": qdc["hc_method"], "output_gate": qdc["use_attn_output_gate"],
                 "mrope": qdc["mrope_section"], "layer_types": q4c["layer_types"], "window": qdc["swa_window_size"],
                 "tensors": len(q4.tensors)},
        "our_gufo_dflash2": {"ffn": gufo["dflash.feed_forward_length"], "head_dim": gufo["dflash.attention.key_length"],
                             "taps_gguf": list(gufo["dflash.target_layers"]), "tensors": gufo["tensor_count"],
                             "window": gufo.get("dflash.attention.sliding_window")},
        "zero_centered_gamma": qdc["zero_centered_gamma"],
        "hc_tensors": sum("hc" in n for n in q4.tensors),
        "output_gate_tensors": sum("output_gate" in n for n in q4.tensors),
        "unmapped_by_stock_dflash2_layout": sum(hf_to_gguf(n) is None for n in q4.tensors),
    }
    q38 = configs["q38fn"]
    q38fn = {
        "hidden": q38["hidden_size"], "taps": q38["dflash_config"]["target_layer_ids"],
        "conditioner": {n: v["shape"] for n, v in rem["q38fn"].tensors.items() if n.startswith(CONDITIONER)},
        "conditioner_form": "E(T1) + linear_fc(cat(RMS(E_T1), RMS(h)))",
        "sliding_window_hf": q38["sliding_window"], "swa_window_size": q38["dflash_config"]["swa_window_size"],
        "dflash_proposals": q38["dflash_config"]["dflash_proposal_token_count"],
        "forward_replay": "not run (no 2560-wide MTP hidden captured); header and config audit only",
    }

    return {
        "id": "INF50-DMTP-27B-AND-Q38FN-REPLAY-1", "date": "2026-12-10", "gpu_used": False, "seed": SEED,
        "acceptance_replay": {
            "run": False, "per_prefix_acceptance_lengths": None,
            "why": "needs target taps, target verification and native-MTP proposals on shared prefixes; "
                   "no 27B/120B target forward was allowed and no such captures exist",
        },
        "provenance": provenance, "stock_gguf": {k: v for k, v in stock_gguf.items()},
        "tensor_diff_27b": diff_headers(z.tensors, d.tensors), "weight_delta_27b": delta,
        "tap_parity_hf_plus_1": tap_parity, "hidden_norm_encoding_27b": hn, "converter_audit_27b": audit, "lowrank_contract_27b": contract,
        "window_license_gate_27b": gate, "conditioner_27b": cond27, "conditioner_qwen4": cond4,
        "qwen4_graph_delta": qwen4_delta, "q38fn": q38fn, "layout_dependency": LAYOUT_DEPENDENCY,
        "verdict": verdicts(gate, audit, acceptance_run=False),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    receipt = run(a.cache_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=1, default=lambda o: o.item()) + "\n")
    print(json.dumps(receipt["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
