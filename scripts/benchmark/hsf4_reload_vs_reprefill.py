#!/usr/bin/env python3
"""HSF-4: KV reload vs re-prefill crossover per served model (zero inference, read-only).

Architecture comes from GGUF headers/tensor shapes, the lineup from the model registry,
append lengths from llama-server logs (per server) and dispatch/serving_call JSONL (per role).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ORCH = Path("/mnt/raid0/llm/epyc-orchestrator")
GGUF_PY = Path("/mnt/raid0/llm/llama.cpp/gguf-py")
OUT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261207/HSF-4-RELOAD-VS-REPREFILL.json"
SCHEMA = "epyc.hsf4_reload_vs_reprefill.v1"
CUTS = (1024, 2048, 4096, 8192, 16384, 65536)
CUT_MECHANISM = {
    1024: "prefill_compute_hol",
    2048: "intermediate",
    4096: "intermediate",
    8192: "kv_reservation",
    16384: "kv_reservation",
    65536: "long_context_tail",
}
BYTES_PER_ELEM = {"fp16": 2.0, "q8_0": 34 / 32}
BANDWIDTH_GBPS = {
    "mi210_h2d": (28.9, "measured plateau (HSF-4 box)"),
    "zen5_dram_copy": (180.0, "ASSUMED 48T copy band, not measured here (--dram-gbps)"),
    "cache_ram_save_inclusive": (
        7.14,
        "historical save-inclusive medians 6.54-7.64 (HSF-4 2026-11-19); not pure copy/restore",
    ),
}
# Decode (not prefill) tok/s, np=1, production recipe: the only full-vs-half pair found.
RHO_Q36 = {
    "value": 40.51 / 25.30,
    "basis": "decode_tok_s_proxy_not_prefill",
    "source": "epyc-inference-research/data/numa_placement/20260730-P-BENCH-PLACEMENT-1/"
    "shapes_prodopt_results.txt (q35 full 40.51 / half 25.30, np=1)",
}
RHO_ROLES = ("frontdoor", "worker", "worker_general", "worker_explore", "worker_math",
             "worker_summarize", "toolrunner")
PORT_ROLES = {
    8070: ["frontdoor", *RHO_ROLES[1:]],
    8083: ["architect_critic", "coder_escalation", "ingest_long_context"],
    8074: ["architect_general"],
    8086: ["worker_vision", "vision_escalation"],
}
PORT_ARCH_ROLE = {8070: "frontdoor", 8083: "architect_critic", 8074: "architect_general",
                  8086: "worker_vision"}
LOG_NAMES = {8070: "llama-server-8070.log", 8083: "llama-server-8083.log",
             8074: "llama-server-8074.log", 8086: "vision-worker-8086.log"}
# A served request cannot finish faster than this; quicker rows are mocked backends.
MIN_SERVED_MS = 50.0
FIXTURE_ROLES = {"r", "test_role", "whatever_alias"}
PRODUCTION_PORTS = {8070, 8080, 8180, 8083, 8074, 8086}
PROMPT_RE = re.compile(
    r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(.*?([\d.]+) tokens per second"
)


# ---------------------------------------------------------------- analytic model

def kv_bytes_per_token(n_attn_layers: int, n_kv_heads: int, head_dim: int, quant: str,
                       value_dim: int | None = None) -> float:
    """K+V bytes appended per token; recurrent layers add none."""
    width = head_dim + (head_dim if value_dim is None else value_dim)
    return n_attn_layers * n_kv_heads * width * BYTES_PER_ELEM[quant]


def attention_flops_per_token(n_attn_layers: int, n_heads: int, head_dim: int,
                              context: int, window: int | None = None) -> float:
    """QK scores plus PV mix against `context` keys (2 FLOP per MAC)."""
    seen = context if window is None else min(context, window)
    return 4.0 * n_attn_layers * n_heads * head_dim * seen


def gb_per_pflop(kv_bytes: float, flops: float) -> float:
    return (kv_bytes / 1e9) / (flops / 1e15)


def crossover(kv_bytes: float, flops: float, bw_gbps: float, state_bytes: float = 0.0,
              prefill_tok_s: float | None = None) -> dict:
    """Prefill rate above which re-prefill beats reload, plus break-even ratios."""
    reload_tok_s = bw_gbps * 1e9 / kv_bytes
    out = {
        "bandwidth_gbps": bw_gbps,
        "effective_prefill_tflops_crossover": bw_gbps / gb_per_pflop(kv_bytes, flops) * 1000,
        "prefill_tok_s_crossover": reload_tok_s,
        "reference_prefill_tok_s": prefill_tok_s,
        "reload_wins": None,
        "context_per_append_breakeven": None,
        "min_context_tokens_for_reload": None,
    }
    if prefill_tok_s:
        wins = reload_tok_s > prefill_tok_s
        out["reload_wins"] = wins
        # Reloading C tokens costs the same as prefilling A when C/A equals this.
        out["context_per_append_breakeven"] = reload_tok_s / prefill_tok_s
        if wins:
            # The fixed recurrent state must be repaid before reload is ahead.
            saved_per_token = 1 / prefill_tok_s - 1 / reload_tok_s
            out["min_context_tokens_for_reload"] = state_bytes / (bw_gbps * 1e9) / saved_per_token
    return out


# ---------------------------------------------------------------- GGUF

def read_gguf(path: Path) -> tuple[dict, list]:
    """Metadata and (name, shape) for a GGUF, following split shards."""
    if str(GGUF_PY) not in sys.path:
        sys.path.insert(0, str(GGUF_PY))
    from gguf import GGUFReader

    match = re.search(r"-00001-of-(\d{5})\.gguf$", path.name)
    paths = [path]
    if match:
        paths = [path.with_name(path.name.replace("-00001-of-", f"-{i:05d}-of-"))
                 for i in range(1, int(match.group(1)) + 1)]
    meta: dict = {}
    tensors: list = []
    for index, part in enumerate(paths):
        reader = GGUFReader(part, "r")
        if index == 0:
            for key, field in reader.fields.items():
                if not key.startswith("tokenizer"):
                    meta[key] = field.contents()
        tensors += [(t.name, [int(x) for x in t.shape]) for t in reader.tensors]
    return meta, tensors


def architecture(meta: dict, tensors: list) -> dict:
    arch = meta["general.architecture"]

    def get(key: str, default=0):
        return meta.get(f"{arch}.{key}", default)

    n_layers = get("block_count") - get("nextn_predict_layers")
    interval = get("full_attention_interval")
    attn_layers = {int(m.group(1)) for name, _ in tensors
                   if (m := re.match(r"blk\.(\d+)\.attn_(?:k|qkv)\.", name))
                   and int(m.group(1)) < n_layers}
    recurrent = {int(m.group(1)) for name, _ in tensors
                 if (m := re.match(r"blk\.(\d+)\.ssm_", name)) and int(m.group(1)) < n_layers}
    full = sorted(attn_layers - recurrent)
    kv_sources = get("attention.kv_source_layers", []) if arch == "deepseek41" else []
    if arch == "deepseek41":
        full = list(range(n_layers))
    used, total = get("expert_used_count"), get("expert_count")
    active = 0.0
    for name, shape in tensors:
        block = re.match(r"blk\.(\d+)\.", name)
        # Matmul weights of the trunk only: no embeddings, LM head, norms or MTP layer.
        if not block or int(block.group(1)) >= n_layers or len(shape) < 2 or "norm" in name:
            continue
        count = 1
        for dim in shape:
            count *= dim
        active += count * (used / total if "_exps." in name else 1)
    d_state, d_inner = get("ssm.state_size"), get("ssm.inner_size")
    conv = max(get("ssm.conv_kernel") - 1, 0) * (d_inner + 2 * get("ssm.group_count") * d_state)
    window = None
    if get("attention.indexer.top_k"):
        ratios = get("attention.compress_ratios")
        ratio = max(ratios) if isinstance(ratios, list) else ratios
        window = get("attention.indexer.top_k") + ratio - 1
    head_dim = get("attention.key_length") or get("embedding_length") // get("attention.head_count")
    return {
        "gguf_architecture": arch,
        "n_layers": n_layers,
        "n_full_attention_layers": len(full),
        "kv_source_layers": kv_sources,
        "kv_source_ratios": [get("attention.compress_ratios")[i] for i in kv_sources],
        "n_recurrent_layers": len(recurrent),
        "full_attention_fraction": len(full) / n_layers,
        "full_attention_interval": interval or None,
        "n_embd": get("embedding_length"),
        "n_heads": get("attention.head_count"),
        "n_kv_heads": get("attention.head_count_kv"),
        "head_dim": head_dim,
        "value_dim": get("attention.value_length") or head_dim,
        "n_active_params": active,
        "attention_window": window,
        # llama.cpp keeps recurrent r (conv) and s states as f32, one per sequence.
        "recurrent_state_bytes_per_seq": 4 * len(recurrent) * (conv + d_state * d_inner),
        "recurrent_flops_per_token": 4.0 * len(recurrent) * d_state * d_inner,
    }


def model_row(arch: dict, quant: str, context: int, extra_kv_f16: float,
              bandwidths: dict, prefill_tok_s: float | None) -> dict:
    trunk = kv_bytes_per_token(arch["n_full_attention_layers"], arch["n_kv_heads"],
                               arch["head_dim"], quant, arch["value_dim"])
    if arch["gguf_architecture"] == "deepseek41":
        # One shared KV latent per compressed source, not a separate K and V pair.
        trunk = (sum(1 / ratio for ratio in arch["kv_source_ratios"] if ratio)
                 * arch["head_dim"] * BYTES_PER_ELEM[quant])
    extra = extra_kv_f16 * BYTES_PER_ELEM[quant] / 2
    kv = trunk + extra
    base = 2 * arch["n_active_params"]
    attn = attention_flops_per_token(arch["n_full_attention_layers"], arch["n_heads"],
                                     arch["head_dim"], context, arch["attention_window"])
    flops = base + attn + arch["recurrent_flops_per_token"]
    return {
        "kv_bytes_per_token": kv,
        "kv_bytes_per_token_trunk": trunk,
        "kv_bytes_per_token_indexer": extra,
        "append_prefill_flops_per_token": flops,
        "flops_breakdown": {"two_x_active_params": base, "attention": attn,
                            "recurrent": arch["recurrent_flops_per_token"]},
        "gb_per_pflop": gb_per_pflop(kv, flops),
        "crossover": {
            name: crossover(kv, flops, bw, arch["recurrent_state_bytes_per_seq"], prefill_tok_s)
            for name, bw in bandwidths.items()
        },
    }


# ---------------------------------------------------------------- log mining

def alpha_table(lengths: list, rho: float | None) -> list:
    n, total = len(lengths), sum(lengths)
    rows = []
    for cut in CUTS:
        below = [x for x in lengths if x < cut]
        a_req = len(below) / n if n else None
        a_tok = sum(below) / total if total else None
        factor = None if rho is None else 1 - 1 / rho
        rows.append({
            "B": cut,
            "mechanism": CUT_MECHANISM[cut],
            "alpha_requests": a_req,
            "alpha_uncached_tokens": a_tok,
            "ceiling_requests": None if factor is None or a_req is None else a_req * factor,
            "ceiling_uncached_tokens": None if factor is None or a_tok is None else a_tok * factor,
        })
    return rows


def summarize(lengths: list, rho: float | None, source: str) -> dict:
    if not lengths:
        return {"status": "insufficient_log_coverage", "n": 0, "source": source}
    ordered = sorted(lengths)
    return {
        "status": "ok" if len(lengths) >= 50 else "low_n",
        "n": len(lengths),
        "source": source,
        "total_tokens": sum(lengths),
        "p50": statistics.median(ordered),
        "p90": ordered[int(0.9 * (len(ordered) - 1))],
        "max": ordered[-1],
        "cuts": alpha_table(lengths, rho),
    }


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(errors="replace") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def is_production_url(url: str | None) -> bool:
    """Reject fixture hosts (test:, usage.invalid) and ephemeral ports."""
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.hostname in ("localhost", "127.0.0.1") and parsed.port in PRODUCTION_PORTS


def mine_jsonl(path: Path, schema: str) -> dict:
    roles: dict = defaultdict(lambda: {"uncached": [], "chars4": [], "prompt": 0, "cached": 0})
    excluded = 0
    for rec in iter_jsonl(path):
        if rec.get("schema") != schema or not rec.get("role"):
            continue
        url = (rec.get("server") or {}).get("base_url") or (
            rec.get("instance") or {}).get("backend_url")
        duration = rec.get("service_ms", rec.get("wall_ms")) or 0
        if (not is_production_url(url) or rec.get("source") in ("probe", "benchmark")
                or rec["role"] in FIXTURE_ROLES or duration < MIN_SERVED_MS):
            excluded += 1
            continue
        result = rec.get("result") if "dispatch" not in schema else rec
        result = result or {}
        prompt, cached = result.get("prompt_tokens"), result.get("cached_prompt_tokens")
        bucket = roles[rec["role"]]
        if prompt is not None and cached is not None and prompt >= cached:
            bucket["uncached"].append(prompt - cached)
            bucket["prompt"] += prompt
            bucket["cached"] += cached
        chars = (rec.get("request") or {}).get("prompt_chars")
        if chars is not None and rec.get("outcome") == "ok":
            bucket["chars4"].append(chars // 4)
    return {"roles": dict(roles), "excluded_non_production": excluded}


def mine_server_log(path: Path) -> tuple[list, list]:
    """(uncached tokens per request, prefill tok/s for requests of >=1024 tokens)."""
    lengths, speeds = [], []
    if path.exists():
        with path.open(errors="replace") as handle:
            for line in handle:
                if match := PROMPT_RE.search(line):
                    tokens = int(match.group(2))
                    lengths.append(tokens)
                    if tokens >= 1024:
                        speeds.append(float(match.group(3)))
    return lengths, speeds


# ---------------------------------------------------------------- receipt

LIVE_V13_LINEUP = {
    "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/"
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf": ("frontdoor", 8070),
    "/mnt/raid0/llm/models/exl3-gguf/Qwen3.8-Flash-Next-EXL3-3.05bpw/"
    "model-00001-of-00002.gguf": ("coder_escalation", 8083),
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
    "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf": ("architect_general", 8074),
}


def mine_trajectories(pattern: str) -> dict:
    """Collect valid trajectory turns, retaining token counts for audit."""
    roles = defaultdict(list)
    for filename in sorted(glob.glob(pattern)) if pattern else []:
        for rec in iter_jsonl(Path(filename)):
            prompt, cached, role = (rec.get("prompt_tokens"),
                                    rec.get("cached_prompt_tokens"), rec.get("role"))
            if (rec.get("schema") != "epyc.orchestrator.trajectory_event.v1"
                    or rec.get("event") != "turn" or not role
                    or not isinstance(prompt, int) or isinstance(prompt, bool) or prompt <= 0
                    or not isinstance(cached, int) or isinstance(cached, bool) or cached < 0):
                continue
            roles[role].append({"role": role, "prompt_tokens": prompt,
                                "cached_prompt_tokens": cached,
                                "uncached": max(0, prompt - cached)})
    return dict(roles)


def trajectory_summary(turns: list, rho: float | None) -> dict:
    result = summarize([turn["uncached"] for turn in turns], rho,
                       "trajectory_event.v1: prompt_tokens - cached_prompt_tokens")
    if turns:
        result["hit_rate_requests"] = sum(t["cached_prompt_tokens"] > 0 for t in turns) / len(turns)
        result["hit_rate_tokens"] = (sum(t["cached_prompt_tokens"] for t in turns)
                                     / sum(t["prompt_tokens"] for t in turns))
    result["turns"] = turns
    return result

def lineup(registry: dict) -> dict:
    """model path -> {roles, ports, registry entry of the first (owning) role}."""
    models: dict = {}
    for role, entry in registry["server_mode"].items():
        if not isinstance(entry, dict) or "url" not in entry:
            continue
        model = entry.get("model_path") or entry.get("model")
        if isinstance(model, dict):
            model = model["path"]
        if not str(model).startswith("/"):
            model = registry["roles"][role]["model"]["path"]
        slot = models.setdefault(model, {"roles": set(), "ports": set(), "shapes": {}})
        slot["roles"] |= {role, *entry.get("shared_with", [])}
        slot["ports"].add(int(entry["port"]))
        if entry.get("serving_shape"):
            slot["shapes"][role] = entry["serving_shape"]
    return models


def build(args: argparse.Namespace) -> dict:
    import yaml

    registry = (None if getattr(args, "live_v13_lineup", False) else
                yaml.safe_load((args.orch / "orchestration/model_registry.yaml").read_text()))
    bandwidths = {k: v[0] for k, v in BANDWIDTH_GBPS.items()}
    bandwidths["mi210_h2d"] = args.h2d_gbps
    bandwidths["zen5_dram_copy"] = args.dram_gbps

    servers, port_speed = {}, {}
    for port, name in LOG_NAMES.items():
        lengths, speeds = mine_server_log(args.orch / "logs" / name)
        rho = RHO_Q36["value"] if port == 8070 else None
        port_speed[port] = statistics.median(speeds) if speeds else None
        servers[str(port)] = {
            "roles_mixed": PORT_ROLES[port],
            **summarize(lengths, rho, f"logs/{name}: prompt eval tokens (uncached, exact)"),
            "median_prefill_tok_s_ge1024": port_speed[port],
            "n_prefill_speed": len(speeds),
        }

    models = []
    model_lineup = ({path: {"roles": {role}, "ports": {port}, "shapes": {}}
                     for path, (role, port) in LIVE_V13_LINEUP.items()}
                    if registry is None else lineup(registry))
    for path, slot in model_lineup.items():
        meta, tensors = read_gguf(Path(path))
        arch = architecture(meta, tensors)
        extra = 0.0
        for shape in slot["shapes"].values():
            idx = shape.get("kv_bytes_per_token_qsa_indexer_by_dtype")
            extra = idx["f16"] if idx else extra
        port = next(iter(slot["ports"])) if len(slot["ports"]) == 1 else next(
            (p for p, r in PORT_ARCH_ROLE.items() if r in slot["roles"]), None)
        row = {
            "model": Path(path).name,
            "path": path,
            "roles": sorted(slot["roles"]),
            "ports": sorted(slot["ports"]),
            "architecture": arch,
            "reference_prefill_tok_s_port": port,
            "registry_kv_bytes_per_token": {
                r: s.get("kv_bytes_per_token_by_dtype") for r, s in slot["shapes"].items()
            },
            "quants": {
                q: model_row(arch, q, args.context, extra, bandwidths, port_speed.get(port))
                for q in BYTES_PER_ELEM
            },
        }
        if arch["gguf_architecture"] == "qwen4exp":
            row["note"] = "q8_0 is hypothetical: the serving recipe asserts f16 KV"
        if arch["gguf_architecture"] == "deepseek41":
            row["note"] = ("Compressed shared KV latent estimate only; sliding-window KV, "
                           "indexer and fixed state omitted; not a full reload cost.")
        models.append(row)

    dispatch = mine_jsonl(args.orch / "logs/dispatch/dispatch.jsonl",
                          "epyc.orchestrator.dispatch.v1")
    calls = mine_jsonl(args.orch / "logs/serving_calls/serving_calls.jsonl",
                       "epyc.orchestrator.serving_call.v1")
    trajectories = mine_trajectories(getattr(args, "trajectory_glob", ""))
    all_roles = sorted({r for m in models for r in m["roles"]}
                       | set(dispatch["roles"]) | set(calls["roles"]) | set(trajectories))
    roles = {}
    for role in all_roles:
        rho = RHO_Q36["value"] if role in RHO_ROLES else None
        entry = {"rho": rho}
        if getattr(args, "trajectory_glob", ""):
            entry["trajectory_event_v1"] = trajectory_summary(trajectories.get(role, []), rho)
        for key, mined, label in (("serving_call_v1", calls, "serving_call.v1"),
                                  ("dispatch_v1", dispatch, "dispatch.v1")):
            data = mined["roles"].get(role, {})
            entry[key] = summarize(data.get("uncached", []), rho,
                                   f"{label}: prompt_tokens - cached_prompt_tokens")
            if data.get("prompt"):
                entry[key]["token_hit_rate"] = data["cached"] / data["prompt"]
        entry["dispatch_v1_chars_div_4"] = summarize(
            dispatch["roles"].get(role, {}).get("chars4", []), rho,
            "dispatch.v1: prompt_chars/4 (TOTAL prompt estimate, not uncached)")
        roles[role] = entry

    return {
        "schema": SCHEMA,
        "item": "HSF-4",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inference_run": False,
        "assumptions": {
            "attention_context_tokens": args.context,
            "bandwidth_gbps": {k: {"value": bandwidths[k], "basis": v[1]}
                               for k, v in BANDWIDTH_GBPS.items()},
            "rho": {**RHO_Q36, "applies_to": list(RHO_ROLES), "others": None},
            "excluded": "drafter/MTP-head KV, LM head, embeddings",
            "reference_prefill_tok_s": "median of server-log requests >=1024 tokens; "
            "mixed ctx/concurrency, not a controlled benchmark",
        },
        "not_found": [] if registry is None else ["Qwen4-35B-A3B: no registry entry or GGUF under /mnt/raid0/llm/models; "
                      "the served qwen4exp model is Qwen3.8-Flash-Next",
                      "Qwen2.5 roles: none in server_mode"],
        "models": models,
        "uncached_length_by_server": servers,
        "uncached_length_by_role": roles,
        "excluded_non_production_rows": {
            "dispatch_v1": dispatch["excluded_non_production"],
            "serving_call_v1": calls["excluded_non_production"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orch", type=Path, default=ORCH)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--h2d-gbps", type=float, default=BANDWIDTH_GBPS["mi210_h2d"][0])
    parser.add_argument("--dram-gbps", type=float, default=BANDWIDTH_GBPS["zen5_dram_copy"][0])
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--trajectory-glob", default="")
    parser.add_argument("--live-v13-lineup", action="store_true")
    args = parser.parse_args()
    receipt = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + "\n")
    for model in receipt["models"]:
        for quant, row in model["quants"].items():
            h2d = row["crossover"]["mi210_h2d"]
            print(f"{model['model'][:42]:42} {quant:5} kv={row['kv_bytes_per_token']:.0f} "
                  f"F={row['append_prefill_flops_per_token']:.3g} "
                  f"GB/PF={row['gb_per_pflop']:.3f} R*h2d={h2d['effective_prefill_tflops_crossover']:.0f}T "
                  f"tok*={h2d['prefill_tok_s_crossover']:.0f} meas={h2d['reference_prefill_tok_s']}")
    for port, row in receipt["uncached_length_by_server"].items():
        print(port, row["n"], row.get("p50"), row.get("p90"),
              [round(c["alpha_requests"], 3) for c in row.get("cuts", [])],
              [round(c["alpha_uncached_tokens"], 3) for c in row.get("cuts", [])])
    for role, row in receipt["uncached_length_by_role"].items():
        print(role, row["serving_call_v1"]["n"], row["dispatch_v1"]["n"],
              row["dispatch_v1_chars_div_4"]["n"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
