"""ARC 1.0 CPU reference and native encoder parity. HIP reuses the CPU receipt and NPZ."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import time
from urllib.request import Request, urlopen

import numpy as np

BASE = Path("/mnt/raid0/llm")
MODEL = BASE / "models/rayline_arc_1_0"
GGUF = MODEL / "gguf/arc-1.0-20261111-encoder-bf16.gguf"
HEADS = MODEL / "runtime/heads.safetensors"
WEIGHTS = MODEL / "model.safetensors"
MODULE = BASE / "tmp/arc_ref_sources/vllm-arc/vllm_arc/arc_heads.py"
DATA = Path(__file__).resolve().parents[2] / "data/arc_1_0_native_parity"
FROZEN = DATA / "frozen_fixtures.json"
CACHE = BASE / "tmp/arc_1_0_pt_reference_rows.npz"
TASK = "ARC-NATIVE-GGUF-FLOAT64-PARITY-1"
ROLES = ("system", "user", "assistant", "tool")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def generate():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "runtime/tokenizer.json"))
    fixtures = []

    def add(name, blocks, target=None):
        ids, offsets, roles = [], [], []
        for role, content in blocks:
            tokens = tok.encode(
                f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False
            ).ids
            if target and role == "tool":
                tokens = tokens[: target - len(ids) - 2] + tokens[-2:]
            ids.extend(tokens)
            offsets.append(len(ids) - 1)
            roles.append(role)
        fixtures.append(
            dict(id=name, token_ids=ids, offsets=offsets, roles=roles, regime=len(fixtures) % 5)
        )

    with (MODEL / "goldens.jsonl").open() as stream:
        for i, line in enumerate(stream):
            if i not in (0, 7, 9, 14, 21, 24, 29, 32, 37):
                continue
            item = json.loads(line)
            blocks = []
            for msg in item["request"]["request"]["messages"]:
                role, content = msg["role"], msg["content"]
                if isinstance(content, list):
                    if content[0]["type"] == "tool_result":
                        role = "tool"
                    content = canonical(content)
                blocks.append((role, content))
            add(item["case_id"], blocks)
    for size, name in zip((512, 1024, 2048), ("billing", "parser", "scheduler")):
        code = "".join(
            f"def {name}_{i}(items):\n    return sum(row['value'] for row in items if row['id'] == {i})\n"
            for i in range(120)
        )
        add(
            f"{name}-{size}",
            [
                ("system", "Review Python code for correctness."),
                ("user", f"Find missing-key bugs in {name}.py."),
                ("assistant", f"read_file('{name}.py')"),
                ("tool", code),
            ],
            size,
        )
    payload = dict(
        fixtures=fixtures,
        reset=[0, 10, 0],
        append=dict(index=6, base=fixtures[6]["offsets"][1] + 1),
    )
    payload["manifest_sha256"] = hashlib.sha256(canonical(payload).encode()).hexdigest()
    FROZEN.write_text(canonical(payload) + "\n")


def load_frozen(path=FROZEN):
    data = json.loads(path.read_text())
    digest = data.pop("manifest_sha256")
    require(hashlib.sha256(canonical(data).encode()).hexdigest() == digest, "fixture SHA mismatch")
    items = data["fixtures"]
    require(len(items) == len({f["id"] for f in items}) == 12, "fixture count")
    for f in items:
        offsets = f["offsets"]
        require(
            offsets == sorted(set(offsets))
            and offsets[0] >= 0
            and offsets[-1] == len(f["token_ids"]) - 1
            and len(offsets) == len(f["roles"])
            and set(f["roles"]) <= set(ROLES)
            and f["regime"] in range(5),
            f["id"],
        )
    return data, digest


def rss(pid="self"):
    line = next(
        x for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS:")
    )
    return int(line.split()[1]) / 1024


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def reference():
    import torch
    import transformers
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    data, digest = load_frozen()
    config = json.loads((MODEL / "config.json").read_text())["text_config"]
    cfg = Qwen3_5TextConfig(**config)
    rope = cfg.rope_parameters
    require(cfg.layer_types == (["linear_attention"] * 3 + ["full_attention"]) * 3, "layer layout")
    require(
        cfg.num_hidden_layers == 12
        and cfg.hidden_size == 1024
        and rope["rope_type"] == "yarn"
        and rope["factor"] == 4,
        "encoder config",
    )
    cfg._attn_implementation = "sdpa"
    with torch.inference_mode(), safe_open(WEIGHTS, framework="pt", device="cpu") as src:
        model = Qwen3_5TextModel(cfg)
        prefix = "model.language_model."
        state = {k[len(prefix) :]: src.get_tensor(k) for k in src.keys() if k.startswith(prefix)}
        model.load_state_dict(state, strict=True)
        model.eval()
        result = dict(
            manifest=digest, torch=str(torch.__version__), transformers=transformers.__version__
        )
        # Unpadded text uses sequential MRoPE positions and the model's causal mask.
        # Preserve fp32 frequency buffers when narrowing the learned parameters.
        for key, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
            for param in model.parameters():
                param.data = param.data.to(dtype)
            times = []
            for i, f in enumerate(data["fixtures"]):
                ids = torch.tensor([f["token_ids"]])
                start = time.perf_counter()
                hidden = model(input_ids=ids, use_cache=False).last_hidden_state
                require(
                    hidden.dtype == dtype and hidden.shape == (1, ids.size(1), 1024), "final norm"
                )
                rows = hidden[0, f["offsets"]].float().numpy()
                times.append(elapsed(start))
                require(np.isfinite(rows).all(), "reference rows")
                result[f"{key}_{i}"] = rows
                print(key, i, len(f["token_ids"]), round(times[-1]), flush=True)
            result[key + "_ms"] = times
            result[key + "_rss_mib"] = rss()
        np.savez_compressed(CACHE, **result)


def percentiles(times):
    return dict(zip(("p50_ms", "p95_ms"), np.percentile(times, [50, 95]).tolist()))


def reset_delta(first, last):
    require(
        first.shape == last.shape and first.tobytes() == last.tobytes(), "GDN reset changed rows"
    )
    return float(np.max(np.abs(first - last)))


def engine_matches(engine, backend):
    # ggml-hip registers as ROCm in b11669. Reject CPU fallback on HIP runs.
    names = ("rocm", "hip") if backend == "hip" else ("cpu",)
    return any(engine.startswith(f"llamacpp@b11669-arc+{name}+kv-") for name in names)


def native(args, data):
    cmd = [
        str(args.encoder_bin),
        "--model",
        str(GGUF),
        "--port",
        "0",
        "--ctx",
        str(args.ctx),
        "--budget",
        str(args.budget),
        "--ubatch",
        "2048",
        "--threads",
        "16",
        "--parent-pipe",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            port = json.loads(process.stdout.readline())["listening"]
            url = f"http://127.0.0.1:{port}"
            with urlopen(url + "/health", timeout=30) as reply:
                health = json.load(reply)
            expected = dict(
                depth=12,
                dim=1024,
                layer="block_11",
                rope="yarn-f4",
                budget=args.budget,
                max_model_len=args.ctx,
            )
            require(
                expected.items() <= health.items()
                and engine_matches(health["engine"], args.backend),
                str(health),
            )

            def encode(tokens, offsets, base=0, session=None):
                body = dict(tokens=tokens, offsets=offsets, base=base, retain=session is not None)
                if session:
                    body["session"] = session
                req = Request(
                    url + "/encode", canonical(body).encode(), {"Content-Type": "application/json"}
                )
                with urlopen(req, timeout=600) as reply:
                    require(
                        int(reply.headers["x-rows"]) == len(offsets)
                        and int(reply.headers["x-dim"]) == 1024,
                        "output flags",
                    )
                    rows = np.frombuffer(reply.read(), "<f4").reshape(len(offsets), 1024)
                    require(np.isfinite(rows).all(), "native nonfinite")
                    return rows

            def once(f):
                return encode(f["token_ids"], f["offsets"])

            items = data["fixtures"]
            native_rows = []
            timings = []
            for f in items:
                start = time.perf_counter()
                native_rows.append(once(f))
                timings.append(elapsed(start))
            report = dict(
                health=health,
                command=cmd,
                vmrss_mib=rss(process.pid),
                ms=timings,
                **percentiles(timings),
            )
            first, _, last = [once(items[i]) for i in data["reset"]]
            report["reset_max_abs"] = reset_delta(first, last)
            split = data["append"]
            i, base = split["index"], split["base"]
            ids, offsets = items[i]["token_ids"], items[i]["offsets"]
            prefix = encode(ids[:base], [x for x in offsets if x < base], 0, "s1")
            suffix = encode(ids[base:], [x for x in offsets if x >= base], base, "s1")
            report["append_max_abs"] = float(
                np.abs(np.vstack([prefix, suffix]) - native_rows[i]).max()
            )
            # A single output prevents automatic block splits at the requested budget.
            n = args.budget
            seed = items[-1]["token_ids"]
            encode((seed * (1 + n // len(seed)))[:n], [n - 1])
            report["budget_probe_tokens"] = n
            report["post_probe_vmrss_mib"] = rss(process.pid)
            return native_rows, report
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


def head_inventory():
    from safetensors import safe_open

    sizes = {}
    with safe_open(HEADS, framework="np") as heads, safe_open(WEIGHTS, framework="np") as model:
        for stage in ("stage_one", "stage_two"):

            def keys(src):
                return {k for k in src.keys() if k.startswith(stage + ".")}

            require(keys(heads) == keys(model) and keys(heads), stage)
            total = 0
            for key in keys(heads):
                a, b = heads.get_tensor(key), model.get_tensor(key)
                require(
                    a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), key
                )
                total += a.nbytes
            sizes[stage] = dict(tensors=len(keys(heads)), bytes=total)
    # Read only safetensors metadata for unrelated signal classifiers.
    with WEIGHTS.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    excluded = {}
    for name in ("signals.pii", "signals.topic"):
        excluded[name] = sum(
            v["data_offsets"][1] - v["data_offsets"][0]
            for k, v in header.items()
            if k.startswith(name + ".")
        )
    excluded["question_head/qh4in-full-e3"] = sum(
        p.stat().st_size for p in (MODEL / "question_head/qh4in-full-e3").rglob("*") if p.is_file()
    )
    require(all(excluded.values()), "missing static footprint")
    return sizes, excluded


def stage_one(weights, cast=False):
    """Use Atlas Futures' Apache-2.0 module directly, including orderer and ensemble."""
    import torch

    module = runpy.run_path(str(MODULE))["stage_one_module"](weights)
    if cast:
        module.float()

    def predict(rows, f):
        x = torch.from_numpy(rows[-1:]).to(module.mean.dtype)
        p, usage = module(x, torch.tensor([f["regime"]]))
        return p[0, 0].numpy(), usage[0, 0].numpy()

    return predict


def dot(x, w):
    """Rust Linear.apply sums products left-to-right, before adding bias."""
    if x.ndim == 1:
        return np.add.accumulate(w * x, axis=1)[:, -1]
    result = np.zeros((len(x), len(w)), dtype=np.float32)
    for col, weights in zip(x.T, w.T, strict=True):
        result += col[:, None] * weights
    return result


def stage_two(t):
    """Port of Atlas Futures' Apache-2.0 stage_two.rs. Source arms unknown, no evidence."""
    arms = np.concatenate(
        [
            t[f"arms.{k}_vectors.weight"][t[f"arms.{k}_index"][1:]]
            for k in ("model", "effort", "configuration", "thinking")
        ],
        axis=1,
    )

    def linear(name, x):
        return dot(x, t[name + ".weight"]) + t[name + ".bias"]

    def predict(rows, f):
        roles = t["roles.weight"][[ROLES.index(r) for r in f["roles"]]]
        history = np.concatenate(
            (rows, np.zeros((len(rows), arms.shape[1]), np.float32), roles), axis=1
        )
        pooled = np.add.accumulate(history, axis=0)[-1] / np.float32(len(rows))
        shared = np.concatenate((linear("context", rows[-1]), linear("history_projection", pooled)))
        w = t["trunk.0.weight"]
        base = dot(shared, w[:, : len(shared)]) + t["trunk.0.bias"]
        first = np.maximum(0, base + dot(arms, w[:, 3 * len(base) :]))
        latent = np.maximum(0, linear("trunk.3", first))
        quality = 1 / (1 + np.exp(-linear("quality", latent)[:, 0]))
        raw = linear("log_usage", latent)
        usage = np.where(raw > 20, raw, np.log1p(np.exp(np.minimum(raw, 20)))) * np.float32(1e6)
        return quality, usage

    return predict


def hidden_diff(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    delta = np.abs(a - b)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return dict(
        max_abs=float(delta.max()), mean_abs=float(delta.mean()), min_cos=float(cosine.min())
    )


def head_diff(ref, other):
    a, u = ref
    b, v = other
    for x, y in ((a, b), (u, v)):
        require(
            np.array_equal(np.isnan(x), np.isnan(y))
            and not (np.isinf(x).any() or np.isinf(y).any()),
            "head support mismatch",
        )
    return dict(
        max_abs=float(np.nanmax(np.abs(a - b))),
        top1_match=bool(np.nanargmax(a) == np.nanargmax(b)),
        usage_max_rel=float(np.nanmax(np.abs(u - v) / np.maximum(np.abs(u), 1e-12))),
    )


PAIRS = {
    "native_vs_fp32": ("fp32", "native"),
    "bf16_vs_fp32": ("fp32", "bf16"),
    "native_vs_bf16": ("bf16", "native"),
}


def evaluate_head(stage, items, inputs):
    from safetensors import safe_open

    one = stage == "stage_one"
    count = 56 if one else 5732
    if one:
        import torch

        torch.set_num_threads(1)
    baseline = rss()
    with safe_open(HEADS, framework="pt" if one else "np") as src:
        weights = {
            k.split(".", 1)[1]: src.get_tensor(k) for k in src.keys() if k.startswith(stage + ".")
        }
    predict = stage_one(weights) if one else stage_two(weights)
    outputs = {}
    times = {}

    def measure(label, rows):
        outputs[label], times[label] = [], []
        for f, x in zip(items, rows, strict=True):
            start = time.perf_counter()
            score, usage = predict(x, f)
            times[label].append(elapsed(start))
            require(score.shape == (count,) and usage.shape == (count, 4), "head dimensions")
            require(
                np.nanmin(score) >= 0 and np.nanmax(score) <= 1 and np.nanmin(usage) >= 0,
                "invalid head values",
            )
            if not one:
                require(
                    np.isfinite(score).all() and np.isfinite(usage).all(), "stage two nonfinite"
                )
            outputs[label].append((score, usage))

    predict(inputs["fp32"][0], items[0])
    for key, rows in inputs.items():
        measure(key, rows)
    report = dict(
        baseline_mib=baseline,
        vmrss_mib=rss(),
        dtype=str(outputs["fp32"][0][0].dtype),
        score="p" if one else "quality",
        count=count,
    )
    pairs = PAIRS.copy()
    if one:
        predict = stage_one(weights, True)
        measure("cast", inputs["fp32"])
        pairs["cast_vs_f64"] = ("fp32", "cast")
    report["latency"] = {k: dict(ms=v, **percentiles(v)) for k, v in times.items()}
    for name, (a, b) in pairs.items():
        diffs = [head_diff(x, y) for x, y in zip(outputs[a], outputs[b], strict=True)]
        report[name] = dict(
            max_abs=max(d["max_abs"] for d in diffs),
            usage_max_rel=max(d["usage_max_rel"] for d in diffs),
            top1_matches=sum(d["top1_match"] for d in diffs),
            fixtures=diffs,
        )
    return report


def artifacts():
    sums = {
        name.removeprefix("./"): digest
        for digest, name in (
            line.split(maxsplit=1) for line in (MODEL / "SHA256SUMS").read_text().splitlines()
        )
    }
    hashes = {}
    for path in (
        WEIGHTS,
        HEADS,
        GGUF,
        MODEL / "config.json",
        MODEL / "runtime/tokenizer.json",
        MODEL / "goldens.jsonl",
    ):
        key = str(path.relative_to(MODEL))
        hashes[key] = sha(path)
        require(hashes[key] == sums[key], key)
    hashes["arc_heads.py"] = sha(MODULE)
    return hashes


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "hip"], required=True)
    parser.add_argument("--encoder-bin", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--budget", type=int, default=8192)
    args = parser.parse_args()
    cpu = args.backend == "cpu"
    DATA.mkdir(parents=True, exist_ok=True)
    if cpu:
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        if not FROZEN.exists():
            generate()
    data, digest = load_frozen()
    items = data["fixtures"]
    hashes = artifacts()
    if cpu:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            pool.submit(reference).result()
    else:
        cpu_receipt = json.loads((DATA / f"{TASK}-CPU.json").read_text())
        require(
            cpu_receipt["manifest_sha256"] == digest
            and cpu_receipt["artifacts"] == hashes
            and cpu_receipt["reference_sha256"] == sha(CACHE),
            "CPU reference mismatch",
        )
    receipt = dict(
        task=TASK,
        backend=args.backend,
        artifacts=hashes,
        encoder_sha256=sha(args.encoder_bin),
        manifest_sha256=digest,
        reference_sha256=sha(CACHE),
        reference_path=str(CACHE),
        fixtures=[
            dict(id=f["id"], tokens=len(f["token_ids"]), rows=len(f["offsets"])) for f in items
        ],
    )
    inputs = {}
    with np.load(CACHE, allow_pickle=False) as cache:
        require(str(cache["manifest"]) == digest, "stale rows")
        receipt["versions"] = {k: str(cache[k]) for k in ("torch", "transformers")}
        for key in ("fp32", "bf16"):
            inputs[key] = [cache[f"{key}_{i}"] for i in range(len(items))]
            for rows, f in zip(inputs[key], items, strict=True):
                require(
                    rows.shape == (len(f["offsets"]), 1024)
                    and rows.dtype == np.float32
                    and np.isfinite(rows).all(),
                    "reference shape",
                )
            ms = cache[key + "_ms"].tolist()
            receipt[key] = dict(ms=ms, vmrss_mib=float(cache[key + "_rss_mib"]), **percentiles(ms))
    inputs["native"], receipt["native"] = native(args, data)
    receipt["hidden"] = {}
    for name, (a, b) in PAIRS.items():
        receipt["hidden"][name] = dict(
            **hidden_diff(np.vstack(inputs[a]), np.vstack(inputs[b])),
            fixtures=[hidden_diff(x, y) for x, y in zip(inputs[a], inputs[b], strict=True)],
        )
    receipt["verified_routing"], receipt["excluded_static_bytes"] = head_inventory()
    for stage in ("stage_one", "stage_two"):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            receipt[stage] = pool.submit(evaluate_head, stage, items, inputs).result()
    path = DATA / f"{TASK}-{args.backend.upper()}.json"
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
