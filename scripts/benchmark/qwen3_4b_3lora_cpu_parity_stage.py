"""Audit three Qwen3-4B LoRAs and measure CPU adapter parity on port 18451."""

import glob
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
import urllib.request
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[2]
LLM = Path("/mnt/raid0/llm")
PYTHON = LLM / "venvs/llama-gguf-convert/bin/python"
SERVER = LLM / "builds/kvpc-disk-cap-cpu/bin/llama-server"
GATE = ROOT / "scripts/security/gguf_security_gate.py"
if not GATE.is_file():
    GATE = Path("/workspace/scripts/utils/gguf_security_gate.py")
SCHEMA = "QWEN3-4B-3LORA-CPU-PARITY-STAGE-1"
RECEIPT = ROOT / f"data/qwen3_4b_3lora_cpu_parity_stage/{SCHEMA}.json"
BASE = LLM / "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q8_0.gguf"
BASE_REPO = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTERS = {
    "sdpo_lam1": "stablereinforce_tam_vs_sdpo_v1",
    "autoclimb_sdpo_lora": "autoclimb_sdpo_rubric_rl_v1",
    "learner1_memory_writer": "learner1_memory_writer_v1",
}
TARGETS = {"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj"}
CPUS = (24, 25, 26, 27)
HOST, PORT = "127.0.0.1", 18451
TOLERANCE = 1e-5
RECEIPT_LIMIT = 200_000
PROMPTS = {
    "math": "Question: What is 18 plus 25?\nAnswer:",
    "reasoning": "Three boxes each contain four pencils. How many pencils are there?\nAnswer:",
    "memory": "Write one factual memory about Maya. Maya moved to Quito in June.\nMemory:",
}
SAMPLING = {
    "temperature": 0.0,
    "seed": 0,
    "n_predict": 16,
    "n_probs": 5,
    "post_sampling_probs": False,
    "return_tokens": True,
    "cache_prompt": False,
    "stream": False,
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_sha256(path):
    manifest = path.with_name("SHA256SUMS")
    entries = [line.split(maxsplit=1) for line in manifest.read_text().splitlines()]
    expected = [
        entry[0] for entry in entries
        if len(entry) == 2 and entry[1].removeprefix("*").removeprefix("./") == path.name
    ]
    actual = sha256(path)
    if expected != [actual]:
        raise ValueError(f"{path}: SHA-256 mismatch or missing/ambiguous manifest entry")
    return actual


def security_scan(path):
    result = subprocess.run(
        [str(PYTHON), "-B", str(GATE), "scan", "--workers", "1", str(path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    detail = next(
        (line.strip() for line in result.stdout.splitlines()
         if line.startswith(f"  [CLEAN] {path} ")),
        "",
    )
    if result.returncode or not detail:
        raise ValueError(f"{path}: security gate failed: {result.stdout} {result.stderr}")
    return {"status": "[CLEAN]", "exit_code": result.returncode, "detail": detail}


def read_gguf(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    metadata = {
        key: field.contents() for key, field in reader.fields.items()
        if key.startswith(("general.", "GGUF.", "adapter.")) or key == "qwen3.block_count"
    }
    shapes = {tensor.name: tuple(int(dim) for dim in tensor.shape) for tensor in reader.tensors}
    if len(shapes) != metadata["GGUF.tensor_count"] or metadata["GGUF.version"] != 3:
        raise ValueError(f"{path}: expected GGUF v3 with unique tensor names")
    return metadata, shapes


def check_shapes(adapter, base, layers):
    expected = [f"blk.{layer}.{target}.weight" for layer in range(layers) for target in TARGETS]
    names = {f"{name}.lora_{side}" for name in expected for side in ("a", "b")}
    if adapter.keys() != names:
        raise ValueError(f"Missing adapter tensors: {sorted(names - adapter.keys())}; "
                         f"unexpected adapter tensors: {sorted(adapter.keys() - names)}")
    ranks = set()
    for name in expected:
        a, b = adapter[f"{name}.lora_a"], adapter[f"{name}.lora_b"]
        if (len(a) != 2 or len(b) != 2 or a[1] <= 0 or a[1] != b[0]
                or base.get(name) != (a[0], b[1])):
            raise ValueError(f"{name}: incompatible shapes A={a}, B={b}, base={base.get(name)}")
        ranks.add(a[1])
    if len(ranks) != 1:
        raise ValueError(f"Expected uniform positive LoRA rank, got {ranks}")
    return ranks.pop(), len(expected)


def inventory():
    base_meta, base_shapes = read_gguf(BASE)
    repo_url = base_meta["general.base_model.0.repo_url"]
    if (base_meta["general.architecture"] != "qwen3"
            or base_meta["general.type"] != "model"
            or repo_url != f"https://huggingface.co/{BASE_REPO}"):
        raise ValueError(f"Unexpected base identity: {BASE}")
    candidates = sorted(
        path for path in glob.iglob(str(LLM / "models/**/*.gguf"), recursive=True)
        if re.search(r"qwen3[-_]4b(?!\d)", path, re.IGNORECASE) and Path(path).is_file()
    )
    base = {
        "path": str(BASE), "source_model": BASE_REPO, "sha256": sha256(BASE),
        "version": base_meta["GGUF.version"], "architecture": base_meta["general.architecture"],
        "tensor_count": len(base_shapes), "layers": base_meta["qwen3.block_count"],
        "discovered_ggufs": candidates,
        "plain_qwen3_4b_ggufs": [path for path in candidates if not re.search(
            r"instruct|thinking", str(Path(path).relative_to(LLM / "models")), re.IGNORECASE)],
    }
    adapters = {}
    for name, directory in ADAPTERS.items():
        path = LLM / "artifacts" / directory / f"{name}.gguf"
        digest = verified_sha256(path)
        security = security_scan(path)
        meta, shapes = read_gguf(path)
        alpha = meta["adapter.lora.alpha"]
        if (meta["general.architecture"] != base["architecture"]
                or (meta["general.type"], meta["adapter.type"]) != ("adapter", "lora")
                or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError(f"{path}: unexpected adapter metadata")
        rank, pairs = check_shapes(shapes, base_shapes, base["layers"])
        receipt_path = path.with_name("eval_receipt.json")
        receipt_sha = verified_sha256(receipt_path)
        training = json.loads(receipt_path.read_text())
        model = training["protocol"]["model"] if "protocol" in training else training["model"]
        adapters[name] = {
            "path": str(path), "sha256": digest, "sha256_matches": True,
            "manifest": str(path.with_name("SHA256SUMS")),
            "security": security, "version": meta["GGUF.version"],
            "architecture": meta["general.architecture"], "tensor_count": len(shapes),
            "rank": rank, "alpha": alpha, "target_modules": sorted(TARGETS.values()),
            "training_receipt": str(receipt_path), "training_receipt_sha256": receipt_sha,
            "training_base": model, "training_base_repo_matches": model == BASE_REPO,
            "compatible_target_pairs": pairs, "shape_match_fraction": 1.0,
        }
    return base, adapters


def request(route, payload=None, timeout=25):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}{route}", data=body, headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


SERVER_ARGS = [
    "--host", HOST, "--port", str(PORT), "--threads", "4", "--threads-batch", "4",
    "--ctx-size", "2048", "--no-warmup", "-ngl", "0", "--device", "none", "--parallel", "1",
]


@contextmanager
def llama_server(paths):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, PORT))
    command = [str(SERVER), "-m", str(BASE), *SERVER_ARGS]
    if paths:
        command.extend(["--lora", ",".join(paths), "--lora-init-without-apply"])
    env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    process = subprocess.Popen(
        command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    logs = deque(maxlen=32)

    def drain_stderr():
        for line in process.stderr:
            logs.append(line.rstrip())

    reader = Thread(target=drain_stderr, daemon=True)
    try:
        reader.start()
        deadline = time.monotonic() + 45
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if request("/health", timeout=1).get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError(f"llama-server failed to become ready: {process.poll()}\n"
                               + "\n".join(logs))
        yield
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        if reader.ident is not None:
            reader.join(timeout=2)
        process.stderr.close()


def set_scales(paths, scales):
    payload = [{"id": index, "scale": scale} for index, scale in enumerate(scales)]
    if request("/lora-adapters", payload) != {"success": True}:
        raise RuntimeError(f"llama-server rejected adapter scales: {payload}")
    actual = sorted(request("/lora-adapters"), key=lambda row: row["id"])
    actual = [(entry["id"], entry["path"], entry["scale"]) for entry in actual]
    expected = [(index, path, scale) for index, (path, scale) in enumerate(zip(paths, scales, strict=True))]
    if actual != expected:
        raise RuntimeError(f"Unexpected adapter state: {actual}; expected {expected}")
    return [{"id": index, "path": path, "scale": scale} for index, path, scale in actual]


def completion_trace(result):
    tokens, rows = result["tokens"], result["completion_probabilities"]
    if not (0 < len(tokens) == len(rows) == result["tokens_predicted"] <= SAMPLING["n_predict"]):
        raise ValueError("Invalid completion length")
    trace = []
    for token, row in zip(tokens, rows, strict=True):
        top = [[entry["id"], entry["logprob"]] for entry in row["top_logprobs"]]
        if (row["id"] != token or len(top) != SAMPLING["n_probs"]
                or len(dict(top)) != len(top) or top[0] != [token, row["logprob"]]
                or any(not math.isfinite(lp) for _, lp in top)):
            raise ValueError(f"Invalid greedy top-k logprob row: {row}")
        trace.append(top)
    return trace


def collect_traces():
    return {
        label: completion_trace(request("/completion", {"prompt": prompt, **SAMPLING}))
        for label, prompt in PROMPTS.items()
    }


def compare(reference, candidate):
    """Compare common token IDs at steps with an identical generated prefix."""
    prompt_metrics = {}
    for label, first in reference.items():
        second = candidate[label]
        top1_equal = [step[0][0] for step in first] == [step[0][0] for step in second]
        topk_ids_equal = len(first) == len(second)
        shared_logprobs = 0
        max_abs = 0.0
        for a, b in zip(first, second):
            left, right = dict(a), dict(b)
            shared = left.keys() & right.keys()
            topk_ids_equal &= left.keys() == right.keys()
            shared_logprobs += len(shared)
            max_abs = max(max_abs, max((abs(left[i] - right[i]) for i in shared), default=0.0))
            if a[0][0] != b[0][0]:
                break
        prompt_metrics[label] = {
            "top1_equal": top1_equal, "topk_ids_equal": topk_ids_equal,
            "shared_logprobs": shared_logprobs, "max_abs": max_abs, "exact_trace": first == second,
        }
    max_abs = max(row["max_abs"] for row in prompt_metrics.values())
    parity = max_abs <= TOLERANCE and all(
        row["top1_equal"] and row["topk_ids_equal"] for row in prompt_metrics.values()
    )
    return {"max_abs": max_abs, "parity_pass": parity, "by_prompt": prompt_metrics}


def run_stage():
    if (os.sched_getaffinity(0) != set(CPUS) or os.getpriority(os.PRIO_PROCESS, 0) != 19
            or os.environ.get("HIP_VISIBLE_DEVICES") != "-1"):
        raise RuntimeError("Run with HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 24-27")
    started = datetime.now(UTC).isoformat()
    base, adapters = inventory()
    paths = [entry["path"] for entry in adapters.values()]
    states = {}
    with llama_server([]):
        if request("/lora-adapters") != []:
            raise RuntimeError("Baseline llama-server unexpectedly has adapters")
        baseline = collect_traces()
    with llama_server(paths):
        states["bypass"] = set_scales(paths, [0.0] * len(paths))
        bypass_trace = collect_traces()
        active = {}
        for index, name in enumerate(adapters):
            states[name] = set_scales(paths, [float(i == index) for i in range(len(paths))])
            active[name] = collect_traces()
        states["restored_bypass"] = set_scales(paths, [0.0] * len(paths))
        restored_trace = collect_traces()
    single = {}
    for name, path in zip(adapters, paths, strict=True):
        with llama_server([path]):
            states[f"standalone_{name}"] = set_scales([path], [1.0])
            single[name] = collect_traces()

    bypass = compare(baseline, bypass_trace)
    restored = compare(baseline, restored_trace)
    for name, adapter in adapters.items():
        adapter["active_shift"] = compare(baseline, active[name])["max_abs"]
        adapter["standalone_vs_multi"] = compare(single[name], active[name])
    runtime_pass = bypass["parity_pass"] and restored["parity_pass"] and all(
        entry["active_shift"] > TOLERANCE and entry["standalone_vs_multi"]["parity_pass"]
        for entry in adapters.values()
    )
    return {
        "schema": SCHEMA, "started_utc": started, "finished_utc": datetime.now(UTC).isoformat(),
        "base": base, "adapters": adapters, "runtime_pass": runtime_pass,
        "exact_training_base_ready": all(item["training_base_repo_matches"] for item in adapters.values()),
        "execution": {
            "server": str(SERVER), "server_sha256": sha256(SERVER), "server_args": SERVER_ARGS,
            "security_gate": str(GATE), "security_gate_sha256": sha256(GATE),
            "numa_node": 1, "cpus": CPUS, "nice": 19, "HIP_VISIBLE_DEVICES": "-1",
            "sampling": SAMPLING, "prompts": PROMPTS, "scales": states,
        },
        "bypass": bypass, "restored_bypass": restored, "tolerance": TOLERANCE,
        "trace_format": "prompt -> generated step -> ranked [token ID, pre-sampling natural-log probability]",
        "shift_basis": "Maximum absolute logprob difference for shared top-5 IDs at equal prefixes",
        "traces": {"base": baseline, "bypass": bypass_trace, "active": active,
                   "standalone": single, "restored_bypass": restored_trace},
    }


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, interrupted)
    receipt = run_stage()
    encoded = json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n"
    if len(encoded.encode()) >= RECEIPT_LIMIT:
        raise ValueError("Receipt exceeds size limit")
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(encoded)
    print(f"{RECEIPT}: runtime_pass={receipt['runtime_pass']}, "
          f"exact_training_base_ready={receipt['exact_training_base_ready']}")
    return 0 if receipt["runtime_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
