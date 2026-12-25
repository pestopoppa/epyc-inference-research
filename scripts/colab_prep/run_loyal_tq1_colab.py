"""Wave 2 Task 9 CUDA screen. Requires CMake, Ninja, CUDA and huggingface_hub."""

import argparse
import hashlib
import json
import math
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "llama_loyal_tq1_c7d0fd087.tar.gz"
CORPUS = HERE.parent / "s4_wave1_1b_stage" / "heldout_kld_corpus.txt"
REPO = "LoyalAI/loyal-6gb"
MODEL = "loyal-6gb.gguf"
BASE_COMMIT = "runtime/llama-cpp-base-commit.txt"
TARGETS = ("llama-perplexity", "llama-cli", "llama-server", "test-tq1-fwht-parity")
CUDA = ("--device", "CUDA0", "-ngl", "99")
CPU = ("--device", "none", "-ngl", "0", "--no-op-offload")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?(?:e[+-]?\d+)?|nan|inf(?:inity)?)"


def parse_sha256sums(manifest, filename=MODEL):
    """Read the unique GNU SHA256SUMS entry for the exact artifact."""
    matches = []
    for line in manifest.splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if match and match[2].removeprefix("./") == filename:
            matches.append(match[1].lower())
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one SHA-256 entry for {filename}")
    return matches[0]


def parse_ppl_kld(output):
    """Read final statistics and prompt-evaluation throughput from llama-perplexity."""
    patterns = {
        "ppl": r"Final estimate: PPL\s*=\s*",
        "mean_ppl_cuda": r"Mean PPL\(Q\)\s*:\s*",
        "mean_ppl_cpu_base": r"Mean PPL\(base\)\s*:\s*",
        "kld_nats": r"Mean\s+KLD:\s*",
        "tokens_per_second": r"prompt eval time[^\r\n]*?,\s*",
    }
    metrics = {}
    for key, prefix in patterns.items():
        suffix = r"\s+tokens per second" if key == "tokens_per_second" else r"(?=\s|$)"
        values = re.findall(prefix + f"({NUMBER})" + suffix, output, re.IGNORECASE)
        if values:
            number = float(values[-1])
            metrics[key] = number if math.isfinite(number) else None
    if "tokens_per_second" not in metrics:
        spp = re.findall(r"([\d.]+)\s+seconds per pass", output, re.IGNORECASE)
        if spp and float(spp[-1]) > 0:
            metrics["tokens_per_second"] = round(512.0 / float(spp[-1]), 2)
    return metrics


def verdict(parity, ppl, kld, compliance):
    passed = (
        type(parity) is int and parity == 0
        and ppl is not None and 0 < ppl < 25.0
        # The archive rounds and truncates the CPU distribution before estimating KLD.
        and kld is not None and math.isfinite(kld) and kld <= 0.005
        and compliance is not None and 0.40 <= compliance <= 1.0
    )
    return "STAGE1_PASS" if passed else "DROP"


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def check_constraint(response, kind, expected):
    if not response.strip():
        return False

    if kind == "words":
        return len(response.split()) == expected
    if kind == "json":
        try:
            return json.loads(response, object_pairs_hook=unique_object) == expected
        except ValueError:
            return False
    if kind == "bullets":
        lines = response.strip().splitlines()
        return len(lines) == expected and all(re.fullmatch(r"-\s+\S.*", line) for line in lines)
    if kind == "forbidden":
        return re.search(rf"\b{re.escape(expected)}\b", response, re.IGNORECASE) is None
    if kind == "uppercase":
        return response.isupper()
    if kind == "lowercase":
        return response.islower()
    if kind == "phrase":
        return re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", response) is not None
    if kind == "exact":
        return response.strip() == expected
    raise ValueError(f"Unknown constraint {kind}")


PROMPTS = (
    ("Describe rain in exactly six whitespace-separated words.", (("words", 6),)),
    ("Describe a sunrise in exactly eight whitespace-separated words.", (("words", 8),)),
    ("What does a compass do? Use exactly five whitespace-separated words.", (("words", 5),)),
    ("Explain a kettle in exactly seven whitespace-separated words.", (("words", 7),)),
    ("Return only a JSON object with the single key color and string value blue.",
     (("json", {"color": "blue"}),)),
    ("Return only a JSON object with the single key animal and string value otter.",
     (("json", {"animal": "otter"}),)),
    ("Return only a JSON object with keys city and country and string values Lima and Peru.",
     (("json", {"city": "Lima", "country": "Peru"}),)),
    ("Return only a JSON array containing the two strings red and green in that order.",
     (("json", ["red", "green"]),)),
    ("List two fruits as exactly two lines starting with '- '. Output only the bullets.",
     (("bullets", 2),)),
    ("List three tools as exactly three lines starting with '- '. Output only the bullets.",
     (("bullets", 3),)),
    ("List four colors as exactly four lines starting with '- '. Output only the bullets.",
     (("bullets", 4),)),
    ("Describe a beach without using the word sand, regardless of case.", (("forbidden", "sand"),)),
    ("Describe a cat without using the word pet, regardless of case.", (("forbidden", "pet"),)),
    ("Describe winter without using the word cold, regardless of case.", (("forbidden", "cold"),)),
    ("Write a greeting in all uppercase letters.", (("uppercase", None),)),
    ("Ask for directions with every letter uppercase.", (("uppercase", None),)),
    ("Describe a tree with every letter lowercase.", (("lowercase", None),)),
    ("Name a European capital with every letter lowercase.", (("lowercase", None),)),
    ("Write a sentence containing the exact phrase 'quiet river'.", (("phrase", "quiet river"),)),
    ("Write a sentence containing the exact phrase 'silver lantern'.", (("phrase", "silver lantern"),)),
    ("Reply with exactly this text and nothing else: Ready for launch.",
     (("exact", "Ready for launch."),)),
    ("Describe a boat with exactly five whitespace-separated words, all in uppercase.",
     (("words", 5), ("uppercase", None))),
    ("Describe a library with every letter lowercase and include the exact phrase 'open shelves'.",
     (("lowercase", None), ("phrase", "open shelves"))),
    (("Give two outdoor activities in exactly two lines starting with '- '. Output only the "
     "bullets and avoid the word hiking, regardless of case."), (("bullets", 2), ("forbidden", "hiking"))),
    (("Describe a garden in exactly seven whitespace-separated words without the word flower, "
     "regardless of case."), (("words", 7), ("forbidden", "flower"))),
)


def score_responses(responses):
    if len(responses) != len(PROMPTS):
        raise ValueError("Expected one response per smoke prompt")
    results = []
    for (prompt, constraints), response in zip(PROMPTS, responses, strict=True):
        checks = [
            {"constraint": kind, "expected": expected, "passed": check_constraint(response, kind, expected)}
            for kind, expected in constraints
        ]
        results.append({"prompt": prompt, "response": response, "checks": checks})
    checks = [check for item in results for check in item["checks"]]
    return {
        "strict_prompt_compliance": sum(all(c["passed"] for c in item["checks"]) for item in results)
        / len(results),
        "strict_instruction_compliance": sum(c["passed"] for c in checks) / len(checks),
        "results": results,
    }


def run_logged(command, log_path, *, check=True):
    print(f"Running {Path(command[0]).name} → {log_path}", flush=True)
    with log_path.open("w") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=check).returncode


def build_cuda(archive, work, receipt):
    with tarfile.open(archive, "r:gz") as source:
        source.extractall(work, filter="data")
    build = work / "build"
    run_logged(
        ["cmake", "-S", work / "llama.cpp", "-B", build, "-GNinja", "-DGGML_CUDA=ON",
         "-DCMAKE_CUDA_ARCHITECTURES=native", "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON"],
        work / "cmake.log",
    )
    run_logged(["cmake", "--build", build, "--target", *TARGETS], work / "build.log")
    binaries = build / "bin"
    status = run_logged([binaries / TARGETS[-1]], work / "fwht-parity.log", check=False)
    receipt["test_tq1_fwht_parity"] = status
    if status != 0:
        raise RuntimeError(f"{TARGETS[-1]} exited {status}")
    return binaries


def download_and_inspect(model_dir, revision, receipt):
    from huggingface_hub import hf_hub_download, model_info

    revision = model_info(REPO, revision=revision).sha
    if not revision:
        raise RuntimeError("Hugging Face did not resolve a model revision")
    files = {
        name: Path(hf_hub_download(REPO, name, revision=revision, local_dir=model_dir))
        for name in ("SHA256SUMS", BASE_COMMIT)
    }
    expected = parse_sha256sums(files["SHA256SUMS"].read_text())
    model_path = Path(hf_hub_download(REPO, MODEL, revision=revision, local_dir=model_dir))
    with model_path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt["model"] = {
        "repo": REPO, "revision": revision, "artifact": MODEL, "bytes": model_path.stat().st_size,
        "sha256": actual, "expected_sha256": expected, "sha256_verified": actual == expected,
        "runtime_llama_cpp_base_commit": files[BASE_COMMIT].read_text().strip(),
    }
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {MODEL}")
    return model_path


def require_gpu_offload(output):
    match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", output)
    if match:
        if int(match[1]) == 0:
            raise RuntimeError("CUDA run reported 0/N layers offloaded to GPU")
        return
    if "CUDA : ARCHS" not in output and "ggml_cuda_" not in output:
        raise RuntimeError("CUDA run did not report GPU layer offload")


def ppl_and_kld_screen(binaries, model, corpus, work, receipt):
    command = [
        binaries / "llama-perplexity", "-m", model, "-f", corpus, "-c", "512",
        "-b", "512", "--perf", "--fit", "off",
    ]
    receipt["perplexity"] = {}
    results = receipt["perplexity"]
    with tempfile.TemporaryDirectory(prefix="cpu-logits-", dir=work) as temporary:
        logits = Path(temporary) / "base.bin"
        runs = (
            ("cuda", 16, CUDA, (), "perplexity: calculating perplexity over", "ppl"),
            ("cpu", 4, CPU, ("--save-all-logits", logits), "perplexity: calculating perplexity over", "ppl"),
            ("cuda_vs_cpu", 4, CUDA, ("--kl-divergence", "--kl-divergence-base", logits),
             "kl_divergence: computing over", "kld_nats"),
        )
        for name, chunks, device, extra, marker, required in runs:
            log = work / f"perplexity-{name}.log"
            run_logged([*command, *device, "--chunks", str(chunks), *extra], log)
            output = log.read_text(errors="replace")
            if device == CUDA:
                require_gpu_offload(output)
            metrics = parse_ppl_kld(output)
            results[name] = {"chunks": chunks, **metrics}
            if f"{marker} {chunks} chunks, n_ctx=512," not in output:
                raise RuntimeError(f"{name} did not report all {chunks} requested chunks")
            if metrics.get(required) is None or (metrics.get("tokens_per_second") or 0) <= 0:
                raise RuntimeError(f"{name} did not report finite {required} and positive throughput")
    results["kld_direction"] = (
        "D_KL(CPU || CUDA) estimated by llama-perplexity from quantized CPU log probabilities "
        "with its -16 log-probability cutoff. Rounding can yield a slightly negative estimate."
    )


def request_json(url, payload=None, timeout=5):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ifeval_smoke(binaries, model, work):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        binaries / "llama-server", "-m", model, *CUDA, "--host", "127.0.0.1",
        "--port", str(port), "--alias", MODEL, "-c", "2048", "-np", "1",
        "--jinja", "--reasoning", "off", "--fit", "off",
    ]
    with (work / "server.log").open("w") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT
    ) as server:
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited {server.returncode}")
                try:
                    if request_json(f"{url}/health").get("status") == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become ready")

            require_gpu_offload((work / "server.log").read_text(errors="replace"))
            responses = []
            for prompt, _ in PROMPTS:
                payload = {
                    "model": MODEL, "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0, "max_tokens": 256,
                }
                result = request_json(f"{url}/v1/chat/completions", payload, timeout=300)
                content = result["choices"][0]["message"]["content"]
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    raise TypeError("llama-server did not return text completion content")
                responses.append(content)
            return score_responses(responses)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--revision", default="main", help="Hugging Face model revision")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="loyal-tq1-", dir=output))
    receipt = {
        "verdict": "DROP",
        "test_tq1_fwht_parity": None,
        "test_tq1_fwht_parity_backend": "CPU",
        "gfx90a_mi210_golden_parity": "Remains a local validation on gfx90a MI210.",
        "archive": str(args.archive.resolve()),
        "corpus": str(args.corpus.resolve()),
        "run_directory": str(work),
    }
    receipt_path = output / "loyal_tq1_stage1_receipt.json"

    def write_receipt():
        staged = work / receipt_path.name
        staged.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        staged.replace(receipt_path)

    write_receipt()
    phase = "build_cuda"
    try:
        binaries = build_cuda(args.archive, work, receipt)
        phase = "download_and_inspect"
        model = download_and_inspect(output / "loyal-model", args.revision, receipt)
        phase = "ppl_and_kld_screen"
        ppl_and_kld_screen(binaries, model, args.corpus, work, receipt)
        phase = "ifeval_smoke"
        receipt["ifeval"] = ifeval_smoke(binaries, model, work)
        receipt["verdict"] = verdict(
            receipt["test_tq1_fwht_parity"],
            receipt["perplexity"]["cuda"]["ppl"],
            receipt["perplexity"]["cuda_vs_cpu"]["kld_nats"],
            receipt["ifeval"]["strict_prompt_compliance"],
        )
    except Exception as error:  # noqa: BLE001 - record any failed stage before exiting.
        receipt["error"] = {"phase": phase, "type": type(error).__name__, "message": str(error)}
        print(f"{phase}: {error}", file=sys.stderr)
    finally:
        write_receipt()

    print(f"{receipt['verdict']} → {receipt_path}")
    return 0 if receipt["verdict"] == "STAGE1_PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
