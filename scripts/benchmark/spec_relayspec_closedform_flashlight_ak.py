"""CPU-only Qwen4 paired tap and draft acceptance experiment."""

from contextlib import contextmanager
import re
import threading
import urllib.request
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path("/mnt/raid0/llm")
BIN = ROOT / "kernels/builds/cpu-20261229-05e7969ab-v14.2.2/bin"
HEADERS = ROOT / "tmp/s1_wt_mmqfew_smallk"
MODEL = ROOT / "models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
LORA = ROOT / "models/lora/cdopd-qwen4-w5-pure-e23-r32-seed44-f16.gguf"
BF16 = ROOT / "models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
OUT = Path(__file__).resolve().parents[2] / "data/spec_relayspec_closedform_flashlight_ak"
ID = "SPEC-RELAYSPEC-CLOSEDFORM-AND-FLASHLIGHT-AK-1"
RECEIPT = OUT / (ID + ".json")
TAPS = [20, 24, 28, 32, 36]
CAPTURE = r"""
#include "llama.h"
#include <cstdio>
#include <unistd.h>
#include <cassert>
#include <vector>
#include <string>
#include <iostream>
bool llama_set_layer_inp_attn_mix(llama_context *, bool);
void llama_set_embeddings_layer_inp(llama_context *, uint32_t, bool);
float * llama_get_embeddings_layer_inp(llama_context *, uint32_t);
int main(int argc, char **argv) {
    FILE *out = fdopen(dup(1), "wb");
    dup2(2,1);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    assert(model && llama_model_n_embd(model)==2048);
    auto adapter = llama_adapter_lora_init(model, argv[2]);
    assert(adapter);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx = llama_init_from_model(model, cp);
    assert(ctx && llama_set_layer_inp_attn_mix(ctx,true));
    const int taps[] = {20,24,28,32,36};
    for (int i:taps) llama_set_embeddings_layer_inp(ctx,i,true);
    auto vocab = llama_model_get_vocab(model);
    std::string line;
    while (std::getline(std::cin,line, char(0))) {
        llama_token tokens[512];
        int n = llama_tokenize(vocab,line.data(),line.size(),tokens,512,true,false);
        assert(n>0);
        fwrite(&n,4,1,out);
        fwrite(tokens,4,n,out);
        for (int arm=0;arm<2;arm++) {
            llama_memory_clear(llama_get_memory(ctx),true);
            float scale=1;
            assert(!llama_set_adapters_lora(ctx,&adapter,arm,&scale));
            assert(!llama_decode(ctx,llama_batch_get_one(tokens,n)));
            llama_synchronize(ctx);
            for (int i:taps) {
                auto p=llama_get_embeddings_layer_inp(ctx,i);
                assert(p && fwrite(p,4,n*2048,out)==size_t(n*2048));
            }
        }
        fflush(out);
    }
}
"""


def capture(texts, timeout):
    with os.fdopen(os.memfd_create("capture"), "wb") as fd:
        exe = f"/proc/self/fd/{fd.fileno()}"
        opts = {"pass_fds": (fd.fileno(),)}
        subprocess.run(
            [
                "g++",
                "-pipe",
                "-x",
                "c++",
                "-",
                "-o",
                exe,
                f"-I{HEADERS}/include",
                f"-I{HEADERS}/ggml/include",
                f"-L{BIN}",
                f"-Wl,-rpath,{BIN}",
                "-lllama",
            ],
            input=CAPTURE.encode(),
            check=True,
            **opts,
        )
        result = subprocess.run(
            [exe, MODEL, LORA],
            input="\0".join(texts).encode(),
            capture_output=True,
            timeout=timeout,
            **opts,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-1400:])
        raw = result.stdout
    offset = 0
    for _ in texts:
        n = int(np.frombuffer(raw, "<i4", 1, offset)[0])
        offset += 4
        tokens = np.frombuffer(raw, "<i4", n, offset)
        offset += 4 * n
        features = np.frombuffer(raw, "<f4", 10 * n * 2048, offset).reshape(2, 5, n, 2048)
        offset += features.nbytes
        yield tokens, features.astype(float)
    assert offset == len(raw), (offset, len(raw), raw[offset : offset + 100])


PROMPTS = [
    "Write a Python function that returns the factorial of n.\ndef factorial(n):",
    "The first ten prime numbers in increasing order are",
    "Translate into French: The train arrives at noon.",
    "Give three reasons why leaves turn yellow in autumn.",
    "A triangle has sides 3, 4 and 5. Its area is",
    "Complete this SQL query to count orders by city: SELECT",
    "The capital of Spain is Madrid. The capital of Italy is",
    "Explain in one sentence how a capacitor stores energy.",
    "Finish the sequence: 1, 1, 2, 3, 5, 8,",
    "Write a short haiku about snow on a mountain.",
    "List the planets in order starting from the Sun.",
    "In JavaScript, to reverse an array without mutation, use",
    "What is the difference between HTTP and HTTPS?",
    "Summarize the plot of Hamlet in two sentences.",
    "A farmer has 12 sheep and buys 7 more. How many",
    "Write a JSON object with fields name, age and country.",
]
K = 7


@contextmanager
def serve(draft, deadline):
    port = 19843
    url = f"http://127.0.0.1:{port}"
    args = [
        BIN / "llama-server",
        "-m",
        MODEL,
        "--lora",
        LORA,
        "-md",
        draft,
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        str(K),
        "-ngl",
        "0",
        "-ngld",
        "0",
        "-t",
        "8",
        "-tb",
        "8",
        "-np",
        "1",
        "-c",
        "4096",
        "--threads-http",
        "2",
        "--no-warmup",
        "-cram",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-lv",
        "5",
    ]
    lines = []
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )

    def drain():
        for line in proc.stdout:
            lines.append(line.strip())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        while time.monotonic() < deadline and proc.poll() is None:
            if any("listening on" in line for line in lines[-30:]):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(
                [x for x in lines if "ASSERT" in x or "error" in x or "dflash" in x][-12:]
            )

        def complete(prompt, n=24):
            payload = dict(
                prompt=prompt,
                n_predict=n,
                seed=5103,
                temperature=0,
                cache_prompt=False,
                ignore_eos=True,
                return_tokens=True,
            )
            start = len(lines)
            with urllib.request.urlopen(
                url + "/completion",
                json.dumps(payload).encode(),
                timeout=max(0.01, deadline - time.monotonic()),
            ) as r:
                reply = json.load(r)
            time.sleep(0.03)
            return reply, lines[start:]

        yield complete
    finally:
        proc.kill()
        proc.wait()
        reader.join()


PROMPTS.extend(
    [
        "Count from one to twenty in English: one, two, three,",
        "The days of the week are Monday, Tuesday,",
        "Return only the next numbers: 2, 4, 6, 8, 10,",
        "Explain why the sky appears blue during the day.",
        "The sum of the first n positive integers is",
        "Write a bash loop to print each file name in the current directory.",
        "Continue: January, February, March, April,",
        "How does a binary search tree work?",
    ]
)


def measure(draft, deadline):
    rows = []
    with serve(draft, deadline) as complete:
        for prompt in PROMPTS:
            reply, logs = complete(prompt, K + 2)
            matches = re.findall(
                r"add accepted tokens: sampled=-?\d+, ids.size=(\d+), n_draft=(\d+)",
                "\n".join(logs),
            )
            rounds = [(int(size) - 1, int(n)) for size, n in matches]
            timing = reply["timings"]
            if (
                not rounds
                or rounds[0][1] != K
                or sum(a for a, n in rounds) != timing["draft_n_accepted"]
                or sum(n for a, n in rounds) != timing["draft_n"]
            ):
                raise ValueError((rounds, timing, logs[-8:]))
            rows.append(dict(tokens=reply["tokens"], rounds=rounds))
    return rows


def quantized_pair(deadline):
    arms = {}
    for quant in ("Q8_0", "Q4_K_M"):
        with os.fdopen(os.memfd_create(quant), "wb") as fd:
            path = f"/proc/{os.getpid()}/fd/{fd.fileno()}"
            subprocess.run(
                [BIN / "llama-quantize", BF16, path, quant, "8"],
                check=True,
                capture_output=True,
                timeout=deadline - time.monotonic(),
            )
            arms[quant] = measure(path, deadline)
            print(quant, [row["rounds"][0][0] for row in arms[quant]], flush=True)
    return arms


TRAIN = """On the morning of the expedition, our team checked the batteries, packed the weather instruments and marked a route across the valley. The road had closed after a storm, so we followed the river upstream and crossed on a wooden bridge. By noon we reached the first survey station. Each observer recorded the temperature, pressure and wind speed in a notebook. Before returning to camp we compared the readings with the previous year's averages and found a small but consistent change.
When a program reads a large file it can process the input one line at a time. This avoids keeping every record in memory. For example, a dictionary can track the number of occurrences of each word. Convert the text to lowercase, remove punctuation, split on whitespace and increment the corresponding counter. Sort the entries by frequency and use alphabetical order to resolve ties. A useful test includes empty lines, repeated words, unusual spaces and a final line without a newline.
Consider a rectangular garden whose length is twice its width. If the perimeter is sixty metres, then the sum of the length and width is thirty metres. Let the width be x. Solving x plus two times x equals thirty gives x equal to ten. The length is twenty metres and the area is two hundred square metres. This calculation assumes a flat plot and ignores the width of the fence. To estimate the cost of planting, multiply the area by the price per square metre.
An archive preserves photographs, letters and maps for future generations. Paper slowly deteriorates when exposed to light and moisture. Staff store the originals in boxes and make digital copies for visitors. A catalogue describes each item and records where it came from. Researchers can search the collection by date, author or subject and request a copy of the material they need. Clear documentation helps people understand both the value and the limits of the evidence.""".splitlines()
RANKS = (64, 128, 256)
RIDGE = 1e-3


def ridge(a, c, lam=RIDGE, weights=None):
    """Rows are observations. Default D gives relative squared reference error."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    if a.ndim != 2 or a.shape != c.shape or not len(a) or lam <= 0:
        raise ValueError("expected paired rows and positive regularization")
    if weights is None:
        weights = 1 / np.maximum(np.sum(c * c, axis=1), 1e-12)
    d = np.asarray(weights, float)
    if d.shape != (len(a),) or not np.all(np.isfinite(d) & (d >= 0)):
        raise ValueError("invalid diagonal weights")
    da = d[:, None] * a
    return np.linalg.solve(a.T @ da + lam * np.eye(a.shape[1]), da.T @ c).T


def merge(fc, maps):
    if len(maps) != 5:
        raise ValueError("expected five tap maps")
    return np.hstack([f @ w for f, w in zip(np.hsplit(fc, 5), maps, strict=True)])


def audit(timeout):
    import gguf

    records = list(capture(TRAIN + PROMPTS, timeout))

    def stack(rows):
        return np.concatenate([x for _, x in rows], axis=2)

    c, a = stack(records[: len(TRAIN)])
    ref, h = stack(records[len(TRAIN) :])
    if not np.isfinite(a).all() or np.array_equal(a, c):
        raise ValueError("invalid or unchanged E23 taps")
    reader = gguf.GGUFReader(str(BF16))
    tensors = {t.name: t for t in reader.tensors}
    t = tensors["fc.weight"]
    assert t.tensor_type == gguf.GGMLQuantizationType.BF16
    fc = gguf.quants.dequantize(t.data, t.tensor_type).astype(float)
    gain = tensors["enc.output_norm.weight"].data.astype(float)
    assert reader.fields["dflash.target_layers"].contents() == TAPS

    def norm(x):
        return gain * x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)

    def project(x, f):
        return norm(np.hstack(x) @ f.T)

    target = project(ref, fc)

    def error(y):
        return dict(
            frobenius=float(np.linalg.norm(y - target)),
            relative=float(np.linalg.norm(y - target) / np.linalg.norm(target)),
            mean_l2=float(np.linalg.norm(y - target, axis=1).mean()),
        )

    def condition(f):
        ev = np.linalg.eigvalsh(f @ f.T)
        return float(np.sqrt(ev[-1] / ev[0]))

    maps = [ridge(x, y) for x, y in zip(a, c, strict=True)]
    merged = merge(fc, maps)
    exact = project(h, merged)
    explicit = project([x @ w.T for x, w in zip(h, maps, strict=True)], fc)
    result = dict(
        train_tokens=a.shape[1],
        heldout_tokens=h.shape[1],
        token_ids=[ids.tolist() for ids, _ in records],
        relative_tap_shift=[
            float(np.linalg.norm(x - y) / np.linalg.norm(y)) for x, y in zip(a, c, strict=True)
        ],
        kappa_fc=condition(fc),
        kappa_blocks=[condition(f) for f in np.hsplit(fc, 5)],
        merge_max_abs=float(np.max(np.abs(exact - explicit))),
        errors={"baseline": error(project(h, fc)), "ridge": error(exact)},
    )
    print(result["errors"], flush=True)
    approx = {r: np.zeros_like(target) for r in RANKS}
    for x, w, f in zip(h, maps, np.hsplit(fc, 5), strict=True):
        u, s, vh = np.linalg.svd(w, full_matrices=False)
        for r in RANKS:
            approx[r] += ((x @ vh[:r].T) * s[:r]) @ (f @ u[:, :r]).T
    for r, y in approx.items():
        result["errors"][str(r)] = error(norm(y))
    return result, t.data_offset, merged


def relay(deadline):
    import shutil

    result, offset, merged = audit(min(70, deadline - time.monotonic()))
    print("screen", result["errors"], flush=True)
    with os.fdopen(os.memfd_create("merged"), "w+b") as fd:
        with BF16.open("rb") as src:
            shutil.copyfileobj(src, fd)
        fd.seek(offset)
        bits = merged.astype("<f4").view("<u4")
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
        fd.write(rounded.tobytes())
        fd.flush()
        for name, path in [("ridge", f"/proc/{os.getpid()}/fd/{fd.fileno()}"), ("baseline", BF16)]:
            result[name] = measure(path, deadline)
            print(name, [row["rounds"][0][0] for row in result[name]], flush=True)
    return result


def acceptance(lengths, k):
    """Fixed-width blocks only. Keep the server survival curve separate from A_k."""
    n = len(lengths)
    if not n or k < 1 or any(not isinstance(x, int) or not 0 <= x <= k for x in lengths):
        raise ValueError("invalid accepted prefix lengths")
    counts = [sum(x >= i for x in lengths) for i in range(k + 1)]
    stats = dict(
        spec_type="draft-dflash",
        generated_drafts=n,
        accepted_drafts=counts[1],
        generated_tokens=k * n,
        accepted_tokens=sum(lengths),
        mean_acceptance_length=1 + sum(lengths) / n,
        per_position_rates=[c / n for c in counts[1:]],
        line_number=0,
    )
    return dict(
        cumulative=stats,
        reached=counts[:-1],
        accepted=counts[1:],
        A_k=[x / y if y else None for x, y in zip(counts[1:], counts[:-1], strict=True)],
        all_k_accepted=counts[-1] / n,
    )


def paired(ref, quant, k):
    if len(ref) != len(quant):
        raise ValueError("unpaired observations")
    a, b = acceptance(ref, k), acceptance(quant, k)
    return dict(
        ref=a,
        quant=b,
        delta_A_k=[
            x - y if x is not None and y is not None else None
            for x, y in zip(a["A_k"], b["A_k"], strict=True)
        ],
        r_AL=b["cumulative"]["mean_acceptance_length"] / a["cumulative"]["mean_acceptance_length"],
    )


def break_even(r_al, f_d, s_d):
    if not 0 <= f_d <= 1 or not s_d > 0 or not r_al >= 0:
        raise ValueError("invalid cost or acceptance ratio")
    threshold = f_d / s_d + (1 - f_d)
    return dict(threshold=threshold, profitable=r_al > threshold)


def compare(left, right):
    # Later rounds have arm-dependent anchors and can be truncated by n_predict.
    if len(left) != len(PROMPTS) or len(right) != len(PROMPTS):
        raise ValueError("incomplete prompt set")
    for x, y in zip(left, right, strict=True):
        if (
            not x["tokens"]
            or x["tokens"][0] != y["tokens"][0]
            or x["rounds"][0][1] != K
            or y["rounds"][0][1] != K
        ):
            raise ValueError("unmatched first blocks")

    def prefixes(rows):
        return [r["rounds"][0][0] for r in rows]

    metrics = paired(prefixes(left), prefixes(right), K)
    metrics["equal_outputs"] = sum(
        x["tokens"] == y["tokens"] for x, y in zip(left, right, strict=True)
    )
    return metrics


def summarize(data):
    a, b = data["relay"], data["draft_runs"]
    data.update(
        id=ID,
        protocol=dict(
            target=str(MODEL),
            adapter=str(LORA),
            adapter_scale=1,
            source=str(BF16),
            cpu_bin=str(BIN),
            cpu_affinity="32-39",
            hip_visible_devices="-1",
            taps=TAPS,
            tap_source="attn_mix",
            train=TRAIN,
            prompts=PROMPTS,
            K=K,
            seed=5103,
            temperature=0,
            n_predict=K + 2,
            ignore_eos=True,
            scoring="First full draft per prompt, matched first verifier token. rounds = [accepted, proposed].",
            cumulative="mtp_acceptance_report.CumulativeStats, reconstructed over selected blocks, line_number=0",
            A_k="accepted[k] / reached[k], null if never reached",
            capture="FP32 base and E23 on identical token IDs, base first. Context evaluated on held-out prompt tokens.",
            ridge_lambda=RIDGE,
            D="1/max(||base row||^2,1e-12)",
            dtype="FP64",
            context="RMSNorm with enc.output_norm.weight and epsilon 1e-6",
            acceptance="Live E23 verifier. BF16 fc rounded once after FP64 merge. Both quantizations independently from BF16.",
            discovery="E23 seed44 found. No cached matching pair identified in readable artifacts, models or tmp. tmp/akagg/ch26-mmap-probe/evidence denied. FT1 Q8_0 excluded to avoid training confound.",
        ),
    )
    a["status"] = "MEASURED"
    a["paired_baseline_vs_ridge"] = compare(a["baseline"], a["ridge"])
    data["flashlight"] = compare(b["Q8_0"], b["Q4_K_M"])
    data["flashlight"]["appendix_h"] = dict(
        inequality="r_AL > f_D / s_D + (1 - f_D)",
        f_D=None,
        s_D=None,
        profitable=None,
        reason="No isolated draft cost or draft speed measurement.",
    )
    RECEIPT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if (
        os.sched_getaffinity(0) != set(range(32, 40))
        or os.getenv("HIP_VISIBLE_DEVICES") != "-1"
        or os.nice(0) != 19
    ):
        raise SystemExit("Require HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 32-39")
    start = time.monotonic()
    runs = quantized_pair(start + 90)
    mid = time.monotonic()
    relay_data = relay(start + 235)
    summarize(
        dict(
            draft_runs=runs,
            b_seconds=mid - start,
            relay=relay_data,
            a_seconds=time.monotonic() - mid,
        )
    )
