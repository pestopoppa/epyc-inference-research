#!/usr/bin/env python3
"""S4 Qwen3 verifier-filtered repair SFT, paired evaluation, and llama.cpp adapter export.

Run in a Linux Colab VM with g++, libseccomp, torch, transformers and peft:
  python colab_selfforge_qwen_repair_lora.py --smoke --drive-dir /content/drive/MyDrive/s4 \
      --cu-per-hour RATE --out-dir /content/selfforge
Keep code_sandbox.py and sdpo_stack_decontam_retention.py alongside this file.
--dry-run replaces model work with deterministic CPU fixtures. Its adapter is synthetic.
HIP fixtures execute per-thread index logic in a CPU shim, with padded wave64 launches.
The shim does not model device execution, intrinsics, synchronization, or performance.
Only run trusted local traces in a disposable VM. Verifier processes have no network,
a scrubbed environment and resource limits, but share the VM filesystem.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

if __package__:
    from . import code_sandbox, sdpo_stack_decontam_retention as stack
else:
    import code_sandbox
    import sdpo_stack_decontam_retention as stack


TASK = "COLAB-SELFFORGE-QWEN-REPAIR-LORA-1"
DEFAULT_MODEL = "Qwen/Qwen3-4B"
ATTENTION = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}
REPAIR_SUITE = "heldout_repair"
ALIGN = 32


def validate_model(model: str) -> None:
    if "gemma" in model.lower() or not re.fullmatch(r"Qwen/Qwen3-[\w.-]+", model):
        raise ValueError("Select an official Qwen/Qwen3-* checkpoint for the Qwen3 GGUF layout")


def lora_spec(layers: int, rank: int = 16, layer_ranks: dict | None = None) -> dict:
    spec = stack.build_lora_spec(layers, rank=rank, layer_ranks=layer_ranks)
    stack.validate_lora_spec(spec)
    if rank != 16 or set(spec["layer_ranks"].values()) != {16}:
        raise ValueError("Every attention projection must use rank 16")
    return {**spec, "target_modules": list(ATTENTION)}


@dataclass(frozen=True)
class Repair:
    id: str
    source: str
    language: str
    task: str
    buggy: str
    fixed: str
    cases: list

    @property
    def prompt(self):
        return f"{self.task}\n\nBroken source:\n{self.buggy}\n\nReturn only the complete corrected source."

    @property
    def fence(self):
        return "python" if self.language == "python" else "cpp"

    @property
    def answer(self):
        return f"```{self.fence}\n{self.fixed}\n```"


@dataclass(frozen=True)
class Guard:
    id: str
    suite: str
    prompt: str
    expected: str | dict

    def passes(self, answer):
        if isinstance(self.expected, str):
            return answer.strip() == self.expected
        try:
            return json.loads(answer) == self.expected
        except ValueError:
            return False


GUARDS = (
    Guard("instruction-case", "instruction", "Reply with only the lowercase word orchard.", "orchard"),
    Guard("instruction-format", "instruction",
          "Output these names in reverse given order, separated by a slash: Iris, Jo, Ken.", "Ken/Jo/Iris"),
    Guard("tool-weather", "tool_calling",
          'Return only a JSON tool call with keys "name" and "arguments". Use get_weather for Oslo '
          'with a string argument "city".', {"name": "get_weather", "arguments": {"city": "Oslo"}}),
    Guard("tool-inventory", "tool_calling",
          'Return only a JSON call with keys "name" and "arguments". Call inventory_lookup for '
          'SKU B-104 with argument "sku".', {"name": "inventory_lookup", "arguments": {"sku": "B-104"}}),
)


def builtin_corpus():
    short = [[], [3], [-4], [2, -3, 5, 0, 5], [-8, -8, 2, 1, 0, 3, 3]]
    wide = [[(i * 13 + n) % 31 - 15 for i in range(n)] for n in (63, 64, 65, 129)]
    train, held = [], []

    def fixture(split, name, language, task, fixed, old, bug, oracle):
        source = REPAIR_SUITE if split is held else f"local_{language}"
        assert old in fixed
        inputs = short + wide if language != "python" else short + wide[:1]
        split.append(Repair(name, source, language, task, fixed.replace(old, bug, 1), fixed,
                            [[xs, oracle(xs)] for xs in inputs]))

    fixture(train, "py-upper", "python", "Implement repair(xs) to sum positive entries.",
            "def repair(xs):\n    return sum(value for value in xs if value > 0)",
            "> 0", ">= -4", lambda xs: sum(x for x in xs if x > 0))
    fixture(train, "py-unique", "python", "Implement repair(xs) to deduplicate in first-seen order.",
            "def repair(xs):\n    return list(dict.fromkeys(xs))",
            "dict.fromkeys(xs)", "sorted(set(xs))", lambda xs: list(dict.fromkeys(xs)))
    fixture(train, "py-pairs", "python", "Implement repair(xs) to list differences of adjacent numbers, later minus earlier.",
            "def repair(xs):\n    return [b - a for a, b in zip(xs, xs[1:])]",
            "b - a", "a - b", lambda xs: [b-a for a, b in zip(xs, xs[1:])])
    fixture(held, "py-runs", "python", "Implement repair(xs) to count starts of equal-value runs.",
            "def repair(xs):\n    return bool(xs) + sum(left != right for left, right in zip(xs, xs[1:]))",
            "bool(xs) + ", "", lambda xs: len([i for i, x in enumerate(xs) if not i or x != xs[i-1]]))
    fixture(held, "py-index", "python", "Implement repair(xs) to return the first index of zero, or -1.",
            "def repair(xs):\n    return next((offset for offset, item in enumerate(xs) if item == 0), -1)",
            ", -1)", ", 0)", lambda xs: xs.index(0) if 0 in xs else -1)

    prefix = "int repair(const int* x, int n) {\n"
    fixture(train, "zen-tail", "cpp", "Fix this Zen 5 four-lane sum, including remaining tail elements.",
            prefix + """    int sum = 0, i = 0;
    for (; i + 3 < n; i += 4) sum += x[i] + x[i+1] + x[i+2] + x[i+3];
    for (; i < n; ++i) sum += x[i];
    return sum;
}""", "for (; i < n; ++i) sum += x[i];", "", sum)
    fixture(train, "zen-min", "cpp", "Fix the Zen 5 minimum reduction. Return zero for empty input.",
            prefix + """    if (!n) return 0;
    int least = x[0];
    for (int j = 1; j < n; ++j) if (x[j] < least) least = x[j];
    return least;
}""", "< least", "> least", lambda xs: min(xs, default=0))
    fixture(held, "zen-stride", "cpp", "Fix the Zen 5 reduction to sum values at odd zero-based offsets.",
            prefix + """    int odd_sum = 0;
    for (int slot = 1; slot < n; slot += 2) odd_sum += x[slot];
    return odd_sum;
}""", "slot = 1", "slot = 0", lambda xs: sum(xs[1::2]))
    fixture(held, "zen-lanes", "cpp", "Fix the Zen 5 four-lane reduction counting nonzero lanes, including the tail.",
            prefix + """    int count = 0;
    for (int base = 0; base < n; base += 4)
        for (int lane = 0; lane < 4 && base + lane < n; ++lane)
            count += x[base + lane] != 0;
    return count;
}""", "!= 0", "> 0", lambda xs: sum(x != 0 for x in xs))

    kernel = "__global__ void repair(const int* x, int n, int* y) {\n"
    fixture(train, "hip-index", "hip", "Fix the gfx90a HIP elementwise square across all wave64 blocks.",
            kernel + """    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) y[gid] = x[gid] * x[gid];
}""", "blockIdx.x * blockDim.x + ", "", lambda xs: [x*x for x in xs])
    fixture(train, "hip-clamp", "hip", "Fix the gfx90a HIP lower clamp to zero with a safe partial wave.",
            kernel + """    int offset = threadIdx.x + blockDim.x * blockIdx.x;
    if (offset >= n) return;
    const int value = x[offset];
    y[offset] = value < 0 ? 0 : value;
}""", "value < 0", "value > 0", lambda xs: [max(0, x) for x in xs])
    fixture(held, "hip-tails", "hip", "Fix the gfx90a HIP reverse copy, including the partial final wave.",
            kernel + """    const int dst = blockDim.x * blockIdx.x + threadIdx.x;
    if (dst >= n) return;
    y[dst] = x[n - 1 - dst];
}""", "n - 1 - dst", "n - dst", lambda xs: xs[::-1])
    fixture(held, "hip-diff", "hip", "Fix the gfx90a HIP adjacent difference, with zero at the last element.",
            kernel + """    const int i = threadIdx.x + blockIdx.x * 64;
    if (i < n) y[i] = i + 1 < n ? x[i+1] - x[i] : 0;
}""", "x[i+1] - x[i]", "x[i] - x[i+1]",
            lambda xs: [b-a for a, b in zip(xs, xs[1:])] + ([0] if xs else []))
    return train, held


def load_traces(path):
    """Load JSONL Repair objects with data-only [input, expected] cases.

    The entry point is repair(xs) for Python, int repair(const int*, int) for C++,
    and __global__ void repair(const int*, int, int*) for HIP.
    """
    rows = []
    with path.open() as stream:
        for index, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(Repair(**json.loads(line)))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{index}: invalid repair trace") from exc
    return rows


# Apply the network restriction before exec, without a preexec_fn in the training process.
_ISOLATE = r"""
import ctypes as c
import os
import resource
import sys
lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.argtypes = [c.c_uint32]
lib.seccomp_init.restype = c.c_void_p
lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
lib.seccomp_load.argtypes = [c.c_void_p]
ctx = lib.seccomp_init(0x7fff0000)
if not ctx:
    raise RuntimeError("Unable to initialize verifier seccomp")
for name in (b"socket", b"socketpair", b"socketcall", b"io_uring_setup"):
    nr = lib.seccomp_syscall_resolve_name(name)
    if nr >= 0 and lib.seccomp_rule_add(ctx, 0x00050001, nr, 0):
        raise RuntimeError("Unable to install verifier syscall rule")
if lib.seccomp_load(ctx):
    raise RuntimeError("Unable to load verifier syscall rules")
resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
os.execvp(sys.argv[1], sys.argv[1:])
"""


def _run_isolated(command, root, stdin, timeout):
    with tempfile.TemporaryFile() as output:
        child = subprocess.Popen(
            [sys.executable, "-I", "-c", _ISOLATE, *command],
            cwd=root, env={"PATH": os.defpath, "LANG": "C", "HOME": str(root)},
            stdin=subprocess.PIPE, stdout=output, stderr=output, start_new_session=True,
        )
        try:
            child.communicate(stdin.encode(), timeout=timeout)
            output.seek(0)
            return child.returncode, output.read(65536).decode(errors="replace").strip()
        except subprocess.TimeoutExpired:
            return -1, "Verifier timed out"
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


_HIP_SHIM = """
#define __global__
#define __device__
#define __host__
struct Dim { int x; };
static Dim blockIdx, threadIdx, blockDim{64};
"""

_NATIVE_DRIVER = r"""
int main() {
    int n;
    while (std::cin >> n) {
        std::vector<int> values(n + 64, -99999);
        for (int i = 0; i < n; ++i) std::cin >> values[i];
#ifdef SELF_HIP
        std::vector<int> result(n + 64, -99999);
        for (int i = 0; i < n + (64 - n % 64) % 64; ++i) {
            blockIdx.x = i / 64;
            threadIdx.x = i % 64;
            repair(values.data(), n, result.data());
        }
        std::cout << '[';
        for (int i = 0; i < n; ++i) std::cout << (i ? "," : "") << result[i];
        for (int i = n; i < n + 64; ++i) if (result[i] != -99999) return 2;
        std::cout << "]\n";
#else
        std::cout << repair(values.data(), n) << '\n';
#endif
    }
}
"""


def source_code(answer, item):
    answer = answer.strip()
    if answer.startswith("```"):
        return code_sandbox.extract_code_block(answer, item.fence)
    return answer


def verify(item: Repair, answer: str) -> dict:
    code = source_code(answer, item)
    if not code:
        return {"passed": False, "error_type": "empty", "feedback": "No replacement source received."}
    with tempfile.TemporaryDirectory(prefix="selfforge-") as directory:
        root = Path(directory)
        if item.language == "python":
            try:
                compile(ast.parse(code), "<repair>", "exec")
            except (SyntaxError, ValueError) as exc:
                return {"passed": False, "error_type": "syntax", "feedback": str(exc)}
            (root / "solution.py").write_text(code, encoding="utf-8")
            (root / "driver.py").write_text(
                "import json, sys\nfrom solution import repair\n"
                "for x in json.load(sys.stdin): print(json.dumps(repair(x), allow_nan=False))\n",
                encoding="utf-8",
            )
            command = [sys.executable, "-B", "driver.py"]
            stdin = json.dumps([x for x, _ in item.cases])
        else:
            shim = "#define SELF_HIP\n" + _HIP_SHIM if item.language == "hip" else ""
            (root / "solution.cpp").write_text(
                "#include <iostream>\n#include <vector>\n" + shim + code + "\n" + _NATIVE_DRIVER,
                encoding="utf-8",
            )
            status, diagnostic = _run_isolated(
                ["g++", "-std=c++17", "-O1", "-fstack-protector-strong", "-o", "repair", "solution.cpp"],
                root, "", 12,
            )
            if status:
                return {"passed": False, "error_type": "compile", "feedback": diagnostic[:700]}
            command = ["./repair"]
            stdin = "\n".join(" ".join(map(str, [len(x), *x])) for x, _ in item.cases)

        status, diagnostic = _run_isolated(command, root, stdin, 4)
        if status:
            return {"passed": False, "error_type": "execution",
                    "feedback": diagnostic[-700:] or f"Verifier process exited with status {status}."}
        try:
            results = [json.loads(line) for line in diagnostic.splitlines()]
        except ValueError:
            results = []
        if len(results) != len(item.cases):
            return {"passed": False, "error_type": "output", "feedback": "Missing or malformed results."}
        for index, (got, (_, want)) in enumerate(zip(results, item.cases)):
            if got != want:
                return {"passed": False, "error_type": "wrong_answer",
                        "feedback": f"Case {index} disagreed with the reference (received {got!r})."[:700]}
    return {"passed": True, "error_type": "", "feedback": ""}


def _row(item):
    return {"id": item.id, "source": item.source, "text": item.prompt + "\n" + item.answer}


def decontaminate(train, held, guards=GUARDS):
    sealed = [{**_row(item), "suite": REPAIR_SUITE} for item in held]
    sealed += [{"id": guard.id, "suite": guard.suite,
                "text": guard.prompt + "\n" + json.dumps(guard.expected)} for guard in guards]
    result = stack.run_four_stage_decontamination([_row(item) for item in train], sealed)
    print(json.dumps({"decontamination": result.receipt, "dropped": result.dropped}), flush=True)
    # Stack deduplication operates on text. IDs and exact component reuse are checked separately.
    kept_ids = {row["id"] for row in result.retained}
    retained = [item for item in train if item.id in kept_ids]
    return retained, {**result.receipt, "dropped": result.dropped}


def check_structure(item, sealed_ids=(), sealed_hashes=()):
    """Structural G1–G4 checks. G5 checks the rendered mask and G6 checks split isolation."""
    if any(not isinstance(s, str) or not s.strip()
           for s in (item.id, item.source, item.task, item.buggy, item.fixed)):
        return "G1: empty repair field"
    if item.language not in ("hip", "cpp", "python"):
        return "G1: unsupported repair language"
    if item.fixed.strip() in item.task or any(
        re.search(r"<\|[^\n]+?\|>|</?think>", text) for text in (item.task, item.buggy, item.fixed)
    ):
        return "G1: privileged reference or chat control token in trace"
    if re.sub(r"\s+", "", item.buggy) == re.sub(r"\s+", "", item.fixed):
        return "G2: unchanged repair"
    if not isinstance(item.cases, list) or not item.cases or any(
        not isinstance(case, list) or len(case) != 2 or not isinstance(case[0], list)
        or any(type(value) is not int or abs(value) > 32767 for value in case[0])
        for case in item.cases
    ) or len({tuple(case[0]) for case in item.cases}) < 2:
        return "G2: missing distinct verifier cases"
    if all(want == item.cases[0][1] for _, want in item.cases):
        return "G2: constant-output verifier cases"
    if item.id in sealed_ids or any(stack.norm_hash(component) in sealed_hashes
                                   for component in (item.task, item.buggy, item.fixed)):
        return "G6: held-out component or ID overlap"
    target = verify(item, item.answer)
    if not target["passed"]:
        gate = "G3" if target["error_type"] in ("syntax", "compile") else "G4"
        return f"{gate}: {target['error_type']}: {target['feedback']}"
    if verify(item, item.buggy)["passed"]:
        return "G4: verifier accepts the planted bug"
    return None


def prepare_corpus(traces=None):
    train, held = builtin_corpus()
    if traces is not None:
        train.extend(load_traces(traces))
    ids = [item.id for item in train]
    if len(set(ids)) != len(ids):
        raise ValueError("G6: duplicate training IDs")
    train, receipt = decontaminate(train, held)
    sealed_ids = {item.id for item in held} | {guard.id for guard in GUARDS}
    sealed_hashes = {stack.norm_hash(text) for item in held for text in
                     (item.task, item.buggy, item.fixed)}
    sealed_hashes.update(stack.norm_hash(guard.prompt) for guard in GUARDS)
    sealed_hashes.update(stack.norm_hash(guard.expected if isinstance(guard.expected, str)
                                        else json.dumps(guard.expected, sort_keys=True)) for guard in GUARDS)
    rejected = {}
    verified = []
    for item in train:
        error = check_structure(item, sealed_ids, sealed_hashes)
        if error:
            rejected[item.id] = error
        else:
            verified.append(item)
    for item in held:
        if error := check_structure(item):
            raise ValueError(f"Held-out fixture {item.id}: {error}")
    if {item.language for item in verified} != {"python", "hip", "cpp"}:
        raise ValueError("Verifier filtering must retain Python, C++ and HIP training examples")
    return verified, held, receipt, rejected


def messages(item):
    return [{"role": "user", "content": item.prompt}]


def encoded_example(prompt_ids, response_ids, max_length):
    labels = stack.build_labels(prompt_ids, response_ids)
    if not prompt_ids or not response_ids or len(labels) > max_length or (
        labels != [stack.IGNORE_INDEX] * len(prompt_ids) + list(response_ids)
        or stack.IGNORE_INDEX in response_ids
    ):
        raise ValueError("G5: invalid assistant-only mask or context length")
    return {"prompt_ids": prompt_ids, "response_ids": response_ids,
            "input_ids": prompt_ids + response_ids, "labels": labels}


def evaluate_repair(item, generate, seed):
    conversation = messages(item)
    attempts = []
    for _ in range(2):
        answer = generate(conversation, seed)
        result = verify(item, answer)
        attempts.append({"answer": answer, **result})
        if result["passed"]:
            break
        conversation = [*conversation, {"role": "assistant", "content": answer}, {
            "role": "user", "content": "Verifier error: " + result["feedback"] +
            "\nReturn only the complete corrected source.",
        }]
    return {"id": item.id, "first_pass": attempts[0]["passed"],
            "one_repair": attempts[-1]["passed"], "attempts": attempts}


def paired_statistics(base, lora, seed=42, draws=4000):
    if not base or len(base) != len(lora) or draws < 1:
        raise ValueError("A nonempty paired sample and positive bootstrap draw count are required")
    diffs = [int(y) - int(x) for x, y in zip(base, lora)]
    wins, losses = diffs.count(1), diffs.count(-1)
    discordant = wins + losses
    p_value = min(1.0, Fraction(2 * sum(math.comb(discordant, i)
                                        for i in range(min(wins, losses) + 1)), 2**discordant))
    rng = random.Random(seed)
    n = len(diffs)
    boot = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return {"n": n, "base": sum(base) / n, "lora": sum(lora) / n,
            "delta": sum(diffs) / n, "wins": wins, "losses": losses, "mcnemar_p": float(p_value),
            "bootstrap_ci95": [boot[int(q * (draws - 1))] for q in (0.025, 0.975)]}


def evaluate(held, generate, guards=GUARDS):
    outcomes, scores = {}, {}
    for arm in ("base", "lora"):
        outcomes[arm], scores[arm] = {}, {}
        for seed in stack.FIXED_SEEDS:
            def sample(conversation, seed):
                return generate(arm, conversation, seed)

            repair = [evaluate_repair(item, sample, seed) for item in held]
            guard_rows = []
            for guard in guards:
                answer = sample(messages(guard), seed)
                guard_rows.append({"id": guard.id, "suite": guard.suite, "answer": answer,
                                   "passed": guard.passes(answer)})
            counts = {suite: {"pass": sum(row["passed"] for row in guard_rows if row["suite"] == suite),
                              "total": sum(row["suite"] == suite for row in guard_rows)}
                      for suite in stack.GUARD_SUITES}
            outcomes[arm][seed] = {"repair": repair, "guards": guard_rows}
            scores[arm][seed] = {"target": sum(row["one_repair"] for row in repair) / len(repair),
                                 "guards": counts}
    comparison = {}
    for metric in ("first_pass", "one_repair"):
        comparison[metric] = {
            seed: paired_statistics(*[[row[metric] for row in outcomes[arm][seed]["repair"]]
                                      for arm in ("base", "lora")], seed=seed)
            for seed in stack.FIXED_SEEDS
        }
    return {"paired": comparison, "outcomes": outcomes,
            "retention": stack.evaluate_stage_retention(scores["base"], scores["lora"])}


def aligned(size):
    return (size + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, int]  # GGML dimensions, fastest axis first
    data: bytes            # F32 LE


def adapter_metadata(model, revision):
    validate_model(model)
    return {"general.architecture": "qwen3", "general.type": "adapter",
            "general.name": "SelfForge Qwen Repair LoRA",
            "adapter.type": "lora", "adapter.lora.alpha": 32.0,
            "general.base_model.count": 1, "general.base_model.0.repo_url": f"https://huggingface.co/{model}",
            "selfforge.base_revision": revision, "general.alignment": ALIGN}


def read_gguf(path):
    def read(count):
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated GGUF")
        return data

    def unpack(fmt):
        return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))

    def string():
        size, = unpack("Q")
        if size > 65536:
            raise ValueError("Oversized GGUF string")
        return read(size).decode()

    with path.open("rb") as stream:
        if read(4) != b"GGUF":
            raise ValueError("Invalid GGUF magic")
        version, count, nkeys = unpack("IQQ")
        if version != 3 or not 1 <= count <= 8192 or nkeys > 64:
            raise ValueError("Invalid GGUF v3 header")
        metadata = {}
        for _ in range(nkeys):
            key = string()
            kind, = unpack("I")
            if key in metadata or kind not in (4, 6, 8):
                raise ValueError("Invalid GGUF metadata")
            metadata[key] = string() if kind == 8 else unpack({4: "I", 6: "f"}[kind])[0]
        if metadata.get("general.alignment") != ALIGN:
            raise ValueError("Unsupported GGUF alignment")
        directory = {}
        for _ in range(count):
            name = string()
            dims, = unpack("I")
            if dims != 2 or name in directory:
                raise ValueError("Invalid GGUF tensor descriptor")
            width, height, kind, offset = unpack("QQIQ")
            if kind != 0 or min(width, height) < 1 or offset % ALIGN:
                raise ValueError("Invalid GGUF F32 tensor")
            directory[name] = ((width, height), offset)
        start = aligned(stream.tell())
        end = path.stat().st_size
        last = start
        tensors = {}
        for name, (shape, offset) in sorted(directory.items(), key=lambda entry: entry[1][1]):
            size = math.prod(shape) * 4
            if start + offset < last or start + offset + size > end:
                raise ValueError("GGUF tensor data overlaps or is truncated")
            stream.seek(start + offset)
            tensors[name] = Tensor(shape, read(size))
            last = stream.tell()
        if last != end:
            raise ValueError("Unexpected trailing GGUF data")
    return metadata, tensors


def write_gguf(path, metadata, tensors):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    if not tensors:
        raise ValueError("No adapter tensors")
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        elif isinstance(value, float):
            header += struct.pack("<If", 6, value)
        else:
            header += struct.pack("<II", 4, value)
    offset = 0
    for name, tensor in tensors.items():
        if min(tensor.shape) < 1 or len(tensor.data) != math.prod(tensor.shape) * 4:
            raise ValueError(f"Invalid tensor size for {name}")
        header += string(name) + struct.pack("<IQQIQ", 2, *tensor.shape, 0, offset)
        offset += aligned(len(tensor.data))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(header)
            stream.write(bytes(aligned(len(header)) - len(header)))
            for tensor in tensors.values():
                stream.write(bytes(aligned(stream.tell()) - stream.tell()))
                stream.write(tensor.data)
            stream.close()
            if read_gguf(temp) != (metadata, tensors):
                raise ValueError("GGUF readback mismatch")
            digest = sha256(temp)
            temp.replace(path)
            if sha256(path) != digest:
                raise ValueError("GGUF SHA-256 mismatch after publication")
        finally:
            temp.unlink(missing_ok=True)
    return digest


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_adapter(path, model, revision, layers, tensors):
    names = {f"blk.{layer}.{proj}.weight.lora_{suffix}"
             for layer in range(layers) for proj in ATTENTION.values() for suffix in ("a", "b")}
    if not names or names != tensors.keys() or any(
        tensor.shape[-1 if name.endswith("_a") else 0] != 16 for name, tensor in tensors.items()
    ):
        raise ValueError("Export requires every Qwen attention A/B tensor at rank 16")
    return write_gguf(path, adapter_metadata(model, revision), dict(sorted(tensors.items())))


def write_bundle(out, receipt, gguf, log, out_tar=None):
    receipt_path = out / "eval_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    files = (gguf, log, receipt_path)
    sums = out / "SHA256SUMS"
    expected = {p.name: sha256(p) for p in files}
    if expected[gguf.name] != receipt["adapter_sha256"]:
        raise ValueError("Adapter digest disagrees with evaluation receipt")
    sums.write_text("".join(f"{digest}  {name}\n" for name, digest in expected.items()))
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256(out / name) != digest:
            raise ValueError(f"SHA256SUMS verification failed: {name}")
    if out_tar is not None:
        if out_tar.resolve() in {file.resolve() for file in (*files, sums)}:
            raise ValueError("Archive path collides with a bundle artifact")
        with tarfile.open(out_tar, "w:gz" if out_tar.name.endswith((".tar.gz", ".tgz")) else "w") as archive:
            for file in (*files, sums):
                archive.add(file, arcname=file.name)


def atomic_save(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class SpendLog:
    """Exact rational rate × measured run time. Provider invoices may include idle/setup time."""

    def __init__(self, path, rate, dry, start_ns):
        self.path, self.rate, self.dry, self.start_ns = path, rate, dry, start_ns
        self.prior_ns = 0
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["cu_rate_per_hour"] != str(rate):
                        raise ValueError("CU rate changed in existing run ledger")
                    self.prior_ns = row["elapsed_ns"]

    def spend(self):
        elapsed = 0 if self.dry else self.prior_ns + time.monotonic_ns() - self.start_ns
        cu = elapsed * self.rate / (3600 * 10**9)
        return {"elapsed_ns": elapsed, "cu_rate_per_hour": str(self.rate),
                "cu_spend_exact": str(cu), "cu_spend": float(cu)}

    def log(self, phase, **fields):
        row = {"phase": phase, **fields, **self.spend()}
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(row), flush=True)

    def check_budget(self, hours):
        if self.spend()["elapsed_ns"] >= hours * 3600 * 10**9:
            raise TimeoutError("S4 measured runtime reached its configured GPU-hour cap")


def checkpoint(path, trainer, signature, step, smoke=None):
    state = {"signature": signature, "step": step, "smoke": smoke, "trainer": trainer.state()}
    atomic_save(path, lambda stream: trainer.save(state, stream))


def restore(path, trainer, signature):
    state = trainer.load(path)
    if state["signature"] != signature:
        raise ValueError("Checkpoint does not match model, data, or training configuration")
    trainer.restore(state["trainer"])
    return state["step"], state["smoke"]


def step_once(trainer, examples, step, ledger, phase, hours):
    ledger.check_budget(hours)
    loss, grad_norm = trainer.step(examples[(step - 1) % len(examples)])
    if not math.isfinite(loss) or not math.isfinite(grad_norm):
        raise ValueError(f"{phase} step {step}: nonfinite loss or grad norm")
    ledger.log(phase, step=step, loss=loss, grad_norm=grad_norm)
    return loss, grad_norm


def run_smoke(trainer, examples, directory, signature, ledger, hours):
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=directory) as work:
        initial = Path(work) / "initial.ckpt"
        midpoint = Path(work) / "midpoint.ckpt"
        checkpoint(initial, trainer, signature, 0)
        uninterrupted = []
        for step in range(1, 21):
            uninterrupted.append(step_once(trainer, examples, step, ledger, "smoke_continuous", hours))
            if step == 10:
                checkpoint(midpoint, trainer, signature, step)
        final = trainer.fingerprint()
        step, _ = restore(midpoint, trainer, signature)
        if step != 10:
            raise ValueError("Smoke midpoint is not step 10")
        replay = [step_once(trainer, examples, index, ledger, "smoke_resumed", hours)
                  for index in range(step + 1, 21)]
        if replay != uninterrupted[10:] or trainer.fingerprint() != final:
            raise ValueError("20/10 resume smoke diverged")
        restore(initial, trainer, signature)
    return {"passed": True, "continuous_steps": 20, "resume_at": 10, "replayed_steps": 10,
            "bit_exact": True}


class DryTrainer:
    """Deterministic smoke/evaluation fixture with observable, synthetic optimizer state."""

    layers = 1
    revision = "synthetic-dry-run"

    def __init__(self, seed, held):
        self.rng = random.Random(seed)
        self.value = 0
        self.held = {item.prompt: item for item in held}

    def encode(self, item, max_length):
        return encoded_example(list(item.prompt.encode()), list(item.answer.encode()), max_length)

    def step(self, example):
        self.value += len(example["response_ids"]) + self.rng.randrange(32)
        return 1 / (1 + self.value), 1 / (1 + len(example["response_ids"]))

    def state(self):
        return {"weight": self.value, "rng": list(self.rng.getstate()[1])}

    def restore(self, state):
        self.value = state["weight"]
        self.rng.setstate((3, tuple(state["rng"]), None))

    def fingerprint(self):
        return self.state()

    @staticmethod
    def save(state, stream):
        stream.write(json.dumps(state, sort_keys=True).encode())

    @staticmethod
    def load(path):
        return json.loads(path.read_bytes())

    def generate(self, arm, conversation, seed):
        prompt = conversation[0]["content"]
        if prompt in self.held:
            item = self.held[prompt]
            if arm == "lora" and (len(conversation) > 1 or item.language == "python"):
                return item.answer
            return item.buggy
        guard = next(guard for guard in GUARDS if guard.prompt == prompt)
        return guard.expected if isinstance(guard.expected, str) else json.dumps(guard.expected)

    def tensors(self):
        return {f"blk.0.{proj}.weight.lora_{suffix}":
                Tensor((16, 16), struct.pack("<256f", *([self.value / 65536] * 256)))
                for proj in ATTENTION.values() for suffix in ("a", "b")}


class CudaTrainer:
    def __init__(self, args):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("S4 training requires one visible BF16-capable CUDA GPU")
        self.torch = torch
        self.get_adapter = get_peft_model_state_dict
        self.set_adapter = set_peft_model_state_dict
        torch.manual_seed(args.seed)
        torch.use_deterministic_algorithms(True)
        config = AutoConfig.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
        if config.model_type != "qwen3" or config.architectures != ["Qwen3ForCausalLM"]:
            raise ValueError("Expected the dense Qwen3 decoder architecture")
        self.revision = getattr(config, "_commit_hash", None)
        if not self.revision:
            from huggingface_hub import HfApi
            self.revision = HfApi().model_info(args.model, revision=args.revision).sha
        if not self.revision or not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("A resolved Hugging Face model commit is required")
        self.layers = config.num_hidden_layers
        spec = lora_spec(self.layers, args.rank)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=self.revision, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(
            args.model, revision=self.revision, config=config, torch_dtype=torch.bfloat16,
            attn_implementation="eager", trust_remote_code=False,
        ).to("cuda")
        self.model = get_peft_model(base, LoraConfig(
            r=spec["r"], lora_alpha=spec["lora_alpha"], target_modules=spec["target_modules"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        ))
        self.params = [param for param in self.model.parameters() if param.requires_grad]
        if len(self.params) != self.layers * len(ATTENTION) * 2:
            raise ValueError("Unexpected count of trainable uniform attention LoRA matrices")
        self.opt = torch.optim.AdamW(self.params, lr=args.learning_rate, foreach=False, fused=False)
        self.max_new_tokens = args.max_new_tokens

    def prompt_ids(self, conversation):
        return self.tokenizer.apply_chat_template(
            conversation, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
        )

    def encode(self, item, max_length):
        prompt = self.prompt_ids(messages(item))
        response = self.tokenizer.encode(item.answer, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return encoded_example(prompt, response, max_length)

    def step(self, example):
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        ids = self.torch.tensor([example["input_ids"]], device="cuda")
        labels = self.torch.tensor([example["labels"]], device="cuda")
        loss = self.model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        norm = self.torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.torch.cuda.synchronize()
        return loss.item(), norm.item()

    def state(self):
        return {"adapter": self.get_adapter(self.model), "optimizer": self.opt.state_dict(),
                "rng": self.torch.get_rng_state(), "cuda_rng": self.torch.cuda.get_rng_state()}

    def restore(self, state):
        self.set_adapter(self.model, state["adapter"])
        self.opt.load_state_dict(state["optimizer"])
        self.torch.set_rng_state(state["rng"])
        self.torch.cuda.set_rng_state(state["cuda_rng"])

    def fingerprint(self):
        def signature(value):
            if isinstance(value, self.torch.Tensor):
                raw = value.detach().cpu().contiguous().reshape(-1).view(self.torch.uint8).numpy().tobytes()
                return str(value.dtype), tuple(value.shape), hashlib.sha256(raw).hexdigest()
            if isinstance(value, dict):
                return {key: signature(item) for key, item in value.items()}
            if isinstance(value, list):
                return [signature(item) for item in value]
            return value
        return signature(self.state())

    def save(self, state, stream):
        self.torch.save(state, stream)

    def load(self, path):
        return self.torch.load(path, map_location="cpu", weights_only=True)

    def generate(self, arm, conversation, seed):
        self.model.eval()
        torch = self.torch
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            ids = torch.tensor([self.prompt_ids(conversation)], device="cuda")
            with self.model.disable_adapter() if arm == "base" else nullcontext():
                output = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                    do_sample=True, temperature=0.2, top_p=0.95, top_k=0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        return self.tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)

    def kld(self, held):
        """Base-to-LoRA full-vocabulary next-token KL at each held-out prompt boundary."""
        self.model.eval()
        rows = {}
        with self.torch.inference_mode():
            for item in held:
                ids = self.torch.tensor([self.prompt_ids(messages(item))], device="cuda")
                with self.model.disable_adapter():
                    base = self.model(input_ids=ids, use_cache=False).logits[0, -1].float().log_softmax(-1)
                lora = self.model(input_ids=ids, use_cache=False).logits[0, -1].float().log_softmax(-1)
                rows[item.id] = (base.exp() * (base - lora)).sum().item()
        return {"base_to_lora_nats": rows, "mean_nats": sum(rows.values()) / len(rows)}

    def tensors(self):
        tensors = {}
        for name, value in self.get_adapter(self.model).items():
            match = re.fullmatch(
                r"base_model\.model\.model\.layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.weight", name
            )
            if not match or match[2] not in ATTENTION:
                raise ValueError(f"Unmapped Qwen3 PEFT tensor: {name}")
            key = f"blk.{match[1]}.{ATTENTION[match[2]]}.weight.lora_{match[3].lower()}"
            array = value.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False)
            tensors[key] = Tensor(tuple(reversed(array.shape)), array.tobytes())
        return tensors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--smoke", required=True, action="store_true", help="Require bit-exact 20/10 resume gate")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--drive-dir", type=Path, required=True, help="Persistent checkpoint and step ledger directory")
    parser.add_argument("--out-dir", type=Path, default=Path("selfforge-output"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--token-budget", type=int, default=12000, help="Assistant tokens over all training steps")
    parser.add_argument("--cu-per-hour", type=Fraction, help="Colab allocation rate for this GPU")
    parser.add_argument("--max-gpu-hours", type=Fraction, default=Fraction(4))
    args = parser.parse_args(argv)
    try:
        validate_model(args.model)
        lora_spec(1, args.rank)
        if not args.dry_run and (args.cu_per_hour is None or args.cu_per_hour <= 0):
            raise ValueError("CUDA runs require a positive --cu-per-hour rate")
        if not 0 < args.max_gpu_hours <= 4 or min(args.steps, args.max_length, args.max_new_tokens,
                                                  args.token_budget) < 1:
            raise ValueError("Positive limits are required, with GPU-hours capped at four")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("Use a positive finite learning rate")
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    start_ns = time.monotonic_ns()
    args = parse_args(argv)
    args.drive_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.drive_dir / "training.ckpt"
    ledger = SpendLog(args.drive_dir / "step_metrics.jsonl",
                      Fraction(0) if args.dry_run else args.cu_per_hour, args.dry_run, start_ns)
    train, held, decontam, rejected = prepare_corpus(args.traces)
    trainer = DryTrainer(args.seed, held) if args.dry_run else CudaTrainer(args)
    examples = [trainer.encode(item, args.max_length) for item in train]
    training_schedule = [examples[step % len(examples)] for step in range(args.steps)]
    budget = stack.token_budget_report(training_schedule, args.token_budget)
    if not budget["within_budget"]:
        raise ValueError("G5: assistant-only training token budget exceeded")
    config = {"task": TASK, "schema": 1, "model": args.model, "revision": trainer.revision,
              "dry_run": args.dry_run, "seed": args.seed, "learning_rate": args.learning_rate,
              "max_length": args.max_length, "max_new_tokens": args.max_new_tokens,
              "lora": lora_spec(trainer.layers, args.rank)}
    data = {"train": [asdict(item) for item in train], "heldout": [asdict(item) for item in held],
            "guards": [asdict(guard) for guard in GUARDS], "tokens": examples}
    data_sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    config["corpus_and_tokens_sha256"] = data_sha
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if checkpoint_path.exists():
        step, smoke = restore(checkpoint_path, trainer, signature)
        if not smoke or not smoke["passed"] or step > args.steps:
            raise ValueError("Checkpoint is missing a passed smoke gate or exceeds the requested step")
    else:
        step = 0
        smoke = run_smoke(trainer, examples, args.drive_dir, signature, ledger, args.max_gpu_hours)
        checkpoint(checkpoint_path, trainer, signature, step, smoke)
    for index in range(step + 1, args.steps + 1):
        step_once(trainer, examples, index, ledger, "train", args.max_gpu_hours)
        checkpoint(checkpoint_path, trainer, signature, index, smoke)

    def generate(arm, conversation, seed):
        ledger.check_budget(args.max_gpu_hours)
        return trainer.generate(arm, conversation, seed)

    evaluation = evaluate(held, generate)
    ledger.check_budget(args.max_gpu_hours)
    kld = None if args.dry_run else trainer.kld(held)
    gguf = args.out_dir / "qwen3-repair-lora.gguf"
    digest = export_adapter(gguf, args.model, trainer.revision, trainer.layers, trainer.tensors())
    ledger.log("complete", step=args.steps)
    log = args.out_dir / ledger.path.name
    if log.resolve() != ledger.path.resolve():
        atomic_save(log, lambda stream: stream.write(ledger.path.read_bytes()))
    receipt = {**config, "steps": args.steps, "resume_from_step": step, "smoke": smoke,
               "token_budget": budget, "decontamination": decontam, "rejected": rejected,
               "train_ids": [item.id for item in train], "heldout_ids": [item.id for item in held],
               "structural_gates": dict.fromkeys(("G1", "G2", "G3", "G4", "G5", "G6"), True),
               "adapter_sha256": digest, "cu": ledger.spend(),
               "cu_basis": "configured allocation rate times measured script elapsed time",
               "evaluation": evaluation, "full_vocab_kld": kld,
               "verifier_backends": {"hip": "CPU wave64 index shim", "cpp": "host g++", "python": "CPython"},
               "retention_target": "first pass or one verifier-informed repair"}
    write_bundle(args.out_dir, receipt, gguf, log, args.out_tar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
