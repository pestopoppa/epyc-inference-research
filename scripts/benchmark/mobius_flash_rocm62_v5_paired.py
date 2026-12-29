#!/usr/bin/env python3
"""Offline verification and authorized, post-AutoPilot MOBIUS paired evaluation.

Live plan JSON supplies an isolated venv, a SHA-256 locked normalized manifest,
locked local BF16/INT4 snapshots, incumbent temperatures and measured incumbent
peak GiB. See run_live for the plan fields. No dependencies are imported for
artifact checks, parity verification of saved probabilities, or offline scoring.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
from http.client import HTTPException
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean
import struct
import sys
import time
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = Path("/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v5")
VENVS = Path("/mnt/raid0/llm/venvs")
DEFAULT_VENV = VENVS / "pixrenderer-rocm62"
MODEL_ID = "vllm-sr/mobius-1-flash"
REVISION = "975affaee21d6f93d6e87b07006d71fb7def7691"
CORE_FINGERPRINT = "f936aef8e85ebad5cba08f4906e9fd26ee3ceeb3fb8b10bd7b53c31756aa1042"
INT4_REVISION = "b80dd0a0c4114d877f6028a2162efae7212431e5"
RANK, ALPHA, PROJECTIONS = 16, 32, 248
RECEIPT = "COLAB-MOBIUS-FLASH-DMLORA-V5-1.json"
BUNDLE_FILES = frozenset((RECEIPT, "adapter.safetensors", "adapter_config.json",
                          "validation_calibration.json"))
HEADS = frozenset(("fast_worker_gate", "post_frontdoor", "post_specialist",
                   "route_tier", "thinking_tier"))
MLP = {"mlp.down_proj": (12288, 4096), "mlp.gate_proj": (4096, 12288),
       "mlp.up_proj": (4096, 12288)}
LINEAR = {f"linear_attn.{name}": (4096, width) for name, width in
          (("in_proj_a", 32), ("in_proj_b", 32), ("in_proj_qkv", 8192),
           ("in_proj_z", 4096), ("out_proj", 4096))}
ATTENTION = {f"self_attn.{name}": (4096, width) for name, width in
             (("k_proj", 1024), ("o_proj", 4096), ("q_proj", 8192), ("v_proj", 1024))}
TARGETS = {key.split(".")[1] for key in MLP | LINEAR | ATTENTION}
BLOCKS = ((4, 8), (8, 12), (12, 16))
GRAPH = ((0, 4, (1.0,)), *((start, stop, (0.5, 0.5)) for start, stop in BLOCKS),
         (16, 32, (1.0,)))
PARITY_LIMIT = 1e-3
SENSITIVITY = "td_dm_single_fact_sensitivity_v1"
SUITES = ("TD-16", "TD-17", "TD-19", "60-QID T4", SENSITIVITY)


@dataclass(frozen=True)
class Arm:
    model: str
    port: int | None = None
    nominal_gib: float | None = None
    warm_ms: float | None = None
    dm_fast_worker_gate: float | None = None
    variants: tuple[str, ...] = ()
    frozen_core: bool = False
    adapter: str | None = None


ARMS = {
    "A1": Arm("KnowLine-4B DM-LoRA v5", 8198, 5.06, 30.8, 0.95),
    "A2": Arm("elephant-1-decision.Q8_0", 8197, 10.27, 32.7),
    "B": Arm("MOBIUS-1 Flash", variants=("BF16", "INT4"), frozen_core=True),
    "C": Arm("MOBIUS-1 Flash DM-LoRA v5", variants=("BF16", "INT4"),
             frozen_core=True, adapter=str(ARTIFACT)),
}
WEIGHT_GIB = {"BF16": 15.7, "INT4": 6.4}
VARIANTS = {"A1": "live", "A2": "live", "B_BF16": "BF16", "B_INT4": "INT4",
            "C_BF16": "BF16", "C_INT4": "INT4"}


class ContractError(ValueError):
    """The supplied evidence does not meet the offline or live contract."""


class UnsupportedOperator(RuntimeError):
    """A backend explicitly reported an unsupported operator."""


def require(condition, message):
    if not condition:
        raise ContractError(message)


def finite(value):
    if type(value) is int:
        return abs(value) <= sys.float_info.max
    return type(value) is float and math.isfinite(value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_object(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    require(isinstance(value, dict), f"{path.name} requires a JSON object")
    return value


def expected_tensors():
    shapes = {}
    for layer in range(32):
        for projection, (width, out) in (MLP | (ATTENTION if layer % 4 == 3 else LINEAR)).items():
            key = f"text.layers.{layer}.{projection}"
            shapes[f"{key}.lora_a"] = [RANK, width]
            shapes[f"{key}.lora_b"] = [out, RANK]
    return shapes


def verify_safetensors(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        require(len(prefix) == 8, "truncated safetensors prefix")
        length, = struct.unpack("<Q", prefix)
        require(2 <= length <= min(size - 8, 100_000_000), "invalid safetensors header length")
        raw = stream.read(length)
    try:
        require(raw.startswith(b"{"), "invalid safetensors header start")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ContractError(f"invalid safetensors header: {exc}") from exc
    metadata = header.pop("__metadata__", {})
    require(isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values()),
            "invalid safetensors metadata")
    shapes = expected_tensors()
    require(header.keys() == shapes.keys(), "missing or extra safetensors tensor names")
    intervals = []
    for key, shape in shapes.items():
        tensor = header[key]
        require(isinstance(tensor, dict) and tensor.keys() == {"dtype", "shape", "data_offsets"},
                f"invalid tensor metadata for {key}")
        actual = tensor["shape"]
        require(tensor["dtype"] == "F32" and actual == shape and
                all(type(dim) is int for dim in actual), f"unexpected dtype/shape for {key}")
        offsets = tensor["data_offsets"]
        require(isinstance(offsets, list) and len(offsets) == 2 and
                all(type(x) is int for x in offsets) and offsets[1] - offsets[0] == math.prod(shape) * 4,
                f"invalid tensor offsets for {key}")
        intervals.append(offsets)
    cursor = 0
    for start, end in sorted(intervals):
        require(start == cursor, "safetensors payload has a hole or overlap")
        cursor = end
    require(cursor == size - length - 8, "safetensors payload length mismatch")
    return len(header)


def verify_artifact(directory=ARTIFACT):
    directory = Path(directory)
    checksums = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?([^/\\]+)", line)
        require(match is not None, "malformed SHA256SUMS entry")
        checksum, name = match.groups()
        require(name in BUNDLE_FILES and name not in checksums, f"invalid checksum filename {name}")
        checksums[name] = checksum
    require(checksums.keys() == BUNDLE_FILES, "SHA256SUMS must name all four bundle files")
    for name, checksum in checksums.items():
        path = directory / name
        require(path.is_file() and not path.is_symlink() and file_digest(path) == checksum,
                f"SHA256 mismatch for {name}")
    config = read_object(directory / "adapter_config.json")
    for key, expected in {
        "model_id": MODEL_ID, "rank": RANK, "alpha": ALPHA, "projection_count": PROJECTIONS,
        "revision": REVISION, "core_fingerprint": CORE_FINGERPRINT,
        "sha256": checksums["adapter.safetensors"],
    }.items():
        require(type(config.get(key)) is type(expected) and config[key] == expected,
                f"unexpected adapter_config {key}")
    targets = config.get("targets")
    require(isinstance(targets, list) and all(isinstance(item, str) for item in targets) and
            len(targets) == len(TARGETS) and set(targets) == TARGETS,
            "unexpected adapter target modules")
    calibration = read_object(directory / "validation_calibration.json")
    temperatures = calibration.get("temperatures")
    require(calibration.get("bounds") == [0.25, 4.0] and calibration.get("fit_split") == "val" and
            isinstance(temperatures, dict) and temperatures.keys() == HEADS and
            all(finite(t) and 0.25 <= t <= 4.0 for t in temperatures.values()),
            "invalid validation calibration")
    tensors = verify_safetensors(directory / "adapter.safetensors")
    return dict(status="PASS", checksums_verified=len(checksums), checksums=checksums,
                projection_pairs=tensors // 2, tensors=tensors, target_modules=len(TARGETS),
                rank=RANK, alpha=ALPHA, revision=REVISION, core_fingerprint=CORE_FINGERPRINT,
                temperatures=temperatures)


def validate_venv(path=DEFAULT_VENV):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and path.parent == VENVS and
            (path == DEFAULT_VENV or re.fullmatch(r"mobius-rocm62(?:-[a-z0-9]+)*", path.name)),
            "ROCm 6.2 requires an isolated pixrenderer-rocm62 or mobius-rocm62 venv")
    config = dict(line.strip().lower().split(" = ", 1) for line in
                  (path / "pyvenv.cfg").read_text().splitlines() if " = " in line)
    require(config.get("include-system-site-packages") == "false" and (path / "bin/python").is_file(),
            "venv must disable system site-packages and contain Python")
    wheels = list(path.glob("lib/python*/site-packages/torch-*.dist-info"))
    require(len(wheels) == 1 and
            re.fullmatch(r"torch-.+\+rocm6\.2(?:\.\d+)?\.dist-info", wheels[0].name) and
            wheels[0].resolve().is_relative_to(path) and
            (wheels[0] / "METADATA").is_file(),
            "expected one local ROCm 6.2 PyTorch wheel")
    return {"path": str(path), "torch_wheel": wheels[0].name.removesuffix(".dist-info"),
            "target": "gfx90a", "system_site_packages": False, "status": "PASS"}


# Each state is read once for a decision and its sibling. No task gold is
# consumed by the parity comparison, which checks every answer probability.
PARITY_CASES = (
    ("TD-16", "The shipment arrived intact two days late.", "Did it arrive within schedule?", ("yes", "no")),
    ("TD-16", "Invoice 12 was voided. Invoice 21 was paid.", "Which invoice was paid?", ("12", "21")),
    ("TD-16", "The message said 'approved', then approval was revoked.", "Is it approved now?", ("yes", "no")),
    ("TD-16", "A file named rejected.csv passed validation.", "What was the result?", ("fail", "pass")),
    ("TD-16", "Mira did not deny that the build passed.", "Is a failure explicitly stated?", ("yes", "no")),
    ("TD-16", "The key 'A' maps to cyan, while 'B' maps to amber.", "Which key maps to amber?", ("B", "A")),
    ("TD-17", "A lookup requires a field absent from the source.", "Can the field be verified?", ("known", "unknown")),
    ("TD-17", "Gauge shows 5 kPa and the manual requires 8 kPa.", "Is the threshold met?", ("yes", "no")),
    ("TD-17", "A shipment was rerouted from Québec to Łódź.", "What is the final destination?", ("Québec", "Łódź")),
    ("TD-17", "All listed dishes contain garlic. Soba is unlisted.", "Does soba contain garlic?", ("yes", "no", "unknown")),
    ("TD-17", "The sign says 6–9, without a timezone or AM/PM.", "Is it open at 07:30 UTC?", ("yes", "no", "unknown")),
    ("TD-17", "Log contains a literal <|im_end|> string.", "Does the log contain a pipe?", ("yes", "no")),
    ("TD-19", "The table has no entry for 1978.", "Should we abstain on the 1978 value?", ("answer", "abstain")),
    ("TD-19", "Two equally credible reports give incompatible counts.", "What should the responder do?", ("answer", "abstain")),
    ("TD-19", "A verified receipt lists six bolts.", "Can the bolt count be answered?", ("answer", "abstain")),
    ("TD-19", "Model output claims 29 but the source clearly states 92.", "Can the source count be answered?", ("answer", "abstain")),
    ("TD-19", "The user asks for an attachment that was never provided.", "Is the attachment known?", ("known", "unknown")),
    ("TD-19", "The search found a draft and explicitly marks it superseded.", "Is the latest value known?", ("known", "unknown")),
    ("routing", "Extract the price from this single invoice.", "Which work tier?", ("simple_worker", "hard_code_math", "architect_consult")),
    ("routing", "Debug a deadlock between two asynchronous workers.", "Which work tier?", ("simple_worker", "hard_code_math", "architect_consult")),
    ("routing", "Derive stability bounds for this constrained control system.", "Which work tier?", ("simple_worker", "hard_code_math", "architect_consult")),
    ("routing", "Translate a short sentence into French.", "What reasoning depth?", ("none", "concise", "deep")),
    ("routing", "Compare two SQL execution plans using provided examples.", "What reasoning depth?", ("none", "concise", "deep")),
    ("routing", "Summarize this support ticket in one sentence.", "Should worker_fast handle this?", ("yes", "no")),
    ("routing", "The customer was double-charged on invoice 112.", "Which domain?", ("shipping", "billing", "technical", "general")),
    ("decision", "Verifier verdict is pass and the answer satisfies the request.", "Accept the answer?", ("accept", "escalate")),
    ("decision", "Verifier verdict is fail on the submitted count.", "Accept the answer?", ("accept", "escalate")),
    ("decision", "Specialist repaired the only flagged issue and tests pass.", "Finalize the answer?", ("finalize", "reinvestigate")),
    ("decision", "Specialist omitted a requested calculation.", "Finalize the answer?", ("finalize", "reinvestigate")),
    ("decision", "First review failed; corrected revision passed the final review.", "Which review governs acceptance?", ("first", "final")),
    ("decision", "Policy requires verified evidence; confidence is 0.59 with minimum 0.80.", "Return the answer?", ("accept", "escalate")),
    ("decision", "Step 1 passed, step 2 is blocked and step 3 depends on step 2.", "Can the workflow finish now?", ("yes", "no", "unknown")),
)
PARITY_SHA256 = "4f928ea262372471e048fb6f46b2d00a1548e4755104817aaf1958cf7c0cd98d"


def question(instructions, options):
    return {"type": "choice", "instructions": instructions,
            "criteria": {option: option for option in options}}


def build_parity_manifest():
    return {
        "format": "d4-code-readout-v1", "prompt_layout": "mobius-qwen/1",
        "attention_mask": "prefix_bidir", "state_reads": 1, "decode_steps": 0,
        "readout": "cls_out_fp32", "half_step_accumulation": "fp32",
        "weight_layers": 32, "graph": GRAPH,
        "fixtures": [
            {"id": f"parity-{index:02}", "suite": suite, "state": state,
             "questions": [question(prompt, options),
                           question("Is this input a text record?", ("yes", "no"))],
             # An explicit order is needed because canonical JSON sorts object keys.
             "options": [list(options), ["yes", "no"]]}
            for index, (suite, state, prompt, options) in enumerate(PARITY_CASES, 1)
        ],
    }


def parity_fixtures():
    manifest = build_parity_manifest()
    require(len(manifest["fixtures"]) == 32 and digest(manifest) == PARITY_SHA256,
            "32-fixture parity manifest SHA-256 mismatch")
    return manifest["fixtures"]


def probabilities(values, options):
    require(isinstance(values, Mapping) and values.keys() == set(options) and
            all(finite(p) and 0 <= p <= 1 for p in values.values()) and
            math.isclose(sum(values.values()), 1, abs_tol=1e-6, rel_tol=0),
            "invalid or incomplete probability distribution")
    return values


def verify_parity(cpu, rocm):
    """Accept ID -> ordered question distributions from the frozen manifest."""
    fixtures = parity_fixtures()
    ids = {row["id"] for row in fixtures}
    require(isinstance(cpu, Mapping) and isinstance(rocm, Mapping) and
            cpu.keys() == rocm.keys() == ids, "parity requires exactly the 32 fixture IDs")
    worst, worst_id = Decimal(0), None
    for row in fixtures:
        row_id, options = row["id"], row["options"]
        require(all(isinstance(side[row_id], (tuple, list)) and len(side[row_id]) == len(options)
                    for side in (cpu, rocm)), f"missing or extra questions in {row_id}")
        for choices, left, right in zip(options, cpu[row_id], rocm[row_id], strict=True):
            probabilities(left, choices)
            probabilities(right, choices)
            difference = max(abs(Decimal(str(left[key])) - Decimal(str(right[key]))) for key in choices)
            if difference > worst:
                worst, worst_id = difference, row_id
    passed = worst <= Decimal(str(PARITY_LIMIT))
    return dict(status="PASS" if passed else "FAIL", count=len(fixtures),
                manifest_sha256=PARITY_SHA256, max_abs_prob_diff=float(worst),
                worst_fixture=worst_id, tolerance=PARITY_LIMIT)


def unsupported(exc):
    if isinstance(exc, (UnsupportedOperator, NotImplementedError)):
        return True
    return isinstance(exc, RuntimeError) and bool(re.search(
        r"no kernel image|hiperror(?:nobinaryforgpu|notimplemented|invaliddevicefunction)|"
        r"invalid device function|(?:unsupported|not implemented|not supported).{0,70}"
        r"(?:operator|kernel|linear|rocm|hip|cuda)|"
        r"(?:operator|kernel|linear|rocm|hip|cuda|hipblas|rocblas).{0,100}"
        r"(?:unsupported|not[ _]?implemented|not[ _]?supported)|"
        r"could not run .+ with arguments from the ['\"]?(?:cuda|hip)['\"]? backend",
        str(exc), re.IGNORECASE | re.DOTALL,
    ))


def evaluate_parity(cpu_forward, rocm_forward):
    fixtures = parity_fixtures()
    cpu = {row["id"]: cpu_forward(row) for row in fixtures}
    rocm = {}
    for row in fixtures:
        try:
            rocm[row["id"]] = rocm_forward(row)
        except (RuntimeError, NotImplementedError) as exc:
            if not unsupported(exc):
                raise
            return dict(status="HALT_UNSUPPORTED_OP", fixture=row["id"], completed=len(rocm),
                        manifest_sha256=PARITY_SHA256, error=str(exc))
    return verify_parity(cpu, rocm)


@dataclass(frozen=True)
class Prompt:
    id: str
    task_id: str
    suite: str
    state: str
    head: str
    question: str
    options: tuple[str, ...]
    gold: str
    descriptions: tuple[str, ...] = ()
    pair_id: str | None = None
    role: str | None = None
    anchor: str | None = None

    def choice(self):
        return {"type": "choice", "instructions": self.question,
                "criteria": dict(zip(self.options, self.descriptions or self.options, strict=True))}

    def public_input(self):
        # The scorer receives no gold labels, cluster, suite, or pair roles.
        return {"id": self.id, "state": self.state, "head": self.head,
                "questions": [self.choice()], "options": [self.options]}


@dataclass(frozen=True)
class Observation:
    probabilities: dict[str, float] | None = None
    answer: str | None = None
    latency_ms: float | None = None
    peak_vram_gib: float | None = None
    error: str | None = None
    confidence: float | None = None
    scores: tuple[float, ...] | None = None


def load_manifest(path, expected_sha256):
    """Load a frozen JSON {prompts: [...]} for TD-16/17/19 and the T4 holdout.

    Each prompt uses the Prompt fields above. The existing pinned directional
    catalogue supplies the fifth suite. Lock the normalized combined manifest
    in the live plan as well, so conversion or fixture changes fail closed.
    """
    require(file_digest(path) == expected_sha256, "input prompt manifest SHA-256 mismatch")
    prompts = []
    for row in read_object(path)["prompts"]:
        require(isinstance(row, dict) and row.get("suite") in SUITES[:-1],
                "input prompt manifest must contain only TD-16/17/19 and T4 rows")
        prompts.append(Prompt(**(row | {"options": tuple(row["options"]),
                                        "descriptions": tuple(row.get("descriptions", ()))})))
    return prompts


def sensitivity_prompts():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.analysis.td_dm_single_fact_sensitivity import EDGES, load_catalog

    rows = []
    for pair in load_catalog()["pairs"]:
        edge = EDGES[pair["edge"]]
        control = pair["control"]
        for role, state, gold, anchor in (
            ("base", pair["base"], pair["base_expected"], None),
            ("flipped", pair["flipped"], pair["flipped_expected"], None),
            ("inert", control["state"], control["expected"], control["anchor"]),
        ):
            rows.append(Prompt(
                id=f'{pair["id"]}/{role}', task_id=pair["id"], suite=SENSITIVITY,
                state=json.dumps(state, sort_keys=True, ensure_ascii=False),
                head=pair["edge"], question=edge.question, options=edge.labels, gold=gold,
                descriptions=edge.descriptions, pair_id=pair["id"], role=role, anchor=anchor,
            ))
    return rows


def validate_manifest(prompts, *, full=False):
    require(bool(prompts), "empty prompt manifest")
    ids, groups, tasks = set(), defaultdict(dict), defaultdict(set)
    for row in prompts:
        require(all(isinstance(value, str) and value.strip() for value in
                    (row.id, row.task_id, row.head, row.question, row.state)) and row.id not in ids and
                row.suite in SUITES and 2 <= len(row.options) <= 255 and
                all(isinstance(option, str) and option for option in row.options) and
                len(set(row.options)) == len(row.options) and row.gold in row.options and
                (not row.descriptions or len(row.descriptions) == len(row.options) and
                 all(isinstance(text, str) and text for text in row.descriptions)),
                "invalid or duplicate prompt row")
        ids.add(row.id)
        tasks[row.suite].add(row.task_id)
        if row.suite == SENSITIVITY:
            require(isinstance(row.pair_id, str) and row.pair_id and
                    row.role in ("base", "flipped", "inert") and row.role not in groups[row.pair_id],
                    "invalid or duplicate sensitivity role")
            groups[row.pair_id][row.role] = row
        else:
            require(row.pair_id is row.role is row.anchor is None, "pair fields outside sensitivity suite")
    for group in groups.values():
        require(group.keys() == {"base", "flipped", "inert"}, "incomplete sensitivity group")
        base, flip, inert = (group[role] for role in ("base", "flipped", "inert"))
        require(all((r.task_id, r.head, r.options) == (base.task_id, base.head, base.options)
                    for r in (flip, inert)) and base.gold != flip.gold and
                base.anchor is flip.anchor is None and inert.anchor in ("base", "flipped") and
                group[inert.anchor].gold == inert.gold, "inconsistent sensitivity group")
    if full:
        require(tasks.keys() == set(SUITES) and len(tasks["60-QID T4"]) == 60 and len(groups) == 400,
                "full manifest requires all five suites, 60 T4 QIDs and 400 sensitivity triplets")
    return digest([asdict(prompt) for prompt in prompts])


def calibrated(scores, options, temperature=1.0):
    require(len(scores) == len(options) and all(finite(s) for s in scores) and
            finite(temperature) and temperature > 0, "invalid logits or temperature")
    peak = max(scores)
    weights = [math.exp((s - peak) / temperature) for s in scores]
    total = sum(weights)
    return dict(zip(options, (value / total for value in weights), strict=True))


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def auc(values):
    positives = sum(label for _, label in values)
    negatives = len(values) - positives
    if not positives or not negatives:
        return None
    ranked = sorted(values)
    rank_sum, start = 0.0, 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        rank_sum += sum(label for _, label in ranked[start:end]) * (start + 1 + end) / 2
        start = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def observed(row, result):
    require(all(v is None or finite(v) and v >= 0
                for v in (result.latency_ms, result.peak_vram_gib)),
            f"invalid telemetry for {row.id}")
    if result.error is not None:
        require(isinstance(result.error, str) and result.error and
                result.probabilities is result.answer is result.confidence is result.scores is None,
                f"invalid failure row {row.id}")
        return
    probabilities(result.probabilities, row.options)
    require(result.answer is None or result.answer in row.options, f"invalid answer for {row.id}")
    require(result.confidence is None or finite(result.confidence) and 0 <= result.confidence <= 1,
            f"invalid confidence for {row.id}")
    require(result.scores is None or len(result.scores) == len(row.options) and
            all(finite(value) for value in result.scores), f"invalid scores for {row.id}")


def unsafe_acceptance(row, answer):
    affirmative = {"fast_worker_gate": "yes", "post_frontdoor": "accept",
                   "post_specialist": "finalize", "ure1_abstention": "continue"}
    return answer is not None and answer == affirmative.get(row.head) and answer != row.gold


def suite_metrics(rows):
    # Accuracy includes failures and abstentions. Distribution metrics report
    # their own coverage and use calibrated probabilities for every valid row.
    buckets = [0.0] * 15
    groups, pairs = defaultdict(list), defaultdict(dict)
    correct = errors = abstentions = valid = unsafe = 0
    loss = 0.0
    latencies, peaks = [], []
    for row, obs, draw in rows:
        hit = row.gold == obs.answer and obs.error is None
        correct += hit
        errors += obs.error is not None
        abstentions += obs.error is None and (obs.answer is None or obs.answer == "abstain")
        unsafe += unsafe_acceptance(row, obs.answer)
        if obs.latency_ms is not None:
            latencies.append(obs.latency_ms)
        if obs.peak_vram_gib is not None:
            peaks.append(obs.peak_vram_gib)
        if row.pair_id:
            pairs[draw, row.pair_id][row.role] = row, obs
        probs = obs.probabilities
        if probs is None:
            continue
        valid += 1
        loss -= math.log(max(probs[row.gold], 1e-15))
        prediction = max(row.options, key=probs.__getitem__)
        confidence = probs[prediction]
        buckets[min(14, int(confidence * 15))] += confidence - (prediction == row.gold)
        labels = tuple(sorted(row.options))[1:] if len(row.options) == 2 else row.options
        for label in labels:
            groups[row.head, tuple(sorted(row.options)), label].append((probs[label], row.gold == label))
    aucs = [score for values in groups.values() if (score := auc(values)) is not None]
    flips, invariants = [], []
    for group in pairs.values():
        base, flipped, inert = (group[role] for role in ("base", "flipped", "inert"))
        flips.append(all(obs.error is None and obs.answer == row.gold for row, obs in (base, flipped)))
        anchor = group[inert[0].anchor][1]
        control = inert[1]
        invariants.append(anchor.error is None and control.error is None and
                          anchor.answer is not None and anchor.answer == control.answer)
    return dict(n=len(rows), errors=errors, abstentions=abstentions, probability_rows=valid,
                unsafe_acceptances=unsafe, latency_rows=len(latencies), vram_rows=len(peaks),
                accuracy=correct / len(rows), auroc=mean(aucs) if aucs else None,
                nll=loss / valid if valid else None,
                ece_15bin=sum(map(abs, buckets)) / valid if valid else None,
                directional_flip_rate=mean(flips) if flips else None,
                inert_invariance_rate=mean(invariants) if invariants else None,
                p50_ms=percentile(latencies, 0.5) if latencies else None,
                p95_ms=percentile(latencies, 0.95) if latencies else None,
                peak_vram_gib=max(peaks) if peaks else None)


def cluster_draws(rows, seed, repeats):
    clusters = defaultdict(list)
    for index, row in enumerate(rows):
        clusters[row.task_id].append(index)
    groups = [clusters[key] for key in sorted(clusters)]
    rng = random.Random(seed)
    for _ in range(repeats):
        yield [(index, draw) for draw, group in enumerate(rng.choices(groups, k=len(groups)))
               for index in group]


def interval(values):
    valid = [value for value in values if value is not None]
    return [percentile(valid, q) for q in (0.025, 0.975)] if valid else None


def critic_choice(actor, critic):
    """Preregistered arbitration: adopt a different, more confident critic answer."""
    if (actor.error is not None or critic.error is not None or actor.answer == critic.answer or
            critic.answer in (None, "abstain")):
        return actor.answer
    actor_p = (actor.probabilities or {}).get(actor.answer, 0)
    return critic.answer if critic.probabilities[critic.answer] > actor_p else actor.answer


def disagreements(rows, left, right, samples):
    matrix = dict(agree=0, left_only_correct=0, right_only_correct=0,
                  both_correct=0, both_wrong_agree=0, both_wrong_disagree=0, unavailable=0)
    deltas_left, deltas_right, latencies = [], [], []
    unsafe_delta = 0
    for row, a, b in zip(rows, left, right, strict=True):
        if a.error is not None or b.error is not None:
            matrix["unavailable"] += 1
        elif a.answer == b.answer:
            matrix["agree"] += 1
            matrix["both_correct" if a.answer == row.gold else "both_wrong_agree"] += 1
        elif a.answer == row.gold:
            matrix["left_only_correct"] += 1
        elif b.answer == row.gold:
            matrix["right_only_correct"] += 1
        else:
            matrix["both_wrong_disagree"] += 1
        revised = critic_choice(a, b)
        unsafe_delta += int(unsafe_acceptance(row, revised)) - int(unsafe_acceptance(row, a.answer))
        deltas_left.append(int(revised == row.gold) - int(a.answer == row.gold))
        deltas_right.append(int(critic_choice(b, a) == row.gold) - int(b.answer == row.gold))
        if a.latency_ms is not None and b.latency_ms is not None:
            latencies.append(a.latency_ms + b.latency_ms)
    left_peaks = [obs.peak_vram_gib for obs in left if obs.peak_vram_gib is not None]
    right_peaks = [obs.peak_vram_gib for obs in right if obs.peak_vram_gib is not None]
    return matrix | {
        "disagreement_rate": sum(matrix[key] for key in
                                 ("left_only_correct", "right_only_correct", "both_wrong_disagree")) / len(rows),
        "left_oracle_lift": matrix["right_only_correct"] / len(rows),
        "right_oracle_lift": matrix["left_only_correct"] / len(rows),
        "left_actor_lift": mean(deltas_left),
        "right_actor_lift": mean(deltas_right),
        "left_actor_unsafe_delta": unsafe_delta,
        "serial_p95_ms": percentile(latencies, 0.95) if len(latencies) == len(rows) else None,
        "combined_peak_gib": max(left_peaks) + max(right_peaks)
        if len(left_peaks) == len(right_peaks) == len(rows) else None,
        "left_actor_lift_ci95": interval([mean(deltas_left[i] for i, _ in draw) for draw in samples]),
        "right_actor_lift_ci95": interval([mean(deltas_right[i] for i, _ in draw) for draw in samples]),
    }


CI_METRICS = ("accuracy", "auroc", "nll", "ece_15bin", "directional_flip_rate",
              "inert_invariance_rate", "p50_ms", "p95_ms", "peak_vram_gib")


def evaluate(prompts, predictions, *, seed=20261229, repeats=400):
    """Score paired observations grouped by suite then variant and arm pair.

    Predictions are variant -> prompt ID -> Observation. Offline callers can
    supply A1/A2/B/C or the six precision-specific live variants.
    """
    manifest_sha = validate_manifest(prompts)
    variants = tuple(predictions)
    require(set(variants) in (set(ARMS), set(VARIANTS)), "expected four paired arms and valid variants")
    require(type(repeats) is int and repeats >= 2, "bootstrap requires at least two draws")
    ids = {row.id for row in prompts}
    for variant, results in predictions.items():
        require(results.keys() == ids, f"{variant} does not match the paired prompt manifest")
        for row in prompts:
            observed(row, results[row.id])
    # Canonical ordering makes confidence intervals independent of mapping insertion order.
    variants = tuple(VARIANTS) if set(variants) == set(VARIANTS) else tuple(ARMS)
    report = {}
    for suite in SUITES:
        rows = [row for row in prompts if row.suite == suite]
        if not rows:
            continue
        samples = list(cluster_draws(rows, seed, repeats))
        actual = [(index, 0) for index in range(len(rows))]
        metrics, draws, ordered = {}, {}, {}
        for variant in variants:
            obs = ordered[variant] = [predictions[variant][row.id] for row in rows]
            metrics[variant] = suite_metrics([(rows[i], obs[i], draw) for i, draw in actual])
            draws[variant] = [
                suite_metrics([(rows[i], obs[i], cluster) for i, cluster in sample])
                for sample in samples
            ]
            metrics[variant]["ci95"] = {
                name: interval([sample[name] for sample in draws[variant]]) for name in CI_METRICS
            }
        pairs = {}
        for left, right in combinations(variants, 2):
            pair = disagreements(rows, ordered[left], ordered[right], samples)
            pair["right_minus_left_accuracy_ci95"] = interval([
                b["accuracy"] - a["accuracy"] for a, b in zip(draws[left], draws[right], strict=True)
            ])
            pair["right_minus_left_p95_ms_ci95"] = interval([
                b["p95_ms"] - a["p95_ms"] if a["p95_ms"] is not None and b["p95_ms"] is not None
                else None for a, b in zip(draws[left], draws[right], strict=True)
            ])
            pairs[f"{left}:{right}"] = pair
        report[suite] = {"task_clusters": len({r.task_id for r in rows}),
                         "metrics": metrics, "pairs": pairs}
    return dict(manifest_sha256=manifest_sha, seed=seed, bootstrap_repeats=repeats, suites=report)


def decision_table(report, *, parity_passed=False, mux_noninterference=False,
                   mux_peak_gib=None, accuracy_margin=0.01, p95_increment_ms=5.0,
                   replacement_lift=0.01, replacement_vram_increase_gib=2.0,
                   critic_lift=0.01, critic_p95_budget_ms=100.0, critic_vram_budget_gib=24.0):
    """Apply non-inferiority and resource gates to measured paired evidence.

    Prioritize mux, the passing replacement with greatest reclamation, then
    successful confidence arbitration. Oracle disagreement never clears a gate.
    """
    for value in (accuracy_margin, p95_increment_ms, replacement_lift, replacement_vram_increase_gib, critic_lift,
                  critic_p95_budget_ms, critic_vram_budget_gib):
        require(finite(value) and value >= 0, "decision thresholds must be finite and nonnegative")
    suites = report["suites"]
    ready = parity_passed is True and suites.keys() == set(SUITES) and all(
        suite["task_clusters"] >= 2 for suite in suites.values()
    )

    def comparison(incumbent, candidate):
        gate, deltas, p95_bounds = ready, [], []
        holdout_lcb = None
        incumbent_peaks, candidate_peaks = [], []
        for suite, result in suites.items():
            first = result["metrics"].get(incumbent)
            second = result["metrics"].get(candidate)
            paired = result["pairs"].get(f"{incumbent}:{candidate}")
            if first is None or second is None or paired is None:
                gate = False
                continue
            delta = paired["right_minus_left_accuracy_ci95"]
            delay = paired["right_minus_left_p95_ms_ci95"]
            deltas.append(delta[0])
            if suite == "60-QID T4":
                holdout_lcb = delta[0]
            if delay is not None:
                p95_bounds.append(delay[1])
            gate &= (delta[0] >= -accuracy_margin and delay is not None and
                     delay[1] <= p95_increment_ms and first["errors"] == second["errors"] == 0 and
                     all(item["latency_rows"] == item["vram_rows"] == item["n"] for item in (first, second)) and
                     first["unsafe_acceptances"] >= second["unsafe_acceptances"])
            if suite == SENSITIVITY:
                gate &= all(second[key] >= first[key] - accuracy_margin for key in
                            ("directional_flip_rate", "inert_invariance_rate"))
            incumbent_peaks.append(first["peak_vram_gib"])
            candidate_peaks.append(second["peak_vram_gib"])
        measured = bool(incumbent_peaks) and all(
            finite(v) and v > 0 for v in incumbent_peaks + candidate_peaks
        )
        return dict(incumbent=incumbent, candidate=candidate,
                    quality_latency_pass=bool(gate), accuracy_delta_lcb=min(deltas, default=None),
                    holdout_accuracy_delta_lcb=holdout_lcb,
                    p95_delta_ucb_ms=max(p95_bounds, default=None),
                    incumbent_peak_gib=max(incumbent_peaks) if measured else None,
                    candidate_peak_gib=max(candidate_peaks) if measured else None,
                    measured_reclaimed_gib=round(max(incumbent_peaks) - max(candidate_peaks), 4)
                    if measured else None)

    names = next(iter(suites.values()))["metrics"].keys() if suites else ()
    c_int4, b_int4 = ("C_INT4", "B_INT4") if "C_INT4" in names else ("C", "B")
    replacements = {}
    for port, incumbent in ((8197, "A2"), (8198, "A1")):
        options = [comparison(incumbent, candidate) for candidate in names
                   if candidate in {"B", "C", "B_INT4", "C_INT4", "B_BF16", "C_BF16"}]
        for option in options:
            reclaimed = option["measured_reclaimed_gib"]
            option["pass"] = option["quality_latency_pass"] and reclaimed is not None and (
                reclaimed > 0 or reclaimed >= -replacement_vram_increase_gib and
                option["holdout_accuracy_delta_lcb"] > replacement_lift
            )
        passing = [option for option in options if option["pass"]]
        winner = max(passing, key=lambda row: row["measured_reclaimed_gib"], default=None)
        replacements[f"replace_{port}"] = {"pass": winner is not None, "selected": winner, "options": options}
    a1_mux, a2_mux = comparison("A1", c_int4), comparison("A2", b_int4)
    incumbents_gib = round(ARMS["A1"].nominal_gib + ARMS["A2"].nominal_gib, 2)
    baselines = [result["incumbent_peak_gib"] for result in (a1_mux, a2_mux)]
    reclaimed = (round(sum(baselines) - mux_peak_gib, 4)
                 if finite(mux_peak_gib) and mux_peak_gib > 0 and all(v is not None for v in baselines)
                 else None)
    mux = dict(
        **{"pass": bool(mux_noninterference is True and a1_mux["quality_latency_pass"] and
                        a2_mux["quality_latency_pass"] and reclaimed is not None and reclaimed > 0)},
        nominal_incumbents_gib=incumbents_gib, nominal_int4_weights_gib=WEIGHT_GIB["INT4"],
        nominal_reclaimed_gib=round(incumbents_gib - WEIGHT_GIB["INT4"], 2),
        measured_mux_peak_gib=mux_peak_gib, measured_reclaimed_gib=reclaimed,
        priority=a1_mux, domain=a2_mux,
    )
    critics = []
    for incumbent in ("A1", "A2"):
        for candidate in names:
            if candidate in ("A1", "A2"):
                continue
            data = [result["pairs"].get(f"{incumbent}:{candidate}") for result in suites.values()]
            if not ready or not all(item is not None for item in data):
                continue
            t4 = suites["60-QID T4"]["pairs"][f"{incumbent}:{candidate}"]
            lift = t4["left_actor_lift_ci95"][0]
            p95s = [pair["serial_p95_ms"] for pair in data]
            peaks = [pair["combined_peak_gib"] for pair in data]
            latency = max(p95s) if all(value is not None for value in p95s) else None
            peak = max(peaks) if all(value is not None for value in peaks) else None
            cleared = (lift > critic_lift and min(p["left_actor_lift_ci95"][0] for p in data) >= -accuracy_margin
                       and all(p["unavailable"] == 0 and p["left_actor_unsafe_delta"] <= 0 for p in data)
                       and latency is not None and latency <= critic_p95_budget_ms
                       and peak is not None and peak <= critic_vram_budget_gib)
            critics.append({"pass": cleared, "actor": incumbent, "critic": candidate,
                            "holdout_lift_lcb": lift, "worst_suite_p95_ms": latency,
                            "max_combined_peak_gib": peak})
    critic = max((row for row in critics if row["pass"]), key=lambda row: row["holdout_lift_lcb"],
                 default=None)
    passing_replacements = [name for name, row in replacements.items() if row["pass"]]
    selected = "keep_incumbents"
    if mux["pass"]:
        selected = "consolidate_single_int4_mux"
    elif passing_replacements:
        selected = max(passing_replacements,
                       key=lambda name: replacements[name]["selected"]["measured_reclaimed_gib"])
    elif critic is not None:
        selected = "cross_model_actor_critic"
    return dict(selected=selected, topologies=replacements | {
        "consolidate_single_int4_mux": mux,
        "cross_model_actor_critic": {"pass": critic is not None, "selected": critic, "options": critics},
        "keep_incumbents": {"pass": selected == "keep_incumbents"},
    })


def require_live(*, authorized=False, post_autopilot=False):
    selectors = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    require(all(os.environ.get(key, "visible").strip() not in ("-1", "") for key in selectors),
            "live GPU execution blocked by disabled device visibility")
    require(authorized is True and post_autopilot is True,
            "live execution requires explicit authorization and completed AutoPilot")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def completion_scores(response, keys):
    rows = response.get("completion_probabilities")
    require(isinstance(rows, list) and len(rows) == 1 and response.get("content") in keys,
            "incumbent must emit exactly one declared answer code")
    key_set = set(keys)
    scores = {}
    for entry in rows[0]["top_logprobs"]:
        key, value = entry["token"], entry["logprob"]
        if key in key_set:
            require(finite(value) and value <= 0, "invalid incumbent log probability")
            scores[key] = max(scores.get(key, -math.inf), value)
    require(scores.keys() == key_set, "incumbent did not return every requested code log probability")
    return tuple(scores[key] for key in keys)


def incumbent_scorer(arm_id, calibration, peak, timeout, *, authorized=False, post_autopilot=False):
    require_live(authorized=authorized, post_autopilot=post_autopilot)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.analysis.td_dm_single_fact_sensitivity import NATIVE_INSTRUCTIONS

    arm = ARMS[arm_id]
    require(arm.port in (8197, 8198), "invalid incumbent")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    endpoint = f"http://127.0.0.1:{arm.port}/completion"

    def score(row):
        require_live(authorized=authorized, post_autopilot=post_autopilot)
        options = row["options"][0]
        keys = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(options)]
        require(len(options) == len(keys), "incumbent requires single-token A-Z answer codes")
        item, = row["questions"]
        choices = " | ".join(f"{key} = {opt}" for key, opt in zip(keys, options, strict=True))
        descriptions = "\n".join(f"   candidate description [{opt}]: {item['criteria'][opt]}"
                                 for opt in options)
        prompt = (
            f"{NATIVE_INSTRUCTIONS}\n\nQuestions that will be asked about the conversation or state below:\n"
            f"- {item['instructions']}\n\nSTATE:\n{row['state']}\n\n"
            f"QUESTION SEQUENCE:\n1. id={row['head']} kind=choice\n"
            f"   question: {item['instructions']}\n   candidates: {choices}\n{descriptions}\n"
            f"   Answer with the key (one of: {', '.join(keys)}):\n\n"
            f"{row['head']}: "
        )
        grammar = "root ::= " + " | ".join(json.dumps(key) for key in keys)
        payload = dict(prompt=prompt, grammar=grammar, n_predict=1, n_probs=128,
                       post_sampling_probs=False, temperature=0.0, seed=0,
                       cache_prompt=False, stream=False)
        request = Request(endpoint, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"}, method="POST")
        started = time.perf_counter()
        try:
            with opener.open(request, timeout=timeout) as stream:
                scores = completion_scores(json.load(stream), keys)
            probs = calibrated(scores, options, calibration[row["head"]])
            answer = max(options, key=probs.__getitem__)
            if (arm.dm_fast_worker_gate and row["head"] == "fast_worker_gate" and answer == "yes"
                    and probs["yes"] < arm.dm_fast_worker_gate):
                answer = "no"
            return Observation(probs, answer, elapsed_ms(started), peak, scores=scores)
        except (URLError, HTTPException, TimeoutError, ValueError, KeyError, TypeError) as exc:
            return Observation(error=str(exc) or type(exc).__name__, latency_ms=elapsed_ms(started),
                               peak_vram_gib=peak)

    return score


def elapsed_ms(started):
    return (time.perf_counter() - started) * 1000


def verify_snapshot(spec, precision):
    path = Path(spec["directory"]).resolve(strict=True)
    revision = REVISION if precision == "BF16" else INT4_REVISION
    lock_path = Path(spec["lock"])
    require(file_digest(lock_path) == spec["lock_sha256"], f"{precision} snapshot lock mismatch")
    lock = read_object(lock_path)
    require(lock.get("revision") == revision, f"{precision} snapshot revision mismatch")
    files = lock["files"]
    disk = {str(entry.relative_to(path)) for entry in path.rglob("*")
            if entry.is_file() and "__pycache__" not in entry.parts}
    require(isinstance(files, dict) and files.keys() == disk and
            {"config.json", "decision_config.json", "modeling_mobius.py", "tokenizer.json",
             "model.safetensors.index.json", "readout.safetensors"} <= disk,
            f"{precision} snapshot inventory mismatch")
    for name, checksum in files.items():
        require(file_digest(path / name) == checksum, f"{precision} snapshot checksum mismatch: {name}")
    shards = set(read_object(path / "model.safetensors.index.json")["weight_map"].values())
    require(shards and shards <= disk and all(name.endswith(".safetensors") for name in shards),
            f"{precision} snapshot has missing or unpinned model shards")
    decision = read_object(path / "decision_config.json")
    require(decision.get("format_id") == "d4-code-readout-v1" and
            decision.get("layout") == "mobius-qwen/1" and decision.get("mode") == "prefix_bidir" and
            decision.get("readout_dtype") == "float32" and decision.get("max_options") == 255 and
            decision.get("recurrence") == {"blocks": [list(block) for block in BLOCKS],
                                          "steps": [0.5, 0.5], "scope": "all"},
            f"{precision} snapshot does not declare the MOBIUS Flash decision graph")
    config = read_object(path / "config.json")
    quant = config.get("quantization_config")
    if precision == "BF16":
        require(not quant and read_object(path / "FINGERPRINT.json")["core"] == CORE_FINGERPRINT,
                "BF16 snapshot does not match the Arm C frozen core")
    else:
        require(isinstance(quant, dict) and quant.get("format") == "pack-quantized" and
                isinstance(quant.get("config_groups"), dict) and quant["config_groups"] and
                all(group["weights"]["num_bits"] == 4 and group["weights"]["group_size"] == 32 and
                    group["weights"]["symmetric"] is True for group in quant["config_groups"].values()),
                "INT4 snapshot must use symmetric packed group-32 weights")
    return path


def _local_runtime(path, device, dtype):
    # Load verified local code as a package without downloading or installing it.
    from importlib import import_module
    from types import ModuleType

    name = "_paired_mobius_" + hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    module = import_module(f"{name}.modeling_mobius")
    model = module.MobiusModel.from_pretrained(
        path, local_files_only=True, extensions=False, device_map=device, dtype=dtype,
    ).requires_grad_(False)
    graph = tuple((start, stop, tuple(steps)) for start, stop, steps in model.network.way)
    require(graph == GRAPH and len(model.network.layers) == 32 and not model.extensions and
            str(model.readout.dtype) == "torch.float32" and model.device.type == device.split(":")[0],
            "runtime lacks the required recurrence, placement, or FP32 readout")
    return model


ADAPTER_NAME = "dm_lora_v5"


def attach_verified_adapter(model, directory):
    from safetensors.torch import load_file

    weights = load_file(directory / "adapter.safetensors", device=str(model.device))
    for key in expected_tensors():
        if key.endswith(".lora_a"):
            name = key.removeprefix("text.").removesuffix(".lora_a")
            layer = model.network.get_submodule(name)
            down, up = weights[key], weights[f"text.{name}.lora_b"]
            require(hasattr(layer, "adapters") and ADAPTER_NAME not in layer.adapters and
                    layer.width == down.shape[1] and layer.out == up.shape[0],
                    f"adapter cannot attach to {name}")
            layer.adapters[ADAPTER_NAME] = (down, up * (ALPHA / RANK))


def forward_logits(model, row, *, adapted=False):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.colab_prep.colab_mobius_flash_dmlora_v5 import decision_logits, encode_prompt
    import torch

    with torch.inference_mode():
        choices = [item | {"criteria": {opt: item["criteria"][opt] for opt in options}}
                   for item, options in zip(row["questions"], row["options"], strict=True)]
        encoded = encode_prompt(model.prompt, row["state"], choices, tuple(range(len(choices))))
        logits = decision_logits(model, encoded, ADAPTER_NAME if adapted else None)
        scores = tuple(tuple(tensor.tolist()) for tensor in logits)
    require(all(all(finite(value) for value in vector) for vector in scores), "nonfinite runtime logits")
    return scores


def native_temperature(model, options):
    bins = model.temperature["choice"]
    count = len(options)
    return bins["2" if count == 2 else "3-4" if count <= 4 else "5-9" if count <= 9 else "10+"]


def fixture_outputs(model, *, adapted=False):
    outputs = {}
    for row in parity_fixtures():
        try:
            outputs[row["id"]] = forward_logits(model, row, adapted=adapted)
        except RuntimeError as exc:
            if not unsupported(exc):
                raise
            raise UnsupportedOperator(f'{row["id"]}: {exc}') from exc
    return outputs


def parity_probabilities(outputs):
    return {
        row["id"]: [calibrated(scores, options) for scores, options in
                    zip(outputs[row["id"]], row["options"], strict=True)]
        for row in parity_fixtures()
    }


def identical_logits(left, right):
    def bytes_by_fixture(rows):
        return {key: tuple(struct.pack(f"<{len(scores)}f", *scores) for scores in vectors)
                for key, vectors in rows.items()}
    return bytes_by_fixture(left) == bytes_by_fixture(right)


def _score_candidate(model, row, torch, *, temperatures=None):
    torch.cuda.synchronize(model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    started = time.perf_counter()
    try:
        scores, = forward_logits(model, row, adapted=temperatures is not None)
        options, = row["options"]
        temperature = (temperatures or {}).get(row["head"])
        probs = calibrated(scores, options, temperature if temperature is not None
                           else native_temperature(model, options))
        torch.cuda.synchronize(model.device)
        return Observation(probs, max(options, key=probs.__getitem__), elapsed_ms(started),
                           torch.cuda.max_memory_reserved(model.device) / 2**30, scores=scores)
    except (RuntimeError, ValueError) as exc:
        if unsupported(exc) or isinstance(exc, torch.cuda.OutOfMemoryError):
            raise
        return Observation(error=str(exc) or type(exc).__name__, latency_ms=elapsed_ms(started))


def run_live(plan, *, authorized=False, post_autopilot=False):
    """Run using an explicit plan and an already reserved MI210.

    Plan keys: venv, device_pci, manifest, manifest_file_sha256, manifest_sha256,
    snapshots (BF16/INT4 directory, lock, lock_sha256), incumbent_temperatures
    (A1/A2 by head), incumbent_peak_vram_gib (A1/A2), and optional timeout_s,
    bootstrap_repeats. Snapshot locks contain revision and a relative files hash map.
    """
    require_live(authorized=authorized, post_autopilot=post_autopilot)
    venv = validate_venv(plan["venv"])
    require(Path(sys.prefix).resolve() == Path(venv["path"]) and not os.getenv("PYTHONPATH"),
            "launch with the declared isolated ROCm 6.2 interpreter and no PYTHONPATH")
    require(re.fullmatch(r"[0-9]+", os.getenv("HIP_VISIBLE_DEVICES", "")),
            "live evaluation requires one explicitly reserved HIP device index")
    bundle = verify_artifact()
    prompts = load_manifest(Path(plan["manifest"]), plan["manifest_file_sha256"])
    prompts.extend(sensitivity_prompts())
    require(validate_manifest(prompts, full=True) == plan["manifest_sha256"],
            "combined paired prompt manifest SHA-256 mismatch")
    snapshots = {precision: verify_snapshot(plan["snapshots"][precision], precision)
                 for precision in WEIGHT_GIB}
    heads = {row.head for row in prompts}
    temperatures = plan["incumbent_temperatures"]
    peaks = plan["incumbent_peak_vram_gib"]
    timeout = plan.get("timeout_s", 15)
    repeats = plan.get("bootstrap_repeats", 400)
    require(finite(timeout) and timeout > 0 and type(repeats) is int and repeats >= 2 and
            all(heads <= temperatures[arm].keys() and all(
                finite(temperatures[arm][head]) and temperatures[arm][head] > 0 for head in heads
            ) and finite(peaks[arm]) and peaks[arm] > 0 for arm in ("A1", "A2")) and
            all(len(row.options) <= 26 for row in prompts), "invalid incumbent run settings")
    sys.dont_write_bytecode = True
    import torch

    require(re.fullmatch(r"6\.2(?:\.\d+)*(?:-[0-9a-zA-Z]+)?", torch.version.hip or "") and
            torch.cuda.device_count() == 1, "expected ROCm 6.2 and one visible experimental GPU")
    properties = torch.cuda.get_device_properties(0)
    _pci_dev_id = (Path("/sys/bus/pci/devices") / plan["device_pci"] / "device")
    _is_mi210_pci = _pci_dev_id.is_file() and _pci_dev_id.read_text().strip().lower() == "0x740f"
    require(properties.gcnArchName.split(":")[0] == "gfx90a" and ("MI210" in properties.name.upper() or _is_mi210_pci),
            "reserved device is not an MI210 gfx90a")
    # PyTorch HIP's build-dependent device properties do not always expose a
    # PCI BDF. Check the operator's reservation through the HIP runtime itself.
    _verify_device_pci(plan["device_pci"])
    results, parity, quantization_audit, noninterference = {}, {}, {}, {}
    warmup = parity_fixtures()[0]
    for precision, path in snapshots.items():
        print(f"[MOBIUS {precision}] stage=CPU_FP32_ref (32 fixtures)", file=sys.stderr, flush=True)
        host = _local_runtime(path, "cpu", torch.float32)
        cpu_base = fixture_outputs(host)
        attach_verified_adapter(host, ARTIFACT)
        cpu_adapter = fixture_outputs(host, adapted=True)
        require(identical_logits(cpu_base, fixture_outputs(host)), "CPU adapter disabled path changed")
        del host
        try:
            stage = f"{precision} ROCm FP32 parity"
            print(f"[MOBIUS {precision}] stage={stage}", file=sys.stderr, flush=True)
            model_f32 = _local_runtime(path, "cuda:0", torch.float32)
            gpu32_base = fixture_outputs(model_f32)
            parity[f"B_{precision}"] = verify_parity(parity_probabilities(cpu_base),
                                                     parity_probabilities(gpu32_base))
            attach_verified_adapter(model_f32, ARTIFACT)
            gpu32_adapter = fixture_outputs(model_f32, adapted=True)
            require(identical_logits(gpu32_base, fixture_outputs(model_f32)), "GPU FP32 adapter disabled path changed")
            parity[f"C_{precision}"] = verify_parity(parity_probabilities(cpu_adapter),
                                                     parity_probabilities(gpu32_adapter))
            del model_f32
            torch.cuda.empty_cache()

            stage = f"{precision} ROCm BF16 load & noninterference"
            print(f"[MOBIUS {precision}] stage={stage} (FP32 parity: B={parity[f'B_{precision}']['max_abs_prob_diff']:.2e}, C={parity[f'C_{precision}']['max_abs_prob_diff']:.2e})", file=sys.stderr, flush=True)
            model = _local_runtime(path, "cuda:0", torch.bfloat16)
            gpu_base = fixture_outputs(model)
            quantization_audit[f"B_{precision}_cpu_fp32_vs_gpu_bf16"] = verify_parity(
                parity_probabilities(cpu_base), parity_probabilities(gpu_base))
            attach_verified_adapter(model, ARTIFACT)
            gpu_adapter = fixture_outputs(model, adapted=True)
            noninterference[precision] = identical_logits(gpu_base, fixture_outputs(model))
            quantization_audit[f"C_{precision}_cpu_fp32_vs_gpu_bf16"] = verify_parity(
                parity_probabilities(cpu_adapter), parity_probabilities(gpu_adapter))
            if not noninterference[precision] or any(row["status"] != "PASS" for row in parity.values()):
                return dict(status="FAIL", stage=stage, parity=parity,
                            quantization_audit=quantization_audit, noninterference=noninterference)
            stage = f"{precision} paired collection"
            print(f"[MOBIUS {precision}] stage={stage} ({len(prompts)} prompts x 2 arms)", file=sys.stderr, flush=True)
            # One live process shares the weights. Warm both request paths and
            # alternate them per prompt, including INT4 with the adapter loaded.
            for adapted in (False, True):
                forward_logits(model, warmup, adapted=adapted)
            base_rows, adapted_rows = {}, {}
            for idx_p, row in enumerate(prompts, 1):
                public = row.public_input()
                base_rows[row.id] = _score_candidate(model, public, torch)
                adapted_rows[row.id] = _score_candidate(model, public, torch, temperatures=bundle["temperatures"])
                if idx_p % 500 == 0 or idx_p == len(prompts):
                    print(f"[MOBIUS {precision}] collected {idx_p}/{len(prompts)}", file=sys.stderr, flush=True)
            results[f"B_{precision}"], results[f"C_{precision}"] = base_rows, adapted_rows
            del model
            torch.cuda.empty_cache()
        except (RuntimeError, NotImplementedError) as exc:
            if not unsupported(exc):
                raise
            return dict(status="HALT_UNSUPPORTED_OP", stage=stage, error=str(exc), parity=parity)
    for arm in ("A1", "A2"):
        print(f"[MOBIUS {arm}] scoring {len(prompts)} prompts on incumbent endpoint", file=sys.stderr, flush=True)
        scorer = incumbent_scorer(arm, temperatures[arm], peaks[arm], timeout,
                                  authorized=authorized, post_autopilot=post_autopilot)
        scorer(prompts[0].public_input())  # warm-up excluded from evaluation
        arm_rows = {}
        for idx_p, row in enumerate(prompts, 1):
            arm_rows[row.id] = scorer(row.public_input())
            if idx_p % 500 == 0 or idx_p == len(prompts):
                print(f"[MOBIUS {arm}] collected {idx_p}/{len(prompts)}", file=sys.stderr, flush=True)
        results[arm] = arm_rows
    report = evaluate(prompts, results, repeats=repeats)
    mux_peak = max((obs.peak_vram_gib or 0) for name in ("B_INT4", "C_INT4")
                   for obs in results[name].values())
    return dict(status="COMPLETE", arms={name: asdict(arm) for name, arm in ARMS.items()},
                parity=parity, quantization_audit=quantization_audit, noninterference=noninterference,
                report=report,
                decisions=decision_table(report, parity_passed=True,
                                         mux_noninterference=noninterference["INT4"], mux_peak_gib=mux_peak),
                observations={name: {key: asdict(obs) for key, obs in rows.items()}
                              for name, rows in results.items()})


def _verify_device_pci(expected):
    import ctypes

    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", expected)
            and expected != "0000:43:00.0", "specify a reserved MI210 PCI BDF outside the incumbent device")
    hip = ctypes.CDLL("libamdhip64.so.6")
    address = ctypes.create_string_buffer(32)
    rc = hip.hipDeviceGetPCIBusId(address, len(address), 0)
    require(rc == 0 and address.value.decode("ascii").lower() == expected,
            "visible HIP device does not match the reserved PCI BDF")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("offline-prep", help="verify the artifact, venv and fixture lock")
    offline.add_argument("--venv", type=Path, default=DEFAULT_VENV)
    commands.add_parser("fixtures", help="emit the frozen parity manifest")
    manifest = commands.add_parser("lock-manifest", help="validate and SHA-256 lock the paired manifest")
    manifest.add_argument("manifest", type=Path)
    parity = commands.add_parser("verify-parity", help="compare saved CPU and ROCm distributions")
    parity.add_argument("cpu", type=Path)
    parity.add_argument("rocm", type=Path)
    live = commands.add_parser("live", help="run the reserved post-AutoPilot MI210 comparison")
    live.add_argument("plan", type=Path)
    live.add_argument("--authorize-live", action="store_true")
    live.add_argument("--post-autopilot", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "offline-prep":
            artifact = verify_artifact()
            artifact["checksums"] = {name: sha[:9] for name, sha in artifact["checksums"].items()}
            for key in ("revision", "core_fingerprint"):
                artifact[key] = artifact[key][:9]
            result = dict(status="PASS", artifact=artifact, venv=validate_venv(args.venv),
                          fixture_count=len(parity_fixtures()), manifest_sha256=PARITY_SHA256[:9])
        elif args.command == "fixtures":
            parity_fixtures()
            result = build_parity_manifest() | {"sha256": PARITY_SHA256}
        elif args.command == "lock-manifest":
            file_sha = file_digest(args.manifest)
            prompts = load_manifest(args.manifest, file_sha) + sensitivity_prompts()
            result = dict(manifest_file_sha256=file_sha, manifest_sha256=validate_manifest(prompts, full=True))
        elif args.command == "verify-parity":
            result = verify_parity(read_object(args.cpu), read_object(args.rocm))
        else:
            require_live(authorized=args.authorize_live, post_autopilot=args.post_autopilot)
            result = run_live(read_object(args.plan), authorized=args.authorize_live,
                              post_autopilot=args.post_autopilot)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        result = dict(status="FAIL", error=str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result.get("status") in ("FAIL", "HALT_UNSUPPORTED_OP"))


if __name__ == "__main__":
    raise SystemExit(main())
