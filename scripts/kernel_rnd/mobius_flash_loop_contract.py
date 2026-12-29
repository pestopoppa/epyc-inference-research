"""CPU oracle for the MOBIUS-1 Flash text loop and decision contract."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import exp, isfinite
from struct import pack, unpack


class ContractError(ValueError):
    """The package, graph, or request cannot satisfy the contract."""


class Target(str, Enum):
    GFX90A = "gfx90a"
    ZEN5 = "zen5"


_ARCHITECTURE = "mobius-flash"
_PREFIX = "mobius_flash."
_BLOCKS = ((4, 8), (8, 12), (12, 16))
_STEPS = (0.5, 0.5)
_LAYER_COUNT = 32
_MAX_QUESTIONS = 64
_MAX_CODES = 255
_REQUIRED = {
    "version": 1,
    "decision_format": "d4-code-readout-v1",
    "prompt_layout": "mobius-qwen/1",
    "attention_mask": "prefix_bidir",
    "readout": "cls_out_fp32",
    "max_answer_codes": _MAX_CODES,
    "max_questions": _MAX_QUESTIONS,
    "weight_layer_count": _LAYER_COUNT,
    "recurrence.block_count": len(_BLOCKS),
    "recurrence.block_bounds": tuple(index for block in _BLOCKS for index in block),
    "recurrence.pass_count": len(_STEPS),
    "recurrence.steps": _STEPS,
}


@dataclass(frozen=True)
class LayerPass:
    layer: int
    lap: int


def _graph_segments():
    yield tuple(LayerPass(layer, 0) for layer in range(_BLOCKS[0][0])), None
    for start, stop in _BLOCKS:
        for lap, step in enumerate(_STEPS):
            yield tuple(LayerPass(layer, lap) for layer in range(start, stop)), step
    yield tuple(LayerPass(layer, 0) for layer in range(_BLOCKS[-1][1], _LAYER_COUNT)), None


LOOP_SCHEDULE = tuple(layer for segment, _ in _graph_segments() for layer in segment)


def _matches(actual, expected):
    if type(expected) is tuple:
        return (
            type(actual) is list
            and len(actual) == len(expected)
            and all(_matches(item, value) for item, value in zip(actual, expected))
        )
    return type(actual) is type(expected) and actual == expected


def _validate(fields: Mapping, architecture_key: str, architecture: str, prefix: str):
    if not isinstance(fields, Mapping):
        raise ContractError("contract header must be a mapping")
    required = {architecture_key: architecture}
    required.update({prefix + key: value for key, value in _REQUIRED.items()})
    adapter_key = prefix + "lora_mode"
    missing = (required.keys() | {adapter_key}) - fields.keys()
    if missing:
        raise ContractError(f"missing contract metadata: {sorted(missing)}")
    unknown = fields.keys() - (required.keys() | {adapter_key})
    if unknown:
        raise ContractError(f"unrecognized contract metadata: {sorted(map(repr, unknown))}")
    for key, expected in required.items():
        if not _matches(fields[key], expected):
            raise ContractError(f"unsupported contract value for {key}")
    mode = fields[adapter_key]
    if type(mode) is not str or mode not in ("none", "branch_local"):
        raise ContractError(f"unsupported LoRA mode for {adapter_key}")
    return mode


def _target(value: Target | str) -> Target:
    try:
        return Target(value)
    except ValueError as exc:
        raise ContractError("unsupported target backend") from exc


def validate_gguf_metadata(metadata: Mapping) -> str:
    """Validate the complete decoded decision header and return its LoRA mode."""
    return _validate(metadata, "general.architecture", _ARCHITECTURE, _PREFIX)


def convert_metadata(source: Mapping, target: Target | str) -> dict:
    """Validate a normalized source manifest and emit a fresh GGUF decision header."""
    _target(target)
    mode = _validate(source, "architecture", "qwen35", "")
    metadata = {"general.architecture": _ARCHITECTURE, _PREFIX + "lora_mode": mode}
    for key, value in _REQUIRED.items():
        metadata[_PREFIX + key] = list(value) if type(value) is tuple else value
    return metadata


def _f32(value: float) -> float:
    return unpack("<f", pack("<f", value))[0]


@dataclass(frozen=True)
class LoRA:
    """Rank-one delta for the synthetic scalar gated-delta input projection."""

    a: float
    b: float
    scale: float = 1.0

    def __post_init__(self):
        if any(
            type(value) not in (int, float) or not isfinite(value)
            for value in (self.a, self.b, self.scale)
        ):
            raise ContractError("LoRA factors and scale must be finite")

    def delta(self, activation: float) -> float:
        return self.scale * (self.b * (self.a * activation))


@dataclass(frozen=True)
class Question:
    tokens: tuple[float, ...]
    # Ordered (code, cls_out weight) rows for the synthetic scalar hidden state.
    answer_rows: tuple[tuple[str, float], ...]
    temperature: float = 1.0
    lora_enabled: bool = False


@dataclass(frozen=True)
class PassState:
    # Only the state for this layer kind is populated.
    keys: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    delta: float | None = None
    conv: float | None = None


@dataclass(frozen=True)
class Decision:
    positions: tuple[int, ...]
    final_hidden: float
    logits: tuple[float, ...]
    probabilities: tuple[tuple[str, float], ...]
    answer_code: str
    states: tuple[tuple[LayerPass, PassState], ...]


@dataclass(frozen=True)
class PrefillResult:
    target: Target
    schedule: tuple[LayerPass, ...]
    prefix_states: tuple[tuple[LayerPass, PassState], ...]
    decisions: tuple[Decision, ...]
    decode_steps: int = 0


def branch_mask(state_length: int, question_lengths: Sequence[int]):
    """Return full-attention visibility with rows as queries and columns as keys."""
    groups = (0,) * state_length + tuple(
        branch for branch, length in enumerate(question_lengths, 1) for _ in range(length)
    )
    return tuple(tuple(key == 0 or key == query for key in groups) for query in groups)


def _apply_layer(layer, hidden, prefix_state, mask, adapter):
    # This toy uses key-weighted aggregation and a scalar causal recurrence.
    if layer % 4 == 3:
        keys = prefix_state.keys + hidden
        values = prefix_state.values + tuple(value + layer + 1 for value in hidden)
        output = []
        for activation, row in zip(hidden, mask):
            visible = [
                (1 + abs(key), value) for key, value, allowed in zip(keys, values, row) if allowed
            ]
            weighted = sum(weight * value for weight, value in visible)
            output.append(activation + weighted / (64 * sum(weight for weight, _ in visible)))
        return tuple(output), PassState(keys=keys, values=values)

    delta = prefix_state.delta if prefix_state.delta is not None else 0.0
    conv = prefix_state.conv if prefix_state.conv is not None else 0.0
    output = []
    for activation in hidden:
        projected = activation + (layer + 1) / 64
        if adapter is not None:
            projected += adapter.delta(activation)
        delta = delta / 2 + projected
        output.append(activation + (delta + conv) / 64)
        conv = projected
    return tuple(output), PassState(delta=delta, conv=conv)


def _execute(tokens, prefix_states, mask, adapter):
    hidden = tokens
    states = {}
    for segment, step in _graph_segments():
        block_input = hidden
        for slot in segment:
            prefix_state = prefix_states[slot] if prefix_states is not None else PassState()
            hidden, states[slot] = _apply_layer(slot.layer, hidden, prefix_state, mask, adapter)
        if step is not None:
            hidden = tuple(
                _f32(_f32((1 - step) * _f32(before)) + _f32(step * _f32(after)))
                for before, after in zip(block_input, hidden)
            )
    return hidden, states


def _validate_question(question: Question, adapter: LoRA | None):
    if not question.tokens:
        raise ContractError("question requires at least one token")
    if type(question.lora_enabled) is not bool:
        raise ContractError("LoRA toggle must be Boolean")
    if question.lora_enabled and adapter is None:
        raise ContractError("LoRA was enabled without a supported attachment")
    if not 1 <= len(question.answer_rows) <= _MAX_CODES:
        raise ContractError("answer code count must be between 1 and 255")
    codes = [code for code, _ in question.answer_rows]
    if any(type(code) is not str or not code for code in codes) or len(set(codes)) != len(codes):
        raise ContractError("answer codes must be nonempty and unique")
    if not isfinite(question.temperature) or question.temperature <= 0:
        raise ContractError("readout temperature must be positive and finite")
    if any(not isfinite(weight) for _, weight in question.answer_rows):
        raise ContractError("readout weights must be finite")


def _readout(question, hidden, states, state_length):
    final_hidden = _f32(hidden[-1])
    logits = tuple(_f32(final_hidden * _f32(weight)) for _, weight in question.answer_rows)
    best = max(range(len(logits)), key=logits.__getitem__)
    # Center before dividing to keep softmax stable for small temperatures.
    scores = tuple(exp((logit - logits[best]) / question.temperature) for logit in logits)
    total = sum(scores)
    probabilities = tuple(
        (code, score / total) for (code, _), score in zip(question.answer_rows, scores)
    )
    return Decision(
        positions=tuple(range(state_length, state_length + len(hidden))),
        final_hidden=final_hidden,
        logits=logits,
        probabilities=probabilities,
        answer_code=probabilities[best][0],
        states=tuple(states.items()),
    )


@dataclass(frozen=True)
class MockRuntime:
    target: Target
    adapter: LoRA | None

    def prefill(self, state: Sequence[float], questions: Sequence[Question]) -> PrefillResult:
        state = tuple(state)
        questions = tuple(questions)
        if not state or not 1 <= len(questions) <= _MAX_QUESTIONS:
            raise ContractError("prefill requires a state and between 1 and 64 questions")
        for question in questions:
            _validate_question(question, self.adapter)

        _, prefix_states = _execute(state, None, branch_mask(len(state), ()), None)
        decisions = []
        for question in questions:
            mask = branch_mask(len(state), (len(question.tokens),))[len(state) :]
            active = self.adapter if question.lora_enabled else None
            hidden, states = _execute(tuple(question.tokens), prefix_states, mask, active)
            decisions.append(_readout(question, hidden, states, len(state)))
        return PrefillResult(
            self.target, tuple(prefix_states), tuple(prefix_states.items()), tuple(decisions)
        )


def load_mock_runtime(
    metadata: Mapping,
    target: Target | str,
    *,
    adapter: LoRA | None = None,
    graph_schedule: Sequence[LayerPass] = LOOP_SCHEDULE,
) -> MockRuntime:
    """Refuse unsupported files, backend/adapter modes, and incomplete graph plans."""
    mode = validate_gguf_metadata(metadata)
    target = _target(target)
    if (
        not isinstance(graph_schedule, Sequence)
        or tuple(graph_schedule) != LOOP_SCHEDULE
        or any(
            type(slot) is not LayerPass
            or type(slot.layer) is not int
            or type(slot.lap) is not int
            for slot in graph_schedule
        )
    ):
        raise ContractError("runtime does not provide the required 44-pass loop graph")
    if adapter is not None and (mode != "branch_local" or type(adapter) is not LoRA):
        raise ContractError("unsupported LoRA attachment for this package and target")
    return MockRuntime(target, adapter)
