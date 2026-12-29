"""CPU-only conformance witnesses for the draft MOBIUS GGUF contract."""

from dataclasses import replace
import sys
from math import exp
from pathlib import Path
from struct import pack, unpack

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"))
import mobius_flash_loop_contract as contract

STATE = (0.25, 0.75)
QUESTION = contract.Question((0.5, 0.25), (("A", 0.25), ("B", 0.5)), temperature=0.75)
SIBLING = contract.Question((2.0, 3.0, 4.0), (("C", 0.5), ("D", -0.5)))


@pytest.fixture
def source():
    return {
        "architecture": "qwen35",
        "version": 1,
        "decision_format": "d4-code-readout-v1",
        "prompt_layout": "mobius-qwen/1",
        "attention_mask": "prefix_bidir",
        "readout": "cls_out_fp32",
        "max_answer_codes": 255,
        "max_questions": 64,
        "weight_layer_count": 32,
        "recurrence.block_count": 3,
        "recurrence.block_bounds": [4, 8, 8, 12, 12, 16],
        "recurrence.pass_count": 2,
        "recurrence.steps": [0.5, 0.5],
        "lora_mode": "branch_local",
    }


@pytest.mark.parametrize("target", list(contract.Target))
def test_exact_order_and_block_level_half_steps(source, target):
    metadata = contract.convert_metadata(source, target)
    result = contract.load_mock_runtime(metadata, target).prefill((0.5,), (QUESTION,))
    segments = (
        (range(0, 4), 0, False),
        (range(4, 8), 0, True),
        (range(4, 8), 1, True),
        (range(8, 12), 0, True),
        (range(8, 12), 1, True),
        (range(12, 16), 0, True),
        (range(12, 16), 1, True),
        (range(16, 32), 0, False),
    )
    expected = [(layer, lap) for layers, lap, _ in segments for layer in layers]
    assert len(result.schedule) == len(set(result.schedule)) == 44
    assert [(slot.layer, slot.lap) for slot in result.schedule] == expected
    assert tuple(dict(result.decisions[0].states)) == result.schedule
    assert len({slot.layer for slot in result.schedule}) == 32

    # A one-token prefix makes attention reduce to one value and makes each
    # gated layer start with zero delta and convolution history.
    snapshots = dict(result.prefix_states)
    hidden = 0.5
    for layers, lap, blend in segments:
        block_input = hidden
        for layer in layers:
            observed = snapshots[contract.LayerPass(layer, lap)]
            if layer % 4 == 3:
                assert observed.keys == (hidden,)
                assert observed.values == (hidden + layer + 1,)
                hidden += observed.values[0] / 64
            else:
                projected = hidden + (layer + 1) / 64
                assert observed.delta == observed.conv == projected
                hidden += projected / 64
        if blend:
            before, after = unpack("<ff", pack("<ff", block_input, hidden))
            hidden = unpack("<f", pack("<f", before * 0.5 + after * 0.5))[0]


def test_branch_mask_has_bidirectional_prefix_and_branch_visibility():
    assert contract.branch_mask(2, (2, 1)) == (
        (True, True, False, False, False),
        (True, True, False, False, False),
        (True, True, True, True, False),
        (True, True, True, True, False),
        (True, True, False, False, True),
    )


@pytest.mark.parametrize("target", list(contract.Target))
def test_prefix_forks_and_laps_keep_independent_state(source, target):
    runtime = contract.load_mock_runtime(contract.convert_metadata(source, target), target)
    solo = runtime.prefill(STATE, (QUESTION,))
    paired = runtime.prefill(STATE, (QUESTION, SIBLING))
    permuted = runtime.prefill(STATE, (SIBLING, QUESTION))
    assert solo.prefix_states == paired.prefix_states == permuted.prefix_states
    assert paired.decisions == permuted.decisions[::-1]
    assert runtime.prefill(STATE, (QUESTION,)) == solo
    assert paired.decisions[0] == solo.decisions[0]
    assert paired.decisions[0].positions == (2, 3)
    assert paired.decisions[1].positions == (2, 3, 4)

    prefix = dict(paired.prefix_states)
    first, second = (dict(decision.states) for decision in paired.decisions)
    for slot, snapshot in prefix.items():
        assert snapshot is not first[slot] and first[slot] is not second[slot]
        if slot.layer % 4 == 3:
            assert first[slot].keys[:2] == second[slot].keys[:2] == snapshot.keys
            assert first[slot].values[:2] == second[slot].values[:2] == snapshot.values
            assert len(first[slot].keys) == 4 and len(second[slot].keys) == 5
    for layer in (4, 7, 8, 11, 12, 15):
        assert prefix[contract.LayerPass(layer, 0)] != prefix[contract.LayerPass(layer, 1)]


def test_future_visibility_is_attention_only(source):
    metadata = contract.convert_metadata(source, "zen5")
    runtime = contract.load_mock_runtime(metadata, "zen5")
    base = runtime.prefill(STATE, (QUESTION,)).decisions[0]
    changed = runtime.prefill(STATE, (replace(QUESTION, tokens=(0.5, 2.0)),)).decisions[0]
    before, after = dict(base.states), dict(changed.states)
    # First question token reaches the first attention layer without seeing its future.
    assert before[contract.LayerPass(3, 0)].keys[2] == after[contract.LayerPass(3, 0)].keys[2]
    # At the next attention layer the first token already includes future attention.
    assert before[contract.LayerPass(7, 0)].keys[2] != after[contract.LayerPass(7, 0)].keys[2]


@pytest.mark.parametrize("target", list(contract.Target))
def test_lora_toggle_is_bit_exact_and_delta_is_branch_local(source, target):
    metadata = contract.convert_metadata(source, target)
    base = contract.load_mock_runtime(metadata, target)
    attached = contract.load_mock_runtime(metadata, target, adapter=contract.LoRA(0.5, 2, 0.25))
    question = replace(QUESTION, tokens=(0.5,))
    baseline = base.prefill(STATE, (question, SIBLING))
    disabled = attached.prefill(STATE, (question, SIBLING))
    assert disabled == baseline
    assert pack("<f", disabled.decisions[0].final_hidden) == pack(
        "<f", baseline.decisions[0].final_hidden
    )
    enabled = attached.prefill(STATE, (replace(question, lora_enabled=True), SIBLING))
    assert enabled.prefix_states == baseline.prefix_states
    assert enabled.decisions[1] == baseline.decisions[1]
    slot = contract.LayerPass(0, 0)
    original_state = dict(baseline.decisions[0].states)[slot]
    changed_state = dict(enabled.decisions[0].states)[slot]
    assert changed_state.conv - original_state.conv == 0.125
    assert changed_state.delta - original_state.delta == 0.125
    assert enabled.decisions[0].logits != baseline.decisions[0].logits
    assert attached.prefill(STATE, (question, SIBLING)) == disabled
    with pytest.raises(contract.ContractError, match="without a supported attachment"):
        base.prefill(STATE, (replace(question, lora_enabled=True),))


@pytest.mark.parametrize("target", list(contract.Target))
def test_zero_decode_final_position_answer_codes(source, target):
    runtime = contract.load_mock_runtime(contract.convert_metadata(source, target), target)
    result = runtime.prefill(STATE, (QUESTION, SIBLING))
    assert result.target is target
    assert result.decode_steps == 0
    assert [decision.answer_code for decision in result.decisions] == ["B", "C"]
    first = result.decisions[0]
    # The final physical layer is attention, whose stored query key is its input.
    last = dict(first.states)[contract.LayerPass(31, 0)]
    weights = [1 + abs(key) for key in last.keys]
    final = last.keys[-1] + sum(w * v for w, v in zip(weights, last.values)) / (64 * sum(weights))
    assert first.final_hidden == unpack("<f", pack("<f", final))[0]
    assert first.logits == (first.final_hidden * 0.25, first.final_hidden * 0.5)
    assert dict(first.probabilities)["B"] == pytest.approx(
        1 / (1 + exp((first.logits[0] - first.logits[1]) / QUESTION.temperature))
    )
    assert sum(dict(first.probabilities).values()) == pytest.approx(1)


_DROP = object()


@pytest.mark.parametrize("target", list(contract.Target))
@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("recurrence.layout", "single_euler", "unrecognized"),
        ("recurrence.block_count", _DROP, "missing"),
        ("recurrence.block_bounds", _DROP, "missing"),
        ("recurrence.pass_count", _DROP, "missing"),
        ("recurrence.steps", _DROP, "missing"),
        ("recurrence.block_count", 0, "unsupported"),
        ("recurrence.block_count", 2, "unsupported"),
        ("recurrence.block_count", 3.0, "unsupported"),
        ("recurrence.block_bounds", [4, 8, 8, 12, 13, 16], "unsupported"),
        ("recurrence.pass_count", 1, "unsupported"),
        ("recurrence.steps", [1.0], "unsupported"),
        ("recurrence.steps", [0.5, float("nan")], "unsupported"),
        ("version", True, "unsupported"),
        ("attention_mask", "causal", "unsupported"),
        ("lora_mode", "state_reread", "unsupported LoRA"),
    ],
)
def test_converter_and_loader_reject_bad_headers(source, target, key, value, error):
    metadata = contract.convert_metadata(source, target)
    wire_key = "mobius_flash." + key
    if value is _DROP:
        del source[key]
        del metadata[wire_key]
    else:
        source[key] = value
        metadata[wire_key] = value
    with pytest.raises(contract.ContractError, match=error):
        contract.convert_metadata(source, target)
    with pytest.raises(contract.ContractError, match=error):
        contract.load_mock_runtime(metadata, target)


@pytest.mark.parametrize("target", list(contract.Target))
def test_refuse_generic_qwen_and_runtime_graph_fallback(source, target):
    metadata = contract.convert_metadata(source, target)
    with pytest.raises(contract.ContractError, match="missing"):
        contract.convert_metadata({"architecture": "qwen35"}, target)
    with pytest.raises(contract.ContractError, match="missing"):
        contract.load_mock_runtime({"general.architecture": "qwen35"}, target)
    with pytest.raises(contract.ContractError, match="general.architecture"):
        contract.load_mock_runtime(metadata | {"general.architecture": "qwen35"}, target)
    for graph in (
        (),
        tuple(contract.LayerPass(layer, 0) for layer in range(32)),
        contract.LOOP_SCHEDULE[::-1],
    ):
        with pytest.raises(contract.ContractError, match="44-pass loop graph"):
            contract.load_mock_runtime(metadata, target, graph_schedule=graph)


def test_refuse_unsupported_target_and_attachment(source):
    with pytest.raises(contract.ContractError, match="backend"):
        contract.convert_metadata(source, "gfx942")
    metadata = contract.convert_metadata(source, "zen5")
    with pytest.raises(contract.ContractError, match="backend"):
        contract.load_mock_runtime(metadata, "gfx942", adapter=contract.LoRA(1, 1))
    with pytest.raises(contract.ContractError, match="attachment"):
        contract.load_mock_runtime(metadata, "zen5", adapter=object())
    for target in contract.Target:
        disabled = contract.convert_metadata(source | {"lora_mode": "none"}, target)
        with pytest.raises(contract.ContractError, match="attachment"):
            contract.load_mock_runtime(disabled, target, adapter=contract.LoRA(1, 1))


def test_readout_count_boundaries(source):
    runtime = contract.load_mock_runtime(contract.convert_metadata(source, "zen5"), "zen5")
    rows = tuple((str(index), 0.5) for index in range(255))
    question = replace(QUESTION, answer_rows=rows)
    decision = runtime.prefill(STATE, (question,)).decisions[0]
    assert decision.answer_code == "0"
    assert len(decision.probabilities) == 255
    for invalid_rows in ((), rows + (("extra", 1.0),)):
        with pytest.raises(contract.ContractError, match="answer code count"):
            runtime.prefill(STATE, (replace(question, answer_rows=invalid_rows),))
    with pytest.raises(contract.ContractError, match="between 1 and 64"):
        runtime.prefill(STATE, (question,) * 65)
