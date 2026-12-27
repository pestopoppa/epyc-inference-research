"""Contract checks with optional NumPy and torch coverage."""

import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.colab_prep import torchspec_replay_contract as replay  # noqa: E402


def test_crc32c_and_every_single_bit_corruption():
    assert replay.crc32c(b"") == 0
    assert replay.crc32c(b"123456789") == 0xE3069283
    data = replay.encode_replay_record({"id": "test"}, b"features")
    assert replay.decode_replay_record(data) == ({"id": "test"}, b"features")
    for offset in range(len(data)):
        for bit in range(8):
            corrupted = bytearray(data)
            corrupted[offset] ^= 1 << bit
            with pytest.raises(ValueError):
                replay.decode_replay_record(bytes(corrupted))
    for malformed in (data[:-1], data + b"x", b""):
        with pytest.raises(ValueError):
            replay.decode_replay_record(malformed)


def test_capture_once_replay_many(tmp_path):
    path = tmp_path / "capture.tsr"
    header = dict(num_tokens=3, hidden_size=2, num_taps=1, dtype_bytes=2,
                  loss_spans=[1, 2], assistant_mask=[0, 1, 1], anchor_positions=[1, 2],
                  anchor_cap=2, zero_resampling=True)
    payload = bytes(3 * replay.bytes_per_token(2, 1))
    replay.write_hidden_state_record(path, header, payload)
    with pytest.raises(FileExistsError):
        replay.write_hidden_state_record(path, header, payload)
    for _ in range(3):
        assert replay.read_hidden_state_record(path) == (header, payload)
    with pytest.raises(ValueError, match="payload"):
        replay.write_hidden_state_record(tmp_path / "short", header, payload[:-1])
    path.write_bytes(replay.encode_replay_record(dict(header, loss_spans=[0, 3]), payload))
    with pytest.raises(ValueError, match="non-assistant"):
        replay.read_hidden_state_record(path)
    path.write_bytes(replay.encode_replay_record(dict(header, assistant_mask=None), payload))
    with pytest.raises(ValueError, match="eligibility"):
        replay.read_hidden_state_record(path)


@pytest.mark.parametrize(("mask", "spans"), [
    ([0, 0, 1, 1, 0, 1, 0], [2, 2, 1, 1, 1]),
    ([1, 1], [0, 2]),
    ([0, 1, 0], [1, 1, 1]),
])
def test_loss_mask_roundtrip(mask, spans):
    assert replay.encode_packed_loss_mask(mask, assistant_mask=mask) == spans
    assert replay.decode_packed_loss_mask(spans, assistant_mask=mask, num_tokens=len(mask)) == mask


def test_loss_mask_rejects_empty_noncanonical_and_prompt_leakage():
    for mask in ([], [0, 0], [0, 2], [0, 1.0]):
        with pytest.raises(ValueError):
            replay.encode_packed_loss_mask(mask)
    for spans in ([], [2], [2, 0], [-1, 2], [1, 2, 0, 4], [1, True]):
        with pytest.raises(ValueError):
            replay.decode_packed_loss_mask(spans)
    with pytest.raises(ValueError, match="non-assistant"):
        replay.encode_packed_loss_mask([1, 1], assistant_mask=[0, 1])
    with pytest.raises(ValueError, match="non-assistant"):
        replay.decode_packed_loss_mask([0, 2], assistant_mask=[0, 1])
    with pytest.raises(ValueError, match="cover"):
        replay.decode_packed_loss_mask([1, 2], num_tokens=4)


def test_fixed_anchors():
    assert replay.validate_anchor_metadata([0, 2], 2, True, num_tokens=3) == (0, 2)
    for positions, cap, fixed in (
        ([1, 1], 2, True), ([2, 1], 2, True), ([-1], 2, True),
        ([3], 2, True), ([0, 1], 1, True), ([0], 2, False), ([0], 2, 1),
    ):
        with pytest.raises(ValueError):
            replay.validate_anchor_metadata(positions, cap, fixed, num_tokens=3)


def test_replay_economics():
    assert replay.bytes_per_token(5120, 5) == 61_448
    figures = replay.compute_replay_breakeven(281, 70, 330, 2)
    assert round(figures["break_even_epochs"], 4) == 1.0808
    assert figures["saved_at_2"] == figures["saved_at_epochs"] == 239
    assert figures["break_even"] is True
    assert not replay.compute_replay_breakeven(281, 70, 330, 1)["break_even"]
    assert replay.compute_replay_breakeven(260, 70, 330, 1)["break_even"]
    assert math.isinf(replay.compute_replay_breakeven(281, 330, 70, 2)["break_even_epochs"])
    budget = replay.generate_prs_budget_sheet((100, 1000))
    assert set(budget["models"]) == {"Qwen3.8-27B DF2-FT-1", "DS41F-1214 DFlash2 v2"}
    for model in budget["models"].values():
        assert model["hidden_bytes_per_token"] == 61_440
        assert model["token_id_bytes"] == 8
        assert model["storage_bytes"][1000] == 61_448_000
    assert budget["kimi_k3_reference_gpu_hours"] == figures


def test_tap_contract_and_environment(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_DFLASH_AUX_STREAM", raising=False)
    contract = replay.validate_tap_contract([1, 4, 8], 5120, True, "prefix", concatenated_width=15360)
    assert contract.tap_layers == (1, 4, 8)
    assert contract.concatenated_width == 15360
    assert contract.fc_norm and contract.aux_hidden_stream == "prefix"
    for layers in ([], [2, 1], [1, 1], [-1, 1]):
        with pytest.raises(ValueError):
            replay.validate_tap_contract(layers, 5120, True, "prefix")
    with pytest.raises(ValueError, match="width"):
        replay.validate_tap_contract([1, 2], 5120, True, "prefix", concatenated_width=5120)
    monkeypatch.setenv("TOKENSPEED_DFLASH_AUX_STREAM", "attn_res")
    for size in (None, 0, -1):
        with pytest.raises(ValueError, match="block_size"):
            replay.validate_tap_contract([1], 5120, True, "prefix", size)
    assert replay.validate_tap_contract([1], 5120, True, "prefix", 4).aux_hidden_stream == "attn_res"
    assert replay.validate_tap_contract([1], 5120, True, "attn_res",
                                        env_override="prefix").aux_hidden_stream == "prefix"
    with pytest.raises(ValueError, match="aux_hidden_stream"):
        replay.validate_tap_contract([1], 5120, True, "prefix", env_override="invalid")
    assert replay.resolve_incremental_proj(True) is False
    assert replay.resolve_incremental_proj(False) is True
    assert replay.resolve_incremental_proj(False, requested=False) is False


def _norm_inputs():
    rng = random.Random(42)
    weights = [[rng.uniform(0.7, 1.3) for _ in range(33)] for _ in range(5)]
    values = [[[rng.gauss(0, 0.1 * (tap + 1)) for _ in range(33)] for tap in range(5)] for _ in range(8)]
    values[0][0] = [0.0] * 33
    return values, weights


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


@pytest.mark.parametrize("quantize", [_f32, _bf16])
def test_python_segmented_rmsnorm_across_eight_prompts(quantize):
    values, weights = _norm_inputs()
    inputs = [[[quantize(x) for x in tap] for tap in prompt] for prompt in values]
    result = replay.segmented_rmsnorm(inputs, weights)
    assert len(result) == 8
    for actual, prompt in zip(result, inputs):
        expected = []
        for tap, weight in zip(prompt, weights):
            scale = (sum(x ** 2 for x in tap) / len(tap) + 1e-6) ** -0.5
            expected.extend(quantize(x * scale * w) for x, w in zip(tap, weight))
        assert len(actual) == 165
        assert max(abs(quantize(a) - b) for a, b in zip(actual, expected)) <= 1e-2


def test_numpy_segmented_rmsnorm():
    np = pytest.importorskip("numpy")
    values, weights = map(lambda value: np.array(value, dtype=np.float32), _norm_inputs())
    expected = []
    for tap, weight in zip(np.moveaxis(values, -2, 0), weights):
        expected.append(tap * weight / np.sqrt((tap ** 2).mean(axis=-1, keepdims=True) + 1e-6))
    result = replay.segmented_rmsnorm(values, weights)
    assert result.dtype == values.dtype
    assert result.shape == (8, 165)
    assert np.max(np.abs(result - np.concatenate(expected, axis=-1))) <= 1e-2


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_torch_segmented_rmsnorm(dtype_name):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    values, weights = (torch.tensor(value, dtype=dtype) for value in _norm_inputs())
    expected = []
    for tap, weight in zip(values.unbind(-2), weights.unbind(0)):
        expected.append(torch.nn.functional.rms_norm(tap.float(), (33,), weight.float(), 1e-6))
    result = replay.segmented_rmsnorm(values, weights)
    assert result.dtype == dtype and result.shape == (8, 165)
    assert (result.float() - torch.cat(expected, dim=-1).to(dtype).float()).abs().max() <= 1e-2


def _row(source, *turns):
    return {"source": source, "conversations": [{"from": role, "value": text} for role, text in turns]}


@pytest.mark.parametrize(("template", "call", "result", "end"), [
    ("qwen", "<tool_call>", "<tool_response>", "<|im_start|>assistant\n"),
    ("deepseek", "<｜DSML｜ calls>", "<tool_result>", "<｜Assistant｜></think>"),
])
def test_target_manifest_removes_foreign_turns_and_translates_tools(template, call, result, end):
    kimi_call = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0"
        '<|tool_call_argument_begin|>{"city":"Paris"}<|tool_call_end|><|tool_calls_section_end|>'
    )
    row = _row("continual_tool_kimi", ("system", f"Example: {kimi_call}"),
               ("human", "Weather?"), ("gpt", "foreign answer " + kimi_call),
               ("human", '## Return of functions.weather:0\n{"temp":15}'),
               ("assistant", {"secret": "foreign response"}), ("human", "In Celsius?"))
    manifest = replay.build_target_regenerated_prompt_manifest([row], template)
    assert manifest["foreign_response_tokens_retained"] == 0
    entry, = manifest["prompts"]
    assert [turn["role"] for turn in entry["messages"]] == ["system", "user", "tool", "user"]
    assert entry["messages"][2]["tool_call_id"] == "functions.weather:0"
    assert entry["prompt"].count(call) == 1
    assert result in entry["prompt"]
    assert entry["prompt"].endswith(end)
    assert "secret" not in repr(manifest) and "foreign answer" not in repr(manifest)
    assert "<|tool_call_" not in entry["prompt"] and "Return of" not in entry["prompt"]


def test_manifest_vision_sampling_and_digest():
    vision = [{"type": "image_url", "image_url": {"url": "https://example.test/image"}},
              {"type": "text", "text": "Describe it"}]
    rows = [_row("llava_instruct", ("human", "image")), _row("general", ("human", json.dumps(vision)))]
    for source in ("general", "tools", "dcagent", "reasoning"):
        rows.extend(_row(source, ("human", f"{source} prompt {i}")) for i in range(200))
    rows.append(_row("assistant_only", ("gpt", "discarded")))
    manifest = replay.build_target_regenerated_prompt_manifest(rows, max_prompts=120)
    assert manifest == replay.build_target_regenerated_prompt_manifest(rows, max_prompts=120)
    digest = manifest.pop("sha256")
    serialized = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert digest == hashlib.sha256(serialized.encode()).hexdigest()
    counts = manifest["source_counts"]
    assert set(counts) == {"general", "tools", "dcagent", "reasoning"}
    assert sum(counts.values()) == 120
    assert all(counts[source] > counts["general"] for source in ("tools", "dcagent", "reasoning"))
    assert replay.build_target_regenerated_prompt_manifest(rows, max_prompts=0)["prompts"] == []
    with_vision = replay.build_target_regenerated_prompt_manifest(rows[:2], include_vision=True)
    assert with_vision["source_counts"] == {"llava_instruct": 1, "general": 1}
    image_prompt = next(p for p in with_vision["prompts"] if p["source"] == "general")
    assert "<|image_pad|>" in image_prompt["prompt"] and image_prompt["messages"][0]["images"]


def test_hybrid_arch_and_dspark_loss():
    arch = replay.HybridDrafterArchConfig()
    assert (arch.num_layers, arch.swa_layers, arch.swa_window, arch.full_layers) == (5, 4, 4096, 1)
    assert arch.block_size == 8 and arch.is_causal is False
    assert replay.compute_tap_layers(40, arch.late_skewed_tap_ratios) == (8, 16, 28, 33, 38)
    assert replay.compute_tap_layers(10, (0, 1)) == (0, 9)
    for ratios in ((0.1, 0.11), (0.8, 0.2), (-0.1,), (1.1,), ()):
        with pytest.raises(ValueError):
            replay.compute_tap_layers(10, ratios)
    with pytest.raises(ValueError):
        replay.HybridDrafterArchConfig(swa_layers=3)
    loss = replay.DSparkLossConfig()
    assert (loss.ce_weight, loss.l1_weight, loss.confidence_weight) == (0.1, 0.9, 1.0)
    assert (loss.gamma, loss.markov_rank, loss.lr, loss.warmup_ratio) == (4.0, 256, 5e-5, 0.04)
    assert replay.decayed_position_weights() == pytest.approx([math.exp(-i / 4) for i in range(7)])
    assert replay.decayed_position_weights(2, 2) == pytest.approx([1, math.exp(-0.5)])
    with pytest.raises(ValueError):
        replay.decayed_position_weights(gamma=0)
