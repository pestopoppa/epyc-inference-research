"""Offline replay records and reference contracts for Colab drafter experiments."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

_FRAME = struct.Struct("<4sIQ")
_CRC = struct.Struct("<I")
_MAGIC = b"TSR1"


def _crc_table():
    table = []
    for byte in range(256):
        for _ in range(8):
            byte = (byte >> 1) ^ (0x82F63B78 if byte & 1 else 0)
        table.append(byte)
    return tuple(table)


_CRC_TABLE = _crc_table()

try:
    import google_crc32c as _google_crc32c  # type: ignore
except Exception:
    _google_crc32c = None


def _load_native_crc32c():
    """Compile a tiny C slicing-by-8 / SSE4.2 Castagnoli CRC32C helper on demand if gcc is present."""
    if _google_crc32c is not None:
        return None
    import ctypes
    import shutil
    import subprocess
    import tempfile

    so_path = Path(tempfile.gettempdir()) / "_torchspec_crc32c.so"
    if not so_path.is_file():
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            return None
        c_src = r"""
#include <stdint.h>
#include <stddef.h>
static uint32_t tbl[256];
static int inited = 0;
static void init_tbl(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & -(c & 1u));
        tbl[i] = c;
    }
    inited = 1;
}
uint32_t crc32c_buf(const uint8_t *p, size_t n) {
    if (!inited) init_tbl();
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
#ifdef __SSE4_2__
    uint64_t c64 = crc;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        __builtin_memcpy(&v, p + i, 8);
        c64 = __builtin_ia32_crc32di(c64, v);
    }
    crc = (uint32_t)c64;
    for (; i < n; ++i) crc = __builtin_ia32_crc32qi(crc, p[i]);
#else
    for (; i < n; ++i) crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
#endif
    return crc ^ 0xFFFFFFFFu;
}
"""
        c_file = Path(tempfile.gettempdir()) / "_torchspec_crc32c.c"
        c_file.write_text(c_src)
        tmp_so = Path(str(so_path) + f".{os.getpid()}.tmp")
        for flags in (["-O3", "-msse4.2", "-shared", "-fPIC"], ["-O3", "-shared", "-fPIC"]):
            rc = subprocess.run([cc, *flags, str(c_file), "-o", str(tmp_so)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if rc == 0:
                os.replace(tmp_so, so_path)
                break
        if not so_path.is_file():
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.crc32c_buf.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.crc32c_buf.restype = ctypes.c_uint32
        if int(lib.crc32c_buf(b"123456789", 9)) == 0xE3069283:
            return lib.crc32c_buf
    except Exception:
        return None
    return None


_NATIVE_CRC32C = _load_native_crc32c()


def crc32c(data: bytes) -> int:
    if _google_crc32c is not None:
        return int(_google_crc32c.value(data))
    if _NATIVE_CRC32C is not None:
        buf = data if isinstance(data, (bytes, bytearray)) else bytes(data)
        return int(_NATIVE_CRC32C(buf, len(buf)))
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def encode_replay_record(header: dict, payload: bytes) -> bytes:
    """Frame a JSON header and opaque payload with a little-endian CRC32C."""
    if not isinstance(header, dict):
        raise ValueError("record header must be an object")
    metadata = _json(header).encode()
    body = _FRAME.pack(_MAGIC, len(metadata), len(payload)) + metadata + payload
    return body + _CRC.pack(crc32c(body))


def decode_replay_record(record: bytes) -> tuple[dict, bytes]:
    if len(record) < _FRAME.size + _CRC.size:
        raise ValueError("truncated replay record")
    magic, header_size, payload_size = _FRAME.unpack_from(record)
    end = _FRAME.size + header_size + payload_size
    if magic != _MAGIC or end + _CRC.size != len(record):
        raise ValueError("invalid replay record framing")
    if crc32c(memoryview(record)[:end]) != _CRC.unpack_from(record, end)[0]:
        raise ValueError("replay record CRC32C mismatch")
    split = _FRAME.size + header_size
    header = json.loads(record[_FRAME.size:split])
    if not isinstance(header, dict):
        raise ValueError("record header must be an object")
    return header, record[split:end]


def _integer(value, minimum=0):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _validate_mask(mask, assistant_mask):
    if any(not isinstance(bit, Integral) or bit not in (0, 1) for bit in mask):
        raise ValueError("loss mask must contain binary integers")
    if assistant_mask is not None:
        roles = tuple(assistant_mask)
        if len(roles) != len(mask) or any(
            not isinstance(bit, Integral) or bit not in (0, 1) for bit in roles
        ):
            raise ValueError("assistant mask must be binary and aligned with loss mask")
        if any(loss and not assistant for loss, assistant in zip(mask, roles)):
            raise ValueError("loss mask supervises a non-assistant token")


def encode_packed_loss_mask(mask, *, assistant_mask=None) -> list[int]:
    """Pack binary loss eligibility. Pass independent role eligibility to check provenance."""
    mask = tuple(mask)
    _validate_mask(mask, assistant_mask)
    if 1 not in mask:
        raise ValueError("loss mask must contain a supervised span")
    spans = [0]
    for bit in mask:
        if bit != (len(spans) - 1) % 2:
            spans.append(0)
        spans[-1] += 1
    return spans


def decode_packed_loss_mask(spans, *, assistant_mask=None, num_tokens=None) -> list[int]:
    spans = tuple(spans)
    if len(spans) < 2 or any(not _integer(n, int(i > 0)) for i, n in enumerate(spans)):
        raise ValueError("invalid alternating loss spans")
    if num_tokens is not None and sum(spans) != num_tokens:
        raise ValueError("loss spans do not cover the record")
    mask = [i % 2 for i, length in enumerate(spans) for _ in range(length)]
    _validate_mask(mask, assistant_mask)
    return mask


def _ascending(positions):
    return bool(positions) and all(_integer(p) for p in positions) and all(
        a < b for a, b in zip(positions, positions[1:])
    )


def validate_anchor_metadata(anchor_positions, anchor_cap, zero_resampling, *, num_tokens=None):
    """Validate fixed, zero-based anchor indices and return an immutable tuple."""
    positions = tuple(anchor_positions)
    if not _integer(anchor_cap, 1) or len(positions) > anchor_cap or not _ascending(positions):
        raise ValueError("anchors must be ascending unique positions within a positive cap")
    if zero_resampling is not True:
        raise ValueError("offline replay requires zero_resampling=True")
    if num_tokens is not None and positions[-1] >= num_tokens:
        raise ValueError("anchor position outside the record")
    return positions


def _validate_hidden_record(header, payload):
    try:
        n = header["num_tokens"]
        stride = bytes_per_token(header["hidden_size"], header["num_taps"], header["dtype_bytes"])
        if not _integer(n, 1) or n * stride != len(payload):
            raise ValueError("hidden-state payload size does not match metadata")
        if header["assistant_mask"] is None:
            raise ValueError("hidden-state replay requires independent assistant eligibility")
        decode_packed_loss_mask(
            header["loss_spans"], assistant_mask=header["assistant_mask"], num_tokens=n
        )
        validate_anchor_metadata(
            header["anchor_positions"], header["anchor_cap"], header["zero_resampling"], num_tokens=n
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid hidden-state record metadata") from exc


def write_hidden_state_record(path, header, payload):
    """Capture one record to a fresh file. Payload rows hold int64 IDs and hidden states."""
    _validate_hidden_record(header, payload)
    record = encode_replay_record(header, payload)
    with Path(path).open("xb") as file:
        file.write(record)


def read_hidden_state_record(path):
    """Verify an offline capture on every read."""
    header, payload = decode_replay_record(Path(path).read_bytes())
    _validate_hidden_record(header, payload)
    return header, payload


def bytes_per_token(d, k, dtype_bytes=2) -> int:
    if not (_integer(d, 1) and _integer(k) and _integer(dtype_bytes, 1)):
        raise ValueError("invalid hidden-state dimensions")
    return (k + 1) * d * dtype_bytes + 8


def compute_replay_breakeven(P, R, S, epochs):
    """Return GPU-hour costs and the fractional epoch threshold for amortizing capture."""
    if any(not math.isfinite(x) or x < 0 for x in (P, R, S, epochs)):
        raise ValueError("costs and epochs must be finite and nonnegative")
    delta = S - R
    return {
        "break_even_epochs": P / delta if delta > 0 else (0.0 if P == 0 else math.inf),
        "break_even": epochs * delta >= P,
        "replay_cost": P + epochs * R,
        "streaming_cost": epochs * S,
        "saved_at_epochs": epochs * delta - P,
        "saved_at_2": 2 * delta - P,
    }


def generate_prs_budget_sheet(token_counts=(100_000, 1_000_000)):
    """Produce uncompressed planning budgets. GPU-hours use the Kimi-K3 reference only."""
    counts = tuple(token_counts)
    if any(not _integer(n) for n in counts):
        raise ValueError("token counts must be nonnegative integers")
    stride = bytes_per_token(5120, 5)
    return {
        "models": {
            name: {
                "hidden_size": 5120, "num_taps": 5, "dtype_bytes": 2,
                "hidden_bytes_per_token": stride - 8,
                "token_id_bytes": 8, "bytes_per_token": stride,
                "storage_bytes": {n: n * stride for n in counts},
            }
            for name in ("Qwen3.8-27B DF2-FT-1", "DS41F-1214 DFlash2 v2")
        },
        "kimi_k3_reference_gpu_hours": compute_replay_breakeven(281, 70, 330, 2),
    }


@dataclass(frozen=True)
class TapContract:
    tap_layers: tuple[int, ...]
    target_hidden_size: int
    fc_norm: bool
    aux_hidden_stream: str
    attn_res_block_size: int | None = None

    @property
    def concatenated_width(self) -> int:
        return len(self.tap_layers) * self.target_hidden_size

    def validate_width(self, width):
        if not _integer(width, 1) or width != self.concatenated_width:
            raise ValueError(f"expected concatenated tap width {self.concatenated_width}")


def validate_tap_contract(tap_layers, target_hidden_size, fc_norm, aux_hidden_stream,
                          attn_res_block_size=None, env_override=None, *, concatenated_width=None):
    layers = tuple(tap_layers)
    if not _ascending(layers) or not _integer(target_hidden_size, 1) or type(fc_norm) is not bool:
        raise ValueError("invalid tap layers, hidden size, or fc_norm")
    stream = os.environ.get("TOKENSPEED_DFLASH_AUX_STREAM", aux_hidden_stream)
    if env_override is not None:
        stream = env_override
    if stream not in ("prefix", "attn_res"):
        raise ValueError("aux_hidden_stream must be prefix or attn_res")
    if stream == "attn_res" and not _integer(attn_res_block_size, 1):
        raise ValueError("attn_res requires a positive attn_res_block_size")
    contract = TapContract(layers, target_hidden_size, fc_norm, stream, attn_res_block_size)
    if concatenated_width is not None:
        contract.validate_width(concatenated_width)
    return contract


def resolve_incremental_proj(fc_norm, requested=True) -> bool:
    """Stand down with fc_norm because the complete tap segments must be normalized before projection."""
    if fc_norm and requested:
        logging.getLogger(__name__).debug(
            "Incremental projection disabled because fc_norm requires per-tap RMSNorm before projection"
        )
    return bool(requested and not fc_norm)


def segmented_rmsnorm(values, weights=None, eps=1e-6):
    """Normalize each [..., taps, d] segment, then flatten taps in ascending order.

    Python inputs are nested sequences. NumPy and torch inputs accumulate in
    fp32 and return the input dtype, including torch bf16.
    """
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    backend = type(values).__module__.split(".")[0]
    if backend in ("numpy", "torch"):
        if values.ndim < 2 or min(values.shape[-2:]) < 1:
            raise ValueError("expected nonempty tap and hidden axes")
        if backend == "torch":
            import torch

            x = values.float()
            scale = (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
            weight = 1 if weights is None else torch.as_tensor(weights, device=x.device).float()
            if weights is not None and weight.shape != x.shape[-2:]:
                raise ValueError("weights must have shape [taps, d]")
            return (x * scale * weight).to(values.dtype).flatten(-2)

        import numpy as np

        x = values.astype(np.float32)
        scale = np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
        weight = 1 if weights is None else np.asarray(weights, dtype=np.float32)
        if weights is not None and weight.shape != x.shape[-2:]:
            raise ValueError("weights must have shape [taps, d]")
        return (x * scale * weight).astype(values.dtype).reshape(*x.shape[:-2], -1)

    if not values or not values[0]:
        raise ValueError("expected nonempty tap and hidden axes")
    if isinstance(values[0][0], (list, tuple)):
        return [segmented_rmsnorm(batch, weights, eps) for batch in values]
    width = len(values[0])
    if any(len(tap) != width for tap in values) or (
        weights is not None and (len(weights) != len(values) or any(len(w) != width for w in weights))
    ):
        raise ValueError("expected consistent [taps, d] dimensions")
    normalized = []
    for i, tap in enumerate(values):
        rms = math.sqrt(math.fsum(x * x for x in tap) / width + eps)
        weight = weights[i] if weights is not None else (1,) * width
        normalized.extend(x / rms * w for x, w in zip(tap, weight))
    return normalized


_KIMI_CALL = re.compile(
    r"<\|tool_call_begin\|>(.*?)<\|tool_call_argument_begin\|>(.*?)<\|tool_call_end\|>",
    re.DOTALL,
)
_KIMI_SECTION = re.compile(
    r"<\|tool_calls_section_begin\|>(.*?)<\|tool_calls_section_end\|>", re.DOTALL
)
_TOOL_RESULT = re.compile(r"^(?:## )?Return of ([^\r\n]+)\r?\n")
_CHAT_DELIMITERS = re.compile(r"<\|im_(?:start|end)\|>|<｜(?:User|Assistant|begin▁of▁sentence|end▁of▁sentence)｜>")


def _render_kimi_calls(text, template):
    def render_call(match):
        name = match[1].strip().removeprefix("functions.").rsplit(":", 1)[0]
        if not re.fullmatch(r"[\w.-]+", name):
            raise ValueError("invalid Kimi tool name")
        arguments = json.loads(match[2])
        if not isinstance(arguments, dict):
            raise ValueError("Kimi tool arguments must be an object")
        if template == "qwen":
            return f"<tool_call>\n{_json({'name': name, 'arguments': arguments})}\n</tool_call>"
        params = []
        for key, value in arguments.items():
            safe_key = key.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            is_string = isinstance(value, str)
            value = value if is_string else _json(value)
            params.append(
                f'<｜DSML｜ parameter name="{safe_key}" string="{str(is_string).lower()}">'
                f"{value}</｜DSML｜ parameter>"
            )
        return "\n".join([f'<｜DSML｜ invoke name="{name}">', *params, "</｜DSML｜ invoke>"])

    def render_section(match):
        calls = _KIMI_CALL.sub(lambda call: render_call(call) + "\n", match[1]).strip()
        if template == "deepseek":
            return f"<｜DSML｜ calls>\n{calls}\n</｜DSML｜ calls>"
        return calls

    text = _KIMI_SECTION.sub(render_section, text)
    text = _KIMI_CALL.sub(render_call, text)
    if "<|tool_call" in text:
        raise ValueError("incomplete Kimi tool call markers")
    return text


def _prompt_entry(row, source, template, include_vision):
    if not include_vision and any(label in source.lower() for label in ("llava", "vision")):
        return None
    messages = []
    for turn in row["conversations"]:
        role = turn.get("from", turn.get("role"))
        if role in ("gpt", "assistant"):
            continue
        if role not in ("human", "user", "system", "tool"):
            raise ValueError(f"unknown conversation role {role!r}")
        content = turn.get("value", turn.get("content"))
        images = []
        if isinstance(content, str) and content.lstrip().startswith("["):
            try:
                blocks = json.loads(content)
            except ValueError:
                blocks = None
            if isinstance(blocks, list) and all(isinstance(b, dict) and "type" in b for b in blocks):
                content = blocks
        if isinstance(content, list):
            pieces = []
            for block in content:
                if block["type"] == "image_url":
                    if not include_vision:
                        return None
                    images.append(block["image_url"])
                    pieces.append("<|vision_start|><|image_pad|><|vision_end|>" if template == "qwen" else "<｜image｜>")
                elif block["type"] == "text":
                    pieces.append(block["text"])
                else:
                    raise ValueError("unknown multimodal block")
            content = "".join(pieces)
        if not isinstance(content, str) or _CHAT_DELIMITERS.search(content):
            raise ValueError("invalid prompt content or embedded chat delimiter")
        role = "user" if role == "human" else role
        result = _TOOL_RESULT.match(content) if role in ("user", "tool") else None
        if result:
            content = content[result.end():]
            role = "tool"
        message = {"role": role, "content": _render_kimi_calls(content, template)}
        if result:
            message["tool_call_id"] = result[1]
        if images:
            message["images"] = images
        messages.append(message)
    if not any(msg["role"] == "user" for msg in messages):
        return None

    chunks = ["<｜begin▁of▁sentence｜>"] if template == "deepseek" else []
    previous = None
    for message in messages:
        role, content = message["role"], message["content"]
        if template == "qwen":
            if previous == "tool" and role != "tool":
                chunks.append("<|im_end|>\n")
            if role == "tool":
                if previous != "tool":
                    chunks.append("<|im_start|>user")
                chunks.append(f"\n<tool_response>\n{content}\n</tool_response>")
            else:
                chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "tool":
            if previous not in ("user", "tool"):
                chunks.append("<｜User｜>")
            chunks.append(f"<tool_result>{content}</tool_result>")
        else:
            if role == "user" and previous not in ("user", "tool"):
                chunks.append("<｜User｜>")
            elif role == "user":
                chunks.append("\n")
            chunks.append(content)
        previous = role
    if template == "qwen" and previous == "tool":
        chunks.append("<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n" if template == "qwen" else "<｜Assistant｜></think>")
    return {"source": source, "messages": messages, "prompt": "".join(chunks)}


def build_target_regenerated_prompt_manifest(rows, target_template="qwen", include_vision=False,
                                             max_prompts=None, seed=42):
    """Prepare target-generation inputs from the Apache-2.0 kimi-mtp-dataset."""
    if target_template not in ("qwen", "deepseek"):
        raise ValueError("target_template must be qwen or deepseek")
    if max_prompts is not None and not _integer(max_prompts):
        raise ValueError("max_prompts must be a nonnegative integer")
    strata = defaultdict(list)
    for row in rows:
        source = row["source"]
        entry = _prompt_entry(row, source, target_template, include_vision)
        if entry is not None:
            strata[source].append(entry)
    rng = random.Random(seed)
    ranked = []
    for source, entries in sorted(strata.items()):
        weight = 3 if any(label in source.lower() for label in ("tool", "agent", "reasoning")) else 1
        ranked.extend((rng.expovariate(weight), entry) for entry in entries)
    ranked.sort(key=lambda pair: pair[0])
    prompts = [entry for _, entry in ranked[:max_prompts]]
    assert all(
        message["role"] in ("system", "user", "tool")
        for entry in prompts
        for message in entry["messages"]
    ), "foreign assistant response retained"
    manifest = {
        "dataset": "lightseekorg/kimi-mtp-dataset",
        "license": "Apache-2.0",
        "target_template": target_template,
        "seed": seed,
        "prompts": prompts,
        "source_counts": dict(sorted(Counter(entry["source"] for entry in prompts).items())),
        "foreign_response_tokens_retained": 0,
    }
    manifest["sha256"] = hashlib.sha256(_json(manifest).encode()).hexdigest()
    return manifest


@dataclass(frozen=True)
class HybridDrafterArchConfig:
    num_layers: int = 5
    swa_layers: int = 4
    swa_window: int = 4096
    full_layers: int = 1
    block_size: int = 8
    is_causal: bool = False
    late_skewed_tap_ratios: tuple[float, ...] = (0.20, 0.40, 0.71, 0.84, 0.97)

    def __post_init__(self):
        if not all(_integer(n, 1) for n in (self.num_layers, self.swa_window, self.block_size)):
            raise ValueError("layer count, window and block size must be positive integers")
        if not all(_integer(n) for n in (self.swa_layers, self.full_layers)):
            raise ValueError("attention layer counts must be nonnegative integers")
        if self.num_layers != self.swa_layers + self.full_layers:
            raise ValueError("SWA and full attention layer counts must sum to num_layers")


def compute_tap_layers(num_target_layers, ratios) -> tuple[int, ...]:
    """Map fractional depths to zero-based block IDs, rejecting collisions."""
    if not _integer(num_target_layers, 1):
        raise ValueError("target layer count must be a positive integer")
    ratios = tuple(ratios)
    if any(not 0 <= ratio <= 1 for ratio in ratios):
        raise ValueError("tap ratios must lie in [0, 1]")
    layers = tuple(math.floor(ratio * (num_target_layers - 1) + 0.5) for ratio in ratios)
    if not _ascending(layers):
        raise ValueError("tap ratios must produce ascending unique layers")
    return layers


@dataclass(frozen=True)
class DSparkLossConfig:
    gamma: float = 4.0
    ce_weight: float = 0.1
    l1_weight: float = 0.9
    confidence_weight: float = 1.0
    markov_rank: int = 256
    lr: float = 5e-5
    warmup_ratio: float = 0.04


def decayed_position_weights(num_proposals=7, gamma=4.0) -> list[float]:
    """Return exp(-position / gamma) for zero-based proposal positions."""
    if not _integer(num_proposals, 1) or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("proposal count and gamma must be positive")
    return [math.exp(-position / gamma) for position in range(num_proposals)]
