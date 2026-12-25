"""CPU-only contracts for the gfx90a routed MMVQ experiment. Never loads HIP."""
import ast
import json
from pathlib import Path
import random
import re

import pytest

CUDA = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "mmid_adaptive_src"
HEADER = (CUDA / "mmid-adaptive.cuh").read_text()
MMVQ = (CUDA / "mmvq.cu").read_text()


def constant(name):
    return int(re.search(rf"constexpr int {name} = (\d+);", HEADER)[1])


WAVE = constant("wave")
THRESHOLD = constant("threshold")
MAX_EXPERTS = constant("max_experts")
TILE = constant("tile")
STAGES = constant("stages")
Q8_BYTES = 36
LDS_BYTES = STAGES * TILE * Q8_BYTES


def count_experts(storage, slots, tokens, stride, experts):
    """Model the single-wave bitmap, including unsigned bounds and shuffle reduction."""
    assert 0 < experts <= MAX_EXPERTS
    bitmap = [0] * (MAX_EXPERTS // 32)
    for lane in range(WAVE):
        for i in range(lane, slots * tokens, WAVE):
            token, slot = divmod(i, slots)
            expert = storage[token * stride + slot] & 0xFFFFFFFF
            if expert < experts:
                bitmap[expert >> 5] |= 1 << (expert & 31)
    counts = [word.bit_count() for word in bitmap] + [0] * (WAVE - len(bitmap))
    while len(counts) > 1:
        half = len(counts) // 2
        counts = [a + b for a, b in zip(counts[:half], counts[half:])]
    return counts[0]


@pytest.mark.parametrize("experts", [1, 31, 32, 33, 128, 256, 511, 1024])
def test_counter_matches_set_with_padding_and_sentinels(experts):
    rng = random.Random(37 + experts)
    for tokens in (1, 8, 9, 16):
        slots = min(experts, 13)
        for padding in (0, 3):
            values = [rng.randrange(-2, experts + 2) for _ in range(slots * tokens)]
            storage = []
            for start in range(0, len(values), slots):
                storage.extend(values[start:start + slots] + [0] * padding)
            assert count_experts(storage, slots, tokens, slots + padding, experts) == len(
                {i for i in values if 0 <= i < experts}
            )


def test_bitmap_boundaries_and_reset_on_replay():
    assert MAX_EXPERTS == 1024 and MAX_EXPERTS // 32 <= WAVE
    storage = list(range(1024))
    assert count_experts(storage, 64, 16, 64, 1024) == 1024
    storage[:] = [-1, -2147483648, 0, 31, 32, 1023, 1024, 31] * 128
    assert count_experts(storage, 64, 16, 64, 1024) == 4
    storage[:] = [-1] * 1024
    assert count_experts(storage, 64, 16, 64, 1024) == 0


@pytest.mark.parametrize("distinct,few", [(0, True), (8, True), (19, True), (20, False), (128, False)])
def test_regime_boundary_same_shape(distinct, few):
    assert THRESHOLD == 19
    assert "const bool few = *a.distinct <= threshold;" in HEADER
    ids = list(range(distinct)) + [-1] * (128 - distinct)
    n = count_experts(ids, 8, 16, 8, 256)
    assert (n <= THRESHOLD) is few
    assert "project<type, width, rows_per_wave, true>" in HEADER.split("if (few) {")[1].split("} else")[0]
    assert "project<type, width, rows_per_wave, false>" in HEADER


def test_lds_budget_and_graph_lifetime():
    assert WAVE == 64 and STAGES == 2 and TILE == 64
    assert LDS_BYTES == 4608 and max(LDS_BYTES, MAX_EXPERTS // 8) <= 64 * 1024
    assert "lds_bytes = stages * tile * sizeof(block_q8_1)" in HEADER
    assert "sizeof(block_q8_1) == 36" in HEADER
    assert HEADER.count("__shared__") == 2  # one allocation per kernel
    assert "buffers[stages * tile]" in HEADER
    assert "seen[max_experts / 32]" in HEADER
    assert "count_experts<<<1, wave, 0, stream>>>" in HEADER
    assert HEADER.index("count_experts<<<") < HEADER.index("<<<grid, block, 0, stream>>>")
    assert all(word not in HEADER for word in ("Memcpy", "Synchronize", "hipGraph", "cudaMalloc"))
    assert MMVQ.count("cache.arena.alloc(mmid_adaptive::storage(") == 2
    assert "storage_size = mmid_adaptive::storage(src1_q8_1_size)" in MMVQ
    assert 'getenv("GGML_HIP_MMID_ADAPTIVE")' in HEADER
    assert r"v && v[0] == '1' && v[1] == '\0'" in HEADER


@pytest.mark.parametrize("width,rpw,waves", [(64, 2, 2), (64, 2, 4), (64, 2, 8), (32, 2, 4), (64, 8, 8)])
def test_wave_partition_and_partial_ctas(width, rpw, waves):
    groups = WAVE // width
    rows_per_cta = rpw * groups * waves
    for nrows in (1, rows_per_cta - 1, rows_per_cta, 2 * rows_per_cta + 3):
        for workers in (waves, waves // 2):
            rows = [
                base + w * groups + subgroup + r * workers * groups
                for base in range(0, nrows, rows_per_cta)
                for w in range(workers)
                for subgroup in range(groups)
                for r in range(rpw * waves // workers)
            ]
            assert sorted(i for i in rows if i < nrows) == list(range(nrows))


@pytest.mark.parametrize("ratio,step", [(1, 32), (1, 64), (8, 4), (8, 8)])
def test_double_buffer_preserves_each_lanes_k_order(ratio, step):
    chunk = TILE // ratio
    assert chunk % step == 0
    for full in (1, chunk - 1, chunk, chunk + 1, 3 * chunk + 3, 8 * chunk):
        banks = [None] * STAGES
        visits = [[] for _ in range(step)]
        for base in range(-chunk, full, chunk):
            nxt = base + chunk
            if nxt < full:
                bank = (nxt // chunk) & 1
                banks[bank] = list(range(nxt, min(full, nxt + chunk)))
            if base >= 0:
                bank = (base // chunk) & 1
                for lane in range(step):
                    visits[lane].extend(banks[bank][lane::step])
        assert visits == [list(range(lane, full, step)) for lane in range(step)]


@pytest.mark.parametrize("waves", [2, 4, 8])
def test_receipt_schema(waves):
    # Parse the actual concatenated C++ format string without executing the GPU binary.
    call = HEADER.split('GGML_LOG_INFO("MMID_ADAPTIVE ', 1)[1]
    literals, args = call.split("ggml_type_name(type),", 1)
    fmt = "".join(ast.literal_eval(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', '"' + literals))
    assert args.split(");", 1)[0].split() == [
        "threshold,", "wave,", "waves", "/", "2,", "waves,", "stages,", "lds_bytes"
    ]
    receipt = json.loads(fmt % ("q4_K", THRESHOLD, WAVE, waves // 2, waves, STAGES, LDS_BYTES))
    assert receipt == {
        "schema": "mmid_adaptive.v1", "arch": "gfx90a", "type": "q4_K", "threshold": 19,
        "wave_size": 64, "prefetch_waves": waves // 2, "direct_waves": waves,
        "stages": 2, "lds_bytes": 4608,
    }


def test_compiled_gfx90a_resources():
    """Inspect saved llvm-readobj notes from the object, without loading a device."""
    build = CUDA.parents[3] / "s1_builds/mmid_adaptive_hip"
    notes = build / "mmvq.notes"
    if not notes.exists():
        pytest.skip("gfx90a object metadata has not been extracted in this checkout")
    obj = build / "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvq.cu.o"
    assert notes.stat().st_mtime_ns >= obj.stat().st_mtime_ns
    assert obj.stat().st_size > 0
    text = notes.read_text()
    assert re.search(r"amdhsa.target:\s+amdgcn-amd-amdhsa--gfx90a\b", text)
    kernels = []
    for section in text.split("  - .agpr_count:")[1:]:
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", section, re.MULTILINE))
        if "mmid_adaptive" in fields.get("name", ""):
            kernels.append(fields)
    assert sum("count_experts" in k["name"] for k in kernels) == 1
    assert sum("mul_mat_id" in k["name"] for k in kernels) == 24
    for kernel in kernels:
        expected = MAX_EXPERTS // 8 if "count_experts" in kernel["name"] else LDS_BYTES
        assert int(kernel["group_segment_fixed_size"]) == expected <= 64 * 1024
        assert int(kernel["wavefront_size"]) == WAVE
        assert int(kernel["private_segment_fixed_size"]) == 0
