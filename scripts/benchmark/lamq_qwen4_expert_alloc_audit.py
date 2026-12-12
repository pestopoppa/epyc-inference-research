#!/usr/bin/env python3
"""Offline LAMQ screen: header-only inventory, exact-byte proxy DP and LDS model.

Routing frequency is not quantization sensitivity. No proxy below is a measured
KLD, no modeled cycle count is a hardware measurement, and absent evidence fails
promotion. Run with PYTHONDONTWRITEBYTECODE=1 and the operator's CPU affinity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KERNEL = Path('/mnt/raid0/llm/llama.cpp')
MODEL = Path('/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF')
FIRST = MODEL / 'Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf'
OUTPUT = ROOT / 'data/p2-cpu-probes/LAMQ-QWEN4-EXPERT-ALLOC-AUDIT-1.json'
# ggml-common.h: physical bytes per 256 weights, including block scales.
BLOCK_BYTES = {'IQ2_XXS': 66, 'IQ2_XS': 74, 'IQ2_S': 82,
               'IQ3_XXS': 98, 'Q3_K': 110, 'IQ4_XS': 136,
               'Q4_K': 144, 'Q5_K': 176, 'Q6_K': 210}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_header(path):
    """Seek over tokenizer arrays; never map or read any tensor payload."""
    with Path(path).open('rb') as f:
        def scalar(fmt):
            size = struct.calcsize('<' + fmt)
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError('truncated GGUF header')
            return struct.unpack('<' + fmt, raw)[0]

        def string(keep=True):
            size = scalar('Q')
            if keep:
                return f.read(size).decode('utf-8')
            f.seek(size, 1)

        def value(kind, keep=True):
            if kind == 8:
                return string(keep)
            if kind == 9:
                element, count = scalar('I'), scalar('Q')
                for _ in range(count):
                    value(element, False)
                return None
            fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                   6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[kind]
            return scalar(fmt)

        if f.read(4) != b'GGUF' or scalar('I') != 3:
            raise ValueError('expected GGUF v3')
        n_tensors, n_kv = scalar('Q'), scalar('Q')
        metadata = {}
        for _ in range(n_kv):
            key = string()
            keep = key.startswith(('qwen4exp.', 'general.architecture', 'general.name', 'split.'))
            item = value(scalar('I'), keep)
            if keep:
                metadata[key] = item
        tensors = []
        for _ in range(n_tensors):
            name = string()
            shape = [scalar('Q') for _ in range(scalar('I'))]
            typ, offset = scalar('I'), scalar('Q')
            tensors.append(dict(name=name, shape=shape, type_id=typ, offset=offset))
        end = f.tell()
        f.seek(0)
        header_hash = hashlib.sha256(f.read(end)).hexdigest()
    return dict(path=str(path), header_bytes=end, header_sha256=header_hash,
                metadata=metadata, tensors=tensors)


def octiles(frequencies):
    """Stable hot-to-cold partitions; retain original expert IDs, including zeros."""
    p = np.asarray(frequencies, dtype=float)
    if p.ndim != 1 or len(p) < 8 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('need >=8 finite nonnegative expert frequencies')
    order = np.argsort(-p, kind='stable')
    return [x.tolist() for x in np.array_split(order, 8)]


def numpy_shape(gguf_shape):
    """GGUF ne[0] is contiguous; numpy reverses ALL axes, including experts."""
    return tuple(reversed(gguf_shape))


def expert_types(groups, choices, n_experts):
    result = [None] * n_experts
    for ids, choice in zip(groups, choices, strict=True):
        for expert in ids:
            if not 0 <= expert < n_experts or result[expert] is not None:
                raise ValueError('expert partition overlap/range')
            result[expert] = choice
    if None in result:
        raise ValueError('expert partition incomplete')
    return result


def whole_tensor_type(types):
    if len(set(types)) != 1:
        raise ValueError('stacked ggml_tensor has one type; mixed experts require slabs')
    return types[0]


def exact_allocate(masses, target, costs=BLOCK_BYTES, loss=None):
    """Exact multiple-choice DP, equal-sized groups, equality (not <=) budget.

    Default loss is uncalibrated 2^(-2*physical_bpw). It has no KLD units.
    Caller converts the integer block-byte units to exact tensor bytes.
    """
    loss = loss or {k: 2 ** (-2 * (v / 32)) for k, v in costs.items()}
    states = {0: (0.0, ())}
    for mass in masses:
        next_states = {}
        for used, (score, choices) in states.items():
            for name, cost in costs.items():
                new = used + cost
                if new <= target:
                    candidate = (score + mass * loss[name], choices + (name,))
                    if new not in next_states or candidate < next_states[new]:
                        next_states[new] = candidate
        states = next_states
    if target not in states:
        raise ValueError('no exactly byte-matched allocation')
    return states[target]


def bank_rounds(indices, phase_lanes=32, broadcast=True):
    """FP16 index -> dword=index//2 -> bank=dword%32.

    Two consecutive 32-lane phases model wave64 service. Broadcast merges reads
    of the same dword within a phase; different dwords in a bank serialize.
    This is an explicit service model, not an ISA latency guarantee.
    """
    indices = list(indices)
    if len(indices) != 64 or any(not 0 <= int(i) < 4096 for i in indices):
        raise ValueError('expected wave64 with 12-bit indices')
    rounds = 0
    for start in range(0, 64, phase_lanes):
        banks = [[] for _ in range(32)]
        for index in indices[start:start + phase_lanes]:
            word = int(index) // 2
            banks[word % 32].append(word)
        rounds += max(len(set(x)) if broadcast else len(x) for x in banks)
    return rounds


def exact_expert_allocate(frequencies, baseline):
    """Independent expert choices, exact payload equality; vectorized integer DP.

    Costs share a two-byte gcd. Backpointers preserve every expert ID; output
    contains 256 choices rather than collapsing them to eight representative IDs.
    """
    names = sorted(BLOCK_BYTES)
    costs = [BLOCK_BYTES[n] // 2 for n in names]
    target = len(frequencies) * BLOCK_BYTES[baseline] // 2
    previous = np.full(target + 1, np.inf)
    previous[0] = 0
    parents = np.full((len(frequencies), target + 1), 255, dtype=np.uint8)
    for expert, frequency in enumerate(frequencies):
        current = np.full_like(previous, np.inf)
        for code, (name, cost) in enumerate(zip(names, costs, strict=True)):
            trial = previous[:-cost] + frequency * 2 ** (-2 * BLOCK_BYTES[name] / 32)
            better = trial < current[cost:]
            current[cost:][better] = trial[better]
            parents[expert, cost:][better] = code
        previous = current
    if not np.isfinite(previous[target]):
        raise ValueError('no exactly matched per-expert budget')
    score = float(previous[target])
    choices = []
    for expert in range(len(frequencies) - 1, -1, -1):
        code = int(parents[expert, target])
        choices.append(names[code])
        target -= costs[code]
    assert target == 0
    return score, list(reversed(choices))


def expected_max_bank_load(lanes=32, banks=32):
    """Exact balls-in-bins E[max], using exponential generating functions.

    P(max<=m)=lanes!/banks**lanes * [x**lanes](sum(x**k/k!,k<=m))**banks.
    Ignores broadcasts, giving a small upper bound on distinct-dword service.
    """
    total = 0.0
    for maximum in range(lanes):
        base = np.array([1 / math.factorial(k) for k in range(maximum + 1)])
        polynomial = np.array([1.0])
        for _ in range(banks):
            polynomial = np.convolve(polynomial, base)[:lanes + 1]
        probability = (polynomial[lanes] * math.factorial(lanes) / banks**lanes
                       if len(polynomial) > lanes else 0.0)
        total += 1 - min(1.0, probability)
    return total


def simulate_lds(waves=20000, seed=1212):
    rng = np.random.default_rng(seed)
    counts = np.array([bank_rounds(row) for row in
                       rng.integers(0, 4096, size=(waves, 64), dtype=np.int16)])
    mean = float(counts.mean())
    sem = float(counts.std(ddof=1) / math.sqrt(waves))
    analytical = 2 * expected_max_bank_load()
    scenarios = []
    # Assumptions only: no in-window GPU counters or measured effective bandwidth.
    for ds_cycles in (1, 2, 4):
        for compute_cycles in (4, 16, 64):
            for hidden in (0.0, 0.5, 0.9):
                hbm_cycles = 64 * 0.5 * (104 * 1.7e9) / 1.6e12
                replay = (mean - 2) * ds_cycles * (1 - hidden)
                base = max(hbm_cycles, compute_cycles, 2 * ds_cycles)
                pct = 100 * replay / (base + replay)
                scenarios.append(dict(ds_cycles=ds_cycles, compute_cycles=compute_cycles,
                                      replay_hidden_fraction=hidden, hbm_cycles=hbm_cycles,
                                      extra_replay_cycles=replay, stall_pct=pct,
                                      gate='GO' if pct <= 10 else 'DROP'))
    # Illustrative throughput model over one real-shaped expert matrix. Occupancy
    # and instruction overlap are separate from dependent-lookup hit latency.
    matrix_weights = 2048 * 512
    wave_units = matrix_weights / 64
    cu_cycles_per_second = 104 * 1.7e9
    hbm_us = matrix_weights * 0.5 / 1.6e12 * 1e6
    comparisons = []
    for label, cycles in [('lds_ideal', 2), ('lds_random_ds1', mean),
                          ('lds_random_ds2', 2 * mean), ('lds_random_ds4', 4 * mean),
                          ('cached_global_assumed_40cycle_8waves', 40 / 8),
                          ('arithmetic_assumed_8cycle', 8),
                          ('arithmetic_assumed_12cycle', 12),
                          ('arithmetic_assumed_16cycle', 16)]:
        service_us = wave_units * cycles / cu_cycles_per_second * 1e6
        comparisons.append(dict(path=label, cycles_per_wave=cycles,
                                matrix_service_us=service_us, hbm_us=hbm_us,
                                roofline_us=max(service_us, hbm_us)))
    return dict(seed=seed, waves=waves, lut_bytes=8192, wave_lanes=64, banks=32,
                bank_width_bytes=4, ideal_rounds=2, mean_service_rounds=mean,
                mean_rounds_95pct_ci=[mean - 1.96 * sem, mean + 1.96 * sem],
                analytical_no_broadcast_rounds=analytical,
                conflict_factor_vs_ideal=mean / 2,
                analytical_occupied_banks_per_phase=32 * (1 - (31 / 32)**32),
                simultaneous_wave64_upper_model_rounds=expected_max_bank_load(64),
                scenarios=scenarios,
                expert_matrix_head_to_head=dict(
                    shape=[2048, 512], weights=matrix_weights, assumed_packed_bpw=4,
                    rows=comparisons,
                    note='Idealized full-device throughput only; excludes scales, activations, '
                         'routing, rotations, LUT staging, cache misses and launches. '
                         'Arithmetic and cached-global service rates are assumptions. '
                         'Cannot be cited as measured target latency.'),
                assumptions='Uniform independent 12-bit indices; dword broadcasts; two 32-lane '
                            'phases. DS service cost 1/2/4 cycles and hidden replay are swept. '
                            '104 CUs, 1.7GHz, 1.6TB/s HBM are illustrative ceilings, not timings.',
                comparisons=dict(
                    cached_global='Hypothetical FP16 LUT: 8KiB resident; 64-byte cache lines; '
                                  'expected unique lines/wave=128*(1-(127/128)^64). '
                                  'Hit latency, outstanding waves, and cache residency unmeasured.',
                    cached_global_expected_lines=128 * (1 - (127 / 128)**64),
                    cached_global_service_cycle_sweep=[dict(hit_cycles=h, independent_waves=w,
                                                           amortized_cycles=h / w)
                                                      for h in (20, 40, 80) for w in (4, 8, 16)],
                    arithmetic='Actual exl3.cu decode uses two v_mul_u32_u24 plus shifts/adds '
                               'and FP16 rounding. No LUT/__ldg path exists in that file. '
                               'Packed tile/state/scales are ordinary global pointer loads; '
                               'cache policy is compiler-selected. Different wire format.',
                    arithmetic_assumed_cycles_per_wave=[8, 12, 16],
                    timing_status='Head-to-head analytical sensitivity only; no hardware ranking'))


def routing_search():
    """Inventory all trace-like names, including ignored/hidden files, read-only."""
    command = ['rg', '--files', '--hidden', '--no-ignore', str(ROOT / 'data'),
               '/mnt/raid0/llm/tmp', '-g', '!.git', '-g', '!node_modules',
               '-g', '*rout*', '-g', '*trace*', '-g', '*expert*', '-g', '*.npz', '-g', '*.i16']
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    paths = sorted(set(result.stdout.splitlines()))
    candidates = [p for p in paths if Path(p).name == 'routing_trace.json']
    # Raw standard-format traces take priority over model-named profiler logs.
    models = []
    for name in candidates:
        m = json.loads(Path(name).read_text())
        models.append(dict(path=name, model=m.get('model'), arch=m.get('arch')))
    qlogs = [p for p in paths if ('qwen4' in p.lower() or 'qwen36' in p.lower()
                                 or 'q36' in p.lower()) and
             p.endswith(('.log', '.json', '.csv', '.jsonl'))]
    return dict(roots=[str(ROOT / 'data'), '/mnt/raid0/llm/tmp'],
                inventory_count=len(paths), manifest_candidates=models,
                inventory_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest(),
                unreadable_paths=result.stderr.splitlines(),
                qwen_execution_trace_examples=qlogs[:12],
                qwen4_live_octiles=None, qwen36_live_octiles=None,
                status='No Qwen4 or Qwen3.6 per-expert routing counts located. Execution/kernel '
                       'traces contain shapes/timings, not expert IDs; cannot recover octiles.',
                other_models='Retained Qwen3.8-Flash-Next 512/top10 reports and GLM5.2 '
                             '256-expert counts are NOT Qwen4/Qwen3.6 observations. '
                             'Their raw RT1 path /mnt/raid0/llm/tmp/roi-prep-20261023 is absent.')


def capped_zipf(experts, topk, alpha):
    weights = np.arange(1, experts + 1, dtype=float) ** -alpha
    p = np.zeros(experts)
    active = np.ones(experts, dtype=bool)
    while active.any():
        proposal = weights[active] / weights[active].sum() * (1 - p.sum())
        ids = np.flatnonzero(active)
        hot = proposal > 1 / topk
        if not hot.any():
            p[ids] = proposal
            break
        p[ids[hot]] = 1 / topk
        active[ids[hot]] = False
    return p


def allocation_sweep(tensors, metadata):
    experts = metadata['qwen4exp.expert_count']
    topk = metadata['qwen4exp.expert_used_count']
    if experts % 8:
        raise ValueError('this exact equal-group cost screen requires eight equal octiles')
    shapes = {tuple(t['shape']) for t in tensors}
    if any(len(s) != 3 or s[2] != experts or math.prod(s[:2]) != 1048576 for s in shapes):
        raise ValueError('unexpected Qwen4 expert shape')
    multiplier = math.prod(tensors[0]['shape'][:2]) // 256 * (experts // 8)
    rows = []
    for alpha in (0.0, 0.5, 1.0, 1.5):
        p = capped_zipf(experts, topk, alpha)
        groups = octiles(p)
        masses = [float(p[g].sum()) for g in groups]
        for baseline in ('Q4_K', 'IQ4_XS', 'IQ3_XXS'):
            cost = BLOCK_BYTES[baseline]
            score, choices = exact_allocate(masses, 8 * cost)
            uniform = 2 ** (-2 * cost / 32)
            expert_score, independent_choices = exact_expert_allocate(p, baseline)
            assert sum(BLOCK_BYTES[c] for c in independent_choices) == experts * cost
            payload = 8 * cost * multiplier * len(tensors)
            rows.append(dict(provenance='SYNTHETIC bounded Zipf, not live routing',
                             alpha=alpha, n_experts=experts, top_k=topk,
                             experts_per_octile=experts // 8, octile_shares=masses,
                             baseline=baseline, uniform_expert_payload_bytes=payload,
                             whole_tensor_payload_bytes=payload, per_octile_payload_bytes=payload,
                             exact_byte_difference=0, octile_types=list(choices),
                             whole_tensor_proxy=uniform, per_octile_proxy=score,
                             proxy_relative_gain=1 - score / uniform,
                             independent_expert_proxy=expert_score,
                             independent_expert_relative_gain=1 - expert_score / uniform,
                             independent_expert_payload_bytes=payload,
                             independent_expert_type_counts={c: independent_choices.count(c)
                                                             for c in sorted(set(independent_choices))},
                             independent_expert_map_sha256=hashlib.sha256(
                                 json.dumps(independent_choices).encode()).hexdigest(),
                             measured_kld_delta=None))
    # Q4_K_M is a recipe, not a ggml_type; full experts remain one type per tensor.
    recipe = {}
    for t in tensors:
        layer = int(t['name'].split('.')[1])
        more = layer < 5 or layer >= 35 or (layer - 5) % 3 == 2
        recipe[t['name']] = 'Q6_K' if 'ffn_down' in t['name'] and more else 'Q4_K'
    recipe_bytes = sum(math.prod(t['shape']) // 256 * BLOCK_BYTES[recipe[t['name']]]
                       for t in tensors)
    recipe_comparisons = []
    for alpha in (0.0, 0.5, 1.0, 1.5):
        q4 = next(r for r in rows if r['alpha'] == alpha and r['baseline'] == 'Q4_K')
        q6_proxy = 2 ** (-2 * BLOCK_BYTES['Q6_K'] / 32)
        high = list(recipe.values()).count('Q6_K')
        count = len(tensors)
        recipe_comparisons.append(dict(
            alpha=alpha, exact_byte_difference=0, baseline_payload_bytes=recipe_bytes,
            whole_tensor_payload_bytes=recipe_bytes, independent_expert_payload_bytes=recipe_bytes,
            baseline_proxy=((count - high) * q4['whole_tensor_proxy'] + high * q6_proxy) / count,
            per_octile_proxy=((count - high) * q4['per_octile_proxy'] + high * q6_proxy) / count,
            independent_expert_proxy=((count - high) * q4['independent_expert_proxy'] + high * q6_proxy) / count,
            measured_kld_delta=None))
    return dict(scope='120 routed tensors only; nonexpert/control tensors fixed and cancel. '
                      'Exact physical block bytes, no full-model serialization claim. '
                      'Existing-type slabs need no trellis LUT; added map/header bytes are '
                      'separately budgeted below, not silently counted as zero.',
                candidate_block_bytes=BLOCK_BYTES,
                q4_k_m_recipe=dict(expert_payload_bytes=recipe_bytes,
                                  type_counts={k: list(recipe.values()).count(k) for k in set(recipe.values())},
                                  source='llama-quant.cpp:456-458,629-637; imatrix assumed for IQ baselines',
                                  measured_kld_delta=None,
                                  exact_payload_comparisons=recipe_comparisons,
                                  note='Uniform Q4_K proxy rows are NOT the Q4_K_M recipe.'),
                optimization_scope='Each tensor keeps its original payload budget; tensor-wise '
                                   'optimum is the uniform type at that exact budget. Expert '
                                   'and octile choices optimize inside that tensor. Cross-layer '
                                   'budget transfers are not optimized; Q4_K_M recipe Q6_K '
                                   'tensors retain Q6_K because it is the highest candidate rate.',
                full_serialized_byte_match=False,
                added_representation_overhead='Payload-matched only. Slab maps/extra GGUF entries '
                                              'must be reserved from a final serialized budget; '
                                              'no implemented exporter exists to certify that match.',
                sensitivity=rows, measured_exact_byte_matched_kld_delta=None,
                reason='No paired held-out per-expert/type losses or same-budget model logits '
                       'exist in inspected inputs. Frequency and 4^-bpw cannot identify KLD. '
                       'KLD delta is unbounded by this proxy; no >=0.005 claim is supportable.')


def extension_scope():
    return dict(
        current_layout='GGUF one ggml_type/tensor; ne=[in,out,E], expert id on ne[2], '
                       'nb[2]=row_bytes*ne[1]; quantizer loops experts with same new_type. '
                       'Different imatrices do not imply different storage types.',
        recommended_representation='Eight same-type 3D slabs per original tensor plus original-ID '
                                   'to (slab,local-ID) map. Retain ggml_tensor ABI; new graph '
                                   'operation/descriptor takes slab tensors and device map. '
                                   'Single heterogeneous ggml_tensor would require variable '
                                   'expert offsets/type descriptors instead of fixed nb[2].',
        changes=[
            dict(files=['ggml/include/ggml.h', 'ggml/src/ggml.c', 'ggml/src/gguf.cpp'],
                 structs=['ggml_tensor.type/ne/nb', 'gguf_tensor_info'], weeks=[1, 2],
                 work='Versioned slab metadata, mixed indexed matmul graph contract, shape/stride validation; '
                      'avoid adding heterogeneous data to existing ggml_type without ABI/version design.'),
            dict(files=['tools/quantize/quantize.cpp', 'src/llama-quant.cpp',
                        'src/llama-model-loader.cpp', 'src/models/qwen4exp.cpp', 'src/llama-graph.cpp'],
                 structs=['tensor_type_option', 'tensor_metadata.target_type', 'llama_layer expert fields'],
                 weeks=[2, 3], work='Exporter/importer, all-axis imatrix, router-ID-preserving slabs, '
                                      'control floors, exact serializer byte accounting and round trip.'),
            dict(files=['ggml/src/ggml-cpu/ops.cpp', 'ggml/src/ggml-cpu/ggml-cpu.c',
                        'ggml/src/ggml-cuda/mmid.cu', 'ggml/src/ggml-cuda/mmvq.cu',
                        'ggml/src/ggml-cuda/mmq.cu', 'ggml/src/ggml-cuda/ggml-cuda.cu',
                        'ggml/src/ggml-cuda/exl3.cu'],
                 structs=['ggml_type_traits_cpu', 'Matrix', 'DeviceRoute'], weeks=[2, 4],
                 work='Dispatch by slab type/offset; remap ids on device; gather/scatter original '
                      'slot order; CPU dot type conversion; HIP capture-safe scratch and per-rate kernels.'),
            dict(files=['tests/test-backend-ops.cpp', 'tests/test-quantize-fns.cpp'],
                 structs=[], weeks=[1, 2], work='All rates, tails, cold experts, decode/prefill, '
                     'fused gate/up eligibility, loader round trip, held-out logits and target perf.')],
        estimated_engineer_weeks=[6, 11], estimate_status='Engineering judgment, no implementation benchmark',
        map_bytes=40 * 3 * 256 * 4,
        map_contract='uint16 slab id + uint16 local id per original expert per tensor; '
                     'sharing maps across gate/up/down reduces this 122880-byte upper budget.',
        slab_header_cost='840 additional tensor directory entries: 7 extra *120. '
                         'Each GGUF 3D entry costs 8+UTF8-name-bytes+4+24+4+8 bytes, '
                         'plus KV group metadata; <=31 bytes alignment padding per slab. '
                         'Exact final bytes require a selected serializer.',
        lut_cost='If periodic trellis is added: 960 FP16 LUTs cost 7864320 bytes '
                 '(16KiB FP32 canonical tables cost twice that), plus scales/codec metadata. '
                 'Eight simultaneous LDS LUTs consume all 64KiB/CU before other staging.')


def run():
    headers = [read_header(p) for p in sorted(MODEL.glob('Qwen4-35B-A3B-Q8_0-0000?-of-00003.gguf'))]
    metadata = headers[0]['metadata']
    tensors = [t for h in headers for t in h['tensors'] if
               any(f'ffn_{part}_exps.weight' in t['name'] for part in ('gate', 'up', 'down'))]
    assert len(tensors) == 120
    sources = [KERNEL / 'ggml/src/ggml-cuda/exl3.cu', KERNEL / 'tools/quantize/quantize.cpp',
               KERNEL / 'src/llama-quant.cpp', KERNEL / 'ggml/src/ggml-common.h',
               KERNEL / 'src/models/qwen4exp.cpp', Path(__file__),
               ROOT / 'tests/test_lamq_qwen4_expert_alloc_audit.py']
    dives = [Path('/mnt/raid0/llm/tmp/dec12_s2/dives') / name for name in
             ('d04-lookatmyquant-nanoquant-gptqmodel.md', 'w2b-lookatmyquant-strix-trellis-trsm.md')]
    routing = routing_search()
    lds = simulate_lds()
    receipt = dict(task='LAMQ-QWEN4-EXPERT-ALLOC-AUDIT-1', mode='offline_header_only_no_inference',
                   sources=[dict(path=str(p), sha256=digest(p)) for p in sources + dives],
                   gguf=dict(shards=[{k: v for k, v in h.items() if k != 'tensors'} for h in headers],
                             expert_tensor_count=len(tensors), expert_inventory=[
                                 dict(module=part, shape=next(t['shape'] for t in tensors
                                      if f'ffn_{part}_exps' in t['name']),
                                      layers=sorted(int(t['name'].split('.')[1]) for t in tensors
                                                    if f'ffn_{part}_exps' in t['name']),
                                      type_id=8, ggml_type='Q8_0') for part in ('gate', 'up', 'down')],
                             inventory_sha256=hashlib.sha256(
                                 json.dumps(tensors, sort_keys=True).encode()).hexdigest(),
                             numpy_shapes=[list(numpy_shape(s)) for s in sorted({tuple(t['shape']) for t in tensors})],
                             first_shard_metadata_only=not headers[0]['tensors']),
                   routing=routing, allocation=allocation_sweep(tensors, metadata),
                   code_anchors=dict(
                       quantize_parser='tools/quantize/quantize.cpp:314-343 parse_tensor_type: '
                                       'name/regex -> one ggml_type, no expert selector',
                       quantize_experts='src/llama-quant.cpp:1233,1320-1345: ne[2] loop uses '
                                        'one new_type and one gguf_set_tensor_type',
                       tensor_layout='ggml/include/ggml.h:711-719 ggml_tensor.type/ne/nb',
                       model_shape='src/models/qwen4exp.cpp:297-299',
                       exl3='ggml/src/ggml-cuda/exl3.cu:27-69 state_at_n/decode/packed_value; '
                            'ordinary global packed loads and procedural decode; no explicit LUT',
                       impact='gitnexus status: unindexed; impact octile_partition --direction '
                              'upstream failed storage version 41 vs 40. New isolated files; '
                              'no runtime callers or production edits; risk low by direct inspection.'),
                   extension=extension_scope(), lds=lds,
                   gates=dict(kld=dict(threshold=0.005, observed_delta=None, verdict='DROP',
                                       reason='Required live routing and paired exact-budget held-out KLD absent'),
                              lds=dict(threshold_stall_pct=10, measured_stall_pct=None,
                                       modeled_stall_pct_range=[min(s['stall_pct'] for s in lds['scenarios']),
                                                                max(s['stall_pct'] for s in lds['scenarios'])],
                                       verdict='DROP', reason='Unhidden replay scenarios exceed 10%; '
                                            'no hardware evidence certifies <=10% under real occupancy')),
                   verdict='DROP', verdict_scope='Do not promote: both gates require evidence. '
                      'This does not assert measured KLD<0.005 or measured LDS stall>10%.',
                   validation={}, limitations=['No model payload read, GPU execution or quantization.',
                     'Live Qwen4 and Qwen3.6 frequency skew cannot be quantified from located artifacts.',
                     'Sensitivity sweep is synthetic; exact payload equality excludes unimplemented map/headers.',
                     'Measured byte-matched KLD remains null, never replaced by distortion proxy.'])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--verify', action='store_true', help='Run pinned pytest and ruff; record results')
    args = parser.parse_args()
    receipt = run()
    failed = False
    if args.verify:
        prefix = ['nice', '-n', '19', 'taskset', '-c', '86-88', sys.executable, '-m']
        test = 'tests/test_lamq_qwen4_expert_alloc_audit.py'
        script = 'scripts/benchmark/lamq_qwen4_expert_alloc_audit.py'
        for label, command in (
                ('pytest', prefix + ['pytest', '-p', 'no:cacheprovider', '-o', 'addopts=',
                                    '--tb=short', test]),
                ('ruff', prefix + ['ruff', 'check', '--no-cache', script, test])):
            check = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            receipt['validation'][label] = dict(command=command, exit_code=check.returncode,
                                                stdout=check.stdout, stderr=check.stderr)
            failed |= check.returncode != 0
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(verdict=receipt['verdict'], tensors=receipt['gguf']['expert_tensor_count'],
                          conflict_factor=receipt['lds']['conflict_factor_vs_ideal'], output=str(args.output))))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
