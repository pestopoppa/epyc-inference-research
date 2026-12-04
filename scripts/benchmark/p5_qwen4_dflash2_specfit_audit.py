#!/usr/bin/env python3
"""Offline architecture audit and illustrative renewal-reward controller simulation."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'data/c26-campaign-20261204/INF50-QWEN4-DFLASH2-AND-SPECFIT-CONTROLLER-1.json'
MAX_DEPTH = 7  # eight positions include the anchor


def decision(p3_al):
    """AL is a screening threshold, not a throughput or deployment decision."""
    if p3_al is None:
        return 'DEFER: P3 built-in MTP AL missing'
    if not math.isfinite(p3_al) or p3_al < 1:
        raise ValueError('P3 AL must be finite and at least 1 output token per verification')
    return 'GO: investigate port' if p3_al < 4.354 else 'NO-GO: AL screen'


def layout_audit():
    return {
        'model': 'RadixArk/Qwen4-35B-A3B-Dflash2',
        'config': {'parameters': 395158784, 'layers': 5, 'hidden_size': 2048,
                   'block_size': 8, 'proposal_count': 7, 'target_layers': [19, 23, 27, 31, 35],
                   'conv_taps': 2, 'conv_group_size': 16, 'selector_rank': 256,
                   'selector_top_k': 16, 'vocab_size': 248320},
        'layout_diff': [
            {'component': 'architecture and format', 'checkpoint': 'DFlash2 BF16 safetensors',
             'loader': 'GGUF DFlash path, DFlash2 selected by positive selector_top_k',
             'compatibility': 'conversion and tensor mapping unverified'},
            {'component': 'target features', 'checkpoint': 'five target layer taps',
             'loader': 'concatenates target taps; validates declared target hidden width',
             'compatibility': 'structurally plausible; metadata and taps require verification'},
            {'component': 'convolution and selector', 'checkpoint': 'grouped dynamic conv, rank 256 top-k 16 selector',
             'loader': 'DFlash2 selector metadata and implementation',
             'compatibility': 'tensor names, shapes, operations and numerical parity unverified'},
            {'component': 'output head width', 'checkpoint': 'target lm_head directly consumes draft hidden width 2048',
             'loader': 'target-width check defaults to draft width unless metadata overrides it',
             'compatibility': 'zero-adapter width folding blocked; head input must match draft width'},
        ],
        'overall_compatibility': 'UNVERIFIED; not load-ready without conversion and parity checks',
        'published_al': {'value': 4.354, 'hardware': 'GB300', 'target_quantization': 'NVFP4',
                         'temperature': 1.0, 'concurrency': 64, 'meaning': 'output tokens / verification'},
        'mtp_structural_ceiling': 4.0,
        'decision_rule': 'P3 missing: DEFER; P3 AL < 4.354: GO investigate port; otherwise NO-GO AL screen. AL alone does not establish speedup.',
        'sources': ['https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2',
                    'https://github.com/sgl-project/SpecForge/blob/2dadea10e317842af21c79e2097dc05abe1e2b5a/specforge/modeling/draft/dflash2.py',
                    '/mnt/raid0/llm/llama.cpp/common/speculative.cpp:1360'],
        'source_path_note': 'Requested /mnt/raid0/llm/epyc-llama path absent; inspected production llama.cpp source read-only.',
    }


def make_trace(split):
    """Counterfactual accepted-prefix and costs, generated without random state.

    Confidence and KLD are pre-existing, lagged signals; no actual device synchronization
    or real model inference is represented. Calibration and evaluation indices are disjoint.
    """
    indices = range(0, 120) if split == 'calibration' else range(120, 240)
    rows = []
    for i in indices:
        batch = (1, 4, 16)[i % 3]
        confidence = (0.50, 0.65, 0.80, 0.94)[(i // 3) % 4]
        kld = (0.02, 0.08, 0.24)[(i // 12) % 3]
        # Deterministic heterogeneous counterfactual, with imperfect observed signals.
        prefix = max(0, min(7, round((confidence - .42) * 13 - kld * 5 + ((i * 7) % 5 - 2) * .6)))
        costs = [1.0 + (0.12 + batch * .014) * k + .018 * k * k for k in range(8)]
        rows.append({'batch': batch, 'confidence': confidence, 'kld': kld,
                     'accepted_prefix': prefix, 'costs': costs})
    return rows


def reward(row, depth):
    return 1 + min(depth, row['accepted_prefix'])


def rate(rows, depths):
    return sum(reward(r, k) for r, k in zip(rows, depths, strict=True)) / sum(
        r['costs'][k] for r, k in zip(rows, depths, strict=True))


def static_depth(rows):
    return max(range(8), key=lambda k: rate(rows, [k] * len(rows)))


def adaptive_depth(row):
    # SpecFit-style expected accepted prefix over measured cost curve. Confidence and
    # KLD proxy conditional acceptance; KLD stability reduces optimistic continuation.
    p = max(.05, min(.98, row['confidence'] * (1 - row['kld'])))
    return max(range(8), key=lambda k: sum(p ** j for j in range(k + 1)) / row['costs'][k])


def evaluate(rows, depths):
    observed = rate(rows, depths)
    # Clairvoyant per-cycle oracle is an upper bound on the aggregate ratio; choose
    # the aggregate optimal ratio with fractional programming, not per-row ratios.
    ratio = 0.0
    for _ in range(100):
        choices = [max(range(8), key=lambda k: reward(r, k) - ratio * r['costs'][k]) for r in rows]
        next_ratio = rate(rows, choices)
        if abs(next_ratio - ratio) < 1e-12:
            break
        ratio = next_ratio
    return {'renewal_rate': round(observed, 12), 'oracle_rate': round(ratio, 12),
            'regret': round(ratio - observed, 12), 'relative_regret': round((ratio - observed) / ratio, 12),
            'depths': {str(k): depths.count(k) for k in range(8)}}


def report(p3_al=None):
    calibration, heldout = make_trace('calibration'), make_trace('heldout')
    depth = static_depth(calibration)
    return {'schema_version': 1, 'audit': layout_audit(),
            'decision': {'p3_builtin_mtp_al': p3_al, 'result': decision(p3_al)},
            'simulation': {'trace_kind': 'deterministic synthetic counterfactuals; not measured throughput',
                'calibration_rows': len(calibration), 'heldout_rows': len(heldout),
                'cost_units': 'synthetic time per verification cycle',
                'reward': '1 + min(depth, accepted prefix); rate = total reward / total cost',
                'signals': 'lagged confidence, lagged KLD stability, batch-specific cost curve',
                'extra_per_step_syncs': 0,
                'methods': 'SpecFit-inspired static baseline; CurveK-inspired cost curves; Nightjar/AdaEDL/DSDE-inspired stability and early exit; BASS/Synergy-inspired batch input. Proxies, not paper implementations.',
                'erratum': 'DSDE Table 4 CNNDM 234% is AdaEDL; WVIR is 180%.',
                'static_calibrated_depth': depth,
                'static_specfit': evaluate(heldout, [depth] * len(heldout)),
                'adaptive': evaluate(heldout, [adaptive_depth(r) for r in heldout])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p3-al', type=float, default=None)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = report(args.p3_al)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
