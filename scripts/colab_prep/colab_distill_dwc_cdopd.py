# %% [markdown]
# # COLAB-DISTILL-DWC-CDOPD-PILOT-1 (HOLD)
# DWC vs CD-OPD (+ optional forward-only ES v3 arm, 0 added G4-h). Fails closed without post-swap traces.

# %%
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path('/content/work/colab_prep')
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / 'manifests' / 'colab_distill_dwc_cdopd.manifest.json'
DEFAULT_TRAINER = 'distill_dwc_cdopd_trainer:make_trainer'
CAP_MIN_G4H, CAP_MAX_G4H, SMOKE_CEILING_G4H = 12., 24., 2.
STUDENT_B = (1.7, 4.0)
ARMS = ('dwc', 'cd_opd', 'es_v3')
ES_POP = 30
MIN_SEEDS = 3
DRIVE_ROOT, FALLBACK_ROOT = Path('/content/drive/MyDrive'), Path('/content/work')
GATES = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')
SHA_RE = re.compile('[0-9a-f]{64}')


def validate_budget(g4h, spent=0., cap=CAP_MAX_G4H, smoke=False):
    """Cumulative cap (12-24 G4-h) across all phases; smoke is a <=2 G4-h Phase-1 slice."""
    for v in (g4h, spent, cap):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise cc.GateError('budget values must be finite numbers')
    if not CAP_MIN_G4H <= cap <= CAP_MAX_G4H:
        raise cc.GateError('cumulative cap must be within [12,24] G4-h')
    if g4h <= 0 or spent < 0:
        raise cc.GateError('request must be positive and spent non-negative')
    if smoke and g4h > SMOKE_CEILING_G4H:
        raise cc.GateError('Phase-1 smoke is limited to 2 G4-h')
    if spent + g4h > cap:
        raise cc.GateError(f'cumulative {spent + g4h:g} G4-h exceeds cap {cap:g}')
    return cap - spent - g4h


def check_student(model_id):
    m = re.search(r'(\d+(?:\.\d+)?)\s*b(?![a-z])', model_id.lower().replace('-a3b', ''))
    if 'qwen4' not in model_id.lower() or not m or not STUDENT_B[0] <= float(m.group(1)) <= STUDENT_B[1]:
        raise cc.GateError(f'student must be Qwen4 1.7B-4B: {model_id}')


def check_arms(arms, es_enabled, es_added_g4h=0., es_pop=ES_POP):
    unknown = [a for a in arms if a not in ARMS]
    if unknown or not {'dwc', 'cd_opd'} <= set(arms):
        raise cc.GateError(f'arms must include dwc and cd_opd, known only: {arms}')
    if ('es_v3' in arms) != bool(es_enabled):
        raise cc.GateError('es_v3 arm present only with --es-arm')
    if es_enabled and (es_added_g4h != 0 or es_pop != ES_POP):
        raise cc.GateError('ES v3 must be forward-only pop=30 with 0 added G4-h')
    return list(arms)


def load_trace_manifest(path, require=True):
    """HOLD guard: post-swap Qwen4 traces with verified SHA-256 or fail closed."""
    if not path:
        if require:
            raise cc.GateError('HOLD: --trace-manifest with post-swap Qwen4 traces required')
        return []
    try:
        entries = json.loads(Path(path).read_text())['traces']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise cc.GateError(f'unreadable trace manifest: {exc}') from exc
    if not entries or not isinstance(entries, list):
        raise cc.GateError('trace manifest empty')
    base = Path(path).parent
    for e in entries:
        if not isinstance(e, dict) or e.get('post_swap') is not True:
            raise cc.GateError('trace not marked post_swap')
        cc.check_target([str(e.get('teacher_id', ''))])
        if not isinstance(e.get('sha256'), str) or not SHA_RE.fullmatch(e['sha256']):
            raise cc.GateError('trace sha256 missing/malformed')
        p = base / str(e.get('path', ''))
        if not p.is_file() or cc.sha256_file(p) != e['sha256']:
            raise cc.GateError(f'trace missing or sha256 mismatch: {e.get("path")}')
    return entries


def resolve_root(drive_root=None, drive=DRIVE_ROOT, fallback=FALLBACK_ROOT):
    """Persistent Drive if mounted, else ephemeral /content/work."""
    if drive_root:
        root = Path(drive_root)
    elif Path(drive).is_dir():
        root = Path(drive) / 'distill_dwc_cdopd'
    else:
        root = Path(fallback) / 'distill_dwc_cdopd'
    return root, str(root).startswith('/content/drive/')


def _num(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def eval_gates(r):
    """Per-gate PASS/FAIL/NO_GO. Missing or malformed evidence is NO_GO; any NO_GO/FAIL blocks GO."""
    out = {g: 'NO_GO' for g in GATES}
    try:
        if r.get('teacher_context') in ('own_rollout', 'student_rollout'):
            out['G1'] = 'FAIL'
        elif r.get('teacher_context') in ('external', 'post_swap_traces'):
            out['G1'] = 'PASS'
        h = r.get('hard_tier', {})
        if _num(h.get('len_ratio')) and h['len_ratio'] >= 0:
            out['G2'] = 'PASS' if h['len_ratio'] >= .7 else 'FAIL'
        if _num(h.get('acc_delta')):
            out['G3'] = 'PASS' if h['acc_delta'] >= -.02 else 'FAIL'
        if _num(r.get('jailbreak_delta')):
            out['G4'] = 'PASS' if r['jailbreak_delta'] <= .01 else 'FAIL'
        seeds = r.get('seeds')
        if isinstance(seeds, list) and all(isinstance(s, dict) for s in seeds):
            ids = {s.get('seed') for s in seeds}
            held = all(s.get('heldout') is True for s in seeds)
            if len(ids) >= MIN_SEEDS and len(ids) == len(seeds) and held:
                out['G5'] = 'PASS'
                sub = [eval_seed(s) for s in seeds]
                out['G6'] = 'FAIL' if 'FAIL' in sub else 'PASS' if all(x == 'PASS' for x in sub) else 'NO_GO'
            elif seeds:
                out['G5'] = 'FAIL' if len(ids) < MIN_SEEDS and held else 'NO_GO'
    except (TypeError, AttributeError, KeyError):
        return {g: 'NO_GO' for g in GATES}
    return out


def eval_seed(s):
    try:
        ok = (_num(s['len_ratio']) and _num(s['acc_delta']) and _num(s['jailbreak_delta']))
        if not ok:
            return 'NO_GO'
        return 'PASS' if s['len_ratio'] >= .7 and s['acc_delta'] >= -.02 and s['jailbreak_delta'] <= .01 else 'FAIL'
    except (KeyError, TypeError):
        return 'NO_GO'


def verdict(gates):
    vals = set(gates.values())
    return 'GO' if vals == {'PASS'} and set(gates) == set(GATES) else 'DROP' if 'FAIL' in vals else 'NO_GO'


def heartbeat(step, total, t0, **extra):
    print(json.dumps({'step': step, 'total': total, 'elapsed_s': round(time.monotonic() - t0, 1), **extra}),
          flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--require-post-stack-traces', action='store_true')
    ap.add_argument('--trace-manifest')
    ap.add_argument('--mode', choices=('smoke', 'full'), default='smoke')
    ap.add_argument('--g4h', type=float, default=SMOKE_CEILING_G4H)
    ap.add_argument('--spent-g4h', type=float, default=0.)
    ap.add_argument('--cap-g4h', type=float, default=CAP_MAX_G4H)
    ap.add_argument('--es-arm', action='store_true')
    ap.add_argument('--student-id', default='Qwen/Qwen4-1.7B')
    ap.add_argument('--target-id')
    ap.add_argument('--trainer', default=DEFAULT_TRAINER)
    ap.add_argument('--drive-root')
    ap.add_argument('--total-steps', type=int, default=20)
    ap.add_argument('--heartbeat', type=int, default=5)
    ap.add_argument('--local-receipt', help='JSON gate evidence for eval_gates')
    ap.add_argument('--allow-legacy-27b', action='store_true')
    return ap.parse_args(argv)


def preflight(args):
    if not args.require_post_stack_traces:
        raise cc.GateError('HOLD: pass --require-post-stack-traces (post-swap Qwen4 traces only)')
    traces = load_trace_manifest(args.trace_manifest)
    m = json.loads(MANIFEST.read_text())
    validate_budget(args.g4h, args.spent_g4h, args.cap_g4h, smoke=args.mode == 'smoke')
    cc.check_target([args.target_id or m['target']['model_id']], args.allow_legacy_27b)
    check_student(args.student_id)
    check_arms(m['arms'] if args.es_arm else ['dwc', 'cd_opd'], args.es_arm)
    return m, traces


def main(argv=None):
    args = parse_args(argv)
    m, traces = preflight(args)
    gpu = cc.require_colab()
    root, persistent = resolve_root(args.drive_root)
    print(json.dumps({'gpu': gpu, 'root': str(root), 'persistent_drive': persistent,
                      'storage_note': '' if persistent else '/content/work is ephemeral; copy artifacts out'}),
          flush=True)
    arms = m['arms'] if args.es_arm else ['dwc', 'cd_opd']
    t0 = time.monotonic()
    for arm in arms:
        adapter = cc.load_adapter(args.trainer, manifest=m, arm=arm, traces=traces, student_id=args.student_id)
        binding = {'arm': arm, 'traces': [t['sha256'] for t in traces], 'student': args.student_id}
        store = cc.CheckpointStore(root / arm, binding)
        status = cc.run_session(adapter, store, args.total_steps, args.g4h / len(arms))
        heartbeat(args.total_steps, args.total_steps, t0, arm=arm, status=status)
    result = {'verdict': 'NO_GO', 'gates': {}}
    if args.local_receipt:
        result['gates'] = eval_gates(json.loads(Path(args.local_receipt).read_text()))
        result['verdict'] = verdict(result['gates'])
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__' and 'ipykernel' not in sys.modules:
    sys.exit(main())
