# %% [markdown]
# # COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1
# Fixed backbone first. Shared cumulative ceiling: 15 G4-h including smoke and retries.

# %%
import argparse
import json
import math
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path('/content/work/colab_prep')
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / 'manifests' / 'colab_dspruce_correction_head.manifest.json'
DEFAULT_TRAINER = 'dspruce_colab_trainer:make_dspruce_trainer'
BUDGET_MIN_G4H, BUDGET_CEILING_G4H = 0., 15.
INF89_RANGE = (14., 34.)
FORBIDDEN_ADDITIONS = ('ilogs', 'spillkv')
SHORTLIST_M, STATE_R = 128, 256


def validate_budget(g4h, additions=()):
    if not math.isfinite(g4h) or not 0 < g4h <= BUDGET_CEILING_G4H:
        raise cc.GateError('session ceiling must be positive and <=15 G4-h')
    if any(f in str(a).lower() for a in additions for f in FORBIDDEN_ADDITIONS):
        raise cc.GateError('ilogs/SpillKV additions rejected')


def check_manifest_budget(m):
    b = m['budget']
    validate_budget(b['ceiling_g4_h'], m.get('additions', ()))
    if tuple(b['inf89_committed_ceiling_g4_h']) != INF89_RANGE:
        raise cc.GateError('INF-89 committed ceiling must stay [14,34]')
    if b['ilogs_g4_h'] != 0 or b['spillkv_g4_h'] != 0:
        raise cc.GateError('ilogs/SpillKV must book 0 G4-h')


def _lse(xs):
    mx = max(xs)
    return mx + math.log(sum(math.exp(x - mx) for x in xs))


def update_state(state, tok_vec, gate):
    return [gate * s + (1 - gate) * e for s, e in zip(state, tok_vec)]


def corrected_shortlist(base, table, state):
    return [b + sum(t * s for t, s in zip(row, state)) for b, row in zip(base, table)]


def tail_normalize(corrected, tail_lse, tail_max):
    log_z = _lse([_lse(corrected), tail_lse])
    sl_max = max(corrected)
    return {'log_z': log_z, 'tail_mass': math.exp(tail_lse - log_z),
            'argmax_in_shortlist': sl_max >= tail_max, 'max_logit': max(sl_max, tail_max)}


def stage_plan(stage, fixed_backbone_lift):
    if stage == 'fixed_backbone':
        return 'run'
    if stage == 'joint_fit':
        if fixed_backbone_lift is None or not math.isfinite(fixed_backbone_lift) or fixed_backbone_lift <= 0:
            raise cc.GateError('joint-fit arm gated on positive fixed-backbone lift')
        return 'run'
    raise cc.GateError(f'unknown stage {stage}')


LEDGER_FIELDS = ('step', 'epoch', 'best_val_kl', 'gpu_hours', 'stage', 'fixed_backbone_lift')


def ledger_ok(ledger):
    return (set(LEDGER_FIELDS) <= set(ledger) and math.isfinite(ledger['gpu_hours'])
            and 0 <= ledger['gpu_hours'] <= 15 and ledger['stage'] in ('fixed_backbone', 'joint_fit'))


def go_drop(r, inc, aa_noise=None):
    """Absent evidence is NO_GO; measured failures are DROP. No implied A/A band."""
    parity = ('export_load_parity', 'row_parity', 'zero_correction_recovery')
    metrics = ('mean_accept_len', 'accept_rate', 'tok_s')
    required = (*parity, *metrics, 'kld_mean', 'aa_kld_band', 'abba_cycles', 'devices', 'greedy_diffs', 'device_receipts',
                'gguf_sha256', 'baseline_sha256', 'workload_sha256')
    if aa_noise is None or any(k not in r for k in required) or any(k not in inc for k in (*metrics, 'gguf_sha256', 'workload_sha256')):
        return 'NO_GO'
    try:
        for k in ('gguf_sha256', 'baseline_sha256', 'workload_sha256'):
            if not isinstance(r[k], str) or not re.fullmatch('[0-9a-f]{64}', r[k]):
                return 'NO_GO'
        if r['baseline_sha256'] != inc['gguf_sha256'] or r['workload_sha256'] != inc['workload_sha256']:
            return 'NO_GO'
        numeric = [aa_noise, r['kld_mean'], r['aa_kld_band'], *[r[k] for k in metrics],
                   *[inc[k] for k in metrics]]
        if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in numeric):
            return 'NO_GO'
        if (inc['tok_s'] <= 0 or r['tok_s'] <= 0 or not 0 <= r['accept_rate'] <= 1
                or not 0 <= inc['accept_rate'] <= 1 or type(r['abba_cycles']) is not int
                or type(r['greedy_diffs']) is not int or r['greedy_diffs'] < 0
                or not {'MI210', 'ZEN5'} <= set(r['devices'])):
            return 'NO_GO'
        if any(type(r[k]) is not bool for k in parity):
            return 'NO_GO'
        for device in ('MI210', 'ZEN5'):
            evidence = r['device_receipts'].get(device, {})
            if any(evidence.get(k) != r[k] for k in ('gguf_sha256', 'baseline_sha256', 'workload_sha256')):
                return 'NO_GO'
            fields = ('kld_mean', 'aa_kld_band', 'abba_cycles', 'greedy_diffs', *parity)
            if any(k not in evidence for k in fields):
                return 'NO_GO'
            if (any(isinstance(evidence[k], bool) or not math.isfinite(evidence[k]) or evidence[k] < 0
                    for k in ('kld_mean', 'aa_kld_band'))
                    or type(evidence['abba_cycles']) is not int or type(evidence['greedy_diffs']) is not int
                    or evidence['greedy_diffs'] < 0 or any(type(evidence[k]) is not bool for k in parity)):
                return 'NO_GO'
            if (evidence['kld_mean'] > min(.005, evidence['aa_kld_band']) or evidence['abba_cycles'] < 3
                    or evidence['greedy_diffs'] != 0 or not all(evidence[k] for k in parity)):
                return 'DROP'

        if (not all(r[k] for k in parity) or r['kld_mean'] > min(.005, r['aa_kld_band'])
                or r['abba_cycles'] < 3 or r['greedy_diffs'] != 0):
            return 'DROP'
        if r['mean_accept_len'] <= inc['mean_accept_len'] or r['accept_rate'] < inc['accept_rate']:
            return 'DROP'
        gain = r['tok_s'] / inc['tok_s'] - 1
        return 'GO' if gain >= .05 and gain > aa_noise else 'DROP'
    except (TypeError, ValueError, AttributeError):
        return 'NO_GO'


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('fixed_backbone', 'joint_fit'), default='fixed_backbone')
    ap.add_argument('--fixed-backbone-lift', type=float)
    ap.add_argument('--trainer', default=DEFAULT_TRAINER)
    ap.add_argument('--drive-root', help='shared persistent pilot root; otherwise mounted Drive or /content/work')
    ap.add_argument('--data-manifest')
    ap.add_argument('--prompts', help='JSON containing explicit disjoint train/heldout prompts')
    ap.add_argument('--target-revision')
    ap.add_argument('--drafter-revision')
    ap.add_argument('--max-new-tokens', type=int, default=32)
    ap.add_argument('--resume-smoke', action='store_true')
    ap.add_argument('--heartbeat', type=int, default=5)
    ap.add_argument('--local-receipt', help='JSON {candidate, incumbent, aa_noise}')
    ap.add_argument('--total-steps', type=int, default=20)
    ap.add_argument('--g4h', type=float, default=1.5)
    ap.add_argument('--add', action='append', default=[])
    ap.add_argument('--target-id')
    ap.add_argument('--allow-legacy-27b', action='store_true')
    return ap.parse_args(argv)


def preflight(args):
    m = json.loads(MANIFEST.read_text())
    validate_budget(args.g4h, args.add)
    check_manifest_budget(m)
    cc.check_target([args.target_id or m['target']['model_id'], m['drafters']['dflash2']['model_id']],
                    args.allow_legacy_27b)
    stage_plan(args.stage, args.fixed_backbone_lift)
    return m


def main(argv=None):
    args = parse_args(argv)
    m = preflight(args)
    gpu = cc.require_colab()
    import dspruce_colab_trainer as trainer
    if args.stage != 'fixed_backbone':
        raise cc.GateError('joint fit is unavailable in Phase 0')
    if not (args.data_manifest or args.prompts):
        raise cc.GateError('--data-manifest or --prompts required')
    if args.total_steps <= 0 or args.heartbeat <= 0 or not 1 <= args.max_new_tokens <= 256:
        raise cc.GateError('positive steps/heartbeat; max-new-tokens in [1,256] required')
    root = Path(args.drive_root) if args.drive_root else trainer.default_root()
    print(json.dumps({'gpu': gpu, 'root': str(root), 'persistent_drive': str(root).startswith('/content/drive/'),
                      'storage_note': '/content/work is ephemeral; copy artifacts before reclamation'}), flush=True)
    budget = trainer.PilotBudget(root / 'pilot-budget.json', args.g4h)
    previous_handler = signal.getsignal(signal.SIGALRM)

    def deadline(signum, frame):
        raise TimeoutError('G4 allocation deadline reached')

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.001, budget.remaining_s() - 30))
    try:
        data = args.data_manifest
        if not data:
            data = trainer.capture_dataset(args.prompts, root / 'capture',
                target_id=args.target_id or m['target']['model_id'], target_revision=args.target_revision,
                drafter_id=m['drafters']['dflash2']['model_id'], drafter_revision=args.drafter_revision,
                budget=budget, max_new_tokens=args.max_new_tokens)
        budget.check()
        if args.resume_smoke:
            print(json.dumps(trainer.resume_smoke(data, root, timeout_s=budget.remaining_s() - 60)), flush=True)
        adapter = cc.load_adapter(args.trainer, data_manifest=data, manifest=m, stage=args.stage)
        gguf = trainer.run_training(adapter, root / args.stage, args.total_steps, budget, args.heartbeat)
        budget.check()
        print(cc.export_contract(Path(gguf), m), flush=True)
        receipt = json.loads(Path(args.local_receipt).read_text()) if args.local_receipt else {}
        candidate = receipt.get('candidate', {})
        verdict = go_drop(candidate, receipt.get('incumbent', {}), receipt.get('aa_noise'))
        if candidate.get('gguf_sha256') != trainer.digest(gguf):
            verdict = 'NO_GO'
        print(json.dumps({'verdict': verdict}), flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        budget.close()
    return 0


# Foreground Colab cell: main(['--prompts', '/content/work/prompts.json',
# '--target-revision', '<40-char-commit>', '--drafter-revision', '<40-char-commit>', '--resume-smoke'])
if __name__ == '__main__' and 'ipykernel' not in sys.modules:
    sys.exit(main())
