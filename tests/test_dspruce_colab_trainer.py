"""Offline contract tests. No torch installation, models or paid allocation needed."""
import ast
import contextlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PREP = Path(__file__).resolve().parents[1] / 'scripts' / 'colab_prep'
sys.path.insert(0, str(PREP))
import dspruce_colab_trainer as tr  # noqa: E402


def weights(seed=17):
    g = np.random.default_rng(seed)
    return {'input.weight': (g.standard_normal((256, 64)) * .05).astype('f4'),
            'input.bias': np.zeros(256, 'f4'), 'gate': np.zeros(256, 'f4'),
            'output.weight': (g.standard_normal((128, 256)) * .01).astype('f4')}


def record(seed=1):
    g = np.random.default_rng(seed)
    ids, probs = tr.teacher_bins(g.standard_normal((3, 600)))
    return {'features': g.standard_normal((3, 32)).astype('f4'),
            'predecessor': g.standard_normal((3, 32)).astype('f4'),
            'base': g.standard_normal((3, 600)).astype('f4'),
            'teacher_ids': ids, 'teacher_probs': probs,
            'prompt_tokens': np.array([seed, 4], dtype=np.int64)}


def dataset(tmp_path):
    m = {'format': 'dspruce-data-v1', 'binding': {'target_revision': 'a' * 40, 'drafter_revision': 'b' * 40,
        'incumbent_distribution': 'df2-full-unary-plus-topk-serial-candidate-selector-v1'},
         'train': [], 'heldout': []}
    for i, split in enumerate(('train', 'heldout'), 1):
        path = tmp_path / (split + '.npz')
        np.savez(path, **record(i))
        m[split] = [{'path': path.name, 'sha256': tr.digest(path), 'prompt_id': split}]
    path = tmp_path / 'data-manifest.json'
    tr.json_write(path, m)
    return path


def test_stdlib_import_without_optional_dependencies():
    # -S removes site-packages; these modules must still import successfully.
    script = f"import sys; sys.path.insert(0, {str(PREP)!r}); import dspruce_colab_trainer; import colab_dspruce_correction_head"
    subprocess.run([sys.executable, '-S', '-c', script], check=True)
    for name in ('dspruce_colab_trainer.py', 'colab_dspruce_correction_head.py'):
        tree = ast.parse((PREP / name).read_text())
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert all(not any(a.name.split('.')[0] in ('torch', 'numpy', 'transformers', 'gguf', 'safetensors')
                           for a in n.names) for n in imports)


def test_teacher_bins_and_tail_are_exact():
    logits = np.linspace(-800, 800, 1200).reshape(2, 600)
    ids, probs = tr.teacher_bins(logits)
    assert probs.shape == (2, 513)
    np.testing.assert_allclose(probs.sum(-1), 1)
    assert (probs[:, -1] > 0).all()
    assert abs(tr.bins_kl(logits, ids, probs)) < 1e-12
    assert np.isfinite(tr.bin_logprobs(logits, ids)).all()
    with pytest.raises(ValueError):
        tr.teacher_bins(np.zeros((1, 512)))


def test_zero_identity_and_recurrent_history():
    w, row = weights(), record()
    zero = {k: a.copy() for k, a in w.items()}
    zero['output.weight'].fill(0)
    correction = tr.numpy_head(row['features'], row['predecessor'], zero)
    assert np.array_equal(tr.corrected_logits(row['base'], correction), row['base'])
    base = row['base']
    nonzero = tr.corrected_logits(base, np.ones((3, 128)))
    assert np.count_nonzero(nonzero - base) == 3 * 128
    f = row['features'].copy()
    f[0] += 10
    r1 = tr.numpy_head(row['features'], row['predecessor'], w)
    r2 = tr.numpy_head(f, row['predecessor'], w)
    p1 = tr.numpy_head(row['features'], row['predecessor'], w, recurrent=False)
    p2 = tr.numpy_head(f, row['predecessor'], w, recurrent=False)
    assert not np.array_equal(r1[-1], r2[-1])
    assert np.array_equal(p1[-1], p2[-1])


def test_q8_known_block_and_roundtrip():
    x = np.arange(-16, 16, dtype='f4').reshape(1, 32)
    data = tr.quantize_q8_0(x)
    assert len(data) == 34
    assert struct.unpack('<e', data[:2])[0] == np.float16(16 / 127)
    assert data[2] == 129  # -127, signed int8
    out = tr.dequantize_q8_0(data, x.shape)
    assert np.max(np.abs(out - x)) < .07
    assert tr.quantize_q8_0(np.zeros((1, 32))) == bytes(34)
    with pytest.raises(ValueError):
        tr.quantize_q8_0(np.zeros((1, 31)))
    with pytest.raises(ValueError):
        tr.dequantize_q8_0(data[:-1], (1, 32))


def test_full_export_reader_safetensors_sha_parity(tmp_path):
    w = weights()
    path = tr.export_head(tmp_path, w, record(), {'fixture': True})
    meta, decoded = tr.read_gguf(path)
    assert meta['dspruce.shortlist'] == 128 and meta['dspruce.rank'] == 256
    assert meta['dspruce.teacher_bins'] == 513
    assert set(decoded) == set(w)
    receipt = json.loads((tmp_path / 'export-manifest.json').read_text())
    assert receipt['zero_correction_recovery'] and receipt['row_parity'] and receipt['export_load_parity']
    assert receipt['quantization_kld'] < .005
    for name, sha in receipt['sha256'].items():
        assert tr.digest(tmp_path / name) == sha
    safe = (tmp_path / 'dspruce-head.safetensors').read_bytes()
    n = struct.unpack('<Q', safe[:8])[0]
    header = json.loads(safe[8:8 + n])
    for name, spec in header.items():
        a, b = spec['data_offsets']
        arr = np.frombuffer(safe[8 + n + a:8 + n + b], '<f4').reshape(spec['shape'])
        assert np.array_equal(arr, w[name])


@pytest.mark.parametrize('bad', [b'NOPE', b'GGUF' + struct.pack('<IQQ', 2, 0, 0)])
def test_reader_rejects_bad_header(tmp_path, bad):
    p = tmp_path / 'bad.gguf'
    p.write_bytes(bad)
    with pytest.raises(ValueError):
        tr.read_gguf(p)


def test_reader_rejects_truncated_tensor(tmp_path):
    p = tmp_path / 'head.gguf'
    tr.write_gguf(p, weights())
    p.write_bytes(p.read_bytes()[:-100])
    with pytest.raises(ValueError):
        tr.read_gguf(p)


def test_pilot_cumulative_restarts_stages_and_crash(tmp_path):
    clock = [1000.]
    path = tmp_path / 'pilot-budget.json'
    a = tr.PilotBudget(path, 1.5, clock=lambda: clock[0])
    clock[0] += 1800  # includes loading/capture/checkpoint/export; not just train time
    a.close(actual_cu=6.)
    b = tr.PilotBudget(path, 10, clock=lambda: clock[0])  # simulated crash; whole reservation retained
    assert b.remaining_s() == 36000
    c = tr.PilotBudget(path, 4.5, clock=lambda: clock[0])  # other stage uses same pilot ledger
    assert c.remaining_s() == 16200
    with pytest.raises(ValueError, match='pilot-wide'):
        tr.PilotBudget(path, .01, clock=lambda: clock[0])
    ledger = json.loads(path.read_text())
    assert sum(x['charged_h'] for x in ledger['allocations']) == 15
    assert ledger['allocations'][0]['actual_cu'] == 6.


def test_budget_boundary_flush_and_invalid(tmp_path):
    now = [0.]
    b = tr.PilotBudget(tmp_path / 'budget.json', 1.5, clock=lambda: now[0])
    now[0] = 5400 - 59
    with pytest.raises(TimeoutError):
        b.check()
    now[0] = 5401
    with pytest.raises(TimeoutError):
        b.close()
    for h in (0, -1, 15.1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            tr.PilotBudget(tmp_path / 'budget.json', h)


def test_atomic_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / 'LATEST'
    tr.atomic(path, b'previous')
    def fail(*args):
        raise OSError('injected publish failure')
    monkeypatch.setattr(tr.os, 'replace', fail)
    with pytest.raises(OSError):
        tr.atomic(path, b'next')
    assert path.read_bytes() == b'previous'
    assert list(tmp_path.iterdir()) == [path]


def test_dataset_reuse_and_hash_failure(tmp_path):
    path = dataset(tmp_path)
    m, data = tr.read_dataset(path)
    assert set(data) == {'train', 'heldout'}
    assert len(data['train']) == len(data['heldout']) == 1
    shard = tmp_path / m['train'][0]['path']
    shard.write_bytes(shard.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='hash'):
        tr.read_dataset(path)


def test_dataset_overlap_and_revision(tmp_path):
    path = dataset(tmp_path)
    m = json.loads(path.read_text())
    m['heldout'] = m['train']
    tr.json_write(path, m)
    with pytest.raises(ValueError, match='overlap'):
        tr.read_dataset(path)
    for r in (None, 'main', 'abc', 'z' * 40):
        with pytest.raises(ValueError):
            tr.require_revision(r)


@pytest.mark.parametrize('change', ['ids', 'probs', 'features', 'nan'])
def test_record_validation_negative(change):
    row = record()
    if change == 'ids':
        row['teacher_ids'][:, 0] = row['teacher_ids'][:, 1]
    if change == 'probs':
        row['teacher_probs'][:, -1] += .1
    if change == 'features':
        row['features'] = row['features'][:, :31]
    if change == 'nan':
        row['base'][0, 0] = np.nan
    with pytest.raises(ValueError):
        tr.validate_record(row)


def test_prompt_disjointness():
    good = {'train': [{'id': 'a', 'prompt_tokens': [1, 2]}],
            'heldout': [{'id': 'b', 'prompt_tokens': [2, 3]}]}
    tr.check_prompts(good)
    good['heldout'][0]['prompt_tokens'] = [1, 2]
    with pytest.raises(ValueError):
        tr.check_prompts(good)


@pytest.mark.parametrize('completion', [[8, 248046, 7], [248044, 8], [5, 6, 7, 8]])
def test_bounded_generation_explicit_eos_without_torch(monkeypatch, completion):
    torch = SimpleNamespace(tensor=lambda x, **kw: np.array(x), long='long', ones_like=np.ones_like,
                            inference_mode=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    calls = []
    def generate(**kw):
        calls.append(kw)
        return np.array([[1, 2] + completion])
    result = tr.bounded_generate(SimpleNamespace(generate=generate), [1, 2], 3)
    expected = completion[:3]
    for i, v in enumerate(expected):
        if v in tr.EOS_IDS:
            expected = expected[:i + 1]
            break
    assert result == expected
    assert calls[0]['eos_token_id'] == [248046, 248044]
    assert calls[0]['max_new_tokens'] == 3
    with pytest.raises(ValueError):
        tr.bounded_generate(SimpleNamespace(), [1], 257)


def test_cpu_ngram_placement_fail_closed():
    model = SimpleNamespace(named_parameters=lambda: [('model.ngram_embedding.weight', SimpleNamespace(device='cpu')),
                                                     ('model.fc.weight', SimpleNamespace(device='cuda:0'))],
                            named_buffers=lambda: [])
    tr.assert_placement(model, {'model.ngram_embedding'}, 'cuda:0')
    with pytest.raises(ValueError, match='placement'):
        tr.assert_placement(model, set(), 'cuda:0')


def test_deep_exact_equal_includes_rng_optimizer_loss():
    state = {'weights': np.zeros(32, 'f4'), 'optimizer': {'step': 10, 'm': np.ones(32)},
             'rng': (3, [1, 2, 3]), 'cursor': 10, 'losses': [.1, .2]}
    assert tr.exact_equal(state, state)
    assert not tr.exact_equal(state, {**state, 'cursor': 11})
    assert not tr.exact_equal(state, {**state, 'losses': [.1, .2000000001]})
    assert not tr.exact_equal(np.array([0.], 'f4'), np.array([-0.], 'f4'))


def test_resume_smoke_three_fresh_processes_and_failure(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(__version__='fixture', version=SimpleNamespace(cuda=None)))
    def run(args, **kw):
        calls.append(args)
        root = Path(args[-3])
        gen = 'fixture'
        tr.atomic(root / 'LATEST', gen.encode())
        tr.atomic(root / gen / 'state.pt', b'fixture')
        tr.json_write(root / gen / 'manifest.json', {'sha256': tr.digest(root / gen / 'state.pt')})
    monkeypatch.setattr(tr.subprocess, 'run', run)
    monkeypatch.setattr(tr, '_torch_load', lambda b: {'weights': np.ones(2), 'optimizer': {}, 'cursor': 20, 'rng': [1]})
    path = tmp_path / 'data.json'
    path.write_text('{}')
    receipt = tr.resume_smoke(path, tmp_path, device='cpu')
    assert receipt['bit_exact'] and len(calls) == 3
    assert [c[-2] for c in calls] == ['20', '10', '20']
    assert calls[0][-3] != calls[1][-3] and calls[1][-3] == calls[2][-3]
    state = [0]
    def mismatch(_):
        state[0] += 1
        return {'cursor': state[0]}
    monkeypatch.setattr(tr, '_torch_load', mismatch)
    with pytest.raises(ValueError, match='not bit-exact'):
        tr.resume_smoke(path, tmp_path, device='cpu')


def test_no_partial_data_on_capture_input_failure(tmp_path):
    # Pure validation is available before allocating/loading any model.
    with pytest.raises(ValueError):
        tr.check_prompts({'train': [], 'heldout': []})
    assert not list(tmp_path.iterdir())


def test_safetensors_header_is_aligned(tmp_path):
    path = tmp_path / 'model.safetensors'
    tr.write_safetensors(path, weights())
    f = io.BytesIO(path.read_bytes())
    n = struct.unpack('<Q', f.read(8))[0]
    assert n % 8 == 0
    assert len(json.loads(f.read(n))) == 4


def test_incumbent_selector_chain_not_raw_logits():
    unary = np.zeros((3, 600), 'f4')
    ids = np.array([[10, 11], [10, 11], [10, 11]])
    pred = np.zeros((600, 2), 'f4')
    succ = np.zeros((600, 2), 'f4')
    pred[5] = [1, 0]
    pred[10] = [0, 1]
    pred[11] = [1, 0]
    succ[10] = [2, 0]
    succ[11] = [0, 2]
    out, picks, predecessors = tr.incumbent_logits_numpy(unary, ids, pred, succ, np.ones((3, 2)), 5)
    assert picks.tolist() == [10, 11, 10]
    assert predecessors.tolist() == [5, 10, 11]
    assert not np.array_equal(out, unary)
    assert np.array_equal(tr.corrected_logits(out, np.zeros((3, 128))), out)
    assert np.count_nonzero(out) == 3


def test_export_geometry_is_fail_closed(tmp_path):
    w = weights()
    w['output.weight'] = np.zeros((64, 256), 'f4')
    with pytest.raises(ValueError, match='geometry'):
        tr.write_gguf(tmp_path / 'head.gguf', w)


def test_immutable_checkpoint_failure_injection_and_hash_binding(tmp_path, monkeypatch):
    trainer = object.__new__(tr.DSpruceTrainer)
    trainer.cursor, trainer.binding = 10, {'base': 'a' * 40, 'data': 'b' * 64}
    trainer.state = lambda: {'fixture': True}
    monkeypatch.setattr(tr, '_torch_bytes', lambda _: b'fixture state')
    monkeypatch.setattr(tr, '_torch_load', lambda _: {'fixture': True})
    restored = []
    trainer.restore = restored.append
    first = trainer.save(tmp_path)
    second = trainer.save(tmp_path)
    assert first != second
    assert (tmp_path / first / 'state.pt').exists()
    assert trainer.load(tmp_path)
    assert restored == [{'fixture': True}]
    original_atomic = tr.atomic
    def fail_pointer(path, payload):
        if Path(path).name == 'LATEST':
            raise OSError('injected loss before pointer publication')
        return original_atomic(path, payload)
    monkeypatch.setattr(tr, 'atomic', fail_pointer)
    with pytest.raises(OSError):
        trainer.save(tmp_path)
    assert (tmp_path / 'LATEST').read_text() == second
    assert trainer.load(tmp_path)
    (tmp_path / second / 'state.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='hash/binding'):
        trainer.load(tmp_path)
    # Prior immutable generation is still intact and can be selected explicitly.
    original_atomic(tmp_path / 'LATEST', first.encode())
    assert trainer.load(tmp_path)
    trainer.binding = {'changed': True}
    with pytest.raises(ValueError, match='hash/binding'):
        trainer.load(tmp_path)


def test_training_heartbeat_checkpoint_and_heldout_path(tmp_path, monkeypatch, capsys):
    class FixtureTrainer:
        cursor = 0
        saves = 0
        def load(self, root):
            return False
        def train_step(self):
            self.cursor += 1
            return {'loss': 1 / self.cursor, 'epoch': 0}
        def save(self, root):
            self.saves += 1
        def evaluate(self):
            return {'heldout': True}
        def export_gguf(self, path):
            return path
    trainer = FixtureTrainer()
    budget = tr.PilotBudget(tmp_path / 'pilot-budget.json', 1.5)
    monkeypatch.setattr(tr, 'memory_telemetry', lambda: {'fixture': True})
    out = tr.run_training(trainer, tmp_path, 4, budget, heartbeat=2)
    lines = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r['step'] for r in lines] == [2, 4]
    assert trainer.saves == 1 and out.name == 'dspruce-head-Q8_0.gguf'
    assert json.loads((tmp_path / 'heldout.json').read_text()) == {'heldout': True}
    budget.close()


def test_training_budget_stop_still_checkpoints(tmp_path):
    now = [0.]
    budget = tr.PilotBudget(tmp_path / 'pilot-budget.json', 1.5, clock=lambda: now[0])
    now[0] = 5400 - 20
    saves = []
    trainer = SimpleNamespace(cursor=0, load=lambda _: False, save=lambda _: saves.append(True))
    with pytest.raises(TimeoutError):
        tr.run_training(trainer, tmp_path, 20, budget)
    assert saves == [True]


def test_full_vocab_parity_detects_error_within_teacher_tail():
    teacher = np.concatenate((np.ones(512), np.zeros(88)))[None]
    student = teacher.copy()
    student[0, 512:] = np.log(np.concatenate((np.full(44, 1.5), np.full(44, .5))))
    ids, probs = tr.teacher_bins(teacher)
    assert abs(tr.bins_kl(student, ids, probs)) < 1e-12
    assert tr.full_vocab_kl(student, teacher) > .005
