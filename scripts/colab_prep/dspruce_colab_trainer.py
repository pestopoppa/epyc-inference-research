"""Fixed-backbone DSpruce pilot. ML dependencies are deliberately lazy.

Data shards are per-prompt NPZ files (never pickle), with incumbent full logits,
513-bin target probabilities, and the frozen DFlash2 hidden/predecessor features.
The GGUF below is an experimental correction-head format, not a production kernel.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import resource
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

M, R, TEACHER_K = 128, 256, 512
EOS_IDS = [248046, 248044]
DEPENDENCIES = ("torch>=2.6", "transformers>=5.27", "accelerate>=1.0", "safetensors>=0.5", "numpy>=1.26")


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def json_write(path, obj):
    atomic(path, json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode())


def default_root():
    drive = Path('/content/drive/MyDrive')
    return drive / 'colab_runs/dspruce' if drive.is_dir() else Path('/content/work/dspruce')


def logsumexp(x, axis=-1, keepdims=False):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    mx = x.max(axis=axis, keepdims=True)
    ans = mx + np.log(np.exp(x - mx).sum(axis=axis, keepdims=True))
    return ans if keepdims else np.squeeze(ans, axis=axis)


def teacher_bins(logits):
    import numpy as np
    x = np.asarray(logits, dtype=np.float64)
    if x.shape[-1] <= TEACHER_K or not np.isfinite(x).all():
        raise ValueError('teacher requires finite full vocabulary >512')
    ids = np.argsort(-x, axis=-1, kind='stable')[..., :TEACHER_K]
    logp = x - logsumexp(x, keepdims=True)
    top = np.take_along_axis(np.exp(logp), ids, -1)
    mask = np.ones_like(x, dtype=bool)
    np.put_along_axis(mask, ids, False, -1)
    tail = np.where(mask, np.exp(logp), 0).sum(-1, keepdims=True)
    return ids, np.concatenate((top, tail), -1)


def corrected_logits(base, correction, shortlist=None):
    import numpy as np
    base = np.asarray(base)
    ids = np.argsort(-base, axis=-1, kind='stable')[..., :M] if shortlist is None else shortlist
    out = base.copy()
    np.put_along_axis(out, ids, np.take_along_axis(base, ids, -1) + correction, -1)
    return out


def bin_logprobs(logits, teacher_ids):
    import numpy as np
    x = np.asarray(logits, dtype=np.float64)
    z = logsumexp(x, keepdims=True)
    mask = np.ones_like(x, dtype=bool)
    np.put_along_axis(mask, teacher_ids, False, -1)
    top = np.take_along_axis(x, teacher_ids, -1) - z
    tail = logsumexp(np.where(mask, x, -np.inf), keepdims=True) - z
    return np.concatenate((top, tail), -1)


def bins_kl(logits, ids, probs):
    import numpy as np
    p = np.asarray(probs)
    lp = bin_logprobs(logits, ids)
    return float(np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - lp), 0), -1).mean())


def full_vocab_kl(student_logits, teacher_logits):
    import numpy as np
    teacher_logp = np.asarray(teacher_logits, dtype=np.float64) - logsumexp(teacher_logits, keepdims=True)
    student_logp = np.asarray(student_logits, dtype=np.float64) - logsumexp(student_logits, keepdims=True)
    return float((np.exp(teacher_logp) * (teacher_logp - student_logp)).sum(-1).mean())


def numpy_head(features, predecessor, weights, recurrent=True):
    """Independent consumer of the exported head tensors; sequences are [T,H]."""
    import numpy as np
    x = np.concatenate((features, predecessor), -1).astype(np.float32)
    z = np.tanh(x @ weights['input.weight'].T + weights['input.bias'])
    gate = 1 / (1 + np.exp(-weights['gate']))
    state = np.zeros(z.shape[-1], dtype=np.float32)
    rows = []
    for token in z:
        state = gate * state + (1 - gate) * token if recurrent else token
        rows.append(state @ weights['output.weight'].T)
    return np.asarray(rows)


def DSpruceCorrectionHead(hidden_size, *, recurrent=True, shortlist=M, rank=R):
    """Construct an actual nn.Module without importing torch during host import."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(2 * hidden_size, rank)
            self.gate = nn.Parameter(torch.zeros(rank))
            self.output = nn.Linear(rank, shortlist, bias=False)
            nn.init.zeros_(self.output.weight)
            self.recurrent = recurrent

        def forward(self, features, predecessor):
            z = torch.tanh(self.input(torch.cat((features, predecessor), -1)))
            state = torch.zeros_like(z[..., 0, :])
            rows = []
            g = self.gate.sigmoid()
            for i in range(z.shape[-2]):
                state = g * state + (1 - g) * z[..., i, :] if self.recurrent else z[..., i, :]
                rows.append(self.output(state))
            return torch.stack(rows, -2)

    return Head()


def quantize_q8_0(a):
    """GGML Q8_0: blocks of FP16 scale + 32 signed bytes, roundf ties away."""
    import numpy as np
    x = np.asarray(a, dtype=np.float32)
    if x.ndim < 2 or x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError('Q8_0 requires finite matrices with row width divisible by 32')
    blocks = x.reshape(-1, 32)
    scale = np.max(np.abs(blocks), -1) / 127
    ratio = blocks / np.where(scale == 0, 1, scale)[:, None]
    q = (np.sign(ratio) * np.floor(np.abs(ratio) + .5)).clip(-127, 127).astype(np.int8)
    return b''.join(d.astype('<f2').tobytes() + row.tobytes() for d, row in zip(scale, q))


def dequantize_q8_0(data, shape):
    import numpy as np
    n = math.prod(shape)
    if n % 32 or len(data) != n // 32 * 34:
        raise ValueError('bad Q8_0 payload')
    dt = np.dtype([('scale', '<f2'), ('q', 'i1', (32,))])
    blocks = np.frombuffer(data, dtype=dt)
    return (blocks['scale'].astype(np.float32)[:, None] * blocks['q']).reshape(shape)


def _string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def validate_head_weights(weights):
    import numpy as np
    if set(weights) != {'input.weight', 'input.bias', 'gate', 'output.weight'}:
        raise ValueError('head tensor names mismatch')
    w = weights['input.weight']
    if (w.ndim != 2 or w.shape[0] != R or w.shape[1] % 32
            or weights['input.bias'].shape != (R,) or weights['gate'].shape != (R,)
            or weights['output.weight'].shape != (M, R)
            or any(not np.isfinite(a).all() for a in weights.values())):
        raise ValueError('head tensor geometry/finite check failed')


def write_gguf(path, weights):
    """Write GGUF v3 with Q8_0 matrices and F32 gate/bias vectors."""
    import numpy as np
    validate_head_weights(weights)
    kvs = {'general.architecture': 'dspruce', 'general.name': 'DSpruce correction head',
           'dspruce.shortlist': M, 'dspruce.rank': R, 'dspruce.teacher_bins': 513,
           'general.file_type': 7, 'general.alignment': 32}
    head = b'GGUF' + struct.pack('<IQQ', 3, len(weights), len(kvs))
    for key, val in kvs.items():
        head += _string(key) + struct.pack('<I', 8 if isinstance(val, str) else 4)
        head += _string(val) if isinstance(val, str) else struct.pack('<I', val)
    blobs, offset = [], 0
    for name, a in sorted(weights.items()):
        a = np.asarray(a, dtype=np.float32)
        typ = 8 if a.ndim >= 2 else 0
        data = quantize_q8_0(a) if typ == 8 else a.astype('<f4').tobytes()
        head += _string(name) + struct.pack('<I', a.ndim)
        head += b''.join(struct.pack('<Q', d) for d in reversed(a.shape))
        head += struct.pack('<IQ', typ, offset)
        blobs.append(data + b'\0' * (-len(data) % 32))
        offset += len(blobs[-1])
    atomic(path, head + b'\0' * (-len(head) % 32) + b''.join(blobs))


def read_gguf(path):
    """Independent bounded reader: validates version, dimensions, offsets and types."""
    import numpy as np
    f = io.BytesIO(Path(path).read_bytes())

    def num(fmt):
        size = struct.calcsize('<' + fmt)
        b = f.read(size)
        if len(b) != size:
            raise ValueError('truncated GGUF')
        return struct.unpack('<' + fmt, b)[0]

    def string():
        n = num('Q')
        if n > 1_000_000:
            raise ValueError('oversized GGUF string')
        b = f.read(n)
        if len(b) != n:
            raise ValueError('truncated string')
        return b.decode()

    if f.read(4) != b'GGUF' or num('I') != 3:
        raise ValueError('expected GGUF v3')
    nt, nk = num('Q'), num('Q')
    if nt > 100 or nk > 100:
        raise ValueError('unexpected head counts')
    meta = {}
    for _ in range(nk):
        k, t = string(), num('I')
        if t not in (4, 8):
            raise ValueError('unsupported KV')
        meta[k] = string() if t == 8 else num('I')
    entries, names = [], set()
    for _ in range(nt):
        name, ndim = string(), num('I')
        if name in names or not 1 <= ndim <= 2:
            raise ValueError('duplicate or invalid tensor')
        names.add(name)
        shape = tuple(reversed([num('Q') for _ in range(ndim)]))
        typ, offset = num('I'), num('Q')
        if not all(shape) or typ not in (0, 8) or offset % 32:
            raise ValueError('invalid tensor layout')
        entries.append((name, shape, typ, offset))
    start = f.tell() + (-f.tell() % 32)
    out, end = {}, 0
    for name, shape, typ, offset in entries:
        count = math.prod(shape)
        if typ == 8 and (len(shape) != 2 or shape[-1] % 32):
            raise ValueError('invalid Q8_0 row')
        size = count * 4 if typ == 0 else count // 32 * 34
        if offset < end or start + offset + size > len(f.getbuffer()):
            raise ValueError('overlapping or truncated tensor')
        f.seek(start + offset)
        data = f.read(size)
        out[name] = (np.frombuffer(data, '<f4').reshape(shape).copy() if typ == 0
                     else dequantize_q8_0(data, shape))
        end = offset + size
    validate_head_weights(out)
    if (meta.get('general.architecture') != 'dspruce' or meta.get('dspruce.shortlist') != M
            or meta.get('dspruce.rank') != R or meta.get('dspruce.teacher_bins') != 513):
        raise ValueError('wrong architecture')
    return meta, out


def write_safetensors(path, weights):
    """Small F32 safetensors writer, compatible with safetensors without importing it."""
    import numpy as np
    header, blobs, off = {}, [], 0
    for k, a in sorted(weights.items()):
        a = np.asarray(a, dtype='<f4')
        b = a.tobytes()
        header[k] = {'dtype': 'F32', 'shape': list(a.shape), 'data_offsets': [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header, separators=(',', ':')).encode()
    h += b' ' * (-len(h) % 8)
    atomic(path, struct.pack('<Q', len(h)) + h + b''.join(blobs))


def export_head(root, weights, fixture, binding):
    import numpy as np
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    gguf, safe = root / 'dspruce-head-Q8_0.gguf', root / 'dspruce-head.safetensors'
    write_gguf(gguf, weights)
    write_safetensors(safe, weights)
    meta, decoded = read_gguf(gguf)
    if set(decoded) != set(weights):
        raise ValueError('tensor names differ')
    errors = {}
    for name, a in weights.items():
        a = np.asarray(a, dtype=np.float32)
        # Independent row-wise bound includes the half-precision scale error.
        bound = np.max(np.abs(a), -1, keepdims=True) / 127 * .51 + np.max(np.abs(a), -1, keepdims=True) * .001
        if not np.all(np.abs(a - decoded[name]) <= bound + 1e-7):
            raise ValueError('row parity failed: ' + name)
        errors[name] = float(np.max(np.abs(a - decoded[name])))
    zero = {k: v.copy() for k, v in decoded.items()}
    zero['output.weight'].fill(0)
    corr = numpy_head(fixture['features'], fixture['predecessor'], zero)
    full = corrected_logits(fixture['base'], corr)
    identity = np.array_equal(full, fixture['base'])
    if not identity:
        raise ValueError('zero correction identity failed')
    # Exercise the decoded consumer, including tail normalization, with trained rows.
    raw = corrected_logits(fixture['base'], numpy_head(fixture['features'], fixture['predecessor'], weights))
    quant = corrected_logits(fixture['base'], numpy_head(fixture['features'], fixture['predecessor'], decoded))
    parity_kl = full_vocab_kl(quant, raw)
    if not math.isfinite(parity_kl) or parity_kl > .005:
        raise ValueError('quantized output parity KLD exceeds .005')
    receipt = {'format': 'dspruce-export-v1', 'binding': binding, 'metadata': meta,
               'row_max_abs': errors, 'row_parity': True, 'zero_correction_recovery': identity,
               'export_load_parity': True, 'quantization_kld': parity_kl,
               'sha256': {p.name: digest(p) for p in (gguf, safe)}}
    json_write(root / 'export-manifest.json', receipt)
    return gguf


class PilotBudget:
    """Shared, locked reservation ledger. A crashed allocation burns its reservation.

    Reserve before model loading. Normal close refunds unused wall time; abrupt loss
    cannot reset spent time. CU estimates are labelled; actual CU readings are optional.
    One ledger must be reused for all stages/retries, on persistent storage for paid runs.
    """
    def __init__(self, path, hours, *, clock=time.time, rate=12.35):
        if not math.isfinite(hours) or not 0 < hours <= 15:
            raise ValueError('session ceiling must be in (0,15] G4-h')
        self.path, self.clock, self.hours, self.rate = Path(path), clock, hours, rate
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('invalid CU planning rate')
        self.id = uuid.uuid4().hex
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix('.lock')
        self.start = clock()
        with self._locked():
            ledger = self._read()
            if sum(x['charged_h'] for x in ledger['allocations']) + hours > 15 + 1e-12:
                raise ValueError('pilot-wide 15 G4-h exhausted (including crash reservations)')
            ledger['allocations'].append({'id': self.id, 'start': self.start, 'charged_h': hours,
                                          'status': 'reserved', 'estimated_cu': hours * rate})
            json_write(self.path, ledger)

    @contextlib.contextmanager
    def _locked(self):
        import fcntl
        with self.lock.open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _read(self):
        ledger = json.loads(self.path.read_text()) if self.path.exists() else {
            'format': 'dspruce-budget-v1', 'pilot': 'COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1',
            'cap_g4_h': 15., 'allocations': []}
        if (ledger.get('format') != 'dspruce-budget-v1' or ledger.get('cap_g4_h') != 15.
                or ledger.get('pilot') != 'COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1') or any(
            not math.isfinite(x['charged_h']) or x['charged_h'] < 0 for x in ledger['allocations']
        ):
            raise ValueError('invalid budget ledger')
        return ledger

    def remaining_s(self):
        return max(0, self.hours * 3600 - (self.clock() - self.start))

    def check(self, reserve_s=60):
        if self.remaining_s() <= reserve_s:
            raise TimeoutError('budget stop: preserving flush/termination reserve')

    def close(self, actual_cu=None):
        elapsed = max(0, (self.clock() - self.start) / 3600)
        with self._locked():
            ledger = self._read()
            row = next(x for x in ledger['allocations'] if x['id'] == self.id)
            row.update(charged_h=max(elapsed, 0), status='closed', estimated_cu=elapsed * self.rate)
            if actual_cu is not None:
                if not math.isfinite(actual_cu) or actual_cu < 0:
                    raise ValueError('invalid actual CU')
                row['actual_cu'] = actual_cu
            json_write(self.path, ledger)
        if elapsed > self.hours:
            raise TimeoutError('allocation exceeded reserved budget')


def memory_telemetry():
    import torch
    out = {'host_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(gpu_allocated=torch.cuda.memory_allocated(), gpu_reserved=torch.cuda.memory_reserved(),
                   gpu_peak_allocated=torch.cuda.max_memory_allocated(), gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                   gpu_free=free, gpu_total=total)
        if free < 1 << 30:
            raise MemoryError('less than 1 GiB free VRAM after representative operation')
    return out


def require_revision(rev):
    if not isinstance(rev, str) or not re.fullmatch(r'[0-9a-f]{40}', rev):
        raise ValueError('immutable 40-character HF commit revision required')


def load_target(model_id, revision, device='cuda:0'):
    """DF2 proven CPU-load/explicit-placement pattern; deliberately no auto fallback."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from df2_colab_trainer import _move_module_except
    require_revision(revision)
    version = tuple(int(x) for x in transformers.__version__.split('.')[:2])
    if version < (5, 27):
        raise ValueError('transformers>=5.27 required')
    kw = dict(revision=revision, trust_remote_code=True, token=os.environ.get('HF_TOKEN'))
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if tok.convert_tokens_to_ids('<|im_end|>') != EOS_IDS[0]:
        raise ValueError('tokenizer im_end ID mismatch')
    for ident in EOS_IDS:
        token = tok.convert_ids_to_tokens(ident)
        if not token or tok.convert_tokens_to_ids(token) != ident:
            raise ValueError('EOS token map mismatch')
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                               low_cpu_mem_usage=True, device_map='cpu', **kw)
    skip = {n for n, _ in model.named_modules() if n.split('.')[-1] == 'ngram_embedding'}
    if not skip:
        raise ValueError('expected Qwen4 ngram_embedding not found')
    active = sum(p.numel() * p.element_size() for n, p in model.named_parameters()
                 if not any(n.startswith(s + '.') for s in skip))
    if active > torch.cuda.get_device_properties(0).total_memory * .85:
        raise MemoryError('insufficient VRAM headroom for fixed backbone')
    _move_module_except(model, device, skip)
    assert_placement(model, skip, device)
    model.requires_grad_(False).eval()
    print(json.dumps({'load_memory': memory_telemetry(), 'ngram_cpu': sorted(skip),
                      'eos_map': {i: tok.convert_ids_to_tokens(i) for i in EOS_IDS}}), flush=True)
    return model, tok


def assert_placement(model, skip, device):
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    for name, p in tensors:
        cpu = any(name == s or name.startswith(s + '.') for s in skip)
        if str(p.device) != ('cpu' if cpu else device):
            raise ValueError(f'placement mismatch: {name}: {p.device}')


def bounded_generate(model, tokens, max_new_tokens=32, device='cuda:0'):
    import torch
    if not 1 <= max_new_tokens <= 256 or not tokens:
        raise ValueError('nonempty prompt and max_new_tokens in [1,256] required')
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.inference_mode():
        if hasattr(model, 'generate'):
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                 max_new_tokens=max_new_tokens, eos_token_id=EOS_IDS,
                                 pad_token_id=EOS_IDS[0])
            result = out[0, len(tokens):].tolist()[:max_new_tokens]
        else:
            result = []
            for _ in range(max_new_tokens):
                nxt = int(model(input_ids=ids).logits[0, -1].argmax())
                result.append(nxt)
                if nxt in EOS_IDS:
                    break
                ids = torch.cat((ids, torch.tensor([[nxt]], device=device)), -1)
    for i, t in enumerate(result):
        if t in EOS_IDS:
            return result[:i + 1]
    return result


def check_prompts(prompts):
    """Reject overlap by both stable IDs and exact token content, not row address."""
    seen_ids, seen_tokens = set(), set()
    if set(prompts) != {'train', 'heldout'} or not all(prompts.values()):
        raise ValueError('nonempty explicit train and heldout splits required')
    for split in ('train', 'heldout'):
        for p in prompts[split]:
            ident, tokens = p['id'], tuple(p['prompt_tokens'])
            if ident in seen_ids or tokens in seen_tokens or not tokens:
                raise ValueError('duplicate/overlapping/empty prompt')
            seen_ids.add(ident)
            seen_tokens.add(tokens)


def incumbent_logits(drafter, hidden, anchor_tokens):
    """DFlash2's actual serial selector: top-K unary + predecessor chain scores.

    Off-selector vocabulary logits retain their unary values. The incumbent's
    sampling distribution is the resulting full-vocab softmax; greedy choices
    match greedy_draft's top-K selector exactly (even if an off-K unary is larger).
    """
    import torch
    base = drafter.logits(hidden).float()
    cs = drafter.model.candidate_selector
    hid = cs.hidden_projection(hidden).float()
    unary, cand = base.topk(drafter.config.selector_top_k, -1)
    prev, rows, picks, predecessors = anchor_tokens, [], [], []
    for j in range(hidden.shape[1]):
        predecessors.append(prev)
        pred = cs.predecessor_codebook[prev].float()
        succ = cs.successor_codebook[cand[:, j]].float()
        scores = unary[:, j] + torch.einsum('ar,akr->ak', pred * hid[:, j], succ)
        rows.append(base[:, j].scatter(-1, cand[:, j], scores))
        pick = cand[:, j].gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        picks.append(pick)
        prev = pick
    return torch.stack(rows, 1), torch.stack(picks, 1), torch.stack(predecessors, 1)


def incumbent_logits_numpy(unary, candidate_ids, predecessor_codebook, successor_codebook,
                           projected_hidden, anchor):
    """Independent reference for the real incumbent selector logits/chain."""
    import numpy as np
    out = np.asarray(unary).copy()
    prev, picks, predecessors = int(anchor), [], []
    for j, ids in enumerate(candidate_ids):
        predecessors.append(prev)
        scores = out[j, ids] + (predecessor_codebook[prev] * projected_hidden[j]) @ successor_codebook[ids].T
        out[j, ids] = scores
        prev = int(ids[np.argmax(scores)])
        picks.append(prev)
    return out, np.asarray(picks), np.asarray(predecessors)


def capture_dataset(prompts_path, out, *, target_id, target_revision, drafter_id, drafter_revision,
                    budget, max_new_tokens=32, device='cuda:0'):
    """Real target taps and real incumbent forward; no surrogate logits or random warm start."""
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    import df2_colab_trainer as df2
    require_revision(target_revision)
    require_revision(drafter_revision)
    prompts = json.loads(Path(prompts_path).read_text())
    check_prompts(prompts)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budget.check()
    model, _ = load_target(target_id, target_revision, device)
    init = snapshot_download(drafter_id, revision=drafter_revision, token=os.environ.get('HF_TOKEN'))
    # Share the target's frozen matrices; never duplicate its full ngram table on GPU.
    profile = df2.load_profile('qwen4_35b_a3b')
    hf_config = json.loads((Path(init) / 'config.json').read_text())
    block_size = int(hf_config.get('dflash_config', {}).get('block_size', hf_config.get('block_size', 8)))
    if not 2 <= block_size <= 16:
        raise ValueError('unsupported incumbent block size')
    c = df2.config_for(profile, init, block_size=block_size)
    draft = df2.build_drafter(c, init, model.get_input_embeddings().weight.detach(),
                              model.get_output_embeddings().weight.detach()).to(device).eval()
    draft.requires_grad_(False)
    cap = df2._TapCapture(model, c.target_layer_ids, 'attn_mix', 4, c.target_hidden_size, include_final=False)
    manifest = {'format': 'dspruce-data-v1', 'train': [], 'heldout': [], 'binding': {
        'target_id': target_id, 'target_revision': target_revision, 'drafter_id': drafter_id,
        'drafter_revision': drafter_revision, 'prompts_sha256': digest(prompts_path),
        'eos_ids': EOS_IDS, 'max_new_tokens': max_new_tokens, 'tap_source': 'attn_mix',
        'incumbent_distribution': 'df2-full-unary-plus-topk-serial-candidate-selector-v1',
        'block_size': block_size}}
    try:
        for split, rows in prompts.items():
            for pi, p in enumerate(rows):
                budget.check()
                # Prefill taps need only the prompt; no completion feature can leak.
                tokens = p['prompt_tokens']
                ids = torch.tensor(tokens, device=device)
                feats, _, target_out = cap.run(model, ids[None])
                del target_out
                a = len(tokens) - 1
                count = min(block_size - 1, max_new_tokens)
                with torch.inference_mode():
                    h = draft(feats.to(device, next(draft.parameters()).dtype), ids,
                              torch.tensor([a], device=device), block_size)
                    base_t, picks_t, pred_t = incumbent_logits(draft, h[:, 1:count + 1], ids[a:a + 1])
                    picks = picks_t[0].tolist()
                    for j, t in enumerate(picks):
                        if t in EOS_IDS:
                            count = j + 1
                            break
                    # Explicit EOS-bound generation probes native cross-device lookup.
                    probe = bounded_generate(model, tokens, min(max_new_tokens, 2), device)
                    if not probe:
                        raise ValueError('empty target generation probe')
                    verify = torch.tensor([tokens + picks[:count]], device=device)
                    target_out = model(input_ids=verify, use_cache=False)
                    teacher = df2._logits(target_out)[0, a:a + count].float().cpu().numpy()
                    base = base_t[0, :count].cpu().numpy()
                    features = h[0, 1:count + 1].float().cpu().numpy()
                    # Drafter frozen token embeddings share its hidden geometry.
                    emb = draft.tok_embd[pred_t[0, :count]].float().cpu().numpy()
                tids, probs = teacher_bins(teacher)
                if features.ndim != 2 or emb.shape != features.shape or base.shape[0] != count:
                    raise ValueError('tap/drafter row alignment mismatch')
                name = f'{split}-{pi:05d}.npz'
                buf = io.BytesIO()
                np.savez(buf, features=features, predecessor=emb, base=base, teacher_ids=tids,
                         teacher_probs=probs, prompt_tokens=np.asarray(p['prompt_tokens'], dtype=np.int64))
                atomic(out / name, buf.getvalue())
                manifest[split].append({'path': name, 'sha256': digest(out / name), 'prompt_id': p['id']})
                print(json.dumps({'capture': split, 'prompt': pi, 'rows': count,
                                  'remaining_s': budget.remaining_s(), 'memory': memory_telemetry()}), flush=True)
                del target_out, teacher, h, base_t, picks_t, pred_t, feats, verify
        manifest['tap_source_used'] = sorted(cap.used)
        if not cap.used:
            raise ValueError('target tap hooks did not fire')
        json_write(out / 'data-manifest.json', manifest)
    finally:
        cap.close()
        del draft, model
        torch.cuda.empty_cache()
    return out / 'data-manifest.json'


def read_dataset(path):
    import numpy as np
    path = Path(path)
    m = json.loads(path.read_text())
    if m.get('format') != 'dspruce-data-v1':
        raise ValueError('wrong data manifest format')
    if m['binding'].get('incumbent_distribution') != 'df2-full-unary-plus-topk-serial-candidate-selector-v1':
        raise ValueError('incumbent selector provenance missing')
    for key in ('target_revision', 'drafter_revision'):
        require_revision(m['binding'][key])
    rows, seen, contents = {}, set(), set()
    for split in ('train', 'heldout'):
        rows[split] = []
        for rec in m[split]:
            p = (path.parent / rec['path']).resolve()
            if path.parent.resolve() not in p.parents or digest(p) != rec['sha256']:
                raise ValueError('shard path/hash mismatch')
            with np.load(p, allow_pickle=False) as shard:
                row = {k: shard[k].copy() for k in shard.files}
            key = tuple(row['prompt_tokens'].tolist())
            if rec['prompt_id'] in seen or key in contents or not key:
                raise ValueError('train/heldout prompts overlap')
            seen.add(rec['prompt_id'])
            contents.add(key)
            validate_record(row)
            rows[split].append(row)
        if not rows[split]:
            raise ValueError('empty split')
    dims = {r['features'].shape[-1] for rs in rows.values() for r in rs}
    vocabs = {r['base'].shape[-1] for rs in rows.values() for r in rs}
    if len(dims) != 1 or len(vocabs) != 1:
        raise ValueError('inconsistent shard geometry')
    return m, rows


def validate_record(row):
    import numpy as np
    f, p, b, ids, probs = (row[k] for k in ('features', 'predecessor', 'base', 'teacher_ids', 'teacher_probs'))
    if f.ndim != 2 or not f.shape[0] or f.shape != p.shape or f.shape[-1] % 16:
        raise ValueError('invalid feature/predecessor geometry')
    if b.ndim != 2 or b.shape[0] != f.shape[0] or b.shape[-1] <= 512:
        raise ValueError('invalid incumbent geometry')
    if ids.shape != (len(f), 512) or probs.shape != (len(f), 513) or ids.dtype.kind not in 'iu':
        raise ValueError('invalid 513-bin teacher geometry')
    if np.any(ids < 0) or np.any(ids >= b.shape[-1]) or any(len(set(r)) != 512 for r in ids):
        raise ValueError('invalid teacher token IDs')
    if any(not np.isfinite(a).all() for a in (f, p, b, probs)) or np.any(probs < 0):
        raise ValueError('nonfinite/negative data')
    if not np.allclose(probs.sum(-1), 1, atol=1e-6):
        raise ValueError('teacher bins must sum to 1')


def deterministic(seed):
    import numpy as np
    import torch
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _torch_load(blob):
    import torch
    return torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)


def _torch_bytes(obj):
    import torch
    b = io.BytesIO()
    torch.save(obj, b)
    return b.getvalue()


class DSpruceTrainer:
    def __init__(self, data_manifest, *, stage='fixed_backbone', device='cuda:0', seed=4185, lr=3e-4, **_):
        import torch
        if stage != 'fixed_backbone':
            raise ValueError('Phase 0 supports fixed backbone only; joint fit requires a later measured gate')
        deterministic(seed)
        self.manifest, self.data = read_dataset(data_manifest)
        self.binding = {'data_sha256': digest(data_manifest), 'models': self.manifest['binding'],
                        'trainer_sha256': digest(__file__), 'seed': seed, 'lr': lr, 'stage': stage}
        self.device, self.cursor, self.losses = device, 0, []
        h = self.data['train'][0]['features'].shape[-1]
        self.heads = torch.nn.ModuleDict({'recurrent': DSpruceCorrectionHead(h),
                                         'predecessor': DSpruceCorrectionHead(h, recurrent=False)}).to(device)
        # Same initial projection makes the recurrent/control comparison reproducible.
        self.heads['predecessor'].load_state_dict(self.heads['recurrent'].state_dict())
        self.optimizer = torch.optim.AdamW(self.heads.parameters(), lr=lr, foreach=False, fused=False)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.)
        self.scaler = None  # FP32 head/optimizer; frozen capture was BF16.

    def _row(self, row):
        import torch
        return {k: torch.as_tensor(row[k], device=self.device, dtype=torch.long if k == 'teacher_ids' else torch.float32)
                for k in ('features', 'predecessor', 'base', 'teacher_ids', 'teacher_probs')}

    def _loss(self, row, name):
        import torch
        r = self._row(row)
        base = r['base']
        ids = torch.argsort(base, dim=-1, descending=True, stable=True)[..., :M]
        correction = self.heads[name](r['features'], r['predecessor'])
        out = base.scatter(-1, ids, base.gather(-1, ids) + correction)
        z = torch.logsumexp(out, -1, keepdim=True)
        mask = torch.zeros_like(out, dtype=torch.bool).scatter(-1, r['teacher_ids'], True)
        logp = torch.cat((out.gather(-1, r['teacher_ids']) - z,
                          torch.logsumexp(out.masked_fill(mask, -torch.inf), -1, keepdim=True) - z), -1)
        p = r['teacher_probs']
        loss = torch.where(p > 0, p * (p.clamp_min(1e-30).log() - logp), 0).sum(-1).mean()
        return loss

    def train_step(self):
        import torch
        self.heads.train()
        row = self.data['train'][self.cursor % len(self.data['train'])]
        self.optimizer.zero_grad(set_to_none=True)
        losses = [self._loss(row, name) for name in ('recurrent', 'predecessor')]
        loss = sum(losses)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.heads.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.cursor += 1
        self.losses.append([float(x.detach()) for x in losses])
        return {'loss': float(loss.detach()), 'epoch': self.cursor // len(self.data['train'])}

    def evaluate(self):
        """Heldout teacher KLD comparison; this does not invent local acceptance/speed evidence."""
        import torch
        self.heads.eval()
        result = {}
        for name in ('dflash2_incumbent', 'predecessor', 'recurrent'):
            values = []
            with torch.inference_mode():
                for row in self.data['heldout']:
                    values.append(bins_kl(row['base'], row['teacher_ids'], row['teacher_probs'])
                                  if name == 'dflash2_incumbent' else float(self._loss(row, name)))
            result[name] = sum(values) / len(values)
        return {'metric': 'heldout_513_bin_kld', 'arms': result, 'binding': self.binding,
                'local_acceptance_speed_verdict': 'NO_GO', 'reason': 'MI210/Zen5 measured receipts required'}

    def state(self):
        import colab_common as cc
        return {'binding': self.binding, 'model': self.heads.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(), 'scaler': None, 'rng': cc.capture_rng(),
                'cursor': self.cursor, 'losses': self.losses}

    def restore(self, state):
        import colab_common as cc
        if state['binding'] != self.binding:
            raise ValueError('checkpoint binding mismatch')
        self.heads.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.cursor, self.losses = state['cursor'], state['losses']
        cc.restore_rng(state['rng'])

    def save(self, root):
        """Unique immutable generations; publish pointer only after destination re-hash."""
        root = Path(root)
        name = f'ckpt-{self.cursor:08d}-{uuid.uuid4().hex}'
        payload = _torch_bytes(self.state())
        atomic(root / name / 'state.pt', payload)
        sha = digest(root / name / 'state.pt')
        if sha != hashlib.sha256(payload).hexdigest():
            raise ValueError('checkpoint destination hash mismatch')
        json_write(root / name / 'manifest.json', {'sha256': sha, 'binding': self.binding})
        atomic(root / 'LATEST', name.encode())
        # Keep at least two verified generations; retain more for audit/recovery.
        return name

    def load(self, root):
        root = Path(root)
        if not (root / 'LATEST').exists():
            return False
        name = (root / 'LATEST').read_text()
        if not re.fullmatch(r'ckpt-\d{8,}-[0-9a-f]{32}', name):
            raise ValueError('invalid LATEST')
        path = root / name
        m = json.loads((path / 'manifest.json').read_text())
        if m['binding'] != self.binding or digest(path / 'state.pt') != m['sha256']:
            raise ValueError('checkpoint hash/binding mismatch')
        self.restore(_torch_load((path / 'state.pt').read_bytes()))
        return True

    def export_gguf(self, path):
        import numpy as np
        import torch
        weights = {k: v.detach().cpu().numpy() for k, v in self.heads['recurrent'].state_dict().items()}
        fixture = self.data['heldout'][0]
        row = self._row(fixture)
        self.heads.eval()
        with torch.inference_mode():
            actual = self.heads['recurrent'](row['features'], row['predecessor']).cpu().numpy()
        expected = numpy_head(fixture['features'], fixture['predecessor'], weights)
        if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
            raise ValueError('PyTorch/NumPy consumer row parity failed')
        return export_head(Path(path).parent, weights, fixture, self.binding)


def make_dspruce_trainer(*, data_manifest, **kwargs):
    return DSpruceTrainer(data_manifest, **kwargs)


def exact_equal(a, b):
    """Deep bit comparison, including tensor bytes, RNG tuples, optimizer and loss history."""
    import numpy as np
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if hasattr(a, 'detach'):
        return exact_equal(a.detach().cpu().numpy(), b.detach().cpu().numpy())
    return a == b


def resume_smoke(data_manifest, root, *, device='cuda:0', timeout_s=3600):
    """Three fresh processes: 20 uninterrupted, 10, then restore and continue to 20."""
    root = Path(root)
    run = root / ('resume-smoke-' + uuid.uuid4().hex)
    start = time.monotonic()
    for arm, steps in (('full', 20), ('split', 10), ('split', 20)):
        left = timeout_s - (time.monotonic() - start)
        if left <= 0:
            raise TimeoutError('resume smoke budget exhausted')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--smoke-worker',
                        str(Path(data_manifest).resolve()), str(run / arm), str(steps), device],
                       check=True, timeout=left)
    def final(arm):
        p = run / arm
        gen = (p / 'LATEST').read_text()
        blob = p / gen / 'state.pt'
        if digest(blob) != json.loads((p / gen / 'manifest.json').read_text())['sha256']:
            raise ValueError('smoke checkpoint hash mismatch')
        return _torch_load(blob.read_bytes())
    if not exact_equal(final('full'), final('split')):
        raise ValueError('20 vs 10+restart+10 is not bit-exact')
    import torch
    receipt = {'torch': torch.__version__, 'cuda': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu',
               'bit_exact': True, 'steps': 20, 'interrupt_at': 10, 'fresh_processes': 3,
               'data_sha256': digest(data_manifest), 'trainer_sha256': digest(__file__),
               'device': device, 'python': sys.version}
    json_write(run / 'receipt.json', receipt)
    return receipt


def run_training(trainer, root, total_steps, budget, heartbeat=5):
    if total_steps <= 0 or heartbeat <= 0:
        raise ValueError('positive steps/heartbeat required')
    trainer.load(root)
    last_save, longest, save_cost = time.monotonic(), 0., 0.
    try:
        while trainer.cursor < total_steps:
            budget.check(max(60, longest + save_cost * 2))
            t = time.monotonic()
            result = trainer.train_step()
            longest = max(longest, time.monotonic() - t)
            if trainer.cursor % heartbeat == 0:
                print(json.dumps({'step': trainer.cursor, **result, 'remaining_s': budget.remaining_s(),
                                  'memory': memory_telemetry()}), flush=True)
            if time.monotonic() - last_save + longest + save_cost * 2 >= 1500:
                t = time.monotonic()
                trainer.save(root)
                save_cost = max(save_cost, time.monotonic() - t)
                last_save = time.monotonic()
                print(json.dumps({'checkpoint': trainer.cursor, 'save_s': save_cost}), flush=True)
    finally:
        trainer.save(root)
    budget.check()
    json_write(Path(root) / 'heldout.json', trainer.evaluate())
    budget.check()
    return trainer.export_gguf(Path(root) / 'dspruce-head-Q8_0.gguf')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-worker', nargs=4, metavar=('DATA', 'ROOT', 'STEPS', 'DEVICE'))
    args = ap.parse_args()
    if args.smoke_worker:
        data, root, steps, device = args.smoke_worker
        if device.startswith('cuda'):
            import colab_common as cc
            cc.require_colab()
        trainer = make_dspruce_trainer(data_manifest=data, device=device)
        trainer.load(root)
        while trainer.cursor < int(steps):
            print(json.dumps({'smoke_step': trainer.cursor + 1, **trainer.train_step()}), flush=True)
        trainer.save(root)


if __name__ == '__main__':
    main()
