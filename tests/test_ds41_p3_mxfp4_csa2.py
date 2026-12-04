"""DS41-VERIFY-2 P3: MXFP4 weight-once / WSUM_FOLD audit + TreeSD-DS4 CSA2 rollback models.

Static anchors read the llama.cpp worktree read-only (skipped when absent); the numerics are numpy
models of the audited code paths, not a run of the kernels.
"""
import json
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'data/ds41-verify-20261204/p3_mxfp4_numa_audit.json'
WT = Path('/mnt/raid0/llm/llama-worktrees/cpu-v12-ds41-verify-20261204/ggml/src/ggml-cpu')
CPU_C, IQK = WT / 'ggml-cpu.c', WT / 'iqk/iqk_dispatch.cpp'
need_src = pytest.mark.skipif(not CPU_C.exists() or not IQK.exists(), reason='worktree absent')


def lines(path, a, b):
    return '\n'.join(path.read_text().splitlines()[a - 1:b])


# ---------------------------------------------------------------- audit JSON + source anchors
def test_audit_json_shape():
    d = json.loads(AUDIT.read_text())
    ids = {f['id'] for f in d['findings']}
    assert ids == {'MXFP4-PLAN-DENSE', 'MXFP4-PLAN-MMID', 'MXFP4-WEIGHT-ONCE',
                   'WSUM-FOLD-ORDER', 'WSUM-FOLD-DOC-DRIFT'}
    passes = next(f for f in d['findings'] if f['id'] == 'MXFP4-WEIGHT-ONCE')['weight_passes_by_m']
    assert all(passes[str(m)] == 1 for m in range(1, 9))
    assert {int(m): v for m, v in passes.items()} == {int(m): weight_passes(int(m)) for m in passes}
    assert d['hina_moe_zero_copy_arm']['repack_bytes'] == 0


@need_src
def test_mxfp4_dense_planner_only_scales_single_row():
    src = lines(CPU_C, 4500, 4516)
    assert 'GGML_TYPE_MXFP4' in src and 'getenv("GGML_IQK_MXFP4")' in src
    assert re.search(r'ne\[1\]\*node->src\[1\]->ne\[2\]\*node->src\[1\]->ne\[3\] == 1\)\s*\{\s*'
                     r'iqk_act \*= n_tasks;', src)
    q8 = lines(CPU_C, 4494, 4505)  # Q8_0 sibling does grant per-thread slices for ne[1] <= 4
    assert 'ne[1] <= 4' in q8 and 'iqk_act *= (size_t) n_tasks' in q8
    priv = IQK.read_text()
    assert 'ne11 >= 2 && ne11 <= 4' in priv and 'params->wsize >= (size_t) nth * nbw3' in priv


@need_src
def test_mxfp4_mmid_slab_chunks_of_eight():
    src = IQK.read_text()
    assert 'slab_max_ntok = (tA == GGML_TYPE_MXFP4 || tA == GGML_TYPE_NVFP4) ? 32 : 8' in src
    assert src.count('const int64_t chunk = (cne1 - off) > 8 ? 8 : (cne1 - off);') >= 3
    assert 'return ((cne1 + 7) / 8) * 16 + cne1;' in src
    mmid = lines(CPU_C, 4600, 4614)
    assert 'GGML_TYPE_MXFP4' in mmid and 'ids->ne[1] == 1 ? (size_t) n_tasks : 1' in mmid


@need_src
def test_wsum_fold_source_order_and_doc_drift():
    hdr, init = lines(CPU_C, 6018, 6032), lines(CPU_C, 8558, 8570)
    assert 'GGML_MOE_WSUM_FOLD, default OFF' in hdr          # stale header comment
    assert 'default ON' in init and 'ggml_c27r6_default_moe_wsum_fold' in init
    body = CPU_C.read_text()
    fn = body[body.index('static void ggml_cpu_moe_wsum_compute'):]
    fn = fn[:fn.index('static bool ggml_cpu_sigmoid_mul_fuse_enabled')]
    assert 'fp-contract=off' in body[body.index('static void ggml_cpu_moe_wsum_compute') - 200:
                                     body.index('static void ggml_cpu_moe_wsum_compute')]
    assert '_mm512_add_ps(acc, _mm512_mul_ps(' in fn and 'acc = acc + p;' in fn
    assert 'fmadd' not in fn


# ---------------------------------------------------------------- MXFP4 numpy model
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def weight_passes(m):
    """Row-slice streams per expert in the iqk slab path (<=8-token chunks)."""
    return -(-m // 8)


def mxfp4_rows(rng, rows, k):
    codes = rng.integers(0, 16, (rows, k), dtype=np.uint8)
    scale = np.exp2(rng.integers(-3, 3, (rows, k // 32))).astype(np.float32)
    return E2M1[codes] * np.repeat(scale, 32, axis=1)


def q8_block(x):
    """Per-32-block symmetric int8 quant of one activation row (Q8_2_X4-like)."""
    b = x.reshape(-1, 32)
    d = (np.abs(b).max(1) / 127).astype(np.float32)
    q = np.where(d[:, None] > 0, np.rint(b / np.where(d > 0, d, 1)[:, None]), 0).astype(np.int8)
    return q, d


class StreamCounter:
    def __init__(self, w):
        self.w, self.bytes = w, 0

    def row(self, r):
        self.bytes += self.w.shape[1] * 17 // 32  # MXFP4: 16 B codes + 1 B E8M0 per 32
        return self.w[r]


def mxfp4_gemm(counter, acts, chunk=8):
    """Weight row streamed once per <=chunk tokens; per-(row,token) blockwise fixed order."""
    qs = [q8_block(a) for a in acts]
    out = np.zeros((counter.w.shape[0], len(acts)), np.float32)
    for off in range(0, len(acts), chunk):
        for r in range(counter.w.shape[0]):
            wr = counter.row(r).reshape(-1, 32)
            for j in range(off, min(off + chunk, len(acts))):
                q, d = qs[j]
                acc = np.float32(0)
                for blk in range(wr.shape[0]):
                    acc = np.float32(acc + np.float32(np.dot(wr[blk], q[blk].astype(np.float32)))
                                     * d[blk])
                out[r, j] = acc
    return out


def trace_occupancies():
    """Per-expert token counts m for verify blocks of T=1..8 (RT6 make_trace skewed routing)."""
    rng = np.random.default_rng(42)
    p = 1 / np.arange(1, 65)
    p /= p.sum()
    occ = set()
    for t in range(1, 9):
        for _ in range(200):
            ids = np.stack([rng.choice(64, 4, replace=False, p=p) for _ in range(t)])
            occ.update(np.bincount(ids.ravel()).tolist())
    occ.discard(0)
    return sorted(occ)


def test_trace_occupancies_cover_1_to_8():
    assert trace_occupancies() == list(range(1, 9))


@pytest.mark.parametrize('m', range(1, 9))
def test_mxfp4_weight_once_and_batch_invariance(m):
    rng = np.random.default_rng(100 + m)
    k, rows = 128, 12
    w = mxfp4_rows(rng, rows, k)
    acts = rng.standard_normal((m, k)).astype(np.float32)
    c = StreamCounter(w)
    full = mxfp4_gemm(c, acts)
    assert weight_passes(m) == 1
    assert c.bytes == rows * k * 17 // 32  # weight-once: each row slice streamed exactly once
    # ne[1] <= 4 batch invariance: any sub-batch reproduces the same columns bit-for-bit
    for nb in range(1, 5):
        for s in range(0, m, nb):
            sub = mxfp4_gemm(StreamCounter(w), acts[s:s + nb])
            assert np.array_equal(sub.view(np.uint32), full[:, s:s + nb].view(np.uint32))


@pytest.mark.parametrize('m', [9, 16, 17])
def test_mxfp4_restream_beyond_eight(m):
    rng = np.random.default_rng(m)
    w = mxfp4_rows(rng, 4, 64)
    c = StreamCounter(w)
    mxfp4_gemm(c, rng.standard_normal((m, 64)).astype(np.float32))
    assert c.bytes == weight_passes(m) * 4 * 64 * 17 // 32 and weight_passes(m) > 1


# ---------------------------------------------------------------- WSUM_FOLD numpy model
def wsum_stock(x, w):
    m = (x * w).astype(np.float32)                 # MUL node, rounded to F32
    acc = m[:, 0] + m[:, 1]                         # ADD chain over expert views
    for k in range(2, x.shape[1]):
        acc = (acc + m[:, k]).astype(np.float32)
    return acc


def wsum_fold(x, w, nth, blk=64):
    n_tok, n_used, n_embd = x.shape
    out = np.empty((n_tok, n_embd), np.float32)
    nblk = -(-n_embd // blk)
    items = nblk * n_tok
    per = -(-items // nth)
    for ith in range(nth):
        for it in range(per * ith, min(per * ith + per, items)):
            t, i0 = it // nblk, (it % nblk) * blk
            sl = slice(i0, min(i0 + blk, n_embd))
            acc = (x[t, 0, sl] * w[t, 0]).astype(np.float32)
            for k in range(1, n_used):
                p = (x[t, k, sl] * w[t, k]).astype(np.float32)
                acc = (acc + p).astype(np.float32)
            out[t, sl] = acc
    return out


@pytest.mark.parametrize('n_used', [2, 4, 8])
@pytest.mark.parametrize('n_tok', [1, 2, 3, 4])
def test_wsum_fold_bit_identical_and_batch_invariant(n_used, n_tok):
    rng = np.random.default_rng(n_used * 10 + n_tok)
    x = (rng.standard_normal((4, n_used, 200)) * 1e3).astype(np.float32)
    w = rng.random((4, n_used)).astype(np.float32)
    stock = np.stack([wsum_stock(x[t].T, w[t]) for t in range(n_tok)])
    for nth in (1, 3, 48):
        fold = wsum_fold(x[:n_tok], w[:n_tok], nth)
        assert np.array_equal(fold.view(np.uint32), stock.view(np.uint32))
    solo = wsum_fold(x[:1], w[:1], 7)
    assert np.array_equal(solo.view(np.uint32), stock[:1].view(np.uint32))


def test_wsum_fold_fma_would_break_bit_identity():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((1, 8, 4096)) * 1e3).astype(np.float32)
    w = rng.random((1, 8)).astype(np.float32)
    acc = (x[0, 0] * w[0, 0]).astype(np.float32)
    for k in range(1, 8):  # fused multiply-add: single rounding of acc + x*w
        acc = (acc.astype(np.float64) + x[0, k].astype(np.float64) * w[0, k]).astype(np.float32)
    assert not np.array_equal(acc, wsum_fold(x, w, 1)[0])  # why fp-contract=off is required


# ---------------------------------------------------------------- TreeSD-DS4 CSA2 rollback
STRIDE, WIN, D = 4, 8, 16  # compress every 4 tokens over an overlapped 8-token window


def kv(tok):
    return np.random.default_rng(int(tok)).standard_normal(D).astype(np.float32)


GATE = np.linspace(0.25, 1.75, WIN, dtype=np.float32)


class CSAState:
    def __init__(self):
        self.raw, self.comp = [], []

    def snapshot(self):
        s = CSAState()
        s.raw, s.comp = list(self.raw), list(self.comp)
        return s

    def append(self, tok):
        self.raw.append(kv(tok))
        n = len(self.raw)
        if n % STRIDE == 0:
            win = self.raw[max(0, n - WIN):n]
            g = GATE[WIN - len(win):]
            acc = np.zeros(D, np.float32)
            for gi, v in zip(g, win):  # fixed serial order
                acc = (acc + gi * v).astype(np.float32)
            self.comp.append(acc)

    def rollback(self, n_keep):
        """Partial acceptance: drop raw tail and every compressed entry ending past n_keep."""
        self.raw = self.raw[:n_keep]
        self.comp = self.comp[:n_keep // STRIDE]

    def bits(self):
        return (b''.join(r.tobytes() for r in self.raw), b''.join(c.tobytes() for c in self.comp))


def serial(tokens):
    s = CSAState()
    for t in tokens:
        s.append(t)
    return s


def tree_paths(base, depth, branch):
    """Root-to-leaf draft paths of a full tree; token ids are unique per node."""
    paths = [[]]
    for d in range(depth):
        paths = [p + [base * 1000 + d * 100 + i * 10 + b] for i, p in enumerate(paths)
                 for b in range(branch)]
    return paths


@pytest.mark.parametrize('prefix_len', [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize('depth', [3, 6])
def test_csa2_partial_acceptance_rollback_matches_serial(prefix_len, depth):
    prefix = list(range(1, prefix_len + 1))
    committed = serial(prefix)
    for path in tree_paths(prefix_len, depth, 2):
        spec = committed.snapshot()
        for t in path:
            spec.append(t)
        for acc in range(depth + 1):
            rb = spec.snapshot()
            rb.rollback(prefix_len + acc)
            ref = serial(prefix + path[:acc])
            assert rb.bits() == ref.bits()
            # continuing from the rolled-back state stays bit-exact (bonus token + next block)
            for t in (9001, 9002, 9003, 9004, 9005):
                rb.append(t)
                ref.append(t)
            assert rb.bits() == ref.bits()


def test_csa2_boundary_cross_is_exercised():
    crossed = {(p + a) // STRIDE > p // STRIDE for p in range(3, 9) for a in range(7)}
    assert crossed == {True, False}
    s = serial(range(8))
    s.rollback(6)  # drops second compressed entry (ends at 8) but keeps the first (ends at 4)
    assert len(s.comp) == 1 and len(s.raw) == 6
