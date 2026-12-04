#!/usr/bin/env python3
"""CS-43.1 final sub-checks on MI210 (qwentts 5916bf7, ggml cc5df49).

(2b) SNAKE fixed-tensor CPU-vs-HIP parity. ggml @ cc5df49 has NO GGML_OP_SNAKE /
     ggml_snake(); Snake is the 5-op chain x + sqr(sin(a*x)) * inv_b, which the HIP
     backend pattern-fuses into ggml-cuda/snake.cu (ggml_cuda_op_snake_fused). The
     probe evaluates that exact chain on CPU and ROCm0, fusion on and
     GGML_CUDA_DISABLE_FUSION=1.
(3b) hip vs hip_fusion_off delta: all .bin dumps + out.wav in WORK/runs/{hip,hip-nofusion}
     (as written by cs43_1_qwentts_mi210.py).

Stages: --stage build (CPU only, taskset 16-23), --stage gpu (re-execs under
region-lock gpu-quiet exclusive). --dry-run: grep proofs + offline 3b, no build/GPU.
"""
import argparse
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path('/mnt/raid0/llm/tmp/cs43-1-qwentts')
SRC, BUILD_HIP = WORK / 'source', WORK / 'build-hip'
PROBE_SRC, PROBE = WORK / 'test_snake_parity.cpp', WORK / 'test_snake_parity'
PROBE_OUT = WORK / 'snake-parity'
RUNS = WORK / 'runs'
OUT = ROOT / 'data/c26-campaign-20261130/CS-43-1-SNAKE-FUSION-MI210.json'
LOCK = '/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock'
PIN = ['nice', '-n', '19', 'taskset', '-c', '16-23']
SHAPES = [(256, 64), (512, 128), (1024, 256)]
ALPHAS = [0.5, 2.0]
REL_TOL = 1e-4

CPP = r'''
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
// usage: test_snake_parity <backend> <T> <C> <alpha> <outdir>
int main(int argc, char ** argv) {
    if (argc != 6) return 2;
    const std::string bname = argv[1];
    const int T = atoi(argv[2]), C = atoi(argv[3]);
    const float alpha = (float) atof(argv[4]);
    const std::string od = argv[5];
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_name(bname.c_str(), nullptr);
    if (!be) { fprintf(stderr, "no backend %s\n", bname.c_str()); return 3; }
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, C);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, C);
    ggml_tensor * ib = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, C);
    ggml_tensor * out = ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, x, a))), ib));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::vector<float> hx((size_t) T * C), ha(C), hb(C), ho((size_t) T * C);
    for (int c = 0; c < C; c++) {
        ha[c] = alpha * (1.0f + 0.25f * sinf(0.37f * c));               // a = exp(alpha_raw)-like
        hb[c] = 1.0f / (expf(0.5f * cosf(0.11f * c)) + 1e-9f);           // inv_b
        for (int t = 0; t < T; t++)
            hx[(size_t) c * T + t] = 3.14159f * sinf(0.013f * t + 0.71f * c) + 0.05f * cosf(0.9f * t);
    }
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * 4);
    ggml_backend_tensor_set(a, ha.data(), 0, ha.size() * 4);
    ggml_backend_tensor_set(ib, hb.data(), 0, hb.size() * 4);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return 4;
    ggml_backend_tensor_get(out, ho.data(), 0, ho.size() * 4);
    auto dump = [&](const char * n, const std::vector<float> & v) {
        FILE * f = fopen((od + "/" + n).c_str(), "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f); };
    dump("x.f32", hx); dump("a.f32", ha); dump("inv_b.f32", hb); dump("out.f32", ho);
    printf("ok %s %d %d %g\n", bname.c_str(), T, C, alpha);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
    return 0;
}
'''


def sh(cmd, pin=True, **kw):
    return subprocess.run((PIN if pin else []) + [str(c) for c in cmd],
                          capture_output=True, text=True, **kw)


def grep_proof():
    def g(pat, *paths):
        r = sh(['grep', '-rn', '-E', pat, *paths, '--include=*.h', '--include=*.c',
                '--include=*.cpp', '--include=*.cu', '--include=*.cuh'])
        return r.stdout.strip().splitlines()[:20]
    ggml = SRC / 'ggml'
    hits = g(r'ggml_snake\s*\(|GGML_OP_SNAKE', ggml / 'include', ggml / 'src')
    return {'ggml_commit': sh(['git', '-C', ggml, 'rev-parse', 'HEAD']).stdout.strip(),
            'grep_ggml_snake_or_GGML_OP_SNAKE_in_ggml_include_src': hits,
            'snake_op_present_in_ggml': bool(hits),
            'hip_fused_snake_kernel': g(r'ggml_cuda_op_snake_fused|snake_kernel', ggml / 'src/ggml-cuda'),
            'backend_ops_test_name': g(r'"SNAKE_FUSE"', ggml / 'tests'),
            'note': 'Snake = 5-op chain mul,sin,sqr,mul,add; HIP fuses it (snake.cu). '
                    'test-backend-ops -o SNAKE matches nothing; the case is SNAKE_FUSE.'}


def stage_build():
    PROBE_SRC.write_text(CPP)
    inc = [f'-I{SRC / "ggml/include"}']
    cmd = ['g++', '-O2', '-std=c++17', *inc, PROBE_SRC, '-o', PROBE, f'-L{BUILD_HIP}',
           '-lggml', '-lggml-base', f'-Wl,-rpath,{BUILD_HIP}']
    r = sh(cmd)  # CPU-only compile, no GPU access
    print(r.stdout, r.stderr)
    if r.returncode:
        raise SystemExit(r.returncode)
    print(f'built {PROBE}')


def metrics(x, y):
    x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
    d = np.abs(x - y)
    return {'n': int(x.size), 'max_abs_diff': float(d.max()),
            'max_rel_diff': float(d.max() / (np.abs(x).max() + 1e-12)),
            'max_elem_rel': float((d / (np.abs(x) + 1e-6)).max()),
            'cossim': float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)),
            'bit_identical': bool(np.array_equal(x, y))}


def snake_parity():
    env = dict(os.environ, LD_LIBRARY_PATH=f'{BUILD_HIP}:/opt/rocm/lib')
    arms = {'cpu': ('CPU', {}), 'hip': ('ROCm0', {}),
            'hip_fusion_off': ('ROCm0', {'GGML_CUDA_DISABLE_FUSION': '1'})}
    cases = []
    for T, C in SHAPES:
        for al in ALPHAS:
            outs, logs = {}, {}
            for arm, (bn, extra) in arms.items():
                d = PROBE_OUT / f'{T}x{C}_a{al}' / arm
                d.mkdir(parents=True, exist_ok=True)
                r = subprocess.run([str(PROBE), bn, str(T), str(C), str(al), str(d)],
                                   env=dict(env, **extra), capture_output=True, text=True, timeout=600)
                logs[arm] = {'rc': r.returncode, 'stdout': r.stdout[-300:], 'stderr': r.stderr[-600:]}
                if r.returncode == 0:
                    outs[arm] = d
            c = {'shape_TC': [T, C], 'alpha': al, 'runs': logs}
            if 'cpu' in outs:
                cd = outs['cpu']
                x, a, ib = (np.fromfile(cd / n, np.float32).astype(np.float64)
                            for n in ('x.f32', 'a.f32', 'inv_b.f32'))
                x = x.reshape(C, T)
                ref = x + np.sin(a[:, None] * x) ** 2 * ib[:, None]
                c['cpu_vs_f64_ref'] = metrics(ref, np.fromfile(cd / 'out.f32', np.float32))
                for arm in ('hip', 'hip_fusion_off'):
                    if arm in outs:
                        m = metrics(np.fromfile(cd / 'out.f32', np.float32),
                                    np.fromfile(outs[arm] / 'out.f32', np.float32))
                        m['PASS'] = m['max_rel_diff'] < REL_TOL
                        c[f'cpu_vs_{arm}'] = m
            if {'hip', 'hip_fusion_off'} <= outs.keys():
                c['hip_vs_hip_fusion_off'] = metrics(np.fromfile(outs['hip'] / 'out.f32', np.float32),
                                                     np.fromfile(outs['hip_fusion_off'] / 'out.f32', np.float32))
            cases.append(c)
    ok = [c.get(f'cpu_vs_{k}', {}).get('PASS', False) for c in cases for k in ('hip', 'hip_fusion_off')]
    return {'tol_max_rel': REL_TOL, 'cases': cases, 'all_pass': bool(ok) and all(ok)}


def load_bin(p):  # qwen debug.h:34-47: int32 ndims, int32 shape[ndims], f32 data
    raw = np.fromfile(p, dtype=np.int32)
    nd = int(raw[0])
    return raw[1 + nd:].view(np.float32), raw[1:1 + nd].tolist()


def load_wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64), w.getframerate()


def fusion_delta():
    a, b = RUNS / 'hip', RUNS / 'hip-nofusion'
    if not (a.is_dir() and b.is_dir()):
        return {'error': f'missing {a} or {b}; run cs43_1_qwentts_mi210.py --stage gpu'}
    res = {'dirs': [str(a), str(b)], 'tensors': {}}
    for p in sorted(a.glob('*.bin')):
        q = b / p.name
        if not q.exists():
            res['tensors'][p.name] = {'missing_in_fusion_off': True}
            continue
        (x, sx), (y, sy) = load_bin(p), load_bin(q)
        m = metrics(x, y) if x.size == y.size else {'size_mismatch': [x.size, y.size]}
        m.update(shape=sx, shape_equal=sx == sy)
        res['tensors'][p.name] = m
    if (a / 'codes-step0.bin').exists() and (b / 'codes-step0.bin').exists():
        res['codes_step0_equal'] = bool(np.array_equal(load_bin(a / 'codes-step0.bin')[0],
                                                       load_bin(b / 'codes-step0.bin')[0]))
    if (a / 'codes-full.bin').exists() and (b / 'codes-full.bin').exists():
        ca, cb = load_bin(a / 'codes-full.bin')[0], load_bin(b / 'codes-full.bin')[0]
        res['codes_full_equal'] = bool(np.array_equal(ca, cb))
        diff = np.nonzero(ca[:min(ca.size, cb.size)] != cb[:min(ca.size, cb.size)])[0]
        res['codes_full_first_divergence'] = int(diff[0]) if diff.size else None
    if (a / 'out.wav').exists() and (b / 'out.wav').exists():
        (wa, ra), (wb, rb) = load_wav(a / 'out.wav'), load_wav(b / 'out.wav')
        n = min(wa.size, wb.size)
        err = wa[:n] - wb[:n]
        res['out_wav'] = dict(metrics(wa[:n], wb[:n]), rate=[ra, rb], len=[int(wa.size), int(wb.size)],
                              snr_db=float(10 * np.log10((wa[:n] ** 2).sum() / max((err ** 2).sum(), 1e-30))))
    vals = [v for v in res['tensors'].values() if 'max_rel_diff' in v]
    res['summary'] = {'n_tensors': len(vals),
                      'n_bit_identical': sum(v['bit_identical'] for v in vals),
                      'worst_max_rel': max((v['max_rel_diff'] for v in vals), default=None),
                      'min_cossim': min((v['cossim'] for v in vals), default=None)}
    return res


def write(rec):
    OUT.write_text(json.dumps(rec, indent=2, default=str))
    print(f'wrote {OUT}')


def stage_gpu_locked():
    rec = {'id': 'CS-43-1-SNAKE-FUSION-MI210', 'check_2b_snake': grep_proof()}
    rec['check_2b_snake']['parity'] = snake_parity()
    rec['check_3b_fusion_delta'] = fusion_delta()
    write(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('build', 'gpu'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.dry_run or not a.stage:
        rec = {'dry_run': True, 'out': str(OUT), 'probe_exists': PROBE.exists(),
               'libs': sorted(p.name for p in BUILD_HIP.glob('libggml*.so')),
               'lock_exists': Path(LOCK).exists(), 'check_2b_snake': grep_proof(),
               'check_3b_fusion_delta_offline': fusion_delta()}
        print(json.dumps(rec, indent=2, default=str))
        return
    if a.stage == 'build':
        return stage_build()
    if os.environ.get('CS431S_LOCKED') == '1':
        return stage_gpu_locked()
    if not PROBE.exists():
        raise SystemExit('probe missing; run --stage build first')
    os.execv(LOCK, [LOCK, 'run', '--slot', 'mi210-run', '--pin', '--gpu-quiet', 'exclusive',
                    '--role', 'bench-gpu', '--tag', 'cs43-1-snake-fusion', '--',
                    'env', 'CS431S_LOCKED=1', sys.executable, str(Path(__file__).resolve()),
                    '--stage', 'gpu'])


if __name__ == '__main__':
    main()
