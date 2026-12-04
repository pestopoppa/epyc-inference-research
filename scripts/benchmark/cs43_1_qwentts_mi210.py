#!/usr/bin/env python3
"""CS-43.1: qwentts.cpp upstream (5916bf7, ggml cc5df49) gfx90a HIP verification.

Two strictly separated stages:
  --stage build : CPU-only (taskset 16-23, nice 19), NO GPU lock. Creates a clean
                  experimental worktree from upstream 5916bf7 with ggml cc5df49
                  (zero local ggml patches) and builds CPU + HIP gfx90a trees.
  --stage gpu   : re-execs itself under `region-lock run --slot mi210-run --pin
                  --gpu-quiet exclusive` and only then touches the MI210.
--dry-run reports repo commits, GGUF paths and object availability, executes nothing.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = Path('/mnt/raid0/llm/qwentts.cpp')
UPSTREAM_URL = 'https://github.com/ServeurpersoCom/qwentts.cpp'
UPSTREAM, GGML = '5916bf7', 'cc5df49'
B86F660 = 'b86f660'  # production gfx90a patch to retire
BRANCH = 'qwentts.cpp-experimental-cs43-1-upstream-20261203'
WORK = Path('/mnt/raid0/llm/tmp/cs43-1-qwentts')
SRC, BUILD_CPU, BUILD_HIP = WORK / 'source', WORK / 'build-cpu', WORK / 'build-hip'
MODELS = Path('/mnt/raid0/llm/models')
TALKER = MODELS / 'Qwen3-TTS-qwentts/qwen-talker-0.6b-base-Q8_0.gguf'
CODEC = MODELS / 'Qwen3-TTS-qwentts/qwen-tokenizer-12hz-Q8_0.gguf'
PROD_BIN = REPO / 'build/qwen-tts'  # production-speech-v1 reference output
OUT = ROOT / 'data/c26-campaign-20261130/CS-43-1-QWENTTS-MI210.json'
LOCK = '/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock'
LINKAGE = Path('/workspace/docs/reports/autokernel-r23-1-c5-eof-20261104/verify_ggml_linkage.sh')
PIN = ['nice', '-n', '19', 'taskset', '-c', '16-23']
ROCM = Path('/opt/rocm')
TEXT = 'The quick brown fox jumps over the lazy dog. Verification prompt for CS forty three.'
SEED, MAX_NEW = 42, 256


def sh(cmd, check=True, env=None, cwd=None, timeout=None, pin=True):
    cmd = (PIN if pin else []) + [str(c) for c in cmd]
    return subprocess.run(cmd, check=check, env=env, cwd=cwd, timeout=timeout,
                          capture_output=True, text=True)


def git(repo, *args, check=True):
    return sh(['git', '-C', repo, *args], check=check).stdout.strip()


def has_obj(repo, rev):
    if not Path(repo).exists():
        return None
    r = sh(['git', '-C', repo, 'cat-file', '-t', f'{rev}^{{commit}}'], check=False)
    return r.returncode == 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    ggufs = sorted(str(p) for p in MODELS.rglob('*.gguf') if 'tts' in str(p).lower())
    return {
        'repo': str(REPO), 'repo_head': git(REPO, 'rev-parse', 'HEAD', check=False),
        'repo_branch': git(REPO, 'rev-parse', '--abbrev-ref', 'HEAD', check=False),
        'repo_ggml_head': git(REPO / 'ggml', 'rev-parse', 'HEAD', check=False),
        'upstream_5916bf7_local': has_obj(REPO, UPSTREAM),
        'ggml_cc5df49_local': has_obj(REPO / 'ggml', GGML),
        'b86f660_local': has_obj(REPO / 'ggml', B86F660),
        'worktree': str(SRC), 'worktree_exists': SRC.exists(),
        'worktree_head': git(SRC, 'rev-parse', 'HEAD', check=False) if SRC.exists() else None,
        'tts_ggufs': ggufs, 'talker': str(TALKER), 'codec': str(CODEC),
    }


# ----------------------------------------------------------------- build stage
def stage_build():
    if os.environ.get('REGION_LOCK_HELD'):
        raise SystemExit('build stage must not run under a GPU lock')
    if not has_obj(REPO, UPSTREAM):
        sh(['git', '-C', REPO, 'fetch', UPSTREAM_URL, 'master'])
    if not has_obj(REPO, UPSTREAM):
        raise SystemExit(f'upstream {UPSTREAM} not reachable after fetch')
    WORK.mkdir(parents=True, exist_ok=True)
    if not SRC.exists():
        sh(['git', '-C', REPO, 'worktree', 'add', '-b', BRANCH, SRC, UPSTREAM])
        sh(['git', '-C', SRC, 'submodule', 'update', '--init', 'ggml'])
    ggml_dir = SRC / 'ggml'
    if not has_obj(ggml_dir, GGML):
        sh(['git', '-C', ggml_dir, 'fetch', '--all'])
    sh(['git', '-C', ggml_dir, 'checkout', '--detach', GGML])
    if git(SRC, 'status', '--porcelain', '--ignore-submodules=none'):
        dirty = git(SRC, 'status', '--porcelain')
        if dirty.strip() not in ('', 'M ggml'):
            raise SystemExit(f'worktree not clean: {dirty}')
    if git(ggml_dir, 'status', '--porcelain'):
        raise SystemExit('ggml has local patches; CS-43.1 requires zero')
    common = ['-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=ON', '-DQWEN_BUILD_TESTS=ON',
              '-DGGML_BUILD_TESTS=ON', '-DLLAMA_BUILD_TESTS=ON']
    for bdir, extra in ((BUILD_CPU, []),
                        (BUILD_HIP, ['-DGGML_HIP=ON', '-DAMDGPU_TARGETS=gfx90a',
                                     '-DGPU_TARGETS=gfx90a', f'-DCMAKE_HIP_COMPILER={ROCM}/llvm/bin/clang++',
                                     f'-DCMAKE_PREFIX_PATH={ROCM}'])):
        sh(['cmake', '-S', SRC, '-B', bdir, *common, *extra])
        sh(['cmake', '--build', bdir, '-j', '8'])
    rec = {'stage': 'build', 'source_head': git(SRC, 'rev-parse', 'HEAD'),
           'ggml_head': git(ggml_dir, 'rev-parse', 'HEAD'), 'branch': BRANCH,
           'binaries': {str(p): sha256(p) for b in (BUILD_CPU, BUILD_HIP)
                        for p in sorted(b.rglob('*')) if p.is_file() and os.access(p, os.X_OK)
                        and p.name in ('qwen-tts', 'test-backend-ops', 'libggml-hip.so')}}
    (WORK / 'build-receipt.json').write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


# ------------------------------------------------------------------- gpu stage
def lib_env(bdir):
    env = dict(os.environ)
    libs = sorted({str(p.parent) for p in bdir.rglob('libggml*.so*')})
    env['LD_LIBRARY_PATH'] = ':'.join(libs + [str(ROCM / 'lib')])
    env.pop('GGML_BACKEND', None)  # removed upstream (01b6127)
    return env


def find_bin(bdir, name):
    hits = [p for p in bdir.rglob(name) if p.is_file() and os.access(p, os.X_OK)]
    if not hits:
        raise SystemExit(f'{name} missing in {bdir}; run --stage build first')
    return hits[0]


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            r = subprocess.run(['rocm-smi', '--showmeminfo', 'vram', '--json'],
                               capture_output=True, text=True)
            kfd = [p.name for p in Path('/sys/class/kfd/kfd/proc').glob('*')] \
                if Path('/sys/class/kfd/kfd/proc').exists() else []
            m = re.findall(r'"VRAM Total Used Memory \(B\)": "(\d+)"', r.stdout)
            self.samples.append({'t': time.time(), 'vram_used': [int(x) for x in m], 'kfd_pids': kfd})
            time.sleep(0.25)


def timed(cmd, env, timeout=1800):
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True, timeout=timeout)
    return r, time.time() - t0


def backend_ops(env, tbo):
    out = {}
    r, dt = timed([tbo, '-b', 'ROCm0'], env, timeout=7200)
    m = re.search(r'(\d+)/(\d+) tests passed', r.stdout)
    out['full'] = {'rc': r.returncode, 'sec': dt, 'passed_total': m.groups() if m else None,
                   'tail': r.stdout[-4000:]}
    for op in ('ARGSORT', 'TOP_K', 'COL2IM_1D', 'SNAKE'):
        r, dt = timed([tbo, '-b', 'ROCm0', '-o', op], env)
        cases = re.findall(rf'{op}\(([^)]*)\)', r.stdout)
        out[op] = {'rc': r.returncode, 'n_cases': len(cases), 'present': bool(cases),
                   'cols_1025_2047_2048': {c: any(f'ne=[{c},' in x for x in cases)
                                           for c in ('1025', '2047', '2048')},
                   'tail': r.stdout[-3000:]}
    # missing-op control: absent COL2IM_1D/SNAKE need a fixed-tensor op test vs CPU
    out['missing_op_followup'] = [op for op in ('COL2IM_1D', 'SNAKE') if not out[op]['present']]
    return out


def synth(binary, env, tag, extra_env=None, extra=()):
    d = WORK / 'runs' / tag
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    e = dict(env, **(extra_env or {}))
    wav = d / 'out.wav'
    cmd = [binary, '--model', TALKER, '--codec', CODEC, '--greedy', '--seed', SEED,
           '--max-new', MAX_NEW, '--dump', d, '-o', wav, *extra]
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], env=e, input=TEXT, capture_output=True, text=True,
                       timeout=1800)
    dt = time.time() - t0
    audio_s = (wav.stat().st_size - 44) / (24000 * 2) if wav.exists() else 0
    dumps = {p.name: sha256(p) for p in sorted(d.glob('*')) if p.is_file()}
    return {'rc': r.returncode, 'sec': dt, 'audio_s': audio_s,
            'rtf': dt / audio_s if audio_s else None, 'files': dumps,
            'stderr_tail': r.stderr[-2000:], 'dir': str(d)}


def compare(a, b):
    import numpy as np
    da, db = Path(a['dir']), Path(b['dir'])
    res = {}
    for name in sorted(set(a['files']) & set(b['files'])):
        if not name.endswith(('.bin', '.f32', '.npy')):
            continue
        def load(p):  # qwen debug.h: int32 ndims, int32 shape[ndims], f32 data
            if p.suffix == '.npy':
                return np.load(p)
            raw = np.fromfile(p, dtype=np.int32)
            return raw[1 + int(raw[0]):].view(np.float32) if p.suffix == '.bin' else raw.view(np.float32)
        x, y = load(da / name).ravel(), load(db / name).ravel()
        n = min(x.size, y.size)
        x, y = x[:n].astype(np.float64), y[:n].astype(np.float64)
        rel = float(np.max(np.abs(x - y)) / (np.max(np.abs(x)) + 1e-12)) if n else None
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)) if n else None
        res[name] = {'n': n, 'max_rel': rel, 'cossim': cos, 'identical': a['files'][name] == b['files'][name]}
    for key in ('codes', 'tokens'):
        fa, fb = da / f'{key}.txt', db / f'{key}.txt'
        if fa.exists() and fb.exists():
            ta, tb = fa.read_text().split(), fb.read_text().split()
            res[f'first_divergence_{key}'] = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), None)
    return res


def stage_gpu_locked():
    tbo_hip = find_bin(BUILD_HIP, 'test-backend-ops')
    hip_bin, cpu_bin = find_bin(BUILD_HIP, 'qwen-tts'), find_bin(BUILD_CPU, 'qwen-tts')
    env_h, env_c = lib_env(BUILD_HIP), lib_env(BUILD_CPU)
    rec = {'id': 'CS-43-1-QWENTTS-MI210', 'inventory': inventory(), 'text': TEXT, 'seed': SEED,
           'rocm_smi_pre': sh(['rocm-smi', '--showallinfo'], check=False, pin=False).stdout[-6000:]}
    rec['linkage'] = {
        'ldd_hip': sh(['ldd', hip_bin], env=env_h, check=False).stdout,
        'verify_ggml_linkage': sh(['bash', LINKAGE, hip_bin], env=env_h, check=False).stdout
        if LINKAGE.exists() else 'script missing'}
    sampler = VramSampler()
    sampler.start()
    try:
        rec['backend_ops'] = backend_ops(env_h, tbo_hip)
        rec['cpu'] = synth(cpu_bin, env_c, 'cpu')
        rec['hip'] = synth(hip_bin, env_h, 'hip')
        rec['hip_graphs_off'] = synth(hip_bin, env_h, 'hip-nograph', {'GGML_CUDA_DISABLE_GRAPHS': '1'})
        rec['hip_fusion_off'] = synth(hip_bin, env_h, 'hip-nofusion', {'GGML_CUDA_DISABLE_FUSION': '1'})
        rec['prod_v1'] = synth(PROD_BIN, lib_env(PROD_BIN.parent), 'prod-v1') if PROD_BIN.exists() else None
    finally:
        sampler.stop.set()
        sampler.join()
    rec['vram_samples'] = sampler.samples
    rec['vram_peak_used'] = max((v for s in sampler.samples for v in s['vram_used']), default=0)
    rec['graph_fusion_identity'] = {
        'graphs_off_bit_identical': rec['hip']['files'] == rec['hip_graphs_off']['files'],
        'fusion_off_bit_identical': rec['hip']['files'] == rec['hip_fusion_off']['files']}
    rec['cpu_vs_hip'] = compare(rec['cpu'], rec['hip'])
    if rec['prod_v1']:
        rec['hip_vs_prod_v1'] = compare(rec['prod_v1'], rec['hip'])
    rec['rocm_smi_post'] = sh(['rocm-smi'], check=False, pin=False).stdout
    rec['verdict_inputs'] = {
        'linkage_hip': 'libggml-hip' in rec['linkage']['ldd_hip'] and str(BUILD_HIP) in rec['linkage']['ldd_hip'],
        'vram_nonzero': rec['vram_peak_used'] > 0,
        'argsort_rc0': rec['backend_ops']['ARGSORT']['rc'] == 0,
        'top_k_rc0': rec['backend_ops']['TOP_K']['rc'] == 0}
    OUT.write_text(json.dumps(rec, indent=2, default=str))
    print(f'wrote {OUT}')


def stage_gpu():
    if os.environ.get('CS431_LOCKED') == '1':
        return stage_gpu_locked()
    find_bin(BUILD_HIP, 'qwen-tts')  # fail fast before taking the lock
    os.execv(LOCK, [LOCK, 'run', '--slot', 'mi210-run', '--pin', '--gpu-quiet', 'exclusive',
                    '--role', 'bench-gpu', '--tag', 'cs43-1-qwentts', '--',
                    'env', 'CS431_LOCKED=1', sys.executable, str(Path(__file__).resolve()),
                    '--stage', 'gpu'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('build', 'gpu'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.dry_run or not a.stage:
        inv = inventory()
        inv.update({'out': str(OUT), 'lock': LOCK, 'lock_exists': Path(LOCK).exists(),
                    'linkage_script': str(LINKAGE), 'prod_bin_exists': PROD_BIN.exists(),
                    'gguf_sizes': {p: Path(p).stat().st_size for p in inv['tts_ggufs']}})
        print(json.dumps(inv, indent=2))
        return
    stage_build() if a.stage == 'build' else stage_gpu()


if __name__ == '__main__':
    main()
