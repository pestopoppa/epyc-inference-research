#!/usr/bin/env python3
"""Build the historical CAFE-4 diagnostic on v11; optionally run on MI210."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/mnt/raid0/llm/epyc-inference-research')
V11 = Path('/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203')
OLD = Path('/mnt/raid0/llm/tmp/df2/cafe4-modes-source')
R8 = Path('/mnt/raid0/llm/tmp/df2/cafe4-modes-hip-r8-20261120')
WORK = Path('/mnt/raid0/llm/tmp/s1-cafe4-hip')
SRC, BUILD = WORK / 'source', WORK / 'build-hip'
MODEL = Path('/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf')
OUT = ROOT / 'data/c26-campaign-20261130/CAFE4-MI210-HIP-ROLLBACK-VERIFY-BATCH.json'
LOCK = '/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock'
PIN = ['nice', '-n', '19', 'taskset', '-c', '16-23']
COMMIT = '32a68f07aa52a7ece99bcccd365119071bb7feea'
PATCH_HASH = '6c2071e3f27f0ef45e3e8f228e13ba98d45841a1a131cca9ceb3c8bba454a5ad'
INPUTS = {'candidate.cpp': 'ef0c9a46421ad2c6414eab8dab316985b80b065315875ef9d118c7a4daf72260',
          'cafe4_modes.hpp': '0cbd694c9bf74495d1c76a700b5a43a4f1c0a5583a492eaa9740e030498540b2',
          'mtp_draft_bridge.hpp': '9688a97c3ad30e5aa008650d29a7b4d463109220b7dc48a136f9324aa2cf3919'}


def run(cmd, **kwargs):
    return subprocess.run(PIN + [str(x) for x in cmd], check=True, **kwargs)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build():
    head = run(['git', '-C', V11, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise ValueError(f'expected v11 {COMMIT}, got {head}')
    patch = run(['git', '-C', OLD, 'diff', '--binary'], capture_output=True).stdout
    if digest(patch) != PATCH_HASH:
        raise ValueError('historical CAFE-4 patch differs from pinned input')
    for name, expected in INPUTS.items():
        if digest((R8 / name).read_bytes()) != expected:
            raise ValueError(f'R8 input hash mismatch: {name}')
    WORK.mkdir(parents=True, exist_ok=True)
    for path in (SRC, BUILD):
        if path.exists():
            raise FileExistsError(f'{path} already exists; preserve or remove it manually')
    SRC.mkdir()
    archive = subprocess.Popen(PIN + ['git', '-C', str(V11), 'archive', COMMIT], stdout=subprocess.PIPE)
    try:
        run(['tar', '-xf', '-', '-C', SRC], stdin=archive.stdout)
    finally:
        archive.stdout.close()
        if archive.wait() != 0:
            raise RuntimeError('git archive failed')
    run(['patch', '--batch', '-l', '-F', '3', '-p1', '-d', SRC], input=patch)
    candidate = WORK / 'candidate'
    candidate.mkdir(exist_ok=False)
    for name in INPUTS:
        shutil.copyfile(R8 / name, candidate / name)
    inc = ' '.join('-I' + str(p) for p in (candidate, SRC / 'common', SRC / 'src'))
    run(['cmake', '-S', SRC, '-B', BUILD, '-G', 'Unix Makefiles',
         '-DCAFE4_MTP_DIR=' + str(candidate), '-DCMAKE_BUILD_TYPE=Release',
         '-DCMAKE_CXX_FLAGS=-Wno-enum-constexpr-conversion ' + inc,
         '-DGGML_HIP=ON', '-DGGML_BACKEND_DL=OFF',
         '-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang',
         '-DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++',
         '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
         '-DCMAKE_HIP_ARCHITECTURES=gfx90a', '-DLLAMA_BUILD_COMMON=ON',
         '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=ON',
         '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_CURL=OFF'])
    run(['cmake', '--build', BUILD, '--target', 'cafe4-mtp-rollback', '-j', '8'])
    binary = BUILD / 'bin/cafe4-mtp-rollback'
    linkage = run(['ldd', binary], capture_output=True, text=True).stdout
    if 'amdhip64' not in linkage or 'not found' in linkage:
        raise RuntimeError('HIP linkage verification failed: ' + linkage)
    (WORK / 'build-receipt.json').write_text(json.dumps({
        'commit': head, 'patch_sha256': digest(patch), 'inputs': INPUTS,
        'binary_sha256': digest(binary.read_bytes()), 'ldd': linkage}, indent=2) + '\n')


def execute():
    binary = BUILD / 'bin/cafe4-mtp-rollback'
    receipt = json.loads((WORK / 'build-receipt.json').read_text())
    if digest(binary.read_bytes()) != receipt['binary_sha256']:
        raise ValueError('binary differs from build receipt')
    if OUT.exists():
        raise FileExistsError(f'refusing to overwrite {OUT}')
    env = dict(os.environ, LD_LIBRARY_PATH=str(BUILD / 'bin') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    result = {'schema': 'cafe4_mi210_hip_rollback_verify_batch.v1',
              'timestamp': datetime.now(timezone.utc).isoformat(), 'build': receipt,
              'model': str(MODEL), 'cases': [], 'rocm_smi': {}}
    def smi():
        p = subprocess.run(PIN + ['rocm-smi', '--showproductname', '--showuse', '--showmemuse',
                                  '--showpidgpus', '--json'], capture_output=True, text=True)
        return {'rc': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    result['rocm_smi']['before'] = smi()
    try:
        for width in (2, 4, 8):
            for fault in (False, True):
                cmd = [str(binary), str(MODEL), '-ngl', '99', '--verify-batch', str(width)]
                if fault:
                    cmd.append('--fault-injection')
                p = subprocess.run(PIN + cmd, env=env, capture_output=True, text=True)
                result['cases'].append({'width': width, 'fault_injection': fault, 'command': cmd,
                                        'rc': p.returncode, 'expected_rc': 1 if fault else 0,
                                        'stdout': p.stdout, 'stderr': p.stderr})
    finally:
        result['rocm_smi']['after'] = smi()
        result['status'] = 'PASS' if len(result['cases']) == 6 and all(
            c['rc'] == c['expected_rc'] for c in result['cases']) else 'UNKNOWN'
        OUT.write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['status'] == 'PASS' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--build-only', action='store_true')
    group.add_argument('--run-mi210', action='store_true')
    group.add_argument('--locked-run', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.build_only:
        build()
    elif args.run_mi210:
        run([LOCK, 'run', '--regions', 'q0', '--gpu-quiet', 'exclusive', '--role',
             'bench-gpu', '--tag', 'cafe4-mi210-hip', '--', sys.executable,
             Path(__file__).resolve(), '--locked-run'])
    else:
        return execute()
    return 0


if __name__ == '__main__':
    sys.exit(main())
