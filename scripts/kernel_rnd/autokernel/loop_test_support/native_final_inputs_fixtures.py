"""Shared native final inputs fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..loop import native_scientific_witness as scientific
from . import legacy_cpu_serving_fixtures as _legacy_cpu_serving


def _inventory(tmp_path: Path):
    root = tmp_path / "model"
    root.mkdir()
    files = []
    for index in range(6):
        path = root / f"part-{index}.gguf"
        path.write_bytes(f"fixture shard {index}".encode())
        files.append({"path": path.name,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    material = {"model_path": str(root), "files": files}
    manifest = tmp_path / "model-manifest.json"
    manifest.write_text(json.dumps({"schema": "epyc.autokernel.model_identity.v1",
                                    **material}), encoding="utf-8")
    identity = {"model_id": str(root), "model_manifest": str(manifest),
        "model_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(
            scientific.tensor_capture._canonical(material).encode()).hexdigest()}
    entry = root / files[0]["path"]
    return identity, entry, files[0]["sha256"]


_CONTAINED_HTTP_FIXTURE = r'''
import os
from pathlib import Path
import subprocess
import sys
from unittest import mock
from autokernel.loop import serving, worker_lifecycle as wl
from autokernel.loop_test_support.legacy_cpu_serving_fixtures import FIXTURE_PARENT_WATCH

HTTP_SERVER = FIXTURE_PARENT_WATCH + """
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        request = json.loads(body)
        raw = json.dumps({'content': request['prompt'], 'stop': True, 'server_pid': os.getpid(),
            'tokens': list(range(request['n_predict'])),
            'timings': {'predicted_n': request['n_predict'], 'predicted_per_second': 10.0}}).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""

def observed_measure(template, build_dir, port, **kwargs):
    session = kwargs['observation_session']
    actual_popen = subprocess.Popen
    def popen(_argv, **_kwargs):
        server = actual_popen([sys.executable, '-c', HTTP_SERVER, str(port)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cpus = {int(value) for value in os.environ['AUTOKERNEL_FIXTURE_CPUS'].split(',')}
        os.sched_setaffinity(server.pid, cpus)
        identity = wl.process_identity(server.pid)
        with Path(os.environ['AUTOKERNEL_FIXTURE_PID_LOG']).open('a', encoding='ascii') as stream:
            stream.write(f'{identity.pid} {identity.start_ticks}\n')
        root = Path(os.environ['AUTOKERNEL_FIXTURE_PROC_ROOT']) / str(server.pid)
        (root / 'fd').mkdir(parents=True, exist_ok=True)
        fields = ['0'] * 40
        fields[0], fields[11], fields[12] = 'S', '1', '0'
        fields[19], fields[36] = str(identity.start_ticks), str(min(cpus))
        (root / 'stat').write_text(f'{server.pid} (fixture-http) ' + ' '.join(fields) + '\n')
        (root / 'status').write_text('Cpus_allowed_list:\t' + ','.join(str(value) for value in sorted(cpus))
            + '\nMems_allowed_list:\t0-1\n')
        container = session.context['worker_binding']['container_identity']['path']
        (root / 'cgroup').write_text(f'0::{container}\n')
        (root / 'numa_maps').write_text('00400000 default kernelpagesize_kB=2048 N0=2\n')
        (root / 'smaps_rollup').write_text('Rss: 40 kB\nAnonHugePages: 4 kB\nShmemPmdMapped: 0 kB\nFilePmdMapped: 8 kB\n')
        (root / 'maps').write_text('')
        return server
    class Sampler:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        @property
        def proof(self):
            return {'peak_vram_bytes': 0, 'median_vram_bytes': 0, 'vram_reads': 0,
                'peak_kfd_processes': 0, 'sclk_min_mhz': 0, 'sclk_max_mhz': 0,
                'clock_stable': True, 'samples': 0, 'resident': False}
    with mock.patch.object(serving.subprocess, 'Popen', popen), \
            mock.patch.object(serving.residency, 'Sampler', Sampler), \
            mock.patch.object(serving, 'verify_env_readback', lambda *a, **k: None):
        return serving._measure_once(template, build_dir, port, **kwargs)
'''


_CONTAINED_HTTP_FIXTURE = _CONTAINED_HTTP_FIXTURE.replace(
    "from autokernel.loop_test_support.legacy_cpu_serving_fixtures import FIXTURE_PARENT_WATCH",
    "FIXTURE_PARENT_WATCH = " + repr(_legacy_cpu_serving.FIXTURE_PARENT_WATCH))
