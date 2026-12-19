import importlib.util
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gguf
import numpy as np
import pytest

PATH = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('probe', PATH / 'scripts/analysis/gguf_remote_header_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / 'test.gguf'
    writer = gguf.GGUFWriter(path, 'test')
    writer.add_name('example')
    writer.add_tensor('output.weight', np.ones((32,), dtype=np.float32))
    writer.add_tensor('blk.0.nextn.weight', np.ones((32,), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path.read_bytes()


@pytest.fixture
def serve(model):
    state = {'mode': 'ok', 'requests': 0, 'body': model}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            state['requests'] += 1
            mode = state['mode']
            start, end = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', self.headers['Range']).groups())
            end = min(end, len(state['body']) - 1)
            body = state['body'][start:end + 1]
            self.send_response(200 if mode == '200' else 206)
            if mode != 'missing':
                a = start + (mode == 'start')
                b = end + (mode == 'end')
                total = len(state['body']) + (mode == 'total' and state['requests'] > 1)
                self.send_header('Content-Range', f'bytes {a}-{b}/{total}')
            self.send_header('ETag', 'changed' if mode == 'etag' and state['requests'] > 1 else 'initial')
            if mode == 'oversize':
                body += b'x'
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}/model', state
    server.shutdown()
    server.server_close()
    thread.join()


def fetch(url, **kwargs):
    return probe.fetch_gguf_header_via_range(url, allow_localhost=True, chunk_bytes=64, **kwargs)


def test_inventory(serve):
    url, state = serve
    header, total, fetched = fetch(url)
    result = probe.inspect_gguf_header_bytes(header, total, fetched)
    assert state['requests'] > 1
    assert result['critical_tensors']['output.weight'] == 'F32'
    assert result['quant_mix']['F32']['tensor_count'] == 1
    assert result['quant_mix']['F16']['element_count'] == 32
    assert result['quant_mix']['F32']['byte_share'] == round(2 / 3, 6)
    assert result['mtp_info']['tensors'] == [{'name': 'blk.0.nextn.weight', 'quant_type': 'F16'}]


@pytest.mark.parametrize('mode', ['200', 'missing', 'start', 'end', 'total', 'etag', 'oversize'])
def test_bad_range(serve, mode):
    url, state = serve
    state['mode'] = mode
    with pytest.raises(probe.RangeValidationError):
        fetch(url)


def test_bad_header_and_cap(serve):
    url, state = serve
    state['body'] = b'BAD!' + state['body'][4:]
    with pytest.raises(ValueError, match='magic'):
        fetch(url)
    with pytest.raises(ValueError):
        probe.fetch_gguf_header_via_range('file:///tmp/x')
    state['body'] = b'GGUF' + state['body'][4:]
    with pytest.raises(ValueError, match='cap'):
        fetch(url, max_header_bytes=64)


def test_receipts():
    base = PATH / 'data/s2-dec19-intake-20261219/QUANT-REMOTE-GGUF-HEADER-PROBE-1'
    j = base.with_suffix('.json').read_text()
    m = base.with_suffix('.md').read_text()
    assert not re.search(r'\d{12,19}', j + m)
    results = json.loads(j)['results']
    assert len(results) == 2
    assert all(r['n_tensors'] and r['quant_mix'] for r in results)
    assert results[1]['mtp_info']['tensor_count'] == 6
    assert results[1]['critical_tensors']['output.weight']


def test_duplicate_and_corrupt_header(model):
    marker = b'blk.0.nextn.weight'
    replacement = b'output.weight'
    duplicate = model.replace(marker, replacement + b' ' * (len(marker) - len(replacement)), 1)
    duplicate = duplicate.replace(b'output.weight ', b'output.weight\x00', 1)
    # Construct duplicate names without changing subsequent binary offsets.
    offset = model.index(marker)
    encoded_length = (len(replacement)).to_bytes(8, 'little')
    duplicate = model[:offset - 8] + encoded_length + replacement + model[offset + len(marker):]
    class Local:
        buffer = duplicate
        def __call__(self, need):
            if need > len(self.buffer):
                raise ValueError('truncated')
    with pytest.raises(ValueError, match='Duplicate'):
        probe._scan(Local())
    with pytest.raises(ValueError):
        probe.inspect_gguf_header_bytes(model[:25], len(model))
