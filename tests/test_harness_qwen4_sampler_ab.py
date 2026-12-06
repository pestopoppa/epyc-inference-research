import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("sampler", Path(__file__).parents[1] / "scripts/benchmark/harness_qwen4_sampler_ab.py")
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)


def test_arms():
    assert {(a['temperature'], a['min_p']) for a in sampler.ARMS.values()} == {(t, p) for t in (1.0, .6, .2) for p in (0., .1)}
    assert all(a['top_p'] == .95 and a['top_k'] == 20 for a in sampler.ARMS.values())
    assert sampler.LANE_REFERENCE['temperature'] == .3


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        records = []
        status = 200

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.records.append(body)
            self.send_response(self.status)
            self.end_headers()
            self.wfile.write(b'template error' if self.status != 200 else b'ok')

        def log_message(self, *args):
            pass

    http = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{http.server_port}', Handler
    http.shutdown()
    thread.join()
    http.server_close()


def test_tap(server):
    url, handler = server
    expected = sampler.ARMS[sampler.OFFICIAL]
    for i in range(10):
        sampler.post(url, {**expected, 'temperature': .2 if i == 5 else 1.0})
    tap = sampler.tap_check(handler.records, expected)
    assert not tap['matches'] and tap['turns'][5]['temperature'] == .2
    assert len(tap['turns']) == 10
    with pytest.raises(ValueError):
        sampler.tap_check(handler.records[:9], expected)


@pytest.mark.parametrize('status', [200, 400, 500])
def test_probe(server, status):
    url, handler = server
    handler.status = status
    result = sampler.reasoning_off_probe(url, 'model')
    assert result['http_status'] == status
    assert result['response_text'] == ('ok' if status == 200 else 'template error')
    assert result['wall_s'] >= 0
    assert handler.records[0]['chat_template_kwargs'] == {'enable_thinking': False}


def screen_rows():
    return [{'arm': arm, 'task_id': str(i), 'wall_s': 601 if arm == 't0.2_p0.0' and i < 5 else 1,
             'output_tokens': 1} for arm in sampler.ARMS for i in range(48)]


def test_screen():
    assert not sampler.is_hang({'wall_s': 600, 'output_tokens': 30000})
    assert sampler.is_hang({'wall_s': 600.01, 'output_tokens': 1})
    assert sampler.is_hang({'wall_s': 1, 'output_tokens': 30001})
    result = sampler.screen(screen_rows())
    assert result['dropped_arms'] == ['t0.2_p0.0']
    assert result['arms']['t0.2_p0.0']['denominator'] == 48


def test_receipt_and_futility():
    screened = sampler.screen(screen_rows())
    rows = [{'arm': arm, 'task_id': f'{i:03}', 'attempt': attempt,
             'resolved': i < 50, 'wall_s': 2, 'output_tokens': 10}
            for arm in screened['surviving_arms'] for i in range(100) for attempt in range(3)]
    receipt = sampler.score(rows, screened, {'matches': True}, {'http_status': 200}, tasks=100)
    assert receipt['schema'] == 'harness-qwen4-sampler-ab.v1'
    assert receipt['kept_official_default']
    assert 't1.0_p0.1' in receipt['futility_dropped_arms']
    assert receipt['arm_results'][sampler.OFFICIAL]['paired_ci_95'] == [0, 0]
    assert json.loads(json.dumps(receipt))['selected_default_sampler']['min_p'] == 0
    assert sampler.paired_ci({'a': 1, 'b': 1}, {'a': 0, 'b': 0}) == [1, 1]
