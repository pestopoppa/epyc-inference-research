#!/usr/bin/env python3
"""Bounded, validated remote GGUF metadata inventory."""
import argparse
import ipaddress
import json
import re
import socket
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import gguf
except ImportError:
    sys.path.insert(0, '/mnt/raid0/llm/llama.cpp/gguf-py')
    import gguf


class RangeValidationError(ValueError):
    """The server did not honor the requested byte range."""


def _safe_url(url, allow_localhost):
    p = urllib.parse.urlsplit(url)
    if not p.hostname or p.username or p.password:
        raise ValueError('Invalid URL host or credentials')
    if p.scheme != 'https' and not (allow_localhost and p.scheme == 'http' and p.hostname in ('localhost', '127.0.0.1')):
        raise ValueError('Disallowed URL scheme or host')
    for result in socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == 'https' else 80), type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(result[4][0])
        if not ip.is_global and not (allow_localhost and ip.is_loopback):
            raise ValueError('Disallowed non-public address')


class _Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow):
        self.allow = allow

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _safe_url(newurl, self.allow)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Scanner:
    def __init__(self, fetch):
        self.fetch = fetch
        self.pos = 0

    def take(self, n):
        if n < 0:
            raise ValueError('Invalid length')
        self.fetch(self.pos + n)
        result = bytes(self.fetch.buffer[self.pos:self.pos + n])
        self.pos += n
        return result

    def num(self, fmt):
        return struct.unpack('<' + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.num('Q')
        if n > 65536:
            raise ValueError('String too long')
        return self.take(n)

    def value(self, kind, depth=0):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind in sizes:
            self.take(sizes[kind])
        elif kind == 8:
            self.string()
        elif kind == 9:
            if depth >= 8:
                raise ValueError('Array nesting too deep')
            subtype, count = self.num('I'), self.num('Q')
            if count > 1000000:
                raise ValueError('Array too large')
            if subtype in sizes:
                self.take(sizes[subtype] * count)
            else:
                for _ in range(count):
                    self.value(subtype, depth + 1)
        else:
            raise ValueError('Unknown metadata type')


def _scan(fetch):
    s = _Scanner(fetch)
    if s.take(4) != b'GGUF':
        raise ValueError('Invalid GGUF magic')
    version, nt, nk = s.num('I'), s.num('Q'), s.num('Q')
    if version not in (2, 3) or nt > 100000 or nk > 100000:
        raise ValueError('Unsupported version or excessive counts')
    for _ in range(nk):
        s.string().decode('utf-8')
        s.value(s.num('I'))
    names = set()
    for _ in range(nt):
        name = s.string().decode('utf-8')
        if name in names:
            raise ValueError('Duplicate tensor name')
        names.add(name)
        dims = s.num('I')
        if not 1 <= dims <= 4:
            raise ValueError('Invalid tensor dimensions')
        s.take(8 * dims)
        typ = s.num('I')
        try:
            if gguf.GGMLQuantizationType(typ) not in gguf.GGML_QUANT_SIZES:
                raise ValueError('Unknown quant type')
        except ValueError as exc:
            raise ValueError('Unknown quant type') from exc
        s.take(8)
    return s.pos


def fetch_gguf_header_via_range(url, max_header_bytes=16 * 1024 * 1024, chunk_bytes=262144, allow_localhost=False):
    if max_header_bytes < 24 or chunk_bytes < 1:
        raise ValueError('Invalid byte limit')
    _safe_url(url, allow_localhost)
    opener = urllib.request.build_opener(_Redirect(allow_localhost))

    class Fetch:
        buffer = bytearray()
        total = None
        etag = None

        def __call__(self, need):
            if need > max_header_bytes:
                raise ValueError('Header exceeds byte cap')
            while len(self.buffer) < need:
                start = len(self.buffer)
                end = min(start + chunk_bytes, max_header_bytes) - 1
                headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
                if self.etag:
                    headers['If-Range'] = self.etag
                try:
                    response = opener.open(urllib.request.Request(url, headers=headers), timeout=30)
                except urllib.error.HTTPError as exc:
                    raise RangeValidationError(f'HTTP status {exc.code}') from exc
                with response:
                    if response.status != 206:
                        raise RangeValidationError(f'HTTP status {response.status}')
                    if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                        raise RangeValidationError('Encoded response')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match:
                        raise RangeValidationError('Invalid Content-Range')
                    a, b, total = map(int, match.groups())
                    if a != start or b < a or b > end or total <= b or (self.total is not None and total != self.total):
                        raise RangeValidationError('Inconsistent Content-Range')
                    etag = response.headers.get('ETag')
                    if self.etag is not None and etag != self.etag:
                        raise RangeValidationError('ETag changed')
                    if self.total is None:
                        self.total, self.etag = total, etag
                    expected = b - a + 1
                    received = 0
                    while True:
                        block = response.read(min(65536, expected - received + 1))
                        if not block:
                            break
                        received += len(block)
                        if received > expected or len(self.buffer) + len(block) > max_header_bytes:
                            raise RangeValidationError('Range body too large')
                        self.buffer.extend(block)
                    if received != expected:
                        raise RangeValidationError('Truncated range body')
                    if len(self.buffer) < need and len(self.buffer) >= total:
                        raise ValueError('Truncated GGUF header')

    fetch = Fetch()
    end = _scan(fetch)
    return bytes(fetch.buffer[:end]), fetch.total, len(fetch.buffer)


def inspect_gguf_header_bytes(header, file_total_bytes, header_bytes_fetched=None):
    class MemoryFetch:
        buffer = header
        def __call__(self, need):
            if need > len(self.buffer):
                raise ValueError('Truncated GGUF header')
    if _scan(MemoryFetch()) != len(header):
        raise ValueError('Unexpected trailing header bytes')

    class HeaderReader(gguf.GGUFReader):
        def _build_tensors(self, start_offs, fields):
            self.inventory_fields = fields

    with tempfile.NamedTemporaryFile() as f:
        f.write(header)
        f.flush()
        reader = HeaderReader(f.name)
        def field(name):
            item = reader.fields.get(name)
            return item.contents() if item is not None else None
        mix = {}
        critical = {name: None for name in ('output.weight', 'token_embd.weight', 'output_norm.weight')}
        mtp = []
        for entry in reader.inventory_fields:
            _, name, _, dims, raw_type, _ = entry.parts
            name = bytes(name).decode('utf-8')
            typ = gguf.GGMLQuantizationType(int(raw_type[0]))
            elements = 1
            for dim in dims:
                elements *= int(dim)
            block, size = gguf.GGML_QUANT_SIZES[typ]
            if elements % block:
                raise ValueError('Invalid tensor block size')
            item = mix.setdefault(typ.name, {'tensor_count': 0, 'element_count': 0, '_bytes': 0})
            item['tensor_count'] += 1
            item['element_count'] += elements
            item['_bytes'] += elements // block * size
            if name in critical:
                critical[name] = typ.name
            if 'nextn' in name.lower() or 'mtp' in name.lower():
                mtp.append({'name': name, 'quant_type': typ.name})
        total = sum(v['_bytes'] for v in mix.values())
        for item in mix.values():
            item['byte_share'] = round(item.pop('_bytes') / total, 6) if total else 0
        nextn = {k: v.contents() for k, v in reader.fields.items() if k.endswith('n_layer_nextn')}
        result = {'architecture': field('general.architecture'), 'general_name': field('general.name'),
                  'gguf_version': int(reader.fields['GGUF.version'].contents()),
                  'file_total_mb': round(file_total_bytes / 1024**2, 6),
                  'file_total_gb': round(file_total_bytes / 1024**3, 6),
                  'header_bytes_fetched': header_bytes_fetched if header_bytes_fetched is not None else len(header),
                  'n_tensors': len(reader.inventory_fields), 'quant_mix': mix,
                  'critical_tensors': critical, 'mtp_info': {'has_mtp': bool(mtp or nextn),
                  'n_layer_nextn': nextn, 'tensor_count': len(mtp), 'tensors': mtp}}
        if file_total_bytes < 10**10:
            result['file_total_bytes'] = file_total_bytes
        return result


URLS = ['https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf',
        'https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-Q4_K_M-v2.gguf']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', action='append')
    p.add_argument('--max-header-bytes', type=int, default=16 * 1024 * 1024)
    p.add_argument('--chunk-bytes', type=int, default=262144)
    p.add_argument('--allow-localhost', action='store_true')
    p.add_argument('--output-json')
    p.add_argument('--output-md')
    args = p.parse_args()
    results = []
    for url in args.url or URLS:
        header, total, fetched = fetch_gguf_header_via_range(url, args.max_header_bytes, args.chunk_bytes, args.allow_localhost)
        results.append({'url': url, **inspect_gguf_header_bytes(header, total, fetched)})
    data = {'schema': 'gguf_remote_header_probe.v1', 'results': results}
    rendered = json.dumps(data, indent=2, allow_nan=False) + '\n'
    if re.search(r'\d{12,19}', rendered):
        raise ValueError('Output contains a prohibited digit run')
    if args.output_json:
        Path(args.output_json).write_text(rendered)
    else:
        print(rendered, end='')
    if args.output_md:
        md = '# Remote GGUF header probe\n\n' + '\n'.join(
            f"- {r['url']}: {r['n_tensors']} tensors; fetched {r['header_bytes_fetched']} bytes; "
            f"output.weight: {r['critical_tensors']['output.weight']}; MTP tensors: {r['mtp_info']['tensor_count']}."
            for r in results) + '\n'
        if re.search(r'\d{12,19}', md):
            raise ValueError('Output contains a prohibited digit run')
        Path(args.output_md).write_text(md)


if __name__ == '__main__':
    main()
