"""Model-resident Parakeet transcription server."""
import argparse
import ctypes as C
import hashlib
import io
import json
import logging
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_LIB_DIR = Path("/mnt/raid0/llm/kernels/production/stt")
DEFAULT_MODEL = Path("/mnt/raid0/llm/models/ggml-parakeet-tdt-0.6b-v3-f16.bin")
SAMPLE_RATE = 16000
MAX_BODY = 32 * 1024 * 1024
MAX_AUDIO_SECONDS = 300
MAX_SAMPLES = MAX_AUDIO_SECONDS * SAMPLE_RATE
POST_PATHS = ("/inference", "/v1/audio/transcriptions")
LOG = logging.getLogger(__name__)


class ParakeetContext(C.Structure):
    pass


class ParakeetState(C.Structure):
    pass


class ParakeetTokenData(C.Structure):
    pass


ContextPtr = C.POINTER(ParakeetContext)
StatePtr = C.POINTER(ParakeetState)
FloatPtr = C.POINTER(C.c_float)
SegmentCallback = C.CFUNCTYPE(None, ContextPtr, StatePtr, C.c_int, C.c_void_p)
TokenCallback = C.CFUNCTYPE(
    None, ContextPtr, StatePtr, C.POINTER(ParakeetTokenData), C.c_void_p
)
EncoderCallback = C.CFUNCTYPE(C.c_bool, ContextPtr, StatePtr, C.c_void_p)
AbortCallback = C.CFUNCTYPE(C.c_bool, C.c_void_p)


class ParakeetContextParams(C.Structure):
    _fields_ = [("use_gpu", C.c_bool), ("gpu_device", C.c_int)]


class ParakeetFullParams(C.Structure):
    _fields_ = [
        ("strategy", C.c_uint),
        ("n_threads", C.c_int),
        ("offset_ms", C.c_int),
        ("duration_ms", C.c_int),
        ("no_context", C.c_bool),
        ("audio_ctx", C.c_int),
        ("new_segment_callback", SegmentCallback),
        ("new_segment_callback_user_data", C.c_void_p),
        ("new_token_callback", TokenCallback),
        ("new_token_callback_user_data", C.c_void_p),
        ("progress_callback", SegmentCallback),
        ("progress_callback_user_data", C.c_void_p),
        ("encoder_begin_callback", EncoderCallback),
        ("encoder_begin_callback_user_data", C.c_void_p),
        ("abort_callback", AbortCallback),
        ("abort_callback_user_data", C.c_void_p),
    ]


def bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function


def bind_parakeet(library):
    bind(library, "parakeet_version", C.c_char_p)
    bind(library, "parakeet_context_default_params", ParakeetContextParams)
    bind(library, "parakeet_full_default_params", ParakeetFullParams, C.c_uint)
    bind(library, "parakeet_init_from_file_with_params", ContextPtr,
         C.c_char_p, ParakeetContextParams)
    bind(library, "parakeet_full", C.c_int, ContextPtr, ParakeetFullParams,
         FloatPtr, C.c_int)
    bind(library, "parakeet_free", None, ContextPtr)
    bind(library, "parakeet_n_audio_ctx", C.c_int, ContextPtr)
    bind(library, "parakeet_n_len", C.c_int, ContextPtr)
    bind(library, "parakeet_full_n_segments", C.c_int, ContextPtr)
    bind(library, "parakeet_full_get_segment_text", C.c_char_p, ContextPtr, C.c_int)
    bind(library, "parakeet_full_get_segment_t0", C.c_int64, ContextPtr, C.c_int)
    bind(library, "parakeet_full_get_segment_t1", C.c_int64, ContextPtr, C.c_int)
    return library


def properties(model_path, model_sha256, use_gpu, gpu_device, n_threads, version):
    return {
        "engine": "parakeet-tdt-0.6b-v3-f16",
        "model_path": os.fspath(model_path),
        "model_sha256": model_sha256,
        "use_gpu": use_gpu,
        "gpu_device": gpu_device,
        "n_threads": n_threads,
        "parakeet_version": version,
        "endpoints": ["/health", *POST_PATHS],
    }


class ParakeetEngine:
    def __init__(self, model_path, lib_dir, use_gpu, gpu_device, n_threads):
        with open(model_path, "rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        self._lock = threading.Lock()
        names = ("libggml-base.so", "libggml-cpu.so", "libggml-hip.so",
                 "libggml.so", "libparakeet.so.1.9.1")
        self._libraries = [
            C.CDLL(str(Path(lib_dir).resolve() / name), mode=C.RTLD_GLOBAL)
            for name in names
        ]
        bind(self._libraries[-2], "ggml_backend_load_all", None)()
        self._lib = lib = bind_parakeet(self._libraries[-1])
        version = lib.parakeet_version().decode("utf-8")
        self.properties = properties(model_path, digest, use_gpu, gpu_device, n_threads, version)
        self._params = lib.parakeet_full_default_params(0)
        self._params.n_threads = n_threads
        self._params.no_context = True
        params = lib.parakeet_context_default_params()
        params.use_gpu = use_gpu
        params.gpu_device = gpu_device
        self._ctx = lib.parakeet_init_from_file_with_params(os.fsencode(model_path), params)
        if not self._ctx:
            raise RuntimeError(f"Could not load model {model_path}")

    def transcribe(self, pcm):
        samples = (C.c_float * len(pcm)).from_buffer(pcm)
        lib = self._lib
        with self._lock:
            ctx = self._ctx
            if not ctx:
                raise RuntimeError("Engine is closed")
            start = time.perf_counter()
            result = lib.parakeet_full(ctx, self._params, samples, len(pcm))
            inference_ms = (time.perf_counter() - start) * 1000
            if result:
                raise RuntimeError(f"parakeet_full failed with code {result}")
            # The dynamic path in parakeet_full reports encoder frames (8x mel hop).
            hop_seconds = 0.08 if lib.parakeet_n_len(ctx) > lib.parakeet_n_audio_ctx(ctx) else 0.01
            segments = [
                {
                    "id": index,
                    "start": lib.parakeet_full_get_segment_t0(ctx, index) * hop_seconds,
                    "end": lib.parakeet_full_get_segment_t1(ctx, index) * hop_seconds,
                    "text": (lib.parakeet_full_get_segment_text(ctx, index) or b"")
                    .decode("utf-8", errors="replace").strip(),
                }
                for index in range(lib.parakeet_full_n_segments(ctx))
            ]
        return segments, inference_ms

    def close(self):
        with self._lock:
            if self._ctx:
                self._lib.parakeet_free(self._ctx)
                self._ctx = None


class MockEngine:
    def __init__(self, model_path=DEFAULT_MODEL, gpu_device=0, n_threads=1):
        self.properties = properties(model_path, None, False, gpu_device, n_threads, "mock")

    def transcribe(self, pcm):
        return [{"id": 0, "start": 0.0, "end": len(pcm) / SAMPLE_RATE,
                 "text": "Mock transcription."}], 0.0

    def close(self):
        pass


class InvalidAudio(ValueError):
    pass


class UnsupportedWave(Exception):
    pass


def multipart_fields(content_type, body):
    # Parse MIME headers only, preserving the original octets in each payload.
    parser = BytesParser(policy=policy.default)
    message = parser.parsebytes(b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n")
    boundary = message.get_boundary()
    if message.get_content_type() != "multipart/form-data" or not boundary:
        raise ValueError("Expected multipart/form-data with a boundary")
    if not re.fullmatch(r"[a-zA-Z0-9'()+_,./:=? -]{1,70}", boundary) or boundary.endswith(" "):
        raise ValueError("Invalid multipart boundary")
    delimiter = re.compile(
        rb"(?:\A|\r\n)--" + re.escape(boundary.encode("ascii"))
        + rb"(?P<close>--)?[ \t]*(?:\r\n|\Z)"
    )
    marker = delimiter.search(body)
    fields = {}
    while marker and not marker["close"]:
        next_marker = delimiter.search(body, marker.end())
        if next_marker is None:
            break
        header_end = body.find(b"\r\n\r\n", marker.end(), next_marker.start() + 2)
        if header_end < 0 or header_end - marker.end() > 16384:
            raise ValueError("Invalid multipart part headers")
        headers = parser.parsebytes(body[marker.end():header_end])
        if headers.get_content_disposition() != "form-data":
            raise ValueError("Expected a form-data part")
        name = headers.get_param("name", header="content-disposition")
        if name in ("file", "language", "response_format"):
            if name in fields:
                raise ValueError(f"Duplicate form field: {name}")
            fields[name] = body[header_end + 4:next_marker.start()]
        marker = next_marker
    if marker is None or not marker["close"]:
        raise ValueError("Incomplete multipart body")
    return fields


def float_wave(data):
    """Read IEEE float WAV, which the stdlib wave module does not support."""
    fmt = payload = None
    end = struct.unpack_from("<I", data, 4)[0] + 8
    if end > len(data):
        raise InvalidAudio("Truncated WAV")
    pos = 12
    while pos + 8 <= end:
        kind, size = struct.unpack_from("<4sI", data, pos)
        pos += 8
        if pos + size > end:
            raise InvalidAudio("Truncated WAV chunk")
        if kind == b"fmt ":
            fmt = data[pos:pos + min(size, 40)]
        elif kind == b"data":
            payload = memoryview(data)[pos:pos + size]
        if fmt is not None and payload is not None:
            break
        pos += size + (size & 1)
    if fmt is None or payload is None or len(fmt) < 16:
        raise InvalidAudio("Invalid WAV headers")
    codec, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if codec == 0xFFFE and fmt[26:40] == bytes.fromhex("000000001000800000aa00389b71"):
        codec = int.from_bytes(fmt[24:26], "little")
    if codec != 3 or bits not in (32, 64):
        raise UnsupportedWave
    if not channels or not rate or align != channels * (bits // 8) or len(payload) % align:
        raise InvalidAudio("Invalid float WAV format")
    return channels, rate, bits // 8, payload, True


def native_values(typecode, raw):
    values = array(typecode)
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def normalize_float(value):
    if not math.isfinite(value):
        raise InvalidAudio("Audio contains non-finite samples")
    return max(-1.0, min(1.0, value))


def decode_wav(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels, width, rate, frames, _, _ = wav.getparams()
            if not rate:
                raise InvalidAudio("Invalid WAV sample rate")
            if channels not in (1, 2) or width not in (2, 3, 4):
                raise UnsupportedWave
            raw = wav.readframes(frames)
            if len(raw) != frames * channels * width:
                raise InvalidAudio("Truncated WAV samples")
            # wave returns PCM samples in native byte order.
            floating = False
    except wave.Error:
        channels, rate, width, raw, floating = float_wave(data)
    except EOFError as exc:
        raise InvalidAudio("Truncated WAV") from exc

    if channels not in (1, 2):
        raise UnsupportedWave
    frames = len(raw) // (channels * width)
    if not frames:
        raise InvalidAudio("Audio is empty")
    count = max(1, (frames * SAMPLE_RATE + rate // 2) // rate)
    if count > MAX_SAMPLES:
        raise InvalidAudio(f"Audio exceeds {MAX_AUDIO_SECONDS} seconds")

    if floating:
        values = native_values("f" if width == 4 else "d", raw)
        if channels == 1:
            return resample(array("f", map(normalize_float, values)), rate, count)
        mono = array("f", (
            (normalize_float(left) + normalize_float(right)) * 0.5
            for left, right in zip(values[::2], values[1::2])
        ))
        return resample(mono, rate, count)
    if width == 3:
        values = (int.from_bytes(raw[i:i + 3], sys.byteorder, signed=True)
                  for i in range(0, len(raw), 3))
    else:
        values = array("h" if width == 2 else "i")
        values.frombytes(raw)
    scale = 2 ** (1 - 8 * width)
    if channels == 2:
        pairs = iter(values)
        mono = array("f", ((left + right) * (scale * 0.5)
                           for left, right in zip(pairs, pairs)))
    else:
        mono = array("f", (value * scale for value in values))
    return resample(mono, rate, count)


def resample(mono, rate, count):
    if rate == SAMPLE_RATE:
        return mono
    # Hold the last sample if an upsampled position falls beyond the input grid.
    last = len(mono) - 1
    result = array("f")
    for index in range(count):
        left, fraction = divmod(index * rate, SAMPLE_RATE)
        first = mono[min(left, last)]
        second = mono[min(left + 1, last)]
        result.append(first + (second - first) * (fraction / SAMPLE_RATE))
    return result


def decode_audio(data):
    if not data:
        raise InvalidAudio("Audio is empty")
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            return decode_wav(data)
        except UnsupportedWave:
            pass
    # ISO BMFF files may put their sample index after the audio data.
    input_options = (
        ["-protocol_whitelist", "cache,pipe", "-read_ahead_limit", "-1", "-i", "cache:pipe:0"]
        if data[4:8] == b"ftyp" else ["-protocol_whitelist", "pipe", "-i", "pipe:0"]
    )
    try:
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *input_options,
             "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-t", str(MAX_AUDIO_SECONDS + 1), "-f", "f32le", "pipe:1"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=30, check=True,
        ).stdout
    except FileNotFoundError as exc:
        raise InvalidAudio("Unsupported or invalid audio (ffmpeg is unavailable)") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise InvalidAudio("Could not decode audio") from exc
    if not decoded or len(decoded) % 4:
        raise InvalidAudio("Invalid or empty decoded audio")
    if len(decoded) // 4 > MAX_SAMPLES:
        raise InvalidAudio(f"Audio exceeds {MAX_AUDIO_SECONDS} seconds")
    return array("f", map(normalize_float, native_values("f", decoded)))


class TranscriptionServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, address, engine):
        self.engine = engine
        super().__init__(address, TranscriptionHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(30)
        return connection, address


class TranscriptionHandler(BaseHTTPRequestHandler):
    def send_payload(self, status, payload, content_type="application/json"):
        if content_type == "application/json":
            payload = json.dumps(payload, ensure_ascii=False)
        data = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/health":
            self.send_payload(200, {"status": "ok"})
        elif path in ("/props", "/info"):
            self.send_payload(200, self.server.engine.properties)
        else:
            self.send_payload(404, {"error": "Not found"})

    def do_POST(self):
        if self.path.partition("?")[0] not in POST_PATHS:
            self.send_payload(404, {"error": "Not found"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
            self.send_payload(400, {"error": "Expected a single Content-Length"})
            return
        length = lengths[0].strip()
        if not re.fullmatch(r"[0-9]+", length):
            self.send_payload(400, {"error": "Invalid Content-Length"})
            return
        length = length.lstrip("0") or "0"
        if len(length) > len(str(MAX_BODY)) or int(length) > MAX_BODY:
            self.send_payload(413, {"error": "Request exceeds 32 MiB"})
            return
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ValueError("Incomplete request body")
            fields = multipart_fields(self.headers.get("Content-Type", ""), body)
            response_format = fields.get("response_format", b"json").decode("utf-8").strip()
            if response_format not in ("json", "verbose_json", "text"):
                raise ValueError("Unsupported response_format")
            language = fields.get("language", b"auto").decode("utf-8").strip() or "auto"
            if "file" not in fields:
                raise ValueError("Missing file field")
            pcm = decode_audio(fields["file"])
        except TimeoutError:
            self.send_payload(408, {"error": "Request body timed out"})
            return
        except ValueError as exc:
            self.send_payload(400, {"error": str(exc)})
            return

        try:
            segments, inference_ms = self.server.engine.transcribe(pcm)
        except Exception:
            LOG.exception("Transcription failed")
            self.send_payload(500, {"error": "Transcription failed"})
            return

        text = " ".join(segment["text"].strip() for segment in segments if segment["text"].strip())
        if response_format == "text":
            self.send_payload(200, text, "text/plain; charset=utf-8")
        elif response_format == "verbose_json":
            duration = len(pcm) / SAMPLE_RATE
            self.send_payload(200, {
                "text": text, "language": language, "duration": duration,
                "inference_ms": inference_ms, "rtf": inference_ms / (1000 * duration),
                "segments": segments,
            })
        else:
            self.send_payload(200, {"text": text})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--lib-dir", type=Path, default=DEFAULT_LIB_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--n-threads", type=int, default=min(4, len(os.sched_getaffinity(0))))
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--mock-engine", action="store_true")
    args = parser.parse_args()
    if args.n_threads < 1 or args.gpu_device < 0:
        parser.error("--n-threads must be positive and --gpu-device must be nonnegative")
    logging.basicConfig(level=logging.INFO)

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.mock_engine:
            engine = MockEngine(args.model, args.gpu_device, args.n_threads)
        else:
            engine = ParakeetEngine(
                args.model, args.lib_dir, not args.no_gpu, args.gpu_device, args.n_threads
            )
        try:
            with TranscriptionServer((args.host, args.port), engine) as server:
                LOG.info("Listening on %s:%d", *server.server_address)
                server.serve_forever()
        finally:
            engine.close()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
