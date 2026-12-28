import ctypes as C
import hashlib
import http.client
import io
import json
import struct
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import parakeet_server as server


def test_context_abi():
    assert (C.sizeof(server.ParakeetContextParams), C.alignment(server.ParakeetContextParams)) == (8, 4)
    assert server.ParakeetContextParams._fields_ == [
        ("use_gpu", C.c_bool), ("gpu_device", C.c_int),
    ]
    assert server.ParakeetContextParams.use_gpu.offset == 0
    assert server.ParakeetContextParams.gpu_device.offset == 4


def test_full_abi():
    params = server.ParakeetFullParams
    assert C.sizeof(C.c_void_p) == 8
    assert (C.sizeof(params), C.alignment(params)) == (104, 8)
    expected = [
        ("strategy", C.c_uint, 0), ("n_threads", C.c_int, 4),
        ("offset_ms", C.c_int, 8), ("duration_ms", C.c_int, 12),
        ("no_context", C.c_bool, 16), ("audio_ctx", C.c_int, 20),
        ("new_segment_callback", server.SegmentCallback, 24),
        ("new_segment_callback_user_data", C.c_void_p, 32),
        ("new_token_callback", server.TokenCallback, 40),
        ("new_token_callback_user_data", C.c_void_p, 48),
        ("progress_callback", server.SegmentCallback, 56),
        ("progress_callback_user_data", C.c_void_p, 64),
        ("encoder_begin_callback", server.EncoderCallback, 72),
        ("encoder_begin_callback_user_data", C.c_void_p, 80),
        ("abort_callback", server.AbortCallback, 88),
        ("abort_callback_user_data", C.c_void_p, 96),
    ]
    assert [(name, kind, getattr(params, name).offset)
            for name, kind in params._fields_] == expected


def wav_bytes(samples, channels=1, rate=16000, width=2):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        raw = b"".join(sample.to_bytes(width, "little", signed=True) for sample in samples)
        wav.writeframes(raw)
    return out.getvalue()


@pytest.mark.parametrize("width", [2, 3, 4])
def test_native_mono_pcm(width, monkeypatch):
    process = Mock(side_effect=AssertionError("PCM WAV should decode in process"))
    monkeypatch.setattr(server.subprocess, "run", process)
    peak = 1 << (width * 8 - 1)
    pcm = server.decode_audio(wav_bytes([-peak, peak // 2, 0, -peak // 2], width=width))
    assert pcm.typecode == "f"
    assert pcm.tolist() == [-1, 0.5, 0, -0.5]


def test_stereo_resample():
    audio = wav_bytes([16384, 0, 0, 0, 0, 0, -32768, 0, 0, 0, 0, 0],
                      channels=2, rate=48000)
    assert server.decode_audio(audio).tolist() == [0.25, -0.5]
    assert server.decode_audio(wav_bytes([0, 16384], rate=8000)).tolist() == [
        0, 0.25, 0.5, 0.5,
    ]


def test_float_wav():
    fmt = struct.pack("<HHIIHH", 3, 2, 16000, 128000, 8, 32)
    raw = struct.pack("<4f", 0.75, -0.25, 2.0, 0.0)
    chunks = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<I", len(raw)) + raw
    audio = b"RIFF" + struct.pack("<I", len(chunks)) + chunks
    assert server.decode_audio(audio).tolist() == [0.25, 0.5]


def test_ffmpeg_fallback(monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout=struct.pack("<2f", -0.5, 1.2)))
    monkeypatch.setattr(server.subprocess, "run", run)
    assert server.decode_audio(b"OggS").tolist() == [-0.5, 1.0]
    command = run.call_args.args[0]
    assert command[0] == "ffmpeg"
    assert command[-3:] == ["-f", "f32le", "pipe:1"]
    assert run.call_args.kwargs["input"] == b"OggS"
    assert run.call_args.kwargs["timeout"] > 0


BOUNDARY = "my-audio-boundary"
CONTENT_TYPE = f'multipart/form-data; boundary="{BOUNDARY}"'


def multipart(audio, **fields):
    body = bytearray()
    for name, value in {"file": audio, **fields}.items():
        body.extend(f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"'.encode())
        if name == "file":
            body.extend(b'; filename="sample.wav"\r\nContent-Type: audio/wav')
        body.extend(b"\r\n\r\n" + value + b"\r\n")
    body.extend(f"--{BOUNDARY}--\r\n".encode())
    return bytes(body)


def test_multipart_preserves_binary():
    marker_like = b"\r\n--my-audio-boundary-not-a-delimiter\r\n\xff"
    if len(marker_like) % 2:
        marker_like += b"\x00"
    pcm = [item[0] for item in struct.iter_unpack("<h", marker_like + b"\r\n")]
    audio = wav_bytes(pcm)
    assert server.multipart_fields(
        CONTENT_TYPE, multipart(audio, language=b"it", vad=b"true",
                                vad_threshold=b"0.3", temperature=b"0")
    ) == {"file": audio, "language": b"it"}
    with pytest.raises(ValueError, match="Incomplete"):
        server.multipart_fields(CONTENT_TYPE, multipart(audio)[:-8])


@pytest.fixture
def serve():
    instances = []

    def start(engine):
        httpd = server.TranscriptionServer(("127.0.0.1", 0), engine)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        instances.append((httpd, thread, engine))
        return httpd.server_address

    yield start
    for httpd, thread, engine in instances:
        httpd.shutdown()
        thread.join()
        httpd.server_close()
        engine.close()


@pytest.fixture
def address(serve):
    return serve(server.MockEngine())


def request(address, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(*address, timeout=5)
    try:
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        connection.close()


def post(address, path, audio, **fields):
    return request(address, "POST", path, multipart(audio, **fields),
                   {"Content-Type": CONTENT_TYPE})


def test_health_and_properties(address):
    assert request(address, "GET", "/health") == (200, "application/json", b'{"status": "ok"}')
    for path in ("/props", "/info"):
        status, _, data = request(address, "GET", path)
        assert status == 200
        assert json.loads(data) == {
            "engine": "parakeet-tdt-0.6b-v3-f16", "model_path": str(server.DEFAULT_MODEL),
            "model_sha256": None, "use_gpu": False, "gpu_device": 0, "n_threads": 1,
            "parakeet_version": "mock",
            "endpoints": ["/health", "/inference", "/v1/audio/transcriptions"],
        }


@pytest.mark.parametrize("path", server.POST_PATHS)
@pytest.mark.parametrize("response_format", [None, b"json", b"text", b"verbose_json"])
def test_transcription_formats(address, path, response_format):
    fields = {"language": b"it", "vad": b"true", "temperature": b"0.4"}
    if response_format is not None:
        fields["response_format"] = response_format
    status, content_type, data = post(address, path, wav_bytes([0] * 160), **fields)
    assert status == 200
    if response_format == b"text":
        assert content_type == "text/plain; charset=utf-8"
        assert data.decode("utf-8") == "Mock transcription."
    else:
        expected = {"text": "Mock transcription."}
        if response_format == b"verbose_json":
            expected.update(language="it", duration=0.01, inference_ms=0, rtf=0,
                            segments=[{"id": 0, "start": 0, "end": 0.01,
                                       "text": "Mock transcription."}])
        assert content_type == "application/json"
        assert json.loads(data) == expected


@pytest.mark.parametrize("audio", [b"", b"invalid audio", wav_bytes([]), wav_bytes([1, 2])[:-1]])
def test_invalid_audio(address, audio, monkeypatch):
    monkeypatch.setenv("PATH", "")
    status, content_type, data = post(address, "/inference", audio)
    assert (status, content_type) == (400, "application/json")
    assert set(json.loads(data)) == {"error"}


def test_request_size_limit(address):
    status, _, data = request(address, "POST", "/inference", b"", {
        "Content-Type": CONTENT_TYPE, "Content-Length": str(server.MAX_BODY + 1),
    })
    assert status == 413
    assert "32 MiB" in json.loads(data)["error"]


def test_resident_native_engine_serializes_http_requests(serve, monkeypatch):
    ctx = C.pointer(server.ParakeetContext())
    lib = Mock()
    lib.parakeet_context_default_params.return_value = server.ParakeetContextParams()
    lib.parakeet_full_default_params.return_value = server.ParakeetFullParams()
    lib.parakeet_init_from_file_with_params.return_value = ctx
    lib.parakeet_version.return_value = b"1.9.1"
    lib.parakeet_n_audio_ctx.return_value = 1200
    lib.parakeet_n_len.return_value = 3
    lib.parakeet_full_n_segments.return_value = 2
    lib.parakeet_full_get_segment_t0.side_effect = lambda _, index: index
    lib.parakeet_full_get_segment_t1.side_effect = lambda _, index: index + 1
    state = {}

    def infer(context, params, samples, count):
        assert context is ctx and params.no_context and params.n_threads == 2
        assert count == 480
        assert not state
        state["value"] = round(samples[0] * 32768)
        time.sleep(0.01)
        return 0

    def segment_text(_, index):
        if index == 0:
            return f"  utterance {state['value']} ".encode()
        state.clear()
        return "  sì  ".encode()

    lib.parakeet_full.side_effect = infer
    lib.parakeet_full_get_segment_text.side_effect = segment_text
    libraries = [Mock() for _ in range(4)] + [lib]
    load = Mock(side_effect=libraries)
    monkeypatch.setattr(server.C, "CDLL", load)
    monkeypatch.setattr("builtins.open", Mock(return_value=io.BytesIO(b"model")))
    engine = server.ParakeetEngine("/model.bin", "/test-backends", True, 0, 2)
    assert [call.args[0] for call in load.call_args_list] == [
        "/test-backends/libggml-base.so", "/test-backends/libggml-cpu.so", "/test-backends/libggml-hip.so",
        "/test-backends/libggml.so", "/test-backends/libparakeet.so.1.9.1",
    ]
    assert all(call.kwargs == {"mode": C.RTLD_GLOBAL} for call in load.call_args_list)
    libraries[3].ggml_backend_load_all.assert_called_once_with()
    assert engine.properties["model_sha256"] == hashlib.sha256(b"model").hexdigest()
    address = serve(engine)
    barrier = threading.Barrier(6)

    def send(value):
        barrier.wait(timeout=5)
        return post(address, server.POST_PATHS[value % 2], wav_bytes([value] * 480),
                    response_format=b"verbose_json")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(send, range(1, 7)))
    for value, (status, _, data) in enumerate(results, 1):
        assert status == 200
        result = json.loads(data)
        assert result["text"] == f"utterance {value} sì"
        assert result["segments"] == [
            {"id": 0, "start": 0.0, "end": 0.01, "text": f"utterance {value}"},
            {"id": 1, "start": 0.01, "end": 0.02, "text": "sì"},
        ]
        assert result["inference_ms"] > 0
        assert result["rtf"] == pytest.approx(result["inference_ms"] / 30)
    lib.parakeet_init_from_file_with_params.assert_called_once()
    engine.close()
    engine.close()
    lib.parakeet_free.assert_called_once_with(ctx)
