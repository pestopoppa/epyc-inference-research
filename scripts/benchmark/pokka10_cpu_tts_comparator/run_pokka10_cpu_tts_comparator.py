"""Isolated CS-4 exact-value TTS comparator for the EPYC 9655."""

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from importlib.metadata import version
from pathlib import Path

ROOT = Path(os.environ.get("POKKA10_SCRATCH_ROOT", "/mnt/raid0/llm/tmp/pokka10_comparator"))
QWEN = ROOT.parent / "cs43-2-champ-qwentts"
MODELS = ROOT.parent.parent / "models"
PYTHON = ROOT / ".venv/bin/python"
SERVER = QWEN / "build-cpu/tts-server"
WHISPER = ROOT / "whisper-build-cpu/bin/whisper-cli"
TALKER = MODELS / "Qwen3-TTS-qwentts/qwen-talker-0.6b-base-Q8_0.gguf"
CODEC = TALKER.with_name("qwen-tokenizer-12hz-Q8_0.gguf")
REFERENCE = QWEN / "source/examples/freeman.wav"
ASR_MODEL = MODELS / "whisper-ggml/ggml-large-v3-turbo.bin"
MANIFEST = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130"
    "/CS-4-VOICE-CORPUS-MANIFEST.json"
)
TASK = "SPEECH-POKKA-10-CPU-TTS-COMPARATOR-1"
RECEIPT = ROOT / "SPEECH-POKKA-10-CPU-TTS-COMPARATOR-RECEIPT.json"
CORES = frozenset(range(32, 40))
THREADS = (1, 2, 4, 6, 7, 8)
ARMS = {"pokka_flagship_t4": "pokka", "pokka_mini_t4": "mini", "qwentts_cpu_t4": "qwen"}
VOICES = {"en": ("en-us-f", "CC0-1.0"), "it": ("it", "CC-BY-4.0")}
PORTS = {"en": 18470, "it": 18471}
LANGUAGES = {"en": "English", "it": "Italian"}
POKKA_VERSION = "1.0.5"
POKKA_REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"
WARMUP = {
    "en": "This is a short test sentence.",
    "it": "Questa è una breve frase di prova.",
}
RATE = 24000
RTF_CAP = 10.0
CLIP_TIMEOUT = 120
INIT_TIMEOUT = 300
PII = re.compile(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])")
GPU = re.compile(
    r"hip|hsa-runtime|hsakmt|rocm|rocblas|rocfft|rocrand|rocsolver|"
    r"miopen|migraphx|amd_comgr|cuda|cudnn|cublas|curand|cufft|"
    r"cusolver|cusparse|nvrtc|nvjitlink|nvidia",
    re.IGNORECASE,
)


def load_manifest(path=MANIFEST):
    items = [
        item
        for item in json.loads(path.read_text())["items"]
        if item["set_name"] == "exact_value_fidelity"
    ]
    expected = Counter(
        {(lang, split): 4 for lang in VOICES for split in ("selection", "confirmation")}
    )
    if (
        Counter((i["language"], i["split"]) for i in items) != expected
        or len({i["item_id"] for i in items}) != 16
        or any(
            not i["reference_answer_text"].strip()
            or not i["exact_value_tokens"]
            or any(not t["value"].strip() for t in i["exact_value_tokens"])
            for i in items
        )
    ):
        raise ValueError("Invalid CS-4 exact_value_fidelity cohort")
    return items


def linkage():
    if not (
        ROOT / f".venv/lib/python3.12/site-packages/pokka_tts-{POKKA_VERSION}.dist-info"
    ).is_dir():
        raise RuntimeError(f"Expected pokka-tts {POKKA_VERSION} in the local venv")
    (native,) = (ROOT / ".venv/lib/python3.12/site-packages/pokka").glob("_native*.so")
    result = {}
    for name, path in {
        "pokka_native": native,
        "tts_server": SERVER,
        "whisper_cli": WHISPER,
    }.items():
        output = subprocess.check_output(["ldd", path], text=True, timeout=15)
        dependencies = [line.split()[0] for line in output.splitlines() if line.strip()]
        gpu_libraries = [dep for dep in dependencies if GPU.search(dep)]
        if not dependencies or "not found" in output or gpu_libraries:
            raise RuntimeError(f"CPU linkage verification failed for {name}")
        result[name] = {"binary": str(path), "gpu_library_count": len(gpu_libraries)}
    return result


def require_affinity(cores):
    if not cores or not set(cores) <= CORES:
        raise RuntimeError("Compute affinity must stay within cores 32-39")


def pin_live():
    if os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Live mode requires HIP_VISIBLE_DEVICES=-1")
    require_affinity(CORES)
    os.sched_setaffinity(0, CORES)
    if os.sched_getaffinity(0) != CORES:
        raise RuntimeError("Live mode requires access to all eight CCD cores")


def thermal_guard(value):
    if not math.isfinite(value) or value > 75:
        raise RuntimeError(f"k10temp thermal limit exceeded or invalid: {value} C")
    return value


def temperature():
    values = [
        int(name.with_name("temp1_input").read_text()) / 1000
        for name in Path("/sys/class/hwmon").glob("*/name")
        if name.read_text().strip() == "k10temp"
    ]
    if not values:
        raise RuntimeError("No k10temp temp1_input sensor found")
    return max(values)


def child_env(threads=4):
    return {
        **os.environ,
        "HF_HOME": str(ROOT / "hf_cache"),
        "HIP_VISIBLE_DEVICES": "-1",
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "GGML_CPU_BARRIER": "futex",
        "RAYON_NUM_THREADS": str(threads),
        "QT_CPU_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OMP_PROC_BIND": "false",
        "GOMP_CPU_AFFINITY": "",
    }


def f32_to_s16le(samples):
    if hasattr(samples, "dtype"):
        import numpy as np

        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("Expected finite mono samples")
        scaled = np.clip(samples, -1.0, 1.0) * 32768
        return np.clip(np.rint(scaled), -32768, 32767).astype("<i2").tobytes()
    pcm = bytearray()
    for sample in samples:
        if not math.isfinite(sample):
            raise ValueError("Expected finite mono samples")
        pcm.extend(struct.pack("<h", max(-32768, min(32767, round(sample * 32768)))))
    return bytes(pcm)


def pcm_sha256(pcm):
    return hashlib.sha256(pcm).hexdigest()


def write_wav(path, pcm):
    if not pcm or len(pcm) % 2:
        raise ValueError("Expected complete s16le PCM samples")
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm)


def normalized(text):
    return (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .translate(str.maketrans("’‐‑–—", "'----"))
    )


def wer(ref, hyp):
    reference, hypothesis = (re.findall(r"[^\W_]+", normalized(s)) for s in (ref, hyp))
    row = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, 1):
        next_row = [index]
        for j, candidate in enumerate(hypothesis, 1):
            next_row.append(
                min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (word != candidate))
            )
        row = next_row
    return row[-1] / max(1, len(reference))


def strict_substring_hit(value, hypothesis):
    token = normalized(value).strip()
    return bool(
        token
        and re.search(
            r"(?<![^\W_])" + re.escape(token) + r"(?![^\W_])", normalized(hypothesis)
        )
    )


# Spoken forms for the numeric values and identifiers in this fixed cohort.
SPOKEN = {
    "en": {
        "539.3": (
            "five hundred thirty nine point three",
            "five hundred and thirty nine point three",
            "five three nine point three",
        ),
        "10303": (
            "ten thousand three hundred three",
            "ten thousand three hundred and three",
            "one zero three zero three",
            "ten three oh three",
        ),
        "50": ("fifty",),
        "16000": ("sixteen thousand",),
        "mi210": ("m i two ten", "m i two one zero", "m i two hundred ten"),
    },
    "it": {
        "539.3": (
            "cinquecentotrentanove virgola tre",
            "cinquecentotrentanove punto tre",
        ),
        "10303": ("diecimilatrecentotre",),
        "50": ("cinquanta",),
        "16000": ("sedicimila", "sedici mila"),
        "mi210": (
            "mi duecentodieci",
            "emme i duecentodieci",
            "m i due uno zero",
            "emme i due uno zero",
        ),
        "qwen3-tts": ("qwen tre tts", "qwen tre ti ti esse"),
    },
}


def spoken_normalized_hit(value, hypothesis, language):
    value, hypothesis = normalized(value).strip(), normalized(hypothesis)
    if strict_substring_hit(value, hypothesis):
        # A standalone integer cannot be a prefix of a decimal.
        if not value.isdecimal():
            return True
        if re.search(rf"(?<![^\W_]){value}(?![^\W_]|[.,]\d)", hypothesis):
            return True
    if value.isdecimal():
        groups = [value]
        if len(value) >= 4:
            first = len(value) % 3 or 3
            groups = [value[:first]]
            groups.extend(value[i : i + 3] for i in range(first, len(value), 3))
        grouped = r"[\s.,]*".join(groups)
        digitwise = r"\s*".join(value)
        pattern = rf"(?:{grouped}|{digitwise})"
    elif re.fullmatch(r"\d+\.\d+", value):
        whole, fraction = value.split(".")
        pattern = rf"{whole}(?:\s*[.,]\s*|\s+|\s+(?:point|punto|virgola)\s+){fraction}"
    else:
        pattern = r"[\W_]*".join(re.escape(c) for c in value if c.isalnum())
    right = r"(?![^\W_]|[.,]\d)" if value[0:1].isdecimal() else r"(?![^\W_])"
    if pattern and re.search(r"(?<![^\W_])" + pattern + right, hypothesis):
        return True
    for alias in SPOKEN.get(language, {}).get(value, ()):
        words = re.findall(r"[^\W_]+", alias)
        pattern = r"[\W_]*".join(re.escape(word) for word in words)
        if re.search(r"(?<![^\W_])" + pattern + r"(?![^\W_])", hypothesis):
            return True
    return False


def totals(rows):
    finished = [row for row in rows if row["status"] == "finished"]
    metrics = {}
    for key, cohort in {"finished": finished, "all_clip_cap": rows}.items():
        size = len(cohort)
        stats = {"denominator": size}
        for field in ("strict_substring_hit", "spoken_normalized_hit"):
            hits = sum(row[field] for row in cohort if row["status"] == "finished")
            stats[field] = {"hits": hits, "rate": hits / size if size else None}
        rtfs = [
            row["rtf"] if row["status"] == "finished" else RTF_CAP for row in cohort
        ]
        stats["mean_rtf"] = statistics.mean(rtfs) if rtfs else None
        stats["median_rtf"] = statistics.median(rtfs) if rtfs else None
        metrics[key] = stats
    metrics["mean_wer_finished"] = (
        statistics.mean(r["wer"] for r in finished) if finished else None
    )
    return metrics


def summarize(rows):
    return {
        "overall": totals(rows),
        "by_language": {
            lang: totals([r for r in rows if r["language"] == lang]) for lang in VOICES
        },
        "by_split": {
            split: totals([r for r in rows if r["split"] == split])
            for split in ("selection", "confirmation")
        },
        "by_language_and_split": {
            lang: {
                split: totals(
                    [r for r in rows if r["language"] == lang and r["split"] == split]
                )
                for split in ("selection", "confirmation")
            }
            for lang in VOICES
        },
    }


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


def clock_fields(engine, init_ms):
    return {
        "model_load_init_ms": init_ms,
        "sse_text_ttft_ms": None,
        "sse_text_ttft_note": "Standalone TTS comparator, decoupled from the "
        "/v1/voice/turn text SSE clock in CascadeTurnMetrics.",
        "vocos_lookahead_signal_ms": None if engine == "qwen" else 160.0,
        "codec_frame_signal_ms": 80.0 if engine == "qwen" else None,
    }


def peak_rss(pid):
    with open(f"/proc/{pid}/status") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmHWM unavailable")


def measure(stream_factory, pid):
    start = time.perf_counter()
    first_ms, first_samples = None, 0
    data = bytearray()
    with closing(stream_factory()) as chunks:
        for chunk, arrival_time in chunks:
            if not chunk:
                continue
            if len(chunk) % 2:
                raise ValueError("Unaligned PCM chunk")
            if first_ms is None:
                first_ms = (
                    elapsed_ms(start)
                    if arrival_time is None
                    else (arrival_time - start) * 1000
                )
                first_samples = len(chunk) // 2
            data.extend(chunk)
    total_ms = elapsed_ms(start)
    if not data:
        raise RuntimeError("Empty PCM stream")
    audio_s = len(data) / (2 * RATE)
    return bytes(data), {
        "first_pcm_ms": first_ms,
        "first_chunk_samples": first_samples,
        "first_chunk_audio_ms": 1000 * first_samples / RATE,
        "audio_s": audio_s,
        "total_ms": total_ms,
        "rtf": total_ms / 1000 / audio_s,
        "pcm_sha256": pcm_sha256(data),
        "peak_rss_mib": peak_rss(pid),
    }


def pokka_chunks(tts, prompt, lang, voice):
    with closing(tts.stream(prompt, lang=lang, voice=voice, seed=470)) as stream:
        for samples in stream:
            yield f32_to_s16le(samples), None


def cancel_recovery(tts, voice, normal):
    with closing(pokka_chunks(tts, WARMUP["en"], "en", voice)) as stream:
        first, _ = next(stream)
        if not first or len(first) >= len(normal):
            raise RuntimeError("Cancellation probe needs a partial first chunk")
    recovered, _ = measure(
        lambda: pokka_chunks(tts, WARMUP["en"], "en", voice), os.getpid()
    )
    if len(recovered) != len(normal):
        raise RuntimeError("Pokka duration changed after closing a partial stream")
    return {
        "passed": True,
        "cancelled_samples": len(first) // 2,
        "normal_samples": len(normal) // 2,
        "recovered_samples": len(recovered) // 2,
    }


def pokka_worker(variant, pcm_path, mode):
    require_affinity(os.sched_getaffinity(0))
    if os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Pokka worker requires HIP_VISIBLE_DEVICES=-1")
    if version("pokka-tts") != POKKA_VERSION:
        raise RuntimeError("Unexpected Pokka package version")
    start = time.perf_counter()
    from pokka import PokkaTTS

    tts = PokkaTTS.from_pretrained(
        variant=variant, backend="cpu", revision=POKKA_REVISION
    )
    init_ms = elapsed_ms(start)
    config = tts.model.package_config
    if (
        tts.backend != "cpu"
        or tts.SAMPLE_RATE != RATE
        or config["quantization_mode"] != "q8"
    ):
        raise RuntimeError("Expected a CPU Q8 Pokka bundle with 24 kHz output")
    voice_info = {}
    for lang, (voice, license_id) in VOICES.items():
        info = tts.voice_info(voice)
        if not info or info["id"] != voice or info["license"] != license_id:
            raise RuntimeError("Missing or unexpected voice attribution")
        voice_info[lang] = {
            k: info[k]
            for k in ("id", "license", "source", "voice_frames", "preset_file")
        }
        voice_info[lang]["source"] = PII.sub("[redacted clip ID]", info["source"])
    voice = VOICES["en"][0]
    normal, warmup = measure(
        lambda: pokka_chunks(tts, WARMUP["en"], "en", voice), os.getpid()
    )
    ready = {
        **clock_fields(variant, init_ms),
        "voices": voice_info,
        "bundle_version": config["version"],
        "warmup_ms": warmup["total_ms"],
    }
    if mode == "arm":
        ready["cancel_stream_recovery"] = cancel_recovery(tts, voice, normal)
    print(json.dumps(ready), flush=True)
    for line in sys.stdin:
        prompt, lang = json.loads(line)
        stream_factory = partial(pokka_chunks, tts, prompt, lang, VOICES[lang][0])
        pcm, stats = measure(stream_factory, os.getpid())
        pcm_path.write_bytes(pcm)
        print(json.dumps(stats), flush=True)


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def process_scope(command, **kwargs):
    with subprocess.Popen(command, env=kwargs.pop("env"), **kwargs) as process:
        try:
            yield process
        finally:
            stop_process(process)


def worker_response(process, timeout):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError("Pokka worker response timed out")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Pokka worker exited")
    return json.loads(line)


@contextmanager
def open_pokka(variant, scratch, threads=4, mode="arm"):
    pcm_path = scratch / "worker.pcm"
    command = [PYTHON, Path(__file__).resolve(), "--worker", variant, pcm_path, mode]
    with process_scope(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=child_env(threads),
    ) as process:
        metadata = worker_response(process, INIT_TIMEOUT)

        def synthesize(prompt, lang):
            process.stdin.write((json.dumps([prompt, lang]) + "\n").encode())
            process.stdin.flush()
            stats = worker_response(process, CLIP_TIMEOUT)
            return pcm_path.read_bytes(), stats

        yield metadata, synthesize


@contextmanager
def deadline(seconds):
    def timeout(_signum, _frame):
        raise TimeoutError("Qwen wall-clock deadline exceeded")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def qwen_response(port, route, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=CLIP_TIMEOUT)
    try:
        connection.request(
            "POST" if payload is not None else "GET",
            route,
            body=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Qwen {route} returned HTTP {response.status}")
        return connection, response
    except BaseException:
        connection.close()
        raise


def qwen_chunks(port, prompt):
    connection, response = qwen_response(
        port,
        "/v1/audio/speech",
        {
            "input": prompt,
            "voice": "ref0",
            "response_format": "pcm",
            "seed": 470,
        },
    )
    with closing(connection), response:
        if not response.chunked or response.headers.get_content_type() != "audio/pcm":
            raise RuntimeError("Expected chunked Qwen PCM")
        while sample := response.read(2):
            arrival = time.perf_counter()
            # read(2) returns as soon as one sample is playable. The rest of
            # this HTTP chunk provides the first-chunk size independently.
            remaining = response.chunk_left or 0
            yield sample + (response.read(remaining) if remaining else b""), arrival


def qwen_command(lang):
    return [
        str(SERVER),
        "--model",
        str(TALKER),
        "--codec",
        str(CODEC),
        "--codec-fused",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORTS[lang]),
        "--lang",
        LANGUAGES[lang],
    ]


@contextmanager
def open_qwen(lang):
    port = PORTS[lang]
    # Probe using a short socket timeout and refuse to benchmark another server.
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as check:
        try:
            check.connect()
        except ConnectionRefusedError:
            pass
        else:
            raise RuntimeError(f"Qwen port {port} is already occupied")
    start = time.perf_counter()
    with process_scope(
        qwen_command(lang),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=child_env(),
    ) as process:
        with deadline(INIT_TIMEOUT):
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Qwen server exited during startup")
                try:
                    connection, response = qwen_response(port, "/health")
                    with closing(connection), response:
                        response.read()
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            init_ms = elapsed_ms(start)
            registration_start = time.perf_counter()
            voice = {
                "name": "ref0",
                "wav_b64": base64.b64encode(REFERENCE.read_bytes()).decode(),
            }
            connection, response = qwen_response(port, "/v1/audio/voices", voice)
            with closing(connection), response:
                if json.load(response).get("status") != "registered":
                    raise RuntimeError("Qwen reference voice registration failed")
            register_ms = elapsed_ms(registration_start)

        def synthesize(prompt, _lang):
            with deadline(CLIP_TIMEOUT):
                return measure(lambda: qwen_chunks(port, prompt), process.pid)

        _, warmup = synthesize(WARMUP[lang], lang)
        yield (
            {
                **clock_fields("qwen", init_ms),
                "voice_registration_ms": register_ms,
                "warmup_ms": warmup["total_ms"],
                "port": port,
                "language": LANGUAGES[lang],
            },
            synthesize,
        )


def transcribe(pcm, lang, scratch):
    wav = scratch / "clip.wav"
    write_wav(wav, pcm)
    output = scratch / "transcript"
    transcript = output.with_suffix(".txt")
    transcript.unlink(missing_ok=True)
    subprocess.run(
        [
            WHISPER,
            "-m",
            ASR_MODEL,
            "-f",
            wav,
            "-t",
            "4",
            "-l",
            lang,
            "-nt",
            "-np",
            "-otxt",
            "-of",
            output,
        ],
        check=True,
        timeout=CLIP_TIMEOUT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=child_env(),
    )
    return transcript.read_text().strip()


def score(item, hypothesis):
    exact = [
        {
            "strict_substring_hit": strict_substring_hit(t["value"], hypothesis),
            "spoken_normalized_hit": spoken_normalized_hit(
                t["value"], hypothesis, item["language"]
            ),
        }
        for t in item["exact_value_tokens"]
    ]
    return {
        "wer": wer(item["reference_answer_text"], hypothesis),
        "exact_value_results": exact,
        **{key: all(token[key] for token in exact) for key in exact[0]},
    }


CLIP_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    subprocess.SubprocessError,
    http.client.HTTPException,
)


def failure(error):
    return {
        "status": "timeout"
        if isinstance(error, (TimeoutError, subprocess.TimeoutExpired))
        else "error",
        "error_type": type(error).__name__,
        "strict_substring_hit": False,
        "spoken_normalized_hit": False,
        "all_clip_cap_rtf": RTF_CAP,
    }


def run_arm(engine, items, scratch, result):
    rows = result["items"] = []
    sessions = result["sessions"] = []
    batches = [[i for i in items if i["language"] == lang] for lang in VOICES]
    if engine != "qwen":
        batches = [items]
    for batch in batches:
        session_factory = (
            partial(open_qwen, batch[0]["language"])
            if engine == "qwen"
            else partial(open_pokka, engine, scratch)
        )
        with ExitStack() as session:
            synthesize = None
            startup_error = None
            for item in batch:
                lang = item["language"]
                temp = thermal_guard(temperature())
                row = {k: item[k] for k in ("item_id", "language", "split")}
                row.update(clock_fields(engine, None), k10temp_c=temp)
                rows.append(row)
                if synthesize is None and startup_error is None:
                    try:
                        metadata, synthesize = session.enter_context(session_factory())
                        sessions.append(metadata)
                    except CLIP_ERRORS as error:
                        startup_error = failure(error)
                if startup_error is not None:
                    row.update(startup_error, failed_stage="initialization_or_warmup")
                    continue
                row.update(clock_fields(engine, metadata["model_load_init_ms"]))
                try:
                    pcm, stats = synthesize(item["reference_answer_text"], lang)
                    row.update(stats)
                except CLIP_ERRORS as error:
                    row.update(failure(error), failed_stage="synthesis")
                    session.close()
                    synthesize = None
                    continue
                row["k10temp_c"] = thermal_guard(temperature())
                try:
                    hypothesis = transcribe(pcm, lang, scratch)
                    row.update(score(item, hypothesis), status="finished")
                except CLIP_ERRORS as error:
                    row.update(failure(error), failed_stage="asr")
    result["summary"] = summarize(rows)


@contextmanager
def thermal_arm(result):
    result["k10temp_before_c"] = temperature()
    thermal_guard(result["k10temp_before_c"])
    try:
        yield
    finally:
        result["k10temp_after_c"] = temperature()
        thermal_guard(result["k10temp_after_c"])


def run_sweep(scratch, sweep):
    for threads in THREADS:
        row = {"threads": threads}
        sweep["results"].append(row)
        with thermal_arm(row):
            try:
                with open_pokka("pokka", scratch, threads, mode="sweep") as (
                    metadata,
                    synth,
                ):
                    _, stats = synth(sweep["prompt"], "en")
                    row.update(metadata, **stats, status="finished")
            except CLIP_ERRORS as error:
                row.update(failure(error))
            row["k10temp_c"] = thermal_guard(temperature())
    timings = {
        r["threads"]: r["total_ms"]
        for r in sweep["results"]
        if r["status"] == "finished"
    }
    if 4 in timings:
        sweep["total_ms_ratio_to_t4"] = {
            str(t): ms / timings[4] for t, ms in timings.items()
        }
        sweep["any_above_t4_slower"] = (
            any(timings[t] > timings[4] for t in (6, 7, 8) if t in timings)
            if any(t > 4 for t in timings)
            else None
        )


def recommend(arms, aborted):
    caveat = "EPYC 9655 Zen 5 CPU measurements only. Apple M4 Pro Metal's 35.5 ms is external context."
    if aborted or any("summary" not in arms.get(name, {}) for name in ARMS):
        return {
            "decision": "PARK",
            "rationale": "The comparator did not complete.",
            "caveat": caveat,
        }
    qwen = arms["qwentts_cpu_t4"]["summary"]["by_language_and_split"]
    if any(
        group["finished"]["denominator"] == 0
        for groups in qwen.values()
        for group in groups.values()
    ):
        return {
            "decision": "PARK",
            "rationale": "Qwen lacks finished clips in a language/split.",
            "caveat": caveat,
        }
    viable = []
    for name in ("pokka_flagship_t4", "pokka_mini_t4"):
        summary = arms[name]["summary"]
        groups = summary["by_language_and_split"]
        rtf = summary["overall"]["all_clip_cap"]["mean_rtf"]
        if (
            summary["overall"]["finished"]["denominator"] == 16
            and rtf < 1
            and all(
                group["all_clip_cap"][field]["hits"]
                >= qwen[lang][split]["all_clip_cap"][field]["hits"]
                for lang, splits in groups.items()
                for split, group in splits.items()
                for field in ("strict_substring_hit", "spoken_normalized_hit")
            )
        ):
            viable.append((rtf, name))
    if viable:
        _, name = min(viable)
        return {
            "decision": "KEEP_CPU_CANDIDATE",
            "arm": name,
            "caveat": caveat,
            "rationale": "All 16 clips finished with mean RTF below 1. Both exact-value scores "
            "met or exceeded Qwen in every language/split.",
        }
    return {
        "decision": "PARK",
        "caveat": caveat,
        "rationale": "Neither Pokka arm met the completion, real-time and per-group fidelity criteria.",
    }


def receipt_json(data):
    def rounded(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [rounded(v) for v in value]
        return value

    text = (
        json.dumps(rounded(data), indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    if PII.search(text):
        raise ValueError("Receipt contains a prohibited bare 12–19 digit run")
    return text


def plan(items, links):
    return {
        "task": TASK,
        "host_target": "EPYC 9655 Zen 5 CCD 4",
        "live_cores": sorted(CORES),
        "required_environment": {
            "HIP_VISIBLE_DEVICES": "-1",
            "HF_HOME": str(ROOT / "hf_cache"),
            "RAYON_NUM_THREADS": "4",
            "QT_CPU_THREADS": "4",
            "GGML_CPU_BARRIER": "futex",
        },
        "thermal_limit_c": 75.0,
        "thermal_sensor": "max k10temp temp1_input / 1000",
        "manifest": str(MANIFEST),
        "item_count": len(items),
        "items": [{k: i[k] for k in ("item_id", "language", "split")} for i in items],
        "arms": ARMS,
        "pokka_python": str(PYTHON),
        "pokka_version": POKKA_VERSION,
        "pokka_backend": "cpu",
        "pokka_voices": VOICES,
        "pokka_model": "bgub/pokka Q8",
        "pokka_model_revision": POKKA_REVISION,
        "pokka_warmup_and_cancel_probe": WARMUP["en"],
        "qwen_revision": "b1a1ec7",
        "qwen_commands": {lang: qwen_command(lang) for lang in VOICES},
        "qwen_voice_registration": {
            "route": "/v1/audio/voices",
            "name": "ref0",
            "wav_b64_source": str(REFERENCE),
        },
        "asr_command": [
            str(WHISPER),
            "-m",
            str(ASR_MODEL),
            "-f",
            "<temporary WAV>",
            "-t",
            "4",
            "-l",
            "<en|it>",
            "-nt",
            "-np",
            "-otxt",
            "-of",
            "<output>",
        ],
        "asr_scoring": "Word Levenshtein WER and all-token strict and spoken-normalized hits. "
        "Finished and all-clip denominators, with failed clips capped at RTF 10.",
        "thread_sweep": {
            "threads": THREADS,
            "prompt": WARMUP["en"],
            "results": [],
            "diagnostic": "Linux Zen 5 SpinPool scaling above T=4, compared with T=4 "
            "using warm single-prompt total latency.",
        },
        "clock_fields": {
            engine: clock_fields(engine, None) for engine in ("pokka", "qwen")
        },
        "qwen_warmup": WARMUP,
        "pcm": "24 kHz mono s16le",
        "signal_lookahead": {
            "frame_rate_hz": 12.5,
            "pokka_mimi_frames": 2,
            "qwen_fused_codec_frames": 1,
        },
        "clip_timeout_s": CLIP_TIMEOUT,
        "init_timeout_s": INIT_TIMEOUT,
        "linkage": links,
        "receipt": str(RECEIPT),
    }


def live_run(items, report, sweep_only):
    report["live_results"] = arms = {}
    report["aborted"] = False
    report["mode"] = "thread_sweep" if sweep_only else "run"
    try:
        with tempfile.TemporaryDirectory(prefix="pokka10-") as directory:
            scratch = Path(directory)
            if not sweep_only:
                for name, engine in ARMS.items():
                    result = arms[name] = {}
                    with thermal_arm(result):
                        run_arm(engine, items, scratch, result)
            run_sweep(scratch, report["thread_sweep"])
    except (RuntimeError, OSError, KeyboardInterrupt) as error:
        report["aborted"] = True
        report["abort_reason"] = (
            PII.sub("[redacted]", str(error)) or type(error).__name__
        )
    report["recommendation"] = recommend(arms, report["aborted"])
    destination = (
        RECEIPT.with_name(RECEIPT.stem + "-THREAD-SWEEP.json")
        if sweep_only
        else RECEIPT
    )
    with tempfile.NamedTemporaryFile(
        mode="w", dir=ROOT, encoding="utf-8", delete=False
    ) as file:
        staged = Path(file.name)
        try:
            file.write(receipt_json(report))
            file.close()
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
    print(destination)
    return int(
        report["aborted"]
        or any(
            arm["summary"]["overall"]["finished"]["denominator"] == 0
            for arm in arms.values()
        )
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        _, variant, path, mode = argv
        pokka_worker(variant, Path(path), mode)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--dry-run", action="store_true", help="Validate and print the plan"
    )
    modes.add_argument(
        "--run", action="store_true", help="Run all arms and the thread sweep"
    )
    modes.add_argument(
        "--thread-sweep", action="store_true", help="Run only the Pokka thread sweep"
    )
    args = parser.parse_args(argv)
    try:
        if not args.dry_run:
            pin_live()
        items = load_manifest()
        report = plan(items, linkage())
        if args.dry_run:
            print(receipt_json(report), end="")
            return 0
        return live_run(items, report, args.thread_sweep)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
