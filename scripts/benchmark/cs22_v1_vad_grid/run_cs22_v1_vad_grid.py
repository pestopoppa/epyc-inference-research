"""Reproducible CPU-only CS-22.V1 experiment."""
from __future__ import annotations

import argparse
import ctypes as C
import fcntl
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import product
from pathlib import Path

if __name__ == "__main__" and "--run" in sys.argv:
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CRISPASR_FIRERED_VAD_SERIAL"] = "1"

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR if (_SCRIPT_DIR / "vad_assets").exists() else Path(os.environ.get("CS22_V1_ROOT", "/mnt/raid0/llm/tmp/cs22_v1_a1"))
ASSETS = ROOT / "vad_assets"
HUB = ROOT / "hf_cache/hub"
CS45 = Path("/workspace/repos/epyc-inference-research/data/turn-taking-cs45-v1")
MODELS = {
    "silero": CS45 / "pins/silero_vad_v6.onnx",
    "ten": ASSETS / "ten-vad/src/onnx_model/ten-vad.onnx",
    "firered": HUB / "models--cstr--firered-vad-GGUF/snapshots"
    / "f965baa5daf11f6dbad5fd10068455666980c717/firered-stream-vad.gguf",
}
LIBS = {"ten": ASSETS / "libten_vad.so", "firered": ASSETS / "libfirered_vad_probs.so"}
CLIPS = CS45 / "manifest/clips.jsonl"
ARCHIVE = CS45 / "audio/synth/user.tar"
SEED = 42
RATE = 16000
ARMS = {
    "silero_v6": (512, (0.35, 0.5, 0.6)),
    "ten_vad_hop160": (160, (0.3, 0.5, 0.7)),
    "ten_vad_hop256": (256, (0.3, 0.5, 0.7)),
    "firered_stream_vad": (160, (0.3, 0.4, 0.5)),
}
HUMAN_SOUNDS = {"breathing", "laughing", "coughing", "snoring"}
GPU_LIBRARY = re.compile(
    r"lib[^\s/]*(?:cuda|cudnn|cublas|cufft|curand|cusparse|cusolver|nvidia|"
    r"amdhip|hiprtc|hsa-runtime|rocblas|hipblas|rocm|miopen|migraphx|opencl|vulkan|"
    r"amdocl|directml|sycl|level_zero|ze_loader|ggml-hip|ggml-metal)[^\s/]*\.so",
    re.IGNORECASE,
)


def _segments(probs, frame_ms, threshold, smooth_window, min_speech_ms,
              min_silence_ms, pad_start_ms, pad_end_ms):
    if (frame_ms <= 0 or smooth_window < 1
            or min(min_speech_ms, min_silence_ms, pad_start_ms, pad_end_ms) < 0):
        raise ValueError("Invalid frame, smoothing, duration or padding")
    window = deque()
    silence_frames = max(1, math.ceil(min_silence_ms / frame_ms))
    start = pending = None
    raw = []
    count = 0
    for i, probability in enumerate(probs):
        count = i + 1
        window.append(float(probability))
        if len(window) > smooth_window:
            window.popleft()
        if math.fsum(window) / len(window) >= threshold:
            if start is None:
                start = i
            pending = None
        elif start is not None:
            if pending is None:
                pending = i
            if count - pending >= silence_frames:
                raw.append((start, pending, count))
                start = pending = None
    if start is not None:
        raw.append((start, count if pending is None else pending, None))

    merged = []
    for start, end, confirmed in raw:
        if (end - start) * frame_ms < min_speech_ms:
            continue
        left = max(0, start * frame_ms - pad_start_ms)
        right = min(count * frame_ms, end * frame_ms + pad_end_ms)
        if merged and left <= merged[-1][1]:
            left, right = merged[-1][0], max(right, merged[-1][1])
            merged.pop()
        merged.append((left, right, confirmed))
    return [(left / 1000, right / 1000, None if done is None else done * frame_ms / 1000)
            for left, right, done in merged]


def decode_segments(probs, frame_ms, threshold, smooth_window=1, min_speech_ms=100,
                    min_silence_ms=300, pad_start_ms=30, pad_end_ms=30):
    """Report padded intervals in seconds, backtracking to the first silent frame."""
    return [(left, right) for left, right, _ in _segments(
        probs, frame_ms, threshold, smooth_window, min_speech_ms,
        min_silence_ms, pad_start_ms, pad_end_ms)]


def align_frames(probs, hop, length, offset=0):
    """Pick the nearest native frame center for each 512-sample label."""
    if not len(probs):
        return np.full(length, -1.0)
    indices = ((np.arange(length) * 512 + 256 - offset) // hop).clip(0, len(probs) - 1)
    return np.asarray(probs)[indices]


def rates(labels, scores, threshold):
    yes = scores >= threshold
    positives = labels.sum()
    negatives = len(labels) - positives
    return {
        "fa": float(np.count_nonzero(yes & ~labels) / negatives) if negatives else None,
        "miss": float(np.count_nonzero(~yes & labels) / positives) if positives else None,
    }


def _crossing(axis, target, *, last_equal=False):
    """Return bracketing indices and interpolation weight on a rising axis."""
    upper = min(int(np.searchsorted(axis, target)), len(axis) - 1)
    if last_equal and axis[upper] == target:
        index = int(np.searchsorted(axis, target, side="right")) - 1
        return index, index, 0.0
    lower = max(0, upper - 1)
    span = axis[upper] - axis[lower]
    weight = float(np.clip((target - axis[lower]) / span, 0, 1)) if span else 0.0
    return lower, upper, weight


def _lerp(values, crossing):
    low, high, weight = crossing
    return float((1 - weight) * values[low] + weight * values[high])


def operating_points(labels, scores):
    """Interpolate tied-score ROC vertices; return the matched decision mixture."""
    n_pos = np.count_nonzero(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return {"auc": None, "fa_at_miss_05": None, "miss_at_fa_05": None, "eer": None, "matched": None}
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(labels)[ends]
    tpr = np.r_[0, tp / n_pos]
    fa = np.r_[0, (ends + 1 - tp) / n_neg]
    miss = 1 - tpr
    crossing = _crossing(tpr, 0.95)
    lo, hi, weight = crossing
    thresholds = np.r_[1.000001, scores[ends]]
    return {
        "auc": float(np.sum(np.diff(fa) * (tpr[1:] + tpr[:-1]) / 2)),
        "fa_at_miss_05": _lerp(fa, crossing),
        "miss_at_fa_05": _lerp(miss, _crossing(fa, 0.05, last_equal=True)),
        "eer": _lerp(fa, _crossing(fa - miss, 0)),
        "matched": {
            "strict_threshold": float(thresholds[lo]),
            "lenient_threshold": float(thresholds[hi]),
            "lenient_weight": weight,
            "deterministic_threshold": float(thresholds[hi if weight >= 0.5 else lo]),
            "deterministic_en_miss": float(miss[hi if weight >= 0.5 else lo]),
        },
    }


def mix_snr(signal, noise, db):
    """Mix at full-clip RMS SNR, applying common headroom to avoid clipping."""
    if signal.shape != noise.shape or not len(signal):
        raise ValueError("SNR inputs must be nonempty and equal in shape")
    clean, bed = signal.astype(np.float64), noise.astype(np.float64)
    clean_power, noise_power = np.mean(clean**2), np.mean(bed**2)
    if min(clean_power, noise_power) <= 0:
        raise ValueError("SNR requires nonzero signal and noise power")
    bed *= math.sqrt(clean_power / noise_power) * 10 ** (-db / 20)
    mixed = clean + bed
    gain = min(1.0, 0.999 / max(float(np.max(np.abs(mixed))), 0.999))
    return (mixed * gain).astype(np.float32), clean * gain, bed * gain


def check_affinity(cores=None, hip=None):
    if cores is None:
        cores = os.sched_getaffinity(0)
    if hip is None:
        hip = os.environ.get("HIP_VISIBLE_DEVICES")
    if hip != "-1" or not 1 <= len(cores) <= 4 or not set(cores) <= set(range(32, 40)):
        raise RuntimeError("Live mode needs HIP_VISIBLE_DEVICES=-1 and 1–4 CPUs from 32–39")
    return sorted(cores)


def check_thermal(hwmon=Path("/sys/class/hwmon")):
    paths = [sensor for name in sorted(hwmon.glob("hwmon*/name"))
             if name.read_text().strip() == "k10temp"
             for sensor in sorted(name.parent.glob("temp*_input"))]
    if not paths:
        raise RuntimeError("No readable k10temp sensors")
    temperature = max(int(path.read_text()) / 1000 for path in paths)
    if temperature > 75:
        raise RuntimeError(f"k10temp {temperature:.3f} C exceeds 75.0 C")
    return temperature


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    return value


def receipt_json(value, compact=False):
    # JSON's parser sees only numeric tokens outside quoted strings.
    def check_int(token):
        if 12 <= len(token.lstrip("-")) <= 19:
            raise ValueError("Receipt contains a bare 12–19 digit integer")
        return int(token)

    content = json.dumps(_clean(value), allow_nan=False, sort_keys=True,
                         indent=None if compact else 2, separators=(",", ":") if compact else None)
    json.loads(content, parse_int=check_int)
    return content + "\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_inputs():
    datasets = {}
    for lang, name, revision, shard in (
        ("en", "librispeech_asr_test_vad", "62e2c8e9", "clean-00000-of-00002"),
        ("it", "multilingual_librispeech_test_vad", "52223dc0", "italian-00000-of-00002"),
        ("de", "multilingual_librispeech_test_vad", "52223dc0", "german-00000-of-00004"),
        ("fr", "multilingual_librispeech_test_vad", "52223dc0", "french-00000-of-00003"),
    ):
        paths = sorted(HUB.glob(f"datasets--guynich--{name}/snapshots/{revision}*/data/test.{shard}.parquet"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one pinned parquet for {lang}")
        datasets[lang] = paths

    for group, suffix in (("human", "HumanAndNonSpeechSounds"), ("urban", "ExteriorAndUrbanNoises")):
        paths = sorted(HUB.glob(
            f"datasets--DynamicSuperb--EnvironmentalSoundClassification_ESC50-{suffix}/snapshots/*/data/*.parquet"))
        if not paths or len({path.parents[1] for path in paths}) != 1:
            raise ValueError(f"Expected one ESC-50 snapshot for {group}")
        datasets[group] = paths

    for category, count in (("noise", 30), ("music", 20)):
        paths = sorted((ASSETS / "musan_stage2" / category).glob("*.wav"))[:count]
        if (category == "noise" and len(paths) != count) or not paths:
            raise ValueError(f"Missing MUSAN {category} WAVs")
        datasets[category] = paths

    for path in [*MODELS.values(), *LIBS.values(), CLIPS, ARCHIVE,
                 *(path for paths in datasets.values() for path in paths)]:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    dependencies = {}
    for name, path in LIBS.items():
        listing = subprocess.run(["ldd", str(path)], check=True, capture_output=True, text=True).stdout
        if "not found" in listing or GPU_LIBRARY.search(listing) or "=>" not in listing:
            raise RuntimeError(f"Non-CPU or unresolved dependencies in {path.name}")
        dependencies[name] = [line.split()[0] for line in listing.splitlines() if line.strip()]
    return datasets, dependencies


def _bind(lib, name, result, *args):
    function = getattr(lib, name)
    function.argtypes, function.restype = args, result
    return function


def pcm16(samples):
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")


class Silero:
    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODELS["silero"]), options,
                                            providers=["CPUExecutionProvider"])

    def infer(self, samples):
        audio = np.pad(samples, (64, -len(samples) % 512))
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = h.copy()
        probs = []
        for pos in range(0, len(samples), 512):
            prob, h, c = self.session.run(
                ["speech_probs", "hn", "cn"], {"input": audio[None, pos:pos + 576], "h": h, "c": c})
            probs.append(prob.item())
        return np.array(probs)


class Ten:
    def __init__(self):
        lib = C.CDLL(str(LIBS["ten"]))
        handle = C.POINTER(C.c_void_p)
        self.create = _bind(lib, "ten_vad_create", C.c_int, handle, C.c_size_t, C.c_float)
        self.process = _bind(lib, "ten_vad_process", C.c_int, C.c_void_p,
                             C.POINTER(C.c_int16), C.c_size_t,
                             C.POINTER(C.c_float), C.POINTER(C.c_int))
        self.destroy = _bind(lib, "ten_vad_destroy", C.c_int, handle)

    def infer(self, samples, hop):
        audio = pcm16(np.pad(samples, (0, -len(samples) % hop)))
        handle = C.c_void_p()
        cwd = Path.cwd()
        try:
            os.chdir(MODELS["ten"].parent.parent)
            # TEN's threshold affects only the native binary flag.
            rc = self.create(C.byref(handle), hop, 0.5)
        finally:
            os.chdir(cwd)
        if rc or not handle:
            if handle:
                self.destroy(C.byref(handle))
            raise RuntimeError("TEN create failed")
        prob, flag = C.c_float(), C.c_int()
        probs = np.empty(len(audio) // hop)
        try:
            for i, frame in enumerate(audio.reshape(-1, hop)):
                rc = self.process(handle, frame.ctypes.data_as(C.POINTER(C.c_int16)),
                                  hop, C.byref(prob), C.byref(flag))
                if rc:
                    raise RuntimeError("TEN process failed")
                probs[i] = prob.value
        finally:
            self.destroy(C.byref(handle))
        return probs


class FireRed:
    def __init__(self):
        lib = C.CDLL(str(LIBS["firered"]))
        float_ptr = C.POINTER(C.c_float)
        self.init = _bind(lib, "firered_vad_init", C.c_void_p, C.c_char_p)
        self.forward = _bind(lib, "firered_vad_frame_probs", C.c_int, C.c_void_p,
                             float_ptr, C.c_int, C.POINTER(float_ptr), C.POINTER(C.c_int))
        self.free_probs = _bind(lib, "firered_vad_free_probs", None, float_ptr)
        self.free = _bind(lib, "firered_vad_free", None, C.c_void_p)
        self.handle = self.init(os.fsencode(MODELS["firered"]))
        if not self.handle:
            raise RuntimeError("FireRed initialization failed")

    def infer(self, samples):
        # Center the 400-sample fbank windows on 160-sample frame centers.
        audio = np.pad(samples, (120, 120 + (-len(samples) % 160)))
        ptr, count = C.POINTER(C.c_float)(), C.c_int()
        try:
            rc = self.forward(self.handle, audio.ctypes.data_as(C.POINTER(C.c_float)),
                              len(audio), C.byref(ptr), C.byref(count))
            if rc or not ptr or count.value != math.ceil(len(samples) / 160):
                raise RuntimeError("FireRed forward failed")
            return np.ctypeslib.as_array(ptr, shape=(count.value,)).copy()
        finally:
            if ptr:
                self.free_probs(ptr)

    def close(self):
        self.free(self.handle)


@dataclass
class Clip:
    id: str
    audio: np.ndarray
    labels: np.ndarray | None = None
    confidence: np.ndarray | None = None
    meta: dict | None = None


def read_audio(source, limit=None):
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(source) as stream:
        rate = stream.samplerate
        audio = stream.read(-1 if limit is None else rate * limit, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        mono = resample_poly(mono, RATE // divisor, rate // divisor)
    return np.ascontiguousarray(mono, dtype=np.float32)


def parquet_rows(path, columns):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def language_clips(path):
    columns = ["id", "speech", "confidence"]
    ids = sorted(row["id"] for row in parquet_rows(path, columns) if len(row["speech"]) > 0)[:60]
    if len(set(ids)) != 60:
        raise ValueError(f"Expected 60 unique labeled clips in {path.name}")
    selected = set(ids)
    clips = {}
    for row in parquet_rows(path, ["id", "audio", "speech", "confidence"]):
        if row["id"] in selected:
            labels = np.asarray(row["speech"], dtype=bool)
            confidence = np.asarray(row["confidence"])
            if confidence.shape != labels.shape or not np.isin(confidence, [0, 1]).all():
                raise ValueError("Invalid guynich confidence labels")
            clips[row["id"]] = Clip(str(row["id"]), read_audio(io.BytesIO(row["audio"]["bytes"])),
                                    labels, confidence)
            if len(clips) == 60:
                break
    return [clips[key] for key in ids]


class Experiment:
    def __init__(self, models):
        self.models = models
        self.manifest = defaultdict(list)
        self.posteriors = defaultdict(dict)
        self.failures = []

    def score(self, group, clips):
        scored = {arm: [] for arm in ARMS}
        for clip in clips:
            if not len(clip.audio) or not np.isfinite(clip.audio).all():
                raise ValueError(f"Invalid PCM for {clip.id}")
            samples = clip.audio
            self.manifest[group].append({
                "id": clip.id, "n_samples": len(samples),
                "pcm_sha256": sha(pcm16(samples).tobytes()), **(clip.meta or {}),
            })
            item = {}
            for arm, (hop, _) in ARMS.items():
                sentinel = 0
                try:
                    if arm.startswith("ten"):
                        probs = self.models["ten"].infer(samples, hop)
                        sentinel = int(np.count_nonzero(probs < 0))
                        probs = probs.clip(min=0)
                    else:
                        model = "silero" if arm == "silero_v6" else "firered"
                        probs = self.models[model].infer(samples)
                    if len(probs) != math.ceil(len(samples) / hop) or not np.all((probs >= 0) & (probs <= 1)):
                        raise RuntimeError("Invalid VAD output")
                except RuntimeError as error:
                    self.failures.append({"group": group, "id": clip.id, "arm": arm, "error": str(error)})
                    probs = np.full(math.ceil(len(samples) / hop), -1.0)
                item[arm] = {"probs": probs, "sentinel_frames": sentinel}
                scored[arm].append(probs)
            self.posteriors[group][clip.id] = item
        return scored


def _labeled(clips, probabilities, hop, confidence):
    labels, scores = [], []
    for clip, probs in zip(clips, probabilities, strict=True):
        mask = clip.confidence == confidence
        labels.append(clip.labels[mask])
        scores.append(align_frames(probs, hop, len(mask))[mask])
    return labels, scores


def _frame_summary(labels, scores, thresholds):
    return {
        "speech_frames": int(labels.sum()),
        "nonspeech_frames": int(len(labels) - labels.sum()),
        "thresholds": [{"threshold": threshold, **rates(labels, scores, threshold)}
                       for threshold in thresholds],
        **operating_points(labels, scores),
    }


def _miss_counts(labels, scores, matched):
    strict = matched["strict_threshold"]
    lenient = matched["lenient_threshold"]
    weight = matched["lenient_weight"]
    misses = [(1 - weight) * np.count_nonzero((prob < strict) & gold)
              + weight * np.count_nonzero((prob < lenient) & gold)
              for gold, prob in zip(labels, scores, strict=True)]
    return np.array(misses), np.array([gold.sum() for gold in labels])


def _cluster_draws(counts, rng):
    misses, totals = counts
    indices = rng.integers(len(misses), size=(2000, len(misses)))
    denominators = totals[indices].sum(axis=1)
    valid = denominators > 0
    return misses[indices].sum(axis=1)[valid] / denominators[valid], valid


def language_screen(experiment, datasets):
    clips = {lang: language_clips(datasets[lang][0]) for lang in ("en", "it", "de", "fr")}
    probs = {lang: experiment.score(f"language/{lang}", rows) for lang, rows in clips.items()}
    report, calibration, drops = {}, {}, {}
    rng = np.random.default_rng(SEED)
    for arm, (hop, thresholds) in ARMS.items():
        report[arm], drops[arm] = {}, []
        for confidence in (1, 0):
            strata = {lang: _labeled(clips[lang], probs[lang][arm], hop, confidence) for lang in clips}
            summaries = {lang: _frame_summary(np.concatenate(labels), np.concatenate(scores), thresholds)
                         for lang, (labels, scores) in strata.items()}
            matched = summaries["en"]["matched"]
            if confidence == 1:
                if matched is None:
                    raise ValueError("English confidence=1 cannot calibrate a matched threshold")
                calibration[arm] = matched
            if matched is not None:
                en = _miss_counts(*strata["en"], matched)
                en_draws, en_valid = _cluster_draws(en, rng)
                for lang, summary in summaries.items():
                    counts = _miss_counts(*strata[lang], matched)
                    if not counts[1].sum():
                        continue
                    miss = counts[0].sum() / counts[1].sum()
                    delta = miss - en[0].sum() / en[1].sum()
                    interval = [0.0, 0.0]
                    if lang != "en":
                        draws, valid = _cluster_draws(counts, rng)
                        common = valid & en_valid
                        interval = np.quantile(draws[common[valid]] - en_draws[common[en_valid]], [.025, .975])
                    summary.update(miss_at_en_matched=miss, miss_minus_en=delta, ci95=interval)
                    if confidence == 1 and interval[0] > 0:
                        drops[arm].append(lang)
            report[arm][str(confidence)] = summaries
    for arm, matched in calibration.items():
        matched["smooth"] = {"1": dict(matched)}
        if arm == "firered_stream_vad":
            smoothed = []
            for sequence in probs["en"][arm]:
                cumul = np.r_[0, np.cumsum(sequence, dtype=np.float64)]
                end = np.arange(1, len(sequence) + 1)
                start = np.maximum(0, end - 5)
                smoothed.append((cumul[end] - cumul[start]) / (end - start))
            labels, scores = map(np.concatenate, _labeled(clips["en"], smoothed, 160, 1))
            matched["smooth"]["5"] = operating_points(labels, scores)["matched"]
    return {"by_arm": report, "drop_languages_confidence_1": drops}, calibration, clips["it"][:30]


def _false_alarms(probs, threshold):
    hits = [values >= threshold for values in probs]
    return {"frame_fa": sum(np.count_nonzero(row) for row in hits) / sum(map(len, hits)),
            "clip_fa": sum(bool(row.any()) for row in hits) / len(hits)}


def _matched_fa(probs, matched):
    strict = _false_alarms(probs, matched["strict_threshold"])
    lenient = _false_alarms(probs, matched["lenient_threshold"])
    weight = matched["lenient_weight"]
    return {key: (1 - weight) * strict[key] + weight * lenient[key] for key in strict}


def _nonspeech(experiment, group, clips, calibration):
    probs = experiment.score(group, clips)
    return {
        arm: {
            "clips": len(clips),
            "frames": sum(map(len, probs[arm])),
            "thresholds": [{"threshold": threshold, **_false_alarms(probs[arm], threshold)}
                           for threshold in thresholds],
            "matched_en_conf1_miss_05": _matched_fa(probs[arm], calibration[arm]),
            "matched_deterministic": _false_alarms(
                probs[arm], calibration[arm]["deterministic_threshold"]),
        }
        for arm, (_, thresholds) in ARMS.items()
    }


def noise_screen(experiment, datasets, calibration, italian):
    sources = {category: [Clip(path.stem, read_audio(path, limit=10)) for path in datasets[category]]
               for category in ("noise", "music")}
    musan = {category: _nonspeech(experiment, f"musan/{category}", clips, calibration)
             for category, clips in sources.items()}
    drop = {}
    for arm in ARMS:
        if arm.startswith("ten"):
            exceeded = [category for category, summary in musan.items()
                        if summary[arm]["matched_en_conf1_miss_05"]["frame_fa"]
                        > summary["silero_v6"]["matched_en_conf1_miss_05"]["frame_fa"]]
            drop[arm] = exceeded

    rng = np.random.default_rng(SEED)
    mixtures = {20: [], 10: [], 5: []}
    for clean in italian:
        noise = sources["noise"][int(rng.integers(len(sources["noise"])))]
        offset = int(rng.integers(max(1, len(noise.audio) - len(clean.audio) + 1)))
        bed = noise.audio[(np.arange(len(clean.audio)) + offset) % len(noise.audio)]
        for db, clips in mixtures.items():
            audio, clean_component, bed_component = mix_snr(clean.audio, bed, db)
            measured = 10 * np.log10(np.mean(clean_component**2) / np.mean(bed_component**2))
            clips.append(Clip(clean.id, audio, clean.labels, clean.confidence,
                              {"noise_id": noise.id, "noise_offset_samples": offset,
                               "snr_db": db, "measured_snr_db": measured}))
    noisy = {}
    for db, clips in mixtures.items():
        scores = experiment.score(f"noisy_it/{db}", clips)
        noisy[str(db)] = {}
        for arm, (hop, thresholds) in ARMS.items():
            summaries = {}
            for confidence in (1, 0):
                labels, probs = map(np.concatenate, _labeled(clips, scores[arm], hop, confidence))
                summaries[str(confidence)] = _frame_summary(labels, probs, thresholds)
                summaries[str(confidence)]["matched_en_conf1_miss_05"] = rates(
                    labels, probs, calibration[arm]["deterministic_threshold"])
            noisy[str(db)][arm] = summaries
    return {"musan": musan, "noisy_it": noisy, "ten_early_drop_categories": drop}


def cs45_clips(rows, archive, extraction):
    import soundfile as sf

    extraction.mkdir(exist_ok=True)
    records = {}
    clips = []
    for row in rows:
        user, layout, pcm = (row[key] for key in ("user", "layout", "pcm"))
        name = user["recording_id"]
        if not re.fullmatch(r"rec-u-\d{4}", name):
            raise ValueError("Unexpected CS-45 recording ID")
        if name not in records:
            wav = extraction / f"{name}.wav"
            if not wav.exists():
                stream = archive.extractfile(wav.name)
                if stream is None:
                    raise ValueError("Missing CS-45 recording")
                with stream:
                    _atomic_write(wav, stream.read())
            records[name], rate = sf.read(wav, dtype="int16")
            if rate != RATE or records[name].ndim != 1:
                raise ValueError("Unexpected CS-45 source audio format")
        start, end = user["trim"]
        segment = records[name][start:end]
        if user["cut"] is not None:
            segment = segment[:user["cut"]]
        segment = segment.astype(np.float64)
        fade = min(user["fade"], len(segment))
        if fade:
            segment[-fade:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade)))
        onset, end = layout["user_onset"], layout["user_end"]
        if not (pcm["sample_rate"] == RATE and pcm["n_samples"] == layout["total"]
                and 0 <= onset < end <= layout["total"] and end - onset == len(segment)):
            raise ValueError(f"CS-45 timeline mismatch in {row['clip_id']}")
        audio = np.zeros(pcm["n_samples"], dtype="<i2")
        audio[onset:end] = np.rint(segment).astype("<i2")
        if sha(audio.tobytes()) != pcm["ch_sha256"][0]:
            raise ValueError(f"CS-45 user channel hash mismatch in {row['clip_id']}")
        clips.append(Clip(row["clip_id"], audio.astype(np.float32) / 32768,
                          meta={"family": row["family"], "label": row["label"]}))
    return clips


def esc_clips(datasets):
    groups = defaultdict(list)
    for subset in ("human", "urban"):
        for path in datasets[subset]:
            for row in parquet_rows(path, ["file", "label", "audio"]):
                category = row["label"].lower()
                if subset == "human" and category not in HUMAN_SOUNDS:
                    continue
                group = category if subset == "human" else "urban"
                groups[group].append(Clip(Path(row["file"]).name, read_audio(io.BytesIO(row["audio"]["bytes"])),
                                          meta={"category": category}))
    if set(groups) != HUMAN_SOUNDS | {"urban"}:
        raise ValueError("ESC-50 categories missing")
    return {group: sorted(clips, key=lambda clip: clip.id) for group, clips in groups.items()}


def grid(arm, matched=None):
    _, thresholds = ARMS[arm]
    if arm == "firered_stream_vad":
        dimensions = ((1, 5), (50, 80, 200), (100, 200, 400, 700), (50, 100))
    else:
        dimensions = ((1,), (100, 250), (100, 300, 700, 1200), (30, 100))
    for window, speech, silence, pad in product(*dimensions):
        anchor = None if matched is None else matched[str(window)]["deterministic_threshold"]
        for threshold in dict.fromkeys((*thresholds, anchor) if anchor is not None else thresholds):
            yield {
                "threshold": threshold, "smooth_window": window, "min_speech_ms": speech,
                "min_silence_ms": silence, "pad_start_ms": pad,
                "pad_end_ms": 0 if arm == "firered_stream_vad" else pad,
            }


def _decode_turn(probabilities, hop, clip_length, params):
    segments = _segments(probabilities, hop / 16, **params)
    return [(left, min(right, clip_length), min(done, clip_length) if done is not None else None)
            for left, right, done in segments if left < clip_length]


def turn_metrics(clips, rows, probs, hop, params, retain=False):
    counts = defaultdict(int)
    latency, decision_latency = [], []
    items = {}
    for clip, row, probabilities in zip(clips, rows, probs, strict=True):
        segments = _decode_turn(probabilities, hop, len(clip.audio) / RATE, params)
        gold = row["gold"]
        start, end = gold["user_speech_start_s"], gold["user_speech_end_s"]
        overlapping = [(left, right, done) for left, right, done in segments if left < end and right > start]
        record = {"segments_start_end_confirmed_s": segments}
        if start is not None:
            clipped = not overlapping or overlapping[0][0] > start + 0.05
            counts["onset_n"] += 1
            counts["onset_clipped"] += clipped
            record["onset_clipped"] = bool(clipped)
        if row["family"] == "CTX_BC" and row["label"] == "backchannel":
            counts["bc_n"] += 1
            counts["bc_miss"] += not overlapping
            if end - start < 0.25 - 1e-9:
                counts["short_n"] += 1
                counts["short_miss"] += not overlapping
            record["backchannel_miss"] = not overlapping
        if row["family"] == "CUT_IC" and row["label"] == "incomplete":
            hold_end = gold["hold_window_s"][1]
            false_cut = any(done is not None and start <= done < hold_end for _, _, done in segments)
            counts["incomplete_n"] += 1
            counts["false_cut"] += false_cut
            record["false_cut"] = false_cut
        if row["label"] == "complete":
            counts["complete_n"] += 1
            counts["complete_miss"] += not overlapping
            if overlapping:
                _, right, done = overlapping[-1]
                latency.append(right - end)
                record["eot_latency_s"] = right - end
                if done is not None:
                    decision_latency.append(done - end)
        if retain:
            items[clip.id] = record

    summary = {}
    for name, numerator, denominator in (
        ("backchannel_miss", "bc_miss", "bc_n"), ("sub250ms_backchannel_miss", "short_miss", "short_n"),
        ("onset_clipping", "onset_clipped", "onset_n"), ("false_cut", "false_cut", "incomplete_n"),
        ("complete_miss", "complete_miss", "complete_n"),
    ):
        total = counts[denominator]
        summary[name] = {"rate": counts[numerator] / total if total else None,
                         "count": counts[numerator], "n": total}
    for name, delays in (("eot_latency_s", latency), ("eot_decision_latency_s", decision_latency)):
        summary[name] = {"n": len(delays), "median": float(np.median(delays)) if delays else None,
                         "p95": float(np.quantile(delays, .95)) if delays else None,
                         "mean_absolute": float(np.mean(np.abs(delays))) if delays else None}
    if retain:
        summary["items"] = items
    return summary


def _selection_key(metrics):
    errors = [metrics[name]["rate"] for name in
              ("false_cut", "backchannel_miss", "complete_miss", "onset_clipping")]
    delay = metrics["eot_latency_s"]["mean_absolute"]
    return (sum(1 if value is None else value for value in errors),
            math.inf if delay is None else delay)


def turn_screen(experiment, datasets, calibration):
    with CLIPS.open() as stream:
        rows = [json.loads(line) for line in stream]
    splits = {split: [row for row in rows if row["split"] == split]
              for split in ("selection", "confirmation")}
    if [len(rows) for rows in splits.values()] != [116, 108]:
        raise ValueError("Unexpected CS-45 split sizes")

    report, chosen = {}, {}
    with tarfile.open(ARCHIVE) as archive:
        selection = cs45_clips(splits["selection"], archive, ROOT / "cs45_all")
        probabilities = experiment.score("cs45/selection", selection)
        for arm, (hop, _) in ARMS.items():
            anchors = calibration[arm]["smooth"]
            scored = []
            for params in grid(arm, anchors):
                metrics = turn_metrics(selection, splits["selection"], probabilities[arm], hop, params)
                scored.append({"params": params, "metrics": metrics})
            matched = [entry for entry in scored if entry["params"]["threshold"]
                       == anchors[str(entry["params"]["smooth_window"])]["deterministic_threshold"]]
            winner = min(matched, key=lambda entry: _selection_key(entry["metrics"]))
            chosen[arm] = winner["params"]
            report[arm] = {"selection_grid": scored, "selected": winner}

        print("Stage 3 parameters frozen. Scoring CS-45 confirmation.", flush=True)
        check_thermal()
        confirmation = cs45_clips(splits["confirmation"], archive, ROOT / "cs45_all")
        probabilities = experiment.score("cs45/confirmation", confirmation)
        for arm, (hop, _) in ARMS.items():
            report[arm]["confirmation"] = turn_metrics(
                confirmation, splits["confirmation"], probabilities[arm], hop, chosen[arm], retain=True)

    esc = {}
    for group, clips in esc_clips(datasets).items():
        scored = _nonspeech(experiment, f"esc50/{group}", clips, calibration)
        for arm, (hop, _) in ARMS.items():
            nonempty = sum(bool(_decode_turn(
                experiment.posteriors[f"esc50/{group}"][clip.id][arm]["probs"], hop,
                len(clip.audio) / RATE, chosen[arm])) for clip in clips)
            scored[arm]["selected_segment_clip_fa"] = nonempty / len(clips)
        esc[group] = scored
    return {"cs45": report, "esc50": esc}


def _atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run(datasets, dependencies, cores):
    runner_hash = file_sha(Path(__file__))
    temperatures = {"before_stage_1": check_thermal()}
    with ExitStack() as stack:
        # Lock an existing experiment input without leaving a lock artifact.
        lock = stack.enter_context(CLIPS.open())
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = {"silero": Silero(), "ten": Ten(), "firered": FireRed()}
        stack.callback(models["firered"].close)
        experiment = Experiment(models)
        print("Stage 1: four-language confidence-stratified screen.", flush=True)
        language, calibration, italian = language_screen(experiment, datasets)
        temperatures["before_stage_2"] = check_thermal()
        print("Stage 2: MUSAN noise and music, and noisy Italian.", flush=True)
        noise = noise_screen(experiment, datasets, calibration, italian)
        temperatures["before_stage_3"] = check_thermal()
        print("Stage 3: CS-45 selection and confirmation, and ESC-50.", flush=True)
        turns = turn_screen(experiment, datasets, calibration)
        temperatures["after_stage_3"] = check_thermal()
        manifest = receipt_json({
            "seed": SEED, "pcm_format": "16000 Hz mono signed little-endian PCM16",
            "clips": experiment.manifest,
        }, compact=True).encode()
        receipt = {
            "task": "CS-22.V1",
            "seed": SEED,
            "affinity": cores,
            "hip_visible_devices": "-1",
            "native_thread_limit": 1,
            "max_k10temp_c_by_checkpoint": temperatures,
            "gpu_library_count": 0,
            "dependencies": dependencies,
            "pins": {"silero": "v6", "ten": "d68ab71c", "firered": "f965baa5",
                     "firered_runtime": "2aa8d766"},
            "model_sha256": {key: file_sha(path) for key, path in MODELS.items()},
            "library_sha256": {key: file_sha(path) for key, path in LIBS.items()},
            "runner_sha256": runner_hash,
            "cs45_manifest_sha256": file_sha(CLIPS),
            "pcm_manifest_sha256": sha(manifest),
            "calibration": calibration,
            "protocol": {
                "alignment": "nearest native center on 512-sample labels",
                "stage1_ci": "2000 independent clip-cluster bootstrap draws; confidence=1 gates",
                "stage2_match": "expected rates under interpolation between EN ROC decisions",
                "stage3_match": "closest deterministic EN 5% miss vertex for each smoothing window",
                "selection": "minimum sum of four error rates, then mean absolute EOT boundary error",
                "confirmation": "one evaluation per arm and hop at frozen selection parameters",
                "gates": "flag disqualifications while completing requested diagnostic grid",
                "fire_red_pad_end_ms": 0,
                "reference": "pinned Silero v6",
            },
            "stage1": language,
            "stage2": noise,
            "stage3": turns,
            "cs4_human_confirmation_status": "AWAITING_HUMAN_PCM_RECORDING",
            "replacement_decision": "retain_silero_pending_human_confirmation",
            "inference_failures": experiment.failures,
            "frame_posteriors": experiment.posteriors,
        }
        receipt_data = receipt_json(receipt, compact=True).encode()
        _atomic_write(ROOT / "CS-22-V1-PCM-MANIFEST.json", manifest)
        _atomic_write(ROOT / "CS-22-V1-VAD-GRID-RECEIPT.json", receipt_data)
        print("Wrote the VAD grid receipt and PCM manifest.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        cores = check_affinity() if args.run else None
        datasets, dependencies = validate_inputs()
        if args.dry_run:
            print("CS-22.V1 dry run: all local inputs validated; 0 GPU libraries.")
            print("Stage 1: 60 clips each for EN/IT/DE/FR, split by label confidence.")
            print(f"Stage 2: {len(datasets['noise'])} MUSAN noise and {len(datasets['music'])} music "
                  "clips; 30 Italian clips each at 20/10/5 dB.")
            print("Stage 3: CS-45 selection (116), frozen confirmation (108), and ESC-50.")
            print("Live guard: HIP_VISIBLE_DEVICES=-1, 1–4 CPUs from 32–39, k10temp <= 75.0 C.")
            return 0
        run(datasets, dependencies, cores)
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"CS-22.V1: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
