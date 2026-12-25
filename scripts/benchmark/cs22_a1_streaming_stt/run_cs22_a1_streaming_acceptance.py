"""Run CS-22.A1 on the local CPU-only STT builds."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tarfile
import tempfile
import time
import unicodedata
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRATCH = ROOT / "cs45_20"
RECEIPT = ROOT / "CS-22-A1-STREAMING-STT-ACCEPTANCE-RECEIPT.json"
BUILDS = Path("/mnt/raid0/llm/tmp/s1_cs8_stt4")
TRANSCRIBE = BUILDS / "transcribe.cpp/build-cpu/bin/transcribe-cli"
CRISP = BUILDS / "CrispASR/build-cpu/bin/crispasr"
STT4_RECEIPT = BUILDS / "CS-8-STT4-MI210-HIP-RUNNERS.json"
MODELS = Path("/mnt/raid0/llm/models")
F32 = MODELS / "nemotron-3.5-asr-streaming-0.6b-F32.gguf"
Q8 = MODELS / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
EN = (MODELS / "cs8-handy-computer--nemotron-speech-streaming-en-0.6b-gguf"
      / "nemotron-speech-streaming-en-0.6b-Q8_0.gguf")
CRISP_MODEL = (MODELS / "cstr-nemotron-3.5-asr-streaming-0.6b-GGUF"
               / "nemotron-3.5-asr-streaming-0.6b-q8_0.gguf")
CORPUS = Path("/workspace/repos/epyc-inference-research/data/turn-taking-cs45-v1")
MANIFEST = CORPUS / "manifest/clips.jsonl"
ARCHIVE = CORPUS / "audio/synth/user.tar"
PRIOR = Path("/workspace/artifacts/compute/codex3-results-filing-1633-20261031/cs22-aggregate.json")
CORES = frozenset(range(32, 40))
RIGHTS = (0, 3, 6, 13)
RATE = 16000
PLAN = {
    "node": 1, "cores": "32-39", "threads": 4, "HIP_VISIBLE_DEVICES": "-1",
    "max_k10temp_c": 75.0, "clips": 20, "attention_rights": RIGHTS,
    "f32_cache_pairs": 80, "f32_offline_comparisons": 80, "q8_pairs": 80,
    "silence_seconds": 600, "eos_wav_seconds": [1, 2, 5],
    "startup_menu_probes": 19,
}
BARE_INTEGER = re.compile(r"(?<![\w.+-])-?[0-9]{12,19}(?!\w|\.[0-9])")
GPU_LIBRARY = re.compile(
    r"\b(?:lib(?:amdhip|hip|hsa-runtime|hsakmt|roc|amd_comgr|cuda|cudnn|cublas|"
    r"OpenCL|vulkan|ze_loader|sycl|nvidia|drm_amdgpu)|libggml-(?:hip|rocm|cuda|vulkan|metal|sycl|opencl))"
    r"[^\s/]*\.so\b", re.IGNORECASE,
)
TOKEN_ROW = re.compile(r" +\[ *-?\d+\.\d+ -> *-?\d+\.\d+\] p=\S+ (.*)")
FULL_AUDIO = "full-audio / library-internal streaming"


@dataclass(frozen=True)
class Decoded:
    text: str
    tokens: tuple[str, ...]


def parse_output(output: str, *, tokens_required: bool = True) -> Decoded:
    lines = output.splitlines()
    start = max((i for i, line in enumerate(lines) if line == "run: ok"), default=-1)
    if start < 0:
        raise ValueError("Missing run: ok")
    texts = [line[6:] for line in lines[start + 1:] if line.startswith("text: ")]
    if not texts:
        raise ValueError("Missing final text line")
    tokens = []
    if tokens_required:
        headers = [i for i in range(start + 1, len(lines))
                   if re.fullmatch(r"tokens: [0-9]+", lines[i])]
        if len(headers) != 1:
            raise ValueError("Expected one tokens block")
        index = headers[0]
        count = int(lines[index].split()[1])
        for line in lines[index + 1:index + 1 + count]:
            match = TOKEN_ROW.fullmatch(line)
            if not match:
                raise ValueError("Malformed token row")
            tokens.append(match[1])
        if len(tokens) != count:
            raise ValueError("Incomplete token block")
    return Decoded("" if texts[-1] == "(empty)" else texts[-1], tuple(tokens))


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"<[a-z]{2,3}-[a-z]{2}>", " ", normalized)
    return re.findall(r"[^\W_]+", normalized.replace("'", "").replace("’", ""))


def distance(reference, hypothesis) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, observed in enumerate(hypothesis, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (expected != observed)))
        row = next_row
    return row[-1]


def wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    expected = words(reference)
    if not expected:
        raise ValueError("Empty normalized reference")
    return distance(expected, words(hypothesis)), len(expected)


def paired_metrics(rows: list[dict]) -> dict:
    metrics = {}
    for split in ("overall", "selection", "confirmation"):
        group = [row for row in rows if split == "overall" or row["split"] == split]
        total = sum(row["reference_words"] for row in group)
        f32 = sum(row["f32_errors"] for row in group)
        q8 = sum(row["q8_errors"] for row in group)
        metrics[split] = {
            "pairs": len(group), "reference_words": total,
            "f32_wer": f32 / total, "q8_wer": q8 / total,
            "q8_minus_f32_wer_pp": 100 * (q8 - f32) / total,
            "q8_f32_token_match_rate": sum(row["q8_tokens_exact_match"] for row in group) / len(group),
        }
    return metrics


def compare(first: Decoded, second: Decoded) -> dict:
    return {
        "tokens_exact_match": first.tokens == second.tokens,
        "text_exact_match": first.text == second.text,
        "mismatch_count": distance(first.tokens, second.tokens),
    }


def select_clips(manifest: Path) -> list[dict]:
    selected = {}
    clip_ids = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        recording = row["user"]["recording_id"]
        clip_id = row["clip_id"]
        if not clip_id or clip_id in clip_ids:
            raise ValueError("Missing or repeated clip_id")
        clip_ids.add(clip_id)
        if not re.fullmatch(r"rec-u-[0-9]{4}", recording):
            continue
        reference = row["text"]["user_full"]
        split = row["split"]
        if split not in {"selection", "confirmation"} or not words(reference):
            raise ValueError(f"Invalid manifest metadata for {clip_id}")
        selected.setdefault(recording, {
            "clip_id": clip_id, "recording_id": recording, "split": split, "user_full": reference,
        })
    clips = [selected[key] for key in sorted(selected)[:20]]
    if len(clips) != 20 or {clip["split"] for clip in clips} != {"selection", "confirmation"}:
        raise ValueError("Expected 20 unique recordings spanning both splits")
    return clips


def check_wav(source: wave.Wave_read) -> None:
    if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
        raise ValueError("Expected 16 kHz mono s16le WAV")


def extract_clips(clips: list[dict]) -> None:
    SCRATCH.mkdir(exist_ok=True)
    with tarfile.open(ARCHIVE, "r:*") as archive:
        for clip in clips:
            name = clip["recording_id"] + ".wav"
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError(f"Expected regular tar member {name}")
            with archive.extractfile(member) as source:
                data = source.read()
            path = SCRATCH / name
            path.write_bytes(data)
            with wave.open(str(path)) as source:
                check_wav(source)
                if not source.getnframes():
                    raise ValueError(f"Empty WAV {name}")
            clip["wav_sha256"] = hashlib.sha256(data).hexdigest()


def build_wav(source: Path, destination: Path, *, silence_s: float = 0,
              duration_s: float | None = None) -> None:
    with wave.open(str(source)) as speech:
        check_wav(speech)
        prefix = round(silence_s * RATE)
        total = prefix + speech.getnframes() if duration_s is None else round(duration_s * RATE)
        if prefix < 0 or total <= prefix:
            raise ValueError("WAV length must leave room for speech")
        pcm = speech.readframes(min(total - prefix, speech.getnframes()))
    with wave.open(str(destination), "wb") as target:
        target.setparams((1, 2, RATE, total, "NONE", "not compressed"))
        for frames, data in ((prefix, pcm), (total - prefix - len(pcm) // 2, b"")):
            while frames:
                count = min(frames, RATE)
                target.writeframesraw(bytes(2 * count))
                frames -= count
            target.writeframesraw(data)


def validate_menu(model: Path, right: int, rc: int, stderr: str) -> dict:
    trained = {F32: RIGHTS, EN: (0, 1, 6, 13)}[model]
    accepted = right in trained
    expected_message = (
        "--stream-att-right must be >= 0" if right < 0 else "not in model's training menu"
    )
    refusal = not accepted and expected_message in stderr
    return {
        "right": right, "returncode": rc, "expected_accept": accepted,
        "passed": rc == 0 if accepted else rc > 0 and refusal,
        "refusal_diagnostic": expected_message if refusal else None,
        "spec_discrepancy": model == F32 and right == 1,
    }


def affinity_guard(affinity: set[int]) -> None:
    if affinity != CORES:
        raise ValueError(f"Expected exact CPU affinity 32-39, got {sorted(affinity)}")


def verify_topology() -> None:
    root = Path("/sys/devices/system/cpu")
    caches = set()
    for cpu in CORES:
        path = root / f"cpu{cpu}"
        if not (path / "node1").is_dir():
            raise ValueError(f"CPU {cpu} is outside NUMA node 1")
        caches.add((path / "cache/index3/shared_cpu_list").read_text().strip())
    if len(caches) != 1:
        raise ValueError("CPU 32-39 do not share one L3")


def thermal_guard(temperatures: list[float]) -> float:
    if not temperatures or any(not math.isfinite(t) or t > 75.0 for t in temperatures):
        raise ValueError(f"k10temp readings missing or above 75.0 C: {temperatures}")
    return max(temperatures)


def temperature() -> float:
    return thermal_guard([
        int(sensor.read_text()) / 1000
        for hwmon in Path("/sys/class/hwmon").glob("hwmon*")
        if (hwmon / "name").read_text().strip() == "k10temp"
        for sensor in hwmon.glob("temp*_input")
    ])


def cpu_environment() -> dict:
    return dict(os.environ, HIP_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4",
                LC_ALL="C", LD_LIBRARY_PATH="", LD_PRELOAD="")


def preflight() -> tuple[list[dict], dict]:
    clips = select_clips(MANIFEST)
    with tarfile.open(ARCHIVE, "r:*") as archive:
        for clip in clips:
            if not archive.getmember(clip["recording_id"] + ".wav").isfile():
                raise ValueError("Expected a regular clip archive member")
    libraries = {}
    for binary, rev in ((TRANSCRIBE, "db678a03"), (CRISP, "2aa8d766")):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"Missing executable: {binary}")
        revision = subprocess.check_output(
            ["git", "-C", str(binary.parents[2]), "rev-parse", "HEAD"], text=True
        ).strip()
        if not revision.startswith(rev):
            raise ValueError(f"Unexpected source revision for {binary.name}: {revision}")
        ldd = subprocess.check_output(["ldd", binary], text=True, env=cpu_environment())
        if "not found" in ldd or GPU_LIBRARY.search(ldd):
            raise ValueError(f"GPU or unresolved library for {binary.name}")
        libraries[binary.name] = {"gpu_hip_library_count": 0, "source_revision": revision,
                                  "ldd_libraries": [line.split()[0] for line in ldd.splitlines()]}
    for model in (F32, Q8, EN, CRISP_MODEL):
        if not model.is_file():
            raise ValueError(f"Missing model: {model}")
    return clips, libraries


def serialize_receipt(value: dict) -> str:
    def round_floats(item):
        if isinstance(item, float):
            return round(item, 6)
        if isinstance(item, dict):
            return {key: round_floats(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [round_floats(val) for val in item]
        return item

    text = json.dumps(round_floats(value), indent=2, allow_nan=False) + "\n"
    if BARE_INTEGER.search(text):
        raise ValueError("Receipt contains a bare 12–19 digit integer")
    return text


def load_prior() -> dict:
    prior = json.loads(PRIOR.read_text())
    record, = (row for row in prior["realtime"] if row["name"] == "soak28800")
    if (round(record["actual_wall_s"], 3) != 28805.347
            or record["continuous_silence_span_pass"] is not True
            or not re.fullmatch(r"[a-f0-9]{64}", prior["native_sha256"])):
        raise ValueError("Unexpected prior soak evidence")
    return {
        "prior_8h_soak_cited": True, "new_8h_soak_run": False,
        "source": str(PRIOR), "realtime": record, "native_sha256": prior["native_sha256"],
        "hours": record["actual_wall_s"] / 3600,
    }


@dataclass
class ProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    wall_s: float
    final_after_eos_s: float | None = None


class Runner:
    def __init__(self):
        self.peak_temperature_c = 0.0

    def execute(self, args, *, timeout: int = 120, eos_ms: int | None = None) -> ProcessResult:
        affinity_guard(os.sched_getaffinity(0))
        self.peak_temperature_c = max(self.peak_temperature_c, temperature())
        env = dict(cpu_environment(), CRISPASR_NEMOTRON_CONTEXT_PRESET="0")
        started = time.monotonic()
        if eos_ms is None:
            try:
                process = subprocess.run(args, check=False, capture_output=True, text=True, errors="replace",
                                         env=env, timeout=timeout)
                result = ProcessResult(process.returncode, process.stdout, process.stderr,
                                       time.monotonic() - started)
            except subprocess.TimeoutExpired:
                result = ProcessResult(None, "", "", time.monotonic() - started)
        else:
            result = self.timed_finalize(args, env, started, timeout, eos_ms)
        self.peak_temperature_c = max(self.peak_temperature_c, temperature())
        return result

    @staticmethod
    def timed_finalize(args, env, started, timeout, eos_ms) -> ProcessResult:
        last_feed = re.compile(rf" +feed\[ *\d+\]: input={eos_ms} ms ")

        def read_stdout(pipe):
            lines = []
            feed_at = final_at = None
            for line in pipe:
                received = time.monotonic()
                lines.append(line)
                if last_feed.match(line):
                    feed_at = received
                elif line.startswith("text: "):
                    final_at = received
            elapsed = None if feed_at is None or final_at is None else final_at - feed_at
            return "".join(lines), elapsed

        with tempfile.TemporaryFile() as errors, ThreadPoolExecutor(max_workers=1) as reader:
            with subprocess.Popen(["stdbuf", "-oL", *args], stdout=subprocess.PIPE,
                                  stderr=errors, text=True, errors="replace", env=env) as process:
                output = reader.submit(read_stdout, process.stdout)
                try:
                    rc = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    rc = None
                stdout, latency = output.result()
            errors.seek(0)
            return ProcessResult(rc, stdout, errors.read().decode(errors="replace"),
                                 time.monotonic() - started, latency)

    def decode(self, model, wav, right, chunk, *, tokens=True, diagnostics=False,
               timeout=120, eos_ms=None):
        args = [str(TRANSCRIBE), "-m", str(model), "--backend", "cpu", "--threads", "4"]
        if not diagnostics:
            args.append("-q")
        if tokens:
            args.extend(["--timestamps", "token", "--raw-tokens"])
        if chunk is not None:
            args.extend(["--stream-chunk-ms", str(chunk), "--stream-att-right", str(right)])
        return self.execute([*args, str(wav)], timeout=timeout, eos_ms=eos_ms)


def decode_result(result: ProcessResult) -> Decoded:
    if result.returncode != 0:
        raise ValueError(f"transcribe-cli failed (returncode={result.returncode})")
    return parse_output(result.stdout)


def probe_crisp(runner: Runner, wav: Path) -> dict:
    result = runner.execute([str(CRISP), "-ng", "-t", "4", "--chunk-seconds", "0",
                             "-m", str(CRISP_MODEL), str(wav)])
    preset = "context preset 0 (L=56, R=3)"
    confirmed = result.returncode == 0 and FULL_AUDIO in result.stderr and preset in result.stderr
    return {
        "revision": "2aa8d766",
        "verdict": "EXCLUDED_FROM_STREAMING_L1_T1" if confirmed else "EXCLUSION_PROBE_FAILED",
        "reason": "no_incremental_80ms_cache_api_or_att_context_selector",
        "reason_scope": "Nemotron file CLI invocation",
        "internal_incremental_api": "nemotron_stream_append",
        "preset_selector_environment": "CRISPASR_NEMOTRON_CONTEXT_PRESET=0",
        "stderr_evidence": [marker for marker in (FULL_AUDIO, preset) if marker in result.stderr],
        "returncode": result.returncode,
    }


def run_matrix(runner: Runner, clips: list[dict]) -> dict:
    rows = []
    for right in RIGHTS:
        print(f"Check (a), R={right}", flush=True)
        for clip in clips:
            wav = SCRATCH / (clip["recording_id"] + ".wav")
            row = {key: clip[key] for key in ("clip_id", "split", "recording_id")}
            row["right"] = right
            variants = [(F32, 80), (F32, 60000), (F32, None), (Q8, 80)]
            outputs = [runner.decode(model, wav, right, chunk) for model, chunk in variants]
            try:
                f32, buffer, offline, q8 = map(decode_result, outputs)
                f32_errors, count = wer_counts(clip["user_full"], f32.text)
                q8_errors, _ = wer_counts(clip["user_full"], q8.text)
                row.update({
                    "f32_cache_comparison": compare(f32, buffer),
                    "f32_offline_comparison": compare(f32, offline),
                    "q8_tokens_exact_match": q8.tokens == f32.tokens,
                    "f32_errors": f32_errors, "q8_errors": q8_errors, "reference_words": count,
                    "f32_wer": f32_errors / count, "q8_wer": q8_errors / count,
                    "q8_minus_f32_wer_pp": 100 * (q8_errors - f32_errors) / count,
                })
            except ValueError as exc:
                row.update(error=str(exc), returncodes=[output.returncode for output in outputs])
            rows.append(row)
    scored = [row for row in rows if "reference_words" in row]
    groups = {str(right): [row for row in scored if row["right"] == right] for right in RIGHTS}
    metrics = {
        label: paired_metrics(group)
        for label, group in {"all_rights": scored, **groups}.items()
        if {row["split"] for row in group} == {"selection", "confirmation"}
    }
    mismatches = [row for row in scored if not (
        row["f32_cache_comparison"]["tokens_exact_match"]
        and row["f32_cache_comparison"]["text_exact_match"]
    )]
    return {
        "pairs": rows, "scored_pairs": len(scored), "f32_cache_mismatched_pairs": len(mismatches),
        "passed": len(scored) == 80 and not mismatches, "paired_micro_wer": metrics,
        "offline_right_applied": False,
        "offline_note": "Offline single-pass uses the native default context.",
        "wer_normalization": "Unicode NFKC, casefold, strip language tags and apostrophes, alphanumeric words",
    }


def run_silence_and_eos(runner: Runner, clip: dict, prior: dict) -> dict:
    print("Check (b), silence soak and EOS", flush=True)
    speech = SCRATCH / (clip["recording_id"] + ".wav")
    soak = SCRATCH / "silence-600s-then-speech.wav"
    build_wav(speech, soak, silence_s=600)
    utterances = {}
    for duration in (1, 2, 5):
        path = SCRATCH / f"eos-{duration}s.wav"
        build_wav(speech, path, duration_s=duration)
        utterances[duration] = path

    rows = []
    for model in (Q8, F32):
        for duration, wav in [(None, soak), *utterances.items()]:
            result = runner.decode(model, wav, 6, 80, tokens=False, timeout=900 if duration is None else 120,
                                   eos_ms=None if duration is None else duration * 1000)
            ok = result.returncode == 0 and "run: ok" in result.stdout.splitlines()
            transcript = parse_output(result.stdout, tokens_required=False).text if ok else ""
            row = {
                "model": model.name, "returncode": result.returncode,
                "wall_s": result.wall_s, "run_ok": ok, "transcript_nonempty": bool(words(transcript)),
            }
            if duration is None:
                match = words(transcript) == words(clip["user_full"])
                row.update(silence_s=600, reference_match=match, wedged=result.returncode is None,
                           passed=ok and match)
            else:
                latency = result.final_after_eos_s
                row.update(duration_s=duration, final_after_eos_s=latency,
                           passed=ok and bool(words(transcript)) and latency is not None and 0 <= latency <= 1)
            rows.append(row)
    return {
        "clip_id": clip["clip_id"], "rows": rows, "passed": all(row["passed"] for row in rows),
        "eos_timing_method": "Line-buffered monotonic observation from final feed completion to final text.",
        "realtime_paced_input": False, "threshold_s": 1.0, **prior,
    }


def run_menus(runner: Runner, wav: Path) -> dict:
    print("Check (c), startup menus", flush=True)
    rows = {}
    for model, candidates in ((F32, (-1, 0, 1, 2, 3, 4, 6, 7, 13, 14)),
                              (EN, (-1, 0, 1, 2, 3, 6, 7, 13, 14))):
        probes = []
        for right in candidates:
            result = runner.decode(model, wav, right, 80, tokens=False, diagnostics=True)
            if result.returncode is None:
                probes.append({"right": right, "passed": False, "timeout": True})
            else:
                probes.append(validate_menu(model, right, result.returncode, result.stderr))
        rows[model.name] = probes
    return {
        "probes": rows, "passed": all(row["passed"] for probes in rows.values() for row in probes),
        "f32_a1_spec_menu": [0, 1, 3, 6, 13], "f32_training_menu": RIGHTS,
        "f32_spec_discrepancy": True, "en_training_menu": [0, 1, 6, 13],
    }


def run_acceptance(clips: list[dict], libraries: dict) -> dict:
    affinity_guard(os.sched_getaffinity(0))
    verify_topology()
    prior = load_prior()
    temperature()
    extract_clips(clips)
    runner = Runner()
    clip = clips[0]
    wav = SCRATCH / (clip["recording_id"] + ".wav")
    crisp = probe_crisp(runner, wav)
    matrix = run_matrix(runner, clips)
    silence = run_silence_and_eos(runner, clip, prior)
    menus = run_menus(runner, wav)
    accepted = matrix["passed"] and silence["passed"] and menus["passed"]
    return {
        "task": "CS-22.A1", "plan": PLAN, "binaries": libraries,
        "peak_sampled_k10temp_c": runner.peak_temperature_c, "corpus": clips,
        "runners": {
            "transcribe.cpp": {
                "revision": "db678a03", "eligibility": "ELIGIBLE",
                "verdict": "PASS" if accepted else "FAIL",
            },
            "CrispASR": crisp,
            "NeMo-Speech.cpp": {
                "revision": "2bdfb03b", "verdict": "EXCLUDED_BUILD_BLOCKED",
                "reason": "missing_host_libsentencepiece", "binary_absent": True,
                "evidence": str(STT4_RECEIPT),
                "evidence_scope": "Prior CS-8.STT2 / M13 build record",
            },
        },
        "check_a": matrix, "check_b": silence, "check_c": menus,
        "passed": accepted and crisp["verdict"] == "EXCLUDED_FROM_STREAMING_L1_T1",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        clips, libraries = preflight()
        if args.dry_run:
            print(serialize_receipt({"mode": "dry-run", "plan": PLAN, "binaries": libraries,
                                     "recording_ids": [clip["recording_id"] for clip in clips]}), end="")
            return 0
        receipt = run_acceptance(clips, libraries)
        serialized = serialize_receipt(receipt)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=RECEIPT.parent,
                                         delete_on_close=False) as target:
            target.write(serialized)
            target.close()
            Path(target.name).replace(RECEIPT)
        print(f"{'PASS' if receipt['passed'] else 'FAIL'} {RECEIPT}")
        return 0 if receipt["passed"] else 1
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"CS-22.A1: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
