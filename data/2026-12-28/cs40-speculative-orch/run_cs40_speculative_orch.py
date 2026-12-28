#!/mnt/raid0/llm/epyc-orchestrator/.venv/bin/python
"""Replay paired voice turns. Human fixtures are <turn-id>.wav, mono PCM16."""

import argparse
import asyncio
import io
import json
import math
import random
import re
import statistics
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx

sys.dont_write_bytecode = True
sys.path.insert(0, "/mnt/raid0/llm/epyc-orchestrator")

from src.voice.contracts import VoiceTurn
from src.voice.d5_routing import (
    PromptRuleD5Policy,
    d5_local_response_for_turn,
)

STT = "http://127.0.0.1:9000/v1/audio/transcriptions"
TTS = "http://127.0.0.1:9002/v1/audio/speech"
HOP = 0.320
D5 = PromptRuleD5Policy()
FILLER = {"please", "thanks", "very", "much", "thank", "you"}
PIVOT = {"actually", "instead", "rather", "except", "no", "not", "never",
         "don't", "cannot", "can't", "forget", "avoid", "without", "but"}


@dataclass(frozen=True)
class Case:
    id: str
    kind: str
    opening: str
    tail: str = ""

    @property
    def text(self):
        return " ".join(filter(None, (self.opening, self.tail)))


def suite():
    openings = (
        "Explain why leaves change color",
        "Explain how bicycle gears work",
        "Explain how bees navigate home",
        "Suggest three inexpensive indoor hobbies",
        "Explain how solar panels work",
        "Explain why tides are predictable",
        "Compare swimming and walking workouts",
        "Suggest a vegetarian lentil dinner",
        "Explain how monthly budgets work",
        "Explain how libraries organize books",
        "Explain why bread dough rises",
        "Suggest ways to organize receipts",
    )
    pivots = (
        ("Suggest a weekend Rome itinerary", "actually make that Florence instead"),
        ("Suggest dinner recipes containing peanuts", "actually no peanuts at all"),
        ("Describe safe wool washing methods", "actually it is a silk scarf"),
        ("Suggest toddler birthday gift ideas", "actually for a retired teacher"),
        ("Compare trains and buses downtown", "instead compare bicycles and scooters"),
        ("Draft an apology to management", "actually do not apologize, just thank them"),
    )
    local = ("Hello", "Thanks", "Good morning", "Goodbye", "Stop", "Got it")
    return [
        *(Case(f"steady-{i:02}", "steady", text, "please thank you very much")
          for i, text in enumerate(openings, 1)),
        *(Case(f"pivot-{i:02}", "pivot", opening, tail)
          for i, (opening, tail) in enumerate(pivots, 1)),
        *(Case(f"local-{i:02}", "local", text) for i, text in enumerate(local, 1)),
    ]


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower().replace("’", "'"))


def route(text):
    turn = VoiceTurn("cs40", "cs40", b"", language="en", transcript=text)
    decision = D5.evaluate(turn)
    return decision.route_to_orchestrator, d5_local_response_for_turn(turn, decision)


def intent_matches(partial, final, threshold):
    """Allow recognition drift on filler, and reject new or changed content words."""
    first, last = words(partial), words(final)
    if not first or not last:
        return False
    shared = 0
    for left, right in zip(first, last):
        if left != right:
            break
        shared += 1
    return (
        shared / len(first) >= threshold
        and not PIVOT.intersection(last[shared:])
        and [word for word in first if word not in FILLER]
        == [word for word in last if word not in FILLER]
    )


@dataclass(frozen=True)
class Audio:
    pcm: bytes
    rate: int
    source: str

    @property
    def duration(self):
        return len(self.pcm) / (2 * self.rate)

    def wav(self, seconds):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as stream:
            stream.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
            stream.writeframes(self.pcm[:2 * round(seconds * self.rate)])
        return buffer.getvalue()

    @classmethod
    def human(cls, path):
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth()) != (1, 2):
                raise ValueError(f"{path} requires mono PCM16")
            pcm = stream.readframes(stream.getnframes())
            if not pcm:
                raise ValueError(f"{path} is empty")
            return cls(pcm, stream.getframerate(), "human_wav")


class Live:
    def __init__(self, client, url, model):
        self.client = client
        self.url = url
        self.model = model

    async def stt(self, case, audio, seconds, final=False):
        response = await self.client.post(
            STT, data={"language": "en", "response_format": "json"},
            files={"file": ("clip.wav", audio.wav(seconds), "audio/wav")},
        )
        response.raise_for_status()
        return response.json()["text"].strip()

    async def llm(self, prompt, generation):
        payload = {
            "messages": [
                {"role": "system", "content": "Answer aloud in one or two short sentences."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 96, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.model:
            payload["model"] = self.model
        async with self.client.stream("POST", self.url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                item = json.loads(data)
                usage = item.get("usage")
                if usage and isinstance(usage.get("completion_tokens"), int):
                    generation.reported_tokens = usage["completion_tokens"]
                for choice in item.get("choices", []):
                    delta = choice.get("delta", {})
                    generation.feed(delta.get("content") or "")
                    ids = choice.get("token_ids", delta.get("token_ids"))
                    if isinstance(ids, list):
                        generation.observed_tokens += len(ids)
                        generation.has_token_ids = True
        raise RuntimeError("chat SSE ended before [DONE]")

    async def tts(self, text, first_only):
        async with self.client.stream(
            "POST", TTS, json={"input": text, "response_format": "pcm"},
        ) as response:
            response.raise_for_status()
            if response.headers.get("content-type", "").split(";")[0] != "audio/pcm":
                raise ValueError("Qwen3-TTS did not return PCM")
            pcm = bytearray()
            async for chunk in response.aiter_bytes():
                pcm.extend(chunk)
                if first_only and len(pcm) >= 2:
                    break
            if len(pcm) < 2:
                raise ValueError("Qwen3-TTS returned no PCM samples")
            return bytes(pcm)

    async def audio(self, case):
        return Audio(await self.tts(case.text, False), 24000, "qwen3_tts_timing_proxy")


class Fake:
    async def audio(self, case):
        duration = 1.28 if case.kind == "local" else 3.2
        return Audio(bytes(round(duration * 32000)), 16000, "offline_double")

    async def stt(self, case, audio, seconds, final=False):
        await asyncio.sleep(.070)
        if final:
            return case.text
        count = int(seconds / .18 + 1e-8)
        return " ".join(case.opening.split()[:count])

    async def llm(self, prompt, generation):
        try:
            for text in ("Here", " is", " an", " answer.", " More", " detail.", " Done."):
                await asyncio.sleep(.36)
                generation.observed_tokens += 1
                generation.has_token_ids = True
                generation.feed(text)
        finally:
            # The double exposes its authoritative count even when cancelled.
            generation.reported_tokens = generation.observed_tokens

    async def tts(self, text, first_only):
        await asyncio.sleep(.120)
        return b"\x00\x00"


def now():
    return asyncio.get_running_loop().time()


class OfflineLoop(asyncio.SelectorEventLoop):
    """Advance the asyncio clock directly to the next timer when idle."""

    def __init__(self):
        self.virtual_time = 0.0
        super().__init__()

    def time(self):
        return self.virtual_time

    def _run_once(self):
        if not self._ready and self._scheduled:
            self.virtual_time = max(self.virtual_time, self._scheduled[0].when())
        super()._run_once()


class Generation:
    def __init__(self, backend, prompt):
        self.prompt = prompt
        self.start = now()
        self.end = None
        self.buffer = ""
        self.segment = asyncio.get_running_loop().create_future()
        self.reported_tokens = None
        self.observed_tokens = 0
        self.has_token_ids = False
        self.task = asyncio.create_task(self.run(backend))

    def feed(self, text):
        self.buffer += text
        sentence = re.search(r"[.!?](?=\s|$)", self.buffer)
        if sentence and not self.segment.done():
            self.segment.set_result(self.buffer[:sentence.end()].strip())

    async def run(self, backend):
        try:
            await backend.llm(self.prompt, self)
        finally:
            self.end = now()
            if not self.segment.done():
                self.segment.set_result(self.buffer.strip())

    async def first_segment(self):
        text = await asyncio.shield(self.segment)
        if not text:
            await self.task
            raise ValueError("Orchestrator returned no speakable text")
        return text

    async def cancel(self):
        active = self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        return active

    def accounting(self):
        return {
            "cognition_ms": round(1000 * ((self.end if self.end is not None else now())
                                          - self.start), 3),
            "reported_completion_tokens": self.reported_tokens,
            "observed_token_ids": self.observed_tokens if self.has_token_ids else None,
        }


async def arm(backend, case, audio, speculative, threshold, min_words):
    start = now()
    eot_deadline = start + audio.duration
    generations = []
    partial = ""

    async def listen():
        nonlocal partial
        offset = HOP
        while offset < audio.duration:
            await asyncio.sleep(max(0, start + offset - now()))
            candidate = await backend.stt(case, audio, offset)
            if (now() < eot_deadline and len(words(candidate)) >= min_words
                    and route(candidate)[0]):
                partial = candidate
                generations.append(Generation(backend, partial))
                return
            # Skip buffered hops when Whisper is slower than real time.
            offset = max(offset + HOP, math.floor((now() - start) / HOP) * HOP)

    listener = asyncio.create_task(listen()) if speculative else None
    status = "NO_LAUNCH"
    wasted = None
    stream_cancelled = False
    launch_offset = None
    try:
        await asyncio.sleep(max(0, eot_deadline - now()))
        eot = now()
        if listener:
            if not listener.done():
                listener.cancel()
            try:
                await listener
            except asyncio.CancelledError:
                pass
        final = await backend.stt(case, audio, audio.duration, final=True)
        if not final:
            raise ValueError(f"Empty final transcript for {case.id}")
        orch, text = route(final)
        if generations:
            guess = generations[0]
            launch_offset = round(1000 * (guess.start - eot_deadline), 3)
            if orch and intent_matches(partial, final, threshold):
                status = "HIT"
            else:
                status = "REFINE" if orch else "CANCEL"
                stream_cancelled = await guess.cancel()
                wasted = guess.accounting()
        if orch:
            if status != "HIT":
                generations.append(Generation(backend, final))
            text = await generations[-1].first_segment()
        await backend.tts(text, True)
        latency = round(1000 * (now() - eot), 3)
        if orch:
            await generations[-1].task
        return {
            "final": final, "partial": partial, "route": "ORCH" if orch else "LOCAL",
            "status": status, "launched": bool(partial), "launch_relative_to_eot_ms": launch_offset,
            "eot_to_first_audio_ms": latency, "stream_cancelled": stream_cancelled,
            "wasted": wasted, "generations": [item.accounting() for item in generations],
        }
    finally:
        if listener and not listener.done():
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        for generation in generations:
            if not generation.task.done():
                await generation.cancel()


def percentile(sorted_values, quantile):
    return sorted_values[max(0, math.ceil(len(sorted_values) * quantile) - 1)]


def paired_bootstrap(deltas, reps=1000, seed=40):
    if not deltas or reps < 1:
        raise ValueError("bootstrap requires paired deltas and at least one replicate")
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(reps))
    return [percentile(means, .025), percentile(means, .975)]


def summarize(rows):
    baseline, spec = "post_eot", "shanks_partial"
    candidates = [row[spec] for row in rows]
    launched = [item for item in candidates if item["launched"]]
    local = [row[spec] for row in rows if row["kind"] == "local"]
    pivots = [row[spec] for row in rows if row["kind"] == "pivot"]
    waste = [item["wasted"] for item in launched if item["wasted"] is not None]
    counts = [item["reported_completion_tokens"] for item in waste]
    cognition = sum(item["cognition_ms"] for item in waste)
    total = sum(item["cognition_ms"] for row in candidates for item in row["generations"])
    latency = {}
    for key in (baseline, spec):
        values = sorted(row[key]["eot_to_first_audio_ms"] for row in rows)
        latency[key] = {"p50": percentile(values, .50), "p95": percentile(values, .95),
                        "mean": statistics.mean(values)}
    deltas = [row[baseline]["eot_to_first_audio_ms"] - row[spec]["eot_to_first_audio_ms"]
              for row in rows]
    return {
        "hit_rate": sum(item["status"] == "HIT" for item in launched) / len(launched)
        if launched else None,
        "false_launch_rate": sum(item["launched"] for item in local) / len(local),
        "late_pivot_cancel_rate": sum(item["wasted"] is not None for item in pivots) / len(pivots),
        "late_pivot_active_stream_cancel_rate": (
            sum(item["stream_cancelled"] for item in pivots) / len(pivots)
        ),
        "wasted_cognition_ms_mean": cognition / len(waste) if waste else 0,
        "wasted_cognition_tokens_total": sum(counts) if None not in counts else None,
        "wasted_cognition_tokens_unknown_turns": counts.count(None),
        "wasted_cognition_received_token_ids_total": sum(
            item["observed_token_ids"] or 0 for item in waste
        ),
        "wasted_compute_fraction": cognition / total if total else 0,
        "eot_to_first_audio_ms": latency,
        "perceived_latency_gain_ms": {
            "mean_paired_delta": statistics.mean(deltas), "paired_deltas": deltas,
            "bootstrap_95_ci": paired_bootstrap(deltas), "bootstrap_reps": 1000,
        },
    }


async def evaluate(backend, args):
    rows = []
    for index, case in enumerate(suite()):
        audio = Audio.human(args.audio_dir / f"{case.id}.wav") if args.audio_dir else (
            await backend.audio(case)
        )
        row = {"id": case.id, "kind": case.kind, "script": case.text,
               "audio_source": audio.source, "audio_duration_ms": audio.duration * 1000}
        order = ["post_eot", "shanks_partial"]
        if index % 2:
            order.reverse()
        row["arm_order"] = order
        for key in order:
            row[key] = await arm(backend, case, audio, key == "shanks_partial",
                                 args.threshold, args.min_words)
        rows.append(row)
    return {
        "run_type": "dry_run" if args.dry_run else "live",
        "orch_url": None if args.dry_run else args.orch_url, "mode": args.mode,
        "hop_ms": HOP * 1000, "min_words": args.min_words,
        "intent_prefix_threshold": args.threshold,
        "token_accounting": "Exact server completion usage when available. Stream token IDs, "
                            "when supplied, count received tokens only.",
        "compute_accounting": "Fraction of speculative-arm LLM request wall time discarded.",
        "metrics": summarize(rows), "turns": rows,
    }


async def live(args):
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
        return await evaluate(Live(client, args.orch_url, args.model), args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--live", action="store_true")
    parser.add_argument("--mode", choices=("direct", "api"), default="direct",
                        help="Default chat destination: direct :8070, API frontdoor :8000.")
    parser.add_argument("--orch-url", help="Override the OpenAI-compatible chat endpoint.")
    parser.add_argument("--model")
    parser.add_argument("--audio-dir", type=Path,
                        help="Human recordings named steady-01.wav through local-06.wav.")
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.live and args.out is None:
        parser.error("--live requires --out")
    if args.dry_run and args.audio_dir:
        parser.error("--audio-dir is available with --live")
    if not 0 < args.threshold <= 1 or args.min_words < 1:
        parser.error("--threshold must be in (0, 1] and --min-words must be positive")
    port = 8070 if args.mode == "direct" else 8000
    args.orch_url = args.orch_url or f"http://127.0.0.1:{port}/v1/chat/completions"
    if args.dry_run:
        with asyncio.Runner(loop_factory=OfflineLoop) as runner:
            receipt = runner.run(evaluate(Fake(), args))
    else:
        receipt = asyncio.run(live(args))
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    else:
        print(json.dumps(receipt["metrics"], indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
