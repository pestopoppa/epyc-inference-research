"""Sequential offline CED evaluation. Dry-run performs no server I/O.

Use --arms full_A0,full_A1,134,256,512,2688 for dev. Holdout defaults to
full_A0 plus the candidate locked by the completed dev receipt.
A terminal observation is checkpointed atomically and never silently retried.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from scripts.benchmark.ds41_ced2_build_manifests import ROOT, digest, read_manifest

ARMS = ("full_A0", "full_A1", "134", "256", "512", "2688")
SERVER = Path(
    "/mnt/raid0/llm/tmp/wt-s2-v14-unified-cert/build-cpu-llg/bin/llama-server"
)
MODEL = (
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
    "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
)
SERVER_SHA256 = "59bff010fb5152450254d4ef2e435347c4202b743a2bf8766cf94f22cc389fff"
RULE = "ced2-aa-per-item-v1"
TIMEOUT = 420
STARTUP = 300
# With only top five exported, aggregate all but jointly visible IDs into OTHER.
KL_METHOD = "KL(full||arm) on shared top-5 IDs and complementary mass, in nats"


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def kl_top1(base, arm):
    common = sorted(base.keys() & arm.keys())
    p = [math.exp(base[key]) for key in common]
    q = [math.exp(arm[key]) for key in common]
    p.append(max(0.0, 1 - math.fsum(p)))
    q.append(max(0.0, 1 - math.fsum(q)))
    kl = math.fsum(a * math.log(a / max(b, 1e-30)) for a, b in zip(p, q) if a > 0)
    return max(0.0, kl), max(base, key=base.get) == max(arm, key=arm.get)


def paired_ci(base, arm, draws=4000):
    delta = [b - a for a, b in zip(base, arm, strict=True)]
    rng = random.Random(4102)
    samples = sorted(
        sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(draws)
    )
    return [
        sum(delta) / len(delta),
        samples[int(0.025 * draws)],
        samples[int(0.975 * draws) - 1],
    ]


def exact_score(output, answer, kind=None):
    output = output.strip().rstrip(".!,:;").rstrip()
    if kind == "short":
        match = re.match(r"[A-E](?=[.!,:;\s]|$)", output)
        if match:
            output = match[0]
    return output == answer


def coherent(output, tokens):
    words = re.findall(r"\b\w+\b", output.lower())
    if not 48 <= len(tokens) <= 96 or len(words) < 24 or len(set(words)) < 14:
        return False
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    if len(set(grams)) / len(grams) < 0.8:
        return False
    return all(
        tokens[-width:] != tokens[-2 * width : -width]
        or tokens[-width:] != tokens[-3 * width : -2 * width]
        for width in range(1, min(16, len(tokens) // 3) + 1)
    )


def failure(exc):
    if isinstance(exc, (TimeoutError, socket.timeout)) or (
        isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
    ):
        return "timeout"
    return "invalid"


def counts(rows):
    observations = [obs for row in rows.values() for obs in row["observations"]]
    result = Counter(obs["status"] for obs in observations)
    return {key: result[key] for key in ("ok", "invalid", "timeout")}


def compare(items, baseline, arm):
    metrics = {}
    short = {}
    for item in items:
        key, kind = item["id"], item["kind"]
        a, b = (table[key]["observations"] for table in (baseline, arm))
        if any(obs["status"] != "ok" for obs in a + b) or baseline[key].get(
            "prompt_sha256"
        ) != arm[key].get("prompt_sha256"):
            continue
        if kind == "teacher":
            for label, left, right in (
                ("final", a[:256], b[:256]),
                ("resume", a[256:], b[256:]),
            ):
                comparisons = [
                    kl_top1(x["distribution"], y["distribution"])
                    for x, y in zip(left, right, strict=True)
                ]
                losses, matches = zip(*comparisons, strict=True)
                # Compare at nanonat resolution before formatting the public receipt.
                metrics[f"{key}/{label}"] = {
                    "kl_mean_nanonats": round(math.fsum(losses) / len(losses) * 1e9),
                    "kl_max_nanonats": round(max(losses) * 1e9),
                    "top1_mismatches": len(matches) - sum(matches),
                }
        elif kind == "short":
            ys, zs = short.setdefault(item["group"], ([], []))
            ys.append(a[0]["correct"])
            zs.append(b[0]["correct"])
        elif kind == "coherence":
            metrics[key] = {
                "noncoherent": int(not b[0]["coherent"]),
                "greedy_mismatch": int(a[0]["greedy_sha256"] != b[0]["greedy_sha256"]),
            }
        else:
            metrics[key] = {"incorrect": int(not b[0]["correct"])}
    ci = {group: paired_ci(*pair) for group, pair in short.items()}
    return metrics, ci


def evaluate(items, records, candidates, *, dev_floor=None):
    controls = ("full_A0", "full_A1") if dev_floor is None else ("full_A0",)
    needed = (*controls, *candidates)
    ids = {item["id"] for item in items}
    if any(set(records.get(arm, {})) != ids for arm in needed):
        return {"status": "incomplete"}
    base = records["full_A0"]
    if dev_floor is None:
        floor, floor_ci = compare(items, base, records["full_A1"])
    else:
        floor, floor_ci = dev_floor
    baseline_valid = all(
        not (counts(records[arm])["invalid"] or counts(records[arm])["timeout"])
        for arm in controls
    )
    coherence_ids = {item["id"] for item in items if item["kind"] == "coherence"}
    baseline_valid &= all(
        base[key].get("prompt_sha256") == records[arm][key].get("prompt_sha256")
        for arm in controls
        for key in ids
    )
    baseline_valid &= all(
        records[arm][key]["observations"][0].get("coherent", False)
        for arm in controls
        for key in coherence_ids
    )
    report = {}
    for arm in candidates:
        metrics, ci = compare(items, base, records[arm])
        ledger = counts(records[arm])
        long_pass = (
            baseline_valid
            and not ledger["invalid"]
            and not ledger["timeout"]
            and all(
                base[key].get("prompt_sha256") == records[arm][key].get("prompt_sha256")
                for key in ids
            )
            and metrics.keys() == floor.keys()
            and all(
                value <= floor[key][metric]
                for key, row in metrics.items()
                for metric, value in row.items()
            )
        )
        short_pass = ci.keys() == floor_ci.keys() and all(
            (round(row[1], 6) if dev_floor is not None else row[1])
            >= floor_ci[group][1]
            for group, row in ci.items()
        )
        report[arm] = {
            "pass": long_pass and short_pass,
            "long_pass": long_pass,
            "short_pass": short_pass,
            "metrics": metrics,
            "short_delta_ci95": {g: [round(x, 6) for x in v] for g, v in ci.items()},
        }
    selected = next(
        (arm for arm in candidates if arm != "2688" and report[arm]["pass"]), None
    )
    if baseline_valid and selected is None and "2688" in candidates:
        selected = "2688"
    return {
        "status": "complete" if baseline_valid else "invalid_controls",
        "candidate": selected,
        "exact_only_fallback": selected == "2688",
        "floor": floor,
        "short_floor_ci95": {g: [round(x, 6) for x in v] for g, v in floor_ci.items()},
        "arms": report,
    }


class Client:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, route, payload=None, timeout=TIMEOUT):
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.base + route, body, {"Content-Type": "application/json"}
        )
        with self.opener.open(request, timeout=timeout) as response:
            return json.load(response)

    def tokens(self, text, special=False):
        if not text:
            return []
        result = self.request(
            "/tokenize",
            {"content": text, "add_special": special, "parse_special": False},
        )["tokens"]
        if not isinstance(result, list) or not all(
            type(token) is int for token in result
        ):
            raise ValueError("Invalid tokenization")
        return result

    def complete(self, prompt, n, cache=False, probs=False):
        reply = self.request(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": n,
                "temperature": 0,
                "seed": 4102,
                "cache_prompt": cache,
                "return_tokens": True,
                "stream": False,
                "n_probs": 5 if probs else 0,
                "post_sampling_probs": False,
                "presence_penalty": 0,
                "frequency_penalty": 0,
                "repeat_penalty": 1,
            },
        )
        if (
            reply["stop"] is not True
            or reply["truncated"]
            or reply["tokens_evaluated"] != len(prompt)
            or not isinstance(reply["content"], str)
            or not isinstance(reply["tokens"], list)
            or not all(type(token) is int for token in reply["tokens"])
        ):
            raise ValueError("Invalid completion")
        return reply


def assemble(client, item):
    if item["kind"] == "short":
        prompt = client.tokens(item["prompt"], special=True)
        if not 400 <= len(prompt) <= 8192:
            raise ValueError("Short item outside token range")
        return prompt
    prefix_text = item["head"]
    filler = client.tokens(item["filler"], special=not prefix_text)
    head = client.tokens(prefix_text, special=True)
    tail = client.tokens(item["tail"])
    anchors = [(percent, client.tokens(text)) for percent, text in item["anchors"]]
    remaining = (
        item["length"]
        - len(head)
        - len(tail)
        - sum(len(tokens) for _, tokens in anchors)
    )
    if not 0 < remaining <= len(filler):
        raise ValueError("Insufficient filler")
    out, start = list(head), 0
    for percent, tokens in anchors:
        end = remaining * percent // 100
        out.extend(filler[start:end])
        out.extend(tokens)
        start = end
    return out + filler[start:remaining] + tail


def distribution(reply):
    (row,) = reply["completion_probabilities"]
    entries = row["top_logprobs"]
    values = {str(entry["id"]): float(entry["logprob"]) for entry in entries}
    if len(values) != 5 or any(not math.isfinite(v) or v > 0 for v in values.values()):
        raise ValueError("Invalid top five")
    if math.fsum(math.exp(v) for v in values.values()) > 1.00001:
        raise ValueError("Invalid probability mass")
    return values


def observe(client, item):
    observations = []
    phase = "prepare"
    try:
        prompt = assemble(client, item)
        prompt_sha = digest(prompt)
        kind = item["kind"]
        if kind == "teacher":
            # A cold completion replaces the slot prefix and leaves it available
            # to the next request. RAM prompt-cache reuse is bypassed on the prime.
            for end in range(len(prompt) - 256, len(prompt)):
                phase = "final"
                cold = end == len(prompt) - 256
                reply = client.complete(prompt[:end], 1, cache=not cold, probs=True)
                cache_n = reply["timings"]["cache_n"]
                if cache_n != (0 if cold else end - 1):
                    raise ValueError("Teacher probe cache trajectory changed")
                observations.append(
                    {"status": "ok", "distribution": distribution(reply)}
                )
            phase = "resume_prime"
            offset = item["resume_offset"]
            prime = client.complete(prompt[:offset], 1, cache=False)
            if prime["timings"]["cache_n"] != 0:
                raise ValueError("Cache prime was not cold")
            phase = "resume"
            end = offset + item["resume_suffix"]
            reply = client.complete(prompt[:end], 1, cache=True, probs=True)
            if reply["timings"]["cache_n"] != offset:
                raise ValueError("Cache resume did not hit required offset")
            observations.append(
                {"status": "ok", "distribution": distribution(reply), "cache_n": offset}
            )
        else:
            phase = kind
            n = {"coherence": 96, "short": 8, "passkey": 16, "vt": 16, "mhqa": 16}[kind]
            reply = client.complete(prompt, n)
            if reply["timings"]["cache_n"] != 0:
                raise ValueError("Expected cold prefill")
            output = reply["content"]
            if kind == "coherence":
                tokens = reply["tokens"]
                result = {
                    "coherent": coherent(output, tokens),
                    "greedy_sha256": digest(tokens),
                }
            else:
                result = {"correct": exact_score(output, item["answer"], kind)}
            observations.append({"status": "ok", **result})
    except (TimeoutError, OSError, ValueError, KeyError, TypeError) as exc:
        observations.append({"status": failure(exc), "phase": phase})
        expected = 257 if item["kind"] == "teacher" else 1
        observations.extend(
            {"status": "invalid", "phase": "dependency"}
            for _ in range(expected - len(observations))
        )
        return {"observations": observations}
    return {"prompt_sha256": prompt_sha, "observations": observations}


def server_command(port):
    return [
        "numactl",
        "--physcpubind=48-95",
        "--interleave=2,3",
        str(SERVER),
        "-m",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "0",
        "-t",
        "48",
        "-c",
        "40960",
        "-b",
        "36864",
        "-ub",
        "512",
        "-np",
        "1",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--no-jinja",
        "--chat-template",
        "chatml",
        "--cache-ram",
        "4096",
    ]


def run_arm(arm, port, items, records, save):
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith(("LLAMA_", "GGML_", "GOMP_CPU_AFFINITY", "OMP_"))
    }
    env.update(
        HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""
    )
    if arm not in ARMS[:2]:
        env["LLAMA_DSV41_CED_TAIL"] = arm
    client = Client(port)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    with subprocess.Popen(
        server_command(port),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            until = time.monotonic() + STARTUP
            while proc.poll() is None and time.monotonic() < until:
                try:
                    if client.request("/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Server startup failed or timed out")
            for item in items:
                if item["id"] in records:
                    continue
                records[item["id"]] = observe(client, item)
                save()
                if proc.poll() is not None:
                    raise RuntimeError("Server exited during the arm")
                if any(
                    obs["status"] == "timeout"
                    for obs in records[item["id"]]["observations"]
                ):
                    raise RuntimeError(
                        "Request timed out. Resume to continue remaining items with a fresh server."
                    )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", help="Comma-separated arm names")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "ds41_ced2_dev_manifest.json"
    )
    parser.add_argument("--port-base", type=int, default=18440)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    split, items = manifest["split"], manifest["items"]
    holdout = split == "holdout"
    dev_selection = None
    dev_candidate_pass = False
    dev_floor = None
    if holdout:
        path = ROOT / "ds41_ced2_dev_receipt.json"
        if path.exists():
            receipt = json.loads(path.read_bytes())
            dev = read_manifest(ROOT / "ds41_ced2_dev_manifest.json")
            verdict = receipt["verdict"]
            if (
                receipt["manifest_sha256"] == dev["sha256"]
                and receipt["rule"] == RULE
                and verdict["status"] == "complete"
            ):
                dev_selection = verdict["candidate"]
                dev_candidate_pass = bool(
                    dev_selection and verdict["arms"][dev_selection]["pass"]
                )
        if dev_selection is None and not args.dry_run:
            parser.error("Holdout requires a completed, valid dev selection")
    if holdout:
        candidate = dev_selection or "2688"
        if args.dry_run and not dev_selection and args.arms:
            requested = set(args.arms.split(",")) - set(ARMS[:2])
            if len(requested) == 1:
                (candidate,) = requested
        positions = (*ARMS[:2], candidate)
        expected = ("full_A0", candidate)
        candidates = (candidate,)
    else:
        positions = expected = ARMS
        candidates = ARMS[2:]
    arms = tuple(args.arms.split(",")) if args.arms else expected
    if len(set(arms)) != len(arms) or any(
        arm not in ARMS or arm not in positions for arm in arms
    ):
        parser.error("Unknown, duplicate, or ineligible arm")
    if holdout and dev_selection:
        # The manifests use the same item order and task configuration.
        holdout_ids = {
            left["id"]: right["id"]
            for left, right in zip(dev["items"], items, strict=True)
        }
        floor = {}
        for key, metrics in verdict["floor"].items():
            item_id, sep, phase = key.partition("/")
            floor[holdout_ids[item_id] + sep + phase] = metrics
        dev_floor = (floor, verdict["short_floor_ci95"])
    port_start = args.port_base + (6 if holdout else 0)
    ports = {arm: port_start + positions.index(arm) for arm in arms}
    if any(port not in range(18440, 18450) for port in ports.values()):
        parser.error("Ports must stay within 18440–18449")
    if args.dry_run:
        prefill = sum(
            item.get("length", 400)
            + item.get("resume_offset", 0)
            + item.get("resume_suffix", 0)
            for item in items
        )
        rates = dict(zip(ARMS, (192, 192, 392, 392, 392, 285), strict=True))
        prefill_minutes = round(sum(prefill / rates[arm] for arm in arms) / 60, 6)
        print(
            json.dumps(
                {
                    "split": split,
                    "manifest_sha256": manifest["sha256"],
                    "items": len(items),
                    "estimated_prefill_minutes": prefill_minutes,
                    "holdout_candidate_locked": bool(dev_selection)
                    if holdout
                    else None,
                    "arms": {
                        arm: {
                            "command": server_command(ports[arm]),
                            "CED_TAIL": None if arm in ARMS[:2] else int(arm),
                        }
                        for arm in arms
                    },
                },
                indent=2,
            )
        )
        return
    state_path = ROOT / f"ds41_ced2_{split}_state.json"
    receipt_path = ROOT / f"ds41_ced2_{split}_receipt.json"
    binary_sha256 = hashlib.sha256(SERVER.read_bytes()).hexdigest()
    if binary_sha256 != SERVER_SHA256:
        parser.error("Staged v14 server executable fingerprint changed")
    identity = {
        "manifest_sha256": manifest["sha256"],
        "rule": RULE,
        "binary_sha256": binary_sha256,
        "dev_selection": dev_selection,
        "dev_candidate_pass": dev_candidate_pass,
    }
    if holdout:
        identity["dev_floor_sha256"] = digest(dev_floor)
    with (ROOT / ".ds41_ced2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = (
            json.loads(state_path.read_bytes())
            if state_path.exists()
            else identity | {"records": {}}
        )
        if any(state[key] != val for key, val in identity.items()):
            raise ValueError("Resume identity mismatch")
        records = state["records"]

        def save():
            atomic_json(state_path, state)
            use_local_floor = not holdout or "full_A1" in arms or "full_A1" in records
            verdict = evaluate(
                items,
                records,
                candidates,
                dev_floor=None if use_local_floor else dev_floor,
            )
            if holdout and verdict["status"] == "complete":
                verdict["floor_split"] = "holdout" if use_local_floor else "dev"
                verdict["confirmed"] = verdict["arms"][dev_selection]["pass"]
                verdict["dev_candidate_pass"] = dev_candidate_pass
                verdict["quality_gate_pass"] = (
                    verdict["confirmed"] and dev_candidate_pass
                )
                verdict["candidate"] = dev_selection
            receipt = identity | {
                "kl": KL_METHOD,
                "verdict": verdict,
                "ledger": {
                    arm: {
                        "counts": counts(rows),
                        "items": {
                            key: {
                                "prompt_sha256": row.get("prompt_sha256"),
                                "counts": counts({key: row}),
                                "scores": {
                                    field: row["observations"][0][field]
                                    for field in (
                                        "correct",
                                        "coherent",
                                        "greedy_sha256",
                                    )
                                    if field in row["observations"][0]
                                },
                                "resume_cache_tokens": [
                                    obs["cache_n"]
                                    for obs in row["observations"]
                                    if "cache_n" in obs
                                ],
                                "failures": [
                                    {"observation": i, **obs}
                                    for i, obs in enumerate(row["observations"])
                                    if obs["status"] != "ok"
                                ],
                            }
                            for key, row in rows.items()
                        },
                    }
                    for arm, rows in records.items()
                },
            }
            atomic_json(receipt_path, receipt)

        try:
            for arm in arms:
                rows = records.setdefault(arm, {})
                if len(rows) < len(items):
                    run_arm(arm, ports[arm], items, rows, save)
        finally:
            save()


if __name__ == "__main__":
    main()
