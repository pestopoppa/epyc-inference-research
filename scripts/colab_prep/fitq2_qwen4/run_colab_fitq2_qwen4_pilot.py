"""Gated, resumable FITQ 2.0 conversion and paired Qwen4 evaluation."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

FITQ_SHA = "a8bc31dbdd98fa17b973e5123457025fa1cd0f95"
MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
GATE = "QUANT-FITQ2-ZEN5-DECODE-BENCH-1"
PILOT = "COLAB-FITQ2-QWEN4-CALIB-PILOT-1"
CAP = 12_600
LIMITS = {"min_bpw": 2.7, "max_bpw": 3.4, "max_kld": 0.10, "max_ppl_ratio": 1.10}
CORPUS = ("bisect.py", "heapq.py", "statistics.py", "textwrap.py", "fractions.py")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def save(path, data):
    atomic(path, (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def check_gate(receipt, verified, dry_run):
    if receipt is not None:
        raw = receipt.read_bytes()
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("gate receipt must be a JSON object")
        gate_obj = doc.get("gate") if isinstance(doc.get("gate"), dict) else {}
        statuses = [doc[key] for key in ("verdict", "status", "decision") if key in doc]
        if not statuses and "verdict" in gate_obj:
            statuses = [gate_obj["verdict"]]
        doc_id = doc.get("id") or doc.get("task_id")
        if doc_id != GATE or not statuses or any(value != "GO" for value in statuses) or gate_obj.get("provisional") is True:
            raise ValueError(f"{GATE} requires a GO receipt with matching id")
        return {"source": "receipt", "id": GATE, "sha256": hashlib.sha256(raw).hexdigest()}
    if verified:
        return {"source": "operator_verified", "id": GATE}
    if dry_run:
        return {"source": "synthetic"}
    raise ValueError(f"{GATE} requires --gate-receipt or --verified-go")


def effective_bpw(payload_bytes, weights):
    if payload_bytes <= 0 or weights <= 0:
        raise ValueError("positive payload byte and weight counts required")
    return 8 * payload_bytes / weights


def verify_aa(bit_exact, kl_max):
    if not bit_exact or kl_max != 0.0:
        raise ValueError("BF16 A/A requires bit-identical logits and exactly zero KLD")


def verdict(bpw, kld, ppl_ref, ppl_quant, aa):
    metrics = (bpw, kld, ppl_ref, ppl_quant)
    return "GO" if (
        aa and all(map(math.isfinite, metrics))
        and LIMITS["min_bpw"] <= bpw <= LIMITS["max_bpw"]
        and 0 <= kld <= LIMITS["max_kld"]
        and ppl_ref >= 1 and 1 <= ppl_quant <= LIMITS["max_ppl_ratio"] * ppl_ref
    ) else "NO_GO"


def synthetic_layer(path, payload):
    """Model-free checkpoint fixture with content verification on resume."""
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"invalid synthetic checkpoint {path}")
        return False
    atomic(path, payload)
    return True


def dry_run(root):
    layers = [root / f"synthetic-layer-{i}.bin" for i in range(2)]
    writes = sum(synthetic_layer(path, bytes([i]) * 96) for i, path in enumerate(layers))
    # Exact distributions from two independently loaded synthetic layers.
    ref = tuple((value + 1) / 3 for value in (0, 1))
    other = tuple((path.read_bytes()[0] + 1) / 3 for path in layers)
    kl = sum(p * (math.log(p) - math.log(q)) for p, q in zip(ref, other))
    verify_aa(ref == other, kl)
    return {
        "effective_bpw": effective_bpw(sum(p.stat().st_size for p in layers), 512),
        "kld_vs_bf16": kl, "ppl_bf16": 3.0, "ppl_fitq": 3.0,
        "aa_bit_exact": True, "aa_kld": 0.0, "layers_written": writes,
        "artifact_sha256": {p.name: sha256(p) for p in layers},
    }


def stop_workers(proc, marker):
    # FITQ launches some stages in their own sessions. Catch those as well.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    for _ in range(3):
        for environ in Path("/proc").glob("[0-9]*/environ"):
            try:
                if marker in environ.read_bytes().split(b"\0"):
                    os.kill(int(environ.parent.name), signal.SIGKILL)
            except OSError:
                continue
    proc.wait()


def command(argv, deadline, env=None):
    if deadline <= time.monotonic():
        raise TimeoutError("pilot time budget exhausted")
    tag = uuid.uuid4().hex
    child_env = dict(os.environ if env is None else env, FITQ_PILOT_RUN=tag)
    proc = subprocess.Popen([str(arg) for arg in argv], env=child_env, start_new_session=True)
    try:
        status = proc.wait(timeout=max(0, deadline - time.monotonic()))
    except BaseException:
        stop_workers(proc, f"FITQ_PILOT_RUN={tag}".encode())
        raise
    if status:
        stop_workers(proc, f"FITQ_PILOT_RUN={tag}".encode())
        raise subprocess.CalledProcessError(status, argv)


def corpus(root):
    path = root / "stdlib-holdout.jsonl"
    if not path.exists():
        stdlib = Path(sysconfig.get_path("stdlib"))
        rows = []
        for name in CORPUS:
            lines = (stdlib / name).read_text(encoding="utf-8").splitlines()
            for start in range(0, len(lines), 48):
                chunk = "\n".join(lines[start:start + 48]).strip()
                if len(chunk) >= 300:
                    rows.append(json.dumps({"text": chunk}))
        atomic(path, ("\n".join(rows) + "\n").encode())
    return path


def evaluate(model, output, holdout, result, aa):
    """Run FITQ's streaming evaluator in a supervised subprocess."""
    import torch
    from fitq import eval as fitq_eval

    settings = {
        "rows": 32, "seq_len": 512, "no_long": True, "batch_size": 1,
        "score_tokens": "all", "logit_chunk": 32, "device": "cuda", "gpus": "0",
        "ref_cache": None, "dtype": "bf16", "trust_remote_code": True,
    }
    if aa:
        from fitq.convert.ckpt import Checkpoint
        from fitq.format.records import ExactTensor
        from fitq.format.writer import write

        with Checkpoint(model) as checkpoint:
            original_head = checkpoint.get("lm_head.weight")
        with tempfile.TemporaryDirectory(dir=result.parent) as temp:
            aa_dir = Path(temp)
            aa_meta = {"snapshot": "2.0", "partial": {"layers": [0], "ends": True}}
            src_manifest = output / "fitq_manifest.json"
            if src_manifest.is_file():
                src_meta = read_json(src_manifest).get("meta", {})
                if "names" in src_meta:
                    aa_meta["names"] = src_meta["names"]
            write(aa_dir, [ExactTensor("lm_head.weight", original_head, "head")], aa_meta)
            del original_head
            observed = 0
            metrics = fitq_eval._compute_logit_tensors

            def compare(ref, other, *args, **kwargs):
                nonlocal observed
                observed += ref.shape[0]
                bit_exact = torch.equal(ref.contiguous().view(torch.int32),
                                        other.contiguous().view(torch.int32))
                verify_aa(bit_exact, 0.0)
                return metrics(ref, other, *args, **kwargs)

            with patch.object(fitq_eval, "_compute_logit_tensors", compare):
                report = fitq_eval.evaluate_checkpoint(model, aa_dir, [str(holdout)], **settings)
        verify_aa(observed == report["scored_tokens"] > 0, report["metrics"]["kl_max"])
        report["aa_bit_exact"] = True
    else:
        report = fitq_eval.evaluate_checkpoint(model, output, [str(holdout)], **settings)
        if report["in_sample_warning"] or not report["tensors_applied"]:
            raise ValueError("invalid held-out FITQ evaluation")
    save(result, report)


def inspect_export(model, output, result):
    from fitq.budget.memory import (
        compute_manifest_decoder_bpw,
        is_decoder_linear_for_bpw,
    )
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.reader import HxFile
    from fitq.format.safetensors_v2 import safetensors_part_spec

    manifest_path = output / "fitq_manifest.json"
    manifest = read_json(manifest_path)
    tensors = manifest["tensors"]
    snapshot = "2.0"
    decoder = {name: entry for name, entry in tensors.items()
               if is_decoder_linear_for_bpw(name, entry)}
    sign_names = {entry["sign_in"] for entry in decoder.values() if entry.get("sign_in")}
    byte_count = sum(
        safetensors_part_spec(name, tensors[name], part, snapshot=snapshot)[3]
        for name in decoder.keys() | sign_names for part in tensors[name]["parts"]
    )
    raw_bpw, params = compute_manifest_decoder_bpw(decoder)
    ck = Checkpoint(model)
    # Sample the first and last eligible attention projections in each block type.
    candidates = sorted(name for name, entry in decoder.items()
                        if entry["kind"] == "packed" and name in ck.map
                        and name.endswith(("self_attn.q_proj.weight", "linear_attn.in_proj_qkv.weight")))
    sample = set()
    for suffix in ("self_attn.q_proj.weight", "linear_attn.in_proj_qkv.weight"):
        group = [name for name in candidates if name.endswith(suffix)]
        sample.update(group[:1] + group[-1:])
    errors = {}
    with ck, HxFile(manifest_path, device="cpu") as hx:
        for name in sorted(sample):
            diff = hx.weight(name) - ck.get(name).float()
            errors[name] = float(diff.square().mean())
    meta = manifest["meta"]
    save(result, {
        "effective_bpw": effective_bpw(byte_count, params), "decoder_payload_bytes": byte_count,
        "decoder_weights": params, "nominal_decoder_bpw": raw_bpw,
        "sample_reconstruction_mse": errors,
        "weights_sha256": meta["weights_sha256"], "manifest_sha256": sha256(manifest_path),
        "shards": meta["shards"],
    })


def worker(args):
    stage, *paths = args
    if stage == "download":
        from huggingface_hub import snapshot_download

        model = snapshot_download(MODEL, revision=REVISION, cache_dir=paths[0],
                                  ignore_patterns=["*.bin", "*.gguf"])
        if Path(model).name != REVISION:
            raise ValueError("unexpected Hub snapshot revision")
        atomic(Path(paths[1]), model.encode())
    elif stage == "inspect":
        inspect_export(*map(Path, paths))
    else:
        evaluate(*map(Path, paths), aa=stage == "aa")


def pipeline(root, deadline, milestone, cache_dir=None):
    script = Path(__file__).resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.setdefault("OMP_NUM_THREADS", "6")

    def run(*argv):
        command([sys.executable, *argv], deadline, env)

    pointer = root / "model-path.txt"
    run(script, "_worker", "download", cache_dir or root / "hub", pointer)
    model = pointer.read_text()
    holdout = corpus(root)
    output = root / "checkpoint"
    work = root / "fitq-work"
    milestone("model_ready", holdout_sha256=sha256(holdout))
    run("-m", "fitq", "convert", model, output, "--work", work, "--keep-work",
        "--bpw", "3.0", "--fast-conversion", "--device", "cuda", "--gpus", "0",
        "--seq-len", "512", "--table", "fq3", "--trust-remote-code", "-y")
    milestone("converted")
    run("-m", "fitq", "verify", output)
    export = root / "export.json"
    run(script, "_worker", "inspect", model, output, export)
    milestone("verified_export", **read_json(export))
    aa_path = root / "aa.json"
    run(script, "_worker", "aa", model, output, holdout, aa_path)
    aa = read_json(aa_path)
    milestone("aa_verified", aa_bit_exact=aa["aa_bit_exact"], aa_kld=aa["metrics"]["kl_max"])
    report = root / "evaluation.json"
    run(script, "_worker", "ab", model, output, holdout, report)
    ab = read_json(report)
    if (ab["scored_tokens"], ab["text"]["sha256"]) != (aa["scored_tokens"], aa["text"]["sha256"]):
        raise ValueError("A/A and A/B used different held-out inputs")
    milestone("evaluated", kld_vs_bf16=ab["metrics"]["kl_mean"], scored_tokens=ab["scored_tokens"],
              ppl_bf16=ab["metrics"]["ppl_orig"], ppl_fitq=ab["metrics"]["ppl_quant"])


def parser(default_root):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out-dir", type=Path, default=default_root,
                     help="Persistent checkpoint, Hub cache and receipt directory")
    cli.add_argument("--cache-dir", type=Path, help="Local Hugging Face model cache")
    cli.add_argument("--gate-receipt", type=Path)
    cli.add_argument("--verified-go", action="store_true", help=f"Attest that you verified {GATE} GO")
    cli.add_argument("--dry-run", action="store_true", help="Run the model-free synthetic checkpoint smoke test")
    cli.add_argument("--seconds", type=int, default=CAP,
                     help="Maximum wall seconds to reserve for this attempt within the cumulative cap")
    return cli


def execute(args, setup=None, publish=lambda root: None):
    gate = check_gate(args.gate_receipt, args.verified_go, args.dry_run)
    if not 1 <= args.seconds <= CAP:
        raise ValueError(f"--seconds must be between 1 and {CAP}")
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        ledger = root / "budget.json"
        previous = read_json(ledger)["charged_seconds"] if ledger.exists() else 0
        allocation = min(args.seconds, CAP - previous)
        if not args.dry_run:
            if allocation <= 0:
                raise TimeoutError("cumulative pilot time budget exhausted")
            # A killed VM charges the full reservation. Clean exits refund unused time.
            save(ledger, {"charged_seconds": previous + allocation})
        receipt = {
            "id": PILOT, "fitq_commit": FITQ_SHA, "model": MODEL, "revision": REVISION,
            "gate": gate, "synthetic": args.dry_run, "verdict": "NO_GO", "limits": LIMITS,
            "max_wall_seconds": CAP,
        }
        receipt_file = root / (f"{PILOT}.synthetic.json" if args.dry_run else f"{PILOT}.json")

        def milestone(stage, **fields):
            receipt.update(fields, stage=stage, wall_seconds=time.monotonic() - start)
            save(receipt_file, receipt)
            publish(root)

        try:
            milestone("starting")
            deadline = start + allocation
            if args.dry_run:
                receipt.update(dry_run(root))
            else:
                if setup:
                    setup(root, deadline)
                    milestone("installed")
                pipeline(root, deadline, milestone, args.cache_dir)
            outcome = verdict(*(receipt[k] for k in (
                "effective_bpw", "kld_vs_bf16", "ppl_bf16", "ppl_fitq", "aa_bit_exact")))
            if not args.dry_run and time.monotonic() >= deadline:
                raise TimeoutError("pilot deadline exceeded")
            receipt["verdict"] = outcome
            milestone("completed")
        except BaseException as error:
            milestone("failed", error=str(error), verdict="NO_GO")
            raise
        finally:
            if not args.dry_run:
                charged = min(allocation, math.ceil(time.monotonic() - start))
                save(ledger, {"charged_seconds": previous + charged})
                receipt["cumulative_wall_seconds"] = previous + charged
                save(receipt_file, receipt)
            publish(root)
        return 0 if receipt["verdict"] == "GO" else 1


def cli_main(cli, setup=None, publish=lambda root: None):
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        return execute(cli.parse_args(), setup, publish)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"pilot: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        # Workers are invoked by the gated supervisor.
        if not os.environ.get("FITQ_PILOT_RUN"):
            raise SystemExit("launch workers through the gated pilot")
        worker(sys.argv[2:])
    else:
        raise SystemExit(cli_main(parser(Path("fitq2-pilot"))))
