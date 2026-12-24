#!/usr/bin/env python3
"""Checkpointed Colab capture and screen for ROUTE-ACT-PROBE-DEADEND-SCREEN-1."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

TAPS = (10, 19, 28, 37)
TRANSFER_INDEX = 2
TARGET_HIDDEN = 2048
DEVICE = "cuda:0"
SCREEN_ID = "ROUTE-ACT-PROBE-DEADEND-SCREEN-1"
PREGEN = "phase1_qwen4_pregen"
DEADEND = "phase2_qwen4_deadend"
SECOND = "phase3_second_translatent"
SCREEN = "phase4_screen"


class ProbeError(RuntimeError):
    """Capture or screen could not complete."""


class WallClock:
    def __init__(self, max_hours, clock=time.monotonic):
        self.limit = max_hours * 3600
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ProbeError("--max-wall-hours must be finite and positive")
        self.clock = clock
        self.start = clock()

    def elapsed(self):
        return self.clock() - self.start

    def remaining(self):
        return self.limit - self.elapsed()

    def check(self, where):
        if self.remaining() <= 0:
            raise ProbeError(f"wall-clock budget exhausted at {where}")


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as handle:
        handle.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def write_npz(path, **arrays):
    import numpy as np

    for name, array in arrays.items():
        array = np.asarray(array)
        if array.dtype.kind != "U" and not np.isfinite(array).all():
            raise ProbeError(f"{path.name}: nonfinite {name}")
    with atomic_file(path) as handle:
        np.savez(handle, **arrays)


def run_phase(ctx, name, fn):
    path = ctx["out"] / f"{name}.json"
    try:
        previous = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        previous = None
    if isinstance(previous, dict) and previous.get("status") == "done":
        return previous, True
    clock = ctx["clock"]
    clock.check(name)
    start = clock.elapsed()
    result = fn(ctx)
    clock.check(name)
    record = {**result, "phase": name, "status": "done", "seconds": clock.elapsed() - start}
    write_json(path, record)
    return record, False


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ProbeError(f"{path}: expected nonempty JSONL objects")
    return rows


def render_prompt(tok, prompt):
    messages = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def predictive_entropy(logits):
    """Mean next-token Shannon entropy in nats over the last 64 positions."""
    import torch

    if logits.ndim != 2 or not all(logits.shape):
        raise ProbeError("expected nonempty [tokens, vocabulary] logits")
    logp = logits[-64:].float().log_softmax(dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1).mean()
    if not torch.isfinite(entropy):
        raise ProbeError("nonfinite predictive entropy")
    return entropy.item()


def _trainer(ctx):
    if "trainer" not in ctx:
        root = Path(ctx["args"].eir_dir).resolve()
        for sub in ("scripts/colab_prep", "scripts/speculative/dflash2_ft", "scripts/speculative", "scripts"):
            sys.path.insert(0, str(root / sub))
        import df2_colab_trainer

        ctx["trainer"] = df2_colab_trainer
    return ctx["trainer"]


def _target(ctx):
    if ctx.get("target") is None or ctx.get("target_tok") is None:
        ctx["clock"].check("load Qwen4")
        ctx["target"], ctx["target_tok"] = _trainer(ctx).load_target_model(ctx["args"].target, DEVICE)
    return ctx["target"], ctx["target_tok"]


def _free():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _capture(cap, model, tok, text, max_len, hidden, with_entropy=False):
    import numpy as np

    ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len,
              add_special_tokens=False)["input_ids"].to(DEVICE)
    if ids.shape[-1] == 0:
        raise ProbeError("empty token sequence")
    feats, _, output = cap.run(model, ids)
    vector = feats[-1].view(len(TAPS), hidden).detach().float().cpu().numpy().copy()
    if not np.isfinite(vector).all():
        raise ProbeError("nonfinite tap vector")
    return vector, predictive_entropy(output.logits[0]) if with_entropy else None


def _pregen(ctx):
    if "pregen" not in ctx:
        ctx["pregen"] = read_jsonl(ctx["args"].pregen)
    return ctx["pregen"]


def _prompt_vectors(ctx, model, tok, source, streams, hidden, phase):
    import numpy as np

    rows = _pregen(ctx)
    cap = _trainer(ctx)._TapCapture(model, list(TAPS), source, streams, hidden, include_final=False)
    vectors = np.empty((len(rows), len(TAPS), hidden), dtype=np.float32)
    try:
        for i, row in enumerate(rows, 1):
            ctx["clock"].check(phase)
            vectors[i - 1], _ = _capture(cap, model, tok, render_prompt(tok, row["prompt"]),
                                         ctx["args"].max_len, hidden)
            if i % 100 == 0 or i == len(rows):
                print(f"[{phase}] {i}/{len(rows)} prompts", flush=True)
    finally:
        cap.close()
    return vectors


def phase1_qwen4_pregen(ctx):
    import numpy as np

    rows = _pregen(ctx)
    labels = np.asarray([row["y"] for row in rows])
    if labels.shape != (len(rows),) or not np.isin(labels, [0, 1]).all():
        raise ProbeError("pregen y must contain binary labels")
    baselines = {key: np.asarray([row[key] for row in rows], dtype=np.float32) for key in ("kl", "eg2")}
    for key, values in baselines.items():
        if values.shape != labels.shape or not np.isfinite(values).all():
            raise ProbeError(f"invalid pregen {key} scores")
    model, tok = _target(ctx)
    vectors = _prompt_vectors(ctx, model, tok, "attn_mix", 4, TARGET_HIDDEN, PREGEN)
    write_npz(ctx["out"] / f"{PREGEN}.npz", X_layers=vectors, y=labels.astype(np.int32), **baselines)
    return {"prompts": len(rows)}


def phase2_qwen4_deadend(ctx):
    import numpy as np

    rows = read_jsonl(ctx["args"].deadend)
    outcomes = [row["verifier_outcome"] for row in rows]
    predicates = [row["success_predicate"] for row in rows]
    if any(value not in ("success", "failure", "infra_error", "timeout") for value in outcomes):
        raise ProbeError("invalid verifier_outcome")
    if any(not isinstance(value, str) or not value.strip() for value in predicates):
        raise ProbeError("invalid success_predicate")
    model, tok = _target(ctx)
    cap = _trainer(ctx)._TapCapture(model, list(TAPS), "attn_mix", 4, TARGET_HIDDEN, include_final=False)
    vectors, trajectories, turns, entropies = [], [], [], []
    try:
        for i, row in enumerate(rows):
            ctx["clock"].check(DEADEND)
            for turn, entry in enumerate(row["turns"], 1):
                ctx["clock"].check(DEADEND)
                vector, entropy = _capture(cap, model, tok, entry["prefix_text"],
                                           ctx["args"].max_len, TARGET_HIDDEN, with_entropy=True)
                vectors.append(vector)
                trajectories.append(i)
                turns.append(turn)
                entropies.append(entropy)
            if (i + 1) % 50 == 0 or i + 1 == len(rows):
                print(f"[{DEADEND}] {i + 1}/{len(rows)} trajectories", flush=True)
    finally:
        cap.close()
        del cap, model, tok
        ctx.pop("target", None)
        ctx.pop("target_tok", None)
        _free()
    if not vectors:
        raise ProbeError("deadend corpus has no turns")
    write_npz(ctx["out"] / f"{DEADEND}.npz", X_layers=np.stack(vectors),
              traj=np.asarray(trajectories, dtype=np.int32), turn=np.asarray(turns, dtype=np.int32),
              entropy=np.asarray(entropies, dtype=np.float32), verifier_outcome=np.asarray(outcomes, dtype=str),
              success_predicate=np.asarray(predicates, dtype=str))
    return {"trajectories": len(rows), "turns": len(turns)}


def phase3_second_translatent(ctx):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = ctx["args"].second
    ctx["clock"].check("load second model")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": DEVICE})
    try:
        model.eval()
        hidden = model.config.hidden_size
        vectors = _prompt_vectors(ctx, model, tok, "mean", 1, hidden, SECOND)
    finally:
        del model
        _free()
    write_npz(ctx["out"] / f"{SECOND}.npz", Xt_layers=vectors)
    return {"prompts": len(vectors), "hidden_size": hidden}


def select_layers(values, index):
    if values.ndim != 3 or values.shape[1] != len(TAPS) or not values.size:
        raise ProbeError(f"invalid tap tensor shape {values.shape}")
    if index is None:
        return values.reshape(len(values), -1)
    if not 0 <= index < len(TAPS):
        raise ProbeError(f"invalid tap index {index}")
    return values[:, index, :]


def assemble_captures(directory, pregen, deadend, second, index=None):
    x, xd, xt = pregen["X_layers"], deadend["X_layers"], second["Xt_layers"]
    if len(x) != len(xt) or x.shape[-1] != xd.shape[-1]:
        raise ProbeError("capture shapes do not match")
    for data, keys, count in ((pregen, ("y", "kl", "eg2"), len(x)),
                              (deadend, ("traj", "turn", "entropy"), len(xd))):
        for key in keys:
            if data[key].shape != (count,):
                raise ProbeError(f"invalid shape for {key}")
    transfer = TRANSFER_INDEX if index is None else index
    write_npz(directory / "pregen.npz", X=select_layers(x, index),
              **{key: pregen[key] for key in ("y", "kl", "eg2")})
    write_npz(directory / "deadend.npz", X=select_layers(xd, index),
              **{key: deadend[key] for key in ("traj", "turn", "entropy", "verifier_outcome", "success_predicate")})
    write_npz(directory / "translatent.npz", Xs=select_layers(x, transfer), Xt=select_layers(xt, transfer),
              y=pregen["y"], eg2=pregen["eg2"])


def _import_screen(eir_dir):
    path = Path(eir_dir) / "scripts/analysis/act_probe_deadend_screen.py"
    spec = importlib.util.spec_from_file_location("act_probe_deadend_screen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def phase4_screen(ctx):
    import numpy as np

    clock = ctx["clock"]
    start = clock.elapsed()
    screen = _import_screen(ctx["args"].eir_dir)
    captures = []
    for phase in (PREGEN, DEADEND, SECOND):
        with np.load(ctx["out"] / f"{phase}.npz", allow_pickle=False) as data:
            captures.append(dict(data))

    def run(directory, index):
        clock.check(str(directory))
        started = clock.elapsed()
        assemble_captures(directory, *captures, index=index)
        clock.check(str(directory))
        results, missing = screen.run_captures(directory)
        receipt = screen.capture_receipt(directory, results, missing)
        clock.check(str(directory))
        print(f"[{SCREEN}] {directory.name}: {receipt['verdict']}", flush=True)
        return {**receipt, "captures_dir": str(directory), "seconds": clock.elapsed() - started}

    primary = run(ctx["out"] / "captures", None)
    layers = {str(layer): run(ctx["out"] / "layer_sweep" / str(layer), index)
              for index, layer in enumerate(TAPS)}
    receipt = {**primary, "taps": list(TAPS), "primary_transfer_layer": TAPS[TRANSFER_INDEX],
               "per_layer": layers, "screen_seconds": clock.elapsed() - start}
    write_json(ctx["out"] / "screen_receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default="/content/act_probe_out")
    parser.add_argument("--pregen", type=Path, default="/content/pregen_corpus.jsonl")
    parser.add_argument("--deadend", type=Path, default="/content/deadend_trajs.jsonl")
    parser.add_argument("--eir-dir", type=Path, default="/content/epyc-inference-research")
    parser.add_argument("--target", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--second", default="Qwen/Qwen3-14B")
    parser.add_argument("--max-wall-hours", type=float, default=1.5)
    parser.add_argument("--max-len", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.max_len <= 0:
        parser.error("--max-len must be positive")
    clock = WallClock(args.max_wall_hours)
    ctx = {"args": args, "out": args.out, "clock": clock}
    phases = {}
    receipt = {"id": SCREEN_ID, "status": "ok", "verdict": "PILOT_INCOMPLETE"}
    try:
        for name, fn in ((PREGEN, phase1_qwen4_pregen), (DEADEND, phase2_qwen4_deadend),
                         (SECOND, phase3_second_translatent), (SCREEN, phase4_screen)):
            record, skipped = run_phase(ctx, name, fn)
            phases[name] = {"seconds": record["seconds"], "resumed": skipped}
        receipt.update(json.loads((args.out / "screen_receipt.json").read_text()))
    except Exception as exc:  # noqa: BLE001 - record failures at the CLI boundary
        receipt.update(status="aborted", error=f"{type(exc).__name__}: {exc}")
    finally:
        if ctx.pop("target", None) is not None:
            ctx.pop("target_tok", None)
            _free()
    receipt.update(target=args.target, second=args.second, phases=phases, wall_seconds=clock.elapsed(),
                   max_wall_hours=args.max_wall_hours)
    write_json(args.out / "pilot_receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "verdict", "wall_seconds")}), flush=True)
    if receipt["status"] != "ok":
        print(receipt["error"], file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
