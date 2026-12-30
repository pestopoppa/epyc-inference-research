"""Calibrate a frozen five-tap DFlash2 drafter and export its low-bit interface."""

import argparse
import hashlib
import importlib
import json
import sys
import tarfile
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CLIP_GRID = tuple(i / 100 for i in range(55, 101, 5))
SCALE_GRID = tuple(2 ** (i / 4) for i in range(-16, 17))
ARMS = ("fp16_ref", "aligned_ptq_w4a4", "range_first_w4a4", "flashlight_qsd_w4a4")


def _quant_codes(x, bits, clip):
    if bits < 2 or not 0 < clip <= 1:
        raise ValueError("expected at least two bits and a clip ratio in (0, 1]")
    limit = (1 << (bits - 1)) - 1
    xf = x.float()
    peak = xf.abs().amax(dim=-1, keepdim=True) * clip
    step = (peak / limit).clamp_min(1e-8)
    codes = (xf / step).round().clamp(-limit, limit)
    return codes, step, peak


def fake_quant(x, bits=4, clip=1.0):
    """Symmetric last-axis fake quantization with an identity backward pass (FP32-safe for BF16)."""
    with torch.no_grad():
        codes, step, _ = _quant_codes(x, bits, clip)
        quantized = (codes * step).to(x.dtype)
    return quantized + (x - x.detach())


def w4a4(x, weight, bias=None, clip=1.0):
    return F.linear(fake_quant(x, 4, clip), fake_quant(weight, 4), bias)


def w4a8(x, weight, bias=None, clip=1.0):
    return F.linear(fake_quant(x, 8, clip), fake_quant(weight, 4), bias)


@torch.no_grad()
def a4_statistics(x, clip=1.0):
    codes, _, peak = _quant_codes(x, 4, clip)
    counts = torch.bincount(codes.long().flatten() + 7, minlength=15)
    p = counts[counts > 0].double() / codes.numel()
    return {
        "entropy_bits": float(-(p * p.log2()).sum()),
        "clipped_fraction": float((x.abs() > peak).float().mean()),
    }


def _channel_scales(scales, width):
    if scales.shape != (5,) or width % 5:
        raise ValueError("expected five equal-width tap blocks and five scales")
    return scales.repeat_interleave(width // 5)


def interface_projection(x, weight, scales, clip=1.0, *, activation_bits=4, bias=None):
    """Compensate each source block before the projection."""
    s = _channel_scales(scales, x.shape[-1])
    scaled = x * s
    if activation_bits is not None:
        scaled = fake_quant(scaled, activation_bits, clip)
    return F.linear(scaled, weight / s, bias)


@torch.no_grad()
def calibrate_interface(features, weight, sink_mask=None, *, sweeps=2, deadline=float("inf")):
    """Bounded coordinate search on the five-dimensional lattice, then search clip."""
    x = features.reshape(-1, features.shape[-1]).float()
    if sink_mask is not None:
        x = x[~sink_mask.reshape(-1)]
    if not x.numel():
        raise ValueError("no non-sink calibration rows")
    if x.shape[-1] % 5 or weight.ndim != 2 or weight.shape[-1] != x.shape[-1]:
        raise ValueError("calibration needs five equal-width taps matching the projection")
    w = weight.float()
    reference = F.linear(x, w)
    unit = x.new_ones(5)
    lattice = x.new_tensor(SCALE_GRID)

    def errors(candidates, clip):
        # Batch scale candidates while bounding temporary tensors on wide models.
        errors = []
        for batch in candidates.split(4):
            if time.monotonic() >= deadline:
                raise TimeoutError("runtime limit reached during interface calibration")
            s = batch.repeat_interleave(x.shape[-1] // 5, dim=-1).unsqueeze(1)
            prediction = fake_quant(x.unsqueeze(0) * s, clip=clip) @ (w.unsqueeze(0) / s).transpose(-1, -2)
            errors.append((prediction - reference).square().mean(dim=(-1, -2)))
        return torch.cat(errors)

    before = errors(unit[None], 1.0)[0]
    peaks = x.reshape(x.shape[0], 5, -1).abs().amax(-1).median(0).values
    equalized = (peaks.max() / peaks.clamp_min(torch.finfo(x.dtype).tiny)).log2()
    equalized = lattice[(equalized.mul(4).round().clamp(-16, 16) + 16).long()]
    options = torch.stack((unit, equalized))
    scales = options[errors(options, 1.0).argmin()]
    for _ in range(sweeps):
        previous = scales
        for tap in range(5):
            candidates = scales.repeat(len(SCALE_GRID), 1)
            candidates[:, tap] = lattice
            scales = candidates[errors(candidates, 1.0).argmin()]
        if torch.equal(previous, scales):
            break

    clip_errors = torch.stack([errors(scales[None], clip)[0] for clip in CLIP_GRID])
    best = int(clip_errors.argmin())
    clip = CLIP_GRID[best]
    return scales, clip, {
        "non_sink_rows": len(x),
        "mse_before": float(before),
        "mse_after": float(clip_errors[best]),
        "before": a4_statistics(x),
        "after": a4_statistics(x * _channel_scales(scales, x.shape[-1]), clip),
        "clip_grid_mse": dict(zip(CLIP_GRID, clip_errors.tolist())),
    }


class CayleyRotation(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.S = nn.Parameter(torch.zeros(hidden_size, hidden_size))

    def matrix(self):
        skew = (self.S - self.S.T).double()
        identity = torch.eye(len(skew), dtype=torch.float64, device=skew.device)
        return torch.linalg.solve(identity + skew, identity - skew).to(self.S.dtype)

    @torch.no_grad()
    def orthogonality_error(self):
        q = self.matrix().double()
        return (q.T @ q - torch.eye(len(q), dtype=torch.float64, device=q.device)).abs().max().item()

    @staticmethod
    def apply_basis(x, q):
        # Rows encode residual vectors, hence right multiplication by Q.T first.
        return (fake_quant(x.to(q.dtype) @ q.T) @ q).to(x.dtype)

    def forward(self, x):
        return self.apply_basis(x, self.matrix())


@dataclass(frozen=True)
class SparseTarget:
    indices: torch.Tensor
    probabilities: torch.Tensor
    residual: torch.Tensor  # [N, B], all remaining tokens treated as one bucket


def position_overlap(target, draft):
    if isinstance(target, SparseTarget):
        selected = draft.gather(-1, target.indices)
        tv = (target.probabilities - selected).abs().sum(-1)
        tv = tv + (target.residual - (1 - selected.sum(-1))).abs()
    else:
        tv = (target - draft).abs().sum(-1)
    return (1 - 0.5 * tv).clamp(0, 1)


def qsd_loss(target, draft):
    return -position_overlap(target, draft).cumprod(-1).mean()


def acceptance_metrics(overlap):
    """Survival-weighted conditional acceptance across matched teacher-forced anchors."""
    survival = overlap.double().cumprod(-1).mean(0)
    previous = torch.cat((survival.new_ones(1), survival[:-1]))
    conditional = survival / torch.where(previous > 0, previous, 1)
    return {"A_k": conditional.tolist(), "AL": survival.sum().item(),
            "full_block_accept_rate": survival[-1].item()}


@dataclass
class Batch:
    features: torch.Tensor
    tokens: torch.Tensor
    anchors: torch.Tensor
    target: torch.Tensor
    sink_mask: torch.Tensor


class FrozenDraft(nn.Module):
    """The DF2 core consumes projected context and predicts B slots plus its anchor."""

    def __init__(self, core, scales, clip, tune_scales=False):
        super().__init__()
        self.core = core.eval().requires_grad_(False)
        self.register_buffer("scales", scales)
        self.clip = clip
        self.rotation = CayleyRotation(core.model.fc.out_features).to(scales.device)
        self.log_scale_delta = nn.Parameter(torch.zeros_like(scales), requires_grad=tune_scales)
        self.lowbit_weights = {}
        self.lowbit_head = None
        self.dense = [(name, layer) for name, layer in core.named_modules()
                      if isinstance(layer, nn.Linear) and name != "model.fc"
                      and not name.startswith("model.candidate_selector")
                      and "kernel_projection" not in name]
        allowed = {"rotation.S"} | ({"log_scale_delta"} if tune_scales else set())
        assert {k for k, v in self.named_parameters() if v.requires_grad} == allowed

    def effective_scales(self):
        return self.scales * self.log_scale_delta.clamp(-2, 2).exp()

    def prepare_lowbit(self):
        if not self.lowbit_weights:
            self.lowbit_weights = {f"{name}.weight": fake_quant(layer.weight) for name, layer in self.dense}
            self.lowbit_head = torch.cat([fake_quant(rows) for rows in self.core.lm_head.split(8192)])

    def forward(self, batch, arm, block_size):
        from torch.func import functional_call

        core = self.core
        x = batch.features.to(core.model.fc.weight.dtype)
        if arm == ARMS[0]:
            h = core(x, batch.tokens, batch.anchors, block_size + 1)
            return core.logits(h[:, 1:]).float().clamp(-80.0, 80.0).softmax(-1)

        self.prepare_lowbit()
        rotated = arm == ARMS[3]
        scales = self.effective_scales() if rotated else self.scales
        clip = self.clip
        if arm == ARMS[1]:
            scales, clip = torch.ones_like(scales), 1.0
        q = self.rotation.matrix() if rotated else None
        fc = core.model.fc
        s = _channel_scales(scales, x.shape[-1])
        replacements = self.lowbit_weights | {
            "model.fc.weight": fake_quant((fc.weight.float() / s).to(fc.weight.dtype))
        }

        def residual(value):
            if q is None:
                return fake_quant(value)
            return CayleyRotation.apply_basis(value, q)

        def quantize_input(_module, args):
            return (fake_quant(args[0]), *args[1:])

        def rotate_input(_module, args):
            return (residual(args[0]), *args[1:])

        with ExitStack() as stack:
            stack.callback(fc.register_forward_pre_hook(
                lambda _module, args: (fake_quant(args[0].float() * s, clip=clip).to(x.dtype),)
            ).remove)
            for _, layer in self.dense:
                stack.callback(layer.register_forward_pre_hook(quantize_input).remove)
            for layer in core.model.layers:
                stack.callback(layer.register_forward_pre_hook(rotate_input).remove)
            stack.callback(core.model.hidden_norm.register_forward_hook(
                lambda _module, _args, output: residual(output)
            ).remove)
            h = functional_call(core, replacements, (x, batch.tokens, batch.anchors, block_size + 1))
        logits = F.linear(residual(h[:, 1:]).to(self.lowbit_head.dtype), self.lowbit_head)
        return logits.float().clamp(-80.0, 80.0).softmax(-1)


class TinyDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.fc = nn.Linear(5 * 32, 32)
        self.model.hidden_norm = nn.LayerNorm(32)
        self.model.layers = nn.ModuleList([nn.Linear(32, 32)])
        self.register_buffer("lm_head", torch.randn(64, 32) / 4)
        self.register_buffer("positions", torch.randn(17, 32) / 2)

    def logits(self, h):
        return F.linear(h, self.lm_head)

    def forward(self, features, tokens, anchors, block_size):
        h = self.model.hidden_norm(self.model.fc(features))[anchors, None] + self.positions[:block_size]
        return h + self.model.layers[0](h).tanh()


@torch.no_grad()
def synthetic_data():
    core = TinyDraft().half().eval().requires_grad_(False)
    verifier = nn.Linear(32, 64, bias=False).eval().requires_grad_(False)
    verifier.weight.copy_(core.lm_head)

    def make_batch():
        x = (torch.randn(12, 16, 5, 32) * torch.tensor([12, 4, 1, 0.5, 0.2])[None, None, :, None])
        x[:, 0] *= 32
        x = x.reshape(-1, 160)
        anchors = torch.arange(16, len(x), 16)
        tokens = torch.zeros(len(x), dtype=torch.long)
        h = core(x.half(), tokens, anchors, 17)[:, 1:].float()
        target = w4a4(h, verifier.weight).softmax(-1)
        return Batch(x, tokens, anchors, target, torch.arange(len(x)) % 16 == 0)

    return core, [make_batch(), make_batch()], [make_batch(), make_batch()]


def load_real_data(args):
    # The adapter and DF2 sources can be uploaded alongside this script on Colab.
    if args.df2_trainer_dir is not None:
        sys.path.insert(0, str(args.df2_trainer_dir.resolve()))
    adapter = importlib.import_module("df2_colab_trainer")
    root = args.shards_dir
    profile = "qwen4_35b_a3b"
    local_target = root / "target"
    target_spec = str(local_target) if local_target.is_dir() else args.target_model
    manifest = root / "data_manifest.json"
    data = adapter.read_data_manifest(manifest) if manifest.exists() else {"train": [], "val": []}
    if not data["train"]:
        if args.prompts is None:
            raise ValueError("provide --prompts for DF2 capture when training shards are missing")
        captured = adapter.capture_from_prompts(target_spec, args.prompts, root, profile,
                                                device=args.device)
        del captured  # Release the capture model before loading the drafter.
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        data = adapter.read_data_manifest(manifest)
    if not data["val"]:
        data["val"] = sorted(str(path) for path in root.glob("val-*") if path.is_dir())
    records = adapter._Records(data["train"], data["val"], 0.1)
    if not records.val or set(records.train) & set(records.val):
        raise ValueError("need distinct train and held-out DF2 records")
    train_ids = {records.shards[s].records[i]["id"] for s, i in records.train}
    if any(records.shards[s].records[i]["id"] in train_ids for s, i in records.val):
        raise ValueError("DF2 train and held-out records share a prompt ID")

    drafter_spec = args.drafter
    if drafter_spec is None:
        local_name = "Qwen4-35B-A3B-Dflash2"
        candidates = [root / "RadixArk" / local_name, root / local_name, root / "drafter", root]
        local_hf = next((path for path in candidates if (path / "config.json").is_file()
                         and any(path.glob("*.safetensors"))), None)
        ggufs = sorted(root.glob("*[Dd][Ff]lash2*.gguf"))
        drafter_spec = str(local_hf or (ggufs[0] if ggufs else f"RadixArk/{local_name}"))
    init_dir = adapter.load_or_capture_warm_start(drafter_spec, root / "flashlight-init", block_size=17)
    core = adapter.load_drafter(init_dir, target_spec, profile_name=profile, block_size=17, device=args.device)
    core.eval().requires_grad_(False)
    want_taps = [tap + 1 for tap in core.config.target_layer_ids]
    if len(want_taps) != 5 or any(shard.taps != want_taps
                                  or shard.n_embd != core.config.target_hidden_size
                                  for shard in records.shards):
        raise ValueError("DF2 shard tap IDs or hidden size disagree with the drafter")
    core_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    core.to(dtype=core_dtype)

    @torch.no_grad()
    def batches(addresses):
        verifier_weight = torch.cat([fake_quant(rows) for rows in core.lm_head.split(8192)])
        for shard, row in addresses:
            record = records.get(shard, row)
            first = max(0, record["loss_start"] - 1)
            stop = len(record["tokens"]) - 16
            if first >= stop:
                continue
            if record.get("final") is None:
                raise ValueError("DF2 shards need final hidden states for simulated W4A4 verifier targets")
            device = args.device
            anchors = torch.linspace(first, stop - 1, min(args.anchors_per_record, stop - first),
                                     device=device).long()
            features = torch.nan_to_num(torch.as_tensor(record["feats"], device=device), nan=0.0, posinf=1e4, neginf=-1e4)
            tokens = torch.tensor(record["tokens"], dtype=torch.long, device=device)
            positions = anchors[:, None] + torch.arange(16, device=device)
            final = torch.nan_to_num(torch.as_tensor(record["final"], device=device)[positions], nan=0.0, posinf=1e4, neginf=-1e4)
            target = F.linear(fake_quant(final.to(verifier_weight.dtype)), verifier_weight).float().clamp(-80.0, 80.0).softmax(-1)
            # Sequence-initial rows are excluded from the interface calibration objective.
            result = Batch(features, tokens, anchors, target, torch.arange(len(tokens), device=device) == 0)
            yield Batch(*(value.cpu() for value in (result.features, result.tokens, result.anchors,
                                                    result.target, result.sink_mask)))

    def take(addresses):
        from itertools import islice

        return list(islice(batches(addresses), args.max_records))

    return core, take(records.train), take(records.val)


def on_device(batch, device):
    return Batch(batch.features.to(device), batch.tokens.to(device), batch.anchors.to(device),
                 batch.target.to(device), batch.sink_mask.to(device))


def train_rotation(model, batches, steps, lr, deadline):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=lr, fused=model.scales.is_cuda)
    completed = 0
    last_loss = None
    for step in range(steps):
        if time.monotonic() >= deadline:
            break
        batch = on_device(batches[step % len(batches)], model.scales.device)
        optimizer.zero_grad(set_to_none=True)
        draft_p = model(batch, ARMS[3], 16)
        loss = qsd_loss(batch.target, draft_p)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not p.grad.isfinite().all() for p in parameters):
            bad = [(i, p.grad is None, None if p.grad is None else bool(p.grad.isfinite().all()))
                   for i, p in enumerate(parameters)]
            raise FloatingPointError(
                f"step={step} nonfinite QSD loss={float(loss.detach())} "
                f"tgt_fin={bool(batch.target.isfinite().all())} "
                f"draft_fin={bool(draft_p.isfinite().all())} grad={bad}"
            )
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        assert model.rotation.orthogonality_error() <= 1e-5
        completed += 1
        last_loss = loss.item()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"[flashlight] step={step}/{steps} loss={last_loss:.5f} orth={model.rotation.orthogonality_error():.2e}", file=sys.stderr, flush=True)
    return {"steps_completed": completed, "steps_requested": steps, "last_loss": last_loss,
            "runtime_limit_reached": completed < steps}


@torch.no_grad()
def evaluate(model, batches):
    metrics = {arm: {} for arm in ARMS}
    for size in (8, 16):
        for arm in ARMS:
            overlaps = []
            for batch in batches:
                batch = on_device(batch, model.scales.device)
                draft = model(batch, arm, size)
                overlaps.append(position_overlap(batch.target[:, :size], draft).cpu())
            metrics[arm][str(size)] = acceptance_metrics(torch.cat(overlaps))
        ref = metrics[ARMS[0]][str(size)]
        for arm in ARMS:
            entry = metrics[arm][str(size)]
            entry["delta_A_k"] = [base - value for base, value in zip(ref["A_k"], entry["A_k"])]
            entry["recovery_pct"] = 100 * entry["AL"] / ref["AL"] if ref["AL"] > 0 else None
    return metrics


@torch.no_grad()
def export(model, receipt, out_dir, out_tar):
    from safetensors.torch import load_file, save_file

    files = ("flashlight_interface.safetensors", "eval_receipt.json", "SHA256SUMS")
    tar_path = out_tar or out_dir / "flashlight_qsd_rotation.tar.gz"
    if tar_path.resolve() in {(out_dir / name).resolve() for name in files}:
        raise ValueError("--out-tar must differ from the exported file paths")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / files[0]
    tensors = {
        "scales": model.effective_scales().cpu(),
        "clip_ratio": torch.tensor(model.clip),
        "Q": model.rotation.matrix().cpu().contiguous(),
        "S": model.rotation.S.detach().cpu().contiguous(),
    }
    save_file(tensors, str(target))
    restored = load_file(str(target))
    assert all(torch.equal(value, restored[key]) for key, value in tensors.items())
    (out_dir / files[1]).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")

    def checksum(name):
        return hashlib.sha256((out_dir / name).read_bytes()).hexdigest()

    lines = [f"{checksum(name)}  {name}" for name in files[:2]]
    (out_dir / files[2]).write_text("\n".join(lines) + "\n")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as archive:
        for name in files:
            archive.add(out_dir / name, arcname=name)
    with tarfile.open(tar_path, "r:gz") as archive:
        assert archive.getnames() == list(files)
        for line in lines:
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest
        assert archive.extractfile(files[2]).read() == (out_dir / files[2]).read_bytes()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--shards-dir", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--drafter")
    parser.add_argument("--target-model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--df2-trainer-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("flashlight_out"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-runtime-sec", type=float, default=1800)
    parser.add_argument("--tune-scales", action="store_true")
    parser.add_argument("--max-records", type=int, default=16)
    parser.add_argument("--anchors-per-record", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    steps = args.steps if args.steps is not None else (4 if args.dry_run else 400)
    if (steps < 1 or not 0 < args.lr < float("inf") or not 0 < args.max_runtime_sec < float("inf")
            or min(args.max_records, args.anchors_per_record) < 1):
        parser.error("steps, learning rate, runtime and record limits must be positive and finite")
    if not args.dry_run and args.shards_dir is None:
        parser.error("--shards-dir is required outside dry-run")

    start = time.monotonic()
    deadline = start + args.max_runtime_sec
    torch.manual_seed(args.seed)
    if args.dry_run:
        torch.set_num_threads(1)
        core, train, held_out = synthetic_data()
    else:
        core, train, held_out = load_real_data(args)
    if not train or not held_out:
        raise ValueError("need at least one train and one held-out record with a complete 16-token block")
    device = core.model.fc.weight.device
    rows = []
    quota = max(1, 256 // len(train))
    for batch in train:
        eligible = batch.features[~batch.sink_mask]
        if len(eligible):
            index = torch.linspace(0, len(eligible) - 1, min(quota, len(eligible))).long()
            rows.append(eligible[index])
    if not rows:
        raise ValueError("no non-sink calibration rows")
    scales, clip, calibration = calibrate_interface(torch.cat(rows).to(device), core.model.fc.weight,
                                                    deadline=deadline)
    model = FrozenDraft(core, scales, clip, args.tune_scales)
    assert model.rotation.orthogonality_error() <= 1e-5
    training = train_rotation(model, train, steps, args.lr, deadline)
    orthogonality = model.rotation.orthogonality_error()
    assert orthogonality <= 1e-5
    arms = evaluate(model, held_out)
    for arm in ARMS:
        for size in (8, 16):
            entry = arms[arm][str(size)]
            assert len(entry["A_k"]) == size and 0 <= entry["AL"] <= size
    receipt = {
        "task": "COLAB-FLASHLIGHT-QSD-ROTATION-1",
        "dry_run": args.dry_run, "seed": args.seed,
        "acceptance_mode": "teacher_forced_overlap_survival",
        "verifier_mode": "simulated_w4a4_output_head",
        "train_records": len(train), "held_out_records": len(held_out),
        "held_out_anchors": sum(len(batch.anchors) for batch in held_out),
        "stage1": calibration | {"scales": scales.tolist(), "clip_ratio": clip},
        "stage2": training | {"orthogonality_error": orthogonality, "tuned_scales": args.tune_scales},
        "arms": arms,
        "elapsed_sec": time.monotonic() - start,
    }
    export(model, receipt, args.out_dir, args.out_tar)
    print("[summary] " + json.dumps(receipt, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
