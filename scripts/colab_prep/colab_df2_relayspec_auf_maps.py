"""COLAB-DF2-RELAYSPEC-AUF-MAPS-1: maps-only RelaySpec per-tap linear maps trained with accept-until-fail loss."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

NTAPS = 5
FC_MAX_BYTES = 50 * 1024 * 1024
TAR_MAX_BYTES = 100 * 1024 * 1024


class RelaySpecPerTapMaps(nn.Module):
    """5 identity-initialised bias-free per-tap maps applied in front of the frozen drafter fc."""

    def __init__(self, hidden: int, ntaps: int = NTAPS):
        super().__init__()
        self.hidden, self.ntaps = hidden, ntaps
        self.W = nn.ParameterList([nn.Parameter(torch.eye(hidden)) for _ in range(ntaps)])

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        chunks = feats.split(self.hidden, dim=-1)
        return torch.cat([x @ w.T for x, w in zip(chunks, self.W)], dim=-1)

    @torch.no_grad()
    def identity_drift_metrics(self) -> dict:
        eye = torch.eye(self.hidden)
        out = {"frob": [], "max_abs": [], "eff_rank": []}
        for w in self.W:
            d = w.detach().float().cpu() - eye
            out["frob"].append(float(torch.linalg.norm(d)))
            out["max_abs"].append(float(d.abs().max()))
            s = torch.linalg.svdvals(d)
            tol = float(s.max()) * max(d.shape) * torch.finfo(s.dtype).eps if s.numel() else 0.0
            out["eff_rank"].append(int((s > max(tol, 1e-12)).sum()))
        return out

    @torch.no_grad()
    def fold_into_fc(self, fc_weight: torch.Tensor) -> torch.Tensor:
        """fc_weight [D, 5H] -> fc_weight @ block_diag(W_0..W_4)."""
        bd = torch.block_diag(*[w.detach().to(fc_weight.dtype) for w in self.W])
        return fc_weight @ bd

    @torch.no_grad()
    def verify_fold_parity(self, fc_weight: torch.Tensor, sample_feats: torch.Tensor, tol: float = 1e-4) -> float:
        fc64 = fc_weight.detach().to(torch.float64)
        x64 = sample_feats.detach().to(torch.float64)
        bd64 = torch.block_diag(*[w.detach().to(torch.float64) for w in self.W])
        merged64 = fc64 @ bd64
        chunks = x64.chunk(len(self.W), dim=-1)
        mapped64 = torch.cat([c @ w.detach().to(torch.float64).T for c, w in zip(chunks, self.W)], dim=-1)
        ref64 = mapped64 @ fc64.T
        diff = float((x64 @ merged64.T - ref64).abs().max())
        assert diff <= tol, f"fold parity max_abs_diff {diff} > {tol}"
        return diff


def freeze_backbone_train_maps(drafter: nn.Module, maps: RelaySpecPerTapMaps) -> None:
    for p in drafter.parameters():
        p.requires_grad_(False)
    for p in maps.parameters():
        p.requires_grad_(True)
    trainable = [p for m in (drafter, maps) for p in m.parameters() if p.requires_grad]
    assert len(trainable) == maps.ntaps and all(any(p is w for w in maps.W) for p in trainable), \
        "only the 5 W_i tensors may require grad"


def auf_loss(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor | None = None):
    """logits [N,B,V], targets [N,B]. Returns (loss, mean_AL, A_k[B], mask[N,B])."""
    N, B, _ = logits.shape
    targets = targets.to(logits.device)
    valid_b = torch.ones(N, B, dtype=torch.bool, device=logits.device) if valid is None else valid.bool()
    match = (logits.argmax(-1) == targets) | ~valid_b
    run = torch.cumprod(match.long(), dim=1)                       # 1 while prefix still accepted
    k_fail = torch.where(run.all(1), torch.full((N,), B - 1, device=logits.device), (run == 0).float().argmax(1))
    pos = torch.arange(B, device=logits.device)[None]
    mask = (pos <= k_fail[:, None]) & valid_b
    ce = F.cross_entropy(logits.reshape(N * B, -1), targets.reshape(-1), reduction="none").view(N, B)
    loss = (ce * mask).sum() / mask.sum().clamp(min=1)
    run_v = run * valid_b.long()
    al = float(run_v.sum(1).float().mean())
    reached = torch.cat([torch.ones(N, 1, device=logits.device), run[:, :-1].float()], 1)
    ak = (run.float() * valid_b).sum(0) / (reached * valid_b).sum(0).clamp(min=1)
    return loss, al, ak.detach(), mask


class DummyDrafter(nn.Module):
    """Tiny frozen stand-in: fc (5H->H, no bias) then per-slot head -> logits [N,B,V]."""

    def __init__(self, hidden: int, vocab: int, block: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.fc = nn.Linear(NTAPS * hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, block * vocab, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(torch.randn(self.fc.weight.shape, generator=g) / math.sqrt(NTAPS * hidden))
            self.head.weight.copy_(torch.randn(self.head.weight.shape, generator=g) / math.sqrt(hidden) * 3)
        self.block, self.vocab = block, vocab

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.fc(feats))).view(*feats.shape[:-1], self.block, self.vocab)


def synth_shards(hidden: int, vocab: int, block: int, n: int, seed: int, teacher: DummyDrafter, noise: float):
    """Targets come from a perturbed-tap teacher so identity maps are suboptimal but learnable."""
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(n, NTAPS * hidden, generator=g)
    mix = torch.eye(hidden) + noise * torch.randn(hidden, hidden, generator=g)
    skew = torch.cat([f @ mix.T for f in feats.split(hidden, -1)], -1)
    with torch.no_grad():
        tgt = teacher(skew).argmax(-1)
    return {"feats": feats, "targets": tgt}


def _logits(drafter, maps, feats):
    if hasattr(drafter, "logits_for_rows"):
        return drafter.logits_for_rows(maps, feats)
    return drafter(maps(feats))


@torch.no_grad()
def evaluate(drafter, maps, shard) -> dict:
    out = {}
    for B in (8, 16):
        Bm = min(B, shard["targets"].shape[1])
        lg = _logits(drafter, maps, shard["feats"])[:, :Bm]
        _, al, ak, _ = auf_loss(lg, shard["targets"][:, :Bm])
        out[f"AL_B{B}"] = al
        out[f"A_k_B{B}"] = [round(float(x), 5) for x in ak]
    return out


def train_maps(drafter, maps, train, args, log=print) -> list:
    opt = torch.optim.AdamW(list(maps.parameters()), lr=args.lr, weight_decay=0.0)
    steps = args.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / max(1, steps))))
    n, t0, hist = train["feats"].shape[0], time.monotonic(), []
    g = torch.Generator().manual_seed(1)
    for step in range(steps):
        idx = torch.randperm(n, generator=g)[: args.batch]
        loss, al, _, _ = auf_loss(_logits(drafter, maps, train["feats"][idx]), train["targets"][idx])
        id_reg = getattr(args, "identity_reg", 1e-3)
        if id_reg > 0:
            eye = torch.eye(maps.W[0].shape[0], device=maps.W[0].device, dtype=maps.W[0].dtype)
            loss = loss + id_reg * sum((w - eye).pow(2).mean() for w in maps.W)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(maps.parameters(), 1.0)
        opt.step()
        sched.step()
        el = time.monotonic() - t0
        drift = float(sum(x ** 2 for x in maps.identity_drift_metrics()["frob"]) ** 0.5)
        hist.append({"step": step, "loss": float(loss.detach()), "AL": al, "drift": drift, "elapsed_s": round(el, 3)})
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            log(f"[train] {json.dumps(hist[-1])}")
        if el > args.max_runtime_sec:
            log(f"[train] runtime cap {args.max_runtime_sec}s hit at step {step}")
            break
    return hist


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(out_dir: Path, out_tar: Path | None, maps, fc_weight, receipt: dict) -> dict:
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({f"W_{i}": w.detach().contiguous().cpu() for i, w in enumerate(maps.W)}, str(out_dir / "relayspec_maps.safetensors"))
    merged = maps.fold_into_fc(fc_weight).contiguous().cpu()
    if merged.numel() * merged.element_size() <= FC_MAX_BYTES:
        save_file({"fc.weight": merged}, str(out_dir / "fc_merged.safetensors"))
    else:
        receipt["fc_merged_sha256"] = hashlib.sha256(merged.float().numpy().tobytes()).hexdigest()
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1))
    files = sorted(p for p in out_dir.iterdir() if p.name != "SHA256SUMS" and p.is_file())
    (out_dir / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.name}\n" for p in files))
    if out_tar:
        with tarfile.open(out_tar, "w:gz") as t:
            for p in sorted(out_dir.iterdir()):
                t.add(p, arcname=p.name)
        assert out_tar.stat().st_size <= TAR_MAX_BYTES, "tar exceeds 60 MB"
    return {p.name: _sha(p) for p in files}


def run(drafter, maps, train, val, args, log=print) -> dict:
    freeze_backbone_train_maps(drafter, maps)
    pre = evaluate(drafter, maps, val)
    hist = train_maps(drafter, maps, train, args, log)
    post = evaluate(drafter, maps, val)
    parity = maps.verify_fold_parity(drafter.fc.weight.detach(), val.get("sample_feats", val["feats"][:64]))
    m = maps.identity_drift_metrics()
    receipt = {"task": "COLAB-DF2-RELAYSPEC-AUF-MAPS-1", "steps_run": len(hist), "elapsed_s": hist[-1]["elapsed_s"] if hist else 0,
               "unadapted": pre, "relayspec": post, "fold_parity_max_abs_diff": parity,
               "norm_drift_frob": m["frob"], "max_abs_delta": m["max_abs"], "effective_rank": m["eff_rank"],
               "final_loss": hist[-1]["loss"] if hist else None}
    export(Path(args.out_dir), Path(args.out_tar) if args.out_tar else None, maps, drafter.fc.weight.detach(), receipt)
    return receipt


class RealDrafterAdapter(nn.Module):
    """Frozen real DF2Drafter; RelaySpec maps run as a forward-pre-hook directly in front of core.model.fc."""

    def __init__(self, core, records_data, block: int = 16):
        super().__init__()
        self.core, self.rec, self.block = core, records_data, block
        self.fc = core.model.fc if hasattr(core, "model") else core.fc
        self._maps = None
        self.fc.register_forward_pre_hook(self._pre)
        self.requires_grad_(False)

    def _pre(self, _m, args):
        if self._maps is None:
            return None
        x = args[0]
        return (self._maps(x.float()).to(x.dtype),)

    def logits_for_rows(self, maps, rows):
        """rows: LongTensor [n,2] of (record id, anchor) -> logits [n,B,V] float."""
        dev = self.fc.weight.device
        out = [None] * len(rows)
        self._maps = maps.to(dev)
        try:
            for r in rows[:, 0].unique().tolist():
                sel = (rows[:, 0] == r).nonzero().flatten()
                rec = self.rec[r]
                anchors = rows[sel, 1].to(dev)
                feats = rec["feats"].to(dev, self.fc.weight.dtype)
                h = self.core(feats, rec["tokens"].to(dev), anchors, self.block + 1)
                lg = self.core.logits(h[:, 1:]).float()
                for j, k in enumerate(sel.tolist()):
                    out[k] = lg[j]
        finally:
            self._maps = None
        return torch.stack(out)


def _build_shard(rec_ids, records, store, block, anchors_per_record, max_records, device):
    rows, tgts = [], []
    for rid in rec_ids[:max_records]:
        shard, row = rid
        r = records.get(shard, row)
        first, stop = max(0, r["loss_start"] - 1), len(r["tokens"]) - block
        if first >= stop:
            continue
        toks = torch.tensor(list(r["tokens"]), dtype=torch.long)
        anchors = torch.linspace(first, stop - 1, min(anchors_per_record, stop - first)).long()
        store.append({"feats": torch.as_tensor(r["feats"]).cpu(), "tokens": toks})
        idx = len(store) - 1
        for a in anchors.tolist():
            rows.append((idx, a))
            tgts.append(toks[a + 1: a + 1 + block])
    return {"feats": torch.tensor(rows, dtype=torch.long), "targets": torch.stack(tgts)}


def real_setup(args):  # pragma: no cover - Colab only; unit-tested via stub adapter
    import importlib
    if getattr(args, "trainer_dir", None):
        sys.path.insert(0, str(args.trainer_dir))
    T = importlib.import_module("df2_colab_trainer")
    root = Path(args.shards_dir or args.save_shards_dir)
    profile, device, block = "qwen4_35b_a3b", getattr(args, "device", "cuda"), 16
    local_target = root / "target"
    target_spec = str(local_target) if local_target.is_dir() else args.target_model
    manifest = root / "data_manifest.json"
    data = T.read_data_manifest(manifest) if manifest.exists() else {"train": [], "val": []}
    if not data["train"]:
        if getattr(args, "prompts", None) is None:
            raise ValueError("provide --prompts for DF2 capture when training shards are missing")
        captured = T.capture_from_prompts(target_spec, args.prompts, root, profile, device=device)
        del captured
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        data = T.read_data_manifest(manifest)
    if not data["val"]:
        data["val"] = sorted(str(p) for p in root.glob("val-*") if p.is_dir())
    records = T._Records(data["train"], data["val"], 0.1)
    if not records.val or set(records.train) & set(records.val):
        raise ValueError("need distinct train and held-out DF2 records")
    spec = args.drafter
    init_dir = T.load_or_capture_warm_start(spec, root / "relayspec-init", block_size=block + 1)
    core = T.load_drafter(init_dir, target_spec, profile_name=profile, block_size=block + 1, device=device)
    core.eval().requires_grad_(False)
    want = [t + 1 for t in core.config.target_layer_ids]
    if len(want) != NTAPS or any(s.taps != want or s.n_embd != core.config.target_hidden_size for s in records.shards):
        raise ValueError("DF2 shard tap IDs or hidden size disagree with the drafter")
    store: list = []
    kw = (block, args.anchors_per_record, args.max_records, device)
    train = _build_shard(records.train, records, store, *kw)
    val = _build_shard(records.val, records, store, *kw)
    drafter = RealDrafterAdapter(core, store, block)
    val["sample_feats"] = store[int(val["feats"][0, 0])]["feats"][:64].float().to(drafter.fc.weight.device)
    return drafter, RelaySpecPerTapMaps(core.config.target_hidden_size), train, val


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shards-dir")
    ap.add_argument("--save-shards-dir")
    ap.add_argument("--trainer-dir", default="/mnt/raid0/llm/tmp/s4_wave5_stage")
    ap.add_argument("--drafter", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--frozen")
    ap.add_argument("--traces", default="df2_ft1_e23_scaleup_traces.jsonl")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--target-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--anchors-per-record", type=int, default=8)
    ap.add_argument("--max-records", type=int, default=256)
    ap.add_argument("--max-runtime-sec", type=float, default=1800)
    ap.add_argument("--out-dir", default="relayspec_out")
    ap.add_argument("--out-tar", default="relayspec_out.tar.gz")
    args = ap.parse_args(argv)
    if args.dry_run:
        torch.manual_seed(0)
        H, V, B = 32, 64, 16
        drafter = DummyDrafter(H, V, B)
        teacher = DummyDrafter(H, V, B)
        teacher.load_state_dict(drafter.state_dict())
        train = synth_shards(H, V, B, 512, 1, teacher, 0.3)
        val = synth_shards(H, V, B, 256, 2, teacher, 0.3)
        maps = RelaySpecPerTapMaps(H)
        args.steps = min(args.steps, 60)
    else:
        drafter, maps, train, val = real_setup(args)
    r = run(drafter, maps, train, val, args)
    print("[summary] " + json.dumps({k: r[k] for k in ("steps_run", "final_loss", "fold_parity_max_abs_diff")}
                                    | {"AL_B16_pre": r["unadapted"]["AL_B16"], "AL_B16_post": r["relayspec"]["AL_B16"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
