# %% [markdown]
# # COLAB-QSA-SOFTMAX-POOL-INDEXER-1
# MFlashKV (arXiv:2612.09588v1) 4x Softmax-Pool compressed indexer distillation on the 10 QSA layers of a
# frozen Qwen4-35B-A3B. A learned probe replaces plain mean pooling of each 4-token key block; the unpooled
# indexer is the frozen teacher. GDN layers are never touched. Colab NVIDIA only; <= 6 G4-h.

# %%
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_selector_fit as sf  # noqa: E402  (safetensors writer and torch blob helpers)

MANIFEST = HERE / "manifests" / "colab_qsa_softmax_pool_indexer.manifest.json"
QSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
GEOMETRY = {"indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "pool_factor": 4}
KEY_QUANT_DTYPES = ("Q8_0", "FP16")
BUDGET_CEILING_G4H = 6.0
SMOKE_CEILING_G4H = 1.0
MAX_DROP = 0.02
QUANT_BLOCK = 32
EXPORT_NAME = "qwen4-qsa-softmax-pool.safetensors"


# %%
def verify_qsa_layer_scope(layers) -> tuple[int, ...]:
    """Exactly the 10 QSA layers; any GDN layer, missing layer or duplicate fails closed."""
    got = list(layers)
    foreign = [x for x in got if type(x) is not int or x not in QSA_LAYERS]
    if foreign:
        raise cc.GateError(f"non-QSA (GDN) layers must stay untouched: {foreign}")
    if len(got) != len(QSA_LAYERS) or len(set(got)) != len(got):
        raise cc.GateError(f"need all {len(QSA_LAYERS)} QSA layers once, got {got}")
    return tuple(sorted(got))


def check_non_goals(manifest: dict) -> None:
    """Fail closed on any weakened non-goal / budget / geometry / target."""
    cc.check_target([manifest["target"]["model_id"]])
    ng, budget = manifest.get("non_goals", {}), manifest.get("budget_g4h", {})
    if manifest.get("geometry") != GEOMETRY:
        raise cc.GateError("indexer geometry differs from Qwen4-35B-A3B config.json")
    if ng.get("base_weights_frozen") is not True or manifest["target"].get("trunk") != "frozen":
        raise cc.GateError("base weights must stay frozen")
    if ng.get("train_2layer_lookahead") is not False:
        raise cc.GateError("2-layer lookahead training is a non-goal")
    if ng.get("key_quant_dtype") not in KEY_QUANT_DTYPES:
        raise cc.GateError(f"key_quant_dtype must be one of {KEY_QUANT_DTYPES} (no FP4 on gfx90a)")
    ceiling = budget.get("ceiling_g4h")
    if type(ceiling) not in (int, float) or not 2 <= budget.get("min", 0) <= budget.get("max", 0) <= ceiling <= BUDGET_CEILING_G4H:
        raise cc.GateError(f"budget must sit in 2-{BUDGET_CEILING_G4H} G4-h")


def mode_budget_g4h(manifest: dict, mode: str) -> float:
    if mode == "smoke":
        ceiling = manifest.get("smoke_ceiling_g4h")
        if type(ceiling) not in (int, float) or not 0 < ceiling <= SMOKE_CEILING_G4H:
            raise cc.GateError(f"smoke ceiling must be in (0, {SMOKE_CEILING_G4H}] G4-h, got {ceiling!r}")
        return ceiling
    if mode != "full":
        raise cc.GateError(f"unknown mode {mode!r}")
    return manifest["budget_g4h"]["ceiling_g4h"]


# %%
def fake_quant_q8_0(x):
    """Per-block-32 symmetric int8 fake quantisation along the last dim (Q8_0 simulation)."""
    import torch
    d = x.shape[-1]
    if d % QUANT_BLOCK:
        raise cc.GateError(f"last dim {d} is not a multiple of {QUANT_BLOCK}")
    blk = x.reshape(*x.shape[:-1], d // QUANT_BLOCK, QUANT_BLOCK)
    scale = blk.abs().amax(-1, keepdim=True) / 127.0
    safe = torch.where(scale == 0, torch.ones_like(scale), scale)
    return ((blk / safe).round().clamp(-127, 127) * scale).reshape(x.shape)


def mean_pool_keys(k, pool: int = 4):
    """Plain 4x mean pooling of keys [..., T, D] -> [..., T/pool, D]."""
    if k.shape[-2] % pool:
        raise cc.GateError(f"T={k.shape[-2]} is not a multiple of pool factor {pool}")
    return k.reshape(*k.shape[:-2], k.shape[-2] // pool, pool, k.shape[-1]).mean(-2)


def block_scores(q, k_pool):
    """Indexer scores of q [H, NQ, D] over pooled keys [N, D], averaged across heads -> [NQ, N]."""
    return (q @ k_pool.transpose(-1, -2)).mean(0)


def teacher_block_scores(q, k_full, pool: int = 4, reduce: str = "max"):
    """Frozen unpooled scores reduced (max or logsumexp) over each block of `pool` tokens -> [NQ, T/pool]."""
    import torch
    if k_full.shape[-2] % pool or reduce not in ("max", "logsumexp"):
        raise cc.GateError("teacher needs T % pool == 0 and reduce in (max, logsumexp)")
    s = (q @ k_full.transpose(-1, -2)).mean(0)
    s = s.reshape(s.shape[0], -1, pool)
    return s.amax(-1) if reduce == "max" else torch.logsumexp(s, -1)


def softmax_pool_distill_loss(student, teacher, topk: int = 512, temperature: float = 1.0,
                              margin: float = 0.1, lambda_margin: float = 1.0, lambda_score: float = 0.1):
    """KL(teacher||student) over blocks + top-k margin + top-k score MSE. student/teacher [NQ, N]."""
    import torch
    import torch.nn.functional as F
    if student.shape != teacher.shape or not math.isfinite(temperature) or temperature <= 0:
        raise cc.GateError("invalid student/teacher shapes or temperature")
    teacher = teacher.detach()
    kl = F.kl_div(F.log_softmax(student / temperature, -1), F.log_softmax(teacher / temperature, -1),
                  reduction="none", log_target=True).sum(-1).mean()
    k = min(topk, student.shape[-1])
    idx = teacher.topk(k, -1).indices
    s_top, t_top = student.gather(-1, idx), teacher.gather(-1, idx)
    score = (s_top - t_top).square().mean() / (t_top.var() + 1e-6)
    if k < student.shape[-1]:
        rest = student.scatter(-1, idx, float("-inf")).amax(-1)
        marg = torch.relu(margin - (s_top.amin(-1) - rest)).mean()
    else:
        marg = student.new_zeros(())
    return kl * temperature**2 + lambda_margin * marg + lambda_score * score


def topk_block_recall(student, teacher, k: int):
    """Mean fraction of the teacher's top-k blocks recovered by the student's top-k."""
    k = min(k, student.shape[-1])
    s, t = student.topk(k, -1).indices, teacher.topk(k, -1).indices
    hit = (s[..., :, None] == t[..., None, :]).any(-1).float().sum(-1) / k
    return hit.mean().item()


# %%
def QSASoftmaxPoolIndexer(head_dim: int = 128, pool: int = 4, layers=QSA_LAYERS, residual: bool = True):
    """Lazy torch module. Zero-init probe (and residual) => step 0 equals exact 4x mean pooling."""
    import torch
    layers = verify_qsa_layer_scope(layers)

    class _Indexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterDict()
            for il in layers:
                self.weights[f"{il}_probe"] = torch.nn.Parameter(torch.zeros(head_dim))
                if residual:
                    self.weights[f"{il}_res"] = torch.nn.Parameter(torch.zeros(head_dim, head_dim))

        def forward(self, layer: int, k, quant: str = "FP16"):
            """k [..., T, D] (T % pool == 0) -> pooled keys [..., T/pool, D]."""
            if layer not in layers:
                raise cc.GateError(f"layer {layer} is not a QSA layer")
            if quant not in KEY_QUANT_DTYPES:
                raise cc.GateError(f"key quant {quant!r} not in {KEY_QUANT_DTYPES}")
            if k.shape[-2] % pool:
                raise cc.GateError(f"T={k.shape[-2]} is not a multiple of pool factor {pool}")
            blk = k.reshape(*k.shape[:-2], k.shape[-2] // pool, pool, k.shape[-1])
            alpha = (blk @ self.weights[f"{layer}_probe"]).softmax(-1)
            pooled = (alpha[..., None] * blk).sum(-2)
            if residual:
                pooled = pooled + pooled @ self.weights[f"{layer}_res"].T
            return fake_quant_q8_0(pooled) if quant == "Q8_0" else pooled

    return _Indexer()


# %%
class QSASoftmaxPoolTrainer:
    """cc.run_session adapter. One step = one (capture, layer) pair.

    A capture is a dict {"q": {layer: [4, NQ, 128]}, "k": {layer: [T, 128]}} from the frozen trunk's QSA
    indexer (T % 4 == 0); the unpooled scores are the frozen teacher.
    """

    def __init__(self, captures: list, manifest: dict, device: str = "cpu"):
        import torch
        check_non_goals(manifest)
        if not captures:
            raise cc.GateError("no captures")
        self.layers = verify_qsa_layer_scope(manifest["layers"])
        self.cfg, geo = manifest["pooler"], manifest["geometry"]
        self.pool = geo["pool_factor"]
        self.captures, self.device, self.metrics = captures, device, {}
        self.model = QSASoftmaxPoolIndexer(geo["indexer_head_dim"], self.pool, self.layers).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"],
                                     weight_decay=self.cfg["weight_decay"])
        h = hashlib.sha256(json.dumps({k: self.cfg[k] for k in ("seed", "topk_blocks")}, sort_keys=True).encode())
        for c in captures:
            for key in ("q", "k"):
                for il in self.layers:
                    h.update(f"{key}{il}{tuple(c[key][il].shape)}".encode())
                    h.update(sf._tensor_bytes(c[key][il]))
        self.capture_hash = h.hexdigest()
        self.data_cursor, self.layer_cursor, self.epoch = 0, 0, 0
        self.order = self._permutation(0)

    def _permutation(self, epoch: int) -> list[int]:
        import torch
        g = torch.Generator().manual_seed(self.cfg["seed"] + epoch)
        return torch.randperm(len(self.captures), generator=g).tolist()

    def train_step(self):
        c, layer = self.captures[self.order[self.data_cursor]], self.layers[self.layer_cursor]
        verify_qsa_layer_scope(c["q"])
        q, k = c["q"][layer].to(self.device).float(), c["k"][layer].to(self.device).float()
        teacher = teacher_block_scores(q, k, self.pool, self.cfg.get("teacher_block_reduce", "max"))
        student = block_scores(q, self.model(layer, k))
        loss = softmax_pool_distill_loss(student, teacher, self.cfg["topk_blocks"], self.cfg["temperature"],
                                         self.cfg["margin"], self.cfg["lambda_margin"], self.cfg["lambda_score"])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        epoch = self.epoch
        self.layer_cursor += 1
        if self.layer_cursor == len(self.layers):
            self.layer_cursor, self.data_cursor = 0, self.data_cursor + 1
            if self.data_cursor == len(self.captures):
                self.data_cursor, self.epoch = 0, self.epoch + 1
                self.order = self._permutation(self.epoch)
        self.metrics = {"loss": loss.item()}
        return {"epoch": epoch, "loss": loss.item(), "val_kl": None}

    def state_blobs(self):
        weights = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        cursor = {"data_cursor": self.data_cursor, "epoch": self.epoch, "order": self.order, "metrics": self.metrics}
        return {"model": sf._torch_blob(weights), "optimizer": sf._torch_blob(self.opt.state_dict()),
                "scheduler": b"-", "scaler": b"-", "data_cursor": json.dumps(cursor).encode(),
                "layer_cursor": str(self.layer_cursor).encode(), "capture_hash": self.capture_hash.encode()}

    def load_blobs(self, blobs):
        if blobs.get("capture_hash") != self.capture_hash.encode() or "layer_cursor" not in blobs:
            raise cc.GateError("checkpoint layer_cursor / capture_hash missing or different")
        self.model.load_state_dict(sf._torch_unblob(blobs["model"]))
        self.opt.load_state_dict(sf._torch_unblob(blobs["optimizer"]))
        self.layer_cursor = int(blobs["layer_cursor"])
        for k, x in json.loads(blobs["data_cursor"]).items():
            setattr(self, k, x)

    def export_safetensors(self, out: Path) -> Path:
        """blk.<il>.indexer.pool_{probe,res}.weight in one F32 safetensors file + SHA256SUMS (read back)."""
        tensors = {}
        for key, t in self.model.state_dict().items():
            il, part = key.removeprefix("weights.").split("_")
            tensors[f"blk.{il}.indexer.pool_{'probe' if part == 'probe' else 'res'}.weight"] = (
                list(t.shape), sf._tensor_bytes(t.float()))
        data = sf.safetensors_bytes(tensors)
        cc.write_atomic(out / EXPORT_NAME, data)
        digest = hashlib.sha256(data).hexdigest()
        if cc.sha256_file(out / EXPORT_NAME) != digest:
            raise cc.GateError(f"readback mismatch: {EXPORT_NAME}")
        cc.write_atomic(out / "SHA256SUMS", f"{digest}  {EXPORT_NAME}\n".encode())
        return out / EXPORT_NAME


# %%
def train_qsa_pool_with_checkpoints(captures: list, root: Path, manifest: dict, total_steps: int | None = None,
                                    device: str = "cpu", session_age_s: float = 0.0, mode: str = "smoke") -> dict:
    """Fit with Drive checkpoint/resume; export once COMPLETE."""
    budget = mode_budget_g4h(manifest, mode)
    if total_steps is None:
        total_steps = manifest["smoke_steps"] if mode == "smoke" else manifest["pooler"]["total_steps"]
    if mode == "smoke" and total_steps > manifest["smoke_steps"]:
        raise cc.GateError("smoke exceeds the 20-step ceiling")
    trainer = QSASoftmaxPoolTrainer(captures, manifest, device)
    binding = {"target": manifest["target"]["model_id"], "capture_hash": trainer.capture_hash,
               "layers": list(trainer.layers), "geometry": manifest["geometry"],
               "config": {k: manifest["pooler"][k] for k in ("lr", "weight_decay", "topk_blocks")}}
    step = trainer.train_step

    def heartbeat_step():
        result = step()
        print("[heartbeat] training step complete", flush=True)
        return result

    trainer.train_step = heartbeat_step
    status = cc.run_session(trainer, cc.CheckpointStore(root / "ckpt", binding), total_steps, budget,
                            session_age_s=session_age_s)
    export = trainer.export_safetensors(root / "export") if status == "COMPLETE" else None
    return {"status": status, "export": export, "trainer": trainer, "binding": binding}


def run_smoke(captures: list, root: Path, manifest: dict, **kwargs) -> dict:
    """Stop at step 10, reload with a fresh trainer, finish step 20, record the burn."""
    start = time.monotonic()
    for steps in (manifest["smoke_interrupt_at"], manifest["smoke_steps"]):
        result = train_qsa_pool_with_checkpoints(captures, root, manifest, total_steps=steps, mode="smoke", **kwargs)
        if result["status"] != "COMPLETE":
            break
    progress, _ = cc.CheckpointStore(root / "ckpt", result["binding"]).load()
    cc.write_atomic(root / "smoke_receipt.json", json.dumps(
        {"package": manifest["id"], "mode": "smoke", "status": result["status"], "step": progress["step"],
         "gpu_hours": progress["gpu_hours"], "wall_s": time.monotonic() - start,
         "ceiling_g4h": mode_budget_g4h(manifest, "smoke")}, indent=1).encode())
    return result


# %%
def evaluate_qsa_pool_gate(metrics: dict, gate: dict | None = None) -> dict:
    """GO only if held-out 32K-64K recall and MK drops are <= 0.02 for FP16 and Q8_0 vs unpooled QSA and the
    learned pool is no worse than the 4x mean-pool baseline. Anything missing or non-finite is DROP.

    metrics: {"heldout": True, "context_range": [32768, 65536],
              "fp16"|"q8_0": {"recall_unpooled","recall_pooled","mk_unpooled","mk_pooled"},
              "mean_pool_baseline": {"fp16"|"q8_0": {"recall_pooled","mk_pooled"}}}
    """
    gate = gate or {}
    max_recall = gate.get("max_topk_recall_drop", MAX_DROP)
    max_mk = gate.get("max_mk_retrieval_drop", MAX_DROP)
    if not (0 <= max_recall <= MAX_DROP and 0 <= max_mk <= MAX_DROP):
        raise cc.GateError("gate thresholds may not exceed 0.02")

    def num(d, key):
        v = d.get(key) if isinstance(d, dict) else None
        return float(v) if type(v) in (int, float) and math.isfinite(v) else float("nan")

    failed, m = [], metrics if isinstance(metrics, dict) else {}
    if m.get("heldout") is not True:
        failed.append("heldout")
    if m.get("context_range") != [32768, 65536]:
        failed.append("context_range")
    base = m.get("mean_pool_baseline")
    for dtype in ("fp16", "q8_0"):
        row = m.get(dtype)
        if not isinstance(row, dict):
            failed.append(f"{dtype}:missing")
            continue
        # NaN comparisons are False, so any missing number fails
        recall_drop = num(row, "recall_unpooled") - num(row, "recall_pooled")
        mk_drop = num(row, "mk_unpooled") - num(row, "mk_pooled")
        if not recall_drop <= max_recall + 1e-12:
            failed.append(f"{dtype}:recall_drop")
        if not mk_drop <= max_mk + 1e-12:
            failed.append(f"{dtype}:mk_drop")
        b = base.get(dtype) if isinstance(base, dict) else None
        if not isinstance(b, dict):
            failed.append(f"{dtype}:baseline_missing")
            continue
        if not num(row, "recall_pooled") >= num(b, "recall_pooled"):
            failed.append(f"{dtype}:worse_than_mean_pool_recall")
        if not num(row, "mk_pooled") >= num(b, "mk_pooled"):
            failed.append(f"{dtype}:worse_than_mean_pool_mk")
    return {"decision": "DROP" if failed else "GO", "failed": failed}


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures-dir", help="directory of per-prompt *.pt indexer captures")
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=list(QSA_LAYERS))
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--smoke", action="store_true", help="explicitly authorize the capped smoke run")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    m = json.loads(MANIFEST.read_text())
    if args.mode == "smoke" and not args.smoke:
        raise cc.GateError("smoke requires explicit --smoke")
    if args.mode == "full" and args.smoke:
        raise cc.GateError("--smoke cannot authorize a full run")
    check_non_goals(m)
    mode_budget_g4h(m, args.mode)   # refuse before touching the GPU
    gpu = cc.require_colab()
    m["layers"] = list(verify_qsa_layer_scope(args.layers))
    import torch
    captures = ([torch.load(p, map_location="cpu", weights_only=True)
                 for p in sorted(Path(args.captures_dir).glob("*.pt"))] if args.captures_dir else [])
    if not captures:
        raise cc.GateError("--captures-dir with at least one *.pt capture is required")
    drive = Path("/content/drive/MyDrive")
    default_root = (drive / "colab_runs" if drive.is_dir() and drive.parent.is_mount()
                    else Path("/content/work")) / "qsa-softmax-pool"
    root = Path(args.drive_root or default_root) / args.mode
    kwargs = {"device": "cuda", "session_age_s": cc.vm_uptime_s()}
    if args.mode == "smoke":
        result = run_smoke(captures, root, m, **kwargs)
    else:
        result = train_qsa_pool_with_checkpoints(captures, root, m, mode="full", **kwargs)
    print(result["status"], result["export"], gpu, flush=True)
    return 0


# %%
# In Colab: mount Drive, then call main(["--captures-dir", ..., "--smoke"]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
